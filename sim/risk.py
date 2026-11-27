"""
Environment-level risk: how vulnerable is each active satellite?

* Spatial density of every threat group on an (altitude x latitude) grid,
  built by sampling each orbit at 16 points equally spaced in time.
* Mean relative velocity & encounter angles from orbital-plane geometry
  (two circular orbits meet on the line of nodes at angle theta, v_rel = 2 v sin(theta/2)).
* Flux ("particle in a box"): lambda = rho * v_rel * sigma.
* Collision-avoidance effectiveness from a Monte-Carlo of noisy Pc decisions
  (shows the 'probability dilution' effect: with large covariance the Pc never
  exceeds the threshold, so even real collisions are not avoided).
* Sub-catalogue fragments (1-4 cm, the 'millions more' that are not in the
  CSV) are extrapolated with a power law N(>d) ~ d^-alpha.
* Active Debris Removal criticality ranking of dead intact objects.
"""
from __future__ import annotations

import base64
import math

import numpy as np
import torch

from .config import SimParams
from .data import BANDS, SIZES, STATUSES, Catalog
from .orbits import DTYPE, MU, RE, SEC_PER_YEAR, AnalyticPropagator, Elements, air_density
from .policy import sbm_fragments
from .uncertainty import BAND_GROWTH_SCALE, BAND_SIGMA0_SCALE, SIZE_SIGMA_SCALE, detection_threshold_cm, sensor_factor

ALT_EDGES = torch.cat([
    torch.arange(150, 2000, 25), torch.arange(2000, 35500, 500),
    torch.arange(35500, 37200, 10), torch.arange(37200, 46801, 400),
]).to(DTYPE)
N_LAT = 36
SLAT_EDGES = torch.linspace(-1, 1, N_LAT + 1, dtype=DTYPE)
SAMPLES_PER_ORBIT = 16

# threat groups
G_ACTIVE, G_DEAD_T, G_DEAD_U, G_DEB_T, G_DEB_U = range(5)
GROUP_NAMES = ["active", "dead (tracked)", "dead (untracked)", "debris (tracked)", "debris (untracked)"]


def _orbit_samples(el: Elements, k: int, K: int):
    off = 2 * math.pi * k / K
    el_k = Elements(el.a, el.e, el.i, el.raan, el.argp, el.M0 + off, el.bc)
    r, _ = AnalyticPropagator(el_k, use_j2=False, use_drag=False).state(0.0)
    rn = torch.linalg.norm(r, dim=-1)
    alt = rn - RE
    slat = r[:, 2] / rn
    return alt, slat


def _cells(alt, slat):
    ai = (torch.bucketize(alt, ALT_EDGES, right=True) - 1).clamp(0, len(ALT_EDGES) - 2)
    li = (torch.bucketize(slat, SLAT_EDGES, right=True) - 1).clamp(0, N_LAT - 1)
    return ai * N_LAT + li


class Environment:
    """Pre-computed density grids and geometry (independent of the sliders)."""

    def __init__(self, cat: Catalog):
        self.cat = cat
        n_alt = len(ALT_EDGES) - 1
        n_cells = n_alt * N_LAT
        st, tr = cat.status, cat.tracked
        group = torch.where(st == 0, G_ACTIVE,
                torch.where(st == 1, torch.where(tr, G_DEAD_T, G_DEAD_U),
                            torch.where(tr, G_DEB_T, G_DEB_U)))
        self.group = group
        counts = torch.zeros(5, n_cells, dtype=DTYPE)
        sumR = torch.zeros(5, n_alt, dtype=DTYPE)
        sumR2 = torch.zeros(5, n_alt, dtype=DTYPE)
        cntA = torch.zeros(5, n_alt, dtype=DTYPE)
        Rm = cat.radius_m / 1000.0
        w = 1.0 / SAMPLES_PER_ORBIT
        for k in range(SAMPLES_PER_ORBIT):
            alt, slat = _orbit_samples(cat.el, k, SAMPLES_PER_ORBIT)
            cell = _cells(alt, slat)
            flat = group * n_cells + cell
            counts += torch.bincount(flat, minlength=5 * n_cells).to(DTYPE).view(5, n_cells) * w
            ai = cell // N_LAT
            fa = group * n_alt + ai
            sumR += torch.bincount(fa, weights=Rm, minlength=5 * n_alt).view(5, n_alt) * w
            sumR2 += torch.bincount(fa, weights=Rm ** 2, minlength=5 * n_alt).view(5, n_alt) * w
            cntA += torch.bincount(fa, minlength=5 * n_alt).to(DTYPE).view(5, n_alt) * w
        r1 = RE + ALT_EDGES[:-1]
        r2 = RE + ALT_EDGES[1:]
        dsl = SLAT_EDGES[1:] - SLAT_EDGES[:-1]
        vol = ((r2 ** 3 - r1 ** 3) / 3.0)[:, None] * (2 * math.pi) * dsl[None, :]   # km^3
        self.vol = vol.flatten()
        self.density = counts / self.vol[None, :]          # (5, cells)  objects / km^3
        # fill empty altitude bins with the global group mean radius
        gR = (cat.radius_m / 1000.0)
        for g in range(5):
            m = group == g
            mr = float(gR[m].mean()) if m.any() else 0.0
            mr2 = float((gR[m] ** 2).mean()) if m.any() else 0.0
            sumR[g] = torch.where(cntA[g] > 0, sumR[g], torch.full_like(sumR[g], mr))
            sumR2[g] = torch.where(cntA[g] > 0, sumR2[g], torch.full_like(sumR2[g], mr2))
            cntA[g] = torch.where(cntA[g] > 0, cntA[g], torch.ones_like(cntA[g]))
        self.ER = sumR / cntA
        self.ER2 = sumR2 / cntA
        self.n_alt = n_alt
        self.mean_debris_mass = float(cat.mass[cat.status == 2].mean())

        # orbit-sample cells for every object (used to average densities along a target orbit)
        self._obj_cells = None
        self._vrel_cache = {}

    # ------------------------------------------------------------------
    def object_cells(self, idx: torch.Tensor):
        el = self.cat.el.index(idx)
        cells = []
        for k in range(SAMPLES_PER_ORBIT):
            alt, slat = _orbit_samples(el, k, SAMPLES_PER_ORBIT)
            cells.append(_cells(alt, slat))
        return torch.stack(cells, dim=1)           # (n, K)

    def mean_relative_velocity(self, idx: torch.Tensor, samples: int = 96, seed: int = 7):
        """Mean v_rel [km/s] and sampled encounter angles for targets idx."""
        cat = self.cat
        el = cat.el
        alt = el.a - RE
        ai = (torch.bucketize(alt, ALT_EDGES, right=True) - 1).clamp(0, self.n_alt - 1)
        # population sorted by altitude bin
        order = torch.argsort(ai)
        ai_sorted = ai[order]
        starts = torch.searchsorted(ai_sorted, torch.arange(self.n_alt))
        ends = torch.searchsorted(ai_sorted, torch.arange(self.n_alt), right=True)
        t_bin = ai[idx]
        lo, hi = starts[t_bin], ends[t_bin]
        # widen bins that are too sparse to the whole band
        band = cat.band[idx]
        sparse = (hi - lo) < 8
        if sparse.any():
            for b in range(4):
                mb = sparse & (band == b)
                if mb.any():
                    pool = torch.nonzero(cat.band[order] == b).squeeze(-1)
                    lo[mb], hi[mb] = pool.min(), pool.max() + 1
        gen = torch.Generator().manual_seed(seed)
        u = torch.rand(len(idx), samples, generator=gen, dtype=DTYPE)
        pick = order[(lo[:, None] + (u * (hi - lo)[:, None]).long()).clamp(max=len(order) - 1)]
        i1, O1 = el.i[idx][:, None], el.raan[idx][:, None]
        i2, O2 = el.i[pick], el.raan[pick]
        cos_t = torch.cos(i1) * torch.cos(i2) + torch.sin(i1) * torch.sin(i2) * torch.cos(O1 - O2)
        theta = torch.acos(cos_t.clamp(-1, 1))
        vc = torch.sqrt(MU / el.a[idx])[:, None]
        vrel = 2 * vc * torch.sin(theta / 2)
        return vrel.mean(1), torch.rad2deg(theta)

    # ------------------------------------------------------------------
    def density_profile(self):
        """Latitude-averaged density per altitude bin for each group (for charts / 3D shells)."""
        d = (self.density * self.vol[None, :]).view(5, self.n_alt, N_LAT).sum(-1)
        r1 = RE + ALT_EDGES[:-1]
        r2 = RE + ALT_EDGES[1:]
        shell_vol = 4 / 3 * math.pi * (r2 ** 3 - r1 ** 3)
        return dict(alt_lo=ALT_EDGES[:-1].tolist(), alt_hi=ALT_EDGES[1:].tolist(),
                    groups=GROUP_NAMES, density=(d / shell_vol[None, :]).tolist())


# ----------------------------------------------------------------------
# Collision-avoidance effectiveness (Monte-Carlo of decisions under noise)
# ----------------------------------------------------------------------
def _pc_isotropic(m_obs, sigma, hbr, nr=6, nth=12):
    j = torch.arange(nr, dtype=DTYPE)
    k = torch.arange(nth, dtype=DTYPE)
    rho = torch.sqrt((j + 0.5) / nr)[:, None]
    th = (2 * math.pi * (k + 0.5) / nth)[None, :]
    gx = (rho * torch.cos(th)).flatten() * hbr
    gy = (rho * torch.sin(th)).flatten() * hbr
    dx = gx[None, :] - m_obs[:, 0:1]
    dy = gy[None, :] - m_obs[:, 1:2]
    pdf = torch.exp(-(dx ** 2 + dy ** 2) / (2 * sigma ** 2)) / (2 * math.pi * sigma ** 2)
    return pdf.mean(-1) * math.pi * hbr ** 2


def cam_effectiveness(sigma_km: float, hbr_km: float, thresholds, n: int = 40000, seed: int = 3):
    """For each Pc threshold returns (P(avoid | true collision), P(manoeuvre | encounter within R_max), R_max).

    True collisions: miss uniform inside the hard-body disc.  The operator only
    sees miss + Gaussian error (sigma) and manoeuvres when Pc_estimated > thr.
    """
    gen = torch.Generator().manual_seed(seed)
    thr = torch.as_tensor(thresholds, dtype=DTYPE)

    def disc(radius, m):
        rr = radius * torch.sqrt(torch.rand(m, generator=gen, dtype=DTYPE))
        aa = 2 * math.pi * torch.rand(m, generator=gen, dtype=DTYPE)
        return torch.stack([rr * torch.cos(aa), rr * torch.sin(aa)], -1)

    noise = torch.randn(n, 2, generator=gen, dtype=DTYPE) * sigma_km
    pc_hit = _pc_isotropic(disc(hbr_km, n) + noise, sigma_km, hbr_km)
    R_max = 6 * sigma_km + 3 * hbr_km
    noise2 = torch.randn(n, 2, generator=gen, dtype=DTYPE) * sigma_km
    pc_enc = _pc_isotropic(disc(R_max, n) + noise2, sigma_km, hbr_km)
    p_avoid = (pc_hit[None, :] >= thr[:, None]).to(DTYPE).mean(1)
    p_man = (pc_enc[None, :] >= thr[:, None]).to(DTYPE).mean(1)
    return p_avoid, p_man, R_max


def avoidance_table(p: SimParams, mean_R_act_km: float):
    """CAM effectiveness per band (rows) and threat type (intact, catalogue debris, 1-4 cm fragment)."""
    pad = p.hbr_pad_m / 1000.0
    eta_tab = torch.zeros(4, 3, dtype=DTYPE)
    man_tab = torch.zeros(4, 3, dtype=DTYPE)
    rmax_tab = torch.zeros(4, 3, dtype=DTYPE)
    hbr_tab = torch.zeros(4, 3, dtype=DTYPE)
    for b in range(4):
        for k, (sz_o, r_o) in enumerate([(2, 0.0022), (0, 0.00012), (0, 0.00002)]):
            sb = typical_sigma_b(b, 1, sz_o, p)
            if k == 2:
                sb *= 1.6          # 1-4 cm fragments: noisier tracks
            hbr = mean_R_act_km + r_o + pad
            pa, pm, rmax = cam_effectiveness(sb, hbr, [p.pc_maneuver])
            eta_tab[b, k] = pa[0] * p.cam_success
            man_tab[b, k] = pm[0]
            rmax_tab[b, k] = rmax
            hbr_tab[b, k] = hbr
    return eta_tab, man_tab, rmax_tab, hbr_tab


def typical_sigma_b(band: int, size_t: int, size_o: int, p: SimParams, lead_h=24.0):
    """Combined B-plane sigma [km] for a decision taken lead_h before TCA."""
    sf = sensor_factor(p)
    td = lead_h / 24.0
    out = 0.0
    for s in (size_t, size_o):
        s0 = p.sigma_pos0_m / 1000 * float(BAND_SIGMA0_SCALE[band] * SIZE_SIGMA_SCALE[s]) * sf
        g = p.sigma_growth_m_day / 1000 * float(BAND_GROWTH_SCALE[band] * SIZE_SIGMA_SCALE[s]) * sf
        sT = math.sqrt(s0 ** 2 + (g * td) ** 2)
        sR = math.sqrt((0.4 * s0) ** 2 + (0.1 * g * td) ** 2)
        out += sR * sT          # B-plane ~ spans radial and (projected) along-track
    return math.sqrt(out)


# ----------------------------------------------------------------------
# Vulnerability of the active fleet
# ----------------------------------------------------------------------
def _hash01(idx: torch.Tensor, salt: int):
    return (((idx.to(torch.int64) + salt) * 2246822519) % 10007).to(DTYPE) / 10007.0


def fleet_risk(env: Environment, p: SimParams, with_detail: bool = True):
    cat = env.cat
    act = torch.nonzero(cat.status == 0).squeeze(-1)
    cells = env.object_cells(act)                               # (A, K)
    rho = env.density[:, cells].mean(-1)                       # (5, A)
    ai = (cells // N_LAT)
    ER = env.ER[:, ai].mean(-1)                                # (5, A) km
    ER2 = env.ER2[:, ai].mean(-1)
    vrel, theta = env.mean_relative_velocity(act)
    Rt = cat.radius_m[act] / 1000.0
    pad = p.hbr_pad_m / 1000.0
    sigma = math.pi * (Rt[None, :] ** 2 + 2 * Rt[None, :] * ER + ER2)   # (5, A) km^2
    lam = rho * vrel[None, :] * sigma * SEC_PER_YEAR            # collisions / yr  (5, A)

    # ---- avoidance effectiveness per band & threat type -------------------------------------
    u = p.sensor_upgrade
    band_a = cat.band[act]
    eta_tab, man_tab, rmax_tab, hbr_tab = avoidance_table(p, float(Rt.mean()))

    cam_ok = _hash01(act, 11) < p.cam_capable                    # satellites with propulsion
    eta_intact = eta_tab[band_a, 0] * cam_ok
    eta_deb = eta_tab[band_a, 1] * cam_ok
    eta_sub = eta_tab[band_a, 2] * cam_ok

    # ---- sub-catalogue fragments (1 mm .. catalogue limit) ----------------------------------
    rho_deb_all = rho[G_DEB_T] + rho[G_DEB_U]
    d_cat = p.catalog_min_cm
    d_det = detection_threshold_cm(p)
    a = p.size_exponent

    def sub_factors(d_L):
        if d_L >= d_cat:
            return 0.0, 0.0
        lo_tr = max(d_L, d_det)
        f_tr = (d_cat / lo_tr) ** a - 1.0 if d_det < d_cat else 0.0
        f_un = ((d_cat / d_L) ** a - (d_cat / d_det) ** a) if d_det > d_L else 0.0
        return f_tr, f_un

    sig_sub = math.pi * Rt ** 2 * p.critical_area
    base_sub = rho_deb_all * vrel * sig_sub * SEC_PER_YEAR      # per unit count factor
    f_tr0, f_un0 = sub_factors(p.lethal_cm)
    f_tr1, f_un1 = sub_factors(p.shield_lethal_cm)
    lam_sub_unshielded = base_sub * (f_tr0 + f_un0)

    # Our servicer fleet installs shield kits on the most exposed satellites first
    n_shield = int(round(p.shield_fraction * len(act)))
    shielded = torch.zeros(len(act), dtype=torch.bool)
    if n_shield > 0:
        shielded[torch.argsort(lam_sub_unshielded, descending=True)[:n_shield]] = True
    f_tr = torch.where(shielded, torch.tensor(f_tr1, dtype=DTYPE), torch.tensor(f_tr0, dtype=DTYPE))
    f_un = torch.where(shielded, torch.tensor(f_un1, dtype=DTYPE), torch.tensor(f_un0, dtype=DTYPE))

    # ---- residual (un-avoided) lethal rates by threat class --------------------------------
    known_frac = u                                              # recovered share of untracked objects
    res = {
        "active satellites": lam[G_ACTIVE] * 0.01,             # coordinated: 99% resolved
        "dead satellites (tracked)": lam[G_DEAD_T] * (1 - eta_intact),
        "dead satellites (untracked)": lam[G_DEAD_U] * (1 - known_frac * eta_intact),
        "catalogue debris (tracked)": lam[G_DEB_T] * (1 - eta_deb),
        "catalogue debris (untracked)": lam[G_DEB_U] * (1 - known_frac * eta_deb),
        "1-4 cm fragments (trackable)": base_sub * f_tr * (1 - eta_sub),
        "lethal fragments below detection": base_sub * f_un,
    }
    raw = {
        "active satellites": lam[G_ACTIVE], "dead satellites (tracked)": lam[G_DEAD_T],
        "dead satellites (untracked)": lam[G_DEAD_U], "catalogue debris (tracked)": lam[G_DEB_T],
        "catalogue debris (untracked)": lam[G_DEB_U], "1-4 cm fragments (trackable)": base_sub * f_tr,
        "lethal fragments below detection": base_sub * f_un,
    }
    lam_total = sum(res.values())
    P = 1 - torch.exp(-lam_total)
    vulnerable = P > p.vuln_threshold

    # manoeuvres per satellite per year (alerts that cross the threshold)
    rates = [(lam[G_DEAD_T] + u * lam[G_DEAD_U], 0), (lam[G_DEB_T] + u * lam[G_DEB_U], 1), (base_sub * f_tr, 2)]
    man = torch.zeros(len(act), dtype=DTYPE)
    for lam_k, k in rates:
        hb = hbr_tab[band_a, k]
        man += lam_k * (rmax_tab[band_a, k] / hb) ** 2 * man_tab[band_a, k] * cam_ok
    out = dict(n_active=int(len(act)))
    per_band = {}
    for b, name in enumerate(BANDS):
        m = band_a == b
        if m.sum() == 0:
            continue
        per_band[name] = dict(
            n_active=int(m.sum()),
            expected_losses_per_year=float(P[m].sum()),
            vulnerable=int(vulnerable[m].sum()),
            mean_p_loss=float(P[m].mean()),
            mean_vrel_kms=float(vrel[m].mean()),
            maneuvers_per_sat_year=float(man[m].mean()),
            shielded=int(shielded[m].sum()),
            breakdown={k: float(v[m].sum()) for k, v in res.items()},
            unmitigated={k: float(v[m].sum()) for k, v in raw.items()},
            cam_effectiveness=dict(intact=float(eta_tab[b, 0]), debris=float(eta_tab[b, 1]),
                                   small_fragments=float(eta_tab[b, 2])),
        )
    out["per_band"] = per_band
    out["totals"] = dict(
        expected_losses_per_year=float(P.sum()), vulnerable=int(vulnerable.sum()),
        shielded=int(shielded.sum()), maneuvers_per_year=float(man.sum()),
        breakdown={k: float(v.sum()) for k, v in res.items()},
    )
    out["detection_threshold_cm"] = d_det
    if with_detail:
        top = torch.argsort(P, descending=True)[:25]
        out["top_at_risk"] = [dict(index=int(act[j]), id=str(cat.ids[int(act[j])]), band=BANDS[int(band_a[j])],
                                   alt_km=round(float(cat.el.a[act[j]] - RE), 1),
                                   inc_deg=round(math.degrees(float(cat.el.i[act[j]])), 2),
                                   p_loss=float(P[j]), shielded=bool(shielded[j]),
                                   operator=str(cat.df.origin.iat[int(act[j])])) for j in top.tolist()]
        # risk of every active satellite, log-quantised to a byte for the 3D colouring
        q = ((torch.log10(P.clamp(min=1e-7)) + 7) / 6 * 255).clamp(0, 255).to(torch.uint8).numpy()
        out["active_index_b64"] = base64.b64encode(act.to(torch.int32).numpy().tobytes()).decode()
        out["active_risk_b64"] = base64.b64encode(q.tobytes()).decode()
        out["active_shielded_b64"] = base64.b64encode(shielded.numpy().astype(np.uint8).tobytes()).decode()
        # encounter-angle histogram per band (the 'angles' of collisions)
        hist = {}
        for b, name in enumerate(BANDS):
            m = band_a == b
            if m.sum() == 0:
                continue
            h = torch.histc(theta[m].flatten(), bins=36, min=0, max=180)
            hist[name] = (h / h.sum()).tolist()
        out["encounter_angle_hist"] = dict(bin_deg=5, hist=hist)
    out["_P"] = P
    out["_act"] = act
    out["_lam_total"] = lam_total
    return out


def cam_tradeoff_curve(p: SimParams, band: int = 0):
    """Risk reduction vs manoeuvre-rate trade-off for a typical LEO satellite vs a 10 cm fragment."""
    thr = torch.logspace(-8, -2, 25, dtype=DTYPE)
    res = {}
    for label, pp in (("today's tracking", p.baseline()), ("with sensor network", p)):
        sb = typical_sigma_b(band, 1, 0, pp)
        hbr = 0.0016 + pp.hbr_pad_m / 1000
        pa, pm, rmax = cam_effectiveness(sb, hbr, thr.tolist())
        res[label] = dict(sigma_b_m=sb * 1000, risk_reduction=(pa * pp.cam_success).tolist(),
                          alerts_per_true_collision=(pm * (rmax / hbr) ** 2).tolist())
    return dict(thresholds=thr.tolist(), curves=res, chosen=p.pc_maneuver)


# ----------------------------------------------------------------------
# Active Debris Removal target list
# ----------------------------------------------------------------------
def residence_years(alt_km: torch.Tensor, bc: torch.Tensor, solar_flux: float):
    """Approximate time to decay 100 km from current altitude (years, capped)."""
    rho = air_density(alt_km, solar_flux)
    a = RE + alt_km
    adot = rho * bc * torch.sqrt(MU * a) * 1e3 * SEC_PER_YEAR   # km/yr
    return (100.0 / adot.clamp(min=1e-9)).clamp(max=1e4)


def adr_targets(env: Environment, p: SimParams, top_n: int = 40):
    cat = env.cat
    cand = torch.nonzero((cat.status == 1) & (cat.size >= 1)).squeeze(-1)
    cells = env.object_cells(cand)
    rho = env.density[:, cells].mean(-1)
    ai = cells // N_LAT
    vrel, _ = env.mean_relative_velocity(cand, samples=48)
    R = cat.radius_m[cand] / 1000.0
    ER = env.ER[:, ai].mean(-1)
    ER2 = env.ER2[:, ai].mean(-1)
    sig = math.pi * (R[None] ** 2 + 2 * R[None] * ER + ER2)
    lam = (rho[1:] * vrel[None] * sig[1:]).sum(0) * SEC_PER_YEAR     # hits by non-active objects per year
    m = cat.mass[cand]
    v = vrel.clamp(min=0.05)
    mp = env.mean_debris_mass
    emr = 0.5 * mp * (v * 1000) ** 2 / (m * 1000)
    catastrophic = (emr > 40).to(DTYPE)
    Mfrag = torch.where(catastrophic > 0, m + mp, mp * v ** 2)
    n_frag = 0.1 * Mfrag ** 0.75 * 0.1 ** -1.71
    alt = cat.el.a[cand] - RE
    life = residence_years(alt, cat.el.bc[cand], p.solar_flux)
    persistence = (life / 200.0).clamp(max=1.0)
    exposure = rho[G_ACTIVE] / rho[G_ACTIVE].mean().clamp(min=1e-30)
    ci = lam * n_frag * persistence * (0.5 + exposure.clamp(max=20))
    order = torch.argsort(ci, descending=True)[:top_n]
    rows = []
    for j in order.tolist():
        o = int(cand[j])
        band = BANDS[int(cat.band[o])]
        a_km = float(cat.el.a[o])
        mass = float(m[j])
        if band == "LEO":
            ra, rp = a_km, RE + 50.0
            vc = math.sqrt(MU / ra)
            dv = vc * (1 - math.sqrt(2 * rp / (ra + rp))) * 1000
            method = "Controlled re-entry (tug burns to 50 km perigee over South Pacific)"
        elif band in ("GEO", "GRAVEYARD"):
            target = max(300.0, 36100 - (a_km - RE)) if band == "GEO" else 150.0
            dv = 3.65 * target / 100 * 1.0
            method = "Boost to upper graveyard belt (+300 km above GEO)" if band == "GEO" else \
                "Raise and circularise within graveyard belt (reduce crossings)"
        else:
            dv = 2 * math.sqrt(MU / a_km) * (math.sqrt(1 + 500 / a_km) - 1) * 1000
            method = "Move to stable MEO disposal orbit (+500 km, avoid navigation shells)"
        if mass > 20000:
            method = "Multi-tug capture + controlled re-entry in stages (station-class mass)"
        rows.append(dict(
            rank=len(rows) + 1, index=o, id=str(cat.ids[o]), band=band, alt_km=round(a_km - RE, 1),
            inc_deg=round(math.degrees(float(cat.el.i[o])), 2), mass_kg=round(mass, 1),
            operator=str(cat.df.origin.iat[o]), size=SIZES[int(cat.size[o])],
            collisions_per_year=float(lam[j]), fragments_if_hit=int(n_frag[j]),
            decay_years_per_100km=float(life[j]), criticality=float(ci[j]),
            method=method, delta_v_ms=round(dv, 1),
        ))
    total = float(ci.sum())
    top_share = float(ci[order].sum()) / max(total, 1e-30)
    return dict(targets=rows, candidates=int(len(cand)), top_share_of_criticality=top_share)
