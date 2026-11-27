"""
Launch planner: how do we get a new spacecraft (e.g. a HALO servicer, sensor picket or
replacement satellite) through the debris to LEO, MEO, GEO or the graveyard belt, and what
are its chances of surviving each part of the trip?

Mission profile (all in PyTorch, ECI frame, km/s):
  1. Lift-off & ascent      gravity-turn profile to a low parking orbit (250 km, below most debris)
  2. Parking-orbit coast    until the next equator crossing (so the transfer apogee sits on a node)
  3. Transfer burn          Hohmann perigee burn
  4. Transfer orbit         half an ellipse up through the debris bands
  5. Apogee burn            circularise + plane change (e.g. 28.5 deg -> 0 deg for GEO)
  6. Final orbit            commissioning

Two kinds of collision risk are computed:
  * Launch window scan (COLA - launch collision avoidance): for every candidate launch
    minute the real trajectory is screened against every catalogued object it can meet
    while crossing LEO; windows with Pc above the manoeuvre threshold are "closed".
  * Statistical flux along the whole trajectory (also catches untracked / sub-catalogue
    fragments): P(hit) per phase and per orbital band -> survival percentages.
"""
from __future__ import annotations

import math

import torch

from .config import SimParams
from .conjunction import _FastScreenProp
from .data import BANDS, Catalog
from .orbits import DTYPE, MU, OMEGA_EARTH, RE, AnalyticPropagator
from .risk import (ALT_EDGES, G_ACTIVE, G_DEAD_T, G_DEAD_U, G_DEB_T, G_DEB_U, N_LAT, Environment,
                   _cells, avoidance_table)
from .uncertainty import BAND_GROWTH_SCALE, BAND_SIGMA0_SCALE, SIZE_SIGMA_SCALE, detection_threshold_cm, sensor_factor

SITES = {
    "kourou": dict(name="Kourou (French Guiana)", lat=5.24, lon=-52.77),
    "canaveral": dict(name="Cape Canaveral (USA)", lat=28.5, lon=-80.6),
    "sriharikota": dict(name="Sriharikota (India)", lat=13.72, lon=80.23),
    "wenchang": dict(name="Wenchang (China)", lat=19.61, lon=110.95),
    "baikonur": dict(name="Baikonur (Kazakhstan)", lat=45.96, lon=63.31),
    "mahia": dict(name="Mahia (New Zealand)", lat=-39.26, lon=177.86),
    "equatorial": dict(name="Equatorial sea platform", lat=0.0, lon=-154.0),
}
TARGETS = {
    "LEO": dict(name="LEO constellation shell", alt=550.0, inc=53.0),
    "SSO": dict(name="LEO sun-synchronous", alt=700.0, inc=98.2),
    "MEO": dict(name="MEO navigation shell", alt=20200.0, inc=55.0),
    "GEO": dict(name="Geostationary orbit", alt=35786.0, inc=0.0),
    "GRAVEYARD": dict(name="Graveyard belt (tug base)", alt=36100.0, inc=0.0),
}
PHASES = ["Lift-off & ascent", "Parking-orbit coast", "Transfer orbit", "Final orbit"]
ASCENT_S = 540.0
DOWNRANGE_DEG = 18.0
G0 = 9.80665


def band_of(alt_km):
    if alt_km < 2000:
        return "LEO"
    if alt_km < 35586:
        return "MEO"
    if alt_km < 36000:
        return "GEO"
    if alt_km < 37200:
        return "GRAVEYARD"
    return "OPEN SPACE"


def _unit(v):
    return v / torch.linalg.norm(v, dim=-1, keepdim=True)


def _rotate(v, axis, ang):
    """Rodrigues rotation of vector v about unit axis."""
    axis = _unit(axis)
    return v * math.cos(ang) + torch.cross(axis, v, dim=-1) * math.sin(ang) + axis * (axis * v).sum(-1, keepdim=True) * (1 - math.cos(ang))


class Mission:
    """Geometry of one launch at absolute time t_launch (s after epoch)."""

    def __init__(self, t_launch, site, target_alt, target_inc, parking_alt=250.0, final_coast_s=None):
        self.t_launch = float(t_launch)
        lat, lon = math.radians(site["lat"]), math.radians(site["lon"])
        th = lon + OMEGA_EARTH * self.t_launch                      # site longitude in ECI
        s = torch.tensor([math.cos(lat) * math.cos(th), math.cos(lat) * math.sin(th), math.sin(lat)], dtype=DTYPE)
        east = _unit(torch.cross(torch.tensor([0.0, 0, 1], dtype=DTYPE), s, dim=-1))
        north = torch.cross(s, east, dim=-1)
        # launch azimuth: reach the target inclination directly if possible, else the minimum (= |latitude|)
        i_t = math.radians(target_inc)
        ratio = math.cos(i_t) / max(math.cos(lat), 1e-9)
        if abs(ratio) <= 1.0:
            az = math.asin(ratio)
            if target_inc > 90:                                       # retrograde (e.g. sun-synchronous)
                az = math.pi - az
            self.i0 = i_t
        else:
            az = math.pi / 2                                          # due east -> i = |lat|
            self.i0 = abs(lat)
        d = math.cos(az) * north + math.sin(az) * east
        self.s, self.d = s, d
        self.h = _unit(torch.cross(s, d, dim=-1))                     # orbit normal
        self.i0 = math.acos(max(-1.0, min(1.0, float(self.h[2]))))
        self.azimuth_deg = math.degrees(az) % 360
        self.lat = lat
        self.rp = RE + parking_alt
        self.rt = RE + target_alt
        self.target_inc = i_t
        self.np = math.sqrt(MU / self.rp ** 3)
        self.th_ins = math.radians(DOWNRANGE_DEG)
        # coast in the parking orbit until the next node (equator crossing)
        z = torch.tensor([0.0, 0, 1], dtype=DTYPE)
        node = torch.cross(z, self.h, dim=-1)
        node = _unit(node) if float(torch.linalg.norm(node)) > 1e-9 else self.s.clone()
        w = torch.cross(self.h, node, dim=-1)
        r_ins = self._plane_dir(self.th_ins)
        u_ins = math.atan2(float(r_ins @ w), float(r_ins @ node))
        du = (-u_ins) % math.pi
        if du < 0.15:
            du += math.pi
        self.coast_s = du / self.np
        self.th_burn = self.th_ins + du
        # Hohmann transfer
        self.a_t = 0.5 * (self.rp + self.rt)
        self.e_t = (self.rt - self.rp) / (self.rt + self.rp)
        self.n_t = math.sqrt(MU / self.a_t ** 3)
        self.transfer_s = math.pi / self.n_t if self.rt > self.rp + 1 else 0.0
        self.t_ascent_end = ASCENT_S
        self.t_burn1 = ASCENT_S + self.coast_s
        self.t_burn2 = self.t_burn1 + self.transfer_s
        period_f = 2 * math.pi / math.sqrt(MU / self.rt ** 3)
        self.final_coast_s = final_coast_s if final_coast_s is not None else min(max(1.2 * period_f, 3600.0), 6 * 3600.0)
        self.t_end = self.t_burn2 + self.final_coast_s
        # final plane: rotate about the apogee (node) line to the target inclination
        apo_dir = self._plane_dir(self.th_burn + math.pi)
        self.apo_dir = apo_dir
        self.di = abs(self.i0 - i_t)
        best = None
        for sgn in (1.0, -1.0):
            h2 = _rotate(self.h, apo_dir, sgn * self.di)
            err = abs(math.acos(max(-1.0, min(1.0, float(h2[2])))) - i_t)
            if best is None or err < best[0]:
                best = (err, h2)
        self.h_final = _unit(best[1])
        self.t_final_dir = _unit(torch.cross(self.h_final, apo_dir, dim=-1))
        # delta-v budget
        v_rot = OMEGA_EARTH * RE * math.cos(lat) * math.sin(az)
        vp = math.sqrt(MU / self.rp)
        self.dv_ascent = vp + 1.6 - v_rot                               # ~1.6 km/s gravity + drag + steering losses
        if self.transfer_s > 0:
            v_peri = math.sqrt(MU * (2 / self.rp - 1 / self.a_t))
            v_apo = math.sqrt(MU * (2 / self.rt - 1 / self.a_t))
            vc = math.sqrt(MU / self.rt)
            self.dv1 = v_peri - vp
            self.dv2 = math.sqrt(v_apo ** 2 + vc ** 2 - 2 * v_apo * vc * math.cos(self.di))
        else:
            self.dv1 = self.dv2 = 0.0
        self.v_rot = v_rot

    def _plane_dir(self, th):
        return math.cos(th) * self.s + math.sin(th) * self.d

    # ------------------------------------------------------------------
    def state(self, tau: torch.Tensor):
        """ECI position/velocity [km, km/s], phase index, at mission elapsed time tau (s)."""
        tau = torch.as_tensor(tau, dtype=DTYPE)
        r = torch.zeros(len(tau), 3, dtype=DTYPE)
        v = torch.zeros(len(tau), 3, dtype=DTYPE)
        ph = torch.zeros(len(tau), dtype=torch.int64)
        s, d = self.s, self.d

        # 1. ascent
        m = tau < self.t_ascent_end
        if m.any():
            x = (tau[m] / ASCENT_S).clamp(0, 1)
            hgt = (self.rp - RE) * (3 * x ** 2 - 2 * x ** 3).clamp(min=0) ** 0.7
            th = self.th_ins * x ** 1.8
            dirn = torch.cos(th)[:, None] * s + torch.sin(th)[:, None] * d
            r[m] = (RE + hgt)[:, None] * dirn
            tang = -torch.sin(th)[:, None] * s + torch.cos(th)[:, None] * d
            spd = self.v_rot + (math.sqrt(MU / self.rp) - self.v_rot) * x ** 1.6
            climb = (1 - x).clamp(min=0) * 0.9
            v[m] = spd[:, None] * (torch.cos(climb)[:, None] * tang + torch.sin(climb)[:, None] * dirn)
            ph[m] = 0
        # 2. parking coast
        m = (tau >= self.t_ascent_end) & (tau < self.t_burn1)
        if m.any():
            th = self.th_ins + self.np * (tau[m] - self.t_ascent_end)
            dirn = torch.cos(th)[:, None] * s + torch.sin(th)[:, None] * d
            tang = -torch.sin(th)[:, None] * s + torch.cos(th)[:, None] * d
            r[m] = self.rp * dirn
            v[m] = math.sqrt(MU / self.rp) * tang
            ph[m] = 1
        # 3. transfer ellipse (perigee at th_burn)
        m = (tau >= self.t_burn1) & (tau < self.t_burn2)
        if m.any():
            M = self.n_t * (tau[m] - self.t_burn1)
            e = self.e_t
            E = M.clone()
            for _ in range(12):
                E = E - (E - e * torch.sin(E) - M) / (1 - e * torch.cos(E))
            nu = 2 * torch.atan2(math.sqrt(1 + e) * torch.sin(E / 2), math.sqrt(1 - e) * torch.cos(E / 2))
            rr = self.a_t * (1 - e * torch.cos(E))
            th = self.th_burn + nu
            dirn = torch.cos(th)[:, None] * s + torch.sin(th)[:, None] * d
            tang = -torch.sin(th)[:, None] * s + torch.cos(th)[:, None] * d
            p = self.a_t * (1 - e ** 2)
            vr = math.sqrt(MU / p) * e * torch.sin(nu)
            vt = math.sqrt(MU / p) * (1 + e * torch.cos(nu))
            r[m] = rr[:, None] * dirn
            v[m] = vr[:, None] * dirn + vt[:, None] * tang
            ph[m] = 2
        # 4. final circular orbit in the (possibly rotated) final plane
        m = tau >= self.t_burn2
        if m.any():
            nf = math.sqrt(MU / self.rt ** 3)
            psi = nf * (tau[m] - self.t_burn2)
            dirn = torch.cos(psi)[:, None] * self.apo_dir + torch.sin(psi)[:, None] * self.t_final_dir
            tang = -torch.sin(psi)[:, None] * self.apo_dir + torch.cos(psi)[:, None] * self.t_final_dir
            r[m] = self.rt * dirn
            v[m] = math.sqrt(MU / self.rt) * tang
            ph[m] = 3
        return r, v, ph

    def screen_end(self):
        """Launch-COLA screening covers everything up to leaving LEO (or 10 min after reaching a LEO target)."""
        if self.rt - RE <= 2100:
            return self.t_burn2 + 600.0
        # time on the transfer ellipse to reach 2,100 km altitude
        r_lim = RE + 2100.0
        E = math.acos(max(-1.0, min(1.0, (1 - r_lim / self.a_t) / self.e_t)))
        return self.t_burn1 + (E - self.e_t * math.sin(E)) / self.n_t


# ----------------------------------------------------------------------
# Launch-window scan (screening against the real catalogue)
# ----------------------------------------------------------------------
@torch.inference_mode()
def window_scan(cat: Catalog, missions, p: SimParams, sc_radius_m: float, close_km: float = 5.0, dt: float = 10.0,
                closure_km: float = 2.0):
    el = cat.el
    known = cat.tracked.clone()
    peri = el.a * (1 - el.e) - RE
    apo = el.a * (1 + el.e) - RE
    bucket_w = 50.0
    pad = 30.0
    v_max = 16.0
    R_search = v_max * dt / 2 + close_km
    buckets = {}
    sf = sensor_factor(p)
    results = []
    for mi, ms in enumerate(missions):
        t_end = ms.screen_end()
        tau = torch.arange(200.0, t_end, dt, dtype=DTYPE)            # below ~150 km nothing to hit
        r, v, _ = ms.state(tau)
        alt = torch.linalg.norm(r, dim=-1) - RE
        keep = alt > 180.0
        tau, r, v, alt = tau[keep], r[keep], v[keep], alt[keep]
        bidx = torch.floor(alt / bucket_w).to(torch.int64)
        hits = []
        for b in torch.unique(bidx).tolist():
            sel = bidx == b
            lo, hi = b * bucket_w - pad, (b + 1) * bucket_w + pad
            if b not in buckets:
                objs = torch.nonzero((peri <= hi) & (apo >= lo) & known).squeeze(-1)
                buckets[b] = (objs, _FastScreenProp(AnalyticPropagator(el.index(objs), p.use_j2, False)) if len(objs) else None)
            objs, fp = buckets[b]
            if fp is None:
                continue
            ts = ms.t_launch + tau[sel]
            rs, vs = r[sel].to(torch.float32), v[sel].to(torch.float32)
            step = max(1, int(1.5e6 // max(1, len(objs))))
            for c0 in range(0, len(ts), step):
                ro, vo = fp.state(ts[c0:c0 + step, None], 4)          # (k, n, 3)
                dr = ro - rs[c0:c0 + step, None, :]
                close = (dr * dr).sum(-1) < R_search ** 2
                if not close.any():
                    continue
                ki, oi = torch.nonzero(close, as_tuple=True)
                d0 = dr[ki, oi]
                w = vo[ki, oi] - vs[c0 + ki]
                tt = (-(d0 * w).sum(-1) / (w * w).sum(-1).clamp(min=1e-9)).clamp(-dt / 2, dt / 2)
                miss = torch.linalg.norm(d0 + w * tt[:, None], dim=-1)
                ok = miss < close_km
                for k_, o_, m_, t_, vr_ in zip(ki[ok].tolist(), oi[ok].tolist(), miss[ok].tolist(),
                                               tt[ok].tolist(), torch.linalg.norm(w[ok], dim=-1).tolist()):
                    hits.append((int(objs[o_]), float(tau[sel][c0 + k_]) + t_, m_, vr_))
        # de-duplicate (same object seen on two adjacent steps) and score
        best = {}
        for o, t_, m_, vr_ in hits:
            if o not in best or m_ < best[o][1]:
                best[o] = (t_, m_, vr_)
        rows, sum_pc = [], 0.0
        for o, (t_, m_, vr_) in best.items():
            b_o, s_o = int(cat.band[o]), int(cat.size[o])
            s_obj = (p.sigma_pos0_m / 1000 * float(BAND_SIGMA0_SCALE[b_o] * SIZE_SIGMA_SCALE[s_o]) * sf
                     + p.sigma_growth_m_day / 1000 * float(BAND_GROWTH_SCALE[b_o] * SIZE_SIGMA_SCALE[s_o]) * sf
                     * (ms.t_launch + t_) / 86400)
            sig = math.sqrt(0.5 ** 2 + s_obj ** 2)                   # 0.5 km launch insertion dispersion
            hbr = (sc_radius_m + float(cat.radius_m[o]) + p.hbr_pad_m) / 1000
            pc = min(1.0, hbr ** 2 / (2 * sig ** 2) * math.exp(-m_ ** 2 / (2 * sig ** 2)))
            sum_pc += pc
            rows.append(dict(index=o, id=str(cat.ids[o]), t_s=t_, miss_km=m_, vrel_kms=vr_, pc=pc,
                             status=["active", "dead", "debris"][int(cat.status[o])],
                             size=["small", "medium", "large"][s_o], alt_km=float(torch.linalg.norm(ms.state(torch.tensor([t_]))[0][0])) - RE))
        rows.sort(key=lambda x: -x["pc"])
        results.append(dict(offset_min=(ms.t_launch - missions[0].t_launch) / 60.0, n_close=len(rows),
                            min_miss_km=min([x["miss_km"] for x in rows], default=None), sum_pc=sum_pc,
                            open=(sum_pc < p.pc_maneuver) and all(x["miss_km"] > closure_km for x in rows),
                            approaches=rows[:12]))
    return results


# ----------------------------------------------------------------------
# Statistical flux along the trajectory
# ----------------------------------------------------------------------
def flux_along(env: Environment, ms: Mission, tau, r, v, ph, p: SimParams, sc_radius_m, shielded,
               cola_until: float, cola_ok: bool):
    """Collision rates [1/s] along the trajectory, split into tracked/untracked/small fragments."""
    rn = torch.linalg.norm(r, dim=-1)
    alt = rn - RE
    slat = r[:, 2] / rn
    cells = _cells(alt, slat)
    rho = env.density[:, cells]                                     # (5, n)
    ai = cells // N_LAT
    ER, ER2 = env.ER[:, ai], env.ER2[:, ai]
    Rs = sc_radius_m / 1000.0
    sig = math.pi * (Rs ** 2 + 2 * Rs * ER + ER2)
    # relative speed: spacecraft (horizontal + radial) vs circular objects in planes at angle theta
    rhat = r / rn[:, None]
    vr = (v * rhat).sum(-1)
    vh = torch.linalg.norm(v - vr[:, None] * rhat, dim=-1)
    hvec = torch.cross(r, v, dim=-1)
    hn = hvec / torch.linalg.norm(hvec, dim=-1, keepdim=True).clamp(min=1e-9)
    i_sc = torch.acos(hn[:, 2].clamp(-1, 1))
    O_sc = torch.atan2(hn[:, 0], -hn[:, 1])
    th = _plane_angles_vec(env, alt, i_sc, O_sc)
    vc = torch.sqrt(MU / rn)[:, None]
    vrel = torch.sqrt((vh[:, None] - vc * torch.cos(th)) ** 2 + (vc * torch.sin(th)) ** 2 + vr[:, None] ** 2).mean(1)
    vrel = torch.where(alt < 150, torch.zeros_like(vrel), vrel)

    u = p.sensor_upgrade
    tracked = rho[G_DEAD_T] * sig[G_DEAD_T] + rho[G_DEB_T] * sig[G_DEB_T] \
        + u * (rho[G_DEAD_U] * sig[G_DEAD_U] + rho[G_DEB_U] * sig[G_DEB_U])
    untracked = (1 - u) * (rho[G_DEAD_U] * sig[G_DEAD_U] + rho[G_DEB_U] * sig[G_DEB_U])
    active = rho[G_ACTIVE] * sig[G_ACTIVE] * 0.01
    # sub-catalogue lethal fragments
    d_cat, a = p.catalog_min_cm, p.size_exponent
    d_L = p.shield_lethal_cm if shielded else p.lethal_cm
    f_lethal = max(0.0, (d_cat / d_L) ** a - 1.0) if d_L < d_cat else 0.0
    small = (rho[G_DEB_T] + rho[G_DEB_U]) * f_lethal * math.pi * Rs ** 2 * p.critical_area

    # avoidance of tracked objects: launch-COLA during the screened part (if the window is open),
    # otherwise in-orbit avoidance with the fleet effectiveness of that band
    eta_tab, _, _, _ = avoidance_table(p, Rs)
    band_idx = torch.tensor([min(3, BANDS.index(band_of(float(h)))) if band_of(float(h)) in BANDS else 3
                             for h in alt.tolist()])
    eta_orbit = 0.5 * (eta_tab[band_idx, 0] + eta_tab[band_idx, 1])
    eta = torch.where(tau <= cola_until, torch.full_like(tau, 0.99 if cola_ok else 0.0), eta_orbit)
    lam_tracked = tracked * vrel * (1 - eta)
    lam_untracked = (untracked + active) * vrel
    lam_small = small * vrel
    return dict(vrel=vrel, tracked=lam_tracked, tracked_raw=tracked * vrel, untracked=lam_untracked,
                small=lam_small, alt=alt, density=rho.sum(0))


def _plane_angles_vec(env: Environment, alt, i_sc, O_sc, samples=48, seed=11):
    cat = env.cat
    el = cat.el
    ai_all = (torch.bucketize(el.a - RE, ALT_EDGES, right=True) - 1).clamp(0, env.n_alt - 1)
    order = torch.argsort(ai_all)
    srt = ai_all[order]
    ai = (torch.bucketize(alt, ALT_EDGES, right=True) - 1).clamp(0, env.n_alt - 1)
    lo = torch.searchsorted(srt, ai)
    hi = torch.searchsorted(srt, ai, right=True)
    empty = (hi - lo) < 4
    lo = torch.where(empty, lo.clamp(max=len(srt) - 64), lo)
    hi = torch.where(empty, lo + 64, hi)
    gen = torch.Generator().manual_seed(seed)
    uu = torch.rand(len(alt), samples, generator=gen, dtype=DTYPE)
    pick = order[(lo[:, None] + (uu * (hi - lo).clamp(min=1)[:, None]).long()).clamp(max=len(order) - 1)]
    i2, O2 = el.i[pick], el.raan[pick]
    cos_t = torch.cos(i_sc)[:, None] * torch.cos(i2) + torch.sin(i_sc)[:, None] * torch.sin(i2) * torch.cos(O_sc[:, None] - O2)
    return torch.acos(cos_t.clamp(-1, 1))


# ----------------------------------------------------------------------
def plan_launch(env: Environment, p: SimParams, target="GEO", site="kourou", target_alt=None, target_inc=None,
                parking_alt=250.0, window_start_h=0.0, window_min=60.0, window_step_min=3.0,
                sc_radius_m=2.0, sc_mass_kg=3000.0, shielded=True, vehicle_reliability=0.985,
                burn_reliability=0.998, close_km=5.0, closure_km=2.0):
    cat = env.cat
    tg = dict(TARGETS.get(target, TARGETS["GEO"]))
    if target_alt is not None:
        tg["alt"] = float(target_alt)
    if target_inc is not None:
        tg["inc"] = float(target_inc)
    st = SITES.get(site, SITES["kourou"])
    t0 = window_start_h * 3600.0
    offsets = torch.arange(0.0, window_min + 1e-9, window_step_min, dtype=DTYPE).tolist()
    missions = [Mission(t0 + o * 60.0, st, tg["alt"], tg["inc"], parking_alt) for o in offsets]

    win = window_scan(cat, missions, p, sc_radius_m, close_km, closure_km=closure_km)
    j_best = min(range(len(win)), key=lambda j: (not win[j]["open"], win[j]["sum_pc"], j))
    ms = missions[j_best]
    ms0 = missions[0]

    # --- trajectory samples for display & flux integration --------------------------------
    def grid(a, b, n):
        return torch.linspace(a, b, max(2, n), dtype=DTYPE)[:-1]
    taus = torch.cat([grid(0, ms.t_ascent_end, 110), grid(ms.t_ascent_end, ms.t_burn1, 140),
                      grid(ms.t_burn1, ms.t_burn2, 420) if ms.transfer_s > 0 else torch.zeros(0, dtype=DTYPE),
                      torch.linspace(ms.t_burn2, ms.t_end, 160, dtype=DTYPE)])
    r, v, ph = ms.state(taus)
    cola_until = ms.screen_end()

    def survival_profile(mission, rr, vv, phh, cola_ok, shield):
        fx = flux_along(env, mission, taus, rr, vv, phh, p, sc_radius_m, shield, cola_until, cola_ok)
        dt = torch.diff(taus, append=taus[-1:] + (taus[-1] - taus[-2]))
        lam = fx["tracked"] + fx["untracked"] + fx["small"]
        cum = torch.cumsum(lam * dt, 0)
        return fx, dt, lam, cum

    fx, dt, lam, cum = survival_profile(ms, r, v, ph, win[j_best]["open"], shielded)

    # vehicle / burn reliability as a step function of mission time
    rel = torch.ones_like(taus)
    rel = torch.where(taus >= ms.t_ascent_end, rel * vehicle_reliability, rel)
    if ms.transfer_s > 0:
        rel = torch.where(taus >= ms.t_burn1, rel * burn_reliability, rel)
        rel = torch.where(taus >= ms.t_burn2, rel * burn_reliability, rel)
    surv = rel * torch.exp(-cum)

    # --- phase table --------------------------------------------------------------------
    bounds = [(0, ms.t_ascent_end), (ms.t_ascent_end, ms.t_burn1), (ms.t_burn1, ms.t_burn2), (ms.t_burn2, ms.t_end)]
    phases = []
    for k, (a, b) in enumerate(bounds):
        if b - a <= 0:
            continue
        m = (taus >= a) & (taus < b) if k < 3 else (taus >= a)
        L = float((lam[m] * dt[m]).sum())
        Lt, Lu, Ls = [float((fx[x][m] * dt[m]).sum()) for x in ("tracked", "untracked", "small")]
        p_rel = vehicle_reliability if k == 0 else (burn_reliability if k in (2, 3) and ms.transfer_s > 0 else 1.0)
        alts = fx["alt"][m]
        phases.append(dict(name=PHASES[k], start_s=a, end_s=b, duration_s=b - a,
                           alt_min=float(alts.min()), alt_max=float(alts.max()),
                           p_hit=1 - math.exp(-L), p_hit_tracked=1 - math.exp(-Lt), p_hit_untracked=1 - math.exp(-Lu),
                           p_hit_small=1 - math.exp(-Ls), p_vehicle=p_rel, survival=p_rel * math.exp(-L),
                           mean_vrel=float(fx["vrel"][m].mean())))
    # --- band table ---------------------------------------------------------------------
    bands = []
    names = [band_of(float(h)) for h in fx["alt"].tolist()]
    for bname in ["LEO", "MEO", "GEO", "GRAVEYARD", "OPEN SPACE"]:
        m = torch.tensor([n == bname for n in names])
        if m.sum() == 0:
            bands.append(dict(band=bname, time_s=0.0, p_hit=0.0, crossings=0))
            continue
        L = float((lam[m] * dt[m]).sum())
        crossings = int(((m[1:].int() - m[:-1].int()) == 1).sum() + int(m[0]))
        bands.append(dict(band=bname, time_s=float(dt[m].sum()), p_hit=1 - math.exp(-L),
                          p_hit_small=1 - math.exp(-float((fx["small"][m] * dt[m]).sum())),
                          mean_vrel=float(fx["vrel"][m].mean()), mean_density=float(fx["density"][m].mean()),
                          crossings=crossings))

    # --- first year in the final orbit -------------------------------------------------
    nf = math.sqrt(MU / ms.rt ** 3)
    tt = torch.linspace(0, 2 * math.pi / nf, 64, dtype=DTYPE)
    rf, vf, phf = ms.state(ms.t_burn2 + tt)
    fxf = flux_along(env, ms, ms.t_burn2 + tt, rf, vf, phf, p, sc_radius_m, shielded, -1.0, False)
    lam_f = float((fxf["tracked"] + fxf["untracked"] + fxf["small"]).mean())
    p_year = 1 - math.exp(-lam_f * 365.25 * 86400)

    # --- comparison: launch at the start of the window, no shield --------------------------
    r0, v0, ph0 = ms0.state(taus)
    _, _, lam0, cum0 = survival_profile(ms0, r0, v0, ph0, False, False)
    worst_debris = 1 - math.exp(-float(cum0[-1]))

    # --- delta-v budget ------------------------------------------------------------------
    isp_us = 320.0
    dv_space = ms.dv1 + ms.dv2
    prop = sc_mass_kg * (math.exp(dv_space * 1000 / (isp_us * G0)) - 1)
    total = float(surv[-1])
    traj = dict(
        t_s=taus.tolist(), pos=r.flatten().tolist(), alt_km=fx["alt"].tolist(),
        speed_kms=torch.linalg.norm(v, dim=-1).tolist(), phase=ph.tolist(),
        survival=surv.tolist(), p_hit_cum=(1 - torch.exp(-cum)).tolist(),
        vrel_kms=fx["vrel"].tolist(),
    )
    events = [dict(t_s=0.0, name="Lift-off", detail=f"{st['name']}, azimuth {ms.azimuth_deg:.0f} deg"),
              dict(t_s=ms.t_ascent_end, name="Parking orbit insertion", detail=f"{parking_alt:.0f} km, i={math.degrees(ms.i0):.1f} deg")]
    if ms.transfer_s > 0:
        events += [dict(t_s=ms.t_burn1, name="Transfer burn", detail=f"dv {ms.dv1 * 1000:.0f} m/s at the equator crossing"),
                   dict(t_s=ms.t_burn2, name="Apogee burn" + (" + plane change" if ms.di > 1e-3 else ""),
                        detail=f"dv {ms.dv2 * 1000:.0f} m/s" + (f", {math.degrees(ms.di):.1f} deg plane change" if ms.di > 1e-3 else ""))]
    events.append(dict(t_s=cola_until, name="End of launch-COLA screening", detail="tracked objects screened up to here"))
    return dict(
        target=dict(key=target, **tg), site=dict(key=site, **st), parking_alt_km=parking_alt,
        launch_t_s=ms.t_launch, window_start_s=t0, best_offset_min=win[j_best]["offset_min"],
        azimuth_deg=ms.azimuth_deg, initial_inclination_deg=math.degrees(ms.i0), plane_change_deg=math.degrees(ms.di),
        times=dict(ascent_end=ms.t_ascent_end, burn1=ms.t_burn1, burn2=ms.t_burn2, end=ms.t_end, cola_until=cola_until),
        window=[{k: v for k, v in w.items() if k != "approaches"} for w in win],
        best_window_approaches=win[j_best]["approaches"], worst_window_approaches=max(win, key=lambda w: w["sum_pc"])["approaches"],
        trajectory=traj, events=events, phases=phases, bands=bands,
        dv=dict(ascent_kms=ms.dv_ascent, transfer_kms=ms.dv1, apogee_kms=ms.dv2, total_kms=ms.dv_ascent + dv_space,
                earth_rotation_bonus_kms=ms.v_rot, propellant_kg=prop, isp_s=isp_us, sc_mass_kg=sc_mass_kg),
        survival=dict(to_final_orbit=total, vehicle=vehicle_reliability * (burn_reliability ** 2 if ms.transfer_s > 0 else 1),
                      debris_trip=math.exp(-float(cum[-1])), first_year_in_orbit=1 - p_year,
                      mission_first_year=total * (1 - p_year),
                      naive_debris_trip=1 - worst_debris,
                      open_windows=sum(w["open"] for w in win), candidates=len(win)),
        settings=dict(shielded=shielded, sc_radius_m=sc_radius_m, close_km=close_km, closure_km=closure_km, window_min=window_min,
                      window_step_min=window_step_min, vehicle_reliability=vehicle_reliability,
                      burn_reliability=burn_reliability, detection_cm=detection_threshold_cm(p)),
    )
