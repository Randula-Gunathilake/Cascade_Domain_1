"""
Orbital Plasma-Beam Network: clearing one LEO shell of debris.

A constellation of beam stations is planted in the target shell (no launch modelled).
Each station carries
  * a LiDAR + camera head that detects untracked fragments, measures their size and
    shape (LiDAR point cloud) and classifies the material (image processing), giving
    a mass estimate that is shared with the whole network;
  * a pulsed plasma-ablation beam: the beam heats a spot on the fragment until a small
    plasma plume blows off; the recoil of that plume pushes the fragment.  The station
    fires only when the push points backwards along the fragment's motion, so every
    shot removes orbital speed.  When the perigee falls below ~200 km the atmosphere
    finishes the job and the fragment burns up.

The simulation is time-stepped and geometrically exact (PyTorch):
  every step propagates all stations and fragments (Kepler + J2), finds which
  fragments are inside LiDAR / beam range of which station during the step (linear
  relative motion inside the step), runs fire control (one target per station,
  priority = share of the remaining job this pass can finish), applies the impulse,
  converts the new state back to orbital elements, and records every event for the
  3-D playback.

Physics references (real-world seeds): laser ablation momentum coupling Cm of
20-100 uN/W measured in the lab (Phipps et al.), the L'ADROIT and ion-beam-shepherd
debris-removal studies, NASA breakup-model fragment sizes.
"""
from __future__ import annotations

import math

import torch

from .data import Catalog
from .orbits import DTYPE, MU, RE, AnalyticPropagator, Elements, true_to_mean

MATERIALS = [
    # name, density kg/m^3, prior share of fragments
    ("aluminium alloy", 2700.0, 0.55),
    ("composite (CFRP)", 1600.0, 0.25),
    ("insulation foil (MLI)", 250.0, 0.10),
    ("titanium / steel", 5500.0, 0.10),
]

DEFAULTS = dict(
    shell_center_km=800.0, shell_width_km=100.0,
    planes=8, per_plane=9, inclination_deg=82.0, phasing=1,
    beam_power_kw=250.0, coupling_uN_per_W=60.0, beam_range_km=200.0, divergence_urad=0.3,
    slew_s=4.0, min_dwell_s=2.0, retro_min=0.3,
    lidar_range_km=250.0, lidar_size_sigma=0.08, classify_accuracy=0.85,
    target_perigee_km=200.0, rotations=100, step_s=60.0, sample=4000, seed=7,
)


# ----------------------------------------------------------------------
# state <-> elements
# ----------------------------------------------------------------------
def rv_to_elements(r: torch.Tensor, v: torch.Tensor):
    """Classical elements from ECI state (vectorised, robust for circular/equatorial)."""
    rn = torch.linalg.norm(r, dim=-1)
    vn2 = (v * v).sum(-1)
    h = torch.cross(r, v, dim=-1)
    hn = torch.linalg.norm(h, dim=-1)
    hz = h[:, 2] / hn
    inc = torch.acos(hz.clamp(-1, 1))
    nvec = torch.stack([-h[:, 1], h[:, 0], torch.zeros_like(rn)], -1)
    nn = torch.linalg.norm(nvec, dim=-1)
    equatorial = nn < 1e-9 * hn
    xhat = torch.tensor([1.0, 0.0, 0.0], dtype=r.dtype).expand_as(r)
    node = torch.where(equatorial[:, None], xhat, nvec / nn.clamp(min=1e-30)[:, None])
    raan = torch.where(equatorial, torch.zeros_like(rn), torch.atan2(nvec[:, 1], nvec[:, 0]))
    rv = (r * v).sum(-1)
    evec = ((vn2 - MU / rn)[:, None] * r - rv[:, None] * v) / MU
    e = torch.linalg.norm(evec, dim=-1)
    a = 1.0 / (2.0 / rn - vn2 / MU)
    hhat = h / hn[:, None]
    def angle(p, q):      # signed in-plane angle from p to q around hhat
        return torch.atan2((torch.cross(p, q, dim=-1) * hhat).sum(-1), (p * q).sum(-1))
    circular = e < 1e-8
    argp = torch.where(circular, torch.zeros_like(e), angle(node, evec))
    u = angle(node, r)                      # argument of latitude
    nu = u - argp
    M = true_to_mean(nu, e)
    return a, e, inc, raan, argp, M


def perigee_alt(a, e):
    return a * (1 - e) - RE


def apogee_alt(a, e):
    return a * (1 + e) - RE


def dv_to_perigee(a, e, target_alt):
    """Retrograde delta-v [km/s] applied at apogee that lowers the perigee to target_alt."""
    ra = a * (1 + e)
    rt = RE + target_alt
    v_apo = torch.sqrt(MU * (2 / ra - 1 / a))
    v_new = torch.sqrt(MU * (2 / ra - 2 / (ra + rt)))
    return (v_apo - v_new).clamp(min=0)


def decay_days(perigee_km, apogee_km):
    """Rough time to re-entry once the perigee is low (King-Hele style scaling)."""
    return (2.0 * torch.exp((perigee_km - 180.0) / 45.0) * (1 + (apogee_km - perigee_km) / 1000.0)).clamp(0.2, 60.0)


# ----------------------------------------------------------------------
class PiecewiseOrbits:
    """Each object follows its current element set, referenced to its own epoch t_ref."""

    def __init__(self, el: Elements):
        self.a, self.e, self.i = el.a.clone(), el.e.clone(), el.i.clone()
        self.raan, self.argp, self.M = el.raan.clone(), el.argp.clone(), el.M0.clone()
        self.t_ref = torch.zeros_like(self.a)
        self._rates()

    def _rates(self, idx=None):
        el = Elements(self.a, self.e, self.i, self.raan, self.argp, self.M, torch.zeros_like(self.a))
        pr = AnalyticPropagator(el, use_j2=True, use_drag=False)
        self.Md, self.Od, self.wd = pr.M_dot, pr.raan_dot, pr.argp_dot

    def state(self, t, idx):
        """Lean Kepler state from the advanced angles (no propagator objects per step)."""
        dt = t - self.t_ref[idx]
        a, e, inc = self.a[idx], self.e[idx], self.i[idx]
        O = self.raan[idx] + self.Od[idx] * dt
        w = self.argp[idx] + self.wd[idx] * dt
        M = torch.remainder(self.M[idx] + self.Md[idx] * dt, 2 * math.pi)
        E = M + e * torch.sin(M)
        for _ in range(5):
            E = E - (E - e * torch.sin(E) - M) / (1 - e * torch.cos(E))
        cE, sE = torch.cos(E), torch.sin(E)
        sq = torch.sqrt(1 - e * e)
        xp, yp = a * (cE - e), a * sq * sE
        rr = a * (1 - e * cE)
        vf = torch.sqrt(MU * a) / rr
        vxp, vyp = -vf * sE, vf * sq * cE
        cO, sO, cw, sw, ci, si = torch.cos(O), torch.sin(O), torch.cos(w), torch.sin(w), torch.cos(inc), torch.sin(inc)
        P = torch.stack([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si], -1)
        Q = torch.stack([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si], -1)
        return xp[..., None] * P + yp[..., None] * Q, vxp[..., None] * P + vyp[..., None] * Q

    def update(self, idx, t, r, v):
        a, e, i, raan, argp, M = rv_to_elements(r, v)
        self.a[idx], self.e[idx], self.i[idx] = a, e, i
        self.raan[idx], self.argp[idx], self.M[idx] = raan, argp, M
        self.t_ref[idx] = t
        el = Elements(a, e, i, raan, argp, M, torch.zeros_like(a))
        pr = AnalyticPropagator(el, use_j2=True, use_drag=False)
        self.Md[idx], self.Od[idx], self.wd[idx] = pr.M_dot, pr.raan_dot, pr.argp_dot


def walker(planes, per_plane, phasing, inc_deg, alt_km):
    T = planes * per_plane
    k = torch.arange(T)
    p = k // per_plane
    j = k % per_plane
    raan = 2 * math.pi * p.to(DTYPE) / planes
    u = 2 * math.pi * j.to(DTYPE) / per_plane + 2 * math.pi * phasing * p.to(DTYPE) / T
    a = torch.full((T,), RE + alt_km, dtype=DTYPE)
    el = Elements(a, torch.zeros(T, dtype=DTYPE), torch.full((T,), math.radians(inc_deg), dtype=DTYPE),
                  raan, torch.zeros(T, dtype=DTYPE), u, torch.zeros(T, dtype=DTYPE))
    return el, p


def _interval_in_sphere(d0, w, R, half):
    """Time interval inside a sphere of radius R for linear motion d0 + w s, s in [-half, half]."""
    A = (w * w).sum(-1).clamp(min=1e-12)
    B = (d0 * w).sum(-1)
    C = (d0 * d0).sum(-1) - R ** 2
    disc = B * B - A * C
    ok = disc > 0
    sq = torch.sqrt(disc.clamp(min=0))
    s1 = (-B - sq) / A
    s2 = (-B + sq) / A
    lo = torch.maximum(s1, torch.full_like(s1, -half))
    hi = torch.minimum(s2, torch.full_like(s2, half))
    dur = torch.where(ok, (hi - lo).clamp(min=0), torch.zeros_like(s1))
    return dur, lo, hi


# ----------------------------------------------------------------------
def simulate(cat: Catalog, opts: dict | None = None):
    """Run the beam network. Single-threaded: the many small tensor ops are ~5x faster that way."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            return _simulate(cat, opts)
    finally:
        torch.set_num_threads(n_threads)


def _simulate(cat: Catalog, opts: dict | None = None):
    o = dict(DEFAULTS)
    o.update({k: v for k, v in (opts or {}).items() if k in DEFAULTS and v is not None})
    gen = torch.Generator().manual_seed(int(o["seed"]))
    el = cat.el
    alt = el.a - RE
    lo, hi = o["shell_center_km"] - o["shell_width_km"] / 2, o["shell_center_km"] + o["shell_width_km"] / 2
    pool = torch.nonzero((cat.status == 2) & (alt >= lo) & (alt < hi)).squeeze(-1)
    n_shell = len(pool)
    n_sim = min(int(o["sample"]), n_shell)
    pick = pool[torch.randperm(n_shell, generator=gen)[:n_sim]]
    weight = n_shell / max(n_sim, 1)

    orbits = PiecewiseOrbits(el.index(pick))
    base = dict(a=orbits.a.clone(), e=orbits.e.clone(), i=orbits.i.clone(), raan=orbits.raan.clone(),
                argp=orbits.argp.clone(), M=orbits.M.clone())
    m_true = cat.mass[pick].clone()
    d_true = cat.diameter_m[pick].clone()
    tracked = cat.tracked[pick].clone()
    # true material of every fragment (hidden from the stations)
    priors = torch.tensor([m[2] for m in MATERIALS], dtype=DTYPE)
    mat_true = torch.multinomial(priors, n_sim, replacement=True, generator=gen)
    # what the network knows
    known = tracked.clone()
    m_est_log = torch.where(tracked, torch.log(m_true) + 0.05 * torch.randn(n_sim, generator=gen, dtype=DTYPE),
                            torch.zeros(n_sim, dtype=DTYPE))
    looks = torch.where(tracked, torch.full((n_sim,), 4, dtype=torch.int64), torch.zeros(n_sim, dtype=torch.int64))
    t_detect = torch.where(tracked, torch.zeros(n_sim, dtype=DTYPE), torch.full((n_sim,), -1.0, dtype=DTYPE))
    doomed = torch.zeros(n_sim, dtype=torch.bool)
    t_doom = torch.full((n_sim,), -1.0, dtype=DTYPE)
    t_reentry = torch.full((n_sim,), -1.0, dtype=DTYPE)
    dv_given = torch.zeros(n_sim, dtype=DTYPE)
    n_shots = torch.zeros(n_sim, dtype=torch.int64)

    st_el, st_plane = walker(int(o["planes"]), int(o["per_plane"]), int(o["phasing"]), o["inclination_deg"], o["shell_center_km"])
    stations = PiecewiseOrbits(st_el)
    st_all = torch.arange(len(st_el))
    S = len(st_el)
    busy_until = torch.zeros(S, dtype=DTYPE)
    st_fire_s = torch.zeros(S, dtype=DTYPE)
    st_shots = torch.zeros(S, dtype=torch.int64)

    F = o["coupling_uN_per_W"] * 1e-6 * o["beam_power_kw"] * 1e3        # N on target (spot fully on target)
    R_beam, R_lidar = o["beam_range_km"], o["lidar_range_km"]
    dt = float(o["step_s"])
    half = dt / 2
    period = 2 * math.pi / math.sqrt(MU / (RE + o["shell_center_km"]) ** 3)
    n_steps = int(math.ceil(o["rotations"] * period / dt))
    R_search = max(R_beam, R_lidar) + 15.0 * half
    target = o["target_perigee_km"]

    segs = {k: [] for k in ("obj", "t", "a", "e", "i", "raan", "argp", "M")}
    shots = {k: [] for k in ("t", "dur", "station", "obj", "x", "y", "z", "dv", "retro", "range")}
    dets = {k: [] for k in ("t", "station", "obj", "range", "d_true", "d_est", "m_true", "m_est", "mat_true", "mat_est")}
    timeline = []
    energy_J = 0.0
    total_shots = [0]

    def snapshot(rot):
        removed = doomed.sum().item()
        reent = ((t_reentry >= 0) & (t_reentry <= t)).sum().item()
        unk = (~known & ~doomed).sum().item()
        timeline.append(dict(rotation=rot, t_h=t / 3600, remaining=(n_sim - removed) * weight,
                             doomed=removed * weight, reentered=reent * weight, unknown=unk * weight,
                             known_untracked=((~tracked) & known & ~doomed).sum().item() * weight,
                             shots=total_shots[0] * weight, energy_MWh=energy_J / 3.6e9))

    t = 0.0
    snapshot(0)
    next_rot = 1
    B = 8                                    # steps propagated together in one batched call
    dirty = torch.zeros(n_sim, dtype=torch.bool)
    step = 0
    while step < n_steps:
        nb = min(B, n_steps - step)
        tb = (torch.arange(step, step + nb, dtype=DTYPE) + 0.5) * dt
        step += nb
        act_b = torch.nonzero(~doomed).squeeze(-1)
        if len(act_b) == 0:
            break
        R_all, V_all = orbits.state(tb[:, None].expand(nb, len(act_b)), act_b)      # (nb, N, 3)
        RS, VS = stations.state(tb[:, None].expand(nb, S), st_all)                  # (nb, S, 3)
        D = torch.cdist(RS, R_all)                                                  # (nb, S, N)
        bi_all, si_all, oi_all = torch.nonzero(D < R_search + 60.0, as_tuple=True)
        dirty.zero_()
        for b in range(nb):
            t = float(tb[b])
            sel = bi_all == b
            si, oi = si_all[sel], oi_all[sel]
            obj = act_b[oi]
            live = ~doomed[obj]
            si, oi, obj = si[live], oi[live], obj[live]
            if len(si):
                r_o, v_o = R_all[b, oi].clone(), V_all[b, oi].clone()
                dm = dirty[obj]
                if dm.any():                # orbit changed earlier in this block: recompute exactly
                    rr, vv = orbits.state(torch.full((int(dm.sum()),), t, dtype=DTYPE), obj[dm])
                    r_o[dm], v_o[dm] = rr, vv
                d0 = r_o - RS[b, si]
                w = v_o - VS[b, si]
                # ---- LiDAR + camera: detect and measure untracked fragments ------------------
                r_det = R_lidar * (d_true[obj] / 0.10).clamp(0.3, 3.0) ** 0.5   # small fragments only seen closer
                dur_l, lo_l, hi_l = _interval_in_sphere(d0, w, r_det, half)
                look = (dur_l > 0) & ~tracked[obj] & (looks[obj] < 6)
                if look.any():
                    lk = torch.nonzero(look).squeeze(-1)
                    # one look per object per step
                    ob_l = obj[lk]
                    uniq, first = _first_unique(ob_l)
                    lk = lk[first]
                    ob_l = obj[lk]
                    rng = torch.linalg.norm(d0[lk] + w[lk] * ((lo_l[lk] + hi_l[lk]) / 2)[:, None], dim=-1)
                    sig = o["lidar_size_sigma"] * (1 + rng / R_lidar)
                    d_est = d_true[ob_l] * torch.exp(sig * torch.randn(len(ob_l), generator=gen, dtype=DTYPE))
                    correct = torch.rand(len(ob_l), generator=gen, dtype=DTYPE) < o["classify_accuracy"]
                    wrong = torch.multinomial(priors, len(ob_l), replacement=True, generator=gen)
                    mat_est = torch.where(correct, mat_true[ob_l], wrong)
                    dens = torch.tensor([m[1] for m in MATERIALS], dtype=DTYPE)
                    shape = torch.exp(0.15 * torch.randn(len(ob_l), generator=gen, dtype=DTYPE))
                    m_look = m_true[ob_l] * (dens[mat_est] / dens[mat_true[ob_l]]) * (d_est / d_true[ob_l]) ** 3 * shape
                    n_prev = looks[ob_l].to(DTYPE)
                    m_est_log[ob_l] = (m_est_log[ob_l] * n_prev + torch.log(m_look)) / (n_prev + 1)   # network fuses looks
                    looks[ob_l] += 1
                    newly = ~known[ob_l]
                    if newly.any():
                        nl = torch.nonzero(newly).squeeze(-1)
                        known[ob_l[nl]] = True
                        t_detect[ob_l[nl]] = t + lo_l[lk[nl]]
                        for key, val in (("t", t + lo_l[lk[nl]]), ("station", si[lk[nl]]), ("obj", ob_l[nl]), ("range", rng[nl]),
                                         ("d_true", d_true[ob_l[nl]]), ("d_est", d_est[nl]), ("m_true", m_true[ob_l[nl]]),
                                         ("m_est", m_look[nl]), ("mat_true", mat_true[ob_l[nl]]), ("mat_est", mat_est[nl])):
                            dets[key].append(val)
                # ---- beam fire control -------------------------------------------------------
                dur_b, lo_b, hi_b = _interval_in_sphere(d0, w, R_beam, half)
                s_mid = (lo_b + hi_b) / 2
                los = d0 + w * s_mid[:, None]
                rng_b = torch.linalg.norm(los, dim=-1).clamp(min=1e-3)
                uhat = los / rng_b[:, None]
                vhat = v_o / torch.linalg.norm(v_o, dim=-1, keepdim=True)
                retro = -(uhat * vhat).sum(-1)
                free = busy_until[si] <= t - half
                ok = (dur_b >= o["min_dwell_s"]) & known[obj] & (retro >= o["retro_min"]) & free
                if ok.any():
                    c = torch.nonzero(ok).squeeze(-1)
                    cobj = obj[c]
                    m_est = torch.exp(m_est_log[cobj])
                    spot = o["divergence_urad"] * 1e-6 * rng_b[c] * 1000                  # spot diameter [m]
                    eff = ((d_true[cobj] / spot) ** 2).clamp(max=1.0)                     # share of beam on target
                    need = dv_to_perigee(orbits.a[cobj], orbits.e[cobj], target) * 1000   # m/s still required
                    can = F * eff * dur_b[c] * retro[c] / m_est                            # m/s this pass (as planned)
                    prio = (can / need.clamp(min=1e-3)).clamp(max=1.0) + 1e-3 * retro[c]
                    # best target per station, each fragment engaged by at most one station per step
                    order = torch.argsort(prio, descending=True)
                    c, cobj, prio, can, need, eff = c[order], cobj[order], prio[order], can[order], need[order], eff[order]
                    _, f1 = _first_unique(si[c])
                    c, cobj, can, need, eff, m_est = c[f1], cobj[f1], can[f1], need[f1], eff[f1], torch.exp(m_est_log[cobj[f1]])
                    _, f2 = _first_unique(cobj)
                    c, cobj, can, need, eff, m_est = c[f2], cobj[f2], can[f2], need[f2], eff[f2], m_est[f2]
                    # fire only as long as the (estimated) job requires, plus 10 %
                    t_need = need * m_est / (F * eff * retro[c]).clamp(min=1e-9) * 1.1
                    fire = torch.minimum(dur_b[c], t_need)
                    dv_true = F * eff * fire / m_true[cobj] / 1000.0                      # km/s along the beam
                    t_mid = t + s_mid[c]
                    r1, v1 = orbits.state(t_mid, cobj)
                    v1 = v1 + dv_true[:, None] * uhat[c]
                    orbits.update(cobj, t_mid, r1, v1)
                    dirty[cobj] = True
                    dv_given[cobj] += dv_true * 1000
                    n_shots[cobj] += 1
                    st = si[c]
                    busy_until[st] = t_mid + fire / 2 + (weight - 1) * fire + o["slew_s"]
                    st_fire_s[st] += fire * weight
                    st_shots[st] += 1
                    total_shots[0] += len(st)
                    energy_J += float((fire * o["beam_power_kw"] * 1e3).sum()) * weight
                    for key, val in (("t", t_mid), ("dur", fire), ("station", st), ("obj", cobj), ("x", r1[:, 0]), ("y", r1[:, 1]),
                                     ("z", r1[:, 2]), ("dv", dv_true * 1000 * retro[c]), ("retro", retro[c]), ("range", rng_b[c])):
                        shots[key].append(val)
                    for key, val in (("obj", cobj), ("t", t_mid), ("a", orbits.a[cobj]), ("e", orbits.e[cobj]), ("i", orbits.i[cobj]),
                                     ("raan", orbits.raan[cobj]), ("argp", orbits.argp[cobj]), ("M", orbits.M[cobj])):
                        segs[key].append(val)
                    hp = perigee_alt(orbits.a[cobj], orbits.e[cobj])
                    down = hp <= target + 5
                    if down.any():
                        dn = cobj[down]
                        doomed[dn] = True
                        t_doom[dn] = t_mid[down]
                        t_reentry[dn] = t_mid[down] + decay_days(hp[down], apogee_alt(orbits.a[dn], orbits.e[dn])) * 86400
            if t >= next_rot * period:
                snapshot(next_rot)
                next_rot += 1
    while next_rot <= o["rotations"]:
        t = next_rot * period
        snapshot(next_rot)
        next_rot += 1

    cat_ = lambda d: {k: (torch.cat(v).tolist() if v else []) for k, v in d.items()}
    shots_l, dets_l, segs_l = cat_(shots), cat_(dets), cat_(segs)

    # ---- summary ---------------------------------------------------------------------
    def rot_to(frac):
        for row in timeline:
            if row["doomed"] >= frac * n_shell:
                return row["rotation"]
        return None
    m_t = torch.tensor(dets_l["m_true"], dtype=DTYPE)
    m_e = torch.tensor(dets_l["m_est"], dtype=DTYPE)
    err = (m_e / m_t - 1).abs() if len(m_t) else torch.zeros(0, dtype=DTYPE)
    fused_err = (torch.exp(m_est_log[~tracked & known]) / m_true[~tracked & known] - 1).abs()
    left = ~doomed
    heavy = left & (m_true > 20)
    summary = dict(
        shell_lo_km=lo, shell_hi_km=hi, fragments_in_shell=n_shell, simulated=n_sim, weight=weight,
        stations=S, period_min=period / 60, rotations=o["rotations"], days=o["rotations"] * period / 86400,
        force_N=F, removed=int(doomed.sum()) * weight, removed_share=float(doomed.float().mean()),
        remaining=int(left.sum()) * weight, remaining_heavy=int(heavy.sum()) * weight,
        rotations_to_50=rot_to(0.5), rotations_to_90=rot_to(0.9), rotations_to_99=rot_to(0.99),
        untracked_total=int((~tracked).sum()) * weight, untracked_detected=int((~tracked & known).sum()) * weight,
        untracked_removed=int((~tracked & doomed).sum()) * weight,
        shots=len(shots_l["t"]) * weight, energy_MWh=energy_J / 3.6e9,
        mean_dv_per_fragment=float(dv_given[doomed].mean()) if doomed.any() else 0.0,
        mean_shots_per_fragment=float(n_shots[doomed].float().mean()) if doomed.any() else 0.0,
        mass_error_single_look=float(err.median()) if len(err) else None,
        mass_error_fused=float(fused_err.median()) if len(fused_err) else None,
        reentry_days_median=float(((t_reentry[doomed] - t_doom[doomed]) / 86400).median()) if doomed.any() else None,
        station_duty=float((st_fire_s / (o["rotations"] * period)).mean()),
    )
    # removal by mass class (who is left for the tugs)
    bins = [0, 0.5, 2, 5, 20, 1e9]
    names = ["< 0.5 kg", "0.5-2 kg", "2-5 kg", "5-20 kg", "> 20 kg"]
    by_mass = []
    for k in range(5):
        m = (m_true >= bins[k]) & (m_true < bins[k + 1])
        by_mass.append(dict(cls=names[k], total=int(m.sum()) * weight, removed=int((m & doomed).sum()) * weight))
    summary["by_mass"] = by_mass

    return dict(
        options=o, summary=summary, timeline=timeline,
        stations=dict(a=st_el.a.tolist(), e=st_el.e.tolist(), i=st_el.i.tolist(), raan=st_el.raan.tolist(),
                      argp=st_el.argp.tolist(), M0=st_el.M0.tolist(), plane=st_plane.tolist(),
                      fire_share=(st_fire_s / (o["rotations"] * period)).tolist(), shots=(st_shots * weight).tolist()),
        objects=dict(index=pick.tolist(), id=[str(cat.ids[int(k)]) for k in pick], tracked=tracked.tolist(),
                     mass=m_true.tolist(), mass_est=torch.exp(m_est_log).tolist(), size_m=d_true.tolist(),
                     t_detect=t_detect.tolist(), t_doom=t_doom.tolist(), t_reentry=t_reentry.tolist(),
                     shots=n_shots.tolist(), dv=dv_given.tolist(),
                     a=base["a"].tolist(), e=base["e"].tolist(), i=base["i"].tolist(), raan=base["raan"].tolist(),
                     argp=base["argp"].tolist(), M=base["M"].tolist()),
        segments=segs_l, shots=shots_l, detections=dets_l, materials=[m[0] for m in MATERIALS],
    )


def _first_unique(x: torch.Tensor):
    """Indices of the first occurrence of each value in x (order preserved)."""
    if len(x) == 0:
        return x, x
    order = torch.argsort(x, stable=True)
    xs = x[order]
    keep = torch.ones_like(xs, dtype=torch.bool)
    keep[1:] = xs[1:] != xs[:-1]
    first = order[keep]
    first = torch.sort(first).values
    return x[first], first
