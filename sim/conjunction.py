"""
Conjunction screening and probability of collision (Pc).

Algorithm for one target satellite against the whole catalogue:

1. Apogee/perigee filter - drop objects whose altitude range never overlaps.
2. Propagate target and candidates on a coarse time grid (analytic propagator).
3. A close approach is a local minimum of range: the range-rate (dr . dv)
   changes sign from negative to positive between two samples.
4. Refine each minimum with Newton iterations on the exact propagator to get
   the Time of Closest Approach (TCA) and miss distance.
5. Pc: combine both covariances at TCA, project onto the encounter (B-) plane
   perpendicular to the relative velocity, and integrate the 2-D Gaussian
   over the combined hard-body disc.
"""
from __future__ import annotations

import math

import torch

from .config import SimParams
from .data import BANDS, SIZES, STATUSES, Catalog
from .orbits import DTYPE, MU, AnalyticPropagator, rtn_basis, solve_kepler
from .policy import ACTIONS, decide, emr_j_per_g
from .uncertainty import covariance_eci, is_known, sigma_rtn


def pc_2d(miss, vrel, C, hbr, nr=12, nth=24):
    """Vectorised 2-D Pc. miss, vrel: (K,3) km, km/s. C: (K,3,3) km^2. hbr: (K,) km."""
    z = vrel / torch.linalg.norm(vrel, dim=-1, keepdim=True)
    m_perp = miss - (miss * z).sum(-1, keepdim=True) * z
    mlen = torch.linalg.norm(m_perp, dim=-1, keepdim=True)
    fallback = torch.cross(z, torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE).expand_as(z), dim=-1)
    x = torch.where(mlen > 1e-9, m_perp / mlen.clamp(min=1e-12), fallback / torch.linalg.norm(fallback, dim=-1, keepdim=True))
    y = torch.cross(z, x, dim=-1)
    P = torch.stack([x, y], dim=-2)                       # (K,2,3)
    C2 = P @ C @ P.transpose(-1, -2)                       # (K,2,2)
    C2 = C2 + torch.eye(2, dtype=DTYPE) * 1e-12
    inv = torch.linalg.inv(C2)
    det = torch.linalg.det(C2)
    j = torch.arange(nr, dtype=DTYPE)
    k = torch.arange(nth, dtype=DTYPE)
    rho = torch.sqrt((j + 0.5) / nr)[:, None]
    th = (2 * math.pi * (k + 0.5) / nth)[None, :]
    gx = (rho * torch.cos(th)).flatten()
    gy = (rho * torch.sin(th)).flatten()
    px = gx[None, :] * hbr[:, None] - mlen
    py = gy[None, :] * hbr[:, None]
    q = inv[:, 0, 0, None] * px ** 2 + 2 * inv[:, 0, 1, None] * px * py + inv[:, 1, 1, None] * py ** 2
    pdf = torch.exp(-0.5 * q) / (2 * math.pi * torch.sqrt(det))[:, None]
    pc = pdf.mean(-1) * math.pi * hbr ** 2
    sigma_b = torch.sqrt(torch.sqrt(det))                  # geometric-mean B-plane sigma
    pc_max = (hbr ** 2 / (math.e * mlen.squeeze(-1).clamp(min=1e-6) ** 2)).clamp(max=1.0)
    return pc.clamp(max=1.0), pc_max, sigma_b, mlen.squeeze(-1)


class _FastScreenProp:
    """Single-precision Kepler+J2 propagator with constants pre-cast (coarse screening only).

    Only the mean-anomaly accumulation is done in float64 (n*t reaches hundreds
    of radians); everything else runs in float32, which is ~5x faster on CPU and
    accurate to ~1 m - far below the screening slack.
    """

    def __init__(self, prop: AnalyticPropagator):
        el = prop.el
        f = torch.float32
        self.M0, self.Mdot = el.M0, prop.M_dot
        self.a, self.e = el.a.to(f), el.e.to(f)
        self.sq = torch.sqrt(1 - el.e ** 2).to(f)
        self.smu = torch.sqrt(MU * el.a).to(f)
        self.ci, self.si = torch.cos(el.i).to(f), torch.sin(el.i).to(f)
        self.O0, self.Od = torch.remainder(el.raan, 2 * math.pi).to(f), prop.raan_dot.to(f)
        self.w0, self.wd = torch.remainder(el.argp, 2 * math.pi).to(f), prop.argp_dot.to(f)

    def state(self, t64: torch.Tensor, kit: int):
        M = torch.remainder(self.M0 + self.Mdot * t64, 2 * math.pi).to(torch.float32)
        t = t64.to(torch.float32)
        E = solve_kepler(M, self.e.expand_as(M), iters=kit)
        cE, sE = torch.cos(E), torch.sin(E)
        r = self.a * (1 - self.e * cE)
        xp, yp = self.a * (cE - self.e), self.a * self.sq * sE
        vf = self.smu / r
        vxp, vyp = -vf * sE, vf * self.sq * cE
        O = self.O0 + self.Od * t
        w = self.w0 + self.wd * t
        cO, sO, cw, sw = torch.cos(O), torch.sin(O), torch.cos(w), torch.sin(w)
        Px, Py, Pz = cO * cw - sO * sw * self.ci, sO * cw + cO * sw * self.ci, sw * self.si
        Qx, Qy, Qz = -cO * sw - sO * cw * self.ci, -sO * sw + cO * cw * self.ci, cw * self.si
        pos = torch.stack([xp * Px + yp * Qx, xp * Py + yp * Qy, xp * Pz + yp * Qz], -1)
        vel = torch.stack([vxp * Px + vyp * Qx, vxp * Py + vyp * Qy, vxp * Pz + vyp * Qz], -1)
        return pos, vel


def _node_filter(el, idx, cand, p: SimParams):
    """Hoots-style orbit-geometry filter.

    Two non-coplanar orbits can only meet near their mutual line of nodes.  If
    the radial gap at both mutual nodes exceeds the screening distance (plus a
    margin for J2 drift of the node line during the horizon), the pair can be
    skipped.  Nearly coplanar pairs (relative inclination < 6 deg) are kept.
    """
    def plane(i, O):
        h = torch.stack([torch.sin(O) * torch.sin(i), -torch.cos(O) * torch.sin(i), torch.cos(i)], -1)
        Nn = torch.stack([torch.cos(O), torch.sin(O), torch.zeros_like(O)], -1)
        W = torch.cross(h, Nn, dim=-1)
        return h, Nn, W

    h1, N1, W1 = plane(el.i[idx:idx + 1], el.raan[idx:idx + 1])
    h2, N2, W2 = plane(el.i[cand], el.raan[cand])
    nline = torch.cross(h1.expand_as(h2), h2, dim=-1)
    s_rel = torch.linalg.norm(nline, dim=-1)               # sin(relative inclination)
    nhat = nline / s_rel.clamp(min=1e-12)[:, None]
    u1 = torch.atan2((nhat * W1).sum(-1), (nhat * N1).sum(-1))
    u2 = torch.atan2((nhat * W2).sum(-1), (nhat * N2).sum(-1))

    def radius(a, e, w, u):
        return a * (1 - e ** 2) / (1 + e * torch.cos(u - w))

    a1, e1, w1 = el.a[idx], el.e[idx], el.argp[idx]
    a2, e2, w2 = el.a[cand], el.e[cand], el.argp[cand]
    gap_p = (radius(a1, e1, w1, u1) - radius(a2, e2, w2, u2)).abs()
    gap_m = (radius(a1, e1, w1, u1 + math.pi) - radius(a2, e2, w2, u2 + math.pi)).abs()
    # node-line drift over the horizon (J2): ~2 deg/day upper bound in LEO
    du = math.radians(2.0) * p.horizon_hours / 24.0 + 0.01
    margin = p.screen_km + 3.0 + (a1 * e1 + a2 * e2) * du * 2
    keep = (torch.minimum(gap_p, gap_m) < margin) | (s_rel < math.sin(math.radians(6.0)))
    return cand[keep]


@torch.inference_mode()
def screen_target(cat: Catalog, idx: int, p: SimParams, max_results: int = 150):
    el = cat.el
    N = len(cat)
    pad = p.screen_km + 5.0
    peri = el.a * (1 - el.e)
    apo = el.a * (1 + el.e)
    mask = (peri <= apo[idx] + pad) & (apo >= peri[idx] - pad)
    mask[idx] = False
    cand = torch.nonzero(mask).squeeze(-1)
    n_apogee_filter = int(len(cand))
    cand = _node_filter(el, idx, cand, p)

    prop_c = AnalyticPropagator(el.index(cand), p.use_j2, p.use_drag, p.solar_flux)
    prop_t = AnalyticPropagator(el.index(torch.tensor([idx])), p.use_j2, p.use_drag, p.solar_flux)
    horizon = p.horizon_hours * 3600.0
    # step scales with the target's orbital period (GEO relative motion is slow)
    period = 2 * math.pi / math.sqrt(MU / float(el.a[idx]) ** 3)
    dt = float(min(900.0, p.screen_step_s * max(1.0, period / 5800.0)))
    times = torch.arange(0.0, horizon + dt, dt, dtype=DTYPE)
    e_max = float(torch.maximum(el.e[cand].max(), el.e[idx])) if len(cand) else 0.0
    kit = 4 if e_max < 0.05 else (6 if e_max < 0.3 else 12)
    fast_c, fast_t = _FastScreenProp(prop_c), _FastScreenProp(prop_t)

    found_obj, found_t, found_lin = [], [], []
    prev_f = None
    chunk = max(4, int(2.5e6 // max(1, len(cand))))
    for s in range(0, len(times), chunk):
        tc = times[s:s + chunk]
        rt, vt = fast_t.state(tc[:, None], kit)
        ro, vo = fast_c.state(tc[:, None], kit)
        dr = ro - rt
        dv = vo - vt
        f = (dr * dv).sum(-1)                              # (Tc, Nc)
        pieces = []
        if prev_f is not None:                             # boundary between chunks
            sb = (prev_f < 0) & (f[0] >= 0)
            if sb.any():
                oi = torch.nonzero(sb).squeeze(-1)
                pieces.append((oi, prev_dr[oi], prev_dv[oi], prev_t.expand(len(oi))))
        sign = (f[:-1] < 0) & (f[1:] >= 0)
        if sign.any():
            ti, oi = torch.nonzero(sign, as_tuple=True)
            pieces.append((oi, dr[ti, oi], dv[ti, oi], tc[ti]))
        for oi, d0, v0, t0 in pieces:
            tau = (-(d0 * v0).sum(-1) / (v0 * v0).sum(-1).clamp(min=1e-12)).clamp(0, dt)
            lin_miss = torch.linalg.norm(d0 + v0 * tau[:, None], dim=-1)
            keep = lin_miss < (p.screen_km * 3 + 20.0)
            found_obj.append(oi[keep])
            found_t.append(t0[keep] + tau[keep].to(DTYPE))
            found_lin.append(lin_miss[keep].to(DTYPE))
        prev_f, prev_dr, prev_dv, prev_t = f[-1], dr[-1], dv[-1], tc[-1]

    result = dict(candidates_screened=int(len(cand)), after_apogee_filter=n_apogee_filter,
                  catalogue=N, steps=int(len(times)), step_s=dt,
                  conjunctions=[], counts={})
    if not found_obj or sum(len(x) for x in found_obj) == 0:
        return result
    oi = torch.cat(found_obj)
    tca = torch.cat(found_t)
    obj = cand[oi]

    # Newton refinement on the exact propagator
    prop_o = AnalyticPropagator(el.index(obj), p.use_j2, p.use_drag, p.solar_flux)
    tgt_rep = torch.full_like(obj, idx)
    prop_tt = AnalyticPropagator(el.index(tgt_rep), p.use_j2, p.use_drag, p.solar_flux)
    for _ in range(4):
        r1, v1 = prop_tt.state(tca)
        r2, v2 = prop_o.state(tca)
        d, w = r2 - r1, v2 - v1
        tca = (tca - (d * w).sum(-1) / (w * w).sum(-1).clamp(min=1e-12)).clamp(0, horizon)
    r1, v1 = prop_tt.state(tca)
    r2, v2 = prop_o.state(tca)
    miss_vec = r2 - r1
    vrel = v2 - v1
    miss = torch.linalg.norm(miss_vec, dim=-1)
    keep = miss < p.screen_km
    if keep.sum() == 0:
        return result
    obj, tca, miss, miss_vec, vrel = obj[keep], tca[keep], miss[keep], miss_vec[keep], vrel[keep]
    r1, v1, r2, v2 = r1[keep], v1[keep], r2[keep], v2[keep]

    # covariances at TCA (state assumed updated at epoch)
    tgt_i = torch.full_like(obj, idx)
    a_dot_t = prop_tt.a_dot[keep]
    a_dot_o = prop_o.a_dot[keep]
    sR1, sT1, sN1 = sigma_rtn(el.index(tgt_i), cat.band[tgt_i], cat.size[tgt_i], tca, p, a_dot_t)
    sR2, sT2, sN2 = sigma_rtn(el.index(obj), cat.band[obj], cat.size[obj], tca, p, a_dot_o)
    C = covariance_eci(r1, v1, sR1, sT1, sN1) + covariance_eci(r2, v2, sR2, sT2, sN2)
    hbr = (cat.radius_m[idx] + cat.radius_m[obj] + p.hbr_pad_m) / 1000.0
    pc, pc_max, sigma_b, _ = pc_2d(miss_vec, vrel, C, hbr)

    # geometry in the target's RTN frame & encounter angle
    R, T, Nn = rtn_basis(r1, v1)
    rtn = torch.stack([(miss_vec * R).sum(-1), (miss_vec * T).sum(-1), (miss_vec * Nn).sum(-1)], -1)
    cosang = (v1 * v2).sum(-1) / (torch.linalg.norm(v1, dim=-1) * torch.linalg.norm(v2, dim=-1))
    angle = torch.rad2deg(torch.acos(cosang.clamp(-1, 1)))
    vrel_n = torch.linalg.norm(vrel, dim=-1)
    known = is_known(cat.tracked[obj], obj, p)

    order = torch.argsort(pc, descending=True)[:max_results]
    tgt_status = int(cat.status[idx])
    n_mean = math.sqrt(MU / float(el.a[idx]) ** 3)
    maneuverable = tgt_status == 0
    rows = []
    counts = {k: 0 for k in ACTIONS}
    for j in order.tolist():
        o = int(obj[j])
        m_t, m_o = float(cat.mass[idx]), float(cat.mass[o])
        emr = emr_j_per_g(min(m_t, m_o), max(m_t, m_o), float(vrel_n[j]))
        dec = decide(float(pc[j]), float(pc_max[j]), float(miss[j]), float(tca[j]), float(sigma_b[j]),
                     float(hbr[j]), SIZES[int(cat.size[o])], bool(known[j]), emr > 40.0,
                     maneuverable, n_mean, p, both_dead=(tgt_status != 0 and int(cat.status[o]) != 0))
        counts[dec["action"]] += 1
        rows.append(dict(
            index=o, id=str(cat.ids[o]), status=STATUSES[int(cat.status[o])], size=SIZES[int(cat.size[o])],
            band=BANDS[int(cat.band[o])], mass_kg=round(m_o, 2), known=bool(known[j]),
            tracked=bool(cat.tracked[o]),
            tca_h=round(float(tca[j]) / 3600, 4), miss_km=round(float(miss[j]), 4),
            miss_rtn_km=[round(float(x), 4) for x in rtn[j]], vrel_kms=round(float(vrel_n[j]), 3),
            angle_deg=round(float(angle[j]), 2), pc=float(pc[j]), pc_max=float(pc_max[j]),
            sigma_b_km=round(float(sigma_b[j]), 4), hbr_m=round(float(hbr[j]) * 1000, 2),
            emr_j_g=round(emr, 2), catastrophic=bool(emr > 40.0),
            pos_target=[round(float(x), 3) for x in r1[j]], pos_object=[round(float(x), 3) for x in r2[j]],
            **dec,
        ))
    result["conjunctions"] = rows
    result["counts"] = counts
    result["total_found"] = int(len(obj))
    return result
