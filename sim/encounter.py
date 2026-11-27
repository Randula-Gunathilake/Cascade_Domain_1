"""
Encounter lab: "a small / medium / large piece of debris is coming - what do we do?"

Builds a single synthetic close approach against a chosen satellite, computes
the probability of collision with the covariance model, applies the playbook
decision, simulates the response (avoidance burn via Clohessy-Wiltshire
relative motion, protective attitude, or nothing), and returns everything the
3-D viewer needs to animate it.
"""
from __future__ import annotations

import math

import torch

from .config import SimParams
from .conjunction import pc_2d
from .data import BANDS, SIZES, STATUSES, Catalog
from .orbits import DTYPE, MU, AnalyticPropagator, rtn_basis
from .policy import ACTIONS, SIZE_PLAYBOOK, decide, emr_j_per_g, sbm_fragments
from .uncertainty import covariance_eci, detection_threshold_cm, sigma_rtn

PRESETS = {
    "small": dict(label="2 cm fragment", diameter_m=0.02, mass_kg=0.0069, catalogue_size=0),
    "medium": dict(label="30 cm fragment", diameter_m=0.30, mass_kg=3.2, catalogue_size=1),
    "large": dict(label="Dead 2.5 t satellite", diameter_m=3.0, mass_kg=2500.0, catalogue_size=2, radius_m=2.3),
}


def _rot(axis, angle):
    """Rodrigues rotation matrix about unit axis (3,)"""
    a = axis / torch.linalg.norm(axis)
    K = torch.tensor([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=DTYPE)
    return torch.eye(3, dtype=DTYPE) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def run_encounter(cat: Catalog, idx: int, size_class: str, p: SimParams, lead_h: float = 24.0,
                  miss_m: float = 120.0, angle_deg: float = 85.0, tracked: bool | None = None,
                  shielded: bool | None = None):
    preset = PRESETS[size_class]
    if shielded is None:
        shielded = p.shield_fraction > 0
    el = cat.el
    tca = lead_h * 3600.0
    prop = AnalyticPropagator(el.index(torch.tensor([idx])), p.use_j2, p.use_drag, p.solar_flux)
    r_t, v_t = prop.state(tca)
    r_t, v_t = r_t[0], v_t[0]
    R, T, N = rtn_basis(r_t, v_t)

    # debris velocity: target velocity rotated about the radial axis by the encounter angle
    v_d = _rot(R, math.radians(angle_deg)) @ v_t
    v_rel = v_d - v_t
    z = v_rel / torch.linalg.norm(v_rel)
    # miss direction: mostly radial, made perpendicular to the relative velocity
    mdir = R - (R @ z) * z
    mdir = mdir / torch.linalg.norm(mdir)
    miss_vec = mdir * (miss_m / 1000.0)
    r_d = r_t + miss_vec

    det_cm = detection_threshold_cm(p)
    if tracked is None:
        tracked = preset["diameter_m"] * 100 >= det_cm
    r_obj = preset.get("radius_m", preset["diameter_m"] / 2)
    hbr_km = (float(cat.radius_m[idx]) + r_obj + p.hbr_pad_m) / 1000.0

    # covariance at decision time = lead time of the warning
    band_t = cat.band[idx:idx + 1]
    size_t = cat.size[idx:idx + 1]
    sR1, sT1, sN1 = sigma_rtn(el.index(torch.tensor([idx])), band_t, size_t, tca, p, prop.a_dot)
    sz_o = torch.tensor([preset["catalogue_size"]])
    sR2, sT2, sN2 = sigma_rtn(el.index(torch.tensor([idx])), band_t, sz_o, tca, p, prop.a_dot)
    C = covariance_eci(r_t[None], v_t[None], sR1, sT1, sN1) + covariance_eci(r_d[None], v_d[None], sR2, sT2, sN2)
    pc, pc_max, sigma_b, _ = pc_2d(miss_vec[None], v_rel[None], C, torch.tensor([hbr_km], dtype=DTYPE))
    pc, pc_max, sigma_b = float(pc[0]), float(pc_max[0]), float(sigma_b[0])

    vrel = float(torch.linalg.norm(v_rel))
    m_t = float(cat.mass[idx])
    emr = emr_j_per_g(min(m_t, preset["mass_kg"]), max(m_t, preset["mass_kg"]), vrel)
    n = math.sqrt(MU / float(el.a[idx]) ** 3)
    maneuverable = int(cat.status[idx]) == 0
    dec = decide(pc, pc_max, miss_m / 1000, tca, sigma_b, hbr_km, size_class, tracked, emr > 40.0,
                 maneuverable, n, p)

    # ---------------- response -----------------------------------------------------
    after_miss = miss_vec.clone()
    burn = None
    if dec["action"] == "MANEUVER":
        # Manoeuvre planning: search the smallest burn (both directions, along-track and
        # radial) that brings Pc below a tenth of the threshold, using CW relative motion.
        tau = max(tca - 3600.0, 600.0)     # burn 1 h after the decision
        dvs = torch.logspace(-7.3, -2.3, 120, dtype=DTYPE)       # 0.05 mm/s .. 5 m/s (km/s)
        cands, meta = [], []
        for kind in ("along-track", "radial"):
            for sgn in (1.0, -1.0):
                d = sgn * dvs
                if kind == "radial":
                    dx, dy = d / n * math.sin(n * tau), 2 * d / n * (math.cos(n * tau) - 1)
                else:
                    dx, dy = 2 * d / n * (1 - math.cos(n * tau)), 4 * d / n * torch.sin(torch.tensor(n * tau)) - 3 * d * tau
                dvec = dx[:, None] * R + dy[:, None] * T
                cands.append(miss_vec[None] - dvec)               # satellite moves by dvec
                meta += [(kind, sgn, float(v), dvec[i]) for i, v in enumerate(dvs)]
        cand = torch.cat(cands)
        Cn = C.expand(len(cand), 3, 3)
        pcs, _, _, _ = pc_2d(cand, v_rel[None].expand_as(cand), Cn, torch.full((len(cand),), hbr_km, dtype=DTYPE))
        goal = dec["threshold"] / 10.0
        ok = torch.nonzero(pcs <= goal).squeeze(-1)
        if len(ok):
            cost = torch.tensor([meta[i][2] for i in ok.tolist()], dtype=DTYPE)
            j = int(ok[torch.argmin(cost)])
        else:
            j = int(torch.argmin(pcs))
        kind, sgn, dvv, dvec = meta[j]
        after_miss = cand[j]
        dec["dv_ms"] = dvv * 1000.0
        dec["burn"] = kind
        burn = dict(dv_ms=dvv * 1000.0, direction=("+" if sgn > 0 else "-") + kind, lead_s=tau,
                    goal_pc=goal, reached=bool(len(ok) > 0),
                    displacement_km=[float(dvec @ R), float(dvec @ T), float(dvec @ N)],
                    prop_kg_per_t=1000 * (1 - math.exp(-dvv * 1000.0 / (220 * 9.80665))))
    pc_after, _, _, miss_perp_after = pc_2d(after_miss[None], v_rel[None], C, torch.tensor([hbr_km], dtype=DTYPE))
    pc_after = float(pc_after[0])

    # consequence if it hits
    n10, catastrophic = sbm_fragments(m_t, preset["mass_kg"], vrel, 0.10)
    n1, _ = sbm_fragments(m_t, preset["mass_kg"], vrel, 0.01)
    d_cm = preset["diameter_m"] * 100
    shield_stops = shielded and d_cm < p.shield_lethal_cm
    if size_class == "small":
        loss_hit_now = p.critical_area if d_cm >= p.lethal_cm else 0.0
        loss_hit_resp = 0.0 if shield_stops else loss_hit_now
        if dec["action"] == "SHIELD_ATTITUDE" and not shield_stops:
            loss_hit_resp = loss_hit_now * 0.5   # minimum cross-section attitude
    else:
        loss_hit_now = 1.0
        loss_hit_resp = 0.6 if dec["action"] == "SHIELD_ATTITUDE" else 1.0

    # relative trajectory (debris in target RTN frame, km) for animation, +-90 s around TCA
    ts = torch.linspace(-90, 90, 61, dtype=DTYPE)
    to_rtn = lambda vecs: torch.stack([vecs @ R, vecs @ T, vecs @ N], -1)
    path_before = to_rtn(miss_vec[None] + ts[:, None] * v_rel[None])
    path_after = to_rtn(after_miss[None] + ts[:, None] * v_rel[None])

    # B-plane covariance ellipse (2-sigma) in RTN coordinates
    x = mdir
    y = torch.cross(z, x, dim=-1)
    P2 = torch.stack([x, y])
    C2 = P2 @ C[0] @ P2.T
    ev, evec = torch.linalg.eigh(C2)
    ell = []
    for k in range(48):
        a = 2 * math.pi * k / 48
        pt2 = evec @ (2 * ev.clamp(min=0).sqrt() * torch.tensor([math.cos(a), math.sin(a)], dtype=DTYPE))
        pt3 = pt2[0] * x + pt2[1] * y
        ell.append([float(pt3 @ R), float(pt3 @ T), float(pt3 @ N)])

    return dict(
        target=dict(index=idx, id=str(cat.ids[idx]), band=BANDS[int(cat.band[idx])],
                    status=STATUSES[int(cat.status[idx])], mass_kg=m_t, radius_m=float(cat.radius_m[idx]),
                    alt_km=float(el.a[idx]) - 6378.137),
        debris=dict(size_class=size_class, tracked=bool(tracked), detection_threshold_cm=det_cm, **preset),
        geometry=dict(lead_h=lead_h, miss_m=miss_m, angle_deg=angle_deg, vrel_kms=vrel,
                      v_rel_rtn=[float(v_rel @ R), float(v_rel @ T), float(v_rel @ N)],
                      miss_rtn_km=[float(miss_vec @ R), float(miss_vec @ T), float(miss_vec @ N)]),
        risk=dict(pc=pc, pc_max=pc_max, sigma_b_m=sigma_b * 1000, hbr_m=hbr_km * 1000, pc_after=pc_after,
                  miss_after_m=float(miss_perp_after[0]) * 1000,
                  p_loss_before=pc * loss_hit_now, p_loss_after=pc_after * loss_hit_resp,
                  p_loss_given_hit_before=loss_hit_now, p_loss_given_hit_after=loss_hit_resp),
        consequence=dict(emr_j_g=emr, catastrophic=bool(catastrophic), fragments_10cm=int(n10), fragments_1cm=int(n1),
                         shield_stops=bool(shield_stops), shielded=bool(shielded), energy_mj=0.5 * preset["mass_kg"] * (vrel * 1000) ** 2 / 1e6),
        decision=dict(**dec, **ACTIONS[dec["action"]]),
        burn=burn,
        animation=dict(t_s=ts.tolist(), before=path_before.tolist(), after=path_after.tolist(), ellipse_2sigma=ell),
        playbook=SIZE_PLAYBOOK[size_class],
    )
