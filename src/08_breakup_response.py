"""Live drill: the most dangerous derelict breaks up without warning. How fast can the fleet respond?

1. The #1 cleanup target (from 04) is hit by a 5 kg fragment at t = 0. The NASA breakup model
   gives the number of fragments >= 10 cm; each gets a log-normal velocity kick, isotropic in
   direction (median ~100 m/s, typical for collision fragments of this size).
2. New fragments are tracked with large uncertainty at first (sigma 1 km; sensors need time).
3. Every active LEO satellite is screened against the cloud for the next 6 hours.
4. Satellites at Pc >= 1e-6 get an avoidance burn from the planner. A burn can only start after
   the cloud is detected and catalogued (T_DETECT); encounters sooner than that cannot be dodged,
   which is why removing the derelict *before* it breaks matters.

Outputs outputs/breakup_drill.json, outputs/breakup_threats.csv, outputs/breakup_fragments.csv
"""
import importlib
import json
import time

import numpy as np
import pandas as pd

from orbital import (OUT, PC_MANEUVER, breakup_fragments, collision_pc, elements, hard_body_radius_m,
                     load, propagate, rv_to_elements, sigma_km)

planner = importlib.import_module("03_maneuver_planner")
screen = importlib.import_module("02_conjunction_screen").screen

HOURS = 6.0
T_DETECT = 20 * 60          # s until the new cloud is detected and catalogued well enough to act on
SIGMA_FRAG_KM = 1.0
IMPACTOR_KG = 5.0


def make_cloud(parent_row, el_parent, rng):
    n_frag = int(breakup_fragments(parent_row.mass_kg + IMPACTOR_KG))
    n_small = int(breakup_fragments(parent_row.mass_kg + IMPACTOR_KG, lc_m=0.01)) - n_frag
    r0, v0 = propagate(el_parent, 0.0)
    dv_ms = 10 ** rng.normal(2.0, 0.4, n_frag)
    d = rng.normal(size=(n_frag, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    v = v0 + d * dv_ms[:, None] / 1000
    el = rv_to_elements(np.repeat(r0, n_frag, 0), v, 0.0)
    # fragment masses: power-law share of the parent mass (10 cm class ~ 0.05-50 kg)
    mass = np.clip(parent_row.mass_kg * rng.pareto(1.5, n_frag) / n_frag, 0.05, 200)
    perigee = el["a"] * (1 - el["e"]) - 6378.137
    keep = (perigee > 100) & (el["e"] < 0.9)
    el = {k: v_[keep] for k, v_ in el.items()}
    return el, mass[keep], dv_ms[keep], n_frag, n_small, int((~keep).sum())


def main(seed=7):
    rng = np.random.default_rng(seed)
    df = load()
    el = elements(df)
    targets = pd.read_csv(OUT / "cleanup_targets.csv")
    pid = targets.satellite_id.iat[0]
    p_idx = int(np.flatnonzero(df.satellite_id.to_numpy() == pid)[0])
    parent = df.iloc[p_idx]
    print(f"breakup of {pid}: {parent.mass_kg:.0f} kg {parent.purpose} sat at {parent.altitude_km:.0f} km, "
          f"{parent.inclination_deg:.1f} deg")

    tic = time.time()
    el_f, m_f, dv_f, n_frag, n_small, reentered = make_cloud(parent, {k: v[[p_idx]] for k, v in el.items()}, rng)
    nf = len(m_f)
    print(f"{n_frag} fragments >=10 cm ({reentered} re-enter at once), ~{n_small:,} lethal 1-10 cm untrackable")

    act = np.flatnonzero(df.status.to_numpy() == "active")
    el_act = {k: v[act] for k, v in el.items()}
    enc = screen(el_f, None, 0.0, HOURS * 3600, 10.0, report_km=10.0, el_prim=el_act, log_every=360)
    t_screen = time.time() - tic

    a_i, f_j = act[enc[:, 0].astype(int)], enc[:, 1].astype(int)
    st, tr, mass = df.status.to_numpy(), df.tracked.to_numpy(), df.mass_kg.to_numpy()
    hbr = (hard_body_radius_m(mass[a_i], st[a_i]) + hard_body_radius_m(m_f[f_j], "debris")) / 1000
    sig = np.hypot(sigma_km(st[a_i], tr[a_i]), SIGMA_FRAG_KM)
    pc = collision_pc(enc[:, 3], hbr, sig)
    thr = pd.DataFrame({"active_idx": a_i, "frag": f_j, "tca_s": enc[:, 2], "miss_km": enc[:, 3],
                        "vrel_kms": enc[:, 4], "hbr_km": hbr, "sigma_km": sig, "pc": pc})
    thr["satellite_id"] = df.satellite_id.to_numpy()[a_i]
    risky = thr[thr.pc >= PC_MANEUVER].sort_values("tca_s").copy()
    print(f"{len(thr)} passes < 10 km in {HOURS:.0f} h, {len(risky)} at Pc >= 1e-6 "
          f"({risky.satellite_id.nunique()} satellites)")

    # combined catalogue so the standard planner can be reused unchanged
    frag_df = pd.DataFrame({"satellite_id": [f"FRAG-{k:05d}" for k in range(nf)], "status": "debris",
                            "mass_kg": m_f, "size_class": "small", "tracked": True})
    df2 = pd.concat([df[["satellite_id", "status", "mass_kg", "size_class", "tracked"]], frag_df], ignore_index=True)
    el2 = {k: np.r_[el[k], el_f[k]] for k in el}
    conj = pd.DataFrame({"i": risky.active_idx.to_numpy(), "j": len(df) + risky.frag.to_numpy(),
                         "tca_s": risky.tca_s.to_numpy(), "hbr_km": risky.hbr_km.to_numpy(),
                         "sigma_km": risky.sigma_km.to_numpy()}, index=risky.index)

    tic2 = time.time()
    cand = planner.plan(df2, el2, conj) if len(conj) else pd.DataFrame()
    if len(cand):
        cand = cand[cand.tca - cand.tau >= T_DETECT]           # cannot burn before the cloud is known
        best = cand.sort_values("prop_kg").groupby("cid").head(1)
        best = planner.correct_burns(el2, best)
    else:
        best = pd.DataFrame(columns=["cid", "dv_ms", "lead_orbits", "true_miss_km", "D_km", "power"])
    t_plan = time.time() - tic2

    risky["dodged"] = risky.index.isin(best.cid)
    risky["too_soon"] = ~risky.dodged & (risky.tca_s < T_DETECT + 0.25 * 5800)
    risky = risky.merge(best[["cid", "dv_ms", "lead_orbits", "power"]], left_index=True, right_on="cid", how="left")
    risky.to_csv(OUT / "breakup_threats.csv", index=False)
    pd.DataFrame({"frag": range(nf), "mass_kg": m_f, "kick_ms": dv_f,
                  "perigee_km": el_f["a"] * (1 - el_f["e"]) - 6378.137,
                  "apogee_km": el_f["a"] * (1 + el_f["e"]) - 6378.137}).to_csv(OUT / "breakup_fragments.csv", index=False)

    # what if the derelict had been removed first: expected collisions avoided
    exp_hits_6h = float(thr.pc.sum())
    hours = np.array([1, 2, 3, 4, 6])
    timeline = [{"hour": int(h), "threats": int((risky.tca_s <= h * 3600).sum()),
                 "dodged": int(((risky.tca_s <= h * 3600) & risky.dodged).sum())} for h in hours]
    out = {
        "parent": {"id": pid, "mass_kg": float(parent.mass_kg), "altitude_km": float(parent.altitude_km),
                   "inclination_deg": float(parent.inclination_deg), "cleanup_rank": 1},
        "fragments_10cm": n_frag, "fragments_reentering_immediately": reentered,
        "fragments_1_10cm_untrackable": n_small,
        "cloud_altitude_range_km": [float(np.percentile(el_f["a"] * (1 - el_f["e"]) - 6378.137, 5)),
                                    float(np.percentile(el_f["a"] * (1 + el_f["e"]) - 6378.137, 95))],
        "passes_under_10km_6h": int(len(thr)),
        "threats_pc_ge_1e6": int(len(risky)), "satellites_threatened": int(risky.satellite_id.nunique()),
        "dodged": int(risky.dodged.sum()), "too_soon_to_dodge": int(risky.too_soon.sum()),
        "not_dodged_other": int((~risky.dodged & ~risky.too_soon).sum()),
        "median_dv_ms": float(best.dv_ms.median()) if len(best) else None,
        "screen_seconds": round(t_screen, 1), "plan_seconds": round(t_plan, 1),
        "expected_collisions_6h_if_nobody_moves": exp_hits_6h,
        "timeline": timeline,
        "detect_delay_min": T_DETECT / 60,
    }
    (OUT / "breakup_drill.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()


def long_term_cost(years=10, eps_tracked=0.996, seed=7):
    """Expected active satellites destroyed over `years` by the cloud, from kinetic flux.

    10 cm+ fragments are tracked and mostly dodged (eps_tracked); the 1-10 cm pieces cannot be
    tracked, so every encounter with them counts. Each fragment's exposure is cut off when drag
    removes it.
    """
    from orbital import ALT_EDGES, density_at, orbital_lifetime_yr
    df = load()
    act = df[df.status == "active"]
    frag = pd.read_csv(OUT / "breakup_fragments.csv")
    # time-averaged shell occupancy of the cloud: spread each fragment uniformly between perigee and apogee
    rng = np.random.default_rng(seed)
    pts = rng.uniform(frag.perigee_km.to_numpy()[:, None], frag.apogee_km.to_numpy()[:, None], (len(frag), 16))
    life = orbital_lifetime_yr(frag.perigee_km.to_numpy(), "debris")
    exposure = np.minimum(life, years)                          # years each fragment stays up (within horizon)
    w = np.repeat(exposure / years / 16, 16)
    counts, _ = np.histogram(pts.ravel(), ALT_EDGES, weights=w)
    vol = 4 / 3 * np.pi * ((6378.137 + ALT_EDGES[1:]) ** 3 - (6378.137 + ALT_EDGES[:-1]) ** 3)
    dens = counts / vol                                          # fragments / km^3, averaged over horizon
    n_small_per_big = json.loads((OUT / "breakup_drill.json").read_text())["fragments_1_10cm_untrackable"] / len(frag)
    hbr = hard_body_radius_m(act.mass_kg, act.status) / 1000
    flux = density_at(act.altitude_km.to_numpy(), dens) * np.pi * hbr**2 * 10.0 * 3.156e7   # per sat per year
    big = float(flux.sum() * years * (1 - eps_tracked))
    small = float(flux.sum() * years * n_small_per_big)
    out = json.loads((OUT / "breakup_drill.json").read_text())
    out["long_term"] = {
        "years": years,
        "active_losses_from_10cm_fragments_with_avoidance": big,
        "active_losses_from_untrackable_1_10cm": small,
        "active_losses_total": big + small,
        "note": "1-10 cm fragments cannot be tracked or dodged; they dominate the long-term toll. "
                "Removing the derelict beforehand costs one servicer sortie.",
    }
    (OUT / "breakup_drill.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["long_term"], indent=1))
