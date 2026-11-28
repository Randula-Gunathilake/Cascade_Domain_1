"""Which derelicts should be removed first, and how to group them into removal missions.

Criticality (expected lethal fragments, weighted by the active satellites they threaten):
    P(hit within min(orbit life, 50 y))  x  fragments if hit (NASA breakup)  x  active-density weight

Objects that a conjunction screen already flagged at Pc >= 1e-4 with no active party
(dead-vs-debris, which nobody can dodge) get a just-in-time "nudge" flag.

Removal missions: top targets clustered by orbital plane. Each multi-target servicer
visits targets in order of least plane-change cost within a dv budget.

Outputs outputs/cleanup_targets.csv, outputs/adr_missions.csv
"""
import json

import numpy as np
import pandas as pd

from orbital import (MU, OUT, PC_MANEUVER, RE, breakup_fragments, density_at, elements,
                     hard_body_radius_m, load, orbital_lifetime_yr, shell_density)

HORIZON_YR = 50
MISSION_DV_KMS = 1.5            # fusion-electric servicer budget per sortie
MAX_TARGETS_PER_MISSION = 8


def fragments_if_hit(mass, impactor=5.0, v=10.0):
    """Catastrophic if specific energy > 40 J/g, else NASA non-catastrophic form."""
    e_spec = 0.5 * impactor * (v * 1e3) ** 2 / (mass * 1e3)      # J/g
    cat = breakup_fragments(mass + impactor)
    noncat = breakup_fragments(impactor * v**2)
    return np.where(e_spec > 40, cat, np.minimum(cat, noncat))


def main():
    df = load()
    el = elements(df)
    dens_all = shell_density(df, el)
    dens_act = shell_density(df, el, mask=df.status == "active")
    conj = pd.read_csv(OUT / "conjunctions.csv")

    cand = df[(df.status == "dead") | ((df.status == "debris") & (df.mass_kg >= 50))].copy()
    alt = cand.altitude_km.to_numpy()
    hbr = hard_body_radius_m(cand.mass_kg, cand.status) / 1000
    lam = density_at(alt, dens_all) * np.pi * (hbr + 0.0004) ** 2 * 10.0 * 3.156e7
    life = orbital_lifetime_yr(alt, cand.status)
    exposure = np.minimum(life, HORIZON_YR)
    p_hit = 1 - np.exp(-lam * exposure)
    frags = fragments_if_hit(cand.mass_kg.to_numpy())
    # fragments persist ~1/3 of the parent's lifetime; weight by how crowded with active sats the shell is
    act_w = density_at(alt, dens_act) / dens_act.max()
    cand["p_hit_horizon"] = p_hit
    cand["fragments_if_hit"] = frags
    cand["orbit_life_yr"] = life
    cand["criticality"] = p_hit * frags * (0.2 + act_w)
    passive = conj[(conj.pc >= PC_MANEUVER) & (conj.primary_status != "active")]
    flagged = set(passive.primary_id) | set(passive.secondary_id)
    cand["imminent_conjunction"] = cand.satellite_id.isin(flagged)
    cand = cand.sort_values("criticality", ascending=False)
    cols = ["satellite_id", "status", "origin", "purpose", "mass_kg", "altitude_km", "inclination_deg",
            "raan_deg", "launch_year", "orbit_life_yr", "p_hit_horizon", "fragments_if_hit", "criticality",
            "imminent_conjunction"]
    cand[cols].to_csv(OUT / "cleanup_targets.csv", index=False)

    top = cand.head(1000)
    missions = plan_missions(top)
    missions.to_csv(OUT / "adr_missions.csv", index=False)
    share = cand.criticality.cumsum() / cand.criticality.sum()
    summary = {
        "candidates": int(len(cand)),
        "share_of_risk_top_100": float(share.iloc[99]), "share_of_risk_top_1000": float(share.iloc[999]),
        "objects_for_50pct_risk": int((share < 0.5).sum() + 1),
        "imminent_passive_conjunctions": int(len(passive)),
        "missions_for_top_1000": int(missions.mission.nunique()),
        "mean_targets_per_mission": float(missions.groupby("mission").size().mean()),
        "mass_removed_top_1000_t": float(top.mass_kg.sum() / 1000),
    }
    print(json.dumps(summary, indent=1))
    (OUT / "cleanup_summary.json").write_text(json.dumps(summary, indent=1))


def plane_change_dv(a1, i1, O1, a2, i2, O2):
    """Combined plane change (angle between orbit normals) + Hohmann altitude change, km/s."""
    def normal(i, O):
        return np.stack([np.sin(i) * np.sin(O), -np.sin(i) * np.cos(O), np.cos(i)], -1)
    ang = np.arccos(np.clip((normal(i1, O1) * normal(i2, O2)).sum(-1), -1, 1))
    v = np.sqrt(MU / ((a1 + a2) / 2))
    hohmann = np.abs(np.sqrt(MU / a1) - np.sqrt(MU / a2))
    return 2 * v * np.sin(ang / 2) + hohmann


def plan_missions(top):
    a = RE + top.altitude_km.to_numpy()
    i = np.radians(top.inclination_deg.to_numpy())
    O = np.radians(top.raan_deg.to_numpy())
    left = set(range(len(top)))
    rows, m = [], 0
    crit = top.criticality.to_numpy()
    while left:
        cur = max(left, key=lambda k: crit[k])            # start each sortie at the most critical target
        left.remove(cur)
        route, used = [cur], 0.0
        while left and len(route) < MAX_TARGETS_PER_MISSION:
            idx = np.fromiter(left, int)
            dv = plane_change_dv(a[cur], i[cur], O[cur], a[idx], i[idx], O[idx])
            k = idx[np.argmin(dv)]
            if used + dv.min() > MISSION_DV_KMS:
                break
            used += dv.min()
            route.append(k); left.remove(k); cur = k
        for order, k in enumerate(route):
            rows.append(dict(mission=m, order=order, satellite_id=top.satellite_id.iat[k],
                             mass_kg=top.mass_kg.iat[k], altitude_km=top.altitude_km.iat[k],
                             inclination_deg=top.inclination_deg.iat[k], raan_deg=top.raan_deg.iat[k],
                             criticality=crit[k], mission_dv_kms=used))
        m += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
