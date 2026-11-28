"""Who left the debris? Attribute LEO debris to operators and, where possible, to a parent derelict.

For a debris row, origin / purpose / launch_year / lifespan_years describe the satellite it
broke off (a fragment has no mission or design life of its own). The parent's own ID is not
in the data, so a fragment is linked to a specific intact object only when exactly one
satellite shares all four fields.

The operator table supports a "polluter pays" model: each operator's share of the debris
mass and of the future-fragment risk (criticality from 04) can set its share of cleanup costs.

Outputs
  outputs/operator_attribution.csv     one row per operator
  outputs/debris_parent_links.csv      fragments with a unique likely parent still in orbit
  outputs/attribution_summary.json
"""
import json

import numpy as np
import pandas as pd

from orbital import OUT, load

KEY = ["origin", "launch_year", "purpose", "lifespan_years"]


def main():
    df = load()
    deb = df[df.status == "debris"]
    sats = df[df.status != "debris"]

    # unique likely parents
    cand = deb[KEY + ["satellite_id", "mass_kg", "altitude_km"]].merge(
        sats[KEY + ["satellite_id", "status", "mass_kg", "altitude_km"]].rename(columns={
            "satellite_id": "parent_id", "status": "parent_status", "mass_kg": "parent_mass_kg",
            "altitude_km": "parent_altitude_km"}), on=KEY, how="left")
    n_match = cand.groupby("satellite_id").parent_id.count()
    unique_ids = n_match[n_match == 1].index
    links = cand[cand.satellite_id.isin(unique_ids)].copy()
    links["altitude_gap_km"] = (links.altitude_km - links.parent_altitude_km).abs()
    links.sort_values(["parent_id", "satellite_id"]).to_csv(OUT / "debris_parent_links.csv", index=False)

    # operator table
    crit_file = OUT / "cleanup_targets.csv"
    crit = pd.read_csv(crit_file)[["satellite_id", "criticality"]] if crit_file.exists() else None
    d = deb.merge(crit, on="satellite_id", how="left") if crit is not None else deb.assign(criticality=np.nan)
    s = sats.merge(crit, on="satellite_id", how="left") if crit is not None else sats.assign(criticality=np.nan)
    op = pd.DataFrame({
        "debris_pieces": d.groupby("origin").size(),
        "debris_mass_kg": d.groupby("origin").mass_kg.sum(),
        "untracked_debris": d[~d.tracked].groupby("origin").size(),
        "dead_satellites": s[s.status == "dead"].groupby("origin").size(),
        "dead_mass_kg": s[s.status == "dead"].groupby("origin").mass_kg.sum(),
        "active_satellites": s[s.status == "active"].groupby("origin").size(),
        "derelict_risk": pd.concat([d, s]).groupby("origin").criticality.sum(),
    }).fillna(0)
    op["debris_per_active_sat"] = op.debris_pieces / op.active_satellites.replace(0, np.nan)
    total_risk = op.derelict_risk.sum()
    op["share_of_debris_pieces"] = op.debris_pieces / op.debris_pieces.sum()
    op["share_of_derelict_risk"] = op.derelict_risk / total_risk if total_risk else np.nan
    # suggested cleanup-cost share: half by debris left, half by risk of what is still intact
    op["suggested_cleanup_share"] = 0.5 * op.share_of_debris_pieces + 0.5 * op.share_of_derelict_risk.fillna(0)
    op = op.sort_values("suggested_cleanup_share", ascending=False)
    op.index.name = "operator"
    op.to_csv(OUT / "operator_attribution.csv")

    top10 = op.head(10)
    summary = {
        "leo_debris": int(len(deb)),
        "debris_with_no_surviving_parent": int((n_match == 0).sum()),
        "debris_with_unique_likely_parent": int(len(unique_ids)),
        "debris_with_ambiguous_parent": int((n_match > 1).sum()),
        "derelicts_with_linked_fragments": int(links.parent_id.nunique()),
        "linked_parents_still_dead_in_orbit": int(links[links.parent_status == "dead"].parent_id.nunique()),
        "operators": int(len(op)),
        "top10_operators_share_of_cleanup": float(top10.suggested_cleanup_share.sum()),
        "unknown_records_lost_share": float(op.loc["Unknown / Records Lost", "suggested_cleanup_share"])
        if "Unknown / Records Lost" in op.index else 0.0,
        "top5": top10.head(5)[["debris_pieces", "dead_satellites", "suggested_cleanup_share"]].round(4).to_dict("index"),
    }
    (OUT / "attribution_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
