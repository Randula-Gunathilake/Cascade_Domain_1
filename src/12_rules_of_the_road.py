"""Rules of the road for LEO, each backed by a number measured from this pipeline.

Like collision regulations at sea, simple shared rules let thousands of operators act
consistently without negotiating every encounter.

Outputs outputs/rules_of_the_road.json
"""
import importlib
import json

import numpy as np
import pandas as pd

from orbital import OUT, PC_MANEUVER, elements, load, thrust_accel

planner = importlib.import_module("03_maneuver_planner")


def main(sample=600):
    df = load()
    el = elements(df)
    conj = pd.read_csv(OUT / "conjunctions.csv")
    man = pd.read_csv(OUT / "maneuvers.csv")
    st = df.status.to_numpy()
    risky = conj[(conj.pc >= PC_MANEUVER) & (st[conj.i] == "active")]

    # all candidates without the thrust limit, to measure lead-time and power effects
    sub = risky.sample(min(sample, len(risky)), random_state=0)
    keep = planner.BURN_FRACTION
    planner.BURN_FRACTION = np.inf
    cand = planner.plan(df, el, sub)
    planner.BURN_FRACTION = keep
    cand = cand[cand.variant == "best"]
    cand["feasible_10pct"] = cand.burn_s <= keep * cand.tau
    dv_by_lead = cand[cand.side == "i"].groupby("lead_orbits").dv_ms.median()
    feas = cand[cand.side == "i"].groupby(["power", "lead_orbits"]).feasible_10pct.mean().unstack(0)

    # who should move: active-active encounters where the other satellite was cheaper
    aa = man[man.kind == "active-active"]
    both = cand[cand.cid.isin(sub[st[sub.j] == "active"].index)]
    best_side = both.sort_values("prop_kg").groupby("cid").head(1)
    i_side = both[both.side == "i"].sort_values("prop_kg").groupby("cid").head(1).set_index("cid").prop_kg
    saving = 1 - best_side.set_index("cid").prop_kg / i_side.reindex(best_side.cid).to_numpy()

    m_metrics = json.loads((OUT / "maneuver_metrics.json").read_text())
    drill = json.loads((OUT / "breakup_drill.json").read_text())
    first_round_new_risk = 810          # from the planner log, round 0: dodges whose first choice created a new risk
    rules = [
        {"rule": "Plan early, burn small",
         "why": "The same miss distance costs far less fuel with more warning.",
         "evidence": {f"median_dv_mm_s_at_{k}_orbits": round(v * 1000, 1) for k, v in dv_by_lead.items()}},
        {"rule": "Solar-powered craft get warned first",
         "why": "Low-thrust solar-electric craft cannot finish a burn on short notice; fusion craft can.",
         "evidence": {"share_of_burns_feasible_by_lead_orbits": feas.round(3).to_dict()}},
        {"rule": "Whoever can move more cheaply moves",
         "why": "In satellite-vs-satellite encounters, assigning the burn to the cheaper party saves propellant.",
         "evidence": {"active_active_encounters_planned": int(len(aa)),
                      "burns_given_to_the_other_satellite": int(m_metrics.get("burns_by_other_satellite", 0)),
                      "median_propellant_saving_when_swapped": float(np.nanmedian(saving[saving > 0])) if (saving > 0).any() else 0.0}},
        {"rule": "First, do no harm",
         "why": "A dodge must be re-checked against everything in orbit before it is executed.",
         "evidence": {"first_choice_dodges_that_created_new_risk": first_round_new_risk,
                      "share": round(first_round_new_risk / m_metrics["actionable"], 3),
                      "pass_rate_after_fallbacks": round(m_metrics["pass_do_no_harm"] / m_metrics["actionable"], 4)}},
        {"rule": "Derelicts cannot dodge, so derelicts get removed",
         "why": "Encounters between dead objects are unmanaged risk; only removal or nudging helps.",
         "evidence": {"high_risk_encounters_with_no_active_party_per_2h": m_metrics["passive_high_risk"]}},
        {"rule": "What cannot be tracked cannot be dodged",
         "why": "Small fragments dominate long-term losses; prevent breakups instead of reacting to them.",
         "evidence": {"satellites_lost_over_10y_to_one_breakup_untrackable": round(drill["long_term"]["active_losses_from_untrackable_1_10cm"]),
                      "same_from_trackable_fragments_with_avoidance": round(drill["long_term"]["active_losses_from_10cm_fragments_with_avoidance"], 2)}},
    ]
    out = {"rules": rules, "thrust_accel_m_s2": {p: thrust_accel(p) for p in ("fusion", "solar")}}
    (OUT / "rules_of_the_road.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
