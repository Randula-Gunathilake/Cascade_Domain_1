# Junk Jam: LEO debris prediction, avoidance and cleanup

ComSSA Hackathon 2026, Domain 1 (Orbital), Challenge I. Built on `satellites.xlsx` (500,000 objects; 318,849 in LEO after removing fragments already re-entering).

**Interactive demo:** `web/index.html` + `web/data.json`, published privately as "LEO Mission Control".

## Pipeline

| Step | Script | Main output |
|---|---|---|
| 1. Failure model: P(an active satellite stops operating / becomes debris within 1, 5, 10 y) | `src/01_failure_model.py` | `models/failure_model.onnx`, `outputs/active_risk.csv` |
| 2. Conjunction screen (2 h; `--hours 24 --workers 5` for a full day) | `src/02_conjunction_screen.py` | `outputs/conjunctions.csv`, `conjunctions_24h.csv` |
| 3. Avoidance planner + candidate-classifier network (`--surrogate-only` retrains only the network) | `src/03_maneuver_planner.py` | `outputs/maneuvers.csv`, `models/maneuver_net.onnx` |
| 4. Cleanup priority and removal missions | `src/04_cleanup_priority.py` | `outputs/cleanup_targets.csv`, `adr_missions.csv` |
| 5. 25-year Monte Carlo, 6 strategies × 8 seeds | `src/05_kessler_projection.py` | `outputs/projection.csv` |
| 6. Slide figures | `src/06_charts.py` | `outputs/figures/*.png` |
| 7. Debris attribution to operators and parents | `src/07_attribution.py` | `outputs/operator_attribution.csv`, `debris_parent_links.csv` |
| 8. Breakup drill: the #1 derelict shatters without warning | `src/08_breakup_response.py` | `outputs/breakup_drill.json` |
| 9. Sustainable carrying capacity per shell + licence pricing | `src/09_carrying_capacity.py` | `outputs/carrying_capacity.csv` |
| 10. Debris as a resource | `src/10_debris_resource.py` | `outputs/debris_resource.json` |
| 11. Mission-control data export | `src/11_mission_control_data.py` | `web/data.json` |
| 12. Rules of the road, with evidence | `src/12_rules_of_the_road.py` | `outputs/rules_of_the_road.json` |
| Use the weights anywhere (numpy + onnxruntime only) | `predict.py` | |

**Data and weights:** the original `satellites.xlsx` is not in this repository; put it in the repository root to re-run the pipeline. The trained weights are in `models/`, so `python predict.py` and the `outputs/` results work without it. The large conjunction files are also left out; `src/02_conjunction_screen.py` regenerates them.

Run in order after `pip install -r requirements.txt`. Steps 2, 3 and 5 take tens of minutes each; keep the machine awake.

## Key results

- **Failure model:** AUC 0.80 out-of-fold (age-only baseline 0.77); Brier score 0.035 vs 0.051 for a flat guess.
- **Collision risk:** 3.47M passes under 5 km per day, about 205 active satellites lost per year if nothing changes.
- **Threshold finding (24 h):** today's Pc ≥ 1e-4 rule catches 35% of the risk; Pc ≥ 1e-6 catches 91% (about 58k small burns a day). With 100 m tracking, 99.6% with 6× fewer burns.
- **Network (ONNX):** a classifier picks among 78 exact candidate burns; physics computes the chosen one, so every pick reaches the safe distance. Using its top 3 picks it matches the optimal fuel even in the worst 10% of cases (the earlier regression network wasted 54×). Top-1 accuracy 78%.
- **Planner:** 4,952 of 4,959 actionable conjunctions (99.86%) get a burn that passes the do-no-harm re-screen against all 319k objects. Median 69 mm/s; about 20 kg of propellant per 2 h for the whole fleet. In active–active encounters the cheaper satellite burns (66 of 141).
- **25-year projection (8 runs each, ±5%):** business as usual runs away by 2216; the full plan with 25%/yr laser sweeping ends at 0.18M debris, below today's 0.19M.
- **Cleanup:** the top 1,000 derelicts form 196 removal missions of about 5 targets each; the worst cluster is 6 t dead satellites at 810 km, 64°.
- **Breakup drill:** the #1 derelict shatters into 3,593 trackable fragments and about 181,000 untrackable 1–10 cm pieces. 248 satellites are threatened within 6 h; 81% of the threats are dodged. Over 10 years the untrackable pieces destroy about 580 satellites, which is the case for removing derelicts before they break.
- **Carrying capacity:** under today's practice LEO sustains about 20,000 satellites for 50 years; 87,100 are up. Under the full plan, capacity rises about 150×, but 700–850 km stays over capacity, so about 15,000 satellites should move out of that band. Licences there should cost up to 1,500× the median shell.
- **Resource:** 60,800 t of derelict material in LEO; the top 1,000 targets hold 4,100 t carrying 39 GWh of launch energy, 29× more than melting it in an orbital foundry.
- **Attribution:** 73% of debris has no surviving parent; 28,440 fragments link to one likely parent. Debris is spread evenly over 250 operators, so cleanup fees should be proportional.

## Rules of the road (evidence from the planner)

1. **Plan early, burn small:** median burn 395 mm/s with a quarter orbit of warning vs 62 mm/s with 1.5 orbits.
2. **Solar craft get warned first:** with a quarter orbit of warning, 4% of solar burns fit the available thrust, against 55% for fusion.
3. **Whoever can move more cheaply moves:** a median 53% propellant saving when the burn goes to the cheaper satellite.
4. **First, do no harm:** 16% of first-choice dodges would have created a new risk.
5. **Derelicts can't dodge, so derelicts get removed:** 2,407 high-risk encounters per 2 h involve no active satellite.
6. **What can't be tracked can't be dodged:** about 580 satellites lost per breakup from untrackable pieces, against 0.04 from trackable ones.

## Assumptions (not in the data; all in `src/orbital.py` unless noted)

- **Power:** large satellites use fusion (100 W/kg, Isp 5000 s); others are solar-electric (15 W/kg, Isp 2000 s, 60% eclipse duty).
- **Position uncertainty (1σ):** active 50 m, dead 300 m, debris 500 m, untracked 5 km; fresh breakup fragments 1 km.
- **Thresholds and disposal:** act at Pc ≥ 1e-6, target ≤ 1e-7; end-of-life disposal today 50%.
- **Missing elements:** argument of perigee drawn at random (seed 42); object size from mass; lifetime from a standard altitude table.
- **Breakup model:** NASA standard model; velocity kicks log-normal around 100 m/s; 1–10 cm hits are mission-ending (upper estimate).
- **Material split:** a typical satellite bill of materials (`src/10_debris_resource.py`).
- **Parent link:** for debris rows, `origin`, `purpose`, `launch_year` and `lifespan_years` describe the parent satellite; the parent's own ID is not in the data.
