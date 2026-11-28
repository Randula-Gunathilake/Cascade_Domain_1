# Solution overview: Project HALO (working name)

**H**azard **A**voidance, **L**ifecycle & **O**rbital-cleanup: a layered defence that reduces the
number of satellites **destroyed or vulnerable** to debris (Domain I, Challenge I "Junk Jam").

> The brief's key sentence: *"Most fragments are difficult to track, so collision avoidance alone
> fails. Large dead satellites drift nearby, and breaking one creates more debris."*
> Our simulation reproduces exactly this, and shows which combination of measures fixes it.

## The problem in numbers (from `satellites.csv` + our PyTorch model)

- 500,000 catalogued objects: 111,700 active, 80,000 dead, 308,300 debris; 11.8% have lost tracking.
- **~467 active satellites are destroyed per year today**, 99.9% of them in LEO.
- **63% of those losses come from fragments too small to see** (1-4 cm). Avoidance cannot help against them.
- With today's tracking, avoidance stops only **~9% of real collisions with catalogue debris** in LEO:
  covariances are so large that the computed Pc never reaches the threshold (**probability dilution**).
- 3,000 dead satellites are still in the GEO belt; 35,000 dead satellites sit above 600 km in LEO,
  where they will stay for decades to centuries; one is a **352-tonne dead station** at 781 km.
- Business as usual: losses climb from ~470 to ~3,000 per year within 25 years (35,500 in total), and
  catalogue fragments grow from 308k to 2.15 million. The cascade has started.

## The five layers (each one is a slider in the simulator)

| Layer | What | Hardware / policy (assumes hardware reaches orbit) | Model effect alone (25 y) |
|---|---|---|---|
| **1. SEE** | Space-based sensor pickets | Small radar/optical satellites in LEO and GEO; detect 1-2 cm fragments, recover lost tracks, cut covariance 75% | 4,600 satellites saved |
| **2. SHIELD** | In-orbit armour upgrade | Servicer robots fit add-on stuffed-Whipple panels to the most-exposed satellites first ("upgrades must be in space") | 9,000 saved |
| **3. STEER** | Smarter avoidance | Pc-based, consequence-weighted decisions; ISO coordination hub; burns planned by search (mm/s) | built into all scenarios |
| **4. SWEEP** | Remove whole dead objects | ADR tugs capture without fragmenting; autograd-optimised targeting (700-800 km); laser nudging of small fragments | 1,600 (ADR at 600/yr) + 4,500 (laser) |
| **5. STOP** | Prevent new debris | ISO Orbital Stewardship Act: 5-year disposal, deposit bonds, use fees, abandonment doctrine | 10,400 saved |

**All together: 22,800 of 35,500 losses avoided (64% fewer); vulnerable satellites down from 32,400 to 9,200;
debris in year 25 is 2.5× lower.** The effect grows over time, which matches the brief's "effective 10+ years from now".

Key insight for judges: **no single lever is enough.** Shields and sensors protect today's fleet
(an immediate 56% cut in annual losses), while law and removal bend the long-term curve.

## How the simulator demonstrates feasibility

| Brief asks for | Where in the demo |
|---|---|
| Trajectories, angles | Globe: all 500k orbits live; selected object shows orbit, inclination, RAAN, anomaly; encounter angles per band (Risk tab) |
| Predictions with uncertainty | Object tab: σ radial/along-track/cross-track over time, Monte-Carlo cloud + 3σ ellipsoids on the globe |
| LEO / MEO / GEO / graveyard | Filters & colours by band; per-band risk table; band shells drawn to scale (LEO exaggerated) |
| Collision decisions | Conjunction table with Pc and playbook action; click to fly to the closest approach |
| Small / medium / large debris | Encounter lab: side-by-side business-as-usual vs solution, with 3-D animation of the burn |
| Long-term effect | Future tab: 25-year cascade, lever ranking, autograd ADR allocation |
| Why PyTorch | Batched propagation of 500k objects; autograd Jacobian for uncertainty; gradient-based optimisation through a 25-year model |

## Getting the hardware there: the launch view

The brief says "assume your hardware arrives in orbit", but judges will still ask *how*. The Launch tab answers that:

| Destination (site) | Flight | Δv | Launch slots open | Survival to orbit | Debris risk during trip |
|---|---|---:|---:|---:|---:|
| GEO (Kourou) | 9 min ascent, 250 km parking orbit, 5.3 h transfer, apogee burn with 5.2° plane change | 12.8 km/s | 21/21 | 98.1% | ~1 in 110 million |
| LEO 550 km (Kourou) | ascent, parking orbit, 46 min transfer | 9.2 km/s | 20/21 (T+51 min closed: fragment at 480 m) | 98.1% | ~1 in 2 million |

Message: **launching through the junk is safe if you plan it.** Park low, pick an open slot, and cross the dense shell
in minutes. The danger is *staying* there (0.2%/yr at 550 km), which is what shields, sensors and removal fix.
Use the side view in the pitch. It is the brief's own cross-section diagram, brought to life.

## Clearing all of LEO: the plasma-beam network

A second, more ambitious layer for SWEEP. 529 beam stations are planted in 9 altitude layers that span the CSV
altitudes of LEO (234 to 2,000 km), more of them where there is more debris. **Every LEO target is simulated, none
sampled:** 168,033 tracked and 21,967 untracked debris objects and 42,000 dead satellites from satellites.csv (with their
CSV masses and altitudes), plus 146,066 added untracked pieces so that untracked debris = 1x the tracked debris
(slider; random log-normal masses with their own median, spread and seed). 378,066 targets in total. Each station:

1. **Finds** targets: the catalogue for tracked ones; for untracked ones a LiDAR scan (size and shape) plus a camera
   (material: aluminium, composite, insulation foil, titanium or steel, or an intact spacecraft) gives a mass estimate.
2. **Shares** every detection and scan over laser crosslinks, so the whole network knows the target and the
   fused mass estimate improves (error from about 36% to 17%).
3. **Pushes**: short beam pulses blow a thin plasma plume off the target; the recoil slows it. A station fires only
   when the push points backwards along the target's motion, light debris first, and only as long as the mass
   estimate says is needed.
4. **Drops** it: once the perigee is below 200 km the atmosphere takes over and the target burns up within days.

| Result (defaults, PyTorch simulation) | Value |
|---|---|
| Half the debris cleared | orbit 9 (0.6 days) |
| 90% of the debris cleared | orbit 48 (3.4 days) |
| After 100 orbits (7 days) | 96.0% of 336,066 debris objects committed to re-entry |
| Dense layers (234 to 1,020 km) | 97 to 99.7% clear |
| Sparse layers above 1,410 km (30 stations each) | 66 to 75%: need more stations or time |
| Untracked objects found | 173,582 of 173,900 |
| Dead satellites brought down | 121 of 42,000 (about a tonne each: tug targets) |
| Beam energy | about 5,500 MWh |

Talking point: **collision avoidance cannot handle untracked fragments, but a network that can see them up close
and push them down removes the threat at its source. Heavy dead satellites still need the tugs.**

## 7-minute pitch outline (scored on research, creativity, feasibility, presentation)

| Time | Content | Show |
|---|---|---|
| 0:00-0:45 | Hook: "Every day ~1.3 satellites die to debris. In 25 years it's 8 a day." The chain of collapse. | Globe with 500k objects, risk colouring |
| 0:45-1:45 | Research: what kills satellites (invisible fragments) + why avoidance fails (dilution) | Risk tab: breakdown bar + avoidance chart |
| 1:45-3:15 | Solution: 5 layers SEE-SHIELD-STEER-SWEEP-STOP | Overview KPIs, Encounter lab, small to large |
| 3:15-4:30 | Live demo: change a slider, press Recompute | e.g. shields from 0 to 50%, watch losses fall |
| 4:30-5:30 | Long-term: cascade with vs without; autograd says "clean 700-800 km first" | Future tab |
| 5:30-6:30 | Feasibility & people: how the hardware gets up (launch view), law, funding, fairness, jobs | Launch side view, ADR list (#1: dead station) |
| 6:30-7:00 | Close: "See it, shield it, steer it, sweep it, stop it." | Final KPI slide |

## Suggested split for a team of five

| Member | Owns | Prepares |
|---|---|---|
| 1 · Lead / presenter | Story, slides, timing | Pitch deck from `results/figures/`, rehearsal |
| 2 · Simulation | `sim/` engine, parameters, numbers | Run variants (`run_simulation.py --set ...`), answer technical Q&A |
| 3 · Visualisation / demo | `viz/` viewer, live demo path | Demo script, backup offline mode, screen recordings |
| 4 · Policy & legal | `docs/LEGISLATION_AND_COMPANY_ASSUMPTIONS.md` | Real-world treaty references, fees and bonds, fairness argument |
| 5 · Engineering & operations | `docs/DEBRIS_RESPONSE_PLAYBOOK.md`, hardware layers | Shield kits, tugs, sensor pickets: technology readiness, costs, Q&A |

## Likely judge questions (and short answers)

1. **"Isn't your cascade model just a guess?"** It is calibrated (assumption A-30) because raw breakup physics
   on this catalogue explodes within a year, which contradicts the brief. We present *relative* results;
   the ranking of levers is stable across calibration values (try the slider).
2. **"Why not just dodge everything?"** 63% of the risk is invisible, and the rest is diluted by poor tracking.
   More alerts also cost fuel: avoidance manoeuvres already run at ~230,000 per year fleet-wide.
3. **"Who pays?"** Orbital Use Fee scaled by imposed risk, plus deposit bonds; insurers price on the same model.
4. **"Can you legally remove someone else's satellite?"** Not under today's Art. VIII of the Outer Space Treaty. Our Act adds an abandonment doctrine with a 90-day notice.
5. **"Why remove from 700-800 km?"** Highest product of dead mass × collision rate × debris lifetime × active satellites nearby. The gradient
   of "satellites destroyed" with respect to removal allocation points there.
6. **"What about the dead station?"** Criticality rank #1: 0.26 hits per year, about a 1-in-4 chance of being hit every year. It needs multiple tugs and a staged controlled re-entry.
