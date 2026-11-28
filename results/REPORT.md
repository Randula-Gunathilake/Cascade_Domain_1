# Junk Jam - simulation results

_Generated 2026-11-28 10:02 from satellites.csv (500,000 objects) with the PyTorch simulator. Parameters: defaults unless listed below._

## Headline numbers

| Metric | Business as usual | With our solution |
|---|---:|---:|
| Active satellites destroyed per year (today) | 467 | 206 |
| Satellites flagged vulnerable (P(loss) > 0.005/yr) | 32,361 | 9,176 |
| Satellites destroyed over 25 years | 35,510 | 12,717 |
| Satellites destroyed in year 25 | 2,972 | 800 |
| Catalogue fragments after 25 years | 2,151,145 | 845,647 |
| Avoidance manoeuvres per year (fleet) | 229,151 | 253,198 |

**22,793 satellites saved** (64% fewer losses).

## What kills satellites today (business as usual, per year)

- lethal fragments below detection: 292.5, with solution 19.1
- catalogue debris (tracked): 106.7, with solution 99.3
- dead satellites (tracked): 46.7, with solution 27.1
- catalogue debris (untracked): 10.4, with solution 10.0
- dead satellites (untracked): 10.0, with solution 5.9
- active satellites: 3.0, with solution 3.0
- 1-4 cm fragments (trackable): 0.0, with solution 41.4

## Risk by orbital band

| Band | Active | Losses/yr BAU | Losses/yr solution | Mean v_rel km/s | CAM vs intact | CAM vs debris |
|---|---:|---:|---:|---:|---:|---:|
| LEO | 87,100 | 466.97 | 205.45 | 9.29 | 84% | 9% |
| MEO | 15,000 | 0.04 | 0.04 | 3.15 | 67% | 0% |
| GEO | 9,599 | 0.05 | 0.05 | 0.11 | 0% | 0% |
| GRAVEYARD | 1 | 0.00 | 0.00 | 0.42 | 0% | 0% |

## Which part of the solution matters most

- **Disposal compliance (law)** alone saves 10,142 satellites
- **In-orbit shield kits** alone saves 8,950 satellites
- **Space-based sensor network** alone saves 4,621 satellites
- **Laser nudging** alone saves 4,354 satellites
- **Active Debris Removal** alone saves 317 satellites
- All levers together save 22,062

## Where the debris-removal fleet should work (autograd optimisation)

700-800 km: 100%, 600-700 km: 0%, 800-900 km: 0%

Optimised targeting: 12,717 losses vs 13,109 with untargeted removal.

## Top Active Debris Removal targets

| # | ID | Band | Alt km | Mass kg | Hits/yr | Fragments if hit | Method | dv m/s |
|---:|---|---|---:|---:|---:|---:|---|---:|
| 1 | SAT-395907 | LEO | 781 | 352,000 | 2.64e-01 | 515 | Multi-tug capture + controlled re-entry in stages (station-class mass) | 204 |
| 2 | SAT-130083 | LEO | 691 | 6,998 | 9.08e-03 | 3,926 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 180 |
| 3 | SAT-301257 | LEO | 811 | 6,900 | 8.34e-03 | 3,884 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 211 |
| 4 | SAT-007511 | LEO | 843 | 5,588 | 7.90e-03 | 3,316 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 219 |
| 5 | SAT-156632 | LEO | 789 | 5,740 | 7.88e-03 | 3,384 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 206 |
| 6 | SAT-173363 | LEO | 734 | 5,968 | 7.69e-03 | 3,484 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 192 |
| 7 | SAT-113677 | LEO | 757 | 5,808 | 7.85e-03 | 3,414 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 197 |
| 8 | SAT-100501 | LEO | 770 | 5,819 | 7.81e-03 | 3,419 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 201 |
| 9 | SAT-139517 | LEO | 719 | 5,636 | 7.42e-03 | 3,338 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 188 |
| 10 | SAT-201085 | LEO | 776 | 5,260 | 7.45e-03 | 3,169 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 202 |
| 11 | SAT-414715 | LEO | 801 | 5,362 | 7.18e-03 | 3,215 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 209 |
| 12 | SAT-399521 | LEO | 746 | 5,687 | 7.16e-03 | 3,360 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 195 |
| 13 | SAT-424141 | LEO | 752 | 5,538 | 7.07e-03 | 3,294 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 196 |
| 14 | SAT-365960 | LEO | 684 | 6,327 | 7.89e-03 | 3,640 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 179 |
| 15 | SAT-233952 | LEO | 724 | 5,327 | 7.35e-03 | 3,199 | Controlled re-entry (tug burns to 50 km perigee over South Pacific) | 189 |

## Debris encounter lab (default satellite)

- **small** (2 cm fragment): business as usual: Untracked threat, P(loss) from 2.6e-05 to 2.6e-05. With solution: Untracked threat, P(loss) from 5.6e-05 to 0.0e+00
- **medium** (30 cm fragment): business as usual: Avoidance manoeuvre, P(loss) from 1.5e-04 to 8.4e-06. With solution: Avoidance manoeuvre, P(loss) from 1.5e-04 to 8.2e-06, burn 3.5 mm/s
- **large** (Dead 2.5 t satellite): business as usual: Avoidance manoeuvre, P(loss) from 3.3e-04 to 9.9e-07. With solution: Avoidance manoeuvre, P(loss) from 2.2e-04 to 7.4e-07, burn 4.3 mm/s

## Demo satellites (most interesting conjunctions)

- SAT-074034 (LEO): 150 close approaches in 24 h, max Pc 1.0e-04, action: MANEUVER
- SAT-488280 (LEO): 150 close approaches in 24 h, max Pc 2.9e-05, action: MANEUVER
- SAT-281893 (LEO): 150 close approaches in 24 h, max Pc 1.3e-05, action: REFINE
- SAT-241236 (LEO): 150 close approaches in 24 h, max Pc 1.0e-05, action: REFINE
- SAT-206270 (LEO): 150 close approaches in 24 h, max Pc 2.6e-07, action: MONITOR
- SAT-419750 (LEO): 150 close approaches in 24 h, max Pc 1.0e-07, action: MONITOR

## Validation: fast Monte-Carlo vs full RK4 integration

| t [h] | analytic sigma R/T/N [m] | RK4 sigma R/T/N [m] |
|---:|---|---|
| 0 | [34.1, 80.9, 33.6] | [34.1, 80.9, 33.6] |
| 6 | [43.5, 238.4, 34.3] | [43.2, 233.2, 34.3] |
| 12 | [60.2, 121.9, 34.5] | [58.6, 125.5, 34.5] |
| 18 | [74.1, 229.6, 34.0] | [72.8, 224.3, 34.2] |
| 24 | [80.6, 231.9, 32.7] | [79.9, 221.4, 32.9] |

Runtime: analytic 0.03 s, RK4 3.4 s.

## Figures

![01_losses_per_year.png](figures/01_losses_per_year.png)
![02_debris_population.png](figures/02_debris_population.png)
![03_lever_contributions.png](figures/03_lever_contributions.png)
![04_cam_tradeoff.png](figures/04_cam_tradeoff.png)
![05_uncertainty_growth.png](figures/05_uncertainty_growth.png)
![06_encounter_angles.png](figures/06_encounter_angles.png)
![07_risk_by_band.png](figures/07_risk_by_band.png)
## Launch planner (deploying new hardware through the debris)

| Target | Site | Best slot | Open slots | Δv total km/s | Survival to orbit | Debris hit during trip | 1st year in orbit |
|---|---|---:|---:|---:|---:|---:|---:|
| GEO 35786 km / 0.0° | Kourou (French Guiana) | +0 min | 21/21 | 12.82 | 98.11% | 1 in 112,922,613 | 100.000% |
| LEO 550 km / 53.0° | Cape Canaveral (USA) | +12 min | 21/21 | 9.24 | 98.11% | 1 in 2,180,378 | 99.782% |
| MEO 20200 km / 55.0° | Baikonur (Kazakhstan) | +3 min | 21/21 | 12.57 | 98.11% | 1 in 98,007,560 | 100.000% |
| GRAVEYARD 36100 km / 0.0° | Kourou (French Guiana) | +0 min | 21/21 | 12.82 | 98.11% | 1 in 49,864,708 | 99.998% |
| SSO 700 km / 98.2° | Sriharikota (India) | +0 min | 16/21 | 9.67 | 98.11% | 1 in 1,275,110 | 99.654% |
