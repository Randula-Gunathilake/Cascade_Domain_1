# Modelling assumptions

Every number the simulator produces rests on the assumptions below. Each has an ID so you can
cite it in the pitch ("under assumption A-30…") and a pointer to where it lives in the code or
which slider controls it. The brief explicitly allows "reasonable and justified assumptions",
so state them openly. Being clear about uncertainty is part of the solution.

Legend: **[slider]** = adjustable in the viewer, **[code]** = constant in `sim/`.

---

## 1. Scenario and data

| ID | Assumption | Why | Where |
|---|---|---|---|
| A-01 | `satellites.csv` is the International Space Organisation (ISO) catalogue: 500,000 objects, of which 111,700 are active, 80,000 dead and 308,300 debris. | Given in the brief. | `sim/data.py` |
| A-02 | All orbital elements share one epoch: **2199-01-01 00:00 UTC** (99 AR). | The CSV has no epoch column; the brief sets the story in 2199. | `data.EPOCH_YEAR` |
| A-03 | `altitude_km` is the **mean** altitude, so semi-major axis a = 6,378.137 km + altitude. | With this reading no object has a perigee below 100 km (the lowest is 200 km), which is physically consistent. | [code] |
| A-04 | The argument of perigee is **0°** for every object (the column is missing), so the true anomaly is measured from the ascending node. | 99% of objects have e < 0.05, where the argument of perigee barely changes position. | [code] |
| A-05 | `tracked = False` means "known to exist but the track is lost": operators **cannot** screen against these objects. 59,066 objects (11.8%) are in this state. | Their mass distribution equals that of tracked objects, so this is lost custody, not a size cut-off. | `uncertainty.is_known` |
| A-06 | The smallest CSV fragment (0.05 kg) is about **4 cm**, so the catalogue limit is ~4 cm. Smaller lethal fragments exist but are not in the file (the brief's "millions more"). | NASA breakup-model density relation (A-11). | **[slider]** Catalog size limit |
| A-07 | Data anomalies are kept but flagged: 3,000 dead satellites still in the GEO belt, 1 "active" object in the graveyard belt, 3 Molniya-type (e = 0.72) objects, and a 352-tonne dead station (SAT-395907) at 781 km. | These become findings and targets, not errors. | Overview tab |

## 2. Physical properties

| ID | Assumption | Value | Where |
|---|---|---|---|
| A-10 | Intact spacecraft have a bulk density of 250 kg/m³. Diameter comes from mass. | 750 kg gives a ~1.8 m bus | `data.INTACT_BULK_DENSITY` |
| A-11 | Fragment size follows the NASA Standard Breakup Model density, ρ = 92.937·d^-0.74 kg/m³, which gives d = (m/48.66)^(1/2.26). | 0.05 kg is 4 cm, 2 kg is 24 cm | `data._fragment_diameter` |
| A-12 | Solar arrays enlarge the collision radius ×1.8 (active) and ×1.5 (dead). Objects over 50 t use ×3 (truss structures). | | `data.SPAN_*` |
| A-13 | Ballistic coefficient = Cd·A/m with Cd = 2.2 and A = collision cross-section. | | [code] |

## 3. Orbit propagation (trajectory and angles)

| ID | Assumption | Where |
|---|---|---|
| A-20 | Analytic propagator: Kepler + secular J2 (RAAN and argument-of-perigee drift, mean-motion correction) + linearised drag decay. CSV elements are treated as **mean** elements. | `orbits.AnalyticPropagator`, **[slider]** J2 / drag |
| A-21 | High-fidelity check: Cowell RK4 integration with two-body + J2 + drag (co-rotating exponential atmosphere). The fast Monte-Carlo agrees with RK4 to within ~5% in σ over 24 h (see `results/REPORT.md`). | `orbits.rk4_propagate` |
| A-22 | Atmosphere: Vallado exponential model, scaled by solar activity (F10.7/150)^k, with k rising from 0.5 at 200 km to 2 at 800+ km. Drag is ignored above 2,500 km. | **[slider]** Solar activity |
| A-23 | Solar radiation pressure, lunar/solar third-body forces and J2 short-period terms are ignored. They matter for GEO longitude drift over months, not for 1-7 day screening. | stated limitation |
| A-24 | The viewer propagates all 500k objects on the GPU with the same Kepler+J2 maths (float32, about 1-2 km accuracy, which is enough for display). | `viz/js/cloud.js` |

## 4. Tracking uncertainty and predictions

| ID | Assumption | Default | Where |
|---|---|---|---|
| A-30 | **Cascade calibration.** Raw NASA breakup physics applied to this catalogue gives a reproduction number ≫ 1: fragments triple within a year. That contradicts the brief ("*threatening* to trigger the Kessler effect"). We therefore scale the long-lived lethal fragment yield to **3%** of the raw model, so that baseline catalogue debris doubles in about 10 years (cascade *onset*). Physical reasons: glancing hits on solar arrays (counted separately via body-hit fraction), and fragments thrown onto short-lived eccentric orbits. | 0.03 | **[slider]** Breakup yield calibration |
| A-31 | Epoch position error (1σ, along-track) for a freshly tracked large LEO object is 150 m. MEO ×2.5, GEO ×6, graveyard ×8 (optical tracking, sparse revisits). Small fragments ×2.5, medium ×1.3. | 150 m | **[slider]** Catalog position error |
| A-32 | Along-track error grows by 400 m/day (velocity error), plus a quadratic drag term from 20% density × ballistic-coefficient uncertainty. Radial error is 0.4× the epoch error and grows at 10% of the along-track rate; cross-track grows at 5%. | 400 m/day, 20% | **[slider]** Error growth, drag uncertainty |
| A-33 | Monte-Carlo samples respect orbit-determination physics: the along-track velocity error is correlated with the radial position error so that orbital energy (semi-major axis) is better known than position. Without this the cloud spreads 40× too fast. | | `uncertainty.monte_carlo_cloud` |
| A-34 | The PyTorch autograd Jacobian d(r,v)/d(elements) maps each sampled state error into element space; every particle is then propagated analytically. Result: 0.06 s instead of 10 s for RK4, with matching statistics. | | `uncertainty.state_jacobian` |
| A-35 | Conjunction covariance at closest approach = growth from the last update (assumed at epoch). The combined covariance is projected onto the encounter (B-) plane and Pc = the 2-D Gaussian integrated over the combined hard-body disc. | | `conjunction.pc_2d` |
| A-36 | Hard-body radius = sum of the two collision radii + a 2 m safety pad. | 2 m | **[slider]** Hard-body safety pad |

## 5. Risk to the active fleet

| ID | Assumption | Default | Where |
|---|---|---|---|
| A-40 | Flux model ("particle in a box"): each orbit is sampled at 16 points equally spaced in time; the densities of 5 threat groups come from a 318-altitude × 36-latitude grid; relative speed = 2v·sin(θ/2), where θ is the angle between orbital planes. | | `risk.Environment` |
| A-41 | Sub-catalogue population: N(>d) ∝ d^-1.6 below the 4 cm limit (NASA breakup-model slope). One catalogue fragment implies ~9 lethal 1-4 cm fragments, i.e. ~2.8 million lethal untracked objects. | α = 1.6 | **[slider]** Small-debris power law |
| A-42 | An unshielded satellite is killed by fragments ≥ 1 cm, but only when they hit the critical 35% of its area. Any catalogue-size hit is catastrophic. | 1 cm, 35% | **[sliders]** |
| A-43 | Active-active encounters are resolved by coordination 99% of the time. | 99% | [code] |
| A-44 | Collision-avoidance effectiveness comes from a Monte-Carlo of decisions under noisy miss estimates (decision 24 h before closest approach). This reproduces **probability dilution**: with today's tracking, avoidance stops only ~9% of real collisions with catalogue debris in LEO and 0% in GEO. | | `risk.cam_effectiveness` |
| A-45 | 80% of active satellites carry fuel and propulsion for manoeuvres; 97% of commanded manoeuvres succeed. | 0.8, 0.97 | **[sliders]** |
| A-46 | "Vulnerable" = annual probability of loss > 0.5% (a ≥5% chance of being destroyed during a 10-year mission). | 5e-3 | **[slider]** |

## 6. Long-term debris evolution (Future tab)

| ID | Assumption | Where |
|---|---|---|
| A-50 | 27 altitude shells (100 km wide in LEO, wide shells in MEO, one each for GEO and the graveyard). Species: active, dead intact, catalogue fragments, lethal small fragments. | `kessler.SHELL_EDGES` |
| A-51 | Satellites live 10 years; launches replace retirements (×1.0 replacement rate); 0.5%/yr random failures. | **[slider]** Launch rate |
| A-52 | Retirement: a compliant share is disposed of (LEO de-orbit, GEO boosted to the graveyard as a dead object, MEO disposal orbit). The rest are abandoned in place. Baseline compliance is 55%; with legislation it is 90%. | **[sliders]** |
| A-53 | Collisions use the NASA SBM fragment counts N(≥Lc) = 0.1·M^0.75·Lc^-1.71 with the 40 J/g catastrophic threshold. The share of debris heavy enough to be catastrophic is taken from the CSV mass distribution for each shell's impact speed. | `kessler.ShellModel.run` |
| A-54 | Collision rates are multiplied by a clustering factor κ = V·∫ρ²dV / N², measured from the catalogue: polar convergence in LEO, equatorial concentration in GEO (κ up to 23). | `kessler.kappa` |
| A-55 | New fragments spread over ±2 shells within the same band. Fragment-fragment collisions are ignored (second-order). | |
| A-56 | Drag moves objects down one shell at a rate set by the shell's density and the species' ballistic coefficient (0.012 dead, 0.06 fragments, 0.18 small fragments). | `kessler.BC` |
| A-57 | Active Debris Removal (ADR) removes whole dead objects at the given rate. Its allocation across shells is **optimised by gradient descent through the whole 25-year model** (PyTorch autograd). The loss function is cumulative active satellites destroyed. | **[slider]** ADR / optimise |
| A-58 | Laser nudging lowers the perigee of the given fraction of small LEO fragments per year (a third as effective on catalogue fragments). | **[slider]** |

## 7. Solution technology (all plausible by 2199)

| ID | Lever | Assumed performance | Real-world seed technology |
|---|---|---|---|
| A-60 | Space-based sensor pickets | Detects fragments down to 1 cm (from 4 cm), recovers lost tracks, cuts covariance by up to 75%. | LeoLabs-type radar, space-based optical surveillance (SBSS), in-situ debris sensors |
| A-61 | Add-on shield kits installed in orbit by servicer robots | Raises the lethal size from 1 cm to 2.5 cm on fitted satellites; the most-exposed satellites are fitted first. | Stuffed Whipple shields (ISS), robotic servicing (MEV, OSAM) |
| A-62 | ADR tugs | Capture whole objects; LEO controlled re-entry at ~180-220 m/s Δv; GEO graveyard boost at ~11 m/s. | ClearSpace-1, Astroscale ELSA-d/ADRAS-J |
| A-63 | Laser nudging | Photon pressure / ablation lowers perigee of cm-size fragments. | Ground laser ranging and ablation studies |
| A-64 | Disposal compliance law | Deposit bonds plus fees raise compliance from 55% to 90%. | FCC 5-year rule, ESA Zero Debris approach |

## 8. Launch planner (Launch tab)

| ID | Assumption | Default | Where |
|---|---|---|---|
| A-70 | Mission profile: ascent (9 min, gravity-turn altitude profile, 18° downrange), then a circular **parking orbit at 250 km** below almost all debris, a coast to the next equator crossing, a Hohmann transfer, an apogee burn with plane change, and the final circular orbit. | 250 km | `launch.Mission`, tab slider |
| A-71 | Launch azimuth reaches the target inclination directly when the site latitude allows it. Otherwise the rocket launches due east (inclination = site latitude) and removes the rest at apogee (e.g. 5.2° for GEO from Kourou). | | `launch.Mission` |
| A-72 | Δv: ascent = parking-orbit speed + 1.6 km/s (gravity, drag and steering losses) − Earth-rotation bonus; in-space burns from vis-viva; propellant from the rocket equation with Isp 320 s. | | |
| A-73 | Reliability: launch vehicle 98.5% to parking orbit; each in-space burn 99.8%. | 0.985 / 0.998 | tab slider |
| A-74 | **Launch COLA (collision avoidance):** each candidate launch slot (default every 3 min over 60 min) is screened against every *tracked* object the rocket can meet below 2,100 km (10 s steps, linear refinement of the closest approach). A slot is **closed** if ΣPc ≥ the manoeuvre threshold, or if any tracked object passes within 2 km (range-safety rule). Launch dispersion σ = 0.5 km. | 5 km report / 2 km close | `launch.window_scan` |
| A-75 | Statistical debris flux is integrated along the whole trajectory with the same density grid as the fleet risk. Relative speed uses the spacecraft's real velocity (horizontal + radial) against circular objects in planes at the sampled angles. Tracked objects are 99% avoided inside the screened part if the slot is open; above it, in-orbit avoidance effectiveness per band (A-44) applies. Untracked and 1-4 cm fragments are unavoidable; a shield kit raises the lethal size to 2.5 cm. | | `launch.flux_along` |
| A-76 | Earth rotation uses GMST = ω·t from the 2199-01-01 epoch, consistent with the 3D globe. Launch sites are real present-day spaceports, assumed still in use in 2199. | | `launch.SITES` |

**What the launch planner shows:** the debris risk *during the trip* is small (on the order of 1 in 1-100 million),
because the rocket parks below the debris and crosses the dense 500-1,000 km shell in minutes. Rocket reliability
(~98%) dominates the trip. Debris becomes the dominant risk once the spacecraft *stays* in orbit (e.g. 0.2% per year at 550 km).
That is why the HALO hardware launches with a shield kit, and why choosing the slot matters most for LEO destinations.

## 9. Plasma-beam network (Beam network tab)

| ID | Assumption | Default | Where |
|---|---|---|---|
| A-80 | The stations are already planted in orbit (launch not modelled). LEO is split into equal altitude layers that span the CSV altitudes of the targets (234 to 2,000 km, 9 layers of about 196 km). Each layer gets a Walker constellation at the middle of its band, inclined 82°, spread for coverage: up to 12 stations each get their own orbit plane, larger layers use about sqrt(2n) planes (more planes than stations per plane), so the stations sweep the whole shell instead of one ring. Stations per layer: 30 each plus the rest of the 540 shared out by the number of targets in the layer (or the same in every layer), rounded to whole stations; each layer is the Walker pattern closest to its count (538 in total by default). | 540 asked, 538 in 9 layers | `beam.plan_layers`, tab sliders |
| A-81 | **Targets: every LEO object of satellites.csv except active satellites.** 168,033 tracked and 21,967 untracked debris objects and 42,000 dead satellites (5,867 untracked), each with its CSV mass_kg, altitude_km, inclination, node, eccentricity and true anomaly. Nothing is sampled. | 231,967 from the CSV | `beam.build_population` |
| A-82 | **Added untracked debris:** real untracked debris far outnumbers what is catalogued, so the untracked total is set to a multiple of the tracked debris (1x by default, slider 0 to 5x). The CSV's own untracked debris count first; the rest (146,066 by default) are copies of random tracked CSV debris orbits (CSV altitude ±15 km, inclination ±0.3°, node ±2°, random position along the orbit), like a fragment cloud. Their mass is random: log-normal with median 2 kg and spread 1.3 (fitted to the CSV's untracked debris), with its own seed. | 1x, 2 kg, 1.3, seed 11 | sliders |
| A-82b | **Quicker runs:** "Share of targets simulated" (1% to 100%) simulates the same random fraction of every group (tracked, untracked and added debris, dead satellites). Each simulated object stands for 1/share real ones; a station's busy time after each shot is multiplied by the same factor (it also serves the objects that are not simulated), and the beam work (shots, energy, duty) is scaled up to the whole population. Percentages hold for all of LEO; counts are of the sample. Run time falls roughly in proportion. | 100% | slider |
| A-83 | **How the beam slows a target:** a pulsed beam heats a spot until a thin plasma plume blows off; the recoil pushes the target (laser-ablation propulsion). Push = beam power x momentum coupling: 250 kW x 60 µN/W = 15 N while the spot is on target (lab range 20 to 100 µN/W). Spot size = divergence x range (0.3 µrad, so 6 cm at 200 km); if the spot is larger than the target only the overlapping share pushes. | 15 N | tab sliders |
| A-84 | Fire control: a station fires only while the target is within 200 km and the push points at least 30% backwards along its motion. It can serve up to 3 targets per minute one after another (4 s to retarget). Priority goes to the target whose job this pass can finish soonest, so light debris goes first and dead satellites get the spare beam time. A station stops when its mass estimate says the remaining speed change is done (plus 10%). | 200 km, 30%, 3 per min | `beam._run_layer` |
| A-85 | A target is committed to re-entry when its perigee is below 200 km; it then decays in about 2 to 10 days and burns up. Targets already below that perigee in the CSV decay naturally. Dead satellites partly survive re-entry, so their last push should aim them at the ocean. | 200 km | `decay_days` |
| A-86 | **Finding the untracked:** LiDAR detects an object within 250 km x sqrt(size / 10 cm), capped at 433 km (small pieces only up close). The point cloud gives size and shape with 8% error (growing with range); the camera classifies the material (aluminium 2700, composite 1600, insulation foil 250, titanium or steel 5500 kg/m³; an intact spacecraft is recognised and uses 250 kg/m³ bulk density) with 85% accuracy; a shape factor adds 15% scatter. Mass estimate = density x volume x shape. | 250 km, 8%, 85% | tab sliders |
| A-87 | **Network sharing:** every detection is shared with all stations at once. Each later scan by any station is fused (geometric mean), which is why the debris mass error falls from about 36% after one scan to about 18%. | | |
| A-88 | Mass errors matter physically: the true mass sets the push actually achieved, the estimated mass sets how long a station fires. Under-estimates leave the job unfinished (more passes), over-estimates waste beam time. | | |
| A-89 | Each object is handled by the stations of its own altitude band (eccentric orbits still dip into range). Orbits are Kepler plus J2 with the CSV altitude as the mean altitude (as everywhere else, A-04). Time step 60 s, relative motion inside a step is linear. The 3-D playback stores one new orbit per beam pass (heavy objects: once 5 m/s of push has added up) and glides between them. Layers with more than 30,000 targets are split into interleaved chunks that run in parallel; every chunk sees the layer's whole station network, and a station busy with one chunk's target is also counted busy for the others (its busy time is multiplied by the number of chunks), so beam capacity is not overstated. Any number of stations from 1 up is allowed; each layer gets at least one. With "Run on: GPU" each layer runs whole instead (exact station sharing); propagation and screening run on CUDA, fire control on the CPU. | 60 s | `beam.py` |

**What the beam network shows (defaults: clear 90% of the debris in every layer, 60-day limit, all 378,066 targets
simulated, about 14 minutes on a 10-core laptop):** every layer reaches the target; the whole of LEO is there after
22.8 days (orbit 326). The busy low layers are fastest (234 to 1,019 km within 1.1 to 4.1 days), 1,019 to 1,411 km take
5.6 and 8.7 days, and the three sparse layers above 1,410 km (32 stations each, 8 planes of 4) take 17 to 23 days. Half of
all debris is gone by orbit 9 (0.6 days). LiDAR finds 173,565 of the 173,900 untracked objects. A layer stops once it
reaches the target, so only 2 of the 42,000 dead satellites come down: at about a tonne each, a 15 N push moves them a
few m/s per pass, so they stay a job for the removal tugs (or months of spare beam time). The beam energy is about
3,300 MWh.

## 10. Known limitations (say these before the judges ask)

1. Mean-element propagation: absolute positions drift from osculating truth by up to ~1,000 km per day in LEO. The **relative** statistics (uncertainty growth, Pc, flux) are what we use, and those match RK4.
2. Shell-model projections depend on the calibration A-30. Present them as **relative** (with vs without the solution), not as absolute forecasts.
3. Collision avoidance is decided at one lead time (24 h). Real operations re-assess at T-72/24/8 h.
4. Station-kept GEO satellites sit in longitude slots; the flux model averages over longitude.
5. Beam network: atmospheric drag on fragments still in the shell, beam-pointing errors and safety holds (no firing when an
   active satellite is near the line of fire) are not simulated; long-range plasma-ablation beams are 2199 technology,
   extrapolated from today's laser-ablation lab results.
