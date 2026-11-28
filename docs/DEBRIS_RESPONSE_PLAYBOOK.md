# Debris response playbook: what to do when small, medium or large debris comes across

The playbook is implemented in `sim/policy.py` and runs in the **Encounter lab** tab. Every
conjunction the simulator finds is labelled with one of these actions:

| Action | Colour | Meaning |
|---|---|---|
| MONITOR | green | Pc below the watch threshold (default 1e-6). Keep routine tracking. |
| REFINE | yellow | Pc between watch and manoeuvre thresholds, **or** the covariance is so large that Pc is diluted. Task extra sensor passes, re-assess at T-24 h and T-8 h. |
| MANEUVER | orange | Pc ≥ threshold, enough lead time and fuel. Plan the smallest burn that brings Pc below a tenth of the threshold, publish the new ephemeris. |
| SHIELD_ATTITUDE | red | Pc ≥ threshold but no time (< 2 h) or no propulsion: rotate shield-forward, minimise cross-section, safe-mode the payload. |
| BLIND | purple | The threat is not visible to operators (below detection or lost track). Only shielding and better sensors help. |
| NUDGE | blue | Two dead objects on a collision course: laser photon-pressure or tug push ("just-in-time collision avoidance"). |

**Consequence weighting:** if a collision would be catastrophic (impact energy > 40 J/g, so both
objects break up and seed the cascade), the manoeuvre threshold is made 10× stricter.

---

## SMALL debris: 1-10 cm

**What it is:** paint flakes up to bolt- and fragment-size pieces. In the CSV, "small" covers
0.05-200 kg, but the dangerous population is mostly **below the 4 cm catalogue limit**: about 2.8
million lethal 1-4 cm fragments (power-law extrapolation, assumption A-41).

**Why it matters:** at 10 km/s a 1 cm aluminium fragment carries roughly the kinetic energy of a
small car at highway speed. In our model **lethal fragments below detection are the #1 killer: 292 of
467 satellites lost per year** (business as usual).

**What to do**
1. **Protect, don't dodge.** Fit add-on stuffed-Whipple shield panels in orbit (servicer robots),
   most-exposed satellites first. This raises the lethal size from 1 cm to 2.5 cm and cuts small-debris losses by ~90% on fitted satellites.
2. **Fly shield-forward:** put the shielded face on the ram (velocity) side, where most small
   debris arrives (encounter angles 60-160° in LEO, see the Risk tab).
3. **Design for survival:** redundant, physically separated critical units (two flight computers on
   opposite sides), shielded harness, fault-tolerant power.
4. **Make the invisible visible:** the space-based sensor network lowers detection to ~1-2 cm, turning
   some "BLIND" threats into trackable ones.
5. **Thin the population:** laser nudging lowers fragment perigees so they re-enter.
6. Manoeuvre only if the fragment is tracked **and** Pc ≥ threshold. Never on every low-quality alert,
   because running out of fuel also kills a satellite.

**Encounter lab result (2 cm fragment, 120 m predicted miss, 24 h warning):**
business as usual: BLIND, satellite lost with P = 2.6e-5. With our solution: still not trackable, but
the shield stops it, so P(loss) drops to 0.

---

## MEDIUM debris: 10 cm to 1 m

**What it is:** large fragments, panels, cubesats, small dead satellites. Always trackable with
modern sensors.

**Why it matters:** any hit ends the mission. Our 30 cm, 3.2 kg example hitting a 7.5 t satellite at
10 km/s is just below the 40 J/g catastrophic threshold (22 J/g), but it still releases ~390 fragments
≥ 10 cm and ~20,000 ≥ 1 cm. Against a lighter satellite (< 4 t) the same hit is fully catastrophic.

**What to do**
1. **Screen 7 days ahead** against the full catalogue (our engine: 500k objects in ~2 s).
2. **Decide on probability of collision (Pc), not miss distance.** Default threshold 1e-4, 10× stricter (1e-5) when the hit would be catastrophic.
3. **If Pc is diluted** (covariance hundreds of metres or more), do not decide yet. Task radar/optical passes and re-assess at T-24 h and T-8 h (REFINE).
4. **Burn early and small:** an along-track burn more than ~half an orbit before closest approach. With 23 h of lead time,
   **3-9 mm/s** opens the miss distance to ~1-2 km (Pc from 1e-4 down to 1e-6). A radial burn is used only when lead time is short.
5. **Coordinate:** publish the new ephemeris through the ISO hub so no one dodges into you.
6. If both objects are dead: **laser just-in-time nudge**.

**Encounter lab result (30 cm fragment):** business as usual: manoeuvre, P(loss) from 1.5e-4 to 8.4e-6.
With our solution: smaller covariance, so a 3.5 mm/s burn (less fuel), P(loss) down to 8.2e-6.

---

## LARGE debris: > 1 m (dead satellites, rocket bodies, stations)

**What it is:** 80,000 dead satellites, including 3,000 still in the GEO belt and a 352-tonne dead station.

**Why it matters:** a collision is catastrophic for **both** objects: the 2.5 t example creates ~5,000
fragments ≥ 10 cm and ~260,000 ≥ 1 cm. This is the trigger of the Kessler cascade the brief warns
about ("breaking one creates more debris").

**What to do**
1. **Stricter threshold, wider margin:** consequence-weighted Pc threshold (10× lower). Plan the burn to reach Pc < 1e-6.
2. **Put it on the removal list:** rank every dead object by criticality (Removal tab) and send ADR tugs to
   the top of the list. The autograd optimiser says the tugs should work in **700-800 km**, where dead mass,
   collision rate, long lifetime and active satellites overlap.
3. **Capture whole:** robotic arm or docking plate for cooperative objects; net or contact-less
   eddy-current detumbling first for tumbling ones. **Never fragment** (no anti-satellite weapons, no shedding harpoons).
4. **Dispose by band:**
   - **LEO:** controlled re-entry over the South Pacific uninhabited area (Δv ~180-220 m/s from 700-850 km).
   - **GEO:** boost to the graveyard belt +300 km (Δv ~11 m/s). Fix the 3,000 dead objects still in the GEO belt first:
     their inclinations have drifted to ~10°, so they cross the active ring at ~0.5 km/s twice a day.
   - **MEO:** move to a stable disposal orbit away from the navigation shells (+500 km).
   - **Station-class (> 20 t):** several tugs, or controlled in-orbit dismantling into pieces that can be de-orbited.
5. **Two dead objects on a collision course:** just-in-time nudge (laser or tug push) days before closest approach.

**Encounter lab result (dead 2.5 t satellite):** manoeuvre; business as usual 8.5 mm/s,
with our solution 4.3 mm/s (better tracking means half the fuel). P(loss) from 3.3e-4 to about 1e-6.

---

## Decision timeline for any warning

| Time to closest approach | Action |
|---|---|
| T-7 d | Screening finds the approach. Record it, compute Pc. |
| T-72 h | If Pc ≥ watch threshold, task extra tracking (REFINE). |
| T-24 h | Re-compute Pc with the new data. If Pc ≥ threshold, plan the burn and notify the ISO hub. |
| T-8 h | Final go/no-go. Execute the burn (along-track if > ~45 min before closest approach). |
| T < 2 h | Too late to burn: protective attitude, safe-mode the payload. |
| After | Verify the post-manoeuvre orbit, publish it, update the catalogue. If a collision happened: report fragments within 24 h and start cloud tracking. |

## Band-specific notes

| Band | Typical encounter | Main threat | Main response |
|---|---|---|---|
| LEO 160-2,000 km | 9.3 km/s, crossing to head-on | Small fragments, dead satellites at 600-900 km | Shields + sensors + removal at 700-800 km + 5-year disposal |
| MEO 2,000-35,000 km | ~3 km/s | Dead navigation satellites | Disposal orbits; avoidance works when tracked |
| GEO 35,786 km | 0.1-0.5 km/s, shallow | Dead satellites drifting in inclination | Graveyard boost of the 3,000 dead GEO objects; optical tracking upgrade (avoidance currently diluted) |
| Graveyard 36,000-37,000 km | ~0.4 km/s | Self-colliding dense dead field (85k debris) | Keep it away from GEO: circularise and raise; monitor fragment clouds |
