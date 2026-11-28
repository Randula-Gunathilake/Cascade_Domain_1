"""
Decision logic: what to do when debris comes across.

Translates a conjunction (probability of collision, geometry, object size,
lead time) into an action using a size-tiered playbook:

  small  (< 10 cm)   mostly untrackable -> shielding, attitude, sensor tasking
  medium (10 cm-1 m) trackable           -> Pc-based avoidance manoeuvre
  large  (> 1 m)     catastrophic        -> stricter threshold, wide-margin manoeuvre,
                                            flag for Active Debris Removal, never fragment

The same rules are written up in docs/DEBRIS_RESPONSE_PLAYBOOK.md.
"""
from __future__ import annotations

import math

from .config import SimParams

ACTIONS = {
    "MONITOR": dict(color="#4ade80", label="Monitor",
                    text="Risk below watch threshold. Keep routine tracking."),
    "REFINE": dict(color="#facc15", label="Refine orbit",
                   text="Task extra sensor passes to shrink the covariance, re-assess at T-24 h and T-8 h."),
    "MANEUVER": dict(color="#f97316", label="Avoidance manoeuvre",
                     text="Plan and execute a collision-avoidance burn; share the new ephemeris with all operators."),
    "SHIELD_ATTITUDE": dict(color="#ef4444", label="Protective attitude",
                            text="No time / no fuel to manoeuvre: rotate so the shield faces the threat and the "
                                 "cross-section is minimal; safe-mode the payload."),
    "BLIND": dict(color="#a855f7", label="Untracked threat",
                  text="Operators cannot see this object. Only shielding and better sensors reduce this risk."),
    "NUDGE": dict(color="#38bdf8", label="Just-in-time nudge",
                  text="Neither object can manoeuvre: laser photon-pressure nudge or tug push to open the miss distance."),
}

SIZE_PLAYBOOK = {
    "small": dict(
        range="1 - 10 cm (mass ~0.05 - 200 kg in the CSV; most below 10 cm are not tracked)",
        threat="Lethal at 10 km/s: a 1 cm aluminium sphere carries the energy of a bowling ball at 100 km/h. "
               "Too many and too poorly tracked for routine manoeuvres.",
        primary=["Add-on stuffed-Whipple shield panels installed in orbit by servicer robots",
                 "Fly 'shield-forward' attitude: put the shield on the ram face, minimise cross-section",
                 "Redundant, separated critical components (two flight computers on opposite sides)"],
        secondary=["Space-based sensor pickets to detect 1-4 cm fragments, turning some into trackable threats",
                   "Laser nudging of small fragments to lower their perigee so they re-enter",
                   "Manoeuvre only when tracked and Pc > threshold"],
        never=["Ignore it because it is small", "Spend fuel on every low-quality alert (fuel exhaustion = dead satellite)"],
    ),
    "medium": dict(
        range="10 cm - 1 m (fragments, cubesats, panels, smaller dead satellites)",
        threat="Always trackable with modern sensors; any hit is catastrophic for the satellite and creates new debris.",
        primary=["Probability-of-collision screening 7 days ahead; above the Pc threshold, perform an avoidance manoeuvre",
                 "Along-track burn 1 orbit or more before TCA (cheapest in delta-v)",
                 "Share maneuver plans through the ISO coordination hub so two satellites do not dodge into each other"],
        secondary=["If Pc is diluted (large covariance), task extra radar/optical passes before deciding",
                   "If both objects are dead: laser photon-pressure 'just-in-time' nudge"],
        never=["Use kinetic interception or explosives", "Manoeuvre without publishing the new ephemeris"],
    ),
    "large": dict(
        range="> 1 m (dead satellites, rocket bodies, stations)",
        threat="A collision is catastrophic for both objects (energy > 40 J/g) and can release thousands of fragments: "
               "this is the trigger of the Kessler cascade.",
        primary=["Use a 10x stricter Pc threshold (consequence-weighted) and a larger miss-distance margin",
                 "Put the dead object on the Active Debris Removal list ranked by criticality",
                 "Capture whole (robotic arm or docking plate, net for tumbling objects); never break it up",
                 "LEO: controlled re-entry over the South Pacific uninhabited area; GEO: boost to graveyard; MEO: disposal orbit"],
        secondary=["Detumble with eddy-current or contact-less methods before capture",
                   "For station-class masses: multiple tugs or in-orbit dismantling into controlled pieces"],
        never=["Fragment it (anti-satellite weapons, harpoons that shed pieces)", "Leave it above 600 km"],
    ),
}


def emr_j_per_g(m_proj_kg, m_target_kg, v_kms):
    """Energy-to-mass ratio (catastrophic if > 40 J/g, NASA SBM)."""
    return 0.5 * m_proj_kg * (v_kms * 1000) ** 2 / (m_target_kg * 1000)


def sbm_fragments(m1_kg, m2_kg, v_kms, lc_m):
    """NASA Standard Breakup Model collision fragment count N(>= Lc)."""
    mp, mt = min(m1_kg, m2_kg), max(m1_kg, m2_kg)
    catastrophic = emr_j_per_g(mp, mt, v_kms) > 40.0
    M = (m1_kg + m2_kg) if catastrophic else mp * v_kms ** 2
    return 0.1 * M ** 0.75 * lc_m ** -1.71, catastrophic


def required_miss_km(sigma_b_km, hbr_km, pc_target):
    """Miss distance that brings the (isotropic) Pc down to pc_target."""
    s2 = sigma_b_km ** 2
    arg = hbr_km ** 2 / (2 * s2 * pc_target)
    if arg <= 1.0:
        return 0.0
    return sigma_b_km * math.sqrt(2 * math.log(arg))


def maneuver_dv(sep_needed_km, lead_s, mean_motion):
    """Delta-v [m/s] to open the miss distance by sep_needed_km.

    Along-track burns grow separation as ~3*dv*t (Clohessy-Wiltshire secular term).
    With less than ~half an orbit of lead time, use a radial burn (amplitude 2*dv/n)."""
    if sep_needed_km <= 0:
        return 0.0, "none"
    if lead_s * mean_motion > 1.0:
        return sep_needed_km / (3 * lead_s) * 1000.0, "along-track"
    return sep_needed_km * mean_motion / 2 * 1000.0, "radial"


def decide(pc, pc_max, miss_km, lead_s, sigma_b_km, hbr_km, obj_size, obj_known, catastrophic,
           target_maneuverable, mean_motion, p: SimParams, both_dead=False):
    thr = p.pc_maneuver / (10.0 if catastrophic else 1.0)
    out = dict(threshold=thr)
    if not obj_known:
        out.update(action="BLIND")
    elif both_dead and pc >= thr:
        out.update(action="NUDGE")
    elif pc >= thr:
        if target_maneuverable and lead_s >= 2 * 3600:
            out.update(action="MANEUVER")
        else:
            out.update(action="SHIELD_ATTITUDE")
    elif pc >= p.pc_watch or (pc_max >= thr and sigma_b_km > 0.5):
        out.update(action="REFINE")
    else:
        out.update(action="MONITOR")

    if out["action"] in ("MANEUVER", "REFINE", "NUDGE"):
        target = required_miss_km(sigma_b_km, hbr_km, thr / 10)
        sep = max(0.0, target - miss_km)
        dv, kind = maneuver_dv(sep, lead_s, mean_motion)
        out.update(dv_ms=dv, burn=kind, target_miss_km=target)
    return out
