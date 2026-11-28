"""Stand-alone inference with the exported weights. Needs only numpy + onnxruntime,
so it can run on a ground station, a flight computer or inside another service.

    python predict.py

Edit the two example inputs at the bottom, or import `failure_risk` / `avoidance_burn`.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent / "models"
_spec = json.loads((MODELS / "failure_features.json").read_text())
_fail = ort.InferenceSession(str(MODELS / "failure_model.onnx"))
_mspec = json.loads((MODELS / "maneuver_net.json").read_text())
_man = ort.InferenceSession(str(MODELS / "maneuver_net.onnx"))

_LIFE_ALT = np.array([200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1500, 2000])
_LIFE_YR = np.array([0.01, 0.1, 1, 5, 25, 80, 200, 500, 1000, 2000, 5000, 10000])


def _density(table, alt):
    edges = np.asarray(_spec["alt_edges_km"])
    idx = np.clip(np.searchsorted(edges, alt) - 1, 0, len(table) - 1)
    return np.asarray(table)[idx]


def _p_dead(sat, years_ahead):
    age = _spec["current_year"] - sat["launch_year"] + years_ahead
    f = {
        "age_yr": age, "age_frac": age / sat["lifespan_years"], "lifespan_years": sat["lifespan_years"],
        "altitude_km": sat["altitude_km"], "inclination_deg": sat["inclination_deg"],
        "log_mass": np.log10(sat["mass_kg"]),
        "debris_density": _density(_spec["debris_density_per_1e9km3"], sat["altitude_km"]),
        "intact_density": _density(_spec["intact_density_per_1e9km3"], sat["altitude_km"]),
        "origin_fail_rate": _spec["origin_fail_rate"].get(sat["origin"], _spec["origin_prior"]),
        "orbit_life_log10": np.log10(np.exp(np.interp(sat["altitude_km"], _LIFE_ALT, np.log(_LIFE_YR)))),
    }
    for p in _spec["purposes"]:
        f[f"purpose_{p}"] = float(sat["purpose"] == p)
    for s in _spec["sizes"]:
        f[f"size_{s}"] = float(sat["size_class"] == s)
    x = np.array([[f[k] for k in _spec["features"]]], np.float32)
    prob = [o for o in _fail.run(None, {"input": x}) if o.ndim == 2][0][0, 1]
    return 1.0 if age > sat["lifespan_years"] else float(prob)


def failure_risk(sat, horizons=(1, 5, 10)):
    """P(satellite stops operating within h years | operating now)."""
    f0 = _p_dead(sat, 0)
    return {h: float(np.clip(1 - (1 - _p_dead(sat, h)) / max(1 - f0, 1e-9), 0, 1)) for h in horizons}


def _cw(n, tau):
    s, c = np.sin(n * tau), np.cos(n * tau)
    return np.array([[s / n, 2 * (1 - c) / n, 0], [2 * (c - 1) / n, 4 * s / n - 3 * tau, 0], [0, 0, s / n]])


def _scale_to_safe(a, B, d, D):
    """Size a burn of direction d so the in-plane miss a + s*B*d has length D."""
    b = B @ d
    bb, ab, aa = b @ b, a @ b, a @ a
    if bb <= 0:
        return None
    return d * (-ab + np.sqrt(max(ab**2 - bb * (aa - D**2), 0))) / bb


def _candidate(k, a, u, B, D, n_angles=72):
    """Exact burn for candidate class k (same definition as the planner's solve_dv)."""
    if k < n_angles:
        na = np.linalg.norm(a)
        e1 = a / na if na > 1e-9 else np.cross(u, [0.0, 0.0, 1.0]) / np.linalg.norm(np.cross(u, [0.0, 0.0, 1.0]))
        e2 = np.cross(u, e1)
        th = 2 * np.pi * k / n_angles
        dv = np.linalg.pinv(B, rcond=1e-6) @ (D * (np.cos(th) * e1 + np.sin(th) * e2) - a)
    else:
        dv = _scale_to_safe(a, B, np.r_[np.eye(3), -np.eye(3)][k - n_angles], D)
    if dv is None or not np.all(np.isfinite(dv)) or np.linalg.norm(a + B @ dv) < 0.999 * D:
        return None                                       # this candidate cannot reach the safe circle
    return dv


def avoidance_burn(miss_rtn_km, rel_vel_rtn, safe_distance_km, lead_orbits, altitude_km, top_k=3,
                   return_details=False):
    """Avoidance impulse (m/s, RTN of the satellite).

    The network ranks the 78 candidate burns; the top_k are computed exactly with
    relative-motion physics and the cheapest valid one is returned, so the burn always
    reaches the safe distance.
    """
    n = np.sqrt(398600.4418 / (6378.137 + altitude_km) ** 3)
    u = np.asarray(rel_vel_rtn, float); u /= np.linalg.norm(u)
    m = np.asarray(miss_rtn_km, float); m -= (m @ u) * u
    D = safe_distance_km
    tau = lead_orbits * 2 * np.pi / n
    x = np.r_[m / D, u, np.log10(D), lead_orbits, n * 1000].astype(np.float32)[None]
    out = _man.run(None, {_man.get_inputs()[0].name: x})
    proba = [o for o in out if o.ndim == 2][0][0]
    classes = np.asarray(_mspec["classes"])
    P = np.eye(3) - np.outer(u, u)
    B = P @ _cw(n, tau)
    ranked = classes[np.argsort(-proba)]
    scored = [(int(k), float(proba[list(classes).index(k)]), _candidate(int(k), m, u, B, D)) for k in ranked]
    valid = [s for s in scored if s[2] is not None]
    best = min(valid[:top_k] or valid[:1], key=lambda s: np.linalg.norm(s[2]))
    if return_details:
        return best[2] * 1000, {"top": [(k, p, None if b is None else b * 1000) for k, p, b in scored[:top_k]],
                                "chosen": best[0]}
    return best[2] * 1000


_AXES = ["push straight up (+R)", "push forward along the orbit (+T)", "push sideways left (+N)",
         "push straight down (-R)", "push backward along the orbit (-T)", "push sideways right (-N)"]


def candidate_name(k, n_angles=72):
    """Human-readable name of candidate burn k."""
    if k < n_angles:
        return f"shift the pass to the point {k * 360 // n_angles} deg round the safe circle"
    return _AXES[k - n_angles]


# same power assumptions as src/orbital.py
_POWER = {"fusion": dict(w_per_kg=100.0, isp=5000.0, eta=0.70, duty=1.0),
          "solar": dict(w_per_kg=15.0, isp=2000.0, eta=0.60, duty=0.6)}


def explain_burn(dv_ms, lead_orbits, altitude_km, mass_kg=None, power=None, miss_rtn_km=None,
                 safe_distance_km=None):
    """Turn an RTN burn (m/s) into a plain-language instruction."""
    dv_ms = np.asarray(dv_ms, float)
    words = [("raise (push away from Earth)", "lower (push towards Earth)"),
             ("speed up (push forward along the orbit)", "slow down (push backward along the orbit)"),
             ("push sideways to the left of the orbit plane", "push sideways to the right of the orbit plane")]
    total = float(np.linalg.norm(dv_ms))
    parts = [f"{w[0] if v > 0 else w[1]} by {abs(v) * 100:.1f} cm/s"
             for v, w in zip(dv_ms, words) if abs(v) >= max(0.02 * total, 1e-6)]
    period_min = 2 * np.pi / np.sqrt(398600.4418 / (6378.137 + altitude_km) ** 3) / 60
    lines = [f"Burn: {' and '.join(parts)}  (total {total * 100:.1f} cm/s = {total * 1000:.0f} mm/s)",
             f"When: {lead_orbits:g} orbits before the close approach, about {lead_orbits * period_min:.0f} minutes ahead"]
    if mass_kg and power:
        p = _POWER[power]
        accel = 2 * p["eta"] * p["w_per_kg"] / (9.80665 * p["isp"]) * p["duty"]
        fuel_g = mass_kg * (1 - np.exp(-total / (9.80665 * p["isp"]))) * 1000
        lines.append(f"Thruster time: {total / accel:.0f} s on {power} power, using about {fuel_g:.1f} g of propellant")
    if miss_rtn_km is not None and safe_distance_km:
        lines.append(f"Effect: miss distance grows from {np.linalg.norm(miss_rtn_km) * 1000:.0f} m to at least "
                     f"{safe_distance_km * 1000:.0f} m, so the collision risk drops below 1 in 10 million")
    return "\n".join(lines)


def _rule(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def demo():
    """Narrated walk-through of both models, for presentations."""
    _rule("MODEL 1  FAILURE MODEL  (models/failure_model.onnx, LightGBM)")
    print("Question it answers: how likely is this satellite to stop working in the next 1, 5 and 10 years?")
    sats = {
        "New satellite": dict(launch_year=2199, lifespan_years=9, altitude_km=758.1, inclination_deg=53.0, mass_kg=2500.0,
                              origin="Orbital Space Agency", purpose="communications", size_class="large"),
        "Ageing satellite": dict(launch_year=2191, lifespan_years=10, altitude_km=812.0, inclination_deg=97.6, mass_kg=900.0,
                                 origin="Orbital Space Agency", purpose="observation", size_class="medium"),
    }
    for name, sat in sats.items():
        age = _spec["current_year"] - sat["launch_year"]
        print(f"\n{name}")
        print("  INPUTS (what the model is told)")
        print(f"    launched {sat['launch_year']}, designed to last {sat['lifespan_years']} years -> age {age} y, "
              f"{age / sat['lifespan_years']:.0%} of its design life used")
        print(f"    orbit: {sat['altitude_km']:.0f} km up, tilted {sat['inclination_deg']:.0f} deg to the equator "
              f"(the model also looks up how crowded with debris that altitude is)")
        print(f"    {sat['mass_kg']:.0f} kg {sat['size_class']} {sat['purpose']} satellite run by {sat['origin']} "
              f"(the model uses this operator's past failure rate)")
        print("  OUTPUT (what the model predicts)")
        risk = failure_risk(sat)
        for h, p in risk.items():
            note = "  <- reaches the end of its design life" if age + h > sat["lifespan_years"] else ""
            print(f"    chance it stops working within {h:>2} years: {p:6.1%}{note}")
        years_left = sat["lifespan_years"] - age
        print("  WHAT IT MEANS")
        if risk[1] < 0.05 and years_left <= 2:
            print(f"    Healthy now, but it retires in {years_left} years ({sat['launch_year'] + sat['lifespan_years']}). "
                  f"Book its de-orbit now, while it can still manoeuvre.")
        elif risk[1] < 0.05:
            print(f"    Low near-term risk. Plan its replacement and de-orbit for {sat['launch_year'] + sat['lifespan_years']} "
                  f"({years_left} years away) so it does not become a derelict.")
        else:
            print("    High near-term risk: prepare its de-orbit now, before it fails and can no longer move.")

    _rule("MODEL 2  AVOIDANCE NETWORK  (models/maneuver_net.onnx, neural network)")
    print("Question it answers: a piece of debris is coming. What is the cheapest safe way to move out of the way?")
    enc = dict(miss_rtn_km=[0.0231, 0.0062, -0.0424], rel_vel_rtn=[-0.009, 13.731, 4.162],
               safe_distance_km=0.324, lead_orbits=1.5, altitude_km=750.0)
    m = np.asarray(enc["miss_rtn_km"])
    v = np.asarray(enc["rel_vel_rtn"])
    print("\n  INPUTS (the close approach found by the collision screen)")
    print(f"    the debris will pass {np.linalg.norm(m) * 1000:.0f} m from the satellite "
          f"(offset up/down {m[0] * 1000:+.0f} m, forward/back {m[1] * 1000:+.0f} m, sideways {m[2] * 1000:+.0f} m)")
    print(f"    it approaches at {np.linalg.norm(v):.1f} km/s, almost head-on")
    print(f"    the pass must be at least {enc['safe_distance_km'] * 1000:.0f} m wide for a collision risk "
          f"below 1 in 10 million (depends on object sizes and tracking accuracy)")
    print(f"    we have {enc['lead_orbits']:g} orbits of warning; the satellite is {enc['altitude_km']:.0f} km up")

    dv, det = avoidance_burn(**enc, return_details=True)
    dv = dv + 0.0                                         # turn -0.0 into 0.0 for printing
    print("\n  WHAT THE NETWORK OUTPUTS: a score for each of 69 possible burns. Its top 3:")
    for rank, (k, p, b) in enumerate(det["top"], 1):
        size = "cannot reach the safe distance" if b is None else f"needs {np.linalg.norm(b) * 1000:.0f} mm/s"
        mark = "  <- chosen (cheapest of the top 3)" if k == det["chosen"] else ""
        print(f"    {rank}. {candidate_name(k):<60} confidence {p:5.1%}, {size}{mark}")
    print("    Physics then computes the chosen burn exactly, so it always reaches the safe distance.")

    print("\n  FINAL OUTPUT: the burn as three numbers [R, T, N] in metres per second")
    print(f"    {np.round(dv, 4)}")
    print(f"    R (up/down)            = {dv[0]:+.4f} m/s")
    print(f"    T (forward/backward)   = {dv[1]:+.4f} m/s   (negative = backward)")
    print(f"    N (sideways)           = {dv[2]:+.4f} m/s")
    print("\n  WHAT IT MEANS")
    text = explain_burn(dv, enc["lead_orbits"], enc["altitude_km"], mass_kg=2500, power="fusion",
                        miss_rtn_km=enc["miss_rtn_km"], safe_distance_km=enc["safe_distance_km"])
    print("    " + text.replace("\n", "\n    "))
    if abs(dv[1]) > 0.9 * np.linalg.norm(dv):
        print("    Why it works: braking lowers the orbit very slightly, so the satellite reaches the crossing point")
        print("    a moment later and the debris passes in front of it.")


if __name__ == "__main__":
    demo()
