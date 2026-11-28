"""
Single source of truth for every tunable parameter in the simulation.

Each parameter carries metadata (group, label, range, unit, help text and the
outputs it affects).  The Three.js front-end reads this schema from the API and
builds its control panel from it, so adding a parameter here makes it appear in
the UI automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from typing import Any

# ---------------------------------------------------------------------------
# Parameter schema
# ---------------------------------------------------------------------------
# kind: "float" | "int" | "bool" | "log" (slider over log10 of the value)
# affects: which result panels change when this parameter moves.  Used by the
#          UI to show "this slider changes -> X" chips.

PARAM_SCHEMA: list[dict[str, Any]] = [
    # ---------------- Prediction & physics --------------------------------
    dict(key="horizon_hours", group="Prediction & physics", label="Prediction horizon",
         kind="float", default=24.0, min=2, max=168, step=1, unit="h",
         help="How far ahead trajectories, uncertainty clouds and conjunctions are predicted.",
         affects=["trajectory", "uncertainty", "conjunctions"]),
    dict(key="screen_step_s", group="Prediction & physics", label="Screening time step",
         kind="float", default=120.0, min=30, max=600, step=10, unit="s",
         help="Coarse step used to find close approaches before refining each one with Newton iterations.",
         affects=["conjunctions"]),
    dict(key="use_j2", group="Prediction & physics", label="Earth oblateness (J2)",
         kind="bool", default=True,
         help="Include the J2 term: orbit planes precess (RAAN drift), perigee rotates.",
         affects=["trajectory", "uncertainty", "conjunctions"]),
    dict(key="use_drag", group="Prediction & physics", label="Atmospheric drag",
         kind="bool", default=True,
         help="Include drag (LEO only). Drives orbital decay and along-track uncertainty growth.",
         affects=["trajectory", "uncertainty", "kessler"]),
    dict(key="solar_flux", group="Prediction & physics", label="Solar activity F10.7",
         kind="float", default=150.0, min=70, max=300, step=5, unit="sfu",
         help="Higher solar activity heats the thermosphere: more drag, faster decay, bigger along-track errors.",
         affects=["trajectory", "uncertainty", "kessler"]),

    # ---------------- Tracking & uncertainty ------------------------------
    dict(key="sigma_pos0_m", group="Tracking & uncertainty", label="Catalog position error (LEO, epoch)",
         kind="float", default=150.0, min=10, max=3000, step=10, unit="m",
         help="1-sigma along-track error of a freshly tracked large LEO object. MEO/GEO/small objects scale from this.",
         affects=["uncertainty", "conjunctions", "risk", "kessler"]),
    dict(key="sigma_growth_m_day", group="Tracking & uncertainty", label="Error growth rate",
         kind="float", default=400.0, min=10, max=5000, step=10, unit="m/day",
         help="How fast the along-track error grows between observations (velocity + drag mis-modelling).",
         affects=["uncertainty", "conjunctions", "risk", "kessler"]),
    dict(key="drag_uncertainty", group="Tracking & uncertainty", label="Drag model uncertainty",
         kind="float", default=0.20, min=0.0, max=0.8, step=0.05, unit="1-sigma",
         help="Relative uncertainty of air density x ballistic coefficient. Creates quadratic along-track growth in LEO.",
         affects=["uncertainty"]),
    dict(key="mc_samples", group="Tracking & uncertainty", label="Monte-Carlo particles",
         kind="int", default=600, min=100, max=4000, step=100, unit="",
         help="Number of perturbed copies of the selected object propagated with the full force model.",
         affects=["uncertainty"]),

    # ---------------- Collision decision rules ----------------------------
    dict(key="pc_maneuver", group="Collision decision rules", label="Manoeuvre threshold Pc",
         kind="log", default=1e-4, min=1e-7, max=1e-2, step=0.25, unit="",
         help="If probability of collision exceeds this, the satellite performs an avoidance manoeuvre.",
         affects=["conjunctions", "risk", "kessler", "playbook"]),
    dict(key="pc_watch", group="Collision decision rules", label="Watch threshold Pc",
         kind="log", default=1e-6, min=1e-9, max=1e-3, step=0.25, unit="",
         help="Above this, extra sensor tasking is requested to shrink the covariance before deciding.",
         affects=["conjunctions", "playbook"]),
    dict(key="screen_km", group="Collision decision rules", label="Reporting miss distance",
         kind="float", default=10.0, min=0.5, max=50, step=0.5, unit="km",
         help="Close approaches closer than this are listed as conjunctions.",
         affects=["conjunctions"]),
    dict(key="hbr_pad_m", group="Collision decision rules", label="Hard-body safety pad",
         kind="float", default=2.0, min=0, max=30, step=1, unit="m",
         help="Extra radius added to the combined object size when computing Pc (conservative screening).",
         affects=["conjunctions", "risk", "kessler"]),
    dict(key="cam_success", group="Collision decision rules", label="Manoeuvre execution success",
         kind="float", default=0.97, min=0.5, max=1.0, step=0.01, unit="",
         help="Probability that a commanded avoidance manoeuvre is executed correctly and in time.",
         affects=["risk", "kessler"]),
    dict(key="cam_capable", group="Collision decision rules", label="Fleet able to manoeuvre",
         kind="float", default=0.80, min=0.0, max=1.0, step=0.05, unit="fraction",
         help="Fraction of active satellites with propulsion and fuel for avoidance manoeuvres.",
         affects=["risk", "kessler"]),

    # ---------------- Debris environment ----------------------------------
    dict(key="catalog_min_cm", group="Debris environment", label="Catalog size limit",
         kind="float", default=4.0, min=1, max=10, step=0.5, unit="cm",
         help="Smallest fragment in satellites.csv (0.05 kg ~ 4 cm). Smaller fragments exist but are not in the file.",
         affects=["risk", "kessler"]),
    dict(key="size_exponent", group="Debris environment", label="Small-debris power law",
         kind="float", default=1.6, min=1.0, max=2.5, step=0.05, unit="",
         help="Cumulative size distribution N(>d) ~ d^-alpha below the catalog limit (NASA breakup model ~1.6-1.7).",
         affects=["risk", "kessler"]),
    dict(key="lethal_cm", group="Debris environment", label="Lethal size (unshielded)",
         kind="float", default=1.0, min=0.2, max=4, step=0.1, unit="cm",
         help="Smallest fragment that can end the mission of an unshielded satellite.",
         affects=["risk", "kessler"]),
    dict(key="critical_area", group="Debris environment", label="Critical area fraction",
         kind="float", default=0.35, min=0.05, max=1.0, step=0.05, unit="",
         help="Fraction of the satellite's cross-section where a sub-catalog hit is mission-ending.",
         affects=["risk", "kessler"]),
    dict(key="breakup_yield", group="Debris environment", label="Breakup yield calibration",
         kind="log", default=0.03, min=0.003, max=1.0, step=0.1, unit="x NASA SBM",
         help="Effective share of the NASA breakup-model fragment count that ends up as long-lived lethal debris "
              "(glancing hits, short-lived eccentric fragments). 1.0 = raw model, which makes the CSV catalogue "
              "run away within a year, which is inconsistent with the scenario. See docs/ASSUMPTIONS.md (A-30).",
         affects=["kessler"]),
    dict(key="vuln_threshold", group="Debris environment", label="'Vulnerable' if P(loss)/yr >",
         kind="log", default=5e-3, min=1e-5, max=1e-1, step=0.25, unit="per year",
         help="A satellite is flagged vulnerable when its annual probability of a mission-ending hit exceeds this "
              "(5e-3/yr = 5% chance of being destroyed during a 10-year mission).",
         affects=["risk"]),

    # ---------------- Our solution (levers) -------------------------------
    dict(key="sensor_upgrade", group="Our solution levers", label="Space-based sensor network",
         kind="float", default=0.6, min=0.0, max=1.0, step=0.05, unit="deployment",
         help="0 = today's ground sensors. 1 = full in-orbit picket network: detects down to 1 cm, recovers lost (untracked) objects, cuts covariance 75%.",
         affects=["uncertainty", "conjunctions", "risk", "kessler"]),
    dict(key="shield_fraction", group="Our solution levers", label="Satellites fitted with shield kits",
         kind="float", default=0.5, min=0.0, max=1.0, step=0.05, unit="fraction",
         help="Share of active satellites upgraded in orbit with add-on Whipple shield panels by servicer robots.",
         affects=["risk", "kessler"]),
    dict(key="shield_lethal_cm", group="Our solution levers", label="Lethal size (shielded)",
         kind="float", default=2.5, min=1.0, max=4.0, step=0.1, unit="cm",
         help="Smallest fragment that defeats a stuffed-Whipple add-on shield.",
         affects=["risk", "kessler"]),
    dict(key="adr_per_year", group="Our solution levers", label="Large dead objects removed / year",
         kind="int", default=120, min=0, max=1500, step=10, unit="objects/yr",
         help="Active Debris Removal tugs capture whole dead satellites (never fragmenting them).",
         affects=["kessler", "adr"]),
    dict(key="adr_optimised", group="Our solution levers", label="Optimise ADR targeting (autograd)",
         kind="bool", default=True,
         help="Use PyTorch gradients through the debris-evolution model to choose which altitude shells to clean.",
         affects=["kessler", "adr"]),
    dict(key="pmd_compliance", group="Our solution levers", label="End-of-life disposal compliance",
         kind="float", default=0.90, min=0.0, max=1.0, step=0.05, unit="fraction",
         help="Share of retiring satellites that de-orbit (LEO) or boost to graveyard (GEO). Driven by legislation (deposit bonds).",
         affects=["kessler"]),
    dict(key="laser_nudge", group="Our solution levers", label="Laser debris nudging (LEO)",
         kind="float", default=0.03, min=0.0, max=0.3, step=0.01, unit="fraction/yr",
         help="Fraction of small LEO fragments per year whose perigee is lowered by ground/space lasers so they re-enter.",
         affects=["kessler"]),

    # ---------------- Long-term projection --------------------------------
    dict(key="years", group="Long-term projection", label="Projection length",
         kind="int", default=25, min=5, max=60, step=1, unit="years",
         help="How far the debris-population model is run.",
         affects=["kessler"]),
    dict(key="launch_multiplier", group="Long-term projection", label="Launch rate vs replacement",
         kind="float", default=1.0, min=0.0, max=3.0, step=0.1, unit="x",
         help="1.0 = launch exactly enough to replace retiring satellites. 2.0 = fleet keeps growing.",
         affects=["kessler"]),
    dict(key="baseline_pmd", group="Long-term projection", label="Baseline disposal compliance",
         kind="float", default=0.55, min=0.0, max=1.0, step=0.05, unit="fraction",
         help="Disposal compliance in the 'business as usual' comparison scenario.",
         affects=["kessler"]),
]

# Levers that define "our solution". The baseline scenario sets these to the
# values below so that the UI can always show "with vs without".
BASELINE_OVERRIDES = dict(
    sensor_upgrade=0.0,
    shield_fraction=0.0,
    adr_per_year=0,
    laser_nudge=0.0,
)


@dataclass
class SimParams:
    """Typed container for all parameters. Built from the schema defaults."""
    values: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        merged = {p["key"]: p["default"] for p in PARAM_SCHEMA}
        for k, v in (self.values or {}).items():
            if k in merged:
                merged[k] = _coerce(k, v)
        self.values = merged

    def __getattr__(self, item):
        vals = self.__dict__.get("values")
        if vals is not None and item in vals:
            return vals[item]
        raise AttributeError(item)

    def replace(self, **kw) -> "SimParams":
        v = dict(self.values)
        v.update(kw)
        return SimParams(v)

    def baseline(self) -> "SimParams":
        """Same physics, but our solution levers switched off."""
        kw = dict(BASELINE_OVERRIDES)
        kw["pmd_compliance"] = self.values["baseline_pmd"]
        kw["adr_optimised"] = False
        return self.replace(**kw)

    def subset(self, keys) -> dict:
        return {k: self.values[k] for k in keys}

    def to_dict(self) -> dict:
        return dict(self.values)


_SCHEMA_BY_KEY = {p["key"]: p for p in PARAM_SCHEMA}


def _coerce(key, value):
    spec = _SCHEMA_BY_KEY[key]
    kind = spec["kind"]
    if kind == "bool":
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes", "on")
        return bool(value)
    if kind == "int":
        v = int(round(float(value)))
    else:
        v = float(value)
    lo, hi = spec.get("min"), spec.get("max")
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def schema_json() -> list[dict]:
    return PARAM_SCHEMA
