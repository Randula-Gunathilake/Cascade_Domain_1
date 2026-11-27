"""
Loading and enriching satellites.csv.

Every row becomes a set of orbital elements plus physical properties
(characteristic size, hard-body radius, ballistic coefficient).  The derived
tensors are cached in ``cache/catalog.pt`` so that later runs start fast.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .orbits import DTYPE, RE, Elements, true_to_mean

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "satellites.csv"
CACHE_PATH = ROOT / "cache" / "catalog.pt"

BANDS = ["LEO", "MEO", "GEO", "GRAVEYARD"]
STATUSES = ["active", "dead", "debris"]
SIZES = ["small", "medium", "large"]

EPOCH_YEAR = 2199          # 99 AR: catalogue snapshot epoch (assumption A-02)

# Physical size model (assumptions A-10 .. A-13)
INTACT_BULK_DENSITY = 250.0   # kg/m^3, spacecraft average bulk density
SPAN_ACTIVE = 1.8             # deployed solar arrays enlarge the collision radius
SPAN_DEAD = 1.5
CD = 2.2                      # drag coefficient


def _fragment_diameter(mass_kg: np.ndarray) -> np.ndarray:
    """NASA Standard Breakup Model density relation rho = 92.937 d^-0.74 kg/m^3
    gives m = (pi/6) * 92.937 * d^2.26  ->  d = (m / 48.66)^(1/2.26)."""
    return (mass_kg / 48.66) ** (1 / 2.26)


def _intact_diameter(mass_kg: np.ndarray) -> np.ndarray:
    return (6 * mass_kg / (math.pi * INTACT_BULK_DENSITY)) ** (1 / 3)


@dataclass
class Catalog:
    df: pd.DataFrame                 # original columns + derived columns
    el: Elements                     # orbital elements as torch tensors
    band: torch.Tensor               # int codes
    status: torch.Tensor
    size: torch.Tensor
    tracked: torch.Tensor            # bool
    mass: torch.Tensor               # kg
    radius_m: torch.Tensor           # collision (hard-body) radius
    diameter_m: torch.Tensor         # characteristic size

    def __len__(self):
        return len(self.df)

    @property
    def ids(self):
        return self.df["satellite_id"].values

    def find(self, sat_id: str) -> int:
        hits = np.nonzero(self.df["satellite_id"].values == sat_id)[0]
        if len(hits) == 0:
            raise KeyError(sat_id)
        return int(hits[0])


def load_catalog(force: bool = False, verbose: bool = True) -> Catalog:
    df = pd.read_csv(CSV_PATH)
    if verbose:
        print(f"[data] loaded {len(df):,} objects from {CSV_PATH.name}")

    if CACHE_PATH.exists() and not force:
        blob = torch.load(CACHE_PATH, weights_only=False)
        if blob.get("n") == len(df):
            return _from_blob(df, blob)

    band = df["orbital_band"].map({b: i for i, b in enumerate(BANDS)}).values
    status = df["status"].map({s: i for i, s in enumerate(STATUSES)}).values
    size = df["size_class"].map({s: i for i, s in enumerate(SIZES)}).values
    mass = df["mass_kg"].values.astype(np.float64)
    intact = status != 2

    diameter = np.where(intact, _intact_diameter(mass), _fragment_diameter(mass))
    span = np.where(status == 0, SPAN_ACTIVE, np.where(status == 1, SPAN_DEAD, 1.0))
    radius = 0.5 * diameter * span
    # very large structures (stations) – radius from mass with a lattice factor
    radius = np.where(mass > 50_000, 0.5 * diameter * 3.0, radius)
    area = math.pi * radius ** 2
    bc = CD * area / mass

    # Orbital elements.  altitude_km is the mean altitude -> a = RE + alt.
    # The CSV has no argument of perigee: assume 0 (assumption A-04), so the
    # true anomaly is measured from the ascending node.
    a = RE + df["altitude_km"].values
    e = df["eccentricity"].values
    inc = np.radians(df["inclination_deg"].values)
    raan = np.radians(df["raan_deg"].values)
    nu = np.radians(df["true_anomaly_deg"].values)
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=DTYPE)
    M0 = true_to_mean(t(nu), t(e))

    blob = dict(
        n=len(df), a=t(a), e=t(e), i=t(inc), raan=t(raan), argp=torch.zeros(len(df), dtype=DTYPE),
        M0=M0, bc=t(bc), band=torch.as_tensor(band, dtype=torch.int64),
        status=torch.as_tensor(status, dtype=torch.int64), size=torch.as_tensor(size, dtype=torch.int64),
        tracked=torch.as_tensor(df["tracked"].values.astype(bool)), mass=t(mass), radius=t(radius),
        diameter=t(diameter),
    )
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, CACHE_PATH)
    return _from_blob(df, blob)


def _from_blob(df, b) -> Catalog:
    el = Elements(b["a"], b["e"], b["i"], b["raan"], b["argp"], b["M0"], b["bc"])
    df = df.copy()
    df["perigee_km"] = (b["a"] * (1 - b["e"]) - RE).numpy()
    df["apogee_km"] = (b["a"] * (1 + b["e"]) - RE).numpy()
    df["radius_m"] = b["radius"].numpy()
    df["diameter_m"] = b["diameter"].numpy()
    return Catalog(df=df, el=el, band=b["band"], status=b["status"], size=b["size"], tracked=b["tracked"],
                   mass=b["mass"], radius_m=b["radius"], diameter_m=b["diameter"])


# ---------------------------------------------------------------------------
# Dataset summary & compliance findings (used by the UI "Overview" tab)
# ---------------------------------------------------------------------------
def summarize(cat: Catalog) -> dict:
    df = cat.df
    out = {"total": int(len(df))}
    out["by_band_status"] = {
        b: {s: int(((df.orbital_band == b) & (df.status == s)).sum()) for s in STATUSES} for b in BANDS
    }
    out["by_band_size"] = {
        b: {s: int(((df.orbital_band == b) & (df.size_class == s)).sum()) for s in SIZES} for b in BANDS
    }
    out["untracked_by_band"] = {b: int(((df.orbital_band == b) & (~df.tracked)).sum()) for b in BANDS}
    out["operators"] = int(df.origin.nunique())

    dead = df[df.status == "dead"]
    leo_dead = dead[dead.orbital_band == "LEO"]
    findings = [
        dict(key="geo_dead", severity="high",
             title="Dead satellites left in the GEO belt",
             value=int((dead.orbital_band == "GEO").sum()),
             detail="Should have been boosted to the graveyard belt (+235 km + area/mass term). "
                    "Their inclinations have drifted to ~10 deg, so they cross the active GEO ring at ~0.5 km/s twice a day."),
        dict(key="leo_dead_long_lived", severity="high",
             title="Dead LEO satellites above 600 km",
             value=int((leo_dead.altitude_km > 600).sum()),
             detail="Natural decay takes decades to centuries above ~600 km. These are the fuel for a collision cascade."),
        dict(key="untracked", severity="medium",
             title="Catalogued objects with lost tracking",
             value=int((~df.tracked).sum()),
             detail="Known to exist but not currently tracked: operators cannot screen against them."),
        dict(key="station", severity="critical",
             title="Largest dead object",
             value=f"{df.loc[df.mass_kg.idxmax(), 'satellite_id']} ({df.mass_kg.max()/1000:.0f} t at "
                   f"{df.loc[df.mass_kg.idxmax(), 'altitude_km']:.0f} km)",
             detail="A dead space-station-class object. Breaking it would release tens of thousands of fragments."),
        dict(key="graveyard_active", severity="low",
             title="Active objects in graveyard belt",
             value=int(((df.orbital_band == "GRAVEYARD") & (df.status == "active")).sum()),
             detail="Data anomaly or relocated asset – flagged for operator confirmation."),
        dict(key="heo", severity="info",
             title="Highly-elliptical objects (e > 0.3)",
             value=int((df.eccentricity > 0.3).sum()),
             detail="Molniya-type orbits that cross LEO, MEO and approach GEO altitudes."),
    ]
    out["findings"] = findings
    out["mass_by_band_t"] = {b: float(df[df.orbital_band == b].mass_kg.sum() / 1000) for b in BANDS}
    hist_edges = list(range(200, 2001, 50))
    leo = df[df.orbital_band == "LEO"]
    out["leo_altitude_hist"] = {
        "edges": hist_edges,
        **{s: np.histogram(leo[leo.status == s].altitude_km, bins=hist_edges)[0].tolist() for s in STATUSES},
    }
    return out
