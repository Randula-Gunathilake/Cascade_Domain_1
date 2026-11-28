"""Debris as a resource: how much material is up there, and what is it worth in orbit?

Mass comes from the data. The material split is an assumption (typical satellite bill of
materials). The "value" is the launch energy already invested: a kilogram in LEO carries its
orbital energy, so reusing it in an orbital foundry avoids launching replacement material.

Outputs outputs/debris_resource.json, outputs/debris_resource_by_shell.csv
"""
import json

import numpy as np
import pandas as pd

from orbital import MU, OUT, RE, load

# assumed bill of materials for satellites and their fragments (mass shares)
MATERIALS = {
    "aluminium alloys": 0.40, "carbon-fibre composites": 0.15, "titanium": 0.05, "steel": 0.05,
    "copper (harness, motors)": 0.05, "solar cells (GaAs, germanium)": 0.05,
    "electronics (gold, silver, rare earths)": 0.10, "other (residual propellant, insulation)": 0.15,
}
MELT_MJ_PER_KG = 1.2          # heat + melt aluminium-class alloys; fusion-powered foundry


def orbital_energy_mj_per_kg(alt_km):
    """Energy to take 1 kg from Earth's surface (at rest) to a circular orbit: potential + kinetic."""
    r = RE + alt_km
    return MU / RE - MU / r + 0.5 * MU / r              # km^2/s^2 = MJ/kg


def main():
    df = load()
    der = df[df.status != "active"]
    top = pd.read_csv(OUT / "cleanup_targets.csv").head(1000)
    missions = pd.read_csv(OUT / "adr_missions.csv")

    e = orbital_energy_mj_per_kg(der.altitude_km.to_numpy())
    total_t = der.mass_kg.sum() / 1000
    top_t = top.mass_kg.sum() / 1000
    top_e = (orbital_energy_mj_per_kg(top.altitude_km.to_numpy()) * top.mass_kg).sum()
    shells = pd.cut(der.altitude_km, np.arange(150, 2051, 100))
    by_shell = der.groupby(shells, observed=True).agg(objects=("mass_kg", "size"), tonnes=("mass_kg", lambda m: m.sum() / 1000))
    by_shell.to_csv(OUT / "debris_resource_by_shell.csv")

    out = {
        "derelict_objects_leo": int(len(der)),
        "derelict_mass_leo_t": float(total_t),
        "dead_satellite_share_of_mass": float(der[der.status == "dead"].mass_kg.sum() / der.mass_kg.sum()),
        "top1000_targets_mass_t": float(top_t),
        "per_mission_mass_t_mean": float(missions.groupby("mission").mass_kg.sum().mean() / 1000),
        "materials_top1000_t": {k: round(v * top_t, 1) for k, v in MATERIALS.items()},
        "materials_all_derelicts_t": {k: round(v * total_t, 1) for k, v in MATERIALS.items()},
        "launch_energy_already_in_orbit_top1000_GWh": float(top_e * 1e6 / 3.6e12),   # MJ -> J, J -> GWh
        "launch_energy_already_in_orbit_all_GWh": float((e * der.mass_kg.to_numpy()).sum() * 1e6 / 3.6e12),
        "foundry_melt_energy_top1000_GWh": float(top_t * 1000 * MELT_MJ_PER_KG * 1e6 / 3.6e12),
        "note": "Material split is an assumed typical satellite bill of materials; masses are from the data.",
    }
    out["energy_ratio_launch_vs_melt"] = out["launch_energy_already_in_orbit_top1000_GWh"] / out["foundry_melt_energy_top1000_GWh"]
    (OUT / "debris_resource.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(by_shell)


if __name__ == "__main__":
    main()
