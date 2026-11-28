"""Export a compact data.json for the interactive mission-control page (web/).

Objects are a sample (the browser propagates them live); featured objects are always included:
satellites with planned dodges, the top cleanup targets and the breakup parent.
"""
import importlib
import json

import numpy as np
import pandas as pd

from orbital import OUT, ROOT, elements, load

WEB = ROOT / "web"
WEB.mkdir(exist_ok=True)
N_SAMPLE = {"active": 7000, "dead": 3000, "debris": 8000}


def rnd(x, d=3):
    return [round(float(v), d) for v in x]


def main(seed=3):
    rng = np.random.default_rng(seed)
    df = load()
    el = elements(df)
    man = pd.read_csv(OUT / "maneuvers.csv")
    risk = pd.read_csv(OUT / "active_risk.csv")
    clean = pd.read_csv(OUT / "cleanup_targets.csv")
    drill = json.loads((OUT / "breakup_drill.json").read_text())

    featured_man = man.sort_values("pc", ascending=False).head(400)
    feat_ids = set(featured_man.primary_id) | set(featured_man.secondary_id) | set(clean.satellite_id.head(60)) \
        | {drill["parent"]["id"]}
    idx = set(np.flatnonzero(df.satellite_id.isin(feat_ids).to_numpy()))
    for st, n in N_SAMPLE.items():
        pool = np.flatnonzero(df.status.to_numpy() == st)
        idx |= set(rng.choice(pool, min(n, len(pool)), replace=False))
    idx = np.array(sorted(idx))
    s = df.iloc[idx]
    code = s.status.map({"active": 0, "dead": 1, "debris": 2}).to_numpy()
    objects = {
        "id": s.satellite_id.tolist(), "s": code.tolist(),
        "a": rnd(el["a"][idx], 2), "e": rnd(el["e"][idx], 5),
        "i": rnd(np.degrees(el["i"][idx]), 3), "O": rnd(np.degrees(el["raan"][idx]), 3),
        "w": rnd(np.degrees(el["argp"][idx]), 3), "M": rnd(np.degrees(el["M0"][idx]) % 360, 3),
        "alt": rnd(s.altitude_km, 1), "mass": rnd(s.mass_kg, 1),
        "origin": s.origin.tolist(), "purpose": s.purpose.tolist(), "trk": s.tracked.astype(int).tolist(),
    }

    # per-satellite detail for featured actives
    r = risk.set_index("satellite_id")
    details = {}
    for _, m in featured_man.iterrows():
        sid = m.sat_id
        d = details.setdefault(sid, {"dodges": []})
        if sid in r.index:
            rr = r.loc[sid]
            d.update(p_fail=[round(float(rr[f"p_fail_{h}y"]), 4) for h in (1, 5, 10)],
                     p_coll=[round(float(rr[f"p_collision_{h}y"]), 5) for h in (1, 5, 10)],
                     eol=round(float(rr.years_to_eol), 1), power=rr.power_source)
        other = m.secondary_id if m.primary_id == sid else m.primary_id
        d["dodges"].append({
            "other": other, "kind": m.kind, "tca_min": round(float(m.tca) / 60, 1), "pc": float(f"{m.pc:.3g}"),
            "dv": rnd([m.dv_r_ms * 1000, m.dv_t_ms * 1000, m.dv_n_ms * 1000], 2), "dv_mm_s": round(float(m.dv_ms) * 1000, 2),
            "lead": float(m.lead_orbits), "ok": bool(m.pass_do_no_harm), "power": m.power,
            "new_risk": float(f"{m.new_risk_pc:.2g}"), "residual": float(f"{m.residual_pc:.2g}")})

    # breakup cloud sample, regenerated with the drill's own seed
    br = importlib.import_module("08_breakup_response")
    p_idx = int(np.flatnonzero(df.satellite_id.to_numpy() == drill["parent"]["id"])[0])
    el_f, *_ = br.make_cloud(df.iloc[p_idx], {k: v[[p_idx]] for k, v in el.items()}, np.random.default_rng(7))
    take = rng.choice(len(el_f["a"]), min(1500, len(el_f["a"])), replace=False)
    cloud = {"a": rnd(el_f["a"][take], 2), "e": rnd(el_f["e"][take], 5), "i": rnd(np.degrees(el_f["i"][take]), 3),
             "O": rnd(np.degrees(el_f["raan"][take]), 3), "w": rnd(np.degrees(el_f["argp"][take]), 3),
             "M": rnd(np.degrees(el_f["M0"][take]) % 360, 3)}

    proj = pd.read_csv(OUT / "projection.csv")
    projection = {}
    for name, g in proj.groupby("scenario", sort=False):
        if "n_seeds" in g:
            g = g[g.n_seeds >= g.n_seeds.max() / 2]
        projection[name] = {"year": g.year.astype(int).tolist(), "debris": rnd(g.debris, 0),
                            "lo": rnd(g.get("debris_p10", g.debris), 0), "hi": rnd(g.get("debris_p90", g.debris), 0),
                            "lost": rnd(g.active_destroyed, 1)}
    cap = pd.read_csv(OUT / "carrying_capacity.csv")
    capacity = [{"shell": row.shell_km, "active": int(row.active), "today": float(row.capacity_today),
                 "plan": float(row.capacity_plan), "price": round(float(row.licence_price_index), 3)}
                for row in cap.itertuples()]

    conj = pd.read_csv(OUT / "conjunctions.csv", usecols=["primary_status", "secondary_tracked", "pc"])
    a = conj[conj.primary_status == "active"]
    curve = []
    for t in np.logspace(-8, -3, 21):
        sel = a[a.pc >= t]
        curve.append({"t": float(t), "share": round(float(sel.pc.sum() / a.pc.sum()), 4), "per_day": int(len(sel) * 12)})

    data = {
        "objects": objects, "details": details, "cloud": cloud, "drill": drill,
        "projection": projection, "capacity": capacity, "threshold_curve": curve,
        "cleanup": clean.head(15)[["satellite_id", "status", "origin", "mass_kg", "altitude_km",
                                   "inclination_deg", "criticality"]].round(2).to_dict("records"),
        "summaries": {k: json.loads((OUT / f).read_text()) for k, f in [
            ("failure", "failure_metrics.json"), ("maneuver", "maneuver_metrics.json"),
            ("cleanup", "cleanup_summary.json"), ("projection", "projection_summary.json"),
            ("capacity", "carrying_capacity.json"), ("resource", "debris_resource.json"),
            ("attribution", "attribution_summary.json"), ("surrogate", "surrogate_metrics.json")]
            if (OUT / f).exists()},
        "counts": df.status.value_counts().to_dict(),
    }
    data["summaries"].get("failure", {}).pop("calibration_deciles", None)
    (WEB / "data.json").write_text(json.dumps(data, separators=(",", ":"), default=float))
    print("objects", len(idx), "featured sats", len(details), "size MB",
          round((WEB / "data.json").stat().st_size / 1e6, 2))


if __name__ == "__main__":
    main()
