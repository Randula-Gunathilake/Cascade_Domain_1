"""Model 1: when will an active LEO satellite stop working (and become a derelict)?

The data are "current status" observations: for each satellite we know its age and
whether it is alive now. P(dead | age, features) is therefore the cumulative failure
distribution F(age). Past the design lifespan every satellite in the data is dead,
so end-of-life is applied as a rule and the model learns *early* failure only.

Outputs
  models/failure_model.txt / .onnx    LightGBM weights (native + portable)
  models/failure_features.json        feature order and encodings for inference
  outputs/active_risk.csv             per active satellite failure + collision risk
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from orbital import (ALT_EDGES, CURRENT_YEAR, MODELS, OUT, density_at, elements, hard_body_radius_m,
                     load, mean_motion, orbital_lifetime_yr, shell_density)

PURPOSES = ["communications", "observation", "intel", "navigation", "scientific", "weather"]
SIZES = ["small", "medium", "large"]
FEATURES = ["age_yr", "age_frac", "lifespan_years", "altitude_km", "inclination_deg", "log_mass",
            "debris_density", "intact_density", "origin_fail_rate", "orbit_life_log10"] + \
           [f"purpose_{p}" for p in PURPOSES] + [f"size_{s}" for s in SIZES]
MONOTONE = [1, 1] + [0] * (len(FEATURES) - 2)          # failure can only grow with age
PMD_RATE = 0.5      # assumed share of failed/retired satellites successfully deorbited today


def build_features(df, dens_debris, dens_intact, origin_rate, prior, years_ahead=0.0):
    age = CURRENT_YEAR - df.launch_year.to_numpy(float) + years_ahead
    X = pd.DataFrame({
        "age_yr": age,
        "age_frac": age / df.lifespan_years.to_numpy(float),
        "lifespan_years": df.lifespan_years.to_numpy(float),
        "altitude_km": df.altitude_km.to_numpy(float),
        "inclination_deg": df.inclination_deg.to_numpy(float),
        "log_mass": np.log10(df.mass_kg.to_numpy(float)),
        "debris_density": density_at(df.altitude_km.to_numpy(), dens_debris) * 1e9,
        "intact_density": density_at(df.altitude_km.to_numpy(), dens_intact) * 1e9,
        "origin_fail_rate": df.origin.map(origin_rate).fillna(prior).to_numpy(float),
        "orbit_life_log10": np.log10(orbital_lifetime_yr(df.altitude_km.to_numpy())),
    })
    for p in PURPOSES:
        X[f"purpose_{p}"] = (df.purpose.to_numpy() == p).astype(float)
    for s in SIZES:
        X[f"size_{s}"] = (df.size_class.to_numpy() == s).astype(float)
    return X[FEATURES].astype(np.float32)


def origin_encoding(origin, y, k=50):
    """Smoothed operator failure rate (empirical-Bayes shrinkage toward the prior)."""
    prior = y.mean()
    g = pd.DataFrame({"o": origin, "y": y}).groupby("o").y.agg(["sum", "count"])
    return ((g["sum"] + k * prior) / (g["count"] + k)).to_dict(), float(prior)


def main():
    df = load()
    el = elements(df)
    dens_debris = shell_density(df, el, mask=df.status == "debris")
    dens_intact = shell_density(df, el, mask=df.status != "debris")

    sats = df[df.status != "debris"].copy()
    sats["age_frac"] = (CURRENT_YEAR - sats.launch_year) / sats.lifespan_years
    train = sats[sats.age_frac <= 1.0].reset_index(drop=True)      # early-failure regime
    y = (train.status == "dead").to_numpy(int)
    print(f"training rows {len(train)}, early-failure rate {y.mean():.3%}")

    params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  monotone_constraints=MONOTONE, monotone_constraints_method="advanced", verbose=-1)

    # out-of-fold evaluation; origin encoding is fitted inside each fold to avoid leakage
    oof = np.zeros(len(train))
    iters = []
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(train, y):
        enc, prior = origin_encoding(train.origin.iloc[tr], y[tr])
        Xtr = build_features(train.iloc[tr], dens_debris, dens_intact, enc, prior)
        Xva = build_features(train.iloc[va], dens_debris, dens_intact, enc, prior)
        m = lgb.train(params, lgb.Dataset(Xtr, y[tr]), 2000, valid_sets=[lgb.Dataset(Xva, y[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(Xva, num_iteration=m.best_iteration)
        iters.append(m.best_iteration)

    base_auc = roc_auc_score(y, train.age_frac)
    metrics = {
        "auc": roc_auc_score(y, oof), "auc_age_only_baseline": base_auc,
        "brier": brier_score_loss(y, oof), "brier_climatology": brier_score_loss(y, np.full_like(oof, y.mean())),
        "n_train": int(len(train)), "early_failure_rate": float(y.mean()),
    }
    dec = pd.qcut(oof, 10, labels=False, duplicates="drop")
    metrics["calibration_deciles"] = [
        {"pred": float(oof[dec == d].mean()), "obs": float(y[dec == d].mean())} for d in np.unique(dec)]
    print(json.dumps({k: v for k, v in metrics.items() if k != "calibration_deciles"}, indent=1))

    # final model on all rows
    enc, prior = origin_encoding(train.origin, y)
    X = build_features(train, dens_debris, dens_intact, enc, prior)
    model = lgb.train(params, lgb.Dataset(X, y), int(np.mean(iters)))
    model.save_model(str(MODELS / "failure_model.txt"))
    imp = pd.Series(model.feature_importance("gain"), FEATURES).sort_values(ascending=False)
    metrics["feature_importance_gain"] = (imp / imp.sum()).round(4).to_dict()
    print(imp.head(8))

    export_onnx(model, len(FEATURES))
    (MODELS / "failure_features.json").write_text(json.dumps({
        "features": FEATURES, "origin_fail_rate": enc, "origin_prior": prior,
        "purposes": PURPOSES, "sizes": SIZES, "current_year": CURRENT_YEAR,
        "alt_edges_km": ALT_EDGES.tolist(),
        "debris_density_per_1e9km3": (dens_debris * 1e9).round(6).tolist(),
        "intact_density_per_1e9km3": (dens_intact * 1e9).round(6).tolist(),
        "note": "P(dead by age) for age <= lifespan; at end of life the satellite retires (P=1).",
    }, indent=1))
    (OUT / "failure_metrics.json").write_text(json.dumps(metrics, indent=1))

    score_active(df, el, model, dens_debris, dens_intact, enc, prior)


def export_onnx(model, n):
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType
    onx = convert_lightgbm(model, initial_types=[("input", FloatTensorType([None, n]))],
                           zipmap=False, target_opset=15)
    (MODELS / "failure_model.onnx").write_bytes(onx.SerializeToString())


def collision_rate_per_yr(df, el, dens_all):
    """Kinetic-gas flux: lambda = n * sigma * v_rel for each object against the whole field.

    v_rel uses the mean crossing speed of 10 km/s typical of LEO; the conjunction screen
    (02) gives encounter-by-encounter values for the near term.
    """
    hbr_self = hard_body_radius_m(df.mass_kg, df.status) / 1000
    hbr_mean = 0.0004                                   # mean field hard-body radius, km (debris dominated)
    sigma = np.pi * (hbr_self + hbr_mean) ** 2           # km^2
    n = density_at(df.altitude_km.to_numpy(), dens_all)
    return n * sigma * 10.0 * 3.156e7


def score_active(df, el, model, dens_debris, dens_intact, enc, prior):
    act = df[df.status == "active"].reset_index(drop=True)
    dens_all = dens_debris + dens_intact
    lam = collision_rate_per_yr(act, el, dens_all)
    L = act.lifespan_years.to_numpy(float)
    age = CURRENT_YEAR - act.launch_year.to_numpy(float)

    def F(years):
        p = model.predict(build_features(act, dens_debris, dens_intact, enc, prior, years))
        return np.where(age + years > L, 1.0, p)        # planned retirement at end of life

    F0 = np.where(age > L, 1.0, F(0))
    out = act[["satellite_id", "origin", "purpose", "size_class", "mass_kg", "altitude_km",
               "inclination_deg", "raan_deg", "launch_year", "lifespan_years"]].copy()
    out["years_to_eol"] = np.maximum(L - age, 0)
    for h in (1, 5, 10):
        surv = (1 - F(h)) / np.maximum(1 - F0, 1e-9)
        out[f"p_fail_{h}y"] = np.clip(1 - surv, 0, 1)
        out[f"p_collision_{h}y"] = 1 - np.exp(-lam * h)
        # becomes debris: fragmented by a collision, or failed / retired and NOT deorbited
        out[f"p_debris_{h}y"] = 1 - (1 - out[f"p_collision_{h}y"]) * (1 - out[f"p_fail_{h}y"] * (1 - PMD_RATE))
    out["natural_decay_yr"] = orbital_lifetime_yr(act.altitude_km.to_numpy())
    out["power_source"] = np.where(act.size_class == "large", "fusion", "solar")
    out.sort_values("p_debris_5y", ascending=False).to_csv(OUT / "active_risk.csv", index=False)
    print(out[[c for c in out if c.startswith("p_")]].describe().T[["mean", "50%", "max"]])


if __name__ == "__main__":
    main()
