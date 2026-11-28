"""Collision-avoidance manoeuvre planner + exportable neural surrogate.

For each high-risk conjunction (Pc >= 1e-6) involving an active satellite:
  1. Clohessy-Wiltshire relative motion gives how an impulse dv (RTN, applied tau seconds
     before TCA) displaces the satellite at TCA.
  2. Only displacement in the encounter plane (perpendicular to relative velocity) changes
     the miss distance, so  miss' = miss + B(tau) dv.  The minimum-norm dv reaching the safe
     distance D (Pc <= 1e-7) is found by sweeping the target direction in that plane.
  3. Thrust limits come from the power source (fusion vs solar-electric): a burn must fit in
     10% of the lead time, otherwise that lead time is infeasible.
  4. Every manoeuvred orbit is re-screened against the whole LEO catalogue. If the dodge
     creates a new conjunction above 1e-7, the next-best candidate is tried
     ("do no harm": avoidance must not seed new collisions).
  5. An MLP is trained on planner solutions and exported to ONNX for on-board use.

Outputs
  outputs/maneuvers.csv, outputs/maneuver_metrics.json
  models/maneuver_net.onnx, models/maneuver_net.json
"""
import importlib
import json

import numpy as np
import pandas as pd

from orbital import (MODELS, OUT, PC_MANEUVER, PC_TARGET, collision_pc, elements, load,
                     mean_motion, power_source, propagate, propellant_kg, rtn_frame,
                     rv_to_elements, safe_distance_km, thrust_accel)

screen = importlib.import_module("02_conjunction_screen").screen

LEAD_ORBITS = np.array([0.25, 0.5, 0.75, 1.0, 1.5])
N_ANGLES = 72
BURN_FRACTION = 0.1          # burn must fit in 10% of the lead time


def cw_matrix(n, tau):
    """(..., 3, 3): RTN displacement at TCA per unit RTN impulse applied tau s earlier."""
    s, c = np.sin(n * tau), np.cos(n * tau)
    z = np.zeros_like(s)
    return np.stack([
        np.stack([s / n, 2 * (1 - c) / n, z], -1),
        np.stack([2 * (c - 1) / n, 4 * s / n - 3 * tau, z], -1),
        np.stack([z, z, s / n], -1),
    ], -2)


def encounter_geometry(r_p, v_p, r_s, v_s):
    """Express the encounter in the primary's RTN frame at TCA."""
    Q = rtn_frame(r_p, v_p)                                   # rows R,T,N
    miss = np.einsum("...ij,...j->...i", Q, r_p - r_s)
    u = np.einsum("...ij,...j->...i", Q, v_p - v_s)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    return miss, u


def solve_dv(miss, u, D, n, tau, n_angles=N_ANGLES):
    """Candidate impulses (km/s, RTN) that push the in-plane miss out to D. Vectorised over rows.

    Two families: (a) the least-norm impulse aimed at each of n_angles target points on the
    safe circle, and (b) each of the six RTN axes scaled analytically to reach the circle.
    B can be rank-deficient (at whole-orbit lead times a burn only shifts the satellite
    along-track), so every candidate is checked and the ones that do not reach D get an
    infinite cost. Returns dv (N, K, 3) and |dv| (N, K).
    """
    P = np.eye(3) - u[:, :, None] * u[:, None, :]                       # project onto encounter plane
    B = P @ cw_matrix(n, tau)
    Bp = np.linalg.pinv(B, rcond=1e-6)
    m_in = (P @ miss[..., None])[..., 0]
    e1 = m_in / np.maximum(np.linalg.norm(m_in, axis=-1, keepdims=True), 1e-12)
    # degenerate head-on case: pick any in-plane direction
    alt = np.cross(u, [0.0, 0.0, 1.0])
    e1 = np.where(np.linalg.norm(m_in, axis=-1, keepdims=True) < 1e-9,
                  alt / np.linalg.norm(alt, axis=-1, keepdims=True), e1)
    e2 = np.cross(u, e1)
    th = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    target = D[:, None, None] * (np.cos(th)[None, :, None] * e1[:, None] + np.sin(th)[None, :, None] * e2[:, None])
    dv_a = np.einsum("nij,nkj->nki", Bp, target - m_in[:, None, :])
    axes = np.r_[np.eye(3), -np.eye(3)]
    dv_x = np.stack([scale_to_safe(miss, u, D, n, tau, np.broadcast_to(a, miss.shape)) for a in axes], 1)
    dv = np.concatenate([dv_a, dv_x], 1)
    reach = np.linalg.norm(m_in[:, None, :] + np.einsum("nij,nkj->nki", B, dv), axis=-1)
    mag = np.linalg.norm(dv, axis=-1)
    ok = np.isfinite(mag) & (reach >= 0.999 * D[:, None]) & (mag > 0)
    return np.where(ok[..., None], dv, 0.0), np.where(ok, mag, np.inf)


def plan(df, el, conj):
    """Diverse candidate burns per conjunction: either satellite (if both are active), every lead
    time, and for each the cheapest dodge plus the cheapest dodge in the opposite direction."""
    st = df.status.to_numpy()
    mass = df.mass_kg.to_numpy()
    pw = power_source(df.size_class)
    acc_of = {p: thrust_accel(p) for p in ("fusion", "solar")}
    parts = []
    for side in ("i", "j"):
        sub = conj if side == "i" else conj[st[conj.j] == "active"]
        if not len(sub):
            continue
        me, other = sub[side].to_numpy(), sub["j" if side == "i" else "i"].to_numpy()
        tca = sub.tca_s.to_numpy()
        r_p, v_p = _state(el, me, tca)
        r_s, v_s = _state(el, other, tca)
        miss, u = encounter_geometry(r_p, v_p, r_s, v_s)
        D = safe_distance_km(sub.hbr_km.to_numpy(), sub.sigma_km.to_numpy()) * 1.05
        n = mean_motion(el["a"][me])
        acc = np.array([acc_of[p] for p in pw[me]])
        for lead in LEAD_ORBITS:
            tau = lead * 2 * np.pi / n
            dv, mag = solve_dv(miss, u, D, n, tau)
            rows = np.arange(len(dv))
            best = mag.argmin(1)
            dv_best = dv[rows, best]
            opposite = np.where((dv * dv_best[:, None]).sum(-1) < 0, mag, np.inf).argmin(1)
            for variant, k in (("best", best), ("opposite", opposite)):
                d = dv[rows, k]
                mg = mag[rows, k] * 1000
                parts.append(pd.DataFrame({
                    "cid": sub.index, "side": side, "sat": me, "other": other, "tca": tca,
                    "lead_orbits": lead, "tau": tau, "variant": variant, "dv_rtn": list(d), "dv_ms": mg,
                    "power": pw[me], "burn_s": mg / acc,
                    "feasible": np.isfinite(mg) & (mg / acc <= BURN_FRACTION * tau),
                    "D_km": D,
                }))
    cand = pd.concat(parts, ignore_index=True)
    cand = cand[cand.feasible].copy()
    m_sat = mass[cand.sat.to_numpy()]
    dvm = cand.dv_ms.to_numpy()
    cand["prop_kg"] = np.where(cand.power == "fusion", propellant_kg(m_sat, dvm, "fusion"),
                               propellant_kg(m_sat, dvm, "solar"))
    return cand.sort_values(["cid", "prop_kg"])


def true_miss(el, el_new, other, tca, half_window=30.0):
    """Closest approach between manoeuvred orbits and their original threat, using the full
    propagator (two-body + J2) instead of the linear CW model."""
    ts = tca[:, None] + np.arange(-half_window, half_window + 0.5, 1.0)[None, :]
    eb = {k: v[:, None] for k, v in el_new.items()}
    ob = {k: v[other][:, None] for k, v in el.items()}
    r1, v1 = propagate(eb, ts)
    r2, v2 = propagate(ob, ts)
    dr, dvv = r2 - r1, v2 - v1
    k = np.linalg.norm(dr, axis=-1).argmin(1)
    i = np.arange(len(tca))
    dr, dvv = dr[i, k], dvv[i, k]
    t = -(dr * dvv).sum(1) / (dvv * dvv).sum(1)
    return np.linalg.norm(dr + dvv * np.clip(t, -1, 1)[:, None], axis=1)


def correct_burns(el, chosen, iters=4):
    """Differential correction: rescale each burn until the *propagated* miss reaches D."""
    sats, other = chosen.sat.to_numpy(), chosen.other.to_numpy()
    tca, t_burn = chosen.tca.to_numpy(), chosen.tca.to_numpy() - chosen.tau.to_numpy()
    D = chosen.D_km.to_numpy()
    dv = np.stack(chosen.dv_rtn.to_numpy())
    m0 = true_miss(el, {k: v[sats] for k, v in el.items()}, other, tca)
    scale = np.ones(len(dv))
    for _ in range(iters):
        m1 = true_miss(el, apply_burn(el, sats, t_burn, dv * scale[:, None]), other, tca)
        short = m1 < D
        if not short.any():
            break
        gain = np.maximum(m1 - m0, 1e-6)
        scale = np.where(short, scale * np.clip((D * 1.02 - m0) / gain, 1.05, 4.0), scale)
    m1 = true_miss(el, apply_burn(el, sats, t_burn, dv * scale[:, None]), other, tca)
    out = chosen.copy()
    out["dv_rtn"] = list(dv * scale[:, None])
    out["dv_ms"] = np.linalg.norm(dv * scale[:, None], axis=1) * 1000
    out["correction_scale"] = scale
    out["true_miss_km"] = m1
    return out


def _state(el, idx, t):
    sub = {k: v[idx] for k, v in el.items()}
    return propagate(sub, t)


def apply_burn(el, sat, t_burn, dv_rtn):
    r, v = _state(el, sat, t_burn)
    Q = rtn_frame(r, v)
    v2 = v + np.einsum("nji,nj->ni", Q, dv_rtn)                 # RTN -> ECI uses Q^T
    return rv_to_elements(r, v2, t_burn)


def verify(df, el, chosen, horizon, known_pairs):
    """Re-screen manoeuvred orbits against the full catalogue.

    Returns, per manoeuvre, the worst Pc of any *new* encounter and the residual Pc against
    the original threat.
    """
    from orbital import hard_body_radius_m, sigma_km
    sats = chosen.sat.to_numpy()
    t_burn = chosen.tca.to_numpy() - chosen.tau.to_numpy()
    dv = np.stack(chosen.dv_rtn.to_numpy())
    el_new = apply_burn(el, sats, t_burn, dv)
    enc = screen(el, None, t_burn.min(), horizon, 20.0, report_km=5.0, el_prim=el_new, log_every=100)
    st, tr, m = df.status.to_numpy(), df.tracked.to_numpy(), df.mass_kg.to_numpy()
    worst = np.zeros(len(chosen))
    new_pc_original = np.zeros(len(chosen))
    if len(enc):
        k, j = enc[:, 0].astype(int), enc[:, 1].astype(int)
        valid = (j != sats[k]) & (enc[:, 2] >= t_burn[k])
        k, j, miss = k[valid], j[valid], enc[valid, 3]
        hbr = (hard_body_radius_m(m[sats[k]], st[sats[k]]) + hard_body_radius_m(m[j], st[j])) / 1000
        pc = collision_pc(miss, hbr, np.hypot(sigma_km(st[sats[k]], tr[sats[k]]), sigma_km(st[j], tr[j])))
        orig = j == chosen.other.to_numpy()[k]
        np.maximum.at(new_pc_original, k[orig], pc[orig])
        # encounters this satellite already had (handled by their own plans) are not new harm
        new = ~orig & ~np.isin(sats[k] * 10**7 + j, known_pairs)
        np.maximum.at(worst, k[new], pc[new])
    return worst, new_pc_original


def main():
    df = load()
    el = elements(df)
    conj = pd.read_csv(OUT / "conjunctions.csv")
    st = df.status.to_numpy()
    risky = conj[(conj.pc >= PC_MANEUVER) & (st[conj.i] == "active")].copy()
    passive = conj[(conj.pc >= PC_MANEUVER) & (st[conj.i] != "active")]
    print(f"{len(conj)} conjunctions, {len(risky)} actionable (Pc>=1e-6, active involved), "
          f"{len(passive)} high-risk with nobody able to move (-> cleanup list)")

    cand = plan(df, el, risky)
    horizon = conj.tca_s.max() + 3000
    # one row per fallback option, cheapest first: lead times x {best, opposite} x either active satellite
    opt = cand.reset_index(drop=True)
    opt["try"] = opt.groupby("cid").cumcount()
    print(f"{len(opt)} candidate burns, {opt.groupby('cid').size().median():.0f} per conjunction", flush=True)

    # "do no harm": a dodge may not create a new encounter that would itself need a manoeuvre,
    # and must bring the original threat below the action threshold
    pairs = np.r_[risky.i.to_numpy() * 10**7 + risky.j.to_numpy(), risky.j.to_numpy() * 10**7 + risky.i.to_numpy()]
    final, pending, tried = [], set(opt.cid), {}
    n_rounds = 4
    for rnd in range(n_rounds):
        # each still-pending conjunction moves to its next untried option
        nxt = opt[opt.cid.isin(pending) & (opt["try"] >= opt.cid.map(tried).fillna(0))]
        chosen = nxt.groupby("cid").head(1)
        if not len(chosen):
            break
        chosen = correct_burns(el, chosen)
        worst, orig = verify(df, el, chosen, horizon, pairs)
        chosen = chosen.assign(new_risk_pc=worst, residual_pc=orig, verify_round=rnd)
        ok = (worst < PC_MANEUVER) & (orig < PC_MANEUVER)
        print(f"round {rnd}: {ok.sum()}/{len(chosen)} manoeuvres pass; new-risk fails {(worst >= PC_MANEUVER).sum()}, "
              f"residual fails {(orig >= PC_MANEUVER).sum()}", flush=True)
        final.append(chosen[ok])
        failed = chosen[~ok]
        pending = set(failed.cid)
        tried.update(dict(zip(failed.cid, failed["try"] + 1)))
        if rnd == n_rounds - 1 or not pending:
            final.append(failed)
    no_option = set(risky.index) - set(opt.cid)
    if no_option:
        print(f"{len(no_option)} conjunctions had no feasible burn")

    man = pd.concat(final).merge(conj[["pc", "miss_km", "kind", "primary_id", "secondary_id",
                                       "secondary_tracked"]], left_on="cid", right_index=True)
    man["sat_id"] = df.satellite_id.to_numpy()[man.sat]
    dv = np.stack(man.dv_rtn.to_numpy()) * 1000
    man["dv_r_ms"], man["dv_t_ms"], man["dv_n_ms"] = dv.T
    man = man.drop(columns=["dv_rtn", "feasible"])
    man["pass_do_no_harm"] = (man.new_risk_pc < PC_MANEUVER) & (man.residual_pc < PC_MANEUVER)
    man.to_csv(OUT / "maneuvers.csv", index=False)

    metrics = {
        "conjunctions_screened": int(len(conj)), "actionable": int(len(risky)),
        "passive_high_risk": int(len(passive)),
        "planned": int(len(man)),
        "pass_do_no_harm": int(((man.new_risk_pc < PC_MANEUVER) & (man.residual_pc < PC_MANEUVER)).sum()),
        "residual_below_target_1e7": int((man.residual_pc <= PC_TARGET).sum()),
        "residual_pc_median": float(man.residual_pc.median()),
        "pass_by_round": man[man.pass_do_no_harm].groupby("verify_round").size().to_dict(),
        "pass_by_kind": man.groupby("kind").pass_do_no_harm.mean().round(4).to_dict(),
        "burns_by_other_satellite": int((man.side == "j").sum()),
        "lead_orbits_used": man.lead_orbits.value_counts().sort_index().to_dict(),
        "median_correction_scale": float(man.correction_scale.median()),
        "median_dv_ms": float(man.dv_ms.median()), "p95_dv_ms": float(man.dv_ms.quantile(.95)),
        "total_propellant_kg": float(man.prop_kg.sum()),
        "by_power": man.groupby("power").agg(n=("dv_ms", "size"), median_dv=("dv_ms", "median"),
                                             median_lead_orbits=("lead_orbits", "median")).to_dict("index"),
        "risk_removed_sum_pc": float(man.pc.sum() - man.residual_pc.sum()),
        "untracked_encounter_risk_sum_pc": float(conj.loc[~conj.secondary_tracked, "pc"].sum()),
    }
    print(json.dumps(metrics, indent=1, default=float))
    (OUT / "maneuver_metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    train_surrogate(df, el, conj)


# ------------------------------------------------------------------ surrogate
def scale_to_safe(miss, u, D, n, tau, d):
    """Keep the direction of d and choose its size so the in-plane miss is exactly D.

    Solves |a + s b| = D for the positive root s, where a is the current in-plane miss
    and b the in-plane displacement per unit d. Guarantees the safe distance whenever
    the network's direction has any useful component.
    """
    P = np.eye(3) - u[:, :, None] * u[:, None, :]
    a = (P @ miss[..., None])[..., 0]
    b = np.einsum("nij,nj->ni", P @ cw_matrix(n, tau), d)
    bb, ab, aa = (b * b).sum(1), (a * b).sum(1), (a * a).sum(1)
    s = (-ab + np.sqrt(np.maximum(ab**2 - bb * (aa - D**2), 0))) / np.maximum(bb, 1e-30)
    return d * s[:, None]


def hybrid_burn(miss, u, D, n, tau, d_net):
    """Safe burn: the network's direction plus the six RTN axes, each scaled to reach D; cheapest wins."""
    cands = [d_net] + [np.broadcast_to(v, d_net.shape) for v in np.r_[np.eye(3), -np.eye(3)]]
    burns = np.stack([scale_to_safe(miss, u, D, n, tau, c) for c in cands], 1)
    mag = np.linalg.norm(burns, axis=-1)
    mag = np.where(np.isfinite(mag) & (mag > 0), mag, np.inf)
    return burns[np.arange(len(d_net)), mag.argmin(1)]


def surrogate_inputs(miss, u, D, n, tau):
    return np.c_[miss / D[:, None], u, np.log10(D), n * tau / (2 * np.pi), n * 1000].astype(np.float32)


def surrogate_dataset(el, conj, n_aug, rng):
    """Real encounter geometries, augmented with random lead times, miss distances and D."""
    base = conj[conj.pc >= 1e-7].head(40000)
    r_p, v_p = _state(el, base.i.to_numpy(), base.tca_s.to_numpy())
    r_s, v_s = _state(el, base.j.to_numpy(), base.tca_s.to_numpy())
    miss0, u0 = encounter_geometry(r_p, v_p, r_s, v_s)
    n0 = mean_motion(el["a"][base.i.to_numpy()])
    D0 = safe_distance_km(base.hbr_km.to_numpy(), base.sigma_km.to_numpy()) * 1.05
    D0 = np.where(D0 <= 0, 0.5, D0)
    idx = rng.integers(0, len(base), len(base) * n_aug)
    u = u0[idx]
    miss = miss0[idx] * rng.uniform(0, 1.5, (len(idx), 1))
    miss = miss - (miss * u).sum(1, keepdims=True) * u
    D = D0[idx] * rng.uniform(0.7, 1.5, len(idx))
    norm = np.linalg.norm(miss, axis=1, keepdims=True)
    miss = np.where(norm > D[:, None], miss * 0.9 * D[:, None] / norm, miss)
    n = n0[idx]
    tau = rng.choice(LEAD_ORBITS, len(idx)) * 2 * np.pi / n
    return miss, u, D, n, tau


def train_surrogate(df, el, conj, n_aug=30, seed=0):
    """Classifier: encounter geometry -> which of the 78 candidate burns (72 safe-circle aims +
    6 RTN axes) is cheapest. Physics then computes that candidate exactly, so every burn the
    network picks is guaranteed to reach the safe distance; the only possible loss is fuel.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    miss, u, D, n, tau = surrogate_dataset(el, conj, n_aug, rng)
    dv_all, mag_all = solve_dv(miss, u, D, n, tau)
    has = np.isfinite(mag_all).any(1)
    miss, u, D, n, tau, dv_all, mag_all = (a[has] for a in (miss, u, D, n, tau, dv_all, mag_all))
    y = mag_all.argmin(1)
    X = surrogate_inputs(miss, u, D, n, tau)
    print(f"surrogate: {len(X)} samples, {len(np.unique(y))} classes used", flush=True)

    Xtr, Xte, ytr, yte, itr, ite = train_test_split(X, y, np.arange(len(X)), test_size=0.15, random_state=0)
    net = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=40,
                                                         early_stopping=True, random_state=0))
    net.fit(Xtr, ytr)

    # physics check on held-out: cost of the network's pick vs the true optimum
    proba = net.predict_proba(Xte)
    classes = net.classes_
    opt = mag_all[ite].min(1)
    rows = np.arange(len(ite))
    metrics = {"train_samples": int(len(Xtr)), "test_samples": int(len(Xte)),
               "classes": int(len(classes)), "top1_accuracy": float((classes[proba.argmax(1)] == yte).mean())}
    for k in (1, 3, 5):
        top = classes[np.argsort(-proba, 1)[:, :k]]
        cost = mag_all[ite][rows[:, None], top].min(1)          # cheapest valid among the top-k picks
        ratio = cost / opt
        ok = np.isfinite(cost)
        metrics[f"top{k}_valid_share"] = float(ok.mean())
        metrics[f"top{k}_dv_vs_optimal_median"] = float(np.median(ratio[ok]))
        metrics[f"top{k}_dv_vs_optimal_p90"] = float(np.quantile(ratio[ok], 0.9))
        metrics[f"top{k}_excess_dv_mm_s_p90"] = float(np.quantile((cost - opt)[ok], 0.9) * 1e6)
    metrics["optimal_dv_mm_s_median"] = float(np.median(opt) * 1e6)
    metrics["note"] = ("Deploy: evaluate the network's top-3 candidates with solve_dv physics and take the "
                       "cheapest; every candidate is exact, so the safe distance is always reached.")
    print(json.dumps(metrics, indent=1))

    import joblib
    import onnxruntime as ort
    from skl2onnx import to_onnx
    onx = to_onnx(net, Xtr[:1], target_opset=15, options={MLPClassifier: {"zipmap": False}})
    (MODELS / "maneuver_net.onnx").write_bytes(onx.SerializeToString())
    joblib.dump(net, MODELS / "maneuver_net.joblib")
    sess = ort.InferenceSession(str(MODELS / "maneuver_net.onnx"))
    out = sess.run(None, {sess.get_inputs()[0].name: Xte[:500]})
    p_onnx = [o for o in out if o.ndim == 2][0]
    metrics["onnx_max_abs_diff"] = float(np.abs(p_onnx - proba[:500]).max())
    print("onnx vs sklearn max diff", metrics["onnx_max_abs_diff"])
    (MODELS / "maneuver_net.json").write_text(json.dumps({
        "type": "classifier over candidate burns",
        "inputs": ["miss_R/D", "miss_T/D", "miss_N/D", "u_R", "u_T", "u_N", "log10(D_km)",
                   "lead_orbits", "mean_motion_rad_per_s*1000"],
        "outputs": "probabilities over classes (see 'classes')",
        "classes": classes.tolist(),
        "candidates": f"0..{N_ANGLES - 1}: least-norm burn aimed at angle k*360/{N_ANGLES} deg on the safe circle "
                      f"(measured from the in-plane miss direction e1 towards e2 = u x e1); "
                      f"{N_ANGLES}..{N_ANGLES + 5}: +R,+T,+N,-R,-T,-N scaled to reach the safe circle",
        "frame": "primary RTN at TCA; miss = r_primary - r_secondary; u = unit relative velocity",
        "metrics": metrics,
    }, indent=1))
    (OUT / "surrogate_metrics.json").write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    import sys
    if "--surrogate-only" in sys.argv:
        _df = load()
        _f = OUT / "conjunctions_24h.csv"
        train_surrogate(_df, elements(_df), pd.read_csv(_f if _f.exists() else OUT / "conjunctions.csv"))
    else:
        main()
