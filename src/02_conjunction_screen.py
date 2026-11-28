"""All-vs-all conjunction screening for LEO.

Primaries are every intact object (active + dead satellites); secondaries are every
catalogued LEO object. At each time step a KD-tree finds pairs inside a search sphere
sized so no encounter can slip between steps; each candidate is then refined to its
time of closest approach (TCA) with linear relative motion, which is exact to metres
over a few seconds.

Outputs outputs/conjunctions.csv
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from orbital import (OUT, collision_pc, elements, hard_body_radius_m, load, propagate, sigma_km)

V_REL_MAX = 15.6        # km/s, head-on in LEO


def screen(el_all, prim_idx, t0, t1, dt=10.0, report_km=5.0, el_prim=None, log_every=60):
    """Return (i_prim, j_all, tca, miss_km, vrel) for every encounter closer than report_km.

    el_prim lets callers screen modified (manoeuvred) primaries against the unchanged field;
    i_prim then indexes into el_prim, otherwise into the global array.
    """
    search = V_REL_MAX * dt / 2 + report_km
    out = []
    steps = np.arange(t0, t1 + dt / 2, dt)
    tic = time.time()
    for k, t in enumerate(steps):
        r, v = propagate(el_all, t)
        if el_prim is None:
            rp, vp = r[prim_idx], v[prim_idx]
        else:
            rp, vp = propagate(el_prim, t)
        pairs = cKDTree(rp).sparse_distance_matrix(cKDTree(r), search, output_type="ndarray")
        if len(pairs):
            i, j = pairs["i"], pairs["j"]
            if el_prim is None:
                keep = prim_idx[i] != j
                i, j = i[keep], j[keep]
            dr, dv = r[j] - rp[i], v[j] - vp[i]
            vv = (dv * dv).sum(1)
            ts = -(dr * dv).sum(1) / vv
            inside = np.abs(ts) <= dt / 2
            miss = np.linalg.norm(dr + dv * ts[:, None], axis=1)
            hit = inside & (miss < report_km)
            out.append(np.c_[i[hit], j[hit], t + ts[hit], miss[hit], np.sqrt(vv[hit])])
        if log_every and k % log_every == 0:
            n = sum(len(o) for o in out)
            print(f"  t={t:7.0f}s  step {k}/{len(steps)}  encounters {n}  {time.time() - tic:.0f}s", flush=True)
    return np.concatenate(out) if out else np.zeros((0, 5))


def _chunk(args):
    """Worker: screen one time slice (each process loads the catalogue itself)."""
    t0, t1, dt = args
    df = load()
    prim = np.flatnonzero(df.status.to_numpy() != "debris")
    return screen(elements(df), prim, t0, t1, dt, log_every=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--dt", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=1, help="split the window across processes")
    ap.add_argument("--out", default="conjunctions.csv")
    args = ap.parse_args()

    df = load()
    el = elements(df)
    prim = np.flatnonzero(df.status.to_numpy() != "debris")
    print(f"{len(df)} LEO objects, {len(prim)} intact primaries, window {args.hours} h, {args.workers} workers")
    T = args.hours * 3600
    if args.workers > 1:
        from multiprocessing import Pool
        # slices share no time steps: each ends one step before the next starts
        n_steps = int(round(T / args.dt)) + 1
        bounds = np.linspace(0, n_steps, args.workers * 4 + 1).astype(int)
        jobs = [(b0 * args.dt, (b1 - 1) * args.dt, args.dt) for b0, b1 in zip(bounds[:-1], bounds[1:]) if b1 > b0]
        with Pool(args.workers) as pool:
            parts = []
            for k, part in enumerate(pool.imap_unordered(_chunk, jobs)):
                parts.append(part)
                print(f"  slice {k + 1}/{len(jobs)} done, encounters so far {sum(len(x) for x in parts)}", flush=True)
        enc = np.concatenate(parts)
    else:
        enc = screen(el, prim, 0.0, T, args.dt)

    gi = prim[enc[:, 0].astype(int)]
    gj = enc[:, 1].astype(int)
    c = pd.DataFrame({"i": gi, "j": gj, "tca_s": enc[:, 2], "miss_km": enc[:, 3], "vrel_kms": enc[:, 4]})
    # intact-intact pairs are seen from both sides: keep one per pass (a pair can meet again later)
    c["a"], c["b"] = np.minimum(c.i, c.j), np.maximum(c.i, c.j)
    c["pass_id"] = np.round(c.tca_s / 60).astype(int)
    c = c.sort_values("miss_km").drop_duplicates(["a", "b", "pass_id"]).drop(columns=["a", "b", "pass_id"])

    st, tr, m = df.status.to_numpy(), df.tracked.to_numpy(), df.mass_kg.to_numpy()
    # the manoeuvrable (active) object is always the primary
    swap = (st[c.i] != "active") & (st[c.j] == "active")
    c.loc[swap, ["i", "j"]] = c.loc[swap, ["j", "i"]].to_numpy()
    hbr = (hard_body_radius_m(m[c.i], st[c.i]) + hard_body_radius_m(m[c.j], st[c.j])) / 1000
    sig = np.hypot(sigma_km(st[c.i], tr[c.i]), sigma_km(st[c.j], tr[c.j]))
    c["hbr_km"], c["sigma_km"] = hbr, sig
    c["pc"] = collision_pc(c.miss_km.to_numpy(), hbr, sig)
    c["primary_status"], c["secondary_status"] = st[c.i], st[c.j]
    c["secondary_tracked"] = tr[c.j]
    c["primary_id"], c["secondary_id"] = df.satellite_id.to_numpy()[c.i], df.satellite_id.to_numpy()[c.j]
    c["kind"] = c.primary_status + "-" + c.secondary_status
    c.sort_values("pc", ascending=False).to_csv(OUT / args.out, index=False)

    print(c.groupby("kind").agg(n=("pc", "size"), pc_gt_1e4=("pc", lambda p: (p > 1e-4).sum()),
                                min_miss_km=("miss_km", "min")))


if __name__ == "__main__":
    main()
