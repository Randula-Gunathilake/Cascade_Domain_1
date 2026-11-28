"""30-year object-level Monte Carlo of the LEO environment under four strategies.

Each simulated year:
  * collision rate per object from the current shell density (kinetic flux)
  * collisions are sampled; active satellites dodge tracked partners with efficiency eps
  * colliding objects fragment (NASA breakup model); fragments land near the parent altitude
  * drag lowers every object along the altitude-lifetime curve; below 200 km it re-enters
  * active satellites fail early (hazard from the data) or retire at end of life;
    a share PMD is deorbited, the rest become derelicts; every lost satellite is replaced
  * ADR removes the K most critical derelicts per year

Outputs outputs/projection.csv, outputs/projection_summary.json
"""
import json

import numpy as np
import pandas as pd

from orbital import (CURRENT_YEAR, OUT, breakup_fragments, hard_body_radius_m, load,
                     orbital_lifetime_yr)

YEARS = 25
MAX_OBJECTS = 15_000_000
BIN = 25.0
V_REL = 10.0                    # km/s
TRACKED_FRAG = 0.88             # tracked share of new fragments (as in the catalogue)
SCENARIOS = {
    # eps = share of tracked-partner risk caught, measured on the 2 h conjunction screen (02):
    #   Pc>=1e-4 rule today 0.35 | Pc>=1e-6 coordinated 0.93 | Pc>=1e-6 with 100 m tracking 0.996
    "Business as usual":         dict(eps=0.35,  pmd=0.5,  adr=0,   track_upgrade=False),
    "AI collision avoidance":    dict(eps=0.93,  pmd=0.5,  adr=0,   track_upgrade=False),
    "+ end-of-life disposal":    dict(eps=0.93,  pmd=0.95, adr=0,   track_upgrade=False),
    "Full plan (+ADR, sensing)": dict(eps=0.996, pmd=0.95, adr=300, track_upgrade=True),
    # laser ablation nudges tracked fragments' perigee into the atmosphere (10 %/yr of them)
    "Full plan + laser sweeping": dict(eps=0.996, pmd=0.95, adr=300, track_upgrade=True, sweep=0.10),
    "Full plan + sweeping 25%/yr": dict(eps=0.996, pmd=0.95, adr=300, track_upgrade=True, sweep=0.25),
}

_ALT = np.linspace(150, 2100, 400)
_LIFE_INT = orbital_lifetime_yr(_ALT)


def decay(alt, is_debris, years=1.0):
    """Move along the lifetime curve: remaining life drops by `years` (x3 faster for debris)."""
    life = np.interp(alt, _ALT, _LIFE_INT)
    life = life - years * np.where(is_debris, 3.0, 1.0)
    return np.where(life <= _LIFE_INT[0], 0.0, np.interp(life, _LIFE_INT, _ALT))


def run(cfg, seed, df, early_hazard):
    rng = np.random.default_rng(seed)
    st = df.status.map({"active": 0, "dead": 1, "debris": 2}).to_numpy().astype(np.int8)
    alt = df.altitude_km.to_numpy(float).copy()
    mass = df.mass_kg.to_numpy(float).copy()
    tracked = df.tracked.to_numpy().copy()
    eol = (df.launch_year + df.lifespan_years).to_numpy(float)
    life_pool = df.lifespan_years.to_numpy()
    n_active0 = int((st == 0).sum())
    edges = np.arange(150, 2101, BIN)
    vol = 4 / 3 * np.pi * ((6378.137 + edges[1:]) ** 3 - (6378.137 + edges[:-1]) ** 3)

    rows = []
    for y in range(YEARS + 1):
        year = CURRENT_YEAR + y
        if y:
            # ---- collisions
            hbr = hard_body_radius_m(mass, np.where(st == 2, "debris", "sat")) / 1000
            b = np.clip(np.digitize(alt, edges) - 1, 0, len(vol) - 1)
            n_bin = np.bincount(b, minlength=len(vol)) / vol
            mean_r = np.bincount(b, hbr, minlength=len(vol)) / np.maximum(np.bincount(b, minlength=len(vol)), 1)
            lam = n_bin[b] * np.pi * (hbr + mean_r[b]) ** 2 * V_REL * 3.156e7
            n_events = rng.poisson(lam.sum() / 2)
            pick_i = rng.choice(len(alt), n_events, p=lam / lam.sum())
            # partner: random object in the same shell
            order = np.argsort(b, kind="stable")
            start = np.searchsorted(b[order], b[pick_i])
            cnt = np.bincount(b, minlength=len(vol))[b[pick_i]]
            pick_j = order[start + (rng.random(n_events) * cnt).astype(int)]
            ok = pick_i != pick_j
            pick_i, pick_j = pick_i[ok], pick_j[ok]
            # avoidance: an active party dodges a tracked partner with prob eps; active-active always coordinate
            act_i, act_j = st[pick_i] == 0, st[pick_j] == 0
            dodge_possible = (act_i & tracked[pick_j]) | (act_j & tracked[pick_i])
            dodged = dodge_possible & (rng.random(len(pick_i)) < cfg["eps"])
            dodged |= act_i & act_j & (rng.random(len(pick_i)) < cfg["eps"])
            hit_i, hit_j = pick_i[~dodged], pick_j[~dodged]
            # an object can only be destroyed once per year: drop events sharing an object
            ids, cnt_ids = np.unique(np.r_[hit_i, hit_j], return_counts=True)
            multi = ids[cnt_ids > 1]
            pair_ok = ~(np.isin(hit_i, multi) | np.isin(hit_j, multi))
            hit_i, hit_j = hit_i[pair_ok], hit_j[pair_ok]
            active_lost = int((st[hit_i] == 0).sum() + (st[hit_j] == 0).sum())
            m_big = np.maximum(mass[hit_i], mass[hit_j]); m_small = np.minimum(mass[hit_i], mass[hit_j])
            e_spec = 0.5 * m_small * (V_REL * 1e3) ** 2 / (m_big * 1e3)
            nfrag = np.where(e_spec > 40, breakup_fragments(m_big + m_small),
                             np.minimum(breakup_fragments(m_small * V_REL**2), breakup_fragments(m_big + m_small)))
            nfrag = rng.poisson(nfrag)
            parent_alt = np.repeat(alt[hit_i], nfrag)
            new_alt = np.clip(parent_alt + rng.normal(0, 60, len(parent_alt)), 150, 2100)
            new_mass = np.repeat((m_big + m_small) / np.maximum(nfrag, 1) * 0.5, nfrag)
            new_mass = new_mass * rng.lognormal(0, 1.0, len(new_mass))
            lethal = new_mass >= 0.005                    # below ~5 g a fragment is under the 10 cm class
            new_alt, new_mass = new_alt[lethal], new_mass[lethal]
            trk_share = 0.97 if cfg["track_upgrade"] else TRACKED_FRAG
            dead = np.zeros(len(alt), bool); dead[hit_i] = True; dead[hit_j] = True
            n_coll = len(hit_i)

            # ---- active satellite failures and retirement
            act = (st == 0) & ~dead
            fail = act & ((rng.random(len(alt)) < early_hazard) | (eol <= year))
            dispose = fail & (rng.random(len(alt)) < cfg["pmd"])
            st[fail & ~dispose] = 1
            gone = dead | dispose

            # ---- active debris removal of the most critical derelicts
            removed = 0
            if cfg["adr"]:
                cand = np.flatnonzero(((st == 1) | ((st == 2) & (mass > 50))) & ~gone)
                crit = lam[cand] * breakup_fragments(mass[cand]) * np.minimum(
                    np.interp(alt[cand], _ALT, _LIFE_INT), 50)
                kill = cand[np.argsort(-crit)[:cfg["adr"]]]
                gone[kill] = True; removed = len(kill)
            if cfg.get("sweep"):
                frag = (st == 2) & tracked & ~gone & (mass < 50)
                swept = frag & (rng.random(len(alt)) < cfg["sweep"])
                gone |= swept; removed += int(swept.sum())

            # ---- replacement launches keep the active fleet at its 99 AR size
            n_replace = n_active0 - int(((st == 0) & ~gone).sum())
            src = rng.choice(np.flatnonzero((st == 0) & ~gone), max(n_replace, 0))
            keep = ~gone
            alt = np.r_[alt[keep], new_alt, alt[src]]
            mass = np.r_[mass[keep], new_mass, mass[src]]
            st = np.r_[st[keep], np.full(len(new_alt), 2, np.int8), np.zeros(len(src), np.int8)]
            tracked = np.r_[tracked[keep], rng.random(len(new_alt)) < trk_share, np.ones(len(src), bool)]
            eol = np.r_[eol[keep], np.full(len(new_alt), np.inf), year + rng.choice(life_pool, len(src))]

            # ---- drag (active satellites station-keep)
            alt = np.where(st == 0, alt, decay(alt, st == 2))
            up = alt > 150
            alt, mass, st, tracked, eol = alt[up], mass[up], st[up], tracked[up], eol[up]
        else:
            n_coll = active_lost = removed = 0
        rows.append(dict(year=year, active=int((st == 0).sum()), dead=int((st == 1).sum()),
                         debris=int((st == 2).sum()), collisions=n_coll, active_destroyed=active_lost,
                         adr_removed=removed))
        if len(alt) > MAX_OBJECTS:
            break
    return pd.DataFrame(rows)


def _job(args):
    name, seed, early_hazard = args
    r = run(SCENARIOS[name], seed, load(), early_hazard)
    r["scenario"], r["seed"] = name, seed
    return r


def main(n_seeds=8, workers=6):
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=n_seeds)
    ap.add_argument("--workers", type=int, default=workers)
    args = ap.parse_args()

    df = load()
    sats = df[df.status != "debris"]
    frac = (CURRENT_YEAR - sats.launch_year) / sats.lifespan_years
    inlife = sats[frac <= 1]
    # exponential-hazard MLE on current-status data: dead / exposure years
    early_hazard = (inlife.status == "dead").sum() / (CURRENT_YEAR - inlife.launch_year).clip(lower=0.5).sum()
    print(f"early failure hazard {early_hazard:.4f}/yr, {args.seeds} seeds x {len(SCENARIOS)} scenarios", flush=True)
    jobs = [(name, s, early_hazard) for name in SCENARIOS for s in range(args.seeds)]
    with Pool(args.workers) as pool:
        runs = []
        for k, r in enumerate(pool.imap_unordered(_job, jobs)):
            runs.append(r)
            print(f"  run {k + 1}/{len(jobs)}: {r.scenario.iat[0]} seed {r.seed.iat[0]} -> {int(r.year.iat[-1])}", flush=True)
    allruns = pd.concat(runs)
    allruns.to_csv(OUT / "projection_runs.csv", index=False)

    # mean and 10-90 % band per year, over the seeds that are still running that year
    cols = ["active", "dead", "debris", "collisions", "active_destroyed", "adr_removed"]
    g = allruns.groupby(["scenario", "year"])[cols]
    proj = g.mean().join(g.quantile(0.1).add_suffix("_p10")).join(g.quantile(0.9).add_suffix("_p90"))
    proj = proj.join(g.size().rename("n_seeds")).reset_index()
    order = {n: k for k, n in enumerate(SCENARIOS)}
    proj = proj.sort_values(["scenario", "year"], key=lambda c: c.map(order) if c.name == "scenario" else c)
    proj.to_csv(OUT / "projection.csv", index=False)

    summ = {}
    for name in SCENARIOS:
        r = allruns[allruns.scenario == name]
        y10 = r[r.year == CURRENT_YEAR + 10]
        lost10 = r[r.year <= CURRENT_YEAR + 10].groupby("seed").active_destroyed.sum()
        last = r.groupby("seed").tail(1)
        summ[name] = {
            "debris_2209": float(y10.debris.mean()),
            "debris_2209_p10_p90": [float(y10.debris.quantile(.1)), float(y10.debris.quantile(.9))],
            "active_destroyed_by_2209": float(lost10.mean()),
            "active_destroyed_by_2209_p10_p90": [float(lost10.quantile(.1)), float(lost10.quantile(.9))],
            "collisions_per_yr_2209": float(y10.collisions.mean()),
            "final_year_median": int(last.year.median()), "debris_final_mean": float(last.debris.mean()),
            "runs_stopped_as_runaway": int((last.year < CURRENT_YEAR + YEARS).sum()),
            "seeds": int(r.seed.nunique()),
        }
        print(f"{name:30s} debris 2209 {summ[name]['debris_2209']:10.0f} "
              f"[{summ[name]['debris_2209_p10_p90'][0]:.0f}-{summ[name]['debris_2209_p10_p90'][1]:.0f}]  "
              f"active lost by 2209 {summ[name]['active_destroyed_by_2209']:6.0f}")
    summ["early_failure_hazard_per_yr"] = float(early_hazard)
    (OUT / "projection_summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
