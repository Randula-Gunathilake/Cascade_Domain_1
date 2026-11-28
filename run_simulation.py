"""
Batch run: compute every result at the default parameters, write a report and
the figures for the slides, and pre-compute the data the 3-D viewer uses in
offline mode.

    python run_simulation.py                 # defaults
    python run_simulation.py --set adr_per_year=300 --set shield_fraction=0.8
    python run_simulation.py --quick         # skip demo-satellite search & RK4 validation

Outputs
  results/summary.json        all numbers
  results/REPORT.md           readable summary for the team / slides
  results/figures/*.png       charts
  viz/data/precomputed.json   offline data for the viewer
  viz/data/objects.bin        500k orbital elements for the GPU point cloud
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from sim import beam as beam_net  # noqa: E402
from sim.config import BASELINE_OVERRIDES, SimParams  # noqa: E402
from sim.service import VIZ_DATA, SimService, _clean  # noqa: E402
from sim.uncertainty import monte_carlo_cloud  # noqa: E402

RESULTS = ROOT / "results"
FIG = RESULTS / "figures"


def parse_sets(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def lever_sensitivity(svc: SimService, p: SimParams):
    """One-lever-at-a-time: how many satellites does each part of the solution save?"""
    base = p.baseline()
    base_run = svc.shells.run(base)
    base_lost = float(base_run["cum_lost"])
    levers = {
        "Space-based sensor network": dict(sensor_upgrade=p.sensor_upgrade),
        "In-orbit shield kits": dict(shield_fraction=p.shield_fraction),
        "Active Debris Removal": dict(adr_per_year=p.adr_per_year),
        "Disposal compliance (law)": dict(pmd_compliance=p.pmd_compliance),
        "Laser nudging": dict(laser_nudge=p.laser_nudge),
    }
    rows = []
    for name, kw in levers.items():
        run = svc.shells.run(base.replace(**kw))
        rows.append(dict(lever=name, saved=base_lost - float(run["cum_lost"])))
    full = float(svc.shells.run(p)["cum_lost"])
    return dict(baseline_lost=base_lost, all_levers_lost=full, levers=rows)


def find_demo_satellites(svc: SimService, env, p: SimParams, n=10):
    """Screen the most exposed satellites and keep the ones with the most interesting conjunctions."""
    picks = []
    seen = set()
    cands = [r["index"] for r in env["solution"]["top_at_risk"][:n]]
    # add a GEO and a MEO satellite for variety
    cat = svc.cat
    for band in (1, 2):
        m = torch.nonzero((cat.band == band) & (cat.status == 0)).squeeze(-1)
        cands.append(int(m[len(m) // 3]))
    for idx in cands:
        if idx in seen:
            continue
        seen.add(idx)
        t = time.time()
        info = svc.object_info(idx, p)
        conj = info["screening"]["conjunctions"]
        top = conj[0] if conj else None
        picks.append(dict(index=idx, id=info["id"], band=info["band"], n_conj=len(conj),
                          max_pc=top["pc"] if top else 0.0, top_action=top["action"] if top else None,
                          seconds=round(time.time() - t, 1)))
        print(f"   screened {info['id']} ({info['band']}): {len(conj)} conjunctions, "
              f"max Pc {picks[-1]['max_pc']:.2e} [{picks[-1]['seconds']} s]")
    picks.sort(key=lambda r: -r["max_pc"])
    return picks


def validate_uncertainty(svc: SimService, idx: int, p: SimParams):
    """Compare the fast autograd/analytic Monte-Carlo with full RK4 integration."""
    cat = svc.cat
    el = cat.el.index(torch.tensor([idx]))
    out = {}
    for integ in ("analytic", "rk4"):
        t = time.time()
        mc = monte_carlo_cloud(el, int(cat.band[idx]), int(cat.size[idx]), p, integrator=integ)
        out[integ] = dict(seconds=round(time.time() - t, 2),
                          sigma_rtn_m=[[round(x * 1000, 1) for x in s["sigma_rtn_km"]] for s in mc["snapshots"]],
                          t_h=[s["t_h"] for s in mc["snapshots"]])
    return out


def make_figures(env, proj, sens, demo_obj, enc):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # pragma: no cover
        print("   matplotlib not available, skipping figures:", e)
        return []
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    base_c, sol_c = "#d1495b", "#2a9d8f"
    files = []

    # 1. satellites lost per year
    b, s = proj["baseline"], proj["solution"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(b["years"], b["lost_per_year"], color=base_c, lw=2.2, label="Business as usual")
    ax.plot(s["years"], s["lost_per_year"], color=sol_c, lw=2.2, label="With our solution")
    ax.fill_between(s["years"], s["lost_per_year"], b["lost_per_year"], color=sol_c, alpha=0.12)
    ax.set_xlabel("Years from 2199"); ax.set_ylabel("Active satellites destroyed / year")
    ax.set_title(f"Satellites saved over {len(b['years'])} years: "
                 f"{b['cumulative_lost'] - s['cumulative_lost']:,.0f}", loc="left")
    ax.legend(frameon=False); fig.tight_layout()
    f = FIG / "01_losses_per_year.png"; fig.savefig(f); plt.close(fig); files.append(f.name)

    # 2. debris population
    fig, ax = plt.subplots(figsize=(7, 3.8))
    tot = lambda d: [sum(v[i] for v in d.values()) for i in range(len(b["years"]))]
    ax.plot(b["years"], tot(b["fragments"]), color=base_c, lw=2.2, label="Catalogue fragments - BAU")
    ax.plot(s["years"], tot(s["fragments"]), color=sol_c, lw=2.2, label="Catalogue fragments - solution")
    ax.plot(b["years"], tot(b["dead"]), color=base_c, lw=1.4, ls="--", label="Dead satellites - BAU")
    ax.plot(s["years"], tot(s["dead"]), color=sol_c, lw=1.4, ls="--", label="Dead satellites - solution")
    ax.set_yscale("log"); ax.set_xlabel("Years from 2199"); ax.set_ylabel("Objects in orbit")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    f = FIG / "02_debris_population.png"; fig.savefig(f); plt.close(fig); files.append(f.name)

    # 3. lever contributions
    fig, ax = plt.subplots(figsize=(7, 3.4))
    rows = sorted(sens["levers"], key=lambda r: r["saved"])
    ax.barh([r["lever"] for r in rows], [r["saved"] for r in rows], color=sol_c)
    ax.set_xlabel(f"Satellites saved over the projection (one lever at a time)")
    for i, r in enumerate(rows):
        ax.text(r["saved"], i, f"  {r['saved']:,.0f}", va="center", fontsize=9)
    fig.tight_layout()
    f = FIG / "03_lever_contributions.png"; fig.savefig(f); plt.close(fig); files.append(f.name)

    # 4. CAM trade-off
    ct = env["cam_tradeoff"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for (label, c), col in zip(ct["curves"].items(), (base_c, sol_c)):
        ax.semilogx(ct["thresholds"], c["risk_reduction"], color=col, lw=2.2,
                    label=f"{label} (sigma_B {c['sigma_b_m']:.0f} m)")
    ax.axvline(ct["chosen"], color="#666", ls=":", lw=1)
    ax.set_xlabel("Manoeuvre threshold Pc"); ax.set_ylabel("Share of real collisions avoided")
    ax.set_title("Probability dilution: poor tracking makes avoidance fail", loc="left")
    ax.legend(frameon=False, fontsize=8); ax.set_ylim(0, 1.02); fig.tight_layout()
    f = FIG / "04_cam_tradeoff.png"; fig.savefig(f); plt.close(fig); files.append(f.name)

    # 5. uncertainty growth
    if demo_obj:
        an = demo_obj["uncertainty"]["analytic"]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(an["t_h"], [x * 1000 for x in an["sT"]], lw=2.2, label="along-track", color="#e76f51")
        ax.plot(an["t_h"], [x * 1000 for x in an["sR"]], lw=2.2, label="radial", color="#264653")
        ax.plot(an["t_h"], [x * 1000 for x in an["sN"]], lw=2.2, label="cross-track", color="#8ab17d")
        snaps = demo_obj["uncertainty"]["snapshots"]
        ax.scatter([s["t_h"] for s in snaps], [s["sigma_rtn_km"][1] * 1000 for s in snaps], color="#e76f51",
                   zorder=5, label="Monte-Carlo along-track")
        ax.set_xlabel("Hours ahead"); ax.set_ylabel("1-sigma position error [m]")
        ax.set_title(f"Prediction uncertainty - {demo_obj['id']} ({demo_obj['band']})", loc="left")
        ax.legend(frameon=False, fontsize=8); fig.tight_layout()
        f = FIG / "05_uncertainty_growth.png"; fig.savefig(f); plt.close(fig); files.append(f.name)

    # 6. encounter angles
    hist = env["solution"].get("encounter_angle_hist", {}).get("hist", {})
    if hist:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        centers = [2.5 + 5 * i for i in range(36)]
        for band, h in hist.items():
            ax.plot(centers, h, lw=2, label=band)
        ax.set_xlabel("Encounter angle between velocity vectors [deg]"); ax.set_ylabel("Share of encounters")
        ax.legend(frameon=False); fig.tight_layout()
        f = FIG / "06_encounter_angles.png"; fig.savefig(f); plt.close(fig); files.append(f.name)

    # 7. per-band risk
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bands = list(env["solution"]["per_band"].keys())
    x = range(len(bands))
    bv = [env["baseline"]["per_band"][k]["expected_losses_per_year"] for k in bands]
    sv = [env["solution"]["per_band"][k]["expected_losses_per_year"] for k in bands]
    ax.bar([i - 0.2 for i in x], bv, 0.4, color=base_c, label="Business as usual")
    ax.bar([i + 0.2 for i in x], sv, 0.4, color=sol_c, label="With solution")
    ax.set_xticks(list(x)); ax.set_xticklabels(bands); ax.set_yscale("symlog")
    ax.set_ylabel("Expected losses / year (today)"); ax.legend(frameon=False); fig.tight_layout()
    f = FIG / "07_risk_by_band.png"; fig.savefig(f); plt.close(fig); files.append(f.name)
    return files


def write_report(p, summary, env, proj, sens, demos, val, enc, files):
    b, s = proj["baseline"], proj["solution"]
    eb, es = env["baseline"]["totals"], env["solution"]["totals"]
    L = []
    L.append("# Junk Jam - simulation results\n")
    L.append(f"_Generated {time.strftime('%Y-%m-%d %H:%M')} from satellites.csv ({summary['total']:,} objects) "
             f"with the PyTorch simulator. Parameters: defaults unless listed below._\n")
    changed = {k: v for k, v in p.to_dict().items() if v != SimParams().to_dict()[k]}
    if changed:
        L.append("Changed parameters: " + ", ".join(f"`{k}={v}`" for k, v in changed.items()) + "\n")
    L.append("## Headline numbers\n")
    L.append("| Metric | Business as usual | With our solution |")
    L.append("|---|---:|---:|")
    L.append(f"| Active satellites destroyed per year (today) | {eb['expected_losses_per_year']:,.0f} | "
             f"{es['expected_losses_per_year']:,.0f} |")
    L.append(f"| Satellites flagged vulnerable (P(loss) > {p.vuln_threshold:g}/yr) | {eb['vulnerable']:,} | "
             f"{es['vulnerable']:,} |")
    L.append(f"| Satellites destroyed over {len(b['years'])} years | {b['cumulative_lost']:,.0f} | "
             f"{s['cumulative_lost']:,.0f} |")
    L.append(f"| Satellites destroyed in year {len(b['years'])} | {b['lost_per_year'][-1]:,.0f} | "
             f"{s['lost_per_year'][-1]:,.0f} |")
    ftot = lambda d, i: sum(v[i] for v in d.values())
    L.append(f"| Catalogue fragments after {len(b['years'])} years | {ftot(b['fragments'], -1):,.0f} | "
             f"{ftot(s['fragments'], -1):,.0f} |")
    L.append(f"| Avoidance manoeuvres per year (fleet) | {eb['maneuvers_per_year']:,.0f} | "
             f"{es['maneuvers_per_year']:,.0f} |")
    saved = b["cumulative_lost"] - s["cumulative_lost"]
    L.append(f"\n**{saved:,.0f} satellites saved** ({saved / max(b['cumulative_lost'], 1):.0%} fewer losses).\n")

    L.append("## What kills satellites today (business as usual, per year)\n")
    for k, v in sorted(eb["breakdown"].items(), key=lambda kv: -kv[1]):
        L.append(f"- {k}: {v:,.1f}, with solution {es['breakdown'][k]:,.1f}")
    L.append("")
    L.append("## Risk by orbital band\n")
    L.append("| Band | Active | Losses/yr BAU | Losses/yr solution | Mean v_rel km/s | CAM vs intact | CAM vs debris |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for k, v in env["solution"]["per_band"].items():
        bb = env["baseline"]["per_band"][k]
        L.append(f"| {k} | {v['n_active']:,} | {bb['expected_losses_per_year']:.2f} | "
                 f"{v['expected_losses_per_year']:.2f} | {v['mean_vrel_kms']:.2f} | "
                 f"{v['cam_effectiveness']['intact']:.0%} | {v['cam_effectiveness']['debris']:.0%} |")
    L.append("")
    L.append("## Which part of the solution matters most\n")
    for r in sorted(sens["levers"], key=lambda r: -r["saved"]):
        L.append(f"- **{r['lever']}** alone saves {r['saved']:,.0f} satellites")
    L.append(f"- All levers together save {sens['baseline_lost'] - sens['all_levers_lost']:,.0f}\n")
    if proj.get("adr_allocation"):
        al = proj["adr_allocation"]
        top = sorted(zip(al["shell_lo"], al["shell_hi"], al["share"]), key=lambda x: -x[2])[:3]
        L.append("## Where the debris-removal fleet should work (autograd optimisation)\n")
        L.append(", ".join(f"{lo:.0f}-{hi:.0f} km: {w:.0%}" for lo, hi, w in top))
        L.append(f"\nOptimised targeting: {s['cumulative_lost']:,.0f} losses vs "
                 f"{al['cumulative_lost_uniform']:,.0f} with untargeted removal.\n")
    L.append("## Top Active Debris Removal targets\n")
    L.append("| # | ID | Band | Alt km | Mass kg | Hits/yr | Fragments if hit | Method | dv m/s |")
    L.append("|---:|---|---|---:|---:|---:|---:|---|---:|")
    for r in env["adr"]["targets"][:15]:
        L.append(f"| {r['rank']} | {r['id']} | {r['band']} | {r['alt_km']:.0f} | {r['mass_kg']:,.0f} | "
                 f"{r['collisions_per_year']:.2e} | {r['fragments_if_hit']:,} | {r['method']} | {r['delta_v_ms']:.0f} |")
    L.append("")
    L.append("## Debris encounter lab (default satellite)\n")
    for size, e in enc.items():
        so, bo = e["solution"], e["baseline"]
        L.append(f"- **{size}** ({so['debris']['label']}): business as usual: {bo['decision']['label']}, "
                 f"P(loss) from {bo['risk']['p_loss_before']:.1e} to {bo['risk']['p_loss_after']:.1e}. "
                 f"With solution: {so['decision']['label']}, P(loss) from {so['risk']['p_loss_before']:.1e} to "
                 f"{so['risk']['p_loss_after']:.1e}"
                 + (f", burn {so['burn']['dv_ms'] * 1000:.1f} mm/s" if so.get("burn") else ""))
    L.append("")
    if demos:
        L.append("## Demo satellites (most interesting conjunctions)\n")
        for d in demos[:6]:
            L.append(f"- {d['id']} ({d['band']}): {d['n_conj']} close approaches in {p.horizon_hours:.0f} h, "
                     f"max Pc {d['max_pc']:.1e}, action: {d['top_action']}")
        L.append("")
    if val:
        L.append("## Validation: fast Monte-Carlo vs full RK4 integration\n")
        L.append("| t [h] | analytic sigma R/T/N [m] | RK4 sigma R/T/N [m] |")
        L.append("|---:|---|---|")
        for i, t in enumerate(val["analytic"]["t_h"]):
            L.append(f"| {t:.0f} | {val['analytic']['sigma_rtn_m'][i]} | {val['rk4']['sigma_rtn_m'][i]} |")
        L.append(f"\nRuntime: analytic {val['analytic']['seconds']} s, RK4 {val['rk4']['seconds']} s.\n")
    L.append("## Figures\n")
    for f in files:
        L.append(f"![{f}](figures/{f})")
    (RESULTS / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def write_launch_report(launches):
    L = ["", "## Launch planner (deploying new hardware through the debris)", "",
         "| Target | Site | Best slot | Open slots | Δv total km/s | Survival to orbit | Debris hit during trip | 1st year in orbit |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k, r in launches.items():
        sv = r["survival"]
        hit = 1 - sv["debris_trip"]
        L.append(f"| {k} {r['target']['alt']:.0f} km / {r['target']['inc']:.1f}° | {r['site']['name']} | "
                 f"+{r['best_offset_min']:.0f} min | {sv['open_windows']}/{sv['candidates']} | {r['dv']['total_kms']:.2f} | "
                 f"{sv['to_final_orbit']:.2%} | {'1 in ' + format(round(1 / hit), ',') if hit > 0 else '~0'} | "
                 f"{sv['first_year_in_orbit']:.3%} |")
    with open(RESULTS / "REPORT.md", "a", encoding="utf-8") as f:
        f.write(chr(10).join(L) + chr(10))


def write_beam_report(beam):
    s = beam["summary"]
    o = beam["options"]
    P = s["population"]
    pct = lambda r: "not reached" if r is None else f"orbit {r} ({r * s['period_min'] / 60 / 24:.1f} days)"
    L = ["", "## Plasma-beam network: clearing all of LEO", "",
         f"{s['stations']} beam stations in {s['layers']} altitude layers (equal slices of the CSV altitude range, "
         f"{beam['layers'][0]['band_lo_km']:.0f} to {beam['layers'][-1]['band_hi_km']:.0f} km), {o['inclination_deg']:.0f} deg, "
         f"{o['beam_power_kw']:.0f} kW beams, {s['force_N']:.0f} N push on target, {o['beam_range_km']:.0f} km beam range, "
         f"{o['lidar_range_km']:.0f} km LiDAR range. Every target is simulated (none sampled).", "",
         "| Targets (satellites.csv, LEO) | Objects |", "|---|---:|",
         f"| Tracked debris (CSV mass and altitude) | {P['tracked_debris']:,} |",
         f"| Untracked debris in the CSV | {P['untracked_debris_csv']:,} |",
         f"| Untracked debris added ({o['untracked_multiple']} x tracked, log-normal mass: median {o['untracked_mass_median_kg']} kg, "
         f"spread {o['untracked_mass_sigma']}, seed {o['untracked_seed']}) | {P['untracked_debris_added']:,} |",
         f"| Dead satellites (CSV mass and altitude; {P['dead_untracked']:,} untracked) | {P['dead_tracked'] + P['dead_untracked']:,} |",
         f"| Total | {P['total']:,} |", "",
         "| Metric | Value |", "|---|---:|",
         f"| Clear target | {s['target_clear']:.0%} of the debris in every layer (time limit {s['max_days']:.0f} days) |",
         f"| Time to reach it | {('%.1f days' % s['days_to_target']) if s['target_reached'] else 'not reached in every layer'} |",
         f"| Debris sent to re-entry by the end ({s['days']:.1f} days) | {s['debris_removed']:,} of {s['debris_total']:,} ({s['debris_share']:.1%}) |",
         f"| Dead satellites brought down | {s['dead_removed']:,} of {s['dead_total']:,} |",
         f"| 50% of the debris | {pct(s['rotations_to_50'])} |",
         f"| 90% of the debris | {pct(s['rotations_to_90'])} |",
         f"| 99% of the debris | {pct(s['rotations_to_99'])} |",
         f"| Untracked objects found by LiDAR | {s['untracked_detected']:,} of {s['untracked_total']:,} |",
         f"| Mass estimate error, one scan / network fused | {s['mass_error_single_look']:.0%} / {s['mass_error_fused']:.0%} |",
         f"| Beam shots (passes) | {s['shots']:,} ({s['passes']:,}) |",
         f"| Beam energy used | {s['energy_MWh']:,.0f} MWh |",
         f"| Debris left (over 20 kg) | {s['debris_remaining']:,} ({s['remaining_heavy']:,}) |",
         f"| Compute time | {s['compute_s']:.0f} s |", "",
         "| Altitude band | Stations | Debris | Dead satellites | Debris cleared | Status |", "|---|---:|---:|---:|---:|---|"]
    for row in beam["layers"]:
        L.append(f"| {row['band_lo_km']:.0f} to {row['band_hi_km']:.0f} km | {row['stations']} | {row['debris']:,} | {row['dead']:,} | "
                 f"{row['debris_share']:.1%} | " + ('cleared' if row['status'] == 'cleared' else
                 (f"target reached in {row['days_to_target']:.1f} days" if row['status'] == 'reached' else f"not reached in {row['stop_days']:.0f} days")) + " |")
    L += ["", "| Mass class | Targets | Removed |", "|---|---:|---:|"]
    for row in s["by_mass"]:
        L.append(f"| {row['cls']} | {row['total']:,} | {row['removed']:,} |")
    with open(RESULTS / "REPORT.md", "a", encoding="utf-8") as f:
        f.write(chr(10).join(L) + chr(10))


def run_beam_default(svc_cat, rerun=False):
    """Default beam network run for the viewer (viz/data/beam_default/). Reused when it is already there."""
    out_dir = VIZ_DATA / "beam_default"
    meta = beam_net.read_meta(out_dir)
    if meta is not None and meta.get("options") == beam_net.normalise({}) and not rerun:
        print("   beam network: reusing viz/data/beam_default (use --rerun-beam to recompute)")
        return meta
    last = [0.0]

    def prog(p):
        if time.time() - last[0] > 15:
            last[0] = time.time()
            print("   beam layers " + " ".join(f"{x:.0%}" for x in p), flush=True)
    return beam_net.simulate(svc_cat, {}, out_dir=out_dir, progress=prog)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", help="override a parameter, e.g. --set adr_per_year=300")
    ap.add_argument("--quick", action="store_true", help="skip demo search and RK4 validation")
    ap.add_argument("--rerun-beam", action="store_true", help="recompute the default beam network run (a few minutes)")
    args = ap.parse_args()
    p = SimParams(parse_sets(args.set))
    t0 = time.time()
    RESULTS.mkdir(exist_ok=True)

    print("[1/7] loading catalogue & building environment")
    svc = SimService()
    print("[2/7] exporting point cloud for the 3-D viewer")
    svc.export_objects(force=True)
    print("[3/7] fleet risk, ADR targets, CAM trade-off")
    env = svc.environment(p)
    print("[4/7] long-term projection (with autograd ADR optimisation)")
    proj = svc.projection(p)
    sens = proj["lever_sensitivity"]
    demos, val = [], None
    if not args.quick:
        print("[5/7] searching for demo satellites (conjunction screening)")
        demos = find_demo_satellites(svc, env, p)
    demo_idx = demos[0]["index"] if demos else env["solution"]["top_at_risk"][0]["index"]
    demo_obj = svc.object_info(demo_idx, p)
    print("[6/7] encounter lab: small / medium / large debris")
    enc = {sz: svc.encounter(demo_idx, sz, p) for sz in ("small", "medium", "large")}
    if not args.quick:
        print("   validating Monte-Carlo against RK4")
        val = validate_uncertainty(svc, demo_idx, p)
    print("   launch planner: LEO / MEO / GEO / graveyard")
    launches = {}
    for tgt, site in (("GEO", "kourou"), ("LEO", "canaveral"), ("MEO", "baikonur"), ("GRAVEYARD", "kourou"), ("SSO", "sriharikota")):
        t = time.time()
        launches[tgt] = svc.launch(p, dict(target=tgt, site=site))
        sv = launches[tgt]["survival"]
        print(f"   {tgt:9s} from {site:11s}: survival to orbit {sv['to_final_orbit']:.2%}, "
              f"{sv['open_windows']}/{sv['candidates']} launch slots open [{time.time() - t:.1f} s]")
    print("   plasma-beam network: every LEO debris object and dead satellite")
    t = time.time()
    beam = run_beam_default(svc.cat, args.rerun_beam)
    bs = beam["summary"]
    print(f"   beam network: {bs['debris_share']:.1%} of {bs['debris_total']:,} debris objects and {bs['dead_removed']:,} of "
          f"{bs['dead_total']:,} dead satellites removed in {bs['days']:.1f} days; target {bs['target_clear']:.0%} "
          f"{'reached' if bs['target_reached'] else 'not reached'} [{time.time() - t:.0f} s]")
    print("[7/7] writing report, figures and viewer data")
    files = make_figures(env, proj, sens, demo_obj, enc)
    out = dict(params=p.to_dict(), summary=svc.get_summary(), environment=env, projection=proj,
               lever_sensitivity=sens, demo_satellites=demos, demo_object=demo_obj, encounters=enc,
               validation=val)
    (RESULTS / "summary.json").write_text(json.dumps(_clean(out), allow_nan=False), encoding="utf-8")
    write_report(p, out["summary"], env, proj, sens, demos, val, enc, files)
    VIZ_DATA.mkdir(parents=True, exist_ok=True)
    out["launches"] = {k: {kk: vv for kk, vv in v.items() if kk != "trajectory"} for k, v in launches.items()}
    (RESULTS / "summary.json").write_text(json.dumps(_clean(out), allow_nan=False), encoding="utf-8")
    write_launch_report(launches)
    write_beam_report(beam)
    offline = dict(schema=svc.schema(), summary=out["summary"], environment=env, projection=proj, launches=launches,
                   launch_options=svc.launch_options(),
                   lever_sensitivity=sens, demo_satellites=demos, demo_object=demo_obj, encounters=enc,
                   params=p.to_dict())
    (VIZ_DATA / "precomputed.json").write_text(json.dumps(_clean(offline), allow_nan=False), encoding="utf-8")
    b, s = proj["baseline"], proj["solution"]
    print(f"\nDone in {time.time() - t0:.0f}s.  Satellites destroyed over {len(b['years'])} years: "
          f"{b['cumulative_lost']:,.0f} (business as usual) vs {s['cumulative_lost']:,.0f} (solution).")
    print(f"Report: {RESULTS / 'REPORT.md'}")


if __name__ == "__main__":
    main()
