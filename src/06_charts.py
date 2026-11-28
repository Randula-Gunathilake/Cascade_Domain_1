"""Presentation figures (PNG, light theme) from the pipeline outputs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from orbital import OUT, collision_pc

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "semibold", "axes.titlesize": 13,
    "axes.titlelocation": "left", "legend.frameon": False, "legend.labelcolor": INK2,
})


def projection():
    p = pd.read_csv(OUT / "projection.csv")
    order = list(dict.fromkeys(p.scenario))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for k, name in enumerate(order):
        g = p[p.scenario == name]
        if "n_seeds" in g:
            g = g[g.n_seeds >= g.n_seeds.max() / 2]          # stop the line once most seeds ran away
            ax.fill_between(g.year, g.debris_p10 / 1e6, g.debris_p90 / 1e6, color=SERIES[k], alpha=0.15, lw=0)
        ax.plot(g.year, g.debris / 1e6, color=SERIES[k], lw=2, label=name)
        end = g.iloc[-1]
        ax.annotate(f"{end.debris / 1e6:.2f}M" + (" (runaway)" if end.year < p.year.max() else ""),
                    (end.year, end.debris / 1e6), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK2)
    ax.set_yscale("log")
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
    ax.set_ylabel("Debris objects ≥10 cm in LEO (millions, log scale)")
    ax.set_title("LEO debris under each strategy, 2199–2224 (mean, shaded 10–90% of 8 runs)")
    ax.set_xlim(p.year.min(), p.year.max() + 4)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "projection_debris.png", dpi=180); plt.close(fig)

    s = json.loads((OUT / "projection_summary.json").read_text())
    names = [n for n in order]
    vals = np.array([s[n]["active_destroyed_by_2209"] for n in names])
    band = np.array([s[n].get("active_destroyed_by_2209_p10_p90", [v, v]) for n, v in zip(names, vals)])
    fig, ax = plt.subplots(figsize=(10, 4.4))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=SERIES[0], height=0.55)
    ax.errorbar(vals, y, xerr=[vals - band[:, 0], band[:, 1] - vals], fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
    for yi, v, hi in zip(y, vals, band[:, 1]):
        ax.text(hi, yi, f"  {v:,.0f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, names); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Active satellites destroyed by collision, 2199–2209")
    ax.set_title("Satellites lost in the next 10 years")
    fig.tight_layout(); fig.savefig(FIG / "active_lost_10y.png", dpi=180); plt.close(fig)


def threshold_tradeoff():
    c = pd.read_csv(OUT / "conjunctions.csv")
    a = c[(c.primary_status == "active") & c.secondary_tracked]
    thr = np.logspace(-8, -3, 40)
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, (name, sd) in enumerate([("Today's tracking (fragments ±500 m)", None),
                                    ("Upgraded tracking (±100 m)", 0.1)]):
        sig = a.sigma_km.to_numpy() if sd is None else np.where(
            a.secondary_status == "active", np.hypot(.05, .05), np.hypot(.05, sd))
        pc = collision_pc(a.miss_km.to_numpy(), a.hbr_km.to_numpy(), sig)
        cap = [pc[pc >= t].sum() / pc.sum() * 100 for t in thr]
        ax.plot(thr, cap, color=SERIES[k], lw=2, label=name)
    ax.axvline(1e-4, color=AXIS, lw=1); ax.text(1.1e-4, 5, "today's rule\nPc ≥ 1e-4", fontsize=9, color=INK2)
    ax.axvline(1e-6, color=AXIS, lw=1); ax.text(1.1e-6, 5, "proposed\nPc ≥ 1e-6", fontsize=9, color=INK2)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylim(0, 102)
    ax.set_xlabel("Manoeuvre threshold (collision probability)")
    ax.set_ylabel("Share of collision risk avoided (%)")
    ax.set_title("Lower thresholds + better tracking catch almost all tracked risk")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "threshold_tradeoff.png", dpi=180); plt.close(fig)


def cleanup_pareto():
    t = pd.read_csv(OUT / "cleanup_targets.csv")
    share = t.criticality.cumsum() / t.criticality.sum() * 100
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(np.arange(1, len(t) + 1), share, color=SERIES[0], lw=2)
    for n in (300, 1000, 5000):
        ax.plot(n, share.iat[n - 1], "o", ms=8, color=SERIES[0], mec=SURF, mew=2)
        ax.annotate(f"top {n:,}: {share.iat[n - 1]:.0f}%", (n, share.iat[n - 1]), xytext=(8, -12),
                    textcoords="offset points", fontsize=9, color=INK2)
    ax.set_xscale("log"); ax.set_ylim(0, 102)
    ax.set_xlabel("Derelicts removed, most critical first (log scale)")
    ax.set_ylabel("Share of future-fragment risk (%)")
    ax.set_title("Removal priority: risk is spread across thousands of derelicts")
    fig.tight_layout(); fig.savefig(FIG / "cleanup_pareto.png", dpi=180); plt.close(fig)


def maneuvers():
    f = OUT / "maneuvers.csv"
    if not f.exists():
        return
    m = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    bins = np.logspace(np.log10(max(m.dv_ms.min(), 1e-4)), np.log10(m.dv_ms.max()), 40)
    for k, pw in enumerate(["fusion", "solar"]):
        sub = m.dv_ms[m.power == pw]
        ax.hist(sub, bins=bins, histtype="step", color=SERIES[k], linewidth=2,
                label=f"{pw}-powered (n={len(sub):,}, median {sub.median() * 1000:.1f} mm/s)")
    ax.set_xscale("log")
    ax.set_xlabel("Avoidance burn Δv (m/s, log scale)"); ax.set_ylabel("Manoeuvres")
    ax.set_title("Planned avoidance burns are tiny: a few millimetres per second")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "maneuver_dv.png", dpi=180); plt.close(fig)


def capacity():
    f = OUT / "carrying_capacity.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)
    totals = {col: c[col].sum() for col in ("capacity_today", "capacity_plan")}
    c = c[c.active > 0].reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 7), sharey=True)
    y = np.arange(len(c))[::-1]
    for ax, col, title in [(axes[0], "capacity_today", "Today's practice"), (axes[1], "capacity_plan", "Full plan")]:
        over = c.active > c[col]
        ax.barh(y, c.active, color=np.where(over, SERIES[7], SERIES[0]), height=0.7)
        ax.plot(np.minimum(c[col], 30000), y, "|", color=SERIES[3], ms=12, mew=2.5)
        ax.set_xlim(0, 30000)
        ax.set_title(f"{title}: capacity {totals[col]:,.0f} (tick capped at 30k)", fontsize=12)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Active satellites in shell")
    axes[0].set_yticks(y, c.shell_km + " km", fontsize=8)
    fig.suptitle("Sustainable capacity per 50 km shell (bars: active now, red = over capacity; tick: capacity)",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(); fig.savefig(FIG / "carrying_capacity.png", dpi=180); plt.close(fig)


def breakup():
    f = OUT / "breakup_drill.json"
    if not f.exists():
        return
    d = json.loads(f.read_text())
    tl = pd.DataFrame(d["timeline"])
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(tl))
    ax.bar(x - 0.18, tl.threats, 0.34, color=SERIES[7], label="Threatened (Pc ≥ 1e-6)")
    ax.bar(x + 0.18, tl.dodged, 0.34, color=SERIES[2], label="Dodged")
    for xi, t, dd in zip(x, tl.threats, tl.dodged):
        ax.text(xi - 0.18, t, f"{t}", ha="center", va="bottom", fontsize=9, color=INK2)
        ax.text(xi + 0.18, dd, f"{dd}", ha="center", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(x, [f"T+{h} h" for h in tl.hour]); ax.grid(axis="x", visible=False)
    ax.set_ylabel("Encounters (cumulative)")
    lt = d.get("long_term", {})
    ax.set_title(f"Breakup drill: {d['fragments_10cm']:,} trackable + {d['fragments_1_10cm_untrackable']:,} untrackable fragments; "
                 f"~{lt.get('active_losses_total', 0):,.0f} satellites lost over 10 years", fontsize=11)
    ax.legend(loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "breakup_drill.png", dpi=180); plt.close(fig)


def rules():
    f = OUT / "rules_of_the_road.json"
    if not f.exists():
        return
    r = {x["rule"]: x["evidence"] for x in json.loads(f.read_text())["rules"]}
    dv = r["Plan early, burn small"]
    feas = r["Solar-powered craft get warned first"]["share_of_burns_feasible_by_lead_orbits"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    leads = [float(k.split("_at_")[1].split("_")[0]) for k in dv]
    axes[0].bar(range(len(leads)), list(dv.values()), color=SERIES[0], width=0.6)
    for k, v in enumerate(dv.values()):
        axes[0].text(k, v, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK2)
    axes[0].set_xticks(range(len(leads)), [f"{l:g}" for l in leads]); axes[0].grid(axis="x", visible=False)
    axes[0].set_xlabel("Warning before closest approach (orbits)"); axes[0].set_ylabel("Median burn (mm/s)")
    axes[0].set_title("Plan early, burn small")
    for k, pw in enumerate(["fusion", "solar"]):
        ls = sorted((float(a), b) for a, b in feas[pw].items())
        axes[1].plot([a for a, _ in ls], [b * 100 for _, b in ls], "-o", color=SERIES[k], lw=2, ms=6, mec=SURF, mew=2, label=f"{pw}-powered")
    axes[1].set_ylim(0, 105); axes[1].set_xlabel("Warning before closest approach (orbits)")
    axes[1].set_ylabel("Burns that fit the thrust available (%)"); axes[1].set_title("Solar craft need earlier warning")
    axes[1].legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "rules_evidence.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    projection(); threshold_tradeoff(); cleanup_pareto(); maneuvers(); capacity(); breakup(); rules()
    print("figures in", FIG)
