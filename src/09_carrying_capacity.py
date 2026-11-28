"""Orbital carrying capacity per altitude shell, and congestion-based licence pricing.

For each 50 km shell a source-sink model, started from today's debris and derelicts, runs
50 years forward balancing the debris made by collisions against the debris removed by drag
(and laser sweeping):

    dN/dt = sum over pair types (collision rate x fragments per collision) - N / tau_drag - sweep * N

Collision rates follow kinetic gas theory, k = v_rel * sigma / V per pair per second. Active
satellites dodge tracked partners with efficiency eps. Dead satellites accumulate at
A / lifespan * (1 - PMD) per year and leave by drag or removal.

Sustainable capacity = the largest constant active fleet A for which, over the next 50 years,
  (a) no year loses more than LOSS_TARGET of the fleet to collisions, and
  (b) debris has stopped growing by year 50 (the shell is handed on stable).

Licence price ~ marginal risk: extra expected collisions per year caused by one more satellite.

Outputs outputs/carrying_capacity.csv, outputs/carrying_capacity.json
"""
import json

import numpy as np
import pandas as pd

from orbital import (OUT, RE, breakup_fragments, elements, hard_body_radius_m, load,
                     orbital_lifetime_yr)

SHELL = 50.0
V_REL = 10.0                 # km/s
SEC_YR = 3.156e7
LOSS_TARGET = 1e-3           # acceptable share of active satellites lost per year
POLICIES = {
    "Today's practice": dict(eps=0.35, pmd=0.5, adr_life_yr=np.inf, sweep=0.0),
    "Full plan": dict(eps=0.996, pmd=0.95, adr_life_yr=10.0, sweep=0.25),
}


def shell_stats(df):
    edges = np.arange(200, 2001, SHELL)
    b = np.digitize(df.altitude_km, edges) - 1
    rows = []
    for k in range(len(edges) - 1):
        s = df[b == k]
        if not len(s):
            continue
        h0, h1 = edges[k], edges[k + 1]
        vol = 4 / 3 * np.pi * ((RE + h1) ** 3 - (RE + h0) ** 3)
        act, dead, deb = s[s.status == "active"], s[s.status == "dead"], s[s.status == "debris"]
        r = lambda x: float(np.mean(hard_body_radius_m(x.mass_kg, x.status)) / 1000) if len(x) else 0.0
        rows.append(dict(
            shell_km=f"{h0:.0f}-{h1:.0f}", h_mid=(h0 + h1) / 2, volume_km3=vol,
            active=len(act), dead=len(dead), debris=len(deb),
            m_act=act.mass_kg.mean() if len(act) else 1000.0, m_dead=dead.mass_kg.mean() if len(dead) else 1000.0,
            m_deb=deb.mass_kg.mean() if len(deb) else 2.0,
            r_act=r(act) or 0.003, r_dead=r(dead) or 0.003, r_deb=r(deb) or 0.0002,
            tracked_deb=deb.tracked.mean() if len(deb) else 0.88,
            lifespan=act.lifespan_years.mean() if len(act) else 10.0,
            tau_dead=float(orbital_lifetime_yr((h0 + h1) / 2)),
            tau_deb=float(orbital_lifetime_yr((h0 + h1) / 2, "debris")),
        ))
    return pd.DataFrame(rows)


def frags(m1, m2):
    small, big = min(m1, m2), max(m1, m2)
    e_spec = 0.5 * small * (V_REL * 1e3) ** 2 / (big * 1e3)
    cat = breakup_fragments(small + big)
    return float(cat if e_spec > 40 else min(cat, breakup_fragments(small * V_REL**2)))


HORIZON_YR = 50
DT_YR = 0.25


def simulate(row, A, pol, years=HORIZON_YR):
    """Evolve debris N and derelicts D in one shell for `years` with a constant fleet of A.

    Starts from the shell's current debris and dead counts. Returns (max active loss rate per
    satellite per year, debris at the end, debris growth rate at the end per year).
    """
    k = lambda ra, rb: V_REL * np.pi * (ra + rb) ** 2 / row.volume_km3 * SEC_YR      # per pair per year
    k_ad, k_aD, k_aa = k(row.r_act, row.r_deb), k(row.r_act, row.r_dead), k(row.r_act, row.r_act)
    k_Dd, k_DD, k_dd = k(row.r_dead, row.r_deb), k(row.r_dead, row.r_dead), k(row.r_deb, row.r_deb)
    F_ad, F_aD, F_aa = frags(row.m_act, row.m_deb), frags(row.m_act, row.m_dead), frags(row.m_act, row.m_act)
    F_Dd, F_DD, F_dd = frags(row.m_dead, row.m_deb), frags(row.m_dead, row.m_dead), frags(row.m_deb, row.m_deb)
    dodge_d = pol["eps"] * row.tracked_deb                     # untracked debris cannot be dodged
    dodge = pol["eps"]
    tau_D = min(row.tau_dead, pol["adr_life_yr"])
    N, D = float(row.debris), float(row.dead)
    worst = 0.0
    dN = 0.0
    for _ in range(int(years / DT_YR)):
        c_ad = k_ad * A * N * (1 - dodge_d)
        c_aD = k_aD * A * D * (1 - dodge)
        c_aa = 0.5 * k_aa * A * A * (1 - dodge)
        c_Dd, c_DD, c_dd = k_Dd * D * N, 0.5 * k_DD * D * D, 0.5 * k_dd * N * N
        loss = (c_ad + c_aD + 2 * c_aa) / max(A, 1)
        worst = max(worst, loss)
        src_N = (c_ad * F_ad + c_aD * F_aD + c_aa * F_aa + c_Dd * F_Dd + c_DD * F_DD + c_dd * (F_dd - 2)
                 - c_ad - c_Dd)
        src_D = A / row.lifespan * (1 - pol["pmd"]) - c_aD - c_Dd - 2 * c_DD
        # drag / sweeping / removal are linear sinks: step them implicitly so short lifetimes
        # (weeks at 300 km) stay stable with a quarter-year step
        N_new = max((N + src_N * DT_YR) / (1 + DT_YR * (1 / row.tau_deb + pol["sweep"])), 0.0)
        D_new = max((D + src_D * DT_YR) / (1 + DT_YR / tau_D), 0.0)
        dN = (N_new - N) / DT_YR
        N, D = N_new, D_new
        if N > 1e8:
            return np.inf, np.inf, np.inf
    return worst, N, dN


def sustainable(row, A, pol):
    worst, N, dN = simulate(row, A, pol)
    return np.isfinite(N) and worst <= LOSS_TARGET and dN <= 0.01 * max(N, 1.0)


def capacity(row, pol):
    if not sustainable(row, 1.0, pol):
        return 0.0
    lo, hi = 1.0, 2.0
    while sustainable(row, hi, pol) and hi < 1e7:
        lo, hi = hi, hi * 2
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sustainable(row, mid, pol) else (lo, mid)
    return lo


def main():
    df = load()
    st = shell_stats(df)
    for name, pol in POLICIES.items():
        tag = "today" if name.startswith("Today") else "plan"
        caps, Ns, losses, prices = [], [], [], []
        for _, row in st.iterrows():
            cap = capacity(row, pol)
            A = max(row.active, 1)
            loss, N, _ = simulate(row, A, pol)
            # marginal risk: extra expected satellite losses per year from one more satellite
            loss2, _, _ = simulate(row, A + max(1, 0.01 * A), pol)
            marginal = (loss2 - loss) * A / max(1, 0.01 * A) + loss if np.isfinite(loss2) and np.isfinite(loss) else np.inf
            caps.append(cap); Ns.append(N); losses.append(loss); prices.append(marginal)
        st[f"capacity_{tag}"] = np.round(caps)
        st[f"debris_in_{HORIZON_YR}y_{tag}"] = Ns
        st[f"worst_loss_rate_{tag}"] = losses
        st[f"marginal_losses_per_extra_sat_{tag}"] = prices
        st[f"utilisation_{tag}"] = st.active / st[f"capacity_{tag}"].replace(0, np.nan)
    st["over_capacity_today"] = st.active > st.capacity_today
    st["over_capacity_plan"] = st.active > st.capacity_plan
    # licence price index: marginal risk relative to the median shell under the plan (1.0 = typical)
    mp = st.marginal_losses_per_extra_sat_plan.replace(np.inf, np.nan)
    st["licence_price_index"] = mp / mp[mp > 0].median()
    st.to_csv(OUT / "carrying_capacity.csv", index=False)

    summary = {
        "loss_target_per_sat_per_yr": LOSS_TARGET,
        "active_now": int(st.active.sum()),
        "capacity_today_total": float(st.capacity_today.sum()),
        "capacity_plan_total": float(st.capacity_plan.sum()),
        "shells_over_capacity_today": st.loc[st.over_capacity_today, "shell_km"].tolist(),
        "shells_over_capacity_plan": st.loc[st.over_capacity_plan, "shell_km"].tolist(),
        "active_in_over_capacity_shells_today": int(st.loc[st.over_capacity_today, "active"].sum()),
        "most_expensive_shells": st.nlargest(5, "licence_price_index")[["shell_km", "licence_price_index"]]
                                   .round(2).to_dict("records"),
    }
    (OUT / "carrying_capacity.json").write_text(json.dumps(summary, indent=1))
    print(st[["shell_km", "active", "dead", "debris", "capacity_today", "capacity_plan",
              "licence_price_index"]].to_string(index=False))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
