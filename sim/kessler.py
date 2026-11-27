"""
Long-term debris-population model (the 'chain of collapse').

A shell-based ("particle-in-a-box") evolution model written in PyTorch so the
whole multi-decade simulation is differentiable.  That lets us use autograd to
choose *where* the Active Debris Removal fleet should work: the allocation of
removals across altitude shells is optimised by gradient descent to minimise
the number of active satellites destroyed.

Species per shell
  A  active satellites (station-kept, no decay)
  D  dead intact satellites / large objects
  F  catalogue-size fragments (>= catalogue limit, ~4 cm)
  S  lethal sub-catalogue fragments (lethal size .. catalogue limit)

Processes
  launches, retirement (post-mission disposal or abandonment), random failures,
  drag decay to lower shells, collisions (A-D, A-F, A-S, A-A, D-D, D-F) with the
  NASA Standard Breakup Model for fragment generation and the 40 J/g
  catastrophic threshold, avoidance manoeuvres, shielding, ADR and laser nudging.
"""
from __future__ import annotations

import math

import torch

from .config import SimParams
from .data import Catalog
from .orbits import DTYPE, MU, RE, SEC_PER_YEAR, air_density
from .risk import ALT_EDGES, N_LAT, Environment, avoidance_table
from .uncertainty import detection_threshold_cm

SHELL_EDGES = torch.tensor(
    list(range(200, 2001, 100)) + [5000, 10000, 15000, 20000, 25000, 30000, 35500, 36000, 37200], dtype=DTYPE)
N_SHELL = len(SHELL_EDGES) - 1


def shell_band(lo):
    return 0 if lo < 2000 else (1 if lo < 35500 else (2 if lo < 36000 else 3))


SHELL_BAND = torch.tensor([shell_band(float(x)) for x in SHELL_EDGES[:-1]])
LIFESPAN_YEARS = 10.0
FAILURE_RATE = 0.005          # random in-orbit failures per year
BC = dict(D=0.012, F=0.06, S=0.18)  # ballistic coefficients Cd*A/m [m^2/kg]


class ShellModel:
    def __init__(self, env: Environment):
        cat: Catalog = env.cat
        self.env = env
        alt = cat.el.a - RE
        sh = (torch.bucketize(alt, SHELL_EDGES, right=True) - 1).clamp(0, N_SHELL - 1)
        self.shell_of = sh
        st = cat.status
        cnt = lambda m: torch.bincount(sh[m], minlength=N_SHELL).to(DTYPE)
        self.A0 = cnt(st == 0)
        self.D0 = cnt(st == 1)
        self.F0 = cnt(st == 2)
        R = cat.radius_m / 1000.0
        mean = lambda m, x: float(x[m].mean())
        self.R = dict(A=mean(st == 0, R), D=mean(st == 1, R), F=mean(st == 2, R))
        self.m = dict(A=mean(st == 0, cat.mass), D=mean(st == 1, cat.mass), F=mean(st == 2, cat.mass))
        # empirical debris mass distribution (for the 40 J/g catastrophic test per shell)
        self.deb_mass = torch.sort(cat.mass[st == 2]).values
        # share of collision cross-section that is the spacecraft body (not solar arrays)
        from .data import SPAN_ACTIVE, SPAN_DEAD
        self.body_frac = dict(A=1 / SPAN_ACTIVE ** 2, D=1 / SPAN_DEAD ** 2)
        lo, hi = RE + SHELL_EDGES[:-1], RE + SHELL_EDGES[1:]
        self.V = 4 / 3 * math.pi * (hi ** 3 - lo ** 3)
        self.dh = SHELL_EDGES[1:] - SHELL_EDGES[:-1]

        # clustering factor kappa = V * int(rho^2 dV) / N^2 from the 2-D (alt x lat) grid
        rho_all = env.density.sum(0).view(env.n_alt, N_LAT)
        vol = env.vol.view(env.n_alt, N_LAT)
        cell_alt = 0.5 * (ALT_EDGES[:-1] + ALT_EDGES[1:])
        cs = (torch.bucketize(cell_alt, SHELL_EDGES, right=True) - 1).clamp(0, N_SHELL - 1)
        int_rho2 = torch.zeros(N_SHELL, dtype=DTYPE).index_add_(0, cs, (rho_all ** 2 * vol).sum(1))
        Ncell = torch.zeros(N_SHELL, dtype=DTYPE).index_add_(0, cs, (rho_all * vol).sum(1))
        Vcell = torch.zeros(N_SHELL, dtype=DTYPE).index_add_(0, cs, vol.sum(1))
        kappa = torch.where(Ncell > 10, int_rho2 * Vcell / Ncell.clamp(min=1) ** 2, torch.ones_like(Ncell))
        self.kappa = kappa.clamp(1.0, 50.0)

        # mean relative velocity per shell from orbital-plane geometry
        gen = torch.Generator().manual_seed(5)
        vrel = torch.zeros(N_SHELL, dtype=DTYPE)
        for s in range(N_SHELL):
            members = torch.nonzero(sh == s).squeeze(-1)
            if len(members) < 5:
                vrel[s] = 7.0 if s < 18 else 0.5
                continue
            pick = members[torch.randint(len(members), (min(3000, len(members)),), generator=gen)]
            v, _ = env.mean_relative_velocity(pick, samples=32)
            vrel[s] = v.mean()
        self.vrel = vrel

        # fragment spreading kernel (same band only)
        K = torch.zeros(N_SHELL, N_SHELL, dtype=DTYPE)
        for s in range(N_SHELL):
            wts = {0: 0.4, 1: 0.2, -1: 0.2, 2: 0.1, -2: 0.1} if SHELL_BAND[s] == 0 else {0: 0.6, 1: 0.2, -1: 0.2}
            for off, w in wts.items():
                t = s + off
                if 0 <= t < N_SHELL and SHELL_BAND[t] == SHELL_BAND[s]:
                    K[s, t] += w
            K[s] /= K[s].sum()
        self.kernel = K
        self.is_leo = (SHELL_BAND == 0).to(DTYPE)
        self.is_geo = (SHELL_BAND == 2)
        self.graveyard_shell = int(torch.nonzero(SHELL_BAND == 3)[0])

    # ------------------------------------------------------------------
    def decay_rate(self, bc, solar_flux):
        """Fraction per year moving one shell down (LEO only)."""
        mid = 0.5 * (SHELL_EDGES[:-1] + SHELL_EDGES[1:])
        rho = air_density(mid, solar_flux)
        adot = rho * bc * torch.sqrt(MU * (RE + mid)) * 1e3 * SEC_PER_YEAR   # km/yr
        return (adot / self.dh).clamp(max=4.0) * self.is_leo

    def run(self, p: SimParams, adr_logits: torch.Tensor | None = None, dt: float = 0.25, record: bool = True):
        y = int(p.years)
        steps = int(round(y / dt))
        A, D, F = self.A0.clone(), self.D0.clone(), self.F0.clone()
        d_cat, a_exp = p.catalog_min_cm, p.size_exponent
        f_L = (d_cat / p.lethal_cm) ** a_exp - 1.0
        S = F * f_L
        # share of S that defeats a shield / that sensors can track
        f_shield = max(0.0, (d_cat / max(p.shield_lethal_cm, 1e-3)) ** a_exp - 1.0) / max(f_L, 1e-9) \
            if p.shield_lethal_cm < d_cat else 0.0
        d_det = detection_threshold_cm(p)
        f_track = max(0.0, (d_cat / max(d_det, p.lethal_cm)) ** a_exp - 1.0) / max(f_L, 1e-9) if d_det < d_cat else 0.0

        eta_tab, _, _, _ = avoidance_table(p, self.R["A"])
        band = SHELL_BAND
        cam = p.cam_capable
        eta_D = eta_tab[band, 0] * cam
        eta_F = eta_tab[band, 1] * cam
        eta_S = eta_tab[band, 2] * cam
        # untracked share of catalogue objects that the sensor network recovers
        known = 0.88 + 0.12 * p.sensor_upgrade
        eta_D, eta_F = eta_D * known, eta_F * known

        yr = SEC_PER_YEAR
        kv = self.kappa * self.vrel * yr / self.V            # per-pair rate factor
        sig = lambda r1, r2: math.pi * (r1 + r2) ** 2
        sAA, sAD, sAF = sig(self.R["A"], self.R["A"]), sig(self.R["A"], self.R["D"]), sig(self.R["A"], self.R["F"])
        sDD, sDF = sig(self.R["D"], self.R["D"]), sig(self.R["D"], self.R["F"])
        sAS = math.pi * self.R["A"] ** 2 * p.critical_area
        mA, mD, mF = self.m["A"], self.m["D"], self.m["F"]
        lc_cat = d_cat / 100.0
        lc_L = p.lethal_cm / 100.0

        def sbm(M):           # (fragments >= catalogue size, lethal sub-catalogue fragments)
            nF = 0.1 * M ** 0.75 * lc_cat ** -1.71
            nS = 0.1 * M ** 0.75 * (lc_L ** -1.71 - lc_cat ** -1.71)
            return nF, nS

        v = self.vrel
        # D-F: fraction of fragments heavy enough to be catastrophic (EMR > 40 J/g), from the CSV masses
        m_star = 80.0 * mD * 1000 / (v * 1000) ** 2            # kg
        pos = torch.searchsorted(self.deb_mass, m_star)
        n_deb = len(self.deb_mass)
        csum = torch.cat([torch.zeros(1, dtype=DTYPE), torch.cumsum(self.deb_mass, 0)])
        cat_DF = (n_deb - pos).to(DTYPE) / n_deb
        m_hi = (csum[-1] - csum[pos]) / (n_deb - pos).clamp(min=1)
        m_lo = csum[pos] / pos.clamp(min=1)
        yld = p.breakup_yield
        bD, bA = self.body_frac["D"], self.body_frac["A"]
        nF_c, nS_c = sbm(mD + m_hi)
        nF_n, nS_n = sbm(m_lo * v ** 2)
        nF_DF = yld * (cat_DF * bD * nF_c + (1 - cat_DF * bD) * nF_n)
        nS_DF = yld * (cat_DF * bD * nS_c + (1 - cat_DF * bD) * nS_n)
        cat_DF = cat_DF * bD                                   # share of D-F hits that destroy the dead object
        nF_AX, nS_AX = [yld * bA * x for x in sbm(torch.full_like(v, mA + mD))]
        nF_AF, nS_AF = [yld * bA * x for x in sbm(torch.full_like(v, mA + mF))]
        nF_DD, nS_DD = [yld * x for x in sbm(torch.full_like(v, 2 * mD))]   # c_DD already counts body hits only

        dec_D = self.decay_rate(BC["D"], p.solar_flux)
        dec_F = self.decay_rate(BC["F"], p.solar_flux)
        dec_S = self.decay_rate(BC["S"], p.solar_flux)

        launch = p.launch_multiplier * self.A0 / LIFESPAN_YEARS
        pmd = p.pmd_compliance
        shield = p.shield_fraction
        nudge = p.laser_nudge * self.is_leo
        R_adr = float(p.adr_per_year)

        hist = dict(A=[], D=[], F=[], S=[], lost=[], lost_cat=[], lost_small=[], catastrophic=[], removed=[])
        cum_lost = torch.zeros((), dtype=DTYPE)
        cum_removed = torch.zeros((), dtype=DTYPE)

        def shift_down(X, rate):
            out = X * (1 - (rate * dt).clamp(max=1.0))
            moved = X * (rate * dt).clamp(max=1.0)
            return out + torch.cat([moved[1:], moved[:1] * 0])    # shell 0 re-enters

        for k in range(steps):
            # ---------------- collisions (rates per year) ----------------
            c_AA = 0.5 * kv * sAA * A * A * 0.01
            c_AD = kv * sAD * A * D * (1 - eta_D)
            c_AF = kv * sAF * A * F * (1 - eta_F)
            S_eff = S * ((1 - shield) + shield * f_shield)
            S_eff = S_eff * (1 - f_track * eta_S)
            c_AS = kv * sAS * A * S_eff
            c_DD = 0.5 * kv * sDD * D * D * bD
            c_DF = kv * sDF * D * F

            newF = self.kernel.T @ (c_AD * nF_AX + c_AF * nF_AF + c_DD * nF_DD + c_DF * nF_DF + c_AA * nF_AX)
            newS = self.kernel.T @ (c_AD * nS_AX + c_AF * nS_AF + c_DD * nS_DD + c_DF * nS_DF + c_AA * nS_AX)
            lost_cat = c_AD + c_AF + 2 * c_AA
            lost_small = c_AS

            # ---------------- ADR ----------------------------------------
            if R_adr > 0:
                if adr_logits is not None:
                    w = torch.softmax(adr_logits, 0)
                else:
                    w = D / D.sum().clamp(min=1e-9)
                rem = R_adr * w * D / (D + 5.0)
            else:
                rem = torch.zeros_like(D)

            retire = A / LIFESPAN_YEARS
            fail = A * FAILURE_RATE
            A_new = A + dt * (launch - retire - fail - lost_cat - lost_small)
            D_ab = retire * (1 - pmd) + fail + lost_small
            D_new = D + dt * (D_ab - c_AD - 2 * c_DD - c_DF * cat_DF - rem)
            # GEO retirees that comply go to the graveyard shell as dead objects
            gy = (retire * pmd * self.is_geo.to(DTYPE)).sum()
            D_new = D_new + dt * gy * torch.nn.functional.one_hot(torch.tensor(self.graveyard_shell), N_SHELL).to(DTYPE)
            F_new = F + dt * (newF - c_AF - nudge / 3 * F)
            S_new = S + dt * (newS - nudge * S)
            A = A_new.clamp(min=0)
            D = shift_down(D_new.clamp(min=0), dec_D)
            F = shift_down(F_new.clamp(min=0), dec_F)
            S = shift_down(S_new.clamp(min=0), dec_S)

            lost = (lost_cat + lost_small).sum() * dt
            cum_lost = cum_lost + lost
            cum_removed = cum_removed + rem.sum() * dt
            if record and (k + 1) % int(round(1 / dt)) == 0:
                hist["A"].append(A.detach().clone())
                hist["D"].append(D.detach().clone())
                hist["F"].append(F.detach().clone())
                hist["S"].append(S.detach().clone())
                hist["lost"].append(float(lost / dt))
                hist["lost_cat"].append(float(lost_cat.sum()))
                hist["lost_small"].append(float(lost_small.sum()))
                hist["catastrophic"].append(float((c_AD + c_AF + c_DD + c_DF * cat_DF + c_AA).sum()))
                hist["removed"].append(float(rem.sum()))
        return dict(cum_lost=cum_lost, cum_removed=cum_removed, final=dict(A=A, D=D, F=F, S=S), hist=hist)

    # ------------------------------------------------------------------
    def optimise_adr(self, p: SimParams, iters: int = 18, lr: float = 0.5, warm: torch.Tensor | None = None):
        """Gradient-based choice of where to remove dead objects (autograd through the model).

        The loss is the cumulative number of active satellites destroyed; its
        gradient w.r.t. the allocation logits flows back through every
        collision, fragmentation and decay step of the multi-decade simulation.
        """
        init = warm if warm is not None else torch.log(self.D0 / self.D0.sum() + 1e-6)
        logits = init.clone().requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=lr)
        trace = []
        for _ in range(iters if warm is None else max(6, iters // 3)):
            opt.zero_grad()
            out = self.run(p, adr_logits=logits, dt=1.0, record=False)
            F_end = out["final"]["F"].sum() + 0.1 * out["final"]["S"].sum()
            loss = out["cum_lost"] + 1e-4 * F_end
            loss.backward()
            opt.step()
            trace.append(out["cum_lost"].item())
        return logits.detach(), trace


def _band_series(hist, key):
    stack = torch.stack(hist[key])                      # (years, shells)
    return {name: stack[:, SHELL_BAND == b].sum(1).tolist() for b, name in enumerate(["LEO", "MEO", "GEO", "GRAVEYARD"])}


def project(model: ShellModel, p: SimParams, warm=None):
    """Run baseline and solution scenarios and package for the UI."""
    base = model.run(p.baseline())
    logits, trace = (None, [])
    if p.adr_optimised and p.adr_per_year > 0:
        logits, trace = model.optimise_adr(p, warm=warm)
    sol = model.run(p, adr_logits=logits)
    uniform = model.run(p) if logits is not None else None

    def pack(o):
        h = o["hist"]
        return dict(
            years=list(range(1, len(h["lost"]) + 1)),
            lost_per_year=h["lost"], lost_catalogue=h["lost_cat"], lost_small=h["lost_small"],
            catastrophic_per_year=h["catastrophic"], removed_per_year=h["removed"],
            cumulative_lost=float(o["cum_lost"]),
            active=_band_series(h, "A"), dead=_band_series(h, "D"),
            fragments=_band_series(h, "F"), small_fragments=_band_series(h, "S"),
        )

    alloc = None
    if logits is not None:
        w = torch.softmax(logits, 0)
        alloc = dict(shell_lo=SHELL_EDGES[:-1].tolist(), shell_hi=SHELL_EDGES[1:].tolist(),
                     share=w.tolist(), loss_trace=trace,
                     cumulative_lost_uniform=float(uniform["cum_lost"]))
    init = dict(shell_lo=SHELL_EDGES[:-1].tolist(), shell_hi=SHELL_EDGES[1:].tolist(),
                A=model.A0.tolist(), D=model.D0.tolist(), F=model.F0.tolist(),
                kappa=model.kappa.tolist(), vrel=model.vrel.tolist())
    return dict(baseline=pack(base), solution=pack(sol), adr_allocation=alloc, shells=init,
                _logits=logits)
