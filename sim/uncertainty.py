"""
Position-uncertainty models.

1. An analytic covariance-growth model in the RTN frame (radial, along-track,
   cross-track) used for every object during conjunction screening.
2. A Monte-Carlo cloud: perturbed copies of one object are integrated with the
   full force model (RK4, J2, drag with uncertain density) so the user can see
   the uncertainty stretch along the orbit over time.

Both depend on the tracking parameters (epoch error, growth rate, drag
uncertainty) and on the 'sensor network' solution lever.
"""
from __future__ import annotations

import math

import torch

from .config import SimParams
from .orbits import DTYPE, MU, RE, AnalyticPropagator, Elements, rk4_propagate, rtn_basis

# relative scale of epoch error and growth rate by band (LEO, MEO, GEO, GRAVEYARD)
BAND_SIGMA0_SCALE = torch.tensor([1.0, 2.5, 6.0, 8.0], dtype=DTYPE)
BAND_GROWTH_SCALE = torch.tensor([1.0, 0.7, 0.6, 0.8], dtype=DTYPE)
# small fragments are harder to track (fewer photons / radar returns, higher A/m)
SIZE_SIGMA_SCALE = torch.tensor([2.5, 1.3, 1.0], dtype=DTYPE)


def sensor_factor(p: SimParams) -> float:
    """Space-based sensor picket network shrinks errors by up to 75%."""
    return 1.0 - 0.75 * p.sensor_upgrade


def detection_threshold_cm(p: SimParams) -> float:
    """Smallest trackable fragment. Today's catalogue ~4 cm; full network -> 1 cm."""
    return p.catalog_min_cm - (p.catalog_min_cm - 1.0) * p.sensor_upgrade


def is_known(tracked: torch.Tensor, idx: torch.Tensor, p: SimParams) -> torch.Tensor:
    """Objects visible to operators: tracked ones, plus lost objects recovered by
    the new sensor network (deterministic pseudo-random subset of size u)."""
    h = ((idx.to(torch.int64) * 2654435761) % 1000).to(DTYPE) / 1000.0
    return tracked | (h < p.sensor_upgrade)


def sigma_rtn(el: Elements, band, size, t_s, p: SimParams, a_dot=None):
    """1-sigma RTN position errors [km] at time t_s [s] after the last update.

    sigma_T^2 = s0^2 + (g t)^2 + (0.75 n |a_dot| f t^2)^2   (along-track)
    sigma_R^2 = (0.4 s0)^2 + (0.1 g t)^2 + (f |a_dot| t)^2  (radial)
    sigma_N^2 = (0.4 s0)^2 + (0.05 g t)^2                   (cross-track)
    """
    sf = sensor_factor(p)
    s0 = p.sigma_pos0_m / 1000.0 * BAND_SIGMA0_SCALE[band] * SIZE_SIGMA_SCALE[size] * sf
    g = p.sigma_growth_m_day / 1000.0 * BAND_GROWTH_SCALE[band] * SIZE_SIGMA_SCALE[size] * sf
    t = torch.as_tensor(t_s, dtype=DTYPE)
    td = t / 86400.0
    n = torch.sqrt(MU / el.a ** 3)
    if a_dot is None:
        a_dot = torch.zeros_like(el.a)
    drag_T = 0.75 * n * a_dot.abs() * p.drag_uncertainty * t ** 2
    drag_R = a_dot.abs() * p.drag_uncertainty * t
    sT = torch.sqrt(s0 ** 2 + (g * td) ** 2 + drag_T ** 2)
    sR = torch.sqrt((0.4 * s0) ** 2 + (0.1 * g * td) ** 2 + drag_R ** 2)
    sN = torch.sqrt((0.4 * s0) ** 2 + (0.05 * g * td) ** 2)
    return sR, sT, sN


def covariance_eci(r, v, sR, sT, sN):
    """Build ECI covariance matrices (...,3,3) from RTN sigmas."""
    R, T, N = rtn_basis(r, v)
    B = torch.stack([R, T, N], dim=-1)          # columns = RTN axes
    D = torch.diag_embed(torch.stack([sR, sT, sN], dim=-1) ** 2)
    return B @ D @ B.transpose(-1, -2)


def state_jacobian(el1: Elements) -> torch.Tensor:
    """6x6 Jacobian of the ECI state w.r.t. (a, e, i, RAAN, argp, M) via PyTorch autograd."""
    x0 = torch.stack([el1.a[0], el1.e[0].clamp(min=1e-6), el1.i[0], el1.raan[0], el1.argp[0], el1.M0[0]])

    def f(x):
        el = Elements(x[0:1], x[1:2], x[2:3], x[3:4], x[4:5], x[5:6], el1.bc)
        r, v = AnalyticPropagator(el, use_j2=False, use_drag=False).state(0.0)
        return torch.cat([r[0], v[0]])

    return torch.autograd.functional.jacobian(f, x0)


def monte_carlo_cloud(el1: Elements, band: int, size: int, p: SimParams, n_times: int = 5,
                      integrator: str = "analytic"):
    """Propagate perturbed copies of one object and summarise the spread.

    Returns a JSON-friendly dict with particle positions (ECI km), the nominal
    trajectory, empirical RTN sigmas and 3-sigma ellipsoid axes per time.
    """
    K = int(p.mc_samples)
    horizon = p.horizon_hours * 3600.0
    t_out = torch.linspace(0, horizon, n_times, dtype=DTYPE)
    prop = AnalyticPropagator(el1, use_j2=False, use_drag=False)
    r0, v0 = prop.state(0.0)                     # (1,3)
    n = math.sqrt(MU / float(el1.a[0]) ** 3)
    period = 2 * math.pi / n
    dt = max(20.0, min(300.0, period / 160))

    sf = sensor_factor(p)
    bs0 = float(BAND_SIGMA0_SCALE[band] * SIZE_SIGMA_SCALE[size])
    bg = float(BAND_GROWTH_SCALE[band] * SIZE_SIGMA_SCALE[size])
    s0 = p.sigma_pos0_m / 1000.0 * bs0 * sf
    g = p.sigma_growth_m_day / 1000.0 * bg * sf
    gen = torch.Generator().manual_seed(1234)
    R, T, N = rtn_basis(r0, v0)
    eR = torch.randn(K, 1, generator=gen, dtype=DTYPE) * 0.4 * s0
    eT = torch.randn(K, 1, generator=gen, dtype=DTYPE) * s0
    eN = torch.randn(K, 1, generator=gen, dtype=DTYPE) * 0.4 * s0
    dr = eR * R + eT * T + eN * N
    # Orbit determination fixes the orbital energy far better than the radial
    # position: correlate dv_T with dr_R so that da = 2 dr_R + 2 dv_T / n only
    # carries the 'free' part that produces the specified along-track growth.
    svT = g / 86400.0 / 3.0                      # along-track drift = 3 * dv_free * t
    dv_free = torch.randn(K, 1, generator=gen, dtype=DTYPE) * svT
    dvT = dv_free - n * eR
    dvR = torch.randn(K, 1, generator=gen, dtype=DTYPE) * 0.3 * svT - 0.0 * eT
    dvN = torch.randn(K, 1, generator=gen, dtype=DTYPE) * 0.4 * s0 * n
    dv = dvR * R + dvT * T + dvN * N
    bc = el1.bc.expand(K + 1).clone()
    drag_scale = torch.exp(torch.randn(K + 1, generator=gen, dtype=DTYPE) * p.drag_uncertainty)
    drag_scale[0] = 1.0
    dX = torch.cat([torch.zeros(1, 6, dtype=DTYPE), torch.cat([dr, dv], -1)])   # (K+1, 6)

    if integrator == "rk4":
        pos, vel = rk4_propagate(r0 + dX[:, :3], v0 + dX[:, 3:], bc, t_out, dt=dt, use_j2=p.use_j2,
                                 use_drag=p.use_drag, solar_flux=p.solar_flux, drag_scale=drag_scale)
    else:
        # Map Cartesian errors into orbital-element errors with the autograd Jacobian
        # d(r,v)/d(a,e,i,RAAN,argp,M), then propagate every particle analytically.
        J = state_jacobian(el1)
        d_el = dX @ torch.linalg.pinv(J).T                     # (K+1, 6)
        base = torch.stack([el1.a[0], el1.e[0].clamp(min=1e-6), el1.i[0], el1.raan[0], el1.argp[0], el1.M0[0]])
        x = base[None] + d_el
        e = x[:, 1]
        neg = e < 0
        argp = torch.where(neg, x[:, 4] + math.pi, x[:, 4])
        M = torch.where(neg, x[:, 5] - math.pi, x[:, 5])
        els = Elements(x[:, 0], e.abs(), x[:, 2], x[:, 3], argp, M, bc * drag_scale)
        prop = AnalyticPropagator(els, use_j2=p.use_j2, use_drag=p.use_drag, solar_flux=p.solar_flux)
        pos, vel = prop.state(t_out[:, None])                 # (T, K+1, 3)

    snapshots = []
    for k in range(n_times):
        nom_r, nom_v = pos[k, 0:1], vel[k, 0:1]
        cloud = pos[k, 1:]
        Rk, Tk, Nk = rtn_basis(nom_r, nom_v)
        d = cloud - nom_r
        rtn = torch.stack([(d * Rk).sum(-1), (d * Tk).sum(-1), (d * Nk).sum(-1)], dim=-1)
        cov = torch.cov(d.T)
        evals, evecs = torch.linalg.eigh(cov)
        show = cloud[: min(K, 500)]
        snapshots.append(dict(
            t_h=float(t_out[k] / 3600),
            nominal=nom_r[0].tolist(),
            particles=show.flatten().tolist(),
            sigma_rtn_km=rtn.std(0).tolist(),
            ellipsoid_axes=evecs.T.tolist(),                      # unit vectors (rows)
            ellipsoid_radii_km=(3 * evals.clamp(min=0).sqrt()).tolist(),  # 3-sigma
        ))

    # analytic model on a fine grid for the chart
    tt = torch.linspace(0, horizon, 60, dtype=DTYPE)
    a_dot = AnalyticPropagator(el1, use_drag=p.use_drag, solar_flux=p.solar_flux).a_dot
    sR, sT, sN = sigma_rtn(el1, torch.tensor([band]), torch.tensor([size]), tt[:, None], p, a_dot)
    return dict(
        snapshots=snapshots,
        analytic=dict(t_h=(tt / 3600).tolist(), sR=sR[:, 0].tolist(), sT=sT[:, 0].tolist(), sN=sN[:, 0].tolist()),
        samples=K,
        integrator=dict(method=("RK4 Cowell integration" if integrator == "rk4" else
                                "autograd Jacobian mapping + Kepler/J2/drag propagation"),
                        step_s=dt if integrator == "rk4" else None,
                        forces=["two-body"] + (["J2"] if p.use_j2 else []) + (["drag"] if p.use_drag else [])),
    )
