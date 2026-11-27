"""
Batched orbit propagation in PyTorch.

Two propagators are provided:

* ``AnalyticPropagator`` – Kepler + secular J2 + linearised drag decay.  Fully
  vectorised; propagates all 500,000 catalogue objects in a few milliseconds.
  Used for conjunction screening and for the browser (the same maths runs in
  the GPU vertex shader of the Three.js viewer).

* ``rk4_propagate`` – Cowell integration of the full equations of motion
  (two-body + J2 + drag with a co-rotating atmosphere).  Used for Monte-Carlo
  uncertainty clouds and to validate the analytic model.

Frames / units
--------------
ECI (Earth-centred inertial), z = Earth's spin axis.  km, s, rad.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

DTYPE = torch.float64

MU = 398600.4418          # km^3/s^2
RE = 6378.137             # km
J2 = 1.08262668e-3
OMEGA_EARTH = 7.2921159e-5  # rad/s
SEC_PER_YEAR = 365.25 * 86400.0
GEO_RADIUS = 42164.17      # km

# ---------------------------------------------------------------------------
# Atmosphere (Vallado, "Fundamentals of Astrodynamics", exponential model)
# base altitude [km], base density [kg/m^3], scale height [km]
# ---------------------------------------------------------------------------
_ATM = torch.tensor([
    [100, 5.297e-7, 5.877], [110, 9.661e-8, 7.263], [120, 2.438e-8, 9.473],
    [130, 8.484e-9, 12.636], [140, 3.845e-9, 16.149], [150, 2.070e-9, 22.523],
    [180, 5.464e-10, 29.740], [200, 2.789e-10, 37.105], [250, 7.248e-11, 45.546],
    [300, 2.418e-11, 53.628], [350, 9.518e-12, 53.298], [400, 3.725e-12, 58.515],
    [450, 1.585e-12, 60.828], [500, 6.967e-13, 63.822], [600, 1.454e-13, 71.835],
    [700, 3.614e-14, 88.667], [800, 1.170e-14, 124.64], [900, 5.245e-15, 181.05],
    [1000, 3.019e-15, 268.00],
], dtype=DTYPE)


def air_density(h_km: torch.Tensor, solar_flux: float = 150.0) -> torch.Tensor:
    """Exponential atmosphere with a simple solar-activity scaling.

    The thermosphere density response to F10.7 grows with altitude; we use
    rho * (F/150)^k with k rising from 0.5 at 200 km to 2 at 800+ km.
    """
    h = h_km.clamp(min=100.0)
    base = _ATM.to(h.device)
    idx = torch.bucketize(h, base[:, 0], right=True) - 1
    idx = idx.clamp(0, base.shape[0] - 1)
    h0, rho0, H = base[idx, 0], base[idx, 1], base[idx, 2]
    rho = rho0 * torch.exp(-(h - h0) / H)
    k = (0.5 + 1.5 * ((h - 200.0) / 600.0).clamp(0, 1))
    rho = rho * (solar_flux / 150.0) ** k
    return torch.where(h_km > 2500.0, torch.zeros_like(rho), rho)


# ---------------------------------------------------------------------------
# Anomaly conversions
# ---------------------------------------------------------------------------
def solve_kepler(M: torch.Tensor, e: torch.Tensor, iters: int = 10) -> torch.Tensor:
    """Eccentric anomaly from mean anomaly (Newton-Raphson, vectorised)."""
    M = torch.remainder(M, 2 * math.pi)
    E = torch.where(e < 0.8, M + e * torch.sin(M), torch.full_like(M, math.pi))
    for _ in range(iters):
        f = E - e * torch.sin(E) - M
        fp = 1 - e * torch.cos(E)
        E = E - f / fp
    return E


def true_to_mean(nu: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    E = 2 * torch.atan2(torch.sqrt(1 - e) * torch.sin(nu / 2), torch.sqrt(1 + e) * torch.cos(nu / 2))
    return E - e * torch.sin(E)


def ecc_to_true(E: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    return 2 * torch.atan2(torch.sqrt(1 + e) * torch.sin(E / 2), torch.sqrt(1 - e) * torch.cos(E / 2))


# ---------------------------------------------------------------------------
# Orbital elements container
# ---------------------------------------------------------------------------
@dataclass
class Elements:
    a: torch.Tensor      # semi-major axis [km]
    e: torch.Tensor      # eccentricity
    i: torch.Tensor      # inclination [rad]
    raan: torch.Tensor   # right ascension of ascending node [rad]
    argp: torch.Tensor   # argument of perigee [rad]
    M0: torch.Tensor     # mean anomaly at epoch [rad]
    bc: torch.Tensor     # ballistic coefficient Cd*A/m [m^2/kg]

    def index(self, idx) -> "Elements":
        return Elements(*(getattr(self, f)[idx] for f in ("a", "e", "i", "raan", "argp", "M0", "bc")))

    def __len__(self):
        return self.a.shape[0]

    @property
    def mean_motion(self):
        return torch.sqrt(MU / self.a ** 3)

    @property
    def period_s(self):
        return 2 * math.pi / self.mean_motion

    @property
    def perigee_alt(self):
        return self.a * (1 - self.e) - RE

    @property
    def apogee_alt(self):
        return self.a * (1 + self.e) - RE


def perifocal_to_eci(x_p, y_p, raan, argp, inc):
    """Rotate perifocal (x towards perigee) coordinates to ECI. Broadcasts."""
    cO, sO = torch.cos(raan), torch.sin(raan)
    cw, sw = torch.cos(argp), torch.sin(argp)
    ci, si = torch.cos(inc), torch.sin(inc)
    Px = cO * cw - sO * sw * ci
    Py = sO * cw + cO * sw * ci
    Pz = sw * si
    Qx = -cO * sw - sO * cw * ci
    Qy = -sO * sw + cO * cw * ci
    Qz = cw * si
    x = x_p * Px + y_p * Qx
    y = x_p * Py + y_p * Qy
    z = x_p * Pz + y_p * Qz
    return torch.stack([x, y, z], dim=-1)


class AnalyticPropagator:
    """Kepler + secular J2 + drag-decay propagator for many objects at once."""

    def __init__(self, el: Elements, use_j2: bool = True, use_drag: bool = True, solar_flux: float = 150.0):
        self.el = el
        a, e, i = el.a, el.e, el.i
        n = torch.sqrt(MU / a ** 3)
        p = a * (1 - e ** 2)
        if use_j2:
            k = 1.5 * J2 * (RE / p) ** 2 * n
            self.raan_dot = -k * torch.cos(i)
            self.argp_dot = k * (2 - 2.5 * torch.sin(i) ** 2)
            self.M_dot = n + k * torch.sqrt(1 - e ** 2) * (1 - 1.5 * torch.sin(i) ** 2)
        else:
            self.raan_dot = torch.zeros_like(a)
            self.argp_dot = torch.zeros_like(a)
            self.M_dot = n
        self.n = n
        if use_drag:
            # da/dt = -rho * B * sqrt(mu*a)   (rho at mean altitude, near-circular)
            rho = air_density(a - RE, solar_flux)
            self.a_dot = -rho * el.bc * torch.sqrt(MU * a) * 1e3   # km/s
        else:
            self.a_dot = torch.zeros_like(a)

    def state(self, t: torch.Tensor | float, idx=None, compute_dtype=None, kepler_iters: int = 10):
        """Position & velocity at time(s) t [s since epoch].

        ``t`` broadcasts against the element arrays, e.g. t of shape (T, 1)
        with N objects returns (T, N, 3).  Angles are always accumulated in
        float64; ``compute_dtype=torch.float32`` runs the heavy trigonometry in
        single precision (~1 m error) for fast coarse screening.
        """
        el = self.el if idx is None else self.el.index(idx)
        g = (lambda x: x) if idx is None else (lambda x: x[idx])
        t = torch.as_tensor(t, dtype=el.a.dtype, device=el.a.device)
        a_dot, n = g(self.a_dot), g(self.n)
        a = (el.a + a_dot * t).clamp(min=RE + 80)
        M = el.M0 + g(self.M_dot) * t - 0.75 * (n / el.a) * a_dot * t ** 2
        raan = el.raan + g(self.raan_dot) * t
        argp = el.argp + g(self.argp_dot) * t
        e = el.e
        inc = el.i
        if compute_dtype is not None and compute_dtype != M.dtype:
            M = torch.remainder(M, 2 * math.pi).to(compute_dtype)
            raan = torch.remainder(raan, 2 * math.pi).to(compute_dtype)
            argp = torch.remainder(argp, 2 * math.pi).to(compute_dtype)
            a, e, inc = a.to(compute_dtype), e.to(compute_dtype), inc.to(compute_dtype)
        E = solve_kepler(M, e * torch.ones_like(M), iters=kepler_iters)
        cE, sE = torch.cos(E), torch.sin(E)
        sq = torch.sqrt(1 - e ** 2)
        r = a * (1 - e * cE)
        x_p = a * (cE - e)
        y_p = a * sq * sE
        vfac = torch.sqrt(MU * a) / r
        vx_p = -vfac * sE
        vy_p = vfac * sq * cE
        pos = perifocal_to_eci(x_p, y_p, raan, argp, inc)
        vel = perifocal_to_eci(vx_p, vy_p, raan, argp, inc)
        return pos, vel


# ---------------------------------------------------------------------------
# Cartesian <-> elements and full-force numerical integration
# ---------------------------------------------------------------------------
def elements_to_state(el: Elements):
    prop = AnalyticPropagator(el, use_j2=False, use_drag=False)
    return prop.state(0.0)


def acceleration(r, v, bc, use_j2=True, use_drag=True, solar_flux=150.0):
    rn = torch.linalg.norm(r, dim=-1, keepdim=True)
    acc = -MU * r / rn ** 3
    if use_j2:
        z2 = (r[..., 2:3] / rn) ** 2
        f = 1.5 * J2 * MU * RE ** 2 / rn ** 5
        j2 = torch.cat([r[..., 0:1] * (5 * z2 - 1), r[..., 1:2] * (5 * z2 - 1), r[..., 2:3] * (5 * z2 - 3)], dim=-1)
        acc = acc + f * j2
    if use_drag:
        h = rn.squeeze(-1) - RE
        rho = air_density(h, solar_flux)
        w = torch.tensor([0.0, 0.0, OMEGA_EARTH], dtype=r.dtype, device=r.device)
        v_rel = v - torch.cross(w.expand_as(r), r, dim=-1)
        vr = torch.linalg.norm(v_rel, dim=-1, keepdim=True)
        acc = acc - 0.5e3 * (rho * bc).unsqueeze(-1) * vr * v_rel
    return acc


def _fast_accel(bc, use_j2, use_drag, solar_flux, h_ref):
    """Acceleration closure with the density linearised as a local exponential
    around h_ref (valid for the near-circular orbits integrated here)."""
    if use_drag and h_ref < 2500.0:
        hr = torch.tensor([h_ref, h_ref + 10.0], dtype=DTYPE)
        rho = air_density(hr, solar_flux)
        rho0 = float(rho[0])
        H = 10.0 / max(1e-6, math.log(float(rho[0]) / max(float(rho[1]), 1e-30)))
        k_drag = (0.5e3 * rho0 * bc)[:, None]
    else:
        use_drag = False
    c_j2 = 1.5 * J2 * MU * RE ** 2

    def f(r, v):
        r2 = (r * r).sum(-1, keepdim=True)
        rn = torch.sqrt(r2)
        inv3 = 1.0 / (r2 * rn)
        acc = -MU * inv3 * r
        if use_j2:
            z2 = r[:, 2:3] * r[:, 2:3] / r2
            fac = c_j2 * inv3 / r2
            acc = acc + fac * r * (5 * z2 - 1)
            acc[:, 2:3] -= 2 * fac * r[:, 2:3]
        if use_drag:
            vr = v.clone()
            vr[:, 0] += OMEGA_EARTH * r[:, 1]
            vr[:, 1] -= OMEGA_EARTH * r[:, 0]
            sp = torch.sqrt((vr * vr).sum(-1, keepdim=True))
            dens = torch.exp(-(rn - RE - h_ref) / H)
            acc = acc - k_drag * dens * sp * vr
        return acc
    return f


def rk4_propagate(r0, v0, bc, t_out, dt=30.0, use_j2=True, use_drag=True, solar_flux=150.0, drag_scale=None):
    """Integrate many states with fixed-step RK4 and return positions at t_out.

    r0, v0 : (K, 3) ; bc : (K,) ; t_out : 1-D increasing tensor of times [s].
    drag_scale : optional (K,) multiplicative factor on drag (for uncertainty sampling).
    Returns (len(t_out), K, 3) positions and velocities.
    """
    bc_eff = bc if drag_scale is None else bc * drag_scale
    t_out = torch.as_tensor(t_out, dtype=r0.dtype)
    out_r, out_v = [], []
    r, v, t = r0.clone(), v0.clone(), 0.0
    h_ref = float(torch.linalg.norm(r0[0])) - RE
    f = _fast_accel(bc_eff, use_j2, use_drag, solar_flux, h_ref)
    for t_target in t_out.tolist():
        while t < t_target - 1e-9:
            h = min(dt, t_target - t)
            k1v = f(r, v); k1r = v
            k2v = f(r + 0.5 * h * k1r, v + 0.5 * h * k1v); k2r = v + 0.5 * h * k1v
            k3v = f(r + 0.5 * h * k2r, v + 0.5 * h * k2v); k3r = v + 0.5 * h * k2v
            k4v = f(r + h * k3r, v + h * k3v); k4r = v + h * k3v
            r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
            v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
            t += h
        out_r.append(r.clone())
        out_v.append(v.clone())
    return torch.stack(out_r), torch.stack(out_v)


def rtn_basis(r, v):
    """Radial / Transverse (along-track) / Normal unit vectors. Shapes (...,3)."""
    R = r / torch.linalg.norm(r, dim=-1, keepdim=True)
    h = torch.cross(r, v, dim=-1)
    N = h / torch.linalg.norm(h, dim=-1, keepdim=True)
    T = torch.cross(N, R, dim=-1)
    return R, T, N


def latitude(r):
    return torch.asin((r[..., 2] / torch.linalg.norm(r, dim=-1)).clamp(-1, 1))
