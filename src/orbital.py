"""Shared orbital mechanics, physical assumptions and data loading for the LEO pipeline.

Every assumption that is not in the dataset lives here, so it can be changed in one place.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUT = ROOT / "outputs"
for _d in (DATA, MODELS, OUT):
    _d.mkdir(exist_ok=True)

# ---------------------------------------------------------------- constants
MU = 398600.4418          # km^3/s^2
RE = 6378.137             # km
J2 = 1.08263e-3
G0 = 9.80665              # m/s^2
CURRENT_YEAR = 2199       # 99 AR
LEO_MIN, LEO_MAX = 160.0, 2000.0

# ------------------------------------------------------- tracking uncertainty
# 1-sigma position uncertainty (km). Untracked objects only have a stale orbit,
# which is the PDF's "plan for uncertainty".
SIGMA_KM = {"active": 0.05, "dead": 0.3, "debris": 0.5, "untracked": 5.0}

# Collision probability thresholds. Today's practice (NASA CARA) acts at 1e-4, which on this
# catalogue catches only ~35% of the risk; the 2 h screen shows 1e-6 catches ~93%.
PC_LEGACY = 1e-4
PC_MANEUVER = 1e-6        # act above this
PC_TARGET = 1e-7          # residual risk after the manoeuvre

# ------------------------------------------------------------ power sources
# The dataset has no power column. Assumption for 99 AR: large platforms carry
# compact fusion reactors, everything else is solar-electric. Solar craft lose
# thrust in eclipse, modelled as a duty factor.
POWER = {
    #            W/kg  Isp(s) efficiency  duty
    "fusion": dict(w_per_kg=100.0, isp=5000.0, eta=0.70, duty=1.0),
    "solar":  dict(w_per_kg=15.0,  isp=2000.0, eta=0.60, duty=0.6),
}


def power_source(size_class):
    return np.where(np.asarray(size_class) == "large", "fusion", "solar")


def thrust_accel(power):
    """Continuous acceleration (m/s^2) available for a manoeuvre."""
    p = POWER[power]
    return 2 * p["eta"] * p["w_per_kg"] / (G0 * p["isp"]) * p["duty"]


def propellant_kg(mass_kg, dv_ms, power):
    return mass_kg * (1 - np.exp(-dv_ms / (G0 * POWER[power]["isp"])))


# ------------------------------------------------------------- object sizes
def hard_body_radius_m(mass_kg, status):
    """Characteristic radius from mass. Satellites include solar-array span."""
    mass_kg = np.asarray(mass_kg, float)
    is_debris = np.asarray(status) == "debris"
    rho = np.where(is_debris, 100.0, 300.0)          # effective bulk density kg/m^3
    r = 0.5 * (mass_kg / rho) ** (1 / 3)
    return np.where(is_debris, r, 2.0 * r)


def sigma_km(status, tracked):
    s = np.vectorize(SIGMA_KM.get)(np.asarray(status)).astype(float)
    return np.where(np.asarray(tracked), s, SIGMA_KM["untracked"])


# ------------------------------------------------------------ data loading
def load(leo_only=True):
    pkl = DATA / "satellites.pkl"
    if not pkl.exists():
        pd.read_excel(ROOT / "satellites.xlsx").to_pickle(pkl)
    df = pd.read_pickle(pkl)
    if leo_only:
        df = df[df.orbital_band == "LEO"]
        # drop fragments whose perigee is already inside the atmosphere (re-entering)
        e, nu = df.eccentricity, np.radians(df.true_anomaly_deg)
        a = (RE + df.altitude_km) * (1 + e * np.cos(nu)) / (1 - e**2)
        df = df[a * (1 - e) - RE > 100].reset_index(drop=True)
    return df


def elements(df, seed=42):
    """Classical elements (a, e, i, raan, argp, M0) in km / rad.

    altitude_km is read as the object's current altitude, so a follows from the
    orbit equation at the given true anomaly. The argument of perigee is not in
    the data; it is drawn uniformly with a fixed seed.
    """
    e = df.eccentricity.to_numpy(float)
    nu = np.radians(df.true_anomaly_deg.to_numpy(float))
    r = RE + df.altitude_km.to_numpy(float)
    a = r * (1 + e * np.cos(nu)) / (1 - e**2)
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    M0 = E - e * np.sin(E)
    argp = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(df))
    return dict(a=a, e=e, i=np.radians(df.inclination_deg.to_numpy(float)),
                raan=np.radians(df.raan_deg.to_numpy(float)), argp=argp, M0=M0)


def mean_motion(a):
    return np.sqrt(MU / a**3)


def propagate(el, t):
    """Two-body + J2 secular propagation. Returns ECI position and velocity (km, km/s)."""
    a, e, i = el["a"], el["e"], el["i"]
    n = mean_motion(a)
    p = a * (1 - e**2)
    k = 1.5 * J2 * (RE / p) ** 2 * n
    ci = np.cos(i)
    raan = el["raan"] - k * ci * t
    argp = el["argp"] + 0.5 * k * (5 * ci**2 - 1) * t
    M = el["M0"] + (n + 0.5 * k * np.sqrt(1 - e**2) * (3 * ci**2 - 1)) * t

    E = M.copy()
    for _ in range(8):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    cE, sE = np.cos(E), np.sin(E)
    sq = np.sqrt(1 - e**2)
    # perifocal position / velocity
    xp, yp = a * (cE - e), a * sq * sE
    rmag = a * (1 - e * cE)
    f = np.sqrt(MU * a) / rmag
    vxp, vyp = -f * sE, f * sq * cE

    cO, sO, cw, sw, si = np.cos(raan), np.sin(raan), np.cos(argp), np.sin(argp), np.sin(i)
    R11 = cO * cw - sO * sw * ci; R12 = -cO * sw - sO * cw * ci
    R21 = sO * cw + cO * sw * ci; R22 = -sO * sw + cO * cw * ci
    R31 = sw * si;                R32 = cw * si
    r = np.stack([R11 * xp + R12 * yp, R21 * xp + R22 * yp, R31 * xp + R32 * yp], -1)
    v = np.stack([R11 * vxp + R12 * vyp, R21 * vxp + R22 * vyp, R31 * vxp + R32 * vyp], -1)
    return r, v


def rv_to_elements(r, v, t):
    """Inverse of propagate for a state at time t (J2 drift ignored over the short window)."""
    h = np.cross(r, v)
    rn, vn = np.linalg.norm(r, axis=-1), np.linalg.norm(v, axis=-1)
    nvec = np.stack([-h[..., 1], h[..., 0], np.zeros_like(rn)], -1)
    evec = ((vn**2 - MU / rn)[..., None] * r - (r * v).sum(-1)[..., None] * v) / MU
    e = np.linalg.norm(evec, axis=-1)
    a = 1 / (2 / rn - vn**2 / MU)
    hn = np.linalg.norm(h, axis=-1)
    i = np.arccos(h[..., 2] / hn)
    # equatorial orbits: put the node on the x axis
    nvec = np.where((np.linalg.norm(nvec, axis=-1) < 1e-9)[..., None], [1.0, 0.0, 0.0], nvec)
    nhat = nvec / np.linalg.norm(nvec, axis=-1, keepdims=True)
    raan = np.arctan2(nhat[..., 1], nhat[..., 0]) % (2 * np.pi)
    # angles measured in-plane with atan2, so circular orbits stay well defined
    m = np.cross(h / hn[..., None], nhat)
    u = np.arctan2((r * m).sum(-1), (r * nhat).sum(-1))                  # argument of latitude
    circ = e < 1e-10
    argp = np.where(circ, 0.0, np.arctan2((evec * m).sum(-1), (evec * nhat).sum(-1)))
    nu = (u - argp) % (2 * np.pi)
    argp = argp % (2 * np.pi)
    E = 2 * np.arctan2(np.sqrt(1 - e) * np.sin(nu / 2), np.sqrt(1 + e) * np.cos(nu / 2))
    M = E - e * np.sin(E)
    return dict(a=a, e=e, i=i, raan=raan, argp=argp, M0=M - mean_motion(a) * t)


def rtn_frame(r, v):
    """Rows of the returned (...,3,3) matrix are the R, T, N unit vectors."""
    R = r / np.linalg.norm(r, axis=-1, keepdims=True)
    N = np.cross(r, v); N /= np.linalg.norm(N, axis=-1, keepdims=True)
    T = np.cross(N, R)
    return np.stack([R, T, N], -2)


# ------------------------------------------------------- collision physics
def collision_pc(miss_km, hbr_km, sig_km):
    """Isotropic 2-D Gaussian collision probability in the encounter plane."""
    s2 = sig_km**2
    return np.minimum(1.0, hbr_km**2 / (2 * s2) * np.exp(-miss_km**2 / (2 * s2)))


def safe_distance_km(hbr_km, sig_km, pc_target=PC_TARGET):
    """Miss distance at which Pc falls to pc_target."""
    arg = hbr_km**2 / (2 * sig_km**2 * pc_target)
    return sig_km * np.sqrt(2 * np.log(np.maximum(arg, 1.0)))


def breakup_fragments(mass_kg, lc_m=0.1):
    """NASA standard breakup model: fragments larger than lc for a catastrophic collision."""
    return 0.1 * np.asarray(mass_kg) ** 0.75 * lc_m ** -1.71


# Natural orbital lifetime (years) for an intact satellite, interpolated in log space
# from typical solar-mean values. Debris (higher area-to-mass) decays ~3x faster.
_LIFE_ALT = np.array([200, 300, 400, 500, 600, 700, 800, 900, 1000, 1200, 1500, 2000])
_LIFE_YR = np.array([0.01, 0.1, 1, 5, 25, 80, 200, 500, 1000, 2000, 5000, 10000])


def orbital_lifetime_yr(alt_km, status=None):
    life = np.exp(np.interp(alt_km, _LIFE_ALT, np.log(_LIFE_YR)))
    if status is not None:
        life = np.where(np.asarray(status) == "debris", life / 3, life)
    return life


# ----------------------------------------------------- spatial density field
ALT_EDGES = np.arange(150, 2051, 10.0)


def shell_density(df, el=None, samples=16, mask=None):
    """Time-averaged number density (objects/km^3) per 10 km altitude shell.

    Each object is spread over the radii it actually visits along its orbit.
    """
    el = el or elements(df)
    sel = np.ones(len(df), bool) if mask is None else np.asarray(mask)
    a, e = el["a"][sel], el["e"][sel]
    M = np.linspace(0, 2 * np.pi, samples, endpoint=False)[None, :]
    E = M.repeat(len(a), 0)
    for _ in range(8):
        E -= (E - e[:, None] * np.sin(E) - M) / (1 - e[:, None] * np.cos(E))
    alt = a[:, None] * (1 - e[:, None] * np.cos(E)) - RE
    counts, _ = np.histogram(alt.ravel(), ALT_EDGES)
    counts = counts / samples
    r0, r1 = RE + ALT_EDGES[:-1], RE + ALT_EDGES[1:]
    vol = 4 / 3 * np.pi * (r1**3 - r0**3)
    return counts / vol


def density_at(alt_km, dens):
    idx = np.clip(np.searchsorted(ALT_EDGES, alt_km) - 1, 0, len(dens) - 1)
    return dens[idx]
