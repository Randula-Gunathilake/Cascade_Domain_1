"""
Orbital Plasma-Beam Network: clearing every debris fragment in LEO.

Beam stations are planted in several altitude layers that span the whole of LEO
(no launch modelled).  Every LEO fragment in the catalogue is simulated, none are
sampled (190,000 in satellites.csv).  Each fragment is handled by the layer nearest
to its mean altitude; the layers are independent and run in parallel processes.

Each station carries
  * a LiDAR + camera head that detects untracked fragments, measures their size and
    shape (LiDAR point cloud) and classifies the material (image processing), giving
    a mass estimate that is shared with the whole network;
  * a pulsed plasma-ablation beam: the beam heats a spot on the fragment until a small
    plasma plume blows off; the recoil of that plume pushes the fragment.  The station
    fires only when the push points backwards along the fragment's motion, so every
    shot removes orbital speed.  When the perigee falls below ~200 km the atmosphere
    finishes the job and the fragment burns up.

The simulation is time-stepped and geometrically exact (PyTorch):
  every step propagates all stations and fragments (Kepler + J2), screens which
  fragments can come within LiDAR / beam range of a station during the step (a tube
  test around each station plane, then the exact closest approach of the linear
  relative motion inside the step), runs fire control (a station can serve several
  fragments per step, one after another; priority = share of the remaining job this
  pass can finish), applies the impulse, converts the new state back to orbital
  elements, and records every event for the 3-D playback.

Physics references (real-world seeds): laser ablation momentum coupling Cm of
20-100 uN/W measured in the lab (Phipps et al.), the L'ADROIT and ion-beam-shepherd
debris-removal studies, NASA breakup-model fragment sizes.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from .data import INTACT_BULK_DENSITY
from .orbits import DTYPE, MU, RE, AnalyticPropagator, Elements, true_to_mean

MATERIALS = [
    # name, density kg/m^3, prior share of fragments
    ("aluminium alloy", 2700.0, 0.55),
    ("composite (CFRP)", 1600.0, 0.25),
    ("insulation foil (MLI)", 250.0, 0.10),
    ("titanium / steel", 5500.0, 0.10),
    ("intact spacecraft", INTACT_BULK_DENSITY, 0.0),      # dead satellites (bulk density of a whole spacecraft)
]
INTACT = 4

# what each target is
KINDS = ["debris", "dead satellite", "added untracked debris"]
KIND_DEBRIS, KIND_DEAD, KIND_ADDED = 0, 1, 2

DEFAULTS = dict(
    # target population (all from satellites.csv, plus the added untracked debris)
    include_dead=1, untracked_multiple=1.0, untracked_mass_median_kg=2.0, untracked_mass_sigma=1.3, untracked_seed=11,
    # share of the targets actually simulated (1 = all). A random sample of every group; each simulated object
    # stands for 1/share real ones and station time is scaled to match, so the percentages stay valid.
    target_share=1.0,
    # network
    layers=9, stations_total=540, allocation="debris", inclination_deg=82.0, phasing=1,
    beam_power_kw=250.0, coupling_uN_per_W=60.0, beam_range_km=200.0, divergence_urad=0.3,
    slew_s=4.0, min_dwell_s=2.0, retro_min=0.3, fire_rounds=3,
    lidar_range_km=250.0, lidar_size_sigma=0.08, classify_accuracy=0.85,
    target_perigee_km=200.0, step_s=60.0, seed=7,
    # run each layer until this share of its debris is committed to re-entry, or the time limit
    target_clear=0.90, max_days=60.0,
    # where to compute: "cpu" (big layers split over the cores) or "gpu" (each layer whole, screening on CUDA)
    compute="cpu",
)
LIMITS = dict(layers=(1, 12), stations_total=(1, 3000), target_clear=(0.05, 1.0), max_days=(1.0, 365.0), beam_power_kw=(5, 2000),
              beam_range_km=(20, 600), lidar_range_km=(20, 800), fire_rounds=(1, 6), step_s=(20, 120),
              inclination_deg=(0, 180), include_dead=(0, 1), untracked_multiple=(0.0, 5.0),
              untracked_mass_median_kg=(0.01, 50.0), untracked_mass_sigma=(0.05, 3.0), target_share=(0.01, 1.0))
REF_ALT_KM = 800.0          # orbits are counted for a station at this altitude (100.9 min)
MIN_STATIONS = 30           # floor per layer before the rest is shared out by debris count
V_REL_MAX = 15.5            # km/s, bound on the station-fragment relative speed in LEO
CHUNK_MAX = 30_000          # targets per parallel job; bigger layers are split into chunks
DV_RECORD = 5.0             # m/s: playback gets a new orbit once a pass is over and this much push has added up
PASS_GAP_S = 300.0          # s without a shot that ends a pass

OBJ_COLS = ["a", "e", "i", "raan", "argp", "M", "t_detect", "t_doom", "t_reentry", "mass", "mass_est",
            "size_m", "code", "layer", "seg_start", "seg_count"]       # code = tracked + 2 * kind
SEG_COLS = ["t", "a", "e", "i", "raan", "argp", "M", "t_first"]     # orbit after the push from t_first to t
SHOT_COLS = ["segment", "station", "obj"]
DET_COLS = ["t", "station", "obj", "range", "d_true", "d_est", "m_true", "m_est", "mat_true", "mat_est"]


def normalise(opts: dict | None) -> dict:
    """Defaults + user options, cast to the default's type and clamped to sane limits."""
    o = dict(DEFAULTS)
    o.update({k: v for k, v in (opts or {}).items() if k in DEFAULTS and v is not None})
    for k, v in DEFAULTS.items():
        if isinstance(v, str):
            o[k] = str(o[k])
        elif isinstance(v, int):
            o[k] = int(round(float(o[k])))
        else:
            o[k] = float(o[k])
        if k in LIMITS:
            lo, hi = LIMITS[k]
            o[k] = type(o[k])(min(max(o[k], lo), hi))
    if o["allocation"] not in ("debris", "even"):
        o["allocation"] = "debris"
    if o["compute"] not in ("cpu", "gpu"):
        o["compute"] = "cpu"
    o["untracked_multiple"] = round(o["untracked_multiple"], 3)
    o["layers"] = max(1, min(o["layers"], o["stations_total"]))     # every layer needs at least one station
    return o


def run_key(o: dict) -> str:
    return hashlib.sha1(json.dumps(o, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------
# state <-> elements
# ----------------------------------------------------------------------
def rv_to_elements(r: torch.Tensor, v: torch.Tensor):
    """Classical elements from ECI state (vectorised, robust for circular/equatorial)."""
    rn = torch.linalg.norm(r, dim=-1)
    vn2 = (v * v).sum(-1)
    h = torch.cross(r, v, dim=-1)
    hn = torch.linalg.norm(h, dim=-1)
    hz = h[:, 2] / hn
    inc = torch.acos(hz.clamp(-1, 1))
    nvec = torch.stack([-h[:, 1], h[:, 0], torch.zeros_like(rn)], -1)
    nn = torch.linalg.norm(nvec, dim=-1)
    equatorial = nn < 1e-9 * hn
    xhat = torch.tensor([1.0, 0.0, 0.0], dtype=r.dtype, device=r.device).expand_as(r)
    node = torch.where(equatorial[:, None], xhat, nvec / nn.clamp(min=1e-30)[:, None])
    raan = torch.where(equatorial, torch.zeros_like(rn), torch.atan2(nvec[:, 1], nvec[:, 0]))
    rv = (r * v).sum(-1)
    evec = ((vn2 - MU / rn)[:, None] * r - rv[:, None] * v) / MU
    e = torch.linalg.norm(evec, dim=-1)
    a = 1.0 / (2.0 / rn - vn2 / MU)
    hhat = h / hn[:, None]

    def angle(p, q):      # signed in-plane angle from p to q around hhat
        return torch.atan2((torch.cross(p, q, dim=-1) * hhat).sum(-1), (p * q).sum(-1))
    circular = e < 1e-8
    argp = torch.where(circular, torch.zeros_like(e), angle(node, evec))
    u = angle(node, r)                      # argument of latitude
    nu = u - argp
    M = true_to_mean(nu, e)
    return a, e, inc, raan, argp, M


def perigee_alt(a, e):
    return a * (1 - e) - RE


def apogee_alt(a, e):
    return a * (1 + e) - RE


def dv_to_perigee(a, e, target_alt):
    """Retrograde delta-v [km/s] applied at apogee that lowers the perigee to target_alt."""
    ra = a * (1 + e)
    rt = RE + target_alt
    v_apo = torch.sqrt(MU * (2 / ra - 1 / a))
    v_new = torch.sqrt(MU * (2 / ra - 2 / (ra + rt)))
    return (v_apo - v_new).clamp(min=0)


def decay_days(perigee_km, apogee_km):
    """Rough time to re-entry once the perigee is low (King-Hele style scaling)."""
    return (2.0 * torch.exp((perigee_km - 180.0) / 45.0) * (1 + (apogee_km - perigee_km) / 1000.0)).clamp(0.2, 60.0)


# ----------------------------------------------------------------------
class PiecewiseOrbits:
    """Each object follows its current element set, referenced to its own epoch t_ref."""

    def __init__(self, el: Elements, keep_f32: bool = True):
        self.keep_f32 = keep_f32
        self.a, self.e, self.i = el.a.clone(), el.e.clone(), el.i.clone()
        self.raan, self.argp, self.M = el.raan.clone(), el.argp.clone(), el.M0.clone()
        self.t_ref = torch.zeros_like(self.a)
        pr = AnalyticPropagator(Elements(self.a, self.e, self.i, self.raan, self.argp, self.M, torch.zeros_like(self.a)),
                                use_j2=True, use_drag=False)
        self.Md, self.Od, self.wd = pr.M_dot.clone(), pr.raan_dot.clone(), pr.argp_dot.clone()
        self._f32()

    def _f32(self, idx=None):
        """Float32 copies of the shape constants used by the fast screening propagator."""
        if not self.keep_f32:
            return
        if idx is None:
            self.a32, self.e32 = self.a.float(), self.e.float()
            self.sq32 = torch.sqrt(1 - self.e * self.e).float()
            self.ci32, self.si32 = torch.cos(self.i).float(), torch.sin(self.i).float()
            self.vf32 = torch.sqrt(MU * self.a).float()
        else:
            a, e, i = self.a[idx], self.e[idx], self.i[idx]
            self.a32[idx], self.e32[idx] = a.float(), e.float()
            self.sq32[idx] = torch.sqrt(1 - e * e).float()
            self.ci32[idx], self.si32[idx] = torch.cos(i).float(), torch.sin(i).float()
            self.vf32[idx] = torch.sqrt(MU * a).float()

    def state(self, t, idx):
        """Exact (float64) Kepler + J2 state; t broadcasts against idx."""
        dt = t - self.t_ref[idx]
        a, e, inc = self.a[idx], self.e[idx], self.i[idx]
        O = self.raan[idx] + self.Od[idx] * dt
        w = self.argp[idx] + self.wd[idx] * dt
        M = torch.remainder(self.M[idx] + self.Md[idx] * dt, 2 * math.pi)
        E = M + e * torch.sin(M)
        for _ in range(5):
            E = E - (E - e * torch.sin(E) - M) / (1 - e * torch.cos(E))
        cE, sE = torch.cos(E), torch.sin(E)
        sq = torch.sqrt(1 - e * e)
        xp, yp = a * (cE - e), a * sq * sE
        rr = a * (1 - e * cE)
        vf = torch.sqrt(MU * a) / rr
        vxp, vyp = -vf * sE, vf * sq * cE
        cO, sO, cw, sw, ci, si = torch.cos(O), torch.sin(O), torch.cos(w), torch.sin(w), torch.cos(inc), torch.sin(inc)
        P = torch.stack([cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si], -1)
        Q = torch.stack([-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si], -1)
        return xp[..., None] * P + yp[..., None] * Q, vxp[..., None] * P + vyp[..., None] * Q

    def state32(self, tb, idx):
        """Fast float32 states of objects idx at the step times tb (B,): (B, N, 3) r [km], v [km/s].
        Angles are advanced in float64 first, so the error stays below ~1 m over the whole run."""
        dt = tb[:, None] - self.t_ref[idx][None, :]
        M = torch.remainder(self.M[idx] + self.Md[idx] * dt, 2 * math.pi).float()
        O = (self.raan[idx] + self.Od[idx] * dt).float()
        w = (self.argp[idx] + self.wd[idx] * dt).float()
        a, e, sq = self.a32[idx], self.e32[idx], self.sq32[idx]
        ci, si, vf = self.ci32[idx], self.si32[idx], self.vf32[idx]
        E = M + e * torch.sin(M)
        for _ in range(3):
            E = E - (E - e * torch.sin(E) - M) / (1 - e * torch.cos(E))
        cE, sE = torch.cos(E), torch.sin(E)
        xp, yp = a * (cE - e), a * sq * sE
        k = vf / (a * (1 - e * cE))
        vxp, vyp = -k * sE, k * sq * cE
        cO, sO, cw, sw = torch.cos(O), torch.sin(O), torch.cos(w), torch.sin(w)
        Px, Py, Pz = cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si
        Qx, Qy, Qz = -cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si
        R = torch.stack([xp * Px + yp * Qx, xp * Py + yp * Qy, xp * Pz + yp * Qz], -1)
        V = torch.stack([vxp * Px + vyp * Qx, vxp * Py + vyp * Qy, vxp * Pz + vyp * Qz], -1)
        return R, V

    def copy_from(self, src: "PiecewiseOrbits", idx):
        """Copy the element sets of objects idx from src (e.g. the CPU master) into this copy (e.g. on the GPU)."""
        d = self.a.device
        i_d = idx.to(d)
        for name in ("a", "e", "i", "raan", "argp", "M", "t_ref", "Md", "Od", "wd"):
            getattr(self, name)[i_d] = getattr(src, name)[idx].to(d)
        self._f32(i_d)

    def update(self, idx, t, r, v):
        a, e, i, raan, argp, M = rv_to_elements(r, v)
        self.a[idx], self.e[idx], self.i[idx] = a, e, i
        self.raan[idx], self.argp[idx], self.M[idx] = raan, argp, M
        self.t_ref[idx] = t
        el = Elements(a, e, i, raan, argp, M, torch.zeros_like(a))
        pr = AnalyticPropagator(el, use_j2=True, use_drag=False)
        self.Md[idx], self.Od[idx], self.wd[idx] = pr.M_dot, pr.raan_dot, pr.argp_dot
        self._f32(idx)


def _screen(scr, dev, tb, active, tracked, looks_lt6, r_det, RSf, VSf, raan_p, u_p0, Od_s, u_dot, ci_s, si_s, a_s,
            per, offs, R_beam, slack, half, nb):
    """Propagate every active object over the nb steps of a block and find the (step, station, object) pairs
    that can come within LiDAR / beam range. Runs on `dev` (CPU or GPU); returns CPU tensors sorted by step:
    station, object, object position and velocity (float32), and the pair count per step."""
    two_pi = 2 * math.pi
    act = torch.nonzero(active).squeeze(-1)
    R, V = scr.state32(tb, act)                                              # (nb, Na, 3) float32
    need_lidar = (~tracked[act]) & looks_lt6[act]
    r_need = torch.where(need_lidar, r_det[act].clamp(min=R_beam), torch.full((len(act),), R_beam, dtype=r_det.dtype, device=dev))
    r_scr = (r_need + slack).float()
    Ob = raan_p[None, :] + Od_s * tb[:, None]                                # (nb, P)
    cO, sO = torch.cos(Ob), torch.sin(Ob)
    hvec = torch.stack([sO * si_s, -cO * si_s, torch.full_like(Ob, ci_s)], -1).float()
    nvec = torch.stack([cO, sO, torch.zeros_like(Ob)], -1).float()
    qvec = torch.stack([-sO * ci_s, cO * ci_s, torch.full_like(Ob, si_s)], -1).float()
    u0 = u_p0[None, :] + u_dot * tb[:, None]                                 # (nb, P)
    # tube around every station plane, then the nearest stations of that plane
    z = torch.einsum("bnk,bpk->bnp", R, hvec)
    bb, jj, pp = torch.nonzero(z.abs() < r_scr[None, :, None], as_tuple=True)
    empty = torch.zeros(0, dtype=torch.int64)
    if len(bb) == 0:
        return empty, empty, torch.zeros(0, 3), torch.zeros(0, 3), [0] * nb
    # in-plane coordinates of each hit; station k of plane p sits at a_s (cos u_k, sin u_k) in that plane,
    # so |r - r_s|^2 = |r|^2 + a_s^2 - 2 a_s (x cos u_k + y sin u_k): no 3-D gathers needed
    X = torch.einsum("bnk,bpk->bnp", R, nvec)[bb, jj, pp]
    Y = torch.einsum("bnk,bpk->bnp", R, qvec)[bb, jj, pp]
    r2 = (R * R).sum(-1)[bb, jj]
    theta = torch.atan2(Y, X).double()
    u_hit = u0[bb, pp]
    kf = torch.round((theta - u_hit) * (per / two_pi)).long()
    lim = r_scr[jj] ** 2 - r2 - a_s * a_s
    lb, ls, lj = [], [], []
    for dk in offs:
        kk = torch.remainder(kf + dk, per)
        u_k = (u_hit + kk.double() * (two_pi / per)).float()
        ok = -2.0 * a_s * (X * torch.cos(u_k) + Y * torch.sin(u_k)) < lim
        lb.append(bb[ok]); ls.append(pp[ok] * per + kk[ok]); lj.append(jj[ok])
    cb, cs, cj = torch.cat(lb), torch.cat(ls), torch.cat(lj)
    if len(cb) == 0:
        return empty, empty, torch.zeros(0, 3), torch.zeros(0, 3), [0] * nb
    # exact closest approach of the linear relative motion inside the step
    Rc, Vc = R[cb, cj], V[cb, cj]
    d0 = Rc - RSf[cb, cs]
    w = Vc - VSf[cb, cs]
    s_star = (-(d0 * w).sum(-1) / (w * w).sum(-1).clamp(min=1e-9)).clamp(-half, half)
    dmin = torch.linalg.norm(d0 + w * s_star[:, None], dim=-1)
    keep = dmin < (r_need[cj] + 10.0).float()
    cb, cs, cj, Rc, Vc = cb[keep], cs[keep], cj[keep], Rc[keep], Vc[keep]
    order = torch.argsort(cb, stable=True)
    counts = torch.bincount(cb, minlength=nb).tolist()
    return cs[order].cpu(), act[cj[order]].cpu(), Rc[order].cpu(), Vc[order].cpu(), counts


def walker(planes, per_plane, phasing, inc_deg, alt_km):
    T = planes * per_plane
    k = torch.arange(T)
    p = k // per_plane
    j = k % per_plane
    raan = 2 * math.pi * p.to(DTYPE) / planes
    u = 2 * math.pi * j.to(DTYPE) / per_plane + 2 * math.pi * phasing * p.to(DTYPE) / T
    a = torch.full((T,), RE + alt_km, dtype=DTYPE)
    el = Elements(a, torch.zeros(T, dtype=DTYPE), torch.full((T,), math.radians(inc_deg), dtype=DTYPE),
                  raan, torch.zeros(T, dtype=DTYPE), u, torch.zeros(T, dtype=DTYPE))
    return el, p


def _interval_in_sphere(d0, w, R, half):
    """Time interval inside a sphere of radius R for linear motion d0 + w s, s in [-half, half]."""
    A = (w * w).sum(-1).clamp(min=1e-12)
    B = (d0 * w).sum(-1)
    C = (d0 * d0).sum(-1) - R ** 2
    disc = B * B - A * C
    ok = disc > 0
    sq = torch.sqrt(disc.clamp(min=0))
    s1 = (-B - sq) / A
    s2 = (-B + sq) / A
    lo = torch.maximum(s1, torch.full_like(s1, -half))
    hi = torch.minimum(s2, torch.full_like(s2, half))
    dur = torch.where(ok, (hi - lo).clamp(min=0), torch.zeros_like(s1))
    return dur, lo, hi


def _first_unique(x: torch.Tensor):
    """Indices of the first occurrence of each value in x (order preserved)."""
    if len(x) == 0:
        return x, x
    order = torch.argsort(x, stable=True)
    xs = x[order]
    keep = torch.ones_like(xs, dtype=torch.bool)
    keep[1:] = xs[1:] != xs[:-1]
    first = order[keep]
    first = torch.sort(first).values
    return x[first], first


# ----------------------------------------------------------------------
# layers and station allocation
# ----------------------------------------------------------------------
SOLO_PLANES_UP_TO = 12      # up to this many stations in a layer, every station gets its own orbit plane


def walker_shape(n: int):
    """Planes x stations-per-plane for about n stations, spread for coverage: all stations in one plane only patrol
    one ring, so small networks put every station in its own plane, and larger ones use about sqrt(2n) planes
    (more planes than stations per plane), with the exact count whenever a neighbouring number of planes allows it."""
    n = max(1, int(n))
    if n <= SOLO_PLANES_UP_TO:
        return n, 1
    p0 = max(1, int(round(math.sqrt(2.0 * n))))
    best = None
    for p in range(max(1, p0 - 1), p0 + 2):
        q = max(1, int(round(n / p)))
        key = (abs(p * q - n), abs(p - p0))
        if best is None or key < best[0]:
            best = (key, p, q)
    return best[1], best[2]


def plan_layers(alt_km: np.ndarray, o: dict):
    """Layers = equal-width altitude bands spanning the CSV altitudes of the targets; stations sit at the
    centre of each band. Returns the band centres, the layer of every target, and a Walker per layer."""
    L = int(o["layers"])
    lo, hi = (float(alt_km.min()), float(alt_km.max())) if len(alt_km) else (200.0, 2000.0)
    width = max(hi - lo, 1.0) / L
    alts = lo + width * (np.arange(L) + 0.5)
    assign = np.clip(((alt_km - lo) // width).astype(np.int64), 0, L - 1) if len(alt_km) else np.zeros(0, dtype=np.int64)
    counts = np.bincount(assign, minlength=L)
    total = int(o["stations_total"])
    if o["allocation"] == "even":
        share = np.full(L, total / L)
    else:                                   # more stations where there is more debris
        base = min(MIN_STATIONS, total / L)
        share = base + max(total - base * L, 0) * counts / max(counts.sum(), 1)
    # whole stations per layer that add up to the total (largest remainder), at least one each
    n_st = np.maximum(np.floor(share).astype(np.int64), 1)
    for k in np.argsort(-(share - np.floor(share)), kind="stable")[: max(0, total - int(n_st.sum()))]:
        n_st[k] += 1
    layers = []
    for k in range(L):
        planes, per = walker_shape(int(n_st[k]))
        layers.append(dict(layer=k, alt_km=float(alts[k]), band_lo_km=lo + width * k, band_hi_km=lo + width * (k + 1),
                           planes=planes, per_plane=per, stations=planes * per, fragments=int(counts[k])))
    return alts, assign, layers


def fragment_diameter(mass_kg):
    """Same size law as sim/data.py for fragments (NASA breakup model area-to-mass)."""
    return (np.asarray(mass_kg) / 48.66) ** (1 / 2.26)


def build_population(cat, o: dict) -> dict:
    """Beam targets: every LEO debris object and dead satellite of satellites.csv, with the CSV masses and
    altitudes, plus added untracked debris so that untracked = untracked_multiple x tracked debris.

    Added pieces are clones of random tracked CSV debris (the CSV altitude, inclination and node, slightly
    spread as a fragment cloud, random position along the orbit) with a random mass drawn from a
    log-normal distribution (median untracked_mass_median_kg, spread untracked_mass_sigma, seed
    untracked_seed).
    """
    leo = cat.band == 0
    deb = torch.nonzero(leo & (cat.status == 2)).squeeze(-1)
    dead = torch.nonzero(leo & (cat.status == 1)).squeeze(-1) if int(o["include_dead"]) else torch.zeros(0, dtype=torch.int64)
    csv_idx = torch.cat([deb, dead])
    el = cat.el.index(csv_idx)
    E = torch.stack([el.a, el.e, el.i, el.raan, el.argp, el.M0], 1).numpy().astype(np.float64)
    mass = cat.mass[csv_idx].numpy().astype(np.float64)
    diam = cat.diameter_m[csv_idx].numpy().astype(np.float64)
    tracked = cat.tracked[csv_idx].numpy().astype(bool)
    kind = np.concatenate([np.full(len(deb), KIND_DEBRIS), np.full(len(dead), KIND_DEAD)]).astype(np.int8)
    alt = E[:, 0] - RE                          # = altitude_km of the CSV (a = RE + altitude_km, sim/data.py)
    trk_deb = np.nonzero((kind == KIND_DEBRIS) & tracked)[0]
    n_unt_csv = int(((kind == KIND_DEBRIS) & ~tracked).sum())
    n_add = max(0, int(round(o["untracked_multiple"] * len(trk_deb))) - n_unt_csv)
    rng = np.random.default_rng(int(o["untracked_seed"]))
    if n_add and len(trk_deb):
        par = trk_deb[rng.integers(0, len(trk_deb), n_add)]
        alt_lo, alt_hi = float(alt[kind == KIND_DEBRIS].min()), float(alt[kind == KIND_DEBRIS].max())
        a_alt = np.clip(alt[par] + rng.normal(0.0, 15.0, n_add), alt_lo, alt_hi)
        Ea = np.empty((n_add, 6))
        Ea[:, 0] = RE + a_alt
        Ea[:, 1] = np.clip(E[par, 1] * np.exp(rng.normal(0.0, 0.3, n_add)), 0.0, 0.2)
        Ea[:, 2] = np.clip(E[par, 2] + np.radians(rng.normal(0.0, 0.3, n_add)), 0.0, math.pi)
        Ea[:, 3] = np.mod(E[par, 3] + np.radians(rng.normal(0.0, 2.0, n_add)), 2 * math.pi)
        Ea[:, 4] = 0.0
        Ea[:, 5] = rng.uniform(0.0, 2 * math.pi, n_add)
        m_add = np.clip(o["untracked_mass_median_kg"] * np.exp(o["untracked_mass_sigma"] * rng.standard_normal(n_add)), 0.005, 200.0)
        E = np.concatenate([E, Ea])
        mass = np.concatenate([mass, m_add])
        diam = np.concatenate([diam, fragment_diameter(m_add)])
        tracked = np.concatenate([tracked, np.zeros(n_add, dtype=bool)])
        kind = np.concatenate([kind, np.full(n_add, KIND_ADDED, dtype=np.int8)])
        alt = np.concatenate([alt, a_alt])
    cat_index = np.concatenate([csv_idx.numpy(), np.full(n_add, -1)]).astype(np.int64)
    counts = dict(tracked_debris=int(len(trk_deb)), untracked_debris_csv=n_unt_csv, untracked_debris_added=int(n_add),
                  dead_tracked=int(((kind == KIND_DEAD) & tracked).sum()), dead_untracked=int(((kind == KIND_DEAD) & ~tracked).sum()),
                  untracked_total=int((~tracked & (kind != KIND_DEAD)).sum()), total=int(len(E)))
    share = float(o["target_share"])
    keep = np.arange(len(E))
    if share < 1.0:
        # the same random share of every group (debris tracked / untracked / added, dead tracked / untracked)
        rs = np.random.default_rng(int(o["seed"]) + 101)
        group = kind.astype(np.int64) * 2 + tracked.astype(np.int64)
        parts = []
        for g in np.unique(group):
            idx = np.nonzero(group == g)[0]
            parts.append(rs.choice(idx, max(1, int(round(share * len(idx)))), replace=False))
        keep = np.sort(np.concatenate(parts))
    counts.update(share=share, simulated=int(len(keep)))
    return dict(el=E[keep], mass=mass[keep], diam=diam[keep], tracked=tracked[keep], kind=kind[keep], alt=alt[keep],
                cat_index=cat_index[keep], counts=counts)


# ----------------------------------------------------------------------
# one layer (runs in a worker process)
# ----------------------------------------------------------------------
_PROGRESS = None
_PROGRESS_CB = None          # in-process runs (GPU): called now and then to report progress


def _init_worker(progress):
    global _PROGRESS
    _PROGRESS = progress
    torch.set_num_threads(1)


def resolve_device(device: str | None = None) -> str:
    """'cuda' when a CUDA GPU is usable (or asked for), else 'cpu'. JUNKJAM_DEVICE overrides."""
    want = (os.environ.get("JUNKJAM_DEVICE") or device or "auto").lower()
    if want == "cpu":
        return "cpu"
    ok = torch.cuda.is_available()
    if want.startswith("cuda") and not ok:
        print("[beam] CUDA asked for but not available, using the CPU")
    return ("cuda" if want == "auto" else want) if ok else "cpu"


def run_layer(job: dict) -> dict:
    """Simulate one layer (or chunk). The step-by-step fire control runs on the CPU, single-threaded (its
    many small tensor ops are fastest that way). With job['device'] = 'cuda' the heavy part, propagating
    and screening every object each step, runs on the GPU."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            return _run_layer(job)
    finally:
        torch.set_num_threads(n_threads)


def _run_layer(job: dict) -> dict:
    t_start = time.time()
    o = job["opts"]
    L = int(job["layer"])
    sdev = torch.device(job.get("device", "cpu"))          # where propagation + screening run
    on_gpu = sdev.type != "cpu"
    chunk, n_chunks, slot = int(job.get("chunk", 0)), int(job.get("chunks", 1)), int(job.get("slot", L))
    gen = torch.Generator().manual_seed(int(o["seed"]) * 1009 + 17 * L + 7919 * chunk)
    E0 = torch.from_numpy(np.asarray(job["el"], dtype=np.float64))
    n = E0.shape[0]
    el = Elements(*(E0[:, k].clone() for k in range(6)), torch.zeros(n, dtype=DTYPE))
    orbits = PiecewiseOrbits(el, keep_f32=not on_gpu)          # the GPU mirror keeps its own float32 copies
    # screening copy of the orbits: the same object on the CPU, a mirror on the GPU kept in sync after each block
    scr = PiecewiseOrbits(Elements(*(E0[:, k].to(sdev) for k in range(6)), torch.zeros(n, dtype=DTYPE, device=sdev))) \
        if on_gpu else orbits
    m_true = torch.from_numpy(np.asarray(job["mass"], dtype=np.float64))
    d_true = torch.from_numpy(np.asarray(job["diam"], dtype=np.float64))
    tracked = torch.from_numpy(np.asarray(job["tracked"], dtype=bool))
    kind = torch.from_numpy(np.asarray(job["kind"], dtype=np.int64))
    intact = kind == KIND_DEAD
    priors = torch.tensor([m[2] for m in MATERIALS], dtype=DTYPE)
    dens = torch.tensor([m[1] for m in MATERIALS], dtype=DTYPE)
    # true material of every fragment (hidden from the stations); dead satellites are intact spacecraft
    mat_true = torch.multinomial(priors, n, replacement=True, generator=gen) if n else torch.zeros(0, dtype=torch.int64)
    mat_true[intact] = INTACT
    # what the network knows: tracked fragments come with a catalogue mass, untracked ones must be found first
    known = tracked.clone()
    m_est_log = torch.where(tracked, torch.log(m_true) + 0.05 * torch.randn(n, generator=gen, dtype=DTYPE),
                            torch.zeros(n, dtype=DTYPE))
    looks = torch.where(tracked, torch.full((n,), 4, dtype=torch.int64), torch.zeros(n, dtype=torch.int64))
    t_detect = torch.where(tracked, torch.zeros(n, dtype=DTYPE), torch.full((n,), -1.0, dtype=DTYPE))
    doomed = torch.zeros(n, dtype=torch.bool)
    t_doom = torch.full((n,), -1.0, dtype=DTYPE)
    t_reentry = torch.full((n,), -1.0, dtype=DTYPE)
    dv_given = torch.zeros(n, dtype=DTYPE)
    n_shots = torch.zeros(n, dtype=torch.int64)
    target = float(o["target_perigee_km"])

    # fragments whose perigee is already below the target are left to the atmosphere
    hp0 = perigee_alt(orbits.a, orbits.e)
    nat = hp0 <= target + 5
    if nat.any():
        doomed[nat] = True
        t_doom[nat] = 0.0
        t_reentry[nat] = decay_days(hp0[nat], apogee_alt(orbits.a[nat], orbits.e[nat])) * 86400

    planes, per = int(job["planes"]), int(job["per_plane"])
    st_el, st_plane = walker(planes, per, int(o["phasing"]), o["inclination_deg"], job["alt_km"])
    stations = PiecewiseOrbits(st_el)
    S = len(st_el)
    st_all = torch.arange(S)
    # all stations of a layer are circular with the same a and i, so they share their secular rates
    Od_s, u_dot = float(stations.Od[0]), float(stations.Md[0] + stations.wd[0])
    raan_p = st_el.raan[::per].clone()          # node of each plane at t = 0
    u_p0 = st_el.M0[::per].clone()              # argument of latitude of the first station of each plane
    inc_s = math.radians(o["inclination_deg"])
    ci_s, si_s = math.cos(inc_s), math.sin(inc_s)
    a_s = float(RE + job["alt_km"])            # station orbit radius (circular)
    busy_until = torch.zeros(S, dtype=DTYPE)
    st_fire_s = torch.zeros(S, dtype=DTYPE)
    st_shots = torch.zeros(S, dtype=torch.int64)

    F = o["coupling_uN_per_W"] * 1e-6 * o["beam_power_kw"] * 1e3        # N on target (spot fully on target)
    P_W = o["beam_power_kw"] * 1e3
    R_beam, R_lidar = float(o["beam_range_km"]), float(o["lidar_range_km"])
    dt = float(o["step_s"])
    half = dt / 2
    p_ref = float(job["p_ref"])
    n_rot = int(math.ceil(o["max_days"] * 86400.0 / p_ref))          # time limit in orbits
    n_steps = int(math.ceil(n_rot * p_ref / dt))
    n_deb = int((~intact).sum())                                       # the clear target counts debris only
    target_n = int(math.ceil(float(o["target_clear"]) * n_deb - 1e-9))
    slack = V_REL_MAX * half + 30.0
    r_det_all = R_lidar * (d_true / 0.10).clamp(0.3, 3.0) ** 0.5          # small fragments are only seen closer
    r_scr_max = max(R_beam, R_lidar * math.sqrt(3.0)) + slack
    two_pi = 2 * math.pi
    # neighbouring stations in a plane that can lie inside the screening radius
    ang_max = math.asin(min(1.0, r_scr_max / (RE + 150.0)))
    n_nb = int(math.ceil(ang_max / (two_pi / per)))
    offs = list(range(per)) if 2 * n_nb + 1 >= per else list(range(-n_nb, n_nb + 1))

    seg = {k: [] for k in ("obj", "t", "a", "e", "i", "raan", "argp", "M", "t_first", "station")}
    det = {k: [] for k in DET_COLS}
    timeline = []
    acc = dict(shots=0, energy=0.0, deb_doomed=int((doomed & ~intact).sum()))
    t_stop = 0.0 if acc["deb_doomed"] >= target_n else None           # layer done (target reached)
    # playback recording: shots are merged per pass (and, for heavy objects, until DV_RECORD m/s add up),
    # so the 3-D view gets one new orbit per pass instead of one per 60 s step
    pend_first = torch.full((n,), -1.0, dtype=DTYPE)     # first shot not yet recorded
    pend_last = torch.zeros(n, dtype=DTYPE)              # last shot
    pend_dv = torch.zeros(n, dtype=DTYPE)                # push not yet recorded [m/s]
    pend_st = torch.zeros(n, dtype=torch.int64)          # station of the last shot

    def flush(t_now, final=False):
        if final:
            sel = torch.nonzero(pend_first >= 0).squeeze(-1)
        else:
            ready = (pend_first >= 0) & (((t_now - pend_last >= PASS_GAP_S) & (pend_dv >= DV_RECORD)) | doomed)
            sel = torch.nonzero(ready).squeeze(-1)
        if len(sel) == 0:
            return
        for key, val in (("obj", sel), ("t", orbits.t_ref[sel]), ("a", orbits.a[sel]), ("e", orbits.e[sel]), ("i", orbits.i[sel]),
                         ("raan", orbits.raan[sel]), ("argp", orbits.argp[sel]), ("M", orbits.M[sel]),
                         ("t_first", pend_first[sel]), ("station", pend_st[sel])):
            seg[key].append(val.clone())
        pend_first[sel] = -1.0
        pend_dv[sel] = 0.0

    def snapshot(rot, t):
        timeline.append(dict(rotation=rot, t_h=t / 3600, remaining=int((~doomed).sum()), doomed=int(doomed.sum()),
                             remaining_dead=int((intact & ~doomed).sum()), doomed_dead=int((intact & doomed).sum()),
                             reentered=int(((t_reentry >= 0) & (t_reentry <= t)).sum()),
                             unknown=int((~known & ~doomed).sum()),
                             known_untracked=int(((~tracked) & known & ~doomed).sum()),
                             shots=acc["shots"], energy_J=acc["energy"]))

    snapshot(0, 0.0)
    next_rot = 1
    B = 8                                    # steps propagated together in one batched call
    dirty = torch.zeros(n, dtype=torch.bool)
    shot_now = torch.zeros(n, dtype=torch.bool)          # objects already shot in the current step
    # screening-device copies of what the screen needs (identical tensors on the CPU)
    r_det_s = r_det_all.to(sdev)
    tracked_s = tracked.to(sdev)
    raan_p_s, u_p0_s = raan_p.to(sdev), u_p0.to(sdev)
    step = 0
    while step < n_steps and t_stop is None:
        nb = min(B, n_steps - step)
        tb = (torch.arange(step, step + nb, dtype=DTYPE) + 0.5) * dt
        tb_list = tb.tolist()
        step += nb
        if bool(doomed.all()):
            break
        RS, VS = stations.state(tb[:, None].expand(nb, S), st_all)               # (nb, S, 3) float64, CPU
        pair_st, pair_obj, pair_R, pair_V, counts = _screen(scr, sdev, tb.to(sdev), (~doomed).to(sdev), tracked_s, (looks < 6).to(sdev),
                                           r_det_s, RS.to(sdev, torch.float32), VS.to(sdev, torch.float32),
                                           raan_p_s, u_p0_s, Od_s, u_dot, ci_s, si_s, a_s, per, offs, R_beam, slack, half, nb)
        dirty.zero_()
        pos = 0
        for b in range(nb):
            t = tb_list[b]
            c_n = counts[b]
            sl = slice(pos, pos + c_n)
            pos += c_n
            if c_n:
                si, obj, r_o, v_o = pair_st[sl], pair_obj[sl], pair_R[sl], pair_V[sl]
                live = ~doomed[obj]
                si, obj, r_o, v_o = si[live], obj[live], r_o[live].double(), v_o[live].double()
            if c_n and len(si):
                dm = dirty[obj]
                if dm.any():                # orbit changed earlier in this block: recompute exactly
                    rr, vv = orbits.state(torch.full((int(dm.sum()),), t, dtype=DTYPE), obj[dm])
                    r_o[dm], v_o[dm] = rr, vv
                d0 = r_o - RS[b, si]
                w = v_o - VS[b, si]
                # ---- LiDAR + camera: detect and measure untracked fragments ------------------
                # (only pairs whose object still needs a look: untracked with fewer than 6 scans)
                lc = torch.nonzero(~tracked[obj] & (looks[obj] < 6)).squeeze(-1)
                look = torch.zeros(len(obj), dtype=torch.bool)
                if len(lc):
                    dl_, ll_, hl_ = _interval_in_sphere(d0[lc], w[lc], r_det_all[obj[lc]], half)
                    lo_l = torch.zeros(len(obj), dtype=DTYPE)
                    hi_l = torch.zeros(len(obj), dtype=DTYPE)
                    lo_l[lc], hi_l[lc] = ll_, hl_
                    look[lc] = dl_ > 0
                if look.any():
                    lk = torch.nonzero(look).squeeze(-1)
                    _, first = _first_unique(obj[lk])           # one look per object per step
                    lk = lk[first]
                    ob_l = obj[lk]
                    rng = torch.linalg.norm(d0[lk] + w[lk] * ((lo_l[lk] + hi_l[lk]) / 2)[:, None], dim=-1)
                    sig = o["lidar_size_sigma"] * (1 + rng / R_lidar)
                    d_est = d_true[ob_l] * torch.exp(sig * torch.randn(len(ob_l), generator=gen, dtype=DTYPE))
                    correct = torch.rand(len(ob_l), generator=gen, dtype=DTYPE) < o["classify_accuracy"]
                    wrong = torch.multinomial(priors, len(ob_l), replacement=True, generator=gen)
                    mat_est = torch.where(correct | intact[ob_l], mat_true[ob_l], wrong)    # an intact satellite is unmistakable
                    shape = torch.exp(0.15 * torch.randn(len(ob_l), generator=gen, dtype=DTYPE))
                    m_look = m_true[ob_l] * (dens[mat_est] / dens[mat_true[ob_l]]) * (d_est / d_true[ob_l]) ** 3 * shape
                    n_prev = looks[ob_l].to(DTYPE)
                    m_est_log[ob_l] = (m_est_log[ob_l] * n_prev + torch.log(m_look)) / (n_prev + 1)   # network fuses looks
                    looks[ob_l] += 1
                    newly = ~known[ob_l]
                    if newly.any():
                        nl = torch.nonzero(newly).squeeze(-1)
                        known[ob_l[nl]] = True
                        t_detect[ob_l[nl]] = t + lo_l[lk[nl]]
                        for key, val in (("t", t + lo_l[lk[nl]]), ("station", si[lk[nl]]), ("obj", ob_l[nl]), ("range", rng[nl]),
                                         ("d_true", d_true[ob_l[nl]]), ("d_est", d_est[nl]), ("m_true", m_true[ob_l[nl]]),
                                         ("m_est", m_look[nl]), ("mat_true", mat_true[ob_l[nl]]), ("mat_est", mat_est[nl])):
                            det[key].append(val)
                # ---- beam fire control: several rounds, a station may serve several fragments per step ----
                # (only pairs whose object is known to the network)
                kc = torch.nonzero(known[obj]).squeeze(-1)
                pi = kc
                if len(kc):
                    db_, lb_, hb_ = _interval_in_sphere(d0[kc], w[kc], R_beam, half)
                    inr_ = db_ >= o["min_dwell_s"]
                    pi, lb_, hb_ = kc[inr_], lb_[inr_], hb_[inr_]
                if len(pi):
                    p_si, p_obj = si[pi], obj[pi]
                    p_lo, p_hi = t + lb_, t + hb_
                    p_d0, p_w = d0[pi], w[pi]
                    p_vhat = v_o[pi] / torch.linalg.norm(v_o[pi], dim=-1, keepdim=True)
                    taken = torch.zeros(len(pi), dtype=torch.bool)
                    for _rnd in range(int(o["fire_rounds"])):
                        avail = torch.clamp(busy_until[p_si], min=t - half)
                        w0 = torch.maximum(p_lo, avail)
                        dur = p_hi - w0
                        los = p_d0 + p_w * (w0 + dur / 2 - t)[:, None]
                        rng_b = torch.linalg.norm(los, dim=-1).clamp(min=1e-3)
                        retro = -((los / rng_b[:, None]) * p_vhat).sum(-1)
                        ok = (dur >= o["min_dwell_s"]) & (retro >= o["retro_min"]) & ~taken
                        if not ok.any():
                            break
                        c = torch.nonzero(ok).squeeze(-1)
                        cobj = p_obj[c]
                        spot = o["divergence_urad"] * 1e-6 * rng_b[c] * 1000                  # spot diameter [m]
                        eff = ((d_true[cobj] / spot) ** 2).clamp(max=1.0)                     # share of beam on target
                        need = dv_to_perigee(orbits.a[cobj], orbits.e[cobj], target) * 1000   # m/s still required
                        can = F * eff * dur[c] * retro[c] / torch.exp(m_est_log[cobj])        # m/s this pass (as planned)
                        prio = (can / need.clamp(min=1e-3)).clamp(max=1.0) + 1e-3 * retro[c]
                        # best target per station, each fragment engaged by at most one station per step
                        c = c[torch.argsort(prio, descending=True)]
                        _, f1 = _first_unique(p_si[c])
                        c = c[f1]
                        _, f2 = _first_unique(p_obj[c])
                        c = c[f2]
                        cobj, st = p_obj[c], p_si[c]
                        need = dv_to_perigee(orbits.a[cobj], orbits.e[cobj], target) * 1000
                        m_est = torch.exp(m_est_log[cobj])
                        # geometry in the middle of the planned window
                        spot = o["divergence_urad"] * 1e-6 * rng_b[c] * 1000
                        eff = ((d_true[cobj] / spot) ** 2).clamp(max=1.0)
                        # fire only as long as the (estimated) job requires, plus 10 %
                        t_need = need * m_est / (F * eff * retro[c]).clamp(min=1e-9) * 1.1
                        fire = torch.minimum(dur[c], t_need)
                        t_mid = w0[c] + fire / 2
                        los_f = p_d0[c] + p_w[c] * (t_mid - t)[:, None]
                        rng_f = torch.linalg.norm(los_f, dim=-1).clamp(min=1e-3)
                        uhat = los_f / rng_f[:, None]
                        eff = ((d_true[cobj] / (o["divergence_urad"] * 1e-6 * rng_f * 1000)) ** 2).clamp(max=1.0)
                        dv_true = F * eff * fire / m_true[cobj] / 1000.0                  # km/s along the beam
                        r1, v1 = orbits.state(t_mid, cobj)
                        v1 = v1 + dv_true[:, None] * uhat
                        orbits.update(cobj, t_mid, r1, v1)
                        dirty[cobj] = True
                        dv_given[cobj] += dv_true * 1000
                        n_shots[cobj] += 1
                        # this job holds share/n_chunks of the layer's real targets: the station also serves the rest
                        busy_until[st] = w0[c] + n_chunks / float(o["target_share"]) * (fire + o["slew_s"])
                        st_fire_s[st] += fire
                        st_shots[st] += 1
                        acc["shots"] += len(st)
                        acc["energy"] += float((fire * P_W).sum())
                        shot_now[cobj] = True
                        taken = shot_now[p_obj]
                        new = pend_first[cobj] < 0
                        pend_first[cobj] = torch.where(new, t_mid, pend_first[cobj])
                        pend_last[cobj] = t_mid
                        pend_dv[cobj] += dv_true * 1000
                        pend_st[cobj] = st
                        hp = perigee_alt(orbits.a[cobj], orbits.e[cobj])
                        down = hp <= target + 5
                        if down.any():
                            dn = cobj[down]
                            doomed[dn] = True
                            t_doom[dn] = t_mid[down]
                            t_reentry[dn] = t_mid[down] + decay_days(hp[down], apogee_alt(orbits.a[dn], orbits.e[dn])) * 86400
                            acc["deb_doomed"] += int((~intact[dn]).sum())
                    shot_now[p_obj] = False
            if t >= next_rot * p_ref:
                snapshot(next_rot, t)
                next_rot += 1
            if acc["deb_doomed"] >= target_n:                 # this layer reached the clear target
                t_stop = t + half
                break
        flush(tb_list[-1] + half)
        if on_gpu and bool(dirty.any()):
            scr.copy_from(orbits, torch.nonzero(dirty).squeeze(-1))
        if _PROGRESS is not None:
            _PROGRESS[slot] = step / n_steps
            if _PROGRESS_CB is not None and (step // B) % 25 == 0:
                _PROGRESS_CB()
        if t_stop is not None:
            break
    reached = t_stop is not None
    if t_stop is None:
        t_stop = n_steps * dt
    flush(0.0, final=True)
    while next_rot <= n_rot:
        snapshot(next_rot, next_rot * p_ref)
        next_rot += 1
    if _PROGRESS is not None:
        _PROGRESS[slot] = 1.0

    def np_cat(d, dtype):
        return {k: (torch.cat(v).cpu().numpy().astype(dtype) if v else np.zeros(0, dtype=dtype)) for k, v in d.items()}
    cpu = lambda x: x.detach().cpu().numpy()
    return dict(
        layer=L, n=n, natural=int(nat.sum()), elapsed=time.time() - t_start, steps=n_steps, device=str(sdev),
        base=E0.numpy(), t_detect=cpu(t_detect), t_doom=cpu(t_doom), t_reentry=cpu(t_reentry),
        mass=cpu(m_true), mass_est=cpu(torch.exp(m_est_log)), size=cpu(d_true), tracked=cpu(tracked),
        known=cpu(known), doomed=cpu(doomed), shots=cpu(n_shots), dv=cpu(dv_given), mat=cpu(mat_true),
        kind=cpu(kind),
        seg=np_cat(seg, np.float64), det=np_cat(det, np.float64),
        stations=dict(a=cpu(st_el.a), i=cpu(st_el.i), raan=cpu(st_el.raan), M0=cpu(st_el.M0),
                      plane=cpu(st_plane), fire_s=cpu(st_fire_s), shots=cpu(st_shots)),
        timeline=timeline, energy_J=acc["energy"], shots_total=acc["shots"],
        t_stop=float(t_stop), reached=bool(reached), n_deb=n_deb, target_n=target_n,
    )


# ----------------------------------------------------------------------
# the whole network
# ----------------------------------------------------------------------
def _free_memory_gb():
    """Free physical memory in GB (None if unknown)."""
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        pass
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.ullAvailPhys / 1e9
    except Exception:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except Exception:
        return None


WORKER_GB = 0.38            # peak memory of one worker process (PyTorch + one chunk of targets), measured


def _run_jobs(jobs, workers=None, progress=None):
    L = len(jobs)
    if L and jobs[0].get("device", "cpu") != "cpu":         # one GPU: run the layers one after another, here
        global _PROGRESS, _PROGRESS_CB
        shared = [0.0] * L
        _PROGRESS, _PROGRESS_CB = shared, ((lambda: progress(list(shared))) if progress else None)
        try:
            res = [None] * L
            for k in sorted(range(L), key=lambda k: -len(jobs[k]["mass"])):
                res[k] = run_layer(jobs[k])
                if progress:
                    progress(list(shared))
            torch.cuda.empty_cache()
            return res
        finally:
            _PROGRESS, _PROGRESS_CB = None, None
    ctx = mp.get_context("spawn")
    shared = ctx.Array("d", max(L, 1), lock=False)
    if workers is None:
        workers = min(L, max(1, (os.cpu_count() or 2) - 2), 12)
        free = _free_memory_gb()
        if free is not None:                       # never start more workers than the free memory holds
            workers = max(1, min(workers, int((free - 0.3) / WORKER_GB)))
    # workers run single-threaded; without this every worker's BLAS reserves buffers for all CPU threads
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    order = sorted(range(L), key=lambda k: -len(jobs[k]["mass"]))      # biggest jobs first
    res = [None] * L
    if workers <= 1 or L == 1:
        _PROGRESS = shared
        try:
            for k in order:
                res[k] = run_layer(jobs[k])
                if progress:
                    progress(list(shared))
        finally:
            _PROGRESS = None
        return res
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(shared,)) as ex:
        futs = {ex.submit(run_layer, jobs[k]): k for k in order}
        pending = set(futs)
        while pending:
            done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for f in done:
                res[futs[f]] = f.result()
            if progress:
                progress(list(shared))
    return res


def _f(x):
    x = float(x)
    return x if math.isfinite(x) else None


def _combine_chunks(parts):
    """Merge the chunk results of one layer back into a single layer result (objects in chunk order)."""
    if len(parts) == 1:
        return parts[0]
    off = np.concatenate([[0], np.cumsum([p["n"] for p in parts])])
    out = dict(layer=parts[0]["layer"], n=int(off[-1]), natural=sum(p["natural"] for p in parts),
               elapsed=max(p["elapsed"] for p in parts), steps=parts[0]["steps"],
               energy_J=sum(p["energy_J"] for p in parts), shots_total=sum(p["shots_total"] for p in parts),
               t_stop=max(p["t_stop"] for p in parts), reached=all(p["reached"] for p in parts),
               n_deb=sum(p["n_deb"] for p in parts), target_n=sum(p["target_n"] for p in parts))
    for key in ("base", "t_detect", "t_doom", "t_reentry", "mass", "mass_est", "size", "tracked", "known", "doomed",
                "shots", "dv", "mat", "kind"):
        out[key] = np.concatenate([p[key] for p in parts])
    for grp in ("seg", "det"):
        out[grp] = {k: np.concatenate([p[grp][k] + (off[c] if k == "obj" else 0) for c, p in enumerate(parts)])
                    for k in parts[0][grp]}
    st = dict(parts[0]["stations"])
    st["fire_s"] = sum(p["stations"]["fire_s"] for p in parts)
    st["shots"] = sum(p["stations"]["shots"] for p in parts)
    out["stations"] = st
    out["timeline"] = [{k: (rows[0][k] if k in ("rotation", "t_h") else sum(r[k] for r in rows)) for k in rows[0]}
                       for rows in zip(*(p["timeline"] for p in parts))]
    return out


def simulate(cat, opts: dict | None = None, out_dir: Path | str | None = None, workers: int | None = None, progress=None,
             device: str | None = None):
    """Run the beam network over every LEO debris object and dead satellite (plus the added untracked debris).

    Returns the JSON-ready meta (options, population, summary, per-layer results, timeline, stations).
    With out_dir, also writes the playback arrays as little-endian binaries:
      objects.bin         float32 (N, 16)  OBJ_COLS
      segments.bin        float32 (S, 8)   SEG_COLS, one new orbit per pass, sorted by (object, time)
      shots.bin           int32   (S, 3)   SHOT_COLS, the passes in time order
      detections.bin      float32 (D, 10)  DET_COLS, first LiDAR detection of each untracked object
      catalogue_index.bin int32   (N,)     row in satellites.csv, -1 for added untracked debris
    """
    t0 = time.time()
    o = normalise(opts)
    pop = build_population(cat, o)
    alts, assign, layers = plan_layers(pop["alt"], o)
    p_ref = 2 * math.pi / math.sqrt(MU / (RE + REF_ALT_KM) ** 3)
    # big layers are split into interleaved chunks that run in parallel (each chunk is a random share of the
    # layer's targets and sees the layer's whole station network; station time is shared between the chunks)
    dev = resolve_device(device or ("cuda" if o["compute"] == "gpu" else "cpu"))
    rng = np.random.default_rng(int(o["seed"]))
    jobs, order = [], []
    for k, lay in enumerate(layers):
        m = rng.permutation(np.nonzero(assign == k)[0])
        # CPU: split big layers over the cores. GPU: run every layer whole (one big batch per step)
        n_chunks = 1 if dev != "cpu" else max(1, int(math.ceil(len(m) / CHUNK_MAX)))
        parts = [m[c::n_chunks] for c in range(n_chunks)]
        order.append(np.concatenate(parts) if parts else m)
        for c, part in enumerate(parts):
            jobs.append(dict(layer=k, chunk=c, chunks=n_chunks, slot=len(jobs), device=dev, alt_km=lay["alt_km"], planes=lay["planes"],
                             per_plane=lay["per_plane"], opts=o, p_ref=p_ref, el=pop["el"][part], mass=pop["mass"][part],
                             diam=pop["diam"][part], tracked=pop["tracked"][part], kind=pop["kind"][part]))
    job_layer = np.array([j["layer"] for j in jobs])

    def per_layer(fr):          # progress per layer = mean over its chunks
        if progress:
            fr = np.asarray(fr)
            progress([float(fr[job_layer == k].mean()) for k in range(len(layers))])
    res = _run_jobs(jobs, workers, per_layer)
    res = [_combine_chunks([r for r, j in zip(res, jobs) if j["layer"] == k]) for k in range(len(layers))]
    meta, arrays = _merge(o, layers, order, res, pop, p_ref)
    meta["summary"]["compute_s"] = time.time() - t0
    meta["summary"]["device"] = dev if dev == "cpu" else torch.cuda.get_device_name(0)
    if out_dir is not None:
        write_run(Path(out_dir), meta, arrays)
    return meta


def _merge(o, layers, members, res, pop, p_ref):
    L = len(layers)
    sizes = [r["n"] for r in res]
    N = int(sum(sizes))
    obj_off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    st_n = [len(r["stations"]["a"]) for r in res]
    st_off = np.concatenate([[0], np.cumsum(st_n)]).astype(np.int64)
    cat_index = np.concatenate([pop["cat_index"][m] for m in members])
    alt = np.concatenate([pop["alt"][m] for m in members])
    cc = lambda key: np.concatenate([r[key] for r in res])
    base = np.concatenate([r["base"] for r in res])
    layer_of = np.concatenate([np.full(r["n"], r["layer"]) for r in res])
    mass, mass_est, size, tracked = cc("mass"), cc("mass_est"), cc("size"), cc("tracked").astype(bool)
    known, doomed, kind = cc("known").astype(bool), cc("doomed").astype(bool), cc("kind").astype(np.int64)
    t_detect, t_doom, t_reentry = cc("t_detect"), cc("t_doom"), cc("t_reentry")
    n_shots, dv = cc("shots"), cc("dv")
    is_dead = kind == KIND_DEAD
    is_deb = ~is_dead

    # segments (one new orbit per pass): global object / station ids, sorted by (object, time)
    sg = {k: np.concatenate([r["seg"][k] for r in res]) for k in res[0]["seg"]}
    sg_obj = np.concatenate([r["seg"]["obj"].astype(np.int64) + obj_off[k] for k, r in enumerate(res)])
    sg_st = np.concatenate([r["seg"]["station"].astype(np.int64) + st_off[k] for k, r in enumerate(res)])
    order = np.lexsort((sg["t"], sg_obj))
    segments = np.stack([sg["t"], sg["a"], sg["e"], sg["i"], sg["raan"], sg["argp"], sg["M"], sg["t_first"]], 1)[order]
    seg_obj, seg_st = sg_obj[order], sg_st[order]
    seg_count = np.bincount(seg_obj, minlength=N)
    seg_start = np.concatenate([[0], np.cumsum(seg_count)[:-1]])
    t_order = np.argsort(segments[:, 0], kind="stable")
    shots = np.stack([t_order, seg_st[t_order], seg_obj[t_order]], 1).astype(np.int32)
    code = tracked.astype(np.float64) + 2.0 * kind
    objects = np.column_stack([base, t_detect, t_doom, t_reentry, mass, mass_est, size, code, layer_of,
                               seg_start, seg_count]).astype(np.float32)

    # detections
    dg = {k: np.concatenate([r["det"][k] for r in res]) for k in DET_COLS}
    dg["obj"] = np.concatenate([r["det"]["obj"] + obj_off[k] for k, r in enumerate(res)])
    dg["station"] = np.concatenate([r["det"]["station"] + st_off[k] for k, r in enumerate(res)])
    dets = np.stack([dg[k] for k in DET_COLS], 1)
    dets = dets[np.argsort(dets[:, 0], kind="stable")].astype(np.float32)

    # timeline: sum over layers per rotation ("doomed_debris" = debris committed to re-entry).
    # Layers stop when they reach the clear target; the run ends when the last one does (or at the limit).
    t_end = max((r["t_stop"] for r in res), default=0.0)
    end_rot = max(1, min(len(res[0]["timeline"]) - 1, int(math.ceil(t_end / p_ref - 1e-9))))
    for r in res:
        r["timeline"] = r["timeline"][:end_rot + 1]
    n_rows = len(res[0]["timeline"])
    keys = ("remaining", "doomed", "remaining_dead", "doomed_dead", "reentered", "unknown", "known_untracked", "shots", "energy_J")
    timeline = []
    for k in range(n_rows):
        row = dict(rotation=res[0]["timeline"][k]["rotation"], t_h=res[0]["timeline"][k]["rotation"] * p_ref / 3600)
        for key in keys:
            row[key] = sum(r["timeline"][k][key] for r in res)
        row["doomed_debris"] = row["doomed"] - row["doomed_dead"]
        row["remaining_debris"] = row["remaining"] - row["remaining_dead"]
        row["energy_MWh"] = row.pop("energy_J") / 3.6e9
        timeline.append(row)

    def rot_to(tl, frac, total, key="doomed", sub=None):
        for row in tl:
            v = row[key] - (row[sub] if sub else 0)
            if total and v >= frac * total:
                return row["rotation"]
        return None

    T_run = max(t_end, 1.0)
    st_fire = np.concatenate([r["stations"]["fire_s"] for r in res])
    layer_rows = []
    for k, (lay, r) in enumerate(zip(layers, res)):
        a_k = alt[obj_off[k]:obj_off[k + 1]]
        d_k = r["doomed"]
        dead_k = r["kind"] == KIND_DEAD
        n_deb = int((~dead_k).sum())
        layer_rows.append(dict(
            layer=k, alt_km=lay["alt_km"], band_lo_km=lay["band_lo_km"], band_hi_km=lay["band_hi_km"],
            planes=lay["planes"], per_plane=lay["per_plane"], stations=lay["stations"],
            fragments=r["n"], debris=n_deb, dead=int(dead_k.sum()), untracked=int((~r["tracked"]).sum()),
            alt_min_km=_f(a_k.min()) if len(a_k) else None, alt_max_km=_f(a_k.max()) if len(a_k) else None,
            removed=int(d_k.sum()), removed_share=_f(d_k.mean()) if r["n"] else 1.0,
            debris_removed=int((d_k & ~dead_k).sum()), debris_share=_f((d_k & ~dead_k).sum() / n_deb) if n_deb else 1.0,
            dead_removed=int((d_k & dead_k).sum()),
            remaining=int((~d_k).sum()), remaining_heavy=int(((~d_k) & ~dead_k & (r["mass"] > 20)).sum()),
            rotations_to_50=rot_to(r["timeline"], 0.5, n_deb, "doomed", "doomed_dead"),
            rotations_to_90=rot_to(r["timeline"], 0.9, n_deb, "doomed", "doomed_dead"),
            rotations_to_99=rot_to(r["timeline"], 0.99, n_deb, "doomed", "doomed_dead"),
            shots=int(r["shots_total"]), energy_MWh=r["energy_J"] / 3.6e9,
            duty=_f(r["stations"]["fire_s"].mean() / T_run) if len(r["stations"]["fire_s"]) else 0.0,
            natural=r["natural"], compute_s=r["elapsed"],
            # "cleared": no debris (left) in the layer; "reached": clear target met; "not reached": time limit hit
            status=("cleared" if int((~d_k & ~dead_k).sum()) == 0 else ("reached" if r["reached"] else "not reached")),
            days_to_target=(r["t_stop"] / 86400 if r["reached"] else None), stop_days=r["t_stop"] / 86400,
            remaining_by_rotation=[row["remaining"] for row in r["timeline"]],
            remaining_debris_by_rotation=[row["remaining"] - row["remaining_dead"] for row in r["timeline"]],
        ))

    m_t, m_e = dg["m_true"], dg["m_est"]
    deb_det = dg["mat_true"] != INTACT
    err = np.abs(m_e / m_t - 1)
    fu = (~tracked) & known
    fused_err = np.abs(mass_est[fu & is_deb] / mass[fu & is_deb] - 1)
    left = ~doomed
    fired = doomed & (n_shots > 0)
    F = o["coupling_uN_per_W"] * 1e-6 * o["beam_power_kw"] * 1e3
    S_tot = int(st_off[-1])
    n_deb = int(is_deb.sum())
    n_dead = int(is_dead.sum())
    kinds = []
    for kk, name in enumerate(KINDS):
        for trk in (True, False):
            m = (kind == kk) & (tracked == trk)
            if m.any():
                kinds.append(dict(kind=name, tracked=trk, total=int(m.sum()), removed=int((m & doomed).sum()),
                                  found=int((m & known).sum()), mass_t=_f(mass[m].sum() / 1000),
                                  mass_removed_t=_f(mass[m & doomed].sum() / 1000), median_mass_kg=_f(np.median(mass[m]))))
    summary = dict(
        objects_total=N, fragments_total=n_deb, debris_total=n_deb, dead_total=n_dead, simulated=N,
        sampled=bool(pop["counts"]["share"] < 1), share=pop["counts"]["share"], weight=1.0 / pop["counts"]["share"],
        objects_full=pop["counts"]["total"],
        population=pop["counts"], kinds=kinds,
        tracked=int(tracked.sum()), untracked_total=int((~tracked).sum()), untracked_debris=int(((~tracked) & is_deb).sum()),
        layers=L, stations=S_tot, period_min=p_ref / 60, ref_alt_km=REF_ALT_KM, rotations=int(end_rot),
        target_clear=float(o["target_clear"]), max_days=float(o["max_days"]),
        target_reached=bool(all(r["reached"] for r in res)),
        days_to_target=(t_end / 86400 if all(r["reached"] for r in res) else None),
        rotations_to_target=rot_to(timeline, float(o["target_clear"]), n_deb, "doomed_debris"),
        layers_cleared=int(sum(1 for r in res if r["n_deb"] == 0 or int((~r["doomed"] & (r["kind"] != KIND_DEAD)).sum()) == 0)),
        days=T_run / 86400, force_N=F,
        removed=int(doomed.sum()), removed_share=_f(doomed.mean()) if N else 1.0, remaining=int(left.sum()),
        debris_removed=int((doomed & is_deb).sum()), debris_share=_f((doomed & is_deb).sum() / n_deb) if n_deb else 1.0,
        debris_remaining=int((left & is_deb).sum()),
        dead_removed=int((doomed & is_dead).sum()), dead_share=_f((doomed & is_dead).sum() / n_dead) if n_dead else None,
        mass_total_t=_f(mass.sum() / 1000), mass_removed_t=_f(mass[doomed].sum() / 1000),
        remaining_heavy=int((left & is_deb & (mass > 20)).sum()), natural=int(sum(r["natural"] for r in res)),
        rotations_to_50=rot_to(timeline, 0.5, n_deb, "doomed_debris"), rotations_to_90=rot_to(timeline, 0.9, n_deb, "doomed_debris"),
        rotations_to_99=rot_to(timeline, 0.99, n_deb, "doomed_debris"),
        untracked_detected=int(((~tracked) & known).sum()), untracked_removed=int(((~tracked) & doomed).sum()),
        # beam work for the whole population (each simulated target stands for 1/share real ones)
        shots=int(round(sum(r["shots_total"] for r in res) / pop["counts"]["share"])), passes=int(len(segments)),
        energy_MWh=sum(r["energy_J"] for r in res) / 3.6e9 / pop["counts"]["share"],
        mean_dv_per_fragment=_f(dv[fired & is_deb].mean()) if (fired & is_deb).any() else 0.0,
        mean_shots_per_fragment=_f(n_shots[fired & is_deb].mean()) if (fired & is_deb).any() else 0.0,
        mass_error_single_look=_f(np.median(err[deb_det])) if deb_det.any() else None,
        mass_error_single_look_dead=_f(np.median(err[~deb_det])) if (~deb_det).any() else None,
        mass_error_fused=_f(np.median(fused_err)) if len(fused_err) else None,
        reentry_days_median=_f(np.median((t_reentry[fired] - t_doom[fired]) / 86400)) if fired.any() else None,
        station_duty=_f(st_fire.mean() / T_run / pop["counts"]["share"]) if len(st_fire) else 0.0,
        layer_compute_s=max((r["elapsed"] for r in res), default=0.0),
    )
    bins = [0, 0.5, 2, 5, 20, 200, 1e12]
    names = ["< 0.5 kg", "0.5-2 kg", "2-5 kg", "5-20 kg", "20-200 kg", "> 200 kg"]
    summary["by_mass"] = [dict(cls=names[k], total=int(((mass >= bins[k]) & (mass < bins[k + 1])).sum()),
                               removed=int(((mass >= bins[k]) & (mass < bins[k + 1]) & doomed).sum())) for k in range(len(names))]
    stations = dict(
        a=np.concatenate([r["stations"]["a"] for r in res]).tolist(),
        i=np.concatenate([r["stations"]["i"] for r in res]).tolist(),
        raan=np.concatenate([r["stations"]["raan"] for r in res]).tolist(),
        M0=np.concatenate([r["stations"]["M0"] for r in res]).tolist(),
        plane=np.concatenate([r["stations"]["plane"] for r in res]).astype(int).tolist(),
        layer=np.concatenate([np.full(len(r["stations"]["a"]), k) for k, r in enumerate(res)]).astype(int).tolist(),
        fire_share=(st_fire / T_run).round(5).tolist(),
        shots=np.concatenate([r["stations"]["shots"] for r in res]).astype(int).tolist(),
    )
    files = dict(objects=dict(name="objects.bin", dtype="float32", cols=OBJ_COLS, rows=int(len(objects))),
                 segments=dict(name="segments.bin", dtype="float32", cols=SEG_COLS, rows=int(len(segments))),
                 shots=dict(name="shots.bin", dtype="int32", cols=SHOT_COLS, rows=int(len(shots))),
                 detections=dict(name="detections.bin", dtype="float32", cols=DET_COLS, rows=int(len(dets))),
                 catalogue_index=dict(name="catalogue_index.bin", dtype="int32", cols=["index"], rows=int(len(cat_index))))
    meta = dict(version=3, options=o, summary=summary, layers=layer_rows, timeline=timeline, stations=stations,
                materials=[m[0] for m in MATERIALS], kinds=KINDS, files=files)
    arrays = dict(objects=objects, segments=segments.astype(np.float32), shots=shots, detections=dets,
                  catalogue_index=cat_index.astype(np.int32))
    return meta, arrays


def write_run(out_dir: Path, meta: dict, arrays: dict):
    """Write the binaries first and meta.json last (its presence marks a finished run)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in arrays.items():
        (out_dir / f"{name}.bin").write_bytes(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<")).tobytes())
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, out_dir / "meta.json")


def read_meta(out_dir: Path) -> dict | None:
    f = Path(out_dir) / "meta.json"
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
