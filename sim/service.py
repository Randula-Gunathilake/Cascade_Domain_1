"""
High-level service used by both the HTTP server and the batch runner.

Holds the catalogue and pre-computed environment in memory and exposes one
method per UI panel.  Results are cached by the parameters they depend on.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .config import PARAM_SCHEMA, BASELINE_OVERRIDES, SimParams
from .conjunction import screen_target
from .data import BANDS, ROOT, SIZES, STATUSES, load_catalog, summarize
from .encounter import PRESETS, run_encounter
from .kessler import ShellModel, project
from .launch import SITES, TARGETS, plan_launch
from . import beam as beam_net
from .orbits import RE
from .risk import Environment, adr_targets, cam_tradeoff_curve, fleet_risk
from .uncertainty import monte_carlo_cloud

VIZ_DATA = ROOT / "viz" / "data"


def _clean(o):
    """Make results JSON-safe (no NaN/Inf, no tensors)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, torch.Tensor):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, np.integer)):
        o = o.item()
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    return o


def _round(o, sig=7):
    """Round floats to `sig` significant digits (keeps big playback payloads small)."""
    if isinstance(o, dict):
        return {k: _round(v, sig) for k, v in o.items()}
    if isinstance(o, list):
        return [_round(v, sig) for v in o]
    if isinstance(o, float):
        return float(f"{o:.{sig}g}")
    return o


class LRU(OrderedDict):
    def __init__(self, n=24):
        super().__init__()
        self.n = n

    def get_or(self, key, fn):
        if key in self:
            self.move_to_end(key)
            return self[key]
        v = fn()
        self[key] = v
        if len(self) > self.n:
            self.popitem(last=False)
        return v


def _key(p: SimParams, keys=None):
    d = p.to_dict() if keys is None else p.subset(keys)
    return json.dumps(d, sort_keys=True)


class SimService:
    def __init__(self, verbose=True):
        t = time.time()
        self.cat = load_catalog(verbose=verbose)
        self.env = Environment(self.cat)
        self.shells = ShellModel(self.env)
        self.lock = threading.Lock()
        self.cache = LRU(48)
        self._warm_logits = None
        self.beam_jobs = {}
        self.beam_lock = threading.Lock()
        self.beam_pool = ThreadPoolExecutor(max_workers=1)      # one beam run at a time (it uses every core)
        self.summary = summarize(self.cat)
        if verbose:
            print(f"[service] ready in {time.time() - t:.1f}s")

    def warm_up(self):
        """Prime the autograd optimiser in the background so the first Recompute is fast."""
        def job():
            try:
                self.projection(SimParams())
            except Exception as e:  # pragma: no cover
                print("[service] warm-up failed:", e)
        threading.Thread(target=job, daemon=True).start()

    # ------------------------------------------------------------------
    def schema(self):
        return dict(params=PARAM_SCHEMA, baseline_overrides=BASELINE_OVERRIDES)

    def get_summary(self):
        return _clean(self.summary)

    def resolve(self, ident) -> int:
        if ident is None:
            raise KeyError("no object given")
        if isinstance(ident, int) or (isinstance(ident, str) and ident.isdigit()):
            return int(ident)
        return self.cat.find(str(ident).strip().upper())

    # ------------------------------------------------------------------
    def environment(self, p: SimParams):
        def run():
            with self.lock:
                sol = fleet_risk(self.env, p)
                base = fleet_risk(self.env, p.baseline(), with_detail=False)
                adr = adr_targets(self.env, p)
                curve = cam_tradeoff_curve(p)
                dens = self.env.density_profile()
            return _clean(dict(solution=sol, baseline=base, adr=adr, cam_tradeoff=curve, density=dens))
        return self.cache.get_or(("env", _key(p)), run)

    def projection(self, p: SimParams):
        def run():
            with self.lock:
                out = project(self.shells, p, warm=self._warm_logits)
                if out.get("_logits") is not None:
                    self._warm_logits = out["_logits"]
                out["lever_sensitivity"] = self.lever_sensitivity(p)
            return _clean(out)
        return self.cache.get_or(("proj", _key(p)), run)

    def object_info(self, ident, p: SimParams, screen=True):
        idx = self.resolve(ident)
        cat = self.cat

        def run():
            with self.lock:
                el1 = cat.el.index(torch.tensor([idx]))
                row = cat.df.iloc[idx]
                mc = monte_carlo_cloud(el1, int(cat.band[idx]), int(cat.size[idx]), p)
                sc = screen_target(cat, idx, p) if screen else None
                n = math.sqrt(398600.4418 / float(el1.a[0]) ** 3)
            info = dict(
                index=idx, id=row.satellite_id, status=row.status, band=row.orbital_band, size=row.size_class,
                operator=row.origin, purpose=row.purpose, launch_year=int(row.launch_year),
                lifespan_years=int(row.lifespan_years), mass_kg=float(row.mass_kg), tracked=bool(row.tracked),
                elements=dict(a_km=float(el1.a[0]), alt_km=float(row.altitude_km), e=float(row.eccentricity),
                              i_deg=float(row.inclination_deg), raan_deg=float(row.raan_deg),
                              argp_deg=0.0, true_anomaly_deg=float(row.true_anomaly_deg),
                              mean_anomaly_deg=math.degrees(float(el1.M0[0])) % 360,
                              perigee_km=float(row.perigee_km), apogee_km=float(row.apogee_km),
                              period_min=2 * math.pi / n / 60, radius_m=float(row.radius_m),
                              ballistic_coeff=float(el1.bc[0])),
                uncertainty=mc, screening=sc,
            )
            return _clean(info)
        return self.cache.get_or(("obj", idx, screen, _key(p)), run)

    def encounter(self, ident, size_class, p: SimParams, lead_h=24.0, miss_m=120.0, angle_deg=85.0,
                  tracked=None, shielded=None):
        idx = self.resolve(ident)
        key = ("enc", idx, size_class, lead_h, miss_m, angle_deg, tracked, shielded, _key(p))

        def run():
            with self.lock:
                now = run_encounter(self.cat, idx, size_class, p, lead_h, miss_m, angle_deg, tracked, shielded)
                base = run_encounter(self.cat, idx, size_class, p.baseline(), lead_h, miss_m, angle_deg, tracked,
                                     False if shielded is None else shielded)
            return _clean(dict(solution=now, baseline=base))
        return self.cache.get_or(key, run)

    def launch(self, p: SimParams, opts: dict):
        allowed = {"target", "site", "target_alt", "target_inc", "parking_alt", "window_start_h", "window_min",
                   "window_step_min", "sc_radius_m", "sc_mass_kg", "shielded", "vehicle_reliability",
                   "burn_reliability", "close_km", "closure_km"}
        kw = {k: v for k, v in (opts or {}).items() if k in allowed and v is not None}
        for k in ("window_min", "window_step_min"):
            if k in kw:
                kw[k] = float(kw[k])
        kw["window_min"] = min(kw.get("window_min", 60.0), 240.0)
        kw["window_step_min"] = max(kw.get("window_step_min", 3.0), 1.0)
        key = ("launch", json.dumps(kw, sort_keys=True), _key(p))

        def run():
            with self.lock:
                return _clean(plan_launch(self.env, p, **kw))
        return self.cache.get_or(key, run)

    def launch_options(self):
        return dict(sites=SITES, targets=TARGETS)

    # ---- plasma-beam network: long runs (minutes) go to a background job, results are cached on disk
    def _beam_dir(self, o: dict, key: str) -> Path:
        if o == beam_net.normalise({}):
            return VIZ_DATA / "beam_default"
        return VIZ_DATA / "beam_runs" / key

    def _beam_reply(self, key, job=None, out_dir=None):
        out_dir = out_dir or (job or {}).get("dir")
        base = out_dir.relative_to(VIZ_DATA.parent).as_posix() + "/" if out_dir else None
        if job is None:
            return dict(status="done", key=key, base=base)
        return dict(status=job["status"], key=key, base=base, progress=job["progress"], error=job["error"],
                    elapsed_s=round(time.time() - job["started"], 1), layers=job["layers"])

    def beam(self, opts: dict | None = None):
        """Start (or look up) a plasma-beam network run over every LEO debris object and dead satellite.
        Returns {status: done|queued|running|error, key, base, progress}; the playback files live in base."""
        o = beam_net.normalise(opts)
        key = beam_net.run_key(o)
        out_dir = self._beam_dir(o, key)
        if beam_net.read_meta(out_dir) is not None:
            return self._beam_reply(key, out_dir=out_dir)
        with self.beam_lock:
            job = self.beam_jobs.get(key)
            if job is None or job["status"] == "error":
                job = dict(status="queued", progress=[0.0] * o["layers"], error=None, started=time.time(),
                           layers=o["layers"], dir=out_dir)
                self.beam_jobs[key] = job
                self.beam_pool.submit(self._beam_job, key, o, out_dir)
        return self._beam_reply(key, job)

    def _beam_job(self, key, o, out_dir):
        job = self.beam_jobs[key]
        job["status"] = "running"
        job["started"] = time.time()

        def prog(p):
            job["progress"] = [round(float(x), 4) for x in p]
        try:
            beam_net.simulate(self.cat, o, out_dir=out_dir, progress=prog)
            job["progress"] = [1.0] * o["layers"]
            job["status"] = "done"
            print(f"[service] beam run {key} done in {time.time() - job['started']:.0f} s")
        except Exception as e:  # pragma: no cover
            import traceback
            traceback.print_exc()
            job["status"], job["error"] = "error", str(e)

    def beam_status(self, key: str):
        job = self.beam_jobs.get(key)
        if job is not None:
            return self._beam_reply(key, job)
        out_dir = VIZ_DATA / "beam_runs" / key
        if beam_net.read_meta(out_dir) is not None:
            return self._beam_reply(key, out_dir=out_dir)
        return dict(status="unknown", key=key)

    def beam_defaults(self):
        gpu = torch.cuda.is_available()
        return dict(defaults=beam_net.DEFAULTS, limits=beam_net.LIMITS, materials=[m[0] for m in beam_net.MATERIALS],
                    kinds=beam_net.KINDS, ref_alt_km=beam_net.REF_ALT_KM, gpu_available=gpu,
                    gpu_name=torch.cuda.get_device_name(0) if gpu else None)

    def lever_sensitivity(self, p: SimParams):
        """One lever at a time on top of business-as-usual: satellites saved over the projection."""
        base = p.baseline()
        levers = {
            "Space-based sensor network": dict(sensor_upgrade=p.sensor_upgrade),
            "In-orbit shield kits": dict(shield_fraction=p.shield_fraction),
            "Active Debris Removal": dict(adr_per_year=p.adr_per_year),
            "Disposal compliance (law)": dict(pmd_compliance=p.pmd_compliance),
            "Laser nudging": dict(laser_nudge=p.laser_nudge),
        }
        run = lambda q: float(self.shells.run(q, dt=0.5, record=False)["cum_lost"])
        base_lost = run(base)
        rows = [dict(lever=k, saved=base_lost - run(base.replace(**kw))) for k, kw in levers.items()]
        full = run(p)
        return dict(baseline_lost=base_lost, all_levers_lost=full, levers=rows)

    # ------------------------------------------------------------------
    def export_objects(self, force=False):
        """Binary point cloud for the GPU viewer: float32 rows
        [a_km, e, i, raan, argp, M0, code, catalogue_index] in random order."""
        VIZ_DATA.mkdir(parents=True, exist_ok=True)
        path = VIZ_DATA / "objects.bin"
        meta_path = VIZ_DATA / "objects_meta.json"
        if path.exists() and meta_path.exists() and not force:
            return path
        cat = self.cat
        n = len(cat)
        g = torch.Generator().manual_seed(42)
        perm = torch.randperm(n, generator=g)
        el = cat.el
        code = cat.band * 1 + cat.status * 4 + cat.size * 16 + cat.tracked.to(torch.int64) * 64
        arr = torch.stack([el.a, el.e, el.i, el.raan, el.argp, torch.remainder(el.M0, 2 * math.pi),
                           code.to(torch.float64), torch.arange(n, dtype=torch.float64)], -1)[perm]
        arr.to(torch.float32).numpy().tofile(path)
        ids = cat.df["satellite_id"].values
        meta = dict(count=n, stride=8, fields=["a_km", "e", "i_rad", "raan_rad", "argp_rad", "M0_rad", "code", "index"],
                    code_bits=dict(band="code % 4", status="(code >> 2) % 4", size="(code >> 4) % 4",
                                   tracked="(code >> 6) % 2"),
                    bands=BANDS, statuses=STATUSES, sizes=SIZES, epoch="2199-01-01T00:00:00Z", earth_radius_km=RE,
                    id_prefix="SAT-", id_digits=len(ids[0]) - 4)
        meta_path.write_text(json.dumps(meta, indent=1))
        return path
