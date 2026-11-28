# Junk Jam: orbital debris simulator (Domain I · Challenge I)

PyTorch simulation + Three.js 3-D viewer for the **"Chain of Collapse"** hackathon brief:
*reduce the number of satellites that are destroyed or vulnerable to debris.*

It propagates all 500,000 objects from `satellites.csv`, predicts close approaches with
uncertainty and probability of collision, scores the risk to every active satellite in LEO,
MEO, GEO and the graveyard belt, decides what to do when small/medium/large debris comes across,
and projects the debris cascade 25 years ahead with and without our solution.

## Quick start

`satellites.csv` (55 MB) is not stored in git: copy it from the hackathon materials into the repo root first.

```powershell
pip install -r requirements.txt
python run_simulation.py      # ~1-2 min: report, figures, data for the viewer
python server.py              # opens http://localhost:8000
```

`run_simulation.py` must run once before the viewer (it writes `viz/data/`).
If the server is not running, any static web server on `viz/` shows the precomputed results
(sliders disabled).

### Running the beam network on an NVIDIA GPU

The beam network (every LEO target, minutes on the CPU) runs on a CUDA GPU when PyTorch can see one.
The plain `pip install torch` is CPU-only, so create a separate environment with the CUDA build
(about 2 GB to download, 5 GB installed; keep it on a drive with room):

```powershell
python -m venv .venv-gpu
.venv-gpu\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv-gpu\Scripts\python -m pip install numpy pandas matplotlib
.venv-gpu\Scripts\python server.py
```

Started like that, the Beam tab offers "Run on: GPU". Each layer then runs whole on the GPU (exact sharing of
station time, one process, little memory); on the CPU big layers are split into parallel chunks over the cores.
Measured on a laptop with an RTX 4060: 1 layer, 60 stations, 100 orbits, 378,066 targets takes about 5.4 minutes
either way, because the minute-by-minute fire control runs on the CPU in both cases (the GPU speeds up
propagating and screening every object). `JUNKJAM_DEVICE=cpu` or `=cuda` overrides the choice.

## What's where

```
satellites.csv                  ISO catalogue (given)
run_simulation.py               batch run: writes results/REPORT.md, results/figures/, viz/data/
server.py                       viewer + JSON API (standard library HTTP server)
sim/
  config.py                     ALL parameters: ranges, help text, which outputs they affect
  data.py                       CSV to orbital elements, sizes, hard-body radii, dataset findings
  orbits.py                     PyTorch propagators: Kepler+J2+drag (batched), RK4 full force model
  uncertainty.py                covariance growth model, Monte-Carlo via autograd Jacobian
  conjunction.py                screening of one satellite vs the catalogue, Pc in the B-plane
  risk.py                       fleet risk (flux model), avoidance Monte-Carlo, ADR target ranking
  kessler.py                    25-year shell model of the cascade + autograd ADR optimisation
  policy.py                     the debris response playbook (small / medium / large)
  encounter.py                  encounter lab: one close approach, decision, burn planning
  launch.py                     launch planner: trajectory, launch-window screening, survival per phase/band
  beam.py                       plasma-beam network: LiDAR mass estimates, beam shots, shell clearing
  service.py                    caching layer used by server and batch runner
viz/                            Three.js viewer (index.html, js/, css/)
docs/
  SOLUTION_OVERVIEW.md          the solution, numbers, pitch plan, team split, Q&A
  ASSUMPTIONS.md                every modelling assumption with ID and slider
  LEGISLATION_AND_COMPANY_ASSUMPTIONS.md   law, ISO powers, fees, liability, operators
  DEBRIS_RESPONSE_PLAYBOOK.md   what to do for small / medium / large debris
results/                        generated report and figures
```

## Using the viewer

- **Globe:** every dot is a catalogued object propagated on the GPU. Colour by status / band /
  size / risk / tracking; filter by band, status, size; LEO altitude is exaggerated 3× by default
  (slider) so the thin LEO shell is readable.
- **Click a dot** to analyse it with PyTorch: orbit, angles, uncertainty growth, Monte-Carlo cloud
  (magnified with "Uncertainty ×"), and every close approach in the horizon with Pc and action.
  Click a conjunction to jump the clock to its closest approach.
- **Layer bar** (top-left of the globe): switch objects, focus, orbit, uncertainty, approaches, bands and labels
  on or off. **Focus** fades everything except the selected satellite; **✨ Clean** shows only Earth, the
  satellite and its orbit. The Object tab opens with a labelled 3-D close-up of the satellite and what each part does.
- **Left panel:** all simulation parameters. Each one lists the results it changes; changed results
  get a yellow dot until you press **Recompute**. **Baseline** switches all solution levers off.
- **Right panel:** Overview, Object, Risk, Future (cascade), Encounter lab, Removal (ADR targets) and Launch.
- **Launch:** pick a destination (LEO, SSO, MEO, GEO, graveyard) and a launch site. PyTorch scans every launch
  slot against the tracked catalogue, flies the ascent, parking orbit, transfer and final orbit, and reports the
  survival % per phase and per band. The globe switches to a launch view (rocket, trajectory, burns) with a live
  **side view** of every band underneath. Click or drag in the side view to scrub through the flight.
- **Beam network:** plasma-beam stations in altitude layers across all of LEO (538 by default; any number from 1 up). Every LEO debris
  object and dead satellite in the CSV is a target with its CSV mass and altitude, plus added untracked debris
  (a multiple of the tracked debris, with random masses): 378,066 targets, none sampled. Stations find untracked
  objects with LiDAR and a camera (size, material, mass estimate shared over the network) and fire beam pulses that
  slow each target until it falls and burns up. Pick a layer, show debris or dead satellites, follow the busiest
  station, or change the targets and the network and press Run (a few minutes, with progress per layer).
  For a quicker run lower "Share of targets simulated" (a random sample of every group; 10% runs about
  10 times faster) or the number of orbits.
  `run_simulation.py` reuses the default run in `viz/data/beam_default/`; add `--rerun-beam` to recompute it.

## 3-D model of the station (Blender)

`models/blender/plasma_beam_station.blend` is a detailed model of one hybrid station, built by
`models/blender/build_plasma_station.py` (run it in Blender 5.x to rebuild or tweak it):

- **Plasma beam director:** 250 kW pulsed laser ablation telescope on an azimuth / elevation gimbal, laser head,
  pulse-power capacitor bank, LiDAR + camera head, optical crosslinks for the network.
- **Propulsion:** two Hall-effect thrusters (xenon) with cathodes, eight RCS quads, xenon tanks.
- **Power and thermal:** two high-efficiency solar wings (multi-junction cells, about 40%), dorsal radiators.
- **Electrodynamic tether (hybrid):** deployer reel, plasma contactor (hollow cathode), 5 km aluminium tape tether
  (insulated top, bare collecting part; 120 m modelled) and an end mass with its own cathode. Current in the tether
  gives propellant-free thrust (reboost against the beam recoil and drag) and a de-orbit option at end of life.

Renders (EEVEE) are in `models/renders/`; `python models/blender/label_renders.py` writes the labelled versions.

## Changing parameters in the batch run

```powershell
python run_simulation.py --set adr_per_year=600 --set shield_fraction=0.8
python run_simulation.py --quick     # skip demo-satellite search and RK4 validation
```

Parameter names are the `key` fields in `sim/config.py`.

## Headline results (defaults)

| | Business as usual | With solution |
|---|---:|---:|
| Active satellites destroyed / year (today) | 467 | 206 |
| Vulnerable satellites (P(loss) > 0.5%/yr) | 32,361 | 9,176 |
| Destroyed over 25 years | 35,510 | 12,717 |
| Catalogue fragments in year 25 | 2.15 M | 0.85 M |

See `results/REPORT.md` for the full output and `docs/ASSUMPTIONS.md` for what these numbers rest on.
