// Junk Jam viewer: wires the 3-D scene, the parameter panel and the PyTorch API together.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DRenderer, CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { api, b64ToBytes, b64ToInt32 } from "./api.js";
import { ObjectCloud, PALETTE, BANDS, STATUSES, SIZES } from "./cloud.js";
import { RE, KM, positionAt, orbitTrack, toScene, offsetToScene, gmst, fmtTime, exaggerate } from "./kepler.js";
import { makeEarth, makeSatellite, makeDebris, makeStation, makeTug, screenScale } from "./models.js";
import { ParamPanel, $, $$, fmtNum } from "./ui.js";
import { renderOverview, renderObject, renderRisk, renderFuture, renderADR, renderEncounter, renderEncounterResult, renderLaunch, renderBeam } from "./tabs.js";
import { BeamView, SensorFeed } from "./beamview.js";
import { EncounterLab } from "./lab.js";
import { LaunchView, SideView } from "./launchview.js";
import { CloseUp } from "./closeup.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";

// ------------------------------------------------------------------ renderer & scene
const root = $("#three-root");
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
root.appendChild(renderer.domElement);
const labelRenderer = new CSS2DRenderer();
labelRenderer.domElement.style.position = "absolute";
labelRenderer.domElement.style.inset = "0";
$("#labels-root").appendChild(labelRenderer.domElement);
const labLabelRenderer = new CSS2DRenderer();
labLabelRenderer.domElement.style.position = "absolute";
labLabelRenderer.domElement.style.inset = "0";
labLabelRenderer.domElement.style.display = "none";
$("#labels-root").appendChild(labLabelRenderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x02040a);
const camera = new THREE.PerspectiveCamera(45, 1, 0.0005, 5000);
camera.position.set(28, 18, 42);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.minDistance = 0.002;
controls.maxDistance = 400;
scene.add(new THREE.AmbientLight(0x9fb3c8, 0.35));
const sun = new THREE.DirectionalLight(0xffffff, 2.4);
sun.position.set(80, 25, 40);
scene.add(sun);

// stars
{
  const n = 5000, pos = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const u = Math.random() * 2 - 1, th = Math.random() * Math.PI * 2, r = 1500;
    const s = Math.sqrt(1 - u * u);
    pos.set([r * s * Math.cos(th), r * u, r * s * Math.sin(th)], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  scene.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0x8899bb, size: 1.2, sizeAttenuation: false })));
}

const earth = makeEarth(RE * KM);
scene.add(earth);

const lab = new EncounterLab(renderer.domElement);
const launchView = new LaunchView(scene, earth);
const sideView = new SideView($("#sideview"), (u) => { launchView.u = u; });
const beamView = new BeamView(scene, earth);

// ------------------------------------------------------------------ state
const SPEEDS = [1, 10, 60, 600, 3600, 21600];
const app = {
  state: { summary: null, env: null, proj: null, object: null, demos: [], selected: null,
           enc: { size: "medium", lead_h: 24, miss_m: 120, angle_deg: 85, result: null } },
  panel: null,
  simT: 0, playing: true, speed: 60, exag: 3, umag: 40, follow: false, useJ2: true,
  // what the main 3-D view shows (layer bar at the top of the globe)
  layers: { objects: true, focus: true, orbit: true, uncert: true, conj: true, shells: true, labels: true },
  uncSnap: -1,          // which uncertainty snapshot to draw (-1 = end of the prediction horizon)
};
const closeUp = new CloseUp();
app.closeUp = closeUp;
app.beamCloseUp = new CloseUp();
app.beamCloseUp.set("beamstation", { caption: "Plasma beam station" });
app.sensorFeed = new SensorFeed(document.createElement("canvas"));
beamView.onDetection = (det) => app.sensorFeed.show(det);
window.junkjam = app;   // handy for debugging in the console

let cloud = null;
const shells = new THREE.Group();
scene.add(shells);
const selGroup = new THREE.Group();    // selected object: model + orbit line
const uncGroup = new THREE.Group();    // uncertainty clouds
const conjGroup = new THREE.Group();   // conjunction markers
scene.add(selGroup, uncGroup, conjGroup);

function label(text, cls = "label3d") {
  const d = document.createElement("div");
  d.className = cls;
  d.textContent = text;
  return new CSS2DObject(d);
}

// ------------------------------------------------------------------ band shells
function buildShells() {
  shells.clear();
  const ex = app.exag;
  const sc = (alt) => (RE + alt) * exaggerate(RE + alt, ex) * KM;
  const sphere = (alt, color, opacity) => new THREE.Mesh(new THREE.SphereGeometry(sc(alt), 64, 32),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide }));
  const ring = (alt, color, opacity = 0.6, dashed = false) => {
    const pts = [];
    for (let k = 0; k <= 256; k++) { const a = (k / 256) * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a) * sc(alt), 0, Math.sin(a) * sc(alt))); }
    const g = new THREE.BufferGeometry().setFromPoints(pts);
    const m = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 0.6, gapSize: 0.4, transparent: true, opacity })
      : new THREE.LineBasicMaterial({ color, transparent: true, opacity });
    const l = new THREE.Line(g, m);
    if (dashed) l.computeLineDistances();
    return l;
  };
  shells.add(sphere(2000, 0x60a5fa, 0.045));
  shells.add(ring(2000, 0x60a5fa, 0.5, true));
  shells.add(ring(20200, 0xc084fc, 0.35, true));
  shells.add(ring(35786, 0x34d399, 0.8));
  shells.add(ring(36000, 0xf472b6, 0.4, true));
  shells.add(ring(37000, 0xf472b6, 0.4, true));
  const addLabel = (txt, alt, ang = 0.4, y = 0) => {
    const l = label(txt, "label3d small");
    l.position.set(Math.cos(ang) * sc(alt), y, Math.sin(ang) * sc(alt));
    shells.add(l);
  };
  addLabel("LEO", 2000, 0.9, 1.2);
  addLabel("MEO", 20200, 0.6);
  addLabel("GEO", 35786, 0.25);
  addLabel("Graveyard", 37000, -0.25, 1.5);
  applyLayers();
}

// ------------------------------------------------------------------ layers (what the globe shows)
let lineMats = [];
function applyLayers() {
  const L = app.layers;
  const hasSel = app.state.selected !== null;
  if (cloud) {
    cloud.points.visible = L.objects;
    cloud.uniforms.uFocus.value = L.focus && hasSel ? 1 : 0;
  }
  setVis([shells], L.shells);
  setVis([uncGroup], L.uncert);
  setVis([conjGroup], L.conj);
  if (orbitLine) orbitLine.visible = L.orbit;
  if (!lab.active && !launchView.active) labelRenderer.domElement.style.display = L.labels ? "" : "none";
  $$("#layerbar .layer").forEach((b) => b.classList.toggle("on", !!L[b.dataset.layer]));
  if (beamView.active) {             // the beam view draws its own shell and fragments
    if (cloud) cloud.points.visible = false;
    setVis([shells, selGroup, uncGroup, conjGroup], false);
  }
}

// ------------------------------------------------------------------ legend & filters
function buildLegend() {
  const m = cloud ? cloud.uniforms.uColorMode.value : 0;
  const el = $("#legend");
  const items = (names, cols) => names.map((n, i) => `<div class="item"><span class="sw" style="background:${cols[i]}"></span>${n}</div>`).join("");
  let html = "";
  if (m === 0) html = items(["active satellite", "dead satellite", "debris fragment"], PALETTE.status);
  if (m === 1) html = items(BANDS, PALETTE.band);
  if (m === 2) html = items(["small (fragments)", "medium", "large (over 1 m)"], PALETTE.size);
  if (m === 3) html = `<div>Active satellites: annual P(destroyed)</div><div class="grad"></div><div style="display:flex;justify-content:space-between" class="mono"><span>1e-7</span><span>1e-4</span><span>1e-1</span></div><div class="muted">grey = not active</div>`;
  if (m === 4) html = items(["untracked (lost)", "tracked"], PALETTE.tracking);
  html += `<div class="item"><span class="sw" style="background:#fff;box-shadow:0 0 6px #38bdf8"></span>selected object</div>`;
  html += `<div class="legend-hint">Click a dot to select it. Drag to rotate, scroll to zoom.</div>`;
  el.innerHTML = html;
}

function chipRow(el, names, colors, uniform) {
  el.innerHTML = names.map((n, i) => `<span class="chip on" data-b="${i}"><span class="sw" style="background:${colors[i]}"></span>${n}</span>`).join("");
  $$(".chip", el).forEach((c) => (c.onclick = () => {
    c.classList.toggle("on");
    let mask = 0;
    $$(".chip", el).forEach((x) => { if (x.classList.contains("on")) mask |= 1 << +x.dataset.b; });
    if (cloud) cloud.uniforms[uniform].value = mask;
  }));
}

function wireViewControls() {
  const vc = $("#view-controls");
  const setVC = (collapsed) => { vc.classList.toggle("collapsed", collapsed); $("#vc-toggle").classList.toggle("on", !collapsed); };
  $("#vc-toggle").onclick = () => setVC(!vc.classList.contains("collapsed"));
  if (root.clientWidth < 900) setVC(true);
  chipRow($("#filter-band"), BANDS, PALETTE.band, "uBandMask");
  chipRow($("#filter-status"), STATUSES, PALETTE.status, "uStatusMask");
  chipRow($("#filter-size"), SIZES, PALETTE.size, "uSizeMask");
  $("#color-mode").onchange = (e) => { cloud.uniforms.uColorMode.value = +e.target.value; buildLegend(); };
  $("#filter-tracked").onchange = (e) => { cloud.uniforms.uTrackedMode.value = +e.target.value; };
  $("#density").oninput = (e) => { cloud.setFraction(+e.target.value); $("#density-v").textContent = Math.round(e.target.value * 100) + "%"; };
  $("#exag").oninput = (e) => { app.exag = +e.target.value; cloud.uniforms.uExag.value = app.exag; $("#exag-v").textContent = app.exag + "x"; buildShells(); rebuildSelection3D(); launchView.rebuild(app.exag); };
  $("#psize").oninput = (e) => { cloud.uniforms.uPointSize.value = +e.target.value; };
  $("#umag").oninput = (e) => { app.umag = +e.target.value; $("#umag-v").textContent = app.umag + "x"; rebuildSelection3D(); };
  $$("#layerbar .layer").forEach((b) => (b.onclick = () => { app.layers[b.dataset.layer] = !app.layers[b.dataset.layer]; applyLayers(); }));
  $("#btn-clean").onclick = () => {
    const clean = !app.cleanView;
    app.cleanView = clean;
    Object.assign(app.layers, clean
      ? { objects: true, focus: true, orbit: true, uncert: false, conj: false, shells: false, labels: true }
      : { objects: true, focus: true, orbit: true, uncert: true, conj: true, shells: true, labels: true });
    $("#btn-clean").textContent = clean ? "Show details" : "Clean view";
    applyLayers();
  };
  $("#show-j2").onchange = (e) => { app.useJ2 = e.target.checked; cloud.uniforms.uJ2.value = app.useJ2 ? 1 : 0; rebuildSelection3D(); };
  $("#btn-play").onclick = () => { app.playing = !app.playing; $("#btn-play").textContent = app.playing ? "Pause" : "Play"; };
  $("#btn-epoch").onclick = () => { app.simT = 0; };
  $("#speed").oninput = (e) => { app.speed = SPEEDS[+e.target.value]; $("#speed-v").textContent = app.speed + "x"; };
  $("#scrub").oninput = (e) => { app.simT = +e.target.value * 3600; };
  $("#btn-focus").onclick = () => { app.follow = !app.follow; $("#btn-focus").classList.toggle("on", app.follow); if (app.follow && app.state.selected !== null) flyTo(selectedScenePos(), 1.2); };
  $("#btn-earth").onclick = () => { app.follow = false; $("#btn-focus").classList.remove("on"); flyCamera(new THREE.Vector3(28, 18, 42), new THREE.Vector3()); };
  $("#btn-toggle-left").onclick = () => { document.body.classList.toggle("no-left"); resize(); };
  $("#btn-toggle-right").onclick = () => { document.body.classList.toggle("no-right"); resize(); };
  $("#btn-help").onclick = () => $("#help").classList.remove("hidden");
  $("#help-close").onclick = () => $("#help").classList.add("hidden");
  $("#btn-lab-exit").onclick = () => exitLab();
  $("#lv-play").onclick = () => {
    if (launchView.u >= 1) launchView.u = 0;
    launchView.playing = !launchView.playing;
    $("#lv-play").textContent = launchView.playing ? "Pause" : "Play";
  };
  $("#lv-restart").onclick = () => { launchView.u = 0; launchView.playing = true; $("#lv-play").textContent = "Pause"; };
  $("#lv-speed").onchange = (e) => { launchView.speed = +e.target.value; };
  $("#lv-follow").onchange = (e) => { app.launchFollow = e.target.checked; };
  $("#lv-exit").onclick = () => exitLaunch();
  $("#bv-play").onclick = () => {
    if (beamView.progress() >= 1) beamView.seek(0);
    beamView.playing = !beamView.playing;
    $("#bv-play").textContent = beamView.playing ? "Pause" : "Play";
  };
  $("#bv-restart").onclick = () => { beamView.seek(0); beamView.playing = true; $("#bv-play").textContent = "Pause"; };
  $("#bv-speed").onchange = (e) => { beamView.speed = +e.target.value; };
  $("#bv-scrub").oninput = (e) => beamView.seek(+e.target.value);
  $("#bv-view").onchange = (e) => {
    beamView.followStation = e.target.value === "follow" ? beamView.busiestStation() : -1;
    if (beamView.followStation >= 0) {
      if (beamView.speed > 600) { beamView.speed = 300; $("#bv-speed").value = "300"; }
      flyTo(beamView.stPos[beamView.followStation].clone(), 1.1);
    } else flyCamera(beamHome(), new THREE.Vector3());
  };
  $("#bv-layer").onchange = (e) => {
    beamView.setLayer(+e.target.value);
    if (beamView.followStation >= 0) {
      beamView.followStation = beamView.busiestStation();
      flyTo(beamView.stPos[beamView.followStation].clone(), 1.1);
    }
  };
  $("#bv-kinds").onchange = (e) => beamView.setKindMask(+e.target.value);
  $("#bv-height").onchange = (e) => {
    app.beamExag = +e.target.value;
    beamView.rebuild(app.beamExag);
    if (beamView.followStation < 0) flyCamera(beamHome(), new THREE.Vector3());
  };
  $("#bv-exit").onclick = () => exitBeam();
  $$("#tabs button").forEach((b) => (b.onclick = () => app.showTab(b.dataset.tab)));
  // click-to-pick (ignore drags)
  let down = null;
  renderer.domElement.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener("pointerup", (e) => {
    if (!down || lab.active || launchView.active || !cloud) return;
    if (Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) return;
    const rect = renderer.domElement.getBoundingClientRect();
    const ndc = { x: ((e.clientX - rect.left) / rect.width) * 2 - 1, y: -((e.clientY - rect.top) / rect.height) * 2 + 1 };
    const idx = cloud.pick(ndc, camera, rect.width, rect.height, app.simT);
    if (idx !== null) app.select(idx);
  });
}

app.showTab = (name) => {
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === "tab-" + name));
  if (name === "encounter") renderEncounter(app);
  if (name === "beam") {
    if (app.beamState.gpu === undefined) {           // ask the server once whether it can use a GPU
      app.beamState.gpu = null;
      api.beamDefaults().then((d) => { app.beamState.gpu = d?.gpu_available ? d.gpu_name || "available" : null; if (!app.beamState.loading) renderBeam(app); })
        .catch(() => {});
    }
    renderBeam(app);
    if (!app.beamState.result && !app.beamState.loading) app.runBeam();
    else if (app.beamState.result && !beamView.active) app.enterBeam(app.beamState.result);
  }
  if (name === "launch") {
    renderLaunch(app);
    if (!app.launchState.result && !app.launchState.loading) app.planLaunch();
    else if (app.launchState.result && !launchView.active) app.enterLaunch(app.launchState.result, false);
  }
};

// ------------------------------------------------------------------ plasma-beam network
const BEAM_DEFAULTS = {
  include_dead: 1, untracked_multiple: 1, untracked_mass_median_kg: 2, untracked_mass_sigma: 1.3, untracked_seed: 11,
  layers: 9, stations_total: 540, allocation: "debris", inclination_deg: 82, phasing: 1,
  beam_power_kw: 250, coupling_uN_per_W: 60, beam_range_km: 200, divergence_urad: 0.3, slew_s: 4, min_dwell_s: 2, retro_min: 0.3,
  fire_rounds: 3, lidar_range_km: 250, lidar_size_sigma: 0.08, classify_accuracy: 0.85, target_perigee_km: 200, target_clear: 0.9, max_days: 60,
  step_s: 60, seed: 7, compute: "cpu", target_share: 1,
};
app.beamState = { opts: { ...BEAM_DEFAULTS }, defaults: { ...BEAM_DEFAULTS }, result: null, loading: false, error: "", progress: null };
app.beamExag = 1;                                    // the beam view shows true CSV altitudes by default
const beamHome = () => (app.beamExag >= 2 ? new THREE.Vector3(15, 13, 24) : new THREE.Vector3(13, 11, 20.5));

app.runBeam = async () => {
  const B = app.beamState;
  B.loading = true; B.error = ""; B.progress = null;
  renderBeam(app);
  try {
    const isDefault = Object.keys(B.defaults).every((k) => B.opts[k] === B.defaults[k]);
    const onProgress = (p, status, secs) => { B.progress = { p, status, secs }; app.updateBeamProgress?.(); };
    B.result = isDefault ? await api.beamPrecomputed().catch(() => api.beam({ ...B.opts }, onProgress))
                         : await api.beam({ ...B.opts }, onProgress);
    B.loading = false;
    app.sensorFeed.det = null;
    renderBeam(app);
    app.enterBeam(B.result);
  } catch (e) {
    B.loading = false; B.error = e.message;
    renderBeam(app);
  }
};

app.enterBeam = (res) => {
  if (lab.active) exitLab();
  if (launchView.active) exitLaunch();
  document.body.classList.add("beam-mode");
  $("#beam-bar").classList.remove("hidden");
  $("#beam-legend").classList.remove("hidden");
  app.playing = false;
  app.follow = false;
  $("#btn-focus").classList.remove("on");
  beamView.load(res, app.beamExag);
  beamView.setKindMask(+$("#bv-kinds").value);
  beamView.setResolution(root.clientWidth, root.clientHeight);
  $("#bv-layer").innerHTML = `<option value="-1">All layers</option>` + res.meta.layers.map((L, k) =>
    `<option value="${k}">${L.band_lo_km.toFixed(0)} to ${L.band_hi_km.toFixed(0)} km${L.status === "cleared" ? " (cleared)" : ""}</option>`).join("");
  $("#bv-view").value = "whole";
  beamView.followStation = -1;
  beamView.setActive(true);
  beamView.playing = true;
  $("#bv-play").textContent = "Pause";
  if (cloud) cloud.points.visible = false;
  setVis([shells, selGroup, uncGroup, conjGroup], false);
  flyCamera(beamHome(), new THREE.Vector3());
};

function exitBeam() {
  beamView.setActive(false);
  beamView.playing = false;
  document.body.classList.remove("beam-mode");
  $("#beam-bar").classList.add("hidden");
  $("#beam-legend").classList.add("hidden");
  setVis([selGroup, uncGroup, conjGroup], true);
  applyLayers();
}

// ------------------------------------------------------------------ launch planner
app.launchState = {
  opts: { target: "GEO", site: "kourou", window_min: 60, window_step_min: 3, parking_alt: 250, sc_radius_m: 2, sc_mass_kg: 3000,
          shielded: true, vehicle_reliability: 0.985 },
  result: null, loading: false, error: "",
};
app.launchOptions = null;

app.planLaunch = async () => {
  const L = app.launchState;
  L.loading = true; L.error = "";
  renderLaunch(app);
  try {
    L.result = await api.launch({ ...L.opts }, app.panel.applied);
    L.loading = false;
    renderLaunch(app);
    app.enterLaunch(L.result);
  } catch (e) {
    L.loading = false; L.error = e.message;
    renderLaunch(app);
  }
};

app.enterLaunch = (res, autoplay = true) => {
  if (lab.active) exitLab();
  if (beamView.active) exitBeam();
  document.body.classList.add("launch-mode");
  $("#launch-bar").classList.remove("hidden");
  $("#sideview-wrap").classList.remove("hidden");
  $("#launch-title").textContent = `${res.site.name} to ${res.target.name} (${Math.round(res.target.alt).toLocaleString()} km, ${res.target.inc}°)`;
  resize();
  app.playing = false;
  $("#btn-play").textContent = "Play";
  app.follow = false;
  launchView.load(res, app.exag);
  launchView.setActive(true);
  launchView.playing = autoplay;
  $("#lv-play").textContent = autoplay ? "Pause" : "Play";
  sideView.load(res, launchView);
  setVis([selGroup, uncGroup, conjGroup], false);
  app.launchFollow = $("#lv-follow").checked;
  const st = launchView.update(0, camera, root.clientHeight);
  if (st) flyTo(st.pos, 1.6);
};

// CSS2D labels ignore their parent's visibility, so hide them explicitly
function setVis(groups, on) {
  groups.forEach((g) => { g.visible = on; g.traverse((o) => { if (o.isCSS2DObject) o.visible = on; }); });
}

function exitLaunch() {
  launchView.setActive(false);
  launchView.playing = false;
  document.body.classList.remove("launch-mode");
  $("#launch-bar").classList.add("hidden");
  $("#sideview-wrap").classList.add("hidden");
  setVis([selGroup, uncGroup, conjGroup], true);
  resize();
  flyCamera(new THREE.Vector3(28, 18, 42), new THREE.Vector3());
}

function setStale(keys) {
  $$(".stale-dot[data-for]").forEach((d) => d.classList.toggle("on", keys.has(d.dataset.for)));
}

// ------------------------------------------------------------------ selection
let selModel = null, orbitLine = null, tug = null, highlight = null, lastTrackT = -1e9;

function selectedElements() {
  const idx = app.state.selected;
  return idx === null || !cloud ? null : cloud.elements(idx);
}

function selectedScenePos(t = app.simT) {
  const el = selectedElements();
  if (!el) return new THREE.Vector3();
  return toScene(positionAt(el, t, app.useJ2), app.exag);
}

// remove a group's children including the DOM elements of nested CSS2D labels
function clearGroup(g) {
  g.traverse((o) => { if (o.isCSS2DObject && o.element) o.element.remove(); });
  g.clear();
}

function buildSelectionModel(opts = {}) {
  clearGroup(selGroup);
  orbitLine = null; tug = null;
  const el = selectedElements();
  if (!el) return;
  const d = cloud.decode(el.code);
  const info = app.state.object;
  const mass = info?.mass_kg || 0;
  const shielded = isShielded(app.state.selected);
  selModel = mass > 50000 ? makeStation() : d.status === 2 ? makeDebris(app.state.selected % 97) : makeSatellite({ dead: d.status === 1, shielded });
  selGroup.add(selModel);
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), color: 0x7dd3fc, transparent: true, opacity: 0.3, depthWrite: false, blending: THREE.AdditiveBlending }));
  highlight = sprite;
  selGroup.add(sprite);
  // callout above the selected object: ID, status, altitude
  const div = document.createElement("div");
  div.className = "label3d sel";
  const id = info?.id || "SAT-" + String(app.state.selected + 1).padStart(6, "0");
  const st = ["active", "dead", "debris"][d.status];
  const alt = info ? `<span>${Math.round(info.elements.alt_km).toLocaleString()} km</span>` : "";
  div.innerHTML = `<b>${id}</b><span>${st[0].toUpperCase() + st.slice(1)}</span>${shielded ? "<span>Shield fitted</span>" : ""}${alt}`;
  const nameTag = new CSS2DObject(div);
  selModel.add(nameTag);
  $("#pick-hint")?.classList.add("hidden");
  if (opts.tug || d.status === 1) {
    tug = makeTug();
    tug.userData.t0 = performance.now();
    selGroup.add(tug);
    const tl = label("Removal tug: captures it whole, then controlled re-entry", "label3d small");
    tug.add(tl);
    tl.position.set(0, 1.2, 0);
  }
  lastTrackT = -1e9;
  applyLayers();
  // labelled close-up in the Object tab
  const kind = mass > 50000 ? "station" : ["active", "dead", "debris"][d.status];
  closeUp.set(kind, { shielded, caption: kind === "active" ? (shielded ? "Active satellite with shield kit" : "Active satellite")
    : kind === "dead" ? "Dead satellite, removal candidate" : kind === "station" ? "Dead station-class object" : "Debris fragment" });
}

let _glow = null;
function glowTexture() {
  if (_glow) return _glow;
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const grd = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  grd.addColorStop(0, "rgba(255,255,255,1)"); grd.addColorStop(0.25, "rgba(125,211,252,0.6)"); grd.addColorStop(1, "rgba(125,211,252,0)");
  g.fillStyle = grd; g.fillRect(0, 0, 64, 64);
  _glow = new THREE.CanvasTexture(c);
  return _glow;
}

function updateOrbitLine() {
  const el = selectedElements();
  if (!el) return;
  if (orbitLine && Math.abs(app.simT - lastTrackT) < 300) return;
  lastTrackT = app.simT;
  const pts = orbitTrack(el, app.simT, 360, app.useJ2).map((p) => toScene(p, app.exag));
  const d = cloud.decode(el.code);
  const color = PALETTE.status[d.status];
  if (orbitLine) { orbitLine.geometry.dispose(); selGroup.remove(orbitLine); }
  // thick (screen-space) line so the selected orbit stands out from the background
  const geo = new LineGeometry();
  geo.setPositions(pts.flatMap((p) => [p.x, p.y, p.z]));
  const mat = new LineMaterial({ color, linewidth: 2.6, transparent: true, opacity: 0.95 });
  mat.resolution.set(root.clientWidth, root.clientHeight);
  lineMats = [mat];
  orbitLine = new Line2(geo, mat);
  orbitLine.computeLineDistances();
  orbitLine.visible = app.layers.orbit;
  selGroup.add(orbitLine);
}

let shieldedSet = null;
function isShielded(idx) { return shieldedSet ? shieldedSet.has(idx) : false; }

function rebuildSelection3D() {
  clearGroup(uncGroup);
  clearGroup(conjGroup);
  lastTrackT = -1e9;
  const info = app.state.object;
  if (!info || info.index !== app.state.selected) return;
  // ---- Monte-Carlo uncertainty cloud at ONE snapshot time (picked in the Object tab)
  const all = info.uncertainty.snapshots;
  const pick = app.uncSnap < 0 || app.uncSnap >= all.length ? all.length - 1 : app.uncSnap;
  const snaps = [all[pick]];
  const cols = [0x22d3ee];
  snaps.forEach((s, k) => {
    const c = toScene(s.nominal, app.exag);
    const p = s.particles, n = p.length / 3;
    const arr = new Float32Array(n * 3);
    const off = new THREE.Vector3();
    for (let j = 0; j < n; j++) {
      offsetToScene([p[j * 3] - s.nominal[0], p[j * 3 + 1] - s.nominal[1], p[j * 3 + 2] - s.nominal[2]], app.umag, off);
      arr[j * 3] = c.x + off.x; arr[j * 3 + 1] = c.y + off.y; arr[j * 3 + 2] = c.z + off.z;
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(arr, 3));
    uncGroup.add(new THREE.Points(g, new THREE.PointsMaterial({ color: cols[k % cols.length], size: 2, sizeAttenuation: false, transparent: true, opacity: 0.85, depthWrite: false })));
    // 3-sigma ellipsoid
    const ax = s.ellipsoid_axes.map((a) => offsetToScene(a, 1).normalize());
    const m = new THREE.Matrix4().makeBasis(ax[0], ax[1], ax[2]);
    const ell = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), new THREE.MeshBasicMaterial({ color: cols[k % cols.length], wireframe: true, transparent: true, opacity: 0.25 }));
    // translate * rotate(eigenvectors) * scale(3-sigma radii, magnified)
    const S = new THREE.Matrix4().makeScale(...s.ellipsoid_radii_km.map((r) => Math.max(r * KM * app.umag, 1e-5)));
    const T = new THREE.Matrix4().makeTranslation(c.x, c.y, c.z);
    ell.matrixAutoUpdate = false;
    ell.matrix.copy(T.multiply(m).multiply(S));
    uncGroup.add(ell);
    const l = label(`Where it could be in ${s.t_h.toFixed(0)} h (±${(s.sigma_rtn_km[1] * 3000).toFixed(0)} m, drawn ${app.umag}x larger)`, "label3d small");
    l.position.copy(c);
    uncGroup.add(l);
  });
  // ---- conjunction markers at TCA: only the 5 most dangerous
  const conj = (info.screening?.conjunctions || []).slice(0, 5);
  const colors = { MONITOR: 0x4ade80, REFINE: 0xfacc15, MANEUVER: 0xfb923c, SHIELD_ATTITUDE: 0xf87171, BLIND: 0xc084fc, NUDGE: 0x38bdf8 };
  conj.forEach((c, k) => {
    const pt = toScene(c.pos_target, app.exag);
    const d = [c.pos_object[0] - c.pos_target[0], c.pos_object[1] - c.pos_target[1], c.pos_object[2] - c.pos_target[2]];
    const po = pt.clone().add(offsetToScene(d, app.umag));
    const g = new THREE.BufferGeometry().setFromPoints([pt, po]);
    conjGroup.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: colors[c.action] || 0xffffff })));
    const dot = new THREE.Mesh(new THREE.SphereGeometry(1, 8, 6), new THREE.MeshBasicMaterial({ color: colors[c.action] || 0xffffff }));
    dot.position.copy(po);
    dot.userData.screen = 5;
    conjGroup.add(dot);
    if (k < 1) {
      const l = label(`Closest call in ${c.tca_h.toFixed(1)} h: ${c.miss_km < 1 ? (c.miss_km * 1000).toFixed(0) + " m" : c.miss_km.toFixed(1) + " km"}, ${c.action.replace("_", " ").toLowerCase()}`, "label3d conj");
      l.position.copy(po);
      conjGroup.add(l);
    }
  });
  applyLayers();
}

app.setUncSnap = (k) => { app.uncSnap = k; rebuildSelection3D(); };

/** Annual probability of being destroyed for an active satellite (from the fleet-risk colouring), or null. */
app.riskOf = (idx) => {
  if (!cloud) return null;
  const r = cloud.riskAttr.array[cloud.pointOf[idx]];
  return r < 0 ? null : 10 ** (r * 6 - 7);
};

app.select = async (ident, opts = {}) => {
  if (!cloud) return;
  let idx = ident;
  if (typeof ident === "string") {
    const m = ident.toUpperCase().match(/(\d+)/);
    if (!m) return;
    idx = parseInt(m[1], 10) - 1;
  }
  if (!(idx >= 0 && idx < cloud.count)) return;
  if (launchView.active) exitLaunch();
  if (beamView.active) exitBeam();
  app.state.selected = idx;
  app.state.object = null;
  app.state.objectError = "";
  app.state.objectLoading = "SAT-" + String(idx + 1).padStart(6, "0");
  buildSelectionModel(opts);
  clearGroup(uncGroup); clearGroup(conjGroup);
  app.showTab(opts.tug ? "adr" : "object");
  renderObject(app);
  flyTo(selectedScenePos(), opts.tug ? 0.9 : 2.5);
  app.follow = true;                       // keep the selected satellite in frame while the clock runs
  $("#btn-focus").classList.add("on");
  try {
    const info = await api.object(idx, app.panel.applied);
    if (app.state.selected !== idx) return;
    app.state.object = info;
    buildSelectionModel(opts);
  } catch (e) {
    app.state.objectError = e.message;
  }
  app.state.objectLoading = null;
  renderObject(app);
  rebuildSelection3D();
  if ($("#tab-encounter").classList.contains("active")) renderEncounter(app);
};

app.focusConjunction = (c) => {
  app.playing = false;
  $("#btn-play").textContent = "Play";
  app.simT = c.tca_h * 3600;
  app.follow = false;
  $("#btn-play").textContent = "Play";
  const pt = toScene(c.pos_target, app.exag);
  flyTo(pt, 0.25 + Math.min(1.5, c.miss_km * KM * app.umag * 6));
};

// ------------------------------------------------------------------ camera animation
let flight = null;
function flyCamera(pos, target, ms = 1200) {
  flight = { p0: camera.position.clone(), t0: controls.target.clone(), p1: pos, t1: target, start: performance.now(), ms };
}
function flyTo(target, dist) {
  const dir = camera.position.clone().sub(controls.target).normalize();
  if (dir.lengthSq() < 0.5) dir.set(0.6, 0.4, 0.7).normalize();
  // keep Earth behind the object: look from outside
  const out = target.clone().normalize();
  const d = dir.lerp(out, 0.6).normalize();
  flyCamera(target.clone().add(d.multiplyScalar(dist)), target.clone());
}

// ------------------------------------------------------------------ encounter lab
app.runEncounter = async () => {
  const st = app.state.enc;
  const id = app.state.selected ?? app.state.demos?.[0]?.index;
  if (id === undefined || id === null) return;
  $("#en-out").innerHTML = '<div class="empty"><div class="spinner" style="margin:0 auto 10px"></div>Simulating encounter…</div>';
  try {
    st.result = await api.encounter(id, st.size, app.panel.applied, { lead_h: st.lead_h, miss_m: st.miss_m, angle_deg: st.angle_deg });
    renderEncounterResult(app, st.result);
    app.enterLab(st.result);
  } catch (e) {
    $("#en-out").innerHTML = `<div class="empty">${e.message}</div>`;
  }
};

app.enterLab = (res) => {
  if (launchView.active) exitLaunch();
  if (beamView.active) exitBeam();
  const note = lab.load(res, "solution");
  $("#lab-scale").textContent = note;
  lab.active = true;
  lab.controls.enabled = true;
  controls.enabled = false;
  $("#lab-banner").classList.remove("hidden");
  $("#view-controls").classList.add("hidden");
  $("#legend").classList.add("hidden");
  $("#pick-hint").classList.add("hidden");
  document.body.classList.add("lab-mode");
  labelRenderer.domElement.style.display = "none";
  labLabelRenderer.domElement.style.display = "";
};

function exitLab() {
  lab.active = false;
  lab.controls.enabled = false;
  controls.enabled = true;
  $("#lab-banner").classList.add("hidden");
  $("#view-controls").classList.remove("hidden");
  $("#legend").classList.remove("hidden");
  document.body.classList.remove("lab-mode");
  labelRenderer.domElement.style.display = app.layers.labels ? "" : "none";
  labLabelRenderer.domElement.style.display = "none";
}

// ------------------------------------------------------------------ recompute
async function recompute() {
  const btn = $("#btn-run");
  btn.disabled = true;
  const params = { ...app.panel.values };
  app.panel.markApplied();
  setStale(new Set());
  const status = (s) => ($("#run-status").textContent = s);
  try {
    status("PyTorch: fleet risk, avoidance Monte-Carlo, removal ranking");
    let t = performance.now();
    app.state.env = await api.environment(params);
    applyEnvironment();
    status(`Risk done in ${((performance.now() - t) / 1000).toFixed(1)} s. Running cascade model and autograd optimisation`);
    const jobs = [];
    if (app.state.selected !== null) jobs.push(app.select(app.state.selected));
    app.state.proj = null;
    renderFuture(app);
    t = performance.now();
    const proj = api.projection(params).then((p) => { app.state.proj = p; renderFuture(app); renderOverview(app); });
    jobs.push(proj);
    if (app.state.enc.result) jobs.push(app.runEncounter());
    await Promise.all(jobs);
    status(`Done. Cascade model took ${((performance.now() - t) / 1000).toFixed(1)} s.`);
  } catch (e) {
    status("error: " + e.message);
  }
  btn.disabled = false;
}

function applyEnvironment() {
  const env = app.state.env;
  if (!env) return;
  const sol = env.solution;
  if (sol.active_index_b64 && cloud) {
    const idx = b64ToInt32(sol.active_index_b64);
    cloud.setRisk(idx, b64ToBytes(sol.active_risk_b64));
    const sh = b64ToBytes(sol.active_shielded_b64);
    shieldedSet = new Set();
    for (let k = 0; k < idx.length; k++) if (sh[k]) shieldedSet.add(idx[k]);
  }
  renderOverview(app); renderRisk(app); renderADR(app);
}

// ------------------------------------------------------------------ loop
function resize() {
  const w = root.clientWidth, h = root.clientHeight;
  renderer.setSize(w, h);
  labelRenderer.setSize(w, h);
  labLabelRenderer.setSize(w, h);
  camera.aspect = w / h; camera.updateProjectionMatrix();
  lab.camera.aspect = w / h; lab.camera.updateProjectionMatrix();
  sideView.resize();
  lineMats.forEach((m) => m.resolution.set(w, h));
  beamView.setResolution(w, h);
}
window.addEventListener("resize", resize);

let last = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (app.playing && !lab.active && !launchView.active && !beamView.active) app.simT = Math.max(0, app.simT + dt * app.speed);
  if (beamView.active) {
    const bs = beamView.update(dt, camera, root.clientHeight || 800);
    if (bs) {
      app.simT = bs.t;
      const R = beamView.meta.summary.rotations;
      const lay = beamView.layer >= 0 ? beamView.meta.layers[beamView.layer] : null;
      const sm = beamView.meta.summary;
      const tgt = sm.target_clear ?? 0.9;
      const layerDone = lay && (lay.debris === 0 || bs.remaining < 0.5);
      $("#beam-status").innerHTML = `<b>${layerDone ? "Layer cleared" : `${(bs.removedShare * 100).toFixed(1)}% of debris cleared`}</b>` +
        `${lay ? `Layer ${lay.band_lo_km.toFixed(0)} to ${lay.band_hi_km.toFixed(0)} km` +
          `${lay.days_to_target != null ? `: ${Math.round(tgt * 100)}% reached on day ${lay.days_to_target.toFixed(1)}` : ""}<br>` : ""}` +
        `Target ${Math.round(tgt * 100)}% in every layer: ${sm.target_reached ? `reached on day ${sm.days_to_target.toFixed(1)}` : `not reached in ${sm.max_days} days`}<br>` +
        `Orbit ${bs.rotation.toFixed(1)} of ${R} (day ${(bs.t / 86400).toFixed(1)})<br>` +
        `${Math.round(bs.remaining).toLocaleString()} of ${bs.debris.toLocaleString()} debris left<br>` +
        `${Math.round(bs.deadDown).toLocaleString()} of ${bs.deadTotal.toLocaleString()} dead satellites brought down<br>` +
        `${Math.round(bs.unknown).toLocaleString()} untracked not yet found<br>${bs.beams.toLocaleString()} beams firing, ${bs.scans} LiDAR scans`;
      if (document.activeElement !== $("#bv-scrub")) $("#bv-scrub").value = bs.progress;
      $("#beam-counts").textContent = sm.sampled
        ? `Showing a ${Math.round(sm.share * 100)}% sample: ${sm.objects_total.toLocaleString()} of ${sm.objects_full.toLocaleString()} objects`
        : `Showing all ${sm.objects_total.toLocaleString()} objects, every one simulated`;
      if (!beamView.playing) $("#bv-play").textContent = "Play";
      if (beamView.followStation >= 0 && !flight) {
        const p = beamView.stPos[beamView.followStation];
        camera.position.add(p.clone().sub(controls.target));
        controls.target.copy(p);
      }
    }
  }
  if ($("#tab-beam").classList.contains("active")) {
    app.beamCloseUp.render(dt);
    if (app.sensorFeed.canvas?.isConnected) app.sensorFeed.draw(dt);
  }
  let lst = null;
  if (launchView.active) {
    lst = launchView.update(dt, camera, root.clientHeight || 800);
    if (lst) {
      app.simT = lst.absT;
      if (!launchView.playing) $("#lv-play").textContent = "Play";
    }
  }
  if (cloud) cloud.uniforms.uTime.value = app.simT;
  earth.rotation.y = gmst(app.simT);
  $("#sim-clock").textContent = fmtTime(app.simT);
  $("#sim-offset").textContent = `T+${(app.simT / 3600).toFixed(2)} h`;
  if (document.activeElement !== $("#scrub")) $("#scrub").value = Math.min(168, app.simT / 3600);
  $("#scrub-v").textContent = (app.simT / 3600).toFixed(1) + " h";

  if (flight) {
    const k = Math.min(1, (now - flight.start) / flight.ms), e = k < 0.5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;
    camera.position.lerpVectors(flight.p0, flight.p1, e);
    controls.target.lerpVectors(flight.t0, flight.t1, e);
    if (k >= 1) flight = null;
  }
  const H = root.clientHeight || 800;
  if (app.state.selected !== null && selModel) {
    const p = selectedScenePos();
    if (app.follow && !flight) {
      const delta = p.clone().sub(controls.target);
      camera.position.add(delta);
      controls.target.copy(p);
    }
    selModel.position.copy(p);
    // attitude: antenna (-y) to Earth, shield (+z) along the direction of flight
    const up = p.clone().normalize();
    const fwd = selectedScenePos(app.simT + 2).sub(p);
    fwd.addScaledVector(up, -fwd.dot(up));
    if (fwd.lengthSq() > 1e-16) {
      fwd.normalize();
      const side = new THREE.Vector3().crossVectors(up, fwd);
      selModel.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(side, up, fwd));
    }
    const body = selModel.userData.body;
    if (body && selModel.userData.kind === "dead") { body.rotation.x += 0.004; body.rotation.z += 0.003; }   // tumbling
    screenScale(selModel, camera, 110, H);
    highlight.position.copy(p);
    screenScale(highlight, camera, 170, H);
    updateOrbitLine();
    if (tug) {
      const k = Math.min(1, (now - tug.userData.t0) / 6000);
      const side = new THREE.Vector3().crossVectors(p.clone().normalize(), new THREE.Vector3(0, 1, 0)).normalize();
      screenScale(tug, camera, 60, H);
      const sep = selModel.scale.x * (1.6 + 4 * (1 - k));
      tug.position.copy(p).add(side.multiplyScalar(sep));
      tug.lookAt(p);
      const fl = tug.getObjectByName("flame");
      if (fl) fl.visible = k < 0.95;
    }
  }
  conjGroup.children.forEach((o) => { if (o.userData.screen) screenScale(o, camera, o.userData.screen, H); });
  if ($("#tab-object").classList.contains("active")) closeUp.render(dt);
  if (lst) {
    if (app.launchFollow && !flight) {
      // keep the vehicle centred; zoom out as it climbs
      const off = camera.position.clone().sub(controls.target);
      const want = 1.0 + (lst.pos.length() - RE * KM) * 1.1;
      off.setLength(THREE.MathUtils.lerp(off.length(), want, 0.03));
      controls.target.copy(lst.pos);
      camera.position.copy(lst.pos).add(off);
    }
    sideView.draw(lst);
  }
  if (lab.active) {
    lab.update(H);
    renderer.render(lab.scene, lab.camera);
    labLabelRenderer.render(lab.scene, lab.camera);
  } else {
    controls.update();
    renderer.render(scene, camera);
    labelRenderer.render(scene, camera);
  }
  requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ boot
async function boot() {
  resize();
  buildShells();
  requestAnimationFrame(frame);
  const live = await api.init();
  const badge = $("#engine-badge");
  badge.textContent = live ? "PyTorch engine live" : "Offline, precomputed results";
  badge.className = "badge " + (live ? "live" : "offline");
  const schema = await api.schema();
  if (!schema) { $("#loading-text").textContent = "No server and no precomputed data. Run: python server.py"; return; }
  app.panel = new ParamPanel($("#param-groups"), schema, (_, stale) => setStale(stale));
  if (!live && api.offline?.params) { app.panel.setAll(api.offline.params); app.panel.markApplied(); }
  if (!live) app.panel.disable("Showing results precomputed by run_simulation.py. Start <code>python server.py</code> to change parameters and recompute with PyTorch.");
  $("#btn-run").onclick = () => recompute();
  $("#btn-reset").onclick = () => app.panel.reset();
  $("#btn-baseline").onclick = () => app.panel.baseline();
  if (!live) ["#btn-run", "#btn-reset", "#btn-baseline"].forEach((s) => ($(s).disabled = true));
  app.state.demos = api.offline?.demo_satellites || [];
  try { app.launchOptions = await api.launchOptions(); } catch { app.launchOptions = null; }

  $("#loading-text").textContent = "Loading 500,000 orbits…";
  app.state.summary = await api.summary();
  renderOverview(app);
  const { meta, buf } = await api.objectsBin();
  cloud = new ObjectCloud(buf, meta);
  cloud.uniforms.uExag.value = app.exag;
  scene.add(cloud.points);
  wireViewControls();
  buildLegend();
  $("#loading").classList.add("hidden");

  renderFuture(app);
  renderEncounter(app);
  // Results precomputed by run_simulation.py are reused when they match the current parameters
  const same = api.offline?.params && Object.keys(app.panel.applied).every((k) => api.offline.params[k] === app.panel.applied[k]);
  const usePre = !live || same;
  try {
    app.state.env = usePre ? api.offline.environment : await api.environment(app.panel.applied);
    applyEnvironment();
  } catch (e) { $("#run-status").textContent = "environment: " + e.message; }
  const first = app.state.demos?.[0]?.index ?? app.state.env?.solution?.top_at_risk?.[0]?.index;
  if (first !== undefined) app.select(first);
  if (usePre && api.offline?.projection) {
    app.state.proj = { ...api.offline.projection, lever_sensitivity: api.offline.projection.lever_sensitivity || api.offline.lever_sensitivity };
    renderFuture(app); renderOverview(app);
  } else {
    api.projection(app.panel.applied).then((p) => { app.state.proj = p; renderFuture(app); renderOverview(app); })
      .catch((e) => ($("#run-status").textContent = "projection: " + e.message));
  }
}

boot().catch((e) => { console.error(e); $("#loading-text").textContent = "Error: " + e.message; });
