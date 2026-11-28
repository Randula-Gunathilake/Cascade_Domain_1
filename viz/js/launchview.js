// Launch view: rocket + trajectory in 3-D and an animated side-view cross-section of the orbital bands.
import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { RE, KM, toScene } from "./kepler.js";
import { makeSatellite, screenScale } from "./models.js";

const PHASE_COL = [0xfbbf24, 0x38bdf8, 0xc084fc, 0x2dd4bf];
const PHASE_CSS = ["#fbbf24", "#38bdf8", "#c084fc", "#2dd4bf"];
const PHASE_NAME = ["Lift-off & ascent", "Parking-orbit coast", "Transfer orbit", "Final orbit"];
// share of the animation (and of the side-view width) given to each phase
const PHASE_W = [0.17, 0.15, 0.46, 0.22];
const PHASE_REAL_S = [14, 9, 26, 9];   // seconds of real time per phase at 1x playback

function label(text, cls = "label3d small") {
  const d = document.createElement("div");
  d.className = cls;
  d.textContent = text;
  return new CSS2DObject(d);
}

export function makeRocket() {
  const g = new THREE.Group();
  const white = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, metalness: 0.2, roughness: 0.5 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x1f2937, metalness: 0.4, roughness: 0.5 });
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.09, 1.0, 20), white);
  g.add(body);
  const band = new THREE.Mesh(new THREE.CylinderGeometry(0.092, 0.092, 0.08, 20), dark);
  band.position.y = 0.2; g.add(band);
  const fairing = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.09, 0.28, 20), white);
  fairing.position.y = 0.64; g.add(fairing);
  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.11, 0.26, 20), white);
  nose.position.y = 0.91; g.add(nose);
  for (let k = 0; k < 4; k++) {
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.18, 0.12), dark);
    const a = (k * Math.PI) / 2;
    fin.position.set(Math.cos(a) * 0.12, -0.42, Math.sin(a) * 0.12);
    fin.rotation.y = -a;
    g.add(fin);
  }
  const flame = new THREE.Mesh(new THREE.ConeGeometry(0.075, 0.55, 16),
    new THREE.MeshBasicMaterial({ color: 0xffb020, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false }));
  flame.rotation.x = Math.PI; flame.position.y = -0.78; flame.name = "flame";
  g.add(flame);
  return g;
}

function makeUpperStage() {
  const g = new THREE.Group();
  const stage = new THREE.Mesh(new THREE.CylinderGeometry(0.1, 0.1, 0.38, 20),
    new THREE.MeshStandardMaterial({ color: 0xe2e8f0, metalness: 0.4, roughness: 0.4 }));
  stage.position.y = -0.2; g.add(stage);
  const nozzle = new THREE.Mesh(new THREE.ConeGeometry(0.09, 0.16, 16, 1, true),
    new THREE.MeshStandardMaterial({ color: 0x475569, side: THREE.DoubleSide }));
  nozzle.position.y = -0.46; g.add(nozzle);
  const sat = makeSatellite();
  sat.scale.setScalar(0.55); sat.position.y = 0.18; g.add(sat);
  const flame = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.45, 16),
    new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false }));
  flame.rotation.x = Math.PI; flame.position.y = -0.74; flame.name = "flame";
  g.add(flame);
  return g;
}

export class LaunchView {
  constructor(scene, earth) {
    this.scene = scene;
    this.earth = earth;
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);
    this.siteMarker = null;
    this.data = null;
    this.active = false;
    this.playing = false;
    this.speed = 1;
    this.u = 0;          // animation progress 0..1 (phase-weighted)
    this.rocket = makeRocket();
    this.stage = makeUpperStage();
    this.group.add(this.rocket, this.stage);
  }

  load(data, exag) {
    this.data = data;
    const T = data.times;
    this.bounds = [[0, T.ascent_end], [T.ascent_end, T.burn1], [T.burn1, T.burn2], [T.burn2, T.end]];
    const tr = data.trajectory;
    this.n = tr.t_s.length;
    this.eci = [];
    for (let k = 0; k < this.n; k++) this.eci.push([tr.pos[3 * k], tr.pos[3 * k + 1], tr.pos[3 * k + 2]]);
    this.u = 0;
    this.rebuild(exag);
  }

  rebuild(exag) {
    if (!this.data) return;
    this.exag = exag;
    // clear everything but the vehicles
    [...this.group.children].forEach((c) => { if (c !== this.rocket && c !== this.stage) this.group.remove(c); });
    const tr = this.data.trajectory;
    this.pts = this.eci.map((p) => toScene(p, exag));
    const pos = new Float32Array(this.n * 3), col = new Float32Array(this.n * 3);
    const c = new THREE.Color();
    this.pts.forEach((p, k) => {
      pos.set([p.x, p.y, p.z], 3 * k);
      c.set(PHASE_COL[tr.phase[k]]);
      col.set([c.r, c.g, c.b], 3 * k);
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    this.fullLine = new THREE.Line(g, new THREE.LineDashedMaterial({ vertexColors: true, dashSize: 0.25, gapSize: 0.18, transparent: true, opacity: 0.55 }));
    this.fullLine.computeLineDistances();
    this.group.add(this.fullLine);
    const g2 = g.clone();
    this.doneLine = new THREE.Line(g2, new THREE.LineBasicMaterial({ vertexColors: true, linewidth: 2 }));
    this.group.add(this.doneLine);
    // events
    for (const ev of this.data.events) {
      const k = this.indexAt(ev.t_s);
      const m = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 8), new THREE.MeshBasicMaterial({ color: 0xffffff }));
      m.position.copy(this.pts[k]);
      m.userData.screen = 7;
      this.group.add(m);
      const l = label(`${ev.name}`, "label3d small");
      l.position.copy(this.pts[k]);
      this.group.add(l);
    }
    // launch site pin (rotates with the Earth)
    if (this.siteMarker) {
      this.siteMarker.traverse((o) => { if (o.isCSS2DObject) o.element.remove(); });
      this.earth.remove(this.siteMarker);
    }
    const s = this.data.site, la = THREE.MathUtils.degToRad(s.lat), lo = THREE.MathUtils.degToRad(s.lon);
    const pin = new THREE.Group();
    const dir = new THREE.Vector3(Math.cos(la) * Math.cos(lo), Math.sin(la), -Math.cos(la) * Math.sin(lo));
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.012, 12, 8), new THREE.MeshBasicMaterial({ color: 0xfbbf24 }));
    dot.position.copy(dir.clone().multiplyScalar(RE * KM * 1.002));
    pin.add(dot);
    const pl = label(`Launch site: ${s.name}`, "label3d");
    pl.position.copy(dir.clone().multiplyScalar(RE * KM * 1.02));
    pin.add(pl);
    this.siteMarker = pin;
    this.earth.add(pin);
    this.setActive(this.active);
  }

  indexAt(t) {
    const ts = this.data.trajectory.t_s;
    let lo = 0, hi = ts.length - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (ts[mid] <= t) lo = mid; else hi = mid; }
    return lo;
  }

  /** progress u (0..1) <-> mission time tau, phase-weighted so short phases stay visible */
  tauFromU(u) {
    let acc = 0;
    for (let p = 0; p < 4; p++) {
      const [a, b] = this.bounds[p];
      if (u <= acc + PHASE_W[p] || p === 3) return a + Math.min(1, Math.max(0, (u - acc) / PHASE_W[p])) * (b - a);
      acc += PHASE_W[p];
    }
    return this.bounds[3][1];
  }

  uFromTau(t) {
    let acc = 0;
    for (let p = 0; p < 4; p++) {
      const [a, b] = this.bounds[p];
      if (t <= b || p === 3) return acc + PHASE_W[p] * Math.min(1, Math.max(0, (t - a) / Math.max(1e-9, b - a)));
      acc += PHASE_W[p];
    }
    return 1;
  }

  phaseOfU(u) {
    let acc = 0;
    for (let p = 0; p < 4; p++) { acc += PHASE_W[p]; if (u < acc) return p; }
    return 3;
  }

  setActive(on) {
    this.active = on;
    for (const g of [this.group, this.siteMarker]) {
      if (!g) continue;
      g.visible = on;
      g.traverse((o) => { if (o.isCSS2DObject) o.visible = on; });
    }
  }

  /** advance the animation; returns the current state for the HUD/side view */
  update(dt, camera, viewportH) {
    if (!this.data) return null;
    if (this.playing) {
      const p = this.phaseOfU(this.u);
      this.u = Math.min(1, this.u + (dt * this.speed * PHASE_W[p]) / PHASE_REAL_S[p]);
      if (this.u >= 1) this.playing = false;
    }
    const tau = this.tauFromU(this.u);
    const k = this.indexAt(tau);
    const k2 = Math.min(this.n - 1, k + 1);
    const ts = this.data.trajectory.t_s;
    const f = ts[k2] > ts[k] ? (tau - ts[k]) / (ts[k2] - ts[k]) : 0;
    const pos = this.pts[k].clone().lerp(this.pts[k2], Math.min(1, Math.max(0, f)));
    const dir = this.pts[k2].clone().sub(this.pts[Math.max(0, k2 - 1)]).normalize();
    const phase = this.data.trajectory.phase[k];
    const ascent = phase === 0;
    this.rocket.visible = ascent;
    this.stage.visible = !ascent;
    const v = ascent ? this.rocket : this.stage;
    v.position.copy(pos);
    if (dir.lengthSq() > 0) v.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir);
    screenScale(v, camera, ascent ? 46 : 40, viewportH);
    const T = this.data.times;
    const burning = ascent || Math.abs(tau - T.burn1) < 240 || Math.abs(tau - T.burn2) < 600;
    const fl = v.getObjectByName("flame");
    if (fl) { fl.visible = burning; fl.scale.y = 0.8 + Math.random() * 0.4; }
    this.group.children.forEach((o) => { if (o.userData.screen) screenScale(o, camera, o.userData.screen, viewportH); });
    // traversed part of the line
    this.doneLine.geometry.setDrawRange(0, k + 1);
    const tr = this.data.trajectory;
    return {
      tau, k, pos, phase, u: this.u,
      alt: tr.alt_km[k], speed: tr.speed_kms[k], survival: tr.survival[k], pHit: tr.p_hit_cum[k], vrel: tr.vrel_kms[k],
      absT: this.data.launch_t_s + tau,
    };
  }
}

// ----------------------------------------------------------------------------------------
// Side-view cross-section (like the brief's "orbital cross section" diagram, but live)
// ----------------------------------------------------------------------------------------
const Y_BREAKS_FULL = [[0, 0.0], [160, 0.06], [2000, 0.36], [35586, 0.6], [36000, 0.68], [37200, 0.84], [46000, 1.0]];
// LEO missions: give the low band most of the height so the climb is readable
const Y_BREAKS_LEO = [[0, 0.0], [160, 0.07], [1000, 0.55], [2000, 0.66], [35586, 0.78], [36000, 0.83], [37200, 0.92], [46000, 1.0]];
let Y_BREAKS = Y_BREAKS_FULL;
const BAND_DEF = [
  { key: "LEO", lo: 160, hi: 2000, name: "LOW EARTH ORBIT", sub: "Calls, imaging, intelligence. 160 to 2,000 km", col: "rgba(96,165,250,0.10)" },
  { key: "MEO", lo: 2000, hi: 35586, name: "MEDIUM EARTH ORBIT", sub: "Navigation and timing. 2,000 to 35,000 km", col: "rgba(192,132,252,0.07)" },
  { key: "GEO", lo: 35586, hi: 36000, name: "GEOSTATIONARY ORBIT", sub: "Weather and communications. 35,786 km", col: "rgba(52,211,153,0.12)" },
  { key: "GRAVEYARD", lo: 36000, hi: 37200, name: "GRAVEYARD BELT", sub: "Dense dead field. Above 36,000 km", col: "rgba(251,146,60,0.11)" },
  { key: "OPEN SPACE", lo: 37200, hi: 46000, name: "OPEN SPACE", sub: "mission destination", col: "rgba(0,0,0,0)" },
];
const BAND_DOTS = { LEO: [900, 0.55], MEO: [160, 0.35], GEO: [120, 0.4], GRAVEYARD: [420, 0.55], "OPEN SPACE": [0, 0] };

function altToY(alt) {
  for (let i = 1; i < Y_BREAKS.length; i++) {
    const [a0, y0] = Y_BREAKS[i - 1], [a1, y1] = Y_BREAKS[i];
    if (alt <= a1) return y0 + ((alt - a0) / (a1 - a0)) * (y1 - y0);
  }
  return 1;
}

const bigNum = (n) => {
  for (const [v, w] of [[1e12, "trillion"], [1e9, "billion"], [1e6, "million"]]) {
    if (n >= v) return `${(n / v).toPrecision(2).replace(/\.0$/, "")} ${w}`;
  }
  return Math.round(n).toLocaleString();
};
const fmtOdds = (p) => (p <= 0 ? "0" : p >= 0.01 ? (p * 100).toFixed(2) + "%" : "1 in " + bigNum(1 / p));
const fmtSurv = (p) => {
  if (!(p > 0)) return "100%";
  const d = Math.min(8, Math.max(2, Math.ceil(-Math.log10(p)) - 1));
  return (100 * (1 - p)).toFixed(d) + "%";
};
const PHASE_SHORT = ["Ascent", "Parking orbit", "Transfer orbit", "Final orbit"];

export class SideView {
  constructor(canvas, onSeek) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.data = null;
    this.bg = document.createElement("canvas");
    this.onSeek = onSeek;
    canvas.addEventListener("pointerdown", (e) => this.seek(e));
    canvas.addEventListener("pointermove", (e) => { if (e.buttons & 1) this.seek(e); });
  }

  seek(e) {
    if (!this.data) return;
    const r = this.canvas.getBoundingClientRect();
    const u = (e.clientX - r.left - this.L) / (this.W - this.L - this.R);
    if (u >= 0 && u <= 1) this.onSeek?.(u);
  }

  load(data, view) {
    this.data = data; this.view = view;
    Y_BREAKS = data.target.alt < 2100 ? Y_BREAKS_LEO : Y_BREAKS_FULL;
    this.resize(true);
  }

  resize(force = false) {
    const dpr = Math.min(devicePixelRatio, 2);
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (!w || !h) return;
    if (!force && this.canvas.width === Math.round(w * dpr) && this.canvas.height === Math.round(h * dpr)) return;
    this.canvas.width = Math.round(w * dpr); this.canvas.height = Math.round(h * dpr);
    this.dpr = dpr; this.W = w; this.H = h;
    this.L = 96; this.R = Math.min(300, Math.max(190, w * 0.27)); this.T = 26; this.B = 30;
    this.drawBackground();
  }

  x(u) { return this.L + u * (this.W - this.L - this.R); }
  y(alt) { return this.H - this.B - altToY(alt) * (this.H - this.B - this.T); }

  drawBackground() {
    const c = this.bg, dpr = this.dpr;
    c.width = this.canvas.width; c.height = this.canvas.height;
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = this.W, H = this.H;
    g.fillStyle = "#03060d"; g.fillRect(0, 0, W, H);
    // bands
    let seed = 7;
    const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    for (const b of BAND_DEF) {
      const y0 = this.y(b.hi), y1 = this.y(b.lo);
      g.fillStyle = b.col; g.fillRect(this.L, y0, W - this.L, y1 - y0);
      g.strokeStyle = "rgba(148,163,184,0.18)"; g.beginPath(); g.moveTo(this.L, y1); g.lineTo(W, y1); g.stroke();
      const [n, frac] = BAND_DOTS[b.key];
      const dens = this.data?.bands?.find((x) => x.band === b.key)?.mean_density || 0;
      const count = Math.round(n * (0.4 + Math.min(1.2, Math.log10(1 + dens * 1e10) / 3)));
      for (let i = 0; i < count; i++) {
        const xx = this.L + rnd() * (W - this.L - this.R + 40), yy = y0 + rnd() * (y1 - y0);
        const r = rnd();
        if (r < 0.08 && b.key !== "GRAVEYARD") {        // working satellite
          g.fillStyle = "rgba(45,212,191,0.9)"; g.beginPath(); g.arc(xx, yy, 2.2, 0, 7); g.fill();
          g.fillRect(xx - 4.5, yy - 0.5, 9, 1);
        } else {
          g.fillStyle = r < 0.3 ? "rgba(245,158,11,0.6)" : `rgba(203,213,225,${0.25 + rnd() * frac})`;
          g.fillRect(xx, yy, rnd() < 0.15 ? 1.6 : 1, 1);
        }
      }
      if (b.key === "GRAVEYARD") {                     // fresh collision fragment clouds
        for (let k = 0; k < 3; k++) {
          const cx = this.L + (0.18 + 0.32 * k) * (W - this.L - this.R), cy = (y0 + y1) / 2;
          const gr = g.createRadialGradient(cx, cy, 0, cx, cy, 16);
          gr.addColorStop(0, "rgba(251,146,60,0.55)"); gr.addColorStop(1, "rgba(251,146,60,0)");
          g.fillStyle = gr; g.fillRect(cx - 16, cy - 16, 32, 32);
        }
      }
      // left labels (altitude)
      g.fillStyle = "#94a3b8"; g.font = "10px JetBrains Mono, monospace"; g.textAlign = "right";
      if (b.key !== "OPEN SPACE") g.fillText(b.lo.toLocaleString() + " km", this.L - 6, y1 + 3);
      if (b.key === "LEO" && Y_BREAKS === Y_BREAKS_LEO) {
        for (const a of [500, 1000, 1500]) {
          g.fillStyle = "#64748b"; g.fillText(a.toLocaleString() + " km", this.L - 6, this.y(a) + 3);
          g.strokeStyle = "rgba(148,163,184,0.08)"; g.beginPath(); g.moveTo(this.L, this.y(a)); g.lineTo(W - this.R, this.y(a)); g.stroke();
        }
      }
    }
    // atmosphere + Earth arc
    const ye = this.y(0);
    const grd = g.createLinearGradient(0, this.y(160), 0, ye);
    grd.addColorStop(0, "rgba(56,189,248,0)"); grd.addColorStop(1, "rgba(56,189,248,0.35)");
    g.fillStyle = grd; g.fillRect(this.L, this.y(160), W - this.L, ye - this.y(160));
    g.fillStyle = "#0b2a5b";
    g.beginPath(); g.moveTo(0, H); g.lineTo(0, ye + 8);
    g.quadraticCurveTo(W / 2, ye - 10, W, ye + 8); g.lineTo(W, H); g.fill();
    g.strokeStyle = "rgba(125,211,252,0.8)"; g.lineWidth = 1.5;
    g.beginPath(); g.moveTo(0, ye + 8); g.quadraticCurveTo(W / 2, ye - 10, W, ye + 8); g.stroke();
    // right panel: band names + this mission's risk in each band
    const rx = W - this.R + 10;
    g.textAlign = "left";
    // stack the label blocks top-down without overlap (thin bands like GEO would collide)
    const blockH = 34;
    const want = BAND_DEF.map((b) => Math.max(this.T + 4, (this.y(b.hi) + this.y(b.lo)) / 2 - 10)).reverse();
    const ys = [];
    want.forEach((w, i) => ys.push(i === 0 ? w : Math.max(w, ys[i - 1] + blockH)));
    const overflow = ys[ys.length - 1] + blockH - (H - this.B);
    if (overflow > 0) for (let i = 0; i < ys.length; i++) ys[i] = Math.max(this.T + 4, ys[i] - overflow);
    for (let i = ys.length - 2; i >= 0; i--) ys[i] = Math.min(ys[i], ys[i + 1] - blockH);
    const yOf = Object.fromEntries([...BAND_DEF].reverse().map((b, i) => [b.key, ys[i] + 10]));
    for (const b of BAND_DEF) {
      const ym = yOf[b.key];
      g.fillStyle = b.key === "GRAVEYARD" ? "#fb923c" : b.key === "OPEN SPACE" ? "#fbbf24" : "#e2e8f0";
      g.font = "600 10.5px Inter, sans-serif"; g.fillText(b.name, rx, ym);
      g.fillStyle = "#8a97ab"; g.font = "9.5px Inter, sans-serif"; g.fillText(b.sub, rx, ym + 12);
      const st = this.data?.bands?.find((x) => x.band === b.key);
      if (st && st.time_s > 0) {
        g.fillStyle = "#fcd34d"; g.font = "9.5px JetBrains Mono, monospace";
        g.fillText(`Survival ${fmtSurv(st.p_hit)}, ${(st.time_s / 60).toFixed(0)} min, ${st.mean_vrel?.toFixed(1)} km/s`, rx, ym + 24);
      }
    }
    // phase separators and labels along the bottom
    if (this.data && this.view) {
      g.font = "10px Inter, sans-serif"; g.textAlign = "center";
      let acc = 0;
      PHASE_W.forEach((w, p) => {
        const xa = this.x(acc), xb = this.x(acc + w);
        g.fillStyle = PHASE_CSS[p]; g.fillRect(xa + 1, H - this.B + 6, xb - xa - 2, 3);
        g.fillStyle = "#cbd5e1"; g.fillText(PHASE_SHORT[p], (xa + xb) / 2, H - 8);
        g.strokeStyle = "rgba(148,163,184,0.15)"; g.setLineDash([2, 4]);
        g.beginPath(); g.moveTo(xb, this.T); g.lineTo(xb, H - this.B); g.stroke(); g.setLineDash([]);
        acc += w;
      });
      // whole trajectory, dashed
      const tr = this.data.trajectory;
      g.setLineDash([5, 4]); g.lineWidth = 1.6; g.strokeStyle = "rgba(251,191,36,0.55)";
      g.beginPath();
      tr.t_s.forEach((t, k) => { const X = this.x(this.view.uFromTau(t)), Y = this.y(tr.alt_km[k]); k ? g.lineTo(X, Y) : g.moveTo(X, Y); });
      g.stroke(); g.setLineDash([]);
      // events (staggered vertically when they sit close together)
      let lastX = -1e9, lift = 0;
      for (const ev of this.data.events) {
        const X = this.x(this.view.uFromTau(ev.t_s));
        const k = this.view.indexAt(ev.t_s);
        const Y = this.y(tr.alt_km[k]);
        lift = X - lastX < 130 ? lift + 13 : 0;
        lastX = X;
        g.fillStyle = "#fff"; g.beginPath(); g.arc(X, Y, 3, 0, 7); g.fill();
        g.fillStyle = "#e2e8f0"; g.font = "9.5px Inter, sans-serif"; g.textAlign = "left";
        const txt = ev.name.length > 30 ? ev.name.slice(0, 30) : ev.name;
        const ty = Math.max(this.T + 10, Y - 8 - lift);
        if (lift) { g.strokeStyle = "rgba(226,232,240,0.35)"; g.beginPath(); g.moveTo(X, Y - 3); g.lineTo(X + 4, ty + 2); g.stroke(); }
        const tw = g.measureText(txt).width;
        if (X + 5 + tw > W - this.R - 4) { g.textAlign = "right"; g.fillText(txt, X - 5, ty); g.textAlign = "left"; }
        else g.fillText(txt, X + 5, ty);
      }
      // launch-COLA screened region
      const xc = this.x(this.view.uFromTau(this.data.times.cola_until));
      g.fillStyle = "rgba(45,212,191,0.06)"; g.fillRect(this.L, this.T, xc - this.L, H - this.B - this.T);
      g.fillStyle = "#5eead4"; g.font = "9.5px Inter, sans-serif"; g.textAlign = "left";
      g.fillText("Shaded: screened against the tracked catalogue (launch COLA)", this.L + 6, this.T + 12);
    }
  }

  draw(state) {
    const g = this.ctx, dpr = this.dpr;
    if (!this.W) return;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.drawImage(this.bg, 0, 0);
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    if (!this.data || !state) return;
    const tr = this.data.trajectory;
    // flown path, coloured by phase
    g.lineWidth = 2.6;
    for (let k = 1; k <= state.k; k++) {
      g.strokeStyle = PHASE_CSS[tr.phase[k]];
      g.beginPath();
      g.moveTo(this.x(this.view.uFromTau(tr.t_s[k - 1])), this.y(tr.alt_km[k - 1]));
      g.lineTo(this.x(this.view.uFromTau(tr.t_s[k])), this.y(tr.alt_km[k])); g.stroke();
    }
    const X = this.x(state.u), Y = this.y(state.alt);
    // vehicle glyph
    const gl = g.createRadialGradient(X, Y, 0, X, Y, 14);
    gl.addColorStop(0, "rgba(255,255,255,0.9)"); gl.addColorStop(1, "rgba(125,211,252,0)");
    g.fillStyle = gl; g.fillRect(X - 14, Y - 14, 28, 28);
    g.fillStyle = "#fff"; g.beginPath(); g.moveTo(X, Y - 7); g.lineTo(X - 4, Y + 4); g.lineTo(X + 4, Y + 4); g.closePath(); g.fill();
    // HUD
    const hh = Math.floor(state.tau / 3600), mm = Math.floor((state.tau % 3600) / 60), ss = Math.floor(state.tau % 60);
    const pad = (v) => String(v).padStart(2, "0");
    g.fillStyle = "rgba(5,8,15,0.82)"; g.fillRect(this.L + 6, this.T + 18, 285, 58);
    g.strokeStyle = "rgba(148,163,184,0.3)"; g.strokeRect(this.L + 6, this.T + 18, 285, 58);
    g.textAlign = "left";
    g.fillStyle = PHASE_CSS[state.phase]; g.font = "600 11px Inter, sans-serif";
    g.fillText(`T+${pad(hh)}:${pad(mm)}:${pad(ss)}    ${PHASE_NAME[state.phase]}`, this.L + 14, this.T + 34);
    g.fillStyle = "#e2e8f0"; g.font = "10.5px JetBrains Mono, monospace";
    g.fillText(`alt ${Math.round(state.alt).toLocaleString()} km   v ${state.speed.toFixed(2)} km/s   v_rel debris ${state.vrel.toFixed(1)} km/s`, this.L + 14, this.T + 50);
    g.fillText(`survival so far ${(state.survival * 100).toFixed(3)}%   debris hit ${fmtOdds(state.pHit)}`, this.L + 14, this.T + 66);
  }
}
