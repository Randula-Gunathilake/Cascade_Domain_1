// Plasma-beam network playback: stations, fragments (with their real post-shot orbits),
// beam shots, LiDAR scans and network links, driven by the PyTorch simulation output.
import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { RE, KM, MU, rates, solveKepler, positionAt, toScene, exaggerate } from "./kepler.js";
import { makeBeamStation, screenScale } from "./models.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

const COL = {
  unknown: new THREE.Color("#c026d3"),
  found: new THREE.Color("#f0abfc"),
  tracked: new THREE.Color("#9fb4cc"),
  hit: new THREE.Color("#fde68a"),
  falling: new THREE.Color("#fb923c"),
  burning: new THREE.Color("#ef4444"),
};

function label(text, cls = "label3d small") {
  const d = document.createElement("div");
  d.className = cls;
  d.textContent = text;
  return new CSS2DObject(d);
}

const vert = /* glsl */ `
  #include <common>
  #include <logdepthbuf_pars_vertex>
  attribute vec3 color; attribute float alpha; attribute float psize;
  varying vec3 vColor; varying float vAlpha;
  uniform float uPixelRatio;
  void main() {
    vColor = color; vAlpha = alpha;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    #include <logdepthbuf_vertex>
    gl_PointSize = psize * uPixelRatio * (alpha > 0.0 ? 1.0 : 0.0);
  }`;
const frag = /* glsl */ `
  #include <common>
  #include <logdepthbuf_pars_fragment>
  varying vec3 vColor; varying float vAlpha;
  void main() {
    #include <logdepthbuf_fragment>
    vec2 c = gl_PointCoord - 0.5;
    float d = length(c);
    if (d > 0.5 || vAlpha <= 0.0) discard;
    gl_FragColor = vec4(vColor, smoothstep(0.5, 0.15, d) * vAlpha);
  }`;

function lowerBound(arr, x) {
  let lo = 0, hi = arr.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < x) lo = m + 1; else hi = m; }
  return lo;
}

export class BeamView {
  constructor(scene, earth) {
    this.scene = scene;
    this.earth = earth;
    this.group = new THREE.Group();
    this.group.visible = false;
    scene.add(this.group);
    this.active = false;
    this.playing = false;
    this.t = 0;
    this.speed = 2400;
    this.data = null;
    this.onDetection = null;
    this.lastDet = -1;
    this.followStation = -1;       // -1 = whole shell, otherwise index of the followed station
    this.resolution = new THREE.Vector2(1000, 800);
  }

  setResolution(w, h) {
    this.resolution.set(w, h);
    if (this.beamMat) this.beamMat.resolution.set(w, h);
  }

  load(data, exag) {
    this.data = data;
    this.exag = exag;
    const o = data.objects;
    this.n = o.a.length;
    this.period = data.summary.period_min * 60;
    this.tEnd = data.summary.rotations * this.period;
    // per-object orbit segments (base orbit at t=0, then one segment per shot)
    const S = data.segments;
    const order = S.t.map((_, k) => k).sort((x, y) => (S.obj[x] - S.obj[y]) || (S.t[x] - S.t[y]));
    this.segStart = new Int32Array(this.n + 1);
    const counts = new Int32Array(this.n);
    order.forEach((k) => counts[S.obj[k]]++);
    for (let j = 0; j < this.n; j++) this.segStart[j + 1] = this.segStart[j] + counts[j];
    this.seg = order.map((k) => ({ t: S.t[k], a: S.a[k], e: S.e[k], i: S.i[k], raan: S.raan[k], argp: S.argp[k], M: S.M[k] }));
    this.base = Array.from({ length: this.n }, (_, j) => ({ t: 0, a: o.a[j], e: o.e[j], i: o.i[j], raan: o.raan[j], argp: o.argp[j], M: o.M[j] }));
    // last shot time per object (for the hit flash)
    this.shotT = data.shots.t;
    const sOrder = this.shotT.map((_, k) => k).sort((x, y) => this.shotT[x] - this.shotT[y]);
    this.shots = sOrder.map((k) => ({ t: data.shots.t[k], dur: data.shots.dur[k], st: data.shots.station[k], obj: data.shots.obj[k],
      p: [data.shots.x[k], data.shots.y[k], data.shots.z[k]], dv: data.shots.dv[k] }));
    this.shotTimes = this.shots.map((s) => s.t);
    const D = data.detections;
    const dOrder = D.t.map((_, k) => k).sort((x, y) => D.t[x] - D.t[y]);
    this.dets = dOrder.map((k) => ({ t: D.t[k], st: D.station[k], obj: D.obj[k], range: D.range[k], dTrue: D.d_true[k], dEst: D.d_est[k],
      mTrue: D.m_true[k], mEst: D.m_est[k], matTrue: D.mat_true[k], matEst: D.mat_est[k] }));
    this.detTimes = this.dets.map((d) => d.t);
    this.lastShotOf = new Float64Array(this.n).fill(-1e12);
    this.lastDet = -1;
    this.build();
    this.t = 0;
  }

  build() {
    // clear old content (and nested label DOM)
    this.group.traverse((x) => { if (x.isCSS2DObject && x.element) x.element.remove(); });
    this.group.clear();
    const ex = this.exag;
    const opt = this.data.options;
    const sc = (alt) => (RE + alt) * exaggerate(RE + alt, ex) * KM;
    // target shell
    const shellLo = opt.shell_center_km - opt.shell_width_km / 2, shellHi = opt.shell_center_km + opt.shell_width_km / 2;
    for (const [alt, op] of [[shellLo, 0.05], [shellHi, 0.035]]) {
      this.group.add(new THREE.Mesh(new THREE.SphereGeometry(sc(alt), 72, 36),
        new THREE.MeshBasicMaterial({ color: 0xa78bfa, transparent: true, opacity: op, depthWrite: false, side: THREE.DoubleSide })));
    }
    const sl = label(`Target shell ${shellLo.toFixed(0)} to ${shellHi.toFixed(0)} km`, "label3d");
    sl.position.set(sc(shellHi) * 0.72, sc(shellHi) * 0.72, 0);
    this.group.add(sl);
    // stations
    const st = this.data.stations;
    this.stEl = st.a.map((_, k) => ({ a: st.a[k], e: st.e[k], i: st.i[k], raan: st.raan[k], argp: st.argp[k], M0: st.M0[k] }));
    this.stModels = this.stEl.map(() => { const m = makeBeamStation(); this.group.add(m); return m; });
    this.stPos = this.stEl.map(() => new THREE.Vector3());
    // network links: ring in each plane + neighbour in the next plane
    const planes = Math.max(...st.plane) + 1;
    const per = this.stEl.length / planes;
    this.links = [];
    for (let k = 0; k < this.stEl.length; k++) {
      const p = st.plane[k], j = k % per;
      this.links.push([k, p * per + ((j + 1) % per)]);
      this.links.push([k, ((p + 1) % planes) * per + j]);
    }
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.links.length * 6), 3));
    this.linkMat = new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.08, depthWrite: false });
    this.linkLines = new THREE.LineSegments(lg, this.linkMat);
    this.group.add(this.linkLines);
    // fragments
    const g = new THREE.BufferGeometry();
    this.pos = new Float32Array(this.n * 3);
    this.col = new Float32Array(this.n * 3);
    this.alpha = new Float32Array(this.n);
    this.size = new Float32Array(this.n);
    g.setAttribute("position", new THREE.BufferAttribute(this.pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(this.col, 3));
    g.setAttribute("alpha", new THREE.BufferAttribute(this.alpha, 1));
    g.setAttribute("psize", new THREE.BufferAttribute(this.size, 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 80);
    this.points = new THREE.Points(g, new THREE.ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, transparent: true, depthWrite: false,
      uniforms: { uPixelRatio: { value: Math.min(devicePixelRatio, 2) } },
    }));
    this.points.frustumCulled = false;
    this.group.add(this.points);
    // beams and LiDAR lines (pooled)
    const MAXB = 420;
    // thick, glowing beam segments (screen-space line width)
    this.beamMat = new LineMaterial({ vertexColors: true, linewidth: 3.2, transparent: true, opacity: 1,
      blending: THREE.AdditiveBlending, depthWrite: false });
    this.beamMat.resolution.copy(this.resolution);
    this.beamPos = new Float32Array(MAXB * 6);
    this.beamCol = new Float32Array(MAXB * 6);
    this.beamLines = new LineSegments2(new LineSegmentsGeometry(), this.beamMat);
    this.beamLines.frustumCulled = false;
    this.group.add(this.beamLines);
    this.MAXB = MAXB;
    const lgd = new THREE.BufferGeometry();
    lgd.setAttribute("position", new THREE.BufferAttribute(new Float32Array(120 * 6), 3));
    this.lidarLines = new THREE.LineSegments(lgd, new THREE.LineDashedMaterial({ color: 0x34d399, dashSize: 0.05, gapSize: 0.04, transparent: true, opacity: 0.9 }));
    this.lidarLines.frustumCulled = false;
    this.group.add(this.lidarLines);
    // hit sparks
    const sg = new THREE.BufferGeometry();
    sg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAXB * 3), 3));
    this.sparks = new THREE.Points(sg, new THREE.PointsMaterial({ color: 0xfde68a, size: 11, sizeAttenuation: false, transparent: true,
      opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.sparks.frustumCulled = false;
    this.group.add(this.sparks);
  }

  rebuild(exag) { if (this.data) { this.exag = exag; this.build(); } }

  setActive(on) {
    this.active = on;
    this.group.visible = on;
    this.group.traverse((o) => { if (o.isCSS2DObject) o.visible = on; });
  }

  /** ECI position of fragment j at time t following its piecewise orbit. */
  fragPos(j, t, out) {
    let el = this.base[j];
    const s0 = this.segStart[j], s1 = this.segStart[j + 1];
    for (let k = s1 - 1; k >= s0; k--) if (this.seg[k].t <= t) { el = this.seg[k]; break; }
    const dt = t - el.t;
    const r = rates(el.a, el.e, el.i, true);
    const E = solveKepler(el.M + r.Md * dt, el.e);
    const cE = Math.cos(E), sE = Math.sin(E);
    const xp = el.a * (cE - el.e), yp = el.a * Math.sqrt(1 - el.e * el.e) * sE;
    const O = el.raan + r.Od * dt, w = el.argp + r.wd * dt;
    const cO = Math.cos(O), sO = Math.sin(O), cw = Math.cos(w), sw = Math.sin(w), ci = Math.cos(el.i), si = Math.sin(el.i);
    out[0] = xp * (cO * cw - sO * sw * ci) + yp * (-cO * sw - sO * cw * ci);
    out[1] = xp * (sO * cw + cO * sw * ci) + yp * (-sO * sw + cO * cw * ci);
    out[2] = xp * (sw * si) + yp * (cw * si);
    return out;
  }

  progress() { return this.t / this.tEnd; }
  seek(u) { this.t = Math.max(0, Math.min(1, u)) * this.tEnd; this.lastDet = lowerBound(this.detTimes, this.t) - 1; }

  update(dtReal, camera, H) {
    if (!this.data) return null;
    if (this.playing) {
      this.t = Math.min(this.tEnd, this.t + dtReal * this.speed);
      if (this.t >= this.tEnd) this.playing = false;
    }
    const t = this.t, ex = this.exag;
    const o = this.data.objects;
    const vis = Math.max(30, 0.35 * this.speed);          // how long (sim s) an event stays visible
    // stations
    const tmp = [0, 0, 0];
    this.stEl.forEach((el, k) => {
      positionAt(el, t, true, tmp);
      toScene(tmp, ex, this.stPos[k]);
      const m = this.stModels[k];
      m.position.copy(this.stPos[k]);
      m.lookAt(0, 0, 0);
      screenScale(m, camera, k === this.followStation ? 70 : 20, H);
    });
    // network links
    const lp = this.linkLines.geometry.attributes.position.array;
    this.links.forEach(([a, b], k) => {
      const A = this.stPos[a], B = this.stPos[b];
      lp.set([A.x, A.y, A.z, B.x, B.y, B.z], k * 6);
    });
    this.linkLines.geometry.attributes.position.needsUpdate = true;
    // fragments
    const p = [0, 0, 0], v3 = new THREE.Vector3();
    let remaining = 0, unknown = 0, falling = 0;
    for (let j = 0; j < this.n; j++) {
      const tDoom = o.t_doom[j], tRe = o.t_reentry[j];
      if (tRe >= 0 && t >= tRe) { this.alpha[j] = 0; continue; }
      this.fragPos(j, t, p);
      let c = COL.tracked, a = 0.85, sz = 2.6;
      if (!o.tracked[j]) {
        if (o.t_detect[j] < 0 || t < o.t_detect[j]) { c = COL.unknown; a = 0.6; unknown++; }
        else { c = COL.found; a = 0.95; }
      }
      if (tDoom >= 0 && t >= tDoom) {
        // committed to re-entry: sink towards the atmosphere and glow
        const f = Math.min(1, (t - tDoom) / Math.max(1, tRe - tDoom));
        const r = Math.hypot(p[0], p[1], p[2]);
        const alt = r - RE;
        const alt2 = alt * (1 - f * f) + 80 * f * f;
        const k = (RE + alt2) / r;
        p[0] *= k; p[1] *= k; p[2] *= k;
        c = f > 0.75 ? COL.burning : COL.falling;
        a = 0.95; sz = 3;
        falling++;
      } else remaining++;
      toScene(p, ex, v3);
      this.pos[j * 3] = v3.x; this.pos[j * 3 + 1] = v3.y; this.pos[j * 3 + 2] = v3.z;
      this.col[j * 3] = c.r; this.col[j * 3 + 1] = c.g; this.col[j * 3 + 2] = c.b;
      this.alpha[j] = a; this.size[j] = sz;
    }
    // beams active around now
    const lo = lowerBound(this.shotTimes, t - vis), hi = lowerBound(this.shotTimes, t + 1);
    const bp = this.beamPos, bc = this.beamCol;
    const sp = this.sparks.geometry.attributes.position.array;
    let nb = 0;
    const from = new THREE.Vector3(), to = new THREE.Vector3();
    for (let k = hi - 1; k >= lo && nb < this.MAXB; k--) {
      const s = this.shots[k];
      positionAt(this.stEl[s.st], s.t, true, tmp);
      toScene(tmp, ex, from);
      toScene(s.p, ex, to);
      const fade = 1 - (t - s.t) / vis;
      bp.set([from.x, from.y, from.z, to.x, to.y, to.z], nb * 6);
      bc.set([0.5 * fade, 0.3 * fade, 1.0 * fade, 0.85 * fade, 0.55 * fade, 1.0 * fade], nb * 6);
      sp.set([to.x, to.y, to.z], nb * 3);
      // flash the fragment that is being pushed
      if (t - s.t < vis * 0.5 && this.alpha[s.obj] > 0 && (o.t_doom[s.obj] < 0 || t < o.t_doom[s.obj])) {
        this.col[s.obj * 3] = COL.hit.r; this.col[s.obj * 3 + 1] = COL.hit.g; this.col[s.obj * 3 + 2] = COL.hit.b;
        this.size[s.obj] = 5;
      }
      nb++;
    }
    if (nb > 0) {
      const geo = this.beamLines.geometry;
      geo.setPositions(bp.subarray(0, nb * 6));
      geo.setColors(bc.subarray(0, nb * 6));
      this.beamLines.visible = true;
    } else this.beamLines.visible = false;
    this.sparks.geometry.setDrawRange(0, nb);
    this.sparks.geometry.attributes.position.needsUpdate = true;
    // LiDAR scans around now
    const dlo = lowerBound(this.detTimes, t - vis * 2), dhi = lowerBound(this.detTimes, t + 1);
    const lpos = this.lidarLines.geometry.attributes.position.array;
    let nl = 0;
    for (let k = dhi - 1; k >= dlo && nl < 120; k--) {
      const d = this.dets[k];
      positionAt(this.stEl[d.st], d.t, true, tmp);
      toScene(tmp, ex, from);
      this.fragPos(d.obj, d.t, p);
      toScene(p, ex, to);
      lpos.set([from.x, from.y, from.z, to.x, to.y, to.z], nl * 6);
      nl++;
    }
    this.lidarLines.geometry.setDrawRange(0, nl * 2);
    this.lidarLines.geometry.attributes.position.needsUpdate = true;
    this.lidarLines.computeLineDistances();
    this.linkMat.opacity = nl > 0 ? 0.3 : 0.08;           // network lights up while sharing new targets
    if (dhi - 1 > this.lastDet && dhi > 0) {
      this.lastDet = dhi - 1;
      this.onDetection?.(this.dets[dhi - 1]);
    }
    const g = this.points.geometry.attributes;
    g.position.needsUpdate = g.color.needsUpdate = g.alpha.needsUpdate = g.psize.needsUpdate = true;
    // interpolate the removal timeline (scaled to the whole shell)
    const tl = this.data.timeline;
    const rot = t / this.period;
    const i0 = Math.min(tl.length - 1, Math.floor(rot)), i1 = Math.min(tl.length - 1, i0 + 1), f = rot - Math.floor(rot);
    const lerp = (key) => tl[i0][key] + (tl[i1][key] - tl[i0][key]) * f;
    const total = this.data.summary.fragments_in_shell;
    return {
      t, rotation: rot, progress: t / this.tEnd, beams: nb, scans: nl,
      removedShare: lerp("doomed") / total, remainingShell: lerp("remaining"), reentered: lerp("reentered"),
      unknownShell: lerp("unknown"), shownRemaining: remaining, shownFalling: falling, shownUnknown: unknown,
    };
  }
}

/** Synthetic LiDAR point cloud of a detected fragment, drawn on a 2-D canvas. */
export class SensorFeed {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.pts = null;
    this.ang = 0;
  }

  show(det) {
    this.det = det;
    let s = (det.obj * 9301 + 49297) % 233280;
    const rnd = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
    const ax = [1, 0.55 + rnd() * 0.5, 0.25 + rnd() * 0.45];
    this.dims = ax.map((k) => k * det.dEst * 100);           // cm
    this.pts = [];
    for (let k = 0; k < 420; k++) {
      const u = rnd() * 2 - 1, th = rnd() * Math.PI * 2, q = Math.sqrt(1 - u * u);
      const bump = 0.8 + 0.4 * rnd();
      this.pts.push([q * Math.cos(th) * ax[0] * bump, q * Math.sin(th) * ax[1] * bump, u * ax[2] * bump]);
    }
  }

  draw(dt) {
    const c = this.canvas, g = this.ctx;
    const w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    const dpr = Math.min(devicePixelRatio, 2);
    if (c.width !== Math.round(w * dpr)) { c.width = Math.round(w * dpr); c.height = Math.round(h * dpr); }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = "#050a14"; g.fillRect(0, 0, w, h);
    g.strokeStyle = "rgba(52,211,153,0.12)";
    for (let x = 0; x < w; x += 20) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); }
    for (let y = 0; y < h; y += 20) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
    if (!this.pts) {
      g.fillStyle = "#64748b"; g.font = "11px Inter, sans-serif"; g.textAlign = "center";
      g.fillText("Waiting for the first LiDAR detection", w / 2, h / 2);
      return;
    }
    this.ang += dt * 0.8;
    const ca = Math.cos(this.ang), sa = Math.sin(this.ang), cb = Math.cos(0.5), sb = Math.sin(0.5);
    const cx = w * 0.3, cy = h / 2, scale = Math.min(w * 0.22, h * 0.36);
    const proj = this.pts.map(([x, y, z]) => {
      const x1 = x * ca + z * sa, z1 = -x * sa + z * ca;
      const y1 = y * cb - z1 * sb, z2 = y * sb + z1 * cb;
      return [cx + x1 * scale, cy - y1 * scale, z2];
    }).sort((A, B) => A[2] - B[2]);
    for (const [x, y, z] of proj) {
      const k = 0.5 + 0.5 * z;
      g.fillStyle = `rgba(${Math.round(52 + 120 * k)},${Math.round(160 + 80 * k)},${Math.round(153 + 60 * k)},0.9)`;
      g.fillRect(x, y, 2, 2);
    }
    const d = this.det;
    g.textAlign = "left"; g.font = "600 11px Inter, sans-serif"; g.fillStyle = "#e2e8f0";
    const x0 = w * 0.58;
    g.fillText("LiDAR + camera result", x0, 22);
    g.font = "10.5px JetBrains Mono, monospace"; g.fillStyle = "#94a3b8";
    const lines = [
      `size   ${this.dims.map((v) => v.toFixed(1)).join(" x ")} cm`,
      `range  ${d.range.toFixed(0)} km`,
      `class  ${this.materials?.[d.matEst] ?? d.matEst}`,
      `mass   ${d.mEst.toFixed(2)} kg (est.)`,
      `true   ${d.mTrue.toFixed(2)} kg`,
      `error  ${((d.mEst / d.mTrue - 1) * 100).toFixed(0)}%`,
    ];
    lines.forEach((s, k) => g.fillText(s, x0, 42 + k * 16));
  }
}
