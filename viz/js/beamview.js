// Plasma-beam network playback. Every LEO target (debris, dead satellites, added untracked debris) is drawn
// on the GPU and follows its real orbit from the PyTorch run: the base orbit, then a new element set after
// every beam pass (looked up in a float texture, with a smooth glide during the pass). Stations, beam
// passes, LiDAR scans and network links are drawn on top.
import * as THREE from "three";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { RE, KM, MU, J2, positionAt, toScene, exaggerate } from "./kepler.js";
import { makeBeamStation, screenScale } from "./models.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

export const OBJ_STRIDE = 16;   // a e i raan argp M t_detect t_doom t_reentry mass mass_est size code layer seg_start seg_count
export const SEG_STRIDE = 8;    // t a e i raan argp M t_first   (orbit after the pass that ran from t_first to t)
export const SHOT_STRIDE = 3;   // segment station obj           (passes in time order)
export const DET_STRIDE = 10;   // t station obj range d_true d_est m_true m_est mat_true mat_est
const SEG_TEX_W = 4096;
const BEAM_LEAD_S = 120;        // a pass beam is drawn up to this long before the pass ends

export const BEAM_COL = {
  tracked: "#9fb4cc", unknown: "#c026d3", found: "#f0abfc", hit: "#fde68a", falling: "#fb923c", burning: "#ef4444",
  dead: "#f59e0b", deadUnknown: "#b45309",
};
export const LAYER_COLS = ["#38bdf8", "#2dd4bf", "#a3e635", "#facc15", "#fb923c", "#f472b6", "#c084fc",
  "#60a5fa", "#34d399", "#fbbf24", "#f87171", "#a78bfa"];

function label(text, cls = "label3d small") {
  const d = document.createElement("div");
  d.className = cls;
  d.textContent = text;
  return new CSS2DObject(d);
}

// ---------------------------------------------------------------- fragment shader (all fragments)
const fragVert = /* glsl */ `
  #include <common>
  #include <logdepthbuf_pars_vertex>
  attribute vec4 aOrb;     // a, e, i, raan
  attribute vec4 aOrb2;    // argp, M, t_detect, t_doom
  attribute vec4 aOrb3;    // t_reentry, mass, mass_est, size
  attribute vec4 aFlags;   // code (tracked + 2 kind), layer, seg_start, seg_count
  uniform highp sampler2D uSeg;
  uniform int uSegW; uniform int uLayer; uniform int uKindMask;
  uniform float uTime; uniform float uExag; uniform float uPixelRatio; uniform float uFlash; uniform float uSize;
  uniform vec3 uCol[8];    // tracked, unknown, found, hit, falling, burning, dead, dead unknown
  varying vec3 vColor; varying float vAlpha;
  const float MUc = ${MU.toFixed(4)}; const float REc = ${RE.toFixed(3)}; const float J2c = ${J2};
  vec4 segTex(int k) { return texelFetch(uSeg, ivec2(k % uSegW, k / uSegW), 0); }
  // Kepler + secular J2 position [km, ECI] of an element set dt seconds after its epoch
  vec3 kep(float a, float e, float inc, float raan, float argp, float M0, float dt) {
    float n = sqrt(MUc / (a * a * a));
    float p = a * (1.0 - e * e);
    float kk = 1.5 * J2c * (REc / p) * (REc / p) * n;
    float si = sin(inc), ci = cos(inc);
    float Md = n + kk * sqrt(1.0 - e * e) * (1.0 - 1.5 * si * si);
    float M = mod(M0 + Md * dt, 6.28318530718);
    float E = M + e * sin(M);
    for (int it = 0; it < 4; it++) { E = E - (E - e * sin(E) - M) / (1.0 - e * cos(E)); }
    float cE = cos(E), sE = sin(E);
    float xp = a * (cE - e), yp = a * sqrt(1.0 - e * e) * sE;
    float O = raan - kk * ci * dt, w = argp + kk * (2.0 - 2.5 * si * si) * dt;
    float cO = cos(O), sO = sin(O), cw = cos(w), sw = sin(w);
    vec3 P = vec3(cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si);
    vec3 Q = vec3(-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si);
    return xp * P + yp * Q;
  }
  void main() {
    float tDet = aOrb2.z, tDoom = aOrb2.w, tRe = aOrb3.x;
    float tracked = mod(aFlags.x, 2.0);
    int kind = int(floor(aFlags.x / 2.0 + 0.01));
    int layer = int(aFlags.y + 0.5);
    bool kindOn = (uKindMask / (kind == 0 ? 1 : (kind == 1 ? 2 : 4))) % 2 == 1;
    if (!kindOn || (uLayer >= 0 && layer != uLayer) || (tRe >= 0.0 && uTime >= tRe)) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vAlpha = 0.0; return;
    }
    int s0 = int(aFlags.z + 0.5), cnt = int(aFlags.w + 0.5);
    int k = s0 - 1;
    if (cnt > 0) {
      // last orbit segment that starts before now (binary search over this object's passes)
      int lo = s0, hi = s0 + cnt;
      for (int it = 0; it < 16; it++) {
        if (lo >= hi) break;
        int mid = (lo + hi) / 2;
        if (segTex(2 * mid).x <= uTime) lo = mid + 1; else hi = mid;
      }
      k = lo - 1;
    }
    vec3 r;
    float sinceShot = 1e12;
    if (k >= s0) {
      vec4 A = segTex(2 * k), Bv = segTex(2 * k + 1);
      r = kep(A.y, A.z, A.w, Bv.x, Bv.y, Bv.z, uTime - A.x);
      sinceShot = uTime - A.x;
    } else {
      r = kep(aOrb.x, aOrb.y, aOrb.z, aOrb.w, aOrb2.x, aOrb2.y, uTime);
    }
    // a pass in progress: glide from the old orbit to the orbit after the pass
    if (k + 1 < s0 + cnt) {
      vec4 A2 = segTex(2 * (k + 1)), B2 = segTex(2 * (k + 1) + 1);
      if (uTime >= B2.w && A2.x > B2.w) {
        float f = clamp((uTime - B2.w) / (A2.x - B2.w), 0.0, 1.0);
        vec3 r2 = kep(A2.y, A2.z, A2.w, B2.x, B2.y, B2.z, uTime - A2.x);
        r = mix(r, r2, f * f * (3.0 - 2.0 * f));
        sinceShot = 0.0;
      }
    }
    float rr = length(r);
    float alt = rr - REc;
    vec3 col = uCol[0]; float alpha = 0.8; float size = 1.0;
    bool unknown = tracked < 0.5 && (tDet < 0.0 || uTime < tDet);
    if (kind == 1) { col = unknown ? uCol[7] : uCol[6]; alpha = unknown ? 0.7 : 0.95; size = 1.9; }
    else if (tracked < 0.5) { col = unknown ? uCol[1] : uCol[2]; alpha = unknown ? 0.65 : 0.95; }
    bool doomed = tDoom >= 0.0 && uTime >= tDoom;
    if (doomed) {
      // committed to re-entry: sink towards the atmosphere and glow
      float f = clamp((uTime - tDoom) / max(1.0, tRe - tDoom), 0.0, 1.0);
      alt = alt * (1.0 - f * f) + 80.0 * f * f;
      col = f > 0.75 ? uCol[5] : uCol[4]; alpha = 0.95; size = max(size, 1.2);
    }
    if (sinceShot < uFlash) { col = uCol[3]; alpha = 1.0; size = max(size, 2.2); }
    float alt2 = alt + (uExag - 1.0) * clamp(alt, 0.0, 2000.0);
    vec3 pe = r * ((REc + alt2) / rr);
    vec4 mv = modelViewMatrix * vec4(vec3(pe.x, pe.z, -pe.y) * 0.001, 1.0);
    gl_Position = projectionMatrix * mv;
    #include <logdepthbuf_vertex>
    gl_PointSize = clamp(uSize * size * uPixelRatio * (40.0 / -mv.z), 1.0, 10.0);
    vColor = col; vAlpha = alpha;
  }`;
const pointFrag = /* glsl */ `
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

// ---------------------------------------------------------------- station shader (CPU positions)
const stVert = /* glsl */ `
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
const stFrag = /* glsl */ `
  #include <common>
  #include <logdepthbuf_pars_fragment>
  varying vec3 vColor; varying float vAlpha;
  void main() {
    #include <logdepthbuf_fragment>
    vec2 c = abs(gl_PointCoord - 0.5);
    if (c.x + c.y > 0.5 || vAlpha <= 0.0) discard;      // diamond
    float edge = smoothstep(0.5, 0.36, c.x + c.y);
    gl_FragColor = vec4(mix(vec3(1.0), vColor, 0.55), edge * vAlpha);
  }`;

function lowerBound(n, key, x) {
  let lo = 0, hi = n;
  while (lo < hi) { const m = (lo + hi) >> 1; if (key(m) < x) lo = m + 1; else hi = m; }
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
    this.followStation = -1;       // -1 = whole LEO, otherwise index of the followed station
    this.layer = -1;               // -1 = all layers
    this.resolution = new THREE.Vector2(1000, 800);
  }

  setResolution(w, h) {
    this.resolution.set(w, h);
    if (this.beamMat) this.beamMat.resolution.set(w, h);
  }

  /** data = { meta, objects: Float32Array, segments: Float32Array, shots: Int32Array, detections: Float32Array } */
  load(data, exag) {
    this.data = data;
    this.meta = data.meta;
    this.exag = exag;
    this.obj = data.objects;
    this.seg = data.segments;
    this.shotArr = data.shots;
    this.det = data.detections;
    this.n = this.obj.length / OBJ_STRIDE;
    this.nSeg = this.seg.length / SEG_STRIDE;
    this.nShot = this.shotArr.length / SHOT_STRIDE;
    this.nDet = this.det.length / DET_STRIDE;
    const s = this.meta.summary;
    this.period = s.period_min * 60;
    this.tEnd = s.rotations * this.period;
    this.lastDet = -1;
    this.layer = -1;
    this._cols = null;
    // busiest station per layer (the one to follow)
    const st = this.meta.stations;
    this.busiest = {};
    st.shots.forEach((v, k) => {
      const L = st.layer[k];
      if (this.busiest[L] === undefined || v > st.shots[this.busiest[L]]) this.busiest[L] = k;
    });
    this.busiest[-1] = st.shots.reduce((b, v, k) => (v > st.shots[b] ? k : b), 0);
    this.build();
    this.t = 0;
  }

  busiestStation() { return this.busiest[this.layer] ?? this.busiest[-1] ?? 0; }

  dispose() {
    this.group.traverse((x) => {
      if (x.isCSS2DObject && x.element) x.element.remove();
      if (x.geometry) x.geometry.dispose();
    });
    this.segTex?.dispose();
    this.group.clear();
  }

  build() {
    this.dispose();
    const ex = this.exag;
    const meta = this.meta;
    const sc = (alt) => (RE + alt) * exaggerate(RE + alt, ex) * KM;
    // ---- layer band of the selected layer + one label per layer
    this.bandGroup = new THREE.Group();
    this.group.add(this.bandGroup);
    this.layerLabels = meta.layers.map((L, k) => {
      const lb = label(`${L.alt_km.toFixed(0)} km: ${L.stations} stations`, "label3d small");
      const r = sc(L.alt_km);
      lb.position.set(r * 0.62, r * 0.62, r * 0.48);
      lb.element.style.color = LAYER_COLS[k % LAYER_COLS.length];
      this.group.add(lb);
      return lb;
    });
    // ---- fragments (GPU): attributes read straight from the objects buffer
    const ib = new THREE.InterleavedBuffer(this.obj, OBJ_STRIDE);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.InterleavedBufferAttribute(ib, 3, 0));
    g.setAttribute("aOrb", new THREE.InterleavedBufferAttribute(ib, 4, 0));
    g.setAttribute("aOrb2", new THREE.InterleavedBufferAttribute(ib, 4, 4));
    g.setAttribute("aOrb3", new THREE.InterleavedBufferAttribute(ib, 4, 8));
    g.setAttribute("aFlags", new THREE.InterleavedBufferAttribute(ib, 4, 12));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 80);
    const texels = Math.max(1, this.nSeg * 2);
    const H = Math.max(1, Math.ceil(texels / SEG_TEX_W));
    const texData = new Float32Array(SEG_TEX_W * H * 4);
    texData.set(this.seg);
    this.segTex = new THREE.DataTexture(texData, SEG_TEX_W, H, THREE.RGBAFormat, THREE.FloatType);
    this.segTex.minFilter = this.segTex.magFilter = THREE.NearestFilter;
    this.segTex.generateMipmaps = false;
    this.segTex.needsUpdate = true;
    const C = BEAM_COL;
    this.fragUniforms = {
      uSeg: { value: this.segTex }, uSegW: { value: SEG_TEX_W }, uLayer: { value: -1 }, uKindMask: { value: this.kindMask ?? 7 },
      uTime: { value: 0 }, uExag: { value: ex }, uPixelRatio: { value: Math.min(devicePixelRatio, 2) },
      uFlash: { value: 600 }, uSize: { value: 1.05 },
      uCol: { value: [C.tracked, C.unknown, C.found, C.hit, C.falling, C.burning, C.dead, C.deadUnknown].map((h) => new THREE.Color(h)) },
    };
    this.points = new THREE.Points(g, new THREE.ShaderMaterial({
      vertexShader: fragVert, fragmentShader: pointFrag, uniforms: this.fragUniforms, transparent: true, depthWrite: false,
    }));
    this.points.frustumCulled = false;
    this.group.add(this.points);
    // ---- stations: diamonds for all, a full 3-D model for the followed one
    const st = meta.stations;
    this.nSt = st.a.length;
    this.stEl = st.a.map((_, k) => ({ a: st.a[k], e: 0, i: st.i[k], raan: st.raan[k], argp: 0, M0: st.M0[k] }));
    this.stPos = this.stEl.map(() => new THREE.Vector3());
    this.stLastShot = new Float64Array(this.nSt).fill(-1e12);
    const sg = new THREE.BufferGeometry();
    this.stP = new Float32Array(this.nSt * 3);
    this.stC = new Float32Array(this.nSt * 3);
    this.stA = new Float32Array(this.nSt);
    this.stS = new Float32Array(this.nSt);
    sg.setAttribute("position", new THREE.BufferAttribute(this.stP, 3));
    sg.setAttribute("color", new THREE.BufferAttribute(this.stC, 3));
    sg.setAttribute("alpha", new THREE.BufferAttribute(this.stA, 1));
    sg.setAttribute("psize", new THREE.BufferAttribute(this.stS, 1));
    for (let k = 0; k < this.nSt; k++) {
      const c = new THREE.Color(LAYER_COLS[st.layer[k] % LAYER_COLS.length]);
      this.stC.set([c.r, c.g, c.b], k * 3);
    }
    sg.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 80);
    this.stPoints = new THREE.Points(sg, new THREE.ShaderMaterial({
      vertexShader: stVert, fragmentShader: stFrag, transparent: true, depthWrite: false,
      uniforms: { uPixelRatio: { value: Math.min(devicePixelRatio, 2) } },
    }));
    this.stPoints.frustumCulled = false;
    this.group.add(this.stPoints);
    this.model = makeBeamStation();
    this.model.visible = false;
    this.group.add(this.model);
    // ---- network links: ring inside each plane + same slot in the next plane (per layer)
    this.links = [];
    const byLayer = {};
    st.layer.forEach((L, k) => (byLayer[L] = byLayer[L] || []).push(k));
    for (const ks of Object.values(byLayer)) {
      const planes = Math.max(...ks.map((k) => st.plane[k])) + 1;
      const per = ks.length / planes;
      const k0 = ks[0];
      for (const k of ks) {
        const p = st.plane[k], j = (k - k0) % per;
        this.links.push([k, k0 + p * per + ((j + 1) % per)]);
        this.links.push([k, k0 + ((p + 1) % planes) * per + j]);
      }
    }
    const lg = new THREE.BufferGeometry();
    lg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(this.links.length * 6), 3));
    this.linkMat = new THREE.LineBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.06, depthWrite: false });
    this.linkLines = new THREE.LineSegments(lg, this.linkMat);
    this.linkLines.frustumCulled = false;
    this.group.add(this.linkLines);
    // ---- beams and LiDAR lines (pooled)
    const MAXB = 900;
    this.beamMat = new LineMaterial({ vertexColors: true, linewidth: 2.6, transparent: true, opacity: 1,
      blending: THREE.AdditiveBlending, depthWrite: false });
    this.beamMat.resolution.copy(this.resolution);
    this.beamPos = new Float32Array(MAXB * 6);
    this.beamCol = new Float32Array(MAXB * 6);
    this.beamLines = new LineSegments2(new LineSegmentsGeometry(), this.beamMat);
    this.beamLines.frustumCulled = false;
    this.group.add(this.beamLines);
    this.MAXB = MAXB;
    const MAXL = 160;
    const lgd = new THREE.BufferGeometry();
    lgd.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAXL * 6), 3));
    this.lidarLines = new THREE.LineSegments(lgd, new THREE.LineDashedMaterial({ color: 0x34d399, dashSize: 0.05, gapSize: 0.04, transparent: true, opacity: 0.9 }));
    this.lidarLines.frustumCulled = false;
    this.group.add(this.lidarLines);
    this.MAXL = MAXL;
    const spg = new THREE.BufferGeometry();
    spg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAXB * 3), 3));
    this.sparks = new THREE.Points(spg, new THREE.PointsMaterial({ color: 0xfde68a, size: 4, sizeAttenuation: false, transparent: true,
      opacity: 0.9, blending: THREE.AdditiveBlending, depthWrite: false }));
    this.sparks.frustumCulled = false;
    this.group.add(this.sparks);
    this.setLayer(this.layer);
  }

  rebuild(exag) {
    if (!this.data) return;
    this.exag = exag;
    this.build();
    this.setActive(this.active);
  }

  setActive(on) {
    this.active = on;
    this.group.visible = on;
    this.group.traverse((o) => { if (o.isCSS2DObject) o.visible = on && (o.userData.layer === undefined || this._labelOn(o)); });
    if (on) this.setLayer(this.layer);
  }

  _labelOn() { return true; }

  /** Show one layer (k) or all of them (-1). */
  setLayer(k) {
    this.layer = k;
    if (!this.fragUniforms) return;
    this.fragUniforms.uLayer.value = k;
    // band of the selected layer: lowest and highest mean altitude of its fragments
    this.bandGroup.children.forEach((m) => { m.geometry.dispose(); m.material.dispose(); });
    this.bandGroup.clear();
    const sc = (alt) => (RE + alt) * exaggerate(RE + alt, this.exag) * KM;
    if (k >= 0) {
      const L = this.meta.layers[k];
      const col = new THREE.Color(LAYER_COLS[k % LAYER_COLS.length]);
      for (const [alt, op] of [[L.alt_min_km ?? L.alt_km - 100, 0.05], [L.alt_max_km ?? L.alt_km + 100, 0.03]]) {
        this.bandGroup.add(new THREE.Mesh(new THREE.SphereGeometry(sc(alt), 72, 36),
          new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: op, depthWrite: false, side: THREE.DoubleSide })));
      }
    }
    this.layerLabels?.forEach((lb, j) => { lb.visible = this.active && (k < 0 || j === k); });
  }

  // ---------------------------------------------------------------- CPU helpers
  segT(s) { return this.seg[s * SEG_STRIDE]; }
  shotT(k) { return this.seg[this.shotArr[SHOT_STRIDE * k] * SEG_STRIDE]; }

  _segEl(s) {
    const q = s * SEG_STRIDE, S = this.seg;
    return { a: S[q + 1], e: S[q + 2], i: S[q + 3], raan: S[q + 4], argp: S[q + 5], M0: S[q + 6] };
  }

  /** ECI position of object j at time t following its piecewise orbit (same glide as the shader). */
  fragPos(j, t, out) {
    const o = this.obj, b = j * OBJ_STRIDE;
    const s0 = o[b + 14] | 0, cnt = o[b + 15] | 0;
    const k = lowerBound(cnt, (m) => this.segT(s0 + m), t + 1e-6) - 1;    // last segment with t_seg <= t
    if (k >= 0) positionAt(this._segEl(s0 + k), t - this.segT(s0 + k), true, out);
    else positionAt({ a: o[b], e: o[b + 1], i: o[b + 2], raan: o[b + 3], argp: o[b + 4], M0: o[b + 5] }, t, true, out);
    if (k + 1 < cnt) {
      const nx = s0 + k + 1, tEnd = this.segT(nx), tFirst = this.seg[nx * SEG_STRIDE + 7];
      if (t >= tFirst && tEnd > tFirst) {
        const f0 = Math.min(1, Math.max(0, (t - tFirst) / (tEnd - tFirst))), f = f0 * f0 * (3 - 2 * f0);
        const p2 = positionAt(this._segEl(nx), t - tEnd, true, [0, 0, 0]);
        for (let c = 0; c < 3; c++) out[c] += (p2[c] - out[c]) * f;
      }
    }
    return out;
  }

  detAt(k) {
    const D = this.det, q = k * DET_STRIDE;
    return { t: D[q], st: D[q + 1] | 0, obj: D[q + 2] | 0, range: D[q + 3], dTrue: D[q + 4], dEst: D[q + 5],
      mTrue: D[q + 6], mEst: D[q + 7], matTrue: D[q + 8] | 0, matEst: D[q + 9] | 0 };
  }

  progress() { return this.t / this.tEnd; }
  seek(u) {
    this.t = Math.max(0, Math.min(1, u)) * this.tEnd;
    this.lastDet = lowerBound(this.nDet, (m) => this.det[m * DET_STRIDE], this.t) - 1;
  }

  update(dtReal, camera, H) {
    if (!this.data) return null;
    if (this.playing) {
      this.t = Math.min(this.tEnd, this.t + dtReal * this.speed);
      if (this.t >= this.tEnd) this.playing = false;
    }
    const t = this.t, ex = this.exag;
    const vis = Math.max(30, 0.35 * this.speed);          // how long (sim s) an event stays visible
    const st = this.meta.stations;
    const L = this.layer;
    this.fragUniforms.uTime.value = t;
    this.fragUniforms.uExag.value = ex;
    this.fragUniforms.uFlash.value = vis * 0.5;
    // ---- beam passes around now (most recent first): drawn from the station to the object, live
    const tmp = [0, 0, 0];
    const fadeS = vis * 0.5;
    const lo = lowerBound(this.nShot, (m) => this.shotT(m), t - fadeS), hi = lowerBound(this.nShot, (m) => this.shotT(m), t + BEAM_LEAD_S);
    const bp = this.beamPos, bc = this.beamCol;
    const sp = this.sparks.geometry.attributes.position.array;
    let nb = 0, firing = 0;
    const from = new THREE.Vector3(), to = new THREE.Vector3();
    const kinds = this.kindMask ?? 7;
    for (let k = hi - 1; k >= lo; k--) {
      const s = this.shotArr[SHOT_STRIDE * k], stn = this.shotArr[SHOT_STRIDE * k + 1], obj = this.shotArr[SHOT_STRIDE * k + 2];
      if (L >= 0 && st.layer[stn] !== L) continue;
      const ts = this.seg[s * SEG_STRIDE], tFirst = Math.max(this.seg[s * SEG_STRIDE + 7], ts - BEAM_LEAD_S);
      if (t < tFirst) continue;
      const kind = Math.floor(this.obj[obj * OBJ_STRIDE + 12] / 2 + 0.01);
      if (!((kinds >> kind) & 1)) continue;
      this.stLastShot[stn] = Math.max(this.stLastShot[stn], Math.min(t, ts));
      if (t <= ts) firing++;
      if (nb >= this.MAXB) continue;
      positionAt(this.stEl[stn], t, true, tmp);
      toScene(tmp, ex, from);
      this.fragPos(obj, t, tmp);
      toScene(tmp, ex, to);
      const fade = t <= ts ? 1 : 1 - (t - ts) / fadeS;
      bp.set([from.x, from.y, from.z, to.x, to.y, to.z], nb * 6);
      bc.set([0.5 * fade, 0.3 * fade, 1.0 * fade, 0.85 * fade, 0.55 * fade, 1.0 * fade], nb * 6);
      sp.set([to.x, to.y, to.z], nb * 3);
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
    // ---- stations
    const follow = this.followStation;
    for (let k = 0; k < this.nSt; k++) {
      positionAt(this.stEl[k], t, true, tmp);
      toScene(tmp, ex, this.stPos[k]);
      const p = this.stPos[k];
      this.stP[k * 3] = p.x; this.stP[k * 3 + 1] = p.y; this.stP[k * 3 + 2] = p.z;
      const on = L < 0 || st.layer[k] === L;
      const hot = t - this.stLastShot[k] < vis * 0.5;
      this.stA[k] = on && k !== follow ? (hot ? 1 : 0.8) : 0;
      this.stS[k] = hot ? 9 : 6;
    }
    const sa = this.stPoints.geometry.attributes;
    sa.position.needsUpdate = sa.alpha.needsUpdate = sa.psize.needsUpdate = true;
    if (follow >= 0) {
      this.model.visible = true;
      this.model.position.copy(this.stPos[follow]);
      this.model.lookAt(0, 0, 0);
      screenScale(this.model, camera, 70, H);
    } else this.model.visible = false;
    // ---- network links
    const lp = this.linkLines.geometry.attributes.position.array;
    let nlk = 0;
    for (const [a, b] of this.links) {
      if (L >= 0 && st.layer[a] !== L) continue;
      const A = this.stPos[a], B = this.stPos[b];
      lp.set([A.x, A.y, A.z, B.x, B.y, B.z], nlk * 6);
      nlk++;
    }
    this.linkLines.geometry.setDrawRange(0, nlk * 2);
    this.linkLines.geometry.attributes.position.needsUpdate = true;
    // ---- LiDAR scans around now
    const dkey = (m) => this.det[m * DET_STRIDE];
    const dlo = lowerBound(this.nDet, dkey, t - vis * 2), dhi = lowerBound(this.nDet, dkey, t + 1e-6);
    const lpos = this.lidarLines.geometry.attributes.position.array;
    let nl = 0;
    const p3 = [0, 0, 0];
    for (let k = dhi - 1; k >= dlo && nl < this.MAXL; k--) {
      const q = k * DET_STRIDE;
      const stn = this.det[q + 1] | 0;
      if (L >= 0 && st.layer[stn] !== L) continue;
      positionAt(this.stEl[stn], this.det[q], true, tmp);
      toScene(tmp, ex, from);
      this.fragPos(this.det[q + 2] | 0, this.det[q], p3);
      toScene(p3, ex, to);
      lpos.set([from.x, from.y, from.z, to.x, to.y, to.z], nl * 6);
      nl++;
    }
    this.lidarLines.geometry.setDrawRange(0, nl * 2);
    this.lidarLines.geometry.attributes.position.needsUpdate = true;
    this.lidarLines.computeLineDistances();
    this.linkMat.opacity = nl > 0 ? 0.22 : 0.06;           // network lights up while sharing new targets
    if (dhi - 1 > this.lastDet && dhi > 0) {
      this.lastDet = dhi - 1;
      this.onDetection?.(this.detAt(dhi - 1));
    }
    // ---- counts: exact, from the PyTorch timeline (debris and dead satellites; all layers or one)
    const tl = this.meta.timeline;
    const rot = t / this.period;
    const i0 = Math.min(tl.length - 1, Math.floor(rot)), i1 = Math.min(tl.length - 1, i0 + 1), f = rot - Math.floor(rot);
    const lerp = (arr) => arr[i0] + (arr[i1] - arr[i0]) * f;
    if (!this._cols) {
      const col = (key) => tl.map((x) => x[key]);
      this._cols = { debris: col("remaining_debris"), dead: col("remaining_dead"), deadDown: col("doomed_dead"),
        reentered: col("reentered"), unknown: col("unknown") };
    }
    const s = this.meta.summary;
    const layerShares = this.meta.layers.map((Ly) => (Ly.debris ? 1 - lerp(Ly.remaining_debris_by_rotation) / Ly.debris : 1));
    const Ly = L >= 0 ? this.meta.layers[L] : null;
    return {
      t, rotation: rot, progress: t / this.tEnd, beams: firing, scans: nl,
      removedShare: Ly ? layerShares[L] : 1 - lerp(this._cols.debris) / s.debris_total,
      remaining: Ly ? lerp(Ly.remaining_debris_by_rotation) : lerp(this._cols.debris),
      debris: Ly ? Ly.debris : s.debris_total,
      deadLeft: lerp(this._cols.dead), deadDown: lerp(this._cols.deadDown), deadTotal: s.dead_total,
      reentered: lerp(this._cols.reentered), unknown: lerp(this._cols.unknown), layerShares,
    };
  }

  /** Which target groups to draw: bit 0 debris, bit 1 dead satellites, bit 2 added untracked debris. */
  setKindMask(mask) {
    this.kindMask = mask;
    if (this.fragUniforms) this.fragUniforms.uKindMask.value = mask;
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
