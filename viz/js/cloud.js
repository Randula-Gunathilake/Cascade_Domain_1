// GPU point cloud: all catalogue objects propagated in the vertex shader (Kepler + secular J2).
import * as THREE from "three";
import { MU, RE, J2, positionAt, exaggerate } from "./kepler.js";

export const BANDS = ["LEO", "MEO", "GEO", "GRAVEYARD"];
export const STATUSES = ["active", "dead", "debris"];
export const SIZES = ["small", "medium", "large"];

export const PALETTE = {
  status: ["#38bdf8", "#f59e0b", "#94a3b8"],
  band: ["#60a5fa", "#c084fc", "#34d399", "#f472b6"],
  size: ["#94a3b8", "#fbbf24", "#ef4444"],
  tracking: ["#e879f9", "#38bdf8"],
};

const vert = /* glsl */ `
  #include <common>
  #include <logdepthbuf_pars_vertex>
  attribute float aA; attribute float aE; attribute float aI; attribute float aRaan;
  attribute float aArgp; attribute float aM0; attribute float aCode; attribute float aRisk;
  uniform float uTime; uniform float uExag; uniform float uPointSize; uniform float uPixelRatio;
  uniform int uColorMode; uniform float uBandMask; uniform float uStatusMask; uniform float uSizeMask;
  uniform int uTrackedMode; uniform float uJ2; uniform float uFocus;
  uniform vec3 uStatusCol[3]; uniform vec3 uBandCol[4]; uniform vec3 uSizeCol[3]; uniform vec3 uTrackCol[2];
  varying vec3 vColor; varying float vAlpha;
  const float MUc = ${MU.toFixed(4)}; const float REc = ${RE.toFixed(3)}; const float J2c = ${J2};
  bool bitOn(float mask, float idx) { return mod(floor(mask / pow(2.0, idx) + 0.001), 2.0) > 0.5; }
  vec3 riskCol(float r) {
    vec3 g = vec3(0.13, 0.77, 0.37), y = vec3(0.98, 0.8, 0.08), rd = vec3(0.94, 0.27, 0.27);
    return r < 0.5 ? mix(g, y, r * 2.0) : mix(y, rd, (r - 0.5) * 2.0);
  }
  void main() {
    float band = mod(aCode, 4.0);
    float status = mod(floor(aCode / 4.0 + 0.001), 4.0);
    float size = mod(floor(aCode / 16.0 + 0.001), 4.0);
    float tracked = mod(floor(aCode / 64.0 + 0.001), 2.0);
    bool vis = bitOn(uBandMask, band) && bitOn(uStatusMask, status) && bitOn(uSizeMask, size);
    if (uTrackedMode == 1 && tracked < 0.5) vis = false;
    if (uTrackedMode == 2 && tracked > 0.5) vis = false;
    if (!vis) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vAlpha = 0.0; return; }

    float a = aA, e = aE, inc = aI;
    float n = sqrt(MUc / (a * a * a));
    float p = a * (1.0 - e * e);
    float k = 1.5 * J2c * (REc / p) * (REc / p) * n * uJ2;
    float si = sin(inc), ci = cos(inc);
    float Od = -k * ci;
    float wd = k * (2.0 - 2.5 * si * si);
    float Md = n + k * sqrt(1.0 - e * e) * (1.0 - 1.5 * si * si);
    float M = mod(aM0 + Md * uTime, 6.28318530718);
    float E = e < 0.8 ? M + e * sin(M) : 3.14159265;
    for (int it = 0; it < 9; it++) { E = E - (E - e * sin(E) - M) / (1.0 - e * cos(E)); }
    float cE = cos(E), sE = sin(E);
    float xp = a * (cE - e), yp = a * sqrt(1.0 - e * e) * sE;
    float O = aRaan + Od * uTime, w = aArgp + wd * uTime;
    float cO = cos(O), sO = sin(O), cw = cos(w), sw = sin(w);
    vec3 P = vec3(cO * cw - sO * sw * ci, sO * cw + cO * sw * ci, sw * si);
    vec3 Q = vec3(-cO * sw - sO * cw * ci, -sO * sw + cO * cw * ci, cw * si);
    vec3 r = xp * P + yp * Q;
    float rr = length(r);
    float alt = rr - REc;
    float alt2 = alt + (uExag - 1.0) * clamp(alt, 0.0, 2000.0);
    r *= (REc + alt2) / rr;
    vec3 pos = vec3(r.x, r.z, -r.y) * 0.001;
    vec4 mv = modelViewMatrix * vec4(pos, 1.0);
    gl_Position = projectionMatrix * mv;
    #include <logdepthbuf_vertex>
    float base = size > 1.5 ? 2.0 : (size > 0.5 ? 1.5 : 1.0);
    if (status < 0.5) base *= 1.25;
    if (uFocus > 0.5) base *= 0.7;
    gl_PointSize = clamp(uPointSize * base * uPixelRatio * (40.0 / -mv.z), 1.0, 7.0);

    vAlpha = 0.9;
    if (uColorMode == 0) vColor = status < 0.5 ? uStatusCol[0] : (status < 1.5 ? uStatusCol[1] : uStatusCol[2]);
    else if (uColorMode == 1) vColor = band < 0.5 ? uBandCol[0] : (band < 1.5 ? uBandCol[1] : (band < 2.5 ? uBandCol[2] : uBandCol[3]));
    else if (uColorMode == 2) vColor = size < 0.5 ? uSizeCol[0] : (size < 1.5 ? uSizeCol[1] : uSizeCol[2]);
    else if (uColorMode == 3) {
      if (aRisk < 0.0) { vColor = vec3(0.32, 0.36, 0.42); vAlpha = 0.25; }
      else vColor = riskCol(aRisk);
    } else vColor = tracked > 0.5 ? uTrackCol[1] : uTrackCol[0];
    // focus mode: everything except the selected satellite fades into the background
    if (uFocus > 0.5) { vColor = mix(vColor, vec3(0.42, 0.47, 0.55), 0.7); vAlpha *= 0.16; }
  }`;

const frag = /* glsl */ `
  #include <common>
  #include <logdepthbuf_pars_fragment>
  varying vec3 vColor; varying float vAlpha;
  void main() {
    #include <logdepthbuf_fragment>
    vec2 c = gl_PointCoord - 0.5;
    float d = length(c);
    if (d > 0.5) discard;
    float a = smoothstep(0.5, 0.18, d) * vAlpha;
    gl_FragColor = vec4(vColor, a);
  }`;

const col = (h) => new THREE.Color(h);

export class ObjectCloud {
  constructor(buffer, meta) {
    const stride = meta.stride;
    const f = new Float32Array(buffer);
    this.count = meta.count;
    this.data = f;
    this.stride = stride;
    const n = this.count;
    const attr = (k) => {
      const out = new Float32Array(n);
      for (let j = 0; j < n; j++) out[j] = f[j * stride + k];
      return out;
    };
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    const names = ["aA", "aE", "aI", "aRaan", "aArgp", "aM0", "aCode"];
    names.forEach((nm, k) => g.setAttribute(nm, new THREE.BufferAttribute(attr(k), 1)));
    this.riskAttr = new THREE.BufferAttribute(new Float32Array(n).fill(-1), 1);
    g.setAttribute("aRisk", this.riskAttr);
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 80);
    this.catIndex = attr(7);
    this.pointOf = new Int32Array(n);
    for (let j = 0; j < n; j++) this.pointOf[this.catIndex[j] | 0] = j;
    this.uniforms = {
      uTime: { value: 0 }, uExag: { value: 3 }, uPointSize: { value: 1 }, uPixelRatio: { value: Math.min(devicePixelRatio, 2) },
      uColorMode: { value: 0 }, uBandMask: { value: 15 }, uStatusMask: { value: 7 }, uSizeMask: { value: 7 },
      uTrackedMode: { value: 0 }, uJ2: { value: 1 }, uFocus: { value: 0 },
      uStatusCol: { value: PALETTE.status.map(col) }, uBandCol: { value: PALETTE.band.map(col) },
      uSizeCol: { value: PALETTE.size.map(col) }, uTrackCol: { value: PALETTE.tracking.map(col) },
    };
    const m = new THREE.ShaderMaterial({
      vertexShader: vert, fragmentShader: frag, uniforms: this.uniforms,
      transparent: true, depthWrite: false,
    });
    this.points = new THREE.Points(g, m);
    this.points.frustumCulled = false;
    this.geometry = g;
    this.setFraction(0.2);
  }

  setFraction(fr) {
    this.fraction = fr;
    this.geometry.setDrawRange(0, Math.max(1, Math.floor(this.count * fr)));
  }

  elements(catIdx) {
    const j = this.pointOf[catIdx];
    const f = this.data, s = this.stride;
    return { a: f[j * s], e: f[j * s + 1], i: f[j * s + 2], raan: f[j * s + 3], argp: f[j * s + 4], M0: f[j * s + 5],
             code: f[j * s + 6] };
  }

  decode(code) {
    return { band: code % 4, status: Math.floor(code / 4) % 4, size: Math.floor(code / 16) % 4, tracked: Math.floor(code / 64) % 2 };
  }

  visible(code) {
    const u = this.uniforms, d = this.decode(code);
    const on = (mask, b) => ((mask >> b) & 1) === 1;
    if (!on(u.uBandMask.value, d.band) || !on(u.uStatusMask.value, d.status) || !on(u.uSizeMask.value, d.size)) return false;
    if (u.uTrackedMode.value === 1 && !d.tracked) return false;
    if (u.uTrackedMode.value === 2 && d.tracked) return false;
    return true;
  }

  /** Risk colouring: catalogue indices + quantised risk bytes from the API. */
  setRisk(indices, riskBytes) {
    const arr = this.riskAttr.array;
    arr.fill(-1);
    for (let k = 0; k < indices.length; k++) arr[this.pointOf[indices[k]]] = riskBytes[k] / 255;
    this.riskAttr.needsUpdate = true;
  }

  /** CPU pick: nearest visible point to the mouse in screen space. */
  pick(ndc, camera, width, height, t) {
    const u = this.uniforms, f = this.data, s = this.stride;
    const exag = u.uExag.value, useJ2 = u.uJ2.value > 0.5;
    const n = Math.floor(this.count * this.fraction);
    const mvp = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).elements;
    const camPos = camera.position;
    const px = (ndc.x + 1) * 0.5 * width, py = (1 - ndc.y) * 0.5 * height;
    let best = -1, bestD = 14 * 14, bestDepth = Infinity;
    const p = [0, 0, 0];
    const el = { a: 0, e: 0, i: 0, raan: 0, argp: 0, M0: 0 };
    const earthR = 6.378;
    for (let j = 0; j < n; j++) {
      const code = f[j * s + 6];
      if (!this.visible(code)) continue;
      el.a = f[j * s]; el.e = f[j * s + 1]; el.i = f[j * s + 2]; el.raan = f[j * s + 3]; el.argp = f[j * s + 4]; el.M0 = f[j * s + 5];
      positionAt(el, t, useJ2, p);
      const r = Math.hypot(p[0], p[1], p[2]);
      const k = exaggerate(r, exag) * 0.001;
      const x = p[0] * k, y = p[2] * k, z = -p[1] * k;
      const cx = mvp[0] * x + mvp[4] * y + mvp[8] * z + mvp[12];
      const cy = mvp[1] * x + mvp[5] * y + mvp[9] * z + mvp[13];
      const cw = mvp[3] * x + mvp[7] * y + mvp[11] * z + mvp[15];
      if (cw <= 0) continue;
      const sx = (cx / cw + 1) * 0.5 * width, sy = (1 - cy / cw) * 0.5 * height;
      const d2 = (sx - px) ** 2 + (sy - py) ** 2;
      if (d2 > bestD + 30) continue;
      // occluded by Earth? (segment camera -> point intersects sphere)
      const dx = x - camPos.x, dy = y - camPos.y, dz = z - camPos.z;
      const L = Math.hypot(dx, dy, dz);
      const tc = -(camPos.x * dx + camPos.y * dy + camPos.z * dz) / L;
      if (tc > 0 && tc < L) {
        const qx = camPos.x + dx / L * tc, qy = camPos.y + dy / L * tc, qz = camPos.z + dz / L * tc;
        if (Math.hypot(qx, qy, qz) < earthR) continue;
      }
      if (d2 < bestD || (d2 < bestD + 30 && L < bestDepth)) { best = j; bestD = Math.min(d2, bestD); bestDepth = L; }
    }
    return best < 0 ? null : (this.catIndex[best] | 0);
  }
}
