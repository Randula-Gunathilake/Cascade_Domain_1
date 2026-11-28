// Encounter lab: satellite-centred 3-D view of one close approach (RTN frame).
// 1 scene unit = 10 m.  Axes: x = along-track (T), y = radial (R, up), z = cross-track (N).
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { CSS2DObject } from "three/addons/renderers/CSS2DRenderer.js";
import { makeSatellite, makeDebris, makeShieldPanel, screenScale } from "./models.js";

const U = 100;                 // km -> scene units (10 m)
const rtn = (v) => new THREE.Vector3(v[1] * U, v[0] * U, v[2] * U);
const ENLARGE = 8;

function label(text, cls = "label3d") {
  const d = document.createElement("div");
  d.className = cls;
  d.textContent = text;
  return new CSS2DObject(d);
}

export class EncounterLab {
  constructor(dom) {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x04060c);
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1e6);
    this.camera.position.set(60, 40, 90);
    this.controls = new OrbitControls(this.camera, dom);
    this.controls.enableDamping = true;
    this.controls.enabled = false;
    this.scene.add(new THREE.AmbientLight(0x8899aa, 0.7));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(50, 80, 40);
    this.scene.add(sun);
    const grid = new THREE.PolarGridHelper(200, 8, 8, 64, 0x1e293b, 0x111827);
    grid.position.y = -0.01;
    this.scene.add(grid);
    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.active = false;
    this.t0 = performance.now();
    this.show = "after";
    this.data = null;
  }

  axes() {
    const g = new THREE.Group();
    const mk = (dir, col, txt) => {
      const arr = new THREE.ArrowHelper(dir, new THREE.Vector3(), 30, col, 4, 2);
      g.add(arr);
      const l = label(txt, "label3d small");
      l.position.copy(dir.clone().multiplyScalar(34));
      g.add(l);
    };
    mk(new THREE.Vector3(0, 1, 0), 0x60a5fa, "R radial (up)");
    mk(new THREE.Vector3(1, 0, 0), 0xf97316, "T along-track");
    mk(new THREE.Vector3(0, 0, 1), 0x34d399, "N cross-track");
    return g;
  }

  load(res, which = "solution") {
    this.data = res;
    this.which = which;
    const r = res[which];
    this.root.clear();
    this.root.add(this.axes());
    const shielded = r.consequence.shielded;
    const sat = makeSatellite({ shielded });
    const realSpan = 2 * r.target.radius_m / 10;       // scene units (10 m)
    sat.scale.setScalar((realSpan / 1.9) * ENLARGE);
    this.root.add(sat);
    this.sat = sat;
    this.satRealScale = sat.scale.x;
    // hard-body sphere (real size)
    const hbr = new THREE.Mesh(new THREE.SphereGeometry(r.risk.hbr_m / 10, 24, 16),
      new THREE.MeshBasicMaterial({ color: 0xef4444, wireframe: true, transparent: true, opacity: 0.35 }));
    this.root.add(hbr);
    const hl = label(`hard-body radius ${r.risk.hbr_m.toFixed(1)} m`, "label3d small");
    hl.position.set(0, r.risk.hbr_m / 10 + 3, 0);
    this.root.add(hl);

    const vrel = new THREE.Vector3(...[r.geometry.v_rel_rtn[1], r.geometry.v_rel_rtn[0], r.geometry.v_rel_rtn[2]]).normalize();
    // B-plane (perpendicular to relative velocity)
    const size = Math.max(60, (r.risk.sigma_b_m / 10) * 5);
    const plane = new THREE.Mesh(new THREE.PlaneGeometry(size, size),
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.06, side: THREE.DoubleSide, depthWrite: false }));
    plane.lookAt(vrel);
    this.root.add(plane);
    const bl = label("encounter plane (B-plane)", "label3d small");
    bl.position.copy(new THREE.Vector3(size / 2, size / 2, 0).applyQuaternion(plane.quaternion));
    this.root.add(bl);

    const anim = r.animation;
    const sel = (arr) => {
      // only +-1.2 s around TCA (+-12 km) so the geometry fits
      const pts = [];
      anim.t_s.forEach((t, k) => { if (Math.abs(t) <= 1.2 + 1e-6) pts.push(rtn(arr[k])); });
      if (pts.length < 2) { const k = anim.t_s.length >> 1; pts.push(rtn(arr[k - 1]), rtn(arr[k]), rtn(arr[k + 1])); }
      return pts;
    };
    // straight-line relative path: rebuild finer from miss + v_rel*t
    const path = (missKm) => {
      const v = r.geometry.v_rel_rtn, pts = [];
      for (let t = -1.2; t <= 1.2001; t += 0.02) pts.push(rtn([missKm[0] + v[0] * t, missKm[1] + v[1] * t, missKm[2] + v[2] * t]));
      return pts;
    };
    const before = path(r.geometry.miss_rtn_km);
    const afterMiss = r.burn ? r.geometry.miss_rtn_km.map((m, i) => m - r.burn.displacement_km[i]) : r.geometry.miss_rtn_km;
    const after = path(afterMiss);
    const line = (pts, col, dashed = false) => {
      const g = new THREE.BufferGeometry().setFromPoints(pts);
      const m = dashed ? new THREE.LineDashedMaterial({ color: col, dashSize: 6, gapSize: 4 }) : new THREE.LineBasicMaterial({ color: col });
      const l = new THREE.Line(g, m);
      if (dashed) l.computeLineDistances();
      return l;
    };
    this.root.add(line(before, 0xf87171, !!r.burn));
    if (r.burn) this.root.add(line(after, 0x2dd4bf));
    this.paths = { before, after };

    // 2-sigma covariance ellipse around where the debris is predicted to cross
    const ell = (center) => {
      const pts = anim.ellipse_2sigma.map((p) => rtn(p).add(rtn(center)));
      pts.push(pts[0].clone());
      return line(pts, 0xfacc15);
    };
    this.root.add(ell(r.geometry.miss_rtn_km));
    const el = label(`2σ uncertainty (σ about ${r.risk.sigma_b_m.toFixed(0)} m)`, "label3d small");
    el.position.copy(rtn(r.geometry.miss_rtn_km)).add(new THREE.Vector3(0, r.risk.sigma_b_m / 10 * 2 + 4, 0));
    this.root.add(el);
    if (r.burn) {
      this.root.add(ell(afterMiss));
      const disp = rtn(r.burn.displacement_km);
      if (disp.length() > 0.01) {
        const arr = new THREE.ArrowHelper(disp.clone().normalize(), new THREE.Vector3(), Math.min(disp.length(), 400), 0x2dd4bf, 6, 3);
        this.root.add(arr);
        const bl2 = label(`burn ${r.burn.dv_ms * 1000 < 1000 ? (r.burn.dv_ms * 1000).toFixed(1) + " mm/s" : r.burn.dv_ms.toFixed(2) + " m/s"}, moves ${(disp.length() * 10).toFixed(0)} m by closest approach`, "label3d conj");
        bl2.position.copy(disp.clone().normalize().multiplyScalar(Math.min(disp.length(), 400) + 8));
        this.root.add(bl2);
      }
    }
    // debris model
    const col = res[which].debris.size_class === "large" ? 0x8b8f98 : 0xa8a29e;
    this.debris = res[which].debris.size_class === "large" ? makeSatellite({ dead: true }) : makeDebris(7, col);
    this.root.add(this.debris);
    this.debrisLabel = label(`${r.debris.label}, ${r.geometry.vrel_kms.toFixed(1)} km/s`, "label3d conj");
    this.root.add(this.debrisLabel);
    const ml = label(`predicted miss ${r.geometry.miss_m.toFixed(0)} m${r.burn ? `, ${r.risk.miss_after_m.toFixed(0)} m after the burn` : ""}`, "label3d");
    ml.position.copy(rtn(r.geometry.miss_rtn_km)).multiplyScalar(0.5).add(new THREE.Vector3(0, -6, 0));
    this.root.add(ml);

    const span = Math.max(80, r.risk.sigma_b_m / 10 * 4, r.geometry.miss_m / 10 * 3);
    this.camera.position.set(span * 0.9, span * 0.6, span * 1.1);
    this.controls.target.set(0, 0, 0);
    this.t0 = performance.now();
    return "rings every 250 m, models enlarged, motion slowed 3x";
  }

  update(viewportH) {
    if (!this.data) return;
    const k = ((performance.now() - this.t0) / 1000) % 8 / 8;        // 8 s loop
    const pts = this.data[this.which].burn ? this.paths.after : this.paths.before;
    const idx = Math.min(pts.length - 1, Math.floor(k * pts.length));
    this.debris.position.copy(pts[idx]);
    this.debris.rotation.x += 0.03; this.debris.rotation.y += 0.02;
    const r = this.data[this.which];
    // never smaller than ~70 px on screen, so the geometry stays readable when zoomed out
    screenScale(this.sat, this.camera, 70, viewportH);
    this.sat.scale.setScalar(Math.max(this.sat.scale.x, this.satRealScale));
    screenScale(this.debris, this.camera, r.debris.size_class === "large" ? 55 : (r.debris.size_class === "small" ? 12 : 20), viewportH);
    this.debrisLabel.position.copy(this.debris.position).add(new THREE.Vector3(0, 5, 0));
    this.controls.update();
  }
}
