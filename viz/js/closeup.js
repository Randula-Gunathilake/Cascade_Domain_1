// Labelled 3-D close-up of the selected object (shown at the top of the Object tab).
import * as THREE from "three";
import { makeSatellite, makeDebris, makeStation, makeBeamStation } from "./models.js";

const PARTS = {
  active: [
    { part: "array", text: "Solar arrays: power", side: "left" },
    { part: "antenna", text: "Antenna: talks to Earth", side: "left" },
    { part: "thruster", text: "Thrusters: dodge debris", side: "left" },
    { part: "bus", text: "Bus: computer, fuel, battery", side: "right" },
    { part: "dock", text: "Docking plate: for servicing", side: "right" },
    { part: "shield", text: "Shield kit: stops small debris", side: "right" },
  ],
  dead: [
    { part: "array", text: "Broken array: no power", side: "left" },
    { part: "thruster", text: "Empty thrusters: cannot dodge", side: "left" },
    { part: "bus", text: "Dead bus: tumbling", side: "right" },
    { part: "dock", text: "Grapple point for the removal tug", side: "right" },
  ],
  debris: [
    { part: "fragment", text: "Fragment: cannot be steered", side: "left" },
    { part: "fragment", text: "Hits at about 10 km/s", side: "right" },
  ],
  beamstation: [
    { part: "emitter", text: "Beam director: plasma-ablation beam", side: "left" },
    { part: "lidar", text: "LiDAR: size and shape of fragments", side: "left" },
    { part: "array", text: "Solar arrays: power", side: "left" },
    { part: "camera", text: "Camera: material classification", side: "right" },
    { part: "radiator", text: "Radiators: dump beam heat", side: "right" },
    { part: "link", text: "Crosslink: shares targets", side: "right" },
  ],
  station: [
    { part: "array", text: "Huge arrays: big target", side: "left" },
    { part: "module", text: "Pressurised modules", side: "right" },
    { part: "truss", text: "Truss: capture with several tugs", side: "right" },
  ],
};

export class CloseUp {
  constructor() {
    this.el = document.createElement("div");
    this.el.className = "closeup";
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.el.appendChild(this.renderer.domElement);
    this.svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    this.svg.setAttribute("class", "closeup-lines");
    this.el.appendChild(this.svg);
    this.labelLayer = document.createElement("div");
    this.labelLayer.className = "closeup-labels";
    this.el.appendChild(this.labelLayer);
    this.caption = document.createElement("div");
    this.caption.className = "closeup-caption";
    this.el.appendChild(this.caption);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 2, 0.01, 100);
    this.camera.position.set(0.35, 0.8, 2.9);
    this.camera.lookAt(0, 0, 0);
    this.scene.add(new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 1.3));
    const key = new THREE.DirectionalLight(0xffffff, 2.6);
    key.position.set(2, 3, 4);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x7dd3fc, 1.2);
    rim.position.set(-3, 1, -2);
    this.scene.add(rim);
    this.model = null;
    this.items = [];
    this.t = 0;
  }

  set(kind, { shielded = false, caption = "" } = {}) {
    if (this.model) this.scene.remove(this.model);
    this.model = kind === "station" ? makeStation() : kind === "debris" ? makeDebris(5)
      : kind === "beamstation" ? makeBeamStation() : makeSatellite({ dead: kind === "dead", shielded });
    if (kind === "debris") this.model.scale.setScalar(2.2);
    if (kind === "station") this.model.scale.setScalar(0.85);
    if (kind === "beamstation") { this.model.scale.setScalar(0.95); this.model.rotation.order = "YXZ"; }
    this.scene.add(this.model);
    this.kind = kind;
    this.caption.textContent = caption;
    this.labelLayer.innerHTML = "";
    this.svg.innerHTML = "";
    this.items = [];
    for (const p of PARTS[kind] || []) {
      const obj = kind === "debris" ? this.model : this.model.getObjectByName(p.part);
      if (!obj) continue;
      const d = document.createElement("div");
      d.className = "closeup-label " + p.side;
      d.textContent = p.text;
      this.labelLayer.appendChild(d);
      const line = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
      this.svg.appendChild(line);
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("r", "2.5");
      this.svg.appendChild(dot);
      this.items.push({ ...p, obj, d, line, dot });
    }
  }

  render(dt) {
    if (!this.model || !this.el.isConnected) return;
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    if (this._w !== w || this._h !== h) {
      this._w = w; this._h = h;
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    }
    this.t += dt;
    // gentle swing (not a full turn) so every labelled part stays in view
    this.model.rotation.y = Math.sin(this.t * 0.45) * 0.55;
    if (this.kind === "dead") this.model.rotation.z = Math.sin(this.t * 0.3) * 0.25;
    this.renderer.render(this.scene, this.camera);
    // place labels in two columns and draw leader lines to the projected parts
    const cols = { left: this.items.filter((i) => i.side === "left"), right: this.items.filter((i) => i.side === "right") };
    for (const [side, arr] of Object.entries(cols)) {
      arr.forEach((it, k) => {
        const y = 34 + (k * (h - 52)) / Math.max(1, arr.length - 1 || 1) + (arr.length === 1 ? (h - 52) / 2 : 0);
        it.d.style.top = `${y - it.d.offsetHeight / 2}px`;     // labels may wrap to two lines: centre them on the leader
        const p = it.obj.getWorldPosition(new THREE.Vector3()).project(this.camera);
        const px = (p.x + 1) / 2 * w, py = (1 - p.y) / 2 * h;
        const lx = side === "left" ? it.d.offsetWidth + 10 : w - it.d.offsetWidth - 10;
        it.line.setAttribute("points", `${lx},${y} ${(lx + px) / 2},${y} ${px},${py}`);
        it.dot.setAttribute("cx", px); it.dot.setAttribute("cy", py);
      });
    }
  }
}
