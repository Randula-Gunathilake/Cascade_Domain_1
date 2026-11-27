// Procedural 3-D models (no external assets needed): Earth, satellites, dead satellites,
// debris fragments, a space station, the ADR servicer tug, shield panels.
import * as THREE from "three";

const std = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.55, ...extra });

function panelTexture(dead = false) {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const g = c.getContext("2d");
  g.fillStyle = dead ? "#2a2f3a" : "#0b2a5b";
  g.fillRect(0, 0, 128, 64);
  g.strokeStyle = dead ? "#3b4252" : "#3b82f6";
  g.lineWidth = 1;
  for (let x = 0; x <= 128; x += 16) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, 64); g.stroke(); }
  for (let y = 0; y <= 64; y += 16) { g.beginPath(); g.moveTo(0, y); g.lineTo(128, y); g.stroke(); }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/** Active (or dead) satellite ~ 1 unit wide. */
export function makeSatellite({ dead = false, shielded = false } = {}) {
  const g = new THREE.Group();
  const foil = std(dead ? 0x6b5a3a : 0xd4a017, { metalness: 0.85, roughness: 0.35 });
  const bus = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.3, 0.3), foil);
  g.add(bus);
  const panelMat = new THREE.MeshStandardMaterial({ map: panelTexture(dead), metalness: 0.3, roughness: 0.5, side: THREE.DoubleSide });
  const armMat = std(0x9ca3af);
  for (const s of [-1, 1]) {
    const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.18), armMat);
    arm.rotation.z = Math.PI / 2;
    arm.position.x = s * 0.26;
    g.add(arm);
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.62, 0.01, 0.26), panelMat);
    panel.position.x = s * 0.66;
    if (dead && s > 0) { panel.rotation.z = 0.7; panel.position.y = 0.12; }   // broken wing
    g.add(panel);
  }
  const dish = new THREE.Mesh(new THREE.SphereGeometry(0.12, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2.6),
    std(0xe5e7eb, { side: THREE.DoubleSide, metalness: 0.2 }));
  dish.rotation.x = Math.PI;
  dish.position.y = -0.2;
  g.add(dish);
  const ant = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.16), armMat);
  ant.position.y = 0.23;
  g.add(ant);
  if (shielded) g.add(makeShieldPanel());
  g.userData.kind = dead ? "dead" : "active";
  return g;
}

/** Add-on stuffed-Whipple shield panel (the in-orbit upgrade kit). */
export function makeShieldPanel() {
  const grp = new THREE.Group();
  const bumper = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.36, 0.012),
    new THREE.MeshStandardMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.45, metalness: 0.6, roughness: 0.2 }));
  bumper.position.z = 0.26;
  const blanket = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.32, 0.02), std(0xf1f5f9, { metalness: 0.1, roughness: 0.9 }));
  blanket.position.z = 0.2;
  grp.add(bumper, blanket);
  grp.userData.kind = "shield";
  return grp;
}

/** Irregular debris fragment. */
export function makeDebris(seed = 1, color = 0x9ca3af) {
  let s = seed * 9301 + 49297;
  const rnd = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
  const geo = new THREE.IcosahedronGeometry(0.25, 1);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const k = 0.6 + rnd() * 0.8;
    pos.setXYZ(i, pos.getX(i) * k, pos.getY(i) * k * (0.5 + rnd() * 0.6), pos.getZ(i) * k);
  }
  geo.computeVertexNormals();
  const m = new THREE.Mesh(geo, std(color, { flatShading: true, roughness: 0.7, metalness: 0.6 }));
  m.userData.kind = "debris";
  return m;
}

/** Station-class structure (truss, modules, large arrays). */
export function makeStation() {
  const g = new THREE.Group();
  const truss = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.06, 0.06), std(0x9ca3af));
  g.add(truss);
  const mod = std(0xd1d5db, { metalness: 0.4 });
  for (let k = -1; k <= 1; k++) {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.55, 16), mod);
    m.rotation.x = Math.PI / 2;
    m.position.set(k * 0.25, 0, 0);
    g.add(m);
  }
  const pm = new THREE.MeshStandardMaterial({ map: panelTexture(true), side: THREE.DoubleSide, metalness: 0.3 });
  for (const x of [-1, -0.75, 0.75, 1]) for (const z of [-1, 1]) {
    const p = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.01, 0.7), pm);
    p.position.set(x, 0, z * 0.42);
    g.add(p);
  }
  g.userData.kind = "station";
  return g;
}

/** Active Debris Removal servicer tug with robotic arm and capture claw. */
export function makeTug() {
  const g = new THREE.Group();
  const body = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.3, 0.42), std(0xe2e8f0, { metalness: 0.3 }));
  g.add(body);
  const stripe = new THREE.Mesh(new THREE.BoxGeometry(0.305, 0.06, 0.425), std(0x2dd4bf, { emissive: 0x0f766e, emissiveIntensity: 0.6 }));
  g.add(stripe);
  const pm = new THREE.MeshStandardMaterial({ map: panelTexture(false), side: THREE.DoubleSide });
  for (const s of [-1, 1]) {
    const p = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.01, 0.22), pm);
    p.position.x = s * 0.42;
    g.add(p);
  }
  const arm = std(0xf8fafc, { metalness: 0.2 });
  const a1 = new THREE.Mesh(new THREE.CylinderGeometry(0.02, 0.02, 0.32), arm);
  a1.position.set(0, 0.12, 0.33); a1.rotation.x = Math.PI / 3;
  const a2 = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.018, 0.26), arm);
  a2.position.set(0, 0.2, 0.55); a2.rotation.x = Math.PI / 2;
  g.add(a1, a2);
  for (const s of [-1, 1]) {
    const f = new THREE.Mesh(new THREE.BoxGeometry(0.015, 0.08, 0.015), std(0xfacc15));
    f.position.set(s * 0.04, 0.2, 0.69); f.rotation.z = s * 0.4;
    g.add(f);
  }
  const nozzle = new THREE.Mesh(new THREE.ConeGeometry(0.07, 0.12, 16, 1, true), std(0x475569, { side: THREE.DoubleSide }));
  nozzle.rotation.x = -Math.PI / 2; nozzle.position.z = -0.27;
  g.add(nozzle);
  const flame = new THREE.Mesh(new THREE.ConeGeometry(0.05, 0.25, 12),
    new THREE.MeshBasicMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.7 }));
  flame.rotation.x = -Math.PI / 2; flame.position.z = -0.45;
  flame.name = "flame";
  g.add(flame);
  g.userData.kind = "tug";
  return g;
}

/** Earth with day texture, night lights, atmosphere glow; procedural fallback when offline. */
export function makeEarth(radius) {
  const group = new THREE.Group();
  const geo = new THREE.SphereGeometry(radius, 96, 64);
  const mat = new THREE.MeshPhongMaterial({ color: 0x1e3a5f, emissive: 0x050b16, shininess: 12, specular: 0x223344 });
  const mesh = new THREE.Mesh(geo, mat);
  group.add(mesh);
  const loader = new THREE.TextureLoader();
  loader.setCrossOrigin("anonymous");
  const base = "https://cdn.jsdelivr.net/gh/mrdoob/three.js@r160/examples/textures/planets/";
  loader.load(base + "earth_atmos_2048.jpg", (t) => {
    t.colorSpace = THREE.SRGBColorSpace;
    mat.map = t; mat.color.set(0xffffff); mat.needsUpdate = true;
  }, undefined, () => { mat.color.set(0x1d4ed8); mat.needsUpdate = true; });
  loader.load(base + "earth_lights_2048.png", (t) => {
    t.colorSpace = THREE.SRGBColorSpace;
    mat.emissiveMap = t; mat.emissive.set(0xffcc88); mat.emissiveIntensity = 0.55; mat.needsUpdate = true;
  }, undefined, () => {});
  // latitude/longitude grid as a subtle fallback structure
  const grid = new THREE.LineSegments(new THREE.WireframeGeometry(new THREE.SphereGeometry(radius * 1.001, 24, 12)),
    new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.25 }));
  group.add(grid);
  const atm = new THREE.Mesh(new THREE.SphereGeometry(radius * 1.035, 64, 48), new THREE.ShaderMaterial({
    transparent: true, side: THREE.BackSide, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `varying vec3 vN; varying vec3 vV;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main(){ vN = normalize(normalMatrix*normal); vec4 mv = modelViewMatrix*vec4(position,1.0); vV = normalize(-mv.xyz);
      gl_Position = projectionMatrix*mv;
      #include <logdepthbuf_vertex>
      }`,
    fragmentShader: `varying vec3 vN; varying vec3 vV;
      #include <common>
      #include <logdepthbuf_pars_fragment>
      void main(){
      #include <logdepthbuf_fragment>
      float f = pow(1.0 - abs(dot(vN, vV)), 3.0); gl_FragColor = vec4(0.3,0.6,1.0,1.0)*f*1.4; }`,
  }));
  group.add(atm);
  group.userData.surface = mesh;
  return group;
}

/** Keeps a model at a roughly constant on-screen size (true scale would be invisible). */
export function screenScale(obj, camera, pixels = 40, viewportH = 800) {
  const d = camera.position.distanceTo(obj.getWorldPosition(new THREE.Vector3()));
  const worldPerPixel = (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * d) / viewportH;
  obj.scale.setScalar(Math.max(1e-6, worldPerPixel * pixels));
}
