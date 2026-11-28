// Procedural 3-D models (no external assets needed): Earth, satellites, dead satellites,
// debris fragments, a space station, the ADR servicer tug, shield panels.
import * as THREE from "three";

const std = (color, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.45, metalness: 0.55, ...extra });

function panelTexture(dead = false) {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 128;
  const g = c.getContext("2d");
  const grd = g.createLinearGradient(0, 0, 256, 128);
  grd.addColorStop(0, dead ? "#262b35" : "#123a7a");
  grd.addColorStop(1, dead ? "#1b1f27" : "#0a2556");
  g.fillStyle = grd;
  g.fillRect(0, 0, 256, 128);
  g.strokeStyle = dead ? "#3b4252" : "#7fb2ff";
  g.lineWidth = 1.2;
  for (let x = 0; x <= 256; x += 21.33) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, 128); g.stroke(); }
  for (let y = 0; y <= 128; y += 21.33) { g.beginPath(); g.moveTo(0, y); g.lineTo(256, y); g.stroke(); }
  g.strokeStyle = dead ? "#4b5563" : "#cbd5e1"; g.lineWidth = 4; g.strokeRect(2, 2, 252, 124);
  if (dead) { g.strokeStyle = "#111"; g.lineWidth = 3; g.beginPath(); g.moveTo(40, 0); g.lineTo(120, 128); g.moveTo(150, 0); g.lineTo(200, 90); g.stroke(); }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

function foilTexture(dead = false) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const g = c.getContext("2d");
  g.fillStyle = dead ? "#5b4a2e" : "#d9a521"; g.fillRect(0, 0, 128, 128);
  // crinkled multi-layer insulation
  for (let i = 0; i < 90; i++) {
    g.strokeStyle = `rgba(${dead ? "40,30,15" : "255,236,170"},${0.15 + Math.random() * 0.35})`;
    g.lineWidth = 1 + Math.random() * 2;
    g.beginPath(); const x = Math.random() * 128, y = Math.random() * 128;
    g.moveTo(x, y); g.lineTo(x + (Math.random() - 0.5) * 50, y + (Math.random() - 0.5) * 50); g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

/**
 * Active (or dead) satellite ~1.9 units wide. Named parts (bus, array, antenna, thruster,
 * dock, shield) are used by the labelled close-up in the Object tab.
 * Orientation: -y faces Earth (antenna), +z is the direction of flight (shield), -z aft (thrusters, dock).
 */
export function makeSatellite({ dead = false, shielded = false } = {}) {
  const g = new THREE.Group();
  const body = new THREE.Group();
  g.add(body);
  const foil = new THREE.MeshStandardMaterial({ map: foilTexture(dead), metalness: 0.75, roughness: 0.35,
    emissive: dead ? 0x000000 : 0x3a2600, emissiveIntensity: 0.6 });
  const bus = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.34, 0.34), foil);
  bus.name = "bus";
  bus.add(new THREE.LineSegments(new THREE.EdgesGeometry(bus.geometry), new THREE.LineBasicMaterial({ color: dead ? 0x2b2316 : 0x7a5a12 })));
  body.add(bus);
  const panelMat = new THREE.MeshStandardMaterial({ map: panelTexture(dead), metalness: 0.35, roughness: 0.45, side: THREE.DoubleSide,
    emissive: dead ? 0x000000 : 0x0b2a66, emissiveIntensity: 0.55 });
  const armMat = std(0xcbd5e1, { metalness: 0.7 });
  for (const s of [-1, 1]) {
    const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, 0.2), armMat);
    arm.rotation.z = Math.PI / 2;
    arm.position.x = s * 0.28;
    body.add(arm);
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.68, 0.012, 0.3), panelMat);
    panel.position.x = s * 0.72;
    if (s < 0) panel.name = "array";
    if (dead && s > 0) { panel.rotation.z = 0.8; panel.position.set(0.62, 0.2, 0); }   // broken wing
    body.add(panel);
  }
  const dish = new THREE.Mesh(new THREE.SphereGeometry(0.14, 24, 10, 0, Math.PI * 2, 0, Math.PI / 2.6),
    std(0xf8fafc, { side: THREE.DoubleSide, metalness: 0.15, roughness: 0.6 }));
  dish.rotation.x = Math.PI;
  dish.position.y = -0.24;
  dish.name = "antenna";
  body.add(dish);
  const feed = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.12), armMat);
  feed.position.y = -0.3;
  body.add(feed);
  const tracker = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.07, 12), std(0x334155));
  tracker.position.set(0.09, 0.2, 0.06);
  body.add(tracker);
  // thrusters on the aft face
  const nozMat = std(0x64748b, { metalness: 0.8, side: THREE.DoubleSide });
  for (const [x, y] of [[-0.12, -0.11], [0.12, -0.11], [-0.12, 0.11], [0.12, 0.11]]) {
    const n = new THREE.Mesh(new THREE.ConeGeometry(0.028, 0.06, 12, 1, true), nozMat);
    n.rotation.x = Math.PI / 2;
    n.position.set(x, y, -0.2);
    if (x < 0 && y < 0) n.name = "thruster";
    body.add(n);
  }
  // docking / grapple ring (lets a servicer or removal tug capture it)
  const dock = new THREE.Mesh(new THREE.TorusGeometry(0.06, 0.012, 8, 24), std(0xe2e8f0, { metalness: 0.8 }));
  dock.position.z = -0.175;
  dock.name = "dock";
  body.add(dock);
  if (shielded) body.add(makeShieldPanel());
  g.userData.kind = dead ? "dead" : "active";
  g.userData.body = body;
  return g;
}

/** Add-on stuffed-Whipple shield panel (the in-orbit upgrade kit), on the ram (+z) face. */
export function makeShieldPanel() {
  const grp = new THREE.Group();
  grp.name = "shield";
  const bumper = new THREE.Mesh(new THREE.BoxGeometry(0.46, 0.4, 0.012),
    new THREE.MeshStandardMaterial({ color: 0x7dd3fc, transparent: true, opacity: 0.55, metalness: 0.6, roughness: 0.2,
      emissive: 0x0e7490, emissiveIntensity: 0.5 }));
  bumper.position.z = 0.29;
  bumper.add(new THREE.LineSegments(new THREE.EdgesGeometry(bumper.geometry), new THREE.LineBasicMaterial({ color: 0x67e8f9 })));
  const blanket = new THREE.Mesh(new THREE.BoxGeometry(0.4, 0.34, 0.025), std(0xf1f5f9, { metalness: 0.1, roughness: 0.9 }));
  blanket.position.z = 0.22;
  for (const [x, y] of [[-0.19, -0.16], [0.19, -0.16], [-0.19, 0.16], [0.19, 0.16]]) {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.006, 0.12), std(0xcbd5e1));
    post.rotation.x = Math.PI / 2;
    post.position.set(x, y, 0.23);
    grp.add(post);
  }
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
  truss.name = "truss";
  g.add(truss);
  const mod = std(0xd1d5db, { metalness: 0.4 });
  for (let k = -1; k <= 1; k++) {
    const m = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 0.55, 16), mod);
    m.rotation.x = Math.PI / 2;
    m.position.set(k * 0.25, 0, 0);
    if (k === 0) m.name = "module";
    g.add(m);
  }
  const pm = new THREE.MeshStandardMaterial({ map: panelTexture(true), side: THREE.DoubleSide, metalness: 0.3 });
  for (const x of [-1, -0.75, 0.75, 1]) for (const z of [-1, 1]) {
    const p = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.01, 0.7), pm);
    p.position.set(x, 0, z * 0.42);
    if (x === -1 && z === 1) p.name = "array";
    g.add(p);
  }
  g.userData.kind = "station";
  return g;
}

/**
 * Plasma-beam station: hexagonal bus, beam director (telescope + primary mirror) on +z,
 * LiDAR dome and camera beside it, radiators and solar arrays, crosslink dish on -z.
 */
export function makeBeamStation() {
  const g = new THREE.Group();
  const white = std(0xe2e8f0, { metalness: 0.35, roughness: 0.5 });
  const dark = std(0x334155, { metalness: 0.6, roughness: 0.4 });
  const bus = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.22, 0.42, 6), white);
  bus.rotation.x = Math.PI / 2;
  bus.name = "bus";
  g.add(bus);
  const band = new THREE.Mesh(new THREE.CylinderGeometry(0.225, 0.225, 0.06, 6), std(0x7c3aed, { emissive: 0x4c1d95, emissiveIntensity: 0.8 }));
  band.rotation.x = Math.PI / 2;
  band.position.z = 0.12;
  g.add(band);
  // beam director: tube + primary mirror + glowing emitter
  const tube = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.17, 0.5, 24, 1, true), std(0x1e293b, { side: THREE.DoubleSide, metalness: 0.7 }));
  tube.rotation.x = Math.PI / 2;
  tube.position.z = 0.46;
  tube.name = "emitter";
  g.add(tube);
  const mirror = new THREE.Mesh(new THREE.CircleGeometry(0.145, 32), new THREE.MeshStandardMaterial({ color: 0xc4b5fd, metalness: 1, roughness: 0.08, emissive: 0x5b21b6, emissiveIntensity: 0.35 }));
  mirror.position.z = 0.25;
  mirror.name = "mirror";
  g.add(mirror);
  const emitter = new THREE.Mesh(new THREE.SphereGeometry(0.035, 16, 12), new THREE.MeshBasicMaterial({ color: 0xc4b5fd }));
  emitter.position.z = 0.7;
  emitter.name = "glow";
  g.add(emitter);
  // LiDAR dome and camera
  const lidar = new THREE.Mesh(new THREE.SphereGeometry(0.075, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2), std(0x10b981, { emissive: 0x065f46, emissiveIntensity: 0.6, metalness: 0.2 }));
  lidar.position.set(0.0, 0.22, 0.1);
  lidar.name = "lidar";
  g.add(lidar);
  const cam = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.12, 16), dark);
  cam.rotation.x = Math.PI / 2;
  cam.position.set(0.16, 0.16, 0.25);
  cam.name = "camera";
  g.add(cam);
  // radiators (heat from the beam) and solar arrays
  const radMat = std(0xf8fafc, { metalness: 0.1, roughness: 0.85, side: THREE.DoubleSide });
  for (const s of [-1, 1]) {
    const rad = new THREE.Mesh(new THREE.BoxGeometry(0.012, 0.36, 0.5), radMat);
    rad.position.set(s * 0.32, 0, -0.05);
    if (s > 0) rad.name = "radiator";
    g.add(rad);
    const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.3), std(0xcbd5e1));
    arm.rotation.z = Math.PI / 2;
    arm.position.set(s * 0.45, 0, -0.12);
    g.add(arm);
    const pm = new THREE.MeshStandardMaterial({ map: panelTexture(false), side: THREE.DoubleSide, emissive: 0x0b2a66, emissiveIntensity: 0.5 });
    const panel = new THREE.Mesh(new THREE.BoxGeometry(0.7, 0.012, 0.32), pm);
    panel.position.set(s * 0.95, 0, -0.12);
    if (s < 0) panel.name = "array";
    g.add(panel);
  }
  // crosslink dish (shares targets with the network)
  const dish = new THREE.Mesh(new THREE.SphereGeometry(0.1, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2.8), std(0xf1f5f9, { side: THREE.DoubleSide, metalness: 0.2 }));
  dish.rotation.x = -Math.PI / 2;
  dish.position.z = -0.3;
  dish.name = "link";
  g.add(dish);
  g.userData.kind = "beamstation";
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
