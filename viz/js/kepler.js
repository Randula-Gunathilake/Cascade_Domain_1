// Orbital mechanics shared by the viewer (mirrors sim/orbits.py AnalyticPropagator).
import * as THREE from "three";

export const MU = 398600.4418;   // km^3/s^2
export const RE = 6378.137;      // km
export const J2 = 1.08262668e-3;
export const OMEGA_E = 7.2921159e-5;
export const KM = 1 / 1000;      // scene units: 1 unit = 1000 km
export const EPOCH_MS = Date.UTC(2199, 0, 1, 0, 0, 0);

export function rates(a, e, i, useJ2 = true) {
  const n = Math.sqrt(MU / (a * a * a));
  const p = a * (1 - e * e);
  const k = useJ2 ? 1.5 * J2 * (RE / p) ** 2 * n : 0;
  const si = Math.sin(i);
  return {
    n,
    Od: -k * Math.cos(i),
    wd: k * (2 - 2.5 * si * si),
    Md: n + k * Math.sqrt(1 - e * e) * (1 - 1.5 * si * si),
  };
}

export function solveKepler(M, e) {
  M = ((M % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
  let E = e < 0.8 ? M + e * Math.sin(M) : Math.PI;
  for (let k = 0; k < 12; k++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
  return E;
}

/** ECI position (km) of elements {a,e,i,raan,argp,M0} at t seconds after epoch. */
export function positionAt(el, t, useJ2 = true, out = [0, 0, 0]) {
  const { Od, wd, Md } = rates(el.a, el.e, el.i, useJ2);
  const E = solveKepler(el.M0 + Md * t, el.e);
  const cE = Math.cos(E), sE = Math.sin(E);
  const xp = el.a * (cE - el.e), yp = el.a * Math.sqrt(1 - el.e * el.e) * sE;
  const O = el.raan + Od * t, w = el.argp + wd * t;
  const cO = Math.cos(O), sO = Math.sin(O), cw = Math.cos(w), sw = Math.sin(w);
  const ci = Math.cos(el.i), si = Math.sin(el.i);
  out[0] = xp * (cO * cw - sO * sw * ci) + yp * (-cO * sw - sO * cw * ci);
  out[1] = xp * (sO * cw + cO * sw * ci) + yp * (-sO * sw + cO * cw * ci);
  out[2] = xp * (sw * si) + yp * (cw * si);
  return out;
}

/** Points along one full orbit (frozen at time t) for drawing the track. */
export function orbitTrack(el, t, n = 256, useJ2 = true) {
  const pts = [];
  const r = rates(el.a, el.e, el.i, useJ2);
  const O = el.raan + r.Od * t, w = el.argp + r.wd * t;
  const frozen = { ...el, raan: O, argp: w };
  for (let k = 0; k <= n; k++) {
    const M = (2 * Math.PI * k) / n;
    pts.push(positionAt({ ...frozen, M0: M }, 0, false));
  }
  return pts;
}

/** Radial exaggeration of low altitudes so that the thin LEO shell is readable. */
export function exaggerate(rkm, exag) {
  const alt = rkm - RE;
  const alt2 = alt + (exag - 1) * Math.min(Math.max(alt, 0), 2000);
  return (RE + alt2) / rkm;
}

/** ECI km -> three.js scene vector (y up = Earth's north pole), with altitude exaggeration. */
export function toScene(eci, exag = 1, target = new THREE.Vector3()) {
  const r = Math.hypot(eci[0], eci[1], eci[2]);
  const f = (r > 1e-6 ? exaggerate(r, exag) : 1) * KM;
  return target.set(eci[0] * f, eci[2] * f, -eci[1] * f);
}

/** Scene displacement for a small ECI offset around a point (no exaggeration of the offset itself). */
export function offsetToScene(d, scale = 1, target = new THREE.Vector3()) {
  return target.set(d[0] * KM * scale, d[2] * KM * scale, -d[1] * KM * scale);
}

export function gmst(t) {
  return (OMEGA_E * t) % (2 * Math.PI);
}

export function fmtTime(t) {
  const d = new Date(EPOCH_MS + t * 1000);
  const pad = (x) => String(x).padStart(2, "0");
  // Date can't represent the year 2199 issue-free in every locale -> format manually
  return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ` +
    `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())} UTC`;
}
