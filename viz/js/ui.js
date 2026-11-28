// Parameter panel generated from the server's schema + small DOM helpers.
export const $ = (s, root = document) => root.querySelector(s);
export const $$ = (s, root = document) => [...root.querySelectorAll(s)];

export const AFFECTS_LABEL = {
  trajectory: "Trajectory", uncertainty: "Uncertainty", conjunctions: "Conjunctions", risk: "Risk",
  kessler: "Future", adr: "Removal", playbook: "Encounter lab",
};
// which stale indicator each 'affects' tag lights up
const STALE_KEY = { trajectory: "object", uncertainty: "object", conjunctions: "object", risk: "risk", kessler: "kessler", adr: "adr", playbook: "playbook" };

export function fmtNum(v, digits = 3) {
  if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
  if (typeof v !== "number") return String(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e6) return v.toExponential(digits - 1);
  if (a >= 100) return Math.round(v).toLocaleString();
  return (+v.toPrecision(digits)).toString();
}
export const fmtInt = (v) => (v === null || v === undefined ? "n/a" : Math.round(v).toLocaleString());
export const pct = (v, d = 0) => (v === null || v === undefined ? "n/a" : (v * 100).toFixed(d) + "%");

function fmtParam(spec, v) {
  if (spec.kind === "bool") return v ? "On" : "Off";
  if (spec.kind === "log") return Number(v).toExponential(0).replace("e-", "e-");
  if (spec.unit === "fraction" || spec.unit === "deployment") return Math.round(v * 100) + "%";
  return `${fmtNum(v, 4)} ${spec.unit || ""}`.trim();
}

export class ParamPanel {
  constructor(root, schema, onChange) {
    this.root = root;
    this.schema = schema.params;
    this.baselineOverrides = schema.baseline_overrides || {};
    this.defaults = Object.fromEntries(this.schema.map((p) => [p.key, p.default]));
    this.values = { ...this.defaults };
    this.applied = { ...this.defaults };
    this.onChange = onChange;
    this.inputs = {};
    this.render();
  }

  render() {
    const groups = {};
    for (const p of this.schema) (groups[p.group] ||= []).push(p);
    this.root.innerHTML = "";
    for (const [name, items] of Object.entries(groups)) {
      const det = document.createElement("details");
      det.className = "pgroup" + (name.startsWith("Our solution") ? " solution" : "");
      det.open = name.startsWith("Our solution") || name.startsWith("Collision") || name.startsWith("Prediction");
      det.innerHTML = `<summary><span>${name}</span><span class="muted">${items.length}</span></summary><div class="body"></div>`;
      const body = det.querySelector(".body");
      for (const spec of items) body.appendChild(this.control(spec));
      this.root.appendChild(det);
    }
  }

  control(spec) {
    const wrap = document.createElement("div");
    wrap.className = "param";
    wrap.dataset.key = spec.key;
    const chips = (spec.affects || []).length ? `<b>Affects:</b> ${spec.affects.map((a) => AFFECTS_LABEL[a] || a).join(", ")}` : "";
    if (spec.kind === "bool") {
      wrap.innerHTML = `<div class="row"><label class="switch"><input type="checkbox"> ${spec.label}</label>
        <span class="val"></span></div><div class="help">${spec.help}</div><div class="affects">${chips}</div>`;
    } else {
      wrap.innerHTML = `<div class="row"><label>${spec.label}</label><span class="val"></span></div>
        <input type="range"><div class="help">${spec.help}</div><div class="affects">${chips}</div>`;
    }
    const inp = wrap.querySelector("input");
    if (spec.kind === "bool") {
      inp.checked = !!spec.default;
      inp.addEventListener("change", () => this.set(spec.key, inp.checked));
    } else if (spec.kind === "log") {
      inp.min = Math.log10(spec.min); inp.max = Math.log10(spec.max); inp.step = spec.step || 0.1;
      inp.value = Math.log10(spec.default);
      inp.addEventListener("input", () => this.set(spec.key, 10 ** +inp.value));
    } else {
      inp.min = spec.min; inp.max = spec.max; inp.step = spec.step;
      inp.value = spec.default;
      inp.addEventListener("input", () => this.set(spec.key, +inp.value));
    }
    this.inputs[spec.key] = { inp, wrap, spec };
    this.updateLabel(spec.key);
    return wrap;
  }

  updateLabel(key) {
    const { wrap, spec } = this.inputs[key];
    wrap.querySelector(".val").textContent = fmtParam(spec, this.values[key]);
    const changed = Math.abs(+this.values[key] - +this.applied[key]) > 1e-12 || this.values[key] !== this.applied[key];
    wrap.classList.toggle("changed", changed);
  }

  set(key, v, silent = false) {
    this.values[key] = v;
    const { inp, spec } = this.inputs[key];
    if (spec.kind === "bool") inp.checked = !!v;
    else if (spec.kind === "log") inp.value = Math.log10(v);
    else inp.value = v;
    this.updateLabel(key);
    if (!silent) this.onChange?.(key, this.staleKeys());
  }

  setAll(vals) {
    for (const [k, v] of Object.entries(vals)) if (k in this.inputs) this.set(k, v, true);
    this.onChange?.(null, this.staleKeys());
  }

  reset() { this.setAll(this.defaults); }

  baseline() {
    const o = { ...this.baselineOverrides, pmd_compliance: this.values.baseline_pmd, adr_optimised: false };
    this.setAll(o);
  }

  markApplied() {
    this.applied = { ...this.values };
    for (const k of Object.keys(this.inputs)) this.updateLabel(k);
  }

  /** Which result panels are out of date with respect to the applied parameters. */
  staleKeys() {
    const out = new Set();
    for (const spec of this.schema) {
      if (this.values[spec.key] !== this.applied[spec.key]) for (const a of spec.affects || []) out.add(STALE_KEY[a] || a);
    }
    return out;
  }

  disable(msg) {
    for (const { inp } of Object.values(this.inputs)) inp.disabled = true;
    const n = document.createElement("div");
    n.className = "finding";
    n.innerHTML = `<div class="ft">Offline mode</div><div class="fd">${msg}</div>`;
    this.root.prepend(n);
  }
}

export const ACTION_NAMES = { MONITOR: "Monitor", REFINE: "Refine orbit", MANEUVER: "Manoeuvre", SHIELD_ATTITUDE: "Protective attitude", BLIND: "Untracked", NUDGE: "Nudge" };

export function actionBadge(a, label) {
  const colors = { MONITOR: "#4ade80", REFINE: "#facc15", MANEUVER: "#fb923c", SHIELD_ATTITUDE: "#f87171", BLIND: "#c084fc", NUDGE: "#38bdf8" };
  const c = colors[a] || "#94a3b8";
  return `<span class="action" style="color:${c};background:${c}1a">${label || ACTION_NAMES[a] || a}</span>`;
}
