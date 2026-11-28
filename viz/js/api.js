// Talks to the PyTorch server (server.py). Falls back to precomputed results when offline.
export const api = {
  live: false,
  offline: null,

  async init() {
    try {
      const r = await fetch("/api/health", { cache: "no-store" });
      this.live = r.ok;
    } catch { this.live = false; }
    try {
      const r = await fetch("data/precomputed.json", { cache: "no-store" });
      if (r.ok) this.offline = await r.json();
    } catch { this.offline = null; }
    return this.live;
  },

  async _post(path, body) {
    const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  },

  async schema() {
    if (this.live) return (await fetch("/api/schema")).json();
    return this.offline?.schema;
  },
  async summary() {
    if (this.live) return (await fetch("/api/summary")).json();
    return this.offline?.summary;
  },
  async environment(params) {
    if (this.live) return this._post("/api/environment", { params });
    return this.offline?.environment;
  },
  async projection(params) {
    if (this.live) return this._post("/api/projection", { params });
    const p = this.offline?.projection;
    return p ? { ...p, lever_sensitivity: p.lever_sensitivity || this.offline.lever_sensitivity } : null;
  },
  async object(id, params) {
    if (this.live) return this._post("/api/object", { id, params });
    const d = this.offline?.demo_object;
    if (d && (d.index === id || d.id === id)) return d;
    throw new Error("offline: start server.py to analyse other objects");
  },
  async encounter(id, size, params, opts = {}) {
    if (this.live) return this._post("/api/encounter", { id, size, params, ...opts });
    const e = this.offline?.encounters?.[size];
    if (e) return e;
    throw new Error("offline: start server.py to run the encounter lab");
  },
  async launchOptions() {
    if (this.live) return (await fetch("/api/launch-options")).json();
    return this.offline?.launch_options;
  },
  async launch(opts, params) {
    if (this.live) return this._post("/api/launch", { launch: opts, params });
    const l = this.offline?.launches?.[opts.target];
    if (l) return l;
    throw new Error("offline: start server.py to plan other launches");
  },
  async beamDefaults() {
    if (this.live) return (await fetch("/api/beam-defaults")).json();
    return null;
  },
  /** Precomputed default run (instant), written by run_simulation.py. */
  async beamPrecomputed() {
    const r = await fetch("data/beam_default.json", { cache: "no-store" });
    if (!r.ok) throw new Error("No precomputed beam run. Run: python run_simulation.py");
    return r.json();
  },
  async beam(opts) {
    if (this.live) return this._post("/api/beam", { beam: opts });
    return this.beamPrecomputed();
  },
  async objectsBin() {
    const [meta, buf] = await Promise.all([
      fetch("data/objects_meta.json").then((r) => r.json()),
      fetch("data/objects.bin").then((r) => r.arrayBuffer()),
    ]);
    return { meta, buf };
  },
};

export function b64ToBytes(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

export function b64ToInt32(b64) {
  const u8 = b64ToBytes(b64);
  return new Int32Array(u8.buffer, u8.byteOffset, u8.byteLength / 4);
}
