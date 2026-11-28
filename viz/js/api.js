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
  /** Load a finished beam run: meta.json plus the binary playback arrays from its folder. */
  async beamLoad(base) {
    const r = await fetch(base + "meta.json", { cache: "no-store" });
    if (!r.ok) throw new Error("No beam run in " + base + ". Run: python run_simulation.py");
    const meta = await r.json();
    const bin = async (f, T) => {
      const res = await fetch(base + meta.files[f].name, { cache: "no-store" });
      if (!res.ok) throw new Error("missing " + meta.files[f].name);
      return new T(await res.arrayBuffer());
    };
    const [objects, segments, shots, detections] = await Promise.all([
      bin("objects", Float32Array), bin("segments", Float32Array), bin("shots", Int32Array), bin("detections", Float32Array)]);
    return { meta, objects, segments, shots, detections, base };
  },
  /** Precomputed default run (instant), written by run_simulation.py. */
  async beamPrecomputed() { return this.beamLoad("data/beam_default/"); },
  /** Run (or fetch the cached result of) a beam simulation; onProgress(fractions per layer, status, seconds). */
  async beam(opts, onProgress) {
    if (!this.live) return this.beamPrecomputed();
    let st = await this._post("/api/beam", { beam: opts });
    while (st.status === "queued" || st.status === "running") {
      onProgress?.(st.progress || [], st.status, st.elapsed_s || 0);
      await new Promise((res) => setTimeout(res, 1500));
      st = await (await fetch("/api/beam-status?key=" + encodeURIComponent(st.key), { cache: "no-store" })).json();
    }
    if (st.status !== "done") throw new Error(st.error || "beam run failed");
    onProgress?.(st.progress || [], "loading", st.elapsed_s || 0);
    return this.beamLoad(st.base);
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
