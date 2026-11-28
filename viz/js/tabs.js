// Renders the result tabs (right panel).
import { $, $$, fmtNum, fmtInt, pct, actionBadge, ACTION_NAMES } from "./ui.js";
import { lineChart, barChart, xyChart, COL } from "./charts.js";

const BANDS = ["LEO", "MEO", "GEO", "GRAVEYARD"];
const sum = (arr) => arr.reduce((a, b) => a + b, 0);
const totalSeries = (obj) => obj[BANDS[0]].map((_, i) => sum(BANDS.map((b) => obj[b]?.[i] || 0)));

export function renderOverview(app) {
  const el = $("#tab-overview");
  const { summary, env, proj } = app.state;
  if (!summary) { el.innerHTML = '<div class="empty">Loading</div>'; return; }
  const eb = env?.baseline?.totals, es = env?.solution?.totals;
  const pb = proj?.baseline, ps = proj?.solution;
  const saved = pb && ps ? pb.cumulative_lost - ps.cumulative_lost : null;
  const act = BANDS.reduce((a, b) => a + summary.by_band_status[b].active, 0);
  el.innerHTML = `
    <div class="kpis">
      <div class="kpi wide"><div class="k">Active satellites destroyed per year (today)</div>
        <div class="vs">
          <div><span class="v b">${eb ? fmtInt(eb.expected_losses_per_year) : "-"}</span><span class="cap">Business as usual</span></div>
          <div><span class="v s">${es ? fmtInt(es.expected_losses_per_year) : "-"}</span><span class="cap">With our solution</span></div>
        </div>
        <div class="d good">${eb && es ? pct(1 - es.expected_losses_per_year / eb.expected_losses_per_year) + " fewer losses immediately" : ""}</div></div>
      <div class="kpi"><div class="k">Vulnerable satellites</div><div class="v">${es ? fmtInt(es.vulnerable) : "-"}</div>
        <div class="d muted">Was ${eb ? fmtInt(eb.vulnerable) : "-"}. Vulnerable means P(loss) over ${fmtNum(app.panel.applied.vuln_threshold)} per year.</div></div>
      <div class="kpi"><div class="k">Saved over ${pb ? pb.years.length : "-"} years</div><div class="v good">${saved !== null ? fmtInt(saved) : "-"}</div>
        <div class="d muted">${pb ? fmtInt(pb.cumulative_lost) + " destroyed without, " + fmtInt(ps.cumulative_lost) + " with the solution" : "Computing the cascade model"}</div></div>
      <div class="kpi"><div class="k">Catalogue</div><div class="v">${fmtInt(summary.total)}</div><div class="d muted">${fmtInt(act)} active, ${summary.operators} operators</div></div>
      <div class="kpi"><div class="k">Shield kits fitted</div><div class="v">${es ? fmtInt(es.shielded) : "-"}</div><div class="d muted">Most-exposed satellites first</div></div>
    </div>
    <h3>Objects per orbital band</h3>
    <div class="chart-box" id="ov-bands"></div>
    <h3>Findings in satellites.csv</h3>
    ${summary.findings.map((f) => `<div class="finding ${f.severity}"><div class="ft"><span>${f.title}</span><span class="fv">${typeof f.value === "number" ? fmtInt(f.value) : f.value}</span></div><div class="fd">${f.detail}</div></div>`).join("")}
    <h3>Inspect a satellite</h3>
    <div class="search"><input id="ov-search" placeholder="Satellite ID, e.g. SAT-074034" /><button id="ov-go">Go</button></div>
    <div id="ov-suggest"></div>`;
  barChart($("#ov-bands"), BANDS, [
    { label: "active", data: BANDS.map((b) => summary.by_band_status[b].active), color: "#38bdf8" },
    { label: "dead", data: BANDS.map((b) => summary.by_band_status[b].dead), color: "#f59e0b" },
    { label: "debris", data: BANDS.map((b) => summary.by_band_status[b].debris), color: "#94a3b8" },
  ], { stacked: true });
  const go = () => app.select($("#ov-search").value.trim());
  $("#ov-go").onclick = go;
  $("#ov-search").onkeydown = (e) => { if (e.key === "Enter") go(); };
  const sug = [];
  for (const d of app.state.demos || []) sug.push({ id: d.id, idx: d.index, why: `${d.n_conj} close approaches, max Pc ${fmtNum(d.max_pc, 2)}`, band: d.band });
  for (const r of (env?.solution?.top_at_risk || []).slice(0, 4)) sug.push({ id: r.id, idx: r.index, why: `P(loss) ${pct(r.p_loss, 2)} per year, ${r.alt_km} km`, band: r.band });
  const seen = new Set();
  $("#ov-suggest").innerHTML = `<table class="t"><tbody>${sug.filter((s) => !seen.has(s.idx) && seen.add(s.idx)).slice(0, 8).map((s) =>
    `<tr class="click" data-idx="${s.idx}"><td class="mono">${s.id}</td><td>${s.band}</td><td class="muted">${s.why}</td></tr>`).join("")}</tbody></table>`;
  $$("#ov-suggest tr").forEach((tr) => (tr.onclick = () => app.select(+tr.dataset.idx)));
}

export function renderObject(app) {
  const el = $("#tab-object");
  const info = app.state.object;
  if (app.state.objectLoading) {
    el.innerHTML = `<div class="empty"><div class="spinner" style="margin:0 auto 10px"></div>PyTorch engine: propagating the Monte-Carlo cloud and screening ${app.state.objectLoading} against the catalogue</div>`;
    return;
  }
  if (!info) { el.innerHTML = `<div class="empty">Click any object on the globe, or pick one in Overview / Risk / Removal.<br>${app.state.objectError || ""}</div>`; return; }
  const e = info.elements;
  const sc = info.screening;
  const conj = sc?.conjunctions || [];
  const pYear = app.riskOf ? app.riskOf(info.index) : null;
  const top = conj[0];
  const snaps = info.uncertainty.snapshots;
  const snapSel = app.uncSnap < 0 || app.uncSnap >= snaps.length ? snaps.length - 1 : app.uncSnap;
  el.innerHTML = `
    <div class="card hero">
      <div id="ob-closeup-slot"></div>
      <p class="hero-text"><b class="mono">${info.id}</b> is ${info.status === "active" ? "an active" : info.status === "dead" ? "a dead" : "a piece of"}
        ${info.status === "debris" ? "debris" : `${info.size} ${info.purpose} satellite`} owned by ${info.operator}, at
        <b>${Math.round(e.alt_km).toLocaleString()} km</b> (${info.band}), going round the Earth every <b>${e.period_min.toFixed(0)} min</b>
        on an orbit tilted <b>${e.i_deg.toFixed(1)}°</b> to the equator.</p>
      <div class="hero-stats">
        ${pYear !== null ? `<div><span class="k">Chance destroyed this year</span><span class="v ${pYear > 0.005 ? "bad" : "good"}">${pct(pYear, 2)}</span></div>` : ""}
        <div><span class="k">Position uncertainty in ${snaps[snaps.length - 1].t_h.toFixed(0)} h</span><span class="v">±${Math.round(snaps[snaps.length - 1].sigma_rtn_km[1] * 3000).toLocaleString()} m</span></div>
        <div><span class="k">Closest call (${app.panel.applied.horizon_hours} h)</span><span class="v">${top ? (top.miss_km < 1 ? (top.miss_km * 1000).toFixed(0) + " m" : top.miss_km.toFixed(1) + " km") + " " + actionBadge(top.action) : "None"}</span></div>
      </div>
    </div>
    <div class="card"><h4>Details</h4>
      <div class="grid2">
        <span class="k">Operator</span><span class="v">${info.operator}</span>
        <span class="k">Purpose</span><span class="v">${info.purpose}</span>
        <span class="k">Launched / design life</span><span class="v">${info.launch_year} / ${info.lifespan_years} y</span>
        <span class="k">Type</span><span class="v">${info.status}, ${info.size}, ${info.band}</span>
        <span class="k">Mass</span><span class="v">${fmtNum(info.mass_kg)} kg</span>
        <span class="k">Collision radius</span><span class="v">${fmtNum(e.radius_m)} m</span>
        <span class="k">Tracked</span><span class="v">${info.tracked ? "yes" : "NO (lost)"}</span>
      </div></div>
    <div class="card"><h4>Orbit & angles</h4>
      <div class="grid2">
        <span class="k">Altitude (mean)</span><span class="v">${fmtNum(e.alt_km, 5)} km</span>
        <span class="k">Perigee / apogee</span><span class="v">${fmtNum(e.perigee_km, 5)} / ${fmtNum(e.apogee_km, 5)} km</span>
        <span class="k">Inclination (tilt vs equator)</span><span class="v">${e.i_deg.toFixed(2)}°</span>
        <span class="k">RAAN (where it crosses northward)</span><span class="v">${e.raan_deg.toFixed(2)}°</span>
        <span class="k">True anomaly (position on orbit)</span><span class="v">${e.true_anomaly_deg.toFixed(2)}°</span>
        <span class="k">Eccentricity</span><span class="v">${e.e.toFixed(4)}</span>
        <span class="k">Period</span><span class="v">${e.period_min.toFixed(1)} min</span>
        <span class="k">Ballistic coeff. Cd·A/m</span><span class="v">${fmtNum(e.ballistic_coeff)} m²/kg</span>
      </div></div>
    <h3>Prediction uncertainty (1σ)</h3>
    <div class="chart-box" id="ob-sigma"></div>
    <p class="hint">Lines: analytic covariance growth. Dots: ${info.uncertainty.samples} Monte-Carlo particles (${info.uncertainty.integrator.method}).
      Along-track error grows fastest, which is why predictions days ahead are uncertain.</p>
    <div class="hint">Show the uncertainty cloud on the globe at:</div>
    <div class="segrow" id="ob-snaps">${snaps.map((s, k) => `<button class="seg ${k === snapSel ? "on" : ""}" data-k="${k}">+${s.t_h.toFixed(0)} h</button>`).join("")}</div>
    <h3>Close approaches in the next ${app.panel.applied.horizon_hours} h</h3>
    ${sc ? `<p class="hint">Screened ${fmtInt(sc.catalogue)} objects: ${fmtInt(sc.after_apogee_filter)} remain after the altitude filter and ${fmtInt(sc.candidates_screened)} after the orbit-geometry filter, checked over ${sc.steps} time steps of ${sc.step_s} s. Found ${fmtInt(sc.total_found || 0)} approaches closer than ${app.panel.applied.screen_km} km.</p>
      <div class="badges">${Object.entries(sc.counts || {}).filter(([, v]) => v).map(([k, v]) => actionBadge(k, `${ACTION_NAMES[k] || k}: ${v}`)).join(" ")}</div>` : ""}
    ${conj.length ? `<div class="tablewrap" style="margin-top:8px"><table class="t" id="ob-conj"><thead><tr><th>TCA</th><th>Object</th><th class="r">Miss</th><th class="r">v rel</th><th class="r">Angle</th><th class="r">Pc</th><th>Action</th></tr></thead><tbody>
      ${conj.slice(0, 60).map((c, k) => `<tr class="click" data-k="${k}"><td class="mono">+${c.tca_h.toFixed(2)}h</td>
        <td><span class="mono">${c.id}</span><br><span class="muted">${c.status} ${c.size}${c.known ? "" : ", untracked"}</span></td>
        <td class="r">${c.miss_km < 1 ? (c.miss_km * 1000).toFixed(0) + " m" : c.miss_km.toFixed(2) + " km"}</td>
        <td class="r">${c.vrel_kms.toFixed(1)}</td><td class="r">${c.angle_deg.toFixed(0)}°</td>
        <td class="r mono">${c.pc < 1e-12 ? "<1e-12" : c.pc.toExponential(1)}</td><td>${actionBadge(c.action)}</td></tr>`).join("")}
      </tbody></table></div>
      <p class="hint">Click a row: the clock jumps to the time of closest approach and the camera flies there. Angle = between the two velocity vectors (90° = crossing, 180° = head-on).</p>`
      : `<div class="empty">${sc ? "No close approaches within the screening distance." : "Screening not available offline."}</div>`}
    <div class="run-row"><button class="primary" id="ob-lab">Open encounter lab for this satellite</button></div>`;
  const slot = $("#ob-closeup-slot");
  if (slot && app.closeUp) slot.appendChild(app.closeUp.el);
  $$("#ob-snaps button").forEach((b) => (b.onclick = () => {
    $$("#ob-snaps button").forEach((x) => x.classList.toggle("on", x === b));
    app.setUncSnap(+b.dataset.k);
  }));
  const an = info.uncertainty.analytic;
  xyChart($("#ob-sigma"), [
    { label: "along-track", data: an.t_h.map((t, i) => ({ x: t, y: an.sT[i] * 1000 })), color: "#e76f51" },
    { label: "radial", data: an.t_h.map((t, i) => ({ x: t, y: an.sR[i] * 1000 })), color: "#60a5fa" },
    { label: "cross-track", data: an.t_h.map((t, i) => ({ x: t, y: an.sN[i] * 1000 })), color: "#8ab17d" },
    { label: "MC along-track", data: snaps.map((s) => ({ x: s.t_h, y: s.sigma_rtn_km[1] * 1000 })), color: "#fbbf24", points: 4, width: 0 },
  ], { xtitle: "hours ahead", ytitle: "metres" });
  $$("#ob-conj tbody tr").forEach((tr) => (tr.onclick = () => {
    $$("#ob-conj tr.sel").forEach((x) => x.classList.remove("sel"));
    tr.classList.add("sel");
    app.focusConjunction(conj[+tr.dataset.k]);
  }));
  $("#ob-lab").onclick = () => { app.showTab("encounter"); };
}

export function renderRisk(app) {
  const el = $("#tab-risk");
  const env = app.state.env;
  if (!env) { el.innerHTML = '<div class="empty">Computing fleet risk</div>'; return; }
  const sb = env.solution.per_band, bb = env.baseline.per_band;
  const keys = Object.keys(env.baseline.totals.breakdown);
  el.innerHTML = `
    <p class="hint">Flux model ("particle in a box"): each active satellite's orbit is sampled 16 times through an altitude-by-latitude
      density grid of all 500k objects; relative speed comes from the angle between orbital planes. Losses = 1 - exp(-Σ rate).</p>
    <table class="t"><thead><tr><th>Band</th><th class="r">Active</th><th class="r">Lost/yr BAU</th><th class="r">Lost/yr sol.</th><th class="r">Vulnerable</th><th class="r">v rel</th></tr></thead><tbody>
    ${Object.keys(sb).map((b) => `<tr><td>${b}</td><td class="r">${fmtInt(sb[b].n_active)}</td><td class="r bad">${fmtNum(bb[b].expected_losses_per_year)}</td>
      <td class="r good">${fmtNum(sb[b].expected_losses_per_year)}</td><td class="r">${fmtInt(bb[b].vulnerable)} / ${fmtInt(sb[b].vulnerable)}</td><td class="r">${sb[b].mean_vrel_kms.toFixed(2)} km/s</td></tr>`).join("")}
    </tbody></table>
    <h3>What destroys satellites (per year, whole fleet)</h3>
    <div class="chart-box tall" id="rk-break"></div>
    <h3>Collision avoidance under uncertainty</h3>
    <div class="chart-box" id="rk-cam"></div>
    <p class="hint">Share of real collisions avoided vs the manoeuvre threshold, from a Monte-Carlo of noisy Pc decisions (10 cm fragment vs a LEO satellite).
      With today's tracking the combined error σ<sub>B</sub> is so large that Pc stays tiny even for true hits. This is <b>probability dilution</b>:
      "collision avoidance alone fails". The sensor network shrinks σ<sub>B</sub> and makes avoidance work again. Dotted line = your threshold.</p>
    <div class="grid2" style="margin-bottom:8px">${Object.keys(sb).filter((b) => b !== "GRAVEYARD").map((b) => `<span class="k">${b} CAM effectiveness (intact / debris / 1-4 cm)</span>
      <span class="v">${pct(sb[b].cam_effectiveness.intact)} / ${pct(sb[b].cam_effectiveness.debris)} / ${pct(sb[b].cam_effectiveness.small_fragments)}</span>`).join("")}</div>
    <h3>Encounter angles (how debris comes across)</h3>
    <div class="chart-box" id="rk-ang"></div>
    <p class="hint">LEO: most hits arrive at 60-160° (crossing to near head-on) at ~9 km/s. GEO/graveyard: shallow angles at ~0.1-0.5 km/s from drifting inclined objects.</p>
    <h3>Object density by altitude (LEO)</h3>
    <div class="chart-box" id="rk-dens"></div>
    <h3>Most exposed active satellites</h3>
    <div class="tablewrap"><table class="t" id="rk-top"><thead><tr><th>ID</th><th>Band</th><th class="r">Alt</th><th class="r">Inc</th><th class="r">P(loss)/yr</th><th>Shield</th></tr></thead><tbody>
    ${env.solution.top_at_risk.map((r) => `<tr class="click" data-idx="${r.index}"><td class="mono">${r.id}</td><td>${r.band}</td><td class="r">${r.alt_km}</td><td class="r">${r.inc_deg}°</td><td class="r">${pct(r.p_loss, 2)}</td><td>${r.shielded ? "Yes" : "No"}</td></tr>`).join("")}
    </tbody></table></div>`;
  barChart($("#rk-break"), keys, [
    { label: "business as usual", data: keys.map((k) => env.baseline.totals.breakdown[k]), color: COL.base },
    { label: "with solution", data: keys.map((k) => env.solution.totals.breakdown[k]), color: COL.sol },
  ], { horizontal: true });
  const ct = env.cam_tradeoff;
  const curves = Object.entries(ct.curves);
  xyChart($("#rk-cam"), [
    ...curves.map(([label, c], i) => ({ label: `${label} (σB ${c.sigma_b_m.toFixed(0)} m)`, data: ct.thresholds.map((t, k) => ({ x: t, y: c.risk_reduction[k] })), color: i ? COL.sol : COL.base })),
    { label: "threshold", data: [{ x: ct.chosen, y: 0 }, { x: ct.chosen, y: 1 }], color: "#94a3b8", dash: [3, 3], width: 1 },
  ], { xlog: true, xtitle: "manoeuvre threshold Pc", ytitle: "collisions avoided", ymax: 1 });
  const hist = env.solution.encounter_angle_hist?.hist || {};
  const centers = Array.from({ length: 36 }, (_, i) => 2.5 + 5 * i);
  lineChart($("#rk-ang"), centers.map((c) => c.toFixed(0) + "°"), Object.entries(hist).filter(([b]) => b !== "GRAVEYARD").map(([b, h]) => ({ label: b, data: h, color: COL.bands[b] })), { ytitle: "share" });
  const d = env.density;
  const leo = d.alt_lo.map((a, i) => [a, i]).filter(([a]) => a < 2000);
  lineChart($("#rk-dens"), leo.map(([a]) => a), d.groups.map((g, gi) => ({ label: g, data: leo.map(([, i]) => d.density[gi][i] * 1e9), color: ["#38bdf8", "#f59e0b", "#fb923c", "#94a3b8", "#e879f9"][gi], width: 1.5 })),
    { ylog: true, ytitle: "objects per 10⁹ km³", xtitle: "altitude km" });
  $$("#rk-top tbody tr").forEach((tr) => (tr.onclick = () => app.select(+tr.dataset.idx)));
}

export function renderFuture(app) {
  const el = $("#tab-future");
  const pr = app.state.proj;
  if (!pr) { el.innerHTML = `<div class="empty"><div class="spinner" style="margin:0 auto 10px"></div>Running the ${app.panel.applied.years}-year debris cascade model and optimising removal targeting with autograd</div>`; return; }
  const b = pr.baseline, s = pr.solution;
  const years = b.years;
  const fragB = totalSeries(b.fragments), fragS = totalSeries(s.fragments);
  const sens = pr.lever_sensitivity;
  const al = pr.adr_allocation;
  el.innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="k">Destroyed in ${years.length} years, business as usual</div><div class="v bad">${fmtInt(b.cumulative_lost)}</div></div>
      <div class="kpi"><div class="k">Destroyed in ${years.length} years, with solution</div><div class="v good">${fmtInt(s.cumulative_lost)}</div></div>
      <div class="kpi"><div class="k">Fragments in year ${years.length}</div><div class="vs"><span class="b">${fmtInt(fragB.at(-1))}</span><span class="s">${fmtInt(fragS.at(-1))}</span></div></div>
      <div class="kpi"><div class="k">Collisions / yr in year ${years.length}</div><div class="vs"><span class="b">${fmtInt(b.catastrophic_per_year.at(-1))}</span><span class="s">${fmtInt(s.catastrophic_per_year.at(-1))}</span></div></div>
    </div>
    <h3>Active satellites destroyed per year</h3><div class="chart-box" id="fu-lost"></div>
    <h3>Debris population (catalogue-size fragments)</h3><div class="chart-box" id="fu-frag"></div>
    <h3>Dead satellites in orbit</h3><div class="chart-box" id="fu-dead"></div>
    ${sens ? `<h3>Which lever saves the most satellites?</h3><div class="chart-box" id="fu-sens"></div>
      <p class="hint">Each lever switched on alone on top of business as usual. Together: ${fmtInt(sens.baseline_lost - sens.all_levers_lost)} saved.
      Prevention (disposal law) and protection (shields) dominate; removal is a slow but compounding brake on the cascade.</p>` : ""}
    ${al ? `<h3>Where should the removal tugs work? (autograd)</h3><div class="chart-box" id="fu-adr"></div>
      <p class="hint">The ${years.length}-year model is differentiable: PyTorch back-propagates "satellites destroyed" through every collision,
      fragmentation and decay step to the share of removals per altitude shell. Optimised: ${fmtInt(s.cumulative_lost)} losses vs ${fmtInt(al.cumulative_lost_uniform)} with untargeted removal.</p>` : ""}
    <p class="hint">Shell model: 27 altitude shells, species active / dead / fragments / lethal small fragments; launches, retirement & disposal,
      drag decay, collisions with the NASA breakup model and the 40 J/g catastrophic threshold. See docs/ASSUMPTIONS.md.</p>`;
  lineChart($("#fu-lost"), years, [
    { label: "business as usual", data: b.lost_per_year, color: COL.base },
    { label: "with solution", data: s.lost_per_year, color: COL.sol },
  ], { xtitle: "years from 2199" });
  lineChart($("#fu-frag"), years, [
    { label: "BAU", data: fragB, color: COL.base }, { label: "solution", data: fragS, color: COL.sol },
    { label: "BAU, LEO only", data: b.fragments.LEO, color: COL.base, dash: [4, 4], width: 1 },
    { label: "solution, LEO only", data: s.fragments.LEO, color: COL.sol, dash: [4, 4], width: 1 },
  ], { ylog: true });
  lineChart($("#fu-dead"), years, [
    { label: "BAU", data: totalSeries(b.dead), color: COL.base }, { label: "solution", data: totalSeries(s.dead), color: COL.sol },
  ]);
  if (sens) {
    const rows = [...sens.levers].sort((a, c) => c.saved - a.saved);
    barChart($("#fu-sens"), rows.map((r) => r.lever), [{ label: "satellites saved", data: rows.map((r) => r.saved), color: COL.sol }], { horizontal: true });
  }
  if (al) {
    const lbl = al.shell_lo.map((lo, i) => `${lo}-${al.shell_hi[i]}`);
    const keep = al.share.map((w, i) => [w, i]).filter(([w]) => w > 0.002);
    barChart($("#fu-adr"), keep.map(([, i]) => lbl[i] + " km"), [{ label: "share of removals", data: keep.map(([w]) => w * 100), color: "#38bdf8" }], { ytitle: "%" });
  }
}

export function renderADR(app) {
  const el = $("#tab-adr");
  const adr = app.state.env?.adr;
  if (!adr) { el.innerHTML = '<div class="empty">Computing</div>'; return; }
  el.innerHTML = `
    <p class="hint"><b>Criticality</b> combines how often an object is hit per year, how many fragments it would release,
      how long those fragments would stay in orbit, and how many active satellites share its orbit. Large dead objects are
      captured whole and never fragmented.
      The top ${adr.targets.length} of ${fmtInt(adr.candidates)} dead satellites hold ${pct(adr.top_share_of_criticality, 1)} of the total criticality.</p>
    <div class="tablewrap" style="max-height:520px"><table class="t" id="adr-t"><thead><tr><th>#</th><th>ID</th><th class="r">Alt</th><th class="r">Mass</th><th class="r">Hits/yr</th><th class="r">Fragments</th><th class="r">Δv</th></tr></thead><tbody>
    ${adr.targets.map((r) => `<tr class="click" data-idx="${r.index}" title="${r.method}"><td>${r.rank}</td><td><span class="mono">${r.id}</span><br><span class="muted">${r.band}, ${r.operator}</span></td>
      <td class="r">${fmtInt(r.alt_km)} km</td><td class="r">${r.mass_kg >= 10000 ? (r.mass_kg / 1000).toFixed(0) + " t" : fmtInt(r.mass_kg) + " kg"}</td>
      <td class="r">${r.collisions_per_year.toExponential(1)}</td><td class="r">${fmtInt(r.fragments_if_hit)}</td><td class="r">${fmtInt(r.delta_v_ms)} m/s</td></tr>`).join("")}
    </tbody></table></div>
    <div class="card" id="adr-detail"><span class="muted">Click a target to fly to it and watch the servicer tug capture it.</span></div>`;
  $$("#adr-t tbody tr").forEach((tr) => (tr.onclick = () => {
    $$("#adr-t tr.sel").forEach((x) => x.classList.remove("sel"));
    tr.classList.add("sel");
    const r = adr.targets.find((t) => t.index === +tr.dataset.idx);
    $("#adr-detail").innerHTML = `<h4><span class="mono">${r.id}</span>, rank ${r.rank}</h4><div class="grid2">
      <span class="k">Method</span><span class="v" style="text-align:left">${r.method}</span>
      <span class="k">Δv for disposal</span><span class="v">${r.delta_v_ms} m/s</span>
      <span class="k">Natural decay</span><span class="v">${fmtNum(r.decay_years_per_100km)} y per 100 km</span>
      <span class="k">If hit (≥10 cm fragments)</span><span class="v">${fmtInt(r.fragments_if_hit)}</span></div>`;
    app.select(r.index, { tug: true });
  }));
}

export function renderEncounter(app) {
  const el = $("#tab-encounter");
  const st = app.state.enc;
  const info = app.state.object;
  const target = info ? `${info.id} (${info.band}, ${info.status})` : "the selected satellite";
  el.innerHTML = `
    <p class="hint">What should we do if a <b>small</b>, <b>medium</b> or <b>large</b> piece of debris comes across? Set up an encounter against
      <b>${target}</b>; the PyTorch engine computes Pc from the covariance model, applies the playbook, plans the response and shows it in 3-D.</p>
    <div class="segrow" id="en-size">
      <button data-s="small" class="seg">Small<br><span class="muted">2 cm fragment</span></button><button data-s="medium" class="seg">Medium<br><span class="muted">30 cm fragment</span></button><button data-s="large" class="seg">Large<br><span class="muted">dead 2.5 t satellite</span></button>
    </div>
    <div class="formgrid">
      <span>Warning time</span><input type="range" id="en-lead" min="1" max="72" step="1" value="${st.lead_h}"><span class="mono" id="en-lead-v">${st.lead_h} h</span>
      <span>Predicted miss</span><input type="range" id="en-miss" min="5" max="2000" step="5" value="${st.miss_m}"><span class="mono" id="en-miss-v">${st.miss_m} m</span>
      <span>Encounter angle</span><input type="range" id="en-ang" min="5" max="175" step="5" value="${st.angle_deg}"><span class="mono" id="en-ang-v">${st.angle_deg}°</span>
    </div>
    <div class="run-row"><button class="primary" id="en-run">Simulate encounter</button><button id="en-3d">View in 3D</button></div>
    <div id="en-out">${st.result ? "" : '<div class="empty">Choose a size and press Simulate.</div>'}</div>`;
  $$("#en-size button").forEach((b) => {
    b.classList.toggle("on", b.dataset.s === st.size);
    b.onclick = () => { st.size = b.dataset.s; renderEncounter(app); app.runEncounter(); };
  });
  const bind = (id, key, unit) => {
    const inp = $("#" + id);
    inp.oninput = () => { st[key] = +inp.value; $("#" + id + "-v").textContent = inp.value + unit; };
  };
  bind("en-lead", "lead_h", " h"); bind("en-miss", "miss_m", " m"); bind("en-ang", "angle_deg", "°");
  $("#en-run").onclick = () => app.runEncounter();
  $("#en-3d").onclick = () => st.result && app.enterLab(st.result);
  if (st.result) renderEncounterResult(app, st.result);
}

function col(r, title, cls) {
  const d = r.decision, k = r.risk, c = r.consequence;
  return `<div class="col ${cls}"><h4>${title}</h4>
    ${actionBadge(d.action, d.label)}
    <p class="hint">${d.text}</p>
    <div class="grid2">
      <span class="k">Debris visible to operator</span><span class="v">${r.debris.tracked ? "yes" : "no"} (limit ${r.debris.detection_threshold_cm.toFixed(1)} cm)</span>
      <span class="k">Combined σ (B-plane)</span><span class="v">${fmtInt(k.sigma_b_m)} m</span>
      <span class="k">Pc at warning</span><span class="v">${k.pc.toExponential(1)}</span>
      <span class="k">Decision threshold</span><span class="v">${d.threshold.toExponential(0)}</span>
      ${r.burn ? `<span class="k">Burn</span><span class="v">${r.burn.dv_ms < 1 ? (r.burn.dv_ms * 1000).toFixed(1) + " mm/s" : r.burn.dv_ms.toFixed(2) + " m/s"} ${r.burn.direction}</span>
        <span class="k">Miss after burn</span><span class="v">${fmtInt(k.miss_after_m)} m</span><span class="k">Pc after</span><span class="v">${k.pc_after.toExponential(1)}</span>` : ""}
      <span class="k">Shield kit fitted</span><span class="v">${c.shielded ? (c.shield_stops ? "Yes, stops it" : "Yes") : "No"}</span>
      <span class="k">P(satellite lost) before</span><span class="v">${k.p_loss_before.toExponential(1)}</span>
      <span class="k">P(satellite lost) after</span><span class="v ${k.p_loss_after < k.p_loss_before ? "good" : ""}">${k.p_loss_after.toExponential(1)}</span>
    </div></div>`;
}

export function renderEncounterResult(app, res) {
  const s = res.solution, b = res.baseline;
  const c = s.consequence, pb = s.playbook;
  $("#en-out").innerHTML = `
    <div class="compare">${col(b, "Business as usual", "base")}${col(s, "With our solution", "sol")}</div>
    <div class="card"><h4>If it hits: consequence</h4><div class="grid2">
      <span class="k">Impact energy</span><span class="v">${fmtNum(c.energy_mj)} MJ (${fmtNum(c.emr_j_g)} J/g)</span>
      <span class="k">Catastrophic break-up (&gt;40 J/g)</span><span class="v ${c.catastrophic ? "bad" : "good"}">${c.catastrophic ? "YES" : "no"}</span>
      <span class="k">New fragments ≥10 cm / ≥1 cm</span><span class="v">${fmtInt(c.fragments_10cm)} / ${fmtInt(c.fragments_1cm)}</span>
      <span class="k">Relative speed</span><span class="v">${s.geometry.vrel_kms.toFixed(2)} km/s</span>
      <span class="k">Encounter angle</span><span class="v">${s.geometry.angle_deg}°</span></div></div>
    <div class="card"><h4>Playbook for ${s.debris.size_class} debris (${pb.range})</h4>
      <p class="hint">${pb.threat}</p>
      <b>Do first</b><ul class="tight">${pb.primary.map((x) => `<li>${x}</li>`).join("")}</ul>
      <b>Then</b><ul class="tight">${pb.secondary.map((x) => `<li>${x}</li>`).join("")}</ul>
      <b>Never</b><ul class="tight never">${pb.never.map((x) => `<li>${x}</li>`).join("")}</ul></div>`;
}

// ------------------------------------------------------------------ launch planner tab
const PHASE_CSS = ["#fbbf24", "#38bdf8", "#c084fc", "#2dd4bf"];
// odds as "1 in N"; very large N in words ("1 in 32 billion") so the value stays short and readable
const bigNum = (n) => {
  for (const [v, w] of [[1e12, "trillion"], [1e9, "billion"], [1e6, "million"]]) {
    if (n >= v) return `${(n / v).toPrecision(2).replace(/\.0$/, "")} ${w}`;
  }
  return Math.round(n).toLocaleString();
};
export const fmtOdds = (p) => (p === null || p === undefined ? "n/a" : p <= 0 ? "0" : p >= 0.01 ? (p * 100).toFixed(2) + "%" : "1 in " + bigNum(1 / p));
const fmtDur = (s) => (s >= 3600 ? (s / 3600).toFixed(1) + " h" : s >= 60 ? (s / 60).toFixed(1) + " min" : s.toFixed(0) + " s");

export function renderLaunch(app) {
  const el = $("#tab-launch");
  const L = app.launchState;
  const opts = app.launchOptions || { sites: {}, targets: {} };
  const o = L.opts;
  const targets = Object.entries(opts.targets);
  el.innerHTML = `
    <p class="hint">Plan how a new spacecraft (a HALO servicer, sensor picket or replacement satellite) gets <b>through</b> the debris.
      PyTorch scans every launch slot in the window against the tracked catalogue (launch collision avoidance), flies
      the ascent, parking orbit, transfer and final orbit, and integrates the debris flux of every band it crosses.</p>
    <h3>Destination</h3>
    <div class="segrow" id="la-target">${targets.map(([k, t]) => `<button class="seg" data-t="${k}" title="${t.name}">${k}<br><span class="muted">${Math.round(t.alt).toLocaleString()} km, ${t.inc}°</span></button>`).join("")}</div>
    <div class="formgrid">
      <span>Launch site</span><select id="la-site">${Object.entries(opts.sites).map(([k, s]) => `<option value="${k}" ${k === o.site ? "selected" : ""}>${s.name} (${s.lat.toFixed(1)}°)</option>`).join("")}</select>
      <span>Window length</span><input type="range" id="la-win" min="15" max="180" step="15" value="${o.window_min}"><span class="mono" id="la-win-v">${o.window_min} min</span>
      <span>Slot spacing</span><input type="range" id="la-step" min="1" max="10" step="1" value="${o.window_step_min}"><span class="mono" id="la-step-v">${o.window_step_min} min</span>
      <span>Parking orbit</span><input type="range" id="la-park" min="180" max="400" step="10" value="${o.parking_alt}"><span class="mono" id="la-park-v">${o.parking_alt} km</span>
      <span>Spacecraft radius</span><input type="range" id="la-rad" min="0.5" max="8" step="0.5" value="${o.sc_radius_m}"><span class="mono" id="la-rad-v">${o.sc_radius_m} m</span>
      <span>Rocket reliability</span><input type="range" id="la-rel" min="0.9" max="0.999" step="0.001" value="${o.vehicle_reliability}"><span class="mono" id="la-rel-v">${(o.vehicle_reliability * 100).toFixed(1)}%</span>
      <span>Shield kit fitted</span><label class="switch" style="grid-column: span 2"><input type="checkbox" id="la-shield" ${o.shielded ? "checked" : ""}> stuffed-Whipple panels</label>
    </div>
    <div class="run-row"><button class="primary" id="la-run">Plan launch</button><button id="la-watch" ${L.result ? "" : "disabled"}>Watch launch</button></div>
    <div id="la-out">${L.loading ? '<div class="empty"><div class="spinner" style="margin:0 auto 10px"></div>Scanning launch slots against 500,000 objects and integrating the debris flux</div>' : L.error ? `<div class="empty">${L.error}</div>` : ""}</div>`;
  $$("#la-target button").forEach((b) => {
    b.classList.toggle("on", b.dataset.t === o.target);
    b.onclick = () => { o.target = b.dataset.t; app.planLaunch(); };
  });
  $("#la-site").onchange = (e) => { o.site = e.target.value; };
  const bind = (id, key, fmt) => {
    const inp = $("#" + id);
    inp.oninput = () => { o[key] = +inp.value; $("#" + id + "-v").textContent = fmt(+inp.value); };
  };
  bind("la-win", "window_min", (v) => v + " min");
  bind("la-step", "window_step_min", (v) => v + " min");
  bind("la-park", "parking_alt", (v) => v + " km");
  bind("la-rad", "sc_radius_m", (v) => v + " m");
  bind("la-rel", "vehicle_reliability", (v) => (v * 100).toFixed(1) + "%");
  $("#la-shield").onchange = (e) => { o.shielded = e.target.checked; };
  $("#la-run").onclick = () => app.planLaunch();
  $("#la-watch").onclick = () => L.result && app.enterLaunch(L.result);
  if (L.result && !L.loading) renderLaunchResult(app, L.result);
}

function renderLaunchResult(app, r) {
  const sv = r.survival, dv = r.dv;
  const tripHit = 1 - sv.debris_trip;
  const win = r.window;
  const best = r.best_offset_min;
  const slotRows = (lbl, rows) => (rows.length ? rows.slice(0, 5) : [null]).map((a) => (a
    ? `<tr><td>${lbl}</td><td class="mono">${a.id}<br><span class="muted">${a.status} ${a.size}</span></td><td class="r">${fmtInt(a.alt_km)} km</td><td class="r">${(a.miss_km * 1000).toFixed(0)} m</td><td class="r">${a.pc.toExponential(1)}</td></tr>`
    : `<tr><td>${lbl}</td><td colspan="4" class="muted">no tracked object within ${r.settings.close_km} km</td></tr>`)).join("");
  $("#la-out").innerHTML = `
    <div class="kpis" style="margin-top:6px">
      <div class="kpi wide"><div class="k">Chance the spacecraft reaches ${r.target.name} intact</div>
        <div class="surv good">${(sv.to_final_orbit * 100).toFixed(2)}%</div>
        <div class="bar-surv"><div style="width:${(sv.to_final_orbit * 100).toFixed(1)}%"></div></div>
        <div class="d muted">Rocket reliability ${(sv.vehicle * 100).toFixed(2)}%, debris survival during the trip ${(sv.debris_trip * 100).toFixed(5)}%</div></div>
      <div class="kpi"><div class="k">Debris hit during the trip</div><div class="v">${fmtOdds(tripHit)}</div>
        <div class="d muted">random slot, no shield: ${fmtOdds(1 - sv.naive_debris_trip)}</div></div>
      <div class="kpi"><div class="k">Survives 1st year in orbit</div><div class="v">${(sv.first_year_in_orbit * 100).toFixed(3)}%</div>
        <div class="d muted">mission total ${(sv.mission_first_year * 100).toFixed(2)}%</div></div>
      <div class="kpi"><div class="k">Launch slots open</div><div class="v">${sv.open_windows}/${sv.candidates}</div>
        <div class="d muted">best: T+${best.toFixed(0)} min</div></div>
      <div class="kpi"><div class="k">Total Δv</div><div class="v">${dv.total_kms.toFixed(2)} km/s</div>
        <div class="d muted">${fmtInt(dv.propellant_kg)} kg propellant in space</div></div>
    </div>
    <h3>Launch window (each bar = one launch slot)</h3>
    <div class="chart-box" id="la-win-chart"></div>
    <p class="hint">Bar = tracked objects passing within ${r.settings.close_km} km of the rocket while it crosses LEO. Red = slot closed
      (Pc ≥ ${app.panel.applied.pc_maneuver.toExponential(0)} or a pass within ${r.settings.closure_km} km). Yellow = chosen slot.</p>
    <h3>Survival, phase by phase</h3>
    <table class="t"><thead><tr><th>Phase</th><th class="r">Duration</th><th class="r">Altitude</th><th class="r" title="Rocket or engine burn success">Rocket / burn</th><th class="r">Debris hit</th><th class="r">Survival</th></tr></thead><tbody>
    ${r.phases.map((p, i) => `<tr><td><span class="phase-dot" style="background:${PHASE_CSS[i]}"></span>${p.name}</td><td class="r">${fmtDur(p.duration_s)}</td>
      <td class="r">${fmtInt(p.alt_min)} to ${fmtInt(p.alt_max)} km</td><td class="r">${(p.p_vehicle * 100).toFixed(1)}%</td>
      <td class="r" title="tracked ${fmtOdds(p.p_hit_tracked)}, untracked ${fmtOdds(p.p_hit_untracked)}, 1-4 cm ${fmtOdds(p.p_hit_small)}">${fmtOdds(p.p_hit)}</td>
      <td class="r">${(p.survival * 100).toFixed(3)}%</td></tr>`).join("")}
    </tbody></table>
    <h3>Bands crossed</h3>
    <table class="t"><thead><tr><th>Band</th><th class="r">Time</th><th class="r">Crossings</th><th class="r">Debris speed</th><th class="r">Hit risk</th></tr></thead><tbody>
    ${r.bands.filter((b) => b.time_s > 0).map((b) => `<tr><td>${b.band}</td><td class="r">${fmtDur(b.time_s)}</td><td class="r">${b.crossings}</td>
      <td class="r">${b.mean_vrel.toFixed(1)} km/s</td><td class="r">${fmtOdds(b.p_hit)}</td></tr>`).join("")}
    </tbody></table>
    <h3>Flight plan & Δv budget</h3>
    <div class="grid2">
      <span class="k">Launch azimuth</span><span class="v">${r.azimuth_deg.toFixed(1)}°</span>
      <span class="k">Initial inclination</span><span class="v">${r.initial_inclination_deg.toFixed(1)}°</span>
      <span class="k">Ascent (incl. ~1.6 km/s losses)</span><span class="v">${dv.ascent_kms.toFixed(2)} km/s</span>
      <span class="k">Earth-rotation bonus</span><span class="v">${(dv.earth_rotation_bonus_kms * 1000).toFixed(0)} m/s</span>
      <span class="k">Transfer burn (perigee)</span><span class="v">${(dv.transfer_kms * 1000).toFixed(0)} m/s</span>
      <span class="k">Apogee burn${r.plane_change_deg > 0.01 ? " + " + r.plane_change_deg.toFixed(1) + "° plane change" : ""}</span><span class="v">${(dv.apogee_kms * 1000).toFixed(0)} m/s</span>
    </div>
    ${r.events.map((e) => `<div class="finding info"><div class="ft"><span>${e.name}</span><span class="fv">T+${fmtDur(e.t_s)}</span></div><div class="fd">${e.detail}</div></div>`).join("")}
    <h3>Closest tracked objects: chosen vs worst slot</h3>
    <table class="t"><thead><tr><th>Slot</th><th>Object</th><th class="r">Alt</th><th class="r">Miss</th><th class="r">Pc</th></tr></thead><tbody>
    ${slotRows("best", r.best_window_approaches)}${slotRows("worst", r.worst_window_approaches)}
    </tbody></table>
    <p class="hint">Why it works: the rocket parks at ${r.parking_alt_km} km (below most debris), waits for the equator crossing so the
      apogee lands on a node${r.plane_change_deg > 0.01 ? " (cheap plane change there)" : ""}, then crosses the dense 500 to 1,000 km shell in minutes.
      The real exposure starts once it stays in orbit, which is why it carries a shield kit.</p>`;
  const colors = win.map((w) => (Math.abs(w.offset_min - best) < 1e-6 ? "#fbbf24" : w.open ? "#22c55e" : "#ef4444"));
  barChart($("#la-win-chart"), win.map((w) => "+" + w.offset_min.toFixed(0)),
    [{ label: "close passes", data: win.map((w) => w.n_close + 0.08), color: colors }], { ytitle: "objects < " + r.settings.close_km + " km" });
}

// ------------------------------------------------------------------ plasma-beam network tab
const LAYER_COLS = ["#38bdf8", "#2dd4bf", "#a3e635", "#facc15", "#fb923c", "#f472b6", "#c084fc",
  "#60a5fa", "#34d399", "#fbbf24", "#f87171", "#a78bfa"];
// [key, label, min, max, step, unit] or [key, label, "select", [[value, text], ...]]
const BEAM_TARGETS = [
  ["include_dead", "Dead satellites as targets", "select", [[1, "Yes, CSV masses"], [0, "No"]]],
  ["untracked_multiple", "Untracked debris, multiple of tracked", 0, 5, 0.1, "x"],
  ["untracked_mass_median_kg", "Untracked mass, median", 0.05, 20, 0.05, " kg"],
  ["untracked_mass_sigma", "Untracked mass, random spread", 0.2, 2.5, 0.1, ""],
  ["untracked_seed", "Untracked mass, random seed", 1, 99, 1, ""],
  ["target_share", "Share of targets simulated (faster)", 0.01, 1, 0.01, ""],
];
const BEAM_CONTROLS = [
  ["stations_total", "Stations in total", 1, 1500, 1, "", "num"],
  ["layers", "Altitude layers", 1, 12, 1, ""],
  ["allocation", "Stations per layer", "select", [["debris", "More where there is more debris"], ["even", "Same in every layer"]]],
  ["inclination_deg", "Station inclination", 40, 100, 1, "°"],
  ["beam_power_kw", "Beam power", 50, 1000, 10, " kW"],
  ["coupling_uN_per_W", "Plasma push per watt", 10, 150, 5, " µN/W"],
  ["beam_range_km", "Beam range", 50, 400, 10, " km"],
  ["lidar_range_km", "LiDAR range", 100, 500, 10, " km"],
  ["classify_accuracy", "Material classifier accuracy", 0.5, 0.99, 0.01, ""],
  ["target_clear", "Clear target (debris in each layer)", 0.5, 1, 0.01, ""],
  ["max_days", "Time limit", 3, 120, 1, " days"],
  ["compute", "Run on", "select", [["cpu", "CPU cores (parallel)"], ["gpu", "NVIDIA GPU (CUDA)"]]],
];

const PCT_KEYS = new Set(["classify_accuracy", "target_share", "target_clear"]);

function beamControlsHtml(list, o) {
  const fmtV = (key, v, unit) => (PCT_KEYS.has(key) ? Math.round(v * 100) + "%" : (+v).toLocaleString() + unit);
  return list.map((c) => {
    const [k, label] = c;
    if (c[2] === "select") {
      // the select spans the slider and value columns (.formgrid select), so no filler cell after it
      return `<span>${label}</span><select data-k="${k}" class="bm-in">${c[3].map(([v, t]) =>
        `<option value="${v}" ${String(o[k]) === String(v) ? "selected" : ""}>${t}</option>`).join("")}</select>`;
    }
    const [, , mn, mx, st, unit, num] = c;
    const out = num ? `<input class="bm-num mono" type="number" data-k="${k}" min="${mn}" max="${mx}" step="${st}" value="${o[k]}" title="Type an exact number">`
                    : `<span class="mono" id="bm-v-${k}">${fmtV(k, o[k], unit)}</span>`;
    return `<span>${label}</span><input class="bm-in" type="range" data-k="${k}" min="${mn}" max="${mx}" step="${st}" value="${o[k]}">${out}`;
  }).join("");
}

function beamProgressHtml(B) {
  const P = B.progress;
  if (!P || !P.p.length) {
    return `<div class="empty"><div class="spinner" style="margin:0 auto 10px"></div>Starting the beam simulation.</div>`;
  }
  const done = P.p.reduce((a, b) => a + b, 0) / P.p.length;
  const label = P.status === "queued" ? (P.secs > 3 ? "Waiting for the previous run to finish" : "Starting") :
    P.status === "loading" ? "Loading the playback files" :
    `Simulating every pass, LiDAR scan and beam shot: ${(done * 100).toFixed(0)}% after ${Math.round(P.secs)} s`;
  const how = B.opts.compute === "gpu" ? "On the GPU the layers run one after another." : "On the CPU the layers run in parallel, big ones split over the cores.";
  return `<div class="card"><div class="hint" style="margin-bottom:8px">${label}. ${how}</div>
    ${P.p.map((f, k) => `<div class="prog-row"><span class="mono">Layer ${k + 1}</span><div class="bar-surv"><div style="width:${(f * 100).toFixed(1)}%;background:${LAYER_COLS[k % LAYER_COLS.length]}"></div></div><span class="mono">${(f * 100).toFixed(0)}%</span></div>`).join("")}</div>`;
}

export function renderBeam(app) {
  const el = $("#tab-beam");
  const B = app.beamState;
  const o = B.opts;
  const F = (o.beam_power_kw * o.coupling_uN_per_W / 1000).toFixed(1);
  el.innerHTML = `
    <p class="hint">Plasma-beam stations are planted in altitude layers across the whole of LEO. Every LEO debris object and dead
      satellite in satellites.csv is a target, with its CSV mass and altitude, plus extra untracked debris. Each station finds targets
      (catalogue, or LiDAR and camera scans for untracked ones), estimates their mass, and fires short beam pulses that blow a small
      plasma plume off the target. The recoil slows it; once its lowest point (perigee) is below ${o.target_perigee_km ?? 200} km,
      air drag pulls it down and it burns up. The PyTorch engine simulates every object, pass, scan and shot: nothing is sampled.</p>
    <div class="card hero"><div id="bm-closeup-slot"></div></div>
    <h3>Targets</h3>
    <div class="formgrid">${beamControlsHtml(BEAM_TARGETS, o)}</div>
    <div class="hint">Untracked debris = ${(+o.untracked_multiple).toFixed(1)} x the tracked debris. The CSV's own untracked debris count first;
      the rest are added as copies of real tracked debris orbits (same CSV altitude, slightly spread) with a random mass
      (log-normal: median ${o.untracked_mass_median_kg} kg, spread ${o.untracked_mass_sigma}, seed ${o.untracked_seed}).</div>
    <div class="hint">${o.target_share < 1 ? `Simulating a ${Math.round(o.target_share * 100)}% random sample of every group: about ${Math.round(o.target_share * 100)}% of the run time. Each simulated object stands for ${(1 / o.target_share).toFixed(1)} real ones.` : "All targets are simulated. Lower the share of targets for a quicker run."}</div>
    <h3>Network and beam</h3>
    <div class="formgrid">${beamControlsHtml(BEAM_CONTROLS, o)}</div>
    <div class="hint">About ${o.stations_total} station${o.stations_total > 1 ? "s" : ""} in ${Math.min(o.layers, o.stations_total)}
      layer${Math.min(o.layers, o.stations_total) > 1 ? "s" : ""} (each layer needs at least one station). Push on a target: ${F} N.
      Each layer runs until its clear target is reached (then its stations stand by) or until the time limit.
      A new setting runs the full simulation on the server: a few minutes, longer with more targets, a higher target or a longer limit.
      On the CPU big layers are split into parallel jobs (each needs about 0.4 GB of free memory); on the GPU each layer
      runs whole, one after another. Both take about 5 minutes for 1 layer of 60 stations: the minute-by-minute fire
      control runs on the CPU either way, the GPU speeds up propagating and screening every object.</div>
    <div class="run-row"><button class="primary" id="bm-run" ${B.loading ? "disabled" : ""}>Run beam simulation</button><button id="bm-watch" ${B.result ? "" : "disabled"}>Watch in 3D</button></div>
    <div id="bm-out">${B.loading ? beamProgressHtml(B) : B.error ? `<div class="empty">${B.error}</div>` : ""}</div>`;
  const slot = $("#bm-closeup-slot");
  if (slot && app.beamCloseUp) slot.appendChild(app.beamCloseUp.el);
  const gpuOpt = $('#tab-beam select[data-k="compute"] option[value="gpu"]');
  if (gpuOpt) {
    gpuOpt.disabled = !B.gpu;
    gpuOpt.textContent = B.gpu ? `GPU: ${B.gpu}` : "GPU (start the server from .venv-gpu)";
  }
  $$("#tab-beam .bm-in").forEach((inp) => {
    const spec = [...BEAM_TARGETS, ...BEAM_CONTROLS].find((c) => c[0] === inp.dataset.k);
    const upd = () => {
      const k = inp.dataset.k;
      o[k] = spec[2] === "select" ? (isNaN(+inp.value) ? inp.value : +inp.value) : +inp.value;
      const v = $("#bm-v-" + k);
      if (v) v.textContent = PCT_KEYS.has(k) ? Math.round(o[k] * 100) + "%" : (+o[k]).toLocaleString() + spec[5];
    };
    inp.oninput = () => {
      upd();
      const nb = $(`#tab-beam .bm-num[data-k="${inp.dataset.k}"]`);
      if (nb) nb.value = inp.value;
    };
    inp.onchange = () => { upd(); if (!B.loading) renderBeam(app); };
  });
  $$("#tab-beam .bm-num").forEach((nb) => {
    nb.onchange = () => {
      o[nb.dataset.k] = Math.round(Math.min(+nb.max, Math.max(+nb.min, +nb.value || +nb.min)));
      if (!B.loading) renderBeam(app);
    };
  });
  $("#bm-run").onclick = () => app.runBeam();
  $("#bm-watch").onclick = () => B.result && app.enterBeam(B.result);
  app.updateBeamProgress = () => { const out = $("#bm-out"); if (out && B.loading) out.innerHTML = beamProgressHtml(B); };
  if (B.result && !B.loading) renderBeamResult(app, B.result);
}

const fmtDays = (d) => (d === null || d === undefined ? "n/a" : d < 1 ? `${(d * 24).toFixed(1)} h` : `${d.toFixed(1)} days`);

/** Status of one layer: cleared (no debris left), target reached (and when), or not reached by the time limit. */
function layerStatus(L, s) {
  if (L.status === "cleared") return `<span class="tag ok">Cleared</span>`;
  if (L.status === "reached") return `<span class="tag good">${pct(s.target_clear, 0)} in ${fmtDays(L.days_to_target)}</span>`;
  return `<span class="tag warn">Not reached in ${fmtDays(L.stop_days)}</span>`;
}

function renderBeamResult(app, r) {
  const M = r.meta, s = M.summary;
  const orbitTxt = (x) => (x === null || x === undefined ? "not reached" : `orbit ${x} (${(x * s.period_min / 60 / 24).toFixed(1)} days)`);
  const P = s.population;
  const kindRows = s.kinds.map((k) => `<tr><td>${k.kind}</td><td>${k.tracked ? "tracked" : "untracked"}</td><td class="r">${fmtInt(k.total)}</td>
    <td class="r">${fmtNum(k.median_mass_kg)} kg</td><td class="r">${fmtInt(k.found)}</td><td class="r">${pct(k.removed / k.total, 1)}</td></tr>`).join("");
  const layerRows = M.layers.map((L, k) => `<tr><td><span class="sw" style="background:${LAYER_COLS[k % LAYER_COLS.length]}"></span>
    ${L.band_lo_km.toFixed(0)} to ${L.band_hi_km.toFixed(0)} km</td><td class="r">${L.stations} (${L.planes} x ${L.per_plane})</td>
    <td class="r">${fmtInt(L.debris)}</td><td class="r">${fmtInt(L.dead)}</td><td class="r">${pct(L.debris_share, 1)}</td>
    <td>${layerStatus(L, s)}</td></tr>`).join("");
  $("#bm-out").innerHTML = `
    <div class="kpis" style="margin-top:6px">
      <div class="kpi wide"><div class="k">${s.target_reached
          ? `Target reached: ${pct(s.target_clear, 0)} of the debris in every layer cleared in ${fmtDays(s.days_to_target)}`
          : `Target ${pct(s.target_clear, 0)} not reached in every layer within ${fmtDays(s.max_days)}`}</div>
        <div class="surv good">${(s.debris_share * 100).toFixed(1)}%</div>
        <div class="bar-surv"><div style="width:${(s.debris_share * 100).toFixed(1)}%"></div></div>
        <div class="d muted">${fmtInt(s.debris_removed)} of ${fmtInt(s.debris_total)} debris objects sent to re-entry, plus
          ${fmtInt(s.dead_removed)} of ${fmtInt(s.dead_total)} dead satellites. ${s.sampled
            ? `A ${pct(s.share)} sample: ${fmtInt(s.objects_total)} of ${fmtInt(s.objects_full)} targets simulated, each standing for ${fmtNum(s.weight)} real ones (station time scaled to match). The percentages hold for all of LEO; counts are of the sample.`
            : `All ${fmtInt(s.objects_total)} targets simulated, none sampled.`}
          Median ${fmtNum(s.reentry_days_median)} days from the last pass to burn-up.
          Computed in ${fmtInt(s.compute_s)} s on ${s.device === "cpu" || !s.device ? "the CPU" : "the GPU (" + s.device + ")"}.</div></div>
      <div class="kpi"><div class="k">Time to ${pct(s.target_clear, 0)} in every layer</div><div class="v">${s.target_reached ? fmtDays(s.days_to_target) : "not reached"}</div>
        <div class="d muted">${s.target_reached ? `orbit ${s.rotations}` : `stopped at the ${fmtDays(s.max_days)} limit`}; ${s.layers_cleared} of ${s.layers} layers fully cleared</div></div>
      <div class="kpi"><div class="k">Half of all debris</div><div class="v">${s.rotations_to_50 ? fmtDays(s.rotations_to_50 * s.period_min / 1440) : "n/a"}</div><div class="d muted">${orbitTxt(s.rotations_to_50)}</div></div>
      <div class="kpi"><div class="k">Untracked found by LiDAR</div><div class="v">${fmtInt(s.untracked_detected)}</div><div class="d muted">of ${fmtInt(s.untracked_total)}; ${fmtInt(s.untracked_removed)} removed</div></div>
      <div class="kpi"><div class="k">Mass estimate error</div><div class="v">${pct(s.mass_error_fused)}</div><div class="d muted">${pct(s.mass_error_single_look)} after one scan, improved by sharing scans</div></div>
      <div class="kpi"><div class="k">Beam shots</div><div class="v">${fmtInt(s.shots)}</div><div class="d muted">${fmtInt(s.passes)} passes; ${fmtNum(s.mean_shots_per_fragment)} shots and ${fmtInt(s.mean_dv_per_fragment)} m/s per debris object</div></div>
      <div class="kpi"><div class="k">Beam energy</div><div class="v">${fmtInt(s.energy_MWh)} MWh</div><div class="d muted">${fmtInt(s.stations)} stations firing ${pct(s.station_duty, 1)} of the time</div></div>
    </div>
    <h3>Targets (satellites.csv, LEO)</h3>
    <table class="t"><thead><tr><th>Group</th><th>Tracking</th><th class="r">Objects</th><th class="r">Median mass</th><th class="r">Known</th><th class="r">Removed</th></tr></thead>
      <tbody>${kindRows}</tbody></table>
    <p class="hint">${fmtInt(P.tracked_debris)} tracked and ${fmtInt(P.untracked_debris_csv)} untracked debris objects and ${fmtInt(P.dead_tracked + P.dead_untracked)}
      dead satellites come straight from the CSV (mass_kg, altitude_km, inclination, node, eccentricity). ${fmtInt(P.untracked_debris_added)} untracked
      pieces were added to reach ${M.options.untracked_multiple} x the tracked debris.</p>
    <h3>Layers</h3>
    <table class="t"><thead><tr><th>Altitude band</th><th class="r">Stations</th><th class="r">Debris</th><th class="r">Dead sats</th><th class="r">Debris cleared</th><th>Status</th></tr></thead>
      <tbody>${layerRows}</tbody></table>
    <p class="hint">The bands split the CSV altitude range (${M.layers[0].band_lo_km.toFixed(0)} to ${M.layers[M.layers.length - 1].band_hi_km.toFixed(0)} km) into equal slices;
      each layer's stations orbit at the middle of its band and handle the objects in it.</p>
    <h3>Debris left per layer</h3>
    <div class="chart-box" id="bm-remaining"></div>
    <h3>Removed by mass class</h3>
    <div class="chart-box" id="bm-mass"></div>
    <p class="hint">The push per shot falls with mass. Dead satellites (about a tonne each) move only a few m/s per pass, so most of them
      need weeks of passes or a removal tug from the Removal tab.</p>
    <h3>LiDAR and camera mass estimates</h3>
    <div class="card" style="padding:0;overflow:hidden"><canvas id="bm-feed" style="width:100%;height:170px;display:block"></canvas></div>
    <div class="chart-box" id="bm-est"></div>
    <p class="hint">Each dot is an untracked object at its first scan: estimated against true mass (a sample of 1,500). The LiDAR point cloud
      gives size and shape, the camera classifies the material (aluminium, composite, insulation foil, titanium or steel, or an intact
      spacecraft) to pick a density. Every later scan by another station is fused, which cuts the error from
      ${pct(s.mass_error_single_look)} to ${pct(s.mass_error_fused)}.</p>
    <h3>Assumptions</h3>
    <ul class="tight">
      <li>Stations are already in orbit (no launch modelled): ${fmtInt(s.stations)} in ${s.layers} layers at ${M.options.inclination_deg}°,
        spread over many orbit planes (up to 12 stations each get their own plane) so they sweep the whole shell, not one ring.</li>
      <li>Each layer stops when ${pct(s.target_clear, 0)} of its debris is committed to re-entry, or after ${fmtDays(s.max_days)}.</li>
      <li>Push = beam power x momentum coupling (${M.options.coupling_uN_per_W} µN/W, lab-measured range 20 to 100 µN/W for laser ablation).</li>
      <li>A station fires only when the push points backwards along the target's motion, serves up to ${M.options.fire_rounds} targets per minute
        one after another, and stops when its mass estimate says the job is done. Light debris goes first.</li>
      <li>Each object is handled by the stations of its own altitude band. Orbits are Kepler plus J2; the CSV altitude is the mean altitude.</li>
      <li>Dead satellites that are brought down partly survive re-entry: the last push should aim them at the ocean.</li>
    </ul>`;
  const tl = M.timeline;
  const series = M.layers.map((L, k) => ({ label: `${L.band_lo_km.toFixed(0)} to ${L.band_hi_km.toFixed(0)} km`,
    data: L.remaining_debris_by_rotation, color: LAYER_COLS[k % LAYER_COLS.length] }));
  series.push({ label: "untracked, not yet found", data: tl.map((x) => x.unknown), color: "#e879f9", dash: [4, 4] });
  lineChart($("#bm-remaining"), tl.map((x) => (x.rotation * s.period_min / 1440).toFixed(1)), series, { xtitle: "days", ytitle: "debris left" });
  const bm = s.by_mass;
  barChart($("#bm-mass"), bm.map((x) => x.cls), [
    { label: "targets", data: bm.map((x) => x.total), color: "#475569" },
    { label: "removed", data: bm.map((x) => x.removed), color: "#2dd4bf" },
  ], { ylog: true });
  const D = r.detections, n = D.length / 10;
  const step = Math.max(1, Math.floor(n / 1500));
  const pts = [];
  let lo = 0.05, hi = 10;
  for (let k = 0; k < n; k += step) {
    const mt = D[k * 10 + 6], me = D[k * 10 + 7];
    pts.push({ x: mt, y: me });
    lo = Math.min(lo, mt, me); hi = Math.max(hi, mt, me);
  }
  xyChart($("#bm-est"), [
    { label: "untracked objects", data: pts, color: "#e879f9", points: 2, width: 0 },
    { label: "perfect estimate", data: [{ x: lo, y: lo }, { x: hi, y: hi }], color: "#94a3b8", dash: [4, 4], width: 1 },
  ], { xlog: true, ylog: true, xtitle: "true mass kg", ytitle: "estimated mass kg" });
  if (app.sensorFeed) {
    app.sensorFeed.canvas = $("#bm-feed");
    app.sensorFeed.ctx = app.sensorFeed.canvas.getContext("2d");
    app.sensorFeed.materials = M.materials;
    if (!app.sensorFeed.det && n) {
      app.sensorFeed.show({ obj: D[2] | 0, range: D[3], dTrue: D[4], dEst: D[5], mTrue: D[6], mEst: D[7], matTrue: D[8] | 0, matEst: D[9] | 0 });
    }
  }
}
