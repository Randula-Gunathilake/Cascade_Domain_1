// Thin wrappers around Chart.js with a consistent dark theme.
const C = window.Chart;
const registry = new Map();

export const COL = {
  base: "#f87171", sol: "#2dd4bf", grid: "rgba(148,163,184,0.12)", text: "#94a3b8",
  bands: { LEO: "#60a5fa", MEO: "#c084fc", GEO: "#34d399", GRAVEYARD: "#f472b6" },
  rtn: ["#264653", "#e76f51", "#8ab17d"],
};

if (C) {
  C.defaults.color = COL.text;
  C.defaults.font.family = "Inter, system-ui, sans-serif";
  C.defaults.font.size = 10.5;
  C.defaults.borderColor = COL.grid;
  C.defaults.animation.duration = 250;
  C.defaults.plugins.legend.labels.boxWidth = 10;
  C.defaults.plugins.legend.labels.boxHeight = 10;
}

function canvasIn(el) {
  el.innerHTML = "";
  const c = document.createElement("canvas");
  el.appendChild(c);
  return c;
}

export function chart(el, config) {
  if (!C) { el.innerHTML = '<div class="empty">Chart.js not loaded (offline?)</div>'; return null; }
  if (registry.has(el)) registry.get(el).destroy();
  config.options = Object.assign({ responsive: true, maintainAspectRatio: false }, config.options || {});
  const ch = new C(canvasIn(el), config);
  registry.set(el, ch);
  return ch;
}

const fmt = (v) => (Math.abs(v) >= 1000 ? (v / 1000).toFixed(v >= 1e5 ? 0 : 1) + "k" : +v.toPrecision(3));

export function lineChart(el, labels, series, { ylog = false, ytitle = "", xtitle = "", fill = false, xlog = false } = {}) {
  return chart(el, {
    type: "line",
    data: {
      labels,
      datasets: series.map((s) => ({
        label: s.label, data: s.data, borderColor: s.color, backgroundColor: s.fill || s.color + "22",
        borderWidth: s.width || 2, pointRadius: s.points || 0, tension: 0.25, fill: s.fillTo ?? fill,
        borderDash: s.dash || [],
      })),
    },
    options: {
      interaction: { mode: "index", intersect: false },
      scales: {
        x: { type: xlog ? "logarithmic" : "category", title: { display: !!xtitle, text: xtitle }, grid: { color: COL.grid },
             ticks: { maxTicksLimit: 8, callback: xlog ? (v) => (Number.isInteger(Math.log10(v)) ? "1e" + Math.log10(v) : "") : undefined } },
        y: { type: ylog ? "logarithmic" : "linear", title: { display: !!ytitle, text: ytitle }, grid: { color: COL.grid },
             ticks: { callback: (v) => fmt(v), maxTicksLimit: 6 } },
      },
      plugins: { tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${(+c.parsed.y).toLocaleString(undefined, { maximumSignificantDigits: 4 })}` } } },
    },
  });
}

export function xyChart(el, series, { xlog = false, ylog = false, xtitle = "", ytitle = "", ymax } = {}) {
  return chart(el, {
    type: "scatter",
    data: { datasets: series.map((s) => ({ label: s.label, data: s.data, borderColor: s.color, backgroundColor: s.color,
      showLine: (s.width ?? 2) > 0, borderWidth: s.width ?? 2, pointRadius: s.points ?? 0, borderDash: s.dash || [] })) },
    options: {
      scales: {
        x: { type: xlog ? "logarithmic" : "linear", title: { display: !!xtitle, text: xtitle }, grid: { color: COL.grid },
             ticks: { callback: xlog ? (v) => (Number.isInteger(Math.log10(v)) ? "1e" + Math.log10(v) : "") : (v) => fmt(v) } },
        y: { type: ylog ? "logarithmic" : "linear", title: { display: !!ytitle, text: ytitle }, max: ymax, grid: { color: COL.grid },
             ticks: { callback: (v) => fmt(v) } },
      },
    },
  });
}

export function barChart(el, labels, series, { horizontal = false, stacked = false, ylog = false, ytitle = "" } = {}) {
  return chart(el, {
    type: "bar",
    data: { labels, datasets: series.map((s) => ({ label: s.label, data: s.data, backgroundColor: s.color, borderRadius: 3 })) },
    options: {
      indexAxis: horizontal ? "y" : "x",
      scales: horizontal ? {
        // horizontal bars: numbers along x, category names along y
        x: { stacked, type: ylog ? "logarithmic" : "linear", grid: { color: COL.grid }, title: { display: !!ytitle, text: ytitle },
             ticks: { callback: (v) => fmt(v) } },
        y: { stacked, type: "category", grid: { display: false } },
      } : {
        x: { stacked, type: "category", grid: { display: false } },
        y: { stacked, type: ylog ? "logarithmic" : "linear", grid: { color: COL.grid }, title: { display: !!ytitle, text: ytitle },
             ticks: { callback: (v) => fmt(v) } },
      },
      plugins: { legend: { display: series.length > 1 } },
    },
  });
}
