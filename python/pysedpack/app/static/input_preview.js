
// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// Tab 2 "Model Input Preview": 2x2 live SVG panels drawn fully client-side from the
// current setup, plus standalone SVG / 300 DPI PNG export.

export const MAT_HEX = ["#d9a74a", "#5f85a8", "#c97b5d", "#789c7e", "#9a89b4"];
const FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,sans-serif";
const INK = "#1d1d1f";
const MUTE = "#6b6b70";
const LINE = "#d9d9d4";
const AXIS = "#8a8a90";
const FLUID = "#3b82c4";
const TEAL = "#1f8a8a";
const SLATE = "#334155";

export const SCOPES = {
  all: { label: "All (2×2)", panels: [0, 1, 2, 3] },
  gsd: { label: "GSD", panels: [0] },
  minerals: { label: "Minerals", panels: [1] },
  fluid: { label: "Fluid", panels: [2] },
  box: { label: "Box", panels: [3] },
};

const PW = 520, PH = 292, GAP = 16, M = 8, HEAD = 34;
const PANEL_TITLES = ["Grain Size Distribution", "Mineral Composition & Grain Shapes", "Fluid Flow & Surface", "Drop Zone & Boundaries"];

const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const f1 = (v, n = 1) => (Number.isFinite(v) ? v.toFixed(n) : "0");
const num = (v, d = 0) => (v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v)) ? Number(v) : d);

function txt(x, y, s, o = {}) {
  const a = ['x="' + f1(x, 2) + '"', 'y="' + f1(y, 2) + '"', 'font-size="' + (o.size || 11) + '"'];
  if (o.anchor) a.push('text-anchor="' + o.anchor + '"');
  a.push('fill="' + (o.fill || INK) + '"');
  if (o.weight) a.push('font-weight="' + o.weight + '"');
  if (o.italic) a.push('font-style="italic"');
  if (o.rotate) a.push('transform="rotate(' + o.rotate + " " + f1(x, 2) + " " + f1(y, 2) + ')"');
  return "<text " + a.join(" ") + ">" + s + "</text>";
}

function pillRight(xRight, y, label, o = {}) {
  const size = o.size || 10.5;
  const w = label.length * size * 0.56 + 16;
  const h = o.h || 18;
  const x = xRight - w;
  return '<rect x="' + f1(x, 2) + '" y="' + f1(y, 2) + '" width="' + f1(w, 2) + '" height="' + h + '" rx="' + h / 2 + '" fill="' + (o.bg || "#f1f1ee") + '"/>' +
    txt(x + w / 2, y + h / 2 + size * 0.36, esc(label), { size, anchor: "middle", fill: o.fill || INK, weight: 600 });
}

// ---------- physics helpers (mirror backend) ----------
export function waterViscosityPaS(tC) {
  const t = Number(tC);
  if (Math.abs(t - 20) < 1e-12) return 1.002e-3;
  const tc = Math.max(0, Math.min(200, t));
  const raw = 2.414e-5 * 10 ** (247.8 / (tc + 273.15 - 140));
  const raw20 = 2.414e-5 * 10 ** (247.8 / (20 + 273.15 - 140));
  return 1.002e-3 * (raw / raw20);
}

export function fluidProps(fl) {
  const preset = fl?.preset || "water";
  const tC = num(fl?.temperature_c, 20);
  if (preset === "vacuum" || fl?.enabled === false) return { name: "vacuum", rho: 0, mu: 0, tC };
  if (preset === "air") {
    // Display-only Sutherland / ideal-gas estimate anchored to backend 20 °C air values.
    const T = tC + 273.15, T0 = 293.15;
    const mu = 1.81e-5 * ((T / T0) ** 1.5) * ((T0 + 110.4) / (T + 110.4));
    return { name: "air", rho: 1.225 * (T0 / T), mu, tC };
  }
  const rho0 = num(fl?.density_kg_m3, 1000);
  const mu0 = num(fl?.viscosity_pa_s, 1.002e-3);
  // Backend applies the Vogel fit only when viscosity is the 20 °C default.
  const mu = Math.abs(tC - 20) >= 1e-12 && Math.abs(mu0 - 1.002e-3) < 1e-9 ? waterViscosityPaS(tC) : mu0;
  return { name: preset, rho: rho0, mu, tC };
}

function erf(x) {
  const s = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return s * y;
}
const normCdf = (z) => 0.5 * (1 + erf(z / Math.SQRT2));

// Grain diameter model = backend sampling: d = d50 * 2^(-N(0, sorting_phi)), clipped to [0.45, 2.0] d50.
function popCdf(g, d) {
  const d50 = Math.max(1e-6, num(g.d50_um, 250));
  const s = Math.max(0, num(g.sorting_phi, 0));
  if (s <= 0) return d >= d50 ? 1 : 0;
  const lo = 0.45 * d50, hi = 2.0 * d50;
  if (d <= lo) return 0;
  if (d >= hi) return 1;
  // P(D <= d) = Phi(log2(d / d50) / s)
  const z = (x) => Math.log2(x / d50) / s;
  return (normCdf(z(d)) - normCdf(z(lo))) / Math.max(1e-12, normCdf(z(hi)) - normCdf(z(lo)));
}

export function gsdModel(grains) {
  const pops = (grains || []).map((g, i) => ({ g, i, w: Math.max(0, num(g.fraction, 0)) }));
  const wsum = pops.reduce((a, p) => a + p.w, 0) || 1;
  pops.forEach((p) => (p.w /= wsum));
  let lo = Infinity, hi = -Infinity;
  for (const p of pops) {
    const d50 = Math.max(1e-6, num(p.g.d50_um, 250));
    const sorted = num(p.g.sorting_phi, 0) > 0;
    lo = Math.min(lo, sorted ? 0.45 * d50 : d50);
    hi = Math.max(hi, sorted ? 2.0 * d50 : d50);
  }
  if (!Number.isFinite(lo)) { lo = 100; hi = 400; }
  lo *= 0.8; hi *= 1.25;
  const cdf = (d) => pops.reduce((a, p) => a + p.w * popCdf(p.g, d), 0);
  const quantile = (q) => {
    let a = lo, b = hi;
    for (let k = 0; k < 80; k++) {
      const m = Math.sqrt(a * b);
      if (cdf(m) < q) a = m; else b = m;
    }
    return Math.sqrt(a * b);
  };
  return { pops, lo, hi, cdf, d10: quantile(0.1), d50: quantile(0.5), d90: quantile(0.9) };
}

function niceLogTicks(lo, hi) {
  let out = [];
  const e0 = Math.floor(Math.log10(lo)), e1 = Math.ceil(Math.log10(hi));
  for (let e = e0; e <= e1; e++) for (const m of [1, 2, 3, 5, 7]) {
    const v = m * 10 ** e;
    if (v >= lo && v <= hi) out.push(v);
  }
  if (out.length > 7) out = out.filter((v) => { const m = Math.round(v / 10 ** Math.floor(Math.log10(v) + 1e-9)); return m === 1 || m === 3; });
  return out;
}
const fmtTick = (v) => (v >= 1000 ? v / 1000 + "k" : String(Math.round(v * 100) / 100));

function panelFrame(title) {
  return '<rect x="0.5" y="0.5" width="' + (PW - 1) + '" height="' + (PH - 1) + '" rx="8" fill="#ffffff" stroke="' + LINE + '"/>' +
    txt(16, 24, esc(title), { size: 12.5, weight: 700 });
}

// ---------- Panel 1: GSD ----------
function drawGSD(cfg) {
  const model = gsdModel(cfg.grains);
  const { pops, lo, hi } = model;
  const L = 58, R = PW - 40, T = 70, B = PH - 46;
  const lx = (d) => L + ((Math.log(d) - Math.log(lo)) / (Math.log(hi) - Math.log(lo))) * (R - L);
  let s = panelFrame(PANEL_TITLES[0]);

  const NB = 26;
  const edges = Array.from({ length: NB + 1 }, (_, k) => lo * (hi / lo) ** (k / NB));
  const bins = [];
  let maxF = 0;
  for (let k = 0; k < NB; k++) {
    const parts = pops.map((p) => {
      const d50 = num(p.g.d50_um, 250);
      if (num(p.g.sorting_phi, 0) <= 0) return d50 >= edges[k] && (d50 < edges[k + 1] || k === NB - 1) ? p.w : 0;
      return p.w * Math.max(0, popCdf(p.g, edges[k + 1]) - popCdf(p.g, edges[k]));
    });
    maxF = Math.max(maxF, parts.reduce((a, b) => a + b, 0));
    bins.push(parts);
  }
  const yMax = Math.max(0.05, maxF * 1.2);
  const fy = (f) => B - (f / yMax) * (B - T);
  const cy = (c) => B - c * (B - T);

  const step = yMax > 0.6 ? 0.2 : yMax > 0.25 ? 0.1 : 0.05;
  for (let v = 0; v <= yMax + 1e-9; v += step) {
    const y = fy(v);
    s += '<line x1="' + L + '" y1="' + f1(y, 2) + '" x2="' + R + '" y2="' + f1(y, 2) + '" stroke="#eeeeea"/>';
    s += txt(L - 6, y + 3.5, Math.round(v * 100) + "%", { size: 9.5, anchor: "end", fill: MUTE });
  }
  for (const c of [0, 0.5, 1]) s += txt(R + 5, cy(c) + 3.5, String(c * 100), { size: 9.5, fill: MUTE });
  s += txt(R + 2, T - 10, "CDF %", { size: 9.5, fill: MUTE });

  bins.forEach((parts, k) => {
    const x0 = lx(edges[k]) + 0.6, x1 = lx(edges[k + 1]) - 0.6;
    let acc = 0;
    parts.forEach((f, j) => {
      if (f <= 0) return;
      const y0 = fy(acc + f), y1 = fy(acc);
      s += '<rect x="' + f1(x0, 2) + '" y="' + f1(y0, 2) + '" width="' + f1(Math.max(0.5, x1 - x0), 2) + '" height="' + f1(y1 - y0, 2) + '" fill="' + MAT_HEX[pops[j].i % MAT_HEX.length] + '" fill-opacity="0.82"/>';
      acc += f;
    });
  });

  const pts = [];
  for (let k = 0; k <= 200; k++) {
    const d = lo * (hi / lo) ** (k / 200);
    pts.push(f1(lx(d), 2) + "," + f1(cy(model.cdf(d)), 2));
  }
  s += '<polyline points="' + pts.join(" ") + '" fill="none" stroke="' + INK + '" stroke-width="1.8" stroke-linejoin="round"/>';

  s += '<line x1="' + L + '" y1="' + (T - 4) + '" x2="' + L + '" y2="' + B + '" stroke="' + AXIS + '"/>';
  s += '<line x1="' + R + '" y1="' + (T - 4) + '" x2="' + R + '" y2="' + B + '" stroke="' + AXIS + '" stroke-opacity="0.5"/>';
  s += '<line x1="' + L + '" y1="' + B + '" x2="' + R + '" y2="' + B + '" stroke="' + AXIS + '"/>';
  for (const t of niceLogTicks(lo, hi)) {
    const x = lx(t);
    s += '<line x1="' + f1(x, 2) + '" y1="' + B + '" x2="' + f1(x, 2) + '" y2="' + (B + 4) + '" stroke="' + AXIS + '"/>';
    s += txt(x, B + 16, fmtTick(t), { size: 9.5, anchor: "middle", fill: MUTE });
  }
  s += txt((L + R) / 2, B + 32, "Grain diameter (μm, log)", { size: 10.5, anchor: "middle", fill: MUTE });
  s += txt(15, (T + B) / 2, "Fraction per bin", { size: 10.5, anchor: "middle", fill: MUTE, rotate: -90 });

  // D10 / D50 / D90 markers + badges in the header row (right side)
  const marks = [["10", model.d10], ["50", model.d50], ["90", model.d90]];
  const labels = marks.map(([sub, v]) => "D" + sub + " " + Math.round(v) + " μm");
  const widths = labels.map((l) => l.length * 5.5 + 10);
  let bxr = PW - 16;
  const badgeX = [];
  for (let k = 2; k >= 0; k--) { bxr -= widths[k]; badgeX[k] = bxr; bxr -= 6; }
  marks.forEach(([sub, v], k) => {
    const x = lx(v);
    const mc = k === 1 ? "#b42318" : "#6b6b70";
    s += '<line x1="' + f1(x, 2) + '" y1="27" x2="' + f1(x, 2) + '" y2="' + B + '" stroke="' + mc + '" stroke-width="' + (k === 1 ? 1.4 : 1) + '"' + (k === 1 ? "" : ' stroke-dasharray="3 3"') + "/>";
    const bx = badgeX[k], w = widths[k], by = 12;
    s += '<rect x="' + f1(bx, 2) + '" y="' + by + '" width="' + f1(w, 2) + '" height="15" rx="3" fill="' + (k === 1 ? "#fbeae8" : "#f1f1ee") + '"/>';
    s += '<rect x="' + f1(bx + 3, 2) + '" y="' + (by + 12.5) + '" width="' + f1(w - 6, 2) + '" height="2" fill="' + mc + '" fill-opacity="' + (k === 1 ? 1 : 0.55) + '"/>';
    s += txt(bx + w / 2, by + 10.5, '<tspan font-style="italic">D</tspan><tspan font-size="7" dy="2">' + sub + '</tspan><tspan dy="-2"> ' + Math.round(v) + " μm</tspan>", { size: 9.5, anchor: "middle", weight: 600, fill: k === 1 ? "#b42318" : INK });
  });

  // legend inside plot, top-left
  let lx0 = L + 8;
  const ly = T + 4;
  pops.forEach((p) => {
    const name = (p.g.name || "grain") + " " + Math.round(p.w * 100) + "%";
    s += '<rect x="' + f1(lx0, 2) + '" y="' + ly + '" width="9" height="9" rx="2" fill="' + MAT_HEX[p.i % MAT_HEX.length] + '"/>';
    s += txt(lx0 + 13, ly + 8, esc(name), { size: 9.5, fill: MUTE });
    lx0 += 13 + name.length * 5.3 + 12;
  });
  s += '<line x1="' + f1(lx0, 2) + '" y1="' + (ly + 4.5) + '" x2="' + f1(lx0 + 14, 2) + '" y2="' + (ly + 4.5) + '" stroke="' + INK + '" stroke-width="1.8"/>';
  s += txt(lx0 + 18, ly + 8, "Total CDF", { size: 9.5, fill: MUTE });
  return s;
}

// ---------- Panel 2: composition & shapes ----------
function rng32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function grainKind(g) {
  if (g.shape === "polyhedron") return g.habit || "subrounded";
  if (g.shape === "platy") return "platy";
  return g.shape || "sphere";
}

function defaultAR(g, kind) {
  if (kind === "platy") return 6;
  if (g.shape === "ellipsoid") return 2;
  return 1.3;
}

function silhouette(g, cx, cy, size, seed, color) {
  const kind = grainKind(g);
  const ar = Math.max(1, num(g.aspect_ratio, defaultAR(g, kind)));
  const round = Math.max(0, Math.min(0.5, num(g.rounding_ratio, 0.02)));
  const rnd = rng32(seed);
  const stroke = 'stroke="' + color + '" stroke-width="1.6" stroke-linejoin="round"';
  const fill = 'fill="' + color + '" fill-opacity="0.6"';
  const rot = (a) => ' transform="rotate(' + f1(a, 1) + " " + f1(cx, 2) + " " + f1(cy, 2) + ')"';
  if (kind === "sphere") return '<circle cx="' + f1(cx, 2) + '" cy="' + f1(cy, 2) + '" r="' + f1(size / 2, 2) + '" ' + fill + " " + stroke + "/>";
  if (kind === "platy") {
    // plate seen edge-on: length / thickness = aspect ratio
    const w = size * 1.3, h = Math.max(2.5, w / ar);
    const tilt = (rnd() - 0.5) * 14;
    return "<g" + rot(tilt) + '><rect x="' + f1(cx - w / 2, 2) + '" y="' + f1(cy - h / 2, 2) + '" width="' + f1(w, 2) + '" height="' + f1(h, 2) + '" rx="' + f1(Math.min(h / 2, 1 + round * 12), 2) + '" ' + fill + " " + stroke + "/></g>";
  }
  const elong = Math.sqrt(Math.min(ar, 4));
  const rx = (size / 2) * elong, ry = (size / 2) / elong;
  if (kind === "ellipsoid" || kind === "rounded" || kind === "well_rounded") {
    const tilt = (rnd() - 0.5) * 30;
    return '<ellipse cx="' + f1(cx, 2) + '" cy="' + f1(cy, 2) + '" rx="' + f1(rx, 2) + '" ry="' + f1(ry, 2) + '"' + rot(tilt) + " " + fill + " " + stroke + "/>";
  }
  const n = kind === "angular" ? 7 : kind === "subangular" ? 8 : kind === "blocky" ? 6 : 10;
  const rough = { angular: 0.22, subangular: 0.13, blocky: 0.05, subrounded: 0.05 }[kind] ?? 0.08;
  const amp = rough * (1 - Math.min(1, round / 0.3) * 0.6);
  const rot0 = rnd() * Math.PI * 2;
  const pts = [];
  for (let k = 0; k < n; k++) {
    const a = rot0 + (k / n) * Math.PI * 2;
    const rr = 1 + (rnd() - 0.5) * 2 * amp;
    const sq = kind === "blocky" ? (1 / Math.max(Math.abs(Math.cos(a)), Math.abs(Math.sin(a)))) * 0.8 : 1;
    pts.push([cx + Math.cos(a) * rx * rr * sq, cy + Math.sin(a) * ry * rr * sq]);
  }
  const corner = (kind === "subrounded" ? 0.32 : kind === "blocky" ? 0.16 : kind === "subangular" ? 0.08 : 0.0) + round * 0.8;
  if (corner < 0.05) {
    return '<polygon points="' + pts.map((p) => f1(p[0], 2) + "," + f1(p[1], 2)).join(" ") + '" ' + fill + " " + stroke + "/>";
  }
  const c = Math.min(0.48, corner);
  let d = "";
  for (let k = 0; k < n; k++) {
    const p = pts[k], prev = pts[(k + n - 1) % n], next = pts[(k + 1) % n];
    const a = [p[0] + (prev[0] - p[0]) * c, p[1] + (prev[1] - p[1]) * c];
    const b = [p[0] + (next[0] - p[0]) * c, p[1] + (next[1] - p[1]) * c];
    d += (k === 0 ? "M" : "L") + f1(a[0], 2) + "," + f1(a[1], 2) + " Q" + f1(p[0], 2) + "," + f1(p[1], 2) + " " + f1(b[0], 2) + "," + f1(b[1], 2) + " ";
  }
  return '<path d="' + d + 'Z" ' + fill + " " + stroke + "/>";
}

function drawMinerals(cfg) {
  const grains = cfg.grains || [];
  let s = panelFrame(PANEL_TITLES[1]);
  const wsum = grains.reduce((a, g) => a + Math.max(0, num(g.fraction, 0)), 0) || 1;
  const L = 18, R = PW - 18, barY = 40, barH = 22;
  let x = L;
  grains.forEach((g, i) => {
    const w = ((R - L) * Math.max(0, num(g.fraction, 0))) / wsum;
    const col = MAT_HEX[i % MAT_HEX.length];
    s += '<rect x="' + f1(x, 2) + '" y="' + barY + '" width="' + f1(Math.max(0, w - 1.5), 2) + '" height="' + barH + '" rx="3" fill="' + col + '" fill-opacity="0.88"/>';
    const pct = Math.round((100 * Math.max(0, num(g.fraction, 0))) / wsum);
    if (w > 64) s += txt(x + 8, barY + 15, esc(g.name) + " " + pct + "%", { size: 11, weight: 700, fill: "#ffffff" });
    const badges = [];
    if (g.deform_bend) badges.push("Bend");
    if (g.deform_flatten) badges.push("Flat");
    if (!badges.length) badges.push(g.ductile_mode && g.ductile_mode !== "none" ? "Ductile" : "Rigid");
    let bx = x;
    badges.forEach((b) => {
      const bw = b.length * 5.4 + 12;
      if (bx + bw > x + w + 2) return;
      const rigid = b === "Rigid";
      s += '<rect x="' + f1(bx, 2) + '" y="' + (barY + barH + 5) + '" width="' + f1(bw, 2) + '" height="15" rx="7.5" fill="' + (rigid ? "#f1f1ee" : "#e6f0f2") + '"/>';
      s += txt(bx + bw / 2, barY + barH + 15.8, b, { size: 9, anchor: "middle", weight: 600, fill: rigid ? MUTE : "#1f6b7d" });
      bx += bw + 4;
    });
    x += w;
  });

  const n = Math.max(1, grains.length);
  const top = 104, bot = PH - 14;
  const rowH = (bot - top) / n;
  grains.forEach((g, i) => {
    const col = MAT_HEX[i % MAT_HEX.length];
    const cy = top + rowH * (i + 0.5);
    const size = Math.min(92, rowH * 0.74);
    s += '<rect x="' + L + '" y="' + f1(cy - 17, 2) + '" width="10" height="10" rx="2" fill="' + col + '"/>';
    s += txt(L + 15, cy - 8, esc(g.name), { size: 11.5, weight: 700 });
    const kind = grainKind(g);
    const ar = Math.max(1, num(g.aspect_ratio, defaultAR(g, kind)));
    s += txt(L, cy + 8, esc(kind), { size: 10, fill: MUTE });
    s += txt(L, cy + 21, "AR " + f1(ar, 1), { size: 10, fill: MUTE });
    const gx0 = 112, gx1 = R - 4;
    const k = 3;
    for (let j = 0; j < k; j++) {
      const cx = gx0 + ((gx1 - gx0) * (j + 0.5)) / k;
      s += silhouette(g, cx, cy, size, 17 + i * 101 + j * 7, col);
    }
    if (i > 0) s += '<line x1="' + L + '" y1="' + f1(top + rowH * i, 2) + '" x2="' + R + '" y2="' + f1(top + rowH * i, 2) + '" stroke="#eeeeea"/>';
  });
  return s;
}

// ---------- Panel 3: fluid ----------
function logLawShape(xi, H) {
  const z0 = 0.05;
  const zTop = Math.max(H, z0 * 1.01);
  const z = Math.max(xi * zTop, z0);
  return Math.log(z / z0) / Math.log(zTop / z0);
}

function drawFluid(cfg) {
  const fl = cfg.fluid || {};
  const su = cfg.setup || {};
  let s = panelFrame(PANEL_TITLES[2]);
  const props = fluidProps(fl);
  const vac = props.name === "vacuum";
  const vel = Math.max(0, num(fl.velocity_m_s, 0));
  const flow = fl.flow || "still";
  const flowing = !vac && flow !== "still" && vel > 0;

  const cyl = su.container_shape === "cylinder";
  const Wm = cyl ? 2 * num(su.radius_mm, 1.4) : num(su.width_mm, 2.4);
  const Hm = Math.max(1e-6, num(su.height_mm, 5));
  const L = 58, R = PW - 22, T = 62, B = PH - 40;
  const availW = R - L, availH = B - T;
  const scale = Math.min(availW / Math.max(Wm, 1e-6), availH / Hm);
  const bw = Wm * scale, bh = Hm * scale;
  const x0 = L + (availW - bw) / 2, x1 = x0 + bw;
  const yTop = B - bh, yBot = B;
  const ySurf = yTop + 3;

  if (!vac) {
    const air = props.name === "air";
    s += '<rect x="' + f1(x0, 2) + '" y="' + f1(ySurf, 2) + '" width="' + f1(bw, 2) + '" height="' + f1(yBot - ySurf, 2) + '" fill="' + (air ? "#e8f1f9" : "#cfe3f5") + '"/>';
    let wave = "M" + f1(x0, 2) + "," + f1(ySurf + 1.5, 2);
    const amp = flowing ? 2.2 : 0.9;
    for (let k = 1; k <= 48; k++) {
      const x = x0 + (bw * k) / 48;
      wave += " L" + f1(x, 2) + "," + f1(ySurf + 1.5 + amp * Math.sin((k / 48) * Math.PI * 6), 2);
    }
    s += '<path d="' + wave + '" fill="none" stroke="' + FLUID + '" stroke-width="1.6"/>';
  }

  s += '<path d="M' + f1(x0, 2) + "," + f1(yTop - 6, 2) + " L" + f1(x0, 2) + "," + f1(yBot, 2) + " L" + f1(x1, 2) + "," + f1(yBot, 2) + " L" + f1(x1, 2) + "," + f1(yTop - 6, 2) + '" fill="none" stroke="' + SLATE + '" stroke-width="2.2" stroke-linejoin="round"/>';

  if (flowing) {
    const shape = (xi) => (flow === "uniform" ? 1 : flow === "shear" ? (1 + xi) / 2 : logLawShape(xi, Hm));
    const uMax = shape(1);
    const profW = Math.min(64, bw * 0.3);
    const px0 = x0 + 4;
    const pts = [];
    for (let k = 0; k <= 48; k++) {
      const xi = k / 48;
      pts.push([px0 + (profW * shape(xi)) / uMax, yBot - xi * (yBot - ySurf)]);
    }
    const pstr = pts.map((p) => f1(p[0], 2) + "," + f1(p[1], 2)).join(" ");
    s += '<line x1="' + f1(px0, 2) + '" y1="' + f1(ySurf, 2) + '" x2="' + f1(px0, 2) + '" y2="' + f1(yBot, 2) + '" stroke="' + FLUID + '" stroke-opacity="0.6" stroke-dasharray="2 2"/>';
    s += '<polygon points="' + f1(px0, 2) + "," + f1(yBot, 2) + " " + pstr + '" fill="' + FLUID + '" fill-opacity="0.2"/>';
    s += '<polyline points="' + pstr + '" fill="none" stroke="#1f5f99" stroke-width="1.8"/>';
    s += txt(px0, ySurf - 6, "u(z)", { size: 9.5, fill: "#1f5f99", italic: true });

    const nArr = 6;
    const ax0 = px0 + profW + 14;
    const maxLen = Math.max(12, x1 - 12 - ax0);
    const vScale = Math.min(1, 0.25 + 0.75 * Math.sqrt(vel / 0.5));
    for (let k = 0; k < nArr; k++) {
      const xi = (k + 0.5) / nArr;
      const y = yBot - xi * (yBot - ySurf);
      const len = Math.max(5, maxLen * vScale * (shape(xi) / uMax));
      const hx = ax0 + len;
      s += '<line x1="' + f1(ax0, 2) + '" y1="' + f1(y, 2) + '" x2="' + f1(hx - 5, 2) + '" y2="' + f1(y, 2) + '" stroke="#2b7fd1" stroke-width="2" stroke-linecap="round"/>';
      s += '<polygon points="' + f1(hx, 2) + "," + f1(y, 2) + " " + f1(hx - 7, 2) + "," + f1(y - 3.6, 2) + " " + f1(hx - 7, 2) + "," + f1(y + 3.6, 2) + '" fill="#2b7fd1"/>';
    }
    const sy = yTop - 14;
    const sx0 = x0 + bw * 0.36, sx1 = sx0 + Math.min(bw * 0.3, 20 + 60 * Math.min(1, vel / 0.5));
    s += '<line x1="' + f1(sx0, 2) + '" y1="' + f1(sy, 2) + '" x2="' + f1(sx1, 2) + '" y2="' + f1(sy, 2) + '" stroke="#2b7fd1" stroke-width="2"/>';
    s += '<polygon points="' + f1(sx1 + 6, 2) + "," + f1(sy, 2) + " " + f1(sx1 - 1, 2) + "," + f1(sy - 4, 2) + " " + f1(sx1 - 1, 2) + "," + f1(sy + 4, 2) + '" fill="#2b7fd1"/>';
  }

  const stLabel = vac ? "Vacuum" : flowing ? "Flowing · " + flow.replace("_", " ") + " · " + f1(vel, 2) + " m/s" : props.name === "air" ? "Still Air" : "Still Fluid";
  s += pillRight(PW - 16, 10, stLabel, { bg: flowing ? "#e3eefb" : "#f1f1ee", fill: flowing ? "#1f5f99" : MUTE });

  s += txt((x0 + x1) / 2, B + 17, "X · " + f1(Wm, 1) + " mm", { size: 10, anchor: "middle", fill: MUTE });
  s += txt(x0 - 8, (yTop + yBot) / 2, "Z · " + f1(Hm, 1) + " mm", { size: 10, anchor: "middle", fill: MUTE, rotate: -90 });

  const cap = (t) => t[0].toUpperCase() + t.slice(1);
  const lines = vac
    ? ["Vacuum", "ρf ≈ 0", "μ = 0"]
    : [cap(props.name) + " · " + f1(props.tC, 0) + " °C",
       "ρf " + (props.rho >= 10 ? f1(props.rho, 1) : f1(props.rho, 3)) + " kg/m³",
       "μ " + (props.mu >= 1e-4 ? f1(props.mu * 1000, 3) : f1(props.mu * 1000, 4)) + " mPa·s"];
  const rw = 116, rh = 48;
  const rx = x1 - rw - 6, ry = yBot - rh - 6;
  s += '<rect x="' + f1(rx, 2) + '" y="' + f1(ry, 2) + '" width="' + rw + '" height="' + rh + '" rx="5" fill="#ffffff" fill-opacity="0.92" stroke="' + LINE + '"/>';
  lines.forEach((ln, k) => { s += txt(rx + 8, ry + 15 + k * 14, esc(ln), { size: 10, weight: k === 0 ? 700 : 400, fill: k === 0 ? INK : "#3a3a3f" }); });
  return s;
}

// ---------- Panel 4: drop zone & boundaries ----------
function drawBox(cfg) {
  const su = cfg.setup || {};
  const st = cfg.timeline?.settling || {};
  let s = panelFrame(PANEL_TITLES[3]);
  const cyl = su.container_shape === "cylinder";
  const Lx = cyl ? 2 * num(su.radius_mm, 1.4) : num(su.width_mm, 2.4);
  const Ly = cyl ? Lx : num(su.depth_mm, 2.4);
  const H = Math.max(1e-6, num(su.height_mm, 5));
  const lat = su.lateral || "fixed";
  const rel = st.release_mode || "batch";
  const n = num(su.n_grains, 0);

  const L = 62, R = PW - 62, T = 50, B = PH - 58;
  const scale = Math.min((R - L) / Math.max(Lx, 1e-6), (B - T) / H);
  const bw = Lx * scale, bh = H * scale;
  const x0 = L + (R - L - bw) / 2, x1 = x0 + bw;
  const yTop = B - bh, yBot = B;

  const periodicX = lat === "periodic" || lat === "periodic_x";
  const openX = lat === "open";
  s += '<rect x="' + f1(x0, 2) + '" y="' + f1(yTop, 2) + '" width="' + f1(bw, 2) + '" height="' + f1(bh, 2) + '" fill="#fafaf8"/>';

  const grains = cfg.grains || [];
  const wsum = grains.reduce((a, g) => a + Math.max(0, num(g.fraction, 0)), 0) || 1;
  const pick = (u) => {
    let acc = 0;
    for (let i = 0; i < grains.length; i++) { acc += Math.max(0, num(grains[i].fraction, 0)) / wsum; if (u <= acc) return i; }
    return Math.max(0, grains.length - 1);
  };
  const rnd = rng32(num(su.seed, 42) + 7);
  const dot = (cx, cy, r, i) => '<circle cx="' + f1(cx, 2) + '" cy="' + f1(cy, 2) + '" r="' + r + '" fill="' + MAT_HEX[i % MAT_HEX.length] + '" fill-opacity="0.9"/>';
  if (rel === "continuous") {
    const zLo = yTop + bh * 0.05, zHi = yTop + bh * 0.36;
    s += '<rect x="' + f1(x0 + 2, 2) + '" y="' + f1(zLo, 2) + '" width="' + f1(bw - 4, 2) + '" height="' + f1(zHi - zLo, 2) + '" fill="#1f6b7d" fill-opacity="0.08" stroke="#1f6b7d" stroke-opacity="0.5" stroke-dasharray="4 3"/>';
    for (let k = 0; k < 14; k++) {
      const cx = x0 + 8 + rnd() * (bw - 16), cy = zLo + 6 + rnd() * (zHi - zLo - 12);
      s += dot(cx, cy, 3.2, pick(rnd()));
    }
    for (const fx of [0.25, 0.5, 0.75]) {
      const x = x0 + bw * fx, ya = zHi + 6, yb = zHi + 26;
      s += '<line x1="' + f1(x, 2) + '" y1="' + f1(ya, 2) + '" x2="' + f1(x, 2) + '" y2="' + f1(yb - 4, 2) + '" stroke="#1f6b7d" stroke-width="1.6"/>';
      s += '<polygon points="' + f1(x, 2) + "," + f1(yb + 2, 2) + " " + f1(x - 4, 2) + "," + f1(yb - 5, 2) + " " + f1(x + 4, 2) + "," + f1(yb - 5, 2) + '" fill="#1f6b7d"/>';
    }
    s += txt(x1 - 6, zLo + 12, "drop zone", { size: 9.5, anchor: "end", fill: "#1f6b7d", weight: 600 });
  } else {
    const zTopB = yBot - bh * 0.62;
    s += '<rect x="' + f1(x0 + 2, 2) + '" y="' + f1(zTopB, 2) + '" width="' + f1(bw - 4, 2) + '" height="' + f1(yBot - zTopB - 2, 2) + '" fill="#1f6b7d" fill-opacity="0.06" stroke="#1f6b7d" stroke-opacity="0.45" stroke-dasharray="4 3"/>';
    const cols = Math.max(3, Math.round(bw / 14)), rows = Math.max(3, Math.round((yBot - zTopB) / 14));
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
      const cx = x0 + ((c + 0.5) * bw) / cols + (rnd() - 0.5) * 2;
      const cy = yBot - ((r + 0.5) * (yBot - zTopB)) / rows + (rnd() - 0.5) * 2;
      s += dot(cx, cy, 3.4, pick(rnd()));
    }
    s += txt(x1 - 6, zTopB - 6, "initial block", { size: 9.5, anchor: "end", fill: "#1f6b7d", weight: 600 });
  }

  const side = (x) => periodicX
    ? '<line x1="' + f1(x, 2) + '" y1="' + f1(yTop, 2) + '" x2="' + f1(x, 2) + '" y2="' + f1(yBot, 2) + '" stroke="' + TEAL + '" stroke-width="2.2" stroke-dasharray="6 4"/>'
    : '<line x1="' + f1(x, 2) + '" y1="' + f1(yTop, 2) + '" x2="' + f1(x, 2) + '" y2="' + f1(yBot, 2) + '" stroke="' + SLATE + '" stroke-width="' + (openX ? 1.2 : 2.6) + '"' + (openX ? ' stroke-dasharray="2 4" stroke-opacity="0.5"' : "") + "/>";
  s += side(x0) + side(x1);
  s += '<line x1="' + f1(x0 - 1, 2) + '" y1="' + f1(yBot, 2) + '" x2="' + f1(x1 + 1, 2) + '" y2="' + f1(yBot, 2) + '" stroke="' + SLATE + '" stroke-width="2.8"/>';
  s += '<line x1="' + f1(x0, 2) + '" y1="' + f1(yTop, 2) + '" x2="' + f1(x1, 2) + '" y2="' + f1(yTop, 2) + '" stroke="' + SLATE + '" stroke-width="1" stroke-dasharray="2 3" stroke-opacity="0.5"/>';
  if (periodicX) {
    const ym = rel === "continuous" ? yBot - bh * 0.22 : yTop + bh * 0.16;
    // wrap-around arrows pointing outward through both periodic X walls
    s += '<line x1="' + f1(x0 - 4, 2) + '" y1="' + f1(ym, 2) + '" x2="' + f1(x0 - 24, 2) + '" y2="' + f1(ym, 2) + '" stroke="' + TEAL + '" stroke-width="1.8"/>';
    s += '<polygon points="' + f1(x0 - 29, 2) + "," + f1(ym, 2) + " " + f1(x0 - 22, 2) + "," + f1(ym - 3.6, 2) + " " + f1(x0 - 22, 2) + "," + f1(ym + 3.6, 2) + '" fill="' + TEAL + '"/>';
    s += '<line x1="' + f1(x1 + 4, 2) + '" y1="' + f1(ym, 2) + '" x2="' + f1(x1 + 24, 2) + '" y2="' + f1(ym, 2) + '" stroke="' + TEAL + '" stroke-width="1.8"/>';
    s += '<polygon points="' + f1(x1 + 29, 2) + "," + f1(ym, 2) + " " + f1(x1 + 22, 2) + "," + f1(ym - 3.6, 2) + " " + f1(x1 + 22, 2) + "," + f1(ym + 3.6, 2) + '" fill="' + TEAL + '"/>';
    s += '<path d="M' + f1(x0 - 27, 2) + "," + f1(ym + 5, 2) + " C" + f1(x0 - 30, 2) + "," + f1(ym + 30, 2) + " " + f1(x1 + 30, 2) + "," + f1(ym + 30, 2) + " " + f1(x1 + 27, 2) + "," + f1(ym + 5, 2) + '" fill="none" stroke="' + TEAL + '" stroke-width="1.1" stroke-dasharray="3 3"/>';
    s += txt((x0 + x1) / 2, ym + 27, "wrap-around", { size: 8.5, anchor: "middle", fill: TEAL });
  }

  const dy = yBot + 14;
  s += '<line x1="' + f1(x0, 2) + '" y1="' + dy + '" x2="' + f1(x1, 2) + '" y2="' + dy + '" stroke="' + AXIS + '"/>';
  s += '<line x1="' + f1(x0, 2) + '" y1="' + (dy - 4) + '" x2="' + f1(x0, 2) + '" y2="' + (dy + 4) + '" stroke="' + AXIS + '"/><line x1="' + f1(x1, 2) + '" y1="' + (dy - 4) + '" x2="' + f1(x1, 2) + '" y2="' + (dy + 4) + '" stroke="' + AXIS + '"/>';
  s += txt((x0 + x1) / 2, dy + 15, (cyl ? "⌀ " : "Lx ") + f1(Lx, 1) + " mm", { size: 10, anchor: "middle", fill: MUTE });
  const dx = x0 - 16;
  s += '<line x1="' + dx + '" y1="' + f1(yTop, 2) + '" x2="' + dx + '" y2="' + f1(yBot, 2) + '" stroke="' + AXIS + '"/>';
  s += '<line x1="' + (dx - 4) + '" y1="' + f1(yTop, 2) + '" x2="' + (dx + 4) + '" y2="' + f1(yTop, 2) + '" stroke="' + AXIS + '"/><line x1="' + (dx - 4) + '" y1="' + f1(yBot, 2) + '" x2="' + (dx + 4) + '" y2="' + f1(yBot, 2) + '" stroke="' + AXIS + '"/>';
  s += txt(dx - 7, (yTop + yBot) / 2, "H " + f1(H, 1) + " mm", { size: 10, anchor: "middle", fill: MUTE, rotate: -90 });
  if (!cyl && su.mode !== "2d") s += txt(x1 + 6, yTop - 5, "Ly " + f1(Ly, 1) + " mm", { size: 10, fill: MUTE });

  const latLabel = { fixed: "fixed walls", periodic: "periodic X & Y", periodic_x: "periodic X · solid Y", open: "open sides" }[lat] || lat;
  const sum = n + " grains · " + rel + " · " + latLabel + (su.mode === "2d" ? " · 2D" : "");
  s += pillRight(PW - 16, 10, sum, { bg: "#f1f1ee", fill: "#3a3a3f" });
  return s;
}

const DRAW = [drawGSD, drawMinerals, drawFluid, drawBox];

function panelAt(cfg, idx, x, y) {
  return '<g transform="translate(' + x + " " + y + ')">' + DRAW[idx](cfg) + "</g>";
}

/** Inner SVG markup for on-screen display (no header). */
export function buildPreviewInner(cfg) {
  const W = M * 2 + PW * 2 + GAP, Hh = M * 2 + PH * 2 + GAP;
  let s = "";
  [0, 1, 2, 3].forEach((i) => { s += panelAt(cfg, i, M + (i % 2) * (PW + GAP), M + Math.floor(i / 2) * (PH + GAP)); });
  return { markup: s, w: W, h: Hh };
}

/** Standalone export SVG document for a scope. */
export function buildExportSvg(cfg, scope = "all", meta = {}) {
  const sc = SCOPES[scope] || SCOPES.all;
  const title = meta.title || "pySedPack · Model Input Preview";
  let body = "", W, Hh;
  if (sc.panels.length === 4) {
    const inner = buildPreviewInner(cfg);
    W = inner.w; Hh = inner.h + HEAD;
    body = '<g transform="translate(0 ' + HEAD + ')">' + inner.markup + "</g>";
  } else {
    W = PW + M * 2; Hh = PH + M * 2 + HEAD;
    body = panelAt(cfg, sc.panels[0], M, M + HEAD);
  }
  const sub = sc.panels.length === 4 ? "" : " · " + PANEL_TITLES[sc.panels[0]];
  const svg = '<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="' + W + '" height="' + Hh + '" viewBox="0 0 ' + W + " " + Hh + '" font-family="' + FONT + '">' +
    '<rect width="' + W + '" height="' + Hh + '" fill="#ffffff"/>' +
    txt(M + 6, 24, esc(title + sub), { size: 14, weight: 700 }) +
    (meta.right ? txt(W - M - 6, 24, esc(meta.right), { size: 11, anchor: "end", fill: MUTE }) : "") +
    body + "</svg>";
  return { svg, w: W, h: Hh };
}

// ---------- PNG helpers ----------
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Insert or replace the pHYs chunk so the PNG reports the given DPI. */
export async function setPngDpi(blob, dpi = 300) {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  const ppm = Math.round(dpi / 0.0254);
  const chunk = new Uint8Array(21);
  const dv = new DataView(chunk.buffer);
  dv.setUint32(0, 9);
  chunk.set([0x70, 0x48, 0x59, 0x73], 4);
  dv.setUint32(8, ppm);
  dv.setUint32(12, ppm);
  chunk[16] = 1;
  dv.setUint32(17, crc32(chunk.subarray(4, 17)));
  let pos = 8, ihdrEnd = -1, physStart = -1, physEnd = -1;
  while (pos + 8 <= bytes.length) {
    const len = new DataView(bytes.buffer, bytes.byteOffset + pos).getUint32(0);
    const type = String.fromCharCode(...bytes.subarray(pos + 4, pos + 8));
    if (type === "IHDR") ihdrEnd = pos + 12 + len;
    if (type === "pHYs") { physStart = pos; physEnd = pos + 12 + len; }
    pos += 12 + len;
    if (type === "IEND") break;
  }
  let out;
  if (physStart >= 0) {
    out = new Uint8Array(bytes.length - (physEnd - physStart) + 21);
    out.set(bytes.subarray(0, physStart), 0);
    out.set(chunk, physStart);
    out.set(bytes.subarray(physEnd), physStart + 21);
  } else {
    out = new Uint8Array(bytes.length + 21);
    out.set(bytes.subarray(0, ihdrEnd), 0);
    out.set(chunk, ihdrEnd);
    out.set(bytes.subarray(ihdrEnd), ihdrEnd + 21);
  }
  return new Blob([out], { type: "image/png" });
}

export async function svgToPngBlob(svgText, w, h, targetWidth, dpi = 300) {
  const scale = targetWidth / w;
  const img = new Image();
  const url = URL.createObjectURL(new Blob([svgText], { type: "image/svg+xml;charset=utf-8" }));
  try {
    await new Promise((res, rej) => { img.onload = res; img.onerror = () => rej(new Error("SVG rasterize failed")); img.src = url; });
    const cv = document.createElement("canvas");
    cv.width = Math.round(w * scale);
    cv.height = Math.round(h * scale);
    const ctx = cv.getContext("2d");
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cv.width, cv.height);
    ctx.drawImage(img, 0, 0, cv.width, cv.height);
    const blob = await new Promise((res) => cv.toBlob(res, "image/png"));
    return await setPngDpi(blob, dpi);
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function downloadBlob(blob, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1500);
}
