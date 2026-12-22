// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// Main controller for the 5-tab pySedPack local browser app.

import { TimelineEditor } from "./timeline.js";
import { VisualPlayer } from "./viewer3d.js";
import { buildPreviewInner, buildExportSvg, svgToPngBlob, downloadBlob } from "./input_preview.js";

const $ = (id) => document.getElementById(id);

const STEPS = [
  { id: "setup",    title: "Setup",                  view: "viewSetup" },
  { id: "grains",   title: "Grains & Fluid",         view: "viewGrains" },
  { id: "simulate", title: "Simulate",               view: "viewTimeline" },
  { id: "analysis", title: "Thin Section & Poro-Perm", view: "viewAnalysis" },
  { id: "visual",   title: "Visual",                 view: "viewVisual" },
];

const HELP_ITEMS = {
  ductile: [
    "none: rigid elastic-frictional grain",
    "contact: Thornton-Ning contact plasticity above yield stress",
    "bonded: deformable multi-sphere bonded cluster (mica / soft lithic)",
  ],
  distribution: [
    "random: mixed uniformly across height",
    "fining upward: coarse grains at bottom, fine at top",
    "coarsening upward: fine grains at bottom, coarse at top",
    "layered: stratigraphic bands by grain population",
  ],
  release: [
    "batch: all grains placed in box at t = 0",
    "continuous: gradual top-of-box release over Settling window",
  ],
  fluid: [
    "One-way coupling: Ferguson-Church drag + Di Felice hindered settling",
    "Flow profile applies horizontal current along +X during the Flow track",
  ],
  timeline: [
    "Drag clip body to shift start time; drag edges to resize duration",
    "Toggle tracks ON (✓) or OFF (◌); Settling is always active",
    "Continuous release must end before Compaction starts",
  ],
  pnm: [
    "Extracts 3D pore network (PoreSpy SNOW2) and solves Stokes flow (OpenPNM)",
    "Optional add-on: install separately with pip install porespy openpnm",
  ],
};

let ST = null;
let curStep = 0;
let selectedTrack = "settling";
let busy = false;
let activeJobId = null;
let sliceAxis = "y";
let sliceFrac = 0.5;
let sliceThicknessMm = 0.03;
let lastExportResult = null;
let _configQueue = Promise.resolve();
const exportOpts = {
  resolution: "720p",
  fps: 15,
  pacing: "realtime",
  output_mode: "combined",
  layout: "3d_2d_plots",
  parts: ["3d", "2d", "plots"],
  camera_preset: "current",
  azim: -62,
  elev: 24,
  turntable_deg: 0,
  theme: "light",
  color_by: "species",
  show_flow_arrows: true,
  show_vibration_cues: true,
  show_bounding_box: true,
  show_scale_bar: true,
  show_time_badge: true,
  show_slice_line: true,
  slice_thickness_mm: 0.03,
};

function toast(msg, err = false) {
  const d = document.createElement("div");
  d.textContent = msg;
  if (err) d.className = "e";
  $("toast").appendChild(d);
  setTimeout(() => d.remove(), err ? 6500 : 3200);
}

async function api(method, url, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(url, opts);
  const isJson = (res.headers.get("content-type") || "").includes("json");
  const data = isJson ? await res.json() : null;
  if (!res.ok) {
    const msg = (data && data.detail) || `HTTP ${res.status}`;
    toast(msg, true);
    throw new Error(msg);
  }
  return data;
}

function setProgress(job) {
  const bar = $("progBar");
  const txt = $("progTxt");
  const cancelBtn = $("cancelJobBtn");
  if (!job) {
    bar.classList.remove("on", "err");
    txt.textContent = "";
    txt.classList.remove("err");
    cancelBtn.hidden = true;
    return;
  }
  bar.classList.add("on");
  bar.classList.toggle("err", job.state === "error");
  txt.classList.toggle("err", job.state === "error");
  const pct = Math.round((100 * Math.min(job.n, job.N)) / Math.max(1, job.N));
  bar.firstElementChild.style.width = pct + "%";
  if (job.state === "running") {
    txt.textContent = `Stage ${job.stage_k}/${job.stage_K} · ${job.n} / ${job.N} (${pct}%)` + (job.message ? ` · ${job.message}` : "");
    cancelBtn.hidden = false;
  } else if (job.state === "cancelled") {
    txt.textContent = "✕ Cancelled";
    cancelBtn.hidden = true;
  } else if (job.state === "error") {
    txt.textContent = "✕ " + (job.error || "Failed");
    cancelBtn.hidden = true;
  } else {
    txt.textContent = `✓ Stage ${job.stage_K}/${job.stage_K} · 100% · ${job.seconds} s`;
    cancelBtn.hidden = true;
  }
}

function setBusy(on) {
  busy = on;
  document.body.style.cursor = on ? "progress" : "";
  $("mainBtn").disabled = on;
  $("undoBtn").disabled = on || !ST?.undo?.length;
  $("redoBtn").disabled = on || !ST?.redo?.length;
  $("resetBtn").disabled = on;
  renderRail();
}

async function runJob(url, body) {
  setBusy(true);
  try {
    const start = await api("POST", url, body || {});
    let job = start.job;
    activeJobId = job.id;
    setProgress(job);
    while (job.state === "running") {
      await new Promise((r) => setTimeout(r, 120));
      job = await api("GET", "/api/jobs/" + job.id);
      setProgress(job);
    }
    activeJobId = null;
    if (job.state === "cancelled") {
      toast("Job cancelled");
      setTimeout(() => setProgress(null), 2500);
      return null;
    }
    if (job.state === "error") {
      toast(job.error || "Job failed", true);
      return null;
    }
    setTimeout(() => setProgress(null), 3500);
    return job.result;
  } finally {
    activeJobId = null;
    setBusy(false);
  }
}

function pushConfig(label) {
  const payload = { ...structuredClone(ST.config), _undo_label: label };
  const task = _configQueue.then(async () => {
    ST = await api("POST", "/api/config", payload);
    updateTopBar();
    if (curStep === 2 && !tlEditor.drag) {
      tlEditor.setData(ST.config.timeline, selectedTrack);
    }
    return ST;
  });
  _configQueue = task.catch(() => {});
  return task;
}

// Timeline & 3D Player instances
const tlEditor = new TimelineEditor({
  rulerEl: $("tlRuler"),
  lanesEl: $("tlLanes"),
  tipEl: $("tlDragTip"),
  durationEl: $("tlDurationReadout"),
  validEl: $("tlValidStatus"),
  snapChk: $("tlSnapChk"),
  zoomLabel: $("tlZoomLabel"),
  onSelect: (key) => {
    selectedTrack = key;
    if (curStep === 2) renderSidePanel();
  },
  onCommit: async (label, snapshot) => {
    if (snapshot) {
      ST.config.timeline = structuredClone(snapshot);
    }
    await pushConfig(label);
    if (curStep === 2 && !tlEditor.drag) {
      renderSidePanel();
    }
  },
});

const player = new VisualPlayer({
  stage: $("visStage"),
  canvas3d: $("visCanvas3d"),
  canvas2dFull: $("visCanvas2dFull"),
  emptyEl: $("visEmpty"),
  stageBadge: $("visStageBadge"),
  timeReadout: $("visTimeReadout"),
  slider: $("pbSlider"),
  trackBands: $("pbTrackBands"),
  pbReadout: $("pbReadout"),
  playBtn: $("pbPlayBtn"),
  stepBack: $("pbStepBack"),
  stepFwd: $("pbStepFwd"),
  speedSel: $("pbSpeed"),
  resetCam: $("visResetCam"),
  isoCam: $("visIsoCam"),
  frontCam: $("visFrontCam"),
  topCam: $("visTopCam"),
  top: $("visTop"),
  midCol: $("visMidCol"),
  miniSlicePanel: $("miniSlicePanel"),
  miniCurvesPanel: $("miniCurvesPanel"),
  miniSlice: $("visMiniSlice"),
  miniSliceTitle: $("miniSliceTitle"),
  miniSliceLabel: $("miniSliceLabel"),
  miniHoriz: $("visMiniHoriz"),
  miniHorizLabel: $("miniHorizLabel"),
  miniCurves: $("visMiniCurves"),
});

function hasRun() {
  return Boolean(ST?.run);
}

function renderRail() {
  const ol = $("steps");
  ol.innerHTML = "";
  STEPS.forEach((s, i) => {
    const locked = (i >= 3 && !hasRun()) || (busy && i !== curStep);
    const done = (i < curStep) || (i === 2 && hasRun());
    const li = document.createElement("li");
    li.className = (i === curStep ? "cur " : "") + (done ? "done " : "") + (locked ? "locked" : "");
    li.innerHTML = `<span class="n">${done && i !== curStep ? "✓" : i + 1}</span><span>${s.title}</span>`;
    li.onclick = () => {
      if (!locked && !busy) goStep(i);
    };
    ol.appendChild(li);
  });
}

function updateTopBar() {
  $("docLabel").textContent = ST.doc_label || "pySedPack";
  const u = ST.undo || [];
  const r = ST.redo || [];
  $("undoBtn").disabled = busy || !u.length;
  $("undoBtn").title = u.length ? `Undo: ${u[u.length - 1]} (Z)` : "Nothing to undo";
  $("redoBtn").disabled = busy || !r.length;
  $("redoBtn").title = r.length ? `Redo: ${r[r.length - 1]} (Y)` : "Nothing to redo";
}

function goStep(idx) {
  const expModal = $("exportModal");
  if (expModal && idx !== 4) expModal.hidden = true;
  curStep = idx;
  document.body.classList.toggle("welcome-mode", idx === 0);
  STEPS.forEach((s, i) => {
    $(s.view).hidden = i !== idx;
  });
  renderRail();
  renderCurrentView();
  renderSidePanel();
}

function renderCurrentView() {
  if (!ST) return;
  if (curStep === 0) renderSetupView();
  else if (curStep === 1) renderGrainsView();
  else if (curStep === 2) {
    tlEditor.setData(ST.config.timeline, selectedTrack);
  } else if (curStep === 3) renderAnalysisView();
  else if (curStep === 4) {
    player.resize();
    if (hasRun() && !player.meta) player.loadFromServer();
  }
}

/* ---------- Tab 1: Setup (minimalist entrance) ---------- */
let loadedProjectInfo = null;

function renderSetupView() {
  const gpu = ST.capabilities?.gpu;
  $("gpuStatus").textContent = gpu && gpu.available ? `● GPU: ${gpu.name || "wgpu"}` : "● CPU Rayon backend";
  const box = $("loadedProject");
  if (loadedProjectInfo && hasRun()) {
    box.hidden = false;
    $("loadedProjectText").textContent = `Loaded ${loadedProjectInfo.name} · ${ST.run.n_frames} frames`;
  } else {
    box.hidden = true;
  }
  $("helpBar").textContent = "Start a new simulation or open a saved project.";
}

/* ---------- Tab 2: Grains & Fluid ---------- */
function renderPresetStrip() {
  const host = $("presetButtons");
  host.innerHTML = "";
  const cur = ST.config.preset_id;
  for (const p of ST.presets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.preset = p.id;
    btn.className = cur === p.id ? "on" : "";
    btn.textContent = p.name;
    btn.title = p.subtitle || p.name;
    btn.onclick = async () => {
      if (busy) return;
      ST = await api("POST", "/api/preset/" + p.id);
      player.meta = null;
      loadedProjectInfo = null;
      updateTopBar();
      renderRail();
      renderGrainsView();
      renderSidePanel();
    };
    host.appendChild(btn);
  }
}

function renderGrainsView() {
  renderPresetStrip();
  const tb = $("grainsTbody");
  tb.innerHTML = "";
  const grains = ST.config.grains;
  grains.forEach((g, idx) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><input type="text" data-k="name" value="${g.name}"></td>
      <td><input type="number" step="0.05" min="0.05" max="1" data-k="fraction" value="${g.fraction}"></td>
      <td><input type="number" step="10" min="10" max="5000" data-k="d50_um" value="${g.d50_um}"></td>
      <td><input type="number" step="0.05" min="0" max="2" data-k="sorting_phi" value="${g.sorting_phi}"></td>
      <td><select data-k="shape">
        ${["polyhedron","sphere","ellipsoid","platy","angular"].map((s) => `<option value="${s}" ${g.shape===s?"selected":""}>${s}</option>`).join("")}
      </select></td>
      <td><select data-k="habit" ${g.shape==="polyhedron"?"":"disabled"}>
        ${g.shape==="polyhedron"
          ? ["subrounded","subangular","angular","rounded","blocky","platy"].map((h) => `<option value="${h}" ${(g.habit||"subrounded")===h?"selected":""}>${h}</option>`).join("")
          : `<option value="">—</option>`}
      </select></td>
      <td><select data-k="ductile_mode">
        ${["none","contact","bonded"].map((m) => `<option value="${m}" ${g.ductile_mode===m?"selected":""}>${m}</option>`).join("")}
      </select></td>
      <td><input type="number" step="1" min="0" placeholder="—" data-k="yield_mpa" value="${g.yield_mpa ?? ""}" ${(g.ductile_mode==="none" && !g.deform_bend && !g.deform_flatten)?"disabled":""}></td>
      <td style="text-align:center"><input type="checkbox" data-k="deform_bend" title="Hinged bending (continuous bent sheet)" ${g.deform_bend?"checked":""}></td>
      <td style="text-align:center"><input type="checkbox" data-k="deform_flatten" title="Contact-imprinted vertex flattening" ${g.deform_flatten?"checked":""}></td>
      <td><button type="button" class="icon-btn" title="Remove" ${grains.length<=1?"disabled":""}>✕</button></td>
    `;
    tr.querySelectorAll("input,select").forEach((inp) => {
      inp.onchange = async () => {
        const k = inp.dataset.k;
        let v = inp.type === "checkbox" ? inp.checked : inp.value;
        if (["fraction","d50_um","sorting_phi"].includes(k)) v = parseFloat(v);
        if (k === "yield_mpa") v = v === "" ? null : parseFloat(v);
        grains[idx][k] = v;
        if (k === "shape" && v === "polyhedron" && !grains[idx].habit) grains[idx].habit = "subrounded";
        if (k === "habit" && v === "platy" && !grains[idx].aspect_ratio) grains[idx].aspect_ratio = 5.5;
        if ((k === "ductile_mode" && v !== "none" || k === "deform_bend" && v || k === "deform_flatten" && v) && !grains[idx].yield_mpa) grains[idx].yield_mpa = 9.0;
        await pushConfig(`Edit grain ${g.name}`);
        renderGrainsView();
      };
    });
    tr.querySelector(".icon-btn").onclick = async () => {
      grains.splice(idx, 1);
      await pushConfig("Remove grain population");
      renderGrainsView();
    };
    tb.appendChild(tr);
  });

  const fl = ST.config.fluid;
  const st = ST.config.timeline.settling;
  const fracSum = grains.reduce((a, b) => a + Number(b.fraction || 0), 0);
  $("grainsFluidSummary").innerHTML = `
    <div class="sum-card"><b>Populations</b><div>${grains.length} group(s) · sum = ${fracSum.toFixed(2)}</div></div>
    <div class="sum-card"><b>Distribution</b><div>${st.distribution_mode.replace("_"," ")} · ${st.release_mode}</div></div>
    <div class="sum-card"><b>Ambient Fluid</b><div>${fl.preset} · ${fl.flow} (${Number(fl.velocity_m_s).toFixed(2)} m/s)</div></div>
  `;
  $("helpBar").textContent = "Edit grain populations in the table and fluid/deposition settings on the right.";
  renderInputPreview();
}


/* ---------- Tab 2: Model Input Preview (client-side SVG) ---------- */
let mipLastCfg = null;

// Merge live (not yet committed) DOM values so the preview follows typing instantly.
function liveInputConfig() {
  const cfg = structuredClone(ST.config);
  const rows = document.querySelectorAll("#grainsTbody tr");
  rows.forEach((tr, idx) => {
    const g = cfg.grains[idx];
    if (!g) return;
    tr.querySelectorAll("input[data-k],select[data-k]").forEach((inp) => {
      const k = inp.dataset.k;
      if (inp.type === "checkbox") g[k] = inp.checked;
      else if (["fraction", "d50_um", "sorting_phi"].includes(k)) {
        const v = parseFloat(inp.value);
        if (Number.isFinite(v)) g[k] = v;
      } else if (k === "yield_mpa") g[k] = inp.value === "" ? null : parseFloat(inp.value);
      else g[k] = inp.value;
    });
  });
  const val = (id) => { const el = document.getElementById(id); return el ? el.value : undefined; };
  const fl = cfg.fluid;
  if (document.getElementById("fPreset")) {
    fl.preset = val("fPreset");
    fl.enabled = fl.preset !== "vacuum";
    if (val("fFlow") !== undefined) fl.flow = val("fFlow");
    const v = parseFloat(val("fVel"));
    if (Number.isFinite(v)) fl.velocity_m_s = Math.max(0, v);
    const t = parseFloat(val("fTemp"));
    if (Number.isFinite(t)) fl.temperature_c = t;
    if (val("gDist") !== undefined) cfg.timeline.settling.distribution_mode = val("gDist");
  }
  return cfg;
}

function renderInputPreview(live = false) {
  const svg = $("mipSvg");
  if (!svg || !ST) return;
  const cfg = live ? liveInputConfig() : ST.config;
  mipLastCfg = cfg;
  const inner = buildPreviewInner(cfg);
  svg.setAttribute("viewBox", `0 0 ${inner.w} ${inner.h}`);
  svg.innerHTML = inner.markup;
}

const mipLiveHandler = (e) => {
  if (curStep !== 1 || !ST) return;
  const t = e.target;
  if (!(t instanceof Element)) return;
  if (t.closest("#grainsTbody") || t.closest("#stepBody")) renderInputPreview(true);
};
document.addEventListener("input", mipLiveHandler);
document.addEventListener("change", mipLiveHandler);

function mipExportMeta() {
  const label = (ST?.doc_label || "").replace(/^Preset:\s*/, "");
  return { title: "pySedPack · Model Input Preview", right: label };
}

$("mipSvgBtn").onclick = () => {
  if (!ST) return;
  const scope = $("mipScope").value;
  const cfg = mipLastCfg || ST.config;
  const out = buildExportSvg(cfg, scope, mipExportMeta());
  downloadBlob(new Blob([out.svg], { type: "image/svg+xml;charset=utf-8" }), `pysedpack_input_preview_${scope}.svg`);
};

$("mipPngBtn").onclick = async () => {
  if (!ST) return;
  const scope = $("mipScope").value;
  const cfg = mipLastCfg || ST.config;
  const out = buildExportSvg(cfg, scope, mipExportMeta());
  try {
    const blob = await svgToPngBlob(out.svg, out.w, out.h, scope === "all" ? 2880 : 1608, 300);
    downloadBlob(blob, `pysedpack_input_preview_${scope}.png`);
  } catch (err) {
    toast("PNG export failed: " + err.message, true);
  }
};

/* ---------- Tab 4: Thin Section & Poro-Perm ---------- */
function renderAnalysisView() {
  const ready = hasRun();
  $("analysisEmpty").hidden = ready;
  $("analysisContent").hidden = !ready;
  if (!ready) return;

  const pp = ST.poroperm;
  const mHost = $("poroMetrics");
  if (pp) {
    const pnmText = pp.k_pnm_md ? `${pp.k_pnm_md[2]} mD` : "—";
    mHost.innerHTML = `
      <div class="metric-box"><b>${(pp.porosity * 100).toFixed(1)}%</b><span>Porosity (&phi;)</span></div>
      <div class="metric-box"><b>${pp.k_kozeny_carman_md != null ? pp.k_kozeny_carman_md.toFixed(1) + " mD" : "2D"}</b><span>Kozeny-Carman k</span></div>
      <div class="metric-box"><b>${pp.k_berg_md != null ? pp.k_berg_md.toFixed(1) + " mD" : "—"}</b><span>Berg k</span></div>
      <div class="metric-box"><b>${pp.k_rumpf_gupte_md != null ? pp.k_rumpf_gupte_md.toFixed(1) + " mD" : pnmText}</b><span>Rumpf-Gupte k</span></div>
    `;
  } else {
    mHost.innerHTML = "";
  }

  const mplOk = ST.capabilities?.matplotlib?.ok;
  const ts = Date.now();
  if (mplOk) {
    $("thinMeta").textContent = `axis = ${sliceAxis}, pos = ${Math.round(sliceFrac * 100)}%`;
    $("thinSectionImg").src = `/api/thin-section.png?axis=${sliceAxis}&pos_frac=${sliceFrac}&thickness_mm=${sliceThicknessMm}&t=${ts}`;
    $("thinSectionImg").hidden = false;
    if (ST.run.has_compaction) {
      $("compMeta").textContent = "vs Paxton (2002)";
      $("compCurveImg").src = `/api/compaction-curve.png?t=${ts}`;
      $("compCurveImg").hidden = false;
    } else {
      $("compMeta").textContent = "Compaction track OFF";
      $("compCurveImg").hidden = true;
    }
  } else {
    $("thinSectionHost").innerHTML = '<div class="disabled-feature hint">Needs: <code>pip install matplotlib</code></div>';
    $("compCurveHost").innerHTML = '<div class="disabled-feature hint">Needs: <code>pip install matplotlib</code></div>';
  }
  $("helpBar").textContent = "Inspect thin section, poro-perm estimates, and export files from the right panel.";
}

/* Container & solver controls (shown at the top of the Tab 2 side panel) */
function setupControlsHtml() {
  const s = ST.config.setup;
  return `
      <h3>Container</h3>
      <div class="row"><label>Shape</label><select id="sShape"><option value="box" ${s.container_shape==="box"?"selected":""}>Box</option><option value="cylinder" ${s.container_shape==="cylinder"?"selected":""}>Cylinder</option></select></div>
      <div class="row"><label>Dimension</label><select id="sMode"><option value="3d" ${s.mode==="3d"?"selected":""}>3D</option><option value="2d" ${s.mode==="2d"?"selected":""}>2D</option></select></div>
      ${s.container_shape==="cylinder"
        ? `<div class="row"><label>Radius (mm)</label><input id="sRad" type="number" step="0.1" min="0.5" value="${s.radius_mm}"></div>`
        : `<div class="row"><label>Width (mm)</label><input id="sW" type="number" step="0.1" min="0.5" value="${s.width_mm}"></div>
           <div class="row"><label>Depth (mm)</label><input id="sD" type="number" step="0.1" min="0.5" value="${s.depth_mm}"></div>`
      }
      <div class="row"><label>Height (mm)</label><input id="sH" type="number" step="0.2" min="1" value="${s.height_mm}"></div>
      <div class="row"><label>Lateral walls</label><select id="sLat">${[["fixed","Fixed walls"],["periodic","Periodic (X & Y)"],["periodic_x","Channel (Periodic X, Solid Y banks)"],["open","Open"]].map(([v,lbl])=>`<option value="${v}" ${s.lateral===v?"selected":""}>${lbl}</option>`).join("")}</select></div>
      <h3>Solver</h3>
      <div class="row"><label>Grains</label><input id="sN" type="number" step="20" min="20" max="5000" value="${s.n_grains}"></div>
      <div class="row"><label>Seed</label><input id="sSeed" type="number" step="1" value="${s.seed}"></div>
      <div class="row"><label>Backend</label><select id="sBack">${["auto","gpu","cpu"].map((b)=>`<option value="${b}" ${s.backend===b?"selected":""}>${b}</option>`).join("")}</select></div>
      <div class="row"><label>Precision</label><select id="sPrec">${["f32","f64"].map((p)=>`<option value="${p}" ${s.precision===p?"selected":""}>${p}</option>`).join("")}</select></div>
  `;
}

function bindSetupControls() {
  const s = ST.config.setup;
  const bind = (id, key, num = false) => {
    const el = $(id);
    if (!el) return;
    el.onchange = async () => {
      s[key] = num ? Number(el.value) : el.value;
      await pushConfig(`Set ${key}`);
      renderSidePanel();
      if (curStep === 1) renderGrainsView();
    };
  };
  bind("sShape", "container_shape");
  bind("sMode", "mode");
  bind("sW", "width_mm", true);
  bind("sD", "depth_mm", true);
  bind("sRad", "radius_mm", true);
  bind("sH", "height_mm", true);
  bind("sLat", "lateral");
  bind("sN", "n_grains", true);
  bind("sSeed", "seed", true);
  bind("sBack", "backend");
  bind("sPrec", "precision");
}

/* ---------- Right Side Panel (Single Primary CTA at Top) ---------- */
function renderSidePanel() {
  if (!ST) return;
  const titleEl = $("stepTitle");
  const mainBtn = $("mainBtn");
  const body = $("stepBody");
  body.innerHTML = "";

  if (curStep === 0) {
    titleEl.textContent = "1 · Setup";
  } else if (curStep === 1) {
    const fl = ST.config.fluid;
    const st = ST.config.timeline.settling;
    titleEl.textContent = "2 · Grains & Fluid";
    mainBtn.textContent = "Continue to Simulate";
    mainBtn.onclick = () => goStep(2);
    body.innerHTML = setupControlsHtml() + `
      <h3>Deposition Distribution</h3>
      <div class="row"><label>Grading <button type="button" class="qbtn" data-help="distribution">?</button></label>
        <select id="gDist">
          <option value="random" ${st.distribution_mode==="random"?"selected":""}>Random</option>
          <option value="fining_upward" ${st.distribution_mode==="fining_upward"?"selected":""}>Fining upward</option>
          <option value="coarsening_upward" ${st.distribution_mode==="coarsening_upward"?"selected":""}>Coarsening upward</option>
          <option value="layered" ${st.distribution_mode==="layered"?"selected":""}>Layered</option>
        </select>
      </div>
      <h3>Ambient Fluid <button type="button" class="qbtn" data-help="fluid">?</button></h3>
      <div class="row"><label>Medium</label>
        <select id="fPreset">${["water","air","vacuum"].map((m)=>`<option value="${m}" ${fl.preset===m?"selected":""}>${m}</option>`).join("")}</select>
      </div>
      <div class="row"><label>Flow profile</label>
        <select id="fFlow" ${fl.preset==="vacuum"?"disabled":""}>${["still","uniform","shear","log_law"].map((m)=>`<option value="${m}" ${fl.flow===m?"selected":""}>${m}</option>`).join("")}</select>
      </div>
      <div class="row"><label>Velocity (m/s)</label>
        <input id="fVel" type="number" step="0.05" min="0" value="${fl.velocity_m_s}" ${fl.preset==="vacuum"||fl.flow==="still"?"disabled":""}>
      </div>
      <div class="row"><label>Lateral drag</label>
        <select id="fDrag" ${fl.preset==="vacuum"?"disabled":""}>${["open","banks"].map((m)=>`<option value="${m}" ${fl.lateral_drag===m?"selected":""}>${m}</option>`).join("")}</select>
      </div>
      <div class="row"><label>Temp (°C)</label>
        <input id="fTemp" type="number" step="5" min="0" max="200" value="${fl.temperature_c ?? 20}" title="Ambient temperature (20 °C baseline)">
      </div>
    `;
    bindSetupControls();
    $("gDist").onchange = async (e) => {
      st.distribution_mode = e.target.value;
      await pushConfig("Set distribution mode");
      renderGrainsView();
    };
    $("fPreset").onchange = async (e) => {
      fl.preset = e.target.value;
      fl.enabled = fl.preset !== "vacuum";
      if (fl.preset === "water") { fl.density_kg_m3 = 1000; fl.viscosity_pa_s = 0.001002; }
      if (fl.preset === "air") { fl.density_kg_m3 = 1.225; fl.viscosity_pa_s = 1.81e-5; }
      await pushConfig(`Fluid: ${fl.preset}`);
      renderGrainsView();
      renderSidePanel();
    };
    $("fFlow").onchange = async (e) => {
      fl.flow = e.target.value;
      ST.config.timeline.flow.flow = fl.flow;
      ST.config.timeline.flow.enabled = fl.flow !== "still";
      await pushConfig(`Flow: ${fl.flow}`);
      renderGrainsView();
      renderSidePanel();
    };
    $("fTemp").onchange = async (e) => {
      fl.temperature_c = parseFloat(e.target.value);
      if (!Number.isFinite(fl.temperature_c)) fl.temperature_c = 20.0;
      await pushConfig(`Temp: ${fl.temperature_c} °C`);
      renderGrainsView();
    };
    $("fVel").onchange = async (e) => {
      fl.velocity_m_s = Math.max(0, Number(e.target.value));
      ST.config.timeline.flow.velocity_m_s = fl.velocity_m_s;
      await pushConfig("Set flow velocity");
      renderGrainsView();
    };
    $("fDrag").onchange = async (e) => {
      fl.lateral_drag = e.target.value;
      ST.config.timeline.flow.lateral_drag = fl.lateral_drag;
      await pushConfig("Set lateral drag");
    };
  } else if (curStep === 2) {
    const tl = ST.config.timeline;
    const tr = tl[selectedTrack];
    titleEl.textContent = "3 · Simulate";
    mainBtn.textContent = "Run simulation";
    mainBtn.onclick = async () => {
      await pushConfig("Commit timeline");
      const res = await runJob("/api/run", {});
      if (res) {
        ST = res;
        player.meta = null;
        updateTopBar();
        renderRail();
        toast(`Simulation finished (${ST.run.n_frames} frames)`);
        goStep(3);
      }
    };

    let trackFields = "";
    if (selectedTrack === "settling") {
      trackFields = `
        <div class="row"><label>Release <button type="button" class="qbtn" data-help="release">?</button></label>
          <select id="tRelMode">
            <option value="batch" ${tr.release_mode==="batch"?"selected":""}>Batch (t=0)</option>
            <option value="continuous" ${tr.release_mode==="continuous"?"selected":""}>Continuous</option>
          </select>
        </div>
        ${tr.release_mode==="continuous" ? `<div class="row"><label>Rate (gr/s)</label><input id="tRelRate" type="number" step="100" min="50" placeholder="auto" value="${tr.release_rate_per_s ?? ""}"></div>` : ""}
        <div class="row"><label>Rain vel.</label>
          <select id="tRain"><option value="ferguson_church" ${tr.rain_velocity==="ferguson_church"?"selected":""}>Ferguson-Church</option><option value="zero" ${tr.rain_velocity==="zero"?"selected":""}>Zero</option></select>
        </div>
      `;
    } else if (selectedTrack === "flow") {
      trackFields = `
        <div class="row"><label>Profile</label><select id="tFlowType">${["still","uniform","shear","log_law"].map((m)=>`<option value="${m}" ${tr.flow===m?"selected":""}>${m}</option>`).join("")}</select></div>
        <div class="row"><label>Velocity (m/s)</label><input id="tFlowVel" type="number" step="0.05" min="0" value="${tr.velocity_m_s}"></div>
        <div class="row"><label>Lateral drag</label><select id="tFlowDrag">${["open","banks"].map((m)=>`<option value="${m}" ${tr.lateral_drag===m?"selected":""}>${m}</option>`).join("")}</select></div>
      `;
    } else if (selectedTrack === "vibration") {
      trackFields = `
        <div class="row"><label>Amplitude (g)</label><input id="tVibA" type="number" step="0.2" min="0" value="${tr.amplitude_g}"></div>
        <div class="row"><label>Freq. (Hz)</label><input id="tVibF" type="number" step="5" min="5" value="${tr.frequency_hz}"></div>
        <div class="row"><label>Axis</label><select id="tVibAx">${["horizontal","vertical","3d","shear_3d"].map((m)=>`<option value="${m}" ${tr.axis===m?"selected":""}>${m}</option>`).join("")}</select></div>
      `;
    } else if (selectedTrack === "compaction") {
      trackFields = `
        <div class="row"><label>Stress (MPa)</label><input id="tCompS" type="number" step="5" min="0" value="${tr.target_stress_mpa}"></div>
        <div class="row"><label>Angle (&deg;)</label><input id="tCompAng" type="number" step="1" min="0" max="45" value="${tr.platen_angle_deg}"></div>
        <div class="row"><label>Mode</label><select id="tCompMode"><option value="confined" ${tr.mode==="confined"?"selected":""}>confined</option><option value="unconfined" ${tr.mode==="unconfined"?"selected":""}>unconfined</option></select></div>
      `;
    }

    body.innerHTML = `
      <h3>Selected Track: ${selectedTrack}</h3>
      <div class="row"><label>Start (s)</label><input id="tStart" type="number" step="0.01" min="0" value="${tr.t_start}"></div>
      <div class="row"><label>End (s)</label><input id="tEnd" type="number" step="0.01" min="0.02" value="${tr.t_end}"></div>
      ${trackFields}
      <h3>Output Sampling</h3>
      <div class="row"><label>Frames</label><input id="tFrames" type="number" step="6" min="12" max="240" value="${tl.target_frames}"></div>
      <div class="row"><label>Max steps/stage</label><input id="tMaxSteps" type="number" step="500" min="200" max="20000" value="${tl.max_steps_per_stage}"></div>
      <div class="card mute">Total duration: <strong>${tlEditor.getTotalDuration().toFixed(2)} s</strong> &middot; ${tl.target_frames} recorded frames</div>
    `;

    const bindTr = (id, key, num = false, nullable = false) => {
      const el = $(id);
      if (!el) return;
      el.onchange = async () => {
        const curTr = ST.config.timeline[selectedTrack];
        if (nullable && el.value === "") curTr[key] = null;
        else curTr[key] = num ? Number(el.value) : el.value;
        tlEditor.setData(ST.config.timeline, selectedTrack);
        await pushConfig(`Edit ${selectedTrack} ${key}`);
        renderSidePanel();
      };
    };
    bindTr("tStart", "t_start", true);
    bindTr("tEnd", "t_end", true);
    bindTr("tRelMode", "release_mode");
    bindTr("tRelRate", "release_rate_per_s", true, true);
    bindTr("tRain", "rain_velocity");
    bindTr("tFlowType", "flow");
    bindTr("tFlowVel", "velocity_m_s", true);
    bindTr("tFlowDrag", "lateral_drag");
    bindTr("tVibA", "amplitude_g", true);
    bindTr("tVibF", "frequency_hz", true);
    bindTr("tVibAx", "axis");
    bindTr("tCompS", "target_stress_mpa", true);
    bindTr("tCompAng", "platen_angle_deg", true);
    bindTr("tCompMode", "mode");
    $("tFrames").onchange = async (e) => { ST.config.timeline.target_frames = Math.max(12, Number(e.target.value)); await pushConfig("Set frame count"); };
    $("tMaxSteps").onchange = async (e) => { ST.config.timeline.max_steps_per_stage = Math.max(200, Number(e.target.value)); await pushConfig("Set step cap"); };
    $("helpBar").textContent = "Arrange tracks on the timeline, then press Run simulation.";
  } else if (curStep === 3) {
    titleEl.textContent = "4 · Thin Section & Poro-Perm";
    mainBtn.textContent = "Open Visual 3D Player";
    mainBtn.onclick = () => goStep(4);
    const pnmCap = ST.capabilities?.pnm || { ok: false, hint: "pip install porespy openpnm" };
    body.innerHTML = `
      <h3>Thin-Section Slice</h3>
      <div class="row"><label>Slice axis</label><select id="aAxis">${["x","y","z"].map((a)=>`<option value="${a}" ${sliceAxis===a?"selected":""}>${a.toUpperCase()}</option>`).join("")}</select></div>
      <div class="row"><label>Position</label><input id="aPos" type="range" min="0.1" max="0.9" step="0.05" value="${sliceFrac}"><span class="mute">${Math.round(sliceFrac*100)}%</span></div>
      <div class="row"><label>Thickness (mm)</label><input id="aThick" type="number" min="0" max="1" step="0.01" value="${sliceThicknessMm}"></div>
      <h3>Permeability</h3>
      <div class="card ${pnmCap.ok ? "" : "disabled-feature"}">
        <label class="chk"><input type="checkbox" id="aPnm" ${pnmCap.ok ? "" : "disabled"}> Pore Network Model (PNM) <button type="button" class="qbtn" data-help="pnm">?</button></label>
        ${pnmCap.ok ? "" : `<div class="hint">Needs: <code>${pnmCap.hint}</code></div>`}
      </div>
      <button type="button" id="aRecompute" style="width:100%">Recompute Poro-Perm</button>
      <h3>Export Data</h3>
      <div class="row"><button type="button" id="expCsv" style="flex:1">CSV series</button><button type="button" id="expVtp" style="flex:1">.vtp (3D)</button></div>
      <div class="row"><button type="button" id="expSed" style="flex:1">.sedpack</button><button type="button" id="expPng" style="flex:1" ${ST.capabilities?.matplotlib?.ok?"":"disabled"}>Thin-section PNG</button></div>
    `;
    $("aAxis").onchange = (e) => { sliceAxis = e.target.value; renderAnalysisView(); };
    $("aPos").oninput = (e) => { sliceFrac = Number(e.target.value); renderAnalysisView(); renderSidePanel(); };
    $("aThick").onchange = (e) => {
      const v = Number(e.target.value);
      sliceThicknessMm = Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0.03;
      e.target.value = String(sliceThicknessMm);
      exportOpts.slice_thickness_mm = sliceThicknessMm;
      renderAnalysisView();
    };
    $("aRecompute").onclick = async () => {
      const usePnm = Boolean($("aPnm")?.checked);
      ST.poroperm = await api("POST", "/api/poroperm", { use_pnm: usePnm });
      renderAnalysisView();
      toast("Poro-perm updated");
    };
    $("expCsv").onclick = () => triggerDownload("/api/export/csv", "pysedpack_timeseries.csv");
    $("expVtp").onclick = () => triggerDownload("/api/export/vtp", "pysedpack_pack.vtp");
    $("expSed").onclick = () => triggerDownload("/api/export/sedpack", "pysedpack_run.sedpack");
    $("expPng").onclick = () => window.open(`/api/thin-section.png?axis=${sliceAxis}&pos_frac=${sliceFrac}&thickness_mm=${sliceThicknessMm}`, "_blank");
  } else if (curStep === 4) {
    titleEl.textContent = "5 · Visual";
    const canMp4 = Boolean(ST.capabilities?.matplotlib?.ok && ST.capabilities?.ffmpeg?.ok);
    const updateExportCta = () => {
      const sepZip = exportOpts.output_mode === "separate" && exportOpts.parts.length >= 2;
      const lbl = sepZip ? `Export ZIP (${exportOpts.resolution})` : `Export MP4 (${exportOpts.resolution})`;
      mainBtn.textContent = lbl;
      const runNow = $("expRunNowBtn");
      if (runNow) runNow.textContent = lbl;
    };
    updateExportCta();
    mainBtn.disabled = busy || !canMp4 || !hasRun();
    mainBtn.onclick = () => startVideoExport();

    body.innerHTML = `
      ${canMp4 ? "" : `<div class="card disabled-feature"><div class="hint">MP4 export needs <code>pip install matplotlib</code> and <code>ffmpeg</code></div></div>`}
      <div class="exp-quick-row">
        <select id="vQuickRes" title="Export resolution">
          <option value="360p" ${exportOpts.resolution==="360p"?"selected":""}>360p</option>
          <option value="720p" ${exportOpts.resolution==="720p"?"selected":""}>720p</option>
          <option value="1080p" ${exportOpts.resolution==="1080p"?"selected":""}>1080p</option>
        </select>
        <button type="button" id="vExpOptsBtn">Export Options &#9662;</button>
      </div>
      ${lastExportResult ? `<div class="card"><a href="${lastExportResult.url}" download="${lastExportResult.filename}" style="color:var(--accent);font-weight:600">Download ${lastExportResult.filename}</a> <span class="mute">(${Math.round(lastExportResult.bytes / 1024)} KB)</span></div>` : ""}
      <h3>Display</h3>
      <div class="row"><label>View mode</label>
        <select id="vMode">
          <option value="3d" ${player.opts.viewMode==="3d"?"selected":""}>3D only</option>
          <option value="3d_2d" ${player.opts.viewMode==="3d_2d"?"selected":""}>3D + 2D Slice</option>
          <option value="3d_curves" ${player.opts.viewMode==="3d_curves"?"selected":""}>3D + Curves</option>
          <option value="3d_2d_curves" ${player.opts.viewMode==="3d_2d_curves"?"selected":""}>3D + 2D + Curves</option>
          <option value="2d" ${player.opts.viewMode==="2d"?"selected":""}>2D slice</option>
        </select>
      </div>
      <div class="row"><label>Color by</label>
        <select id="vColor">
          <option value="material" ${player.opts.colorBy==="material"?"selected":""}>Material</option>
          <option value="velocity" ${player.opts.colorBy==="velocity"?"selected":""}>Velocity</option>
        </select>
      </div>
      <h3>Slice Plane</h3>
      <div class="row"><label>Axis</label><select id="vAxis">${["x","y","z"].map((a)=>`<option value="${a}" ${player.opts.sliceAxis===a?"selected":""}>${a.toUpperCase()}</option>`).join("")}</select></div>
      <div class="row"><label>Position</label><input id="vSlice" type="range" min="0.05" max="0.95" step="0.05" value="${player.opts.sliceFrac}"></div>
      <h3>Overlays</h3>
      <div class="card" style="display:flex;flex-direction:column;gap:6px">
        <label class="chk"><input type="checkbox" id="ovBox" ${player.opts.showContainer?"checked":""}> Container</label>
        <label class="chk"><input type="checkbox" id="ovPlaten" ${player.opts.showPlaten?"checked":""}> Platen</label>
        <label class="chk"><input type="checkbox" id="ovSlice" ${player.opts.showSlice?"checked":""}> Slice plane</label>
        <label class="chk"><input type="checkbox" id="ovFlow" ${player.opts.showFlow?"checked":""}> Flow profile</label>
        <label class="chk"><input type="checkbox" id="ovVib" ${player.opts.showVibration?"checked":""}> Vibration cues</label>
      </div>
    `;
    $("vQuickRes").onchange = (e) => {
      exportOpts.resolution = e.target.value;
      if ($("expRes")) $("expRes").value = exportOpts.resolution;
      updateExportCta();
    };
    $("vExpOptsBtn").onclick = () => {
      const m = $("exportModal");
      syncExportModalFromState();
      m.hidden = !m.hidden;
    };
    $("vMode").onchange = (e) => player.setOptions({ viewMode: e.target.value });
    $("vColor").onchange = (e) => player.setOptions({ colorBy: e.target.value });
    $("vAxis").onchange = (e) => player.setOptions({ sliceAxis: e.target.value });
    $("vSlice").oninput = (e) => player.setOptions({ sliceFrac: Number(e.target.value) });
    $("ovBox").onchange = (e) => player.setOptions({ showContainer: e.target.checked });
    $("ovPlaten").onchange = (e) => player.setOptions({ showPlaten: e.target.checked });
    $("ovSlice").onchange = (e) => player.setOptions({ showSlice: e.target.checked });
    $("ovFlow").onchange = (e) => player.setOptions({ showFlow: e.target.checked });
    $("ovVib").onchange = (e) => player.setOptions({ showVibration: e.target.checked });
    $("helpBar").textContent = "Drag to rotate, scroll to zoom, right-drag to pan. Export 360p/720p/1080p MP4 from the right panel.";
  }
}

function syncExportModalFromState() {
  $("expRes").value = exportOpts.resolution;
  $("expFps").value = String(exportOpts.fps);
  $("expPacing").value = exportOpts.pacing;
  $("expMode").value = exportOpts.output_mode;
  $("expLayout").value = exportOpts.layout;
  $("expCombinedRow").hidden = exportOpts.output_mode !== "combined";
  $("expSeparateRow").hidden = exportOpts.output_mode !== "separate";
  $("expPart3d").checked = exportOpts.parts.includes("3d");
  $("expPart2d").checked = exportOpts.parts.includes("2d");
  $("expPartPlots").checked = exportOpts.parts.includes("plots");
  $("expCam").value = exportOpts.camera_preset;
  $("expCustomCamRow").hidden = exportOpts.camera_preset !== "custom";
  $("expAzim").value = String(exportOpts.azim);
  $("expElev").value = String(exportOpts.elev);
  $("expTurntable").value = String(exportOpts.turntable_deg);
  $("expTheme").value = exportOpts.theme;
  $("expColor").value = exportOpts.color_by;
  $("expFlowArrows").checked = exportOpts.show_flow_arrows;
  $("expVibCues").checked = exportOpts.show_vibration_cues;
  $("expBbox").checked = exportOpts.show_bounding_box;
  $("expScaleBar").checked = exportOpts.show_scale_bar;
  $("expTimeBadge").checked = exportOpts.show_time_badge;
  $("expSliceLine").checked = exportOpts.show_slice_line;
  if ($("expSliceThick")) $("expSliceThick").value = String(exportOpts.slice_thickness_mm);
}

function readExportModalToState() {
  exportOpts.resolution = $("expRes").value;
  exportOpts.fps = Number($("expFps").value) || 15;
  exportOpts.pacing = $("expPacing").value;
  exportOpts.output_mode = $("expMode").value;
  exportOpts.layout = $("expLayout").value;
  const parts = [];
  if ($("expPart3d").checked) parts.push("3d");
  if ($("expPart2d").checked) parts.push("2d");
  if ($("expPartPlots").checked) parts.push("plots");
  exportOpts.parts = parts;
  exportOpts.camera_preset = $("expCam").value;
  exportOpts.azim = Number($("expAzim").value) || -62;
  exportOpts.elev = Number($("expElev").value) || 24;
  exportOpts.turntable_deg = Number($("expTurntable").value) || 0;
  exportOpts.theme = $("expTheme").value;
  exportOpts.color_by = $("expColor").value;
  exportOpts.show_flow_arrows = $("expFlowArrows").checked;
  exportOpts.show_vibration_cues = $("expVibCues").checked;
  exportOpts.show_bounding_box = $("expBbox").checked;
  exportOpts.show_scale_bar = $("expScaleBar").checked;
  exportOpts.show_time_badge = $("expTimeBadge").checked;
  exportOpts.show_slice_line = $("expSliceLine").checked;
  if ($("expSliceThick")) {
    const tv = Number($("expSliceThick").value);
    exportOpts.slice_thickness_mm = Number.isFinite(tv) ? Math.min(1, Math.max(0, tv)) : 0.03;
    sliceThicknessMm = exportOpts.slice_thickness_mm;
  }
  $("expCombinedRow").hidden = exportOpts.output_mode !== "combined";
  $("expSeparateRow").hidden = exportOpts.output_mode !== "separate";
  $("expCustomCamRow").hidden = exportOpts.camera_preset !== "custom";
  if ($("vQuickRes")) $("vQuickRes").value = exportOpts.resolution;
  if (curStep === 4) {
    const sepZip = exportOpts.output_mode === "separate" && exportOpts.parts.length >= 2;
    const lbl = sepZip ? `Export ZIP (${exportOpts.resolution})` : `Export MP4 (${exportOpts.resolution})`;
    $("mainBtn").textContent = lbl;
    $("expRunNowBtn").textContent = lbl;
  }
}

async function startVideoExport() {
  if (exportOpts.output_mode === "separate" && exportOpts.parts.length === 0) {
    toast("Select at least one part to export", true);
    return;
  }
  $("exportModal").hidden = true;
  const ang = player.getCameraAngles();
  const payload = {
    ...exportOpts,
    azim: exportOpts.camera_preset === "current" ? ang.azim : exportOpts.azim,
    elev: exportOpts.camera_preset === "current" ? ang.elev : exportOpts.elev,
    slice_axis: player.opts.sliceAxis,
    slice_frac: player.opts.sliceFrac,
  };
  const res = await runJob("/api/export-video", payload);
  if (res && res.url) {
    lastExportResult = res;
    toast(`Export ready: ${res.filename} (${Math.round(res.bytes / 1024)} KB)`);
    renderSidePanel();
  }
}

// Wire Export Options modal controls once
for (const id of [
  "expRes", "expFps", "expPacing", "expMode", "expLayout",
  "expPart3d", "expPart2d", "expPartPlots",
  "expCam", "expAzim", "expElev", "expTurntable",
  "expTheme", "expColor", "expFlowArrows", "expVibCues", "expBbox", "expScaleBar", "expTimeBadge", "expSliceLine", "expSliceThick",
]) {
  $(id)?.addEventListener("change", readExportModalToState);
}
// Current-frame publication figure (Concept B renderer) + 5-metric CSV
function figureExportUrl(fmt) {
  const vm = player.opts.viewMode;
  const show2d = vm === "3d_2d" || vm === "3d_2d_curves";
  const showPlots = vm === "3d_curves" || vm === "3d_2d_curves";
  const ang = player.getCameraAngles();
  const q = new URLSearchParams({
    frame_idx: String(player.curFrame || 0),
    format: fmt,
    dpi: "300",
    show_2d: String(show2d),
    show_plots: String(showPlots),
    elev: String(ang.elev),
    azim: String(ang.azim),
    slice_axis: player.opts.sliceAxis,
    slice_frac: String(player.opts.sliceFrac),
    slice_thickness_mm: String(sliceThicknessMm),
  });
  return `/api/export/figure?${q.toString()}`;
}
$("expPngBtn")?.addEventListener("click", () => {
  if (!hasRun()) { toast("Run a simulation first", true); return; }
  const k = String((player.curFrame || 0) + 1).padStart(4, "0");
  triggerDownload(figureExportUrl("png"), `pysedpack_frame_${k}.png`);
});
$("expSvgBtn")?.addEventListener("click", () => {
  if (!hasRun()) { toast("Run a simulation first", true); return; }
  const k = String((player.curFrame || 0) + 1).padStart(4, "0");
  triggerDownload(figureExportUrl("svg"), `pysedpack_frame_${k}.svg`);
});
$("expCsvBtn")?.addEventListener("click", () => {
  if (!hasRun()) { toast("Run a simulation first", true); return; }
  triggerDownload("/api/export/csv", "pysedpack_timeseries.csv");
});

$("expCloseBtn")?.addEventListener("click", () => { $("exportModal").hidden = true; });
$("expDoneBtn")?.addEventListener("click", () => { $("exportModal").hidden = true; });
$("expRunNowBtn")?.addEventListener("click", () => startVideoExport());

async function triggerDownload(url, fallbackName) {
  const res = await fetch(url, { method: "POST" });
  if (!res.ok) { toast("Export failed", true); return; }
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = fallbackName;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}

/* ---------- Global Wiring (Undo / Redo / Reset / Cancel / Help (?) / Quit) ---------- */
$("undoBtn").onclick = async () => {
  if (busy) return;
  const r = await api("POST", "/api/undo");
  ST = r.state;
  updateTopBar();
  renderCurrentView();
  renderSidePanel();
  toast(`Undone: ${r.undone}`);
};

$("redoBtn").onclick = async () => {
  if (busy) return;
  const r = await api("POST", "/api/redo");
  ST = r.state;
  updateTopBar();
  renderCurrentView();
  renderSidePanel();
  toast(`Redone: ${r.redone}`);
};

$("resetBtn").onclick = async () => {
  if (busy) return;
  ST = await api("POST", "/api/reset");
  player.meta = null;
  updateTopBar();
  renderRail();
  renderCurrentView();
  renderSidePanel();
  toast("Reset to preset defaults");
};

$("cancelJobBtn").onclick = async () => {
  if (!activeJobId) return;
  await api("POST", `/api/jobs/${activeJobId}/cancel`);
};

$("quitBtn").onclick = async () => {
  try { await api("POST", "/api/quit"); } catch (_) {}
  document.body.innerHTML = '<div style="padding:40px;font-family:system-ui">pySedPack app stopped. You can close this tab.</div>';
};

$("saveJsonBtn").onclick = () => { window.location.href = "/api/export/config"; };

$("startNewBtn").onclick = () => {
  if (busy) return;
  loadedProjectInfo = null;
  goStep(1);
};
$("loadedEditBtn").onclick = () => goStep(1);
$("loadedThinBtn").onclick = () => goStep(3);
$("loadedVisualBtn").onclick = () => goStep(4);

async function importProjectFile(f, inputEl) {
  if (!f) return;
  const fd = new FormData();
  fd.append("file", f);
  const res = await fetch("/api/import", { method: "POST", body: fd });
  if (inputEl) inputEl.value = "";
  if (!res.ok) {
    let msg = "Import failed";
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    toast(msg, true);
    return;
  }
  ST = await res.json();
  const info = ST.imported || {};
  delete ST.imported;
  player.meta = null;
  updateTopBar();
  if (info.kind === "sedpack" && hasRun()) {
    loadedProjectInfo = { name: f.name };
    goStep(0);
    toast(`Loaded ${f.name}`);
  } else {
    loadedProjectInfo = null;
    goStep(1);
    toast(`Loaded ${f.name}`);
  }
}

$("importFileIn").onchange = (e) => importProjectFile(e.target.files?.[0], e.target);
$("importParamsIn").onchange = (e) => importProjectFile(e.target.files?.[0], e.target);

$("addGrainBtn").onclick = async () => {
  ST.config.grains.push({
    name: `grain_${ST.config.grains.length + 1}`,
    fraction: 0.2,
    d50_um: 200.0,
    sorting_phi: 0.3,
    shape: "sphere",
    density_kg_m3: 2650.0,
    youngs_gpa: 70.0,
    friction: 0.5,
    ductile_mode: "none",
    yield_mpa: null,
  });
  await pushConfig("Add grain population");
  renderGrainsView();
};

$("tlZoomIn").onclick = () => tlEditor.setZoom(tlEditor.zoom + 0.25);
$("tlZoomOut").onclick = () => tlEditor.setZoom(tlEditor.zoom - 0.25);

// Circled (?) itemized help popovers (hover or click)
const helpPop = $("helpPop");
function showHelp(btn) {
  const items = HELP_ITEMS[btn.dataset.help];
  if (!items) return;
  helpPop.innerHTML = "<ul>" + items.map((s) => `<li>${s}</li>`).join("") + "</ul>";
  helpPop.hidden = false;
  const rect = btn.getBoundingClientRect();
  const top = Math.min(window.innerHeight - helpPop.offsetHeight - 10, rect.bottom + 6);
  const left = Math.min(window.innerWidth - helpPop.offsetWidth - 10, Math.max(8, rect.left - 40));
  helpPop.style.top = top + "px";
  helpPop.style.left = left + "px";
}
document.addEventListener("click", (e) => {
  const btn = e.target.closest?.(".qbtn");
  if (btn) { e.stopPropagation(); showHelp(btn); }
  else helpPop.hidden = true;
});
document.addEventListener("mouseover", (e) => {
  const btn = e.target.closest?.(".qbtn");
  if (btn) showHelp(btn);
});
document.addEventListener("mouseout", (e) => {
  if (e.target.closest?.(".qbtn")) helpPop.hidden = true;
});

// Keyboard shortcuts Z / Y for Undo / Redo
window.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if ((e.key === "z" || e.key === "Z") && !e.shiftKey && !$("undoBtn").disabled) {
    e.preventDefault(); $("undoBtn").click();
  } else if ((e.key === "y" || e.key === "Y" || ((e.metaKey || e.ctrlKey) && e.shiftKey && e.key.toLowerCase() === "z")) && !$("redoBtn").disabled) {
    e.preventDefault(); $("redoBtn").click();
  }
});

// Boot
async function boot() {
  ST = await api("GET", "/api/state");
  updateTopBar();
  goStep(0);
}
boot();
