// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// Zero-lag Three.js WebGL InstancedMesh playback engine + live 2D slice + live monitoring curves.

import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

const MAT_PALETTE = [
  0xd9a74a, // quartz gold/sand
  0x5f85a8, // mica / lithic slate-blue
  0xc97b5d, // feldspar terracotta
  0x789c7e, // glauconite / green
  0x9a89b4, // accessory purple
];
const MAT_HEX = ["#d9a74a", "#5f85a8", "#c97b5d", "#789c7e", "#9a89b4"];

function _wrapPos(val, span, periodic) {
  if (!periodic || span <= 0) return val;
  return ((val % span) + span) % span;
}

export class VisualPlayer {
  constructor(dom) {
    this.dom = dom;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.instancedMesh = null;
    this.containerGroup = null;
    this.platenMesh = null;
    this.slicePlaneMesh = null;
    this.flowGroup = null;

    this.meta = null;
    this.nParticles = 0;
    this.nFrames = 0;
    this.stride = 5;
    this.radii = null;
    this.matIds = null;
    this.frameData = null; // single preallocated Float32Array [F * N * 5]

    this.curFrame = 0;
    this.requestedFrame = 0;
    this.frameDirty = false;
    this.playing = false;
    this.speed = 1.0;
    this.lastTickMs = 0;
    this.playAccum = 0;

    this.opts = {
      viewMode: "3d_and_2d", // "3d" | "2d" | "3d_and_2d"
      colorBy: "material",   // "material" | "velocity"
      sliceAxis: "y",
      sliceFrac: 0.5,
      showContainer: true,
      showPlaten: true,
      showSlice: true,
      showFlow: true,
    };

    this._tmpColor = new THREE.Color();
    this._bindControls();
  }

  _bindControls() {
    this.dom.slider.addEventListener("input", () => {
      this.requestedFrame = parseInt(this.dom.slider.value, 10) || 0;
      this.frameDirty = true;
    });
    this.dom.playBtn.onclick = () => this.setPlaying(!this.playing);
    this.dom.stepBack.onclick = () => { this.setPlaying(false); this.seek(this.curFrame - 1); };
    this.dom.stepFwd.onclick = () => { this.setPlaying(false); this.seek(this.curFrame + 1); };
    this.dom.speedSel.onchange = () => { this.speed = parseFloat(this.dom.speedSel.value) || 1.0; };
    this.dom.resetCam.onclick = () => this.setCameraPreset("iso");
    this.dom.isoCam.onclick = () => this.setCameraPreset("iso");
    this.dom.frontCam.onclick = () => this.setCameraPreset("front");
    this.dom.topCam.onclick = () => this.setCameraPreset("top");
  }

  initWebGL() {
    if (this.renderer) {
      this.resize();
      return;
    }
    const cv = this.dom.canvas3d;
    this.renderer = new THREE.WebGLRenderer({ canvas: cv, antialias: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x20242a);

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.05, 500);
    this.controls = new OrbitControls(this.camera, cv);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.85));
    const dl1 = new THREE.DirectionalLight(0xffffff, 1.05);
    dl1.position.set(10, 14, 16);
    this.scene.add(dl1);
    const dl2 = new THREE.DirectionalLight(0xb8d4e8, 0.45);
    dl2.position.set(-10, -8, 6);
    this.scene.add(dl2);

    window.addEventListener("resize", () => this.resize());
    if (typeof ResizeObserver !== "undefined" && !this._ro) {
      this._ro = new ResizeObserver(() => this.resize());
      if (this.dom.stage) this._ro.observe(this.dom.stage);
      if (this.dom.miniSlice?.parentElement) this._ro.observe(this.dom.miniSlice.parentElement);
      if (this.dom.miniCurves?.parentElement) this._ro.observe(this.dom.miniCurves.parentElement);
    }
    this.resize();
    this.renderer.setAnimationLoop((now) => this._loop(now));
  }

  _syncMiniCanvas(cv) {
    if (!cv || !cv.parentElement) return false;
    const w = Math.max(120, Math.floor(cv.parentElement.clientWidth));
    const h = Math.max(80, Math.floor(cv.parentElement.clientHeight));
    if (cv.width !== w || cv.height !== h) {
      cv.width = w;
      cv.height = h;
      return true;
    }
    return false;
  }

  resize() {
    if (this.renderer && this.dom.stage) {
      const w = Math.max(100, this.dom.stage.clientWidth);
      const h = Math.max(100, this.dom.stage.clientHeight);
      this.renderer.setSize(w, h, false);
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
    }
    const c1 = this._syncMiniCanvas(this.dom.miniSlice);
    const c2 = this._syncMiniCanvas(this.dom.miniCurves);
    if ((c1 || c2) && this.meta) {
      this._draw2DSlice(this.curFrame);
      this._drawCurves(this.curFrame);
    }
  }

  setOptions(partial) {
    Object.assign(this.opts, partial);
    if (this.containerGroup) this.containerGroup.visible = this.opts.showContainer;
    if (this.platenMesh) this.platenMesh.visible = this.opts.showPlaten;
    if (this.slicePlaneMesh) this.slicePlaneMesh.visible = this.opts.showSlice;
    this._updateFlowVisibility(this.curFrame);

    const show2dFull = this.opts.viewMode === "2d";
    this.dom.canvas3d.hidden = show2dFull;
    this.dom.canvas2dFull.hidden = !show2dFull;
    this._updateSlicePlaneTransform();
    this._applyColors(this.curFrame);
    this._draw2DSlice(this.curFrame);
  }

  setPlaying(on) {
    this.playing = on && this.nFrames > 1;
    this.dom.playBtn.innerHTML = this.playing ? "&#10074;&#10074;" : "&#9654;";
    this.lastTickMs = performance.now();
  }

  seek(idx) {
    if (this.nFrames <= 0) return;
    const clamped = Math.max(0, Math.min(this.nFrames - 1, idx));
    this.requestedFrame = clamped;
    this.dom.slider.value = String(clamped);
    this.frameDirty = true;
  }

  getCameraAngles() {
    if (!this.camera || !this.controls) return { elev: 24, azim: -62 };
    const off = this.camera.position.clone().sub(this.controls.target);
    const r = Math.max(off.length(), 1e-6);
    const elev = Math.asin(Math.max(-1, Math.min(1, off.y / r))) * (180 / Math.PI);
    const azim = Math.atan2(off.z, off.x) * (180 / Math.PI);
    return { elev: Math.round(elev), azim: Math.round(azim) };
  }

  async loadFromServer() {
    const [metaRes, binRes] = await Promise.all([
      fetch("/api/frames/meta"),
      fetch("/api/frames.bin"),
    ]);
    if (!metaRes.ok || !binRes.ok) {
      this.dom.emptyEl.hidden = false;
      return;
    }
    this.meta = await metaRes.json();
    const buf = await binRes.arrayBuffer();
    this._parseBinary(buf);
    this.dom.emptyEl.hidden = true;
    this.initWebGL();
    this._buildSceneObjects();
    this._buildTrackBands();

    this.dom.slider.min = "0";
    this.dom.slider.max = String(Math.max(0, this.nFrames - 1));
    this.curFrame = 0;
    this.requestedFrame = 0;
    this.dom.slider.value = "0";
    this.setCameraPreset("iso");
    this._applyFrame(0);
  }

  _parseBinary(buf) {
    const dv = new DataView(buf);
    const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
    if (magic !== "SEDP") throw new Error("Invalid binary frame header");
    this.nParticles = dv.getUint32(8, true);
    this.nFrames = dv.getUint32(12, true);
    this.stride = dv.getUint32(16, true);

    let off = 20;
    this.radii = new Float32Array(buf, off, this.nParticles);
    off += this.nParticles * 4;
    this.matIds = new Uint16Array(buf, off, this.nParticles);
    off += this.nParticles * 2;
    const pad = (4 - ((this.nParticles * 2) % 4)) % 4;
    off += pad;
    this.frameData = new Float32Array(buf, off, this.nFrames * this.nParticles * this.stride);
  }

  _buildSceneObjects() {
    for (const obj of [this.instancedMesh, this.containerGroup, this.platenMesh, this.slicePlaneMesh, this.flowGroup]) {
      if (obj) this.scene.remove(obj);
    }

    const c = this.meta.container;
    const W = c.width_mm || 3.0;
    const D = c.depth_mm || 3.0;
    const H = c.height_mm || 5.5;

    // 1. InstancedMesh (single draw call for all particles!)
    const geom = new THREE.SphereGeometry(1, 16, 12);
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.42, metalness: 0.08 });
    this.instancedMesh = new THREE.InstancedMesh(geom, mat, Math.max(1, this.nParticles));
    this.instancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.scene.add(this.instancedMesh);

    // 2. Container wireframe (Three.js Y-up: map sim (x, y, z) -> Three (x - W/2, z, y - D/2))
    this.containerGroup = new THREE.Group();
    const boxGeo = c.shape === "cylinder"
      ? new THREE.CylinderGeometry(c.radius_mm || W / 2, c.radius_mm || W / 2, H, 32, 1, true)
      : new THREE.BoxGeometry(W, H, D);
    const edges = new THREE.EdgesGeometry(boxGeo);
    const wire = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: 0x8ea2b3, transparent: true, opacity: 0.55 }));
    wire.position.set(0, H / 2, 0);
    this.containerGroup.add(wire);

    const floorGeo = new THREE.PlaneGeometry(W, D);
    const floorMat = new THREE.MeshStandardMaterial({ color: 0x2c323b, roughness: 0.9, side: THREE.DoubleSide });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.rotation.x = -Math.PI / 2;
    this.containerGroup.add(floor);
    this.containerGroup.visible = this.opts.showContainer;
    this.scene.add(this.containerGroup);

    // 3. Compaction platen
    const pGeo = new THREE.BoxGeometry(W * 0.98, 0.08, D * 0.98);
    const pMat = new THREE.MeshStandardMaterial({ color: 0x9aa4b0, transparent: true, opacity: 0.55, metalness: 0.35, roughness: 0.4 });
    this.platenMesh = new THREE.Mesh(pGeo, pMat);
    this.platenMesh.visible = false;
    this.scene.add(this.platenMesh);

    // 4. Slice plane indicator
    const sGeo = new THREE.PlaneGeometry(W, H);
    const sMat = new THREE.MeshBasicMaterial({ color: 0x2b7bba, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false });
    this.slicePlaneMesh = new THREE.Mesh(sGeo, sMat);
    this.slicePlaneMesh.visible = this.opts.showSlice;
    this.scene.add(this.slicePlaneMesh);
    this._updateSlicePlaneTransform();

    // 5. Flow arrows (shown when Flow track is enabled)
    this.flowGroup = new THREE.Group();
    if (this.meta.timeline?.flow?.enabled) {
      for (let i = 0; i < 4; i++) {
        const yPos = H * (0.25 + 0.18 * i);
        const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-W * 0.45, yPos, D * 0.56), W * 0.75, 0x4ea8de, 0.25, 0.14);
        this.flowGroup.add(arrow);
      }
    }
    this.flowGroup.visible = false;
    this.scene.add(this.flowGroup);
  }

  _updateSlicePlaneTransform() {
    if (!this.slicePlaneMesh || !this.meta) return;
    const c = this.meta.container;
    const W = c.width_mm || 3.0;
    const D = c.depth_mm || 3.0;
    const H = c.height_mm || 5.5;
    const f = this.opts.sliceFrac;
    this.slicePlaneMesh.rotation.set(0, 0, 0);
    if (this.opts.sliceAxis === "y") {
      this.slicePlaneMesh.position.set(0, H / 2, (f - 0.5) * D);
    } else if (this.opts.sliceAxis === "x") {
      this.slicePlaneMesh.rotation.y = Math.PI / 2;
      this.slicePlaneMesh.position.set((f - 0.5) * W, H / 2, 0);
    } else {
      this.slicePlaneMesh.rotation.x = Math.PI / 2;
      this.slicePlaneMesh.position.set(0, f * H, 0);
    }
  }

  setCameraPreset(preset) {
    if (!this.camera || !this.controls || !this.meta) return;
    const c = this.meta.container;
    const W = c.width_mm || 3.0;
    const D = c.depth_mm || 3.0;
    const H = c.height_mm || 5.5;
    const dist = Math.max(W, D, H) * 1.55;
    this.controls.target.set(0, H * 0.35, 0);
    if (preset === "front") {
      this.camera.position.set(0, H * 0.38, dist);
    } else if (preset === "top") {
      this.camera.position.set(0.01, H + dist * 0.85, 0.01);
    } else {
      this.camera.position.set(dist * 0.72, H * 0.65, dist * 0.82);
    }
    this.controls.update();
  }

  _buildTrackBands() {
    const el = this.dom.trackBands;
    el.innerHTML = "";
    const tl = this.meta?.timeline;
    if (!tl) return;
    const total = Math.max(
      tl.settling.t_end,
      tl.flow.enabled ? tl.flow.t_end : 0,
      tl.vibration.enabled ? tl.vibration.t_end : 0,
      tl.compaction.enabled ? tl.compaction.t_end : 0,
      1e-4
    );
    const tracks = [
      { tr: tl.settling, color: "#1f6b7d", top: 1 },
      { tr: tl.flow, color: "#3b6790", top: 4 },
      { tr: tl.vibration, color: "#9a6b2f", top: 7 },
      { tr: tl.compaction, color: "#65568a", top: 10 },
    ];
    for (const item of tracks) {
      if (!item.tr.enabled) continue;
      const b = document.createElement("div");
      b.className = "pb-band";
      b.style.left = (100 * item.tr.t_start / total).toFixed(2) + "%";
      b.style.width = Math.max(1, 100 * (item.tr.t_end - item.tr.t_start) / total).toFixed(2) + "%";
      b.style.top = item.top + "px";
      b.style.background = item.color;
      el.appendChild(b);
    }
  }

  _updateFlowVisibility(fi) {
    if (!this.flowGroup) return;
    const flow = this.meta?.timeline?.flow;
    const mf = this.meta?.frames?.[fi];
    let inWindow = false;
    if (flow && mf) {
      const t = mf.timeline_t_s;
      const byTime = t >= flow.t_start - 1e-9 && t <= flow.t_end + 1e-9;
      const byFlag = Array.isArray(mf.active_tracks) && mf.active_tracks.includes("flow");
      inWindow = byTime || byFlag;
    }
    this.flowGroup.visible = Boolean(this.opts.showFlow && flow?.enabled && inWindow);
  }

  _applyFrame(fi) {
    if (!this.instancedMesh || !this.frameData || this.nFrames === 0) return;
    this.curFrame = fi;
    const c = this.meta.container;
    const W = c.width_mm || 3.0;
    const D = c.depth_mm || 3.0;
    const periodic = c.lateral === "periodic";
    const halfW = W * 0.5;
    const halfD = D * 0.5;
    const base = fi * this.nParticles * this.stride;
    const arr = this.instancedMesh.instanceMatrix.array;
    const fd = this.frameData;
    const rad = this.radii;

    // Zero-allocation in-place 4x4 column-major matrix update for every particle
    for (let i = 0; i < this.nParticles; i++) {
      const o = base + i * 5;
      const active = fd[o + 4];
      const r = active > 0.5 ? rad[i] : 0.0;
      const m = i * 16;
      arr[m] = r; arr[m + 1] = 0; arr[m + 2] = 0; arr[m + 3] = 0;
      arr[m + 4] = 0; arr[m + 5] = r; arr[m + 6] = 0; arr[m + 7] = 0;
      arr[m + 8] = 0; arr[m + 9] = 0; arr[m + 10] = r; arr[m + 11] = 0;
      arr[m + 12] = _wrapPos(fd[o], W, periodic) - halfW;
      arr[m + 13] = fd[o + 2];
      arr[m + 14] = _wrapPos(fd[o + 1], D, periodic) - halfD;
      arr[m + 15] = 1;
    }
    this.instancedMesh.instanceMatrix.needsUpdate = true;

    this._applyColors(fi);
    this._updateFlowVisibility(fi);

    const mf = this.meta.frames[fi];
    if (this.platenMesh) {
      const hasPlaten = mf.platen_z_mm != null && this.opts.showPlaten;
      this.platenMesh.visible = hasPlaten;
      if (hasPlaten) this.platenMesh.position.set(0, mf.platen_z_mm + 0.04, 0);
    }

    // Update HUD & playback readouts
    const stageLabel = mf.stage.charAt(0).toUpperCase() + mf.stage.slice(1);
    this.dom.stageBadge.textContent = `● ${stageLabel}`;
    this.dom.timeReadout.textContent = `t = ${mf.timeline_t_s.toFixed(3)} s · Frame ${fi + 1} / ${this.nFrames}`;
    this.dom.pbReadout.textContent = `${mf.timeline_t_s.toFixed(3)} s`;
    this.dom.slider.value = String(fi);

    this._draw2DSlice(fi);
    this._drawCurves(fi);
  }

  _applyColors(fi) {
    if (!this.instancedMesh || !this.frameData) return;
    const base = fi * this.nParticles * this.stride;
    const maxV = Math.max(this.meta?.max_speed_m_s || 0.2, 1e-4);
    for (let i = 0; i < this.nParticles; i++) {
      if (this.opts.colorBy === "velocity") {
        const v = Math.min(1, this.frameData[base + i * 5 + 3] / maxV);
        this._tmpColor.setHSL(0.62 - 0.56 * v, 0.75, 0.52);
      } else {
        const mid = this.matIds[i] % MAT_PALETTE.length;
        this._tmpColor.setHex(MAT_PALETTE[mid]);
      }
      this.instancedMesh.setColorAt(i, this._tmpColor);
    }
    if (this.instancedMesh.instanceColor) this.instancedMesh.instanceColor.needsUpdate = true;
  }

  _draw2DSlice(fi) {
    if (!this.meta || !this.frameData) return;
    const canvases = [this.dom.miniSlice];
    if (this.opts.viewMode === "2d") canvases.push(this.dom.canvas2dFull);
    const c = this.meta.container;
    const W = c.width_mm || 3.0;
    const D = c.depth_mm || 3.0;
    const H = c.height_mm || 5.5;
    const periodic = c.lateral === "periodic";
    const ax = this.opts.sliceAxis;
    const posSlice = this.opts.sliceFrac * (ax === "x" ? W : ax === "y" ? D : H);
    this.dom.miniSliceLabel.textContent = `${ax} = ${Math.round(this.opts.sliceFrac * 100)}%`;

    const base = fi * this.nParticles * this.stride;
    const fd = this.frameData;

    for (const cv of canvases) {
      if (!cv) continue;
      if (cv === this.dom.canvas2dFull) {
        cv.width = Math.max(300, this.dom.stage.clientWidth);
        cv.height = Math.max(240, this.dom.stage.clientHeight);
      }
      const ctx = cv.getContext("2d");
      const cw = cv.width, ch = cv.height;
      ctx.fillStyle = "#2b7bba";
      ctx.fillRect(0, 0, cw, ch);

      const uMax = ax === "x" ? D : W;
      const vMax = ax === "z" ? D : H;
      const pad = 10;
      const scale = Math.min((cw - 2 * pad) / uMax, (ch - 2 * pad) / vMax);
      const ox = (cw - uMax * scale) * 0.5;
      const oy = ch - pad;

      ctx.strokeStyle = "rgba(255,255,255,0.65)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(ox, oy - vMax * scale, uMax * scale, vMax * scale);

      for (let i = 0; i < this.nParticles; i++) {
        const o = base + i * 5;
        if (fd[o + 4] < 0.5) continue;
        const x = _wrapPos(fd[o], W, periodic);
        const y = _wrapPos(fd[o + 1], D, periodic);
        const z = fd[o + 2];
        const r = this.radii[i];
        const coord = ax === "x" ? x : ax === "y" ? y : z;
        const dist = Math.abs(coord - posSlice);
        const eff = Math.max(0, dist - 0.14);
        if (eff >= r) continue;
        const rCut = Math.sqrt(Math.max(0, r * r - eff * eff));
        const u = ax === "x" ? y : x;
        const v = ax === "z" ? y : z;
        const px = ox + u * scale;
        const py = oy - v * scale;
        ctx.beginPath();
        ctx.arc(px, py, Math.max(1.5, rCut * scale), 0, Math.PI * 2);
        ctx.fillStyle = MAT_HEX[this.matIds[i] % MAT_HEX.length];
        ctx.fill();
        ctx.strokeStyle = "#2b2b2b";
        ctx.lineWidth = 0.7;
        ctx.stroke();
      }
    }
  }

  _drawCurves(fi) {
    const cv = this.dom.miniCurves;
    if (!cv || !this.meta) return;
    const ctx = cv.getContext("2d");
    const cw = cv.width, ch = cv.height;
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cw, ch);

    const frames = this.meta.frames;
    if (!frames.length) return;
    const padL = 36, padR = 14, padT = 16, padB = 18;
    const pw = cw - padL - padR, ph = ch - padT - padB;

    const plotSeries = (vals, color, minV, maxV) => {
      const span = Math.max(maxV - minV, 1e-4);
      ctx.beginPath();
      for (let i = 0; i < vals.length; i++) {
        const x = padL + (i / Math.max(1, vals.length - 1)) * pw;
        const y = padT + ph - ((vals[i] - minV) / span) * ph;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    };

    ctx.strokeStyle = "#ececea";
    ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) {
      const y = padT + (g / 3) * ph;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
    }

    const poros = frames.map((f) => f.porosity);
    const stresses = frames.map((f) => f.stress_mpa);
    const beds = frames.map((f) => f.bed_height_mm);

    plotSeries(poros, "#1f6b7d", 0.0, 1.0);
    plotSeries(stresses, "#65568a", 0.0, Math.max(1.0, ...stresses));
    plotSeries(beds, "#b45309", 0.0, Math.max(1.0, ...beds));

    const px = padL + (fi / Math.max(1, frames.length - 1)) * pw;
    ctx.strokeStyle = "#1d1d1f";
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(px, padT); ctx.lineTo(px, padT + ph); ctx.stroke();

    const mf = frames[fi];
    this.dom.miniCurveLabel.textContent =
      `φ=${mf.porosity.toFixed(2)} · σ=${mf.stress_mpa.toFixed(1)} MPa · h=${mf.bed_height_mm.toFixed(2)} mm`;

    ctx.font = "10.5px system-ui,sans-serif";
    ctx.fillStyle = "#1f6b7d"; ctx.fillText("Porosity", padL + 4, 11);
    ctx.fillStyle = "#65568a"; ctx.fillText("Stress", padL + 58, 11);
    ctx.fillStyle = "#b45309"; ctx.fillText("Bed height", padL + 102, 11);
  }

  _loop(now) {
    if (this.playing && this.nFrames > 1) {
      const dt = Math.min(0.1, (now - this.lastTickMs) / 1000);
      this.lastTickMs = now;
      this.playAccum += dt * 18 * this.speed;
      if (this.playAccum >= 1) {
        const adv = Math.floor(this.playAccum);
        this.playAccum -= adv;
        this.requestedFrame = (this.curFrame + adv) % this.nFrames;
        this.frameDirty = true;
      }
    }
    if (this.frameDirty) {
      this.frameDirty = false;
      this._applyFrame(this.requestedFrame);
    }
    if (this.controls) this.controls.update();
    if (this.renderer && this.scene && this.camera && this.opts.viewMode !== "2d") {
      this.renderer.render(this.scene, this.camera);
    }
  }
}
