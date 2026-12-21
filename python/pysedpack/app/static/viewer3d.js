// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// Zero-lag Three.js WebGL playback engine (true polyhedra + InstancedMesh spheres)
// + plane-sliced 2D thin section + 3-track labeled monitoring curves.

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

// Rotate local sim vector (vx, vy, vz) by unit quaternion (w, x, y, z)
function _quatRotateSim(qw, qx, qy, qz, vx, vy, vz) {
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);
  return [
    vx + qw * tx + (qy * tz - qz * ty),
    vy + qw * ty + (qz * tx - qx * tz),
    vz + qw * tz + (qx * ty - qy * tx),
  ];
}

function _vibHasVertical(vib) {
  if (!vib) return false;
  return Number(vib.vertical_ratio) > 0 || ["vertical", "3d", "shear_3d"].includes(vib.axis);
}

export class VisualPlayer {
  constructor(dom) {
    this.dom = dom;
    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.controls = null;
    this.instancedMesh = null;
    this.polyGroup = null;
    this.polyMeshes = [];
    this.polyStart = 0;
    this.bentGroup = null;
    this.bentMeshes = [];
    this.bentVerts = null;
    this.bentActive = null;
    this.flatVerts = null;
    this.flatPolyMap = new Map();
    this.containerGroup = null;
    this.platenMesh = null;
    this.slicePlaneMesh = null;
    this.flowGroup = null;
    this.shakeGroup = null;
    this.vibCueEl = document.getElementById("vibCueOverlay");
    this.vibCueVEl = document.getElementById("vibCueV");

    this.meta = null;
    this.nParticles = 0;
    this.nFrames = 0;
    this.stride = 9;
    this.radii = null;
    this.matIds = null;
    this.frameData = null; // Float32Array [F * N * stride]

    this.curFrame = 0;
    this.requestedFrame = 0;
    this.frameDirty = false;
    this.playing = false;
    this.speed = 1.0;
    this.lastTickMs = 0;
    this.playAccum = 0;

    this.opts = {
      viewMode: "3d",      // "3d" (default minimalist) | "3d_2d" | "3d_curves" | "3d_2d_curves" | "2d"
      colorBy: "material", // "material" | "velocity"
      sliceAxis: "y",
      sliceFrac: 0.5,
      showContainer: true,
      showPlaten: true,
      showSlice: false,
      showFlow: true,
      showVibration: true,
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
    this.scene.background = new THREE.Color(0x1f242b);

    this.camera = new THREE.PerspectiveCamera(40, 1, 0.05, 500);
    this.controls = new OrbitControls(this.camera, cv);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.72));
    const dl1 = new THREE.DirectionalLight(0xfffaf0, 1.15);
    dl1.position.set(10, 15, 14);
    this.scene.add(dl1);
    const dl2 = new THREE.DirectionalLight(0x9ec5e6, 0.55);
    dl2.position.set(-12, 6, -10);
    this.scene.add(dl2);
    const dl3 = new THREE.DirectionalLight(0xffffff, 0.25);
    dl3.position.set(0, -10, 4);
    this.scene.add(dl3);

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
    const h = Math.max(100, Math.floor(cv.parentElement.clientHeight));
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
      if (this._wantsMiniSlice()) this._draw2DSlice(this.curFrame);
      if (this._wantsMiniCurves()) this._drawCurves(this.curFrame);
    }
  }

  _wantsMiniSlice() {
    return this.opts.viewMode === "3d_2d" || this.opts.viewMode === "3d_2d_curves";
  }

  _wantsMiniCurves() {
    return this.opts.viewMode === "3d_curves" || this.opts.viewMode === "3d_2d_curves";
  }

  _applyViewLayout() {
    const show2dFull = this.opts.viewMode === "2d";
    const showSliceMini = this._wantsMiniSlice();
    const showCurvesMini = this._wantsMiniCurves();
    const showStrip = showSliceMini || showCurvesMini;

    if (this.dom.canvas3d) this.dom.canvas3d.hidden = show2dFull;
    if (this.dom.canvas2dFull) this.dom.canvas2dFull.hidden = !show2dFull;
    if (this.dom.bottomStrip) this.dom.bottomStrip.hidden = !showStrip;
    if (this.dom.miniSlicePanel) {
      this.dom.miniSlicePanel.hidden = !showSliceMini;
      this.dom.miniSlicePanel.classList.toggle("solo", showSliceMini && !showCurvesMini);
    }
    if (this.dom.miniCurvesPanel) {
      this.dom.miniCurvesPanel.hidden = !showCurvesMini;
      this.dom.miniCurvesPanel.classList.toggle("solo", showCurvesMini && !showSliceMini);
    }
    requestAnimationFrame(() => this.resize());
  }

  setOptions(partial) {
    Object.assign(this.opts, partial);
    if (this.containerGroup) this.containerGroup.visible = this.opts.showContainer;
    if (this.platenMesh) this.platenMesh.visible = this.opts.showPlaten;
    if (this.slicePlaneMesh) this.slicePlaneMesh.visible = this.opts.showSlice;
    this._updateFlowVisibility(this.curFrame);
    this._applyVibrationVisual(this.curFrame);
    this._applyViewLayout();
    this._updateSlicePlaneTransform();
    this._applyColors(this.curFrame);
    if (this._wantsMiniSlice() || this.opts.viewMode === "2d") this._draw2DSlice(this.curFrame);
    if (this._wantsMiniCurves()) this._drawCurves(this.curFrame);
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
    this.bentVerts = null;
    this.bentActive = null;
    this.flatVerts = null;
    if (this.meta.deform) {
      const dRes = await fetch("/api/deform.bin");
      if (dRes.ok) {
        const dBuf = await dRes.arrayBuffer();
        const def = this.meta.deform;
        if (def.bent) {
          const b = def.bent;
          this.bentVerts = new Float32Array(dBuf, b.verts_offset, this.nFrames * b.n_plates * b.n_verts * 3);
          this.bentActive = new Uint8Array(dBuf, b.active_offset, this.nFrames * b.n_plates);
        }
        if (def.flat_poly) {
          const fp = def.flat_poly;
          this.flatVerts = new Float32Array(dBuf, fp.verts_offset, this.nFrames * fp.total_verts * 3);
        }
      }
    }
    this.dom.emptyEl.hidden = true;
    this.initWebGL();
    this._buildSceneObjects();
    this._buildTrackBands();
    this._applyViewLayout();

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
    for (const obj of [this.shakeGroup, this.flowGroup]) {
      if (obj) this.scene.remove(obj);
    }
    this.instancedMesh = null;
    this.polyGroup = null;
    this.polyMeshes = [];
    this.bentGroup = null;
    this.bentMeshes = [];
    this.flatPolyMap = new Map();
    this.shakeGroup = new THREE.Group();
    this.scene.add(this.shakeGroup);

    const c = this.meta.container;
    const W = c.width_mm || 2.4;
    const D = c.depth_mm || 2.4;
    const H = c.height_mm || 5.0;

    const pm = this.meta.poly_meshes;
    const nPoly = pm && Array.isArray(pm.meshes) ? pm.meshes.length : 0;
    this.polyStart = nPoly > 0 ? Math.min(this.nParticles, Number(pm.poly_start || 0)) : this.nParticles;

    // 1a. InstancedMesh for sphere / clump particles (0 .. polyStart - 1)
    if (this.polyStart > 0) {
      const geom = new THREE.SphereGeometry(1, 16, 12);
      const mat = new THREE.MeshStandardMaterial({ roughness: 0.44, metalness: 0.08 });
      this.instancedMesh = new THREE.InstancedMesh(geom, mat, this.polyStart);
      this.instancedMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      this.shakeGroup.add(this.instancedMesh);
    }

    // 1b. Exact faceted irregular polyhedra meshes (polyStart .. nParticles - 1)
    if (nPoly > 0) {
      this.polyGroup = new THREE.Group();
      for (let j = 0; j < nPoly; j++) {
        const spec = pm.meshes[j];
        const pIdx = this.polyStart + j;
        const mid = (pIdx < this.nParticles ? this.matIds[pIdx] : 0) % MAT_PALETTE.length;
        const isPlaty = spec.h === "platy";
        let geo;
        if (spec.v && spec.v.length >= 12 && spec.f && spec.f.length >= 12) {
          // Proper right-handed R_x(-90 deg) mapping: sim (vx, vy, vz) -> Three (vx, vz, -vy)
          const nv = spec.v.length / 3;
          const posArr = new Float32Array(nv * 3);
          for (let k = 0; k < nv; k++) {
            posArr[k * 3] = spec.v[k * 3];
            posArr[k * 3 + 1] = spec.v[k * 3 + 2];
            posArr[k * 3 + 2] = -spec.v[k * 3 + 1];
          }
          geo = new THREE.BufferGeometry();
          geo.setAttribute("position", new THREE.BufferAttribute(posArr, 3));
          geo.setIndex(spec.f);
          geo.computeVertexNormals();
        } else {
          const r = pIdx < this.nParticles ? Math.max(0.04, this.radii[pIdx]) : 0.12;
          geo = new THREE.DodecahedronGeometry(r, 0);
        }
        const mat = new THREE.MeshStandardMaterial({
          color: MAT_PALETTE[mid],
          roughness: isPlaty ? 0.30 : 0.50,
          metalness: isPlaty ? 0.22 : 0.06,
          flatShading: true,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.visible = false;
        this.polyGroup.add(mesh);
        this.polyMeshes.push(mesh);
      }
      this.shakeGroup.add(this.polyGroup);
    }

    // Track which polyhedra have per-frame flattened world vertices
    const fpMeta = this.meta.deform?.flat_poly;
    if (fpMeta && Array.isArray(fpMeta.indices)) {
      let offV = 0;
      for (let k = 0; k < fpMeta.indices.length; k++) {
        this.flatPolyMap.set(fpMeta.indices[k], { offset: offV, count: fpMeta.vert_counts[k] });
        offV += fpMeta.vert_counts[k];
      }
    }

    // 1c. Continuous faceted bent-plate meshes (Mode 1: Hinged Bending)
    const bentMeta = this.meta.deform?.bent;
    if (bentMeta && bentMeta.n_plates > 0 && this.bentVerts) {
      this.bentGroup = new THREE.Group();
      const nv = bentMeta.n_verts || 36;
      for (let b = 0; b < bentMeta.n_plates; b++) {
        const mid = (bentMeta.mat_ids[b] || 0) % MAT_PALETTE.length;
        const geo = new THREE.BufferGeometry();
        const posArr = new Float32Array(nv * 3);
        const attr = new THREE.BufferAttribute(posArr, 3);
        attr.setUsage(THREE.DynamicDrawUsage);
        geo.setAttribute("position", attr);
        geo.setIndex(bentMeta.faces);
        const mat = new THREE.MeshStandardMaterial({
          color: MAT_PALETTE[mid],
          roughness: 0.28,
          metalness: 0.22,
          flatShading: true,
          side: THREE.DoubleSide,
        });
        const mesh = new THREE.Mesh(geo, mat);
        mesh.visible = false;
        this.bentGroup.add(mesh);
        this.bentMeshes.push(mesh);
      }
      this.shakeGroup.add(this.bentGroup);
    }

    // 2. Container wireframe (Three.js Y-up, R_x(-90): sim (x, y, z) -> Three (x - W/2, z, D/2 - y))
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
    this.shakeGroup.add(this.containerGroup);

    // 3. Compaction platen
    const pGeo = new THREE.BoxGeometry(W * 0.98, 0.07, D * 0.98);
    const pMat = new THREE.MeshStandardMaterial({ color: 0x9aa4b0, transparent: true, opacity: 0.55, metalness: 0.35, roughness: 0.4 });
    this.platenMesh = new THREE.Mesh(pGeo, pMat);
    this.platenMesh.visible = false;
    this.shakeGroup.add(this.platenMesh);

    // 4. Slice plane indicator
    const sGeo = new THREE.PlaneGeometry(W, H);
    const sMat = new THREE.MeshBasicMaterial({ color: 0x2b7bba, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false });
    this.slicePlaneMesh = new THREE.Mesh(sGeo, sMat);
    this.slicePlaneMesh.visible = this.opts.showSlice;
    this.shakeGroup.add(this.slicePlaneMesh);
    this._updateSlicePlaneTransform();

    // 5. Flow arrows (shown strictly during active Fluid Flow frames)
    this.flowGroup = new THREE.Group();
    if (this.meta.timeline?.flow?.enabled) {
      for (let i = 0; i < 4; i++) {
        const yPos = H * (0.25 + 0.18 * i);
        const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(-W * 0.44, yPos, D * 0.56), W * 0.78, 0x4ea8de, 0.22, 0.13);
        this.flowGroup.add(arrow);
      }
    }
    this.flowGroup.visible = false;
    this.scene.add(this.flowGroup);

  }

  _updateSlicePlaneTransform() {
    if (!this.slicePlaneMesh || !this.meta) return;
    const c = this.meta.container;
    const W = c.width_mm || 2.4;
    const D = c.depth_mm || 2.4;
    const H = c.height_mm || 5.0;
    const f = this.opts.sliceFrac;
    this.slicePlaneMesh.rotation.set(0, 0, 0);
    if (this.opts.sliceAxis === "y") {
      this.slicePlaneMesh.position.set(0, H / 2, (0.5 - f) * D);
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
    const W = c.width_mm || 2.4;
    const D = c.depth_mm || 2.4;
    const H = c.height_mm || 5.0;
    const dist = Math.max(W, D, H) * 1.48;
    this.controls.target.set(0, H * 0.36, 0);
    if (preset === "front") {
      this.camera.position.set(0, H * 0.38, dist);
    } else if (preset === "top") {
      this.camera.position.set(0.01, H + dist * 0.82, 0.01);
    } else {
      this.camera.position.set(dist * 0.70, H * 0.60, dist * 0.82);
    }
    this.controls.update();
  }

  _buildTrackBands() {
    const el = this.dom.trackBands;
    el.innerHTML = "";
    const frames = this.meta?.frames || [];
    if (!frames.length) return;
    const nF = Math.max(frames.length - 1, 1);
    const defs = [
      { key: "settling", color: "#1f6b7d", top: 1 },
      { key: "flow", color: "#3b6790", top: 4 },
      { key: "vibration", color: "#9a6b2f", top: 7 },
      { key: "compaction", color: "#65568a", top: 10 },
    ];
    for (const def of defs) {
      let first = -1, last = -1;
      for (let i = 0; i < frames.length; i++) {
        const tracks = frames[i].active_tracks || [frames[i].stage];
        if (tracks.includes(def.key)) {
          if (first < 0) first = i;
          last = i;
        }
      }
      if (first < 0) continue;
      const b = document.createElement("div");
      b.className = "pb-band";
      b.style.left = (100 * first / nF).toFixed(2) + "%";
      b.style.width = Math.max(2, 100 * (last - first + 1) / (nF + 1)).toFixed(2) + "%";
      b.style.top = def.top + "px";
      b.style.background = def.color;
      el.appendChild(b);
    }
  }

  _isVibrationActive(fi) {
    const vib = this.meta?.timeline?.vibration;
    const mf = this.meta?.frames?.[fi];
    const tracks = mf ? (mf.active_tracks || [mf.stage]) : [];
    return Boolean(vib?.enabled && tracks.includes("vibration"));
  }

  _applyVibrationVisual(fi) {
    const on = Boolean(this.opts.showVibration && this._isVibrationActive(fi));
    if (this.vibCueEl) {
      this.vibCueEl.hidden = !on;
      if (this.vibCueVEl) this.vibCueVEl.style.display = _vibHasVertical(this.meta?.timeline?.vibration) ? "" : "none";
    }
    if (!this.shakeGroup) return;
    if (!on) {
      this.shakeGroup.position.set(0, 0, 0);
      return;
    }
    // Purely visual, render-time offset (stored grain coordinates are untouched).
    // Phase advances 2.1 rad per frame so it visibly oscillates at 18-24 fps.
    const c = this.meta.container;
    const W = c.width_mm || 2.4;
    const H = c.height_mm || 5.0;
    const vib = this.meta.timeline.vibration;
    const ph = fi * 2.1;
    const dx = 0.075 * W * Math.sin(ph);
    const vr = _vibHasVertical(vib) ? Math.max(Number(vib.vertical_ratio) || 0, vib.axis === "vertical" ? 0.6 : 0) : 0;
    const dy = 0.03 * H * vr * Math.sin(ph + 1.1);
    this.shakeGroup.position.set(dx, dy, 0);
  }

  _updateFlowVisibility(fi) {

    if (!this.flowGroup) return;
    const flow = this.meta?.timeline?.flow;
    const mf = this.meta?.frames?.[fi];
    const inWindow = Boolean(mf && Array.isArray(mf.active_tracks) && mf.active_tracks.includes("flow"));
    this.flowGroup.visible = Boolean(this.opts.showFlow && flow?.enabled && inWindow);
  }

  _applyFrame(fi) {
    if (!this.frameData || this.nFrames === 0) return;
    this.curFrame = fi;
    const c = this.meta.container;
    const W = c.width_mm || 2.4;
    const D = c.depth_mm || 2.4;
    const perX = c.lateral === "periodic" || c.lateral === "periodic_x";
    const perY = c.lateral === "periodic";
    const halfW = W * 0.5;
    const halfD = D * 0.5;
    const s = this.stride;
    const base = fi * this.nParticles * s;
    const fd = this.frameData;

    // 1. Spheres / clumps (InstancedMesh)
    if (this.instancedMesh && this.polyStart > 0) {
      const arr = this.instancedMesh.instanceMatrix.array;
      const rad = this.radii;
      for (let i = 0; i < this.polyStart; i++) {
        const o = base + i * s;
        const active = fd[o + 4];
        const r = active > 0.5 ? rad[i] : 0.0;
        const m = i * 16;
        arr[m] = r; arr[m + 1] = 0; arr[m + 2] = 0; arr[m + 3] = 0;
        arr[m + 4] = 0; arr[m + 5] = r; arr[m + 6] = 0; arr[m + 7] = 0;
        arr[m + 8] = 0; arr[m + 9] = 0; arr[m + 10] = r; arr[m + 11] = 0;
        arr[m + 12] = _wrapPos(fd[o], W, perX) - halfW;
        arr[m + 13] = fd[o + 2];
        arr[m + 14] = halfD - _wrapPos(fd[o + 1], D, perY);
        arr[m + 15] = 1;
      }
      this.instancedMesh.instanceMatrix.needsUpdate = true;
    }

    // 2. True faceted polyhedra (position + exact quaternion)
    if (this.polyMeshes.length > 0) {
      const hasQuat = s >= 9;
      for (let j = 0; j < this.polyMeshes.length; j++) {
        const i = this.polyStart + j;
        const mesh = this.polyMeshes[j];
        if (i >= this.nParticles) {
          mesh.visible = false;
          continue;
        }
        const o = base + i * s;
        const active = fd[o + 4] > 0.5;
        mesh.visible = active;
        if (!active) continue;
        const flatInfo = this.flatPolyMap.get(j);
        if (flatInfo && this.flatVerts) {
          const fpMeta = this.meta.deform.flat_poly;
          const posAttr = mesh.geometry.getAttribute("position");
          const arr = posAttr.array;
          const nv = Math.min(flatInfo.count, posAttr.count);
          const fBase = (fi * fpMeta.total_verts + flatInfo.offset) * 3;
          for (let k = 0; k < nv; k++) {
            const vx = this.flatVerts[fBase + k * 3];
            const vy = this.flatVerts[fBase + k * 3 + 1];
            const vz = this.flatVerts[fBase + k * 3 + 2];
            arr[k * 3] = vx - halfW;
            arr[k * 3 + 1] = vz;
            arr[k * 3 + 2] = halfD - vy;
          }
          posAttr.needsUpdate = true;
          mesh.geometry.computeVertexNormals();
          mesh.position.set(0, 0, 0);
          mesh.quaternion.set(0, 0, 0, 1);
        } else {
          const xw = _wrapPos(fd[o], W, perX);
          const yw = _wrapPos(fd[o + 1], D, perY);
          const zw = fd[o + 2];
          mesh.position.set(xw - halfW, zw, halfD - yw);
          if (hasQuat) {
            // R_x(-90 deg) conjugation of sim (qw, qx, qy, qz) -> Three (qx, qz, -qy, qw)
            const qw = fd[o + 5], qx = fd[o + 6], qy = fd[o + 7], qz = fd[o + 8];
            mesh.quaternion.set(qx, qz, -qy, qw);
          }
        }
      }
    }

    // 3. Continuous bent-plate meshes (Mode 1: Hinged Bending)
    if (this.bentMeshes.length > 0 && this.bentVerts && this.bentActive) {
      const bm = this.meta.deform.bent;
      const nv = bm.n_verts || 36;
      const nPlates = bm.n_plates;
      for (let b = 0; b < this.bentMeshes.length; b++) {
        const mesh = this.bentMeshes[b];
        const act = this.bentActive[fi * nPlates + b] > 0;
        mesh.visible = act;
        if (!act) continue;
        const posAttr = mesh.geometry.getAttribute("position");
        const arr = posAttr.array;
        const bBase = ((fi * nPlates + b) * nv) * 3;
        for (let k = 0; k < nv; k++) {
          const vx = this.bentVerts[bBase + k * 3];
          const vy = this.bentVerts[bBase + k * 3 + 1];
          const vz = this.bentVerts[bBase + k * 3 + 2];
          arr[k * 3] = vx - halfW;
          arr[k * 3 + 1] = vz;
          arr[k * 3 + 2] = halfD - vy;
        }
        posAttr.needsUpdate = true;
        mesh.geometry.computeVertexNormals();
      }
    }

    this._applyColors(fi);
    this._updateFlowVisibility(fi);
    this._applyVibrationVisual(fi);

    const mf = this.meta.frames[fi];
    if (this.platenMesh) {
      const hasPlaten = mf.platen_z_mm != null && this.opts.showPlaten;
      this.platenMesh.visible = hasPlaten;
      if (hasPlaten) this.platenMesh.position.set(0, mf.platen_z_mm + 0.035, 0);
    }

    // Update HUD & playback readouts (honest physics time!)
    const stageLabel = mf.stage.charAt(0).toUpperCase() + mf.stage.slice(1);
    const tracks = mf.active_tracks || [mf.stage];
    const badgeTxt = tracks.includes("flow") && mf.stage === "settling" ? "Settling + Flow" : stageLabel;
    this.dom.stageBadge.textContent = `● ${badgeTxt}`;
    this.dom.timeReadout.textContent = `t = ${mf.time_s.toFixed(3)} s · Frame ${fi + 1} / ${this.nFrames}`;
    this.dom.pbReadout.textContent = `${mf.time_s.toFixed(3)} s`;
    this.dom.slider.value = String(fi);

    if (this._wantsMiniSlice() || this.opts.viewMode === "2d") this._draw2DSlice(fi);
    if (this._wantsMiniCurves()) this._drawCurves(fi);
  }

  _applyColors(fi) {
    if (!this.frameData) return;
    const s = this.stride;
    const base = fi * this.nParticles * s;
    const maxV = Math.max(this.meta?.max_speed_m_s || 0.2, 1e-4);

    if (this.instancedMesh && this.polyStart > 0) {
      for (let i = 0; i < this.polyStart; i++) {
        if (this.opts.colorBy === "velocity") {
          const v = Math.min(1, this.frameData[base + i * s + 3] / maxV);
          this._tmpColor.setHSL(0.62 - 0.56 * v, 0.75, 0.52);
        } else {
          this._tmpColor.setHex(MAT_PALETTE[this.matIds[i] % MAT_PALETTE.length]);
        }
        this.instancedMesh.setColorAt(i, this._tmpColor);
      }
      if (this.instancedMesh.instanceColor) this.instancedMesh.instanceColor.needsUpdate = true;
    }

    if (this.polyMeshes.length > 0) {
      for (let j = 0; j < this.polyMeshes.length; j++) {
        const i = this.polyStart + j;
        if (i >= this.nParticles) continue;
        const mat = this.polyMeshes[j].material;
        if (this.opts.colorBy === "velocity") {
          const v = Math.min(1, this.frameData[base + i * s + 3] / maxV);
          mat.color.setHSL(0.62 - 0.56 * v, 0.75, 0.52);
        } else {
          mat.color.setHex(MAT_PALETTE[this.matIds[i] % MAT_PALETTE.length]);
        }
      }
    }
  }

  _draw2DSlice(fi) {
    if (!this.meta || !this.frameData) return;
    const canvases = [];
    if (this._wantsMiniSlice()) canvases.push(this.dom.miniSlice);
    if (this.opts.viewMode === "2d") canvases.push(this.dom.canvas2dFull);
    if (!canvases.length) return;

    const c = this.meta.container;
    const W = c.width_mm || 2.4;
    const D = c.depth_mm || 2.4;
    const H = c.height_mm || 5.0;
    const perX = c.lateral === "periodic" || c.lateral === "periodic_x";
    const perY = c.lateral === "periodic";
    const ax = this.opts.sliceAxis;
    const axIdx = ax === "x" ? 0 : ax === "y" ? 1 : 2;
    const uIdx = ax === "x" ? 1 : 0;
    const vIdx = ax === "z" ? 1 : 2;
    const posSlice = this.opts.sliceFrac * (ax === "x" ? W : ax === "y" ? D : H);

    const mf = this.meta.frames[fi];
    const phiTxt = mf && mf.porosity != null ? ` · Bed φ=${mf.porosity.toFixed(2)}` : " · settling…";
    if (this.dom.miniSliceLabel) {
      this.dom.miniSliceLabel.textContent = `${ax.toUpperCase()} = ${Math.round(this.opts.sliceFrac * 100)}%${phiTxt}`;
    }

    const s = this.stride;
    const base = fi * this.nParticles * s;
    const fd = this.frameData;
    const pm = this.meta.poly_meshes;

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
      const pad = 12;
      const scale = Math.min((cw - 2 * pad) / uMax, (ch - 2 * pad) / vMax);
      const ox = (cw - uMax * scale) * 0.5;
      const oy = ch - pad;

      ctx.strokeStyle = "rgba(255,255,255,0.65)";
      ctx.lineWidth = 1.2;
      ctx.strokeRect(ox, oy - vMax * scale, uMax * scale, vMax * scale);

      // 1. Spheres / clumps (circles)
      for (let i = 0; i < this.polyStart; i++) {
        const o = base + i * s;
        if (fd[o + 4] < 0.5) continue;
        const x = _wrapPos(fd[o], W, perX);
        const y = _wrapPos(fd[o + 1], D, perY);
        const z = fd[o + 2];
        const r = this.radii[i];
        const coord = ax === "x" ? x : ax === "y" ? y : z;
        const dist = Math.abs(coord - posSlice);
        const eff = Math.max(0, dist - 0.10);
        if (eff >= r) continue;
        const rCut = Math.sqrt(Math.max(0, r * r - eff * eff));
        const u = ax === "x" ? y : x;
        const v = ax === "z" ? y : z;
        ctx.beginPath();
        ctx.arc(ox + u * scale, oy - v * scale, Math.max(1.5, rCut * scale), 0, Math.PI * 2);
        ctx.fillStyle = MAT_HEX[this.matIds[i] % MAT_HEX.length];
        ctx.fill();
        ctx.strokeStyle = "#1f242b";
        ctx.lineWidth = 0.7;
        ctx.stroke();
      }

      // 2. True polyhedra (exact plane-sliced convex polygons!)
      if (pm && Array.isArray(pm.meshes)) {
        const hasQuat = s >= 9;
        for (let j = 0; j < pm.meshes.length; j++) {
          const i = this.polyStart + j;
          if (i >= this.nParticles) break;
          const o = base + i * s;
          if (fd[o + 4] < 0.5) continue;
          const spec = pm.meshes[j];
          if (!spec.v || spec.v.length < 12 || !spec.e || spec.e.length < 6) continue;

          const cx = _wrapPos(fd[o], W, perX);
          const cy = _wrapPos(fd[o + 1], D, perY);
          const cz = fd[o + 2];
          // Quick bounding reject
          const cCoord = axIdx === 0 ? cx : axIdx === 1 ? cy : cz;
          if (Math.abs(cCoord - posSlice) > this.radii[i] * 3.0) continue;

          const qw = hasQuat ? fd[o + 5] : 1;
          const qx = hasQuat ? fd[o + 6] : 0;
          const qy = hasQuat ? fd[o + 7] : 0;
          const qz = hasQuat ? fd[o + 8] : 0;

          const flatInfo = this.flatPolyMap.get(j);
          const nv = flatInfo && this.flatVerts ? flatInfo.count : (spec.v.length / 3);
          const worldV = new Float32Array(nv * 3);
          let minD = 1e9, maxD = -1e9;
          if (flatInfo && this.flatVerts) {
            const fpMeta = this.meta.deform.flat_poly;
            const fBase = (fi * fpMeta.total_verts + flatInfo.offset) * 3;
            for (let k = 0; k < nv; k++) {
              const wx = this.flatVerts[fBase + k * 3];
              const wy = this.flatVerts[fBase + k * 3 + 1];
              const wz = this.flatVerts[fBase + k * 3 + 2];
              worldV[k * 3] = wx; worldV[k * 3 + 1] = wy; worldV[k * 3 + 2] = wz;
              const d = (axIdx === 0 ? wx : axIdx === 1 ? wy : wz) - posSlice;
              if (d < minD) minD = d;
              if (d > maxD) maxD = d;
            }
          } else {
            for (let k = 0; k < nv; k++) {
              const rv = _quatRotateSim(qw, qx, qy, qz, spec.v[k * 3], spec.v[k * 3 + 1], spec.v[k * 3 + 2]);
              const wx = cx + rv[0], wy = cy + rv[1], wz = cz + rv[2];
              worldV[k * 3] = wx; worldV[k * 3 + 1] = wy; worldV[k * 3 + 2] = wz;
              const d = (axIdx === 0 ? wx : axIdx === 1 ? wy : wz) - posSlice;
              if (d < minD) minD = d;
              if (d > maxD) maxD = d;
            }
          }
          if (minD > 0 || maxD < 0) continue;

          const pts = [];
          const edges = spec.e;
          for (let ek = 0; ek < edges.length; ek += 2) {
            const ia = edges[ek] * 3, ib = edges[ek + 1] * 3;
            const da = worldV[ia + axIdx] - posSlice;
            const db = worldV[ib + axIdx] - posSlice;
            if ((da <= 0 && db >= 0) || (da >= 0 && db <= 0)) {
              const denom = db - da;
              const t = Math.abs(denom) > 1e-9 ? -da / denom : 0.5;
              const pu = worldV[ia + uIdx] + t * (worldV[ib + uIdx] - worldV[ia + uIdx]);
              const pv = worldV[ia + vIdx] + t * (worldV[ib + vIdx] - worldV[ia + vIdx]);
              pts.push([pu, pv]);
            }
          }
          if (pts.length < 3) continue;
          let cu = 0, cv2 = 0;
          for (const p of pts) { cu += p[0]; cv2 += p[1]; }
          cu /= pts.length; cv2 /= pts.length;
          pts.sort((a, b) => Math.atan2(a[1] - cv2, a[0] - cu) - Math.atan2(b[1] - cv2, b[0] - cu));

          ctx.beginPath();
          for (let k = 0; k < pts.length; k++) {
            const px = ox + pts[k][0] * scale;
            const py = oy - pts[k][1] * scale;
            if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
          }
          ctx.closePath();
          ctx.fillStyle = MAT_HEX[this.matIds[i] % MAT_HEX.length];
          ctx.fill();
          ctx.strokeStyle = "#1f242b";
          ctx.lineWidth = 0.8;
          ctx.stroke();
        }
      }

      // 3. Continuous bent-plate curved laths (8-segment exact plane slicing!)
      const bm = this.meta.deform?.bent;
      if (bm && bm.n_plates > 0 && this.bentVerts && this.bentActive) {
        const nv = bm.n_verts || 36;
        const nPlates = bm.n_plates;
        const segEdgesList = bm.seg_edges || [];
        for (let b = 0; b < nPlates; b++) {
          if (this.bentActive[fi * nPlates + b] === 0) continue;
          const bBase = ((fi * nPlates + b) * nv) * 3;
          let minD = 1e9, maxD = -1e9;
          for (let k = 0; k < nv; k++) {
            const d = this.bentVerts[bBase + k * 3 + axIdx] - posSlice;
            if (d < minD) minD = d;
            if (d > maxD) maxD = d;
          }
          if (minD > 0 || maxD < 0) continue;
          const fillCol = MAT_HEX[(bm.mat_ids[b] || 0) % MAT_HEX.length];
          for (let sIdx = 0; sIdx < segEdgesList.length; sIdx++) {
            const edges = segEdgesList[sIdx];
            const pts = [];
            for (let ek = 0; ek < edges.length; ek += 2) {
              const ia = bBase + edges[ek] * 3;
              const ib = bBase + edges[ek + 1] * 3;
              const da = this.bentVerts[ia + axIdx] - posSlice;
              const db = this.bentVerts[ib + axIdx] - posSlice;
              if ((da <= 0 && db >= 0) || (da >= 0 && db <= 0)) {
                const denom = db - da;
                const t = Math.abs(denom) > 1e-9 ? -da / denom : 0.5;
                const pu = this.bentVerts[ia + uIdx] + t * (this.bentVerts[ib + uIdx] - this.bentVerts[ia + uIdx]);
                const pv = this.bentVerts[ia + vIdx] + t * (this.bentVerts[ib + vIdx] - this.bentVerts[ia + vIdx]);
                pts.push([pu, pv]);
              }
            }
            const uniq = [];
            for (const p of pts) {
              let dup = false;
              for (const q of uniq) {
                const du = p[0] - q[0], dv = p[1] - q[1];
                if (du * du + dv * dv < 1e-8) { dup = true; break; }
              }
              if (!dup) uniq.push(p);
            }
            if (uniq.length < 3) continue;
            let cu = 0, cv2 = 0;
            for (const p of uniq) { cu += p[0]; cv2 += p[1]; }
            cu /= uniq.length; cv2 /= uniq.length;
            uniq.sort((a, b2) => Math.atan2(a[1] - cv2, a[0] - cu) - Math.atan2(b2[1] - cv2, b2[0] - cu));
            let area2 = 0;
            for (let k = 0; k < uniq.length; k++) {
              const kn = (k + 1) % uniq.length;
              area2 += uniq[k][0] * uniq[kn][1] - uniq[k][1] * uniq[kn][0];
            }
            if (Math.abs(area2) < 4e-5) continue;
            ctx.beginPath();
            for (let k = 0; k < uniq.length; k++) {
              const px = ox + uniq[k][0] * scale;
              const py = oy - uniq[k][1] * scale;
              if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
            }
            ctx.closePath();
            ctx.fillStyle = fillCol;
            ctx.fill();
            ctx.strokeStyle = fillCol;
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }
      }

      // Scale bar (mm)
      const barMm = uMax >= 2.0 ? 1.0 : 0.5;
      const barPx = barMm * scale;
      const bx = ox + 8;
      const by = oy - 10;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.4;
      ctx.beginPath(); ctx.moveTo(bx, by); ctx.lineTo(bx + barPx, by); ctx.stroke();
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 10.5px system-ui,sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`${barMm} mm`, bx + barPx * 0.5, by - 5);
      ctx.textAlign = "left";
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

    const padL = 48, padR = 14, padT = 8, padB = 26;
    const gap = 10;
    const pw = Math.max(40, cw - padL - padR);
    const totalH = Math.max(60, ch - padT - padB);
    const trackH = Math.max(24, (totalH - 2 * gap) / 3);
    const nF = Math.max(1, frames.length - 1);

    const poros = frames.map((f) => (f.porosity != null && Number.isFinite(f.porosity) ? f.porosity : NaN));
    const stresses = frames.map((f) => (f.stress_mpa != null && Number.isFinite(f.stress_mpa) ? f.stress_mpa : 0));
    const beds = frames.map((f) => (f.bed_height_mm != null && Number.isFinite(f.bed_height_mm) ? f.bed_height_mm : NaN));

    const finitePoros = poros.filter(Number.isFinite);
    const pMin = finitePoros.length ? Math.max(0.0, Math.floor(Math.min(...finitePoros) * 10 - 0.5) / 10) : 0.0;
    const pMax = finitePoros.length ? Math.min(1.0, Math.ceil(Math.max(...finitePoros) * 10 + 0.5) / 10) : 0.6;
    const sMax = Math.max(1.0, Math.ceil(Math.max(...stresses, 0) / 5) * 5);
    const finiteBeds = beds.filter(Number.isFinite);
    const bMax = finiteBeds.length ? Math.max(0.5, Math.ceil(Math.max(...finiteBeds) * 2) / 2) : 2.0;

    const tracks = [
      { label: "Bed Porosity φ (-)", vals: poros, color: "#1f6b7d", minV: pMin, maxV: Math.max(pMin + 0.1, pMax), fmt: (v) => v.toFixed(2) },
      { label: "Stress σ (MPa)", vals: stresses, color: "#65568a", minV: 0.0, maxV: sMax, fmt: (v) => v.toFixed(0) },
      { label: "Bed Height h (mm)", vals: beds, color: "#b45309", minV: 0.0, maxV: bMax, fmt: (v) => v.toFixed(1) },
    ];

    tracks.forEach((tr, ti) => {
      const yTop = padT + ti * (trackH + gap);
      const yBot = yTop + trackH;

      // Subtle background + baseline
      ctx.fillStyle = "#fafaf8";
      ctx.fillRect(padL, yTop, pw, trackH);
      ctx.strokeStyle = "#e5e7eb";
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, yTop, pw, trackH);

      // Y-axis numeric min / max ticks
      ctx.fillStyle = "#4b5563";
      ctx.font = "10px system-ui,sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(tr.fmt(tr.maxV), padL - 5, yTop + 9);
      ctx.fillText(tr.fmt(tr.minV), padL - 5, yBot - 1);

      // Series title inside top-left
      ctx.fillStyle = tr.color;
      ctx.font = "600 10.5px system-ui,sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(tr.label, padL + 6, yTop + 11);

      // Plot line breaking cleanly across NaN (pre-bed free-fall frames)
      const span = Math.max(tr.maxV - tr.minV, 1e-4);
      ctx.strokeStyle = tr.color;
      ctx.lineWidth = 1.9;
      ctx.beginPath();
      let penDown = false;
      for (let i = 0; i < tr.vals.length; i++) {
        const v = tr.vals[i];
        if (!Number.isFinite(v)) {
          penDown = false;
          continue;
        }
        const x = padL + (i / nF) * pw;
        const y = yBot - Math.max(0, Math.min(1, (v - tr.minV) / span)) * (trackH - 4) - 2;
        if (!penDown) {
          ctx.moveTo(x, y);
          penDown = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    });

    // Vertical playhead across all 3 tracks
    const px = padL + (fi / nF) * pw;
    ctx.strokeStyle = "#1d1d1f";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + totalH);
    ctx.stroke();

    // Shared Time t (s) X-axis ticks & label (with clean bottom clearance)
    const xAxisY = padT + totalH + 11;
    ctx.fillStyle = "#374151";
    ctx.font = "10px system-ui,sans-serif";
    const t0 = frames[0].time_s || 0;
    const tMid = frames[Math.floor(nF / 2)].time_s || 0;
    const tEnd = frames[nF].time_s || 0;
    ctx.textAlign = "left";
    ctx.fillText(`${t0.toFixed(2)} s`, padL, xAxisY);
    ctx.textAlign = "center";
    ctx.fillText(`${tMid.toFixed(2)} s`, padL + pw * 0.5, xAxisY);
    ctx.textAlign = "right";
    ctx.fillText(`${tEnd.toFixed(2)} s`, padL + pw, xAxisY);

    ctx.fillStyle = "#1f2937";
    ctx.font = "600 10px system-ui,sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Physics Time t (s)", padL + pw * 0.5, ch - 3);
    ctx.textAlign = "left";

    const mf = frames[fi];
    const phiStr = mf.porosity != null ? mf.porosity.toFixed(2) : "—";
    const bedStr = mf.bed_height_mm != null ? `${mf.bed_height_mm.toFixed(2)} mm` : "—";
    if (this.dom.miniCurveLabel) {
      this.dom.miniCurveLabel.textContent = `Bed φ=${phiStr} · σ=${mf.stress_mpa.toFixed(1)} MPa · h=${bedStr}`;
    }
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
