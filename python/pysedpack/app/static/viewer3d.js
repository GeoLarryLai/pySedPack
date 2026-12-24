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
    this.platenEdges = null;
    this.loadArrows = null;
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
    this._bindCurveScrub();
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
    this.controls.addEventListener("start", () => { this._userMovedCam = true; });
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
      if (this.dom.miniHoriz?.parentElement) this._ro.observe(this.dom.miniHoriz.parentElement);
      if (this.dom.top) this._ro.observe(this.dom.top);
      if (this.dom.miniCurves?.parentElement) this._ro.observe(this.dom.miniCurves.parentElement);
    }
    this.resize();
    this.renderer.setAnimationLoop((now) => this._loop(now));
  }

  _dpr() {
    return Math.min(window.devicePixelRatio || 1, 2);
  }

  _syncMiniCanvas(cv) {
    if (!cv || !cv.parentElement) return false;
    const dpr = this._dpr();
    const w = Math.max(60, Math.floor(cv.parentElement.clientWidth * dpr));
    const h = Math.max(50, Math.floor(cv.parentElement.clientHeight * dpr));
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
      this._fitCameraForAspect();
    }
    const c1 = this._syncMiniCanvas(this.dom.miniSlice);
    const c3 = this._syncMiniCanvas(this.dom.miniHoriz);
    const c2 = this._syncMiniCanvas(this.dom.miniCurves);
    if ((c1 || c2 || c3) && this.meta) {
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

    if (this.dom.canvas3d) this.dom.canvas3d.hidden = show2dFull;
    if (this.dom.canvas2dFull) this.dom.canvas2dFull.hidden = !show2dFull;
    if (this.dom.midCol) this.dom.midCol.hidden = !showSliceMini;
    if (this.dom.miniCurvesPanel) this.dom.miniCurvesPanel.hidden = !showCurvesMini;
    if (this.dom.top) {
      const lay = showSliceMini && showCurvesMini ? "lay-3col"
        : showSliceMini ? "lay-2d"
        : showCurvesMini ? "lay-plots" : "lay-3d";
      this.dom.top.classList.remove("lay-3d", "lay-2d", "lay-plots", "lay-3col");
      this.dom.top.classList.add(lay);
    }
    // Re-measure after the grid reflows (twice: next frame and after layout settles).
    requestAnimationFrame(() => {
      this.resize();
      requestAnimationFrame(() => this.resize());
    });
  }

  setOptions(partial) {
    Object.assign(this.opts, partial);
    if (this.containerGroup) this.containerGroup.visible = this.opts.showContainer;
    if (this.platenMesh) this.platenMesh.visible = this.opts.showPlaten;
    if (!this.opts.showPlaten) {
      if (this.platenEdges) this.platenEdges.visible = false;
      if (this.loadArrows) this.loadArrows.visible = false;
    }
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
    // Translucent metallic-slate compressor platen slab + crisp dark outline + 5 crimson load arrows
    const slabT = Math.max(0.035 * H, 0.04);
    this.platenSlabT = slabT;
    const pGeo = new THREE.BoxGeometry(W * 0.99, slabT, D * 0.99);
    const pMat = new THREE.MeshStandardMaterial({
      color: 0x64748b, transparent: true, opacity: 0.60, metalness: 0.35, roughness: 0.42,
      depthWrite: false,
    });
    this.platenMesh = new THREE.Mesh(pGeo, pMat);
    this.platenMesh.visible = false;
    this.platenMesh.renderOrder = 5;
    this.shakeGroup.add(this.platenMesh);
    this.platenEdges = new THREE.LineSegments(
      new THREE.EdgesGeometry(pGeo),
      new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.95 }),
    );
    this.platenEdges.visible = false;
    this.platenEdges.renderOrder = 6;
    this.shakeGroup.add(this.platenEdges);

    this.loadArrows = new THREE.Group();
    const aLen = 0.11 * H;
    for (const [fx, fy] of [[0.5, 0.5], [0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8]]) {
      const arrow = new THREE.ArrowHelper(
        new THREE.Vector3(0, -1, 0), new THREE.Vector3(0, 0, 0), aLen, 0xb91c1c, 0.36 * aLen, 0.20 * aLen,
      );
      arrow.userData = { fx, fy };
      for (const part of [arrow.line, arrow.cone]) {
        part.material = part.material.clone();
        part.material.depthTest = false;
        part.material.transparent = true;
        part.renderOrder = 20;
      }
      arrow.line.material.linewidth = 2;
      this.loadArrows.add(arrow);
    }
    this.loadArrows.visible = false;
    this.shakeGroup.add(this.loadArrows);

    // 4. Slice plane indicator
    const sGeo = new THREE.PlaneGeometry(1, 1);
    const sMat = new THREE.MeshBasicMaterial({ color: 0x2b7bba, transparent: true, opacity: 0.24, side: THREE.DoubleSide, depthWrite: false, depthTest: false });
    this.slicePlaneMesh = new THREE.Mesh(sGeo, sMat);
    this.slicePlaneMesh.renderOrder = 30;
    // Draw the outline on top of grains/platen so the plane stays visible inside the sediment bed.
    const sBorder = new THREE.LineSegments(new THREE.EdgesGeometry(sGeo), new THREE.LineBasicMaterial({ color: 0x1d6fb8, depthTest: false, transparent: true }));
    sBorder.renderOrder = 31;
    this.slicePlaneMesh.add(sBorder);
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
    const m = this.slicePlaneMesh;
    if (this.opts.sliceAxis === "y") {
      m.scale.set(W, H, 1);
      m.rotation.set(0, 0, 0);
      m.position.set(0, H / 2, (0.5 - f) * D);
    } else if (this.opts.sliceAxis === "x") {
      m.scale.set(D, H, 1);
      m.rotation.set(0, Math.PI / 2, 0);
      m.position.set((f - 0.5) * W, H / 2, 0);
    } else {
      m.scale.set(W, D, 1);
      m.rotation.set(Math.PI / 2, 0, 0);
      m.position.set(0, this._zSlicePos(), 0);
    }
  }

  // Top of the sediment bed at frame fi (mm); falls back to the final compacted bed height.
  _bedTopHeight(fi = this.curFrame) {
    const H = this.meta?.container?.height_mm || 5.0;
    const frames = this.meta?.frames || [];
    let bed = NaN;
    const v = frames[fi]?.bed_height_mm;
    if (v != null && Number.isFinite(v) && v > 0) bed = v;
    if (!Number.isFinite(bed)) {
      for (let i = frames.length - 1; i >= 0; i--) {
        const b = frames[i].bed_height_mm;
        if (b != null && Number.isFinite(b) && b > 0) { bed = b; break; }
      }
    }
    if (!Number.isFinite(bed)) bed = 0.3 * H;
    return Math.min(Math.max(bed, 0.3), H);
  }

  // Z-axis slice position (mm): the 0..1 slider sweeps inside the sediment bed.
  _zSlicePos(fi = this.curFrame) {
    const bedH = this._bedTopHeight(fi);
    const f = Math.min(Math.max(this.opts.sliceFrac, 0), 1);
    return 0.08 * bedH + f * 0.88 * bedH;
  }

  // Narrow columns (Concept B 3-column / 2-column layouts) shrink the horizontal FOV,
  // so pull the camera back along its current view direction unless the user orbited/zoomed.
  _fitCameraForAspect() {
    if (!this.camera || !this.controls || !this.meta) return;
    const aspect = this.camera.aspect || 1;
    const factor = Math.max(1, Math.min(1.35, 1.0 / aspect));
    const prev = this._fitFactor || 1;
    if (this._userMovedCam) { this._fitFactor = factor; return; }
    if (Math.abs(factor - prev) < 1e-3) return;
    const off = this.camera.position.clone().sub(this.controls.target);
    off.multiplyScalar(factor / prev);
    this.camera.position.copy(this.controls.target).add(off);
    this._fitFactor = factor;
    this.controls.update();
  }

  setCameraPreset(preset) {
    if (!this.camera || !this.controls || !this.meta) return;
    this._userMovedCam = false;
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
    this._fitFactor = 1;
    this._fitCameraForAspect();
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
    // Phase advances 1.05 rad per frame so it oscillates calmly (~3 Hz at 18 fps).
    const c = this.meta.container;
    const W = c.width_mm || 2.4;
    const H = c.height_mm || 5.0;
    const vib = this.meta.timeline.vibration;
    const ph = fi * 1.05;
    const dx = 0.065 * W * Math.sin(ph);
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
    const H = c.height_mm || 5.0;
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
      if (this.platenEdges) this.platenEdges.visible = hasPlaten;
      if (this.loadArrows) this.loadArrows.visible = false;
      if (hasPlaten) {
        const slabT = this.platenSlabT || 0.07;
        const zb = mf.platen_z_mm;
        const zt = zb + slabT;
        this.platenMesh.position.set(0, zb + slabT / 2, 0);
        if (this.platenEdges) this.platenEdges.position.copy(this.platenMesh.position);
        if (this.loadArrows) {
          const aLen = 0.11 * H;
          const zTip = Math.min(zt + 0.004 * H, H);
          const zTail = Math.min(zt + aLen, H);
          const len = zTail - zTip;
          if (len > 0.2 * aLen) {
            this.loadArrows.visible = true;
            for (const arrow of this.loadArrows.children) {
              const { fx, fy } = arrow.userData;
              arrow.position.set(fx * W - W / 2, zTail, D / 2 - fy * D);
              arrow.setLength(len, 0.36 * aLen, 0.20 * aLen);
            }
          }
        }
      }
    }

    // Update HUD & playback readouts (honest physics time!)
    const stageLabel = mf.stage.charAt(0).toUpperCase() + mf.stage.slice(1);
    const tracks = mf.active_tracks || [mf.stage];
    const badgeTxt = tracks.includes("flow") && mf.stage === "settling" ? "Settling + Flow" : stageLabel;
    this.dom.stageBadge.textContent = `● ${badgeTxt}`;
    this.dom.stageBadge.style.background = mf.stage === "rest" ? "rgba(107,114,128,.92)" : "";
    this.dom.timeReadout.textContent = `t = ${mf.time_s.toFixed(3)} s · Frame ${fi + 1} / ${this.nFrames}`;
    this.dom.pbReadout.textContent = `${mf.time_s.toFixed(3)} s`;
    this.dom.slider.value = String(fi);

    if (this.opts.sliceAxis === "z") this._updateSlicePlaneTransform();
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

  _horizSliceZ() {
    // Same rule as video_export._horizontal_slice_z_mm: 40% of final bed height, clamped.
    const H = this.meta?.container?.height_mm || 5.0;
    let bed = NaN;
    const frames = this.meta?.frames || [];
    for (let i = frames.length - 1; i >= 0; i--) {
      const v = frames[i].bed_height_mm;
      if (v != null && Number.isFinite(v) && v > 0) { bed = v; break; }
    }
    if (!Number.isFinite(bed)) bed = 0.3 * H;
    const z = Math.round(0.40 * bed * 100) / 100;
    return Math.min(Math.max(z, 0.25), Math.max(0.25, 0.75 * H));
  }

  _draw2DSlice(fi) {
    if (!this.meta || !this.frameData) return;
    if (this._wantsMiniSlice()) {
      if (this.opts.sliceAxis === "z") {
        // Z slider drives the horizontal slice; the vertical panel stays at the mid Y plane.
        const D = this.meta.container.depth_mm || 2.4;
        this._drawSliceCanvas(fi, this.dom.miniSlice, "y", 0.5 * D);
        this._drawSliceCanvas(fi, this.dom.miniHoriz, "z", this._zSlicePos(fi));
      } else {
        const vAxis = this.opts.sliceAxis === "x" ? "x" : "y";
        this._drawSliceCanvas(fi, this.dom.miniSlice, vAxis, null);
        this._drawSliceCanvas(fi, this.dom.miniHoriz, "z", this._horizSliceZ());
      }
    }
    if (this.opts.viewMode === "2d") this._drawSliceCanvas(fi, this.dom.canvas2dFull, this.opts.sliceAxis, this.opts.sliceAxis === "z" ? this._zSlicePos(fi) : null);
  }

  _drawSliceCanvas(fi, cv, ax, fixedPos) {
    if (!cv) return;
    const c = this.meta.container;
    const W = c.width_mm || 2.4;
    const D = c.depth_mm || 2.4;
    const H = c.height_mm || 5.0;
    const perX = c.lateral === "periodic" || c.lateral === "periodic_x";
    const perY = c.lateral === "periodic";
    const axIdx = ax === "x" ? 0 : ax === "y" ? 1 : 2;
    const uIdx = ax === "x" ? 1 : 0;
    const vIdx = ax === "z" ? 1 : 2;
    const posSlice = fixedPos != null ? fixedPos : this.opts.sliceFrac * (ax === "x" ? W : ax === "y" ? D : H);

    const mf = this.meta.frames[fi];
    const phiTxt = mf && mf.porosity != null ? ` · φ=${mf.porosity.toFixed(2)}` : "";
    if (cv === this.dom.miniSlice) {
      if (this.dom.miniSliceTitle) this.dom.miniSliceTitle.textContent = "Vertical";
      if (this.dom.miniSliceLabel) {
        const midY = fixedPos != null && this.opts.sliceAxis === "z";
        this.dom.miniSliceLabel.textContent = `${ax.toUpperCase()} = ${midY ? "50" : Math.round(this.opts.sliceFrac * 100)}%${phiTxt}`;
      }
    }
    if (cv === this.dom.miniHoriz && this.dom.miniHorizLabel) {
      this.dom.miniHorizLabel.textContent = `Z = ${posSlice.toFixed(2)} mm${phiTxt}`;
    }

    const s = this.stride;
    const base = fi * this.nParticles * s;
    const fd = this.frameData;
    const pm = this.meta.poly_meshes;

    {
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

      // Compressor piston bar + 3 crimson downward arrows in vertical slices during compaction
      if (ax !== "z" && this.opts.showPlaten && mf && mf.platen_z_mm != null && Number.isFinite(mf.platen_z_mm)) {
        const pz = mf.platen_z_mm;
        const tBar = 0.03 * H;
        const yb = oy - pz * scale;
        const yt = oy - Math.min(pz + tBar, vMax) * scale;
        ctx.fillStyle = "rgba(71,85,105,0.85)";
        ctx.fillRect(ox, yt, uMax * scale, Math.max(2, yb - yt));
        ctx.strokeStyle = "#1e293b";
        ctx.lineWidth = 1.2;
        ctx.strokeRect(ox, yt, uMax * scale, Math.max(2, yb - yt));
        const aLen = 0.07 * H;
        const top = Math.min(pz + tBar + aLen, vMax);
        if (top - (pz + tBar) > 0.2 * aLen) {
          const y0 = oy - top * scale;
          const y1 = oy - (pz + tBar) * scale;
          const head = Math.max(5, Math.min(11, 0.32 * (y1 - y0)));
          ctx.strokeStyle = "#b91c1c";
          ctx.fillStyle = "#b91c1c";
          ctx.lineWidth = Math.max(2, 0.012 * cw);
          for (const fx of [0.22, 0.5, 0.78]) {
            const x = ox + fx * uMax * scale;
            ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1 - head * 0.8); ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(x, y1);
            ctx.lineTo(x - head * 0.5, y1 - head);
            ctx.lineTo(x + head * 0.5, y1 - head);
            ctx.closePath();
            ctx.fill();
          }
        }
      }
    }
  }

  _drawCurves(fi) {
    const cv = this.dom.miniCurves;
    if (!cv || !this.meta) return;
    const ctx = cv.getContext("2d");
    const dpr = this._dpr();
    const cw = cv.width / dpr;
    const ch = cv.height / dpr;
    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, cw, ch);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, cw, ch);

    const frames = this.meta.frames;
    if (!frames.length) { ctx.restore(); return; }

    const wide = cw >= 520;
    const padL = wide ? 62 : 50, padR = 10, padT = 4, padB = 34;
    const gap = 7;
    const pw = Math.max(40, cw - padL - padR);
    const totalH = Math.max(80, ch - padT - padB);
    const nTracks = 5;
    const trackH = Math.max(18, (totalH - (nTracks - 1) * gap) / nTracks);
    const nF = Math.max(1, frames.length - 1);
    this._curveGeom = { padL, pw, nF };

    const num = (v, d = 0) => (v != null && Number.isFinite(v) ? v : d);
    const times = frames.map((f) => num(f.timeline_t_s, num(f.time_s)));
    const tMax = Math.max(times[times.length - 1] || 0, 1e-3);
    const poros = frames.map((f) => (f.porosity != null && Number.isFinite(f.porosity) ? f.porosity : NaN));
    const perms = frames.map((f) => (f.permeability_md != null && Number.isFinite(f.permeability_md) && f.permeability_md > 0 ? f.permeability_md : NaN));
    const beds = frames.map((f) => (f.bed_height_mm != null && Number.isFinite(f.bed_height_mm) ? f.bed_height_mm : NaN));
    const axVals = frames.map((f) => num(f.accel_x_g));
    const azVals = frames.map((f) => num(f.accel_z_g));
    const szVals = frames.map((f) => num(f.stress_z_mpa, num(f.stress_mpa)));
    const sxVals = frames.map((f) => num(f.stress_x_mpa));
    const syVals = frames.map((f) => num(f.stress_y_mpa));

    const finitePoros = poros.filter(Number.isFinite);
    const pMin = finitePoros.length ? Math.max(0.0, Math.floor(Math.min(...finitePoros) * 10 - 0.5) / 10) : 0.0;
    const pMax = finitePoros.length ? Math.min(1.0, Math.ceil(Math.max(...finitePoros) * 10 + 0.5) / 10) : 0.6;
    const lp = perms.filter(Number.isFinite).map(Math.log10);
    let kLoLog = lp.length ? Math.floor(Math.min(...lp) - 0.15) : 1;
    let kHiLog = lp.length ? Math.ceil(Math.max(...lp) + 0.15) : 5;
    if (kHiLog - kLoLog < 1) kHiLog = kLoLog + 1;
    const finiteBeds = beds.filter(Number.isFinite);
    const bMax = finiteBeds.length ? Math.max(0.5, Math.max(...finiteBeds) * 1.12) : 2.0;
    const aAbsMax = Math.max(0.5, ...axVals.map(Math.abs), ...azVals.map(Math.abs));
    const aLim = Math.ceil(aAbsMax * 1.18 * 2) / 2;
    const sMax = Math.max(1.0, Math.max(...szVals, ...sxVals, ...syVals, 0) * 1.10);

    const C = { phi: "#0e7490", k: "#059669", bed: "#b45309", ax: "#ea580c", az: "#2563eb", sz: "#111827", sx: "#dc2626", sy: "#2563eb" };
    const fmtK = (v) => (v >= 1000 ? (v / 1000 >= 10 ? (v / 1000).toFixed(0) : (v / 1000).toFixed(1)) + "k" : v >= 10 ? v.toFixed(0) : v.toFixed(1));
    const tracks = [
      { label: "Porosity φ", col: C.phi, minV: pMin, maxV: Math.max(pMin + 0.1, pMax), fmt: (v) => v.toFixed(2),
        series: [{ vals: poros, color: C.phi, lw: 2.2 }] },
      { label: "Perm k (mD)", col: C.k, minV: kLoLog, maxV: kHiLog, log: true, fmt: (v) => fmtK(10 ** v),
        series: [{ vals: perms.map((v) => (Number.isFinite(v) ? Math.log10(v) : NaN)), color: C.k, lw: 2.2 }] },
      { label: "Bed h (mm)", col: C.bed, minV: 0.0, maxV: bMax, fmt: (v) => v.toFixed(1),
        series: [{ vals: beds, color: C.bed, lw: 2.2 }] },
      { label: "Shaking a (g)", col: C.ax, minV: -aLim, maxV: aLim, fmt: (v) => v.toFixed(1), zeroLine: true,
        legend: [["aₓ", C.ax], ["aᵣ", C.az]],
        series: [{ vals: axVals, color: C.ax, lw: 2.2 }, { vals: azVals, color: C.az, lw: 2.0 }] },
      { label: "Stress σ (MPa)", col: C.sz, minV: 0.0, maxV: sMax, fmt: (v) => v.toFixed(0),
        legend: [["σᵣ", C.sz], ["σₓ", C.sx], ["σᵧ", C.sy]],
        series: [{ vals: szVals, color: C.sz, lw: 2.3 }, { vals: sxVals, color: C.sx, lw: 2.1 }, { vals: syVals, color: C.sy, lw: 2.1 }] },
    ];
    // unicode subscripts fallback: use plain labels for legend clarity
    tracks[3].legend = [["ax", C.ax], ["az", C.az]];
    tracks[4].legend = [["σz", C.sz], ["σx", C.sx], ["σy", C.sy]];

    const tl = this.meta.timeline || {};
    const phaseCols = { settling: "#1f6b7d", flow: "#3b6790", vibration: "#9a6b2f", compaction: "#65568a", rest: "#6b7280" };
    const xOf = (i) => padL + ((times[i] - times[0]) / Math.max(tMax - times[0], 1e-9)) * pw;
    const innerTop = 3, innerBot = 3;

    const mf = frames[fi];
    const phiC = mf.porosity != null && Number.isFinite(mf.porosity) ? mf.porosity : NaN;
    const kC = perms[fi];
    const bedC = beds[fi];
    const sgn = (v) => (Math.abs(v) < 0.05 ? "0.0" : (v > 0 ? "+" : "") + v.toFixed(1));
    const badges = [
      { text: Number.isFinite(phiC) ? `φ = ${phiC.toFixed(2)}` : "φ = —", col: C.phi, left: false },
      { text: Number.isFinite(kC) ? `k = ${kC >= 1000 ? (kC / 1000).toFixed(1) + " D" : kC.toFixed(0) + " mD"}` : "k = —", col: C.k, left: false },
      { text: Number.isFinite(bedC) ? `h = ${bedC.toFixed(2)} mm` : "h = —", col: C.bed, left: true },
      { text: `ax = ${sgn(axVals[fi])}, az = ${sgn(azVals[fi])} g`, col: C.ax, left: false },
      { text: `σz = ${szVals[fi].toFixed(1)} MPa`, col: C.sz, left: false },
    ];

    const fsTick = wide ? 11 : 9.5;
    const fsLab = wide ? 12 : 10.5;
    const fsBadge = wide ? 11.5 : 10;

    tracks.forEach((tr, ti) => {
      const yTop = padT + ti * (trackH + gap);
      const yBot = yTop + trackH;
      ctx.fillStyle = "#fafaf8";
      ctx.fillRect(padL, yTop, pw, trackH);

      // Soft pastel phase shading
      ctx.save();
      ctx.beginPath(); ctx.rect(padL, yTop, pw, trackH); ctx.clip();
      ctx.globalAlpha = 0.07;
      for (const key of ["settling", "flow", "vibration", "compaction"]) {
        const seg = tl[key];
        if (!seg || !seg.enabled) continue;
        const xa = padL + ((Number(seg.t_start) || 0) - times[0]) / Math.max(tMax - times[0], 1e-9) * pw;
        const xb = padL + ((Number(seg.t_end) || 0) - times[0]) / Math.max(tMax - times[0], 1e-9) * pw;
        ctx.fillStyle = phaseCols[key];
        ctx.fillRect(Math.max(padL, xa), yTop, Math.min(padL + pw, xb) - Math.max(padL, xa), trackH);
      }
      ctx.restore();

      ctx.strokeStyle = "#e5e6e2";
      ctx.lineWidth = 1;
      ctx.strokeRect(padL + 0.5, yTop + 0.5, pw - 1, trackH - 1);

      const span = Math.max(tr.maxV - tr.minV, 1e-9);
      const yOf = (v) => yBot - innerBot - Math.max(0, Math.min(1, (v - tr.minV) / span)) * (trackH - innerTop - innerBot);

      // horizontal gridlines + y ticks
      ctx.font = `${fsTick}px system-ui,sans-serif`;
      ctx.textAlign = "right";
      ctx.fillStyle = "#60646c";
      const ticks = tr.log
        ? Array.from({ length: Math.round(tr.maxV - tr.minV) + 1 }, (_, k) => tr.minV + k).filter((_, k, a) => a.length <= 4 || k % Math.ceil(a.length / 4) === 0)
        : [tr.minV, (tr.minV + tr.maxV) / 2, tr.maxV];
      for (const tv of ticks) {
        const y = yOf(tv);
        ctx.strokeStyle = "#e5e6e2";
        ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
        ctx.fillText(tr.fmt(tv), padL - 5, Math.min(yBot - 1, Math.max(yTop + fsTick - 1, y + fsTick * 0.35)));
      }
      if (tr.zeroLine) {
        ctx.save();
        ctx.setLineDash([4, 3]);
        ctx.strokeStyle = "#b8bec8";
        ctx.beginPath(); ctx.moveTo(padL, yOf(0)); ctx.lineTo(padL + pw, yOf(0)); ctx.stroke();
        ctx.restore();
      }

      // curves
      ctx.save();
      ctx.beginPath(); ctx.rect(padL, yTop, pw, trackH); ctx.clip();
      ctx.lineJoin = "round";
      for (const s of tr.series) {
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.lw;
        ctx.beginPath();
        let penDown = false;
        for (let i = 0; i < s.vals.length; i++) {
          const v = s.vals[i];
          if (!Number.isFinite(v)) { penDown = false; continue; }
          const x = xOf(i);
          const y = yOf(v);
          if (!penDown) { ctx.moveTo(x, y); penDown = true; } else { ctx.lineTo(x, y); }
        }
        ctx.stroke();
      }
      ctx.restore();

      // rotated bold y label
      ctx.save();
      ctx.translate(wide ? 15 : 12, (yTop + yBot) / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.fillStyle = tr.col;
      ctx.font = `700 ${fsLab}px system-ui,sans-serif`;
      ctx.textAlign = "center";
      ctx.fillText(tr.label, 0, 0);
      ctx.restore();

      // legend (top-left)
      let lx = padL + 6;
      if (tr.legend) {
        ctx.font = `600 ${fsBadge - 0.5}px system-ui,sans-serif`;
        ctx.textAlign = "left";
        for (const [nm, col] of tr.legend) {
          ctx.strokeStyle = col; ctx.lineWidth = 2.4;
          ctx.beginPath(); ctx.moveTo(lx, yTop + 9); ctx.lineTo(lx + 14, yTop + 9); ctx.stroke();
          ctx.fillStyle = "#374151";
          ctx.fillText(nm, lx + 17, yTop + 12.5);
          lx += 17 + ctx.measureText(nm).width + 9;
        }
      }

      // live numeric badge
      const b = badges[ti];
      ctx.font = `700 ${fsBadge}px system-ui,sans-serif`;
      const bw = ctx.measureText(b.text).width + 10;
      const bh = fsBadge + 6;
      const bx = b.left ? lx + 2 : padL + pw - bw - 4;
      const by = yTop + 3;
      ctx.fillStyle = "rgba(250,250,248,0.88)";
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 4); else ctx.rect(bx, by, bw, bh);
      ctx.fill();
      ctx.fillStyle = b.col;
      ctx.textAlign = "left";
      ctx.fillText(b.text, bx + 5, by + bh - 5);
    });

    // crisp current-frame playhead across all tracks
    const px = xOf(Math.max(0, Math.min(frames.length - 1, fi)));
    ctx.strokeStyle = "rgba(29,29,31,0.88)";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    for (let ti = 0; ti < nTracks; ti++) {
      const yTop = padT + ti * (trackH + gap);
      ctx.moveTo(px, yTop); ctx.lineTo(px, yTop + trackH);
    }
    ctx.stroke();

    // x axis ticks in timeline seconds
    const xAxisY = padT + totalH + 14;
    ctx.fillStyle = "#4b5563";
    ctx.font = `${fsTick}px system-ui,sans-serif`;
    const t0 = times[0];
    for (const fr of [0, 0.25, 0.5, 0.75, 1]) {
      const t = t0 + fr * (tMax - t0);
      ctx.textAlign = fr === 0 ? "left" : fr === 1 ? "right" : "center";
      ctx.fillText(t.toFixed(2), padL + fr * pw, xAxisY);
    }
    ctx.fillStyle = "#1f2937";
    ctx.font = `700 ${fsLab}px system-ui,sans-serif`;
    ctx.textAlign = "center";
    ctx.fillText("Timeline t (s)", padL + pw * 0.5, ch - 4);
    ctx.textAlign = "left";
    ctx.restore();
  }

  _bindCurveScrub() {
    const cv = this.dom.miniCurves;
    if (!cv || cv._scrubBound) return;
    cv._scrubBound = true;
    const toFrame = (ev) => {
      const g = this._curveGeom;
      if (!g || !this.meta || this.nFrames <= 0) return null;
      const rect = cv.getBoundingClientRect();
      const x = ev.clientX - rect.left;
      const frames = this.meta.frames;
      const times = frames.map((f) => (f.timeline_t_s != null ? f.timeline_t_s : f.time_s) || 0);
      const t0 = times[0], t1 = Math.max(times[times.length - 1], t0 + 1e-9);
      const frac = Math.max(0, Math.min(1, (x - g.padL) / Math.max(g.pw, 1)));
      const t = t0 + frac * (t1 - t0);
      let best = 0, bd = Infinity;
      for (let i = 0; i < times.length; i++) {
        const d = Math.abs(times[i] - t);
        if (d < bd) { bd = d; best = i; }
      }
      return best;
    };
    let dragging = false;
    cv.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      dragging = true;
      cv.setPointerCapture?.(ev.pointerId);
      this.setPlaying(false);
      const f = toFrame(ev);
      if (f != null) this.seek(f);
      ev.preventDefault();
    });
    cv.addEventListener("pointermove", (ev) => {
      if (!dragging) return;
      const f = toFrame(ev);
      if (f != null) this.seek(f);
    });
    const end = (ev) => { dragging = false; try { cv.releasePointerCapture?.(ev.pointerId); } catch (_) {} };
    cv.addEventListener("pointerup", end);
    cv.addEventListener("pointercancel", end);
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
