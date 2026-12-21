// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// Interactive 4-track video-editor timeline for Tab 3 (Simulate).

const TRACK_META = [
  {
    key: "settling",
    name: "Settling",
    cls: "t-settling",
    lockedOn: true,
    icon: '<svg viewBox="0 0 24 24"><circle cx="8" cy="6" r="2.2"/><circle cx="16" cy="8" r="2"/><circle cx="11" cy="14" r="2.3"/><path d="M4 20h16"/></svg>',
  },
  {
    key: "flow",
    name: "Fluid Flow",
    cls: "t-flow",
    lockedOn: false,
    icon: '<svg viewBox="0 0 24 24"><path d="M3 8c3-2 6 2 9 0s6 2 9 0"/><path d="M3 14c3-2 6 2 9 0s6 2 9 0"/><path d="M18 11l3 3-3 3"/></svg>',
  },
  {
    key: "vibration",
    name: "Vibration",
    cls: "t-vibration",
    lockedOn: false,
    icon: '<svg viewBox="0 0 24 24"><path d="M3 12h3l2-6 4 12 3-9 2 3h4"/></svg>',
  },
  {
    key: "compaction",
    name: "Compaction",
    cls: "t-compaction",
    lockedOn: false,
    icon: '<svg viewBox="0 0 24 24"><path d="M4 5h16M12 5v8m-3-3l3 3 3-3M5 19h14"/></svg>',
  },
];

export class TimelineEditor {
  constructor(opts) {
    this.rulerEl = opts.rulerEl;
    this.lanesEl = opts.lanesEl;
    this.tipEl = opts.tipEl;
    this.durationEl = opts.durationEl;
    this.validEl = opts.validEl;
    this.snapChk = opts.snapChk;
    this.zoomLabel = opts.zoomLabel;
    this.onSelect = opts.onSelect;
    this.onCommit = opts.onCommit;

    this.timeline = null;
    this.selected = "settling";
    this.zoom = 1.0; // multiplier on pxPerSec
    this.snapStep = 0.01;
    this.drag = null;

    this._bindGlobal();
  }

  _bindGlobal() {
    window.addEventListener("pointermove", (e) => this._onPointerMove(e));
    window.addEventListener("pointerup", (e) => this._onPointerUp(e));
    window.addEventListener("keydown", (e) => {
      if (!this.timeline || document.getElementById("viewTimeline").hidden) return;
      if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
      if (e.key === "Escape" && this.drag) {
        this.timeline[this.drag.key].t_start = this.drag.origStart;
        this.timeline[this.drag.key].t_end = this.drag.origEnd;
        this.drag = null;
        this.tipEl.hidden = true;
        this.render();
      } else if (e.key === " ") {
        const meta = TRACK_META.find((m) => m.key === this.selected);
        if (meta && !meta.lockedOn) {
          e.preventDefault();
          this.toggleTrack(this.selected);
        }
      } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const delta = (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 0.05 : 0.01);
        const tr = this.timeline[this.selected];
        if (!tr) return;
        if (e.altKey) {
          tr.t_end = Math.max(tr.t_start + 0.02, +(tr.t_end + delta).toFixed(3));
        } else {
          const dur = tr.t_end - tr.t_start;
          const ns = Math.max(0, +(tr.t_start + delta).toFixed(3));
          tr.t_start = ns;
          tr.t_end = +(ns + dur).toFixed(3);
        }
        this.render();
        this.onCommit(`Move ${this.selected}`, structuredClone(this.timeline));
      }
    });
  }

  setZoom(factor) {
    this.zoom = Math.max(0.6, Math.min(2.5, factor));
    if (this.zoomLabel) this.zoomLabel.textContent = Math.round(this.zoom * 100) + "%";
    this.render();
  }

  setData(timeline, selected) {
    if (this.drag) return;
    this.timeline = timeline;
    if (selected) this.selected = selected;
    this.render();
  }

  getTotalDuration() {
    if (!this.timeline) return 0.3;
    let m = this.timeline.settling.t_end;
    for (const k of ["flow", "vibration", "compaction"]) {
      if (this.timeline[k].enabled) m = Math.max(m, this.timeline[k].t_end);
    }
    return m;
  }

  getMaxAxis() {
    return Math.max(0.35, Math.ceil((this.getTotalDuration() + 0.06) * 20) / 20);
  }

  getPxPerSec() {
    const w = Math.max(460, (this.rulerEl.clientWidth || 640) - 16);
    return (w / this.getMaxAxis()) * this.zoom;
  }

  _clipSummary(key, tr) {
    if (!tr.enabled) return "OFF";
    if (key === "settling") {
      if (tr.release_mode === "continuous") {
        const rate = tr.release_rate_per_s ? Math.round(tr.release_rate_per_s) + "/s" : "auto";
        return `Cont · ${rate}`;
      }
      return `Batch · ${tr.distribution_mode.replace("_", " ")}`;
    }
    if (key === "flow") return `${tr.flow} · ${Number(tr.velocity_m_s).toFixed(2)} m/s`;
    if (key === "vibration") return `${Number(tr.amplitude_g).toFixed(1)} g · ${Math.round(tr.frequency_hz)} Hz`;
    if (key === "compaction") return `${Math.round(tr.target_stress_mpa)} MPa · ${tr.mode}`;
    return "";
  }

  toggleTrack(key) {
    const meta = TRACK_META.find((m) => m.key === key);
    if (!meta || meta.lockedOn || !this.timeline) return;
    this.timeline[key].enabled = !this.timeline[key].enabled;
    this.selected = key;
    this.render();
    this.onSelect(key);
    this.onCommit(`Toggle ${meta.name}`, structuredClone(this.timeline));
  }

  _validate() {
    const tl = this.timeline;
    if (!tl) return { ok: true, msg: "✓ Ready" };
    if (
      tl.settling.release_mode === "continuous" &&
      tl.compaction.enabled &&
      tl.compaction.t_start < tl.settling.t_end - 1e-6
    ) {
      return { ok: false, msg: "✕ Continuous settling must end before Compaction starts" };
    }
    return { ok: true, msg: "✓ Valid timeline" };
  }

  render() {
    if (!this.timeline) return;
    const maxSec = this.getMaxAxis();
    const pps = this.getPxPerSec();
    const totalW = Math.ceil(maxSec * pps);

    this.durationEl.textContent = `Total: ${this.getTotalDuration().toFixed(2)} s`;
    const v = this._validate();
    this.validEl.textContent = v.msg;
    this.validEl.className = "status-chip " + (v.ok ? "ok" : "err");

    // Ruler ticks every 0.02 s, major every 0.10 s
    let rulerHtml = `<div style="position:relative;width:${totalW}px;height:100%">`;
    const step = 0.02;
    for (let t = 0; t <= maxSec + 1e-6; t = +(t + step).toFixed(4)) {
      const x = Math.round(t * pps);
      const isMajor = Math.abs(Math.round(t * 10) - t * 10) < 1e-4;
      rulerHtml += `<div class="tl-tick ${isMajor ? "major" : ""}" style="left:${x}px">${isMajor ? t.toFixed(1) + "s" : ""}</div>`;
    }
    rulerHtml += "</div>";
    this.rulerEl.innerHTML = rulerHtml;

    const gridBgPx = Math.max(8, Math.round(0.02 * pps));
    this.lanesEl.innerHTML = "";

    for (const meta of TRACK_META) {
      const tr = this.timeline[meta.key];
      const lane = document.createElement("div");
      lane.className = "tl-lane" + (this.selected === meta.key ? " selected" : "");

      const head = document.createElement("div");
      head.className = "tl-lane-head";
      head.innerHTML = `${meta.icon}<span class="tl-lane-name">${meta.name}</span>`;
      const tog = document.createElement("button");
      tog.type = "button";
      tog.className = "tl-toggle" + (tr.enabled ? " on" : "");
      tog.textContent = tr.enabled ? "✓" : "◌";
      tog.title = meta.lockedOn ? "Settling is always active" : (tr.enabled ? "Disable track" : "Enable track");
      if (meta.lockedOn) tog.disabled = true;
      tog.onclick = (e) => {
        e.stopPropagation();
        this.toggleTrack(meta.key);
      };
      head.appendChild(tog);
      head.onclick = () => {
        this.selected = meta.key;
        this.render();
        this.onSelect(meta.key);
      };

      const body = document.createElement("div");
      body.className = "tl-track-body";
      body.style.minWidth = totalW + "px";
      body.style.backgroundSize = `${gridBgPx}px 100%`;
      body.onclick = () => {
        this.selected = meta.key;
        this.render();
        this.onSelect(meta.key);
      };

      const clip = document.createElement("div");
      const leftPx = Math.round(tr.t_start * pps);
      const widthPx = Math.max(32, Math.round((tr.t_end - tr.t_start) * pps));
      clip.className = `tl-clip ${meta.cls}${tr.enabled ? "" : " off"}${this.selected === meta.key ? " sel" : ""}`;
      clip.style.left = leftPx + "px";
      clip.style.width = widthPx + "px";
      clip.innerHTML = `
        <div class="tl-handle left" data-edge="left"></div>
        <span class="tl-clip-label">${this._clipSummary(meta.key, tr)}</span>
        ${widthPx >= 135 ? `<span class="tl-clip-time">${tr.t_start.toFixed(2)}–${tr.t_end.toFixed(2)}s</span>` : ""}
        <div class="tl-handle right" data-edge="right"></div>
      `;

      clip.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        this.selected = meta.key;
        this.onSelect(meta.key);
        const edge = e.target.dataset?.edge || "move";
        this.drag = {
          key: meta.key,
          edge,
          startX: e.clientX,
          origStart: tr.t_start,
          origEnd: tr.t_end,
          pps,
          moved: false,
        };
        clip.setPointerCapture?.(e.pointerId);
        this.render();
      });

      body.appendChild(clip);
      lane.appendChild(head);
      lane.appendChild(body);
      this.lanesEl.appendChild(lane);
    }
  }

  _snap(val, free) {
    if (free || !this.snapChk?.checked) return +val.toFixed(3);
    return +(Math.round(val / this.snapStep) * this.snapStep).toFixed(3);
  }

  _onPointerMove(e) {
    if (!this.drag || !this.timeline) return;
    const dx = e.clientX - this.drag.startX;
    if (Math.abs(dx) > 2) this.drag.moved = true;
    const dt = dx / this.drag.pps;
    const tr = this.timeline[this.drag.key];
    const free = e.altKey;
    const minDur = 0.02;

    if (this.drag.edge === "move") {
      const dur = this.drag.origEnd - this.drag.origStart;
      const ns = Math.max(0, this._snap(this.drag.origStart + dt, free));
      tr.t_start = ns;
      tr.t_end = +(ns + dur).toFixed(3);
    } else if (this.drag.edge === "left") {
      const ns = Math.max(0, Math.min(this.drag.origEnd - minDur, this._snap(this.drag.origStart + dt, free)));
      tr.t_start = ns;
    } else if (this.drag.edge === "right") {
      const ne = Math.max(this.drag.origStart + minDur, this._snap(this.drag.origEnd + dt, free));
      tr.t_end = ne;
    }

    this.tipEl.hidden = false;
    this.tipEl.style.left = (e.clientX + 12) + "px";
    this.tipEl.style.top = (e.clientY - 26) + "px";
    this.tipEl.textContent = `${tr.t_start.toFixed(2)} – ${tr.t_end.toFixed(2)} s`;
    this.render();
    this.onSelect(this.drag.key);
  }

  _onPointerUp() {
    if (!this.drag) return;
    const d = this.drag;
    this.drag = null;
    this.tipEl.hidden = true;
    if (d.moved) {
      this.onCommit(`Edit ${d.key} timing`, structuredClone(this.timeline));
    }
  }
}
