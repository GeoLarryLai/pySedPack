# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""App session state, capability probe, Simulation builder, and compact binary frame packager."""

from __future__ import annotations

import copy
import gc
import importlib.util
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ..simulation import Simulation, SimulationRun, gpu_info
from ..snapshot import SedpackReader
from ..specs import Container, FluidSpec, GrainSpec
from ..timeline import TimelineConfig
from .presets import get_preset, list_presets
from .undo import UndoStack


def probe_capabilities() -> dict[str, Any]:
    has_mpl = importlib.util.find_spec("matplotlib") is not None
    has_ps = importlib.util.find_spec("porespy") is not None
    has_op = importlib.util.find_spec("openpnm") is not None
    has_pv = importlib.util.find_spec("pyvista") is not None
    has_ffmpeg = shutil.which("ffmpeg") is not None
    try:
        ginfo = gpu_info()
    except Exception:
        ginfo = None
    return {
        "matplotlib": {
            "ok": has_mpl,
            "hint": None if has_mpl else "pip install matplotlib",
        },
        "pnm": {
            "ok": has_ps and has_op,
            "hint": None if (has_ps and has_op) else "pip install porespy openpnm",
        },
        "pyvista": {
            "ok": has_pv,
            "hint": None if has_pv else "pip install pyvista",
        },
        "ffmpeg": {
            "ok": has_ffmpeg,
            "hint": None if has_ffmpeg else "Install ffmpeg on PATH for MP4 export",
        },
        "gpu": ginfo,
    }


def _clean_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


class AppState:
    def __init__(self, workdir: str | Path | None = None):
        self.workdir = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="pysedpack_app_"))
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.exports_dir = self.workdir / "exports"
        self.exports_dir.mkdir(parents=True, exist_ok=True)

        self.preset_id: str = "mature_quartz"
        self.config: dict[str, Any] = self._config_from_preset("mature_quartz")
        self.undo = UndoStack(limit=30)
        self.redo = UndoStack(limit=30)

        self.run: SimulationRun | None = None
        self.poroperm_result: dict[str, Any] | None = None
        self.frames_meta: dict[str, Any] | None = None
        self.frames_bin: bytes | None = None
        self.last_error: str | None = None
        self.doc_label: str = "Preset: Mature Quartz"

    @staticmethod
    def _config_from_preset(name: str) -> dict[str, Any]:
        p = get_preset(name)
        return {
            "preset_id": p["id"],
            "setup": p["setup"],
            "grains": p["grains"],
            "fluid": p["fluid"],
            "timeline": p["timeline"],
        }

    def snapshot_config(self) -> dict[str, Any]:
        return copy.deepcopy(self.config)

    def push_undo(self, label: str) -> None:
        self.undo.push(label, self.snapshot_config())
        self.redo.clear()

    def apply_config(self, new_cfg: dict[str, Any], label: str = "Edit settings") -> None:
        self.push_undo(label)
        for key in ("preset_id", "setup", "grains", "fluid", "timeline"):
            if key in new_cfg:
                self.config[key] = copy.deepcopy(new_cfg[key])

    def load_preset(self, name: str) -> None:
        self.push_undo(f"Preset: {name}")
        self.preset_id = name
        self.config = self._config_from_preset(name)
        self.doc_label = f"Preset: {get_preset(name)['name']}"
        self.clear_results()

    def reset_to_preset(self) -> None:
        self.push_undo("Reset")
        self.config = self._config_from_preset(self.preset_id)
        self.clear_results()

    def do_undo(self) -> str | None:
        item = self.undo.pop()
        if item is None:
            return None
        label, snap = item
        self.redo.push(label, self.snapshot_config())
        self.config = copy.deepcopy(snap)
        return label

    def do_redo(self) -> str | None:
        item = self.redo.pop()
        if item is None:
            return None
        label, snap = item
        self.undo.push(label, self.snapshot_config())
        self.config = copy.deepcopy(snap)
        return label

    def clear_results(self) -> None:
        self.run = None
        self.poroperm_result = None
        self.frames_meta = None
        self.frames_bin = None
        gc.collect()

    def build_simulation(self) -> tuple[Simulation, TimelineConfig]:
        s = self.config["setup"]
        if s.get("container_shape") == "cylinder":
            container = Container.cylinder(
                radius_mm=float(s.get("radius_mm", 1.6)),
                height_mm=float(s.get("height_mm", 5.5)),
            )
        else:
            container = Container.box(
                width_mm=float(s.get("width_mm", 3.0)),
                depth_mm=float(s.get("depth_mm", 3.0)),
                height_mm=float(s.get("height_mm", 5.5)),
                lateral=s.get("lateral", "fixed"),
                mode=s.get("mode", "3d"),
            )

        grains: list[GrainSpec] = []
        for g in self.config["grains"]:
            y_val = g.get("yield_mpa")
            grains.append(
                GrainSpec(
                    name=str(g.get("name", "quartz")),
                    fraction=float(g.get("fraction", 1.0)),
                    d50_um=float(g.get("d50_um", 250.0)),
                    sorting_phi=float(g.get("sorting_phi", 0.0)),
                    shape=g.get("shape", "sphere"),
                    density_kg_m3=float(g.get("density_kg_m3", 2650.0)),
                    youngs_gpa=float(g.get("youngs_gpa", 70.0)),
                    friction=float(g.get("friction", 0.5)),
                    ductile_mode=g.get("ductile_mode", "none"),
                    yield_mpa=float(y_val) if y_val not in (None, "") else None,
                )
            )
        if not grains:
            raise ValueError("At least one grain population is required")

        fl = self.config["fluid"]
        preset = fl.get("preset", "water")
        if preset == "vacuum" or not fl.get("enabled", True):
            fluid = FluidSpec.vacuum()
        elif preset == "air":
            fluid = FluidSpec.air(
                flow=fl.get("flow", "still"),
                velocity_m_s=(float(fl.get("velocity_m_s", 0.0)), 0.0, 0.0),
            )
        else:
            fluid = FluidSpec(
                name=str(preset),
                density_kg_m3=float(fl.get("density_kg_m3", 1000.0)),
                viscosity_pa_s=float(fl.get("viscosity_pa_s", 0.001002)),
                flow=fl.get("flow", "still"),
                velocity_m_s=(float(fl.get("velocity_m_s", 0.0)), 0.0, 0.0),
                enabled=bool(fl.get("enabled", True)),
                avg_velocity_mps=float(fl.get("velocity_m_s", 0.0)),
                lateral_drag=fl.get("lateral_drag", "open"),
            )

        tl = TimelineConfig.from_dict(self.config["timeline"])
        tl.validate()

        sim = Simulation(
            grains=grains,
            container=container,
            fluid=fluid,
            n_grains=int(s.get("n_grains", 200)),
            backend=s.get("backend", "auto"),
            precision=s.get("precision", "f32"),
            seed=int(s.get("seed", 42)),
        )
        return sim, tl

    def store_run(self, run: SimulationRun) -> None:
        self.clear_results()
        self.run = run
        self._pack_binary_frames(run)

    def _pack_binary_frames(self, run: SimulationRun) -> None:
        frames = run.frames
        if not frames:
            self.frames_meta = None
            self.frames_bin = None
            return

        n_particles = int(max(fr["positions_m"].shape[0] for fr in frames))
        n_frames = len(frames)

        # Static radii (mm) and mat_ids from the final (fullest) frame
        last = frames[-1]
        radii_mm = np.zeros(n_particles, dtype="<f4")
        mat_ids = np.zeros(n_particles, dtype="<u2")
        k_last = last["radii_m"].shape[0]
        if k_last > 0:
            radii_mm[:k_last] = (np.asarray(last["radii_m"], dtype=np.float32) * np.float32(1e3))[:n_particles]
            mat_ids[:k_last] = np.asarray(last["mat_ids"], dtype=np.uint16)[:n_particles]

        # Frame payload: F * N * 5 float32: [x_mm, y_mm, z_mm, speed_m_s, active]
        payload = np.zeros((n_frames, n_particles, 5), dtype="<f4")
        meta_frames: list[dict[str, Any]] = []

        is_2d = run.container.mode == "2d"
        for fi, fr in enumerate(frames):
            pos_m = np.asarray(fr["positions_m"], dtype=np.float32).reshape(-1, 3)
            vel_m = np.asarray(fr.get("velocities_m_s", np.zeros_like(pos_m)), dtype=np.float32).reshape(-1, 3)
            act = np.asarray(fr.get("active", np.ones(pos_m.shape[0], dtype=np.uint8)), dtype=np.float32)
            k = min(pos_m.shape[0], n_particles)
            if k > 0:
                pos_mm = pos_m[:k] * np.float32(1e3)
                if is_2d:
                    # Map 2D (x, vertical=y, locked=z) -> 3D viewer (x, depth=z, vertical=y)
                    payload[fi, :k, 0] = pos_mm[:, 0]
                    payload[fi, :k, 1] = pos_mm[:, 2]
                    payload[fi, :k, 2] = pos_mm[:, 1]
                else:
                    payload[fi, :k, 0:3] = pos_mm
                speed = np.linalg.norm(vel_m[:k], axis=1)
                payload[fi, :k, 3] = speed
                payload[fi, :k, 4] = (act[:k] > 0).astype(np.float32)

            meta_frames.append(
                {
                    "step": int(fr.get("step", fi)),
                    "time_s": _clean_float(fr.get("time_s", 0.0)),
                    "timeline_t_s": _clean_float(fr.get("timeline_t_s", fr.get("time_s", 0.0))),
                    "stage": str(fr.get("stage", "settling")),
                    "active_tracks": list(fr.get("active_tracks", [str(fr.get("stage", "settling"))])),
                    "porosity": _clean_float(fr.get("porosity", float("nan")), default=0.4),
                    "stress_mpa": _clean_float(fr.get("stress_mpa", 0.0)),
                    "platen_z_mm": _clean_float(fr["platen_z_m"] * 1e3) if fr.get("platen_z_m") is not None else None,
                    "bed_height_mm": _clean_float(fr.get("bed_height_mm", 0.0)),
                }
            )

        # Build binary buffer: magic(4) + hdr(16) + radii(4*N) + mat_ids(2*N + pad) + payload
        hdr = struct.pack("<4sIIII", b"SEDP", 1, n_particles, n_frames, 5)
        rad_bytes = radii_mm.tobytes()
        mat_bytes = mat_ids.tobytes()
        pad_len = (4 - (len(mat_bytes) % 4)) % 4
        self.frames_bin = hdr + rad_bytes + mat_bytes + (b"\x00" * pad_len) + payload.tobytes()

        self.frames_meta = {
            "n_particles": n_particles,
            "n_frames": n_frames,
            "grain_names": list(run.grain_names) if run.grain_names else [g["name"] for g in self.config["grains"]],
            "container": run.container.to_dict(),
            "timeline": copy.deepcopy(self.config["timeline"]),
            "frames": meta_frames,
            "max_speed_m_s": float(np.nanpercentile(payload[:, :, 3], 98.0)) if payload.size > 0 else 1.0,
        }

    def load_sedpack_file(self, path: Path) -> None:
        with SedpackReader(path) as reader:
            hdr = reader.header
            u = hdr.units
            frames: list[dict[str, Any]] = []
            radii_m = np.asarray(hdr.radii, dtype=np.float32) * np.float32(u.l0_m)
            mat_ids = np.asarray(hdr.mat_ids, dtype=np.uint16)
            for idx in range(reader.num_frames):
                fd = reader.read_frame(idx)
                pos_m = fd.pos_f32.astype(np.float32) * np.float32(u.l0_m)
                vel_m = fd.vel_f32.astype(np.float32) * np.float32(u.v0_m_s)
                s = fd.summary
                bed_h_mm = float(np.percentile(pos_m[:, 2] + radii_m, 95.0)) * 1e3 if pos_m.shape[0] > 0 else 0.0
                frames.append(
                    {
                        "step": s.step,
                        "time_s": float(s.time * u.t0_s),
                        "timeline_t_s": float(s.time * u.t0_s),
                        "stage": "compaction" if np.isfinite(s.platen_z) else "settling",
                        "active_tracks": ["compaction"] if np.isfinite(s.platen_z) else ["settling"],
                        "positions_m": pos_m,
                        "velocities_m_s": vel_m,
                        "radii_m": radii_m,
                        "mat_ids": mat_ids,
                        "active": fd.active,
                        "porosity": float(s.porosity),
                        "platen_z_m": float(s.platen_z * u.l0_m) if np.isfinite(s.platen_z) else None,
                        "stress_mpa": float(u.from_dim_stress_mpa(s.mean_stress_zz)),
                        "bed_height_mm": bed_h_mm,
                    }
                )
            if not frames:
                raise ValueError("The .sedpack file contains no frames")
            c_dict = hdr.container
            container = Container(
                shape=c_dict.get("shape", "box"),
                width_mm=float(c_dict.get("width_mm", 3.0)),
                depth_mm=float(c_dict.get("depth_mm", 3.0)),
                height_mm=float(c_dict.get("height_mm", 5.5)),
                radius_mm=c_dict.get("radius_mm"),
                lateral=c_dict.get("lateral", "fixed"),
                mode=c_dict.get("mode", "3d"),
            )
            last = frames[-1]
            fake_run = SimulationRun(
                units=u,
                container=container,
                precision=hdr.precision,
                step=int(last["step"]),
                time_s=float(last["time_s"]),
                positions_m=last["positions_m"].astype(np.float64),
                velocities_m_s=last["velocities_m_s"].astype(np.float64),
                radii_m=radii_m.astype(np.float64),
                summary=reader.read_frame_summary(reader.num_frames - 1),
                mat_ids=mat_ids,
                snapshot_path=path,
                grain_names=("quartz",),
                frames=frames,
            )
            self.store_run(fake_run)
            self.doc_label = f"Snapshot: {path.name}"

    def public_state(self) -> dict[str, Any]:
        run_summary = None
        if self.run is not None:
            run_summary = {
                "step": int(self.run.step),
                "time_s": _clean_float(self.run.time_s),
                "n_particles": int(self.run.positions_m.shape[0]),
                "n_frames": len(self.run.frames),
                "backend": self.run.active_backend,
                "bulk_porosity": _clean_float(self.run.bulk_porosity() if self.run.container.mode == "3d" else self.run.areal_void_fraction_2d()),
                "has_compaction": len(self.run.compaction_history) > 0,
                "container": self.run.container.to_dict(),
                "advisory": self.run.advisory,
            }
        return {
            "doc_label": self.doc_label,
            "presets": list_presets(),
            "config": self.config,
            "undo": self.undo.labels()[-8:],
            "redo": self.redo.labels()[-8:],
            "capabilities": probe_capabilities(),
            "run": run_summary,
            "poroperm": self.poroperm_result,
        }
