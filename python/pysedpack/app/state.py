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
from ..deformation import BENT_PLATE_FACES, BENT_PLATE_SEG_EDGES, VERTS_PER_BENT_PLATE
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


def _clean_float_or_none(val: Any) -> float | None:
    try:
        f = float(val)
        return f if np.isfinite(f) else None
    except Exception:
        return None


def _quat_rotate_inv(q_wxyz: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Rotate (K, 3) points by inverse of unit quaternion (w, x, y, z)."""
    w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
    nrm = (w * w + x * x + y * y + z * z) ** 0.5
    if nrm < 1e-12:
        return pts
    w, x, y, z = w / nrm, -x / nrm, -y / nrm, -z / nrm
    # Rotation matrix from (w, x, y, z)
    R = np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return pts @ R.T


def _extract_poly_local_meshes(poly_geo: dict[str, Any], poly_start: int) -> dict[str, Any] | None:
    """Build compact static local-frame convex hull meshes (mm) for all polyhedra."""
    try:
        from scipy.spatial import ConvexHull
    except Exception:
        return None

    centers = np.asarray(poly_geo["centers_m"], dtype=np.float64).reshape(-1, 3)
    quats = np.asarray(poly_geo["quats"], dtype=np.float64).reshape(-1, 4)
    verts = np.asarray(poly_geo["vertices_m"], dtype=np.float64).reshape(-1, 3)
    offs = np.asarray(poly_geo["offsets"], dtype=np.int64)
    rounding = np.asarray(poly_geo.get("rounding_m", np.zeros(len(centers))), dtype=np.float64)
    habits = list(poly_geo.get("habits", []))

    meshes: list[dict[str, Any]] = []
    for j in range(len(centers)):
        v_world = verts[offs[j]:offs[j + 1]]
        if v_world.shape[0] < 4:
            meshes.append({"v": [], "f": [], "e": [], "h": habits[j] if j < len(habits) else "angular"})
            continue
        rel = v_world - centers[j]
        v_local = _quat_rotate_inv(quats[j], rel)
        # Inflate slightly by rounding radius so sphero-polyhedra render at true contact size
        rr = float(rounding[j]) if j < len(rounding) else 0.0
        if rr > 0.0:
            nrm = np.linalg.norm(v_local, axis=1, keepdims=True)
            v_local = v_local + np.where(nrm > 1e-12, v_local / np.maximum(nrm, 1e-12) * rr, 0.0)
        v_mm = v_local * 1e3
        try:
            hull = ConvexHull(v_mm)
            simplices = hull.simplices
            # Ensure outward winding relative to origin (0,0,0)
            faces: list[int] = []
            edge_set: set[tuple[int, int]] = set()
            for tri in simplices:
                i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
                p0, p1, p2 = v_mm[i0], v_mm[i1], v_mm[i2]
                normal = np.cross(p1 - p0, p2 - p0)
                if float(np.dot(normal, p0)) < 0.0:
                    i1, i2 = i2, i1
                faces.extend((i0, i1, i2))
                for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                    edge_set.add((a, b) if a < b else (b, a))
            edges: list[int] = []
            for a, b in sorted(edge_set):
                edges.extend((a, b))
            v_flat = [round(float(x), 4) for x in v_mm.reshape(-1)]
            meshes.append({
                "v": v_flat,
                "f": faces,
                "e": edges,
                "h": habits[j] if j < len(habits) else "angular",
            })
        except Exception:
            meshes.append({"v": [], "f": [], "e": [], "h": habits[j] if j < len(habits) else "angular"})

    return {"poly_start": int(poly_start), "meshes": meshes}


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
        self.deform_bin: bytes | None = None
        self.last_error: str | None = None
        self.doc_label: str = "Preset: Mature Quartz"
        self.loaded_app_config: bool = False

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
        self.deform_bin = None
        gc.collect()

    def build_simulation(self) -> tuple[Simulation, TimelineConfig]:
        s = self.config["setup"]
        if s.get("container_shape") == "cylinder":
            container = Container.cylinder(
                radius_mm=float(s.get("radius_mm", 1.4)),
                height_mm=float(s.get("height_mm", 5.0)),
            )
        else:
            container = Container.box(
                width_mm=float(s.get("width_mm", 2.4)),
                depth_mm=float(s.get("depth_mm", 2.4)),
                height_mm=float(s.get("height_mm", 5.0)),
                lateral=s.get("lateral", "fixed"),
                mode=s.get("mode", "3d"),
            )

        grains: list[GrainSpec] = []
        for g in self.config["grains"]:
            y_val = g.get("yield_mpa")
            shape = str(g.get("shape", "sphere"))
            habit = g.get("habit")
            if shape == "polyhedron" and not habit:
                habit = "subrounded"
            n_faces_raw = g.get("n_faces")
            n_faces = int(n_faces_raw) if n_faces_raw not in (None, "") else (8 if habit == "platy" else 12 if shape == "polyhedron" else None)
            rr_raw = g.get("rounding_ratio")
            if rr_raw in (None, ""):
                rr = {
                    "subangular": 0.08,
                    "subrounded": 0.14,
                    "rounded": 0.22,
                    "well_rounded": 0.28,
                    "platy": 0.04,
                }.get(str(habit or ""), 0.02)
            else:
                rr = float(rr_raw)
            ar_raw = g.get("aspect_ratio")
            ar = float(ar_raw) if ar_raw not in (None, "") else (5.5 if habit == "platy" else None)
            zr_raw = g.get("zingg_ratios")
            zr = (float(zr_raw[0]), float(zr_raw[1])) if isinstance(zr_raw, (list, tuple)) and len(zr_raw) == 2 else None

            grains.append(
                GrainSpec(
                    name=str(g.get("name", "quartz")),
                    fraction=float(g.get("fraction", 1.0)),
                    d50_um=float(g.get("d50_um", 260.0)),
                    sorting_phi=float(g.get("sorting_phi", 0.0)),
                    shape=shape,  # type: ignore[arg-type]
                    density_kg_m3=float(g.get("density_kg_m3", 2650.0)),
                    youngs_gpa=float(g.get("youngs_gpa", 70.0)),
                    friction=float(g.get("friction", 0.5)),
                    ductile_mode=g.get("ductile_mode", "none"),
                    yield_mpa=float(y_val) if y_val not in (None, "") else None,
                    n_faces=n_faces,
                    rounding_ratio=rr,
                    habit=str(habit) if habit else None,
                    aspect_ratio=ar,
                    zingg_ratios=zr,
                    deform_bend=bool(g.get("deform_bend", False)),
                    deform_flatten=bool(g.get("deform_flatten", False)),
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
                temperature_c=float(fl.get("temperature_c", 20.0)),
            )

        tl = TimelineConfig.from_dict(self.config["timeline"])
        tl.validate()

        sim = Simulation(
            grains=grains,
            container=container,
            fluid=fluid,
            n_grains=int(s.get("n_grains", 320)),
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

        # Frame payload: F * N * 9 float32: [x_mm, y_mm, z_mm, speed_m_s, active, qw, qx, qy, qz]
        stride = 9
        payload = np.zeros((n_frames, n_particles, stride), dtype="<f4")
        payload[:, :, 5] = 1.0  # default identity quaternion w=1
        meta_frames: list[dict[str, Any]] = []

        # Compute final polyhedra slot offset so partial continuous-release frames
        # map their spheres to [0 : n_sph_fi] and polyhedra to [poly_start : poly_start + n_pg_fi].
        n_poly = (
            len(run.polyhedra["centers_m"])
            if run.polyhedra is not None and len(run.polyhedra.get("centers_m", [])) > 0
            else 0
        )
        poly_start = max(0, n_particles - n_poly)

        # Hide bent-plate skeleton spheres from InstancedMesh (rendered as continuous bent plates instead)
        bent_sphere_ids: set[int] = set()
        for fr in frames:
            bp = fr.get("bent_plates")
            if bp and bp.get("sphere_ids"):
                bent_sphere_ids.update(int(x) for x in bp["sphere_ids"])
        bent_sphere_arr = np.asarray(sorted(bent_sphere_ids), dtype=np.int64) if bent_sphere_ids else None

        is_2d = run.container.mode == "2d"
        for fi, fr in enumerate(frames):
            pos_m = np.asarray(fr["positions_m"], dtype=np.float32).reshape(-1, 3)
            vel_m = np.asarray(fr.get("velocities_m_s", np.zeros_like(pos_m)), dtype=np.float32).reshape(-1, 3)
            act = np.asarray(fr.get("active", np.ones(pos_m.shape[0], dtype=np.uint8)), dtype=np.float32)
            quats = fr.get("quats")
            q_arr = np.asarray(quats, dtype=np.float32).reshape(-1, 4) if quats is not None else None
            k = min(pos_m.shape[0], n_particles)
            if k > 0:
                pos_mm = pos_m[:k] * np.float32(1e3)
                if is_2d:
                    # Map 2D (x, vertical=y, locked=z) -> 3D viewer (x, depth=z, vertical=y)
                    pos_view = np.empty_like(pos_mm)
                    pos_view[:, 0] = pos_mm[:, 0]
                    pos_view[:, 1] = pos_mm[:, 2]
                    pos_view[:, 2] = pos_mm[:, 1]
                else:
                    pos_view = pos_mm
                speed = np.linalg.norm(vel_m[:k], axis=1)
                act_f = (act[:k] > 0).astype(np.float32)

                if n_poly > 0:
                    pg_fi = fr.get("polyhedra")
                    if pg_fi is not None and "centers_m" in pg_fi:
                        n_pg_fi = min(len(pg_fi["centers_m"]), n_poly, k)
                        n_sph_fi = k - n_pg_fi
                    elif k == n_particles:
                        n_sph_fi = poly_start
                        n_pg_fi = n_poly
                    else:
                        n_sph_fi = min(k, poly_start)
                        n_pg_fi = max(0, k - n_sph_fi)
                else:
                    n_sph_fi = k
                    n_pg_fi = 0

                n_sph_dst = min(n_sph_fi, poly_start)
                if n_sph_dst > 0:
                    payload[fi, :n_sph_dst, 0:3] = pos_view[:n_sph_dst]
                    payload[fi, :n_sph_dst, 3] = speed[:n_sph_dst]
                    payload[fi, :n_sph_dst, 4] = act_f[:n_sph_dst]
                    if q_arr is not None:
                        kq_s = min(n_sph_dst, q_arr.shape[0])
                        if kq_s > 0:
                            payload[fi, :kq_s, 5:9] = q_arr[:kq_s]
                    if bent_sphere_arr is not None:
                        valid_bs = bent_sphere_arr[bent_sphere_arr < n_sph_dst]
                        if valid_bs.size > 0:
                            payload[fi, valid_bs, 4] = 0.0

                n_pg_dst = min(n_pg_fi, n_particles - poly_start)
                if n_pg_dst > 0:
                    p0 = poly_start
                    p1 = poly_start + n_pg_dst
                    s0 = n_sph_fi
                    s1 = n_sph_fi + n_pg_dst
                    payload[fi, p0:p1, 0:3] = pos_view[s0:s1]
                    payload[fi, p0:p1, 3] = speed[s0:s1]
                    payload[fi, p0:p1, 4] = act_f[s0:s1]
                    if q_arr is not None and s0 < q_arr.shape[0]:
                        kq_p = min(n_pg_dst, q_arr.shape[0] - s0)
                        if kq_p > 0:
                            payload[fi, p0:p0 + kq_p, 5:9] = q_arr[s0:s0 + kq_p]

            meta_frames.append(
                {
                    "step": int(fr.get("step", fi)),
                    "time_s": _clean_float(fr.get("time_s", 0.0)),
                    "timeline_t_s": _clean_float(fr.get("timeline_t_s", fr.get("time_s", 0.0))),
                    "stage": str(fr.get("stage", "settling")),
                    "active_tracks": list(fr.get("active_tracks", [str(fr.get("stage", "settling"))])),
                    "porosity": _clean_float_or_none(fr.get("porosity")),
                    "permeability_md": _clean_float_or_none(fr.get("permeability_md")),
                    "stress_mpa": _clean_float(fr.get("stress_mpa", 0.0)),
                    "stress_x_mpa": _clean_float(fr.get("stress_x_mpa", 0.0)),
                    "stress_y_mpa": _clean_float(fr.get("stress_y_mpa", 0.0)),
                    "stress_z_mpa": _clean_float(fr.get("stress_z_mpa", fr.get("stress_mpa", 0.0))),
                    "accel_x_g": _clean_float(fr.get("accel_x_g", 0.0)),
                    "accel_z_g": _clean_float(fr.get("accel_z_g", 0.0)),
                    "platen_z_mm": _clean_float(fr["platen_z_m"] * 1e3) if fr.get("platen_z_m") is not None else None,
                    "bed_height_mm": _clean_float_or_none(fr.get("bed_height_mm")),
                }
            )

        # Build binary buffer: magic(4) + hdr(16) + radii(4*N) + mat_ids(2*N + pad) + payload
        hdr = struct.pack("<4sIIII", b"SEDP", 2, n_particles, n_frames, stride)
        rad_bytes = radii_mm.tobytes()
        mat_bytes = mat_ids.tobytes()
        pad_len = (4 - (len(mat_bytes) % 4)) % 4
        self.frames_bin = hdr + rad_bytes + mat_bytes + bytes(pad_len) + payload.tobytes()

        poly_meshes = None
        if run.polyhedra is not None and len(run.polyhedra.get("centers_m", [])) > 0:
            n_poly = len(run.polyhedra["centers_m"])
            poly_start = max(0, n_particles - n_poly)
            poly_meshes = _extract_poly_local_meshes(run.polyhedra, poly_start)

        # Pack per-frame deformed meshes (Mode 1 bent plates + Mode 2 flattened polyhedra) into deform_bin
        deform_chunks: list[bytes] = []
        deform_offset = 0
        deform_meta: dict[str, Any] | None = None

        last_bp = last.get("bent_plates")
        if last_bp is not None and len(last_bp.get("mat_ids", [])) > 0:
            n_bp = int(len(last_bp["mat_ids"]))
            bp_verts = np.zeros((n_frames, n_bp, VERTS_PER_BENT_PLATE, 3), dtype="<f4")
            bp_act = np.zeros((n_frames, n_bp), dtype="<u1")
            for fi, fr in enumerate(frames):
                bp = fr.get("bent_plates")
                if bp is None:
                    continue
                v_m = np.asarray(bp["vertices_m"], dtype=np.float32)
                kb = min(v_m.shape[0], n_bp)
                if kb > 0:
                    bp_verts[fi, :kb] = v_m[:kb] * np.float32(1e3)
                    bp_act[fi, :kb] = 1
            v_bytes = bp_verts.tobytes()
            a_bytes = bp_act.tobytes()
            a_pad = (4 - (len(a_bytes) % 4)) % 4
            v_off = deform_offset
            deform_chunks.append(v_bytes)
            deform_offset += len(v_bytes)
            a_off = deform_offset
            deform_chunks.append(a_bytes + bytes(a_pad))
            deform_offset += len(a_bytes) + a_pad
            deform_meta = deform_meta or {}
            deform_meta["bent"] = {
                "n_plates": n_bp,
                "n_verts": VERTS_PER_BENT_PLATE,
                "faces": BENT_PLATE_FACES,
                "seg_edges": BENT_PLATE_SEG_EDGES,
                "mat_ids": [int(m) for m in last_bp["mat_ids"]],
                "verts_offset": v_off,
                "active_offset": a_off,
            }

        flatten_mids = {i for i, g in enumerate(self.config.get("grains", [])) if g.get("deform_flatten") and not g.get("deform_bend")}
        if flatten_mids and run.polyhedra is not None and len(run.polyhedra.get("centers_m", [])) > 0:
            p_mats = np.asarray(run.polyhedra["mat_ids"], dtype=np.int64)
            p_offs = np.asarray(run.polyhedra["offsets"], dtype=np.int64)
            flat_indices = [int(j) for j in range(len(p_mats)) if int(p_mats[j]) in flatten_mids]
            if flat_indices:
                v_counts = [int(p_offs[j + 1] - p_offs[j]) for j in flat_indices]
                total_fv = int(sum(v_counts))
                fv_arr = np.zeros((n_frames, total_fv, 3), dtype="<f4")
                w_mm = float(run.container.width_mm)
                d_mm = float(run.container.depth_mm)
                per_x = run.container.lateral in ("periodic", "periodic_x")
                per_y = run.container.lateral == "periodic"
                for fi, fr in enumerate(frames):
                    pg = fr.get("polyhedra")
                    if pg is None:
                        continue
                    c_m = np.asarray(pg["centers_m"], dtype=np.float32).reshape(-1, 3) * np.float32(1e3)
                    v_m = np.asarray(pg["vertices_m"], dtype=np.float32).reshape(-1, 3) * np.float32(1e3)
                    o_m = np.asarray(pg["offsets"], dtype=np.int64)
                    n_pf = len(c_m)
                    cur_v = 0
                    for idx_k, j in enumerate(flat_indices):
                        nv = v_counts[idx_k]
                        if j < n_pf and (o_m[j + 1] - o_m[j]) == nv:
                            vj = v_m[o_m[j]:o_m[j + 1]].copy()
                            if per_x or per_y:
                                cx, cy = float(c_m[j, 0]), float(c_m[j, 1])
                                if per_x and w_mm > 0:
                                    vj[:, 0] += (cx % w_mm) - cx
                                if per_y and d_mm > 0:
                                    vj[:, 1] += (cy % d_mm) - cy
                            fv_arr[fi, cur_v:cur_v + nv] = vj
                        cur_v += nv
                fv_bytes = fv_arr.tobytes()
                fv_off = deform_offset
                deform_chunks.append(fv_bytes)
                deform_offset += len(fv_bytes)
                deform_meta = deform_meta or {}
                deform_meta["flat_poly"] = {
                    "indices": flat_indices,
                    "vert_counts": v_counts,
                    "total_verts": total_fv,
                    "verts_offset": fv_off,
                }

        self.deform_bin = b"".join(deform_chunks) if deform_chunks else None

        grain_shapes = [
            {
                "name": g.get("name", "quartz"),
                "shape": g.get("shape", "sphere"),
                "habit": g.get("habit"),
                "deform_bend": bool(g.get("deform_bend", False)),
                "deform_flatten": bool(g.get("deform_flatten", False)),
            }
            for g in self.config.get("grains", [])
        ]

        self.frames_meta = {
            "n_particles": n_particles,
            "n_frames": n_frames,
            "stride": stride,
            "grain_names": list(run.grain_names) if run.grain_names else [g["name"] for g in self.config["grains"]],
            "grain_shapes": grain_shapes,
            "poly_meshes": poly_meshes,
            "deform": deform_meta,
            "deformation_metrics": dict(run.deformation_metrics or {}),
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
                bed_h_mm = float(np.percentile(pos_m[:, 2] + radii_m, 95.0)) * 1e3 if pos_m.shape[0] > 0 else float("nan")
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
                width_mm=float(c_dict.get("width_mm", 2.4)),
                depth_mm=float(c_dict.get("depth_mm", 2.4)),
                height_mm=float(c_dict.get("height_mm", 5.0)),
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
            self.loaded_app_config = self._restore_app_config(hdr.app_config)

    def _restore_app_config(self, cfg: Any) -> bool:
        """Restore Tab 2 parameters saved inside a .sedpack project (older files have none)."""
        if not isinstance(cfg, dict):
            return False
        restored = False
        for key in ("setup", "grains", "fluid", "timeline"):
            if key in cfg and cfg[key] is not None:
                self.config[key] = copy.deepcopy(cfg[key])
                restored = True
        pid = cfg.get("preset_id")
        if isinstance(pid, str) and pid:
            self.config["preset_id"] = pid
            self.preset_id = pid
            restored = True
        return restored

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
