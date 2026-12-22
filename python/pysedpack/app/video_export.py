# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Self-contained H.264 MP4 & Separate-Parts ZIP Video Export Studio for pySedPack."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import shutil
import subprocess
from typing import Any, Callable
import zipfile

import numpy as np

from ..deformation import BENT_PLATE_FACES, slice_bent_plate_2d

from ..timeline import TimelineCancelled

RESOLUTION_MAP: dict[str, tuple[int, int]] = {
    "360p": (640, 360),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}

CAMERA_PRESETS: dict[str, tuple[float, float]] = {
    "iso": (-62.0, 24.0),
    "front": (-90.0, 4.0),
    "side": (0.0, 4.0),
    "top": (-90.0, 86.0),
}

VALID_LAYOUTS = ("3d_2d_plots", "3d_2d", "3d_plots")
VALID_PARTS = ("3d", "2d", "plots")
VALID_THEMES = ("light", "dark")
VALID_COLOR_BY = ("species", "grain_size", "elevation")
VALID_PACING = ("realtime", "equal")

MAT_HEX = ["#d9a74a", "#5f85a8", "#c97b5d", "#789c7e", "#9a89b4"]

STAGE_COLORS = {
    "settling": "#1f6b7d",
    "flow": "#3b6790",
    "vibration": "#9a6b2f",
    "compaction": "#65568a",
    "rest": "#6b7280",
}


@dataclass(frozen=True)
class VideoExportOptions:
    resolution: str = "720p"
    fps: int = 15
    pacing: str = "realtime"
    output_mode: str = "combined"
    layout: str = "3d_2d_plots"
    parts: tuple[str, ...] = ("3d", "2d", "plots")
    camera_preset: str = "current"
    azim: float = -62.0
    elev: float = 24.0
    turntable_deg: float = 0.0
    theme: str = "light"
    color_by: str = "species"
    show_flow_arrows: bool = True
    show_vibration_cues: bool = True
    show_bounding_box: bool = True
    show_scale_bar: bool = True
    show_time_badge: bool = True
    show_slice_line: bool = True
    slice_axis: str = "y"
    slice_frac: float = 0.5
    slice_thickness_mm: float = 0.03
    max_frames: int = 240
    figure_title: str | None = None

    def dimensions(self) -> tuple[int, int]:
        return RESOLUTION_MAP[self.resolution]

    def resolve_camera(self) -> tuple[float, float]:
        if self.camera_preset in CAMERA_PRESETS:
            return CAMERA_PRESETS[self.camera_preset]
        return (float(self.azim), float(self.elev))

    def validate(self) -> None:
        if self.resolution not in RESOLUTION_MAP:
            raise ValueError(f"Unsupported resolution: {self.resolution!r}. Choose from {list(RESOLUTION_MAP)}")
        if not (10 <= int(self.fps) <= 60):
            raise ValueError(f"fps must be between 10 and 60, got {self.fps}")
        if self.pacing not in VALID_PACING:
            raise ValueError(f"Unsupported pacing: {self.pacing!r}")
        if self.output_mode not in ("combined", "separate"):
            raise ValueError(f"Unsupported output_mode: {self.output_mode!r}")
        if self.layout not in VALID_LAYOUTS:
            raise ValueError(f"Unsupported layout: {self.layout!r}")
        if self.output_mode == "separate":
            if not self.parts:
                raise ValueError("Select at least one part for Separate MP4s export")
            for p in self.parts:
                if p not in VALID_PARTS:
                    raise ValueError(f"Unknown export part: {p!r}")
        if self.camera_preset not in ("current", "custom", *CAMERA_PRESETS.keys()):
            raise ValueError(f"Unknown camera_preset: {self.camera_preset!r}")
        if self.theme not in VALID_THEMES:
            raise ValueError(f"Unknown theme: {self.theme!r}")
        if self.color_by not in VALID_COLOR_BY:
            raise ValueError(f"Unknown color_by: {self.color_by!r}")
        if self.slice_axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid slice_axis: {self.slice_axis!r}")
        if not (0.05 <= float(self.slice_frac) <= 0.95):
            raise ValueError(f"slice_frac must be in [0.05, 0.95], got {self.slice_frac}")
        if not (0.0 <= float(self.slice_thickness_mm) <= 1.0):
            raise ValueError(f"slice_thickness_mm must be in [0.0, 1.0], got {self.slice_thickness_mm}")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "VideoExportOptions":
        d = dict(data or {})
        # Backward compatibility with legacy /api/export/mp4 payloads
        res = d.get("resolution")
        if res is None:
            w = int(d.get("width", 1280))
            if w <= 720:
                res = "360p"
            elif w >= 1800:
                res = "1080p"
            else:
                res = "720p"

        layout = d.get("layout")
        if layout is None:
            legacy_view = str(d.get("view", "3d_2d_plots"))
            if legacy_view == "3d_and_2d":
                layout = "3d_2d"
            elif legacy_view == "2d":
                d.setdefault("output_mode", "separate")
                d.setdefault("parts", ["2d"])
                layout = "3d_2d_plots"
            elif legacy_view in VALID_LAYOUTS:
                layout = legacy_view
            else:
                layout = "3d_2d_plots"

        raw_parts = d.get("parts", ("3d", "2d", "plots"))
        if isinstance(raw_parts, str):
            parts = tuple(p.strip() for p in raw_parts.split(",") if p.strip())
        else:
            parts = tuple(str(p) for p in raw_parts)

        opts = cls(
            resolution=str(res),
            fps=int(d.get("fps", 15)),
            pacing=str(d.get("pacing", "realtime")),
            output_mode=str(d.get("output_mode", "combined")),
            layout=str(layout),
            parts=parts,
            camera_preset=str(d.get("camera_preset", "current")),
            azim=float(d.get("azim", -62.0)),
            elev=float(d.get("elev", 24.0)),
            turntable_deg=float(d.get("turntable_deg", 0.0)),
            theme=str(d.get("theme", "light")),
            color_by=str(d.get("color_by", "species")),
            show_flow_arrows=bool(d.get("show_flow_arrows", True)),
            show_vibration_cues=bool(d.get("show_vibration_cues", True)),
            show_bounding_box=bool(d.get("show_bounding_box", True)),
            show_scale_bar=bool(d.get("show_scale_bar", True)),
            show_time_badge=bool(d.get("show_time_badge", True)),
            show_slice_line=bool(d.get("show_slice_line", True)),
            slice_axis=str(d.get("slice_axis", "y")),
            slice_frac=float(d.get("slice_frac", 0.5)),
            slice_thickness_mm=float(d.get("slice_thickness_mm", 0.03)),
            max_frames=int(d.get("max_frames", 240)),
            figure_title=(str(d["figure_title"]) if d.get("figure_title") else None),
        )
        opts.validate()
        return opts


def _select_frame_indices(frames: list[dict[str, Any]], pacing: str, max_frames: int) -> list[int]:
    n = len(frames)
    if n <= 1:
        return [0] if n == 1 else []
    target = max(2, min(n, max_frames))

    if pacing == "equal":
        # Group contiguous frames by primary stage label and allocate equal frame counts per group.
        groups: list[list[int]] = []
        last_stage: str | None = None
        for i, fr in enumerate(frames):
            st = str(fr.get("stage", "settling"))
            if st != last_stage or not groups:
                groups.append([i])
                last_stage = st
            else:
                groups[-1].append(i)
        per_group = max(2, target // max(1, len(groups)))
        indices: list[int] = []
        for g in groups:
            if len(g) <= per_group:
                # Upsample short stages slightly so they are never blink-and-miss
                pick = np.linspace(0, len(g) - 1, per_group)
                indices.extend(g[int(round(x))] for x in pick)
            else:
                pick = np.linspace(0, len(g) - 1, per_group)
                indices.extend(g[int(round(x))] for x in pick)
        return indices

    # Real-time: evenly sample across timeline_t_s
    if n <= target:
        return list(range(n))
    return [int(round(x)) for x in np.linspace(0, n - 1, target)]


def _is_flow_active(frame: dict[str, Any], timeline_cfg: dict[str, Any] | None) -> bool:
    tracks = frame.get("active_tracks") or []
    if "flow" in tracks:
        return True
    if not timeline_cfg:
        return False
    fl = timeline_cfg.get("flow") or {}
    if not fl.get("enabled"):
        return False
    t = float(frame.get("timeline_t_s", frame.get("time_s", 0.0)))
    return float(fl.get("t_start", 0.0)) - 1e-9 <= t <= float(fl.get("t_end", 0.0)) + 1e-9


def _is_vibration_active(frame: dict[str, Any], timeline_cfg: dict[str, Any] | None) -> bool:
    vb = (timeline_cfg or {}).get("vibration") or {}
    tracks = frame.get("active_tracks") or [frame.get("stage", "settling")]
    if "vibration" in tracks:
        return bool(vb.get("enabled", True))
    if not vb.get("enabled"):
        return False
    t = float(frame.get("timeline_t_s", frame.get("time_s", 0.0)))
    return float(vb.get("t_start", 0.0)) - 1e-9 <= t <= float(vb.get("t_end", 0.0)) + 1e-9


def _vibration_has_vertical(vb: dict[str, Any]) -> bool:
    return float(vb.get("vertical_ratio", 0.0) or 0.0) > 0.0 or str(vb.get("axis", "horizontal")) in ("vertical", "3d", "shear_3d")


def _vibration_shake_mm(
    frame: dict[str, Any],
    timeline_cfg: dict[str, Any] | None,
    visual_idx: int,
    w: float,
    h: float,
) -> tuple[float, float]:
    """Purely visual container-shake offset (dx, dz) in mm; (0, 0) outside Vibration frames.

    The phase advances 1.05 rad per output frame so the shake oscillates calmly (~3 Hz at 18 fps).
    Stored grain coordinates are never modified.
    """
    if not _is_vibration_active(frame, timeline_cfg):
        return (0.0, 0.0)
    vb = (timeline_cfg or {}).get("vibration") or {}
    ph = float(visual_idx) * 1.05
    dx = 0.065 * w * float(np.sin(ph))
    if _vibration_has_vertical(vb):
        vr = max(float(vb.get("vertical_ratio", 0.0) or 0.0), 0.6 if str(vb.get("axis")) == "vertical" else 0.0)
    else:
        vr = 0.0
    dz = 0.03 * h * vr * float(np.sin(ph + 1.1))
    return (dx, dz)


def _draw_vibration_arrows(ax: Any, w: float, d: float, h: float, vertical: bool) -> None:
    """Muted amber double-headed arrows under the container base (screen-space overlay)."""
    style = {"arrowstyle": "<->", "color": STAGE_COLORS["vibration"], "lw": 2.6, "mutation_scale": 22, "shrinkA": 0, "shrinkB": 0}
    ax.annotate("", xy=(0.60, 0.035), xytext=(0.32, 0.035), xycoords="axes fraction", arrowprops=style, annotation_clip=False)
    if vertical:
        ax.annotate("", xy=(0.68, 0.105), xytext=(0.68, 0.005), xycoords="axes fraction", arrowprops=style, annotation_clip=False)


def _stage_label(frame: dict[str, Any], timeline_cfg: dict[str, Any] | None) -> tuple[str, str]:
    st = str(frame.get("stage", "settling"))
    flow_on = _is_flow_active(frame, timeline_cfg)
    if st == "settling" and flow_on:
        return "Settling + Flow", STAGE_COLORS["flow"]
    label = st.replace("_", " ").title()
    return label, STAGE_COLORS.get(st, "#1f6b7d")


def _theme_tokens(theme: str) -> dict[str, str]:
    if theme == "dark":
        return {
            "fig_bg": "#15181e",
            "panel_bg": "#1c2028",
            "ink": "#eef1f5",
            "mute": "#9aa3b2",
            "grid": "#2d3340",
            "box": "#6b7688",
            "epoxy": "#194d78",
            "edge": "#111317",
            "badge_bg": "#101318",
        }
    return {
        "fig_bg": "#ffffff",
        "panel_bg": "#fafaf8",
        "ink": "#1d1d1f",
        "mute": "#60646c",
        "grid": "#e5e6e2",
        "box": "#7d8590",
        "epoxy": "#2b7bba",
        "edge": "#26282b",
        "badge_bg": "#1d1d1f",
    }


def _grain_colors(
    pos_mm: np.ndarray,
    rad_mm: np.ndarray,
    mat_ids: np.ndarray,
    color_by: str,
    r_range: tuple[float, float],
    z_max_mm: float,
    cmap_size: Any,
    cmap_elev: Any,
) -> list[Any]:
    n = pos_mm.shape[0]
    if n == 0:
        return []
    if color_by == "grain_size":
        r_lo, r_hi = r_range
        span = max(r_hi - r_lo, 1e-6)
        u = np.clip((rad_mm - r_lo) / span, 0.0, 1.0)
        return [cmap_size(float(v)) for v in u]
    if color_by == "elevation":
        z_hi = max(z_max_mm, 1e-3)
        u = np.clip(pos_mm[:, 2] / z_hi, 0.0, 1.0)
        return [cmap_elev(float(v)) for v in u]
    return [MAT_HEX[int(m) % len(MAT_HEX)] for m in mat_ids]


def _wrap_periodic(pos_mm: np.ndarray, w_mm: float, d_mm: float, periodic: bool | str) -> np.ndarray:
    if not periodic or pos_mm.shape[0] == 0:
        return pos_mm
    per_x = periodic is True or periodic in ("periodic", "periodic_x")
    per_y = periodic is True or periodic == "periodic"
    if not (per_x or per_y):
        return pos_mm
    out = pos_mm.copy()
    if per_x and w_mm > 0:
        out[:, 0] = np.mod(out[:, 0], w_mm)
    if per_y and d_mm > 0:
        out[:, 1] = np.mod(out[:, 1], d_mm)
    return out


def _draw_box_wireframe(
    ax: Any, w: float, d: float, h: float, color: str, is_cyl: bool, rad: float, dx: float = 0.0, dz: float = 0.0
) -> None:
    if is_cyl:
        theta = np.linspace(0.0, 2.0 * np.pi, 48)
        cx, cy = 0.5 * w, 0.5 * d
        xs = cx + rad * np.cos(theta)
        ys = cy + rad * np.sin(theta)
        ax.plot(xs + dx, ys, np.full_like(xs, dz), color=color, lw=0.9, alpha=0.75)
        ax.plot(xs + dx, ys, np.full_like(xs, h + dz), color=color, lw=0.9, alpha=0.55)
        for ang in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
            px, py = cx + rad * np.cos(ang), cy + rad * np.sin(ang)
            ax.plot([px + dx, px + dx], [py, py], [dz, h + dz], color=color, lw=0.8, alpha=0.45)
        return

    corners = [
        (0, 0, 0), (w, 0, 0), (w, d, 0), (0, d, 0),
        (0, 0, h), (w, 0, h), (w, d, h), (0, d, h),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in edges:
        xa, ya, za = corners[a]
        xb, yb, zb = corners[b]
        xa, xb, za, zb = xa + dx, xb + dx, za + dz, zb + dz
        ax.plot([xa, xb], [ya, yb], [za, zb], color=color, lw=0.9, alpha=0.65)



def _poly_slice_polygon(v_mm: np.ndarray, ax_idx: int, slice_val: float, u_idx: int, v_idx: int) -> np.ndarray | None:
    """Intersect a convex polyhedron's vertices (mm) with axis-aligned plane; return ordered 2D (u, v) polygon."""
    if v_mm.shape[0] < 4:
        return None
    d = v_mm[:, ax_idx] - slice_val
    if float(np.min(d)) > 0.0 or float(np.max(d)) < 0.0:
        return None
    pts: list[tuple[float, float]] = []
    # Intersect all vertex pairs crossing the plane (fast for <=24 vertices)
    n = v_mm.shape[0]
    for i in range(n):
        di = float(d[i])
        if abs(di) < 1e-9:
            pts.append((float(v_mm[i, u_idx]), float(v_mm[i, v_idx])))
        for j in range(i + 1, n):
            dj = float(d[j])
            if (di < 0.0 and dj > 0.0) or (di > 0.0 and dj < 0.0):
                t = -di / (dj - di)
                pu = float(v_mm[i, u_idx] + t * (v_mm[j, u_idx] - v_mm[i, u_idx]))
                pv = float(v_mm[i, v_idx] + t * (v_mm[j, v_idx] - v_mm[i, v_idx]))
                pts.append((pu, pv))
    if len(pts) < 3:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(arr)
        return arr[hull.vertices]
    except Exception:
        c = arr.mean(axis=0)
        ang = np.arctan2(arr[:, 1] - c[1], arr[:, 0] - c[0])
        return arr[np.argsort(ang)]


def _hull_2d(pts: list[tuple[float, float]]) -> np.ndarray | None:
    if len(pts) < 3:
        return None
    arr = np.asarray(pts, dtype=np.float64)
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(arr)
        return arr[hull.vertices]
    except Exception:
        c = arr.mean(axis=0)
        ang = np.arctan2(arr[:, 1] - c[1], arr[:, 0] - c[0])
        return arr[np.argsort(ang)]


def _plane_cross_points(v_mm: np.ndarray, ax_idx: int, plane: float, u_idx: int, v_idx: int) -> list[tuple[float, float]]:
    """Points where vertex-pair segments of a convex polyhedron cross coord[ax_idx] == plane."""
    d = v_mm[:, ax_idx] - plane
    n = v_mm.shape[0]
    pts: list[tuple[float, float]] = []
    for i in range(n):
        di = float(d[i])
        for j in range(i + 1, n):
            dj = float(d[j])
            if (di < 0.0 and dj > 0.0) or (di > 0.0 and dj < 0.0):
                t = -di / (dj - di)
                pts.append((
                    float(v_mm[i, u_idx] + t * (v_mm[j, u_idx] - v_mm[i, u_idx])),
                    float(v_mm[i, v_idx] + t * (v_mm[j, v_idx] - v_mm[i, v_idx])),
                ))
    return pts


def _convex_slab_points(v_mm: np.ndarray, ax_idx: int, lo: float, hi: float, u_idx: int, v_idx: int) -> list[tuple[float, float]]:
    a = v_mm[:, ax_idx]
    inside = (a >= lo) & (a <= hi)
    pts = [(float(v_mm[i, u_idx]), float(v_mm[i, v_idx])) for i in np.flatnonzero(inside)]
    pts += _plane_cross_points(v_mm, ax_idx, lo, u_idx, v_idx)
    pts += _plane_cross_points(v_mm, ax_idx, hi, u_idx, v_idx)
    return pts


def _poly_slab_polygon(
    v_mm: np.ndarray, ax_idx: int, slice_val: float, half_t: float, u_idx: int, v_idx: int
) -> np.ndarray | None:
    """Orthographic projection of the convex polyhedron clipped to the slab [slice-half_t, slice+half_t].

    Exact for a convex polyhedron: the projected vertices are the polyhedron vertices inside the
    slab plus all edge crossings of the two slab faces; their 2D convex hull is the projection.
    half_t <= 1e-6 falls back to the zero-thickness plane cut.
    """
    if half_t <= 1e-6:
        return _poly_slice_polygon(v_mm, ax_idx, slice_val, u_idx, v_idx)
    if v_mm.shape[0] < 4:
        return None
    lo = slice_val - half_t
    hi = slice_val + half_t
    a = v_mm[:, ax_idx]
    if float(a.max()) < lo or float(a.min()) > hi:
        return None
    return _hull_2d(_convex_slab_points(v_mm, ax_idx, lo, hi, u_idx, v_idx))


def _bent_plate_slab_polygons(
    verts_mm: np.ndarray, ax_idx: int, slice_pos: float, half_t: float, u_idx: int, v_idx: int
) -> list[np.ndarray]:
    """Slab projection of a bent plate, one polygon per convex 8-vertex prism segment."""
    if half_t <= 1e-6:
        return slice_bent_plate_2d(verts_mm, ax_idx, slice_pos, u_idx, v_idx)
    polys: list[np.ndarray] = []
    if verts_mm.shape[0] < 36:
        return polys
    lo = slice_pos - half_t
    hi = slice_pos + half_t
    for sgi in range(8):
        seg = verts_mm[sgi * 4:(sgi + 2) * 4]
        a = seg[:, ax_idx]
        if float(a.max()) < lo or float(a.min()) > hi:
            continue
        poly = _hull_2d(_convex_slab_points(seg, ax_idx, lo, hi, u_idx, v_idx))
        if poly is None or poly.shape[0] < 3:
            continue
        u_o, v_o = poly[:, 0], poly[:, 1]
        area2 = abs(float(np.dot(u_o, np.roll(v_o, -1)) - np.dot(v_o, np.roll(u_o, -1))))
        if area2 < 4e-5:
            continue
        polys.append(poly)
    return polys


def _thickness_label(t_mm: float) -> str:
    t = float(t_mm)
    if t <= 1e-6:
        return ""
    if t < 0.1:
        return f"{t * 1000.0:.0f} \u03bcm"
    return f"{t:.2f} mm"


def _draw_3d_panel(
    ax: Any,
    frame: dict[str, Any],
    *,
    container_mm: tuple[float, float, float],
    is_cyl: bool,
    cyl_r_mm: float,
    periodic: bool,
    opts: VideoExportOptions,
    azim: float,
    elev: float,
    tokens: dict[str, str],
    timeline_cfg: dict[str, Any] | None,
    r_range: tuple[float, float],
    cmap_size: Any,
    cmap_elev: Any,
    px_height: int,
    visual_idx: int = 0,
    zoom: float = 1.0,
    horiz_slice_z_mm: float | None = None,
) -> None:
    w, d, h = container_mm
    ax.set_facecolor(tokens["panel_bg"])
    ax.set_xlim(0.0, w)
    ax.set_ylim(0.0, d)
    ax.set_zlim(0.0, h)
    ax.set_box_aspect((w, d, h), zoom=zoom)
    # Visual container shake during Vibration frames (render-time only)
    shake_dx, shake_dz = (0.0, 0.0)
    vib_on = bool(opts.show_vibration_cues and _is_vibration_active(frame, timeline_cfg))
    if vib_on:
        shake_dx, shake_dz = _vibration_shake_mm(frame, timeline_cfg, visual_idx, w, h)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()

    shake_vec = np.array([shake_dx, 0.0, shake_dz], dtype=np.float64)
    if opts.show_bounding_box:
        _draw_box_wireframe(ax, w, d, h, tokens["box"], is_cyl, cyl_r_mm, shake_dx, shake_dz)

    pos_m = np.asarray(frame["positions_m"], dtype=np.float64)
    rad_m = np.asarray(frame["radii_m"], dtype=np.float64)
    mat_ids = np.asarray(frame["mat_ids"], dtype=np.int32)
    pos_mm = _wrap_periodic(pos_m * 1e3, w, d, periodic)
    rad_mm = rad_m * 1e3

    poly = frame.get("polyhedra")
    drew_poly = False
    # Quartz polyhedra and bent mica plates share ONE Poly3DCollection so
    # mplot3d depth-sorts every triangle together (separate collections are
    # sorted by one aggregate depth each and flip in front of each other).
    all_faces: list[Any] = []
    face_cols: list[Any] = []
    if poly is not None and len(poly.get("centers_m", [])) > 0:
        try:
            from scipy.spatial import ConvexHull

            p_centers = np.asarray(poly["centers_m"], dtype=np.float64).reshape(-1, 3) * 1e3
            p_verts = np.asarray(poly["vertices_m"], dtype=np.float64).reshape(-1, 3) * 1e3
            p_offs = np.asarray(poly["offsets"], dtype=np.int64)
            p_eqr = np.asarray(poly["eq_radii_m"], dtype=np.float64) * 1e3
            p_mats = np.asarray(poly["mat_ids"], dtype=np.int32)
            p_wrapped = _wrap_periodic(p_centers, w, d, periodic)
            p_cols = _grain_colors(p_wrapped, p_eqr, p_mats, opts.color_by, r_range, h, cmap_size, cmap_elev)

            for j in range(len(p_centers)):
                vj = p_verts[p_offs[j]:p_offs[j + 1]]
                if vj.shape[0] < 4:
                    continue
                shift = p_wrapped[j] - p_centers[j]
                vj_w = vj + shift + shake_vec
                try:
                    hull = ConvexHull(vj_w)
                except Exception:
                    continue
                col_j = p_cols[j]
                for simp in hull.simplices:
                    all_faces.append(vj_w[simp])
                    face_cols.append(col_j)
            if all_faces:
                drew_poly = True
        except Exception:
            drew_poly = False
            all_faces = []
            face_cols = []

    bent = frame.get("bent_plates")
    drew_bent = False
    if bent is not None and len(bent.get("mat_ids", [])) > 0:
        n_before_bent = len(all_faces)
        try:
            bp_v = np.asarray(bent["vertices_m"], dtype=np.float64) * 1e3
            bp_m = np.asarray(bent["mat_ids"], dtype=np.int32)
            bp_faces = []
            bp_cols = []
            tri_idx = np.asarray(BENT_PLATE_FACES, dtype=np.int64).reshape(-1, 3)
            per_x = periodic is True or periodic in ("periodic", "periodic_x")
            per_y = periodic is True or periodic == "periodic"
            for bi in range(bp_v.shape[0]):
                col_b = MAT_HEX[int(bp_m[bi]) % len(MAT_HEX)]
                vb0 = bp_v[bi]
                shifts = [(0.0, 0.0)]
                if per_x and w > 0.0:
                    if float(np.min(vb0[:, 0])) < 0.0:
                        shifts.append((w, 0.0))
                    if float(np.max(vb0[:, 0])) > w:
                        shifts.append((-w, 0.0))
                if per_y and d > 0.0:
                    cur = list(shifts)
                    if float(np.min(vb0[:, 1])) < 0.0:
                        shifts.extend([(sx, sy + d) for sx, sy in cur])
                    if float(np.max(vb0[:, 1])) > d:
                        shifts.extend([(sx, sy - d) for sx, sy in cur])
                for sx, sy in shifts:
                    vb = vb0 + np.array([sx, sy, 0.0], dtype=np.float64) + shake_vec
                    for tri in tri_idx:
                        bp_faces.append(vb[tri])
                        bp_cols.append(col_b)
            if bp_faces:
                all_faces.extend(bp_faces)
                face_cols.extend(bp_cols)
                drew_bent = True
        except Exception:
            drew_bent = False
            del all_faces[n_before_bent:]
            del face_cols[n_before_bent:]

    if all_faces:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        ax.add_collection3d(
            Poly3DCollection(
                all_faces,
                facecolors=face_cols,
                edgecolors=tokens["edge"],
                linewidths=0.20,
                alpha=0.96,
            )
        )

    if not drew_poly and not drew_bent and pos_mm.shape[0] > 0:
        colors = _grain_colors(pos_mm, rad_mm, mat_ids, opts.color_by, r_range, h, cmap_size, cmap_elev)
        # Scale marker area nicely to viewport height & grain radius
        px_per_mm = (px_height * 0.58) / max(h, w, d, 1.0)
        sizes = np.clip((rad_mm * px_per_mm * 1.15) ** 2, 10.0, 900.0)
        ax.scatter(
            pos_mm[:, 0] + shake_dx,
            pos_mm[:, 1],
            pos_mm[:, 2] + shake_dz,
            s=sizes,
            c=colors,
            edgecolors=tokens["edge"],
            linewidths=0.35,
            depthshade=True,
            alpha=0.96,
        )

    # Compressor platen during compaction: thin solid slate piston slab
    # (bottom face at z = platen_z) with crimson downward load arrows.
    platen_z_m = frame.get("platen_z_m")
    if platen_z_m is not None and np.isfinite(platen_z_m):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        pz = float(platen_z_m) * 1e3 + shake_dz
        t_slab = 0.035 * h
        x0, x1 = shake_dx, w + shake_dx
        y0, y1 = 0.0, d
        zb, zt = pz, pz + t_slab
        slab_faces = [
            [(x0, y0, zt), (x1, y0, zt), (x1, y1, zt), (x0, y1, zt)],  # top
            [(x0, y0, zb), (x1, y0, zb), (x1, y1, zb), (x0, y1, zb)],  # bottom
            [(x0, y0, zb), (x1, y0, zb), (x1, y0, zt), (x0, y0, zt)],
            [(x0, y1, zb), (x1, y1, zb), (x1, y1, zt), (x0, y1, zt)],
            [(x0, y0, zb), (x0, y1, zb), (x0, y1, zt), (x0, y0, zt)],
            [(x1, y0, zb), (x1, y1, zb), (x1, y1, zt), (x1, y0, zt)],
        ]
        slab_cols = ["#64748b", "#475569", "#475569", "#475569", "#475569", "#475569"]
        slab = Poly3DCollection(
            slab_faces,
            facecolors=slab_cols,
            edgecolors="#1e293b",
            linewidths=1.1,
            alpha=0.62,
        )
        # Draw the piston after the grain pile (it rests on top of it).
        slab._sort_zpos = 6.0 * h  # beyond the box top: keeps the slab sorted in front of the pile
        ax.add_collection3d(slab)

        arrow_len = 0.11 * h
        z_tip = min(zt + 0.004 * h, h)
        z_tail = min(zt + arrow_len, h)
        if z_tail - z_tip > 0.2 * arrow_len:
            arrow_xy = [(0.5, 0.5), (0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)]
            axq = [fx * w + shake_dx for fx, _ in arrow_xy]
            ayq = [fy * d for _, fy in arrow_xy]
            n_arr = len(arrow_xy)
            ax.quiver(
                axq,
                ayq,
                [z_tail] * n_arr,
                [0.0] * n_arr,
                [0.0] * n_arr,
                [-(z_tail - z_tip)] * n_arr,
                color="#b91c1c",
                linewidth=2.4,
                arrow_length_ratio=0.38,
                normalize=False,
            )
            # Keep the load arrows drawn in front of the piston slab.
            for art in ax.collections[-2:]:
                _proj = art.do_3d_projection

                def _front(_proj=_proj):
                    _proj()
                    return -1.0e3

                art.do_3d_projection = _front

    # Optional 2D slice indicator rectangle
    if opts.show_slice_line:
        ax_name = opts.slice_axis
        frac = opts.slice_frac
        if ax_name == "y":
            sy = frac * d
            ax.plot([shake_dx, w + shake_dx, w + shake_dx, shake_dx, shake_dx], [sy, sy, sy, sy, sy], [shake_dz, shake_dz, h + shake_dz, h + shake_dz, shake_dz], color="#1f6b7d", lw=1.3, ls="--", alpha=0.85)
        elif ax_name == "x":
            sx = frac * w
            ax.plot([sx + shake_dx, sx + shake_dx, sx + shake_dx, sx + shake_dx, sx + shake_dx], [0, d, d, 0, 0], [shake_dz, shake_dz, h + shake_dz, h + shake_dz, shake_dz], color="#1f6b7d", lw=1.3, ls="--", alpha=0.85)
        else:
            sz = frac * h
            ax.plot([shake_dx, w + shake_dx, w + shake_dx, shake_dx, shake_dx], [0, 0, d, d, 0], [sz + shake_dz, sz + shake_dz, sz + shake_dz, sz + shake_dz, sz + shake_dz], color="#1f6b7d", lw=1.3, ls="--", alpha=0.85)

    # Horizontal slice plane outline (dual-slice layout)
    if horiz_slice_z_mm is not None and opts.show_slice_line:
        hz = float(horiz_slice_z_mm) + shake_dz
        if is_cyl:
            th = np.linspace(0.0, 2.0 * np.pi, 64)
            ax.plot(0.5 * w + cyl_r_mm * np.cos(th) + shake_dx, 0.5 * d + cyl_r_mm * np.sin(th), np.full_like(th, hz),
                    color="#b45309", lw=1.1, ls=":", alpha=0.8)
        else:
            ax.plot([shake_dx, w + shake_dx, w + shake_dx, shake_dx, shake_dx], [0, 0, d, d, 0], [hz] * 5,
                    color="#b45309", lw=1.1, ls=":", alpha=0.8)

    # Flow arrows — STRICTLY only during active Fluid Flow frames
    if opts.show_flow_arrows and _is_flow_active(frame, timeline_cfg):
        for k in range(3):
            z_pos = (0.28 + 0.24 * k) * h
            ax.quiver(
                0.12 * w,
                0.08 * d,
                z_pos,
                0.72 * w,
                0.0,
                0.0,
                color="#3898ec",
                arrow_length_ratio=0.22,
                linewidth=1.8,
            )

    # Vibration cues — STRICTLY only during active Vibration frames (fixed reference, container shakes)
    if vib_on:
        vb = (timeline_cfg or {}).get("vibration") or {}
        _draw_vibration_arrows(ax, w, d, h, _vibration_has_vertical(vb))

    if opts.show_scale_bar:
        bar_mm = 1.0 if w >= 2.0 else 0.5
        ax.plot([0.05 * w, 0.05 * w + bar_mm], [-0.06 * d, -0.06 * d], [0.0, 0.0], color=tokens["ink"], lw=2.2)
        ax.text(
            0.05 * w + 0.5 * bar_mm,
            -0.12 * d,
            0.0,
            f"{bar_mm:g} mm",
            color=tokens["ink"],
            fontsize=8,
            ha="center",
            va="top",
        )

    if opts.show_time_badge:
        stage_txt, stage_col = _stage_label(frame, timeline_cfg)
        t_val = float(frame.get("timeline_t_s", frame.get("time_s", 0.0)))
        ax.text2D(
            0.025,
            0.955,
            f"● {stage_txt}",
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            color="#ffffff",
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": stage_col, "edgecolor": "none", "alpha": 0.94},
        )
        ax.text2D(
            0.025,
            0.885,
            f"t = {t_val:.3f} s",
            transform=ax.transAxes,
            fontsize=8,
            color="#ffffff",
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": tokens["badge_bg"], "edgecolor": "none", "alpha": 0.82},
        )


def _draw_2d_slice_panel(
    ax: Any,
    frame: dict[str, Any],
    *,
    container_mm: tuple[float, float, float],
    periodic: bool,
    opts: VideoExportOptions,
    tokens: dict[str, str],
    r_range: tuple[float, float],
    cmap_size: Any,
    cmap_elev: Any,
    slice_axis: str | None = None,
    slice_pos_mm: float | None = None,
    title: str | None = None,
) -> None:
    from matplotlib.patches import Circle, Polygon
    from matplotlib.collections import PatchCollection

    w, d, h = container_mm
    ax_name = slice_axis or opts.slice_axis
    span_u = d if ax_name == "x" else w
    span_v = d if ax_name == "z" else h
    span_s = {"x": w, "y": d, "z": h}[ax_name]
    slice_pos = float(slice_pos_mm) if slice_pos_mm is not None else opts.slice_frac * span_s
    half_t = 0.5 * float(opts.slice_thickness_mm)

    ax.set_facecolor(tokens["epoxy"])
    ax.set_xlim(0.0, span_u)
    ax.set_ylim(0.0, span_v)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(opts.show_bounding_box)
        sp.set_color(tokens["box"])
        sp.set_linewidth(1.0)

    pos_m = np.asarray(frame["positions_m"], dtype=np.float64)
    rad_m = np.asarray(frame["radii_m"], dtype=np.float64)
    mat_ids = np.asarray(frame["mat_ids"], dtype=np.int32)
    pos_mm = _wrap_periodic(pos_m * 1e3, w, d, periodic)
    rad_mm = rad_m * 1e3

    patches = []
    facecolors = []
    depths: list[float] = []  # distance of each grain from the slab centre (far grains drawn first)
    poly = frame.get("polyhedra")
    drew_poly_2d = False
    if poly is not None and len(poly.get("centers_m", [])) > 0:
        p_centers = np.asarray(poly["centers_m"], dtype=np.float64).reshape(-1, 3) * 1e3
        p_verts = np.asarray(poly["vertices_m"], dtype=np.float64).reshape(-1, 3) * 1e3
        p_offs = np.asarray(poly["offsets"], dtype=np.int64)
        p_eqr = np.asarray(poly["eq_radii_m"], dtype=np.float64) * 1e3
        p_mats = np.asarray(poly["mat_ids"], dtype=np.int32)
        p_wrapped = _wrap_periodic(p_centers, w, d, periodic)
        p_cols = _grain_colors(p_wrapped, p_eqr, p_mats, opts.color_by, r_range, h, cmap_size, cmap_elev)
        ax_idx = {"x": 0, "y": 1, "z": 2}[ax_name]
        u_idx = 1 if ax_name == "x" else 0
        v_idx = 1 if ax_name == "z" else 2
        for j in range(len(p_centers)):
            vj = p_verts[p_offs[j]:p_offs[j + 1]]
            if vj.shape[0] < 4:
                continue
            vj_w = vj + (p_wrapped[j] - p_centers[j])
            poly_2d = _poly_slab_polygon(vj_w, ax_idx, slice_pos, half_t, u_idx, v_idx)
            if poly_2d is not None and poly_2d.shape[0] >= 3:
                patches.append(Polygon(poly_2d, closed=True))
                facecolors.append(p_cols[j])
                depths.append(abs(float(p_wrapped[j, ax_idx]) - slice_pos))
        drew_poly_2d = True

    bent = frame.get("bent_plates")
    bent_patches = []
    bent_colors = []
    bent_depths: list[float] = []
    drew_bent_2d = False
    if bent is not None and len(bent.get("mat_ids", [])) > 0:
        bp_v = np.asarray(bent["vertices_m"], dtype=np.float64) * 1e3
        bp_m = np.asarray(bent["mat_ids"], dtype=np.int32)
        ax_idx = {"x": 0, "y": 1, "z": 2}[ax_name]
        u_idx = 1 if ax_name == "x" else 0
        v_idx = 1 if ax_name == "z" else 2
        per_x = periodic is True or periodic in ("periodic", "periodic_x")
        per_y = periodic is True or periodic == "periodic"
        for bi in range(bp_v.shape[0]):
            col_b = MAT_HEX[int(bp_m[bi]) % len(MAT_HEX)]
            vb0 = bp_v[bi]
            shifts = [(0.0, 0.0)]
            if per_x and w > 0.0:
                if float(np.min(vb0[:, 0])) < 0.0:
                    shifts.append((w, 0.0))
                if float(np.max(vb0[:, 0])) > w:
                    shifts.append((-w, 0.0))
            if per_y and d > 0.0:
                cur = list(shifts)
                if float(np.min(vb0[:, 1])) < 0.0:
                    shifts.extend([(sx, sy + d) for sx, sy in cur])
                if float(np.max(vb0[:, 1])) > d:
                    shifts.extend([(sx, sy - d) for sx, sy in cur])
            for sx, sy in shifts:
                vb = vb0 + np.array([sx, sy, 0.0], dtype=np.float64)
                depth_b = abs(float(np.mean(vb[:, ax_idx])) - slice_pos)
                for seg_poly in _bent_plate_slab_polygons(vb, ax_idx, slice_pos, half_t, u_idx, v_idx):
                    bent_patches.append(Polygon(seg_poly, closed=True))
                    bent_colors.append(col_b)
                    bent_depths.append(depth_b)
        drew_bent_2d = True

    if not drew_poly_2d and not drew_bent_2d and pos_mm.shape[0] > 0:
        all_cols = _grain_colors(pos_mm, rad_mm, mat_ids, opts.color_by, r_range, h, cmap_size, cmap_elev)
        for i in range(pos_mm.shape[0]):
            x, y, z = pos_mm[i]
            r = rad_mm[i]
            coord = x if ax_name == "x" else (y if ax_name == "y" else z)
            dist = abs(coord - slice_pos)
            eff = max(0.0, dist - half_t)
            if eff >= r:
                continue
            r_cut = float(np.sqrt(max(0.0, r * r - eff * eff)))
            depths.append(dist)
            u = y if ax_name == "x" else x
            v = y if ax_name == "z" else z
            patches.append(Circle((u, v), r_cut))
            facecolors.append(all_cols[i])

    # Merge quartz and bent mica into ONE depth-sorted collection so grains
    # interleave back-to-front inside the slab (mica is not always on top).
    if bent_patches:
        patches.extend(bent_patches)
        facecolors.extend(bent_colors)
        depths.extend(bent_depths)
    if patches:
        if half_t > 1e-6 and len(depths) == len(patches):
            order = np.argsort(-np.asarray(depths), kind="stable")
            patches = [patches[i] for i in order]
            facecolors = [facecolors[i] for i in order]
        pc = PatchCollection(patches, facecolors=facecolors, edgecolors=tokens["edge"], linewidths=0.55)
        ax.add_collection(pc)

    # Compressor piston bar in vertical thin sections (XZ / YZ) during compaction
    platen_z_m = frame.get("platen_z_m")
    if ax_name in ("x", "y") and platen_z_m is not None and np.isfinite(platen_z_m):
        from matplotlib.patches import Rectangle

        pz2 = float(platen_z_m) * 1e3
        t_bar = 0.03 * h
        ax.add_patch(
            Rectangle(
                (0.0, pz2),
                span_u,
                t_bar,
                facecolor="#475569",
                edgecolor="#1e293b",
                linewidth=1.0,
                alpha=0.85,
                zorder=6,
            )
        )
        a_len = 0.07 * h
        y_base = pz2 + t_bar
        y_top = min(y_base + a_len, span_v)
        if y_top - y_base > 0.2 * a_len:
            for fx in (0.22, 0.5, 0.78):
                ax.annotate(
                    "",
                    xy=(fx * span_u, y_base),
                    xytext=(fx * span_u, y_top),
                    arrowprops={"arrowstyle": "-|>", "color": "#b91c1c", "lw": 2.0, "mutation_scale": 13, "shrinkA": 0, "shrinkB": 0},
                    zorder=7,
                    annotation_clip=True,
                )

    if opts.show_scale_bar:
        bar_mm = 1.0 if span_u >= 2.0 else 0.5
        bx0 = 0.06 * span_u
        by0 = 0.06 * span_v
        ax.plot([bx0, bx0 + bar_mm], [by0, by0], color="#ffffff", lw=2.2)
        ax.text(bx0 + 0.5 * bar_mm, by0 + 0.03 * span_v, f"{bar_mm:g} mm", color="#ffffff", fontsize=7.5, ha="center", va="bottom", fontweight="bold")

    phi = float(frame.get("porosity", float("nan")))
    phi_str = f"φ = {phi:.2f}" if np.isfinite(phi) else ""
    if title is None:
        t_lab = _thickness_label(opts.slice_thickness_mm)
        t_part = f", {t_lab}" if t_lab else ""
        title = f"2D Blue-Epoxy Slice ({ax_name.upper()} = {int(round(opts.slice_frac * 100))}%{t_part})  {phi_str}"
    ax.set_title(title, fontsize=8.5, color=tokens["ink"], pad=4)


def _horizontal_slice_z_mm(frames: list[dict[str, Any]], container_h_mm: float) -> float:
    """Fixed physical Z (mm) of the horizontal slice: 40% of the final bed height, clamped."""
    bed = float("nan")
    for fr in reversed(frames):
        v = fr.get("bed_height_mm")
        if v is not None and np.isfinite(float(v)) and float(v) > 0.0:
            bed = float(v)
            break
    if not np.isfinite(bed):
        bed = 0.3 * container_h_mm
    z = round(0.40 * bed, 2)
    return float(min(max(z, 0.25), max(0.25, 0.75 * container_h_mm)))


def _slice_titles(frame: dict[str, Any], opts: VideoExportOptions, z_horiz_mm: float) -> tuple[str, str]:
    ax_name = opts.slice_axis if opts.slice_axis in ("x", "y") else "y"
    t_lab = _thickness_label(opts.slice_thickness_mm)
    t_part = f", {t_lab}" if t_lab else ""
    vert = f"Vertical Slice ({ax_name.upper()}={int(round(opts.slice_frac * 100))}%{t_part})"
    horiz = f"Horizontal Slice (Z={z_horiz_mm:.2f} mm{t_part})"
    return vert, horiz


def _nice_porosity_limits(poro: np.ndarray) -> tuple[float, float]:
    vals = poro[np.isfinite(poro)]
    if vals.size == 0:
        return (0.2, 0.7)
    lo = np.floor((float(vals.min()) - 0.03) * 20.0) / 20.0
    hi = np.ceil((float(vals.max()) + 0.03) * 20.0) / 20.0
    lo = max(0.0, lo)
    if hi - lo < 0.1:
        hi = lo + 0.1
    return (lo, hi)


def _format_perm_md(val: float) -> str:
    if not np.isfinite(val) or val <= 0.0:
        return "\u2014"
    if val >= 1e5:
        return f"{val / 1e3:.0f}k mD"
    if val >= 1e4:
        return f"{val / 1e3:.1f}k mD"
    if val >= 1e3:
        return f"{val / 1e3:.2f}k mD"
    if val >= 10.0:
        return f"{val:.0f} mD"
    return f"{val:.1f} mD"


def _format_log_tick(x: float, _pos: Any = None) -> str:
    if x <= 0.0 or not np.isfinite(x):
        return ""
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}k"
    if x >= 1.0:
        return f"{x:g}"
    return f"{x:.2g}"


def _fallback_perm_md(frames: list[dict[str, Any]]) -> np.ndarray:
    """Extract permeability_md series, falling back to Kozeny-Carman from porosity & median radii if absent."""
    from ..poroperm import kozeny_carman_from_sv
    from ..units import perm_m2_to_md

    has_key = any("permeability_md" in f for f in frames)
    if has_key:
        out = []
        for f in frames:
            v = f.get("permeability_md")
            fv = float(v) if v is not None else np.nan
            out.append(fv if (np.isfinite(fv) and fv > 0.0) else np.nan)
        return np.asarray(out, dtype=np.float64)

    # Legacy fallback
    all_r = [np.asarray(f["radii_m"], dtype=np.float64) for f in frames if len(f.get("radii_m", [])) > 0]
    d50_m = float(2.0 * np.median(np.concatenate(all_r))) if all_r else 2.5e-4
    out = []
    for f in frames:
        phi = f.get("porosity")
        if phi is None or not np.isfinite(float(phi)) or float(phi) <= 0.0 or float(phi) >= 0.99:
            out.append(np.nan)
        else:
            sv = 6.0 * (1.0 - float(phi)) / max(d50_m, 1e-9)
            k_m2 = kozeny_carman_from_sv(float(phi), sv, c_kc=5.0)
            out.append(float(perm_m2_to_md(k_m2)) if k_m2 > 0.0 else np.nan)
    return np.asarray(out, dtype=np.float64)


def _draw_stacked_plots(
    fig: Any,
    spec: Any,
    frames: list[dict[str, Any]],
    frame_idx: int,
    *,
    tokens: dict[str, str],
    timeline_cfg: dict[str, Any] | None,
    compact: bool = True,
) -> list[Any]:
    """Five unmerged full-height stacked subplots (Porosity, Perm k, Bed h, Shaking a, Triaxial Stress)."""
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    sub = spec.subgridspec(5, 1, hspace=0.16 if compact else 0.20)
    axes = [fig.add_subplot(sub[i, 0]) for i in range(5)]

    def _series(key: str, default: float) -> np.ndarray:
        out = []
        for f in frames:
            v = f.get(key, default)
            out.append(float(v) if v is not None else np.nan)
        return np.asarray(out, dtype=np.float64)

    times = np.array([float(f.get("timeline_t_s", f.get("time_s", 0.0))) for f in frames], dtype=np.float64)
    poro = _series("porosity", np.nan)
    perm = _fallback_perm_md(frames)
    bed = _series("bed_height_mm", np.nan)
    accel_x = _series("accel_x_g", 0.0)
    accel_z = _series("accel_z_g", 0.0)

    has_triaxial = any(("stress_z_mpa" in f or "stress_x_mpa" in f) for f in frames)
    stress_p = _series("stress_mpa", 0.0)
    if has_triaxial:
        stress_z = np.array([float(f.get("stress_z_mpa", f.get("stress_mpa", 0.0)) or 0.0) for f in frames], dtype=np.float64)
        stress_x = _series("stress_x_mpa", 0.0)
        stress_y = _series("stress_y_mpa", 0.0)
    else:
        stress_z = stress_p
        stress_x = np.zeros_like(stress_p)
        stress_y = np.zeros_like(stress_p)

    t_max = max(float(np.nanmax(times)) if times.size else 0.3, 1e-3)
    cur_t = float(times[frame_idx]) if times.size else 0.0

    # Axis bounds
    p_lo, p_hi = _nice_porosity_limits(poro)
    pos_perm = perm[np.isfinite(perm) & (perm > 0.0)]
    if pos_perm.size > 0:
        k_lo = 10.0 ** math.floor(math.log10(float(pos_perm.min())) - 0.15)
        k_hi = 10.0 ** math.ceil(math.log10(float(pos_perm.max())) + 0.15)
        if k_hi / max(k_lo, 1e-12) < 10.0:
            k_hi = k_lo * 10.0
    else:
        k_lo, k_hi = 10.0, 1e5

    b_max = float(np.nanmax(bed)) if bed.size and np.any(np.isfinite(bed)) else 0.0
    b_top = max(b_max * 1.12, 0.5)

    a_abs = max(
        float(np.nanmax(np.abs(accel_x))) if accel_x.size and np.any(np.isfinite(accel_x)) else 0.0,
        float(np.nanmax(np.abs(accel_z))) if accel_z.size and np.any(np.isfinite(accel_z)) else 0.0,
        0.5,
    )
    a_lim = math.ceil(a_abs * 1.18 * 2.0) / 2.0

    s_all_max = max(
        float(np.nanmax(stress_z)) if stress_z.size and np.any(np.isfinite(stress_z)) else 0.0,
        float(np.nanmax(stress_x)) if stress_x.size and np.any(np.isfinite(stress_x)) else 0.0,
        float(np.nanmax(stress_y)) if stress_y.size and np.any(np.isfinite(stress_y)) else 0.0,
    )
    s_top = max(s_all_max * 1.10, 1.0)

    mf = frames[frame_idx]
    phi_c = float(mf["porosity"]) if mf.get("porosity") is not None else float("nan")
    k_c = float(perm[frame_idx]) if frame_idx < perm.size else float("nan")
    bed_c = float(mf["bed_height_mm"]) if mf.get("bed_height_mm") is not None else float("nan")
    ax_c = float(accel_x[frame_idx]) if frame_idx < accel_x.size else 0.0
    az_c = float(accel_z[frame_idx]) if frame_idx < accel_z.size else 0.0
    sz_c = float(stress_z[frame_idx]) if frame_idx < stress_z.size else 0.0

    shade_alpha = float(tokens.get("shade_alpha", "0.065"))
    col_sz = tokens.get("stress_z", "#111827")

    fs_lab = 8.8 if compact else 9.6
    fs_tick = 8.0 if compact else 8.6
    fs_val = 8.4 if compact else 9.2
    fs_leg = 7.8 if compact else 8.4

    def _style_base(ax: Any, ylab: str, col: str, is_bottom: bool = False) -> None:
        ax.set_facecolor(tokens["panel_bg"])
        if timeline_cfg:
            for key, scol in STAGE_COLORS.items():
                tr = timeline_cfg.get(key) or {}
                if tr.get("enabled"):
                    ax.axvspan(
                        float(tr.get("t_start", 0.0)),
                        float(tr.get("t_end", 0.0)),
                        color=scol,
                        alpha=shade_alpha,
                        lw=0,
                    )
        ax.axvline(cur_t, color=tokens["ink"], lw=1.2, alpha=0.85, zorder=5)
        ax.set_xlim(0.0, t_max)
        ax.grid(True, color=tokens["grid"], lw=0.6, alpha=0.85)
        ax.tick_params(colors=tokens["mute"], labelsize=fs_tick, length=3, pad=2.5)
        for sp in ax.spines.values():
            sp.set_color(tokens["grid"])
            sp.set_linewidth(0.9)
        ax.set_ylabel(ylab, fontsize=fs_lab, fontweight="bold", color=col, labelpad=4)
        if not is_bottom:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Timeline t (s)", fontsize=fs_lab + 0.3, fontweight="bold", color=tokens["ink"], labelpad=3)

    def _pill(ax: Any, text: str, col: str, *, on_left: bool = False) -> None:
        ax.text(
            0.015 if on_left else 0.985,
            0.91,
            text,
            transform=ax.transAxes,
            ha="left" if on_left else "right",
            va="top",
            fontsize=fs_val,
            fontweight="bold",
            color=col,
            zorder=6,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": tokens["panel_bg"], "edgecolor": "none", "alpha": 0.86},
        )

    # 1. Porosity phi
    ax0 = axes[0]
    _style_base(ax0, "Porosity \u03c6", "#0e7490")
    ax0.plot(times, poro, color="#0e7490", lw=2.2, zorder=3)
    ax0.set_ylim(p_lo, p_hi)
    ax0.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    _pill(ax0, f"\u03c6 = {phi_c:.2f}" if np.isfinite(phi_c) else "\u03c6 = \u2014", "#0e7490", on_left=False)

    # 2. Permeability k (mD, log scale)
    ax1 = axes[1]
    _style_base(ax1, "Perm k (mD)", "#059669")
    ax1.plot(times, perm, color="#059669", lw=2.2, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(k_lo, k_hi)
    ax1.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
    ax1.yaxis.set_major_formatter(FuncFormatter(_format_log_tick))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    _pill(ax1, f"k = {_format_perm_md(k_c)}", "#059669", on_left=False)

    # 3. Bed height h (mm)
    ax2 = axes[2]
    _style_base(ax2, "Bed h (mm)", "#b45309")
    ax2.plot(times, bed, color="#b45309", lw=2.2, zorder=3)
    ax2.set_ylim(0.0, b_top)
    ax2.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    _pill(ax2, f"h = {bed_c:.2f} mm" if np.isfinite(bed_c) else "h = \u2014", "#b45309", on_left=True)

    # 4. Shaking acceleration a_x, a_z (g)
    ax3 = axes[3]
    _style_base(ax3, "Shaking a (g)", "#ea580c")
    ax3.axhline(0.0, color=tokens["mute"], lw=0.8, ls="--", alpha=0.55, zorder=2)
    ax3.plot(times, accel_x, color="#ea580c", lw=2.2, label="a$_x$", zorder=4)
    ax3.plot(times, accel_z, color="#2563eb", lw=2.0, label="a$_z$", zorder=3)
    ax3.set_ylim(-a_lim, a_lim)
    ax3.yaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True, steps=[1, 2, 2.5, 5, 10]))
    ax3.legend(
        loc="upper left", ncol=2, frameon=True,
        facecolor=tokens["panel_bg"], edgecolor="none", framealpha=0.85,
        fontsize=fs_leg, handlelength=1.4, handletextpad=0.4, columnspacing=0.9, borderpad=0.2,
    )
    ax_s = "0.0" if abs(ax_c) < 0.05 else f"{ax_c:+.1f}"
    az_s = "0.0" if abs(az_c) < 0.05 else f"{az_c:+.1f}"
    _pill(ax3, f"a$_x$={ax_s}, a$_z$={az_s} g", "#ea580c", on_left=False)

    # 5. Triaxial stress sigma_z, sigma_x, sigma_y (MPa)
    ax4 = axes[4]
    _style_base(ax4, "Stress \u03c3 (MPa)", col_sz, is_bottom=True)
    if has_triaxial:
        ax4.plot(times, stress_z, color=col_sz, lw=2.3, label="\u03c3$_z$", zorder=4)
        ax4.plot(times, stress_x, color="#dc2626", lw=2.1, label="\u03c3$_x$", zorder=3)
        ax4.plot(times, stress_y, color="#2563eb", lw=2.1, label="\u03c3$_y$", zorder=3)
        ax4.legend(
            loc="upper left", ncol=3, frameon=True,
            facecolor=tokens["panel_bg"], edgecolor="none", framealpha=0.85,
            fontsize=fs_leg, handlelength=1.4, handletextpad=0.4, columnspacing=0.8, borderpad=0.2,
        )
        ax4.text(
            0.29, 0.91, f"\u03c3$_z$ = {sz_c:.1f} MPa",
            transform=ax4.transAxes, ha="left", va="top",
            fontsize=fs_val, fontweight="bold", color=col_sz, zorder=6,
            bbox={"boxstyle": "round,pad=0.20", "facecolor": tokens["panel_bg"], "edgecolor": "none", "alpha": 0.86},
        )
    else:
        ax4.plot(times, stress_z, color=col_sz, lw=2.3, zorder=3)
        _pill(ax4, f"\u03c3 = {sz_c:.1f} MPa", col_sz, on_left=True)
    ax4.set_ylim(0.0, s_top)
    ax4.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))

    fig.align_ylabels(axes)
    return axes


def _encode_single_video(
    frames: list[dict[str, Any]],
    indices: list[int],
    out_path: Path,
    *,
    mode: str,  # "3d_2d_plots" | "3d_2d" | "3d_plots" | "3d" | "2d" | "plots"
    opts: VideoExportOptions,
    container_mm: tuple[float, float, float],
    is_cyl: bool,
    cyl_r_mm: float,
    periodic: bool,
    timeline_cfg: dict[str, Any] | None,
    stage_k: int,
    stage_K: int,
    label: str,
    progress_cb: Callable[[int, int, int, int, str], None] | None,
    cancel_check: Callable[[], bool] | None,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH")

    width, height = opts.dimensions()
    dpi = 100
    tokens = _theme_tokens(opts.theme)
    base_azim, base_elev = opts.resolve_camera()

    # Precompute global radius range for consistent grain_size colormap
    all_r = np.concatenate([np.asarray(f["radii_m"], dtype=np.float64) * 1e3 for f in frames if len(f["radii_m"]) > 0])
    r_range = (float(np.min(all_r)), float(np.max(all_r))) if all_r.size else (0.05, 0.25)
    cmap_size = plt.get_cmap("viridis")
    cmap_elev = plt.get_cmap("cividis")
    z_horiz_mm = _horizontal_slice_z_mm(frames, float(container_mm[2]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(opts.fps),
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(out_path),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    n_total = len(indices)
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=tokens["fig_bg"])
    try:
        for k, fi in enumerate(indices):
            if cancel_check is not None and cancel_check():
                proc.kill()
                proc.wait()
                out_path.unlink(missing_ok=True)
                raise TimelineCancelled("Video export cancelled")

            fig.clf()
            fig.patch.set_facecolor(tokens["fig_bg"])
            frac = k / max(1, n_total - 1)
            azim = base_azim + frac * float(opts.turntable_deg)
            fr = frames[fi]

            if mode == "3d_2d_plots":
                # Concept B: 3-column widescreen 16:9 layout
                # Col 0 (~34%): Full-height 3D grain pack + piston
                # Col 1 (~21%): Vertical slice (top ~54%) + Horizontal slice (bottom ~46%)
                # Col 2 (3.5% gutter): Clean space for Y-axis labels & ticks
                # Col 3 (~41.5%): 5 unmerged full-height stacked monitoring subplots
                gs_top = 0.920 if opts.figure_title else 0.960
                gs = fig.add_gridspec(
                    1, 4,
                    width_ratios=[0.355, 0.195, 0.035, 0.415],
                    left=0.005, right=0.988, top=gs_top, bottom=0.055, wspace=0.04,
                )
                ax3d = fig.add_subplot(gs[0, 0], projection="3d")
                gs_mid = gs[0, 1].subgridspec(2, 1, height_ratios=[0.54, 0.46], hspace=0.14)
                axv = fig.add_subplot(gs_mid[0, 0])
                axh = fig.add_subplot(gs_mid[1, 0])
                _draw_3d_panel(ax3d, fr, container_mm=container_mm, is_cyl=is_cyl, cyl_r_mm=cyl_r_mm, periodic=periodic, opts=opts, azim=azim, elev=base_elev, tokens=tokens, timeline_cfg=timeline_cfg, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, px_height=height, visual_idx=k, zoom=1.00, horiz_slice_z_mm=z_horiz_mm)
                t_vert, t_horiz = _slice_titles(fr, opts, z_horiz_mm)
                v_axis = opts.slice_axis if opts.slice_axis in ("x", "y") else "y"
                _draw_2d_slice_panel(axv, fr, container_mm=container_mm, periodic=periodic, opts=opts, tokens=tokens, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, slice_axis=v_axis, title=t_vert)
                _draw_2d_slice_panel(axh, fr, container_mm=container_mm, periodic=periodic, opts=opts, tokens=tokens, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, slice_axis="z", slice_pos_mm=z_horiz_mm, title=t_horiz)
                _draw_stacked_plots(fig, gs[0, 3], frames, fi, tokens=tokens, timeline_cfg=timeline_cfg, compact=True)
            elif mode == "3d_2d":
                gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], left=0.02, right=0.97, top=0.93, bottom=0.06, wspace=0.12)
                ax3d = fig.add_subplot(gs[0, 0], projection="3d")
                ax2d = fig.add_subplot(gs[0, 1])
                _draw_3d_panel(ax3d, fr, container_mm=container_mm, is_cyl=is_cyl, cyl_r_mm=cyl_r_mm, periodic=periodic, opts=opts, azim=azim, elev=base_elev, tokens=tokens, timeline_cfg=timeline_cfg, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, px_height=height, visual_idx=k)
                _draw_2d_slice_panel(ax2d, fr, container_mm=container_mm, periodic=periodic, opts=opts, tokens=tokens, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev)
            elif mode == "3d_plots":
                gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], left=0.0, right=0.975, top=0.95, bottom=0.08, wspace=0.12)
                ax3d = fig.add_subplot(gs[0, 0], projection="3d")
                _draw_3d_panel(ax3d, fr, container_mm=container_mm, is_cyl=is_cyl, cyl_r_mm=cyl_r_mm, periodic=periodic, opts=opts, azim=azim, elev=base_elev, tokens=tokens, timeline_cfg=timeline_cfg, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, px_height=height, visual_idx=k, zoom=1.25)
                _draw_stacked_plots(fig, gs[0, 1], frames, fi, tokens=tokens, timeline_cfg=timeline_cfg, compact=False)
            elif mode == "3d":
                ax3d = fig.add_axes([0.01, 0.02, 0.98, 0.96], projection="3d")
                _draw_3d_panel(ax3d, fr, container_mm=container_mm, is_cyl=is_cyl, cyl_r_mm=cyl_r_mm, periodic=periodic, opts=opts, azim=azim, elev=base_elev, tokens=tokens, timeline_cfg=timeline_cfg, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, px_height=height, visual_idx=k)
            elif mode == "2d":
                ax2d = fig.add_axes([0.06, 0.06, 0.88, 0.86])
                _draw_2d_slice_panel(ax2d, fr, container_mm=container_mm, periodic=periodic, opts=opts, tokens=tokens, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev)
            elif mode == "plots":
                gs = fig.add_gridspec(1, 1, left=0.09, right=0.97, top=0.96, bottom=0.08)
                _draw_stacked_plots(fig, gs[0, 0], frames, fi, tokens=tokens, timeline_cfg=timeline_cfg, compact=False)

            if opts.figure_title:
                fig.text(
                    0.5, 0.985, opts.figure_title,
                    ha="center", va="top",
                    fontsize=max(11.0, 0.0145 * height),
                    fontweight="bold", color=tokens["ink"],
                )

            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            rgb = np.ascontiguousarray(rgba[:height, :width, :3])
            proc.stdin.write(rgb.tobytes())

            if progress_cb is not None:
                progress_cb(stage_k, stage_K, k + 1, n_total, f"Encoding {label} ({opts.resolution})")

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (exit {ret}): {stderr_bytes.decode('utf-8', errors='replace')[-400:]}")
    finally:
        plt.close(fig)

    return out_path


def render_video_export(
    run: Any,
    opts: VideoExportOptions,
    exports_dir: Path,
    *,
    job_id: str,
    timeline_cfg: dict[str, Any] | None = None,
    progress_cb: Callable[[int, int, int, int, str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Render either a combined MP4, a single part MP4, or a ZIP of separate MP4s."""
    opts.validate()
    if run is None or not getattr(run, "frames", None):
        raise ValueError("No recorded simulation frames available")

    c = run.container
    is_cyl = c.shape == "cylinder"
    cyl_r_mm = float(c.radius_mm or 1.5)
    w_mm = float(2.0 * cyl_r_mm if is_cyl else c.width_mm)
    d_mm = float(2.0 * cyl_r_mm if is_cyl else c.depth_mm)
    h_mm = float(c.height_mm)
    _lat = getattr(c, "lateral", "fixed")
    periodic: bool | str = _lat if _lat in ("periodic", "periodic_x") else False

    indices = _select_frame_indices(run.frames, opts.pacing, opts.max_frames)
    exports_dir.mkdir(parents=True, exist_ok=True)

    if opts.output_mode == "combined":
        fname = f"pysedpack_{opts.layout}_{opts.resolution}_{job_id}.mp4"
        out = exports_dir / fname
        _encode_single_video(
            run.frames,
            indices,
            out,
            mode=opts.layout,
            opts=opts,
            container_mm=(w_mm, d_mm, h_mm),
            is_cyl=is_cyl,
            cyl_r_mm=cyl_r_mm,
            periodic=periodic,
            timeline_cfg=timeline_cfg,
            stage_k=1,
            stage_K=1,
            label=opts.layout,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        return {
            "path": str(out),
            "filename": fname,
            "media_type": "video/mp4",
            "bytes": out.stat().st_size,
            "url": f"/api/export-video/{job_id}/download",
            "resolution": opts.resolution,
            "n_frames": len(indices),
        }

    # Separate mode
    parts = list(opts.parts)
    if len(parts) == 1:
        part = parts[0]
        fname = f"pysedpack_{part}_{opts.resolution}_{job_id}.mp4"
        out = exports_dir / fname
        _encode_single_video(
            run.frames,
            indices,
            out,
            mode=part,
            opts=opts,
            container_mm=(w_mm, d_mm, h_mm),
            is_cyl=is_cyl,
            cyl_r_mm=cyl_r_mm,
            periodic=periodic,
            timeline_cfg=timeline_cfg,
            stage_k=1,
            stage_K=1,
            label=part,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        return {
            "path": str(out),
            "filename": fname,
            "media_type": "video/mp4",
            "bytes": out.stat().st_size,
            "url": f"/api/export-video/{job_id}/download",
            "resolution": opts.resolution,
            "n_frames": len(indices),
        }

    # >= 2 parts: render each to standalone MP4 and zip them
    rendered: list[tuple[str, Path]] = []
    stage_K = len(parts) + 1
    for idx, part in enumerate(parts, start=1):
        part_name = f"pysedpack_{part}_{opts.resolution}.mp4"
        part_path = exports_dir / f"_{job_id}_{part_name}"
        _encode_single_video(
            run.frames,
            indices,
            part_path,
            mode=part,
            opts=opts,
            container_mm=(w_mm, d_mm, h_mm),
            is_cyl=is_cyl,
            cyl_r_mm=cyl_r_mm,
            periodic=periodic,
            timeline_cfg=timeline_cfg,
            stage_k=idx,
            stage_K=stage_K,
            label=part,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
        rendered.append((part_name, part_path))

    zip_name = f"pysedpack_separate_{opts.resolution}_{job_id}.zip"
    zip_path = exports_dir / zip_name
    if progress_cb is not None:
        progress_cb(stage_K, stage_K, 1, 1, "Bundling separate MP4s into ZIP")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for arcname, p in rendered:
            zf.write(p, arcname=arcname)
    for _, p in rendered:
        p.unlink(missing_ok=True)

    return {
        "path": str(zip_path),
        "filename": zip_name,
        "media_type": "application/zip",
        "bytes": zip_path.stat().st_size,
        "url": f"/api/export-video/{job_id}/download",
        "resolution": opts.resolution,
        "parts": parts,
        "n_frames": len(indices),
    }


def render_figure_frame(
    run: Any,
    frame_idx: int,
    *,
    fmt: str = "png",
    dpi: int = 300,
    show_2d: bool = True,
    show_plots: bool = True,
    elev: float | None = None,
    azim: float | None = None,
    figure_title: str | None = None,
    timeline_cfg: dict[str, Any] | None = None,
    theme: str = "light",
    slice_axis: str = "y",
    slice_frac: float = 0.5,
    slice_thickness_mm: float = 0.03,
) -> bytes:
    """Render one frame as a publication figure using the Concept B video renderer.

    Layout follows the live Tab 5 view: 3D only, 3D + stacked 2D slices,
    3D + 5 curves, or the full Concept B 3-column layout.
    """
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if fmt not in ("png", "svg"):
        raise ValueError(f"Unsupported figure format: {fmt!r}")
    frames = list(getattr(run, "frames", None) or [])
    if not frames:
        raise ValueError("No recorded simulation frames available")
    fi = int(max(0, min(len(frames) - 1, int(frame_idx))))

    axis = slice_axis if slice_axis in ("x", "y", "z") else "y"
    opts = VideoExportOptions(
        resolution="1080p",
        theme=theme if theme in VALID_THEMES else "light",
        camera_preset="custom",
        azim=float(azim) if azim is not None else -62.0,
        elev=float(elev) if elev is not None else 24.0,
        slice_axis=axis,
        slice_frac=float(min(max(slice_frac, 0.05), 0.95)),
        slice_thickness_mm=float(min(max(slice_thickness_mm, 0.0), 1.0)),
        figure_title=figure_title or None,
    )
    c = run.container
    is_cyl = c.shape == "cylinder"
    cyl_r_mm = float(c.radius_mm or 1.5)
    w_mm = float(2.0 * cyl_r_mm if is_cyl else c.width_mm)
    d_mm = float(2.0 * cyl_r_mm if is_cyl else c.depth_mm)
    h_mm = float(c.height_mm)
    _lat = getattr(c, "lateral", "fixed")
    periodic: bool | str = _lat if _lat in ("periodic", "periodic_x") else False
    container_mm = (w_mm, d_mm, h_mm)

    width, height = 1920, 1080
    tokens = _theme_tokens(opts.theme)
    base_azim, base_elev = opts.resolve_camera()
    all_r = np.concatenate([np.asarray(f["radii_m"], dtype=np.float64) * 1e3 for f in frames if len(f["radii_m"]) > 0])
    r_range = (float(np.min(all_r)), float(np.max(all_r))) if all_r.size else (0.05, 0.25)
    cmap_size = plt.get_cmap("viridis")
    cmap_elev = plt.get_cmap("cividis")
    z_horiz_mm = _horizontal_slice_z_mm(frames, h_mm)
    fr = frames[fi]

    fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor=tokens["fig_bg"])
    try:
        gs_top = 0.920 if opts.figure_title else 0.960
        common3d = dict(
            container_mm=container_mm, is_cyl=is_cyl, cyl_r_mm=cyl_r_mm, periodic=periodic, opts=opts,
            azim=base_azim, elev=base_elev, tokens=tokens, timeline_cfg=timeline_cfg, r_range=r_range,
            cmap_size=cmap_size, cmap_elev=cmap_elev, px_height=height, visual_idx=fi,
        )
        if show_2d and show_plots:
            gs = fig.add_gridspec(
                1, 4, width_ratios=[0.355, 0.195, 0.035, 0.415],
                left=0.005, right=0.988, top=gs_top, bottom=0.055, wspace=0.04,
            )
            ax3d = fig.add_subplot(gs[0, 0], projection="3d")
            _draw_3d_panel(ax3d, fr, zoom=1.00, horiz_slice_z_mm=z_horiz_mm, **common3d)
            mid = gs[0, 1]
            plot_spec = gs[0, 3]
        elif show_2d:
            gs = fig.add_gridspec(1, 2, width_ratios=[0.62, 0.38], left=0.005, right=0.99, top=gs_top, bottom=0.055, wspace=0.06)
            ax3d = fig.add_subplot(gs[0, 0], projection="3d")
            _draw_3d_panel(ax3d, fr, zoom=1.05, horiz_slice_z_mm=z_horiz_mm, **common3d)
            mid = gs[0, 1]
            plot_spec = None
        elif show_plots:
            gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], left=0.0, right=0.975, top=gs_top, bottom=0.08, wspace=0.12)
            ax3d = fig.add_subplot(gs[0, 0], projection="3d")
            _draw_3d_panel(ax3d, fr, zoom=1.25, **common3d)
            mid = None
            plot_spec = gs[0, 1]
        else:
            ax3d = fig.add_axes([0.01, 0.02, 0.98, gs_top - 0.02], projection="3d")
            _draw_3d_panel(ax3d, fr, **common3d)
            mid = None
            plot_spec = None

        if mid is not None:
            gs_mid = mid.subgridspec(2, 1, height_ratios=[0.54, 0.46], hspace=0.14)
            axv = fig.add_subplot(gs_mid[0, 0])
            axh = fig.add_subplot(gs_mid[1, 0])
            t_vert, t_horiz = _slice_titles(fr, opts, z_horiz_mm)
            v_axis = opts.slice_axis if opts.slice_axis in ("x", "y") else "y"
            _draw_2d_slice_panel(axv, fr, container_mm=container_mm, periodic=periodic, opts=opts, tokens=tokens, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, slice_axis=v_axis, title=t_vert)
            _draw_2d_slice_panel(axh, fr, container_mm=container_mm, periodic=periodic, opts=opts, tokens=tokens, r_range=r_range, cmap_size=cmap_size, cmap_elev=cmap_elev, slice_axis="z", slice_pos_mm=z_horiz_mm, title=t_horiz)
        if plot_spec is not None:
            _draw_stacked_plots(fig, plot_spec, frames, fi, tokens=tokens, timeline_cfg=timeline_cfg, compact=bool(show_2d))

        if opts.figure_title:
            fig.text(0.5, 0.985, opts.figure_title, ha="center", va="top", fontsize=0.0145 * height, fontweight="bold", color=tokens["ink"])

        buf = io.BytesIO()
        fig.savefig(buf, format=fmt, dpi=int(dpi) if fmt == "png" else 100, facecolor=fig.get_facecolor())
        return buf.getvalue()
    finally:
        plt.close(fig)
