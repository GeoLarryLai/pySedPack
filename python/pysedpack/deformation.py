# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Physically grounded, independently toggleable grain plastic deformation.

Two orthogonal modes can be toggled per GrainSpec population:
  1. deform_bend (Hinged Bending):
     Simulates platy grains as a 5-node elasto-plastic bonded spine in the DEM
     engine (plastic parallel-bond hinges with breakable=False) and reconstructs
     a continuous, faceted hexagonal bent-plate mesh (36 vertices, 8 convex
     prism segments) for 3D WebGL, 2D thin-section slicing, and MP4 export -
     never rendering beaded spheres.
  2. deform_flatten (Contact-Imprinted Vertex Flattening):
     Progressively indents ductile grain vertices along real contact planes
     against rigid neighbor grains and compaction boundaries, with approximate
     volume-conserving lateral bulging into adjacent pores. Works standalone on
     ductile polyhedra AND combined with deform_bend on bent plates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

# 9 spine stations x 4 cross-section corners = 36 vertices per bent plate
N_STATIONS = 9
VERTS_PER_BENT_PLATE = N_STATIONS * 4  # 36
N_SEGMENTS = N_STATIONS - 1            # 8 convex prism segments

# Hexagonal mica flake width & thickness profiles across the 9 stations (u in [0, 1])
_WIDTH_PROFILE = np.array([0.46, 0.78, 0.96, 1.00, 1.00, 1.00, 0.96, 0.78, 0.46], dtype=np.float64)
_THICK_PROFILE = np.array([0.78, 0.94, 1.00, 1.00, 1.00, 1.00, 1.00, 0.94, 0.78], dtype=np.float64)
_GRID_WIDTH_TAPER = np.array([0.72, 0.92, 1.00, 1.00, 1.00, 1.00, 1.00, 0.92, 0.72], dtype=np.float64)


def _parse_periodic_axes(periodic: bool | str | tuple[bool, bool]) -> tuple[bool, bool]:
    """Return (periodic_x, periodic_y) matching Rust ContainerShape::periodic_axes()."""
    if isinstance(periodic, tuple) and len(periodic) == 2:
        return bool(periodic[0]), bool(periodic[1])
    if isinstance(periodic, str):
        lat = periodic.strip().lower()
        if lat in ("periodic", "periodic_xy"):
            return True, True
        if lat == "periodic_x":
            return True, False
        if lat == "periodic_y":
            return False, True
        return False, False
    p = bool(periodic)
    return p, p


def _build_bent_plate_topology() -> tuple[list[int], list[list[int]]]:
    """Build triangle indices (outward CCW) and per-segment edge pairs for 2D slicing.

    Each station s has 4 corners in CCW order looking along +tangent:
      0: (+b, +n)  1: (-b, +n)  2: (-b, -n)  3: (+b, -n)
    """
    faces: list[int] = []
    # Side quads between consecutive stations
    for s in range(N_SEGMENTS):
        b0 = s * 4
        b1 = (s + 1) * 4
        for c in range(4):
            cn = (c + 1) % 4
            i0, i1, i2, i3 = b0 + c, b0 + cn, b1 + cn, b1 + c
            faces.extend([i0, i2, i1, i0, i3, i2])
    # Start cap (station 0, normal -t)
    faces.extend([0, 1, 2, 0, 2, 3])
    # End cap (station N-1, normal +t)
    be = (N_STATIONS - 1) * 4
    faces.extend([be + 0, be + 2, be + 1, be + 0, be + 3, be + 2])

    # Each segment s is a convex 8-vertex prism (stations s and s+1) with 12 edges
    seg_edges: list[list[int]] = []
    for s in range(N_SEGMENTS):
        b0 = s * 4
        b1 = (s + 1) * 4
        edges: list[int] = []
        for c in range(4):
            cn = (c + 1) % 4
            edges.extend([b0 + c, b0 + cn])  # ring s
            edges.extend([b1 + c, b1 + cn])  # ring s+1
            edges.extend([b0 + c, b1 + c])   # longitudinal
        seg_edges.append(edges)
    return faces, seg_edges


BENT_PLATE_FACES, BENT_PLATE_SEG_EDGES = _build_bent_plate_topology()


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) v by unit quaternion q = (w, x, y, z)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    qv = np.array([x, y, z], dtype=np.float64)
    t = 2.0 * np.cross(qv, v)
    return v + w * t + np.cross(qv, t)


def quat_rotate_vec_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vector(s) v by conjugate (inverse) of unit quaternion q = (w, x, y, z)."""
    q_inv = np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)
    return quat_rotate_vec(q_inv, v)


@dataclass
class BentPlateSpec:
    """Tracks one 5-node flexible bonded plate grain in the simulation."""

    grain_idx: int
    sphere_ids: list[int]
    mat_id: int
    eq_radius_m: float
    length_m: float
    width_m: float
    thickness_m: float
    prev_binormal: np.ndarray
    flatten: bool = False
    yield_mpa: float = 10.0
    solid_vol_m3: float = 0.0
    sub_radius_m: float = 0.0


def build_bend_plate_skeleton(
    d_um: float,
    aspect_ratio: float,
    quat: np.ndarray,
    center_dim: tuple[float, float, float],
    l0_m: float,
) -> tuple[list[tuple[float, float, float]], float, dict[str, Any]]:
    """Create a 3x5 (15-node) 2D bonded plate grid matching 100% of true grain solid volume.

    Nodes are ordered row-major (row in {0, 1, 2} across width, col in {0..4} along length),
    so row 1 (indices 5..9) is the 5-station center spine and rows 0 & 2 guard lateral width.
    Returns (world_centers_dim, sub_radius_dim, geom_info_m).
    """
    d_m = d_um * 1e-6
    r_eq_m = 0.5 * d_m
    solid_vol_m3 = (math.pi / 6.0) * (d_m ** 3)

    # Exact union volume of 3x5 orthogonal grid with spacing s = gamma * r_sub (gamma = 1.75):
    # sqrt(2)*gamma = 2.475 > 2 => zero diagonal/triple overlaps; 22 orthogonal lens overlaps.
    gamma = 1.75
    n_nodes = 15.0
    n_edges = 22.0
    c_union = n_nodes * (4.0 / 3.0) * math.pi - n_edges * (math.pi / 12.0) * (4.0 + gamma) * ((2.0 - gamma) ** 2)
    r_sub_m = (solid_vol_m3 / c_union) ** (1.0 / 3.0)
    spacing_m = gamma * r_sub_m

    length_m = 4.0 * spacing_m + 2.0 * r_sub_m   # 9.0 * r_sub ~ 1.845 d
    width_m = 2.0 * spacing_m + 2.0 * r_sub_m    # 5.5 * r_sub ~ 1.128 d
    thickness_m = 2.0 * r_sub_m                  # 2.0 * r_sub ~ 0.410 d

    local_u = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64) * spacing_m
    local_v = np.array([-1.0, 0.0, 1.0], dtype=np.float64) * spacing_m

    t0 = quat_rotate_vec(quat, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    b0 = quat_rotate_vec(quat, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    b0 /= max(float(np.linalg.norm(b0)), 1e-12)

    cx, cy, cz = center_dim
    centers_dim: list[tuple[float, float, float]] = []
    for v in local_v:
        for u in local_u:
            off_dim = (t0 * u + b0 * v) / l0_m
            centers_dim.append((cx + float(off_dim[0]), cy + float(off_dim[1]), cz + float(off_dim[2])))

    info = {
        "eq_radius_m": r_eq_m,
        "length_m": length_m,
        "width_m": width_m,
        "thickness_m": thickness_m,
        "sub_radius_m": r_sub_m,
        "init_binormal": b0,
        "solid_vol_m3": solid_vol_m3,
    }
    return centers_dim, float(r_sub_m / l0_m), info


def _unwrap_periodic_chain(
    nodes_m: np.ndarray,
    w_m: float,
    d_m: float,
    periodic: bool | str | tuple[bool, bool],
) -> np.ndarray:
    """Wrap center node into [0, W) x [0, D) and unwrap all nodes relative to it on periodic axes only."""
    pts = nodes_m.copy()
    per_x, per_y = _parse_periodic_axes(periodic)
    if not per_x and not per_y:
        return pts
    mid_idx = 7 if pts.shape[0] == 15 else (pts.shape[0] // 2)
    mid = pts[mid_idx].copy()
    if per_x and w_m > 0.0:
        mid_w = mid[0] % w_m
        dx = pts[:, 0] - mid[0]
        dx -= w_m * np.round(dx / w_m)
        pts[:, 0] = mid_w + dx
    if per_y and d_m > 0.0:
        mid_d = mid[1] % d_m
        dy = pts[:, 1] - mid[1]
        dy -= d_m * np.round(dy / d_m)
        pts[:, 1] = mid_d + dy
    return pts


def _catmull_rom_9(nodes: np.ndarray, tip_ext: float) -> np.ndarray:
    """Interpolate 5 spine nodes into 9 smooth stations with tapered tip extensions."""
    p = nodes
    t_start = p[1] - p[0]
    ns = float(np.linalg.norm(t_start))
    t_start = t_start / ns if ns > 1e-12 else np.array([1.0, 0.0, 0.0])
    t_end = p[4] - p[3]
    ne = float(np.linalg.norm(t_end))
    t_end = t_end / ne if ne > 1e-12 else np.array([1.0, 0.0, 0.0])

    p_ext = np.zeros((7, 3), dtype=np.float64)
    p_ext[1:6] = p
    p_ext[0] = p[0] - t_start * max(ns, tip_ext)
    p_ext[6] = p[4] + t_end * max(ne, tip_ext)

    out = np.zeros((N_STATIONS, 3), dtype=np.float64)
    for k in range(N_STATIONS):
        u = 0.5 * k
        seg = min(int(math.floor(u)), 3)
        t = u - seg
        p0, p1, p2, p3 = p_ext[seg], p_ext[seg + 1], p_ext[seg + 2], p_ext[seg + 3]
        t2 = t * t
        t3 = t2 * t
        out[k] = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
    out[0] = out[0] - t_start * tip_ext
    out[-1] = out[-1] + t_end * tip_ext
    return out


def reconstruct_bent_plate_mesh(
    nodes_m: np.ndarray,
    spec: BentPlateSpec,
    *,
    w_m: float,
    d_m: float,
    periodic: bool | str | tuple[bool, bool],
    platen_z_m: Optional[float] = None,
) -> tuple[np.ndarray, float]:
    """Reconstruct a 36-vertex continuous hexagonal bent plate from its 3x5 grid (or 5-node spine).

    For 15-node (3x5) plates, every vertex is bounded within the DEM sub-sphere contact
    envelope, guaranteeing zero floor/platen penetration.
    Updates spec.prev_binormal in place and returns (verts_m [36, 3], bend_angle_deg).
    """
    pts_all = _unwrap_periodic_chain(np.asarray(nodes_m, dtype=np.float64), w_m, d_m, periodic)
    is_grid = pts_all.shape[0] == 15
    pts = pts_all[5:10] if is_grid else pts_all[:5]

    chords = np.diff(pts, axis=0)
    cnorms = np.linalg.norm(chords, axis=1, keepdims=True)
    chords_u = chords / np.maximum(cnorms, 1e-12)
    cos_end = float(np.clip(np.dot(chords_u[0], chords_u[3]), -1.0, 1.0))
    end_angle_deg = math.degrees(math.acos(cos_end))
    hinge_sum_deg = 0.0
    for h in range(3):
        c_h = float(np.clip(np.dot(chords_u[h], chords_u[h + 1]), -1.0, 1.0))
        hinge_sum_deg += math.degrees(math.acos(c_h))
    bend_angle_deg = max(end_angle_deg, hinge_sum_deg)

    r_sub = spec.sub_radius_m if spec.sub_radius_m > 0.0 else (0.5 * spec.thickness_m)
    tip_ext = (0.62 * r_sub) if is_grid else (0.11 * spec.length_m)
    spine = _catmull_rom_9(pts, tip_ext)

    tangents = np.zeros_like(spine)
    tangents[0] = spine[1] - spine[0]
    tangents[-1] = spine[-1] - spine[-2]
    tangents[1:-1] = spine[2:] - spine[:-2]
    tnorm = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(tnorm, 1e-12)

    binormals = np.zeros_like(spine)
    hw_stations = np.zeros(N_STATIONS, dtype=np.float64)
    if is_grid:
        row_lo = pts_all[0:5]
        row_hi = pts_all[10:15]
        span5 = row_hi - row_lo
        hw5 = 0.5 * np.linalg.norm(span5, axis=1) + 0.70 * r_sub
        # Interpolate 5-station binormals and half-widths to the 9 Catmull-Rom stations
        for s in range(N_STATIONS):
            u = 0.5 * s
            k0 = min(int(math.floor(u)), 3)
            frac = u - k0
            b_raw = (1.0 - frac) * span5[k0] + frac * span5[k0 + 1]
            b_raw = b_raw - np.dot(b_raw, tangents[s]) * tangents[s]
            bn = float(np.linalg.norm(b_raw))
            if bn < 1e-9:
                b_raw = spec.prev_binormal - np.dot(spec.prev_binormal, tangents[s]) * tangents[s]
                bn = float(np.linalg.norm(b_raw))
            binormals[s] = b_raw / max(bn, 1e-12)
            hw_stations[s] = ((1.0 - frac) * hw5[k0] + frac * hw5[k0 + 1]) * _GRID_WIDTH_TAPER[s]
        spec.prev_binormal = binormals[4].copy()
    else:
        t_mid = tangents[N_STATIONS // 2]
        b_ref = spec.prev_binormal - np.dot(spec.prev_binormal, t_mid) * t_mid
        bn = float(np.linalg.norm(b_ref))
        if bn < 1e-6:
            arb = np.array([0.0, 0.0, 1.0]) if abs(t_mid[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            b_ref = np.cross(t_mid, arb)
            bn = float(np.linalg.norm(b_ref))
        b_mid = b_ref / max(bn, 1e-12)

        bend_axis = np.cross(chords_u[0], chords_u[3])
        ba_norm = float(np.linalg.norm(bend_axis))
        if ba_norm > 0.18:
            ba_u = bend_axis / ba_norm
            if np.dot(ba_u, b_mid) < 0.0:
                ba_u = -ba_u
            blend = min(0.35, 0.5 * ba_norm)
            b_mid = (1.0 - blend) * b_mid + blend * ba_u
            b_mid -= np.dot(b_mid, t_mid) * t_mid
            b_mid /= max(float(np.linalg.norm(b_mid)), 1e-12)

        spec.prev_binormal = b_mid.copy()
        binormals[4] = b_mid
        for k in range(5, N_STATIONS):
            b = binormals[k - 1] - np.dot(binormals[k - 1], tangents[k]) * tangents[k]
            binormals[k] = b / max(float(np.linalg.norm(b)), 1e-12)
        for k in range(3, -1, -1):
            b = binormals[k + 1] - np.dot(binormals[k + 1], tangents[k]) * tangents[k]
            binormals[k] = b / max(float(np.linalg.norm(b)), 1e-12)
        hw_stations[:] = 0.5 * spec.width_m * _WIDTH_PROFILE

    normals = np.cross(tangents, binormals)
    nnorm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nnorm, 1e-12)

    verts = np.zeros((VERTS_PER_BENT_PLATE, 3), dtype=np.float64)
    ht_base = (0.90 * r_sub) if is_grid else (0.5 * spec.thickness_m)
    for s in range(N_STATIONS):
        hw = hw_stations[s]
        ht = ht_base * _THICK_PROFILE[s]
        p_s = spine[s]
        b_s = binormals[s] * hw
        n_s = normals[s] * ht
        o = s * 4
        verts[o + 0] = p_s + b_s + n_s
        verts[o + 1] = p_s - b_s + n_s
        verts[o + 2] = p_s - b_s - n_s
        verts[o + 3] = p_s + b_s - n_s

    # Enforce physical floor & platen bounds
    verts[:, 2] = np.maximum(verts[:, 2], 0.0)
    if platen_z_m is not None and math.isfinite(platen_z_m):
        verts[:, 2] = np.minimum(verts[:, 2], float(platen_z_m))

    return verts, bend_angle_deg


class FlatteningTracker:
    """Progressive contact-imprinted vertex flattening with pore-bulge volume conservation.

    Works on:
      - Ductile polyhedra (deform_flatten=True, deform_bend=False): tracks
        irreversible local-frame vertex offsets so indentation accumulates smoothly
        as compaction stress rises.
      - Bent plates (deform_bend=True, deform_flatten=True): indents and
        pinches bent-plate vertices where rigid quartz presses into the plate.
    """

    def __init__(self, w_m: float, d_m: float, h_m: float, periodic: bool | str | tuple[bool, bool]) -> None:
        self.w_m = float(w_m)
        self.d_m = float(d_m)
        self.h_m = float(h_m)
        self.periodic_x, self.periodic_y = _parse_periodic_axes(periodic)
        self.periodic = self.periodic_x or self.periodic_y
        self._poly_local: dict[int, np.ndarray] = {}
        self._poly_init_r: dict[int, np.ndarray] = {}
        self.last_mean_indent_ratio: float = 0.0
        self.last_max_indent_ratio: float = 0.0

    def deform_polyhedra_frame(
        self,
        poly_geo: dict[str, Any],
        flatten_flags: list[bool],
        yield_mpas: list[float],
        stress_mpa: float,
        platen_z_m: Optional[float],
        extra_rigid_centers_m: Optional[np.ndarray] = None,
        extra_rigid_radii_m: Optional[np.ndarray] = None,
    ) -> tuple[dict[str, Any], float, float]:
        """Apply progressive contact-imprinted vertex flattening to flagged polyhedra.

        Returns (updated_poly_geo, mean_indent_ratio, max_indent_ratio).
        """
        centers = np.asarray(poly_geo["centers_m"], dtype=np.float64).reshape(-1, 3)
        quats = np.asarray(poly_geo["quats"], dtype=np.float64).reshape(-1, 4)
        eqr = np.asarray(poly_geo["eq_radii_m"], dtype=np.float64)
        verts = np.asarray(poly_geo["vertices_m"], dtype=np.float64).reshape(-1, 3).copy()
        offs = np.asarray(poly_geo["offsets"], dtype=np.int64)
        n_poly = len(centers)

        if n_poly == 0 or not any(flatten_flags[:n_poly]):
            return poly_geo, 0.0, 0.0

        obs_c = centers
        obs_r = eqr
        if extra_rigid_centers_m is not None and len(extra_rigid_centers_m) > 0:
            obs_c = np.vstack([centers, extra_rigid_centers_m])
            obs_r = np.concatenate([eqr, extra_rigid_radii_m])

        indent_ratios: list[float] = []

        for j in range(n_poly):
            if j >= len(flatten_flags) or not flatten_flags[j]:
                continue
            i0, i1 = int(offs[j]), int(offs[j + 1])
            if i1 - i0 < 4:
                continue
            cj = centers[j]
            qj = quats[j]
            rj = max(float(eqr[j]), 1e-7)
            ympa = max(float(yield_mpas[j]) if j < len(yield_mpas) and yield_mpas[j] > 0 else 10.0, 1.0)

            if j not in self._poly_local:
                v_rel = verts[i0:i1] - cj
                v_loc = np.array([quat_rotate_vec_inv(qj, vr) for vr in v_rel], dtype=np.float64)
                self._poly_local[j] = v_loc
                self._poly_init_r[j] = np.linalg.norm(v_loc, axis=1)

            v_loc = self._poly_local[j]
            r0 = self._poly_init_r[j]

            v_world = cj + np.array([quat_rotate_vec(qj, vl) for vl in v_loc], dtype=np.float64)
            v_rel = v_world - cj

            drive = float(np.clip((stress_mpa - 0.25 * ympa) / max(ympa, 2.0), 0.0, 4.5))
            contacted = np.zeros(len(v_world), dtype=bool)
            inward_sum = 0.0

            if drive > 0.01:
                diff_all = obs_c - cj
                if self.periodic_x and self.w_m > 0.0:
                    diff_all[:, 0] -= self.w_m * np.round(diff_all[:, 0] / self.w_m)
                if self.periodic_y and self.d_m > 0.0:
                    diff_all[:, 1] -= self.d_m * np.round(diff_all[:, 1] / self.d_m)
                dists = np.linalg.norm(diff_all, axis=1)
                reach = rj * 1.45 + obs_r * 1.15
                nbrs = np.where((dists > 1e-9) & (dists < reach))[0]

                for k in nbrs:
                    if k == j:
                        continue
                    n_vec = diff_all[k] / dists[k]
                    rk = float(obs_r[k])
                    imprint = min(0.36 * rj, (0.045 + 0.065 * min(drive, 3.2)) * rj)
                    plane_d = max(0.34 * rj, dists[k] - rk * 0.96 - imprint)
                    proj = v_rel @ n_vec
                    over = proj - plane_d
                    mask = over > 0.0
                    if np.any(mask):
                        push = np.minimum(over[mask], 0.42 * r0[mask])
                        v_rel[mask] -= push[:, None] * n_vec[None, :]
                        contacted[mask] = True
                        inward_sum += float(np.sum(push))

                floor_margin = 0.08 * rj * min(drive, 2.5)
                z_world = cj[2] + v_rel[:, 2]
                m_floor = z_world < floor_margin
                if np.any(m_floor):
                    new_z = np.maximum(z_world[m_floor], 0.002 * rj)
                    dz = np.maximum(0.0, new_z - z_world[m_floor])
                    v_rel[m_floor, 2] = new_z - cj[2]
                    contacted[m_floor] = True
                    inward_sum += float(np.sum(dz))

                if platen_z_m is not None:
                    plat_plane = platen_z_m - 0.04 * rj * min(drive, 2.5)
                    z_world = cj[2] + v_rel[:, 2]
                    m_plat = z_world > plat_plane
                    if np.any(m_plat):
                        push_z = np.minimum(z_world[m_plat] - plat_plane, 0.38 * rj)
                        v_rel[m_plat, 2] -= push_z
                        contacted[m_plat] = True
                        inward_sum += float(np.sum(push_z))

                free_mask = ~contacted
                if inward_sum > 0.0 and np.any(free_mask):
                    n_free = int(np.sum(free_mask))
                    bulge_each = min(0.16 * rj, 0.65 * inward_sum / max(n_free, 1))
                    vr_free = v_rel[free_mask]
                    norms = np.linalg.norm(vr_free, axis=1, keepdims=True)
                    dirs = vr_free / np.maximum(norms, 1e-12)
                    max_r = 1.24 * r0[free_mask]
                    new_r = np.minimum(norms[:, 0] + bulge_each, max_r)
                    v_rel[free_mask] = dirs * new_r[:, None]

                v_loc_new = np.array([quat_rotate_vec_inv(qj, vr) for vr in v_rel], dtype=np.float64)
                self._poly_local[j] = v_loc_new

            v_final = cj + np.array([quat_rotate_vec(qj, vl) for vl in self._poly_local[j]], dtype=np.float64)
            verts[i0:i1] = v_final

            r_cur = np.linalg.norm(self._poly_local[j], axis=1)
            rel_def = np.abs(r_cur - r0) / np.maximum(r0, 1e-9)
            indent_ratios.append(float(np.mean(rel_def)))

        out_geo = dict(poly_geo)
        out_geo["vertices_m"] = verts
        mean_r = float(np.mean(indent_ratios)) if indent_ratios else 0.0
        max_r = float(np.max(indent_ratios)) if indent_ratios else 0.0
        self.last_mean_indent_ratio = mean_r
        self.last_max_indent_ratio = max_r
        return out_geo, mean_r, max_r

    def deform_bent_plate_vertices(
        self,
        verts_m: np.ndarray,
        spec: BentPlateSpec,
        rigid_centers_m: np.ndarray,
        rigid_radii_m: np.ndarray,
        stress_mpa: float,
        platen_z_m: Optional[float],
    ) -> tuple[np.ndarray, float]:
        """Apply Mode 2 contact-imprinted pinch/flattening on top of a Mode 1 bent plate."""
        ympa = max(spec.yield_mpa, 1.0)
        drive = float(np.clip((stress_mpa - 0.25 * ympa) / max(ympa, 2.0), 0.0, 4.5))
        if drive <= 0.01 or rigid_centers_m.shape[0] == 0:
            return verts_m, 0.0

        v = verts_m.copy()
        center = np.mean(v, axis=0)
        diff = rigid_centers_m - center
        if self.periodic_x and self.w_m > 0.0:
            diff[:, 0] -= self.w_m * np.round(diff[:, 0] / self.w_m)
        if self.periodic_y and self.d_m > 0.0:
            diff[:, 1] -= self.d_m * np.round(diff[:, 1] / self.d_m)
        dists = np.linalg.norm(diff, axis=1)
        reach = 0.70 * spec.length_m + rigid_radii_m
        nbrs = np.where((dists > 1e-9) & (dists < reach))[0]

        max_pinch = 0.28 * spec.thickness_m
        total_disp = 0.0
        contacted = np.zeros(len(v), dtype=bool)

        for k in nbrs:
            rk = float(rigid_radii_m[k])
            ck = center + diff[k]
            dv = v - ck[None, :]
            d_vk = np.linalg.norm(dv, axis=1)
            r_eff = rk * (1.18 + 0.08 * min(drive, 3.0))
            inside = d_vk < r_eff
            if np.any(inside):
                push = np.minimum(r_eff - d_vk[inside], max_pinch)
                dirs = dv[inside] / np.maximum(d_vk[inside, None], 1e-12)
                v[inside] += dirs * push[:, None]
                contacted[inside] = True
                total_disp += float(np.sum(push))

        m_fl = v[:, 2] < 0.0
        if np.any(m_fl):
            total_disp += float(np.sum(-v[m_fl, 2]))
            v[m_fl, 2] = 0.0
            contacted[m_fl] = True
        if platen_z_m is not None:
            m_pl = v[:, 2] > platen_z_m
            if np.any(m_pl):
                total_disp += float(np.sum(v[m_pl, 2] - platen_z_m))
                v[m_pl, 2] = platen_z_m
                contacted[m_pl] = True

        free = ~contacted
        if total_disp > 0.0 and np.any(free):
            for s in range(N_STATIONS):
                sl = slice(s * 4, (s + 1) * 4)
                if np.all(free[sl]):
                    sc = np.mean(v[sl], axis=0)
                    rad = v[sl] - sc[None, :]
                    v[sl] = sc[None, :] + rad * (1.0 + min(0.14, 0.04 * drive))

        mean_ratio = float(total_disp / max(len(v) * spec.thickness_m, 1e-12))
        return v, mean_ratio


def slice_bent_plate_2d(
    verts_mm: np.ndarray,
    ax_idx: int,
    slice_pos: float,
    u_idx: int,
    v_idx: int,
) -> list[np.ndarray]:
    """Slice an 8-segment bent plate mesh with plane coord[ax_idx] == slice_pos.

    Returns a list of 2D convex polygons (one per intersected segment) so
    curved C- or U-shaped bent plates render accurately without bridging chords.
    """
    polys: list[np.ndarray] = []
    if verts_mm.shape[0] < VERTS_PER_BENT_PLATE:
        return polys
    coords = verts_mm[:, ax_idx] - slice_pos
    if float(np.min(coords)) > 0.0 or float(np.max(coords)) < 0.0:
        return polys

    for edges in BENT_PLATE_SEG_EDGES:
        pts: list[tuple[float, float]] = []
        for ek in range(0, len(edges), 2):
            ia, ib = edges[ek], edges[ek + 1]
            da, db = float(coords[ia]), float(coords[ib])
            if (da <= 0.0 and db >= 0.0) or (da >= 0.0 and db <= 0.0):
                denom = db - da
                t = (-da / denom) if abs(denom) > 1e-9 else 0.5
                pu = float(verts_mm[ia, u_idx] + t * (verts_mm[ib, u_idx] - verts_mm[ia, u_idx]))
                pv = float(verts_mm[ia, v_idx] + t * (verts_mm[ib, v_idx] - verts_mm[ia, v_idx]))
                pts.append((pu, pv))
        # Deduplicate vertex-coincident hits and reject degenerate/zero-area slivers
        uniq: list[tuple[float, float]] = []
        for pu, pv in pts:
            if not any((pu - qu) ** 2 + (pv - qv) ** 2 < 1e-8 for qu, qv in uniq):
                uniq.append((pu, pv))
        if len(uniq) < 3:
            continue
        arr = np.asarray(uniq, dtype=np.float64)
        cu = float(np.mean(arr[:, 0]))
        cv = float(np.mean(arr[:, 1]))
        ang = np.arctan2(arr[:, 1] - cv, arr[:, 0] - cu)
        ordered = arr[np.argsort(ang)]
        # Shoelace area in mm^2
        u_o, v_o = ordered[:, 0], ordered[:, 1]
        area2 = abs(float(np.dot(u_o, np.roll(v_o, -1)) - np.dot(v_o, np.roll(u_o, -1))))
        if area2 < 4e-5:
            continue
        polys.append(ordered)
    return polys
