"""Porosity, specific surface area, and permeability estimators for pySedPack."""

from __future__ import annotations

import math
from typing import Optional, Tuple
import numpy as np

from .specs import PoropermResult
from .units import perm_m2_to_darcy, perm_m2_to_md

DARCY_TO_M2: float = 9.869233e-13


def kozeny_carman_from_sv(
    porosity: float,
    sv_m_inv: float,
    c_kc: float = 5.0,
) -> float:
    """Kozeny-Carman permeability in m^2: k = phi^3 / (c_KC * S_v^2)."""
    if porosity <= 0.0 or sv_m_inv <= 0.0 or c_kc <= 0.0:
        return 0.0
    return float((porosity ** 3) / (c_kc * (sv_m_inv ** 2)))


def berg_permeability_m2(
    porosity: float,
    d50_m: float,
    sorting_phi: float = 0.0,
) -> float:
    """Berg (1970) permeability in m^2 from porosity, median grain size, and phi-sorting.

    k_Darcy = 5.1e-6 * phi_percent^5.1 * d50_mm^2 * exp(-1.385 * P_phi), with phi_percent = 100 * porosity
    """
    if porosity <= 0.0 or d50_m <= 0.0:
        return 0.0
    d50_mm = float(d50_m) * 1000.0
    # Berg (1970) P_phi is P90 - P10 in phi units (~2.563 * sigma_phi for log-normal grains).
    p_phi = 2.563 * float(sorting_phi)
    k_darcy = 5.1e-6 * ((float(porosity) * 100.0) ** 5.1) * (d50_mm ** 2) * math.exp(-1.385 * p_phi)
    return float(k_darcy * DARCY_TO_M2)


def rumpf_gupte_permeability_m2(porosity: float, d50_m: float) -> float:
    """Rumpf & Gupte (1971) permeability in m^2: k = (phi^5.5 / 5.6) * d50^2."""
    if porosity <= 0.0 or d50_m <= 0.0:
        return 0.0
    return float(((float(porosity) ** 5.5) / 5.6) * (float(d50_m) ** 2))


def areal_void_fraction_2d(
    positions_m: np.ndarray,
    radii_m: np.ndarray,
    width_m: float,
    height_m: float,
) -> float:
    """Compute 2D areal void fraction (1 - solid area fraction) for z-locked packings."""
    if width_m <= 0.0 or height_m <= 0.0:
        raise ValueError("width_m and height_m must be positive")
    pos = np.asarray(positions_m, dtype=np.float64)
    rad = np.asarray(radii_m, dtype=np.float64)
    if rad.size == 0:
        return 1.0
    if pos.ndim != 2 or pos.shape[0] != rad.shape[0] or pos.shape[1] < 2:
        raise ValueError("positions_m must have shape (N, >=2) matching radii_m")

    # Rasterize onto a deterministic 2D grid to handle any disk overlaps cleanly
    max_dim = max(width_m, height_m)
    nx = max(64, int(round(256 * (width_m / max_dim))))
    ny = max(64, int(round(256 * (height_m / max_dim))))
    dx = width_m / nx
    dy = height_m / ny

    xs = (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * dy
    solid = np.zeros((nx, ny), dtype=bool)

    for i in range(rad.shape[0]):
        r = float(rad[i])
        if r <= 0.0:
            continue
        cx = float(pos[i, 0])
        cy = float(pos[i, 1])
        ix0 = max(0, int(math.floor((cx - r) / dx)))
        ix1 = min(nx, int(math.ceil((cx + r) / dx)))
        iy0 = max(0, int(math.floor((cy - r) / dy)))
        iy1 = min(ny, int(math.ceil((cy + r) / dy)))
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        dx2 = (xs[ix0:ix1] - cx) ** 2
        dy2 = (ys[iy0:iy1] - cy) ** 2
        solid[ix0:ix1, iy0:iy1] |= (dx2[:, None] + dy2[None, :]) <= (r * r)

    return float(1.0 - np.mean(solid))


def _container_bounds(
    container,
    positions_m: np.ndarray,
    radii_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 3D domain [origin, upper] bounds from container or sphere AABB."""
    if hasattr(container, "width_m") and hasattr(container, "depth_m") and hasattr(container, "height_m"):
        origin = np.zeros(3, dtype=np.float64)
        upper = np.array(
            [float(container.width_m), float(container.depth_m), float(container.height_m)],
            dtype=np.float64,
        )
        return origin, upper
    if hasattr(container, "size_m"):
        size = np.asarray(container.size_m, dtype=np.float64)
        if size.shape == (3,):
            return np.zeros(3, dtype=np.float64), size
    if hasattr(container, "lx") and hasattr(container, "ly") and hasattr(container, "lz"):
        return np.zeros(3, dtype=np.float64), np.array(
            [float(container.lx), float(container.ly), float(container.lz)],
            dtype=np.float64,
        )
    if positions_m.size == 0:
        raise ValueError("Cannot infer domain bounds from empty packing and container")
    lo = np.min(positions_m - radii_m[:, None], axis=0)
    hi = np.max(positions_m + radii_m[:, None], axis=0)
    return lo, hi


def _voxelize_spheres_numpy(
    positions_m: np.ndarray,
    radii_m: np.ndarray,
    origin_m: np.ndarray,
    upper_m: np.ndarray,
    voxel_size_m: float,
) -> Tuple[float, float, np.ndarray]:
    """Pure-NumPy 3D sphere union voxelizer returning (porosity, sv_m_inv, pore_grid)."""
    spans = upper_m - origin_m
    if np.any(spans <= 0.0):
        raise ValueError("Container domain spans must be positive")
    dims = np.maximum(1, np.round(spans / voxel_size_m).astype(int))
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    dx, dy, dz = spans[0] / nx, spans[1] / ny, spans[2] / nz

    xs = origin_m[0] + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys = origin_m[1] + (np.arange(ny, dtype=np.float64) + 0.5) * dy
    zs = origin_m[2] + (np.arange(nz, dtype=np.float64) + 0.5) * dz

    solid = np.zeros((nx, ny, nz), dtype=bool)
    for i in range(radii_m.shape[0]):
        r = float(radii_m[i])
        if r <= 0.0:
            continue
        cx, cy, cz = float(positions_m[i, 0]), float(positions_m[i, 1]), float(positions_m[i, 2])
        ix0 = max(0, int(math.floor((cx - r - origin_m[0]) / dx)))
        ix1 = min(nx, int(math.ceil((cx + r - origin_m[0]) / dx)))
        iy0 = max(0, int(math.floor((cy - r - origin_m[1]) / dy)))
        iy1 = min(ny, int(math.ceil((cy + r - origin_m[1]) / dy)))
        iz0 = max(0, int(math.floor((cz - r - origin_m[2]) / dz)))
        iz1 = min(nz, int(math.ceil((cz + r - origin_m[2]) / dz)))
        if ix0 >= ix1 or iy0 >= iy1 or iz0 >= iz1:
            continue
        dx2 = (xs[ix0:ix1] - cx) ** 2
        dy2 = (ys[iy0:iy1] - cy) ** 2
        dz2 = (zs[iz0:iz1] - cz) ** 2
        dist2 = dx2[:, None, None] + dy2[None, :, None] + dz2[None, None, :]
        solid[ix0:ix1, iy0:iy1, iz0:iz1] |= dist2 <= (r * r)

    pore_grid = ~solid
    porosity = float(np.mean(pore_grid))

    # Stereological surface area per unit bulk volume from voxel face transitions
    face_area_x = float(np.count_nonzero(solid[1:, :, :] != solid[:-1, :, :])) * (dy * dz)
    face_area_y = float(np.count_nonzero(solid[:, 1:, :] != solid[:, :-1, :])) * (dx * dz)
    face_area_z = float(np.count_nonzero(solid[:, :, 1:] != solid[:, :, :-1])) * (dx * dy)
    bulk_volume = float(spans[0] * spans[1] * spans[2])
    sv_m_inv = float((2.0 / 3.0) * (face_area_x + face_area_y + face_area_z) / bulk_volume)

    return porosity, sv_m_inv, pore_grid


def _run_pnm_permeability(
    pore_grid: np.ndarray,
    voxel_size_m: float,
) -> Tuple[float, float, float]:
    """Compute directional (kx, ky, kz) permeability in m^2 via PoreSpy SNOW2 + OpenPNM."""
    try:
        import openpnm as op
        import porespy as ps
    except ImportError as exc:
        raise ImportError(
            "Optional pore-network permeability requires porespy and openpnm. "
            "Install separately with: pip install porespy\npip install openpnm"
        ) from exc

    snow_out = ps.networks.snow2(pore_grid, voxel_size=voxel_size_m)
    pn = op.io.network_from_porespy(snow_out.network)
    pn.add_model_collection(op.models.collections.geometry.spheres_and_cylinders)
    pn.regenerate_models()

    phase = op.phase.Phase(network=pn)
    phase["pore.viscosity"] = 1.0e-3
    phase.add_model_collection(op.models.collections.physics.basic)
    phase.regenerate_models()

    nx, ny, nz = pore_grid.shape
    lengths = (nx * voxel_size_m, ny * voxel_size_m, nz * voxel_size_m)
    areas = (
        (ny * voxel_size_m) * (nz * voxel_size_m),
        (nx * voxel_size_m) * (nz * voxel_size_m),
        (nx * voxel_size_m) * (ny * voxel_size_m),
    )
    boundary_pairs = (
        ("xmin", "xmax"),
        ("ymin", "ymax"),
        ("zmin", "zmax"),
    )

    k_dirs = []
    for (inlet, outlet), length_m, area_m2 in zip(boundary_pairs, lengths, areas):
        inlet_pores = pn.pores(inlet)
        outlet_pores = pn.pores(outlet)
        if inlet_pores.size == 0 or outlet_pores.size == 0:
            k_dirs.append(0.0)
            continue
        flow = op.algorithms.StokesFlow(network=pn, phase=phase)
        flow.set_value_BC(pores=inlet_pores, values=1.0)
        flow.set_value_BC(pores=outlet_pores, values=0.0)
        flow.run()
        q = float(flow.rate(pores=inlet_pores, mode="group")[0])
        k_val = abs(q) * 1.0e-3 * length_m / area_m2
        k_dirs.append(float(k_val))

    return (k_dirs[0], k_dirs[1], k_dirs[2])


def estimate_poroperm(
    positions_m: np.ndarray,
    radii_m: np.ndarray,
    container,
    voxel_size_m: Optional[float] = None,
    d50_m: Optional[float] = None,
    sorting_phi: float = 0.0,
    use_pnm: bool = False,
) -> PoropermResult:
    """Estimate 3D porosity, specific surface area, and permeability from a sphere packing."""
    if getattr(container, "mode", None) == "2d":
        raise ValueError(
            "Permeability estimation is not physically valid in 2D z-locked mode; "
            "use areal_void_fraction_2d() instead."
        )

    pos = np.asarray(positions_m, dtype=np.float64)
    rad = np.asarray(radii_m, dtype=np.float64)
    if rad.size > 0 and (pos.ndim != 2 or pos.shape != (rad.shape[0], 3)):
        raise ValueError("positions_m must have shape (N, 3) matching radii_m")

    origin_m, upper_m = _container_bounds(container, pos, rad)
    # Use the sediment bed, not the empty headspace above it: clip the vertical top
    # at the highest grain surface so porosity and permeability describe the deposit.
    if pos.size > 0:
        bed_top = float(np.max(pos[:, 2] + rad))
        if origin_m[2] < bed_top < upper_m[2]:
            upper_m = upper_m.copy()
            upper_m[2] = bed_top
    spans = upper_m - origin_m

    if voxel_size_m is None:
        max_span = float(np.max(spans))
        if rad.size > 0:
            min_r = float(np.min(rad))
            voxel_size_m = max(min_r / 4.0, max_span / 96.0)
        else:
            voxel_size_m = max_span / 32.0
    if voxel_size_m <= 0.0:
        raise ValueError("voxel_size_m must be positive")

    # Prefer Rust extension voxelizer when available, otherwise use pure-NumPy fallback
    porosity: float
    sv_m_inv: float
    pore_grid: np.ndarray
    try:
        from . import _core  # type: ignore[attr-defined]
    except ImportError:
        _core = None

    if _core is not None and hasattr(_core, "voxelize_spheres"):
        nx, ny, nz, _vs, _orig, porosity, sv_m_inv, pore_raw = _core.voxelize_spheres(
            pos.tolist(), rad.tolist(), origin_m.tolist(), upper_m.tolist(), float(voxel_size_m)
        )
        porosity = float(porosity)
        sv_m_inv = float(sv_m_inv)
        # Rust grid is (nz, ny, nx); use (nx, ny, nz) like the NumPy path so PNM flow axes match.
        pore_grid = (
            np.frombuffer(pore_raw, dtype=np.uint8)
            .reshape((int(nz), int(ny), int(nx)))
            .transpose(2, 1, 0)
            .astype(bool)
        )
    else:
        porosity, sv_m_inv, pore_grid = _voxelize_spheres_numpy(
            pos, rad, origin_m, upper_m, float(voxel_size_m)
        )

    if d50_m is None:
        d50_m = float(2.0 * np.median(rad)) if rad.size > 0 else 0.0

    k_kc_m2 = kozeny_carman_from_sv(porosity, sv_m_inv)
    k_kc_md = float(perm_m2_to_md(k_kc_m2))
    _ = perm_m2_to_darcy(k_kc_m2)

    k_berg_m2 = (
        berg_permeability_m2(porosity, d50_m, sorting_phi=sorting_phi)
        if d50_m > 0.0
        else None
    )
    k_rg_m2 = rumpf_gupte_permeability_m2(porosity, d50_m) if d50_m > 0.0 else None

    k_pnm_m2: Optional[Tuple[float, float, float]] = None
    method = "voxel_analytical"
    if use_pnm:
        k_pnm_m2 = _run_pnm_permeability(pore_grid, float(voxel_size_m))
        method = "voxel_pnm"

    return PoropermResult(
        porosity=porosity,
        igv=porosity,
        specific_surface_area_inv_m=sv_m_inv,
        k_kozeny_carman_md=k_kc_md,
        k_berg_md=float(perm_m2_to_md(k_berg_m2)) if k_berg_m2 is not None else None,
        k_rumpf_gupte_md=float(perm_m2_to_md(k_rg_m2)) if k_rg_m2 is not None else None,
        k_pnm_xyz_md=(
            (
                float(perm_m2_to_md(k_pnm_m2[0])),
                float(perm_m2_to_md(k_pnm_m2[1])),
                float(perm_m2_to_md(k_pnm_m2[2])),
            )
            if k_pnm_m2 is not None
            else None
        ),
        extra={
            "k_kozeny_carman_m2": k_kc_m2,
            "k_berg_m2": k_berg_m2 if k_berg_m2 is not None else 0.0,
            "k_rumpf_gupte_m2": k_rg_m2 if k_rg_m2 is not None else 0.0,
        },
    )
