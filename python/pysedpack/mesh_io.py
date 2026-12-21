"""Dependency-free loaders for real grain meshes (.obj, ASCII/binary .stl)."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def _load_obj(path: Path) -> np.ndarray:
    verts = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3)


def _load_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    is_binary = False
    if len(data) >= 84:
        n_tri = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n_tri == len(data):
            is_binary = True
    if not is_binary and data[:5].lower() == b"solid" and b"facet" in data[:2048].lower():
        verts = []
        for line in data.decode("utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("vertex"):
                parts = s.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        return np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    if len(data) < 84:
        raise ValueError(f"{path}: not a valid STL file")
    n_tri = struct.unpack_from("<I", data, 80)[0]
    if 84 + 50 * n_tri > len(data):
        raise ValueError(f"{path}: truncated binary STL")
    rec = np.frombuffer(data, dtype=np.uint8, count=50 * n_tri, offset=84).reshape(n_tri, 50)
    floats = rec[:, :48].copy().view("<f4").reshape(n_tri, 12)
    return floats[:, 3:12].reshape(-1, 3).astype(np.float64)


def load_grain_mesh_vertices(path: str | Path, *, unique: bool = True) -> np.ndarray:
    """Load vertex coordinates of a grain surface mesh from .obj or ASCII/binary .stl.

    Returns an (N, 3) float64 array in the file's own units. With unique=True,
    duplicate vertices (STL repeats each triangle corner) are removed.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".obj":
        v = _load_obj(p)
    elif suffix == ".stl":
        v = _load_stl(p)
    else:
        raise ValueError(f"unsupported mesh format {suffix!r}; expected .obj or .stl")
    if unique and len(v):
        v = np.unique(np.round(v, 12), axis=0)
    if len(v) < 4:
        raise ValueError(f"{p}: fewer than 4 vertices found")
    return v


def mesh_principal_extents(vertices: np.ndarray) -> tuple[float, float, float]:
    """Principal-axis extents (a >= b >= c) of a point cloud, for Zingg ratios b/a and c/a."""
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    c = v - v.mean(axis=0)
    cov = c.T @ c / max(len(c), 1)
    _, vecs = np.linalg.eigh(cov)
    proj = c @ vecs
    ext = proj.max(axis=0) - proj.min(axis=0)
    a, b, cc = sorted((float(x) for x in ext), reverse=True)
    return a, b, cc
