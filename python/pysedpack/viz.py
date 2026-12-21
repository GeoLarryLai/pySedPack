"""Minimalist scientific visualization for sediment packs (pySedPack)."""
from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import PatchCollection

_M2MM = 1.0e3
_AXES = {"x": 0, "y": 1, "z": 2}

DEFAULT_PALETTE = ["#E8E4D9", "#D6C7AE", "#8B6F5C", "#5C4B3B",
                   "#A9B8A0", "#B79AA8", "#9DB4C0", "#C9A66B"]
_CATEGORY_COLORS = {
    "quartz": "#F5F3EC",
    "feldspar": "#E3C8A8",
    "lithic": "#8B6F5C",
    "ductile": "#8B6F5C",
    "mica": "#5C4B3B",
}
_DEFAULT_GRAIN_NAMES = ["quartz", "feldspar", "lithic", "mica"]
_EDGE = "#2A2A2A"


def _prep(positions_m, radii_m, mat_ids=None):
    pos = np.asarray(positions_m, dtype=float)
    rad = np.asarray(radii_m, dtype=float).ravel()
    if pos.ndim != 2 or pos.shape[0] != rad.shape[0]:
        raise ValueError("positions_m must be (N, dim) and radii_m must be (N,)")
    if mat_ids is None:
        ids = np.zeros(rad.shape[0], dtype=int)
    else:
        ids = np.asarray(mat_ids).astype(int).ravel()
        if ids.shape[0] != rad.shape[0]:
            raise ValueError("mat_ids must have length N")
    return pos, rad, ids


def _get_ax(ax, figsize=(5.5, 5.5)):
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize, dpi=150)
    else:
        fig = ax.figure
    return fig, ax


def _finish(fig, save_path):
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")


def _minimal_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=3, labelsize=8)


def plot_pack_2d(positions_m, radii_m, mat_ids=None, *, ax=None, title=None,
                 palette=None, save_path=None, vertical_axis: str = "z"):
    """Draw a 2D (x-z) pack as colored circles with thin dark outlines.

    positions_m: (N, 2) [x, z] or (N, 3) [x, y, z]; for 3D input x and z are used.
    Returns (fig, ax).
    """
    pos, rad, ids = _prep(positions_m, radii_m, mat_ids)
    if pos.shape[1] == 3:
        # z-locked 2D packs use y as the vertical axis.
        xz = pos[:, [0, 1]] if vertical_axis == "y" else pos[:, [0, 2]]
    elif pos.shape[1] == 2:
        xz = pos
    else:
        raise ValueError("positions_m must have 2 or 3 columns")
    pal = list(palette) if palette is not None else DEFAULT_PALETTE
    fig, ax = _get_ax(ax)

    xz_mm = xz * _M2MM
    r_mm = rad * _M2MM
    patches = [Circle((x, z), r) for (x, z), r in zip(xz_mm, r_mm)]
    colors = [pal[i % len(pal)] for i in ids]
    ax.add_collection(PatchCollection(patches, facecolors=colors,
                                      edgecolors=_EDGE, linewidths=0.4))
    if len(rad):
        ax.set_xlim((xz_mm[:, 0] - r_mm).min(), (xz_mm[:, 0] + r_mm).max())
        ax.set_ylim((xz_mm[:, 1] - r_mm).min(), (xz_mm[:, 1] + r_mm).max())
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (mm)", fontsize=9)
    ax.set_ylabel(f"{vertical_axis} (mm)", fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    _minimal_axes(ax)
    _finish(fig, save_path)
    return fig, ax


def _grain_color(mat_id, grain_names):
    names = grain_names if grain_names is not None else _DEFAULT_GRAIN_NAMES
    if 0 <= mat_id < len(names):
        name = str(names[mat_id]).lower()
        for key, col in _CATEGORY_COLORS.items():
            if key in name:
                return col
    return DEFAULT_PALETTE[mat_id % len(DEFAULT_PALETTE)]


def plot_virtual_thin_section(positions_m, radii_m=None, mat_ids=None, *, polyhedra=None, container_mm=None,
                              slice_axis="y", slice_pos_m=None, grain_names=None,
                              epoxy_color="#2B7BBA", ax=None, title=None,
                              save_path=None):
    """Analytical virtual blue-epoxy thin section through a 3D sphere pack.

    Each sphere with |c - c_slice| < r yields a circle of radius
    r_cut = sqrt(r^2 - (c - c_slice)^2). Returns (fig, ax, areal_porosity).
    """
    if polyhedra is not None:
        return plot_polyhedra_thin_section(
            polyhedra, slice_axis=slice_axis, slice_pos_m=slice_pos_m, grain_names=grain_names,
            container_mm=container_mm, epoxy_color=epoxy_color, ax=ax, title=title, save_path=save_path)

    pos, rad, ids = _prep(positions_m, radii_m, mat_ids)
    if pos.shape[1] != 3:
        raise ValueError("plot_virtual_thin_section requires 3D positions (N, 3)")
    if slice_axis not in _AXES:
        raise ValueError("slice_axis must be one of 'x', 'y', 'z'")
    k = _AXES[slice_axis]
    plane = [i for i in range(3) if i != k]
    labels = ["x", "y", "z"]

    if slice_pos_m is None:
        slice_pos_m = 0.5 * (float((pos[:, k] - rad).min())
                             + float((pos[:, k] + rad).max()))
    d = pos[:, k] - slice_pos_m
    hit = np.abs(d) < rad
    r_cut = np.sqrt(np.maximum(rad[hit] ** 2 - d[hit] ** 2, 0.0))
    uv = pos[hit][:, plane]
    hit_ids = ids[hit]

    lo = (pos[:, plane] - rad[:, None]).min(axis=0)
    hi = (pos[:, plane] + rad[:, None]).max(axis=0)
    area = float(np.prod(hi - lo))
    solid = float(np.sum(np.pi * r_cut ** 2))
    areal_porosity = (float(np.clip(1.0 - solid / area, 0.0, 1.0))
                      if area > 0 else float("nan"))

    fig, ax = _get_ax(ax)
    ax.set_facecolor(epoxy_color)
    uv_mm, rc_mm = uv * _M2MM, r_cut * _M2MM
    patches = [Circle((u, v), r) for (u, v), r in zip(uv_mm, rc_mm)]
    colors = [_grain_color(int(i), grain_names) for i in hit_ids]
    ax.add_collection(PatchCollection(patches, facecolors=colors,
                                      edgecolors="#1E1E1E", linewidths=0.4))
    ax.set_xlim(lo[0] * _M2MM, hi[0] * _M2MM)
    ax.set_ylim(lo[1] * _M2MM, hi[1] * _M2MM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{labels[plane[0]]} (mm)", fontsize=9)
    ax.set_ylabel(f"{labels[plane[1]]} (mm)", fontsize=9)
    _minimal_axes(ax)
    ax.set_title(title if title else
                 f"Virtual thin section, {slice_axis} = {slice_pos_m * _M2MM:.3g} mm",
                 fontsize=10)

    # Scale bar: up to ~20% of window width, rounded to 1/2/5 x 10^n mm.
    width_mm = (hi[0] - lo[0]) * _M2MM
    if width_mm > 0:
        raw = 0.2 * width_mm
        mag = 10 ** np.floor(np.log10(raw))
        bar = max((m * mag for m in (1, 2, 5, 10) if m * mag <= raw), default=mag)
        x0 = lo[0] * _M2MM + 0.05 * width_mm
        y0 = lo[1] * _M2MM + 0.05 * (hi[1] - lo[1]) * _M2MM
        ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=2.0,
                solid_capstyle="butt", zorder=5)
        ax.text(x0 + bar / 2, y0, f"{bar:g} mm", color="white", fontsize=8,
                ha="center", va="bottom", zorder=5)
    ax.text(0.98, 0.02, f"areal porosity = {areal_porosity * 100:.1f}%",
            transform=ax.transAxes, color="white", fontsize=8, ha="right",
            va="bottom", zorder=5)
    _finish(fig, save_path)
    return fig, ax, areal_porosity


def _load_paxton():
    """Return (stress_mpa, igv) arrays from the Paxton (2002) benchmark."""
    from .benchmarks import PAXTON_2002_RIGID_IGV as data

    if isinstance(data, dict):
        s_key = next((k for k in data if "stress" in str(k).lower()), None)
        v_key = next((k for k in data if "igv" in str(k).lower()), None)
        if s_key is None or v_key is None:
            raise ValueError("PAXTON_2002_RIGID_IGV dict needs stress and igv keys")
        return np.asarray(data[s_key], float), np.asarray(data[v_key], float)
    if len(data) > 0 and hasattr(data[0], "effective_stress_mpa"):
        return (
            np.asarray([p.effective_stress_mpa for p in data], dtype=float),
            np.asarray([p.igv_fraction for p in data], dtype=float),
        )
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or 2 not in arr.shape:
        raise ValueError("PAXTON_2002_RIGID_IGV must be (N, 2) or (2, N)")
    if arr.shape[1] != 2:
        arr = arr.T
    return arr[:, 0], arr[:, 1]


def plot_compaction_curve(stress_mpa, porosity, *, igv=None, reference="paxton2002",
                          ax=None, title=None, save_path=None):
    """Plot porosity (and optional IGV) vs effective vertical stress (MPa).

    Returns (fig, ax).
    """
    s = np.asarray(stress_mpa, dtype=float).ravel()
    phi = np.asarray(porosity, dtype=float).ravel()
    fig, ax = _get_ax(ax, figsize=(5.5, 4.0))
    ax.plot(s, phi, "-o", color="#2B7BBA", ms=3, lw=1.4, label="Porosity")
    if igv is not None:
        ax.plot(s, np.asarray(igv, dtype=float).ravel(), "-s", color="#8B6F5C",
                ms=3, lw=1.4, label="IGV")
    if reference == "paxton2002":
        rs, rv = _load_paxton()
        ax.plot(rs, rv, "--", color="#444444", lw=1.2,
                label="Paxton (2002) rigid-grain IGV")
    elif reference is not None:
        raise ValueError("reference must be 'paxton2002' or None")
    ax.set_xlabel("Effective vertical stress (MPa)", fontsize=9)
    ax.set_ylabel("Porosity / IGV", fontsize=9)
    if title:
        ax.set_title(title, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _minimal_axes(ax)
    _finish(fig, save_path)
    return fig, ax


def export_vtp(path, positions_m, radii_m, velocities_m_s=None, mat_ids=None) -> Path:
    """Write grains as a VTK PolyData (.vtp) point cloud (ASCII XML, no VTK needed)."""
    pos, rad, ids = _prep(positions_m, radii_m, mat_ids)
    n = pos.shape[0]
    if pos.shape[1] == 2:
        pos = np.column_stack([pos, np.zeros(n)])
    elif pos.shape[1] != 3:
        raise ValueError("positions_m must have 2 or 3 columns")
    vel = None
    if velocities_m_s is not None:
        vel = np.asarray(velocities_m_s, dtype=float)
        if vel.ndim == 2 and vel.shape[1] == 2:
            vel = np.column_stack([vel, np.zeros(n)])
        if vel.shape != (n, 3):
            raise ValueError("velocities_m_s must be (N, 2) or (N, 3)")

    def arr(name, vtype, ncomp, values):
        text = " ".join(f"{v:.9g}" if vtype == "Float64" else str(int(v))
                        for v in np.ravel(values))
        return (f'        <DataArray type="{vtype}" Name="{escape(name)}" '
                f'NumberOfComponents="{ncomp}" format="ascii">\n          {text}\n'
                f'        </DataArray>\n')

    out = ['<?xml version="1.0"?>\n',
           '<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian">\n',
           '  <PolyData>\n',
           f'    <Piece NumberOfPoints="{n}" NumberOfVerts="{n}" NumberOfLines="0" '
           'NumberOfStrips="0" NumberOfPolys="0">\n',
           '      <PointData Scalars="radius">\n',
           arr("radius", "Float64", 1, rad),
           arr("mat_id", "Int32", 1, ids)]
    if vel is not None:
        out.append(arr("velocity", "Float64", 3, vel))
    out += ['      </PointData>\n', '      <Points>\n',
            arr("Points", "Float64", 3, pos), '      </Points>\n',
            '      <Verts>\n',
            arr("connectivity", "Int32", 1, np.arange(n)),
            arr("offsets", "Int32", 1, np.arange(1, n + 1)),
            '      </Verts>\n', '    </Piece>\n', '  </PolyData>\n', '</VTKFile>\n']
    path = Path(path)
    if path.suffix.lower() != ".vtp":
        path = path.with_suffix(".vtp")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(out), encoding="utf-8")
    return path



# ---------------------------------------------------------------------------
# True sphero-polyhedra: geometry helpers
# ---------------------------------------------------------------------------

MINERAL_COLORS = {
    "quartz": "#F5F3EC",
    "feldspar": "#E3C8A8",
    "lithic": "#9C7A5B",
    "ductile": "#9C7A5B",
    "mica": "#3A3632",
}


def mineral_color(mat_id, grain_names=None):
    """Mineral colour for a material id (quartz ivory, feldspar peach, mica bronze)."""
    names = list(grain_names) if grain_names is not None else _DEFAULT_GRAIN_NAMES
    if 0 <= int(mat_id) < len(names):
        name = str(names[int(mat_id)]).lower()
        for key, col in MINERAL_COLORS.items():
            if key in name:
                return col
    return DEFAULT_PALETTE[int(mat_id) % len(DEFAULT_PALETTE)]


def polyhedra_list(geometry):
    """Split a polyhedra geometry dict into a list of per-grain dicts."""
    verts = np.asarray(geometry["vertices_m"], dtype=float).reshape(-1, 3)
    offs = np.asarray(geometry["offsets"], dtype=int)
    mats = np.asarray(geometry["mat_ids"], dtype=int)
    rnd = np.asarray(geometry.get("rounding_m", np.zeros(max(len(offs) - 1, 0))), dtype=float)
    out = []
    for i in range(len(offs) - 1):
        r_val = float(rnd[i]) if i < len(rnd) else 0.0
        out.append({
            "vertices": verts[offs[i]:offs[i + 1]],
            "mat_id": int(mats[i]),
            "rounding_m": r_val,
            "index": i,
        })
    return out


def convex_faces(vertices):
    """Return (hull_vertices, list_of_polygon_faces, triangle_faces) of a convex point set.

    Polygon faces merge coplanar hull triangles so flat crystal faces are drawn as
    single polygons with crisp edges.
    """
    from scipy.spatial import ConvexHull

    v = np.asarray(vertices, dtype=float)
    hull = ConvexHull(v)
    scale = float(np.ptp(v, axis=0).max()) or 1.0
    groups: list[dict] = []
    # Coplanar grouping with the same tolerances as np.allclose(..., atol=1e-6) (rtol=1e-5),
    # accelerated by bucketing on quantised plane equations (bucket size 4e-6 > 2 * 1e-6,
    # so candidates are found in the neighbouring buckets).
    buckets: dict[tuple, list[int]] = {}
    q = 6e-5
    for simplex, eq in zip(hull.simplices, hull.equations):
        key = tuple(int(math.floor(float(c) / q)) for c in (eq[0], eq[1], eq[2], eq[3] / scale))
        found = -1
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for dw in (-1, 0, 1):
                        for gi in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz, key[3] + dw), ()):
                            ge = groups[gi]["eq"]
                            if (np.all(np.abs(ge[:3] - eq[:3]) <= 1e-6 + 1e-5 * np.abs(eq[:3]))
                                    and abs(ge[3] - eq[3]) < 1e-6 * scale):
                                found = gi
                                break
                        if found >= 0:
                            break
                    if found >= 0:
                        break
                if found >= 0:
                    break
            if found >= 0:
                break
        if found >= 0:
            groups[found]["tris"].append(simplex)
        else:
            buckets.setdefault(key, []).append(len(groups))
            groups.append({"eq": eq, "tris": [simplex]})
    polys = []
    for g in groups:
        ids = sorted({int(i) for tri in g["tris"] for i in tri})
        n = g["eq"][:3]
        c = v[ids].mean(axis=0)
        helper = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, helper)
        u /= np.linalg.norm(u)
        w = np.cross(n, u)
        ang = [np.arctan2(np.dot(v[i] - c, w), np.dot(v[i] - c, u)) for i in ids]
        polys.append([ids[k] for k in np.argsort(ang)])
    return v, polys, [list(map(int, s)) for s in hull.simplices]


def _shade(color, normal, light=(-0.35, -0.45, 0.82), ambient=0.55):
    import matplotlib.colors as mcolors

    base = np.array(mcolors.to_rgb(color))
    n = np.asarray(normal, float)
    n = n / (np.linalg.norm(n) or 1.0)
    l = np.asarray(light, float)
    l = l / np.linalg.norm(l)
    d = abs(float(np.dot(n, l)))
    f = ambient + (1.0 - ambient) * d
    return tuple(np.clip(base * f + 0.08 * (1 - f) * 0.0, 0, 1))


def _offset_convex_3d(vertices, radius):
    """Exact outer faceted surface of a convex polyhedron offset outward by rounding_radius."""
    v = np.asarray(vertices, dtype=float)
    r = float(radius)
    if r <= 1e-15 or len(v) < 4:
        return v
    try:
        from scipy.spatial import ConvexHull, HalfspaceIntersection
        hull = ConvexHull(v)
        # hull.equations has rows [nx, ny, nz, d] with n . x + d <= 0 and ||n|| = 1
        eqs = hull.equations.copy()
        eqs[:, 3] -= r  # n . x + (d - r) <= 0  <=>  n . x <= -d + r
        interior = v.mean(axis=0)
        hs = HalfspaceIntersection(eqs, interior)
        pts = np.asarray(hs.intersections, dtype=float)
        if len(pts) >= 4 and np.all(np.isfinite(pts)):
            return pts
    except Exception:
        pass
    # Safe fallback: push each vertex outward from centroid by r
    c = v.mean(axis=0)
    d = v - c
    nrm = np.linalg.norm(d, axis=1, keepdims=True)
    return v + np.where(nrm > 1e-15, d / np.maximum(nrm, 1e-15) * r, 0.0)


def plot_polyhedra_3d(geometry, *, grain_names=None, container_mm=None, ax=None,
                      elev=22.0, azim=-58.0, title=None, save_path=None,
                      edge_linewidth=0.35, figsize=(7.0, 6.0), dpi=200,
                      show_axes=True, alpha=1.0, include_rounding=True):
    """Shaded 3D Matplotlib rendering of true faceted polyhedra (flat faces, crisp edges).

    geometry: dict from SimulationRun.polyhedra / polyhedra_geometry_m (metres).
    container_mm: optional (width, depth, height) to draw the container floor outline.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    grains = polyhedra_list(geometry)
    if ax is None:
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure
    polys, colors = [], []
    allpts = []
    for g in grains:
        v_raw = _offset_convex_3d(g["vertices"], g.get("rounding_m", 0.0)) if include_rounding else g["vertices"]
        v, faces, _ = convex_faces(v_raw)
        vm = v * _M2MM
        allpts.append(vm)
        base = mineral_color(g["mat_id"], grain_names)
        c = vm.mean(axis=0)
        for f in faces:
            p = vm[f]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if np.dot(n, p.mean(axis=0) - c) < 0:
                n = -n
            polys.append(p)
            colors.append(_shade(base, n))
    if polys:
        coll = Poly3DCollection(polys, facecolors=colors, edgecolors="#232323",
                                linewidths=edge_linewidth, alpha=alpha)
        ax.add_collection3d(coll)
    pts = np.vstack(allpts) if allpts else np.zeros((1, 3))
    if container_mm is not None:
        w, d, h = container_mm
        lo = np.array([0.0, 0.0, 0.0])
        hi = np.array([w, d, max(h, float(pts[:, 2].max()))])
    else:
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    try:
        ax.set_box_aspect((hi - lo) / max(float((hi - lo).max()), 1e-12))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    if show_axes:
        ax.set_xlabel("x (mm)", fontsize=8)
        ax.set_ylabel("y (mm)", fontsize=8)
        ax.set_zlabel("z (mm)", fontsize=8)
        ax.tick_params(labelsize=7)
    else:
        ax.set_axis_off()
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.97, 0.97, 0.96, 1.0))
        axis.pane.set_edgecolor((0.85, 0.85, 0.85, 1.0))
    ax.grid(False)
    if title:
        ax.set_title(title, fontsize=10)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, ax


def polyhedra_pyvista_mesh(geometry, grain_names=None, *, include_rounding=True):
    """Build one triangulated pyvista.PolyData of all true polyhedra (real faceted meshes)."""
    import pyvista as pv

    grains = polyhedra_list(geometry)
    points, faces, rgb = [], [], []
    import matplotlib.colors as mcolors

    offset = 0
    for g in grains:
        v_raw = _offset_convex_3d(g["vertices"], g.get("rounding_m", 0.0)) if include_rounding else g["vertices"]
        v, _, tris = convex_faces(v_raw)
        vm = v * _M2MM
        col = mcolors.to_rgb(mineral_color(g["mat_id"], grain_names))
        for t in tris:
            faces.extend([3, t[0] + offset, t[1] + offset, t[2] + offset])
        points.append(vm)
        rgb.extend([col] * len(vm))
        offset += len(vm)
    mesh = pv.PolyData(np.vstack(points), np.asarray(faces, dtype=np.int64))
    mesh["rgb"] = (np.asarray(rgb) * 255).astype(np.uint8)
    return mesh


def view_3d_pyvista(positions_m, radii_m, mat_ids=None, *, show=True,
                    polyhedra=None, grain_names=None):
    """Optional interactive 3D viewer. Returns the pyvista Plotter.

    When polyhedra (geometry dict) is given, true faceted convex-hull meshes are
    drawn instead of sphere glyphs.
    """
    try:
        import pyvista as pv
    except ImportError:
        raise ImportError(
            "Interactive 3D viewing requires PyVista. "
            "Install separately with: pip install pyvista"
        ) from None
    plotter = pv.Plotter(off_screen=not show)
    if polyhedra is not None and len(polyhedra.get("offsets", [])) > 1:
        mesh = polyhedra_pyvista_mesh(polyhedra, grain_names)
        plotter.add_mesh(mesh, scalars="rgb", rgb=True, show_edges=True,
                         edge_color="#232323", line_width=1.0, smooth_shading=False)
    if positions_m is not None and len(np.asarray(positions_m).reshape(-1)) > 0 and (
        polyhedra is None or len(np.asarray(radii_m).ravel()) != len(polyhedra["mat_ids"])
    ):
        pos, rad, ids = _prep(positions_m, radii_m, mat_ids)
        if pos.shape[1] == 2:
            pos = np.column_stack([pos, np.zeros(len(pos))])
        cloud = pv.PolyData(pos)
        cloud["radius"] = rad
        cloud["mat_id"] = ids
        glyph = cloud.glyph(scale="radius", factor=1.0,
                            geom=pv.Sphere(radius=1.0, theta_resolution=16,
                                           phi_resolution=16))
        plotter.add_mesh(glyph, scalars="mat_id", cmap="copper", smooth_shading=True,
                         show_scalar_bar=False)
    if show:
        plotter.show()
    return plotter


# ---------------------------------------------------------------------------
# True polygonal virtual blue-epoxy thin sections
# ---------------------------------------------------------------------------


def slice_convex_polyhedron(vertices, plane_axis, plane_pos, faces=None):
    """Intersect a convex polyhedron with an axis-aligned plane.

    Returns the ordered 2D polygon (M, 2) in the two in-plane coordinates, or None.
    """
    v = np.asarray(vertices, dtype=float)
    k = _AXES[plane_axis] if isinstance(plane_axis, str) else int(plane_axis)
    plane = [i for i in range(3) if i != k]
    d = v[:, k] - plane_pos
    if np.all(d > 1e-15) or np.all(d < -1e-15):
        return None
    if faces is None:
        _, _, faces = convex_faces(v)
    edges = set()
    for tri in faces:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges.add(tuple(sorted((int(tri[a]), int(tri[b])))))
    pts = []
    tol = 1e-12
    for i, j in edges:
        di, dj = d[i], d[j]
        if abs(di) <= tol:
            pts.append(v[i, plane])
        if abs(dj) <= tol:
            pts.append(v[j, plane])
        if (di > tol and dj < -tol) or (di < -tol and dj > tol):
            t = di / (di - dj)
            pts.append((v[i] + t * (v[j] - v[i]))[plane])
    on = np.where(np.abs(d) <= tol)[0]
    for i in on:
        pts.append(v[i, plane])
    if len(pts) < 3:
        return None
    p = np.unique(np.round(np.asarray(pts), 15), axis=0)
    if len(p) < 3:
        return None
    c = p.mean(axis=0)
    order = np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))
    return p[order]


def polygon_area(poly):
    """Shoelace area of a 2D polygon."""
    p = np.asarray(poly, dtype=float)
    if len(p) < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _hull_2d_ccw(pts):
    """Andrew's monotone chain 2D convex hull in CCW order."""
    p = np.unique(np.round(np.asarray(pts, dtype=float), 14), axis=0)
    if len(p) < 3:
        return None
    # Sort lexicographically by (x, y)
    order = np.lexsort((p[:, 1], p[:, 0]))
    p = p[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0.0:
            lower.pop()
        lower.append(pt)
    upper = []
    for pt in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0.0:
            upper.pop()
        upper.append(pt)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=float) if len(hull) >= 3 else None


def _buffer_polygon_2d_points(poly, r):
    """Sample exact Minkowski sum (poly + disk(r)) boundary points for a CCW convex 2D polygon."""
    p = np.asarray(poly, dtype=float)
    n = len(p)
    if n < 3 or r <= 1e-15:
        return p
    # Ensure CCW orientation
    area2 = float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    if area2 < 0.0:
        p = p[::-1]
    out = []
    # Outward unit normal of edge i -> i+1 for CCW polygon is (dy, -dx) / len
    normals = []
    for i in range(n):
        e = p[(i + 1) % n] - p[i]
        el = float(np.hypot(e[0], e[1]))
        if el > 1e-15:
            normals.append(np.array([e[1] / el, -e[0] / el]))
        else:
            normals.append(np.array([0.0, 0.0]))
    for i in range(n):
        n_prev = normals[(i - 1) % n]
        n_curr = normals[i]
        vi = p[i]
        if np.dot(n_prev, n_prev) > 0.5:
            out.append(vi + r * n_prev)
        if np.dot(n_curr, n_curr) > 0.5:
            out.append(vi + r * n_curr)
        # Sample the rounded corner arc between the two outward normals (~every 6 degrees)
        if np.dot(n_prev, n_prev) > 0.5 and np.dot(n_curr, n_curr) > 0.5:
            a0 = math.atan2(n_prev[1], n_prev[0])
            a1 = math.atan2(n_curr[1], n_curr[0])
            da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
            n_arc = int(min(24, max(0, math.floor(abs(da) / math.radians(6.0)))))
            for j in range(1, n_arc + 1):
                a = a0 + da * j / (n_arc + 1)
                out.append(vi + r * np.array([math.cos(a), math.sin(a)]))
    return np.asarray(out, dtype=float)


def slice_sphero_polyhedron(vertices, rounding_r, plane_axis, plane_pos, faces=None):
    """Exact 2D cross-section of a sphero-polyhedron (core_hull + ball(rounding_r)) with plane x_k = plane_pos."""
    v = np.asarray(vertices, dtype=float)
    r = float(rounding_r)
    k = _AXES[plane_axis] if isinstance(plane_axis, str) else int(plane_axis)
    plane = [i for i in range(3) if i != k]
    d = v[:, k] - plane_pos
    if np.all(d > r + 1e-15) or np.all(d < -(r + 1e-15)):
        return None
    if r <= 1e-15:
        return slice_convex_polyhedron(v, plane_axis, plane_pos, faces=faces)
    if faces is None:
        _, _, faces = convex_faces(v)
    pts_list = []
    # Exact union of slices across |t| <= r with local disk radius sqrt(r^2 - t^2)
    for frac in (-0.6, 0.0, 0.6):
        t = frac * r
        rho = r * math.sqrt(max(0.0, 1.0 - frac * frac))
        sub = slice_convex_polyhedron(v, plane_axis, plane_pos + t, faces=faces)
        if sub is not None and len(sub) >= 3:
            pts_list.append(_buffer_polygon_2d_points(sub, rho))
    # Also include any core vertex within distance r of the slice plane (its ball caps the slice)
    angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    unit_oct = np.column_stack([np.cos(angles), np.sin(angles)])
    for i in range(len(v)):
        dist = abs(float(d[i]))
        if dist < r - 1e-15:
            rho = math.sqrt(max(0.0, r * r - dist * dist))
            pts_list.append(v[i, plane] + rho * unit_oct)
    if not pts_list:
        return None
    return _hull_2d_ccw(np.vstack(pts_list))


def polyhedra_thin_section_polygons(geometry, *, slice_axis="y", slice_pos_m=None,
                                    include_rounding=True):
    """Cut every true polyhedron with a plane; return list of (polygon_m, mat_id).

    When include_rounding=True (default), returns the exact physical outer cross-section
    of each sphero-polyhedron (core convex hull Minkowski-summed with rounding_radius).
    """
    grains = polyhedra_list(geometry)
    k = _AXES[slice_axis]
    if slice_pos_m is None:
        allv = np.asarray(geometry["vertices_m"], float).reshape(-1, 3)
        slice_pos_m = 0.5 * (float(allv[:, k].min()) + float(allv[:, k].max()))
    out = []
    for g in grains:
        rr = float(g.get("rounding_m", 0.0)) if include_rounding else 0.0
        poly = slice_sphero_polyhedron(g["vertices"], rr, slice_axis, slice_pos_m)
        if poly is None:
            continue
        out.append((poly, g["mat_id"]))
    return out, float(slice_pos_m)


def _bed_top_m(geometry, percentile=95.0, include_rounding=True):
    """Return bed-top height (m) from true polyhedra vertices (+ rounding_radius)."""
    verts = np.asarray(geometry["vertices_m"], float).reshape(-1, 3)
    offs = np.asarray(geometry["offsets"], int)
    rr = np.asarray(geometry.get("rounding_m", np.zeros(max(len(offs) - 1, 0))), float)
    tops = []
    for i in range(len(offs) - 1):
        if offs[i + 1] > offs[i]:
            r_add = float(rr[i]) if (include_rounding and i < len(rr)) else 0.0
            tops.append(float(verts[offs[i]:offs[i + 1], 2].max()) + r_add)
    return float(np.percentile(tops, percentile)) if tops else 0.0


def plot_polyhedra_thin_section(geometry, *, slice_axis="y", slice_pos_m=None,
                                grain_names=None, container_mm=None,
                                epoxy_color="#2B7BBA", ax=None, title=None,
                                save_path=None, dpi=220, vertical_axis=None,
                                z_range_mm=None, scale_bar_loc="top",
                                include_rounding=True, crop_to_bed=True,
                                bed_top_percentile=95.0, wrap_periodic=True):
    """Virtual blue-epoxy thin section through true polyhedra (real polygonal cross-sections).

    include_rounding=True (default): slices the exact physical outer surface (core + rounding_radius).
    crop_to_bed=True (default): crops vertical window to [0.0, bed_top_95] so areal porosity
    measures the actual sediment bed rather than empty epoxy above it.

    Returns (fig, ax, areal_porosity).
    """
    from matplotlib.patches import Polygon

    k = _AXES[slice_axis]
    plane = [i for i in range(3) if i != k]
    labels = ["x", "y", "z"]
    polys, slice_pos_m = polyhedra_thin_section_polygons(
        geometry, slice_axis=slice_axis, slice_pos_m=slice_pos_m,
        include_rounding=include_rounding)

    if container_mm is not None:
        dims = list(container_mm)
        lo = np.array([0.0, 0.0])
        hi = np.array([dims[plane[0]], dims[plane[1]]]) * 1e-3
    else:
        allp = np.vstack([p for p, _ in polys]) if polys else np.zeros((1, 2))
        lo = allp.min(axis=0)
        hi = allp.max(axis=0)

    if z_range_mm is not None and plane[1] == 2:
        lo[1], hi[1] = float(z_range_mm[0]) * 1e-3, float(z_range_mm[1]) * 1e-3
    elif crop_to_bed and plane[1] == 2:
        bt = _bed_top_m(geometry, percentile=bed_top_percentile, include_rounding=include_rounding)
        if bt > 0.0:
            lo[1] = 0.0
            hi[1] = min(hi[1], bt) if container_mm is not None else bt

    # Periodic lateral copies for grains straddling x=0 or x=width
    draw_polys = list(polys)
    if wrap_periodic and container_mm is not None and plane[0] in (0, 1):
        w_m = hi[0] - lo[0]
        extra = []
        for poly, mid in polys:
            if poly[:, 0].min() < lo[0]:
                sh = poly.copy()
                sh[:, 0] += w_m
                extra.append((sh, mid))
            if poly[:, 0].max() > hi[0]:
                sh = poly.copy()
                sh[:, 0] -= w_m
                extra.append((sh, mid))
        draw_polys.extend(extra)

    area = float(np.prod(hi - lo))
    solid = 0.0
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.2, 6.2 * (hi[1] - lo[1]) / max(hi[0] - lo[0], 1e-12) + 0.6), dpi=dpi)
    else:
        fig = ax.figure
    ax.set_facecolor(epoxy_color)
    for poly, mid in draw_polys:
        clipped = _clip_polygon_box(poly, lo, hi)
        solid += polygon_area(clipped)
        ax.add_patch(Polygon(poly * _M2MM, closed=True, facecolor=mineral_color(mid, grain_names),
                             edgecolor="#1B1B1B", linewidth=0.55, joinstyle="miter"))
    areal_porosity = float(np.clip(1.0 - solid / area, 0.0, 1.0)) if area > 0 else float("nan")
    ax.set_xlim(lo[0] * _M2MM, hi[0] * _M2MM)
    ax.set_ylim(lo[1] * _M2MM, hi[1] * _M2MM)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{labels[plane[0]]} (mm)", fontsize=9)
    ax.set_ylabel(f"{labels[plane[1]]} (mm)", fontsize=9)
    _minimal_axes(ax)
    ax.set_title(title if title else
                 f"Virtual thin section, {slice_axis} = {slice_pos_m * _M2MM:.3g} mm", fontsize=10)
    width_mm = (hi[0] - lo[0]) * _M2MM
    if width_mm > 0:
        raw = 0.2 * width_mm
        mag = 10 ** np.floor(np.log10(raw))
        bar = max((m * mag for m in (1, 2, 5, 10) if m * mag <= raw), default=mag)
        x0 = lo[0] * _M2MM + 0.05 * width_mm
        h_mm = (hi[1] - lo[1]) * _M2MM
        if scale_bar_loc == "top":
            y0 = lo[1] * _M2MM + 0.93 * h_mm
            ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=2.4, solid_capstyle="butt", zorder=5)
            ax.text(x0 + bar / 2, y0 - 0.02 * h_mm, f"{bar:g} mm", color="white",
                    fontsize=8, ha="center", va="top", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor=(0.0, 0.0, 0.0, 0.30), edgecolor="none"))
        else:
            y0 = lo[1] * _M2MM + 0.045 * h_mm
            ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=2.4, solid_capstyle="butt", zorder=5)
            ax.text(x0 + bar / 2, y0 + 0.015 * h_mm, f"{bar:g} mm", color="white",
                    fontsize=8, ha="center", va="bottom", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor=(0.0, 0.0, 0.0, 0.30), edgecolor="none"))
    ax.text(0.98, 0.965, f"areal porosity = {areal_porosity * 100:.1f}%",
            transform=ax.transAxes, color="white", fontsize=8, ha="right",
            va="top", zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=(0.0, 0.0, 0.0, 0.35), edgecolor="none"))
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    return fig, ax, areal_porosity


def _clip_polygon_box(poly, lo, hi):
    """Sutherland-Hodgman clip of a polygon against an axis-aligned box."""
    p = [np.asarray(q, float) for q in np.asarray(poly, float)]
    for axis, bound, sign in ((0, lo[0], 1), (0, hi[0], -1), (1, lo[1], 1), (1, hi[1], -1)):
        if not p:
            return np.zeros((0, 2))
        out = []
        for i in range(len(p)):
            cur, prv = p[i], p[i - 1]
            cin = sign * (cur[axis] - bound) >= 0
            pin = sign * (prv[axis] - bound) >= 0
            if cin != pin:
                t = (bound - prv[axis]) / (cur[axis] - prv[axis])
                out.append(prv + t * (cur - prv))
            if cin:
                out.append(cur)
        p = out
    return np.asarray(p).reshape(-1, 2)


plot_thin_section = plot_virtual_thin_section


# ---------------------------------------------------------------------------
# Animation export (offline, from recorded frames)
# ---------------------------------------------------------------------------

_ASPECT_PRESETS = {
    "16:9": (1920, 1080),
    "4:3": (1440, 1080),
    "1:1": (1080, 1080),
    "9:16": (1080, 1920),
}

_METRIC_INFO = {
    "porosity": ("Porosity  $\\phi$", "#2B7BBA"),
    "permeability_md": ("Permeability  $k$ (mD)", "#C0783C"),
    "permeability_darcy": ("Permeability  $k$ (D)", "#C0783C"),
    "deposited_volume_mm3": ("Deposited volume (mm$^3$)", "#5B8C5A"),
    "bed_height_mm": ("Bed height (mm)", "#5B8C5A"),
    "stress_mpa": ("Vertical stress (MPa)", "#8C4F6B"),
}


def kozeny_carman_md(porosity, d_m, sv_factor=6.0):
    """Analytical Kozeny-Carman permeability in millidarcy (k = phi^3 d^2 / (180 (1-phi)^2))."""
    phi = float(np.clip(porosity, 1e-6, 0.999999))
    k_m2 = (phi ** 3) * (float(d_m) ** 2) / (180.0 * (1.0 - phi) ** 2)
    return k_m2 / 9.869233e-16


def _frame_geometry(frame):
    if "polyhedra" in frame and frame["polyhedra"] is not None:
        return frame["polyhedra"]
    if "vertices_m" in frame:
        return frame
    return None


def _load_frames(frames):
    """Accept a list of frame dicts or a path to an .npz frame sequence."""
    if isinstance(frames, (str, Path)):
        data = np.load(frames, allow_pickle=True)
        return list(data["frames"])
    return list(frames)


def compute_frame_metrics(frame, *, container_mm, d50_m, bed_top_percentile=95.0, cylinder_radius_mm=None):
    """Compute porosity, permeability, deposited volume and bed height for one frame.

    Uses the true polyhedron solid volume (equivalent-sphere volume) inside the bed
    between the floor and the bed top (or the platen, whichever is lower).
    """
    g = _frame_geometry(frame)
    w, d, h = container_mm
    area_m2 = (w * 1e-3) * (d * 1e-3)
    if cylinder_radius_mm is not None:
        area_m2 = np.pi * (float(cylinder_radius_mm) * 1e-3) ** 2
    if g is None:
        pos = np.asarray(frame["positions_m"], float).reshape(-1, 3)
        rad = np.asarray(frame["radii_m"], float).ravel()
        tops = pos[:, 2] + rad
        solid = float(np.sum(4.0 / 3.0 * np.pi * rad ** 3))
    else:
        verts = np.asarray(g["vertices_m"], float).reshape(-1, 3)
        offs = np.asarray(g["offsets"], int)
        rnd = np.asarray(g.get("rounding_m", np.zeros(max(len(offs) - 1, 0))), float)
        tops = np.array([
            verts[offs[i]:offs[i + 1], 2].max() + (float(rnd[i]) if i < len(rnd) else 0.0)
            for i in range(len(offs) - 1)
        ])
        rr = np.asarray(g["eq_radii_m"], float)
        solid = float(np.sum(4.0 / 3.0 * np.pi * rr ** 3))
    bed_top = float(np.percentile(tops, bed_top_percentile)) if len(tops) else 0.0
    platen = frame.get("platen_z_m", None)
    top = bed_top
    if platen is not None and np.isfinite(platen) and platen < top:
        top = float(platen)
    top = max(top, 1e-9)
    phi = float(np.clip(1.0 - solid / (area_m2 * top), 0.0, 1.0))
    return {
        "porosity": phi,
        "permeability_md": kozeny_carman_md(phi, d50_m),
        "deposited_volume_mm3": area_m2 * bed_top * 1e9,
        "bed_height_mm": bed_top * 1e3,
        "stress_mpa": float(frame.get("stress_mpa", 0.0) or 0.0),
        "bed_top_m": bed_top,
    }


def _draw_section_panel(ax, frame, *, container_mm, slice_axis, slice_pos_m, grain_names,
                        view_height_mm, epoxy_color, wall_color="#3A3A3A",
                        scale_bar=False, porosity_badge=False, label_fontsize=9):
    from matplotlib.patches import Polygon, Rectangle

    w, d, h = container_mm
    k = _AXES[slice_axis]
    plane = [i for i in range(3) if i != k]
    width_mm = [w, d, h][plane[0]]
    g = _frame_geometry(frame)
    ax.set_facecolor(epoxy_color)
    if g is not None:
        polys, _ = polyhedra_thin_section_polygons(
            g, slice_axis=slice_axis, slice_pos_m=slice_pos_m, include_rounding=True)
        w_m = width_mm * 1e-3
        draw_polys = list(polys)
        for poly, mid in polys:
            if poly[:, 0].min() < 0.0:
                sh = poly.copy()
                sh[:, 0] += w_m
                draw_polys.append((sh, mid))
            if poly[:, 0].max() > w_m:
                sh = poly.copy()
                sh[:, 0] -= w_m
                draw_polys.append((sh, mid))
        for poly, mid in draw_polys:
            ax.add_patch(Polygon(poly * _M2MM, closed=True, facecolor=mineral_color(mid, grain_names),
                                 edgecolor="#1B1B1B", linewidth=0.5, joinstyle="miter"))
    # container walls and floor
    lw = 2.0
    ax.plot([0, 0], [0, view_height_mm], color=wall_color, lw=lw, solid_capstyle="butt", zorder=6)
    ax.plot([width_mm, width_mm], [0, view_height_mm], color=wall_color, lw=lw, solid_capstyle="butt", zorder=6)
    ax.plot([0, width_mm], [0, 0], color=wall_color, lw=lw + 0.5, solid_capstyle="butt", zorder=6)
    platen = frame.get("platen_z_m", None)
    if platen is not None and np.isfinite(platen):
        pz = float(platen) * _M2MM
        if pz <= view_height_mm + 0.3:
            thick = 0.035 * view_height_mm
            ax.add_patch(Rectangle((0, pz), width_mm, thick, facecolor="#6E6E6E",
                                   edgecolor="#2A2A2A", linewidth=0.8, zorder=7))
    ax.set_xlim(-0.04 * width_mm, width_mm * 1.04)
    ax.set_ylim(-0.03 * view_height_mm, view_height_mm)
    ax.set_aspect("equal", adjustable="box")
    labels = ["x", "y", "z"]
    ax.set_xlabel(f"{labels[plane[0]]} (mm)", fontsize=label_fontsize)
    ax.set_ylabel("z (mm)", fontsize=label_fontsize)
    ax.tick_params(labelsize=max(label_fontsize - 1, 7))
    _minimal_axes(ax)
    if scale_bar and width_mm > 0:
        raw = 0.22 * width_mm
        mag = 10 ** np.floor(np.log10(raw))
        bar = max((m * mag for m in (1, 2, 5, 10) if m * mag <= raw), default=mag)
        x0 = 0.05 * width_mm
        y0 = 0.925 * view_height_mm
        ax.plot([x0, x0 + bar], [y0, y0], color="white", lw=3.0, solid_capstyle="butt", zorder=8)
        ax.text(x0 + bar / 2, y0 - 0.012 * view_height_mm, f"{bar:g} mm", color="white",
                fontsize=max(label_fontsize, 9), ha="center", va="top", zorder=8,
                bbox=dict(boxstyle="round,pad=0.15", facecolor=(0.0, 0.0, 0.0, 0.30), edgecolor="none"))
    if porosity_badge and g is not None:
        bed_top = _bed_top_m(g, percentile=95.0, include_rounding=True)
        platen = frame.get("platen_z_m", None)
        top = bed_top
        if platen is not None and np.isfinite(platen) and platen < top:
            top = float(platen)
        if top > 1e-9:
            lo = np.array([0.0, 0.0])
            hi = np.array([width_mm * 1e-3, top])
            polys_b, _ = polyhedra_thin_section_polygons(
                g, slice_axis=slice_axis, slice_pos_m=slice_pos_m, include_rounding=True)
            solid = 0.0
            w_m = width_mm * 1e-3
            for poly, _mid in polys_b:
                solid += polygon_area(_clip_polygon_box(poly, lo, hi))
                if poly[:, 0].min() < 0.0:
                    sh = poly.copy(); sh[:, 0] += w_m
                    solid += polygon_area(_clip_polygon_box(sh, lo, hi))
                if poly[:, 0].max() > w_m:
                    sh = poly.copy(); sh[:, 0] -= w_m
                    solid += polygon_area(_clip_polygon_box(sh, lo, hi))
            phi2d = float(np.clip(1.0 - solid / (w_m * top), 0.0, 1.0))
            ax.text(0.97, 0.975, f"slice porosity = {phi2d * 100:.1f}%", transform=ax.transAxes,
                    color="white", fontsize=max(label_fontsize, 9), ha="right", va="top", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=(0.0, 0.0, 0.0, 0.35), edgecolor="none"))


def _polyhedra_3d_faces(geometry, grain_names=None, include_rounding=True):
    """Precompute shaded outer-surface faces (mm) of every true polyhedron once per frame."""
    polys, colors = [], []
    for g in polyhedra_list(geometry):
        v_raw = _offset_convex_3d(g["vertices"], g.get("rounding_m", 0.0)) if include_rounding else g["vertices"]
        try:
            v, faces, _ = convex_faces(v_raw)
        except Exception:
            continue
        vm = v * _M2MM
        base = mineral_color(g["mat_id"], grain_names)
        c = vm.mean(axis=0)
        for f in faces:
            p = vm[f]
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if np.dot(n, p.mean(axis=0) - c) < 0:
                n = -n
            polys.append(p)
            colors.append(_shade(base, n))
    return polys, colors


def _draw_pile_3d(ax, frame, *, container_mm, view_height_mm, slice_axis, slice_pos_m,
                  grain_names=None, elev=24.0, azim=-62.0, include_rounding=True,
                  face_cache=None):
    """3D true-polyhedra pile with container wireframe, slice-plane indicator and platen."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    w, d, h = container_mm
    top = float(view_height_mm)
    g = _frame_geometry(frame)
    if face_cache is None and g is not None:
        face_cache = _polyhedra_3d_faces(g, grain_names, include_rounding)
    if face_cache is not None and face_cache[0]:
        polys, colors = face_cache
        ax.add_collection3d(Poly3DCollection(polys, facecolors=colors, edgecolors="#232323",
                                             linewidths=0.35, alpha=1.0))

    # Container wireframe: floor + four vertical edges up to the view top.
    wc = "#4A4A4A"
    corners = [(0, 0), (w, 0), (w, d), (0, d)]
    for i in range(4):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % 4]
        ax.plot([x0, x1], [y0, y1], [0, 0], color=wc, lw=1.6)
        ax.plot([x0, x0], [y0, y0], [0, top], color=wc, lw=1.0, alpha=0.8)
    # Floor tint
    ax.add_collection3d(Poly3DCollection([[(0, 0, 0), (w, 0, 0), (w, d, 0), (0, d, 0)]],
                                         facecolors=[(0.90, 0.89, 0.86, 0.55)],
                                         edgecolors="none"))

    # Slice-plane indicator (thin cyan frame + light tint) where the 2D thin section cuts.
    k = _AXES[slice_axis]
    sp = float(slice_pos_m) * _M2MM
    if k == 1:
        rect = [(0, sp, 0), (w, sp, 0), (w, sp, top), (0, sp, top)]
    else:
        rect = [(sp, 0, 0), (sp, d, 0), (sp, d, top), (sp, 0, top)]
    ax.add_collection3d(Poly3DCollection([rect], facecolors=[(0.10, 0.85, 0.95, 0.13)],
                                         edgecolors="#00A6C8", linewidths=2.0, zorder=1))

    # Compaction platen when active.
    platen = frame.get("platen_z_m", None)
    if platen is not None and np.isfinite(platen):
        pz = float(platen) * _M2MM
        if pz <= top + 0.3:
            th = 0.035 * top
            box = []
            lo3, hi3 = (0, 0, pz), (w, d, pz + th)
            xs, ys, zs = (lo3[0], hi3[0]), (lo3[1], hi3[1]), (lo3[2], hi3[2])
            for z in zs:
                box.append([(xs[0], ys[0], z), (xs[1], ys[0], z), (xs[1], ys[1], z), (xs[0], ys[1], z)])
            for y in ys:
                box.append([(xs[0], y, zs[0]), (xs[1], y, zs[0]), (xs[1], y, zs[1]), (xs[0], y, zs[1])])
            for x in xs:
                box.append([(x, ys[0], zs[0]), (x, ys[1], zs[0]), (x, ys[1], zs[1]), (x, ys[0], zs[1])])
            ax.add_collection3d(Poly3DCollection(box, facecolors="#6E6E6E", edgecolors="#2A2A2A",
                                                 linewidths=0.6, alpha=0.85))

    ax.set_xlim(0, w)
    ax.set_ylim(0, d)
    ax.set_zlim(0, top)
    try:
        ax.set_box_aspect((w, d, top))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x (mm)", fontsize=11, labelpad=4)
    ax.set_ylabel("y (mm)", fontsize=11, labelpad=4)
    ax.set_zlabel("z (mm)", fontsize=11, labelpad=4)
    from matplotlib.ticker import MaxNLocator
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=10, pad=2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((0.97, 0.97, 0.96, 1.0))
        axis.pane.set_edgecolor((0.86, 0.86, 0.86, 1.0))
    ax.grid(False)
    ax.set_title("3D grain pile (cyan = slice plane)", fontsize=12, pad=2)


def _stage_weighted_indices(frames, max_frames, stage_weights, trim_settling_idle=True,
                            settling_idle_tail_frac=0.12):
    """Pick displayed frame indices so each stage gets video time proportional to its weight.

    Contiguous runs of the same "stage" are treated as one segment. When
    trim_settling_idle is True, the motionless tail of a settling run (after the last
    frame where any grain centre moved more than ~1% of the median grain diameter) is
    shortened, keeping only settling_idle_tail_frac of that tail so the landed pile is
    shown briefly before shaking starts. Each segment keeps its first and last frame.
    """
    n = len(frames)
    stages = [str(fr.get("stage", "")) for fr in frames]
    runs = []
    start = 0
    for i in range(1, n + 1):
        if i == n or stages[i] != stages[start]:
            runs.append([stages[start], start, i - 1])
            start = i
    if trim_settling_idle:
        for run in runs:
            name, a, b = run
            if name != "settling" or b - a < 4:
                continue
            centres = [np.asarray(frames[i].get("polyhedra", {}).get("centers_m", []), dtype=float).reshape(-1, 3)
                       for i in range(a, b + 1)]
            if any(len(c) == 0 for c in centres) or len({len(c) for c in centres}) != 1:
                continue
            radii = np.asarray(frames[b]["polyhedra"].get("eq_radii_m", []), dtype=float).reshape(-1)
            diam = float(np.median(radii)) * 2.0 if radii.size else 250e-6
            tol = 0.01 * diam
            move = [float(np.linalg.norm(centres[k] - centres[k - 1], axis=1).max()) for k in range(1, len(centres))]
            active = [k for k, m in enumerate(move, start=1) if m > tol]
            if not active:
                continue
            last = a + active[-1]
            tail = b - last
            if tail > 0:
                run[2] = min(b, last + int(round(max(settling_idle_tail_frac, 0.0) * tail)))
    weights = [float(stage_weights.get(r[0], 1.0)) for r in runs]
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("stage_weights must be non-negative and not all zero")
    lengths = [r[2] - r[1] + 1 for r in runs]
    budget = int(max_frames) if max_frames is not None else sum(lengths)
    budget = max(budget, 2 * len(runs))
    raw = [budget * w / sum(weights) for w in weights]
    alloc = [max(1, int(np.floor(v))) for v in raw]
    order = sorted(range(len(runs)), key=lambda k: raw[k] - np.floor(raw[k]), reverse=True)
    k = 0
    while sum(alloc) < budget:
        alloc[order[k % len(order)]] += 1
        k += 1
    while sum(alloc) > budget:
        j = max(range(len(runs)), key=lambda q: alloc[q])
        if alloc[j] <= 1:
            break
        alloc[j] -= 1
    keep = []
    for (name, a, b), m, L in zip(runs, alloc, lengths):
        m = min(m, L)
        if m == 1:
            keep.append(b)
        else:
            keep.extend(a + int(round(v)) for v in np.linspace(0, L - 1, m))
    return sorted(set(keep))


def export_animation(frames, path, *, size=None, aspect_ratio="16:9", dpi=100,
                     fps=24, stride=1, crf=20, format=None, preset="medium",
                     metrics=("porosity", "permeability_md", "deposited_volume_mm3", "stress_mpa"),
                     container_mm=(3.0, 3.0, 7.0), d50_m=300e-6, grain_names=None,
                     slice_axis="y", slice_pos_m=None, view_height_mm=None,
                     hold_seconds=1.5, stage_labels=None, time_unit="s",
                     epoxy_color="#2B7BBA", metrics_series=None, view="2d",
                     elev=24.0, azim=-62.0, workers=None, max_frames=None,
                     cylinder_radius_mm=None, horizontal_slice_z_mm=None, display_height_mm=None,
                     stage_weights=None, trim_settling_idle=True, settling_idle_tail_frac=0.12,
                     avg_velocity_mps=0.0, lateral_drag="open", flow_profile_exponent=1.0 / 7.0,
                     _frame_range=None, _tmpdir=None):
    """Render recorded simulation frames to an MP4 (H.264, yuv420p) or GIF animation.

    Simulation and rendering are decoupled: frames is a list of dicts (or an .npz with
    a pickled "frames" array) recorded during the run, so the same result can be
    re-rendered at any size, aspect ratio or compression without re-running physics.

    Each frame dict: {"polyhedra": geometry dict (metres), "stage": str,
    "time_s": float, "platen_z_m": float or None, "stress_mpa": float, optional
    metric overrides "porosity", "permeability_md", ...}.

    view: "2d" (default, backward compatible) draws the 2D thin-section panel on the
    left; "3d_and_2d" draws a 3-column 16:9 layout: left = 3D true-polyhedra pile with
    container wireframe, slice-plane indicator and platen; middle = 2D virtual
    blue-epoxy thin section at the same slice; right = enlarged live monitoring curves.
    elev, azim: camera angles for the 3D pile (view="3d_and_2d" only).

    No fade-in/out is applied; the final frame is held for hold_seconds.
    Returns the output Path.
    """
    import shutil
    import subprocess
    import tempfile
    import matplotlib
    matplotlib.use("Agg")

    frames = _load_frames(frames)
    if not frames:
        raise ValueError("frames is empty")
    stride = max(int(stride), 1)
    frames = frames[::stride]
    if stage_weights is not None:
        frames = [frames[i] for i in _stage_weighted_indices(
            frames, max_frames, dict(stage_weights), trim_settling_idle=trim_settling_idle,
            settling_idle_tail_frac=settling_idle_tail_frac)]
    elif max_frames is not None and len(frames) > int(max_frames) >= 2:
        keep = set(int(round(v)) for v in np.linspace(0, len(frames) - 1, int(max_frames)))
        keep.update((0, len(frames) - 1))
        for i in range(1, len(frames)):
            if frames[i].get("stage") != frames[i - 1].get("stage"):
                keep.update((i - 1, i))
        frames = [frames[i] for i in sorted(keep)]
    core = view == "core_plug" or (view == "3d_and_2d" and cylinder_radius_mm is not None)
    path = Path(path)
    fmt = (format or path.suffix.lstrip(".") or "mp4").lower()
    if fmt not in ("mp4", "gif"):
        raise ValueError("format must be 'mp4' or 'gif'")
    if path.suffix.lower() != f".{fmt}":
        path = path.with_suffix(f".{fmt}")
    if size is None:
        if aspect_ratio not in _ASPECT_PRESETS:
            raise ValueError(f"aspect_ratio must be one of {sorted(_ASPECT_PRESETS)}")
        width_px, height_px = _ASPECT_PRESETS[aspect_ratio]
    else:
        width_px, height_px = int(size[0]), int(size[1])
    width_px -= width_px % 2
    height_px -= height_px % 2
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for export_animation")
    if view not in ("2d", "3d_and_2d", "core_plug"):
        raise ValueError("view must be '2d', '3d_and_2d' or 'core_plug'")
    side3d = view in ("3d_and_2d", "core_plug")
    four = side3d and any("stress_z_mpa" in fr for fr in frames)

    # metrics for every displayed frame
    series = []
    for fr in frames:
        m = compute_frame_metrics(fr, container_mm=container_mm, d50_m=d50_m,
                                  cylinder_radius_mm=cylinder_radius_mm if core else None)
        for key in ("porosity", "permeability_md", "deposited_volume_mm3", "bed_height_mm", "stress_mpa",
                    "stress_x_mpa", "stress_y_mpa", "stress_z_mpa", "shear_xz_mpa", "accel_x_g", "accel_z_g"):
            if key in fr and fr[key] is not None:
                m[key] = float(fr[key])
        series.append(m)
    if metrics_series is not None:
        for i, ms in enumerate(metrics_series[::stride][:len(series)]):
            series[i].update(ms)
    # Physical time barely advances during stiff compaction, so plot against recorded step
    # (or explicit "progress") to keep both stages visible.
    if all("progress" in fr for fr in frames):
        times = np.array([float(fr["progress"]) for fr in frames])
        time_unit = "step"
    elif all("step" in fr for fr in frames):
        times = np.array([float(fr["step"]) for fr in frames])
        time_unit = "step"
    else:
        times = np.array([float(fr.get("time_s", i)) for i, fr in enumerate(frames)])
    metrics = tuple(metrics or ())
    for mname in metrics:
        if mname not in _METRIC_INFO:
            raise ValueError(f"unknown metric {mname!r}; choose from {sorted(_METRIC_INFO)}")

    if slice_pos_m is None:
        slice_pos_m = 0.5 * (container_mm[1] if slice_axis == "y" else container_mm[0]) * 1e-3
    if view_height_mm is None:
        g0 = _frame_geometry(frames[0])
        if g0 is not None:
            view_height_mm = float(np.asarray(g0["vertices_m"]).reshape(-1, 3)[:, 2].max()) * 1e3 * 1.06
        else:
            view_height_mm = container_mm[2]
    has_vibration = any(str(fr.get("stage", "")) == "vibration" for fr in frames)
    if stage_labels is None:
        if has_vibration:
            stage_labels = {
                "settling": "Stage 1: Natural Gravity Settling",
                "vibration": "Stage 2: Vibration Densification",
                "compaction": "Stage 3: Mechanical Compaction (0 \u2192 60 MPa)",
            }
        else:
            stage_labels = {
                "settling": "Stage 1: Gravity Deposition & Settling",
                "compaction": "Stage 2: Mechanical Compaction (0 \u2192 60 MPa)",
            }

    portrait = height_px > width_px
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    ax_3d = None
    if side3d:
        n_rows = 4 if four else max(len(metrics), 1)
        gs = fig.add_gridspec(n_rows, 3, width_ratios=[1.18, 0.78, 0.92], hspace=0.42, wspace=0.38,
                              left=0.005, right=0.975, top=0.885, bottom=0.075)
        ax_3d = fig.add_subplot(gs[:, 0], projection="3d")
        ax_horiz = None
        if core:
            gs_mid = gs[:, 1].subgridspec(2, 1, hspace=0.32)
            ax_main = fig.add_subplot(gs_mid[0, 0])
            ax_horiz = fig.add_subplot(gs_mid[1, 0])
        else:
            ax_main = fig.add_subplot(gs[:, 1])
        gs_right = gs[:, 2].subgridspec(n_rows, 1, hspace=0.42 * max(1.0, 1080.0 / height_px))
        metric_axes = [fig.add_subplot(gs_right[i, 0]) for i in range(len(metrics))]
    elif metrics:
        if portrait:
            gs = fig.add_gridspec(1 + len(metrics), 1, height_ratios=[2.2] + [1] * len(metrics),
                                  hspace=0.55, left=0.10, right=0.96, top=0.90, bottom=0.06)
            ax_main = fig.add_subplot(gs[0, 0])
            metric_axes = [fig.add_subplot(gs[i + 1, 0]) for i in range(len(metrics))]
        else:
            gs = fig.add_gridspec(len(metrics), 2, width_ratios=[1.0, 1.05], hspace=0.55, wspace=0.22,
                                  left=0.05, right=0.96, top=0.88, bottom=0.09)
            ax_main = fig.add_subplot(gs[:, 0])
            metric_axes = [fig.add_subplot(gs[i, 1]) for i in range(len(metrics))]
    else:
        ax_main = fig.add_subplot(111)
        metric_axes = []
    fscale = min(1.0, height_px / 1080.0) if side3d else 1.0
    banner = fig.text(0.5, 0.955, "", ha="center", va="center", fontsize=max(10, height_px / 60),
                      fontweight="bold", color="#222222")

    tmpdir = Path(_tmpdir) if _tmpdir is not None else Path(tempfile.mkdtemp(prefix="pysedpack_anim_"))
    is_worker = _frame_range is not None
    if not is_worker:
        import os
        n_workers = int(workers) if workers is not None else min(os.cpu_count() or 1, 8)
        n_workers = max(1, min(n_workers, len(frames)))
        if n_workers > 1:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor
            bounds = np.linspace(0, len(frames), n_workers + 1).round().astype(int)
            jobs = []
            ctx = mp.get_context("spawn")
            try:
                with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
                    for wi in range(n_workers):
                        if bounds[wi + 1] <= bounds[wi]:
                            continue
                        jobs.append(pool.submit(
                            _render_frame_chunk, frames, str(path), str(tmpdir),
                            (int(bounds[wi]), int(bounds[wi + 1])),
                            dict(size=size, aspect_ratio=aspect_ratio, dpi=dpi, fps=fps, stride=1,
                                 crf=crf, format=fmt, preset=preset, container_mm=container_mm,
                                 d50_m=d50_m, grain_names=grain_names, slice_axis=slice_axis,
                                 slice_pos_m=slice_pos_m, view_height_mm=view_height_mm,
                                 hold_seconds=hold_seconds, stage_labels=stage_labels,
                                 time_unit=time_unit, epoxy_color=epoxy_color,
                                 metrics_series=metrics_series, view=view, elev=elev, azim=azim, metrics=metrics,
                                 cylinder_radius_mm=cylinder_radius_mm,
                                 horizontal_slice_z_mm=horizontal_slice_z_mm,
                                 display_height_mm=display_height_mm,
                                 avg_velocity_mps=avg_velocity_mps, lateral_drag=lateral_drag,
                                 flow_profile_exponent=flow_profile_exponent)))
                    for jb in jobs:
                        jb.result()
                n = len(frames)
                hold = int(round(max(hold_seconds, 0.0) * fps))
                for j in range(hold):
                    shutil.copyfile(tmpdir / f"f_{n - 1:05d}.png", tmpdir / f"f_{n + j:05d}.png")
                path.parent.mkdir(parents=True, exist_ok=True)
                if fmt == "mp4":
                    cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                           "-i", str(tmpdir / "f_%05d.png"), "-c:v", "libx264", "-preset", preset,
                           "-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
                else:
                    cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                           "-i", str(tmpdir / "f_%05d.png"),
                           "-vf", "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer",
                           "-loop", "0", str(path)]
                subprocess.run(cmd, check=True)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)
            return path
    tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        n = len(frames)
        t0, t1 = float(times[0]), float(times[-1])
        def _finite_limits(lo, hi, fallback=(0.0, 1.0)):
            lo, hi = float(lo), float(hi)
            if not (np.isfinite(lo) and np.isfinite(hi)):
                return fallback
            if hi <= lo:
                return lo, lo + 1.0
            return lo, hi
        frame_start = 0 if _frame_range is None else int(_frame_range[0])
        frame_end = n if _frame_range is None else int(_frame_range[1])
        lines = []
        four_extra = []  # (line, values) pairs for multi-curve panels
        if four:
            metrics = ("porosity", "permeability_md", "accel", "stress3")
            metric_axes = metric_axes[:4]
            for mi, (mname, axm) in enumerate(zip(metrics, metric_axes)):
                if four and mname in ("accel", "stress3"):
                        transitions = [idx_tr for idx_tr in range(1, len(frames))
                                       if frames[idx_tr].get("stage") != frames[idx_tr - 1].get("stage")]
                        for idx_tr in transitions:
                            axm.axvline(times[idx_tr], color="#666666", ls="--", lw=1.1, alpha=0.75)
                        axm.set_xlim(*_finite_limits(t0, t1 if t1 > t0 else t0 + 1.0))
                        if mname == "accel":
                            curves = [("accel_x_g", r"$a_x$ (+right / $-$left)", "#D55E00"),
                                      ("accel_z_g", r"$a_z$ (+up / $-$down)", "#0072B2")]
                            ylab = "Shaking accel. [g]"
                        else:
                            curves = [("stress_z_mpa", r"$\sigma_z$ (vertical)", "#222222"),
                                      ("stress_x_mpa", r"$\sigma_x$ (horiz. X)", "#C0392B"),
                                      ("stress_y_mpa", r"$\sigma_y$ (horiz. Y)", "#1F77B4")]
                            ylab = "Triaxial stress [MPa]\n(+ = compression)"
                        allv = []
                        for key, lab, col in curves:
                            vals = np.array([float(fr.get(key, 0.0) or 0.0) for fr in frames], dtype=float)
                            allv.append(vals)
                            (ln,) = axm.plot([], [], color=col, lw=1.8, label=lab)
                            (dot,) = axm.plot([], [], "o", color=col, ms=3.5)
                            four_extra.append((ln, dot, vals))
                        cat = np.concatenate(allv) if allv else np.zeros(1)
                        vmin, vmax = float(np.nanmin(cat)), float(np.nanmax(cat))
                        if mname == "accel":
                            lim = max(abs(vmin), abs(vmax), 0.1) * 1.15
                            axm.set_ylim(*_finite_limits(-lim, lim, (-1.0, 1.0)))
                            axm.axhline(0.0, color="#444444", ls="--", lw=1.2)
                        else:
                            pad = 0.08 * (vmax - vmin) if vmax > vmin else 1.0
                            axm.set_ylim(*_finite_limits(min(0.0, vmin - pad), vmax + pad))
                            axm.axhline(0.0, color="#444444", ls=":", lw=0.8)
                        axm.legend(loc="upper left", fontsize=9.5 * fscale, frameon=False, ncol=2 if mname == "accel" else 1,
                                   handlelength=1.4, borderaxespad=0.2)
                        from matplotlib.ticker import MaxNLocator
                        axm.set_ylabel(ylab, fontsize=12 * fscale, fontweight="semibold", labelpad=8 * fscale)
                        axm.tick_params(labelsize=12 * fscale, width=1.0, length=4)
                        axm.yaxis.set_major_locator(MaxNLocator(5))
                        axm.xaxis.set_major_locator(MaxNLocator(5))
                        axm.tick_params(axis="y", pad=3)
                        _minimal_axes(axm)
                        if mi == len(metrics) - 1:
                            axm.set_xlabel(f"time ({time_unit})", fontsize=13 * fscale, fontweight="semibold")
                        else:
                            axm.tick_params(labelbottom=False)
                        lines.append(None)
                        continue
                label, color = _METRIC_INFO[mname]
                vals = np.array([s[mname] for s in series], dtype=float)
                if mname == "permeability_darcy":
                    vals = vals / 1000.0  # mD -> D
                (ln,) = axm.plot([], [], color=color, lw=1.8)
                (dot,) = axm.plot([], [], "o", color=color, ms=4)
                lines.append((ln, dot, vals))
                axm.set_xlim(*_finite_limits(t0, t1 if t1 > t0 else t0 + 1.0))
                if mname in ("permeability_md", "permeability_darcy") and np.nanmin(vals) > 0:
                    axm.set_yscale("log")
                    axm.set_ylim(*_finite_limits(float(np.nanmin(vals)) / 3.0, float(np.nanmax(vals)) * 3.0, (1.0, 10.0)))
                else:
                    vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
                    pad = 0.08 * (vmax - vmin) if vmax > vmin else max(abs(vmax) * 0.1, 1e-6)
                    axm.set_ylim(*_finite_limits(max(vmin - pad, 0.0) if vmin >= 0 else vmin - pad, vmax + pad))
                # Mark stage transitions with subtle vertical dashed lines
                transitions = [idx_tr for idx_tr in range(1, len(frames))
                               if frames[idx_tr].get("stage") != frames[idx_tr - 1].get("stage")]
                for idx_tr in transitions:
                    axm.axvline(times[idx_tr], color="#666666", ls="--",
                                lw=1.1 if side3d else 0.8, alpha=0.75)
                if side3d:
                    from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter
                    bounds = [0] + transitions + [len(frames) - 1]
                    seg_stages = [str(frames[b].get("stage", "")) for b in bounds[:-1]]
                    short = {"settling": "S1", "vibration": "S2", "compaction": "S3"}
                    if mi == 0:
                        for si, st in enumerate(seg_stages):
                            xa, xb = float(times[bounds[si]]), float(times[min(bounds[si + 1], len(frames) - 1)])
                            axm.text(0.5 * (xa + xb), 1.04, short.get(st, st), transform=axm.get_xaxis_transform(),
                                     ha="center", va="bottom", fontsize=12 * fscale, fontweight="semibold", color="#333333",
                                     clip_on=False)
                    axm.set_ylabel(label, fontsize=13 * fscale, fontweight="semibold", labelpad=8 * fscale)
                    axm.tick_params(labelsize=12 * fscale, width=1.0, length=4)
                    if axm.get_yscale() == "log":
                        axm.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
                        axm.yaxis.set_minor_formatter(NullFormatter())
                        from matplotlib.ticker import FuncFormatter

                        def _compact_pow10(v, _pos=None):
                            if v <= 0:
                                return ""
                            e = np.log10(v)
                            if abs(e - round(e)) < 1e-6:
                                return rf"$10^{{{int(round(e))}}}$"
                            return f"{v:.3g}"
                        axm.yaxis.set_major_formatter(FuncFormatter(_compact_pow10))
                    else:
                        from matplotlib.ticker import ScalarFormatter
                        sf = ScalarFormatter(useMathText=True)
                        sf.set_powerlimits((-3, 4))
                        axm.yaxis.set_major_formatter(sf)
                        axm.yaxis.set_major_locator(MaxNLocator(4))
                    axm.xaxis.set_major_locator(MaxNLocator(5))
                    _minimal_axes(axm)
                    if mi == len(metrics) - 1:
                        axm.set_xlabel(f"time ({time_unit})", fontsize=13 * fscale, fontweight="semibold")
                    else:
                        axm.tick_params(labelbottom=False)
                    continue
                axm.set_ylabel(label, fontsize=8)
                axm.tick_params(labelsize=7)
                _minimal_axes(axm)
                if mi == len(metrics) - 1:
                    axm.set_xlabel(f"time ({time_unit})", fontsize=8)
                else:
                    axm.tick_params(labelbottom=False)
        if core:
            core_R = float(cylinder_radius_mm) if cylinder_radius_mm is not None else 0.5 * float(container_mm[0])
            core_top = float(display_height_mm) if display_height_mm is not None else 3.0
            core_hz = float(horizontal_slice_z_mm) if horizontal_slice_z_mm is not None else 0.45
        frame_range = range(frame_start, frame_end)
        for i in frame_range:
            fr = frames[i]
            if core:
                ax_main.clear()
                flow_on = (float(avg_velocity_mps) > 0.0
                           and str(fr.get("stage", "settling")) == "settling")
                z_bed = _settled_bed_top_mm(frames, i) if flow_on else 0.0
                _draw_core_vertical(ax_main, fr, radius_mm=core_R, view_height_mm=core_top,
                                    grain_names=grain_names, epoxy_color=epoxy_color)
                if flow_on:
                    _draw_flow_profile_xz(ax_main, z_bed, core_top, float(avg_velocity_mps),
                                          exponent=flow_profile_exponent, radius_mm=core_R)
                ax_horiz.clear()
                _draw_core_horizontal(ax_horiz, fr, radius_mm=core_R, slice_z_mm=core_hz,
                                      grain_names=grain_names, epoxy_color=epoxy_color)
                ax_3d.clear()
                _draw_core_3d(ax_3d, fr, radius_mm=core_R, view_height_mm=core_top,
                              grain_names=grain_names, slice_z_mm=core_hz, elev=elev, azim=azim)
                if flow_on:
                    _draw_flow_profile_3d(ax_3d, z_bed, core_top, float(avg_velocity_mps),
                                          exponent=flow_profile_exponent, radius_mm=core_R,
                                          lateral_drag=lateral_drag)
            else:
                ax_main.clear()
                _draw_section_panel(ax_main, fr, container_mm=container_mm, slice_axis=slice_axis,
                                    slice_pos_m=slice_pos_m, grain_names=grain_names,
                                    view_height_mm=view_height_mm, epoxy_color=epoxy_color,
                                    scale_bar=side3d, porosity_badge=side3d,
                                    label_fontsize=11 if side3d else 9)
                if side3d:
                    ax_main.set_title(f"2D thin section, {slice_axis} = {slice_pos_m * _M2MM:.2f} mm",
                                      fontsize=12, pad=6)
                    ax_3d.clear()
                    _draw_pile_3d(ax_3d, fr, container_mm=container_mm, view_height_mm=view_height_mm,
                                  slice_axis=slice_axis, slice_pos_m=slice_pos_m,
                                  grain_names=grain_names, elev=elev, azim=azim)
            stage = str(fr.get("stage", "settling"))
            banner.set_text(stage_labels.get(stage, stage))
            for item in lines:
                if item is None:
                    continue
                ln, dot, vals = item
                ln.set_data(times[:i + 1], vals[:i + 1])
                dot.set_data([times[i]], [vals[i]])
            for ln, dot, vals in four_extra:
                ln.set_data(times[:i + 1], vals[:i + 1])
                dot.set_data([times[i]], [vals[i]])
            fig.savefig(tmpdir / f"f_{i:05d}.png", dpi=dpi)
        if is_worker:
            return path
        hold = int(round(max(hold_seconds, 0.0) * fps))
        for j in range(hold):
            shutil.copyfile(tmpdir / f"f_{n - 1:05d}.png", tmpdir / f"f_{n + j:05d}.png")
        path.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "mp4":
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                   "-i", str(tmpdir / "f_%05d.png"), "-c:v", "libx264", "-preset", preset,
                   "-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        else:
            cmd = [ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
                   "-i", str(tmpdir / "f_%05d.png"),
                   "-vf", "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer",
                   "-loop", "0", str(path)]
        subprocess.run(cmd, check=True)
    finally:
        plt.close(fig)
        if not is_worker:
            shutil.rmtree(tmpdir, ignore_errors=True)
    return path


def _render_frame_chunk(frames, path, tmpdir, frame_range, kwargs):
    """Top-level (picklable) worker: render frames[frame_range] as PNG files into tmpdir."""
    import matplotlib
    matplotlib.use("Agg")
    return export_animation(frames, path, _frame_range=frame_range, _tmpdir=tmpdir, workers=1, **kwargs)

def _clip_poly_disk(poly, cx, cy, radius, n=128):
    """Clip a convex polygon to a disk approximated by a circumscribed regular n-gon."""
    rp = radius / np.cos(np.pi / n)
    out = [np.asarray(p, float) for p in np.asarray(poly, float)]
    for k in range(n):
        a = 2.0 * np.pi * (k + 0.5) / n
        nx_, ny_ = np.cos(a), np.sin(a)
        inp, out = out, []
        if not inp:
            break
        for i in range(len(inp)):
            p = inp[i]
            q = inp[(i + 1) % len(inp)]
            dp = (p[0] - cx) * nx_ + (p[1] - cy) * ny_ - rp
            dq = (q[0] - cx) * nx_ + (q[1] - cy) * ny_ - rp
            if dp <= 0.0:
                out.append(p)
            if (dp <= 0.0) != (dq <= 0.0):
                t = dp / (dp - dq)
                out.append(p + t * (q - p))
    return np.asarray(out, float) if len(out) >= 3 else None


def flow_profile_velocity(z, z_bed, z_top, avg_velocity_mps, exponent=1.0 / 7.0, lateral_factor=1.0):
    """Open-channel boundary-layer power-law profile above the deposited bed.

    u(z) = u_max * eta**p with eta = (z - z_bed) / (z_top - z_bed), normalised so the
    depth average of u equals avg_velocity_mps: u_max = (1 + p) * avg_velocity_mps.
    u = 0 at and below z_bed (no-slip at the sediment-water interface).
    lateral_factor scales the profile for lateral bank/wall drag (1 for open water).
    """
    z = np.asarray(z, dtype=float)
    p = float(exponent)
    h = float(z_top) - float(z_bed)
    if h <= 0.0:
        return np.zeros_like(z)
    eta = np.clip((z - float(z_bed)) / h, 0.0, 1.0)
    u = (1.0 + p) * float(avg_velocity_mps) * eta ** p * float(lateral_factor)
    return np.where(z <= float(z_bed), 0.0, u)


def lateral_drag_factor(lateral_pos, half_width, lateral_drag="open"):
    """1.0 for open water (no bank drag); parabolic 1 - (y'/half_width)**2 for banks/walls."""
    if lateral_drag == "open":
        return np.ones_like(np.asarray(lateral_pos, dtype=float))
    if lateral_drag not in ("banks", "walls"):
        raise ValueError("lateral_drag must be 'open', 'banks' or 'walls'")
    t = np.clip(np.asarray(lateral_pos, dtype=float) / float(half_width), -1.0, 1.0)
    return 1.0 - t ** 2


def _settled_bed_top_mm(frames, i):
    """Top of the sediment at displayed frame i (mm): 99th percentile of all grain-vertex
    heights, smoothed over neighbouring displayed frames of the same stage (0 if empty)."""
    stage = str(frames[i].get("stage", ""))
    vals = []
    for j in range(max(0, i - 2), min(len(frames), i + 3)):
        if str(frames[j].get("stage", "")) != stage:
            continue
        g = _frame_geometry(frames[j])
        if g is None:
            continue
        v = np.asarray(g["vertices_m"], dtype=float).reshape(-1, 3)
        if len(v):
            vals.append(float(np.percentile(v[:, 2], 99.0)) * _M2MM)
    return float(np.median(vals)) if vals else 0.0


_FLOW_COLOR = "#0B3D91"


def _draw_flow_profile_xz(ax, z_bed, z_top, avg_velocity_mps, *, exponent, radius_mm):
    """Textbook profile view on the vertical x-z section: envelope curve + horizontal arrows."""
    from matplotlib.patches import FancyArrowPatch
    h = z_top - z_bed
    if h < 0.25:
        return
    umax = (1.0 + exponent) * avg_velocity_mps
    x0 = 0.10
    L = 0.62 * 2.0 * radius_mm
    zs = np.linspace(z_bed, z_top, 80)
    us = flow_profile_velocity(zs, z_bed, z_top, avg_velocity_mps, exponent)
    xs = x0 + L * us / umax
    ax.plot([x0, x0], [z_bed, z_top], color=_FLOW_COLOR, lw=1.3, alpha=0.9, zorder=8)
    ax.plot(xs, zs, color=_FLOW_COLOR, lw=1.8, alpha=0.9, zorder=8)
    for f in np.linspace(0.10, 0.97, 6):
        z = z_bed + f * h
        u = float(flow_profile_velocity(z, z_bed, z_top, avg_velocity_mps, exponent))
        ax.add_patch(FancyArrowPatch((x0, z), (x0 + L * u / umax, z), arrowstyle="-|>",
                                     mutation_scale=9, lw=1.1, color=_FLOW_COLOR,
                                     shrinkA=0, shrinkB=0, zorder=9))
    box = dict(facecolor="white", edgecolor="none", alpha=0.7, pad=0.6)
    ax.text(x0 + L * 0.99, z_top - 0.035 * h, r"$u_{max}$", color=_FLOW_COLOR, fontsize=9,
            ha="right", va="top", zorder=9, bbox=box)
    ax.text(2.0 * radius_mm - 0.06, z_bed + 0.66 * h, r"Flow $u(z)$", color=_FLOW_COLOR,
            fontsize=9, ha="right", va="center", fontweight="semibold", zorder=9, bbox=box)


class _Arrow3D:
    """Factory holder for a 3D FancyArrowPatch with a small solid triangular head."""

    @staticmethod
    def make(start, end, color, lw=1.1, mutation_scale=9):
        from matplotlib.patches import FancyArrowPatch
        from mpl_toolkits.mplot3d import proj3d

        class Arrow3D(FancyArrowPatch):
            def __init__(self):
                super().__init__((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=mutation_scale,
                                 lw=lw, color=color, shrinkA=0, shrinkB=0)
                self._xyz = (tuple(start), tuple(end))

            def do_3d_projection(self, renderer=None):
                (x0, y0, z0), (x1, y1, z1) = self._xyz
                xs, ys, zs = proj3d.proj_transform([x0, x1], [y0, y1], [z0, z1], self.axes.M)
                self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
                return float(np.max(zs))

        return Arrow3D()


def _draw_flow_profile_3d(ax, z_bed, z_top, avg_velocity_mps, *, exponent, radius_mm, lateral_drag="open"):
    """3D open-channel velocity profile above the deposited bed.

    Draws a translucent curved arrow-front surface (the locus of the arrow tips) plus
    projected 2D profile curves and small solid arrows on the camera-facing vertical
    face and on the top water surface. lateral_drag="open": uniform across y;
    "banks"/"walls": parabolic lateral drag dropping to 0 at the cylinder wall.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    h = z_top - z_bed
    if h < 0.25:
        return
    ax.computed_zorder = False
    R = float(radius_mm)
    cx = cy = R
    umax = (1.0 + exponent) * avg_velocity_mps
    L = 0.80 * R
    x0 = cx - 0.80 * R
    banks = lateral_drag != "open"
    if lateral_drag not in ("open", "banks", "walls"):
        raise ValueError("lateral_drag must be 'open', 'banks' or 'walls'")
    col = _FLOW_COLOR
    Z = 60  # drawn after grains/planes: explicit layering keeps the profile visible

    def lat(y):
        return float(lateral_drag_factor(y - cy, R, lateral_drag)) if banks else 1.0

    def tip_x(z, y):
        u = float(flow_profile_velocity(z, z_bed, z_top, avg_velocity_mps, exponent, lat(y)))
        return x0 + L * u / umax

    # Lateral extent inside the cylinder at the front (camera-facing, -y) side.
    x0 = cx - 0.62 * R
    y_front = cy - 0.62 * R
    y_back = cy + 0.62 * R
    ys = np.linspace(y_front, y_back, 25 if banks else 2)
    zs = np.linspace(z_bed, z_top, 40)
    X = np.array([[tip_x(z, y) for y in ys] for z in zs])
    Y = np.tile(ys, (len(zs), 1))
    ZZ = np.tile(zs[:, None], (1, len(ys)))
    surf = ax.plot_surface(X, Y, ZZ, color="#3A7BD5", alpha=0.28, linewidth=0, shade=False,
                           antialiased=True, zorder=Z)
    surf.set_zorder(Z)

    # Camera-facing vertical face (front): baseline, profile curve, arrows.
    yf = y_front
    ax.plot([x0, x0], [yf, yf], [z_bed, z_top], color=col, lw=1.2, zorder=Z + 1)
    zc = np.linspace(z_bed, z_top, 80)
    ax.plot([tip_x(z, yf) for z in zc], np.full_like(zc, yf), zc, color=col, lw=1.8, zorder=Z + 1)
    for f in np.linspace(0.10, 0.97, 6):
        z = z_bed + f * h
        xe = tip_x(z, yf)
        if xe - x0 > 0.03:
            a = _Arrow3D.make((x0, yf, z), (xe, yf, z), col)
            a.set_zorder(Z + 2)
            ax.add_artist(a)
    # Back vertical edge curve to show the surface extent.
    yb = y_back
    ax.plot([tip_x(z, yb) for z in zc], np.full_like(zc, yb), zc, color=col, lw=1.0, alpha=0.7, zorder=Z + 1)

    # Top water surface: profile curve across y and arrows pointing +x.
    zt = z_top
    half_top = np.sqrt(max(R * R - (x0 - cx) ** 2, 0.0)) * 0.98
    ytop = np.linspace(cy - half_top, cy + half_top, 60)
    xt = np.array([x0 + (tip_x(zt, y) - x0) * np.sqrt(max(1.0 - ((y - cy) / R) ** 2, 0.0)) if banks
                   else tip_x(zt, y) for y in ytop])
    if not banks:
        # keep the curve inside the cylinder: chord at x = xt
        pass
    ax.plot(np.full_like(ytop, x0), ytop, np.full_like(ytop, zt), color=col, lw=1.2, zorder=Z + 1)
    ax.plot(xt, ytop, np.full_like(ytop, zt), color=col, lw=1.8, zorder=Z + 1)
    for y in np.linspace(cy - 0.45 * R, cy + 0.45 * R, 4):
        k = int(np.argmin(np.abs(ytop - y)))
        if xt[k] - x0 > 0.03:
            a = _Arrow3D.make((x0, ytop[k], zt), (xt[k], ytop[k], zt), col)
            a.set_zorder(Z + 2)
            ax.add_artist(a)
    ax.text2D(0.80, 0.86, r"Flow $u(z)$", transform=ax.transAxes, color=col, fontsize=9.5,
              fontweight="semibold", ha="left", va="bottom", zorder=Z + 3)


def _draw_core_3d(ax, frame, *, radius_mm, view_height_mm, grain_names=None, slice_z_mm=None,
                  elev=22.0, azim=-60.0):
    """3D cylindrical grain pile: subtle cylinder wireframe, vertical x-z and horizontal x-y
    slice-plane indicators, and a dark circular platen when compaction is active."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    R = float(radius_mm)
    cx = cy = R
    top = float(view_height_mm)
    g = _frame_geometry(frame)
    if g is not None:
        polys, colors = _polyhedra_3d_faces(g, grain_names, True)
        if polys:
            ax.add_collection3d(Poly3DCollection(polys, facecolors=colors, edgecolors="#232323",
                                                 linewidths=0.3, alpha=1.0))
    th = np.linspace(0, 2 * np.pi, 121)
    wc = "#5A5A5A"
    for zz, lw in ((0.0, 1.4), (top, 0.9)):
        ax.plot(cx + R * np.cos(th), cy + R * np.sin(th), zz, color=wc, lw=lw, alpha=0.85)
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ax.plot([cx + R * np.cos(a)] * 2, [cy + R * np.sin(a)] * 2, [0, top], color=wc, lw=0.6, alpha=0.45)
    ax.add_collection3d(Poly3DCollection([[(cx + R * np.cos(a), cy + R * np.sin(a), 0.0) for a in th]],
                                         facecolors=[(0.90, 0.89, 0.86, 0.55)], edgecolors="none"))
    # Vertical x-z slice plane through the cylinder axis (y = cy).
    ax.add_collection3d(Poly3DCollection([[(cx - R, cy, 0), (cx + R, cy, 0), (cx + R, cy, top), (cx - R, cy, top)]],
                                         facecolors=[(0.10, 0.85, 0.95, 0.12)], edgecolors="#00A6C8",
                                         linewidths=1.6))
    # Horizontal x-y slice plane.
    if slice_z_mm is not None and 0.0 < slice_z_mm < top:
        disk = [(cx + R * np.cos(a), cy + R * np.sin(a), slice_z_mm) for a in th]
        ax.add_collection3d(Poly3DCollection([disk], facecolors=[(0.95, 0.55, 0.10, 0.12)],
                                             edgecolors="#E07B00", linewidths=1.6))
    platen = frame.get("platen_z_m", None)
    if platen is not None and np.isfinite(platen):
        pz = float(platen) * _M2MM
        if pz <= top + 0.3:
            hgt = 0.04 * top
            ring_b = [(cx + R * np.cos(a), cy + R * np.sin(a), pz) for a in th]
            ring_t = [(cx + R * np.cos(a), cy + R * np.sin(a), pz + hgt) for a in th]
            faces = [ring_t, ring_b]
            for i in range(len(th) - 1):
                faces.append([ring_b[i], ring_b[i + 1], ring_t[i + 1], ring_t[i]])
            ax.add_collection3d(Poly3DCollection(faces, facecolors="#3C3C3C", edgecolors="#1E1E1E",
                                                 linewidths=0.2, alpha=0.9))
    ax.set_xlim(0, 2 * R)
    ax.set_ylim(0, 2 * R)
    ax.set_zlim(0, top)
    try:
        ax.set_box_aspect((2 * R, 2 * R, top))
    except Exception:
        pass
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel("x (mm)", fontsize=11, labelpad=2)
    ax.set_ylabel("y (mm)", fontsize=11, labelpad=2)
    ax.set_zlabel("z (mm)", fontsize=11, labelpad=2)
    from matplotlib.ticker import MaxNLocator
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
        axis.pane.set_facecolor((0.97, 0.97, 0.96, 1.0))
        axis.pane.set_edgecolor((0.86, 0.86, 0.86, 1.0))
    ax.tick_params(labelsize=10, pad=1)
    ax.grid(False)
    ax.set_title("3D core plug", fontsize=13, pad=0)


def _draw_core_vertical(ax, frame, *, radius_mm, view_height_mm, grain_names=None, epoxy_color="#2B7BBA"):
    """Vertical x-z thin section through the cylinder axis (y = cy)."""
    from matplotlib.patches import Polygon, Rectangle
    R = float(radius_mm)
    g = _frame_geometry(frame)
    ax.set_facecolor(epoxy_color)
    if g is not None:
        polys, _ = polyhedra_thin_section_polygons(g, slice_axis="y", slice_pos_m=R * 1e-3, include_rounding=True)
        for poly, mid in polys:
            ax.add_patch(Polygon(poly * _M2MM, closed=True, facecolor=mineral_color(mid, grain_names),
                                 edgecolor="#1B1B1B", linewidth=0.5))
    wc = "#3A3A3A"
    ax.plot([0, 0], [0, view_height_mm], color=wc, lw=2.0, zorder=6)
    ax.plot([2 * R, 2 * R], [0, view_height_mm], color=wc, lw=2.0, zorder=6)
    ax.plot([0, 2 * R], [0, 0], color=wc, lw=2.5, zorder=6)
    platen = frame.get("platen_z_m", None)
    if platen is not None and np.isfinite(platen):
        pz = float(platen) * _M2MM
        if pz <= view_height_mm + 0.3:
            ax.add_patch(Rectangle((0, pz), 2 * R, 0.035 * view_height_mm, facecolor="#3C3C3C",
                                   edgecolor="#1E1E1E", linewidth=0.8, zorder=7))
    ax.set_xlim(-0.05 * 2 * R, 2 * R * 1.05)
    ax.set_ylim(-0.03 * view_height_mm, view_height_mm)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (mm)", fontsize=11)
    ax.set_ylabel("z (mm)", fontsize=11)
    ax.tick_params(labelsize=10)
    _minimal_axes(ax)
    ax.set_title("Vertical section (x\u2013z)", fontsize=12, pad=4)


def _draw_core_horizontal(ax, frame, *, radius_mm, slice_z_mm, grain_names=None, epoxy_color="#2B7BBA"):
    """Horizontal circular x-y thin section at z = slice_z_mm, clipped to the cylinder."""
    from matplotlib.patches import Polygon, Circle
    R = float(radius_mm)
    g = _frame_geometry(frame)
    ax.set_facecolor("white")
    ax.add_patch(Circle((R, R), R, facecolor=epoxy_color, edgecolor="none", zorder=0))
    solid = 0.0
    if g is not None:
        polys, _ = polyhedra_thin_section_polygons(g, slice_axis="z", slice_pos_m=slice_z_mm * 1e-3,
                                                   include_rounding=True)
        for poly, mid in polys:
            cp = _clip_poly_disk(poly * _M2MM, R, R, R)
            if cp is None:
                continue
            solid += polygon_area(cp)
            ax.add_patch(Polygon(cp, closed=True, facecolor=mineral_color(mid, grain_names),
                                 edgecolor="#1B1B1B", linewidth=0.5, zorder=2))
    ax.add_patch(Circle((R, R), R, facecolor="none", edgecolor="#3A3A3A", linewidth=2.2, zorder=6))
    ax.set_xlim(-0.05 * 2 * R, 2 * R * 1.05)
    ax.set_ylim(-0.05 * 2 * R, 2 * R * 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (mm)", fontsize=11)
    ax.set_ylabel("y (mm)", fontsize=11)
    ax.tick_params(labelsize=10)
    _minimal_axes(ax)
    phi = float(np.clip(1.0 - solid / (np.pi * R * R), 0.0, 1.0))
    ax.set_title(f"Horizontal section (x\u2013y), z = {slice_z_mm:.2f} mm", fontsize=12, pad=4)
    return phi
