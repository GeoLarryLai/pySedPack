"""Tests for Powers/Zingg rounded polyhedra habits, mesh loader, and polyhedron fluid coupling."""

from __future__ import annotations

import struct

import numpy as np
import pytest

import pysedpack as psp


def test_powers_roundness_defaults():
    expect = {"subangular": 0.07, "subrounded": 0.14, "rounded": 0.22, "well_rounded": 0.28, "angular": 0.02}
    for habit, rr in expect.items():
        g = psp.GrainSpec.polyhedron(name="q", habit=habit)
        assert g.rounding_ratio == pytest.approx(rr), habit
    g = psp.GrainSpec.polyhedron(name="q", roundness="rounded")
    assert g.habit == "rounded" and g.rounding_ratio == pytest.approx(0.22)
    z = psp.GrainSpec.polyhedron(name="q", habit="rounded", zingg_ratios=(0.85, 0.7))
    assert z.zingg_ratios == (0.85, 0.7)
    with pytest.raises(ValueError):
        psp.GrainSpec.polyhedron(name="q", habit="rounded", zingg_ratios=(0.6, 0.8))


def _habit_geometry(habit, zingg=None, n=6):
    from pysedpack import _core
    from pysedpack.simulation import polyhedra_geometry_m

    eng = _core.Engine(l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7, width=20.0, depth=20.0,
                       height=20.0, backend="cpu")
    eng.add_material(10.0, 0.25, 0.4, 0.05, 0.4, 1.0)
    for i in range(n):
        eng.add_polyhedron_habit(habit, 0.5, 1.3, 0.0, 0, 100 + i, (3.0 + 2.0 * i, 5.0, 5.0), 0,
                                 zingg=zingg)
    return polyhedra_geometry_m(eng, 1e-3)


@pytest.mark.parametrize("habit,min_verts", [("subangular", 24), ("subrounded", 24), ("rounded", 24), ("well_rounded", 40)])
def test_powers_habits_have_many_facets_and_expected_rounding(habit, min_verts):
    geo = _habit_geometry(habit)
    counts = np.diff(geo["offsets"])
    assert np.all(counts >= min_verts)
    # rounding_fraction 0 -> habit default; rounding radius / equivalent diameter
    ratio = geo["rounding_m"] / (2.0 * geo["eq_radii_m"])
    expected = {"subangular": 0.07, "subrounded": 0.14, "rounded": 0.22, "well_rounded": 0.28}[habit]
    assert np.allclose(ratio, expected, atol=1e-6)


def test_zingg_ratios_control_shape():
    flat = _habit_geometry("rounded", zingg=(0.95, 0.35))
    equant = _habit_geometry("rounded", zingg=(0.98, 0.95))

    def thickness_ratio(geo):
        out = []
        offs = geo["offsets"]
        for i in range(len(offs) - 1):
            v = geo["vertices_m"][offs[i]:offs[i + 1]]
            c = v - v.mean(axis=0)
            _, vecs = np.linalg.eigh(c.T @ c)
            p = c @ vecs
            ext = np.sort(p.max(axis=0) - p.min(axis=0))
            out.append(ext[0] / ext[2])
        return float(np.mean(out))

    assert thickness_ratio(flat) < thickness_ratio(equant) - 0.2


def test_mesh_loader_obj_and_stl(tmp_path):
    cube = np.array([[x, y, z] for x in (0.0, 2.0) for y in (0.0, 1.6) for z in (0.0, 1.2)])
    obj = tmp_path / "grain.obj"
    obj.write_text("# cube\n" + "\n".join(f"v {x} {y} {z}" for x, y, z in cube) + "\nf 1 2 3\n")
    v = psp.load_grain_mesh_vertices(obj)
    assert v.shape == (8, 3)
    a, b, c = psp.mesh_principal_extents(v)
    assert (a, b, c) == pytest.approx((2.0, 1.6, 1.2))

    tris = [(0, 1, 2), (0, 2, 3)]
    ascii_stl = tmp_path / "a.stl"
    lines = ["solid g"]
    for t in tris:
        lines.append("facet normal 0 0 1\nouter loop")
        for k in t:
            lines.append("vertex {} {} {}".format(*cube[k]))
        lines.append("endloop\nendfacet")
    lines.append("endsolid g")
    ascii_stl.write_text("\n".join(lines))
    va = psp.load_grain_mesh_vertices(ascii_stl)
    assert len(va) == 4

    bin_stl = tmp_path / "b.stl"
    buf = bytearray(b"\0" * 80) + struct.pack("<I", len(tris))
    for t in tris:
        buf += struct.pack("<3f", 0, 0, 1)
        for k in t:
            buf += struct.pack("<3f", *cube[k])
        buf += struct.pack("<H", 0)
    bin_stl.write_bytes(bytes(buf))
    vb = psp.load_grain_mesh_vertices(bin_stl)
    assert len(vb) == 4
    assert np.allclose(np.sort(vb, axis=0), np.sort(va, axis=0))
    with pytest.raises(ValueError):
        psp.load_grain_mesh_vertices(tmp_path / "x.ply")


def _drop_one(fluid, n_steps=700):
    from pysedpack import _core

    eng = _core.Engine(l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7, width=40.0, depth=40.0,
                       height=40.0, backend="cpu", gravity=(0.0, 0.0, -9.81e-3))
    eng.add_material(10.0, 0.25, 0.4, 0.05, 0.4, 1.0)
    if fluid is not None:
        eng.set_fluid(True, fluid, 1.0e-3, (0.0, 0.0, 0.0), 18.0, 0.4, 0.0)
    eng.add_polyhedron_habit("rounded", 0.5, 1.3, 0.2, 0, 7, (20.0, 20.0, 30.0), 0)
    dt = 0.1 * eng.critical_dt()
    eng.step_n(n_steps, dt)
    return np.asarray(eng.polyhedra_positions()).reshape(-1, 3)[0], np.asarray(eng.velocities())


def test_polyhedron_fluid_buoyancy_and_drag_change_settling():
    p_dry, _ = _drop_one(None)
    p_wet, _ = _drop_one(0.001)  # near-vacuum density: negligible buoyancy, but viscous drag remains
    p_water, _ = _drop_one(1.0)
    # Water buoyancy + drag must slow the fall relative to (near) dry conditions.
    assert p_water[2] > p_dry[2] + 1e-6
    # Viscosity is unchanged at low density, so the near-vacuum grain is slowed by drag
    # too; buoyancy makes real water slower still.
    assert p_wet[2] > p_dry[2]
    assert p_water[2] > p_wet[2]
