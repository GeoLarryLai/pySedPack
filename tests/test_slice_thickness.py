"""Adjustable thin-section slab thickness (30 um default) for video export and Tab 4 thin sections."""
import numpy as np
import pytest

from pysedpack.app.video_export import VideoExportOptions, _poly_slab_polygon, _poly_slice_polygon, _thickness_label


def _cube(cx, cy, cz, h=0.1):
    c = np.array([cx, cy, cz])
    return np.array([[sx, sy, sz] for sx in (-h, h) for sy in (-h, h) for sz in (-h, h)], dtype=float) + c


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def test_options_default_and_validation():
    assert VideoExportOptions().slice_thickness_mm == 0.03
    assert VideoExportOptions.from_dict({}).slice_thickness_mm == 0.03
    assert VideoExportOptions.from_dict({"slice_thickness_mm": 0.0}).slice_thickness_mm == 0.0
    assert VideoExportOptions.from_dict({"slice_thickness_mm": "0.1"}).slice_thickness_mm == 0.1
    for bad in (-0.01, 1.01):
        with pytest.raises(ValueError):
            VideoExportOptions.from_dict({"slice_thickness_mm": bad})


def test_poly_slab_catches_grazing_grain_missed_by_plane():
    # Cube spans y in [1.010, 1.210]; plane y = 1.0 misses it, 30 um slab (half 0.015) reaches it.
    cube = _cube(0.5, 1.11, 0.5)
    assert _poly_slice_polygon(cube, 1, 1.0, 0, 2) is None
    assert _poly_slab_polygon(cube, 1, 1.0, 0.0, 0, 2) is None
    slab = _poly_slab_polygon(cube, 1, 1.0, 0.015, 0, 2)
    assert slab is not None and slab.shape[0] >= 3
    assert _area(slab) == pytest.approx(0.2 * 0.2, rel=1e-9)
    # Too far for the 30 um slab
    far = _cube(0.5, 1.13, 0.5)
    assert _poly_slab_polygon(far, 1, 1.0, 0.015, 0, 2) is None


def test_poly_slab_zero_thickness_matches_plane_and_contains_it():
    cube = _cube(0.5, 1.0, 0.5)
    plane = _poly_slice_polygon(cube, 1, 1.0, 0, 2)
    same = _poly_slab_polygon(cube, 1, 1.0, 0.0, 0, 2)
    assert np.allclose(plane, same)
    # Cube fully crossing the slab: projection equals the full cross-section
    slab = _poly_slab_polygon(cube, 1, 1.0, 0.015, 0, 2)
    assert _area(slab) == pytest.approx(_area(plane), rel=1e-9)


def test_thickness_label():
    assert _thickness_label(0.0) == ""
    assert _thickness_label(0.03) == "30 \u03bcm"
    assert _thickness_label(0.10) == "0.10 mm"


def test_tab4_thin_section_slab_projection():
    from pysedpack import viz

    # One cube (no rounding) grazing the plane at y = 1.0 mm
    cube_m = _cube(0.5e-3, 1.11e-3, 0.5e-3, 0.1e-3)
    geo = {"vertices_m": cube_m, "offsets": np.array([0, 8]), "mat_ids": np.array([0]),
           "rounding_m": np.array([0.0]), "centers_m": np.array([[0.5e-3, 1.11e-3, 0.5e-3]])}
    plane, _ = viz.polyhedra_thin_section_polygons(geo, slice_axis="y", slice_pos_m=1.0e-3)
    slab, _ = viz.polyhedra_thin_section_polygons(geo, slice_axis="y", slice_pos_m=1.0e-3, slice_thickness_m=0.03e-3)
    assert len(plane) == 0
    assert len(slab) == 1

    # Rounded grain: slab projection is at least as large as the plane cut
    geo_r = dict(geo, rounding_m=np.array([0.03e-3]), vertices_m=_cube(0.5e-3, 1.0e-3, 0.5e-3, 0.1e-3))
    p0, _ = viz.polyhedra_thin_section_polygons(geo_r, slice_axis="y", slice_pos_m=1.0e-3)
    p1, _ = viz.polyhedra_thin_section_polygons(geo_r, slice_axis="y", slice_pos_m=1.0e-3, slice_thickness_m=0.03e-3)
    assert viz.polygon_area(p1[0][0]) >= viz.polygon_area(p0[0][0]) * 0.999  # 32-gon disk sampling

    # Spheres: centre 0.12 mm off the plane, r = 0.11 mm -> plane misses, slab catches
    pos = np.array([[0.5e-3, 1.12e-3, 0.5e-3]])
    rad = np.array([0.11e-3])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f0, ax0, _ = viz.plot_virtual_thin_section(pos, rad, np.array([0]), slice_axis="y", slice_pos_m=1.0e-3)
    f1, ax1, _ = viz.plot_virtual_thin_section(pos, rad, np.array([0]), slice_axis="y", slice_pos_m=1.0e-3,
                                              slice_thickness_m=0.03e-3)
    n0 = sum(len(c.get_paths()) for c in ax0.collections)
    n1 = sum(len(c.get_paths()) for c in ax1.collections)
    plt.close(f0)
    plt.close(f1)
    assert n0 == 0 and n1 == 1
