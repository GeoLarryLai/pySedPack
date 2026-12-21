"""True sphero-polyhedra geometry export, polygonal thin sections, and animation export."""
import shutil

import numpy as np
import pytest

import pysedpack as psp
from pysedpack import viz
from pysedpack.simulation import polyhedra_geometry_m


def _engine():
    from pysedpack import _core

    eng = _core.Engine(l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7, width=20.0, depth=20.0,
                       height=20.0, backend="cpu")
    eng.add_material(10.0, 0.25, 0.4, 0.05, 0.4, 1.0)
    return eng


def test_polyhedron_world_geometry_export_and_habits():
    eng = _engine()
    habits = ["angular", "blocky", "subrounded", "platy"]
    for i, h in enumerate(habits):
        eng.add_polyhedron_habit(h, 0.5, 6.0 if h == "platy" else 1.3, 0.05, 12, 10 + i,
                                 (3.0 + 3.0 * i, 5.0, 5.0), 0)
    centers, quats, rounding, eqr, mats, verts, offsets = eng.polyhedra_geometry()
    centers = np.asarray(centers)
    verts = np.asarray(verts)
    offsets = np.asarray(offsets)
    assert centers.shape == (4, 3)
    assert np.asarray(quats).shape == (4, 4)
    assert len(offsets) == 5 and offsets[-1] == len(verts)
    counts = np.diff(offsets)
    assert counts[0] >= 8 and counts[3] == 12  # angular clast >= 8 vertices; hex plate = 12
    plate = verts[offsets[3]:offsets[4]]
    ext = np.sort(plate.max(axis=0) - plate.min(axis=0))
    assert ext[2] / ext[0] > 3.0  # thin plate, long axis / thickness
    geo = polyhedra_geometry_m(eng, 1e-3)
    assert np.allclose(geo["centers_m"], centers * 1e-3)
    assert len(viz.polyhedra_list(geo)) == 4


def test_simulation_records_polyhedra_and_frames():
    sim = psp.Simulation(
        grains=[psp.GrainSpec.polyhedron(name="quartz", habit="angular", n_faces=10, rounding_ratio=0.05),
                psp.GrainSpec.mica_plate(fraction=0.3)],
        container=psp.Container.box(width_mm=2.5, depth_mm=2.5, height_mm=4.0, lateral="fixed"),
        n_grains=12, seed=3, backend="cpu")
    run = sim.run(n_steps=600, record_every=200)
    assert run.n_polyhedra == 12
    assert run.polyhedra is not None and "platy" in run.polyhedra["habits"]
    assert len(run.frames) >= 3
    assert run.frames[0]["polyhedra"]["vertices_m"].shape[1] == 3


def test_plane_polyhedron_thin_section_slice():
    # Unit cube centred at origin, cut at z = 0 -> square of area 1.
    cube = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)], float)
    poly = viz.slice_convex_polyhedron(cube, "z", 0.0)
    assert poly is not None and len(poly) >= 4
    assert viz.polygon_area(poly) == pytest.approx(1.0)
    assert viz.slice_convex_polyhedron(cube, "z", 0.9) is None

    geo = {"vertices_m": cube * 1e-3 + 1e-3, "offsets": np.array([0, 8]),
           "mat_ids": np.array([0]), "rounding_m": np.array([0.0]),
           "eq_radii_m": np.array([0.5e-3]), "centers_m": np.array([[1e-3] * 3])}
    polys, pos = viz.polyhedra_thin_section_polygons(geo, slice_axis="z", slice_pos_m=1e-3)
    assert len(polys) == 1
    fig, ax, phi = viz.plot_polyhedra_thin_section(geo, slice_axis="z", slice_pos_m=1e-3,
                                                  container_mm=(2.0, 2.0, 2.0))
    assert 0.0 <= phi <= 1.0
    assert phi == pytest.approx(1.0 - 1.0 / 4.0, abs=1e-6)
    fig2, ax2, phi2 = viz.plot_virtual_thin_section(None, polyhedra=geo, slice_axis="z",
                                                   slice_pos_m=1e-3, container_mm=(2.0, 2.0, 2.0))
    assert phi2 == pytest.approx(phi)
    fig3, ax3 = viz.plot_polyhedra_3d(geo)


def _frames(n=8):
    eng = _engine()
    frames = []
    for k in range(n):
        if k == 0:
            eng.add_polyhedron_habit("angular", 0.5, 1.3, 0.05, 10, 1, (5.0, 5.0, 3.0), 0)
            eng.add_polyhedron_habit("platy", 0.5, 6.0, 0.03, 6, 2, (8.0, 5.0, 3.2), 0)
        geo = polyhedra_geometry_m(eng, 1e-3)
        frames.append({"polyhedra": geo, "stage": "settling" if k < n // 2 else "compaction",
                       "step": 100 * k, "time_s": 0.001 * k,
                       "platen_z_m": None if k < n // 2 else 0.004,
                       "stress_mpa": 0.0 if k < n // 2 else 5.0 * k})
    return frames


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def test_frame_metrics_are_finite():
    fr = _frames(3)[0]
    m = viz.compute_frame_metrics(fr, container_mm=(20.0, 20.0, 20.0), d50_m=300e-6)
    for key in ("porosity", "permeability_md", "deposited_volume_mm3", "bed_height_mm", "stress_mpa"):
        assert np.isfinite(m[key])
    assert 0.0 <= m["porosity"] <= 1.0
    assert viz.kozeny_carman_md(0.4, 300e-6) > viz.kozeny_carman_md(0.3, 300e-6) > 0.0


@needs_ffmpeg
def test_export_animation_size_stride_crf(tmp_path):
    import json
    import subprocess

    frames = _frames(8)
    out = viz.export_animation(frames, tmp_path / "a.mp4", size=(640, 360), fps=10, stride=2,
                               crf=28, container_mm=(20.0, 20.0, 20.0), hold_seconds=0.5)
    assert out.exists() and out.stat().st_size > 0
    if shutil.which("ffprobe"):
        info = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,pix_fmt,nb_frames", "-of", "json", str(out)]))
        s = info["streams"][0]
        assert (s["width"], s["height"]) == (640, 360)
        assert s["pix_fmt"] == "yuv420p"
        assert int(s["nb_frames"]) == 4 + 5  # 8 frames, stride 2 -> 4; + 0.5 s * 10 fps hold
    gif = viz.export_animation(frames, tmp_path / "b.gif", aspect_ratio="1:1", fps=8,
                               format="gif", metrics=("porosity",), hold_seconds=0.0)
    assert gif.exists() and gif.stat().st_size > 0
    with pytest.raises(ValueError):
        viz.export_animation(frames, tmp_path / "c.mp4", metrics=("nonsense",))
