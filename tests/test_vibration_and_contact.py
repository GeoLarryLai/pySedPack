"""Tests for VibrationSpec (post_settling & intermittent) and exact outer-surface polyhedra slicing."""

from __future__ import annotations

import numpy as np
import pytest

import pysedpack as psp
from pysedpack import viz
from pysedpack.simulation import polyhedra_geometry_m


def test_polyhedron_default_rounding_ratios():
    qtz = psp.GrainSpec.polyhedron(name="qtz", habit="angular")
    fld = psp.GrainSpec.polyhedron(name="fld", habit="blocky")
    sub = psp.GrainSpec.polyhedron(name="sub", habit="subrounded")
    mica = psp.GrainSpec.mica_plate(name="mica")
    assert qtz.rounding_ratio == pytest.approx(0.02)
    assert fld.rounding_ratio == pytest.approx(0.02)
    assert sub.rounding_ratio == pytest.approx(0.14)  # Powers subrounded default
    assert mica.rounding_ratio == pytest.approx(0.02)


def test_vibration_spec_validation():
    v = psp.VibrationSpec()
    assert v.mode == "post_settling"
    assert v.amplitude_g > 0.0
    with pytest.raises(ValueError):
        psp.VibrationSpec(amplitude_g=-1.0)
    with pytest.raises(ValueError):
        psp.VibrationSpec(frequency_hz=0.0)
    with pytest.raises(ValueError):
        psp.VibrationSpec(axis="diagonal")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        psp.VibrationSpec(mode="invalid")  # type: ignore[arg-type]


def test_vibration_post_settling_and_intermittent_reduce_porosity():
    grains = [
        psp.GrainSpec.polyhedron(
            name="quartz", fraction=0.75, d50_um=260.0,
            habit="angular", aspect_ratio=1.35, rounding_ratio=0.02,
            friction=0.35, rolling_friction=0.03,
        ),
        psp.GrainSpec.mica_plate(
            name="mica", fraction=0.25, d50_um=240.0,
            aspect_ratio=5.0, rounding_ratio=0.02, friction=0.32,
        ),
    ]
    container = psp.Container.box(
        width_mm=1.6, depth_mm=1.6, height_mm=4.5, lateral="periodic", mode="3d"
    )
    dep = psp.DepositConfig(rain_velocity="ferguson_church", soften_settling=True, target_overlap_ratio=0.01)

    # Baseline: natural gravity settling only (no vibration)
    sim_base = psp.Simulation(
        grains=grains, fluid=psp.FluidSpec.water(), container=container,
        n_grains=60, seed=7, backend="cpu",
    )
    run_base = sim_base.run(deposit=dep, n_steps=3000)
    phi_base = viz.compute_frame_metrics(
        {"polyhedra": run_base.polyhedra},
        container_mm=(1.6, 1.6, 4.5), d50_m=255e-6,
    )["porosity"]

    # Post-settling vibration densification
    sim_post = psp.Simulation(
        grains=grains, fluid=psp.FluidSpec.water(), container=container,
        n_grains=60, seed=7, backend="cpu",
    )
    vib_post = psp.VibrationSpec(
        amplitude_g=3.0, frequency_hz=80.0, n_cycles=3,
        axis="horizontal", mode="post_settling", settle_steps=2000,
    )
    run_post = sim_post.run(deposit=dep, vibrate=vib_post, n_steps=3000, record_every=500)
    phi_post = viz.compute_frame_metrics(
        {"polyhedra": run_post.polyhedra},
        container_mm=(1.6, 1.6, 4.5), d50_m=255e-6,
    )["porosity"]
    assert any(fr["stage"] == "vibration" for fr in run_post.frames)
    assert phi_post < phi_base

    # Intermittent vibration triggered by occurrence frequency (every_steps)
    sim_int = psp.Simulation(
        grains=grains, fluid=psp.FluidSpec.water(), container=container,
        n_grains=60, seed=7, backend="cpu",
    )
    vib_int = psp.VibrationSpec(
        amplitude_g=2.5, frequency_hz=80.0, n_cycles=2,
        axis="horizontal", mode="intermittent", every_steps=1200, settle_steps=1500,
    )
    run_int = sim_int.run(deposit=dep, vibrate=vib_int, n_steps=3000, record_every=500)
    phi_int = viz.compute_frame_metrics(
        {"polyhedra": run_int.polyhedra},
        container_mm=(1.6, 1.6, 4.5), d50_m=255e-6,
    )["porosity"]
    assert any(fr["stage"] == "vibration" for fr in run_int.frames)
    assert phi_int < phi_base


def test_exact_outer_surface_slicing_and_bed_cropping():
    # Two identical cubes of half-size 0.10 mm with rounding_radius = 0.02 mm,
    # placed so their outer physical surfaces touch exactly at z = 0.24 mm and bottom sits at z = 0.00 mm.
    def cube_verts(cx, cy, cz, h):
        pts = []
        for dx in (-h, h):
            for dy in (-h, h):
                for dz in (-h, h):
                    pts.append([cx + dx, cy + dy, cz + dz])
        return np.asarray(pts, dtype=float)

    r = 0.02e-3
    h = 0.10e-3
    v1 = cube_verts(0.5e-3, 0.5e-3, h + r, h)           # outer z in [0.00, 0.24] mm
    v2 = cube_verts(0.5e-3, 0.5e-3, 3 * h + 3 * r, h)   # outer z in [0.24, 0.48] mm
    geo = {
        "centers_m": np.array([[0.5e-3, 0.5e-3, h + r], [0.5e-3, 0.5e-3, 3 * h + 3 * r]]),
        "quats": np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        "rounding_m": np.array([r, r]),
        "eq_radii_m": np.array([h + r, h + r]),
        "mat_ids": np.array([0, 0]),
        "vertices_m": np.vstack([v1, v2]),
        "offsets": np.array([0, 8, 16]),
    }

    polys_outer, _ = viz.polyhedra_thin_section_polygons(geo, slice_axis="y", slice_pos_m=0.5e-3, include_rounding=True)
    polys_core, _ = viz.polyhedra_thin_section_polygons(geo, slice_axis="y", slice_pos_m=0.5e-3, include_rounding=False)
    assert len(polys_outer) == 2 and len(polys_core) == 2

    # Outer physical polygons touch z = 0 and touch each other at z = 0.24 mm with zero gap
    z1_min, z1_max = polys_outer[0][0][:, 1].min(), polys_outer[0][0][:, 1].max()
    z2_min, z2_max = polys_outer[1][0][:, 1].min(), polys_outer[1][0][:, 1].max()
    assert z1_min == pytest.approx(0.0, abs=1e-7)
    assert z1_max == pytest.approx(z2_min, abs=1e-7)
    assert viz.polygon_area(polys_outer[0][0]) > viz.polygon_area(polys_core[0][0])

    # Bed-interior cropping excludes empty epoxy above the bed (container height 2.0 mm vs bed 0.48 mm)
    fig_crop, _, phi_crop = viz.plot_polyhedra_thin_section(
        geo, slice_axis="y", slice_pos_m=0.5e-3, container_mm=(1.0, 1.0, 2.0),
        crop_to_bed=True, include_rounding=True,
    )
    fig_full, _, phi_full = viz.plot_polyhedra_thin_section(
        geo, slice_axis="y", slice_pos_m=0.5e-3, container_mm=(1.0, 1.0, 2.0),
        crop_to_bed=False, include_rounding=True,
    )
    import matplotlib.pyplot as plt
    plt.close(fig_crop)
    plt.close(fig_full)
    assert phi_crop < phi_full

def _engine():
    from pysedpack import _core

    eng = _core.Engine(l0_m=1e-3, rho0_kg_m3=2650.0, e0_pa=1e7, width=20.0, depth=20.0,
                       height=20.0, backend="cpu")
    eng.add_material(10.0, 0.25, 0.4, 0.05, 0.4, 1.0)
    return eng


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


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_animation_3d_and_2d_view(tmp_path):
    import json
    import shutil
    import subprocess

    frames = _frames(6)
    stages = ["settling", "settling", "vibration", "vibration", "compaction", "compaction"]
    for fr, st in zip(frames, stages):
        fr["stage"] = st
        g = fr.get("polyhedra")
        if g is not None and "rounding_m" not in g:
            g["rounding_m"] = np.full(len(g["mat_ids"]), 1e-5)
    out = viz.export_animation(frames, tmp_path / "side.mp4", view="3d_and_2d", size=(960, 540),
                               fps=6, crf=28, container_mm=(20.0, 20.0, 20.0), hold_seconds=0.0,
                               metrics=("porosity", "permeability_md", "bed_height_mm", "stress_mpa"))
    assert out.exists() and out.stat().st_size > 0
    if shutil.which("ffprobe"):
        info = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,pix_fmt,nb_frames", "-of", "json", str(out)]))
        s = info["streams"][0]
        assert (s["width"], s["height"]) == (960, 540)
        assert s["pix_fmt"] == "yuv420p"
        assert int(s["nb_frames"]) == 6
    with pytest.raises(ValueError):
        viz.export_animation(frames, tmp_path / "bad.mp4", view="4d")


def test_stage_weighted_animation_pacing():
    frames = []
    for stage, n in (("settling", 60), ("vibration", 36), ("compaction", 40)):
        for k in range(n):
            frames.append({"stage": stage, "step": len(frames)})
    idx = viz._stage_weighted_indices(frames, 90, {"settling": 1.0, "vibration": 1.0, "compaction": 1.0})
    st = [frames[i]["stage"] for i in idx]
    assert idx == sorted(idx) and idx[0] == 0 and idx[-1] == len(frames) - 1
    assert {s: st.count(s) for s in set(st)} == {"settling": 30, "vibration": 30, "compaction": 30}
    idx2 = viz._stage_weighted_indices(frames, 60, {"settling": 1.0, "vibration": 2.0, "compaction": 1.0})
    st2 = [frames[i]["stage"] for i in idx2]
    assert st2.count("vibration") == 30 and st2.count("settling") == 15


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_animation_stage_weights(tmp_path):
    import json
    import shutil
    import subprocess

    frames = _frames(6)
    stages = ["settling", "settling", "vibration", "vibration", "compaction", "compaction"]
    for fr, st in zip(frames, stages):
        fr["stage"] = st
    out = viz.export_animation(frames, tmp_path / "paced.mp4", view="3d_and_2d", size=(640, 360),
                               fps=6, hold_seconds=0.0, workers=1,
                               stage_weights={"settling": 1.0, "vibration": 1.0, "compaction": 1.0},
                               max_frames=6)
    assert out.exists() and out.stat().st_size > 0
    if shutil.which("ffprobe"):
        info = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=nb_frames", "-of", "json", str(out)]))
        assert int(info["streams"][0]["nb_frames"]) == 6


def test_flow_profile_normalization_and_lateral_drag():
    z_bed, z_top, vbar = 1.0, 5.0, 0.03
    for p in (1.0 / 7.0, 1.0 / 4.0):
        z = np.linspace(z_bed, z_top, 20001)
        u = viz.flow_profile_velocity(z, z_bed, z_top, vbar, exponent=p)
        assert u[0] == 0.0
        assert u[-1] == pytest.approx((1.0 + p) * vbar)
        assert np.trapezoid(u, z) / (z_top - z_bed) == pytest.approx(vbar, rel=1e-3)
        assert np.all(np.diff(u) >= 0.0)
    assert np.all(viz.flow_profile_velocity([0.5], z_bed, z_top, vbar) == 0.0)
    y = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    assert np.all(viz.lateral_drag_factor(y, 1.0, "open") == 1.0)
    banks = viz.lateral_drag_factor(y, 1.0, "banks")
    assert banks[0] == 0.0 and banks[-1] == 0.0 and banks[2] == 1.0
    assert np.allclose(banks, viz.lateral_drag_factor(y, 1.0, "walls"))
    with pytest.raises(ValueError):
        viz.lateral_drag_factor(y, 1.0, "sides")
    f = psp.FluidSpec.water(flow="uniform", velocity_m_s=(0.03, 0.0, 0.0))
    assert f.avg_velocity_mps == 0.0 and f.lateral_drag == "open"
    with pytest.raises(ValueError):
        psp.FluidSpec(lateral_drag="sides")
