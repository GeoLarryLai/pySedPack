"""Tests for periodic_x channel boundary, max_soften_factor, and zero-spring-back compaction."""
from __future__ import annotations

import numpy as np
import pytest

import pysedpack as psp
from pysedpack import _core
from pysedpack.app.presets import get_preset
from pysedpack.app.state import AppState
from pysedpack.timeline import (
    CompactionTrack,
    FlowTrack,
    SettlingTrack,
    TimelineConfig,
    VibrationTrack,
    run_timeline,
)


def test_max_soften_factor_default_and_uncapped() -> None:
    sim = psp.Simulation(
        grains=[psp.GrainSpec(name="quartz", d50_um=260.0, youngs_gpa=70.0)],
        container=psp.Container.box(2.6, 2.6, 5.0, lateral="fixed"),
        fluid=psp.FluidSpec.water(),
        n_grains=20,
    )
    # Default cap = 1000x -> e0 >= 70 MPa
    _, u_def = sim._build_engine(True, 0.012)
    assert u_def.e0_pa == pytest.approx(70e9 / 1000.0, rel=1e-6)

    # Larger user-supplied cap is NOT blocked
    _, u_big = sim._build_engine(True, 0.012, max_soften_factor=100000.0)
    assert u_big.e0_pa == pytest.approx(70e9 / 100000.0, rel=1e-6)

    # None = uncapped auto_softened_modulus
    _, u_none = sim._build_engine(True, 0.012, max_soften_factor=None)
    assert u_none.e0_pa < 70e9 / 100000.0

    # soften_settling=False -> full real modulus 70 GPa
    _, u_real = sim._build_engine(False, 0.012)
    assert u_real.e0_pa == pytest.approx(70e9, rel=1e-6)


def test_periodic_x_spheres_wrap_x_and_bounce_y() -> None:
    eng = _core.Engine(
        l0_m=2.5e-4,
        rho0_kg_m3=2650.0,
        e0_pa=1e8,
        width=10.0,
        depth=10.0,
        height=10.0,
        lateral="periodic_x",
        z_locked_2d=False,
        gravity=(0.0, 0.0, 0.0),
        precision="f64",
        backend="cpu",
    )
    eng.add_material(1.0, 0.2, 0.3, 0.0, 0.5, 1.0)
    # Grain 0 moving +X across x=10 boundary -> must wrap into [0, 10)
    eng.add_sphere((9.6, 5.0, 5.0), (0.25, 0.0, 0.0), 0.5, 0, True)
    # Grain 1 moving +Y toward y=10 solid bank -> must bounce back (y < 9.6, vy < 0)
    eng.add_sphere((5.0, 9.3, 5.0), (0.0, 0.25, 0.0), 0.5, 0, True)

    dt = 0.02
    eng.step_n(350, dt)
    pos = np.asarray(eng.positions_abs(), dtype=np.float64)
    vel = np.asarray(eng.velocities(), dtype=np.float64)

    # X wrapped cleanly across periodic seam
    assert 0.0 <= pos[0, 0] < 3.0, f"Expected X wrap, got x={pos[0, 0]}"
    # Y wall bounced grain 1 back inside the channel
    assert pos[1, 1] < 9.6, f"Expected solid Y wall to contain grain, got y={pos[1, 1]}"
    assert vel[1, 1] < 0.0, f"Expected grain to rebound off Y wall, got vy={vel[1, 1]}"


def test_periodic_x_polyhedra_wrap_x_and_bounce_y() -> None:
    eng = _core.Engine(
        l0_m=2.5e-4,
        rho0_kg_m3=2650.0,
        e0_pa=1e8,
        width=10.0,
        depth=10.0,
        height=10.0,
        lateral="periodic_x",
        z_locked_2d=False,
        gravity=(0.0, 0.0, 0.0),
        precision="f64",
        backend="cpu",
    )
    eng.add_material(1.0, 0.2, 0.3, 0.0, 0.5, 1.0)
    # Apply gentle acceleration in +X and +Y to test X wrap and solid Y bank containment
    eng.set_gravity(0.05, 0.05, 0.0)
    eng.add_polyhedron_clast(0.4, 0.1, 10, 42, (9.6, 5.0, 5.0), 0)
    eng.add_polyhedron_clast(0.4, 0.1, 10, 43, (5.0, 9.4, 5.0), 0)

    eng.step_n(300, 0.02)
    centers, _, _, _, _, _, _ = eng.polyhedra_geometry()
    c = np.asarray(centers, dtype=np.float64).reshape(-1, 3)

    assert 0.0 <= c[0, 0] < 2.0, f"Expected polyhedron X wrap, got x={c[0, 0]}"
    assert c[1, 1] < 9.95, f"Expected polyhedron contained by solid Y wall, got y={c[1, 1]}"


def test_compaction_transition_zero_spring_back() -> None:
    cfg = get_preset("mica_still")
    cfg["setup"]["n_grains"] = 80
    cfg["timeline"]["settling"]["max_soften_factor"] = 100000.0
    cfg["timeline"]["target_frames"] = 40
    st = AppState()
    st.config = cfg
    sim, tl = st.build_simulation()
    run = run_timeline(sim, tl)

    comp_idx = next(i for i, f in enumerate(run.frames) if f["stage"] == "compaction")
    pre_h = float(run.frames[comp_idx - 1]["bed_height_mm"])
    for k in range(3):
        ch = float(run.frames[comp_idx + k]["bed_height_mm"])
        assert ch - pre_h <= 0.04, f"Compaction frame +{k} lifted by {ch - pre_h:.4f} mm (pre={pre_h:.4f}, cur={ch:.4f})"


def test_mica_flowing_preset_channel_and_current() -> None:
    cfg = get_preset("mica_flowing")
    assert cfg["setup"]["lateral"] == "periodic_x"
    assert cfg["fluid"]["lateral_drag"] == "banks"
    assert cfg["fluid"]["velocity_m_s"] == pytest.approx(0.12)
    assert cfg["timeline"]["flow"]["velocity_m_s"] == pytest.approx(0.12)
    assert cfg["timeline"]["target_frames"] == 180
    assert cfg["timeline"]["compaction"]["ramp_steps"] == 240


def test_vibration_presets_and_export_cues_option() -> None:
    import inspect
    from pysedpack.app.video_export import VideoExportOptions, render_video_export

    still = get_preset("mica_still")
    assert still["timeline"]["vibration"]["enabled"] is True
    assert still["timeline"]["vibration"]["t_start"] == pytest.approx(0.33)
    assert still["timeline"]["vibration"]["t_end"] == pytest.approx(0.45)
    assert still["timeline"]["compaction"]["t_start"] == pytest.approx(0.49)
    flowing = get_preset("mica_flowing")
    assert "0.12 m/s" in flowing["subtitle"]
    assert "0.25 m/s" not in flowing["subtitle"]
    assert VideoExportOptions().show_vibration_cues is True
    assert VideoExportOptions.from_dict({"show_vibration_cues": False}).show_vibration_cues is False
    assert "show_vibration_cues" in inspect.signature(VideoExportOptions).parameters
    assert callable(render_video_export)


def test_preset_rest_gaps_between_phases() -> None:
    from pysedpack.timeline import TimelineConfig, build_segments

    for pid in ("mature_quartz", "mica_still", "mica_flowing"):
        tl = TimelineConfig.from_dict(get_preset(pid)["timeline"])
        segs = build_segments(tl)
        stages = [sg.primary_stage for sg in segs]
        assert stages == ["settling", "rest", "vibration", "rest", "compaction"], (pid, stages)
        assert [sg.label for sg in segs if sg.primary_stage == "rest"] == ["Rest", "Rest"]
        rests = [sg for sg in segs if sg.primary_stage == "rest"]
        assert rests[0].t1 - rests[0].t0 == pytest.approx(0.05)
        assert rests[1].t1 - rests[1].t0 == pytest.approx(0.04)
        assert tl.vibration.t_end - tl.vibration.t_start == pytest.approx(0.12)
        assert tl.compaction.t_end - tl.compaction.t_start == pytest.approx(0.20)


def test_rest_frames_and_smooth_compaction_ramp() -> None:
    from pysedpack.app.state import AppState
    from pysedpack.timeline import run_timeline

    cfg = get_preset("mica_still")
    cfg["setup"]["n_grains"] = 60
    cfg["setup"]["backend"] = "cpu"
    cfg["timeline"]["target_frames"] = 60
    cfg["timeline"]["compaction"]["ramp_steps"] = 40
    st = AppState()
    st.config = cfg
    sim, tl = st.build_simulation()
    run = run_timeline(sim, tl)
    stages = [f["stage"] for f in run.frames]
    order = [s for i, s in enumerate(stages) if i == 0 or s != stages[i - 1]]
    assert order == ["settling", "rest", "vibration", "rest", "compaction"], order
    # Rest frames keep recording bed metrics like settled grains
    rest = [f for f in run.frames if f["stage"] == "rest"]
    assert all(np.isfinite(f["bed_height_mm"]) for f in rest)

    ci = stages.index("compaction")
    pre_h = float(run.frames[ci - 1]["bed_height_mm"])
    for k in range(3):
        assert float(run.frames[ci + k]["bed_height_mm"]) - pre_h <= 0.04
    comp = run.frames[ci:]
    sig = [float(f["stress_mpa"]) for f in comp]
    n = len(sig)
    # Progressive pressing: early compaction stress well below the final level
    assert sig[max(1, n // 5)] < 0.6 * sig[-1], (sig[max(1, n // 5)], sig[-1])
    assert sig[n // 2] < 0.95 * max(sig)
    # Platen descends steadily (no upward jump) through compaction
    pz = [float(f["platen_z_m"]) for f in comp if f.get("platen_z_m") is not None]
    assert all(pz[i + 1] <= pz[i] + 2e-6 for i in range(len(pz) - 1))
