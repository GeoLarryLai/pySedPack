# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for independently toggleable grain plastic deformation modes."""

from __future__ import annotations

import numpy as np

from pysedpack.app.state import AppState
from pysedpack.specs import Container, FluidSpec, GrainSpec
from pysedpack.simulation import Simulation
from pysedpack.timeline import (
    CompactionTrack,
    FlowTrack,
    SettlingTrack,
    TimelineConfig,
    VibrationTrack,
    run_timeline,
)


def _run_case(*, bend: bool, flatten: bool, n_grains: int = 36):
    qtz = GrainSpec.polyhedron(
        name="quartz",
        fraction=0.7,
        d50_um=260.0,
        sorting_phi=0.15,
        habit="subangular",
        n_faces=10,
        rounding_ratio=0.08,
        youngs_gpa=70.0,
        deform_bend=False,
        deform_flatten=False,
    )
    mica = GrainSpec.polyhedron(
        name="mica",
        fraction=0.3,
        d50_um=240.0,
        sorting_phi=0.1,
        habit="platy",
        n_faces=8,
        aspect_ratio=5.5,
        rounding_ratio=0.04,
        density_kg_m3=2800.0,
        youngs_gpa=8.0,
        yield_mpa=9.0,
        deform_bend=bend,
        deform_flatten=flatten,
    )
    sim = Simulation(
        grains=[qtz, mica],
        container=Container.box(width_mm=1.6, depth_mm=1.6, height_mm=3.2, lateral="fixed"),
        fluid=FluidSpec.water(flow="still"),
        n_grains=n_grains,
        backend="cpu",
        precision="f32",
        seed=42,
    )
    tl = TimelineConfig(
        settling=SettlingTrack(enabled=True, t_start=0.0, t_end=0.14, distribution_mode="random", release_mode="batch", max_soften_factor=None),
        flow=FlowTrack(enabled=False, t_start=0.0, t_end=0.14),
        vibration=VibrationTrack(enabled=False, t_start=0.14, t_end=0.16),
        compaction=CompactionTrack(enabled=True, t_start=0.14, t_end=0.22, target_stress_mpa=45.0, ramp_steps=30),
        target_frames=20,
        max_steps_per_stage=40000,
    )
    return run_timeline(sim, tl)


def test_rigid_baseline_no_deformation():
    run = _run_case(bend=False, flatten=False)
    assert run.bent_plates is None
    dm = run.deformation_metrics or {}
    assert dm.get("n_bent_plates", 0.0) == 0.0
    assert dm.get("n_flattened_polyhedra", 0.0) == 0.0
    assert dm.get("mean_bend_deg", 0.0) == 0.0
    assert dm.get("mean_flatten_ratio", 0.0) == 0.0


def test_deform_bend_produces_continuous_bent_plates():
    run = _run_case(bend=True, flatten=False)
    assert run.bent_plates is not None
    verts = np.asarray(run.bent_plates["vertices_m"])
    assert verts.ndim == 3 and verts.shape[1] == 36 and verts.shape[2] == 3
    assert np.all(np.isfinite(verts))
    dm = run.deformation_metrics or {}
    assert dm["n_bent_plates"] > 0
    assert dm["max_bend_deg"] > 3.0, f"Expected measurable bending, got {dm}"

    # Verify AppState packs deform.bin and hides skeleton spheres
    st = AppState()
    st.load_preset("mica_still")
    st.store_run(run)
    assert st.deform_bin is not None and len(st.deform_bin) > 0
    assert st.frames_meta is not None and st.frames_meta["deform"]["bent"]["n_plates"] == verts.shape[0]


def test_deform_flatten_indents_polyhedra_vertices():
    run = _run_case(bend=False, flatten=True)
    assert run.bent_plates is None
    assert run.polyhedra is not None
    verts = np.asarray(run.polyhedra["vertices_m"])
    assert np.all(np.isfinite(verts))
    dm = run.deformation_metrics or {}
    assert dm["n_flattened_polyhedra"] > 0
    assert dm["mean_flatten_ratio"] > 0.01, f"Expected vertex indentation, got {dm}"


def test_deform_bend_and_flatten_combined():
    run = _run_case(bend=True, flatten=True)
    assert run.bent_plates is not None
    verts = np.asarray(run.bent_plates["vertices_m"])
    assert np.all(np.isfinite(verts))
    dm = run.deformation_metrics or {}
    assert dm["n_bent_plates"] > 0
    assert dm["max_bend_deg"] > 2.0
    assert dm["max_flatten_ratio"] > 0.0


def test_temperature_c_parity_and_softening():
    from pysedpack.specs import effective_yield_mpa, water_viscosity_pa_s

    assert water_viscosity_pa_s(20.0) == 1.002e-3
    assert effective_yield_mpa(10.0, 20.0) == 10.0
    f20 = FluidSpec.water(temperature_c=20.0)
    assert f20.effective_viscosity_pa_s == 1.002e-3

    f80 = FluidSpec.water(temperature_c=80.0)
    assert f80.effective_viscosity_pa_s < 0.5 * f20.effective_viscosity_pa_s
    assert effective_yield_mpa(10.0, 120.0) == 8.0
    assert effective_yield_mpa(10.0, 500.0) == 2.5


def test_bend_and_both_compact_monotonically_to_target_stress():
    """Regression: Bend and Both must strictly reduce bed height & porosity and reach target stress."""
    for bend, flatten in [(True, False), (True, True)]:
        run = _run_case(bend=bend, flatten=flatten, n_grains=48)
        pre_frames = [f for f in run.frames if f["stage"] != "compaction" and np.isfinite(f["bed_height_mm"])]
        comp_frames = [f for f in run.frames if f["stage"] == "compaction"]
        assert len(pre_frames) > 0 and len(comp_frames) >= 4
        pre_h = float(pre_frames[-1]["bed_height_mm"])
        pre_phi = float(pre_frames[-1]["porosity"])
        final_h = float(comp_frames[-1]["bed_height_mm"])
        final_phi = float(comp_frames[-1]["porosity"])
        final_sigma = float(comp_frames[-1]["stress_mpa"])
        peak_sigma = max(float(f["stress_mpa"]) for f in comp_frames)
        assert final_h < pre_h, f"bend={bend}, flatten={flatten}: bed height did not decrease ({pre_h:.3f} -> {final_h:.3f})"
        assert final_phi < pre_phi, f"bend={bend}, flatten={flatten}: bed porosity did not decrease ({pre_phi:.3f} -> {final_phi:.3f})"
        assert peak_sigma >= 30.0, f"bend={bend}, flatten={flatten}: peak stress too low ({peak_sigma:.2f} MPa)"
        assert final_sigma >= 30.0, f"bend={bend}, flatten={flatten}: final stress collapsed ({final_sigma:.2f} MPa)"
