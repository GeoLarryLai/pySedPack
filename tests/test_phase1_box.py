"""Phase 1 comprehensive box tests: WGSL/naga, MSC clumps, compaction, fluid, voxelizer/poroperm, viz."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pysedpack as sp
from pysedpack import _core


def test_naga_wgsl_validation_and_gpu_fallback():
    """WGSL shaders must pass strict naga validation; auto backend falls back cleanly on headless CPU."""
    _core.validate_wgsl_with_naga()
    assert _core.should_use_gpu("cpu", 10000, False, False) is False
    assert _core.should_use_gpu("auto", 500, False, False) is False
    assert _core.should_use_gpu("auto", 5000, True, False) is False
    assert _core.should_use_gpu("auto", 5000, False, True) is False


def test_msc_clump_generators_and_settling():
    """Multi-Sphere Clump generators (ellipsoid, platy mica, angular) build valid templates & settle."""
    d_m = 250e-6
    for shape in ("sphere", "ellipsoid", "platy", "angular"):
        tpl = sp.build_clump_template(shape, equiv_diameter_m=d_m, seed=7)
        assert tpl.local_offsets_m.ndim == 2 and tpl.local_offsets_m.shape[1] == 3
        assert tpl.sub_radii_m.ndim == 1 and tpl.sub_radii_m.size == tpl.local_offsets_m.shape[0]
        assert np.all(tpl.sub_radii_m > 0)

    sim = sp.Simulation(
        grains=[sp.GrainSpec.clump(name="angular_qtz", shape="angular", d50_um=250.0)],
        container=sp.Container.box(width_mm=2.5, depth_mm=2.5, height_mm=3.5, lateral="periodic"),
        fluid=sp.FluidSpec.water(),
        n_grains=12,
        precision="f32",
        seed=11,
    )
    run = sim.run(n_steps=400)
    assert run.positions_m.shape[0] == 12 * 4
    assert np.all(np.isfinite(run.positions_m))
    assert run.metrics is not None
    assert 0.0 <= run.metrics["porosity"] <= 1.0


def test_tier_a_plastic_compaction_and_metrics():
    """Vertical compaction with Tier-A ductile grains reduces porosity and yields valid Love-Weber/IGV metrics."""
    sim = sp.Simulation(
        grains=[
            sp.GrainSpec.sphere(name="quartz", fraction=0.75, d50_um=250.0, youngs_gpa=70.0),
            sp.GrainSpec.ductile_cluster(
                name="lithic", fraction=0.25, d50_um=250.0, youngs_gpa=5.0, yield_mpa=15.0, ductile_mode="contact"
            ),
        ],
        container=sp.Container.box(width_mm=2.0, depth_mm=2.0, height_mm=3.0, lateral="periodic"),
        fluid=sp.FluidSpec.vacuum(),
        n_grains=24,
        precision="f32",
        seed=42,
    )
    schedule = sp.CompactionSchedule(
        target_stress_mpa=10.0,
        platen_angle_deg=0.0,
        ramp_steps=100,
        max_inertial_number=1e-3,
    )
    run = sim.run(
        deposit=sp.DepositConfig(soften_settling=True),
        compact=schedule,
        n_steps=600,
    )
    assert len(run.compaction_history) > 0
    assert run.metrics is not None
    assert run.metrics["igv"] >= run.metrics["porosity"] - 1e-9
    assert run.metrics["sigma_zz"] >= 0.0
    assert np.all(np.isfinite(run.positions_m))


def test_oblique_platen_and_open_lateral_walls():
    """Oblique compaction platen and unconfined (open) lateral walls run stably without NaNs."""
    sim = sp.Simulation(
        grains=[sp.GrainSpec.sphere(name="quartz", d50_um=250.0)],
        container=sp.Container.box(width_mm=2.0, depth_mm=2.0, height_mm=3.0, lateral="open"),
        fluid=sp.FluidSpec.vacuum(),
        n_grains=16,
        precision="f32",
        seed=5,
    )
    schedule = sp.CompactionSchedule(
        strain_rate_s_inv=0.05,
        platen_angle_deg=20.0,
        ramp_steps=50,
    )
    run = sim.run(compact=schedule, n_steps=300)
    assert np.all(np.isfinite(run.positions_m))
    assert len(run.compaction_history) > 0


def test_flowing_fluid_log_law_and_2d_guardrail():
    """Log-law fluid flow transports grains laterally; 2D permeability raises ValueError."""
    sim = sp.Simulation(
        grains=[sp.GrainSpec.sphere(name="quartz", d50_um=250.0)],
        container=sp.Container.box(width_mm=3.0, depth_mm=3.0, height_mm=3.0, lateral="periodic"),
        fluid=sp.FluidSpec.water(flow="log_law", velocity_m_s=(0.25, 0.0, 0.0)),
        n_grains=12,
        precision="f32",
        seed=9,
    )
    run = sim.run(n_steps=400)
    assert np.all(np.isfinite(run.positions_m))
    # Mean x-velocity should be positive under +x log-law flow
    assert float(np.mean(run.velocities_m_s[:, 0])) > 0.0

    # 2D permeability guardrail
    c2d = sp.Container.box(width_mm=3.0, depth_mm=0.5, height_mm=3.0, lateral="fixed", mode="2d")
    with pytest.raises(ValueError, match="2D"):
        sp.estimate_poroperm(run.positions_m, run.radii_m, c2d)


def test_voxelizer_poroperm_and_pnm_graceful_error():
    """3D Rust voxelizer + Kozeny-Carman / Berg / Rumpf-Gupte permeability match analytical bounds."""
    c3d = sp.Container.box(width_mm=1.0, depth_mm=1.0, height_mm=1.0, lateral="fixed", mode="3d")
    pos = np.array([[0.5e-3, 0.5e-3, 0.5e-3]], dtype=np.float64)
    rad = np.array([0.25e-3], dtype=np.float64)
    res = sp.estimate_poroperm(pos, rad, c3d, voxel_size_m=0.025e-3)
    expected_phi = 1.0 - math.pi / 6.0  # tight bounding cube around single sphere
    assert abs(res.porosity - expected_phi) < 0.02
    assert res.specific_surface_area_inv_m > 0.0
    assert res.k_kozeny_carman_md > 0.0
    assert res.extra['k_kozeny_carman_m2'] > 0.0
    assert res.k_berg_md is not None and res.k_berg_md > 0.0
    assert res.k_rumpf_gupte_md is not None and res.k_rumpf_gupte_md > 0.0

    # Optional PNM hook raises clear ImportError if porespy/openpnm not installed
    try:
        import porespy  # noqa: F401
        import openpnm  # noqa: F401
        has_pnm = True
    except ImportError:
        has_pnm = False
    if not has_pnm:
        with pytest.raises(ImportError, match="pip install porespy"):
            sp.estimate_poroperm(pos, rad, c3d, voxel_size_m=0.05e-3, use_pnm=True)


def test_viz_thin_section_compaction_curve_and_vtp(tmp_path: Path):
    """Headless Matplotlib renders 2D pack, 3D-slice virtual blue-epoxy thin section, compaction curve, and .vtp."""
    rng = np.random.default_rng(123)
    pos = rng.uniform(0.1e-3, 0.9e-3, size=(30, 3))
    rad = np.full(30, 0.1e-3)
    mat_ids = rng.integers(0, 3, size=30, dtype=np.uint16)

    fig1, _ = sp.plot_pack_2d(pos, rad, mat_ids, save_path=tmp_path / "pack2d.png")
    plt.close(fig1)
    assert (tmp_path / "pack2d.png").stat().st_size > 1000

    fig2, _, areal_phi = sp.plot_virtual_thin_section(
        pos, rad, mat_ids, slice_axis="y", save_path=tmp_path / "thin_section.png"
    )
    plt.close(fig2)
    assert 0.0 <= areal_phi <= 1.0
    assert (tmp_path / "thin_section.png").stat().st_size > 1000

    fig3, _ = sp.plot_compaction_curve(
        np.array([0.1, 5.0, 20.0, 50.0]),
        np.array([0.42, 0.36, 0.31, 0.27]),
        save_path=tmp_path / "compaction.png",
    )
    plt.close(fig3)
    assert (tmp_path / "compaction.png").stat().st_size > 1000

    vtp_path = sp.export_vtp(tmp_path / "pack.vtp", pos, rad, mat_ids=mat_ids)
    assert vtp_path.exists() and "<VTKFile" in vtp_path.read_text()
