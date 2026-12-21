"""Rust CPU f64/f32 vs pure-NumPy f64 oracle parity, Finney RCP, Ferguson-Church, and .sedpack interop tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import pysedpack as psp
from pysedpack import _core
from oracle_numpy import OracleFluid, OracleMaterial, OracleWorld


def _make_pair_engine(precision: str, restitution: float = 1.0, friction: float = 0.0, rolling: float = 0.0, offset_x: float = 0.0):
    eng = _core.Engine(
        l0_m=250e-6, rho0_kg_m3=2650.0, e0_pa=1.0e7,
        width=200.0, depth=200.0, height=200.0,
        lateral="fixed", z_locked_2d=False, gravity=(0.0, 0.0, 0.0),
        precision=precision, lattice_k=0, base_cell=1.0, skin=0.25,
    )
    eng.add_material(1.0, 0.25, friction, rolling, restitution, 1.0)
    eng.add_sphere((offset_x + 2.0, 2.0, 2.0), (0.02, 0.0, 0.0), 0.5, 0, True)
    eng.add_sphere((offset_x + 3.05, 2.0, 2.0), (-0.02, 0.0, 0.0), 0.5, 0, True)
    return eng


@pytest.mark.parametrize("precision,atol_pos,atol_vel", [("f64", 1e-10, 1e-10), ("f32", 5e-5, 5e-5)])
def test_rust_vs_numpy_elastic_bounce_parity(precision: str, atol_pos: float, atol_vel: float) -> None:
    eng = _make_pair_engine(precision, restitution=1.0)
    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, friction=0.0, rolling_friction=0.0, restitution=1.0, density=1.0)
    oracle = OracleWorld(
        pos=[[2.0, 2.0, 2.0], [3.05, 2.0, 2.0]],
        vel=[[0.02, 0.0, 0.0], [-0.02, 0.0, 0.0]],
        omega=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        radius=[0.5, 0.5],
        mat_id=[0, 0],
        materials=[mat],
        gravity=[0.0, 0.0, 0.0],
        box_size=(200.0, 200.0, 200.0),
    )
    eng.step_n(900, 0.01)
    oracle.step_n(900, 0.01)
    np.testing.assert_allclose(eng.positions_abs(), oracle.pos, atol=atol_pos)
    np.testing.assert_allclose(eng.velocities(), oracle.vel, atol=atol_vel)


def test_rust_f32_cell_relative_precision_at_64_L0() -> None:
    """Cell-relative lattice keeps f32 collision identical at x=0 vs x=64*L0."""
    e0 = _make_pair_engine("f32", restitution=0.6, offset_x=0.0)
    e64 = _make_pair_engine("f32", restitution=0.6, offset_x=64.0)
    e0.step_n(600, 0.01)
    e64.step_n(600, 0.01)
    p0 = np.asarray(e0.positions_abs())
    p64 = np.asarray(e64.positions_abs()) - np.array([64.0, 0.0, 0.0])
    np.testing.assert_allclose(p64, p0, atol=1e-6)
    np.testing.assert_allclose(e64.velocities(), e0.velocities(), atol=1e-6)


@pytest.mark.parametrize("precision,atol", [("f64", 1e-10), ("f32", 2e-4)])
def test_rust_vs_numpy_oblique_friction_and_rolling_parity(precision: str, atol: float) -> None:
    eng = _core.Engine(
        l0_m=250e-6, rho0_kg_m3=2650.0, e0_pa=1.0e7,
        width=6.0, depth=6.0, height=6.0,
        lateral="fixed", z_locked_2d=False, gravity=(0.0, 0.0, -5e-4),
        precision=precision, lattice_k=0, base_cell=1.0, skin=0.25,
    )
    eng.add_material(1.0, 0.25, 0.5, 0.1, 0.5, 1.0)
    eng.add_sphere((2.0, 2.0, 0.55), (0.04, 0.01, -0.02), 0.5, 0, True)

    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, friction=0.5, rolling_friction=0.1, restitution=0.5, density=1.0)
    oracle = OracleWorld(
        pos=[[2.0, 2.0, 0.55]],
        vel=[[0.04, 0.01, -0.02]],
        omega=[[0.0, 0.0, 0.0]],
        radius=[0.5],
        mat_id=[0],
        materials=[mat],
        gravity=[0.0, 0.0, -5e-4],
        box_size=(6.0, 6.0, 6.0),
    )
    eng.step_n(400, 0.01)
    oracle.step_n(400, 0.01)
    np.testing.assert_allclose(eng.positions_abs(), oracle.pos, atol=atol)
    np.testing.assert_allclose(eng.velocities(), oracle.vel, atol=atol)
    np.testing.assert_allclose(eng.omegas(), oracle.omega, atol=atol)


def test_rust_ferguson_church_terminal_settling_velocity() -> None:
    """Rust engine 250 um quartz sphere in water matches Ferguson-Church within 1%."""
    d_m = 250e-6
    rho_s, rho_f, mu_f, g = 2650.0, 998.2, 1.002e-3, 9.80665
    u = psp.UnitSystem(l0_m=d_m, rho0_kg_m3=rho_s, e0_pa=1.0e7)
    w_exact = psp.ferguson_church_terminal_velocity(d_m, rho_s, rho_f, mu_f / rho_f, g, c1=18.0, c2=0.4)

    eng = _core.Engine(
        l0_m=u.l0_m, rho0_kg_m3=u.rho0_kg_m3, e0_pa=u.e0_pa,
        width=20.0, depth=20.0, height=2000.0,
        lateral="periodic", z_locked_2d=False, gravity=(0.0, 0.0, -u.to_dim_accel_m_s2(g)),
        precision="f64", lattice_k=0, base_cell=1.0, skin=0.25,
    )
    eng.add_material(1.0, 0.25, 0.5, 0.05, 0.3, 1.0)
    eng.set_fluid(True, u.to_dim_density(rho_f), u.to_dim_viscosity(mu_f), (0.0, 0.0, 0.0), 18.0, 0.4, 3.7)
    eng.add_sphere((10.0, 10.0, 1500.0), (0.0, 0.0, 0.0), 0.5, 0, True)

    dt_dim = u.to_dim_time_s(5e-5)
    eng.step_n(1000, dt_dim)
    v_meas = -u.from_dim_vel_m_s(eng.velocities()[0][2])
    rel_err = abs(v_meas - w_exact) / w_exact
    assert rel_err < 0.01, f"Rust settling {v_meas:.6f} vs Ferguson-Church {w_exact:.6f} (err={rel_err:.4%})"


def test_rust_sedpack_python_reader_interop(tmp_path: Path) -> None:
    """Rust SedpackWriter output is read losslessly by Python SedpackReader."""
    snap = tmp_path / "rust_written.sedpack"
    eng = _make_pair_engine("f32", restitution=0.8)
    eng.step_n(50, 0.01)
    eng.write_snapshot(str(snap))

    with psp.SedpackReader(snap) as reader:
        assert not reader.recovered_from_crash
        assert reader.num_frames == 1
        assert reader.header.n_particles == 2
        fd = reader.read_frame(0)
        assert fd.summary.step == 50
        np.testing.assert_allclose(fd.pos_f32, eng.positions_abs(), atol=1e-5)


def test_finney_rcp_porosity_smoke(tmp_path: Path) -> None:
    """Low-friction monodisperse spheres rain-deposited in a periodic box settle into dense random packing (~0.35-0.44)."""
    qtz = psp.GrainSpec.sphere(
        name="quartz", d50_um=250.0, friction=0.15, rolling_friction=0.0, restitution=0.2
    )
    box = psp.Container.box(width_mm=1.75, depth_mm=1.75, height_mm=4.5, lateral="periodic")
    sim = psp.Simulation(grains=[qtz], container=box, fluid=psp.FluidSpec.vacuum(), n_grains=180, precision="f32", seed=42)
    run = sim.run(
        deposit=psp.DepositConfig(rain_velocity="zero", soften_settling=True, target_overlap_ratio=5e-3, max_soften_factor=None),
        n_steps=16000,
        snapshot_path=tmp_path / "finney_smoke.sedpack",
        snapshot_every=4000,
    )
    phi = run.bulk_porosity(z_min_frac=0.15, z_max_frac=0.75)
    assert 0.32 <= phi <= 0.45, f"Settled monodisperse porosity {phi:.4f} outside dense random packing smoke band"
    with run.open_snapshots() as r:
        assert r.num_frames == 4
