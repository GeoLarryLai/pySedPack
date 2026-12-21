"""Unit and conservation tests for the pure-NumPy f64 physics oracle."""

from __future__ import annotations

import math
import numpy as np
import pytest

from oracle_numpy import OracleFluid, OracleMaterial, OracleWorld
from pysedpack.units import UnitSystem, ferguson_church_terminal_velocity


def test_elastic_head_on_collision_conserves_momentum_and_energy() -> None:
    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, friction=0.0, rolling_friction=0.0, restitution=1.0, density=1.0)
    w = OracleWorld(
        pos=[[0.0, 0.0, 0.0], [1.05, 0.0, 0.0]],
        vel=[[0.02, 0.0, 0.0], [-0.02, 0.0, 0.0]],
        omega=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        radius=[0.5, 0.5],
        mat_id=[0, 0],
        materials=[mat],
        gravity=[0.0, 0.0, 0.0],
    )
    ke0 = w.kinetic_energy()
    p0 = w.total_momentum()
    w.step_n(900, dt=0.01)
    assert w.vel[0, 0] < 0.0 and w.vel[1, 0] > 0.0
    np.testing.assert_allclose(w.total_momentum(), p0, atol=1e-12)
    assert abs(w.kinetic_energy() - ke0) / ke0 < 5e-4


def test_inelastic_collision_dissipates_energy_and_conserves_momentum() -> None:
    e_target = 0.5
    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, friction=0.0, rolling_friction=0.0, restitution=e_target, density=1.0)
    w = OracleWorld(
        pos=[[0.0, 0.0, 0.0], [1.04, 0.0, 0.0]],
        vel=[[0.02, 0.0, 0.0], [-0.02, 0.0, 0.0]],
        omega=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        radius=[0.5, 0.5],
        mat_id=[0, 0],
        materials=[mat],
        gravity=[0.0, 0.0, 0.0],
    )
    p0 = w.total_momentum()
    w.step_n(500, dt=0.01)
    np.testing.assert_allclose(w.total_momentum(), p0, atol=1e-12)
    e_meas = abs(w.vel[1, 0] - w.vel[0, 0]) / 0.04
    assert abs(e_meas - e_target) < 0.06


def test_coulomb_friction_oblique_impact_induces_spin() -> None:
    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, friction=0.5, rolling_friction=0.0, restitution=0.6, density=1.0)
    w = OracleWorld(
        pos=[[2.0, 2.0, 0.55]],
        vel=[[0.05, 0.0, -0.02]],
        omega=[[0.0, 0.0, 0.0]],
        radius=[0.5],
        mat_id=[0],
        materials=[mat],
        gravity=[0.0, 0.0, -1e-4],
        box_size=(4.0, 4.0, 4.0),
    )
    w.step_n(300, dt=0.01)
    # Sliding in +x on floor z=0 must slow vx and induce positive +y spin
    assert w.vel[0, 0] < 0.05
    assert w.omega[0, 1] > 0.0


def test_rolling_resistance_damps_rolling_sphere() -> None:
    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, friction=0.6, rolling_friction=0.2, restitution=0.3, density=1.0)
    w = OracleWorld(
        pos=[[2.0, 2.0, 0.499]],
        vel=[[0.02, 0.0, 0.0]],
        omega=[[0.0, 0.04, 0.0]],
        radius=[0.5],
        mat_id=[0],
        materials=[mat],
        gravity=[0.0, 0.0, -5e-3],
        box_size=(10.0, 4.0, 4.0),
        periodic_xy=True,
    )
    ke0 = w.kinetic_energy()
    w.step_n(800, dt=0.01)
    assert w.kinetic_energy() < 0.8 * ke0


def test_periodic_boundary_contact_across_seam() -> None:
    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, friction=0.0, rolling_friction=0.0, restitution=1.0, density=1.0)
    w = OracleWorld(
        pos=[[0.2, 2.0, 2.0], [3.8, 2.0, 2.0]],
        vel=[[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]],
        omega=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        radius=[0.5, 0.5],
        mat_id=[0, 0],
        materials=[mat],
        gravity=[0.0, 0.0, 0.0],
        box_size=(4.0, 4.0, 4.0),
        periodic_xy=True,
    )
    # Distance across periodic x=4.0 seam is 0.4 < 1.0, so spheres repel immediately
    w.step_n(50, dt=0.01)
    assert w.vel[0, 0] > 0.0 and w.vel[1, 0] < 0.0


def test_ferguson_church_settling_velocity_in_water() -> None:
    """Single 250 um quartz sphere settling in water approaches Ferguson-Church terminal velocity within 1%."""
    d_m = 250e-6
    rho_s = 2650.0
    rho_f = 998.2
    mu_f = 1.002e-3
    g = 9.80665
    # Use softened modulus (10 MPa) so dimensionless timestep matches hydrodynamic timescale cleanly
    u = UnitSystem(l0_m=d_m, rho0_kg_m3=rho_s, e0_pa=1.0e7)
    w_exact = ferguson_church_terminal_velocity(d_m, rho_s, rho_f, mu_f / rho_f, g, c1=18.0, c2=0.4)

    mat = OracleMaterial(youngs_mod=1.0, poisson=0.25, density=1.0)
    fluid = OracleFluid(
        enabled=True,
        density=u.to_dim_density(rho_f),
        viscosity=u.to_dim_viscosity(mu_f),
        drag_c1=18.0,
        drag_c2=0.4,
    )
    w = OracleWorld(
        pos=[[0.0, 0.0, 1000.0]],
        vel=[[0.0, 0.0, 0.0]],
        omega=[[0.0, 0.0, 0.0]],
        radius=[0.5],
        mat_id=[0],
        materials=[mat],
        gravity=[0.0, 0.0, -u.to_dim_accel_m_s2(g)],
        fluid=fluid,
    )
    # Integrate 0.05 s of physical time (> 5x hydrodynamic relaxation time for 250 um quartz in water)
    dt_dim = u.to_dim_time_s(5e-5)
    w.step_n(1000, dt=dt_dim)
    v_meas_m_s = -u.from_dim_vel_m_s(float(w.vel[0, 2]))
    rel_err = abs(v_meas_m_s - w_exact) / w_exact
    assert rel_err < 0.01, f"Measured {v_meas_m_s:.6f} m/s vs exact {w_exact:.6f} m/s (err={rel_err:.4%})"
