"""Unit tests for pySedPack units, specs, 2D guardrails, and benchmark reference tables."""

from __future__ import annotations

import math
import pytest

import pysedpack as psp


def test_unit_system_geology_roundtrips() -> None:
    u = psp.UnitSystem.from_geology(d50_um=250.0, rho_kg_m3=2650.0, youngs_gpa=70.0)
    assert math.isclose(u.from_dim_length_um(u.to_dim_length_um(250.0)), 250.0, rel_tol=1e-12)
    assert math.isclose(u.to_dim_length_um(250.0), 1.0, rel_tol=1e-12)
    assert math.isclose(u.from_dim_stress_mpa(u.to_dim_stress_mpa(50.0)), 50.0, rel_tol=1e-12)
    # 50 MPa on 70 GPa quartz -> dimensionless stress ~ 7.14e-4
    assert math.isclose(u.to_dim_stress_mpa(50.0), 50e6 / 70e9, rel_tol=1e-12)
    assert math.isclose(psp.perm_md_to_m2(psp.perm_m2_to_md(1e-12)), 1e-12, rel_tol=1e-12)
    assert math.isclose(psp.perm_m2_to_darcy(psp.DARCY_TO_M2), 1.0, rel_tol=1e-12)


def test_auto_softened_modulus_and_ferguson_church() -> None:
    e_soft = psp.auto_softened_modulus(d50_m=250e-6, target_overlap_ratio=1e-3)
    # Should be orders of magnitude softer than 70 GPa quartz so gravity overlap ~ 1e-3
    assert 1e4 < e_soft < 1e8

    # 250 um quartz sphere in 20C water settles around ~0.035 m/s
    w_sphere = psp.ferguson_church_terminal_velocity(250e-6, 2650.0, 998.2, 1.004e-6, c1=18.0, c2=0.4)
    w_natural = psp.ferguson_church_terminal_velocity(250e-6, 2650.0, 998.2, 1.004e-6, c1=18.0, c2=1.0)
    assert 0.030 < w_sphere < 0.042
    assert w_natural < w_sphere


def test_container_2d_permeability_guardrail() -> None:
    box3d = psp.Container.box(mode="3d")
    box3d.assert_permeability_allowed()
    box2d = psp.Container.box(mode="2d")
    with pytest.raises(ValueError, match="2D"):
        box2d.assert_permeability_allowed()


def test_grain_and_fluid_specs_and_benchmarks() -> None:
    qtz = psp.GrainSpec.clump(name="quartz", fraction=0.75, d50_um=250.0)
    lit = psp.GrainSpec.ductile_cluster(name="lithic", fraction=0.25, yield_mpa=15.0)
    poly = psp.GrainSpec.polyhedron(name="qtz_sharp", n_faces=14, rounding_ratio=0.10)
    assert qtz.fraction + lit.fraction == 1.0
    assert poly.shape == "polyhedron" and poly.rounding_ratio == 0.10

    water = psp.FluidSpec.water(flow="uniform", velocity_m_s=(0.05, 0.0, 0.0))
    assert water.enabled and water.kinematic_viscosity_m2_s > 0.0

    # Benchmark monotonicity checks
    assert psp.FINNEY_RCP_RANGE[0] < psp.FINNEY_RCP_POROSITY < psp.FINNEY_RCP_RANGE[1]
    bw_phis = [p.porosity_wet_packed for p in psp.BEARD_WEYL_1973_POROSITY]
    assert bw_phis == sorted(bw_phis, reverse=True)
    pax_igvs = [p.igv_fraction for p in psp.PAXTON_2002_RIGID_IGV]
    assert pax_igvs == sorted(pax_igvs, reverse=True)

    # Kozeny-Carman for Finney RCP 250 um spheres (S_v = 6/d = 24000 m^-1) -> ~25-40 Darcy
    k_m2 = psp.kozeny_carman_m2(psp.FINNEY_RCP_POROSITY, 6.0 / 250e-6)
    k_darcy = psp.perm_m2_to_darcy(k_m2)
    assert 20.0 < k_darcy < 50.0
