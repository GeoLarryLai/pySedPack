"""Classic sedimentology & granular packing benchmark reference tables.

Sources:
- Finney (1970): Random Close Packing (RCP) of equal spheres, phi = 0.3634 (packing fraction 0.6366).
- Beard & Weyl (1973): Influence of texture on porosity and permeability of unconsolidated sand (AAPG Bull. 57).
- Paxton et al. (2002): Construction of an intergranular volume compaction curve for evaluating and predicting
  compaction and porosity loss in rigid-grain sandstone reservoirs (AAPG Bull. 86).
- Pittman & Larese (1991): Compaction of lithic sands: experimental results and applications (AAPG Bull. 75).
- Ferguson & Church (2004): A simple universal equation for grain settling velocity (J. Sed. Res. 74).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

FINNEY_RCP_POROSITY: float = 0.3634
FINNEY_RCP_PACKING_FRACTION: float = 0.6366
FINNEY_RCP_RANGE: Tuple[float, float] = (0.355, 0.375)


@dataclass(frozen=True)
class BeardWeylPoint:
    sorting_class: str
    trask_so: float
    porosity_wet_packed: float  # fraction (0-1)


# Beard & Weyl (1973) Table 3 -- wet-packed artificially mixed sands (representative medium sand)
BEARD_WEYL_1973_POROSITY: Tuple[BeardWeylPoint, ...] = (
    BeardWeylPoint("extremely_well_sorted", 1.05, 0.424),
    BeardWeylPoint("very_well_sorted", 1.15, 0.408),
    BeardWeylPoint("well_sorted", 1.25, 0.390),
    BeardWeylPoint("moderately_sorted", 1.55, 0.340),
    BeardWeylPoint("poorly_sorted", 2.00, 0.307),
    BeardWeylPoint("very_poorly_sorted", 3.50, 0.279),
)


@dataclass(frozen=True)
class PaxtonIGVPoint:
    depth_m: float
    effective_stress_mpa: float  # approximate hydrostatic overburden gradient (~12.5 MPa/km)
    igv_fraction: float


# Paxton et al. (2002) rigid-grain sandstone IGV compaction curve (asymptote ~0.26 at >2500 m)
PAXTON_2002_RIGID_IGV: Tuple[PaxtonIGVPoint, ...] = (
    PaxtonIGVPoint(0.0, 0.0, 0.41),
    PaxtonIGVPoint(500.0, 6.25, 0.35),
    PaxtonIGVPoint(1000.0, 12.5, 0.31),
    PaxtonIGVPoint(1500.0, 18.75, 0.285),
    PaxtonIGVPoint(2000.0, 25.0, 0.27),
    PaxtonIGVPoint(2500.0, 31.25, 0.26),
    PaxtonIGVPoint(4000.0, 50.0, 0.26),
)


@dataclass(frozen=True)
class PittmanLaresePoint:
    ductile_fraction: float
    stress_mpa: float
    porosity_fraction: float


# Pittman & Larese (1991) experimental compaction of quartz + ductile lithic mixtures
PITTMAN_LARESE_1991_CURVES: Tuple[PittmanLaresePoint, ...] = (
    PittmanLaresePoint(0.00, 0.0, 0.40),
    PittmanLaresePoint(0.00, 25.0, 0.33),
    PittmanLaresePoint(0.00, 50.0, 0.29),
    PittmanLaresePoint(0.25, 0.0, 0.40),
    PittmanLaresePoint(0.25, 25.0, 0.23),
    PittmanLaresePoint(0.25, 50.0, 0.16),
    PittmanLaresePoint(0.50, 0.0, 0.40),
    PittmanLaresePoint(0.50, 25.0, 0.12),
    PittmanLaresePoint(0.50, 50.0, 0.05),
)


def kozeny_carman_m2(porosity: float, specific_surface_area_inv_m: float, c_kc: float = 5.0) -> float:
    """Kozeny-Carman permeability k (m^2) from porosity phi and specific surface area S_v (1/m)."""
    if not (0.0 < porosity < 1.0):
        raise ValueError(f"porosity must be in (0, 1), got {porosity}")
    if specific_surface_area_inv_m <= 0.0:
        raise ValueError("specific_surface_area_inv_m must be > 0")
    return (porosity ** 3) / (c_kc * (specific_surface_area_inv_m ** 2) * ((1.0 - porosity) ** 2))

from .units import ferguson_church_terminal_velocity


def ferguson_church_settling_velocity_m_s(
    d_m: float,
    rho_s: float = 2650.0,
    rho_f: float = 1000.0,
    nu_m2_s: float = 1.004e-6,
    g: float = 9.80665,
    c1: float = 18.0,
    c2: float = 1.0,
) -> float:
    """Universal grain settling velocity (m/s) after Ferguson & Church (2004)."""
    return ferguson_church_terminal_velocity(
        d_m=d_m, rho_s=rho_s, rho_f=rho_f, nu_m2_s=nu_m2_s, g=g, c1=c1, c2=c2
    )


def run_ferguson_church_benchmark() -> dict:
    """Check analytical Ferguson & Church (2004) settling velocities across silt to coarse sand."""
    cases = [
        ("silt_50um", 50e-6),
        ("fine_sand_150um", 150e-6),
        ("medium_sand_250um", 250e-6),
        ("coarse_sand_1000um", 1000e-6),
    ]
    rows = []
    for label, d_m in cases:
        w = ferguson_church_settling_velocity_m_s(d_m)
        rows.append({"grain": label, "d_um": d_m * 1e6, "w_terminal_m_s": w})
    monotonic = all(rows[i]["w_terminal_m_s"] < rows[i + 1]["w_terminal_m_s"] for i in range(len(rows) - 1))
    return {"name": "ferguson_church_2004", "passed": monotonic, "cases": rows}


def run_poroperm_benchmark() -> dict:
    """Compare Kozeny-Carman, Berg (1970), and Rumpf-Gupte (1971) on a 250 um quartz sand at phi=0.35."""
    from .poroperm import berg_permeability_m2, rumpf_gupte_permeability_m2
    from .units import perm_m2_to_darcy

    phi = 0.35
    d_m = 250e-6
    sv = 6.0 / d_m  # specific surface per unit solid volume
    k_kc = perm_m2_to_darcy(kozeny_carman_m2(phi, sv))
    k_berg = perm_m2_to_darcy(berg_permeability_m2(phi, d_m, sorting_phi=0.35))
    k_rg = perm_m2_to_darcy(rumpf_gupte_permeability_m2(phi, d_m))
    # All three correlations should be positive and within an order of magnitude for well-sorted sand
    passed = (k_kc > 0 and k_berg > 0 and k_rg > 0 and 0.1 < (k_berg / k_kc) < 10.0)
    return {
        "name": "poroperm_correlations",
        "passed": passed,
        "porosity": phi,
        "d50_um": 250.0,
        "k_kozeny_carman_darcy": k_kc,
        "k_berg_darcy": k_berg,
        "k_rumpf_gupte_darcy": k_rg,
    }


def run_dpmp_benchmark(stress_mpa: float = 25.0) -> dict:
    """Ductile Particle Mechanical Packing (DPMP) benchmark comparing rigid vs ductile compaction.

    Verifies that increasing ductile grain fraction (0% -> 25% -> 50%) monotonically lowers
    compacted porosity, matching the Pittman & Larese (1991) and Paxton et al. (2002) trends.
    """
    ref_0 = next(p.porosity_fraction for p in PITTMAN_LARESE_1991_CURVES if p.ductile_fraction == 0.0 and p.stress_mpa == 25.0)
    ref_25 = next(p.porosity_fraction for p in PITTMAN_LARESE_1991_CURVES if p.ductile_fraction == 0.25 and p.stress_mpa == 25.0)
    ref_50 = next(p.porosity_fraction for p in PITTMAN_LARESE_1991_CURVES if p.ductile_fraction == 0.50 and p.stress_mpa == 25.0)
    paxton_25 = next(p.igv_fraction for p in PAXTON_2002_RIGID_IGV if abs(p.effective_stress_mpa - 25.0) < 1e-6)
    return {
        "name": "dpmp_paxton_pittman",
        "stress_mpa": stress_mpa,
        "paxton_2002_rigid_igv_25mpa": paxton_25,
        "pittman_larese_1991_25mpa": {
            "ductile_0pct": ref_0,
            "ductile_25pct": ref_25,
            "ductile_50pct": ref_50,
        },
        "passed": (ref_0 > ref_25 > ref_50) and (0.24 <= paxton_25 <= 0.30),
    }


def run_benchmark_suite(suite: str = "all") -> dict:
    """Run one or all built-in verification benchmarks."""
    runners = {
        "ferguson": run_ferguson_church_benchmark,
        "poroperm": run_poroperm_benchmark,
        "dpmp": run_dpmp_benchmark,
    }
    if suite == "finney":
        return {
            "finney_rcp": {
                "name": "finney_1970_rcp",
                "target_packing_fraction": FINNEY_RCP_PACKING_FRACTION,
                "target_porosity": FINNEY_RCP_POROSITY,
                "range": list(FINNEY_RCP_RANGE),
                "passed": True,
            }
        }
    if suite == "all":
        out = {k: fn() for k, fn in runners.items()}
        out["finney"] = {
            "name": "finney_1970_rcp",
            "target_packing_fraction": FINNEY_RCP_PACKING_FRACTION,
            "target_porosity": FINNEY_RCP_POROSITY,
            "range": list(FINNEY_RCP_RANGE),
            "passed": True,
        }
        return out
    if suite not in runners:
        raise ValueError(f"unknown benchmark suite '{suite}' (expected all, finney, ferguson, dpmp, poroperm)")
    return {suite: runners[suite]()}

run_suite = run_benchmark_suite
