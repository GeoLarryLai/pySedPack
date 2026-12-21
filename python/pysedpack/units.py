"""Dimensionless scaling and SI / geology unit conversions for pySedPack.

Reference scales stored in .sedpack static headers:
    L0 = d50 (m)
    rho0 = rho_ref (kg/m^3)
    E0 = sigma0 = E_ref (Pa)
    M0 = rho0 * L0^3 (kg)
    T0 = L0 * sqrt(rho0 / E0) (s)
    F0 = E0 * L0^2 (N)
    V0 = L0 / T0 = sqrt(E0 / rho0) (m/s)
    A0 = L0 / T0^2 = E0 / (rho0 * L0) (m/s^2)
    mu0 = rho0 * V0 * L0 = L0 * sqrt(rho0 * E0) (Pa*s)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

DARCY_TO_M2: float = 9.869233e-13
MILLIDARCY_TO_M2: float = DARCY_TO_M2 * 1e-3
GRAVITY_STANDARD_M_S2: float = 9.80665


@dataclass(frozen=True)
class UnitSystem:
    """Dimensionless reference scale system shared between Rust core and Python."""

    l0_m: float
    rho0_kg_m3: float
    e0_pa: float

    def __post_init__(self) -> None:
        if self.l0_m <= 0.0 or not math.isfinite(self.l0_m):
            raise ValueError(f"l0_m must be finite and > 0, got {self.l0_m}")
        if self.rho0_kg_m3 <= 0.0 or not math.isfinite(self.rho0_kg_m3):
            raise ValueError(f"rho0_kg_m3 must be finite and > 0, got {self.rho0_kg_m3}")
        if self.e0_pa <= 0.0 or not math.isfinite(self.e0_pa):
            raise ValueError(f"e0_pa must be finite and > 0, got {self.e0_pa}")

    @classmethod
    def from_geology(
        cls,
        d50_um: float = 250.0,
        rho_kg_m3: float = 2650.0,
        youngs_gpa: float = 70.0,
    ) -> "UnitSystem":
        """Construct from standard sedimentology units (um, kg/m^3, GPa)."""
        return cls(
            l0_m=d50_um * 1e-6,
            rho0_kg_m3=rho_kg_m3,
            e0_pa=youngs_gpa * 1e9,
        )

    @property
    def m0_kg(self) -> float:
        return self.rho0_kg_m3 * (self.l0_m ** 3)

    @property
    def t0_s(self) -> float:
        return self.l0_m * math.sqrt(self.rho0_kg_m3 / self.e0_pa)

    @property
    def f0_n(self) -> float:
        return self.e0_pa * (self.l0_m ** 2)

    @property
    def v0_m_s(self) -> float:
        return math.sqrt(self.e0_pa / self.rho0_kg_m3)

    @property
    def a0_m_s2(self) -> float:
        return self.e0_pa / (self.rho0_kg_m3 * self.l0_m)

    @property
    def mu0_pa_s(self) -> float:
        return self.l0_m * math.sqrt(self.rho0_kg_m3 * self.e0_pa)

    @property
    def energy0_j(self) -> float:
        return self.e0_pa * (self.l0_m ** 3)

    # --- Length ---
    def to_dim_length_m(self, val_m: float) -> float:
        return val_m / self.l0_m

    def from_dim_length_m(self, val_dim: float) -> float:
        return val_dim * self.l0_m

    def to_dim_length_mm(self, val_mm: float) -> float:
        return (val_mm * 1e-3) / self.l0_m

    def from_dim_length_mm(self, val_dim: float) -> float:
        return val_dim * self.l0_m * 1e3

    def to_dim_length_um(self, val_um: float) -> float:
        return (val_um * 1e-6) / self.l0_m

    def from_dim_length_um(self, val_dim: float) -> float:
        return val_dim * self.l0_m * 1e6

    # --- Mass & Density ---
    def to_dim_mass_kg(self, val_kg: float) -> float:
        return val_kg / self.m0_kg

    def from_dim_mass_kg(self, val_dim: float) -> float:
        return val_dim * self.m0_kg

    def to_dim_density(self, rho_kg_m3: float) -> float:
        return rho_kg_m3 / self.rho0_kg_m3

    def from_dim_density(self, rho_dim: float) -> float:
        return rho_dim * self.rho0_kg_m3

    # --- Time, Velocity, Acceleration ---
    def to_dim_time_s(self, t_s: float) -> float:
        return t_s / self.t0_s

    def from_dim_time_s(self, t_dim: float) -> float:
        return t_dim * self.t0_s

    def to_dim_vel_m_s(self, v_m_s: float) -> float:
        return v_m_s / self.v0_m_s

    def from_dim_vel_m_s(self, v_dim: float) -> float:
        return v_dim * self.v0_m_s

    def to_dim_accel_m_s2(self, a_m_s2: float) -> float:
        return a_m_s2 / self.a0_m_s2

    def from_dim_accel_m_s2(self, a_dim: float) -> float:
        return a_dim * self.a0_m_s2

    # --- Force, Stress, Viscosity, Energy ---
    def to_dim_force_n(self, f_n: float) -> float:
        return f_n / self.f0_n

    def from_dim_force_n(self, f_dim: float) -> float:
        return f_dim * self.f0_n

    def to_dim_stress_pa(self, s_pa: float) -> float:
        return s_pa / self.e0_pa

    def from_dim_stress_pa(self, s_dim: float) -> float:
        return s_dim * self.e0_pa

    def to_dim_stress_mpa(self, s_mpa: float) -> float:
        return (s_mpa * 1e6) / self.e0_pa

    def from_dim_stress_mpa(self, s_dim: float) -> float:
        return (s_dim * self.e0_pa) * 1e-6

    def to_dim_stress_gpa(self, s_gpa: float) -> float:
        return (s_gpa * 1e9) / self.e0_pa

    def from_dim_stress_gpa(self, s_dim: float) -> float:
        return (s_dim * self.e0_pa) * 1e-9

    def to_dim_viscosity(self, mu_pa_s: float) -> float:
        return mu_pa_s / self.mu0_pa_s

    def from_dim_viscosity(self, mu_dim: float) -> float:
        return mu_dim * self.mu0_pa_s

    def from_dim_energy_j(self, e_dim: float) -> float:
        return e_dim * self.energy0_j

    # --- Serialization (matches Rust UnitSystem JSON schema) ---
    def to_dict(self) -> dict[str, float]:
        return {
            "l0_m": self.l0_m,
            "rho0_kg_m3": self.rho0_kg_m3,
            "e0_pa": self.e0_pa,
            "m0_kg": self.m0_kg,
            "t0_s": self.t0_s,
            "f0_n": self.f0_n,
            "v0_m_s": self.v0_m_s,
            "a0_m_s2": self.a0_m_s2,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UnitSystem":
        return cls(
            l0_m=float(d["l0_m"]),
            rho0_kg_m3=float(d["rho0_kg_m3"]),
            e0_pa=float(d["e0_pa"]),
        )


def perm_m2_to_md(k_m2: float) -> float:
    return k_m2 / MILLIDARCY_TO_M2


def perm_md_to_m2(k_md: float) -> float:
    return k_md * MILLIDARCY_TO_M2


def perm_m2_to_darcy(k_m2: float) -> float:
    return k_m2 / DARCY_TO_M2


def perm_darcy_to_m2(k_darcy: float) -> float:
    return k_darcy * DARCY_TO_M2


def auto_softened_modulus(
    d50_m: float,
    rho_s: float = 2650.0,
    rho_f: float = 1000.0,
    g: float = GRAVITY_STANDARD_M_S2,
    target_overlap_ratio: float = 1e-3,
    poisson: float = 0.25,
    stack_height_diameters: float = 15.0,
) -> float:
    """Compute softened Young's modulus E_settle (Pa) so gravity overlap delta/d ~ target_overlap_ratio."""
    if d50_m <= 0.0 or target_overlap_ratio <= 0.0:
        raise ValueError("d50_m and target_overlap_ratio must be > 0")
    delta_rho = max(rho_s - rho_f, 1.0)
    weight_n = stack_height_diameters * (math.pi / 6.0) * (d50_m ** 3) * delta_rho * g
    delta = target_overlap_ratio * d50_m
    r_eff = 0.25 * d50_m
    e_eff = weight_n / ((4.0 / 3.0) * math.sqrt(r_eff) * (delta ** 1.5))
    return 2.0 * (1.0 - poisson ** 2) * e_eff


def ferguson_church_terminal_velocity(
    d_m: float,
    rho_s: float = 2650.0,
    rho_f: float = 1000.0,
    nu_m2_s: float = 1.004e-6,
    g: float = GRAVITY_STANDARD_M_S2,
    c1: float = 18.0,
    c2: float = 0.4,
) -> float:
    """Ferguson & Church (2004) explicit universal settling velocity (m/s).

    Defaults use smooth-sphere constants (C1=18.0, C2=0.4).
    For natural sand grains, use C1=18.0, C2=1.0 (or C1=20.0, C2=1.1 for angular grains).
    """
    if d_m <= 0.0:
        raise ValueError("d_m must be > 0")
    if rho_f <= 0.0:
        raise ValueError("rho_f must be > 0")
    submerged_r = (rho_s - rho_f) / rho_f
    if submerged_r <= 0.0:
        return 0.0
    num = submerged_r * g * (d_m ** 2)
    den = c1 * nu_m2_s + math.sqrt(0.75 * c2 * submerged_r * g * (d_m ** 3))
    return num / den
