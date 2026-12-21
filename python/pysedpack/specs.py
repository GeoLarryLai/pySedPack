"""Clean physical-unit specification dataclasses for pySedPack."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple


@dataclass(frozen=True)
class GrainSpec:
    """Specification for a sediment grain population in physical SI/geology units."""

    name: str
    fraction: float = 1.0
    d50_um: float = 250.0
    sorting_phi: float = 0.0
    shape: Literal["sphere", "ellipsoid", "platy", "angular", "polyhedron"] = "sphere"
    density_kg_m3: float = 2650.0
    youngs_gpa: float = 70.0
    poisson: float = 0.25
    friction: float = 0.5
    rolling_friction: float = 0.05
    restitution: float = 0.3
    ductile_mode: Literal["none", "contact", "bonded"] = "none"
    yield_mpa: Optional[float] = None
    n_faces: Optional[int] = None
    rounding_ratio: float = 0.02
    habit: Optional[str] = None
    aspect_ratio: Optional[float] = None
    zingg_ratios: Optional[Tuple[float, float]] = None
    roundness: Optional[str] = None
    deform_bend: bool = False
    deform_flatten: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.fraction <= 1.0):
            raise ValueError(f"fraction must be in (0, 1], got {self.fraction}")
        if self.d50_um <= 0.0:
            raise ValueError(f"d50_um must be > 0, got {self.d50_um}")
        if self.density_kg_m3 <= 0.0 or self.youngs_gpa <= 0.0:
            raise ValueError("density_kg_m3 and youngs_gpa must be > 0")
        if not (-1.0 < self.poisson < 0.5):
            raise ValueError(f"poisson must be in (-1, 0.5), got {self.poisson}")
        if not (0.0 < self.restitution <= 1.0):
            raise ValueError(f"restitution must be in (0, 1], got {self.restitution}")

    @classmethod
    def sphere(
        cls,
        name: str = "quartz",
        fraction: float = 1.0,
        d50_um: float = 250.0,
        sorting_phi: float = 0.0,
        density_kg_m3: float = 2650.0,
        youngs_gpa: float = 70.0,
        poisson: float = 0.25,
        friction: float = 0.5,
        rolling_friction: float = 0.05,
        restitution: float = 0.3,
    ) -> "GrainSpec":
        return cls(
            name=name,
            fraction=fraction,
            d50_um=d50_um,
            sorting_phi=sorting_phi,
            shape="sphere",
            density_kg_m3=density_kg_m3,
            youngs_gpa=youngs_gpa,
            poisson=poisson,
            friction=friction,
            rolling_friction=rolling_friction,
            restitution=restitution,
        )

    @classmethod
    def clump(
        cls,
        name: str = "quartz",
        fraction: float = 1.0,
        d50_um: float = 250.0,
        sorting_phi: float = 0.5,
        shape: Literal["ellipsoid", "platy", "angular"] = "angular",
        density_kg_m3: float = 2650.0,
        youngs_gpa: float = 70.0,
        friction: float = 0.5,
    ) -> "GrainSpec":
        return cls(
            name=name,
            fraction=fraction,
            d50_um=d50_um,
            sorting_phi=sorting_phi,
            shape=shape,
            density_kg_m3=density_kg_m3,
            youngs_gpa=youngs_gpa,
            friction=friction,
        )

    @classmethod
    def ductile_cluster(
        cls,
        name: str = "lithic",
        fraction: float = 0.25,
        d50_um: float = 250.0,
        density_kg_m3: float = 2550.0,
        youngs_gpa: float = 5.0,
        yield_mpa: float = 15.0,
        ductile_mode: Literal["bonded", "contact"] = "bonded",
    ) -> "GrainSpec":
        return cls(
            name=name,
            fraction=fraction,
            d50_um=d50_um,
            shape="angular",
            density_kg_m3=density_kg_m3,
            youngs_gpa=youngs_gpa,
            ductile_mode=ductile_mode,
            yield_mpa=yield_mpa,
        )

    @classmethod
    def polyhedron(
        cls,
        name: str = "qtz",
        fraction: float = 1.0,
        d50_um: float = 250.0,
        n_faces: int = 14,
        rounding_ratio: Optional[float] = None,
        density_kg_m3: float = 2650.0,
        youngs_gpa: float = 70.0,
        friction: float = 0.5,
        rolling_friction: float = 0.05,
        restitution: float = 0.3,
        sorting_phi: float = 0.0,
        habit: Optional[str] = None,
        aspect_ratio: Optional[float] = None,
        zingg_ratios: Optional[Tuple[float, float]] = None,
        roundness: Optional[str] = None,
        yield_mpa: Optional[float] = None,
        deform_bend: bool = False,
        deform_flatten: bool = False,
    ) -> "GrainSpec":
        """True convex sphero-polyhedron grain.

        habit: None / "clast_legacy" keeps the original Fibonacci clast; "angular" =
        irregular faceted quartz/feldspar clast; "blocky"; "subrounded"; "platy" =
        thin hexagonal mica plate (aspect_ratio = plate diameter / thickness, default 6).
        """
        if habit is None and roundness is not None:
            habit = roundness
        if rounding_ratio is None:
            # Powers roundness defaults (rounding radius / equivalent diameter).
            rr = {
                "subangular": 0.07, "sub_angular": 0.07,
                "subrounded": 0.14, "sub_rounded": 0.14,
                "rounded": 0.22,
                "well_rounded": 0.28, "wellrounded": 0.28, "well-rounded": 0.28,
            }.get(habit or "", 0.02)
        else:
            rr = float(rounding_ratio)
        if zingg_ratios is not None:
            zb, zc = float(zingg_ratios[0]), float(zingg_ratios[1])
            if not (0.0 < zc <= zb <= 1.0):
                raise ValueError(f"zingg_ratios must satisfy 0 < c/a <= b/a <= 1, got {zingg_ratios}")
            zingg_ratios = (zb, zc)
        return cls(
            name=name,
            fraction=fraction,
            d50_um=d50_um,
            sorting_phi=sorting_phi,
            shape="polyhedron",
            density_kg_m3=density_kg_m3,
            youngs_gpa=youngs_gpa,
            friction=friction,
            rolling_friction=rolling_friction,
            restitution=restitution,
            n_faces=n_faces,
            rounding_ratio=rr,
            habit=habit,
            aspect_ratio=aspect_ratio,
            zingg_ratios=zingg_ratios,
            roundness=habit if habit in ("angular", "subangular", "subrounded", "rounded", "well_rounded") else None,
            yield_mpa=yield_mpa,
            deform_bend=deform_bend,
            deform_flatten=deform_flatten,
        )

    @classmethod
    def mica_plate(
        cls,
        name: str = "mica",
        fraction: float = 0.15,
        d50_um: float = 250.0,
        aspect_ratio: float = 6.0,
        rounding_ratio: float = 0.02,
        density_kg_m3: float = 2850.0,
        youngs_gpa: float = 60.0,
        friction: float = 0.5,
        rolling_friction: float = 0.05,
        restitution: float = 0.3,
        sorting_phi: float = 0.0,
    ) -> "GrainSpec":
        """Thin hexagonal platy mica as a true polygonal plate (not a sphere clump)."""
        return cls.polyhedron(
            name=name, fraction=fraction, d50_um=d50_um, rounding_ratio=rounding_ratio,
            density_kg_m3=density_kg_m3, youngs_gpa=youngs_gpa, friction=friction,
            rolling_friction=rolling_friction, restitution=restitution,
            sorting_phi=sorting_phi, habit="platy", aspect_ratio=aspect_ratio,
        )




def water_viscosity_pa_s(temperature_c: float) -> float:
    """Liquid water dynamic viscosity (Pa*s), Vogel fit anchored to 1.002e-3 Pa*s at 20 C."""
    t_c = float(temperature_c)
    if abs(t_c - 20.0) < 1e-12:
        return 1.002e-3
    t_clamped = max(0.0, min(200.0, t_c))
    mu_raw = 2.414e-5 * (10.0 ** (247.8 / (t_clamped + 273.15 - 140.0)))
    mu_20 = 2.414e-5 * (10.0 ** (247.8 / (20.0 + 273.15 - 140.0)))
    return float(1.002e-3 * (mu_raw / mu_20))


def effective_yield_mpa(yield_mpa: float, temperature_c: float = 20.0) -> float:
    """Apply mild thermal softening to ductile yield stress when temperature_c != 20 C."""
    y = float(yield_mpa)
    t_c = float(temperature_c)
    if abs(t_c - 20.0) < 1e-12:
        return y
    return float(y * max(0.25, 1.0 - 0.002 * (t_c - 20.0)))


@dataclass(frozen=True)
class FluidSpec:
    """One-way coupled ambient fluid specification."""

    name: str = "water"
    density_kg_m3: float = 1000.0
    viscosity_pa_s: float = 1.002e-3
    flow: Literal["still", "uniform", "shear", "log_law"] = "still"
    velocity_m_s: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    drag_c1: float = 18.0
    drag_c2: float = 0.4
    hindered_exponent: float = 3.7
    enabled: bool = True
    # Display-only boundary-layer flow profile (does not change the physics).
    avg_velocity_mps: float = 0.0
    lateral_drag: str = "open"
    temperature_c: float = 20.0

    def __post_init__(self) -> None:
        if self.lateral_drag not in ("open", "banks", "walls"):
            raise ValueError("lateral_drag must be 'open', 'banks' or 'walls'")
        if self.avg_velocity_mps < 0.0:
            raise ValueError("avg_velocity_mps must be >= 0")

    @property
    def effective_viscosity_pa_s(self) -> float:
        if self.name == "water" and abs(self.temperature_c - 20.0) >= 1e-12 and abs(self.viscosity_pa_s - 1.002e-3) < 1e-9:
            return water_viscosity_pa_s(self.temperature_c)
        return self.viscosity_pa_s

    @property
    def kinematic_viscosity_m2_s(self) -> float:
        return self.effective_viscosity_pa_s / self.density_kg_m3

    @classmethod
    def vacuum(cls) -> "FluidSpec":
        return cls(name="vacuum", density_kg_m3=1e-12, viscosity_pa_s=0.0, enabled=False)

    @classmethod
    def air(
        cls,
        flow: Literal["still", "uniform", "shear", "log_law"] = "still",
        velocity_m_s: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> "FluidSpec":
        return cls(
            name="air",
            density_kg_m3=1.225,
            viscosity_pa_s=1.81e-5,
            flow=flow,
            velocity_m_s=velocity_m_s,
            enabled=True,
        )

    @classmethod
    def water(
        cls,
        flow: Literal["still", "uniform", "shear", "log_law"] = "still",
        velocity_m_s: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        drag_c1: float = 18.0,
        drag_c2: float = 0.4,
        temperature_c: float = 20.0,
    ) -> "FluidSpec":
        return cls(
            name="water",
            density_kg_m3=998.2,
            viscosity_pa_s=1.002e-3,
            flow=flow,
            velocity_m_s=velocity_m_s,
            drag_c1=drag_c1,
            drag_c2=drag_c2,
            enabled=True,
            temperature_c=temperature_c,
        )


@dataclass(frozen=True)
class Container:
    """Simulation domain container in physical units (mm)."""

    shape: Literal["box", "cylinder"] = "box"
    width_mm: float = 3.5
    depth_mm: float = 3.5
    height_mm: float = 6.0
    radius_mm: Optional[float] = None
    lateral: Literal["fixed", "periodic", "periodic_x", "open"] = "periodic"
    mode: Literal["3d", "2d"] = "3d"

    def __post_init__(self) -> None:
        if self.height_mm <= 0.0:
            raise ValueError("height_mm must be > 0")
        if self.shape == "box":
            if self.width_mm <= 0.0 or self.depth_mm <= 0.0:
                raise ValueError("width_mm and depth_mm must be > 0")
        elif self.shape == "cylinder":
            if self.radius_mm is None or self.radius_mm <= 0.0:
                raise ValueError("radius_mm must be > 0 for cylinder container")

    @classmethod
    def box(
        cls,
        width_mm: float = 3.5,
        depth_mm: float = 3.5,
        height_mm: float = 6.0,
        lateral: Literal["fixed", "periodic", "periodic_x", "open"] = "periodic",
        mode: Literal["3d", "2d"] = "3d",
    ) -> "Container":
        return cls(
            shape="box",
            width_mm=width_mm,
            depth_mm=depth_mm,
            height_mm=height_mm,
            lateral=lateral,
            mode=mode,
        )

    @classmethod
    def cylinder(
        cls,
        radius_mm: float = 2.0,
        height_mm: float = 6.0,
    ) -> "Container":
        return cls(
            shape="cylinder",
            width_mm=2.0 * radius_mm,
            depth_mm=2.0 * radius_mm,
            height_mm=height_mm,
            radius_mm=radius_mm,
            lateral="fixed",
            mode="3d",
        )

    def assert_permeability_allowed(self) -> None:
        """Guardrail: 2D disk packings have zero mathematical permeability."""
        if self.mode == "2d":
            raise ValueError(
                "3D permeability is mathematically undefined (always 0) in 2D z-locked mode. "
                "Use areal_void_fraction_2d() for 2D fabric analysis, or run a 3D packing "
                "with virtual thin-section slicing."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "shape": self.shape,
            "width_mm": self.width_mm,
            "depth_mm": self.depth_mm,
            "height_mm": self.height_mm,
            "radius_mm": self.radius_mm,
            "lateral": self.lateral,
            "mode": self.mode,
        }


@dataclass(frozen=True)
class DepositConfig:
    rain_velocity: Literal["ferguson_church", "zero"] = "ferguson_church"
    soften_settling: bool = True
    target_overlap_ratio: float = 1e-3
    max_soften_factor: Optional[float] = 1000.0
    distribution_mode: Literal["random", "fining_upward", "coarsening_upward", "layered"] = "random"
    release_mode: Literal["batch", "continuous"] = "batch"
    release_rate_per_s: Optional[float] = None

    def __post_init__(self) -> None:
        if self.distribution_mode not in ("random", "fining_upward", "coarsening_upward", "layered"):
            raise ValueError(f"Unsupported distribution_mode: {self.distribution_mode!r}")
        if self.release_mode not in ("batch", "continuous"):
            raise ValueError(f"Unsupported release_mode: {self.release_mode!r}")
        if self.release_rate_per_s is not None and self.release_rate_per_s <= 0.0:
            raise ValueError(f"release_rate_per_s must be > 0, got {self.release_rate_per_s}")
        if self.max_soften_factor is not None and self.max_soften_factor < 1.0:
            raise ValueError(f"max_soften_factor must be >= 1.0 or None, got {self.max_soften_factor}")


@dataclass(frozen=True)
class VibrationSpec:
    """Optional external vibration / shaking force for densification.

    Gravity settling is always the baseline default; vibration is an optional
    additional sinusoidal body acceleration a(t) = A * sin(2 * pi * f * t)
    that can be applied once after settling ("post_settling") or triggered
    intermittently during deposition ("intermittent") at a user-chosen
    occurrence frequency.
    """

    amplitude_g: float = 2.0
    frequency_hz: float = 60.0
    duration_s: Optional[float] = None
    n_cycles: int = 5
    axis: Literal["horizontal", "vertical", "3d", "shear_3d"] = "horizontal"
    mode: Literal["post_settling", "intermittent"] = "post_settling"
    every_steps: Optional[int] = None
    n_events: int = 3
    settle_steps: int = 4000
    vertical_ratio: Optional[float] = None
    vertical_frequency_hz: Optional[float] = None

    def __post_init__(self) -> None:
        if self.amplitude_g < 0.0:
            raise ValueError(f"amplitude_g must be >= 0, got {self.amplitude_g}")
        if self.frequency_hz <= 0.0:
            raise ValueError(f"frequency_hz must be > 0, got {self.frequency_hz}")
        if self.duration_s is not None and self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be > 0, got {self.duration_s}")
        if self.n_cycles < 1:
            raise ValueError(f"n_cycles must be >= 1, got {self.n_cycles}")
        if self.axis not in ("horizontal", "vertical", "3d", "shear_3d"):
            raise ValueError(f"axis must be 'horizontal', 'vertical', '3d', or 'shear_3d', got {self.axis!r}")
        if self.vertical_ratio is not None and self.vertical_ratio < 0.0:
            raise ValueError(f"vertical_ratio must be >= 0, got {self.vertical_ratio}")
        if self.vertical_frequency_hz is not None and self.vertical_frequency_hz <= 0.0:
            raise ValueError(f"vertical_frequency_hz must be > 0, got {self.vertical_frequency_hz}")
        if self.mode not in ("post_settling", "intermittent"):
            raise ValueError(f"mode must be 'post_settling' or 'intermittent', got {self.mode!r}")
        if self.every_steps is not None and self.every_steps < 1:
            raise ValueError(f"every_steps must be >= 1, got {self.every_steps}")
        if self.n_events < 1:
            raise ValueError(f"n_events must be >= 1, got {self.n_events}")
        if self.settle_steps < 0:
            raise ValueError(f"settle_steps must be >= 0, got {self.settle_steps}")

    @property
    def effective_vertical_ratio(self) -> float:
        """Vertical shaking amplitude / horizontal amplitude.

        Default 0.25 for dominant horizontal shear with a slight vertical component
        (axis "horizontal" or "shear_3d"); 0 for "3d"; unused for "vertical".
        """
        if self.vertical_ratio is not None:
            return float(self.vertical_ratio)
        return 0.25 if self.axis in ("horizontal", "shear_3d") else 0.0


@dataclass(frozen=True)
class CompactionSchedule:
    target_stress_mpa: Optional[float] = 50.0
    platen_angle_deg: float = 0.0
    mode: Literal["confined", "unconfined"] = "confined"
    max_inertial_number: float = 1e-3
    strain_rate_s_inv: Optional[float] = None
    ramp_steps: int = 200


@dataclass(frozen=True)
class FrameSummary:
    """Compact per-frame scalar summary (f64) stored in .sedpack frame headers."""

    step: int
    time: float
    n_active: int
    kinetic_energy: float
    mean_stress_zz: float = 0.0
    porosity: float = float("nan")
    platen_z: float = float("nan")
    max_overlap_ratio: float = 0.0

    def to_dict(self) -> dict[str, float | int | None]:
        def _clean(v: float) -> float | None:
            fv = float(v)
            return fv if math.isfinite(fv) else None

        return {
            "step": int(self.step),
            "time": _clean(self.time),
            "n_active": int(self.n_active),
            "kinetic_energy": _clean(self.kinetic_energy),
            "mean_stress_zz": _clean(self.mean_stress_zz),
            "porosity": _clean(self.porosity),
            "platen_z": _clean(self.platen_z),
            "max_overlap_ratio": _clean(self.max_overlap_ratio),
        }

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "FrameSummary":
        def _f(key: str, default: float = float("nan")) -> float:
            val = d.get(key, default)
            return float("nan") if val is None else float(val)

        return cls(
            step=int(d["step"]),
            time=_f("time", 0.0),
            n_active=int(d["n_active"]),
            kinetic_energy=_f("kinetic_energy", 0.0),
            mean_stress_zz=_f("mean_stress_zz", 0.0),
            porosity=_f("porosity", float("nan")),
            platen_z=_f("platen_z", float("nan")),
            max_overlap_ratio=_f("max_overlap_ratio", 0.0),
        )


@dataclass(frozen=True)
class PoropermResult:
    porosity: float
    igv: float
    specific_surface_area_inv_m: float
    k_kozeny_carman_md: float
    k_berg_md: Optional[float] = None
    k_rumpf_gupte_md: Optional[float] = None
    k_pnm_xyz_md: Optional[Tuple[float, float, float]] = None
    extra: dict[str, float] = field(default_factory=dict)
