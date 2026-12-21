"""High-level Simulation controller bridging physical SI/geology units to Rust _core.Engine."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Sequence

import numpy as np

from .clumps import build_clump_template, make_ductile_lithic_clump
from .poroperm import areal_void_fraction_2d, estimate_poroperm
from .snapshot import SedpackReader, SedpackWriter, StaticHeader
from .specs import (
    effective_yield_mpa,
    CompactionSchedule,
    Container,
    DepositConfig,
    FluidSpec,
    FrameSummary,
    GrainSpec,
    PoropermResult,
    VibrationSpec,
)
from .units import (
    GRAVITY_STANDARD_M_S2,
    UnitSystem,
    auto_softened_modulus,
    ferguson_church_terminal_velocity,
)
from .viz import export_vtp as _export_vtp
from .viz import plot_virtual_thin_section as _plot_thin_section

try:
    from . import _core
except ImportError:  # pragma: no cover - pure-Python mode before maturin build
    _core = None  # type: ignore[assignment]


def gpu_info() -> Optional[dict]:
    """Return hardware GPU adapter details if available, else None."""
    if _core is None:
        return None
    info = _core.probe_gpu_adapter()
    if info is None:
        return None
    name, backend, device_type, is_hardware = info
    return {
        "name": name,
        "backend": backend,
        "device_type": device_type,
        "is_hardware": is_hardware,
    }


def polyhedra_geometry_m(eng: Any, l0_m: float) -> dict[str, Any]:
    """Read true-polyhedron world geometry from a `_core.Engine`, converted to metres."""
    centers, quats, rounding, eqr, mats, verts, offsets = eng.polyhedra_geometry()
    return {
        "centers_m": np.asarray(centers, dtype=np.float64).reshape(-1, 3) * l0_m,
        "quats": np.asarray(quats, dtype=np.float64).reshape(-1, 4),
        "rounding_m": np.asarray(rounding, dtype=np.float64) * l0_m,
        "eq_radii_m": np.asarray(eqr, dtype=np.float64) * l0_m,
        "mat_ids": np.asarray(mats, dtype=np.int64),
        "vertices_m": np.asarray(verts, dtype=np.float64).reshape(-1, 3) * l0_m,
        "offsets": np.asarray(offsets, dtype=np.int64),
    }


@dataclass
class SimulationRun:
    """Result handle returned by Simulation.run()."""

    units: UnitSystem
    container: Container
    precision: str
    step: int
    time_s: float
    positions_m: np.ndarray
    velocities_m_s: np.ndarray
    radii_m: np.ndarray
    summary: FrameSummary
    mat_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint16))
    backend: str = "cpu"
    active_backend: str = "cpu"
    bond_stats: tuple[int, int, int, int] = (0, 0, 0, 0)
    n_polyhedra: int = 0
    metrics: Optional[dict[str, Any]] = None
    compaction_history: list[dict[str, float]] = field(default_factory=list)
    snapshot_path: Optional[Path] = None
    advisory: Optional[str] = None
    polyhedra: Optional[dict[str, Any]] = None
    grain_names: tuple[str, ...] = ()
    frames: list[dict[str, Any]] = field(default_factory=list)
    bent_plates: Optional[dict[str, Any]] = None
    deformation_metrics: Optional[dict[str, float]] = None

    def polyhedra_geometry(self) -> Optional[dict[str, Any]]:
        """Final world-space true-polyhedron geometry (metres), or None if no polyhedra."""
        return self.polyhedra

    def open_snapshots(self) -> SedpackReader:
        if self.snapshot_path is None:
            raise ValueError("No snapshot_path was recorded for this run")
        return SedpackReader(self.snapshot_path)

    def bulk_porosity(self, z_min_frac: float = 0.15, z_max_frac: float = 0.75) -> float:
        """Estimate bulk porosity in an interior slab [z_min, z_max] of the settled bed (3D)."""
        if self.container.mode == "2d":
            raise ValueError("bulk_porosity() is for 3D packs; use areal_void_fraction_2d() in 2D mode")
        if self.positions_m.size == 0 and self.polyhedra is not None and len(self.polyhedra.get("eq_radii_m", [])) > 0:
            z = np.asarray(self.polyhedra["centers_m"], dtype=np.float64)[:, 2]
            r = np.asarray(self.polyhedra["eq_radii_m"], dtype=np.float64)
            verts = np.asarray(self.polyhedra["vertices_m"], dtype=np.float64).reshape(-1, 3)
            offs = np.asarray(self.polyhedra["offsets"], dtype=np.int64)
            rr = np.asarray(self.polyhedra.get("rounding_m", np.zeros(len(r))), dtype=np.float64)
            tops = np.array([verts[offs[i]:offs[i + 1], 2].max() + rr[i] for i in range(len(r))])
            z_top = float(np.percentile(tops, 95))
        else:
            z = self.positions_m[:, 2]
            r = self.radii_m
            z_top = float(np.percentile(z + r, 95))
        if z_top <= 0.0:
            return 1.0
        z0 = z_min_frac * z_top
        z1 = z_max_frac * z_top
        if z1 <= z0:
            return 1.0
        v_solid = 0.0
        for zi, ri in zip(z, r):
            lo = max(float(zi - ri), z0) - float(zi)
            hi = min(float(zi + ri), z1) - float(zi)
            if hi > lo:
                v_solid += math.pi * ((ri * ri * hi - (hi ** 3) / 3.0) - (ri * ri * lo - (lo ** 3) / 3.0))
        if self.container.shape == "box":
            area = (self.container.width_mm * 1e-3) * (self.container.depth_mm * 1e-3)
        else:
            assert self.container.radius_mm is not None
            area = math.pi * ((self.container.radius_mm * 1e-3) ** 2)
        v_slab = area * (z1 - z0)
        return max(0.0, min(1.0, 1.0 - v_solid / v_slab))

    def areal_void_fraction_2d(self) -> float:
        """Compute 2D areal void fraction (valid in 2D z-locked mode)."""
        return areal_void_fraction_2d(
            self.positions_m,
            self.radii_m,
            width_m=self.container.width_mm * 1e-3,
            height_m=self.container.height_mm * 1e-3,
        )

    def poroperm(
        self,
        voxel_size_m: Optional[float] = None,
        d50_m: Optional[float] = None,
        sorting_phi: float = 0.0,
        use_pnm: bool = False,
    ) -> PoropermResult:
        """Compute 3D voxelized porosity, specific surface area, and permeability."""
        return estimate_poroperm(
            self.positions_m,
            self.radii_m,
            self.container,
            voxel_size_m=voxel_size_m,
            d50_m=d50_m,
            sorting_phi=sorting_phi,
            use_pnm=use_pnm,
        )

    def plot_thin_section(self, **kwargs: Any) -> Any:
        """Render an analytical 3D-slice virtual blue-epoxy thin section."""
        return _plot_thin_section(
            self.positions_m,
            self.radii_m,
            mat_ids=self.mat_ids if self.mat_ids.size == self.radii_m.size else None,
            **kwargs,
        )

    def export_vtp(self, path: str | Path) -> Path:
        """Export final grain positions/radii/velocities/mat_ids to VTK PolyData (.vtp)."""
        return _export_vtp(
            path,
            self.positions_m,
            self.radii_m,
            velocities_m_s=self.velocities_m_s,
            mat_ids=self.mat_ids if self.mat_ids.size == self.radii_m.size else None,
        )


class Simulation:
    """Phase 1 Simulation controller (wgpu GPU default-ON with automatic Rayon CPU fallback)."""

    def __init__(
        self,
        grains: Sequence[GrainSpec],
        container: Container,
        fluid: Optional[FluidSpec] = None,
        n_grains: int = 200,
        backend: Literal["auto", "gpu", "cpu"] = "auto",
        precision: Literal["f32", "f64"] = "f32",
        seed: int = 42,
        gravity_m_s2: float = GRAVITY_STANDARD_M_S2,
    ) -> None:
        if not grains:
            raise ValueError("grains must contain at least one GrainSpec")
        if precision not in ("f32", "f64"):
            raise ValueError(f"precision must be 'f32' or 'f64', got {precision!r}")
        if backend not in ("auto", "gpu", "cpu"):
            raise ValueError(f"backend must be 'auto', 'gpu', or 'cpu', got {backend!r}")
        if _core is None:
            raise RuntimeError("pysedpack._core Rust extension is not built. Run maturin develop --release.")

        self.grains = list(grains)
        self.container = container
        self.fluid = fluid if fluid is not None else FluidSpec.vacuum()
        self.n_grains = int(n_grains)
        self.backend = backend
        self.precision = precision
        self.seed = int(seed)
        self.gravity_m_s2 = float(gravity_m_s2)

        g0 = self.grains[0]
        self.units = UnitSystem.from_geology(
            d50_um=g0.d50_um,
            rho_kg_m3=g0.density_kg_m3,
            youngs_gpa=g0.youngs_gpa,
        )

    def _dim_stress_mpa(self, units: UnitSystem, s_mpa: float, soften_settling: bool) -> float:
        """Dimensionless stress in the same convention as the material modulus.

        With softened settling the modulus is stored relative to the reference grain's
        real modulus (not E0), so strengths must use that reference too; the stiffness
        ramp then scales both stiffness and strength together.
        """
        if not soften_settling:
            return units.to_dim_stress_mpa(s_mpa)
        return (s_mpa * 1e6) / (self.grains[0].youngs_gpa * 1e9)

    def _build_engine(
        self,
        soften_settling: bool,
        target_overlap_ratio: float,
        max_soften_factor: Optional[float] = 1000.0,
    ) -> tuple[Any, UnitSystem]:
        g0 = self.grains[0]
        if soften_settling:
            e_real_pa = g0.youngs_gpa * 1e9
            e_ref_pa = auto_softened_modulus(
                d50_m=g0.d50_um * 1e-6,
                rho_s=g0.density_kg_m3,
                rho_f=self.fluid.density_kg_m3 if self.fluid.enabled else 0.0,
                g=self.gravity_m_s2,
                target_overlap_ratio=target_overlap_ratio,
                poisson=g0.poisson,
            )
            if max_soften_factor is not None and max_soften_factor > 0.0:
                e_ref_pa = max(e_ref_pa, e_real_pa / float(max_soften_factor))
            e_ref_pa = min(e_ref_pa, e_real_pa)
            units = UnitSystem(l0_m=g0.d50_um * 1e-6, rho0_kg_m3=g0.density_kg_m3, e0_pa=e_ref_pa)
        else:
            units = self.units

        w_dim = units.to_dim_length_mm(self.container.width_mm)
        d_dim = units.to_dim_length_mm(self.container.depth_mm)
        h_dim = units.to_dim_length_mm(self.container.height_mm)
        g_dim = units.to_dim_accel_m_s2(self.gravity_m_s2)

        eng = _core.Engine(
            l0_m=units.l0_m,
            rho0_kg_m3=units.rho0_kg_m3,
            e0_pa=units.e0_pa,
            width=w_dim,
            depth=(h_dim if self.container.mode == "2d" else d_dim),
            height=(d_dim if self.container.mode == "2d" else h_dim),
            lateral=self.container.lateral,
            z_locked_2d=(self.container.mode == "2d"),
            gravity=(0.0, -g_dim, 0.0) if self.container.mode == "2d" else (0.0, 0.0, -g_dim),
            precision=self.precision,
            lattice_k=0,
            base_cell=1.0,
            skin=0.25,
            backend=self.backend,
        )
        if self.container.shape == "cylinder" and self.container.radius_mm is not None:
            if not hasattr(eng, "set_cylinder_container"):
                raise RuntimeError("This pysedpack build lacks cylinder container support; rebuild with maturin.")
            r_cyl_dim = units.to_dim_length_mm(float(self.container.radius_mm))
            eng.set_cylinder_container(r_cyl_dim, h_dim, r_cyl_dim, r_cyl_dim)

        for idx, g in enumerate(self.grains):
            e_g = units.to_dim_stress_gpa(g.youngs_gpa) if not soften_settling else (g.youngs_gpa / g0.youngs_gpa)
            eng.add_material(
                e_g,
                g.poisson,
                g.friction,
                g.rolling_friction,
                g.restitution,
                units.to_dim_density(g.density_kg_m3),
            )
            if g.ductile_mode in ("contact", "bonded") or g.deform_bend or g.deform_flatten:
                y_mpa = g.yield_mpa if (g.yield_mpa is not None and g.yield_mpa > 0.0) else 10.0
                y_eff = effective_yield_mpa(y_mpa, self.fluid.temperature_c)
                # Bend-only uses a stiffer contact limit (3x yield) so bending hinges dominate;
                # Flatten or Both ON uses full contact plasticity (and 0.6x for Both ON combined softening)
                # Both ON uses the same contact plasticity as Bend-only; the softer 0.85x/0.55
                # setting made Both ON diverge to NaN at compaction start (and run ~100x slower).
                eng.set_material_plastic(idx, self._dim_stress_mpa(units, y_eff, soften_settling), 0.5)

        if self.fluid.enabled:
            vx, vy, vz = self.fluid.velocity_m_s
            v_dim = (units.to_dim_vel_m_s(vx), units.to_dim_vel_m_s(vy), units.to_dim_vel_m_s(vz))
            rho_dim = units.to_dim_density(self.fluid.density_kg_m3)
            mu_dim = units.to_dim_viscosity(self.fluid.effective_viscosity_pa_s)
            if self.fluid.flow == "still":
                eng.set_fluid(
                    True,
                    rho_dim,
                    mu_dim,
                    v_dim,
                    self.fluid.drag_c1,
                    self.fluid.drag_c2,
                    self.fluid.hindered_exponent,
                )
            else:
                speed_xy = math.hypot(v_dim[0], v_dim[1])
                dir_xy = (v_dim[0] / speed_xy, v_dim[1] / speed_xy) if speed_xy > 0 else (1.0, 0.0)
                eng.set_fluid_profile(
                    True,
                    rho_dim,
                    mu_dim,
                    self.fluid.flow,
                    v_dim,
                    (v_dim[0] / max(h_dim, 1.0), v_dim[1] / max(h_dim, 1.0)),
                    0.0,
                    max(speed_xy * 0.1, 1e-4),
                    0.05,
                    dir_xy,
                    "ferguson_church",
                    True,
                )

        return eng, units

    def run(
        self,
        deposit: Optional[DepositConfig] = None,
        compact: Optional[CompactionSchedule] = None,
        n_steps: int = 4000,
        snapshot_path: Optional[str | Path] = None,
        snapshot_every: int = 500,
        record_every: Optional[int] = None,
        compaction_steps: Optional[int] = None,
        vibrate: Optional[VibrationSpec] = None,
    ) -> SimulationRun:
        """Run rain deposition (spheres or MSC clumps) and optional mechanical compaction.

        record_every: if set, store a visualization frame (polyhedron geometry in metres,
        stage, time, platen height, stress) every this many steps in `run.frames`.
        """
        dep = deposit if deposit is not None else DepositConfig()
        eng, units = self._build_engine(dep.soften_settling, dep.target_overlap_ratio, dep.max_soften_factor)

        rng = np.random.default_rng(self.seed)
        w_dim = units.to_dim_length_mm(self.container.width_mm)
        is_2d = self.container.mode == "2d"
        # z-locked 2D: y is vertical (engine depth), z is the locked out-of-plane axis (engine height).
        d_dim = units.to_dim_length_mm(self.container.height_mm if is_2d else self.container.depth_mm)
        h_dim = units.to_dim_length_mm(self.container.depth_mm if is_2d else self.container.height_mm)

        fracs = np.array([g.fraction for g in self.grains], dtype=np.float64)
        fracs /= fracs.sum()
        mat_choices = rng.choice(len(self.grains), size=self.n_grains, p=fracs)

        r_max = max(
            0.5 * units.to_dim_length_um(g.d50_um * (2.0 if g.sorting_phi > 0.0 else 1.0))
            for g in self.grains
        )
        # Draw each grain's diameter up front so the rain lattice can use the largest
        # actual grain (well-sorted sigma_phi > 0 stays within the 0.45-2.0 d50 clip).
        # With sorting_phi == 0 for every population the original conservative bound is kept.
        pre_mid = rng.choice(len(self.grains), size=self.n_grains, p=fracs)
        pre_d_um: list[float] = []
        for mid_i in pre_mid:
            gg = self.grains[int(mid_i)]
            if gg.sorting_phi > 0.0:
                dd = float(gg.d50_um * (2.0 ** (-rng.normal(0.0, gg.sorting_phi))))
                dd = float(np.clip(dd, 0.45 * gg.d50_um, 2.0 * gg.d50_um))
            else:
                dd = gg.d50_um
            pre_d_um.append(dd)
        if any(g.sorting_phi > 0.0 for g in self.grains) and pre_d_um:
            r_max = 0.5 * units.to_dim_length_um(max(pre_d_um))
        has_polyhedra = any(g.shape == "polyhedron" for g in self.grains)
        has_bonded = any(g.ductile_mode == "bonded" for g in self.grains)
        has_clumps = any(
            g.shape in ("ellipsoid", "platy", "angular") or g.ductile_mode == "bonded" for g in self.grains
        )
        spacing = (2.6 if has_clumps else 2.15) * r_max
        if has_clumps:
            # Use each clump template's bounding sphere so randomly oriented clumps never overlap at t=0.
            bound = r_max
            for g in self.grains:
                if g.ductile_mode == "bonded" and g.shape not in ("ellipsoid", "platy", "angular"):
                    tpl = make_ductile_lithic_clump(equiv_diameter_m=2.0 * g.d50_um * 1e-6, seed=self.seed)
                    offs = np.asarray(tpl.local_offsets_m, dtype=np.float64).reshape(-1, 3)
                    subs = np.asarray(tpl.sub_radii_m, dtype=np.float64)
                    bound = max(bound, float(np.max(np.linalg.norm(offs, axis=1) + subs)) / units.l0_m)
                if g.shape in ("ellipsoid", "platy", "angular"):
                    for sd in range(8):
                        tpl = build_clump_template(
                            g.shape,
                            equiv_diameter_m=(2.0 if g.sorting_phi > 0.0 else 1.0) * g.d50_um * 1e-6,
                            seed=self.seed + sd,
                        )
                        offs = np.asarray(tpl.local_offsets_m, dtype=np.float64).reshape(-1, 3)
                        subs = np.asarray(tpl.sub_radii_m, dtype=np.float64)
                        bound = max(bound, float(np.max(np.linalg.norm(offs, axis=1) + subs)) / units.l0_m)
                    offs = np.asarray(tpl.local_offsets_m, dtype=np.float64).reshape(-1, 3)
                    subs = np.asarray(tpl.sub_radii_m, dtype=np.float64)
                    bound = max(bound, float(np.max(np.linalg.norm(offs, axis=1) + subs)) / units.l0_m)
            spacing = max(spacing, 2.1 * bound)
        if w_dim < 2.0 * r_max + spacing or d_dim < 2.0 * r_max + spacing:
            raise ValueError("Container width/depth is too small for the specified grain diameter")
        nx = int(math.floor((w_dim - 2.0 * r_max) / spacing))
        ny = int(math.floor((d_dim - 2.0 * r_max) / spacing))
        n_rows = 1 if is_2d else ny
        n_layers_max = int(math.floor(((d_dim if is_2d else h_dim) - 2.2 * r_max) / spacing)) + 1
        max_capacity = nx * n_rows * max(n_layers_max, 0)
        dx = (w_dim - 2.0 * r_max) / max(nx, 1)
        dy = (d_dim - 2.0 * r_max) / max(ny, 1)
        rain_slot_override = None
        if self.n_grains > max_capacity and any(g.sorting_phi > 0.0 for g in self.grains) and not is_2d:
            # Well-sorted but right-skewed sizes: a uniform lattice sized for the single largest
            # grain can be too small. Fall back to a jittered lattice sized for the 90th-percentile
            # grain, then assign the largest grains to the lowest layers and relax any initial
            # overlaps apart before the run starts.
            r_plan = 0.5 * units.to_dim_length_um(float(np.percentile(pre_d_um, 90.0)))
            sp2 = 2.15 * r_plan
            nx2 = int(math.floor((w_dim - 2.0 * r_plan) / sp2))
            ny2 = int(math.floor((d_dim - 2.0 * r_plan) / sp2))
            lay2 = int(math.floor((h_dim - 2.2 * r_plan) / sp2)) + 1
            if nx2 >= 1 and ny2 >= 1 and nx2 * ny2 * max(lay2, 0) >= self.n_grains:
                r_max, spacing, nx, ny, n_rows = r_plan, sp2, nx2, ny2, ny2
                n_layers_max = lay2
                dx = (w_dim - 2.0 * r_max) / max(nx, 1)
                dy = (d_dim - 2.0 * r_max) / max(ny, 1)
                per_layer = nx * ny
                order = np.argsort(-np.asarray(pre_d_um))  # largest first -> lowest layers
                rain_slot_override = np.empty(self.n_grains, dtype=int)
                for slot, gi in enumerate(order):
                    rain_slot_override[int(gi)] = slot
                max_capacity = nx * ny * max(lay2, 0)

        if self.n_grains > max_capacity:
            raise ValueError(
                f"n_grains={self.n_grains} exceeds non-overlapping rain capacity {max_capacity} for container"
            )
        cyl_slots = None
        if self.container.shape == "cylinder" and self.container.radius_mm is not None and not is_2d:
            # Square rain lattice clipped to the circular core plug: keep only nodes whose
            # grain (bounding radius r_max) fits inside the cylinder wall.
            r_cyl_d = units.to_dim_length_mm(float(self.container.radius_mm))
            nodes = []
            for iy_ in range(ny):
                for ix_ in range(nx):
                    xx = r_max + (ix_ + 0.5) * dx
                    yy = r_max + (iy_ + 0.5) * dy
                    if math.hypot(xx - r_cyl_d, yy - r_cyl_d) <= r_cyl_d - r_max:
                        nodes.append((xx, yy))
            lay_c = int(math.floor((h_dim - 2.2 * r_max) / spacing)) + 1
            if nodes and len(nodes) * max(lay_c, 0) >= self.n_grains:
                cyl_slots = nodes
                n_layers_max = lay_c
            else:
                raise ValueError(
                    f"n_grains={self.n_grains} exceeds non-overlapping rain capacity "
                    f"{len(nodes) * max(lay_c, 0)} inside the cylinder"
                )

        if dep.distribution_mode != "random":
            if dep.distribution_mode == "fining_upward":
                order = np.argsort(-np.asarray(pre_d_um), kind="stable")
            elif dep.distribution_mode == "coarsening_upward":
                order = np.argsort(np.asarray(pre_d_um), kind="stable")
            elif dep.distribution_mode == "layered":
                order = np.argsort(np.asarray(pre_mid), kind="stable")
            else:
                order = np.arange(self.n_grains)
            rain_slot_override = np.empty(self.n_grains, dtype=int)
            for slot, gi in enumerate(order):
                rain_slot_override[int(gi)] = slot

        radii_dim: list[float] = []
        mat_ids: list[int] = []
        poly_habits: list[str] = []
        poly_grains: list[int] = []
        mat_choices = pre_mid
        for idx in range(self.n_grains):
            mid = int(mat_choices[idx])
            g = self.grains[mid]
            d_um = pre_d_um[idx]
            d_m = d_um * 1e-6
            r_dim = 0.5 * units.to_dim_length_um(d_um)
            slot_idx = int(rain_slot_override[idx]) if rain_slot_override is not None else idx
            if cyl_slots is not None:
                per_c = len(cyl_slots)
                layer_c = slot_idx // per_c
                x, y = cyl_slots[slot_idx % per_c]
                jx = float(rng.uniform(-0.1, 0.1)) * max(dx - 2.0 * r_max, 0.0)
                jy = float(rng.uniform(-0.1, 0.1)) * max(dy - 2.0 * r_max, 0.0)
                x += jx
                y += jy
                z = r_max * 1.1 + layer_c * spacing + float(rng.uniform(0.0, 0.1 * r_max))
                z = min(z, h_dim - r_dim * 1.05)
            else:
                layer = slot_idx // (nx * n_rows)
                rem = slot_idx % (nx * n_rows)
                ix = rem % nx
                iy = rem // nx
                jx = float(rng.uniform(-0.15, 0.15)) * max(dx - 2.0 * r_max, 0.0)
                jy = float(rng.uniform(-0.15, 0.15)) * max(dy - 2.0 * r_max, 0.0)
                x = r_max + (ix + 0.5) * dx + jx
                y = r_max + (iy + 0.5) * dy + jy
                z = r_max * 1.1 + layer * spacing + float(rng.uniform(0.0, 0.1 * r_max))
                z = min(z, (d_dim if is_2d else h_dim) - r_dim * 1.05)
                if is_2d:
                    y, z = z, 0.5 * h_dim

            vz_dim = 0.0
            vy_dim = 0.0
            if dep.rain_velocity == "ferguson_church" and self.fluid.enabled:
                w_term = ferguson_church_terminal_velocity(
                    d_m=d_m,
                    rho_s=g.density_kg_m3,
                    rho_f=self.fluid.density_kg_m3,
                    nu_m2_s=self.fluid.kinematic_viscosity_m2_s,
                    g=self.gravity_m_s2,
                    c1=self.fluid.drag_c1,
                    c2=self.fluid.drag_c2,
                )
                v_rain = -units.to_dim_vel_m_s(w_term)
                if is_2d:
                    vy_dim = v_rain
                else:
                    vz_dim = v_rain

            if g.shape == "polyhedron":
                n_v = g.n_faces if g.n_faces is not None else 12
                if g.habit in ("subangular", "sub_angular", "subrounded", "sub_rounded", "rounded",
                               "well_rounded", "wellrounded", "well-rounded") and (g.n_faces is None or g.n_faces < 24):
                    # Smooth Powers clasts need many small facets (32-48) to look water-worn.
                    n_v = 0
                habit = g.habit
                if habit is None and g.aspect_ratio is not None and g.aspect_ratio >= 3.0:
                    habit = "platy"
                if habit is None or habit in ("clast_legacy", "fibonacci"):
                    eng.add_polyhedron_clast(
                        eq_radius=r_dim,
                        rounding_fraction=g.rounding_ratio,
                        n_vertices=n_v,
                        seed=int(self.seed + idx),
                        pos=(x, y, z),
                        mat_id=mid,
                    )
                    poly_habits.append(habit or "clast_legacy")
                else:
                    q = rng.normal(size=4)
                    q /= float(np.linalg.norm(q))
                    ar = g.aspect_ratio if g.aspect_ratio is not None else (6.0 if habit == "platy" else 1.3)
                    eng.add_polyhedron_habit(
                        habit=habit,
                        eq_radius=r_dim,
                        aspect_ratio=float(ar),
                        rounding_fraction=g.rounding_ratio,
                        n_faces=n_v,
                        seed=int(self.seed + idx),
                        pos=(x, y, z),
                        mat_id=mid,
                        quat=tuple(float(v) for v in q),
                        vel=(0.0, vy_dim, vz_dim),
                        zingg=tuple(g.zingg_ratios) if g.zingg_ratios is not None else None,
                    )
                    poly_habits.append(habit)
                poly_grains.append(mid)
                radii_dim.append(r_dim)
                mat_ids.append(mid)
            elif g.ductile_mode == "bonded":
                tpl = (
                    build_clump_template(g.shape, equiv_diameter_m=d_m, seed=self.seed + idx)
                    if g.shape in ("ellipsoid", "platy", "angular")
                    else make_ductile_lithic_clump(equiv_diameter_m=d_m, seed=self.seed + idx)
                )
                offsets_dim = (tpl.local_offsets_m / units.l0_m).tolist()
                sub_r_dim = (tpl.sub_radii_m / units.l0_m).tolist()
                sub_ids = []
                for off, sr in zip(offsets_dim, sub_r_dim):
                    sid = eng.add_sphere(
                        (x + off[0], y + off[1], z + off[2]),
                        (0.0, vy_dim, vz_dim),
                        sr,
                        mid,
                        True,
                    )
                    sub_ids.append(sid)
                    radii_dim.append(sr)
                    mat_ids.append(mid)
                yield_dim = self._dim_stress_mpa(units, g.yield_mpa, dep.soften_settling) if (g.yield_mpa and g.yield_mpa > 0.0) else 0.05
                # Bond stiffness per unit area uses the same dimensionless modulus as the
                # material itself (softened during settling), so bonds stay stable at the
                # settling time step and stiffen together with contacts during the ramp.
                e_mat_dim = (
                    units.to_dim_stress_gpa(g.youngs_gpa)
                    if not dep.soften_settling
                    else g.youngs_gpa / self.grains[0].youngs_gpa
                )
                kn_dim = max(e_mat_dim / max(r_dim, 1e-12), 1e-6)
                eng.add_bonded_cluster(
                    sphere_indices=sub_ids,
                    cluster_id=int(idx),
                    normal_stiffness=kn_dim,
                    shear_stiffness=0.5 * kn_dim,
                    radius_multiplier=0.85,
                    tensile_strength=2.0 * yield_dim,
                    shear_strength=2.0 * yield_dim,
                    yield_moment_stress=yield_dim,
                    damping_ratio=0.15,
                    breakable=False,
                    max_dist_factor=1.35,
                )
            elif g.shape in ("ellipsoid", "platy", "angular"):
                tpl = build_clump_template(g.shape, equiv_diameter_m=d_m, seed=self.seed + idx)
                offsets_dim = (tpl.local_offsets_m / units.l0_m).tolist()
                sub_r_dim = (tpl.sub_radii_m / units.l0_m).tolist()
                # Random unit quaternion orientation
                q = rng.normal(size=4)
                q /= float(np.linalg.norm(q))
                eng.add_clump(
                    (x, y, z),
                    (0.0, vy_dim, vz_dim),
                    (float(q[0]), float(q[1]), float(q[2]), float(q[3])),
                    offsets_dim,
                    sub_r_dim,
                    mid,
                    True,
                )
                radii_dim.extend(sub_r_dim)
                mat_ids.extend([mid] * len(sub_r_dim))
            else:
                eng.add_sphere((x, y, z), (0.0, vy_dim, vz_dim), r_dim, mid, True)
                radii_dim.append(r_dim)
                mat_ids.append(mid)

        crit_dt = eng.critical_dt()
        if not math.isfinite(crit_dt) or crit_dt <= 0.0:
            raise ValueError(f"Invalid critical_dt={crit_dt}")
        dt = 0.15 * crit_dt
        snap_path = Path(snapshot_path) if snapshot_path is not None else None
        writer: Optional[SedpackWriter] = None
        if snap_path is not None:
            header = StaticHeader(
                version=1,
                precision=self.precision,
                units=units,
                n_particles=len(radii_dim),
                radii=radii_dim,
                mat_ids=mat_ids,
                container=self.container.to_dict(),
            )
            writer = SedpackWriter(snap_path, header)

        compaction_history: list[dict[str, float]] = []
        recorded_frames: list[dict[str, Any]] = []
        # Shaking acceleration currently applied, in g: (x, z). Zero outside vibration bursts.
        vib_accel_g = [0.0, 0.0]

        def _record(stage: str) -> None:
            if record_every is None:
                return
            fr: dict[str, Any] = {
                "stage": stage,
                "step": int(eng.step()),
                "time_s": units.from_dim_time_s(float(eng.time())),
            }
            if int(eng.n_polyhedra()) > 0:
                geo = polyhedra_geometry_m(eng, units.l0_m)
                geo["habits"] = list(poly_habits)
                fr["polyhedra"] = geo
            fr["positions_m"] = np.asarray(eng.positions_abs(), dtype=np.float64).reshape(-1, 3) * units.l0_m
            fr["radii_m"] = np.asarray(eng.radii(), dtype=np.float64) * units.l0_m
            fr["mat_ids"] = np.asarray(eng.mat_ids(), dtype=np.int64)
            if hasattr(eng, "contact_stress_tensor"):
                txx, tyy, tzz, txz, tyz, txy = eng.contact_stress_tensor()
                fr["stress_x_mpa"] = float(units.from_dim_stress_mpa(txx))
                fr["stress_y_mpa"] = float(units.from_dim_stress_mpa(tyy))
                fr["stress_z_mpa"] = float(units.from_dim_stress_mpa(tzz))
                fr["shear_xz_mpa"] = float(units.from_dim_stress_mpa(txz))
                fr["shear_yz_mpa"] = float(units.from_dim_stress_mpa(tyz))
                fr["shear_xy_mpa"] = float(units.from_dim_stress_mpa(txy))
            fr["accel_x_g"] = float(vib_accel_g[0])
            fr["accel_z_g"] = float(vib_accel_g[1])
            status = eng.platen_status()
            if status is not None:
                fr["platen_z_m"] = float(status[0]) * units.l0_m
                fr["stress_mpa"] = float(units.from_dim_stress_mpa(status[2]))
            else:
                fr["platen_z_m"] = None
                fr["stress_mpa"] = 0.0
            recorded_frames.append(fr)

        g_dim = units.to_dim_accel_m_s2(self.gravity_m_s2)
        g_base = (0.0, -g_dim, 0.0) if is_2d else (0.0, 0.0, -g_dim)

        def _append_snapshot() -> None:
            if writer is not None:
                s_dict = json.loads(eng.summary_json())
                writer.append_frame(
                    FrameSummary.from_dict(s_dict),
                    np.asarray(eng.positions_abs(), dtype=np.float32),
                    np.asarray(eng.velocities(), dtype=np.float32),
                    np.frombuffer(eng.active(), dtype=np.uint8),
                )

        def _run_vibration_burst(vib: VibrationSpec, record_stage: str = "vibration") -> None:
            nonlocal vib_accel_g
            dt_s = max(units.from_dim_time_s(dt), 1e-12)
            burst_s = vib.duration_s if vib.duration_s is not None else (vib.n_cycles / vib.frequency_hz)
            burst_steps = max(1, int(round(burst_s / dt_s)))
            # Smoothly update sinusoidal acceleration (~24 samples per oscillation period)
            steps_per_period = max(1, int(round((1.0 / vib.frequency_hz) / dt_s)))
            sub_chunk = max(1, steps_per_period // 24)
            amp_dim = units.to_dim_accel_m_s2(vib.amplitude_g * self.gravity_m_s2)
            omega = 2.0 * math.pi * vib.frequency_hz
            v_done = 0
            since_rec = 0
            since_snap = 0
            try:
                while v_done < burst_steps:
                    step_c = min(sub_chunk, burst_steps - v_done)
                    if record_every is not None:
                        step_c = min(step_c, max(1, record_every - since_rec))
                    t_mid = (v_done + 0.5 * step_c) * dt_s
                    s1 = math.sin(omega * t_mid)
                    s2 = math.sin(2.0 * omega * t_mid)
                    rv = vib.effective_vertical_ratio
                    fz = vib.vertical_frequency_hz if vib.vertical_frequency_hz is not None else vib.frequency_hz
                    sz = math.sin(2.0 * math.pi * fz * t_mid)
                    if vib.axis in ("horizontal", "shear_3d"):
                        # Dominant horizontal shear plus a slight vertical component.
                        ax = amp_dim * s1
                        ay = 0.0
                        az = 0.0 if is_2d else (rv * amp_dim * sz)
                        if is_2d:
                            ay = rv * amp_dim * sz
                    elif vib.axis == "vertical":
                        ax = 0.0
                        ay = (amp_dim * s1) if is_2d else 0.0
                        az = 0.0 if is_2d else (amp_dim * s1)
                    else:  # "3d"
                        ax = 0.7 * amp_dim * s1
                        ay = 0.7 * amp_dim * s2
                        az = 0.0 if is_2d else (0.7 * amp_dim * s1)
                    g0 = self.gravity_m_s2 if self.gravity_m_s2 > 0 else 9.81
                    vib_accel_g = [units.from_dim_accel_m_s2(ax) / g0, units.from_dim_accel_m_s2(az) / g0]
                    eng.set_gravity(g_base[0] + ax, g_base[1] + ay, g_base[2] + az)
                    eng.step_n(step_c, dt)
                    v_done += step_c
                    since_rec += step_c
                    since_snap += step_c
                    if record_every is not None and since_rec >= record_every:
                        _record(record_stage)
                        since_rec = 0
                    if writer is not None and since_snap >= snapshot_every:
                        _append_snapshot()
                        since_snap = 0
                if record_every is not None and since_rec > 0:
                    _record(record_stage)
            finally:
                vib_accel_g = [0.0, 0.0]
                eng.set_gravity(g_base[0], g_base[1], g_base[2])

        def _run_quiet_steps(total: int, stage_name: str) -> None:
            q_done = 0
            while q_done < total:
                chunk = min(snapshot_every, total - q_done) if writer is not None else (total - q_done)
                if record_every is not None:
                    chunk = min(chunk, record_every)
                eng.step_n(chunk, dt)
                q_done += chunk
                _record(stage_name)
                _append_snapshot()

        try:
            # Stage 1: Natural gravity deposition & settling (always the baseline)
            _record("settling")
            if vibrate is not None and vibrate.mode == "intermittent":
                if vibrate.every_steps is not None:
                    trigger_steps = list(range(vibrate.every_steps, n_steps + 1, vibrate.every_steps))
                else:
                    if vibrate.n_events == 1:
                        trigger_steps = [int(round(0.65 * n_steps))]
                    else:
                        t_lo = int(round(0.35 * n_steps))
                        t_hi = int(round(0.85 * n_steps))
                        trigger_steps = [
                            int(round(t_lo + k * (t_hi - t_lo) / (vibrate.n_events - 1)))
                            for k in range(vibrate.n_events)
                        ]
                trigger_idx = 0
                done = 0
                while done < n_steps:
                    next_trig = trigger_steps[trigger_idx] if trigger_idx < len(trigger_steps) else n_steps
                    chunk = min(snapshot_every, n_steps - done) if writer is not None else (n_steps - done)
                    if record_every is not None:
                        chunk = min(chunk, record_every)
                    if done < next_trig:
                        chunk = min(chunk, next_trig - done)
                    eng.step_n(chunk, dt)
                    done += chunk
                    _record("settling")
                    _append_snapshot()
                    if trigger_idx < len(trigger_steps) and done >= trigger_steps[trigger_idx]:
                        _run_vibration_burst(vibrate, record_stage="vibration")
                        trigger_idx += 1
                if vibrate.settle_steps > 0:
                    _run_quiet_steps(vibrate.settle_steps, "vibration")
            else:
                _run_quiet_steps(n_steps, "settling")
                # Optional post-settling vibration densification
                if vibrate is not None and vibrate.mode == "post_settling":
                    _run_vibration_burst(vibrate, record_stage="vibration")
                    if vibrate.settle_steps > 0:
                        _run_quiet_steps(vibrate.settle_steps, "vibration")

            # Optional mechanical compaction
            if compact is not None:
                # Smooth stiffness ramp if settling was softened
                eff_stiff_scale = 1.0
                if dep.soften_settling and compact.ramp_steps > 0:
                    g0 = self.grains[0]
                    # Ramp all the way to the real modulus (dt already shrinks as 1/sqrt(scale)).
                    target_scale = max(units.to_dim_stress_gpa(g0.youngs_gpa), 1.0)
                    if target_scale > 1.0:
                        ramp_dt = 0.15 * eng.critical_dt() / math.sqrt(target_scale)
                        eng.ramp_stiffness(target_scale, max(compact.ramp_steps, 200), ramp_dt, 0.40)
                        dt = 0.15 * eng.critical_dt()
                        eff_stiff_scale = target_scale

                pos_cur = np.asarray(eng.positions_abs(), dtype=np.float64)
                rad_cur = np.asarray(eng.radii(), dtype=np.float64)
                z_top = float(np.max(pos_cur[:, 1 if is_2d else 2] + rad_cur)) if pos_cur.size > 0 else d_dim
                if int(eng.n_polyhedra()) > 0:
                    # Include true polyhedra (world vertices + rounding_radius) when placing the top platen.
                    _, _, pr, _, _, pv, poffs = eng.polyhedra_geometry()
                    pv = np.asarray(pv, dtype=np.float64).reshape(-1, 3)
                    pr = np.asarray(pr, dtype=np.float64)
                    poffs = np.asarray(poffs, dtype=np.int64)
                    if pv.size > 0:
                        ax_v = 1 if is_2d else 2
                        p_top = max(
                            float(np.max(pv[poffs[i]:poffs[i + 1], ax_v]) + pr[i])
                            for i in range(len(pr))
                            if poffs[i + 1] > poffs[i]
                        )
                        z_top = p_top if pos_cur.size == 0 else max(z_top, p_top)
                area_dim = w_dim * (h_dim if is_2d else d_dim) / math.cos(math.radians(compact.platen_angle_deg))
                angle_rad = math.radians(compact.platen_angle_deg)
                if is_2d:
                    normal = (-math.sin(angle_rad), -math.cos(angle_rad), 0.0)
                    point = (0.5 * w_dim, z_top, 0.5 * h_dim)
                else:
                    normal = (-math.sin(angle_rad), 0.0, -math.cos(angle_rad))
                    point = (0.5 * w_dim, 0.5 * d_dim, z_top)

                if compact.strain_rate_s_inv is None and compact.target_stress_mpa is not None:
                    target_dim = units.to_dim_stress_mpa(compact.target_stress_mpa)
                    eng.set_compaction_platen(
                        normal=normal,
                        point=point,
                        area=area_dim,
                        mode="stress_servo",
                        target_stress=target_dim,
                        gain=0.05 * math.sqrt(eff_stiff_scale),
                        max_vel=0.05 * math.sqrt(eff_stiff_scale),
                        max_inertial_number=compact.max_inertial_number,
                    )
                else:
                    sr = compact.strain_rate_s_inv if compact.strain_rate_s_inv is not None else 0.01
                    eng.set_compaction_platen(
                        normal=normal,
                        point=point,
                        area=area_dim,
                        mode="strain_rate",
                        strain_rate=sr * units.t0_s,
                        max_inertial_number=compact.max_inertial_number,
                    )

                # Compaction needs far more steps than the stiffness ramp; scale with grain count.
                # Quasi-static platen motion is slow for small bonded sub-spheres; allow enough steps.
                comp_steps = max(20 * compact.ramp_steps, 1000 * len(eng.radii()), 150000)
                if compaction_steps is not None:
                    comp_steps = int(compaction_steps)
                sample_every = max(comp_steps // 10, 1)
                c_done = 0
                while c_done < comp_steps:
                    chunk = min(sample_every, comp_steps - c_done)
                    if record_every is not None:
                        chunk = min(chunk, record_every)
                    eng.step_n(chunk, dt)
                    c_done += chunk
                    _record("compaction")
                    s_dict = json.loads(eng.summary_json())
                    status = eng.platen_status()
                    stress_mpa = units.from_dim_stress_mpa(status[2]) if status is not None else 0.0
                    compaction_history.append(
                        {
                            "step": float(eng.step()),
                            "porosity": float(s_dict["porosity"]),
                            "stress_mpa": float(stress_mpa),
                            "inertial_number": float(status[3]) if status is not None else 0.0,
                        }
                    )
                    if writer is not None:
                        writer.append_frame(
                            FrameSummary.from_dict(s_dict),
                            np.asarray(eng.positions_abs(), dtype=np.float32),
                            np.asarray(eng.velocities(), dtype=np.float32),
                            np.frombuffer(eng.active(), dtype=np.uint8),
                        )
        finally:
            if writer is not None:
                writer.finish()

        ductile_ids = [i for i, g in enumerate(self.grains) if g.ductile_mode != "none"]
        metrics_raw = json.loads(eng.compute_metrics_json(ductile_ids, None))
        # Convert stress metrics to MPa for convenience while preserving dimensionless tensor
        metrics_raw["sigma_vv_mpa"] = units.from_dim_stress_mpa(metrics_raw["sigma_zz"])
        metrics_raw["sigma_hh_mpa"] = units.from_dim_stress_mpa(metrics_raw["sigma_hh"])

        summary = FrameSummary.from_dict(json.loads(eng.summary_json()))
        pos_m = np.asarray(eng.positions_abs(), dtype=np.float64) * units.l0_m
        vel_m_s = np.asarray(eng.velocities(), dtype=np.float64) * units.v0_m_s
        rad_m = np.asarray(eng.radii(), dtype=np.float64) * units.l0_m
        mat_arr = np.asarray(eng.mat_ids(), dtype=np.uint16)
        advisory = eng.precision_advisory(max(summary.max_overlap_ratio, dep.target_overlap_ratio))
        poly_geom = None
        if int(eng.n_polyhedra()) > 0:
            poly_geom = polyhedra_geometry_m(eng, units.l0_m)
            poly_geom["habits"] = list(poly_habits)

        return SimulationRun(
            units=units,
            container=self.container,
            precision=self.precision,
            step=int(eng.step()),
            time_s=units.from_dim_time_s(float(eng.time())),
            positions_m=pos_m,
            velocities_m_s=vel_m_s,
            radii_m=rad_m,
            summary=summary,
            mat_ids=mat_arr,
            backend=str(eng.backend()),
            active_backend=str(eng.active_backend()),
            bond_stats=tuple(int(x) for x in eng.bond_stats()),
            n_polyhedra=int(eng.n_polyhedra()),
            metrics=metrics_raw,
            compaction_history=compaction_history,
            snapshot_path=snap_path,
            advisory=advisory,
            polyhedra=poly_geom,
            grain_names=tuple(g.name for g in self.grains),
            frames=recorded_frames,
        )
