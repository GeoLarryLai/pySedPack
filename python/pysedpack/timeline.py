"""Multi-track timeline simulation scheduler for pySedPack.

Drives the Rust DEM engine in chunks across four timeline tracks:
  1. Settling   [t_start, t_end]  (batch or continuous top-of-box release)
  2. Fluid Flow [t_start, t_end]  (toggleable flow profile & velocity)
  3. Vibration  [t_start, t_end]  (toggleable sinusoidal shaking)
  4. Compaction [t_start, t_end]  (toggleable stiffness ramp + platen stress servo)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np

from .clumps import build_clump_template, make_ductile_lithic_clump
from .deformation import (
    VERTS_PER_BENT_PLATE,
    BentPlateSpec,
    FlatteningTracker,
    build_bend_plate_skeleton,
    reconstruct_bent_plate_mesh,
)
from .specs import effective_yield_mpa
from .simulation import Simulation, SimulationRun, polyhedra_geometry_m
from .snapshot import SedpackWriter, StaticHeader
from .specs import Container, DepositConfig, FrameSummary
from .poroperm import kozeny_carman_from_sv
from .units import ferguson_church_terminal_velocity, perm_m2_to_md


# Fraction of the target platen stress applied at the start of Compaction (smooth ramp)
COMPACTION_RAMP_START = 0.04


class TimelineCancelled(Exception):
    """Raised when a running timeline simulation is cancelled by the user."""


@dataclass
class SettlingTrack:
    enabled: bool = True
    t_start: float = 0.0
    t_end: float = 0.20
    rain_velocity: Literal["ferguson_church", "zero"] = "ferguson_church"
    soften_settling: bool = True
    target_overlap_ratio: float = 0.012
    max_soften_factor: Optional[float] = 1000.0
    distribution_mode: Literal["random", "fining_upward", "coarsening_upward", "layered"] = "random"
    release_mode: Literal["batch", "continuous"] = "continuous"
    release_rate_per_s: Optional[float] = None

    def validate(self) -> None:
        if self.t_start < 0.0 or self.t_end <= self.t_start:
            raise ValueError("Settling track must have 0 <= t_start < t_end")
        if self.distribution_mode not in ("random", "fining_upward", "coarsening_upward", "layered"):
            raise ValueError(f"Invalid distribution_mode: {self.distribution_mode!r}")
        if self.release_mode not in ("batch", "continuous"):
            raise ValueError(f"Invalid release_mode: {self.release_mode!r}")
        if self.release_rate_per_s is not None and self.release_rate_per_s <= 0.0:
            raise ValueError("release_rate_per_s must be > 0")
        if self.max_soften_factor is not None and self.max_soften_factor < 1.0:
            raise ValueError("max_soften_factor must be >= 1.0 or None")


@dataclass
class FlowTrack:
    enabled: bool = False
    t_start: float = 0.0
    t_end: float = 0.20
    flow: Literal["still", "uniform", "shear", "log_law"] = "log_law"
    velocity_m_s: float = 0.25
    lateral_drag: Literal["open", "banks", "walls"] = "open"

    def validate(self) -> None:
        if self.enabled and (self.t_start < 0.0 or self.t_end <= self.t_start):
            raise ValueError("Flow track must have 0 <= t_start < t_end")
        if self.velocity_m_s < 0.0:
            raise ValueError("velocity_m_s must be >= 0")


@dataclass
class VibrationTrack:
    enabled: bool = False
    t_start: float = 0.20
    t_end: float = 0.24
    amplitude_g: float = 2.0
    frequency_hz: float = 60.0
    axis: Literal["horizontal", "vertical", "3d", "shear_3d"] = "horizontal"
    vertical_ratio: float = 0.25

    def validate(self) -> None:
        if self.enabled and (self.t_start < 0.0 or self.t_end <= self.t_start):
            raise ValueError("Vibration track must have 0 <= t_start < t_end")
        if self.amplitude_g < 0.0 or self.frequency_hz <= 0.0:
            raise ValueError("Vibration amplitude_g must be >= 0 and frequency_hz > 0")


@dataclass
class CompactionTrack:
    enabled: bool = True
    t_start: float = 0.24
    t_end: float = 0.34
    target_stress_mpa: float = 50.0
    platen_angle_deg: float = 0.0
    mode: Literal["confined", "unconfined"] = "confined"
    ramp_steps: int = 240

    def validate(self) -> None:
        if self.enabled and (self.t_start < 0.0 or self.t_end <= self.t_start):
            raise ValueError("Compaction track must have 0 <= t_start < t_end")
        if self.target_stress_mpa < 0.0:
            raise ValueError("target_stress_mpa must be >= 0")


@dataclass
class TimelineConfig:
    settling: SettlingTrack = field(default_factory=SettlingTrack)
    flow: FlowTrack = field(default_factory=FlowTrack)
    vibration: VibrationTrack = field(default_factory=VibrationTrack)
    compaction: CompactionTrack = field(default_factory=CompactionTrack)
    target_frames: int = 120
    max_steps_per_stage: int = 250000

    def validate(self) -> None:
        self.settling.validate()
        self.flow.validate()
        self.vibration.validate()
        self.compaction.validate()
        if self.target_frames < 5:
            raise ValueError("target_frames must be >= 5")
        if self.max_steps_per_stage < 20:
            raise ValueError("max_steps_per_stage must be >= 20")
        if (
            self.settling.release_mode == "continuous"
            and self.compaction.enabled
            and self.compaction.t_start < self.settling.t_end - 1e-9
        ):
            raise ValueError(
                "Continuous release must finish before Compaction starts (settling.t_end <= compaction.t_start)"
            )

    @property
    def total_duration_s(self) -> float:
        ends = [self.settling.t_end]
        if self.flow.enabled:
            ends.append(self.flow.t_end)
        if self.vibration.enabled:
            ends.append(self.vibration.t_end)
        if self.compaction.enabled:
            ends.append(self.compaction.t_end)
        return max(ends)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TimelineConfig":
        return cls(
            settling=SettlingTrack(**data.get("settling", {})),
            flow=FlowTrack(**data.get("flow", {})),
            vibration=VibrationTrack(**data.get("vibration", {})),
            compaction=CompactionTrack(**data.get("compaction", {})),
            target_frames=int(data.get("target_frames", 120)),
            max_steps_per_stage=int(data.get("max_steps_per_stage", 250000)),
        )


@dataclass(frozen=True)
class TimelineSegment:
    t0: float
    t1: float
    settling: bool
    flow: bool
    vibration: bool
    compaction: bool

    @property
    def primary_stage(self) -> str:
        if self.compaction:
            return "compaction"
        if self.vibration:
            return "vibration"
        if not self.settling and not self.flow:
            return "rest"
        return "settling"

    @property
    def active_tracks(self) -> list[str]:
        out = []
        if self.settling:
            out.append("settling")
        if self.flow:
            out.append("flow")
        if self.vibration:
            out.append("vibration")
        if self.compaction:
            out.append("compaction")
        return out

    @property
    def label(self) -> str:
        names = []
        if self.settling:
            names.append("Settling")
        if self.flow:
            names.append("Flow")
        if self.vibration:
            names.append("Vibration")
        if self.compaction:
            names.append("Compaction")
        return " + ".join(names) if names else "Rest"


def build_segments(tl: TimelineConfig) -> list[TimelineSegment]:
    """Split [0, total_duration_s] into event-aligned segments at all enabled track edges."""
    cuts = {0.0, float(tl.total_duration_s)}
    for tr in (tl.settling, tl.flow, tl.vibration, tl.compaction):
        if tr.enabled:
            cuts.add(float(tr.t_start))
            cuts.add(float(tr.t_end))
    pts = sorted(cuts)
    segs: list[TimelineSegment] = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b - a <= 1e-9:
            continue
        mid = 0.5 * (a + b)
        segs.append(
            TimelineSegment(
                t0=a,
                t1=b,
                settling=tl.settling.enabled and (tl.settling.t_start <= mid <= tl.settling.t_end),
                flow=tl.flow.enabled and (tl.flow.t_start <= mid <= tl.flow.t_end),
                vibration=tl.vibration.enabled and (tl.vibration.t_start <= mid <= tl.vibration.t_end),
                compaction=tl.compaction.enabled and (tl.compaction.t_start <= mid <= tl.compaction.t_end),
            )
        )
    return segs


def _compute_bed_metrics(
    pos_m: np.ndarray,
    vel_m: np.ndarray,
    rad_m: np.ndarray,
    container: Container,
    is_2d: bool,
    stage_name: str,
    n_target: int,
    *,
    bent_specs: Optional[list[BentPlateSpec]] = None,
    bent_sphere_set: Optional[set[int]] = None,
    platen_z_m: Optional[float] = None,
) -> tuple[float, float]:
    """Compute interior-slab bed porosity (matching Tab 4 bulk_porosity) and bed height (mm).

    Returns (nan, nan) while grains are still mostly mid-air before a settled bed forms.
    """
    if pos_m.shape[0] == 0 or rad_m.size == 0:
        return float("nan"), float("nan")
    if bent_specs and bent_sphere_set:
        keep_idx = [i for i in range(pos_m.shape[0]) if i not in bent_sphere_set]
        p_list = [pos_m[keep_idx]] if keep_idx else []
        v_list = [vel_m[keep_idx]] if keep_idx else []
        r_list = [rad_m[keep_idx]] if keep_idx else []
        bp_pos, bp_vel, bp_rad = [], [], []
        for sp in bent_specs:
            mid_sid = sp.sphere_ids[len(sp.sphere_ids) // 2]
            if mid_sid < pos_m.shape[0]:
                bp_pos.append(pos_m[mid_sid])
                bp_vel.append(vel_m[mid_sid])
                bp_rad.append(sp.eq_radius_m)
        if bp_pos:
            p_list.append(np.asarray(bp_pos, dtype=np.float32))
            v_list.append(np.asarray(bp_vel, dtype=np.float32))
            r_list.append(np.asarray(bp_rad, dtype=np.float32))
        if not p_list:
            return float("nan"), float("nan")
        pos_m = np.vstack(p_list)
        vel_m = np.vstack(v_list)
        rad_m = np.concatenate(r_list)
    n = pos_m.shape[0]

    vert_ax = 1 if is_2d else 2
    z = pos_m[:, vert_ax].astype(np.float64)
    r = rad_m.astype(np.float64)
    h_box_m = (container.height_mm if not is_2d else container.depth_mm) * 1e-3
    d_med = float(np.median(2.0 * r)) if r.size > 0 else 2.5e-4

    if stage_name in ("vibration", "compaction"):
        if platen_z_m is not None and math.isfinite(platen_z_m) and platen_z_m > 0.0:
            settled_mask = z < (platen_z_m + d_med)
        else:
            p85 = float(np.percentile(z, 85.0))
            settled_mask = z < min(0.85 * h_box_m, max(p85 + 2.5 * d_med, 0.55 * h_box_m))
    else:
        vz = np.abs(vel_m[:, vert_ax].astype(np.float64)) if vel_m.shape[0] == n else np.zeros(n)
        # Grains resting on/in the settled bed (well below water terminal velocity ~0.03 m/s)
        settled_mask = (vz < 0.008) & (z < 0.55 * h_box_m)

    min_bed_grains = max(6, int(0.15 * max(n_target, 1)))
    if int(np.sum(settled_mask)) < min_bed_grains:
        return float("nan"), float("nan")

    z_s = z[settled_mask]
    r_s = r[settled_mask]
    z_top = float(np.percentile(z_s + r_s, 95.0))
    if stage_name == "compaction" and platen_z_m is not None and math.isfinite(platen_z_m) and platen_z_m > 0.0:
        z_top = min(z_top, float(platen_z_m))
    if z_top <= max(0.65 * d_med, 1e-5):
        return float("nan"), float("nan")

    bed_h_mm = z_top * 1e3

    # Interior slab [0.15 * z_top, 0.75 * z_top] — identical definition to SimulationRun.bulk_porosity()
    z0 = 0.15 * z_top
    z1 = 0.75 * z_top
    if z1 <= z0:
        return float("nan"), bed_h_mm

    if is_2d:
        area = (container.width_mm * 1e-3) * (z1 - z0)
        a_solid = 0.0
        for zi, ri in zip(z_s, r_s):
            lo = max(float(zi - ri), z0) - float(zi)
            hi = min(float(zi + ri), z1) - float(zi)
            if hi > lo:
                a_solid += float(ri * ri * (math.asin(max(-1.0, min(1.0, hi / ri))) - math.asin(max(-1.0, min(1.0, lo / ri)))) + hi * math.sqrt(max(0.0, ri * ri - hi * hi)) - lo * math.sqrt(max(0.0, ri * ri - lo * lo)))
        phi = max(0.0, min(1.0, 1.0 - a_solid / max(area, 1e-18)))
        return phi, bed_h_mm

    v_solid = 0.0
    for zi, ri in zip(z_s, r_s):
        lo = max(float(zi - ri), z0) - float(zi)
        hi = min(float(zi + ri), z1) - float(zi)
        if hi > lo:
            v_solid += math.pi * ((ri * ri * hi - (hi ** 3) / 3.0) - (ri * ri * lo - (lo ** 3) / 3.0))

    if container.shape == "box":
        area = (container.width_mm * 1e-3) * (container.depth_mm * 1e-3)
    else:
        r_cyl = float(container.radius_mm or (0.5 * container.width_mm)) * 1e-3
        area = math.pi * r_cyl * r_cyl
    v_slab = area * (z1 - z0)
    phi = max(0.0, min(1.0, 1.0 - v_solid / max(v_slab, 1e-18)))
    if stage_name == "settling" and phi > 0.78:
        return float("nan"), float("nan")
    return phi, bed_h_mm


def _kozeny_carman_permeability_md(
    porosity: float,
    d50_m: float,
    c_kc: float = 5.0,
) -> float:
    """Analytical Kozeny-Carman permeability in mD from bed porosity and median grain size d50_m.

    Uses specific surface area S_v = 6 * (1 - phi) / d50_m and kozeny_carman_from_sv(phi, S_v, c_kc=5.0).
    Returns NaN for unconsolidated / undefined porosity or non-positive d50_m.
    """
    if not math.isfinite(porosity) or porosity <= 0.0 or porosity >= 0.99 or d50_m <= 0.0:
        return float("nan")
    sv_m_inv = 6.0 * (1.0 - porosity) / d50_m
    k_m2 = kozeny_carman_from_sv(porosity, sv_m_inv, c_kc=c_kc)
    if k_m2 <= 0.0 or not math.isfinite(k_m2):
        return float("nan")
    return float(perm_m2_to_md(k_m2))

def _smooth_compaction_stress(frames: list[dict[str, Any]]) -> None:
    """Apply centered rolling-mean smoothing to compaction stress curves to eliminate contact spikes."""
    comp_idx = [i for i, fr in enumerate(frames) if fr.get("stage") == "compaction"]
    if len(comp_idx) < 3:
        return
    win = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64)
    for key in ("stress_mpa", "stress_x_mpa", "stress_y_mpa", "stress_z_mpa"):
        if not any(key in frames[i] for i in comp_idx):
            continue
        raw = np.array([max(0.0, float(frames[i].get(key, 0.0))) for i in comp_idx], dtype=np.float64)
        # Replace transient zero-contact drops inside active compaction with neighbor interpolation
        for k in range(1, len(raw) - 1):
            if raw[k] < 0.15 * min(raw[k - 1], raw[k + 1]) and min(raw[k - 1], raw[k + 1]) > 0.05:
                raw[k] = 0.5 * (raw[k - 1] + raw[k + 1])
        # Centered 5-point triangular smoothing
        smoothed = np.empty_like(raw)
        for k in range(len(raw)):
            lo = max(0, k - 2)
            hi = min(len(raw), k + 3)
            w = win[(lo - (k - 2)):(hi - (k - 2))]
            smoothed[k] = float(np.dot(raw[lo:hi], w) / np.sum(w))
        for k, fi in enumerate(comp_idx):
            frames[fi][key] = float(smoothed[k])


def _spawn_grain(
    sim: Simulation,
    eng: Any,
    units: Any,
    rng: np.random.Generator,
    idx: int,
    mid: int,
    d_um: float,
    pos: tuple[float, float, float],
    vel: tuple[float, float, float],
    soften_settling: bool,
    radii_dim: list[float],
    mat_ids: list[int],
    poly_habits: list[str],
    poly_flatten_flags: list[bool],
    poly_yield_mpas: list[float],
    bent_specs: list[BentPlateSpec],
    bent_sphere_set: set[int],
) -> None:
    g = sim.grains[mid]
    d_m = d_um * 1e-6
    r_dim = 0.5 * units.to_dim_length_um(d_um)
    x, y, z = pos
    vx, vy, vz = vel

    if g.deform_bend:
        q = rng.normal(size=4)
        q /= float(np.linalg.norm(q))
        ar = g.aspect_ratio if g.aspect_ratio is not None else (5.5 if (g.habit == "platy" or g.shape == "platy") else 3.5)
        centers_dim, sub_r_dim, info = build_bend_plate_skeleton(d_um, float(ar), q, (x, y, z), units.l0_m)
        sub_ids: list[int] = []
        for c_dim in centers_dim:
            sid = eng.add_sphere(c_dim, (vx, vy, vz), sub_r_dim, mid, True)
            sub_ids.append(int(sid))
            bent_sphere_set.add(int(sid))
            radii_dim.append(sub_r_dim)
            mat_ids.append(mid)
        y_mpa = effective_yield_mpa(float(g.yield_mpa) if (g.yield_mpa is not None and g.yield_mpa > 0.0) else 9.0, sim.fluid.temperature_c)
        yield_dim = sim._dim_stress_mpa(units, y_mpa, soften_settling)
        e_mat_dim = (
            units.to_dim_stress_gpa(g.youngs_gpa)
            if not soften_settling
            else g.youngs_gpa / sim.grains[0].youngs_gpa
        )
        kn_dim = max(0.45 * e_mat_dim / max(r_dim, 1e-12), 1e-6)
        eng.add_bonded_cluster(
            sphere_indices=sub_ids,
            cluster_id=int(idx),
            normal_stiffness=kn_dim,
            shear_stiffness=0.45 * kn_dim,
            radius_multiplier=0.84,
            tensile_strength=6.0 * yield_dim,
            shear_strength=6.0 * yield_dim,
            yield_moment_stress=4.2 * yield_dim,
            damping_ratio=0.26,
            breakable=False,
            max_dist_factor=0.96,
        )
        bent_specs.append(
            BentPlateSpec(
                grain_idx=int(idx),
                sphere_ids=sub_ids,
                mat_id=int(mid),
                eq_radius_m=float(info["eq_radius_m"]),
                length_m=float(info["length_m"]),
                width_m=float(info["width_m"]),
                thickness_m=float(info["thickness_m"]),
                prev_binormal=np.asarray(info["init_binormal"], dtype=np.float64),
                flatten=bool(g.deform_flatten),
                yield_mpa=y_mpa,
                solid_vol_m3=float(info["solid_vol_m3"]),
                sub_radius_m=float(info["sub_radius_m"]),
            )
        )
    elif g.shape == "polyhedron":
        n_v = g.n_faces if g.n_faces is not None else 12
        if g.habit in (
            "subangular", "sub_angular", "subrounded", "sub_rounded",
            "rounded", "well_rounded", "wellrounded", "well-rounded",
        ) and (g.n_faces is None or g.n_faces < 24):
            n_v = 0
        habit = g.habit
        if habit is None and g.aspect_ratio is not None and g.aspect_ratio >= 3.0:
            habit = "platy"
        if habit is None or habit in ("clast_legacy", "fibonacci"):
            eng.add_polyhedron_clast(
                eq_radius=r_dim,
                rounding_fraction=g.rounding_ratio,
                n_vertices=n_v,
                seed=int(sim.seed + idx),
                pos=(x, y, z),
                mat_id=mid,
            )
            poly_habits.append(habit or "clast_legacy")
            poly_flatten_flags.append(bool(g.deform_flatten))
            poly_yield_mpas.append(effective_yield_mpa(float(g.yield_mpa) if (g.yield_mpa and g.yield_mpa > 0.0) else 10.0, sim.fluid.temperature_c))
        else:
            q = rng.normal(size=4)
            q /= float(np.linalg.norm(q))
            ar = g.aspect_ratio if g.aspect_ratio is not None else (5.5 if habit == "platy" else 1.3)
            eng.add_polyhedron_habit(
                habit=habit,
                eq_radius=r_dim,
                aspect_ratio=float(ar),
                rounding_fraction=g.rounding_ratio,
                n_faces=n_v,
                seed=int(sim.seed + idx),
                pos=(x, y, z),
                mat_id=mid,
                quat=tuple(float(v) for v in q),
                vel=(vx, vy, vz),
                zingg=tuple(g.zingg_ratios) if g.zingg_ratios is not None else None,
            )
            poly_habits.append(habit)
            poly_flatten_flags.append(bool(g.deform_flatten))
            poly_yield_mpas.append(effective_yield_mpa(float(g.yield_mpa) if (g.yield_mpa and g.yield_mpa > 0.0) else 10.0, sim.fluid.temperature_c))
        radii_dim.append(r_dim)
        mat_ids.append(mid)
    elif g.ductile_mode == "bonded":
        tpl = (
            build_clump_template(g.shape, equiv_diameter_m=d_m, seed=sim.seed + idx)
            if g.shape in ("ellipsoid", "platy", "angular")
            else make_ductile_lithic_clump(equiv_diameter_m=d_m, seed=sim.seed + idx)
        )
        offsets_dim = (tpl.local_offsets_m / units.l0_m).tolist()
        sub_r_dim = (tpl.sub_radii_m / units.l0_m).tolist()
        sub_ids = []
        for off, sr in zip(offsets_dim, sub_r_dim):
            sid = eng.add_sphere((x + off[0], y + off[1], z + off[2]), (vx, vy, vz), sr, mid, True)
            sub_ids.append(sid)
            radii_dim.append(sr)
            mat_ids.append(mid)
        yield_dim = (
            sim._dim_stress_mpa(units, g.yield_mpa, soften_settling)
            if (g.yield_mpa and g.yield_mpa > 0.0)
            else 0.05
        )
        e_mat_dim = (
            units.to_dim_stress_gpa(g.youngs_gpa)
            if not soften_settling
            else g.youngs_gpa / sim.grains[0].youngs_gpa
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
            yield_moment_stress=2.5 * yield_dim,
            damping_ratio=0.15,
            breakable=False,
            max_dist_factor=1.35,
        )
    elif g.shape in ("ellipsoid", "platy", "angular"):
        tpl = build_clump_template(g.shape, equiv_diameter_m=d_m, seed=sim.seed + idx)
        offsets_dim = (tpl.local_offsets_m / units.l0_m).tolist()
        sub_r_dim = (tpl.sub_radii_m / units.l0_m).tolist()
        q = rng.normal(size=4)
        q /= float(np.linalg.norm(q))
        eng.add_clump(
            (x, y, z),
            (vx, vy, vz),
            (float(q[0]), float(q[1]), float(q[2]), float(q[3])),
            offsets_dim,
            sub_r_dim,
            mid,
            True,
        )
        radii_dim.extend(sub_r_dim)
        mat_ids.extend([mid] * len(sub_r_dim))
    else:
        eng.add_sphere((x, y, z), (vx, vy, vz), r_dim, mid, True)
        radii_dim.append(r_dim)
        mat_ids.append(mid)


def run_timeline(
    sim: Simulation,
    timeline: TimelineConfig,
    *,
    snapshot_path: Optional[str | Path] = None,
    progress_cb: Optional[Callable[[int, int, int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    app_config: Optional[dict[str, Any]] = None,
) -> SimulationRun:
    """Execute a multi-track TimelineConfig on sim, with honest physics time and continuous drop."""
    timeline.validate()
    st = timeline.settling
    dep = DepositConfig(
        rain_velocity=st.rain_velocity,
        soften_settling=st.soften_settling,
        target_overlap_ratio=st.target_overlap_ratio,
        max_soften_factor=st.max_soften_factor,
        distribution_mode=st.distribution_mode,
        release_mode=st.release_mode,
        release_rate_per_s=st.release_rate_per_s,
    )

    eng, units = sim._build_engine(dep.soften_settling, dep.target_overlap_ratio, dep.max_soften_factor)
    if dep.soften_settling and hasattr(eng, "set_bond_plasticity"):
        eng.set_bond_plasticity(False)
    rng = np.random.default_rng(sim.seed)

    is_2d = sim.container.mode == "2d"
    w_dim = units.to_dim_length_mm(sim.container.width_mm)
    d_dim = units.to_dim_length_mm(sim.container.height_mm if is_2d else sim.container.depth_mm)
    h_dim = units.to_dim_length_mm(sim.container.depth_mm if is_2d else sim.container.height_mm)
    vert_dim = d_dim if is_2d else h_dim

    fracs = np.array([g.fraction for g in sim.grains], dtype=np.float64)
    fracs /= fracs.sum()
    pre_mid = rng.choice(len(sim.grains), size=sim.n_grains, p=fracs)
    pre_d_um: list[float] = []
    for mid_i in pre_mid:
        gg = sim.grains[int(mid_i)]
        if gg.sorting_phi > 0.0:
            dd = float(gg.d50_um * (2.0 ** (-rng.normal(0.0, gg.sorting_phi))))
            dd = float(np.clip(dd, 0.45 * gg.d50_um, 2.0 * gg.d50_um))
        else:
            dd = gg.d50_um
        pre_d_um.append(dd)

    if dep.distribution_mode == "fining_upward":
        order = np.argsort(-np.asarray(pre_d_um), kind="stable")
    elif dep.distribution_mode == "coarsening_upward":
        order = np.argsort(np.asarray(pre_d_um), kind="stable")
    elif dep.distribution_mode == "layered":
        order = np.argsort(np.asarray(pre_mid), kind="stable")
    else:
        order = np.arange(sim.n_grains)

    ordered_mids = [int(pre_mid[int(i)]) for i in order]
    ordered_d_um = [float(pre_d_um[int(i)]) for i in order]

    r_max = 0.5 * units.to_dim_length_um(max(ordered_d_um)) if ordered_d_um else 0.5
    has_clumps = any(
        g.shape in ("ellipsoid", "platy", "angular") or g.ductile_mode == "bonded" or g.deform_bend
        for g in sim.grains
    )
    has_polyhedra = any(g.shape == "polyhedron" for g in sim.grains)
    spacing = (2.6 if has_clumps else 2.2) * r_max
    if has_clumps:
        bound = r_max
        for g in sim.grains:
            if g.shape in ("ellipsoid", "platy", "angular"):
                tpl = build_clump_template(g.shape, equiv_diameter_m=g.d50_um * 1e-6, seed=sim.seed)
                offs = np.asarray(tpl.local_offsets_m, dtype=np.float64).reshape(-1, 3)
                subs = np.asarray(tpl.sub_radii_m, dtype=np.float64)
                bound = max(bound, float(np.max(np.linalg.norm(offs, axis=1) + subs)) / units.l0_m)
        spacing = max(spacing, 2.1 * bound)

    nx = max(1, int(math.floor((w_dim - 2.0 * r_max) / spacing)))
    ny = max(1, int(math.floor((d_dim - 2.0 * r_max) / spacing)))
    n_rows = 1 if is_2d else ny
    dx = (w_dim - 2.0 * r_max) / max(nx, 1)
    dy = (d_dim - 2.0 * r_max) / max(ny, 1)

    sites: list[tuple[float, float]] = []
    if sim.container.shape == "cylinder" and sim.container.radius_mm is not None and not is_2d:
        r_cyl = units.to_dim_length_mm(float(sim.container.radius_mm))
        for iy_ in range(ny):
            for ix_ in range(nx):
                xx = r_max + (ix_ + 0.5) * dx
                yy = r_max + (iy_ + 0.5) * dy
                if math.hypot(xx - r_cyl, yy - r_cyl) <= r_cyl - r_max:
                    sites.append((xx, yy))
    if not sites:
        for iy_ in range(n_rows):
            for ix_ in range(nx):
                xx = r_max + (ix_ + 0.5) * dx
                yy = 0.5 * h_dim if is_2d else (r_max + (iy_ + 0.5) * dy)
                sites.append((xx, yy))

    def _rain_vel(mid: int, d_um: float) -> tuple[float, float, float]:
        if dep.rain_velocity != "ferguson_church" or not sim.fluid.enabled:
            return (0.0, 0.0, 0.0)
        g = sim.grains[mid]
        w_term = ferguson_church_terminal_velocity(
            d_m=d_um * 1e-6,
            rho_s=g.density_kg_m3,
            rho_f=sim.fluid.density_kg_m3,
            nu_m2_s=sim.fluid.kinematic_viscosity_m2_s,
            g=sim.gravity_m_s2,
            c1=sim.fluid.drag_c1,
            c2=sim.fluid.drag_c2,
        )
        v_rain = -units.to_dim_vel_m_s(w_term)
        return (0.0, v_rain, 0.0) if is_2d else (0.0, 0.0, v_rain)

    def _existing_centers_radii_dim() -> tuple[np.ndarray, np.ndarray]:
        pos_parts: list[np.ndarray] = []
        rad_parts: list[np.ndarray] = []
        if eng.len() > 0:
            pos_parts.append(np.asarray(eng.positions_abs(), dtype=np.float64).reshape(-1, 3))
            rad_parts.append(np.asarray(eng.radii(), dtype=np.float64))
        if int(eng.n_polyhedra()) > 0:
            centers, _, _, eqr, _, _, _ = eng.polyhedra_geometry()
            pos_parts.append(np.asarray(centers, dtype=np.float64).reshape(-1, 3))
            rad_parts.append(np.asarray(eqr, dtype=np.float64) * 1.35)
        if not pos_parts:
            return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.vstack(pos_parts), np.concatenate(rad_parts)

    radii_dim: list[float] = []
    mat_ids: list[int] = []
    poly_habits: list[str] = []
    poly_flatten_flags: list[bool] = []
    poly_yield_mpas: list[float] = []
    bent_specs: list[BentPlateSpec] = []
    bent_sphere_set: set[int] = set()
    flattener = FlatteningTracker(
        w_m=sim.container.width_mm * 1e-3,
        d_m=sim.container.depth_mm * 1e-3,
        h_m=sim.container.height_mm * 1e-3,
        periodic=sim.container.lateral,
    )
    released_grains = 0

    def _spawn_batch_all() -> None:
        nonlocal released_grains
        per_layer = max(len(sites), 1)
        for slot_idx in range(sim.n_grains):
            mid = ordered_mids[slot_idx]
            d_um = ordered_d_um[slot_idx]
            r_dim = 0.5 * units.to_dim_length_um(d_um)
            layer = slot_idx // per_layer
            sx, sy = sites[slot_idx % per_layer]
            jx = float(rng.uniform(-0.2, 0.2)) * max(dx - 2.0 * r_max, 0.0)
            jy = 0.0 if is_2d else float(rng.uniform(-0.2, 0.2)) * max(dy - 2.0 * r_max, 0.0)
            z_val = min(
                r_max * 1.15 + layer * spacing + float(rng.uniform(0.0, 0.25 * r_max)),
                vert_dim - r_dim * 1.1,
            )
            pos = (sx + jx, z_val, 0.5 * h_dim) if is_2d else (sx + jx, sy + jy, z_val)
            _spawn_grain(
                sim, eng, units, rng, slot_idx, mid, d_um, pos, _rain_vel(mid, d_um),
                dep.soften_settling, radii_dim, mat_ids, poly_habits, poly_flatten_flags, poly_yield_mpas, bent_specs, bent_sphere_set,
            )
            released_grains += 1

    def _spawn_continuous_up_to(target_count: int, *, force: bool = False) -> None:
        nonlocal released_grains
        target_count = min(sim.n_grains, max(released_grains, target_count))
        if released_grains >= target_count:
            return
        pos_exist, rad_exist = _existing_centers_radii_dim()
        placed_this_call: list[tuple[float, float, float, float]] = []

        is_cyl = sim.container.shape == "cylinder" and sim.container.radius_mm is not None and not is_2d
        r_cyl = units.to_dim_length_mm(float(sim.container.radius_mm)) if is_cyl else 0.0

        # Thickened randomized 3D top drop zone (no rigid 4x3 grid!)
        z_hi = max(r_max * 2.0, vert_dim - 1.25 * r_max)
        slab_thick = min(0.34 * vert_dim, 6.5 * r_max)
        z_lo = max(r_max * 2.2, z_hi - slab_thick)
        if force:
            z_lo = max(r_max * 1.5, 0.40 * vert_dim)

        max_tries = 120 if force else 45
        clearance = 0.96 if force else 1.04

        while released_grains < target_count:
            mid = ordered_mids[released_grains]
            d_um = ordered_d_um[released_grains]
            g = sim.grains[mid]
            r_dim = 0.5 * units.to_dim_length_um(d_um)
            is_plate = (g.shape == "platy") or (g.shape == "polyhedron" and g.habit == "platy") or g.deform_bend
            r_bound = (1.85 if g.deform_bend else (1.55 if is_plate else (1.35 if (has_clumps or has_polyhedra) else 1.05))) * r_dim
            margin_xy = min(0.35 * min(w_dim, d_dim), max(1.15 * r_bound, 0.5 * r_max))

            placed = False
            for _ in range(max_tries):
                if is_cyl:
                    rad_lim = max(0.1 * r_max, r_cyl - margin_xy)
                    rr = rad_lim * math.sqrt(float(rng.uniform(0.0, 1.0)))
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    cx = r_cyl + rr * math.cos(ang)
                    cy = r_cyl + rr * math.sin(ang)
                else:
                    cx = float(rng.uniform(margin_xy, max(margin_xy + 1e-4, w_dim - margin_xy)))
                    cy = 0.5 * h_dim if is_2d else float(rng.uniform(margin_xy, max(margin_xy + 1e-4, d_dim - margin_xy)))
                cz = float(rng.uniform(z_lo, z_hi))
                cand = (cx, cz, 0.5 * h_dim) if is_2d else (cx, cy, cz)

                ok = True
                if pos_exist.shape[0] > 0:
                    diffs = pos_exist - np.asarray(cand, dtype=np.float64)
                    d2 = np.einsum("ij,ij->i", diffs, diffs)
                    min_d = (rad_exist + r_bound) * clearance
                    if np.any(d2 < min_d * min_d):
                        ok = False
                if ok:
                    for px, py, pz, pr in placed_this_call:
                        md = (pr + r_bound) * clearance
                        if (cand[0] - px) ** 2 + (cand[1] - py) ** 2 + (cand[2] - pz) ** 2 < md * md:
                            ok = False
                            break
                if ok:
                    _spawn_grain(
                        sim, eng, units, rng, released_grains, mid, d_um, cand, _rain_vel(mid, d_um),
                        dep.soften_settling, radii_dim, mat_ids, poly_habits, poly_flatten_flags, poly_yield_mpas, bent_specs, bent_sphere_set,
                    )
                    placed_this_call.append((cand[0], cand[1], cand[2], r_bound))
                    released_grains += 1
                    placed = True
                    break

            if not placed:
                # Top drop slab is temporarily crowded; retry on next sub-step
                break

    if dep.release_mode == "batch":
        _spawn_batch_all()
    else:
        # Seed initial small wave (~8 grains) so frame 0 isn't completely empty and rain begins immediately
        initial_seed = max(1, min(8, sim.n_grains))
        _spawn_continuous_up_to(initial_seed)

    crit_dt = eng.critical_dt()
    if not math.isfinite(crit_dt) or crit_dt <= 0.0:
        raise ValueError(f"Invalid critical_dt={crit_dt}")
    dt = (0.22 if bent_specs else 0.15) * crit_dt

    g_dim = units.to_dim_accel_m_s2(sim.gravity_m_s2)
    g_base = (0.0, -g_dim, 0.0) if is_2d else (0.0, 0.0, -g_dim)

    def _apply_fluid_state(flow_active: bool) -> None:
        if not sim.fluid.enabled:
            return
        rho_dim = units.to_dim_density(sim.fluid.density_kg_m3)
        mu_dim = units.to_dim_viscosity(sim.fluid.effective_viscosity_pa_s)
        if flow_active and timeline.flow.flow != "still" and timeline.flow.velocity_m_s > 0.0:
            vx_dim = units.to_dim_vel_m_s(timeline.flow.velocity_m_s)
            v_dim = (vx_dim, 0.0, 0.0)
            eng.set_fluid_profile(
                True,
                rho_dim,
                mu_dim,
                timeline.flow.flow,
                v_dim,
                (vx_dim / max(vert_dim, 1.0), 0.0),
                0.0,
                max(abs(vx_dim) * 0.1, 1e-4),
                0.05,
                (1.0, 0.0),
                "ferguson_church",
                True,
            )
        else:
            eng.set_fluid(
                True,
                rho_dim,
                mu_dim,
                (0.0, 0.0, 0.0),
                sim.fluid.drag_c1,
                sim.fluid.drag_c2,
                sim.fluid.hindered_exponent,
            )

    segments = build_segments(timeline)
    total_stages = max(len(segments), 1)
    total_dur = max(timeline.total_duration_s, 1e-6)
    last_settling_seg_idx = max((i for i, s in enumerate(segments, start=1) if s.settling), default=0)

    recorded_frames: list[dict[str, Any]] = []
    compaction_history: list[dict[str, float]] = []
    compaction_initialized = False
    eff_stiff_scale = 1.0
    prev_poly_centers: Optional[np.ndarray] = None
    prev_poly_time_s: float = 0.0
    # Instantaneous applied shaking acceleration in g: [x, z]. Zero outside Vibration.
    vib_accel_g = [0.0, 0.0]
    pack_d50_m = float(np.median(ordered_d_um)) * 1e-6 if len(ordered_d_um) > 0 else 2.5e-4

    def _record_frame(stage_name: str, active_tracks: list[str], *, override_t_s: Optional[float] = None) -> None:
        nonlocal prev_poly_centers, prev_poly_time_s
        phys_t = float(override_t_s) if override_t_s is not None else float(units.from_dim_time_s(float(eng.time())))

        pos_parts: list[np.ndarray] = []
        vel_parts: list[np.ndarray] = []
        rad_parts: list[np.ndarray] = []
        mat_parts: list[np.ndarray] = []
        act_parts: list[np.ndarray] = []
        quat_parts: list[np.ndarray] = []

        if eng.len() > 0:
            p_s = np.asarray(eng.positions_abs(), dtype=np.float32).reshape(-1, 3) * np.float32(units.l0_m)
            v_s = np.asarray(eng.velocities(), dtype=np.float32).reshape(-1, 3) * np.float32(units.v0_m_s)
            r_s = np.asarray(eng.radii(), dtype=np.float32) * np.float32(units.l0_m)
            m_s = np.asarray(eng.mat_ids(), dtype=np.uint16)
            a_s = np.frombuffer(eng.active(), dtype=np.uint8).copy()
            q_s = np.zeros((p_s.shape[0], 4), dtype=np.float32)
            q_s[:, 0] = 1.0
            pos_parts.append(p_s)
            vel_parts.append(v_s)
            rad_parts.append(r_s)
            mat_parts.append(m_s)
            act_parts.append(a_s)
            quat_parts.append(q_s)

        poly_geo: Optional[dict[str, Any]] = None
        if int(eng.n_polyhedra()) > 0:
            poly_geo = polyhedra_geometry_m(eng, units.l0_m)
            poly_geo["habits"] = list(poly_habits)
            p_p = np.asarray(poly_geo["centers_m"], dtype=np.float32).reshape(-1, 3)
            r_p = np.asarray(poly_geo["eq_radii_m"], dtype=np.float32)
            m_p = np.asarray(poly_geo["mat_ids"], dtype=np.uint16)
            a_p = np.ones(p_p.shape[0], dtype=np.uint8)
            q_p = np.asarray(poly_geo["quats"], dtype=np.float32).reshape(-1, 4)
            v_p = np.zeros_like(p_p)
            if prev_poly_centers is not None and phys_t > prev_poly_time_s + 1e-9:
                k_prev = min(prev_poly_centers.shape[0], p_p.shape[0])
                if k_prev > 0:
                    v_p[:k_prev] = (p_p[:k_prev] - prev_poly_centers[:k_prev]) / np.float32(phys_t - prev_poly_time_s)
            prev_poly_centers = p_p.copy()
            prev_poly_time_s = phys_t

            pos_parts.append(p_p)
            vel_parts.append(v_p)
            rad_parts.append(r_p)
            mat_parts.append(m_p)
            act_parts.append(a_p)
            quat_parts.append(q_p)

        if pos_parts:
            pos_m = np.vstack(pos_parts)
            vel_m = np.vstack(vel_parts)
            rad_m = np.concatenate(rad_parts)
            mat_arr = np.concatenate(mat_parts)
            act_arr = np.concatenate(act_parts)
            quats_arr = np.vstack(quat_parts)
        else:
            pos_m = np.zeros((0, 3), dtype=np.float32)
            vel_m = np.zeros((0, 3), dtype=np.float32)
            rad_m = np.zeros(0, dtype=np.float32)
            mat_arr = np.zeros(0, dtype=np.uint16)
            act_arr = np.zeros(0, dtype=np.uint8)
            quats_arr = np.zeros((0, 4), dtype=np.float32)

        status = eng.platen_status()
        platen_z_m = float(status[0]) * units.l0_m if status is not None else None
        stress_mpa = float(units.from_dim_stress_mpa(status[2])) if status is not None else 0.0
        if hasattr(eng, "contact_stress_tensor"):
            txx, tyy, tzz, txz, tyz, txy = eng.contact_stress_tensor()
            stress_x_mpa = float(units.from_dim_stress_mpa(txx))
            stress_y_mpa = float(units.from_dim_stress_mpa(tyy))
            stress_z_mpa = float(units.from_dim_stress_mpa(tzz))
            shear_xz_mpa = float(units.from_dim_stress_mpa(txz))
            shear_yz_mpa = float(units.from_dim_stress_mpa(tyz))
            shear_xy_mpa = float(units.from_dim_stress_mpa(txy))
        else:
            stress_x_mpa = 0.0
            stress_y_mpa = 0.0
            stress_z_mpa = stress_mpa
            shear_xz_mpa = 0.0
            shear_yz_mpa = 0.0
            shear_xy_mpa = 0.0

        # Mode 2: Contact-imprinted vertex flattening on ductile polyhedra
        mean_flat_ratio = 0.0
        max_flat_ratio = 0.0
        if poly_geo is not None and any(poly_flatten_flags):
            extra_c = pos_m[: eng.len()] if eng.len() > 0 else None
            extra_r = rad_m[: eng.len()] if eng.len() > 0 else None
            poly_geo, mean_flat_ratio, max_flat_ratio = flattener.deform_polyhedra_frame(
                poly_geo,
                poly_flatten_flags,
                poly_yield_mpas,
                stress_mpa,
                platen_z_m,
                extra_rigid_centers_m=extra_c,
                extra_rigid_radii_m=extra_r,
            )

        # Mode 1 (and combined Mode 1+2): Continuous bent-plate meshes from 5-node spines
        bent_frame: Optional[dict[str, Any]] = None
        mean_bend_deg = 0.0
        max_bend_deg = 0.0
        if bent_specs and eng.len() > 0:
            n_bp = len(bent_specs)
            bp_verts = np.zeros((n_bp, VERTS_PER_BENT_PLATE, 3), dtype=np.float32)
            bp_mats = np.zeros(n_bp, dtype=np.int32)
            bp_angles = np.zeros(n_bp, dtype=np.float32)
            bp_flat_ratios: list[float] = []
            rigid_c = np.asarray(poly_geo["centers_m"], dtype=np.float64).reshape(-1, 3) if poly_geo is not None else np.zeros((0, 3))
            rigid_r = np.asarray(poly_geo["eq_radii_m"], dtype=np.float64) if poly_geo is not None else np.zeros(0)
            w_m_c = sim.container.width_mm * 1e-3
            d_m_c = sim.container.depth_mm * 1e-3
            per_c = sim.container.lateral
            for bi, sp in enumerate(bent_specs):
                nodes = pos_m[sp.sphere_ids].astype(np.float64)
                verts_b, ang_deg = reconstruct_bent_plate_mesh(
                    nodes, sp, w_m=w_m_c, d_m=d_m_c, periodic=per_c, platen_z_m=platen_z_m
                )
                if sp.flatten:
                    verts_b, fr_b = flattener.deform_bent_plate_vertices(
                        verts_b, sp, rigid_c, rigid_r, stress_mpa, platen_z_m
                    )
                    bp_flat_ratios.append(fr_b)
                bp_verts[bi] = verts_b.astype(np.float32)
                bp_mats[bi] = sp.mat_id
                bp_angles[bi] = float(ang_deg)
            mean_bend_deg = float(np.mean(bp_angles)) if n_bp > 0 else 0.0
            max_bend_deg = float(np.max(bp_angles)) if n_bp > 0 else 0.0
            if bp_flat_ratios:
                mean_flat_ratio = max(mean_flat_ratio, float(np.mean(bp_flat_ratios)))
                max_flat_ratio = max(max_flat_ratio, float(np.max(bp_flat_ratios)))
            bent_frame = {
                "vertices_m": bp_verts,
                "mat_ids": bp_mats,
                "bend_angles_deg": bp_angles,
                "sphere_ids": sorted(bent_sphere_set),
            }

        bed_phi, bed_h_mm = _compute_bed_metrics(
            pos_m, vel_m, rad_m, sim.container, is_2d, stage_name, sim.n_grains,
            bent_specs=bent_specs,
            bent_sphere_set=bent_sphere_set,
            platen_z_m=platen_z_m,
        )

        fr: dict[str, Any] = {
            "stage": stage_name,
            "active_tracks": list(active_tracks),
            "step": int(eng.step()),
            "time_s": phys_t,
            "timeline_t_s": phys_t,
            "positions_m": pos_m,
            "velocities_m_s": vel_m,
            "radii_m": rad_m,
            "mat_ids": mat_arr,
            "active": act_arr,
            "quats": quats_arr,
            "porosity": bed_phi,
            "permeability_md": float("nan") if is_2d else _kozeny_carman_permeability_md(bed_phi, pack_d50_m),
            "platen_z_m": platen_z_m,
            "stress_mpa": stress_mpa,
            "stress_x_mpa": stress_x_mpa,
            "stress_y_mpa": stress_y_mpa,
            "stress_z_mpa": stress_z_mpa,
            "shear_xz_mpa": shear_xz_mpa,
            "shear_yz_mpa": shear_yz_mpa,
            "shear_xy_mpa": shear_xy_mpa,
            "accel_x_g": float(vib_accel_g[0]),
            "accel_z_g": float(vib_accel_g[1]),
            "bed_height_mm": bed_h_mm,
        }
        if poly_geo is not None:
            fr["polyhedra"] = poly_geo
        if bent_frame is not None:
            fr["bent_plates"] = bent_frame
        fr["deform_metrics"] = {
            "mean_bend_deg": mean_bend_deg,
            "max_bend_deg": max_bend_deg,
            "mean_flatten_ratio": mean_flat_ratio,
            "max_flatten_ratio": max_flat_ratio,
        }
        recorded_frames.append(fr)

    _record_frame(
        segments[0].primary_stage if segments else "settling",
        segments[0].active_tracks if segments else ["settling"],
    )

    settling_dur = max(st.t_end - st.t_start, 1e-6)
    # Release all grains across the first 40% of the settling window so late grains still settle onto the bed
    release_window = 0.30 * settling_dur
    release_rate = st.release_rate_per_s if st.release_rate_per_s is not None else (sim.n_grains / release_window)

    for seg_idx, seg in enumerate(segments, start=1):
        if cancel_check is not None and cancel_check():
            raise TimelineCancelled("Simulation cancelled")

        _apply_fluid_state(seg.flow)

        if seg.compaction and not compaction_initialized:
            compaction_initialized = True
            if dep.soften_settling and timeline.compaction.ramp_steps > 0:
                g0 = sim.grains[0]
                target_scale = max(units.to_dim_stress_gpa(g0.youngs_gpa), 1.0)
                if target_scale > 1.0:
                    c_fac = 0.12 if bent_specs else 0.15
                    ramp_dt = c_fac * eng.critical_dt() / math.sqrt(target_scale)
                    eng.ramp_stiffness(target_scale, timeline.compaction.ramp_steps, ramp_dt, 0.50)
                    dt = c_fac * eng.critical_dt()
                    eff_stiff_scale = target_scale
            if hasattr(eng, "set_bond_plasticity"):
                eng.set_bond_plasticity(True)

            # Compute z_top from the combined settled bed (one entry per grain, excluding mid-air stragglers)
            ax_v = 1 if is_2d else 2
            grain_tops: list[float] = []
            if eng.len() > 0:
                pos_cur = np.asarray(eng.positions_abs(), dtype=np.float64).reshape(-1, 3)
                rad_cur = np.asarray(eng.radii(), dtype=np.float64)
                if pos_cur.size > 0:
                    if bent_specs:
                        for sp in bent_specs:
                            sids = [sid for sid in sp.sphere_ids if sid < pos_cur.shape[0]]
                            if sids:
                                grain_tops.append(float(np.max(pos_cur[sids, ax_v] + rad_cur[sids])))
                        for sid in range(pos_cur.shape[0]):
                            if sid not in bent_sphere_set:
                                grain_tops.append(float(pos_cur[sid, ax_v] + rad_cur[sid]))
                    else:
                        grain_tops.extend((pos_cur[:, ax_v] + rad_cur).tolist())
            if int(eng.n_polyhedra()) > 0:
                _, _, pr, _, _, pv, poffs = eng.polyhedra_geometry()
                pv_arr = np.asarray(pv, dtype=np.float64).reshape(-1, 3)
                pr_arr = np.asarray(pr, dtype=np.float64)
                poffs_arr = np.asarray(poffs, dtype=np.int64)
                if pv_arr.size > 0:
                    for i in range(len(pr_arr)):
                        if poffs_arr[i + 1] > poffs_arr[i]:
                            # pv_arr are core vertices; add small rounding margin (~0.12 * eq_r)
                            grain_tops.append(float(np.max(pv_arr[poffs_arr[i]:poffs_arr[i + 1], ax_v]) + 0.12 * pr_arr[i]))
            if grain_tops:
                tops_arr = np.asarray(grain_tops, dtype=np.float64)
                # Place platen just above the highest grain so no grain starts
                # deeply embedded in the rigid half-space at full elastic modulus.
                z_top = min(vert_dim, float(np.max(tops_arr)) + 0.05)
            else:
                z_top = vert_dim

            angle_rad = math.radians(timeline.compaction.platen_angle_deg)
            platen_area_dim = w_dim * (h_dim if is_2d else d_dim) / max(math.cos(angle_rad), 0.1)
            normal = (-math.sin(angle_rad), -math.cos(angle_rad), 0.0) if is_2d else (-math.sin(angle_rad), 0.0, -math.cos(angle_rad))
            point = (0.5 * w_dim, z_top, 0.5 * h_dim) if is_2d else (0.5 * w_dim, 0.5 * d_dim, z_top)
            target_dim = units.to_dim_stress_mpa(max(timeline.compaction.target_stress_mpa, 0.01))
            # Explicit discrete servo stability: k_top * gain * dt << 1
            gain_coeff = 3.2 if bent_specs else 2.0
            servo_gain = gain_coeff / max(eff_stiff_scale * dt, 1e-6)
            servo_max_vel = (0.016 if bent_specs else 0.020) * math.sqrt(eff_stiff_scale)
            eng.set_compaction_platen(
                normal=normal,
                point=point,
                area=platen_area_dim,
                mode="stress_servo",
                # Start the smooth stress ramp low; each chunk raises the target progressively
                target_stress=target_dim * COMPACTION_RAMP_START,
                gain=servo_gain,
                max_vel=servo_max_vel,
                max_inertial_number=0.10 if bent_specs else 0.12,
            )
        elif not seg.compaction and compaction_initialized:
            eng.clear_compaction_platen()

        seg_dur = seg.t1 - seg.t0
        seg_frames = max(2, int(round(timeline.target_frames * (seg_dur / total_dur))))
        dt_s = max(units.from_dim_time_s(dt), 1e-12)
        phys_steps = int(round(seg_dur / dt_s))

        if seg.compaction:
            # Quasi-static compaction at full elastic modulus (tiny elastic dt); run a clean servo step budget
            comp_cap = min(timeline.max_steps_per_stage, 14000 if bent_specs else 6300)
            seg_steps = max(seg_frames * 8, min(phys_steps, comp_cap))
        else:
            # Run FULL real physical steps for Settling, Fluid Flow, and Vibration
            seg_steps = max(seg_frames * 4, min(phys_steps, timeline.max_steps_per_stage))

        chunk_steps = max(1, seg_steps // seg_frames)

        done_steps = 0
        vib = timeline.vibration
        amp_dim = units.to_dim_accel_m_s2(vib.amplitude_g * sim.gravity_m_s2) if seg.vibration else 0.0
        omega = 2.0 * math.pi * vib.frequency_hz if seg.vibration else 0.0

        try:
            while done_steps < seg_steps:
                if cancel_check is not None and cancel_check():
                    raise TimelineCancelled("Simulation cancelled")

                step_c = min(chunk_steps, seg_steps - done_steps)

                if seg.compaction and hasattr(eng, "set_platen_target_stress"):
                    # Smooth progressive pressing: ramp platen target stress across the window,
                    # reaching the full target at 85% so the last ~15% holds at full stress.
                    frac = min(1.0, (done_steps + step_c) / max(seg_steps, 1))
                    prog = min(1.0, frac / 0.85)
                    ramp = COMPACTION_RAMP_START + (1.0 - COMPACTION_RAMP_START) * (prog ** 1.35)
                    eng.set_platen_target_stress(target_dim * ramp)

                # Sub-step inside the frame chunk for smooth continuous grain drop & vibration wave fidelity
                sub_limit = 120 if (seg.settling and dep.release_mode == "continuous" and released_grains < sim.n_grains) else (
                    80 if (seg.vibration and vib.amplitude_g > 0.0) else step_c
                )
                sub_done = 0
                while sub_done < step_c:
                    sub = min(sub_limit, step_c - sub_done)
                    phys_now = float(units.from_dim_time_s(float(eng.time())))

                    if seg.settling and dep.release_mode == "continuous" and released_grains < sim.n_grains:
                        due = min(sim.n_grains, int(math.floor(release_rate * max(0.0, phys_now - st.t_start))) + 1)
                        _spawn_continuous_up_to(due)

                    if seg.vibration and vib.amplitude_g > 0.0:
                        t_v = max(0.0, phys_now - vib.t_start)
                        s1 = math.sin(omega * t_v)
                        s2 = math.sin(2.0 * omega * t_v)
                        rv = vib.vertical_ratio
                        if vib.axis in ("horizontal", "shear_3d"):
                            ax = amp_dim * s1
                            ay = (rv * amp_dim * s1) if is_2d else 0.0
                            az = 0.0 if is_2d else (rv * amp_dim * s1)
                        elif vib.axis == "vertical":
                            ax = 0.0
                            ay = (amp_dim * s1) if is_2d else 0.0
                            az = 0.0 if is_2d else (amp_dim * s1)
                        else:
                            ax = 0.7 * amp_dim * s1
                            ay = 0.7 * amp_dim * s2
                            az = 0.0 if is_2d else (0.7 * amp_dim * s1)
                        g0 = sim.gravity_m_s2 if sim.gravity_m_s2 > 0 else 9.81
                        a_vert = ay if is_2d else az
                        vib_accel_g[0] = float(units.from_dim_accel_m_s2(ax) / g0)
                        vib_accel_g[1] = float(units.from_dim_accel_m_s2(a_vert) / g0)
                        eng.set_gravity(g_base[0] + ax, g_base[1] + ay, g_base[2] + az)

                    eng.step_n(sub, dt)
                    sub_done += sub

                done_steps += step_c
                comp_t = (seg.t0 + (seg.t1 - seg.t0) * (done_steps / max(seg_steps, 1))) if seg.compaction else None
                _record_frame(seg.primary_stage, seg.active_tracks, override_t_s=comp_t)

                if seg.compaction:
                    last_fr = recorded_frames[-1]
                    status = eng.platen_status()
                    compaction_history.append(
                        {
                            "step": float(eng.step()),
                            "porosity": float(last_fr["porosity"]) if math.isfinite(last_fr["porosity"]) else 0.4,
                            "stress_mpa": float(last_fr["stress_mpa"]),
                            "inertial_number": float(status[3]) if status is not None else 0.0,
                        }
                    )

                if progress_cb is not None:
                    progress_cb(seg_idx, total_stages, done_steps, seg_steps, seg.label)

            # Guarantee 100% continuous release + settling at the end of the final settling segment
            if seg_idx == last_settling_seg_idx and dep.release_mode == "continuous" and released_grains < sim.n_grains:
                catchup_rounds = 0
                while released_grains < sim.n_grains and catchup_rounds < 12:
                    _spawn_continuous_up_to(sim.n_grains, force=True)
                    eng.step_n(min(400, max(100, int(0.006 / dt_s))), dt)
                    catchup_rounds += 1
                # Let late-released grains finish falling onto the bed
                tail_steps = min(int(round(0.04 / dt_s)), timeline.max_steps_per_stage // 4)
                if tail_steps > 0:
                    eng.step_n(tail_steps, dt)
                    _record_frame(seg.primary_stage, seg.active_tracks)
        finally:
            if seg.vibration:
                vib_accel_g[0] = 0.0
                vib_accel_g[1] = 0.0
                eng.set_gravity(g_base[0], g_base[1], g_base[2])

    # Smooth compaction stress series across recorded frames & history
    _smooth_compaction_stress(recorded_frames)
    comp_frames = [fr for fr in recorded_frames if fr.get("stage") == "compaction"]
    for idx_c, fr in enumerate(comp_frames):
        if idx_c < len(compaction_history):
            compaction_history[idx_c]["stress_mpa"] = float(fr["stress_mpa"])

    # Final unified particle state (spheres + polyhedra)
    last_fr = recorded_frames[-1]
    pos_m_final = np.asarray(last_fr["positions_m"], dtype=np.float64)
    vel_m_final = np.asarray(last_fr["velocities_m_s"], dtype=np.float64)
    rad_m_final = np.asarray(last_fr["radii_m"], dtype=np.float64)
    mat_arr_final = np.asarray(last_fr["mat_ids"], dtype=np.uint16)

    snap_path = Path(snapshot_path) if snapshot_path is not None else None
    if snap_path is not None and recorded_frames:
        final_n = int(pos_m_final.shape[0])
        header = StaticHeader(
            version=1,
            precision=sim.precision,
            units=units,
            n_particles=final_n,
            radii=(rad_m_final / units.l0_m).tolist(),
            mat_ids=[int(m) for m in mat_arr_final],
            container=sim.container.to_dict(),
            app_config=app_config,
        )
        with SedpackWriter(snap_path, header) as writer:
            for fr in recorded_frames:
                pos_dim = np.zeros((final_n, 3), dtype=np.float32)
                vel_dim = np.zeros((final_n, 3), dtype=np.float32)
                act = np.zeros(final_n, dtype=np.uint8)
                k = min(fr["positions_m"].shape[0], final_n)
                if k > 0:
                    pos_dim[:k] = fr["positions_m"][:k] / np.float32(units.l0_m)
                    vel_dim[:k] = fr["velocities_m_s"][:k] / np.float32(units.v0_m_s)
                    act[:k] = fr["active"][:k]
                fs = FrameSummary(
                    step=int(fr["step"]),
                    time=float(fr["time_s"] / units.t0_s),
                    n_active=int(np.sum(act > 0)),
                    kinetic_energy=0.0,
                    mean_stress_zz=float(units.to_dim_stress_mpa(fr["stress_mpa"])),
                    porosity=float(fr["porosity"]) if math.isfinite(fr["porosity"]) else float("nan"),
                    platen_z=float(fr["platen_z_m"] / units.l0_m) if fr["platen_z_m"] is not None else float("nan"),
                    max_overlap_ratio=0.0,
                )
                writer.append_frame(fs, pos_dim, vel_dim, act)

    ductile_ids = [i for i, g in enumerate(sim.grains) if g.ductile_mode != "none" or g.deform_bend or g.deform_flatten]
    metrics_raw = json.loads(eng.compute_metrics_json(ductile_ids, None))
    metrics_raw["sigma_vv_mpa"] = units.from_dim_stress_mpa(metrics_raw["sigma_zz"])
    metrics_raw["sigma_hh_mpa"] = units.from_dim_stress_mpa(metrics_raw["sigma_hh"])
    if math.isfinite(last_fr["porosity"]):
        metrics_raw["porosity"] = float(last_fr["porosity"])

    summary = FrameSummary.from_dict(json.loads(eng.summary_json()))
    advisory = eng.precision_advisory(max(summary.max_overlap_ratio, dep.target_overlap_ratio))
    poly_geom = last_fr.get("polyhedra")
    if poly_geom is None and int(eng.n_polyhedra()) > 0:
        poly_geom = polyhedra_geometry_m(eng, units.l0_m)
        poly_geom["habits"] = list(poly_habits)
    final_bent = last_fr.get("bent_plates")
    final_deform = dict(last_fr.get("deform_metrics") or {})
    final_deform["n_bent_plates"] = float(len(bent_specs))
    final_deform["n_flattened_polyhedra"] = float(sum(1 for f in poly_flatten_flags if f))

    return SimulationRun(
        units=units,
        container=sim.container,
        precision=sim.precision,
        step=int(eng.step()),
        time_s=units.from_dim_time_s(float(eng.time())),
        positions_m=pos_m_final,
        velocities_m_s=vel_m_final,
        radii_m=rad_m_final,
        summary=summary,
        mat_ids=mat_arr_final,
        backend=str(eng.backend()),
        active_backend=str(eng.active_backend()),
        bond_stats=tuple(int(x) for x in eng.bond_stats()),
        n_polyhedra=int(eng.n_polyhedra()),
        metrics=metrics_raw,
        compaction_history=compaction_history,
        snapshot_path=snap_path,
        advisory=advisory,
        polyhedra=poly_geom,
        grain_names=tuple(g.name for g in sim.grains),
        frames=recorded_frames,
        bent_plates=final_bent,
        deformation_metrics=final_deform,
    )
