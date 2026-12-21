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
from .simulation import Simulation, SimulationRun, polyhedra_geometry_m
from .snapshot import SedpackWriter, StaticHeader
from .specs import DepositConfig, FrameSummary
from .units import ferguson_church_terminal_velocity


class TimelineCancelled(Exception):
    """Raised when a running timeline simulation is cancelled by the user."""


@dataclass
class SettlingTrack:
    enabled: bool = True
    t_start: float = 0.0
    t_end: float = 0.12
    rain_velocity: Literal["ferguson_church", "zero"] = "ferguson_church"
    soften_settling: bool = True
    target_overlap_ratio: float = 1e-3
    distribution_mode: Literal["random", "fining_upward", "coarsening_upward", "layered"] = "random"
    release_mode: Literal["batch", "continuous"] = "batch"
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


@dataclass
class FlowTrack:
    enabled: bool = False
    t_start: float = 0.0
    t_end: float = 0.12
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
    t_start: float = 0.12
    t_end: float = 0.18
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
    t_start: float = 0.18
    t_end: float = 0.30
    target_stress_mpa: float = 50.0
    platen_angle_deg: float = 0.0
    mode: Literal["confined", "unconfined"] = "confined"
    ramp_steps: int = 80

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
    target_frames: int = 72
    max_steps_per_stage: int = 4000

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
            target_frames=int(data.get("target_frames", 72)),
            max_steps_per_stage=int(data.get("max_steps_per_stage", 4000)),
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
        return " + ".join(names) if names else "Coast"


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
) -> None:
    g = sim.grains[mid]
    d_m = d_um * 1e-6
    r_dim = 0.5 * units.to_dim_length_um(d_um)
    x, y, z = pos
    vx, vy, vz = vel

    if g.shape == "polyhedron":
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
                seed=int(sim.seed + idx),
                pos=(x, y, z),
                mat_id=mid,
                quat=tuple(float(v) for v in q),
                vel=(vx, vy, vz),
                zingg=tuple(g.zingg_ratios) if g.zingg_ratios is not None else None,
            )
            poly_habits.append(habit)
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
            yield_moment_stress=yield_dim,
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
) -> SimulationRun:
    """Execute a multi-track TimelineConfig on sim, with chunked progress and cancel."""
    timeline.validate()
    st = timeline.settling
    dep = DepositConfig(
        rain_velocity=st.rain_velocity,
        soften_settling=st.soften_settling,
        target_overlap_ratio=st.target_overlap_ratio,
        distribution_mode=st.distribution_mode,
        release_mode=st.release_mode,
        release_rate_per_s=st.release_rate_per_s,
    )

    eng, units = sim._build_engine(dep.soften_settling, dep.target_overlap_ratio)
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
        g.shape in ("ellipsoid", "platy", "angular") or g.ductile_mode == "bonded"
        for g in sim.grains
    )
    spacing = (2.6 if has_clumps else 2.15) * r_max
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

    radii_dim: list[float] = []
    mat_ids: list[int] = []
    poly_habits: list[str] = []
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
            jx = float(rng.uniform(-0.12, 0.12)) * max(dx - 2.0 * r_max, 0.0)
            jy = 0.0 if is_2d else float(rng.uniform(-0.12, 0.12)) * max(dy - 2.0 * r_max, 0.0)
            z_val = min(r_max * 1.1 + layer * spacing + float(rng.uniform(0.0, 0.1 * r_max)), vert_dim - r_dim * 1.05)
            pos = (sx + jx, z_val, 0.5 * h_dim) if is_2d else (sx + jx, sy + jy, z_val)
            _spawn_grain(
                sim, eng, units, rng, slot_idx, mid, d_um, pos, _rain_vel(mid, d_um),
                dep.soften_settling, radii_dim, mat_ids, poly_habits,
            )
            released_grains += 1

    def _spawn_continuous_up_to(target_count: int) -> None:
        nonlocal released_grains
        target_count = min(sim.n_grains, max(released_grains, target_count))
        if released_grains >= target_count:
            return
        pos_exist = np.asarray(eng.positions_abs(), dtype=np.float64).reshape(-1, 3) if eng.len() > 0 else np.zeros((0, 3))
        rad_exist = np.asarray(eng.radii(), dtype=np.float64) if eng.len() > 0 else np.zeros(0)
        z_slab = max(r_max * 1.5, vert_dim - 1.5 * r_max)
        site_order = rng.permutation(len(sites))
        site_cursor = 0
        placed_this_call: list[tuple[float, float, float, float]] = []

        while released_grains < target_count and site_cursor < len(site_order):
            mid = ordered_mids[released_grains]
            d_um = ordered_d_um[released_grains]
            r_dim = 0.5 * units.to_dim_length_um(d_um)
            r_bound = 1.35 * r_dim if has_clumps else r_dim
            sx, sy = sites[int(site_order[site_cursor])]
            site_cursor += 1
            jx = float(rng.uniform(-0.1, 0.1)) * max(dx - 2.0 * r_max, 0.0)
            jy = 0.0 if is_2d else float(rng.uniform(-0.1, 0.1)) * max(dy - 2.0 * r_max, 0.0)
            cand = (sx + jx, z_slab, 0.5 * h_dim) if is_2d else (sx + jx, sy + jy, z_slab)

            ok = True
            if pos_exist.shape[0] > 0:
                diffs = pos_exist - np.asarray(cand, dtype=np.float64)
                d2 = np.einsum("ij,ij->i", diffs, diffs)
                min_d = rad_exist + r_bound * 1.05
                if np.any(d2 < min_d * min_d):
                    ok = False
            if ok:
                for px, py, pz, pr in placed_this_call:
                    if (cand[0] - px) ** 2 + (cand[1] - py) ** 2 + (cand[2] - pz) ** 2 < (pr + r_bound * 1.05) ** 2:
                        ok = False
                        break
            if not ok:
                continue

            _spawn_grain(
                sim, eng, units, rng, released_grains, mid, d_um, cand, _rain_vel(mid, d_um),
                dep.soften_settling, radii_dim, mat_ids, poly_habits,
            )
            placed_this_call.append((cand[0], cand[1], cand[2], r_bound))
            released_grains += 1

    if dep.release_mode == "batch":
        _spawn_batch_all()
    else:
        _spawn_continuous_up_to(max(1, min(len(sites), sim.n_grains)))

    crit_dt = eng.critical_dt()
    if not math.isfinite(crit_dt) or crit_dt <= 0.0:
        raise ValueError(f"Invalid critical_dt={crit_dt}")
    dt = 0.15 * crit_dt

    g_dim = units.to_dim_accel_m_s2(sim.gravity_m_s2)
    g_base = (0.0, -g_dim, 0.0) if is_2d else (0.0, 0.0, -g_dim)

    def _apply_fluid_state(flow_active: bool) -> None:
        if not sim.fluid.enabled:
            return
        rho_dim = units.to_dim_density(sim.fluid.density_kg_m3)
        mu_dim = units.to_dim_viscosity(sim.fluid.viscosity_pa_s)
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

    recorded_frames: list[dict[str, Any]] = []
    compaction_history: list[dict[str, float]] = []
    compaction_initialized = False
    eff_stiff_scale = 1.0

    def _record_frame(stage_name: str, active_tracks: list[str], tl_t: float) -> None:
        pos_m = np.asarray(eng.positions_abs(), dtype=np.float32).reshape(-1, 3) * np.float32(units.l0_m)
        vel_m = np.asarray(eng.velocities(), dtype=np.float32).reshape(-1, 3) * np.float32(units.v0_m_s)
        rad_m = np.asarray(eng.radii(), dtype=np.float32) * np.float32(units.l0_m)
        mat_arr = np.asarray(eng.mat_ids(), dtype=np.uint16)
        act_arr = np.frombuffer(eng.active(), dtype=np.uint8).copy()
        s_dict = json.loads(eng.summary_json())
        status = eng.platen_status()
        platen_z_m = float(status[0]) * units.l0_m if status is not None else None
        stress_mpa = float(units.from_dim_stress_mpa(status[2])) if status is not None else 0.0
        vert_ax = 1 if is_2d else 2
        if pos_m.shape[0] > 0:
            bed_h_mm = float(np.percentile(pos_m[:, vert_ax] + rad_m, 95.0)) * 1e3
        else:
            bed_h_mm = 0.0
        fr: dict[str, Any] = {
            "stage": stage_name,
            "active_tracks": list(active_tracks),
            "step": int(eng.step()),
            "time_s": float(units.from_dim_time_s(float(eng.time()))),
            "timeline_t_s": float(tl_t),
            "positions_m": pos_m,
            "velocities_m_s": vel_m,
            "radii_m": rad_m,
            "mat_ids": mat_arr,
            "active": act_arr,
            "porosity": float(s_dict.get("porosity", float("nan"))),
            "platen_z_m": platen_z_m,
            "stress_mpa": stress_mpa,
            "bed_height_mm": bed_h_mm,
        }
        if int(eng.n_polyhedra()) > 0:
            geo = polyhedra_geometry_m(eng, units.l0_m)
            geo["habits"] = list(poly_habits)
            fr["polyhedra"] = geo
        recorded_frames.append(fr)

    _record_frame(
        segments[0].primary_stage if segments else "settling",
        segments[0].active_tracks if segments else ["settling"],
        0.0,
    )

    settling_dur = max(st.t_end - st.t_start, 1e-6)
    release_rate = st.release_rate_per_s if st.release_rate_per_s is not None else (sim.n_grains / settling_dur)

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
                    ramp_dt = 0.15 * eng.critical_dt() / math.sqrt(target_scale)
                    eng.ramp_stiffness(target_scale, timeline.compaction.ramp_steps, ramp_dt, 0.02)
                    dt = 0.15 * eng.critical_dt()
                    eff_stiff_scale = target_scale
            pos_cur = np.asarray(eng.positions_abs(), dtype=np.float64).reshape(-1, 3)
            rad_cur = np.asarray(eng.radii(), dtype=np.float64)
            z_top = float(np.max(pos_cur[:, 1 if is_2d else 2] + rad_cur)) if pos_cur.size > 0 else vert_dim
            angle_rad = math.radians(timeline.compaction.platen_angle_deg)
            platen_area_dim = w_dim * (h_dim if is_2d else d_dim) / max(math.cos(angle_rad), 0.1)
            normal = (-math.sin(angle_rad), -math.cos(angle_rad), 0.0) if is_2d else (-math.sin(angle_rad), 0.0, -math.cos(angle_rad))
            point = (0.5 * w_dim, z_top, 0.5 * h_dim) if is_2d else (0.5 * w_dim, 0.5 * d_dim, z_top)
            target_dim = units.to_dim_stress_mpa(max(timeline.compaction.target_stress_mpa, 0.01))
            eng.set_compaction_platen(
                normal=normal,
                point=point,
                area=platen_area_dim,
                mode="stress_servo",
                target_stress=target_dim,
                gain=0.05 * math.sqrt(eff_stiff_scale),
                max_vel=0.05 * math.sqrt(eff_stiff_scale),
                max_inertial_number=1e-3,
            )
        elif not seg.compaction and compaction_initialized:
            eng.clear_compaction_platen()

        seg_dur = seg.t1 - seg.t0
        seg_frames = max(2, int(round(timeline.target_frames * (seg_dur / total_dur))))
        dt_s = max(units.from_dim_time_s(dt), 1e-12)
        phys_steps = int(round(seg_dur / dt_s))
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
                frac_seg = (done_steps + 0.5 * step_c) / max(seg_steps, 1)
                tl_t = seg.t0 + frac_seg * seg_dur

                if seg.settling and dep.release_mode == "continuous" and released_grains < sim.n_grains:
                    due = int(math.floor(release_rate * max(0.0, tl_t - st.t_start))) + 1
                    _spawn_continuous_up_to(due)

                if seg.vibration and vib.amplitude_g > 0.0:
                    s1 = math.sin(omega * (tl_t - vib.t_start))
                    s2 = math.sin(2.0 * omega * (tl_t - vib.t_start))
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
                    eng.set_gravity(g_base[0] + ax, g_base[1] + ay, g_base[2] + az)

                eng.step_n(step_c, dt)
                done_steps += step_c

                tl_t_end = seg.t0 + (done_steps / max(seg_steps, 1)) * seg_dur
                _record_frame(seg.primary_stage, seg.active_tracks, tl_t_end)

                if seg.compaction:
                    s_dict = json.loads(eng.summary_json())
                    status = eng.platen_status()
                    compaction_history.append(
                        {
                            "step": float(eng.step()),
                            "porosity": float(s_dict.get("porosity", float("nan"))),
                            "stress_mpa": float(units.from_dim_stress_mpa(status[2])) if status is not None else 0.0,
                            "inertial_number": float(status[3]) if status is not None else 0.0,
                        }
                    )

                if progress_cb is not None:
                    progress_cb(seg_idx, total_stages, done_steps, seg_steps, seg.label)
        finally:
            if seg.vibration:
                eng.set_gravity(g_base[0], g_base[1], g_base[2])

    snap_path = Path(snapshot_path) if snapshot_path is not None else None
    if snap_path is not None and recorded_frames:
        final_n = eng.len()
        header = StaticHeader(
            version=1,
            precision=sim.precision,
            units=units,
            n_particles=final_n,
            radii=list(eng.radii()),
            mat_ids=[int(m) for m in eng.mat_ids()],
            container=sim.container.to_dict(),
        )
        with SedpackWriter(snap_path, header) as writer:
            for fr in recorded_frames:
                pos_dim = np.zeros((final_n, 3), dtype=np.float32)
                vel_dim = np.zeros((final_n, 3), dtype=np.float32)
                act = np.zeros(final_n, dtype=np.uint8)
                k = fr["positions_m"].shape[0]
                if k > 0:
                    pos_dim[:k] = fr["positions_m"] / np.float32(units.l0_m)
                    vel_dim[:k] = fr["velocities_m_s"] / np.float32(units.v0_m_s)
                    act[:k] = fr["active"][:k]
                fs = FrameSummary(
                    step=int(fr["step"]),
                    time=float(fr["time_s"] / units.t0_s),
                    n_active=int(np.sum(act > 0)),
                    kinetic_energy=0.0,
                    mean_stress_zz=float(units.to_dim_stress_mpa(fr["stress_mpa"])),
                    porosity=float(fr["porosity"]),
                    platen_z=float(fr["platen_z_m"] / units.l0_m) if fr["platen_z_m"] is not None else float("nan"),
                    max_overlap_ratio=0.0,
                )
                writer.append_frame(fs, pos_dim, vel_dim, act)

    ductile_ids = [i for i, g in enumerate(sim.grains) if g.ductile_mode != "none"]
    metrics_raw = json.loads(eng.compute_metrics_json(ductile_ids, None))
    metrics_raw["sigma_vv_mpa"] = units.from_dim_stress_mpa(metrics_raw["sigma_zz"])
    metrics_raw["sigma_hh_mpa"] = units.from_dim_stress_mpa(metrics_raw["sigma_hh"])

    summary = FrameSummary.from_dict(json.loads(eng.summary_json()))
    pos_m = np.asarray(eng.positions_abs(), dtype=np.float64).reshape(-1, 3) * units.l0_m
    vel_m_s = np.asarray(eng.velocities(), dtype=np.float64).reshape(-1, 3) * units.v0_m_s
    rad_m = np.asarray(eng.radii(), dtype=np.float64) * units.l0_m
    mat_arr = np.asarray(eng.mat_ids(), dtype=np.uint16)
    advisory = eng.precision_advisory(max(summary.max_overlap_ratio, dep.target_overlap_ratio))
    poly_geom = None
    if int(eng.n_polyhedra()) > 0:
        poly_geom = polyhedra_geometry_m(eng, units.l0_m)
        poly_geom["habits"] = list(poly_habits)

    return SimulationRun(
        units=units,
        container=sim.container,
        precision=sim.precision,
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
        grain_names=tuple(g.name for g in sim.grains),
        frames=recorded_frames,
    )
