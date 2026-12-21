"""~200-LOC pure-NumPy f64 DEM physics reference oracle for pySedPack parity tests.

Implements exact dimensionless Hertz-Mindlin normal contact + Cundall-Strack persistent
tangential spring-dashpot (xi_t) + Coulomb slip + elastic-plastic rolling resistance (xi_r)
+ rigid box/periodic walls + one-way Ferguson-Church fluid buoyancy & drag + symplectic
Velocity-Verlet integration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class OracleMaterial:
    youngs_mod: float = 1.0
    poisson: float = 0.25
    friction: float = 0.5
    rolling_friction: float = 0.05
    restitution: float = 0.5
    density: float = 1.0

    @property
    def shear_mod(self) -> float:
        return self.youngs_mod / (2.0 * (1.0 + self.poisson))


@dataclass
class OracleFluid:
    enabled: bool = False
    density: float = 0.0
    viscosity: float = 0.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    drag_c1: float = 18.0
    drag_c2: float = 0.4


@dataclass
class OracleWorld:
    """Dimensionless f64 reference world (N ~ 1..200 spheres)."""

    pos: np.ndarray
    vel: np.ndarray
    omega: np.ndarray
    radius: np.ndarray
    mat_id: np.ndarray
    materials: list[OracleMaterial]
    gravity: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1e-4], dtype=np.float64))
    box_size: Optional[tuple[float, float, float]] = None
    periodic_xy: bool = False
    platen_z: Optional[float] = None
    platen_vz: float = 0.0
    stiffness_scale: float = 1.0
    fluid: OracleFluid = field(default_factory=OracleFluid)
    step: int = 0
    time: float = 0.0

    def __post_init__(self) -> None:
        self.pos = np.asarray(self.pos, dtype=np.float64).copy()
        self.vel = np.asarray(self.vel, dtype=np.float64).copy()
        self.omega = np.asarray(self.omega, dtype=np.float64).copy()
        self.radius = np.asarray(self.radius, dtype=np.float64).copy()
        self.mat_id = np.asarray(self.mat_id, dtype=np.int32).copy()
        self.gravity = np.asarray(self.gravity, dtype=np.float64).copy()
        n = len(self.radius)
        self.mass = np.array(
            [(4.0 / 3.0) * math.pi * (self.radius[i] ** 3) * self.materials[self.mat_id[i]].density for i in range(n)],
            dtype=np.float64,
        )
        self.inertia = 0.4 * self.mass * (self.radius ** 2)
        self.force = np.zeros((n, 3), dtype=np.float64)
        self.torque = np.zeros((n, 3), dtype=np.float64)
        self.pair_xi_t: dict[tuple[int, int], np.ndarray] = {}
        self.pair_xi_r: dict[tuple[int, int], np.ndarray] = {}
        self.wall_xi_t: dict[tuple[int, int], np.ndarray] = {}
        self.wall_xi_r: dict[tuple[int, int], np.ndarray] = {}
        self.last_max_overlap_ratio: float = 0.0
        self.last_platen_force: float = 0.0

    @staticmethod
    def _beta_from_restitution(e: float) -> float:
        e_c = min(max(e, 1e-6), 1.0)
        if e_c >= 1.0 - 1e-12:
            return 0.0
        ln_e = math.log(e_c)
        return ln_e / math.sqrt(ln_e * ln_e + math.pi * math.pi)

    def _rel_vec(self, i: int, j: int) -> np.ndarray:
        d = self.pos[j] - self.pos[i]
        if self.periodic_xy and self.box_size is not None:
            for ax in (0, 1):
                L = self.box_size[ax]
                if d[ax] > 0.5 * L:
                    d[ax] -= L
                elif d[ax] < -0.5 * L:
                    d[ax] += L
        return d

    def _hertz_mindlin_contact(
        self,
        n_vec: np.ndarray,
        delta: float,
        r_eff: float,
        m_eff: float,
        e_eff: float,
        g_eff: float,
        mu: float,
        mu_r: float,
        e_rest: float,
        v_rel: np.ndarray,
        omega_rel: np.ndarray,
        xi_t: np.ndarray,
        xi_r: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (force_on_i, rolling_torque_on_i, new_xi_t, new_xi_r). n_vec points i -> j."""
        sqrt_rd = math.sqrt(r_eff * delta)
        k_n = (4.0 / 3.0) * e_eff * math.sqrt(r_eff)
        s_n = 2.0 * e_eff * sqrt_rd
        s_t = 8.0 * g_eff * sqrt_rd
        beta = self._beta_from_restitution(e_rest)
        c_damp = -2.0 * math.sqrt(5.0 / 6.0) * beta
        gamma_n = c_damp * math.sqrt(s_n * m_eff)
        gamma_t = c_damp * math.sqrt(s_t * m_eff)

        v_n = float(np.dot(v_rel, n_vec))
        # Approach velocity is -v_n when v_rel = v_j - v_i and n_vec = i -> j
        f_n = max(0.0, k_n * (delta ** 1.5) - gamma_n * v_n)
        f_normal = -f_n * n_vec  # pushes i away from j

        v_t = v_rel - v_n * n_vec
        # Project prior xi_t onto current tangent plane and advance
        xi_t_new = xi_t - float(np.dot(xi_t, n_vec)) * n_vec + v_t * dt
        f_t = s_t * xi_t_new + gamma_t * v_t
        f_t_mag = float(np.linalg.norm(f_t))
        f_t_max = mu * f_n
        if f_t_mag > f_t_max and f_t_mag > 1e-30:
            scale = f_t_max / f_t_mag
            f_t = f_t * scale
            if s_t > 1e-30:
                xi_t_new = f_t / s_t

        # Rolling resistance torque opposing relative rotation
        xi_r_new = xi_r - float(np.dot(xi_r, n_vec)) * n_vec + (omega_rel - float(np.dot(omega_rel, n_vec)) * n_vec) * dt
        k_r = s_t * (r_eff ** 2)
        t_r = -k_r * xi_r_new
        t_r_mag = float(np.linalg.norm(t_r))
        t_r_max = mu_r * r_eff * f_n
        if t_r_mag > t_r_max and t_r_mag > 1e-30:
            t_r = t_r * (t_r_max / t_r_mag)
            if k_r > 1e-30:
                xi_r_new = -t_r / k_r

        return f_normal + f_t, t_r, xi_t_new, xi_r_new

    def compute_forces(self, dt: float) -> None:
        n = len(self.radius)
        self.force.fill(0.0)
        self.torque.fill(0.0)
        self.last_max_overlap_ratio = 0.0
        self.last_platen_force = 0.0

        # Gravity + one-way fluid buoyancy & Ferguson-Church drag
        for i in range(n):
            vol = (4.0 / 3.0) * math.pi * (self.radius[i] ** 3)
            if self.fluid.enabled:
                rho_s = self.materials[self.mat_id[i]].density
                self.force[i] += (rho_s - self.fluid.density) * vol * self.gravity
                v_rel = self.fluid.velocity - self.vel[i]
                speed = float(np.linalg.norm(v_rel))
                if speed > 1e-30:
                    d = 2.0 * self.radius[i]
                    # Ferguson-Church (2004) consistent drag law:
                    # F_d = (pi/8) * rho_f * d^2 * C_D * |v_rel| * v_rel
                    # with C_D = (2*C1/3)/Re + C2 * sqrt(...) => exact match to w_s = R*g*d^2 / (C1*nu + sqrt(0.75*C2*R*g*d^3))
                    # Specifically, C_D(Re) = (4/3) * (C1/Re + sqrt(0.75*C2))^2?
                    # Exact algebraic inversion of Ferguson-Church for any speed v:
                    # Wait: at terminal velocity, (pi/6)*d^3*(rho_s-rho_f)*g = F_d.
                    # With F_d = (pi/6)*d^3*rho_f * [ (C1*nu*v)/d^2 + ... ]
                    # Let's use the exact Ferguson-Church drag coefficient:
                    # From w = R*g*d^2 / (C1*nu + sqrt(0.75*C2*R*g*d^3)), letting x = sqrt(0.75*C2*R*g*d^3):
                    # R*g*d^2 = w * (C1*nu + sqrt(0.75*C2*R*g*d^3)) => quadratic in sqrt(R*g):
                    # Better: C_D(Re) = (2*C1/(3*Re) + sqrt(C2))^2? Check:
                    # If C_D = (24/Re) at Re->0 -> F_d = 3*pi*mu*d*v -> w = R*g*d^2/(18*nu) => C1=18!
                    # At Re->inf -> C_D = C2 -> F_d = (pi/8)*rho_f*d^2*C2*v^2 = (pi/6)*d^3*(rho_s-rho_f)*g => w = sqrt((4/3)*R*g*d/C2) = R*g*d^2 / sqrt(0.75*C2*R*g*d^3)!
                    # Exact monotonic blend matching both asymptotes AND Ferguson-Church equation:
                    nu = self.fluid.viscosity / max(self.fluid.density, 1e-30)
                    # Solve (R*g) from w = speed:
                    # Let a = speed, b = C1*nu/d^2, c = sqrt(0.75*C2*d)*speed / d^2 -> exact drag acceleration:
                    # From R*g = a*(C1*nu + sqrt(0.75*C2*d^3*R*g))/d^2:
                    # Let u = sqrt(R*g) > 0: u^2 - (speed*sqrt(0.75*C2)/sqrt(d))*u - speed*C1*nu/d^2 = 0
                    b_term = speed * math.sqrt(0.75 * self.fluid.drag_c2 / d)
                    c_term = speed * self.fluid.drag_c1 * nu / (d * d)
                    u = 0.5 * (b_term + math.sqrt(b_term * b_term + 4.0 * c_term))
                    drag_mag = vol * self.fluid.density * (u * u)
                    self.force[i] += (drag_mag / speed) * v_rel
            else:
                self.force[i] += self.mass[i] * self.gravity

        # Pairwise sphere-sphere contacts (i < j)
        active_pairs: set[tuple[int, int]] = set()
        for i in range(n):
            mi = self.materials[self.mat_id[i]]
            ri = self.radius[i]
            for j in range(i + 1, n):
                d_vec = self._rel_vec(i, j)
                dist = float(np.linalg.norm(d_vec))
                r_sum = ri + self.radius[j]
                if dist < r_sum and dist > 1e-30:
                    key = (i, j)
                    active_pairs.add(key)
                    mj = self.materials[self.mat_id[j]]
                    rj = self.radius[j]
                    n_vec = d_vec / dist
                    delta = r_sum - dist
                    self.last_max_overlap_ratio = max(self.last_max_overlap_ratio, delta / min(2.0 * ri, 2.0 * rj))

                    r_eff = (ri * rj) / (ri + rj)
                    m_eff = (self.mass[i] * self.mass[j]) / (self.mass[i] + self.mass[j])
                    e_eff = self.stiffness_scale / (
                        (1.0 - mi.poisson ** 2) / mi.youngs_mod + (1.0 - mj.poisson ** 2) / mj.youngs_mod
                    )
                    g_eff = self.stiffness_scale / (
                        (2.0 - mi.poisson) / mi.shear_mod + (2.0 - mj.poisson) / mj.shear_mod
                    )
                    mu = min(mi.friction, mj.friction)
                    mu_r = min(mi.rolling_friction, mj.rolling_friction)
                    e_rest = math.sqrt(mi.restitution * mj.restitution)

                    # Relative surface velocity at contact point: v_c_j - v_c_i
                    v_rel = (
                        (self.vel[j] - self.vel[i])
                        + np.cross(self.omega[j], -rj * n_vec)
                        - np.cross(self.omega[i], ri * n_vec)
                    )
                    omega_rel = self.omega[i] - self.omega[j]
                    xi_t = self.pair_xi_t.get(key, np.zeros(3, dtype=np.float64))
                    xi_r = self.pair_xi_r.get(key, np.zeros(3, dtype=np.float64))

                    f_i, t_r, new_xi_t, new_xi_r = self._hertz_mindlin_contact(
                        n_vec, delta, r_eff, m_eff, e_eff, g_eff, mu, mu_r, e_rest,
                        v_rel, omega_rel, xi_t, xi_r, dt,
                    )
                    self.pair_xi_t[key] = new_xi_t
                    self.pair_xi_r[key] = new_xi_r

                    self.force[i] += f_i
                    self.force[j] -= f_i
                    f_t = f_i - float(np.dot(f_i, n_vec)) * n_vec
                    self.torque[i] += np.cross(ri * n_vec, f_t) + t_r
                    self.torque[j] += np.cross(-rj * n_vec, -f_t) - t_r

        # Drop broken contacts
        for k in list(self.pair_xi_t.keys()):
            if k not in active_pairs:
                del self.pair_xi_t[k]
                self.pair_xi_r.pop(k, None)

        # Rigid box walls + optional top platen
        if self.box_size is not None:
            lx, ly, lz = self.box_size
            active_walls: set[tuple[int, int]] = set()
            for i in range(n):
                mi = self.materials[self.mat_id[i]]
                ri = self.radius[i]
                e_eff = 0.5 * self.stiffness_scale * mi.youngs_mod / (1.0 - mi.poisson ** 2)
                g_eff = 0.5 * self.stiffness_scale * mi.shear_mod / (2.0 - mi.poisson)
                walls: list[tuple[int, np.ndarray, float, np.ndarray]] = [
                    (0, np.array([0.0, 0.0, -1.0]), ri - self.pos[i, 2], np.zeros(3)),
                ]
                if not self.periodic_xy:
                    walls.extend([
                        (1, np.array([-1.0, 0.0, 0.0]), ri - self.pos[i, 0], np.zeros(3)),
                        (2, np.array([1.0, 0.0, 0.0]), self.pos[i, 0] + ri - lx, np.zeros(3)),
                        (3, np.array([0.0, -1.0, 0.0]), ri - self.pos[i, 1], np.zeros(3)),
                        (4, np.array([0.0, 1.0, 0.0]), self.pos[i, 1] + ri - ly, np.zeros(3)),
                    ])
                z_top = self.platen_z if self.platen_z is not None else lz
                v_top = np.array([0.0, 0.0, self.platen_vz]) if self.platen_z is not None else np.zeros(3)
                walls.append((5, np.array([0.0, 0.0, 1.0]), self.pos[i, 2] + ri - z_top, v_top))

                for wid, n_vec, delta, v_wall in walls:
                    if delta > 0.0:
                        wkey = (i, wid)
                        active_walls.add(wkey)
                        self.last_max_overlap_ratio = max(self.last_max_overlap_ratio, delta / (2.0 * ri))
                        v_rel = v_wall - (self.vel[i] + np.cross(self.omega[i], ri * n_vec))
                        xi_t = self.wall_xi_t.get(wkey, np.zeros(3, dtype=np.float64))
                        xi_r = self.wall_xi_r.get(wkey, np.zeros(3, dtype=np.float64))
                        f_i, t_r, new_xi_t, new_xi_r = self._hertz_mindlin_contact(
                            n_vec, delta, ri, self.mass[i], e_eff, g_eff,
                            mi.friction, mi.rolling_friction, mi.restitution,
                            v_rel, self.omega[i], xi_t, xi_r, dt,
                        )
                        self.wall_xi_t[wkey] = new_xi_t
                        self.wall_xi_r[wkey] = new_xi_r
                        self.force[i] += f_i
                        f_t = f_i - float(np.dot(f_i, n_vec)) * n_vec
                        self.torque[i] += np.cross(ri * n_vec, f_t) + t_r
                        if wid == 5:
                            self.last_platen_force += -float(np.dot(f_i, n_vec))
            for wk in list(self.wall_xi_t.keys()):
                if wk not in active_walls:
                    del self.wall_xi_t[wk]
                    self.wall_xi_r.pop(wk, None)

    def step_once(self, dt: float) -> None:
        """Symplectic Velocity-Verlet step."""
        if self.step == 0:
            self.compute_forces(dt)
        self.vel += 0.5 * dt * (self.force / self.mass[:, None])
        self.omega += 0.5 * dt * (self.torque / self.inertia[:, None])
        self.pos += dt * self.vel
        if self.periodic_xy and self.box_size is not None:
            self.pos[:, 0] = np.mod(self.pos[:, 0], self.box_size[0])
            self.pos[:, 1] = np.mod(self.pos[:, 1], self.box_size[1])
        if self.platen_z is not None:
            self.platen_z += self.platen_vz * dt
        self.compute_forces(dt)
        self.vel += 0.5 * dt * (self.force / self.mass[:, None])
        self.omega += 0.5 * dt * (self.torque / self.inertia[:, None])
        self.step += 1
        self.time += dt

    def step_n(self, n_steps: int, dt: float) -> None:
        for _ in range(n_steps):
            self.step_once(dt)

    def kinetic_energy(self) -> float:
        ke_trans = 0.5 * float(np.sum(self.mass * np.sum(self.vel ** 2, axis=1)))
        ke_rot = 0.5 * float(np.sum(self.inertia * np.sum(self.omega ** 2, axis=1)))
        return ke_trans + ke_rot

    def total_momentum(self) -> np.ndarray:
        return np.sum(self.mass[:, None] * self.vel, axis=0)
