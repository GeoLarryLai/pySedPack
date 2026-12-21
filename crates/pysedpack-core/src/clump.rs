use std::f64::consts::PI;

use crate::state::{Real, World};

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Normalize a `[w, x, y, z]` quaternion, returning identity on degenerate input.
#[inline]
pub fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 > 1.0e-30 && n2.is_finite() {
        let inv = 1.0 / n2.sqrt();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}

/// Hamilton product of two `[w, x, y, z]` quaternions.
#[inline]
pub fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Rotate a body-frame vector into the world frame using unit quaternion `q`.
#[inline]
pub fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let qv = [q[1], q[2], q[3]];
    let c1 = cross(qv, v);
    let t = [2.0 * c1[0], 2.0 * c1[1], 2.0 * c1[2]];
    let c2 = cross(qv, t);
    [
        v[0] + q[0] * t[0] + c2[0],
        v[1] + q[0] * t[1] + c2[1],
        v[2] + q[0] * t[2] + c2[2],
    ]
}

/// Rotate a world-frame vector into the body frame using `q^{-1}`.
#[inline]
pub fn quat_rotate_inv(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    quat_rotate([q[0], -q[1], -q[2], -q[3]], v)
}

/// Advance unit quaternion `q` over `dt` under world-frame angular velocity `omega_world`.
#[inline]
pub fn quat_integrate(q: [f64; 4], omega_world: [f64; 3], dt: f64) -> [f64; 4] {
    let w2 = omega_world[0] * omega_world[0]
        + omega_world[1] * omega_world[1]
        + omega_world[2] * omega_world[2];
    let w_mag = w2.sqrt();
    let theta = w_mag * dt;
    let dq = if theta > 1.0e-12 {
        let (sh, ch) = (0.5 * theta).sin_cos();
        let scale = sh / w_mag;
        [
            ch,
            omega_world[0] * scale,
            omega_world[1] * scale,
            omega_world[2] * scale,
        ]
    } else {
        [
            1.0 - 0.125 * theta * theta,
            0.5 * omega_world[0] * dt,
            0.5 * omega_world[1] * dt,
            0.5 * omega_world[2] * dt,
        ]
    };
    quat_normalize(quat_mul(dq, q))
}

#[inline]
fn dlm_axis_step(q: &mut [f64; 4], lb: &mut [f64; 3], inv_i: [f64; 3], axis: usize, h: f64) {
    let theta = lb[axis] * inv_i[axis] * h;
    if theta.abs() < 1.0e-18 {
        return;
    }
    let (s, c) = theta.sin_cos();
    let (sh, ch) = (0.5 * theta).sin_cos();
    let dq = match axis {
        0 => {
            let (ly, lz) = (lb[1], lb[2]);
            lb[1] = c * ly + s * lz;
            lb[2] = -s * ly + c * lz;
            [ch, sh, 0.0, 0.0]
        }
        1 => {
            let (lx, lz) = (lb[0], lb[2]);
            lb[0] = c * lx - s * lz;
            lb[2] = s * lx + c * lz;
            [ch, 0.0, sh, 0.0]
        }
        _ => {
            let (lx, ly) = (lb[0], lb[1]);
            lb[0] = c * lx + s * ly;
            lb[1] = -s * lx + c * ly;
            [ch, 0.0, 0.0, sh]
        }
    };
    *q = quat_mul(*q, dq);
}

#[inline]
fn dlm_free_rotate(q: &mut [f64; 4], lb: &mut [f64; 3], inv_i: [f64; 3], dt: f64) {
    let half = 0.5 * dt;
    dlm_axis_step(q, lb, inv_i, 0, half);
    dlm_axis_step(q, lb, inv_i, 1, half);
    dlm_axis_step(q, lb, inv_i, 2, dt);
    dlm_axis_step(q, lb, inv_i, 1, half);
    dlm_axis_step(q, lb, inv_i, 0, half);
    *q = quat_normalize(*q);
}

#[derive(Debug, Clone)]
pub struct ClumpBody {
    pub pos: [f64; 3],
    pub vel: [f64; 3],
    pub quat: [f64; 4],
    pub omega_world: [f64; 3],
    pub mass: f64,
    pub inv_mass: f64,
    pub inertia_body: [f64; 3],
    pub inv_inertia_body: [f64; 3],
    pub force: [f64; 3],
    pub torque: [f64; 3],
    pub sphere_indices: Vec<usize>,
    pub local_offsets: Vec<[f64; 3]>,
    pub mat_id: u16,
    pub active: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ClumpSystem {
    pub clumps: Vec<ClumpBody>,
    pub sphere_to_clump: Vec<Option<usize>>,
}

impl ClumpSystem {
    pub fn new() -> Self {
        Self::default()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_clump<R: Real>(
        &mut self,
        world: &mut World<R>,
        com_pos: [f64; 3],
        vel: [f64; 3],
        quat: [f64; 4],
        local_offsets: &[[f64; 3]],
        sub_radii: &[f64],
        mat_id: u16,
        active: bool,
    ) -> usize {
        assert_eq!(local_offsets.len(), sub_radii.len());
        assert!(!local_offsets.is_empty());

        let q = quat_normalize(quat);
        let density = world.materials[mat_id as usize].density.to_f64();

        let mut mass = 0.0;
        let mut inertia_body = [0.0; 3];
        for (off, &r) in local_offsets.iter().zip(sub_radii.iter()) {
            let m_i = (4.0 / 3.0) * PI * r * r * r * density;
            let i_self = 0.4 * m_i * r * r;
            mass += m_i;
            inertia_body[0] += i_self + m_i * (off[1] * off[1] + off[2] * off[2]);
            inertia_body[1] += i_self + m_i * (off[0] * off[0] + off[2] * off[2]);
            inertia_body[2] += i_self + m_i * (off[0] * off[0] + off[1] * off[1]);
        }

        let inv_mass = if active && mass > 0.0 { 1.0 / mass } else { 0.0 };
        let inv_inertia_body = if active {
            [
                if inertia_body[0] > 0.0 { 1.0 / inertia_body[0] } else { 0.0 },
                if inertia_body[1] > 0.0 { 1.0 / inertia_body[1] } else { 0.0 },
                if inertia_body[2] > 0.0 { 1.0 / inertia_body[2] } else { 0.0 },
            ]
        } else {
            [0.0; 3]
        };

        let clump_id = self.clumps.len();
        let mut sphere_indices = Vec::with_capacity(local_offsets.len());
        let vel_r = [R::from_f64(vel[0]), R::from_f64(vel[1]), R::from_f64(vel[2])];

        for (off, &r) in local_offsets.iter().zip(sub_radii.iter()) {
            let rw = quat_rotate(q, *off);
            let p_abs = [com_pos[0] + rw[0], com_pos[1] + rw[1], com_pos[2] + rw[2]];
            let s_idx = world.add_sphere(p_abs, vel_r, R::from_f64(r), mat_id, active);
            world.inv_mass[s_idx] = R::from_f64(inv_mass);
            if self.sphere_to_clump.len() <= s_idx {
                self.sphere_to_clump.resize(s_idx + 1, None);
            }
            self.sphere_to_clump[s_idx] = Some(clump_id);
            sphere_indices.push(s_idx);
        }

        self.clumps.push(ClumpBody {
            pos: com_pos,
            vel,
            quat: q,
            omega_world: [0.0; 3],
            mass,
            inv_mass,
            inertia_body,
            inv_inertia_body,
            force: [0.0; 3],
            torque: [0.0; 3],
            sphere_indices,
            local_offsets: local_offsets.to_vec(),
            mat_id,
            active,
        });
        clump_id
    }

    pub fn sync_subspheres_from_clumps<R: Real>(&self, world: &mut World<R>) {
        for c in &self.clumps {
            for (&s_idx, &local) in c.sphere_indices.iter().zip(c.local_offsets.iter()) {
                let rw = quat_rotate(c.quat, local);
                let p_abs = [c.pos[0] + rw[0], c.pos[1] + rw[1], c.pos[2] + rw[2]];
                let w_x_r = cross(c.omega_world, rw);
                let (cell, off) = world.lattice.decompose(p_abs);
                world.cell[s_idx] = cell;
                world.offset[s_idx] = off;
                world.vel[s_idx] = [
                    R::from_f64(c.vel[0] + w_x_r[0]),
                    R::from_f64(c.vel[1] + w_x_r[1]),
                    R::from_f64(c.vel[2] + w_x_r[2]),
                ];
                world.omega[s_idx] = [
                    R::from_f64(c.omega_world[0]),
                    R::from_f64(c.omega_world[1]),
                    R::from_f64(c.omega_world[2]),
                ];
                world.active[s_idx] = u8::from(c.active);
            }
        }
    }

    pub fn gather_forces_from_subspheres<R: Real>(&mut self, world: &World<R>) {
        for c in &mut self.clumps {
            let mut f_sum = [0.0; 3];
            let mut t_sum = [0.0; 3];
            for (&s_idx, &local) in c.sphere_indices.iter().zip(c.local_offsets.iter()) {
                let fi = [
                    world.force[s_idx][0].to_f64(),
                    world.force[s_idx][1].to_f64(),
                    world.force[s_idx][2].to_f64(),
                ];
                let ti = [
                    world.torque[s_idx][0].to_f64(),
                    world.torque[s_idx][1].to_f64(),
                    world.torque[s_idx][2].to_f64(),
                ];
                let rw = quat_rotate(c.quat, local);
                let r_x_f = cross(rw, fi);
                for d in 0..3 {
                    f_sum[d] += fi[d];
                    t_sum[d] += ti[d] + r_x_f[d];
                }
            }
            c.force = f_sum;
            c.torque = t_sum;
        }
    }

    pub fn predict_clumps(&mut self, dt: f64, gravity: [f64; 3], z_locked_2d: bool) {
        let half_dt = 0.5 * dt;
        for c in &mut self.clumps {
            if !c.active || c.inv_mass == 0.0 {
                continue;
            }
            let g = if z_locked_2d { [gravity[0], gravity[1], 0.0] } else { gravity };
            if z_locked_2d {
                c.vel[2] = 0.0;
                c.force[2] = 0.0;
            }
            for d in 0..3 {
                let v_half = c.vel[d] + half_dt * (c.force[d] * c.inv_mass + g[d]);
                c.pos[d] += dt * v_half;
                c.vel[d] = v_half + half_dt * g[d];
            }
            if z_locked_2d {
                c.vel[2] = 0.0;
                c.omega_world[0] = 0.0;
                c.omega_world[1] = 0.0;
                c.omega_world[2] += half_dt * c.torque[2] * c.inv_inertia_body[2];
                c.quat = quat_integrate(c.quat, c.omega_world, dt);
            } else {
                let wb = quat_rotate_inv(c.quat, c.omega_world);
                let tau_b = quat_rotate_inv(c.quat, c.torque);
                let mut lb = [
                    c.inertia_body[0] * wb[0] + half_dt * tau_b[0],
                    c.inertia_body[1] * wb[1] + half_dt * tau_b[1],
                    c.inertia_body[2] * wb[2] + half_dt * tau_b[2],
                ];
                dlm_free_rotate(&mut c.quat, &mut lb, c.inv_inertia_body, dt);
                let wb_new = [
                    lb[0] * c.inv_inertia_body[0],
                    lb[1] * c.inv_inertia_body[1],
                    lb[2] * c.inv_inertia_body[2],
                ];
                c.omega_world = quat_rotate(c.quat, wb_new);
            }
        }
    }

    pub fn correct_clumps(&mut self, dt: f64, z_locked_2d: bool) {
        let half_dt = 0.5 * dt;
        for c in &mut self.clumps {
            if !c.active || c.inv_mass == 0.0 {
                continue;
            }
            for d in 0..3 {
                c.vel[d] += half_dt * c.force[d] * c.inv_mass;
            }
            if z_locked_2d {
                c.vel[2] = 0.0;
                c.omega_world[0] = 0.0;
                c.omega_world[1] = 0.0;
                c.omega_world[2] += half_dt * c.torque[2] * c.inv_inertia_body[2];
            } else {
                let wb = quat_rotate_inv(c.quat, c.omega_world);
                let tau_b = quat_rotate_inv(c.quat, c.torque);
                let wb_new = [
                    wb[0] + half_dt * tau_b[0] * c.inv_inertia_body[0],
                    wb[1] + half_dt * tau_b[1] * c.inv_inertia_body[1],
                    wb[2] + half_dt * tau_b[2] * c.inv_inertia_body[2],
                ];
                c.omega_world = quat_rotate(c.quat, wb_new);
            }
        }
    }

    pub fn total_kinetic_energy(&self) -> f64 {
        let mut ke = 0.0;
        for c in &self.clumps {
            if !c.active {
                continue;
            }
            let v2 = c.vel[0] * c.vel[0] + c.vel[1] * c.vel[1] + c.vel[2] * c.vel[2];
            let wb = quat_rotate_inv(c.quat, c.omega_world);
            let rot = c.inertia_body[0] * wb[0] * wb[0]
                + c.inertia_body[1] * wb[1] * wb[1]
                + c.inertia_body[2] * wb[2] * wb[2];
            ke += 0.5 * (c.mass * v2 + rot);
        }
        ke
    }
}

/// Walton-Braun / Thornton-Ning hysteretic elasto-plastic normal force law.
/// Accepts `plastic_ratio` as either a plastic-overlap fraction in `(0, 1)` or
/// a Walton-Braun unloading-to-loading stiffness ratio `> 1`.
pub fn eval_tier_a_plastic_normal(
    delta: f64,
    k_load: f64,
    max_overlap: &mut f64,
    plastic_state: &mut f64,
    yield_overlap: f64,
    plastic_ratio: f64,
) -> f64 {
    if delta <= 0.0 || k_load <= 0.0 {
        return 0.0;
    }
    let eta = if plastic_ratio <= 0.0 || (plastic_ratio - 1.0).abs() < 1.0e-15 {
        0.0
    } else if plastic_ratio < 1.0 {
        plastic_ratio
    } else {
        1.0 - 1.0 / plastic_ratio
    };

    if delta >= *max_overlap {
        *max_overlap = delta;
        if eta > 0.0 && delta > yield_overlap {
            let dp = eta * (delta - yield_overlap);
            if dp > *plastic_state {
                *plastic_state = dp;
            }
        }
        // Hertz loading below yield; linear plastic hardening with continuous slope above yield.
        if delta <= yield_overlap || yield_overlap <= 0.0 {
            return k_load * delta * delta.sqrt();
        }
        let f_y = k_load * yield_overlap * yield_overlap.sqrt();
        let k_y = 1.5 * k_load * yield_overlap.sqrt();
        return f_y + k_y * (delta - yield_overlap);
    }

    if *max_overlap <= yield_overlap || *plastic_state <= 0.0 || eta == 0.0 {
        return k_load * delta * delta.sqrt();
    }

    if delta <= *plastic_state {
        return 0.0;
    }

    let dm = *max_overlap;
    let f_max = if dm <= yield_overlap || yield_overlap <= 0.0 {
        k_load * dm * dm.sqrt()
    } else {
        k_load * yield_overlap * yield_overlap.sqrt() + 1.5 * k_load * yield_overlap.sqrt() * (dm - yield_overlap)
    };
    let span = (*max_overlap - *plastic_state).max(1.0e-30);
    let k_unload = f_max / span;
    (k_unload * (delta - *plastic_state)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ContainerShape, Material};
    use std::f64::consts::FRAC_1_SQRT_2;

    fn test_world() -> World<f64> {
        let mat = Material {
            youngs_mod: 1.0e7,
            poisson: 0.25,
            friction: 0.5,
            rolling_friction: 0.1,
            restitution: 0.5,
            density: 2650.0,
        };
        let container = ContainerShape::Box {
            width: 20.0,
            depth: 20.0,
            height: 20.0,
            lateral: crate::state::BoundaryMode::Fixed,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        };
        let mut w = World::new(crate::units::UnitSystem::new(1.0, 1.0, 1.0), 0, container);
        w.add_material(mat);
        w
    }

    fn world_ang_mom(c: &ClumpBody) -> [f64; 3] {
        let wb = quat_rotate_inv(c.quat, c.omega_world);
        let lb = [
            c.inertia_body[0] * wb[0],
            c.inertia_body[1] * wb[1],
            c.inertia_body[2] * wb[2],
        ];
        quat_rotate(c.quat, lb)
    }

    #[test]
    fn test_free_spinning_dumbbell_conservation() {
        let mut world = test_world();
        let mut sys = ClumpSystem::new();
        let offsets = [[-0.015, 0.0, 0.0], [0.015, 0.0, 0.0]];
        let radii = [0.01, 0.01];
        let cid = sys.add_clump(
            &mut world,
            [0.0, 0.0, 0.0],
            [0.5, -0.3, 0.2],
            [1.0, 0.0, 0.0, 0.0],
            &offsets,
            &radii,
            0,
            true,
        );
        sys.clumps[cid].omega_world = [4.0, 7.0, 3.0];

        let ke0 = sys.total_kinetic_energy();
        let l0 = world_ang_mom(&sys.clumps[cid]);
        let l0_mag = (l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2]).sqrt();

        let dt = 1.0e-4;
        for _ in 0..2000 {
            sys.predict_clumps(dt, [0.0; 3], false);
            sys.correct_clumps(dt, false);
        }

        let ke1 = sys.total_kinetic_energy();
        let l1 = world_ang_mom(&sys.clumps[cid]);
        let dl = ((l1[0] - l0[0]).powi(2) + (l1[1] - l0[1]).powi(2) + (l1[2] - l0[2]).powi(2))
            .sqrt();
        let q = sys.clumps[cid].quat;
        let q_norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();

        assert!((ke1 - ke0).abs() / ke0 < 1.0e-6, "KE drift: {ke0} -> {ke1}");
        assert!(dl / l0_mag < 1.0e-10, "L drift: {dl} / {l0_mag}");
        assert!((q_norm - 1.0).abs() < 1.0e-12);
        assert!((q[0] - 1.0).abs() > 1.0e-3);
    }

    #[test]
    fn test_subsphere_world_transforms() {
        let mut world = test_world();
        let mut sys = ClumpSystem::new();
        let q_z90 = [FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2];
        let offsets = [[-0.02, 0.0, 0.0], [0.02, 0.0, 0.0]];
        let radii = [0.01, 0.01];
        let cid = sys.add_clump(
            &mut world,
            [1.0, 2.0, 3.0],
            [0.5, 0.0, 0.0],
            q_z90,
            &offsets,
            &radii,
            0,
            true,
        );
        sys.clumps[cid].omega_world = [0.0, 0.0, 10.0];
        sys.sync_subspheres_from_clumps(&mut world);

        let s0 = sys.clumps[cid].sphere_indices[0];
        let s1 = sys.clumps[cid].sphere_indices[1];
        assert_eq!(sys.sphere_to_clump[s0], Some(cid));
        assert_eq!(sys.sphere_to_clump[s1], Some(cid));

        let p0 = world.lattice.reconstruct(world.cell[s0], world.offset[s0]);
        let p1 = world.lattice.reconstruct(world.cell[s1], world.offset[s1]);
        assert!((p0[0] - 1.0).abs() < 1.0e-12 && (p0[1] - 1.98).abs() < 1.0e-12);
        assert!((p1[0] - 1.0).abs() < 1.0e-12 && (p1[1] - 2.02).abs() < 1.0e-12);
        assert!((world.vel[s0][0] - 0.7).abs() < 1.0e-12);
        assert!((world.vel[s1][0] - 0.3).abs() < 1.0e-12);

        world.force[s0] = [1.0, 0.0, 0.0];
        world.force[s1] = [-1.0, 0.0, 0.0];
        sys.gather_forces_from_subspheres(&world);

        let c = &sys.clumps[cid];
        assert!(c.force[0].abs() < 1.0e-12 && c.force[1].abs() < 1.0e-12);
        assert!((c.torque[2] - 0.04).abs() < 1.0e-12);
    }

    #[test]
    fn test_tier_a_plastic_energy_dissipation() {
        let k_load = 1.0e5;
        let yield_overlap = 1.0e-5;
        let plastic_ratio = 0.5;
        let delta_peak = 1.0e-4;
        let n = 1000usize;
        let dd = delta_peak / n as f64;

        let mut max_ov = 0.0;
        let mut p_state = 0.0;
        let mut w_load = 0.0;
        let mut f_prev = 0.0;
        for i in 1..=n {
            let d = i as f64 * dd;
            let f = eval_tier_a_plastic_normal(d, k_load, &mut max_ov, &mut p_state, yield_overlap, plastic_ratio);
            w_load += 0.5 * (f_prev + f) * dd;
            f_prev = f;
        }

        let mut w_unload = 0.0;
        for i in (0..n).rev() {
            let d = i as f64 * dd;
            let f = eval_tier_a_plastic_normal(d, k_load, &mut max_ov, &mut p_state, yield_overlap, plastic_ratio);
            w_unload += 0.5 * (f_prev + f) * dd;
            f_prev = f;
        }

        let expected_dp = plastic_ratio * (delta_peak - yield_overlap);
        let diss = w_load - w_unload;

        assert!((max_ov - delta_peak).abs() < 1.0e-15);
        assert!((p_state - expected_dp).abs() < 1.0e-15);
        assert!(w_load > w_unload && w_unload > 0.0);
        assert!(diss > 0.1 * w_load, "plastic hysteresis must dissipate a significant fraction");
        // Hertz (delta^1.5) loading below yield, continuous at yield
        let f_y = k_load * yield_overlap * yield_overlap.sqrt();
        let (mut m2, mut p2) = (0.0, 0.0);
        let f_at_y = eval_tier_a_plastic_normal(yield_overlap, k_load, &mut m2, &mut p2, yield_overlap, plastic_ratio);
        assert!((f_at_y - f_y).abs() / f_y < 1.0e-12);
        // Zero force once unloaded below permanent plastic overlap
        let f_zero = eval_tier_a_plastic_normal(0.5 * expected_dp, k_load, &mut max_ov, &mut p_state, yield_overlap, plastic_ratio);
        assert_eq!(f_zero, 0.0);
    }
}
