use std::f64::consts::PI;
use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::state::{Real, World};

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

trait ActiveFlag: Copy {
    fn is_active(self) -> bool;
    #[cfg(test)]
    fn active_true() -> Self;
}

impl ActiveFlag for bool {
    #[inline]
    fn is_active(self) -> bool {
        self
    }
    #[cfg(test)]
    fn active_true() -> Self {
        true
    }
}

impl ActiveFlag for u8 {
    #[inline]
    fn is_active(self) -> bool {
        self != 0
    }
    #[cfg(test)]
    fn active_true() -> Self {
        1
    }
}

impl ActiveFlag for u32 {
    #[inline]
    fn is_active(self) -> bool {
        self != 0
    }
    #[cfg(test)]
    fn active_true() -> Self {
        1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PlatenMode {
    StressServo {
        target_stress: f64,
        gain: f64,
        max_vel: f64,
    },
    StrainRate {
        strain_rate: f64,
    },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct CompactionPlaten<R: Real> {
    pub normal: [f64; 3],
    pub offset: f64,
    pub velocity_n: f64,
    pub area: f64,
    pub mode: PlatenMode,
    pub last_normal_force: f64,
    pub last_stress: f64,
    pub last_inertial_number: f64,
    pub max_inertial_number: f64,
    #[serde(skip)]
    _marker: PhantomData<R>,
}

impl<R: Real> CompactionPlaten<R> {
    pub fn vertical(z_init: f64, area: f64, mode: PlatenMode) -> Self {
        Self {
            normal: [0.0, 0.0, -1.0],
            offset: z_init,
            velocity_n: 0.0,
            area,
            mode,
            last_normal_force: 0.0,
            last_stress: 0.0,
            last_inertial_number: 0.0,
            max_inertial_number: 1e-3,
            _marker: PhantomData,
        }
    }

    pub fn oblique(
        normal: [f64; 3],
        point_on_plane: [f64; 3],
        area: f64,
        mode: PlatenMode,
    ) -> Self {
        let norm = dot(normal, normal).sqrt();
        assert!(norm > 0.0, "CompactionPlaten normal must be non-zero");
        let n = [normal[0] / norm, normal[1] / norm, normal[2] / norm];
        let offset = -dot(n, point_on_plane);
        Self {
            normal: n,
            offset,
            velocity_n: 0.0,
            area,
            mode,
            last_normal_force: 0.0,
            last_stress: 0.0,
            last_inertial_number: 0.0,
            max_inertial_number: 1e-3,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn signed_distance(&self, pos: [f64; 3]) -> f64 {
        dot(self.normal, pos) + self.offset
    }

    pub fn eval_and_apply_contacts(&mut self, world: &mut World<R>) -> f64 {
        let n_grains = world.radius.len();
        let h = world.lattice.h_p_f64;
        let e_scale = world.stiffness_scale.to_f64().max(0.0);
        let n = self.normal;
        let v_platen = [
            n[0] * self.velocity_n,
            n[1] * self.velocity_n,
            n[2] * self.velocity_n,
        ];
        let mut total_fn = 0.0_f64;

        for i in 0..n_grains {
            if !ActiveFlag::is_active(world.active[i]) {
                continue;
            }
            let r = world.radius[i].to_f64();
            if r <= 0.0 {
                continue;
            }
            let pos = [
                world.cell[i][0] as f64 * h + world.offset[i][0].to_f64(),
                world.cell[i][1] as f64 * h + world.offset[i][1].to_f64(),
                world.cell[i][2] as f64 * h + world.offset[i][2].to_f64(),
            ];
            let delta = r - self.signed_distance(pos);
            if delta <= 0.0 {
                continue;
            }

            let mat = &world.materials[world.mat_id[i] as usize];
            let e_mod = mat.youngs_mod.to_f64() * e_scale;
            let nu = mat.poisson.to_f64();
            let mu = mat.friction.to_f64().max(0.0);
            let rest = mat.restitution.to_f64().clamp(1e-4, 1.0);

            let e_star = e_mod / (1.0 - nu * nu);
            let g_star = e_mod / (2.0 * (1.0 + nu) * (2.0 - nu));
            let sqrt_r_delta = (r * delta).sqrt();
            let fn_el = (4.0 / 3.0) * e_star * sqrt_r_delta * delta;

            let inv_m = world.inv_mass[i].to_f64();
            let mass = if inv_m > 0.0 { 1.0 / inv_m } else { 0.0 };
            let lever = (r - 0.5 * delta).max(0.0);
            let rc = [-lever * n[0], -lever * n[1], -lever * n[2]];

            let vi = [
                world.vel[i][0].to_f64(),
                world.vel[i][1].to_f64(),
                world.vel[i][2].to_f64(),
            ];
            let wi = [
                world.omega[i][0].to_f64(),
                world.omega[i][1].to_f64(),
                world.omega[i][2].to_f64(),
            ];
            let w_cross_rc = cross(wi, rc);
            let v_rel = [
                vi[0] + w_cross_rc[0] - v_platen[0],
                vi[1] + w_cross_rc[1] - v_platen[1],
                vi[2] + w_cross_rc[2] - v_platen[2],
            ];
            let vn_rel = dot(v_rel, n);

            let ln_e = rest.ln();
            let beta = -ln_e / (ln_e * ln_e + PI * PI).sqrt();
            let s_n = 2.0 * e_star * sqrt_r_delta;
            let gamma_n = 2.0 * (5.0 / 6.0_f64).sqrt() * beta * (s_n * mass).sqrt();
            let fn_mag = (fn_el - gamma_n * vn_rel).max(0.0);
            if fn_mag <= 0.0 {
                continue;
            }

            let vt = [
                v_rel[0] - vn_rel * n[0],
                v_rel[1] - vn_rel * n[1],
                v_rel[2] - vn_rel * n[2],
            ];
            let vt_mag = dot(vt, vt).sqrt();
            let ft = if vt_mag > 1e-15 && mu > 0.0 {
                let s_t = 8.0 * g_star * sqrt_r_delta;
                let gamma_t = 2.0 * (5.0 / 6.0_f64).sqrt() * beta.max(0.5) * (s_t * mass).sqrt();
                let ft_limit = mu * fn_mag;
                let ft_mag = if gamma_t > 0.0 {
                    (gamma_t * vt_mag).min(ft_limit)
                } else {
                    ft_limit
                };
                let scale = -ft_mag / vt_mag;
                [vt[0] * scale, vt[1] * scale, vt[2] * scale]
            } else {
                [0.0, 0.0, 0.0]
            };

            let f_total = [
                fn_mag * n[0] + ft[0],
                fn_mag * n[1] + ft[1],
                fn_mag * n[2] + ft[2],
            ];
            let tau = cross(rc, ft);

            for k in 0..3 {
                world.force[i][k] = R::from_f64(world.force[i][k].to_f64() + f_total[k]);
                world.torque[i][k] = R::from_f64(world.torque[i][k].to_f64() + tau[k]);
            }
            total_fn += fn_mag;
        }

        self.last_normal_force = total_fn;
        self.last_stress = if self.area > 0.0 { total_fn / self.area } else { 0.0 };
        total_fn
    }

    pub fn advance(&mut self, dt: f64, mean_diameter: f64, grain_density: f64, sample_height: f64) {
        let mut v_n = match self.mode {
            PlatenMode::StressServo {
                target_stress,
                gain,
                max_vel,
            } => {
                let cap = max_vel.abs();
                (gain * (target_stress - self.last_stress)).clamp(-cap, cap)
            }
            PlatenMode::StrainRate { strain_rate } => strain_rate * sample_height.max(0.0),
        };

        let stress_ref = match self.mode {
            PlatenMode::StressServo { target_stress, .. } => {
                self.last_stress.max(0.05 * target_stress.abs())
            }
            _ => self.last_stress,
        };
        let mut inertial = 0.0;
        if stress_ref > 0.0
            && sample_height > 0.0
            && mean_diameter > 0.0
            && grain_density > 0.0
        {
            let coeff = (mean_diameter / sample_height) * (grain_density / stress_ref).sqrt();
            let raw_i = v_n.abs() * coeff;
            if self.max_inertial_number > 0.0 && raw_i > self.max_inertial_number {
                v_n *= self.max_inertial_number / raw_i;
                inertial = self.max_inertial_number;
            } else {
                inertial = raw_i;
            }
        }

        self.velocity_n = v_n;
        self.last_inertial_number = inertial;
        self.offset -= self.velocity_n * dt;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StiffnessRamp {
    pub e_start_scale: f64,
    pub e_end_scale: f64,
    pub total_steps: u64,
    pub current_step: u64,
}

impl StiffnessRamp {
    pub fn new(e_start_scale: f64, e_end_scale: f64, total_steps: u64) -> Self {
        Self {
            e_start_scale,
            e_end_scale,
            total_steps,
            current_step: 0,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.current_step >= self.total_steps
    }

    pub fn current_scale(&self) -> f64 {
        if self.total_steps == 0 || self.current_step >= self.total_steps {
            return self.e_end_scale;
        }
        if self.current_step == 0 {
            return self.e_start_scale;
        }
        let u = (self.current_step as f64) / (self.total_steps as f64);
        let s = 0.5 * (1.0 - (PI * u).cos());
        if self.e_start_scale > 0.0 && self.e_end_scale > 0.0 {
            let log_a = self.e_start_scale.ln();
            let log_b = self.e_end_scale.ln();
            (log_a + s * (log_b - log_a)).exp()
        } else {
            self.e_start_scale + s * (self.e_end_scale - self.e_start_scale)
        }
    }

    pub fn step(&mut self) -> f64 {
        if self.current_step < self.total_steps {
            self.current_step += 1;
        }
        self.current_scale()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct DensityScaler;

impl DensityScaler {
    pub fn max_safe_mass_scale(
        strain_rate: f64,
        mean_d: f64,
        rho: f64,
        stress: f64,
        max_i: f64,
    ) -> f64 {
        if stress <= 0.0 || max_i <= 0.0 || rho <= 0.0 || mean_d <= 0.0 {
            return 1.0;
        }
        let sr = strain_rate.abs();
        let denom = sr * sr * mean_d * mean_d * rho;
        if denom <= 0.0 {
            return 1.0;
        }
        ((max_i * max_i * stress) / denom).max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{ContainerShape, Material};

    fn push_active<T: ActiveFlag>(v: &mut Vec<T>) {
        v.push(T::active_true());
    }

    fn push_zero<T: From<u8>>(v: &mut Vec<T>) {
        v.push(T::from(0u8));
    }

    fn single_grain_world(pos: [f64; 3], radius: f64) -> World<f64> {
        let mat = Material {
            youngs_mod: 70e9,
            poisson: 0.25,
            friction: 0.5,
            rolling_friction: 0.1,
            restitution: 0.8,
            density: 2650.0,
        };
        let mass = (4.0 / 3.0) * PI * radius.powi(3) * mat.density;
        let mut w = World::new(
            crate::units::UnitSystem::new(1.0, 1.0, 1.0),
            0,
            ContainerShape::Box {
                width: 0.1,
                depth: 0.1,
                height: 0.2,
                lateral: crate::state::BoundaryMode::Fixed,
                periodic_x: None,
                periodic_y: None,
                z_locked_2d: false,
            },
        );
        w.add_material(mat);
        w.cell.push([0, 0, 0]);
        w.offset.push(pos);
        w.vel.push([0.0, 0.0, 0.0]);
        w.omega.push([0.0, 0.0, 0.0]);
        w.force.push([0.0, 0.0, 0.0]);
        w.torque.push([0.0, 0.0, 0.0]);
        w.radius.push(radius);
        w.inv_mass.push(1.0 / mass);
        push_zero(&mut w.mat_id);
        push_active(&mut w.active);
        w
    }

    #[test]
    fn test_vertical_hertz_contact() {
        let r = 0.005;
        let delta = 0.001;
        let mut w = single_grain_world([0.05, 0.05, 0.099], r);
        let area = 0.01;
        let mut platen =
            CompactionPlaten::vertical(0.103, area, PlatenMode::StrainRate { strain_rate: 0.0 });
        let fn_tot = platen.eval_and_apply_contacts(&mut w);

        let e_star = 70e9 / (1.0 - 0.25_f64.powi(2));
        let expected = (4.0 / 3.0) * e_star * r.sqrt() * delta.powf(1.5);
        assert!((fn_tot - expected).abs() / expected < 1e-12);
        assert!(w.force[0][0].abs() < 1e-12);
        assert!(w.force[0][1].abs() < 1e-12);
        assert!((w.force[0][2] + expected).abs() / expected < 1e-12);
        assert!((platen.last_stress - expected / area).abs() / (expected / area) < 1e-12);
    }

    #[test]
    fn test_oblique_30deg_normal_direction() {
        let theta = 30.0_f64.to_radians();
        let raw_n = [2.0 * theta.sin(), 0.0, -2.0 * theta.cos()];
        let mut platen = CompactionPlaten::oblique(
            raw_n,
            [0.0, 0.0, 0.0],
            0.01,
            PlatenMode::StrainRate { strain_rate: 0.0 },
        );
        let n = platen.normal;
        assert!((dot(n, n) - 1.0).abs() < 1e-12);
        assert!((n[0] - 0.5).abs() < 1e-12);
        assert!((n[2] + (3.0_f64).sqrt() * 0.5).abs() < 1e-12);

        let r = 0.005;
        let d = 0.004;
        let mut w = single_grain_world([d * n[0], d * n[1], d * n[2]], r);
        let fn_tot = platen.eval_and_apply_contacts(&mut w);
        assert!(fn_tot > 0.0);
        for k in 0..3 {
            assert!((w.force[0][k] - fn_tot * n[k]).abs() / fn_tot < 1e-12);
        }
    }

    #[test]
    fn test_stiffness_ramp_monotonic() {
        let mut ramp = StiffnessRamp::new(0.01, 1.0, 100);
        assert!(!ramp.is_complete());
        let mut prev = ramp.current_scale();
        assert!((prev - 0.01).abs() < 1e-12);
        for step in 1..=100 {
            let cur = ramp.step();
            assert!(cur > prev, "non-monotonic at step {step}: {cur} <= {prev}");
            if step == 50 {
                assert!((cur - 0.1).abs() < 1e-12);
            }
            prev = cur;
        }
        assert!(ramp.is_complete());
        assert!((ramp.current_scale() - 1.0).abs() < 1e-12);
        assert!((ramp.step() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_servo_advance_and_inertial_throttling() {
        let mut platen = CompactionPlaten::<f64>::vertical(
            0.1,
            0.01,
            PlatenMode::StressServo {
                target_stress: 1e6,
                gain: 1e-3,
                max_vel: 5.0,
            },
        );
        platen.last_stress = 1e3;
        let dt = 1e-4;
        platen.advance(dt, 1e-3, 2650.0, 0.1);

        assert!(platen.velocity_n > 0.0 && platen.velocity_n < 5.0);
        assert!((platen.last_inertial_number - platen.max_inertial_number).abs() < 1e-12);
        assert!((platen.offset - (0.1 - platen.velocity_n * dt)).abs() < 1e-15);

        let alpha = DensityScaler::max_safe_mass_scale(0.01, 1e-3, 2650.0, 1e5, 1e-3);
        let i_scaled = 0.01 * 1e-3 * (alpha * 2650.0 / 1e5).sqrt();
        assert!(alpha > 1.0);
        assert!((i_scaled - 1e-3).abs() < 1e-12);
    }
}
