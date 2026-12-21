//! Ambient fluid field, drag models and buoyancy/drag force application.
//!
//! Assumed helpers (adjust to the real `crate::state` / `crate::real` API if they differ):
//! - `Real::to_f64(self) -> f64` and `Real::from_f64(f64) -> Self`
//! - `World::position(i) -> [f64; 3]` (absolute position from `cell` + `offset`)
//! - `world.force`, `world.vel`: `Vec<[R; 3]>`; `world.radius`: `Vec<R>`; `world.active`: `Vec<bool>`

use crate::state::Real;
use crate::state::{ContainerShape, World};
use rayon::prelude::*;

const DEFAULT_KAPPA: f64 = 0.41;

#[derive(Clone, Debug)]
pub enum FlowProfile<R: Real> {
    Still,
    Uniform { velocity: [R; 3] },
    /// u(z) = base_vel + shear_rate_du_dz * (z - z_ref), shear applied to x and y.
    LinearShear {
        base_vel: [R; 3],
        shear_rate_du_dz: [R; 2],
        z_ref: R,
    },
    /// u(z) = u_star / kappa * ln(max(z, z0) / z0) along `direction_xy`.
    LogLaw {
        u_star: R,
        z0: R,
        direction_xy: [R; 2],
        kappa: R,
    },
}

impl<R: Real> FlowProfile<R> {
    /// Log-law profile with the default von Karman constant (0.41).
    pub fn log_law(u_star: R, z0: R, direction_xy: [R; 2]) -> Self {
        FlowProfile::LogLaw {
            u_star,
            z0,
            direction_xy,
            kappa: R::from_f64(DEFAULT_KAPPA),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum DragModel {
    /// Ferguson & Church (2004): Cd = (sqrt(c2) + sqrt(4 c1 / (3 Re)))^2.
    FergusonChurch { c1: f64, c2: f64 },
    /// Schiller-Naumann: Cd = 24/Re (1 + 0.15 Re^0.687) for Re < 1000, else 0.44.
    SchillerNaumann,
}

impl Default for DragModel {
    fn default() -> Self {
        DragModel::FergusonChurch { c1: 18.0, c2: 1.0 }
    }
}

#[derive(Clone, Debug)]
pub struct FluidField<R: Real> {
    pub enabled: bool,
    pub density: R,
    pub viscosity: R,
    pub profile: FlowProfile<R>,
    pub drag_model: DragModel,
    pub hindered_settling: bool,
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

impl<R: Real> FluidField<R> {
    /// Fluid velocity at `pos`.
    pub fn velocity_at(&self, pos: [f64; 3]) -> [f64; 3] {
        match &self.profile {
            FlowProfile::Still => [0.0; 3],
            FlowProfile::Uniform { velocity } => {
                [velocity[0].to_f64(), velocity[1].to_f64(), velocity[2].to_f64()]
            }
            FlowProfile::LinearShear {
                base_vel,
                shear_rate_du_dz,
                z_ref,
            } => {
                let dz = pos[2] - z_ref.to_f64();
                [
                    base_vel[0].to_f64() + shear_rate_du_dz[0].to_f64() * dz,
                    base_vel[1].to_f64() + shear_rate_du_dz[1].to_f64() * dz,
                    base_vel[2].to_f64(),
                ]
            }
            FlowProfile::LogLaw {
                u_star,
                z0,
                direction_xy,
                kappa,
            } => {
                let z0 = z0.to_f64();
                let kappa = kappa.to_f64();
                if !(z0 > 0.0) || !(kappa > 0.0) || pos[2] <= z0 {
                    return [0.0; 3];
                }
                let u = u_star.to_f64() / kappa * (pos[2].max(z0) / z0).ln();
                let dx = direction_xy[0].to_f64();
                let dy = direction_xy[1].to_f64();
                let n = (dx * dx + dy * dy).sqrt();
                if n < 1e-300 {
                    return [0.0; 3];
                }
                [u * dx / n, u * dy / n, 0.0]
            }
        }
    }

    /// Di Felice (1994) voidage function eps^(-beta(Re)), eps clamped to [0.2, 1.0].
    pub fn di_felice_factor(porosity: f64, re: f64) -> f64 {
        let eps = porosity.clamp(0.2, 1.0);
        let l = re.max(1e-6).log10();
        let beta = 3.7 - 0.65 * (-0.5 * (1.5 - l).powi(2)).exp();
        eps.powf(-beta)
    }

    /// Drag force on a sphere of `diameter` moving with relative velocity `v_rel`
    /// (particle minus fluid is NOT assumed: pass `v_fluid - v_particle` for a force on the particle).
    pub fn drag_force_sphere(&self, diameter: f64, v_rel: [f64; 3], local_porosity: f64) -> [f64; 3] {
        let speed = norm3(v_rel);
        let rho = self.density.to_f64();
        let mu = self.viscosity.to_f64();
        if speed < 1e-30 || diameter <= 0.0 || rho <= 0.0 || mu <= 0.0 {
            return [0.0; 3];
        }
        let re = rho * diameter * speed / mu;
        let cd = match self.drag_model {
            DragModel::FergusonChurch { c1, c2 } => {
                let a = 0.75 * c2.max(0.0);
                let t = a.sqrt() + (a + 4.0 * c1 / re).sqrt();
                t * t / 3.0
            }
            DragModel::SchillerNaumann => {
                if re < 1000.0 {
                    24.0 / re * (1.0 + 0.15 * re.powf(0.687))
                } else {
                    0.44
                }
            }
        };
        let area = std::f64::consts::PI * diameter * diameter * 0.25;
        let mut k = 0.5 * rho * cd * area * speed;
        if self.hindered_settling {
            let eps = local_porosity.clamp(0.2, 1.0);
            k *= eps * eps * Self::di_felice_factor(eps, eps * re);
        }
        [k * v_rel[0], k * v_rel[1], k * v_rel[2]]
    }

    /// Buoyancy + drag on one sphere. Zeroes Fz when `z_locked_2d`.
    pub fn sphere_force(
        &self,
        pos: [f64; 3],
        v_particle: [f64; 3],
        radius: f64,
        gravity: [f64; 3],
        porosity: f64,
        z_locked_2d: bool,
    ) -> [f64; 3] {
        self.sphere_force_with_drag_mult(pos, v_particle, radius, 1.0, gravity, porosity, z_locked_2d)
    }

    /// Buoyancy + drag on one sphere, with optional hydrodynamic diameter multiplier for
    /// bonded-cluster sub-spheres (drag computed at r_eq = radius * drag_mult and scaled by
    /// volume fraction (radius / r_eq)^3 so the cluster settles at its true equivalent speed).
    pub fn sphere_force_with_drag_mult(
        &self,
        pos: [f64; 3],
        v_particle: [f64; 3],
        radius: f64,
        drag_mult: f64,
        gravity: [f64; 3],
        porosity: f64,
        z_locked_2d: bool,
    ) -> [f64; 3] {
        let vol = 4.0 / 3.0 * std::f64::consts::PI * radius.powi(3);
        let rho = self.density.to_f64();
        let uf = self.velocity_at(pos);
        let v_rel = [
            uf[0] - v_particle[0],
            uf[1] - v_particle[1],
            uf[2] - v_particle[2],
        ];
        let m = drag_mult.max(1.0);
        let r_drag = radius * m;
        let vol_scale = 1.0 / (m * m * m);
        let raw_drag = self.drag_force_sphere(2.0 * r_drag, v_rel, porosity);
        let drag = [raw_drag[0] * vol_scale, raw_drag[1] * vol_scale, raw_drag[2] * vol_scale];
        let mut f = [
            drag[0] - rho * vol * gravity[0],
            drag[1] - rho * vol * gravity[1],
            drag[2] - rho * vol * gravity[2],
        ];
        if z_locked_2d {
            f[2] = 0.0;
        }
        f
    }

    /// Apply buoyancy and drag to all active spheres in parallel.
    pub fn apply_fluid_forces(&self, world: &mut World<R>, bulk_porosity: f64) {
        self.apply_fluid_forces_with_drag_mult(world, bulk_porosity, 1.0);
    }

    /// Apply buoyancy and drag with an optional bonded-cluster hydrodynamic diameter multiplier.
    pub fn apply_fluid_forces_with_drag_mult(
        &self,
        world: &mut World<R>,
        bulk_porosity: f64,
        drag_mult: f64,
    ) {
        if !self.enabled {
            return;
        }
        let z_locked = matches!(
            world.container,
            ContainerShape::Box { z_locked_2d: true, .. }
        );
        let n = world.force.len();
        let positions: Vec<[f64; 3]> = (0..n).map(|i| world.position(i)).collect();
        let g = [
            world.gravity[0].to_f64(),
            world.gravity[1].to_f64(),
            world.gravity[2].to_f64(),
        ];
        let vel = &world.vel;
        let radius = &world.radius;
        let active = &world.active;
        world
            .force
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, f)| {
                if active[i] == 0 {
                    return;
                }
                let v = [vel[i][0].to_f64(), vel[i][1].to_f64(), vel[i][2].to_f64()];
                let df = self.sphere_force_with_drag_mult(
                    positions[i],
                    v,
                    radius[i].to_f64(),
                    drag_mult,
                    g,
                    bulk_porosity,
                    z_locked,
                );
                f[0] = f[0] + R::from_f64(df[0]);
                f[1] = f[1] + R::from_f64(df[1]);
                if !z_locked {
                    f[2] = f[2] + R::from_f64(df[2]);
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(profile: FlowProfile<f64>) -> FluidField<f64> {
        FluidField {
            enabled: true,
            density: 1000.0,
            viscosity: 1e-3,
            profile,
            drag_model: DragModel::SchillerNaumann,
            hindered_settling: true,
        }
    }

    #[test]
    fn log_law_profile() {
        let f = field(FlowProfile::log_law(0.1, 0.001, [1.0, 0.0]));
        assert_eq!(f.velocity_at([0.0, 0.0, 0.0005])[0], 0.0);
        assert_eq!(f.velocity_at([0.0, 0.0, 0.001])[0], 0.0);
        let u1 = f.velocity_at([0.0, 0.0, 0.01])[0];
        let u2 = f.velocity_at([0.0, 0.0, 0.1])[0];
        let u3 = f.velocity_at([0.0, 0.0, 1.0])[0];
        assert!(u1 > 0.0 && u2 > u1 && u3 > u2);
        // equal increments per decade => logarithmic
        assert!(((u3 - u2) - (u2 - u1)).abs() < 1e-12);
    }

    #[test]
    fn di_felice_increases_drag_at_low_porosity() {
        let f = field(FlowProfile::Still);
        let v = [0.0, 0.0, -0.01];
        let dense = f.drag_force_sphere(1e-3, v, 0.5);
        let dilute = f.drag_force_sphere(1e-3, v, 1.0);
        assert!(dense[2].abs() > dilute[2].abs());
        assert!(FluidField::<f64>::di_felice_factor(0.5, 1.0) > 1.0);
        assert!((FluidField::<f64>::di_felice_factor(1.0, 1.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn z_locked_guardrail_zeroes_fz() {
        let f = field(FlowProfile::Uniform { velocity: [0.1, 0.0, 0.2] });
        let g = [0.0, 0.0, -9.81];
        let locked = f.sphere_force([0.0, 0.0, 1.0], [0.0; 3], 1e-3, g, 0.6, true);
        assert_eq!(locked[2], 0.0);
        assert!(locked[0] != 0.0);
        let free = f.sphere_force([0.0, 0.0, 1.0], [0.0; 3], 1e-3, g, 0.6, false);
        assert!(free[2] != 0.0);
    }
}
