use crate::state::{BoundaryMode, ContactHistory, ContainerShape, Material, PairKey, Real, World};

const WALL_FLOOR: usize = 0;
const WALL_X_MIN: usize = 1;
const WALL_X_MAX: usize = 2;
const WALL_Y_MIN: usize = 3;
const WALL_Y_MAX: usize = 4;
const WALL_CEILING_OR_RADIAL: usize = 5;
const WALL_PLATEN: usize = 6;

#[derive(Debug, Clone, Copy, Default)]
pub struct PairForceOutput<R: Real> {
    pub force_on_i: [R; 3],
    pub torque_on_i: [R; 3],
    pub torque_on_j: [R; 3],
    pub overlap_ratio: R,
}

impl<R: Real> PairForceOutput<R> {
    #[inline]
    pub(crate) fn zero() -> Self {
        Self {
            force_on_i: [R::ZERO; 3],
            torque_on_i: [R::ZERO; 3],
            torque_on_j: [R::ZERO; 3],
            overlap_ratio: R::ZERO,
        }
    }
}

#[derive(Clone, Copy)]
struct EffectiveProps<R: Real> {
    e_eff: R,
    g_eff: R,
    mu: R,
    mu_r: R,
    c_damp: R,
    yield_stress: R,
    plastic_ratio: R,
}

#[derive(Clone, Copy)]
struct KernelOutput<R: Real> {
    force_on_i: [R; 3],
    torque_on_i: [R; 3],
    torque_on_j: [R; 3],
    f_n: R,
}

#[inline]
fn vec_zero<R: Real>() -> [R; 3] {
    [R::ZERO; 3]
}

#[inline]
fn vec_add<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn vec_sub<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec_scale<R: Real>(a: [R; 3], s: R) -> [R; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot<R: Real>(a: [R; 3], b: [R; 3]) -> R {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm_sq<R: Real>(a: [R; 3]) -> R {
    dot(a, a)
}

#[inline]
fn norm<R: Real>(a: [R; 3]) -> R {
    norm_sq(a).sqrt()
}

#[inline]
fn zero_history<R: Real>(hist: &mut ContactHistory<R>) {
    hist.xi_t = [R::ZERO; 3];
    hist.xi_r = [R::ZERO; 3];
    hist.plastic_state = R::ZERO;
    hist.max_overlap = R::ZERO;
}

#[inline]
fn damping_coeff<R: Real>(restitution: R) -> R {
    let one_minus_tol = R::ONE - R::from_f64(1e-12);
    if restitution >= one_minus_tol {
        return R::ZERO;
    }
    let min_e = R::from_f64(1e-12);
    let beta = if restitution <= min_e {
        R::ZERO - R::ONE
    } else {
        let ln_e = restitution.ln();
        ln_e / (ln_e * ln_e + R::PI * R::PI).sqrt()
    };
    let two_sqrt_5_6 = R::from_f64(2.0 * (5.0_f64 / 6.0_f64).sqrt());
    (R::ZERO - two_sqrt_5_6) * beta
}

#[inline]
fn effective_material<R: Real>(
    mat_i: &Material<R>,
    mat_j: &Material<R>,
    stiffness_scale: R,
) -> EffectiveProps<R> {
    let inv_e = (R::ONE - mat_i.poisson * mat_i.poisson) / mat_i.youngs_mod
        + (R::ONE - mat_j.poisson * mat_j.poisson) / mat_j.youngs_mod;
    let e_eff = if inv_e > R::ZERO {
        stiffness_scale / inv_e
    } else {
        R::ZERO
    };

    let g_i = mat_i.shear_mod();
    let g_j = mat_j.shear_mod();
    let inv_g = (R::TWO - mat_i.poisson) / g_i + (R::TWO - mat_j.poisson) / g_j;
    let g_eff = if inv_g > R::ZERO {
        stiffness_scale / inv_g
    } else {
        R::ZERO
    };

    let mu = mat_i.friction.min(mat_j.friction);
    let mu_r = mat_i.rolling_friction.min(mat_j.rolling_friction);
    let e = mat_i.restitution.min(mat_j.restitution);
    let c_damp = damping_coeff(e);

    EffectiveProps {
        e_eff,
        g_eff,
        mu,
        mu_r,
        c_damp,
        yield_stress: R::ZERO,
        plastic_ratio: R::ZERO,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_contact_kernel<R: Real>(
    n_vec: [R; 3],
    delta: R,
    r_i: R,
    r_j: R,
    r_eff: R,
    m_eff: R,
    v_i: [R; 3],
    v_j: [R; 3],
    omega_i: [R; 3],
    omega_j: [R; 3],
    eff: &EffectiveProps<R>,
    hist: &mut ContactHistory<R>,
    dt: R,
) -> KernelOutput<R> {
    let sqrt_r_eff = r_eff.sqrt();
    let sqrt_r_delta = (r_eff * delta).sqrt();
    let k_n = R::from_f64(4.0 / 3.0) * eff.e_eff * sqrt_r_eff;
    let s_n = R::TWO * eff.e_eff * sqrt_r_delta;
    let s_t = R::from_f64(8.0) * eff.g_eff * sqrt_r_delta;
    let gamma_n = eff.c_damp * (s_n * m_eff).sqrt();
    let gamma_t = eff.c_damp * (s_t * m_eff).sqrt();

    let v_lin = vec_sub(v_j, v_i);
    let rot_j = cross(omega_j, vec_scale(n_vec, R::ZERO - r_j));
    let rot_i = cross(omega_i, vec_scale(n_vec, r_i));
    let v_rel = vec_sub(vec_add(v_lin, rot_j), rot_i);

    let v_n = dot(v_rel, n_vec);
    let f_n_elastic = if eff.yield_stress > R::ZERO && eff.e_eff > R::ZERO {
        let ratio = (R::PI * eff.yield_stress) / (R::TWO * eff.e_eff);
        let delta_y = (r_eff * ratio * ratio).to_f64();
        let mut max_ov = hist.max_overlap.to_f64();
        let mut p_state = hist.plastic_state.to_f64();
        let f_pl = crate::clump::eval_tier_a_plastic_normal(
            delta.to_f64(),
            k_n.to_f64(),
            &mut max_ov,
            &mut p_state,
            delta_y,
            eff.plastic_ratio.to_f64().clamp(0.0, 0.95),
        );
        hist.max_overlap = R::from_f64(max_ov);
        hist.plastic_state = R::from_f64(p_state);
        R::from_f64(f_pl)
    } else {
        k_n * delta * delta.sqrt()
    };
    let f_n = (f_n_elastic - gamma_n * v_n).max(R::ZERO);
    let f_normal = vec_scale(n_vec, R::ZERO - f_n);

    // Tangential force (Cundall-Strack with pure elastic Coulomb clamp)
    let v_t = vec_sub(v_rel, vec_scale(n_vec, v_n));
    // M3a fix: preserve stored spring length when rotating xi_t onto new tangent plane
    let xi_t_old_mag = norm(hist.xi_t);
    let xi_t_n = dot(hist.xi_t, n_vec);
    let xi_t_proj_raw = vec_sub(hist.xi_t, vec_scale(n_vec, xi_t_n));
    let xi_t_proj_mag = norm(xi_t_proj_raw);
    let xi_t_proj = if xi_t_proj_mag > R::EPSILON && xi_t_old_mag > R::ZERO {
        vec_scale(xi_t_proj_raw, xi_t_old_mag / xi_t_proj_mag)
    } else {
        xi_t_proj_raw
    };
    let mut xi_t = vec_add(xi_t_proj, vec_scale(v_t, dt));
    let mut f_t = vec_add(vec_scale(xi_t, s_t), vec_scale(v_t, gamma_t));

    let f_t_max = eff.mu * f_n;
    let f_t_mag = norm(f_t);
    if f_t_max <= R::ZERO {
        f_t = vec_zero();
        xi_t = vec_zero();
    } else if f_t_mag > f_t_max {
        let scale = f_t_max / f_t_mag;
        f_t = vec_scale(f_t, scale);
        xi_t = if s_t > R::ZERO {
            vec_scale(f_t, R::ONE / s_t)
        } else {
            vec_zero()
        };
    }
    hist.xi_t = xi_t;

    // Rolling resistance
    let omega_rel = vec_sub(omega_i, omega_j);
    let omega_rel_n = dot(omega_rel, n_vec);
    let omega_rel_t = vec_sub(omega_rel, vec_scale(n_vec, omega_rel_n));
    let xi_r_n = dot(hist.xi_r, n_vec);
    let xi_r_proj = vec_sub(hist.xi_r, vec_scale(n_vec, xi_r_n));
    let mut xi_r = vec_add(xi_r_proj, vec_scale(omega_rel_t, dt));

    let k_r = s_t * r_eff * r_eff;
    let mut t_r = vec_scale(xi_r, R::ZERO - k_r);
    let t_r_max = eff.mu_r * r_eff * f_n;
    let t_r_mag = norm(t_r);
    if t_r_max <= R::ZERO {
        t_r = vec_zero();
        xi_r = vec_zero();
    } else if t_r_mag > t_r_max {
        let scale = t_r_max / t_r_mag;
        t_r = vec_scale(t_r, scale);
        xi_r = if k_r > R::ZERO {
            vec_scale(t_r, R::ZERO - (R::ONE / k_r))
        } else {
            vec_zero()
        };
    }
    hist.xi_r = xi_r;

    let force_on_i = vec_add(f_normal, f_t);
    let torque_t_i = cross(vec_scale(n_vec, r_i), f_t);
    let torque_t_j = cross(vec_scale(n_vec, r_j), f_t);
    let torque_on_i = vec_add(torque_t_i, t_r);
    let torque_on_j = vec_sub(torque_t_j, t_r);

    KernelOutput {
        force_on_i,
        torque_on_i,
        torque_on_j,
        f_n,
    }
}

pub fn eval_pair_contact<R: Real>(
    world: &World<R>,
    pair: PairKey,
    hist: &mut ContactHistory<R>,
    dt: R,
) -> PairForceOutput<R> {
    let i = pair.i as usize;
    let j = pair.j as usize;

    if world.active[i] == 0 || world.active[j] == 0 {
        zero_history(hist);
        return PairForceOutput::zero();
    }

    let periodic = world.container.periodic_axes();
    let d = world.lattice.rel_vec(
        world.cell[i],
        world.offset[i],
        world.cell[j],
        world.offset[j],
        periodic,
    );

    let r_i = world.radius[i];
    let r_j = world.radius[j];
    let r_sum = r_i + r_j;
    // H1 fix: perform narrow-phase distance & overlap in f64 to preserve cell-relative f32 precision
    let d64 = [d[0].to_f64(), d[1].to_f64(), d[2].to_f64()];
    let r_sum64 = r_i.to_f64() + r_j.to_f64();
    let dist_sq64 = d64[0] * d64[0] + d64[1] * d64[1] + d64[2] * d64[2];

    if dist_sq64 >= r_sum64 * r_sum64 {
        zero_history(hist);
        return PairForceOutput::zero();
    }

    let dist64 = dist_sq64.sqrt();
    if !dist64.is_finite() || dist64 <= 1e-15 {
        zero_history(hist);
        return PairForceOutput::zero();
    }

    let delta64 = r_sum64 - dist64;
    if delta64 <= 0.0 {
        zero_history(hist);
        return PairForceOutput::zero();
    }

    let delta = R::from_f64(delta64);
    let n_vec = [
        R::from_f64(d64[0] / dist64),
        R::from_f64(d64[1] / dist64),
        R::from_f64(d64[2] / dist64),
    ];
    let r_eff = (r_i * r_j) / r_sum;
    let inv_m_sum = world.inv_mass[i] + world.inv_mass[j];
    let m_eff = if inv_m_sum > R::ZERO {
        R::ONE / inv_m_sum
    } else {
        R::ZERO
    };

    let mat_i = &world.materials[world.mat_id[i] as usize];
    let mat_j = &world.materials[world.mat_id[j] as usize];
    let mut eff = effective_material(mat_i, mat_j, world.stiffness_scale);
    let pi_pl = world.material_plastic.get(world.mat_id[i] as usize).copied().unwrap_or((R::ZERO, R::ZERO));
    let pj_pl = world.material_plastic.get(world.mat_id[j] as usize).copied().unwrap_or((R::ZERO, R::ZERO));
    let (ys, pr) = match (pi_pl.0 > R::ZERO, pj_pl.0 > R::ZERO) {
        (true, true) => if pi_pl.0 <= pj_pl.0 { pi_pl } else { pj_pl },
        (true, false) => pi_pl,
        (false, true) => pj_pl,
        (false, false) => (R::ZERO, R::ZERO),
    };
    // e_eff already includes stiffness_scale; scale yield stress identically so delta_y/R is invariant.
    eff.yield_stress = ys * world.stiffness_scale;
    eff.plastic_ratio = pr;

    let out = eval_contact_kernel(
        n_vec,
        delta,
        r_i,
        r_j,
        r_eff,
        m_eff,
        world.vel[i],
        world.vel[j],
        world.omega[i],
        world.omega[j],
        &eff,
        hist,
        dt,
    );

    let r_min = r_i.min(r_j);
    let overlap_ratio = if r_min > R::ZERO {
        delta / r_min
    } else {
        R::ZERO
    };

    PairForceOutput {
        force_on_i: out.force_on_i,
        torque_on_i: out.torque_on_i,
        torque_on_j: out.torque_on_j,
        overlap_ratio,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_single_wall<R: Real>(
    n_vec: [R; 3],
    delta: R,
    r_i: R,
    m_eff: R,
    v_i: [R; 3],
    v_wall: [R; 3],
    omega_i: [R; 3],
    eff: &EffectiveProps<R>,
    hist: &mut ContactHistory<R>,
    dt: R,
    total_force: &mut [R; 3],
    total_torque: &mut [R; 3],
    max_overlap_ratio: &mut R,
) -> R {
    if delta <= R::ZERO {
        zero_history(hist);
        return R::ZERO;
    }

    let out = eval_contact_kernel(
        n_vec,
        delta,
        r_i,
        R::ZERO,
        r_i,
        m_eff,
        v_i,
        v_wall,
        omega_i,
        vec_zero(),
        eff,
        hist,
        dt,
    );

    *total_force = vec_add(*total_force, out.force_on_i);
    *total_torque = vec_add(*total_torque, out.torque_on_i);
    if r_i > R::ZERO {
        let ratio = delta / r_i;
        *max_overlap_ratio = (*max_overlap_ratio).max(ratio);
    }
    out.f_n
}

pub fn eval_wall_contacts<R: Real>(
    world: &World<R>,
    i: usize,
    wall_hist: &mut [ContactHistory<R>; 7],
    dt: R,
) -> ([R; 3], [R; 3], f64, R) {
    if world.active[i] == 0 {
        for h in wall_hist.iter_mut() {
            zero_history(h);
        }
        return (vec_zero(), vec_zero(), 0.0, R::ZERO);
    }

    let pos = world.lattice.to_abs_f64(world.cell[i], world.offset[i]);
    let r_i = world.radius[i];
    let r_f64 = r_i.to_f64();
    let v_i = world.vel[i];
    let omega_i = world.omega[i];
    let m_eff = if world.inv_mass[i] > R::ZERO {
        R::ONE / world.inv_mass[i]
    } else {
        R::ZERO
    };

    let mat_i = &world.materials[world.mat_id[i] as usize];
    let eff = effective_material(mat_i, mat_i, world.stiffness_scale);

    let mut total_force = vec_zero();
    let mut total_torque = vec_zero();
    let mut max_overlap_ratio = R::ZERO;
    let mut platen_normal_force_f64 = 0.0_f64;

    let zero_v = vec_zero();

    // Slot 0: Floor z = 0, normal [0, 0, -1]. In z-locked 2D the vertical axis is y, so the floor is y = 0.
    let z2d = matches!(world.container, crate::state::ContainerShape::Box { z_locked_2d: true, .. });
    let (delta_floor, floor_n) = if z2d {
        (R::from_f64(r_f64 - pos[1]), [R::ZERO, R::ZERO - R::ONE, R::ZERO])
    } else {
        (R::from_f64(r_f64 - pos[2]), [R::ZERO, R::ZERO, R::ZERO - R::ONE])
    };
    eval_single_wall(
        floor_n,
        delta_floor,
        r_i,
        m_eff,
        v_i,
        zero_v,
        omega_i,
        &eff,
        &mut wall_hist[WALL_FLOOR],
        dt,
        &mut total_force,
        &mut total_torque,
        &mut max_overlap_ratio,
    );

    match world.container {
        ContainerShape::Box {
            width,
            depth,
            height,
            lateral,
            periodic_x,
            periodic_y,
            z_locked_2d: _,
        } => {
            if matches!(lateral, BoundaryMode::Fixed) && periodic_x.is_none() {
                let delta_x0 = R::from_f64(r_f64 - pos[0]);
                eval_single_wall(
                    [R::ZERO - R::ONE, R::ZERO, R::ZERO],
                    delta_x0,
                    r_i,
                    m_eff,
                    v_i,
                    zero_v,
                    omega_i,
                    &eff,
                    &mut wall_hist[WALL_X_MIN],
                    dt,
                    &mut total_force,
                    &mut total_torque,
                    &mut max_overlap_ratio,
                );

                let delta_x1 = R::from_f64((pos[0] + r_f64) - width.to_f64());
                eval_single_wall(
                    [R::ONE, R::ZERO, R::ZERO],
                    delta_x1,
                    r_i,
                    m_eff,
                    v_i,
                    zero_v,
                    omega_i,
                    &eff,
                    &mut wall_hist[WALL_X_MAX],
                    dt,
                    &mut total_force,
                    &mut total_torque,
                    &mut max_overlap_ratio,
                );
            } else {
                zero_history(&mut wall_hist[WALL_X_MIN]);
                zero_history(&mut wall_hist[WALL_X_MAX]);
            }

            if !z2d && matches!(lateral, BoundaryMode::Fixed | BoundaryMode::PeriodicX) && periodic_y.is_none() {
                // 2D: y is vertical; the y = 0 floor is handled by slot 0 and the y = depth face is the open top.
                let delta_y0 = R::from_f64(r_f64 - pos[1]);
                eval_single_wall(
                    [R::ZERO, R::ZERO - R::ONE, R::ZERO],
                    delta_y0,
                    r_i,
                    m_eff,
                    v_i,
                    zero_v,
                    omega_i,
                    &eff,
                    &mut wall_hist[WALL_Y_MIN],
                    dt,
                    &mut total_force,
                    &mut total_torque,
                    &mut max_overlap_ratio,
                );

                let delta_y1 = R::from_f64((pos[1] + r_f64) - depth.to_f64());
                eval_single_wall(
                    [R::ZERO, R::ONE, R::ZERO],
                    delta_y1,
                    r_i,
                    m_eff,
                    v_i,
                    zero_v,
                    omega_i,
                    &eff,
                    &mut wall_hist[WALL_Y_MAX],
                    dt,
                    &mut total_force,
                    &mut total_torque,
                    &mut max_overlap_ratio,
                );
            } else {
                zero_history(&mut wall_hist[WALL_Y_MIN]);
                zero_history(&mut wall_hist[WALL_Y_MAX]);
            }

            if let Some(pz) = world.platen_z.filter(|_| !world.external_platen) {
                zero_history(&mut wall_hist[WALL_CEILING_OR_RADIAL]);
                let delta_platen = R::from_f64((pos[2] + r_f64) - pz);
                let f_n_platen = eval_single_wall(
                    [R::ZERO, R::ZERO, R::ONE],
                    delta_platen,
                    r_i,
                    m_eff,
                    v_i,
                    [R::ZERO, R::ZERO, world.platen_vz],
                    omega_i,
                    &eff,
                    &mut wall_hist[WALL_PLATEN],
                    dt,
                    &mut total_force,
                    &mut total_torque,
                    &mut max_overlap_ratio,
                );
                platen_normal_force_f64 = f_n_platen.to_f64();
            } else {
                zero_history(&mut wall_hist[WALL_PLATEN]);
                if !z2d && height.is_finite() && height > R::ZERO {
                    let delta_ceil = R::from_f64((pos[2] + r_f64) - height.to_f64());
                    eval_single_wall(
                        [R::ZERO, R::ZERO, R::ONE],
                        delta_ceil,
                        r_i,
                        m_eff,
                        v_i,
                        zero_v,
                        omega_i,
                        &eff,
                        &mut wall_hist[WALL_CEILING_OR_RADIAL],
                        dt,
                        &mut total_force,
                        &mut total_torque,
                        &mut max_overlap_ratio,
                    );
                } else {
                    zero_history(&mut wall_hist[WALL_CEILING_OR_RADIAL]);
                }
            }
        }
        ContainerShape::Cylinder {
            radius,
            height: _,
            center_xy,
        } => {
            zero_history(&mut wall_hist[WALL_X_MIN]);
            zero_history(&mut wall_hist[WALL_X_MAX]);
            zero_history(&mut wall_hist[WALL_Y_MIN]);
            zero_history(&mut wall_hist[WALL_Y_MAX]);

            // Slot 5: Radial cylindrical wall, outward normal from sphere into wall
            let dx = pos[0] - center_xy[0].to_f64();
            let dy = pos[1] - center_xy[1].to_f64();
            let rho = (dx * dx + dy * dy).sqrt();
            let delta_rad_f64 = (rho + r_f64) - radius.to_f64();
            if delta_rad_f64 > 0.0 && rho > 1e-15 {
                let n_rad = [R::from_f64(dx / rho), R::from_f64(dy / rho), R::ZERO];
                eval_single_wall(
                    n_rad,
                    R::from_f64(delta_rad_f64),
                    r_i,
                    m_eff,
                    v_i,
                    zero_v,
                    omega_i,
                    &eff,
                    &mut wall_hist[WALL_CEILING_OR_RADIAL],
                    dt,
                    &mut total_force,
                    &mut total_torque,
                    &mut max_overlap_ratio,
                );
            } else {
                zero_history(&mut wall_hist[WALL_CEILING_OR_RADIAL]);
            }

            // Slot 6: Platen z = platen_z
            if let Some(pz) = world.platen_z.filter(|_| !world.external_platen) {
                let delta_platen = R::from_f64((pos[2] + r_f64) - pz);
                let f_n_platen = eval_single_wall(
                    [R::ZERO, R::ZERO, R::ONE],
                    delta_platen,
                    r_i,
                    m_eff,
                    v_i,
                    [R::ZERO, R::ZERO, world.platen_vz],
                    omega_i,
                    &eff,
                    &mut wall_hist[WALL_PLATEN],
                    dt,
                    &mut total_force,
                    &mut total_torque,
                    &mut max_overlap_ratio,
                );
                platen_normal_force_f64 = f_n_platen.to_f64();
            } else {
                zero_history(&mut wall_hist[WALL_PLATEN]);
            }
        }
    }

    (
        total_force,
        total_torque,
        platen_normal_force_f64,
        max_overlap_ratio,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{FluidParams, Lattice};
    use crate::units::UnitSystem;

    fn test_units() -> UnitSystem {
        UnitSystem {
            l0_m: 1.0,
            rho0_kg_m3: 1.0,
            e0_pa: 1.0,
            m0_kg: 1.0,
            t0_s: 1.0,
            f0_n: 1.0,
            v0_m_s: 1.0,
            a0_m_s2: 1.0,
        }
    }

    fn make_world<R: Real>(
        container: ContainerShape<R>,
        mat: Material<R>,
        positions: &[[f64; 3]],
        velocities: &[[f64; 3]],
        omegas: &[[f64; 3]],
        radii: &[f64],
        masses: &[f64],
    ) -> World<R> {
        let lattice = Lattice::<R>::new(0);
        let n = positions.len();
        let mut cell = Vec::with_capacity(n);
        let mut offset = Vec::with_capacity(n);
        let mut vel = Vec::with_capacity(n);
        let mut omega = Vec::with_capacity(n);
        let mut radius = Vec::with_capacity(n);
        let mut inv_mass = Vec::with_capacity(n);
        let mut inv_inertia = Vec::with_capacity(n);

        for k in 0..n {
            let (c, o) = lattice.from_abs_f64(positions[k]);
            cell.push(c);
            offset.push(o);
            vel.push([
                R::from_f64(velocities[k][0]),
                R::from_f64(velocities[k][1]),
                R::from_f64(velocities[k][2]),
            ]);
            omega.push([
                R::from_f64(omegas[k][0]),
                R::from_f64(omegas[k][1]),
                R::from_f64(omegas[k][2]),
            ]);
            radius.push(R::from_f64(radii[k]));
            let im = if masses[k] > 0.0 { 1.0 / masses[k] } else { 0.0 };
            let ii = if masses[k] > 0.0 && radii[k] > 0.0 {
                1.0 / (0.4 * masses[k] * radii[k] * radii[k])
            } else {
                0.0
            };
            inv_mass.push(R::from_f64(im));
            inv_inertia.push(R::from_f64(ii));
        }

        World {
            units: test_units(),
            lattice,
            container,
            fluid: FluidParams {
                enabled: false,
                density: R::ZERO,
                viscosity: R::ZERO,
                velocity: [R::ZERO; 3],
                drag_c1: R::ZERO,
                drag_c2: R::ZERO,
                hindered_exponent: R::ZERO,
            },
            gravity: [R::ZERO, R::ZERO, R::ZERO],
            materials: vec![mat],
            material_plastic: Vec::new(),
            external_platen: false,
            stiffness_scale: R::ONE,
            platen_z: None,
            platen_vz: R::ZERO,
            step: 0,
            time: 0.0,
            cell,
            offset,
            vel,
            omega,
            force: vec![[R::ZERO; 3]; n],
            torque: vec![[R::ZERO; 3]; n],
            radius,
            inv_mass,
            inv_inertia,
            mat_id: vec![0; n],
            active: vec![1; n],
        }
    }

    fn box_container<R: Real>(lateral: BoundaryMode) -> ContainerShape<R> {
        ContainerShape::Box {
            width: R::from_f64(10.0),
            depth: R::from_f64(10.0),
            height: R::from_f64(10.0),
            lateral,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        }
    }

    #[test]
    fn pair_hertz_normal_damping_and_separation_reset() {
        let mat = Material::<f64> {
            youngs_mod: 1.0e6,
            poisson: 0.25,
            friction: 0.5,
            rolling_friction: 0.1,
            restitution: 0.5,
            density: 2650.0,
        };
        let mut world = make_world(
            box_container(BoundaryMode::Fixed),
            mat,
            &[[1.0, 1.0, 1.0], [1.99, 1.0, 1.0]],
            &[[0.2, 0.0, 0.0], [-0.1, 0.0, 0.0]],
            &[[0.0; 3], [0.0; 3]],
            &[0.5, 0.5],
            &[2.0, 2.0],
        );

        let mut hist = ContactHistory::<f64>::default();
        let out = eval_pair_contact(&world, PairKey::new(0, 1), &mut hist, 1e-4);

        let delta = 0.01_f64;
        let r_eff = 0.25_f64;
        let m_eff = 1.0_f64;
        let e_eff = mat.youngs_mod / (2.0 * (1.0 - mat.poisson * mat.poisson));
        let k_n = (4.0 / 3.0) * e_eff * r_eff.sqrt();
        let s_n = 2.0 * e_eff * (r_eff * delta).sqrt();
        let ln_e = mat.restitution.ln();
        let beta = ln_e / (ln_e * ln_e + std::f64::consts::PI * std::f64::consts::PI).sqrt();
        let c_damp = -2.0 * (5.0 / 6.0_f64).sqrt() * beta;
        let gamma_n = c_damp * (s_n * m_eff).sqrt();
        let expected_fn = k_n * delta.powf(1.5) - gamma_n * (-0.3);

        assert!((out.force_on_i[0] + expected_fn).abs() < 1e-9 * expected_fn);
        assert!(out.force_on_i[1].abs() < 1e-12);
        assert!(out.force_on_i[2].abs() < 1e-12);
        assert!((out.overlap_ratio - delta / 0.5).abs() < 1e-12);

        // Move sphere 1 out of contact and verify history is zeroed.
        hist.xi_t = [0.0, 0.123, 0.0];
        hist.xi_r = [0.0, 0.0, 0.456];
        let (c1, o1) = world.lattice.from_abs_f64([3.0, 1.0, 1.0]);
        world.cell[1] = c1;
        world.offset[1] = o1;
        let out_sep = eval_pair_contact(&world, PairKey::new(0, 1), &mut hist, 1e-4);
        assert_eq!(out_sep.force_on_i, [0.0; 3]);
        assert_eq!(out_sep.overlap_ratio, 0.0);
        assert_eq!(hist.xi_t, [0.0; 3]);
        assert_eq!(hist.xi_r, [0.0; 3]);
    }

    #[test]
    fn pair_coulomb_slip_and_rolling_resistance_clamp() {
        let mat = Material::<f64> {
            youngs_mod: 1.0e6,
            poisson: 0.25,
            friction: 0.3,
            rolling_friction: 0.1,
            restitution: 1.0,
            density: 2650.0,
        };
        let world = make_world(
            box_container(BoundaryMode::Fixed),
            mat,
            &[[1.0, 1.0, 1.0], [1.99, 1.0, 1.0]],
            &[[0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
            &[[0.0, 0.0, 50.0], [0.0, 0.0, 0.0]],
            &[0.5, 0.5],
            &[2.0, 2.0],
        );

        let mut hist = ContactHistory::<f64>::default();
        let out = eval_pair_contact(&world, PairKey::new(0, 1), &mut hist, 1e-2);

        let delta = 0.01_f64;
        let r_eff = 0.25_f64;
        let e_eff = mat.youngs_mod / (2.0 * (1.0 - mat.poisson * mat.poisson));
        let g_eff = mat.shear_mod() / (2.0 * (2.0 - mat.poisson));
        let f_n = (4.0 / 3.0) * e_eff * r_eff.sqrt() * delta.powf(1.5);
        let s_t = 8.0 * g_eff * (r_eff * delta).sqrt();
        let k_r = s_t * r_eff * r_eff;
        let f_t_max = mat.friction * f_n;
        let t_r_max = mat.rolling_friction * r_eff * f_n;

        // Tangential force clamped to -mu * f_n along y, and xi_t purely elastic (f_t / S_t).
        assert!((out.force_on_i[1] + f_t_max).abs() < 1e-9 * f_t_max);
        assert!((hist.xi_t[1] - out.force_on_i[1] / s_t).abs() < 1e-12);

        // Rolling resistance clamped to -t_r_max on i, +t_r_max on j, and xi_r = -t_r / k_r.
        let expected_tau_t = -0.5 * f_t_max;
        assert!((out.torque_on_i[2] - (expected_tau_t - t_r_max)).abs() < 1e-9 * f_t_max);
        assert!((out.torque_on_j[2] - (expected_tau_t + t_r_max)).abs() < 1e-9 * f_t_max);
        assert!((hist.xi_r[2] - t_r_max / k_r).abs() < 1e-12);
    }

    #[test]
    fn wall_contacts_box_fixed_open_and_platen() {
        let mat = Material::<f64> {
            youngs_mod: 1.0e6,
            poisson: 0.25,
            friction: 0.4,
            rolling_friction: 0.05,
            restitution: 0.8,
            density: 2650.0,
        };
        let mut world = make_world(
            box_container(BoundaryMode::Fixed),
            mat,
            &[[0.49, 5.0, 0.48]],
            &[[0.0, 0.0, 0.0]],
            &[[0.0; 3]],
            &[0.5],
            &[1.0],
        );
        world.platen_z = Some(0.97);
        world.platen_vz = -0.2;

        let mut wall_hist = [ContactHistory::<f64>::default(); 7];
        let (f, _tau, f_platen, max_ov) = eval_wall_contacts(&world, 0, &mut wall_hist, 1e-4);

        // -x wall pushes +x, floor overlaps by 0.02, platen overlaps by 0.01 with downward velocity.
        assert!(f[0] > 0.0);
        assert!(f_platen > 0.0);
        assert!((max_ov - 0.02 / 0.5).abs() < 1e-12);

        // Switching to Open lateral mode clears lateral wall forces and histories.
        world.container = box_container(BoundaryMode::Open);
        let (f_open, _, _, _) = eval_wall_contacts(&world, 0, &mut wall_hist, 1e-4);
        assert!(f_open[0].abs() < 1e-12);
        assert_eq!(wall_hist[WALL_X_MIN].xi_t, [0.0; 3]);
    }

    #[test]
    fn wall_contacts_cylinder_and_f32_support() {
        let mat = Material::<f32> {
            youngs_mod: 1.0e6,
            poisson: 0.25,
            friction: 0.3,
            rolling_friction: 0.05,
            restitution: 0.7,
            density: 2650.0,
        };
        let cyl = ContainerShape::Cylinder {
            radius: 2.0_f32,
            height: 5.0_f32,
            center_xy: [0.0_f32, 0.0_f32],
        };
        let world = make_world(
            cyl,
            mat,
            &[[1.52, 0.0, 0.49]],
            &[[0.0; 3]],
            &[[0.0; 3]],
            &[0.5],
            &[1.0],
        );

        let mut wall_hist = [ContactHistory::<f32>::default(); 7];
        let (f, _tau, f_platen, max_ov) = eval_wall_contacts(&world, 0, &mut wall_hist, 1e-4_f32);

        // Radial overlap = 1.52 + 0.5 - 2.0 = 0.02 -> inward (-x) force; floor overlap = 0.01 -> +z force.
        assert!(f[0] < 0.0);
        assert!(f[1].abs() < 1e-6);
        assert!(f[2] > 0.0);
        assert_eq!(f_platen, 0.0);
        assert!((max_ov - 0.04_f32).abs() < 1e-4);
    }
}
