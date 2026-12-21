//! Exact Rust CPU-twin implementations of the 8 WGSL compute kernels in `shaders.wgsl`,
//! operating on the identical `#[repr(C)]` `bytemuck` GPU buffer structs in `crate::buffers`.

use crate::buffers::{
    GpuBondScratch, GpuBondState, GpuCsrEntry, GpuMaterial, GpuPairScratch, GpuPairState,
    GpuReduceOut, GpuSimParams, GpuSphereForce, GpuSpherePosCell, GpuSphereVel, ACTIVE_SHIFT,
    MAT_ID_MASK,
};

const PI: f32 = core::f32::consts::PI;
const SQRT_5_6: f32 = 0.9128709291752769_f32;
const EPS: f32 = 1e-12_f32;

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn norm3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

#[inline]
fn is_sphere_active(cell_w: i32) -> bool {
    (((cell_w as u32) >> ACTIVE_SHIFT) & 1) != 0
}

#[inline]
fn sphere_mat_id(cell_w: i32, n_materials: u32) -> usize {
    if n_materials == 0 {
        return 0;
    }
    let raw = (cell_w as u32) & MAT_ID_MASK;
    raw.min(n_materials - 1) as usize
}

#[derive(Clone, Copy, Debug, Default)]
struct WallResult {
    force: [f32; 3],
    torque: [f32; 3],
}

/// Exact CPU twin of `eval_wall_contact` in `shaders.wgsl`.
#[allow(clippy::too_many_arguments)]
fn eval_wall_contact(
    params: &GpuSimParams,
    delta: f32,
    n_wall: [f32; 3],
    v_wall: [f32; 3],
    r: f32,
    v: [f32; 3],
    w: [f32; 3],
    mass: f32,
    inv_i: f32,
    mat_s: &GpuMaterial,
) -> WallResult {
    if delta <= 0.0 {
        return WallResult::default();
    }
    let e_s = mat_s.youngs_mod * params.stiffness_scale;
    let nu = mat_s.poisson;
    let e_eff = e_s / (1.0 - nu * nu).max(1e-6);
    let g_s = e_s / (2.0 * (1.0 + nu)).max(1e-6);
    let g_eff = g_s / (2.0 - nu).max(1e-6);
    let sqrt_rd = (r * delta).max(0.0).sqrt();
    let f_el = (4.0 / 3.0) * e_eff * sqrt_rd * delta;
    let s_n = 2.0 * e_eff * sqrt_rd;
    let e_rest = mat_s.restitution.clamp(1e-4, 1.0);
    let ln_e = e_rest.ln();
    let beta = -ln_e / (ln_e * ln_e + PI * PI).sqrt();
    let c_n = 2.0 * SQRT_5_6 * beta * (s_n * mass).max(0.0).sqrt();

    let r_c = scale3(n_wall, -(r - delta).max(0.0));
    let v_rel = sub3(add3(v, cross3(w, r_c)), v_wall);
    let v_n = dot3(v_rel, n_wall);
    let f_n = (f_el - c_n * v_n).max(0.0);

    let v_t = sub3(v_rel, scale3(n_wall, v_n));
    let k_t = 8.0 * g_eff * sqrt_rd;
    let c_t = 2.0 * SQRT_5_6 * beta * (k_t * mass).max(0.0).sqrt();
    let mut f_t = scale3(v_t, -c_t);
    let f_t_mag = norm3(f_t);
    let f_t_max = mat_s.friction * f_n;
    if f_t_mag > f_t_max && f_t_mag > EPS {
        f_t = scale3(f_t, f_t_max / f_t_mag);
    }

    let mut tau = cross3(r_c, f_t);
    if mat_s.rolling_friction > 0.0 && f_n > 0.0 {
        let w_roll = sub3(w, scale3(n_wall, dot3(w, n_wall)));
        let w_mag = norm3(w_roll);
        if w_mag > EPS {
            let tau_cap = if inv_i > 0.0 && params.dt > 0.0 {
                w_mag / (inv_i * params.dt).max(EPS)
            } else {
                1e30_f32
            };
            let tau_mag = (mat_s.rolling_friction * r * f_n).min(tau_cap);
            tau = sub3(tau, scale3(w_roll, tau_mag / w_mag));
        }
    }
    WallResult {
        force: add3(scale3(n_wall, f_n), f_t),
        torque: tau,
    }
}

/// Kernel 1: Binary search sorted `old_pairs` by `(i, j)` to preserve tangential history & plastic state.
pub fn twin_remap(params: &GpuSimParams, old_pairs: &[GpuPairState], pairs: &mut [GpuPairState]) {
    let n_old = (params.n_old_pairs as usize).min(old_pairs.len());
    let n_new = (params.n_pairs as usize).min(pairs.len());
    for pair in &mut pairs[..n_new] {
        let ti = pair.i;
        let tj = pair.j;
        let mut lo = 0usize;
        let mut hi = n_old;
        let mut found = false;
        let mut match_idx = 0usize;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let op = &old_pairs[mid];
            if op.i < ti || (op.i == ti && op.j < tj) {
                lo = mid + 1;
            } else if op.i > ti || (op.i == ti && op.j > tj) {
                hi = mid;
            } else {
                found = true;
                match_idx = mid;
                break;
            }
        }
        if found {
            let op = &old_pairs[match_idx];
            pair.xi_x = op.xi_x;
            pair.xi_y = op.xi_y;
            pair.xi_z = op.xi_z;
            pair.plastic_state = op.plastic_state;
            pair.max_overlap = op.max_overlap;
            pair.flags = op.flags;
        } else {
            pair.xi_x = 0.0;
            pair.xi_y = 0.0;
            pair.xi_z = 0.0;
            pair.plastic_state = 0.0;
            pair.max_overlap = 0.0;
            pair.flags = 0;
        }
    }
}

/// Kernel 2: Velocity-Verlet first half-kick + drift + cell recentering + periodic wrap.
pub fn twin_predict(
    params: &GpuSimParams,
    pos_cell: &mut [GpuSpherePosCell],
    vel: &mut [GpuSphereVel],
    forces: &[GpuSphereForce],
) {
    let n = (params.n_spheres as usize)
        .min(pos_cell.len())
        .min(vel.len())
        .min(forces.len());
    let half_dt = 0.5 * params.dt;

    for s in 0..n {
        let pc = pos_cell[s];
        if !is_sphere_active(pc.cell[3]) {
            continue;
        }
        let sv = vel[s];
        let inv_m = sv.vel_invm[3];
        let inv_i = sv.omega_invi[3];
        if inv_m <= 0.0 {
            continue;
        }
        let sf = forces[s];

        let mut v = [
            sv.vel_invm[0] + (sf.force[0] * inv_m) * half_dt,
            sv.vel_invm[1] + (sf.force[1] * inv_m) * half_dt,
            sv.vel_invm[2] + (sf.force[2] * inv_m) * half_dt,
        ];
        let mut w = [
            sv.omega_invi[0] + (sf.torque[0] * inv_i) * half_dt,
            sv.omega_invi[1] + (sf.torque[1] * inv_i) * half_dt,
            sv.omega_invi[2] + (sf.torque[2] * inv_i) * half_dt,
        ];
        let mut cell = [pc.cell[0], pc.cell[1], pc.cell[2]];
        let mut off = [
            pc.offset_r[0] + v[0] * params.dt,
            pc.offset_r[1] + v[1] * params.dt,
            pc.offset_r[2] + v[2] * params.dt,
        ];

        if params.h_p > 0.0 {
            for a in 0..3 {
                let shift = (off[a] * params.inv_h_p + 0.5).floor() as i32;
                cell[a] += shift;
                off[a] -= (shift as f32) * params.h_p;
            }
        }

        if params.flags[0] == 1 && params.h_p > 0.0 {
            let bx = params.box_dims[0];
            let by = params.box_dims[1];
            if bx > 0.0 {
                let px = (cell[0] as f32) * params.h_p + off[0];
                if px < 0.0 || px >= bx {
                    let mut wx = px - (px / bx).floor() * bx;
                    if wx >= bx {
                        wx = 0.0;
                    }
                    let cx = (wx * params.inv_h_p + 0.5).floor() as i32;
                    cell[0] = cx;
                    off[0] = wx - (cx as f32) * params.h_p;
                }
            }
            if params.flags[1] == 0 && by > 0.0 {
                let py = (cell[1] as f32) * params.h_p + off[1];
                if py < 0.0 || py >= by {
                    let mut wy = py - (py / by).floor() * by;
                    if wy >= by {
                        wy = 0.0;
                    }
                    let cy = (wy * params.inv_h_p + 0.5).floor() as i32;
                    cell[1] = cy;
                    off[1] = wy - (cy as f32) * params.h_p;
                }
            }
        }

        if params.flags[1] == 1 {
            v[2] = 0.0;
            w[0] = 0.0;
            w[1] = 0.0;
        }

        pos_cell[s].cell = [cell[0], cell[1], cell[2], pc.cell[3]];
        pos_cell[s].offset_r = [off[0], off[1], off[2], pc.offset_r[3]];
        vel[s].vel_invm = [v[0], v[1], v[2], inv_m];
        vel[s].omega_invi = [w[0], w[1], w[2], inv_i];
    }
}

/// Kernel 3: Recenter cell offsets and enforce 2D z-lock.
pub fn twin_sphere_update(
    params: &GpuSimParams,
    pos_cell: &mut [GpuSpherePosCell],
    vel: &mut [GpuSphereVel],
) {
    let n = (params.n_spheres as usize)
        .min(pos_cell.len())
        .min(vel.len());
    for s in 0..n {
        let pc = pos_cell[s];
        if !is_sphere_active(pc.cell[3]) {
            continue;
        }
        let mut cell = [pc.cell[0], pc.cell[1], pc.cell[2]];
        let mut off = [pc.offset_r[0], pc.offset_r[1], pc.offset_r[2]];
        if params.h_p > 0.0 {
            for a in 0..3 {
                let shift = (off[a] * params.inv_h_p + 0.5).floor() as i32;
                cell[a] += shift;
                off[a] -= (shift as f32) * params.h_p;
            }
        }
        if params.flags[1] == 1 {
            vel[s].vel_invm[2] = 0.0;
            vel[s].omega_invi[0] = 0.0;
            vel[s].omega_invi[1] = 0.0;
        }
        pos_cell[s].cell = [cell[0], cell[1], cell[2], pc.cell[3]];
        pos_cell[s].offset_r = [off[0], off[1], off[2], pc.offset_r[3]];
    }
}

/// Kernel 4: Pairwise Hertz-Mindlin-Tsuji + Cundall-Strack + rolling friction + Tier-A plasticity.
pub fn twin_contact(
    params: &GpuSimParams,
    pos_cell: &[GpuSpherePosCell],
    vel: &[GpuSphereVel],
    materials: &[GpuMaterial],
    pairs: &mut [GpuPairState],
    scratch: &mut [GpuPairScratch],
) {
    let n_pairs = (params.n_pairs as usize).min(pairs.len()).min(scratch.len());
    let n_spheres = params.n_spheres;
    let n_materials = (params.n_materials as usize).min(materials.len()) as u32;

    for p in 0..n_pairs {
        let mut pair = pairs[p];
        if pair.i >= n_spheres
            || pair.j >= n_spheres
            || (pair.i as usize) >= pos_cell.len()
            || (pair.j as usize) >= pos_cell.len()
        {
            scratch[p] = GpuPairScratch::default();
            continue;
        }
        let pc_i = pos_cell[pair.i as usize];
        let pc_j = pos_cell[pair.j as usize];
        if !is_sphere_active(pc_i.cell[3]) || !is_sphere_active(pc_j.cell[3]) {
            scratch[p] = GpuPairScratch::default();
            pair.xi_x = 0.0;
            pair.xi_y = 0.0;
            pair.xi_z = 0.0;
            pair.plastic_state = 0.0;
            pair.max_overlap = 0.0;
            pair.flags = 0;
            pairs[p] = pair;
            continue;
        }

        let mut dp = [
            (pc_i.cell[0] - pc_j.cell[0]) as f32 * params.h_p + (pc_i.offset_r[0] - pc_j.offset_r[0]),
            (pc_i.cell[1] - pc_j.cell[1]) as f32 * params.h_p + (pc_i.offset_r[1] - pc_j.offset_r[1]),
            (pc_i.cell[2] - pc_j.cell[2]) as f32 * params.h_p + (pc_i.offset_r[2] - pc_j.offset_r[2]),
        ];
        if params.flags[0] == 1 {
            if params.box_dims[0] > 0.0 {
                dp[0] -= (dp[0] / params.box_dims[0]).round() * params.box_dims[0];
            }
            if params.flags[1] == 0 && params.box_dims[1] > 0.0 {
                dp[1] -= (dp[1] / params.box_dims[1]).round() * params.box_dims[1];
            }
        }
        if params.flags[1] == 1 {
            dp[2] = 0.0;
        }

        let r_i = pc_i.offset_r[3];
        let r_j = pc_j.offset_r[3];
        let dist = norm3(dp);
        let delta = (r_i + r_j) - dist;
        if delta <= 0.0 || dist < EPS {
            scratch[p] = GpuPairScratch::default();
            pair.xi_x = 0.0;
            pair.xi_y = 0.0;
            pair.xi_z = 0.0;
            pair.plastic_state = 0.0;
            pair.max_overlap = 0.0;
            pair.flags = 0;
            pairs[p] = pair;
            continue;
        }

        let n = scale3(dp, 1.0 / dist);
        let mat_i = &materials[sphere_mat_id(pc_i.cell[3], n_materials)];
        let mat_j = &materials[sphere_mat_id(pc_j.cell[3], n_materials)];
        let sv_i = vel[pair.i as usize];
        let sv_j = vel[pair.j as usize];

        let e_i = (mat_i.youngs_mod * params.stiffness_scale).max(EPS);
        let e_j = (mat_j.youngs_mod * params.stiffness_scale).max(EPS);
        let nu_i = mat_i.poisson;
        let nu_j = mat_j.poisson;
        let inv_e = (1.0 - nu_i * nu_i) / e_i + (1.0 - nu_j * nu_j) / e_j;
        let e_eff = 1.0 / inv_e.max(EPS);

        let g_i = e_i / (2.0 * (1.0 + nu_i)).max(1e-6);
        let g_j = e_j / (2.0 * (1.0 + nu_j)).max(1e-6);
        let inv_g = (2.0 - nu_i) / g_i + (2.0 - nu_j) / g_j;
        let g_eff = 1.0 / inv_g.max(EPS);

        let r_eff = (r_i * r_j) / (r_i + r_j).max(EPS);
        let m_eff = 1.0 / (sv_i.vel_invm[3] + sv_j.vel_invm[3]).max(EPS);
        let mu = mat_i.friction.min(mat_j.friction);
        let mu_r = mat_i.rolling_friction.min(mat_j.rolling_friction);
        let e_rest = mat_i.restitution.min(mat_j.restitution).clamp(1e-4, 1.0);
        let ln_e = e_rest.ln();
        let beta = -ln_e / (ln_e * ln_e + PI * PI).sqrt();

        let sqrt_rd = (r_eff * delta).max(0.0).sqrt();
        let f_hertz = (4.0 / 3.0) * e_eff * sqrt_rd * delta;
        let mut f_el = f_hertz;
        let mut delta_p = pair.plastic_state;
        let delta_max = pair.max_overlap.max(delta);

        let sigma_y = if mat_i.yield_stress > 0.0 && mat_j.yield_stress > 0.0 {
            mat_i.yield_stress.min(mat_j.yield_stress)
        } else {
            mat_i.yield_stress.max(mat_j.yield_stress)
        };
        let p_ratio = mat_i.plastic_ratio.max(mat_j.plastic_ratio);

        let sigma_y_eff = sigma_y * params.stiffness_scale;
        if sigma_y_eff > 0.0 && p_ratio > 0.0 {
            let ry = (PI * sigma_y_eff) / (2.0 * e_eff).max(EPS);
            let delta_y = ry * ry * r_eff;
            if delta_max > delta_y {
                let f_y = (4.0 / 3.0) * e_eff * (r_eff * delta_y).max(0.0).sqrt() * delta_y;
                let f_hertz_max =
                    (4.0 / 3.0) * e_eff * (r_eff * delta_max).max(0.0).sqrt() * delta_max;
                let f_max = f_hertz_max.min(f_y + PI * sigma_y_eff * r_eff * (delta_max - delta_y));
                let frac = p_ratio.clamp(0.0, 0.99);
                delta_p = delta_p.max(frac * (delta_max - delta_y));
                if delta >= delta_max - EPS {
                    f_el = f_max;
                } else if delta > delta_p {
                    let span = (delta_max - delta_p).max(EPS);
                    let u = ((delta - delta_p) / span).clamp(0.0, 1.0);
                    f_el = f_max * u * u.sqrt();
                } else {
                    f_el = 0.0;
                }
            }
        }

        let r_ci = scale3(n, -(r_i - 0.5 * delta).max(0.0));
        let r_cj = scale3(n, (r_j - 0.5 * delta).max(0.0));
        let v_i = [sv_i.vel_invm[0], sv_i.vel_invm[1], sv_i.vel_invm[2]];
        let w_i = [sv_i.omega_invi[0], sv_i.omega_invi[1], sv_i.omega_invi[2]];
        let v_j = [sv_j.vel_invm[0], sv_j.vel_invm[1], sv_j.vel_invm[2]];
        let w_j = [sv_j.omega_invi[0], sv_j.omega_invi[1], sv_j.omega_invi[2]];
        let v_rel = sub3(add3(v_i, cross3(w_i, r_ci)), add3(v_j, cross3(w_j, r_cj)));
        let v_n = dot3(v_rel, n);
        let s_n = 2.0 * e_eff * sqrt_rd;
        let c_n = 2.0 * SQRT_5_6 * beta * (s_n * m_eff).max(0.0).sqrt();
        let f_n = if f_el > 0.0 {
            (f_el - c_n * v_n).max(0.0)
        } else {
            0.0
        };

        let v_t = sub3(v_rel, scale3(n, v_n));
        let k_t = 8.0 * g_eff * sqrt_rd;
        let c_t = 2.0 * SQRT_5_6 * beta * (k_t * m_eff).max(0.0).sqrt();
        let xi_old = [pair.xi_x, pair.xi_y, pair.xi_z];
        let mut xi = add3(sub3(xi_old, scale3(n, dot3(xi_old, n))), scale3(v_t, params.dt));

        let mut f_t = [0.0f32; 3];
        if f_n > 0.0 {
            f_t = sub3(scale3(xi, -k_t), scale3(v_t, c_t));
            let f_t_mag = norm3(f_t);
            let f_t_max = mu * f_n;
            if f_t_mag > f_t_max && f_t_mag > EPS {
                f_t = scale3(f_t, f_t_max / f_t_mag);
                if k_t > EPS {
                    xi = scale3(f_t, -1.0 / k_t);
                }
            }
        } else {
            xi = [0.0; 3];
        }

        let force_i = add3(scale3(n, f_n), f_t);
        let mut tau_i = cross3(r_ci, f_t);
        let mut tau_j = cross3(r_cj, scale3(f_t, -1.0));

        if mu_r > 0.0 && f_n > 0.0 {
            let omega_rel = sub3(w_i, w_j);
            let omega_roll = sub3(omega_rel, scale3(n, dot3(omega_rel, n)));
            let omega_mag = norm3(omega_roll);
            if omega_mag > EPS {
                let max_invi = sv_i.omega_invi[3].max(sv_j.omega_invi[3]);
                let tau_cap = if max_invi > 0.0 && params.dt > 0.0 {
                    omega_mag / (2.0 * max_invi * params.dt).max(EPS)
                } else {
                    1e30_f32
                };
                let tau_mag = (mu_r * r_eff * f_n).min(tau_cap);
                let tau_roll = scale3(omega_roll, -tau_mag / omega_mag);
                tau_i = add3(tau_i, tau_roll);
                tau_j = sub3(tau_j, tau_roll);
            }
        }

        let ov_ratio = delta / r_i.min(r_j).max(EPS);
        scratch[p] = GpuPairScratch {
            force_i: [force_i[0], force_i[1], force_i[2], ov_ratio],
            torque_i: [tau_i[0], tau_i[1], tau_i[2], 0.0],
            torque_j: [tau_j[0], tau_j[1], tau_j[2], 0.0],
        };
        pair.xi_x = xi[0];
        pair.xi_y = xi[1];
        pair.xi_z = xi[2];
        pair.plastic_state = delta_p;
        pair.max_overlap = delta_max;
        pair.flags = if f_n > 0.0 { 1 } else { 0 };
        pairs[p] = pair;
    }
}

/// Kernel 5: Atomic-free reverse CSR gather + gravity + full Hertz/damping/friction wall & platen contacts.
#[allow(clippy::too_many_arguments)]
pub fn twin_gather(
    params: &GpuSimParams,
    pos_cell: &[GpuSpherePosCell],
    vel: &[GpuSphereVel],
    materials: &[GpuMaterial],
    scratch: &[GpuPairScratch],
    csr_offsets: &[u32],
    csr_entries: &[GpuCsrEntry],
    forces: &mut [GpuSphereForce],
) {
    let n = (params.n_spheres as usize)
        .min(pos_cell.len())
        .min(vel.len())
        .min(forces.len());
    let n_materials = (params.n_materials as usize).min(materials.len()) as u32;
    let zero_v = [0.0f32; 3];

    for s in 0..n {
        let pc = pos_cell[s];
        if !is_sphere_active(pc.cell[3]) {
            forces[s] = GpuSphereForce::default();
            continue;
        }
        let mut total_f = [0.0f32; 3];
        let mut total_tau = [0.0f32; 3];
        let mut platen_f = 0.0f32;

        if s + 1 < csr_offsets.len() {
            let start = csr_offsets[s] as usize;
            let end = (csr_offsets[s + 1] as usize).min(csr_entries.len());
            for entry in &csr_entries[start..end] {
                let sc = &scratch[entry.pair_idx as usize];
                if entry.sign >= 0 {
                    for a in 0..3 {
                        total_f[a] += sc.force_i[a];
                        total_tau[a] += sc.torque_i[a];
                    }
                } else {
                    for a in 0..3 {
                        total_f[a] -= sc.force_i[a];
                        total_tau[a] += sc.torque_j[a];
                    }
                }
            }
        }

        let sv = vel[s];
        let inv_m = sv.vel_invm[3];
        if inv_m > 0.0 {
            let mass = 1.0 / inv_m;
            for a in 0..3 {
                total_f[a] += params.gravity[a] * mass;
            }

            let pos = [
                (pc.cell[0] as f32) * params.h_p + pc.offset_r[0],
                (pc.cell[1] as f32) * params.h_p + pc.offset_r[1],
                (pc.cell[2] as f32) * params.h_p + pc.offset_r[2],
            ];
            let r = pc.offset_r[3];
            let v = [sv.vel_invm[0], sv.vel_invm[1], sv.vel_invm[2]];
            let w = [sv.omega_invi[0], sv.omega_invi[1], sv.omega_invi[2]];
            let inv_i = sv.omega_invi[3];
            let mat_s = &materials[sphere_mat_id(pc.cell[3], n_materials)];

            if params.flags[0] == 0 {
                let wf = eval_wall_contact(params, r - pos[0], [1.0, 0.0, 0.0], zero_v, r, v, w, mass, inv_i, mat_s);
                total_f = add3(total_f, wf.force);
                total_tau = add3(total_tau, wf.torque);
                if params.box_dims[0] > 0.0 {
                    let wf = eval_wall_contact(
                        params, pos[0] + r - params.box_dims[0], [-1.0, 0.0, 0.0], zero_v, r, v, w, mass, inv_i, mat_s,
                    );
                    total_f = add3(total_f, wf.force);
                    total_tau = add3(total_tau, wf.torque);
                }
                if params.flags[1] == 0 {
                    let wf = eval_wall_contact(params, r - pos[1], [0.0, 1.0, 0.0], zero_v, r, v, w, mass, inv_i, mat_s);
                    total_f = add3(total_f, wf.force);
                    total_tau = add3(total_tau, wf.torque);
                    if params.box_dims[1] > 0.0 {
                        let wf = eval_wall_contact(
                            params, pos[1] + r - params.box_dims[1], [0.0, -1.0, 0.0], zero_v, r, v, w, mass, inv_i, mat_s,
                        );
                        total_f = add3(total_f, wf.force);
                        total_tau = add3(total_tau, wf.torque);
                    }
                }
            }

            if params.flags[1] == 0 {
                let wf = eval_wall_contact(params, r - pos[2], [0.0, 0.0, 1.0], zero_v, r, v, w, mass, inv_i, mat_s);
                total_f = add3(total_f, wf.force);
                total_tau = add3(total_tau, wf.torque);

                if params.flags[2] == 1 {
                    let pv = [params.platen_vel[0], params.platen_vel[1], params.platen_vel[2]];
                    let wf = eval_wall_contact(
                        params, pos[2] + r - params.box_dims[3], [0.0, 0.0, -1.0], pv, r, v, w, mass, inv_i, mat_s,
                    );
                    total_f = add3(total_f, wf.force);
                    total_tau = add3(total_tau, wf.torque);
                    platen_f = (-wf.force[2]).max(0.0);
                } else if params.box_dims[2] > 0.0 {
                    let wf = eval_wall_contact(
                        params, pos[2] + r - params.box_dims[2], [0.0, 0.0, -1.0], zero_v, r, v, w, mass, inv_i, mat_s,
                    );
                    total_f = add3(total_f, wf.force);
                    total_tau = add3(total_tau, wf.torque);
                }
            } else {
                let wf = eval_wall_contact(params, r - pos[1], [0.0, 1.0, 0.0], zero_v, r, v, w, mass, inv_i, mat_s);
                total_f = add3(total_f, wf.force);
                total_tau = add3(total_tau, wf.torque);

                if params.flags[2] == 1 {
                    let pv = [params.platen_vel[0], params.platen_vel[1], params.platen_vel[2]];
                    let wf = eval_wall_contact(
                        params, pos[1] + r - params.box_dims[3], [0.0, -1.0, 0.0], pv, r, v, w, mass, inv_i, mat_s,
                    );
                    total_f = add3(total_f, wf.force);
                    total_tau = add3(total_tau, wf.torque);
                    platen_f = (-wf.force[1]).max(0.0);
                } else if params.box_dims[1] > 0.0 {
                    let wf = eval_wall_contact(
                        params, pos[1] + r - params.box_dims[1], [0.0, -1.0, 0.0], zero_v, r, v, w, mass, inv_i, mat_s,
                    );
                    total_f = add3(total_f, wf.force);
                    total_tau = add3(total_tau, wf.torque);
                }
            }
        }

        if params.flags[1] == 1 {
            total_f[2] = 0.0;
            total_tau[0] = 0.0;
            total_tau[1] = 0.0;
        }

        forces[s] = GpuSphereForce {
            force: [total_f[0], total_f[1], total_f[2], platen_f],
            torque: [total_tau[0], total_tau[1], total_tau[2], 0.0],
        };
    }
}

/// Kernel 6: Velocity-Verlet second half-kick.
pub fn twin_correct(
    params: &GpuSimParams,
    pos_cell: &[GpuSpherePosCell],
    vel: &mut [GpuSphereVel],
    forces: &[GpuSphereForce],
) {
    let n = (params.n_spheres as usize)
        .min(pos_cell.len())
        .min(vel.len())
        .min(forces.len());
    let half_dt = 0.5 * params.dt;

    for s in 0..n {
        if !is_sphere_active(pos_cell[s].cell[3]) {
            continue;
        }
        let sv = vel[s];
        let inv_m = sv.vel_invm[3];
        let inv_i = sv.omega_invi[3];
        if inv_m <= 0.0 {
            continue;
        }
        let sf = forces[s];
        let mut v = [
            sv.vel_invm[0] + (sf.force[0] * inv_m) * half_dt,
            sv.vel_invm[1] + (sf.force[1] * inv_m) * half_dt,
            sv.vel_invm[2] + (sf.force[2] * inv_m) * half_dt,
        ];
        let mut w = [
            sv.omega_invi[0] + (sf.torque[0] * inv_i) * half_dt,
            sv.omega_invi[1] + (sf.torque[1] * inv_i) * half_dt,
            sv.omega_invi[2] + (sf.torque[2] * inv_i) * half_dt,
        ];
        if params.flags[1] == 1 {
            v[2] = 0.0;
            w[0] = 0.0;
            w[1] = 0.0;
        }
        vel[s].vel_invm = [v[0], v[1], v[2], inv_m];
        vel[s].omega_invi = [w[0], w[1], w[2], inv_i];
    }
}

/// Kernel 7: Reduction computing total KE, max overlap ratio, platen force, and active contact count.
pub fn twin_reduce(
    params: &GpuSimParams,
    pos_cell: &[GpuSpherePosCell],
    vel: &[GpuSphereVel],
    forces: &[GpuSphereForce],
    pairs: &[GpuPairState],
    scratch: &[GpuPairScratch],
) -> GpuReduceOut {
    let n = (params.n_spheres as usize)
        .min(pos_cell.len())
        .min(vel.len())
        .min(forces.len());
    let mut ke = 0.0f32;
    let mut platen_f = 0.0f32;
    for s in 0..n {
        if !is_sphere_active(pos_cell[s].cell[3]) {
            continue;
        }
        let sv = vel[s];
        if sv.vel_invm[3] > 0.0 {
            let mass = 1.0 / sv.vel_invm[3];
            let v = [sv.vel_invm[0], sv.vel_invm[1], sv.vel_invm[2]];
            ke += 0.5 * mass * dot3(v, v);
        }
        if sv.omega_invi[3] > 0.0 {
            let inertia = 1.0 / sv.omega_invi[3];
            let w = [sv.omega_invi[0], sv.omega_invi[1], sv.omega_invi[2]];
            ke += 0.5 * inertia * dot3(w, w);
        }
        platen_f += forces[s].force[3];
    }
    let n_pairs = (params.n_pairs as usize).min(pairs.len()).min(scratch.len());
    let mut max_ov = 0.0f32;
    let mut active_cnt = 0u32;
    for p in 0..n_pairs {
        if pairs[p].flags != 0 {
            active_cnt += 1;
            max_ov = max_ov.max(scratch[p].force_i[3]);
        }
    }
    GpuReduceOut {
        ke_total: ke,
        max_overlap: max_ov,
        platen_force: platen_f,
        active_contacts: active_cnt,
    }
}

/// Execute one full Velocity-Verlet twin step.
#[allow(clippy::too_many_arguments)]
pub fn twin_step(
    params: &GpuSimParams,
    pos_cell: &mut [GpuSpherePosCell],
    vel: &mut [GpuSphereVel],
    materials: &[GpuMaterial],
    pairs: &mut [GpuPairState],
    scratch: &mut [GpuPairScratch],
    csr_offsets: &[u32],
    csr_entries: &[GpuCsrEntry],
    forces: &mut [GpuSphereForce],
) -> GpuReduceOut {
    twin_predict(params, pos_cell, vel, forces);
    twin_sphere_update(params, pos_cell, vel);
    twin_contact(params, pos_cell, vel, materials, pairs, scratch);
    twin_gather(params, pos_cell, vel, materials, scratch, csr_offsets, csr_entries, forces);
    twin_correct(params, pos_cell, vel, forces);
    twin_reduce(params, pos_cell, vel, forces, pairs, scratch)
}

/// Kernel 8: Exact Rust CPU twin of the `bond_forces` WGSL compute kernel.
pub fn twin_bond_forces(
    params: &GpuSimParams,
    pos_cell: &[GpuSpherePosCell],
    vel: &[GpuSphereVel],
    bonds: &mut [GpuBondState],
    bond_scratch: &mut [GpuBondScratch],
) {
    let n_bonds = (params.flags[3] as usize).min(bonds.len()).min(bond_scratch.len());
    let z_locked = params.flags[1] != 0;

    for idx in 0..n_bonds {
        let zero = GpuBondScratch::default();
        let b = bonds[idx];
        if b.intact == 0
            || b.i >= params.n_spheres
            || b.j >= params.n_spheres
            || (b.i as usize) >= pos_cell.len()
            || (b.j as usize) >= pos_cell.len()
        {
            bond_scratch[idx] = zero;
            continue;
        }
        let pi_s = pos_cell[b.i as usize];
        let pj_s = pos_cell[b.j as usize];
        if !is_sphere_active(pi_s.cell[3]) || !is_sphere_active(pj_s.cell[3]) {
            bond_scratch[idx] = zero;
            continue;
        }

        let mut r_ij = [
            (pj_s.cell[0] - pi_s.cell[0]) as f32 * params.h_p + (pj_s.offset_r[0] - pi_s.offset_r[0]),
            (pj_s.cell[1] - pi_s.cell[1]) as f32 * params.h_p + (pj_s.offset_r[1] - pi_s.offset_r[1]),
            (pj_s.cell[2] - pi_s.cell[2]) as f32 * params.h_p + (pj_s.offset_r[2] - pi_s.offset_r[2]),
        ];
        if params.flags[0] == 1 {
            if params.box_dims[0] > 0.0 {
                r_ij[0] -= (r_ij[0] / params.box_dims[0]).round() * params.box_dims[0];
            }
            if !z_locked && params.box_dims[1] > 0.0 {
                r_ij[1] -= (r_ij[1] / params.box_dims[1]).round() * params.box_dims[1];
            }
        }
        if z_locked {
            r_ij[2] = 0.0;
        }
        let dist = norm3(r_ij);
        let r_b = b.radius;
        if dist <= EPS || r_b <= 1e-4 {
            bond_scratch[idx] = zero;
            continue;
        }
        let n = scale3(r_ij, 1.0 / dist);
        let r_b2 = r_b * r_b;
        let r_b4 = r_b2 * r_b2;
        let area = PI * r_b2;
        let i_bend = 0.25 * PI * r_b4;
        let j_polar = 0.5 * PI * r_b4;

        let s_scale = params.stiffness_scale;
        let kn = b.kn * s_scale;
        let ks = b.ks * s_scale;
        let k_n_eff = kn * area;
        let k_s_eff = ks * area;
        let k_b_eff = kn * i_bend;
        let k_t_eff = ks * j_polar;

        let half_d = 0.5 * dist;
        let vi = vel[b.i as usize];
        let vj = vel[b.j as usize];
        let mut v_i = [vi.vel_invm[0], vi.vel_invm[1], vi.vel_invm[2]];
        let mut v_j = [vj.vel_invm[0], vj.vel_invm[1], vj.vel_invm[2]];
        let mut w_i = [vi.omega_invi[0], vi.omega_invi[1], vi.omega_invi[2]];
        let mut w_j = [vj.omega_invi[0], vj.omega_invi[1], vj.omega_invi[2]];
        if z_locked {
            v_i[2] = 0.0;
            v_j[2] = 0.0;
            w_i = [0.0, 0.0, w_i[2]];
            w_j = [0.0, 0.0, w_j[2]];
        }

        let wsum = scale3(add3(w_j, w_i), half_d);
        let v_rel = sub3(sub3(v_j, v_i), cross3(wsum, n));
        let v_n = dot3(v_rel, n);
        let v_s = sub3(v_rel, scale3(n, v_n));
        let dw = sub3(w_j, w_i);
        let dw_t = dot3(dw, n);
        let dw_b = sub3(dw, scale3(n, dw_t));

        let dt = params.dt;
        let mut fn_el = b.force_n + k_n_eff * (v_n * dt);
        let fs_old = [b.force_s[0], b.force_s[1], b.force_s[2]];
        let mut fs_el = add3(sub3(fs_old, scale3(n, dot3(fs_old, n))), scale3(v_s, k_s_eff * dt));
        let mut mt_el = b.moment_t + k_t_eff * (dw_t * dt);
        let mb_old = [b.moment_b[0], b.moment_b[1], b.moment_b[2]];
        let mut mb_el = add3(sub3(mb_old, scale3(n, dot3(mb_old, n))), scale3(dw_b, k_b_eff * dt));
        if z_locked {
            fs_el[2] = 0.0;
            mt_el = 0.0;
            mb_el = [0.0, 0.0, mb_el[2]];
        }

        let sigma_y = b.yield_moment_stress * s_scale;
        let mut yielded_flag = b.yielded;
        if sigma_y > 0.0 {
            let m_yield = sigma_y * i_bend / r_b;
            let mb_mag = norm3(mb_el);
            if mb_mag > m_yield && mb_mag > EPS {
                mb_el = scale3(mb_el, m_yield / mb_mag);
                yielded_flag = 1;
            }
            let t_yield = sigma_y * j_polar / r_b;
            if mt_el.abs() > t_yield {
                mt_el = mt_el.signum() * t_yield;
                yielded_flag = 1;
            }
        }

        let sigma_t_max = b.tensile_strength * s_scale;
        let tau_s_max = b.shear_strength * s_scale;
        let sigma_max = fn_el / area + norm3(mb_el) * r_b / i_bend;
        let tau_max = norm3(fs_el) / area + mt_el.abs() * r_b / j_polar;
        if b.breakable != 0 {
            if (sigma_t_max > 0.0 && sigma_max > sigma_t_max)
                || (tau_s_max > 0.0 && tau_max > tau_s_max)
            {
                bonds[idx].intact = 0;
                bonds[idx].force_n = 0.0;
                bonds[idx].moment_t = 0.0;
                bonds[idx].yielded = yielded_flag;
                bonds[idx].force_s = [0.0; 4];
                bonds[idx].moment_b = [0.0; 4];
                bond_scratch[idx] = zero;
                continue;
            }
        } else {
            if sigma_t_max > 0.0 && fn_el > sigma_t_max * area {
                fn_el = sigma_t_max * area;
                yielded_flag = 1;
            }
            let fs_cap = tau_s_max * area;
            let fs_m = norm3(fs_el);
            if tau_s_max > 0.0 && fs_m > fs_cap && fs_m > EPS {
                fs_el = scale3(fs_el, fs_cap / fs_m);
                yielded_flag = 1;
            }
        }

        bonds[idx].force_n = fn_el;
        bonds[idx].moment_t = mt_el;
        bonds[idx].yielded = yielded_flag;
        bonds[idx].force_s = [fs_el[0], fs_el[1], fs_el[2], 0.0];
        bonds[idx].moment_b = [mb_el[0], mb_el[1], mb_el[2], 0.0];

        let beta = b.damping_ratio.max(0.0);
        let inv_m_sum = vi.vel_invm[3] + vj.vel_invm[3];
        let m_eff = if inv_m_sum > EPS { 1.0 / inv_m_sum.max(EPS) } else { 0.0 };
        let cn = 2.0 * beta * (k_n_eff * m_eff).max(0.0).sqrt();
        let cs = 2.0 * beta * (k_s_eff * m_eff).max(0.0).sqrt();

        let mut f_i = add3(scale3(n, fn_el + cn * v_n), add3(fs_el, scale3(v_s, cs)));
        let m_i = add3(scale3(n, mt_el), mb_el);
        let af = cross3(scale3(n, half_d), f_i);
        let mut t_i = add3(af, m_i);
        let mut t_j = sub3(af, m_i);
        if z_locked {
            f_i[2] = 0.0;
            t_i = [0.0, 0.0, t_i[2]];
            t_j = [0.0, 0.0, t_j[2]];
        }
        bond_scratch[idx] = GpuBondScratch {
            force_i: [f_i[0], f_i[1], f_i[2], 0.0],
            torque_i: [t_i[0], t_i[1], t_i[2], 0.0],
            torque_j: [t_j[0], t_j[1], t_j[2], 0.0],
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_twin_remap_preserves_history() {
        let old = vec![
            GpuPairState { i: 0, j: 2, xi_x: 0.1, xi_y: -0.2, xi_z: 0.3, plastic_state: 0.05, max_overlap: 0.08, flags: 1 },
            GpuPairState { i: 1, j: 3, xi_x: 0.4, xi_y: 0.5, xi_z: -0.1, plastic_state: 0.02, max_overlap: 0.04, flags: 1 },
        ];
        let mut new_pairs = vec![
            GpuPairState { i: 0, j: 1, ..Default::default() },
            GpuPairState { i: 0, j: 2, ..Default::default() },
            GpuPairState { i: 1, j: 3, ..Default::default() },
        ];
        let params = GpuSimParams { n_pairs: 3, n_old_pairs: 2, ..Default::default() };
        twin_remap(&params, &old, &mut new_pairs);
        assert_eq!(new_pairs[0].xi_x, 0.0);
        assert!((new_pairs[1].xi_x - 0.1).abs() < 1e-6);
        assert!((new_pairs[1].plastic_state - 0.05).abs() < 1e-6);
        assert!((new_pairs[2].xi_y - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_twin_hertz_parity_with_core() {
        let mat = GpuMaterial {
            youngs_mod: 1.0e5,
            poisson: 0.25,
            friction: 0.5,
            rolling_friction: 0.05,
            restitution: 0.5,
            density: 1.0,
            yield_stress: 0.0,
            plastic_ratio: 0.0,
        };
        let mats = vec![mat];
        let mut pos = vec![
            GpuSpherePosCell { cell: [0, 0, 1, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.0, 0.0, 0.0, 0.5] },
            GpuSpherePosCell { cell: [0, 0, 1, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.95, 0.0, 0.0, 0.5] },
        ];
        let mut vel = vec![
            GpuSphereVel { vel_invm: [0.1, 0.05, 0.0, 1.0], omega_invi: [0.0, 0.0, 0.2, 2.5] },
            GpuSphereVel { vel_invm: [-0.1, -0.05, 0.0, 1.0], omega_invi: [0.0, 0.0, -0.1, 2.5] },
        ];
        let params = GpuSimParams {
            n_spheres: 2,
            n_pairs: 1,
            n_materials: 1,
            dt: 1e-4,
            h_p: 1.0,
            inv_h_p: 1.0,
            stiffness_scale: 1.0,
            gravity: [0.0, 0.0, 0.0, 0.0],
            box_dims: [10.0, 10.0, 10.0, 10.0],
            flags: [2, 0, 0, 0],
            platen_vel: [0.0; 4],
            ..Default::default()
        };
        let mut pairs = vec![GpuPairState { i: 0, j: 1, ..Default::default() }];
        let mut scratch = vec![GpuPairScratch::default()];
        twin_contact(&params, &pos, &vel, &mats, &mut pairs, &mut scratch);

        let e_eff = mat.youngs_mod / (2.0 * (1.0 - mat.poisson * mat.poisson));
        let r_eff = 0.25_f32;
        let delta = 0.05_f32;
        let f_hertz = (4.0 / 3.0) * e_eff * (r_eff * delta).sqrt() * delta;
        assert!(scratch[0].force_i[0] < -f_hertz, "compressive normal force with approach damping exceeds Hertz");
        assert!(scratch[0].force_i[1] < 0.0, "tangential friction must oppose relative slip");
        assert_eq!(pairs[0].flags, 1);

        let csr_offsets = vec![0u32, 1, 2];
        let csr_entries = vec![GpuCsrEntry { pair_idx: 0, sign: 1 }, GpuCsrEntry { pair_idx: 0, sign: -1 }];
        let mut forces = vec![GpuSphereForce::default(); 2];
        twin_gather(&params, &pos, &vel, &mats, &scratch, &csr_offsets, &csr_entries, &mut forces);
        assert!((forces[0].force[0] + forces[1].force[0]).abs() < 1e-4, "Newton 3rd law violation");

        let red = twin_step(
            &params, &mut pos, &mut vel, &mats, &mut pairs, &mut scratch,
            &csr_offsets, &csr_entries, &mut forces,
        );
        assert_eq!(red.active_contacts, 1);
        assert!(red.ke_total > 0.0);
    }

    #[test]
    fn test_twin_tier_a_plastic_unloading() {
        let mat = GpuMaterial {
            youngs_mod: 1.0e5,
            poisson: 0.25,
            friction: 0.3,
            rolling_friction: 0.0,
            restitution: 1.0,
            density: 1.0,
            yield_stress: 1.0e3,
            plastic_ratio: 0.8,
        };
        let mats = vec![mat];
        let vel = vec![
            GpuSphereVel { vel_invm: [0.0, 0.0, 0.0, 1.0], omega_invi: [0.0, 0.0, 0.0, 1.0] },
            GpuSphereVel { vel_invm: [0.0, 0.0, 0.0, 1.0], omega_invi: [0.0, 0.0, 0.0, 1.0] },
        ];
        let params = GpuSimParams {
            n_spheres: 2,
            n_pairs: 1,
            n_materials: 1,
            dt: 1e-3,
            h_p: 1.0,
            inv_h_p: 1.0,
            stiffness_scale: 1.0,
            flags: [2, 0, 0, 0],
            ..Default::default()
        };
        let mut pairs = vec![GpuPairState { i: 0, j: 1, ..Default::default() }];
        let mut scratch = vec![GpuPairScratch::default()];

        let pos_load = vec![
            GpuSpherePosCell { cell: [0, 0, 0, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.0, 0.0, 0.0, 0.5] },
            GpuSpherePosCell { cell: [0, 0, 0, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.90, 0.0, 0.0, 0.5] },
        ];
        twin_contact(&params, &pos_load, &vel, &mats, &mut pairs, &mut scratch);
        let f_load = -scratch[0].force_i[0];
        assert!(pairs[0].max_overlap > 0.09);
        assert!(pairs[0].plastic_state > 0.0);

        let pos_unload = vec![
            GpuSpherePosCell { cell: [0, 0, 0, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.0, 0.0, 0.0, 0.5] },
            GpuSpherePosCell { cell: [0, 0, 0, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.94, 0.0, 0.0, 0.5] },
        ];
        twin_contact(&params, &pos_unload, &vel, &mats, &mut pairs, &mut scratch);
        let f_unload = -scratch[0].force_i[0];
        assert!(f_unload < f_load, "Unloading force must drop below peak loading force");
    }

    #[test]
    fn test_twin_platen_and_reduce_parity() {
        let mat = GpuMaterial {
            youngs_mod: 1.0e5,
            poisson: 0.25,
            friction: 0.4,
            rolling_friction: 0.05,
            restitution: 0.6,
            density: 1.0,
            yield_stress: 0.0,
            plastic_ratio: 0.0,
        };
        let mats = vec![mat];
        let pos = vec![GpuSpherePosCell {
            cell: [1, 1, 2, GpuSpherePosCell::pack_meta(0, true)],
            offset_r: [0.0, 0.0, 0.0, 0.5],
        }];
        let vel = vec![GpuSphereVel {
            vel_invm: [0.2, 0.0, 0.0, 1.0],
            omega_invi: [0.0, 0.0, 0.0, 2.5],
        }];
        let params = GpuSimParams {
            n_spheres: 1,
            n_pairs: 0,
            n_materials: 1,
            dt: 1e-4,
            h_p: 1.0,
            inv_h_p: 1.0,
            stiffness_scale: 1.0,
            gravity: [0.0, 0.0, -9.81, 0.0],
            box_dims: [10.0, 10.0, 10.0, 2.45],
            flags: [0, 0, 1, 0],
            platen_vel: [0.0, 0.0, -0.05, 0.0],
            ..Default::default()
        };
        let mut forces = vec![GpuSphereForce::default()];
        twin_gather(&params, &pos, &vel, &mats, &[], &[0, 0], &[], &mut forces);
        assert!(forces[0].force[3] > 0.0, "platen_f must be recorded in force[3]");
        assert!(forces[0].force[0] < 0.0, "platen friction must oppose +x sliding");
        let red = twin_reduce(&params, &pos, &vel, &forces, &[], &[]);
        assert!((red.platen_force - forces[0].force[3]).abs() < 1e-6);
    }

    #[test]
    fn bond_twin_axial_and_plastic_hinge_match_physics() {
        let mut params = GpuSimParams::default();
        params.n_spheres = 2;
        params.dt = 0.01;
        params.h_p = 1.0;
        params.inv_h_p = 1.0;
        params.stiffness_scale = 1.0;
        params.flags[3] = 1;

        let pos = [
            GpuSpherePosCell { cell: [0, 0, 0, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.0, 0.0, 0.0, 0.5] },
            GpuSpherePosCell { cell: [1, 0, 0, GpuSpherePosCell::pack_meta(0, true)], offset_r: [0.0, 0.0, 0.0, 0.5] },
        ];
        let vel = [
            GpuSphereVel { vel_invm: [0.0, 0.0, 0.0, 1.0], omega_invi: [0.0, 0.0, 0.0, 1.0] },
            GpuSphereVel { vel_invm: [1.0, 0.0, 0.0, 1.0], omega_invi: [0.0, 0.0, 50.0, 1.0] },
        ];
        let mut bonds = [GpuBondState {
            i: 0,
            j: 1,
            intact: 1,
            breakable: 0,
            rest_length: 1.0,
            radius: 0.4,
            kn: 100.0,
            ks: 50.0,
            tensile_strength: 1000.0,
            shear_strength: 1000.0,
            yield_moment_stress: 10.0,
            damping_ratio: 0.0,
            ..Default::default()
        }];
        let mut scratch = [GpuBondScratch::default()];
        twin_bond_forces(&params, &pos, &vel, &mut bonds, &mut scratch);

        assert_eq!(bonds[0].intact, 1);
        assert_eq!(bonds[0].yielded, 1, "bending moment should yield at plastic hinge");
        assert!(scratch[0].force_i[0] > 0.0, "tensile bond should pull i toward j");
        let net_ang = -scratch[0].force_i[1] + scratch[0].torque_i[2] + scratch[0].torque_j[2];
        assert!(net_ang.abs() < 1e-5, "net angular momentum={net_ang}");
    }
}
