const PI: f32 = 3.14159265358979323846;
const SQRT_5_6: f32 = 0.9128709291752769;
const EPS: f32 = 1e-12;

struct GpuSimParams {
    n_spheres: u32,
    n_pairs: u32,
    n_old_pairs: u32,
    n_materials: u32,
    dt: f32,
    h_p: f32,
    inv_h_p: f32,
    stiffness_scale: f32,
    gravity: vec4<f32>,
    box_dims: vec4<f32>,
    flags: vec4<u32>,
    platen_vel: vec4<f32>,
}

struct GpuSpherePosCell {
    cell: vec4<i32>,
    offset_r: vec4<f32>,
}

struct GpuSphereVel {
    vel_invm: vec4<f32>,
    omega_invi: vec4<f32>,
}

struct GpuSphereForce {
    force: vec4<f32>,
    torque: vec4<f32>,
}

struct GpuMaterial {
    youngs_mod: f32,
    poisson: f32,
    friction: f32,
    rolling_friction: f32,
    restitution: f32,
    density: f32,
    yield_stress: f32,
    plastic_ratio: f32,
}

struct GpuPairState {
    i: u32,
    j: u32,
    xi_x: f32,
    xi_y: f32,
    xi_z: f32,
    plastic_state: f32,
    max_overlap: f32,
    flags: u32,
}

struct GpuPairScratch {
    force_i: vec4<f32>,
    torque_i: vec4<f32>,
    torque_j: vec4<f32>,
}

struct GpuCsrEntry {
    pair_idx: u32,
    sign: i32,
}

struct GpuReduceOut {
    ke_total: f32,
    max_overlap: f32,
    platen_force: f32,
    active_contacts: u32,
}

struct WallResult {
    force: vec3<f32>,
    torque: vec3<f32>,
}

@group(0) @binding(0) var<uniform> params: GpuSimParams;
@group(0) @binding(1) var<storage, read_write> pos_cell: array<GpuSpherePosCell>;
@group(0) @binding(2) var<storage, read_write> vel: array<GpuSphereVel>;
@group(0) @binding(3) var<storage, read_write> forces: array<GpuSphereForce>;
@group(0) @binding(4) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(5) var<storage, read> old_pairs: array<GpuPairState>;
@group(0) @binding(6) var<storage, read_write> pairs: array<GpuPairState>;
@group(0) @binding(7) var<storage, read_write> pair_scratch: array<GpuPairScratch>;
@group(0) @binding(8) var<storage, read> csr_offsets: array<u32>;
@group(0) @binding(9) var<storage, read> csr_entries: array<GpuCsrEntry>;
@group(0) @binding(10) var<storage, read_write> reduce_out: GpuReduceOut;

fn is_sphere_active(cell_w: i32) -> bool {
    return ((bitcast<u32>(cell_w) >> 16u) & 1u) != 0u;
}

fn sphere_mat_id(cell_w: i32) -> u32 {
    if (params.n_materials == 0u) {
        return 0u;
    }
    let raw = bitcast<u32>(cell_w) & 0xFFFFu;
    return min(raw, params.n_materials - 1u);
}

fn eval_wall_contact(
    delta: f32,
    n_wall: vec3<f32>,
    v_wall: vec3<f32>,
    r: f32,
    v: vec3<f32>,
    w: vec3<f32>,
    mass: f32,
    inv_i: f32,
    mat_s: GpuMaterial,
) -> WallResult {
    if (delta <= 0.0) {
        return WallResult(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let e_s = mat_s.youngs_mod * params.stiffness_scale;
    let nu = mat_s.poisson;
    let e_eff = e_s / max(1.0 - nu * nu, 1e-6);
    let g_s = e_s / max(2.0 * (1.0 + nu), 1e-6);
    let g_eff = g_s / max(2.0 - nu, 1e-6);
    let sqrt_rd = sqrt(max(r * delta, 0.0));
    let f_el = (4.0 / 3.0) * e_eff * sqrt_rd * delta;
    let s_n = 2.0 * e_eff * sqrt_rd;
    let e_rest = clamp(mat_s.restitution, 1e-4, 1.0);
    let ln_e = log(e_rest);
    let beta = -ln_e / sqrt(ln_e * ln_e + PI * PI);
    let c_n = 2.0 * SQRT_5_6 * beta * sqrt(max(s_n * mass, 0.0));

    let r_c = -n_wall * max(r - delta, 0.0);
    let v_rel = (v + cross(w, r_c)) - v_wall;
    let v_n = dot(v_rel, n_wall);
    let f_n = max(f_el - c_n * v_n, 0.0);

    let v_t = v_rel - n_wall * v_n;
    let k_t = 8.0 * g_eff * sqrt_rd;
    let c_t = 2.0 * SQRT_5_6 * beta * sqrt(max(k_t * mass, 0.0));
    var f_t = -c_t * v_t;
    let f_t_mag = length(f_t);
    let f_t_max = mat_s.friction * f_n;
    if (f_t_mag > f_t_max && f_t_mag > EPS) {
        f_t *= f_t_max / f_t_mag;
    }

    var tau = cross(r_c, f_t);
    if (mat_s.rolling_friction > 0.0 && f_n > 0.0) {
        let w_roll = w - n_wall * dot(w, n_wall);
        let w_mag = length(w_roll);
        if (w_mag > EPS) {
            let tau_cap = select(1e30, w_mag / max(inv_i * params.dt, EPS), inv_i > 0.0 && params.dt > 0.0);
            let tau_mag = min(mat_s.rolling_friction * r * f_n, tau_cap);
            tau -= tau_mag * (w_roll / w_mag);
        }
    }
    return WallResult(f_n * n_wall + f_t, tau);
}

@compute @workgroup_size(64)
fn remap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.n_pairs) {
        return;
    }
    let ti = pairs[idx].i;
    let tj = pairs[idx].j;
    var lo: u32 = 0u;
    var hi: u32 = params.n_old_pairs;
    var found: bool = false;
    var match_idx: u32 = 0u;

    while (lo < hi) {
        let mid = lo + ((hi - lo) >> 1u);
        let op = old_pairs[mid];
        if (op.i < ti || (op.i == ti && op.j < tj)) {
            lo = mid + 1u;
        } else if (op.i > ti || (op.i == ti && op.j > tj)) {
            hi = mid;
        } else {
            found = true;
            match_idx = mid;
            break;
        }
    }

    if (found) {
        let op = old_pairs[match_idx];
        pairs[idx].xi_x = op.xi_x;
        pairs[idx].xi_y = op.xi_y;
        pairs[idx].xi_z = op.xi_z;
        pairs[idx].plastic_state = op.plastic_state;
        pairs[idx].max_overlap = op.max_overlap;
        pairs[idx].flags = op.flags;
    } else {
        pairs[idx].xi_x = 0.0;
        pairs[idx].xi_y = 0.0;
        pairs[idx].xi_z = 0.0;
        pairs[idx].plastic_state = 0.0;
        pairs[idx].max_overlap = 0.0;
        pairs[idx].flags = 0u;
    }
}

@compute @workgroup_size(64)
fn predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.n_spheres) {
        return;
    }
    let pc = pos_cell[s];
    if (!is_sphere_active(pc.cell.w)) {
        return;
    }
    let sv = vel[s];
    let inv_m = sv.vel_invm.w;
    let inv_i = sv.omega_invi.w;
    if (inv_m <= 0.0) {
        return;
    }
    let sf = forces[s];
    let half_dt = 0.5 * params.dt;

    var v = sv.vel_invm.xyz + (sf.force.xyz * inv_m) * half_dt;
    var w = sv.omega_invi.xyz + (sf.torque.xyz * inv_i) * half_dt;
    var cell = pc.cell.xyz;
    var off = pc.offset_r.xyz + v * params.dt;

    if (params.h_p > 0.0) {
        let shift = vec3<i32>(floor(off * params.inv_h_p + vec3<f32>(0.5)));
        cell += shift;
        off -= vec3<f32>(shift) * params.h_p;
    }

    if (params.flags.x == 1u && params.h_p > 0.0) {
        let bx = params.box_dims.x;
        let by = params.box_dims.y;
        if (bx > 0.0) {
            let px = f32(cell.x) * params.h_p + off.x;
            if (px < 0.0 || px >= bx) {
                var wx = px - floor(px / bx) * bx;
                if (wx >= bx) {
                    wx = 0.0;
                }
                let cx = i32(floor(wx * params.inv_h_p + 0.5));
                cell.x = cx;
                off.x = wx - f32(cx) * params.h_p;
            }
        }
        if (params.flags.y == 0u && by > 0.0) {
            let py = f32(cell.y) * params.h_p + off.y;
            if (py < 0.0 || py >= by) {
                var wy = py - floor(py / by) * by;
                if (wy >= by) {
                    wy = 0.0;
                }
                let cy = i32(floor(wy * params.inv_h_p + 0.5));
                cell.y = cy;
                off.y = wy - f32(cy) * params.h_p;
            }
        }
    }

    if (params.flags.y == 1u) {
        // 2D: keep the locked out-of-plane coordinate, only stop out-of-plane motion.
        v.z = 0.0;
        w.x = 0.0;
        w.y = 0.0;
    }

    pos_cell[s].cell = vec4<i32>(cell, pc.cell.w);
    pos_cell[s].offset_r = vec4<f32>(off, pc.offset_r.w);
    vel[s].vel_invm = vec4<f32>(v, inv_m);
    vel[s].omega_invi = vec4<f32>(w, inv_i);
}

@compute @workgroup_size(64)
fn sphere_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.n_spheres) {
        return;
    }
    let pc = pos_cell[s];
    if (!is_sphere_active(pc.cell.w)) {
        return;
    }
    var cell = pc.cell.xyz;
    var off = pc.offset_r.xyz;
    if (params.h_p > 0.0) {
        let shift = vec3<i32>(floor(off * params.inv_h_p + vec3<f32>(0.5)));
        cell += shift;
        off -= vec3<f32>(shift) * params.h_p;
    }
    if (params.flags.y == 1u) {
        vel[s].vel_invm.z = 0.0;
        vel[s].omega_invi.x = 0.0;
        vel[s].omega_invi.y = 0.0;
    }
    pos_cell[s].cell = vec4<i32>(cell, pc.cell.w);
    pos_cell[s].offset_r = vec4<f32>(off, pc.offset_r.w);
}

@compute @workgroup_size(64)
fn contact(@builtin(global_invocation_id) gid: vec3<u32>) {
    let p = gid.x;
    if (p >= params.n_pairs) {
        return;
    }
    var pair = pairs[p];
    if (pair.i >= params.n_spheres || pair.j >= params.n_spheres) {
        pair_scratch[p] = GpuPairScratch(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }
    let pc_i = pos_cell[pair.i];
    let pc_j = pos_cell[pair.j];
    if (!is_sphere_active(pc_i.cell.w) || !is_sphere_active(pc_j.cell.w)) {
        pair_scratch[p] = GpuPairScratch(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        pair.xi_x = 0.0;
        pair.xi_y = 0.0;
        pair.xi_z = 0.0;
        pair.plastic_state = 0.0;
        pair.max_overlap = 0.0;
        pair.flags = 0u;
        pairs[p] = pair;
        return;
    }

    var dp = vec3<f32>(pc_i.cell.xyz - pc_j.cell.xyz) * params.h_p
        + (pc_i.offset_r.xyz - pc_j.offset_r.xyz);
    if (params.flags.x == 1u) {
        if (params.box_dims.x > 0.0) {
            dp.x -= round(dp.x / params.box_dims.x) * params.box_dims.x;
        }
        if (params.flags.y == 0u && params.box_dims.y > 0.0) {
            dp.y -= round(dp.y / params.box_dims.y) * params.box_dims.y;
        }
    }
    if (params.flags.y == 1u) {
        dp.z = 0.0;
    }

    let r_i = pc_i.offset_r.w;
    let r_j = pc_j.offset_r.w;
    let dist = length(dp);
    let delta = (r_i + r_j) - dist;
    if (delta <= 0.0 || dist < EPS) {
        pair_scratch[p] = GpuPairScratch(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
        pair.xi_x = 0.0;
        pair.xi_y = 0.0;
        pair.xi_z = 0.0;
        pair.plastic_state = 0.0;
        pair.max_overlap = 0.0;
        pair.flags = 0u;
        pairs[p] = pair;
        return;
    }

    let n = dp / dist;
    let mat_i = materials[sphere_mat_id(pc_i.cell.w)];
    let mat_j = materials[sphere_mat_id(pc_j.cell.w)];
    let sv_i = vel[pair.i];
    let sv_j = vel[pair.j];

    let e_i = max(mat_i.youngs_mod * params.stiffness_scale, EPS);
    let e_j = max(mat_j.youngs_mod * params.stiffness_scale, EPS);
    let nu_i = mat_i.poisson;
    let nu_j = mat_j.poisson;
    let inv_e = (1.0 - nu_i * nu_i) / e_i + (1.0 - nu_j * nu_j) / e_j;
    let e_eff = 1.0 / max(inv_e, EPS);

    let g_i = e_i / max(2.0 * (1.0 + nu_i), 1e-6);
    let g_j = e_j / max(2.0 * (1.0 + nu_j), 1e-6);
    let inv_g = (2.0 - nu_i) / g_i + (2.0 - nu_j) / g_j;
    let g_eff = 1.0 / max(inv_g, EPS);

    let r_eff = (r_i * r_j) / max(r_i + r_j, EPS);
    let m_eff = 1.0 / max(sv_i.vel_invm.w + sv_j.vel_invm.w, EPS);
    let mu = min(mat_i.friction, mat_j.friction);
    let mu_r = min(mat_i.rolling_friction, mat_j.rolling_friction);
    let e_rest = clamp(min(mat_i.restitution, mat_j.restitution), 1e-4, 1.0);
    let ln_e = log(e_rest);
    let beta = -ln_e / sqrt(ln_e * ln_e + PI * PI);

    let sqrt_rd = sqrt(max(r_eff * delta, 0.0));
    let f_hertz = (4.0 / 3.0) * e_eff * sqrt_rd * delta;
    var f_el = f_hertz;
    var delta_p = pair.plastic_state;
    let delta_max = max(pair.max_overlap, delta);

    var sigma_y: f32 = 0.0;
    if (mat_i.yield_stress > 0.0 && mat_j.yield_stress > 0.0) {
        sigma_y = min(mat_i.yield_stress, mat_j.yield_stress);
    } else {
        sigma_y = max(mat_i.yield_stress, mat_j.yield_stress);
    }
    let p_ratio = max(mat_i.plastic_ratio, mat_j.plastic_ratio);

    let sigma_y_eff = sigma_y * params.stiffness_scale;
    if (sigma_y_eff > 0.0 && p_ratio > 0.0) {
        let ry = (PI * sigma_y_eff) / max(2.0 * e_eff, EPS);
        let delta_y = ry * ry * r_eff;
        if (delta_max > delta_y) {
            let f_y = (4.0 / 3.0) * e_eff * sqrt(max(r_eff * delta_y, 0.0)) * delta_y;
            let f_hertz_max = (4.0 / 3.0) * e_eff * sqrt(max(r_eff * delta_max, 0.0)) * delta_max;
            let f_max = min(f_hertz_max, f_y + PI * sigma_y_eff * r_eff * (delta_max - delta_y));
            let frac = clamp(p_ratio, 0.0, 0.99);
            delta_p = max(delta_p, frac * (delta_max - delta_y));
            if (delta >= delta_max - EPS) {
                f_el = f_max;
            } else if (delta > delta_p) {
                let span = max(delta_max - delta_p, EPS);
                let u = clamp((delta - delta_p) / span, 0.0, 1.0);
                f_el = f_max * u * sqrt(u);
            } else {
                f_el = 0.0;
            }
        }
    }

    let r_ci = -n * max(r_i - 0.5 * delta, 0.0);
    let r_cj = n * max(r_j - 0.5 * delta, 0.0);
    let v_rel = (sv_i.vel_invm.xyz + cross(sv_i.omega_invi.xyz, r_ci))
        - (sv_j.vel_invm.xyz + cross(sv_j.omega_invi.xyz, r_cj));
    let v_n = dot(v_rel, n);
    let s_n = 2.0 * e_eff * sqrt_rd;
    let c_n = 2.0 * SQRT_5_6 * beta * sqrt(max(s_n * m_eff, 0.0));
    let f_n = select(0.0, max(f_el - c_n * v_n, 0.0), f_el > 0.0);

    let v_t = v_rel - n * v_n;
    let k_t = 8.0 * g_eff * sqrt_rd;
    let c_t = 2.0 * SQRT_5_6 * beta * sqrt(max(k_t * m_eff, 0.0));
    var xi = vec3<f32>(pair.xi_x, pair.xi_y, pair.xi_z);
    xi = xi - n * dot(xi, n) + v_t * params.dt;

    var f_t = vec3<f32>(0.0);
    if (f_n > 0.0) {
        f_t = -k_t * xi - c_t * v_t;
        let f_t_mag = length(f_t);
        let f_t_max = mu * f_n;
        if (f_t_mag > f_t_max && f_t_mag > EPS) {
            f_t *= f_t_max / f_t_mag;
            if (k_t > EPS) {
                xi = -f_t / k_t;
            }
        }
    } else {
        xi = vec3<f32>(0.0);
    }

    let force_i = f_n * n + f_t;
    var tau_i = cross(r_ci, f_t);
    var tau_j = cross(r_cj, -f_t);

    if (mu_r > 0.0 && f_n > 0.0) {
        let omega_rel = sv_i.omega_invi.xyz - sv_j.omega_invi.xyz;
        let omega_roll = omega_rel - n * dot(omega_rel, n);
        let omega_mag = length(omega_roll);
        if (omega_mag > EPS) {
            let max_invi = max(sv_i.omega_invi.w, sv_j.omega_invi.w);
            let tau_cap = select(1e30, omega_mag / max(2.0 * max_invi * params.dt, EPS), max_invi > 0.0 && params.dt > 0.0);
            let tau_mag = min(mu_r * r_eff * f_n, tau_cap);
            let tau_roll = -tau_mag * (omega_roll / omega_mag);
            tau_i += tau_roll;
            tau_j -= tau_roll;
        }
    }

    let ov_ratio = delta / max(min(r_i, r_j), EPS);
    pair_scratch[p] = GpuPairScratch(
        vec4<f32>(force_i, ov_ratio),
        vec4<f32>(tau_i, 0.0),
        vec4<f32>(tau_j, 0.0),
    );
    pair.xi_x = xi.x;
    pair.xi_y = xi.y;
    pair.xi_z = xi.z;
    pair.plastic_state = delta_p;
    pair.max_overlap = delta_max;
    pair.flags = select(0u, 1u, f_n > 0.0);
    pairs[p] = pair;
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.n_spheres) {
        return;
    }
    let pc = pos_cell[s];
    if (!is_sphere_active(pc.cell.w)) {
        forces[s] = GpuSphereForce(vec4<f32>(0.0), vec4<f32>(0.0));
        return;
    }

    var total_f = vec3<f32>(0.0);
    var total_tau = vec3<f32>(0.0);
    var platen_f: f32 = 0.0;

    let start = csr_offsets[s];
    let end = csr_offsets[s + 1u];
    for (var k: u32 = start; k < end; k += 1u) {
        let entry = csr_entries[k];
        let sc = pair_scratch[entry.pair_idx];
        if (entry.sign >= 0) {
            total_f += sc.force_i.xyz;
            total_tau += sc.torque_i.xyz;
        } else {
            total_f -= sc.force_i.xyz;
            total_tau += sc.torque_j.xyz;
        }
    }

    let sv = vel[s];
    let inv_m = sv.vel_invm.w;
    if (inv_m > 0.0) {
        let mass = 1.0 / inv_m;
        total_f += params.gravity.xyz * mass;

        let pos = vec3<f32>(pc.cell.xyz) * params.h_p + pc.offset_r.xyz;
        let r = pc.offset_r.w;
        let v = sv.vel_invm.xyz;
        let w = sv.omega_invi.xyz;
        let inv_i = sv.omega_invi.w;
        let mat_s = materials[sphere_mat_id(pc.cell.w)];
        let zero_v = vec3<f32>(0.0);

        if (params.flags.x == 0u) {
            var wf = eval_wall_contact(r - pos.x, vec3<f32>(1.0, 0.0, 0.0), zero_v, r, v, w, mass, inv_i, mat_s);
            total_f += wf.force;
            total_tau += wf.torque;
            if (params.box_dims.x > 0.0) {
                wf = eval_wall_contact(pos.x + r - params.box_dims.x, vec3<f32>(-1.0, 0.0, 0.0), zero_v, r, v, w, mass, inv_i, mat_s);
                total_f += wf.force;
                total_tau += wf.torque;
            }
            if (params.flags.y == 0u) {
                wf = eval_wall_contact(r - pos.y, vec3<f32>(0.0, 1.0, 0.0), zero_v, r, v, w, mass, inv_i, mat_s);
                total_f += wf.force;
                total_tau += wf.torque;
                if (params.box_dims.y > 0.0) {
                    wf = eval_wall_contact(pos.y + r - params.box_dims.y, vec3<f32>(0.0, -1.0, 0.0), zero_v, r, v, w, mass, inv_i, mat_s);
                    total_f += wf.force;
                    total_tau += wf.torque;
                }
            }
        }

        if (params.flags.y == 0u) {
            var wf = eval_wall_contact(r - pos.z, vec3<f32>(0.0, 0.0, 1.0), zero_v, r, v, w, mass, inv_i, mat_s);
            total_f += wf.force;
            total_tau += wf.torque;

            if (params.flags.z == 1u) {
                wf = eval_wall_contact(pos.z + r - params.box_dims.w, vec3<f32>(0.0, 0.0, -1.0), params.platen_vel.xyz, r, v, w, mass, inv_i, mat_s);
                total_f += wf.force;
                total_tau += wf.torque;
                platen_f = max(-wf.force.z, 0.0);
            } else if (params.box_dims.z > 0.0) {
                wf = eval_wall_contact(pos.z + r - params.box_dims.z, vec3<f32>(0.0, 0.0, -1.0), zero_v, r, v, w, mass, inv_i, mat_s);
                total_f += wf.force;
                total_tau += wf.torque;
            }
        } else {
            // 2D mode: Y is the vertical axis (floor at y = 0, optional platen/ceiling at box_dims.w/y).
            var wf = eval_wall_contact(r - pos.y, vec3<f32>(0.0, 1.0, 0.0), zero_v, r, v, w, mass, inv_i, mat_s);
            total_f += wf.force;
            total_tau += wf.torque;

            if (params.flags.z == 1u) {
                wf = eval_wall_contact(pos.y + r - params.box_dims.w, vec3<f32>(0.0, -1.0, 0.0), params.platen_vel.xyz, r, v, w, mass, inv_i, mat_s);
                total_f += wf.force;
                total_tau += wf.torque;
                platen_f = max(-wf.force.y, 0.0);
            } else if (params.box_dims.y > 0.0) {
                wf = eval_wall_contact(pos.y + r - params.box_dims.y, vec3<f32>(0.0, -1.0, 0.0), zero_v, r, v, w, mass, inv_i, mat_s);
                total_f += wf.force;
                total_tau += wf.torque;
            }
        }
    }

    if (params.flags.y == 1u) {
        total_f.z = 0.0;
        total_tau.x = 0.0;
        total_tau.y = 0.0;
    }

    forces[s] = GpuSphereForce(vec4<f32>(total_f, platen_f), vec4<f32>(total_tau, 0.0));
}

@compute @workgroup_size(64)
fn correct(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= params.n_spheres) {
        return;
    }
    let pc = pos_cell[s];
    if (!is_sphere_active(pc.cell.w)) {
        return;
    }
    let sv = vel[s];
    let inv_m = sv.vel_invm.w;
    let inv_i = sv.omega_invi.w;
    if (inv_m <= 0.0) {
        return;
    }
    let sf = forces[s];
    let half_dt = 0.5 * params.dt;

    var v = sv.vel_invm.xyz + (sf.force.xyz * inv_m) * half_dt;
    var w = sv.omega_invi.xyz + (sf.torque.xyz * inv_i) * half_dt;
    if (params.flags.y == 1u) {
        v.z = 0.0;
        w.x = 0.0;
        w.y = 0.0;
    }
    vel[s].vel_invm = vec4<f32>(v, inv_m);
    vel[s].omega_invi = vec4<f32>(w, inv_i);
}

var<workgroup> wg_ke: array<f32, 64>;
var<workgroup> wg_max_ov: array<f32, 64>;
var<workgroup> wg_platen: array<f32, 64>;
var<workgroup> wg_active: array<u32, 64>;

@compute @workgroup_size(64)
fn reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    // Single workgroup: loops stride over all items. No early return (barrier uniformity).
    let tid = lid.x;
    var ke: f32 = 0.0;
    var max_ov: f32 = 0.0;
    var platen_f: f32 = 0.0;
    var active_cnt: u32 = 0u;

    for (var s: u32 = tid; s < params.n_spheres; s += 64u) {
        if (!is_sphere_active(pos_cell[s].cell.w)) {
            continue;
        }
        let sv = vel[s];
        if (sv.vel_invm.w > 0.0) {
            let mass = 1.0 / sv.vel_invm.w;
            ke += 0.5 * mass * dot(sv.vel_invm.xyz, sv.vel_invm.xyz);
        }
        if (sv.omega_invi.w > 0.0) {
            let inertia = 1.0 / sv.omega_invi.w;
            ke += 0.5 * inertia * dot(sv.omega_invi.xyz, sv.omega_invi.xyz);
        }
        platen_f += forces[s].force.w;
    }

    for (var p: u32 = tid; p < params.n_pairs; p += 64u) {
        if (pairs[p].flags != 0u) {
            active_cnt += 1u;
            max_ov = max(max_ov, pair_scratch[p].force_i.w);
        }
    }

    wg_ke[tid] = ke;
    wg_max_ov[tid] = max_ov;
    wg_platen[tid] = platen_f;
    wg_active[tid] = active_cnt;
    workgroupBarrier();

    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_ke[tid] += wg_ke[tid + stride];
            wg_max_ov[tid] = max(wg_max_ov[tid], wg_max_ov[tid + stride]);
            wg_platen[tid] += wg_platen[tid + stride];
            wg_active[tid] += wg_active[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        reduce_out.ke_total = wg_ke[0];
        reduce_out.max_overlap = wg_max_ov[0];
        reduce_out.platen_force = wg_platen[0];
        reduce_out.active_contacts = wg_active[0];
    }
}

// ---------------------------------------------------------------------------
// Tier-B bonded ductile clusters (Potyondy & Cundall 2004 + plastic hinge)
// ---------------------------------------------------------------------------

struct GpuBondState {
    i: u32,
    j: u32,
    intact: u32,
    breakable: u32,
    rest_length: f32,
    radius: f32,
    kn: f32,
    ks: f32,
    tensile_strength: f32,
    shear_strength: f32,
    yield_moment_stress: f32,
    damping_ratio: f32,
    force_n: f32,
    moment_t: f32,
    yielded: u32,
    pad0: u32,
    force_s: vec4<f32>,
    moment_b: vec4<f32>,
}

struct GpuBondScratch {
    force_i: vec4<f32>,
    torque_i: vec4<f32>,
    torque_j: vec4<f32>,
}

@group(1) @binding(0) var<storage, read_write> bonds: array<GpuBondState>;
@group(1) @binding(1) var<storage, read_write> bond_scratch: array<GpuBondScratch>;

@compute @workgroup_size(64)
fn bond_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.flags.w) {
        return;
    }

    let zero_scratch = GpuBondScratch(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    let b = bonds[idx];
    if (b.intact == 0u || b.i >= params.n_spheres || b.j >= params.n_spheres) {
        bond_scratch[idx] = zero_scratch;
        return;
    }

    let pi = pos_cell[b.i];
    let pj = pos_cell[b.j];
    if (!is_sphere_active(pi.cell.w) || !is_sphere_active(pj.cell.w)) {
        bond_scratch[idx] = zero_scratch;
        return;
    }

    let z_locked = params.flags.y != 0u;
    var r_ij = vec3<f32>(pj.cell.xyz - pi.cell.xyz) * params.h_p
        + (pj.offset_r.xyz - pi.offset_r.xyz);
    if (params.flags.x == 1u) {
        if (params.box_dims.x > 0.0) {
            r_ij.x -= round(r_ij.x / params.box_dims.x) * params.box_dims.x;
        }
        if (!z_locked && params.box_dims.y > 0.0) {
            r_ij.y -= round(r_ij.y / params.box_dims.y) * params.box_dims.y;
        }
    }
    if (z_locked) {
        r_ij.z = 0.0;
    }
    let dist = length(r_ij);
    let r_b = b.radius;
    if (dist <= EPS || r_b <= 1e-4) {
        bond_scratch[idx] = zero_scratch;
        return;
    }
    let n = r_ij / dist;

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
    let vi = vel[b.i];
    let vj = vel[b.j];
    var v_i = vi.vel_invm.xyz;
    var v_j = vj.vel_invm.xyz;
    var w_i = vi.omega_invi.xyz;
    var w_j = vj.omega_invi.xyz;
    if (z_locked) {
        v_i.z = 0.0;
        v_j.z = 0.0;
        w_i = vec3<f32>(0.0, 0.0, w_i.z);
        w_j = vec3<f32>(0.0, 0.0, w_j.z);
    }

    let v_rel = (v_j - v_i) - cross(half_d * (w_j + w_i), n);
    let v_n = dot(v_rel, n);
    let v_s = v_rel - v_n * n;
    let dw = w_j - w_i;
    let dw_t = dot(dw, n);
    let dw_b = dw - dw_t * n;

    let dt = params.dt;
    var fn_el = b.force_n + k_n_eff * (v_n * dt);

    let fs_old = b.force_s.xyz;
    var fs_el = (fs_old - dot(fs_old, n) * n) + k_s_eff * (v_s * dt);

    var mt_el = b.moment_t + k_t_eff * (dw_t * dt);
    let mb_old = b.moment_b.xyz;
    var mb_el = (mb_old - dot(mb_old, n) * n) + k_b_eff * (dw_b * dt);
    if (z_locked) {
        fs_el.z = 0.0;
        mt_el = 0.0;
        mb_el = vec3<f32>(0.0, 0.0, mb_el.z);
    }

    let sigma_y = b.yield_moment_stress * s_scale;
    var yielded_flag = b.yielded;
    if (sigma_y > 0.0) {
        let m_yield = sigma_y * i_bend / r_b;
        let mb_mag = length(mb_el);
        if (mb_mag > m_yield && mb_mag > EPS) {
            mb_el = mb_el * (m_yield / mb_mag);
            yielded_flag = 1u;
        }
        let t_yield = sigma_y * j_polar / r_b;
        if (abs(mt_el) > t_yield) {
            mt_el = sign(mt_el) * t_yield;
            yielded_flag = 1u;
        }
    }

    let sigma_t_max = b.tensile_strength * s_scale;
    let tau_s_max = b.shear_strength * s_scale;
    let sigma_max = fn_el / area + length(mb_el) * r_b / i_bend;
    let tau_max = length(fs_el) / area + abs(mt_el) * r_b / j_polar;
    if (b.breakable != 0u) {
        if ((sigma_t_max > 0.0 && sigma_max > sigma_t_max) || (tau_s_max > 0.0 && tau_max > tau_s_max)) {
            bonds[idx].intact = 0u;
            bonds[idx].force_n = 0.0;
            bonds[idx].moment_t = 0.0;
            bonds[idx].yielded = yielded_flag;
            bonds[idx].force_s = vec4<f32>(0.0);
            bonds[idx].moment_b = vec4<f32>(0.0);
            bond_scratch[idx] = zero_scratch;
            return;
        }
    } else {
        if (sigma_t_max > 0.0 && fn_el > sigma_t_max * area) {
            fn_el = sigma_t_max * area;
            yielded_flag = 1u;
        }
        let fs_cap = tau_s_max * area;
        let fs_m = length(fs_el);
        if (tau_s_max > 0.0 && fs_m > fs_cap && fs_m > EPS) {
            fs_el = fs_el * (fs_cap / fs_m);
            yielded_flag = 1u;
        }
    }

    bonds[idx].force_n = fn_el;
    bonds[idx].moment_t = mt_el;
    bonds[idx].yielded = yielded_flag;
    bonds[idx].force_s = vec4<f32>(fs_el, 0.0);
    bonds[idx].moment_b = vec4<f32>(mb_el, 0.0);

    let beta = max(b.damping_ratio, 0.0);
    let inv_m_sum = vi.vel_invm.w + vj.vel_invm.w;
    let m_eff = select(0.0, 1.0 / max(inv_m_sum, EPS), inv_m_sum > EPS);
    let cn = 2.0 * beta * sqrt(max(k_n_eff * m_eff, 0.0));
    let cs = 2.0 * beta * sqrt(max(k_s_eff * m_eff, 0.0));

    var f_i = (fn_el + cn * v_n) * n + (fs_el + cs * v_s);
    let m_i = mt_el * n + mb_el;
    var t_i = cross(half_d * n, f_i) + m_i;
    var t_j = cross(half_d * n, f_i) - m_i;
    if (z_locked) {
        f_i.z = 0.0;
        t_i = vec3<f32>(0.0, 0.0, t_i.z);
        t_j = vec3<f32>(0.0, 0.0, t_j.z);
    }

    bond_scratch[idx] = GpuBondScratch(
        vec4<f32>(f_i, 0.0),
        vec4<f32>(t_i, 0.0),
        vec4<f32>(t_j, 0.0),
    );
}
