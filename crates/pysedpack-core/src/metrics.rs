//! Macroscopic packing, stress and fabric metrics for pySedPack (Phase 1).
//!
//! All reductions run in `f64`, whatever storage precision `R` the `World`
//! uses. Each public `World`-based function is a thin wrapper. It gathers
//! per-contact data (force on i, branch vector i -> j) and passes it to a
//! pure-`f64` kernel (`love_weber_from_samples`, `fabric_from_branches`,
//! `packing_from_volumes`, `ductile_volume_from`). The unit tests call these
//! kernels directly with analytically known configurations.
//!
//! Sign convention: stress is POSITIVE IN COMPRESSION.
//!   branch      = pos_j - pos_i
//!   force_on_i  = contact force acting on particle i (under compression it
//!                 points from j toward i, i.e. along -branch)
//!   sigma_ab    = (1/V) * sum_c 0.5 * ((-f_i[a]) * l[b] + (-f_i[b]) * l[a])
//!
//! Integration notes (things this file relies on in `crate::state`):
//!   * `Real::to_f64(self) -> f64` for converting stored values.
//!   * `Lattice::h_p_f64` (the cell edge length in f64). Positions follow the
//!     cell-plus-offset scheme: x = cell * h_p + offset.
//!   * `ContainerShape::{Box { width, depth, height, .. }, Cylinder { radius, height, .. }}`.
//! Branch vectors are built from cell differences to keep precision. They do
//! NOT apply the minimum-image correction on periodic axes. If a periodic box
//! is used, pass periodic-corrected data through the kernels, or switch
//! `branch_vector_f64` to `Lattice::rel_vec`.

use crate::contact::PairForceOutput;
use crate::state::{ContainerShape, PairKey, Real, World};

/// Threshold below which a vertical stress is treated as zero (for K0).
pub const STRESS_EPS: f64 = 1e-12;

/// Lower clamp on confining stress in the inertial number.
pub const PRESSURE_EPS: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Result structs
// ---------------------------------------------------------------------------

/// Love-Weber averaged stress and its common invariants (compression positive).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StressMetrics {
    /// Symmetric Cauchy stress tensor, compression positive.
    pub stress_tensor: [[f64; 3]; 3],
    pub sigma_xx: f64,
    pub sigma_yy: f64,
    /// Vertical stress sigma_vv.
    pub sigma_zz: f64,
    /// Mean horizontal stress 0.5 * (sigma_xx + sigma_yy).
    pub sigma_hh: f64,
    /// Lateral earth-pressure coefficient sigma_hh / sigma_vv (0 if sigma_vv <= eps).
    pub k0: f64,
    /// Mean stress p = tr(sigma) / 3.
    pub mean_stress_p: f64,
    /// Deviatoric (von Mises) stress q = sqrt(3/2 s:s).
    pub deviatoric_q: f64,
}

impl StressMetrics {
    /// Build all derived invariants from a (symmetric) stress tensor.
    pub fn from_tensor(t: [[f64; 3]; 3]) -> Self {
        let sigma_xx = t[0][0];
        let sigma_yy = t[1][1];
        let sigma_zz = t[2][2];
        let sigma_hh = 0.5 * (sigma_xx + sigma_yy);
        let k0 = if sigma_zz > STRESS_EPS {
            sigma_hh / sigma_zz
        } else {
            0.0
        };
        let mean_stress_p = trace(&t) / 3.0;
        let deviatoric_q = (1.5 * deviator_norm_sq(&t)).sqrt();
        Self {
            stress_tensor: t,
            sigma_xx,
            sigma_yy,
            sigma_zz,
            sigma_hh,
            k0,
            mean_stress_p,
            deviatoric_q,
        }
    }
}

/// Contact fabric and coordination statistics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FabricMetrics {
    /// F_ij = (1/N_c) * sum_c n_i n_j over active, force-carrying contacts.
    pub fabric_tensor: [[f64; 3]; 3],
    /// sqrt(3/2 dev(F):dev(F)); 0 for an isotropic fabric, 1 for a single direction.
    pub anisotropy: f64,
    /// Z = 2 N_c / N_active.
    pub coordination_number: f64,
    /// Z_m = 2 N_c / N_(>=2 contacts) (rattlers excluded from the denominator).
    pub mechanical_coordination: f64,
    pub n_contacts: usize,
    /// Active particles with fewer than 2 force-carrying contacts.
    pub n_rattlers: usize,
}

/// Bulk volumetric metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PackingMetrics {
    /// phi = 1 - V_solid / V_total.
    pub porosity: f64,
    /// Intergranular volume = phi + V_ductile / V_total (equals phi with no ductile grains).
    pub igv: f64,
    pub solid_volume: f64,
    pub total_volume: f64,
    pub ductile_volume: f64,
}

// ---------------------------------------------------------------------------
// Small tensor / vector helpers
// ---------------------------------------------------------------------------

#[inline]
fn to3<R: Real>(v: [R; 3]) -> [f64; 3] {
    [v[0].to_f64(), v[1].to_f64(), v[2].to_f64()]
}

#[inline]
fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn trace(t: &[[f64; 3]; 3]) -> f64 {
    t[0][0] + t[1][1] + t[2][2]
}

/// s:s where s = t - tr(t)/3 * I.
fn deviator_norm_sq(t: &[[f64; 3]; 3]) -> f64 {
    let m = trace(t) / 3.0;
    let mut acc = 0.0;
    for a in 0..3 {
        for b in 0..3 {
            let s = t[a][b] - if a == b { m } else { 0.0 };
            acc += s * s;
        }
    }
    acc
}

#[inline]
fn sphere_volume(r: f64) -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * r * r * r
}

#[inline]
fn is_active<R: Real>(world: &World<R>, idx: usize) -> bool {
    idx < world.active.len() && world.active[idx] != 0
}

// ---------------------------------------------------------------------------
// World adapters
// ---------------------------------------------------------------------------

/// Branch vector l = pos_j - pos_i in f64, computed from integer cell
/// differences plus offset differences (precision preserving).
/// No minimum-image correction is applied (see module docs).
pub fn branch_vector_f64<R: Real>(world: &World<R>, i: usize, j: usize) -> [f64; 3] {
    let d = world.lattice.rel_vec(
        world.cell[i],
        world.offset[i],
        world.cell[j],
        world.offset[j],
        world.container.periodic_axes(),
    );
    to3(d)
}

/// Reference (total) volume of the container, capped by the platen if one is
/// present. Assumes the container floor is at z = 0.
pub fn reference_volume<R: Real>(world: &World<R>) -> f64 {
    let (area, height) = match &world.container {
        ContainerShape::Box {
            width,
            depth,
            height,
            ..
        } => (width.to_f64() * depth.to_f64(), height.to_f64()),
        ContainerShape::Cylinder { radius, height, .. } => {
            let r = radius.to_f64();
            (std::f64::consts::PI * r * r, height.to_f64())
        }
    };
    let h_eff = match world.platen_z {
        Some(pz) if pz.is_finite() && pz > 0.0 => height.min(pz),
        _ => height,
    };
    (area * h_eff).max(0.0)
}

// ---------------------------------------------------------------------------
// Pure f64 kernels
// ---------------------------------------------------------------------------

/// Love-Weber stress from per-contact samples (compression positive).
///
/// `forces_on_i[c]` is the contact force on particle i of contact c, and
/// `branches[c]` is pos_j - pos_i. Returns `StressMetrics::default()` for a
/// non-positive or non-finite volume.
pub fn love_weber_from_samples(
    forces_on_i: &[[f64; 3]],
    branches: &[[f64; 3]],
    volume: f64,
) -> StressMetrics {
    debug_assert_eq!(forces_on_i.len(), branches.len());
    if !(volume.is_finite() && volume > 0.0) {
        return StressMetrics::default();
    }
    let mut t = [[0.0f64; 3]; 3];
    for (f, l) in forces_on_i.iter().zip(branches.iter()) {
        // -f_i points along the branch under compression.
        let g = [-f[0], -f[1], -f[2]];
        for a in 0..3 {
            for b in 0..3 {
                t[a][b] += 0.5 * (g[a] * l[b] + g[b] * l[a]);
            }
        }
    }
    let inv_v = 1.0 / volume;
    for row in t.iter_mut() {
        for v in row.iter_mut() {
            *v *= inv_v;
        }
    }
    StressMetrics::from_tensor(t)
}

/// Fabric metrics from already filtered contacts (both particles active and
/// |f| > 0). `active[k]` marks active particles. `contacts[c] = (i, j)`.
/// `branches[c] = pos_j - pos_i`. Contacts with a zero-length branch are
/// ignored.
pub fn fabric_from_branches(
    active: &[bool],
    contacts: &[(usize, usize)],
    branches: &[[f64; 3]],
) -> FabricMetrics {
    debug_assert_eq!(contacts.len(), branches.len());
    let n = active.len();
    let mut counts = vec![0usize; n];
    let mut f = [[0.0f64; 3]; 3];
    let mut n_c = 0usize;

    for (&(i, j), l) in contacts.iter().zip(branches.iter()) {
        if i >= n || j >= n || !active[i] || !active[j] {
            continue;
        }
        let len = norm3(*l);
        if !(len.is_finite() && len > 0.0) {
            continue;
        }
        let nv = [l[0] / len, l[1] / len, l[2] / len];
        for a in 0..3 {
            for b in 0..3 {
                f[a][b] += nv[a] * nv[b];
            }
        }
        counts[i] += 1;
        counts[j] += 1;
        n_c += 1;
    }

    if n_c > 0 {
        let inv = 1.0 / n_c as f64;
        for row in f.iter_mut() {
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }

    let mut n_active = 0usize;
    let mut n_ge2 = 0usize;
    let mut n_rattlers = 0usize;
    for (k, &act) in active.iter().enumerate() {
        if !act {
            continue;
        }
        n_active += 1;
        if counts[k] >= 2 {
            n_ge2 += 1;
        } else {
            n_rattlers += 1;
        }
    }

    let anisotropy = if n_c > 0 {
        (1.5 * deviator_norm_sq(&f)).sqrt()
    } else {
        0.0
    };
    let coordination_number = if n_active > 0 {
        2.0 * n_c as f64 / n_active as f64
    } else {
        0.0
    };
    let mechanical_coordination = if n_ge2 > 0 {
        2.0 * n_c as f64 / n_ge2 as f64
    } else {
        0.0
    };

    FabricMetrics {
        fabric_tensor: f,
        anisotropy,
        coordination_number,
        mechanical_coordination,
        n_contacts: n_c,
        n_rattlers,
    }
}

/// Total volume of active spheres whose material id is in `ductile_ids`.
pub fn ductile_volume_from(
    radius: &[f64],
    mat_id: &[u16],
    active: &[bool],
    ductile_ids: &[u16],
) -> f64 {
    if ductile_ids.is_empty() {
        return 0.0;
    }
    radius
        .iter()
        .zip(mat_id.iter())
        .zip(active.iter())
        .filter(|((_, m), &a)| a && ductile_ids.contains(m))
        .map(|((&r, _), _)| sphere_volume(r))
        .sum()
}

/// Porosity and IGV from volumes. Returns zeros (but keeps the inputs) when
/// `total_volume` is non-positive or non-finite.
pub fn packing_from_volumes(
    solid_volume: f64,
    ductile_volume: f64,
    total_volume: f64,
) -> PackingMetrics {
    if !(total_volume.is_finite() && total_volume > 0.0) {
        return PackingMetrics {
            porosity: 0.0,
            igv: 0.0,
            solid_volume,
            total_volume,
            ductile_volume,
        };
    }
    let porosity = 1.0 - solid_volume / total_volume;
    let igv = porosity + ductile_volume / total_volume;
    PackingMetrics {
        porosity,
        igv,
        solid_volume,
        total_volume,
        ductile_volume,
    }
}

// ---------------------------------------------------------------------------
// Public World-based API
// ---------------------------------------------------------------------------

/// Love-Weber averaged stress over all pairs whose particles are both active.
/// `pairs[c]` and `pair_forces[c]` must describe the same contact.
/// Volume = `volume_override` if given, else `reference_volume(world)`.
pub fn compute_love_weber_stress<R: Real>(
    world: &World<R>,
    pairs: &[PairKey],
    pair_forces: &[PairForceOutput<R>],
    volume_override: Option<f64>,
) -> StressMetrics {
    debug_assert_eq!(pairs.len(), pair_forces.len());
    let n = world.radius.len();
    let mut forces = Vec::with_capacity(pairs.len());
    let mut branches = Vec::with_capacity(pairs.len());
    for (key, out) in pairs.iter().zip(pair_forces.iter()) {
        let (i, j) = (key.i as usize, key.j as usize);
        if i >= n || j >= n || !is_active(world, i) || !is_active(world, j) {
            continue;
        }
        forces.push(to3(out.force_on_i));
        branches.push(branch_vector_f64(world, i, j));
    }
    let volume = volume_override.unwrap_or_else(|| reference_volume(world));
    love_weber_from_samples(&forces, &branches, volume)
}

/// Fabric tensor, anisotropy and coordination over active contacts with |f| > 0.
pub fn compute_fabric_metrics<R: Real>(
    world: &World<R>,
    pairs: &[PairKey],
    pair_forces: &[PairForceOutput<R>],
) -> FabricMetrics {
    debug_assert_eq!(pairs.len(), pair_forces.len());
    let n = world.radius.len();
    let active: Vec<bool> = (0..n).map(|k| is_active(world, k)).collect();
    let mut contacts = Vec::with_capacity(pairs.len());
    let mut branches = Vec::with_capacity(pairs.len());
    for (key, out) in pairs.iter().zip(pair_forces.iter()) {
        let (i, j) = (key.i as usize, key.j as usize);
        if i >= n || j >= n || !active[i] || !active[j] {
            continue;
        }
        let f = to3(out.force_on_i);
        if !(norm3(f) > 0.0) {
            continue;
        }
        contacts.push((i, j));
        branches.push(branch_vector_f64(world, i, j));
    }
    fabric_from_branches(&active, &contacts, &branches)
}

/// Porosity, IGV and volumes. `ductile_mat_ids` lists the material ids treated
/// as ductile grains (e.g. lithic fragments, micas). Their volume counts toward IGV.
pub fn compute_packing_metrics<R: Real>(
    world: &World<R>,
    ductile_mat_ids: &[u16],
    volume_override: Option<f64>,
) -> PackingMetrics {
    let n = world.radius.len();
    let radius: Vec<f64> = world.radius.iter().map(|r| r.to_f64()).collect();
    let active: Vec<bool> = (0..n).map(|k| is_active(world, k)).collect();
    let ductile = ductile_volume_from(&radius, &world.mat_id, &active, ductile_mat_ids);
    let solid = world.solid_volume_f64();
    let total = volume_override.unwrap_or_else(|| reference_volume(world));
    packing_from_volumes(solid, ductile, total)
}

/// Inertial number I = |strain_rate| * d_mean * sqrt(rho / max(P, 1e-12)).
pub fn compute_inertial_number(
    strain_rate: f64,
    mean_diameter: f64,
    grain_density: f64,
    confining_stress: f64,
) -> f64 {
    let p = confining_stress.max(PRESSURE_EPS);
    strain_rate.abs() * mean_diameter * (grain_density / p).sqrt()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const TOL: f64 = 1e-12;

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    fn assert_tensor(t: &[[f64; 3]; 3], expect: &[[f64; 3]; 3], tol: f64) {
        for a in 0..3 {
            for b in 0..3 {
                assert!(
                    approx(t[a][b], expect[a][b], tol),
                    "t[{a}][{b}] = {} expected {}",
                    t[a][b],
                    expect[a][b]
                );
            }
        }
    }

    /// Two spheres stacked vertically: i at z = 0, j at z = d.
    /// Compressive force F: force_on_i = (0, 0, -F).
    #[test]
    fn column_two_spheres_compression() {
        let d = 1.0;
        let force = 2.0;
        let volume = 10.0;
        let forces = [[0.0, 0.0, -force]];
        let branches = [[0.0, 0.0, d]];

        let s = love_weber_from_samples(&forces, &branches, volume);
        let szz = force * d / volume; // 0.2
        assert!(s.sigma_zz > 0.0, "compression must be positive");
        assert!(approx(s.sigma_zz, szz, TOL));
        assert!(approx(s.sigma_xx, 0.0, TOL));
        assert!(approx(s.sigma_yy, 0.0, TOL));
        assert!(approx(s.sigma_hh, 0.0, TOL));
        assert!(approx(s.k0, 0.0, TOL));
        assert!(approx(s.mean_stress_p, szz / 3.0, TOL));
        // Uniaxial: q = |sigma_zz|.
        assert!(approx(s.deviatoric_q, szz, TOL));
        assert_tensor(
            &s.stress_tensor,
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, szz]],
            TOL,
        );

        let fab = fabric_from_branches(&[true, true], &[(0, 1)], &branches);
        assert_eq!(fab.n_contacts, 1);
        assert!(approx(fab.fabric_tensor[2][2], 1.0, TOL));
        assert!(approx(fab.fabric_tensor[0][0], 0.0, TOL));
        assert!(approx(fab.fabric_tensor[1][1], 0.0, TOL));
        assert!(approx(fab.coordination_number, 1.0, TOL));
        // Single direction -> maximal anisotropy of 1.
        assert!(approx(fab.anisotropy, 1.0, TOL));
        // Both spheres have one contact -> both rattlers, Z_m undefined -> 0.
        assert_eq!(fab.n_rattlers, 2);
        assert!(approx(fab.mechanical_coordination, 0.0, TOL));
    }

    #[test]
    fn tension_gives_negative_stress() {
        // Force on i points toward j (attractive) -> tensile -> negative.
        let s = love_weber_from_samples(&[[0.0, 0.0, 3.0]], &[[0.0, 0.0, 1.0]], 1.0);
        assert!(s.sigma_zz < 0.0);
        assert!(approx(s.sigma_zz, -3.0, TOL));
        assert!(approx(s.k0, 0.0, TOL));
    }

    #[test]
    fn stress_tensor_is_symmetric_with_tangential_force() {
        // -f = (1, 0, 2), l = (0, 0, 1): raw M[x][z] = 1, M[z][x] = 0 -> sym 0.5.
        let s = love_weber_from_samples(&[[-1.0, 0.0, -2.0]], &[[0.0, 0.0, 1.0]], 1.0);
        let t = s.stress_tensor;
        for a in 0..3 {
            for b in 0..3 {
                assert!(approx(t[a][b], t[b][a], TOL));
            }
        }
        assert!(approx(t[0][2], 0.5, TOL));
        assert!(approx(t[2][2], 2.0, TOL));
    }

    #[test]
    fn non_positive_volume_returns_default() {
        let s = love_weber_from_samples(&[[0.0, 0.0, -1.0]], &[[0.0, 0.0, 1.0]], 0.0);
        assert_eq!(s, StressMetrics::default());
    }

    /// Central particle 0 at origin, neighbours along +x, +y, +z with equal
    /// compressive force magnitude.
    #[test]
    fn isotropic_triad() {
        let f = 1.5;
        let d = 1.0;
        let volume = 4.0;
        let branches = [[d, 0.0, 0.0], [0.0, d, 0.0], [0.0, 0.0, d]];
        let forces = [[-f, 0.0, 0.0], [0.0, -f, 0.0], [0.0, 0.0, -f]];
        let contacts = [(0, 1), (0, 2), (0, 3)];
        let active = [true; 4];

        let fab = fabric_from_branches(&active, &contacts, &branches);
        let third = 1.0 / 3.0;
        assert_tensor(
            &fab.fabric_tensor,
            &[[third, 0.0, 0.0], [0.0, third, 0.0], [0.0, 0.0, third]],
            TOL,
        );
        assert!(fab.anisotropy.abs() < 1e-12);
        assert!(approx(trace(&fab.fabric_tensor), 1.0, TOL));
        assert_eq!(fab.n_contacts, 3);
        assert!(approx(fab.coordination_number, 2.0 * 3.0 / 4.0, TOL));
        assert_eq!(fab.n_rattlers, 3);
        assert!(approx(fab.mechanical_coordination, 6.0, TOL));

        let s = love_weber_from_samples(&forces, &branches, volume);
        let sig = f * d / volume;
        assert!(approx(s.sigma_xx, sig, TOL));
        assert!(approx(s.sigma_yy, sig, TOL));
        assert!(approx(s.sigma_zz, sig, TOL));
        assert!(approx(s.k0, 1.0, 1e-12));
        assert!(approx(s.mean_stress_p, sig, TOL));
        assert!(s.deviatoric_q.abs() < 1e-12);
    }

    #[test]
    fn fabric_skips_inactive_and_degenerate_contacts() {
        let active = [true, true, false];
        let contacts = [(0, 1), (0, 2), (1, 0)];
        let branches = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let fab = fabric_from_branches(&active, &contacts, &branches);
        assert_eq!(fab.n_contacts, 1);
        assert!(approx(fab.coordination_number, 1.0, TOL));
    }

    #[test]
    fn empty_fabric_is_zero() {
        let fab = fabric_from_branches(&[true, true], &[], &[]);
        assert_eq!(fab.n_contacts, 0);
        assert_eq!(fab.n_rattlers, 2);
        assert_eq!(fab.anisotropy, 0.0);
        assert_eq!(fab.coordination_number, 0.0);
        assert_eq!(fab.mechanical_coordination, 0.0);
    }

    #[test]
    fn igv_with_ductile_mask() {
        // Four spheres: mats 0, 1, 1, 2. Mat 1 is ductile. Sphere 3 is inactive.
        let radius = [0.5, 0.4, 0.3, 0.6];
        let mat_id = [0u16, 1, 1, 2];
        let active = [true, true, true, false];
        let ductile_ids = [1u16];

        let v_duct = ductile_volume_from(&radius, &mat_id, &active, &ductile_ids);
        let expect_duct = sphere_volume(0.4) + sphere_volume(0.3);
        assert!(approx(v_duct, expect_duct, TOL));

        let v_solid: f64 = radius
            .iter()
            .zip(active.iter())
            .filter(|(_, &a)| a)
            .map(|(&r, _)| sphere_volume(r))
            .sum();
        let v_total = 4.0;
        let pm = packing_from_volumes(v_solid, v_duct, v_total);
        let phi = 1.0 - v_solid / v_total;
        assert!(approx(pm.porosity, phi, TOL));
        assert!(approx(pm.igv, phi + v_duct / v_total, TOL));
        assert!(pm.igv > pm.porosity);
        assert!(approx(pm.solid_volume, v_solid, TOL));
        assert!(approx(pm.total_volume, v_total, TOL));
        assert!(approx(pm.ductile_volume, v_duct, TOL));

        // Simple closed-form check.
        let pm2 = packing_from_volumes(6.0, 1.5, 10.0);
        assert!(approx(pm2.porosity, 0.4, TOL));
        assert!(approx(pm2.igv, 0.55, TOL));
    }

    #[test]
    fn igv_equals_porosity_without_ductile() {
        let radius = [0.5, 0.4];
        let mat_id = [0u16, 1];
        let active = [true, true];
        let v_duct = ductile_volume_from(&radius, &mat_id, &active, &[]);
        assert_eq!(v_duct, 0.0);
        let pm = packing_from_volumes(1.0, v_duct, 3.0);
        assert!(approx(pm.igv, pm.porosity, TOL));
    }

    #[test]
    fn packing_guards_zero_volume() {
        let pm = packing_from_volumes(1.0, 0.5, 0.0);
        assert_eq!(pm.porosity, 0.0);
        assert_eq!(pm.igv, 0.0);
        assert_eq!(pm.solid_volume, 1.0);
    }

    #[test]
    fn inertial_number_formula() {
        let rate = 0.01;
        let d = 0.002;
        let rho = 2650.0;
        let p = 1.0e5;
        let i = compute_inertial_number(rate, d, rho, p);
        let expect = rate * d * (rho / p).sqrt();
        assert!(approx(i, expect, TOL));

        // Sign of strain rate is irrelevant.
        assert!(approx(compute_inertial_number(-rate, d, rho, p), expect, TOL));

        // Zero / negative pressure is clamped to 1e-12.
        let clamped = compute_inertial_number(rate, d, rho, 0.0);
        assert!(approx(clamped, rate * d * (rho / PRESSURE_EPS).sqrt(), TOL));
        assert!(clamped.is_finite());
        assert!(approx(
            compute_inertial_number(rate, d, rho, -5.0),
            clamped,
            TOL
        ));

        // Zero strain rate -> quasi-static limit.
        assert_eq!(compute_inertial_number(0.0, d, rho, p), 0.0);
    }

    #[test]
    fn stress_from_tensor_k0_threshold() {
        let t = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1e-13]];
        let s = StressMetrics::from_tensor(t);
        assert_eq!(s.k0, 0.0);
        assert!(approx(s.sigma_hh, 1.0, TOL));
    }
}
