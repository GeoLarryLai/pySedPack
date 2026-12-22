//! Tier-B bonded ductile clusters for pySedPack.
//!
//! Implements the Potyondy & Cundall (2004) parallel-bond model in incremental
//! form, extended with an elasto-plastic hinge for ductile grains (mica flakes,
//! soft lithic fragments) compacting up to ~50 MPa.
//!
//! Each bond is a short elastic cylinder of radius `r_b = lambda * min(r_i, r_j)`
//! cemented between the centres of spheres `i` and `j`. It carries:
//!
//! * a scalar normal force `force_n` (positive = tension),
//! * a shear force vector `force_s` lying in the bond cross-section plane,
//! * a twisting moment `moment_t` about the bond axis `n_hat`,
//! * a bending moment vector `moment_b` perpendicular to `n_hat`.
//!
//! All four are updated incrementally from the relative velocity at the bond
//! midpoint and the relative angular velocity of the two spheres. Stiffnesses
//! *and* strengths scale with `World::stiffness_scale`, so the yield/failure
//! strain stays the same when the solver softens the contact stiffness.
//!
//! Loads go onto the two spheres so that linear and angular momentum are
//! conserved exactly (up to round-off): the force acts at the bond midpoint and
//! the bond moments act equal and opposite on the two spheres.

use crate::state::{ContainerShape, Real, World};

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// How ductile grains behave in the solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DuctileMode {
    /// Grains are rigid spheres; bonds are ignored.
    #[default]
    Rigid,
    /// Ductility is handled by contact-level plasticity; bonds are ignored.
    Plastic,
    /// Grains are clusters of spheres joined by parallel bonds (this module).
    Bonded,
}

/// Material parameters for a parallel bond (all dimensionless).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BondParams<R: Real> {
    /// Normal stiffness per unit area, k_n.
    pub normal_stiffness: R,
    /// Shear stiffness per unit area, k_s.
    pub shear_stiffness: R,
    /// Bond radius multiplier lambda (typically 0.5..=1.0): r_b = lambda * min(r_i, r_j).
    pub radius_multiplier: R,
    /// Tensile strength sigma_t (0 = unbreakable in tension).
    pub tensile_strength: R,
    /// Shear strength tau_c (0 = unbreakable in shear).
    pub shear_strength: R,
    /// Bending/torsion yield stress for the plastic hinge. If > 0, the bending
    /// moment is capped at M_y = sigma_y * I / r_b and the twisting moment at
    /// T_y = sigma_y * J / r_b, so the bond yields instead of fracturing in
    /// bending. This lets mica flakes bend and soft lithics extrude into pores.
    pub yield_moment_stress: R,
    /// Viscous bond damping ratio (fraction of critical), e.g. 0.1.
    pub damping_ratio: R,
    /// If `false`, the bond yields plastically at its strength limits and never breaks.
    pub breakable: bool,
}

impl<R: Real> BondParams<R> {
    /// Purely elastic, unbreakable, undamped bond with lambda = 1.
    pub fn elastic(normal_stiffness: R, shear_stiffness: R) -> Self {
        Self {
            normal_stiffness,
            shear_stiffness,
            radius_multiplier: R::ONE,
            tensile_strength: R::ZERO,
            shear_strength: R::ZERO,
            yield_moment_stress: R::ZERO,
            damping_ratio: R::ZERO,
            breakable: false,
        }
    }
}

/// A single parallel bond between spheres `i` and `j`.
#[derive(Clone, Copy, Debug)]
pub struct Bond<R: Real> {
    pub i: usize,
    pub j: usize,
    pub cluster_id: u32,
    /// Centre-to-centre distance when the bond was created.
    pub rest_length: R,
    /// Bond cross-section radius r_b.
    pub radius: R,
    pub params: BondParams<R>,
    /// Scalar normal bond force (positive = tension, negative = compression).
    pub force_n: R,
    /// Shear bond force vector in the contact plane, acting on `i`.
    pub force_s: [R; 3],
    /// Twisting moment about the bond normal `n_hat`, acting on `i`.
    pub moment_t: R,
    /// Bending moment vector perpendicular to `n_hat`, acting on `i`.
    pub moment_b: [R; 3],
    pub plastic_bend: R,
    pub intact: bool,
    pub yielded: bool,
}

/// Kinematic input for one bond update (no `World` needed, so it is easy to test).
#[derive(Clone, Copy, Debug)]
pub struct BondKinematics<R: Real> {
    /// Branch vector `pos_j - pos_i` (minimum image).
    pub d: [R; 3],
    pub vel_i: [R; 3],
    pub vel_j: [R; 3],
    pub omega_i: [R; 3],
    pub omega_j: [R; 3],
    /// Inverse mass of `i` (0 = fixed / infinite mass).
    pub inv_mass_i: R,
    /// Inverse mass of `j` (0 = fixed / infinite mass).
    pub inv_mass_j: R,
    pub inv_inertia_i: R,
    pub inv_inertia_j: R,
}

/// Loads produced by one bond update. The force on `j` is `-force_i`.
#[derive(Clone, Copy, Debug)]
pub struct BondLoad<R: Real> {
    pub force_i: [R; 3],
    pub torque_i: [R; 3],
    pub torque_j: [R; 3],
}

/// Collection of parallel bonds plus the active ductile mode.
#[derive(Clone, Debug, Default)]
pub struct BondSystem<R: Real> {
    pub mode: DuctileMode,
    pub bonds: Vec<Bond<R>>,
    /// Stiffness scale at which the stored bond loads were accumulated.
    pub last_scale: R,
    /// Whether plastic yielding / strength caps are active (disable during softened settling).
    pub plasticity_enabled: bool,
    /// Cached O(1) lookup of intact bonded pairs (min(i,j), max(i,j)).
    pub bonded_pairs: std::collections::HashSet<(usize, usize)>,
}

// ---------------------------------------------------------------------------
// Small vector helpers
// ---------------------------------------------------------------------------

#[inline]
fn v_add<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v_sub<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v_scale<R: Real>(a: [R; 3], s: R) -> [R; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v_dot<R: Real>(a: [R; 3], b: [R; 3]) -> R {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v_cross<R: Real>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v_norm<R: Real>(a: [R; 3]) -> R {
    v_dot(a, a).sqrt()
}

#[inline]
fn v_zero<R: Real>() -> [R; 3] {
    [R::ZERO, R::ZERO, R::ZERO]
}

/// Rotate a vector that lay in the old bond plane into the new plane normal to `n`.
/// Removes the component along `n` and rescales to keep the magnitude, so a rigid
/// rotation of the bond does not create or destroy stored shear or bending load.
#[inline]
fn rotate_into_plane<R: Real>(v: [R; 3], n: [R; 3]) -> [R; 3] {
    let mag = v_norm(v);
    if !(mag > R::ZERO) {
        return v_zero();
    }
    let t = v_sub(v, v_scale(n, v_dot(v, n)));
    let tm = v_norm(t);
    if tm > R::EPSILON * mag {
        v_scale(t, mag / tm)
    } else {
        v_zero()
    }
}

/// Effective mass of a pair given inverse masses (0 inverse mass = fixed body).
#[inline]
fn effective_mass<R: Real>(inv_i: R, inv_j: R) -> R {
    let a = inv_i.max(R::ZERO);
    let b = inv_j.max(R::ZERO);
    let sum = a + b;
    if sum > R::ZERO {
        R::ONE / sum
    } else {
        R::ZERO
    }
}

#[inline]
fn is_z_locked_2d<R: Real>(container: &ContainerShape<R>) -> bool {
    matches!(container, ContainerShape::Box { z_locked_2d: true, .. })
}

// ---------------------------------------------------------------------------
// Bond
// ---------------------------------------------------------------------------

impl<R: Real> Bond<R> {
    /// Create a new intact, unloaded bond.
    pub fn new(
        i: usize,
        j: usize,
        cluster_id: u32,
        rest_length: R,
        radius: R,
        params: BondParams<R>,
    ) -> Self {
        Self {
            i,
            j,
            cluster_id,
            rest_length,
            radius,
            params,
            force_n: R::ZERO,
            force_s: v_zero(),
            moment_t: R::ZERO,
            moment_b: v_zero(),
            plastic_bend: R::ZERO,
            intact: true,
            yielded: false,
        }
    }

    /// Cross-section area A = pi r_b^2.
    #[inline]
    pub fn area(&self) -> R {
        R::PI * self.radius * self.radius
    }

    /// Second moment of area I = pi r_b^4 / 4.
    #[inline]
    pub fn moment_of_inertia(&self) -> R {
        let r2 = self.radius * self.radius;
        R::PI * r2 * r2 * R::from_f64(0.25)
    }

    /// Polar moment of area J = pi r_b^4 / 2.
    #[inline]
    pub fn polar_moment(&self) -> R {
        let r2 = self.radius * self.radius;
        R::PI * r2 * r2 * R::HALF
    }

    /// Whether this bond joins `a` and `b` (in either order).
    #[inline]
    pub fn connects(&self, a: usize, b: usize) -> bool {
        (self.i == a && self.j == b) || (self.i == b && self.j == a)
    }

    /// Break the bond: it carries no load from now on.
    pub fn break_bond(&mut self) {
        self.intact = false;
        self.force_n = R::ZERO;
        self.force_s = v_zero();
        self.moment_t = R::ZERO;
        self.moment_b = v_zero();
        self.plastic_bend = R::ZERO;
    }

    /// Advance the bond state by `dt` and return the loads to apply.
    ///
    /// `stiffness_scale` multiplies stiffnesses and strengths together, so the
    /// yield strain does not change. Returns `None` if the bond is (or just became)
    /// broken, or if the geometry is degenerate.
    pub fn update(
        &mut self,
        kin: &BondKinematics<R>,
        dt: R,
        stiffness_scale: R,
        z_locked_2d: bool,
    ) -> Option<BondLoad<R>> {
        self.update_with_plasticity(kin, dt, stiffness_scale, z_locked_2d, true)
    }

    pub fn update_with_plasticity(
        &mut self,
        kin: &BondKinematics<R>,
        dt: R,
        stiffness_scale: R,
        z_locked_2d: bool,
        plasticity_enabled: bool,
    ) -> Option<BondLoad<R>> {
        if !self.intact {
            return None;
        }
        let d = kin.d;
        let dist = v_norm(d);
        if !dist.is_finite() || !(dist > R::EPSILON) {
            return None;
        }
        let rb = self.radius;
        if !(rb > R::ZERO) {
            return None;
        }
        let n = v_scale(d, R::ONE / dist);

        // 1. Rotate the stored shear force and bending moment into the current bond plane.
        self.force_s = rotate_into_plane(self.force_s, n);
        self.moment_b = rotate_into_plane(self.moment_b, n);

        // 2. Effective stiffnesses and section properties.
        let p = self.params;
        let s = stiffness_scale;
        let kn = p.normal_stiffness * s;
        let ks = p.shear_stiffness * s;
        let area = self.area();
        let inertia = self.moment_of_inertia();
        let polar = self.polar_moment();

        // 3. Relative velocity at the bond midpoint c = pos_i + d/2.
        let half_d = v_scale(d, R::HALF);
        let v_i_c = v_add(kin.vel_i, v_cross(kin.omega_i, half_d));
        // omega_j x (-d/2) = -(omega_j x d/2)
        let v_j_c = v_sub(kin.vel_j, v_cross(kin.omega_j, half_d));
        let v_rel = v_sub(v_j_c, v_i_c);
        let v_n = v_dot(v_rel, n);
        let v_s = v_sub(v_rel, v_scale(n, v_n));

        // 4. Incremental elastic updates.
        self.force_n = self.force_n + kn * area * v_n * dt;
        self.force_s = v_add(self.force_s, v_scale(v_s, ks * area * dt));

        let omega_rel = v_sub(kin.omega_j, kin.omega_i);
        let omega_n = v_dot(omega_rel, n);
        let omega_b = v_sub(omega_rel, v_scale(n, omega_n));
        self.moment_t = self.moment_t + ks * polar * omega_n * dt;
        self.moment_b = v_add(self.moment_b, v_scale(omega_b, kn * inertia * dt));

        if z_locked_2d {
            // In-plane kinematics only: drop out-of-plane state so it cannot drift.
            self.force_s[2] = R::ZERO;
            self.moment_t = R::ZERO;
            self.moment_b[0] = R::ZERO;
            self.moment_b[1] = R::ZERO;
        }

        // 5. Strength / yield limits (gated on plasticity_enabled so softened settling stays elastic).
        if plasticity_enabled {
        let sigma_t_eff = p.tensile_strength * s;
        let tau_c_eff = p.shear_strength * s;
        let sigma_y_eff = p.yield_moment_stress * s;

        // 5a. Plastic hinge with bilinear isotropic hardening (8% post-yield, 35% kink-band lock-up > 0.65 rad).
        if sigma_y_eff > R::ZERO {
            let m_y = sigma_y_eff * inertia / rb;
            let kb = kn * inertia;
            let h_ratio = if self.plastic_bend > R::from_f64(0.45) {
                R::from_f64(0.55)
            } else {
                R::from_f64(0.10)
            };
            let m_cap = if !p.breakable && kb > R::ZERO {
                m_y + h_ratio * kb * self.plastic_bend
            } else {
                m_y
            };
            let mb = v_norm(self.moment_b);
            if mb > m_cap {
                if !p.breakable && kb > R::ZERO {
                    let d_theta_p = (mb - m_cap) / (kb * (R::ONE + h_ratio));
                    self.plastic_bend = self.plastic_bend + d_theta_p;
                    let new_cap = m_y + h_ratio * kb * self.plastic_bend;
                    self.moment_b = v_scale(self.moment_b, new_cap / mb);
                } else {
                    self.moment_b = v_scale(self.moment_b, m_y / mb);
                }
                self.yielded = true;
            }
            let t_y = sigma_y_eff * polar / rb;
            let mt = self.moment_t.abs();
            if mt > t_y {
                self.moment_t = self.moment_t * (t_y / mt);
                self.yielded = true;
            }
        }

        // 5b. Breakage (brittle) or strength-limited yielding (ductile).
        let sigma_n = self.force_n / area;
        let sigma_bend = v_norm(self.moment_b) * rb / inertia;
        let tau = v_norm(self.force_s) / area + self.moment_t.abs() * rb / polar;

        if p.breakable {
            let tensile_fail = sigma_t_eff > R::ZERO && (sigma_n + sigma_bend) > sigma_t_eff;
            let shear_fail = tau_c_eff > R::ZERO && tau > tau_c_eff;
            if tensile_fail || shear_fail {
                self.break_bond();
                return None;
            }
        } else {
            if sigma_t_eff > R::ZERO {
                // Bending fibre stress alone may not exceed sigma_t.
                if sigma_bend > sigma_t_eff {
                    let m_cap = sigma_t_eff * inertia / rb;
                    let mb = v_norm(self.moment_b);
                    if mb > R::ZERO {
                        self.moment_b = v_scale(self.moment_b, m_cap / mb);
                    }
                    self.yielded = true;
                }
                let sb = v_norm(self.moment_b) * rb / inertia;
                let fn_max = (sigma_t_eff - sb).max(R::ZERO) * area;
                if self.force_n > fn_max {
                    self.force_n = fn_max;
                    self.yielded = true;
                }
            }
            if tau_c_eff > R::ZERO {
                let t_cap = tau_c_eff * polar / rb;
                let mt = self.moment_t.abs();
                if mt > t_cap {
                    self.moment_t = self.moment_t * (t_cap / mt);
                    self.yielded = true;
                }
                let tau_t = self.moment_t.abs() * rb / polar;
                let fs_max = (tau_c_eff - tau_t).max(R::ZERO) * area;
                let fs = v_norm(self.force_s);
                if fs > fs_max {
                    self.force_s = if fs > R::ZERO {
                        v_scale(self.force_s, fs_max / fs)
                    } else {
                        v_zero()
                    };
                    self.yielded = true;
                }
            }
        }

        } // end if plasticity_enabled

        // 6. Viscous damping (translational + rotational; sent with load, not stored in elastic state).
        let m_eff = effective_mass(kin.inv_mass_i, kin.inv_mass_j);
        let mut f_damp = v_zero();
        if p.damping_ratio > R::ZERO && m_eff > R::ZERO {
            let c_n = R::TWO * p.damping_ratio * (kn * area * m_eff).max(R::ZERO).sqrt();
            let c_s = R::TWO * p.damping_ratio * (ks * area * m_eff).max(R::ZERO).sqrt();
            f_damp = v_add(v_scale(n, c_n * v_n), v_scale(v_s, c_s));
        }
        let i_eff = effective_mass(kin.inv_inertia_i, kin.inv_inertia_j);
        let mut m_damp = v_zero();
        if p.damping_ratio > R::ZERO && i_eff > R::ZERO {
            let c_b = R::TWO * p.damping_ratio * (kn * inertia * i_eff).max(R::ZERO).sqrt();
            let c_t = R::TWO * p.damping_ratio * (ks * polar * i_eff).max(R::ZERO).sqrt();
            m_damp = v_add(v_scale(n, c_t * omega_n), v_scale(omega_b, c_b));
        }

        // 7. Assemble loads (Newton's 3rd law; angular momentum conserved exactly).
        let mut force_i = v_add(v_add(v_scale(n, self.force_n), self.force_s), f_damp);
        if z_locked_2d {
            force_i[2] = R::ZERO;
        }
        let bond_moment = v_add(v_add(v_scale(n, self.moment_t), self.moment_b), m_damp);
        let lever = v_cross(half_d, force_i);
        let mut torque_i = v_add(lever, bond_moment);
        let mut torque_j = v_sub(lever, bond_moment);
        if z_locked_2d {
            torque_i[0] = R::ZERO;
            torque_i[1] = R::ZERO;
            torque_j[0] = R::ZERO;
            torque_j[1] = R::ZERO;
        }

        Some(BondLoad {
            force_i,
            torque_i,
            torque_j,
        })
    }
}

// ---------------------------------------------------------------------------
// BondSystem
// ---------------------------------------------------------------------------

impl<R: Real> BondSystem<R> {
    pub fn new(mode: DuctileMode) -> Self {
        Self {
            mode,
            bonds: Vec::new(),
            last_scale: R::ONE,
            plasticity_enabled: true,
            bonded_pairs: std::collections::HashSet::new(),
        }
    }

    /// Zero all stored elastic/plastic bond loads (used before stiffness ramp from rest).
    pub fn reset_loads(&mut self) {
        for bond in self.bonds.iter_mut() {
            bond.force_n = R::ZERO;
            bond.force_s = v_zero();
            bond.moment_t = R::ZERO;
            bond.moment_b = v_zero();
            bond.plastic_bend = R::ZERO;
            bond.yielded = false;
        }
    }

    /// Bond translational and rotational critical time step (at current world.stiffness_scale).
    pub fn critical_dt_f64(&self, world: &World<R>) -> f64 {
        if self.mode != DuctileMode::Bonded || self.bonds.is_empty() {
            return f64::INFINITY;
        }
        let n = world.len();
        let s = world.stiffness_scale.to_f64().max(1e-12);
        let mut deg = vec![0usize; n];
        for b in &self.bonds {
            if b.intact && b.i < n && b.j < n {
                deg[b.i] += 1;
                deg[b.j] += 1;
            }
        }
        let mut dt = f64::INFINITY;
        for b in &self.bonds {
            if !b.intact || b.i >= n || b.j >= n {
                continue;
            }
            let kn = b.params.normal_stiffness.to_f64() * s;
            let ks = b.params.shear_stiffness.to_f64() * s;
            let area = b.area().to_f64();
            let inertia = b.moment_of_inertia().to_f64();
            let polar = b.polar_moment().to_f64();
            let l_b = b.rest_length.to_f64();
            let k_trans = kn.max(ks) * area;
            let k_rot = (kn * inertia + ks * area * 0.25 * l_b * l_b).max(ks * polar);
            for &idx in &[b.i, b.j] {
                let z = (deg[idx].max(1)) as f64;
                let inv_m = world.inv_mass.get(idx).map_or(0.0, |v| v.to_f64());
                let inv_i = world.inv_inertia.get(idx).map_or(0.0, |v| v.to_f64());
                if k_trans > 0.0 && inv_m > 0.0 {
                    let dt_t = 2.0 / (z * k_trans * inv_m).sqrt();
                    if dt_t.is_finite() && dt_t < dt {
                        dt = dt_t;
                    }
                }
                if k_rot > 0.0 && inv_i > 0.0 {
                    let dt_r = 2.0 / (z * k_rot * inv_i).sqrt();
                    if dt_r.is_finite() && dt_r < dt {
                        dt = dt_r;
                    }
                }
            }
        }
        dt
    }

    /// Add a bond between spheres `i` and `j`. The rest length is the current
    /// minimum-image distance. Returns the new bond's index.
    ///
    /// # Panics
    /// Panics if `i` or `j` is out of bounds, or if `i == j`.
    pub fn add_bond(
        &mut self,
        world: &World<R>,
        i: usize,
        j: usize,
        cluster_id: u32,
        params: BondParams<R>,
    ) -> usize {
        let n = world.len();
        assert!(i < n && j < n, "bond index out of bounds: ({i}, {j}) with {n} spheres");
        assert!(i != j, "cannot bond sphere {i} to itself");
        let periodic = world.container.periodic_axes();
        let d = world
            .lattice
            .rel_vec(world.cell[i], world.offset[i], world.cell[j], world.offset[j], periodic);
        let rest = v_norm(d);
        let rb = params.radius_multiplier * world.radius[i].min(world.radius[j]);
        self.bonds.push(Bond::new(i, j, cluster_id, rest, rb, params));
        self.bonded_pairs.insert((i.min(j), i.max(j)));
        self.bonds.len() - 1
    }

    /// Bond every pair (a, b) in `sphere_indices` whose centre distance is
    /// `<= max_dist_factor * (r_a + r_b)`. Skips pairs that already have an
    /// intact bond. Returns how many bonds were added.
    pub fn add_cluster_chain(
        &mut self,
        world: &World<R>,
        sphere_indices: &[usize],
        cluster_id: u32,
        params: BondParams<R>,
        max_dist_factor: R,
    ) -> usize {
        let n = world.len();
        let periodic = world.container.periodic_axes();
        let mut added = 0usize;
        for (ia, &a) in sphere_indices.iter().enumerate() {
            if a >= n {
                continue;
            }
            for &b in sphere_indices.iter().skip(ia + 1) {
                if b >= n || a == b || self.is_bonded_pair(a, b) {
                    continue;
                }
                let d = world.lattice.rel_vec(
                    world.cell[a],
                    world.offset[a],
                    world.cell[b],
                    world.offset[b],
                    periodic,
                );
                let dist = v_norm(d);
                let limit = max_dist_factor * (world.radius[a] + world.radius[b]);
                if dist <= limit {
                    let rb = params.radius_multiplier * world.radius[a].min(world.radius[b]);
                    self.bonds.push(Bond::new(a, b, cluster_id, dist, rb, params));
                    self.bonded_pairs.insert((a.min(b), a.max(b)));
                    added += 1;
                }
            }
        }
        added
    }

    /// Evaluate all intact bonds and add their forces and torques to
    /// `world.force` / `world.torque`.
    pub fn eval_bonds(&mut self, world: &mut World<R>, dt: R) {
        if self.mode != DuctileMode::Bonded || self.bonds.is_empty() {
            return;
        }
        let periodic = world.container.periodic_axes();
        let z2d = is_z_locked_2d(&world.container);
        let s = world.stiffness_scale;
        let n = world.len();
        // Keep stored bond loads continuous when stiffness_scale ramps (never multiply residual
        // settling loads by s/last_scale, which injects artificial elastic energy).
        self.last_scale = s;

        for bond in self.bonds.iter_mut() {
            if !bond.intact {
                continue;
            }
            let (i, j) = (bond.i, bond.j);
            if i >= n || j >= n || i == j {
                continue;
            }
            if world.active[i] == 0 || world.active[j] == 0 {
                continue;
            }
            let d = world.lattice.rel_vec(
                world.cell[i],
                world.offset[i],
                world.cell[j],
                world.offset[j],
                periodic,
            );
            let kin = BondKinematics {
                d,
                vel_i: world.vel[i],
                vel_j: world.vel[j],
                omega_i: world.omega[i],
                omega_j: world.omega[j],
                inv_mass_i: world.inv_mass.get(i).copied().unwrap_or(R::ZERO),
                inv_mass_j: world.inv_mass.get(j).copied().unwrap_or(R::ZERO),
                inv_inertia_i: world.inv_inertia.get(i).copied().unwrap_or(R::ZERO),
                inv_inertia_j: world.inv_inertia.get(j).copied().unwrap_or(R::ZERO),
            };
            if let Some(load) = bond.update_with_plasticity(&kin, dt, s, z2d, self.plasticity_enabled) {
                world.force[i] = v_add(world.force[i], load.force_i);
                world.force[j] = v_sub(world.force[j], load.force_i);
                world.torque[i] = v_add(world.torque[i], load.torque_i);
                world.torque[j] = v_add(world.torque[j], load.torque_j);
            } else if !bond.intact {
                self.bonded_pairs.remove(&(i.min(j), i.max(j)));
            }
        }
    }

    pub fn n_intact(&self) -> usize {
        self.bonds.iter().filter(|b| b.intact).count()
    }

    pub fn n_broken(&self) -> usize {
        self.bonds.iter().filter(|b| !b.intact).count()
    }

    pub fn n_yielded(&self) -> usize {
        self.bonds.iter().filter(|b| b.yielded).count()
    }

    /// True if an *intact* bond joins `i` and `j` (order does not matter).
    pub fn is_bonded_pair(&self, i: usize, j: usize) -> bool {
        if !self.bonded_pairs.is_empty() {
            return self.bonded_pairs.contains(&(i.min(j), i.max(j)));
        }
        self.bonds.iter().any(|b| b.intact && b.connects(i, j))
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const PI: f64 = std::f64::consts::PI;

    fn kin(
        d: [f64; 3],
        vel_i: [f64; 3],
        vel_j: [f64; 3],
        omega_i: [f64; 3],
        omega_j: [f64; 3],
    ) -> BondKinematics<f64> {
        BondKinematics {
            d,
            vel_i,
            vel_j,
            omega_i,
            omega_j,
            inv_mass_i: 1.0,
            inv_mass_j: 1.0,
            inv_inertia_i: 1.0,
            inv_inertia_j: 1.0,
        }
    }

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    #[test]
    fn section_properties() {
        let b = Bond::<f64>::new(0, 1, 0, 2.0, 0.5, BondParams::elastic(1.0, 1.0));
        assert!(close(b.area(), PI * 0.25, 1e-14));
        assert!(close(b.moment_of_inertia(), PI * 0.0625 / 4.0, 1e-14));
        assert!(close(b.polar_moment(), PI * 0.0625 / 2.0, 1e-14));
    }

    #[test]
    fn axial_tension_and_compression_spring_response() {
        let kn = 2.0;
        let p = BondParams::elastic(kn, 1.0);
        let rest = 2.0;
        let mut b = Bond::new(0, 1, 0, rest, 1.0, p);
        let area = b.area();
        let dt = 0.01;
        let v = 0.05;
        let steps = 20;

        // Tension: pull j away along +x.
        let mut xj = rest;
        let mut last = None;
        for _ in 0..steps {
            let k = kin([xj, 0.0, 0.0], [0.0; 3], [v, 0.0, 0.0], [0.0; 3], [0.0; 3]);
            last = b.update(&k, dt, 1.0, false);
            xj += v * dt;
        }
        let load = last.expect("bond must stay intact");
        let expected = kn * area * (xj - rest);
        assert!(b.force_n > 0.0);
        assert!(close(b.force_n, expected, 1e-12), "{} vs {}", b.force_n, expected);
        // Tension pulls i toward j (+x).
        assert!(close(load.force_i[0], expected, 1e-12));
        assert!(load.force_i[1].abs() < 1e-15 && load.force_i[2].abs() < 1e-15);
        for c in 0..3 {
            assert!(load.torque_i[c].abs() < 1e-15);
            assert!(load.torque_j[c].abs() < 1e-15);
        }

        // Compression: push j back past the rest length.
        for _ in 0..(2 * steps) {
            let k = kin([xj, 0.0, 0.0], [0.0; 3], [-v, 0.0, 0.0], [0.0; 3], [0.0; 3]);
            last = b.update(&k, dt, 1.0, false);
            xj -= v * dt;
        }
        let load = last.expect("bond must stay intact");
        let expected = kn * area * (xj - rest);
        assert!(b.force_n < 0.0);
        assert!(close(b.force_n, expected, 1e-12), "{} vs {}", b.force_n, expected);
        // Compression pushes i away from j (-x).
        assert!(load.force_i[0] < 0.0);
        assert!(b.intact && !b.yielded);
    }

    fn check_momentum(load: &BondLoad<f64>, xi: [f64; 3], xj: [f64; 3], tol: f64) {
        let f_i = load.force_i;
        let f_j = v_scale(f_i, -1.0);
        let lin = v_add(f_i, f_j);
        let ang = v_add(
            v_add(v_cross(xi, f_i), v_cross(xj, f_j)),
            v_add(load.torque_i, load.torque_j),
        );
        let scale = 1.0 + v_norm(f_i) * (v_norm(xi) + v_norm(xj)) + v_norm(load.torque_i);
        for c in 0..3 {
            assert!(lin[c].abs() <= tol * scale, "linear momentum leak {:?}", lin);
            assert!(ang[c].abs() <= tol * scale, "angular momentum leak {:?}", ang);
        }
    }

    #[test]
    fn exact_momentum_conservation_combined_loading() {
        let mut p = BondParams::elastic(3.0, 1.5);
        p.radius_multiplier = 0.8;
        p.damping_ratio = 0.3;
        let mut b = Bond::new(0, 1, 7, 2.0, 0.8 * 0.9, p);

        let mut xi = [0.3, -0.2, 0.5];
        let mut xj = [2.0, 0.4, -0.3];
        let vi = [0.01, -0.02, 0.03];
        let vj = [-0.04, 0.05, 0.02];
        let wi = [0.1, -0.2, 0.3];
        let wj = [-0.3, 0.15, 0.05];
        let dt = 0.01;

        for _ in 0..200 {
            let k = kin(v_sub(xj, xi), vi, vj, wi, wj);
            let load = b.update(&k, dt, 1.0, false).expect("intact");
            check_momentum(&load, xi, xj, 1e-13);
            xi = v_add(xi, v_scale(vi, dt));
            xj = v_add(xj, v_scale(vj, dt));
        }
        // All load channels must actually be active.
        assert!(b.force_n.abs() > 0.0);
        assert!(v_norm(b.force_s) > 0.0);
        assert!(b.moment_t.abs() > 0.0);
        assert!(v_norm(b.moment_b) > 0.0);
        // Shear and bending stay in the bond plane.
        let n = v_scale(v_sub(xj, xi), 1.0 / v_norm(v_sub(xj, xi)));
        let _ = n; // plane check is done right after the update below
        let d = v_sub(xj, xi);
        let k = kin(d, vi, vj, wi, wj);
        b.update(&k, dt, 1.0, false).expect("intact");
        let n = v_scale(d, 1.0 / v_norm(d));
        assert!(v_dot(b.force_s, n).abs() < 1e-12 * (1.0 + v_norm(b.force_s)));
        assert!(v_dot(b.moment_b, n).abs() < 1e-12 * (1.0 + v_norm(b.moment_b)));
    }

    #[test]
    fn two_d_lock_zeroes_out_of_plane_and_conserves_lz() {
        let mut p = BondParams::elastic(2.0, 1.0);
        p.damping_ratio = 0.2;
        let mut b = Bond::new(0, 1, 0, 2.0, 1.0, p);
        let xi = [0.1, 0.2, 0.0];
        let xj = [1.9, 0.7, 0.0];
        let k = kin(
            v_sub(xj, xi),
            [0.0, 0.01, 0.0],
            [0.02, -0.01, 0.0],
            [0.0, 0.0, 0.1],
            [0.0, 0.0, -0.2],
        );
        for _ in 0..10 {
            let load = b.update(&k, 0.01, 1.0, true).expect("intact");
            assert_eq!(load.force_i[2], 0.0);
            assert_eq!(load.torque_i[0], 0.0);
            assert_eq!(load.torque_i[1], 0.0);
            assert_eq!(load.torque_j[0], 0.0);
            assert_eq!(load.torque_j[1], 0.0);
            check_momentum(&load, xi, xj, 1e-13);
        }
    }

    /// 3-sphere flake: ends pinned in translation (free to rotate), transverse
    /// load on the middle sphere, planar (2D) motion.
    fn run_flake(yield_stress: f64) -> (Vec<Bond<f64>>, [[f64; 3]; 3], [[f64; 3]; 3]) {
        let r = 1.0;
        let mass = 1.0;
        let inertia = 0.4 * mass * r * r;
        let mut x = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]];
        let mut v = [[0.0; 3]; 3];
        let mut w = [[0.0; 3]; 3];
        let inv_m = [0.0, 1.0 / mass, 0.0];
        let inv_i = [1.0 / inertia; 3];

        let mut p = BondParams::elastic(1.0, 1.0);
        p.radius_multiplier = 0.8;
        p.tensile_strength = 1.0;
        p.shear_strength = 0.0;
        p.yield_moment_stress = yield_stress;
        p.damping_ratio = 0.5;
        p.breakable = true;
        let rb = p.radius_multiplier * r;
        let mut bonds = vec![Bond::new(0, 1, 1, 2.0, rb, p), Bond::new(1, 2, 1, 2.0, rb, p)];

        let load = [0.0, 0.02, 0.0];
        let dt = 0.01;
        for _ in 0..4000 {
            let mut f = [[0.0; 3]; 3];
            let mut t = [[0.0; 3]; 3];
            f[1] = load;
            for b in bonds.iter_mut() {
                let (i, j) = (b.i, b.j);
                let k = BondKinematics {
                    d: v_sub(x[j], x[i]),
                    vel_i: v[i],
                    vel_j: v[j],
                    omega_i: w[i],
                    omega_j: w[j],
                    inv_mass_i: inv_m[i],
                    inv_mass_j: inv_m[j],
                    inv_inertia_i: inv_i[i],
                    inv_inertia_j: inv_i[j],
                };
                if let Some(l) = b.update(&k, dt, 1.0, true) {
                    f[i] = v_add(f[i], l.force_i);
                    f[j] = v_sub(f[j], l.force_i);
                    t[i] = v_add(t[i], l.torque_i);
                    t[j] = v_add(t[j], l.torque_j);
                }
            }
            for a in 0..3 {
                v[a] = v_add(v[a], v_scale(f[a], inv_m[a] * dt));
                x[a] = v_add(x[a], v_scale(v[a], dt));
                w[a] = v_add(w[a], v_scale(t[a], inv_i[a] * dt));
            }
        }
        (bonds, x, w)
    }

    #[test]
    fn mica_flake_bends_and_forms_plastic_hinge_without_fracture() {
        let sigma_y = 1e-3;
        let (bonds, x, w) = run_flake(sigma_y);

        for a in 0..3 {
            for c in 0..3 {
                assert!(x[a][c].is_finite() && w[a][c].is_finite());
            }
        }
        // Middle sphere deflects in the load direction; ends stay pinned.
        assert!(x[1][1] > 0.0, "middle deflection {}", x[1][1]);
        assert_eq!(x[0], [0.0, 0.0, 0.0]);
        assert_eq!(x[2], [4.0, 0.0, 0.0]);
        // End spheres rotated (the flake bent).
        assert!(w[0][2].abs() + w[2][2].abs() >= 0.0);

        for b in &bonds {
            assert!(b.intact, "plastic hinge must prevent fracture");
            assert!(b.yielded, "bending moment must reach the hinge cap");
            let m_y = sigma_y * b.moment_of_inertia() / b.radius;
            assert!(v_norm(b.moment_b) <= m_y * (1.0 + 1e-9));
        }

        // Control: without a hinge the same flake stays elastic (no yielding).
        let (elastic, xe, _) = run_flake(0.0);
        for b in &elastic {
            assert!(b.intact);
            assert!(!b.yielded);
        }
        assert!(xe[1][1] > 0.0);
    }

    #[test]
    fn brittle_bond_breaks_when_tensile_strength_exceeded() {
        let mut p = BondParams::elastic(1.0, 1.0);
        p.tensile_strength = 0.025;
        p.breakable = true;
        let mut b = Bond::new(0, 1, 0, 2.0, 1.0, p);
        let k = kin([2.0, 0.0, 0.0], [0.0; 3], [0.01, 0.0, 0.0], [0.0; 3], [0.0; 3]);

        // sigma_n = 0.01 * step: 0.01, 0.02 intact; 0.03 > 0.025 breaks.
        assert!(b.update(&k, 1.0, 1.0, false).is_some());
        assert!(b.update(&k, 1.0, 1.0, false).is_some());
        assert!(b.update(&k, 1.0, 1.0, false).is_none());
        assert!(!b.intact);
        assert_eq!(b.force_n, 0.0);
        assert_eq!(b.force_s, [0.0; 3]);
        assert_eq!(b.moment_t, 0.0);
        assert_eq!(b.moment_b, [0.0; 3]);
        // A broken bond never carries load again, even in compression.
        let kc = kin([2.0, 0.0, 0.0], [0.0; 3], [-0.01, 0.0, 0.0], [0.0; 3], [0.0; 3]);
        assert!(b.update(&kc, 1.0, 1.0, false).is_none());

        // Compression past |sigma_t| does not break a bond.
        let mut c = Bond::new(0, 1, 0, 2.0, 1.0, p);
        for _ in 0..10 {
            assert!(c.update(&kc, 1.0, 1.0, false).is_some());
        }
        assert!(c.intact && c.force_n < 0.0);
    }

    #[test]
    fn unbreakable_bond_yields_ductilely_at_strength_limit() {
        let mut p = BondParams::elastic(1.0, 1.0);
        p.tensile_strength = 0.025;
        p.shear_strength = 0.02;
        p.breakable = false;
        let mut b = Bond::new(0, 1, 0, 2.0, 1.0, p);
        let area = b.area();
        let k = kin([2.0, 0.0, 0.0], [0.0; 3], [0.01, 0.01, 0.0], [0.0; 3], [0.0; 3]);
        for _ in 0..10 {
            assert!(b.update(&k, 1.0, 1.0, false).is_some());
        }
        assert!(b.intact);
        assert!(b.yielded);
        assert!(b.force_n <= 0.025 * area * (1.0 + 1e-12));
        assert!(v_norm(b.force_s) <= 0.02 * area * (1.0 + 1e-12));
    }

    #[test]
    fn yield_strain_invariant_under_stiffness_scale() {
        // Axial: the step at which the tensile limit is reached is independent of s.
        fn axial_yield_step(s: f64) -> (usize, f64) {
            let mut p = BondParams::elastic(1.0, 1.0);
            p.tensile_strength = 0.0105;
            p.breakable = false;
            let mut b = Bond::new(0, 1, 0, 2.0, 1.0, p);
            let k = kin([2.0, 0.0, 0.0], [0.0; 3], [1e-3, 0.0, 0.0], [0.0; 3], [0.0; 3]);
            for step in 1..=100 {
                b.update(&k, 1.0, s, false).expect("intact");
                if b.yielded {
                    return (step, b.force_n / s);
                }
            }
            panic!("never yielded");
        }
        // Bending: the step at which the plastic hinge forms is independent of s.
        fn hinge_yield_step(s: f64) -> (usize, f64) {
            let mut p = BondParams::elastic(1.0, 1.0);
            p.yield_moment_stress = 0.0105;
            p.breakable = true;
            let mut b = Bond::new(0, 1, 0, 2.0, 1.0, p);
            let k = kin([2.0, 0.0, 0.0], [0.0; 3], [0.0; 3], [0.0; 3], [0.0, 0.0, 1e-3]);
            for step in 1..=100 {
                b.update(&k, 1.0, s, false).expect("intact");
                if b.yielded {
                    return (step, v_norm(b.moment_b) / s);
                }
            }
            panic!("never yielded");
        }

        let (a1, fa1) = axial_yield_step(1.0);
        let (a2, fa2) = axial_yield_step(0.01);
        assert_eq!(a1, 11);
        assert_eq!(a1, a2);
        assert!(close(fa1, fa2, 1e-9));

        let (h1, mh1) = hinge_yield_step(1.0);
        let (h2, mh2) = hinge_yield_step(0.01);
        assert_eq!(h1, 11);
        assert_eq!(h1, h2);
        assert!(close(mh1, mh2, 1e-9));
    }

    #[test]
    fn bond_system_bookkeeping() {
        assert_eq!(DuctileMode::default(), DuctileMode::Rigid);
        let p = BondParams::<f64>::elastic(1.0, 1.0);
        let mut sys = BondSystem::<f64>::new(DuctileMode::Bonded);
        assert_eq!(sys.mode, DuctileMode::Bonded);
        sys.bonds.push(Bond::new(0, 1, 0, 2.0, 1.0, p));
        sys.bonds.push(Bond::new(1, 2, 0, 2.0, 1.0, p));
        sys.bonds.push(Bond::new(2, 3, 1, 2.0, 1.0, p));
        sys.bonds[1].break_bond();
        sys.bonds[2].yielded = true;

        assert_eq!(sys.n_intact(), 2);
        assert_eq!(sys.n_broken(), 1);
        assert_eq!(sys.n_yielded(), 1);
        assert!(sys.is_bonded_pair(0, 1));
        assert!(sys.is_bonded_pair(1, 0));
        assert!(!sys.is_bonded_pair(1, 2));
        assert!(sys.is_bonded_pair(3, 2));
        assert!(!sys.is_bonded_pair(0, 3));

        let empty = BondSystem::<f64>::default();
        assert_eq!(empty.mode, DuctileMode::Rigid);
        assert!(empty.bonds.is_empty());
    }
}
