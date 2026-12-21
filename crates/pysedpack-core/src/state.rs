//! Core state types for pySedPack Phase 0.
//!
//! Positions are stored cell-relative: an integer lattice cell index plus a
//! small floating-point offset kept in `[-h_p/2, h_p/2)`. Relative vectors are
//! computed from integer cell differences plus offset differences, so `f32`
//! keeps sub-micro precision even far from the origin.

use core::fmt::{Debug, Display};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use serde::{Deserialize, Serialize};

use crate::units::UnitSystem;

// ---------------------------------------------------------------------------
// Real trait
// ---------------------------------------------------------------------------

/// Floating-point scalar abstraction implemented for `f32` and `f64`.
pub trait Real:
    Copy
    + Clone
    + Debug
    + Display
    + Default
    + PartialEq
    + PartialOrd
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
    + DivAssign
{
    const ZERO: Self;
    const ONE: Self;
    const HALF: Self;
    const TWO: Self;
    const PI: Self;
    const EPSILON: Self;

    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn sqrt(self) -> Self;
    fn abs(self) -> Self;
    fn min(self, other: Self) -> Self;
    fn max(self, other: Self) -> Self;
    fn clamp(self, lo: Self, hi: Self) -> Self;
    fn floor(self) -> Self;
    fn round(self) -> Self;
    fn powf(self, e: Self) -> Self;
    fn ln(self) -> Self;
    fn is_finite(self) -> bool;
}

macro_rules! impl_real {
    ($t:ident) => {
        impl Real for $t {
            const ZERO: Self = 0.0;
            const ONE: Self = 1.0;
            const HALF: Self = 0.5;
            const TWO: Self = 2.0;
            const PI: Self = core::$t::consts::PI;
            const EPSILON: Self = $t::EPSILON;

            #[inline(always)]
            fn from_f64(v: f64) -> Self {
                v as $t
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn sqrt(self) -> Self {
                $t::sqrt(self)
            }
            #[inline(always)]
            fn abs(self) -> Self {
                $t::abs(self)
            }
            #[inline(always)]
            fn min(self, other: Self) -> Self {
                $t::min(self, other)
            }
            #[inline(always)]
            fn max(self, other: Self) -> Self {
                $t::max(self, other)
            }
            #[inline(always)]
            fn clamp(self, lo: Self, hi: Self) -> Self {
                $t::clamp(self, lo, hi)
            }
            #[inline(always)]
            fn floor(self) -> Self {
                $t::floor(self)
            }
            #[inline(always)]
            fn round(self) -> Self {
                $t::round(self)
            }
            #[inline(always)]
            fn powf(self, e: Self) -> Self {
                $t::powf(self, e)
            }
            #[inline(always)]
            fn ln(self) -> Self {
                $t::ln(self)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                $t::is_finite(self)
            }
        }
    };
}

impl_real!(f32);
impl_real!(f64);

// ---------------------------------------------------------------------------
// Periodic axis
// ---------------------------------------------------------------------------

/// Periodic length split as `cells * h_p + rem` with `rem` in `[0, h_p)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeriodicAxis<R: Real> {
    pub cells: i32,
    pub rem: R,
    pub length_f64: f64,
}

impl<R: Real> PeriodicAxis<R> {
    pub fn new(length_f64: f64, lattice: &Lattice<R>) -> Self {
        let cells_f = (length_f64 / lattice.h_p_f64).floor();
        let rem = length_f64 - cells_f * lattice.h_p_f64;
        Self {
            cells: cells_f as i32,
            rem: R::from_f64(rem),
            length_f64,
        }
    }

    #[inline]
    fn is_valid(&self) -> bool {
        self.length_f64.is_finite() && self.length_f64 > 0.0
    }
}

// ---------------------------------------------------------------------------
// Lattice
// ---------------------------------------------------------------------------

/// Power-of-two lattice used for cell-relative positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lattice<R: Real> {
    pub k: i32,
    pub h_p: R,
    pub h_p_f64: f64,
    pub inv_h_p: R,
    pub half_h_p: R,
}

impl<R: Real> Lattice<R> {
    pub fn new(k: i32) -> Self {
        let h = 2.0_f64.powi(k);
        Self {
            k,
            h_p: R::from_f64(h),
            h_p_f64: h,
            inv_h_p: R::from_f64(1.0 / h),
            half_h_p: R::from_f64(0.5 * h),
        }
    }

    /// Move whole cells from `offset` into `cell` so every offset component
    /// lies in `[-h_p/2, h_p/2)`.
    pub fn recenter(&self, cell: &mut [i32; 3], offset: &mut [R; 3]) {
        for a in 0..3 {
            let o = offset[a];
            if !o.is_finite() {
                continue;
            }
            if o >= -self.half_h_p && o < self.half_h_p {
                continue;
            }
            let s = ((o + self.half_h_p) * self.inv_h_p).floor();
            cell[a] = cell[a].saturating_add(s.to_f64() as i32);
            offset[a] = o - s * self.h_p;
            // Fix-ups for rounding at the interval edges.
            for _ in 0..4 {
                if offset[a] >= self.half_h_p {
                    offset[a] -= self.h_p;
                    cell[a] = cell[a].saturating_add(1);
                } else if offset[a] < -self.half_h_p {
                    offset[a] += self.h_p;
                    cell[a] = cell[a].saturating_sub(1);
                } else {
                    break;
                }
            }
        }
    }

    /// Recenter, then wrap periodic axes into `[0, L)`.
    pub fn wrap_periodic(
        &self,
        cell: &mut [i32; 3],
        offset: &mut [R; 3],
        periodic: [Option<PeriodicAxis<R>>; 3],
    ) {
        self.recenter(cell, offset);
        for a in 0..3 {
            let p = match periodic[a] {
                Some(p) if p.is_valid() => p,
                _ => continue,
            };
            for _ in 0..3 {
                let x = cell[a] as f64 * self.h_p_f64 + offset[a].to_f64();
                let n = (x / p.length_f64).floor();
                if n == 0.0 || !n.is_finite() {
                    break;
                }
                let new_cell = cell[a] as i64 - (n as i64) * (p.cells as i64);
                cell[a] = new_cell.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                offset[a] -= R::from_f64(n * p.rem.to_f64());
                self.recenter(cell, offset);
            }
        }
    }

    /// Exact `pos_b - pos_a` in cell-relative arithmetic, with minimum-image
    /// wrapping on periodic axes.
    pub fn rel_vec(
        &self,
        cell_a: [i32; 3],
        off_a: [R; 3],
        cell_b: [i32; 3],
        off_b: [R; 3],
        periodic: [Option<PeriodicAxis<R>>; 3],
    ) -> [R; 3] {
        let mut d = [R::ZERO; 3];
        for a in 0..3 {
            let mut dc = cell_b[a] as i64 - cell_a[a] as i64;
            let mut doff = off_b[a] - off_a[a];
            if let Some(p) = periodic[a] {
                if p.is_valid() {
                    let approx = dc as f64 * self.h_p_f64 + doff.to_f64();
                    let n = (approx / p.length_f64).round();
                    if n != 0.0 && n.is_finite() {
                        dc -= (n as i64) * (p.cells as i64);
                        doff -= R::from_f64(n * p.rem.to_f64());
                    }
                }
            }
            d[a] = R::from_f64(dc as f64 * self.h_p_f64) + doff;
        }
        d
    }

    /// Absolute position in `f64`.
    pub fn to_abs_f64(&self, cell: [i32; 3], off: [R; 3]) -> [f64; 3] {
        [
            cell[0] as f64 * self.h_p_f64 + off[0].to_f64(),
            cell[1] as f64 * self.h_p_f64 + off[1].to_f64(),
            cell[2] as f64 * self.h_p_f64 + off[2].to_f64(),
        ]
    }

    /// Split an absolute `f64` position into cell index and centered offset.
    #[inline]
    pub fn decompose(&self, abs: [f64; 3]) -> ([i32; 3], [R; 3]) {
        self.from_abs_f64(abs)
    }

    #[inline]
    pub fn reconstruct(&self, cell: [i32; 3], off: [R; 3]) -> [f64; 3] {
        self.to_abs_f64(cell, off)
    }

    pub fn from_abs_f64(&self, abs: [f64; 3]) -> ([i32; 3], [R; 3]) {
        let mut cell = [0i32; 3];
        let mut off = [R::ZERO; 3];
        for a in 0..3 {
            let c = ((abs[a] + 0.5 * self.h_p_f64) / self.h_p_f64).floor();
            cell[a] = c as i32;
            off[a] = R::from_f64(abs[a] - c * self.h_p_f64);
        }
        self.recenter(&mut cell, &mut off);
        (cell, off)
    }
}

// ---------------------------------------------------------------------------
// Material
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material<R: Real> {
    pub youngs_mod: R,
    pub poisson: R,
    pub friction: R,
    pub rolling_friction: R,
    pub restitution: R,
    pub density: R,
}

impl<R: Real> Material<R> {
    /// Shear modulus `G = E / (2 (1 + nu))`.
    #[inline]
    pub fn shear_mod(&self) -> R {
        self.youngs_mod / (R::TWO * (R::ONE + self.poisson))
    }
}

// ---------------------------------------------------------------------------
// Container
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BoundaryMode {
    #[default]
    Fixed,
    Periodic,
    PeriodicX,
    Open,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContainerShape<R: Real> {
    Box {
        width: R,
        depth: R,
        height: R,
        lateral: BoundaryMode,
        periodic_x: Option<PeriodicAxis<R>>,
        periodic_y: Option<PeriodicAxis<R>>,
        z_locked_2d: bool,
    },
    Cylinder {
        radius: R,
        height: R,
        center_xy: [R; 2],
    },
}

impl<R: Real> ContainerShape<R> {
    pub fn periodic_axes(&self) -> [Option<PeriodicAxis<R>>; 3] {
        match self {
            ContainerShape::Box {
                periodic_x,
                periodic_y,
                ..
            } => [*periodic_x, *periodic_y, None],
            ContainerShape::Cylinder { .. } => [None, None, None],
        }
    }
}

// ---------------------------------------------------------------------------
// Fluid
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidParams<R: Real> {
    pub enabled: bool,
    pub density: R,
    pub viscosity: R,
    pub velocity: [R; 3],
    pub drag_c1: R,
    pub drag_c2: R,
    pub hindered_exponent: R,
}

impl<R: Real> Default for FluidParams<R> {
    fn default() -> Self {
        Self {
            enabled: false,
            density: R::ZERO,
            viscosity: R::ZERO,
            velocity: [R::ZERO; 3],
            drag_c1: R::from_f64(18.0),
            drag_c2: R::ONE,
            hindered_exponent: R::from_f64(4.65),
        }
    }
}

// ---------------------------------------------------------------------------
// World
// ---------------------------------------------------------------------------

const STANDARD_GRAVITY_M_S2: f64 = 9.80665;

pub struct World<R: Real> {
    pub units: UnitSystem,
    pub lattice: Lattice<R>,
    pub container: ContainerShape<R>,
    pub fluid: FluidParams<R>,
    pub gravity: [R; 3],
    pub materials: Vec<Material<R>>,
    /// Optional Tier-A elasto-plastic parameters per material: (yield_stress, plastic_ratio).
    pub material_plastic: Vec<(R, R)>,
    /// True while a Phase 1 compaction platen owns platen contact (legacy wall slot 6 is skipped).
    pub external_platen: bool,
    pub stiffness_scale: R,
    pub platen_z: Option<f64>,
    pub platen_vz: R,
    pub step: u64,
    pub time: f64,
    pub cell: Vec<[i32; 3]>,
    pub offset: Vec<[R; 3]>,
    pub vel: Vec<[R; 3]>,
    pub omega: Vec<[R; 3]>,
    pub force: Vec<[R; 3]>,
    pub torque: Vec<[R; 3]>,
    pub radius: Vec<R>,
    pub inv_mass: Vec<R>,
    pub inv_inertia: Vec<R>,
    pub mat_id: Vec<u16>,
    pub active: Vec<u8>,
}

impl<R: Real> World<R> {
    /// Create an empty world. Gravity is set to standard gravity along `-z`,
    /// nondimensionalised by `units.a0_m_s2` (zero if that scale is invalid).
    pub fn new(units: UnitSystem, lattice_k: i32, container: ContainerShape<R>) -> Self {
        let a0 = units.a0_m_s2;
        let gz = if a0.is_finite() && a0 > 0.0 {
            -STANDARD_GRAVITY_M_S2 / a0
        } else {
            0.0
        };
        Self {
            units,
            lattice: Lattice::new(lattice_k),
            container,
            fluid: FluidParams::default(),
            gravity: [R::ZERO, R::ZERO, R::from_f64(gz)],
            materials: Vec::new(),
            material_plastic: Vec::new(),
            external_platen: false,
            stiffness_scale: R::ONE,
            platen_z: None,
            platen_vz: R::ZERO,
            step: 0,
            time: 0.0,
            cell: Vec::new(),
            offset: Vec::new(),
            vel: Vec::new(),
            omega: Vec::new(),
            force: Vec::new(),
            torque: Vec::new(),
            radius: Vec::new(),
            inv_mass: Vec::new(),
            inv_inertia: Vec::new(),
            mat_id: Vec::new(),
            active: Vec::new(),
        }
    }

    /// Register a material and return its id.
    pub fn add_material(&mut self, material: Material<R>) -> u16 {
        assert!(
            self.materials.len() < u16::MAX as usize,
            "too many materials (max {})",
            u16::MAX
        );
        self.materials.push(material);
        self.material_plastic.push((R::ZERO, R::ZERO));
        (self.materials.len() - 1) as u16
    }

    /// Add a sphere at an absolute position; returns its index.
    /// Configure Tier-A elasto-plastic yield stress (dimensionless) and plastic ratio for a material.
    pub fn set_material_plastic(&mut self, mat_id: u16, yield_stress: R, plastic_ratio: R) {
        let idx = mat_id as usize;
        if self.material_plastic.len() <= idx {
            self.material_plastic.resize(idx + 1, (R::ZERO, R::ZERO));
        }
        self.material_plastic[idx] = (yield_stress, plastic_ratio);
    }

    pub fn add_sphere(
        &mut self,
        pos_abs_f64: [f64; 3],
        vel: [R; 3],
        radius: R,
        mat_id: u16,
        active: bool,
    ) -> usize {
        let mat = *self
            .materials
            .get(mat_id as usize)
            .unwrap_or_else(|| panic!("unknown material id {mat_id}"));

        let (mut c, mut o) = self.lattice.from_abs_f64(pos_abs_f64);
        let periodic = self.container.periodic_axes();
        self.lattice.wrap_periodic(&mut c, &mut o, periodic);

        let r = radius.to_f64();
        let rho = mat.density.to_f64();
        let mass = rho * 4.0 / 3.0 * core::f64::consts::PI * r * r * r;
        let (inv_m, inv_i) = if mass.is_finite() && mass > 0.0 {
            let inertia = 0.4 * mass * r * r;
            (1.0 / mass, 1.0 / inertia)
        } else {
            (0.0, 0.0)
        };

        self.cell.push(c);
        self.offset.push(o);
        self.vel.push(vel);
        self.omega.push([R::ZERO; 3]);
        self.force.push([R::ZERO; 3]);
        self.torque.push([R::ZERO; 3]);
        self.radius.push(radius);
        self.inv_mass.push(R::from_f64(inv_m));
        self.inv_inertia.push(R::from_f64(inv_i));
        self.mat_id.push(mat_id);
        self.active.push(u8::from(active));
        self.cell.len() - 1
    }

    #[inline]
    pub fn position(&self, i: usize) -> [f64; 3] {
        self.lattice.to_abs_f64(self.cell[i], self.offset[i])
    }

    pub fn len(&self) -> usize {
        self.cell.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cell.is_empty()
    }

    pub fn n_active(&self) -> usize {
        self.active.iter().filter(|&&a| a != 0).count()
    }

    #[inline]
    fn active_indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.active
            .iter()
            .enumerate()
            .filter(|(_, &a)| a != 0)
            .map(|(i, _)| i)
    }

    #[inline]
    fn norm2_f64(v: [R; 3]) -> f64 {
        let x = v[0].to_f64();
        let y = v[1].to_f64();
        let z = v[2].to_f64();
        x * x + y * y + z * z
    }

    /// Translational + rotational kinetic energy of active particles.
    pub fn kinetic_energy_f64(&self) -> f64 {
        let mut ke = 0.0;
        for i in self.active_indices() {
            let im = self.inv_mass[i].to_f64();
            if im > 0.0 {
                ke += 0.5 * Self::norm2_f64(self.vel[i]) / im;
            }
            let ii = self.inv_inertia[i].to_f64();
            if ii > 0.0 {
                ke += 0.5 * Self::norm2_f64(self.omega[i]) / ii;
            }
        }
        ke
    }

    /// Total solid volume of active particles.
    pub fn solid_volume_f64(&self) -> f64 {
        self.active_indices()
            .map(|i| {
                let r = self.radius[i].to_f64();
                4.0 / 3.0 * core::f64::consts::PI * r * r * r
            })
            .sum()
    }

    /// Maximum translational speed among active particles.
    pub fn max_speed_f64(&self) -> f64 {
        self.active_indices()
            .map(|i| Self::norm2_f64(self.vel[i]).sqrt())
            .fold(0.0, f64::max)
    }

    /// Rayleigh critical time step (minimum over active, massive particles),
    /// with shear modulus scaled by `stiffness_scale`. `INFINITY` if none.
    pub fn critical_dt_f64(&self) -> f64 {
        let scale = self.stiffness_scale.to_f64();
        let mut dt = f64::INFINITY;
        for i in self.active_indices() {
            if self.inv_mass[i].to_f64() <= 0.0 {
                continue;
            }
            let mat = match self.materials.get(self.mat_id[i] as usize) {
                Some(m) => m,
                None => continue,
            };
            let g = mat.shear_mod().to_f64() * scale;
            let rho = mat.density.to_f64();
            let nu = mat.poisson.to_f64();
            if !(g > 0.0) || !(rho > 0.0) {
                continue;
            }
            let r = self.radius[i].to_f64();
            let dt_i =
                core::f64::consts::PI * r * (rho / g).sqrt() / (0.1631 * nu + 0.8766);
            if dt_i.is_finite() && dt_i < dt {
                dt = dt_i;
            }
        }
        dt
    }

    /// Warn when the offset resolution of `R` is too coarse to resolve the
    /// smallest overlap of interest (`min_overlap_ratio * r_min`).
    pub fn precision_advisory(&self, min_overlap_ratio: f64) -> Option<String> {
        if !(min_overlap_ratio > 0.0) {
            return None;
        }
        let r_min = self
            .active_indices()
            .map(|i| self.radius[i].to_f64())
            .filter(|r| *r > 0.0)
            .fold(f64::INFINITY, f64::min);
        if !r_min.is_finite() {
            return None;
        }
        let resolution = R::EPSILON.to_f64() * self.lattice.h_p_f64;
        let target = min_overlap_ratio * r_min;
        if resolution > 0.01 * target {
            Some(format!(
                "precision advisory: offset resolution {resolution:.3e} (eps {:.3e} * h_p {:.3e}, \
                 lattice k = {}) exceeds 1% of the smallest tracked overlap {target:.3e} \
                 (ratio {min_overlap_ratio:.3e} * r_min {r_min:.3e}); use f64 or a finer lattice \
                 (smaller k)",
                R::EPSILON.to_f64(),
                self.lattice.h_p_f64,
                self.lattice.k
            ))
        } else {
            None
        }
    }
}

// ---------------------------------------------------------------------------
// Contacts
// ---------------------------------------------------------------------------

/// Unordered particle pair stored with `i < j`.
#[derive(Ord, PartialOrd, Eq, PartialEq, Hash, Copy, Clone, Debug)]
pub struct PairKey {
    pub i: u32,
    pub j: u32,
}

impl PairKey {
    #[inline]
    pub fn new(a: u32, b: u32) -> Self {
        debug_assert_ne!(a, b, "PairKey requires distinct indices");
        if a < b {
            Self { i: a, j: b }
        } else {
            Self { i: b, j: a }
        }
    }
}

#[derive(Default, Copy, Clone, Debug)]
pub struct ContactHistory<R: Real> {
    pub xi_t: [R; 3],
    pub xi_r: [R; 3],
    pub plastic_state: R,
    pub max_overlap: R,
}

// ---------------------------------------------------------------------------
// Frame summary
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FrameSummary {
    pub step: u64,
    pub time: f64,
    pub n_active: u32,
    pub kinetic_energy: f64,
    pub mean_stress_zz: f64,
    pub porosity: f64,
    pub platen_z: f64,
    pub max_overlap_ratio: f64,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const NO_PERIODIC_F64: [Option<PeriodicAxis<f64>>; 3] = [None, None, None];
    const NO_PERIODIC_F32: [Option<PeriodicAxis<f32>>; 3] = [None, None, None];

    fn unit_units() -> UnitSystem {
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

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn recenter_keeps_offsets_in_half_open_interval() {
        let lat = Lattice::<f64>::new(0);
        let mut c = [0, 0, 0];
        let mut o = [0.6, -0.5, -0.51];
        lat.recenter(&mut c, &mut o);
        assert_eq!(c, [1, 0, -1]);
        assert!(approx(o[0], -0.4, 1e-12));
        assert_eq!(o[1], -0.5);
        assert!(approx(o[2], 0.49, 1e-12));

        let mut c = [5, 0, 0];
        let mut o = [3.7, 0.5, -2.5];
        lat.recenter(&mut c, &mut o);
        assert_eq!(c, [9, 1, -2]);
        assert!(approx(o[0], -0.3, 1e-12));
        assert_eq!(o[1], -0.5);
        assert_eq!(o[2], -0.5);

        let lat_half = Lattice::<f32>::new(-1);
        assert_eq!(lat_half.h_p, 0.5);
        let mut c = [0, 0, 0];
        let mut o = [0.3_f32, 0.25, -0.26];
        lat_half.recenter(&mut c, &mut o);
        assert_eq!(c, [1, 1, -1]);
        for v in o {
            assert!(v >= -0.25 && v < 0.25);
        }
    }

    #[test]
    fn abs_round_trip() {
        let lat = Lattice::<f64>::new(2);
        let p = [13.37, -7.9, 0.0];
        let (c, o) = lat.from_abs_f64(p);
        for v in o {
            assert!(v >= -lat.half_h_p && v < lat.half_h_p);
        }
        let back = lat.to_abs_f64(c, o);
        for a in 0..3 {
            assert!(approx(back[a], p[a], 1e-12));
        }
    }

    #[test]
    fn rel_vec_across_cell_boundary() {
        let lat = Lattice::<f32>::new(0);
        let d = lat.rel_vec(
            [0, 0, 0],
            [0.49, 0.0, -0.2],
            [1, -1, 0],
            [-0.49, 0.25, 0.3],
            NO_PERIODIC_F32,
        );
        assert!(approx(d[0] as f64, 0.02, 1e-6));
        assert!(approx(d[1] as f64, -0.75, 1e-6));
        assert!(approx(d[2] as f64, 0.5, 1e-6));
    }

    #[test]
    fn rel_vec_minimum_image_periodic() {
        let lat = Lattice::<f64>::new(0);

        // Integer period.
        let px = PeriodicAxis::new(10.0, &lat);
        assert_eq!(px.cells, 10);
        assert_eq!(px.rem, 0.0);
        let (ca, oa) = lat.from_abs_f64([0.2, 0.0, 0.0]);
        let (cb, ob) = lat.from_abs_f64([9.9, 0.0, 0.0]);
        let d = lat.rel_vec(ca, oa, cb, ob, [Some(px), None, None]);
        assert!(approx(d[0], -0.3, 1e-12));
        let d_open = lat.rel_vec(ca, oa, cb, ob, NO_PERIODIC_F64);
        assert!(approx(d_open[0], 9.7, 1e-12));

        // Non-integer period: L = 10.5 -> 10 cells + 0.5 remainder.
        let py = PeriodicAxis::new(10.5, &lat);
        assert_eq!(py.cells, 10);
        assert!(approx(py.rem, 0.5, 1e-15));
        let (ca, oa) = lat.from_abs_f64([0.0, 0.2, 0.0]);
        let (cb, ob) = lat.from_abs_f64([0.0, 10.3, 0.0]);
        let d = lat.rel_vec(ca, oa, cb, ob, [None, Some(py), None]);
        assert!(approx(d[1], -0.4, 1e-12));
        let d_rev = lat.rel_vec(cb, ob, ca, oa, [None, Some(py), None]);
        assert!(approx(d_rev[1], 0.4, 1e-12));
    }

    #[test]
    fn wrap_periodic_into_domain() {
        let lat = Lattice::<f32>::new(0);
        let p = PeriodicAxis::new(10.5, &lat);
        let periodic = [Some(p), Some(p), None];

        let (mut c, mut o) = lat.from_abs_f64([10.7, -0.3, 42.0]);
        lat.wrap_periodic(&mut c, &mut o, periodic);
        let x = lat.to_abs_f64(c, o);
        assert!(approx(x[0], 0.2, 1e-6));
        assert!(approx(x[1], 10.2, 1e-6));
        assert!(approx(x[2], 42.0, 1e-6));
        for v in o {
            assert!(v >= -lat.half_h_p && v < lat.half_h_p);
        }
    }

    #[test]
    fn f32_sub_micro_precision_at_64_l0() {
        let lat = Lattice::<f32>::new(0);

        // Same cell, far from origin.
        let xa = 64.25_f64;
        let xb = 64.25_f64 + 5e-7;
        let (ca, oa) = lat.from_abs_f64([xa, 64.0, 64.0]);
        let (cb, ob) = lat.from_abs_f64([xb, 64.0, 64.0]);
        let d = lat.rel_vec(ca, oa, cb, ob, NO_PERIODIC_F32);
        assert!(approx(d[0] as f64, 5e-7, 1e-7), "d = {}", d[0]);

        // Naive absolute f32 loses the separation entirely.
        let naive = (xb as f32) - (xa as f32);
        assert!((naive as f64 - 5e-7).abs() > 1e-7);

        // Across a cell boundary at 64.5.
        let xa = 64.5_f64 - 2e-7;
        let xb = 64.5_f64 + 3e-7;
        let (ca, oa) = lat.from_abs_f64([xa, 0.0, 0.0]);
        let (cb, ob) = lat.from_abs_f64([xb, 0.0, 0.0]);
        assert_ne!(ca[0], cb[0]);
        let d = lat.rel_vec(ca, oa, cb, ob, NO_PERIODIC_F32);
        assert!(approx(d[0] as f64, 5e-7, 1e-7), "d = {}", d[0]);
    }

    #[test]
    fn world_basics() {
        let container = ContainerShape::Box {
            width: 4.0_f64,
            depth: 4.0,
            height: 8.0,
            lateral: BoundaryMode::Fixed,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        };
        let mut w = World::<f64>::new(unit_units(), 0, container);
        assert!(w.is_empty());
        assert!(approx(w.gravity[2], -STANDARD_GRAVITY_M_S2, 1e-12));

        let m = w.add_material(Material {
            youngs_mod: 1.0e6,
            poisson: 0.25,
            friction: 0.5,
            rolling_friction: 0.0,
            restitution: 0.5,
            density: 1.0,
        });
        assert!(approx(w.materials[0].shear_mod(), 4.0e5, 1e-6));

        let i = w.add_sphere([1.0, 1.0, 1.0], [1.0, 0.0, 0.0], 0.5, m, true);
        w.add_sphere([2.0, 1.0, 1.0], [5.0, 0.0, 0.0], 0.5, m, false);
        assert_eq!(i, 0);
        assert_eq!(w.len(), 2);
        assert_eq!(w.n_active(), 1);

        let mass = 4.0 / 3.0 * core::f64::consts::PI * 0.125;
        assert!(approx(w.kinetic_energy_f64(), 0.5 * mass, 1e-12));
        assert!(approx(w.solid_volume_f64(), mass, 1e-12));
        assert!(approx(w.max_speed_f64(), 1.0, 1e-12));
        let dt = w.critical_dt_f64();
        assert!(dt.is_finite() && dt > 0.0);
    }

    #[test]
    fn precision_advisory_flags_coarse_f32() {
        let container = ContainerShape::Cylinder {
            radius: 10.0_f32,
            height: 10.0,
            center_xy: [0.0, 0.0],
        };
        let mut w = World::<f32>::new(unit_units(), 6, container);
        let m = w.add_material(Material {
            youngs_mod: 1.0e6,
            poisson: 0.3,
            friction: 0.5,
            rolling_friction: 0.0,
            restitution: 0.5,
            density: 1.0,
        });
        w.add_sphere([0.0, 0.0, 1.0], [0.0; 3], 0.5, m, true);
        assert!(w.precision_advisory(1e-6).is_some());
        assert!(w.precision_advisory(0.5).is_none());
    }

    #[test]
    fn pair_key_orders_indices() {
        let k = PairKey::new(7, 3);
        assert_eq!((k.i, k.j), (3, 7));
        assert_eq!(k, PairKey::new(3, 7));
        let h = ContactHistory::<f32>::default();
        assert_eq!(h.plastic_state, 0.0);
    }
}
