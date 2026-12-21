//! Unit system for non-dimensionalising DEM / sediment-transport quantities.
//!
//! Base scales:
//! - length  `l0` [m]       (e.g. median grain diameter d50)
//! - density `rho0` [kg/m^3] (e.g. grain density)
//! - stress  `e0` [Pa]      (e.g. Young's modulus of the grains)
//!
//! Derived scales:
//! - mass         `m0  = rho0 * l0^3`
//! - time         `t0  = l0 * sqrt(rho0 / e0)`
//! - force        `f0  = e0 * l0^2`
//! - velocity     `v0  = l0 / t0 = sqrt(e0 / rho0)`
//! - acceleration `a0  = l0 / t0^2 = e0 / (rho0 * l0)`
//! - viscosity    `mu0 = l0 * sqrt(rho0 * e0) = e0 * t0`
//! - permeability `k0  = l0^2`

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// 1 Darcy in m^2.
pub const DARCY_TO_M2: f64 = 9.869233e-13;
/// 1 milliDarcy in m^2.
pub const MILLIDARCY_TO_M2: f64 = DARCY_TO_M2 * 1.0e-3;

const MM_TO_M: f64 = 1.0e-3;
const UM_TO_M: f64 = 1.0e-6;
const MPA_TO_PA: f64 = 1.0e6;
const GPA_TO_PA: f64 = 1.0e9;

#[inline]
fn assert_positive_finite(name: &str, v: f64) {
    assert!(
        v.is_finite() && v > 0.0,
        "{name} must be finite and > 0 (got {v})"
    );
}

/// Consistent set of reference scales.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct UnitSystem {
    /// Reference length [m].
    pub l0_m: f64,
    /// Reference density [kg/m^3].
    pub rho0_kg_m3: f64,
    /// Reference stress / modulus [Pa].
    pub e0_pa: f64,
    /// Reference mass [kg].
    pub m0_kg: f64,
    /// Reference time [s].
    pub t0_s: f64,
    /// Reference force [N].
    pub f0_n: f64,
    /// Reference velocity [m/s].
    pub v0_m_s: f64,
    /// Reference acceleration [m/s^2].
    pub a0_m_s2: f64,
}

impl UnitSystem {
    /// Build from base scales in SI units.
    ///
    /// # Panics
    /// Panics if any input is non-finite or <= 0.
    pub fn new(l0_m: f64, rho0_kg_m3: f64, e0_pa: f64) -> Self {
        assert_positive_finite("l0_m", l0_m);
        assert_positive_finite("rho0_kg_m3", rho0_kg_m3);
        assert_positive_finite("e0_pa", e0_pa);

        let m0_kg = rho0_kg_m3 * l0_m.powi(3);
        let t0_s = l0_m * (rho0_kg_m3 / e0_pa).sqrt();
        let f0_n = e0_pa * l0_m * l0_m;
        let v0_m_s = l0_m / t0_s;
        let a0_m_s2 = l0_m / (t0_s * t0_s);

        Self {
            l0_m,
            rho0_kg_m3,
            e0_pa,
            m0_kg,
            t0_s,
            f0_n,
            v0_m_s,
            a0_m_s2,
        }
    }

    /// Build from geology-friendly inputs: d50 [um], grain density [kg/m^3],
    /// Young's modulus [GPa].
    pub fn from_geology(d50_um: f64, rho_kg_m3: f64, youngs_gpa: f64) -> Self {
        Self::new(d50_um * UM_TO_M, rho_kg_m3, youngs_gpa * GPA_TO_PA)
    }

    /// Reference dynamic viscosity [Pa*s]: `mu0 = l0 * sqrt(rho0 * e0)`.
    #[inline]
    pub fn mu0_pa_s(&self) -> f64 {
        self.l0_m * (self.rho0_kg_m3 * self.e0_pa).sqrt()
    }

    /// Reference permeability [m^2]: `k0 = l0^2`.
    #[inline]
    pub fn k0_m2(&self) -> f64 {
        self.l0_m * self.l0_m
    }

    // ---------------------------------------------------------------- length
    #[inline]
    pub fn length_m_to_dimless(&self, x_m: f64) -> f64 {
        x_m / self.l0_m
    }
    #[inline]
    pub fn length_dimless_to_m(&self, x: f64) -> f64 {
        x * self.l0_m
    }
    #[inline]
    pub fn length_mm_to_dimless(&self, x_mm: f64) -> f64 {
        self.length_m_to_dimless(x_mm * MM_TO_M)
    }
    #[inline]
    pub fn length_dimless_to_mm(&self, x: f64) -> f64 {
        self.length_dimless_to_m(x) / MM_TO_M
    }
    #[inline]
    pub fn length_um_to_dimless(&self, x_um: f64) -> f64 {
        self.length_m_to_dimless(x_um * UM_TO_M)
    }
    #[inline]
    pub fn length_dimless_to_um(&self, x: f64) -> f64 {
        self.length_dimless_to_m(x) / UM_TO_M
    }

    // ------------------------------------------------------------------ mass
    #[inline]
    pub fn mass_kg_to_dimless(&self, m_kg: f64) -> f64 {
        m_kg / self.m0_kg
    }
    #[inline]
    pub fn mass_dimless_to_kg(&self, m: f64) -> f64 {
        m * self.m0_kg
    }

    // ------------------------------------------------------------------ time
    #[inline]
    pub fn time_s_to_dimless(&self, t_s: f64) -> f64 {
        t_s / self.t0_s
    }
    #[inline]
    pub fn time_dimless_to_s(&self, t: f64) -> f64 {
        t * self.t0_s
    }

    // -------------------------------------------------------------- velocity
    #[inline]
    pub fn vel_m_s_to_dimless(&self, v_m_s: f64) -> f64 {
        v_m_s / self.v0_m_s
    }
    #[inline]
    pub fn vel_dimless_to_m_s(&self, v: f64) -> f64 {
        v * self.v0_m_s
    }

    // ---------------------------------------------------------- acceleration
    #[inline]
    pub fn accel_m_s2_to_dimless(&self, a_m_s2: f64) -> f64 {
        a_m_s2 / self.a0_m_s2
    }
    #[inline]
    pub fn accel_dimless_to_m_s2(&self, a: f64) -> f64 {
        a * self.a0_m_s2
    }

    // ----------------------------------------------------------------- force
    #[inline]
    pub fn force_n_to_dimless(&self, f_n: f64) -> f64 {
        f_n / self.f0_n
    }
    #[inline]
    pub fn force_dimless_to_n(&self, f: f64) -> f64 {
        f * self.f0_n
    }

    // ---------------------------------------------------------------- stress
    #[inline]
    pub fn stress_pa_to_dimless(&self, s_pa: f64) -> f64 {
        s_pa / self.e0_pa
    }
    #[inline]
    pub fn stress_dimless_to_pa(&self, s: f64) -> f64 {
        s * self.e0_pa
    }
    #[inline]
    pub fn stress_mpa_to_dimless(&self, s_mpa: f64) -> f64 {
        self.stress_pa_to_dimless(s_mpa * MPA_TO_PA)
    }
    #[inline]
    pub fn stress_dimless_to_mpa(&self, s: f64) -> f64 {
        self.stress_dimless_to_pa(s) / MPA_TO_PA
    }
    #[inline]
    pub fn stress_gpa_to_dimless(&self, s_gpa: f64) -> f64 {
        self.stress_pa_to_dimless(s_gpa * GPA_TO_PA)
    }
    #[inline]
    pub fn stress_dimless_to_gpa(&self, s: f64) -> f64 {
        self.stress_dimless_to_pa(s) / GPA_TO_PA
    }

    // --------------------------------------------------------------- density
    #[inline]
    pub fn density_kg_m3_to_dimless(&self, rho_kg_m3: f64) -> f64 {
        rho_kg_m3 / self.rho0_kg_m3
    }
    #[inline]
    pub fn density_dimless_to_kg_m3(&self, rho: f64) -> f64 {
        rho * self.rho0_kg_m3
    }

    // ------------------------------------------------------------- viscosity
    #[inline]
    pub fn viscosity_pa_s_to_dimless(&self, mu_pa_s: f64) -> f64 {
        mu_pa_s / self.mu0_pa_s()
    }
    #[inline]
    pub fn viscosity_dimless_to_pa_s(&self, mu: f64) -> f64 {
        mu * self.mu0_pa_s()
    }

    // ---------------------------------------------------------- permeability
    #[inline]
    pub fn permeability_m2_to_dimless(&self, k_m2: f64) -> f64 {
        k_m2 / self.k0_m2()
    }
    #[inline]
    pub fn permeability_dimless_to_m2(&self, k: f64) -> f64 {
        k * self.k0_m2()
    }
    #[inline]
    pub fn permeability_md_to_dimless(&self, k_md: f64) -> f64 {
        self.permeability_m2_to_dimless(k_md * MILLIDARCY_TO_M2)
    }
    #[inline]
    pub fn permeability_dimless_to_md(&self, k: f64) -> f64 {
        self.permeability_dimless_to_m2(k) / MILLIDARCY_TO_M2
    }
    #[inline]
    pub fn permeability_darcy_to_dimless(&self, k_d: f64) -> f64 {
        self.permeability_m2_to_dimless(k_d * DARCY_TO_M2)
    }
    #[inline]
    pub fn permeability_dimless_to_darcy(&self, k: f64) -> f64 {
        self.permeability_dimless_to_m2(k) / DARCY_TO_M2
    }
}

/// Softened Young's modulus [Pa] such that two equal spheres of diameter
/// `d50_m`, pressed together by one grain's buoyant weight, overlap by
/// `target_overlap_ratio * d50_m` under Hertz contact.
///
/// Assumptions: identical spheres, Poisson ratio neglected (nu = 0), so
/// `E* = E / 2` and `R* = d / 4`. Hertz: `F = (4/3) E* sqrt(R*) delta^(3/2)`,
/// with `F = (rho_s - rho_f) g pi d^3 / 6` and `delta = r d`, giving
///
/// `E = pi (rho_s - rho_f) g d / (2 r^(3/2))`.
///
/// # Panics
/// Panics if `d50_m`, `g`, `target_overlap_ratio` or `rho_s - rho_f` are not
/// finite and > 0.
pub fn auto_softened_modulus(
    d50_m: f64,
    rho_s: f64,
    rho_f: f64,
    g: f64,
    target_overlap_ratio: f64,
) -> f64 {
    assert_positive_finite("d50_m", d50_m);
    assert_positive_finite("g", g);
    assert_positive_finite("target_overlap_ratio", target_overlap_ratio);
    let drho = rho_s - rho_f;
    assert_positive_finite("rho_s - rho_f", drho);

    PI * drho * g * d50_m / (2.0 * target_overlap_ratio.powf(1.5))
}

/// Ferguson & Church (2004) settling velocity [m/s]:
///
/// `w = R g D^2 / (C1 nu + sqrt(0.75 C2 R g D^3))`, `R = (rho_s - rho_f) / rho_f`.
///
/// Typical constants: smooth spheres `C1 = 18, C2 = 0.4`;
/// natural sand `C1 = 18, C2 = 1.0`; angular grains `C1 = 24, C2 = 1.2`.
/// Returns a negative velocity (rising) when `rho_s < rho_f`.
pub fn ferguson_church_terminal_velocity(
    d_m: f64,
    rho_s: f64,
    rho_f: f64,
    nu_m2_s: f64,
    g: f64,
    c1: f64,
    c2: f64,
) -> f64 {
    assert_positive_finite("d_m", d_m);
    assert_positive_finite("rho_f", rho_f);
    assert_positive_finite("nu_m2_s", nu_m2_s);
    assert_positive_finite("g", g);
    assert_positive_finite("c1", c1);
    assert!(c2.is_finite() && c2 >= 0.0, "c2 must be finite and >= 0 (got {c2})");

    let r = (rho_s - rho_f) / rho_f;
    let r_abs = r.abs();
    let num = r_abs * g * d_m * d_m;
    let den = c1 * nu_m2_s + (0.75 * c2 * r_abs * g * d_m.powi(3)).sqrt();
    num / den * r.signum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
    }

    fn sand() -> UnitSystem {
        UnitSystem::from_geology(200.0, 2650.0, 70.0)
    }

    #[test]
    fn from_geology_base_scales() {
        let u = sand();
        assert!(close(u.l0_m, 200.0e-6, 1e-12));
        assert!(close(u.rho0_kg_m3, 2650.0, 1e-12));
        assert!(close(u.e0_pa, 70.0e9, 1e-12));
        let u2 = UnitSystem::new(200.0e-6, 2650.0, 70.0e9);
        assert!(close(u.t0_s, u2.t0_s, 1e-14));
        assert!(close(u.f0_n, u2.f0_n, 1e-14));
    }

    #[test]
    fn derived_scales_consistent() {
        let u = sand();
        assert!(close(u.m0_kg, u.rho0_kg_m3 * u.l0_m.powi(3), 1e-12));
        assert!(close(u.v0_m_s, u.l0_m / u.t0_s, 1e-12));
        assert!(close(u.v0_m_s, (u.e0_pa / u.rho0_kg_m3).sqrt(), 1e-12));
        assert!(close(u.a0_m_s2, u.v0_m_s / u.t0_s, 1e-12));
        assert!(close(u.f0_n, u.m0_kg * u.a0_m_s2, 1e-12));
        assert!(close(u.f0_n, u.e0_pa * u.l0_m * u.l0_m, 1e-12));
        assert!(close(u.mu0_pa_s(), u.e0_pa * u.t0_s, 1e-12));
    }

    #[test]
    fn roundtrips() {
        let u = sand();
        let x = 1.234;
        assert!(close(u.length_dimless_to_m(u.length_m_to_dimless(x)), x, 1e-12));
        assert!(close(u.length_dimless_to_mm(u.length_mm_to_dimless(x)), x, 1e-12));
        assert!(close(u.length_dimless_to_um(u.length_um_to_dimless(x)), x, 1e-12));
        assert!(close(u.mass_dimless_to_kg(u.mass_kg_to_dimless(x)), x, 1e-12));
        assert!(close(u.time_dimless_to_s(u.time_s_to_dimless(x)), x, 1e-12));
        assert!(close(u.vel_dimless_to_m_s(u.vel_m_s_to_dimless(x)), x, 1e-12));
        assert!(close(u.accel_dimless_to_m_s2(u.accel_m_s2_to_dimless(x)), x, 1e-12));
        assert!(close(u.force_dimless_to_n(u.force_n_to_dimless(x)), x, 1e-12));
        assert!(close(u.stress_dimless_to_pa(u.stress_pa_to_dimless(x)), x, 1e-12));
        assert!(close(u.stress_dimless_to_mpa(u.stress_mpa_to_dimless(x)), x, 1e-12));
        assert!(close(u.stress_dimless_to_gpa(u.stress_gpa_to_dimless(x)), x, 1e-12));
        assert!(close(u.density_dimless_to_kg_m3(u.density_kg_m3_to_dimless(x)), x, 1e-12));
        assert!(close(u.viscosity_dimless_to_pa_s(u.viscosity_pa_s_to_dimless(x)), x, 1e-12));
        assert!(close(u.permeability_dimless_to_m2(u.permeability_m2_to_dimless(x)), x, 1e-12));
        assert!(close(u.permeability_dimless_to_md(u.permeability_md_to_dimless(x)), x, 1e-12));
        assert!(close(u.permeability_dimless_to_darcy(u.permeability_darcy_to_dimless(x)), x, 1e-12));
    }

    #[test]
    fn unit_prefixes() {
        let u = sand();
        assert!(close(u.length_um_to_dimless(200.0), 1.0, 1e-12));
        assert!(close(u.length_mm_to_dimless(0.2), 1.0, 1e-12));
        assert!(close(u.stress_gpa_to_dimless(70.0), 1.0, 1e-12));
        assert!(close(u.stress_mpa_to_dimless(70_000.0), 1.0, 1e-12));
        assert!(close(
            u.permeability_darcy_to_dimless(1.0),
            u.permeability_md_to_dimless(1000.0),
            1e-12
        ));
        assert!(close(
            u.permeability_dimless_to_m2(u.permeability_darcy_to_dimless(1.0)),
            DARCY_TO_M2,
            1e-12
        ));
    }

    #[test]
    fn serde_roundtrip() {
        let u = sand();
        let s = serde_json::to_string(&u).unwrap();
        let back: UnitSystem = serde_json::from_str(&s).unwrap();
        assert!(close(u.l0_m, back.l0_m, 1e-14));
        assert!(close(u.t0_s, back.t0_s, 1e-14));
        assert!(close(u.a0_m_s2, back.a0_m_s2, 1e-14));
    }

    #[test]
    #[should_panic]
    fn new_rejects_nonpositive() {
        let _ = UnitSystem::new(0.0, 2650.0, 1e9);
    }

    #[test]
    fn softened_modulus_recovers_target_overlap() {
        let (d, rho_s, rho_f, g, r) = (2.0e-4, 2650.0, 1000.0, 9.81, 0.005);
        let e = auto_softened_modulus(d, rho_s, rho_f, g, r);
        assert!(e > 0.0);
        // Invert Hertz with E* = E/2, R* = d/4.
        let f = (rho_s - rho_f) * g * PI * d.powi(3) / 6.0;
        let e_star = e / 2.0;
        let delta = (3.0 * f / (4.0 * e_star * (d / 4.0).sqrt())).powf(2.0 / 3.0);
        assert!(close(delta / d, r, 1e-10));
        // Smaller target overlap -> stiffer.
        assert!(auto_softened_modulus(d, rho_s, rho_f, g, r / 10.0) > e);
    }

    #[test]
    fn ferguson_church_stokes_limit() {
        // Very fine grain: drag term dominates -> Stokes law.
        let (d, rho_s, rho_f, nu, g) = (1.0e-6, 2650.0, 1000.0, 1.0e-6, 9.81);
        let w = ferguson_church_terminal_velocity(d, rho_s, rho_f, nu, g, 18.0, 1.0);
        let r = (rho_s - rho_f) / rho_f;
        let stokes = r * g * d * d / (18.0 * nu);
        assert!(close(w, stokes, 1e-3));
    }

    #[test]
    fn ferguson_church_coarse_limit() {
        // Very coarse grain: inertial term dominates -> sqrt(4 R g D / (3 C2)).
        let (d, rho_s, rho_f, nu, g, c2) = (0.1, 2650.0, 1000.0, 1.0e-6, 9.81, 1.0);
        let w = ferguson_church_terminal_velocity(d, rho_s, rho_f, nu, g, 18.0, c2);
        let r = (rho_s - rho_f) / rho_f;
        let inertial = (4.0 * r * g * d / (3.0 * c2)).sqrt();
        assert!(close(w, inertial, 1e-2));
    }

    #[test]
    fn ferguson_church_sand_and_buoyant() {
        // 200 um quartz in water: roughly 2-3 cm/s for natural grains.
        let w = ferguson_church_terminal_velocity(200e-6, 2650.0, 1000.0, 1.0e-6, 9.81, 18.0, 1.0);
        assert!(w > 0.015 && w < 0.035, "w = {w}");
        // Lighter than fluid -> rises.
        let w_up = ferguson_church_terminal_velocity(200e-6, 900.0, 1000.0, 1.0e-6, 9.81, 18.0, 1.0);
        assert!(w_up < 0.0);
    }
}
