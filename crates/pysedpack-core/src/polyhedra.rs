//! CPU-only convex sphero-polyhedra (Minkowski sum of convex hull + rounding sphere).
//!
//! Each grain is represented by a convex hull of local vertices centered at the
//! center of mass, inflated by a rounding radius `r_round` (~10% of equivalent
//! diameter). Contact detection uses GJK closest-points on the core hulls plus
//! EPA when core hulls penetrate.

use std::collections::HashMap;

use crate::state::{BoundaryMode, ContainerShape, Material, Real};

thread_local! {
    static WALL_VIRIAL: std::cell::Cell<[f64; 6]> = const { std::cell::Cell::new([0.0; 6]) };
}

// ---------------------------------------------------------------------------
// Quaternion & 3D vector helpers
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

/// Rotate vector `v` by unit quaternion `q = [w, x, y, z]`.
#[inline]
pub fn quat_rotate<R: Real>(q: [R; 4], v: [R; 3]) -> [R; 3] {
    let qv = [q[1], q[2], q[3]];
    let t = v_scale(v_cross(qv, v), R::TWO);
    v_add(v_add(v, v_scale(t, q[0])), v_cross(qv, t))
}

/// Rotate vector `v` by conjugate of unit quaternion `q`.
#[inline]
pub fn quat_rotate_inv<R: Real>(q: [R; 4], v: [R; 3]) -> [R; 3] {
    quat_rotate([q[0], -q[1], -q[2], -q[3]], v)
}

#[inline]
pub fn quat_normalize<R: Real>(q: [R; 4]) -> [R; 4] {
    let n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if n2 <= R::from_f64(1e-24) {
        return [R::ONE, R::ZERO, R::ZERO, R::ZERO];
    }
    let inv = R::ONE / n2.sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

/// Integrate unit quaternion with world-space angular velocity `omega` over `dt`.
#[inline]
pub fn quat_integrate<R: Real>(q: [R; 4], omega: [R; 3], dt: R) -> [R; 4] {
    let half_dt = R::HALF * dt;
    let dq = [
        -omega[0] * q[1] - omega[1] * q[2] - omega[2] * q[3],
        omega[0] * q[0] + omega[1] * q[3] - omega[2] * q[2],
        omega[1] * q[0] + omega[2] * q[1] - omega[0] * q[3],
        omega[2] * q[0] + omega[0] * q[2] - omega[1] * q[1],
    ];
    quat_normalize([
        q[0] + dq[0] * half_dt,
        q[1] + dq[1] * half_dt,
        q[2] + dq[2] * half_dt,
        q[3] + dq[3] * half_dt,
    ])
}

/// Apply world-frame inverse inertia tensor `R * diag(inv_i_body) * R^T` to `tau`.
#[inline]
fn apply_world_inv_inertia<R: Real>(q: [R; 4], inv_i_body: [R; 3], tau: [R; 3]) -> [R; 3] {
    let tb = quat_rotate_inv(q, tau);
    let ab = [
        tb[0] * inv_i_body[0],
        tb[1] * inv_i_body[1],
        tb[2] * inv_i_body[2],
    ];
    quat_rotate(q, ab)
}

// ---------------------------------------------------------------------------
// SpheroPolyhedron
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct SpheroPolyhedron<R: Real> {
    pub vertices_local: Vec<[R; 3]>,
    pub rounding_radius: R,
    pub bounding_radius: R,
    pub eq_radius: R,
    pub pos: [R; 3],
    pub quat: [R; 4],
    pub vel: [R; 3],
    pub omega: [R; 3],
    pub force: [R; 3],
    pub torque: [R; 3],
    pub inv_mass: R,
    pub inv_inertia_body: [R; 3],
    pub mat_id: u16,
    pub active: bool,
}

impl<R: Real> SpheroPolyhedron<R> {
    /// Furthest point on the core convex hull (without rounding) in world direction `dir`.
    pub fn support_core(&self, dir: [R; 3]) -> [R; 3] {
        if self.vertices_local.is_empty() {
            return self.pos;
        }
        let dir_local = quat_rotate_inv(self.quat, dir);
        let mut best_v = self.vertices_local[0];
        let mut best_d = v_dot(best_v, dir_local);
        for &v in &self.vertices_local[1..] {
            let d = v_dot(v, dir_local);
            if d > best_d {
                best_d = d;
                best_v = v;
            }
        }
        v_add(self.pos, quat_rotate(self.quat, best_v))
    }

    /// Furthest point on the rounded sphero-polyhedron in world direction `dir`.
    pub fn support_world(&self, dir: [R; 3]) -> [R; 3] {
        let core = self.support_core(dir);
        let n = v_norm(dir);
        if n <= R::from_f64(1e-18) {
            return core;
        }
        v_add(core, v_scale(dir, self.rounding_radius / n))
    }

    /// Approximate solid volume (m^3 or dimensionless) from equivalent radius.
    #[inline]
    pub fn volume_f64(&self) -> f64 {
        let r = self.eq_radius.to_f64();
        (4.0 / 3.0) * core::f64::consts::PI * r * r * r
    }
}

// ---------------------------------------------------------------------------
// GJK + EPA contact detection (generated by Opus 5.5)
// ---------------------------------------------------------------------------

mod gjk_epa {
use crate::state::Real;
use super::SpheroPolyhedron;
use core::cmp::Ordering;


const MAX_ITERS: usize = 24;

/// Contact between two spheropolyhedra. `normal` points from `b` toward `a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolyContact<R: Real> {
    pub normal: [R; 3],
    pub overlap: R,
    pub point: [R; 3],
}

type V<R> = [R; 3];


#[derive(Clone, Copy)]
struct Vert<R: Real> {
    w: V<R>,
    pa: V<R>,
    pb: V<R>,
}

#[inline] fn sub<R: Real>(a: V<R>, b: V<R>) -> V<R> { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline] fn add<R: Real>(a: V<R>, b: V<R>) -> V<R> { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline] fn scale<R: Real>(a: V<R>, s: R) -> V<R> { [a[0] * s, a[1] * s, a[2] * s] }
#[inline] fn neg<R: Real>(a: V<R>) -> V<R> { [-a[0], -a[1], -a[2]] }
#[inline] fn dot<R: Real>(a: V<R>, b: V<R>) -> R { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline] fn cross<R: Real>(a: V<R>, b: V<R>) -> V<R> {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn support<R: Real>(a: &SpheroPolyhedron<R>, b: &SpheroPolyhedron<R>, d: V<R>) -> Vert<R> {
    let (pa, pb) = (a.support_core(d), b.support_core(neg(d)));
    Vert { w: sub(pa, pb), pa, pb }
}

fn weighted<R: Real>(s: &[Vert<R>], l: &[R], f: impl Fn(&Vert<R>) -> V<R>) -> V<R> {
    s.iter().zip(l).fold([R::ZERO; 3], |acc, (v, &w)| add(acc, scale(f(v), w)))
}

fn mid_point<R: Real>(pa: V<R>, pb: V<R>, n: V<R>, ra: R, rb: R) -> V<R> {
    let half = R::ONE / (R::ONE + R::ONE);
    scale(add(sub(pa, scale(n, ra)), add(pb, scale(n, rb))), half)
}

/// Gaussian elimination with partial pivoting on an n x (n+1) augmented matrix.
fn solve<R: Real>(mut m: [[R; 4]; 3], n: usize) -> Option<[R; 3]> {
    let thr = (0..n).fold(R::ZERO, |s, i| s + m[i][i].abs()) * R::EPSILON.sqrt();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[i][c].abs().partial_cmp(&m[j][c].abs()).unwrap_or(Ordering::Equal))?;
        if m[p][c].abs() <= thr { return None; }
        m.swap(c, p);
        for r in (0..n).filter(|&r| r != c) {
            let f = m[r][c] / m[c][c];
            for k in c..=n { m[r][k] = m[r][k] - f * m[c][k]; }
        }
    }
    let mut x = [R::ZERO; 3];
    for i in 0..n { x[i] = m[i][n] / m[i][i]; }
    Some(x)
}

/// Closest point of the simplex to the origin: (point, barycentric weights, support mask).
fn closest_on_simplex<R: Real>(s: &[Vert<R>]) -> Option<(V<R>, [R; 4], u8)> {
    let n = s.len();
    let mut best: Option<(R, V<R>, [R; 4], u8)> = None;
    for mask in 1u8..(1u8 << n) {
        let (mut idx, mut k) = ([0usize; 4], 0);
        for i in 0..n { if (mask >> i) & 1 == 1 { idx[k] = i; k += 1; } }
        let o = s[idx[0]].w;
        let mut m = [[R::ZERO; 4]; 3];
        for i in 1..k {
            let ei = sub(s[idx[i]].w, o);
            for j in 1..k { m[i - 1][j - 1] = dot(ei, sub(s[idx[j]].w, o)); }
            m[i - 1][k - 1] = -dot(ei, o);
        }
        let mu = if k > 1 { match solve(m, k - 1) { Some(x) => x, None => continue } } else { [R::ZERO; 3] };
        let (mut lam, mut l0, mut ok) = ([R::ZERO; 4], R::ONE, true);
        for i in 1..k { ok &= mu[i - 1] > R::ZERO; lam[idx[i]] = mu[i - 1]; l0 = l0 - mu[i - 1]; }
        if !ok || l0 <= R::ZERO { continue; }
        lam[idx[0]] = l0;
        let p = (0..n).fold([R::ZERO; 3], |acc, i| add(acc, scale(s[i].w, lam[i])));
        let d2 = dot(p, p);
        if best.map_or(true, |b| d2 < b.0) { best = Some((d2, p, lam, mask)); }
    }
    best.map(|(_, p, l, m)| (p, l, m))
}

fn adds_rank<R: Real>(v: &[Vert<R>], w: V<R>, tol: R) -> bool {
    let q = sub(w, v[0].w);
    let e = |i: usize| sub(v[i].w, v[0].w);
    let m = match v.len() {
        1 => dot(q, q).sqrt(),
        2 => { let c = cross(e(1), q); dot(c, c).sqrt() }
        _ => dot(cross(e(1), e(2)), q).abs(),
    };
    m > tol
}

/// Outward unit normal (relative to interior point `c`) and plane distance from origin.
fn plane<R: Real>(v: &[Vert<R>], f: &[usize; 3], c: V<R>, tol: R) -> Option<(V<R>, R)> {
    let a = v[f[0]].w;
    let n = cross(sub(v[f[1]].w, a), sub(v[f[2]].w, a));
    let len = dot(n, n).sqrt();
    if len <= tol * tol { return None; }
    let mut n = scale(n, R::ONE / len);
    if dot(n, sub(a, c)) < R::ZERO { n = neg(n); }
    Some((n, dot(n, a)))
}

#[derive(Clone, Copy)]
struct EpaFace<R: Real> {
    idx: [usize; 3],
    n: V<R>,
    dist: R,
}

fn epa<R: Real>(
    a: &SpheroPolyhedron<R>, b: &SpheroPolyhedron<R>, init: &[Vert<R>], tol: R,
) -> Option<(V<R>, R, V<R>, V<R>)> {
    let (o, z) = (R::ONE, R::ZERO);
    let axes = [[o, z, z], [z, o, z], [z, z, o]];
    let mut verts: Vec<Vert<R>> = Vec::with_capacity(32);
    verts.extend_from_slice(init);
    while verts.len() < 4 {
        let mut dirs: [V<R>; 6] = [[z; 3]; 6];
        let mut n_dirs = 0usize;
        let e1 = verts.get(1).map(|v| sub(v.w, verts[0].w));
        match (verts.len(), e1) {
            (3, Some(e1)) => {
                dirs[n_dirs] = cross(e1, sub(verts[2].w, verts[0].w));
                n_dirs += 1;
            }
            (2, Some(e1)) => {
                for &ax in &axes {
                    dirs[n_dirs] = cross(e1, ax);
                    n_dirs += 1;
                }
            }
            _ => {}
        }
        for &ax in &axes {
            if n_dirs < dirs.len() {
                dirs[n_dirs] = ax;
                n_dirs += 1;
            }
        }
        let mut found = None;
        'search: for &d in &dirs[..n_dirs] {
            for cand_d in [d, neg(d)] {
                let w = support(a, b, cand_d);
                if adds_rank(&verts, w.w, tol) {
                    found = Some(w);
                    break 'search;
                }
            }
        }
        verts.push(found?);
    }
    let quarter = o / (o + o + o + o);
    let c = scale(verts.iter().fold([z; 3], |acc, v| add(acc, v.w)), quarter);
    let mut faces: Vec<EpaFace<R>> = Vec::with_capacity(64);
    for f in [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]] {
        if let Some((n, dist)) = plane(&verts, &f, c, tol) {
            faces.push(EpaFace { idx: f, n, dist });
        }
    }
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(32);
    let mut best = None;
    for _ in 0..MAX_ITERS {
        let best_face = *faces.iter()
            .min_by(|x, y| x.dist.partial_cmp(&y.dist).unwrap_or(Ordering::Equal))?;
        let (n, dist) = (best_face.n, best_face.dist);
        best = Some((best_face.idx, n, dist));
        let w = support(a, b, n);
        if dot(w.w, n) - dist <= tol * (o + dist.abs()) { break; }
        let wi = verts.len();
        verts.push(w);
        edges.clear();
        faces.retain(|f| {
            let visible = dot(f.n, w.w) - f.dist > tol;
            if visible {
                let idx = f.idx;
                for (p, q) in [(idx[0], idx[1]), (idx[1], idx[2]), (idx[2], idx[0])] {
                    let e = (p.min(q), p.max(q));
                    match edges.iter().position(|&x| x == e) {
                        Some(k) => { edges.swap_remove(k); }
                        None => edges.push(e),
                    }
                }
            }
            !visible
        });
        for &(p, q) in &edges {
            let f = [p, q, wi];
            if let Some((fn_, fd)) = plane(&verts, &f, c, tol) {
                faces.push(EpaFace { idx: f, n: fn_, dist: fd });
            }
        }
        if faces.is_empty() { break; }
    }
    let (f, n, dist) = best?;
    let (va, vb, vc) = (verts[f[0]].w, verts[f[1]].w, verts[f[2]].w);
    let (v0, v1, v2) = (sub(vb, va), sub(vc, va), sub(scale(n, dist), va));
    let (d00, d01, d11) = (dot(v0, v0), dot(v0, v1), dot(v1, v1));
    let (d20, d21) = (dot(v2, v0), dot(v2, v1));
    let den = d00 * d11 - d01 * d01;
    if den.abs() <= R::EPSILON { return None; }
    let (bv, bw) = ((d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den);
    let l = [o - bv - bw, bv, bw];
    let tri = [verts[f[0]], verts[f[1]], verts[f[2]]];
    Some((neg(n), dist.max(z), weighted(&tri, &l, |v| v.pa), weighted(&tri, &l, |v| v.pb)))
}

/// Centroid-normal fallback: separate along the line between body centers.
fn fallback<R: Real>(a: &SpheroPolyhedron<R>, b: &SpheroPolyhedron<R>, tol: R) -> (V<R>, R, V<R>, V<R>) {
    let d = sub(a.pos, b.pos);
    let l = dot(d, d).sqrt();
    let n = if l > tol { scale(d, R::ONE / l) } else { [R::ZERO, R::ZERO, R::ONE] };
    let (pa, pb) = (a.support_core(neg(n)), b.support_core(n));
    (n, dot(sub(pb, pa), n).max(R::ZERO), pa, pb)
}

pub fn detect_poly_contact<R: Real>(a: &SpheroPolyhedron<R>, b: &SpheroPolyhedron<R>) -> Option<PolyContact<R>> {
    let dc = sub(a.pos, b.pos);
    let dc2 = dot(dc, dc);
    let r_sum = a.bounding_radius + b.bounding_radius;
    if !(dc2 < r_sum * r_sum) { return None; }
    let (ra, rb) = (a.rounding_radius, b.rounding_radius);
    let tol = R::EPSILON.sqrt();
    let tol2 = tol * tol;

    let zero_v = Vert { w: [R::ZERO; 3], pa: [R::ZERO; 3], pb: [R::ZERO; 3] };
    let mut simplex = [zero_v; 4];
    let mut s_len = 0usize;
    let mut lam = [R::ZERO; 4];
    let mut v = if dc2 > tol2 { dc } else { [R::ONE, R::ZERO, R::ZERO] };
    let mut overlap = false;
    for _ in 0..MAX_ITERS {
        let w = support(a, b, neg(v));
        let vv = dot(v, v);
        if s_len > 0 && vv - dot(v, w.w) <= tol * vv { break; }
        if simplex[..s_len].iter().any(|s| { let e = sub(s.w, w.w); dot(e, e) <= tol2 }) { break; }
        simplex[s_len] = w;
        s_len += 1;
        let Some((p, l, mask)) = closest_on_simplex(&simplex[..s_len]) else { break };
        let mut ns = [zero_v; 4];
        let mut nl = [R::ZERO; 4];
        let mut ns_len = 0usize;
        for i in 0..s_len {
            if (mask >> i) & 1 == 1 {
                nl[ns_len] = l[i];
                ns[ns_len] = simplex[i];
                ns_len += 1;
            }
        }
        simplex = ns;
        s_len = ns_len;
        lam = nl;
        v = p;
        if dot(v, v) <= tol2 || s_len == 4 { overlap = true; break; }
    }

    if !overlap {
        let pa = weighted(&simplex[..s_len], &lam[..s_len], |s| s.pa);
        let pb = weighted(&simplex[..s_len], &lam[..s_len], |s| s.pb);
        let diff = sub(pa, pb);
        let d = dot(diff, diff).sqrt();
        if d > tol {
            if d >= ra + rb { return None; }
            let n = scale(diff, R::ONE / d);
            return Some(PolyContact { normal: n, overlap: ra + rb - d, point: mid_point(pa, pb, n, ra, rb) });
        }
    }

    let (n, depth, pa, pb) = epa(a, b, &simplex[..s_len], tol).unwrap_or_else(|| fallback(a, b, tol));
    Some(PolyContact { normal: n, overlap: depth + ra + rb, point: mid_point(pa, pb, n, ra, rb) })
}
}

pub use gjk_epa::{detect_poly_contact, PolyContact};

// ---------------------------------------------------------------------------
// Shape constructors
// ---------------------------------------------------------------------------

fn build_body<R: Real>(
    mut vertices_local: Vec<[R; 3]>,
    rounding_radius: R,
    eq_radius: R,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    // Center vertices at their mean
    if !vertices_local.is_empty() {
        let inv_n = 1.0 / vertices_local.len() as f64;
        let mut c = [0.0f64; 3];
        for v in &vertices_local {
            c[0] += v[0].to_f64() * inv_n;
            c[1] += v[1].to_f64() * inv_n;
            c[2] += v[2].to_f64() * inv_n;
        }
        for v in &mut vertices_local {
            v[0] -= R::from_f64(c[0]);
            v[1] -= R::from_f64(c[1]);
            v[2] -= R::from_f64(c[2]);
        }
    }

    let mut max_r = 0.0f64;
    let mut ex = [0.0f64; 3];
    for v in &vertices_local {
        let x = v[0].to_f64();
        let y = v[1].to_f64();
        let z = v[2].to_f64();
        max_r = max_r.max((x * x + y * y + z * z).sqrt());
        ex[0] = ex[0].max(x.abs());
        ex[1] = ex[1].max(y.abs());
        ex[2] = ex[2].max(z.abs());
    }
    let rr = rounding_radius.to_f64().max(0.0);
    let bounding_radius = R::from_f64(max_r + rr);

    let r_eq = eq_radius.to_f64().max(1e-9);
    let vol = (4.0 / 3.0) * core::f64::consts::PI * r_eq * r_eq * r_eq;
    let mass = mat.density.to_f64() * vol;
    let (inv_mass, inv_inertia_body) = if mass.is_finite() && mass > 0.0 {
        // Approximate principal inertias from bounding box extents inflated by rounding
        let ax = (ex[0] + rr).max(0.5 * r_eq);
        let ay = (ex[1] + rr).max(0.5 * r_eq);
        let az = (ex[2] + rr).max(0.5 * r_eq);
        let ix = 0.2 * mass * (ay * ay + az * az);
        let iy = 0.2 * mass * (ax * ax + az * az);
        let iz = 0.2 * mass * (ax * ax + ay * ay);
        (
            R::from_f64(1.0 / mass),
            [
                R::from_f64(1.0 / ix.max(1e-24)),
                R::from_f64(1.0 / iy.max(1e-24)),
                R::from_f64(1.0 / iz.max(1e-24)),
            ],
        )
    } else {
        (R::ZERO, [R::ZERO; 3])
    };

    SpheroPolyhedron {
        vertices_local,
        rounding_radius: R::from_f64(rr),
        bounding_radius,
        eq_radius: R::from_f64(r_eq),
        pos,
        quat: [R::ONE, R::ZERO, R::ZERO, R::ZERO],
        vel: [R::ZERO; 3],
        omega: [R::ZERO; 3],
        force: [R::ZERO; 3],
        torque: [R::ZERO; 3],
        inv_mass,
        inv_inertia_body,
        mat_id,
        active: true,
    }
}

/// Construct a Minkowski-rounded cuboid with core half-extents `half_extents`.
pub fn make_cuboid<R: Real>(
    half_extents: [R; 3],
    rounding_radius: R,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    let (hx, hy, hz) = (half_extents[0], half_extents[1], half_extents[2]);
    let mut verts = Vec::with_capacity(8);
    for &sx in &[-R::ONE, R::ONE] {
        for &sy in &[-R::ONE, R::ONE] {
            for &sz in &[-R::ONE, R::ONE] {
                verts.push([sx * hx, sy * hy, sz * hz]);
            }
        }
    }
    let rr = rounding_radius.to_f64().max(0.0);
    let a = 2.0 * hx.to_f64();
    let b = 2.0 * hy.to_f64();
    let c = 2.0 * hz.to_f64();
    // Exact Minkowski sum volume of box + sphere(r): abc + 2r(ab+bc+ca) + pi*r^2(a+b+c) + 4/3 pi r^3
    let vol = a * b * c
        + 2.0 * rr * (a * b + b * c + c * a)
        + core::f64::consts::PI * rr * rr * (a + b + c)
        + (4.0 / 3.0) * core::f64::consts::PI * rr * rr * rr;
    let eq_r = (3.0 * vol / (4.0 * core::f64::consts::PI)).cbrt();
    build_body(verts, rounding_radius, R::from_f64(eq_r), pos, mat, mat_id)
}

/// Construct a Minkowski-rounded regular octahedron with core vertex distance `radius`.
pub fn make_octahedron<R: Real>(
    radius: R,
    rounding_radius: R,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    let verts = vec![
        [radius, R::ZERO, R::ZERO],
        [-radius, R::ZERO, R::ZERO],
        [R::ZERO, radius, R::ZERO],
        [R::ZERO, -radius, R::ZERO],
        [R::ZERO, R::ZERO, radius],
        [R::ZERO, R::ZERO, -radius],
    ];
    let rc = radius.to_f64();
    let rr = rounding_radius.to_f64().max(0.0);
    // Steiner formula for the Minkowski sum of a regular octahedron (core vertex distance rc)
    // and a sphere of radius rr: V + A*r + M*r^2 + 4/3 pi r^3, with A = 4 sqrt(3) rc^2 and
    // edge term M = 6 sqrt(2) rc * acos(1/3) (12 edges of length sqrt(2) rc, exterior dihedral acos(1/3)).
    let vol = (4.0 / 3.0) * rc * rc * rc
        + 4.0 * 3.0_f64.sqrt() * rc * rc * rr
        + 6.0 * 2.0_f64.sqrt() * (1.0_f64 / 3.0).acos() * rc * rr * rr
        + (4.0 / 3.0) * core::f64::consts::PI * rr * rr * rr;
    let eq_r = (3.0 * vol / (4.0 * core::f64::consts::PI)).cbrt();
    build_body(verts, rounding_radius, R::from_f64(eq_r), pos, mat, mat_id)
}

fn xorshift64(state: &mut u64) -> f64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x as f64) / (u64::MAX as f64)
}

/// Construct an angular sedimentary clast with `rounding_fraction` (~0.10 of `2*eq_radius`).
pub fn make_angular_clast<R: Real>(
    eq_radius: R,
    rounding_fraction: R,
    n_vertices: usize,
    seed: u64,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    let n = n_vertices.clamp(6, 32);
    let mut rng = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let r_eq = eq_radius.to_f64().max(1e-6);
    let r_round = (rounding_fraction.to_f64().clamp(0.01, 0.45)) * (2.0 * r_eq);
    let r_core = (r_eq - r_round).max(0.2 * r_eq);

    // Fibonacci sphere directions with deterministic radial jitter
    let golden = core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut verts = Vec::with_capacity(n);
    for k in 0..n {
        let y = 1.0 - (k as f64 + 0.5) * 2.0 / (n as f64);
        let rad = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden * (k as f64) + 0.35 * (xorshift64(&mut rng) - 0.5);
        let jitter = 0.78 + 0.44 * xorshift64(&mut rng);
        let r = r_core * jitter;
        verts.push([
            R::from_f64(r * rad * theta.cos()),
            R::from_f64(r * y),
            R::from_f64(r * rad * theta.sin()),
        ]);
    }
    build_body(verts, R::from_f64(r_round), eq_radius, pos, mat, mat_id)
}


// ---------------------------------------------------------------------------
// Geological habits: true convex polyhedra (flat faces, real edges)
// ---------------------------------------------------------------------------

/// Shoelace-based convex hull of 2D points (monotone chain), CCW order.
fn hull2d(pts: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let mut p: Vec<(f64, f64)> = pts.to_vec();
    p.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    };
    let mut lower: Vec<(f64, f64)> = Vec::new();
    for &q in &p {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], q) <= 0.0 {
            lower.pop();
        }
        lower.push(q);
    }
    let mut upper: Vec<(f64, f64)> = Vec::new();
    for &q in p.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], q) <= 0.0 {
            upper.pop();
        }
        upper.push(q);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Convex hull volume (divergence theorem over triangulated hull faces).
fn hull_volume(verts: &[[f64; 3]]) -> f64 {
    use std::collections::HashMap;
    let n = verts.len();
    if n < 4 {
        return 0.0;
    }
    let mut c = [0.0f64; 3];
    for v in verts {
        for k in 0..3 {
            c[k] += v[k] / n as f64;
        }
    }
    let diag = {
        let mut d: f64 = 0.0;
        for v in verts {
            let r = ((v[0] - c[0]).powi(2) + (v[1] - c[1]).powi(2) + (v[2] - c[2]).powi(2)).sqrt();
            d = d.max(r);
        }
        d.max(1e-12)
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut planes: Vec<([f64; 3], f64, usize)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let nrm = cross(sub(verts[j], verts[i]), sub(verts[k], verts[i]));
                let len = dot(nrm, nrm).sqrt();
                if len < 1e-12 * diag * diag {
                    continue;
                }
                let mut nn = [nrm[0] / len, nrm[1] / len, nrm[2] / len];
                let mut d = dot(nn, verts[i]);
                let (mut pos, mut neg) = (false, false);
                for v in verts {
                    let s = dot(nn, *v) - d;
                    if s > 1e-9 * diag {
                        pos = true;
                    }
                    if s < -1e-9 * diag {
                        neg = true;
                    }
                }
                if pos && neg {
                    continue;
                }
                if pos {
                    nn = [-nn[0], -nn[1], -nn[2]];
                    d = -d;
                }
                let dup = planes.iter().any(|(m, e, _)| {
                    dot(*m, nn) > 1.0 - 1e-9 && (e - d).abs() < 1e-9 * diag
                });
                if !dup {
                    planes.push((nn, d, i));
                }
            }
        }
    }
    // Group coplanar vertices per plane, order them around the face centroid, fan-triangulate.
    let mut vol = 0.0;
    let mut seen: HashMap<Vec<usize>, ()> = HashMap::new();
    for (nn, d, _) in &planes {
        let ids: Vec<usize> = (0..n)
            .filter(|&q| (dot(*nn, verts[q]) - d).abs() <= 1e-7 * diag)
            .collect();
        if ids.len() < 3 || seen.contains_key(&ids) {
            continue;
        }
        seen.insert(ids.clone(), ());
        let mut fc = [0.0f64; 3];
        for &q in &ids {
            for k in 0..3 {
                fc[k] += verts[q][k] / ids.len() as f64;
            }
        }
        // Build in-plane basis
        let helper = if nn[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let mut u = cross(*nn, helper);
        let ul = dot(u, u).sqrt();
        u = [u[0] / ul, u[1] / ul, u[2] / ul];
        let w = cross(*nn, u);
        let mut ordered: Vec<(f64, usize)> = ids
            .iter()
            .map(|&q| {
                let r = sub(verts[q], fc);
                (dot(r, w).atan2(dot(r, u)), q)
            })
            .collect();
        ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
        let a0 = verts[ordered[0].1];
        for t in 1..ordered.len() - 1 {
            let b = verts[ordered[t].1];
            let cc = verts[ordered[t + 1].1];
            vol += dot(a0, cross(b, cc)) / 6.0;
        }
    }
    vol.abs()
}

/// Minkowski volume of convex core + sphere(r): V + A r + M r^2 + 4/3 pi r^3 (Steiner).
fn steiner_volume(verts: &[[f64; 3]], r: f64) -> f64 {
    let v = hull_volume(verts);
    if r <= 0.0 {
        return v;
    }
    // Sample the offset surface? Use exact Steiner terms from hull faces/edges via hull enumeration.
    let (area, mean_curv) = hull_area_and_edge_term(verts);
    v + area * r + mean_curv * r * r + (4.0 / 3.0) * core::f64::consts::PI * r * r * r
}

/// Surface area A and edge term M = 0.5 * sum(edge_len * exterior dihedral angle).
fn hull_area_and_edge_term(verts: &[[f64; 3]]) -> (f64, f64) {
    let n = verts.len();
    let mut c = [0.0f64; 3];
    for v in verts {
        for k in 0..3 {
            c[k] += v[k] / n as f64;
        }
    }
    let diag = {
        let mut d: f64 = 0.0;
        for v in verts {
            d = d.max(((v[0] - c[0]).powi(2) + (v[1] - c[1]).powi(2) + (v[2] - c[2]).powi(2)).sqrt());
        }
        d.max(1e-12)
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // faces: (outward normal, vertex ids)
    let mut faces: Vec<([f64; 3], Vec<usize>)> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            for k in (j + 1)..n {
                let nrm = cross(sub(verts[j], verts[i]), sub(verts[k], verts[i]));
                let len = dot(nrm, nrm).sqrt();
                if len < 1e-12 * diag * diag {
                    continue;
                }
                let mut nn = [nrm[0] / len, nrm[1] / len, nrm[2] / len];
                let mut d = dot(nn, verts[i]);
                let (mut pos, mut neg) = (false, false);
                for v in verts {
                    let s = dot(nn, *v) - d;
                    if s > 1e-9 * diag {
                        pos = true;
                    }
                    if s < -1e-9 * diag {
                        neg = true;
                    }
                }
                if pos && neg {
                    continue;
                }
                if pos {
                    nn = [-nn[0], -nn[1], -nn[2]];
                    d = -d;
                }
                if faces.iter().any(|(m, _)| dot(*m, nn) > 1.0 - 1e-9
                    && (dot(*m, verts[i]) - d).abs() < 1e-7 * diag)
                {
                    continue;
                }
                let ids: Vec<usize> = (0..n)
                    .filter(|&q| (dot(nn, verts[q]) - d).abs() <= 1e-7 * diag)
                    .collect();
                faces.push((nn, ids));
            }
        }
    }
    let mut area = 0.0;
    let mut edges: std::collections::HashMap<(usize, usize), Vec<usize>> = std::collections::HashMap::new();
    for (fi, (nn, ids)) in faces.iter().enumerate() {
        let mut fc = [0.0f64; 3];
        for &q in ids {
            for k in 0..3 {
                fc[k] += verts[q][k] / ids.len() as f64;
            }
        }
        let helper = if nn[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
        let mut u = cross(*nn, helper);
        let ul = dot(u, u).sqrt();
        u = [u[0] / ul, u[1] / ul, u[2] / ul];
        let w = cross(*nn, u);
        let mut ordered: Vec<(f64, usize)> = ids
            .iter()
            .map(|&q| {
                let rr = sub(verts[q], fc);
                (dot(rr, w).atan2(dot(rr, u)), q)
            })
            .collect();
        ordered.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
        let m = ordered.len();
        for t in 1..m - 1 {
            let a0 = verts[ordered[0].1];
            let b = verts[ordered[t].1];
            let cc = verts[ordered[t + 1].1];
            let cr = cross(sub(b, a0), sub(cc, a0));
            area += 0.5 * dot(cr, cr).sqrt();
        }
        for t in 0..m {
            let a = ordered[t].1;
            let b = ordered[(t + 1) % m].1;
            let key = if a < b { (a, b) } else { (b, a) };
            edges.entry(key).or_default().push(fi);
        }
    }
    let mut mterm = 0.0;
    for ((a, b), fs) in &edges {
        if fs.len() == 2 {
            let n1 = faces[fs[0]].0;
            let n2 = faces[fs[1]].0;
            let cosang = dot(n1, n2).clamp(-1.0, 1.0);
            let dihedral = cosang.acos(); // exterior dihedral angle between face normals
            let e = sub(verts[*a], verts[*b]);
            mterm += 0.5 * dot(e, e).sqrt() * dihedral;
        }
    }
    (area, mterm)
}

fn scale_to_equiv<R: Real>(verts: &mut [[R; 3]], target_eq_radius: f64, rounding_fraction: f64) -> f64 {
    // rounding radius is a fraction of the equivalent diameter; iterate because rounding scales with size
    let mut v64: Vec<[f64; 3]> = verts.iter().map(|v| [v[0].to_f64(), v[1].to_f64(), v[2].to_f64()]).collect();
    let rf = rounding_fraction.clamp(0.0, 0.45);
    let mut s = 1.0f64;
    for _ in 0..12 {
        let scaled: Vec<[f64; 3]> = v64.iter().map(|v| [v[0] * s, v[1] * s, v[2] * s]).collect();
        let rr = rf * 2.0 * target_eq_radius;
        let vol = steiner_volume(&scaled, rr);
        let req = (3.0 * vol / (4.0 * core::f64::consts::PI)).cbrt();
        if req <= 0.0 {
            break;
        }
        let f = target_eq_radius / req;
        s *= f;
        if (f - 1.0).abs() < 1e-10 {
            break;
        }
    }
    for (v, src) in verts.iter_mut().zip(v64.iter_mut()) {
        for k in 0..3 {
            src[k] *= s;
            v[k] = R::from_f64(src[k]);
        }
    }
    rf * 2.0 * target_eq_radius
}

/// Thin prism with a convex polygonal outline (hexagonal mica plates by default).
pub fn make_platy_prism<R: Real>(
    eq_radius: R,
    aspect_ratio: f64,
    rounding_fraction: f64,
    n_sides: usize,
    irregularity: f64,
    seed: u64,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    let ns = n_sides.clamp(4, 12);
    let aspect = aspect_ratio.max(1.2);
    let mut rng = seed.wrapping_add(0xA076_1D64_78BD_642F);
    let mut outline = Vec::with_capacity(ns);
    let phase = xorshift64(&mut rng) * core::f64::consts::TAU;
    for k in 0..ns {
        let a = phase + core::f64::consts::TAU * (k as f64) / (ns as f64)
            + irregularity * 0.25 * (xorshift64(&mut rng) - 0.5);
        let rr = 1.0 + irregularity * 0.3 * (xorshift64(&mut rng) - 0.5);
        outline.push((rr * a.cos(), rr * a.sin()));
    }
    let outline = hull2d(&outline);
    // thickness from aspect ratio: long axis / thickness
    let mut max_d: f64 = 0.0;
    for p in &outline {
        for q in &outline {
            max_d = max_d.max(((p.0 - q.0).powi(2) + (p.1 - q.1).powi(2)).sqrt());
        }
    }
    let half_t = 0.5 * max_d / aspect;
    let mut verts: Vec<[R; 3]> = Vec::with_capacity(outline.len() * 2);
    for &(x, y) in &outline {
        verts.push([R::from_f64(x), R::from_f64(y), R::from_f64(half_t)]);
        verts.push([R::from_f64(x), R::from_f64(y), R::from_f64(-half_t)]);
    }
    let target = eq_radius.to_f64().max(1e-9);
    let rr = scale_to_equiv(&mut verts, target, rounding_fraction);
    build_body(verts, R::from_f64(rr), R::from_f64(target), pos, mat, mat_id)
}

/// Random orthonormal frame (uniform random rotation) as columns.
fn random_rotation(rng: &mut u64) -> [[f64; 3]; 3] {
    let u1 = xorshift64(rng);
    let u2 = xorshift64(rng);
    let u3 = xorshift64(rng);
    let (s1, c1) = (core::f64::consts::TAU * u2).sin_cos();
    let (s2, c2) = (core::f64::consts::TAU * u3).sin_cos();
    let r1 = (1.0 - u1).sqrt();
    let r2 = u1.sqrt();
    // Shoemake quaternion
    let q = [r2 * c2, s1 * r1, c1 * r1, r2 * s2];
    let ax = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut cols = [[0.0; 3]; 3];
    for (k, a) in ax.iter().enumerate() {
        let w = quat_rotate(q, *a);
        cols[0][k] = w[0];
        cols[1][k] = w[1];
        cols[2][k] = w[2];
    }
    cols
}

/// Faceted convex clast from a small set of corner / edge points (flat faces, straight edges).
///
/// * `habit = "angular"`: irregular sharp clast (quartz / feldspar), 8-16 vertices, elongation `aspect_ratio`.
/// * `habit = "blocky"`: sub-equant cleavage block (feldspar) with clipped corners.
/// * `habit = "subrounded"`: blockier body with stronger edge rounding.
pub fn make_faceted_clast<R: Real>(
    habit: &str,
    eq_radius: R,
    aspect_ratio: f64,
    rounding_fraction: f64,
    n_vertices: usize,
    seed: u64,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    let mut rng = seed.wrapping_add(0xE703_7ED1_A0B4_28DB);
    let aspect = aspect_ratio.clamp(1.0, 3.0);
    let mut pts: Vec<[f64; 3]> = Vec::new();
    let rf;
    match habit {
        "blocky" | "subrounded" | "sub_rounded" | "rounded" => {
            let jit = if habit == "blocky" { 0.10 } else { 0.08 };
            for &sx in &[-1.0f64, 1.0] {
                for &sy in &[-1.0f64, 1.0] {
                    for &sz in &[-1.0f64, 1.0] {
                        pts.push([
                            sx * aspect * (1.0 + jit * (xorshift64(&mut rng) - 0.5)),
                            sy * 0.9 * (1.0 + jit * (xorshift64(&mut rng) - 0.5)),
                            sz * 0.78 * (1.0 + jit * (xorshift64(&mut rng) - 0.5)),
                        ]);
                    }
                }
            }
            rf = if habit == "blocky" { rounding_fraction } else { rounding_fraction.max(0.06) };
        }
        _ => {
            // Irregular angular clast: jittered box corners + a few face/edge points.
            let nv = n_vertices.clamp(8, 16);
            for &sx in &[-1.0f64, 1.0] {
                for &sy in &[-1.0f64, 1.0] {
                    for &sz in &[-1.0f64, 1.0] {
                        pts.push([
                            sx * aspect * (0.72 + 0.5 * xorshift64(&mut rng)),
                            sy * (0.72 + 0.5 * xorshift64(&mut rng)),
                            sz * 0.85 * (0.72 + 0.5 * xorshift64(&mut rng)),
                        ]);
                    }
                }
            }
            for _ in 8..nv {
                let ax = (xorshift64(&mut rng) * 3.0) as usize % 3;
                let sgn = if xorshift64(&mut rng) < 0.5 { -1.0 } else { 1.0 };
                let mut p = [
                    (xorshift64(&mut rng) - 0.5) * 1.3,
                    (xorshift64(&mut rng) - 0.5) * 1.3,
                    (xorshift64(&mut rng) - 0.5) * 1.1,
                ];
                p[ax] = sgn * if ax == 0 { aspect * 1.12 } else { 1.12 };
                pts.push(p);
            }
            rf = rounding_fraction;
        }
    }
    // Random orientation baked into the local frame (so identity quaternions still look natural).
    let rot = random_rotation(&mut rng);
    let mut verts: Vec<[R; 3]> = pts
        .iter()
        .map(|p| {
            [
                R::from_f64(rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2]),
                R::from_f64(rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2]),
                R::from_f64(rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2]),
            ]
        })
        .collect();
    let target = eq_radius.to_f64().max(1e-9);
    let rr = scale_to_equiv(&mut verts, target, rf);
    build_body(verts, R::from_f64(rr), R::from_f64(target), pos, mat, mat_id)
}

/// Powers-roundness sedimentary clast: smooth triaxial (Zingg) clast with many small facets.
///
/// * `habit`: "subangular" | "subrounded" | "rounded" | "well_rounded".
/// * `zingg`: optional (b/a, c/a); otherwise sampled mildly per grain
///   (b/a in 0.80-0.92, c/a in 0.65-0.82).
/// * `n_points`: surface sample count (defaults 32-48 by roundness).
/// * `rounding_fraction`: if <= 0, the Powers default is used
///   (subangular 0.07, subrounded 0.14, rounded 0.22, well_rounded 0.28).
#[allow(clippy::too_many_arguments)]
pub fn make_powers_clast<R: Real>(
    habit: &str,
    eq_radius: R,
    zingg: Option<(f64, f64)>,
    rounding_fraction: f64,
    n_points: usize,
    seed: u64,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let (default_n, default_rf, rough) = match habit {
        "subangular" | "sub_angular" => (32usize, 0.07, 0.070),
        "subrounded" | "sub_rounded" => (36usize, 0.14, 0.045),
        "well_rounded" | "wellrounded" | "well-rounded" => (48usize, 0.28, 0.015),
        _ => (40usize, 0.22, 0.025), // rounded
    };
    let n = if n_points >= 24 { n_points.min(96) } else { default_n };
    let rf = if rounding_fraction > 0.0 { rounding_fraction } else { default_rf };
    let (ba, ca) = match zingg {
        Some((b, c)) => (b.clamp(0.3, 1.0), c.clamp(0.2, 1.0)),
        None => (0.80 + 0.12 * xorshift64(&mut rng), 0.65 + 0.17 * xorshift64(&mut rng)),
    };
    // Low-frequency harmonic perturbation coefficients (degrees 2-3), amplitude scaled by roundness.
    let mut coef = [0.0f64; 6];
    for c in coef.iter_mut() {
        *c = (2.0 * xorshift64(&mut rng) - 1.0) * rough;
    }
    let golden = core::f64::consts::PI * (3.0 - 5.0f64.sqrt());
    let mut verts: Vec<[R; 3]> = Vec::with_capacity(n);
    for i in 0..n {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let rr = (1.0 - z * z).max(0.0).sqrt();
        let th = golden * i as f64;
        let (x, y) = (rr * th.cos(), rr * th.sin());
        // smooth low-frequency radial modulation in direction cosines
        let m = 1.0
            + coef[0] * (2.0 * z * z - x * x - y * y)
            + coef[1] * (x * x - y * y)
            + coef[2] * (2.0 * x * y)
            + coef[3] * z * (x * x - y * y)
            + coef[4] * x * (4.0 * z * z - 1.0) * 0.5
            + coef[5] * y * (4.0 * z * z - 1.0) * 0.5;
        let m = m.clamp(0.75, 1.25);
        verts.push([
            R::from_f64(x * m),
            R::from_f64(y * m * ba),
            R::from_f64(z * m * ca),
        ]);
    }
    let rot = random_rotation(&mut rng);
    let mut verts: Vec<[R; 3]> = verts
        .iter()
        .map(|p| {
            let p = [p[0].to_f64(), p[1].to_f64(), p[2].to_f64()];
            [
                R::from_f64(rot[0][0] * p[0] + rot[0][1] * p[1] + rot[0][2] * p[2]),
                R::from_f64(rot[1][0] * p[0] + rot[1][1] * p[1] + rot[1][2] * p[2]),
                R::from_f64(rot[2][0] * p[0] + rot[2][1] * p[1] + rot[2][2] * p[2]),
            ]
        })
        .collect();
    let target = eq_radius.to_f64().max(1e-9);
    let rround = scale_to_equiv(&mut verts, target, rf);
    build_body(verts, R::from_f64(rround), R::from_f64(target), pos, mat, mat_id)
}

/// True when a habit name selects the smooth Powers-roundness sedimentary clast.
pub fn is_powers_habit(habit: &str) -> bool {
    matches!(
        habit,
        "subangular" | "sub_angular" | "subrounded" | "sub_rounded" | "rounded" | "well_rounded" | "wellrounded" | "well-rounded"
    ) && habit != "subrounded_legacy"
}

/// Dispatch a geological habit name to the matching true-polyhedron builder.
pub fn make_habit<R: Real>(
    habit: &str,
    eq_radius: R,
    aspect_ratio: f64,
    rounding_fraction: f64,
    n_faces: usize,
    seed: u64,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
) -> SpheroPolyhedron<R> {
    match habit {
        "platy" | "platy_polyhedron" | "mica" | "hex_plate" | "plate" => {
            let ar = if aspect_ratio >= 1.2 { aspect_ratio } else { 6.0 };
            make_platy_prism(eq_radius, ar, rounding_fraction.min(0.08), 6, 0.35, seed, pos, mat, mat_id)
        }
        "clast_legacy" | "fibonacci" => make_angular_clast(eq_radius, R::from_f64(rounding_fraction), n_faces, seed, pos, mat, mat_id),
        h if is_powers_habit(h) => {
            // aspect_ratio is unused for Powers clasts unless zingg given via make_habit_zingg
            let _ = aspect_ratio;
            make_powers_clast(h, eq_radius, None, rounding_fraction, n_faces, seed, pos, mat, mat_id)
        }
        "subrounded_legacy" => make_faceted_clast("subrounded", eq_radius, aspect_ratio, rounding_fraction, n_faces, seed, pos, mat, mat_id),
        h => make_faceted_clast(h, eq_radius, aspect_ratio, rounding_fraction, n_faces, seed, pos, mat, mat_id),
    }
}

/// Like `make_habit`, with optional Zingg axial ratios (b/a, c/a) for smooth Powers clasts.
#[allow(clippy::too_many_arguments)]
pub fn make_habit_zingg<R: Real>(
    habit: &str,
    eq_radius: R,
    aspect_ratio: f64,
    rounding_fraction: f64,
    n_faces: usize,
    seed: u64,
    pos: [R; 3],
    mat: &Material<R>,
    mat_id: u16,
    zingg: Option<(f64, f64)>,
) -> SpheroPolyhedron<R> {
    if is_powers_habit(habit) {
        make_powers_clast(habit, eq_radius, zingg, rounding_fraction, n_faces, seed, pos, mat, mat_id)
    } else {
        make_habit(habit, eq_radius, aspect_ratio, rounding_fraction, n_faces, seed, pos, mat, mat_id)
    }
}

// ---------------------------------------------------------------------------
// PolyhedronSystem (6-DOF Velocity-Verlet + Hertz-Mindlin contacts)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct PolyhedronSystem<R: Real> {
    pub bodies: Vec<SpheroPolyhedron<R>>,
    pub pair_history: HashMap<(usize, usize), [R; 3]>,
    pub last_max_overlap_ratio: f64,
    /// Forces/torques from sphere-polyhedron contacts computed before the polyhedron predict step.
    pub pending_force: Vec<[R; 3]>,
    pub pending_torque: Vec<[R; 3]>,
    /// Total normal force exerted by polyhedra on the platen during the last step.
    pub last_platen_force: f64,
    pub sphere_history: HashMap<(usize, usize), [R; 3]>,
    sphere_active: Vec<(usize, usize)>,
    /// Sum over contacts of -(f_on_first (x) branch) accumulated during the last step,
    /// order [xx, yy, zz, xz, yz, xy], dimensionless force*length. Compression-positive.
    pub contact_virial: [f64; 6],
}

impl<R: Real> PolyhedronSystem<R> {
    pub fn new() -> Self {
        Self {
            pending_force: Vec::new(),
            pending_torque: Vec::new(),
            last_platen_force: 0.0,
            sphere_history: HashMap::new(),
            sphere_active: Vec::new(),
            bodies: Vec::new(),
            pair_history: HashMap::new(),
            last_max_overlap_ratio: 0.0,
            contact_virial: [0.0; 6],
        }
    }

    pub fn add(&mut self, body: SpheroPolyhedron<R>) -> usize {
        self.bodies.push(body);
        self.bodies.len() - 1
    }

    pub fn len(&self) -> usize {
        self.bodies.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }

    pub fn kinetic_energy(&self) -> f64 {
        let mut ke = 0.0;
        for b in &self.bodies {
            if !b.active || b.inv_mass <= R::ZERO {
                continue;
            }
            let m = 1.0 / b.inv_mass.to_f64();
            let v2 = v_dot(b.vel, b.vel).to_f64();
            let wb = quat_rotate_inv(b.quat, b.omega);
            let mut rot = 0.0;
            for a in 0..3 {
                let ii = b.inv_inertia_body[a].to_f64();
                if ii > 0.0 {
                    let w = wb[a].to_f64();
                    rot += (w * w) / ii;
                }
            }
            ke += 0.5 * (m * v2 + rot);
        }
        ke
    }

    pub fn total_volume(&self) -> f64 {
        self.bodies
            .iter()
            .filter(|b| b.active)
            .map(|b| b.volume_f64())
            .sum()
    }

    pub fn max_overlap_ratio(&self) -> f64 {
        self.last_max_overlap_ratio
    }

    fn effective_props(ma: &Material<R>, mb: &Material<R>, stiffness_scale: R) -> (R, R, R, R, R) {
        let ea = ma.youngs_mod * stiffness_scale;
        let eb = mb.youngs_mod * stiffness_scale;
        let inv_e = (R::ONE - ma.poisson * ma.poisson) / ea.max(R::from_f64(1e-18))
            + (R::ONE - mb.poisson * mb.poisson) / eb.max(R::from_f64(1e-18));
        let e_eff = R::ONE / inv_e.max(R::from_f64(1e-18));

        let ga = ma.shear_mod() * stiffness_scale;
        let gb = mb.shear_mod() * stiffness_scale;
        let inv_g = (R::TWO - ma.poisson) / ga.max(R::from_f64(1e-18))
            + (R::TWO - mb.poisson) / gb.max(R::from_f64(1e-18));
        let g_eff = R::ONE / inv_g.max(R::from_f64(1e-18));

        let mu = ma.friction.min(mb.friction);
        let mu_r = ma.rolling_friction.min(mb.rolling_friction);
        let e_rest = ma.restitution.min(mb.restitution).clamp(R::from_f64(1e-4), R::ONE);
        let ln_e = e_rest.ln();
        let beta = -ln_e / (ln_e * ln_e + R::PI * R::PI).sqrt();
        (e_eff, g_eff, mu, mu_r, beta)
    }

    /// Adds one contact: f_on_a is the force the contact exerts on body a, branch runs
    /// from the reference point of a to the reference point of the partner (or contact point).
    /// The minus sign makes compressive contacts contribute positive normal stress.
    fn add_virial(acc: &mut [f64; 6], f_on_a: [R; 3], branch: [R; 3]) {
        let f = [f_on_a[0].to_f64(), f_on_a[1].to_f64(), f_on_a[2].to_f64()];
        let l = [branch[0].to_f64(), branch[1].to_f64(), branch[2].to_f64()];
        acc[0] -= f[0] * l[0];
        acc[1] -= f[1] * l[1];
        acc[2] -= f[2] * l[2];
        acc[3] -= 0.5 * (f[0] * l[2] + f[2] * l[0]);
        acc[4] -= 0.5 * (f[1] * l[2] + f[2] * l[1]);
        acc[5] -= 0.5 * (f[0] * l[1] + f[1] * l[0]);
    }

    #[inline]
    fn pair_yield_stress(material_plastic: &[(R, R)], mat_a: u16, mat_b: u16, stiffness_scale: R) -> R {
        let ya = material_plastic.get(mat_a as usize).map(|p| p.0).unwrap_or(R::ZERO);
        let yb = material_plastic.get(mat_b as usize).map(|p| p.0).unwrap_or(R::ZERO);
        let y = if ya > R::ZERO && yb > R::ZERO {
            ya.min(yb)
        } else if ya > R::ZERO {
            ya
        } else {
            yb
        };
        y * stiffness_scale
    }

    #[inline]
    fn hertz_or_plastic_normal(e_eff: R, r_eff: R, overlap: R, yield_stress: R) -> R {
        let sqrt_rd = (r_eff * overlap).sqrt();
        let f_el = R::from_f64(4.0 / 3.0) * e_eff * sqrt_rd * overlap;
        if yield_stress > R::ZERO && e_eff > R::ZERO {
            let ratio = (R::PI * yield_stress) / (R::TWO * e_eff);
            let delta_y = r_eff * ratio * ratio;
            if overlap > delta_y {
                let f_y = R::from_f64(4.0 / 3.0) * e_eff * (r_eff * delta_y).sqrt() * delta_y;
                let f_pl = f_y + R::PI * yield_stress * r_eff * (overlap - delta_y);
                return f_pl.min(f_el);
            }
        }
        f_el
    }

    fn apply_wall_contact(
        body: &mut SpheroPolyhedron<R>,
        mat: &Material<R>,
        stiffness_scale: R,
        yield_stress: R,
        wall_normal: [R; 3],
        wall_vel: [R; 3],
        penetration: R,
        contact_pt: [R; 3],
        dt: R,
        max_ov_ratio: &mut f64,
    ) -> R {
        if penetration <= R::ZERO || body.inv_mass <= R::ZERO {
            return R::ZERO;
        }
        let r_eff = body.eq_radius.max(R::from_f64(1e-9));
        let ov_ratio = (penetration / (R::TWO * r_eff)).to_f64();
        if ov_ratio > *max_ov_ratio {
            *max_ov_ratio = ov_ratio;
        }

        let (e_eff, g_eff, mu, mu_r, beta) = Self::effective_props(mat, mat, stiffness_scale);
        let e_wall = R::TWO * e_eff;
        let g_wall = R::TWO * g_eff;
        let m_eff = R::ONE / body.inv_mass;

        let arm = v_sub(contact_pt, body.pos);
        let v_pt = v_add(body.vel, v_cross(body.omega, arm));
        let v_rel = v_sub(v_pt, wall_vel);
        let v_n = v_dot(v_rel, wall_normal);
        let v_t = v_sub(v_rel, v_scale(wall_normal, v_n));

        let sqrt_rd = (r_eff * penetration).sqrt();
        let k_n = R::TWO * e_wall * sqrt_rd;
        let c_n = R::from_f64(2.0 * (5.0 / 6.0_f64).sqrt()) * beta * (k_n * m_eff).sqrt();
        let f_el = Self::hertz_or_plastic_normal(e_wall, r_eff, penetration, yield_stress);
        let f_n = (f_el - c_n * v_n).max(R::ZERO);

        // Simple Coulomb + viscous tangential friction at wall
        let v_t_mag = v_norm(v_t);
        let f_t = if v_t_mag > R::from_f64(1e-12) && f_n > R::ZERO {
            let k_t = R::from_f64(8.0) * g_wall * sqrt_rd;
            let f_t_trial = (k_t * dt * v_t_mag).min(mu * f_n);
            v_scale(v_t, -f_t_trial / v_t_mag)
        } else {
            [R::ZERO; 3]
        };

        let f_tot = v_add(v_scale(wall_normal, f_n), f_t);
        body.force = v_add(body.force, f_tot);
        body.torque = v_add(body.torque, v_cross(arm, f_tot));
        WALL_VIRIAL.with(|w| {
            let mut acc = w.get();
            Self::add_virial(&mut acc, f_tot, arm);
            w.set(acc);
        });

        // Clamped rolling resistance torque
        let w_mag = v_norm(body.omega);
        if mu_r > R::ZERO && f_n > R::ZERO && w_mag > R::from_f64(1e-12) {
            let max_invi = body.inv_inertia_body[0]
                .max(body.inv_inertia_body[1])
                .max(body.inv_inertia_body[2]);
            let t_cap = if max_invi > R::ZERO && dt > R::ZERO {
                w_mag / (max_invi * dt)
            } else {
                R::ZERO
            };
            let t_mag = (mu_r * r_eff * f_n).min(t_cap);
            body.torque = v_sub(body.torque, v_scale(body.omega, t_mag / w_mag));
        }
        f_n
    }

    /// Sphere-polyhedron contacts. Adds forces to the spheres immediately and stores the
    /// reaction on each polyhedron in `pending_*`, which `step` applies after zeroing forces.
    /// Returns the total normal force the polyhedra exert on the compaction platen is NOT
    /// included here (handled in `step`).
    pub fn sphere_contacts(
        &mut self,
        world: &mut crate::state::World<R>,
        dt: R,
    ) -> f64 {
        if self.bodies.is_empty() || world.materials.is_empty() {
            return 0.0;
        }
        let n_b = self.bodies.len();
        self.pending_force.resize(n_b, [R::ZERO; 3]);
        self.pending_torque.resize(n_b, [R::ZERO; 3]);
        let container = world.container;
        let z_locked_2d = matches!(container, ContainerShape::Box { z_locked_2d: true, .. });
        let (per_x, per_y) = match container {
            ContainerShape::Box { lateral: BoundaryMode::Periodic, .. } => (true, !z_locked_2d),
            ContainerShape::Box { lateral: BoundaryMode::PeriodicX, .. } => (true, false),
            _ => (false, false),
        };
        let (pw, pd) = match container {
            ContainerShape::Box { width, depth, .. } => (width, depth),
            _ => (R::ZERO, R::ZERO),
        };
        let mut max_ov = 0.0f64;
        for k in 0..n_b {
            if !self.bodies[k].active {
                continue;
            }
            let bk = self.bodies[k].bounding_radius + self.bodies[k].rounding_radius;
            for s in 0..world.cell.len() {
                if world.active[s] == 0 {
                    continue;
                }
                let sp = world.position(s);
                let mut spos = [R::from_f64(sp[0]), R::from_f64(sp[1]), R::from_f64(sp[2])];
                if per_x || per_y {
                    let wrap = |d: R, l: R| -> R {
                        if l > R::ZERO { R::ZERO - l * R::from_f64((d / l).to_f64().round()) } else { R::ZERO }
                    };
                    if per_x {
                        spos[0] = spos[0] + wrap(spos[0] - self.bodies[k].pos[0], pw);
                    }
                    if per_y {
                        spos[1] = spos[1] + wrap(spos[1] - self.bodies[k].pos[1], pd);
                    }
                }
                let rs = world.radius[s];
                let dx = v_sub(spos, self.bodies[k].pos);
                let reach = bk + rs;
                if v_dot(dx, dx) > reach * reach {
                    continue;
                }
                let sphere = SpheroPolyhedron::<R> {
                    vertices_local: vec![[R::ZERO; 3]],
                    rounding_radius: rs,
                    bounding_radius: R::ZERO,
                    eq_radius: rs,
                    pos: spos,
                    quat: [R::ONE, R::ZERO, R::ZERO, R::ZERO],
                    vel: world.vel[s],
                    omega: world.omega[s],
                    force: [R::ZERO; 3],
                    torque: [R::ZERO; 3],
                    inv_mass: world.inv_mass[s],
                    inv_inertia_body: [world.inv_inertia[s]; 3],
                    mat_id: world.mat_id[s],
                    active: true,
                };
                // normal points from polyhedron k toward sphere s
                let contact = match detect_poly_contact(&sphere, &self.bodies[k]) {
                    Some(c) if c.overlap > R::ZERO => c,
                    _ => continue,
                };
                let mats = &world.materials;
                let ms = mats[(world.mat_id[s] as usize).min(mats.len() - 1)];
                let mk = mats[(self.bodies[k].mat_id as usize).min(mats.len() - 1)];
                let (e_eff, g_eff, mu, _mu_r, beta) = Self::effective_props(&ms, &mk, world.stiffness_scale);
                let ri = rs.max(R::from_f64(1e-9));
                let rj = self.bodies[k].eq_radius.max(R::from_f64(1e-9));
                let r_eff = (ri * rj) / (ri + rj);
                let ov_ratio = (contact.overlap / (ri + rj)).to_f64();
                if ov_ratio > max_ov {
                    max_ov = ov_ratio;
                }
                let inv_m_sum = world.inv_mass[s] + self.bodies[k].inv_mass;
                if inv_m_sum <= R::ZERO {
                    continue;
                }
                let m_eff = R::ONE / inv_m_sum;
                let arm_s = v_sub(contact.point, spos);
                let arm_k = v_sub(contact.point, self.bodies[k].pos);
                let vs = v_add(world.vel[s], v_cross(world.omega[s], arm_s));
                let vk = v_add(self.bodies[k].vel, v_cross(self.bodies[k].omega, arm_k));
                let n = contact.normal;
                let v_rel = v_sub(vs, vk);
                let v_n = v_dot(v_rel, n);
                let v_t = v_sub(v_rel, v_scale(n, v_n));
                let sqrt_rd = (r_eff * contact.overlap).sqrt();
                let k_n = R::TWO * e_eff * sqrt_rd;
                let c_n = R::from_f64(2.0 * (5.0 / 6.0_f64).sqrt()) * beta * (k_n * m_eff).sqrt();
                let y_eff = Self::pair_yield_stress(&world.material_plastic, world.mat_id[s], self.bodies[k].mat_id, world.stiffness_scale);
                let f_el = Self::hertz_or_plastic_normal(e_eff, r_eff, contact.overlap, y_eff);
                let f_n = (f_el - c_n * v_n).max(R::ZERO);
                let key = (k, s);
                let xi_prev = *self.sphere_history.get(&key).unwrap_or(&[R::ZERO; 3]);
                let xi_proj = v_sub(xi_prev, v_scale(n, v_dot(xi_prev, n)));
                let mut xi = v_add(xi_proj, v_scale(v_t, dt));
                let k_t = R::from_f64(8.0) * g_eff * sqrt_rd;
                let c_t = R::from_f64(2.0 * (5.0 / 6.0_f64).sqrt()) * beta * (k_t * m_eff).sqrt();
                let mut f_t = v_sub(v_scale(xi, -k_t), v_scale(v_t, c_t));
                let f_t_mag = v_norm(f_t);
                let f_t_max = mu * f_n;
                if f_t_mag > f_t_max && f_t_mag > R::from_f64(1e-18) {
                    f_t = v_scale(f_t, f_t_max / f_t_mag);
                    if k_t > R::from_f64(1e-18) {
                        xi = v_scale(f_t, -R::ONE / k_t);
                    }
                }
                self.sphere_history.insert(key, xi);
                self.sphere_active.push(key);
                let f_s = v_add(v_scale(n, f_n), f_t);
                let tau_s = v_cross(arm_s, f_s);
                let tau_k = v_cross(arm_k, v_scale(f_s, -R::ONE));
                world.force[s] = v_add(world.force[s], f_s);
                world.torque[s] = v_add(world.torque[s], tau_s);
                self.pending_force[k] = v_sub(self.pending_force[k], f_s);
                self.pending_torque[k] = v_add(self.pending_torque[k], tau_k);
            }
        }
        let active: std::collections::HashSet<(usize, usize)> = self.sphere_active.drain(..).collect();
        self.sphere_history.retain(|k, _| active.contains(k));
        max_ov
    }

    pub fn step(
        &mut self,
        container: &ContainerShape<R>,
        materials: &[Material<R>],
        material_plastic: &[(R, R)],
        gravity: [R; 3],
        stiffness_scale: R,
        platen_z: Option<f64>,
        platen_vz: R,
        dt: R,
    ) {
        if self.bodies.is_empty() || materials.is_empty() {
            self.contact_virial = [0.0; 6];
            WALL_VIRIAL.with(|w| w.set([0.0; 6]));
            return;
        }
        let z_locked_2d = matches!(container, ContainerShape::Box { z_locked_2d: true, .. });
        let half_dt = R::HALF * dt;
        self.contact_virial = [0.0; 6];
        WALL_VIRIAL.with(|w| w.set([0.0; 6]));

        // 1. Velocity-Verlet predict
        for b in &mut self.bodies {
            if !b.active || b.inv_mass <= R::ZERO {
                continue;
            }
            let a = v_scale(b.force, b.inv_mass);
            let alpha = apply_world_inv_inertia(b.quat, b.inv_inertia_body, b.torque);
            b.vel = v_add(b.vel, v_scale(a, half_dt));
            b.omega = v_add(b.omega, v_scale(alpha, half_dt));
            if z_locked_2d {
                b.vel[2] = R::ZERO;
                b.omega[0] = R::ZERO;
                b.omega[1] = R::ZERO;
            }
            b.pos = v_add(b.pos, v_scale(b.vel, dt));
            b.quat = quat_integrate(b.quat, b.omega, dt);

            // Periodic wrapping for box container
            if let ContainerShape::Box {
                width,
                depth,
                lateral,
                ..
            } = *container
            {
                if matches!(lateral, BoundaryMode::Periodic | BoundaryMode::PeriodicX) && width > R::ZERO {
                    let x = b.pos[0].to_f64();
                    let w = width.to_f64();
                    b.pos[0] = R::from_f64(x.rem_euclid(w));
                }
                if lateral == BoundaryMode::Periodic && !z_locked_2d && depth > R::ZERO {
                    let y = b.pos[1].to_f64();
                    let d = depth.to_f64();
                    b.pos[1] = R::from_f64(y.rem_euclid(d));
                }
            }
        }

        // 2. Zero forces & add gravity (plus sphere-polyhedron forces from this step)
        self.pending_force.resize(self.bodies.len(), [R::ZERO; 3]);
        self.pending_torque.resize(self.bodies.len(), [R::ZERO; 3]);
        for (k, b) in self.bodies.iter_mut().enumerate() {
            b.force = self.pending_force[k];
            b.torque = self.pending_torque[k];
            self.pending_force[k] = [R::ZERO; 3];
            self.pending_torque[k] = [R::ZERO; 3];
            if b.active && b.inv_mass > R::ZERO {
                let m = R::ONE / b.inv_mass;
                b.force = v_scale(gravity, m);
                if z_locked_2d {
                    b.force[2] = R::ZERO;
                }
            }
        }

        let mut max_ov_ratio = 0.0f64;
        let mut platen_f_acc = R::ZERO;

        // 3. Wall & platen contacts via O(V) support_world
        for b in &mut self.bodies {
            if !b.active || b.inv_mass <= R::ZERO {
                continue;
            }
            let mat = materials[(b.mat_id as usize).min(materials.len() - 1)];
            match *container {
                ContainerShape::Box {
                    width,
                    depth,
                    height,
                    lateral,
                    z_locked_2d: is_2d,
                    ..
                } => {
                    if is_2d {
                        // 2D vertical axis is y
                        let p_bot = b.support_world([R::ZERO, -R::ONE, R::ZERO]);
                        if p_bot[1] < R::ZERO {
                            let _ = Self::apply_wall_contact(
                                b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                [R::ZERO, R::ONE, R::ZERO], [R::ZERO; 3],
                                -p_bot[1], p_bot, dt, &mut max_ov_ratio,
                            );
                        }
                        if lateral == BoundaryMode::Fixed {
                            let p_xm = b.support_world([-R::ONE, R::ZERO, R::ZERO]);
                            if p_xm[0] < R::ZERO {
                                let _ = Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [R::ONE, R::ZERO, R::ZERO], [R::ZERO; 3],
                                    -p_xm[0], p_xm, dt, &mut max_ov_ratio,
                                );
                            }
                            let p_xp = b.support_world([R::ONE, R::ZERO, R::ZERO]);
                            if p_xp[0] > width {
                                let _ = Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [-R::ONE, R::ZERO, R::ZERO], [R::ZERO; 3],
                                    p_xp[0] - width, p_xp, dt, &mut max_ov_ratio,
                                );
                            }
                        }
                        if let Some(pz) = platen_z {
                            let pz_r = R::from_f64(pz);
                            let p_top = b.support_world([R::ZERO, R::ONE, R::ZERO]);
                            if p_top[1] > pz_r {
                                platen_f_acc = platen_f_acc + Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [R::ZERO, -R::ONE, R::ZERO], [R::ZERO, platen_vz, R::ZERO],
                                    p_top[1] - pz_r, p_top, dt, &mut max_ov_ratio,
                                );
                            }
                        }
                    } else {
                        // 3D: floor at z = 0
                        let p_bot = b.support_world([R::ZERO, R::ZERO, -R::ONE]);
                        if p_bot[2] < R::ZERO {
                            let _ = Self::apply_wall_contact(
                                b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                [R::ZERO, R::ZERO, R::ONE], [R::ZERO; 3],
                                -p_bot[2], p_bot, dt, &mut max_ov_ratio,
                            );
                        }
                        if lateral == BoundaryMode::Fixed {
                            let p_xm = b.support_world([-R::ONE, R::ZERO, R::ZERO]);
                            if p_xm[0] < R::ZERO {
                                let _ = Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [R::ONE, R::ZERO, R::ZERO], [R::ZERO; 3],
                                    -p_xm[0], p_xm, dt, &mut max_ov_ratio,
                                );
                            }
                            let p_xp = b.support_world([R::ONE, R::ZERO, R::ZERO]);
                            if p_xp[0] > width {
                                let _ = Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [-R::ONE, R::ZERO, R::ZERO], [R::ZERO; 3],
                                    p_xp[0] - width, p_xp, dt, &mut max_ov_ratio,
                                );
                            }
                        }
                        if matches!(lateral, BoundaryMode::Fixed | BoundaryMode::PeriodicX) {
                            let p_ym = b.support_world([R::ZERO, -R::ONE, R::ZERO]);
                            if p_ym[1] < R::ZERO {
                                let _ = Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [R::ZERO, R::ONE, R::ZERO], [R::ZERO; 3],
                                    -p_ym[1], p_ym, dt, &mut max_ov_ratio,
                                );
                            }
                            let p_yp = b.support_world([R::ZERO, R::ONE, R::ZERO]);
                            if p_yp[1] > depth {
                                let _ = Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [R::ZERO, -R::ONE, R::ZERO], [R::ZERO; 3],
                                    p_yp[1] - depth, p_yp, dt, &mut max_ov_ratio,
                                );
                            }
                        }
                        if let Some(pz) = platen_z {
                            let pz_r = R::from_f64(pz);
                            let p_top = b.support_world([R::ZERO, R::ZERO, R::ONE]);
                            if p_top[2] > pz_r {
                                platen_f_acc = platen_f_acc + Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [R::ZERO, R::ZERO, -R::ONE], [R::ZERO, R::ZERO, platen_vz],
                                    p_top[2] - pz_r, p_top, dt, &mut max_ov_ratio,
                                );
                            }
                        } else if height > R::ZERO {
                            let p_top = b.support_world([R::ZERO, R::ZERO, R::ONE]);
                            if p_top[2] > height {
                                let _ = Self::apply_wall_contact(
                                    b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                    [R::ZERO, R::ZERO, -R::ONE], [R::ZERO; 3],
                                    p_top[2] - height, p_top, dt, &mut max_ov_ratio,
                                );
                            }
                        }
                    }
                }
                ContainerShape::Cylinder {
                    radius: cyl_r,
                    height: _,
                    center_xy,
                } => {
                    let p_bot = b.support_world([R::ZERO, R::ZERO, -R::ONE]);
                    if p_bot[2] < R::ZERO {
                        let _ = Self::apply_wall_contact(
                            b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                            [R::ZERO, R::ZERO, R::ONE], [R::ZERO; 3],
                            -p_bot[2], p_bot, dt, &mut max_ov_ratio,
                        );
                    }
                    // Radial cylinder wall: the outer surface is the core hull (+) rounding_radius,
                    // so check every core vertex (rotated into world) plus the rounding radius
                    // against the cylinder radius. Contact the most protruding vertex.
                    let mut worst_pen = R::ZERO;
                    let mut worst_pt = [R::ZERO; 3];
                    let mut worst_n = [R::ZERO; 3];
                    for &vl in &b.vertices_local {
                        let wv = v_add(b.pos, quat_rotate(b.quat, vl));
                        let dx = wv[0] - center_xy[0];
                        let dy = wv[1] - center_xy[1];
                        let rho = (dx * dx + dy * dy).sqrt();
                        let pen = rho + b.rounding_radius - cyl_r;
                        if pen > worst_pen && rho > R::from_f64(1e-12) {
                            worst_pen = pen;
                            let ox = dx / rho;
                            let oy = dy / rho;
                            worst_pt = [wv[0] + ox * b.rounding_radius, wv[1] + oy * b.rounding_radius, wv[2]];
                            worst_n = [-ox, -oy, R::ZERO];
                        }
                    }
                    if worst_pen > R::ZERO {
                        let _ = Self::apply_wall_contact(
                            b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                            worst_n, [R::ZERO; 3],
                            worst_pen, worst_pt, dt, &mut max_ov_ratio,
                        );
                    }
                    if let Some(pz) = platen_z {
                        let pz_r = R::from_f64(pz);
                        let p_top = b.support_world([R::ZERO, R::ZERO, R::ONE]);
                        if p_top[2] > pz_r {
                            platen_f_acc = platen_f_acc + Self::apply_wall_contact(
                                b, &mat, stiffness_scale, Self::pair_yield_stress(material_plastic, b.mat_id, b.mat_id, stiffness_scale),
                                [R::ZERO, R::ZERO, -R::ONE], [R::ZERO, R::ZERO, platen_vz],
                                p_top[2] - pz_r, p_top, dt, &mut max_ov_ratio,
                            );
                        }
                    }
                }
            }
        }

        // 4. Pairwise GJK/EPA contacts (L1-resident bounding-sphere broadphase, zero-clone fast path)
        let n_bodies = self.bodies.len();
        let periodic_box = match *container {
            ContainerShape::Box { width, depth, lateral: BoundaryMode::Periodic, .. } => Some((width, Some(depth))),
            ContainerShape::Box { width, lateral: BoundaryMode::PeriodicX, .. } => Some((width, None)),
            _ => None,
        };
        let bounds: Vec<([R; 3], R, bool)> = self.bodies
            .iter()
            .map(|b| (b.pos, b.bounding_radius, b.active))
            .collect();
        let mut active_pairs = std::collections::HashSet::with_capacity(self.pair_history.len());
        for i in 0..n_bodies {
            let (pi, ri_b, act_i) = bounds[i];
            if !act_i {
                continue;
            }
            for j in (i + 1)..n_bodies {
                let (pj_raw, rj_b, act_j) = bounds[j];
                if !act_j {
                    continue;
                }
                // Minimum-image shift for periodic lateral boundaries.
                let mut shift = [R::ZERO; 3];
                let mut shifted = false;
                if let Some((width, depth_opt)) = periodic_box {
                    if width > R::ZERO {
                        let s0 = R::ZERO - width * R::from_f64(((pj_raw[0] - pi[0]) / width).to_f64().round());
                        if s0 != R::ZERO { shift[0] = s0; shifted = true; }
                    }
                    if let Some(depth) = depth_opt {
                        if !z_locked_2d && depth > R::ZERO {
                            let s1 = R::ZERO - depth * R::from_f64(((pj_raw[1] - pi[1]) / depth).to_f64().round());
                            if s1 != R::ZERO { shift[1] = s1; shifted = true; }
                        }
                    }
                }
                let pj = if shifted { v_add(pj_raw, shift) } else { pj_raw };
                let dx = v_sub(pi, pj);
                let r_sum = ri_b + rj_b;
                if !(v_dot(dx, dx) < r_sum * r_sum) {
                    continue;
                }
                let contact = if shifted {
                    let mut bj = self.bodies[j].clone();
                    bj.pos = pj;
                    match detect_poly_contact(&self.bodies[i], &bj) {
                        Some(c) if c.overlap > R::ZERO => c,
                        _ => continue,
                    }
                } else {
                    match detect_poly_contact(&self.bodies[i], &self.bodies[j]) {
                        Some(c) if c.overlap > R::ZERO => c,
                        _ => continue,
                    }
                };
                active_pairs.insert((i, j));

                let mi = materials[(self.bodies[i].mat_id as usize).min(materials.len() - 1)];
                let mj = materials[(self.bodies[j].mat_id as usize).min(materials.len() - 1)];
                let (e_eff, g_eff, mu, mu_r, beta) = Self::effective_props(&mi, &mj, stiffness_scale);

                let ri = self.bodies[i].eq_radius.max(R::from_f64(1e-9));
                let rj = self.bodies[j].eq_radius.max(R::from_f64(1e-9));
                let r_eff = (ri * rj) / (ri + rj);
                let ov_ratio = (contact.overlap / (R::TWO * r_eff)).to_f64();
                if ov_ratio > max_ov_ratio {
                    max_ov_ratio = ov_ratio;
                }

                let inv_m_sum = self.bodies[i].inv_mass + self.bodies[j].inv_mass;
                if inv_m_sum <= R::ZERO {
                    continue;
                }
                let m_eff = R::ONE / inv_m_sum;

                let arm_i = v_sub(contact.point, self.bodies[i].pos);
                let arm_j = v_sub(contact.point, pj);
                let vi_c = v_add(self.bodies[i].vel, v_cross(self.bodies[i].omega, arm_i));
                let vj_c = v_add(self.bodies[j].vel, v_cross(self.bodies[j].omega, arm_j));
                let v_rel = v_sub(vi_c, vj_c);
                let n = contact.normal; // points from j toward i
                let v_n = v_dot(v_rel, n);
                let v_t = v_sub(v_rel, v_scale(n, v_n));

                let sqrt_rd = (r_eff * contact.overlap).sqrt();
                let k_n = R::TWO * e_eff * sqrt_rd;
                let c_n = R::from_f64(2.0 * (5.0 / 6.0_f64).sqrt()) * beta * (k_n * m_eff).sqrt();
                let y_eff = Self::pair_yield_stress(material_plastic, self.bodies[i].mat_id, self.bodies[j].mat_id, stiffness_scale);
                let f_el = Self::hertz_or_plastic_normal(e_eff, r_eff, contact.overlap, y_eff);
                let f_n = (f_el - c_n * v_n).max(R::ZERO);

                // Persistent tangential spring history
                let xi_prev = *self.pair_history.get(&(i, j)).unwrap_or(&[R::ZERO; 3]);
                let xi_proj = v_sub(xi_prev, v_scale(n, v_dot(xi_prev, n)));
                let mut xi = v_add(xi_proj, v_scale(v_t, dt));
                let k_t = R::from_f64(8.0) * g_eff * sqrt_rd;
                let c_t = R::from_f64(2.0 * (5.0 / 6.0_f64).sqrt()) * beta * (k_t * m_eff).sqrt();
                let mut f_t = v_sub(v_scale(xi, -k_t), v_scale(v_t, c_t));
                let f_t_mag = v_norm(f_t);
                let f_t_max = mu * f_n;
                if f_t_mag > f_t_max && f_t_mag > R::from_f64(1e-18) {
                    f_t = v_scale(f_t, f_t_max / f_t_mag);
                    if k_t > R::from_f64(1e-18) {
                        xi = v_scale(f_t, -R::ONE / k_t);
                    }
                }
                self.pair_history.insert((i, j), xi);

                let f_i = v_add(v_scale(n, f_n), f_t);
                let mut tau_i = v_cross(arm_i, f_i);
                let mut tau_j = v_cross(arm_j, v_scale(f_i, -R::ONE));

                // Clamped rolling resistance
                let w_rel = v_sub(self.bodies[i].omega, self.bodies[j].omega);
                let w_mag = v_norm(w_rel);
                if mu_r > R::ZERO && f_n > R::ZERO && w_mag > R::from_f64(1e-12) {
                    let max_invi = self.bodies[i].inv_inertia_body[0]
                        .max(self.bodies[i].inv_inertia_body[1])
                        .max(self.bodies[i].inv_inertia_body[2])
                        .max(self.bodies[j].inv_inertia_body[0])
                        .max(self.bodies[j].inv_inertia_body[1])
                        .max(self.bodies[j].inv_inertia_body[2]);
                    let t_cap = if max_invi > R::ZERO && dt > R::ZERO {
                        w_mag / (R::TWO * max_invi * dt)
                    } else {
                        R::ZERO
                    };
                    let t_mag = (mu_r * r_eff * f_n).min(t_cap);
                    let t_roll = v_scale(w_rel, -t_mag / w_mag);
                    tau_i = v_add(tau_i, t_roll);
                    tau_j = v_sub(tau_j, t_roll);
                }

                // Love-Weber contribution: force on i, branch from i to the minimum-image j.
                {
                    let branch = v_sub(pj, pi);
                    Self::add_virial(&mut self.contact_virial, f_i, branch);
                }
                self.bodies[i].force = v_add(self.bodies[i].force, f_i);
                self.bodies[j].force = v_sub(self.bodies[j].force, f_i);
                self.bodies[i].torque = v_add(self.bodies[i].torque, tau_i);
                self.bodies[j].torque = v_add(self.bodies[j].torque, tau_j);
            }
        }
        self.pair_history.retain(|k, _| active_pairs.contains(k));
        self.last_max_overlap_ratio = max_ov_ratio;
        self.last_platen_force = platen_f_acc.to_f64();
        let wall = WALL_VIRIAL.with(|w| w.get());
        for k in 0..6 {
            self.contact_virial[k] += wall[k];
        }

        // 5. Velocity-Verlet correct
        for b in &mut self.bodies {
            if !b.active || b.inv_mass <= R::ZERO {
                continue;
            }
            if z_locked_2d {
                b.force[2] = R::ZERO;
                b.torque[0] = R::ZERO;
                b.torque[1] = R::ZERO;
            }
            let a = v_scale(b.force, b.inv_mass);
            let alpha = apply_world_inv_inertia(b.quat, b.inv_inertia_body, b.torque);
            b.vel = v_add(b.vel, v_scale(a, half_dt));
            b.omega = v_add(b.omega, v_scale(alpha, half_dt));
            if z_locked_2d {
                b.vel[2] = R::ZERO;
                b.omega[0] = R::ZERO;
                b.omega[1] = R::ZERO;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_mat() -> Material<f64> {
        Material {
            youngs_mod: 1000.0,
            poisson: 0.25,
            friction: 0.3,
            rolling_friction: 0.05,
            restitution: 0.5,
            density: 1.0,
        }
    }

    #[test]
    fn rotated_cuboid_support_matches_analytic() {
        let mat = test_mat();
        let mut b = make_cuboid([1.0, 0.5, 0.25], 0.1, [0.0, 0.0, 0.0], &mat, 0);
        // 90 deg rotation around Z: local +x -> world +y
        let s = (core::f64::consts::FRAC_PI_4).sin();
        b.quat = [s, 0.0, 0.0, s];
        let sup = b.support_world([0.0, 1.0, 0.0]);
        assert!((sup[1] - 1.1).abs() < 1e-6, "expected 1.1, got {}", sup[1]);
    }

    #[test]
    fn gjk_rounding_sphere_contact_is_exact() {
        let mat = test_mat();
        // Two cuboids of half-extent 0.5 and rounding 0.1 => total half-width 0.6.
        // Center separation 1.15 => overlap = 1.2 - 1.15 = 0.05.
        let a = make_cuboid([0.5, 0.5, 0.5], 0.1, [1.15, 0.0, 0.0], &mat, 0);
        let b = make_cuboid([0.5, 0.5, 0.5], 0.1, [0.0, 0.0, 0.0], &mat, 0);
        let c = detect_poly_contact(&a, &b).expect("should detect contact");
        assert!((c.overlap - 0.05).abs() < 1e-5, "overlap={}", c.overlap);
        assert!(c.normal[0] > 0.999, "normal={:?}", c.normal);
    }

    #[test]
    fn epa_overlapping_core_hulls_detected() {
        let mat = test_mat();
        // Core half-extent 0.5, separation 0.8 => core overlap 0.2, total overlap 0.2 + 0.2 = 0.4.
        let a = make_cuboid([0.5, 0.5, 0.5], 0.1, [0.8, 0.0, 0.0], &mat, 0);
        let b = make_cuboid([0.5, 0.5, 0.5], 0.1, [0.0, 0.0, 0.0], &mat, 0);
        let c = detect_poly_contact(&a, &b).expect("EPA should detect overlap");
        assert!((c.overlap - 0.4).abs() < 1e-3, "overlap={}", c.overlap);
    }

    #[test]
    fn wall_bounce_dissipates_energy_and_stays_above_floor() {
        let mat = test_mat();
        let mut sys = PolyhedronSystem::new();
        let b = make_angular_clast(0.5, 0.1, 12, 42, [2.0, 2.0, 1.5], &mat, 0);
        sys.add(b);
        let box_c = ContainerShape::Box {
            width: 5.0,
            depth: 5.0,
            height: 5.0,
            lateral: BoundaryMode::Fixed,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        };
        let dt = 0.002;
        for _ in 0..1500 {
            sys.step(&box_c, &[mat], &[], [0.0, 0.0, -9.81], 1.0, None, 0.0, dt);
        }
        assert!(sys.bodies[0].pos[2] > 0.1 && sys.bodies[0].pos[2] < 1.0);
        assert!(sys.kinetic_energy() < 0.5);
    }

    #[test]
    fn two_polyhedra_collision_conserves_momentum() {
        let mat = test_mat();
        let mut sys = PolyhedronSystem::new();
        let mut a = make_octahedron(0.4, 0.1, [1.5, 2.0, 2.0], &mat, 0);
        let mut b = make_octahedron(0.4, 0.1, [2.7, 2.0, 2.0], &mat, 0);
        a.vel = [1.0, 0.0, 0.0];
        b.vel = [-1.0, 0.0, 0.0];
        sys.add(a);
        sys.add(b);
        let box_c = ContainerShape::Box {
            width: 10.0,
            depth: 10.0,
            height: 10.0,
            lateral: BoundaryMode::Open,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        };
        let p0 = sys.bodies[0].vel[0] / sys.bodies[0].inv_mass
            + sys.bodies[1].vel[0] / sys.bodies[1].inv_mass;
        for _ in 0..200 {
            sys.step(&box_c, &[mat], &[], [0.0, 0.0, 0.0], 1.0, None, 0.0, 0.002);
        }
        let p1 = sys.bodies[0].vel[0] / sys.bodies[0].inv_mass
            + sys.bodies[1].vel[0] / sys.bodies[1].inv_mass;
        assert!((p1 - p0).abs() < 1e-6, "p0={p0}, p1={p1}");
        assert!(sys.bodies[0].vel[0] < 0.0 && sys.bodies[1].vel[0] > 0.0);
    }
}
