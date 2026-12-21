use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::state::{ContactHistory, PairKey, Real, World};

/// Number of hierarchical octave levels in the spatial hash (`0..NUM_LEVELS`).
pub const NUM_LEVELS: usize = 6;

/// Fast, deterministic non-cryptographic hasher for 3D integer grid keys.
#[derive(Clone, Debug, Default)]
struct CellHasher {
    state: u64,
}

impl CellHasher {
    #[inline]
    fn mix(&mut self, val: u64) {
        self.state = (self.state.rotate_left(5) ^ val).wrapping_mul(0x517cc1b727220a95);
    }
}

impl Hasher for CellHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.state;
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        h ^= h >> 27;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let val = u64::from_ne_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            self.mix(val);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut val = 0u64;
            for (k, &b) in rem.iter().enumerate() {
                val |= (b as u64) << (8 * k);
            }
            self.mix(val);
        }
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
}

type CellMap = HashMap<[i64; 3], u32, BuildHasherDefault<CellHasher>>;

/// Atomic-free reverse Compressed Sparse Row (CSR) map from spheres to pairs.
///
/// For sphere `s`, the slice `offsets[s] as usize..offsets[s + 1] as usize` indexes
/// into `pair_idx` and `sign`, where `sign` is `+1` if `s == pairs[p].i` and `-1` if `s == pairs[p].j`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CsrTopology {
    pub offsets: Vec<u32>,
    pub pair_idx: Vec<u32>,
    pub sign: Vec<i8>,
}

/// 6-level hierarchical octave spatial hash broad-phase with Verlet skin tracking.
#[derive(Clone, Debug)]
pub struct SpatialHash<R: Real> {
    base_cell: R,
    pub skin: R,
    built: bool,
    last_periodic: [Option<f64>; 3],
    last_active: Vec<u8>,
    last_cell: Vec<[i32; 3]>,
    last_offset: Vec<[R; 3]>,
    last_radius: Vec<R>,
    positions: Vec<[f64; 3]>,
    levels: Vec<u8>,
    next: Vec<u32>,
    tables: [CellMap; NUM_LEVELS],
}

impl<R: Real> SpatialHash<R> {
    /// Creates a new hierarchical spatial hash with the given base cell size and Verlet skin.
    pub fn new(base_cell: R, skin: R) -> Self {
        assert!(
            base_cell.is_finite() && base_cell > R::ZERO,
            "base_cell must be finite and positive"
        );
        assert!(
            skin.is_finite() && skin >= R::ZERO,
            "skin must be finite and non-negative"
        );
        Self {
            base_cell,
            skin,
            built: false,
            last_periodic: [None; 3],
            last_active: Vec::new(),
            last_cell: Vec::new(),
            last_offset: Vec::new(),
            last_radius: Vec::new(),
            positions: Vec::new(),
            levels: Vec::new(),
            next: Vec::new(),
            tables: std::array::from_fn(|_| CellMap::default()),
        }
    }

    /// Returns `true` if the broad-phase neighbor list must be rebuilt.
    ///
    /// Triggers on first build, zero skin, particle count/activity/radius/periodicity changes,
    /// or when any active sphere has displaced by at least `skin / 2` since the last build.
    pub fn needs_rebuild(&self, world: &World<R>) -> bool {
        if !self.built || self.skin <= R::ZERO {
            return true;
        }
        let n = world.active.len();
        if n != self.last_active.len() {
            return true;
        }

        let periodic = world.container.periodic_axes();
        for d in 0..3 {
            let cur = periodic[d].map(|p| p.length_f64);
            if cur != self.last_periodic[d] {
                return true;
            }
        }

        let half_skin = self.skin * R::HALF;
        let half_skin_sq = half_skin * half_skin;

        for i in 0..n {
            if world.active[i] != self.last_active[i] {
                return true;
            }
            if world.active[i] == 0 {
                continue;
            }
            if world.radius[i] != self.last_radius[i] {
                return true;
            }
            let disp = world.lattice.rel_vec(
                self.last_cell[i],
                self.last_offset[i],
                world.cell[i],
                world.offset[i],
                periodic,
            );
            let disp_sq = disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2];
            if !disp_sq.is_finite() || disp_sq >= half_skin_sq {
                return true;
            }
        }

        false
    }

    /// Rebuilds the hierarchical spatial hash and returns deterministic sorted unique
    /// candidate pairs (`dist_sq <= (r_i + r_j + skin)^2`) along with their reverse CSR topology.
    pub fn build_pairs(&mut self, world: &World<R>) -> (Vec<PairKey>, CsrTopology) {
        let n = world.active.len();
        assert!(n < u32::MAX as usize, "sphere count exceeds u32::MAX - 1");

        let periodic = world.container.periodic_axes();
        let base_cell_f64 = self.base_cell.to_f64();
        let skin_f64 = self.skin.to_f64();

        self.built = true;
        self.last_periodic = [
            periodic[0].map(|p| p.length_f64),
            periodic[1].map(|p| p.length_f64),
            periodic[2].map(|p| p.length_f64),
        ];
        self.last_active.clear();
        self.last_active.extend_from_slice(&world.active);
        self.last_cell.clear();
        self.last_cell.extend_from_slice(&world.cell);
        self.last_offset.clear();
        self.last_offset.extend_from_slice(&world.offset);
        self.last_radius.clear();
        self.last_radius.extend_from_slice(&world.radius);

        if n == 0 {
            for table in &mut self.tables {
                table.clear();
            }
            return (
                Vec::new(),
                CsrTopology {
                    offsets: vec![0],
                    pair_idx: Vec::new(),
                    sign: Vec::new(),
                },
            );
        }

        self.positions.clear();
        self.positions.resize(n, [0.0; 3]);
        self.levels.clear();
        self.levels.resize(n, 0);
        self.next.clear();
        self.next.resize(n, u32::MAX);

        let mut level_count = [0usize; NUM_LEVELS];
        let mut max_radius = [0.0f64; NUM_LEVELS];

        for i in 0..n {
            if world.active[i] == 0 {
                continue;
            }
            let mut pos = world.lattice.to_abs_f64(world.cell[i], world.offset[i]);
            for d in 0..3 {
                if let Some(axis) = periodic[d] {
                    let len = axis.length_f64;
                    if len > 0.0 {
                        let mut w = pos[d].rem_euclid(len);
                        if w >= len || w < 0.0 {
                            w = 0.0;
                        }
                        pos[d] = w;
                    }
                }
            }
            self.positions[i] = pos;

            let r_f64 = world.radius[i].to_f64().max(0.0);
            let level = assign_level(r_f64, base_cell_f64);
            self.levels[i] = level as u8;
            level_count[level] += 1;
            if r_f64 > max_radius[level] {
                max_radius[level] = r_f64;
            }
        }

        let mut level_cell_size = [[0.0f64; 3]; NUM_LEVELS];
        let mut level_n_cells = [[0i64; 3]; NUM_LEVELS];
        let mut prefix_max_r = 0.0f64;

        for l in 0..NUM_LEVELS {
            self.tables[l].clear();
            if max_radius[l] > prefix_max_r {
                prefix_max_r = max_radius[l];
            }
            if level_count[l] == 0 {
                continue;
            }

            let octave_size = base_cell_f64 * (1u64 << l) as f64;
            let required_dist = (prefix_max_r + max_radius[l] + skin_f64) * (1.0 + 1e-6);
            let h_l = required_dist.max(octave_size).max(1e-12);

            for d in 0..3 {
                if let Some(axis) = periodic[d] {
                    let len = axis.length_f64;
                    if len > 0.0 {
                        let nc = (len / h_l).floor().clamp(1.0, (1i64 << 50) as f64) as i64;
                        level_n_cells[l][d] = nc;
                        level_cell_size[l][d] = len / (nc as f64);
                    } else {
                        level_n_cells[l][d] = 0;
                        level_cell_size[l][d] = h_l;
                    }
                } else {
                    level_n_cells[l][d] = 0;
                    level_cell_size[l][d] = h_l;
                }
            }
        }

        for i in 0..n {
            if world.active[i] == 0 {
                continue;
            }
            let l = self.levels[i] as usize;
            let key = cell_coords(self.positions[i], level_cell_size[l], level_n_cells[l]);
            let prev = self.tables[l].insert(key, i as u32).unwrap_or(u32::MAX);
            self.next[i] = prev;
        }

        let mut pairs = Vec::new();
        let skin = self.skin;

        for i in 0..n {
            if world.active[i] == 0 {
                continue;
            }
            let l_i = self.levels[i] as usize;
            let pos_i = self.positions[i];
            let cell_i = world.cell[i];
            let off_i = world.offset[i];
            let r_i = world.radius[i];

            for target_l in l_i..NUM_LEVELS {
                if level_count[target_l] == 0 {
                    continue;
                }
                let table = &self.tables[target_l];
                let c = cell_coords(pos_i, level_cell_size[target_l], level_n_cells[target_l]);
                let (xs, nx) = neighbor_axis_coords(c[0], level_n_cells[target_l][0]);
                let (ys, ny) = neighbor_axis_coords(c[1], level_n_cells[target_l][1]);
                let (zs, nz) = neighbor_axis_coords(c[2], level_n_cells[target_l][2]);
                let same_level = target_l == l_i;

                for &gx in &xs[..nx] {
                    for &gy in &ys[..ny] {
                        for &gz in &zs[..nz] {
                            if let Some(&head) = table.get(&[gx, gy, gz]) {
                                let mut cur = head;
                                while cur != u32::MAX {
                                    let j = cur as usize;
                                    cur = self.next[j];

                                    if same_level && j <= i {
                                        continue;
                                    }

                                    let rel = world.lattice.rel_vec(
                                        cell_i,
                                        off_i,
                                        world.cell[j],
                                        world.offset[j],
                                        periodic,
                                    );
                                    let dist_sq =
                                        rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
                                    let cutoff = r_i + world.radius[j] + skin;
                                    if dist_sq <= cutoff * cutoff {
                                        pairs.push(PairKey::new(i as u32, j as u32));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        pairs.sort_unstable();
        pairs.dedup();
        let csr = build_csr(n, &pairs);
        (pairs, csr)
    }
}

#[inline]
fn assign_level(radius: f64, base_cell: f64) -> usize {
    let ratio = (2.0 * radius) / base_cell;
    if ratio <= 1.0 {
        0
    } else {
        (ratio.log2().floor() as isize).clamp(0, (NUM_LEVELS - 1) as isize) as usize
    }
}

#[inline]
fn cell_coords(pos: [f64; 3], cell_size: [f64; 3], n_cells: [i64; 3]) -> [i64; 3] {
    let mut c = [0i64; 3];
    for d in 0..3 {
        let idx = (pos[d] / cell_size[d]).floor() as i64;
        c[d] = if n_cells[d] > 0 {
            idx.clamp(0, n_cells[d] - 1)
        } else {
            idx
        };
    }
    c
}

#[inline]
fn neighbor_axis_coords(c: i64, n_cells: i64) -> ([i64; 3], usize) {
    if n_cells <= 0 {
        ([c - 1, c, c + 1], 3)
    } else if n_cells == 1 {
        ([0, 0, 0], 1)
    } else if n_cells == 2 {
        ([0, 1, 0], 2)
    } else {
        let prev = if c == 0 { n_cells - 1 } else { c - 1 };
        let next = if c + 1 == n_cells { 0 } else { c + 1 };
        ([prev, c, next], 3)
    }
}

fn build_csr(n_spheres: usize, pairs: &[PairKey]) -> CsrTopology {
    let mut counts = vec![0u32; n_spheres];
    for pair in pairs {
        counts[pair.i as usize] += 1;
        counts[pair.j as usize] += 1;
    }

    let mut offsets = Vec::with_capacity(n_spheres + 1);
    let mut acc = 0u32;
    offsets.push(0);
    for &c in &counts {
        acc = acc.checked_add(c).expect("CSR edge count overflow");
        offsets.push(acc);
    }

    let total = acc as usize;
    let mut pair_idx = vec![0u32; total];
    let mut sign = vec![0i8; total];
    let mut cursor = offsets[..n_spheres].to_vec();

    for (p, pair) in pairs.iter().enumerate() {
        let pi = pair.i as usize;
        let slot_i = cursor[pi] as usize;
        pair_idx[slot_i] = p as u32;
        sign[slot_i] = 1;
        cursor[pi] += 1;

        let pj = pair.j as usize;
        let slot_j = cursor[pj] as usize;
        pair_idx[slot_j] = p as u32;
        sign[slot_j] = -1;
        cursor[pj] += 1;
    }

    CsrTopology {
        offsets,
        pair_idx,
        sign,
    }
}

/// Remaps contact history from `old_pairs` to `new_pairs` in `O(|old| + |new|)` time
/// using a two-pointer merge on sorted slices.
pub fn remap_history<R: Real>(
    old_pairs: &[PairKey],
    old_hist: &[ContactHistory<R>],
    new_pairs: &[PairKey],
) -> Vec<ContactHistory<R>> {
    assert_eq!(
        old_pairs.len(),
        old_hist.len(),
        "old_pairs and old_hist must have equal length"
    );

    let mut new_hist = Vec::with_capacity(new_pairs.len());
    let mut oi = 0usize;
    let old_len = old_pairs.len();

    for &np in new_pairs {
        while oi < old_len && old_pairs[oi] < np {
            oi += 1;
        }
        if oi < old_len && old_pairs[oi] == np {
            new_hist.push(old_hist[oi]);
        } else {
            new_hist.push(ContactHistory::default());
        }
    }

    new_hist
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{
        BoundaryMode, ContainerShape, FluidParams, Lattice, Material, PeriodicAxis,
    };
    use crate::units::UnitSystem;

    fn make_periodic_axis(lattice: &Lattice<f64>, length: f64) -> PeriodicAxis<f64> {
        let cells = (length / lattice.h_p_f64).round() as i32;
        let rem = length - (cells as f64) * lattice.h_p_f64;
        PeriodicAxis {
            cells,
            rem,
            length_f64: length,
        }
    }

    fn make_world(
        spheres: &[([f64; 3], f64, u8)],
        periodic_xy: Option<(f64, f64)>,
    ) -> World<f64> {
        let lattice = Lattice::<f64>::new(0);
        let (width, depth, lateral, periodic_x, periodic_y) = match periodic_xy {
            Some((lx, ly)) => (
                lx,
                ly,
                BoundaryMode::Periodic,
                Some(make_periodic_axis(&lattice, lx)),
                Some(make_periodic_axis(&lattice, ly)),
            ),
            None => (1000.0, 1000.0, BoundaryMode::Fixed, None, None),
        };

        let n = spheres.len();
        let mut cell = Vec::with_capacity(n);
        let mut offset = Vec::with_capacity(n);
        let mut radius = Vec::with_capacity(n);
        let mut active = Vec::with_capacity(n);

        for &(pos, r, act) in spheres {
            let (c, o) = lattice.from_abs_f64(pos);
            cell.push(c);
            offset.push(o);
            radius.push(r);
            active.push(act);
        }

        World {
            units: UnitSystem {
                l0_m: 1.0,
                rho0_kg_m3: 1.0,
                e0_pa: 1.0,
                m0_kg: 1.0,
                t0_s: 1.0,
                f0_n: 1.0,
                v0_m_s: 1.0,
                a0_m_s2: 1.0,
            },
            lattice,
            container: ContainerShape::Box {
                width,
                depth,
                height: 1000.0,
                lateral,
                periodic_x,
                periodic_y,
                z_locked_2d: false,
            },
            fluid: FluidParams {
                enabled: false,
                density: 0.0,
                viscosity: 0.0,
                velocity: [0.0; 3],
                drag_c1: 0.0,
                drag_c2: 0.0,
                hindered_exponent: 0.0,
            },
            gravity: [0.0, 0.0, -9.81],
            materials: vec![Material {
                youngs_mod: 1.0e6,
                poisson: 0.3,
                friction: 0.5,
                rolling_friction: 0.05,
                restitution: 0.5,
                density: 2650.0,
            }],
            material_plastic: Vec::new(),
            external_platen: false,
            stiffness_scale: 1.0,
            platen_z: None,
            platen_vz: 0.0,
            step: 0,
            time: 0.0,
            cell,
            offset,
            vel: vec![[0.0; 3]; n],
            omega: vec![[0.0; 3]; n],
            force: vec![[0.0; 3]; n],
            torque: vec![[0.0; 3]; n],
            radius,
            inv_mass: vec![1.0; n],
            inv_inertia: vec![1.0; n],
            mat_id: vec![0; n],
            active,
        }
    }

    fn brute_force_pairs(world: &World<f64>, skin: f64) -> Vec<PairKey> {
        let n = world.active.len();
        let periodic = world.container.periodic_axes();
        let mut expected = Vec::new();
        for i in 0..n {
            if world.active[i] == 0 {
                continue;
            }
            for j in (i + 1)..n {
                if world.active[j] == 0 {
                    continue;
                }
                let rel = world.lattice.rel_vec(
                    world.cell[i],
                    world.offset[i],
                    world.cell[j],
                    world.offset[j],
                    periodic,
                );
                let dist_sq = rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2];
                let cutoff = world.radius[i] + world.radius[j] + skin;
                if dist_sq <= cutoff * cutoff {
                    expected.push(PairKey::new(i as u32, j as u32));
                }
            }
        }
        expected.sort_unstable();
        expected
    }

    #[test]
    fn sorted_unique_pairs_and_needs_rebuild() {
        let mut world = make_world(
            &[
                ([0.0, 0.0, 0.0], 0.5, 1),
                ([1.05, 0.0, 0.0], 0.5, 1), // within r_i + r_j + skin (1.2)
                ([0.5, 0.5, 0.0], 0.5, 1),  // close to both 0 and 1
                ([0.1, 0.0, 0.0], 0.5, 0),  // inactive: must be ignored
                ([5.0, 5.0, 5.0], 0.5, 1),  // isolated
            ],
            None,
        );

        let skin = 0.2;
        let mut hash = SpatialHash::new(1.0, skin);
        assert!(hash.needs_rebuild(&world));

        let (pairs, _csr) = hash.build_pairs(&world);
        let expected = brute_force_pairs(&world, skin);

        assert_eq!(pairs, expected);
        assert_eq!(
            pairs,
            vec![PairKey::new(0, 1), PairKey::new(0, 2), PairKey::new(1, 2)]
        );
        for w in pairs.windows(2) {
            assert!(w[0] < w[1], "pairs must be strictly sorted and unique");
        }
        for p in &pairs {
            assert!(p.i < p.j);
        }

        // Immediately after rebuild, no rebuild needed.
        assert!(!hash.needs_rebuild(&world));

        // Displacement below skin/2 (0.09 < 0.1) should not trigger rebuild.
        let (c, o) = world.lattice.from_abs_f64([0.09, 0.0, 0.0]);
        world.cell[0] = c;
        world.offset[0] = o;
        assert!(!hash.needs_rebuild(&world));

        // Displacement >= skin/2 (0.11 >= 0.1) must trigger rebuild.
        let (c, o) = world.lattice.from_abs_f64([0.11, 0.0, 0.0]);
        world.cell[0] = c;
        world.offset[0] = o;
        assert!(hash.needs_rebuild(&world));
    }

    #[test]
    fn polydisperse_8_to_1_and_64_to_1_detection() {
        let world = make_world(
            &[
                ([0.0, 0.0, 0.0], 0.5, 1),       // level 0 (small)
                ([4.45, 0.0, 0.0], 4.0, 1),      // level 3 (8:1 ratio, touches 0)
                ([-32.55, 0.0, 0.0], 32.0, 1),   // level 5 (64:1 ratio, touches 0)
                ([4.45, 4.55, 0.0], 0.5, 1),     // level 0 (touches 1 within skin)
                ([100.0, 100.0, 100.0], 0.5, 1), // far away
            ],
            None,
        );

        let skin = 0.1;
        let mut hash = SpatialHash::new(1.0, skin);
        let (pairs, _) = hash.build_pairs(&world);
        let expected = brute_force_pairs(&world, skin);

        assert_eq!(pairs, expected);
        assert_eq!(
            pairs,
            vec![PairKey::new(0, 1), PairKey::new(0, 2), PairKey::new(1, 3)]
        );
    }

    #[test]
    fn periodic_wrap_detection() {
        let world = make_world(
            &[
                ([0.2, 8.0, 5.0], 0.5, 1),    // wraps in X with 1
                ([15.75, 8.0, 5.0], 0.5, 1),  // wraps in X with 0
                ([8.0, 0.2, 5.0], 0.5, 1),    // wraps in Y with 3
                ([8.0, 15.75, 5.0], 0.5, 1),  // wraps in Y with 2
                ([0.1, 0.1, 5.0], 0.5, 1),    // corner wrap + polydisperse with 5
                ([14.5, 14.5, 5.0], 2.0, 1),  // corner wrap + polydisperse with 4
                ([8.0, 8.0, 5.0], 0.5, 1),    // center, isolated
            ],
            Some((16.0, 16.0)),
        );

        let skin = 0.1;
        let mut hash = SpatialHash::new(1.0, skin);
        let (pairs, _) = hash.build_pairs(&world);
        let expected = brute_force_pairs(&world, skin);

        assert_eq!(pairs, expected);
        assert_eq!(
            pairs,
            vec![PairKey::new(0, 1), PairKey::new(2, 3), PairKey::new(4, 5)]
        );
    }

    #[test]
    fn csr_consistency() {
        let world = make_world(
            &[
                ([0.0, 0.0, 0.0], 0.6, 1),
                ([0.9, 0.0, 0.0], 0.6, 1),
                ([0.45, 0.7, 0.0], 0.6, 1),
                ([1.8, 0.0, 0.0], 0.6, 1),
                ([20.0, 20.0, 20.0], 0.6, 1),
            ],
            None,
        );

        let mut hash = SpatialHash::new(1.0, 0.1);
        let (pairs, csr) = hash.build_pairs(&world);
        let n = world.active.len();

        assert_eq!(csr.offsets.len(), n + 1);
        assert_eq!(csr.offsets[0], 0);
        assert_eq!(csr.offsets[n] as usize, 2 * pairs.len());
        assert_eq!(csr.pair_idx.len(), 2 * pairs.len());
        assert_eq!(csr.sign.len(), 2 * pairs.len());

        let mut pair_seen_pos = vec![0usize; pairs.len()];
        let mut pair_seen_neg = vec![0usize; pairs.len()];

        for s in 0..n {
            let start = csr.offsets[s] as usize;
            let end = csr.offsets[s + 1] as usize;
            assert!(start <= end);

            let slice_p = &csr.pair_idx[start..end];
            let slice_s = &csr.sign[start..end];

            for w in slice_p.windows(2) {
                assert!(w[0] < w[1], "per-sphere CSR pair_idx must be strictly sorted");
            }

            for (&p_idx, &sgn) in slice_p.iter().zip(slice_s.iter()) {
                let p = pairs[p_idx as usize];
                if sgn == 1 {
                    assert_eq!(p.i as usize, s);
                    pair_seen_pos[p_idx as usize] += 1;
                } else if sgn == -1 {
                    assert_eq!(p.j as usize, s);
                    pair_seen_neg[p_idx as usize] += 1;
                } else {
                    panic!("invalid CSR sign: {sgn}");
                }
            }
        }

        for p_idx in 0..pairs.len() {
            assert_eq!(pair_seen_pos[p_idx], 1);
            assert_eq!(pair_seen_neg[p_idx], 1);
        }
    }

    #[test]
    fn remap_history_merges_sorted_pairs() {
        let old_pairs = vec![
            PairKey::new(0, 2),
            PairKey::new(1, 3),
            PairKey::new(2, 5),
        ];
        let old_hist = vec![
            ContactHistory {
                xi_t: [1.0, 2.0, 3.0],
                xi_r: [0.1, 0.2, 0.3],
                plastic_state: 0.5,
                max_overlap: 0.0,
            },
            ContactHistory {
                xi_t: [4.0, 5.0, 6.0],
                xi_r: [0.4, 0.5, 0.6],
                plastic_state: 0.7,
                max_overlap: 0.0,
            },
            ContactHistory {
                xi_t: [7.0, 8.0, 9.0],
                xi_r: [0.7, 0.8, 0.9],
                plastic_state: 0.9,
                max_overlap: 0.0,
            },
        ];

        let new_pairs = vec![
            PairKey::new(0, 1), // new (before old)
            PairKey::new(0, 2), // kept (old[0])
            PairKey::new(1, 4), // new (middle)
            PairKey::new(2, 5), // kept (old[2])
            PairKey::new(3, 6), // new (after old)
        ];

        let remapped = remap_history(&old_pairs, &old_hist, &new_pairs);
        assert_eq!(remapped.len(), new_pairs.len());

        assert_eq!(remapped[0].xi_t, [0.0, 0.0, 0.0]);
        assert_eq!(remapped[0].xi_r, [0.0, 0.0, 0.0]);
        assert_eq!(remapped[0].plastic_state, 0.0);

        assert_eq!(remapped[1].xi_t, [1.0, 2.0, 3.0]);
        assert_eq!(remapped[1].xi_r, [0.1, 0.2, 0.3]);
        assert_eq!(remapped[1].plastic_state, 0.5);

        assert_eq!(remapped[2].xi_t, [0.0, 0.0, 0.0]);
        assert_eq!(remapped[2].xi_r, [0.0, 0.0, 0.0]);
        assert_eq!(remapped[2].plastic_state, 0.0);

        assert_eq!(remapped[3].xi_t, [7.0, 8.0, 9.0]);
        assert_eq!(remapped[3].xi_r, [0.7, 0.8, 0.9]);
        assert_eq!(remapped[3].plastic_state, 0.9);

        assert_eq!(remapped[4].xi_t, [0.0, 0.0, 0.0]);
        assert_eq!(remapped[4].xi_r, [0.0, 0.0, 0.0]);
        assert_eq!(remapped[4].plastic_state, 0.0);
    }
}
