use rayon::prelude::*;

use crate::bonds::{BondSystem, DuctileMode};
use crate::clump::ClumpSystem;
use crate::polyhedra::PolyhedronSystem;
use crate::contact::{eval_pair_contact, eval_wall_contacts, PairForceOutput};
use crate::fluid::FluidField;
use crate::platen::CompactionPlaten;
use crate::grid::{remap_history, CsrTopology, SpatialHash};
use crate::state::{ContactHistory, ContainerShape, FrameSummary, PairKey, Real, World};

pub struct SimEngine<R: Real> {
    pub world: World<R>,
    pub grid: SpatialHash<R>,
    pub pairs: Vec<PairKey>,
    pub csr: CsrTopology,
    pub history: Vec<ContactHistory<R>>,
    pub wall_history: Vec<[ContactHistory<R>; 7]>,
    pub last_platen_force: f64,
    pub last_max_overlap_ratio: f64,
    pub clumps: ClumpSystem,
    pub fluid_field: Option<FluidField<R>>,
    pub compaction_platen: Option<CompactionPlaten<R>>,
    pub bonds: BondSystem<R>,
    pub polyhedra: PolyhedronSystem<R>,
    pair_scratch: Vec<PairForceOutput<R>>,
}

impl<R: Real> SimEngine<R> {
    pub fn new(world: World<R>, base_cell: R, skin: R) -> Self {
        let mut grid = SpatialHash::new(base_cell, skin);
        let n = world.cell.len();
        let (pairs, csr) = grid.build_pairs(&world);
        let history = vec![ContactHistory::default(); pairs.len()];
        let wall_history = vec![[ContactHistory::default(); 7]; n];
        let pair_scratch = Vec::with_capacity(pairs.len());

        Self {
            world,
            grid,
            pairs,
            csr,
            history,
            wall_history,
            last_platen_force: 0.0,
            last_max_overlap_ratio: 0.0,
            clumps: ClumpSystem::new(),
            fluid_field: None,
            compaction_platen: None,
            bonds: BondSystem::new(DuctileMode::Rigid),
            polyhedra: PolyhedronSystem::new(),
            pair_scratch,
        }
    }

    /// Replace per-pair contact outputs with values downloaded from the GPU.
    pub fn set_pair_forces_from_gpu(&mut self, vals: &[([f32; 4], [f32; 4], [f32; 4])]) {
        self.pair_scratch = vals
            .iter()
            .map(|(f, ti, tj)| {
                let mut o = PairForceOutput::<R>::zero();
                o.force_on_i = [R::from_f64(f[0] as f64), R::from_f64(f[1] as f64), R::from_f64(f[2] as f64)];
                o.torque_on_i = [R::from_f64(ti[0] as f64), R::from_f64(ti[1] as f64), R::from_f64(ti[2] as f64)];
                o.torque_on_j = [R::from_f64(tj[0] as f64), R::from_f64(tj[1] as f64), R::from_f64(tj[2] as f64)];
                o
            })
            .collect();
        if self.pair_scratch.len() != self.pairs.len() {
            self.pair_scratch.resize(self.pairs.len(), PairForceOutput::<R>::zero());
        }
    }

    pub fn pair_forces(&self) -> &[PairForceOutput<R>] {
        &self.pair_scratch
    }

    fn container_area_and_height(&self) -> (f64, f64) {
        match &self.world.container {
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
        }
    }

    fn compute_porosity(&self) -> f64 {
        let (area, container_height) = self.container_area_and_height();
        let h_eff = self
            .world
            .platen_z
            
            .unwrap_or(container_height);
        let total_vol = area * h_eff;
        if total_vol <= 0.0 {
            return 1.0;
        }

        let n = self.world.cell.len();
        let mut solid_vol = 0.0_f64;
        let coeff = (4.0 / 3.0) * std::f64::consts::PI;
        for i in 0..n {
            if self.world.active[i] != 0 {
                let r = self.world.radius[i].to_f64();
                solid_vol += coeff * r * r * r;
            }
        }
        solid_vol += self.polyhedra.total_volume();
        (1.0 - solid_vol / total_vol).clamp(0.0, 1.0)
    }

    pub fn compute_forces(&mut self, dt: R) {
        let n = self.world.cell.len();

        // 1. Ensure wall_history length matches world particle count.
        if self.wall_history.len() != n {
            self.wall_history.resize(n, [ContactHistory::default(); 7]);
        }

        // 2. Rebuild broad-phase pairs, CSR topology, and remap contact history if needed.
        if self.grid.needs_rebuild(&self.world) {
            let (new_pairs, new_csr) = self.grid.build_pairs(&self.world);
            self.history = remap_history(&self.pairs, &self.history, &new_pairs);
            self.pairs = new_pairs;
            self.csr = new_csr;
        }
        if self.history.len() != self.pairs.len() {
            self.history
                .resize(self.pairs.len(), ContactHistory::default());
        }

        // 3. Parallel pair contact evaluation into scratch buffer.
        {
            let world_ref = &self.world;
            self.pair_scratch.clear();
            let sphere_to_clump = &self.clumps.sphere_to_clump;
            // Contacts are skipped only for intact bonds while Tier-B bonding is active (O(1) cached lookup).
            let bonded_pairs = &self.bonds.bonded_pairs;
            let use_bonds = self.bonds.mode == crate::bonds::DuctileMode::Bonded && !bonded_pairs.is_empty();
            self.pairs
                .par_iter()
                .zip(self.history.par_iter_mut())
                .map(|(&pair, hist)| {
                    let ci = sphere_to_clump.get(pair.i as usize).copied().flatten();
                    let cj = sphere_to_clump.get(pair.j as usize).copied().flatten();
                    if ci.is_some() && ci == cj {
                        return PairForceOutput::default();
                    }
                    if use_bonds
                        && bonded_pairs.contains(&((pair.i as usize).min(pair.j as usize), (pair.i as usize).max(pair.j as usize)))
                    {
                        return PairForceOutput::default();
                    }
                    eval_pair_contact(world_ref, pair, hist, dt)
                })
                .collect_into_vec(&mut self.pair_scratch);
        }

        let mut max_overlap_ratio = 0.0_f64;
        for out in &self.pair_scratch {
            let ov = out.overlap_ratio.to_f64();
            if ov > max_overlap_ratio {
                max_overlap_ratio = ov;
            }
        }

        // 4. Atomic-free CSR gather into world.force and world.torque.
        {
            let csr = &self.csr;
            let outputs = &self.pair_scratch;
            let active = &self.world.active;
            self.world
                .force
                .par_iter_mut()
                .zip(self.world.torque.par_iter_mut())
                .enumerate()
                .for_each(|(i, (f_i, t_i))| {
                    if active[i] == 0 {
                        *f_i = [R::ZERO; 3];
                        *t_i = [R::ZERO; 3];
                        return;
                    }
                    let mut fx = R::ZERO;
                    let mut fy = R::ZERO;
                    let mut fz = R::ZERO;
                    let mut tx = R::ZERO;
                    let mut ty = R::ZERO;
                    let mut tz = R::ZERO;

                    if i + 1 < csr.offsets.len() {
                        let start = csr.offsets[i] as usize;
                        let end = csr.offsets[i + 1] as usize;
                        for k in start..end {
                            let out = &outputs[csr.pair_idx[k] as usize];
                            if csr.sign[k] > 0 {
                                fx = fx + out.force_on_i[0];
                                fy = fy + out.force_on_i[1];
                                fz = fz + out.force_on_i[2];
                                tx = tx + out.torque_on_i[0];
                                ty = ty + out.torque_on_i[1];
                                tz = tz + out.torque_on_i[2];
                            } else {
                                fx = fx - out.force_on_i[0];
                                fy = fy - out.force_on_i[1];
                                fz = fz - out.force_on_i[2];
                                tx = tx + out.torque_on_j[0];
                                ty = ty + out.torque_on_j[1];
                                tz = tz + out.torque_on_j[2];
                            }
                        }
                    }

                    *f_i = [fx, fy, fz];
                    *t_i = [tx, ty, tz];
                });
        }

        // 5. Gravity, one-way fluid buoyancy & exact Ferguson-Church drag, and wall contacts.
        let has_clumps_now = !self.clumps.clumps.is_empty();
        self.world.external_platen = self.compaction_platen.is_some();
        let hindered_factor =
            if self.world.fluid.enabled && self.world.fluid.hindered_exponent > R::ZERO {
                let phi = self.compute_porosity().clamp(0.1, 1.0);
                R::from_f64(phi).powf(R::ZERO - self.world.fluid.hindered_exponent)
            } else {
                R::ONE
            };

        let four_thirds_pi = R::from_f64(4.0 / 3.0) * R::PI;
        let three_quarters = R::from_f64(0.75);
        let four = R::from_f64(4.0);
        let mut platen_force = 0.0_f64;

        for i in 0..n {
            if self.world.active[i] == 0 {
                self.wall_history[i] = [ContactHistory::default(); 7];
                continue;
            }

            let inv_m = self.world.inv_mass[i];
            if inv_m > R::ZERO {
                let mass = R::ONE / inv_m;
                // Clump sub-spheres carry 1/M_total; gravity is applied once per clump in predict/correct_clumps.
                let g = if has_clumps_now && self.clumps.sphere_to_clump.get(i).copied().flatten().is_some() {
                    [R::ZERO; 3]
                } else {
                    self.world.gravity
                };
                self.world.force[i][0] = self.world.force[i][0] + mass * g[0];
                self.world.force[i][1] = self.world.force[i][1] + mass * g[1];
                self.world.force[i][2] = self.world.force[i][2] + mass * g[2];

                if self.world.fluid.enabled && !self.fluid_field.as_ref().is_some_and(|f| f.enabled) {
                    let rho_f = self.world.fluid.density;
                    let r = self.world.radius[i];
                    let mut d = R::TWO * r;
                    if !self.bonds.bonds.is_empty() && self.bonds.mode == crate::bonds::DuctileMode::Bonded {
                        // Bonded cluster sub-spheres settle at the cluster's hydrodynamic equivalent diameter
                        d = d * R::from_f64(2.4);
                    }
                    let vol = four_thirds_pi * r * r * r;

                    // Buoyancy force: -rho_f * vol * g_world (even for clump sub-spheres).
                    let buoy_mass = rho_f * vol;
                    let gw = self.world.gravity;
                    self.world.force[i][0] = self.world.force[i][0] - buoy_mass * gw[0];
                    self.world.force[i][1] = self.world.force[i][1] - buoy_mass * gw[1];
                    self.world.force[i][2] = self.world.force[i][2] - buoy_mass * gw[2];

                    // Exact Ferguson-Church drag:
                    // Solve u^2 - (speed * sqrt(0.75 * c2 / d)) * u - speed * c1 * nu / d^2 = 0
                    // => drag_mag = vol * rho_f * u^2.
                    if rho_f > R::ZERO && d > R::ZERO {
                        let v_rel = [
                            self.world.fluid.velocity[0] - self.world.vel[i][0],
                            self.world.fluid.velocity[1] - self.world.vel[i][1],
                            self.world.fluid.velocity[2] - self.world.vel[i][2],
                        ];
                        let speed = (v_rel[0] * v_rel[0]
                            + v_rel[1] * v_rel[1]
                            + v_rel[2] * v_rel[2])
                            .sqrt();

                        if speed > R::EPSILON {
                            let nu = self.world.fluid.viscosity / rho_f;
                            let c1 = self.world.fluid.drag_c1.max(R::ZERO);
                            let c2 = self.world.fluid.drag_c2.max(R::ZERO);
                            let b = speed * (three_quarters * c2 / d).sqrt();
                            let c = speed * c1 * nu / (d * d);
                            let disc = (b * b + four * c).max(R::ZERO);
                            let u = R::HALF * (b + disc.sqrt());
                            let drag_mag = vol * rho_f * u * u * hindered_factor;
                            let scale = drag_mag / speed;

                            self.world.force[i][0] = self.world.force[i][0] + scale * v_rel[0];
                            self.world.force[i][1] = self.world.force[i][1] + scale * v_rel[1];
                            self.world.force[i][2] = self.world.force[i][2] + scale * v_rel[2];
                        }
                    }
                }
            }

            let (wf, wt, platen_fz, wall_ov) =
                eval_wall_contacts(&self.world, i, &mut self.wall_history[i], dt);
            self.world.force[i][0] = self.world.force[i][0] + wf[0];
            self.world.force[i][1] = self.world.force[i][1] + wf[1];
            self.world.force[i][2] = self.world.force[i][2] + wf[2];
            self.world.torque[i][0] = self.world.torque[i][0] + wt[0];
            self.world.torque[i][1] = self.world.torque[i][1] + wt[1];
            self.world.torque[i][2] = self.world.torque[i][2] + wt[2];

            platen_force += platen_fz.to_f64();
            let wall_ov_f64 = wall_ov.to_f64();
            if wall_ov_f64 > max_overlap_ratio {
                max_overlap_ratio = wall_ov_f64;
            }
        }

        // 5b. Phase 1 prescribed fluid flow field (if configured).
        if let Some(ref ff) = self.fluid_field {
            if ff.enabled {
                let phi = self.compute_porosity().clamp(0.2, 1.0);
                let dm = if !self.bonds.bonds.is_empty() && self.bonds.mode == crate::bonds::DuctileMode::Bonded { 2.4 } else { 1.0 };
                ff.apply_fluid_forces_with_drag_mult(&mut self.world, phi, dm);
            }
        }

        // 5c. Phase 1 compaction platen (vertical or oblique, if configured).
        if let Some(ref mut platen) = self.compaction_platen {
            let pf = platen.eval_and_apply_contacts(&mut self.world);
            platen_force += pf;
        }

        // 5c'. Sphere-polyhedron contacts (polyhedron reactions applied in polyhedra.step).
        if !self.polyhedra.is_empty() {
            let ov = self.polyhedra.sphere_contacts(&mut self.world, dt);
            if ov > max_overlap_ratio {
                max_overlap_ratio = ov;
            }
        }

        // 5d. Phase 2 Tier-B bonded ductile cluster forces & torques.
        self.bonds.eval_bonds(&mut self.world, dt);

        // 6. Update diagnostic observables.
        self.last_platen_force = platen_force + self.polyhedra.last_platen_force;
        self.last_max_overlap_ratio = max_overlap_ratio;
    }

    pub fn step_once(&mut self, dt: R) {
        // L1 fix: pass dt=0 on initial force evaluation so contact history is not double-counted
        if self.world.step == 0 {
            self.compute_forces(R::ZERO);
        }

        let half_dt = R::HALF * dt;
        let periodic = self.world.container.periodic_axes();
        let z_locked = matches!(
            self.world.container,
            ContainerShape::Box {
                z_locked_2d: true,
                ..
            }
        );
        let n = self.world.cell.len();

        let has_clumps = !self.clumps.clumps.is_empty();
        if has_clumps {
            self.clumps.gather_forces_from_subspheres(&self.world);
            let g_f64 = [
                self.world.gravity[0].to_f64(),
                self.world.gravity[1].to_f64(),
                self.world.gravity[2].to_f64(),
            ];
            self.clumps.predict_clumps(dt.to_f64(), g_f64, z_locked);
            self.clumps.sync_subspheres_from_clumps(&mut self.world);
        }

        // First half-kick and full drift with lattice recenter and periodic wrapping.
        for i in 0..n {
            if has_clumps && self.clumps.sphere_to_clump.get(i).copied().flatten().is_some() {
                continue;
            }
            if self.world.active[i] == 0 {
                continue;
            }

            let inv_m = self.world.inv_mass[i];
            let inv_i = self.world.inv_inertia[i];

            if inv_m > R::ZERO {
                let k_lin = half_dt * inv_m;
                self.world.vel[i][0] = self.world.vel[i][0] + self.world.force[i][0] * k_lin;
                self.world.vel[i][1] = self.world.vel[i][1] + self.world.force[i][1] * k_lin;
                self.world.vel[i][2] = self.world.vel[i][2] + self.world.force[i][2] * k_lin;
            }
            if inv_i > R::ZERO {
                let k_ang = half_dt * inv_i;
                self.world.omega[i][0] = self.world.omega[i][0] + self.world.torque[i][0] * k_ang;
                self.world.omega[i][1] = self.world.omega[i][1] + self.world.torque[i][1] * k_ang;
                self.world.omega[i][2] = self.world.omega[i][2] + self.world.torque[i][2] * k_ang;
            }
            // C1 fix: zero out-of-plane force/torque & velocity/omega in 2D z-locked mode
            if z_locked {
                self.world.force[i][2] = R::ZERO;
                self.world.torque[i][0] = R::ZERO;
                self.world.torque[i][1] = R::ZERO;
                self.world.vel[i][2] = R::ZERO;
                self.world.omega[i][0] = R::ZERO;
                self.world.omega[i][1] = R::ZERO;
            }

            if inv_m > R::ZERO {
                self.world.offset[i][0] = self.world.offset[i][0] + self.world.vel[i][0] * dt;
                self.world.offset[i][1] = self.world.offset[i][1] + self.world.vel[i][1] * dt;
                self.world.offset[i][2] = self.world.offset[i][2] + self.world.vel[i][2] * dt;
                self.world
                    .lattice
                    .recenter(&mut self.world.cell[i], &mut self.world.offset[i]);
                self.world.lattice.wrap_periodic(
                    &mut self.world.cell[i],
                    &mut self.world.offset[i],
                    periodic,
                );
            }
        }

        // H2 fix: integrate platen_z in f64 so slow compaction platens never stall in f32
        if let Some(pz) = self.world.platen_z.as_mut() {
            *pz += self.world.platen_vz.to_f64() * dt.to_f64();
        }
        let (_, container_h) = self.container_area_and_height();
        if let Some(ref mut platen) = self.compaction_platen {
            let mut d_sum = 0.0_f64;
            let mut d_cnt = 0usize;
            for i in 0..n {
                if self.world.active[i] != 0 {
                    d_sum += 2.0 * self.world.radius[i].to_f64();
                    d_cnt += 1;
                }
            }
            for b in &self.polyhedra.bodies {
                if b.active {
                    d_sum += 2.0 * b.eq_radius.to_f64();
                    d_cnt += 1;
                }
            }
            let mean_d = if d_cnt > 0 { d_sum / (d_cnt as f64) } else { 1.0 };
            let h = platen.offset.clamp(mean_d, container_h.max(mean_d));
            let rho = self.world.materials.first().map_or(1.0, |m| m.density.to_f64());
            // Include the polyhedra reaction on the platen from the previous step in the servo stress.
            if platen.area > 0.0 && !self.polyhedra.is_empty() {
                platen.last_stress += self.polyhedra.last_platen_force / platen.area;
            }
            platen.advance(dt.to_f64(), mean_d, rho, h);
            if (platen.normal[2] + 1.0).abs() < 1e-6 {
                self.world.platen_z = Some(platen.offset);
                self.world.platen_vz = R::from_f64(-platen.velocity_n);
            }
        }

        // Recompute forces at updated positions.
        self.compute_forces(dt);

        // Second half-kick.
        if has_clumps {
            self.clumps.gather_forces_from_subspheres(&self.world);
            self.clumps.correct_clumps(dt.to_f64(), z_locked);
            self.clumps.sync_subspheres_from_clumps(&mut self.world);
        }
        for i in 0..n {
            if has_clumps && self.clumps.sphere_to_clump.get(i).copied().flatten().is_some() {
                continue;
            }
            if self.world.active[i] == 0 {
                continue;
            }

            let inv_m = self.world.inv_mass[i];
            let inv_i = self.world.inv_inertia[i];

            if inv_m > R::ZERO {
                let k_lin = half_dt * inv_m;
                self.world.vel[i][0] = self.world.vel[i][0] + self.world.force[i][0] * k_lin;
                self.world.vel[i][1] = self.world.vel[i][1] + self.world.force[i][1] * k_lin;
                self.world.vel[i][2] = self.world.vel[i][2] + self.world.force[i][2] * k_lin;
            }
            if inv_i > R::ZERO {
                let k_ang = half_dt * inv_i;
                self.world.omega[i][0] = self.world.omega[i][0] + self.world.torque[i][0] * k_ang;
                self.world.omega[i][1] = self.world.omega[i][1] + self.world.torque[i][1] * k_ang;
                self.world.omega[i][2] = self.world.omega[i][2] + self.world.torque[i][2] * k_ang;
            }
            if z_locked {
                self.world.vel[i][2] = R::ZERO;
                self.world.omega[i][0] = R::ZERO;
                self.world.omega[i][1] = R::ZERO;
            }
        }

        if !self.polyhedra.is_empty() {
            self.polyhedra.step(
                &self.world.container,
                &self.world.materials,
                &self.world.material_plastic,
                self.world.gravity,
                self.world.stiffness_scale,
                self.world.platen_z,
                self.world.platen_vz,
                dt,
            );
            self.apply_polyhedron_fluid();
        }

        self.world.step += 1;
        self.world.time += dt.to_f64();
    }

    /// One-way fluid coupling for true polyhedra: buoyancy, Ferguson-Church drag toward the
    /// local prescribed fluid velocity (still / uniform / shear / log-law), and Jeffery-type
    /// rotational coupling to the local fluid spin plus Stokes rotational drag.
    /// Forces are added after `polyhedra.step` (which rebuilds force = gravity + contacts),
    /// so the next predict integrates them, matching the sphere force lifecycle.
    fn apply_polyhedron_fluid(&mut self) {
        let field_on = self.fluid_field.as_ref().is_some_and(|f| f.enabled);
        if !field_on && !self.world.fluid.enabled {
            return;
        }
        let z_locked = matches!(self.world.container, ContainerShape::Box { z_locked_2d: true, .. });
        let g = [
            self.world.gravity[0].to_f64(),
            self.world.gravity[1].to_f64(),
            self.world.gravity[2].to_f64(),
        ];
        let (rho_f, mu, c1, c2, hindered_n) = if field_on {
            let ff = self.fluid_field.as_ref().unwrap();
            (ff.density.to_f64(), ff.viscosity.to_f64(), 18.0, 1.0, if ff.hindered_settling { 3.7 } else { 0.0 })
        } else {
            let f = &self.world.fluid;
            (
                f.density.to_f64(),
                f.viscosity.to_f64(),
                f.drag_c1.to_f64().max(0.0),
                f.drag_c2.to_f64().max(0.0),
                f.hindered_exponent.to_f64().max(0.0),
            )
        };
        let phi = self.compute_porosity().clamp(0.1, 1.0);
        let hindered = if hindered_n > 0.0 { phi.powf(-hindered_n) } else { 1.0 };
        let fluid_vel = |pos: [f64; 3]| -> [f64; 3] {
            if field_on {
                self.fluid_field.as_ref().unwrap().velocity_at(pos)
            } else {
                [
                    self.world.fluid.velocity[0].to_f64(),
                    self.world.fluid.velocity[1].to_f64(),
                    self.world.fluid.velocity[2].to_f64(),
                ]
            }
        };
        for b in &mut self.polyhedra.bodies {
            if !b.active || b.inv_mass <= R::ZERO {
                continue;
            }
            let r = b.eq_radius.to_f64();
            if r <= 0.0 || rho_f <= 0.0 {
                continue;
            }
            let vol = 4.0 / 3.0 * std::f64::consts::PI * r * r * r;
            let pos = [b.pos[0].to_f64(), b.pos[1].to_f64(), b.pos[2].to_f64()];
            let uf = fluid_vel(pos);
            // Buoyancy: -rho_f * V * g
            let mut f = [-rho_f * vol * g[0], -rho_f * vol * g[1], -rho_f * vol * g[2]];
            let v_rel = [
                uf[0] - b.vel[0].to_f64(),
                uf[1] - b.vel[1].to_f64(),
                uf[2] - b.vel[2].to_f64(),
            ];
            let speed = (v_rel[0] * v_rel[0] + v_rel[1] * v_rel[1] + v_rel[2] * v_rel[2]).sqrt();
            let d = 2.0 * r;
            if speed > 0.0 && mu > 0.0 {
                let bq = speed * (0.75 * c2 / d).sqrt();
                let c = speed * c1 * (mu / rho_f) / (d * d);
                let u = 0.5 * (bq + (bq * bq + 4.0 * c).max(0.0).sqrt());
                let drag_mag = vol * rho_f * u * u * hindered;
                let s = drag_mag / speed;
                f[0] += s * v_rel[0];
                f[1] += s * v_rel[1];
                f[2] += s * v_rel[2];
            }
            if z_locked {
                f[2] = 0.0;
            }
            for a in 0..3 {
                b.force[a] = b.force[a] + R::from_f64(f[a]);
            }
            // Rotational coupling: local fluid spin = 1/2 curl(u) (finite differences),
            // Stokes rotational drag 8 pi mu r^3.
            if mu > 0.0 {
                let h = r;
                let up = fluid_vel([pos[0], pos[1], pos[2] + h]);
                let dn = fluid_vel([pos[0], pos[1], pos[2] - h]);
                let dudz = (up[0] - dn[0]) / (2.0 * h);
                let dvdz = (up[1] - dn[1]) / (2.0 * h);
                let xp = fluid_vel([pos[0] + h, pos[1], pos[2]]);
                let xm = fluid_vel([pos[0] - h, pos[1], pos[2]]);
                let yp = fluid_vel([pos[0], pos[1] + h, pos[2]]);
                let ym = fluid_vel([pos[0], pos[1] - h, pos[2]]);
                let dvdx = (xp[1] - xm[1]) / (2.0 * h);
                let dudy = (yp[0] - ym[0]) / (2.0 * h);
                let dwdx = (xp[2] - xm[2]) / (2.0 * h);
                let dwdy = (yp[2] - ym[2]) / (2.0 * h);
                let spin = [
                    0.5 * (dwdy - dvdz),
                    0.5 * (dudz - dwdx),
                    0.5 * (dvdx - dudy),
                ];
                let k_rot = 8.0 * std::f64::consts::PI * mu * r * r * r;
                for a in 0..3 {
                    let tq = k_rot * (spin[a] - b.omega[a].to_f64());
                    b.torque[a] = b.torque[a] + R::from_f64(tq);
                }
            }
        }
    }

    pub fn step_n(&mut self, n: usize, dt: R) {
        for _ in 0..n {
            self.step_once(dt);
        }
    }

    pub fn ramp_stiffness(&mut self, target_scale: R, n_steps: usize, dt: R, vel_damping: R) {
        self.bonds.reset_loads();
        if n_steps == 0 {
            self.world.stiffness_scale = target_scale;
            return;
        }

        let start_scale = self.world.stiffness_scale;
        let damp_clamped = vel_damping.clamp(R::ZERO, R::ONE);
        let damp_factor = R::ONE - damp_clamped;
        let apply_damping = damp_clamped > R::ZERO;

        let start_f64 = start_scale.to_f64();
        let target_f64 = target_scale.to_f64();
        let use_log = start_f64 > 0.0 && target_f64 > 0.0;
        let log_a = if use_log { start_f64.ln() } else { 0.0 };
        let log_b = if use_log { target_f64.ln() } else { 0.0 };

        for s in 1..=n_steps {
            let u = s as f64 / n_steps as f64;
            let smooth = u * u * (3.0 - 2.0 * u);
            let scale_f64 = if use_log {
                (log_a + smooth * (log_b - log_a)).exp()
            } else {
                start_f64 + (target_f64 - start_f64) * smooth
            };
            self.world.stiffness_scale = R::from_f64(scale_f64);
            let crit_now = self.world.critical_dt_f64().min(self.bonds.critical_dt_f64(&self.world));
            let step_dt = if crit_now.is_finite() && crit_now > 0.0 {
                R::from_f64((0.12 * crit_now).min(dt.to_f64() * 8.0))
            } else {
                dt
            };

            self.step_once(step_dt);

            if apply_damping {
                let n = self.world.cell.len();
                for i in 0..n {
                    if self.world.active[i] == 0 {
                        continue;
                    }
                    if self.world.inv_mass[i] > R::ZERO {
                        self.world.vel[i][0] = self.world.vel[i][0] * damp_factor;
                        self.world.vel[i][1] = self.world.vel[i][1] * damp_factor;
                        self.world.vel[i][2] = self.world.vel[i][2] * damp_factor;
                    }
                    if self.world.inv_inertia[i] > R::ZERO {
                        self.world.omega[i][0] = self.world.omega[i][0] * damp_factor;
                        self.world.omega[i][1] = self.world.omega[i][1] * damp_factor;
                        self.world.omega[i][2] = self.world.omega[i][2] * damp_factor;
                    }
                }
                for b in &mut self.polyhedra.bodies {
                    if !b.active {
                        continue;
                    }
                    if b.inv_mass > R::ZERO {
                        b.vel[0] = b.vel[0] * damp_factor;
                        b.vel[1] = b.vel[1] * damp_factor;
                        b.vel[2] = b.vel[2] * damp_factor;
                    }
                    b.omega[0] = b.omega[0] * damp_factor;
                    b.omega[1] = b.omega[1] * damp_factor;
                    b.omega[2] = b.omega[2] * damp_factor;
                }
            }
        }

        self.world.stiffness_scale = target_scale;

        // Post-ramp quasi-static relaxation: zero residual upward rebound velocities
        // and run a brief heavily-damped settle under gravity before compaction platen placement.
        if apply_damping {
            self.zero_velocities();
            let settle_steps = (n_steps / 4).clamp(40, 60);
            let settle_damp = R::from_f64(0.50); // 50% velocity damping per step
            for _ in 0..settle_steps {
                self.step_once(dt);
                let n = self.world.cell.len();
                for i in 0..n {
                    if self.world.active[i] == 0 {
                        continue;
                    }
                    if self.world.inv_mass[i] > R::ZERO {
                        self.world.vel[i][0] = self.world.vel[i][0] * settle_damp;
                        self.world.vel[i][1] = self.world.vel[i][1] * settle_damp;
                        self.world.vel[i][2] = self.world.vel[i][2] * settle_damp;
                    }
                    if self.world.inv_inertia[i] > R::ZERO {
                        self.world.omega[i][0] = self.world.omega[i][0] * settle_damp;
                        self.world.omega[i][1] = self.world.omega[i][1] * settle_damp;
                        self.world.omega[i][2] = self.world.omega[i][2] * settle_damp;
                    }
                }
                for b in &mut self.polyhedra.bodies {
                    if !b.active {
                        continue;
                    }
                    if b.inv_mass > R::ZERO {
                        b.vel[0] = b.vel[0] * settle_damp;
                        b.vel[1] = b.vel[1] * settle_damp;
                        b.vel[2] = b.vel[2] * settle_damp;
                    }
                    b.omega[0] = b.omega[0] * settle_damp;
                    b.omega[1] = b.omega[1] * settle_damp;
                    b.omega[2] = b.omega[2] * settle_damp;
                }
            }
            self.zero_velocities();
        }
    }

    pub fn zero_velocities(&mut self) {
        let n = self.world.cell.len();
        for i in 0..n {
            self.world.vel[i] = [R::ZERO; 3];
            self.world.omega[i] = [R::ZERO; 3];
        }
        for b in &mut self.polyhedra.bodies {
            b.vel = [R::ZERO; 3];
            b.omega = [R::ZERO; 3];
        }
        for c in &mut self.clumps.clumps {
            c.vel = [0.0; 3];
            c.omega_world = [0.0; 3];
        }
    }

    /// Bed-averaged Love-Weber contact stress tensor of the true polyhedra, compression-positive,
    /// dimensionless stress units, order (sigma_xx, sigma_yy, sigma_zz, tau_xz, tau_yz, tau_xy).
    /// V_bed = lateral area times the bed top (95th percentile of grain tops, capped by the platen).
    pub fn contact_stress_tensor(&self) -> [f64; 6] {
        let (area, container_height) = self.container_area_and_height();
        let is_2d = matches!(self.world.container, ContainerShape::Box { z_locked_2d: true, .. });
        let mut tops: Vec<f64> = Vec::new();
        for b in &self.polyhedra.bodies {
            if !b.active {
                continue;
            }
            let up = if is_2d { [R::ZERO, R::ONE, R::ZERO] } else { [R::ZERO, R::ZERO, R::ONE] };
            let t = b.support_world(up);
            let idx = if is_2d { 1 } else { 2 };
            tops.push(t[idx].to_f64()); // support_world already includes rounding
        }
        let mut top = container_height;
        if !tops.is_empty() {
            tops.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let k = ((tops.len() as f64 - 1.0) * 0.95).round() as usize;
            top = tops[k.min(tops.len() - 1)];
        }
        if let Some(pz) = self.world.platen_z {
            if pz < top {
                top = pz;
            }
        }
        let vol = area * top.max(1e-12);
        let mut out = [0.0; 6];
        if vol > 0.0 {
            for k in 0..6 {
                out[k] = self.polyhedra.contact_virial[k] / vol;
            }
        }
        out
    }

    pub fn summary(&self) -> FrameSummary {
        let n = self.world.cell.len();
        let mut n_active: u32 = 0;
        let mut kinetic_energy: f64 = 0.0;

        let has_clumps = !self.clumps.clumps.is_empty();
        for i in 0..n {
            if self.world.active[i] == 0 {
                continue;
            }
            n_active += 1;
            if has_clumps && self.clumps.sphere_to_clump.get(i).copied().flatten().is_some() {
                continue;
            }

            let inv_m = self.world.inv_mass[i].to_f64();
            if inv_m > 0.0 {
                let m = 1.0 / inv_m;
                let vx = self.world.vel[i][0].to_f64();
                let vy = self.world.vel[i][1].to_f64();
                let vz = self.world.vel[i][2].to_f64();
                kinetic_energy += 0.5 * m * (vx * vx + vy * vy + vz * vz);
            }

            let inv_i = self.world.inv_inertia[i].to_f64();
            if inv_i > 0.0 {
                let inertia = 1.0 / inv_i;
                let wx = self.world.omega[i][0].to_f64();
                let wy = self.world.omega[i][1].to_f64();
                let wz = self.world.omega[i][2].to_f64();
                kinetic_energy += 0.5 * inertia * (wx * wx + wy * wy + wz * wz);
            }
        }

        if has_clumps {
            for c in &self.clumps.clumps {
                if c.mass > 0.0 {
                    let v2 = c.vel[0] * c.vel[0] + c.vel[1] * c.vel[1] + c.vel[2] * c.vel[2];
                    kinetic_energy += 0.5 * c.mass * v2;
                }
                let wb = crate::clump::quat_rotate_inv(c.quat, c.omega_world);
                kinetic_energy += 0.5
                    * (c.inertia_body[0] * wb[0] * wb[0]
                        + c.inertia_body[1] * wb[1] * wb[1]
                        + c.inertia_body[2] * wb[2] * wb[2]);
            }
        }
        if !self.polyhedra.is_empty() {
            n_active += self.polyhedra.bodies.iter().filter(|b| b.active).count() as u32;
            kinetic_energy += self.polyhedra.kinetic_energy();
        }
        let max_ov = self.last_max_overlap_ratio.max(self.polyhedra.max_overlap_ratio());

        let (area, container_height) = self.container_area_and_height();
        let mean_stress_zz = if area > 0.0 {
            self.last_platen_force.abs() / area
        } else {
            0.0
        };
        let porosity = self.compute_porosity();
        let platen_z = self
            .world
            .platen_z
            
            .unwrap_or(container_height);

        FrameSummary {
            step: self.world.step,
            time: self.world.time,
            n_active,
            kinetic_energy,
            mean_stress_zz,
            porosity,
            platen_z,
            max_overlap_ratio: max_ov,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{BoundaryMode, FluidParams, Lattice, Material};
    use crate::units::UnitSystem;

    fn unit_system() -> UnitSystem {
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

    fn disabled_fluid() -> FluidParams<f64> {
        FluidParams {
            enabled: false,
            density: 0.0,
            viscosity: 0.0,
            velocity: [0.0; 3],
            drag_c1: 18.0,
            drag_c2: 1.0,
            hindered_exponent: 0.0,
        }
    }

    fn push_sphere(world: &mut World<f64>, pos: [f64; 3], vel: [f64; 3], radius: f64, mat_id: u16) {
        let (cell, offset) = world.lattice.from_abs_f64(pos);
        let rho = world.materials[mat_id as usize].density;
        let mass = (4.0 / 3.0) * std::f64::consts::PI * radius * radius * radius * rho;
        let inertia = 0.4 * mass * radius * radius;
        world.cell.push(cell);
        world.offset.push(offset);
        world.vel.push(vel);
        world.omega.push([0.0; 3]);
        world.force.push([0.0; 3]);
        world.torque.push([0.0; 3]);
        world.radius.push(radius);
        world.inv_mass.push(1.0 / mass);
        world.inv_inertia.push(1.0 / inertia);
        world.mat_id.push(mat_id);
        world.active.push(1);
    }

    fn empty_world(container: ContainerShape<f64>, gravity: [f64; 3], mat: Material<f64>) -> World<f64> {
        World {
            units: unit_system(),
            lattice: Lattice::new(0),
            container,
            fluid: disabled_fluid(),
            gravity,
            materials: vec![mat],
            material_plastic: Vec::new(),
            external_platen: false,
            stiffness_scale: 1.0,
            platen_z: None,
            platen_vz: 0.0,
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

    #[test]
    fn test_two_sphere_elastic_bounce() {
        let mat = Material {
            youngs_mod: 1.0e4,
            poisson: 0.25,
            friction: 0.0,
            rolling_friction: 0.0,
            restitution: 1.0,
            density: 1.0,
        };
        let container = ContainerShape::Box {
            width: 20.0,
            depth: 20.0,
            height: 20.0,
            lateral: BoundaryMode::Open,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        };
        let mut world = empty_world(container, [0.0, 0.0, 0.0], mat);
        push_sphere(&mut world, [5.0, 5.0, 5.0], [0.5, 0.0, 0.0], 0.5, 0);
        push_sphere(&mut world, [6.2, 5.0, 5.0], [-0.5, 0.0, 0.0], 0.5, 0);

        let mut engine = SimEngine::new(world, 1.0, 0.25);
        let ke_init = engine.summary().kinetic_energy;

        engine.step_n(1200, 5.0e-4);

        let summary = engine.summary();
        let p0 = engine
            .world
            .lattice
            .to_abs_f64(engine.world.cell[0], engine.world.offset[0]);
        let p1 = engine
            .world
            .lattice
            .to_abs_f64(engine.world.cell[1], engine.world.offset[1]);

        assert!(engine.world.vel[0][0] < -0.45, "sphere 0 should rebound left");
        assert!(engine.world.vel[1][0] > 0.45, "sphere 1 should rebound right");
        assert!(p1[0] - p0[0] > 1.0, "spheres should separate after bounce");
        assert!(
            (engine.world.vel[0][0] + engine.world.vel[1][0]).abs() < 1.0e-9,
            "total momentum must be conserved"
        );
        assert!(
            ((summary.kinetic_energy - ke_init) / ke_init).abs() < 1.0e-2,
            "elastic kinetic energy should be conserved: init={}, final={}",
            ke_init,
            summary.kinetic_energy
        );
    }

    #[test]
    fn test_gravity_settling() {
        let mat = Material {
            youngs_mod: 1.0e4,
            poisson: 0.25,
            friction: 0.3,
            rolling_friction: 0.05,
            restitution: 0.3,
            density: 1.0,
        };
        let container = ContainerShape::Box {
            width: 4.0,
            depth: 4.0,
            height: 8.0,
            lateral: BoundaryMode::Fixed,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        };
        let mut world = empty_world(container, [0.0, 0.0, -9.81], mat);
        push_sphere(&mut world, [2.0, 2.0, 1.2], [0.0; 3], 0.5, 0);
        push_sphere(&mut world, [2.0, 2.0, 2.4], [0.0; 3], 0.5, 0);

        let mut engine = SimEngine::new(world, 1.0, 0.25);
        engine.step_n(4000, 5.0e-4);

        let summary = engine.summary();
        let p0 = engine
            .world
            .lattice
            .to_abs_f64(engine.world.cell[0], engine.world.offset[0]);
        let p1 = engine
            .world
            .lattice
            .to_abs_f64(engine.world.cell[1], engine.world.offset[1]);

        assert_eq!(summary.step, 4000);
        assert_eq!(summary.n_active, 2);
        assert!(p0[2] > 0.4 && p0[2] < 0.6, "bottom sphere should rest on floor: z0={}", p0[2]);
        assert!(p1[2] > p0[2] + 0.8 && p1[2] < 1.7, "top sphere should rest on bottom sphere: z1={}", p1[2]);
        assert!(summary.kinetic_energy < 0.05, "settled KE should be small: {}", summary.kinetic_energy);
        assert!(summary.porosity > 0.0 && summary.porosity < 1.0, "porosity should be in (0, 1): {}", summary.porosity);
    }

    #[test]
    fn test_ferguson_church_terminal_equilibrium() {
        let mat = Material {
            youngs_mod: 1.0e4,
            poisson: 0.25,
            friction: 0.3,
            rolling_friction: 0.0,
            restitution: 0.5,
            density: 2.65,
        };
        let container = ContainerShape::Box {
            width: 100.0,
            depth: 100.0,
            height: 200.0,
            lateral: BoundaryMode::Open,
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: false,
        };
        let mut world = empty_world(container, [0.0, 0.0, -9.81], mat);
        world.fluid = FluidParams {
            enabled: true,
            density: 1.0,
            viscosity: 0.01,
            velocity: [0.0; 3],
            drag_c1: 18.0,
            drag_c2: 1.0,
            hindered_exponent: 0.0,
        };

        let r = 0.5;
        let d = 2.0 * r;
        let r_s = (2.65 - 1.0) / 1.0;
        let g = 9.81;
        let nu = 0.01 / 1.0;
        let w_s = (r_s * g * d * d) / (18.0 * nu + (0.75 * 1.0 * r_s * g * d * d * d).sqrt());

        push_sphere(&mut world, [50.0, 50.0, 100.0], [0.0, 0.0, -w_s], r, 0);
        let mut engine = SimEngine::new(world, 1.0, 0.25);
        engine.compute_forces(1.0e-4);

        assert!(
            engine.world.force[0][2].abs() < 1.0e-11,
            "net vertical force at Ferguson-Church terminal velocity must vanish: fz={}",
            engine.world.force[0][2]
        );
    }
}
