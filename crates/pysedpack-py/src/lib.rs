use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use pysedpack_core::bonds::{BondParams, DuctileMode};
use pysedpack_core::platen::{CompactionPlaten, PlatenMode};
use pysedpack_core::polyhedra::{make_angular_clast, make_cuboid, make_habit_zingg, make_octahedron, quat_rotate};
use pysedpack_core::fluid::{DragModel, FlowProfile, FluidField};
use pysedpack_core::integrator::SimEngine;
use pysedpack_core::io::{SedpackWriter, StaticHeader};
use pysedpack_core::metrics::{
    compute_fabric_metrics, compute_love_weber_stress, compute_packing_metrics,
};
use pysedpack_core::state::{
    BoundaryMode, ContainerShape, FluidParams, FrameSummary, Lattice, Material, PeriodicAxis,
    Real, World,
};
use pysedpack_core::units::UnitSystem;

enum EngineInner {
    CpuF32(SimEngine<f32>),
    CpuF64(SimEngine<f64>),
}

/// Run `$body` with `$e` bound to the inner engine, whatever its precision.
macro_rules! with_engine {
    ($self:expr, $e:ident => $body:expr) => {
        match &$self.inner {
            EngineInner::CpuF32($e) => $body,
            EngineInner::CpuF64($e) => $body,
        }
    };
}

/// Same as `with_engine!`, but binds the engine mutably.
macro_rules! with_engine_mut {
    ($self:expr, $e:ident => $body:expr) => {
        match &mut $self.inner {
            EngineInner::CpuF32($e) => $body,
            EngineInner::CpuF64($e) => $body,
        }
    };
}

/// Convert a voxel grid result into the tuple returned to Python:
/// `(nx, ny, nz, voxel_size, origin, porosity, specific_surface_area, pore_grid)`.
macro_rules! grid_tuple {
    ($g:expr) => {{
        let g = $g;
        (
            g.nx,
            g.ny,
            g.nz,
            g.voxel_size,
            g.origin,
            g.porosity,
            g.specific_surface_area,
            g.pore_grid,
        )
    }};
}

/// Require `value` to be finite and strictly positive.
fn require_positive(name: &str, value: f64) -> PyResult<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be finite and > 0 (got {value})"
        )))
    }
}

/// Require `value` to be finite.
fn require_finite(name: &str, value: f64) -> PyResult<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be finite (got {value})"
        )))
    }
}

/// Require every component of `v` to be finite.
fn require_finite3(name: &str, v: (f64, f64, f64)) -> PyResult<()> {
    if v.0.is_finite() && v.1.is_finite() && v.2.is_finite() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} components must be finite (got ({}, {}, {}))",
            v.0, v.1, v.2
        )))
    }
}

fn build_units(l0_m: f64, rho0_kg_m3: f64, e0_pa: f64) -> UnitSystem {
    let t0_s = l0_m * (rho0_kg_m3 / e0_pa).sqrt();
    UnitSystem {
        l0_m,
        rho0_kg_m3,
        e0_pa,
        m0_kg: rho0_kg_m3 * l0_m.powi(3),
        t0_s,
        f0_n: e0_pa * l0_m * l0_m,
        v0_m_s: l0_m / t0_s,
        a0_m_s2: l0_m / (t0_s * t0_s),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_engine<R: Real>(
    units: UnitSystem,
    width: f64,
    depth: f64,
    height: f64,
    lateral: BoundaryMode,
    z_locked_2d: bool,
    gravity: (f64, f64, f64),
    lattice_k: i32,
    base_cell: f64,
    skin: f64,
) -> SimEngine<R> {
    let lattice = Lattice::<R>::new(lattice_k);
    let (periodic_x, periodic_y) = match lateral {
        BoundaryMode::Periodic => (
            Some(PeriodicAxis::new(width, &lattice)),
            Some(PeriodicAxis::new(depth, &lattice)),
        ),
        BoundaryMode::PeriodicX => (
            Some(PeriodicAxis::new(width, &lattice)),
            None,
        ),
        _ => (None, None),
    };
    let container = ContainerShape::Box {
        width: R::from_f64(width),
        depth: R::from_f64(depth),
        height: R::from_f64(height),
        lateral,
        periodic_x,
        periodic_y,
        z_locked_2d,
    };
    let mut world = World::new(units, lattice_k, container);
    world.gravity = [
        R::from_f64(gravity.0),
        R::from_f64(gravity.1),
        R::from_f64(gravity.2),
    ];
    SimEngine::new(world, R::from_f64(base_cell), R::from_f64(skin))
}

fn add_material_to<R: Real>(
    e: &mut SimEngine<R>,
    youngs_mod: f64,
    poisson: f64,
    friction: f64,
    rolling_friction: f64,
    restitution: f64,
    density: f64,
) -> PyResult<u16> {
    let id = u16::try_from(e.world.materials.len())
        .map_err(|_| PyValueError::new_err("too many materials (max 65536)"))?;
    e.world.materials.push(Material {
        youngs_mod: R::from_f64(youngs_mod),
        poisson: R::from_f64(poisson),
        friction: R::from_f64(friction),
        rolling_friction: R::from_f64(rolling_friction),
        restitution: R::from_f64(restitution),
        density: R::from_f64(density),
    });
    Ok(id)
}

#[allow(clippy::too_many_arguments)]
fn set_gravity_on<R: Real>(e: &mut SimEngine<R>, g: (f64, f64, f64)) {
    e.world.gravity = [R::from_f64(g.0), R::from_f64(g.1), R::from_f64(g.2)];
}

fn set_fluid_on<R: Real>(
    e: &mut SimEngine<R>,
    enabled: bool,
    density: f64,
    viscosity: f64,
    velocity: (f64, f64, f64),
    drag_c1: f64,
    drag_c2: f64,
    hindered_exponent: f64,
) {
    e.fluid_field = None;
    e.world.fluid = FluidParams {
        enabled,
        density: R::from_f64(density),
        viscosity: R::from_f64(viscosity),
        velocity: [
            R::from_f64(velocity.0),
            R::from_f64(velocity.1),
            R::from_f64(velocity.2),
        ],
        drag_c1: R::from_f64(drag_c1),
        drag_c2: R::from_f64(drag_c2),
        hindered_exponent: R::from_f64(hindered_exponent),
    };
}

fn add_sphere_to<R: Real>(
    e: &mut SimEngine<R>,
    pos: (f64, f64, f64),
    vel: (f64, f64, f64),
    radius: f64,
    mat_id: u16,
    active: bool,
) -> PyResult<usize> {
    require_finite3("pos", pos)?;
    require_finite3("vel", vel)?;
    require_positive("radius", radius)?;
    if usize::from(mat_id) >= e.world.materials.len() {
        return Err(PyValueError::new_err(format!(
            "unknown material id {mat_id}"
        )));
    }
    Ok(e.world.add_sphere(
        [pos.0, pos.1, pos.2],
        [
            R::from_f64(vel.0),
            R::from_f64(vel.1),
            R::from_f64(vel.2),
        ],
        R::from_f64(radius),
        mat_id,
        active,
    ))
}

fn set_material_plastic_on<R: Real>(
    e: &mut SimEngine<R>,
    mat_id: u16,
    yield_stress: f64,
    plastic_ratio: f64,
) -> PyResult<()> {
    require_finite("yield_stress", yield_stress)?;
    require_finite("plastic_ratio", plastic_ratio)?;
    if usize::from(mat_id) >= e.world.materials.len() {
        return Err(PyValueError::new_err(format!(
            "unknown material id {mat_id}"
        )));
    }
    e.world.set_material_plastic(
        mat_id,
        R::from_f64(yield_stress),
        R::from_f64(plastic_ratio),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_clump_to<R: Real>(
    e: &mut SimEngine<R>,
    com_pos: (f64, f64, f64),
    vel: (f64, f64, f64),
    quat: (f64, f64, f64, f64),
    local_offsets: Vec<[f64; 3]>,
    sub_radii: Vec<f64>,
    mat_id: u16,
    active: bool,
) -> PyResult<usize> {
    require_finite3("com_pos", com_pos)?;
    require_finite3("vel", vel)?;
    if !(quat.0.is_finite() && quat.1.is_finite() && quat.2.is_finite() && quat.3.is_finite()) {
        return Err(PyValueError::new_err("quat components must be finite"));
    }
    if local_offsets.is_empty() {
        return Err(PyValueError::new_err("clump needs at least one sub-sphere"));
    }
    if local_offsets.len() != sub_radii.len() {
        return Err(PyValueError::new_err(format!(
            "local_offsets ({}) and sub_radii ({}) must have the same length",
            local_offsets.len(),
            sub_radii.len()
        )));
    }
    for r in &sub_radii {
        require_positive("sub_radii entry", *r)?;
    }
    if usize::from(mat_id) >= e.world.materials.len() {
        return Err(PyValueError::new_err(format!(
            "unknown material id {mat_id}"
        )));
    }
    Ok(e.clumps.add_clump(
        &mut e.world,
        [com_pos.0, com_pos.1, com_pos.2],
        [vel.0, vel.1, vel.2],
        [quat.0, quat.1, quat.2, quat.3],
        &local_offsets,
        &sub_radii,
        mat_id,
        active,
    ))
}

#[allow(clippy::too_many_arguments)]
fn set_fluid_profile_on<R: Real>(
    e: &mut SimEngine<R>,
    enabled: bool,
    density: f64,
    viscosity: f64,
    profile: &str,
    velocity: (f64, f64, f64),
    shear_rate: (f64, f64),
    z_ref: f64,
    u_star: f64,
    z0: f64,
    direction_xy: (f64, f64),
    drag_model: &str,
    hindered_settling: bool,
) -> PyResult<()> {
    require_finite("density", density)?;
    require_finite("viscosity", viscosity)?;
    require_finite3("velocity", velocity)?;
    require_finite("shear_rate.x", shear_rate.0)?;
    require_finite("shear_rate.y", shear_rate.1)?;
    require_finite("z_ref", z_ref)?;
    require_finite("u_star", u_star)?;
    require_finite("z0", z0)?;
    require_finite("direction_xy.x", direction_xy.0)?;
    require_finite("direction_xy.y", direction_xy.1)?;
    let flow_profile = match profile {
        "still" => FlowProfile::Still,
        "uniform" => FlowProfile::Uniform {
            velocity: [
                R::from_f64(velocity.0),
                R::from_f64(velocity.1),
                R::from_f64(velocity.2),
            ],
        },
        "shear" | "linear_shear" => FlowProfile::LinearShear {
            base_vel: [
                R::from_f64(velocity.0),
                R::from_f64(velocity.1),
                R::from_f64(velocity.2),
            ],
            shear_rate_du_dz: [R::from_f64(shear_rate.0), R::from_f64(shear_rate.1)],
            z_ref: R::from_f64(z_ref),
        },
        "log_law" => FlowProfile::LogLaw {
            u_star: R::from_f64(u_star),
            z0: R::from_f64(z0),
            direction_xy: [R::from_f64(direction_xy.0), R::from_f64(direction_xy.1)],
            kappa: R::from_f64(0.41),
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown flow profile '{other}' (expected 'still', 'uniform', 'shear', 'linear_shear' or 'log_law')"
            )))
        }
    };
    let drag = match drag_model {
        "ferguson_church" => DragModel::FergusonChurch { c1: 18.0, c2: 1.0 },
        "schiller_naumann" => DragModel::SchillerNaumann,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown drag model '{other}' (expected 'ferguson_church' or 'schiller_naumann')"
            )))
        }
    };
    let ff = FluidField::<R> {
        enabled,
        density: R::from_f64(density),
        viscosity: R::from_f64(viscosity),
        profile: flow_profile,
        drag_model: drag,
        hindered_settling,
    };
    e.fluid_field = Some(ff);
    Ok(())
}

fn metrics_json_of<R: Real>(
    e: &SimEngine<R>,
    ductile_mat_ids: Option<Vec<u16>>,
    volume_override: Option<f64>,
) -> PyResult<String> {
    let ductile_ids = ductile_mat_ids.unwrap_or_default();
    let stress = compute_love_weber_stress(&e.world, &e.pairs, e.pair_forces(), volume_override);
    let fabric = compute_fabric_metrics(&e.world, &e.pairs, e.pair_forces());
    let packing = compute_packing_metrics(&e.world, &ductile_ids, volume_override);
    let value = serde_json::json!({
        "stress_tensor": stress.stress_tensor,
        "sigma_xx": stress.sigma_xx,
        "sigma_yy": stress.sigma_yy,
        "sigma_zz": stress.sigma_zz,
        "sigma_hh": stress.sigma_hh,
        "k0": stress.k0,
        "mean_stress_p": stress.mean_stress_p,
        "deviatoric_q": stress.deviatoric_q,
        "fabric_tensor": fabric.fabric_tensor,
        "anisotropy": fabric.anisotropy,
        "coordination_number": fabric.coordination_number,
        "mechanical_coordination": fabric.mechanical_coordination,
        "n_contacts": fabric.n_contacts,
        "n_rattlers": fabric.n_rattlers,
        "porosity": packing.porosity,
        "igv": packing.igv,
        "solid_volume": packing.solid_volume,
        "total_volume": packing.total_volume,
        "ductile_volume": packing.ductile_volume,
    });
    serde_json::to_string(&value).map_err(|err| PyValueError::new_err(err.to_string()))
}

fn positions_of<R: Real>(e: &SimEngine<R>) -> Vec<[f64; 3]> {
    let w = &e.world;
    w.cell
        .iter()
        .zip(w.offset.iter())
        .map(|(c, o)| w.lattice.to_abs_f64(*c, *o))
        .collect()
}

fn to_f64_vec3<R: Real>(v: &[[R; 3]]) -> Vec<[f64; 3]> {
    v.iter()
        .map(|a| [a[0].to_f64(), a[1].to_f64(), a[2].to_f64()])
        .collect()
}

fn summary_of<R: Real>(e: &SimEngine<R>) -> FrameSummary {
    e.summary()
}

fn write_snapshot_of<R: Real>(e: &SimEngine<R>, precision: &str, path: &str) -> PyResult<()> {
    let io_err = |err: std::io::Error| PyIOError::new_err(err.to_string());
    let n = e.world.len();
    let header = StaticHeader {
        version: pysedpack_core::io::FORMAT_VERSION,
        precision: precision.to_string(),
        units: e.world.units.clone(),
        n_particles: n as u32,
        radii: e.world.radius.iter().map(|r| r.to_f64()).collect(),
        mat_ids: e.world.mat_id.clone(),
        container: match &e.world.container {
            ContainerShape::Box { width, depth, height, lateral, z_locked_2d, .. } => serde_json::json!({
                "shape": "box",
                "width": width.to_f64(),
                "depth": depth.to_f64(),
                "height": height.to_f64(),
                "lateral": format!("{lateral:?}").to_lowercase(),
                "z_locked_2d": z_locked_2d,
            }),
            ContainerShape::Cylinder { radius, height, center_xy } => serde_json::json!({
                "shape": "cylinder",
                "radius": radius.to_f64(),
                "height": height.to_f64(),
                "center_xy": [center_xy[0].to_f64(), center_xy[1].to_f64()],
            }),
        },
    };
    let pos_f32: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let p = e.world.lattice.to_abs_f64(e.world.cell[i], e.world.offset[i]);
            [p[0] as f32, p[1] as f32, p[2] as f32]
        })
        .collect();
    let vel_f32: Vec<[f32; 3]> = e
        .world
        .vel
        .iter()
        .map(|v| [v[0].to_f64() as f32, v[1].to_f64() as f32, v[2].to_f64() as f32])
        .collect();
    let mut writer = SedpackWriter::create(path, &header).map_err(io_err)?;
    writer
        .append_frame(&e.summary(), &pos_f32, &vel_f32, &e.world.active)
        .map_err(io_err)?;
    writer.finish().map_err(io_err)?;
    Ok(())
}


fn build_gpu_params(e: &SimEngine<f32>, dt: f32) -> pysedpack_gpu::buffers::GpuSimParams {
    let (bx, by, bz, lateral_flag, z_locked_flag) = match e.world.container {
        ContainerShape::Box {
            width,
            depth,
            height,
            lateral,
            z_locked_2d,
            ..
        } => {
            let lf = match lateral {
                BoundaryMode::Fixed => 0u32,
                BoundaryMode::Periodic => 1u32,
                BoundaryMode::Open => 2u32,
                BoundaryMode::PeriodicX => 3u32,
            };
            (width, depth, height, lf, u32::from(z_locked_2d))
        }
        ContainerShape::Cylinder { radius, height, .. } => (2.0 * radius, 2.0 * radius, height, 0u32, 0u32),
    };
    let (platen_flag, platen_z) = match e.world.platen_z {
        Some(pz) => (1u32, pz as f32),
        None => (0u32, 0.0f32),
    };
    pysedpack_gpu::buffers::GpuSimParams {
        n_spheres: e.world.cell.len() as u32,
        n_pairs: e.pairs.len() as u32,
        n_old_pairs: 0,
        n_materials: e.world.materials.len() as u32,
        dt,
        h_p: e.world.lattice.h_p,
        inv_h_p: e.world.lattice.inv_h_p,
        stiffness_scale: e.world.stiffness_scale,
        gravity: [e.world.gravity[0], e.world.gravity[1], e.world.gravity[2], 0.0],
        box_dims: [bx, by, bz, platen_z],
        flags: [lateral_flag, z_locked_flag, platen_flag, e.bonds.bonds.len() as u32],
        platen_vel: [0.0, 0.0, e.world.platen_vz, 0.0],
    }
}

/// Verlet skin used by the broad-phase grid (dimensionless).
const GPU_GRID_SKIN: f32 = 0.25;

fn gpu_topology(
    e: &mut SimEngine<f32>,
    gpu: &mut pysedpack_gpu::GpuEngine,
    dt: f32,
) -> Result<(), String> {
    let (pairs, csr) = e.grid.build_pairs(&e.world);
    e.pairs = pairs;
    e.csr = csr;
    let params = build_gpu_params(e, dt);
    let mut gpu_pairs: Vec<pysedpack_gpu::buffers::GpuPairState> = e
        .pairs
        .iter()
        .map(|pk| pysedpack_gpu::buffers::GpuPairState {
            i: pk.i,
            j: pk.j,
            ..Default::default()
        })
        .collect();
    // The remap pass binary-searches old pairs, so pairs must be sorted by (i, j).
    let mut order: Vec<usize> = (0..gpu_pairs.len()).collect();
    let sorted = gpu_pairs.windows(2).all(|w| (w[0].i, w[0].j) <= (w[1].i, w[1].j));
    if !sorted {
        order.sort_by_key(|&k| (gpu_pairs[k].i, gpu_pairs[k].j));
        let remap_idx: Vec<u32> = {
            let mut inv = vec![0u32; order.len()];
            for (new_k, &old_k) in order.iter().enumerate() {
                inv[old_k] = new_k as u32;
            }
            inv
        };
        gpu_pairs = order.iter().map(|&k| gpu_pairs[k]).collect();
        e.pairs = order.iter().map(|&k| e.pairs[k]).collect();
        for p_idx in &mut e.csr.pair_idx {
            *p_idx = remap_idx[*p_idx as usize];
        }
        let gpu_entries: Vec<pysedpack_gpu::buffers::GpuCsrEntry> = e
            .csr
            .pair_idx
            .iter()
            .zip(e.csr.sign.iter())
            .map(|(&pair_idx, &sign)| pysedpack_gpu::buffers::GpuCsrEntry {
                pair_idx,
                sign: sign as i32,
            })
            .collect();
        return gpu.upload_topology_and_remap(&params, &gpu_pairs, &e.csr.offsets, &gpu_entries);
    }
    let gpu_entries: Vec<pysedpack_gpu::buffers::GpuCsrEntry> = e
        .csr
        .pair_idx
        .iter()
        .zip(e.csr.sign.iter())
        .map(|(&pair_idx, &sign)| pysedpack_gpu::buffers::GpuCsrEntry {
            pair_idx,
            sign: sign as i32,
        })
        .collect();
    gpu.upload_topology_and_remap(&params, &gpu_pairs, &e.csr.offsets, &gpu_entries)
}

fn step_gpu_f32(
    e: &mut SimEngine<f32>,
    gpu_slot: &mut Option<pysedpack_gpu::GpuEngine>,
    n_steps: usize,
    dt: f32,
) -> Result<(), String> {
    if n_steps == 0 {
        return Ok(());
    }
    let (pos, vel, mats) = pysedpack_gpu::buffers::pack_world_f32(&e.world);
    let params = build_gpu_params(e, dt);

    let need_new = match gpu_slot.as_ref() {
        Some(g) => g.n_spheres() as usize != pos.len() || g.n_materials() as usize != mats.len(),
        None => true,
    };
    if need_new {
        *gpu_slot = Some(pysedpack_gpu::GpuEngine::try_new(&params, &pos, &vel, &mats)?);
    }
    {
        let gpu = gpu_slot.as_mut().expect("gpu initialized");
        gpu.upload_state(&pos, &vel)?;
        gpu.upload_materials(&mats)?;
        if need_new {
            gpu.clear_forces();
        }
        if let Some(pz) = e.world.platen_z {
            gpu.set_platen_z_f64(pz);
        }
    }

    let skin = if e.grid.skin > 0.0 { e.grid.skin } else { GPU_GRID_SKIN };
    let half_skin = 0.5 * skin;
    let g_mag = (e.world.gravity[0] * e.world.gravity[0]
        + e.world.gravity[1] * e.world.gravity[1]
        + e.world.gravity[2] * e.world.gravity[2])
        .sqrt();
    let platen_speed = if e.world.platen_z.is_some() { e.world.platen_vz.abs() } else { 0.0 };

    // Sub-batch stepping: rebuild the contact topology on the CPU broad-phase
    // before any sphere actually moves more than skin/2 since the last rebuild.
    let mut done = 0usize;
    let mut need_build = true;
    let mut build_pos: Vec<[f64; 3]> = Vec::with_capacity(e.world.len());
    while done < n_steps {
        let gpu = gpu_slot.as_mut().expect("gpu initialized");
        if need_build {
            gpu_topology(e, gpu, dt)?;
            build_pos.clear();
            for i in 0..e.world.len() {
                build_pos.push(e.world.position(i));
            }
            need_build = false;
        }
        let v_max = e
            .world
            .vel
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0f32, f32::max);
        let v_eff = v_max + g_mag * dt * 32.0 + platen_speed;
        let k_max = if v_eff * dt > 0.0 {
            ((0.35 * skin) / (v_eff * dt)).floor().max(1.0) as usize
        } else {
            64
        };
        let k = k_max.min(256).min(n_steps - done).max(1);
        gpu.step_batch(k as u32);
        done += k;

        let (out_pos, out_vel) = gpu.download_state()?;
        pysedpack_gpu::buffers::unpack_world_f32(&out_pos, &out_vel, &mut e.world);
        if e.world.platen_z.is_some() {
            e.world.platen_z = Some(gpu.platen_z_f64());
        }
        let mut max_disp_sq = 0.0f64;
        for (i, bp) in build_pos.iter().enumerate() {
            let p = e.world.position(i);
            let dx = p[0] - bp[0];
            let dy = p[1] - bp[1];
            let dz = p[2] - bp[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > max_disp_sq {
                max_disp_sq = d2;
            }
        }
        if max_disp_sq.sqrt() >= f64::from(half_skin) {
            need_build = true;
        }
    }

    let gpu = gpu_slot.as_mut().expect("gpu initialized");
    let red = gpu.read_reduce()?;
    e.last_platen_force = f64::from(red.platen_force);
    e.last_max_overlap_ratio = f64::from(red.max_overlap);
    let scratch = gpu.download_pair_scratch()?;
    e.set_pair_forces_from_gpu(
        &scratch
            .iter()
            .map(|s| (s.force_i, s.torque_i, s.torque_j))
            .collect::<Vec<_>>(),
    );
    e.world.step += n_steps as u64;
    e.world.time += (n_steps as f64) * f64::from(dt);
    Ok(())
}

#[pyclass(name = "Engine")]
pub struct PyEngine {
    inner: EngineInner,
    backend: String,
    backend_choice: pysedpack_gpu::BackendChoice,
    gpu_engine: Option<pysedpack_gpu::GpuEngine>,
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (
        l0_m,
        rho0_kg_m3,
        e0_pa,
        width,
        depth,
        height,
        lateral="periodic",
        z_locked_2d=false,
        gravity=(0.0, 0.0, -1e-4),
        precision="f32",
        lattice_k=0,
        base_cell=1.0,
        skin=0.25,
        backend="auto"
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        l0_m: f64,
        rho0_kg_m3: f64,
        e0_pa: f64,
        width: f64,
        depth: f64,
        height: f64,
        lateral: &str,
        z_locked_2d: bool,
        gravity: (f64, f64, f64),
        precision: &str,
        lattice_k: i32,
        base_cell: f64,
        skin: f64,
        backend: &str,
    ) -> PyResult<Self> {
        require_positive("l0_m", l0_m)?;
        require_positive("rho0_kg_m3", rho0_kg_m3)?;
        require_positive("e0_pa", e0_pa)?;
        require_positive("width", width)?;
        require_positive("depth", depth)?;
        require_positive("height", height)?;
        require_positive("base_cell", base_cell)?;
        require_finite("skin", skin)?;
        if skin < 0.0 {
            return Err(PyValueError::new_err(format!(
                "skin must be >= 0 (got {skin})"
            )));
        }
        require_finite3("gravity", gravity)?;
        if !(-30..=30).contains(&lattice_k) {
            return Err(PyValueError::new_err(format!(
                "lattice_k must be in -30..=30 (got {lattice_k})"
            )));
        }
        let mode = match lateral {
            "periodic" => BoundaryMode::Periodic,
            "periodic_x" => BoundaryMode::PeriodicX,
            "fixed" => BoundaryMode::Fixed,
            "open" => BoundaryMode::Open,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown lateral mode '{other}' (expected 'periodic', 'periodic_x', 'fixed' or 'open')"
                )))
            }
        };
        if !matches!(backend, "auto" | "cpu" | "gpu") {
            return Err(PyValueError::new_err(format!(
                "unknown backend '{backend}' (expected 'auto', 'cpu' or 'gpu')"
            )));
        }
        let units = build_units(l0_m, rho0_kg_m3, e0_pa);
        let inner = match precision {
            "f32" => EngineInner::CpuF32(build_engine::<f32>(
                units, width, depth, height, mode, z_locked_2d, gravity, lattice_k, base_cell,
                skin,
            )),
            "f64" => EngineInner::CpuF64(build_engine::<f64>(
                units, width, depth, height, mode, z_locked_2d, gravity, lattice_k, base_cell,
                skin,
            )),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown precision '{other}' (expected 'f32' or 'f64')"
                )))
            }
        };
        // Resolve the backend: GPU only when hardware is available, the user did
        // not force CPU, precision is f32, and the user explicitly asked for GPU.
        let gpu_available = if backend != "cpu" && precision == "f32" {
            pysedpack_gpu::should_use_gpu(parse_backend_choice(backend)?, 0, false, false)
        } else {
            false
        };
        // The engine currently steps on the CPU for every backend, so report "cpu" honestly.
        // (GPU stepping through pysedpack-gpu is not wired into the Python engine yet.)
        let _ = gpu_available;
        let backend_choice = parse_backend_choice(backend)?;
        let resolved = if pysedpack_gpu::probe_gpu_adapter().is_some()
            && matches!(backend_choice, pysedpack_gpu::BackendChoice::Auto | pysedpack_gpu::BackendChoice::Gpu)
            && precision == "f32"
        {
            "gpu"
        } else {
            "cpu"
        };
        Ok(Self {
            inner,
            backend: resolved.to_string(),
            backend_choice,
            gpu_engine: None,
        })
    }

    fn backend(&self) -> &str {
        &self.backend
    }

    fn add_material(
        &mut self,
        youngs_mod: f64,
        poisson: f64,
        friction: f64,
        rolling_friction: f64,
        restitution: f64,
        density: f64,
    ) -> PyResult<u16> {
        with_engine_mut!(self, e => add_material_to(
            e, youngs_mod, poisson, friction, rolling_friction, restitution, density
        ))
    }

    fn set_material_plastic(
        &mut self,
        mat_id: u16,
        yield_stress: f64,
        plastic_ratio: f64,
    ) -> PyResult<()> {
        with_engine_mut!(self, e => set_material_plastic_on(e, mat_id, yield_stress, plastic_ratio))
    }

    #[allow(clippy::too_many_arguments)]
    fn set_fluid(
        &mut self,
        enabled: bool,
        density: f64,
        viscosity: f64,
        velocity: (f64, f64, f64),
        drag_c1: f64,
        drag_c2: f64,
        hindered_exponent: f64,
    ) {
        with_engine_mut!(self, e => set_fluid_on(
            e, enabled, density, viscosity, velocity, drag_c1, drag_c2, hindered_exponent
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn set_fluid_profile(
        &mut self,
        enabled: bool,
        density: f64,
        viscosity: f64,
        profile: &str,
        velocity: (f64, f64, f64),
        shear_rate: (f64, f64),
        z_ref: f64,
        u_star: f64,
        z0: f64,
        direction_xy: (f64, f64),
        drag_model: &str,
        hindered_settling: bool,
    ) -> PyResult<()> {
        with_engine_mut!(self, e => set_fluid_profile_on(
            e, enabled, density, viscosity, profile, velocity, shear_rate, z_ref, u_star, z0,
            direction_xy, drag_model, hindered_settling
        ))
    }

    #[pyo3(signature = (platen_z=None, platen_vz=0.0))]
    fn set_platen(&mut self, platen_z: Option<f64>, platen_vz: f64) {
        self.gpu_engine = None;
        match &mut self.inner {
            EngineInner::CpuF32(e) => {
                e.world.platen_z = platen_z;
                e.world.platen_vz = f32::from_f64(platen_vz);
            }
            EngineInner::CpuF64(e) => {
                e.world.platen_z = platen_z;
                e.world.platen_vz = platen_vz;
            }
        }
    }

    #[pyo3(signature = (
        normal,
        point,
        area,
        mode="strain_rate",
        target_stress=0.0,
        gain=0.1,
        max_vel=0.1,
        strain_rate=0.01,
        max_inertial_number=1e-3
    ))]
    #[allow(clippy::too_many_arguments)]
    fn set_compaction_platen(
        &mut self,
        normal: (f64, f64, f64),
        point: (f64, f64, f64),
        area: f64,
        mode: &str,
        target_stress: f64,
        gain: f64,
        max_vel: f64,
        strain_rate: f64,
        max_inertial_number: f64,
    ) -> PyResult<()> {
        require_finite3("normal", normal)?;
        require_finite3("point", point)?;
        require_positive("area", area)?;
        require_finite("target_stress", target_stress)?;
        require_finite("gain", gain)?;
        require_finite("max_vel", max_vel)?;
        require_finite("strain_rate", strain_rate)?;
        require_positive("max_inertial_number", max_inertial_number)?;
        let platen_mode = match mode {
            "strain_rate" => PlatenMode::StrainRate { strain_rate },
            "stress" | "stress_control" | "stress_servo" => PlatenMode::StressServo {
                target_stress,
                gain,
                max_vel,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown platen mode '{other}' (expected 'strain_rate' or 'stress_servo')"
                )))
            }
        };
        with_engine_mut!(self, e => {
            let mut p = CompactionPlaten::oblique(
                [normal.0, normal.1, normal.2],
                [point.0, point.1, point.2],
                area,
                platen_mode,
            );
            p.max_inertial_number = max_inertial_number;
            e.compaction_platen = Some(p);
        });
        Ok(())
    }

    /// Update the stress-servo target without moving the platen (smooth compaction ramp).
    fn set_platen_target_stress(&mut self, target_stress: f64) -> PyResult<()> {
        require_finite("target_stress", target_stress)?;
        with_engine_mut!(self, e => {
            if let Some(p) = e.compaction_platen.as_mut() {
                if let PlatenMode::StressServo { target_stress: t, .. } = &mut p.mode {
                    *t = target_stress;
                }
            }
        });
        Ok(())
    }

    fn clear_compaction_platen(&mut self) {
        with_engine_mut!(self, e => e.compaction_platen = None)
    }

    fn platen_status(&self) -> Option<(f64, f64, f64, f64)> {
        with_engine!(self, e => e.compaction_platen.as_ref().map(|p| {
            // Sphere contacts reset last_stress each force evaluation; add the polyhedra
            // reaction on the platen (computed afterwards) so polyhedron-only packs report stress.
            let mut stress = p.last_stress;
            if p.area > 0.0 && !e.polyhedra.is_empty() {
                stress += e.polyhedra.last_platen_force / p.area;
            }
            (p.offset, p.velocity_n, stress, p.last_inertial_number)
        }))
    }

    /// Bed-averaged Love-Weber contact stress tensor (compression positive), dimensionless:
    /// (sigma_xx, sigma_yy, sigma_zz, tau_xz, tau_yz, tau_xy).
    fn contact_stress_tensor(&self) -> (f64, f64, f64, f64, f64, f64) {
        with_engine!(self, e => {
            let t = e.contact_stress_tensor();
            (t[0], t[1], t[2], t[3], t[4], t[5])
        })
    }

    /// Switch the container to a cylindrical core plug (fixed radial wall, floor at z = 0).
    /// radius, height and optional center are dimensionless lengths.
    #[pyo3(signature = (radius, height, center_x=None, center_y=None))]
    fn set_cylinder_container(&mut self, radius: f64, height: f64, center_x: Option<f64>, center_y: Option<f64>) -> PyResult<()> {
        if !(radius > 0.0) || !(height > 0.0) {
            return Err(PyValueError::new_err("cylinder radius and height must be > 0"));
        }
        with_engine_mut!(self, e => {
            let cx = center_x.unwrap_or(radius);
            let cy = center_y.unwrap_or(radius);
            e.world.container = pysedpack_core::state::ContainerShape::Cylinder {
                radius: pysedpack_core::state::Real::from_f64(radius),
                height: pysedpack_core::state::Real::from_f64(height),
                center_xy: [pysedpack_core::state::Real::from_f64(cx), pysedpack_core::state::Real::from_f64(cy)],
            };
            Ok(())
        })
    }

    /// Set the dimensionless gravity / body-acceleration vector `(gx, gy, gz)`.
    /// Used by optional external forces such as sinusoidal vibration densification.
    fn set_gravity(&mut self, gx: f64, gy: f64, gz: f64) -> PyResult<()> {
        require_finite3("gravity", (gx, gy, gz))?;
        with_engine_mut!(self, e => {
            set_gravity_on(e, (gx, gy, gz));
        });
        Ok(())
    }

    fn set_stiffness_scale(&mut self, scale: f64) {
        self.gpu_engine = None;
        match &mut self.inner {
            EngineInner::CpuF32(e) => e.world.stiffness_scale = f32::from_f64(scale),
            EngineInner::CpuF64(e) => e.world.stiffness_scale = scale,
        }
    }

    fn add_sphere(
        &mut self,
        pos: (f64, f64, f64),
        vel: (f64, f64, f64),
        radius: f64,
        mat_id: u16,
        active: bool,
    ) -> PyResult<usize> {
        with_engine_mut!(self, e => add_sphere_to(e, pos, vel, radius, mat_id, active))
    }

    #[allow(clippy::too_many_arguments)]
    fn add_clump(
        &mut self,
        com_pos: (f64, f64, f64),
        vel: (f64, f64, f64),
        quat: (f64, f64, f64, f64),
        local_offsets: Vec<[f64; 3]>,
        sub_radii: Vec<f64>,
        mat_id: u16,
        active: bool,
    ) -> PyResult<usize> {
        with_engine_mut!(self, e => add_clump_to(
            e, com_pos, vel, quat, local_offsets, sub_radii, mat_id, active
        ))
    }

    fn active_backend(&self) -> &'static str {
        match &self.inner {
            EngineInner::CpuF32(e) => {
                let cpu_only_features = !e.polyhedra.is_empty()
                    || !e.clumps.clumps.is_empty()
                    || !e.bonds.bonds.is_empty()
                    || e.world.fluid.enabled
                    || e.fluid_field.as_ref().is_some_and(|f| f.enabled)
                    || e.compaction_platen.is_some()
                    || matches!(e.world.container, pysedpack_core::state::ContainerShape::Cylinder { .. })
                    || matches!(e.world.container, pysedpack_core::state::ContainerShape::Box { lateral: BoundaryMode::PeriodicX, .. });
                if !cpu_only_features
                    && pysedpack_gpu::should_use_gpu(
                        self.backend_choice,
                        e.world.cell.len(),
                        false,
                        !e.polyhedra.is_empty(),
                    )
                {
                    "gpu"
                } else {
                    "cpu"
                }
            }
            EngineInner::CpuF64(_) => "cpu",
        }
    }

    fn step_n(&mut self, py: Python<'_>, n_steps: usize, dt: f64) -> PyResult<()> {
        require_positive("dt", dt)?;
        if self.backend_choice == pysedpack_gpu::BackendChoice::Gpu {
            match &self.inner {
                EngineInner::CpuF64(_) => {
                    return Err(PyRuntimeError::new_err(
                        "backend='gpu' requires precision='f32' (got 'f64')",
                    ));
                }
                EngineInner::CpuF32(e) => {
                    if !e.polyhedra.is_empty() {
                        return Err(PyRuntimeError::new_err(
                            "backend='gpu' does not support sphero-polyhedra (CPU-only in v1); use backend='auto' or 'cpu'",
                        ));
                    }
                    if pysedpack_gpu::probe_gpu_adapter().is_none() {
                        return Err(PyRuntimeError::new_err(
                            "backend='gpu' requested, but no usable hardware GPU adapter was found",
                        ));
                    }
                }
            }
        }
        let use_gpu = self.active_backend() == "gpu";
        match &mut self.inner {
            EngineInner::CpuF32(e) => {
                if use_gpu {
                    let gpu_slot = &mut self.gpu_engine;
                    py.allow_threads(|| step_gpu_f32(e, gpu_slot, n_steps, dt as f32))
                        .map_err(PyRuntimeError::new_err)?;
                } else {
                    py.allow_threads(|| e.step_n(n_steps, dt as f32));
                }
            }
            EngineInner::CpuF64(e) => py.allow_threads(|| e.step_n(n_steps, dt)),
        }
        Ok(())
    }

    // --- Phase 2: Tier-B Bonded Ductile Clusters ---

    fn set_ductile_mode(&mut self, mode: &str) -> PyResult<()> {
        let m = match mode {
            "rigid" | "none" => DuctileMode::Rigid,
            "plastic" | "contact" => DuctileMode::Plastic,
            "bonded" => DuctileMode::Bonded,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown ductile_mode '{other}' (expected 'rigid', 'plastic', or 'bonded')"
                )))
            }
        };
        with_engine_mut!(self, e => e.bonds.mode = m);
        Ok(())
    }

    #[pyo3(signature = (
        i,
        j,
        cluster_id=0,
        normal_stiffness=1.0,
        shear_stiffness=0.5,
        radius_multiplier=0.8,
        tensile_strength=0.0,
        shear_strength=0.0,
        yield_moment_stress=0.0,
        damping_ratio=0.1,
        breakable=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_bond(
        &mut self,
        i: usize,
        j: usize,
        cluster_id: u32,
        normal_stiffness: f64,
        shear_stiffness: f64,
        radius_multiplier: f64,
        tensile_strength: f64,
        shear_strength: f64,
        yield_moment_stress: f64,
        damping_ratio: f64,
        breakable: bool,
    ) -> PyResult<usize> {
        require_positive("normal_stiffness", normal_stiffness)?;
        require_positive("shear_stiffness", shear_stiffness)?;
        require_positive("radius_multiplier", radius_multiplier)?;
        let idx = with_engine_mut!(self, e => {
            let n = e.world.len();
            if i >= n || j >= n || i == j {
                return Err(PyValueError::new_err(format!("invalid bond indices ({i}, {j}) for n={n}")));
            }
            let params = BondParams {
                normal_stiffness: Real::from_f64(normal_stiffness),
                shear_stiffness: Real::from_f64(shear_stiffness),
                radius_multiplier: Real::from_f64(radius_multiplier),
                tensile_strength: Real::from_f64(tensile_strength.max(0.0)),
                shear_strength: Real::from_f64(shear_strength.max(0.0)),
                yield_moment_stress: Real::from_f64(yield_moment_stress.max(0.0)),
                damping_ratio: Real::from_f64(damping_ratio.max(0.0)),
                breakable,
            };
            e.bonds.mode = DuctileMode::Bonded;
            e.bonds.add_bond(&e.world, i, j, cluster_id, params)
        });
        Ok(idx)
    }

    #[pyo3(signature = (
        sphere_indices,
        cluster_id=0,
        normal_stiffness=1.0,
        shear_stiffness=0.5,
        radius_multiplier=0.8,
        tensile_strength=0.0,
        shear_strength=0.0,
        yield_moment_stress=0.0,
        damping_ratio=0.1,
        breakable=false,
        max_dist_factor=1.15
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_bonded_cluster(
        &mut self,
        sphere_indices: Vec<usize>,
        cluster_id: u32,
        normal_stiffness: f64,
        shear_stiffness: f64,
        radius_multiplier: f64,
        tensile_strength: f64,
        shear_strength: f64,
        yield_moment_stress: f64,
        damping_ratio: f64,
        breakable: bool,
        max_dist_factor: f64,
    ) -> PyResult<usize> {
        require_positive("normal_stiffness", normal_stiffness)?;
        require_positive("shear_stiffness", shear_stiffness)?;
        require_positive("radius_multiplier", radius_multiplier)?;
        require_positive("max_dist_factor", max_dist_factor)?;
        let added = with_engine_mut!(self, e => {
            let n = e.world.len();
            if sphere_indices.iter().any(|&idx| idx >= n) {
                return Err(PyValueError::new_err(format!("sphere_indices contains out-of-bounds index for n={n}")));
            }
            let params = BondParams {
                normal_stiffness: Real::from_f64(normal_stiffness),
                shear_stiffness: Real::from_f64(shear_stiffness),
                radius_multiplier: Real::from_f64(radius_multiplier),
                tensile_strength: Real::from_f64(tensile_strength.max(0.0)),
                shear_strength: Real::from_f64(shear_strength.max(0.0)),
                yield_moment_stress: Real::from_f64(yield_moment_stress.max(0.0)),
                damping_ratio: Real::from_f64(damping_ratio.max(0.0)),
                breakable,
            };
            e.bonds.mode = DuctileMode::Bonded;
            e.bonds.add_cluster_chain(&e.world, &sphere_indices, cluster_id, params, Real::from_f64(max_dist_factor))
        });
        Ok(added)
    }

    fn bond_stats(&self) -> (usize, usize, usize, usize) {
        with_engine!(self, e => (
            e.bonds.bonds.len(),
            e.bonds.n_intact(),
            e.bonds.n_yielded(),
            e.bonds.n_broken(),
        ))
    }

    // --- Phase 2: CPU Convex Sphero-Polyhedra ---

    fn add_polyhedron_cuboid(
        &mut self,
        half_extents: (f64, f64, f64),
        rounding_radius: f64,
        pos: (f64, f64, f64),
        mat_id: u16,
    ) -> PyResult<usize> {
        require_positive("half_extents.x", half_extents.0)?;
        require_positive("half_extents.y", half_extents.1)?;
        require_positive("half_extents.z", half_extents.2)?;
        require_finite("rounding_radius", rounding_radius)?;
        let idx = with_engine_mut!(self, e => {
            let mat = *e.world.materials.get(mat_id as usize)
                .ok_or_else(|| PyValueError::new_err(format!("unknown material id {mat_id}")))?;
            let body = make_cuboid(
                [Real::from_f64(half_extents.0), Real::from_f64(half_extents.1), Real::from_f64(half_extents.2)],
                Real::from_f64(rounding_radius.max(0.0)),
                [Real::from_f64(pos.0), Real::from_f64(pos.1), Real::from_f64(pos.2)],
                &mat,
                mat_id,
            );
            e.polyhedra.add(body)
        });
        Ok(idx)
    }

    fn add_polyhedron_octahedron(
        &mut self,
        radius: f64,
        rounding_radius: f64,
        pos: (f64, f64, f64),
        mat_id: u16,
    ) -> PyResult<usize> {
        require_positive("radius", radius)?;
        require_finite("rounding_radius", rounding_radius)?;
        let idx = with_engine_mut!(self, e => {
            let mat = *e.world.materials.get(mat_id as usize)
                .ok_or_else(|| PyValueError::new_err(format!("unknown material id {mat_id}")))?;
            let body = make_octahedron(
                Real::from_f64(radius),
                Real::from_f64(rounding_radius.max(0.0)),
                [Real::from_f64(pos.0), Real::from_f64(pos.1), Real::from_f64(pos.2)],
                &mat,
                mat_id,
            );
            e.polyhedra.add(body)
        });
        Ok(idx)
    }

    #[pyo3(signature = (eq_radius, rounding_fraction=0.10, n_vertices=12, seed=42, pos=(0.0, 0.0, 0.0), mat_id=0))]
    fn add_polyhedron_clast(
        &mut self,
        eq_radius: f64,
        rounding_fraction: f64,
        n_vertices: usize,
        seed: u64,
        pos: (f64, f64, f64),
        mat_id: u16,
    ) -> PyResult<usize> {
        require_positive("eq_radius", eq_radius)?;
        let idx = with_engine_mut!(self, e => {
            let mat = *e.world.materials.get(mat_id as usize)
                .ok_or_else(|| PyValueError::new_err(format!("unknown material id {mat_id}")))?;
            let body = make_angular_clast(
                Real::from_f64(eq_radius),
                Real::from_f64(rounding_fraction),
                n_vertices,
                seed,
                [Real::from_f64(pos.0), Real::from_f64(pos.1), Real::from_f64(pos.2)],
                &mat,
                mat_id,
            );
            e.polyhedra.add(body)
        });
        Ok(idx)
    }

    /// Add a true convex polyhedron with a geological habit:
    /// "angular" (faceted quartz/feldspar clast), "blocky", "subrounded",
    /// "platy" (thin hexagonal mica plate), or "clast_legacy" (Fibonacci clast).
    #[pyo3(signature = (habit, eq_radius, aspect_ratio=1.3, rounding_fraction=0.06, n_faces=12, seed=42, pos=(0.0, 0.0, 0.0), mat_id=0, quat=(1.0, 0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), zingg=None))]
    #[allow(clippy::too_many_arguments)]
    fn add_polyhedron_habit(
        &mut self,
        habit: &str,
        eq_radius: f64,
        aspect_ratio: f64,
        rounding_fraction: f64,
        n_faces: usize,
        seed: u64,
        pos: (f64, f64, f64),
        mat_id: u16,
        quat: (f64, f64, f64, f64),
        vel: (f64, f64, f64),
        zingg: Option<(f64, f64)>,
    ) -> PyResult<usize> {
        require_positive("eq_radius", eq_radius)?;
        let idx = with_engine_mut!(self, e => {
            let mat = *e.world.materials.get(mat_id as usize)
                .ok_or_else(|| PyValueError::new_err(format!("unknown material id {mat_id}")))?;
            let mut body = make_habit_zingg(
                habit,
                Real::from_f64(eq_radius),
                aspect_ratio,
                rounding_fraction,
                n_faces,
                seed,
                [Real::from_f64(pos.0), Real::from_f64(pos.1), Real::from_f64(pos.2)],
                &mat,
                mat_id,
                zingg,);
            let q = [quat.0, quat.1, quat.2, quat.3];
            let n2 = q.iter().map(|v| v * v).sum::<f64>();
            if n2 > 1e-24 {
                let inv = 1.0 / n2.sqrt();
                body.quat = [
                    Real::from_f64(q[0] * inv),
                    Real::from_f64(q[1] * inv),
                    Real::from_f64(q[2] * inv),
                    Real::from_f64(q[3] * inv),
                ];
            }
            body.vel = [Real::from_f64(vel.0), Real::from_f64(vel.1), Real::from_f64(vel.2)];
            e.polyhedra.add(body)
        });
        Ok(idx)
    }

    /// World-space geometry of every polyhedron (dimensionless engine units).
    ///
    /// Returns `(centers, quats, rounding, eq_radii, mat_ids, vertices_world, offsets)` where
    /// `vertices_world[offsets[i]..offsets[i + 1]]` are the core-hull vertices of body `i`.
    #[allow(clippy::type_complexity)]
    fn polyhedra_geometry(
        &self,
    ) -> (
        Vec<[f64; 3]>,
        Vec<[f64; 4]>,
        Vec<f64>,
        Vec<f64>,
        Vec<u16>,
        Vec<[f64; 3]>,
        Vec<usize>,
    ) {
        with_engine!(self, e => {
            let mut centers = Vec::new();
            let mut quats = Vec::new();
            let mut rounding = Vec::new();
            let mut eqr = Vec::new();
            let mut mats = Vec::new();
            let mut verts = Vec::new();
            let mut offsets = vec![0usize];
            for b in &e.polyhedra.bodies {
                centers.push([b.pos[0].to_f64(), b.pos[1].to_f64(), b.pos[2].to_f64()]);
                quats.push([b.quat[0].to_f64(), b.quat[1].to_f64(), b.quat[2].to_f64(), b.quat[3].to_f64()]);
                rounding.push(b.rounding_radius.to_f64());
                eqr.push(b.eq_radius.to_f64());
                mats.push(b.mat_id);
                for v in &b.vertices_local {
                    let w = quat_rotate(b.quat, *v);
                    verts.push([
                        (b.pos[0] + w[0]).to_f64(),
                        (b.pos[1] + w[1]).to_f64(),
                        (b.pos[2] + w[2]).to_f64(),
                    ]);
                }
                offsets.push(verts.len());
            }
            (centers, quats, rounding, eqr, mats, verts, offsets)
        })
    }

    /// Local (body-frame) core-hull vertices of every polyhedron.
    fn polyhedra_local_vertices(&self) -> (Vec<[f64; 3]>, Vec<usize>) {
        with_engine!(self, e => {
            let mut verts = Vec::new();
            let mut offsets = vec![0usize];
            for b in &e.polyhedra.bodies {
                for v in &b.vertices_local {
                    verts.push([v[0].to_f64(), v[1].to_f64(), v[2].to_f64()]);
                }
                offsets.push(verts.len());
            }
            (verts, offsets)
        })
    }

    fn set_bond_plasticity(&mut self, enabled: bool) {
        with_engine_mut!(self, e => { e.bonds.plasticity_enabled = enabled; });
    }

    fn n_polyhedra(&self) -> usize {
        with_engine!(self, e => e.polyhedra.len())
    }

    fn polyhedra_positions(&self) -> Vec<[f64; 3]> {
        with_engine!(self, e => e.polyhedra.bodies.iter().map(|b| [b.pos[0].to_f64(), b.pos[1].to_f64(), b.pos[2].to_f64()]).collect())
    }

    fn polyhedra_radii(&self) -> Vec<f64> {
        with_engine!(self, e => e.polyhedra.bodies.iter().map(|b| b.eq_radius.to_f64()).collect())
    }

    fn ramp_stiffness(
        &mut self,
        py: Python<'_>,
        target_scale: f64,
        n_steps: usize,
        dt: f64,
        vel_damping: f64,
    ) -> PyResult<()> {
        require_positive("dt", dt)?;
        require_finite("target_scale", target_scale)?;
        require_finite("vel_damping", vel_damping)?;
        self.gpu_engine = None;
        match &mut self.inner {
            EngineInner::CpuF32(e) => py.allow_threads(|| {
                e.ramp_stiffness(target_scale as f32, n_steps, dt as f32, vel_damping as f32)
            }),
            EngineInner::CpuF64(e) => {
                py.allow_threads(|| e.ramp_stiffness(target_scale, n_steps, dt, vel_damping))
            }
        }
        Ok(())
    }

    fn zero_velocities(&mut self) {
        self.gpu_engine = None;
        match &mut self.inner {
            EngineInner::CpuF32(e) => e.zero_velocities(),
            EngineInner::CpuF64(e) => e.zero_velocities(),
        }
    }

    fn positions_abs(&self) -> Vec<[f64; 3]> {
        with_engine!(self, e => positions_of(e))
    }

    fn velocities(&self) -> Vec<[f64; 3]> {
        with_engine!(self, e => to_f64_vec3(&e.world.vel))
    }

    fn omegas(&self) -> Vec<[f64; 3]> {
        with_engine!(self, e => to_f64_vec3(&e.world.omega))
    }

    fn radii(&self) -> Vec<f64> {
        with_engine!(self, e => e.world.radius.iter().map(|r| r.to_f64()).collect())
    }

    fn active(&self) -> Vec<u8> {
        with_engine!(self, e => e.world.active.clone())
    }

    fn mat_ids(&self) -> Vec<u16> {
        with_engine!(self, e => e.world.mat_id.clone())
    }

    fn summary_json(&self) -> PyResult<String> {
        let summary = with_engine!(self, e => summary_of(e));
        serde_json::to_string(&summary).map_err(|err| PyValueError::new_err(err.to_string()))
    }

    #[pyo3(signature = (ductile_mat_ids=None, volume_override=None))]
    fn compute_metrics_json(
        &self,
        ductile_mat_ids: Option<Vec<u16>>,
        volume_override: Option<f64>,
    ) -> PyResult<String> {
        if let Some(v) = volume_override {
            require_positive("volume_override", v)?;
        }
        with_engine!(self, e => metrics_json_of(e, ductile_mat_ids, volume_override))
    }

    #[pyo3(signature = (voxel_size, z_bounds=None))]
    #[allow(clippy::type_complexity)]
    fn voxelize<'py>(
        &self,
        py: Python<'py>,
        voxel_size: f64,
        z_bounds: Option<(f64, f64)>,
    ) -> PyResult<(usize, usize, usize, f64, [f64; 3], f64, f64, Vec<u8>)> {
        require_positive("voxel_size", voxel_size)?;
        let grid = with_engine!(self, e => py
            .allow_threads(|| pysedpack_core::voxelizer::voxelize_world(&e.world, voxel_size, z_bounds))
            .map_err(|err| PyValueError::new_err(err.to_string()))?);
        Ok(grid_tuple!(grid))
    }

    fn precision(&self) -> &'static str {
        match &self.inner {
            EngineInner::CpuF32(_) => "f32",
            EngineInner::CpuF64(_) => "f64",
        }
    }

    fn step(&self) -> u64 {
        with_engine!(self, e => e.world.step)
    }

    fn time(&self) -> f64 {
        with_engine!(self, e => e.world.time)
    }

    fn len(&self) -> usize {
        with_engine!(self, e => e.world.cell.len())
    }

    fn kinetic_energy(&self) -> f64 {
        with_engine!(self, e => e.world.kinetic_energy_f64())
    }

    fn critical_dt(&self) -> f64 {
        with_engine!(self, e => {
            let mut dt = e.world.critical_dt_f64().min(e.bonds.critical_dt_f64(&e.world));
            let s = e.world.stiffness_scale.to_f64().max(1e-12);
            for b in &e.polyhedra.bodies {
                if !b.active {
                    continue;
                }
                if let Some(m) = e.world.materials.get(b.mat_id as usize) {
                    let r = b.eq_radius.to_f64();
                    let rho = m.density.to_f64();
                    let nu = m.poisson.to_f64();
                    let g_mod = m.shear_mod().to_f64() * s;
                    if r > 0.0 && rho > 0.0 && g_mod > 0.0 {
                        let dt_r = core::f64::consts::PI * r * (rho / g_mod).sqrt() / (0.1631 * nu + 0.8766);
                        if dt_r < dt {
                            dt = dt_r;
                        }
                    }
                }
            }
            dt
        })
    }

    fn precision_advisory(&self, min_overlap: f64) -> Option<String> {
        with_engine!(self, e => e.world.precision_advisory(min_overlap))
    }

    fn write_snapshot(&self, path: &str) -> PyResult<()> {
        match &self.inner {
            EngineInner::CpuF32(e) => write_snapshot_of(e, "f32", path),
            EngineInner::CpuF64(e) => write_snapshot_of(e, "f64", path),
        }
    }
}

#[pyfunction]
#[pyo3(name = "auto_softened_modulus", signature = (d50_m, rho_s=2650.0, rho_f=1000.0, g=9.80665, target_overlap_ratio=1e-3))]
fn py_auto_softened_modulus(
    d50_m: f64,
    rho_s: f64,
    rho_f: f64,
    g: f64,
    target_overlap_ratio: f64,
) -> f64 {
    pysedpack_core::units::auto_softened_modulus(d50_m, rho_s, rho_f, g, target_overlap_ratio)
}

#[pyfunction]
#[pyo3(name = "ferguson_church_terminal_velocity", signature = (d_m, rho_s=2650.0, rho_f=1000.0, nu_m2_s=1.004e-6, g=9.80665, c1=18.0, c2=0.4))]
fn py_ferguson_church_terminal_velocity(
    d_m: f64,
    rho_s: f64,
    rho_f: f64,
    nu_m2_s: f64,
    g: f64,
    c1: f64,
    c2: f64,
) -> f64 {
    pysedpack_core::units::ferguson_church_terminal_velocity(d_m, rho_s, rho_f, nu_m2_s, g, c1, c2)
}

#[pyfunction]
#[pyo3(name = "fnv1a64")]
fn py_fnv1a64(py: Python<'_>, data: &[u8]) -> u64 {
    py.allow_threads(|| pysedpack_core::io::fnv1a64(data))
}

fn parse_backend_choice(backend: &str) -> PyResult<pysedpack_gpu::BackendChoice> {
    match backend {
        "auto" => Ok(pysedpack_gpu::BackendChoice::Auto),
        "gpu" => Ok(pysedpack_gpu::BackendChoice::Gpu),
        "cpu" => Ok(pysedpack_gpu::BackendChoice::Cpu),
        other => Err(PyValueError::new_err(format!("unknown backend: {other}"))),
    }
}

#[pyfunction]
#[pyo3(name = "probe_gpu_adapter")]
fn py_probe_gpu_adapter() -> Option<(String, String, String, bool)> {
    pysedpack_gpu::probe_gpu_adapter().map(|a| (a.name, a.backend, a.device_type, a.is_hardware))
}

#[pyfunction]
#[pyo3(name = "should_use_gpu")]
fn py_should_use_gpu(
    backend: &str,
    n_spheres: usize,
    precision_f64: bool,
    has_polyhedra: bool,
) -> PyResult<bool> {
    Ok(pysedpack_gpu::should_use_gpu(parse_backend_choice(backend)?, n_spheres, precision_f64, has_polyhedra))
}

#[pyfunction]
#[pyo3(name = "validate_wgsl_with_naga")]
fn py_validate_wgsl_with_naga() -> PyResult<()> {
    pysedpack_gpu::validate_wgsl_with_naga()
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

#[pyfunction]
#[pyo3(name = "voxelize_spheres")]
#[allow(clippy::type_complexity)]
fn py_voxelize_spheres(
    py: Python<'_>,
    positions: Vec<[f64; 3]>,
    radii: Vec<f64>,
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    voxel_size: f64,
) -> PyResult<(usize, usize, usize, f64, [f64; 3], f64, f64, Vec<u8>)> {
    require_positive("voxel_size", voxel_size)?;
    if positions.len() != radii.len() {
        return Err(PyValueError::new_err(format!(
            "positions ({}) and radii ({}) must have the same length",
            positions.len(),
            radii.len()
        )));
    }
    let grid = py
        .allow_threads(|| {
            pysedpack_core::voxelizer::voxelize_spheres(
                &positions, &radii, bbox_min, bbox_max, voxel_size,
            )
        })
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(grid_tuple!(grid))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_function(wrap_pyfunction!(py_auto_softened_modulus, m)?)?;
    m.add_function(wrap_pyfunction!(py_ferguson_church_terminal_velocity, m)?)?;
    m.add_function(wrap_pyfunction!(py_fnv1a64, m)?)?;
    m.add_function(wrap_pyfunction!(py_probe_gpu_adapter, m)?)?;
    m.add_function(wrap_pyfunction!(py_should_use_gpu, m)?)?;
    m.add_function(wrap_pyfunction!(py_validate_wgsl_with_naga, m)?)?;
    m.add_function(wrap_pyfunction!(py_voxelize_spheres, m)?)?;
    Ok(())
}
