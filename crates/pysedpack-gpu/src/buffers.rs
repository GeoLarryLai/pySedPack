//! GPU buffer layouts for the Phase 1 wgpu pipeline.
//!
//! Every struct here is `#[repr(C)]` + `bytemuck::Pod` and mirrors a WGSL
//! storage/uniform declaration byte-for-byte. Vector-like data is stored as
//! `[T; 4]` (WGSL `vec4<T>`) and spare `w` lanes carry packed scalars so that
//! no implicit WGSL `vec3` padding ever appears. Sizes are checked at compile
//! time below; any change here must be mirrored in `shaders.wgsl`.
//!
//! Assumed `pysedpack_core::state::World<f32>` layout (Phase 0):
//! SoA `Vec`s `cell: [i32; 3]`, `offset/vel/omega: [f32; 3]`,
//! `radius/inv_mass/inv_inertia: f32`, `mat_id: u16`, `active: u8`,
//! plus `materials: Vec<Material<f32>>`.

use pysedpack_core::state::World;

/// Bit position of the `active` flag inside `GpuSpherePosCell::cell[3]`.
pub const ACTIVE_SHIFT: u32 = 16;
/// Mask for the material id inside `GpuSpherePosCell::cell[3]`.
pub const MAT_ID_MASK: u32 = 0xFFFF;

/// Global uniform parameters (96 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSimParams {
    pub n_spheres: u32,
    pub n_pairs: u32,
    pub n_old_pairs: u32,
    pub n_materials: u32,
    pub dt: f32,
    pub h_p: f32,
    pub inv_h_p: f32,
    pub stiffness_scale: f32,
    pub gravity: [f32; 4],
    pub box_dims: [f32; 4],
    pub flags: [u32; 4],
    pub platen_vel: [f32; 4],
}

/// Cell-relative position (32 B).
/// `cell.xyz` = lattice cell, `cell.w` = `mat_id | (active << 16)`;
/// `offset_r.xyz` = in-cell offset, `offset_r.w` = radius.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSpherePosCell {
    pub cell: [i32; 4],
    pub offset_r: [f32; 4],
}

impl GpuSpherePosCell {
    #[inline]
    pub fn pack_meta(mat_id: u16, active: bool) -> i32 {
        ((mat_id as u32 & MAT_ID_MASK) | ((active as u32) << ACTIVE_SHIFT)) as i32
    }

    #[inline]
    pub fn mat_id(&self) -> u16 {
        ((self.cell[3] as u32) & MAT_ID_MASK) as u16
    }

    #[inline]
    pub fn active(&self) -> bool {
        ((self.cell[3] as u32) >> ACTIVE_SHIFT) & 1 != 0
    }
}

/// Velocity state (32 B).
/// `vel_invm.xyz` = velocity, `vel_invm.w` = inverse mass;
/// `omega_invi.xyz` = angular velocity, `omega_invi.w` = inverse inertia.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSphereVel {
    pub vel_invm: [f32; 4],
    pub omega_invi: [f32; 4],
}

/// Accumulated force / torque per sphere (32 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSphereForce {
    pub force: [f32; 4],
    pub torque: [f32; 4],
}

/// Material table entry (32 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMaterial {
    pub youngs_mod: f32,
    pub poisson: f32,
    pub friction: f32,
    pub rolling_friction: f32,
    pub restitution: f32,
    pub density: f32,
    pub yield_stress: f32,
    pub plastic_ratio: f32,
}

/// Persistent per-pair contact history (32 B). Scalars, not vec3, to avoid
/// WGSL 16-byte alignment padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPairState {
    pub i: u32,
    pub j: u32,
    pub xi_x: f32,
    pub xi_y: f32,
    pub xi_z: f32,
    pub plastic_state: f32,
    pub max_overlap: f32,
    pub flags: u32,
}

/// Per-pair scratch output of the contact pass (48 B).
/// `force_i.xyz` = force on i, `force_i.w` = overlap ratio.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPairScratch {
    pub force_i: [f32; 4],
    pub torque_i: [f32; 4],
    pub torque_j: [f32; 4],
}

/// CSR gather entry (8 B). `sign` = +1 if the sphere is `i`, -1 if `j`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuCsrEntry {
    pub pair_idx: u32,
    pub sign: i32,
}

/// Reduction output (16 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuReduceOut {
    pub ke_total: f32,
    pub max_overlap: f32,
    pub platen_force: f32,
    pub active_contacts: u32,
}

const _: () = assert!(core::mem::size_of::<GpuSimParams>() == 96);
const _: () = assert!(core::mem::size_of::<GpuSpherePosCell>() == 32);
const _: () = assert!(core::mem::size_of::<GpuSphereVel>() == 32);
const _: () = assert!(core::mem::size_of::<GpuSphereForce>() == 32);
const _: () = assert!(core::mem::size_of::<GpuMaterial>() == 32);
const _: () = assert!(core::mem::size_of::<GpuPairState>() == 32);
const _: () = assert!(core::mem::size_of::<GpuPairScratch>() == 48);
const _: () = assert!(core::mem::size_of::<GpuCsrEntry>() == 8);
const _: () = assert!(core::mem::size_of::<GpuReduceOut>() == 16);

/// Tier-B parallel-bond state (96 B, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBondState {
    pub i: u32,
    pub j: u32,
    pub intact: u32,
    pub breakable: u32,
    pub rest_length: f32,
    pub radius: f32,
    pub kn: f32,
    pub ks: f32,
    pub tensile_strength: f32,
    pub shear_strength: f32,
    pub yield_moment_stress: f32,
    pub damping_ratio: f32,
    pub force_n: f32,
    pub moment_t: f32,
    pub yielded: u32,
    pub pad0: u32,
    pub force_s: [f32; 4],
    pub moment_b: [f32; 4],
}

/// Per-bond scratch output of the `bond_forces` pass (48 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBondScratch {
    pub force_i: [f32; 4],
    pub torque_i: [f32; 4],
    pub torque_j: [f32; 4],
}

const _: () = assert!(core::mem::size_of::<GpuBondState>() == 96);
const _: () = assert!(core::mem::size_of::<GpuBondScratch>() == 48);


/// Pack an f32 `World` into GPU sphere and material buffers.
pub fn pack_world_f32(
    world: &World<f32>,
) -> (Vec<GpuSpherePosCell>, Vec<GpuSphereVel>, Vec<GpuMaterial>) {
    let n = world.radius.len();
    let mut pos_cell = Vec::with_capacity(n);
    let mut vel = Vec::with_capacity(n);

    for s in 0..n {
        let c = world.cell[s];
        let o = world.offset[s];
        let v = world.vel[s];
        let w = world.omega[s];
        pos_cell.push(GpuSpherePosCell {
            cell: [
                c[0],
                c[1],
                c[2],
                GpuSpherePosCell::pack_meta(world.mat_id[s], world.active[s] != 0),
            ],
            offset_r: [o[0], o[1], o[2], world.radius[s]],
        });
        vel.push(GpuSphereVel {
            vel_invm: [v[0], v[1], v[2], world.inv_mass[s]],
            omega_invi: [w[0], w[1], w[2], world.inv_inertia[s]],
        });
    }

    let materials = world
        .materials
        .iter()
        .enumerate()
        .map(|(k, m)| {
            let (ys, pr) = world.material_plastic.get(k).copied().unwrap_or((0.0, 0.0));
            GpuMaterial {
            youngs_mod: m.youngs_mod,
            poisson: m.poisson,
            friction: m.friction,
            rolling_friction: m.rolling_friction,
            restitution: m.restitution,
            density: m.density,
                yield_stress: ys,
                plastic_ratio: pr,
            }
        })
        .collect();

    (pos_cell, vel, materials)
}

/// Write GPU sphere state (cell, offset, velocity, angular velocity, active)
/// back into an f32 `World`. Radius, mass, inertia and material ids are
/// treated as read-only on the GPU and are not copied back.
pub fn unpack_world_f32(
    pos_cell: &[GpuSpherePosCell],
    vel: &[GpuSphereVel],
    world: &mut World<f32>,
) {
    let n = world.radius.len();
    debug_assert_eq!(pos_cell.len(), n, "pos_cell length mismatch");
    debug_assert_eq!(vel.len(), n, "vel length mismatch");
    let n = n.min(pos_cell.len()).min(vel.len());

    for s in 0..n {
        let pc = &pos_cell[s];
        world.cell[s] = [pc.cell[0], pc.cell[1], pc.cell[2]];
        world.offset[s] = [pc.offset_r[0], pc.offset_r[1], pc.offset_r[2]];
        world.active[s] = pc.active() as u8;

        let v = &vel[s];
        world.vel[s] = [v.vel_invm[0], v.vel_invm[1], v.vel_invm[2]];
        world.omega[s] = [v.omega_invi[0], v.omega_invi[1], v.omega_invi[2]];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_roundtrip() {
        let p = GpuSpherePosCell {
            cell: [0, 0, 0, GpuSpherePosCell::pack_meta(513, true)],
            offset_r: [0.0; 4],
        };
        assert_eq!(p.mat_id(), 513);
        assert!(p.active());

        let q = GpuSpherePosCell {
            cell: [0, 0, 0, GpuSpherePosCell::pack_meta(7, false)],
            offset_r: [0.0; 4],
        };
        assert_eq!(q.mat_id(), 7);
        assert!(!q.active());
    }

    #[test]
    fn pod_cast_sizes() {
        let v = vec![GpuPairState::default(); 3];
        assert_eq!(bytemuck::cast_slice::<_, u8>(&v).len(), 96);
    }
}
