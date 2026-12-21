//! Exact-union sphere voxelizer (also valid for multi-sphere clumps).
//!
//! Grid layout: `idx = (iz * ny + iy) * nx + ix`; `1` = pore, `0` = solid.
//! A voxel is solid if its center lies inside any sphere.
//!
//! Assumed helpers: `Real::to_f64`, `World::position(i) -> [f64; 3]`.

use crate::state::Real;
use crate::state::{ContainerShape, World};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct VoxelResult {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub voxel_size: f64,
    pub origin: [f64; 3],
    /// Flat array, `idx = (iz * ny + iy) * nx + ix`; 1 = pore, 0 = solid.
    pub pore_grid: Vec<u8>,
    pub porosity: f64,
    /// Interface area (6-neighbor faces x 2/3 Crofton factor) / total volume.
    pub specific_surface_area: f64,
    pub solid_voxels: usize,
    pub pore_voxels: usize,
}

pub fn voxelize_spheres(
    positions: &[[f64; 3]],
    radii: &[f64],
    bbox_min: [f64; 3],
    bbox_max: [f64; 3],
    voxel_size: f64,
) -> Result<VoxelResult, String> {
    if positions.len() != radii.len() {
        return Err("positions and radii length mismatch".into());
    }
    if !(voxel_size.is_finite() && voxel_size > 0.0) {
        return Err("voxel_size must be positive and finite".into());
    }
    let mut dims = [0usize; 3];
    for k in 0..3 {
        let ext = bbox_max[k] - bbox_min[k];
        if !(ext.is_finite() && ext > 0.0) {
            return Err("bounding box must have positive finite extent".into());
        }
        let n = (ext / voxel_size).ceil();
        if !(n >= 1.0 && n < 1e12) {
            return Err("invalid or overflowing grid dimension".into());
        }
        dims[k] = n as usize;
    }
    let [nx, ny, nz] = dims;
    let slice = nx
        .checked_mul(ny)
        .ok_or("grid size overflow")?;
    let total = slice.checked_mul(nz).ok_or("grid size overflow")?;

    let h = voxel_size;
    let o = bbox_min;

    // Bin spheres into the z-slices they touch.
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nz];
    for (s, (p, &r)) in positions.iter().zip(radii).enumerate() {
        if !(r > 0.0) || !r.is_finite() {
            continue;
        }
        if s > u32::MAX as usize {
            return Err("too many spheres".into());
        }
        let lo = ((p[2] - r - o[2]) / h - 0.5).ceil().max(0.0);
        let hi = ((p[2] + r - o[2]) / h - 0.5).floor().min(nz as f64 - 1.0);
        if lo > hi {
            continue;
        }
        for iz in lo as usize..=hi as usize {
            bins[iz].push(s as u32);
        }
    }

    let mut grid = vec![1u8; total];
    grid.par_chunks_mut(slice)
        .zip(bins.par_iter())
        .enumerate()
        .for_each(|(iz, (plane, list))| {
            let zc = o[2] + (iz as f64 + 0.5) * h;
            for &s in list {
                let p = positions[s as usize];
                let r = radii[s as usize];
                let dz = zc - p[2];
                let rr = r * r - dz * dz;
                if rr < 0.0 {
                    continue;
                }
                let rxy = rr.sqrt();
                let ylo = ((p[1] - rxy - o[1]) / h - 0.5).ceil().max(0.0);
                let yhi = ((p[1] + rxy - o[1]) / h - 0.5).floor().min(ny as f64 - 1.0);
                if ylo > yhi {
                    continue;
                }
                for iy in ylo as usize..=yhi as usize {
                    let dy = o[1] + (iy as f64 + 0.5) * h - p[1];
                    let rem = rr - dy * dy;
                    if rem < 0.0 {
                        continue;
                    }
                    let rx = rem.sqrt();
                    let xlo = ((p[0] - rx - o[0]) / h - 0.5).ceil().max(0.0);
                    let xhi = ((p[0] + rx - o[0]) / h - 0.5).floor().min(nx as f64 - 1.0);
                    if xlo > xhi {
                        continue;
                    }
                    let row = iy * nx;
                    for ix in xlo as usize..=xhi as usize {
                        plane[row + ix] = 0;
                    }
                }
            }
        });

    let pore_voxels: usize = grid.par_iter().map(|&v| v as usize).sum();
    let solid_voxels = total - pore_voxels;

    // Count solid/pore interface faces (interior faces only).
    let g = &grid;
    let faces: usize = (0..nz)
        .into_par_iter()
        .map(|iz| {
            let mut c = 0usize;
            for iy in 0..ny {
                for ix in 0..nx {
                    let i = (iz * ny + iy) * nx + ix;
                    let v = g[i];
                    if ix + 1 < nx && g[i + 1] != v {
                        c += 1;
                    }
                    if iy + 1 < ny && g[i + nx] != v {
                        c += 1;
                    }
                    if iz + 1 < nz && g[i + slice] != v {
                        c += 1;
                    }
                }
            }
            c
        })
        .sum();

    let area = faces as f64 * h * h * (2.0 / 3.0);
    let vol = total as f64 * h * h * h;

    Ok(VoxelResult {
        nx,
        ny,
        nz,
        voxel_size,
        origin: bbox_min,
        pore_grid: grid,
        porosity: pore_voxels as f64 / total as f64,
        specific_surface_area: area / vol,
        solid_voxels,
        pore_voxels,
    })
}

fn check_not_2d<R: Real>(container: &ContainerShape<R>) -> Result<(), String> {
    if matches!(container, ContainerShape::Box { z_locked_2d: true, .. }) {
        return Err("3D voxelization is not valid for 2D z-locked mode".into());
    }
    Ok(())
}

pub fn voxelize_world<R: Real>(
    world: &World<R>,
    voxel_size: f64,
    z_bounds: Option<(f64, f64)>,
) -> Result<VoxelResult, String> {
    check_not_2d(&world.container)?;
    let (mut lo, mut hi) = match &world.container {
        ContainerShape::Box { width, depth, height, .. } => (
            [0.0, 0.0, 0.0],
            [width.to_f64(), depth.to_f64(), height.to_f64()],
        ),
        ContainerShape::Cylinder { radius, height, center_xy } => {
            let r = radius.to_f64();
            let cx = center_xy[0].to_f64();
            let cy = center_xy[1].to_f64();
            ([cx - r, cy - r, 0.0], [cx + r, cy + r, height.to_f64()])
        }
    };
    if let Some((z0, z1)) = z_bounds {
        lo[2] = z0;
        hi[2] = z1;
    }
    let mut pos = Vec::new();
    let mut rad = Vec::new();
    for i in 0..world.radius.len() {
        if world.active[i] != 0 {
            pos.push(world.position(i));
            rad.push(world.radius[i].to_f64());
        }
    }
    voxelize_spheres(&pos, &rad, lo, hi, voxel_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn single_sphere_porosity_and_sv() {
        let r = 1.0;
        let side = 4.0 * r;
        let res = voxelize_spheres(
            &[[2.0, 2.0, 2.0]],
            &[r],
            [0.0; 3],
            [side; 3],
            0.05,
        )
        .unwrap();
        let vsph = 4.0 / 3.0 * PI * r.powi(3);
        let vbox = side.powi(3);
        let phi = 1.0 - vsph / vbox;
        assert!((res.porosity - phi).abs() / phi < 0.02, "phi {}", res.porosity);
        let sv = 4.0 * PI * r * r / vbox;
        assert!(
            (res.specific_surface_area - sv).abs() / sv < 0.10,
            "sv {} vs {}",
            res.specific_surface_area,
            sv
        );
        assert_eq!(res.pore_voxels + res.solid_voxels, res.pore_grid.len());
    }

    #[test]
    fn overlapping_pair_is_true_union() {
        let h = 0.05;
        let res = voxelize_spheres(
            &[[1.8, 2.0, 2.0], [2.2, 2.0, 2.0]],
            &[1.0, 1.0],
            [0.0; 3],
            [4.0; 3],
            h,
        )
        .unwrap();
        let solid_vol = res.solid_voxels as f64 * h * h * h;
        let sum = 2.0 * 4.0 / 3.0 * PI;
        assert!(solid_vol < sum * 0.95);
        assert!(solid_vol > 4.0 / 3.0 * PI * 0.95);
    }

    #[test]
    fn rejects_2d_z_locked() {
        let c: ContainerShape<f64> = ContainerShape::Box {
            width: 1.0,
            depth: 1.0,
            height: 1.0,
            lateral: Default::default(),
            periodic_x: None,
            periodic_y: None,
            z_locked_2d: true,
        };
        assert_eq!(
            check_not_2d(&c).unwrap_err(),
            "3D voxelization is not valid for 2D z-locked mode"
        );
    }

    #[test]
    fn rejects_invalid_dims() {
        assert!(voxelize_spheres(&[], &[], [0.0; 3], [1.0; 3], 0.0).is_err());
        assert!(voxelize_spheres(&[], &[], [0.0; 3], [0.0, 1.0, 1.0], 0.1).is_err());
    }
}
