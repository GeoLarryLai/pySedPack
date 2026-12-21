//! pysedpack-gpu: wgpu compute backend for the pySedPack DEM solver.
//!
//! The GPU path is f32-only and sphere-only. `should_use_gpu` sends anything
//! else (f64 precision, polyhedra, small systems, no hardware adapter) to the
//! CPU solver.

pub mod buffers;
pub mod pipeline;
pub mod twins;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::OnceLock;

pub use pipeline::{GpuEngine, GpuPipelines};

/// All compute kernels; entry points are listed in `pipeline::ENTRY_POINTS`.
pub const WGSL_SOURCE: &str = include_str!("shaders.wgsl");

/// Smallest sphere count for which `BackendChoice::Auto` picks the GPU.
pub const AUTO_GPU_MIN_SPHERES: usize = 2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    Auto,
    Gpu,
    Cpu,
}

#[derive(Clone, Debug)]
pub struct GpuAdapterInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub is_hardware: bool,
}

fn adapter_is_usable(adapter: &wgpu::Adapter) -> bool {
    let info = adapter.get_info();
    info.device_type != wgpu::DeviceType::Cpu
        && adapter.limits().max_storage_buffers_per_shader_stage
            >= pipeline::REQUIRED_STORAGE_BUFFERS
}

fn to_info(info: wgpu::AdapterInfo) -> GpuAdapterInfo {
    GpuAdapterInfo {
        name: info.name,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        is_hardware: info.device_type != wgpu::DeviceType::Cpu,
    }
}

fn probe_uncached() -> Option<GpuAdapterInfo> {
    let found = catch_unwind(AssertUnwindSafe(|| {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());

        let preferred = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }));
        if let Some(adapter) = preferred {
            if adapter_is_usable(&adapter) {
                return Some(adapter.get_info());
            }
        }

        // The preferred adapter was missing or software-only (e.g. llvmpipe),
        // so look for any other usable hardware adapter.
        #[cfg(not(target_arch = "wasm32"))]
        {
            instance
                .enumerate_adapters(wgpu::Backends::all())
                .into_iter()
                .find(adapter_is_usable)
                .map(|a| a.get_info())
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }));

    // A panic inside wgpu (e.g. a broken Vulkan loader on headless Linux)
    // counts as "no GPU".
    found.ok().flatten().map(to_info)
}

/// Probe for a hardware GPU adapter. CPU/software adapters are rejected.
/// Returns `None` on headless machines with no Vulkan ICD instead of
/// panicking. The result is cached for the life of the process.
pub fn probe_gpu_adapter() -> Option<GpuAdapterInfo> {
    static CACHE: OnceLock<Option<GpuAdapterInfo>> = OnceLock::new();
    CACHE.get_or_init(probe_uncached).clone()
}

/// Decide whether to run on the GPU backend.
///
/// - `Cpu`: never.
/// - `Gpu`: when the run is f32, sphere-only, and a hardware adapter exists.
///   Otherwise the caller must fall back to CPU.
/// - `Auto`: as `Gpu`, and also requires `n_spheres >= 2000`.
pub fn should_use_gpu(
    choice: BackendChoice,
    n_spheres: usize,
    precision_f64: bool,
    has_polyhedra: bool,
) -> bool {
    match choice {
        BackendChoice::Cpu => false,
        BackendChoice::Gpu => !precision_f64 && !has_polyhedra && probe_gpu_adapter().is_some(),
        BackendChoice::Auto => {
            !precision_f64
                && !has_polyhedra
                && n_spheres >= AUTO_GPU_MIN_SPHERES
                && probe_gpu_adapter().is_some()
        }
    }
}

/// Parse and fully validate `shaders.wgsl` with naga (no GPU needed). Also
/// checks that every expected compute entry point exists with
/// `@workgroup_size(64)`.
pub fn validate_wgsl_with_naga() -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(WGSL_SOURCE)
        .map_err(|e| format!("WGSL parse error:\n{}", e.emit_to_string(WGSL_SOURCE)))?;

    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("WGSL validation error: {e:?}"))?;

    for name in pipeline::ENTRY_POINTS {
        let ep = module
            .entry_points
            .iter()
            .find(|ep| ep.name == name)
            .ok_or_else(|| format!("missing entry point `{name}`"))?;
        if ep.stage != naga::ShaderStage::Compute {
            return Err(format!("entry point `{name}` is not a compute shader"));
        }
        if ep.workgroup_size != [pipeline::WORKGROUP_SIZE, 1, 1] {
            return Err(format!(
                "entry point `{name}` has workgroup_size {:?}, expected [{}, 1, 1]",
                ep.workgroup_size,
                pipeline::WORKGROUP_SIZE
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffers::{GpuMaterial, GpuSimParams, GpuSpherePosCell, GpuSphereVel};
    use bytemuck::Zeroable;

    #[test]
    fn wgsl_validates_with_naga() {
        validate_wgsl_with_naga().unwrap();
    }

    #[test]
    fn cpu_choice_never_uses_gpu() {
        assert!(!should_use_gpu(BackendChoice::Cpu, 1_000_000, false, false));
        assert!(!should_use_gpu(BackendChoice::Cpu, 0, false, false));
    }

    #[test]
    fn auto_rejects_f64_precision() {
        assert!(!should_use_gpu(BackendChoice::Auto, 100_000, true, false));
    }

    #[test]
    fn auto_rejects_polyhedra() {
        assert!(!should_use_gpu(BackendChoice::Auto, 100_000, false, true));
    }

    #[test]
    fn auto_rejects_small_systems() {
        assert!(!should_use_gpu(
            BackendChoice::Auto,
            AUTO_GPU_MIN_SPHERES - 1,
            false,
            false
        ));
        assert!(!should_use_gpu(BackendChoice::Auto, 0, false, false));
    }

    #[test]
    fn auto_large_f32_spheres_follows_probe() {
        let has_gpu = probe_gpu_adapter().is_some();
        assert_eq!(
            should_use_gpu(BackendChoice::Auto, AUTO_GPU_MIN_SPHERES, false, false),
            has_gpu
        );
        assert_eq!(
            should_use_gpu(BackendChoice::Auto, 50_000, false, false),
            has_gpu
        );
    }

    #[test]
    fn forced_gpu_still_rejects_unsupported_features() {
        assert!(!should_use_gpu(BackendChoice::Gpu, 100_000, true, false));
        assert!(!should_use_gpu(BackendChoice::Gpu, 100_000, false, true));
        assert_eq!(
            should_use_gpu(BackendChoice::Gpu, 10, false, false),
            probe_gpu_adapter().is_some()
        );
    }

    #[test]
    fn probe_never_reports_software_adapter() {
        if let Some(info) = probe_gpu_adapter() {
            assert!(info.is_hardware);
            assert_ne!(info.device_type, format!("{:?}", wgpu::DeviceType::Cpu));
        }
    }

    #[test]
    fn engine_try_new_does_not_panic() {
        let params = GpuSimParams::zeroed();
        let pos = vec![GpuSpherePosCell::zeroed(); 4];
        let vel = vec![GpuSphereVel::zeroed(); 4];
        let mats = vec![GpuMaterial::zeroed(); 1];
        match GpuEngine::try_new(&params, &pos, &vel, &mats) {
            Ok(engine) => {
                assert_eq!(engine.n_spheres(), 4);
                assert!((pipeline::MIN_BATCH_STEPS..=pipeline::MAX_BATCH_STEPS)
                    .contains(&engine.batch_steps()));
            }
            Err(msg) => assert!(!msg.is_empty()),
        }
    }

    #[test]
    fn engine_rejects_mismatched_lengths() {
        let params = GpuSimParams::zeroed();
        let pos = vec![GpuSpherePosCell::zeroed(); 3];
        let vel = vec![GpuSphereVel::zeroed(); 2];
        let mats = vec![GpuMaterial::zeroed(); 1];
        assert!(GpuEngine::try_new(&params, &pos, &vel, &mats).is_err());
    }
}
