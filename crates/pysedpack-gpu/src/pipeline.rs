//! GPU compute pipelines and the batched DEM stepping engine (Phase 1).
//!
//! All seven WGSL entry points share a single bind group (group 0, bindings
//! 0..=10). Pair-history state (`xi_t`, `plastic_state`) never leaves the GPU:
//! when the CPU/Rayon broadphase produces a new contact topology, the live
//! pair buffer is ping-ponged into `old_pairs` and the `remap` pass carries
//! the history forward into the freshly uploaded `pairs` buffer.

use std::borrow::Cow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use bytemuck::Pod;
use wgpu::util::DeviceExt;

use crate::buffers::{
    GpuCsrEntry, GpuMaterial, GpuPairScratch, GpuPairState, GpuReduceOut, GpuSimParams,
    GpuSphereForce, GpuSpherePosCell, GpuSphereVel,
};

/// Must match `@workgroup_size(64)` in `shaders.wgsl`.
pub const WORKGROUP_SIZE: u32 = 64;
/// Lower bound for adaptive batching.
pub const MIN_BATCH_STEPS: u32 = 16;
/// Upper bound for adaptive batching (keeps single submissions short enough
/// to stay clear of the Windows TDR watchdog).
pub const MAX_BATCH_STEPS: u32 = 64;
/// Starting batch size before any timing feedback is available.
pub const DEFAULT_BATCH_STEPS: u32 = 32;
/// Storage buffers bound per compute stage (bindings 1..=10).
pub const REQUIRED_STORAGE_BUFFERS: u32 = 12;
/// Wall-clock budget for one submitted batch.
const TARGET_SUBMIT_TIME: Duration = Duration::from_millis(25);

/// WGSL entry points, in the order they are created.
pub const ENTRY_POINTS: [&str; 8] = [
    "remap",
    "predict",
    "sphere_update",
    "contact",
    "gather",
    "correct",
    "reduce",
    "bond_forces",
];

#[inline]
fn workgroups(n: u32) -> u32 {
    n.div_ceil(WORKGROUP_SIZE)
}

#[inline]
fn byte_len<T>(n: usize) -> u64 {
    (n.max(1) * std::mem::size_of::<T>()) as u64
}

/// Create a buffer initialised from `data`. Empty slices are padded with one
/// zeroed element because wgpu forbids zero-sized bindings.
fn init_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let padded;
    let slice: &[T] = if data.is_empty() {
        padded = [T::zeroed()];
        &padded
    } else {
        data
    };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(slice),
        usage,
    })
}

/// Create a zero-initialised buffer holding `n` elements of `T` (min 1).
fn zeroed_buffer<T>(
    device: &wgpu::Device,
    label: &str,
    n: usize,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: byte_len::<T>(n),
        usage,
        mapped_at_creation: false,
    })
}

fn create_staging(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
    let size = size.max(4).div_ceil(wgpu::COPY_BUFFER_ALIGNMENT) * wgpu::COPY_BUFFER_ALIGNMENT;
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pysedpack.staging"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Buffers in binding order 0..=10.
fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    buffers: [&wgpu::Buffer; 11],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
        .iter()
        .enumerate()
        .map(|(i, buf)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: buf.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("pysedpack.bind_group0"),
        layout,
        entries: &entries,
    })
}

/// Copy `count` elements of `T` from `src` into host memory via `staging`
/// (grown on demand).
fn read_back<T: Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    staging: &mut wgpu::Buffer,
    src: &wgpu::Buffer,
    count: usize,
) -> Result<Vec<T>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = (count * std::mem::size_of::<T>()) as u64;
    if bytes % wgpu::COPY_BUFFER_ALIGNMENT != 0 {
        return Err(format!(
            "readback size {bytes} B is not a multiple of {} B",
            wgpu::COPY_BUFFER_ALIGNMENT
        ));
    }
    if bytes > src.size() {
        return Err(format!(
            "readback of {bytes} B exceeds source buffer size {} B",
            src.size()
        ));
    }
    if staging.size() < bytes {
        *staging = create_staging(device, bytes);
    }

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pysedpack.readback"),
    });
    encoder.copy_buffer_to_buffer(src, 0, staging, 0, bytes);
    queue.submit(Some(encoder.finish()));

    let slice = staging.slice(0..bytes);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|e| format!("readback channel closed: {e}"))?
        .map_err(|e| format!("buffer map failed: {e}"))?;

    let mut out = vec![T::zeroed(); count];
    {
        let data = slice.get_mapped_range();
        bytemuck::cast_slice_mut::<T, u8>(&mut out).copy_from_slice(&data[..bytes as usize]);
    }
    staging.unmap();
    Ok(out)
}

/// The seven compute pipelines plus the shared bind group layout.
pub struct GpuPipelines {
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub bond_bind_group_layout: wgpu::BindGroupLayout,
    pub remap: wgpu::ComputePipeline,
    pub predict: wgpu::ComputePipeline,
    pub sphere_update: wgpu::ComputePipeline,
    pub contact: wgpu::ComputePipeline,
    pub gather: wgpu::ComputePipeline,
    pub correct: wgpu::ComputePipeline,
    pub reduce: wgpu::ComputePipeline,
    pub bond_forces: wgpu::ComputePipeline,
}

impl GpuPipelines {
    /// Compile `shaders.wgsl` and build all pipelines. Shader or layout
    /// validation failures are returned as `Err` instead of panicking.
    pub fn new(device: &wgpu::Device) -> Result<Self, String> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pysedpack.shaders"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(crate::WGSL_SOURCE)),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pysedpack.bgl0"),
            entries: &[
                uniform_entry(0),         // params
                storage_entry(1, false),  // pos_cell
                storage_entry(2, false),  // vel
                storage_entry(3, false),  // forces
                storage_entry(4, true),   // materials
                storage_entry(5, true),   // old_pairs
                storage_entry(6, false),  // pairs
                storage_entry(7, false),  // pair_scratch
                storage_entry(8, true),   // csr_offsets
                storage_entry(9, true),   // csr_entries
                storage_entry(10, false), // reduce_out
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pysedpack.pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let make = |entry: &'static str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let remap = make("remap");
        let predict = make("predict");
        let sphere_update = make("sphere_update");
        let contact = make("contact");
        let gather = make("gather");
        let correct = make("correct");
        let reduce = make("reduce");

        let bond_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pysedpack.bond_bind_group_layout"),
            entries: &[
                storage_entry(0, false),
                storage_entry(1, false),
            ],
        });
        let bond_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pysedpack.bond_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout, &bond_bind_group_layout],
            push_constant_ranges: &[],
        });
        let bond_forces = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bond_forces"),
            layout: Some(&bond_pipeline_layout),
            module: &shader,
            entry_point: Some("bond_forces"),
            compilation_options: Default::default(),
            cache: None,
        });

        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("failed to build GPU pipelines: {err}"));
        }

        Ok(Self {
            bind_group_layout,
            bond_bind_group_layout,
            remap,
            predict,
            sphere_update,
            contact,
            gather,
            correct,
            reduce,
            bond_forces,
        })
    }
}

/// Owns the wgpu device and every simulation buffer.
pub struct GpuEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: GpuPipelines,
    adapter_info: wgpu::AdapterInfo,

    params_buf: wgpu::Buffer,
    pos_buf: wgpu::Buffer,
    vel_buf: wgpu::Buffer,
    force_buf: wgpu::Buffer,
    material_buf: wgpu::Buffer,

    /// Ping-pong pair buffers: `old_pairs` holds the previous topology (read
    /// by `remap`), `pairs` holds the live topology.
    old_pairs: wgpu::Buffer,
    pairs: wgpu::Buffer,
    pair_scratch: wgpu::Buffer,

    csr_offsets: wgpu::Buffer,
    csr_entries: wgpu::Buffer,

    reduce_out: wgpu::Buffer,
    staging: wgpu::Buffer,

    bind_group: wgpu::BindGroup,

    n_spheres: u32,
    n_materials: u32,
    n_pairs: u32,
    n_old_pairs: u32,
    n_reduce_slots: u32,
    max_workgroups: u32,

    /// Adaptive steps per submission, always within
    /// `MIN_BATCH_STEPS..=MAX_BATCH_STEPS`.
    batch_steps: u32,
    last_params: GpuSimParams,
    platen_z_f64: f64,
}

impl GpuEngine {
    /// Create the engine on a hardware GPU. Returns `Err` (never panics) when
    /// no suitable adapter exists, the adapter is a software/CPU device, the
    /// device lacks the required limits, or shader compilation fails.
    pub fn try_new(
        params: &GpuSimParams,
        pos: &[GpuSpherePosCell],
        vel: &[GpuSphereVel],
        mats: &[GpuMaterial],
    ) -> Result<Self, String> {
        match catch_unwind(AssertUnwindSafe(|| Self::try_new_inner(params, pos, vel, mats))) {
            Ok(res) => res,
            Err(panic) => {
                let msg = panic
                    .downcast_ref::<&str>()
                    .map(|s| (*s).to_string())
                    .or_else(|| panic.downcast_ref::<String>().cloned())
                    .unwrap_or_else(|| "unknown panic".to_string());
                Err(format!("GPU initialisation panicked: {msg}"))
            }
        }
    }

    fn try_new_inner(
        params: &GpuSimParams,
        pos: &[GpuSpherePosCell],
        vel: &[GpuSphereVel],
        mats: &[GpuMaterial],
    ) -> Result<Self, String> {
        if pos.len() != vel.len() {
            return Err(format!(
                "pos/vel length mismatch: {} vs {}",
                pos.len(),
                vel.len()
            ));
        }
        let n_spheres =
            u32::try_from(pos.len()).map_err(|_| "sphere count exceeds u32".to_string())?;
        let n_materials =
            u32::try_from(mats.len()).map_err(|_| "material count exceeds u32".to_string())?;

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .ok_or_else(|| "no wgpu adapter available".to_string())?;

        let adapter_info = adapter.get_info();
        if adapter_info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!(
                "adapter '{}' is a CPU/software device; refusing GPU backend",
                adapter_info.name
            ));
        }

        let adapter_limits = adapter.limits();
        if adapter_limits.max_storage_buffers_per_shader_stage < REQUIRED_STORAGE_BUFFERS {
            return Err(format!(
                "adapter '{}' supports only {} storage buffers per stage (need {})",
                adapter_info.name,
                adapter_limits.max_storage_buffers_per_shader_stage,
                REQUIRED_STORAGE_BUFFERS
            ));
        }

        // `Limits::default()` caps storage buffers per stage at 8, but the
        // shared bind group uses 10, so request the adapter's own limits.
        let device_desc = wgpu::DeviceDescriptor {
            label: Some("pysedpack.device"),
            required_limits: adapter_limits,
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&device_desc, None))
            .map_err(|e| format!("request_device failed: {e}"))?;

        device.on_uncaptured_error(Box::new(|e| {
            eprintln!("[pysedpack-gpu] uncaptured wgpu error: {e}");
        }));

        let max_workgroups = device.limits().max_compute_workgroups_per_dimension;
        if workgroups(n_spheres) > max_workgroups {
            return Err(format!(
                "{n_spheres} spheres exceed the 1-D dispatch limit ({} workgroups)",
                max_workgroups
            ));
        }

        let pipelines = GpuPipelines::new(&device)?;

        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);

        use wgpu::BufferUsages as U;
        let rw = U::STORAGE | U::COPY_SRC | U::COPY_DST;

        let params_buf = init_buffer(
            &device,
            "pysedpack.params",
            std::slice::from_ref(params),
            U::UNIFORM | U::COPY_DST,
        );
        let pos_buf = init_buffer(&device, "pysedpack.pos_cell", pos, rw);
        let vel_buf = init_buffer(&device, "pysedpack.vel", vel, rw);
        let force_buf = zeroed_buffer::<GpuSphereForce>(
            &device,
            "pysedpack.forces",
            pos.len(),
            rw,
        );
        let material_buf = init_buffer(&device, "pysedpack.materials", mats, U::STORAGE | U::COPY_DST);

        let old_pairs = zeroed_buffer::<GpuPairState>(&device, "pysedpack.old_pairs", 0, rw);
        let pairs = zeroed_buffer::<GpuPairState>(&device, "pysedpack.pairs", 0, rw);
        let pair_scratch =
            zeroed_buffer::<GpuPairScratch>(&device, "pysedpack.pair_scratch", 0, rw);

        let zero_offsets = vec![0u32; pos.len() + 1];
        let csr_offsets = init_buffer(
            &device,
            "pysedpack.csr_offsets",
            &zero_offsets,
            U::STORAGE | U::COPY_DST,
        );
        let csr_entries =
            zeroed_buffer::<GpuCsrEntry>(&device, "pysedpack.csr_entries", 0, U::STORAGE | U::COPY_DST);

        let n_reduce_slots = workgroups(n_spheres).max(1);
        let reduce_out = zeroed_buffer::<GpuReduceOut>(
            &device,
            "pysedpack.reduce_out",
            n_reduce_slots as usize,
            rw,
        );

        let staging_size = byte_len::<GpuSpherePosCell>(pos.len())
            .max(byte_len::<GpuSphereVel>(vel.len()))
            .max(byte_len::<GpuSphereForce>(pos.len()))
            .max(byte_len::<GpuReduceOut>(n_reduce_slots as usize));
        let staging = create_staging(&device, staging_size);

        let bind_group = create_bind_group(
            &device,
            &pipelines.bind_group_layout,
            [
                &params_buf,
                &pos_buf,
                &vel_buf,
                &force_buf,
                &material_buf,
                &old_pairs,
                &pairs,
                &pair_scratch,
                &csr_offsets,
                &csr_entries,
                &reduce_out,
            ],
        );

        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("GPU buffer validation failed: {err}"));
        }
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            return Err(format!("GPU out of memory: {err}"));
        }

        Ok(Self {
            device,
            queue,
            pipelines,
            adapter_info,
            params_buf,
            pos_buf,
            vel_buf,
            force_buf,
            material_buf,
            old_pairs,
            pairs,
            pair_scratch,
            csr_offsets,
            csr_entries,
            reduce_out,
            staging,
            bind_group,
            n_spheres,
            n_materials,
            n_pairs: 0,
            n_old_pairs: 0,
            n_reduce_slots,
            max_workgroups,
            batch_steps: DEFAULT_BATCH_STEPS,
            last_params: *params,
            platen_z_f64: f64::from(params.box_dims[3]),
        })
    }

    // ----------------------------------------------------------------- info

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn pipelines(&self) -> &GpuPipelines {
        &self.pipelines
    }

    pub fn n_spheres(&self) -> u32 {
        self.n_spheres
    }

    pub fn n_materials(&self) -> u32 {
        self.n_materials
    }

    pub fn n_pairs(&self) -> u32 {
        self.n_pairs
    }

    pub fn n_old_pairs(&self) -> u32 {
        self.n_old_pairs
    }

    pub fn batch_steps(&self) -> u32 {
        self.batch_steps
    }

    /// Override the adaptive batch size (clamped to `16..=64`).
    pub fn set_batch_steps(&mut self, steps: u32) {
        self.batch_steps = steps.clamp(MIN_BATCH_STEPS, MAX_BATCH_STEPS);
    }

    // -------------------------------------------------------------- uploads

    /// Overwrite the uniform parameter block.
    pub fn update_params(&mut self, params: &GpuSimParams) {
        self.last_params = *params;
        self.queue
            .write_buffer(&self.params_buf, 0, bytemuck::bytes_of(params));
    }

    /// Overwrite sphere positions and velocities (counts must match).
    pub fn upload_state(
        &mut self,
        pos: &[GpuSpherePosCell],
        vel: &[GpuSphereVel],
    ) -> Result<(), String> {
        let n = self.n_spheres as usize;
        if pos.len() != n || vel.len() != n {
            return Err(format!(
                "upload_state expects {n} spheres, got pos={} vel={}",
                pos.len(),
                vel.len()
            ));
        }
        if n > 0 {
            self.queue
                .write_buffer(&self.pos_buf, 0, bytemuck::cast_slice(pos));
            self.queue
                .write_buffer(&self.vel_buf, 0, bytemuck::cast_slice(vel));
        }
        Ok(())
    }

    /// Install a new contact topology from the CPU/Rayon broadphase and run
    /// the GPU `remap` pass.
    ///
    /// The live `pairs` buffer becomes `old_pairs` (ping-pong), `new_pairs` is
    /// uploaded as the new live buffer, and `remap` copies `xi_t` and
    /// `plastic_state` from matching old pairs, so tangential and plastic
    /// history never round-trips through the host. `params` must carry the
    /// new pair counts the shader reads.
    pub fn upload_topology_and_remap(
        &mut self,
        params: &GpuSimParams,
        new_pairs: &[GpuPairState],
        csr_offsets: &[u32],
        csr_entries: &[GpuCsrEntry],
    ) -> Result<(), String> {
        let expected_offsets = self.n_spheres as usize + 1;
        if csr_offsets.len() != expected_offsets {
            return Err(format!(
                "csr_offsets must have {expected_offsets} entries, got {}",
                csr_offsets.len()
            ));
        }
        if let Some(&last) = csr_offsets.last() {
            if last as usize > csr_entries.len() {
                return Err(format!(
                    "csr_offsets ends at {last} but only {} csr_entries were provided",
                    csr_entries.len()
                ));
            }
        }
        let n_new =
            u32::try_from(new_pairs.len()).map_err(|_| "pair count exceeds u32".to_string())?;
        if workgroups(n_new) > self.max_workgroups {
            return Err(format!(
                "{n_new} pairs exceed the 1-D dispatch limit ({} workgroups)",
                self.max_workgroups
            ));
        }

        use wgpu::BufferUsages as U;
        let rw = U::STORAGE | U::COPY_SRC | U::COPY_DST;

        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let new_pairs_buf = init_buffer(&self.device, "pysedpack.pairs", new_pairs, rw);
        let new_scratch = zeroed_buffer::<GpuPairScratch>(
            &self.device,
            "pysedpack.pair_scratch",
            new_pairs.len(),
            rw,
        );
        let new_offsets = init_buffer(
            &self.device,
            "pysedpack.csr_offsets",
            csr_offsets,
            U::STORAGE | U::COPY_DST,
        );
        let new_entries = init_buffer(
            &self.device,
            "pysedpack.csr_entries",
            csr_entries,
            U::STORAGE | U::COPY_DST,
        );
        if let Some(err) = pollster::block_on(self.device.pop_error_scope()) {
            return Err(format!("GPU out of memory while uploading topology: {err}"));
        }

        // Ping-pong: the previous live pair buffer becomes the remap source.
        let previous_live = std::mem::replace(&mut self.pairs, new_pairs_buf);
        self.old_pairs = previous_live;
        self.n_old_pairs = self.n_pairs;
        self.n_pairs = n_new;

        self.pair_scratch = new_scratch;
        self.csr_offsets = new_offsets;
        self.csr_entries = new_entries;

        // The remap shader binary-searches old_pairs over [0, n_old_pairs).
        let mut p = *params;
        p.n_pairs = n_new;
        p.n_old_pairs = self.n_old_pairs;
        self.update_params(&p);
        self.rebuild_bind_group();

        if n_new > 0 {
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pysedpack.remap"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pysedpack.remap"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.set_pipeline(&self.pipelines.remap);
                pass.dispatch_workgroups(workgroups(n_new), 1, 1);
            }
            self.queue.submit(Some(encoder.finish()));
        }
        Ok(())
    }

    fn rebuild_bind_group(&mut self) {
        let bg = create_bind_group(
            &self.device,
            &self.pipelines.bind_group_layout,
            [
                &self.params_buf,
                &self.pos_buf,
                &self.vel_buf,
                &self.force_buf,
                &self.material_buf,
                &self.old_pairs,
                &self.pairs,
                &self.pair_scratch,
                &self.csr_offsets,
                &self.csr_entries,
                &self.reduce_out,
            ],
        );
        self.bind_group = bg;
    }

    // ------------------------------------------------------------- stepping

    /// Advance `steps` timesteps. Each step dispatches
    /// `predict -> sphere_update -> contact -> gather -> correct`. Steps are
    /// submitted in chunks of `batch_steps`, which adapts to measured GPU time
    /// to keep every submission short (Windows TDR safety). A final `reduce`
    /// pass refreshes `reduce_out`.
    pub fn step_batch(&mut self, steps: u32) {
        let pv = if self.last_params.flags[1] == 1 {
            f64::from(self.last_params.platen_vel[1])
        } else {
            f64::from(self.last_params.platen_vel[2])
        };
        let platen_moving = self.last_params.flags[2] == 1 && pv.abs() > 0.0;
        let mut remaining = steps;
        while remaining > 0 {
            let chunk = if platen_moving { 1 } else { remaining.min(self.batch_steps) };
            if platen_moving {
                self.platen_z_f64 = (self.platen_z_f64 + pv * f64::from(self.last_params.dt)).max(0.0);
                self.last_params.box_dims[3] = self.platen_z_f64 as f32;
                self.queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&self.last_params));
            }
            let t0 = Instant::now();

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pysedpack.step_batch"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pysedpack.step_batch"),
                    timestamp_writes: None,
                });
                pass.set_bind_group(0, &self.bind_group, &[]);
                let sphere_wg = workgroups(self.n_spheres);
                let pair_wg = workgroups(self.n_pairs);
                for _ in 0..chunk {
                    if sphere_wg > 0 {
                        pass.set_pipeline(&self.pipelines.predict);
                        pass.dispatch_workgroups(sphere_wg, 1, 1);
                        pass.set_pipeline(&self.pipelines.sphere_update);
                        pass.dispatch_workgroups(sphere_wg, 1, 1);
                    }
                    if pair_wg > 0 {
                        pass.set_pipeline(&self.pipelines.contact);
                        pass.dispatch_workgroups(pair_wg, 1, 1);
                    }
                    if sphere_wg > 0 {
                        pass.set_pipeline(&self.pipelines.gather);
                        pass.dispatch_workgroups(sphere_wg, 1, 1);
                        pass.set_pipeline(&self.pipelines.correct);
                        pass.dispatch_workgroups(sphere_wg, 1, 1);
                    }
                }
            }
            self.queue.submit(Some(encoder.finish()));
            let _ = self.device.poll(wgpu::Maintain::Wait);

            self.adapt_batch(chunk, t0.elapsed());
            remaining -= chunk;
        }

        self.run_reduce();
    }

    fn run_reduce(&mut self) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pysedpack.reduce"),
            });
        encoder.clear_buffer(&self.reduce_out, 0, None);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pysedpack.reduce"),
                timestamp_writes: None,
            });
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.set_pipeline(&self.pipelines.reduce);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));
        let _ = self.device.poll(wgpu::Maintain::Wait);
    }

    /// Resize `batch_steps` toward `TARGET_SUBMIT_TIME` per submission.
    /// Only full chunks count, so a short final chunk doesn't skew the estimate.
    fn adapt_batch(&mut self, chunk: u32, elapsed: Duration) {
        if chunk == 0 || chunk != self.batch_steps {
            return;
        }
        let per_step = elapsed.as_secs_f64() / f64::from(chunk);
        if per_step <= 0.0 {
            self.batch_steps = MAX_BATCH_STEPS;
            return;
        }
        let target_steps = (TARGET_SUBMIT_TIME.as_secs_f64() / per_step).round() as u32;
        self.batch_steps = target_steps.clamp(MIN_BATCH_STEPS, MAX_BATCH_STEPS);
    }

    /// Read back sphere positions and velocities from the GPU into host memory.
    pub fn download_state(&mut self) -> Result<(Vec<GpuSpherePosCell>, Vec<GpuSphereVel>), String> {
        let n = self.n_spheres as usize;
        let pos = read_back::<GpuSpherePosCell>(
            &self.device,
            &self.queue,
            &mut self.staging,
            &self.pos_buf,
            n,
        )?;
        let vel = read_back::<GpuSphereVel>(
            &self.device,
            &self.queue,
            &mut self.staging,
            &self.vel_buf,
            n,
        )?;
        Ok((pos, vel))
    }

    /// Read back per-pair contact scratch (force on i, torques) after a batch.
    pub fn download_pair_scratch(&mut self) -> Result<Vec<crate::buffers::GpuPairScratch>, String> {
        let n = self.n_pairs as usize;
        read_back::<crate::buffers::GpuPairScratch>(
            &self.device,
            &self.queue,
            &mut self.staging,
            &self.pair_scratch,
            n,
        )
    }

    /// Overwrite the material table (same count as at creation).
    pub fn upload_materials(&mut self, mats: &[crate::buffers::GpuMaterial]) -> Result<(), String> {
        if mats.len() != self.n_materials() as usize {
            return Err(format!(
                "upload_materials expects {} materials, got {}",
                self.n_materials(),
                mats.len()
            ));
        }
        if !mats.is_empty() {
            self.queue
                .write_buffer(&self.material_buf, 0, bytemuck::cast_slice(mats));
        }
        Ok(())
    }

    /// Read back the latest reduction summary from the GPU.
    pub fn read_reduce(&mut self) -> Result<GpuReduceOut, String> {
        let slots = (self.n_reduce_slots as usize).max(1);
        let vals = read_back::<GpuReduceOut>(
            &self.device,
            &self.queue,
            &mut self.staging,
            &self.reduce_out,
            slots,
        )?;
        Ok(vals.into_iter().next().unwrap_or_default())
    }

    /// Current GPU platen height (dimensionless, f32).
    pub fn platen_z(&self) -> f32 {
        self.platen_z_f64 as f32
    }

    /// Current GPU platen height in f64 (avoids f32 ULP stalling under quasi-static steps).
    pub fn platen_z_f64(&self) -> f64 {
        self.platen_z_f64
    }

    /// Set the f64 platen height tracked by the GPU engine.
    pub fn set_platen_z_f64(&mut self, z: f64) {
        self.platen_z_f64 = z.max(0.0);
        self.last_params.box_dims[3] = self.platen_z_f64 as f32;
    }

    /// Zero force_buf on GPU so Velocity-Verlet never kicks with stale forces after CPU edits.
    pub fn clear_forces(&mut self) {
        let zeros = vec![GpuSphereForce::default(); (self.n_spheres as usize).max(1)];
        self.queue.write_buffer(&self.force_buf, 0, bytemuck::cast_slice(&zeros));
    }
}
