//! GPU compute backend (feature `gpu`).
//!
//! Offloads the per-frame hot path — spatial hash, force pass, integration, and the
//! brain forward/metrics/learning/mutation — to WGSL compute shaders. The CPU keeps the
//! low-frequency structural work (lifecycle, capture, experiments, data writing) and
//! syncs with the GPU only at those cadences.
//!
//! Milestones:
//!   G0 (done): device probe + context.
//!   G1 (done): spatial hash + matter-matter force pass + advance on GPU, validated
//!              against the CPU reference (`mg1_two_body_gpu_matches_cpu`,
//!              `mg1_dense_gpu_tracks_cpu`).
//!   G2 (done): full electrical force pass — motor actuation on matter, cohesion, sense
//!              perception, local magnetic B. `forcesMatter.wgsl` replaced by `forces.wgsl`
//!              (`computeForces`), validated bit-exact per mechanism + dense vs CPU.
//!   G3 (done): brainStep (forward + metrics + learning + hash-based needs mutation) on GPU.
//!              `mg3_brain_forward_bitexact` + dynamic-brain dense tracking in
//!              `mg2_dense_electrical_tracks_cpu`.
//!   G4 (done): `GpuRun` orchestrator wires `GpuSim` into `particle-brain run --gpu` with
//!              low-frequency CPU sync (drift/damage/capture/lifecycle) + readback for
//!              data/screenshot/telemetry. `mg4_gpu_run_syncs_rng_and_tracks_cpu` and
//!              `mg4_gpu_run_full_lifecycle_no_nan`.

use std::borrow::Cow;

use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayout, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingResource, Buffer, BufferBinding, BufferDescriptor,
    BufferUsages, CommandEncoder, ComputePipeline, Device, PipelineLayoutDescriptor, Queue,
    ShaderModuleDescriptor, ShaderSource, SubmissionIndex,
};

pub mod render;
#[cfg(feature = "live")]
pub mod window;

use crate::brain::{BrainLayer, FIELDS_PER_NEED, GENOME_STRIDE, NEEDS_PER_BRAIN};
use crate::config::{Config, WallMode};
use crate::experiments;
use crate::particle::Particle;
use crate::sim::Sim;

/// Number of floats per particle (the WGSL `Particle` stride) and bytes per particle.
pub const PARTICLE_STRIDE_F32: usize = 11;
const PARTICLE_BYTES: u64 = (PARTICLE_STRIDE_F32 * std::mem::size_of::<f32>()) as u64; // 44

/// Uniform block shared by every shader. Field order mirrors the WGSL `SimOptions`
/// exactly (binding is by index, so Rust names may differ). All fields are u32/f32,
/// so `#[repr(C)]` is a byte-exact match: 28 * 4 = 112 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SimOptions {
    pub sim_width: f32,
    pub sim_height: f32,
    pub grid_w: u32,
    pub grid_h: u32,
    pub cell_size: f32,
    pub num_particles: u32,
    pub num_types: u32,
    pub particle_size: f32,
    pub particle_opacity: f32,
    pub is_wall_repel: u32,
    pub is_wall_wrap: u32,
    pub force_factor: f32,
    pub friction_factor: f32,
    pub repel: f32,
    pub extended_grid_w: u32,
    pub extended_grid_h: u32,
    pub grid_offset_x: u32,
    pub grid_offset_y: u32,
    pub mirror_wrap_count: u32,
    pub cell_subdivisions: u32,
    pub matrix_stride: u32,
    /// Band width of the brain region (= num_brains + clone pool in this harness).
    pub num_urgers: u32,
    pub neuron_radius: f32,
    pub is_debug_connections: u32,
    pub num_sense_neurons: u32,
    pub sense_radius: f32,
    pub magnetic_strength: f32,
}

/// `particleAdvance` dt uniform: { deltaTime, friction } with friction precomputed on the CPU
/// as pow(1 - friction_factor, dt * 60).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DtUniform {
    pub delta_time: f32,
    pub friction: f32,
}

/// Electrical (brain/neuron/sense) options for the full force pass. Field order mirrors the
/// WGSL `ElectricalOptions` struct exactly; all u32/f32 so `#[repr(C)]` is byte-exact (52 B).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ElectricalOptions {
    pub enabled: u32,
    /// Brain band width = cfg.num_brains + cfg.num_clone_pool (used by `cat`).
    pub num_urgers: u32,
    /// Raw brain count = cfg.num_brains (used by the sense `numMatterApprox`).
    pub num_brains_raw: u32,
    pub num_neurons: u32,
    pub urge_radius: f32,
    pub neuron_radius: f32,
    pub urge_force: f32,
    pub cohesion: f32,
    pub num_sense: u32,
    pub sense_radius: f32,
    /// Sense cone half-angle in radians.
    pub sense_cone_half_angle: f32,
    pub sense_mode: u32,
    pub brain_gain: f32,
}

/// Brain-layer options for `brainStep.wgsl` (M-G3). Field order mirrors the WGSL
/// `BrainOptions` struct exactly; all u32/f32 so `#[repr(C)]` is byte-exact (56 B).
/// Written once per frame (the `frame` field advances) before submission.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BrainOpts {
    pub num_types: u32,
    /// Brain slots = cfg.num_brains + cfg.num_clone_pool.
    pub num_slots: u32,
    pub num_sense: u32,
    pub num_neurons: u32,
    /// Brain band width (num_brains + clone pool) — for `cat()`; canonical sense indices
    /// use `num_brains_raw` instead (clone pool sits at the end of the particle array).
    pub num_brain_band: u32,
    /// Raw brain count = cfg.num_brains (numMatterApprox excludes the raw count).
    pub num_brains_raw: u32,
    /// TOTAL particle count (matter + specials + clone pool) — for `numMatterApprox`.
    pub num_particles: u32,
    /// Matter-only count (`cfg.num_particles`): base of the fixed canonical special indices
    /// (sense sLocal sits at num_matter_only + brainBand + numNeurons + sLocal).
    pub num_matter_only: u32,
    pub learn_rate: f32,
    pub sim_width: f32,
    pub sim_height: f32,
    pub urge_radius: f32,
    /// cfg.seed constant — salt seed for the hash-based needs mutation.
    pub mutate_seed: u32,
    /// Current frame (low 32 bits; the CPU casts its u64 frame to u32 the same way).
    pub frame: u32,
    /// C7: 1 if a self-model disruption window is active this frame (noise into neuron_mods).
    pub disrupt: u32,
    /// C7: std-dev of the disruption noise (cfg.rnn_disruption_magnitude; static).
    /// (Rust name is snake_case; the WGSL `BrainOpts` field at this position is `disruptMag`.
    ///  Only field order + type must match for the repr(C) uniform to be byte-exact.)
    pub disrupt_mag: f32,
    /// L1: one-shot latent kick magnitude for this frame (0 = off).
    pub perturb: f32,
}


/// A live wgpu device + queue plus a human-readable adapter name (for logs/HUD).
#[derive(Clone)]
pub struct GpuContext {
    /// Kept for the live window, which needs an `Instance` to create a swapchain surface on a
    /// winit window and the `Adapter` to query surface capabilities (the device/queue above are
    /// compute-only handles).
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: Device,
    pub queue: Queue,
    pub adapter_name: String,
}

/// Create a high-performance compute device. Returns the adapter name for reporting.
pub async fn init() -> Result<GpuContext, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })
        .await
        .map_err(|e| format!("no suitable GPU adapter found (Vulkan/Metal/DX12?): {e:?}"))?;

    let info = adapter.get_info();
    let adapter_name = format!("{} ({:?})", info.name, info.backend);

    // Generous limits for large storage buffers + many workgroups (particle counts up to ~64k).
    let mut limits = wgpu::Limits::default();
    limits.max_storage_buffer_binding_size = 256 * 1024 * 1024; // 256 MiB
    limits.max_compute_workgroups_per_dimension = 65535;

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("particle-brain"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            experimental_features: Default::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
        })
        .await
        .map_err(|e| format!("failed to create device: {e:?}"))?;

    Ok(GpuContext {
        instance,
        adapter,
        device,
        queue,
        adapter_name,
    })
}

// =============================================================================
// G1 — matter-only hot path: spatial hash -> force pass -> scatter -> advance.
// All buffers are persistent; the per-frame work is one command encoder with
// ~10 dispatches. wgpu's resource tracker inserts the buffer barriers between
// consecutive compute passes automatically.
// =============================================================================

const WGSL_CLEAR_FILL: &str = include_str!("../../assets/gpu/clearFill.wgsl");
const WGSL_PREFIX_SUM: &str = include_str!("../../assets/gpu/prefixSum.wgsl");
const WGSL_SORT: &str = include_str!("../../assets/gpu/particleSort.wgsl");
const WGSL_FORCES: &str = include_str!("../../assets/gpu/forces.wgsl");
const WGSL_SCATTER: &str = include_str!("../../assets/gpu/scatter.wgsl");
const WGSL_ADVANCE: &str = include_str!("../../assets/gpu/advance.wgsl");
const WGSL_BRAIN_STEP: &str = include_str!("../../assets/gpu/brainStep.wgsl");

fn module(device: &Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(ShaderModuleDescriptor {
        label: Some(label),
        source: ShaderSource::Wgsl(Cow::Borrowed(source)),
    })
}

#[allow(dead_code)] // buffers stored for lifetime + future readback; accessed via bind groups
pub struct GpuSim {
    pub ctx: GpuContext,
    // particle arrays (N = cfg.total_particles)
    particles: Buffer,   // canonical state (scatter target, readback source)
    sorted: Buffer,       // spatially sorted snapshot (sort target, forces source)
    dest_sorted: Buffer,  // force output in sorted order
    order: Buffer,        // order[k] = canonical index of the particle at sorted slot k
    // spatial hash
    bin_size: Buffer,     // atomic cursor/counts, length area+1
    scan_a: Buffer,
    scan_b: Buffer,
    bin_offset: Buffer,   // final prefix sums (bin starts), length area+1
    // matrix (plain f32 arrays, M*M each) + uniforms
    rule_buf: Buffer,
    minr_buf: Buffer,
    maxr_buf: Buffer,
    neuron_mods_buf: Buffer,   // brain forward-pass drive per motor neuron (GPU-owned since M-G3)
    neuron_health_buf: Buffer, // per-motor health [0..1] (CPU-uploaded on change)
    // Brain-layer state (M-G3). The genome is GPU-OWNED (learning + mutation run on the
    // GPU); owners/alive/brain_idx are CPU-owned and uploaded at low frequency after
    // capture/lifecycle. need_targets is static for the life of the run.
    genome_buf: Buffer,        // f32 [slots*GENOME_STRIDE]
    need_targets_buf: Buffer,  // u32 [slots*8]
    owners_buf: Buffer,        // u32 [num_sense + num_neurons]
    alive_buf: Buffer,         // u32 [slots] (1/0)
    brain_idx_buf: Buffer,     // i32 [slots] — slot -> particle index (-1 if none)
    counts_buf: Buffer,        // u32 atomics [slots*8] — per-frame metric counters
    brain_metrics_buf: Buffer, // f32 [slots*8]
    u_sim: Buffer,
    u_dt: Buffer,
    u_elec: Buffer,            // ElectricalOptions uniform
    u_brain: Buffer,           // BrainOpts uniform (one write per frame, before submit)
    brain_opts: BrainOpts,     // static part of the per-frame BrainOpts (frame set in step)
    /// Per-frame C7 disruption flag + L1 perturb magnitude, set by `GpuRun::step_frame` before `step()`.
    disrupt_flag: u32,
    perturb_mag: f32,
    readback_staging: Buffer,
    genome_staging: Buffer,
    metrics_staging: Buffer,
    mods_staging: Buffer,
    // pipelines + bind groups
    pipe_clear: ComputePipeline,
    pipe_fill: ComputePipeline,
    pipe_prefix: ComputePipeline,
    pipe_copy: ComputePipeline,
    pipe_sort: ComputePipeline,
    pipe_forces: ComputePipeline,
    pipe_scatter: ComputePipeline,
    pipe_advance: ComputePipeline,
    // M-G3 brain passes (run at the start of every frame when num_slots > 0).
    pipe_clear_counts: ComputePipeline,
    bg_clear_counts: BindGroup,
    pipe_count_matter: ComputePipeline,
    bg_count_matter_0: BindGroup,
    bg_count_matter_1: BindGroup,
    pipe_brain_step: ComputePipeline,
    bg_brain_step_0: BindGroup,
    bg_brain_step_1: BindGroup,
    // clearBinSize/fillBinSize share three bind groups (one per WGSL group).
    bg_clear_0: BindGroup,
    bg_clear_1: BindGroup,
    bg_clear_2: BindGroup,
    /// One bind group per prefix pass. Each references the correct (source, dest, step) triple.
    bg_prefix_passes: Vec<BindGroup>,
    bg_copy_a: BindGroup,       // scanA  -> binOffset
    bg_copy_b: BindGroup,       // scanB  -> binOffset
    bg_sort: BindGroup,
    bg_sort_u: BindGroup,
    bg_forces: BindGroup,
    bg_forces_g1: BindGroup, // options
    bg_forces_g2: BindGroup, // deltaTime
    bg_forces_g3: BindGroup, // electrical
    bg_scatter: BindGroup,
    bg_advance_0: BindGroup,
    bg_advance_1: BindGroup,
    bg_advance_2: BindGroup,
    // geometry
    n: u32,
    area: u32,          // gridSize.x * gridSize.y (mode-dependent), bins count
    scan_len: u32,      // area + 1
    scan_passes: u32,   // ceil(log2(scan_len))
    num_slots: u32,     // brain slots (0 => brain passes skipped)
    /// Frame counter for the hash-based needs mutation (low 32 bits feed `BrainOpts.frame`).
    frame_counter: std::sync::atomic::AtomicU64,
}

impl GpuSim {
    /// Build all buffers/pipelines for a matter-only run. `max_matrix_radius` is the
    /// largest maxR in the interaction matrix (drives cellSize, mirroring `Sim::new`).
    pub fn new(ctx: &GpuContext, cfg: &Config, max_matrix_radius: f32) -> Result<Self, String> {
        let device = &ctx.device;

        // ---- grid geometry (must match Sim::new / spatial.rs exactly) ------------
        let sub = cfg.cell_subdivisions.max(1);
        // Effective interaction radius: like `Sim::new`, the binning cell size must cover
        // the electrical radii (urge + sense) when electrical is on, otherwise the GPU
        // scan window would be smaller than the CPU's and see a different neighbor set.
        let eff_max_radius = max_matrix_radius
            .max(cfg.urge_radius)
            .max(if cfg.electrical_enabled { cfg.sense_radius } else { 0.0 });
        let cell_size = (eff_max_radius / sub as f32).ceil().max(1.0);
        let pad_cells = if cfg.wall_mode == WallMode::None {
            (eff_max_radius / cell_size).ceil().max(1.0) as u32
        } else {
            0
        };
        let grid_w = (cfg.sim_width / cell_size).ceil().max(1.0) as u32;
        let grid_h = (cfg.sim_height / cell_size).ceil().max(1.0) as u32;
        let ext_w = grid_w + 2 * pad_cells;
        let ext_h = grid_h + 2 * pad_cells;
        let (gw, gh, area) = if cfg.wall_mode == WallMode::None {
            (ext_w, ext_h, ext_w * ext_h)
        } else {
            (grid_w, grid_h, grid_w * grid_h)
        };

        let n = cfg.total_particles();
        let scan_len = area + 1;
        let mut scan_passes = 0u32;
        let mut step: u64 = 1;
        while step < scan_len as u64 {
            step *= 2;
            scan_passes += 1;
        }

        // ---- buffers -------------------------------------------------------------
        let n_bytes = (n as u64) * PARTICLE_BYTES;
        let scan_bytes = (scan_len as u64) * 4;
        let m = crate::matrix::matrix_types(cfg.num_types);

        fn mk(device: &Device, label: &str, size: u64, usage: BufferUsages) -> Buffer {
            // COPY_DST is required by Queue::write_buffer in wgpu 29 (no longer implicit).
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: usage | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        }

        let particles = mk(device, "particles", n_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let sorted = mk(device, "sorted", n_bytes, BufferUsages::STORAGE);
        let dest_sorted = mk(device, "destSorted", n_bytes, BufferUsages::STORAGE);
        let order = mk(device, "order", (n as u64) * 4, BufferUsages::STORAGE);
        // STORAGE implies atomic accessibility in wgpu 29 (the ATOMIC flag was folded in).
        let bin_size = mk(device, "binSize", scan_bytes, BufferUsages::STORAGE);
        let scan_a = mk(device, "scanA", scan_bytes, BufferUsages::STORAGE);
        let scan_b = mk(device, "scanB", scan_bytes, BufferUsages::STORAGE);
        let bin_offset = mk(device, "binOffset", scan_bytes, BufferUsages::STORAGE);
        let mat_bytes = (m * m) as u64 * 4;
        let rule_buf = mk(device, "ruleArr", mat_bytes, BufferUsages::STORAGE);
        let minr_buf = mk(device, "minRArr", mat_bytes, BufferUsages::STORAGE);
        let maxr_buf = mk(device, "maxRArr", mat_bytes, BufferUsages::STORAGE);
        // At least one float so the buffers are bindable even when there are no neurons
        // (the shader never reads them in that case).
        let nn_bytes = (cfg.num_neurons.max(1) as u64) * 4;
        // COPY_SRC: `step()` copies it into `mods_staging` for low-frequency CPU sync.
        // Zero-initialized at creation: the GPU owns neuronMods from frame 0 (brainStep
        // overwrites only OWNED motors each frame), and the CPU keeps unowned motors at 0
        // forever — undefined buffer contents would leak garbage drives into the force pass
        // before the first capture assigns ownership.
        let zeros = vec![0u8; nn_bytes as usize];
        let neuron_mods_buf = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("neuronMods"),
            contents: &zeros,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        });
        let neuron_health_buf = mk(device, "neuronHealth", nn_bytes, BufferUsages::STORAGE);
        let u_sim = mk(device, "uSim", 128, BufferUsages::UNIFORM);
        let u_dt = mk(device, "uDt", 16, BufferUsages::UNIFORM);
        let u_elec = mk(device, "uElec", 64, BufferUsages::UNIFORM);

        // ---- brain-layer buffers (M-G3) ----------------------------------------
        let num_slots = (cfg.num_brains + cfg.num_clone_pool) as u32;
        let slots_u32_bytes = (num_slots.max(1) as u64) * 4;
        let genome_bytes = (num_slots.max(1) as u64) * GENOME_STRIDE as u64 * 4;
        let metrics_bytes = (num_slots.max(1) as u64) * NEEDS_PER_BRAIN as u64 * 4;
        let targets_bytes = (num_slots.max(1) as u64) * NEEDS_PER_BRAIN as u64 * 4;
        // COPY_SRC: these are sources for the per-frame staging copies (readback_all).
        let genome_buf = mk(device, "genome", genome_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let need_targets_buf = mk(device, "needTargets", targets_bytes, BufferUsages::STORAGE);
        let owners_buf =
            mk(device, "owners", (cfg.num_sense_neurons + cfg.num_neurons).max(1) as u64 * 4, BufferUsages::STORAGE);
        let alive_buf = mk(device, "alive", slots_u32_bytes, BufferUsages::STORAGE);
        let brain_idx_buf = mk(device, "brainIdx", slots_u32_bytes, BufferUsages::STORAGE);
        // STORAGE implies atomic accessibility in wgpu 29 (the ATOMIC flag was folded in).
        // One u32 counter per (slot, need): slots * NEEDS_PER_BRAIN entries.
        let counts_buf = mk(device, "counts", metrics_bytes, BufferUsages::STORAGE);
        let brain_metrics_buf =
            mk(device, "brainMetrics", metrics_bytes, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
        let u_brain = mk(device, "uBrain", 96, BufferUsages::UNIFORM);

        let readback_staging =
            mk(device, "readback", n_bytes, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        // Staging for brain-state readback (genome / metrics / neuronMods), copied every
        // frame so low-frequency CPU syncs can poll once and take whatever they need.
        let genome_staging = mk(device, "readbackGenome", genome_bytes, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let metrics_staging = mk(device, "readbackMetrics", metrics_bytes, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
        let mods_staging = mk(device, "readbackMods", nn_bytes, BufferUsages::MAP_READ | BufferUsages::COPY_DST);

        // ---- uniforms (static for the life of the run) ----------------------------
        let sim_opts = SimOptions {
            sim_width: cfg.sim_width,
            sim_height: cfg.sim_height,
            grid_w: gw,
            grid_h: gh,
            cell_size,
            num_particles: n,
            num_types: cfg.num_types,
            particle_size: cfg.particle_size,
            particle_opacity: 1.0,
            is_wall_repel: u32::from(cfg.wall_mode == WallMode::Repel),
            is_wall_wrap: u32::from(cfg.wall_mode == WallMode::Wrap),
            force_factor: cfg.force_factor,
            friction_factor: cfg.friction_factor,
            repel: cfg.repel,
            extended_grid_w: ext_w,
            extended_grid_h: ext_h,
            grid_offset_x: pad_cells,
            grid_offset_y: pad_cells,
            mirror_wrap_count: 0,
            cell_subdivisions: sub,
            matrix_stride: m,
            num_urgers: cfg.num_brains + cfg.num_clone_pool,
            neuron_radius: cfg.neuron_radius,
            is_debug_connections: 0,
            num_sense_neurons: cfg.num_sense_neurons,
            sense_radius: cfg.sense_radius,
            magnetic_strength: cfg.magnetic_strength,
        };
        let dt_opts = DtUniform {
            delta_time: cfg.dt,
            friction: (1.0 - cfg.friction_factor).max(0.0).powf(cfg.dt * 60.0),
        };
        // Electrical options are static for the life of the run (the brain forward pass that
        // would update neuronMods is M-G3); the test harness uploads a fixed drive/health set.
        let elec_opts = ElectricalOptions {
            enabled: u32::from(cfg.electrical_enabled),
            num_urgers: cfg.num_brains + cfg.num_clone_pool,
            num_brains_raw: cfg.num_brains,
            num_neurons: cfg.num_neurons,
            urge_radius: cfg.urge_radius,
            neuron_radius: cfg.neuron_radius,
            urge_force: cfg.urge_force,
            cohesion: cfg.cohesion,
            num_sense: cfg.num_sense_neurons,
            sense_radius: cfg.sense_radius,
            sense_cone_half_angle: cfg.sense_cone_half_angle_deg.to_radians(),
            sense_mode: cfg.sense_mode,
            brain_gain: cfg.brain_gain,
        };
        let sim_bytes = bytemuck_bytes(&sim_opts);
        let dt_bytes = bytemuck_bytes(&dt_opts);
        let elec_bytes = bytemuck_bytes(&elec_opts);
        ctx.queue.write_buffer(&u_sim, 0, &sim_bytes);
        ctx.queue.write_buffer(&u_dt, 0, &dt_bytes);
        ctx.queue.write_buffer(&u_elec, 0, &elec_bytes);

        // ---- pipelines + bind groups ---------------------------------------------
        let compute = wgpu::ShaderStages::COMPUTE;

        // clearFill WGSL uses three groups: g0 particles, g1 options, g2 binSize.
        let bgl_clear_0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("clearFill.g0"),
            entries: &[bgle(compute, 0, BgKind::StorageRO)],
        });
        let bgl_clear_1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("clearFill.g1"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let bgl_clear_2 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("clearFill.g2"),
            entries: &[bgle(compute, 0, BgKind::StorageRW)],
        });
        // clearBinSize and fillBinSize are two entry points of the same module with
        // identical bindings, so they share the layouts + bind groups.
        let clear_layouts = [Some(&bgl_clear_0), Some(&bgl_clear_1), Some(&bgl_clear_2)];
        let pipe_clear = pipeline(device, "clearFill.clear", &clear_layouts, WGSL_CLEAR_FILL, "clearBinSize")?;
        let pipe_fill = pipeline(device, "clearFill.fill", &clear_layouts, WGSL_CLEAR_FILL, "fillBinSize")?;
        let bg_clear_0 = bind_group(device, &bgl_clear_0, &[(0, &particles)])?;
        let bg_clear_1 = bind_group(device, &bgl_clear_1, &[(0, &u_sim)])?;
        let bg_clear_2 = bind_group(device, &bgl_clear_2, &[(0, &bin_size)])?;

        // Prefix-sum: one dedicated uniform buffer per pass (step values are static).
        // This avoids the wgpu ordering issue where queue.write_buffer inside an encoder
        // loop would have all writes complete before any compute pass runs.
        let bgl_prefix = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("prefixSum"),
            entries: &[
                bgle(compute, 0, BgKind::StorageRO),
                bgle(compute, 1, BgKind::StorageRW),
                bgle(compute, 2, BgKind::Uniform),
            ],
        });
        let pipe_prefix = pipeline(device, "prefixSum", &[Some(&bgl_prefix)], WGSL_PREFIX_SUM, "prefixSumStep")?;

        // Create per-pass step buffers (4 bytes each: one u32).
        // queue.write_buffer is safe here: these are one-time init writes that complete
        // before any encoder submission, so all compute passes see the correct values.
        let mut u_step_bufs: Vec<Buffer> = Vec::with_capacity(scan_passes as usize);
        for k in 0..scan_passes {
            let step_val = (1u32 << k).to_le_bytes();
            let buf = device.create_buffer(&BufferDescriptor {
                label: Some(&format!("uStep[{}]", k)),
                size: 4,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&buf, 0, &step_val);
            u_step_bufs.push(buf);
        }

        // Build one bind group per pass with the correct (source, dest, step) triple.
        let mut bg_prefix_passes: Vec<BindGroup> = Vec::with_capacity(scan_passes as usize);
        for k in 0..scan_passes {
            let (src, dst) = if k == 0 {
                (&bin_size, &scan_a)
            } else if k % 2 == 1 {
                (&scan_a, &scan_b)
            } else {
                (&scan_b, &scan_a)
            };
            let bg = bind_group(
                device,
                &bgl_prefix,
                &[(0, src), (1, dst), (2, &u_step_bufs[k as usize])],
            )?;
            bg_prefix_passes.push(bg);
        }

        let bgl_copy = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("copyOffsets"),
            entries: &[bgle(compute, 0, BgKind::StorageRO), bgle(compute, 1, BgKind::StorageRW)],
        });
        let pipe_copy = pipeline(device, "copyOffsets", &[Some(&bgl_copy)], COPY_OFFSETS_WGSL, "copyOffsets")?;
        let bg_copy_a = bind_group(device, &bgl_copy, &[(0, &scan_a), (1, &bin_offset)])?;
        let bg_copy_b = bind_group(device, &bgl_copy, &[(0, &scan_b), (1, &bin_offset)])?;

        let bgl_sort = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("particleSort"),
            entries: &[
                bgle(compute, 0, BgKind::StorageRO), // source
                bgle(compute, 1, BgKind::StorageRW), // destination
                bgle(compute, 2, BgKind::StorageRO), // binOffset
                bgle(compute, 3, BgKind::StorageRW), // binSize cursor
                bgle(compute, 4, BgKind::StorageRW), // order
            ],
        });
        let bgl_sort_u = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("particleSort.u"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let pipe_sort = pipeline(
            device,
            "particleSort",
            &[Some(&bgl_sort), Some(&bgl_sort_u)],
            WGSL_SORT,
            "sortParticles",
        )?;
        let bg_sort = bind_group(
            device,
            &bgl_sort,
            &[(0, &particles), (1, &sorted), (2, &bin_offset), (3, &bin_size), (4, &order)],
        )?;

        let bgl_forces = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("forces"),
            entries: &[
                bgle(compute, 0, BgKind::StorageRO), // particlesSource
                bgle(compute, 1, BgKind::StorageRW), // particlesDestination
                bgle(compute, 2, BgKind::StorageRO), // binOffset
                bgle(compute, 3, BgKind::StorageRO), // ruleArr
                bgle(compute, 4, BgKind::StorageRO), // minRArr
                bgle(compute, 5, BgKind::StorageRO), // maxRArr
                bgle(compute, 6, BgKind::StorageRO), // neuronMods
                bgle(compute, 7, BgKind::StorageRO), // neuronHealth
            ],
        });
        // forces WGSL: g1 = options, g2 = deltaTime, g3 = electrical (separate groups).
        let bgl_forces_g1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("forces.g1"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let bgl_forces_g2 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("forces.g2"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let bgl_forces_g3 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("forces.g3"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let pipe_forces = pipeline(
            device,
            "forces",
            &[
                Some(&bgl_forces),
                Some(&bgl_forces_g1),
                Some(&bgl_forces_g2),
                Some(&bgl_forces_g3),
            ],
            WGSL_FORCES,
            "computeForces",
        )?;
        let bg_sort_u = bind_group(device, &bgl_sort_u, &[(0, &u_sim)])?;
        let bg_forces = bind_group(
            device,
            &bgl_forces,
            &[
                (0, &sorted),
                (1, &dest_sorted),
                (2, &bin_offset),
                (3, &rule_buf),
                (4, &minr_buf),
                (5, &maxr_buf),
                (6, &neuron_mods_buf),
                (7, &neuron_health_buf),
            ],
        )?;
        let bg_forces_g1 = bind_group(device, &bgl_forces_g1, &[(0, &u_sim)])?;
        let bg_forces_g2 = bind_group(device, &bgl_forces_g2, &[(0, &u_dt)])?;
        let bg_forces_g3 = bind_group(device, &bgl_forces_g3, &[(0, &u_elec)])?;

        let bgl_scatter = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("scatter"),
            entries: &[
                bgle(compute, 0, BgKind::StorageRO), // sorted
                bgle(compute, 1, BgKind::StorageRO), // order
                bgle(compute, 2, BgKind::StorageRW), // dest
            ],
        });
        let pipe_scatter = pipeline(device, "scatter", &[Some(&bgl_scatter)], WGSL_SCATTER, "scatter")?;
        let bg_scatter = bind_group(device, &bgl_scatter, &[(0, &dest_sorted), (1, &order), (2, &particles)])?;

        // advance WGSL: g0 particles, g1 options, g2 dt.
        let bgl_advance_0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("advance.g0"),
            entries: &[bgle(compute, 0, BgKind::StorageRW)],
        });
        let bgl_advance_1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("advance.g1"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let bgl_advance_2 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("advance.g2"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let advance_layouts = [Some(&bgl_advance_0), Some(&bgl_advance_1), Some(&bgl_advance_2)];
        let pipe_advance = pipeline(device, "advance", &advance_layouts, WGSL_ADVANCE, "particleAdvance")?;
        let bg_advance_0 = bind_group(device, &bgl_advance_0, &[(0, &particles)])?;
        let bg_advance_1 = bind_group(device, &bgl_advance_1, &[(0, &u_sim)])?;
        let bg_advance_2 = bind_group(device, &bgl_advance_2, &[(0, &u_dt)])?;

        // ---- M-G3 brain passes ----------------------------------------------------
        // clearCounts: zero the per-(brain, need) atomic counters.
        let bgl_clear_counts = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("brainStep.clearCounts"),
            entries: &[bgle(compute, 0, BgKind::StorageRW)],
        });
        let pipe_clear_counts = pipeline(
            device,
            "brainStep.clearCounts",
            &[Some(&bgl_clear_counts)],
            WGSL_BRAIN_STEP,
            "clearCounts",
        )?;
        let bg_clear_counts = bind_group(device, &bgl_clear_counts, &[(0, &counts_buf)])?;

        // countMatter: g0 = particles ro, needTargets ro, brainIdx ro, alive ro, counts rw.
        let bgl_count_matter_0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("brainStep.countMatter.g0"),
            entries: &[
                bgle(compute, 0, BgKind::StorageRO), // particles
                bgle(compute, 1, BgKind::StorageRO), // needTargets (u32)
                bgle(compute, 2, BgKind::StorageRO), // brainIdx (i32)
                bgle(compute, 3, BgKind::StorageRO), // alive (u32)
                bgle(compute, 4, BgKind::StorageRW), // counts (atomic u32)
            ],
        });
        let bgl_count_matter_1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("brainStep.countMatter.g1"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let pipe_count_matter = pipeline(
            device,
            "brainStep.countMatter",
            &[Some(&bgl_count_matter_0), Some(&bgl_count_matter_1)],
            WGSL_BRAIN_STEP,
            "countMatter",
        )?;
        let bg_count_matter_0 = bind_group(
            device,
            &bgl_count_matter_0,
            &[(0, &particles), (1, &need_targets_buf), (2, &brain_idx_buf), (3, &alive_buf), (4, &counts_buf)],
        )?;
        let bg_count_matter_1 = bind_group(device, &bgl_count_matter_1, &[(0, &u_brain)])?;

        // brainStep: g0 = particles rw, genome rw, owners ro, brainIdx ro, counts ro (atomic),
        //            brainMetrics rw, neuronMods rw, alive ro ; g1 = BrainOpts uniform.
        let bgl_brain_step_0 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("brainStep.brainStep.g0"),
            entries: &[
                bgle(compute, 0, BgKind::StorageRW), // particles
                bgle(compute, 1, BgKind::StorageRW), // genome
                bgle(compute, 2, BgKind::StorageRO), // owners (u32)
                bgle(compute, 3, BgKind::StorageRO), // brainIdx (i32)
                bgle(compute, 4, BgKind::StorageRO), // counts (atomic u32)
                bgle(compute, 5, BgKind::StorageRW), // brainMetrics
                bgle(compute, 6, BgKind::StorageRW), // neuronMods
                bgle(compute, 7, BgKind::StorageRO), // alive (u32)
            ],
        });
        let bgl_brain_step_1 = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("brainStep.brainStep.g1"),
            entries: &[bgle(compute, 0, BgKind::Uniform)],
        });
        let pipe_brain_step = pipeline(
            device,
            "brainStep.brainStep",
            &[Some(&bgl_brain_step_0), Some(&bgl_brain_step_1)],
            WGSL_BRAIN_STEP,
            "brainStep",
        )?;
        let bg_brain_step_0 = bind_group(
            device,
            &bgl_brain_step_0,
            &[
                (0, &particles),
                (1, &genome_buf),
                (2, &owners_buf),
                (3, &brain_idx_buf),
                (4, &counts_buf),
                (5, &brain_metrics_buf),
                (6, &neuron_mods_buf),
                (7, &alive_buf),
            ],
        )?;
        let bg_brain_step_1 = bind_group(device, &bgl_brain_step_1, &[(0, &u_brain)])?;

        Ok(GpuSim {
            ctx: ctx.clone(),
            particles,
            sorted,
            dest_sorted,
            order,
            bin_size,
            scan_a,
            scan_b,
            bin_offset,
            rule_buf,
            minr_buf,
            maxr_buf,
            neuron_mods_buf,
            neuron_health_buf,
            genome_buf,
            need_targets_buf,
            owners_buf,
            alive_buf,
            brain_idx_buf,
            counts_buf,
            brain_metrics_buf,
            u_sim,
            u_dt,
            u_elec,
            u_brain,
            brain_opts: BrainOpts {
                num_types: cfg.num_types,
                num_slots,
                num_sense: cfg.num_sense_neurons,
                num_neurons: cfg.num_neurons,
                num_brain_band: cfg.num_brains + cfg.num_clone_pool,
                num_brains_raw: cfg.num_brains,
                num_particles: n,
                num_matter_only: cfg.num_particles,
                learn_rate: cfg.brain_learn_rate,
                sim_width: cfg.sim_width,
                sim_height: cfg.sim_height,
                urge_radius: cfg.urge_radius,
                mutate_seed: cfg.seed.unwrap_or(0x9E37_79B9) as u32, // == BrainLayer::mutate_seed
                frame: 0,
                disrupt: 0,
                disrupt_mag: cfg.rnn_disruption_magnitude,
                perturb: 0.0,
            },
            readback_staging,
            genome_staging,
            metrics_staging,
            mods_staging,
            pipe_clear,
            pipe_fill,
            pipe_prefix,
            pipe_copy,
            pipe_sort,
            pipe_forces,
            pipe_scatter,
            pipe_advance,
            bg_clear_0,
            bg_clear_1,
            bg_clear_2,
            bg_prefix_passes,
            bg_copy_a,
            bg_copy_b,
            bg_sort,
            bg_sort_u,
            bg_forces,
            bg_forces_g1,
            bg_forces_g2,
            bg_forces_g3,
            bg_scatter,
            bg_advance_0,
            bg_advance_1,
            bg_advance_2,
            pipe_clear_counts,
            bg_clear_counts,
            pipe_count_matter,
            bg_count_matter_0,
            bg_count_matter_1,
            pipe_brain_step,
            bg_brain_step_0,
            bg_brain_step_1,
            n,
            area,
            scan_len,
            scan_passes,
            num_slots,
            frame_counter: std::sync::atomic::AtomicU64::new(0),
            disrupt_flag: 0,
            perturb_mag: 0.0,
        })
    }

    /// Upload the initial canonical particle state (N * 11 f32, row-major by particle).
    pub fn upload_initial(&self, queue: &Queue, particles_flat: &[f32]) {
        let bytes = bytemuck_bytes(particles_flat);
        queue.write_buffer(&self.particles, 0, &bytes);
    }

    /// Upload the interaction matrix as plain f32 arrays (M*M each), matching
    /// `InteractionMatrix::{rule, min_r, max_r}`.
    pub fn upload_matrix(&self, queue: &Queue, rule: &[f32], min_r: &[f32], max_r: &[f32]) {
        let r = bytemuck_bytes(rule);
        let mn = bytemuck_bytes(min_r);
        let mx = bytemuck_bytes(max_r);
        queue.write_buffer(&self.rule_buf, 0, &r);
        queue.write_buffer(&self.minr_buf, 0, &mn);
        queue.write_buffer(&self.maxr_buf, 0, &mx);
    }

    /// Upload the fixed per-motor drive (`mods`) and health (`health`) arrays. Since M-G3
    /// the brain forward pass owns `neuronMods` and overwrites them every frame when brains
    /// exist, so this is kept for no-brain configs (where nothing recomputes drives) and
    /// test fixtures; the CPU reference is given the same arrays so both sides actuate
    /// identically.
    pub fn upload_neuron_state(&self, queue: &Queue, mods: &[f32], health: &[f32]) {
        if !mods.is_empty() {
            let m = bytemuck_bytes(mods);
            queue.write_buffer(&self.neuron_mods_buf, 0, &m);
        }
        self.upload_health(queue, health);
    }

    /// Upload per-motor health. Health is CPU-owned (damage experiments) and changes only
    /// when a damage starts/ends; the orchestrator uploads on change.
    pub fn upload_health(&self, queue: &Queue, health: &[f32]) {
        if !health.is_empty() {
            let h = bytemuck_bytes(health);
            queue.write_buffer(&self.neuron_health_buf, 0, &h);
        }
    }

    /// Upload the CPU-side brain state: genome + ownership + alive flags + brain particle
    /// indices. Also (re-)derives the static need-target colors from the genome.
    /// Called at init and after any capture/lifecycle event that changes these arrays.
    pub fn upload_brain_state(
        &self,
        queue: &Queue,
        genome: &[f32],
        owners: &[u32],
        alive: &[bool],
        brain_idx: &[i32],
    ) {
        let g = bytemuck_bytes(genome);
        queue.write_buffer(&self.genome_buf, 0, &g);
        // Need targets: genome[b*STRIDE + k*4] is the target color stored as u32-as-f32.
        // Target colors never change (mutation/learning/merge/jitter all preserve them),
        // so this derivation is valid for the life of the run.
        let mut targets = vec![0u32; brain_idx.len() * NEEDS_PER_BRAIN];
        for b in 0..brain_idx.len() {
            for k in 0..NEEDS_PER_BRAIN {
                targets[b * NEEDS_PER_BRAIN + k] = genome[b * GENOME_STRIDE + k * FIELDS_PER_NEED] as u32;
            }
        }
        // NOTE: pass slices (not &Vec) to bytemuck_bytes — a `&Vec<T>` sizes the struct
        // header (24 bytes), not the elements.
        queue.write_buffer(&self.need_targets_buf, 0, &bytemuck_bytes(targets.as_slice()));
        let o = bytemuck_bytes(owners);
        queue.write_buffer(&self.owners_buf, 0, &o);
        let a: Vec<u32> = alive.iter().map(|&x| x as u32).collect();
        queue.write_buffer(&self.alive_buf, 0, &bytemuck_bytes(a.as_slice()));
        let bi = bytemuck_bytes(brain_idx);
        queue.write_buffer(&self.brain_idx_buf, 0, &bi);
    }

    /// Enqueue one full frame: brain layer (clearCounts -> countMatter -> brainStep,
    /// mirroring `Sim::step` where brain.step + mutate_needs precede the spatial hash)
    /// -> clear -> fill -> prefix x passes -> copy offsets -> clear cursor -> sort ->
    /// forces -> scatter -> advance -> readback copies.
    pub fn step(&self, device: &Device, queue: &Queue) -> SubmissionIndex {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        // ---- Brain layer (M-G3): runs first, exactly like `Sim::step` ------------
        if self.num_slots > 0 {
            // One host->device write per frame, completed before any command in this
            // submission (the M-G1 pitfall was multiple writes between dispatches).
            let frame = self.frame_counter.load(std::sync::atomic::Ordering::Relaxed) as u32;
            let mut bo = self.brain_opts;
            bo.frame = frame;
            bo.disrupt = self.disrupt_flag;
            bo.perturb = self.perturb_mag;
            queue.write_buffer(&self.u_brain, 0, &bytemuck_bytes(&bo));
            dispatch(
                &mut encoder,
                &self.pipe_clear_counts,
                &[&self.bg_clear_counts],
                (self.num_slots * NEEDS_PER_BRAIN as u32 + 63) / 64,
            );
            dispatch(
                &mut encoder,
                &self.pipe_count_matter,
                &[&self.bg_count_matter_0, &self.bg_count_matter_1],
                (self.n + 63) / 64,
            );
            // One workgroup per brain slot; dead slots early-return (uniform guard).
            dispatch(
                &mut encoder,
                &self.pipe_brain_step,
                &[&self.bg_brain_step_0, &self.bg_brain_step_1],
                self.num_slots,
            );
        }
        self.frame_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        let clear_groups = [&self.bg_clear_0, &self.bg_clear_1, &self.bg_clear_2];
        dispatch(&mut encoder, &self.pipe_clear, &clear_groups, (self.scan_len + 63) / 64);
        dispatch(&mut encoder, &self.pipe_fill, &clear_groups, (self.n + 63) / 64);

        // Ping-pong prefix sum. Each pass has its own pre-filled step uniform.
        for bg in self.bg_prefix_passes.iter() {
            dispatch(&mut encoder, &self.pipe_prefix, &[bg], (self.scan_len + 63) / 64);
        }
        // After P passes the result is in scanA when P is odd, scanB when even.
        debug_assert!(self.scan_passes >= 1, "scan_len >= 2 always");
        let bg_copy = if self.scan_passes % 2 == 1 { &self.bg_copy_a } else { &self.bg_copy_b };
        dispatch(&mut encoder, &self.pipe_copy, &[bg_copy], (self.scan_len + 63) / 64);

        // Reset the atomic cursor, then scatter particles into bins.
        let clear_groups = [&self.bg_clear_0, &self.bg_clear_1, &self.bg_clear_2];
        dispatch(&mut encoder, &self.pipe_clear, &clear_groups, (self.scan_len + 63) / 64);
        dispatch(
            &mut encoder,
            &self.pipe_sort,
            &[&self.bg_sort, &self.bg_sort_u],
            (self.n + 63) / 64,
        );

        dispatch(
            &mut encoder,
            &self.pipe_forces,
            &[&self.bg_forces, &self.bg_forces_g1, &self.bg_forces_g2, &self.bg_forces_g3],
            (self.n + 63) / 64,
        );
        dispatch(&mut encoder, &self.pipe_scatter, &[&self.bg_scatter], (self.n + 63) / 64);
        dispatch(
            &mut encoder,
            &self.pipe_advance,
            &[&self.bg_advance_0, &self.bg_advance_1, &self.bg_advance_2],
            (self.n + 63) / 64,
        );

        // Stage canonical particles for CPU readback.
        encoder.copy_buffer_to_buffer(&self.particles, 0, &self.readback_staging, 0, n_bytes_of(self.n));
        // + brain state (genome / metrics / neuronMods) so a single poll can sync all of it.
        if self.num_slots > 0 {
            encoder.copy_buffer_to_buffer(&self.genome_buf, 0, &self.genome_staging, 0, self.genome_staging.size());
            encoder.copy_buffer_to_buffer(&self.brain_metrics_buf, 0, &self.metrics_staging, 0, self.metrics_staging.size());
        }
        if self.brain_opts.num_neurons > 0 {
            encoder.copy_buffer_to_buffer(&self.neuron_mods_buf, 0, &self.mods_staging, 0, self.mods_staging.size());
        }

        queue.submit([encoder.finish()])
    }

    /// Canonical particle buffer (11 f32 each). Exposed for the render pass, which reads it
    /// as a storage binding; also the readback source.
    #[allow(dead_code)]
    pub fn particles_buffer(&self) -> &Buffer {
        &self.particles
    }

    /// Block until `submission` completes, then copy the canonical particle state to CPU.
    /// Returns N * 11 f32 (row-major by particle).
    pub fn readback_particles(
        &self,
        device: &Device,
        submission: SubmissionIndex,
    ) -> Result<Vec<f32>, String> {
        Ok(self.readback_all(device, submission)?.0)
    }

    /// Block until `submission` completes and return the full state needed for low-frequency
    /// CPU sync (M-G4): `(particles, genome, brain_metrics, neuron_mods)`.
    /// The brain-state vectors are empty when there are no brain slots / motor neurons.
    pub fn readback_all(
        &self,
        device: &Device,
        submission: SubmissionIndex,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), String> {
        // wgpu 29: mapping is an explicit async step — request all maps, then poll once
        // until the submission completes (the map callbacks fire during poll).
        let n_bytes = n_bytes_of(self.n);
        let p_job = start_map_job(&self.readback_staging, self.readback_staging.slice(0..n_bytes));

        let has_brain = self.num_slots > 0;
        let g_job = if has_brain {
            Some(start_map_job(&self.genome_staging, self.genome_staging.slice(0..self.genome_staging.size())))
        } else {
            None
        };
        let m_job = if has_brain {
            Some(start_map_job(&self.metrics_staging, self.metrics_staging.slice(0..self.metrics_staging.size())))
        } else {
            None
        };
        let d_job = if self.brain_opts.num_neurons > 0 {
            Some(start_map_job(&self.mods_staging, self.mods_staging.slice(0..self.mods_staging.size())))
        } else {
            None
        };

        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| format!("device poll failed: {e:?}"))?;

        let particles = finish_map(p_job)?;
        let genome = match g_job { Some(j) => Some(finish_map(j)?), None => None };
        let metrics = match m_job { Some(j) => Some(finish_map(j)?), None => None };
        let mods = match d_job { Some(j) => Some(finish_map(j)?), None => None };

        Ok((particles, genome.unwrap_or_default(), metrics.unwrap_or_default(), mods.unwrap_or_default()))
    }
}

// =============================================================================
// M-G4 — GpuRun orchestrator: wires `GpuSim` into a headless `particle-brain run --gpu`.
//
// A single `Sim` owns init (matrix + particles + genome consume the RNG stream exactly as
// on CPU) and all low-frequency work; its per-frame physics is replaced by one
// `GpuSim::step`. Per-frame order mirrors `Sim::step`:
//   1. maybe_drift      (RNG, if due)     -> re-upload matrix
//   2. maybe_damage     (RNG, every frame) -> re-upload health on change
//   3. GPU hot path: brain layer + spatial hash + forces + scatter + advance  (Sim::step #2-9)
//   4. readback_all + sync into Sim (one blocking poll per frame)
//   5. brain.capture    (if due)           -> re-upload brain state
//   6. lifecycle.tick   (if due)           -> re-upload particles + brain state
//   7. frame += 1
//
// `GpuRun::new` must be called before any frame is stepped, and `step_frame` exactly once
// per `Sim` frame: the GPU's hash-based needs mutation salts off `GpuSim`'s internal frame
// counter, which then tracks `sim.frame` 1:1.
// =============================================================================

pub struct GpuRun {
    pub ctx: GpuContext,
    g: GpuSim,
    /// Last health array uploaded to the GPU (damage change detection).
    health_uploaded: Vec<f32>,
}

impl GpuRun {
    /// Access to the underlying `GpuSim` (for the render pass / tests).
    pub fn g(&self) -> &GpuSim {
        &self.g
    }

    /// Build the device + `GpuSim` and upload all initial state from a freshly constructed
    /// `Sim`.
    pub fn new(sim: &Sim) -> Result<Self, String> {
        let ctx = pollster::block_on(init()).map_err(|e| format!("gpu init: {e}"))?;
        // Must match `Sim::new`: the binning cell size is driven by the largest matrix radius.
        let max_matrix_radius = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);
        let g = GpuSim::new(&ctx, &sim.cfg, max_matrix_radius)?;
        g.upload_initial(&ctx.queue, &flat_particles(sim));
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);
        g.upload_health(&ctx.queue, &sim.neuron_health);
        let brain_idx = BrainLayer::brain_particle_indices(&sim.particles, &sim.bands);
        g.upload_brain_state(
            &ctx.queue,
            &sim.brain.genome,
            &sim.brain.owners,
            &sim.brain.alive,
            &brain_idx,
        );
        Ok(GpuRun {
            ctx,
            g,
            health_uploaded: sim.neuron_health.clone(),
        })
    }

    /// Advance one frame (the current `sim.frame`) and keep `sim` in sync. The caller
    /// performs sampling BEFORE calling this, matching `Sim::run`'s cadence.
    pub fn step_frame(&mut self, sim: &mut Sim) -> Result<(), String> {
        let cfg = &sim.cfg;
        // 1. Drift (Sim::step #1): consumes the RNG stream; re-upload the matrix so this
        // frame's GPU force pass sees the new rules (same as CPU).
        if experiments::maybe_drift(sim.frame, cfg, &mut sim.matrix, &mut sim.rng) {
            self.g.upload_matrix(&self.ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);
        }
        // 2. C7 self-model disruption (Sim::step #3): consumes the RNG stream BEFORE damage,
        //    matching the CPU order (drift -> disrupt -> damage -> blockage) so both paths
        //    stay bit-identical. The flag is consumed by the GPU brain pass this frame.
        let disrupt = experiments::maybe_disrupt(sim.frame, cfg, &mut sim.disruption_left, &mut sim.rng);
        sim.disrupt_log = if disrupt { 1.0 } else { 0.0 };
        self.g.disrupt_flag = if disrupt { 1u32 } else { 0u32 };
        // L1 one-shot latent kick (applied in the GPU brain pass when non-zero this frame).
        self.g.perturb_mag = if cfg.latent_perturb_enabled && sim.frame == cfg.latent_perturb_frame as u64 {
            cfg.latent_perturb_magnitude
        } else {
            0.0
        };
        // 3. Damage (Sim::step #5): consumes the RNG stream every frame.
        experiments::maybe_damage(sim.frame, cfg, &mut sim.neuron_health, &mut sim.damage_left, &mut sim.rng);
        // 4. C9 blockage (Sim::step #5b): cut the top-K most active motors for a window. Uses
        //    last frame's readback neuron_mods (one-frame lag, documented). Zeroes health so
        //    this frame's force pass skips them (same gate as damage).
        let mut just_started = false;
        let block_active =
            experiments::maybe_blockage(sim.frame, cfg, &mut sim.blockage_left, &mut just_started, &mut sim.rng);
        if block_active {
            if just_started || sim.blocked_motors.is_empty() {
                sim.blocked_motors =
                    experiments::topk_by_abs(&sim.brain.neuron_mods, cfg.blockage_topk as usize);
            }
            for &m in &sim.blocked_motors {
                if (m as usize) < sim.neuron_health.len() {
                    sim.neuron_health[m as usize] = 0.0;
                }
            }
        } else {
            sim.blocked_motors.clear();
        }
        sim.blockage_log = if block_active { 1.0 } else { 0.0 };
        // 5. Upload health (damage + blockage) if it changed, so this frame's force pass sees it.
        if sim.neuron_health != self.health_uploaded {
            self.g.upload_health(&self.ctx.queue, &sim.neuron_health);
            self.health_uploaded = sim.neuron_health.clone();
        }
        // 6. GPU hot path (Sim::step #2-9): brain layer + spatial hash + forces + scatter + advance.
        let sub = self.g.step(&self.ctx.device, &self.ctx.queue);
        // 4. Sync: one blocking poll per frame. NOTE: optimize later with double-buffering /
        // async mapping if the headless run becomes GPU-bound — it shouldn't, since CPU data
        // writing dominates.
        let (flat, genome, metrics, mods) = self.g.readback_all(&self.ctx.device, sub)?;
        sync_particles(&mut sim.particles, &flat);
        copy_same_len(&mut sim.brain.genome, genome);
        copy_same_len(&mut sim.brain.brain_metrics, metrics);
        copy_same_len(&mut sim.brain.neuron_mods, mods);
        // 5. Capture (Sim::step #10): CPU-side on the synced state; ownership may change ->
        // re-upload brain state so the next frame's GPU brain pass sees it.
        if cfg.capture_interval_frames > 0 && sim.frame % cfg.capture_interval_frames as u64 == 0 {
            let tmap = sim.build_type_to_idx();
            sim.brain.capture(&sim.particles, &tmap, cfg, &sim.bands);
            self.upload_brain_state(sim);
        }
        // 6. Lifecycle (Sim::step #11): may relabel/kill/clone particles and change
        // alive/owners/genome -> full re-upload of the canonical particle array + brain state
        // (the GPU buffer size is fixed at N; count-changing events are handled by rewriting,
        // not realloc).
        if cfg.lifecycle_interval_frames > 0 && sim.frame % cfg.lifecycle_interval_frames as u64 == 0 {
            sim.lifecycle.tick(&mut sim.particles, &mut sim.brain, &sim.bands, cfg, &mut sim.rng);
            self.g.upload_initial(&self.ctx.queue, &flat_particles(sim));
            self.upload_brain_state(sim);
        }
        // 7. Frame counter (Sim::step #12).
        sim.frame += 1;
        Ok(())
    }

    /// Re-upload the CPU-side brain state (genome + ownership + alive + brain indices),
    /// recomputing `brainIdx` from the current particle array.
    fn upload_brain_state(&self, sim: &Sim) {
        let brain_idx = BrainLayer::brain_particle_indices(&sim.particles, &sim.bands);
        self.g.upload_brain_state(
            &self.ctx.queue,
            &sim.brain.genome,
            &sim.brain.owners,
            &sim.brain.alive,
            &brain_idx,
        );
    }
}

/// Canonical flat particle array (11 f32 per particle, writer order).
fn flat_particles(sim: &Sim) -> Vec<f32> {
    let mut v = Vec::with_capacity(sim.particles.len() * PARTICLE_STRIDE_F32);
    for p in &sim.particles {
        v.extend_from_slice(&[
            p.x, p.y, p.vx, p.vy, p.particle_type, p.control, p.signal,
            p.goal_b, p.drive_target, p.drive_scale, p.drive_gain,
        ]);
    }
    v
}

/// Write the readback flat array back into the particle structs (same 11-field layout).
fn sync_particles(particles: &mut [Particle], flat: &[f32]) {
    assert_eq!(particles.len() * PARTICLE_STRIDE_F32, flat.len(), "particle buffer size drift");
    for (i, p) in particles.iter_mut().enumerate() {
        let b = i * PARTICLE_STRIDE_F32;
        p.x = flat[b];
        p.y = flat[b + 1];
        p.vx = flat[b + 2];
        p.vy = flat[b + 3];
        p.particle_type = flat[b + 4];
        p.control = flat[b + 5];
        p.signal = flat[b + 6];
        p.goal_b = flat[b + 7];
        p.drive_target = flat[b + 8];
        p.drive_scale = flat[b + 9];
        p.drive_gain = flat[b + 10];
    }
}

/// Copy a GPU readback vector into its CPU-side counterpart (lengths must match).
fn copy_same_len(dst: &mut Vec<f32>, src: Vec<f32>) {
    assert_eq!(dst.len(), src.len(), "GPU readback length mismatch — buffer size drift");
    dst.copy_from_slice(&src);
}

// ---- helpers ------------------------------------------------------------------

fn n_bytes_of(n: u32) -> wgpu::BufferAddress {
    (n as u64) * PARTICLE_BYTES
}

type MapResult = Result<(), wgpu::BufferAsyncError>;

/// Request an async map on a staging slice; returns the completion channel pair.
fn request_map<'a>(slice: &wgpu::BufferSlice<'a>) -> (
    std::sync::mpsc::Sender<MapResult>,
    std::sync::mpsc::Receiver<MapResult>,
) {
    let (tx, rx) = std::sync::mpsc::channel();
    let tx_cb = tx.clone(); // one handle for the callback, one returned to the caller
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx_cb.send(res);
    });
    (tx, rx)
}

/// A pending staging map: the buffer + slice plus the completion channel pair (the sender
/// is kept inside the job so the callback can fire; both drop when the job finishes).
struct MapJob<'a> {
    buffer: &'a Buffer,
    slice: wgpu::BufferSlice<'a>,
    /// Kept alive (but never read) until the map callback has fired.
    _tx: std::sync::mpsc::Sender<MapResult>,
    rx: std::sync::mpsc::Receiver<MapResult>,
}

fn start_map_job<'a>(buffer: &'a Buffer, slice: wgpu::BufferSlice<'a>) -> MapJob<'a> {
    let (tx, rx) = request_map(&slice);
    MapJob { buffer, slice, _tx: tx, rx }
}

/// After the device poll, read the mapped f32s (unmapping afterwards).
fn finish_map(job: MapJob<'_>) -> Result<Vec<f32>, String> {
    let out = read_f32s(&job.slice, job.rx)?;
    job.buffer.unmap();
    Ok(out)
}

/// Read a mapped staging slice as f32s. The mapped view is scoped so it drops before unmap.
fn read_f32s(slice: &wgpu::BufferSlice<'_>, rx: std::sync::mpsc::Receiver<MapResult>) -> Result<Vec<f32>, String> {
    match rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(format!("staging buffer map failed: {e:?}")),
        Err(_) => return Err("map callback channel closed".to_string()),
    }
    let mut out = Vec::new();
    {
        let view = slice.get_mapped_range();
        for chunk in view.chunks_exact(4) {
            out.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
    }
    Ok(out)
}

/// Storage access kind — must exactly match the shader's `read`/`read_write`
/// annotation (wgpu 29 validates this).
#[derive(Clone, Copy)]
enum BgKind {
    StorageRO,
    StorageRW,
    Uniform,
}

/// wgpu 29 bind-group-layout entry: compute-visible buffer binding, non-array.
fn bgle(visibility: wgpu::ShaderStages, binding: u32, kind: BgKind) -> BindGroupLayoutEntry {
    let ty = match kind {
        BgKind::Uniform => wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        BgKind::StorageRO => wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        BgKind::StorageRW => wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    };
    BindGroupLayoutEntry { binding, visibility, ty, count: None }
}

/// Zero-copy slice->bytes for queue.write_buffer (T is a repr(C) pod or &[f32/u32]).
fn bytemuck_bytes<T: ?Sized>(t: &T) -> Vec<u8> {
    let len = std::mem::size_of_val(t);
    let ptr = t as *const T as *const u8;
    unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
}

fn pipeline(
    device: &Device,
    label: &str,
    bgl: &[Option<&BindGroupLayout>],
    source: &str,
    entry: &str,
) -> Result<ComputePipeline, String> {
    let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: bgl,
        immediate_size: 0,
    });
    Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&layout),
        module: &module(device, label, source),
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    }))
}

fn bind_group(
    device: &Device,
    bgl: &BindGroupLayout,
    entries: &[(u32, &Buffer)],
) -> Result<BindGroup, String> {
    let bg_entries: Vec<BindGroupEntry<'_>> = entries
        .iter()
        .map(|(b, buf)| BindGroupEntry {
            binding: *b,
            resource: BindingResource::Buffer(BufferBinding {
                buffer: buf,
                offset: 0,
                size: None, // bind the entire buffer
            }),
        })
        .collect();
    Ok(device.create_bind_group(&BindGroupDescriptor {
        label: None,
        layout: bgl,
        entries: &bg_entries,
    }))
}

fn dispatch(
    encoder: &mut CommandEncoder,
    pipe: &ComputePipeline,
    groups: &[&BindGroup],
    workgroups: u32,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(pipe);
    for (i, g) in groups.iter().enumerate() {
        pass.set_bind_group(i as u32, *g, &[]);
    }
    pass.dispatch_workgroups(workgroups, 1, 1);
}

/// Tiny identity copy used to move the final prefix-sum buffer into `binOffset`.
const COPY_OFFSETS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> src : array<u32>;
@group(0) @binding(1) var<storage, read_write> dst : array<u32>;

@compute @workgroup_size(64)
fn copyOffsets(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= arrayLength(&src)) { return; }
    dst[id.x] = src[id.x];
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// G0 acceptance: wgpu initializes on this machine and picks a real (non-software) adapter.
    #[test]
    fn gpu_device_probe() {
        let ctx = pollster::block_on(init()).expect("wgpu device init failed");
        eprintln!("[gpu probe] adapter = {}", ctx.adapter_name);
        assert!(
            !ctx.adapter_name.contains("llvmpipe") && !ctx.adapter_name.to_lowercase().contains("swiftshader"),
            "fell back to a software rasterizer: {}",
            ctx.adapter_name
        );
    }

    /// M-G5 acceptance: the GPU render pass actually rasterizes particles. An offscreen frame
    /// must contain a healthy number of non-background pixels (colored matter + gold brains +
    /// motor cores), proving the live view shows the sim rather than a blank/grey canvas.
    #[test]
    fn gpu_render_offscreen_shows_particles() {
        use super::render::GpuRender;
        use wgpu::{
            Extent3d, MapMode, Origin3d, TexelCopyBufferInfo, TexelCopyBufferLayout,
            TexelCopyTextureInfo, TextureAspect,
        };

        let mut cfg = Config::default();
        cfg.seed = Some(7);
        cfg.num_particles = 600;
        cfg.num_types = 6;
        cfg.num_brains = 2;
        cfg.num_neurons = 8;
        cfg.num_sense_neurons = 10;
        cfg.num_clone_pool = 4;
        cfg.sim_width = 300.0;
        cfg.sim_height = 300.0;

        let sim = Sim::new(cfg.clone());
        let run = GpuRun::new(&sim).expect("gpu init");
        let device = &run.ctx.device;
        let queue = &run.ctx.queue;
        let w = 300u32;
        let h = 300u32;

        let (tex, view) = GpuRender::create_offscreen(device, w, h);
        let mut render = GpuRender::new(
            device,
            queue,
            run.g().particles_buffer(),
            &cfg,
            wgpu::TextureFormat::Rgba8Unorm,
        )
        .expect("build render pipeline");

        // bytes-per-row must respect COPY_BYTES_PER_ROW_ALIGNMENT (256); pad the row stride.
        let align = 256u32;
        let bpr = ((w * 4 + align - 1) / align) * align;

        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("render-readback"),
            size: (h as u64) * bpr as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        render.draw(&mut enc, queue, &cfg, &view, w, h, 1.0, 0.0, 0.0);
        enc.copy_texture_to_buffer(
            TexelCopyTextureInfo {
                texture: &tex,
                mip_level: 0,
                origin: Origin3d::default(),
                aspect: TextureAspect::All,
            },
            TexelCopyBufferInfo {
                buffer: &staging,
                layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: None },
            },
            Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let sub = queue.submit([enc.finish()]);
        staging.slice(..).map_async(MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None })
            .expect("device poll (render readback)");

        let data = staging.slice(0..).get_mapped_range().to_vec();
        // Background clear color is ~ (5, 5, 8); count pixels clearly above it (row stride = bpr),
        // plus gold-ish pixels (brain hexagons) and saturated/colored pixels (matter).
        let mut lit = 0usize;
        let mut gold = 0usize;
        let mut colored = 0usize;
        for y in 0..h {
            for x in 0..w {
                let i = (y as usize) * (bpr as usize) + (x as usize) * 4;
                let r = data[i] as i32;
                let g = data[i + 1] as i32;
                let b = data[i + 2] as i32;
                if (r - 5).abs() + (g - 5).abs() + (b - 8).abs() > 40 {
                    lit += 1;
                    // bone/ivory fill ~ (245,237,214): warm off-white (r>=g>b, low saturation)
                    if r > 205 && g > 190 && b > 150 && b < 236 && (r - b) > 18 {
                        gold += 1;
                    }
                    // saturated matter: a channel clearly dominates the others
                    let mx = r.max(g).max(b);
                    let mn = r.min(g).min(b);
                    if mx - mn > 60 && mx > 90 {
                        colored += 1;
                    }
                }
            }
        }
        let total = (w as usize) * (h as usize);
        eprintln!("[render test] lit={lit} bone_brains={gold} colored_matter={colored} / {total}");
        // ~600 matter dots of radius ~1px light ~2-4 px each (≈1.5k), plus brains/motors.
        // A robust "clearly not blank" bar: hundreds of lit pixels, and not the whole frame.
        assert!(
            lit > 300 && lit > total / 200,
            "too few lit pixels — render produced a blank canvas: {lit}",
        );
        assert!(
            lit < total * 3 / 4,
            "everything lit — likely a shader/clear-color bug",
        );
        // Brains must appear as gold circles (2 alive brains in this config). With the +0.25
        // palette offset no matter type is gold-ish, so `gold` counts only brain dots here;
        // small brains (~15-20 px each at scale 1.0) give ~30+ total.
        assert!(gold > 20, "no bone/ivory brain pixels rendered: {gold}");
        // Matter must be multi-colored (not a single flat hue).
        assert!(colored > lit / 10, "matter not rendering with color: colored={colored} lit={lit}");
    }

    // ---- M-G1 acceptance tests ----------------------------------------------------

    use crate::config::{Config, WallMode};
    use crate::particle::Particle;
    use crate::physics::{advance, compute_forces, Electrical};
    use crate::sim::Sim;
    use crate::spatial::build_grid;

    /// One CPU force+advance step — exactly steps 6-9 of `Sim::step` (spatial hash ->
    /// `compute_forces` -> copy scratch -> `advance`), with a FIXED drive/health set. We
    /// deliberately do NOT call `Sim::step` because that would also run the brain forward
    /// pass (M-G3), drift/damage/capture/lifecycle — none of which `GpuSim::step` does yet.
    /// Both CPU and GPU read the same fixed `neuron_mods`/`neuron_health`, so they actuate
    /// identically and we isolate the force pass for comparison.
    fn cpu_force_step(sim: &mut Sim, mods: &[f32], health: &[f32]) {
        let cfg = &sim.cfg;
        // Mirror `Sim::electrical()` (private) exactly.
        let elec = Electrical {
            enabled: cfg.electrical_enabled,
            num_brains: cfg.num_brains,
            num_neurons: cfg.num_neurons,
            urge_radius: cfg.urge_radius,
            neuron_radius: cfg.neuron_radius,
            urge_force: cfg.urge_force,
            cohesion: cfg.cohesion,
            num_sense: cfg.num_sense_neurons,
            sense_radius: cfg.sense_radius,
            sense_cone_half_angle: cfg.sense_cone_half_angle_deg.to_radians(),
            sense_mode: cfg.sense_mode,
            brain_gain: cfg.brain_gain,
        };
        let binned = build_grid(&sim.particles, &sim.grid);
        let n = sim.particles.len();
        let mut scratch = vec![Particle::default(); n];
        compute_forces(
            &sim.particles,
            &mut scratch,
            &binned,
            &sim.grid,
            &sim.matrix,
            &elec,
            &sim.bands,
            mods,
            health,
            cfg.dt,
            cfg.force_factor,
            cfg.repel,
            cfg.magnetic_strength,
        );
        sim.particles.copy_from_slice(&scratch);
        advance(
            &mut sim.particles,
            &sim.grid,
            &sim.bands,
            cfg.dt,
            sim.friction,
            cfg.magnetic_strength,
            cfg.wall_mode,
            cfg.particle_size,
            &sim.stomach_plant,
        );
    }

    /// Matter-only config (no brains/neurons/sense/pool, electrical off) so the GPU hot path
    /// exercises exactly: binning -> matter-matter force -> scatter -> advance.
    fn matter_cfg(seed: u64, n: u32, num_types: u32) -> Config {
        let mut c = Config::default();
        c.seed = Some(seed);
        c.num_particles = n;
        c.num_types = num_types;
        c.num_brains = 0;
        c.num_neurons = 0;
        c.num_sense_neurons = 0;
        c.num_clone_pool = 0;
        c.electrical_enabled = false;
        c.drift_enabled = false;
        c.damage_enabled = false;
        c.death_enabled = false;
        c.murder_enabled = false;
        c.merge_enabled = false;
        c.cloning_enabled = false;
        c.magnetic_strength = 0.0;
        c.wall_mode = WallMode::Wrap;
        c.sim_width = 1000.0;
        c.sim_height = 1000.0;
        c
    }

    /// Canonical flat particle array (11 f32 per particle, writer order).
    fn flat_of(sim: &Sim) -> Vec<f32> {
        let mut v = Vec::with_capacity(sim.particles.len() * PARTICLE_STRIDE_F32);
        for p in &sim.particles {
            v.extend_from_slice(&[
                p.x, p.y, p.vx, p.vy, p.particle_type, p.control, p.signal,
                p.goal_b, p.drive_target, p.drive_scale, p.drive_gain,
            ]);
        }
        v
    }

    /// Two-body pair: each particle sees exactly one neighbor, so force-summation order is
    /// unambiguous and GPU/CPU must agree to the bit (same IEEE ops, same fma contraction).
    #[test]
    fn mg1_two_body_gpu_matches_cpu() {
        let ctx = pollster::block_on(init()).expect("wgpu init");
        let mut cfg = matter_cfg(42, 2, 1);
        cfg.friction_factor = 0.0; // friction = exactly 1.0

        let mut sim = Sim::new(cfg.clone());
        sim.particles[0] = crate::particle::Particle {
            x: 100.0, y: 200.0, vx: 5.0, vy: -3.0,
            particle_type: 0.0, control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        sim.particles[1] = crate::particle::Particle {
            x: 300.0, y: 400.0, vx: -2.0, vy: 7.0,
            particle_type: 0.0, control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };

        let flat0 = flat_of(&sim);
        let max_r = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);

        let g = GpuSim::new(&ctx, &cfg, max_r).expect("gpu sim");
        g.upload_initial(&ctx.queue, &flat0);
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);

        const FRAMES: u32 = 5;
        let mut max_diff = 0.0f32;
        for _ in 0..FRAMES {
            sim.step();
            let sub = g.step(&ctx.device, &ctx.queue);
            let gpu_flat = g.readback_particles(&ctx.device, sub).expect("gpu readback");
            let cpu_flat = flat_of(&sim);
            for (a, b) in cpu_flat.iter().zip(gpu_flat.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        eprintln!("[mg1 two-body] max diff over {FRAMES} frames: {max_diff}");
        assert!(max_diff < 1e-5, "two-body GPU/CPU divergence too large: {max_diff}");
    }

    /// Dense run: 4000 matter particles, 30 frames. Neighbor summation order differs between
    /// CPU (stable sort) and GPU (atomic cursor), so we allow a small tolerance — but any
    /// binning/scatter/matrix bug would cause O(10+) divergence or NaNs.
    #[test]
    fn mg1_dense_gpu_tracks_cpu() {
        let ctx = pollster::block_on(init()).expect("wgpu init");
        let cfg = matter_cfg(7, 4000, 4);

        let mut sim = Sim::new(cfg.clone());
        let flat0 = flat_of(&sim);
        let max_r = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);

        let g = GpuSim::new(&ctx, &cfg, max_r).expect("gpu sim");
        g.upload_initial(&ctx.queue, &flat0);
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);

        const FRAMES: u32 = 30;
        let mut max_pos_diff = 0.0f32;
        let mut nan = false;
        for _ in 0..FRAMES {
            sim.step();
            let sub = g.step(&ctx.device, &ctx.queue);
            let gpu_flat = g.readback_particles(&ctx.device, sub).expect("gpu readback");
            let cpu_flat = flat_of(&sim);
            for (i, (a, b)) in cpu_flat.iter().zip(gpu_flat.iter()).enumerate() {
                if !b.is_finite() || !a.is_finite() {
                    nan = true;
                    break;
                }
                // compare x (field 0) and y (field 1) per particle
                let stride = PARTICLE_STRIDE_F32;
                if i % stride == 0 {
                    max_pos_diff = max_pos_diff.max((a - b).abs());
                } else if i % stride == 1 {
                    max_pos_diff = max_pos_diff.max((a - b).abs());
                }
            }
        }
        eprintln!("[mg1 dense] max |dx| over {FRAMES} frames: {max_pos_diff}");
        assert!(!nan, "GPU produced NaN/Inf");
        assert!(max_pos_diff < 1.0, "dense GPU/CPU divergence too large: {max_pos_diff}");
    }

    // ---- M-G2 acceptance tests (full electrical force pass) ---------------------

    /// Electrical config exercising matter + brains + motor neurons + sense + a small clone
    /// pool (dormant passthrough). `num_clone_pool > 0` also makes the brain band width
    /// (`numUrges`) differ from the raw brain count (`numBrainsRaw`) so both fields are
    /// exercised distinctly.
    fn electrical_cfg(seed: u64) -> Config {
        let mut c = Config::default();
        c.seed = Some(seed);
        c.num_particles = 800;
        c.num_types = 4;
        c.num_brains = 2;
        c.num_neurons = 8;
        c.num_sense_neurons = 6;
        c.num_clone_pool = 3;
        c.electrical_enabled = true;
        c.magnetic_strength = 1.5;
        // Prominent electrical effects so this is a strong "tracks CPU" guard: any wrong
        // actuation target / cohesion sign / NaN signal produces O(1) position divergence.
        c.urge_force = 2.0;
        c.cohesion = 1.5;
        // Disable the low-frequency structural passes so `Sim::step` mirrors a GPU frame
        // exactly (brain + mutate + forces + advance); M-G4 exercises them on the CPU side.
        c.capture_interval_frames = 0;
        c.lifecycle_interval_frames = 0;
        c.merge_enabled = false;
        c.cloning_enabled = false;
        c.wall_mode = WallMode::Wrap;
        c.sim_width = 500.0;
        c.sim_height = 500.0;
        c
    }

    /// Bit-exact: one matter particle + the single motor neuron of its color, each with
    /// exactly one relevant neighbor so force-summation order is unambiguous. Validates the
    /// core M-G2 correction — **motor actuation on MATTER** (the reference made this inert
    /// by reading `drive` after the loop) — plus special-matter matrix force + cohesion on
    /// the neuron and its firing-signal output.
    #[test]
    fn mg2_matter_feels_motor_bitexact() {
        let ctx = pollster::block_on(init()).expect("wgpu init");
        let mut cfg = Config::default();
        cfg.seed = Some(5);
        cfg.num_particles = 1;
        cfg.num_types = 2;
        cfg.num_brains = 0;
        cfg.num_neurons = 1; // mIdx=0 -> type = numTypes + 0 = 2 ; target color = 0 % 2 = 0
        cfg.num_sense_neurons = 0;
        cfg.num_clone_pool = 0;
        cfg.electrical_enabled = true;
        cfg.magnetic_strength = 0.0; // isolate actuation (no Lorentz)
        cfg.friction_factor = 0.0;   // friction == exactly 1.0
        cfg.wall_mode = WallMode::Wrap;
        cfg.sim_width = 500.0;
        cfg.sim_height = 500.0;

        let mut sim = Sim::new(cfg.clone());
        // matter type 0 (the neuron's target color), healthy motor within urgeRadius.
        sim.particles[0] = Particle {
            x: 100.0, y: 100.0, vx: 5.0, vy: -3.0,
            particle_type: 0.0, control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        sim.particles[1] = Particle {
            x: 120.0, y: 100.0, vx: 0.5, vy: -1.0,
            particle_type: sim.bands.motor_base() as f32, // mIdx=0
            control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };

        let flat0 = flat_of(&sim);
        let max_r = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);
        let mods = vec![0.5f32]; // the single motor fires
        let health = vec![1.0f32];

        let g = GpuSim::new(&ctx, &cfg, max_r).expect("gpu sim");
        g.upload_initial(&ctx.queue, &flat0);
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);
        g.upload_neuron_state(&ctx.queue, &mods, &health);

        const FRAMES: u32 = 5;
        let mut max_diff = 0.0f32;
        for _ in 0..FRAMES {
            cpu_force_step(&mut sim, &mods, &health);
            let sub = g.step(&ctx.device, &ctx.queue);
            let gpu_flat = g.readback_particles(&ctx.device, sub).expect("gpu readback");
            let cpu_flat = flat_of(&sim);
            for (a, b) in cpu_flat.iter().zip(gpu_flat.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        eprintln!("[mg2 matter+motor] max diff over {FRAMES} frames: {max_diff}");
        assert!(max_diff < 1e-6, "matter+motor actuation not bit-exact: {max_diff}");
    }

    /// Bit-exact: one matter particle (non-zero type so `sin(type*2.3999)` != 0) next to a
    /// motor neuron that does NOT target its color, with the magnetic field on and the
    /// neuron carrying signal. Validates **local-magnetic Lorentz** on matter (gated by
    /// `neuronRadius`, falloff, post-force velocity) plus the global Lorentz in advance.
    #[test]
    fn mg2_matter_local_magnetic_bitexact() {
        let ctx = pollster::block_on(init()).expect("wgpu init");
        let mut cfg = Config::default();
        cfg.seed = Some(9);
        cfg.num_particles = 1;
        cfg.num_types = 2;
        cfg.num_brains = 0;
        cfg.num_neurons = 1; // mIdx=0 -> target color 0 (matter is type 1: no actuation)
        cfg.num_sense_neurons = 0;
        cfg.num_clone_pool = 0;
        cfg.electrical_enabled = true;
        cfg.magnetic_strength = 1.5; // local + global Lorentz on
        cfg.friction_factor = 0.0;
        cfg.wall_mode = WallMode::Wrap;
        cfg.sim_width = 500.0;
        cfg.sim_height = 500.0;

        let mut sim = Sim::new(cfg.clone());
        // matter type 1 (q = sin(2.3999632) != 0); neuron does not target it -> no actuation.
        sim.particles[0] = Particle {
            x: 100.0, y: 100.0, vx: 5.0, vy: -3.0,
            particle_type: 1.0, control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        sim.particles[1] = Particle {
            x: 120.0, y: 100.0, vx: 0.5, vy: -1.0,
            particle_type: sim.bands.motor_base() as f32, // mIdx=0
            control: 0.0, signal: 0.4, goal_b: -1.0,       // non-zero -> local B source
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };

        let flat0 = flat_of(&sim);
        let max_r = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);
        let mods = vec![0.5f32];
        let health = vec![1.0f32];

        let g = GpuSim::new(&ctx, &cfg, max_r).expect("gpu sim");
        g.upload_initial(&ctx.queue, &flat0);
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);
        g.upload_neuron_state(&ctx.queue, &mods, &health);

        const FRAMES: u32 = 5;
        let mut max_diff = 0.0f32;
        for _ in 0..FRAMES {
            cpu_force_step(&mut sim, &mods, &health);
            let sub = g.step(&ctx.device, &ctx.queue);
            let gpu_flat = g.readback_particles(&ctx.device, sub).expect("gpu readback");
            let cpu_flat = flat_of(&sim);
            for (a, b) in cpu_flat.iter().zip(gpu_flat.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        eprintln!("[mg2 matter+localB] max diff over {FRAMES} frames: {max_diff}");
        assert!(max_diff < 1e-6, "matter local-magnetic not bit-exact: {max_diff}");
    }

    /// Bit-exact: one sense neuron (sight mode) + the single matter particle of its target
    /// color, placed inside the sight cone. Validates **sense perception** — the sight count,
    /// the `expectedCount`/`expectedCone` normalization (raw brain count, bit-exact PI), and
    /// the smoothed signal output. Sight is an order-independent count, so with one neighbor
    /// GPU/CPU must agree to the bit.
    #[test]
    fn mg2_sense_perceives_bitexact() {
        let ctx = pollster::block_on(init()).expect("wgpu init");
        let mut cfg = Config::default();
        cfg.seed = Some(13);
        cfg.num_particles = 1;   // one matter (type 0)
        cfg.num_types = 1;
        cfg.num_brains = 0;
        cfg.num_neurons = 0;
        cfg.num_sense_neurons = 1; // sIdx=0 -> target color = 0 % 1 = 0
        cfg.num_clone_pool = 0;
        cfg.electrical_enabled = true;
        cfg.sense_mode = 1;      // all sight (order-independent count) -> bit-exact
        cfg.magnetic_strength = 0.0;
        cfg.friction_factor = 0.0;
        cfg.wall_mode = WallMode::Wrap;
        cfg.sim_width = 500.0;
        cfg.sim_height = 500.0;

        let mut sim = Sim::new(cfg.clone());
        // matter type 0 (the sense's target color).
        sim.particles[0] = Particle {
            x: 100.0, y: 100.0, vx: 5.0, vy: 0.0,
            particle_type: 0.0, control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        // sense sIdx=0 -> type = sense_base; heading -x so the matter (to its -x) is in-cone.
        sim.particles[1] = Particle {
            x: 130.0, y: 100.0, vx: -5.0, vy: 0.0,
            particle_type: sim.bands.sense_base() as f32,
            control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };

        let flat0 = flat_of(&sim);
        let max_r = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);

        let g = GpuSim::new(&ctx, &cfg, max_r).expect("gpu sim");
        g.upload_initial(&ctx.queue, &flat0);
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);

        const FRAMES: u32 = 5;
        let mut max_diff = 0.0f32;
        for _ in 0..FRAMES {
            cpu_force_step(&mut sim, &[], &[]); // no motor neurons -> empty drive/health (never read)
            let sub = g.step(&ctx.device, &ctx.queue);
            let gpu_flat = g.readback_particles(&ctx.device, sub).expect("gpu readback");
            let cpu_flat = flat_of(&sim);
            for (a, b) in cpu_flat.iter().zip(gpu_flat.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
        }
        eprintln!("[mg2 sense] max diff over {FRAMES} frames: {max_diff}");
        assert!(max_diff < 1e-6, "sense perception not bit-exact: {max_diff}");
    }

    /// Dense electrical run with DYNAMIC brains (M-G3): matter + brains + neurons + sense +
    /// clone pool, 30 frames. Both sides run the full per-frame pipeline — CPU `Sim::step`
    /// (brain forward/metrics/learning/mutation + forces + advance) vs GPU `GpuSim::step`
    /// (brainStep passes + binning + forces + scatter + advance). Neighbor summation order
    /// differs between CPU (stable sort) and GPU (atomic cursor), so positions are compared
    /// with a tolerance; any real bug (wrong actuation target, cohesion sign, wrong net
    /// shape, NaN signal) blows far past it. Genome drift is tracked too: learning inputs
    /// jitter only in the last ulps, so weights must track tightly.
    #[test]
    fn mg2_dense_electrical_tracks_cpu() {
        let ctx = pollster::block_on(init()).expect("wgpu init");
        let cfg = electrical_cfg(11);

        let mut sim = Sim::new(cfg.clone());
        // Pre-assign ownership (capture/lifecycle are disabled below): brain b owns sense
        // locals {2b, 2b+1} and motors {3b..3b+3}, so S=2, M=3 -> H=29 on both sides.
        let ns = cfg.num_sense_neurons as usize;
        for b in 0..cfg.num_brains as usize {
            sim.brain.owners[2 * b] = b as u32;
            sim.brain.owners[2 * b + 1] = b as u32;
            for m in 0..3usize {
                sim.brain.owners[ns + 3 * b + m] = b as u32;
            }
        }

        let flat0 = flat_of(&sim);
        let max_r = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);
        let brain_idx = crate::brain::BrainLayer::brain_particle_indices(&sim.particles, &sim.bands);

        let g = GpuSim::new(&ctx, &cfg, max_r).expect("gpu sim");
        g.upload_initial(&ctx.queue, &flat0);
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);
        g.upload_neuron_state(&ctx.queue, &sim.brain.neuron_mods, &sim.neuron_health); // zeros + ones
        g.upload_brain_state(
            &ctx.queue,
            &sim.brain.genome,
            &sim.brain.owners,
            &sim.brain.alive,
            &brain_idx,
        );

        const FRAMES: u32 = 30;
        let mut max_pos_diff = 0.0f32;
        let mut max_signal_diff = 0.0f32;
        let mut max_genome_diff = 0.0f32;
        let mut nan = false;
        for _ in 0..FRAMES {
            sim.step();
            let sub = g.step(&ctx.device, &ctx.queue);
            let (gpu_flat, gpu_genome, _, _) = g.readback_all(&ctx.device, sub).expect("gpu readback");
            let cpu_flat = flat_of(&sim);
            for (i, (a, b)) in cpu_flat.iter().zip(gpu_flat.iter()).enumerate() {
                if !b.is_finite() || !a.is_finite() { nan = true; break; }
                let s = i % PARTICLE_STRIDE_F32;
                if s == 0 || s == 1 {
                    max_pos_diff = max_pos_diff.max((a - b).abs());
                } else if s == 6 {
                    max_signal_diff = max_signal_diff.max((a - b).abs()); // signal field
                }
            }
            for (a, b) in sim.brain.genome.iter().zip(gpu_genome.iter()) {
                max_genome_diff = max_genome_diff.max((a - b).abs());
            }
        }
        eprintln!("[mg2 dense] max |dx|={max_pos_diff} max|dsig|={max_signal_diff} max|dgenome|={max_genome_diff} over {FRAMES} frames");
        assert!(!nan, "GPU produced NaN/Inf");
        // Order jitter here is ~3e-5; a wrong actuation target / missing electrical layer
        // produces O(0.5+) position divergence (observed 0.76 with actuation disabled), so
        // this bound catches structural bugs while allowing neighbor-order jitter.
        assert!(max_pos_diff < 0.5, "dense electrical GPU/CPU divergence too large: {max_pos_diff}");
        // Learning/mutation are deterministic given inputs; input jitter is ulp-level, so
        // genome drift stays tiny (a wrong net shape/layout diverges O(1) within frames).
        assert!(max_genome_diff < 0.01, "genome diverged too far: {max_genome_diff}");
    }

    // ---- M-G3 acceptance tests (brain layer on GPU) ------------------------------

    /// Bit-exact brain-layer test: one matter particle + one brain that owns one sight
    /// sense and two motors. Every particle has at most ONE relevant neighbor, so force
    /// summation order is unambiguous and the WHOLE frame — positions, genome (learning +
    /// mutation), neuronMods, metrics — must match the corrected CPU to the bit.
    ///   * matter: no relevant neighbors (drifts straight)
    ///   * brain:  single neighbor = matter (matrix row + cohesion)
    ///   * sense:  single neighbor = matter (sight count 1, matrix row + cohesion)
    ///   * motors: isolated from everything
    #[test]
    fn mg3_brain_forward_bitexact() {
        let ctx = pollster::block_on(init()).expect("wgpu init");
        let mut cfg = Config::default();
        cfg.seed = Some(3);
        cfg.num_particles = 1;
        cfg.num_types = 2;
        cfg.num_brains = 1;
        cfg.num_neurons = 2; // mIdx0 -> target 0 (near matter), mIdx1 -> target 1 (isolated)
        cfg.num_sense_neurons = 1; // sIdx0 -> sight mode, target 0
        cfg.num_clone_pool = 0;
        cfg.electrical_enabled = true;
        cfg.magnetic_strength = 0.0; // isolate: no Lorentz terms
        cfg.friction_factor = 0.0;   // friction == exactly 1.0
        cfg.capture_interval_frames = 0;
        cfg.lifecycle_interval_frames = 0;
        cfg.wall_mode = WallMode::Wrap;
        cfg.sim_width = 500.0;
        cfg.sim_height = 500.0;

        let mut sim = Sim::new(cfg.clone());
        // Layout: matter=idx0, brain=idx1 (type 2), motor0=idx2 (type 3), motor1=idx3 (type 4),
        // sense0=idx4 (type 5).
        sim.particles[0] = Particle {
            x: 120.0, y: 100.0, vx: 1.0, vy: 0.5,
            particle_type: 0.0, control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        sim.particles[1] = Particle {
            x: 100.0, y: 100.0, vx: 0.3, vy: -0.2,
            particle_type: sim.bands.num_types as f32, // brain b0 (type 2)
            control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        sim.particles[2] = Particle {
            x: 300.0, y: 300.0, vx: -0.4, vy: 0.2,
            particle_type: sim.bands.motor_base() as f32, // mIdx0 (type 3)
            control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        sim.particles[3] = Particle {
            x: 450.0, y: 450.0, vx: 0.2, vy: -0.3,
            particle_type: sim.bands.motor_base() as f32 + 1.0, // mIdx1 (type 4)
            control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        sim.particles[4] = Particle {
            x: 150.0, y: 100.0, vx: -5.0, vy: 0.0, // heading -x: matter (to its -x) is in-cone
            particle_type: sim.bands.sense_base() as f32, // sIdx0 (type 5)
            control: 0.0, signal: 0.0, goal_b: -1.0,
            drive_target: 0.0, drive_scale: 0.0, drive_gain: 0.0,
        };
        // Brain 0 owns the sense + both motors -> S=1, M=2 (H=30).
        sim.brain.owners[0] = 0; // sense0
        sim.brain.owners[1] = 0; // motor0
        sim.brain.owners[2] = 0; // motor1

        let flat0 = flat_of(&sim);
        let max_r = sim.matrix.max_r.iter().cloned().fold(0.0f32, f32::max);
        let brain_idx = crate::brain::BrainLayer::brain_particle_indices(&sim.particles, &sim.bands);

        let g = GpuSim::new(&ctx, &cfg, max_r).expect("gpu sim");
        g.upload_initial(&ctx.queue, &flat0);
        g.upload_matrix(&ctx.queue, &sim.matrix.rule, &sim.matrix.min_r, &sim.matrix.max_r);
        g.upload_neuron_state(&ctx.queue, &sim.brain.neuron_mods, &sim.neuron_health); // zeros + ones
        g.upload_brain_state(
            &ctx.queue,
            &sim.brain.genome,
            &sim.brain.owners,
            &sim.brain.alive,
            &brain_idx,
        );

        const FRAMES: u32 = 8;
        let mut max_pos_diff = 0.0f32;
        let mut max_genome_diff = 0.0f32;
        let mut max_mods_diff = 0.0f32;
        let mut max_metric_diff = 0.0f32;
        for _ in 0..FRAMES {
            sim.step();
            let sub = g.step(&ctx.device, &ctx.queue);
            let (gpu_flat, gpu_genome, gpu_metrics, gpu_mods) =
                g.readback_all(&ctx.device, sub).expect("gpu readback");
            let cpu_flat = flat_of(&sim);
            for (a, b) in cpu_flat.iter().zip(gpu_flat.iter()) {
                max_pos_diff = max_pos_diff.max((a - b).abs());
            }
            for (a, b) in sim.brain.genome.iter().zip(gpu_genome.iter()) {
                max_genome_diff = max_genome_diff.max((a - b).abs());
            }
            for (a, b) in sim.brain.neuron_mods.iter().zip(gpu_mods.iter()) {
                max_mods_diff = max_mods_diff.max((a - b).abs());
            }
            for (a, b) in sim.brain.brain_metrics.iter().zip(gpu_metrics.iter()) {
                max_metric_diff = max_metric_diff.max((a - b).abs());
            }
        }
        eprintln!("[mg3 bitexact] pos={max_pos_diff} genome={max_genome_diff} mods={max_mods_diff} metrics={max_metric_diff} over {FRAMES} frames");
        assert!(max_pos_diff < 1e-5, "bit-exact frame: positions diverged: {max_pos_diff}");
        assert!(max_genome_diff < 1e-5, "bit-exact frame: genome diverged (learning/mutation): {max_genome_diff}");
        assert!(max_mods_diff < 1e-5, "bit-exact frame: neuronMods diverged (forward pass): {max_mods_diff}");
        assert!(max_metric_diff < 1e-3, "bit-exact frame: metrics diverged (counting): {max_metric_diff}");
    }

    // ---- M-G4 acceptance tests (GpuRun orchestrator) ------------------------------

    /// M-G4: the orchestrator drives a full Sim with drift + damage + capture + lifecycle
    /// (merge only) enabled. The CPU RNG stream (drift -> damage; merge draws nothing) must
    /// be consumed identically on both sides, so `neuron_health` is bit-exact every frame.
    /// Positions track within the allowed ordering-jitter tolerance.
    #[test]
    fn mg4_gpu_run_syncs_rng_and_tracks_cpu() {
        let mut cfg = electrical_cfg(21);
        // Enable every low-frequency CPU pass except RNG-drawing death/cloning (those would
        // legitimately desync the stream once trajectories jitter apart; see the full test).
        cfg.drift_enabled = true;
        cfg.drift_interval = 5;
        cfg.drift_strength = 0.02;
        cfg.damage_enabled = true;
        cfg.neuron_damage_probability = 0.2;
        cfg.neuron_damage_duration = 4;
        cfg.capture_interval_frames = 10;
        cfg.death_enabled = false;
        cfg.cloning_enabled = false;
        cfg.murder_enabled = false; // merge stays on: relabels particles + blends genomes
        cfg.lifecycle_interval_frames = 10;

        let mut sim = Sim::new(cfg.clone()); // GPU-side state (identical init to the CPU run)
        let mut gr = GpuRun::new(&sim).expect("gpu run");
        let mut cpu = Sim::new(cfg.clone()); // CPU reference, same seed -> same init

        const FRAMES: u64 = 120;
        let mut max_dx = 0.0f32;
        let mut nan = false;
        for f in 0..FRAMES {
            gr.step_frame(&mut sim).expect("gpu step");
            cpu.step();
            assert_eq!(sim.frame, cpu.frame);
            // RNG stream sync: health is pure-CPU on both sides -> bit-exact every frame.
            assert_eq!(sim.neuron_health, cpu.neuron_health, "RNG stream desync at frame {f}");
            for (a, b) in sim.particles.iter().zip(cpu.particles.iter()) {
                if !(a.x.is_finite() && a.y.is_finite() && a.vx.is_finite() && a.vy.is_finite()) {
                    nan = true;
                }
                max_dx = max_dx.max((a.x - b.x).abs()).max((a.y - b.y).abs());
            }
        }
        eprintln!("[mg4 sync] max |dx|={max_dx} alive_gpu={} alive_cpu={}", sim.brain.alive_count(), cpu.brain.alive_count());
        assert!(!nan, "GPU produced NaN/Inf");
        // Allowed ordering jitter; a structural desync (wrong upload cadence / missed event)
        // produces O(10+) position divergence.
        assert!(max_dx < 25.0, "GPU/CPU trajectories diverged too far: {max_dx}");
    }

    /// M-G4 plausibility with the FULL lifecycle (death + cloning + murder enabled): no NaNs
    /// anywhere, alive-brain count stays in range, and the run stays in the same neighborhood
    /// as a CPU run of the same config (similar, not identical — allowed jitter).
    #[test]
    fn mg4_gpu_run_full_lifecycle_no_nan() {
        let mut cfg = electrical_cfg(23);
        cfg.drift_enabled = true;
        cfg.drift_interval = 10;
        cfg.damage_enabled = true;
        cfg.neuron_damage_probability = 0.1;
        cfg.neuron_damage_duration = 6;
        cfg.capture_interval_frames = 20;
        cfg.death_enabled = true;
        cfg.death_metric_threshold = 0.35;
        cfg.death_sustained_ticks = 6;
        cfg.cloning_enabled = true;
        cfg.birth_sustained_ticks = 2;
        cfg.murder_enabled = true;
        cfg.lifecycle_interval_frames = 10;

        let mut sim = Sim::new(cfg.clone());
        let mut gr = GpuRun::new(&sim).expect("gpu run");
        let mut cpu = Sim::new(cfg.clone());

        const FRAMES: u64 = 150;
        let mut max_dx = 0.0f32;
        let mut sum_dx = 0.0f32;
        let mut nan = false;
        for _ in 0..FRAMES {
            gr.step_frame(&mut sim).expect("gpu step");
            cpu.step();
            for (a, b) in sim.particles.iter().zip(cpu.particles.iter()) {
                if !(a.x.is_finite() && a.y.is_finite() && a.vx.is_finite() && a.vy.is_finite()) {
                    nan = true;
                }
                let dx = (a.x - b.x).abs().max((a.y - b.y).abs());
                max_dx = max_dx.max(dx);
                sum_dx += dx;
            }
        }
        for v in sim.brain.genome.iter().chain(sim.brain.neuron_mods.iter()) {
            if !v.is_finite() { nan = true; }
        }
        eprintln!("[mg4 full] max |dx|={max_dx} mean |dx|={} alive_gpu={} alive_cpu={}", sum_dx / sim.particles.len() as f32, sim.brain.alive_count(), cpu.brain.alive_count());
        assert!(!nan, "GPU produced NaN/Inf under full lifecycle");
        let slots = (cfg.num_brains + cfg.num_clone_pool) as usize;
        assert!((1..=slots).contains(&sim.brain.alive_count()), "alive count out of range: {}", sim.brain.alive_count());
        // A broken re-upload path diverges O(100+); healthy jitter (incl. one-sided clones)
        // leaves the mean displacement small.
        assert!(sum_dx / (sim.particles.len() as f32) < 10.0, "full-lifecycle GPU/CPU divergence too large");
    }
}
