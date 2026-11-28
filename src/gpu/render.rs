//! GPU render pass (feature `gpu`): draws the canonical particle buffer into a layered 2D view.
//!
//! One instanced draw per category in fixed overdraw order (sense shadow -> matter -> motor ->
//! brain), so no depth buffer is needed. The particle buffer is read through a storage binding;
//! quads are generated procedurally in the vertex shader, so no vertex buffers are required — just
//! one bind group (uniform + particle storage). A camera (zoom `scale` + pan offset) is applied
//! per-frame via the uniform block.

use crate::config::Config;
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingResource, Buffer, BufferDescriptor, BufferUsages, CommandEncoder,
    PipelineLayoutDescriptor, RenderPipeline, RenderPipelineDescriptor, ShaderStages, TextureView,
};

const WGSL_RENDER: &str = include_str!("../../assets/gpu/render.wgsl");

/// Uniform stride (bytes) per category slot; the whole struct is 48 bytes, padded to 256.
const UNIFORM_SLOT: u64 = 256;
const N_CATS: usize = 4; // sense, matter, motor, brain

/// Render uniform block — mirrors `RenderOpts` in render.wgsl (12 f32, repr(C) == 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RenderOpts {
    u_sim_w: f32,
    u_sim_h: f32,
    u_tex_w: f32,
    u_tex_h: f32,
    u_num_types: f32,
    u_particle_size: f32,
    u_cat: f32,
    u_type_offset: f32,
    u_band_count: f32,
    u_scale: f32,
    u_off_x: f32,
    u_off_y: f32,
}

/// Per-category draw descriptor: which particle-index range to instanced-draw and the band base.
#[derive(Clone, Copy, Debug)]
struct CatDraw {
    cat: f32,
    first: u32,
    count: u32,
    type_offset: f32,
    band_count: f32,
}

fn category_draws(cfg: &Config) -> [CatDraw; N_CATS] {
    let np = cfg.num_particles;
    let nb = cfg.num_brains;
    let nm = cfg.num_neurons;
    let ns = cfg.num_sense_neurons;

    // Global ARRAY-index bases. Layout is [matter][brains][motors][senses][clone pool], so the
    // neuron index bases are np+nb and np+nb+nm (the clone pool sits at the END, not here).
    let motor_idx = np + nb;
    let sense_idx = motor_idx + nm;
    // TYPE-space offsets (particle_type values). The vertex shader derives
    // `local = floor(type) - type_offset`, so this MUST be the type-space base (NOT the
    // array-index base), or every neuron clips out. Note the brain band in TYPE space is
    // num_brains + num_clone_pool wide (clones relabel dormant particles into those slots),
    // so motors/senses start after that.
    let motor_ty = cfg.num_types + cfg.num_brains + cfg.num_clone_pool;
    let sense_ty = motor_ty + nm;

    [
        CatDraw { cat: 0.0, first: sense_idx, count: ns, type_offset: sense_ty as f32, band_count: ns as f32 }, // SENSE (bottom)
        CatDraw { cat: 1.0, first: 0, count: np, type_offset: 0.0, band_count: cfg.num_types as f32 },            // MATTER
        CatDraw { cat: 2.0, first: motor_idx, count: nm, type_offset: motor_ty as f32, band_count: nm as f32 },   // MOTOR
        // BRAIN (top): draw ONLY the initial-brain slots [np, np+num_brains). The clone pool
        // lives at the END of the array (never here), so sizing this by brain_band would spill
        // into the first `num_clone_pool` motor neurons and paint them as gold hexagons.
        CatDraw { cat: 3.0, first: np, count: cfg.num_brains, type_offset: cfg.num_types as f32, band_count: cfg.num_brains as f32 }, // BRAIN (top)
    ]
}

/// The GPU render engine for one (particle buffer, color format) pair.
pub struct GpuRender {
    pipeline: RenderPipeline,
    bg: BindGroup,
    uniforms: Buffer,
    draws: [CatDraw; N_CATS],
}

impl GpuRender {
    /// Build the render pipeline + bind group for `particles` (the canonical GPU particle
    /// buffer) rendered into a `format` target.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        particles: &Buffer,
        cfg: &Config,
        format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(WGSL_RENDER)),
        });

        // Bind group 0: [0] uniform (one 256-byte slot; dynamic offset selects the category),
        // [1] particle storage (read-only).
        let bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("render-bgl"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT | ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("render-layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("render-pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[], // no vertex buffers; quads are generated from instance index
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let uniforms = device.create_buffer(&BufferDescriptor {
            label: Some("render-uniforms"),
            size: UNIFORM_SLOT * (N_CATS as u64),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = device.create_bind_group(&BindGroupDescriptor {
            label: Some("render-bg"),
            layout: &bgl,
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    // Bind one 256-byte slot; the dynamic offset selects which of the 4 category
                    // slots (offsets 0/256/512/768) is active for this draw.
                    resource: BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &uniforms,
                        offset: 0,
                        size: std::num::NonZero::new(UNIFORM_SLOT),
                    }),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: particles,
                        offset: 0,
                        size: None, // whole particle buffer
                    }),
                },
            ],
        });

        let draws = category_draws(cfg);
        let mut r = Self { pipeline, bg, uniforms, draws };
        // Seed the uniform buffer (harmless; draw() rewrites it every frame).
        r.write_uniforms(queue, cfg, 1u32, 1u32, 1.0, 0.0, 0.0);
        Ok(r)
    }

    /// (Re)write the four per-category uniform slots, baking in the current camera. One
    /// host->device copy total (not per frame/draw). Called every frame by `draw`.
    fn write_uniforms(
        &mut self,
        queue: &wgpu::Queue,
        cfg: &Config,
        tex_w: u32,
        tex_h: u32,
        scale: f32,
        off_x: f32,
        off_y: f32,
    ) {
        let mut bytes = Vec::with_capacity((UNIFORM_SLOT * (N_CATS as u64)) as usize);
        for d in self.draws.iter() {
            let o = RenderOpts {
                u_sim_w: cfg.sim_width,
                u_sim_h: cfg.sim_height,
                u_tex_w: tex_w as f32,
                u_tex_h: tex_h as f32,
                u_num_types: cfg.num_types as f32,
                u_particle_size: cfg.particle_size,
                u_cat: d.cat,
                u_type_offset: d.type_offset,
                u_band_count: d.band_count,
                u_scale: scale,
                u_off_x: off_x,
                u_off_y: off_y,
            };
            let ptr = &o as *const RenderOpts as *const u8;
            bytes.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, std::mem::size_of::<RenderOpts>()) });
            // pad to slot boundary
            while bytes.len() % (UNIFORM_SLOT as usize) != 0 {
                bytes.push(0);
            }
        }
        queue.write_buffer(&self.uniforms, 0, &bytes);
    }

    /// Render one frame into `view` (size w x h), applying the camera (zoom `scale`, pan offset).
    pub fn draw(
        &mut self,
        encoder: &mut CommandEncoder,
        queue: &wgpu::Queue,
        cfg: &Config,
        view: &TextureView,
        w: u32,
        h: u32,
        scale: f32,
        off_x: f32,
        off_y: f32,
    ) {
        self.write_uniforms(queue, cfg, w, h, scale, off_x, off_y);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("render-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.012, g: 0.012, b: 0.02, a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_pipeline(&self.pipeline);
        for (i, d) in self.draws.iter().enumerate() {
            if d.count == 0 {
                continue;
            }
            let offset = (i as u32) * (UNIFORM_SLOT as u32);
            pass.set_bind_group(0, &self.bg, &[offset]);
            // 4 procedural vertices (triangle strip), instanced over this category's slice.
            // gl_InstanceIndex spans [first, first+count) == the particle index range.
            pass.draw(0..4, d.first..d.first + d.count);
        }
    }

    /// Create a standalone offscreen texture + view for headless render verification (no window).
    pub fn create_offscreen(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("render-offscreen"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    }
}
