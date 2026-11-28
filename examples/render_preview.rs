//! Renders one live GPU frame offscreen (no window) and writes it to `render_preview.png`,
//! then prints per-neuron samples so the neuron look can be verified:
//!   - motor/sense bodies are tinted by the hue of the matter they work with
//!   - each has a golden center dot (matching the brain gold)
//!
//! Build+run:  cargo run --release --features gpu --example render_preview
use particle_brain::config::Config;
use particle_brain::gpu::render::GpuRender;
use particle_brain::gpu::GpuRun;
use particle_brain::sim::Sim;
use wgpu::{
    CommandEncoderDescriptor, Extent3d, MapMode, Origin3d, TextureAspect, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TexelCopyTextureInfo,
};

/// hsl -> rgb in [0,1], matching the WGSL `hsl`.
fn hsl(h: f32, s: f32, l: f32) -> (f32, f32, f32) {
    let hue = (h % 1.0) * 6.0;
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((hue % 2.0) - 1.0).abs());
    let m = l - c / 2.0;
    let rgb = if hue < 1.0 {
        (c, x, 0.0)
    } else if hue < 2.0 {
        (x, c, 0.0)
    } else if hue < 3.0 {
        (0.0, c, x)
    } else if hue < 4.0 {
        (0.0, x, c)
    } else if hue < 5.0 {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };
    (rgb.0 + m, rgb.1 + m, rgb.2 + m)
}

fn px(data: &[u8], bpr: usize, w: u32, h: u32, x: i64, y: i64) -> (u8, u8, u8) {
    let cx = x.clamp(0, w as i64 - 1);
    let cy = y.clamp(0, h as i64 - 1);
    let i = (cy as usize) * bpr + (cx as usize) * 4;
    (data[i], data[i + 1], data[i + 2])
}

fn main() -> std::io::Result<()> {
    // Clean isolated scene: sparse matter, one brain, no clone pool (so the brain draw range
    // does not spill into motor slots), so each neuron's new look reads unambiguously.
    let mut cfg = Config::default();
    cfg.seed = Some(42);
    cfg.num_particles = 120;
    cfg.num_types = 6;
    cfg.num_brains = 2;
    cfg.num_neurons = 16;
    cfg.num_sense_neurons = 16;
    cfg.num_clone_pool = 8;
    cfg.sim_width = 300.0;
    cfg.sim_height = 300.0;

    let mut sim = Sim::new(cfg.clone());
    let mut run = GpuRun::new(&sim).expect("gpu init");
    let steps: u32 = std::env::var("PB_STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(150);
    for _ in 0..steps {
        run.step_frame(&mut sim).expect("step frame");
    }

    let w = 960u32;
    let h = 960u32;
    let device = &run.ctx.device;
    let queue = &run.ctx.queue;
    let (tex, view) = GpuRender::create_offscreen(device, w, h);
    let mut render = GpuRender::new(
        device,
        queue,
        run.g().particles_buffer(),
        &cfg,
        wgpu::TextureFormat::Rgba8Unorm,
    )
    .expect("build render pipeline");

    let scale = (w as f32 / cfg.sim_width).min(h as f32 / cfg.sim_height);
    let mut enc = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    render.draw(&mut enc, queue, &cfg, &view, w, h, scale, 0.0, 0.0);

    let align = 256u32;
    let bpr = ((w * 4 + align - 1) / align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("preview-readback"),
        size: (h as u64) * bpr as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    enc.copy_texture_to_buffer(
        TexelCopyTextureInfo {
            texture: &tex, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All,
        },
        TexelCopyBufferInfo {
            buffer: &staging,
            layout: TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: None },
        },
        Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    let sub = queue.submit([enc.finish()]);
    staging.slice(..).map_async(MapMode::Read, |_| {});
    device.poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None }).expect("poll");
    let data: Vec<u8> = staging.slice(0..).get_mapped_range().to_vec();

    // Count real gold (brain/dot ~ (255,209,89)) — should be ~ (#brains + #motors + #senses) dots.
    let mut tg = 0usize;
    for y in 0..h {
        for x in 0..w {
            let i = (y as usize) * bpr as usize + (x as usize) * 4;
            let r = data[i] as i32;
            let g = data[i + 1] as i32;
            let b = data[i + 2] as i32;
            if r > 205 && g > 190 && b > 150 && b < 236 && (r - b) > 18 {
                tg += 1;
            }
        }
    }
    eprintln!("[preview] gold_pixels={} (expect ~{} dots: {} brain + {} motor + {} sense)",
        tg, cfg.num_brains + cfg.num_neurons + cfg.num_sense_neurons,
        cfg.num_brains, cfg.num_neurons, cfg.num_sense_neurons);

    // Type-space bases (brain band is num_brains + num_clone_pool wide; clones relabel dormant).
    let mbase = cfg.num_types + cfg.num_brains + cfg.num_clone_pool;
    let sbase = mbase + cfg.num_neurons;
    for p in &sim.particles {
        let t = p.type_u32() as i64;
        let is_motor = (t as u32) >= mbase && (t as u32) < sbase;
        let is_sense = (t as u32) >= sbase && (t as u32) < sbase + cfg.num_sense_neurons;
        if !(is_motor || is_sense) {
            continue;
        }
        let local_i = if is_motor { t - mbase as i64 } else { t - sbase as i64 };
        let hue = (local_i as f32) / cfg.num_types as f32;
        let sig = p.signal.clamp(0.0, 1.0);
        let (cx, cy) = screen(cfg.sim_width, cfg.sim_height, w, h, scale, p.x, p.y);
        let (vis, rsim) = if is_motor { (2.1f32, 3.0 + 5.0 * sig) } else { (1.3f32, 2.0 + 5.0 * sig) };
        let rc = rsim * scale * vis;
        let center = px(&data, bpr as usize, w, h, cx as i64, cy as i64);
        let ring = px(&data, bpr as usize, w, h, (cx + 0.72 * rc) as i64, cy as i64);
        let body_hsl = if is_motor { hsl(hue, 0.85, 0.60) } else { hsl(hue, 0.80, 0.52) };
        let tag = if is_motor { "MOTOR" } else { "SENSE" };
        eprintln!(
            "  [{}] local={} x={:.1} y={:.1} scr=({:.0},{:.0}) sig={:.2} center=({:3},{:3},{:3}) ring@0.72rc=({:3},{:3},{:3}) expect_body~({:.0},{:.0},{:.0})",
            tag, local_i, p.x, p.y, cx, cy, sig, center.0, center.1, center.2, ring.0, ring.1, ring.2,
            body_hsl.0 * 255.0, body_hsl.1 * 255.0, body_hsl.2 * 255.0
        );
    }

    // Pixel-grid dump around the FIRST motor (see colored body + golden dot).
    for p in &sim.particles {
        if p.type_u32() != mbase {
            continue;
        }
        let (cx, cy) = screen(cfg.sim_width, cfg.sim_height, w, h, scale, p.x, p.y);
        eprintln!("[GRID] first motor center=({:.0},{:.0})", cx, cy);
        for gy in (-34..=34).step_by(2) {
            let mut line = String::from("    ");
            for gx in (-34..=34).step_by(2) {
                let c = px(&data, bpr as usize, w, h, cx as i64 + gx, cy as i64 + gy);
                let (r, g, b) = (c.0 as i32, c.1 as i32, c.2 as i32);
                let ch = if r > 205 && g > 190 && b > 150 && b < 236 && (r - b) > 18 {
                    'G' // bone dot / brain
                } else if r.max(g).max(b) < 40 {
                    '.'
                } else {
                    'c'
                };
                line.push(ch);
            }
            eprintln!("{}", line);
        }
        break;
    }

    write_png("render_preview.png", w, h, &data)?;
    eprintln!("[preview] wrote render_preview.png ({}x{})", w, h);
    Ok(())
}

fn screen(sim_w: f32, sim_h: f32, w: u32, h: u32, scale: f32, x: f32, y: f32) -> (f32, f32) {
    let cx = w as f32 * 0.5 + (x - sim_w * 0.5) * scale;
    let cy = h as f32 * 0.5 - (y - sim_h * 0.5) * scale;
    (cx, cy)
}

fn write_png(path: &str, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr: Vec<u8> = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(6); // color type RGBA
    ihdr.push(0);
    ihdr.push(0);
    ihdr.push(0);
    push_chunk(&mut out, b"IHDR", &ihdr)?;

    let mut raw = Vec::with_capacity((w * 4 + 1) as usize * h as usize);
    for y in 0..h {
        raw.push(0u8); // filter: none
        let row = &rgba[(y as usize * w as usize * 4)..((y + 1) as usize * w as usize * 4)];
        raw.extend_from_slice(row);
    }
    use std::io::Write;
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&raw)?;
    let comp = enc.finish()?;
    push_chunk(&mut out, b"IDAT", &comp)?;
    push_chunk(&mut out, b"IEND", &[])?;
    std::fs::write(path, &out)?;
    Ok(())
}

fn push_chunk(out: &mut Vec<u8>, type_: &[u8], data: &[u8]) -> std::io::Result<()> {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(type_);
    out.extend_from_slice(data);
    let mut buf = Vec::new();
    buf.extend_from_slice(type_);
    buf.extend_from_slice(data);
    out.extend_from_slice(&crc32(&buf));
    Ok(())
}

fn crc32(data: &[u8]) -> [u8; 4] {
    let mut table = [0u32; 256];
    for i in 0..256 {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        table[i] = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = (crc >> 8) ^ table[((crc as u8) ^ b) as usize];
    }
    (crc ^ 0xFFFF_FFFF).to_be_bytes()
}
