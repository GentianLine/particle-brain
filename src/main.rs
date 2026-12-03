//! particle-brain CLI.
//!
//! Default is a **GPU** run that writes data files (manifest.json, gzipped state, telemetry.csv).
//! `--headless false` opens a separate live window rendering the run in real time on the GPU
//! (no TGUI, no PNG). Data files are written in both modes.

use clap::{Parser, Subcommand};
use particle_brain::config::Config;
use particle_brain::sim::Sim;
use particle_brain::writer::{DataMode, DataWriter};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "particle-brain", version, about = "Deterministic particle life + evolving neural brains (GPU)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the simulation on the GPU and write data files.
    Run(RunArgs),
    /// Print a config template to stdout (useful for agents to start from).
    Template,
}

#[derive(Parser)]
struct RunArgs {
    /// Path to a JSON config file. Omit to use built-in defaults.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Random seed. Omit to pick one at runtime (non-reproducible).
    #[arg(long)]
    seed: Option<u64>,
    /// Number of frames to run (overrides the config value).
    #[arg(long)]
    frames: Option<u32>,
    /// Output data directory.
    #[arg(long, default_value = "run_out")]
    out: String,
    /// Data mode: `full` or `morphology`.
    #[arg(long, default_value = "full")]
    mode: String,
    /// Print a progress line to stderr every N frames (0 = off).
    #[arg(long, default_value_t = 100)]
    verbose_every: u32,
    /// Headless run: capture data only, no live window [default: true]. Pass `--headless false`
    /// to open a separate live window that renders the run in real time on the GPU.
    #[arg(long, action = clap::ArgAction::Set, default_value = "true")]
    headless: bool,
    /// Comma-separated ABSOLUTE frame numbers to capture as PNG screenshots (e.g. "0,2500,5000").
    /// When non-empty, frame 0 and the final frame are always captured too. Empty/omitted = no
    /// screenshots (data files only). Requires a `gpu` build.
    #[arg(long)]
    key_frames: Option<String>,
    /// Square render size in pixels for key-frame screenshots [default: 900].
    #[arg(long, default_value_t = 900)]
    screenshot_size: u32,
}

fn load_config(path: &Option<PathBuf>) -> Result<Config, String> {
    match path {
        Some(p) => {
            let s = std::fs::read_to_string(p).map_err(|e| format!("read {}: {}", p.display(), e))?;
            serde_json::from_str(&s).map_err(|e| format!("parse {}: {}", p.display(), e))
        }
        None => Ok(Config::default()),
    }
}

/// Parse a comma-separated list of absolute frame numbers into an ordered set. When the list is
/// non-empty, frame 0 and the final frame (`total_frames - 1`) are always included too, so every
/// captured run has both endpoints. Frames >= total_frames are dropped.
fn parse_key_frames(s: &Option<String>, total_frames: u64) -> std::collections::BTreeSet<u64> {
    let mut set = std::collections::BTreeSet::new();
    if let Some(list) = s {
        for tok in list.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            if let Ok(f) = t.parse::<u64>() {
                if f < total_frames {
                    set.insert(f);
                }
            }
        }
    }
    if !set.is_empty() && total_frames > 0 {
        set.insert(0);
        set.insert(total_frames - 1);
    }
    set
}

/// Render the current GPU particle buffer offscreen into a square RGBA texture and write it as a
/// PNG under `<out_dir>/screenshots/frame_<frame>.png`. Returns Ok(true) on success.
#[cfg(feature = "gpu")]
fn capture_png(
    run: &particle_brain::gpu::GpuRun,
    render: &mut particle_brain::gpu::render::GpuRender,
    cfg: &Config,
    size: u32,
    out_dir: &str,
    frame: u64,
) -> Result<bool, String> {
    use wgpu::{
        CommandEncoderDescriptor, Extent3d, MapMode, Origin3d, TextureAspect, TexelCopyBufferInfo,
        TexelCopyBufferLayout, TexelCopyTextureInfo,
    };
    let device = &run.ctx.device;
    let queue = &run.ctx.queue;
    let w = size.max(16);
    let h = size.max(16);

    let (tex, view) = particle_brain::gpu::render::GpuRender::create_offscreen(device, w, h);
    // Fit the whole sim into the square (same camera as the live window / preview).
    let scale = (w as f32 / cfg.sim_width).min(h as f32 / cfg.sim_height);

    let mut enc = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
    render.draw(&mut enc, queue, cfg, &view, w, h, scale, 0.0, 0.0);

    // bytes-per-row must respect COPY_BYTES_PER_ROW_ALIGNMENT (256); pad the row stride.
    let align = 256u32;
    let bpr = ((w * 4 + align - 1) / align) * align;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("screenshot-readback"),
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
    device
        .poll(wgpu::PollType::Wait { submission_index: Some(sub), timeout: None })
        .map_err(|e| format!("poll: {}", e))?;

    let mapped = staging.slice(0..).get_mapped_range();
    // Compact out the 256-byte row padding -> tight w*4 rows for the PNG writer.
    let mut rgba: Vec<u8> = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let row_start = (y as u64 * bpr as u64) as usize;
        rgba.extend_from_slice(&mapped[row_start..row_start + (w * 4) as usize]);
    }
    drop(mapped);

    let path = format!("{}/screenshots/frame_{:06}.png", out_dir, frame);
    particle_brain::png::write_rgba_png(&path, w, h, &rgba).map_err(|e| e.to_string())?;
    Ok(true)
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.cmd {
        Cmd::Template => {
            let cfg = Config::default();
            let json = serde_json::to_string_pretty(&cfg).map_err(|e| e.to_string())?;
            println!("{}", json);
            Ok(())
        }
        Cmd::Run(args) => {
            let mut cfg = load_config(&args.config)?;
            if let Some(s) = args.seed {
                cfg.seed = Some(s);
            }
            if let Some(f) = args.frames {
                cfg.frames = f;
            }

            // Live real-time window (non-headless): a separate GPU window that renders each frame
            // in real time. Blocks until the window is closed; data files are still written.
            if !args.headless {
                #[cfg(all(feature = "gpu", feature = "live"))]
                {
                    return particle_brain::gpu::window::run_live(cfg)
                        .map_err(|e| format!("live window: {}", e));
                }
                #[cfg(not(all(feature = "gpu", feature = "live")))]
                {
                    let _ = cfg;
                    return Err(
                        "the live window requires a GPU build with the `live` feature (cargo build --features live)"
                            .to_string(),
                    );
                }
            }

            let mode = match args.mode.as_str() {
                "full" => DataMode::Full,
                "morphology" => DataMode::Morphology,
                other => return Err(format!("unknown mode '{}' (use full|morphology)", other)),
            };

            eprintln!(
                "particle-brain: num_particles={} types={} brains={} neurons={} sense={} pool={}",
                cfg.num_particles, cfg.num_types, cfg.num_brains, cfg.num_neurons,
                cfg.num_sense_neurons, cfg.num_clone_pool
            );

            let mut sim = Sim::new(cfg.clone());
            let seed = sim.seed;
            eprintln!(
                "particle-brain: seed={} out={}/ mode={}",
                seed, args.out, args.mode
            );

            let mut writer = DataWriter::new(&args.out, &cfg, seed, mode)
                .map_err(|e| format!("init data dir: {}", e))?;

            let frames = cfg.frames;
            // Sample the sim state at each sampling tick (data files only — no PNG/video).
            let mut on_sample = |s: &Sim, _idx: u32| { writer.sample(s); };

            #[cfg(feature = "gpu")]
            {
                use particle_brain::gpu::render::GpuRender;

                let mut gpu_run = particle_brain::gpu::GpuRun::new(&sim)
                    .map_err(|e| format!("gpu init: {}", e))?;
                eprintln!("particle-brain: GPU backend: {}", gpu_run.ctx.adapter_name);

                // ---- key-frame screenshot capture (offscreen render -> PNG) ----
                let mut shot_targets = parse_key_frames(&args.key_frames, frames as u64);
                let size = args.screenshot_size.max(16);
                let mut shot_render: Option<GpuRender> = None;
                if !shot_targets.is_empty() {
                    let render = GpuRender::new(
                        &gpu_run.ctx.device,
                        &gpu_run.ctx.queue,
                        gpu_run.g().particles_buffer(),
                        &cfg,
                        wgpu::TextureFormat::Rgba8Unorm,
                    )
                    .map_err(|e| format!("build screenshot renderer: {}", e))?;
                    shot_render = Some(render);
                    eprintln!(
                        "particle-brain: capturing {} key-frame screenshots @{}px -> {}/screenshots/",
                        shot_targets.len(), size, args.out
                    );
                }
                let mut captured: Vec<u64> = Vec::new();

                let mut sample_idx = 0u32;
                for _ in 0..frames {
                    // Key-frame capture BEFORE stepping (matches the sampling cadence), so the PNG
                    // corresponds to this frame's pre-step state.
                    if !shot_targets.is_empty() && shot_targets.contains(&sim.frame) {
                        if let Some(render) = shot_render.as_mut() {
                            match capture_png(&gpu_run, render, &cfg, size, &args.out, sim.frame) {
                                Ok(true) => captured.push(sim.frame),
                                Ok(false) => {}
                                Err(e) => eprintln!("particle-brain: screenshot frame {}: {}", sim.frame, e),
                            }
                        }
                        shot_targets.remove(&sim.frame);
                    }

                    // Sample BEFORE stepping, exactly like `Sim::run`.
                    if sim.frame % sim.cfg.sampling_interval.max(1) as u64 == 0 {
                        on_sample(&sim, sample_idx);
                        sample_idx += 1;
                    }
                    gpu_run.step_frame(&mut sim).map_err(|e| format!("gpu frame {}: {}", sim.frame, e))?;
                    if args.verbose_every > 0 && sim.frame % args.verbose_every as u64 == 0 {
                        eprintln!(
                            "frame {}  alive_brains={}  matter={}",
                            sim.frame,
                            sim.brain.alive_count(),
                            sim.matter_count()
                        );
                    }
                }

                // Record which key-frames were actually captured (for the harness / provenance).
                if !captured.is_empty() {
                    let kf = serde_json::json!({
                        "size_px": size,
                        "frames": captured,
                        "dir": "screenshots",
                        "naming": "frame_%06d.png",
                    });
                    let _ = std::fs::write(
                        std::path::Path::new(&args.out).join("screenshots").join("keyframes.json"),
                        serde_json::to_string_pretty(&kf).unwrap_or_default(),
                    );
                }
            }
            #[cfg(not(feature = "gpu"))]
            {
                if args.key_frames.as_deref().map(str::trim).filter(|s| !s.is_empty()).is_some() {
                    eprintln!("particle-brain: note: --key-frames needs a `gpu` build; no screenshots captured (CPU path).");
                }
                sim.run(frames, &mut on_sample, args.verbose_every);
            }

            eprintln!(
                "particle-brain: done. frames={} alive_brains={} matter={} final_hash={:016x}",
                sim.frame,
                sim.brain.alive_count(),
                sim.matter_count(),
                sim.state_hash()
            );
            Ok(())
        }
    }
}
