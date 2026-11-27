//! particle-brain CLI.
//!
//! Headless run (default): `particle-brain run --config x.json --seed 7 --frames 600`.
//! Produces a data dir with manifest.json, gzipped state files, and telemetry.csv;
//! optionally PNG screenshots and an MP4 video.

use clap::{Parser, Subcommand};
use particle_brain::config::Config;
use particle_brain::sim::Sim;
use particle_brain::video::VideoRecorder;
use particle_brain::writer::{DataMode, DataWriter};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "particle-brain", version, about = "Deterministic particle life + evolving neural brains")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the simulation headless and write data files.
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
    /// Write a PNG screenshot of each sampled frame to <out>/screenshots/.
    #[arg(long)]
    screenshots: bool,
    /// Record an MP4 video (via ffmpeg) at the given fps. `--video` alone uses 30 fps.
    #[arg(long, num_args = 0..=1, default_missing_value = "30")]
    video: Option<u32>,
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
                "particle-brain: seed={} out={}/ mode={} screenshots={} video={:?}",
                seed, args.out, args.mode, args.screenshots, args.video
            );

            let out_dir = PathBuf::from(&args.out);
            let shot_dir = out_dir.join("screenshots");
            let mut writer = DataWriter::new(&args.out, &cfg, seed, mode)
                .map_err(|e| format!("init data dir: {}", e))?;

            // Optional video recorder (spawned before the loop so frame 0 is captured).
            let mut video: Option<VideoRecorder> = match args.video {
                Some(fps) => {
                    let path = out_dir.join("video.mp4");
                    Some(
                        VideoRecorder::new(&path, &sim, fps)
                            .map_err(|e| format!("spawn ffmpeg ({}): is it installed?", e))?,
                    )
                }
                None => None,
            };

            let frames = cfg.frames;
            sim.run(frames, &mut |s: &Sim, idx: u32| {
                writer.sample(s);
                if args.screenshots {
                    let _ = std::fs::create_dir_all(&shot_dir);
                    let p = shot_dir.join(format!("frame_{:06}.png", idx));
                    if let Err(e) = s.screenshot_png(&p) {
                        eprintln!("screenshot {}: {}", p.display(), e);
                    }
                }
                if let Some(v) = video.as_mut() {
                    if let Err(e) = v.push_frame(s) {
                        eprintln!("video frame {}: {}", idx, e);
                    }
                }
            }, args.verbose_every);

            if let Some(v) = video {
                v.finish().map_err(|e| format!("finalize video: {}", e))?;
                eprintln!("particle-brain: wrote {} ({} frames)", out_dir.join("video.mp4").display(), cfg.frames.div_ceil(cfg.sampling_interval.max(1)));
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
