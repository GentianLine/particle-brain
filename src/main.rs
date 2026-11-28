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
                let mut gpu_run = particle_brain::gpu::GpuRun::new(&sim)
                    .map_err(|e| format!("gpu init: {}", e))?;
                eprintln!("particle-brain: GPU backend: {}", gpu_run.ctx.adapter_name);
                let mut sample_idx = 0u32;
                for _ in 0..frames {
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
            }
            #[cfg(not(feature = "gpu"))]
            {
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
