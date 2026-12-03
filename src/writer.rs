//! Data output: manifest.json, gzipped per-frame state files (.pbz), and a telemetry CSV.
//!
//! Two capture modes (both gzip-compressed):
//!   * `Full`        - the complete particle array (11 f32 x N) each sampled frame.
//!   * `Morphology`  - a per-type spatial density grid (grid_n x grid_n u16 counts, matter only)
//!                     plus every special (brain/neuron/sense) as an exact point, plus the full
//!                     brain config. Preserves morphology (where each color is) + all brain state;
//!                     loses exact per-matter-particle positions/velocities.
//!
//! Binary layout (little-endian), after a 4-byte magic "PBZ1":
//!   u32 frame, u32 num_particles, then mode-specific body, then the shared brain block:
//!     u32 num_brain_slots, f32 genome[slots*1056], u32 owners_len, u32 owners[],
//!     f32 brain_metrics[slots*K], f32 neuron_mods[num_motor], f32 health[num_motor].

use crate::brain::{GENOME_STRIDE, NEEDS_PER_BRAIN};
use crate::config::Config;
use crate::particle::Category;
use crate::sim::Sim;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde::Serialize;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

pub enum DataMode {
    Full,
    Morphology,
}

#[derive(Serialize)]
struct Manifest {
    software_version: String,
    seed: u64,
    git_hash: String,
    timestamp_unix: u64,
    data_mode: String,
    config: Config,
}

pub struct DataWriter {
    dir: PathBuf,
    mode: DataMode,
    csv: BufWriter<File>,
    sample_idx: u32,
    grid_n: u32,
}

impl DataWriter {
    pub fn new(run_dir: &str, cfg: &Config, seed: u64, mode: DataMode) -> std::io::Result<Self> {
        let dir = PathBuf::from(run_dir);
        fs::create_dir_all(&dir)?;
        fs::create_dir_all(dir.join("screenshots"))?;

        // manifest.json
        let git_hash = git_head();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let manifest = Manifest {
            software_version: env!("CARGO_PKG_VERSION").to_string(),
            seed,
            git_hash,
            timestamp_unix: ts,
            data_mode: match mode {
                DataMode::Full => "full".to_string(),
                DataMode::Morphology => "morphology".to_string(),
            },
            config: cfg.clone(),
        };
        let mf = File::create(dir.join("manifest.json"))?;
        let mut mw = BufWriter::new(mf);
        serde_json::to_writer_pretty(&mut mw, &manifest)?;
        mw.flush()?;

        // telemetry.csv header
        let csv_path = dir.join("telemetry.csv");
        let cf = File::create(&csv_path)?;
        let mut cw = BufWriter::new(cf);
        writeln!(cw, "frame,matter_count,alive_brains,mean_speed,entropy,total_drive,clone_pool_left")?;
        cw.flush()?;

        Ok(DataWriter {
            dir,
            mode,
            csv: cw,
            sample_idx: 0,
            grid_n: 64,
        })
    }

    pub fn run_dir(&self) -> &PathBuf {
        &self.dir
    }

    fn write_state(&mut self, sim: &Sim) -> std::io::Result<()> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"PBZ1");
        push_u32(&mut buf, sim.frame as u32);
        push_u32(&mut buf, sim.particles.len() as u32);

        match self.mode {
            DataMode::Full => {
                for p in &sim.particles {
                    let arr: [f32; 11] = [
                        p.x, p.y, p.vx, p.vy, p.particle_type, p.control, p.signal,
                        p.goal_b, p.drive_target, p.drive_scale, p.drive_gain,
                    ];
                    for v in arr {
                        push_f32(&mut buf, v);
                    }
                }
            }
            DataMode::Morphology => {
                let n = self.grid_n as usize;
                let nt = sim.cfg.num_types as usize;
                // per-type density grid (matter only)
                let mut grid = vec![0u16; nt * n * n];
                for p in &sim.particles {
                    if sim.bands.cat(p.type_u32()) != Category::Matter {
                        continue;
                    }
                    let t = p.type_u32() as usize;
                    let gx = ((p.x / sim.cfg.sim_width * n as f32) as usize).clamp(0, n - 1);
                    let gy = ((p.y / sim.cfg.sim_height * n as f32) as usize).clamp(0, n - 1);
                    grid[t * n * n + gy * n + gx] = grid[t * n * n + gy * n + gx].saturating_add(1);
                }
                push_u32(&mut buf, self.grid_n);
                for c in &grid {
                    buf.extend_from_slice(&c.to_le_bytes());
                }
                // specials as exact points
                let mut specials: Vec<(u32, f32, f32)> = Vec::new();
                for p in &sim.particles {
                    match sim.bands.cat(p.type_u32()) {
                        Category::Brain | Category::Neuron | Category::Sense => {
                            specials.push((p.type_u32(), p.x, p.y));
                        }
                        _ => {}
                    }
                }
                push_u32(&mut buf, specials.len() as u32);
                for (t, x, y) in &specials {
                    push_u32(&mut buf, *t);
                    push_f32(&mut buf, *x);
                    push_f32(&mut buf, *y);
                }
            }
        }

        // shared brain block
        push_u32(&mut buf, sim.brain.num_slots as u32);
        for v in &sim.brain.genome {
            push_f32(&mut buf, *v);
        }
        push_u32(&mut buf, sim.brain.owners.len() as u32);
        for o in &sim.brain.owners {
            push_u32(&mut buf, *o);
        }
        for v in &sim.brain.brain_metrics {
            push_f32(&mut buf, *v);
        }
        for v in &sim.brain.neuron_mods {
            push_f32(&mut buf, *v);
        }
        for v in &sim.neuron_health {
            push_f32(&mut buf, *v);
        }
        // C8 logging (D1/A1/D2): per-frame disruption/blockage event flags. Appended at the END
        // of the brain block so files written before this change (without these two floats)
        // still parse — the Python reader detects their presence by remaining byte count.
        push_f32(&mut buf, sim.disrupt_log);
        push_f32(&mut buf, sim.blockage_log);

        // Metabolic state block (stomachs + plants). Present when stomachs_enabled.
        if sim.stomach_plant.enabled() {
            let nsp = (sim.cfg.num_stomachs + sim.cfg.num_plants) as u32;
            push_u32(&mut buf, nsp);
            // Per-stomach: hunger, 0, eat_cooldown, 0 (4 floats each)
            for s in 0..sim.cfg.num_stomachs as usize {
                push_f32(&mut buf, sim.stomach_plant.hunger[s]);
                push_f32(&mut buf, 0.0); // reserved
                push_f32(&mut buf, sim.stomach_plant.eat_cooldown[s] as f32);
                push_f32(&mut buf, 0.0); // reserved
            }
            // Per-plant: stored, signal, seed_timer, 0 (4 floats each)
            for p in 0..sim.cfg.num_plants as usize {
                push_f32(&mut buf, sim.stomach_plant.plant_stored[p]);
                push_f32(&mut buf, 0.0); // signal (stored/capacity computed at read time)
                push_f32(&mut buf, sim.stomach_plant.seed_timer[p] as f32);
                push_f32(&mut buf, 0.0); // reserved
            }
            // Eaten flags for all matter particles.
            let eaten_len = sim.cfg.num_particles;
            push_u32(&mut buf, eaten_len);
            for &e in &sim.stomach_plant.eaten {
                push_f32(&mut buf, e);
            }
        } else {
            // Write a zero marker so the Python parser can detect absence.
            push_u32(&mut buf, 0);
        }

        // gzip to state_XXXXXX.pbz
        let path = self.dir.join(format!("state_{:06}.pbz", self.sample_idx));
        let f = File::create(&path)?;
        let mut enc = GzEncoder::new(f, Compression::default());
        enc.write_all(&buf)?;
        enc.finish()?;
        Ok(())
    }

    fn append_telemetry(&mut self, sim: &Sim) -> std::io::Result<()> {
        let matter = sim.matter_count();
        let alive = sim.brain.alive_count() as u32;
        let mean_speed = mean_matter_speed(sim);
        let entropy = type_cell_entropy(sim, 32);
        let total_drive: f32 = sim
            .brain
            .neuron_mods
            .iter()
            .zip(sim.neuron_health.iter())
            .filter(|(_, &h)| h >= 0.5)
            .map(|(&m, _)| m.abs())
            .sum();
        let pool_left = sim
            .particles
            .iter()
            .filter(|p| sim.bands.cat(p.type_u32()) == Category::Dormant)
            .count() as u32;
        writeln!(
            self.csv,
            "{},{},{},{:.6},{:.6},{:.6},{}",
            sim.frame, matter, alive, mean_speed, entropy, total_drive, pool_left
        )?;
        self.csv.flush()?;
        Ok(())
    }
}

impl DataWriter {
    /// Record one sampled frame (state file + telemetry row).
    pub fn sample(&mut self, sim: &Sim) {
        let _ = self.write_state(sim);
        let _ = self.append_telemetry(sim);
        self.sample_idx += 1;
    }
}

// ---- metric helpers -------------------------------------------------------------

fn mean_matter_speed(sim: &Sim) -> f32 {
    let mut s = 0.0f32;
    let mut c = 0u32;
    for p in &sim.particles {
        if sim.bands.cat(p.type_u32()) == Category::Matter {
            s += (p.vx * p.vx + p.vy * p.vy).sqrt();
            c += 1;
        }
    }
    if c == 0 {
        0.0
    } else {
        s / c as f32
    }
}

/// Shannon entropy (bits) over type x cell occupancy of matter on an `n`x`n` grid.
fn type_cell_entropy(sim: &Sim, n: usize) -> f64 {
    let nt = sim.cfg.num_types as usize;
    let mut counts = vec![0u32; nt * n * n];
    let total = sim.matter_count() as f64;
    if total == 0.0 {
        return 0.0;
    }
    for p in &sim.particles {
        if sim.bands.cat(p.type_u32()) != Category::Matter {
            continue;
        }
        let t = p.type_u32() as usize;
        let gx = ((p.x / sim.cfg.sim_width * n as f32) as usize).clamp(0, n - 1);
        let gy = ((p.y / sim.cfg.sim_height * n as f32) as usize).clamp(0, n - 1);
        counts[t * n * n + gy * n + gx] += 1;
    }
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let pr = (c as f64) / total;
            h -= pr * pr.log2();
        }
    }
    h
}

// ---- byte helpers ---------------------------------------------------------------

#[inline]
fn push_u32(b: &mut Vec<u8>, v: u32) {
    b.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn push_f32(b: &mut Vec<u8>, v: f32) {
    b.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn git_head() -> String {
    if let Ok(out) = std::process::Command::new("git").args(["rev-parse", "HEAD"]).output() {
        if out.status.success() {
            return String::from_utf8_lossy(&out.stdout).trim().to_string();
        }
    }
    "unknown".to_string()
}

// Re-export for the state-file layout doc/tests.
pub const GENOME_STRIDE_PUB: usize = GENOME_STRIDE;
pub const NEEDS_PER_BRAIN_PUB: usize = NEEDS_PER_BRAIN;
