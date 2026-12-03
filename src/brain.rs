//! Brain layer: per-brain feed-forward nets + delta-rule learning, neuron capture/release,
//! and per-frame genome mutation.
//!
//! Genome layout (per brain slot, `GENOME_STRIDE` floats):
//!   [0..32)    needs: K=8 needs x {targetColor(u32-as-f32), setpoint, scale, gain}
//!   [32..1056) 1024-float weight budget (W1 col-major, W2 col-major, Wout row-major)
//!
//! Net shape (spec section 4.3 step 2, "H and depth formulas"): with S owned sense inputs
//! and M owned motor outputs, hidden width H is the largest integer in [1..=32] such that
//!   S*H + H*H + M*H <= WEIGHT_BUDGET(1024)
//! i.e. two hidden layers of width H (depth 2). Deterministic given (S, M).

use crate::config::Config;
use crate::particle::{Category, Particle, TypeBands};
use crate::rng::{gauss3, hash_u32, Rng};

pub const NEEDS_PER_BRAIN: usize = 8;
pub const FIELDS_PER_NEED: usize = 4;
pub const NEED_FLOATS: usize = NEEDS_PER_BRAIN * FIELDS_PER_NEED; // 32
pub const WEIGHT_BUDGET: usize = 1024;
pub const GENOME_STRIDE: usize = NEED_FLOATS + WEIGHT_BUDGET; // 1056
/// Sentinel for "no owner" in the ownership array.
pub const FREE: u32 = 0xFFFF_FFFF;

#[derive(Clone, Debug)]
pub struct BrainLayer {
    /// Number of brain slots = num_brains + num_clone_pool (clones relabel dormant pool).
    pub num_slots: usize,
    /// genome[slot * GENOME_STRIDE + ...]
    pub genome: Vec<f32>,
    /// owners[sense_local] and owners[num_sense + motor_local] -> owning brain slot or FREE.
    pub owners: Vec<u32>,
    /// Per-motor output of the last forward pass (neuronMods), indexed by motor local.
    pub neuron_mods: Vec<f32>,
    /// brainMetrics[slot * NEEDS_PER_BRAIN + i]
    pub brain_metrics: Vec<f32>,
    /// Which slots are currently alive (active brains).
    pub alive: Vec<bool>,
    /// Deterministic salt for hash-based mutation (per-run constant).
    mutate_seed: u32,
}

impl BrainLayer {
    pub fn new(cfg: &Config, _bands: &TypeBands, rng: &mut Rng) -> Self {
        let num_slots = (cfg.num_brains + cfg.num_clone_pool) as usize;
        let num_sense = cfg.num_sense_neurons as usize;
        let num_motor = cfg.num_neurons as usize;

        let mut genome = vec![0.0f32; num_slots * GENOME_STRIDE];
        for b in 0..num_slots {
            // Shuffled palette per brain.
            let mut palette: Vec<u32> = (0..cfg.num_types).collect();
            rng.shuffle(&mut palette);
            for k in 0..NEEDS_PER_BRAIN {
                let base = b * GENOME_STRIDE + k * FIELDS_PER_NEED;
                genome[base + 0] = palette[k % palette.len()] as f32; // targetColor
                genome[base + 1] = rng.range(0.3, 2.0); // setpoint
                genome[base + 2] = rng.range(0.3, 0.8); // scale
                genome[base + 3] = rng.range(0.5, 1.5); // gain
            }
            for w in 0..WEIGHT_BUDGET {
                genome[b * GENOME_STRIDE + NEED_FLOATS + w] = rng.range(-0.3, 0.3);
            }
        }

        let alive = (0..num_slots).map(|b| b < cfg.num_brains as usize).collect();
        let seed_const = cfg.seed.unwrap_or(0x9E37_79B9) as u32;

        BrainLayer {
            num_slots,
            genome,
            owners: vec![FREE; num_sense + num_motor],
            neuron_mods: vec![0.0f32; num_motor],
            brain_metrics: vec![0.0f32; num_slots * NEEDS_PER_BRAIN],
            alive,
            mutate_seed: seed_const,
        }
    }

    // ---- Genome accessors ---------------------------------------------------------
    #[inline]
    pub fn need_target(&self, b: usize, k: usize) -> u32 {
        self.genome[b * GENOME_STRIDE + k * FIELDS_PER_NEED + 0] as u32
    }
    #[inline]
    fn setpoint(&self, b: usize, k: usize) -> f32 {
        self.genome[b * GENOME_STRIDE + k * FIELDS_PER_NEED + 1]
    }
    #[inline]
    fn scale(&self, b: usize, k: usize) -> f32 {
        self.genome[b * GENOME_STRIDE + k * FIELDS_PER_NEED + 2]
    }
    #[inline]
    fn gain(&self, b: usize, k: usize) -> f32 {
        self.genome[b * GENOME_STRIDE + k * FIELDS_PER_NEED + 3]
    }

    // ---- Ownership helpers --------------------------------------------------------
    /// Owned sense locals (ascending) for brain slot b.
    fn owned_sense(&self, b: usize, num_sense: usize) -> Vec<usize> {
        let mut v = Vec::new();
        for s in 0..num_sense {
            if self.owners[s] == b as u32 {
                v.push(s);
            }
        }
        v
    }
    /// Owned motor locals (ascending) for brain slot b.
    fn owned_motor(&self, b: usize, num_sense: usize, num_motor: usize) -> Vec<usize> {
        let mut v = Vec::new();
        for m in 0..num_motor {
            if self.owners[num_sense + m] == b as u32 {
                v.push(m);
            }
        }
        v
    }

    /// Net hidden width H for (S inputs, M outputs).
    pub fn net_hidden(s: usize, m: usize) -> usize {
        let mut h = 1usize;
        for cand in 1..=32usize {
            if s * cand + cand * cand + m * cand <= WEIGHT_BUDGET {
                h = cand;
            } else {
                break;
            }
        }
        h
    }

    /// Per-frame brain step: gather inputs, forward pass, metrics, delta-rule learning.
    /// `type_to_idx` maps an integer type -> particle index (-1 if none).
    ///
    /// `disrupt` (C7): when true, inject deterministic per-(frame, motor) Gaussian noise into
    /// the owned motors' latent output (`neuron_mods`). The salt/seed MUST match brainStep.wgsl
    /// exactly (salt = frame*10000 + motor_local, seed = mutate_seed) so CPU and GPU stay
    /// bit-identical.
    pub fn step(
        &mut self,
        particles: &mut [Particle],
        type_to_idx: &[i32],
        cfg: &Config,
        bands: &TypeBands,
        frame: u64,
        disrupt: bool,
        stomach_attention: Option<&[f32]>,
    ) {
        let num_sense = cfg.num_sense_neurons as usize;
        let num_motor = cfg.num_neurons as usize;
        let nt = cfg.num_types;
        let area = cfg.sim_width * cfg.sim_height;
        // Matter approximation excludes the special bands (spec §4.2 / WGSL).
        let num_matter_approx = (cfg.total_particles()
            .saturating_sub(cfg.num_brains + cfg.num_neurons + cfg.num_sense_neurons)
            .max(1)) as f32;
        let u_r = cfg.urge_radius.max(1.0);
        let lr = cfg.brain_learn_rate;

        for b in 0..self.num_slots {
            if !self.alive[b] {
                continue;
            }
            let sense_list = self.owned_sense(b, num_sense);
            let motor_list = self.owned_motor(b, num_sense, num_motor);
            let s = sense_list.len();
            let m = motor_list.len();

            // Brain particle position (for metrics).
            let brain_type = bands.num_types + b as u32;
            let bi = type_to_idx.get(brain_type as usize).copied().unwrap_or(-1);
            if bi < 0 {
                continue;
            }
            let (bx, by) = (particles[bi as usize].x, particles[bi as usize].y);

            // ---- Input gather: x[j] = owned sense j's signal ----------------------
            let mut x = vec![0.0f32; s];
            for (j, &sl) in sense_list.iter().enumerate() {
                let stype = bands.sense_base() + sl as u32;
                let si = type_to_idx.get(stype as usize).copied().unwrap_or(-1);
                if si >= 0 {
                    x[j] = particles[si as usize].signal;
                }
            }

            // ---- Stomach attention boost on food-color senses ----------------------
            if let Some(attn) = stomach_attention {
                let b_att = attn.get(b).copied().unwrap_or(0.0);
                if b_att > 0.001 {
                    for (j, &sl) in sense_list.iter().enumerate() {
                        // Sense local index sl targets color (sl % num_types).
                        let target_color = (sl as u32) % cfg.num_types;
                        if target_color == cfg.food_color {
                            x[j] *= 1.0 + b_att;
                        }
                    }
                }
            }

            // ---- Forward pass -----------------------------------------------------
            let h = Self::net_hidden(s, m);
            let wbase = b * GENOME_STRIDE + NEED_FLOATS;
            let mut h1 = vec![0.0f32; h];
            for hi in 0..h {
                let mut acc = 0.0f32;
                for j in 0..s {
                    acc += self.genome[wbase + hi * s + j] * x[j]; // W1 col-major
                }
                h1[hi] = acc.tanh();
            }
            let mut h2 = vec![0.0f32; h];
            for hi in 0..h {
                let mut acc = 0.0f32;
                for j in 0..h {
                    acc += self.genome[wbase + s * h + hi * h + j] * h1[j]; // W2 col-major
                }
                h2[hi] = acc.tanh();
            }
            let out_base = wbase + s * h + h * h;
            for (mi, &ml) in motor_list.iter().enumerate() {
                let mut acc = 0.0f32;
                for hi in 0..h {
                    acc += self.genome[out_base + mi * h + hi] * h2[hi]; // Wout row-major
                }
                let val = acc.tanh().clamp(-1.0, 1.0);
                let mut out_val = val;
                if disrupt {
                    // C7: deterministic noise, bit-exact with brainStep.wgsl (see step() docs).
                    let salt = (frame as u32).wrapping_mul(10_000).wrapping_add(ml as u32);
                    out_val += gauss3(salt, self.mutate_seed) * cfg.rnn_disruption_magnitude;
                }
                // L1: one-shot signed kick at the configured frame (bit-exact with brainStep.wgsl).
                if cfg.latent_perturb_enabled && frame == cfg.latent_perturb_frame as u64 {
                    let sgn = if ml % 2 == 0 { 1.0 } else { -1.0 };
                    out_val += sgn * cfg.latent_perturb_magnitude;
                }
                self.neuron_mods[ml] = out_val;
            }

            // ---- Metrics per need -------------------------------------------------
            let expected_urge = num_matter_approx * std::f32::consts::PI * u_r * u_r / area / nt as f32;
            let mut sum_metric = 0.0f32;
            for k in 0..NEEDS_PER_BRAIN {
                let target = self.need_target(b, k);
                let count = Self::count_matter_within(particles, bands, target, bx, by, u_r);
                let metric = (count as f32) / expected_urge.max(0.001);
                self.brain_metrics[b * NEEDS_PER_BRAIN + k] = metric;
                sum_metric += metric;
            }
            let mean_metric = sum_metric / NEEDS_PER_BRAIN as f32;
            // Live brain signal := aggregate metric (used by lifecycle).
            particles[bi as usize].signal = mean_metric;

            // ---- Error + teach ----------------------------------------------------
            let mut sum_err = 0.0f32;
            for k in 0..NEEDS_PER_BRAIN {
                let sp = self.setpoint(b, k);
                let sc = self.scale(b, k).max(0.1);
                let gn = self.gain(b, k);
                let metric = self.brain_metrics[b * NEEDS_PER_BRAIN + k];
                let err = ((sp - metric) / sc).clamp(-1.0, 1.0) * gn;
                sum_err += err;
            }
            let teach = sum_err / NEEDS_PER_BRAIN as f32;

            // ---- Delta-rule learning ---------------------------------------------
            if lr > 0.0 && s > 0 && m > 0 && teach.abs() >= 0.001 {
                // Output layer: dWout[m][h] = lr * teach * h2[h]
                for (mi, _) in motor_list.iter().enumerate() {
                    for hi in 0..h {
                        let idx = out_base + mi * h + hi;
                        self.genome[idx] = (self.genome[idx] + lr * teach * h2[hi]).clamp(-2.0, 2.0);
                    }
                }
                // Hidden 2: dW2[h2][h1] = lr * teach * h1[h1]
                for hi in 0..h {
                    for j in 0..h {
                        let idx = wbase + s * h + hi * h + j;
                        self.genome[idx] = (self.genome[idx] + lr * teach * h1[j]).clamp(-2.0, 2.0);
                    }
                }
                // Hidden 1: dW1[h1][x] = lr * teach * x[x]
                for hi in 0..h {
                    for j in 0..s {
                        let idx = wbase + hi * s + j;
                        self.genome[idx] = (self.genome[idx] + lr * teach * x[j]).clamp(-2.0, 2.0);
                    }
                }
            }
        }
    }

    /// Count matter of `target` color within radius r of (bx,by) (plain euclidean).
    fn count_matter_within(
        particles: &[Particle],
        bands: &TypeBands,
        target: u32,
        bx: f32,
        by: f32,
        r: f32,
    ) -> u32 {
        let r2 = r * r;
        let mut c = 0u32;
        for p in particles.iter() {
            if p.type_u32() != target || bands.cat(p.type_u32()) != Category::Matter {
                continue;
            }
            let dx = p.x - bx;
            let dy = p.y - by;
            if dx * dx + dy * dy < r2 {
                c += 1;
            }
        }
        c
    }

    /// Nearest FREE sense (sense=true) or motor (sense=false) local index within capture
    /// radius of (bx,by), excluding the brain particle itself. None if none in range.
    fn nearest_free_local(
        &self,
        particles: &[Particle],
        type_to_idx: &[i32],
        bands: &TypeBands,
        brain_idx: usize,
        bx: f32,
        by: f32,
        cr2: f32,
        num_sense: usize,
        sense: bool,
    ) -> Option<usize> {
        let count = if sense { num_sense } else { self.owners.len() - num_sense };
        let mut best: Option<(usize, f32)> = None;
        for local in 0..count {
            let slot = if sense { local } else { num_sense + local };
            if self.owners[slot] != FREE {
                continue; // already owned
            }
            let stype = if sense {
                bands.sense_base() + local as u32
            } else {
                bands.motor_base() + local as u32
            };
            let pi = type_to_idx.get(stype as usize).copied().unwrap_or(-1);
            if pi < 0 || pi as usize == brain_idx {
                continue;
            }
            let dx = particles[pi as usize].x - bx;
            let dy = particles[pi as usize].y - by;
            let d2 = dx * dx + dy * dy;
            if d2 > cr2 {
                continue;
            }
            best = match best {
                Some((_, bd)) if d2 < bd => Some((local, d2)),
                None => Some((local, d2)),
                cur => cur,
            };
        }
        best.map(|(l, _)| l)
    }

    /// Neuron capture (spec section 4.5). Called every `capture_interval_frames`.
    pub fn capture(
        &mut self,
        particles: &[Particle],
        type_to_idx: &[i32],
        cfg: &Config,
        bands: &TypeBands,
    ) {
        let num_sense = cfg.num_sense_neurons as usize;
        let num_motor = cfg.num_neurons as usize;
        let cap = cfg.max_neurons_per_brain as usize;
        let capture_r = cfg.neuron_radius.max(1.0);
        let cr2 = capture_r * capture_r;

        for b in 0..self.num_slots {
            if !self.alive[b] {
                continue;
            }
            let brain_type = bands.num_types + b as u32;
            let bi = type_to_idx.get(brain_type as usize).copied().unwrap_or(-1);
            if bi < 0 {
                continue;
            }
            let (bx, by) = (particles[bi as usize].x, particles[bi as usize].y);

            // Sense: claim nearest free within radius if below cap.
            if self.owned_sense(b, num_sense).len() < cap {
                if let Some(best) =
                    self.nearest_free_local(particles, type_to_idx, bands, bi as usize, bx, by, cr2, num_sense, true)
                {
                    self.owners[best] = b as u32;
                }
            }
            // Motor: same.
            if self.owned_motor(b, num_sense, num_motor).len() < cap {
                if let Some(best) =
                    self.nearest_free_local(particles, type_to_idx, bands, bi as usize, bx, by, cr2, num_sense, false)
                {
                    self.owners[num_sense + best] = b as u32;
                }
            }
        }
    }

    /// Release all neurons owned by brain slot b (on death).
    pub fn release_brain(&mut self, b: usize) {
        for o in self.owners.iter_mut() {
            if *o == b as u32 {
                *o = FREE;
            }
        }
    }

    /// Per-frame genome mutation of needs (spec section 4.4). Hash-based, not from the stream.
    pub fn mutate_needs(&mut self, frame: u64) {
        for b in 0..self.num_slots {
            if !self.alive[b] {
                continue;
            }
            for k in 0..NEEDS_PER_BRAIN {
                let ch = 0.02 + 0.98 * hash_u32((b as u32).wrapping_mul(40).wrapping_add(k as u32));
                let base = b * GENOME_STRIDE + k * FIELDS_PER_NEED;
                let salt_sp = (frame * 1000 + b as u64 * 40 + k as u64) as u32;
                let salt_sc = salt_sp.wrapping_add(1);
                let salt_g = salt_sp.wrapping_add(2);

                self.genome[base + 1] = (self.genome[base + 1]
                    + gauss3(salt_sp, self.mutate_seed) * 0.005 * ch)
                    .clamp(0.1, 3.0);
                self.genome[base + 2] = (self.genome[base + 2]
                    * (1.0 + gauss3(salt_sc, self.mutate_seed) * 0.003 * ch))
                    .clamp(0.05, 2.0);
                self.genome[base + 3] = (self.genome[base + 3]
                    + gauss3(salt_g, self.mutate_seed) * 0.003 * ch)
                    .clamp(0.0, 3.0);
            }
        }
    }

    /// Re-point all of `loser`'s neurons to `survivor` (merge).
    pub fn repoint(&mut self, loser: usize, survivor: usize) {
        for o in self.owners.iter_mut() {
            if *o == loser as u32 {
                *o = survivor as u32;
            }
        }
    }

    /// Particle index of each brain slot's particle (-1 if none). Mirrors
    /// `Sim::build_type_to_idx` for the brain band only (first particle whose integer
    /// type equals `numTypes + b`). Used to feed the GPU (`brainIdx`) and recomputed at
    /// low frequency after lifecycle events.
    pub fn brain_particle_indices(particles: &[Particle], bands: &TypeBands) -> Vec<i32> {
        (0..bands.num_brains as usize)
            .map(|b| {
                let t = bands.num_types + b as u32;
                particles.iter().position(|p| p.type_u32() == t).map(|i| i as i32).unwrap_or(-1)
            })
            .collect()
    }

    /// Number of currently-alive brains.
    pub fn alive_count(&self) -> usize {
        self.alive.iter().filter(|&&a| a).count()
    }

    /// Utility (spec section 5): mean over needs of clamp(1 - |metric-setpoint|/scale, 0, 1).
    pub fn utility(&self, b: usize) -> f32 {
        let mut s = 0.0f32;
        for k in 0..NEEDS_PER_BRAIN {
            let sp = self.setpoint(b, k);
            let sc = self.scale(b, k).max(0.1);
            let m = self.brain_metrics[b * NEEDS_PER_BRAIN + k];
            s += (1.0 - (m - sp).abs() / sc).clamp(0.0, 1.0);
        }
        s / NEEDS_PER_BRAIN as f32
    }

    /// Mean metric across needs for brain slot b.
    pub fn mean_metric(&self, b: usize) -> f32 {
        let mut s = 0.0f32;
        for k in 0..NEEDS_PER_BRAIN {
            s += self.brain_metrics[b * NEEDS_PER_BRAIN + k];
        }
        s / NEEDS_PER_BRAIN as f32
    }

    /// Copy the whole genome of `src` into slot `dst`.
    pub fn copy_genome(&mut self, dst: usize, src: usize) {
        let s = self.genome[src * GENOME_STRIDE..(src + 1) * GENOME_STRIDE].to_vec();
        self.genome[dst * GENOME_STRIDE..(dst + 1) * GENOME_STRIDE].copy_from_slice(&s);
    }

    /// Blend genomes: survivor keeps its target colors; setpoint/scale/gain and all weights
    /// are linearly interpolated with weight `w` on the survivor (spec section 5, merge).
    pub fn blend_genome(&mut self, survivor: usize, loser: usize, w: f32) {
        let sbase = survivor * GENOME_STRIDE;
        let lbase = loser * GENOME_STRIDE;
        for k in 0..NEEDS_PER_BRAIN {
            let off = k * FIELDS_PER_NEED;
            // target color (off+0) stays the survivor's.
            self.genome[sbase + off + 1] = w * self.genome[sbase + off + 1] + (1.0 - w) * self.genome[lbase + off + 1];
            self.genome[sbase + off + 2] = w * self.genome[sbase + off + 2] + (1.0 - w) * self.genome[lbase + off + 2];
            self.genome[sbase + off + 3] = w * self.genome[sbase + off + 3] + (1.0 - w) * self.genome[lbase + off + 3];
        }
        for i in NEED_FLOATS..GENOME_STRIDE {
            self.genome[sbase + i] = w * self.genome[sbase + i] + (1.0 - w) * self.genome[lbase + i];
        }
    }

    /// Jitter a genome for cloning (spec section 5): setpoint +/-0.1, scale/gain +/-0.06,
    /// weights +/-0.05, all clamped to their canonical ranges.
    pub fn jitter_genome(&mut self, b: usize, rng: &mut Rng) {
        let base = b * GENOME_STRIDE;
        for k in 0..NEEDS_PER_BRAIN {
            let off = k * FIELDS_PER_NEED;
            self.genome[base + off + 1] = (self.genome[base + off + 1] + rng.range(-0.1, 0.1)).clamp(0.1, 3.0);
            self.genome[base + off + 2] = (self.genome[base + off + 2] + rng.range(-0.06, 0.06)).clamp(0.05, 2.0);
            self.genome[base + off + 3] = (self.genome[base + off + 3] + rng.range(-0.06, 0.06)).clamp(0.0, 3.0);
        }
        for i in NEED_FLOATS..GENOME_STRIDE {
            self.genome[base + i] = (self.genome[base + i] + rng.range(-0.05, 0.05)).clamp(-2.0, 2.0);
        }
    }
}
