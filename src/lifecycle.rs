//! Lifecycle: death -> murder -> merge -> clone, run once per lifecycle tick
//! (default every 30 frames ~ 500ms @ 60fps). A particle killed in an earlier phase is
//! excluded from later phases this tick.

use crate::brain::BrainLayer;
use crate::config::Config;
use crate::particle::{Particle, TypeBands};
use crate::rng::Rng;
use std::collections::BTreeMap;

/// Per-pair sustained-proximity counter key (a<b packed into u64).
fn pair_key(a: usize, b: usize) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    (lo as u64) << 32 | hi as u64
}

#[derive(Default)]
pub struct Lifecycle {
    /// Sustained low-utility ticks per brain slot.
    death_ticks: Vec<u32>,
    /// Sustained high-metric ticks per brain slot.
    birth_ticks: Vec<u32>,
    /// Sustained proximity tick count per (a,b) pair for merge.
    merge_state: BTreeMap<u64, u32>,
}

impl Lifecycle {
    pub fn new(num_slots: usize) -> Self {
        Lifecycle {
            death_ticks: vec![0u32; num_slots],
            birth_ticks: vec![0u32; num_slots],
            merge_state: BTreeMap::new(),
        }
    }

    /// Power of a brain particle (spec section 5): signal + 0.1*|control|.
    #[inline]
    fn power(p: &Particle) -> f32 {
        p.signal + 0.1 * p.control.abs()
    }

    pub fn tick(
        &mut self,
        particles: &mut [Particle],
        brain: &mut BrainLayer,
        bands: &TypeBands,
        cfg: &Config,
        rng: &mut Rng,
    ) {
        let dormant = bands.dormant_type();

        // Collect alive brain slots (ascending) with their particle index + utility.
        let mut alive_brains: Vec<(usize, usize)> = Vec::new(); // (slot, particle idx)
        for b in 0..brain.num_slots {
            if !brain.alive[b] {
                continue;
            }
            let t = bands.num_types + b as u32;
            let mut pi = -1i32;
            for (i, p) in particles.iter().enumerate() {
                if p.type_u32() == t && brain_alive_particle(p) {
                    pi = i as i32;
                    break;
                }
            }
            if pi >= 0 {
                alive_brains.push((b, pi as usize));
            }
        }

        // ---------------- DEATH ----------------
        if cfg.death_enabled {
            for &(b, pi) in alive_brains.iter() {
                let u = brain.utility(b);
                if u < cfg.death_metric_threshold {
                    self.death_ticks[b] = self.death_ticks[b].saturating_add(1);
                } else {
                    self.death_ticks[b] = 0;
                }
                if self.death_ticks[b] >= cfg.death_sustained_ticks {
                    kill_brain(particles, brain, bands, b, pi, dormant);
                }
            }
        }

        // Re-collect survivors (death may have removed some).
        let alive = collect_alive(particles, brain, bands);
        let idx_of = |b: usize| -> Option<usize> { alive.iter().find(|(s, _)| *s == b).map(|(_, i)| *i) };

        // ---------------- MURDER (immediate) ----------------
        if cfg.murder_enabled {
            let mr2 = cfg.murder_radius * cfg.murder_radius;
            let mut dead: Vec<usize> = Vec::new();
            for wi in 0..alive.len() {
                for wj in (wi + 1)..alive.len() {
                    let (a, ia) = alive[wi];
                    let (b_, ib) = alive[wj];
                    if dead.contains(&a) || dead.contains(&b_) {
                        continue;
                    }
                    let pa = &particles[ia];
                    let pb = &particles[ib];
                    let dx = pa.x - pb.x;
                    let dy = pa.y - pb.y;
                    if dx * dx + dy * dy > mr2 {
                        continue;
                    }
                    let pow_a = Self::power(pa);
                    let pow_b = Self::power(pb);
                    if (pow_a - pow_b).abs() > cfg.murder_power_margin {
                        let weaker_slot = if pow_a < pow_b { a } else { b_ };
                        let weaker_idx = if pow_a < pow_b { ia } else { ib };
                        kill_brain(particles, brain, bands, weaker_slot, weaker_idx, dormant);
                        dead.push(weaker_slot);
                    }
                }
            }
        }

        // Re-collect after murder.
        let alive2 = collect_alive(particles, brain, bands);
        let _ = idx_of;

        // ---------------- MERGE (sustained) ----------------
        if cfg.merge_enabled {
            let mr2 = cfg.merge_radius * cfg.merge_radius;
            let mut current: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
            for wi in 0..alive2.len() {
                for wj in (wi + 1)..alive2.len() {
                    let (a, ia) = alive2[wi];
                    let (b_, ib) = alive2[wj];
                    let dx = particles[ia].x - particles[ib].x;
                    let dy = particles[ia].y - particles[ib].y;
                    if dx * dx + dy * dy <= mr2 {
                        current.insert(pair_key(a, b_), (a, b_));
                    }
                }
            }
            // Drop pairs no longer in range.
            for key in self.merge_state.keys().cloned().collect::<Vec<u64>>() {
                if !current.contains_key(&key) {
                    self.merge_state.remove(&key);
                }
            }
            // Increment (or start) sustained counters; collect those that reached threshold.
            let mut to_merge: Vec<(usize, usize)> = Vec::new();
            for (key, (a, b_)) in &current {
                if let Some(c) = self.merge_state.get_mut(key) {
                    *c += 1;
                } else {
                    self.merge_state.insert(*key, 1);
                }
                if self.merge_state[key] >= cfg.merge_sustained_ticks {
                    to_merge.push((*a, *b_));
                }
            }
            // Perform merges (re-resolve indices after each; relabeling shifts only the loser).
            for (a, b_) in to_merge {
                if !brain.alive[a] || !brain.alive[b_] {
                    continue;
                }
                let alive_now = collect_alive(particles, brain, bands);
                let ia = alive_now.iter().find(|(s, _)| *s == a).map(|(_, i)| *i);
                let ib = alive_now.iter().find(|(s, _)| *s == b_).map(|(_, i)| *i);
                if let (Some(ia), Some(ib)) = (ia, ib) {
                    do_merge(particles, brain, bands, a, ia, b_, ib, dormant);
                    self.merge_state.remove(&pair_key(a, b_));
                }
            }
        }

        // Re-collect after merge.
        let alive3 = collect_alive(particles, brain, bands);

        // ---------------- CLONE (sustained) ----------------
        if cfg.cloning_enabled {
            for &(b, pi) in alive3.iter() {
                let metric = particles[pi].signal; // live aggregate metric
                if metric > cfg.clone_metric_threshold {
                    self.birth_ticks[b] = self.birth_ticks[b].saturating_add(1);
                } else {
                    self.birth_ticks[b] = 0;
                }
                if self.birth_ticks[b] >= cfg.birth_sustained_ticks && brain.alive[b] {
                    // Need a free clone-pool slot + a dormant particle to relabel.
                    let new_slot = find_free_brain_slot(brain, bands);
                    let dorm_idx = find_dormant_particle(particles, bands);
                    if let (Some(nslot), Some(dpi)) = (new_slot, dorm_idx) {
                        do_clone(
                            particles, brain, bands, cfg, rng,
                            b, pi, nslot, dpi, dormant,
                        );
                        self.birth_ticks[b] = 0; // halving enforces rate limit
                    }
                }
            }
        }
    }
}

fn brain_alive_particle(_p: &Particle) -> bool {
    true
}

/// Collect (slot, particle_idx) for all alive brains, ascending slot.
fn collect_alive(particles: &[Particle], brain: &BrainLayer, bands: &TypeBands) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for b in 0..brain.num_slots {
        if !brain.alive[b] {
            continue;
        }
        let t = bands.num_types + b as u32;
        for (i, p) in particles.iter().enumerate() {
            if p.type_u32() == t {
                v.push((b, i));
                break;
            }
        }
    }
    v
}

fn find_free_brain_slot(brain: &BrainLayer, _bands: &TypeBands) -> Option<usize> {
    // Any non-alive brain slot can host a clone (a dead initial brain's slot is reusable).
    for b in 0..brain.num_slots {
        if !brain.alive[b] {
            return Some(b);
        }
    }
    None
}

fn find_dormant_particle(particles: &[Particle], bands: &TypeBands) -> Option<usize> {
    let d = bands.dormant_type();
    particles.iter().position(|p| p.type_u32() == d)
}

/// Mark a brain dead: relabel its particle to the dormant sentinel, free neurons, reset counters.
fn kill_brain(
    particles: &mut [Particle],
    brain: &mut BrainLayer,
    _bands: &TypeBands,
    b: usize,
    pi: usize,
    dormant: u32,
) {
    if !brain.alive[b] {
        return;
    }
    particles[pi].particle_type = dormant as f32;
    particles[pi].signal = 0.0;
    particles[pi].control = 0.0;
    brain.release_brain(b);
    brain.alive[b] = false;
}

/// Merge two brains: higher-utility survives, genomes blended, loser's neurons re-pointed.
fn do_merge(
    particles: &mut [Particle],
    brain: &mut BrainLayer,
    bands: &TypeBands,
    a: usize,
    ia: usize,
    b: usize,
    ib: usize,
    dormant: u32,
) {
    let ua = brain.utility(a);
    let ub = brain.utility(b);
    let (survivor, si, loser, li) = if ua >= ub { (a, ia, b, ib) } else { (b, ib, a, ia) };
    let w = ua / (ua + ub).max(1e-6); // weight for survivor's genome
    brain.blend_genome(survivor, loser, w);
    brain.repoint(loser, survivor);
    particles[si].signal = particles[si].signal.max(particles[li].signal);
    kill_brain(particles, brain, bands, loser, li, dormant);
}

/// Clone: relabel a dormant pool particle to a free brain slot with a jittered genome,
/// place it near the parent, conserve metric mass (parent halved).
fn do_clone(
    particles: &mut [Particle],
    brain: &mut BrainLayer,
    bands: &TypeBands,
    cfg: &Config,
    rng: &mut Rng,
    parent: usize,
    pi: usize,
    nslot: usize,
    dpi: usize,
    dormant: u32,
) {
    let pp = &particles[pi];

    // Place child at random angle, distance U[0.3,0.6]*urgeRadius from parent.
    let ang = rng.range(0.0, std::f32::consts::TAU);
    let dist = rng.range(0.3, 0.6) * cfg.urge_radius.max(1.0);
    let cx = pp.x + (ang.cos() * dist).clamp(-cfg.sim_width, cfg.sim_width);
    let cy = pp.y + (ang.sin() * dist).clamp(-cfg.sim_height, cfg.sim_height);

    // Velocity impulse in direction angle + U[-0.5,0.5].
    let va = ang + rng.range(-0.5, 0.5);
    let vx = cfg.clone_impulse * va.cos();
    let vy = cfg.clone_impulse * va.sin();

    let child_type = (bands.num_types + nslot as u32) as f32;
    particles[dpi].x = cx;
    particles[dpi].y = cy;
    particles[dpi].vx = vx;
    particles[dpi].vy = vy;
    particles[dpi].particle_type = child_type;
    particles[dpi].signal = 0.0;
    particles[dpi].control = 0.0;

    // Genome: copy parent then jitter (spec section 5).
    brain.copy_genome(nslot, parent);
    brain.jitter_genome(nslot, rng);

    // Metric mass conservation: parent halved, child gets the other half.
    let m = particles[pi].signal;
    particles[pi].signal = m * 0.5;
    particles[dpi].signal = m * 0.5;

    brain.alive[nslot] = true;
    let _ = dormant;
}
