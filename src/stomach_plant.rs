//! Stomachs & Plants: metabolic cycle (eat -> waste -> seed -> food).
//!
//! See `docs/stomachs-and-plants.md` for the full design spec.
//! This module handles:
//! - Force computation (stomach-food, plant-food, brain-stomach, self-repel)
//! - Eating pass (stomach consumes food within radius)
//! - Seeding pass (plant absorbs eaten food, releases as active seed)
//! - Brain adjacency effects (attention boost, motor gain, sense sensitivity)
//!
//! ## Integration points in `Sim::step`:
//! ```text
//!  7. compute_forces  (+ stomach/plant/food force blocks — add here)
//!  9. advance         (+ plant friction override)
//! 10. **stomach_plant::eat_and_seed**  (NEW: after advance, before lifecycle)
//! ```

use crate::config::Config;
use crate::particle::{Particle, TypeBands};
use crate::rng::Rng;
use crate::spatial::Binned;

const PI: f32 = std::f32::consts::PI;
const MIN_DIST2: f32 = 0.0001;

/// State for the metabolic system. Allocated once in `Sim::new`, mutated per-frame.
pub struct StomachPlantState {
    /// Eaten flags: 0.0 = active food, 1.0 = eaten by stomach (inert), 2.0 = held by plant.
    /// Length = num_particles (matter only; index by matter particle index).
    pub eaten: Vec<f32>,
    /// Per-stomach hunger (repurposed from particle.control field — read directly).
    /// This is a convenience cache; the source of truth is the particle's `control` float.
    /// Length = num_stomachs.
    pub hunger: Vec<f32>,
    /// Per-plant stored food count (repurposed from particle.control).
    /// Length = num_plants.
    pub plant_stored: Vec<f32>,
    /// Per-plant seed release timer (frames until next release; 0 = ready).
    /// Length = num_plants.
    pub seed_timer: Vec<u32>,
    /// Per-stomach eat cooldown (frames until can eat again; 0 = ready).
    /// Length = num_stomachs.
    pub eat_cooldown: Vec<u32>,
    // Cached type boundaries for O(1) category checks without needing &Config.
    plant_base: u32,
    plant_end: u32,
    stomach_base: u32,
    /// Plant friction factor (velocity retention per frame; 0.95 = very sticky).
    pub plant_friction: f32,
}

impl StomachPlantState {
    pub fn new(cfg: &Config) -> Self {
        let ns = if cfg.stomachs_enabled { cfg.num_stomachs as usize } else { 0 };
        let np = if cfg.stomachs_enabled { cfg.num_plants as usize } else { 0 };

        let stomach_base = if cfg.stomachs_enabled {
            // We need bands here, but StomachPlantState::new is called with just &Config.
            // The type layout: dormant_type + 1 = num_types + num_brains(+clone_pool) + num_neurons + num_sense + 1
            // But we don't have bands here. We'll use a placeholder and set it in Sim::new.
            0u32
        } else {
            0u32
        };

        StomachPlantState {
            eaten: vec![0.0f32; cfg.num_particles as usize],
            hunger: vec![0.5f32; ns],       // start at half-hunger
            plant_stored: vec![0.0f32; np],
            seed_timer: vec![0u32; np],     // all ready to release immediately
            eat_cooldown: vec![0u32; ns],   // all ready to eat immediately
            stomach_base,
            plant_base: 0,
            plant_end: 0,
            plant_friction: cfg.plant_friction_factor,
        }
    }

    /// Set the type boundaries after bands are known (called from Sim::new).
    pub fn set_type_bounds(&mut self, bands: &TypeBands, cfg: &Config) {
        if !cfg.stomachs_enabled {
            return;
        }
        self.stomach_base = bands.dormant_type() + 1;
        self.plant_base = self.stomach_base + cfg.num_stomachs;
        self.plant_end = self.plant_base + cfg.num_plants;
    }

    /// Whether the metabolic system is active.
    pub fn enabled(&self) -> bool {
        !self.eaten.is_empty() && self.hunger.len() > 0
    }

    /// Check if a type value falls in the plant band (O(1), no config needed).
    #[inline]
    pub fn is_plant(&self, t: u32) -> bool {
        self.enabled() && t >= self.plant_base && t < self.plant_end
    }

    /// Check if a type value falls in the stomach band.
    #[inline]
    pub fn is_stomach(&self, t: u32) -> bool {
        self.enabled() && t >= self.stomach_base && t < self.stomach_base + (self.hunger.len() as u32)
    }
}

/// Compute stomach/plant/food forces and add them to the force accumulator.
/// Called from within `physics::compute_forces` (or as a separate pass after it).
pub fn compute_metabolic_forces(
    particles: &[Particle],
    binned: &Binned,
    grid: &crate::spatial::Grid,
    bands: &TypeBands,
    cfg: &Config,
    state: &StomachPlantState,
    fx: &mut [f32],
    fy: &mut [f32],
) {
    if !state.enabled() {
        return;
    }

    let n = particles.len();
    let sub = grid.sub as i32;
    let half_w = grid.sim_width * 0.5;
    let half_h = grid.sim_height * 0.5;
    let wrapping = grid.wrap;
    let eff_w = grid.eff_w() as i32;
    let eff_h = grid.eff_h() as i32;


    let food_color = cfg.food_color;
    let num_brains = cfg.num_brains as u32;
    let brain_lo = bands.num_types;
    let brain_hi = brain_lo + num_brains;

    for k in 0..n {
        let p = &particles[k];
        let my_type = p.type_u32();

        // Determine what this particle is.
        let is_stomach = state.is_stomach(my_type);
        let is_plant = state.is_plant(my_type);
        let is_food = my_type == food_color && (k as u32) < cfg.num_particles;
        let is_brain = my_type >= brain_lo && my_type < brain_hi;

        if !is_stomach && !is_plant && !is_food && !is_brain {
            continue;
        }

        // Skip eaten food for force computation (it's inert).
        if is_food && state.eaten[k] != 0.0 {
            continue;
        }

        let px = p.x;
        let py = p.y;
        let (bx0, by0) = grid.bin_id(px, py);

        let bx_lo = if wrapping { bx0 - sub } else { (bx0 - sub).max(0) };
        let bx_hi = if wrapping { bx0 + sub } else { (bx0 + sub).min(eff_w - 1) };
        let by_lo = if wrapping { by0 - sub } else { (by0 - sub).max(0) };
        let by_hi = if wrapping { by0 + sub } else { (by0 + sub).min(eff_h - 1) };

        for bin_x in bx_lo..=bx_hi {
            let real_bx = if wrapping {
                if bin_x < 0 { bin_x + eff_w } else if bin_x >= eff_w { bin_x - eff_w } else { bin_x }
            } else {
                bin_x
            };
            for bin_y in by_lo..=by_hi {
                let real_by = if wrapping {
                    if bin_y < 0 { bin_y + eff_h } else if bin_y >= eff_h { bin_y - eff_h } else { bin_y }
                } else {
                    bin_y
                };
                let bin_index = (real_by * eff_w + real_bx) as usize;
                let start = binned.offsets[bin_index] as usize;
                let end = binned.offsets[bin_index + 1] as usize;
                for j in start..end {
                    if j == k {
                        continue;
                    }
                    let q = &binned.sorted[j];
                    let q_type = q.type_u32();

                    // Skip dormant.
                    if q_type >= bands.dormant_type() && !state.is_stomach(q_type) && !state.is_plant(q_type) {
                        continue;
                    }

                    let mut rx = q.x - px;
                    let mut ry = q.y - py;
                    if wrapping {
                        if rx >= half_w { rx -= grid.sim_width; } else if rx <= -half_w { rx += grid.sim_width; }
                        if ry >= half_h { ry -= grid.sim_height; } else if ry <= -half_h { ry += grid.sim_height; }
                    }
                    let d2 = rx * rx + ry * ry;
                    if d2 < MIN_DIST2 {
                        continue;
                    }
                    let dist = d2.sqrt();
                    let inv = 1.0 / dist;

                    let q_is_stomach = state.is_stomach(q_type);
                    let q_is_plant = state.is_plant(q_type);
                    let q_idx = binned.order[j] as usize;
                    let q_is_food = q_type == food_color && (q_idx as u32) < cfg.num_particles;
                    let q_is_brain = q_type >= brain_lo && q_type < brain_hi;

                    // ---- 4.2 Stomach <-> Food: mutual weak attraction -----------------
                    if is_stomach && q_is_food {
                        if state.eaten[q_idx] == 0.0 && dist < cfg.stomach_food_range {
                            let t = dist / cfg.stomach_food_range;
                            let w = cfg.stomach_food_strength * (1.0 - t) * (1.0 - t);
                            fx[k] += rx * inv * w;  // toward food
                            fy[k] += ry * inv * w;
                        }
                    }

                    // ---- 4.3 Plant <-> Food: food attracted to plants -----------------
                    if is_food && q_is_plant {
                        if dist < cfg.plant_food_range {
                            let t = dist / cfg.plant_food_range;
                            let w = cfg.plant_food_strength * (1.0 - t) * (1.0 - t);
                            fx[k] += rx * inv * w;  // toward plant (food only moves)
                            fy[k] += ry * inv * w;
                        }
                    }

                    // ---- 4.4 Plant <-> Stomach: mutual repulsion, cubic falloff -------
                    if is_stomach && q_is_plant {
                        if dist < cfg.plant_stomach_range {
                            let t = dist / cfg.plant_stomach_range;
                            let w = cfg.plant_stomach_strength * (1.0 - t) * (1.0 - t) * (1.0 - t);
                            fx[k] -= rx * inv * w;  // away from plant
                            fy[k] -= ry * inv * w;
                        }
                    }
                    if is_plant && q_is_stomach {
                        if dist < cfg.plant_stomach_range {
                            let t = dist / cfg.plant_stomach_range;
                            let w = cfg.plant_stomach_strength * (1.0 - t) * (1.0 - t) * (1.0 - t);
                            fx[k] -= rx * inv * w;  // away from stomach
                            fy[k] -= ry * inv * w;
                        }
                    }

                    // ---- 4.5 Brain <-> Stomach: two-regime force ----------------------
                    if is_brain && q_is_stomach {
                        let d = dist;
                        if d < cfg.brain_stomach_repel_range {
                            let t = d / cfg.brain_stomach_repel_range;
                            let w = -cfg.brain_stomach_repel_strength * (1.0 - t);
                            fx[k] += rx * inv * w;  // negative = away from stomach
                            fy[k] += ry * inv * w;
                        } else if d < cfg.brain_stomach_attract_range {
                            let u = (d - cfg.brain_stomach_repel_range) / (cfg.brain_stomach_attract_range - cfg.brain_stomach_repel_range);
                            let w = cfg.brain_stomach_attract_strength * (u * PI).sin();
                            fx[k] += rx * inv * w;  // toward stomach
                            fy[k] += ry * inv * w;
                        }
                    }
                    if is_stomach && q_is_brain {
                        let d = dist;
                        if d < cfg.brain_stomach_repel_range {
                            let t = d / cfg.brain_stomach_repel_range;
                            let w = -cfg.brain_stomach_repel_strength * (1.0 - t);
                            fx[k] += rx * inv * w;  // away from brain (mirror)
                            fy[k] += ry * inv * w;
                        } else if d < cfg.brain_stomach_attract_range {
                            let u = (d - cfg.brain_stomach_repel_range) / (cfg.brain_stomach_attract_range - cfg.brain_stomach_repel_range);
                            let w = cfg.brain_stomach_attract_strength * (u * PI).sin();
                            fx[k] += rx * inv * w;  // toward brain (mirror)
                            fy[k] += ry * inv * w;
                        }
                    }

                    // ---- 4.6 Self-repel: same-category soft repel --------------------
                    if is_stomach && q_is_stomach {
                        if dist < cfg.self_repel_range {
                            let t = dist / cfg.self_repel_range;
                            let w = cfg.self_repel_strength * (1.0 - t) * (1.0 - t);
                            fx[k] -= rx * inv * w;  // away from other stomach
                            fy[k] -= ry * inv * w;
                        }
                    }
                    if is_plant && q_is_plant {
                        if dist < cfg.self_repel_range {
                            let t = dist / cfg.self_repel_range;
                            let w = cfg.self_repel_strength * (1.0 - t) * (1.0 - t);
                            fx[k] -= rx * inv * w;  // away from other plant
                            fy[k] -= ry * inv * w;
                        }
                    }

                    // ---- Food particle: attracted by stomachs -----------------------
                    if is_food && q_is_stomach {
                        if dist < cfg.stomach_food_range {
                            let t = dist / cfg.stomach_food_range;
                            let w = cfg.stomach_food_strength * (1.0 - t) * (1.0 - t);
                            fx[k] += rx * inv * w;  // toward stomach
                            fy[k] += ry * inv * w;
                        }
                    }
                }
            }
        }
    }
}

/// Eating + seeding pass. Called after `advance` (positions are final), before lifecycle.
/// Mutates: `state.eaten`, particle velocities, stomach/plant state fields.
pub fn eat_and_seed(
    particles: &mut [Particle],
    _bands: &TypeBands,
    cfg: &Config,
    state: &mut StomachPlantState,
    rng: &mut Rng,
) {
    if !state.enabled() {
        return;
    }

    let food_color = cfg.food_color;
    let num_matter = cfg.num_particles as usize;
    let stomach_base_idx = (cfg.num_particles + cfg.num_brains + cfg.num_neurons + cfg.num_sense_neurons) as usize;
    let plant_base_idx = stomach_base_idx + cfg.num_stomachs as usize;

    // Phase 1: Hunger decay
    for i in 0..state.hunger.len() {
        state.hunger[i] = (state.hunger[i] - cfg.stomach_hunger_decay).max(0.0);
        // Sync back to particle control field.
        particles[stomach_base_idx + i].control = state.hunger[i];
    }

    // Phase 2: Stomach eating (iterate stomachs in index order)
    for s in 0..cfg.num_stomachs as usize {
        let s_idx = stomach_base_idx + s;

        // Cooldown check.
        if state.eat_cooldown[s] > 0 {
            state.eat_cooldown[s] -= 1;
            continue;
        }

        // Hunger gate.
        if state.hunger[s] < cfg.stomach_hunger_threshold {
            continue;
        }

        // Find nearest non-eaten food within stomach_radius.
        let sx = particles[s_idx].x;
        let sy = particles[s_idx].y;
        let r2 = cfg.stomach_radius * cfg.stomach_radius;

        let mut best_dist2 = f32::MAX;
        let mut best_food_idx: Option<usize> = None;

        for i in 0..num_matter {
            if particles[i].type_u32() != food_color {
                continue;
            }
            if state.eaten[i] != 0.0 {
                continue; // already eaten or held
            }
            let dx = particles[i].x - sx;
            let dy = particles[i].y - sy;
            let d2 = dx * dx + dy * dy;
            if d2 < r2 && d2 < best_dist2 {
                best_dist2 = d2;
                best_food_idx = Some(i);
            }
        }

        if let Some(fi) = best_food_idx {
            // Eat it!
            state.eaten[fi] = 1.0;
            particles[fi].vx = 0.0;
            particles[fi].vy = 0.0;
            state.hunger[s] = 1.0;
            particles[s_idx].control = 1.0; // full (satiety)
            // Satiety timer reset (signal field).
            particles[s_idx].signal = 0.0;
            state.eat_cooldown[s] = cfg.stomach_eat_cooldown;
        }
    }

    // Phase 3: Plant seeding (iterate plants in index order)
    for p in 0..cfg.num_plants as usize {
        let p_idx = plant_base_idx + p;
        let px = particles[p_idx].x;
        let py = particles[p_idx].y;
        let pr2 = cfg.plant_radius * cfg.plant_radius;

        // Absorb: take eaten food (1.0) within plant_radius, up to capacity.
        if state.plant_stored[p] < cfg.plant_food_capacity {
            let mut absorbed = 0.0f32;
            for i in 0..num_matter {
                if particles[i].type_u32() != food_color {
                    continue;
                }
                if state.eaten[i] != 1.0 {
                    continue; // only absorb stomach-eaten food
                }
                let dx = particles[i].x - px;
                let dy = particles[i].y - py;
                if dx * dx + dy * dy < pr2 {
                    state.eaten[i] = 2.0; // held by plant
                    particles[i].vx = 0.0;
                    particles[i].vy = 0.0;
                    absorbed += 1.0;
                    if state.plant_stored[p] + absorbed >= cfg.plant_food_capacity {
                        break;
                    }
                }
            }
            state.plant_stored[p] += absorbed;
            particles[p_idx].control = state.plant_stored[p];
        }

        // Seed release timer.
        if state.seed_timer[p] > 0 {
            state.seed_timer[p] -= 1;
        }

        // Release: when seed_timer fires and plant has stored food.
        if state.seed_timer[p] == 0 && state.plant_stored[p] > 0.0 {
            // Find nearest held food (eaten == 2.0) within plant_radius.
            let mut best_dist2 = f32::MAX;
            let mut best_food_idx: Option<usize> = None;

            for i in 0..num_matter {
                if particles[i].type_u32() != food_color {
                    continue;
                }
                if state.eaten[i] != 2.0 {
                    continue; // only release held food
                }
                let dx = particles[i].x - px;
                let dy = particles[i].y - py;
                let d2 = dx * dx + dy * dy;
                if d2 < pr2 && d2 < best_dist2 {
                    best_dist2 = d2;
                    best_food_idx = Some(i);
                }
            }

            if let Some(fi) = best_food_idx {
                // Release as active seed.
                state.eaten[fi] = 0.0;
                particles[fi].vx = rng.gauss() * 1.0;
                particles[fi].vy = rng.gauss() * 1.0;
                state.plant_stored[p] -= 1.0;
                particles[p_idx].control = state.plant_stored[p];
                state.seed_timer[p] = cfg.plant_seed_interval;
            }
        }

        // Update plant signal (growth/health = stored/capacity).
        particles[p_idx].signal = (state.plant_stored[p] / cfg.plant_food_capacity.max(0.001)).clamp(0.0, 1.0);
    }
}

/// Compute brain adjacency effects from stomach proximity.
/// Returns per-brain multipliers: (attention_boost, motor_gain_mult, sense_sensitivity_mult).
pub fn brain_adjacency_effects(
    particles: &[Particle],
    bands: &TypeBands,
    cfg: &Config,
    state: &StomachPlantState,
) -> Vec<(f32, f32, f32)> {
    let num_brains = cfg.num_brains as usize;
    if !state.enabled() {
        return vec![(0.0, 1.0, 1.0); num_brains];
    }

    let stomach_base_idx = (cfg.num_particles + cfg.num_brains + cfg.num_neurons + cfg.num_sense_neurons) as usize;
    let r2 = cfg.stomach_brain_radius * cfg.stomach_brain_radius;

    let mut result = vec![(0.0f32, 1.0f32, 1.0f32); num_brains];

    for b in 0..num_brains {
        let brain_type = bands.num_types + b as u32;
        // Find the brain particle by type.
        let bi = particles.iter().position(|p| p.type_u32() == brain_type);
        let Some(bi) = bi else { continue };
        let (bx, by) = (particles[bi].x, particles[bi].y);

        // Find nearest stomach within range.
        let mut best_dist2 = f32::MAX;
        let mut best_stomach: Option<usize> = None;

        for s in 0..cfg.num_stomachs as usize {
            let s_idx = stomach_base_idx + s;
            let dx = particles[s_idx].x - bx;
            let dy = particles[s_idx].y - by;
            let d2 = dx * dx + dy * dy;
            if d2 < r2 && d2 < best_dist2 {
                best_dist2 = d2;
                best_stomach = Some(s);
            }
        }

        if let Some(s) = best_stomach {
            let dist = best_dist2.sqrt();
            let adj = (1.0 - dist / cfg.stomach_brain_radius).max(0.0);
            let hunger = state.hunger[s];
            let attention = cfg.stomach_attention_boost * adj * hunger;
            let gain_mult = 1.0 + cfg.stomach_boost * adj;
            let sense_mult = 1.0 + cfg.sense_boost * adj;
            result[b] = (attention, gain_mult, sense_mult);
        }
    }

    result
}

/// Override friction for plant particles (they are quasi-static "roots").
/// Returns the effective friction factor for a given particle type.
pub fn effective_friction(particle_type: u32, bands: &TypeBands, cfg: &Config, base_friction: f32) -> f32 {
    if is_plant_type(particle_type, bands, cfg) {
        // plant_friction_factor = 0.95 means velocity RETAINED per frame.
        cfg.plant_friction_factor
    } else {
        base_friction
    }
}

/// Check if a type value falls in the plant band.
pub fn is_plant_type(t: u32, bands: &TypeBands, cfg: &Config) -> bool {
    if !cfg.stomachs_enabled {
        return false;
    }
    let stomach_base = bands.dormant_type() + 1;
    let plant_base = stomach_base + cfg.num_stomachs;
    t >= plant_base && t < plant_base + cfg.num_plants
}

/// Check if a type value falls in the stomach band.
pub fn is_stomach_type(t: u32, bands: &TypeBands, cfg: &Config) -> bool {
    if !cfg.stomachs_enabled {
        return false;
    }
    let stomach_base = bands.dormant_type() + 1;
    t >= stomach_base && t < stomach_base + cfg.num_stomachs
}

/// First stomach type value.
pub fn stomach_base_type(bands: &TypeBands, _cfg: &Config) -> u32 {
    bands.dormant_type() + 1
}

/// First plant type value.
pub fn plant_base_type(bands: &TypeBands, cfg: &Config) -> u32 {
    stomach_base_type(bands, cfg) + cfg.num_stomachs
}
