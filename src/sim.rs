//! Simulation orchestration: owns all state and runs the deterministic per-frame pipeline.
//!
//! Per-frame order (fixed, so a seed fully determines the run):
//!   1. experiments::maybe_drift        (if due)
//!   2. build type_to_idx map
//!   3. brain.step                      (forward pass -> neuron_mods, metrics, learning)
//!   4. brain.mutate_needs(frame)       (hash-based, not from stream)
//!   5. experiments::maybe_damage       (update motor health)
//!   6. spatial build_grid
//!   7. physics compute_forces          (writes scratch velocities + sense/motor signals)
//!   7b. stomach_plant compute_metabolic_forces (adds to scratch velocities)
//!   8. copy scratch -> particles
//!   9. physics advance                 (friction, global mag field, integrate, walls)
//!  10. stomach_plant eat_and_seed      (metabolic pass)
//!  11. brain.capture                   (if due)
//!  12. lifecycle.tick                  (if due)
//!  13. sample data + telemetry         (if due)

use crate::brain::BrainLayer;
use crate::config::Config;
use crate::experiments;
use crate::lifecycle::Lifecycle;
use crate::matrix::InteractionMatrix;
use crate::particle::{Category, Particle, TypeBands};
use crate::physics::{advance, compute_forces, Electrical};
use crate::positions::fill_positions;
use crate::rng::Rng;
use crate::spatial::{build_grid, Grid};
use crate::stomach_plant::{self, StomachPlantState};

pub struct Sim {
    pub cfg: Config,
    pub bands: TypeBands,
    pub matrix: InteractionMatrix,
    pub grid: Grid,
    pub particles: Vec<Particle>,
    scratch: Vec<Particle>,
    pub brain: BrainLayer,
    pub rng: Rng,
    pub neuron_health: Vec<f32>,
    /// Remaining damaged ticks per motor (experiments::maybe_damage; re-uploaded to the GPU on change).
    pub damage_left: Vec<u32>,
    // ---- C7 self-model disruption + C9 blockage state -------------------------
    /// Frames remaining in the current C7 disruption window (0 = inactive).
    pub disruption_left: u32,
    /// Frames remaining in the current C9 blockage window (0 = inactive).
    pub blockage_left: u32,
    /// Motor locals currently blocked by an active C9 blockage window (empty when inactive).
    pub blocked_motors: Vec<u32>,
    /// Per-frame log flags written to the .pbz brain block (C8 logging for D1/A1/D2).
    pub disrupt_log: f32,
    pub blockage_log: f32,
    pub lifecycle: Lifecycle,
    pub frame: u64,
    /// Precomputed `pow(1 - friction_factor, dt*60)` applied to velocity each step.
    pub friction: f32,
    pub seed: u64,
    /// Metabolic system state (stomachs + plants). Empty when disabled.
    pub stomach_plant: StomachPlantState,
}

impl Sim {
    pub fn new(cfg: Config) -> Self {
        let seed = cfg.seed.unwrap_or_else(Rng::random_seed);
        let mut rng = Rng::new(seed);

        // Bands: brain band width includes the clone pool so clones can relabel into it.
        let bands = TypeBands {
            num_types: cfg.num_types,
            num_brains: cfg.num_brains + cfg.num_clone_pool,
            num_neurons: cfg.num_neurons,
            num_sense: cfg.num_sense_neurons,
        };

        // Interaction matrix (rules + radii).
        let mut matrix = InteractionMatrix::build(
            cfg.num_types,
            cfg.rules_option,
            cfg.min_radius_range,
            cfg.max_radius_range,
            &mut rng,
        );
        // Perfect-puppet mode: scale ONLY the matter<->matter rule block (the body's autonomous
        // dynamics / morphism engine). Brain row + neuron/sense row stay intact, and motor
        // actuation (neuronMods) is untouched, so the brain can still drive a gapless body.
        if (cfg.matter_rule_scale - 1.0).abs() > 1e-9 {
            let nt = cfg.num_types as usize;
            for a in 0..nt {
                for b in 0..nt {
                    matrix.rule[a * matrix.m as usize + b] *= cfg.matter_rule_scale;
                }
            }
        }

        // Particles: matter, then brains, motor neurons, sense neurons, clone pool.
        let total = cfg.total_particles() as usize;
        let mut particles = vec![Particle::default(); total];
        for i in 0..cfg.num_particles as usize {
            particles[i].particle_type = rng.below(cfg.num_types) as f32;
        }
        for b in 0..cfg.num_brains as usize {
            let i = cfg.num_particles as usize + b;
            particles[i].particle_type = (bands.num_types + b as u32) as f32;
        }
        for m in 0..cfg.num_neurons as usize {
            let i = (cfg.num_particles + cfg.num_brains) as usize + m;
            particles[i].particle_type = bands.motor_base() as f32 + m as f32;
        }
        for s in 0..cfg.num_sense_neurons as usize {
            let i = (cfg.num_particles + cfg.num_brains + cfg.num_neurons) as usize + s;
            particles[i].particle_type = bands.sense_base() as f32 + s as f32;
        }
        for c in 0..cfg.num_clone_pool as usize {
            let i = (cfg.total_particles() - cfg.num_clone_pool) as usize + c;
            particles[i].particle_type = bands.dormant_type() as f32;
        }

        // Stomachs & plants initialization.
        if cfg.stomachs_enabled {
            let stomach_start = (cfg.num_particles + cfg.num_brains + cfg.num_neurons + cfg.num_sense_neurons) as usize;
            for i in 0..cfg.num_stomachs as usize {
                let idx = stomach_start + i;
                particles[idx].particle_type = (bands.dormant_type() + 1 + i as u32) as f32;
                particles[idx].control = 0.5; // initial hunger
            }
            for i in 0..cfg.num_plants as usize {
                let idx = stomach_start + cfg.num_stomachs as usize + i;
                particles[idx].particle_type = (bands.dormant_type() + 1 + cfg.num_stomachs + i as u32) as f32;
            }
        }

        // Initial positions for every particle (specials get placed too, then cohesion clusters).
        fill_positions(cfg.position_option, &mut particles, cfg.sim_width, cfg.sim_height, &mut rng);

        // Override plant positions with fixed locations (corners + center for up to 5).
        if cfg.stomachs_enabled {
            let stomach_start = (cfg.num_particles + cfg.num_brains + cfg.num_neurons + cfg.num_sense_neurons) as usize;
            let w = cfg.sim_width;
            let h = cfg.sim_height;
            let plant_positions: [(f32, f32); 5] = [
                (w * 0.15, h * 0.15),
                (w * 0.85, h * 0.15),
                (w * 0.50, h * 0.50),
                (w * 0.15, h * 0.85),
                (w * 0.85, h * 0.85),
            ];
            for i in 0..cfg.num_plants as usize {
                let idx = stomach_start + cfg.num_stomachs as usize + i;
                if i < plant_positions.len() {
                    particles[idx].x = plant_positions[i].0;
                    particles[idx].y = plant_positions[i].1;
                } else {
                    // Extra plants (beyond 5): place in a ring.
                    let ang = (i as f32) * std::f32::consts::TAU / cfg.num_plants as f32;
                    particles[idx].x = w * 0.5 + w * 0.3 * ang.cos();
                    particles[idx].y = h * 0.5 + h * 0.3 * ang.sin();
                }
            }
        }

        // Grid: cellSize = ceil(effMaxRadius / subdivisions), sub = subdivisions.
        let max_matrix_radius = matrix.max_r.iter().cloned().fold(0.0f32, f32::max);
        let mut eff_max_radius = max_matrix_radius
            .max(cfg.urge_radius)
            .max(if cfg.electrical_enabled { cfg.sense_radius } else { 0.0 });
        // Include metabolic force ranges.
        if cfg.stomachs_enabled {
            eff_max_radius = eff_max_radius
                .max(cfg.stomach_food_range)
                .max(cfg.plant_food_range)
                .max(cfg.plant_stomach_range)
                .max(cfg.brain_stomach_attract_range);
        }
        let sub = cfg.cell_subdivisions.max(1);
        let cell_size = (eff_max_radius / sub as f32).ceil().max(1.0);
        let grid = Grid::new(cfg.sim_width, cfg.sim_height, cell_size, cfg.wall_mode, eff_max_radius)
            .with_sub(sub);

        let brain = BrainLayer::new(&cfg, &bands, &mut rng);
        let num_slots = brain.num_slots;

        // Metabolic state.
        let mut stomach_plant = StomachPlantState::new(&cfg);
        stomach_plant.set_type_bounds(&bands, &cfg);

        Sim {
            friction: (1.0 - cfg.friction_factor).max(0.0).powf(cfg.dt * 60.0),
            scratch: vec![Particle::default(); total],
            neuron_health: vec![1.0f32; cfg.num_neurons as usize],
            damage_left: vec![0u32; cfg.num_neurons as usize],
            disruption_left: 0,
            blockage_left: 0,
            blocked_motors: Vec::new(),
            disrupt_log: 0.0,
            blockage_log: 0.0,
            lifecycle: Lifecycle::new(num_slots),
            frame: 0,
            seed,
            particles,
            matrix,
            grid,
            bands,
            brain,
            rng,
            cfg,
            stomach_plant,
        }
    }

    /// Map integer type -> particle index for the unique specials (brains/neurons/sense).
    pub fn build_type_to_idx(&self) -> Vec<i32> {
        let mut map = vec![-1i32; self.bands.total_types() as usize];
        for (i, p) in self.particles.iter().enumerate() {
            let t = p.type_u32() as usize;
            if t < map.len() && map[t] == -1 {
                match self.bands.cat(p.type_u32()) {
                    Category::Brain | Category::Neuron | Category::Sense => map[t] = i as i32,
                    _ => {}
                }
            }
        }
        map
    }

    fn electrical(&self) -> Electrical {
        let cfg = &self.cfg;
        Electrical {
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
        }
    }

    /// Advance the simulation by one frame.
    pub fn step(&mut self) {
        let cfg = &self.cfg;
        // 1. drift
        experiments::maybe_drift(self.frame, cfg, &mut self.matrix, &mut self.rng);
        // 2. type map
        let tmap = self.build_type_to_idx();
        // 3. brain step (forward + metrics + learning) [+ C7 disruption noise into neuron_mods]
        let disrupt = experiments::maybe_disrupt(self.frame, cfg, &mut self.disruption_left, &mut self.rng);
        // Compute stomach attention boost per brain (empty when disabled).
        let attention;
        let attention_opt: Option<&[f32]> = if self.stomach_plant.enabled() {
            attention = stomach_plant::brain_adjacency_effects(
                &self.particles, &self.bands, cfg, &self.stomach_plant,
            );
            Some(&attention.iter().map(|t| t.0).collect::<Vec<f32>>())
        } else {
            None
        };
        self.brain.step(&mut self.particles, &tmap, cfg, &self.bands, self.frame, disrupt, attention_opt);
        // 4. mutate needs
        self.brain.mutate_needs(self.frame);
        // 5. damage
        experiments::maybe_damage(self.frame, cfg, &mut self.neuron_health, &mut self.damage_left, &mut self.rng);
        // 5b. C9 blockage: cut the top-K most active motors for a window (health -> 0 => no actuation).
        let mut just_started = false;
        let block_active =
            experiments::maybe_blockage(self.frame, cfg, &mut self.blockage_left, &mut just_started, &mut self.rng);
        if block_active {
            if just_started || self.blocked_motors.is_empty() {
                // Top-K by current |neuron_mods| (fresh on CPU; one-frame-lagged readback on GPU).
                self.blocked_motors =
                    experiments::topk_by_abs(&self.brain.neuron_mods, cfg.blockage_topk as usize);
            }
            for &m in &self.blocked_motors {
                if (m as usize) < self.neuron_health.len() {
                    self.neuron_health[m as usize] = 0.0;
                }
            }
        } else {
            self.blocked_motors.clear();
        }
        // Log flags for the .pbz brain block (C8: D1/A1/D2 read these to find event windows).
        self.disrupt_log = if disrupt { 1.0 } else { 0.0 };
        self.blockage_log = if block_active { 1.0 } else { 0.0 };
        // 6. spatial hash
        let binned = build_grid(&self.particles, &self.grid);
        // 7. forces
        let elec = self.electrical();
        compute_forces(
            &self.particles,
            &mut self.scratch,
            &binned,
            &self.grid,
            &self.matrix,
            &elec,
            &self.bands,
            &self.brain.neuron_mods,
            &self.neuron_health,
            cfg.dt,
            cfg.force_factor,
            cfg.repel,
            cfg.magnetic_strength,
        );
        // 7b. Metabolic forces (stomach/plant/food) - add to scratch velocities.
        if self.stomach_plant.enabled() {
            let n = self.particles.len();
            let mut mfx = vec![0.0f32; n];
            let mut mfy = vec![0.0f32; n];
            stomach_plant::compute_metabolic_forces(
                &self.particles,
                &binned,
                &self.grid,
                &self.bands,
                cfg,
                &self.stomach_plant,
                &mut mfx,
                &mut mfy,
            );
            let dt60 = cfg.dt * 60.0;
            for i in 0..n {
                if mfx[i] != 0.0 || mfy[i] != 0.0 {
                    self.scratch[i].vx += mfx[i] * cfg.force_factor * dt60;
                    self.scratch[i].vy += mfy[i] * cfg.force_factor * dt60;
                }
            }
        }
        // 8. copy scratch -> particles
        self.particles.copy_from_slice(&self.scratch);
        // 9. advance (with plant friction override)
        advance(
            &mut self.particles,
            &self.grid,
            &self.bands,
            cfg.dt,
            self.friction,
            cfg.magnetic_strength,
            cfg.wall_mode,
            cfg.particle_size,
            &self.stomach_plant,
        );
        // 10. Metabolic pass (eat + seed)
        if self.stomach_plant.enabled() {
            stomach_plant::eat_and_seed(
                &mut self.particles,
                &self.bands,
                cfg,
                &mut self.stomach_plant,
                &mut self.rng,
            );
        }
        // 11. capture
        if cfg.capture_interval_frames > 0 && self.frame % (cfg.capture_interval_frames as u64) == 0 {
            let tmap = self.build_type_to_idx();
            self.brain.capture(&self.particles, &tmap, cfg, &self.bands);
        }
        // 12. lifecycle
        if cfg.lifecycle_interval_frames > 0 && self.frame % (cfg.lifecycle_interval_frames as u64) == 0 {
            self.lifecycle.tick(&mut self.particles, &mut self.brain, &self.bands, cfg, &mut self.rng);
        }
        // 13. advance frame counter
        self.frame += 1;
    }

    /// Run `frames` frames. On each sampled frame (per `sampling_interval`) calls
    /// `on_sample(self, sample_idx)`. The caller uses this hook to write data / screenshots /
    /// video at the same cadence.
    pub fn run<F: FnMut(&Sim, u32)>(&mut self, frames: u32, on_sample: &mut F, verbose_every: u32) {
        let mut sample_idx = 0u32;
        for _ in 0..frames {
            if self.frame % self.cfg.sampling_interval.max(1) as u64 == 0 {
                on_sample(self, sample_idx);
                sample_idx += 1;
            }
            self.step();
            if verbose_every > 0 && self.frame % verbose_every as u64 == 0 {
                eprintln!(
                    "frame {}  alive_brains={}  matter={}",
                    self.frame,
                    self.brain.alive_count(),
                    self.matter_count()
                );
            }
        }
    }

    /// Number of live matter particles.
    pub fn matter_count(&self) -> u32 {
        self.particles.iter().filter(|p| self.bands.cat(p.type_u32()) == Category::Matter).count() as u32
    }

    /// Deterministic FNV-1a hash over the full state (particles + genome + owners + metabolic).
    pub fn state_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let fnv = |h: &mut u64, b: u8| {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x100_0000_01b3);
        };
        for p in &self.particles {
            let arr: [f32; 11] = [
                p.x, p.y, p.vx, p.vy, p.particle_type, p.control, p.signal,
                p.goal_b, p.drive_target, p.drive_scale, p.drive_gain,
            ];
            for v in arr {
                for byte in v.to_bits().to_le_bytes() {
                    fnv(&mut h, byte);
                }
            }
        }
        for v in &self.brain.genome {
            for byte in v.to_bits().to_le_bytes() {
                fnv(&mut h, byte);
            }
        }
        for o in &self.brain.owners {
            for byte in o.to_le_bytes() {
                fnv(&mut h, byte);
            }
        }
        // Metabolic state (eaten flags + hunger/plant stored).
        if self.stomach_plant.enabled() {
            for v in &self.stomach_plant.eaten {
                for byte in v.to_bits().to_le_bytes() {
                    fnv(&mut h, byte);
                }
            }
            for v in &self.stomach_plant.hunger {
                for byte in v.to_bits().to_le_bytes() {
                    fnv(&mut h, byte);
                }
            }
            for v in &self.stomach_plant.plant_stored {
                for byte in v.to_bits().to_le_bytes() {
                    fnv(&mut h, byte);
                }
            }
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fast_cfg(seed: u64) -> Config {
        let mut c = Config::default();
        c.seed = Some(seed);
        // Small + exercise the interesting paths (brains, sense, lifecycle, experiments).
        c.num_particles = 800;
        c.num_types = 4;
        c.num_brains = 3;
        c.num_neurons = 12;
        c.num_sense_neurons = 20;
        c.num_clone_pool = 6;
        c.sim_width = 400.0;
        c.sim_height = 400.0;
        c.drift_enabled = true;
        c.damage_enabled = true;
        c.death_enabled = true;
        c.murder_enabled = true;
        c.merge_enabled = true;
        c.cloning_enabled = true;
        c.lifecycle_interval_frames = 10;
        c.capture_interval_frames = 20;
        c
    }

    /// M1 acceptance: same config + seed -> bit-identical state (equal hash) after N frames.
    #[test]
    fn determinism_same_seed_same_hash() {
        let mut a = Sim::new(fast_cfg(42));
        let mut b = Sim::new(fast_cfg(42));
        for _ in 0..60 {
            a.step();
            b.step();
        }
        assert_eq!(a.state_hash(), b.state_hash(), "same seed must reproduce identical state");
    }

    /// Sanity: a different seed should (overwhelmingly) produce a different state.
    #[test]
    fn determinism_different_seed_diverges() {
        let mut a = Sim::new(fast_cfg(1));
        let mut b = Sim::new(fast_cfg(2));
        for _ in 0..30 {
            a.step();
            b.step();
        }
        assert_ne!(a.state_hash(), b.state_hash(), "different seeds should diverge");
    }

    /// The matrix force is a piecewise tent: zero beyond maxR, negative inside minR.
    #[test]
    fn force_tent_shape() {
        use crate::matrix::InteractionMatrix;
        let m = 3u32;
        let mut mat = InteractionMatrix::new(m);
        // entry (0,1): rule=+0.5, minR=10, maxR=30
        let k = mat.idx(0, 1);
        mat.rule[k] = 0.5;
        mat.min_r[k] = 10.0;
        mat.max_r[k] = 30.0;
        assert_eq!(mat.force(0, 1, 40.0, 1.0), 0.0, "beyond maxR -> 0");
        assert!(mat.force(0, 1, 5.0, 1.0) < 0.0, "inside minR -> repulsive (<0)");
        let mid = mat.force(0, 1, 20.0, 1.0);
        assert!(mid > 0.0, "at the midpoint of the attract band -> positive");
    }

    /// Metabolic determinism: same config + seed with stomachs enabled -> same hash.
    #[test]
    fn determinism_metabolic_same_seed() {
        let mut c = fast_cfg(42);
        c.stomachs_enabled = true;
        c.num_stomachs = 3;
        c.num_plants = 2;
        c.food_color = 0;
        let mut a = Sim::new(c.clone());
        let mut b = Sim::new(c.clone());
        for _ in 0..100 {
            a.step();
            b.step();
        }
        assert_eq!(a.state_hash(), b.state_hash(), "metabolic sim must be deterministic");
    }

    /// Metabolic disabled: no effect on existing behavior.
    #[test]
    fn metabolic_disabled_no_effect() {
        let c = fast_cfg(42);
        // stomachs_enabled is false by default, so this just verifies the standard path works.
        let mut a = Sim::new(c.clone());
        for _ in 0..30 {
            a.step();
        }
        // Should have some matter particles still alive.
        assert!(a.matter_count() > 0);
    }
}
