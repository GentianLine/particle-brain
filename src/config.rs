//! Simulation configuration.
//!
//! Every knob from the original `particleBrainGPUStore` is represented here so a run is
//! fully specified by a `Config` + a seed. Defaults mirror the app unless noted. `serde`
//! support lets an agent save/load full configs as JSON; CLI flags override individual fields.

use serde::{Deserialize, Serialize};

/// Boundary behavior for particles.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub enum WallMode {
    /// Free roaming (particles may leave the box). Uses an extended grid for binning.
    None,
    /// Torus: wrap across opposite edges (classic particle life).
    Wrap,
    /// Reflect off the walls (kept inside the box).
    Repel,
}

impl Default for WallMode {
    fn default() -> Self {
        WallMode::Wrap
    }
}

/// Full simulation + run configuration. Missing JSON fields fall back to
/// `Config::default()` (struct-level serde default), so partial configs are valid.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    // ---- World / matter ---------------------------------------------------------
    pub sim_width: f32,
    pub sim_height: f32,
    /// Base matter particle count (brains/neurons/sense/clone-pool are added on top).
    pub num_particles: u32,
    pub particle_size: f32,
    pub num_types: u32,
    pub wall_mode: WallMode,
    pub cell_subdivisions: u32,

    // ---- Force model ------------------------------------------------------------
    pub force_factor: f32,
    pub friction_factor: f32,
    pub repel: f32,
    /// Global Lorentz field strength (0 = off). Each matter species has a derived charge.
    pub magnetic_strength: f32,

    // ---- Interaction matrix generation -----------------------------------------
    /// Rule preset id (see `matrix::RULES`). 0 = random.
    pub rules_option: u32,
    /// Position preset id (see `positions::POSITIONS`). 0 = random.
    pub position_option: u32,
    pub min_radius_range: [u32; 2],
    pub max_radius_range: [u32; 2],

    // ---- Brain / neuron layer ---------------------------------------------------
    pub electrical_enabled: bool,
    pub num_brains: u32,
    pub num_neurons: u32, // motor neurons
    pub urge_radius: f32,
    /// Capture radius: within this distance a brain can capture free neurons.
    pub neuron_radius: f32,
    pub urge_force: f32,
    pub brain_gain: f32,
    pub brain_learn_rate: f32,
    pub capture_interval_frames: u32,
    pub cohesion: f32,
    pub max_neurons_per_brain: u32,

    // ---- Sense neurons ----------------------------------------------------------
    pub num_sense_neurons: u32,
    pub sense_radius: f32,
    pub sense_cone_half_angle_deg: f32,
    /// 0 = cycle sight/smell/sound per sense, 1 = all sight, 2 = all smell, 3 = all sound.
    pub sense_mode: u32,

    // ---- Experiments ------------------------------------------------------------
    pub drift_enabled: bool,
    pub drift_strength: f32,
    pub drift_interval: u32,
    pub damage_enabled: bool,
    pub neuron_damage_probability: f32,
    pub neuron_damage_duration: u32,

    // ---- Self-model disruption (C7) ------------------------------------------
    // "Blind the self-model" for a window of frames: additive deterministic Gaussian noise is
    // injected into the brain's latent output (neuron_mods), decoupling the report from the
    // body and (in quiet domains) over-reporting. See docs/experiments C7 in the design doc.
    pub rnn_disruption_enabled: bool,
    /// Probability per frame of starting a disruption window (p_rnn).
    pub rnn_disruption_probability: f32,
    /// Length of each disruption window, in frames (M).
    pub rnn_disruption_duration: u32,
    /// Std-dev of the Gaussian noise added to neuron_mods while a window is active.
    pub rnn_disruption_magnitude: f32,

    // ---- Blockage event (C9) -------------------------------------------------
    // Cut the "obvious action path": for a window of frames, block the top-K most active motor
    // neurons (by |neuron_mods|) so their actuation is zeroed (health -> 0).
    pub blockage_enabled: bool,
    /// Probability per frame of starting a blockage event.
    pub blockage_probability: f32,
    /// Length of each blockage window, in frames.
    pub blockage_duration: u32,
    /// K = how many of the most active motors to block (default 3).
    pub blockage_topk: u32,

    // ---- Latent perturbation (L1) -------------------------------------------
    // One-shot causal intervention: at `latent_perturb_frame`, add a deterministic signed kick
    // to every motor's latent output; the analysis then checks whether the effect decays.
    pub latent_perturb_enabled: bool,
    /// Frame index at which the one-shot perturbation is injected (0 = never).
    pub latent_perturb_frame: u32,
    /// Magnitude of the per-motor kick (alternating sign by motor index).
    pub latent_perturb_magnitude: f32,

    // ---- Lifecycle --------------------------------------------------------------
    pub cloning_enabled: bool,
    pub clone_metric_threshold: f32,
    pub birth_sustained_ticks: u32,
    pub clone_impulse: f32,
    pub num_clone_pool: u32,
    pub death_enabled: bool,
    pub death_metric_threshold: f32,
    pub death_sustained_ticks: u32,
    pub merge_enabled: bool,
    pub merge_radius: f32,
    pub merge_sustained_ticks: u32,
    pub murder_enabled: bool,
    pub murder_radius: f32,
    pub murder_power_margin: f32,

    // ---- Run control ------------------------------------------------------------
    /// Random seed. `None` => pick one at runtime (non-reproducible).
    #[serde(default)]
    pub seed: Option<u64>,
    /// Number of simulation frames to run (headless). `0` = run until interrupted (viewer).
    #[serde(default = "default_frames")]
    pub frames: u32,
    /// Fixed timestep (seconds) for deterministic integration. Default 1/60.
    #[serde(default = "default_dt")]
    pub dt: f32,
    /// Write a full data frame every N sim frames (1 = every frame).
    #[serde(default = "default_sampling")]
    pub sampling_interval: u32,
    /// Run the lifecycle pass (death/murder/merge/clone) every N sim frames (~500ms @60fps => 30).
    #[serde(default = "default_lifecycle")]
    pub lifecycle_interval_frames: u32,
}

fn default_frames() -> u32 {
    600
}
fn default_dt() -> f32 {
    1.0 / 60.0
}
fn default_sampling() -> u32 {
    10
}
fn default_lifecycle() -> u32 {
    30
}

impl Default for Config {
    fn default() -> Self {
        Config {
            sim_width: 1000.0,
            sim_height: 1000.0,
            // Lower than the app's 64k so headless runs are quick; raise as needed.
            num_particles: 20_000,
            particle_size: 2.0,
            num_types: 7,
            wall_mode: WallMode::Wrap,
            cell_subdivisions: 2,

            force_factor: 1.0,
            friction_factor: 0.3,
            repel: 1.0,
            magnetic_strength: 0.0,

            rules_option: 0,
            position_option: 0,
            min_radius_range: [12, 24],
            max_radius_range: [32, 64],

            electrical_enabled: true,
            num_brains: 12,
            num_neurons: 80,
            urge_radius: 45.0,
            neuron_radius: 30.0,
            urge_force: 0.2,
            brain_gain: 1.5,
            brain_learn_rate: 0.01,
            capture_interval_frames: 600,
            cohesion: 0.6,
            max_neurons_per_brain: 16,

            num_sense_neurons: 200,
            sense_radius: 60.0,
            sense_cone_half_angle_deg: 35.0,
            sense_mode: 0,

            drift_enabled: false,
            drift_strength: 0.05,
            drift_interval: 200,
            damage_enabled: false,
            neuron_damage_probability: 0.01,
            neuron_damage_duration: 60,

            rnn_disruption_enabled: false,
            rnn_disruption_probability: 0.01,
            rnn_disruption_duration: 50,
            rnn_disruption_magnitude: 0.5,

            blockage_enabled: false,
            blockage_probability: 0.005,
            blockage_duration: 50,
            blockage_topk: 3,

            latent_perturb_enabled: false,
            latent_perturb_frame: 0,
            latent_perturb_magnitude: 0.5,

            cloning_enabled: true,
            clone_metric_threshold: 1.5,
            birth_sustained_ticks: 2,
            clone_impulse: 1500.0,
            num_clone_pool: 100,
            death_enabled: false,
            death_metric_threshold: 0.4,
            death_sustained_ticks: 12,
            merge_enabled: true,
            merge_radius: 27.0,
            merge_sustained_ticks: 8,
            murder_enabled: false,
            murder_radius: 16.0,
            murder_power_margin: 0.5,

            seed: None,
            frames: default_frames(),
            dt: default_dt(),
            sampling_interval: default_sampling(),
            lifecycle_interval_frames: default_lifecycle(),
        }
    }
}

impl Config {
    /// Total particle count = matter + brains + motor neurons + sense neurons + clone pool.
    pub fn total_particles(&self) -> u32 {
        self.num_particles
            .saturating_add(self.num_brains)
            .saturating_add(self.num_neurons)
            .saturating_add(self.num_sense_neurons)
            .saturating_add(self.num_clone_pool)
    }
}
