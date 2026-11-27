//! Built-in experiment perturbations: interaction-matrix drift and motor-neuron damage.

use crate::config::Config;
use crate::matrix::InteractionMatrix;
use crate::rng::Rng;

/// Drift (spec section 6): every `drift_interval` frames add centered Gaussian noise
/// (sigma = drift_strength) to the matter x matter sub-matter block (numTypes^2 cells).
/// Returns true when drift was applied (the caller re-uploads the matrix to the GPU).
pub fn maybe_drift(frame: u64, cfg: &Config, matrix: &mut InteractionMatrix, rng: &mut Rng) -> bool {
    if !cfg.drift_enabled || cfg.drift_interval == 0 {
        return false;
    }
    if frame % (cfg.drift_interval as u64) != 0 {
        return false;
    }
    let nt = cfg.num_types as usize;
    for a in 0..nt {
        for b in 0..nt {
            let k = matrix.idx(a as u32, b as u32);
            matrix.rule[k] += rng.gauss() * cfg.drift_strength;
            // Keep rules in the canonical [-1, 1] range.
            matrix.rule[k] = matrix.rule[k].clamp(-1.0, 1.0);
        }
    }
    true
}

/// Damage (spec section 6): per frame, with probability `neuron_damage_probability`, damage
/// one random healthy motor neuron for `neuron_damage_duration` frames (health < 0.5 -> no
/// actuation). `health[m]` is the per-motor-neuron health; `damage_left[m]` its remaining
/// damaged ticks.
pub fn maybe_damage(
    frame: u64,
    cfg: &Config,
    health: &mut [f32],
    damage_left: &mut [u32],
    rng: &mut Rng,
) {
    if !cfg.damage_enabled {
        return;
    }
    // Decay/restore existing damage first.
    for m in 0..health.len() {
        if damage_left[m] > 0 {
            damage_left[m] -= 1;
            if damage_left[m] == 0 {
                health[m] = 1.0;
            }
        } else {
            health[m] = 1.0;
        }
    }
    // Possibly start a new injury on a random healthy motor neuron.
    if rng.f01() < cfg.neuron_damage_probability {
        let healthy: Vec<usize> = (0..health.len()).filter(|&m| health[m] >= 0.5).collect();
        if !healthy.is_empty() {
            let pick = healthy[rng.below(healthy.len() as u32) as usize];
            health[pick] = 0.0;
            damage_left[pick] = cfg.neuron_damage_duration;
        }
    }
    let _ = frame;
}
