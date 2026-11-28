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

/// C7 self-model disruption: with probability `rnn_disruption_probability` per frame, start a
/// window of `rnn_disruption_duration` frames. Returns true if the disruption is ACTIVE this
/// frame (the caller injects deterministic noise into the brain's latent output). The window
/// counter `left` is owned by the caller and shared across frames.
pub fn maybe_disrupt(frame: u64, cfg: &Config, left: &mut u32, rng: &mut Rng) -> bool {
    let _ = frame;
    if !cfg.rnn_disruption_enabled {
        *left = 0;
        return false;
    }
    if *left > 0 {
        // Active window continues (the frame at which it reaches 0 is its last).
        *left -= 1;
        return true;
    }
    if rng.f01() < cfg.rnn_disruption_probability {
        *left = cfg.rnn_disruption_duration.max(1);
        return true;
    }
    false
}

/// C9 blockage event: with probability `blockage_probability` per frame, start a window of
/// `blockage_duration` frames. Returns `(active, just_started)`. When `just_started` is true the
/// caller must (re)select the blocked motors; otherwise it reuses its stored set for the duration.
pub fn maybe_blockage(
    frame: u64,
    cfg: &Config,
    left: &mut u32,
    just_started: &mut bool,
    rng: &mut Rng,
) -> bool {
    let _ = frame;
    *just_started = false;
    if !cfg.blockage_enabled {
        *left = 0;
        return false;
    }
    if *left > 0 {
        *left -= 1;
        return true; // reuse the stored blocked set for the rest of the window
    }
    if rng.f01() < cfg.blockage_probability {
        *left = cfg.blockage_duration.max(1);
        *just_started = true;
        return true;
    }
    false
}

/// The `k` motor local indices with the largest |value| (ties broken by lower index).
pub fn topk_by_abs(vals: &[f32], k: usize) -> Vec<u32> {
    let mut order: Vec<usize> = (0..vals.len()).collect();
    order.sort_by(|&a, &b| {
        vals[b]
            .abs()
            .partial_cmp(&vals[a].abs())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    order.into_iter().take(k).map(|i| i as u32).collect()
}
