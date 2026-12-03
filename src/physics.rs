//! Physics: the force pass + integration.
//!
//! Faithful port of `particleComputeForces.wgsl` (spatial-hash path) and
//! `particleAdvance.wgsl`. The force pass is embarrassingly parallel per particle and
//! deterministic: every output particle reads only the *snapshot* (`binned.sorted`) and
//! writes to a separate `dest` slot, so rayon cannot affect reproducibility.
//!
//! Pipeline (per spec section 3):
//!   1. Force pass  -> new velocity = old_v + F_total * forceFactor * dt * 60
//!      (F_total = matrix interaction + cohesion for specials + local-mag Lorentz for matter)
//!   2. Advance     -> friction, global Lorentz field, integrate x += v*dt, walls.
//!
//! FIDELITY NOTE (motor actuation): in the original force shaders the motor `drive` was
//! assigned *after* the neighbor loop, so the in-loop term read 0 and was inert. Here the
//! actuation is felt by matter *during the matter particle's own scan* (a target-color
//! matter within urgeRadius of a firing motor gets pushed/pulled), which is what the design
//! intends and keeps the pass deterministic.

use crate::matrix::InteractionMatrix;
use crate::particle::{Category, Particle, TypeBands};
use crate::spatial::{Binned, Grid};
use rayon::prelude::*;

const PI: f32 = std::f32::consts::PI;
const TWO_PI: f32 = std::f32::consts::TAU;
/// Distance-squared below which we skip a pair (dist < 0.01).
const MIN_DIST2: f32 = 0.0001;
const SENSE_SECTORS: usize = 12;

/// Electrical (brain/neuron/sense) options, mirroring the WGSL `ElectricalOptions`.
#[derive(Clone, Copy, Debug)]
pub struct Electrical {
    pub enabled: bool,
    pub num_brains: u32,
    pub num_neurons: u32,
    pub urge_radius: f32,
    /// Capture radius (repurposed neuronRadius).
    pub neuron_radius: f32,
    pub urge_force: f32,
    pub cohesion: f32,
    pub num_sense: u32,
    pub sense_radius: f32,
    /// Sense cone half-angle in radians.
    pub sense_cone_half_angle: f32,
    /// 0 = cycle sight/smell/sound per sensor; 1/2/3 = all sight/smell/sound.
    pub sense_mode: u32,
    pub brain_gain: f32,
}

#[inline]
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

#[inline]
fn fall(t: f32) -> f32 {
    (1.0 - t).max(0.0)
}

/// Compute forces for every particle. `source` is the canonical (identity-ordered) array;
/// `binned` is the spatial snapshot used for neighbor reads; `dest` receives new velocities
/// and sense/motor signal updates, aligned to `source` by identity.
pub fn compute_forces(
    source: &[Particle],
    dest: &mut [Particle],
    binned: &Binned,
    grid: &Grid,
    matrix: &InteractionMatrix,
    elec: &Electrical,
    bands: &TypeBands,
    neuron_mods: &[f32],
    neuron_health: &[f32],
    dt: f32,
    force_factor: f32,
    repel: f32,
    magnetic_strength: f32,
) {
    let n = source.len();
    let e_on = elec.enabled;
    let u_r = elec.urge_radius.max(1.0);
    let s_r = elec.sense_radius.max(1.0);
    let sub = grid.sub as i32;
    let half_w = grid.sim_width * 0.5;
    let half_h = grid.sim_height * 0.5;
    let wrapping = grid.wrap;
    let eff_w = grid.eff_w() as i32;
    let eff_h = grid.eff_h() as i32;
    let cos_half = elec.sense_cone_half_angle.cos();
    let sector_w = TWO_PI / SENSE_SECTORS as f32;
    let dt60 = dt * 60.0;

    // Area for sense expectedCount normalization (spec section 4.2).
    let area = grid.sim_width * grid.sim_height;

    let computed: Vec<Particle> = binned.sorted.par_iter().enumerate().map(|(k, p)| {
        let my_type = p.type_u32();
        let my_cat = bands.cat(my_type);
        if my_cat == Category::Dormant {
            return *p;
        }

        let is_matter = my_cat == Category::Matter;
        let is_brain = my_cat == Category::Brain;
        let is_neuron = my_cat == Category::Neuron;
        let is_sense = my_cat == Category::Sense;
        let is_special = is_brain || is_neuron || is_sense;

        // Local indices are only meaningful in their own category branches.
        let m_idx = if is_neuron { (my_type - bands.motor_base()) as usize } else { 0 };
        let s_idx = if is_sense { (my_type - bands.sense_base()) as usize } else { 0 };
        let sense_target = (s_idx as u32) % bands.num_types;

        // Per-sensor mode.
        let sense_mode_local = match elec.sense_mode % 4 {
            0 => s_idx as u32 % 3,
            1 => 0,
            2 => 1,
            _ => 2,
        };

        // Heading for sight (from velocity).
        let vlen = (p.vx * p.vx + p.vy * p.vy).sqrt();
        let hv = 1.0 / vlen.max(0.001);
        let heading_x = p.vx * hv;
        let heading_y = p.vy * hv;

        // This particle's own bin (effective-grid coords) + scan window.
        let (bx0, by0) = grid.bin_id(p.x, p.y);
        let px = p.x;
        let py = p.y;

        let mut fx = 0.0f32;
        let mut fy = 0.0f32;
        let mut local_magnetic_b = 0.0f32;
        let mut coh_x = 0.0f32;
        let mut coh_y = 0.0f32;
        // Sense accumulators.
        let mut seen_count = 0.0f32;
        let mut sector_scores = [0.0f32; SENSE_SECTORS];
        let mut sound_vec_x = 0.0f32;
        let mut sound_vec_y = 0.0f32;
        let mut sound_count = 0.0f32;

        // Motor drive (this particle, if it is a motor neuron) for firing display.
        let my_drive: f32 = if is_neuron && e_on {
            neuron_mods[m_idx.min(neuron_mods.len() - 1)] * elec.brain_gain
        } else {
            0.0
        };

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
                        continue; // skip self
                    }
                    let q = &binned.sorted[j];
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

                    let q_type = q.type_u32();
                    let q_cat = bands.cat(q_type);
                    if q_cat == Category::Dormant {
                        continue;
                    }

                    // ---- Classic interaction force ------------------------------------
                    // matter-matter: always, via [myType][qType].
                    // special-matter: only when electrical is on; the force is applied to
                    //   the SPECIAL using its band row (numTypes = brain, numTypes+1 =
                    //   neuron/sense) — spec §4.7 / WGSL section 1b. Matter never feels
                    //   matrix force from specials, and specials don't interact with each
                    //   other through the matrix.
                    if is_matter && q_cat == Category::Matter {
                        let f = matrix.force(my_type, q_type, dist, repel);
                        if f != 0.0 {
                            let inv = 1.0 / dist;
                            fx += rx * inv * f; // dir toward neighbor (positive = attract)
                            fy += ry * inv * f;
                        }
                    } else if e_on && is_special && q_cat == Category::Matter {
                        let row = bands.num_types + u32::from(!is_brain);
                        let f = matrix.force(row, q_type, dist, repel);
                        if f != 0.0 {
                            let inv = 1.0 / dist;
                            fx += rx * inv * f;
                            fy += ry * inv * f;
                        }
                    }

                    // ---- Motor actuation: matter feels firing motors of its color ---
                    if is_matter && e_on && q_cat == Category::Neuron && dist < u_r {
                        let n_local = (q_type - bands.motor_base()) as usize;
                        let n_target = (n_local as u32) % bands.num_types;
                        if n_target == my_type {
                            let healthy = neuron_health.get(n_local).copied().unwrap_or(1.0) >= 0.5;
                            if healthy {
                                let drive = neuron_mods[n_local.min(neuron_mods.len() - 1)] * elec.brain_gain;
                                let w = drive * elec.urge_force * fall(dist / u_r);
                                let inv = 1.0 / dist;
                                fx += rx * inv * w;
                                fy += ry * inv * w;
                            }
                        }
                    }

                    // ---- Local magnetic B from motor neurons (matter only) ----------
                    // Gate AND falloff use neuronRadius (spec §3 / WGSL §4b).
                    if is_matter && e_on && q_cat == Category::Neuron {
                        let n_r = elec.neuron_radius.max(1.0);
                        if dist < n_r {
                            local_magnetic_b += q.signal * fall(dist / n_r);
                        }
                    }

                    // ---- Cohesion: specials cling to body + avoid overlap -----------
                    if is_special && e_on {
                        if q_cat == Category::Matter {
                            let r = elec.urge_radius.max(1.0);
                            if dist < r {
                                let w = elec.cohesion * fall(dist / r);
                                let inv = 1.0 / dist;
                                coh_x += rx * inv * w;
                                coh_y += ry * inv * w;
                            }
                        } else if q_cat == Category::Brain || q_cat == Category::Neuron || q_cat == Category::Sense {
                            // special vs special: hard repel at close range (WGSL §6)
                            let e_r = elec.urge_radius.max(1.0);
                            if dist < 8.0 {
                                let inv = 1.0 / dist;
                                coh_x -= rx * inv * (elec.cohesion * 2.0); // repel
                                coh_y -= ry * inv * (elec.cohesion * 2.0);
                            } else if dist < 0.6 * e_r {
                                let inv = 1.0 / dist;
                                coh_x += rx * inv * (elec.cohesion * 0.3); // attract
                                coh_y += ry * inv * (elec.cohesion * 0.3);
                            }
                        }
                    }

                    // ---- Sense perception -------------------------------------------
                    if is_sense && e_on && q_cat == Category::Matter && q_type == sense_target && dist < s_r {
                        let inv = 1.0 / dist;
                        let dx = rx * inv;
                        let dy = ry * inv;
                        match sense_mode_local {
                            0 => {
                                // Sight only counts when the sensor actually has a heading.
                                if vlen > 0.001 && dx * heading_x + dy * heading_y > cos_half {
                                    seen_count += 1.0;
                                }
                            }
                            1 => {
                                let ang = dy.atan2(dx) + PI; // [0, 2pi)
                                let sec = ((ang / sector_w).floor() as usize) % SENSE_SECTORS;
                                sector_scores[sec] += (s_r - dist) / s_r;
                            }
                            _ => {
                                sound_vec_x += dx;
                                sound_vec_y += dy;
                                sound_count += 1.0;
                            }
                        }
                    }
                }
            }
        }

        // ---- Assemble new velocity --------------------------------------------------
        let mut nvx = p.vx + fx * force_factor * dt60;
        let mut nvy = p.vy + fy * force_factor * dt60;

        // Local-magnetic Lorentz (matter). WGSL applies it to the POST-force velocity,
        // saving both components so each uses the other's pre-update value.
        if is_matter && e_on && magnetic_strength != 0.0 && local_magnetic_b > 0.001 {
            let q = (p.particle_type * 2.3999632).sin();
            let b_local = magnetic_strength * local_magnetic_b;
            let old_nvx = nvx;
            let old_nvy = nvy;
            nvx += q * old_nvy * b_local * dt;
            nvy -= q * old_nvx * b_local * dt;
        }

        // Cohesion on specials' velocity.
        if is_special && e_on {
            nvx += coh_x * force_factor * dt60;
            nvy += coh_y * force_factor * dt60;
        }

        // ---- Write dest -------------------------------------------------------------
        let mut out = *p;
        out.vx = nvx;
        out.vy = nvy;

        if is_sense && e_on {
            // Matter approximation excludes the special bands (spec §4.2 / WGSL).
            let num_matter_approx =
                ((n as u32).saturating_sub(elec.num_brains + elec.num_neurons + elec.num_sense)).max(1);
            let expected_count =
                (num_matter_approx as f32) * PI * s_r * s_r / area / bands.num_types as f32;
            let (new_signal, new_control) = match sense_mode_local {
                0 => {
                    let expected_cone = expected_count * (elec.sense_cone_half_angle / PI);
                    let sig = (seen_count / expected_cone.max(0.001)).clamp(0.0, 1.0);
                    (sig, 0.0f32)
                }
                1 => {
                    let mut best = 0usize;
                    for s in 1..SENSE_SECTORS {
                        if sector_scores[s] > sector_scores[best] {
                            best = s;
                        }
                    }
                    let expected_sec = expected_count / SENSE_SECTORS as f32;
                    let sig = (sector_scores[best] / expected_sec.max(0.001)).clamp(0.0, 1.0);
                    let ctl = (best as f32 + 0.5) * sector_w - PI;
                    (sig, ctl)
                }
                _ => {
                    let sig = (sound_count / expected_count.max(0.001)).clamp(0.0, 1.0);
                    let ctl = sound_vec_y.atan2(sound_vec_x);
                    (sig, ctl)
                }
            };
            out.signal = mix(p.signal, new_signal, 0.25);
            out.control = new_control; // replaced directly for sense
        } else if is_neuron && e_on {
            // Firing display: signal tracks |drive|.
            out.signal = mix(p.signal, my_drive.abs(), 0.2);
            out.control = 0.0;
        }

        out
    }).collect();

    // Scatter computed (sorted order) back to canonical identity order.
    for k in 0..n {
        dest[binned.order[k] as usize] = computed[k];
    }
}

/// Advance (integrate) all particles in place - port of `particleAdvance.wgsl`.
pub fn advance(
    particles: &mut [Particle],
    grid: &Grid,
    bands: &TypeBands,
    dt: f32,
    friction: f32, // precomputed pow(1 - frictionFactor, dt*60)
    magnetic_strength: f32,
    wall: crate::config::WallMode,
    particle_size: f32,
    stomach_plant: &crate::stomach_plant::StomachPlantState,
) {
    let width = grid.sim_width;
    let height = grid.sim_height;

    for p in particles.iter_mut() {
        // Plant particles get quasi-static friction (high retention factor).
        let is_plant = stomach_plant.is_plant(p.type_u32());
        let eff_friction = if is_plant { stomach_plant.plant_friction } else { friction };
        p.vx *= eff_friction;
        p.vy *= eff_friction;

        // Global Lorentz field (matter only), symmetric using pre-update velocities.
        if magnetic_strength != 0.0 && p.type_u32() < bands.num_types {
            let angle = p.particle_type * 2.3999632; // golden-angle hash
            let q = angle.sin();
            let b_field = magnetic_strength;
            let old_vx = p.vx;
            let old_vy = p.vy;
            p.vx += q * old_vy * b_field * dt;
            p.vy -= q * old_vx * b_field * dt;
        }

        p.x += p.vx * dt;
        p.y += p.vy * dt;

        match wall {
            crate::config::WallMode::Repel => {
                let margin = particle_size;
                if p.x < margin || p.x > width - margin {
                    p.vx *= -1.0;
                    p.x = p.x.clamp(margin, width - margin);
                }
                if p.y < margin || p.y > height - margin {
                    p.vy *= -1.0;
                    p.y = p.y.clamp(margin, height - margin);
                }
            }
            crate::config::WallMode::Wrap => {
                if p.x < 0.0 { p.x += width; } else if p.x >= width { p.x -= width; }
                if p.y < 0.0 { p.y += height; } else if p.y >= height { p.y -= height; }
            }
            crate::config::WallMode::None => {}
        }
    }
}
