//! Initial-position generators (port of the key presets from `positionsGeneratorBrain.ts`).
//!
//! Types are assigned separately by the sim's type-layout pass, so these only set x/y.

use crate::particle::Particle;
use crate::rng::Rng;

pub const POSITIONS: &[&str] = &[
    "Random", "Disk", "Ring", "Rings", "Spiral", "Line",
];

/// Fill `out` (length == count) with initial positions for the given preset id.
pub fn fill_positions(option: u32, out: &mut [Particle], w: f32, h: f32, rng: &mut Rng) {
    let cx = w * 0.5;
    let cy = h * 0.5;
    let min_dim = w.min(h);
    let total = out.len() as f32; // captured before the mutable-borrow loop

    for (idx, p) in out.iter_mut().enumerate() {
        match option {
            1 => {
                // Disk: uniform in a centered disk (rejection-free via sqrt radius).
                let r = min_dim * 0.45 * rng.f01().sqrt();
                let th = rng.f01() * std::f32::consts::TAU;
                p.x = cx + r * th.cos();
                p.y = cy + r * th.sin();
            }
            2 => {
                // Ring: single ring at radius 0.4*min_dim.
                let r = min_dim * 0.4;
                let th = rng.f01() * std::f32::consts::TAU;
                p.x = cx + r * th.cos();
                p.y = cy + r * th.sin();
            }
            3 => {
                // Rings: three concentric rings.
                let ring = (idx % 3) as f32;
                let r = min_dim * (0.18 + 0.14 * ring);
                let th = rng.f01() * std::f32::consts::TAU;
                p.x = cx + r * th.cos();
                p.y = cy + r * th.sin();
            }
            4 => {
                // Spiral: Archimedean spiral over the population.
                let t = idx as f32 / total;
                let turns = 5.0;
                let ang = t * turns * std::f32::consts::TAU;
                let r = min_dim * 0.48 * t;
                p.x = cx + r * ang.cos();
                p.y = cy + r * ang.sin();
            }
            5 => {
                // Line: horizontal line through the center with small jitter.
                let t = idx as f32 / total;
                p.x = w * 0.1 + t * w * 0.8;
                p.y = cy + rng.range(-6.0, 6.0);
            }
            _ => {
                // Random uniform in the box (default).
                p.x = rng.range(0.0, w);
                p.y = rng.range(0.0, h);
            }
        }
    }
}
