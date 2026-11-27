//! Integration tests: start from a fully-specified configuration, run N steps, and assert the
//! state lands where hand-computation / symmetry predicts. These lock the physics + brain
//! pipeline (force sign, `dt*60` normalization, friction-then-integrate order, determinism)
//! against regressions. Each test is a "known config -> expected after N steps" check.

use particle_brain::config::{Config, WallMode};
use particle_brain::sim::Sim;

/// A matter-only configuration: no brains/neurons/sense/pool, no experiments, free-roam walls,
/// force_factor=1, repel=1, no magnetic field. Only the classic interaction matrix acts on
/// matter, so scenarios here reduce to pure N-body central forces.
fn matter_only(seed: u64, n: u32, num_types: u32) -> Config {
    let mut c = Config::default();
    c.seed = Some(seed);
    c.num_particles = n;
    c.num_types = num_types;
    c.num_brains = 0;
    c.num_neurons = 0;
    c.num_sense_neurons = 0;
    c.num_clone_pool = 0;
    c.electrical_enabled = false;
    c.drift_enabled = false;
    c.damage_enabled = false;
    c.death_enabled = false;
    c.murder_enabled = false;
    c.merge_enabled = false;
    c.cloning_enabled = false;
    c.magnetic_strength = 0.0;
    c.force_factor = 1.0;
    c.repel = 1.0;
    c.wall_mode = WallMode::None;
    c.sim_width = 1000.0;
    c.sim_height = 1000.0;
    c
}

/// Place particle `i` deterministically (position + velocity).
#[inline]
fn set_p(sim: &mut Sim, i: usize, x: f32, y: f32, vx: f32, vy: f32) {
    sim.particles[i].x = x;
    sim.particles[i].y = y;
    sim.particles[i].vx = vx;
    sim.particles[i].vy = vy;
}

// ---------------------------------------------------------------------------
// 1. Isolated particle: no neighbors -> the force pass adds nothing, so the particle
//    moves only by its own velocity, which each step is scaled by `friction` and then
//    integrated as x += v*dt. Replicate that exact per-step order in f64 and compare.
// ---------------------------------------------------------------------------
#[test]
fn isolated_particle_decays_and_drifts() {
    let mut c = matter_only(1, 1, 1);
    c.friction_factor = 0.2;
    let mut sim = Sim::new(c.clone());
    set_p(&mut sim, 0, 100.0, 200.0, 30.0, -5.0);

    let fr64 = sim.friction as f64; // exact value the sim uses (f32 -> f64)
    let dt = c.dt as f64;

    const N: u32 = 6;
    let mut x = 100.0f64;
    let mut y = 200.0f64;
    let mut vx = 30.0f64;
    let mut vy = -5.0f64;
    for _ in 0..N {
        vx *= fr64; // advance: v *= friction
        vy *= fr64;
        x += vx * dt; // then integrate x += v*dt
        y += vy * dt;
    }

    for _ in 0..N {
        sim.step();
    }

    let p = &sim.particles[0];
    assert!((p.x as f64 - x).abs() < 1e-3, "x: {} vs expected {}", p.x, x);
    assert!((p.y as f64 - y).abs() < 1e-3, "y: {} vs expected {}", p.y, y);
    assert!((p.vx as f64 - vx).abs() < 1e-4, "vx: {} vs expected {}", p.vx, vx);
    assert!((p.vy as f64 - vy).abs() < 1e-4, "vy: {} vs expected {}", p.vy, vy);
}

/// Mirror of `InteractionMatrix::force` for the attract band, so expected values track the code.
fn tent_force(rule: f32, min_r: f32, max_r: f32, dist: f32) -> f32 {
    if dist >= max_r {
        return 0.0;
    }
    let mid = (min_r + max_r) * 0.5;
    let slope = rule / (mid - min_r);
    rule - slope * (dist - mid).abs()
}

// ---------------------------------------------------------------------------
// 2a. Two-body attraction, single step: two same-type particles at distance 10 inside the
//     attract band [min_r,max_r]=[5,20] with rule=+0.5. Hand-computed force F>0 (toward each
//     other); with friction_factor=0 there is no decay, so after one step each has gained
//     velocity F*(dt*60) toward the center and moved by that times dt.
// ---------------------------------------------------------------------------
#[test]
fn two_body_attraction_single_step() {
    let mut c = matter_only(2, 2, 1);
    c.friction_factor = 0.0; // friction = 1 -> clean single step
    let mut sim = Sim::new(c.clone());

    let rule = 0.5f32;
    let min_r = 5.0f32;
    let max_r = 20.0f32;
    let dist = 10.0f32;
    let k = sim.matrix.idx(0, 0);
    sim.matrix.rule[k] = rule;
    sim.matrix.min_r[k] = min_r;
    sim.matrix.max_r[k] = max_r;

    // centered on x=500: left at 495, right at 505 (distance 10)
    set_p(&mut sim, 0, 495.0, 500.0, 0.0, 0.0);
    set_p(&mut sim, 1, 505.0, 500.0, 0.0, 0.0);

    let f = tent_force(rule, min_r, max_r, dist); // > 0 (attractive)
    assert!(f > 0.0, "expected an attractive force, got {}", f);
    let dt60 = c.dt * 60.0; // == 1 for default dt
    let exp_vx = f * c.force_factor * dt60; // dir_x = 1 (neighbor directly to the right)
    let exp_x_left = 495.0 + exp_vx * c.dt;
    let exp_x_right = 505.0 - exp_vx * c.dt;

    sim.step();

    let l = &sim.particles[0];
    let r = &sim.particles[1];
    assert!((l.vx - exp_vx).abs() < 1e-5, "left vx {} vs {}", l.vx, exp_vx);
    assert!((r.vx + exp_vx).abs() < 1e-5, "right vx {} vs -{}", r.vx, exp_vx);
    assert!((l.x - exp_x_left).abs() < 1e-5, "left x {} vs {}", l.x, exp_x_left);
    assert!((r.x - exp_x_right).abs() < 1e-5, "right x {} vs {}", r.x, exp_x_right);

    // symmetry about the center x=500
    assert!((l.x + r.x - 1000.0).abs() < 1e-4, "not symmetric: {} + {}", l.x, r.x);
    assert!(l.x > 495.0 && r.x < 505.0, "particles should move toward each other");
}

// ---------------------------------------------------------------------------
// 2b. Two-body repulsion, single step: same geometry but rule=-0.5 -> F<0, so they push
//     apart (left moves left, right moves right). Same magnitude as the attraction case.
// ---------------------------------------------------------------------------
#[test]
fn two_body_repulsion_single_step() {
    let mut c = matter_only(3, 2, 1);
    c.friction_factor = 0.0;
    let mut sim = Sim::new(c.clone());

    let rule = -0.5f32;
    let min_r = 5.0f32;
    let max_r = 20.0f32;
    let dist = 10.0f32;
    let k = sim.matrix.idx(0, 0);
    sim.matrix.rule[k] = rule;
    sim.matrix.min_r[k] = min_r;
    sim.matrix.max_r[k] = max_r;

    set_p(&mut sim, 0, 495.0, 500.0, 0.0, 0.0);
    set_p(&mut sim, 1, 505.0, 500.0, 0.0, 0.0);

    let f = tent_force(rule, min_r, max_r, dist); // < 0 (repulsive)
    assert!(f < 0.0, "expected a repulsive force, got {}", f);
    let dt60 = c.dt * 60.0;
    let exp_vx = f * c.force_factor * dt60; // negative

    sim.step();

    let l = &sim.particles[0];
    let r = &sim.particles[1];
    assert!((l.vx - exp_vx).abs() < 1e-5, "left vx {} vs {}", l.vx, exp_vx);
    assert!(l.x < 495.0 && r.x > 505.0, "particles should move apart: {} , {}", l.x, r.x);
    // symmetry about center
    assert!((l.x + r.x - 1000.0).abs() < 1e-4);
}

// ---------------------------------------------------------------------------
// 2c. Inside min_r the force is repulsive (the "exclusion" core): two same-type particles at
//     distance 3 (< min_r=5) must be pushed apart even if the rule is attractive.
// ---------------------------------------------------------------------------
#[test]
fn inside_min_radius_is_repulsive() {
    let mut c = matter_only(4, 2, 1);
    c.friction_factor = 0.0;
    let mut sim = Sim::new(c.clone());

    let rule = 1.0f32; // strongly attractive in the band, but...
    let min_r = 5.0f32;
    let max_r = 20.0f32;
    let dist = 3.0f32; // ...we're inside the core
    let k = sim.matrix.idx(0, 0);
    sim.matrix.rule[k] = rule;
    sim.matrix.min_r[k] = min_r;
    sim.matrix.max_r[k] = max_r;

    set_p(&mut sim, 0, 498.5, 500.0, 0.0, 0.0);
    set_p(&mut sim, 1, 501.5, 500.0, 0.0, 0.0);

    let f = (dist / min_r) - 1.0; // repel*(dist/minR - 1), repel=1 -> negative
    assert!(f < 0.0, "core force must be repulsive, got {}", f);

    sim.step();
    let l = &sim.particles[0];
    let r = &sim.particles[1];
    assert!(l.x < 498.5 && r.x > 501.5, "core repulsion should push apart: {} , {}", l.x, r.x);
}

// ---------------------------------------------------------------------------
// 3. Four identical particles at the corners of a square, uniform attractive matrix (all pairs
//    same rule/min/max) -> central forces on identical particles. The whole configuration is
//    invariant under 90-degree rotation about the center, so that symmetry must be preserved by
//    the dynamics: after N steps, rotating every position by 90 degrees maps the set onto itself.
// ---------------------------------------------------------------------------
#[test]
fn four_corner_square_preserves_90deg_symmetry() {
    let c = matter_only(5, 4, 1);
    let mut sim = Sim::new(c.clone());

    // side=40 (dist 40), diagonal ~56.6; both inside [min_r,max_r]=[10,70] -> real forces.
    let k = sim.matrix.idx(0, 0);
    sim.matrix.rule[k] = 0.3;
    sim.matrix.min_r[k] = 10.0;
    sim.matrix.max_r[k] = 70.0;

    set_p(&mut sim, 0, 480.0, 480.0, 0.0, 0.0);
    set_p(&mut sim, 1, 520.0, 480.0, 0.0, 0.0);
    set_p(&mut sim, 2, 520.0, 520.0, 0.0, 0.0);
    set_p(&mut sim, 3, 480.0, 520.0, 0.0, 0.0);

    const N: u32 = 20;
    for _ in 0..N {
        sim.step();
    }

    let cx = 500.0f32;
    let cy = 500.0f32;
    let pts: Vec<(f32, f32)> = sim.particles.iter().map(|p| (p.x, p.y)).collect();

    // Non-vacuity: attraction must have pulled the corners inward (initial corner radius ~28.28).
    let r0 = (pts[0].0 - cx).powi(2) + (pts[0].1 - cy).powi(2);
    assert!(r0.sqrt() < 28.28, "square should shrink under attraction; corner radius {}", r0.sqrt());

    // 90-degree rotation about the center maps the point set onto itself.
    for &(px, py) in &pts {
        let (rx, ry) = (cx + (py - cy), cy - (px - cx));
        let nearest = pts
            .iter()
            .map(|&(qx, qy)| ((rx - qx).powi(2) + (ry - qy).powi(2)).sqrt())
            .fold(f32::MAX, f32::min);
        assert!(nearest < 1e-2, "rotated ({},{}) has no matching particle; nearest {}", rx, ry, nearest);
    }
}

// ---------------------------------------------------------------------------
// 4. Full-pipeline golden hash: a small config that exercises brains + sense + capture +
//    lifecycle + learning for 30 frames. The exact FNV-1a state hash is a regression lock on the
//    whole deterministic pipeline (any reorder of draws / steps changes it).
// ---------------------------------------------------------------------------
/// FNV-1a hash of the full state (particles + genome + owners) after 30 frames of the config
/// below. Locked to the current deterministic pipeline; change only with a deliberate, reviewed
/// physics/brain change (then re-run `cargo test` and update this value).
// Regenerated after the GPU-fidelity pass (matrix force restricted to matter-matter +
// special-feels-matter, cohesion close-range repel sign, local-B gate/falloff by
// neuronRadius on post-force velocity, sight hasHeading gate, numMatterApprox excluding
// specials). Re-run `cargo run --example regen_golden` after any intentional physics change.
const GOLDEN_HASH_30F: u64 = 9_553_934_040_230_055_689;

#[test]
fn full_pipeline_golden_hash_30_frames() {
    let mut c = Config::default();
    c.seed = Some(99);
    c.num_particles = 200;
    c.num_types = 3;
    c.num_brains = 2;
    c.num_neurons = 6;
    c.num_sense_neurons = 8;
    c.num_clone_pool = 4;
    c.sim_width = 500.0;
    c.sim_height = 500.0;
    c.electrical_enabled = true;
    c.brain_learn_rate = 0.01;
    c.capture_interval_frames = 10;
    c.lifecycle_interval_frames = 10;
    c.magnetic_strength = 0.0;

    let mut sim = Sim::new(c);
    for _ in 0..30 {
        sim.step();
    }
    assert_eq!(sim.state_hash(), GOLDEN_HASH_30F, "full-pipeline state changed (regression)");
}
