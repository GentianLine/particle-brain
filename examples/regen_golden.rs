use particle_brain::config::Config;
use particle_brain::sim::Sim;

fn main() {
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

    for run in 0..2 {
        let mut sim = Sim::new(c.clone());
        for _ in 0..30 {
            sim.step();
        }
        println!("run{} hash={:x}", run, sim.state_hash());
    }
}
