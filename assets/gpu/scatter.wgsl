// Scatter the sorted force output back to canonical (identity) order using the
// order[] mapping written by particleSort.
@group(0) @binding(0) var<storage, read> sorted : array<Particle>;
@group(0) @binding(1) var<storage, read> order : array<u32>;
@group(0) @binding(2) var<storage, read_write> dest : array<Particle>;

struct Particle {
    x : f32,
    y : f32,
    vx : f32,
    vy : f32,
    particleType : f32,
    control : f32,
    signal  : f32,
    goalB   : f32,
    driveTarget : f32,
    driveScale  : f32,
    driveGain   : f32,
};

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= arrayLength(&order)) { return; }
    dest[order[id.x]] = sorted[id.x];
}
