// particleSort (+ order mapping) — copied from SandboxScience
// assets/particle-brain-gpu/shaders/compute/particleSort.wgsl with one addition:
// `order[newIdx] = id.x` so the canonical (identity) array can be restored after the
// force pass. Within-bin ordering is atomic-cursor order (non-deterministic, allowed).
struct SimOptions {
    simWidth: f32,
    simHeight: f32,
    gridWidth: u32,
    gridHeight: u32,
    cellSize: f32,
    numParticles: u32,
    numTypes: u32,
    particleSize: f32,
    particleOpacity: f32,
    isWallRepel: u32,
    isWallWrap: u32,
    forceFactor: f32,
    frictionFactor: f32,
    repel: f32,
    extendedGridWidth: u32,
    extendedGridHeight: u32,
    gridOffsetX: u32,
    gridOffsetY: u32,
    mirrorWrapCount: u32,
    cellSubdivisions: u32,
    matrixStride: u32,
    numUrges: u32,
    neuronRadius: f32,
    isDebugConnections: u32,
    numSenseNeurons: u32,
    senseRadius: f32,
    magneticStrength: f32,
};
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

@group(0) @binding(0) var<storage, read> source : array<Particle>;
@group(0) @binding(1) var<storage, read_write> destination : array<Particle>;
@group(0) @binding(2) var<storage, read> binOffset : array<u32>;
@group(0) @binding(3) var<storage, read_write> binSize : array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> order : array<u32>;

@group(1) @binding(0) var<uniform> options: SimOptions;

@compute @workgroup_size(64)
fn sortParticles(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= options.numParticles) { return; }

    let particle = source[id.x];

    var gridSize: vec2i;
    var adjustedPosition = vec2f(particle.x, particle.y);
    if (options.isWallWrap == 0u && options.isWallRepel == 0u) {
        gridSize = vec2i(i32(options.extendedGridWidth), i32(options.extendedGridHeight));
        adjustedPosition += vec2f(f32(options.gridOffsetX) * options.cellSize, f32(options.gridOffsetY) * options.cellSize);
    } else {
        gridSize = vec2i(i32(options.gridWidth), i32(options.gridHeight));
    }

    let binId = vec2i(
        clamp(i32(floor(adjustedPosition.x / options.cellSize)), 0, gridSize.x - 1),
        clamp(i32(floor(adjustedPosition.y / options.cellSize)), 0, gridSize.y - 1)
    );
    let binIndex = u32(binId.y * gridSize.x + binId.x);

    let newParticleIndex = binOffset[binIndex] + atomicAdd(&binSize[binIndex], 1u);
    destination[newParticleIndex] = particle;
    order[newParticleIndex] = id.x; // ADDED: canonical-order mapping for scatter-back
}
