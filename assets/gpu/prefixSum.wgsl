// Iterative parallel prefix sum — copied verbatim from SandboxScience
// assets/particle-brain-gpu/shaders/compute/binPrefixSum.wgsl.
//
// Run log2(len) times with doubling stepSize, ping-ponging between two buffers.
// The input array is the fillBinSize output (counts shifted right by one, leading zero),
// so the resulting INCLUSIVE sum equals the EXCLUSIVE bin offsets we need:
//   offset[b] = #particles in bins < b = start index of bin b.
@group(0) @binding(0) var<storage, read> source : array<u32>;
@group(0) @binding(1) var<storage, read_write> destination : array<u32>;
@group(0) @binding(2) var<uniform> stepSize : u32;

@compute @workgroup_size(64)
fn prefixSumStep(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= arrayLength(&source)) { return; }

    if (id.x < stepSize) {
        destination[id.x] = source[id.x];
    } else {
        destination[id.x] = source[id.x - stepSize] + source[id.x];
    }
}
