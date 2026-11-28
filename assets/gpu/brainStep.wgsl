// =============================================================================
// Brain layer on GPU  (M-G3).
//
// Three entry points, run at the START of each frame's encoder (before binning),
// mirroring `Sim::step` order where brain.step + mutate_needs precede the spatial
// hash / force pass:
//
//   clearCounts : zero the per-(brain, need) matter counters.
//   countMatter : particle-parallel atomic counts — for each matter particle,
//                 increment counters of every alive brain whose need target color
//                 matches and which lies within urgeRadius (plain euclidean, no
//                 wrap — exactly `BrainLayer::count_matter_within`).
//   brainStep   : one workgroup per brain slot. Forward pass (documented net:
//                 ALWAYS depth 2, NO biases; H = largest h<=32 with s*h+h^2+m*h <=
//                 1024; W1 col-major [h][s], W2 col-major [h][h], Wout row-major
//                 [m][h]), metrics from the counts, delta-rule learning, and the
//                 hash-based needs mutation (`BrainLayer::mutate_needs`).
//
// This is a REWRITE of the SandboxScience reference `brainStep.wgsl` (single/double
// layer by S+M, with biases) to the documented math, and of its metric/normalization
// to the corrected CPU:
//   * numMatterApprox excludes ALL special bands (raw brain count + neurons + sense),
//     not just neurons+sense.
//   * PI pinned to std::f32::consts::PI via hexfloat (same as forces.wgsl).
//   * Sense inputs are read at their FIXED canonical index (numMatterOnly + numBrainsRaw +
//     numNeurons + sLocal) — sense particles are never relabeled, so this equals the
//     CPU's type_to_idx lookup. (NOT numBrainBand: the clone pool sits at the END of the
//     particle array, not between brains and neurons.)
//   * Brain particle index comes from the CPU-uploaded `brainIdx` array (recomputed at
//     low frequency after lifecycle events), matching `build_type_to_idx`.
//
// Determinism: forward/learning/mutation are per-brain disjoint (no atomics) and use
// the same op order as the corrected CPU, so given identical inputs they are
// bit-identical. Metrics are integer counts (order-independent). Only the force pass
// carries neighbor-order jitter, per the approved determinism bar.
// =============================================================================

const NEEDS_PER_BRAIN : u32 = 8u;
const WEIGHT_BUDGET   : u32 = 1024u;
const NEEDS_SIZE      : u32 = NEEDS_PER_BRAIN * 4u; // 32
const GENOME_STRIDE   : u32 = NEEDS_SIZE + WEIGHT_BUDGET; // 1056
const MAX_S : u32 = 32u;
const MAX_M : u32 = 32u;
const MAX_H : u32 = 32u;

// Bit-exact with Rust std::f32::consts::PI: f32 PI is bits 0x40490FDB, i.e. mantissa
// field 0x490FDB -> 24-digit hex fraction 0x921FB6 at p1 (the old 0x1.490FDBp1 =
// 2.5708 had treated the 23-bit field as a 24-digit fraction; PI/old ~ 1.22).
const PI_CONST = 0x1.921FB6p1;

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

// Per-frame brain-layer options. Field order mirrors the Rust `BrainOpts` repr(C)
// uniform (binding is by index). Written once per frame before submission.
struct BrainOpts {
    numTypes: u32,        // matter color count
    numSlots: u32,        // brain slots = num_brains + clone pool
    numSense: u32,        // sense neurons total
    numNeurons: u32,      // motor neurons total
    numBrainBand: u32,    // brain band width (num_brains + clone pool); used by cat(), NOT for indices
    numBrainsRaw: u32,    // cfg.num_brains (numMatterApprox excludes the raw count)
    numParticles: u32,    // TOTAL particle count (matter + specials + pool) -> numMatterApprox
    numMatterOnly: u32,   // matter-only count: base of fixed canonical special indices
    learnRate: f32,       // cfg.brain_learn_rate
    simWidth: f32,
    simHeight: f32,
    urgeRadius: f32,
    mutateSeed: u32,      // cfg.seed constant (hash-based mutation salt seed)
    frame: u32,           // current frame (low 32 bits; CPU casts u64 -> u32 the same way)
    disrupt: u32,         // C7: 1 if a self-model disruption window is active this frame
    disruptMag: f32,      // C7: std-dev of the disruption noise (cfg.rnn_disruption_magnitude)
    perturb: f32,         // L1: one-shot latent kick magnitude for this frame (0 = off)
};

// ---- hash-based Gaussian (verbatim port of `rng::hash_u32` / `gauss3`) --------
// u32 arithmetic wraps mod 2^32 in WGSL, matching Rust's wrapping ops exactly.
fn hash_u32(n: u32) -> f32 {
    var x = n * 747796405u + 2891336453u;
    x = (x ^ (x >> 16u)) * 2246822507u;
    x = (x ^ (x >> 13u)) * 3266489909u;
    x ^= x >> 16u;
    return f32(x) / 4294967295.0;
}

fn gauss3(salt: u32, seed: u32) -> f32 {
    let a = hash_u32(salt * 31u + seed);
    let b = hash_u32(salt * 61u + seed + 1u);
    let c = hash_u32(salt * 97u + seed + 2u);
    return (a + b + c - 1.5) * 1.1547;
}

// =============================================================================
// clearCounts — zero the atomic counters (slots * 8).
// =============================================================================
@group(0) @binding(0) var<storage, read_write> counts : array<atomic<u32>>;

@compute @workgroup_size(64)
fn clearCounts(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= arrayLength(&counts)) { return; }
    atomicStore(&counts[id.x], 0u);
}

// =============================================================================
// countMatter — particle-parallel metric counts.
// Thread i handles particle i; matter only; for each alive brain within
// urgeRadius, increment the counters of every need whose target color matches.
// =============================================================================
@group(0) @binding(0) var<storage, read> particles : array<Particle>;
@group(0) @binding(1) var<storage, read> needTargets : array<u32>; // [slots*8] static
@group(0) @binding(2) var<storage, read> brainIdx : array<i32>;    // slot -> particle idx (-1 none)
@group(0) @binding(3) var<storage, read> alive_arr : array<u32>;   // 1/0 per slot
@group(0) @binding(4) var<storage, read_write> counts_rw : array<atomic<u32>>;

@group(1) @binding(0) var<uniform> opts : BrainOpts;

@compute @workgroup_size(64)
fn countMatter(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= arrayLength(&particles)) { return; }
    let p = particles[id.x];
    let t = u32(floor(p.particleType));
    if (t >= opts.numTypes) { return; } // matter only

    let r2 = opts.urgeRadius * opts.urgeRadius;
    for (var b = 0u; b < opts.numSlots; b += 1u) {
        if (alive_arr[b] == 0u) { continue; }
        let bi = brainIdx[b];
        if (bi < 0) { continue; }
        let bp = particles[bi];
        let dx = p.x - bp.x;
        let dy = p.y - bp.y;
        if (dx * dx + dy * dy >= r2) { continue; }
        for (var k = 0u; k < NEEDS_PER_BRAIN; k += 1u) {
            if (needTargets[b * NEEDS_PER_BRAIN + k] == t) {
                atomicAdd(&counts_rw[b * NEEDS_PER_BRAIN + k], 1u);
            }
        }
    }
}

// =============================================================================
// brainStep — one workgroup per brain slot (64 threads).
//
// NAGA / UNIFORM CONTROL FLOW: the only early return is on workgroup_id (uniform
// across the workgroup). Every workgroupBarrier() sits at function scope and is
// reached by all 64 threads. Per-workgroup conditions naga cannot prove uniform
// (alive flag, brain index read from storage) become FLAGS gating straight-line
// work; they never cause an early return and never wrap a barrier.
// =============================================================================
@group(0) @binding(0) var<storage, read_write> particles_rw : array<Particle>;
@group(0) @binding(1) var<storage, read_write> genome : array<f32>;
@group(0) @binding(2) var<storage, read> owners : array<u32>; // [numSense + numNeurons]
@group(0) @binding(3) var<storage, read> brainIdx_ro : array<i32>;
@group(0) @binding(4) var<storage, read> counts_ro : array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> brainMetrics : array<f32>; // [slots*8]
@group(0) @binding(6) var<storage, read_write> neuronMods_rw : array<f32>;
@group(0) @binding(7) var<storage, read> alive_arr_bs : array<u32>;

@group(1) @binding(0) var<uniform> opts_bs : BrainOpts;

var<workgroup> wg_senseList : array<u32, MAX_S>;
var<workgroup> wg_motorList : array<u32, MAX_M>;
var<workgroup> wg_inputs    : array<f32, MAX_S>;
var<workgroup> wg_h1        : array<f32, MAX_H>;
var<workgroup> wg_h2        : array<f32, MAX_H>;
var<workgroup> wg_metric    : array<f32, NEEDS_PER_BRAIN>;
var<workgroup> wg_err       : array<f32, NEEDS_PER_BRAIN>;
var<workgroup> wg_S : u32;
var<workgroup> wg_M : u32;

@compute @workgroup_size(64)
fn brainStep(@builtin(workgroup_id) wid : vec3u,
             @builtin(local_invocation_id) lid : vec3u) {
    let brainId = wid.x;
    // The ONLY early return: uniform across the workgroup (derived from workgroup_id).
    if (brainId >= opts_bs.numSlots) { return; }
    let tid = lid.x;

    let genomeBase = brainId * GENOME_STRIDE;
    let weightBase = genomeBase + NEEDS_SIZE;
    let bi = brainIdx_ro[brainId];
    // FLAG: forward/metrics/learning need a live brain particle (CPU `continue`s on bi<0).
    // Mutation runs for every ALIVE brain regardless of bi (CPU mutate_needs checks only alive).
    let doWork = (alive_arr_bs[brainId] == 1u) && (bi >= 0);

    // ---- Phase 1: ownership lists (thread 0 scans; arrays are small) -----------
    // Thread 0 ALWAYS initializes wg_S/wg_M (dead slots get 0/0): reading
    // uninitialized workgroup memory is UB in WGSL and must be avoided.
    if (tid == 0u) {
        var countS : u32 = 0u;
        if (doWork) {
            for (var i = 0u; i < opts_bs.numSense && countS < MAX_S; i += 1u) {
                if (owners[i] == brainId) { wg_senseList[countS] = i; countS += 1u; }
            }
        }
        wg_S = countS;
        var countM : u32 = 0u;
        if (doWork) {
            for (var i = 0u; i < opts_bs.numNeurons && countM < MAX_M; i += 1u) {
                if (owners[opts_bs.numSense + i] == brainId) { wg_motorList[countM] = i; countM += 1u; }
            }
        }
        wg_M = countM;
    }
    workgroupBarrier();

    let S = wg_S;
    let M = wg_M;
    // Documented net shape: H = largest h in [1..=32] with s*h + h^2 + m*h <= 1024.
    var H : u32 = 1u;
    for (var cand = 1u; cand <= MAX_H; cand += 1u) {
        if (S * cand + cand * cand + M * cand <= WEIGHT_BUDGET) { H = cand; } else { break; }
    }

    // ---- Phase 2: gather inputs x[j] = owned sense j's signal ------------------
    // Sense sLocal has fixed canonical index numMatterOnly + numBrainsRaw + numNeurons + sLocal
    // (layout: matter, BRAIN particles (raw count), motors, sense, clone pool at the end —
    // see `Sim::new`; the clone pool does NOT sit between brains and neurons).
    let senseBaseIdx = opts_bs.numMatterOnly + opts_bs.numBrainsRaw + opts_bs.numNeurons;
    if (doWork && tid < S) {
        wg_inputs[tid] = particles_rw[senseBaseIdx + wg_senseList[tid]].signal;
    } else if (tid < MAX_S) {
        wg_inputs[tid] = 0.0;
    }
    workgroupBarrier();

    workgroupBarrier();

    // ---- Phase 3: forward pass (depth 2, no biases) -----------------------------
    // h1[hi] = tanh( sum_j W1[hi*s + j] * x[j] )   (W1 col-major [h][s])
    if (doWork && tid < H) {
        var acc : f32 = 0.0;
        for (var j = 0u; j < S; j += 1u) { acc += genome[weightBase + tid * S + j] * wg_inputs[j]; }
        wg_h1[tid] = tanh(acc);
    }
    workgroupBarrier();

    // h2[hi] = tanh( sum_j W2[hi*h + j] * h1[j] )  (W2 col-major [h][h])
    if (doWork && tid < H) {
        var acc : f32 = 0.0;
        for (var j = 0u; j < H; j += 1u) { acc += genome[weightBase + S * H + tid * H + j] * wg_h1[j]; }
        wg_h2[tid] = tanh(acc);
    }
    workgroupBarrier();

    // out[mi] = clamp(tanh( sum_hi Wout[mi*h + hi] * h2[hi] ), -1, 1)   (Wout row-major [m][h])
    // Written to neuronMods at the owned motor's local index (disjoint across brains).
    if (doWork && tid < M) {
        let nLocal = wg_motorList[tid];
        var acc : f32 = 0.0;
        for (var hi = 0u; hi < H; hi += 1u) { acc += genome[weightBase + S * H + H * H + tid * H + hi] * wg_h2[hi]; }
        var outVal : f32 = clamp(tanh(acc), -1.0, 1.0);
        // C7: deterministic per-(frame, motor) noise — MUST match brain.rs salt/seed exactly.
        if (opts_bs.disrupt == 1u) {
            let salt = opts_bs.frame * 10000u + nLocal;
            outVal += gauss3(salt, opts_bs.mutateSeed) * opts_bs.disruptMag;
        }
        // L1: one-shot signed kick (alternating sign by motor local), matches brain.rs.
        if (opts_bs.perturb != 0.0) {
            let sgn = select(1.0, -1.0, (nLocal % 2u) == 1u);
            outVal += opts_bs.perturb * sgn;
        }
        neuronMods_rw[nLocal] = outVal;
    }
    workgroupBarrier();

    // ---- Phase 4: metrics from the atomic counts ---------------------------------
    if (doWork && tid < NEEDS_PER_BRAIN) {
        let count = f32(atomicLoad(&counts_ro[brainId * NEEDS_PER_BRAIN + tid]));
        // numMatterApprox excludes ALL special bands (raw brain count), matching CPU.
        let numMatterApprox = max(f32(opts_bs.numParticles) - f32(opts_bs.numBrainsRaw + opts_bs.numNeurons + opts_bs.numSense), 1.0);
        let area = opts_bs.simWidth * opts_bs.simHeight;
        let uR = max(opts_bs.urgeRadius, 1.0);
        let expected = numMatterApprox * PI_CONST * uR * uR / area / f32(opts_bs.numTypes);
        wg_metric[tid] = count / max(expected, 0.001);
    }
    workgroupBarrier();

    // mean metric -> brain particle signal + per-need metrics out (disjoint per slot).
    if (doWork) {
        var sumMetric : f32 = 0.0;
        for (var k = 0u; k < NEEDS_PER_BRAIN; k += 1u) { sumMetric += wg_metric[k]; }
        let meanMetric = sumMetric / f32(NEEDS_PER_BRAIN);
        // Two independent guards: thread 0 does BOTH (the metrics branch would
        // otherwise shadow the signal write via `else if`).
        if (tid < NEEDS_PER_BRAIN) { brainMetrics[brainId * NEEDS_PER_BRAIN + tid] = wg_metric[tid]; }
        if (tid == 0u) { particles_rw[bi].signal = meanMetric; }
    }
    workgroupBarrier();

    // ---- Phase 5: teaching signal -------------------------------------------------
    if (tid < NEEDS_PER_BRAIN) {
        if (doWork) {
            let needBase = genomeBase + tid * 4u;
            let sp = genome[needBase + 1u];
            let sc = genome[needBase + 2u];
            let gn = genome[needBase + 3u];
            wg_err[tid] = clamp((sp - wg_metric[tid]) / max(sc, 0.1), -1.0, 1.0) * gn;
        } else {
            wg_err[tid] = 0.0; // keep workgroup memory defined for the sum below
        }
    }
    workgroupBarrier();

    var sumErr : f32 = 0.0;
    for (var k = 0u; k < NEEDS_PER_BRAIN; k += 1u) { sumErr += wg_err[k]; }
    let teach = sumErr / f32(NEEDS_PER_BRAIN);
    let doLearn = doWork && (opts_bs.learnRate > 0.0) && (S > 0u) && (M > 0u) && (abs(teach) >= 0.001);

    // ---- Phase 6: delta-rule learning (each weight updated exactly once) ----------
    // Output layer: dWout[mi][hi] = lr * teach * h2[hi];  Wout row-major [m][h].
    // Row stride is H (NOT M): mi = e/H, hi = e%H. (The transposed mi=e/M, hi=e%M
    // version writes out of the slot when H != M — verified OOB corruption.)
    if (doLearn) {
        for (var e = tid; e < H * M; e += 64u) {
            let mi = e / H;
            let hi = e - mi * H;
            let idx = weightBase + S * H + H * H + mi * H + hi;
            genome[idx] = clamp(genome[idx] + opts_bs.learnRate * teach * wg_h2[hi], -2.0, 2.0);
        }
    }
    workgroupBarrier();

    // Hidden 2: dW2[hi][j] = lr * teach * h1[j];  W2 col-major [h][h].
    if (doLearn) {
        for (var e = tid; e < H * H; e += 64u) {
            let hi = e / H;
            let j = e - hi * H;
            let idx = weightBase + S * H + hi * H + j;
            genome[idx] = clamp(genome[idx] + opts_bs.learnRate * teach * wg_h1[j], -2.0, 2.0);
        }
    }
    workgroupBarrier();

    // Hidden 1: dW1[hi][j] = lr * teach * x[j];  W1 col-major [h][s].
    if (doLearn) {
        for (var e = tid; e < S * H; e += 64u) {
            let hi = e / S;
            let j = e - hi * S;
            let idx = weightBase + hi * S + j;
            genome[idx] = clamp(genome[idx] + opts_bs.learnRate * teach * wg_inputs[j], -2.0, 2.0);
        }
    }
    workgroupBarrier();

    // ---- Phase 7: needs mutation (hash-based; CPU `mutate_needs`, alive only) -----
    if (alive_arr_bs[brainId] == 1u && tid < NEEDS_PER_BRAIN) {
        let k = tid;
        let base = genomeBase + k * 4u;
        let ch = 0.02 + 0.98 * hash_u32(brainId * 40u + k);
        // CPU: salt_sp = (frame*1000 + b*40 + k) as u32 — low 32 bits only, so the
        // u32 product below is identical.
        let saltSp = opts_bs.frame * 1000u + brainId * 40u + k;
        let saltSc = saltSp + 1u;
        let saltG = saltSp + 2u;
        genome[base + 1u] = clamp(genome[base + 1u] + gauss3(saltSp, opts_bs.mutateSeed) * 0.005 * ch, 0.1, 3.0);
        genome[base + 2u] = clamp(genome[base + 2u] * (1.0 + gauss3(saltSc, opts_bs.mutateSeed) * 0.003 * ch), 0.05, 2.0);
        genome[base + 3u] = clamp(genome[base + 3u] + gauss3(saltG, opts_bs.mutateSeed) * 0.003 * ch, 0.0, 3.0);
    }
}
