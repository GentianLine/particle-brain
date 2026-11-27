// =============================================================================
// Full electrical force pass  (M-G2).
//
// Faithful port of `src/physics.rs::compute_forces` — the single source of truth.
// Replaces the M-G1 matter-only `forcesMatter.wgsl`; when
// `electrical.enabled == 0` it reduces exactly to the matter-matter pass, so the
// M-G1 acceptance tests keep passing unchanged.
//
// Corrections vs the SandboxScience reference (`particleComputeForces.wgsl`),
// which is known to contain errors (we follow the corrected CPU):
//   * The interaction matrix is bound as plain f32 arrays (rule/minR/maxR) — no u32
//     packing and no 1/127.5 rule rounding, so it matches `InteractionMatrix::force`
//     bit-for-bit.
//   * Motor actuation is felt by MATTER during its own scan: a target-color matter
//     particle within urgeRadius of a *healthy* firing motor gets pushed/pulled.
//     The reference applied this to the NEURON and read `drive` AFTER the loop, so
//     the term was inert (0). We compute it in-loop from `neuronMods`, health-gated.
//   * `numMatterApprox` uses the RAW brain count (excludes the special bands), matching
//     the corrected CPU. The reference subtracted the clone-pool-inclusive band width,
//     which over-counts the specials by the clone pool size.
//   * Sense smell/sound outputs are computed unconditionally (no `> 0` guard) so the
//     argmax / atan2 fallback values match the CPU exactly.
//   * Brain particles keep their signal/control unchanged (the reference zeroed control).
//
// Matrix storage: three plain f32 arrays of M*M entries, M = numTypes + 2
// (matter rows + one brain row + one neuron/sense row). Row `numTypes` is the brain
// row; row `numTypes+1` is the shared neuron/sense row.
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

// Electrical (brain/neuron/sense) options. Field order mirrors the Rust
// `ElectricalOptions` repr(C) uniform uploaded by the CPU.
struct ElectricalOptions {
    enabled: u32,
    numUrges: u32,        // brain band width = cfg.num_brains + cfg.num_clone_pool (cat)
    numBrainsRaw: u32,    // cfg.num_brains (numMatterApprox)
    numNeurons: u32,
    urgeRadius: f32,
    neuronRadius: f32,
    urgeForce: f32,
    cohesion: f32,
    numSenseNeurons: u32,
    senseRadius: f32,
    senseConeHalfAngle: f32, // radians
    senseMode: u32,           // 0 = cycle sight/smell/sound; 1/2/3 = all of one kind
    brainGain: f32,
};

// Bit-exact with Rust std::f32::consts::{PI, TAU} (the CPU uses these in the sense
// normalizations). Hexfloat literals pin the exact f32 mantissa/exponent: f32 PI is
// 0x40490FDB, i.e. mantissa field 0x490FDB -> fraction 0x921FB6 at p1 (TAU doubles it).
const PI_CONST = 0x1.921FB6p1;
const TWO_PI_CONST = 0x1.921FB6p2;
const SENSE_SECTORS: u32 = 12u;

// Category: 0 matter, 1 brain, 2 motor neuron, 3 dormant, 4 sense neuron (== CPU).
fn cat(t: u32) -> u32 {
    if (t < options.numTypes) { return 0u; }
    if (t < options.numTypes + electrical.numUrges) { return 1u; }
    if (t < options.numTypes + electrical.numUrges + electrical.numNeurons) { return 2u; }
    if (t < options.numTypes + electrical.numUrges + electrical.numNeurons + electrical.numSenseNeurons) { return 4u; }
    if (t == options.numTypes + electrical.numUrges + electrical.numNeurons + electrical.numSenseNeurons) { return 3u; }
    return 2u; // fallback (matches CPU TypeBands::cat)
}

fn get_interaction(index: u32) -> vec3<f32> {
    return vec3<f32>(ruleArr[index], minRArr[index], maxRArr[index]);
}

fn interaction_force(interaction: vec3<f32>, dist: f32) -> f32 {
    let maxR = interaction.z;
    if (dist >= maxR) { return 0.0; }
    let minR = interaction.y;
    var force : f32;
    if (dist < minR) {
        force = fma(dist / minR, options.repel, -options.repel);
    } else {
        let rule = interaction.x;
        let mid = (minR + maxR) * 0.5;
        let slope = rule / (mid - minR);
        force = fma(-slope, abs(dist - mid), rule);
    }
    return force;
}

@group(0) @binding(0) var<storage, read> particlesSource : array<Particle>;
@group(0) @binding(1) var<storage, read_write> particlesDestination : array<Particle>;
@group(0) @binding(2) var<storage, read> binOffset : array<u32>;
@group(0) @binding(3) var<storage, read> ruleArr : array<f32>;
@group(0) @binding(4) var<storage, read> minRArr : array<f32>;
@group(0) @binding(5) var<storage, read> maxRArr : array<f32>;
@group(0) @binding(6) var<storage, read> neuronMods : array<f32>;
@group(0) @binding(7) var<storage, read> neuronHealth : array<f32>;

@group(1) @binding(0) var<uniform> options : SimOptions;
@group(2) @binding(0) var<uniform> deltaTime : f32;
@group(3) @binding(0) var<uniform> electrical : ElectricalOptions;

@compute @workgroup_size(64)
fn computeForces(@builtin(global_invocation_id) id : vec3u) {
    if (id.x >= options.numParticles) { return; }

    let half_width = options.simWidth * 0.5;
    let half_height = options.simHeight * 0.5;
    let is_wrapping = options.isWallWrap == 1u;
    let cellSubdivisions = i32(options.cellSubdivisions);

    var particle = particlesSource[id.x];
    let myType = u32(floor(particle.particleType)); // floor: robust to fractional clone tags
    let myCat = cat(myType);
    if (myCat == 3u) { particlesDestination[id.x] = particle; return; } // dormant: pass through
    let isMatter = myCat == 0u;
    let isBrain = myCat == 1u;
    let isNeuron = myCat == 2u;
    let isSense = myCat == 4u;

    // Local indices (only meaningful in their own category branches).
    let mIdx = select(0u, myType - options.numTypes - electrical.numUrges, isNeuron);
    let sIdx = select(0u, myType - options.numTypes - electrical.numUrges - electrical.numNeurons, isSense);
    let senseTarget = sIdx % options.numTypes;

    // Per-sensor mode (CPU: match on elec.sense_mode % 4).
    var senseModeLocal: u32 = 0u;
    switch (electrical.senseMode % 4u) {
        case 0u: { senseModeLocal = sIdx % 3u; }
        case 1u: { senseModeLocal = 0u; break; }
        case 2u: { senseModeLocal = 1u; break; }
        default: { senseModeLocal = 2u; break; }
    }

    // Heading for sight (from velocity).
    let vlen = length(vec2f(particle.vx, particle.vy));
    let hv = 1.0 / max(vlen, 0.001);
    let heading = vec2f(particle.vx, particle.vy) * hv;
    let cosHalfAngle = cos(electrical.senseConeHalfAngle);

    // ---- binning window (matches getBinInfo / M-G1) -------------------------
    var gridSize: vec2i;
    var adjustedPosition = vec2f(particle.x, particle.y);
    if (!is_wrapping && options.isWallRepel == 0u) {
        gridSize = vec2i(i32(options.extendedGridWidth), i32(options.extendedGridHeight));
        adjustedPosition += vec2f(f32(options.gridOffsetX) * options.cellSize, f32(options.gridOffsetY) * options.cellSize);
    } else {
        gridSize = vec2i(i32(options.gridWidth), i32(options.gridHeight));
    }
    let binId = vec2i(
        clamp(i32(floor(adjustedPosition.x / options.cellSize)), 0, gridSize.x - 1),
        clamp(i32(floor(adjustedPosition.y / options.cellSize)), 0, gridSize.y - 1)
    );

    var binXMin = binId.x - cellSubdivisions;
    var binYMin = binId.y - cellSubdivisions;
    var binXMax = binId.x + cellSubdivisions;
    var binYMax = binId.y + cellSubdivisions;
    if (!is_wrapping) {
        binXMin = max(0, binXMin);
        binYMin = max(0, binYMin);
        binXMax = min(gridSize.x - 1, binXMax);
        binYMax = min(gridSize.y - 1, binYMax);
    }

    let particlePosition = vec2f(particle.x, particle.y); // world coords (not padded)

    var fx: f32 = 0.0;
    var fy: f32 = 0.0;
    var localMagneticB: f32 = 0.0;
    var cohX: f32 = 0.0;
    var cohY: f32 = 0.0;
    // Sense accumulators.
    var seenCount: f32 = 0.0;
    var sectorScores = array<f32, SENSE_SECTORS>(
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    );
    var soundVecX: f32 = 0.0;
    var soundVecY: f32 = 0.0;
    var soundCount: f32 = 0.0;

    let eOn = electrical.enabled != 0u;
    let uR = max(electrical.urgeRadius, 1.0);
    let sR = max(electrical.senseRadius, 1.0);
    let nR = max(electrical.neuronRadius, 1.0);

    for (var binX = binXMin; binX <= binXMax; binX += 1) {
        for (var binY = binYMin; binY <= binYMax; binY += 1) {
            var realBinX = binX;
            var realBinY = binY;
            if (is_wrapping) {
                if (binX < 0) { realBinX = binX + gridSize.x; }
                else if (binX >= gridSize.x) { realBinX = binX - gridSize.x; }
                if (binY < 0) { realBinY = binY + gridSize.y; }
                else if (binY >= gridSize.y) { realBinY = binY - gridSize.y; }
            }
            let binIndex = u32(realBinY * gridSize.x + realBinX);
            let binStart = binOffset[binIndex];
            let binEnd = binOffset[binIndex + 1u];

            for (var j = binStart; j < binEnd; j += 1u) {
                if (j == id.x) { continue; } // skip self

                let other = particlesSource[j];
                let oType = u32(floor(other.particleType));
                let oCat = cat(oType);
                if (oCat == 3u) { continue; } // dormant: skip

                var r = vec2f(other.x, other.y) - particlePosition;
                if (is_wrapping) {
                    if (r.x >= half_width) { r.x -= options.simWidth; } else if (r.x <= -half_width) { r.x += options.simWidth; }
                    if (r.y >= half_height) { r.y -= options.simHeight; } else if (r.y <= -half_height) { r.y += options.simHeight; }
                }

                let distSquared = dot(r, r);
                if (distSquared < 0.0001) { continue; }
                let dist = sqrt(distSquared);
                let inv = 1.0 / dist;       // CPU computes one inverse and multiplies (not r/dist)
                let dx = r.x * inv;          // unit direction x
                let dy = r.y * inv;          // unit direction y

                // ---- 1) classic matter <-> matter rule -----------------------
                if (isMatter && oCat == 0u) {
                    let f = interaction_force(get_interaction(myType * options.matrixStride + oType), dist);
                    if (f != 0.0) { fx += dx * f; fy += dy * f; }
                }
                // ---- 1b) electrical <-> matter via the main matrix ------------
                // brain uses row numTypes; neuron/sense share row numTypes+1.
                else if (eOn && !isMatter && oCat == 0u) {
                    let rowIdx = options.numTypes + select(0u, 1u, isNeuron || isSense);
                    let f = interaction_force(get_interaction(rowIdx * options.matrixStride + oType), dist);
                    if (f != 0.0) { fx += dx * f; fy += dy * f; }
                }

                // ---- 2) motor actuation felt by MATTER (in-loop, health-gated) --
                // A target-color matter particle within urgeRadius of a healthy firing
                // motor is pushed/pulled. (Corrected: the reference made this inert.)
                if (isMatter && eOn && oCat == 2u && dist < uR) {
                    let nLocal = oType - options.numTypes - electrical.numUrges;
                    let nTarget = nLocal % options.numTypes;
                    if (nTarget == myType) {
                        let nIdx = min(nLocal, electrical.numNeurons - 1u);
                        if (neuronHealth[nIdx] >= 0.5) {
                            let drive = neuronMods[nIdx] * electrical.brainGain;
                            let fall = max(0.0, 1.0 - dist / uR);
                            fx += dx * (drive * electrical.urgeForce * fall);
                            fy += dy * (drive * electrical.urgeForce * fall);
                        }
                    }
                }

                // ---- 3) local magnetic B from motor neurons (matter only) ------
                // Gate AND falloff use neuronRadius.
                if (isMatter && eOn && oCat == 2u) {
                    if (dist < nR) {
                        localMagneticB += other.signal * max(0.0, 1.0 - dist / nR);
                    }
                }

                // ---- 4) cohesion: specials cling to body + avoid overlap -------
                if (!isMatter && eOn) {
                    if (oCat == 0u) {
                        if (dist < uR) {
                            let w = electrical.cohesion * max(0.0, 1.0 - dist / uR);
                            cohX += dx * w;
                            cohY += dy * w;
                        }
                    } else if (oCat == 1u || oCat == 2u || oCat == 4u) {
                        // special vs special: hard repel at close range, weak attract farther.
                        if (dist < 8.0) {
                            cohX -= dx * (electrical.cohesion * 2.0);
                            cohY -= dy * (electrical.cohesion * 2.0);
                        } else if (dist < uR * 0.6) {
                            cohX += dx * (electrical.cohesion * 0.3);
                            cohY += dy * (electrical.cohesion * 0.3);
                        }
                    }
                }

                // ---- 5) sense perception of its ONE target color ---------------
                if (isSense && eOn && oCat == 0u && oType == senseTarget && dist < sR) {
                    switch (senseModeLocal) {
                        case 0u: { // sight: only counts when the sensor has a heading
                            if (vlen > 0.001 && dot(vec2f(dx, dy), heading) > cosHalfAngle) { seenCount += 1.0; }
                        }
                        case 1u: { // smell: accumulate into 12 angular sectors
                            let ang = atan2(dy, dx) + PI_CONST; // [0, 2pi)
                            let sec = u32(ang / (TWO_PI_CONST / f32(SENSE_SECTORS))) % SENSE_SECTORS;
                            sectorScores[sec] += (sR - dist) / sR;
                        }
                        default: { // sound: vector sum of directions + count
                            soundVecX += dx;
                            soundVecY += dy;
                            soundCount += 1.0;
                        }
                    }
                }
            }
        }
    }

    // ---- Assemble new velocity (mirrors CPU compute_forces) -----------------
    let forceFactor = options.forceFactor * deltaTime * 60.0;

    var nvx = particle.vx + fx * forceFactor;
    var nvy = particle.vy + fy * forceFactor;

    // Local-magnetic Lorentz (matter): applied to the POST-force velocity, each
    // component using the other's pre-update value, scaled by dt (not dt*60).
    if (isMatter && eOn && options.magneticStrength != 0.0 && localMagneticB > 0.001) {
        let q = sin(particle.particleType * 2.3999632); // golden-angle hash of the type
        let bLocal = options.magneticStrength * localMagneticB;
        let oldVx = nvx;
        let oldVy = nvy;
        nvx += q * oldVy * bLocal * deltaTime;
        nvy -= q * oldVx * bLocal * deltaTime;
    }

    // Cohesion on specials' velocity (same forceFactor as the main force).
    if (!isMatter && eOn) {
        nvx += cohX * forceFactor;
        nvy += cohY * forceFactor;
    }

    var out = particle;
    out.vx = nvx;
    out.vy = nvy;

    // ---- Sense / neuron signal + control updates (mirrors CPU) ---------------
    if (isSense && eOn) {
        // Matter approximation excludes the special bands (raw brain count, not the
        // clone-pool-inclusive band width).
        let numMatterApprox = max(f32(options.numParticles) - f32(electrical.numBrainsRaw + electrical.numNeurons + electrical.numSenseNeurons), 1.0);
        let area = options.simWidth * options.simHeight;
        let expectedCount = numMatterApprox * PI_CONST * sR * sR / area / f32(options.numTypes);

        var newSignal: f32 = 0.0;
        var newControl: f32 = 0.0;
        switch (senseModeLocal) {
            case 0u: { // sight
                let expectedCone = expectedCount * (electrical.senseConeHalfAngle / PI_CONST);
                newSignal = clamp(seenCount / max(expectedCone, 0.001), 0.0, 1.0);
                newControl = 0.0;
            }
            case 1u: { // smell: argmax sector (first strict maximum wins)
                var best: u32 = 0u;
                for (var s = 1u; s < SENSE_SECTORS; s += 1u) {
                    if (sectorScores[s] > sectorScores[best]) { best = s; }
                }
                let expectedSec = expectedCount / f32(SENSE_SECTORS);
                newSignal = clamp(sectorScores[best] / max(expectedSec, 0.001), 0.0, 1.0);
                newControl = (f32(best) + 0.5) * (TWO_PI_CONST / f32(SENSE_SECTORS)) - PI_CONST;
            }
            default: { // sound
                newSignal = clamp(soundCount / max(expectedCount, 0.001), 0.0, 1.0);
                newControl = atan2(soundVecY, soundVecX);
            }
        }
        out.signal = mix(out.signal, newSignal, 0.25);
        out.control = newControl; // replaced directly for sense
    } else if (isNeuron && eOn) {
        // Firing display: signal tracks |drive| from neuronMods.
        let nIdx = min(mIdx, electrical.numNeurons - 1u);
        let drive = neuronMods[nIdx] * electrical.brainGain;
        out.signal = mix(out.signal, abs(drive), 0.2);
        out.control = 0.0;
    }
    // else (matter or brain): signal/control unchanged (== CPU `out = *p`).

    particlesDestination[id.x] = out;
}
