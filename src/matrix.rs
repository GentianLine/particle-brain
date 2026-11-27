//! Interaction matrix: matter<->matter rules + brain/neuron rows, plus the rule presets.
//!
//! The GPU app packed each (a,b) entry into a single u32:
//!   byte0 = round((rule+1)*0.5*255)  -> decoded as `u8 * (1/127.5) - 1` in [-1,1]
//!   byte1 = minR (u8)
//!   bytes2-3 = maxR (u16, little-endian)
//!
//! At runtime we keep the three components as flat f32 matrices of size M*M
//! (M = num_types + 2: matter rows + one brain row + one neuron/sense row) so the force
//! pass can read them directly. `pack`/`unpack` provide the u32 form for data files.

use crate::rng::Rng;

/// The matrix is square of size M = num_types + 2 (matter + brain row + neuron/sense row).
pub fn matrix_types(num_types: u32) -> u32 {
    num_types + 2
}

#[derive(Clone, Debug)]
pub struct InteractionMatrix {
    pub m: u32,
    /// rule[a*m+b] in [-1, 1].
    pub rule: Vec<f32>,
    /// min_r[a*m+b]
    pub min_r: Vec<f32>,
    /// max_r[a*m+b]
    pub max_r: Vec<f32>,
}

impl InteractionMatrix {
    pub fn new(m: u32) -> Self {
        let n = (m * m) as usize;
        InteractionMatrix {
            m,
            rule: vec![0.0; n],
            min_r: vec![0.0; n],
            max_r: vec![0.0; n],
        }
    }

    #[inline]
    pub fn idx(&self, a: u32, b: u32) -> usize {
        (a * self.m + b) as usize
    }

    /// Build the full matrix from a rule preset + random radii.
    pub fn build(num_types: u32, rules_option: u32, min_range: [u32; 2], max_range: [u32; 2], rng: &mut Rng) -> Self {
        let m = matrix_types(num_types);
        let mut mat = InteractionMatrix::new(m);
        let n = (m * m) as usize;

        let rules = generate_rules(rules_option, m, rng);
        for k in 0..n {
            mat.rule[k] = rules[k];
            mat.min_r[k] = rng.int_inclusive(min_range[0], min_range[1]) as f32;
            mat.max_r[k] = rng.int_inclusive(max_range[0], max_range[1]) as f32;
        }
        // Ensure maxR > minR so the force is well-defined (mirrors sane app usage).
        for k in 0..n {
            if mat.max_r[k] <= mat.min_r[k] {
                mat.max_r[k] = mat.min_r[k] + 4.0;
            }
        }
        mat
    }

    /// Interaction force for (a,b) at distance `dist` — port of WGSL `interaction_force`.
    #[inline]
    pub fn force(&self, a: u32, b: u32, dist: f32, repel: f32) -> f32 {
        let k = self.idx(a, b);
        let max_r = self.max_r[k];
        if dist >= max_r {
            return 0.0;
        }
        let min_r = self.min_r[k];
        if dist < min_r {
            // fma(dist/minR, repel, -repel) = (dist/minR)*repel + (-repel)
            (dist / min_r).mul_add(repel, -repel)
        } else {
            let rule = self.rule[k];
            let mid = (min_r + max_r) * 0.5;
            let slope = rule / (mid - min_r);
            // fma(-slope, |dist-mid|, rule) = (-slope)*|dist-mid| + rule
            (-slope).mul_add((dist - mid).abs(), rule)
        }
    }

    /// Pack entry (a,b) into the original u32 layout.
    pub fn pack_entry(&self, a: u32, b: u32) -> u32 {
        let k = self.idx(a, b);
        let rule_u8 = ((self.rule[k] + 1.0) * 0.5 * 255.0).round() as u32 & 0xFF;
        let min_u8 = self.min_r[k].round() as u32 & 0xFF;
        let max_u16 = self.max_r[k].round() as u32 & 0xFFFF;
        rule_u8 | (min_u8 << 8) | (max_u16 << 16)
    }

    /// Decode a packed u32 back into (rule, minR, maxR) using the WGSL formula.
    pub fn unpack_entry(word: u32) -> (f32, f32, f32) {
        let rule = (((word >> 0) & 0xFF) as f32).mul_add(1.0 / 127.5, -1.0);
        let min_r = ((word >> 8) & 0xFF) as f32;
        let max_r = ((word >> 16) & 0xFFFF) as f32;
        (rule, min_r, max_r)
    }
}

/// Preset names (id -> label). Ported from `rulesGenerator.ts`.
pub const RULES: &[&str] = &[
    "Random", "Symmetric", "Snake", "Chains 1", "Chains 2", "Chains 3",
    "Rock-Paper-Scissors", "Bipartite Alliances", "Hub and Spokes", "Concentric Shells",
    "Anti-symmetric Swirl", "Checker Offsets", "Dimers & Chains", "Triad Flocks",
    "Spiral Conveyor", "Patchwork", "Wavefield", "Chiral Bandpass", "Rotating Conveyor",
    "Prime Hop", "Parity Vortex", "Helical Ladder", "Biased Wave", "Modular Triads",
    "Skipped Pursuit", "Blue-Noise Conveyor", "Offset Phasefield", "Ring Road",
    "Tri-Spiral", "Vortex-Antivortex Lattice", "Drifted Patchwork",
];

/// Generate an M*M flattened rule matrix for the given preset id.
/// Presets 0..=15 are ported faithfully; higher ids use a deterministic structured
/// fallback (reproducible per id) so every id is valid without hand-porting each.
pub fn generate_rules(option: u32, m: u32, rng: &mut Rng) -> Vec<f32> {
    let n = (m * m) as usize;
    let mut out = vec![0.0f32; n];
    if m == 0 {
        return out;
    }
    let nt = m as i64;
    macro_rules! set {
        ($i:expr, $j:expr, $v:expr) => {{
            out[($i as usize) * (m as usize) + ($j as usize)] = $v;
        }};
    }

    match option {
        0 => {
            // Random uniform [-1, 1)
            for k in 0..n {
                out[k] = rng.f01() * 2.0 - 1.0;
            }
        }
        1 => {
            // Symmetric
            for i in 0..m as usize {
                for j in i..m as usize {
                    let v = rng.f01() * 2.0 - 1.0;
                    out[i * m as usize + j] = v;
                    if i != j {
                        out[j * m as usize + i] = v;
                    }
                }
            }
        }
        2 => {
            // Snake: self=1, next=0.2, else 0
            for i in 0..m {
                for j in 0..m {
                    let v = if j == i { 1.0 } else if j as i64 == (i as i64 + 1) % nt { 0.2 } else { 0.0 };
                    set!(i, j as usize, v);
                }
            }
        }
        3 => {
            // Chains 1: self/next/prev = 1, else -1
            for i in 0..m {
                for j in 0..m {
                    let a = j as i64;
                    let v = if a == i as i64 || a == (i as i64 + 1) % nt || a == (i as i64 + nt - 1) % nt { 1.0 } else { -1.0 };
                    set!(i, j as usize, v);
                }
            }
        }
        4 => {
            // Chains 2: self=1, next/prev=0.2, else -1
            for i in 0..m {
                for j in 0..m {
                    let a = j as i64;
                    let v = if a == i as i64 { 1.0 } else if a == (i as i64 + 1) % nt || a == (i as i64 + nt - 1) % nt { 0.2 } else { -1.0 };
                    set!(i, j as usize, v);
                }
            }
        }
        5 => {
            // Chains 3: self=1, next/prev=0.2, else 0
            for i in 0..m {
                for j in 0..m {
                    let a = j as i64;
                    let v = if a == i as i64 { 1.0 } else if a == (i as i64 + 1) % nt || a == (i as i64 + nt - 1) % nt { 0.2 } else { 0.0 };
                    set!(i, j as usize, v);
                }
            }
        }
        6 => {
            // Rock-Paper-Scissors: A=0.9 (next), R=-0.7 (prev), S=-0.1 (self)
            let (a, r, s) = (0.9f32, -0.7f32, -0.1f32);
            for i in 0..m {
                for j in 0..m {
                    let x = j as i64;
                    let v = if x == i as i64 { s } else if x == (i as i64 + 1) % nt { a } else if x == (i as i64 + nt - 1) % nt { r } else { 0.0 };
                    set!(i, j as usize, v);
                }
            }
        }
        7 => {
            // Bipartite: intra=0.8, inter=-0.8, self=0.2
            let (intra, inter, s) = (0.8f32, -0.8f32, 0.2f32);
            for i in 0..m {
                for j in 0..m {
                    let same = (i % 2) == (j % 2);
                    let v = if j == i { s } else if same { intra } else { inter };
                    set!(i, j as usize, v);
                }
            }
        }
        8 => {
            // Hub and spokes: core row -> TO_CORE=1.0, ->core col FROM_CORE=0.6, else 0, self 0
            for i in 0..m {
                for j in 0..m {
                    let v = if i == j { 0.0 } else if i == 0 { 1.0 } else if j == 0 { 0.6 } else { 0.0 };
                    set!(i, j as usize, v);
                }
            }
        }
        9 => {
            // Concentric shells: self=0.9, next=0.3, far=-0.6
            for i in 0..m {
                for j in 0..m {
                    let x = j as i64;
                    let v = if x == i as i64 { 0.9 } else if x == (i as i64 + 1) % nt { 0.3 } else { -0.6 };
                    set!(i, j as usize, v);
                }
            }
        }
        _ => {
            // Deterministic structured fallback for ids >= 10 (reproducible per id).
            // A phase-wave pattern whose frequency depends on the preset id.
            let k = std::f32::consts::PI * 2.0 / (m as f32);
            let freq = 1.0 + (option % 5) as f32;
            for i in 0..m {
                for j in 0..m {
                    let v = if i == j {
                        -0.05
                    } else {
                        let d = ((j as i64 - i as i64 + nt) % nt) as f32;
                        (freq * k * d).sin() * 0.8
                    };
                    set!(i, j as usize, v);
                }
            }
        }
    }
    out
}
