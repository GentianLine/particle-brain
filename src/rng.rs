//! Deterministic random source.
//!
//! The original GPU app used `Math.random()` everywhere (unseeded). For an agent to
//! reproduce an experiment exactly, every draw must come from a single seeded stream.
//! We use ChaCha12 (`rand_chacha`) which is fast and fully deterministic given the seed.
//!
//! IMPORTANT: reproducibility depends on the *order* of draws. The simulation consumes
//! randomness in a fixed order (init -> per-frame mutation/drift/damage -> lifecycle), so
//! the same seed always yields the same run.

use rand_chacha::ChaCha12Rng;
use rand::Rng as _; // bring trait methods (.gen, .gen_range) into scope anonymously
use rand::SeedableRng;

/// A seeded PRNG. All simulation randomness goes through one of these.
#[derive(Clone)]
pub struct Rng(ChaCha12Rng);

impl Rng {
    /// Create a stream from an explicit seed (reproducible).
    pub fn new(seed: u64) -> Self {
        Self(ChaCha12Rng::seed_from_u64(seed))
    }

    /// Create a stream seeded from the system time / OS entropy (non-reproducible).
    pub fn random() -> Self {
        Self(ChaCha12Rng::from_os_rng())
    }

    /// Draw a fresh 64-bit seed from OS entropy (used when `Config::seed` is `None`).
    pub fn random_seed() -> u64 {
        Self::random().0.random()
    }

    /// Draw the next u64 from the stream.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.0.random()
    }

    /// Uniform float in [0, 1).
    #[inline]
    pub fn f01(&mut self) -> f32 {
        self.0.random_range(0.0..1.0)
    }

    /// Uniform float in [a, b).
    #[inline]
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        self.0.random_range(a..b)
    }

    /// Uniform integer in [a, b] (inclusive), matching JS `Math.floor(Math.random()*(max-min+1))+min`.
    #[inline]
    pub fn int_inclusive(&mut self, a: u32, b: u32) -> u32 {
        if a >= b {
            return a;
        }
        self.0.random_range(a..(b + 1))
    }

    /// Uniform integer in [0, n).
    #[inline]
    pub fn below(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.0.random_range(0..n)
    }

    /// Standard normal (Box-Muller). Used for drift/damage where the app used Gaussian noise.
    #[inline]
    pub fn gauss(&mut self) -> f32 {
        let u1: f32 = self.0.random_range(1e-12..1.0);
        let u2: f32 = self.0.random_range(0.0..1.0);
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }

    /// In-place Fisher–Yates shuffle.
    pub fn shuffle<T>(&mut self, arr: &mut [T]) {
        for i in (1..arr.len()).rev() {
            let j = self.0.random_range(0..=(i as u32)) as usize;
            arr.swap(i, j);
        }
    }

}

/// The hash-based Gaussian used by `brainMutate.wgsl` (deterministic per (salt, seed)).
/// Ported verbatim — NOT drawn from the PRNG stream, matching the original exactly.
pub fn hash_u32(n: u32) -> f32 {
    let mut x = n.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    x = (x ^ (x >> 16)).wrapping_mul(2_246_822_507);
    x = (x ^ (x >> 13)).wrapping_mul(3_266_489_909);
    x ^= x >> 16;
    x as f32 / 4_294_967_295.0
}

/// `gauss3(salt, seed)` from brainMutate.wgsl.
pub fn gauss3(salt: u32, seed: u32) -> f32 {
    let a = hash_u32(salt.wrapping_mul(31).wrapping_add(seed));
    let b = hash_u32(salt.wrapping_mul(61).wrapping_add(seed.wrapping_add(1)));
    let c = hash_u32(salt.wrapping_mul(97).wrapping_add(seed.wrapping_add(2)));
    (a + b + c - 1.5) * 1.1547
}
