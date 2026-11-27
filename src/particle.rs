//! Particle state and type-category helpers.
//!
//! A particle is 11 `f32` fields exactly matching the WGSL `Particle` struct so buffer
//! layouts / data files stay comparable to the original app:
//!   x, y, vx, vy, particleType, control, signal, goalB, driveTarget, driveScale, driveGain
//!
//! `particleType` is stored as `f32` (not an int) because clone brains carry a *fractional*
//! tag (`numTypes + k + 0.5`) to mark them as clones — the same trick the GPU app used.

/// Number of floats per particle (the WGSL stride).
pub const PARTICLE_STRIDE: usize = 11;

#[derive(Clone, Copy, Debug, Default)]
pub struct Particle {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    /// Stored as f32 to preserve fractional clone tags. Use `type_u32()` for the integer type.
    pub particle_type: f32,
    /// brain: unused (genome is source of truth); neuron: 0; sense: bearing (radians).
    pub control: f32,
    /// brain: lifecycle proxy; neuron: smoothed firing; sense: perception magnitude [0,1].
    pub signal: f32,
    /// legacy secondary goal index (-1 if none).
    pub goal_b: f32,
    // Non-authoritative drive params (genome buffer is source of truth); kept for layout.
    pub drive_target: f32,
    pub drive_scale: f32,
    pub drive_gain: f32,
}

impl Particle {
    /// Integer type (floor) — robust to fractional clone tags.
    #[inline]
    pub fn type_u32(&self) -> u32 {
        self.particle_type.floor() as u32
    }

    /// True if this particle carries a fractional clone tag.
    #[inline]
    pub fn is_clone_tagged(&self) -> bool {
        (self.particle_type - self.particle_type.floor()) > 0.1
    }
}

/// Particle category, mirroring the WGSL `cat()` function.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Category {
    Matter = 0,
    Brain = 1,
    Neuron = 2, // motor neuron
    Dormant = 3,
    Sense = 4, // sense neuron
}

/// Type-band boundaries. All counts are u32.
#[derive(Clone, Copy, Debug)]
pub struct TypeBands {
    pub num_types: u32,
    pub num_brains: u32,
    pub num_neurons: u32, // motor
    pub num_sense: u32,
}

impl TypeBands {
    /// Category of an integer type value (port of WGSL `cat`).
    #[inline]
    pub fn cat(&self, t: u32) -> Category {
        if t < self.num_types {
            Category::Matter
        } else if t < self.num_types + self.num_brains {
            Category::Brain
        } else if t < self.num_types + self.num_brains + self.num_neurons {
            Category::Neuron
        } else if t < self.num_types + self.num_brains + self.num_neurons + self.num_sense {
            Category::Sense
        } else if t == self.num_types + self.num_brains + self.num_neurons + self.num_sense {
            Category::Dormant
        } else {
            Category::Neuron // fallback (should not happen)
        }
    }

    /// The dormant sentinel type.
    #[inline]
    pub fn dormant_type(&self) -> u32 {
        self.num_types + self.num_brains + self.num_neurons + self.num_sense
    }

    /// First motor-neuron type.
    #[inline]
    pub fn motor_base(&self) -> u32 {
        self.num_types + self.num_brains
    }

    /// First sense-neuron type.
    #[inline]
    pub fn sense_base(&self) -> u32 {
        self.num_types + self.num_brains + self.num_neurons
    }

    /// Total number of distinct integer types (matter..dormant inclusive).
    #[inline]
    pub fn total_types(&self) -> u32 {
        self.dormant_type() + 1
    }
}
