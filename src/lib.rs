//! particle-brain: deterministic 2D particle life + evolving neural brains.
//!
//! See the project spec for the full design. Headless by default; the TGUI viewer is
//! behind the `viewer` feature.

pub mod brain;
pub mod config;
pub mod experiments;
pub mod lifecycle;
pub mod matrix;
pub mod particle;
pub mod physics;
pub mod positions;
pub mod render;
pub mod rng;
pub mod video;
pub mod sim;
pub mod spatial;
pub mod writer;

#[cfg(feature = "gpu")]
pub mod gpu;

#[cfg(feature = "viewer")]
pub mod viewer;
