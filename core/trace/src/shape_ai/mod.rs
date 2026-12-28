//! Small pure-Rust shape classifier used as a guarded proposer for degraded outlines.

pub mod features;
pub mod mlp;
#[cfg(test)]
mod smart_tests;

/// Class IDs emitted by the shape MLP.
pub const CLASS_FREE: u8 = 0;
pub const CLASS_ELLIPSE: u8 = 1;
pub const CLASS_RECT: u8 = 2;
pub const CLASS_ROUNDED_RECT: u8 = 3;
pub const CLASS_POLYGON: u8 = 4;

pub const N_CLASSES: usize = 5;

/// Minimum calibrated confidence required before accepting the MLP's class proposal.
pub const SMART_MIN_PROB: f32 = 0.92;
/// Relaxed geometric verification tolerance (fraction of shape size).
pub const SMART_RELAX_FRAC: f64 = 0.012;
/// Minimum relaxed geometric verification tolerance (pixels).
pub const SMART_RELAX_MIN_PX: f64 = 1.0;
