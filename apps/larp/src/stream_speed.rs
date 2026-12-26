//! Sunset stub for unpromoted velocity mip-band throttling (`NS3-4.4`).
//!
//! `LARP_STREAM_SCORE` and `LARP_STREAM_SPEED_RULE` were unpromoted Bucket-4
//! flags and have been removed. These inline no-op entrypoints keep
//! `apps/larp/src/hooks.rs` compiling without cross-lane edits.

/// Per-frame streaming-score tick (no-op after `LARP_STREAM_SCORE` sunset).
#[inline(always)]
pub fn frame(_camera_pos: Option<[f32; 4]>) {}

/// Startup hook entrypoint (no-op after `LARP_STREAM_SPEED_RULE` sunset).
#[inline(always)]
pub fn install(_hash: &str, _base: usize) {}
