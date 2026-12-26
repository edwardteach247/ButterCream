//! Retired opt-in DXC-style loop structurization pass (`LARP_LOOP_SHAPE`,
//! `LARP_LOOP_SHAPE_OFF`, `LARP_LOOP_SHAPE_DEMOTE` — Bucket-4 sunset, `NS3-5.1`).
//! Signature retained as a no-op for `emit/shader.rs` caller compatibility.

use super::Module;

impl Module {
    /// Retired loop-shaping pass (no-op, returns `0`).
    pub(crate) fn shape_loops(&mut self) -> usize {
        0
    }
}
