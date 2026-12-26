//! Retired opt-in material lighting-gate pass (`LARP_LIGHTING_GATES`,
//! `LARP_WAVE_FAST_SKIP`, `LARP_LOOP_LIGHTING_GATES`, `LARP_PIXEL_WAVE_SKIP` —
//! Bucket-4 sunset, `NS3-5.1`).
//! Signatures retained as no-ops for `opt.rs` caller compatibility.

use super::{Module, OptContext};

pub(crate) fn lighting_gates_enabled() -> bool {
    false
}

impl Module {
    pub(crate) fn guard_material_work(&mut self, _ctx: &OptContext) -> bool {
        false
    }
}
