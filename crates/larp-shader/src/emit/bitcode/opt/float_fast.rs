//! Retired opt-in float fast-path rewrites (`LARP_FAST_MED3`, `LARP_HOST_F32TOF16` —
//! Bucket-4 sunset, `NS3-5.1`).
//! Signatures retained as no-ops for `opt.rs` caller compatibility.

use super::Module;

pub(super) fn fast_med3_enabled() -> bool {
    false
}

pub(super) fn host_f32tof16_enabled() -> bool {
    false
}

impl Module {
    pub(super) fn rewrite_fast_med3(&mut self) -> bool {
        false
    }

    pub(super) fn rewrite_host_rtz_half(&mut self) -> bool {
        false
    }
}
