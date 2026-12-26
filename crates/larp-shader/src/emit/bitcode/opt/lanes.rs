//! Retired opt-in cross-lane quad/wave read deduplication (`LARP_DEDUP_QUAD_LANES`,
//! `LARP_DEDUP_WAVE_READS` — Bucket-4 sunset, `NS3-5.1`).
//! Signatures retained as no-ops for `opt.rs` caller compatibility.

use super::Module;

pub(crate) fn dedup_quad_lanes() -> bool {
    false
}

pub(crate) fn dedup_wave_reads() -> bool {
    false
}

thread_local! {
    /// Reads removed in this thread's last translation (`crate::emit::lane_reads_deduped`).
    pub(crate) static DEDUPED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

impl Module {
    pub(super) fn dedup_lane_reads(&mut self) -> u32 {
        0
    }

    pub(super) fn dedup_quad_and_wave_reads(&mut self) -> bool {
        false
    }
}
