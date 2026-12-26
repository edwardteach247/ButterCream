//! Pure-Rust persistent 1:1 SM 6.6 bindless slot allocator and RAGE
//! `grcContext::Flush` / `table_fill` decoder + shadow verifier (`FN2-ARC.2`).
//!
//! Zero `windows` / D3D12 COM dependencies. Runtime global locks, telemetry
//! logging, and `descriptor::stage` epoch wiring live in `larp-gpu`.

pub mod direct;
pub mod flush;
pub mod slots;

pub use direct::*;
pub use flush::*;
pub use slots::{
    AtomicSingleViewQuarantine, BINDLESS_TABLE_SHARDS, BORROW_COOLDOWN_FRAMES,
    BindlessHeapKind, BindlessLifetimeSnapshot, BorrowStatsSnapshot, BorrowTracker,
    DEFAULT_NULL_RT_FALLBACK_SLOTS, NULL_RT_STRUCTURE_SLOTS, NULL_SRV_DIM_MAX, NULL_SRV_DIM_MIN,
    NullRtFallbackSlots, OBJECT_ADDR_MASK, PersistentBindlessSlot, PersistentBindlessTable,
    QuarantineStatsSnapshot, SHIFT_FLAG_RT_STRUCTURE, SINGLE_VIEW_QUARANTINE_FRAMES,
    SINGLE_VIEW_QUARANTINE_MAX_HELD, ShardedPersistentBindlessTable, SingleViewQuarantine,
    ViewRecordTag, clamp_null_srv_dimension, hash_descriptor_words,
};

/// Bytes a read-only typed SRV shows past its last element to tolerate console
/// page-rounded reads (sky tile lists). Written UAVs MUST use zero slack so
/// `ClearUnorderedAccessViewUint` cannot zero adjacent data (`FN2-P0.7`).
pub const TYPED_SRV_VIEW_SLACK_BYTES: u64 = 4096;

/// Returns the effective `NumElements` for a buffer view.
///
/// - Read-only non-window typed SRVs add `TYPED_SRV_VIEW_SLACK_BYTES / element_bytes`
///   (saturating, leaving `count == 0` as `0`).
/// - UAVs (`unordered == true`) and raw windows ALWAYS return `count` unchanged.
#[inline]
pub fn typed_buffer_view_elements(
    count: u32,
    element_bytes: u64,
    unordered: bool,
    is_raw_window: bool,
) -> u32 {
    if unordered || is_raw_window || count == 0 || element_bytes == 0 {
        return count;
    }
    let extra = (TYPED_SRV_VIEW_SLACK_BYTES / element_bytes).min(u64::from(u32::MAX)) as u32;
    count.saturating_add(extra)
}

#[cfg(test)]
mod view_slack_tests {
    use super::{TYPED_SRV_VIEW_SLACK_BYTES, typed_buffer_view_elements};

    #[test]
    fn uav_never_receives_view_slack_while_srv_retains_slack() {
        assert_eq!(TYPED_SRV_VIEW_SLACK_BYTES, 4096);
        // Read-only non-window typed SRV retains 4 KiB slack.
        assert_eq!(typed_buffer_view_elements(7200, 4, false, false), 7200 + 1024);
        assert_eq!(typed_buffer_view_elements(16, 16, false, false), 16 + 256);
        assert_eq!(typed_buffer_view_elements(0, 4, false, false), 0);
        // Raw window SRV keeps exact count.
        assert_eq!(typed_buffer_view_elements(7200, 4, false, true), 7200);
        // Typed and raw UAVs MUST keep exact count (no 4 KiB over-clear!).
        assert_eq!(typed_buffer_view_elements(7200, 4, true, false), 7200);
        assert_eq!(typed_buffer_view_elements(16, 16, true, false), 16);
        assert_eq!(typed_buffer_view_elements(1, 4, true, true), 1);
        assert_eq!(typed_buffer_view_elements(0, 4, true, false), 0);
        // Saturating arithmetic on huge counts / zero element size.
        assert_eq!(typed_buffer_view_elements(u32::MAX - 10, 4, false, false), u32::MAX);
        assert_eq!(typed_buffer_view_elements(64, 0, false, false), 64);
    }
}
