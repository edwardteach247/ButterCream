//! Thin runtime wrapper over [`larp_bindless`] (`FN2-ARC.2`).
//!
//! All pure, D3D12-free `grcContext::Flush` / `table_fill` decoders, shadow
//! equivalence verification, and persistent 1:1 SM 6.6 bindless slot tables
//! live in `crates/larp-bindless`. This module keeps only global runtime state
//! (`LARP_VERIFY_FLUSH` / `LARP_NATIVE_GRC_FLUSH`), `tracing` logging, and the
//! `descriptor::stage` epoch bridge.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

pub use larp_bindless::*;
use larp_ir_cmd::IrStream;

use crate::descriptor::indirection::{persistent_bindless_slot_count, persistent_bindless_table};

/// Returns whether `LARP_VERIFY_FLUSH` (`--verify-flush`) is active.
#[inline(always)]
pub fn verify_flush_enabled() -> bool {
    matches!(active_flush_mode(), FlushMode::Verify)
}

/// Returns whether `LARP_NATIVE_GRC_FLUSH` is active (default OFF).
#[inline(always)]
pub fn native_grc_flush_enabled() -> bool {
    matches!(active_flush_mode(), FlushMode::Native)
}

/// Cached process-wide [`FlushMode`] resolved from `LARP_VERIFY_FLUSH` and
/// `LARP_NATIVE_GRC_FLUSH`.
#[inline(always)]
pub fn active_flush_mode() -> FlushMode {
    static MODE: AtomicU8 = AtomicU8::new(u8::MAX);
    let cached = MODE.load(Ordering::Relaxed);
    if cached != u8::MAX {
        return match cached {
            1 => FlushMode::Verify,
            2 => FlushMode::Native,
            _ => FlushMode::Off,
        };
    }
    #[cold]
    fn init() -> FlushMode {
        static INIT: OnceLock<FlushMode> = OnceLock::new();
        *INIT.get_or_init(|| {
            let mode = resolve_flush_mode(
                std::env::var("LARP_VERIFY_FLUSH").ok().as_deref(),
                std::env::var("LARP_NATIVE_GRC_FLUSH").ok().as_deref(),
            );
            if mode != FlushMode::Off {
                tracing::info!(
                    target: "larp_gpu::grc_flush",
                    ?mode,
                    "grc_flush: FN2-GFX.3 mode active"
                );
            }
            mode
        })
    }
    let m = init();
    let code = match m {
        FlushMode::Off => 0,
        FlushMode::Verify => 1,
        FlushMode::Native => 2,
    };
    MODE.store(code, Ordering::Relaxed);
    m
}

static GLOBAL_COUNTERS: GrcFlushCounters = GrcFlushCounters::new();

#[inline(always)]
pub fn counters() -> &'static GrcFlushCounters {
    &GLOBAL_COUNTERS
}

/// Logs a Stage 0 telemetry snapshot with live persistent bindless slot count.
pub fn log_snapshot(context: &'static str) -> GrcFlushStatsSnapshot {
    let s = GLOBAL_COUNTERS.snapshot(persistent_bindless_slot_count());
    let first_diff = (s.table_fill_first_diff != u64::MAX).then_some((
        (s.table_fill_first_diff >> 32) as u32,
        s.table_fill_first_diff as u32,
    ));
    tracing::info!(
        target: "larp_gpu::grc_flush",
        context,
        grc_flush_verified = s.grc_flush_verified,
        grc_flush_mismatches = s.grc_flush_mismatches,
        grc_flush_native_draws = s.grc_flush_native_draws,
        table_fill_verified = s.table_fill_verified,
        table_fill_mismatches = s.table_fill_mismatches,
        table_fill_pending_skipped = s.table_fill_pending_skipped,
        ?first_diff,
        bindless_persistent_slots = s.bindless_persistent_slots,
        "grc_flush stage0 summary"
    );
    s
}

/// Rate-limited 5 s periodic Stage 0 telemetry log.
pub fn maybe_log_stats_5s(now_ms: u64) {
    let prev = GLOBAL_COUNTERS.last_log_ms_slot().load(Ordering::Relaxed);
    if prev == 0 {
        let _ = GLOBAL_COUNTERS.last_log_ms_slot().compare_exchange(
            0,
            now_ms.max(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
        return;
    }
    if now_ms.saturating_sub(prev) < 5_000 {
        return;
    }
    if GLOBAL_COUNTERS
        .last_log_ms_slot()
        .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let s = GLOBAL_COUNTERS.snapshot(persistent_bindless_slot_count());
    let sum = GrcFlushCounters::total_activity(s);
    if sum > 0 {
        GLOBAL_COUNTERS
            .last_logged_sum_slot()
            .store(sum, Ordering::Relaxed);
        let _ = log_snapshot("5s");
    }
}

/// Emits shutdown telemetry if any `grc_flush` / `table_fill` / persistent bindless
/// activity occurred since the last periodic summary.
pub fn log_stats_shutdown() {
    let s = GLOBAL_COUNTERS.snapshot(persistent_bindless_slot_count());
    let sum = GrcFlushCounters::total_activity(s);
    if sum == 0 {
        return;
    }
    let prev = GLOBAL_COUNTERS.last_logged_sum_slot().load(Ordering::Relaxed);
    if sum <= prev {
        return;
    }
    if GLOBAL_COUNTERS
        .last_logged_sum_slot()
        .compare_exchange(prev, sum, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        let _ = log_snapshot("shutdown");
    }
}

/// Allocates or retrieves the persistent 1:1 SM 6.6 bindless index bound to
/// `view_key` (separating streamed mip swap epochs from `BUFFER_SEQ`, `W18C-1`).
#[inline]
pub fn bindless_slot_for_view(
    view_key: u64,
    heap_kind: BindlessHeapKind,
    preferred_slot: u32,
) -> Option<PersistentBindlessSlot> {
    let (_seq, mip_epoch, buffer_seq) = crate::descriptor::stage::seq_and_mip_and_buffer_epochs();
    let slot = {
        let mut tbl = persistent_bindless_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tbl.get_or_assign(view_key, heap_kind, preferred_slot, mip_epoch, buffer_seq)?
    };
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(slot)
}

/// Updates the mip-swap epoch on an existing persistent 1:1 bindless slot in place
/// without moving its SM 6.6 heap index or bumping `BUFFER_SEQ` (`W18C-1`).
#[inline]
pub fn bindless_advance_mip_epoch(view_key: u64, new_mip_epoch: u64) -> Option<u32> {
    let mut tbl = persistent_bindless_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    tbl.update_mip_epoch(view_key, new_mip_epoch)
}

/// Emits a decoded flush command slice directly into `stream` and increments
/// the Stage 0 `grc_flush_native_draws` counter when any draw/state command is emitted.
pub fn emit_flush_to_pod_stream(
    commands: &[FlushCommand],
    stream: &mut IrStream,
    resolve_bindless: bool,
) -> u64 {
    let resolver = resolve_bindless.then_some(|raw_handle: u64| {
        let tbl = persistent_bindless_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        tbl.lookup(raw_handle).map(|s| s.slot_index)
    });
    let count = emit_flush_to_pod_stream_with(commands, stream, resolver);
    if count > 0 {
        GLOBAL_COUNTERS
            .grc_flush_native_draws
            .fetch_add(1, Ordering::Relaxed);
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_ir_cmd::IrCmd;

    #[test]
    fn pod_ir_emission_resolves_persistent_bindless_slots() {
        let view_key = 0xFEED_FACE_0000_0042_u64;
        let slot = bindless_slot_for_view(view_key, BindlessHeapKind::Resource, 77)
            .expect("persistent slot assigned");
        assert_eq!(slot.slot_index, 77);
        assert!(persistent_bindless_slot_count() >= 1);

        let cmds = [
            FlushCommand::Pipeline { record: 0x4444 },
            FlushCommand::Signature { compute: false, signature: 0x5555 },
            FlushCommand::Table { compute: false, root: 2, handle: view_key },
            FlushCommand::RootConstants { compute: false, root: 7, words: vec![1, 2, 3] },
        ];
        let mut stream = IrStream::new(0, 0, 1);
        let emitted = emit_flush_to_pod_stream(&cmds, &mut stream, true);
        assert_eq!(emitted, 4);
        let decoded = stream.decode_all().expect("valid POD stream");
        assert_eq!(decoded.len(), 4);
        assert_eq!(
            decoded[2],
            IrCmd::BindRootTable { compute: false, root_param: 2, gpu_handle: 77 }
        );
        assert!(GLOBAL_COUNTERS.snapshot(persistent_bindless_slot_count()).grc_flush_native_draws >= 1);
    }
}
