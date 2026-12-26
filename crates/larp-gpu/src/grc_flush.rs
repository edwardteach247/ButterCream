//! Thin runtime wrapper over [`larp_bindless`] (`FN2-ARC.2` / `FN2-GFX.3` Step B).
//!
//! All pure, D3D12-free `grcContext::Flush` / `table_fill` decoders, shadow
//! equivalence verification, zero-alloc recording helpers (`SmallDescKey`,
//! `RootDirtyMask`), and sharded lock-free persistent 1:1 SM 6.6 bindless slot
//! tables live in `crates/larp-bindless`. This module keeps only global runtime
//! state (`LARP_VERIFY_FLUSH` / `LARP_NATIVE_GRC_FLUSH`), `tracing` logging, and
//! the `descriptor::stage` epoch bridge.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

pub use larp_bindless::*;
use larp_ir_cmd::IrStream;

#[path = "descriptor/direct_manifest.rs"]
pub mod direct_manifest;

pub use direct_manifest::{
    DIRECT_MANIFEST_SHARDS, DirectManifestCache, DirectManifestRecord,
    capture_last_direct_manifest, capture_last_direct_manifest_hex,
    direct_sm66_bindless_enabled, lookup_direct_manifest, lookup_direct_manifest_record,
    manifest_to_plan, parse_shader_hash_hex, register_direct_manifest, registered_manifest_count,
};

use crate::descriptor::indirection::{
    persistent_bindless_slot_count, persistent_bindless_table, persistent_borrow_tracker,
};

/// Returns whether `LARP_VERIFY_FLUSH` (`--verify-flush`) is active.
#[inline(always)]
pub fn verify_flush_enabled() -> bool {
    matches!(active_flush_mode(), FlushMode::Verify)
}

/// Returns whether `LARP_NATIVE_GRC_FLUSH` is active (default OFF until paired
/// with Wave FN2-4B `FN2-SHD.4` SM 6.6 root signature).
#[inline(always)]
pub fn native_grc_flush_enabled() -> bool {
    matches!(active_flush_mode(), FlushMode::Native)
}

/// Returns `true` only when BOTH `LARP_NATIVE_GRC_FLUSH=1` and
/// `LARP_DIRECT_SM66_BINDLESS=1` are enabled (opt-in until verified).
#[inline(always)]
pub fn direct_sm66_native_enabled() -> bool {
    native_grc_flush_enabled() && direct_manifest::direct_sm66_bindless_enabled()
}

/// Returns `true` only when `LARP_NATIVE_GRC_FLUSH=1` AND at least one native
/// flush draw has bypassed legacy descriptor tables (keeps `patcher_v2` active
/// for all legacy/unhooked paths until live bypass begins).
#[inline(always)]
pub fn native_bypass_active() -> bool {
    native_grc_flush_enabled()
        && GLOBAL_COUNTERS
            .grc_flush_native_draws
            .load(Ordering::Relaxed)
            > 0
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

/// Logs a Stage 0 telemetry snapshot with live persistent bindless, quarantine,
/// generation-tag, L1-cache, borrow-cooldown, and null-RT-fallback counters.
pub fn log_snapshot(context: &'static str) -> GrcFlushStatsSnapshot {
    let lifetime = persistent_bindless_table().lifetime_snapshot();
    let borrow = persistent_borrow_tracker().stats();
    let s = GLOBAL_COUNTERS.snapshot(lifetime.bindless_persistent_slots);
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
        bindless_l1_hits = lifetime.bindless_l1_hits,
        bindless_l1_misses = lifetime.bindless_l1_misses,
        gen_mismatch_fallbacks = lifetime.gen_mismatch_fallbacks,
        quarantine_held = lifetime.quarantine_held,
        quarantine_reclaimed = lifetime.quarantine_reclaimed,
        quarantine_peak = lifetime.quarantine_peak,
        quarantine_early = lifetime.quarantine_early,
        borrow_hits = borrow.borrow_hits,
        borrow_cooldown_rejects = borrow.borrow_cooldown_rejects,
        borrow_word_mismatch_rejects = borrow.borrow_word_mismatch_rejects,
        null_rt_fallbacks = lifetime.null_rt_fallbacks,
        direct_manifest_registered = s.direct_manifest_registered,
        direct_manifest_hits = s.direct_manifest_hits,
        direct_manifest_misses = s.direct_manifest_misses,
        direct_cbvs_bound = s.direct_cbvs_bound,
        direct_srvs_bound = s.direct_srvs_bound,
        direct_uavs_bound = s.direct_uavs_bound,
        direct_samplers_bound = s.direct_samplers_bound,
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
    bindless_slot_for_object(view_key, heap_kind, preferred_slot, 0)
}

/// Allocates or retrieves the persistent 1:1 SM 6.6 bindless index tagged with
/// a monotonic 16-bit generation for `object_addr` (`CoinTosser` `records.rs`).
#[inline]
pub fn bindless_slot_for_object(
    view_key: u64,
    heap_kind: BindlessHeapKind,
    preferred_slot: u32,
    object_addr: u64,
) -> Option<PersistentBindlessSlot> {
    let (_seq, mip_epoch, buffer_seq) = crate::descriptor::stage::seq_and_mip_and_buffer_epochs();
    let slot = persistent_bindless_table().get_or_assign_for_object(
        view_key,
        heap_kind,
        preferred_slot,
        object_addr,
        mip_epoch,
        buffer_seq,
    )?;
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(slot)
}

/// Lock-free hot-path persistent bindless slot lookup (seqlock L1 -> shard `RwLock`).
#[inline(always)]
pub fn bindless_lookup_slot_lock_free(view_key: u64) -> Option<u32> {
    persistent_bindless_table().lookup_slot(view_key)
}

/// Updates the mip-swap epoch on an existing persistent 1:1 bindless slot in place
/// without moving its SM 6.6 heap index, generation, or `BUFFER_SEQ` (`W18C-1`).
#[inline]
pub fn bindless_advance_mip_epoch(view_key: u64, new_mip_epoch: u64) -> Option<u32> {
    persistent_bindless_table().update_mip_epoch(view_key, new_mip_epoch)
}

/// Releases a single-view slot into fence-deferred quarantine (`>= 6` frames).
#[inline]
pub fn bindless_quarantine_release(
    view_key: u64,
    frame_or_fence: u64,
) -> Option<PersistentBindlessSlot> {
    let removed = persistent_bindless_table().release_quarantined(view_key, frame_or_fence)?;
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(removed)
}

/// Reclaims single-view slots whose `>= 6`-frame quarantine elapsed and advances
/// the 120-frame borrow cooldown tracker.
#[inline]
pub fn bindless_advance_frame(completed_frame_or_fence: u64) -> usize {
    persistent_borrow_tracker().advance_frame();
    persistent_bindless_table().reclaim_quarantined(completed_frame_or_fence)
}

/// Emits a decoded flush command slice directly into `stream` and increments
/// the Stage 0 `grc_flush_native_draws` counter when any draw/state command is emitted.
/// Uses lock-free persistent bindless slot lookups (zero global mutex contention).
pub fn emit_flush_to_pod_stream(
    commands: &[FlushCommand],
    stream: &mut IrStream,
    resolve_bindless: bool,
) -> u64 {
    let resolver =
        resolve_bindless.then_some(|raw_handle: u64| bindless_lookup_slot_lock_free(raw_handle));
    let count = emit_flush_to_pod_stream_with(commands, stream, resolver);
    if count > 0 {
        GLOBAL_COUNTERS
            .grc_flush_native_draws
            .fetch_add(1, Ordering::Relaxed);
    }
    count
}

/// Resolves RAGE table entries through `shader_hash`'s cached
/// [`DirectBindingManifest`](larp_shader::emit::DirectBindingManifest) directly
/// into SM 6.6 `ResourceDescriptorHeap` / `SamplerDescriptorHeap` indices and
/// root CBV/SRV GPU VAs (honoring all 4 CoinTosser invariants), then emits into
/// `stream` and bumps Stage 0 counters.
///
/// Fails closed (without incrementing `grc_flush_native_draws`) whenever either
/// `LARP_NATIVE_GRC_FLUSH=1` or `LARP_DIRECT_SM66_BINDLESS=1` is off, when
/// `shader_hash` lacks a cached manifest, or when resolution fails validation.
pub fn resolve_and_emit_direct_flush(
    shader_hash: u64,
    entries: &[TableEntrySource],
    compute: bool,
    stream: &mut IrStream,
) -> Result<(DirectResolvedBinding, u64), DirectFallbackReason> {
    if !direct_sm66_native_enabled() {
        return Err(DirectFallbackReason::Disabled);
    }
    resolve_and_emit_direct_flush_inner(
        shader_hash,
        entries,
        compute,
        stream,
        persistent_bindless_table(),
        persistent_borrow_tracker(),
        &GLOBAL_COUNTERS,
    )
}

fn resolve_and_emit_direct_flush_inner(
    shader_hash: u64,
    entries: &[TableEntrySource],
    compute: bool,
    stream: &mut IrStream,
    table: &ShardedPersistentBindlessTable,
    borrows: &BorrowTracker,
    counters: &GrcFlushCounters,
) -> Result<(DirectResolvedBinding, u64), DirectFallbackReason> {
    let record = direct_manifest::lookup_direct_manifest_record(shader_hash)
        .ok_or(DirectFallbackReason::ManifestMissing)?;
    let (resolved, delta) =
        resolve_direct_manifest_bindings(&record.plan, entries, table, Some(borrows))?;
    let emitted = emit_direct_bindings_to_pod_stream(&resolved, compute, stream);
    counters
        .direct_cbvs_bound
        .fetch_add(delta.cbvs_bound, Ordering::Relaxed);
    counters
        .direct_srvs_bound
        .fetch_add(delta.srvs_bound, Ordering::Relaxed);
    counters
        .direct_uavs_bound
        .fetch_add(delta.uavs_bound, Ordering::Relaxed);
    counters
        .direct_samplers_bound
        .fetch_add(delta.samplers_bound, Ordering::Relaxed);
    if emitted > 0 {
        counters
            .grc_flush_native_draws
            .fetch_add(1, Ordering::Relaxed);
    }
    Ok((resolved, emitted))
}

/// Fail-closed native `grcContext::Flush` draw-bindings bridge called from
/// `apps/larp/src/hooks.rs` when `LARP_NATIVE_GRC_FLUSH=1` AND
/// `LARP_DIRECT_SM66_BINDLESS=1`. Returns `false` when no direct manifest is
/// registered for the active draw program so the caller cleanly executes `orig`.
pub fn try_native_draw_bindings(ctx: u64, _dirty: u64) -> bool {
    if ctx == 0 || !direct_sm66_native_enabled() {
        return false;
    }
    // Verified retail 1.0.2.1 offset (`FlushLayout::retail_1_0_2_1`): `draw_program = +0x12328`.
    // SAFETY: `ctx` is a live `grcContext` pointer passed by the detoured draw-bindings hook.
    let program = unsafe { (ctx as *const u8).add(0x12328).cast::<u64>().read_unaligned() };
    if program == 0 {
        return false;
    }
    // Probe the sharded manifest cache for Stage 0 hit/miss visibility; actual
    // native bypass activates once a translated shader manifest is keyed to the
    // draw program and full root/table entries are supplied via `NATIVE_FLUSH_SINKS`.
    let _ = direct_manifest::lookup_direct_manifest_record(program);
    false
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
        assert!(slot.generation >= 1);
        assert_eq!(bindless_lookup_slot_lock_free(view_key), Some(77));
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
        assert!(
            GLOBAL_COUNTERS
                .snapshot(persistent_bindless_slot_count())
                .grc_flush_native_draws
                >= 1
        );
    }

    #[test]
    fn step_b_lifetime_helpers_quarantine_and_zero_alloc_keys() {
        let view_key = 0xCAFE_BABE_0000_0099_u64;
        let obj = 0xABCD_0000_1000_u64;
        let s = bindless_slot_for_object(view_key, BindlessHeapKind::Resource, 88, obj)
            .expect("object-tagged slot assigned");
        assert_eq!(bindless_lookup_slot_lock_free(view_key), Some(88));
        assert!(bindless_quarantine_release(view_key, 500).is_some());
        assert_eq!(bindless_lookup_slot_lock_free(view_key), None);
        let snap = persistent_bindless_table().lifetime_snapshot();
        assert!(snap.quarantine_held >= 1);
        assert!(snap.quarantine_peak >= 1);
        let _ = s;

        let inline_key = SmallDescKey::from_slice(&[1, 2, 3, 4]);
        let spill_key = SmallDescKey::from_slice(&[1, 2, 3, 4, 5]);
        assert!(inline_key.is_inline());
        assert!(!spill_key.is_inline());

        let mut dirty = RootDirtyMask::EMPTY;
        dirty.mark_dirty(4);
        assert!(dirty.is_dirty(4));
        dirty.clear_root(4);
        assert!(dirty.is_empty());

        // `resolve_flush_mode` defaults Off and supports Verify/Native cleanly.
        assert_eq!(resolve_flush_mode(None, None), FlushMode::Off);
        assert_eq!(resolve_flush_mode(Some("1"), Some("1")), FlushMode::Verify);
        assert_eq!(resolve_flush_mode(Some("0"), Some("1")), FlushMode::Native);
    }

    #[test]
    fn direct_flush_bridge_fails_closed_without_manifest_and_updates_stage0_counters() {
        let mut stream = IrStream::new(0, 0, 1);
        let tbl = ShardedPersistentBindlessTable::new();
        let bt = BorrowTracker::new(64);
        let counters = GrcFlushCounters::new();

        // Missing manifest fails closed without touching `grc_flush_native_draws`.
        assert_eq!(
            resolve_and_emit_direct_flush_inner(
                0xBAD0_0000_0000_0001,
                &[],
                false,
                &mut stream,
                &tbl,
                &bt,
                &counters,
            ),
            Err(DirectFallbackReason::ManifestMissing)
        );
        assert_eq!(counters.grc_flush_native_draws.load(Ordering::Relaxed), 0);

        // Register a real `DirectBindingManifest` and resolve it end-to-end.
        let hash = 0xFACE_0000_0000_0042_u64;
        let _ = register_direct_manifest(
            hash,
            larp_shader::emit::DirectBindingManifest {
                stage: larp_shader::native::HwStage::Ps,
                cbvs: vec![((0, 0), 128)],
                root_srvs: vec![((0, 1), 129, 256)],
                views: vec![((1, 0), 4, 2, 0)],
                shared_from: Some(0),
                bundle_raw: true,
                unordered: vec![((2, 0), 3, 0x100b, 0)],
                unordered_shift_base: 0,
                sampler_runs: vec![(0, 5, 3)],
                raw_shifts: vec![((0, 1), 0)],
                dwords: 14,
            },
        );
        let s_uav = tbl
            .get_or_assign_for_object(0x7001, BindlessHeapKind::Resource, 30, 0x5000_0000, 1, 1)
            .unwrap();
        let _ = tbl
            .get_or_assign_for_object(0x7002, BindlessHeapKind::Resource, 31, 0x6000_0000, 1, 1)
            .unwrap();
        let entries = [
            TableEntrySource {
                table_param: 0,
                entry: 0,
                gpu_va: 0x1000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 0,
                entry: 1,
                gpu_va: 0x2000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 1,
                entry: 0,
                view_key: 0x7002,
                object_addr: 0x6000_0000,
                ..Default::default()
            },
            TableEntrySource {
                table_param: 2,
                entry: 0,
                view_key: 0x7001,
                object_addr: 0x5000_0000,
                expected_gen: s_uav.generation,
                is_uav: true,
                ..Default::default()
            },
        ];
        let (resolved, emitted) = resolve_and_emit_direct_flush_inner(
            hash,
            &entries,
            false,
            &mut stream,
            &tbl,
            &bt,
            &counters,
        )
        .expect("direct flush resolves registered manifest");
        assert_eq!(emitted, 5);
        assert_eq!(resolved.root_cbvs, vec![(8, 0x1000_0000)]);
        assert_eq!(resolved.root_srvs, vec![(9, 0x2000_0000)]);
        assert_eq!(resolved.uav_heap_slots, vec![(3, 30)]);
        let snap = counters.snapshot(tbl.slot_count_u64());
        assert_eq!(snap.grc_flush_native_draws, 1);
        assert_eq!(snap.direct_cbvs_bound, 1);
        assert_eq!(snap.direct_srvs_bound, 2);
        assert_eq!(snap.direct_uavs_bound, 1);
        assert_eq!(snap.direct_samplers_bound, 3);
        // `try_native_draw_bindings` stays fail-closed on null ctx or default env flags.
        assert!(!try_native_draw_bindings(0, 0));
    }
}
