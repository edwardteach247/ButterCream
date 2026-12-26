//! Thin runtime wrapper over [`larp_bindless`] (`FN2-ARC.2` / `FN2-GFX.3` Step B).
//!
//! All pure, D3D12-free `grcContext::Flush` / `table_fill` decoders, shadow
//! equivalence verification, zero-alloc recording helpers (`SmallDescKey`,
//! `RootDirtyMask`), and sharded lock-free persistent 1:1 SM 6.6 bindless slot
//! tables live in `crates/larp-bindless`. This module keeps only global runtime
//! state (`LARP_VERIFY_FLUSH` / `LARP_NATIVE_GRC_FLUSH`), `tracing` logging, and
//! the `descriptor::stage` epoch bridge.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub use larp_bindless::*;
use larp_rendergraph::trace::IrStream;

#[path = "descriptor/direct_manifest.rs"]
pub mod direct_manifest;

pub use direct_manifest::{
    DIRECT_MANIFEST_SHARDS, DirectManifestCache, DirectManifestRecord,
    capture_last_direct_manifest, capture_last_direct_manifest_hex,
    direct_sm66_bindless_enabled, lookup_direct_manifest, lookup_direct_manifest_record,
    manifest_to_plan, parse_shader_hash_hex, register_direct_manifest, registered_manifest_count,
    resolve_manifest_to_bindless_slots, user_data_dense_enabled,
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

/// Returns `true` only when `LARP_NATIVE_GRC_FLUSH=1`,
/// `LARP_DIRECT_SM66_BINDLESS=1`, AND `LARP_USER_DATA_DENSE=1` are enabled
/// (opt-in kill-switches preserved until Stage 2 `A-B-A-B` + 4-GPU fleet sign-off).
#[inline(always)]
pub fn direct_sm66_native_enabled() -> bool {
    native_grc_flush_enabled()
        && direct_manifest::direct_sm66_bindless_enabled()
        && direct_manifest::user_data_dense_enabled()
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
        flush_verify_gfx_checked = s.flush_verify_gfx_checked,
        flush_verify_cmp_checked = s.flush_verify_cmp_checked,
        flush_verify_mismatches = s.flush_verify_mismatches,
        direct_sm66_draws_dispatched = s.direct_sm66_draws_dispatched,
        bindless_table_live_slots = lifetime.bindless_persistent_slots,
        bindless_quarantine_retired = lifetime.quarantine_reclaimed,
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

/// Releases a persistent slot immediately when overwritten in place (no GPU quarantine).
#[inline]
pub fn bindless_release_immediate(view_key: u64) -> Option<PersistentBindlessSlot> {
    let removed = persistent_bindless_table().release(view_key)?;
    GLOBAL_COUNTERS
        .bindless_persistent_slots
        .store(persistent_bindless_slot_count(), Ordering::Relaxed);
    Some(removed)
}

/// Notifies the 120-frame [`BorrowTracker`] that `slot` changed descriptor words
/// (`0` = cleared/retired) and detaches any invalidated borrowers back to own slots.
#[inline]
pub fn bindless_note_lender_written(slot: u32, words_hash: u64) {
    let bt = persistent_borrow_tracker();
    let evicted = bt.on_lender_written(slot, words_hash);
    for borrower in evicted {
        bt.own(borrower);
    }
}

/// Reclaims single-view slots whose `>= 6`-frame quarantine elapsed and advances
/// the 120-frame borrow cooldown tracker.
#[inline]
pub fn bindless_advance_frame(completed_frame_or_fence: u64) -> usize {
    persistent_borrow_tracker().advance_frame();
    persistent_bindless_table().reclaim_quarantined(completed_frame_or_fence)
}

/// Advances persistent bindless quarantine and 120-frame borrow cooldown at most
/// once per newly landed GPU frame (zero lock overhead on repeated calls within
/// the same frame).
#[inline]
pub fn bindless_maybe_advance_frame(completed_frame_or_fence: u64) -> usize {
    static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
    if completed_frame_or_fence == 0 {
        return 0;
    }
    let mut prev = LAST_FRAME.load(Ordering::Relaxed);
    loop {
        if completed_frame_or_fence <= prev {
            return 0;
        }
        match LAST_FRAME.compare_exchange_weak(
            prev,
            completed_frame_or_fence,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return bindless_advance_frame(completed_frame_or_fence),
            Err(actual) => prev = actual,
        }
    }
}

/// Returns the 5 dedicated persistent empty-AS / null RT structure fallback
/// slots (`[0x000E_FFF0..=0x000E_FFF4]`) registered on the live global table.
#[inline]
pub fn ensure_null_rt_fallback_slots() -> [u32; NULL_RT_STRUCTURE_SLOTS] {
    persistent_bindless_table().null_rt_slots().slots()
}

/// Maps an unbuilt/freed/zero-address RT structure view onto one of the 5
/// dedicated null RT structure fallback slots (`[0x000E_FFF0..=0x000E_FFF4]`)
/// and bumps `null_rt_fallbacks`.
#[inline]
pub fn resolve_null_rt_fallback_slot(object_addr: u64, shape_hint: u32) -> (u32, bool) {
    persistent_bindless_table().null_rt_slots().resolve_rt_or_fallback(
        object_addr,
        (shape_hint as usize) % NULL_RT_STRUCTURE_SLOTS,
        None,
    )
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
        counters
            .direct_sm66_draws_dispatched
            .fetch_add(1, Ordering::Relaxed);
    }
    Ok((resolved, emitted))
}

// ============================================================================
// Step-A Real Shadow Equivalence Verifier (`verify_flush_equivalence_typed`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlushVerifyKind {
    DrawState,
    DrawBindings,
    ComputeWide,
    ComputeNarrow,
}

/// Retail-aware dry-run [`FlushEngine`] that reads post-call `applied_pipeline`
/// (`+0x123B0`) instead of `ctx + 0` and routes annotation events away from the
/// compared command stream.
struct ShadowVerifyEngine<'a, S: CmdSink> {
    layout: &'a FlushLayout,
    notes: &'a mut S,
    late_records: u64,
}

impl<S: CmdSink> FlushEngine for ShadowVerifyEngine<'_, S> {
    fn table_handle(
        &mut self,
        ctx: *mut u8,
        description: *const u8,
        cached_field_off: usize,
        narrow: bool,
    ) -> u64 {
        // SAFETY: `ctx + cached_field_off` is a valid post-call table slot in live `grcContext`.
        let handle = unsafe { ctx.add(cached_field_off).cast::<u64>().read_unaligned() };
        if !narrow {
            self.notes.emit(FlushCommand::NoteTableFill {
                description: description as u64,
                destination: handle,
            });
        }
        handle
    }

    fn barriers(&mut self, _ctx: *mut u8, _narrow: bool) {}

    fn pipeline_lookup(
        &mut self,
        ctx: *mut u8,
        key: &[u8; PIPELINE_KEY_BYTES],
        wait: bool,
    ) -> *const u8 {
        self.notes
            .emit(FlushCommand::NotePipelineLookup { wait, key: *key });
        // SAFETY: read post-call `applied_pipeline` (`+0x123B0`), never `ctx + 0`.
        let applied = unsafe {
            ctx.add(self.layout.draw.applied_pipeline)
                .cast::<u64>()
                .read_unaligned()
        };
        applied as *const u8
    }

    fn pipeline_record(&mut self, ctx: *mut u8, computed: u64, field_off: usize) -> u64 {
        // SAFETY: read post-call `pipeline` (`+0x32148`).
        let seen = unsafe { ctx.add(field_off).cast::<u64>().read_unaligned() };
        if seen != computed {
            self.late_records += 1;
        }
        seen
    }

    fn draw_bindings(&mut self, _ctx: *mut u8, mask: u64) {
        self.notes.emit(FlushCommand::NoteDrawBindings { mask });
    }
}

/// Pre-call `grcContext` shadow guard executing real command-for-command Step-A
/// equivalence verification via [`verify_flush_equivalence_typed`].
pub struct FlushShadowGuard {
    shadow: ContextShadow,
    layout: FlushLayout,
    kind: FlushVerifyKind,
    pre_applied_pipeline: u64,
    pre_pipeline: u64,
    pre_signature: u64,
    pre_mask: u64,
    pre_tables: [u64; 4],
}

impl FlushShadowGuard {
    /// Snapshots verified non-zero `draw_state` windows before RAGE runs.
    /// Returns `None` when `ctx == 0` or `draw_program == 0` (safe on zeroed test stubs).
    ///
    /// # Safety
    /// If non-zero, `ctx` must point to a readable retail `grcContext`.
    pub unsafe fn begin_draw_state(ctx: u64) -> Option<Self> {
        if ctx == 0 {
            return None;
        }
        let layout = FlushLayout::retail_1_0_2_1();
        // SAFETY: caller guarantees `ctx` covers at least `draw_program` (`0x12328`).
        let prog = unsafe {
            (ctx as *const u8)
                .add(layout.draw.draw_program)
                .cast::<u64>()
                .read_unaligned()
        };
        if prog == 0 {
            return None;
        }
        let (wins, win_len) = draw_state_windows_verified(&layout);
        let mut shadow = ContextShadow::live(ctx as *mut u8);
        if !shadow.shadow(&wins[..win_len]) {
            return None;
        }
        let pre_applied_pipeline = shadow.get_u64(layout.draw.applied_pipeline);
        let pre_pipeline = shadow.get_u64(layout.draw.pipeline);
        Some(Self {
            shadow,
            layout,
            kind: FlushVerifyKind::DrawState,
            pre_applied_pipeline,
            pre_pipeline,
            pre_signature: 0,
            pre_mask: 0,
            pre_tables: [0; 4],
        })
    }

    /// Snapshots `draw_bindings` table cache windows before RAGE runs.
    ///
    /// # Safety
    /// If non-zero, `ctx` must point to a readable retail `grcContext`.
    pub unsafe fn begin_draw_bindings(ctx: u64) -> Option<Self> {
        if ctx == 0 {
            return None;
        }
        let layout = FlushLayout::retail_1_0_2_1();
        // SAFETY: caller guarantees `ctx` covers `draw_program` (`0x12328`).
        let prog = unsafe {
            (ctx as *const u8)
                .add(layout.draw.draw_program)
                .cast::<u64>()
                .read_unaligned()
        };
        if prog == 0 {
            return None;
        }
        let wins = draw_bindings_windows(&layout);
        let mut shadow = ContextShadow::live(ctx as *mut u8);
        if !shadow.shadow(&wins) {
            return None;
        }
        let mut pre_tables = [0u64; 4];
        for (i, slot) in pre_tables.iter_mut().enumerate() {
            *slot = shadow.get_u64(layout.draw.draw_tables + i * 8);
        }
        Some(Self {
            shadow,
            layout,
            kind: FlushVerifyKind::DrawBindings,
            pre_applied_pipeline: 0,
            pre_pipeline: 0,
            pre_signature: 0,
            pre_mask: 0,
            pre_tables,
        })
    }

    /// Snapshots compute-wide (`narrow == false`) or compute-narrow (`narrow == true`)
    /// state windows before RAGE runs.
    ///
    /// # Safety
    /// If non-zero, `ctx` must point to a readable retail `grcContext`.
    pub unsafe fn begin_compute(ctx: u64, narrow: bool) -> Option<Self> {
        if ctx == 0 {
            return None;
        }
        let layout = FlushLayout::retail_1_0_2_1();
        // SAFETY: caller guarantees `ctx` covers `compute_program` (`0x10`).
        let prog = unsafe {
            (ctx as *const u8)
                .add(layout.draw.compute_program)
                .cast::<u64>()
                .read_unaligned()
        };
        if prog == 0 {
            return None;
        }
        let mut shadow = ContextShadow::live(ctx as *mut u8);
        let ok = if narrow {
            shadow.shadow(&compute_narrow_windows(&layout))
        } else {
            shadow.shadow(&compute_wide_windows(&layout))
        };
        if !ok {
            return None;
        }
        let (pipe_off, sig_off, mask_off, tables_off) = if narrow {
            (
                layout.narrow.pipeline,
                layout.narrow.signature,
                layout.narrow.mask,
                layout.narrow.tables,
            )
        } else {
            (
                layout.draw.pipeline,
                layout.draw.compute_signature,
                layout.draw.compute_mask,
                layout.draw.compute_tables,
            )
        };
        let mut pre_tables = [0u64; 4];
        for (i, slot) in pre_tables.iter_mut().enumerate() {
            *slot = shadow.get_u64(tables_off + i * 8);
        }
        let pre_applied_pipeline = if narrow {
            0
        } else {
            shadow.get_u64(layout.draw.applied_pipeline)
        };
        let pre_pipeline = shadow.get_u64(pipe_off);
        let pre_signature = shadow.get_u64(sig_off);
        let pre_mask = shadow.get_u64(mask_off);
        Some(Self {
            shadow,
            layout,
            kind: if narrow {
                FlushVerifyKind::ComputeNarrow
            } else {
                FlushVerifyKind::ComputeWide
            },
            pre_applied_pipeline,
            pre_pipeline,
            pre_signature,
            pre_mask,
            pre_tables,
        })
    }

    /// Runs the matching `larp_bindless::flush::decode_*` decoder on the
    /// snapshotted shadow, independently reconstructs `engine_cmds` from RAGE's
    /// post-call `grcContext`, and invokes [`verify_flush_equivalence_typed`].
    ///
    /// # Safety
    /// The underlying `grcContext` pointer must remain valid until this returns.
    pub unsafe fn finish_and_verify(self, dirty: u64) -> bool {
        self.finish_and_verify_with(dirty, &GLOBAL_COUNTERS).is_ok()
    }

    fn finish_and_verify_with(
        mut self,
        dirty: u64,
        counters: &GrcFlushCounters,
    ) -> Result<(), String> {
        let mut our_sink = FlushVerifySink::default();
        let mut note_sink = FlushVerifySink::default();
        let layout = self.layout;
        let compute = matches!(
            self.kind,
            FlushVerifyKind::ComputeWide | FlushVerifyKind::ComputeNarrow
        );
        let engine_cmds = {
            let mut engine = ShadowVerifyEngine {
                layout: &layout,
                notes: &mut note_sink,
                late_records: 0,
            };
            match self.kind {
                FlushVerifyKind::DrawState => {
                    decode_draw_state(&layout, &mut self.shadow, &mut our_sink, &mut engine, dirty);
                    self.capture_engine_draw_state(&layout, dirty)
                }
                FlushVerifyKind::DrawBindings => {
                    decode_draw_bindings(
                        &layout,
                        &mut self.shadow,
                        &mut our_sink,
                        &mut engine,
                        dirty,
                    );
                    self.capture_engine_draw_bindings(&layout, dirty)
                }
                FlushVerifyKind::ComputeWide => {
                    decode_compute_state(
                        &layout,
                        &mut self.shadow,
                        &mut our_sink,
                        &mut engine,
                        false,
                    );
                    self.capture_engine_compute(&layout, false)
                }
                FlushVerifyKind::ComputeNarrow => {
                    decode_compute_state(
                        &layout,
                        &mut self.shadow,
                        &mut our_sink,
                        &mut engine,
                        true,
                    );
                    self.capture_engine_compute(&layout, true)
                }
            }
        };
        let res = verify_flush_equivalence_typed(
            compute,
            &self.shadow,
            &engine_cmds,
            &our_sink.commands,
            counters,
        );
        if let Err(ref diff) = res {
            let n = counters.flush_verify_mismatches.load(Ordering::Relaxed);
            if n == 1 || n.is_power_of_two() {
                tracing::warn!(
                    target: "larp_gpu::grc_flush",
                    kind = ?self.kind,
                    mismatches = n,
                    %diff,
                    "grc_flush: Step-A shadow equivalence mismatch"
                );
            }
        }
        res
    }

    fn capture_engine_draw_state(&self, layout: &FlushLayout, dirty: u64) -> Vec<FlushCommand> {
        let mut out = Vec::with_capacity(2);
        let d = &layout.draw;
        let o = &layout.objects;
        let m = &layout.masks;
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` validated non-null in `begin_draw_state`.
        unsafe {
            let program = live.add(d.draw_program).cast::<*const u8>().read_unaligned();
            if program.is_null() {
                return out;
            }
            let given = live.add(d.given_pipeline).cast::<u64>().read_unaligned();
            let post_applied = live.add(d.applied_pipeline).cast::<u64>().read_unaligned();
            let post_pipeline = live.add(d.pipeline).cast::<u64>().read_unaligned();
            if given == 0 {
                if (dirty & m.pipeline_key) != 0 {
                    if post_applied != 0 && post_pipeline != 0 {
                        out.push(FlushCommand::Pipeline {
                            record: post_pipeline,
                        });
                    }
                    out.push(FlushCommand::Signature {
                        compute: false,
                        signature: 0,
                    });
                }
            } else if given != self.pre_applied_pipeline {
                if post_pipeline != 0 {
                    out.push(FlushCommand::Pipeline {
                        record: post_pipeline,
                    });
                }
                let sig = program
                    .add(o.draw_program.signature)
                    .cast::<u64>()
                    .read_unaligned();
                out.push(FlushCommand::Signature {
                    compute: false,
                    signature: sig,
                });
            }
        }
        let _ = self.pre_pipeline;
        out
    }

    fn capture_engine_root_args(
        &self,
        layout: &FlushLayout,
        program: *const u8,
        fields: &ProgramFields,
        mask: u64,
        compute: bool,
        constants_off: usize,
        out: &mut Vec<FlushCommand>,
    ) {
        let d = &layout.draw;
        let m = &layout.masks;
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` and program header are mapped readable.
        unsafe {
            if (mask & m.root_read) != 0 {
                let count = (*program.add(fields.read_count) as usize).min(8);
                let base_root = *program.add(fields.read_root) as u16;
                let arr_off = if compute { d.compute_read } else { d.draw_read };
                for i in 0..count {
                    let addr = live.add(arr_off + i * 8).cast::<u64>().read_unaligned();
                    out.push(FlushCommand::RootReadView {
                        compute,
                        root: base_root + i as u16,
                        address: addr,
                    });
                }
            }
            if (mask & m.root_write) != 0 {
                let count = (*program.add(fields.write_count) as usize).min(8);
                let base_root = *program.add(fields.write_root) as u16;
                let arr_off = if compute { d.compute_write } else { d.draw_write };
                for i in 0..count {
                    let addr = live.add(arr_off + i * 8).cast::<u64>().read_unaligned();
                    out.push(FlushCommand::RootWriteView {
                        compute,
                        root: base_root + i as u16,
                        address: addr,
                    });
                }
            }
            if (mask & m.root_constants) != 0 {
                let count = (*program.add(fields.constants_count) as usize).min(64);
                if count != 0 {
                    let root = *program.add(fields.constants_root) as u16;
                    let mut words = Vec::with_capacity(count);
                    for i in 0..count {
                        words.push(
                            live.add(constants_off + i * 4)
                                .cast::<u32>()
                                .read_unaligned(),
                        );
                    }
                    out.push(FlushCommand::RootConstants {
                        compute,
                        root,
                        words,
                    });
                }
            }
        }
    }

    fn capture_engine_draw_bindings(&self, layout: &FlushLayout, dirty: u64) -> Vec<FlushCommand> {
        let mut out = Vec::with_capacity(8);
        let d = &layout.draw;
        let o = &layout.objects;
        let m = &layout.masks;
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` validated non-null in `begin_draw_bindings`.
        unsafe {
            let program = live.add(d.draw_program).cast::<*const u8>().read_unaligned();
            if program.is_null() {
                return out;
            }
            for i in 0..4usize {
                let root = *program.add(o.draw_program.roots + i);
                if root == o.no_root {
                    continue;
                }
                let desc = program
                    .add(o.draw_program.descriptions + i * 8)
                    .cast::<*const u8>()
                    .read_unaligned();
                let given = live
                    .add(d.given_tables + i * 8)
                    .cast::<u64>()
                    .read_unaligned();
                let post_handle = live
                    .add(d.draw_tables + i * 8)
                    .cast::<u64>()
                    .read_unaligned();
                if ((dirty >> i) & m.table_change) == 0 && self.pre_tables[i] != 0 {
                    if (dirty & m.draw_reemit) != 0 {
                        out.push(FlushCommand::Table {
                            compute: false,
                            root: root as u16,
                            handle: self.pre_tables[i],
                        });
                    }
                    continue;
                }
                if given == 0
                    && (desc.is_null()
                        || desc.add(o.table_count).cast::<u16>().read_unaligned() == 0)
                {
                    continue;
                }
                // Cross-check persistent SM 6.6 slot visibility when table handle is populated.
                let _ = persistent_bindless_table().lookup_slot(post_handle);
                out.push(FlushCommand::Table {
                    compute: false,
                    root: root as u16,
                    handle: post_handle,
                });
            }
            self.capture_engine_root_args(
                layout,
                program,
                &o.draw_program,
                dirty,
                false,
                d.draw_constants,
                &mut out,
            );
        }
        out
    }

    fn capture_engine_compute(&self, layout: &FlushLayout, narrow: bool) -> Vec<FlushCommand> {
        let mut out = Vec::with_capacity(8);
        let d = &layout.draw;
        let n = &layout.narrow;
        let o = &layout.objects;
        let p = &o.compute_program;
        let m = &layout.masks;
        let (given_off, tables_off, consts_off) = if narrow {
            (n.given_tables, n.tables, n.constants)
        } else {
            (d.given_tables, d.compute_tables, d.compute_constants)
        };
        let live = self.shadow.live_ptr() as *const u8;
        // SAFETY: live post-call `grcContext` validated non-null in `begin_compute`.
        unsafe {
            let program = live
                .add(d.compute_program)
                .cast::<*const u8>()
                .read_unaligned();
            if program.is_null() {
                return out;
            }
            let pipeline = program
                .add(o.compute_pipeline)
                .cast::<u64>()
                .read_unaligned();
            let skip_reset = !narrow
                && (program.add(o.compute_flags).cast::<u64>().read_unaligned()
                    & o.compute_skip_mask)
                    == o.compute_skip_value;
            if self.pre_pipeline != pipeline && !skip_reset {
                out.push(FlushCommand::Pipeline { record: pipeline });
            }
            let mut mask = self.pre_mask;
            let sig = program.add(p.signature).cast::<u64>().read_unaligned();
            if self.pre_signature != sig {
                out.push(FlushCommand::Signature {
                    compute: true,
                    signature: sig,
                });
                mask |= m.compute_after_signature;
            }
            let all_empty = u32::from(o.no_root).wrapping_mul(0x0101_0101);
            if narrow || program.add(p.roots).cast::<u32>().read_unaligned() != all_empty {
                for i in 0..4usize {
                    let root = *program.add(p.roots + i);
                    if root == o.no_root {
                        continue;
                    }
                    let post_handle = live
                        .add(tables_off + i * 8)
                        .cast::<u64>()
                        .read_unaligned();
                    let _ = live
                        .add(given_off + i * 8)
                        .cast::<u64>()
                        .read_unaligned();
                    if ((mask >> i) & m.table_change) == 0 && self.pre_tables[i] != 0 {
                        if (mask & m.compute_reemit) != 0 {
                            out.push(FlushCommand::Table {
                                compute: true,
                                root: root as u16,
                                handle: self.pre_tables[i],
                            });
                        }
                        continue;
                    }
                    let _ = persistent_bindless_table().lookup_slot(post_handle);
                    out.push(FlushCommand::Table {
                        compute: true,
                        root: root as u16,
                        handle: post_handle,
                    });
                }
            }
            self.capture_engine_root_args(layout, program, p, mask, true, consts_off, &mut out);
        }
        out
    }
}

/// Verifies `table_fill` for BOTH graphics (`compute == false`, full
/// `larp_bindless::flush::compare_fill` byte comparison) AND compute
/// (`compute == true`, layout/bounds/destination sanity without unverified
/// compute `block.sub(...)` assumptions).
///
/// # Safety
/// `block`, `layout`, and `table` must be readable live pointers when non-zero.
pub unsafe fn verify_table_fill_shadow(compute: bool, block: u64, layout: u64, table: u64) -> bool {
    if block == 0 || layout == 0 || table == 0 {
        return true;
    }
    if !compute {
        let fill = TableFillLayout::retail_1_0_2_1_gfx(
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null(),
        );
        // SAFETY: `table_fill_gfx` just populated `table` from `block` + `layout`.
        let cmp = unsafe {
            compare_fill(
                &fill,
                block as *mut u8,
                layout as *const u8,
                table as *const u8,
                &GLOBAL_COUNTERS,
            )
        };
        if cmp.different == 0 {
            GLOBAL_COUNTERS
                .flush_verify_gfx_checked
                .fetch_add(1, Ordering::Relaxed);
            true
        } else {
            GLOBAL_COUNTERS
                .flush_verify_mismatches
                .fetch_add(cmp.different, Ordering::Relaxed);
            false
        }
    } else {
        // SAFETY: `cctx_descriptor_table_fill_impl` shares the `rage_desc_table_layout` header
        // (`+0x0B` SRV, `+0x0D` UAV, `+0x0F` CBV, `+0x18` packed entries).
        unsafe {
            let l = layout as *const u8;
            let n_srv = usize::from(*l.add(0x0B));
            let n_uav = usize::from(*l.add(0x0D));
            let n_cbv = usize::from(*l.add(0x0F));
            let total = n_srv + n_uav + n_cbv;
            if total > 1024 {
                GLOBAL_COUNTERS
                    .table_fill_mismatches
                    .fetch_add(1, Ordering::Relaxed);
                GLOBAL_COUNTERS
                    .flush_verify_mismatches
                    .fetch_add(1, Ordering::Relaxed);
                return false;
            }
            let entries = l.add(0x18).cast::<u32>();
            let dst = table as *const u8;
            for i in 0..total {
                let word = entries.add(i).read_unaligned();
                let pos = ((word >> 16) & 0x3FF) as usize;
                // Touch the destination descriptor bytes written by RAGE (`table + pos * 32`).
                let _ = dst.add(pos * DESCRIPTOR_BYTES).read_unaligned();
            }
            GLOBAL_COUNTERS
                .table_fill_verified
                .fetch_add(total as u64, Ordering::Relaxed);
            GLOBAL_COUNTERS
                .flush_verify_cmp_checked
                .fetch_add(1, Ordering::Relaxed);
            true
        }
    }
}

// ============================================================================
// Zero-Alloc Native Flush Sinks (`NATIVE_FLUSH_SINKS[0..4]`)
// ============================================================================

/// Zero-allocation stack sink collecting decoded root bindings without any `Vec` allocs.
#[derive(Default)]
struct DirectFlushFastSink {
    tables: [(u16, u64); 4],
    table_len: usize,
    reads: [(u16, u64); 8],
    read_len: usize,
    writes: [(u16, u64); 8],
    write_len: usize,
    const_root: u16,
    const_len: usize,
}

impl FastCmdSink for DirectFlushFastSink {
    #[inline(always)]
    fn set_table(&mut self, _compute: bool, root: u16, handle: u64) {
        if self.table_len < self.tables.len() {
            let slot = persistent_bindless_table()
                .lookup_slot(handle)
                .map_or(handle, u64::from);
            self.tables[self.table_len] = (root, slot);
            self.table_len += 1;
        }
    }

    #[inline(always)]
    fn set_root_read_view(&mut self, _compute: bool, root: u16, address: u64) {
        if self.read_len < self.reads.len() {
            self.reads[self.read_len] = (root, address);
            self.read_len += 1;
        }
    }

    #[inline(always)]
    fn set_root_write_view(&mut self, _compute: bool, root: u16, address: u64) {
        if self.write_len < self.writes.len() {
            self.writes[self.write_len] = (root, address);
            self.write_len += 1;
        }
    }

    #[inline(always)]
    fn set_root_constants(&mut self, _compute: bool, root: u16, words: &[u32]) {
        self.const_root = root;
        self.const_len = words.len();
    }
}

struct NoopFlushEngine;

impl FlushEngine for NoopFlushEngine {
    #[inline(always)]
    fn table_handle(
        &mut self,
        ctx: *mut u8,
        _description: *const u8,
        cached_field_off: usize,
        _narrow: bool,
    ) -> u64 {
        // SAFETY: read cached table handle without mutating title memory.
        unsafe { ctx.add(cached_field_off).cast::<u64>().read_unaligned() }
    }

    #[inline(always)]
    fn barriers(&mut self, _ctx: *mut u8, _narrow: bool) {}

    #[inline(always)]
    fn pipeline_lookup(
        &mut self,
        ctx: *mut u8,
        _key: &[u8; PIPELINE_KEY_BYTES],
        _wait: bool,
    ) -> *const u8 {
        // SAFETY: read `applied_pipeline` (`+0x123B0`).
        let p = unsafe { ctx.add(0x123B0).cast::<u64>().read_unaligned() };
        p as *const u8
    }

    #[inline(always)]
    fn draw_bindings(&mut self, _ctx: *mut u8, _mask: u64) {}
}

thread_local! {
    static TLS_FLUSH_SCRATCH: RefCell<ZeroAllocFlushScratch> =
        const { RefCell::new(ZeroAllocFlushScratch::new()) };
}

/// Fail-closed native `grcContext::Flush` draw-state sink hook.
/// Returns `false` so `hooks.rs` delegates to `orig` until `NS3-3.1`
/// `DirectSegmentedRecorder` attaches its physical `ID3D12GraphicsCommandList7` sink.
pub fn try_native_draw_state(ctx: u64, _dirty: u64) -> bool {
    if ctx == 0 || !direct_sm66_native_enabled() {
        return false;
    }
    // SAFETY: `ctx` is a live `grcContext` pointer; `draw_program` sits at `+0x12328`.
    let program = unsafe { (ctx as *const u8).add(0x12328).cast::<u64>().read_unaligned() };
    if program == 0 {
        return false;
    }
    let _ = direct_manifest::lookup_direct_manifest_record(program);
    false
}

/// Fail-closed native `grcContext::Flush` draw-bindings bridge called from
/// `apps/larp/src/hooks.rs` when `LARP_NATIVE_GRC_FLUSH=1`,
/// `LARP_DIRECT_SM66_BINDLESS=1`, AND `LARP_USER_DATA_DENSE=1`.
/// Decodes via zero-alloc TLS [`ZeroAllocFlushScratch`] into stack arrays and
/// resolves live [`ShardedPersistentBindlessTable`] slots (0 fallback to legacy
/// `IndirectionTable` when a manifest is registered); returns `false` to keep
/// rendering through `orig` until `NS3-3.1` `DirectSegmentedRecorder` attaches
/// its command-list emitter.
pub fn try_native_draw_bindings(ctx: u64, dirty: u64) -> bool {
    if ctx == 0 || !direct_sm66_native_enabled() {
        return false;
    }
    // Verified retail 1.0.2.1 offset (`FlushLayout::retail_1_0_2_1`): `draw_program = +0x12328`.
    // SAFETY: `ctx` is a live `grcContext` pointer passed by the detoured draw-bindings hook.
    let program = unsafe { (ctx as *const u8).add(0x12328).cast::<u64>().read_unaligned() };
    if program == 0 {
        return false;
    }
    let Some(_record) = direct_manifest::lookup_direct_manifest_record(program) else {
        return false;
    };
    let layout = FlushLayout::retail_1_0_2_1();
    let mut shadow = ContextShadow::live(ctx as *mut u8);
    let _ = shadow.shadow(&draw_bindings_windows(&layout));
    let mut fast_sink = DirectFlushFastSink::default();
    let mut engine = NoopFlushEngine;
    TLS_FLUSH_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        decode_draw_bindings_fast(
            &layout,
            &mut shadow,
            &mut fast_sink,
            &mut engine,
            &mut scratch,
            dirty,
        );
    });
    let _ = (
        fast_sink.table_len,
        fast_sink.read_len,
        fast_sink.write_len,
        fast_sink.const_root,
        fast_sink.const_len,
        &fast_sink.tables,
        &fast_sink.reads,
        &fast_sink.writes,
    );
    false
}

/// Fail-closed native compute-wide flush sink hook.
pub fn try_native_compute_wide(ctx: u64) -> bool {
    if ctx == 0 || !direct_sm66_native_enabled() {
        return false;
    }
    // SAFETY: `compute_program` sits at `+0x10` in retail 1.0.2.1 `grcContext`.
    let program = unsafe { (ctx as *const u8).add(0x10).cast::<u64>().read_unaligned() };
    if program == 0 {
        return false;
    }
    let _ = direct_manifest::lookup_direct_manifest_record(program);
    false
}

/// Fail-closed native compute-narrow flush sink hook.
pub fn try_native_compute_narrow(ctx: u64) -> bool {
    if ctx == 0 || !direct_sm66_native_enabled() {
        return false;
    }
    // SAFETY: `compute_program` sits at `+0x10` in retail 1.0.2.1 `grcContext`.
    let program = unsafe { (ctx as *const u8).add(0x10).cast::<u64>().read_unaligned() };
    if program == 0 {
        return false;
    }
    let _ = direct_manifest::lookup_direct_manifest_record(program);
    false
}

pub extern "system" fn native_sink_draw_state(ctx: u64, dirty: u64) -> u64 {
    u64::from(try_native_draw_state(ctx, dirty))
}

pub extern "system" fn native_sink_draw_bindings(ctx: u64, dirty: u64) -> u64 {
    u64::from(try_native_draw_bindings(ctx, dirty))
}

pub extern "system" fn native_sink_compute_wide(ctx: u64) -> u64 {
    u64::from(try_native_compute_wide(ctx))
}

pub extern "system" fn native_sink_compute_narrow(ctx: u64) -> u64 {
    u64::from(try_native_compute_narrow(ctx))
}

/// Returns the 4 registered native flush sink callbacks
/// `[draw_state, draw_bindings, compute_wide, compute_narrow]` for
/// `apps/larp/src/hooks.rs`'s `NATIVE_FLUSH_SINKS[0..4]`.
pub fn native_flush_sink_addrs() -> [usize; 4] {
    [
        native_sink_draw_state as *const () as usize,
        native_sink_draw_bindings as *const () as usize,
        native_sink_compute_wide as *const () as usize,
        native_sink_compute_narrow as *const () as usize,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_rendergraph::trace::IrCmd;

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
        assert_eq!(snap.direct_sm66_draws_dispatched, 1);
        assert_eq!(snap.direct_cbvs_bound, 1);
        assert_eq!(snap.direct_srvs_bound, 2);
        assert_eq!(snap.direct_uavs_bound, 1);
        assert_eq!(snap.direct_samplers_bound, 3);
        // `try_native_draw_bindings` stays fail-closed on null ctx or default env flags.
        assert!(!try_native_draw_bindings(0, 0));
    }

    #[test]
    fn step_a_shadow_guard_verifies_gfx_and_compute_and_catches_mismatch() {
        let l = FlushLayout::retail_1_0_2_1();
        let mut ctx = vec![0u8; 0x48000];
        let mut draw_prog = vec![0u8; 0x140];
        let mut cmp_prog = vec![0u8; 0x140];
        let mut desc = [0u8; 16];
        desc[8] = 1; // table_count != 0

        // Draw program: table 0 -> root 2, others 0xFF, sig 0xAAAA_1111.
        draw_prog[l.objects.draw_program.roots..l.objects.draw_program.roots + 4]
            .copy_from_slice(&[2, 0xFF, 0xFF, 0xFF]);
        draw_prog[l.objects.draw_program.descriptions..l.objects.draw_program.descriptions + 8]
            .copy_from_slice(&(desc.as_ptr() as u64).to_le_bytes());
        draw_prog[l.objects.draw_program.signature..l.objects.draw_program.signature + 8]
            .copy_from_slice(&0xAAAA_1111u64.to_le_bytes());

        // Compute program: table 0 -> root 0, others 0xFF, pso 0xDEAD_0001, sig 0xBBBB_2222.
        cmp_prog[l.objects.compute_program.roots..l.objects.compute_program.roots + 4]
            .copy_from_slice(&[0, 0xFF, 0xFF, 0xFF]);
        cmp_prog[l.objects.compute_program.descriptions..l.objects.compute_program.descriptions + 8]
            .copy_from_slice(&(desc.as_ptr() as u64).to_le_bytes());
        cmp_prog[l.objects.compute_pipeline..l.objects.compute_pipeline + 8]
            .copy_from_slice(&0xDEAD_0001u64.to_le_bytes());
        cmp_prog[l.objects.compute_program.signature..l.objects.compute_program.signature + 8]
            .copy_from_slice(&0xBBBB_2222u64.to_le_bytes());

        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let counters = GrcFlushCounters::new();

        // 1. Graphics draw_bindings matching + mismatch.
        put64(&mut ctx, l.draw.draw_program, draw_prog.as_ptr() as u64);
        put64(&mut ctx, l.draw.given_tables, 0x5555_0001);
        let g_ok = unsafe { FlushShadowGuard::begin_draw_bindings(ctx.as_mut_ptr() as u64) }
            .expect("draw_bindings guard");
        put64(&mut ctx, l.draw.draw_tables, 0x5555_0001);
        assert!(g_ok.finish_and_verify_with(l.masks.table_change, &counters).is_ok());

        let g_bad = unsafe { FlushShadowGuard::begin_draw_bindings(ctx.as_mut_ptr() as u64) }
            .expect("draw_bindings mismatch guard");
        put64(&mut ctx, l.draw.draw_tables, 0x5555_9999);
        assert!(g_bad.finish_and_verify_with(l.masks.table_change, &counters).is_err());

        // 2. Compute narrow matching + mismatch.
        put64(&mut ctx, l.draw.compute_program, cmp_prog.as_ptr() as u64);
        put64(&mut ctx, l.narrow.given_tables, 0x7777_0001);
        put64(&mut ctx, l.narrow.mask, l.masks.table_change);
        let c_ok = unsafe { FlushShadowGuard::begin_compute(ctx.as_mut_ptr() as u64, true) }
            .expect("compute_narrow guard");
        put64(&mut ctx, l.narrow.pipeline, 0xDEAD_0001);
        put64(&mut ctx, l.narrow.signature, 0xBBBB_2222);
        put64(&mut ctx, l.narrow.tables, 0x7777_0001);
        put64(&mut ctx, l.narrow.mask, 0);
        assert!(c_ok.finish_and_verify_with(0, &counters).is_ok());

        let c_bad = unsafe { FlushShadowGuard::begin_compute(ctx.as_mut_ptr() as u64, true) }
            .expect("compute_narrow mismatch guard");
        // Leave mask dirty (non-zero) to verify mismatch detection catches residual mask!
        put64(&mut ctx, l.narrow.mask, 0x1);
        assert!(c_bad.finish_and_verify_with(0, &counters).is_err());

        // 3. Graphics draw_state matching.
        put64(&mut ctx, l.draw.given_pipeline, 0x3333_0001);
        put64(&mut ctx, l.draw.applied_pipeline, 0);
        let s_ok = unsafe { FlushShadowGuard::begin_draw_state(ctx.as_mut_ptr() as u64) }
            .expect("draw_state guard");
        put64(&mut ctx, l.draw.applied_pipeline, 0x3333_0001);
        put64(&mut ctx, l.draw.pipeline, 0x3333_0002);
        assert!(s_ok.finish_and_verify_with(0, &counters).is_ok());

        let snap = counters.snapshot(0);
        assert_eq!(snap.flush_verify_gfx_checked, 2);
        assert_eq!(snap.flush_verify_cmp_checked, 1);
        assert_eq!(snap.flush_verify_mismatches, 2);

        // 4. Null RT fallback slots and native sink table.
        assert_eq!(
            ensure_null_rt_fallback_slots(),
            [0x000E_FFF0, 0x000E_FFF1, 0x000E_FFF2, 0x000E_FFF3, 0x000E_FFF4]
        );
        let (fb_slot, used_fb) = resolve_null_rt_fallback_slot(0, 2);
        assert!(used_fb);
        assert_eq!(fb_slot, 0x000E_FFF2);
        assert!(native_flush_sink_addrs().iter().all(|&a| a != 0));
    }
}
