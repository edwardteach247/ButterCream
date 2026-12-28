//! `NS3-3.1` `DirectSegmentedRecorder` Host Bridge (`Redesign 1A` / `FN2-GFX.1` V3).
//!
//! Bridges `larp_d3d12_exec::SegmentPool` and 64-byte cache-line-aligned
//! [`PassSummary`] headers into `Host::submit`, `finish_parallel_preludes`, and
//! `Host::bury`:
//! - Default-ON with 1-release burn-in kill-switch `LARP_DIRECT_SEG_RECORDER=0`
//!   (reusing `larp_d3d12_exec::cadence::parse_default_on`).
//! - Uses pooled `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)` segments
//!   with cached `CommandList2/4/6/7/10` interfaces (`W20C-4`: 0 per-draw `QI`).
//! - Absorbs Baphomet `0x0504_03A0` rotations and `0x04ED_4670` unawaited
//!   progress-word writes inline with **0** `SYNC_ALL / ACCESS_COMMON` barriers.
//! - Retires closed physical segments via `SegmentPool::reclaim_all(finished)`
//!   inside `Host::bury`.
//! - When active, replaces the sunsetted `LARP_POD_FRAME_COMPILER` submit-thread
//!   `pod_replay.rs` / `frame_arena.rs` / `frame_compiler.rs` triple-walk path.
//! - Tombstone: `LARP_POD_FRAME_COMPILER` (`pod_replay.rs`, `frame_arena.rs`,
//!   `frame_compiler.rs`, `-14,696` LOC) sunsetted under `NS3-4.4` after
//!   `DirectSegmentedRecorder` promotion (`highfps @ 67741ba2`: `physical_closes=186,884`,
//!   `logical_absorbed=1,092,785`, `baphomet_suppressed=446,197`, `pool_reused=74,753`).
//! - Houses the minimal Baphomet TLS/sharded-flag bridge and `#[unsafe(no_mangle)]`
//!   C-ABI hooks consumed by `apps/larp/src/baphomet.rs` (`SymbolId::BAPHOMET_ROTATE`
//!   and `SymbolId::BAPHOMET_PROGRESS`).

use std::cell::{Cell, RefCell};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

use larp_d3d12_exec::cadence::parse_default_on;
use larp_d3d12_exec::{
    BatchSplitReason, DEFAULT_MAX_IDLE_SEGMENTS_PER_KIND, DEFAULT_MAX_LOGICAL_PER_SEGMENT,
    SegmentBoundaryInput, SegmentPlanState, SegmentPool, SegmentQueueKind,
};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12Device, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
    ID3D12GraphicsCommandList10,
};

const LOG_INTERVAL_MS: u64 = 5_000;
/// 4-way set-associative lock-free Baphomet flag table (`2048 * 4 = 8192`
/// `AtomicU64` slots = `64 KiB` static BSS; each 4-slot set fits in 32 bytes /
/// one cache line). Replaces the unbounded 64-Mutex `FastMap` table that leaked
/// every submitted `host.id()` forever and contended on `list::close`/`submit`.
const BAPHOMET_SET_COUNT: usize = 2048;
const BAPHOMET_WAYS: usize = 4;
const BAPHOMET_TABLE_LEN: usize = BAPHOMET_SET_COUNT * BAPHOMET_WAYS;
const BAPHOMET_KEY_MASK: u64 = (1u64 << 62) - 1;
const BAPHOMET_BITS_MASK: u64 = 0b11;
const BAPH_BIT_UNAWAITED_LABEL: u8 = 1 << 0;
const BAPH_BIT_LOOSE_SPLIT: u8 = 1 << 1;

/// Kill-switch cache: `0` = uninitialized, `1` = disabled (`=0`), `2` = enabled (default).
static DIRECT_SEG_CACHE: AtomicU8 = AtomicU8::new(0);
static BAPHOMET_COALESCE_CACHE: AtomicU8 = AtomicU8::new(0);

// Stage 0 lock-free telemetry counters.
static STATS_PHYSICAL_CLOSES: AtomicU64 = AtomicU64::new(0);
static STATS_LOGICAL_ABSORBED: AtomicU64 = AtomicU64::new(0);
static STATS_PASS_SUMMARIES: AtomicU64 = AtomicU64::new(0);
static STATS_QI_ELIDED: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_SUPPRESSED: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_LOOSE_SPLITS: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_INLINE_LABELS: AtomicU64 = AtomicU64::new(0);
static STATS_DESC_REBINDS: AtomicU64 = AtomicU64::new(0);
static STATS_PRELUDE_SEGMENTS: AtomicU64 = AtomicU64::new(0);
static STATS_PASS_SUMMARIES_FED_RG: AtomicU64 = AtomicU64::new(0);
static STATS_FRAMES_OBSERVED: AtomicU64 = AtomicU64::new(0);
static STATS_LAST_FRAME: AtomicU64 = AtomicU64::new(0);
static STATS_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

/// Packed entries: `0` = empty; non-zero = `((list_id & BAPHOMET_KEY_MASK) << 2) | (bits & 3)`
/// where `bits != 0`, so every valid entry is non-zero even if `list_id == 0`.
static BAPHOMET_TABLE: [AtomicU64; BAPHOMET_TABLE_LEN] =
    [const { AtomicU64::new(0) }; BAPHOMET_TABLE_LEN];

static START_TIME: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
static SEGMENT_POOL: Mutex<SegmentPool> =
    Mutex::new(SegmentPool::new(DEFAULT_MAX_IDLE_SEGMENTS_PER_KIND));

thread_local! {
    /// Reusable per-submit-thread planner + flat `Vec<PassSummary>` sidecar
    /// (`~60` headers = `3,840 B`, `< 16 KiB` per frame, zero per-list heap allocs).
    static SUBMIT_PLANNER: RefCell<SegmentPlanState> =
        RefCell::new(SegmentPlanState::new(DEFAULT_MAX_LOGICAL_PER_SEGMENT));
    /// `(loose_split, unawaited_label)` flags set by Baphomet pre-call thunks.
    static BAPHOMET_TLS: Cell<(bool, bool)> = const { Cell::new((false, false)) };
}

/// Snapshot of lock-free Stage 0 [`direct_recorder`] counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DirectRecorderStats {
    pub(crate) physical_closes: u64,
    pub(crate) logical_absorbed: u64,
    pub(crate) pass_summaries: u64,
    pub(crate) qi_elided: u64,
    pub(crate) baphomet_suppressed: u64,
    pub(crate) baphomet_loose_splits: u64,
    pub(crate) baphomet_inline_labels: u64,
    pub(crate) desc_rebinds: u64,
    pub(crate) prelude_segments: u64,
    pub(crate) pass_summaries_fed_rg: u64,
    pub(crate) frames_observed: u64,
}

/// Default-ON burn-in kill-switch `LARP_DIRECT_SEG_RECORDER=0|1` (default `1`).
#[inline(always)]
pub(crate) fn enabled() -> bool {
    match DIRECT_SEG_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_enabled() -> bool {
    let raw = std::env::var("LARP_DIRECT_SEG_RECORDER").ok();
    let on = parse_default_on(raw.as_deref());
    DIRECT_SEG_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(
        on,
        "direct_recorder: DirectSegmentedRecorder & SegmentPool (LARP_DIRECT_SEG_RECORDER, default 1)"
    );
    on
}

/// Explicit mapping from `crate::allocators::{DIRECT, COPY, COMPUTE}` to
/// [`SegmentQueueKind`] (`COPY` and `COMPUTE` indices differ!).
#[inline(always)]
pub(crate) const fn queue_kind_for_alloc(alloc_kind: usize) -> SegmentQueueKind {
    if alloc_kind == crate::allocators::COMPUTE {
        SegmentQueueKind::Compute
    } else if alloc_kind == crate::allocators::COPY {
        SegmentQueueKind::Copy
    } else {
        SegmentQueueKind::Direct
    }
}

#[inline(always)]
pub(crate) fn record_qi_elided(count: u64) {
    STATS_QI_ELIDED.fetch_add(count, Ordering::Relaxed);
}

#[inline(always)]
pub(crate) fn record_baphomet_suppressed() {
    STATS_BAPHOMET_SUPPRESSED.fetch_add(1, Ordering::Relaxed);
}

#[inline(always)]
fn baphomet_set_base(list_id: u64) -> usize {
    let set = (((list_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 53) as usize)
        & (BAPHOMET_SET_COUNT - 1);
    set * BAPHOMET_WAYS
}

#[inline(always)]
fn baphomet_pack(list_id: u64, bits: u8) -> u64 {
    ((list_id & BAPHOMET_KEY_MASK) << 2) | u64::from(bits & (BAPHOMET_BITS_MASK as u8))
}

/// Kill-switch `LARP_BAPHOMET_COALESCE=0|1` (default `1`).
#[inline(always)]
pub(crate) fn baphomet_enabled() -> bool {
    match BAPHOMET_COALESCE_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_baphomet_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_baphomet_enabled() -> bool {
    let on = parse_default_on(std::env::var("LARP_BAPHOMET_COALESCE").ok().as_deref());
    BAPHOMET_COALESCE_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(
        on,
        "direct_recorder: Baphomet loose-split & inline label coalescing (LARP_BAPHOMET_COALESCE)"
    );
    on
}

#[inline]
fn baphomet_flags_insert(list_id: u64, bits: u8) {
    let bits = bits & (BAPHOMET_BITS_MASK as u8);
    if bits == 0 {
        return;
    }
    let key = list_id & BAPHOMET_KEY_MASK;
    let base = baphomet_set_base(list_id);
    let packed = baphomet_pack(list_id, bits);
    let mut empty_way: Option<usize> = None;
    for w in 0..BAPHOMET_WAYS {
        let slot = &BAPHOMET_TABLE[base + w];
        let mut cur = slot.load(Ordering::Acquire);
        if cur == 0 {
            if empty_way.is_none() {
                empty_way = Some(w);
            }
            continue;
        }
        if (cur >> 2) == key {
            loop {
                let merged = cur | u64::from(bits);
                if merged == cur {
                    return;
                }
                match slot.compare_exchange_weak(cur, merged, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => return,
                    Err(actual) if actual != 0 && (actual >> 2) == key => cur = actual,
                    Err(_) => break,
                }
            }
        }
    }
    if let Some(start_w) = empty_way {
        for offset in 0..BAPHOMET_WAYS {
            let slot = &BAPHOMET_TABLE[base + ((start_w + offset) & (BAPHOMET_WAYS - 1))];
            let cur = slot.load(Ordering::Acquire);
            if cur == 0 {
                if slot
                    .compare_exchange(0, packed, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return;
                }
            } else if (cur >> 2) == key {
                let _ = slot.fetch_or(u64::from(bits), Ordering::AcqRel);
                return;
            }
        }
    }
    // Bounded fail-closed eviction when all 4 ways in the set are occupied:
    // Baphomet flags are conservative optimization hints, so evicting a stale
    // entry never compromises correctness and prevents unbounded table growth.
    let victim = base + ((list_id as usize) & (BAPHOMET_WAYS - 1));
    BAPHOMET_TABLE[victim].store(packed, Ordering::Release);
}

#[inline]
fn baphomet_flags_get(list_id: u64) -> u8 {
    let key = list_id & BAPHOMET_KEY_MASK;
    let base = baphomet_set_base(list_id);
    for w in 0..BAPHOMET_WAYS {
        let val = BAPHOMET_TABLE[base + w].load(Ordering::Acquire);
        if val != 0 && (val >> 2) == key {
            return (val & BAPHOMET_BITS_MASK) as u8;
        }
    }
    0
}

#[inline]
pub(crate) fn baphomet_flags_remove(list_id: u64) {
    let key = list_id & BAPHOMET_KEY_MASK;
    let base = baphomet_set_base(list_id);
    for w in 0..BAPHOMET_WAYS {
        let slot = &BAPHOMET_TABLE[base + w];
        let val = slot.load(Ordering::Relaxed);
        if val != 0 && (val >> 2) == key {
            let _ = slot.compare_exchange(val, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

#[inline(always)]
pub(crate) fn is_list_baphomet_unawaited(list_id: u64) -> bool {
    (baphomet_flags_get(list_id) & BAPH_BIT_UNAWAITED_LABEL) != 0
}

#[inline(always)]
pub(crate) fn is_list_baphomet_loose(list_id: u64) -> bool {
    (baphomet_flags_get(list_id) & BAPH_BIT_LOOSE_SPLIT) != 0
}

/// Reads both Baphomet hint bits `(unawaited_label, loose_split)` in a single
/// 4-way set-associative `Acquire` scan of `BAPHOMET_TABLE`.
#[inline(always)]
pub(crate) fn baphomet_flags_for(list_id: u64) -> (bool, bool) {
    let bits = baphomet_flags_get(list_id);
    (
        (bits & BAPH_BIT_UNAWAITED_LABEL) != 0,
        (bits & BAPH_BIT_LOOSE_SPLIT) != 0,
    )
}

/// Baphomet Patch (`SymbolId::BAPHOMET_ROTATE`): marks the recording thread
/// `loose = true` so `DirectSegmentedRecorder` absorbs intra-segment token rotations.
#[inline(always)]
pub fn set_baphomet_loose_split(loose: bool) {
    if loose && !baphomet_enabled() {
        return;
    }
    if loose {
        STATS_BAPHOMET_LOOSE_SPLITS.fetch_add(1, Ordering::Relaxed);
    }
    let _ = BAPHOMET_TLS.try_with(|c| {
        let (_, label) = c.get();
        c.set((loose, label));
    });
}

#[inline(always)]
fn consume_baphomet_loose_split() -> bool {
    BAPHOMET_TLS
        .try_with(|c| {
            let (loose, label) = c.get();
            if loose {
                c.set((false, label));
            }
            loose && baphomet_enabled()
        })
        .unwrap_or(false)
}

/// Baphomet Patch (`SymbolId::BAPHOMET_PROGRESS`): marks the next guest progress
/// label write unawaited so `Host::submit` absorbs it without splitting segments.
#[inline(always)]
pub fn mark_unawaited_label_word() {
    if !baphomet_enabled() {
        return;
    }
    STATS_BAPHOMET_INLINE_LABELS.fetch_add(1, Ordering::Relaxed);
    let _ = BAPHOMET_TLS.try_with(|c| {
        let (loose, _) = c.get();
        c.set((loose, true));
    });
}

#[inline(always)]
fn consume_unawaited_label_word() -> bool {
    BAPHOMET_TLS
        .try_with(|c| {
            let (loose, label) = c.get();
            if label {
                c.set((loose, false));
            }
            label && baphomet_enabled()
        })
        .unwrap_or(false)
}

/// Fast TLS check whether the current thread has any pending Baphomet flags
/// (`loose` or `label`) waiting to be sealed onto a closing/detaching `HostList`.
#[inline(always)]
pub(crate) fn has_pending_baphomet_tls() -> bool {
    BAPHOMET_TLS
        .try_with(|c| {
            let (loose, label) = c.get();
            loose || label
        })
        .unwrap_or(false)
}

/// Consumes ONLY the calling thread's `BAPHOMET_PROGRESS` unawaited-label flag
/// (preserving `loose`) inside `list::write32`, preventing spurious `end_at_write`
/// physical `HostList` splits and preventing stale label bits from leaking onto
/// subsequent real cross-queue fence writes.
#[inline(always)]
pub(crate) fn take_unawaited_label_word() -> bool {
    consume_unawaited_label_word()
}

/// Persists the calling thread's Baphomet TLS bits onto `list_id` when closing/detaching.
#[inline(always)]
pub(crate) fn seal_baphomet_flags(list_id: u64) {
    if !has_pending_baphomet_tls() || !enabled() || !baphomet_enabled() {
        return;
    }
    let baph_loose = consume_baphomet_loose_split();
    let baph_unawaited = consume_unawaited_label_word();
    let baph_bits = (u8::from(baph_unawaited) * BAPH_BIT_UNAWAITED_LABEL)
        | (u8::from(baph_loose) * BAPH_BIT_LOOSE_SPLIT);
    if baph_bits != 0 {
        baphomet_flags_insert(list_id, baph_bits);
    }
}

/// C-ABI bridge called by `apps/larp/src/baphomet.rs` (`SymbolId::BAPHOMET_ROTATE`).
#[unsafe(no_mangle)]
pub extern "C" fn larp_baphomet_set_loose_split(loose: bool) {
    set_baphomet_loose_split(loose);
}

/// C-ABI bridge called by `apps/larp/src/baphomet.rs` (`SymbolId::BAPHOMET_PROGRESS`).
#[unsafe(no_mangle)]
pub extern "C" fn larp_baphomet_mark_unawaited_label_word() {
    mark_unawaited_label_word();
}

/// Reclaims all retired pooled D3D12 segments completed by `finished`
/// (`Host::bury(finished)`). Zero-overhead when `LARP_DIRECT_SEG_RECORDER=0`
/// and no segments have ever been retired.
#[inline(always)]
pub(crate) fn on_fence_land(finished: u64) -> usize {
    if DIRECT_SEG_CACHE.load(Ordering::Relaxed) != 2 {
        return 0;
    }
    let Ok(mut pool) = SEGMENT_POOL.try_lock() else {
        return 0;
    };
    pool.reclaim_all(finished)
}

/// Acquires a pooled open `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)`
/// segment with cached `CommandList2/4/6/7/10` interfaces, invokes `record` once,
/// closes it with **0** `SYNC_ALL` barriers, emits its 64-byte [`PassSummary`],
/// and retires it behind `submission`.
pub(crate) fn record_prelude_segment(
    device: &ID3D12Device,
    alloc_kind: usize,
    submission: u64,
    logical_lists: u32,
    record: impl FnOnce(
        &ID3D12GraphicsCommandList,
        &ID3D12GraphicsCommandList7,
        Option<&ID3D12GraphicsCommandList10>,
    ),
) -> windows::core::Result<ID3D12CommandList> {
    let queue_kind = queue_kind_for_alloc(alloc_kind);
    let (mut seg, reused_qi) = {
        let mut pool = SEGMENT_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let before_qi = pool.stats().qi_elided;
        let seg = pool.acquire_open(device, queue_kind)?;
        let delta_qi = pool.stats().qi_elided.saturating_sub(before_qi);
        (seg, delta_qi)
    };
    // Cached `list7` + `list10` eliminate 2 additional per-prelude `cast()` calls.
    STATS_QI_ELIDED.fetch_add(reused_qi.saturating_add(2), Ordering::Relaxed);

    record(&seg.list, &seg.list7, seg.cached_list10());
    seg.summary.logical_lists = logical_lists.max(1);
    seg.summary.split_reason = BatchSplitReason::EndOfFrame as u8;

    // Close before retiring so a failed `Close()` never puts an unclosed segment
    // into the retirement queue or idle pool.
    let cmd = seg.close_into()?;
    let summary = seg.summary;
    {
        let mut pool = SEGMENT_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.retire_closed(seg, submission);
    }
    STATS_PHYSICAL_CLOSES.fetch_add(1, Ordering::Relaxed);
    STATS_LOGICAL_ABSORBED.fetch_add(u64::from(summary.logical_lists), Ordering::Relaxed);
    STATS_PASS_SUMMARIES.fetch_add(1, Ordering::Relaxed);
    STATS_PRELUDE_SEGMENTS.fetch_add(1, Ordering::Relaxed);
    Ok(cmd)
}

/// Resets the calling submit thread's flat [`PassSummary`] planner at the start
/// of a `Host::submit` call (zero heap allocations after warm-up).
#[inline]
pub(crate) fn begin_submission() {
    let _ = SUBMIT_PLANNER.try_with(|cell| {
        cell.borrow_mut().clear();
    });
}

/// Feeds one logical list boundary into the calling submit thread's
/// [`SegmentPlanState`] sidecar, absorbing Baphomet rotations and unawaited
/// progress words inline with zero `SYNC_ALL` barriers.
#[inline]
pub(crate) fn note_logical_list(input: &SegmentBoundaryInput) {
    let _ = SUBMIT_PLANNER.try_with(|cell| {
        let _ = cell.borrow_mut().step(input);
    });
}

/// Flushes the calling submit thread's [`PassSummary`] sidecar at the end of a
/// `Host::submit` call, forwards emitted 64-byte [`PassSummary`] headers to
/// `barriers::graph` for RenderGraph cross-segment tracking (`NS3-3.1`/`NS3-3.2`),
/// and accumulates Stage 0 counters in one atomic pass.
#[inline]
pub(crate) fn finish_submission() -> usize {
    let cur_frame = crate::frame::current();
    if cur_frame != 0 {
        let prev = STATS_LAST_FRAME.load(Ordering::Relaxed);
        if cur_frame > prev
            && STATS_LAST_FRAME
                .compare_exchange(prev, cur_frame, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            STATS_FRAMES_OBSERVED.fetch_add(1, Ordering::Relaxed);
        }
    }
    SUBMIT_PLANNER
        .try_with(|cell| {
            let mut plan = cell.borrow_mut();
            let _ = plan.flush();
            let summary_count = plan.summaries.len();
            if summary_count > 0 {
                crate::barriers::graph::note_direct_recorder_summaries(&plan.summaries);
                STATS_PASS_SUMMARIES_FED_RG.fetch_add(summary_count as u64, Ordering::Relaxed);
            }
            let closes = std::mem::take(&mut plan.physical_closes);
            let absorbed = std::mem::take(&mut plan.logical_absorbed);
            let rebinds = std::mem::take(&mut plan.desc_rebinds_after_split);
            let baphomet_suppressed = std::mem::take(&mut plan.baphomet_rotations_absorbed)
                .saturating_add(std::mem::take(&mut plan.baphomet_labels_absorbed));
            debug_assert_eq!(plan.sync_all_barriers_emitted, 0);
            if closes > 0 {
                STATS_PHYSICAL_CLOSES.fetch_add(closes, Ordering::Relaxed);
            }
            if absorbed > 0 {
                STATS_LOGICAL_ABSORBED.fetch_add(absorbed, Ordering::Relaxed);
            }
            if summary_count > 0 {
                STATS_PASS_SUMMARIES.fetch_add(summary_count as u64, Ordering::Relaxed);
            }
            if baphomet_suppressed > 0 {
                STATS_BAPHOMET_SUPPRESSED.fetch_add(baphomet_suppressed, Ordering::Relaxed);
            }
            if rebinds > 0 {
                STATS_DESC_REBINDS.fetch_add(rebinds, Ordering::Relaxed);
            }
            summary_count
        })
        .unwrap_or(0)
}

/// Pure test/inspection helper returning a copy of the latest submission's
/// 64-byte [`PassSummary`] headers on the current thread.
#[cfg(test)]
pub(crate) fn last_submission_summaries_for_test() -> Vec<larp_d3d12_exec::PassSummary> {
    SUBMIT_PLANNER
        .try_with(|cell| cell.borrow().summaries.clone())
        .unwrap_or_default()
}

#[inline]
pub(crate) fn stats() -> DirectRecorderStats {
    DirectRecorderStats {
        physical_closes: STATS_PHYSICAL_CLOSES.load(Ordering::Relaxed),
        logical_absorbed: STATS_LOGICAL_ABSORBED.load(Ordering::Relaxed),
        pass_summaries: STATS_PASS_SUMMARIES.load(Ordering::Relaxed),
        qi_elided: STATS_QI_ELIDED.load(Ordering::Relaxed),
        baphomet_suppressed: STATS_BAPHOMET_SUPPRESSED.load(Ordering::Relaxed),
        baphomet_loose_splits: STATS_BAPHOMET_LOOSE_SPLITS.load(Ordering::Relaxed),
        baphomet_inline_labels: STATS_BAPHOMET_INLINE_LABELS.load(Ordering::Relaxed),
        desc_rebinds: STATS_DESC_REBINDS.load(Ordering::Relaxed),
        prelude_segments: STATS_PRELUDE_SEGMENTS.load(Ordering::Relaxed),
        pass_summaries_fed_rg: STATS_PASS_SUMMARIES_FED_RG.load(Ordering::Relaxed),
        frames_observed: STATS_FRAMES_OBSERVED.load(Ordering::Relaxed),
    }
}

/// Emits Stage 0 `DirectSegmentedRecorder` counters at most once every 5 seconds.
#[inline]
pub(crate) fn maybe_log_stats() {
    let start = *START_TIME.get_or_init(Instant::now);
    let now_ms = start.elapsed().as_millis() as u64;
    let last = STATS_LAST_LOG_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < LOG_INTERVAL_MS {
        return;
    }
    if STATS_LAST_LOG_MS
        .compare_exchange(last, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let s = stats();
    let pool = SEGMENT_POOL.lock().unwrap_or_else(|e| e.into_inner()).stats();
    let closes_per_frame = if s.frames_observed > 0 {
        s.physical_closes as f64 / s.frames_observed as f64
    } else {
        0.0
    };
    tracing::info!(
        target: "larp_gpu::direct_recorder",
        direct_seg_physical_closes = s.physical_closes,
        direct_seg_closes_per_frame = format_args!("{closes_per_frame:.2}"),
        direct_seg_logical_absorbed = s.logical_absorbed,
        direct_seg_pass_summaries = s.pass_summaries,
        direct_seg_pass_summaries_fed_rg = s.pass_summaries_fed_rg,
        direct_seg_qi_elided = s.qi_elided,
        direct_seg_baphomet_suppressed = s.baphomet_suppressed,
        direct_seg_baphomet_loose = s.baphomet_loose_splits,
        direct_seg_baphomet_labels = s.baphomet_inline_labels,
        direct_seg_desc_rebinds = s.desc_rebinds,
        direct_seg_prelude_segments = s.prelude_segments,
        pool_created = pool.created,
        pool_reused = pool.reused,
        pool_in_flight = pool.in_flight,
        pool_idle = pool.idle_total,
        "direct_recorder: physical_closes={} ({:.2}/f) logical_absorbed={} pass_summaries={} fed_rg={} qi_elided={} baphomet_suppressed={} baphomet_loose={} baphomet_labels={} desc_rebinds={} prelude_segs={}",
        s.physical_closes,
        closes_per_frame,
        s.logical_absorbed,
        s.pass_summaries,
        s.pass_summaries_fed_rg,
        s.qi_elided,
        s.baphomet_suppressed,
        s.baphomet_loose_splits,
        s.baphomet_inline_labels,
        s.desc_rebinds,
        s.prelude_segments,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_kind_mapping_preserves_swapped_copy_and_compute_indices() {
        assert_eq!(queue_kind_for_alloc(crate::allocators::DIRECT), SegmentQueueKind::Direct);
        assert_eq!(queue_kind_for_alloc(crate::allocators::COPY), SegmentQueueKind::Copy);
        assert_eq!(queue_kind_for_alloc(crate::allocators::COMPUTE), SegmentQueueKind::Compute);
    }

    #[test]
    fn submission_sidecar_absorbs_logical_lists_and_baphomet_inline() {
        let before = stats();
        begin_submission();
        for i in 0..10u32 {
            note_logical_list(&SegmentBoundaryInput {
                queue_kind: SegmentQueueKind::Direct,
                draws: 3,
                barriers: 1,
                baphomet_loose_rotation: i % 3 == 0,
                baphomet_unawaited_label: i == 4,
                raw_ends_at_write: i == 4,
                first_layout_hash: 0x1111,
                final_layout_hash: 0x2222,
                view_heap_ptr: 0xABCD_0000,
                ..Default::default()
            });
        }
        let emitted = finish_submission();
        assert_eq!(emitted, 1);
        let summaries = last_submission_summaries_for_test();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].logical_lists, 10);
        assert_eq!(summaries[0].draw_count, 30);
        assert_eq!(summaries[0].baphomet_absorbed, 5);
        assert_eq!(core::mem::size_of_val(&summaries[0]), 64);

        let after = stats();
        assert!(after.physical_closes >= before.physical_closes + 1);
        assert!(after.logical_absorbed >= before.logical_absorbed + 10);
        assert!(after.pass_summaries >= before.pass_summaries + 1);
        assert!(after.pass_summaries_fed_rg >= before.pass_summaries_fed_rg + 1);
    }

    #[test]
    fn baphomet_c_abi_persists_and_clears_per_list_flags() {
        let list_id = 0xB4F0_0001u64;
        baphomet_flags_remove(list_id);
        let before = stats();
        larp_baphomet_set_loose_split(true);
        larp_baphomet_mark_unawaited_label_word();
        assert!(has_pending_baphomet_tls());
        seal_baphomet_flags(list_id);
        assert!(!has_pending_baphomet_tls());
        assert!(is_list_baphomet_loose(list_id));
        assert!(is_list_baphomet_unawaited(list_id));
        assert_eq!(baphomet_flags_for(list_id), (true, true));
        baphomet_flags_remove(list_id);
        assert!(!is_list_baphomet_loose(list_id));
        assert!(!is_list_baphomet_unawaited(list_id));
        assert_eq!(baphomet_flags_for(list_id), (false, false));
        let after = stats();
        assert!(after.baphomet_loose_splits >= before.baphomet_loose_splits + 1);
        assert!(after.baphomet_inline_labels >= before.baphomet_inline_labels + 1);
    }

    #[test]
    fn take_unawaited_label_word_isolates_label_from_loose_flag() {
        let list_id = 0xB4F0_0002u64;
        baphomet_flags_remove(list_id);
        larp_baphomet_set_loose_split(true);
        larp_baphomet_mark_unawaited_label_word();
        assert!(take_unawaited_label_word());
        assert!(!take_unawaited_label_word(), "label bit must be consumed once");
        assert!(has_pending_baphomet_tls(), "loose bit must remain intact");
        seal_baphomet_flags(list_id);
        assert!(is_list_baphomet_loose(list_id));
        assert!(!is_list_baphomet_unawaited(list_id));
        baphomet_flags_remove(list_id);
    }

    #[test]
    fn lock_free_baphomet_table_handles_zero_id_bounded_eviction_and_concurrency() {
        // ID 0 works cleanly because non-zero bits distinguish it from empty `0`.
        baphomet_flags_remove(0);
        baphomet_flags_insert(0, BAPH_BIT_LOOSE_SPLIT);
        assert!(is_list_baphomet_loose(0));
        assert!(!is_list_baphomet_unawaited(0));
        baphomet_flags_insert(0, BAPH_BIT_UNAWAITED_LABEL);
        assert!(is_list_baphomet_loose(0));
        assert!(is_list_baphomet_unawaited(0));
        baphomet_flags_remove(0);
        assert!(!is_list_baphomet_loose(0));
        assert!(!is_list_baphomet_unawaited(0));

        // Bounded eviction: inserting > BAPHOMET_TABLE_LEN IDs never panics or leaks.
        let base_id = 0x5500_0000u64;
        for id in base_id..base_id + (BAPHOMET_TABLE_LEN as u64 + 64) {
            baphomet_flags_insert(id, BAPH_BIT_LOOSE_SPLIT);
        }
        assert!(is_list_baphomet_loose(base_id + BAPHOMET_TABLE_LEN as u64 + 63));
        for id in base_id..base_id + (BAPHOMET_TABLE_LEN as u64 + 64) {
            baphomet_flags_remove(id);
        }

        // Concurrent per-thread insert/read/remove across disjoint ID ranges.
        std::thread::scope(|s| {
            for tid in 0..4u64 {
                s.spawn(move || {
                    let start = 0x7700_0000u64 + tid * 1000;
                    for id in start..start + 500 {
                        baphomet_flags_insert(id, BAPH_BIT_LOOSE_SPLIT);
                        baphomet_flags_insert(id, BAPH_BIT_UNAWAITED_LABEL);
                        assert!(is_list_baphomet_loose(id));
                        assert!(is_list_baphomet_unawaited(id));
                        baphomet_flags_remove(id);
                        assert!(!is_list_baphomet_loose(id));
                        assert!(!is_list_baphomet_unawaited(id));
                    }
                });
            }
        });
    }

    #[test]
    fn baphomet_flags_for_matches_individual_getters_in_single_scan() {
        let id = 0xB4F0_00F0u64;
        baphomet_flags_remove(id);
        assert_eq!(baphomet_flags_for(id), (false, false));
        baphomet_flags_insert(id, BAPH_BIT_UNAWAITED_LABEL);
        assert_eq!(baphomet_flags_for(id), (true, false));
        assert_eq!(
            baphomet_flags_for(id),
            (is_list_baphomet_unawaited(id), is_list_baphomet_loose(id))
        );
        baphomet_flags_remove(id);
        baphomet_flags_insert(id, BAPH_BIT_LOOSE_SPLIT);
        assert_eq!(baphomet_flags_for(id), (false, true));
        baphomet_flags_insert(id, BAPH_BIT_UNAWAITED_LABEL);
        assert_eq!(baphomet_flags_for(id), (true, true));
        baphomet_flags_remove(id);
        assert_eq!(baphomet_flags_for(id), (false, false));
    }
}
