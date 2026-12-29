//! `NS3-3.1` `DirectSegmentedRecorder` Host Bridge (`Redesign 1A` / `FN2-GFX.1` V3).
//!
//! Bridges `larp_d3d12_exec::SegmentPool` and 64-byte cache-line-aligned
//! [`PassSummary`] headers into `Host::submit`, `finish_parallel_preludes`, and
//! `Host::bury`:
//! - Default-ON with 1-release burn-in kill-switch `LARP_DIRECT_SEG_RECORDER=0`
//!   (reusing `larp_d3d12_exec::cadence::parse_default_on`).
//! - Uses pooled `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)` segments
//!   with cached `CommandList2/4/6/7/10` interfaces (`W20C-4`: 0 per-draw `QI`).
//! - Reports real physical D3D12 `Close()` counts (`real_physical_closes` =
//!   `real_title_closes + prelude_segments`), separate from planner-only
//!   `planner_physical_closes`, plus real `cont_absorbed` and exact
//!   `cont_breaks_*` / `cont_would_absorb` Stage 0 diagnostics for open-`HostList`
//!   continuation feasibility.
//! - Tombstone (R3-Lists Bucket-4 delete): `BAPHOMET_PROGRESS` relay/TLS/table
//!   removed after `baphomet_suppressed = 0` across >1.5M labels.

use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

use larp_d3d12_exec::cadence::parse_default_on;
use larp_d3d12_exec::{
    BatchSplitReason, DEFAULT_MAX_IDLE_SEGMENTS_PER_KIND, DEFAULT_MAX_LOGICAL_PER_SEGMENT,
    PooledSegment, SegmentBoundaryInput, SegmentPlanState, SegmentPool, SegmentQueueKind,
};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandList, ID3D12Device, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7,
    ID3D12GraphicsCommandList10,
};

const LOG_INTERVAL_MS: u64 = 5_000;

/// Maximum consecutive logical `DIRECT` lists allowed in one physical continuation.
pub(crate) const MAX_CONT_LOGICAL: u32 = 24;
/// Blackwell TDR safety budget for draws accumulated in one physical continuation.
pub(crate) const MAX_CONT_DRAWS: u32 = 4096;

/// Kill-switch cache: `0` = uninitialized, `1` = disabled (`=0`), `2` = enabled (default).
static DIRECT_SEG_CACHE: AtomicU8 = AtomicU8::new(0);

// Stage 0 lock-free telemetry counters.
static STATS_REAL_TITLE_CLOSES: AtomicU64 = AtomicU64::new(0);
static STATS_PLANNER_CLOSES: AtomicU64 = AtomicU64::new(0);
static STATS_LOGICAL_ABSORBED: AtomicU64 = AtomicU64::new(0);
static STATS_PASS_SUMMARIES: AtomicU64 = AtomicU64::new(0);
static STATS_QI_ELIDED: AtomicU64 = AtomicU64::new(0);
static STATS_DESC_REBINDS: AtomicU64 = AtomicU64::new(0);
static STATS_PRELUDE_SEGMENTS: AtomicU64 = AtomicU64::new(0);
static STATS_PRELUDE_NOOPS_SKIPPED: AtomicU64 = AtomicU64::new(0);
static STATS_PRELUDE_COALESCED: AtomicU64 = AtomicU64::new(0);
static STATS_TAIL_PREBATCH: AtomicU64 = AtomicU64::new(0);
static STATS_TRAILING_SIGNALS: AtomicU64 = AtomicU64::new(0);
/// Stage 0 prelude item breakdown: `[sync, fills, fed, read_bridges, title_barriers, virt_se, mdei]`.
static STATS_PRELUDE_KINDS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static STATS_PASS_SUMMARIES_FED_RG: AtomicU64 = AtomicU64::new(0);
static STATS_FRAMES_OBSERVED: AtomicU64 = AtomicU64::new(0);
static STATS_CONT_ABSORBED: AtomicU64 = AtomicU64::new(0);
static STATS_CONT_WOULD_ABSORB: AtomicU64 = AtomicU64::new(0);
static STATS_CONT_BREAKS: [AtomicU64; ContBreakReason::COUNT] =
    [const { AtomicU64::new(0) }; ContBreakReason::COUNT];
static STATS_LAST_FRAME: AtomicU64 = AtomicU64::new(0);
static STATS_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

static START_TIME: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
static SEGMENT_POOL: Mutex<SegmentPool> =
    Mutex::new(SegmentPool::new(DEFAULT_MAX_IDLE_SEGMENTS_PER_KIND));

thread_local! {
    /// Reusable per-submit-thread planner + flat `Vec<PassSummary>` sidecar
    /// (`~60` headers = `3,840 B`, `< 16 KiB` per frame, zero per-list heap allocs).
    static SUBMIT_PLANNER: RefCell<SegmentPlanState> =
        RefCell::new(SegmentPlanState::new(DEFAULT_MAX_LOGICAL_PER_SEGMENT));
    /// Reusable per-submit-thread scratch buffers for `record_prelude_segments_batch`
    /// (`2..=5` inline preludes per submission; zero heap allocations after warm-up).
    static BATCH_PRELUDE_SCRATCH: RefCell<BatchPreludeScratch> =
        const { RefCell::new(BatchPreludeScratch::new()) };
}

struct BatchPreludeScratch {
    acquired: Vec<windows::core::Result<PooledSegment>>,
    closed: Vec<PooledSegment>,
    outcomes: Vec<(usize, windows::core::Result<ID3D12CommandList>)>,
}

impl BatchPreludeScratch {
    const fn new() -> Self {
        Self {
            acquired: Vec::new(),
            closed: Vec::new(),
            outcomes: Vec::new(),
        }
    }

    /// Retires all closed segments behind `submission` under one `SEGMENT_POOL` lock
    /// and accumulates matching Stage 0 counters once.
    fn retire_closed(&mut self, submission: u64) {
        if self.closed.is_empty() {
            return;
        }
        let ok_count = self.closed.len() as u64;
        let mut logical_total = 0u64;
        {
            let mut pool = SEGMENT_POOL.lock().unwrap_or_else(|e| e.into_inner());
            for seg in self.closed.drain(..) {
                logical_total += u64::from(seg.summary.logical_lists);
                pool.retire_closed(seg, submission);
            }
        }
        STATS_PLANNER_CLOSES.fetch_add(ok_count, Ordering::Relaxed);
        STATS_LOGICAL_ABSORBED.fetch_add(logical_total, Ordering::Relaxed);
        STATS_PASS_SUMMARIES.fetch_add(ok_count, Ordering::Relaxed);
        STATS_PRELUDE_SEGMENTS.fetch_add(ok_count, Ordering::Relaxed);
    }
}

struct BatchPreludeGuard {
    scratch: BatchPreludeScratch,
    submission: u64,
}

impl Drop for BatchPreludeGuard {
    fn drop(&mut self) {
        // Drop any unclosed `Open` segments first (never return them to the pool).
        self.scratch.acquired.clear();
        // Retire any already-`Closed` segments even on unwind so none leak or lose stats.
        self.scratch.retire_closed(self.submission);
        self.scratch.outcomes.clear();
        let taken = BatchPreludeScratch {
            acquired: std::mem::take(&mut self.scratch.acquired),
            closed: std::mem::take(&mut self.scratch.closed),
            outcomes: std::mem::take(&mut self.scratch.outcomes),
        };
        let _ = BATCH_PRELUDE_SCRATCH.try_with(|c| {
            if let Ok(mut slot) = c.try_borrow_mut() {
                *slot = taken;
            }
        });
    }
}

/// Hard break reasons for same-thread physical open-`HostList` continuation.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContBreakReason {
    Disabled = 0,
    NonDirect = 1,
    WaitsOrWrite = 2,
    RtHudless = 3,
    AuxWork = 4,
    QueriesCardzones = 5,
    HeapChange = 6,
    CrossThread = 7,
    Cap = 8,
}

impl ContBreakReason {
    pub(crate) const COUNT: usize = 9;
}

/// Active continuation window tracked during `Host::submit` eligibility analysis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ContSlot {
    pub(crate) record_tid: u32,
    pub(crate) view_heap_ptr: usize,
    pub(crate) logical_len: u32,
    pub(crate) draw_count: u32,
}

/// Per-list inputs evaluated against [`ContSlot`] in `Host::submit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ContInput {
    pub(crate) enabled: bool,
    pub(crate) queue_kind: SegmentQueueKind,
    pub(crate) record_tid: u32,
    pub(crate) has_gpu_work: bool,
    pub(crate) has_wait_or_write: bool,
    pub(crate) has_rt_or_hudless: bool,
    pub(crate) has_aux_work: bool,
    pub(crate) has_queries_or_cardzones: bool,
    pub(crate) view_heap_ptr: usize,
    pub(crate) draws: u32,
}

/// Pure eligibility verdict for a `Host::submit` continuation step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContDecision {
    First(ContSlot),
    Continue(ContSlot),
    Break {
        reason: ContBreakReason,
        next: Option<ContSlot>,
    },
}

/// Pure check for whether a graphics list still carries un-hoisted
/// prelude/bridge work when evaluated for same-thread continuation:
/// - `has_remaining_card_fills`: `has_card_fills` still set after `prelude_fills` drained it.
/// - `has_mdei_pre && !mdei_already_hoisted`: un-hoisted MDEI gather (lists with
///   `i < mdei_hoisted_through` were already hoisted into an earlier standalone prelude).
/// - `has_read_bridges && !standalone_prelude`: non-empty depth-read bridges that were not
///   already emitted onto a standalone prelude ahead of this list.
/// - `has_writes && raw_ends_at_write`: ignore deferred CPU-only writes when the list does
///   not end at a bottom-of-pipe fence-value write.
#[inline]
pub(crate) const fn has_unhoisted_aux_work(
    has_remaining_card_fills: bool,
    has_mdei_pre: bool,
    mdei_already_hoisted: bool,
    has_read_bridges: bool,
    standalone_prelude: bool,
    has_writes: bool,
    raw_ends_at_write: bool,
) -> bool {
    has_remaining_card_fills
        || (has_mdei_pre && !mdei_already_hoisted)
        || (has_read_bridges && !standalone_prelude)
        || (has_writes && raw_ends_at_write)
}

/// Evaluates whether `input` could physically continue onto the same open
/// `ID3D12GraphicsCommandList` as `prev` without violating D3D12, AMD `f02`,
/// Blackwell TDR, cross-queue wait, or thread-ordering invariants.
#[inline]
pub(crate) fn classify_cont_step(prev: Option<ContSlot>, input: &ContInput) -> ContDecision {
    if !input.enabled {
        return ContDecision::Break {
            reason: ContBreakReason::Disabled,
            next: None,
        };
    }
    if input.queue_kind != SegmentQueueKind::Direct {
        return ContDecision::Break {
            reason: ContBreakReason::NonDirect,
            next: None,
        };
    }
    if input.has_wait_or_write || !input.has_gpu_work {
        return ContDecision::Break {
            reason: ContBreakReason::WaitsOrWrite,
            next: None,
        };
    }
    if input.has_rt_or_hudless {
        return ContDecision::Break {
            reason: ContBreakReason::RtHudless,
            next: None,
        };
    }
    if input.has_aux_work {
        return ContDecision::Break {
            reason: ContBreakReason::AuxWork,
            next: None,
        };
    }
    if input.has_queries_or_cardzones {
        return ContDecision::Break {
            reason: ContBreakReason::QueriesCardzones,
            next: None,
        };
    }
    if input.view_heap_ptr == 0 {
        return ContDecision::Break {
            reason: ContBreakReason::HeapChange,
            next: None,
        };
    }
    let fresh = ContSlot {
        record_tid: input.record_tid,
        view_heap_ptr: input.view_heap_ptr,
        logical_len: 1,
        draw_count: input.draws,
    };
    let Some(p) = prev else {
        return ContDecision::First(fresh);
    };
    if p.record_tid == 0 || input.record_tid == 0 || p.record_tid != input.record_tid {
        return ContDecision::Break {
            reason: ContBreakReason::CrossThread,
            next: Some(fresh),
        };
    }
    if p.view_heap_ptr != 0 && input.view_heap_ptr != p.view_heap_ptr {
        return ContDecision::Break {
            reason: ContBreakReason::HeapChange,
            next: Some(fresh),
        };
    }
    if p.logical_len >= MAX_CONT_LOGICAL
        || p.draw_count.saturating_add(input.draws) > MAX_CONT_DRAWS
    {
        return ContDecision::Break {
            reason: ContBreakReason::Cap,
            next: Some(fresh),
        };
    }
    ContDecision::Continue(ContSlot {
        record_tid: p.record_tid,
        view_heap_ptr: input.view_heap_ptr,
        logical_len: p.logical_len.saturating_add(1),
        draw_count: p.draw_count.saturating_add(input.draws),
    })
}

/// Applies `classify_cont_step` and records real Stage 0 diagnostic counters
/// (`cont_would_absorb` is strictly distinct from actual `cont_absorbed`).
#[inline]
pub(crate) fn observe_cont_step(prev: &mut Option<ContSlot>, input: &ContInput) {
    match classify_cont_step(*prev, input) {
        ContDecision::First(next) => *prev = Some(next),
        ContDecision::Continue(next) => {
            *prev = Some(next);
            STATS_CONT_WOULD_ABSORB.fetch_add(1, Ordering::Relaxed);
        }
        ContDecision::Break { reason, next } => {
            record_cont_break(reason);
            *prev = next;
        }
    }
}

/// Snapshot of lock-free Stage 0 [`direct_recorder`] counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DirectRecorderStats {
    /// Actual `ID3D12GraphicsCommandList::Close()` calls on title `HostList`s.
    pub(crate) real_title_closes: u64,
    /// Actual `ID3D12GraphicsCommandList::Close()` calls (`real_title_closes + prelude_segments`).
    pub(crate) real_physical_closes: u64,
    /// Simulated `SegmentPlanState` closes (planner-only; not real D3D12 closes).
    pub(crate) planner_physical_closes: u64,
    pub(crate) logical_absorbed: u64,
    pub(crate) pass_summaries: u64,
    pub(crate) qi_elided: u64,
    pub(crate) desc_rebinds: u64,
    pub(crate) prelude_segments: u64,
    pub(crate) prelude_noops_skipped: u64,
    pub(crate) prelude_coalesced: u64,
    pub(crate) tail_prebatch: u64,
    pub(crate) trailing_signals: u64,
    pub(crate) prelude_kinds: [u64; 7],
    pub(crate) pass_summaries_fed_rg: u64,
    pub(crate) frames_observed: u64,
    /// Actual physical continuations absorbed (0 while `Host::submit` receives
    /// already-closed `HostList`s from `list.rs`; open-list handoff is required to absorb them).
    pub(crate) cont_absorbed: u64,
    /// Adjacent clean same-thread `DIRECT` pairs observed in `Host::submit` (ceiling estimate).
    pub(crate) cont_would_absorb: u64,
    pub(crate) cont_breaks: [u64; ContBreakReason::COUNT],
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
pub(crate) fn record_real_title_close() {
    STATS_REAL_TITLE_CLOSES.fetch_add(1, Ordering::Relaxed);
}

/// Records real physical `ID3D12GraphicsCommandList::Close()` calls for
/// non-`SegmentPool` prelude lists (such as the `pending.len() >= 6` parallel
/// prelude path), keeping `real_physical_closes = real_title_closes + prelude_segments`.
#[inline(always)]
pub(crate) fn record_prelude_segments(count: u64) {
    if count > 0 {
        STATS_PRELUDE_SEGMENTS.fetch_add(count, Ordering::Relaxed);
    }
}

/// Records prelude slots skipped before opening/closing a D3D12 command list
/// because every item was empty or a pure-RAR no-op under `LARP_BARRIER_GRAPH`.
#[inline(always)]
pub(crate) fn record_prelude_noop_skipped(count: u64) {
    if count > 0 {
        STATS_PRELUDE_NOOPS_SKIPPED.fetch_add(count, Ordering::Relaxed);
    }
}

/// Records eliminated prelude command lists (adjacent or trailing prelude merges).
#[inline(always)]
pub(crate) fn record_prelude_coalesced(count: u64) {
    if count > 0 {
        STATS_PRELUDE_COALESCED.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline(always)]
pub(crate) fn record_tail_prebatch(count: u64) {
    if count > 0 {
        STATS_TAIL_PREBATCH.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline(always)]
pub(crate) fn record_trailing_signals(count: u64) {
    if count > 0 {
        STATS_TRAILING_SIGNALS.fetch_add(count, Ordering::Relaxed);
    }
}

/// Accumulates per-submission prelude item counts (`[sync, fills, fed, rb, tb, vse, mdei]`).
#[inline(always)]
pub(crate) fn record_prelude_kinds(counts: &[u64; 7]) {
    for (slot, &delta) in STATS_PRELUDE_KINDS.iter().zip(counts.iter()) {
        if delta > 0 {
            slot.fetch_add(delta, Ordering::Relaxed);
        }
    }
}

#[inline(always)]
pub(crate) fn record_cont_break(reason: ContBreakReason) {
    STATS_CONT_BREAKS[reason as usize].fetch_add(1, Ordering::Relaxed);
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
    STATS_PLANNER_CLOSES.fetch_add(1, Ordering::Relaxed);
    STATS_LOGICAL_ABSORBED.fetch_add(u64::from(summary.logical_lists), Ordering::Relaxed);
    STATS_PASS_SUMMARIES.fetch_add(1, Ordering::Relaxed);
    STATS_PRELUDE_SEGMENTS.fetch_add(1, Ordering::Relaxed);
    Ok(cmd)
}

/// Acquires `count` pooled open segments under one `SEGMENT_POOL` lock, records
/// and closes each segment off-lock in strict index order `0..count`, retires
/// all successfully closed segments under one `SEGMENT_POOL` lock (with a
/// `Drop` guard ensuring unclosed segments are dropped and closed segments are
/// retired even on unwind), and then delivers each per-index result via `finish`.
pub(crate) fn record_prelude_segments_batch(
    device: &ID3D12Device,
    alloc_kind: usize,
    submission: u64,
    count: usize,
    logical_lists: u32,
    mut record: impl FnMut(
        usize,
        &ID3D12GraphicsCommandList,
        &ID3D12GraphicsCommandList7,
        Option<&ID3D12GraphicsCommandList10>,
    ),
    mut finish: impl FnMut(usize, windows::core::Result<ID3D12CommandList>),
) {
    if count == 0 {
        return;
    }
    let queue_kind = queue_kind_for_alloc(alloc_kind);
    let scratch = BATCH_PRELUDE_SCRATCH
        .try_with(|c| {
            c.try_borrow_mut()
                .map(|mut s| std::mem::replace(&mut *s, BatchPreludeScratch::new()))
                .unwrap_or_else(|_| BatchPreludeScratch::new())
        })
        .unwrap_or_else(|_| BatchPreludeScratch::new());
    let mut guard = BatchPreludeGuard { scratch, submission };
    let s = &mut guard.scratch;
    s.acquired.clear();
    s.closed.clear();
    s.outcomes.clear();
    s.acquired.reserve(count);
    s.closed.reserve(count);
    s.outcomes.reserve(count);

    let mut acquired_ok = 0u64;
    let total_reused_qi = {
        let mut pool = SEGMENT_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let before_qi = pool.stats().qi_elided;
        for _ in 0..count {
            let res = pool.acquire_open(device, queue_kind);
            if res.is_ok() {
                acquired_ok += 1;
            }
            s.acquired.push(res);
        }
        pool.stats().qi_elided.saturating_sub(before_qi)
    };
    if acquired_ok > 0 {
        // Cached `list7` + `list10` eliminate 2 additional per-prelude `cast()` calls.
        STATS_QI_ELIDED.fetch_add(
            total_reused_qi.saturating_add(acquired_ok.saturating_mul(2)),
            Ordering::Relaxed,
        );
    }

    let logical = logical_lists.max(1);
    for (idx, seg_res) in s.acquired.drain(..).enumerate() {
        match seg_res {
            Ok(mut seg) => {
                record(idx, &seg.list, &seg.list7, seg.cached_list10());
                seg.summary.logical_lists = logical;
                seg.summary.split_reason = BatchSplitReason::EndOfFrame as u8;
                // Close before retiring so a failed `Close()` never puts an unclosed
                // segment into the retirement queue or idle pool.
                match seg.close_into() {
                    Ok(cmd) => {
                        s.closed.push(seg);
                        s.outcomes.push((idx, Ok(cmd)));
                    }
                    Err(e) => {
                        // `seg` is unclosed; drop it without retiring.
                        s.outcomes.push((idx, Err(e)));
                    }
                }
            }
            Err(e) => s.outcomes.push((idx, Err(e))),
        }
    }

    s.retire_closed(submission);
    for (idx, res) in s.outcomes.drain(..) {
        finish(idx, res);
    }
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
/// [`SegmentPlanState`] sidecar with zero `SYNC_ALL` barriers.
#[inline]
pub(crate) fn note_logical_list(input: &SegmentBoundaryInput) {
    let _ = SUBMIT_PLANNER.try_with(|cell| {
        let _ = cell.borrow_mut().step(input);
    });
}

/// Flushes the calling submit thread's [`PassSummary`] sidecar at the end of a
/// `Host::submit` call, forwards emitted 64-byte [`PassSummary`] headers to
/// `barriers::graph` for RenderGraph cross-segment tracking (`NS3-3.1`/`NS3-3.2`),
/// and accumulates planner counters.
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
            let _ = std::mem::take(&mut plan.baphomet_rotations_absorbed);
            let _ = std::mem::take(&mut plan.baphomet_labels_absorbed);
            debug_assert_eq!(plan.sync_all_barriers_emitted, 0);
            if closes > 0 {
                STATS_PLANNER_CLOSES.fetch_add(closes, Ordering::Relaxed);
            }
            if absorbed > 0 {
                STATS_LOGICAL_ABSORBED.fetch_add(absorbed, Ordering::Relaxed);
            }
            if summary_count > 0 {
                STATS_PASS_SUMMARIES.fetch_add(summary_count as u64, Ordering::Relaxed);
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
    let real_title_closes = STATS_REAL_TITLE_CLOSES.load(Ordering::Relaxed);
    let prelude_segments = STATS_PRELUDE_SEGMENTS.load(Ordering::Relaxed);
    let mut cont_breaks = [0u64; ContBreakReason::COUNT];
    for (i, slot) in STATS_CONT_BREAKS.iter().enumerate() {
        cont_breaks[i] = slot.load(Ordering::Relaxed);
    }
    let mut prelude_kinds = [0u64; 7];
    for (i, slot) in STATS_PRELUDE_KINDS.iter().enumerate() {
        prelude_kinds[i] = slot.load(Ordering::Relaxed);
    }
    DirectRecorderStats {
        real_title_closes,
        real_physical_closes: real_title_closes.saturating_add(prelude_segments),
        planner_physical_closes: STATS_PLANNER_CLOSES.load(Ordering::Relaxed),
        logical_absorbed: STATS_LOGICAL_ABSORBED.load(Ordering::Relaxed),
        pass_summaries: STATS_PASS_SUMMARIES.load(Ordering::Relaxed),
        qi_elided: STATS_QI_ELIDED.load(Ordering::Relaxed),
        desc_rebinds: STATS_DESC_REBINDS.load(Ordering::Relaxed),
        prelude_segments,
        prelude_noops_skipped: STATS_PRELUDE_NOOPS_SKIPPED.load(Ordering::Relaxed),
        prelude_coalesced: STATS_PRELUDE_COALESCED.load(Ordering::Relaxed),
        tail_prebatch: STATS_TAIL_PREBATCH.load(Ordering::Relaxed),
        trailing_signals: STATS_TRAILING_SIGNALS.load(Ordering::Relaxed),
        prelude_kinds,
        pass_summaries_fed_rg: STATS_PASS_SUMMARIES_FED_RG.load(Ordering::Relaxed),
        frames_observed: STATS_FRAMES_OBSERVED.load(Ordering::Relaxed),
        cont_absorbed: STATS_CONT_ABSORBED.load(Ordering::Relaxed),
        cont_would_absorb: STATS_CONT_WOULD_ABSORB.load(Ordering::Relaxed),
        cont_breaks,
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
    let real_closes_per_frame = if s.frames_observed > 0 {
        s.real_physical_closes as f64 / s.frames_observed as f64
    } else {
        0.0
    };
    let planner_closes_per_frame = if s.frames_observed > 0 {
        s.planner_physical_closes as f64 / s.frames_observed as f64
    } else {
        0.0
    };
    let b = s.cont_breaks;
    tracing::info!(
        target: "larp_gpu::direct_recorder",
        real_physical_closes = s.real_physical_closes,
        real_title_closes = s.real_title_closes,
        real_closes_per_frame = format_args!("{real_closes_per_frame:.2}"),
        planner_physical_closes = s.planner_physical_closes,
        planner_closes_per_frame = format_args!("{planner_closes_per_frame:.2}"),
        cont_absorbed = s.cont_absorbed,
        cont_would_absorb = s.cont_would_absorb,
        cont_breaks_disabled = b[ContBreakReason::Disabled as usize],
        cont_breaks_non_direct = b[ContBreakReason::NonDirect as usize],
        cont_breaks_waits_write = b[ContBreakReason::WaitsOrWrite as usize],
        cont_breaks_rt_hudless = b[ContBreakReason::RtHudless as usize],
        cont_breaks_aux_work = b[ContBreakReason::AuxWork as usize],
        cont_breaks_queries_cardzones = b[ContBreakReason::QueriesCardzones as usize],
        cont_breaks_heap_change = b[ContBreakReason::HeapChange as usize],
        cont_breaks_cross_thread = b[ContBreakReason::CrossThread as usize],
        cont_breaks_cap = b[ContBreakReason::Cap as usize],
        direct_seg_logical_absorbed = s.logical_absorbed,
        direct_seg_pass_summaries = s.pass_summaries,
        direct_seg_pass_summaries_fed_rg = s.pass_summaries_fed_rg,
        direct_seg_qi_elided = s.qi_elided,
        direct_seg_desc_rebinds = s.desc_rebinds,
        direct_seg_prelude_segments = s.prelude_segments,
        direct_seg_prelude_noops_skipped = s.prelude_noops_skipped,
        prelude_coalesced = s.prelude_coalesced,
        tail_prebatch = s.tail_prebatch,
        trailing_signals = s.trailing_signals,
        prelude_kind_sync = s.prelude_kinds[0],
        prelude_kind_fills = s.prelude_kinds[1],
        prelude_kind_fed = s.prelude_kinds[2],
        prelude_kind_rb = s.prelude_kinds[3],
        prelude_kind_tb = s.prelude_kinds[4],
        prelude_kind_vse = s.prelude_kinds[5],
        prelude_kind_mdei = s.prelude_kinds[6],
        pool_created = pool.created,
        pool_reused = pool.reused,
        pool_in_flight = pool.in_flight,
        pool_idle = pool.idle_total,
        "direct_recorder: real_physical_closes={} ({:.2}/f: title={} prelude={}) prelude_noop_skipped={} prelude_coalesced={} tail_prebatch={} trailing_sig={} prelude_kinds=[sync={},fills={},fed={},rb={},tb={},vse={},mdei={}] planner_closes={} ({:.2}/f) cont_absorbed={} cont_would_absorb={} breaks=[dis={},nd={},ww={},rt={},aux={},qc={},heap={},xthr={},cap={}] logical_absorbed={} pass_summaries={} fed_rg={} qi_elided={} desc_rebinds={}",
        s.real_physical_closes,
        real_closes_per_frame,
        s.real_title_closes,
        s.prelude_segments,
        s.prelude_noops_skipped,
        s.prelude_coalesced,
        s.tail_prebatch,
        s.trailing_signals,
        s.prelude_kinds[0],
        s.prelude_kinds[1],
        s.prelude_kinds[2],
        s.prelude_kinds[3],
        s.prelude_kinds[4],
        s.prelude_kinds[5],
        s.prelude_kinds[6],
        s.planner_physical_closes,
        planner_closes_per_frame,
        s.cont_absorbed,
        s.cont_would_absorb,
        b[ContBreakReason::Disabled as usize],
        b[ContBreakReason::NonDirect as usize],
        b[ContBreakReason::WaitsOrWrite as usize],
        b[ContBreakReason::RtHudless as usize],
        b[ContBreakReason::AuxWork as usize],
        b[ContBreakReason::QueriesCardzones as usize],
        b[ContBreakReason::HeapChange as usize],
        b[ContBreakReason::CrossThread as usize],
        b[ContBreakReason::Cap as usize],
        s.logical_absorbed,
        s.pass_summaries,
        s.pass_summaries_fed_rg,
        s.qi_elided,
        s.desc_rebinds,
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
    fn finish_submission_emits_pass_summary_and_updates_counters() {
        let before = stats();
        begin_submission();
        for _ in 0..10u32 {
            note_logical_list(&SegmentBoundaryInput {
                queue_kind: SegmentQueueKind::Direct,
                draws: 3,
                barriers: 1,
                baphomet_loose_rotation: false,
                baphomet_unawaited_label: false,
                raw_ends_at_write: false,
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
        assert_eq!(core::mem::size_of_val(&summaries[0]), 64);

        let after = stats();
        assert!(after.planner_physical_closes >= before.planner_physical_closes + 1);
        assert!(after.logical_absorbed >= before.logical_absorbed + 10);
        assert!(after.pass_summaries >= before.pass_summaries + 1);
        assert!(after.pass_summaries_fed_rg >= before.pass_summaries_fed_rg + 1);
    }

    #[test]
    fn cont_policy_enforces_all_hard_breaks_and_caps() {
        let base = ContInput {
            enabled: true,
            queue_kind: SegmentQueueKind::Direct,
            record_tid: 42,
            has_gpu_work: true,
            has_wait_or_write: false,
            has_rt_or_hudless: false,
            has_aux_work: false,
            has_queries_or_cardzones: false,
            view_heap_ptr: 0xDEAD_BEE0,
            draws: 100,
        };
        let ContDecision::First(slot) = classify_cont_step(None, &base) else {
            panic!("expected First");
        };
        assert_eq!(slot.logical_len, 1);
        assert_eq!(slot.draw_count, 100);

        let ContDecision::Continue(slot2) = classify_cont_step(Some(slot), &base) else {
            panic!("expected Continue");
        };
        assert_eq!(slot2.logical_len, 2);
        assert_eq!(slot2.draw_count, 200);

        // Hard break matrix.
        let mut c = base;
        c.enabled = false;
        assert_eq!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::Disabled, next: None }
        );
        c = base;
        c.queue_kind = SegmentQueueKind::Compute;
        assert_eq!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::NonDirect, next: None }
        );
        c = base;
        c.has_wait_or_write = true;
        assert_eq!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::WaitsOrWrite, next: None }
        );
        c = base;
        c.has_rt_or_hudless = true;
        assert_eq!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::RtHudless, next: None }
        );
        c = base;
        c.has_aux_work = true;
        assert_eq!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::AuxWork, next: None }
        );
        c = base;
        c.has_queries_or_cardzones = true;
        assert_eq!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::QueriesCardzones, next: None }
        );
        c = base;
        c.view_heap_ptr = 0;
        assert_eq!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::HeapChange, next: None }
        );
        c = base;
        c.view_heap_ptr = 0xCAFE_BAB0;
        assert!(matches!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::HeapChange, next: Some(_) }
        ));
        c = base;
        c.record_tid = 99;
        assert!(matches!(
            classify_cont_step(Some(slot), &c),
            ContDecision::Break { reason: ContBreakReason::CrossThread, next: Some(_) }
        ));

        // Logical cap (`MAX_CONT_LOGICAL = 24`) & draw cap (`MAX_CONT_DRAWS = 4096`).
        let at_logical_cap = ContSlot {
            logical_len: MAX_CONT_LOGICAL,
            ..slot
        };
        assert!(matches!(
            classify_cont_step(Some(at_logical_cap), &base),
            ContDecision::Break { reason: ContBreakReason::Cap, next: Some(_) }
        ));
        let at_draw_cap = ContSlot {
            draw_count: MAX_CONT_DRAWS,
            ..slot
        };
        assert!(matches!(
            classify_cont_step(Some(at_draw_cap), &base),
            ContDecision::Break { reason: ContBreakReason::Cap, next: Some(_) }
        ));
    }

    #[test]
    fn has_unhoisted_aux_work_ignores_cleared_hoisted_empty_and_cpu_writes() {
        // Clean list with no remaining aux work.
        assert!(!has_unhoisted_aux_work(false, false, false, false, false, false, false));
        // Already-hoisted MDEI, emitted read bridges, and CPU-only deferred writes do not break.
        assert!(!has_unhoisted_aux_work(false, true, true, true, true, true, false));
        // Each genuinely un-hoisted aux condition still breaks.
        assert!(has_unhoisted_aux_work(true, false, false, false, false, false, false));
        assert!(has_unhoisted_aux_work(false, true, false, false, false, false, false));
        assert!(has_unhoisted_aux_work(false, false, false, true, false, false, false));
        assert!(has_unhoisted_aux_work(false, false, false, false, false, true, true));
    }

    #[test]
    fn record_prelude_segments_updates_real_physical_closes() {
        let before = stats();
        record_prelude_segments(0);
        record_prelude_segments(7);
        let after = stats();
        assert!(after.prelude_segments >= before.prelude_segments + 7);
        assert_eq!(
            after.real_physical_closes,
            after.real_title_closes.saturating_add(after.prelude_segments)
        );
    }

    #[test]
    fn record_prelude_noop_skipped_does_not_inflate_real_closes() {
        let before = stats();
        record_prelude_noop_skipped(0);
        record_prelude_noop_skipped(5);
        let after = stats();
        assert!(after.prelude_noops_skipped >= before.prelude_noops_skipped + 5);
        assert_eq!(
            after.real_physical_closes,
            after.real_title_closes.saturating_add(after.prelude_segments)
        );
    }

    #[test]
    fn record_prelude_coalesce_and_kind_counters_accumulate() {
        let before = stats();
        record_prelude_coalesced(0);
        record_prelude_coalesced(3);
        record_tail_prebatch(2);
        record_trailing_signals(4);
        record_prelude_kinds(&[1, 2, 0, 5, 7, 0, 1]);
        let after = stats();
        assert!(after.prelude_coalesced >= before.prelude_coalesced + 3);
        assert!(after.tail_prebatch >= before.tail_prebatch + 2);
        assert!(after.trailing_signals >= before.trailing_signals + 4);
        for (i, expected_delta) in [1u64, 2, 0, 5, 7, 0, 1].into_iter().enumerate() {
            assert!(after.prelude_kinds[i] >= before.prelude_kinds[i] + expected_delta);
        }
    }
}
