//! `NS3-3.1` `DirectSegmentedRecorder` Host Bridge (`Redesign 1A` / `FN2-GFX.1` V3).
//!
//! Bridges `larp_d3d12_exec::SegmentPool` and 64-byte cache-line-aligned
//! [`PassSummary`] headers into `Host::submit`, `finish_parallel_preludes`, and
//! `Host::bury`:
//! - Default-ON with 1-release burn-in kill-switch `LARP_DIRECT_SEG_RECORDER=0`
//!   (reusing `larp_d3d12_exec::cadence::parse_default_on`).
//! - Uses pooled `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)` segments
//!   with cached `CommandList2/4/6/7/10` interfaces (`W20C-4`: 0 per-draw `QI`).
//! - Tracks `BAPHOMET_PROGRESS` (`SymbolId::BAPHOMET_PROGRESS`) unawaited
//!   progress-word writes with **0** `SYNC_ALL / ACCESS_COMMON` barriers.
//!   (`BAPHOMET_ROTATE` was removed in R2 because it only fed the planner-only
//!   `C_RG_DIRECT_SUMMARIES_FED` counter while running a 325 B `ymm0..15` thunk
//!   without `vzeroupper`.)
//! - Retires closed physical segments via `SegmentPool::reclaim_all(finished)`
//!   inside `Host::bury`.
//! - When active, replaces the sunsetted `LARP_POD_FRAME_COMPILER` submit-thread
//!   `pod_replay.rs` / `frame_arena.rs` / `frame_compiler.rs` triple-walk path.
//! - Reports real physical D3D12 `Close()` counts (`real_physical_closes` =
//!   `real_title_closes + prelude_segments`), separate from planner-only
//!   `planner_physical_closes`, plus real `cont_absorbed` and exact
//!   `cont_breaks_*` / `cont_would_absorb` Stage 0 diagnostics for open-`HostList`
//!   continuation feasibility.
//! - Houses the lock-free `BAPHOMET_PROGRESS` TEB `TlsSlots` / TID-table bridge
//!   and `#[unsafe(no_mangle)]` C-ABI exports consumed by `apps/larp/src/baphomet.rs`.

#[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
use std::cell::Cell;
use std::cell::RefCell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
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
/// 4-way set-associative lock-free Baphomet unawaited-label table (`2048 * 4 = 8192`
/// `AtomicU64` slots = `64 KiB` static BSS; each 4-slot set fits in 32 bytes).
/// Packed entry: `0` = empty; non-zero = `((list_id & BAPHOMET_KEY_MASK) << 1) | 1`,
/// so `list_id == 0` is stored distinctly as `1`.
const BAPHOMET_SET_COUNT: usize = 2048;
const BAPHOMET_WAYS: usize = 4;
const BAPHOMET_TABLE_LEN: usize = BAPHOMET_SET_COUNT * BAPHOMET_WAYS;
const BAPHOMET_KEY_MASK: u64 = (1u64 << 63) - 1;

/// Fallback TID-indexed `BAPHOMET_PROGRESS` table used when Win32 `TlsAlloc()`
/// returns a slot `>= 64` (outside inline `TEB.TlsSlots[0..64]`) or inside unit
/// tests that do not register a `TlsAlloc` slot (`32 KiB` static BSS).
pub(crate) const BAPH_LABEL_TID_TABLE_LEN: usize = 8192;
pub(crate) const BAPH_LABEL_TID_HASH_MUL: u32 = 0x9E37_79B1;
pub(crate) const BAPH_LABEL_TID_HASH_SHIFT: u32 = 19; // 32 - 13 = 19 -> 0..8191

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const TEB_TLS_SLOTS_OFFSET: usize = 0x1480;
const TEB_DIRECT_TLS_LIMIT: u32 = 64;

/// Maximum consecutive logical `DIRECT` lists allowed in one physical continuation.
pub(crate) const MAX_CONT_LOGICAL: u32 = 24;
/// Blackwell TDR safety budget for draws accumulated in one physical continuation.
pub(crate) const MAX_CONT_DRAWS: u32 = 4096;

/// Kill-switch cache: `0` = uninitialized, `1` = disabled (`=0`), `2` = enabled (default).
static DIRECT_SEG_CACHE: AtomicU8 = AtomicU8::new(0);
static BAPHOMET_COALESCE_CACHE: AtomicU8 = AtomicU8::new(0);

/// Registered Win32 `TlsAlloc()` slot (`0..64`) verified against `gs:[0x1480 + slot*8]`,
/// or `u32::MAX` when using `BAPH_LABEL_TID_TABLE`.
static BAPH_LABEL_TLS_SLOT: AtomicU32 = AtomicU32::new(u32::MAX);
static BAPH_LABEL_TID_TABLE: [AtomicU32; BAPH_LABEL_TID_TABLE_LEN] =
    [const { AtomicU32::new(0) }; BAPH_LABEL_TID_TABLE_LEN];

// Stage 0 lock-free telemetry counters.
static STATS_REAL_TITLE_CLOSES: AtomicU64 = AtomicU64::new(0);
static STATS_PLANNER_CLOSES: AtomicU64 = AtomicU64::new(0);
static STATS_LOGICAL_ABSORBED: AtomicU64 = AtomicU64::new(0);
static STATS_PASS_SUMMARIES: AtomicU64 = AtomicU64::new(0);
static STATS_QI_ELIDED: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_SUPPRESSED: AtomicU64 = AtomicU64::new(0);
static STATS_BAPHOMET_INLINE_LABELS: AtomicU64 = AtomicU64::new(0);
static STATS_DESC_REBINDS: AtomicU64 = AtomicU64::new(0);
static STATS_PRELUDE_SEGMENTS: AtomicU64 = AtomicU64::new(0);
static STATS_PASS_SUMMARIES_FED_RG: AtomicU64 = AtomicU64::new(0);
static STATS_FRAMES_OBSERVED: AtomicU64 = AtomicU64::new(0);
static STATS_CONT_ABSORBED: AtomicU64 = AtomicU64::new(0);
static STATS_CONT_WOULD_ABSORB: AtomicU64 = AtomicU64::new(0);
static STATS_CONT_BREAKS: [AtomicU64; ContBreakReason::COUNT] =
    [const { AtomicU64::new(0) }; ContBreakReason::COUNT];
static STATS_LAST_FRAME: AtomicU64 = AtomicU64::new(0);
static STATS_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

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
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    static BAPHOMET_TLS: Cell<bool> = const { Cell::new(false) };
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
    pub(crate) baphomet_suppressed: u64,
    pub(crate) baphomet_inline_labels: u64,
    pub(crate) desc_rebinds: u64,
    pub(crate) prelude_segments: u64,
    pub(crate) pass_summaries_fed_rg: u64,
    pub(crate) frames_observed: u64,
    /// Actual physical continuations absorbed (0 until submission-order-safe replay exists).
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

#[inline(always)]
pub(crate) fn record_cont_break(reason: ContBreakReason) {
    STATS_CONT_BREAKS[reason as usize].fetch_add(1, Ordering::Relaxed);
}

/// Single authoritative suppression counter site: called ONLY from
/// `list::write_value` when `BAPHOMET_PROGRESS` actually suppresses `end_at_write`
/// or `seal_end_at_write`.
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
fn baphomet_pack(list_id: u64) -> u64 {
    ((list_id & BAPHOMET_KEY_MASK) << 1) | 1
}

#[inline(always)]
fn tid_slot_idx(tid: u32) -> usize {
    (tid.wrapping_mul(BAPH_LABEL_TID_HASH_MUL) >> BAPH_LABEL_TID_HASH_SHIFT) as usize
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline(always)]
fn current_tid_u32() -> u32 {
    // SAFETY: plain OS query returning the calling thread's unique non-zero Win32 TID.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn read_tls_flag(slot: u32) -> bool {
    let off = TEB_TLS_SLOTS_OFFSET + (slot as usize) * 8;
    let val: usize;
    // SAFETY: caller ensures `slot < 64` and `slot` is an exclusively owned Win32
    // `TlsAlloc()` slot verified against `TEB.TlsSlots` at `baphomet::install`.
    unsafe {
        std::arch::asm!(
            "mov {out}, gs:[{off}]",
            off = in(reg) off,
            out = out(reg) val,
            options(nostack, readonly, preserves_flags),
        );
    }
    val != 0
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn write_tls_flag(slot: u32, val: usize) {
    let off = TEB_TLS_SLOTS_OFFSET + (slot as usize) * 8;
    // SAFETY: caller ensures `slot < 64` and `slot` is exclusively owned by Baphomet.
    unsafe {
        std::arch::asm!(
            "mov qword ptr gs:[{off}], {val}",
            off = in(reg) off,
            val = in(reg) val,
            options(nostack, preserves_flags),
        );
    }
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
        "direct_recorder: BAPHOMET_PROGRESS inline label coalescing (LARP_BAPHOMET_COALESCE)"
    );
    on
}

#[inline]
fn baphomet_flags_insert(list_id: u64) {
    let packed = baphomet_pack(list_id);
    let base = baphomet_set_base(list_id);
    let mut empty_way: Option<usize> = None;
    for w in 0..BAPHOMET_WAYS {
        let cur = BAPHOMET_TABLE[base + w].load(Ordering::Acquire);
        if cur == packed {
            return;
        }
        if cur == 0 && empty_way.is_none() {
            empty_way = Some(w);
        }
    }
    if let Some(start_w) = empty_way {
        for offset in 0..BAPHOMET_WAYS {
            let slot = &BAPHOMET_TABLE[base + ((start_w + offset) & (BAPHOMET_WAYS - 1))];
            let cur = slot.load(Ordering::Acquire);
            if cur == packed {
                return;
            }
            if cur == 0
                && slot
                    .compare_exchange(0, packed, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return;
            }
        }
    }
    // Bounded fail-closed eviction when all 4 ways in the set are occupied:
    // Baphomet progress markers are conservative optimization hints.
    let victim = base + ((list_id as usize) & (BAPHOMET_WAYS - 1));
    BAPHOMET_TABLE[victim].store(packed, Ordering::Release);
}

#[inline]
pub(crate) fn baphomet_flags_remove(list_id: u64) {
    let packed = baphomet_pack(list_id);
    let base = baphomet_set_base(list_id);
    for w in 0..BAPHOMET_WAYS {
        let slot = &BAPHOMET_TABLE[base + w];
        if slot.load(Ordering::Relaxed) == packed {
            let _ = slot.compare_exchange(packed, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

/// Returns whether `list_id` carries a sealed `BAPHOMET_PROGRESS` unawaited-label hint.
#[inline(always)]
pub(crate) fn baphomet_is_progress(list_id: u64) -> bool {
    let packed = baphomet_pack(list_id);
    let base = baphomet_set_base(list_id);
    for w in 0..BAPHOMET_WAYS {
        if BAPHOMET_TABLE[base + w].load(Ordering::Acquire) == packed {
            return true;
        }
    }
    false
}

#[inline(always)]
pub(crate) fn is_list_baphomet_unawaited(list_id: u64) -> bool {
    baphomet_is_progress(list_id)
}

/// Baphomet Patch (`SymbolId::BAPHOMET_PROGRESS`): marks the next guest progress
/// label write unawaited so `list::write32` records it inline without splitting segments.
#[inline(always)]
pub fn mark_unawaited_label_word() {
    if !baphomet_enabled() {
        return;
    }
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        let slot = BAPH_LABEL_TLS_SLOT.load(Ordering::Acquire);
        if slot < TEB_DIRECT_TLS_LIMIT {
            // SAFETY: verified `slot < 64` registered exclusively for Baphomet.
            unsafe { write_tls_flag(slot, 1) };
        } else {
            let tid = current_tid_u32();
            if tid != 0 {
                BAPH_LABEL_TID_TABLE[tid_slot_idx(tid)].store(tid, Ordering::Release);
            }
        }
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        let _ = BAPHOMET_TLS.try_with(|c| c.set(true));
    }
}

/// Fast check whether the calling thread has a pending `BAPHOMET_PROGRESS` marker.
#[inline(always)]
pub(crate) fn has_pending_baphomet_tls() -> bool {
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    {
        let slot = BAPH_LABEL_TLS_SLOT.load(Ordering::Acquire);
        if slot < TEB_DIRECT_TLS_LIMIT {
            // SAFETY: verified `slot < 64` registered exclusively for Baphomet.
            return unsafe { read_tls_flag(slot) };
        }
        let tid = current_tid_u32();
        tid != 0 && BAPH_LABEL_TID_TABLE[tid_slot_idx(tid)].load(Ordering::Acquire) == tid
    }
    #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
    {
        BAPHOMET_TLS.try_with(Cell::get).unwrap_or(false)
    }
}

/// Consumes the calling thread's `BAPHOMET_PROGRESS` unawaited-label marker once.
/// Counts `STATS_BAPHOMET_INLINE_LABELS` on consume so the hot x64 thunk avoids
/// bouncing a global atomic cache line across worker cores.
#[inline(always)]
pub(crate) fn take_unawaited_label_word() -> bool {
    let seen = {
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            let slot = BAPH_LABEL_TLS_SLOT.load(Ordering::Acquire);
            if slot < TEB_DIRECT_TLS_LIMIT {
                // SAFETY: verified `slot < 64` registered exclusively for Baphomet.
                unsafe {
                    if read_tls_flag(slot) {
                        write_tls_flag(slot, 0);
                        true
                    } else {
                        false
                    }
                }
            } else {
                let tid = current_tid_u32();
                if tid == 0 {
                    false
                } else {
                    let entry = &BAPH_LABEL_TID_TABLE[tid_slot_idx(tid)];
                    if entry.load(Ordering::Acquire) == tid {
                        entry
                            .compare_exchange(tid, 0, Ordering::AcqRel, Ordering::Relaxed)
                            .is_ok()
                    } else {
                        false
                    }
                }
            }
        }
        #[cfg(not(all(target_os = "windows", target_arch = "x86_64")))]
        {
            BAPHOMET_TLS
                .try_with(|c| {
                    let v = c.get();
                    if v {
                        c.set(false);
                    }
                    v
                })
                .unwrap_or(false)
        }
    };
    if seen && baphomet_enabled() {
        STATS_BAPHOMET_INLINE_LABELS.fetch_add(1, Ordering::Relaxed);
        true
    } else {
        false
    }
}

/// Persists the calling thread's `BAPHOMET_PROGRESS` marker onto `list_id` when closing/detaching.
#[inline(always)]
pub(crate) fn seal_baphomet_flags(list_id: u64) {
    if !has_pending_baphomet_tls() || !enabled() || !baphomet_enabled() {
        return;
    }
    if take_unawaited_label_word() {
        baphomet_flags_insert(list_id);
    }
}

/// C-ABI bridge called by `apps/larp/src/baphomet.rs` to register a verified
/// inline `TEB.TlsSlots[0..64]` slot (`u32::MAX` reverts to `BAPH_LABEL_TID_TABLE`).
#[unsafe(no_mangle)]
pub extern "C" fn larp_baphomet_set_tls_slot(slot: u32) {
    if slot < TEB_DIRECT_TLS_LIMIT || slot == u32::MAX {
        BAPH_LABEL_TLS_SLOT.store(slot, Ordering::Release);
    }
}

/// C-ABI bridge returning the static `BAPH_LABEL_TID_TABLE` base pointer & length
/// for the pure-GPR fallback thunk in `apps/larp/src/baphomet.rs`.
#[unsafe(no_mangle)]
pub extern "C" fn larp_baphomet_label_tid_table(len_out: *mut usize) -> *const AtomicU32 {
    if !len_out.is_null() {
        // SAFETY: caller provides valid writable `len_out` pointer.
        unsafe { len_out.write(BAPH_LABEL_TID_TABLE_LEN) };
    }
    BAPH_LABEL_TID_TABLE.as_ptr()
}

/// C-ABI bridge retained for callers/tests triggering `BAPHOMET_PROGRESS` directly.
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
    STATS_PLANNER_CLOSES.fetch_add(1, Ordering::Relaxed);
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
/// and accumulates planner counters WITHOUT double-counting `STATS_BAPHOMET_SUPPRESSED`
/// (counted strictly at `list::write_value`).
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
            // Reset planner absorption counters without feeding `STATS_BAPHOMET_SUPPRESSED`
            // (single authoritative count site is `list::write_value`).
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
    DirectRecorderStats {
        real_title_closes,
        real_physical_closes: real_title_closes.saturating_add(prelude_segments),
        planner_physical_closes: STATS_PLANNER_CLOSES.load(Ordering::Relaxed),
        logical_absorbed: STATS_LOGICAL_ABSORBED.load(Ordering::Relaxed),
        pass_summaries: STATS_PASS_SUMMARIES.load(Ordering::Relaxed),
        qi_elided: STATS_QI_ELIDED.load(Ordering::Relaxed),
        baphomet_suppressed: STATS_BAPHOMET_SUPPRESSED.load(Ordering::Relaxed),
        baphomet_inline_labels: STATS_BAPHOMET_INLINE_LABELS.load(Ordering::Relaxed),
        desc_rebinds: STATS_DESC_REBINDS.load(Ordering::Relaxed),
        prelude_segments,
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
        direct_seg_baphomet_suppressed = s.baphomet_suppressed,
        direct_seg_baphomet_labels = s.baphomet_inline_labels,
        direct_seg_desc_rebinds = s.desc_rebinds,
        direct_seg_prelude_segments = s.prelude_segments,
        pool_created = pool.created,
        pool_reused = pool.reused,
        pool_in_flight = pool.in_flight,
        pool_idle = pool.idle_total,
        "direct_recorder: real_physical_closes={} ({:.2}/f: title={} prelude={}) planner_closes={} ({:.2}/f) cont_absorbed={} cont_would_absorb={} breaks=[dis={},nd={},ww={},rt={},aux={},qc={},heap={},xthr={},cap={}] logical_absorbed={} pass_summaries={} fed_rg={} qi_elided={} baphomet_suppressed={} baphomet_labels={} desc_rebinds={}",
        s.real_physical_closes,
        real_closes_per_frame,
        s.real_title_closes,
        s.prelude_segments,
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
        s.baphomet_suppressed,
        s.baphomet_inline_labels,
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
    fn finish_submission_does_not_double_count_baphomet_suppressed() {
        let before = stats();
        begin_submission();
        for i in 0..10u32 {
            note_logical_list(&SegmentBoundaryInput {
                queue_kind: SegmentQueueKind::Direct,
                draws: 3,
                barriers: 1,
                baphomet_loose_rotation: false,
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
        assert_eq!(summaries[0].baphomet_absorbed, 1);
        assert_eq!(core::mem::size_of_val(&summaries[0]), 64);

        let after = stats();
        assert!(after.planner_physical_closes >= before.planner_physical_closes + 1);
        assert!(after.logical_absorbed >= before.logical_absorbed + 10);
        assert!(after.pass_summaries >= before.pass_summaries + 1);
        assert!(after.pass_summaries_fed_rg >= before.pass_summaries_fed_rg + 1);
        assert_eq!(
            after.baphomet_suppressed, before.baphomet_suppressed,
            "finish_submission must not increment baphomet_suppressed (single site is list::write_value)"
        );
    }

    #[test]
    fn baphomet_c_abi_persists_consumes_once_and_clears_per_list_flag() {
        let list_id = 0xB4F0_0001u64;
        baphomet_flags_remove(list_id);
        let before = stats();
        larp_baphomet_mark_unawaited_label_word();
        assert!(has_pending_baphomet_tls());
        seal_baphomet_flags(list_id);
        assert!(!has_pending_baphomet_tls());
        assert!(baphomet_is_progress(list_id));
        assert!(is_list_baphomet_unawaited(list_id));
        assert!(!take_unawaited_label_word(), "marker must be consumed once");
        baphomet_flags_remove(list_id);
        assert!(!baphomet_is_progress(list_id));
        let after = stats();
        assert!(after.baphomet_inline_labels >= before.baphomet_inline_labels + 1);
    }

    #[test]
    fn tid_table_c_abi_matches_expected_len_and_hash_bounds() {
        let mut len = 0usize;
        let ptr = larp_baphomet_label_tid_table(&mut len);
        assert!(!ptr.is_null());
        assert_eq!(len, BAPH_LABEL_TID_TABLE_LEN);
        for tid in [1u32, 4, 128, 0x1234, 0xFFFF_FFFC] {
            assert!(tid_slot_idx(tid) < BAPH_LABEL_TID_TABLE_LEN);
        }
    }

    #[test]
    fn lock_free_baphomet_table_handles_zero_id_bounded_eviction_and_concurrency() {
        // ID 0 works cleanly because the valid bit distinguishes it from empty `0`.
        baphomet_flags_remove(0);
        baphomet_flags_insert(0);
        assert!(baphomet_is_progress(0));
        baphomet_flags_remove(0);
        assert!(!baphomet_is_progress(0));

        // Bounded eviction: inserting > BAPHOMET_TABLE_LEN IDs never panics or leaks.
        let base_id = 0x5500_0000u64;
        for id in base_id..base_id + (BAPHOMET_TABLE_LEN as u64 + 64) {
            baphomet_flags_insert(id);
        }
        assert!(baphomet_is_progress(base_id + BAPHOMET_TABLE_LEN as u64 + 63));
        for id in base_id..base_id + (BAPHOMET_TABLE_LEN as u64 + 64) {
            baphomet_flags_remove(id);
        }

        // Concurrent per-thread insert/read/remove across disjoint ID ranges.
        std::thread::scope(|s| {
            for tid in 0..4u64 {
                s.spawn(move || {
                    let start = 0x7700_0000u64 + tid * 1000;
                    for id in start..start + 500 {
                        baphomet_flags_insert(id);
                        assert!(baphomet_is_progress(id));
                        baphomet_flags_remove(id);
                        assert!(!baphomet_is_progress(id));
                    }
                });
            }
        });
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
}
