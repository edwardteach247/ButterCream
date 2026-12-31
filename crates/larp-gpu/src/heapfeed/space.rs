// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `121-cointosser` (`Hustler v2.1`, `3d9f4b95a2`,
// `crates/hustler-pc/src/render/{space.rs,cached.rs}`, GPL-3.0-or-later).
//! Contiguous 4 GiB `CreateReservedResource` graphics heap window splitting
//! write-only arena / material constants (`120 MiB` direct `GPU_UPLOAD` ReBAR
//! 64 KiB tiles) from cached host RAM (`100 MiB` FH1–FH3, transform pools,
//! lasting world data copied to `DEFAULT` VRAM 64 KiB tiles ONLY at `clwb`,
//! unbatched `92 B` draw records, and `turns::counts` / `FRAME_DONE`).
//!
//! Hardware-tier auto-policy (`NS3-2.1` Bucket 3): default ON on `<= 10 GiB`
//! full-ReBAR (`GPUUploadHeapSupported`) GPUs (e.g. 8 GB RTX 5060 / 5060 Ti:
//! `+3.1%` FPS, `-285..-650 MiB` `card_pool`, `2.9×` CardWait, prevents 8 GB
//! DLSS-RR PCIe-spill cliff) and default OFF on `> 10 GiB` GPUs (e.g. 12 GB
//! RTX 3080 Ti: `+1.9 FPS` at P0 `maxfps` on flat `LARP_FED_HEAP_DIRECT=1`
//! until `8.0.1` wires `lasting_diff` into `whole_lasting_copy`). Explicit
//! `LARP_CONTIGUOUS_GFX_HEAP=1|0` always overrides. The mandatory 6-frame
//! granule double-leave UAF guard (`left.get(&g) != Some(&since)`) and
//! unmap-to-NULL-before-free invariant stay unconditionally active whenever
//! [`GranuleTracker`] runs.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{HSTRING, Interface};

/// Virtual window stride (`2 GiB`); each reserved window covers `2 * STEP = 4 GiB`
/// so no single `ByteAddressBuffer` SRV sees holes or crosses a 32-bit copy offset.
pub(crate) const STEP: u64 = 2 << 30;
pub(crate) const WINDOW_BYTES: u64 = 2 * STEP;
/// D3D12 tile / backing granule size (`64 KiB`).
pub(crate) const GRANULE: u64 = 64 << 10;
/// Backing heap slab size (`4 MiB` = 64 tiles).
pub(crate) const HEAP_BYTES: u64 = 4 << 20;
/// First `120 MiB` of the graphics heap: write-only arena & material constants,
/// mapped directly to `GPU_UPLOAD` ReBAR 64 KiB tiles (`0` staging copies).
pub(crate) const REBAR_SPLIT_BYTES: u64 = 120 << 20;
/// Upper `100 MiB` budget: FH1–FH3, transform pools, lasting world data backed
/// by cached host RAM + `DEFAULT` VRAM 64 KiB tiles.
pub(crate) const CACHED_SPLIT_BYTES: u64 = 100 << 20;
/// Frames a released granule must stay unheld before reuse / unmap-to-NULL.
pub(crate) const FRAMES_BEFORE_FREE: u64 = 6;
/// Cache-line width for non-temporal streaming writes into WC/ReBAR memory.
const CACHE_LINE: usize = 64;
/// Minimum span size for AVX non-temporal streaming stores + `_mm_sfence()`.
/// Smaller WC writes (including `~183 B` `clwb_copy` and `92 B` `drawpacket`
/// announcements) use plain write-combining `copy_nonoverlapping` so the CPU
/// coalesces WC buffers naturally instead of stalling on `_mm_sfence()`.
const WC_NT_MIN_BYTES: usize = 4096;
/// Batch size before flushing thread-local high-frequency `clwb`/`draw92` counters.
const CONTIG_TLS_FLUSH_CALLS: u64 = 256;
/// Maximum retry loops in [`CachedSplit::whole_with`] if a writer never stops.
const WHOLE_MAX_RETRIES: usize = 1000;

/// Stage-0 counters for `FN2-MEM.3` (`mem_singletruth_heap` / `fn2_mem3_cointosser`).
pub(crate) static CONTIGUOUS_REBAR_TILES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIGUOUS_CLWB_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIGUOUS_DRAW92_COPIES: AtomicU64 = AtomicU64::new(0);
pub(crate) static GRANULE_DOUBLE_LEAVE_SAVED: AtomicU64 = AtomicU64::new(0);

/// Periodic 10s Stage-0 breakdown counters (`fn2_mem3_contig_stats`).
pub(crate) static CONTIG_CLWB_WRITEBACK_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_CLWB_OTHER_EVENT_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_CLWB_CALLS: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_FLIP_SKIPPED_FOR_TURNS_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_WB_SKIPPED_FOR_TURNS_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_WHOLE_FH_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_WHOLE_LASTING_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_LASTING_INCREMENTAL_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_LASTING_SKIPPED_CLEAN_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_LASTING_INITIAL_SEED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_LASTING_DIFF_BYTES_COPIED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_LASTING_DIFF_BYTES_SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_LASTING_DIFF_FORCED_PAGES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_LASTING_CLEAN_FAST_SKIPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_TLS_EPOCH_CLEAN_SKIPS: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_WC_SFENCES_ELIDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_WC_SFENCES_EMITTED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_REBAR_DIRECT_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_IPI_AVOIDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_IPI_CALLS: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_DRAW92_DEDUPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static CONTIG_DIRTY_RANGE_BYTES: AtomicU64 = AtomicU64::new(0);
static LAST_CONTIG_LOG_MS: AtomicU64 = AtomicU64::new(0);
static CONTIG_LOG_EPOCH: OnceLock<Instant> = OnceLock::new();
const CONTIG_STAGE0_LOG_INTERVAL_MS: u64 = 10_000;

/// Cache-line-isolated wrapper (64 B) for zero false sharing across recorder
/// TLS sequence epochs (`[CachePadded<AtomicU64>; 32]`).
#[repr(align(64))]
pub(crate) struct CachePadded<T>(pub(crate) T);

/// Fixed 32-slot per-recorder TLS sequence epoch pool (`2 KiB` total).
/// Even values (`& 1 == 0`) = idle; odd values (`& 1 == 1`) = writing.
pub(crate) const TLS_EPOCH_SLOTS: usize = 32;
const TLS_SLOT_UNINIT: usize = 0;
const TLS_SLOT_NONE: usize = 1;
const EPOCH_WAIT_SPINS: usize = 1024;
const EPOCH_WAIT_YIELDS: usize = 256;

static TLS_SLOT_POOL: AtomicU32 = AtomicU32::new(0);

struct TlsSlotOwner(Option<usize>);

impl TlsSlotOwner {
    #[cold]
    #[inline(never)]
    fn acquire() -> Self {
        loop {
            let mask = TLS_SLOT_POOL.load(Relaxed);
            if mask == u32::MAX {
                return Self(None);
            }
            let idx = mask.trailing_ones() as usize;
            let bit = 1u32 << idx;
            if TLS_SLOT_POOL
                .compare_exchange_weak(mask, mask | bit, AcqRel, Relaxed)
                .is_ok()
            {
                return Self(Some(idx));
            }
        }
    }
}

impl Drop for TlsSlotOwner {
    fn drop(&mut self) {
        // Poison the `const`-TLS cache before releasing the slot bit so any
        // subsequent TLS destructor falls back cleanly to `overflow_depth`.
        let _ = TLS_SLOT_CACHE.try_with(|c| c.set(TLS_SLOT_NONE));
        if let Some(idx) = self.0 {
            TLS_SLOT_POOL.fetch_and(!(1u32 << idx), Release);
        }
    }
}

thread_local! {
    static TLS_SLOT_CACHE: Cell<usize> = const { Cell::new(TLS_SLOT_UNINIT) };
    static TLS_SLOT_OWNER: TlsSlotOwner = TlsSlotOwner::acquire();
    static TLS_WC_DIRTY: Cell<bool> = const { Cell::new(false) };
}

#[cold]
#[inline(never)]
fn current_tls_epoch_slot_slow(cached: usize) -> Option<usize> {
    if cached == TLS_SLOT_NONE {
        return None;
    }
    let slot = TLS_SLOT_OWNER.try_with(|o| o.0).ok().flatten();
    let _ = TLS_SLOT_CACHE.try_with(|c| {
        c.set(match slot {
            Some(idx) => idx + 2,
            None => TLS_SLOT_NONE,
        });
    });
    slot
}

/// Returns this thread's unique slot index in `0..TLS_EPOCH_SLOTS`, or `None`
/// if all 32 slots are simultaneously occupied or TLS is tearing down.
#[inline(always)]
pub(crate) fn current_tls_epoch_slot() -> Option<usize> {
    let cached = TLS_SLOT_CACHE.try_with(Cell::get).unwrap_or(TLS_SLOT_NONE);
    if cached >= 2 {
        Some(cached - 2)
    } else {
        current_tls_epoch_slot_slow(cached)
    }
}

/// Snapshot of all 32 TLS sequence epochs plus overflow generation.
#[derive(Clone, Copy)]
pub(crate) struct EpochSnapshot {
    pub(crate) slots: [u64; TLS_EPOCH_SLOTS],
    pub(crate) overflow_epoch: u64,
    pub(crate) any_odd: bool,
}

/// Zero-IPI 32-slot `CachePadded` TLS sequence epoch table.
///
/// - For `CachedSplit` (TSO store-store writers): `enter_tso` emits a plain
///   `MOV` (`Release`) with **0 fences on the writer fast path**.
/// - For `heapfeed::written` (Dekker vs copy-queue fallback replacing
///   `FlushProcessWriteBuffers`): `enter_dekker` emits `SeqCst` (`xchg`) on the
///   thread-private L1-resident slot and **0 kernel IPIs**.
/// - Snapshotters scan all 32 cache lines in `< 150 ns` without locking or IPIs.
pub(crate) struct TlsEpochTable {
    slots: [CachePadded<AtomicU64>; TLS_EPOCH_SLOTS],
    overflow_depth: CachePadded<AtomicUsize>,
    overflow_epoch: CachePadded<AtomicU64>,
}

impl TlsEpochTable {
    pub(crate) const fn new() -> Self {
        Self {
            slots: [const { CachePadded(AtomicU64::new(0)) }; TLS_EPOCH_SLOTS],
            overflow_depth: CachePadded(AtomicUsize::new(0)),
            overflow_epoch: CachePadded(AtomicU64::new(0)),
        }
    }

    /// Writer entry on x86-64 TSO (`0` fences on the writer fast path).
    /// Returns `None` on re-entrant entry by the same thread.
    #[inline(always)]
    pub(crate) fn enter_tso(&self, slot: Option<usize>) -> Option<u64> {
        if let Some(idx) = slot {
            let cur = self.slots[idx].0.load(Relaxed);
            if (cur & 1) != 0 {
                return None;
            }
            let odd = cur.wrapping_add(1);
            self.slots[idx].0.store(odd, Release);
            Some(odd)
        } else {
            self.overflow_depth.0.fetch_add(1, SeqCst);
            Some(0)
        }
    }

    /// Writer entry for zero-IPI asymmetric Dekker synchronization (replaces
    /// `FlushProcessWriteBuffers()`): `SeqCst` `store` (`xchg`) on a private
    /// cache line orders the odd epoch strictly ahead of subsequent fence loads.
    /// Returns `None` on re-entrant entry by the same thread.
    #[inline(always)]
    pub(crate) fn enter_dekker(&self, slot: Option<usize>) -> Option<u64> {
        if let Some(idx) = slot {
            let cur = self.slots[idx].0.load(Relaxed);
            if (cur & 1) != 0 {
                return None;
            }
            let odd = cur.wrapping_add(1);
            self.slots[idx].0.store(odd, SeqCst);
            Some(odd)
        } else {
            self.overflow_depth.0.fetch_add(1, SeqCst);
            Some(0)
        }
    }

    /// Writer exit (`Release` plain `MOV` to next even idle epoch).
    #[inline(always)]
    pub(crate) fn exit(&self, slot: Option<usize>, token: Option<u64>) {
        let Some(tok) = token else {
            return;
        };
        if let Some(idx) = slot {
            self.slots[idx].0.store(tok.wrapping_add(1), Release);
        } else {
            self.overflow_epoch.0.fetch_add(1, Release);
            self.overflow_depth.0.fetch_sub(1, Release);
        }
    }

    /// Enters an RAII zero-IPI Dekker epoch guard on this thread.
    #[inline(always)]
    pub(crate) fn guard_dekker(&self, slot: Option<usize>) -> TlsEpochGuard<'_> {
        let token = self.enter_dekker(slot);
        TlsEpochGuard {
            table: self,
            slot,
            token,
        }
    }

    #[inline]
    pub(crate) fn is_any_odd(&self, exclude_slot: Option<usize>) -> bool {
        for (i, s) in self.slots.iter().enumerate() {
            if exclude_slot != Some(i) && (s.0.load(Acquire) & 1) != 0 {
                return true;
            }
        }
        self.overflow_depth.0.load(Acquire) != 0
    }

    /// Spins briefly (then yields and sleeps briefly if an OS-preempted writer is
    /// still finishing) until all 32 slots are even (idle) and `overflow_depth == 0`.
    /// Returns `true` if all slots became idle, `false` if bounded wait expired.
    pub(crate) fn wait_all_idle(&self, exclude_slot: Option<usize>) -> bool {
        const EPOCH_WAIT_SLEEPS: usize = 200;
        for spin in 0..(EPOCH_WAIT_SPINS + EPOCH_WAIT_YIELDS + EPOCH_WAIT_SLEEPS) {
            if !self.is_any_odd(exclude_slot) {
                return true;
            }
            if spin < EPOCH_WAIT_SPINS {
                std::hint::spin_loop();
            } else if spin < EPOCH_WAIT_SPINS + EPOCH_WAIT_YIELDS {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
        !self.is_any_odd(exclude_slot)
    }

    /// Captures all 32 slot values without spinning (zero-spin retry pass).
    #[inline]
    pub(crate) fn snapshot(&self, exclude_slot: Option<usize>) -> EpochSnapshot {
        let mut slots = [0u64; TLS_EPOCH_SLOTS];
        let mut any_odd = self.overflow_depth.0.load(Acquire) != 0;
        for (i, s) in self.slots.iter().enumerate() {
            let v = s.0.load(Acquire);
            slots[i] = v;
            if exclude_slot != Some(i) && (v & 1) != 0 {
                any_odd = true;
            }
        }
        EpochSnapshot {
            slots,
            overflow_epoch: self.overflow_epoch.0.load(Acquire),
            any_odd,
        }
    }

    /// Waits for idle even epochs and captures all 32 slot values in a single
    /// linear scan when uncontended (`< 150 ns`).
    pub(crate) fn wait_idle_and_snapshot(&self, exclude_slot: Option<usize>) -> EpochSnapshot {
        const EPOCH_WAIT_SLEEPS: usize = 200;
        let mut slots = [0u64; TLS_EPOCH_SLOTS];
        for spin in 0..(EPOCH_WAIT_SPINS + EPOCH_WAIT_YIELDS + EPOCH_WAIT_SLEEPS) {
            let mut busy = self.overflow_depth.0.load(Acquire) != 0;
            for (i, s) in self.slots.iter().enumerate() {
                let v = s.0.load(Acquire);
                slots[i] = v;
                if exclude_slot != Some(i) && (v & 1) != 0 {
                    busy = true;
                }
            }
            if !busy {
                return EpochSnapshot {
                    slots,
                    overflow_epoch: self.overflow_epoch.0.load(Acquire),
                    any_odd: false,
                };
            }
            if spin < EPOCH_WAIT_SPINS {
                std::hint::spin_loop();
            } else if spin < EPOCH_WAIT_SPINS + EPOCH_WAIT_YIELDS {
                std::thread::yield_now();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
        self.snapshot(exclude_slot)
    }

    /// Returns `true` if any slot became odd or changed since `snap`.
    #[inline]
    pub(crate) fn changed_since(&self, snap: &EpochSnapshot) -> bool {
        if snap.any_odd
            || self.overflow_depth.0.load(Acquire) != 0
            || self.overflow_epoch.0.load(Acquire) != snap.overflow_epoch
        {
            return true;
        }
        for (i, s) in self.slots.iter().enumerate() {
            let v = s.0.load(Acquire);
            if (v & 1) != 0 || v != snap.slots[i] {
                return true;
            }
        }
        false
    }
}

pub(crate) struct TlsEpochGuard<'a> {
    table: &'a TlsEpochTable,
    slot: Option<usize>,
    token: Option<u64>,
}

impl Drop for TlsEpochGuard<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.table.exit(self.slot, self.token);
    }
}

#[derive(Default)]
struct ContigTlsStats {
    clwb_bytes: u64,
    clwb_wb_bytes: u64,
    clwb_other_bytes: u64,
    clwb_calls: u64,
    draw92_copies: u64,
    draw92_deduped: u64,
    wc_sfences_elided: u64,
    wc_sfences_emitted: u64,
    rebar_direct_bytes: u64,
    dirty_range_bytes: u64,
    pending_events: u64,
}

impl ContigTlsStats {
    #[inline]
    fn flush(&mut self) {
        if self.pending_events == 0 {
            return;
        }
        if self.clwb_bytes != 0 {
            CONTIGUOUS_CLWB_BYTES.fetch_add(self.clwb_bytes, Relaxed);
            self.clwb_bytes = 0;
        }
        if self.clwb_wb_bytes != 0 {
            CONTIG_CLWB_WRITEBACK_BYTES.fetch_add(self.clwb_wb_bytes, Relaxed);
            self.clwb_wb_bytes = 0;
        }
        if self.clwb_other_bytes != 0 {
            CONTIG_CLWB_OTHER_EVENT_BYTES.fetch_add(self.clwb_other_bytes, Relaxed);
            self.clwb_other_bytes = 0;
        }
        if self.clwb_calls != 0 {
            CONTIG_CLWB_CALLS.fetch_add(self.clwb_calls, Relaxed);
            self.clwb_calls = 0;
        }
        if self.draw92_copies != 0 {
            CONTIGUOUS_DRAW92_COPIES.fetch_add(self.draw92_copies, Relaxed);
            self.draw92_copies = 0;
        }
        if self.draw92_deduped != 0 {
            CONTIG_DRAW92_DEDUPED.fetch_add(self.draw92_deduped, Relaxed);
            self.draw92_deduped = 0;
        }
        if self.wc_sfences_elided != 0 {
            CONTIG_WC_SFENCES_ELIDED.fetch_add(self.wc_sfences_elided, Relaxed);
            self.wc_sfences_elided = 0;
        }
        if self.wc_sfences_emitted != 0 {
            CONTIG_WC_SFENCES_EMITTED.fetch_add(self.wc_sfences_emitted, Relaxed);
            self.wc_sfences_emitted = 0;
        }
        if self.rebar_direct_bytes != 0 {
            CONTIG_REBAR_DIRECT_BYTES.fetch_add(self.rebar_direct_bytes, Relaxed);
            self.rebar_direct_bytes = 0;
        }
        if self.dirty_range_bytes != 0 {
            CONTIG_DIRTY_RANGE_BYTES.fetch_add(self.dirty_range_bytes, Relaxed);
            self.dirty_range_bytes = 0;
        }
        self.pending_events = 0;
    }

    #[inline]
    fn maybe_flush(&mut self) {
        self.pending_events += 1;
        if self.pending_events >= CONTIG_TLS_FLUSH_CALLS {
            self.flush();
        }
    }
}

impl Drop for ContigTlsStats {
    fn drop(&mut self) {
        let _ = flush_wc_if_dirty();
        self.flush();
    }
}

thread_local! {
    static CONTIG_TLS_STATS: RefCell<ContigTlsStats> = RefCell::new(ContigTlsStats::default());
}

/// Marks this thread as holding unflushed write-combining / NT stores until
/// the next turn-close / queue-execute [`flush_wc_if_dirty`].
#[inline(always)]
pub(crate) fn mark_wc_dirty() {
    let _ = TLS_WC_DIRTY.try_with(|c| c.set(true));
}

/// Marks this thread WC-dirty and counts one elided per-call `_mm_sfence()`.
#[inline(always)]
pub(crate) fn record_wc_sfence_elided() {
    mark_wc_dirty();
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.wc_sfences_elided += 1;
            st.maybe_flush();
        }
    });
}

/// Counts one emitted `_mm_sfence()` into TLS-batched stats.
#[inline(always)]
pub(crate) fn record_wc_sfence_emitted_tls() {
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.wc_sfences_emitted += 1;
            st.maybe_flush();
        }
    });
}

/// Counts direct `[0, 120 MiB)` ReBAR streaming bytes (`vmovntdq` / coalesced WC).
#[inline(always)]
pub(crate) fn record_rebar_direct_bytes_tls(bytes: u64) {
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.rebar_direct_bytes += bytes;
            st.maybe_flush();
        }
    });
}

/// Single-borrow TLS update for a non-aliased `[0, 120 MiB)` ReBAR stream copy:
/// marks WC dirty, records elided `_mm_sfence()` iff NT stores executed, and
/// accumulates `rebar_direct_bytes` + `dirty_range_bytes`.
#[inline(always)]
pub(crate) fn record_rebar_direct_op_tls(bytes: u64, did_nt: bool) {
    mark_wc_dirty();
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.rebar_direct_bytes += bytes;
            st.dirty_range_bytes += bytes;
            if did_nt {
                st.wc_sfences_elided += 1;
            }
            st.maybe_flush();
        }
    });
}

/// Drains this core's WC/NT store buffers with ONE single `_mm_sfence()` if
/// this thread performed any deferred WC writes since the previous turn close.
/// Returns `true` iff an `_mm_sfence()` was emitted.
#[inline]
pub(crate) fn flush_wc_if_dirty() -> bool {
    let dirty = TLS_WC_DIRTY.try_with(|c| c.replace(false)).unwrap_or(false);
    if !dirty {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: single coalesced turn-close WC/NT store drain on the calling core.
    unsafe {
        std::arch::x86_64::_mm_sfence();
    }
    record_wc_sfence_emitted_tls();
    true
}

/// Flushes this thread's batched `FN2-MEM.3` counters into the global atomics.
#[inline]
pub(crate) fn flush_contig_tls_stats() {
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.flush();
        }
    });
}

/// Single-borrow TLS update for a cached-split `clwb` event (`+0x4E4B670`).
#[inline(always)]
pub(crate) fn record_clwb_event_tls(is_writeback: bool, bytes: u64) {
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.clwb_calls += 1;
            st.dirty_range_bytes += bytes;
            if is_writeback {
                st.clwb_wb_bytes += bytes;
            } else {
                st.clwb_other_bytes += bytes;
            }
            st.maybe_flush();
        }
    });
}

/// Single-borrow TLS update for an unbatched `92 B` draw-record site (`+0x35A3B80`).
#[inline(always)]
pub(crate) fn record_draw92_op_tls(deduped: bool, copied_bytes: u64) {
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.draw92_copies += 1;
            if deduped {
                st.draw92_deduped += 1;
            }
            if copied_bytes != 0 {
                st.dirty_range_bytes += copied_bytes;
            }
            st.maybe_flush();
        }
    });
}

#[inline]
fn record_clwb_bytes_tls(bytes: u64, did_nt: bool) {
    let _ = CONTIG_TLS_STATS.try_with(|c| {
        if let Ok(mut st) = c.try_borrow_mut() {
            st.clwb_bytes += bytes;
            if did_nt {
                st.wc_sfences_elided += 1;
            }
            st.maybe_flush();
        }
    });
}

#[inline]
pub(crate) fn record_flip_skipped_for_turns(bytes: u64) {
    CONTIG_FLIP_SKIPPED_FOR_TURNS_BYTES.fetch_add(bytes, Relaxed);
}

#[inline]
pub(crate) fn record_wb_skipped_for_turns(bytes: u64) {
    CONTIG_WB_SKIPPED_FOR_TURNS_BYTES.fetch_add(bytes, Relaxed);
}

#[inline]
pub(crate) fn record_whole_fh_bytes(bytes: u64) {
    CONTIG_WHOLE_FH_BYTES.fetch_add(bytes, Relaxed);
    CONTIG_DIRTY_RANGE_BYTES.fetch_add(bytes, Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LastingCopyStats {
    pub(crate) whole_bytes: u64,
    pub(crate) incremental_bytes: u64,
    pub(crate) skipped_clean_bytes: u64,
    pub(crate) initial_seed_bytes: u64,
    pub(crate) diff_bytes_copied: u64,
    pub(crate) diff_bytes_skipped: u64,
    pub(crate) diff_forced_pages: u64,
}

#[inline]
pub(crate) fn record_lasting_stats(stats: LastingCopyStats) {
    if stats.whole_bytes != 0 {
        CONTIG_WHOLE_LASTING_BYTES.fetch_add(stats.whole_bytes, Relaxed);
        CONTIG_DIRTY_RANGE_BYTES.fetch_add(stats.whole_bytes, Relaxed);
    }
    if stats.incremental_bytes != 0 {
        CONTIG_LASTING_INCREMENTAL_BYTES.fetch_add(stats.incremental_bytes, Relaxed);
        CONTIG_DIRTY_RANGE_BYTES.fetch_add(stats.incremental_bytes, Relaxed);
    }
    if stats.skipped_clean_bytes != 0 {
        CONTIG_LASTING_SKIPPED_CLEAN_BYTES.fetch_add(stats.skipped_clean_bytes, Relaxed);
    }
    if stats.initial_seed_bytes != 0 {
        CONTIG_LASTING_INITIAL_SEED_BYTES.fetch_add(stats.initial_seed_bytes, Relaxed);
    }
    if stats.diff_bytes_copied != 0 {
        CONTIG_LASTING_DIFF_BYTES_COPIED.fetch_add(stats.diff_bytes_copied, Relaxed);
    }
    if stats.diff_bytes_skipped != 0 {
        CONTIG_LASTING_DIFF_BYTES_SKIPPED.fetch_add(stats.diff_bytes_skipped, Relaxed);
    }
    if stats.diff_forced_pages != 0 {
        CONTIG_LASTING_DIFF_FORCED_PAGES.fetch_add(stats.diff_forced_pages, Relaxed);
    }
}

/// Logs a single 10s periodic `fn2_mem3_contig_stats` INFO breakdown with
/// per-interval deltas so Stage 0 / `ETW infgpu` can verify zero double-copying.
pub(crate) fn maybe_log_contig_stage0(win: &ContiguousWindow, turns_snapshots: u64) {
    flush_contig_tls_stats();
    let now_ms = CONTIG_LOG_EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let prev = LAST_CONTIG_LOG_MS.load(Relaxed);
    if now_ms.saturating_sub(prev) < CONTIG_STAGE0_LOG_INTERVAL_MS {
        return;
    }
    if LAST_CONTIG_LOG_MS
        .compare_exchange(prev, now_ms, Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let clwb_writeback_bytes = CONTIG_CLWB_WRITEBACK_BYTES.swap(0, Relaxed);
    let clwb_other_event_bytes = CONTIG_CLWB_OTHER_EVENT_BYTES.swap(0, Relaxed);
    let clwb_calls = CONTIG_CLWB_CALLS.swap(0, Relaxed);
    let flip_skipped_for_turns_bytes = CONTIG_FLIP_SKIPPED_FOR_TURNS_BYTES.swap(0, Relaxed);
    let wb_skipped_for_turns_bytes = CONTIG_WB_SKIPPED_FOR_TURNS_BYTES.swap(0, Relaxed);
    let whole_fh_bytes = CONTIG_WHOLE_FH_BYTES.swap(0, Relaxed);
    let whole_lasting_bytes = CONTIG_WHOLE_LASTING_BYTES.swap(0, Relaxed);
    let lasting_incremental_bytes = CONTIG_LASTING_INCREMENTAL_BYTES.swap(0, Relaxed);
    let lasting_skipped_clean_bytes = CONTIG_LASTING_SKIPPED_CLEAN_BYTES.swap(0, Relaxed);
    let lasting_initial_seed_bytes = CONTIG_LASTING_INITIAL_SEED_BYTES.swap(0, Relaxed);
    let lasting_diff_bytes_copied = CONTIG_LASTING_DIFF_BYTES_COPIED.swap(0, Relaxed);
    let lasting_diff_bytes_skipped = CONTIG_LASTING_DIFF_BYTES_SKIPPED.swap(0, Relaxed);
    let lasting_diff_forced_pages = CONTIG_LASTING_DIFF_FORCED_PAGES.swap(0, Relaxed);
    let lasting_clean_fast_skips = CONTIG_LASTING_CLEAN_FAST_SKIPS.swap(0, Relaxed);
    let tls_epoch_clean_skips = CONTIG_TLS_EPOCH_CLEAN_SKIPS.swap(0, Relaxed);
    let wc_sfences_elided = CONTIG_WC_SFENCES_ELIDED.swap(0, Relaxed);
    let wc_sfences_emitted = CONTIG_WC_SFENCES_EMITTED.swap(0, Relaxed);
    let rebar_direct_bytes = CONTIG_REBAR_DIRECT_BYTES.swap(0, Relaxed);
    let dirty_range_bytes = CONTIG_DIRTY_RANGE_BYTES.swap(0, Relaxed);
    let ipi_avoided = CONTIG_IPI_AVOIDED.swap(0, Relaxed);
    let ipi_calls = CONTIG_IPI_CALLS.load(Relaxed);
    let draw92_deduped = CONTIG_DRAW92_DEDUPED.swap(0, Relaxed);
    let lastings_skipped = lasting_clean_fast_skips;
    let stream_copy_wc_avx512_active = wc_stream_avx512_active();
    tracing::info!(
        interval_ms = now_ms.saturating_sub(prev),
        clwb_writeback_bytes,
        clwb_other_event_bytes,
        clwb_calls,
        flip_skipped_for_turns_bytes,
        wb_skipped_for_turns_bytes,
        whole_fh_bytes,
        whole_lasting_bytes,
        lasting_incremental_bytes,
        lasting_skipped_clean_bytes,
        lasting_initial_seed_bytes,
        lasting_diff_bytes_copied,
        lasting_diff_bytes_skipped,
        lasting_diff_forced_pages,
        lasting_clean_fast_skips,
        lastings_skipped,
        tls_epoch_clean_skips,
        wc_sfences_elided,
        wc_sfences_emitted,
        clwb_sfences = wc_sfences_emitted,
        rebar_direct_bytes,
        dirty_range_bytes,
        ipi_avoided,
        ipi_calls,
        draw92_deduped,
        stream_copy_wc_avx512_active,
        whole_retries = win.cached.as_ref().map_or(0, CachedSplit::retries),
        cached_direct_wc = !win.cached_cpu_ptr.is_null(),
        spill_margin_mib = crate::cardmem::adaptive_spill_margin() >> 20,
        turns_snapshots,
        "fn2_mem3_contig_stats"
    );
}

/// Streams a contiguous run of 64-byte `lasting_diff` lines into a 32-byte-aligned
/// write-combined destination via AVX2 non-temporal stores (`vmovntdq`).
///
/// # Safety
/// `dst_run` must be 32-byte aligned, valid for writes across
/// `line_updates.len() * 64` bytes, and must not alias `line_updates`. Caller
/// must ensure AVX2 is supported and issue one trailing `_mm_sfence()` after
/// completing the diff payload.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_line_run_avx2(dst_run: *mut u8, line_updates: &[(usize, [u8; 64])]) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_stream_si256};
    debug_assert_eq!((dst_run as usize) & 31, 0);
    for (k, (_, line)) in line_updates.iter().enumerate() {
        let src = line.as_ptr();
        // SAFETY: caller guarantees `dst_run` is 32-byte aligned and writable for
        // `line_updates.len() * 64` non-overlapping bytes; adding `k * 64` and `32`
        // preserves 32-byte alignment for both `vmovntdq` halves.
        unsafe {
            let dst = dst_run.add(k * 64);
            let lo = _mm256_loadu_si256(src.cast());
            let hi = _mm256_loadu_si256(src.add(32).cast());
            _mm256_stream_si256(dst.cast(), lo);
            _mm256_stream_si256(dst.add(32).cast(), hi);
        }
    }
}

/// Writes sorted `lasting_diff` 64-byte `line_updates` (coalescing contiguous
/// runs and using AVX2 non-temporal `vmovntdq` stores on 32-byte-aligned WC
/// destinations) and optional `tail_update` into `dst_base[..max_len]` without
/// issuing per-span `_mm_sfence()` (`NS3-2.1`). Callers targeting WC/ReBAR
/// memory must emit one single trailing `_mm_sfence()` after this returns (see
/// [`ContiguousWindow::whole_lasting_copy_diff_payload`]).
///
/// # Safety
/// `dst_base` must be valid for writes across `0..max_len` and must not alias
/// `line_updates` or `tail_update`.
pub(crate) unsafe fn write_diff_payload_to_wc(
    dst_base: *mut u8,
    max_len: usize,
    line_updates: &[(usize, [u8; 64])],
    tail_update: Option<&(usize, Vec<u8>)>,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    let use_avx2_nt = std::is_x86_feature_detected!("avx2");
    let mut copied = 0usize;
    let mut i = 0usize;
    while i < line_updates.len() {
        let start_off = line_updates[i].0;
        if start_off >= max_len {
            break;
        }
        let mut j = i + 1;
        while j < line_updates.len()
            && line_updates[j].0 == start_off + (j - i) * 64
            && start_off + (j - i + 1) * 64 <= max_len
        {
            j += 1;
        }
        let run_lines = j - i;
        let run_bytes = run_lines * 64;
        if start_off + run_bytes <= max_len {
            // SAFETY: caller guarantees `dst_base[0..max_len]` is writable and disjoint.
            unsafe {
                let dst_run = dst_base.add(start_off);
                #[cfg(target_arch = "x86_64")]
                let streamed = if use_avx2_nt && ((dst_run as usize) & 31) == 0 {
                    // SAFETY: `dst_run` is 32-byte aligned, writable for `run_bytes`,
                    // disjoint from `line_updates`, and AVX2 support was verified above.
                    stream_line_run_avx2(dst_run, &line_updates[i..j]);
                    true
                } else {
                    false
                };
                #[cfg(not(target_arch = "x86_64"))]
                let streamed = false;
                if !streamed {
                    let mut k = 0usize;
                    while k < run_lines {
                        std::ptr::copy_nonoverlapping(
                            line_updates[i + k].1.as_ptr(),
                            dst_run.add(k * 64),
                            64,
                        );
                        k += 1;
                    }
                }
            }
            copied = copied.saturating_add(run_bytes);
        }
        i = j;
    }
    if let Some((off, tail)) = tail_update
        && *off < max_len
    {
        let n = tail.len().min(max_len - *off);
        // SAFETY: caller guarantees `dst_base[0..max_len]` is writable and disjoint.
        unsafe {
            std::ptr::copy_nonoverlapping(tail.as_ptr(), dst_base.add(*off), n);
        }
        copied = copied.saturating_add(n);
    }
    copied
}

/// Dedicated VRAM threshold (`8.5 GiB`) strictly above which contiguous-window
/// backing heaps are pinned with `Priority::Critical` (`NS3-8.2 #2`, clean-room).
/// Leaves `<= 8.5 GiB` GPUs exempt so RT/swapchain heaps are never starved under
/// WDDM pressure.
const CONTIGUOUS_PIN_VRAM_MIN_BYTES: u64 = (8 << 30) + (512 << 20);

/// Returns `true` strictly when adapter dedicated VRAM exceeds `8.5 GiB`.
#[inline]
pub(crate) const fn should_pin_contiguous_heap(adapter_vram_bytes: u64) -> bool {
    adapter_vram_bytes > CONTIGUOUS_PIN_VRAM_MIN_BYTES
}

/// Marker file storing PCIe crawl auto-demotion state for the active GPU/driver/OS.
const CRAWL_MARKER_FILE: &str = "pcie-crawl-copies.txt";
/// Sustained GPU frame duration (ms) indicating pathological PCIe `GPU_UPLOAD` reads.
const CRAWL_GPU_MS: f64 = 250.0;
/// Upper duration cap (ms) guarding against TDR hangs / driver resets.
const CRAWL_TDR_GUARD_MS: f64 = 10_000.0;
/// Consecutive in-world frames required before persisting a crawl marker.
const CRAWL_SUSTAINED_FRAMES: u32 = 8;

/// Persisted state in [`CRAWL_MARKER_FILE`] (`09-darner b7473f47` concept).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CrawlNote {
    /// Demote the contiguous `GPU_UPLOAD` split to the copy path on next launch.
    Copies,
    /// Crawling persisted on the copy path too; stop forcing copies until GPU/driver/OS changes.
    NoUse,
}

impl CrawlNote {
    const fn word(self) -> &'static str {
        match self {
            Self::Copies => "copies",
            Self::NoUse => "no use",
        }
    }

    fn parse(text: &str, pc_key: &str) -> Option<Self> {
        let (word, rest) = text.trim_end().split_once(": ")?;
        if rest != pc_key {
            return None;
        }
        match word {
            "copies" => Some(Self::Copies),
            "no use" => Some(Self::NoUse),
            _ => None,
        }
    }

    fn format_marker(self, pc_key: &str) -> String {
        format!("{}: {pc_key}\n", self.word())
    }

    const fn next_after_crawl(
        demoted_by_note: bool,
        direct_upload_active: bool,
        before: Option<Self>,
    ) -> Option<Self> {
        if demoted_by_note {
            Some(Self::NoUse)
        } else if direct_upload_active && before.is_none() {
            Some(Self::Copies)
        } else {
            None
        }
    }
}

/// Sustained-frame PCIe crawl state machine rejecting transient spikes,
/// non-world frames, precompile, bench runs, and TDR hangs (`> 10_000 ms`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CrawlDetector {
    streak: u32,
    triggered: bool,
}

impl CrawlDetector {
    const fn new() -> Self {
        Self { streak: 0, triggered: false }
    }

    fn observe(
        &mut self,
        gpu_ms: f64,
        in_world: bool,
        precompiling: bool,
        bench_mode: bool,
        direct_or_demoted: bool,
    ) -> bool {
        // Range check inherently rejects `NaN`, `< 250 ms`, `+inf`, and `> 10_000 ms` TDR spikes.
        let in_crawl_band = gpu_ms >= CRAWL_GPU_MS && gpu_ms <= CRAWL_TDR_GUARD_MS;
        if !in_world || precompiling || bench_mode || !direct_or_demoted || !in_crawl_band {
            self.streak = 0;
            return false;
        }
        if self.triggered {
            return false;
        }
        self.streak = self.streak.saturating_add(1);
        if self.streak >= CRAWL_SUSTAINED_FRAMES {
            self.triggered = true;
            return true;
        }
        false
    }
}

fn format_crawl_pc_key(adapter_name: &str, driver_version: &str, os_build: u32) -> String {
    let clean = |s: &str| s.replace(['\r', '\n'], " ").trim().to_owned();
    format!("{}, driver {}, Windows {os_build}", clean(adapter_name), clean(driver_version))
}

fn crawl_marker_path() -> Option<std::path::PathBuf> {
    crate::shader_cache::dir()
        .or_else(|| std::env::var_os("LARP_CACHE_DIR").map(std::path::PathBuf::from))
        .or_else(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|p| std::path::PathBuf::from(p).join("ButterCream"))
        })
        .map(|d| d.join(CRAWL_MARKER_FILE))
}

fn read_crawl_note(path: &std::path::Path, pc_key: &str) -> Option<CrawlNote> {
    let text = std::fs::read_to_string(path).ok()?;
    CrawlNote::parse(&text, pc_key)
}

fn write_crawl_note(
    path: &std::path::Path,
    note: CrawlNote,
    pc_key: &str,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(path, note.format_marker(pc_key))
}

#[cfg(windows)]
fn windows_os_build() -> u32 {
    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(
            lp_version_information: *mut windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW,
        ) -> i32;
    }
    // SAFETY: POD Win32 struct zero-initialized before setting `dwOSVersionInfoSize`.
    let mut info: windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW =
        unsafe { std::mem::zeroed() };
    info.dwOSVersionInfoSize =
        std::mem::size_of::<windows_sys::Win32::System::SystemInformation::OSVERSIONINFOW>() as u32;
    // SAFETY: sized `OSVERSIONINFOW` struct passed to `RtlGetVersion`.
    if unsafe { RtlGetVersion(&mut info) } < 0 {
        0
    } else {
        info.dwBuildNumber
    }
}

#[cfg(not(windows))]
fn windows_os_build() -> u32 {
    0
}

fn query_crawl_pc_key(host: &crate::host::Host) -> String {
    #[cfg(windows)]
    let (name, driver) = match host.adapter() {
        Some(adapter) => {
            // SAFETY: plain read-only DXGI adapter description query.
            let name = unsafe { adapter.GetDesc1() }
                .ok()
                .map(|d| {
                    let end = d
                        .Description
                        .iter()
                        .position(|&c| c == 0)
                        .unwrap_or(d.Description.len());
                    String::from_utf16_lossy(&d.Description[..end])
                })
                .unwrap_or_else(|| "unknown".to_owned());
            // SAFETY: queries the UMD driver package version for `IDXGIDevice` on this adapter.
            let driver = unsafe {
                adapter.CheckInterfaceSupport(&windows::Win32::Graphics::Dxgi::IDXGIDevice::IID)
            }
            .ok()
            .map(|v| {
                let v = v as u64;
                format!(
                    "{}.{}.{}.{}",
                    (v >> 48) & 0xffff,
                    (v >> 32) & 0xffff,
                    (v >> 16) & 0xffff,
                    v & 0xffff
                )
            })
            .unwrap_or_else(|| "unknown".to_owned());
            (name, driver)
        }
        None => ("unknown".to_owned(), "unknown".to_owned()),
    };
    #[cfg(not(windows))]
    let (name, driver) = {
        let _ = host;
        ("unknown".to_owned(), "unknown".to_owned())
    };
    format_crawl_pc_key(&name, &driver, windows_os_build())
}

fn is_bench_env() -> bool {
    static BENCH: OnceLock<bool> = OnceLock::new();
    *BENCH.get_or_init(|| {
        std::env::var("LARP_BENCH")
            .ok()
            .is_some_and(|v| !v.trim().is_empty())
    })
}

static CRAWL_PC_KEY: OnceLock<String> = OnceLock::new();
static CRAWL_DEMOTED: AtomicBool = AtomicBool::new(false);
static CRAWL_DIRECT_ACTIVE: AtomicBool = AtomicBool::new(false);
static CRAWL_ENV_OVERRIDE: AtomicBool = AtomicBool::new(false);
static CRAWL_DETECTOR: Mutex<CrawlDetector> = Mutex::new(CrawlDetector::new());

/// Records one completed GPU frame duration (in milliseconds) for sustained
/// PCIe crawl auto-demotion (`NS3-8.2 #1`, `09-darner b7473f47`).
///
/// Guards against loading/menus (`!in_world`), precompile (`world_drawn_for().is_none()`),
/// `LARP_BENCH` runs, explicit `LARP_CONTIGUOUS_GFX_HEAP` overrides, and TDR spikes
/// (`> 10_000 ms`). Invoked from `crates/larp-gpu/src/reflex.rs::observe_cpu_bound_from_latency`
/// right beside `present_pacer::note_hw_gpu_us` with `crate::hdr::world_drawn_for().is_some()`.
pub(crate) fn note_gpu_frame_ms(gpu_ms: f64, in_world: bool) {
    if CRAWL_ENV_OVERRIDE.load(Relaxed) {
        return;
    }
    let demoted = CRAWL_DEMOTED.load(Relaxed);
    let direct = CRAWL_DIRECT_ACTIVE.load(Relaxed);
    let precompiling = crate::hdr::world_drawn_for().is_none();
    let bench_mode = is_bench_env();
    let triggered = CRAWL_DETECTOR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe(gpu_ms, in_world, precompiling, bench_mode, direct || demoted);
    if !triggered {
        return;
    }
    let Some(pc_key) = CRAWL_PC_KEY.get() else {
        return;
    };
    let Some(path) = crawl_marker_path() else {
        return;
    };
    let before = read_crawl_note(&path, pc_key);
    let Some(next) = CrawlNote::next_after_crawl(demoted, direct, before) else {
        return;
    };
    if let Err(err) = write_crawl_note(&path, next, pc_key) {
        tracing::warn!(%err, path = %path.display(), gpu_ms, "heapfeed: PCIe crawl detected but failed to persist marker");
        return;
    }
    match next {
        CrawlNote::Copies => tracing::warn!(
            pc_key = %pc_key,
            path = %path.display(),
            gpu_ms,
            sustained_frames = CRAWL_SUSTAINED_FRAMES,
            "heapfeed: sustained >=250 ms GPU frame crawl on GPU_UPLOAD; auto-demoting to copy path on next launch"
        ),
        CrawlNote::NoUse => tracing::warn!(
            pc_key = %pc_key,
            path = %path.display(),
            gpu_ms,
            sustained_frames = CRAWL_SUSTAINED_FRAMES,
            "heapfeed: sustained >=250 ms GPU frame crawl persisted on copy path too; clearing demotion on next launch"
        ),
    }
}

/// Pure hardware-tier policy resolver for `LARP_CONTIGUOUS_GFX_HEAP`:
/// - Explicit `=1|on|true|yes` -> enabled when `gpu_upload_supported`.
/// - Explicit `=0|off|false|no` -> disabled.
/// - Unset / `auto` -> enabled on any full-ReBAR GPU (`gpu_upload_supported && adapter_vram_bytes > 0`)
///   unless `crawl_demoted` is true for this GPU/driver/OS.
#[inline]
pub(crate) fn resolve_contiguous_heap_policy_with_crawl(
    val: Option<&str>,
    adapter_vram_bytes: u64,
    gpu_upload_supported: bool,
    crawl_demoted: bool,
) -> bool {
    if !gpu_upload_supported {
        return false;
    }
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => !crawl_demoted && adapter_vram_bytes > 0,
    }
}

/// Pure hardware-tier policy resolver for `LARP_CONTIGUOUS_GFX_HEAP`:
/// - Explicit `=1|on|true|yes` -> enabled when `gpu_upload_supported`.
/// - Explicit `=0|off|false|no` -> disabled.
/// - Unset / `auto` -> enabled on any full-ReBAR GPU (`gpu_upload_supported && adapter_vram_bytes > 0`),
///   disabled when `!gpu_upload_supported` or `adapter_vram_bytes == 0`.
#[inline]
pub(crate) fn resolve_contiguous_heap_policy(
    val: Option<&str>,
    adapter_vram_bytes: u64,
    gpu_upload_supported: bool,
) -> bool {
    resolve_contiguous_heap_policy_with_crawl(val, adapter_vram_bytes, gpu_upload_supported, false)
}

/// `LARP_CONTIGUOUS_GFX_HEAP` (`NS3-2.1` / `FN2-MEM.3`, **full-ReBAR auto-ON**):
/// enables the contiguous 4 GiB `CreateReservedResource` `120 MiB ReBAR / 100 MiB
/// cached-RAM clwb/turns` graphics heap split on any full-ReBAR GPU (`rebar && vram > 0`)
/// by default (`8 GB` Blackwell `+3.1%` FPS, `-285..-650 MiB` `card_pool`, `0` IPIs;
/// `12 GB` RTX 3080 Ti Wave 8.3 quiet `ETW infgpu` A-B-A-B w/ `LARP_DIRECT_LASTING_DIFF`:
/// `+0.60 FPS`, Total CPU `-9.7%`, Host CPU `-10.9%`, `larp_read_in_place -48%`).
/// Explicit `=0|off|false|no` remains the 1-release burn-in kill-switch; `!rebar`,
/// `vram == 0`, and persisted PCIe crawl markers stay OFF. Does not latch before `Host` initializes.
pub fn contiguous_gfx_heap_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let Some(host) = crate::host::host_if_initialized() else {
        return resolve_contiguous_heap_policy(
            std::env::var("LARP_CONTIGUOUS_GFX_HEAP").ok().as_deref(),
            0,
            true,
        );
    };
    let vram = host.adapter_memory();
    let rebar = host.gpu_upload_supported();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_CONTIGUOUS_GFX_HEAP").ok();
        let explicit = matches!(
            raw.as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "on" | "true" | "yes" | "0" | "off" | "false" | "no")
        );
        let pc_key = query_crawl_pc_key(host);
        let marker_path = crawl_marker_path();
        let note = marker_path.as_deref().and_then(|p| read_crawl_note(p, &pc_key));
        let crawl_demoted = !explicit && rebar && note == Some(CrawlNote::Copies);
        let _ = CRAWL_PC_KEY.set(pc_key.clone());
        CRAWL_ENV_OVERRIDE.store(explicit, Relaxed);
        CRAWL_DEMOTED.store(crawl_demoted, Relaxed);
        let on = resolve_contiguous_heap_policy_with_crawl(
            raw.as_deref(),
            vram,
            rebar,
            crawl_demoted,
        );
        CRAWL_DIRECT_ACTIVE.store(on, Relaxed);
        if crawl_demoted {
            tracing::warn!(
                pc_key = %pc_key,
                marker = %marker_path.as_deref().map_or_else(|| "none".to_owned(), |p| p.display().to_string()),
                "heapfeed: PCIe crawl marker active; auto-demoting contiguous GPU_UPLOAD split to copy path for this GPU/driver/OS (LARP_CONTIGUOUS_GFX_HEAP=1 overrides)"
            );
        }
        tracing::info!(
            on,
            vram_mb = vram >> 20,
            gpu_upload_supported = rebar,
            crawl_demoted,
            env_override = raw.as_deref().unwrap_or("auto"),
            "heapfeed: contiguous 4 GiB CreateReservedResource 120/100 MiB split (LARP_CONTIGUOUS_GFX_HEAP; auto ON all full-ReBAR GPUs, OFF non-ReBAR/unknown-VRAM/crawl-demoted, =0 kill-switch/=1 override)"
        );
        on
    })
}

/// Hard safety boundary check guaranteeing `[from, to)` stays strictly inside
/// `[title_start, title_start + rebar_bytes)` with `rebar_bytes <= 120 MiB`
/// (`REBAR_SPLIT_BYTES`), so upper `[120, 220 MiB)` CPU-read RAM can NEVER be
/// touched via `WRITE_COMBINE` ReBAR (`649 ns`/word PCIe read cliff).
#[inline]
pub(crate) const fn validate_rebar_bounds(
    title_start: u64,
    rebar_bytes: u64,
    from: usize,
    to: usize,
) -> bool {
    if rebar_bytes == 0 || rebar_bytes > REBAR_SPLIT_BYTES || from >= to {
        return false;
    }
    let Some(rebar_end) = title_start.checked_add(rebar_bytes) else {
        return false;
    };
    (from as u64) >= title_start && (to as u64) <= rebar_end
}

/// Note (`NS3-2.1` Bucket-4 tombstone): `LARP_CONTIGUOUS_LASTING_INCREMENTAL`
/// (`clwb`-only `LASTING` dirty-granule skipping) was retired after 5-arm visual
/// bisection on `89da13a3` proved RAGE mutates `LASTING` (`gpupool`) via plain
/// CPU stores without per-write `clwb`s while `turns.rs` suppresses `frame_done`
/// `WriteBack` over `LASTING` (`wb_skipped == whole_fh + lasting_skipped` to
/// the exact byte!), freezing post-boot `LASTING` buffers at frame 0 (black
/// Lucia skin/shorts in `vg_sx2k_lucia_hair` and wrong interior prop tints in
/// `vg_gh69`/`vg_gh70`). `whole_lasting_copy()` now always streams `LASTING`
/// through zero-IPI coalesced AVX2 `vmovntdq` `whole_copy()`.

/// Computes `(rebar_bytes, cached_bytes)` rounded cleanly to `GRANULE` (64 KiB)
/// for a graphics heap of length `total_len`.
pub(crate) const fn split_lengths(total_len: u64) -> (u64, u64) {
    let aligned = (total_len + (GRANULE - 1)) & !(GRANULE - 1);
    let rebar = if aligned < REBAR_SPLIT_BYTES { aligned } else { REBAR_SPLIT_BYTES };
    let cached = aligned.saturating_sub(rebar);
    (rebar, cached)
}

/// A tile allocation returned to be unmapped to NULL strictly before freeing its
/// backing heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RetiredTile {
    pub(crate) granule: u64,
    pub(crate) heap: u32,
    pub(crate) tile: u32,
}

/// Pure-Rust 6-frame granule lifetime tracker with mandatory double-leave UAF
/// guard (`121-cointosser` `space.rs:1044`).
#[derive(Default)]
pub(crate) struct GranuleTracker {
    held: HashMap<u64, u32>,
    places: HashMap<u64, (u32, u32)>,
    leaving: VecDeque<(u64, u64)>,
    left: HashMap<u64, u64>,
    free: BTreeSet<(u32, u32)>,
    heap_used: Vec<u32>,
    empty_heaps: VecDeque<(u64, u32)>,
    double_leave_saved: u64,
}

impl GranuleTracker {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Registers a new backing heap whose `tile_count` tiles are free to allocate.
    pub(crate) fn add_heap(&mut self, tile_count: u32) -> u32 {
        let id = self.heap_used.len() as u32;
        self.heap_used.push(0);
        for t in 0..tile_count {
            self.free.insert((id, t));
        }
        id
    }

    /// Pins granule `g` (allocating a tile if unmapped). Returns `Some((heap, tile))`
    /// if a new tile mapping must be submitted to the window.
    pub(crate) fn hold(&mut self, g: u64) -> Option<(u32, u32)> {
        *self.held.entry(g).or_default() += 1;
        if self.places.contains_key(&g) {
            return None;
        }
        let tile = self.free.pop_first()?;
        self.places.insert(g, tile);
        if let Some(used) = self.heap_used.get_mut(tile.0 as usize) {
            *used += 1;
        }
        Some(tile)
    }

    /// Releases one holder of granule `g` at frame `now`. When the last holder
    /// leaves, records `(now, g)` in `leaving` and overwrites `left[g] = now`
    /// so any earlier queue entry for `g` is rejected by the double-leave guard.
    pub(crate) fn let_go(&mut self, g: u64, now: u64) {
        let Some(cnt) = self.held.get_mut(&g) else {
            return;
        };
        *cnt -= 1;
        if *cnt == 0 {
            self.held.remove(&g);
            self.leaving.push_back((now, g));
            self.left.insert(g, now);
        }
    }

    /// Advances to frame `now`, returning `(tiles_to_unmap_null, empty_heap_ids)`.
    /// Backing heaps MUST NOT be dropped until `tiles_to_unmap_null` are unmapped
    /// to `D3D12_TILE_RANGE_FLAG_NULL` and the mapper fence has completed.
    pub(crate) fn advance_frame(&mut self, now: u64) -> (Vec<RetiredTile>, Vec<u32>) {
        let mut to_unmap = Vec::new();
        while let Some(&(since, g)) = self.leaving.front() {
            if since + FRAMES_BEFORE_FREE > now {
                break;
            }
            self.leaving.pop_front();
            // Mandatory 6-frame granule double-leave UAF guard (`space.rs:1044`):
            // if `g` was re-held and left again after `since`, an older frame's
            // queue entry sits ahead of the newer timestamp; skip it so live
            // inflight command lists never read recycled/unmapped tiles.
            if self.left.get(&g) != Some(&since) {
                self.double_leave_saved += 1;
                GRANULE_DOUBLE_LEAVE_SAVED.fetch_add(1, Relaxed);
                continue;
            }
            self.left.remove(&g);
            if !self.held.contains_key(&g)
                && let Some((heap, tile)) = self.places.remove(&g)
            {
                if let Some(used) = self.heap_used.get_mut(heap as usize) {
                    *used = used.saturating_sub(1);
                    if *used == 0 {
                        self.empty_heaps.push_back((now, heap));
                    }
                }
                to_unmap.push(RetiredTile { granule: g, heap, tile });
            }
        }
        let mut retired_heaps = Vec::new();
        while let Some(&(empty_since, heap)) = self.empty_heaps.front() {
            if empty_since + FRAMES_BEFORE_FREE > now {
                break;
            }
            self.empty_heaps.pop_front();
            if self.heap_used.get(heap as usize).copied() == Some(0) {
                retired_heaps.push(heap);
            }
        }
        (to_unmap, retired_heaps)
    }

    /// Returns tiles to the free list ONLY after `UpdateTileMappings(NULL)` has
    /// completed on the GPU fence.
    pub(crate) fn recycle_unmapped(&mut self, unmapped: &[RetiredTile]) {
        for r in unmapped {
            self.free.insert((r.heap, r.tile));
        }
    }

    pub(crate) fn double_leave_saved(&self) -> u64 {
        self.double_leave_saved
    }

    #[cfg(test)]
    pub(crate) fn is_mapped(&self, g: u64) -> bool {
        self.places.contains_key(&g)
    }
}

/// Cache-line-isolated per-64-KiB-granule generation counter (`121-cointosser`
/// `cached.rs` ordering): eliminates false sharing between adjacent granules
/// without issuing OS-wide `FlushProcessWriteBuffers()` IPIs on bulk copies.
#[repr(align(64))]
struct PieceSlot(AtomicU32);

/// RAII counter indicating one or more bulk `whole_*` copy passes are active.
/// Paired asymmetrically (Dekker) with `TlsEpochTable::guard_dekker` in
/// [`CachedSplit::written_back_with_nt`] so the `~4.5M/10s` `clwb`/`draw92`
/// fast path skips all `pieces[]` cache-line writes when `whole_active == 0`
/// and bumps touched `pieces[]` atomically (`SeqCst` before + `Release` after)
/// whenever any bulk copy is active.
struct WholeActiveCounterGuard<'a>(&'a AtomicU32);

impl<'a> WholeActiveCounterGuard<'a> {
    #[inline]
    fn enter(counter: &'a AtomicU32) -> Self {
        counter.fetch_add(1, SeqCst);
        Self(counter)
    }
}

impl Drop for WholeActiveCounterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Release);
    }
}

#[derive(Default)]
struct WholeScratch {
    pending: Vec<(usize, usize, usize)>,
    befores: Vec<u32>,
    coalesced: Vec<(usize, usize)>,
    next_pending: Vec<(usize, usize, usize)>,
}

thread_local! {
    static WHOLE_SCRATCH: RefCell<WholeScratch> = RefCell::new(WholeScratch::default());
}

fn with_whole_scratch<R>(f: impl FnOnce(&mut WholeScratch) -> R) -> R {
    WHOLE_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            f(&mut guard)
        } else {
            let mut fallback = WholeScratch::default();
            f(&mut fallback)
        }
    })
}

/// Cached host-RAM tracker for the upper `100 MiB` split (`121-cointosser` `cached.rs`):
/// tracks per-recorder zero-IPI TLS sequence epochs + per-64-KiB-granule
/// generation counters so concurrent `clwb` announcements always beat bulk
/// `FRAME_DONE` (`written_back_whole`) copies with a single trailing `_mm_mfence`
/// per pass (zero per-64-KiB fences and zero `FlushProcessWriteBuffers()` IPIs).
pub(crate) struct CachedSplit {
    own_start: usize,
    len: usize,
    epochs: Box<TlsEpochTable>,
    /// Active bulk `whole_*` pass count (cache-line isolated so the hot
    /// `written_back_with_nt` fast path reads a clean shared L1D line).
    whole_active: CachePadded<AtomicU32>,
    pieces: Box<[PieceSlot]>,
    again: AtomicU64,
}

impl CachedSplit {
    pub(crate) fn new(own_start: usize, len: usize) -> Self {
        let blocks = len.div_ceil(GRANULE as usize).max(1);
        let pieces = (0..blocks).map(|_| PieceSlot(AtomicU32::new(0))).collect();
        Self {
            own_start,
            len,
            epochs: Box::new(TlsEpochTable::new()),
            whole_active: CachePadded(AtomicU32::new(0)),
            pieces,
            again: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn inside(&self, at: usize, bytes: usize) -> Option<(usize, usize)> {
        let end = self.own_start.saturating_add(self.len);
        let from = at.max(self.own_start);
        let to = at.saturating_add(bytes).min(end);
        (from < to).then(|| (from - self.own_start, to - from))
    }

    /// Records a targeted `clwb` / `draw92` write inside `[own_start, own_start + len)`:
    /// - Brackets the write in this thread's zero-IPI `CachePadded` TLS Dekker
    ///   epoch (`odd` -> write -> `even`, thread-private L1D line, `0` kernel IPIs).
    /// - Fast-skips `pieces[]` completely when `whole_active == 0` (zero `110 KiB`
    ///   cache thrashing on steady-state `clwb`), and atomically bumps touched
    ///   `pieces[]` (`SeqCst` before + `Release` after `copy`) whenever a bulk
    ///   `whole_*` pass is active so concurrent `whole_*` retries ONLY overlapping
    ///   granules (zero false retries from unrelated writers!).
    pub(crate) fn written_back_with_nt(
        &self,
        at: usize,
        bytes: usize,
        copy: impl FnOnce(usize, usize) -> bool,
    ) -> bool {
        let Some((off, n)) = self.inside(at, bytes) else {
            return false;
        };
        let slot = current_tls_epoch_slot();
        let _epoch = self.epochs.guard_dekker(slot);
        let active = self.whole_active.0.load(Acquire) != 0;
        let (first, last) = if active {
            let first = off / GRANULE as usize;
            let last = (off + n - 1) / GRANULE as usize;
            for p in &self.pieces[first..=last] {
                p.0.fetch_add(1, SeqCst);
            }
            (first, last)
        } else {
            (0, 0)
        };
        let did_nt = copy(off, n);
        if active || self.whole_active.0.load(Acquire) != 0 {
            let (f, l) = if active {
                (first, last)
            } else {
                (off / GRANULE as usize, (off + n - 1) / GRANULE as usize)
            };
            for p in &self.pieces[f..=l] {
                p.0.fetch_add(1, Release);
            }
        }
        record_clwb_bytes_tls(n as u64, did_nt);
        true
    }

    /// Convenience wrapper over [`Self::written_back_with_nt`] when `copy` does
    /// not emit non-temporal streaming stores.
    pub(crate) fn written_back_with(
        &self,
        at: usize,
        bytes: usize,
        copy: impl FnOnce(usize, usize),
    ) -> bool {
        self.written_back_with_nt(at, bytes, |off, n| {
            copy(off, n);
            false
        })
    }

    /// Zero-allocation direct-WC bulk copy path (per-granule callback) using the
    /// 32-slot `CachePadded` TLS sequence epoch table + Dekker `whole_active`:
    /// executes **zero** per-64-KiB `_mm_mfence()`s inside the granule loop
    /// (only one trailing `_mm_mfence()` per pass), and terminates immediately
    /// (`0` retries) when concurrent `clwb` writers touched only unrelated granules.
    #[cfg(test)]
    pub(crate) fn whole_direct_with(
        &self,
        at: usize,
        bytes: usize,
        mut copy: impl FnMut(usize, usize),
    ) -> usize {
        let Some((off, n)) = self.inside(at, bytes) else {
            return 0;
        };
        CONTIG_IPI_AVOIDED.fetch_add(1, Relaxed);
        let _whole = WholeActiveCounterGuard::enter(&self.whole_active.0);
        let my_slot = current_tls_epoch_slot();
        let end = off + n;
        let copied_total = with_whole_scratch(|s| {
            s.pending.clear();
            let mut from = off;
            while from < end {
                let block_idx = from / GRANULE as usize;
                let to = ((block_idx + 1) * GRANULE as usize).min(end);
                s.pending.push((block_idx, from, to - from));
                from = to;
            }
            let mut copied_total = 0usize;
            for _ in 0..WHOLE_MAX_RETRIES {
                if s.pending.is_empty() {
                    break;
                }
                let snap = self.epochs.wait_idle_and_snapshot(my_slot);
                s.befores.clear();
                for &(block_idx, g_off, g_len) in &s.pending {
                    s.befores.push(self.pieces[block_idx].0.load(Acquire));
                    copy(g_off, g_len);
                    copied_total = copied_total.saturating_add(g_len);
                }
                #[cfg(target_arch = "x86_64")]
                // SAFETY: single trailing `_mm_mfence` per pass (replaces per-64 KiB
                // fences) orders all NT/WC stores strictly ahead of the TLS epoch scan.
                unsafe {
                    std::arch::x86_64::_mm_mfence();
                }
                if !self.epochs.changed_since(&snap) {
                    break;
                }
                s.next_pending.clear();
                for (&item, &before) in s.pending.iter().zip(&s.befores) {
                    if self.pieces[item.0].0.load(Acquire) != before {
                        self.again.fetch_add(1, Relaxed);
                        s.next_pending.push(item);
                    }
                }
                if s.next_pending.is_empty() {
                    // Concurrent writers touched only unrelated granules outside
                    // `s.pending`: every granule we copied is clean (`0` retries!).
                    break;
                }
                std::mem::swap(&mut s.pending, &mut s.next_pending);
            }
            copied_total
        });
        CONTIGUOUS_CLWB_BYTES.fetch_add(copied_total as u64, Relaxed);
        copied_total
    }

    /// Coalesced direct-WC bulk copy path: merges contiguous granules into single
    /// linear streaming spans so 256B-unrolled AVX2 `vmovntdq` + `_mm_prefetch(NTA)`
    /// runs at full memory bandwidth with ONE trailing `_mm_mfence()` per pass and
    /// **zero** false retries from concurrent writers on unrelated granules.
    pub(crate) fn whole_direct_coalesced_with(
        &self,
        at: usize,
        bytes: usize,
        mut copy: impl FnMut(usize, usize),
    ) -> usize {
        let Some((off, n)) = self.inside(at, bytes) else {
            return 0;
        };
        CONTIG_IPI_AVOIDED.fetch_add(1, Relaxed);
        let _whole = WholeActiveCounterGuard::enter(&self.whole_active.0);
        let my_slot = current_tls_epoch_slot();
        let end = off + n;
        let copied_total = with_whole_scratch(|s| {
            s.pending.clear();
            let mut from = off;
            while from < end {
                let block_idx = from / GRANULE as usize;
                let to = ((block_idx + 1) * GRANULE as usize).min(end);
                s.pending.push((block_idx, from, to - from));
                from = to;
            }
            let mut copied_total = 0usize;
            for _ in 0..WHOLE_MAX_RETRIES {
                if s.pending.is_empty() {
                    break;
                }
                let snap = self.epochs.wait_idle_and_snapshot(my_slot);
                s.befores.clear();
                s.coalesced.clear();
                for &(block_idx, g_off, g_len) in &s.pending {
                    s.befores.push(self.pieces[block_idx].0.load(Acquire));
                    copied_total = copied_total.saturating_add(g_len);
                    if let Some(last) = s.coalesced.last_mut()
                        && last.0 + last.1 == g_off
                    {
                        last.1 += g_len;
                    } else {
                        s.coalesced.push((g_off, g_len));
                    }
                }
                for &(run_off, run_len) in &s.coalesced {
                    copy(run_off, run_len);
                }
                #[cfg(target_arch = "x86_64")]
                // SAFETY: single trailing `_mm_mfence` per pass orders all NT/WC
                // stores strictly ahead of the TLS epoch + `pieces[]` verification.
                unsafe {
                    std::arch::x86_64::_mm_mfence();
                }
                if !self.epochs.changed_since(&snap) {
                    break;
                }
                s.next_pending.clear();
                for (&item, &before) in s.pending.iter().zip(&s.befores) {
                    if self.pieces[item.0].0.load(Acquire) != before {
                        self.again.fetch_add(1, Relaxed);
                        s.next_pending.push(item);
                    }
                }
                if s.next_pending.is_empty() {
                    break;
                }
                std::mem::swap(&mut s.pending, &mut s.next_pending);
            }
            copied_total
        });
        CONTIGUOUS_CLWB_BYTES.fetch_add(copied_total as u64, Relaxed);
        copied_total
    }

    /// Copies a bulk region (FH1–FH3 or lasting world data) in `64 KiB` granules,
    /// coalescing contiguous dirty spans into one batch per submission using
    /// thread-local scratch buffers (zero steady-state heap allocations, zero
    /// `FlushProcessWriteBuffers()` IPIs), executing one `_mm_mfence` per batch
    /// ahead of the 32-slot TLS epoch scan, and retrying ONLY dirty granules.
    pub(crate) fn whole_batched_with(
        &self,
        at: usize,
        bytes: usize,
        mut copy_batch: impl FnMut(&[(usize, usize)]),
    ) -> usize {
        let Some((off, n)) = self.inside(at, bytes) else {
            return 0;
        };
        CONTIG_IPI_AVOIDED.fetch_add(1, Relaxed);
        let _whole = WholeActiveCounterGuard::enter(&self.whole_active.0);
        let my_slot = current_tls_epoch_slot();
        let end = off + n;
        let copied_total = with_whole_scratch(|s| {
            s.pending.clear();
            let mut from = off;
            while from < end {
                let block_idx = from / GRANULE as usize;
                let to = ((block_idx + 1) * GRANULE as usize).min(end);
                s.pending.push((block_idx, from, to - from));
                from = to;
            }
            let mut copied_total = 0usize;
            for _ in 0..WHOLE_MAX_RETRIES {
                if s.pending.is_empty() {
                    break;
                }
                let snap = self.epochs.wait_idle_and_snapshot(my_slot);
                s.befores.clear();
                s.coalesced.clear();
                for &(block_idx, g_off, g_len) in &s.pending {
                    s.befores.push(self.pieces[block_idx].0.load(Acquire));
                    copied_total = copied_total.saturating_add(g_len);
                    if let Some(last) = s.coalesced.last_mut()
                        && last.0 + last.1 == g_off
                    {
                        last.1 += g_len;
                    } else {
                        s.coalesced.push((g_off, g_len));
                    }
                }
                copy_batch(&s.coalesced);
                #[cfg(target_arch = "x86_64")]
                // SAFETY: single trailing `_mm_mfence` per batch ahead of TLS epoch scan.
                unsafe {
                    std::arch::x86_64::_mm_mfence();
                }
                if !self.epochs.changed_since(&snap) {
                    break;
                }
                s.next_pending.clear();
                for (&item, &before) in s.pending.iter().zip(&s.befores) {
                    if self.pieces[item.0].0.load(Acquire) != before {
                        self.again.fetch_add(1, Relaxed);
                        s.next_pending.push(item);
                    }
                }
                if s.next_pending.is_empty() {
                    break;
                }
                std::mem::swap(&mut s.pending, &mut s.next_pending);
            }
            copied_total
        });
        CONTIGUOUS_CLWB_BYTES.fetch_add(copied_total as u64, Relaxed);
        copied_total
    }

    /// Copies a bulk region (FH1–FH3 or lasting world data) in `64 KiB` granules,
    /// using the 32-slot TLS epoch scanner and single trailing `_mm_mfence` per
    /// pass to re-copy only granules touched by a concurrent `clwb`.
    #[cfg(test)]
    pub(crate) fn whole_with(&self, at: usize, bytes: usize, mut copy: impl FnMut(usize, usize)) -> usize {
        self.whole_batched_with(at, bytes, |runs| {
            for &(off, len) in runs {
                let mut cur = off;
                let end = off + len;
                while cur < end {
                    let block_end = ((cur / GRANULE as usize) + 1) * GRANULE as usize;
                    let next = block_end.min(end);
                    copy(cur, next - cur);
                    cur = next;
                }
            }
        })
    }

    pub(crate) fn retries(&self) -> u64 {
        self.again.load(Relaxed)
    }

    pub(crate) fn span(&self) -> (usize, usize) {
        (self.own_start, self.len)
    }
}

/// Runtime ISA selection cache for [`stream_copy_wc_unfenced`]:
/// `0` = uninitialized, `1` = AVX2 (`stream_lines_avx`), `2` = AVX-512F (`stream_lines_avx512`).
#[cfg(target_arch = "x86_64")]
static WC_STREAM_ISA: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn init_wc_stream_isa() -> u8 {
    let avx512f = std::arch::is_x86_feature_detected!("avx512f");
    let isa = if avx512f { 2 } else { 1 };
    if WC_STREAM_ISA
        .compare_exchange(0, isa, Release, Relaxed)
        .is_ok()
    {
        tracing::info!(
            stream_copy_wc_avx512_active = avx512f,
            "heapfeed::space: stream_copy_wc_avx512_active={avx512f} (isa={})",
            if avx512f { "avx512f" } else { "avx2" }
        );
    }
    isa
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn wc_stream_avx512_active() -> bool {
    WC_STREAM_ISA.load(Relaxed) == 2
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn wc_stream_avx512_active() -> bool {
    false
}

/// Copies `bytes` from cached RAM `from` into write-combined/ReBAR memory `to`
/// using strictly-forward non-overlapping inline AVX stores for `< 4096 B` /
/// unaligned head+tail (eliminating `vcruntime140!MoveSmall4` DLL calls and
/// overlapping tail stores that re-open closed 64 B WC lines) and 256B-unrolled
/// runtime-dispatched AVX-512F (`_mm512_loadu_si512` + `_mm512_stream_si512`,
/// 1-store 64 B full WC line fill) or AVX2 (`_mm256_loadu_si256` +
/// `_mm256_stream_si256`) aligned on `to` for `>= 4096 B`, letting the CPU
/// hardware prefetcher stream cleanly with zero manual `PREFETCH_NTA`.
/// Returns `true` iff non-temporal streaming stores actually ran (caller must
/// fence with `_mm_sfence()` or `_mm_mfence()` before ordering subsequent reads).
///
/// # Safety
/// `from` and `to` are valid non-overlapping spans of `bytes` bytes.
pub(crate) unsafe fn stream_copy_wc_unfenced(from: *const u8, to: *mut u8, bytes: usize) -> bool {
    if bytes == 0 {
        return false;
    }
    if bytes < WC_NT_MIN_BYTES {
        // Inline strictly-forward non-overlapping WC stores coalesce naturally
        // across back-to-back tiny `clwb_copy` / `draw92` writes without
        // `vcruntime140!MoveSmall4` overlapping tail re-opens or `_mm_sfence()`.
        // SAFETY: caller guarantees valid non-overlapping buffers.
        unsafe {
            copy_wc_small_nonoverlapping(from, to, bytes);
        }
        return false;
    }
    // Align destination `to` to a 64-byte cache line; `stream_lines_avx512` uses
    // aligned `_mm512_load_si512` (512B unroll) for `from % 64 == 0` and 64B-aligned
    // `permutex2var`/shift recombination for `from % 64 != 0`, so NT stores run
    // regardless of `from % 64` with zero split loads on AVX-512F.
    debug_assert!(bytes >= CACHE_LINE);
    let head = (to as usize).wrapping_neg() & (CACHE_LINE - 1);
    let lines = (bytes - head) & !(CACHE_LINE - 1);
    let mut did_nt = false;
    // SAFETY: caller guarantees valid non-overlapping buffers.
    unsafe {
        if head != 0 {
            copy_wc_small_nonoverlapping(from, to, head);
        }
        if lines != 0 {
            #[cfg(target_arch = "x86_64")]
            {
                let mut isa = WC_STREAM_ISA.load(Relaxed);
                if isa == 0 {
                    isa = init_wc_stream_isa();
                }
                if isa == 2 {
                    stream_lines_avx512(from.add(head), to.add(head), lines);
                } else {
                    stream_lines_avx(from.add(head), to.add(head), lines);
                }
                did_nt = true;
            }
            #[cfg(not(target_arch = "x86_64"))]
            std::ptr::copy_nonoverlapping(from.add(head), to.add(head), lines);
        }
        let tail = head + lines;
        let tail_len = bytes - tail;
        if tail_len != 0 {
            copy_wc_small_nonoverlapping(from.add(tail), to.add(tail), tail_len);
        }
    }
    did_nt
}

/// Copies `bytes` from cached RAM `from` into write-combined/ReBAR memory `to`
/// using 256B-unrolled AVX non-temporal stores on aligned interior lines, executing
/// `_mm_sfence()` ONLY when non-temporal stores actually executed.
///
/// # Safety
/// `from` and `to` are valid non-overlapping spans of `bytes` bytes.
pub(crate) unsafe fn stream_copy_wc(from: *const u8, to: *mut u8, bytes: usize) {
    // SAFETY: caller contract.
    let did_nt = unsafe { stream_copy_wc_unfenced(from, to, bytes) };
    #[cfg(target_arch = "x86_64")]
    if did_nt {
        // SAFETY: `_mm_sfence` orders non-temporal stores on x86-64.
        unsafe {
            std::arch::x86_64::_mm_sfence();
        }
        record_wc_sfence_emitted_tls();
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = did_nt;
}

/// Strictly-forward non-overlapping copy into write-combining memory so no WC
/// cache line is ever touched twice by an overlapping CRT tail store.
///
/// # Safety
/// `from` and `to` are valid non-overlapping spans of `bytes` bytes.
#[inline]
unsafe fn copy_wc_small_nonoverlapping(from: *const u8, to: *mut u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: x86-64-v3 target (AVX available on all supported x86-64 hosts).
    unsafe {
        copy_wc_small_nonoverlapping_avx(from, to, bytes);
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: caller contract.
    unsafe {
        std::ptr::copy_nonoverlapping(from, to, bytes);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline]
unsafe fn copy_wc_small_nonoverlapping_avx(from: *const u8, to: *mut u8, bytes: usize) {
    use std::arch::x86_64::{
        _mm_loadu_si128, _mm_storeu_si128, _mm256_loadu_si256, _mm256_storeu_si256,
    };
    let mut off = 0usize;
    while off + 128 <= bytes {
        // SAFETY: `off + 128 <= bytes`; 4 volatile YMMs (`ymm0..ymm3`) avoid `xmm6..15` saves.
        unsafe {
            let a = _mm256_loadu_si256(from.add(off).cast());
            let b = _mm256_loadu_si256(from.add(off + 32).cast());
            let c = _mm256_loadu_si256(from.add(off + 64).cast());
            let d = _mm256_loadu_si256(from.add(off + 96).cast());
            _mm256_storeu_si256(to.add(off).cast(), a);
            _mm256_storeu_si256(to.add(off + 32).cast(), b);
            _mm256_storeu_si256(to.add(off + 64).cast(), c);
            _mm256_storeu_si256(to.add(off + 96).cast(), d);
        }
        off += 128;
    }
    if off + 64 <= bytes {
        // SAFETY: `off + 64 <= bytes`; caller guarantees valid non-overlapping spans.
        unsafe {
            let a = _mm256_loadu_si256(from.add(off).cast());
            let b = _mm256_loadu_si256(from.add(off + 32).cast());
            _mm256_storeu_si256(to.add(off).cast(), a);
            _mm256_storeu_si256(to.add(off + 32).cast(), b);
        }
        off += 64;
    }
    let rem = bytes - off;
    if rem == 0 {
        return;
    }
    if (rem & 32) != 0 {
        // SAFETY: `off + 32 <= bytes`.
        unsafe {
            let v = _mm256_loadu_si256(from.add(off).cast());
            _mm256_storeu_si256(to.add(off).cast(), v);
        }
        off += 32;
    }
    if (rem & 16) != 0 {
        // SAFETY: `off + 16 <= bytes`.
        unsafe {
            let v = _mm_loadu_si128(from.add(off).cast());
            _mm_storeu_si128(to.add(off).cast(), v);
        }
        off += 16;
    }
    if (rem & 8) != 0 {
        // SAFETY: `off + 8 <= bytes`.
        unsafe {
            to.add(off)
                .cast::<u64>()
                .write_unaligned(from.add(off).cast::<u64>().read_unaligned());
        }
        off += 8;
    }
    if (rem & 4) != 0 {
        // SAFETY: `off + 4 <= bytes`.
        unsafe {
            to.add(off)
                .cast::<u32>()
                .write_unaligned(from.add(off).cast::<u32>().read_unaligned());
        }
        off += 4;
    }
    if (rem & 2) != 0 {
        // SAFETY: `off + 2 <= bytes`.
        unsafe {
            to.add(off)
                .cast::<u16>()
                .write_unaligned(from.add(off).cast::<u16>().read_unaligned());
        }
        off += 2;
    }
    if (rem & 1) != 0 {
        // SAFETY: `off < bytes`.
        unsafe {
            to.add(off).write(from.add(off).read());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::incompatible_msrv)]
unsafe fn stream_lines_avx512(from: *const u8, to: *mut u8, bytes: usize) {
    use std::arch::x86_64::{
        _mm_cvtsi64_si128, _mm512_add_epi64, _mm512_load_si512, _mm512_or_si512,
        _mm512_permutex2var_epi64, _mm512_set_epi64, _mm512_set1_epi64, _mm512_sll_epi64,
        _mm512_srl_epi64, _mm512_stream_si512,
    };
    debug_assert_eq!((to as usize) % CACHE_LINE, 0);
    debug_assert_eq!(bytes % CACHE_LINE, 0);
    if bytes == 0 {
        return;
    }
    // Manual `_mm_prefetch(_MM_HINT_NTA)` dropped so Zen 4 HW prefetcher streams cleanly.
    let src_off = (from as usize) & (CACHE_LINE - 1);
    if src_off == 0 {
        // Aligned `from` & `to`: 512B/iter (8 x 64B ZMMs, 4 live at a time to stay
        // within volatile `zmm0..zmm3` without callee-saved `xmm6..15` spills).
        // Marching pointers keep EVEX `[reg + disp8]` addressing (20 inst/iter vs
        // 29 inst/iter of `lea r9, [rdx + rax + ...]` / `add r9, 0x1c0` bloat).
        let mut src_p = from;
        let mut dst_p = to;
        let mut rem = bytes;
        while rem >= 512 {
            // SAFETY: `src_p` and `dst_p` are 64B-aligned; `rem >= 512`.
            unsafe {
                let a = _mm512_load_si512(src_p.cast());
                let b = _mm512_load_si512(src_p.add(64).cast());
                let c = _mm512_load_si512(src_p.add(128).cast());
                let d = _mm512_load_si512(src_p.add(192).cast());
                _mm512_stream_si512(dst_p.cast(), a);
                _mm512_stream_si512(dst_p.add(64).cast(), b);
                _mm512_stream_si512(dst_p.add(128).cast(), c);
                _mm512_stream_si512(dst_p.add(192).cast(), d);
                let e = _mm512_load_si512(src_p.add(256).cast());
                let f = _mm512_load_si512(src_p.add(320).cast());
                let g = _mm512_load_si512(src_p.add(384).cast());
                let h = _mm512_load_si512(src_p.add(448).cast());
                _mm512_stream_si512(dst_p.add(256).cast(), e);
                _mm512_stream_si512(dst_p.add(320).cast(), f);
                _mm512_stream_si512(dst_p.add(384).cast(), g);
                _mm512_stream_si512(dst_p.add(448).cast(), h);
                src_p = src_p.add(512);
                dst_p = dst_p.add(512);
            }
            rem -= 512;
        }
        if rem >= 256 {
            // SAFETY: `src_p` and `dst_p` are 64B-aligned; `rem >= 256`.
            unsafe {
                let a = _mm512_load_si512(src_p.cast());
                let b = _mm512_load_si512(src_p.add(64).cast());
                let c = _mm512_load_si512(src_p.add(128).cast());
                let d = _mm512_load_si512(src_p.add(192).cast());
                _mm512_stream_si512(dst_p.cast(), a);
                _mm512_stream_si512(dst_p.add(64).cast(), b);
                _mm512_stream_si512(dst_p.add(128).cast(), c);
                _mm512_stream_si512(dst_p.add(192).cast(), d);
                src_p = src_p.add(256);
                dst_p = dst_p.add(256);
            }
            rem -= 256;
        }
        if rem >= 128 {
            // SAFETY: `src_p` and `dst_p` are 64B-aligned; `rem >= 128`.
            unsafe {
                let a = _mm512_load_si512(src_p.cast());
                let b = _mm512_load_si512(src_p.add(64).cast());
                _mm512_stream_si512(dst_p.cast(), a);
                _mm512_stream_si512(dst_p.add(64).cast(), b);
                src_p = src_p.add(128);
                dst_p = dst_p.add(128);
            }
            rem -= 128;
        }
        if rem >= CACHE_LINE {
            // SAFETY: `src_p` and `dst_p` are 64B-aligned; `rem >= 64`.
            unsafe {
                let a = _mm512_load_si512(src_p.cast());
                _mm512_stream_si512(dst_p.cast(), a);
            }
        }
        return;
    }

    // Unaligned `from`: load strictly 64B-aligned lines starting at `aligned_from`
    // (same 64B line & 4 KiB OS page as `from`) and recombine via pure AVX-512F
    // `vpermt2q` (plus `vpsrlq`/`vpsllq`/`vporq` when `src_off & 7 != 0`).
    // Every loaded line `k` satisfies `k * 64 < src_off + bytes`, so it contains
    // at least 1 valid byte of `[from, from + bytes)`; bytes outside are discarded.
    let mut src_p = from.wrapping_sub(src_off);
    let mut dst_p = to;
    let mut rem = bytes;
    let q = (src_off >> 3) as i64;
    let b = src_off & 7;
    let base_idx = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    let idx = _mm512_add_epi64(base_idx, _mm512_set1_epi64(q));
    // SAFETY: `src_p` is 64B-aligned and shares the 4 KiB page of `from` (`bytes >= 64`).
    let mut l0 = unsafe { _mm512_load_si512(src_p.cast()) };
    if b == 0 {
        while rem >= 512 {
            // SAFETY: `rem >= 512` and `src_off >= 8` guarantee `src_p + 512`
            // holds at least 8 valid bytes of `[from, from + bytes)`.
            unsafe {
                let l1 = _mm512_load_si512(src_p.add(64).cast());
                let l2 = _mm512_load_si512(src_p.add(128).cast());
                let l3 = _mm512_load_si512(src_p.add(192).cast());
                let l4 = _mm512_load_si512(src_p.add(256).cast());
                _mm512_stream_si512(dst_p.cast(), _mm512_permutex2var_epi64(l0, idx, l1));
                _mm512_stream_si512(dst_p.add(64).cast(), _mm512_permutex2var_epi64(l1, idx, l2));
                _mm512_stream_si512(dst_p.add(128).cast(), _mm512_permutex2var_epi64(l2, idx, l3));
                _mm512_stream_si512(dst_p.add(192).cast(), _mm512_permutex2var_epi64(l3, idx, l4));
                let l5 = _mm512_load_si512(src_p.add(320).cast());
                let l6 = _mm512_load_si512(src_p.add(384).cast());
                let l7 = _mm512_load_si512(src_p.add(448).cast());
                let l8 = _mm512_load_si512(src_p.add(512).cast());
                _mm512_stream_si512(dst_p.add(256).cast(), _mm512_permutex2var_epi64(l4, idx, l5));
                _mm512_stream_si512(dst_p.add(320).cast(), _mm512_permutex2var_epi64(l5, idx, l6));
                _mm512_stream_si512(dst_p.add(384).cast(), _mm512_permutex2var_epi64(l6, idx, l7));
                _mm512_stream_si512(dst_p.add(448).cast(), _mm512_permutex2var_epi64(l7, idx, l8));
                l0 = l8;
                src_p = src_p.add(512);
                dst_p = dst_p.add(512);
            }
            rem -= 512;
        }
        while rem >= CACHE_LINE {
            // SAFETY: `rem >= 64` and `src_off >= 8` guarantee `src_p + 64`
            // holds at least 8 valid bytes of `[from, from + bytes)`.
            unsafe {
                let l1 = _mm512_load_si512(src_p.add(CACHE_LINE).cast());
                _mm512_stream_si512(dst_p.cast(), _mm512_permutex2var_epi64(l0, idx, l1));
                l0 = l1;
                src_p = src_p.add(CACHE_LINE);
                dst_p = dst_p.add(CACHE_LINE);
            }
            rem -= CACHE_LINE;
        }
        return;
    }

    let idx1 = _mm512_add_epi64(idx, _mm512_set1_epi64(1));
    let sr = _mm_cvtsi64_si128((b * 8) as i64);
    let sl = _mm_cvtsi64_si128((64 - b * 8) as i64);
    while rem >= 512 {
        // SAFETY: `rem >= 512` and `src_off >= 1` guarantee `src_p + 512`
        // holds at least 1 valid byte of `[from, from + bytes)`.
        unsafe {
            let l1 = _mm512_load_si512(src_p.add(64).cast());
            let l2 = _mm512_load_si512(src_p.add(128).cast());
            let l3 = _mm512_load_si512(src_p.add(192).cast());
            let l4 = _mm512_load_si512(src_p.add(256).cast());
            // Stream each line immediately after shifting (matching `safecopy.rs:961`)
            // to cut peak live ZMMs and start WC fill-buffer draining earlier.
            _mm512_stream_si512(
                dst_p.cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l0, idx, l1), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l0, idx1, l1), sl),
                ),
            );
            _mm512_stream_si512(
                dst_p.add(64).cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l1, idx, l2), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l1, idx1, l2), sl),
                ),
            );
            _mm512_stream_si512(
                dst_p.add(128).cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l2, idx, l3), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l2, idx1, l3), sl),
                ),
            );
            _mm512_stream_si512(
                dst_p.add(192).cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l3, idx, l4), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l3, idx1, l4), sl),
                ),
            );
            let l5 = _mm512_load_si512(src_p.add(320).cast());
            let l6 = _mm512_load_si512(src_p.add(384).cast());
            let l7 = _mm512_load_si512(src_p.add(448).cast());
            let l8 = _mm512_load_si512(src_p.add(512).cast());
            _mm512_stream_si512(
                dst_p.add(256).cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l4, idx, l5), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l4, idx1, l5), sl),
                ),
            );
            _mm512_stream_si512(
                dst_p.add(320).cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l5, idx, l6), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l5, idx1, l6), sl),
                ),
            );
            _mm512_stream_si512(
                dst_p.add(384).cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l6, idx, l7), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l6, idx1, l7), sl),
                ),
            );
            _mm512_stream_si512(
                dst_p.add(448).cast(),
                _mm512_or_si512(
                    _mm512_srl_epi64(_mm512_permutex2var_epi64(l7, idx, l8), sr),
                    _mm512_sll_epi64(_mm512_permutex2var_epi64(l7, idx1, l8), sl),
                ),
            );
            l0 = l8;
            src_p = src_p.add(512);
            dst_p = dst_p.add(512);
        }
        rem -= 512;
    }
    while rem >= CACHE_LINE {
        // SAFETY: `rem >= 64` and `src_off >= 1` guarantee `src_p + 64`
        // holds at least 1 valid byte of `[from, from + bytes)`.
        unsafe {
            let l1 = _mm512_load_si512(src_p.add(CACHE_LINE).cast());
            let o = _mm512_or_si512(
                _mm512_srl_epi64(_mm512_permutex2var_epi64(l0, idx, l1), sr),
                _mm512_sll_epi64(_mm512_permutex2var_epi64(l0, idx1, l1), sl),
            );
            _mm512_stream_si512(dst_p.cast(), o);
            l0 = l1;
            src_p = src_p.add(CACHE_LINE);
            dst_p = dst_p.add(CACHE_LINE);
        }
        rem -= CACHE_LINE;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn stream_lines_avx(from: *const u8, to: *mut u8, bytes: usize) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_stream_si256};
    debug_assert_eq!((to as usize) % CACHE_LINE, 0);
    debug_assert_eq!(bytes % CACHE_LINE, 0);
    // Manual `_mm_prefetch(_MM_HINT_NTA)` dropped so HW prefetcher streams cleanly
    // (`b68e1779` showed manual NTA prefetch hurts Zen 4 streaming bandwidth).
    let mut off = 0usize;
    while off + 256 <= bytes {
        // SAFETY: `to + off` is 64-byte aligned; `off + 256 <= bytes`.
        unsafe {
            let a0 = _mm256_loadu_si256(from.add(off).cast());
            let a1 = _mm256_loadu_si256(from.add(off + 32).cast());
            let b0 = _mm256_loadu_si256(from.add(off + 64).cast());
            let b1 = _mm256_loadu_si256(from.add(off + 96).cast());
            let c0 = _mm256_loadu_si256(from.add(off + 128).cast());
            let c1 = _mm256_loadu_si256(from.add(off + 160).cast());
            let d0 = _mm256_loadu_si256(from.add(off + 192).cast());
            let d1 = _mm256_loadu_si256(from.add(off + 224).cast());
            _mm256_stream_si256(to.add(off).cast(), a0);
            _mm256_stream_si256(to.add(off + 32).cast(), a1);
            _mm256_stream_si256(to.add(off + 64).cast(), b0);
            _mm256_stream_si256(to.add(off + 96).cast(), b1);
            _mm256_stream_si256(to.add(off + 128).cast(), c0);
            _mm256_stream_si256(to.add(off + 160).cast(), c1);
            _mm256_stream_si256(to.add(off + 192).cast(), d0);
            _mm256_stream_si256(to.add(off + 224).cast(), d1);
        }
        off += 256;
    }
    while off < bytes {
        // SAFETY: `to + off` is 64-byte aligned; `off + 64 <= bytes`.
        unsafe {
            let a = _mm256_loadu_si256(from.add(off).cast());
            let b = _mm256_loadu_si256(from.add(off + 32).cast());
            _mm256_stream_si256(to.add(off).cast(), a);
            _mm256_stream_si256(to.add(off + 32).cast(), b);
        }
        off += CACHE_LINE;
    }
}

/// D3D12 contiguous 4 GiB `CreateReservedResource` tile-backed window with a
/// dedicated `UpdateTileMappings` / copy queue (`DIRECT` for universal driver
/// compatibility, zero edits to `host.rs`).
pub(crate) struct ContiguousWindow {
    /// Single 4 GiB reserved buffer so RAGE's `ByteAddressBuffer` SRV sees zero holes.
    pub(crate) reserved: ID3D12Resource,
    pub(crate) gpu_va: u64,
    /// Backing `GPU_UPLOAD` ReBAR heaps covering `[0, rebar_bytes)`.
    rebar_heaps: Vec<ID3D12Heap>,
    /// Placed resource over `rebar_heaps` providing persistent WC CPU write pointer
    /// for `[0, rebar_bytes)` (`0` copies!).
    _rebar_placed: Vec<ID3D12Resource>,
    pub(crate) rebar_cpu_ptr: *mut u8,
    pub(crate) rebar_bytes: u64,
    /// Backing VRAM heaps covering `[rebar_bytes, rebar_bytes + cached_bytes)`.
    /// Prefers `GPU_UPLOAD` (`cached_cpu_ptr != null`) for lock-free zero-fence
    /// direct WC stream copies matching `121-cointosser` `Cached::copy`, falling
    /// back to `DEFAULT` + batched staging copy only if a second `GPU_UPLOAD` heap
    /// cannot be allocated.
    default_heaps: Vec<ID3D12Heap>,
    _cached_placed: Vec<ID3D12Resource>,
    cached_cpu_ptr: *mut u8,
    pub(crate) cached_bytes: u64,
    /// Dedicated staging buffer + command list/allocator for `clwb`/`draw92`/`turns`
    /// copies into the `DEFAULT` tile region of `reserved`.
    mapper_queue: ID3D12CommandQueue,
    mapper_fence: ID3D12Fence,
    mapper_event: windows::Win32::Foundation::HANDLE,
    fence_next: AtomicU64,
    copy_state: Mutex<Option<CopyState>>,
    tracker: Mutex<GranuleTracker>,
    pub(crate) cached: Option<CachedSplit>,
    /// Base title VA (`start`).
    pub(crate) title_start: u64,
    /// Unaligned original heap length (`len`).
    pub(crate) title_len: u64,
    /// Pending heaps awaiting unmap-to-NULL fence completion before Drop.
    retired_heaps: Mutex<VecDeque<(u64, ID3D12Heap)>>,
}

struct CopyState {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    staging: ID3D12Resource,
    staging_ptr: *mut u8,
    staging_cap: usize,
}

// SAFETY: D3D12 COM objects are free-threaded; mutable staging & tracker state
// are serialized behind mutexes; `rebar_cpu_ptr` is permanently mapped for the
// lifetime of `_rebar_placed`.
unsafe impl Send for ContiguousWindow {}
// SAFETY: as above.
unsafe impl Sync for ContiguousWindow {}

impl Drop for ContiguousWindow {
    fn drop(&mut self) {
        let _ = self.wait_idle();
        if !self.mapper_event.is_invalid() {
            // SAFETY: owned Win32 event handle.
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(self.mapper_event);
            }
        }
    }
}

/// Exact union of two byte or tile ranges `[a, a + len)` and `[b, b + bytes)`
/// sharing the same source and destination base offsets. Strictly merges
/// adjacent or overlapping spans and NEVER bridges even a 1-byte gap (which
/// may belong to the GPU).
#[inline]
fn joined(a: u64, len: u64, b: u64, bytes: u64) -> Option<(u64, u64)> {
    let end = a.checked_add(len)?;
    let other = b.checked_add(bytes)?;
    (a <= other && b <= end).then(|| (a.min(b), end.max(other) - a.min(b)))
}

/// Coalesces consecutive `(offset, len)` staging-copy spans via [`joined`],
/// skipping empty spans and preserving every clean gap (even 1 byte).
fn coalesce_copy_runs(runs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for &(off, len) in runs {
        if len == 0 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && let Some((start, merged_len)) =
                joined(last.0 as u64, last.1 as u64, off as u64, len as u64)
            && let (Ok(s), Ok(l)) = (usize::try_from(start), usize::try_from(merged_len))
        {
            *last = (s, l);
            continue;
        }
        out.push((off, len));
    }
    out
}

/// One contiguous tile-range mapping operation against a reserved buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TileMapRow {
    /// Starting tile index in the reserved buffer.
    to: u32,
    /// Starting tile index in the backing heap (ignored for NULL unmaps).
    from: u32,
    /// Number of contiguous 64 KiB tiles.
    tiles: u32,
}

/// One resolved group of tile mappings sharing `(reserved, optional backing heap)`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ResolvedMapGroup<R, H> {
    resource: R,
    heap: Option<H>,
    rows: Vec<TileMapRow>,
}

/// Resolves and retains every group in full before returning any batch to the
/// mapper queue. If any later group fails to resolve, `Err` is returned with
/// zero groups enqueued so the queue never observes a partial prefix.
fn resolve_map_groups<R, H, E, I>(
    count: usize,
    groups: impl IntoIterator<Item = Result<(R, Option<H>, I), E>>,
) -> Result<Vec<ResolvedMapGroup<R, H>>, E>
where
    I: IntoIterator<Item = TileMapRow>,
{
    let mut resolved = Vec::with_capacity(count);
    for group in groups {
        let (resource, heap, iter) = group?;
        let rows: Vec<TileMapRow> = iter.into_iter().filter(|r| r.tiles != 0).collect();
        if !rows.is_empty() {
            resolved.push(ResolvedMapGroup { resource, heap, rows });
        }
    }
    Ok(resolved)
}

/// Sorts retired tiles by reserved-buffer granule index and coalesces only
/// contiguous runs via [`joined`] so `advance_frame` issues minimal
/// `UpdateTileMappings(NULL)` ranges without unmapping any live tile in a gap.
fn coalesce_null_unmap_rows(unmap: &[RetiredTile]) -> Vec<TileMapRow> {
    if unmap.is_empty() {
        return Vec::new();
    }
    let mut granules: Vec<u64> = unmap.iter().map(|r| r.granule).collect();
    granules.sort_unstable();
    let mut rows: Vec<TileMapRow> = Vec::with_capacity(granules.len());
    for g in granules {
        if let Some(last) = rows.last_mut()
            && let Some((start, merged)) = joined(u64::from(last.to), u64::from(last.tiles), g, 1)
            && let (Ok(to), Ok(tiles)) = (u32::try_from(start), u32::try_from(merged))
        {
            last.to = to;
            last.tiles = tiles;
            continue;
        }
        rows.push(TileMapRow { to: g as u32, from: 0, tiles: 1 });
    }
    rows
}

fn buffer_desc(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
    }
}

impl ContiguousWindow {
    fn wait_fence(&self, target: u64) {
        // SAFETY: live fence and event owned by `self`.
        unsafe {
            if self.mapper_fence.GetCompletedValue() >= target {
                return;
            }
            if self.mapper_fence.SetEventOnCompletion(target, self.mapper_event).is_ok() {
                let _ = windows::Win32::System::Threading::WaitForSingleObject(
                    self.mapper_event,
                    windows::Win32::System::Threading::INFINITE,
                );
            }
        }
    }

    fn signal_and_wait(&self) -> u64 {
        let val = self.fence_next.fetch_add(1, Relaxed) + 1;
        // SAFETY: live command queue and fence.
        if unsafe { self.mapper_queue.Signal(&self.mapper_fence, val) }.is_ok() {
            self.wait_fence(val);
        }
        val
    }

    fn wait_idle(&self) -> u64 {
        self.signal_and_wait()
    }

    /// Creates a contiguous 4 GiB `CreateReservedResource` buffer backed by
    /// `120 MiB` `GPU_UPLOAD` ReBAR tiles + `100 MiB` `DEFAULT` VRAM tiles.
    /// Returns `None` cleanly (falling back to standard `fed_copy`) if the GPU
    /// lacks `GPU_UPLOAD` ReBAR or rejects the reserved/tiled mapping.
    pub(crate) fn create(host: &crate::host::Host, start: u64, len: u64) -> Option<Self> {
        if !contiguous_gfx_heap_enabled() || !host.gpu_upload_supported() || len == 0 || len > STEP {
            return None;
        }
        let device = host.device.clone();
        let pin_heaps = should_pin_contiguous_heap(host.adapter_memory());
        let (rebar_bytes, cached_bytes) = split_lengths(len);

        // Dedicated DIRECT queue for universal `UpdateTileMappings` + `DEFAULT` tile copies.
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
            Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
            NodeMask: 0,
        };
        // SAFETY: plain queue & fence creation.
        let mapper_queue: ID3D12CommandQueue = unsafe { device.CreateCommandQueue(&qdesc) }.ok()?;
        let mapper_fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
        let mapper_event = unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.ok()?;

        // Reserve a single 4 GiB virtual window (2 * STEP) with UAV access.
        let mut reserved: Option<ID3D12Resource> = None;
        // SAFETY: plain `CreateReservedResource` buffer creation.
        if let Err(err) = unsafe {
            device.CreateReservedResource(
                &buffer_desc(WINDOW_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
        } {
            tracing::warn!(%err, "heapfeed contiguous: CreateReservedResource(4 GiB) failed; falling back");
            return None;
        }
        let reserved = reserved?;
        // SAFETY: live reserved resource.
        let _ = unsafe {
            reserved.SetName(&HSTRING::from(format!(
                "contiguous gfx heap window 4GiB ({start:#x}+{len:#x})"
            )))
        };
        // SAFETY: live resource.
        let gpu_va = unsafe { reserved.GetGPUVirtualAddress() };

        // Allocate `GPU_UPLOAD` ReBAR backing for `[0, rebar_bytes)` as one contiguous heap
        // (so `rebar_cpu_ptr` is one flat WC mapping for the zero-copy hot fast path) and
        // map its 64 KiB tiles into the reserved window starting at tile 0.
        let mut rebar_heaps = Vec::new();
        let mut rebar_placed = Vec::new();
        let mut rebar_cpu_ptr = std::ptr::null_mut();
        let mut tracker = GranuleTracker::new();
        if rebar_bytes != 0 {
            let hdesc = D3D12_HEAP_DESC {
                SizeInBytes: rebar_bytes,
                Properties: crate::host::gpu_upload_heap_props(),
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
            };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain GPU_UPLOAD heap creation.
            if let Err(err) = unsafe { device.CreateHeap(&hdesc, &mut heap) } {
                crate::cardmem::note_allocation_refused();
                tracing::warn!(%err, rebar_bytes, "heapfeed contiguous: GPU_UPLOAD heap creation failed; falling back");
                return None;
            }
            let heap = heap?;
            let mut mapped_res: Option<ID3D12Resource> = None;
            // SAFETY: placed buffer covering the entire GPU_UPLOAD heap for CPU WC writes.
            if let Err(err) = unsafe {
                device.CreatePlacedResource(
                    &heap,
                    0,
                    &buffer_desc(rebar_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut mapped_res,
                )
            } {
                tracing::warn!(%err, "heapfeed contiguous: placed CPU view over GPU_UPLOAD heap failed; falling back");
                return None;
            }
            let mapped_res = mapped_res?;
            let mut ptr = std::ptr::null_mut();
            // SAFETY: buffer is in `GPU_UPLOAD`.
            if let Err(err) = unsafe { mapped_res.Map(0, None, Some(&mut ptr)) } {
                tracing::warn!(%err, "heapfeed contiguous: GPU_UPLOAD Map failed; falling back");
                return None;
            }
            let tiles = (rebar_bytes / GRANULE) as u32;
            tracker.add_heap(tiles);
            for g in 0..u64::from(tiles) {
                let _ = tracker.hold(g);
            }
            rebar_cpu_ptr = ptr.cast();
            if pin_heaps {
                crate::residency::set_heap(&device, &heap, crate::residency::Priority::Critical);
            }
            crate::hostmem::heap(crate::hostmem::Pool::FedHeap, &heap);
            rebar_heaps.push(heap);
            rebar_placed.push(mapped_res);
        }

        // Allocate VRAM tiles covering `[rebar_bytes, rebar_bytes + cached_bytes)`.
        // Prefer `GPU_UPLOAD` with a persistent WC CPU pointer (`cached_cpu_ptr`) so
        // `clwb_copy` and `whole_copy` perform zero-fence direct `stream_copy_wc`
        // (matching `121-cointosser` `Cached::copy`), falling back to `DEFAULT` +
        // batched staging copies only if a second `GPU_UPLOAD` heap fails.
        let mut default_heaps = Vec::new();
        let mut cached_placed = Vec::new();
        let mut cached_cpu_ptr = std::ptr::null_mut();
        if cached_bytes != 0 {
            let try_gpu_upload = || -> Option<(ID3D12Heap, ID3D12Resource, *mut u8)> {
                let hdesc = D3D12_HEAP_DESC {
                    SizeInBytes: cached_bytes,
                    Properties: crate::host::gpu_upload_heap_props(),
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                };
                let mut heap: Option<ID3D12Heap> = None;
                // SAFETY: plain GPU_UPLOAD heap creation.
                unsafe { device.CreateHeap(&hdesc, &mut heap) }.ok()?;
                let heap = heap?;
                let mut mapped_res: Option<ID3D12Resource> = None;
                // SAFETY: placed CPU view over the entire cached-split GPU_UPLOAD heap.
                unsafe {
                    device.CreatePlacedResource(
                        &heap,
                        0,
                        &buffer_desc(cached_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut mapped_res,
                    )
                }
                .ok()?;
                let mapped_res = mapped_res?;
                let mut ptr = std::ptr::null_mut();
                // SAFETY: GPU_UPLOAD buffer is persistently CPU-mappable.
                unsafe { mapped_res.Map(0, None, Some(&mut ptr)) }.ok()?;
                Some((heap, mapped_res, ptr.cast()))
            };
            let heap = if let Some((heap, res, ptr)) = try_gpu_upload() {
                cached_placed.push(res);
                cached_cpu_ptr = ptr;
                heap
            } else {
                let hdesc = D3D12_HEAP_DESC {
                    SizeInBytes: cached_bytes,
                    Properties: D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    Alignment: 0,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                };
                let mut heap: Option<ID3D12Heap> = None;
                // SAFETY: plain DEFAULT heap creation fallback.
                if let Err(err) = unsafe { device.CreateHeap(&hdesc, &mut heap) } {
                    crate::cardmem::note_allocation_refused();
                    tracing::warn!(%err, cached_bytes, "heapfeed contiguous: DEFAULT cached-split heap failed; falling back");
                    return None;
                }
                heap?
            };
            let base_tile = (rebar_bytes / GRANULE) as u32;
            let tiles = (cached_bytes / GRANULE) as u32;
            tracker.add_heap(tiles);
            for g in u64::from(base_tile)..u64::from(base_tile + tiles) {
                let _ = tracker.hold(g);
            }
            if pin_heaps {
                crate::residency::set_heap(&device, &heap, crate::residency::Priority::Critical);
            }
            crate::hostmem::heap(crate::hostmem::Pool::FedHeap, &heap);
            default_heaps.push(heap);
        }

        // Allocate staging upload buffer + command allocator/list ONLY for the
        // `DEFAULT` VRAM fallback path; when `cached_cpu_ptr` is mapped on
        // `GPU_UPLOAD`, `clwb_copy`/`whole_copy`/`whole_lasting_copy` stream
        // directly over WC PCIe with zero staging memory (`-16..32 MiB`).
        let copy_state = if cached_bytes != 0 && cached_cpu_ptr.is_null() {
            let staging_cap = (16usize << 20).max((cached_bytes as usize).min(32usize << 20)).max(GRANULE as usize);
            let mut staging: Option<ID3D12Resource> = None;
            let up_props = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_UPLOAD,
                ..Default::default()
            };
            // SAFETY: plain committed UPLOAD staging resource.
            unsafe {
                device.CreateCommittedResource(
                    &up_props,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(staging_cap as u64, D3D12_RESOURCE_FLAG_NONE),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut staging,
                )
            }
            .ok()?;
            let staging = staging?;
            let mut staging_ptr = std::ptr::null_mut();
            // SAFETY: UPLOAD resource is persistently CPU-mappable.
            unsafe { staging.Map(0, None, Some(&mut staging_ptr)) }.ok()?;
            crate::hostmem::committed(crate::hostmem::Pool::Upload, &up_props, &staging);
            // SAFETY: command allocator and list bound to DIRECT mapper queue.
            let allocator: ID3D12CommandAllocator = unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.ok()?;
            let list: ID3D12GraphicsCommandList = unsafe {
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            }
            .ok()?;
            // SAFETY: immediately close so first copy resets cleanly.
            let _ = unsafe { list.Close() };
            Some(CopyState {
                allocator,
                list,
                staging,
                staging_ptr: staging_ptr.cast(),
                staging_cap,
            })
        } else {
            None
        };

        let cached = (cached_bytes != 0).then(|| CachedSplit::new((start + rebar_bytes) as usize, cached_bytes as usize));
        let win = Self {
            reserved,
            gpu_va,
            rebar_heaps,
            _rebar_placed: rebar_placed,
            rebar_cpu_ptr,
            rebar_bytes,
            default_heaps,
            _cached_placed: cached_placed,
            cached_cpu_ptr,
            cached_bytes,
            mapper_queue,
            mapper_fence,
            mapper_event,
            fence_next: AtomicU64::new(0),
            copy_state: Mutex::new(copy_state),
            tracker: Mutex::new(tracker),
            cached,
            title_start: start,
            title_len: len,
            retired_heaps: Mutex::new(VecDeque::new()),
        };
        // Resolve and retain both initial heap groups before touching `mapper_queue`
        // so a failed allocation never publishes a partial prefix mapping.
        let mut init_groups = Vec::with_capacity(2);
        if let Some(rebar_heap) = win.rebar_heaps.first() {
            let tiles = (win.rebar_bytes / GRANULE) as u32;
            init_groups.push(Ok::<_, ()>((
                &win.reserved,
                Some(rebar_heap),
                std::iter::once(TileMapRow { to: 0, from: 0, tiles }),
            )));
        }
        if let Some(cached_heap) = win.default_heaps.first() {
            let base_tile = (win.rebar_bytes / GRANULE) as u32;
            let tiles = (win.cached_bytes / GRANULE) as u32;
            init_groups.push(Ok::<_, ()>((
                &win.reserved,
                Some(cached_heap),
                std::iter::once(TileMapRow { to: base_tile, from: 0, tiles }),
            )));
        }
        let _ = win.map_groups(init_groups.len(), init_groups);
        if win.rebar_bytes != 0 {
            CONTIGUOUS_REBAR_TILES.fetch_add(win.rebar_bytes / GRANULE, Relaxed);
        }
        // Wait for initial `UpdateTileMappings` before any shader/copy touches `reserved`.
        win.signal_and_wait();
        tracing::info!(
            start = format_args!("{start:#x}"),
            len_mib = len >> 20,
            rebar_mib = rebar_bytes >> 20,
            cached_mib = cached_bytes >> 20,
            cached_direct_wc = !cached_cpu_ptr.is_null(),
            pin_heaps,
            rebar_tiles = rebar_bytes / GRANULE,
            spill_margin_mib = crate::cardmem::adaptive_spill_margin() >> 20,
            gpu_va = format_args!("{gpu_va:#x}"),
            "heapfeed contiguous: created 4 GiB CreateReservedResource split window"
        );
        Some(win)
    }

    /// Streams `[addr, addr + bytes)` directly into the `[0, 120 MiB)`
    /// write-only ReBAR split via `vmovntdq` (`>= 4096 B`) or coalesced plain WC
    /// stores (`< 4096 B`) — bypassing `safecopy` (`larp_read_in_place`) and
    /// deferring `_mm_sfence()` to the single turn-close [`flush_wc_if_dirty`].
    /// Strictly refuses any range touching `[120, 220 MiB)` cached host RAM.
    pub(crate) fn rebar_stream_copy(&self, addr: usize, bytes: usize) -> usize {
        let Some(end) = addr.checked_add(bytes) else {
            return 0;
        };
        if bytes == 0
            || self.rebar_cpu_ptr.is_null()
            || !validate_rebar_bounds(self.title_start, self.rebar_bytes, addr, end)
        {
            return 0;
        }
        let off = addr - self.title_start as usize;
        // SAFETY: `validate_rebar_bounds` guarantees `off..off+bytes <= rebar_bytes`
        // inside the persistently mapped `[0, 120 MiB)` `GPU_UPLOAD` ReBAR buffer.
        let did_nt = unsafe {
            stream_copy_wc_unfenced(addr as *const u8, self.rebar_cpu_ptr.add(off), bytes)
        };
        record_rebar_direct_op_tls(bytes as u64, did_nt);
        bytes
    }

    /// Returns `true` if title address `addr` lies in the upper cached-RAM split.
    #[inline]
    pub(crate) fn in_cached_split(&self, addr: usize, len: usize) -> bool {
        self.cached.as_ref().is_some_and(|c| c.inside(addr, len).is_some())
    }

    /// Copies `[own_addr, own_addr + bytes)` from cached host RAM into `reserved`
    /// `DEFAULT` VRAM tiles via the dedicated staging buffer + mapper queue.
    pub(crate) fn copy_cached_span(&self, off_in_cached: usize, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let Some(cached) = &self.cached else {
            return;
        };
        let st_guard = self.copy_state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = st_guard.as_ref() else {
            return;
        };
        let mut at = 0usize;
        while at < bytes {
            let step = (bytes - at).min(st.staging_cap);
            let src = (cached.own_start + off_in_cached + at) as *const u8;
            let dst_off = self.rebar_bytes + (off_in_cached + at) as u64;
            // SAFETY: `src` is inside cached host RAM split; `staging_ptr` holds `staging_cap` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(src, st.staging_ptr, step);
                if st.allocator.Reset().is_err() || st.list.Reset(&st.allocator, None).is_err() {
                    return;
                }
                st.list.CopyBufferRegion(&self.reserved, dst_off, &st.staging, 0, step as u64);
                if st.list.Close().is_err() {
                    return;
                }
                let lists = [Some(st.list.cast::<ID3D12CommandList>().unwrap())];
                self.mapper_queue.ExecuteCommandLists(&lists);
            }
            self.signal_and_wait();
            at += step;
        }
    }

    /// Resolves every `(reserved, optional heap, rows)` group in full before
    /// issuing one batched `UpdateTileMappings` call per resolved group on the
    /// `DIRECT` mapper queue. A failure in any later group returns `Err` before
    /// touching `mapper_queue` so the GPU never observes a partial prefix.
    fn map_groups<'a, E, I>(
        &self,
        count: usize,
        groups: impl IntoIterator<Item = Result<(&'a ID3D12Resource, Option<&'a ID3D12Heap>, I), E>>,
    ) -> Result<usize, E>
    where
        I: IntoIterator<Item = TileMapRow>,
    {
        let resolved = resolve_map_groups(
            count,
            groups
                .into_iter()
                .map(|g| g.map(|(res, heap, rows)| (res.clone(), heap.cloned(), rows))),
        )?;
        if resolved.is_empty() {
            return Ok(0);
        }
        let mut total_rows = 0usize;
        for group in &resolved {
            let n = group.rows.len();
            let has_heap = group.heap.is_some();
            let mut coords = Vec::with_capacity(n);
            let mut sizes = Vec::with_capacity(n);
            let mut flags = Vec::with_capacity(n);
            let mut heap_offsets = Vec::with_capacity(if has_heap { n } else { 0 });
            let mut range_counts = Vec::with_capacity(n);
            let range_flag = if has_heap {
                D3D12_TILE_RANGE_FLAG_NONE
            } else {
                D3D12_TILE_RANGE_FLAG_NULL
            };
            for row in &group.rows {
                coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                    X: row.to,
                    Y: 0,
                    Z: 0,
                    Subresource: 0,
                });
                sizes.push(D3D12_TILE_REGION_SIZE {
                    NumTiles: row.tiles,
                    UseBox: false.into(),
                    ..Default::default()
                });
                flags.push(range_flag);
                if has_heap {
                    heap_offsets.push(row.from);
                }
                range_counts.push(row.tiles);
            }
            let offsets_ptr = has_heap.then_some(heap_offsets.as_ptr());
            // SAFETY: `coords`, `sizes`, `flags`, `range_counts`, and (when
            // `has_heap`) `heap_offsets` have exact length `n`, and `resolved`
            // retains the live resource and optional heap across this call.
            unsafe {
                self.mapper_queue.UpdateTileMappings(
                    &group.resource,
                    n as u32,
                    Some(coords.as_ptr()),
                    Some(sizes.as_ptr()),
                    group.heap.as_ref(),
                    n as u32,
                    Some(flags.as_ptr()),
                    offsets_ptr,
                    Some(range_counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            total_rows += n;
        }
        Ok(total_rows)
    }

    /// Copies a slice of `(off_in_cached, len)` spans in as few command-list
    /// submissions and GPU fence waits as `staging_cap` allows (turning ~1,000
    /// per-64-KiB synchronous round-trips into 1–2 batched transfers).
    fn copy_cached_batch(&self, runs: &[(usize, usize)]) {
        let coalesced = coalesce_copy_runs(runs);
        if coalesced.is_empty() {
            return;
        }
        let Some(cached) = &self.cached else {
            return;
        };
        let st_guard = self.copy_state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(st) = st_guard.as_ref() else {
            return;
        };
        let mut cursor = 0usize;
        let mut open = false;
        let mut any_nt = false;
        let flush = |open: &mut bool, cursor: &mut usize, any_nt: &mut bool| {
            if !*open {
                return;
            }
            if *any_nt {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: single coalesced `_mm_sfence()` before submitting the batch.
                unsafe {
                    std::arch::x86_64::_mm_sfence();
                }
                record_wc_sfence_emitted_tls();
                *any_nt = false;
            }
            // SAFETY: open recording command list on `st.allocator`.
            unsafe {
                if st.list.Close().is_ok() {
                    let lists = [Some(st.list.cast::<ID3D12CommandList>().unwrap())];
                    self.mapper_queue.ExecuteCommandLists(&lists);
                    self.signal_and_wait();
                }
            }
            *open = false;
            *cursor = 0;
        };
        for &(base_off, total_len) in &coalesced {
            let mut at = 0usize;
            while at < total_len {
                let avail = st.staging_cap.saturating_sub(cursor);
                if avail == 0 {
                    flush(&mut open, &mut cursor, &mut any_nt);
                    continue;
                }
                let step = (total_len - at).min(avail);
                if !open {
                    // SAFETY: previous batch completed via `signal_and_wait`.
                    if unsafe { st.allocator.Reset().is_err() || st.list.Reset(&st.allocator, None).is_err() }
                    {
                        return;
                    }
                    open = true;
                }
                let src = (cached.own_start + base_off + at) as *const u8;
                let dst_off = self.rebar_bytes + (base_off + at) as u64;
                // SAFETY: `src` is inside cached host RAM split; `cursor + step <= staging_cap`.
                unsafe {
                    if step >= WC_NT_MIN_BYTES {
                        if stream_copy_wc_unfenced(src, st.staging_ptr.add(cursor), step) {
                            any_nt = true;
                            record_wc_sfence_elided();
                        }
                    } else {
                        std::ptr::copy_nonoverlapping(src, st.staging_ptr.add(cursor), step);
                    }
                    st.list.CopyBufferRegion(
                        &self.reserved,
                        dst_off,
                        &st.staging,
                        cursor as u64,
                        step as u64,
                    );
                }
                cursor = (cursor + step).next_multiple_of(CACHE_LINE).min(st.staging_cap);
                at += step;
            }
        }
        flush(&mut open, &mut cursor, &mut any_nt);
    }

    /// Copies a `clwb` / announcement / `draw92` write inside the cached split into
    /// VRAM tiles (lock-free zero-fence `stream_copy_wc_unfenced` when `cached_cpu_ptr`
    /// is mapped on `GPU_UPLOAD`, else `copy_cached_span` staging fallback).
    pub(crate) fn clwb_copy(&self, addr: usize, bytes: usize) -> bool {
        let Some(cached) = &self.cached else {
            return false;
        };
        if !self.cached_cpu_ptr.is_null() {
            let dst_base = self.cached_cpu_ptr;
            let src_base = cached.own_start;
            cached.written_back_with_nt(addr, bytes, |off, n| {
                // SAFETY: `off..off+n` is verified inside `cached.len == cached_bytes`;
                // `src_base` and `dst_base` are both 64 KiB aligned and non-overlapping.
                // Coalesces WC/NT stores until one single trailing `_mm_sfence()` at
                // turn close (`flush_wc_if_dirty`) instead of stalling per `clwb`.
                let did_nt = unsafe {
                    stream_copy_wc_unfenced((src_base + off) as *const u8, dst_base.add(off), n)
                };
                mark_wc_dirty();
                did_nt
            })
        } else {
            cached.written_back_with(addr, bytes, |off, n| self.copy_cached_span(off, n))
        }
    }

    /// Copies a bulk FH1–FH3 or lasting-data region directly into WC VRAM tiles
    /// (coalesced 256B-unrolled AVX streaming when `cached_cpu_ptr` is mapped)
    /// or coalesced batched transfers (`DEFAULT` fallback), with ONE trailing
    /// `_mm_mfence` per pass and zero false retries from unrelated `clwb` writers.
    pub(crate) fn whole_copy(&self, addr: usize, bytes: usize) -> usize {
        let Some(cached) = &self.cached else {
            return 0;
        };
        if !self.cached_cpu_ptr.is_null() {
            let dst_base = self.cached_cpu_ptr;
            let src_base = cached.own_start;
            cached.whole_direct_coalesced_with(addr, bytes, |off, n| {
                // SAFETY: `off..off+n` is inside `cached.len == cached_bytes`;
                // `whole_direct_coalesced_with` executes one trailing `_mm_mfence()`
                // per pass, so `stream_copy_wc_unfenced` skips per-span `_mm_sfence()`.
                unsafe {
                    let _ = stream_copy_wc_unfenced((src_base + off) as *const u8, dst_base.add(off), n);
                }
            })
        } else {
            cached.whole_batched_with(addr, bytes, |runs| self.copy_cached_batch(runs))
        }
    }

    /// Syncs `LASTING` (`gpupool`) via zero-IPI coalesced AVX2 `vmovntdq`
    /// `whole_copy()`. Always copies the full `LASTING` span when used directly
    /// (or as the fallback when `lasting_diff` is unavailable / bypassed / disabled).
    pub(crate) fn whole_lasting_copy(&self, addr: usize, bytes: usize) -> LastingCopyStats {
        if !self.in_cached_split(addr, bytes) {
            return LastingCopyStats::default();
        }
        let copied = self.whole_copy(addr, bytes);
        LastingCopyStats {
            whole_bytes: copied as u64,
            ..Default::default()
        }
    }

    /// Streams ONLY dirty `LASTING` bytes produced by the VEH-safe AVX2
    /// `lasting_diff` scanner (cold `full_seed`, or coalesced `line_updates` +
    /// `tail_update` including forced 4 KiB pages from overlapping CPU writes)
    /// into `GPU_UPLOAD` with ONE single trailing `_mm_sfence()` at turn close
    /// (`NS3-2.1`). Falls back to `copy_cached_batch` on non-direct `DEFAULT` tiles.
    pub(crate) fn whole_lasting_copy_diff_payload(
        &self,
        addr: usize,
        bytes: usize,
        full_seed: Option<&[u8]>,
        spans: &[(usize, usize)],
        line_updates: &[(usize, [u8; 64])],
        tail_update: Option<&(usize, Vec<u8>)>,
        forced_pages: usize,
    ) -> LastingCopyStats {
        let Some(cached) = &self.cached else {
            return LastingCopyStats::default();
        };
        let Some((base_off, clipped_len)) = cached.inside(addr, bytes) else {
            return LastingCopyStats::default();
        };
        if addr < cached.own_start || clipped_len < bytes {
            return self.whole_lasting_copy(addr, bytes);
        }
        if let Some(seed) = full_seed {
            let n = seed.len().min(bytes);
            if !self.cached_cpu_ptr.is_null() {
                // SAFETY: `base_off + n <= cached.len == cached_bytes`; `seed` does not overlap WC buffer.
                unsafe {
                    let _ = stream_copy_wc_unfenced(seed.as_ptr(), self.cached_cpu_ptr.add(base_off), n);
                    #[cfg(target_arch = "x86_64")]
                    std::arch::x86_64::_mm_sfence();
                }
                record_wc_sfence_emitted_tls();
            } else {
                self.copy_cached_batch(&[(base_off, n)]);
            }
            return LastingCopyStats {
                initial_seed_bytes: n as u64,
                diff_bytes_copied: n as u64,
                diff_forced_pages: forced_pages as u64,
                ..Default::default()
            };
        }
        if spans.is_empty() && line_updates.is_empty() && tail_update.is_none() {
            return LastingCopyStats {
                skipped_clean_bytes: bytes as u64,
                diff_bytes_skipped: bytes as u64,
                diff_forced_pages: forced_pages as u64,
                ..Default::default()
            };
        }
        let mut copied = 0usize;
        if !self.cached_cpu_ptr.is_null() {
            // SAFETY: `base_off + off + n <= cached.len == cached_bytes` for all validated
            // `line_updates` and `tail_update` offsets; one trailing `_mm_sfence()` drains
            // every dirty span at turn close.
            copied = unsafe {
                write_diff_payload_to_wc(
                    self.cached_cpu_ptr.add(base_off),
                    bytes,
                    line_updates,
                    tail_update,
                )
            };
            if copied != 0 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: single turn-close WC/NT drain for all dirty `LASTING` lines.
                unsafe {
                    std::arch::x86_64::_mm_sfence();
                }
                record_wc_sfence_emitted_tls();
            }
        } else {
            let mut runs: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
            for &(sa, sb) in spans {
                let Some(len) = sb.checked_sub(sa) else { continue };
                if let Some((off, clipped)) = cached.inside(sa, len) {
                    runs.push((off, clipped));
                    copied = copied.saturating_add(clipped);
                }
            }
            if !runs.is_empty() {
                self.copy_cached_batch(&runs);
            }
        }
        let skipped = bytes.saturating_sub(copied);
        LastingCopyStats {
            incremental_bytes: copied as u64,
            skipped_clean_bytes: skipped as u64,
            diff_bytes_copied: copied as u64,
            diff_bytes_skipped: skipped as u64,
            diff_forced_pages: forced_pages as u64,
            ..Default::default()
        }
    }

    /// Advances the 6-frame granule tracker, unmapping any released tiles to NULL
    /// strictly before dropping retired backing heaps.
    pub(crate) fn advance_frame(&self, now_frame: u64) {
        let (unmap, retired_ids) = self
            .tracker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .advance_frame(now_frame);
        if !unmap.is_empty() {
            let unmap_rows = coalesce_null_unmap_rows(&unmap);
            let _ = self.map_groups(
                1,
                std::iter::once(Ok::<_, ()>((&self.reserved, None, unmap_rows))),
            );
            let fence_val = self.signal_and_wait();
            self.tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .recycle_unmapped(&unmap);
            let _ = (retired_ids, fence_val);
        }
        // Drain any retired heaps whose unmap-to-NULL fence has completed.
        // SAFETY: live fence.
        let completed = unsafe { self.mapper_fence.GetCompletedValue() };
        let mut rh = self.retired_heaps.lock().unwrap_or_else(|e| e.into_inner());
        while rh.front().is_some_and(|(f, _)| *f <= completed) {
            let _ = rh.pop_front();
        }
        let _ = (&self.rebar_heaps, &self.default_heaps);
    }

    pub(crate) fn shadow_view(&self) -> (ID3D12Resource, *mut u8, u64) {
        (self.reserved.clone(), self.rebar_cpu_ptr, self.gpu_va)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_lengths_preserve_120_rebar_and_100_cached() {
        let (rebar, cached) = split_lengths(220 << 20);
        assert_eq!(rebar, 120 << 20);
        assert_eq!(cached, 100 << 20);
        assert_eq!(split_lengths(80 << 20), (80 << 20, 0));
        assert_eq!(split_lengths(120 << 20), (120 << 20, 0));
        assert_eq!(split_lengths((120 << 20) + 1), (120 << 20, GRANULE));
    }

    #[test]
    fn double_leave_guard_blocks_premature_tile_unmap_and_recycle() {
        let mut t = GranuleTracker::new();
        t.add_heap(4);
        assert_eq!(t.hold(10), Some((0, 0)));
        assert!(t.is_mapped(10));

        // Leave at frame 1, re-hold at frame 3, leave again at frame 4.
        t.let_go(10, 1);
        assert_eq!(t.hold(10), None, "still mapped while awaiting 6-frame expiry");
        t.let_go(10, 4);

        // At frame 7 (1 + 6), the stale frame-1 entry MUST be skipped (`double_leave_saved == 1`).
        let (unmap7, _) = t.advance_frame(7);
        assert!(unmap7.is_empty(), "stale leave must NOT unmap tile early");
        assert_eq!(t.double_leave_saved(), 1);
        assert!(t.is_mapped(10));

        // At frame 10 (4 + 6), the authoritative leave retires tile (0, 0) for NULL unmap.
        let (unmap10, _) = t.advance_frame(10);
        assert_eq!(unmap10, vec![RetiredTile { granule: 10, heap: 0, tile: 0 }]);
        assert!(!t.is_mapped(10));
        // Tile cannot be reallocated until caller confirms `UpdateTileMappings(NULL)` completed.
        assert_eq!(t.hold(20), Some((0, 1)));
        t.recycle_unmapped(&unmap10);
        assert_eq!(t.hold(21), Some((0, 0)));
    }

    #[test]
    fn cached_split_retries_dirty_64k_granule_after_concurrent_clwb() {
        const LEN: usize = 2 * GRANULE as usize;
        let own = vec![0u32; LEN / 4];
        let mut card = vec![0u32; LEN / 4];
        let base = own.as_ptr() as usize;
        let split = CachedSplit::new(base, LEN);
        let calls = std::cell::Cell::new(0usize);
        let copied = split.whole_with(base, LEN, |off, n| {
            let step = calls.get();
            calls.set(step + 1);
            if step == 0 {
                // Simulate concurrent `clwb` bumping granule 0 mid-copy.
                let _ = split.written_back_with(base + 16, 64, |_, _| {});
                // Write stale bytes first; retry must overwrite them cleanly.
                let src = unsafe { std::slice::from_raw_parts((base + off) as *const u8, n) };
                let dst = unsafe { std::slice::from_raw_parts_mut(card.as_mut_ptr().cast::<u8>().add(off), n) };
                dst.copy_from_slice(src);
                dst[16] = 0xAA;
            } else {
                let src = unsafe { std::slice::from_raw_parts((base + off) as *const u8, n) };
                let dst = unsafe { std::slice::from_raw_parts_mut(card.as_mut_ptr().cast::<u8>().add(off), n) };
                dst.copy_from_slice(src);
            }
        });
        assert_eq!(split.retries(), 1);
        assert_eq!(copied, 3 * GRANULE as usize);
        assert_eq!(card[4], 0, "retry overwrote stale granule 0 bytes");
        assert!(!split.written_back_with(base + LEN, 64, |_, _| {}));
    }

    #[test]
    fn whole_lasting_never_skips_plain_cpu_writes_without_clwb() {
        const G: usize = GRANULE as usize;
        const LEN: usize = 4 * G;
        let mut own = vec![0x11u8; LEN];
        let mut card = vec![0u8; LEN];
        let base = own.as_ptr() as usize;
        let split = CachedSplit::new(base, LEN);
        let lasting_addr = base + G;
        let lasting_len = 3 * G;

        // Turn 1: full coalesced copy of `LASTING`.
        let c1 = split.whole_direct_coalesced_with(lasting_addr, lasting_len, |off, n| {
            let src = unsafe { std::slice::from_raw_parts((base + off) as *const u8, n) };
            card[off..off + n].copy_from_slice(src);
        });
        assert_eq!(c1, lasting_len);
        assert!(card[G..LEN].iter().all(|&b| b == 0x11));

        // Mutate `LASTING` with plain CPU stores (no `clwb` / `written_back_with`):
        // Turn 2 MUST still propagate the new bytes to `card` (never freeze at boot!).
        own[2 * G + 64] = 0x5A;
        let c2 = split.whole_direct_coalesced_with(lasting_addr, lasting_len, |off, n| {
            let src = unsafe { std::slice::from_raw_parts((base + off) as *const u8, n) };
            card[off..off + n].copy_from_slice(src);
        });
        assert_eq!(c2, lasting_len);
        assert_eq!(card[2 * G + 64], 0x5A);
        assert_eq!(split.retries(), 0);
    }

    #[test]
    fn whole_batched_coalesces_contiguous_granules_and_retries_only_dirty() {
        const LEN: usize = 4 * GRANULE as usize;
        let own = vec![0u8; LEN];
        let base = own.as_ptr() as usize;
        let split = CachedSplit::new(base, LEN);
        let mut batches: Vec<Vec<(usize, usize)>> = Vec::new();
        let copied = split.whole_batched_with(base, LEN, |runs| {
            batches.push(runs.to_vec());
            if batches.len() == 1 {
                // Concurrent clwb touches only granule 2; only granule 2 should be re-sent.
                let _ = split.written_back_with(base + 2 * GRANULE as usize + 8, 32, |_, _| {});
            }
        });
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0], vec![(0, LEN)], "initial pass coalesces all 4 granules into 1 span");
        assert_eq!(
            batches[1],
            vec![(2 * GRANULE as usize, GRANULE as usize)],
            "retry re-submits only bumped granule 2"
        );
        assert_eq!(split.retries(), 1);
        assert_eq!(copied, LEN + GRANULE as usize);
        assert!(split.inside(base + GRANULE as usize, 64).is_some());
        assert!(split.inside(base - 16, 16).is_none());
    }

    #[test]
    fn whole_direct_retries_dirty_granule_and_bumps_piece_generation_without_ipi() {
        const LEN: usize = 3 * GRANULE as usize;
        let own = vec![0x33u8; LEN];
        let mut card = vec![0u8; LEN];
        let base = own.as_ptr() as usize;
        let split = CachedSplit::new(base, LEN);

        // Outside active `whole_*`, `written_back_with` skips `pieces[]` writes
        // to avoid 110 KiB L1/L2 cache thrashing; inside active `whole_*`,
        // Dekker `whole_active > 0` bumps `pieces[]` atomically before & after `copy`.
        assert!(split.written_back_with(base + 16, 92, |_, _| {}));
        assert_eq!(split.pieces[0].0.load(Relaxed), 0);

        let ipi_before = CONTIG_IPI_AVOIDED.load(Relaxed);
        let calls = std::cell::Cell::new(0usize);
        let copied = split.whole_direct_with(base, LEN, |off, n| {
            let step = calls.get();
            calls.set(step + 1);
            let dst = unsafe { std::slice::from_raw_parts_mut(card.as_mut_ptr().add(off), n) };
            let src = unsafe { std::slice::from_raw_parts((base + off) as *const u8, n) };
            dst.copy_from_slice(src);
            if step == 1 {
                // Concurrent `written_back_with` MUST bump granule 1 and trigger one retry.
                dst[8] = 0xEE;
                assert!(split.written_back_with(base + GRANULE as usize + 8, 64, |_, _| {}));
            }
        });
        assert!(CONTIG_IPI_AVOIDED.load(Relaxed) > ipi_before);
        assert!(split.pieces[1].0.load(Relaxed) >= 2);
        assert_eq!(split.retries(), 1);
        assert_eq!(copied, LEN + GRANULE as usize);
        assert_eq!(card[GRANULE as usize + 8], 0x33, "retry overwrote stale granule 1 bytes");
    }

    #[test]
    fn cached_split_dekker_concurrent_written_back_and_whole_direct_converge() {
        use std::sync::Arc;
        const LEN: usize = 2 * GRANULE as usize;
        let own: Arc<Box<[AtomicU64]>> = Arc::new((0..LEN / 8).map(|_| AtomicU64::new(0)).collect());
        let card: Arc<Box<[AtomicU64]>> = Arc::new((0..LEN / 8).map(|_| AtomicU64::new(0)).collect());
        let own_base = own.as_ptr() as usize;
        let card_base = card.as_ptr() as usize;
        let split = Arc::new(CachedSplit::new(own_base, LEN));
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ipi_before = CONTIG_IPI_AVOIDED.load(Relaxed);

        std::thread::scope(|s| {
            let own_w = own.clone();
            let card_w = card.clone();
            let split_w = split.clone();
            let done_w = done.clone();
            let writer = s.spawn(move || {
                for step in 1u64..=2000 {
                    let word = (step as usize * 7) % (LEN / 8);
                    let addr = own_base + word * 8;
                    own_w[word].store(step, Relaxed);
                    split_w.written_back_with(addr, 8, |off, _| {
                        let idx = off / 8;
                        card_w[idx].store(own_w[idx].load(Relaxed), Relaxed);
                    });
                }
                done_w.store(true, Release);
            });

            let own_r = own.clone();
            let card_r = card.clone();
            let split_r = split.clone();
            let done_r = done.clone();
            let bulk = s.spawn(move || {
                while !done_r.load(Acquire) {
                    split_r.whole_direct_with(own_base, LEN, |off, n| {
                        let start = off / 8;
                        let count = n / 8;
                        for i in start..start + count {
                            card_r[i].store(own_r[i].load(Relaxed), Relaxed);
                        }
                    });
                }
                // Final pass once writer finishes must leave card identical to own.
                split_r.whole_direct_with(own_base, LEN, |off, n| {
                    let start = off / 8;
                    let count = n / 8;
                    for i in start..start + count {
                        card_r[i].store(own_r[i].load(Relaxed), Relaxed);
                    }
                });
            });

            writer.join().unwrap();
            bulk.join().unwrap();
        });

        assert!(CONTIG_IPI_AVOIDED.load(Relaxed) > ipi_before);
        for i in 0..LEN / 8 {
            assert_eq!(
                card[i].load(Relaxed),
                own[i].load(Relaxed),
                "word {i} diverged after concurrent written_back_with + whole_direct_with"
            );
        }
        let _ = card_base;
    }

    #[test]
    fn tls_epoch_scanner_32_slots_o1_clean_skip_and_odd_writer_wait() {
        use std::sync::{Arc, mpsc};
        assert_eq!(TLS_EPOCH_SLOTS, 32);
        assert_eq!(std::mem::align_of::<CachePadded<AtomicU64>>(), 64);
        assert_eq!(std::mem::size_of::<CachePadded<AtomicU64>>(), 64);
        assert_eq!(CONTIG_IPI_CALLS.load(Relaxed), 0);

        // 1. Bulk coalesced copy avoids kernel IPIs (`CONTIG_IPI_AVOIDED` increments, `CONTIG_IPI_CALLS == 0`).
        const G: usize = GRANULE as usize;
        let own = vec![0x42u8; 2 * G];
        let base = own.as_ptr() as usize;
        let split = CachedSplit::new(base, 2 * G);
        let ipi_avoided_before = CONTIG_IPI_AVOIDED.load(Relaxed);
        let mut called = false;
        let copied = split.whole_direct_coalesced_with(base, 2 * G, |_, _| {
            called = true;
        });
        assert!(called, "whole_direct_coalesced_with must stream full span");
        assert_eq!(copied, 2 * G);
        assert!(CONTIG_IPI_AVOIDED.load(Relaxed) > ipi_avoided_before);
        assert_eq!(CONTIG_IPI_CALLS.load(Relaxed), 0);

        // 2. Odd-writer spin-wait completes only after writer transitions odd -> even.
        let table = Arc::new(TlsEpochTable::new());
        let payload = Arc::new(AtomicU64::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (snap_tx, snap_rx) = mpsc::channel();

        let table_w = table.clone();
        let payload_w = payload.clone();
        let writer = std::thread::spawn(move || {
            let slot = Some(3usize);
            let tok = table_w.enter_tso(slot);
            assert!(tok.is_some());
            // Re-entrant entry on same slot is a no-op returning None.
            assert!(table_w.enter_tso(slot).is_none());
            assert!(table_w.is_any_odd(None));
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            payload_w.store(0xDEAD_BEEF, Release);
            table_w.exit(slot, tok);
        });

        entered_rx.recv().unwrap();
        let table_s = table.clone();
        let payload_s = payload.clone();
        let scanner = std::thread::spawn(move || {
            let snap = table_s.wait_idle_and_snapshot(Some(7));
            snap_tx.send((snap, payload_s.load(Acquire))).unwrap();
        });

        std::thread::sleep(std::time::Duration::from_millis(2));
        release_tx.send(()).unwrap();
        let (snap, seen) = snap_rx.recv().unwrap();
        writer.join().unwrap();
        scanner.join().unwrap();

        assert_eq!(seen, 0xDEAD_BEEF, "scanner must observe writer payload after odd -> even");
        assert_eq!(snap.slots[3] & 1, 0, "snapshot slot must be even (idle)");
        assert_eq!(snap.slots[3], 2);
        assert!(!table.changed_since(&snap));

        // Subsequent writer bump on slot 3 is detected by `changed_since`.
        let tok2 = table.enter_tso(Some(3));
        assert!(table.changed_since(&snap), "odd active writer must invalidate snapshot");
        table.exit(Some(3), tok2);
        assert!(table.changed_since(&snap), "completed +2 writer must invalidate snapshot");
        assert_eq!(CONTIG_IPI_CALLS.load(Relaxed), 0);
    }

    #[test]
    fn coalesced_wc_sfence_counts_elided_and_emits_once_per_turn() {
        let _ = flush_wc_if_dirty();
        let elided_before = CONTIG_WC_SFENCES_ELIDED.load(Relaxed);
        let emitted_before = CONTIG_WC_SFENCES_EMITTED.load(Relaxed);
        let direct_before = CONTIG_REBAR_DIRECT_BYTES.load(Relaxed);

        for _ in 0..8 {
            record_wc_sfence_elided();
        }
        record_rebar_direct_bytes_tls(4096);
        assert!(flush_wc_if_dirty(), "first turn close must emit one _mm_sfence()");
        assert!(!flush_wc_if_dirty(), "second clean turn close must emit zero _mm_sfence()");
        flush_contig_tls_stats();

        assert!(CONTIG_WC_SFENCES_ELIDED.load(Relaxed) >= elided_before + 8);
        assert!(CONTIG_WC_SFENCES_EMITTED.load(Relaxed) >= emitted_before + 1);
        assert!(CONTIG_REBAR_DIRECT_BYTES.load(Relaxed) >= direct_before + 4096);
    }

    #[test]
    fn rebar_safety_boundary_blocks_upper_cached_split_and_honors_kill_switch() {
        let start = 0x1000_0000u64;
        let rebar = REBAR_SPLIT_BYTES;
        let rebar_end = (start + rebar) as usize;
        let upper_end = (start + rebar + CACHED_SPLIT_BYTES) as usize;

        // Valid lower [0, 120 MiB) spans.
        assert!(validate_rebar_bounds(start, rebar, start as usize, start as usize + 92));
        assert!(validate_rebar_bounds(start, rebar, start as usize, rebar_end));
        // Upper [120, 220 MiB) CPU-read split MUST be rejected.
        assert!(!validate_rebar_bounds(start, rebar, rebar_end, rebar_end + 64));
        assert!(!validate_rebar_bounds(start, rebar, rebar_end, upper_end));
        // Straddling [119 MiB, 121 MiB) and misconfigured > 120 MiB MUST be rejected.
        assert!(!validate_rebar_bounds(start, rebar, rebar_end - 4096, rebar_end + 4096));
        assert!(!validate_rebar_bounds(start, rebar + GRANULE, start as usize, start as usize + 64));
        // Empty / inverted / below-start MUST be rejected.
        assert!(!validate_rebar_bounds(start, rebar, start as usize, start as usize));
        assert!(!validate_rebar_bounds(start, rebar, start as usize - 64, start as usize + 64));

        // `LARP_CONTIGUOUS_GFX_HEAP` full-ReBAR auto-policy (`NS3-2.1`):
        // - Any full-ReBAR GPU with known VRAM (<= 10 GiB and > 10 GiB): auto ON, =0|off|false|no disables.
        // - Non-ReBAR: always OFF even if =1.
        // - Unknown VRAM (0): OFF on auto.
        const GIB: u64 = 1 << 30;
        assert!(resolve_contiguous_heap_policy(None, 8 * GIB, true));
        assert!(resolve_contiguous_heap_policy(Some(""), 8 * GIB, true));
        assert!(resolve_contiguous_heap_policy(Some("auto"), 10 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("0"), 8 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("off"), 8 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("false"), 8 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("no"), 8 * GIB, true));
        assert!(resolve_contiguous_heap_policy(None, 12 * GIB, true));
        assert!(resolve_contiguous_heap_policy(Some("auto"), 16 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("0"), 12 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("off"), 12 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("false"), 16 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(Some("no"), 16 * GIB, true));
        assert!(resolve_contiguous_heap_policy(Some("1"), 12 * GIB, true));
        assert!(resolve_contiguous_heap_policy(Some("on"), 12 * GIB, true));
        assert!(resolve_contiguous_heap_policy(Some("true"), 12 * GIB, true));
        assert!(resolve_contiguous_heap_policy(Some("yes"), 12 * GIB, true));
        assert!(!resolve_contiguous_heap_policy(None, 8 * GIB, false));
        assert!(!resolve_contiguous_heap_policy(Some("1"), 8 * GIB, false));
        assert!(!resolve_contiguous_heap_policy(None, 0, true));
        assert!(!resolve_contiguous_heap_policy(Some("auto"), 0, true));
    }

    #[test]
    fn stream_copy_wc_matches_bytes_and_gates_sfence_on_nt() {
        #[repr(align(64))]
        struct Aligned([u8; 70_000]);

        let mut src = Box::new(Aligned([0u8; 70_000]));
        let mut dst = Box::new(Aligned([0u8; 70_000]));
        for (i, b) in src.0.iter_mut().enumerate() {
            *b = ((i * 31 + 17) & 0xFF) as u8;
        }
        let sizes = [1usize, 7, 63, 64, 92, 128, 512, 4096, 65536];
        let modes = [
            (0usize, 0usize),
            (13usize, 13usize),
            (13usize, 29usize),
        ];
        for (src_off, dst_off) in modes {
            for size in sizes {
                dst.0.fill(0xA5);
                // `stream_lines_avx` aligns on `to` and uses `_mm256_loadu_si256`,
                // so every `>= WC_NT_MIN_BYTES` span uses NT stores on x86-64.
                let expect_nt = cfg!(target_arch = "x86_64") && size >= WC_NT_MIN_BYTES;
                // SAFETY: non-overlapping heap buffers within bounds.
                let did_nt = unsafe {
                    stream_copy_wc_unfenced(
                        src.0.as_ptr().add(src_off),
                        dst.0.as_mut_ptr().add(dst_off),
                        size,
                    )
                };
                assert_eq!(did_nt, expect_nt, "size={size} src_off={src_off} dst_off={dst_off}");
                assert_eq!(
                    &dst.0[dst_off..dst_off + size],
                    &src.0[src_off..src_off + size],
                    "unfenced mismatch size={size} src_off={src_off} dst_off={dst_off}"
                );
                assert!(dst.0[..dst_off].iter().all(|&b| b == 0xA5));
                assert!(dst.0[dst_off + size..].iter().all(|&b| b == 0xA5));

                dst.0.fill(0x5A);
                // SAFETY: non-overlapping heap buffers within bounds.
                unsafe {
                    stream_copy_wc(
                        src.0.as_ptr().add(src_off),
                        dst.0.as_mut_ptr().add(dst_off),
                        size,
                    );
                }
                assert_eq!(
                    &dst.0[dst_off..dst_off + size],
                    &src.0[src_off..src_off + size],
                    "fenced mismatch size={size} src_off={src_off} dst_off={dst_off}"
                );
                assert!(dst.0[..dst_off].iter().all(|&b| b == 0x5A));
                assert!(dst.0[dst_off + size..].iter().all(|&b| b == 0x5A));
            }
        }
    }

    #[test]
    fn stream_copy_wc_avx512_avx2_scalar_parity() {
        #[repr(align(64))]
        struct Aligned([u8; 70_000]);

        let mut src = Box::new(Aligned([0u8; 70_000]));
        let mut dst_ref = Box::new(Aligned([0u8; 70_000]));
        let mut dst_dispatch = Box::new(Aligned([0u8; 70_000]));
        for (i, b) in src.0.iter_mut().enumerate() {
            *b = ((i * 73 + 29) ^ (i >> 5)) as u8;
        }

        // Sweep every length in `0..=4096+73` rotating `(src_off, dst_off)` through all `0..64` alignments.
        for size in 0..=(WC_NT_MIN_BYTES + 73) {
            let dst_off = size & 63;
            let src_off = (size * 7 + 13) & 63;
            dst_ref.0[..dst_off + size + 16].fill(0xC3);
            dst_dispatch.0[..dst_off + size + 16].fill(0xC3);
            // SAFETY: non-overlapping heap buffers within bounds.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.0.as_ptr().add(src_off),
                    dst_ref.0.as_mut_ptr().add(dst_off),
                    size,
                );
                let did_nt = stream_copy_wc_unfenced(
                    src.0.as_ptr().add(src_off),
                    dst_dispatch.0.as_mut_ptr().add(dst_off),
                    size,
                );
                if did_nt {
                    #[cfg(target_arch = "x86_64")]
                    std::arch::x86_64::_mm_sfence();
                }
                assert_eq!(
                    did_nt,
                    cfg!(target_arch = "x86_64") && size >= WC_NT_MIN_BYTES,
                    "did_nt mismatch size={size} src_off={src_off} dst_off={dst_off}"
                );
            }
            assert_eq!(
                &dst_dispatch.0[..dst_off + size + 16],
                &dst_ref.0[..dst_off + size + 16],
                "dispatch mismatch size={size} src_off={src_off} dst_off={dst_off}"
            );
        }

        #[cfg(target_arch = "x86_64")]
        {
            let has_avx512f = std::arch::is_x86_feature_detected!("avx512f");
            assert_eq!(
                wc_stream_avx512_active(),
                has_avx512f,
                "wc_stream_avx512_active must track runtime AVX-512F detection after >=4096B stream"
            );
            // Direct `stream_lines_avx` vs `stream_lines_avx512` vs scalar parity across
            // all 64B-multiple lengths in `0..=4096+64` and unaligned source offsets `0..64`.
            let mut dst_avx2 = Box::new(Aligned([0u8; 70_000]));
            let mut dst_avx512 = has_avx512f.then(|| Box::new(Aligned([0u8; 70_000])));
            for lines_bytes in (0..=(WC_NT_MIN_BYTES + CACHE_LINE)).step_by(CACHE_LINE) {
                let src_off = (lines_bytes / CACHE_LINE) & 63;
                dst_ref.0[..lines_bytes + 64].fill(0x96);
                dst_avx2.0[..lines_bytes + 64].fill(0x96);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.0.as_ptr().add(src_off),
                        dst_ref.0.as_mut_ptr(),
                        lines_bytes,
                    );
                    stream_lines_avx(
                        src.0.as_ptr().add(src_off),
                        dst_avx2.0.as_mut_ptr(),
                        lines_bytes,
                    );
                    std::arch::x86_64::_mm_sfence();
                }
                assert_eq!(
                    &dst_avx2.0[..lines_bytes + 64],
                    &dst_ref.0[..lines_bytes + 64],
                    "stream_lines_avx mismatch bytes={lines_bytes} src_off={src_off}"
                );
                if let Some(dst_avx512) = dst_avx512.as_mut() {
                    dst_avx512.0[..lines_bytes + 64].fill(0x96);
                    unsafe {
                        stream_lines_avx512(
                            src.0.as_ptr().add(src_off),
                            dst_avx512.0.as_mut_ptr(),
                            lines_bytes,
                        );
                        std::arch::x86_64::_mm_sfence();
                    }
                    assert_eq!(
                        &dst_avx512.0[..lines_bytes + 64],
                        &dst_ref.0[..lines_bytes + 64],
                        "stream_lines_avx512 mismatch bytes={lines_bytes} src_off={src_off}"
                    );
                }
            }
            // Exhaustive `0..64` source/destination alignments on key boundary lengths.
            for &size in &[0usize, 1, 63, 64, 65, 255, 256, 257, 4095, 4096, 4097, 4169, 65536] {
                for &(src_off, dst_off) in &[(0usize, 0usize), (1, 63), (63, 1), (13, 29), (37, 0), (0, 37)] {
                    dst_ref.0[..dst_off + size + 16].fill(0xE1);
                    dst_dispatch.0[..dst_off + size + 16].fill(0xE1);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.0.as_ptr().add(src_off),
                            dst_ref.0.as_mut_ptr().add(dst_off),
                            size,
                        );
                        let did_nt = stream_copy_wc_unfenced(
                            src.0.as_ptr().add(src_off),
                            dst_dispatch.0.as_mut_ptr().add(dst_off),
                            size,
                        );
                        if did_nt {
                            std::arch::x86_64::_mm_sfence();
                        }
                        assert_eq!(did_nt, size >= WC_NT_MIN_BYTES);
                    }
                    assert_eq!(
                        &dst_dispatch.0[..dst_off + size + 16],
                        &dst_ref.0[..dst_off + size + 16],
                        "boundary mismatch size={size} src_off={src_off} dst_off={dst_off}"
                    );
                }
            }
        }
    }

    #[test]
    fn stream_lines_avx512_all_64_offsets_and_512b_unroll() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx512f") {
                return;
            }
            #[repr(align(64))]
            struct Aligned([u8; 8192]);
            let mut src = Box::new(Aligned([0u8; 8192]));
            let mut dst_ref = Box::new(Aligned([0u8; 8192]));
            let mut dst_got = Box::new(Aligned([0u8; 8192]));
            for (i, b) in src.0.iter_mut().enumerate() {
                *b = ((i * 97 + 43) ^ (i >> 4)) as u8;
            }
            for &lines_bytes in &[
                0usize, 64, 128, 192, 256, 320, 384, 448, 512, 576, 704, 832, 896, 960, 1024, 4096,
            ] {
                for src_off in 0..CACHE_LINE {
                    dst_ref.0[..lines_bytes + CACHE_LINE].fill(0x7E);
                    dst_got.0[..lines_bytes + CACHE_LINE].fill(0x7E);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src.0.as_ptr().add(src_off),
                            dst_ref.0.as_mut_ptr(),
                            lines_bytes,
                        );
                        stream_lines_avx512(
                            src.0.as_ptr().add(src_off),
                            dst_got.0.as_mut_ptr(),
                            lines_bytes,
                        );
                        std::arch::x86_64::_mm_sfence();
                    }
                    assert_eq!(
                        &dst_got.0[..lines_bytes + CACHE_LINE],
                        &dst_ref.0[..lines_bytes + CACHE_LINE],
                        "stream_lines_avx512 mismatch bytes={lines_bytes} src_off={src_off}"
                    );
                }
            }
        }
    }

    #[test]
    fn unrelated_concurrent_clwb_causes_zero_whole_retries_and_zero_extra_bytes() {
        use std::sync::Arc;
        const G: usize = GRANULE as usize;
        const LEN: usize = 4 * G;
        let own = vec![0x7Au8; LEN];
        let mut card = vec![0u8; LEN];
        let base = own.as_ptr() as usize;
        let split = Arc::new(CachedSplit::new(base, LEN));

        // 1. Synchronous unrelated granule clwb during `whole_direct_coalesced_with`
        //    must break immediately with 0 retries and 0 extra bytes copied.
        let mut runs_seen = Vec::new();
        let copied = split.whole_direct_coalesced_with(base, 2 * G, |off, n| {
            runs_seen.push((off, n));
            // Touch unrelated granule 3 outside `[0, 2*G)` while bulk copy runs.
            assert!(split.written_back_with(base + 3 * G + 32, 92, |_, _| {}));
            let src = unsafe { std::slice::from_raw_parts((base + off) as *const u8, n) };
            let dst = unsafe { std::slice::from_raw_parts_mut(card.as_mut_ptr().add(off), n) };
            dst.copy_from_slice(src);
        });
        assert_eq!(runs_seen, vec![(0, 2 * G)], "contiguous granules must coalesce into one run");
        assert_eq!(copied, 2 * G, "unrelated granule write must NOT re-copy FH span");
        assert_eq!(split.retries(), 0, "unrelated granule write must cause ZERO whole_retries");
        assert!(card[..2 * G].iter().all(|&b| b == 0x7A));

        // 2. Multi-threaded storm of `clwb` writes on unrelated granule 3 while
        //    repeatedly bulk-copying granules `0..2`: still ZERO retries!
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let split_w = split.clone();
        let done_w = done.clone();
        let writer = std::thread::spawn(move || {
            while !done_w.load(Acquire) {
                let _ = split_w.written_back_with(base + 3 * G + 64, 128, |_, _| {});
            }
        });
        let mut total = 0usize;
        for _ in 0..64 {
            total += split.whole_direct_coalesced_with(base, 2 * G, |_off, _n| {
                std::hint::spin_loop();
            });
        }
        done.store(true, Release);
        writer.join().unwrap();
        assert_eq!(total, 64 * 2 * G, "zero extra bytes under concurrent unrelated clwb storm");
        assert_eq!(split.retries(), 0, "zero retries under concurrent unrelated clwb storm");
    }

    #[test]
    fn write_diff_payload_to_wc_avx2_nt_matches_reference_multi_run() {
        #[repr(align(64))]
        struct Aligned([u8; 2048]);

        let make_line = |tag: u8| -> [u8; 64] {
            let mut line = [0u8; 64];
            for (i, b) in line.iter_mut().enumerate() {
                *b = tag.wrapping_mul(37).wrapping_add(i as u8);
            }
            line
        };

        let max_len = 1408usize;
        let line_updates = vec![
            (0usize, make_line(1)),
            (64usize, make_line(2)),
            (128usize, make_line(3)),
            (192usize, make_line(4)),
            (512usize, make_line(5)),
            (1024usize, make_line(6)),
            (1088usize, make_line(7)),
            (1152usize, make_line(8)),
            // Beyond `max_len`: must stop cleanly without writing out of bounds.
            (max_len, make_line(9)),
        ];
        let tail = (1280usize, (0u8..13).map(|b| 0xC0u8.wrapping_add(b)).collect::<Vec<u8>>());

        let mut expected = vec![0xA5u8; 2048];
        for (off, line) in &line_updates {
            if *off < max_len {
                expected[*off..*off + 64].copy_from_slice(line);
            }
        }
        expected[tail.0..tail.0 + tail.1.len()].copy_from_slice(&tail.1);

        // 1. 64B-aligned destination exercises AVX2 `vmovntdq` path on x86-64.
        let mut dst = Box::new(Aligned([0xA5u8; 2048]));
        assert_eq!((dst.0.as_ptr() as usize) & 63, 0);
        // SAFETY: `dst` is 64B-aligned, writable across `max_len`, and disjoint.
        let copied = unsafe {
            let n = write_diff_payload_to_wc(
                dst.0.as_mut_ptr(),
                max_len,
                &line_updates,
                Some(&tail),
            );
            #[cfg(target_arch = "x86_64")]
            std::arch::x86_64::_mm_sfence();
            n
        };
        assert_eq!(copied, 8 * 64 + 13);
        assert_eq!(&dst.0[..], &expected[..]);

        // 2. Misaligned destination (`+16 B`) must safely fall back to scalar copy.
        let mut unaligned = Box::new(Aligned([0x5Au8; 2048]));
        let small = vec![(0usize, make_line(11)), (64usize, make_line(12))];
        let mut unaligned_expected = vec![0x5Au8; 2048];
        unaligned_expected[16..80].copy_from_slice(&small[0].1);
        unaligned_expected[80..144].copy_from_slice(&small[1].1);
        // SAFETY: valid writable non-overlapping slice within `unaligned`.
        let copied_fallback = unsafe {
            write_diff_payload_to_wc(
                unaligned.0.as_mut_ptr().add(16),
                256,
                &small,
                None,
            )
        };
        assert_eq!(copied_fallback, 128);
        assert_eq!(&unaligned.0[..], &unaligned_expected[..]);
    }

    #[test]
    fn contiguous_heap_residency_pin_exempts_sub_8_5_gib_gpus() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let threshold = 8 * GIB + 512 * MIB;

        assert!(!should_pin_contiguous_heap(0));
        assert!(!should_pin_contiguous_heap(3 * GIB));
        assert!(!should_pin_contiguous_heap(8 * GIB));
        assert!(!should_pin_contiguous_heap(threshold));
        assert!(should_pin_contiguous_heap(threshold + 1));
        assert!(should_pin_contiguous_heap(10 * GIB));
        assert!(should_pin_contiguous_heap(12 * GIB));
        assert!(should_pin_contiguous_heap(16 * GIB));
    }

    #[test]
    fn pcie_crawl_detector_requires_sustained_band_and_rejects_transient_spikes() {
        let mut det = CrawlDetector::new();

        // 7 consecutive slow frames are not enough.
        for _ in 0..(CRAWL_SUSTAINED_FRAMES - 1) {
            assert!(!det.observe(300.0, true, false, false, true));
        }
        // Single normal frame resets streak.
        assert!(!det.observe(16.0, true, false, false, true));
        for _ in 0..(CRAWL_SUSTAINED_FRAMES - 1) {
            assert!(!det.observe(250.0, true, false, false, true));
        }
        // TDR spike (> 10_000 ms), NaN, inf, loading, precompile, and bench all reset streak.
        assert!(!det.observe(10_000.1, true, false, false, true));
        for _ in 0..(CRAWL_SUSTAINED_FRAMES - 1) {
            assert!(!det.observe(400.0, true, false, false, true));
        }
        assert!(!det.observe(f64::NAN, true, false, false, true));
        assert!(!det.observe(400.0, false, false, false, true));
        assert!(!det.observe(400.0, true, true, false, true));
        assert!(!det.observe(400.0, true, false, true, true));
        assert!(!det.observe(400.0, true, false, false, false));
        assert!(!det.observe(f64::INFINITY, true, false, false, true));
        assert!(!det.observe(249.9, true, false, false, true));

        // 8 consecutive valid in-world crawl frames trigger once and latch.
        for _ in 0..(CRAWL_SUSTAINED_FRAMES - 1) {
            assert!(!det.observe(CRAWL_GPU_MS, true, false, false, true));
        }
        assert!(det.observe(CRAWL_TDR_GUARD_MS, true, false, false, true));
        assert!(!det.observe(500.0, true, false, false, true));
    }

    #[test]
    fn pcie_crawl_marker_roundtrips_and_invalidates_on_gpu_driver_or_os_change() {
        let key = format_crawl_pc_key("RTX 5060 Ti\r\n", "32.0.15.6636\n", 26100);
        assert_eq!(key, "RTX 5060 Ti, driver 32.0.15.6636, Windows 26100");

        let copies_txt = CrawlNote::Copies.format_marker(&key);
        assert_eq!(copies_txt, "copies: RTX 5060 Ti, driver 32.0.15.6636, Windows 26100\n");
        assert_eq!(CrawlNote::parse(&copies_txt, &key), Some(CrawlNote::Copies));
        assert_eq!(CrawlNote::parse(&copies_txt, "RTX 5060 Ti, driver 32.0.15.7000, Windows 26100"), None);
        assert_eq!(CrawlNote::parse(&copies_txt, "RTX 5060 Ti, driver 32.0.15.6636, Windows 26200"), None);
        assert_eq!(CrawlNote::parse(&copies_txt, "RX 6700 XT, driver 32.0.15.6636, Windows 26100"), None);

        let no_use_txt = CrawlNote::NoUse.format_marker(&key);
        assert_eq!(no_use_txt, "no use: RTX 5060 Ti, driver 32.0.15.6636, Windows 26100\n");
        assert_eq!(CrawlNote::parse(&no_use_txt, &key), Some(CrawlNote::NoUse));
        assert_eq!(CrawlNote::parse("garbage: RTX 5060 Ti, driver 32.0.15.6636, Windows 26100\n", &key), None);

        // Transition: first crawl on direct path -> Copies; crawl while demoted -> NoUse; no re-loop.
        assert_eq!(CrawlNote::next_after_crawl(false, true, None), Some(CrawlNote::Copies));
        assert_eq!(CrawlNote::next_after_crawl(true, false, Some(CrawlNote::Copies)), Some(CrawlNote::NoUse));
        assert_eq!(CrawlNote::next_after_crawl(false, true, Some(CrawlNote::NoUse)), None);
        assert_eq!(CrawlNote::next_after_crawl(false, false, None), None);

        // Policy honors crawl demotion only on auto/unset, never overriding explicit =1.
        const GIB: u64 = 1 << 30;
        assert!(!resolve_contiguous_heap_policy_with_crawl(None, 12 * GIB, true, true));
        assert!(!resolve_contiguous_heap_policy_with_crawl(Some("auto"), 8 * GIB, true, true));
        assert!(resolve_contiguous_heap_policy_with_crawl(Some("1"), 12 * GIB, true, true));
        assert!(!resolve_contiguous_heap_policy_with_crawl(Some("0"), 12 * GIB, true, false));
        assert!(!resolve_contiguous_heap_policy_with_crawl(None, 12 * GIB, false, false));
    }

    #[test]
    fn exact_union_joined_preserves_one_byte_gaps_and_coalesces_batches() {
        assert_eq!(joined(20, 8, 12, 8), Some((12, 16)));
        assert_eq!(joined(20, 8, 28, 4), Some((20, 12)));
        assert_eq!(joined(20, 8, 21, 1), Some((20, 8)));
        assert_eq!(joined(20, 8, 25, 7), Some((20, 12)));
        // Even a 1-byte gap MUST stay split.
        assert_eq!(joined(20, 8, 11, 8), None);
        assert_eq!(joined(20, 8, 29, 8), None);
        // Overflow fails closed.
        assert_eq!(joined(u64::MAX - 2, 4, u64::MAX - 1, 2), None);
        assert_eq!(joined(10, 4, u64::MAX - 1, 2), None);

        assert_eq!(
            coalesce_copy_runs(&[(8, 4), (4, 6), (5, 1), (13, 2)]),
            vec![(4, 8), (13, 2)],
            "adjacent/overlapping spans merge while 1-byte gap at offset 12 stays split"
        );
        assert_eq!(
            coalesce_copy_runs(&[(10, 0), (10, 4), (14, 0), (15, 3)]),
            vec![(10, 4), (15, 3)],
            "empty spans are skipped without bridging the 1-byte gap at offset 14"
        );
        assert!(coalesce_copy_runs(&[]).is_empty());

        let retired = [12u64, 5, 4, 6, 13, 8]
            .into_iter()
            .map(|granule| RetiredTile { granule, heap: 0, tile: 0 })
            .collect::<Vec<_>>();
        assert_eq!(
            coalesce_null_unmap_rows(&retired),
            vec![
                TileMapRow { to: 4, from: 0, tiles: 3 },
                TileMapRow { to: 8, from: 0, tiles: 1 },
                TileMapRow { to: 12, from: 0, tiles: 2 },
            ],
            "retired tiles coalesce only contiguous runs without touching gap tiles 7 or 9..11"
        );
        assert!(coalesce_null_unmap_rows(&[]).is_empty());
    }

    #[test]
    fn map_groups_resolves_all_groups_atomically_before_enqueue() {
        let g0 = vec![
            TileMapRow { to: 0, from: 0, tiles: 4 },
            TileMapRow { to: 4, from: 4, tiles: 0 }, // zero-tile row filtered out
        ];
        let g_empty: Vec<TileMapRow> = vec![TileMapRow { to: 8, from: 0, tiles: 0 }];
        let g_null = vec![
            TileMapRow { to: 24, from: 0, tiles: 2 },
            TileMapRow { to: 28, from: 0, tiles: 1 },
        ];
        let ok = resolve_map_groups(
            3,
            [
                Ok::<_, &'static str>(("res0", Some(10u32), g0)),
                Ok(("res_empty", Some(11u32), g_empty)),
                Ok(("res0", None, g_null)),
            ],
        )
        .unwrap();
        assert_eq!(
            ok,
            vec![
                ResolvedMapGroup {
                    resource: "res0",
                    heap: Some(10u32),
                    rows: vec![TileMapRow { to: 0, from: 0, tiles: 4 }],
                },
                ResolvedMapGroup {
                    resource: "res0",
                    heap: None,
                    rows: vec![
                        TileMapRow { to: 24, from: 0, tiles: 2 },
                        TileMapRow { to: 28, from: 0, tiles: 1 },
                    ],
                },
            ]
        );

        let mut enqueued = Vec::new();
        let res = resolve_map_groups(
            3,
            [
                Ok(("res0", Some(1u32), vec![TileMapRow { to: 0, from: 0, tiles: 2 }])),
                Err("later heap failed"),
                Ok(("res0", Some(2u32), vec![TileMapRow { to: 2, from: 0, tiles: 2 }])),
            ],
        );
        if let Ok(groups) = &res {
            enqueued.extend(groups.iter().cloned());
        }
        assert_eq!(res, Err("later heap failed"));
        assert!(enqueued.is_empty(), "failure in a later group must enqueue zero prefix groups");
    }
}
