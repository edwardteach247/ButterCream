//! `W11C-10c` (`58-lmb-biscuit 633649a` + `3991518`, `Utkarsh Mahajan`, GPL-3.0-or-later):
//! Lock-free-filtered, 64-shard per-allocation `cpu_access` tracker for RAGE Heap 0/2
//! GPU resource allocations (`vic_AllocResourceMemoryFromHeap0or2` / `vic_FreeResourceMemoryFromHeap0or2`).
//!
//! Unlike a single global `RwLock<BTreeMap>` with per-alloc `Vec<u64>` eviction,
//! this tracker uses:
//! - 64 cache-line-aligned 4 MiB address-chunk shards (`SHARDS = 64`) + a dedicated
//!   `LARGE` shard for allocations spanning `> 64 MiB`.
//! - Lock-free per-shard atomic counters (`count`, `gpu_only`, `no_cpu_read`) so
//!   reads bypass locking completely whenever no eligible allocation lives in that shard.
//! - In-place `Vec::retain` eviction on sorted 24-byte `AllocEntry` arrays (zero
//!   per-alloc `Vec<u64>` heap allocation).
//!
//! `Step::GpuWrite` submission in `host.rs` queries [`skip_readback`] to route
//! ranges strictly contained inside a tracked GPU-only (`cpu_access == 0`, mode `1`)
//! or non-CPU-read (`(cpu_access & 2) == 0`, mode `2`) allocation to
//! [`crate::shadow::Shadow::closing`] instead of `writing_many`, preserving full
//! GPU flight dependency tracking and refresh blocking while eliding CPU snapshots
//! and GPU->CPU readback relay work.
//!
//! Fail-closed invariant: if disabled (`mode == 0`), `len == 0`, overflow, or
//! `[addr, addr + len)` is not strictly contained inside a single live tracked
//! allocation, [`skip_readback`] returns `false` and the normal shadow readback
//! path runs unchanged.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::RwLock;

const CHUNK_SHIFT: u32 = 22; // 4 MiB per shard chunk
const SHARDS: usize = 64;
const SHARD_MASK: usize = SHARDS - 1;
/// Allocations spanning more than 16 chunks (> 64 MiB) live in `LARGE` so
/// `on_alloc`/`on_free` stay bounded O(1) in touched shards.
const MAX_SHARD_CHUNKS: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AllocEntry {
    start: u64,
    end: u64,
    cpu_access: u8,
    heap_bits: u8,
}

impl AllocEntry {
    #[inline(always)]
    const fn is_gpu_only(self) -> bool {
        self.cpu_access == 0
    }

    #[inline(always)]
    const fn is_no_cpu_read(self) -> bool {
        (self.cpu_access & 2) == 0
    }
}

#[repr(align(64))]
struct Shard {
    count: AtomicU32,
    gpu_only: AtomicU32,
    no_cpu_read: AtomicU32,
    entries: RwLock<Vec<AllocEntry>>,
}

impl Shard {
    const fn new() -> Self {
        Self {
            count: AtomicU32::new(0),
            gpu_only: AtomicU32::new(0),
            no_cpu_read: AtomicU32::new(0),
            entries: RwLock::new(Vec::new()),
        }
    }

    #[inline]
    fn sync_counts(&self, entries: &[AllocEntry]) {
        let mut gpu_only = 0u32;
        let mut no_cpu_read = 0u32;
        for e in entries {
            gpu_only += u32::from(e.is_gpu_only());
            no_cpu_read += u32::from(e.is_no_cpu_read());
        }
        self.gpu_only.store(gpu_only, Ordering::Release);
        self.no_cpu_read.store(no_cpu_read, Ordering::Release);
        self.count.store(entries.len() as u32, Ordering::Release);
    }

    /// Evicts every entry overlapping `[start, end)` in place (zero heap alloc).
    /// Calls `on_evicted(e)` for each removed entry so multi-chunk spans can
    /// clean up neighbor shards as well.
    fn evict_overlapping(&self, start: u64, end: u64, mut on_evicted: impl FnMut(AllocEntry)) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let before = guard.len();
        guard.retain(|&e| {
            if e.start < end && e.end > start {
                on_evicted(e);
                false
            } else {
                true
            }
        });
        if guard.len() != before {
            self.sync_counts(&guard);
        }
    }

    /// Evicts any entry overlapping `[start, end)` and inserts `entry` in sorted
    /// order by `start` in one write-lock acquisition (zero auxiliary `Vec`).
    fn evict_and_insert(
        &self,
        entry: AllocEntry,
        mut on_evicted: impl FnMut(AllocEntry),
    ) {
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        guard.retain(|&e| {
            if e.start < entry.end && e.end > entry.start {
                on_evicted(e);
                false
            } else {
                true
            }
        });
        let pos = guard.partition_point(|e| e.start < entry.start);
        guard.insert(pos, entry);
        self.sync_counts(&guard);
    }

    /// Removes the exact entry starting at `addr`, returning it if present.
    fn remove_start(&self, addr: u64) -> Option<AllocEntry> {
        if self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        let idx = guard.binary_search_by_key(&addr, |e| e.start).ok()?;
        let removed = guard.remove(idx);
        self.sync_counts(&guard);
        Some(removed)
    }

    /// Binary-searches sorted entries for one strictly containing `[addr, end)`.
    fn lookup(&self, addr: u64, end: u64) -> Option<(u8, u8)> {
        if self.count.load(Ordering::Acquire) == 0 {
            return None;
        }
        let guard = self.entries.read().unwrap_or_else(|e| e.into_inner());
        let idx = guard.partition_point(|e| e.start <= addr);
        let entry = idx.checked_sub(1).and_then(|i| guard.get(i))?;
        (entry.end >= end).then_some((entry.cpu_access, entry.heap_bits))
    }

    #[cfg(test)]
    fn clear(&self) {
        let mut guard = self.entries.write().unwrap_or_else(|e| e.into_inner());
        guard.clear();
        self.sync_counts(&guard);
    }
}

/// Active readback elision mode (`u8::MAX` = uninitialized from env):
/// - `0`: disabled (zero-overhead single relaxed atomic check)
/// - `1`: safe — elide GPU->CPU readback only when `cpu_access == 0` (GPU-only)
/// - `2`: aggressive — elide when `(cpu_access & 2) == 0` (no CPU-read bit)
const MODE_UNINIT: u8 = u8::MAX;
static MODE: AtomicU8 = AtomicU8::new(MODE_UNINIT);

static LIVE_ALLOCS: AtomicU64 = AtomicU64::new(0);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static FREES: AtomicU64 = AtomicU64::new(0);
static SKIPPED_READBACKS: AtomicU64 = AtomicU64::new(0);
static KEPT_READBACKS: AtomicU64 = AtomicU64::new(0);

static SHARD_TABLE: [Shard; SHARDS] = [const { Shard::new() }; SHARDS];
static LARGE_SHARD: Shard = Shard::new();

#[inline(always)]
fn chunk_of(addr: u64) -> u64 {
    addr >> CHUNK_SHIFT
}

#[inline(always)]
fn shard_idx(chunk: u64) -> usize {
    (chunk as usize) & SHARD_MASK
}

#[cold]
#[inline(never)]
fn init_mode_from_env() -> u8 {
    let parsed = match std::env::var("LARP_RECOMP_READBACK")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    };
    let _ = MODE.compare_exchange(MODE_UNINIT, parsed, Ordering::Release, Ordering::Relaxed);
    let active = MODE.load(Ordering::Acquire);
    if active > 0 {
        tracing::info!(
            mode = active,
            "recomp_mem: sharded Heap 0/2 cpu_access readback elision active (LARP_RECOMP_READBACK)"
        );
    }
    active
}

/// Enables or disables readback elision (`0` = off, `1` = GPU-only, `2` = no CPU-read).
#[allow(dead_code)]
pub(crate) fn set_mode(mode: u8) {
    let clamped = mode.min(2);
    MODE.store(clamped, Ordering::Release);
    if clamped > 0 {
        tracing::info!(
            mode = clamped,
            "recomp_mem: sharded Heap 0/2 cpu_access readback elision active"
        );
    }
}

/// Active readback elision mode (`0`, `1`, or `2`).
#[inline(always)]
pub(crate) fn mode() -> u8 {
    let m = MODE.load(Ordering::Acquire);
    if m == MODE_UNINIT {
        init_mode_from_env()
    } else {
        m
    }
}

/// Lock-free single-load check gating the `Step::GpuWrite` fast path.
#[inline(always)]
pub(crate) fn is_active() -> bool {
    mode() != 0 && LIVE_ALLOCS.load(Ordering::Acquire) != 0
}

/// Telemetry snapshot: `(allocs, frees, skipped_readbacks, kept_readbacks)`.
#[allow(dead_code)]
pub(crate) fn stats() -> (u64, u64, u64, u64) {
    (
        ALLOCS.load(Ordering::Relaxed),
        FREES.load(Ordering::Relaxed),
        SKIPPED_READBACKS.load(Ordering::Relaxed),
        KEPT_READBACKS.load(Ordering::Relaxed),
    )
}

/// Cleans up any neighbor shards covered by an evicted multi-chunk entry `e`
/// outside the already-visited chunk range `[skip_c0..=skip_c1]`. Returns `true`
/// if this call removed `e` from its home chunk (`chunk_of(e.start)`).
fn cleanup_evicted_neighbors(e: AllocEntry, skip_c0: u64, skip_c1: u64) -> bool {
    let ec0 = chunk_of(e.start);
    let ec1 = chunk_of(e.end.saturating_sub(1));
    if ec0 == ec1 {
        return false;
    }
    if ec1.saturating_sub(ec0) >= MAX_SHARD_CHUNKS {
        return LARGE_SHARD.remove_start(e.start).is_some();
    }
    let mut removed_home = false;
    for c in ec0..=ec1 {
        if c >= skip_c0 && c <= skip_c1 {
            continue;
        }
        if SHARD_TABLE[shard_idx(c)].remove_start(e.start).is_some() && c == ec0 {
            removed_home = true;
        }
    }
    removed_home
}

/// Callback target for `larp_recomp::mem::Callbacks::on_alloc`.
#[allow(dead_code)]
pub extern "system" fn on_alloc(addr: u64, len: u64, cpu_access: u8, heap_bits: u8) {
    if addr == 0 || len == 0 {
        return;
    }
    let Some(end) = addr.checked_add(len) else {
        return;
    };
    ALLOCS.fetch_add(1, Ordering::Relaxed);
    let entry = AllocEntry { start: addr, end, cpu_access, heap_bits };
    let c0 = chunk_of(addr);
    let c1 = chunk_of(end - 1);
    let is_large = c1.saturating_sub(c0) >= MAX_SHARD_CHUNKS;

    // Stack-allocated spill buffer for evicted multi-chunk entries (avoids heap Vec).
    let mut spill = [AllocEntry { start: 0, end: 0, cpu_access: 0, heap_bits: 0 }; 16];
    let mut spill_len = 0usize;
    let mut overflow_spill: Vec<AllocEntry> = Vec::new();
    let mut evicted_homes = 0u64;
    let mut record_evicted = |e: AllocEntry, from_home: bool| {
        if from_home {
            evicted_homes += 1;
        }
        if chunk_of(e.start) != chunk_of(e.end.saturating_sub(1)) {
            if spill_len < spill.len() {
                spill[spill_len] = e;
                spill_len += 1;
            } else {
                overflow_spill.push(e);
            }
        }
    };

    if is_large {
        // Evict any overlapping entries in `LARGE_SHARD`, then insert into `LARGE_SHARD`.
        LARGE_SHARD.evict_and_insert(entry, |e| record_evicted(e, true));
        // Also evict any stale small-shard entries overlapping `[addr, end)`.
        let total_chunks = c1 - c0 + 1;
        if total_chunks >= SHARDS as u64 {
            for (s, shard) in SHARD_TABLE.iter().enumerate() {
                shard.evict_overlapping(addr, end, |e| {
                    record_evicted(e, shard_idx(chunk_of(e.start)) == s);
                });
            }
        } else {
            for c in c0..=c1 {
                SHARD_TABLE[shard_idx(c)].evict_overlapping(addr, end, |e| {
                    record_evicted(e, chunk_of(e.start) == c);
                });
            }
        }
    } else {
        // Evict overlapping large allocations first (lock-free skip when LARGE is empty).
        LARGE_SHARD.evict_overlapping(addr, end, |e| record_evicted(e, true));
        for c in c0..=c1 {
            SHARD_TABLE[shard_idx(c)].evict_and_insert(entry, |e| {
                record_evicted(e, chunk_of(e.start) == c);
            });
        }
    }

    for &e in &spill[..spill_len] {
        if cleanup_evicted_neighbors(e, c0, c1) {
            evicted_homes += 1;
        }
    }
    for e in overflow_spill {
        if cleanup_evicted_neighbors(e, c0, c1) {
            evicted_homes += 1;
        }
    }

    // Exactly +1 for this newly inserted allocation minus each distinct evicted home entry.
    if evicted_homes == 0 {
        LIVE_ALLOCS.fetch_add(1, Ordering::Release);
    } else if evicted_homes > 1 {
        LIVE_ALLOCS.fetch_sub(evicted_homes - 1, Ordering::Release);
    }
}

/// Callback target for `larp_recomp::mem::Callbacks::on_free`.
#[allow(dead_code)]
pub extern "system" fn on_free(addr: u64) {
    if addr == 0 {
        return;
    }
    FREES.fetch_add(1, Ordering::Relaxed);
    let c0 = chunk_of(addr);
    if let Some(removed) = SHARD_TABLE[shard_idx(c0)].remove_start(addr) {
        let c1 = chunk_of(removed.end.saturating_sub(1));
        for c in (c0 + 1)..=c1 {
            let _ = SHARD_TABLE[shard_idx(c)].remove_start(addr);
        }
        LIVE_ALLOCS.fetch_sub(1, Ordering::Release);
        return;
    }
    if LARGE_SHARD.remove_start(addr).is_some() {
        LIVE_ALLOCS.fetch_sub(1, Ordering::Release);
    }
}

/// Classifies `[addr, addr + len)` if strictly contained inside a single live
/// tracked Heap 0/2 allocation. Returns `Some((cpu_access, heap_bits))`.
pub(crate) fn classify(addr: u64, len: u64) -> Option<(u8, u8)> {
    if addr == 0 || len == 0 || LIVE_ALLOCS.load(Ordering::Acquire) == 0 {
        return None;
    }
    let end = addr.checked_add(len)?;
    let s = shard_idx(chunk_of(addr));
    if let Some(hit) = SHARD_TABLE[s].lookup(addr, end) {
        return Some(hit);
    }
    LARGE_SHARD.lookup(addr, end)
}

/// Returns `true` when GPU->CPU readback (`Shadow::writing` snapshot + relay)
/// can be safely elided and routed to `Shadow::closing` for `[addr, addr + len)`.
#[inline]
pub(crate) fn skip_readback(addr: u64, len: u64) -> bool {
    let m = mode();
    if m == 0 {
        return false;
    }
    if addr == 0 || len == 0 || LIVE_ALLOCS.load(Ordering::Acquire) == 0 {
        KEPT_READBACKS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    // Lock-free shard metadata bypass: skip read-lock completely when neither
    // the target shard nor `LARGE_SHARD` contains any eligible allocation.
    let s = shard_idx(chunk_of(addr));
    let eligible_present = if m == 1 {
        SHARD_TABLE[s].gpu_only.load(Ordering::Acquire) != 0
            || LARGE_SHARD.gpu_only.load(Ordering::Acquire) != 0
    } else {
        SHARD_TABLE[s].no_cpu_read.load(Ordering::Acquire) != 0
            || LARGE_SHARD.no_cpu_read.load(Ordering::Acquire) != 0
    };
    if !eligible_present {
        KEPT_READBACKS.fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let skip = match classify(addr, len) {
        Some((cpu_access, _)) if m == 1 => cpu_access == 0,
        Some((cpu_access, _)) => (cpu_access & 2) == 0,
        None => false,
    };
    if skip {
        SKIPPED_READBACKS.fetch_add(1, Ordering::Relaxed);
    } else {
        KEPT_READBACKS.fetch_add(1, Ordering::Relaxed);
    }
    skip
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn reset() {
        MODE.store(0, Ordering::Release);
        for shard in &SHARD_TABLE {
            shard.clear();
        }
        LARGE_SHARD.clear();
        LIVE_ALLOCS.store(0, Ordering::Release);
    }

    #[test]
    fn mode_zero_never_skips() {
        let _g = TEST_LOCK.lock().unwrap();
        reset();
        on_alloc(0xD000_0000, 0x1000, 0, 2);
        assert!(!is_active());
        assert!(!skip_readback(0xD000_0000, 0x1000));
        reset();
    }

    #[test]
    fn mode_one_and_two_respect_cpu_access_bits() {
        let _g = TEST_LOCK.lock().unwrap();
        reset();
        on_alloc(0xD000_1000, 0x1000, 0, 0); // GPU-only
        on_alloc(0xD000_2000, 0x1000, 1, 0); // CPU-write
        on_alloc(0xD000_3000, 0x1000, 2, 2); // CPU-read
        on_alloc(0xD000_4000, 0x1000, 3, 2); // CPU-RW

        set_mode(1);
        assert!(is_active());
        assert!(skip_readback(0xD000_1000, 0x100));
        assert!(!skip_readback(0xD000_2000, 0x100));
        assert!(!skip_readback(0xD000_3000, 0x100));
        assert!(!skip_readback(0xD000_4000, 0x100));

        set_mode(2);
        assert!(skip_readback(0xD000_1000, 0x100));
        assert!(skip_readback(0xD000_2000, 0x100));
        assert!(!skip_readback(0xD000_3000, 0x100));
        assert!(!skip_readback(0xD000_4000, 0x100));
        reset();
    }

    #[test]
    fn partial_overlap_and_freed_ranges_fail_closed() {
        let _g = TEST_LOCK.lock().unwrap();
        reset();
        set_mode(2);
        on_alloc(0xD001_0000, 0x1000, 0, 0);
        assert!(skip_readback(0xD001_0800, 0x800));
        assert!(!skip_readback(0xD001_0800, 0x801));
        assert!(!skip_readback(0xD000_FF00, 0x200));
        assert!(!skip_readback(0xD001_0000, 0));
        assert!(!skip_readback(u64::MAX - 8, 32));
        on_free(0xD001_0000);
        assert!(!skip_readback(0xD001_0000, 0x100));
        assert_eq!(LIVE_ALLOCS.load(Ordering::Acquire), 0);
        reset();
    }

    #[test]
    fn overlapping_realloc_evicts_stale_entries_across_chunks_and_large_shard() {
        let _g = TEST_LOCK.lock().unwrap();
        reset();
        set_mode(2);
        // Crosses a 4 MiB chunk boundary (`0xD03F_F000 .. 0xD040_3000`).
        on_alloc(0xD03F_F000, 0x4000, 0, 0);
        assert!(skip_readback(0xD03F_F000, 0x1000));
        assert!(skip_readback(0xD040_1000, 0x1000));
        // Reallocate second chunk as CPU-read without prior free -> evicts BOTH chunks!
        on_alloc(0xD040_1000, 0x1000, 2, 2);
        assert!(!skip_readback(0xD040_1000, 0x1000));
        assert!(!skip_readback(0xD03F_F000, 0x1000));

        // Large allocation (> 64 MiB) tracks in LARGE_SHARD and evicts cleanly.
        on_alloc(0xE000_0000, 96 << 20, 0, 0);
        assert!(skip_readback(0xE400_0000, 0x1000));
        // Smaller CPU-read realloc inside the large span evicts the stale large span.
        on_alloc(0xE400_0000, 0x2000, 2, 2);
        assert!(!skip_readback(0xE400_0000, 0x1000));
        assert!(!skip_readback(0xE100_0000, 0x1000));
        on_free(0xE400_0000);
        assert_eq!(LIVE_ALLOCS.load(Ordering::Acquire), 1); // only 0xD040_1000 left
        reset();
    }

    #[test]
    fn multithreaded_sharded_alloc_free_classify_stress() {
        let _g = TEST_LOCK.lock().unwrap();
        reset();
        set_mode(1);
        let threads: Vec<_> = (0..6u64)
            .map(|tid| {
                std::thread::spawn(move || {
                    let base = 0x1_0000_0000 + (tid << 26); // 64 MiB private stride per thread
                    for iter in 0..400u64 {
                        let addr = base + ((iter % 32) << 14);
                        let cpu_access = if iter % 2 == 0 { 0 } else { 3 };
                        on_alloc(addr, 0x2000, cpu_access, 0);
                        let skipped = skip_readback(addr + 0x100, 0x400);
                        assert_eq!(skipped, cpu_access == 0);
                        assert!(!skip_readback(addr + 0x1800, 0x1000)); // overruns end
                        on_free(addr);
                        assert!(!skip_readback(addr, 0x100));
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("stress worker completed cleanly");
        }
        assert_eq!(LIVE_ALLOCS.load(Ordering::Acquire), 0);
        reset();
    }
}
