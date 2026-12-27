//! Persistent 1:1 SM 6.6 `ResourceDescriptorHeap` / `SamplerDescriptorHeap`
//! slot table isolating streamed mip-swap epochs from `BUFFER_SEQ` (`W18C-1`),
//! hardened with the 4 `CoinTosser` bindless lifetime invariants (`FN2-GFX.3` Step B):
//!
//! 1. **16-bit Object Generation Tag (`records.rs`)** — `generation: u16`
//!    monotonically incremented per object/slot reuse so stale ready-table
//!    copies targeting freed/reallocated objects resolve to null fallback
//!    instead of stencil-on-buffer `DEVICE_REMOVED`.
//! 2. **Fence-Deferred Single-View Slot Quarantine (`given_back.rs`)** —
//!    [`SingleViewQuarantine`] / [`AtomicSingleViewQuarantine`] holds released
//!    single-view slots for `>= SINGLE_VIEW_QUARANTINE_FRAMES` (`6`) completed
//!    frames before returning them to the free list.
//! 3. **120-Frame Scratch-Slot Borrow Cooldown (`places.rs`)** —
//!    [`BorrowTracker`] permits zero-copy ready-table borrowing only while
//!    source descriptor words match AND the lender slot has not changed for
//!    `>= BORROW_COOLDOWN_FRAMES` (`120`) frames.
//! 4. **5 Null RT Structure Fallback Slots (`views.rs`)** —
//!    [`NullRtFallbackSlots`] maps unbuilt/freed/zero-address RT structure
//!    slots onto 5 dedicated empty-AS persistent fallback slots and clamps
//!    null SRV dimensions to `2..=10`.
//!
//! Also provides [`ShardedPersistentBindlessTable`] — a 64-shard table fronted
//! by a lock-free 4096-entry direct-mapped seqlock L1 cache so per-draw lookups
//! take zero global mutex locks.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Mutex, RwLock};

/// Mask extracting the canonical 48-bit virtual address portion of a guest object pointer.
const OBJECT_ADDR_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;
/// Minimum completed frames/fences a released single-view slot stays quarantined (`given_back.rs`).
const SINGLE_VIEW_QUARANTINE_FRAMES: u64 = 6;
/// Safety cap bounding quarantined single-view slots if frame reclamation stalls (`given_back.rs`).
const SINGLE_VIEW_QUARANTINE_MAX_HELD: usize = 100_000;
/// Minimum unchanged frames before a ready-table slot may borrow a lender slot (`places.rs`).
const BORROW_COOLDOWN_FRAMES: u32 = 120;
/// Number of dedicated persistent empty-AS / null RT structure fallback slots (`views.rs`).
pub const NULL_RT_STRUCTURE_SLOTS: usize = 5;
/// `t253` shift-list marker bit identifying a raytracing acceleration structure slot (`views.rs`).
pub const SHIFT_FLAG_RT_STRUCTURE: u32 = 0x80;
/// Lower bound for clamped null SRV dimensions (`views.rs:1094`).
const NULL_SRV_DIM_MIN: u32 = 2;
/// Upper bound for clamped null SRV dimensions (`views.rs:1094`).
const NULL_SRV_DIM_MAX: u32 = 10;
/// Number of shards in [`ShardedPersistentBindlessTable`] and [`BorrowTracker`].
const BINDLESS_TABLE_SHARDS: usize = 64;
/// Number of direct-mapped lock-free L1 lookup slots (`32768 % 64 == 0`, so each
/// L1 bucket maps uniquely to a single shard writer!). Sized at `32768` (`2 MiB`)
/// to hold the active in-world view working set without direct-mapped thrashing.
const L1_CACHE_SLOTS: usize = 32_768;
/// Sentinel stored in `slot_owners` while a released slot sits in quarantine.
const QUARANTINED_OWNER: u64 = u64::MAX;

/// Selects which shader-visible SM 6.6 descriptor heap owns a persistent 1:1 slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BindlessHeapKind {
    Resource = 0,
    Sampler = 1,
}

impl BindlessHeapKind {
    #[inline(always)]
    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Sampler,
            _ => Self::Resource,
        }
    }
}

/// 48-bit object address paired with its 16-bit monotonic object generation tag
/// (`CoinTosser` `records.rs` invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) struct ViewRecordTag {
    pub(crate) addr_48: u64,
    pub(crate) generation: u16,
}

impl ViewRecordTag {
    #[inline(always)]
    pub(crate) const fn new(addr: u64, generation: u16) -> Self {
        Self {
            addr_48: addr & OBJECT_ADDR_MASK,
            generation,
        }
    }
}

/// Advances a 16-bit generation tag monotonically while skipping `0`
/// (reserved for untagged/null records).
#[inline(always)]
const fn next_nonzero_gen(prev: u16) -> u16 {
    let next = prev.wrapping_add(1);
    if next == 0 { 1 } else { next }
}

/// Fast non-cryptographic 64-bit mixer for sharding and L1 slot indexing.
#[inline(always)]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Computes a non-zero 64-bit hash of raw 32-bit descriptor words (`0` is
/// reserved for "empty/no view" in [`BorrowTracker`]).
#[inline]
pub const fn hash_descriptor_words(words: &[u32]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    let mut i = 0;
    while i < words.len() {
        h ^= words[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    let mixed = splitmix64(h);
    if mixed == 0 { 1 } else { mixed }
}

/// Clamps a null SRV dimension word to D3D12's valid non-buffer range `2..=10`
/// (`CoinTosser` `views.rs:1094`).
#[inline(always)]
pub(crate) const fn clamp_null_srv_dimension(raw_dim: u32) -> u32 {
    if raw_dim < NULL_SRV_DIM_MIN {
        NULL_SRV_DIM_MIN
    } else if raw_dim > NULL_SRV_DIM_MAX {
        NULL_SRV_DIM_MAX
    } else {
        raw_dim
    }
}

/// Persistent 1:1 binding record pairing a guest view/sampler identity directly
/// with one fixed SM 6.6 descriptor heap index.
///
/// Streamed mip-handle swaps bump `mip_epoch` in place while keeping
/// `slot_index`, `generation`, and `buffer_seq` strictly unchanged (`W18C-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PersistentBindlessSlot {
    pub view_key: u64,
    pub slot_index: u32,
    pub heap_kind: BindlessHeapKind,
    pub generation: u16,
    pub mip_epoch: u64,
    pub buffer_seq: u64,
}

// ============================================================================
// Invariant (b): Fence-Deferred Single-View Slot Quarantine (`given_back.rs`)
// ============================================================================

/// Stage 0 snapshot of [`SingleViewQuarantine`] / [`AtomicSingleViewQuarantine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuarantineStatsSnapshot {
    pub quarantine_held: u64,
    pub quarantine_reclaimed: u64,
    pub quarantine_peak: u64,
    pub quarantine_given: u64,
    pub quarantine_early: u64,
}

/// Pure single-threaded fence-deferred single-view slot quarantine
/// (`CoinTosser` `given_back.rs`, `FRAMES = 6`).
///
/// Holds `(slot_index, released_frame_or_fence)` until `completed >= released + hold_frames`
/// before returning the slot to the engine's free list.
#[derive(Debug)]
pub struct SingleViewQuarantine {
    hold_frames: u64,
    max_held: usize,
    held: VecDeque<(u32, u64)>,
    quarantine_reclaimed: u64,
    quarantine_peak: u64,
    quarantine_given: u64,
    quarantine_early: u64,
}

impl Default for SingleViewQuarantine {
    fn default() -> Self {
        Self::new()
    }
}

impl SingleViewQuarantine {
    pub const fn new() -> Self {
        Self::with_policy(SINGLE_VIEW_QUARANTINE_FRAMES, SINGLE_VIEW_QUARANTINE_MAX_HELD)
    }

    pub const fn with_policy(hold_frames: u64, max_held: usize) -> Self {
        Self {
            hold_frames,
            max_held,
            held: VecDeque::new(),
            quarantine_reclaimed: 0,
            quarantine_peak: 0,
            quarantine_given: 0,
            quarantine_early: 0,
        }
    }

    #[inline(always)]
    pub const fn hold_frames(&self) -> u64 {
        self.hold_frames
    }

    #[inline(always)]
    pub fn held_len(&self) -> usize {
        self.held.len()
    }

    /// Quarantines `slot_index` released at `frame_or_fence`.
    /// Returns `Some(evicted_slot)` only if `max_held` is exceeded (safety valve).
    pub fn give_back(&mut self, slot_index: u32, frame_or_fence: u64) -> Option<u32> {
        self.quarantine_given = self.quarantine_given.saturating_add(1);
        self.held.push_back((slot_index, frame_or_fence));
        let len = self.held.len() as u64;
        if len > self.quarantine_peak {
            self.quarantine_peak = len;
        }
        if self.held.len() > self.max_held {
            self.quarantine_early = self.quarantine_early.saturating_add(1);
            self.held.pop_front().map(|(slot, _)| slot)
        } else {
            None
        }
    }

    /// Drains all quarantined slots whose hold period has elapsed by
    /// `completed_frame_or_fence`, appending them into `out`.
    pub fn reclaim_into(&mut self, completed_frame_or_fence: u64, out: &mut Vec<u32>) -> usize {
        let mut drained = 0usize;
        while let Some(&(slot, released)) = self.held.front() {
            if released.saturating_add(self.hold_frames) <= completed_frame_or_fence {
                self.held.pop_front();
                out.push(slot);
                drained += 1;
            } else {
                break;
            }
        }
        self.quarantine_reclaimed = self.quarantine_reclaimed.saturating_add(drained as u64);
        drained
    }

    /// Convenience wrapper returning reclaimed slots as a `Vec<u32>`.
    pub fn reclaim(&mut self, completed_frame_or_fence: u64) -> Vec<u32> {
        let mut out = Vec::new();
        self.reclaim_into(completed_frame_or_fence, &mut out);
        out
    }

    pub fn stats(&self) -> QuarantineStatsSnapshot {
        QuarantineStatsSnapshot {
            quarantine_held: self.held.len() as u64,
            quarantine_reclaimed: self.quarantine_reclaimed,
            quarantine_peak: self.quarantine_peak,
            quarantine_given: self.quarantine_given,
            quarantine_early: self.quarantine_early,
        }
    }
}

/// Thread-safe [`SingleViewQuarantine`] with wait-free atomic Stage 0 counters.
#[derive(Debug)]
struct AtomicSingleViewQuarantine {
    inner: Mutex<SingleViewQuarantine>,
    held: AtomicU64,
    reclaimed: AtomicU64,
    peak: AtomicU64,
    given: AtomicU64,
    early: AtomicU64,
}

impl AtomicSingleViewQuarantine {
    fn new() -> Self {
        Self {
            inner: Mutex::new(SingleViewQuarantine::new()),
            held: AtomicU64::new(0),
            reclaimed: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            given: AtomicU64::new(0),
            early: AtomicU64::new(0),
        }
    }

    fn give_back(&self, slot_index: u32, frame_or_fence: u64) -> Option<u32> {
        let (evicted, len) = {
            let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let ev = q.give_back(slot_index, frame_or_fence);
            (ev, q.held_len() as u64)
        };
        self.given.fetch_add(1, Ordering::Relaxed);
        self.held.store(len, Ordering::Relaxed);
        self.peak.fetch_max(len, Ordering::Relaxed);
        if evicted.is_some() {
            self.early.fetch_add(1, Ordering::Relaxed);
        }
        evicted
    }

    fn reclaim_into(&self, completed_frame_or_fence: u64, out: &mut Vec<u32>) -> usize {
        let (drained, len) = {
            let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let n = q.reclaim_into(completed_frame_or_fence, out);
            (n, q.held_len() as u64)
        };
        self.held.store(len, Ordering::Relaxed);
        if drained > 0 {
            self.reclaimed.fetch_add(drained as u64, Ordering::Relaxed);
        }
        drained
    }

    fn stats(&self) -> QuarantineStatsSnapshot {
        QuarantineStatsSnapshot {
            quarantine_held: self.held.load(Ordering::Relaxed),
            quarantine_reclaimed: self.reclaimed.load(Ordering::Relaxed),
            quarantine_peak: self.peak.load(Ordering::Relaxed),
            quarantine_given: self.given.load(Ordering::Relaxed),
            quarantine_early: self.early.load(Ordering::Relaxed),
        }
    }
}

// ============================================================================
// Invariant (c): 120-Frame Scratch-Slot Borrow Cooldown (`places.rs`)
// ============================================================================

/// Stage 0 snapshot of [`BorrowTracker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BorrowStatsSnapshot {
    pub borrow_hits: u64,
    pub borrow_cooldown_rejects: u64,
    pub borrow_word_mismatch_rejects: u64,
    pub borrow_invalidations: u64,
    pub current_frame: u32,
}

/// Ready-table zero-copy persistent-slot borrow tracker enforcing `CoinTosser`'s
/// `places.rs` rule: a borrower may reuse `lender`'s persistent slot ONLY while
/// descriptor word hashes match AND `lender` has not mutated within the last
/// `cooldown_frames` (default [`BORROW_COOLDOWN_FRAMES`] = `120`).
pub struct BorrowTracker {
    cooldown_frames: u32,
    from_hash: Box<[AtomicU64]>,
    borrowed_of: Box<[AtomicU32]>,
    last_changed: Box<[AtomicU32]>,
    lent_shards: Box<[Mutex<HashMap<u32, Vec<u32>>>]>,
    frame: AtomicU32,
    borrow_hits: AtomicU64,
    borrow_cooldown_rejects: AtomicU64,
    borrow_word_mismatch_rejects: AtomicU64,
    borrow_invalidations: AtomicU64,
}

impl std::fmt::Debug for BorrowTracker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BorrowTracker")
            .field("slots", &self.from_hash.len())
            .field("cooldown_frames", &self.cooldown_frames)
            .field("stats", &self.stats())
            .finish()
    }
}

impl BorrowTracker {
    pub fn new(slot_count: u32) -> Self {
        Self::with_cooldown(slot_count, BORROW_COOLDOWN_FRAMES)
    }

    fn with_cooldown(slot_count: u32, cooldown_frames: u32) -> Self {
        let n = slot_count as usize;
        Self {
            cooldown_frames,
            from_hash: (0..n).map(|_| AtomicU64::new(0)).collect(),
            borrowed_of: (0..n).map(|_| AtomicU32::new(0)).collect(),
            last_changed: (0..n).map(|_| AtomicU32::new(0)).collect(),
            lent_shards: (0..BINDLESS_TABLE_SHARDS).map(|_| Mutex::default()).collect(),
            // Start at frame 1 so `last_changed == 0` stays reserved for "never changed".
            frame: AtomicU32::new(1),
            borrow_hits: AtomicU64::new(0),
            borrow_cooldown_rejects: AtomicU64::new(0),
            borrow_word_mismatch_rejects: AtomicU64::new(0),
            borrow_invalidations: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub fn slot_count(&self) -> u32 {
        self.from_hash.len() as u32
    }

    #[inline(always)]
    pub fn current_frame(&self) -> u32 {
        self.frame.load(Ordering::Relaxed)
    }

    /// Advances the logical frame counter used for borrow cooldown checks.
    #[inline(always)]
    pub fn advance_frame(&self) -> u32 {
        let prev = self.frame.fetch_add(1, Ordering::Relaxed);
        let next = prev.wrapping_add(1);
        if next == 0 {
            self.frame.store(1, Ordering::Relaxed);
            1
        } else {
            next
        }
    }

    /// Returns the effective slot backing `place` (its own slot, or the lender's).
    #[inline(always)]
    pub fn of(&self, place: u32) -> u32 {
        match self.borrowed_of.get(place as usize).map_or(0, |s| s.load(Ordering::Acquire)) {
            0 => place,
            encoded => encoded - 1,
        }
    }

    #[inline(always)]
    fn cooldown_active(&self, lender: usize, now: u32) -> bool {
        let changed = self.last_changed[lender].load(Ordering::Relaxed);
        changed != 0 && now.wrapping_sub(changed) < self.cooldown_frames
    }

    /// Returns `true` when `lender` currently holds `words_hash` and is still
    /// aging through its [`BORROW_COOLDOWN_FRAMES`] cooldown window (so callers
    /// avoid overwriting a warm lender hint with another freshly mutated slot).
    #[inline(always)]
    pub fn is_cooldown_active_for(&self, lender: u32, words_hash: u64) -> bool {
        let l_idx = lender as usize;
        l_idx < self.from_hash.len()
            && self.from_hash[l_idx].load(Ordering::Acquire) == words_hash
            && self.cooldown_active(l_idx, self.frame.load(Ordering::Relaxed))
    }

    /// Attempts to have `borrower` borrow `lender`'s persistent slot zero-copy.
    ///
    /// Returns:
    /// - `Some(true)`: newly registered borrow (`borrow_hits += 1`).
    /// - `Some(false)`: already borrowing `lender` with matching words (`borrow_hits += 1`).
    /// - `None`: caller must materialize a view of its own (word mismatch, self-borrow,
    ///   out-of-bounds, or lender mutated within `cooldown_frames`).
    pub fn try_borrow(&self, borrower: u32, lender: u32, words_hash: u64) -> Option<bool> {
        let b_idx = borrower as usize;
        let l_idx = lender as usize;
        if borrower == lender
            || words_hash == 0
            || b_idx >= self.from_hash.len()
            || l_idx >= self.from_hash.len()
        {
            self.borrow_word_mismatch_rejects
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }
        if self.from_hash[l_idx].load(Ordering::Acquire) != words_hash {
            self.borrow_word_mismatch_rejects
                .fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let now = self.frame.load(Ordering::Relaxed);
        if self.cooldown_active(l_idx, now) {
            self.borrow_cooldown_rejects.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let of_slot = &self.borrowed_of[b_idx];
        if of_slot.load(Ordering::Relaxed) == lender + 1 {
            self.borrow_hits.fetch_add(1, Ordering::Relaxed);
            return Some(false);
        }
        let prev = {
            let mut lent = self.lent_shards[l_idx % BINDLESS_TABLE_SHARDS]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Re-check under lender shard lock to close the writer race (`places.rs:84`).
            if self.from_hash[l_idx].load(Ordering::Relaxed) != words_hash {
                self.borrow_word_mismatch_rejects
                    .fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if self.cooldown_active(l_idx, self.frame.load(Ordering::Relaxed)) {
                self.borrow_cooldown_rejects.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            lent.entry(lender).or_default().push(borrower);
            of_slot.swap(lender + 1, Ordering::Release)
        };
        self.detach_from(borrower, prev);
        self.borrow_hits.fetch_add(1, Ordering::Relaxed);
        Some(true)
    }

    fn detach_from(&self, borrower: u32, prev_encoded: u32) {
        let Some(prev_lender) = prev_encoded.checked_sub(1) else {
            return;
        };
        let mut lent = self.lent_shards[prev_lender as usize % BINDLESS_TABLE_SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(list) = lent.get_mut(&prev_lender) {
            if let Some(pos) = list.iter().position(|&p| p == borrower) {
                list.swap_remove(pos);
            }
            if list.is_empty() {
                lent.remove(&prev_lender);
            }
        }
    }

    /// Detaches `place` back onto its own persistent slot.
    pub fn own(&self, place: u32) {
        let Some(slot) = self.borrowed_of.get(place as usize) else {
            return;
        };
        let prev = slot.swap(0, Ordering::Release);
        self.detach_from(place, prev);
    }

    /// Records that `lender` is about to hold descriptor words hashing to `new_words_hash`
    /// (`0` = cleared). Returns all borrowers that must receive views of their own
    /// (and call [`Self::own`]) before `lender`'s slot is overwritten.
    #[must_use]
    pub fn on_lender_written(&self, lender: u32, new_words_hash: u64) -> Vec<u32> {
        let l_idx = lender as usize;
        let Some(from) = self.from_hash.get(l_idx) else {
            return Vec::new();
        };
        if from.load(Ordering::Relaxed) == new_words_hash {
            return Vec::new();
        }
        let mut lent = self.lent_shards[l_idx % BINDLESS_TABLE_SHARDS]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = from.swap(new_words_hash, Ordering::Release);
        if old != 0 {
            self.last_changed[l_idx].store(self.frame.load(Ordering::Relaxed), Ordering::Relaxed);
        }
        let evicted = lent.remove(&lender).unwrap_or_default();
        if !evicted.is_empty() {
            self.borrow_invalidations
                .fetch_add(evicted.len() as u64, Ordering::Relaxed);
        }
        evicted
    }

    pub fn stats(&self) -> BorrowStatsSnapshot {
        BorrowStatsSnapshot {
            borrow_hits: self.borrow_hits.load(Ordering::Relaxed),
            borrow_cooldown_rejects: self.borrow_cooldown_rejects.load(Ordering::Relaxed),
            borrow_word_mismatch_rejects: self
                .borrow_word_mismatch_rejects
                .load(Ordering::Relaxed),
            borrow_invalidations: self.borrow_invalidations.load(Ordering::Relaxed),
            current_frame: self.frame.load(Ordering::Relaxed),
        }
    }
}

// ============================================================================
// Invariant (d): 5 Null RT Structure Fallback Slots (`views.rs:1091-1095`)
// ============================================================================

/// Default reserved persistent indices for the 5 empty-AS / null RT structure
/// fallback slots (strictly below D3D12's 1M tier-3 SRV heap limit).
pub const DEFAULT_NULL_RT_FALLBACK_SLOTS: [u32; NULL_RT_STRUCTURE_SLOTS] = [
    0x000E_FFF0,
    0x000E_FFF1,
    0x000E_FFF2,
    0x000E_FFF3,
    0x000E_FFF4,
];

/// Holds the 5 dedicated persistent empty-AS / null RT structure fallback slots
/// (`CoinTosser` `views.rs:1091-1095` & `flush.rs:246-260`).
#[derive(Debug)]
pub struct NullRtFallbackSlots {
    slots: [u32; NULL_RT_STRUCTURE_SLOTS],
    null_rt_fallbacks: AtomicU64,
}

impl Default for NullRtFallbackSlots {
    fn default() -> Self {
        Self::new(DEFAULT_NULL_RT_FALLBACK_SLOTS)
    }
}

impl NullRtFallbackSlots {
    pub const fn new(slots: [u32; NULL_RT_STRUCTURE_SLOTS]) -> Self {
        Self {
            slots,
            null_rt_fallbacks: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    pub const fn slots(&self) -> [u32; NULL_RT_STRUCTURE_SLOTS] {
        self.slots
    }

    #[inline(always)]
    pub const fn slot_for_shape(&self, shape_index: usize) -> u32 {
        let idx = if shape_index < NULL_RT_STRUCTURE_SLOTS {
            shape_index
        } else {
            NULL_RT_STRUCTURE_SLOTS - 1
        };
        self.slots[idx]
    }

    #[inline(always)]
    pub fn is_fallback_slot(&self, slot: u32) -> bool {
        self.slots.contains(&slot)
    }

    #[inline(always)]
    pub fn fallbacks(&self) -> u64 {
        self.null_rt_fallbacks.load(Ordering::Relaxed)
    }

    /// Resolves an RT structure address/slot binding, redirecting `addr == 0`
    /// or `bound_slot == None` onto the dedicated empty-AS fallback slot and
    /// incrementing `null_rt_fallbacks`. Returns `(slot_index, used_fallback)`.
    #[inline]
    pub fn resolve_rt_or_fallback(
        &self,
        addr: u64,
        shape_index: usize,
        bound_slot: Option<u32>,
    ) -> (u32, bool) {
        if addr != 0
            && let Some(slot) = bound_slot
        {
            return (slot, false);
        }
        self.null_rt_fallbacks.fetch_add(1, Ordering::Relaxed);
        (self.slot_for_shape(shape_index), true)
    }
}

// ============================================================================
// Single-Table & Sharded Lock-Free Persistent Bindless Slot Table
// ============================================================================

/// Registry mapping guest view/sampler records 1:1 onto persistent SM 6.6 heap
/// slots with 16-bit monotonic object/slot generation tracking.
#[derive(Debug, Default)]
pub struct PersistentBindlessTable {
    by_view: HashMap<u64, PersistentBindlessSlot>,
    by_slot: HashMap<(BindlessHeapKind, u32), u64>,
    slot_generations: HashMap<(BindlessHeapKind, u32), u16>,
    addr_generations: HashMap<u64, u16>,
    live_addr_generations: HashMap<u64, u16>,
    view_objects: HashMap<u64, u64>,
    null_rt: NullRtFallbackSlots,
    gen_mismatch_fallbacks: u64,
}

impl PersistentBindlessTable {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.by_view.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.by_view.is_empty()
    }

    #[inline]
    pub fn null_rt_slots(&self) -> &NullRtFallbackSlots {
        &self.null_rt
    }

    #[inline]
    pub fn gen_mismatch_fallbacks(&self) -> u64 {
        self.gen_mismatch_fallbacks
    }

    #[inline]
    pub fn lookup(&self, view_key: u64) -> Option<PersistentBindlessSlot> {
        self.by_view.get(&view_key).copied()
    }

    /// Validates `expected_gen` against the live slot's 16-bit generation tag.
    /// Returns `None` on mismatch (stale ready-table copy) and records the fallback.
    #[inline]
    pub fn lookup_checked(
        &mut self,
        view_key: u64,
        expected_gen: u16,
    ) -> Option<PersistentBindlessSlot> {
        let slot = self.by_view.get(&view_key).copied()?;
        if expected_gen != 0 && slot.generation != expected_gen {
            self.gen_mismatch_fallbacks = self.gen_mismatch_fallbacks.saturating_add(1);
            return None;
        }
        Some(slot)
    }

    /// Validates a 48-bit address + 16-bit generation record tag against live objects.
    #[inline]
    pub(crate) fn is_record_live(&self, tag: ViewRecordTag) -> bool {
        tag.addr_48 != 0
            && self
                .live_addr_generations
                .get(&tag.addr_48)
                .is_some_and(|&live| live == tag.generation)
    }

    /// Resolves `(view_key, expected_gen, object_addr)` or redirects to one of
    /// the 5 null RT fallback slots when missing, freed, or stale-generation.
    pub fn resolve_or_null_rt(
        &mut self,
        view_key: u64,
        expected_gen: u16,
        object_addr: u64,
        rt_shape_index: usize,
    ) -> (u32, bool) {
        let addr_48 = object_addr & OBJECT_ADDR_MASK;
        if addr_48 != 0
            && expected_gen != 0
            && !self.is_record_live(ViewRecordTag::new(addr_48, expected_gen))
        {
            self.gen_mismatch_fallbacks = self.gen_mismatch_fallbacks.saturating_add(1);
            return self.null_rt.resolve_rt_or_fallback(0, rt_shape_index, None);
        }
        let slot = self
            .lookup_checked(view_key, expected_gen)
            .map(|s| s.slot_index);
        self.null_rt
            .resolve_rt_or_fallback(if view_key == 0 { 0 } else { 1 }, rt_shape_index, slot)
    }

    /// Advances the monotonic non-zero 16-bit generation for `object_addr`.
    fn next_generation_for_addr(&mut self, object_addr: u64) -> u16 {
        let addr_48 = object_addr & OBJECT_ADDR_MASK;
        let next = next_nonzero_gen(self.addr_generations.get(&addr_48).copied().unwrap_or(0));
        self.addr_generations.insert(addr_48, next);
        self.live_addr_generations.insert(addr_48, next);
        next
    }

    /// Assigns `preferred_slot` to `view_key` (or returns its existing 1:1 slot).
    /// Returns `None` if `view_key == 0` or `preferred_slot` is already owned by a
    /// different active `view_key` in the same heap.
    pub fn get_or_assign(
        &mut self,
        view_key: u64,
        heap_kind: BindlessHeapKind,
        preferred_slot: u32,
        mip_epoch: u64,
        buffer_seq: u64,
    ) -> Option<PersistentBindlessSlot> {
        self.get_or_assign_for_object(
            view_key,
            heap_kind,
            preferred_slot,
            0,
            mip_epoch,
            buffer_seq,
        )
    }

    /// Assigns `preferred_slot` to `view_key`, tagging the slot with a monotonic
    /// 16-bit generation bound to `object_addr` (when non-zero) or slot reuse.
    pub fn get_or_assign_for_object(
        &mut self,
        view_key: u64,
        heap_kind: BindlessHeapKind,
        preferred_slot: u32,
        object_addr: u64,
        mip_epoch: u64,
        buffer_seq: u64,
    ) -> Option<PersistentBindlessSlot> {
        if view_key == 0 {
            return None;
        }
        if let Some(existing) = self.by_view.get(&view_key).copied() {
            return Some(existing);
        }
        if self.by_slot.contains_key(&(heap_kind, preferred_slot)) {
            return None;
        }
        let addr_48 = object_addr & OBJECT_ADDR_MASK;
        let generation = if addr_48 != 0 {
            self.view_objects.insert(view_key, addr_48);
            self.next_generation_for_addr(addr_48)
        } else {
            let next = next_nonzero_gen(
                self.slot_generations
                    .get(&(heap_kind, preferred_slot))
                    .copied()
                    .unwrap_or(0),
            );
            self.slot_generations.insert((heap_kind, preferred_slot), next);
            next
        };
        let slot = PersistentBindlessSlot {
            view_key,
            slot_index: preferred_slot,
            heap_kind,
            generation,
            mip_epoch,
            buffer_seq,
        };
        self.by_view.insert(view_key, slot);
        self.by_slot.insert((heap_kind, preferred_slot), view_key);
        Some(slot)
    }

    /// Advances `mip_epoch` in place for `view_key`, leaving `slot_index`,
    /// `generation`, and `buffer_seq` untouched (`W18C-1`).
    pub fn update_mip_epoch(&mut self, view_key: u64, new_mip_epoch: u64) -> Option<u32> {
        let entry = self.by_view.get_mut(&view_key)?;
        if new_mip_epoch > entry.mip_epoch {
            entry.mip_epoch = new_mip_epoch;
        }
        Some(entry.slot_index)
    }

    /// Releases a persistent 1:1 binding when the title destroys the view/sampler.
    pub fn release(&mut self, view_key: u64) -> Option<PersistentBindlessSlot> {
        let removed = self.by_view.remove(&view_key)?;
        self.by_slot.remove(&(removed.heap_kind, removed.slot_index));
        if let Some(addr_48) = self.view_objects.remove(&view_key) {
            self.live_addr_generations.remove(&addr_48);
        }
        Some(removed)
    }
}

/// Cache-line-separated seqlock bucket for wait-free hot-path L1 lookups.
/// Because `L1_CACHE_SLOTS % BINDLESS_TABLE_SHARDS == 0`, each bucket is written
/// exclusively by the single shard owning `hash & (BINDLESS_TABLE_SHARDS - 1)`.
#[repr(align(64))]
struct L1Slot {
    seq: AtomicU64,
    key: AtomicU64,
    /// `(generation as u64) << 48 | (heap_kind as u64) << 32 | (slot_index as u64)`
    meta: AtomicU64,
}

impl L1Slot {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            key: AtomicU64::new(0),
            meta: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn pack_meta(slot_index: u32, heap_kind: BindlessHeapKind, generation: u16) -> u64 {
        u64::from(slot_index) | (u64::from(heap_kind as u8) << 32) | (u64::from(generation) << 48)
    }

    #[inline(always)]
    fn unpack_meta(meta: u64) -> (u32, BindlessHeapKind, u16) {
        let slot_index = meta as u32;
        let heap_kind = BindlessHeapKind::from_u8((meta >> 32) as u8);
        let generation = (meta >> 48) as u16;
        (slot_index, heap_kind, generation)
    }

    #[inline]
    fn write(&self, key: u64, slot_index: u32, heap_kind: BindlessHeapKind, generation: u16) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.key.store(key, Ordering::Relaxed);
        self.meta
            .store(Self::pack_meta(slot_index, heap_kind, generation), Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Best-effort multi-writer-safe backfill invoked on an L1 miss while the
    /// caller holds its owning shard's `RwLock::read` guard. Skips silently if
    /// another reader already claimed the bucket so hot lookups never block.
    #[inline]
    fn try_write_if_unlocked(
        &self,
        key: u64,
        slot_index: u32,
        heap_kind: BindlessHeapKind,
        generation: u16,
    ) -> bool {
        let s = self.seq.load(Ordering::Relaxed);
        if (s & 1) != 0 {
            return false;
        }
        if self
            .seq
            .compare_exchange(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        fence(Ordering::Release);
        self.key.store(key, Ordering::Relaxed);
        self.meta
            .store(Self::pack_meta(slot_index, heap_kind, generation), Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
        true
    }

    #[inline]
    fn invalidate_if_key(&self, key: u64) {
        if self.key.load(Ordering::Relaxed) != key {
            return;
        }
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.key.store(0, Ordering::Relaxed);
        self.meta.store(0, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    #[inline(always)]
    fn read_if_matches(&self, view_key: u64) -> Option<(u32, BindlessHeapKind, u16)> {
        let s1 = self.seq.load(Ordering::Acquire);
        if (s1 & 1) != 0 {
            return None;
        }
        let k = self.key.load(Ordering::Relaxed);
        let m = self.meta.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Relaxed);
        if s1 == s2 && k == view_key && k != 0 {
            Some(Self::unpack_meta(m))
        } else {
            None
        }
    }
}

/// Snapshot of all persistent bindless lifetime & lock-free L1 Stage 0 counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BindlessLifetimeSnapshot {
    pub bindless_persistent_slots: u64,
    pub bindless_l1_hits: u64,
    pub bindless_l1_misses: u64,
    pub gen_mismatch_fallbacks: u64,
    pub quarantine_held: u64,
    pub quarantine_reclaimed: u64,
    pub quarantine_peak: u64,
    pub quarantine_given: u64,
    pub quarantine_early: u64,
    pub null_rt_fallbacks: u64,
}

/// Cache-line-isolated atomic counter preventing MESI RFO false sharing
/// across concurrent bindless lookup threads.
#[repr(align(64))]
struct CachePaddedAtomicU64(AtomicU64);

impl CachePaddedAtomicU64 {
    #[inline(always)]
    const fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }

    #[inline(always)]
    fn load(&self, order: Ordering) -> u64 {
        self.0.load(order)
    }

    #[inline(always)]
    fn fetch_add(&self, val: u64, order: Ordering) -> u64 {
        self.0.fetch_add(val, order)
    }

    #[inline(always)]
    fn fetch_sub(&self, val: u64, order: Ordering) -> u64 {
        self.0.fetch_sub(val, order)
    }
}

/// Sharded, lock-free-read replacement for the old global
/// `Mutex<PersistentBindlessTable>` (`descriptor/indirection.rs`).
///
/// Hot-path lookups hit a 32768-entry direct-mapped seqlock L1 cache with zero
/// mutex or `RwLock` traffic, backfilling on miss while holding the owning
/// shard's read lock. Misses and mutations route to 64 `RwLock` shards.
/// Lock order is strictly `shards` -> `slot_owners` -> `addr_gens` (deadlock-free).
pub struct ShardedPersistentBindlessTable {
    l1: Box<[L1Slot]>,
    shards: Box<[RwLock<HashMap<u64, PersistentBindlessSlot>>]>,
    slot_owners: Box<[Mutex<HashMap<(BindlessHeapKind, u32), u64>>]>,
    slot_gens: Box<[Mutex<HashMap<(BindlessHeapKind, u32), u16>>]>,
    addr_gens: Box<[Mutex<HashMap<u64, (u16, bool)>>]>,
    view_objects: Box<[RwLock<HashMap<u64, u64>>]>,
    resource_quarantine: AtomicSingleViewQuarantine,
    sampler_quarantine: AtomicSingleViewQuarantine,
    null_rt: NullRtFallbackSlots,
    slot_count: CachePaddedAtomicU64,
    l1_hits: CachePaddedAtomicU64,
    l1_misses: CachePaddedAtomicU64,
    gen_mismatch_fallbacks: CachePaddedAtomicU64,
}

impl Default for ShardedPersistentBindlessTable {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for ShardedPersistentBindlessTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardedPersistentBindlessTable")
            .field("snapshot", &self.lifetime_snapshot())
            .finish()
    }
}

impl ShardedPersistentBindlessTable {
    pub fn new() -> Self {
        Self::with_null_rt_slots(DEFAULT_NULL_RT_FALLBACK_SLOTS)
    }

    fn with_null_rt_slots(slots: [u32; NULL_RT_STRUCTURE_SLOTS]) -> Self {
        Self {
            l1: (0..L1_CACHE_SLOTS).map(|_| L1Slot::new()).collect(),
            shards: (0..BINDLESS_TABLE_SHARDS).map(|_| RwLock::default()).collect(),
            slot_owners: (0..BINDLESS_TABLE_SHARDS).map(|_| Mutex::default()).collect(),
            slot_gens: (0..BINDLESS_TABLE_SHARDS).map(|_| Mutex::default()).collect(),
            addr_gens: (0..BINDLESS_TABLE_SHARDS).map(|_| Mutex::default()).collect(),
            view_objects: (0..BINDLESS_TABLE_SHARDS).map(|_| RwLock::default()).collect(),
            resource_quarantine: AtomicSingleViewQuarantine::new(),
            sampler_quarantine: AtomicSingleViewQuarantine::new(),
            null_rt: NullRtFallbackSlots::new(slots),
            slot_count: CachePaddedAtomicU64::new(0),
            l1_hits: CachePaddedAtomicU64::new(0),
            l1_misses: CachePaddedAtomicU64::new(0),
            gen_mismatch_fallbacks: CachePaddedAtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn indices(view_key: u64) -> (usize, usize) {
        let h = splitmix64(view_key) as usize;
        (h & (BINDLESS_TABLE_SHARDS - 1), h & (L1_CACHE_SLOTS - 1))
    }

    #[inline(always)]
    fn slot_shard(slot_index: u32) -> usize {
        (slot_index as usize) & (BINDLESS_TABLE_SHARDS - 1)
    }

    #[inline(always)]
    fn addr_shard(addr_48: u64) -> usize {
        (splitmix64(addr_48) as usize) & (BINDLESS_TABLE_SHARDS - 1)
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.slot_count.load(Ordering::Relaxed) as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    pub fn slot_count_u64(&self) -> u64 {
        self.slot_count.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn null_rt_slots(&self) -> &NullRtFallbackSlots {
        &self.null_rt
    }

    /// Wait-free/lock-free hot-path slot index lookup (checks seqlock L1 first,
    /// then falls back to the single owning shard's `RwLock::read`).
    #[inline]
    pub fn lookup_slot(&self, view_key: u64) -> Option<u32> {
        if view_key == 0 {
            return None;
        }
        let (shard_idx, l1_idx) = Self::indices(view_key);
        if let Some((slot_index, _, _)) = self.l1[l1_idx].read_if_matches(view_key) {
            self.l1_hits.fetch_add(1, Ordering::Relaxed);
            return Some(slot_index);
        }
        self.l1_misses.fetch_add(1, Ordering::Relaxed);
        let guard = self.shards[shard_idx].read().unwrap_or_else(|e| e.into_inner());
        let slot = guard.get(&view_key)?;
        // Safe against concurrent `release_inner` (which holds `shard.write()` across remove+invalidate).
        self.l1[l1_idx].try_write_if_unlocked(view_key, slot.slot_index, slot.heap_kind, slot.generation);
        Some(slot.slot_index)
    }

    /// Lock-free generation-validated slot lookup. Returns `None` (caller falls
    /// back to null descriptor) if `expected_gen != 0` and does not match the
    /// live 16-bit tag.
    #[inline]
    pub fn lookup_slot_checked(&self, view_key: u64, expected_gen: u16) -> Option<u32> {
        if view_key == 0 {
            return None;
        }
        let (shard_idx, l1_idx) = Self::indices(view_key);
        if let Some((slot_index, _, live_gen)) = self.l1[l1_idx].read_if_matches(view_key) {
            self.l1_hits.fetch_add(1, Ordering::Relaxed);
            if expected_gen != 0 && live_gen != expected_gen {
                self.gen_mismatch_fallbacks.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            return Some(slot_index);
        }
        self.l1_misses.fetch_add(1, Ordering::Relaxed);
        let guard = self.shards[shard_idx].read().unwrap_or_else(|e| e.into_inner());
        let slot = guard.get(&view_key)?;
        self.l1[l1_idx].try_write_if_unlocked(view_key, slot.slot_index, slot.heap_kind, slot.generation);
        if expected_gen != 0 && slot.generation != expected_gen {
            self.gen_mismatch_fallbacks.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(slot.slot_index)
    }

    pub fn lookup(&self, view_key: u64) -> Option<PersistentBindlessSlot> {
        if view_key == 0 {
            return None;
        }
        let (shard_idx, _) = Self::indices(view_key);
        self.shards[shard_idx]
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&view_key)
            .copied()
    }

    #[inline]
    pub(crate) fn is_record_live(&self, tag: ViewRecordTag) -> bool {
        if tag.addr_48 == 0 {
            return false;
        }
        let shard = Self::addr_shard(tag.addr_48);
        self.addr_gens[shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&tag.addr_48)
            .is_some_and(|&(g, live)| live && g == tag.generation)
    }

    /// Resolves `(view_key, expected_gen, object_addr)` against the lock-free
    /// table and redirects stale/missing/freed entries onto one of the 5 null
    /// RT fallback slots.
    pub fn resolve_or_null_rt(
        &self,
        view_key: u64,
        expected_gen: u16,
        object_addr: u64,
        rt_shape_index: usize,
    ) -> (u32, bool) {
        let addr_48 = object_addr & OBJECT_ADDR_MASK;
        if addr_48 != 0
            && expected_gen != 0
            && !self.is_record_live(ViewRecordTag::new(addr_48, expected_gen))
        {
            self.gen_mismatch_fallbacks.fetch_add(1, Ordering::Relaxed);
            return self.null_rt.resolve_rt_or_fallback(0, rt_shape_index, None);
        }
        let slot = self.lookup_slot_checked(view_key, expected_gen);
        self.null_rt
            .resolve_rt_or_fallback(if view_key == 0 { 0 } else { 1 }, rt_shape_index, slot)
    }

    /// Assigns `preferred_slot` to `view_key` (backward-compatible 5-arg wrapper).
    pub fn get_or_assign(
        &self,
        view_key: u64,
        heap_kind: BindlessHeapKind,
        preferred_slot: u32,
        mip_epoch: u64,
        buffer_seq: u64,
    ) -> Option<PersistentBindlessSlot> {
        self.get_or_assign_for_object(
            view_key,
            heap_kind,
            preferred_slot,
            0,
            mip_epoch,
            buffer_seq,
        )
    }

    /// Assigns `preferred_slot` to `view_key` with a monotonic 16-bit generation tag.
    pub fn get_or_assign_for_object(
        &self,
        view_key: u64,
        heap_kind: BindlessHeapKind,
        preferred_slot: u32,
        object_addr: u64,
        mip_epoch: u64,
        buffer_seq: u64,
    ) -> Option<PersistentBindlessSlot> {
        if view_key == 0 {
            return None;
        }
        let (shard_idx, l1_idx) = Self::indices(view_key);
        let mut shard = self.shards[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = shard.get(&view_key).copied() {
            self.l1[l1_idx].write(
                existing.view_key,
                existing.slot_index,
                existing.heap_kind,
                existing.generation,
            );
            return Some(existing);
        }
        let s_shard = Self::slot_shard(preferred_slot);
        let mut owners = self.slot_owners[s_shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if owners.contains_key(&(heap_kind, preferred_slot)) {
            return None;
        }
        let addr_48 = object_addr & OBJECT_ADDR_MASK;
        let generation = if addr_48 != 0 {
            let a_shard = Self::addr_shard(addr_48);
            let mut gens = self.addr_gens[a_shard]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = gens.get(&addr_48).map_or(0, |&(g, _)| g);
            let next = next_nonzero_gen(prev);
            gens.insert(addr_48, (next, true));
            drop(gens);
            self.view_objects[shard_idx]
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(view_key, addr_48);
            next
        } else {
            let mut sgens = self.slot_gens[s_shard]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let prev = sgens.get(&(heap_kind, preferred_slot)).copied().unwrap_or(0);
            let next = next_nonzero_gen(prev);
            sgens.insert((heap_kind, preferred_slot), next);
            next
        };
        let slot = PersistentBindlessSlot {
            view_key,
            slot_index: preferred_slot,
            heap_kind,
            generation,
            mip_epoch,
            buffer_seq,
        };
        owners.insert((heap_kind, preferred_slot), view_key);
        shard.insert(view_key, slot);
        self.l1[l1_idx].write(view_key, preferred_slot, heap_kind, generation);
        self.slot_count.fetch_add(1, Ordering::Relaxed);
        Some(slot)
    }

    /// Updates `mip_epoch` in place without changing `slot_index`, `generation`,
    /// or `buffer_seq` (`W18C-1`).
    pub fn update_mip_epoch(&self, view_key: u64, new_mip_epoch: u64) -> Option<u32> {
        if view_key == 0 {
            return None;
        }
        let (shard_idx, _) = Self::indices(view_key);
        let mut shard = self.shards[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let entry = shard.get_mut(&view_key)?;
        if new_mip_epoch > entry.mip_epoch {
            entry.mip_epoch = new_mip_epoch;
        }
        Some(entry.slot_index)
    }

    /// Releases a persistent slot immediately (invalidating L1 and freeing `slot_owners`).
    pub fn release(&self, view_key: u64) -> Option<PersistentBindlessSlot> {
        self.release_inner(view_key, None)
    }

    /// Releases a transient single-view slot into [`AtomicSingleViewQuarantine`]
    /// at `frame_or_fence`, keeping `(heap_kind, slot_index)` reserved until
    /// [`Self::reclaim_quarantined`] runs `>= 6` completed frames later.
    pub fn release_quarantined(
        &self,
        view_key: u64,
        frame_or_fence: u64,
    ) -> Option<PersistentBindlessSlot> {
        self.release_inner(view_key, Some(frame_or_fence))
    }

    fn release_inner(
        &self,
        view_key: u64,
        quarantine_at: Option<u64>,
    ) -> Option<PersistentBindlessSlot> {
        if view_key == 0 {
            return None;
        }
        let (shard_idx, l1_idx) = Self::indices(view_key);
        let mut shard = self.shards[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let removed = shard.remove(&view_key)?;
        self.l1[l1_idx].invalidate_if_key(view_key);
        let s_shard = Self::slot_shard(removed.slot_index);
        let mut owners = self.slot_owners[s_shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(frame_or_fence) = quarantine_at {
            owners.insert((removed.heap_kind, removed.slot_index), QUARANTINED_OWNER);
            drop(owners);
            let evicted = match removed.heap_kind {
                BindlessHeapKind::Resource => {
                    self.resource_quarantine
                        .give_back(removed.slot_index, frame_or_fence)
                }
                BindlessHeapKind::Sampler => {
                    self.sampler_quarantine
                        .give_back(removed.slot_index, frame_or_fence)
                }
            };
            if let Some(old_slot) = evicted {
                self.free_quarantined_owner(removed.heap_kind, old_slot);
            }
        } else {
            owners.remove(&(removed.heap_kind, removed.slot_index));
        }
        if let Some(addr_48) = self.view_objects[shard_idx]
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&view_key)
        {
            let a_shard = Self::addr_shard(addr_48);
            if let Some(entry) = self.addr_gens[a_shard]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&addr_48)
            {
                entry.1 = false;
            }
        }
        self.slot_count.fetch_sub(1, Ordering::Relaxed);
        Some(removed)
    }

    fn free_quarantined_owner(&self, heap_kind: BindlessHeapKind, slot_index: u32) {
        let s_shard = Self::slot_shard(slot_index);
        let mut owners = self.slot_owners[s_shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if owners.get(&(heap_kind, slot_index)).copied() == Some(QUARANTINED_OWNER) {
            owners.remove(&(heap_kind, slot_index));
        }
    }

    /// Marks `object_addr` freed so stale ready-table copies targeting it fail
    /// `is_record_live` / `resolve_or_null_rt`.
    pub fn release_object(&self, object_addr: u64) {
        let addr_48 = object_addr & OBJECT_ADDR_MASK;
        let a_shard = Self::addr_shard(addr_48);
        if let Some(entry) = self.addr_gens[a_shard]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_mut(&addr_48)
        {
            entry.1 = false;
        }
    }

    /// Reclaims single-view slots from both Resource and Sampler quarantines
    /// whose `>= 6`-frame hold period has completed by `completed_frame_or_fence`.
    pub fn reclaim_quarantined(&self, completed_frame_or_fence: u64) -> usize {
        let mut reclaimed = Vec::new();
        self.resource_quarantine
            .reclaim_into(completed_frame_or_fence, &mut reclaimed);
        let res_count = reclaimed.len();
        for &slot in &reclaimed {
            self.free_quarantined_owner(BindlessHeapKind::Resource, slot);
        }
        reclaimed.clear();
        self.sampler_quarantine
            .reclaim_into(completed_frame_or_fence, &mut reclaimed);
        let smp_count = reclaimed.len();
        for &slot in &reclaimed {
            self.free_quarantined_owner(BindlessHeapKind::Sampler, slot);
        }
        res_count + smp_count
    }

    pub fn quarantine_stats(&self) -> QuarantineStatsSnapshot {
        let r = self.resource_quarantine.stats();
        let s = self.sampler_quarantine.stats();
        QuarantineStatsSnapshot {
            quarantine_held: r.quarantine_held.saturating_add(s.quarantine_held),
            quarantine_reclaimed: r
                .quarantine_reclaimed
                .saturating_add(s.quarantine_reclaimed),
            quarantine_peak: r.quarantine_peak.max(s.quarantine_peak),
            quarantine_given: r.quarantine_given.saturating_add(s.quarantine_given),
            quarantine_early: r.quarantine_early.saturating_add(s.quarantine_early),
        }
    }

    pub fn lifetime_snapshot(&self) -> BindlessLifetimeSnapshot {
        let q = self.quarantine_stats();
        BindlessLifetimeSnapshot {
            bindless_persistent_slots: self.slot_count.load(Ordering::Relaxed),
            bindless_l1_hits: self.l1_hits.load(Ordering::Relaxed),
            bindless_l1_misses: self.l1_misses.load(Ordering::Relaxed),
            gen_mismatch_fallbacks: self.gen_mismatch_fallbacks.load(Ordering::Relaxed),
            quarantine_held: q.quarantine_held,
            quarantine_reclaimed: q.quarantine_reclaimed,
            quarantine_peak: q.quarantine_peak,
            quarantine_given: q.quarantine_given,
            quarantine_early: q.quarantine_early,
            null_rt_fallbacks: self.null_rt.fallbacks(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl ViewRecordTag {
        const fn pack_word_u64(self) -> u64 {
            (self.addr_48 & OBJECT_ADDR_MASK) | ((self.generation as u64) << 48)
        }

        const fn unpack_word_u64(word: u64) -> Self {
            Self {
                addr_48: word & OBJECT_ADDR_MASK,
                generation: (word >> 48) as u16,
            }
        }
    }

    impl NullRtFallbackSlots {
        const fn from_base(base_slot: u32) -> Self {
            Self::new([
                base_slot,
                base_slot + 1,
                base_slot + 2,
                base_slot + 3,
                base_slot + 4,
            ])
        }

        fn fallback_for_zero_addr(&self, slot: u32, raw_dim_word: u32) -> (u32, u32) {
            self.null_rt_fallbacks.fetch_add(1, Ordering::Relaxed);
            let shape = (slot as usize) % NULL_RT_STRUCTURE_SLOTS;
            (self.slots[shape], clamp_null_srv_dimension(raw_dim_word))
        }
    }

    #[test]
    fn persistent_bindless_slots_stay_1to1_and_isolate_mip_epoch() {
        let mut tbl = PersistentBindlessTable::new();
        assert!(tbl.is_empty());
        let r0 = tbl
            .get_or_assign(0x1000, BindlessHeapKind::Resource, 12, 5, 100)
            .expect("assign resource slot 12");
        assert_eq!(r0.slot_index, 12);
        assert_eq!(r0.generation, 1);
        // Same numeric slot in Sampler heap is independent.
        let s0 = tbl
            .get_or_assign(0x2000, BindlessHeapKind::Sampler, 12, 5, 100)
            .expect("assign sampler slot 12");
        assert_eq!(s0.heap_kind, BindlessHeapKind::Sampler);
        // Distinct resource view cannot steal occupied slot 12.
        assert!(
            tbl.get_or_assign(0x3000, BindlessHeapKind::Resource, 12, 6, 100)
                .is_none()
        );
        // Zero key rejected.
        assert!(
            tbl.get_or_assign(0, BindlessHeapKind::Resource, 13, 6, 100)
                .is_none()
        );
        // Re-request returns existing persistent slot unchanged.
        assert_eq!(
            tbl.get_or_assign(0x1000, BindlessHeapKind::Resource, 99, 7, 101),
            Some(r0)
        );
        // Mip epoch updates in place without touching slot_index, generation, or buffer_seq (`W18C-1`).
        assert_eq!(tbl.update_mip_epoch(0x1000, 9), Some(12));
        let updated = tbl.lookup(0x1000).unwrap();
        assert_eq!(updated.slot_index, 12);
        assert_eq!(updated.generation, 1);
        assert_eq!(updated.mip_epoch, 9);
        assert_eq!(updated.buffer_seq, 100);
        // Release frees the slot for reuse and bumps its 16-bit generation tag.
        assert_eq!(tbl.release(0x1000).unwrap().slot_index, 12);
        let r1 = tbl
            .get_or_assign(0x3000, BindlessHeapKind::Resource, 12, 10, 100)
            .unwrap();
        assert_eq!(r1.generation, 2);
        assert!(tbl.lookup_checked(0x3000, r0.generation).is_none());
        assert_eq!(tbl.gen_mismatch_fallbacks(), 1);
        assert_eq!(tbl.len(), 2);
    }

    #[test]
    fn invariant_a_generation_tag_rejects_stale_reallocated_object() {
        let mut tbl = PersistentBindlessTable::new();
        let addr = 0xFFFF_1234_5678_9AB0_u64;
        let tag_raw = ViewRecordTag::new(addr, 7).pack_word_u64();
        let unpacked = ViewRecordTag::unpack_word_u64(tag_raw);
        assert_eq!(unpacked.addr_48, addr & OBJECT_ADDR_MASK);
        assert_eq!(unpacked.generation, 7);

        let v1 = tbl
            .get_or_assign_for_object(0xA001, BindlessHeapKind::Resource, 44, addr, 1, 1)
            .unwrap();
        assert_eq!(v1.generation, 1);
        assert!(tbl.is_record_live(ViewRecordTag::new(addr, v1.generation)));
        assert_eq!(
            tbl.resolve_or_null_rt(0xA001, v1.generation, addr, 2),
            (44, false)
        );

        // Free and reallocate the same address -> generation advances to 2.
        tbl.release(0xA001);
        assert!(!tbl.is_record_live(ViewRecordTag::new(addr, v1.generation)));
        let v2 = tbl
            .get_or_assign_for_object(0xA002, BindlessHeapKind::Resource, 44, addr, 2, 2)
            .unwrap();
        assert_eq!(v2.generation, 2);

        // Stale ready-table copy carrying v1.generation resolves to null fallback.
        let (fallback, used_fallback) = tbl.resolve_or_null_rt(0xA002, v1.generation, addr, 3);
        assert!(used_fallback);
        assert_eq!(fallback, DEFAULT_NULL_RT_FALLBACK_SLOTS[3]);
        assert_eq!(tbl.gen_mismatch_fallbacks(), 1);
        assert_eq!(tbl.null_rt_slots().fallbacks(), 1);

        // Fresh copy carrying v2.generation succeeds.
        assert_eq!(
            tbl.resolve_or_null_rt(0xA002, v2.generation, addr, 3),
            (44, false)
        );
    }

    #[test]
    fn invariant_b_single_view_quarantine_holds_six_frames_then_reclaims() {
        let mut q = SingleViewQuarantine::new();
        assert_eq!(q.hold_frames(), 6);
        assert_eq!(q.give_back(10, 100), None);
        assert_eq!(q.give_back(11, 100), None);
        assert_eq!(q.give_back(12, 101), None);
        assert_eq!(q.stats().quarantine_peak, 3);
        assert_eq!(q.stats().quarantine_held, 3);

        // At frame 105 (only 5 frames elapsed), nothing may be reclaimed.
        assert!(q.reclaim(105).is_empty());
        assert_eq!(q.stats().quarantine_reclaimed, 0);

        // At frame 106 (6 frames elapsed), slots from frame 100 reclaim cleanly.
        assert_eq!(q.reclaim(106), vec![10, 11]);
        assert_eq!(q.stats().quarantine_held, 1);
        assert_eq!(q.stats().quarantine_reclaimed, 2);

        // At frame 107, slot from frame 101 reclaims cleanly.
        assert_eq!(q.reclaim(107), vec![12]);
        assert_eq!(q.stats().quarantine_held, 0);
        assert_eq!(q.stats().quarantine_reclaimed, 3);
        assert_eq!(q.stats().quarantine_peak, 3);

        // Safety valve evicts oldest when max_held is exceeded.
        let mut capped = SingleViewQuarantine::with_policy(6, 2);
        assert_eq!(capped.give_back(1, 0), None);
        assert_eq!(capped.give_back(2, 0), None);
        assert_eq!(capped.give_back(3, 0), Some(1));
        assert_eq!(capped.stats().quarantine_early, 1);
    }

    #[test]
    fn invariant_c_borrow_tracker_enforces_word_match_and_120_frame_cooldown() {
        let bt = BorrowTracker::new(32);
        let words_a = hash_descriptor_words(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let words_b = hash_descriptor_words(&[9, 2, 3, 4, 5, 6, 7, 8]);
        assert_ne!(words_a, 0);
        assert_ne!(words_a, words_b);

        // Initial write to empty lender does not trigger restlessness cooldown.
        assert!(bt.on_lender_written(0, words_a).is_empty());
        assert_eq!(bt.try_borrow(5, 0, words_a), Some(true));
        assert_eq!(bt.try_borrow(5, 0, words_a), Some(false));
        assert_eq!(bt.of(5), 0);
        assert_eq!(bt.try_borrow(6, 0, words_b), None);
        assert_eq!(bt.stats().borrow_hits, 2);
        assert_eq!(bt.stats().borrow_word_mismatch_rejects, 1);

        // Overwriting lender with different words invalidates borrower 5 and starts 120-frame cooldown.
        assert_eq!(bt.on_lender_written(0, words_b), vec![5]);
        bt.own(5);
        assert_eq!(bt.of(5), 5);
        assert_eq!(bt.stats().borrow_invalidations, 1);

        // Rejected for frames 1..120.
        assert_eq!(bt.try_borrow(5, 0, words_b), None);
        for _ in 0..119 {
            bt.advance_frame();
        }
        assert_eq!(bt.try_borrow(5, 0, words_b), None);
        assert_eq!(bt.stats().borrow_cooldown_rejects, 2);

        // Frame 120 unlocks borrowing again.
        bt.advance_frame();
        assert_eq!(bt.try_borrow(5, 0, words_b), Some(true));
        assert_eq!(bt.of(5), 0);
        assert_eq!(bt.stats().borrow_hits, 3);
    }

    #[test]
    fn invariant_d_five_null_rt_fallback_slots_and_dim_clamp() {
        let rt = NullRtFallbackSlots::from_base(606_790);
        assert_eq!(
            rt.slots(),
            [606_790, 606_791, 606_792, 606_793, 606_794]
        );
        assert!(rt.is_fallback_slot(606_792));
        assert!(!rt.is_fallback_slot(42));
        assert_eq!(rt.resolve_rt_or_fallback(0x1000, 1, Some(77)), (77, false));
        assert_eq!(rt.resolve_rt_or_fallback(0, 1, Some(77)), (606_791, true));
        assert_eq!(rt.resolve_rt_or_fallback(0x1000, 99, None), (606_794, true));
        assert_eq!(clamp_null_srv_dimension(0), 2);
        assert_eq!(clamp_null_srv_dimension(4), 4);
        assert_eq!(clamp_null_srv_dimension(11), 10);
        assert_eq!(rt.fallback_for_zero_addr(7, 15), (606_792, 10));
        assert_eq!(rt.fallbacks(), 3);
    }

    #[test]
    fn sharded_lock_free_table_l1_quarantine_and_generations() {
        let tbl = ShardedPersistentBindlessTable::new();
        let obj = 0x5555_1000_u64;
        let s1 = tbl
            .get_or_assign_for_object(0x1111, BindlessHeapKind::Resource, 50, obj, 3, 10)
            .unwrap();
        assert_eq!(tbl.slot_count_u64(), 1);
        // First lookup populates via L1 written on assign -> L1 hit!
        assert_eq!(tbl.lookup_slot(0x1111), Some(50));
        assert_eq!(tbl.lookup_slot_checked(0x1111, s1.generation), Some(50));
        assert_eq!(tbl.lookup_slot_checked(0x1111, s1.generation + 1), None);
        let snap = tbl.lifetime_snapshot();
        assert!(snap.bindless_l1_hits >= 3);
        assert_eq!(snap.gen_mismatch_fallbacks, 1);

        // Quarantined release keeps slot 50 reserved for 6 frames.
        let _ = tbl.release_quarantined(0x1111, 20).unwrap();
        assert_eq!(tbl.slot_count_u64(), 0);
        assert_eq!(tbl.lookup_slot(0x1111), None);
        assert!(
            tbl.get_or_assign(0x2222, BindlessHeapKind::Resource, 50, 4, 10)
                .is_none(),
            "quarantined slot must not be reused before 6 completed frames"
        );
        assert_eq!(tbl.reclaim_quarantined(25), 0);
        assert_eq!(tbl.reclaim_quarantined(26), 1);

        // Once reclaimed, slot 50 may be assigned to a new view with a bumped generation.
        let s2 = tbl
            .get_or_assign_for_object(0x2222, BindlessHeapKind::Resource, 50, obj, 4, 11)
            .unwrap();
        assert_eq!(s2.generation, 2);
        assert_eq!(tbl.lifetime_snapshot().quarantine_reclaimed, 1);
        assert_eq!(tbl.lifetime_snapshot().quarantine_peak, 1);

        // Concurrent lookup stress test across 8 threads with zero panics.
        std::thread::scope(|sc| {
            for t in 0..8u64 {
                let tbl = &tbl;
                sc.spawn(move || {
                    for i in 0..2_000u64 {
                        let key = 0x9000 + t * 10_000 + (i % 8);
                        if i == 0 {
                            let _ = tbl.get_or_assign(
                                key,
                                BindlessHeapKind::Resource,
                                (1000 + t * 16 + i) as u32,
                                1,
                                1,
                            );
                        }
                        let _ = tbl.lookup_slot(key);
                    }
                });
            }
        });
        assert!(tbl.slot_count_u64() >= 9);
    }

    #[test]
    fn four_invariants_exact_rt_fallback_range_and_u16_gen_wrap() {
        assert_eq!(
            DEFAULT_NULL_RT_FALLBACK_SLOTS,
            [0x000E_FFF0, 0x000E_FFF1, 0x000E_FFF2, 0x000E_FFF3, 0x000E_FFF4]
        );
        // 16-bit monotonic generation skips 0 on wraparound (65535 -> 1).
        assert_eq!(next_nonzero_gen(u16::MAX), 1);
        assert_eq!(next_nonzero_gen(0), 1);
        assert_eq!(next_nonzero_gen(41), 42);

        // Fence-deferred SingleViewQuarantine enforces `completed_fence >= retired_fence`.
        let mut q = SingleViewQuarantine::new();
        let retired_frame = 40u64;
        let retired_fence = retired_frame + SINGLE_VIEW_QUARANTINE_FRAMES;
        assert_eq!(q.give_back(0x000E_FFF0, retired_frame), None);
        assert!(q.reclaim(retired_fence - 1).is_empty());
        assert_eq!(q.reclaim(retired_fence), vec![0x000E_FFF0]);
    }

    #[test]
    fn l1_backfills_on_miss_and_survives_concurrent_churn() {
        assert_eq!(L1_CACHE_SLOTS % BINDLESS_TABLE_SHARDS, 0);
        assert!(std::mem::size_of::<CachePaddedAtomicU64>() >= 64);

        let tbl = ShardedPersistentBindlessTable::new();
        let k1 = 0x1000_0001u64;
        let target_idx = ShardedPersistentBindlessTable::indices(k1).1;
        let mut k2 = k1 + 1;
        while ShardedPersistentBindlessTable::indices(k2).1 != target_idx {
            k2 += 1;
        }

        let s1 = tbl
            .get_or_assign(k1, BindlessHeapKind::Resource, 111, 1, 1)
            .unwrap();
        // Assigning colliding k2 evicts k1 from the shared direct-mapped L1 slot.
        let s2 = tbl
            .get_or_assign(k2, BindlessHeapKind::Resource, 222, 1, 1)
            .unwrap();

        let b0 = tbl.lifetime_snapshot();
        assert_eq!(tbl.lookup_slot(k1), Some(111));
        let b1 = tbl.lifetime_snapshot();
        assert_eq!(b1.bindless_l1_misses, b0.bindless_l1_misses + 1);
        assert_eq!(b1.bindless_l1_hits, b0.bindless_l1_hits);
        // Second lookup MUST hit the backfilled L1 entry without touching the shard map.
        assert_eq!(tbl.lookup_slot(k1), Some(111));
        let b2 = tbl.lifetime_snapshot();
        assert_eq!(b2.bindless_l1_hits, b1.bindless_l1_hits + 1);
        assert_eq!(b2.bindless_l1_misses, b1.bindless_l1_misses);

        // Same backfill check for `lookup_slot_checked` after evicting k1 again with k2.
        assert_eq!(tbl.lookup_slot_checked(k2, s2.generation), Some(222));
        let c0 = tbl.lifetime_snapshot();
        assert_eq!(tbl.lookup_slot_checked(k1, s1.generation), Some(111));
        let c1 = tbl.lifetime_snapshot();
        assert_eq!(c1.bindless_l1_misses, c0.bindless_l1_misses + 1);
        assert_eq!(tbl.lookup_slot_checked(k1, s1.generation), Some(111));
        let c2 = tbl.lifetime_snapshot();
        assert_eq!(c2.bindless_l1_hits, c1.bindless_l1_hits + 1);
        assert_eq!(c2.bindless_l1_misses, c1.bindless_l1_misses);

        // Concurrent fill-on-miss vs writer release must never resurrect released keys.
        std::thread::scope(|sc| {
            for _ in 0..6 {
                let tbl = &tbl;
                sc.spawn(move || {
                    for _ in 0..10_000 {
                        if let Some(slot) = tbl.lookup_slot(k1) {
                            assert_eq!(slot, 111);
                        }
                        if let Some(slot) = tbl.lookup_slot(k2) {
                            assert_eq!(slot, 222);
                        }
                    }
                });
            }
            let tbl_w = &tbl;
            sc.spawn(move || {
                for _ in 0..200 {
                    let _ = tbl_w.release(k1);
                    let _ = tbl_w.get_or_assign(k1, BindlessHeapKind::Resource, 111, 1, 1);
                }
            });
        });
        let _ = tbl.release(k1);
        assert_eq!(tbl.lookup_slot(k1), None);
    }
}
