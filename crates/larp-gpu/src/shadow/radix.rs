//! Lock-free 2-level 64 KiB direct radix page table fronting [`super::BUFFERS`].
//!
//! Adapted from `57-larp-more-better` `v0.7.0-experimental` (`GPL-3.0-or-later`).
//!
//! Geometry:
//! - `GRANULE_LOG2 = 16` (`64 KiB` granule = `65,536` bytes)
//! - `LEAF_LOG2 = 16` (`65,536` `AtomicU64` slots per `4 GiB` leaf = `512 KiB`/leaf)
//! - `TOP_LEN = 256` (`256 * 4 GiB = 1 TiB = 1 << 40` byte direct aperture)
//!
//! Each `AtomicU64` leaf cell encodes one of:
//! - `EMPTY_CELL` (`0`): no registered entry overlaps this 64 KiB granule.
//! - `TAG_DIRECT` (`0b01` in bits `62..64`): exactly one registered entry overlaps
//!   this granule (`slot_id` in `0..24`, monotonic `slot_gen` in `24..60`,
//!   `fed_kept` at bit `60`, `materialized` at bit `61`).
//! - `TAG_SPLIT` (`0b10` in bits `62..64`): 2+ registered entries overlap this
//!   granule (`split_id` in `0..24`, monotonic `split_gen` in `24..62`), pointing
//!   to an inline 4-entry `SmallRuns` (spilled `Box<[SplitRun]>` above 4) sorted
//!   in exact reverse `(start, resource)` precedence order.
//!
//! Synchronization & memory ordering:
//! - Single monotonic even/odd `epoch: AtomicU64` (even = quiescent, odd = writer
//!   active under `BUFFERS.write()`).
//! - Writers publish `SlotRecord` / `Arc<SplitGranule>` (under shard write lock
//!   release) strictly BEFORE storing the packed word into leaf cells with
//!   `Ordering::Release`. On removal, leaf cells are overwritten with
//!   `Ordering::Release` strictly BEFORE clearing shard slots.
//! - Readers load `epoch` with `Ordering::Acquire`, load leaf cells with
//!   `Ordering::Acquire`, verify `rec.word == word` / `granule.word == word`,
//!   issue `fence(Ordering::Acquire)`, and re-check `epoch` with
//!   `Ordering::Relaxed` — sound under both x86-64 TSO and the full Rust
//!   memory model.
//! - Per-thread `TlsCache` stores `Weak<T>` only, never strong `Arc<T>`, so an
//!   idle thread can never pin retired VRAM or inflate `Arc::strong_count`.
//! - Replaced/removed `Arc<T>` values are returned from writer operations so
//!   callers drop them strictly outside locks (leak-free, zero EBR IPIs).
//! - Kill switch: `LARP_SHADOW_RADIX=0` disables both `BufferRadix` and
//!   `ShadowDir` and falls back to `BUFFERS.read()`.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, OnceLock, RwLock, Weak};

/// Log2 of the 64 KiB radix granule size.
pub(super) const GRANULE_LOG2: u32 = 16;
/// Log2 of entries per 4 GiB leaf (65,536 granules).
pub(super) const LEAF_LOG2: u32 = 16;
/// Number of 64 KiB granules in one 4 GiB leaf.
pub(super) const LEAF_LEN: usize = 1 << LEAF_LOG2;
/// Number of 4 GiB top-level entries covering the 1 TiB (40-bit) direct aperture.
pub(super) const TOP_LEN: usize = 256;
/// Exclusive upper bound of the 2-level direct radix aperture (`1 TiB`).
pub(super) const APERTURE_END: u64 = (TOP_LEN as u64) << (GRANULE_LOG2 + LEAF_LOG2);

/// Cap single-entry radix fan-out at `16 GiB` (`262,144` granules) so synthetic
/// huge spans fall back cleanly via `overflow_entries` instead of allocating
/// 128 MiB of leaves.
const MAX_RADIX_SPAN_GRANULES: u64 = 1 << 18;

const EMPTY_CELL: u64 = 0;
const TAG_SHIFT: u32 = 62;
const TAG_DIRECT: u64 = 1;
const TAG_SPLIT: u64 = 2;

const SLOT_ID_MASK: u64 = (1u64 << 24) - 1;
const MAX_SLOTS: u32 = 1 << 24;

const DIRECT_GEN_SHIFT: u32 = 24;
const DIRECT_GEN_MASK: u64 = (1u64 << 36) - 1;
const DIRECT_FED_KEPT_BIT: u64 = 1u64 << 60;
const DIRECT_MATERIALIZED_BIT: u64 = 1u64 << 61;

const SPLIT_GEN_SHIFT: u32 = 24;
const SPLIT_GEN_MASK: u64 = (1u64 << 38) - 1;

const SHARD_BITS: u32 = 6;
const NUM_SHARDS: usize = 1 << SHARD_BITS; // 64 cache-line-aligned shards

const TLS_SLOT_CAP: usize = 128;
const TLS_SPLIT_CAP: usize = 16;
const SPLIT_INLINE: usize = 4;

type Leaf = Box<[AtomicU64; LEAF_LEN]>;

#[inline]
fn pack_direct(slot_id: u32, generation: u64, materialized: bool, fed_kept: bool) -> u64 {
    debug_assert!(slot_id < MAX_SLOTS);
    debug_assert!(generation != 0 && generation <= DIRECT_GEN_MASK);
    (TAG_DIRECT << TAG_SHIFT)
        | if materialized { DIRECT_MATERIALIZED_BIT } else { 0 }
        | if fed_kept { DIRECT_FED_KEPT_BIT } else { 0 }
        | ((generation & DIRECT_GEN_MASK) << DIRECT_GEN_SHIFT)
        | u64::from(slot_id)
}

#[inline]
fn pack_split(split_id: u32, generation: u64) -> u64 {
    debug_assert!(split_id < MAX_SLOTS);
    debug_assert!(generation != 0 && generation <= SPLIT_GEN_MASK);
    (TAG_SPLIT << TAG_SHIFT) | ((generation & SPLIT_GEN_MASK) << SPLIT_GEN_SHIFT) | u64::from(split_id)
}

#[inline]
fn alloc_leaf() -> Leaf {
    let mut vec = Vec::with_capacity(LEAF_LEN);
    vec.resize_with(LEAF_LEN, || AtomicU64::new(EMPTY_CELL));
    vec.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

#[inline]
fn alloc_boxed_array<T, const N: usize>(mut init: impl FnMut() -> T) -> Box<[T; N]> {
    let mut vec = Vec::with_capacity(N);
    vec.resize_with(N, &mut init);
    vec.into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

/// One registered buffer span overlapping a split 64 KiB granule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SplitRun {
    start: u64,
    end: u64,
    resource: usize,
    slot_word: u64,
}

impl SplitRun {
    const EMPTY: Self = Self { start: 0, end: 0, resource: 0, slot_word: 0 };

    #[inline]
    fn slot_id(self) -> u32 {
        (self.slot_word & SLOT_ID_MASK) as u32
    }

    #[inline]
    fn sort_key(self) -> (u64, usize) {
        (self.start, self.resource)
    }
}

enum RemoveRunOutcome {
    Empty,
    Single(SplitRun),
    Split(SmallRuns),
}

/// Inline 4-run storage for split 64 KiB granules (zero spill for `<= 4`
/// overlapping buffers; spills to `Box<[SplitRun]>` above 4). Always sorted
/// strictly descending by `(start, resource)`.
#[derive(Clone, Debug)]
enum SmallRuns {
    Inline { len: u8, buf: [SplitRun; SPLIT_INLINE] },
    Spilled(Box<[SplitRun]>),
}

impl SmallRuns {
    #[inline]
    fn as_slice(&self) -> &[SplitRun] {
        match self {
            Self::Inline { len, buf } => &buf[..usize::from(*len)],
            Self::Spilled(slice) => slice,
        }
    }

    fn from_pair_sorted(a: SplitRun, b: SplitRun) -> Self {
        let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
        if a.sort_key() >= b.sort_key() {
            buf[0] = a;
            buf[1] = b;
        } else {
            buf[0] = b;
            buf[1] = a;
        }
        Self::Inline { len: 2, buf }
    }

    fn with_inserted(&self, run: SplitRun) -> Self {
        let cur = self.as_slice();
        let pos = cur.partition_point(|r| r.sort_key() > run.sort_key());
        if cur.len() < SPLIT_INLINE {
            let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
            buf[..pos].copy_from_slice(&cur[..pos]);
            buf[pos] = run;
            buf[pos + 1..=cur.len()].copy_from_slice(&cur[pos..]);
            Self::Inline { len: (cur.len() + 1) as u8, buf }
        } else {
            let mut out = Vec::with_capacity(cur.len() + 1);
            out.extend_from_slice(&cur[..pos]);
            out.push(run);
            out.extend_from_slice(&cur[pos..]);
            Self::Spilled(out.into_boxed_slice())
        }
    }

    fn with_removed(&self, slot_id: u32) -> RemoveRunOutcome {
        let cur = self.as_slice();
        let Some(pos) = cur.iter().position(|r| r.slot_id() == slot_id) else {
            return match cur.len() {
                0 => RemoveRunOutcome::Empty,
                1 => RemoveRunOutcome::Single(cur[0]),
                _ => RemoveRunOutcome::Split(self.clone()),
            };
        };
        let new_len = cur.len() - 1;
        match new_len {
            0 => RemoveRunOutcome::Empty,
            1 => RemoveRunOutcome::Single(cur[1 - pos]),
            n if n <= SPLIT_INLINE => {
                let mut buf = [SplitRun::EMPTY; SPLIT_INLINE];
                buf[..pos].copy_from_slice(&cur[..pos]);
                buf[pos..n].copy_from_slice(&cur[pos + 1..]);
                RemoveRunOutcome::Split(Self::Inline { len: n as u8, buf })
            }
            n => {
                let mut out = Vec::with_capacity(n);
                out.extend_from_slice(&cur[..pos]);
                out.extend_from_slice(&cur[pos + 1..]);
                RemoveRunOutcome::Split(Self::Spilled(out.into_boxed_slice()))
            }
        }
    }

    fn with_updated_word(&self, slot_id: u32, new_word: u64) -> Self {
        match self {
            Self::Inline { len, buf } => {
                let mut next = *buf;
                for run in &mut next[..usize::from(*len)] {
                    if run.slot_id() == slot_id {
                        run.slot_word = new_word;
                        break;
                    }
                }
                Self::Inline { len: *len, buf: next }
            }
            Self::Spilled(slice) => {
                let mut out: Vec<SplitRun> = slice.to_vec();
                for run in &mut out {
                    if run.slot_id() == slot_id {
                        run.slot_word = new_word;
                        break;
                    }
                }
                Self::Spilled(out.into_boxed_slice())
            }
        }
    }
}

#[derive(Debug)]
struct SplitGranule {
    word: u64,
    runs: SmallRuns,
}

impl SplitGranule {
    #[inline]
    fn find_holder(&self, address: u64, end: u64) -> Option<SplitRun> {
        self.runs.as_slice().iter().copied().find(|r| r.start <= address && r.end >= end)
    }
}

struct SlotRecord<T> {
    word: u64,
    start: u64,
    end: u64,
    resource: usize,
    has_object: bool,
    shadow: Option<Arc<T>>,
}

impl<T> SlotRecord<T> {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, start: 0, end: 0, resource: 0, has_object: false, shadow: None }
    }
}

#[repr(align(64))]
struct SlotShard<T> {
    entries: RwLock<Vec<SlotRecord<T>>>,
}

impl<T> SlotShard<T> {
    const fn new() -> Self {
        Self { entries: RwLock::new(Vec::new()) }
    }
}

#[repr(align(64))]
struct SplitShard {
    entries: RwLock<Vec<Option<Arc<SplitGranule>>>>,
}

impl SplitShard {
    const fn new() -> Self {
        Self { entries: RwLock::new(Vec::new()) }
    }
}

#[repr(align(64))]
struct RadixHeader {
    /// Single monotonic even/odd table epoch (even = quiescent, odd = writer active).
    epoch: AtomicU64,
    /// Number of entries overlapping `< APERTURE_END` that could not be indexed
    /// in radix leaves (e.g. single span `> 16 GiB` or `slot_id` exhaustion).
    overflow_entries: AtomicU32,
}

impl RadixHeader {
    const fn new() -> Self {
        Self { epoch: AtomicU64::new(0), overflow_entries: AtomicU32::new(0) }
    }
}

/// Handle stored on each authoritative `BUFFERS` entry linking it to its
/// radix representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RadixHandle {
    /// Zero-length entry or `start >= APERTURE_END`: not placed in radix leaves.
    Unindexed,
    /// Giant span (`> MAX_RADIX_SPAN_GRANULES`) or slot exhaustion overlapping
    /// `< APERTURE_END`: increments `overflow_entries`.
    Overflow,
    /// Indexed across granules `g_lo..=g_hi` under `slot_id` with packed `word`.
    Indexed { slot_id: u32, word: u64, g_lo: u64, g_hi: u64 },
}

/// Writer-side slot/split allocators owned exclusively under `BUFFERS.write()`.
pub(super) struct RadixWriter {
    slot_free: Vec<u32>,
    next_slot: u32,
    split_free: Vec<u32>,
    next_split: u32,
    next_slot_gen: u64,
    next_split_gen: u64,
}

impl RadixWriter {
    pub(super) const fn new() -> Self {
        Self {
            slot_free: Vec::new(),
            next_slot: 0,
            split_free: Vec::new(),
            next_split: 0,
            next_slot_gen: 0,
            next_split_gen: 0,
        }
    }

    #[inline]
    fn alloc_slot_id(&mut self) -> Option<u32> {
        if let Some(id) = self.slot_free.pop() {
            return Some(id);
        }
        if self.next_slot >= MAX_SLOTS {
            return None;
        }
        let id = self.next_slot;
        self.next_slot += 1;
        Some(id)
    }

    #[inline]
    fn alloc_split_id(&mut self) -> Option<u32> {
        if let Some(id) = self.split_free.pop() {
            return Some(id);
        }
        if self.next_split >= MAX_SLOTS {
            return None;
        }
        let id = self.next_split;
        self.next_split += 1;
        Some(id)
    }

    #[inline]
    fn alloc_slot_gen(&mut self) -> u64 {
        self.next_slot_gen = (self.next_slot_gen % DIRECT_GEN_MASK) + 1;
        self.next_slot_gen
    }

    #[inline]
    fn alloc_split_gen(&mut self) -> u64 {
        self.next_split_gen = (self.next_split_gen % SPLIT_GEN_MASK) + 1;
        self.next_split_gen
    }

    /// Inserts a newly registered entry into `radix` while `BUFFERS.write()` is held.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert<T>(
        &mut self,
        radix: &BufferRadix<T>,
        start: u64,
        end: u64,
        resource: usize,
        has_object: bool,
        shadow: Option<Arc<T>>,
        fed_kept: bool,
    ) -> RadixHandle {
        if end <= start || start >= APERTURE_END {
            return RadixHandle::Unindexed;
        }
        let radix_end = end.min(APERTURE_END);
        let g_lo = start >> GRANULE_LOG2;
        let g_hi = (radix_end - 1) >> GRANULE_LOG2;
        if g_hi - g_lo + 1 > MAX_RADIX_SPAN_GRANULES {
            radix.header.overflow_entries.fetch_add(1, Ordering::Release);
            return RadixHandle::Overflow;
        }
        let Some(slot_id) = self.alloc_slot_id() else {
            radix.header.overflow_entries.fetch_add(1, Ordering::Release);
            return RadixHandle::Overflow;
        };
        let slot_gen = self.alloc_slot_gen();
        let word = pack_direct(slot_id, slot_gen, shadow.is_some(), fed_kept);

        // Publish SlotRecord BEFORE storing `word` into any leaf cell.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            if guard.len() <= local_ix {
                guard.resize_with(local_ix + 1, SlotRecord::empty);
            }
            guard[local_ix] = SlotRecord { word, start, end, resource, has_object, shadow };
        }

        let new_run = SplitRun { start, end, resource, slot_word: word };
        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get_or_init(alloc_leaf);

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                if cur == EMPTY_CELL {
                    cell.store(word, Ordering::Release);
                    continue;
                }
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        let other_slot = (cur & SLOT_ID_MASK) as u32;
                        let other_run = {
                            let s_ix = (other_slot as usize) & (NUM_SHARDS - 1);
                            let l_ix = (other_slot as usize) >> SHARD_BITS;
                            let guard = radix.slot_shards[s_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                            let rec = &guard[l_ix];
                            debug_assert_eq!(rec.word, cur);
                            SplitRun { start: rec.start, end: rec.end, resource: rec.resource, slot_word: cur }
                        };
                        let split_id = self.alloc_split_id().expect("MAX_GRANULES == MAX_SLOTS");
                        let split_gen = self.alloc_split_gen();
                        let split_word = pack_split(split_id, split_gen);
                        let runs = SmallRuns::from_pair_sorted(new_run, other_run);
                        let granule = Arc::new(SplitGranule { word: split_word, runs });
                        {
                            let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let l_ix = (split_id as usize) >> SHARD_BITS;
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            if guard.len() <= l_ix {
                                guard.resize_with(l_ix + 1, || None);
                            }
                            guard[l_ix] = Some(granule);
                        }
                        cell.store(split_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, split_gen);
                        {
                            let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let l_ix = (split_id as usize) >> SHARD_BITS;
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_inserted(new_run);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("invalid radix cell tag"),
                }
            }
            g = chunk_hi + 1;
        }

        RadixHandle::Indexed { slot_id, word, g_lo, g_hi }
    }

    /// Removes an entry from `radix` while `BUFFERS.write()` is held.
    /// Returns any `Arc<T>` held in the slot so the caller can drop it outside locks.
    pub(super) fn remove<T>(&mut self, radix: &BufferRadix<T>, handle: RadixHandle) -> Option<Arc<T>> {
        match handle {
            RadixHandle::Unindexed => None,
            RadixHandle::Overflow => {
                radix.header.overflow_entries.fetch_sub(1, Ordering::Release);
                None
            }
            RadixHandle::Indexed { slot_id, g_lo, g_hi, .. } => {
                let mut g = g_lo;
                while g <= g_hi {
                    let top_ix = (g >> LEAF_LOG2) as usize;
                    let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
                    let chunk_hi = g_hi.min(leaf_end_g);
                    let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

                    for cur_g in g..=chunk_hi {
                        let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                        let cur = cell.load(Ordering::Relaxed);
                        match cur >> TAG_SHIFT {
                            TAG_DIRECT => {
                                debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                                cell.store(EMPTY_CELL, Ordering::Release);
                            }
                            TAG_SPLIT => {
                                let split_id = (cur & SLOT_ID_MASK) as u32;
                                let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                                let l_ix = (split_id as usize) >> SHARD_BITS;
                                let outcome = {
                                    let guard =
                                        radix.split_shards[s_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                                    let old = guard[l_ix].as_ref().expect("active split granule");
                                    old.runs.with_removed(slot_id)
                                };
                                match outcome {
                                    RemoveRunOutcome::Empty => {
                                        // Update leaf FIRST before clearing split slot.
                                        cell.store(EMPTY_CELL, Ordering::Release);
                                        let mut guard = radix.split_shards[s_ix]
                                            .entries
                                            .write()
                                            .unwrap_or_else(|e| e.into_inner());
                                        guard[l_ix] = None;
                                        self.split_free.push(split_id);
                                    }
                                    RemoveRunOutcome::Single(only) => {
                                        // Update leaf to DIRECT FIRST before clearing split slot.
                                        cell.store(only.slot_word, Ordering::Release);
                                        let mut guard = radix.split_shards[s_ix]
                                            .entries
                                            .write()
                                            .unwrap_or_else(|e| e.into_inner());
                                        guard[l_ix] = None;
                                        self.split_free.push(split_id);
                                    }
                                    RemoveRunOutcome::Split(runs) => {
                                        let new_split_gen = self.alloc_split_gen();
                                        let new_split_word = pack_split(split_id, new_split_gen);
                                        {
                                            let mut guard = radix.split_shards[s_ix]
                                                .entries
                                                .write()
                                                .unwrap_or_else(|e| e.into_inner());
                                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                                        }
                                        cell.store(new_split_word, Ordering::Release);
                                    }
                                }
                            }
                            _ => unreachable!("indexed granule cannot be empty"),
                        }
                    }
                    g = chunk_hi + 1;
                }

                // Clear SlotRecord AFTER all leaves stop referencing `slot_id`.
                let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                let local_ix = (slot_id as usize) >> SHARD_BITS;
                let old_shadow = {
                    let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                    std::mem::replace(&mut guard[local_ix], SlotRecord::empty()).shadow
                };
                self.slot_free.push(slot_id);
                old_shadow
            }
        }
    }

    /// Publishes a newly materialized or replaced `Arc<T>` into `radix` while
    /// `BUFFERS.write()` is held. Returns any previous `Arc<T>` to drop outside locks.
    pub(super) fn set_shadow<T>(
        &mut self,
        radix: &BufferRadix<T>,
        handle: &mut RadixHandle,
        copy: Arc<T>,
        fed_kept: bool,
    ) -> Option<Arc<T>> {
        self.update_shadow(radix, handle, Some(copy), fed_kept)
    }

    /// Clears the materialized `Arc<T>` from `radix` (leaving the buffer entry
    /// registered so the next lookup remakes it) while `BUFFERS.write()` is held.
    /// Returns the previous `Arc<T>` to drop strictly outside locks.
    pub(super) fn clear_shadow<T>(
        &mut self,
        radix: &BufferRadix<T>,
        handle: &mut RadixHandle,
    ) -> Option<Arc<T>> {
        self.update_shadow(radix, handle, None, false)
    }

    fn update_shadow<T>(
        &mut self,
        radix: &BufferRadix<T>,
        handle: &mut RadixHandle,
        copy: Option<Arc<T>>,
        fed_kept: bool,
    ) -> Option<Arc<T>> {
        let RadixHandle::Indexed { slot_id, word, g_lo, g_hi } = *handle else {
            return None;
        };
        let slot_gen = self.alloc_slot_gen();
        let new_word = pack_direct(slot_id, slot_gen, copy.is_some(), copy.is_some() && fed_kept);

        // Publish updated SlotRecord FIRST so readers see the new generation/state.
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let old_shadow = {
            let mut guard = radix.slot_shards[shard_ix].entries.write().unwrap_or_else(|e| e.into_inner());
            let rec = &mut guard[local_ix];
            debug_assert_eq!(rec.word, word);
            rec.word = new_word;
            std::mem::replace(&mut rec.shadow, copy)
        };

        let mut g = g_lo;
        while g <= g_hi {
            let top_ix = (g >> LEAF_LOG2) as usize;
            let leaf_end_g = (((top_ix as u64) + 1) << LEAF_LOG2) - 1;
            let chunk_hi = g_hi.min(leaf_end_g);
            let leaf = radix.top[top_ix].get().expect("indexed leaf exists");

            for cur_g in g..=chunk_hi {
                let cell = &leaf[(cur_g as usize) & (LEAF_LEN - 1)];
                let cur = cell.load(Ordering::Relaxed);
                match cur >> TAG_SHIFT {
                    TAG_DIRECT => {
                        debug_assert_eq!((cur & SLOT_ID_MASK) as u32, slot_id);
                        cell.store(new_word, Ordering::Release);
                    }
                    TAG_SPLIT => {
                        let split_id = (cur & SLOT_ID_MASK) as u32;
                        let s_ix = (split_id as usize) & (NUM_SHARDS - 1);
                        let l_ix = (split_id as usize) >> SHARD_BITS;
                        let new_split_gen = self.alloc_split_gen();
                        let new_split_word = pack_split(split_id, new_split_gen);
                        {
                            let mut guard =
                                radix.split_shards[s_ix].entries.write().unwrap_or_else(|e| e.into_inner());
                            let old = guard[l_ix].as_ref().expect("active split granule");
                            let runs = old.runs.with_updated_word(slot_id, new_word);
                            guard[l_ix] = Some(Arc::new(SplitGranule { word: new_split_word, runs }));
                        }
                        cell.store(new_split_word, Ordering::Release);
                    }
                    _ => unreachable!("indexed granule cannot be empty"),
                }
            }
            g = chunk_hi + 1;
        }

        *handle = RadixHandle::Indexed { slot_id, word: new_word, g_lo, g_hi };
        old_shadow
    }
}

struct TlsSlotEntry<T> {
    word: u64,
    start: u64,
    end: u64,
    has_object: bool,
    weak: Weak<T>,
}

impl<T> TlsSlotEntry<T> {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, start: 0, end: 0, has_object: false, weak: Weak::new() }
    }
}

struct TlsSplitEntry {
    word: u64,
    granule: Option<Arc<SplitGranule>>,
}

impl TlsSplitEntry {
    fn empty() -> Self {
        Self { word: EMPTY_CELL, granule: None }
    }
}

/// Per-thread direct-mapped `Weak<T>` slot & split cache for lock-free radix reads.
/// Stores `Weak<T>` (never strong `Arc<T>`) so an idle thread can never pin a
/// retired buffer's VRAM or inflate `Arc::strong_count`.
pub(super) struct TlsCache<T> {
    epoch: u64,
    slot_mask: [u64; 2],
    slots: Option<Box<[TlsSlotEntry<T>; TLS_SLOT_CAP]>>,
    split_mask: u16,
    splits: Option<Box<[TlsSplitEntry; TLS_SPLIT_CAP]>>,
}

impl<T> TlsCache<T> {
    pub(super) const fn new() -> Self {
        Self { epoch: 0, slot_mask: [0; 2], slots: None, split_mask: 0, splits: None }
    }

    #[cold]
    #[inline(never)]
    fn sweep_dead(&mut self, epoch: u64) {
        if let Some(slots) = self.slots.as_mut() {
            for word_ix in 0..2 {
                let mut mask = self.slot_mask[word_ix];
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let idx = word_ix * 64 + bit;
                    if slots[idx].weak.strong_count() == 0 {
                        slots[idx] = TlsSlotEntry::empty();
                        self.slot_mask[word_ix] &= !(1u64 << bit);
                    }
                }
            }
        }
        if let Some(splits) = self.splits.as_mut() {
            let mut mask = self.split_mask;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                splits[bit] = TlsSplitEntry::empty();
            }
            self.split_mask = 0;
        }
        if epoch & 1 == 0 {
            self.epoch = epoch;
        }
    }

    #[inline]
    fn probe_slot(
        &self,
        slot_id: u32,
        word: u64,
        address: u64,
        end: u64,
        is_direct: bool,
    ) -> Option<FastLookup<T>> {
        let slots = self.slots.as_ref()?;
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        let entry = &slots[idx];
        if entry.word != word {
            return None;
        }
        if address < entry.start || end > entry.end {
            return Some(FastLookup::Miss { empty_granule: false });
        }
        let copy = entry.weak.upgrade()?;
        Some(FastLookup::Hit { copy, has_object: entry.has_object, is_direct })
    }

    #[inline]
    fn probe_slot_bounds(&self, slot_id: u32, word: u64, base: u64, end: u64) -> Option<bool> {
        let slots = self.slots.as_ref()?;
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        let entry = &slots[idx];
        if entry.word != word {
            return None;
        }
        Some(entry.start <= base && end <= entry.end)
    }

    #[inline]
    fn insert_slot(
        &mut self,
        slot_id: u32,
        word: u64,
        start: u64,
        end: u64,
        has_object: bool,
        weak: Weak<T>,
    ) {
        let slots = self.slots.get_or_insert_with(|| alloc_boxed_array(TlsSlotEntry::empty));
        let idx = (slot_id as usize) & (TLS_SLOT_CAP - 1);
        slots[idx] = TlsSlotEntry { word, start, end, has_object, weak };
        self.slot_mask[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn probe_split_holder(&self, split_id: u32, word: u64, address: u64, end: u64) -> Option<Option<SplitRun>> {
        let splits = self.splits.as_ref()?;
        let idx = (split_id as usize) & (TLS_SPLIT_CAP - 1);
        let entry = &splits[idx];
        if entry.word != word {
            return None;
        }
        Some(entry.granule.as_ref()?.find_holder(address, end))
    }

    #[inline]
    fn insert_split(&mut self, split_id: u32, word: u64, granule: Arc<SplitGranule>) {
        let splits = self.splits.get_or_insert_with(|| alloc_boxed_array(TlsSplitEntry::empty));
        let idx = (split_id as usize) & (TLS_SPLIT_CAP - 1);
        splits[idx] = TlsSplitEntry { word, granule: Some(granule) };
        self.split_mask |= 1u16 << idx;
    }
}

/// Outcome of a lock-free radix lookup for `[address, end)`.
pub(super) enum FastLookup<T> {
    /// Materialized, non-`fed_kept` holder found lock-free.
    /// `is_direct` is `true` only when the queried granule contains a single
    /// registered entry (so no narrower inner entry can alias inside the same
    /// 64 KiB granule).
    Hit { copy: Arc<T>, has_object: bool, is_direct: bool },
    /// Guaranteed miss: no registered entry holds `[address, end)`.
    Miss { empty_granule: bool },
    /// Fall back to `ShadowDir` / `BUFFERS` lock path.
    SlowPath,
}

/// Outcome of a lock-free `view_extent` / `keep_mirror` membership probe.
pub(super) enum FastViewExtent {
    /// A registered buffer holds `[base, end)`.
    Held,
    /// Granule `base >> 16` is completely empty.
    EmptyGranule,
    /// Fall back to `BUFFERS.read()`.
    SlowPath,
}

/// Lock-free 2-level 64 KiB direct radix page table (`TOP_LEN = 256` x `65,536`
/// `AtomicU64` leaves) paired with a single monotonic even/odd `epoch: AtomicU64`.
pub(super) struct BufferRadix<T> {
    header: RadixHeader,
    top: [OnceLock<Leaf>; TOP_LEN],
    slot_shards: [SlotShard<T>; NUM_SHARDS],
    split_shards: [SplitShard; NUM_SHARDS],
}

impl<T> BufferRadix<T> {
    pub(super) const fn new() -> Self {
        Self {
            header: RadixHeader::new(),
            top: [const { OnceLock::new() }; TOP_LEN],
            slot_shards: [const { SlotShard::new() }; NUM_SHARDS],
            split_shards: [const { SplitShard::new() }; NUM_SHARDS],
        }
    }

    #[inline(always)]
    pub(super) fn epoch(&self) -> u64 {
        self.header.epoch.load(Ordering::Acquire)
    }

    /// Marks start of a `BUFFERS.write()` radix mutation (even -> odd).
    #[inline(always)]
    pub(super) fn begin_write(&self) {
        let prev = self.header.epoch.fetch_add(1, Ordering::AcqRel);
        debug_assert_eq!(prev & 1, 0, "radix epoch must be even before begin_write");
    }

    /// Marks end of a `BUFFERS.write()` radix mutation (odd -> even).
    #[inline(always)]
    pub(super) fn end_write(&self) {
        let prev = self.header.epoch.fetch_add(1, Ordering::Release);
        debug_assert_eq!(prev & 1, 1, "radix epoch must be odd before end_write");
    }

    #[inline(always)]
    fn epoch_unchanged(&self, expected: u64) -> bool {
        fence(Ordering::Acquire);
        self.header.epoch.load(Ordering::Relaxed) == expected
    }

    /// Lock-free lookup of `[address, end)` (`address < end`) using caller-supplied
    /// `epoch` (`self.epoch()`) and per-thread `tls` cache.
    #[inline]
    pub(super) fn lookup_with_tls(
        &self,
        tls: &mut TlsCache<T>,
        epoch: u64,
        address: u64,
        end: u64,
    ) -> FastLookup<T> {
        if (epoch & 1) != 0
            || address >= APERTURE_END
            || self.header.overflow_entries.load(Ordering::Acquire) != 0
        {
            return FastLookup::SlowPath;
        }
        if tls.epoch != epoch {
            tls.sweep_dead(epoch);
        }
        let g = address >> GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return if self.epoch_unchanged(epoch) {
                FastLookup::Miss { empty_granule: true }
            } else {
                FastLookup::SlowPath
            };
        };
        let cell = &leaf[(g as usize) & (LEAF_LEN - 1)];

        for _ in 0..4 {
            let word = cell.load(Ordering::Acquire);
            let res = if word == EMPTY_CELL {
                Some(FastLookup::Miss { empty_granule: true })
            } else {
                match word >> TAG_SHIFT {
                    TAG_DIRECT => self.resolve_direct(tls, word, address, end, true),
                    TAG_SPLIT => self.resolve_split(tls, word, address, end),
                    _ => Some(FastLookup::SlowPath),
                }
            };
            if let Some(outcome) = res {
                return if self.epoch_unchanged(epoch) {
                    outcome
                } else {
                    FastLookup::SlowPath
                };
            }
            if !self.epoch_unchanged(epoch) {
                return FastLookup::SlowPath;
            }
        }
        FastLookup::SlowPath
    }

    #[inline]
    fn resolve_direct(
        &self,
        tls: &mut TlsCache<T>,
        word: u64,
        address: u64,
        end: u64,
        is_direct: bool,
    ) -> Option<FastLookup<T>> {
        if (word & DIRECT_FED_KEPT_BIT) != 0 {
            return Some(FastLookup::SlowPath);
        }
        let materialized = (word & DIRECT_MATERIALIZED_BIT) != 0;
        let slot_id = (word & SLOT_ID_MASK) as u32;
        if materialized && let Some(hit) = tls.probe_slot(slot_id, word, address, end, is_direct) {
            return Some(hit);
        }
        let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
        let local_ix = (slot_id as usize) >> SHARD_BITS;
        let guard = self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
        let rec = guard.get(local_ix)?;
        if rec.word != word {
            return None;
        }
        if address < rec.start || end > rec.end {
            return Some(FastLookup::Miss { empty_granule: false });
        }
        let Some(copy) = rec.shadow.as_ref().cloned() else {
            return Some(FastLookup::SlowPath);
        };
        let (start, rec_end, has_object) = (rec.start, rec.end, rec.has_object);
        drop(guard);
        if materialized {
            tls.insert_slot(slot_id, word, start, rec_end, has_object, Arc::downgrade(&copy));
        }
        Some(FastLookup::Hit { copy, has_object, is_direct })
    }

    fn resolve_split(
        &self,
        tls: &mut TlsCache<T>,
        word: u64,
        address: u64,
        end: u64,
    ) -> Option<FastLookup<T>> {
        let split_id = (word & SLOT_ID_MASK) as u32;
        let holder = if let Some(found) = tls.probe_split_holder(split_id, word, address, end) {
            found
        } else {
            let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
            let local_ix = (split_id as usize) >> SHARD_BITS;
            let guard = self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
            let g = guard.get(local_ix)?.as_ref()?;
            if g.word != word {
                return None;
            }
            let found = g.find_holder(address, end);
            let cloned = Arc::clone(g);
            drop(guard);
            tls.insert_split(split_id, word, cloned);
            found
        };
        let Some(run) = holder else {
            return Some(FastLookup::Miss { empty_granule: false });
        };
        let slot_word = run.slot_word;
        if (slot_word & DIRECT_FED_KEPT_BIT) != 0 || (slot_word & DIRECT_MATERIALIZED_BIT) == 0 {
            return Some(FastLookup::SlowPath);
        }
        self.resolve_direct(tls, slot_word, address, end, false)
    }

    /// Lock-free check whether any registered entry holds `[base, end)`, or
    /// granule `base >> 16` is completely empty.
    #[inline]
    pub(super) fn check_held_with_tls(
        &self,
        tls: &mut TlsCache<T>,
        epoch: u64,
        base: u64,
        end: u64,
    ) -> FastViewExtent {
        if (epoch & 1) != 0
            || base >= APERTURE_END
            || self.header.overflow_entries.load(Ordering::Acquire) != 0
        {
            return FastViewExtent::SlowPath;
        }
        if tls.epoch != epoch {
            tls.sweep_dead(epoch);
        }
        let g = base >> GRANULE_LOG2;
        let top_ix = (g >> LEAF_LOG2) as usize;
        let Some(leaf) = self.top[top_ix].get() else {
            return if self.epoch_unchanged(epoch) {
                FastViewExtent::EmptyGranule
            } else {
                FastViewExtent::SlowPath
            };
        };
        let cell = &leaf[(g as usize) & (LEAF_LEN - 1)];

        for _ in 0..4 {
            let word = cell.load(Ordering::Acquire);
            let res = if word == EMPTY_CELL {
                Some(FastViewExtent::EmptyGranule)
            } else {
                match word >> TAG_SHIFT {
                    TAG_DIRECT => {
                        let slot_id = (word & SLOT_ID_MASK) as u32;
                        if let Some(held) = tls.probe_slot_bounds(slot_id, word, base, end) {
                            Some(if held { FastViewExtent::Held } else { FastViewExtent::SlowPath })
                        } else {
                            let shard_ix = (slot_id as usize) & (NUM_SHARDS - 1);
                            let local_ix = (slot_id as usize) >> SHARD_BITS;
                            let guard =
                                self.slot_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                            guard.get(local_ix).filter(|rec| rec.word == word).map(|rec| {
                                if rec.start <= base && end <= rec.end {
                                    FastViewExtent::Held
                                } else {
                                    FastViewExtent::SlowPath
                                }
                            })
                        }
                    }
                    TAG_SPLIT => {
                        let split_id = (word & SLOT_ID_MASK) as u32;
                        let holder = if let Some(found) = tls.probe_split_holder(split_id, word, base, end) {
                            Some(found)
                        } else {
                            let shard_ix = (split_id as usize) & (NUM_SHARDS - 1);
                            let local_ix = (split_id as usize) >> SHARD_BITS;
                            let loaded = {
                                let guard =
                                    self.split_shards[shard_ix].entries.read().unwrap_or_else(|e| e.into_inner());
                                guard
                                    .get(local_ix)
                                    .and_then(|opt| opt.as_ref())
                                    .filter(|g| g.word == word)
                                    .map(|g| (g.find_holder(base, end), Arc::clone(g)))
                            };
                            loaded.map(|(found, cloned)| {
                                tls.insert_split(split_id, word, cloned);
                                found
                            })
                        };
                        holder.map(|found| {
                            if found.is_some() {
                                FastViewExtent::Held
                            } else {
                                FastViewExtent::SlowPath
                            }
                        })
                    }
                    _ => Some(FastViewExtent::SlowPath),
                }
            };
            if let Some(outcome) = res {
                return if self.epoch_unchanged(epoch) {
                    outcome
                } else {
                    FastViewExtent::SlowPath
                };
            }
            if !self.epoch_unchanged(epoch) {
                return FastViewExtent::SlowPath;
            }
        }
        FastViewExtent::SlowPath
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    const GRANULE_SIZE: u64 = 1 << GRANULE_LOG2;

    #[derive(Debug)]
    struct TestPayload {
        id: u64,
        start: u64,
        end: u64,
    }

    struct Harness {
        radix: Arc<BufferRadix<TestPayload>>,
        state: Arc<RwLock<(BTreeMap<(u64, usize), (u64, RadixHandle, Option<Arc<TestPayload>>)>, RadixWriter)>>,
    }

    impl Harness {
        fn new() -> Self {
            Self {
                radix: Arc::new(BufferRadix::new()),
                state: Arc::new(RwLock::new((BTreeMap::new(), RadixWriter::new()))),
            }
        }

        fn insert(&self, resource: usize, start: u64, end: u64, shadow: Option<Arc<TestPayload>>, fed_kept: bool) {
            let mut g = self.state.write().unwrap();
            self.radix.begin_write();
            let (map, writer) = &mut *g;
            let old = map.remove(&(start, resource)).map(|(_, h, s)| (writer.remove(&self.radix, h), s));
            let handle = writer.insert(&self.radix, start, end, resource, false, shadow.clone(), fed_kept);
            map.insert((start, resource), (end, handle, shadow));
            self.radix.end_write();
            drop(g);
            drop(old);
        }

        fn set_shadow(&self, resource: usize, start: u64, shadow: Arc<TestPayload>, fed_kept: bool) {
            let mut g = self.state.write().unwrap();
            self.radix.begin_write();
            let (map, writer) = &mut *g;
            let entry = map.get_mut(&(start, resource)).expect("entry must exist");
            let old_r = writer.set_shadow(&self.radix, &mut entry.1, shadow.clone(), fed_kept);
            let old_m = entry.2.replace(shadow);
            self.radix.end_write();
            drop(g);
            drop((old_r, old_m));
        }

        fn clear_shadow(&self, resource: usize, start: u64) -> (Option<Arc<TestPayload>>, Option<Arc<TestPayload>>) {
            let mut g = self.state.write().unwrap();
            self.radix.begin_write();
            let (map, writer) = &mut *g;
            let entry = map.get_mut(&(start, resource)).expect("entry must exist");
            let old_r = writer.clear_shadow(&self.radix, &mut entry.1);
            let old_m = entry.2.take();
            self.radix.end_write();
            (old_r, old_m)
        }

        fn remove(&self, resource: usize, start: u64) {
            let mut g = self.state.write().unwrap();
            self.radix.begin_write();
            let (map, writer) = &mut *g;
            let old = map.remove(&(start, resource)).map(|(_, h, s)| (writer.remove(&self.radix, h), s));
            self.radix.end_write();
            drop(g);
            drop(old);
        }

        fn reference_lookup(&self, address: u64, end: u64) -> Option<Arc<TestPayload>> {
            let g = self.state.read().unwrap();
            g.0.range(..=(address, usize::MAX))
                .rev()
                .find(|(_, (e, _, _))| *e >= end)
                .and_then(|(_, (_, _, s))| s.clone())
        }
    }

    #[test]
    fn direct_and_split_precedence_spill_and_cross_granule() {
        let h = Harness::new();
        let mut tls = TlsCache::new();
        let origin = 0x0000_2000_0000u64;

        // Empty granule miss.
        let ep0 = h.radix.epoch();
        assert!(matches!(
            h.radix.lookup_with_tls(&mut tls, ep0, origin, origin + 16),
            FastLookup::Miss { empty_granule: true }
        ));
        assert!(matches!(
            h.radix.check_held_with_tls(&mut tls, ep0, origin, origin + 16),
            FastViewExtent::EmptyGranule
        ));

        // Single direct entry spanning 3 granules.
        let p_outer = Arc::new(TestPayload { id: 1, start: origin, end: origin + 3 * GRANULE_SIZE });
        h.insert(1, p_outer.start, p_outer.end, Some(Arc::clone(&p_outer)), false);
        let ep1 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep1, origin + GRANULE_SIZE, origin + GRANULE_SIZE + 64) {
            FastLookup::Hit { copy, has_object: false, is_direct: true } => {
                assert!(Arc::ptr_eq(&copy, &p_outer));
            }
            _ => panic!("expected direct Hit"),
        }

        // Insert 5 overlapping entries in granule 0 to force SmallRuns inline -> spilled transition.
        let mut payloads = Vec::new();
        for i in 0..5u64 {
            let s = origin + 0x100 * (i + 1);
            let e = s + 0x400;
            let p = Arc::new(TestPayload { id: 10 + i, start: s, end: e });
            h.insert(10 + i as usize, s, e, Some(Arc::clone(&p)), false);
            payloads.push(p);
        }
        let ep2 = h.radix.epoch();
        // Query inside highest-start inner entry -> must win with `is_direct == false`.
        let q = origin + 0x520;
        match h.radix.lookup_with_tls(&mut tls, ep2, q, q + 0x20) {
            FastLookup::Hit { copy, is_direct: false, .. } => assert_eq!(copy.id, 14),
            _ => panic!("expected split Hit on highest-precedence inner entry"),
        }
        // Query past inner entries in granule 0 -> falls back to outer entry (id 1).
        match h.radix.lookup_with_tls(&mut tls, ep2, origin + 0x1000, origin + 0x1020) {
            FastLookup::Hit { copy, is_direct: false, .. } => assert_eq!(copy.id, 1),
            _ => panic!("expected split Hit on outer entry"),
        }
        // Granule 1 remains direct!
        match h.radix.lookup_with_tls(&mut tls, ep2, origin + GRANULE_SIZE + 0x20, origin + GRANULE_SIZE + 0x40) {
            FastLookup::Hit { copy, is_direct: true, .. } => assert_eq!(copy.id, 1),
            _ => panic!("granule 1 should remain TAG_DIRECT"),
        }
        // Same `(start, resource)` tie-break: higher `resource` wins.
        let p_tie = Arc::new(TestPayload { id: 99, start: payloads[4].start, end: payloads[4].end });
        h.insert(999, p_tie.start, p_tie.end, Some(Arc::clone(&p_tie)), false);
        let ep3 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep3, q, q + 0x20) {
            FastLookup::Hit { copy, is_direct: false, .. } => assert_eq!(copy.id, 99),
            _ => panic!("higher resource id must win exact-start tie"),
        }
    }

    #[test]
    fn clear_remove_and_gen_reuse_drop_arcs_and_avoid_aba() {
        let h = Harness::new();
        let mut tls = TlsCache::new();
        let base = 0x0000_3000_0000u64;
        let payload = Arc::new(TestPayload { id: 77, start: base, end: base + 2 * GRANULE_SIZE });
        h.insert(1, payload.start, payload.end, Some(Arc::clone(&payload)), false);

        let ep1 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep1, base, base + 64) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &payload)),
            _ => panic!("expected Hit"),
        }

        let (old_r, old_m) = h.clear_shadow(1, base);
        assert!(old_r.is_some() && old_m.is_some());
        drop((old_r, old_m));
        assert_eq!(Arc::strong_count(&payload), 1, "TLS cache must not retain strong Arc");

        let ep2 = h.radix.epoch();
        assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep2, base, base + 64), FastLookup::SlowPath));

        // Remove and re-insert same address (reuses freed slot_id with bumped generation).
        h.remove(1, base);
        let payload2 = Arc::new(TestPayload { id: 88, start: base, end: base + 2 * GRANULE_SIZE });
        h.insert(2, payload2.start, payload2.end, Some(Arc::clone(&payload2)), false);
        let ep3 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep3, base, base + 64) {
            FastLookup::Hit { copy, .. } => assert_eq!(copy.id, 88),
            _ => panic!("expected Hit on reused slot with new generation"),
        }
        h.remove(2, base);
        assert_eq!(Arc::strong_count(&payload2), 1);
    }

    #[test]
    fn overflow_and_aperture_bounds_fail_closed_to_slow_path() {
        let h = Harness::new();
        let mut tls = TlsCache::new();

        // Address past 1 TiB aperture returns SlowPath.
        let ep0 = h.radix.epoch();
        assert!(matches!(
            h.radix.lookup_with_tls(&mut tls, ep0, APERTURE_END, APERTURE_END + 16),
            FastLookup::SlowPath
        ));
        assert!(matches!(
            h.radix.check_held_with_tls(&mut tls, ep0, APERTURE_END, APERTURE_END + 16),
            FastViewExtent::SlowPath
        ));

        // Giant span (> 16 GiB) increments overflow_entries and disables fast path until removed.
        let normal = Arc::new(TestPayload { id: 5, start: 0x1000_0000, end: 0x1001_0000 });
        h.insert(5, normal.start, normal.end, Some(Arc::clone(&normal)), false);
        h.insert(6, 0x2000_0000, 0x2000_0000 + (MAX_RADIX_SPAN_GRANULES + 1) * GRANULE_SIZE, None, false);
        let ep1 = h.radix.epoch();
        assert!(matches!(
            h.radix.lookup_with_tls(&mut tls, ep1, normal.start, normal.start + 16),
            FastLookup::SlowPath
        ));
        h.remove(6, 0x2000_0000);
        let ep2 = h.radix.epoch();
        match h.radix.lookup_with_tls(&mut tls, ep2, normal.start, normal.start + 16) {
            FastLookup::Hit { copy, .. } => assert_eq!(copy.id, 5),
            _ => panic!("fast path must recover once overflow entry is removed"),
        }
    }

    #[test]
    fn concurrent_readers_and_writer_stress() {
        let h = Arc::new(Harness::new());
        let base = 0x0000_4000_0000u64;
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut readers = Vec::new();

        for tid in 0..4usize {
            let h = Arc::clone(&h);
            let done = Arc::clone(&done);
            readers.push(std::thread::spawn(move || {
                let mut tls = TlsCache::new();
                let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (tid as u64 + 1);
                let mut next = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                };
                let mut hits = 0u64;
                while !done.load(Ordering::Acquire) {
                    let off = (next() % (6 * GRANULE_SIZE)) & !0xFF;
                    let addr = base + off;
                    let ep = h.radix.epoch();
                    match h.radix.lookup_with_tls(&mut tls, ep, addr, addr + 64) {
                        FastLookup::Hit { copy, .. } => {
                            assert!(copy.start <= addr && copy.end >= addr + 64);
                            hits += 1;
                        }
                        FastLookup::Miss { .. } | FastLookup::SlowPath => {
                            let _ = h.reference_lookup(addr, addr + 64);
                        }
                    }
                    let _ = h.radix.check_held_with_tls(&mut tls, ep, addr, addr + 64);
                }
                hits
            }));
        }

        // Single writer churning direct, split, shadow set/clear, and remove.
        let mut live: Vec<(usize, u64)> = Vec::new();
        for step in 0..2_000usize {
            let slot = step % 16;
            let start = base + ((slot as u64 * 0x4000) % (5 * GRANULE_SIZE));
            let len = if slot % 4 == 0 { 2 * GRANULE_SIZE } else { 0x6000 };
            let res = 100 + slot;
            if let Some(pos) = live.iter().position(|&(r, s)| r == res && s == start) {
                match step % 3 {
                    0 => {
                        let (a, b) = h.clear_shadow(res, start);
                        drop((a, b));
                    }
                    1 => {
                        let p = Arc::new(TestPayload { id: step as u64, start, end: start + len });
                        h.set_shadow(res, start, p, false);
                    }
                    _ => {
                        h.remove(res, start);
                        live.swap_remove(pos);
                    }
                }
            } else {
                let p = Arc::new(TestPayload { id: step as u64, start, end: start + len });
                h.insert(res, start, start + len, Some(p), false);
                live.push((res, start));
            }
        }
        done.store(true, Ordering::Release);
        for r in readers {
            let _ = r.join().expect("reader thread must not panic");
        }
        for (res, start) in live {
            h.remove(res, start);
        }
        assert_eq!(h.radix.header.overflow_entries.load(Ordering::Acquire), 0);
        assert_eq!(h.radix.epoch() & 1, 0);
    }
}
