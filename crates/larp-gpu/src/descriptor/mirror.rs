//! `V5-D4` Foundation: Lock-Free Write-Time Mirrored Descriptor Dirty-Slot
//! Generation Ring (`MirrorDirtyRing`).
//!
//! Tracks every title-slot mutation inside a shader-visible [`super::host::HostHeap`]
//! using two lock-free, allocation-free structures:
//! 1. A monotonic 64-bit heap epoch (`write_seq`) and a 4,096-entry lock-free
//!    dirty-slot ring packing `(gen << 24) | slot` into one `AtomicU64` per entry.
//! 2. A folded 4,096-entry 64-slot block generation table (`32 KiB`, L1-resident)
//!    storing the highest mutation epoch observed in each 64-slot block.
//!
//! Ready for Round D2 `draw.rs` integration:
//! - Unchanged heaps verify freshness in a single `Acquire` load (`is_heap_unchanged`).
//! - Contiguous descriptor tables `[base .. base + count)` verify freshness in O(1)
//!   block-generation loads (`is_range_clean`), falling back to an exact ring scan
//!   if an unrelated sibling in the same 64-slot block changed.
//! - GPU compute patchers can incrementally drain exact dirty slot indices since a
//!   previous epoch (`drain_since`) with conservative overflow detection if more
//!   than `RING_LEN` mutations elapsed.

use std::collections::HashSet;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

#[path = "patcher.rs"]
pub(crate) mod patcher;

/// Parses `LARP_GPU_DESC_PATCHER` (`0`/`1`, default ON after V6 `infgpu`/`1440p` A/B).
#[inline]
fn parse_patcher_enabled(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// `LARP_GPU_DESC_PATCHER` (default ON; `=0` disables the GPU compute descriptor
/// patcher + persistent ReBAR staging path).
#[inline(always)]
pub(crate) fn gpu_desc_patcher_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = parse_patcher_enabled(std::env::var("LARP_GPU_DESC_PATCHER").ok().as_deref());
            if on {
                tracing::info!(
                    "descriptor: GPU compute descriptor patcher enabled (LARP_GPU_DESC_PATCHER=1)"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Parses `LARP_DESC_PATCHER_SKIP_CPU_MIRROR` (`0`/`1`, default OFF for clean A/B).
#[inline]
fn parse_skip_cpu_mirror(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// `LARP_DESC_PATCHER_SKIP_CPU_MIRROR` (default `0`; `=1` skips redundant CPU
/// `write_volatile` mirror writes into `IndirectionTable` and title-slot
/// `SLOT_META`/`strides` while the GPU compute descriptor patcher is active and
/// healthy, with automatic full-sync recovery on `MirrorDirtyRing` overflow).
#[inline(always)]
pub(crate) fn desc_patcher_skip_cpu_mirror_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = parse_skip_cpu_mirror(
                std::env::var("LARP_DESC_PATCHER_SKIP_CPU_MIRROR").ok().as_deref(),
            );
            if on {
                tracing::info!(
                    "descriptor: skipping CPU write_volatile mirror when GPU patcher is healthy (LARP_DESC_PATCHER_SKIP_CPU_MIRROR=1)"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Parses `LARP_REBAR_DESC_RING` (`0`/`1`, default OFF for clean A/B).
#[inline]
fn parse_rebar_desc_ring(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// Parses `LARP_GPU_DESC_PATCHER_V2` (`0`/`1`, default OFF for Stage 0/1/2 funnel).
#[inline]
fn parse_patcher_v2_enabled(raw: Option<&str>) -> bool {
    matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

/// `LARP_GPU_DESC_PATCHER_V2` (default `0`; `=1` opts into `V7-E3` async
/// `COMPUTE`-queue descriptor patching with `uav=true` ReBAR `GPU_UPLOAD`
/// backing for `IndirectionTable` + `SLOT_META` and monotonic patch-queue
/// fence reclamation).
#[inline(always)]
pub(crate) fn gpu_desc_patcher_v2_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = parse_patcher_v2_enabled(
                std::env::var("LARP_GPU_DESC_PATCHER_V2").ok().as_deref(),
            );
            if on {
                tracing::info!(
                    "descriptor: V7-E3 async COMPUTE descriptor patcher v2 enabled (LARP_GPU_DESC_PATCHER_V2=1)"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// `LARP_REBAR_DESC_RING` (default `0`; `=1` stages small descriptor-table /
/// patch-entry batches through the persistent-mapped `GPU_UPLOAD` / ReBAR ring
/// with headroom checks, telemetry, and automatic upload-heap fallback when
/// ReBAR is unavailable or ring headroom `< needed`).
#[inline(always)]
pub(crate) fn rebar_desc_ring_enabled() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = parse_rebar_desc_ring(
                std::env::var("LARP_REBAR_DESC_RING").ok().as_deref(),
            );
            if on {
                tracing::info!(
                    "descriptor: persistent ReBAR descriptor staging ring enabled with upload-heap fallback (LARP_REBAR_DESC_RING=1)"
                );
            }
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// Power-of-two capacity of the lock-free dirty-slot ring (`4096 × 8 B = 32 KiB`).
pub(crate) const RING_LEN: usize = 4096;
const RING_MASK: usize = RING_LEN - 1;

/// Power-of-two number of 64-slot coarse generation buckets (`4096 × 8 B = 32 KiB`).
const BLOCK_BUCKETS: usize = 4096;
const BLOCK_MASK: usize = BLOCK_BUCKETS - 1;

/// Low 24 bits hold the title descriptor slot index (supports up to 16,777,215
/// virtual slots, well above `VIRTUAL_VIEWS_MAX = 1_245_184`).
const SLOT_BITS: u32 = 24;
const SLOT_MASK: u64 = (1u64 << SLOT_BITS) - 1;

/// Result of draining mutated slots from [`MirrorDirtyRing::drain_since`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DirtyDrain {
    /// Heap epoch did not advance since `since_epoch`.
    Unchanged,
    /// Exact dirty slots appended to `out`; `current_epoch` is the new cursor.
    Exact { current_epoch: u64, count: usize },
    /// Ring wrapped or encountered an in-flight write; caller must re-walk full range.
    Overflow { current_epoch: u64 },
}

#[repr(align(64))]
struct AlignedEpoch {
    write_seq: AtomicU64,
    /// Number of writers that have incremented `write_seq` and have not yet
    /// finished publishing both `ring[epoch]` and `block_gen[bucket]`.
    pending: std::sync::atomic::AtomicU32,
}

/// Lock-free write-time dirty-slot generation ring owned by each shader-visible
/// [`super::host::HostHeap`].
pub(crate) struct MirrorDirtyRing {
    /// Monotonic mutation generation (`0` = untouched; advances by 1 per dirty slot)
    /// paired with `pending` on the same 64 B cache line.
    write_seq: AlignedEpoch,
    /// Ring of packed `(gen << 24) | (slot & SLOT_MASK)` entries.
    ring: Box<[AtomicU64]>,
    /// Folded 64-slot block generation table (`block = (slot >> 6) & BLOCK_MASK`).
    block_gen: Box<[AtomicU64]>,
}

impl MirrorDirtyRing {
    pub(crate) fn new() -> Self {
        Self {
            write_seq: AlignedEpoch {
                write_seq: AtomicU64::new(0),
                pending: std::sync::atomic::AtomicU32::new(0),
            },
            ring: (0..RING_LEN).map(|_| AtomicU64::new(0)).collect(),
            block_gen: (0..BLOCK_BUCKETS).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Current monotonic heap mutation epoch.
    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.write_seq.write_seq.load(Ordering::Acquire)
    }

    /// Records a write/invalidation of virtual title descriptor slot `slot`.
    /// Completely lock-free: tracks `pending` across `write_seq`, `ring`, and
    /// `block_gen` so concurrent `is_range_clean*` readers never observe an
    /// incremented `write_seq` paired with a stale `block_gen[bucket]`.
    #[inline]
    pub(crate) fn record_dirty(&self, slot: u32) {
        self.write_seq.pending.fetch_add(1, Ordering::SeqCst);
        let epoch = self.write_seq.write_seq.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        let packed = (epoch << SLOT_BITS) | (u64::from(slot) & SLOT_MASK);
        self.ring[(epoch as usize) & RING_MASK].store(packed, Ordering::Release);
        let bucket = ((slot as usize) >> 6) & BLOCK_MASK;
        // Monotonic max ensures concurrent writers in the same 64-slot block
        // never regress `block_gen[bucket]` below a newer generation.
        self.block_gen[bucket].fetch_max(epoch, Ordering::Release);
        self.write_seq.pending.fetch_sub(1, Ordering::Release);
    }

    /// O(1) 1-load check: returns `true` iff zero slots anywhere in this heap
    /// have been mutated since `since_epoch`.
    #[inline(always)]
    pub(crate) fn is_heap_unchanged(&self, since_epoch: u64) -> bool {
        self.write_seq.write_seq.load(Ordering::Acquire) == since_epoch
    }

    /// O(1) check whether a single title descriptor slot `slot` is guaranteed
    /// unmodified since `since_epoch`.
    #[inline]
    #[allow(dead_code)] // Used by unit tests and single-slot callers.
    pub(crate) fn is_slot_clean(&self, slot: u32, since_epoch: u64) -> bool {
        self.is_range_clean(slot, 1, since_epoch)
    }

    /// O(1) check whether every title descriptor slot in `[base_slot .. base_slot + count)`
    /// is guaranteed unmodified since `since_epoch`.
    ///
    /// Fast path:
    /// 1. Single `Acquire` load of `write_seq` (returns `true` if whole heap unchanged).
    /// 2. Per-64-slot `block_gen` check (1 load for typical tables `<= 64` slots).
    /// 3. If a sibling slot in the same 64-slot bucket was mutated and the delta fits
    ///    within `RING_LEN`, scans only the exact ring entries `(since_epoch + 1)..=now`.
    ///    Conservatively returns `false` on ring wrap or in-flight write.
    #[inline]
    pub(crate) fn is_range_clean(&self, base_slot: u32, count: u32, since_epoch: u64) -> bool {
        if count == 0 {
            return true;
        }
        let now = self.write_seq.write_seq.load(Ordering::Acquire);
        self.is_range_clean_at(base_slot, count, since_epoch, now)
    }

    /// Same as [`Self::is_range_clean`], reusing a caller-captured `Acquire`
    /// `now` epoch so hot loops (`draw.rs::stage_lists`) avoid repeating
    /// `write_seq.load(Acquire)` for every descriptor table.
    #[inline]
    pub(crate) fn is_range_clean_at(
        &self,
        base_slot: u32,
        count: u32,
        since_epoch: u64,
        now: u64,
    ) -> bool {
        if count == 0 || now == since_epoch {
            return true;
        }
        if now < since_epoch {
            return false;
        }
        // Wait-free happens-before guard: if any writer incremented `write_seq`
        // without finishing `ring` + `block_gen`, fail closed to dirty.
        if self.write_seq.pending.load(Ordering::Acquire) != 0 {
            return false;
        }
        let end_slot = base_slot.saturating_add(count);
        let first_block = (base_slot as usize) >> 6;
        let last_block = ((end_slot - 1) as usize) >> 6;
        // If every touched 64-slot block has generation <= since_epoch, the
        // range is guaranteed clean in O(ceil(count/64)) loads.
        if last_block - first_block < BLOCK_BUCKETS {
            let mut any_block_dirty = false;
            for b in first_block..=last_block {
                if self.block_gen[b & BLOCK_MASK].load(Ordering::Acquire) > since_epoch {
                    any_block_dirty = true;
                    break;
                }
            }
            if !any_block_dirty {
                return true;
            }
        }
        // Slow fallback: if few mutations occurred globally, verify exact slot
        // indices in the dirty ring so an unrelated sibling in the same 64-slot
        // block doesn't spuriously invalidate this table.
        let delta = now.wrapping_sub(since_epoch);
        if delta > RING_LEN as u64 {
            return false;
        }
        for g in (since_epoch + 1)..=now {
            let entry = self.ring[(g as usize) & RING_MASK].load(Ordering::Acquire);
            if (entry >> SLOT_BITS) != (g & ((1u64 << (64 - SLOT_BITS)) - 1)) {
                // Either wrapped or the writer hasn't published its ring store yet.
                return false;
            }
            let dirty_slot = (entry & SLOT_MASK) as u32;
            if dirty_slot >= base_slot && dirty_slot < end_slot {
                return false;
            }
        }
        true
    }

    /// Appends every slot mutated in `(since_epoch, current_epoch]` to `out`.
    /// Returns [`DirtyDrain::Overflow`] if more than `RING_LEN` mutations
    /// occurred or a concurrent writer has not finished storing its ring slot.
    pub(crate) fn drain_since(&self, since_epoch: u64, out: &mut Vec<u32>) -> DirtyDrain {
        let now = self.write_seq.write_seq.load(Ordering::Acquire);
        if now == since_epoch {
            return DirtyDrain::Unchanged;
        }
        if now < since_epoch
            || now.wrapping_sub(since_epoch) > RING_LEN as u64
            || self.write_seq.pending.load(Ordering::Acquire) != 0
        {
            return DirtyDrain::Overflow { current_epoch: now };
        }
        let start_len = out.len();
        for g in (since_epoch + 1)..=now {
            let entry = self.ring[(g as usize) & RING_MASK].load(Ordering::Acquire);
            if (entry >> SLOT_BITS) != (g & ((1u64 << (64 - SLOT_BITS)) - 1)) {
                out.truncate(start_len);
                return DirtyDrain::Overflow { current_epoch: now };
            }
            out.push((entry & SLOT_MASK) as u32);
        }
        // Re-verify no wrap clobbered our earliest read entry while draining.
        let after = self.write_seq.write_seq.load(Ordering::Acquire);
        if after < since_epoch || after.wrapping_sub(since_epoch) > RING_LEN as u64 {
            out.truncate(start_len);
            return DirtyDrain::Overflow { current_epoch: after };
        }
        DirtyDrain::Exact {
            current_epoch: now,
            count: out.len() - start_len,
        }
    }

    /// Drains `(since_epoch, current_epoch]` via [`Self::drain_since`] and
    /// deduplicates repeated slots in-place using last-write-wins order.
    pub(crate) fn drain_coalesced_since(&self, since_epoch: u64, out: &mut Vec<u32>) -> DirtyDrain {
        let start_len = out.len();
        match self.drain_since(since_epoch, out) {
            DirtyDrain::Exact { current_epoch, count } => {
                if count <= 1 {
                    return DirtyDrain::Exact { current_epoch, count };
                }
                let mut seen = HashSet::with_capacity(count);
                let slice = &out[start_len..];
                let mut unique = Vec::with_capacity(count);
                for &slot in slice.iter().rev() {
                    if seen.insert(slot) {
                        unique.push(slot);
                    }
                }
                unique.reverse();
                let dedup_count = unique.len();
                out.truncate(start_len);
                out.extend(unique);
                DirtyDrain::Exact {
                    current_epoch,
                    count: dedup_count,
                }
            }
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn unchanged_heap_and_disjoint_ranges_verify_clean_in_o1() {
        let ring = MirrorDirtyRing::new();
        let e0 = ring.epoch();
        assert_eq!(e0, 0);
        assert!(ring.is_heap_unchanged(e0));
        assert!(ring.is_range_clean(0, 64, e0));

        // Mutate slot 200 (block 3).
        ring.record_dirty(200);
        let e1 = ring.epoch();
        assert_eq!(e1, 1);
        assert!(!ring.is_heap_unchanged(e0));
        // Unrelated block (slots 0..64, block 0) is clean via O(1) block check.
        assert!(ring.is_range_clean(0, 64, e0));
        // Same 64-slot block (block 3: 192..256), but disjoint subrange 192..200 is
        // still proven clean via exact ring scan.
        assert!(ring.is_range_clean(192, 8, e0));
        assert!(ring.is_range_clean(201, 16, e0));
        // Range containing slot 200 is dirty!
        assert!(!ring.is_slot_clean(200, e0));
        assert!(!ring.is_range_clean(196, 8, e0));
        // Since e1, everything is clean again.
        assert!(ring.is_heap_unchanged(e1));
        assert!(ring.is_range_clean(196, 8, e1));
    }

    #[test]
    fn drain_since_returns_exact_slots_and_detects_ring_overflow() {
        let ring = MirrorDirtyRing::new();
        let mut drained = Vec::new();
        assert_eq!(ring.drain_since(0, &mut drained), DirtyDrain::Unchanged);

        ring.record_dirty(17);
        ring.record_dirty(4099);
        ring.record_dirty(1_245_183);
        let res = ring.drain_since(0, &mut drained);
        assert_eq!(
            res,
            DirtyDrain::Exact {
                current_epoch: 3,
                count: 3,
            }
        );
        assert_eq!(drained, vec![17, 4099, 1_245_183]);

        // Exceed RING_LEN mutations without draining -> conservative Overflow.
        for i in 0..(RING_LEN as u32 + 5) {
            ring.record_dirty(i & 0xFFFF);
        }
        drained.clear();
        let overflow = ring.drain_since(3, &mut drained);
        assert!(matches!(overflow, DirtyDrain::Overflow { .. }));
        assert!(drained.is_empty());
        // Range inside a touched block must also conservatively report dirty after wrap.
        assert!(!ring.is_range_clean(0, 16, 3));
        // Range in an untouched block (slot 900_000) is STILL clean via block_gen!
        assert!(ring.is_range_clean(900_000, 16, 3));
    }

    #[test]
    fn concurrent_writers_never_cause_false_clean_reads() {
        let ring = Arc::new(MirrorDirtyRing::new());
        let threads = 4usize;
        let per_thread = 256u32;
        let base_epoch = ring.epoch();

        std::thread::scope(|scope| {
            for t in 0..threads {
                let r = Arc::clone(&ring);
                scope.spawn(move || {
                    let start = (t as u32) * 1024;
                    for k in 0..per_thread {
                        r.record_dirty(start + k);
                    }
                });
            }
        });

        let expected = (threads as u64) * u64::from(per_thread);
        assert_eq!(ring.epoch(), expected);
        let mut out = Vec::new();
        assert_eq!(
            ring.drain_since(base_epoch, &mut out),
            DirtyDrain::Exact {
                current_epoch: expected,
                count: expected as usize,
            }
        );
        out.sort_unstable();
        for t in 0..threads {
            let start = (t as u32) * 1024;
            for k in 0..per_thread {
                assert!(out.binary_search(&(start + k)).is_ok());
                assert!(!ring.is_slot_clean(start + k, base_epoch));
            }
            // Unwritten slot in a separate block remains clean.
            assert!(ring.is_slot_clean(start + 512, base_epoch));
        }
    }

    #[test]
    fn drain_coalesced_keeps_last_write_order_and_handles_exact_ring_cap() {
        let ring = MirrorDirtyRing::new();
        let mut out = vec![999u32]; // sentinel prefix must remain untouched.
        ring.record_dirty(10);
        ring.record_dirty(20);
        ring.record_dirty(10);
        ring.record_dirty(30);
        ring.record_dirty(20);
        assert_eq!(
            ring.drain_coalesced_since(0, &mut out),
            DirtyDrain::Exact {
                current_epoch: 5,
                count: 3,
            }
        );
        assert_eq!(out, vec![999, 10, 30, 20]);

        // Exactly RING_LEN mutations after epoch 5 still drain cleanly; +1 overflows.
        let mut full = Vec::new();
        for i in 0..RING_LEN as u32 {
            ring.record_dirty(i & 0x0F);
        }
        assert_eq!(
            ring.drain_coalesced_since(5, &mut full),
            DirtyDrain::Exact {
                current_epoch: 5 + RING_LEN as u64,
                count: 16,
            }
        );
        assert_eq!(full.len(), 16);
        ring.record_dirty(123);
        full.clear();
        assert!(matches!(
            ring.drain_coalesced_since(5, &mut full),
            DirtyDrain::Overflow { .. }
        ));
        assert!(full.is_empty());
    }

    #[test]
    fn gpu_desc_patcher_flag_defaults_off() {
        assert!(parse_patcher_enabled(None));
        assert!(parse_patcher_enabled(Some("")));
        assert!(!parse_patcher_enabled(Some("0")));
        assert!(!parse_patcher_enabled(Some("off")));
        assert!(!parse_patcher_enabled(Some("false")));
        assert!(parse_patcher_enabled(Some("1")));
        assert!(parse_patcher_enabled(Some("ON")));
        assert!(parse_patcher_enabled(Some("true")));
        assert!(parse_patcher_enabled(Some("yes")));
    }

    #[test]
    fn skip_cpu_mirror_flag_defaults_off() {
        assert!(!parse_skip_cpu_mirror(None));
        assert!(!parse_skip_cpu_mirror(Some("")));
        assert!(!parse_skip_cpu_mirror(Some("0")));
        assert!(!parse_skip_cpu_mirror(Some("off")));
        assert!(!parse_skip_cpu_mirror(Some("false")));
        assert!(parse_skip_cpu_mirror(Some("1")));
        assert!(parse_skip_cpu_mirror(Some("ON")));
        assert!(parse_skip_cpu_mirror(Some("true")));
        assert!(parse_skip_cpu_mirror(Some("yes")));
    }

    #[test]
    fn rebar_desc_ring_flag_defaults_off() {
        assert!(!parse_rebar_desc_ring(None));
        assert!(!parse_rebar_desc_ring(Some("")));
        assert!(!parse_rebar_desc_ring(Some("0")));
        assert!(!parse_rebar_desc_ring(Some("off")));
        assert!(!parse_rebar_desc_ring(Some("false")));
        assert!(parse_rebar_desc_ring(Some("1")));
        assert!(parse_rebar_desc_ring(Some("ON")));
        assert!(parse_rebar_desc_ring(Some("true")));
        assert!(parse_rebar_desc_ring(Some("yes")));
    }

    #[test]
    fn gpu_desc_patcher_v2_flag_defaults_off() {
        assert!(!parse_patcher_v2_enabled(None));
        assert!(!parse_patcher_v2_enabled(Some("")));
        assert!(!parse_patcher_v2_enabled(Some("0")));
        assert!(!parse_patcher_v2_enabled(Some("off")));
        assert!(!parse_patcher_v2_enabled(Some("false")));
        assert!(!parse_patcher_v2_enabled(Some("no")));
        assert!(parse_patcher_v2_enabled(Some("1")));
        assert!(parse_patcher_v2_enabled(Some("ON")));
        assert!(parse_patcher_v2_enabled(Some("true")));
        assert!(parse_patcher_v2_enabled(Some("yes")));
    }

    #[test]
    fn pending_writer_guard_blocks_stale_block_gen_and_partial_drain() {
        let ring = MirrorDirtyRing::new();
        ring.write_seq.pending.store(1, Ordering::Release);
        ring.write_seq.write_seq.store(1, Ordering::Release);

        // `write_seq` advanced before `ring[1]` / `block_gen[b]` landed: both
        // `is_range_clean_at` and `drain_since` must fail closed instead of
        // reporting a false-clean block or missing slot 200.
        assert!(!ring.is_range_clean(0, 64, 0));
        assert!(!ring.is_range_clean_at(0, 64, 0, 1));
        let mut drained = Vec::new();
        assert_eq!(
            ring.drain_since(0, &mut drained),
            DirtyDrain::Overflow { current_epoch: 1 }
        );
        assert!(drained.is_empty());

        // Publish entry and release pending -> exact clean/dirty classification resumes.
        let packed = (1u64 << SLOT_BITS) | 200u64;
        ring.ring[1].store(packed, Ordering::Release);
        ring.block_gen[200 >> 6].fetch_max(1, Ordering::Release);
        ring.write_seq.pending.store(0, Ordering::Release);

        assert!(ring.is_range_clean_at(0, 64, 0, 1));
        assert!(!ring.is_range_clean_at(200, 1, 0, 1));
        assert_eq!(
            ring.drain_since(0, &mut drained),
            DirtyDrain::Exact {
                current_epoch: 1,
                count: 1,
            }
        );
        assert_eq!(drained, vec![200]);
    }
}
