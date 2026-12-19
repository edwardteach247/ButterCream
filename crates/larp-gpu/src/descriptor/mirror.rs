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

use std::sync::atomic::{AtomicU64, Ordering};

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
#[allow(dead_code)] // Consumed by draw.rs / GPU compute descriptor patcher in Wave D Round D2 (V5-D4).
pub(crate) enum DirtyDrain {
    /// Heap epoch did not advance since `since_epoch`.
    Unchanged,
    /// Exact dirty slots appended to `out`; `current_epoch` is the new cursor.
    Exact { current_epoch: u64, count: usize },
    /// Ring wrapped or encountered an in-flight write; caller must re-walk full range.
    Overflow { current_epoch: u64 },
}

#[repr(align(64))]
struct AlignedEpoch(AtomicU64);

/// Lock-free write-time dirty-slot generation ring owned by each shader-visible
/// [`super::host::HostHeap`].
pub(crate) struct MirrorDirtyRing {
    /// Monotonic mutation generation (`0` = untouched; advances by 1 per dirty slot).
    write_seq: AlignedEpoch,
    /// Ring of packed `(gen << 24) | (slot & SLOT_MASK)` entries.
    ring: Box<[AtomicU64]>,
    /// Folded 64-slot block generation table (`block = (slot >> 6) & BLOCK_MASK`).
    block_gen: Box<[AtomicU64]>,
}

impl MirrorDirtyRing {
    pub(crate) fn new() -> Self {
        Self {
            write_seq: AlignedEpoch(AtomicU64::new(0)),
            ring: (0..RING_LEN).map(|_| AtomicU64::new(0)).collect(),
            block_gen: (0..BLOCK_BUCKETS).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Current monotonic heap mutation epoch.
    #[inline(always)]
    #[allow(dead_code)] // Consumed by draw.rs in Wave D Round D2 (V5-D4).
    pub(crate) fn epoch(&self) -> u64 {
        self.write_seq.0.load(Ordering::Acquire)
    }

    /// Records a write/invalidation of virtual title descriptor slot `slot`.
    /// Completely lock-free: 1 `fetch_add` + 1 `Release` ring store + 1 monotonic
    /// `fetch_max` into the 64-slot block table.
    #[inline]
    pub(crate) fn record_dirty(&self, slot: u32) {
        let epoch = self.write_seq.0.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        let packed = (epoch << SLOT_BITS) | (u64::from(slot) & SLOT_MASK);
        self.ring[(epoch as usize) & RING_MASK].store(packed, Ordering::Release);
        let bucket = ((slot as usize) >> 6) & BLOCK_MASK;
        // Monotonic max ensures concurrent writers in the same 64-slot block
        // never regress `block_gen[bucket]` below a newer generation.
        self.block_gen[bucket].fetch_max(epoch, Ordering::Release);
    }

    /// O(1) 1-load check: returns `true` iff zero slots anywhere in this heap
    /// have been mutated since `since_epoch`.
    #[inline(always)]
    #[allow(dead_code)] // Consumed by draw.rs in Wave D Round D2 (V5-D4).
    pub(crate) fn is_heap_unchanged(&self, since_epoch: u64) -> bool {
        self.write_seq.0.load(Ordering::Acquire) == since_epoch
    }

    /// O(1) check whether a single title descriptor slot `slot` is guaranteed
    /// unmodified since `since_epoch`.
    #[inline]
    #[allow(dead_code)] // Consumed by draw.rs in Wave D Round D2 (V5-D4).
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
    #[allow(dead_code)] // Consumed by draw.rs in Wave D Round D2 (V5-D4).
    pub(crate) fn is_range_clean(&self, base_slot: u32, count: u32, since_epoch: u64) -> bool {
        if count == 0 {
            return true;
        }
        let now = self.write_seq.0.load(Ordering::Acquire);
        if now == since_epoch {
            return true;
        }
        if now < since_epoch {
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
    #[allow(dead_code)] // Consumed by draw.rs / GPU patcher in Wave D Round D2 (V5-D4).
    pub(crate) fn drain_since(&self, since_epoch: u64, out: &mut Vec<u32>) -> DirtyDrain {
        let now = self.write_seq.0.load(Ordering::Acquire);
        if now == since_epoch {
            return DirtyDrain::Unchanged;
        }
        if now < since_epoch || now.wrapping_sub(since_epoch) > RING_LEN as u64 {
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
        let after = self.write_seq.0.load(Ordering::Acquire);
        if after.wrapping_sub(since_epoch) > RING_LEN as u64 {
            out.truncate(start_len);
            return DirtyDrain::Overflow { current_epoch: after };
        }
        DirtyDrain::Exact {
            current_epoch: now,
            count: out.len() - start_len,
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
}
