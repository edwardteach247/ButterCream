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

#[cfg(test)]
use std::collections::HashSet;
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

/// Number of low bits in [`AlignedEpoch::state`] holding the in-flight writer count.
const PENDING_BITS: u32 = 16;
const PENDING_MASK: u64 = 0xFFFF;
/// Value added to [`AlignedEpoch::state`] to advance the packed epoch by 1.
const EPOCH_ONE: u64 = 1u64 << PENDING_BITS;
const EPOCH_BITS: u32 = 64 - PENDING_BITS;
const EPOCH_MASK: u64 = (1u64 << EPOCH_BITS) - 1;

/// Width and mask of the epoch tag stored in the upper bits of each ring entry.
const TAG_BITS: u32 = 64 - SLOT_BITS;
const TAG_MASK: u64 = (1u64 << TAG_BITS) - 1;

const _: () = {
    assert!(PENDING_MASK == (1u64 << PENDING_BITS) - 1);
    assert!(EPOCH_ONE == 1u64 << PENDING_BITS);
    // Packed 48-bit epoch must cover the 40-bit ring entry tag so
    // `(epoch << SLOT_BITS) >> SLOT_BITS == epoch & TAG_MASK`.
    assert!(EPOCH_BITS >= TAG_BITS);
};

/// Result of draining mutated slots from [`MirrorDirtyRing::drain_since`].
#[cfg(test)]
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
    /// Packed `(write_seq << PENDING_BITS) | (pending & PENDING_MASK)`:
    /// - bits `16..64`: monotonic 48-bit mutation epoch (`0` = untouched).
    /// - bits `0..16`: number of writers that incremented `write_seq` and have
    ///   not yet finished publishing both `ring[epoch]` and `block_gen[bucket]`.
    state: AtomicU64,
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

#[inline]
fn update_block_gen_monotonic(slot: &AtomicU64, epoch: u64) {
    // Fast relaxed read avoids issuing a `lock cmpxchg` when a newer concurrent
    // writer already stamped this 64-slot block (or on 48-bit wrap to `epoch == 0`).
    if slot.load(Ordering::Relaxed) < epoch {
        slot.fetch_max(epoch, Ordering::Relaxed);
    }
}

impl MirrorDirtyRing {
    pub(crate) fn new() -> Self {
        Self {
            write_seq: AlignedEpoch {
                state: AtomicU64::new(0),
            },
            ring: (0..RING_LEN).map(|_| AtomicU64::new(0)).collect(),
            block_gen: (0..BLOCK_BUCKETS).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// Current monotonic heap mutation epoch.
    #[inline(always)]
    pub(crate) fn epoch(&self) -> u64 {
        self.write_seq.state.load(Ordering::Acquire) >> PENDING_BITS
    }

    /// Records a write/invalidation of virtual title descriptor slot `slot`.
    /// Completely lock-free: packs `write_seq` and `pending` into one
    /// `AtomicU64` (`state.fetch_add` `AcqRel`, guarded `block_gen.fetch_max`,
    /// `state.fetch_sub` `Release`) so concurrent `is_range_clean*` and
    /// `drain_since` readers never observe a torn `(epoch, pending)` pair or
    /// stale `block_gen[bucket]`.
    ///
    /// Note: `write_seq` MUST advance on every `record_dirty` call even if
    /// `block_gen[bucket] >= current_epoch`, because wait-free readers snapshot
    /// `epoch()` without writing and fast-path `saved_epoch == now_mirror_epoch`
    /// (`draw.rs`, `host.rs::fast_fed_buf_mirror`).
    #[inline]
    pub(crate) fn record_dirty(&self, slot: u32) {
        let prev = self.write_seq.state.fetch_add(EPOCH_ONE | 1, Ordering::AcqRel);
        debug_assert!(
            (prev & PENDING_MASK) < PENDING_MASK,
            "MirrorDirtyRing pending writer count overflow"
        );
        let epoch = (prev >> PENDING_BITS).wrapping_add(1) & EPOCH_MASK;
        let packed = (epoch << SLOT_BITS) | (u64::from(slot) & SLOT_MASK);
        // Published together with `block_gen[bucket]` by `state.fetch_sub(1, Release)`.
        self.ring[(epoch as usize) & RING_MASK].store(packed, Ordering::Relaxed);
        let bucket = ((slot as usize) >> 6) & BLOCK_MASK;
        // Monotonic max ensures concurrent writers in the same 64-slot block
        // never regress `block_gen[bucket]` below a newer generation.
        update_block_gen_monotonic(&self.block_gen[bucket], epoch);
        self.write_seq.state.fetch_sub(1, Ordering::Release);
    }

    /// O(1) 1-load check: returns `true` iff zero slots anywhere in this heap
    /// have been mutated since `since_epoch`.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn is_heap_unchanged(&self, since_epoch: u64) -> bool {
        self.epoch() == since_epoch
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
        let state = self.write_seq.state.load(Ordering::Acquire);
        self.is_range_clean_inner(base_slot, count, since_epoch, state >> PENDING_BITS, state)
    }

    /// Same as [`Self::is_range_clean`], reusing a caller-captured `Acquire`
    /// `now` epoch so hot loops (`draw.rs::stage_lists`) avoid repeating
    /// `write_seq.load(Acquire)` for every descriptor table when unchanged.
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
        let state = self.write_seq.state.load(Ordering::Acquire);
        self.is_range_clean_inner(base_slot, count, since_epoch, now, state)
    }

    #[inline]
    fn is_range_clean_inner(
        &self,
        base_slot: u32,
        count: u32,
        since_epoch: u64,
        now: u64,
        state: u64,
    ) -> bool {
        if now == since_epoch {
            return true;
        }
        if now < since_epoch {
            return false;
        }
        // Wait-free happens-before guard: checked on the same `Acquire` load of
        // `state` (closes the torn `(epoch, pending)` load window). Fail closed if
        // any writer is in flight or if the 48-bit epoch wrapped below `now`.
        if (state & PENDING_MASK) != 0 || (state >> PENDING_BITS) < now {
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
            if (entry >> SLOT_BITS) != (g & TAG_MASK) {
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
    #[cfg(test)]
    pub(crate) fn drain_since(&self, since_epoch: u64, out: &mut Vec<u32>) -> DirtyDrain {
        let state = self.write_seq.state.load(Ordering::Acquire);
        let now = state >> PENDING_BITS;
        if now == since_epoch {
            return DirtyDrain::Unchanged;
        }
        if now < since_epoch
            || now.wrapping_sub(since_epoch) > RING_LEN as u64
            || (state & PENDING_MASK) != 0
        {
            return DirtyDrain::Overflow { current_epoch: now };
        }
        let start_len = out.len();
        for g in (since_epoch + 1)..=now {
            let entry = self.ring[(g as usize) & RING_MASK].load(Ordering::Acquire);
            if (entry >> SLOT_BITS) != (g & TAG_MASK) {
                out.truncate(start_len);
                return DirtyDrain::Overflow { current_epoch: now };
            }
            out.push((entry & SLOT_MASK) as u32);
        }
        // Re-verify no wrap clobbered our earliest read entry while draining.
        let after = self.write_seq.state.load(Ordering::Acquire) >> PENDING_BITS;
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
    #[cfg(test)]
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
        // Record a sentinel slot strictly after `base_epoch` so concurrent
        // readers can assert it is never falsely classified clean.
        let sentinel_slot = 70_000u32;
        ring.record_dirty(sentinel_slot);

        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        std::thread::scope(|scope| {
            let reader_ring = Arc::clone(&ring);
            let reader_done = Arc::clone(&done);
            let reader = scope.spawn(move || {
                let mut buf = Vec::new();
                while !reader_done.load(Ordering::Acquire) {
                    let snap = reader_ring.epoch();
                    if snap > base_epoch {
                        assert!(!reader_ring.is_slot_clean(sentinel_slot, base_epoch));
                        assert!(!reader_ring.is_range_clean_at(sentinel_slot, 1, base_epoch, snap));
                    }
                    buf.clear();
                    if let DirtyDrain::Exact { count, current_epoch } =
                        reader_ring.drain_since(base_epoch, &mut buf)
                    {
                        assert!(current_epoch > base_epoch);
                        assert_eq!(count, buf.len());
                        assert_eq!(buf[0], sentinel_slot);
                    }
                }
            });
            let writers: Vec<_> = (0..threads)
                .map(|t| {
                    let r = Arc::clone(&ring);
                    scope.spawn(move || {
                        let start = (t as u32) * 1024;
                        for k in 0..per_thread {
                            r.record_dirty(start + k);
                        }
                    })
                })
                .collect();
            for w in writers {
                w.join().unwrap();
            }
            done.store(true, Ordering::Release);
            reader.join().unwrap();
        });

        let expected = 1 + (threads as u64) * u64::from(per_thread);
        assert_eq!(
            ring.write_seq.state.load(Ordering::Acquire),
            expected << PENDING_BITS
        );
        assert_eq!(ring.epoch(), expected);
        let mut out = Vec::new();
        assert_eq!(
            ring.drain_since(base_epoch, &mut out),
            DirtyDrain::Exact {
                current_epoch: expected,
                count: expected as usize,
            }
        );
        assert_eq!(out[0], sentinel_slot);
        out.sort_unstable();
        assert!(out.binary_search(&sentinel_slot).is_ok());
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
    fn pending_writer_guard_blocks_stale_block_gen_and_partial_drain() {
        let ring = MirrorDirtyRing::new();
        ring.write_seq
            .state
            .store((1u64 << PENDING_BITS) | 1, Ordering::Release);

        // `state` advanced epoch to 1 with `pending == 1` before `ring[1]` /
        // `block_gen[b]` landed: `is_range_clean`, `is_range_clean_at`, and
        // `drain_since` must fail closed instead of reporting a false-clean block
        // or missing slot 200.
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
        ring.write_seq
            .state
            .store(1u64 << PENDING_BITS, Ordering::Release);

        assert!(ring.is_range_clean_at(0, 64, 0, 1));
        assert!(!ring.is_range_clean_at(200, 1, 0, 1));
        // Synthetic wrap where observed epoch is below caller `now` fails closed.
        assert!(!ring.is_range_clean_at(0, 64, 0, 2));
        assert_eq!(
            ring.drain_since(0, &mut drained),
            DirtyDrain::Exact {
                current_epoch: 1,
                count: 1,
            }
        );
        assert_eq!(drained, vec![200]);
    }

    #[test]
    fn packed_state_tag_boundary_epoch_wrap_and_max_pending_detection() {
        // 40-bit ring tag boundary: 48-bit epoch advances past `TAG_MASK` cleanly
        // while ring entry tag wraps modulo 2^40 to match `g & TAG_MASK`.
        let ring = MirrorDirtyRing::new();
        ring.write_seq
            .state
            .store(TAG_MASK << PENDING_BITS, Ordering::Release);
        let e0 = ring.epoch();
        assert_eq!(e0, TAG_MASK);
        ring.record_dirty(42);
        let e1 = ring.epoch();
        assert_eq!(e1, TAG_MASK + 1);
        assert_eq!(
            ring.write_seq.state.load(Ordering::Acquire),
            e1 << PENDING_BITS
        );
        assert!(ring.is_range_clean_at(0, 42, e0, e1));
        assert!(!ring.is_range_clean_at(42, 1, e0, e1));
        let mut drained = Vec::new();
        assert_eq!(
            ring.drain_since(e0, &mut drained),
            DirtyDrain::Exact {
                current_epoch: e1,
                count: 1,
            }
        );
        assert_eq!(drained, vec![42]);

        // 48-bit epoch wrap: wraps cleanly to 0 without leaving bit 48 in `block_gen`.
        let wrapped = MirrorDirtyRing::new();
        wrapped
            .write_seq
            .state
            .store(EPOCH_MASK << PENDING_BITS, Ordering::Release);
        let w0 = wrapped.epoch();
        assert_eq!(w0, EPOCH_MASK);
        wrapped.record_dirty(7);
        assert_eq!(wrapped.write_seq.state.load(Ordering::Acquire), 0);
        assert_eq!(wrapped.epoch(), 0);
        assert_eq!(wrapped.block_gen[0].load(Ordering::Acquire), 0);
        assert!(!wrapped.is_range_clean_at(1000, 64, w0, 0));
        drained.clear();
        assert_eq!(
            wrapped.drain_since(w0, &mut drained),
            DirtyDrain::Overflow { current_epoch: 0 }
        );

        // Max 16-bit nonzero `pending` count is detected on the same atomic load.
        wrapped
            .write_seq
            .state
            .store((2u64 << PENDING_BITS) | PENDING_MASK, Ordering::Release);
        assert_eq!(wrapped.epoch(), 2);
        assert!(!wrapped.is_range_clean(0, 64, 0));
        assert!(!wrapped.is_range_clean_at(0, 64, 0, 2));
        assert_eq!(
            wrapped.drain_since(0, &mut drained),
            DirtyDrain::Overflow { current_epoch: 2 }
        );
    }

    #[test]
    fn monotonic_block_gen_skips_stale_and_same_slot_writes_advance_epoch() {
        let bucket = AtomicU64::new(10);
        update_block_gen_monotonic(&bucket, 0);
        update_block_gen_monotonic(&bucket, 7);
        update_block_gen_monotonic(&bucket, 10);
        assert_eq!(bucket.load(Ordering::Acquire), 10);
        update_block_gen_monotonic(&bucket, 12);
        assert_eq!(bucket.load(Ordering::Acquire), 12);

        // Intervening snapshot between two writes to the same slot must still
        // see the second mutation across epochs (`saved_epoch == now` safety).
        let ring = MirrorDirtyRing::new();
        ring.record_dirty(200);
        let snap1 = ring.epoch();
        assert_eq!(snap1, 1);
        ring.record_dirty(200);
        let snap2 = ring.epoch();
        assert!(snap2 > snap1);
        assert!(!ring.is_range_clean_at(200, 1, snap1, snap2));
        assert!(ring.is_range_clean_at(0, 64, snap1, snap2));
    }
}
