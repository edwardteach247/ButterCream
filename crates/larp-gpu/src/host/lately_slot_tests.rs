use super::{HELD_LATELY, USES_LATELY, intern_pipe_name, lately_slot, lately_slot_for, resolve_pipe_names};
use std::collections::HashSet;

#[test]
fn aligned_512b_pointers_spread_across_lately_slots() {
    let base = 0x2000_0000_0000usize;
    let slots: HashSet<usize> = (0..HELD_LATELY).map(|i| lately_slot(base + i * 512)).collect();
    // Multiplicative mixing spreads 512-byte mimalloc-aligned pointers across all slots
    // instead of collapsing to slot 0 as `(ptr >> 6) % 8` did.
    assert!(slots.len() >= HELD_LATELY / 2, "expected broad slot spread, got {} distinct slots", slots.len());
    let use_slots: HashSet<usize> = (0..USES_LATELY).map(|i| lately_slot_for::<USES_LATELY>(base + i * 512)).collect();
    assert!(use_slots.len() >= USES_LATELY / 2, "expected broad uses slot spread, got {} distinct slots", use_slots.len());
    assert!(use_slots.iter().all(|&s| s < USES_LATELY));
}

#[test]
fn pipe_name_interner_dedups_and_resolves() {
    let a = intern_pipe_name("vs+ps-test-a");
    let b = intern_pipe_name("vs+ps-test-a");
    let c = intern_pipe_name("[layer-test]");
    assert_ne!(a, 0);
    assert_eq!(a, b);
    assert_ne!(a, c);
    let names = resolve_pipe_names(&[a, b, c, 0]);
    assert_eq!(names.len(), 2);
    assert!(names.contains("vs+ps-test-a"));
    assert!(names.contains("[layer-test]"));
}

#[test]
fn meet_orders_cross_queue_rt_writes_without_serializing_non_rt_work() {
    use super::{Touch, meet};
    let none = Touch::default();
    let read = Touch { rt_read: 1, ..Touch::default() };
    let write = Touch { rt_write: 1, ..Touch::default() };
    let both = Touch { rt_read: 1, rt_write: 1, ..Touch::default() };

    assert!(meet(&write, &read).order);
    assert!(meet(&read, &write).order);
    assert!(meet(&write, &write).order);
    assert!(meet(&both, &read).order);
    assert!(meet(&read, &both).order);

    assert!(!meet(&read, &read).order);
    assert!(!meet(&write, &none).order);
    assert!(!meet(&none, &write).order);
    assert!(!meet(&read, &none).order);
    assert!(!meet(&none, &none).order);
}

#[test]
fn meet_above_respects_per_group_watermarks_without_false_negatives() {
    use super::{TexUse, Touch, coalesce_grouped_ranges};

    // Flight `other` has 5 group marks [101, 102, 103, 104, 105] and final fence 105:
    // - Group 0 (mark 101): writes texture `TEX_A`
    // - Group 2 (mark 103): writes texture `TEX_B`, reads `TEX_C`
    // - Group 4 (fence 105): unrelated draw on `TEX_D`, plus bracket on `TEX_BRACKET`
    let marks = [101u64, 102, 103, 104];
    let fence = 105u64;
    const TEX_A: usize = 0x1000;
    const TEX_B: usize = 0x2000;
    const TEX_C: usize = 0x3000;
    const TEX_D: usize = 0x4000;
    const TEX_BRACKET: usize = 0x5000;

    let mut other = Touch::default();
    other.textures.insert(TEX_A, TexUse { write: 1, read: 0, bracket: 0 }); // group 0 -> 101
    other.textures.insert(TEX_B, TexUse { write: 3, read: 0, bracket: 0 }); // group 2 -> 103
    other.textures.insert(TEX_C, TexUse { write: 0, read: 3, bracket: 0 }); // group 2 -> 103
    other.textures.insert(TEX_D, TexUse { write: 5, read: 0, bracket: 0 }); // group 4 -> 105 (fallback)
    other.textures.insert(TEX_BRACKET, TexUse { write: 0, read: 0, bracket: u64::MAX }); // end -> 105
    other.resolve_marks(&marks, fence);

    // (a) Group-0 write (mark=101) with Group-5 draw (fence=105) and floor=101 -> None (no escalation to 105!).
    let mut reader_a = Touch::default();
    reader_a.textures.insert(TEX_A, TexUse { write: 0, read: 1, bracket: 0 });
    assert_eq!(reader_a.meet_above(&other, 101), None);
    assert_eq!(reader_a.meet_above(&other, 100), Some(101));

    // (b) Group-2 write (mark=103) with floor=101 -> Some(103) (NOT 105!).
    let mut reader_b = Touch::default();
    reader_b.textures.insert(TEX_B, TexUse { write: 0, read: 1, bracket: 0 });
    assert_eq!(reader_b.meet_above(&other, 101), Some(103));
    assert_eq!(reader_b.meet_above(&other, 103), None);

    // (c) Zero false negatives across every texture conflict kind:
    // write-write on TEX_B
    let mut writer_b = Touch::default();
    writer_b.textures.insert(TEX_B, TexUse { write: 1, read: 0, bracket: 0 });
    assert_eq!(writer_b.meet_above(&other, 101), Some(103));
    assert_eq!(writer_b.meet_above(&other, 103), None);

    // write-read (WAR) on TEX_C (other read at 103, self writes)
    let mut writer_c = Touch::default();
    writer_c.textures.insert(TEX_C, TexUse { write: 1, read: 0, bracket: 0 });
    assert_eq!(writer_c.meet_above(&other, 101), Some(103));
    assert_eq!(writer_c.meet_above(&other, 103), None);

    // read-read on TEX_C -> no conflict even at floor=0
    let mut reader_c = Touch::default();
    reader_c.textures.insert(TEX_C, TexUse { write: 0, read: 1, bracket: 0 });
    assert_eq!(reader_c.meet_above(&other, 0), None);

    // read-bracket & write-bracket on TEX_BRACKET -> end fence 105
    let mut reader_br = Touch::default();
    reader_br.textures.insert(TEX_BRACKET, TexUse { write: 0, read: 1, bracket: 0 });
    assert_eq!(reader_br.meet_above(&other, 104), Some(105));
    assert_eq!(reader_br.meet_above(&other, 105), None);

    // bracket-read on TEX_C (self brackets, other reads at 103)
    let mut bracket_c = Touch::default();
    bracket_c.textures.insert(TEX_C, TexUse { write: 0, read: 0, bracket: u64::MAX });
    assert_eq!(bracket_c.meet_above(&other, 101), Some(103));
    assert_eq!(bracket_c.meet_above(&other, 103), None);

    // RT read/write per-group watermarks
    let mut rt_other = Touch { rt_read: 2, rt_write: 1, ..Touch::default() }; // read@102, write@101
    rt_other.resolve_marks(&marks, fence);
    let rt_reader = Touch { rt_read: 1, ..Touch::default() };
    let rt_writer = Touch { rt_write: 1, ..Touch::default() };
    assert_eq!(rt_reader.meet_above(&rt_other, 100), Some(101)); // read vs write@101
    assert_eq!(rt_reader.meet_above(&rt_other, 101), None);      // read vs read@102 = no conflict
    assert_eq!(rt_writer.meet_above(&rt_other, 101), Some(102)); // write vs read@102 (WAR!)
    assert_eq!(rt_writer.meet_above(&rt_other, 102), None);

    // Buffer range overlap per-group watermarks (overlapping & disjoint)
    const BUF: usize = 0x9000;
    let mut buf_other = Touch::default();
    let mut w_ranges = vec![(0, 64, 1), (64, 128, 3)]; // [0,64) @ group 0 (101), [64,128) @ group 2 (103)
    coalesce_grouped_ranges(&mut w_ranges);
    buf_other.writes.insert(BUF, w_ranges);
    buf_other.reads.insert(BUF, vec![(256, 512, 2)]); // [256,512) read @ group 1 (102)
    buf_other.steps.insert(BUF, vec![(512, 640, 4)]); // [512,640) step @ group 3 (104)
    buf_other.resolve_marks(&marks, fence);

    let mut buf_read_lo = Touch::default();
    buf_read_lo.reads.insert(BUF, vec![(0, 64, 1)]);
    assert_eq!(buf_read_lo.meet_above(&buf_other, 100), Some(101));
    assert_eq!(buf_read_lo.meet_above(&buf_other, 101), None); // no bleed from [64,128) @ 103!

    let mut buf_read_hi = Touch::default();
    buf_read_hi.reads.insert(BUF, vec![(60, 80, 1)]); // overlaps both 101 and 103 -> max = 103
    assert_eq!(buf_read_hi.meet_above(&buf_other, 101), Some(103));
    assert_eq!(buf_read_hi.meet_above(&buf_other, 103), None);

    let mut buf_write_war = Touch::default();
    buf_write_war.writes.insert(BUF, vec![(300, 320, 1)]); // WAR vs other.reads @ 102
    assert_eq!(buf_write_war.meet_above(&buf_other, 101), Some(102));
    assert_eq!(buf_write_war.meet_above(&buf_other, 102), None);

    let mut buf_write_step = Touch::default();
    buf_write_step.writes.insert(BUF, vec![(600, 620, 1)]); // WAR vs other.steps @ 104
    assert_eq!(buf_write_step.meet_above(&buf_other, 101), Some(104));
    assert_eq!(buf_write_step.meet_above(&buf_other, 104), None);

    let mut buf_disjoint = Touch::default();
    buf_disjoint.writes.insert(BUF, vec![(1024, 2048, 1)]);
    assert_eq!(buf_disjoint.meet_above(&buf_other, 0), None);

    // Global two-compares (`card` vs `card`) always orders to `end_fence` (105).
    let mut card_other = Touch::default();
    card_other.card.insert(0xAAAA);
    card_other.resolve_marks(&marks, fence);
    let mut card_self = Touch::default();
    card_self.card.insert(0xBBBB);
    assert_eq!(card_self.meet_above(&card_other, 104), Some(105));
    assert_eq!(card_self.meet_above(&card_other, 105), None);
}

#[test]
fn twin_copy_indices_clamps_ranges_and_rejects_out_of_bounds() {
    use super::twin_copy_indices;
    assert_eq!(twin_copy_indices([1, 2, 1, 2, 0, 1], 4, 3), [5, 6, 9, 10]);
    assert_eq!(twin_copy_indices([1, u32::MAX, 0, 1, 0, 1], 4, 3), [1, 2, 3]);
    assert_eq!(twin_copy_indices([0, 1, 1, u32::MAX, 0, 1], 4, 3), [4, 8]);
    assert_eq!(twin_copy_indices([3, u32::MAX, 2, u32::MAX, 0, 1], 4, 3), [11]);
    assert_eq!(twin_copy_indices([11, 0, 0, 0, 0, 0], 4, 3), [11]);
    assert!(twin_copy_indices([12, 0, 0, 0, 0, 0], 4, 3).is_empty());
    assert_eq!(twin_copy_indices([u32::MAX, 0, 0, 0, 0, 0], 2, 2), [0, 1, 2, 3]);
    assert!(twin_copy_indices([4, 1, 0, 1, 0, 1], 4, 3).is_empty());
    assert!(twin_copy_indices([0, 1, 3, 1, 0, 1], 4, 3).is_empty());
    assert!(twin_copy_indices([0, 1, 0, 0, 0, 1], 4, 3).is_empty());
    assert!(twin_copy_indices([0, 1, 0, 1, 0, 1], u32::MAX, u32::MAX).is_empty());
}

#[test]
fn uses_read_lately_separates_all_four_class_tags() {
    use super::{
        USES_LATELY, lately_evict_any, lately_has, lately_has_any, lately_has_write, lately_put,
        lately_slot_for, uses_write_tag,
    };
    let cache: [std::sync::atomic::AtomicUsize; USES_LATELY] =
        [const { std::sync::atomic::AtomicUsize::new(0) }; USES_LATELY];
    let key = 0x0000_7FF0_1234_5680usize;
    let slot = lately_slot_for::<USES_LATELY>(key);
    assert_eq!(uses_write_tag(0x8), Some(1));
    assert_eq!(uses_write_tag(0x4), Some(2));
    assert_eq!(uses_write_tag(0x10), Some(3));
    assert_eq!(uses_write_tag(0x40), None);
    // READ (tag 0)
    lately_put(&cache, slot, key);
    assert!(lately_has(&cache, slot, key));
    assert!(lately_has_any(&cache, slot, key));
    assert!(!lately_has_write(&cache, slot, key));
    // Transition to RENDER_TARGET (tag 2)
    lately_evict_any(&cache, slot, key);
    lately_put(&cache, slot, key | 2);
    assert!(!lately_has(&cache, slot, key));
    assert!(!lately_has(&cache, slot, key | 1));
    assert!(lately_has(&cache, slot, key | 2));
    assert!(!lately_has(&cache, slot, key | 3));
    assert!(lately_has_any(&cache, slot, key));
    assert!(lately_has_write(&cache, slot, key));
    // Transition to DEPTH_WRITE (tag 3)
    lately_evict_any(&cache, slot, key);
    lately_put(&cache, slot, key | 3);
    assert!(lately_has(&cache, slot, key | 3));
    assert!(lately_has_write(&cache, slot, key));
    // Evict all
    lately_evict_any(&cache, slot, key);
    assert!(!lately_has_any(&cache, slot, key));
    assert!(!lately_has_write(&cache, slot, key));
}

#[test]
fn hostlist_record_cache_shrinks_pools_wraps_and_is_send_sync() {
    use std::sync::atomic::Ordering;
    use super::{
        COPIES_HELD_LATELY, FastMutex, HostList, RecordCache, RecordCachePool, RecordCacheSlot,
        TLS_RECORD_CACHE, held_lately_slot, lately_has, lately_put, lately_tag, return_record_cache,
        take_record_cache,
    };
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<HostList>();
    assert_send_sync::<RecordCache>();
    assert_send_sync::<RecordCacheSlot>();

    let hl_size = std::mem::size_of::<HostList>();
    let rc_size = std::mem::size_of::<RecordCache>();
    eprintln!("AFTER_HOSTLIST_SIZE={hl_size} RECORD_CACHE_SIZE={rc_size}");
    // Baseline `HostList` was 19,696 B with ~16.6 KiB of inline recording caches.
    assert!(hl_size <= 4096, "HostList should be compact without inline RecordCache, got {hl_size}");
    assert!(rc_size >= 16_384 + 256 + 384, "RecordCache should hold all moved arrays, got {rc_size}");
    assert_eq!(std::mem::offset_of!(RecordCache, held_lately) % 64, 0);
    let spread: std::collections::HashSet<usize> = (0..64)
        .map(|i| held_lately_slot(0x0000_7FF0_0000_0000usize + i * 64) & !3)
        .collect();
    assert!(spread.len() > 32, "held_lately_slot should spread across {COPIES_HELD_LATELY} slots");
    assert!(spread.iter().any(|&s| s >= 512), "held_lately_slot should address upper half of {COPIES_HELD_LATELY}");

    // Clear any leftover TLS slab so reuse pointer check is deterministic.
    let _ = TLS_RECORD_CACHE.with(std::cell::Cell::take);

    // Idle/closed slot never allocates a cache.
    let slot = RecordCacheSlot::new(false);
    assert!(!slot.is_recording());
    assert!(!slot.is_attached());
    assert!(slot.get().is_none());
    assert!(!slot.is_attached());

    // Opening is lazy until first lookup.
    slot.begin_recording();
    assert!(slot.is_recording());
    assert!(!slot.is_attached());
    assert!(slot.peek().is_none());
    let (ptr1, gen1) = {
        let c = slot.get().expect("recording slot acquires cache");
        assert!(slot.is_attached());
        let g = c.epoch();
        assert_ne!(g, 0);
        let k = 0x0000_7FF0_0000_1230usize;
        let t = lately_tag(k, g).unwrap();
        lately_put(&c.held_lately, held_lately_slot(k), t);
        c.pipe_count.store(5, Ordering::Relaxed);
        c.written_ranges_len.store(3, Ordering::Relaxed);
        (std::ptr::from_ref(c) as usize, g)
    };

    // Releasing (close / clear / release_owned) returns the cache and detaches it.
    slot.release();
    assert!(!slot.is_attached());
    assert!(!slot.is_recording());
    assert!(slot.get().is_none());

    // Re-opening reuses the exact pooled slab with bumped generation and reset counts.
    slot.begin_recording();
    {
        let c2 = slot.get().expect("reused cache");
        assert_eq!(std::ptr::from_ref(c2) as usize, ptr1);
        assert_eq!(c2.epoch(), gen1.wrapping_add(1).max(1));
        assert_eq!(c2.pipe_count.load(Ordering::Relaxed), 0);
        assert_eq!(c2.written_ranges_len.load(Ordering::Relaxed), 0);
        let k = 0x0000_7FF0_0000_1230usize;
        let t2 = lately_tag(k, c2.epoch()).unwrap();
        assert!(!lately_has(&c2.held_lately, held_lately_slot(k), t2));
    }

    // Dropping an attached slot also returns its cache to the pool.
    let drop_ptr = {
        let temp = RecordCacheSlot::new(true);
        let c = temp.get().expect("second concurrent cache");
        std::ptr::from_ref(c) as usize
    };
    let popped = take_record_cache();
    assert_eq!(std::ptr::from_ref(popped.as_ref()) as usize, drop_ptr);
    return_record_cache(popped);
    drop(slot);

    // Generation wrap (`u16::MAX -> 0 -> 1`) zeroes all four `*_lately` arrays.
    let mut wrap_cache = RecordCache::new_boxed();
    *wrap_cache.lately_gen.get_mut() = u16::MAX;
    wrap_cache.held_lately[0].store(usize::MAX, Ordering::Relaxed);
    wrap_cache.held_lately[COPIES_HELD_LATELY - 1].store(usize::MAX, Ordering::Relaxed);
    wrap_cache.kept_lately[1].store(usize::MAX, Ordering::Relaxed);
    wrap_cache.textures_lately[2].store(usize::MAX, Ordering::Relaxed);
    wrap_cache.uses_read_lately[3].store(usize::MAX, Ordering::Relaxed);
    wrap_cache.written_ranges_len.store(4, Ordering::Relaxed);
    wrap_cache.pipe_count.store(9, Ordering::Relaxed);
    wrap_cache.reset_for_reuse();
    assert_eq!(wrap_cache.epoch(), 1);
    assert_eq!(wrap_cache.held_lately[0].load(Ordering::Relaxed), 0);
    assert_eq!(wrap_cache.held_lately[COPIES_HELD_LATELY - 1].load(Ordering::Relaxed), 0);
    assert_eq!(wrap_cache.kept_lately[1].load(Ordering::Relaxed), 0);
    assert_eq!(wrap_cache.textures_lately[2].load(Ordering::Relaxed), 0);
    assert_eq!(wrap_cache.uses_read_lately[3].load(Ordering::Relaxed), 0);
    assert_eq!(wrap_cache.written_ranges_len.load(Ordering::Relaxed), 0);
    assert_eq!(wrap_cache.pipe_count.load(Ordering::Relaxed), 0);

    // Bounded global pool respects `cap` and returns caches LIFO.
    let mut pool = RecordCachePool::new(2);
    assert_eq!(pool.len(), 0);
    pool.give(RecordCache::new_boxed());
    pool.give(RecordCache::new_boxed());
    pool.give(RecordCache::new_boxed());
    assert_eq!(pool.len(), 2);
    assert!(pool.take().is_some());
    assert!(pool.take().is_some());
    assert!(pool.take().is_none());

    // `FastMutex::new` initializes unlocked and supports `lock` and `get_mut`.
    let mut fm = FastMutex::new([Some(1u32), None, None]);
    {
        let mut g = fm.lock();
        assert_eq!(*g, [Some(1), None, None]);
        g[2] = Some(7);
    }
    assert_eq!(fm.get_mut()[2].take(), Some(7));
    assert_eq!(*fm.lock(), [Some(1), None, None]);
}

#[test]
fn deduplicates_upload_buffers_and_counts_unique_bytes_once() {
    use super::dedup_buffers_by_key;
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Buf {
        ptr: usize,
        bytes: usize,
    }
    let a = Buf { ptr: 0x1000, bytes: 32 << 20 };
    let b = Buf { ptr: 0x2000, bytes: 12 << 20 };
    let c = Buf { ptr: 0x3000, bytes: 32 << 20 };
    let (unique, total) = dedup_buffers_by_key([a, a, b, a, c, b], |x| x.ptr, |x| x.bytes);
    assert_eq!(unique, vec![a, b, c]);
    assert_eq!(total, (32 + 12 + 32) << 20);
    let (empty, zero) = dedup_buffers_by_key(Vec::<Buf>::new(), |x| x.ptr, |x| x.bytes);
    assert!(empty.is_empty());
    assert_eq!(zero, 0);
}
