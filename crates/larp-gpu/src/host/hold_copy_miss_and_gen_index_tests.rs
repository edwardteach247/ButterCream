use super::{
    GenIndexMap, GenKey, HoldCopyMissStats, MAP_KEEP_BYTES, Reuse, accumulate_hold_copy_miss,
};

#[derive(Clone, Copy, Debug)]
struct FixedHashKey {
    id: u32,
    hash: u64,
}

impl PartialEq for FixedHashKey {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for FixedHashKey {}

impl GenKey for FixedHashKey {
    fn gen_hash_u64(self) -> u64 {
        self.hash
    }
}

#[test]
fn gen_index_map_first_insert_repeat_wraparound_collisions_and_reuse() {
    let mut map = GenIndexMap::<FixedHashKey, u32>::default();

    // Slot 15 (`mask == 15` on initial 16-slot index): force probe wraparound 15 -> 0 -> 1 -> 2.
    let k_wrap0 = FixedHashKey { id: 1, hash: 15 };
    let k_wrap1_same_tag = FixedHashKey { id: 2, hash: 15 };
    let k_wrap2_diff_tag = FixedHashKey { id: 3, hash: (1u64 << 16) | 15 };
    let k_wrap3_same_slot = FixedHashKey { id: 4, hash: (2u64 << 16) | 15 };
    let k_missing = FixedHashKey { id: 999, hash: 15 };

    for (k, val) in [
        (k_wrap0, 10),
        (k_wrap1_same_tag, 20),
        (k_wrap2_diff_tag, 30),
        (k_wrap3_same_slot, 40),
    ] {
        let (slot_val, inserted) = map.get_or_insert_with(k, || val);
        assert!(inserted);
        assert_eq!(*slot_val, val);
        *slot_val += 1;

        let (repeat_val, inserted_again) = map.get_or_insert_with(k, || unreachable!());
        assert!(!inserted_again);
        assert_eq!(*repeat_val, val + 1);
        assert_eq!(map.get(&k), Some(&(val + 1)));
    }
    assert_eq!(map.index.len(), 16);
    assert_eq!(map.get(&k_missing), None);

    // Exceed 62.5% load across multiple resizes (16 -> 32 -> 64) with colliding chains.
    let mut all = vec![
        (k_wrap0, 11),
        (k_wrap1_same_tag, 21),
        (k_wrap2_diff_tag, 31),
        (k_wrap3_same_slot, 41),
    ];
    for i in 0..40u32 {
        let hash = match i % 4 {
            0 => 15,
            1 => 31,
            2 => 0,
            _ => (u64::from(i) << 16) | 15,
        };
        let k = FixedHashKey { id: 100 + i, hash };
        let v = 1_000 + i;
        let (inserted_val, inserted) = map.get_or_insert_with(k, || v);
        assert!(inserted);
        assert_eq!(*inserted_val, v);
        all.push((k, v));
    }
    assert!(map.index.len() >= 64);
    assert_eq!(map.len(), all.len());
    for (k, v) in &all {
        let (got, inserted) = map.get_or_insert_with(*k, || unreachable!());
        assert!(!inserted);
        assert_eq!(*got, *v);
        assert_eq!(map.get(k), Some(v));
    }
    assert_eq!(map.get(&k_missing), None);

    // Reuse below MAP_KEEP_BYTES retains capacity, bumps epoch, and hides prior keys.
    let retained_cap = map.index.capacity();
    map.reuse();
    assert!(map.is_empty());
    assert_eq!(map.index.capacity(), retained_cap);
    assert_eq!(map.epoch, 2);
    assert_eq!(map.get(&k_wrap0), None);

    // Epoch wrap via drain() zeroes stale index slots and restarts at epoch 1.
    let (v, inserted) = map.get_or_insert_with(k_wrap0, || 77);
    assert!(inserted);
    assert_eq!(*v, 77);
    map.epoch = u16::MAX;
    let drained: Vec<_> = map.drain().collect();
    assert_eq!(drained, vec![(k_wrap0, 77)]);
    assert_eq!(map.epoch, 1);
    assert!(map.index.iter().all(|&(meta, idx)| meta == 0 && idx == 0));
    assert_eq!(map.get(&k_wrap0), None);
    let (_, reinserted) = map.get_or_insert_with(k_wrap0, || 88);
    assert!(reinserted);
    assert_eq!(map.get(&k_wrap0), Some(&88));

    // Reuse above MAP_KEEP_BYTES drops oversized backing allocations.
    let mut big = GenIndexMap::<FixedHashKey, u32>::default();
    let entry_count = (MAP_KEEP_BYTES / std::mem::size_of::<(FixedHashKey, u32)>()) + 16;
    big.items.reserve(entry_count);
    big.get_or_insert_with(k_wrap0, || 5);
    big.reuse();
    assert!(big.is_empty());
    assert_eq!(big.index.len(), 0);
    assert_eq!(big.epoch, 1);
}

#[test]
fn hold_copy_miss_stage0_accounting_invariants() {
    let mut stats = HoldCopyMissStats::default();
    accumulate_hold_copy_miss(&mut stats, true, false);
    accumulate_hold_copy_miss(&mut stats, true, true);
    accumulate_hold_copy_miss(&mut stats, false, false);
    accumulate_hold_copy_miss(&mut stats, false, true);
    assert_eq!(
        stats,
        HoldCopyMissStats {
            total_misses: 4,
            first_holds: 2,
            conflict_evictions: 2,
            direct_holds: 1,
        }
    );
    assert_eq!(stats.first_holds + stats.conflict_evictions, stats.total_misses);
    assert!(stats.direct_holds <= stats.first_holds);
}

#[test]
fn over_budget_reclaim_backoff_progression_and_reset() {
    use crate::host::{over_budget_reclaim_interval_ms, over_budget_reclaim_step_streak};
    assert_eq!(over_budget_reclaim_interval_ms(0), 3_000);
    assert_eq!(over_budget_reclaim_interval_ms(1), 6_000);
    assert_eq!(over_budget_reclaim_interval_ms(2), 12_000);
    assert_eq!(over_budget_reclaim_interval_ms(3), 30_000);
    assert_eq!(over_budget_reclaim_interval_ms(4), 30_000);
    assert_eq!(over_budget_reclaim_interval_ms(u32::MAX), 30_000);

    let (s1, l1) = over_budget_reclaim_step_streak(0, true);
    assert_eq!((s1, l1), (1, true));
    let (s2, l2) = over_budget_reclaim_step_streak(s1, true);
    assert_eq!((s2, l2), (2, true));
    let (s3, l3) = over_budget_reclaim_step_streak(s2, true);
    assert_eq!((s3, l3), (3, true));
    let (s4, l4) = over_budget_reclaim_step_streak(s3, true);
    assert_eq!((s4, l4), (4, false));
    let (s5, l5) = over_budget_reclaim_step_streak(s4, true);
    assert_eq!((s5, l5), (5, false));

    let (reset, log_reset) = over_budget_reclaim_step_streak(s5, false);
    assert_eq!((reset, log_reset), (0, true));
    assert_eq!(over_budget_reclaim_interval_ms(reset), 3_000);
}

#[test]
fn over_budget_reclaim_backs_off_with_only_kept_small_floor_spare() {
    use crate::host::{over_budget_reclaim_interval_ms, over_budget_reclaim_step_streak};
    use crate::texheap::reclaimable_bytes_for_bucket;

    const MIB: u64 = 1024 * 1024;
    // Simulate 3 GB ultra_low_vram holding only the single protected 4 MiB small spare (floor=1).
    let spares_reclaimable_floor = reclaimable_bytes_for_bucket(4 * MIB, 1, true, 1);
    assert_eq!(spares_reclaimable_floor, 0);
    let mut streak = 0u32;
    let mut intervals = Vec::new();
    let mut info_flags = Vec::new();
    for _ in 0..4 {
        let nothing_reclaimable = spares_reclaimable_floor == 0;
        let (next, log_info) = over_budget_reclaim_step_streak(streak, nothing_reclaimable);
        streak = next;
        intervals.push(over_budget_reclaim_interval_ms(streak));
        info_flags.push(log_info);
    }
    assert_eq!(streak, 4);
    assert_eq!(intervals, vec![6_000, 12_000, 30_000, 30_000]);
    assert_eq!(info_flags, vec![true, true, true, false]);

    // An extra small spare (2x 4 MiB) or a regular spare (1x 8 MiB) resets backoff immediately.
    let spares_two_small = reclaimable_bytes_for_bucket(4 * MIB, 2, true, 1);
    assert_eq!(spares_two_small, 4 * MIB);
    assert_eq!(over_budget_reclaim_step_streak(streak, spares_two_small == 0), (0, true));
    let spares_one_reg = reclaimable_bytes_for_bucket(8 * MIB, 1, false, 1);
    assert_eq!(spares_one_reg, 8 * MIB);
    assert_eq!(over_budget_reclaim_step_streak(streak, spares_one_reg == 0), (0, true));

    // True OOM (floor=0) makes the single 4 MiB small spare reclaimable.
    let spares_oom = reclaimable_bytes_for_bucket(4 * MIB, 1, true, 0);
    assert_eq!(spares_oom, 4 * MIB);
    assert_eq!(over_budget_reclaim_step_streak(streak, spares_oom == 0), (0, true));
}
