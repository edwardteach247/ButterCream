use super::{Picked, Picks, should_skip_stale_taken_slot};

#[test]
fn skips_untouched_slot_overlapping_taken_without_registered_buffer() {
    assert!(should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || false));
    assert!(!should_skip_stale_taken_slot(true, (0x1000, 0x2000), || panic!("must not check taken"), || panic!("must not check reg")));
    assert!(!should_skip_stale_taken_slot(false, (0x1000, 0x2000), || true, || true));
    assert!(!should_skip_stale_taken_slot(false, (0x1000, 0x2000), || false, || panic!("must not check reg")));
}

#[test]
fn table_backed_placed_slot_defers_only_while_the_record_still_names_a_live_placed_buffer() {
    let watch = (0x3000, 0x4000);
    let mut picks = Picks::default();
    picks.replace(7, Some(Picked { copy: None, watch, window: false, entry: Some(4) }));
    assert!(picks.by_entry.get(&4).is_some_and(|e| e.contains(7)));
    assert!(picks.defer_taken(7, false, |_, _| true, |_, _| false, || true));
    assert!(!picks.defer_taken(7, false, |_, _| true, |_, _| false, || false));
    picks.replace(7, None);
    assert!(picks.by_entry.is_empty());
    assert!(picks.by_watch_small.is_empty());
    assert!(picks.by_watch_large.is_empty());
    assert!(picks.by_window.is_empty());
}

#[test]
fn adjacent_taken_change_names_window_slots_only() {
    use crate::descriptor::stage::Changes;
    let watch = (0x7f_ff00, 0x80_0100);
    let mut picks = Picks::default();
    picks.replace(7, Some(Picked { copy: None, watch, window: true, entry: None }));
    picks.replace(8, Some(Picked { copy: None, watch, window: false, entry: None }));
    let mut slots = Vec::new();
    let grid = crate::shadow::window_watch(watch);
    let adjacent = (grid.0, grid.0 + 1);
    assert!(adjacent.1 <= watch.0);
    picks.name_changed(&mut slots, Changes { ranges: vec![adjacent], taken: vec![] });
    assert!(slots.is_empty());
    picks.name_changed(&mut slots, Changes { ranges: vec![adjacent], taken: vec![adjacent] });
    assert_eq!(slots, [7]);
    picks.replace(7, None);
    slots.clear();
    picks.name_changed(&mut slots, Changes { ranges: vec![adjacent], taken: vec![adjacent] });
    assert!(slots.is_empty());
}

#[test]
fn heap_mirror_dispatch_plan_scales_workers_and_chunks() {
    use super::{HEAP_PASS_PAR_MIN_SLOTS, heap_mirror_dispatch_plan};
    assert_eq!(HEAP_PASS_PAR_MIN_SLOTS, 512);
    assert_eq!(heap_mirror_dispatch_plan(0, 7), (0, 128));
    assert_eq!(heap_mirror_dispatch_plan(205, 7), (0, 128));
    assert_eq!(heap_mirror_dispatch_plan(511, 7), (0, 128));
    assert_eq!(heap_mirror_dispatch_plan(2048, 0), (0, 128));
    // 512..2047 scales conservatively at 1 extra helper per 256 slots.
    assert_eq!(heap_mirror_dispatch_plan(512, 7), (1, 64));
    assert_eq!(heap_mirror_dispatch_plan(768, 7), (2, 64));
    assert_eq!(heap_mirror_dispatch_plan(1024, 7), (3, 64));
    assert_eq!(heap_mirror_dispatch_plan(1285, 7), (4, 64));
    // 2048+ fans out across all 7 helpers (8 threads total) with dynamic 64..=128 chunks.
    assert_eq!(heap_mirror_dispatch_plan(2048, 7), (7, 64));
    assert_eq!(heap_mirror_dispatch_plan(3759, 7), (7, 117));
    assert_eq!(heap_mirror_dispatch_plan(8192, 7), (7, 128));
}

#[test]
fn heap_mirror_bucketed_by_window_and_watch_dedup() {
    use crate::descriptor::stage::Changes;
    let mut picks = Picks::default();
    // Multiple slots sharing one 1 MiB loose window bucket + swap_remove stability.
    picks.replace(10, Some(Picked { copy: None, watch: (0x10_0100, 0x10_0200), window: true, entry: None }));
    picks.replace(11, Some(Picked { copy: None, watch: (0x10_0400, 0x10_0500), window: true, entry: None }));
    picks.replace(12, Some(Picked { copy: None, watch: (0x10_0800, 0x10_0900), window: true, entry: None }));
    assert_eq!(picks.by_window.len(), 1);
    // Remove middle slot -> swap_remove moves slot 12 into pos 1; removing slot 12 next must succeed cleanly.
    picks.replace(11, None);
    picks.replace(12, Some(Picked { copy: None, watch: (0x50_0100, 0x50_0200), window: true, entry: None }));
    assert_eq!(picks.by_window.len(), 2);
    let mut out = Vec::new();
    picks.name_changed(
        &mut out,
        Changes { ranges: vec![], taken: vec![(0x10_0000, 0x10_0010)] },
    );
    assert_eq!(out, [10]);
    out.clear();
    picks.name_changed(
        &mut out,
        Changes { ranges: vec![], taken: vec![(0x50_0000, 0x50_0010)] },
    );
    assert_eq!(out, [12]);
    picks.replace(10, None);
    picks.replace(12, None);
    assert!(picks.by_window.is_empty());
    assert!(picks.by_window_buckets.is_empty());
    assert!(picks.by_window_large.is_empty());
    assert_eq!((picks.window_min, picks.window_max), (0, 0));

    // Spatial window index: envelope skip, multi-bucket dedup, same-bucket swap_remove,
    // >4 MiB large window, and parity against linear scan over `by_window`.
    let b = super::SMALL_WATCH_MAX;
    let win_30 = crate::shadow::window_watch((b - 0x2000, b + 0x2000));
    let win_31 = crate::shadow::window_watch((b + 0x1000, b + 0x2000));
    let win_34 = crate::shadow::window_watch((b + b / 2, b + b / 2 + 0x1000));
    let win_32 = crate::shadow::window_watch((b * 4 + 0x1000, b * 6 + 0x1000));
    let win_33 = crate::shadow::window_watch((b * 10 + 0x100, b * 10 + 0x200));
    picks.replace(30, Some(Picked { copy: None, watch: (b - 0x2000, b + 0x2000), window: true, entry: None }));
    picks.replace(31, Some(Picked { copy: None, watch: (b + 0x1000, b + 0x2000), window: true, entry: None }));
    picks.replace(34, Some(Picked { copy: None, watch: (b + b / 2, b + b / 2 + 0x1000), window: true, entry: None }));
    picks.replace(32, Some(Picked { copy: None, watch: (b * 4 + 0x1000, b * 6 + 0x1000), window: true, entry: None }));
    picks.replace(33, Some(Picked { copy: None, watch: (b * 10 + 0x100, b * 10 + 0x200), window: true, entry: None }));
    let expected_keys = [win_30, win_31, win_34, win_32, win_33]
        .into_iter()
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(picks.by_window.len(), expected_keys.len());
    let expected_large = expected_keys
        .iter()
        .filter(|&&w| super::small_watch_buckets(w).is_none())
        .count();
    assert_eq!(picks.by_window_large.len(), expected_large);
    assert!(expected_large >= 1);
    // Outside envelope -> fast skip, empty output.
    out.clear();
    let (skip, hit, probe) = picks.extend_matching_windows(&[(0x1000, 0x2000)], &mut out);
    assert!(out.is_empty());
    assert_eq!((skip, hit, probe), (1, 0, 0));
    out.clear();
    let (skip, hit, probe) = picks.extend_matching_windows(&[(b * 20, b * 21)], &mut out);
    assert!(out.is_empty());
    assert_eq!((skip, hit, probe), (1, 0, 0));
    // Multi-bucket window hit from two disjoint taken ranges -> emitted once (deduped)!
    let mut linear = Vec::new();
    let q1 = vec![(b - 0x1000, b - 0x0800), (b + 0x0800, b + 0x1000)];
    for (&win, at) in &picks.by_window {
        if super::meets(&q1, win) {
            linear.extend_from_slice(at);
        }
    }
    linear.sort_unstable();
    out.clear();
    picks.name_changed(&mut out, Changes { ranges: vec![], taken: q1 });
    let mut got = out.clone();
    got.sort_unstable();
    assert_eq!(got, linear);
    assert_eq!(out.len(), linear.len());
    // Huge taken range triggering `else` branch (spanned_buckets > bucket count) + large window.
    out.clear();
    picks.name_changed(
        &mut out,
        Changes { ranges: vec![], taken: vec![(b - 0x1000, b * 20)] },
    );
    out.sort_unstable();
    assert_eq!(out, [30, 31, 32, 33, 34]);
    // Remove multi-bucket, same-bucket first key, and large window via swap_remove.
    picks.replace(30, None);
    picks.replace(31, None);
    picks.replace(32, None);
    assert_eq!(picks.by_window_large.len(), 0);
    out.clear();
    picks.name_changed(&mut out, Changes { ranges: vec![], taken: vec![(b + 0x0800, b * 11)] });
    out.sort_unstable();
    assert_eq!(out, [33, 34]);
    // Re-check boundary adjacency: taken ending exactly at window_min skips.
    out.clear();
    let (skip, hit, probe) = picks.extend_matching_windows(&[(0, picks.window_min)], &mut out);
    assert!(out.is_empty());
    assert_eq!((skip, hit, probe), (1, 0, 0));
    picks.replace(33, None);
    picks.replace(34, None);
    assert!(picks.by_window.is_empty());
    assert!(picks.by_window_buckets.is_empty());
    assert!(picks.by_window_large.is_empty());
    assert_eq!((picks.window_min, picks.window_max), (0, 0));

    // Cross-bucket watch dedup across both `spanned_buckets <= len` and `>` branches.
    let boundary = super::SMALL_WATCH_MAX;
    picks.replace(
        20,
        Some(Picked { copy: None, watch: (boundary - 0x2000, boundary + 0x2000), window: false, entry: None }),
    );
    // Spanning both buckets via one range (hits `else` branch since 16 spanned > 2 buckets):
    out.clear();
    picks.extend_matching_watches(&[(boundary - 0x1000, boundary + 16 * super::SMALL_WATCH_MAX)], &mut out);
    assert_eq!(out, [20]);
    // Two disjoint changes, one in each bucket, both overlapping slot 20 -> still emitted once!
    out.clear();
    picks.extend_matching_watches(
        &[(boundary - 0x1000, boundary - 0x0800), (boundary + 0x0800, boundary + 0x1000)],
        &mut out,
    );
    assert_eq!(out, [20]);
    // Change before watch in bucket 0 + overlapping change in bucket 1 -> emitted once from bucket 1!
    out.clear();
    picks.extend_matching_watches(
        &[(boundary - 0x4000, boundary - 0x3000), (boundary + 0x0800, boundary + 0x1000)],
        &mut out,
    );
    assert_eq!(out, [20]);
}
