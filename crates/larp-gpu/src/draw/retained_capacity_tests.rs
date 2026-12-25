use super::*;

#[test]
fn full_overwrite_pso_eligibility_checks_all_proof_flags() {
    assert!(full_overwrite_pso_eligible(false, false, false, 0xF, true, true));
    assert!(!full_overwrite_pso_eligible(true, false, false, 0xF, true, true));
    assert!(!full_overwrite_pso_eligible(false, true, false, 0xF, true, true));
    assert!(!full_overwrite_pso_eligible(false, false, true, 0xF, true, true));
    assert!(!full_overwrite_pso_eligible(false, false, false, 0x7, true, true));
    assert!(!full_overwrite_pso_eligible(false, false, false, 0xF, false, true));
    assert!(!full_overwrite_pso_eligible(false, false, false, 0xF, true, false));
}

#[test]
fn full_overwrite_fullscreen_and_bound_dsv_eligibility() {
    use crate::pipeline::host::RectMode;

    // Accepts fullscreen triangle (3) and single fullscreen RECTANGLES (orig_count == 3);
    // rejects arbitrary 4- or 6-vertex non-RECTANGLES quads/billboards/decals.
    assert!(is_fullscreen_draw(3, 1, false, RectMode::None, 3));
    assert!(!is_fullscreen_draw(4, 1, false, RectMode::None, 4));
    assert!(!is_fullscreen_draw(6, 1, false, RectMode::None, 6));
    assert!(is_fullscreen_draw(6, 1, true, RectMode::ExpandTriangles, 3));
    assert!(is_fullscreen_draw(3, 1, true, RectMode::GeometryShader, 3));
    assert!(!is_fullscreen_draw(3, 2, false, RectMode::None, 3));
    assert!(!is_fullscreen_draw(9, 1, false, RectMode::None, 9));
    assert!(!is_fullscreen_draw(1, 1, true, RectMode::GeometryShader, 1));
    assert!(!is_fullscreen_draw(2, 1, true, RectMode::None, 2));

    // Bound DSV (`depth != 0`) is permitted whenever `no_depth_stencil_reject == true`;
    // multi-viewport/multi-scissor bindings are accepted as long as slot 0 exists.
    assert!(full_overwrite_draw_eligible(
        true, 1, false, false, false, 0xF, true, true, 1, 1, 1
    ));
    assert!(full_overwrite_draw_eligible(
        true, 1, false, false, false, 0xF, true, true, 1, 2, 3
    ));
    assert!(!full_overwrite_draw_eligible(
        true, 1, false, false, false, 0xF, false, true, 1, 2, 3
    ));
    assert!(!full_overwrite_draw_eligible(
        true, 1, false, false, false, 0xF, true, true, 2, 1, 1
    ));
    assert!(!full_overwrite_draw_eligible(
        true, 1, false, false, false, 0xF, true, true, 1, 0, 1
    ));
    assert!(!full_overwrite_draw_eligible(
        true, 1, false, false, false, 0xF, true, true, 1, 1, 0
    ));
    assert!(!full_overwrite_draw_eligible(
        false, 1, false, false, false, 0xF, true, true, 1, 1, 1
    ));
    assert!(!full_overwrite_draw_eligible(
        true, 4, false, false, false, 0xF, true, true, 1, 1, 1
    ));
}

#[test]
fn pod_skip_worker_com_delegates_to_cmd_sink() {
    let id = 0xD000_0051u64;
    assert_eq!(
        super::pod_skip_worker_com(id),
        crate::host::cmd_sink::pod_only_active(id)
    );
}

#[test]
fn retained_bytes_counts_state_and_nested_container_capacities() {
    let mut state = State::default();
    state.scratch.values.reserve_exact(128);
    state.seen.mark_named(0, false);
    state.root_uav_slots.reserve(8);

    let mut built = Built::default();
    built.entries.reserve_exact(128);
    let nested_bytes = std::mem::size_of::<Built>() + built.retained_bytes();
    state.table_slots[0].push(SlotTable {
        built: Box::new(built),
        ..Default::default()
    });

    let expected = std::mem::size_of::<State>()
        + retained_vec_bytes(&state.scratch.values)
        + state.seen.retained_bytes()
        + retained_vec_bytes(&state.root_uav_slots)
        + retained_vec_bytes(&state.table_slots[0])
        + nested_bytes;
    assert!(state.retained_bytes() >= expected);
}

#[test]
fn persistent_built_indexes_invalidates_and_recycles_idle_entries() {
    let mut persistent = PersistentBuilt::default();
    let mut pool = Vec::new();
    let mut pool_bytes = 0usize;
    {
        let b = persistent.get_or_insert(5, &mut pool, &mut pool_bytes);
        b.made = true;
        b.entries.push(1);
    }
    assert!(persistent.get(5).is_some_and(|b| b.made));
    assert!(persistent.get(4).is_none());
    assert!(persistent.retained_bytes() > 0);

    persistent.invalidate_all();
    assert!(persistent.get(5).is_some_and(|b| !b.made));

    for _ in 0..=IDLE_RESETS {
        persistent.retain_on_clear(&mut pool, &mut pool_bytes);
    }
    assert!(persistent.get(5).is_none());
    assert_eq!(pool.len(), 1);
    assert!(pool_bytes >= std::mem::size_of::<Built>());
}

#[test]
fn built_owes_reads_checks_named_bitmask_and_unmentioned_picks() {
    let mut built = Built::default();
    built.owing = vec![0b1010];
    built.owing_lo = 0;
    built.owing_hi = 1;
    let bits_hit = [0b0010u64];
    let bits_miss = [0b0100u64];
    assert!(built_owes_reads(&built, Reads { bits: &bits_hit, picks: &[] }));
    assert!(!built_owes_reads(&built, Reads { bits: &bits_miss, picks: &[] }));
    assert!(built_owes_reads(&built, Reads { bits: &bits_miss, picks: &[3] }));
    assert!(!built_owes_reads(&built, Reads { bits: &bits_miss, picks: &[2] }));

    // High-word owed bit with short `reads.bits` skips scanning lower zero words.
    let mut high = Built::default();
    high.owing = vec![0, 0, 1u64 << 5];
    high.owing_lo = 2;
    high.owing_hi = 3;
    assert!(!built_owes_reads(&high, Reads { bits: &[u64::MAX], picks: &[] }));
    assert!(built_owes_reads(&high, Reads { bits: &[0, 0, 1u64 << 5], picks: &[] }));
    assert!(built_owes_reads(&high, Reads { bits: &[0], picks: &[128 + 5] }));
}

#[test]
fn span_ends_transitions_single_multi_single_and_empty() {
    let mut ends = SpanEnds::new(100, 200);
    assert_eq!(ends.bounds(), Some((100, 200)));
    assert!(matches!(ends, SpanEnds::Single { from: 100, to: 200, count: 1 }));

    // Duplicate identical range stays inline with no bounds change.
    assert!(!ends.insert(100, 200));
    assert!(matches!(ends, SpanEnds::Single { from: 100, to: 200, count: 2 }));

    // Wider range promotes to flat sorted Small and reports bounds_changed = true.
    assert!(ends.insert(50, 200));
    assert!(matches!(ends, SpanEnds::Small { .. }));
    assert_eq!(ends.bounds(), Some((50, 200)));

    // Interior range does not change bounds.
    assert!(!ends.insert(100, 150));
    assert_eq!(ends.bounds(), Some((50, 200)));

    // Exceeding SPAN_SMALL_MAX distinct endpoints promotes cleanly to Multi.
    for i in 1..=(SPAN_SMALL_MAX as u64 + 2) {
        let _ = ends.insert(100 + i, 200 + i);
    }
    assert!(matches!(ends, SpanEnds::Multi { .. }));
    assert_eq!(ends.bounds(), Some((50, 200 + SPAN_SMALL_MAX as u64 + 2)));
    for i in 1..=(SPAN_SMALL_MAX as u64 + 2) {
        let (empty, _) = ends.remove(100 + i, 200 + i);
        assert!(!empty);
    }
    assert_eq!(ends.bounds(), Some((50, 200)));

    // Removing the wider start changes bounds back to 100.
    assert_eq!(ends.remove(50, 200), (false, true));
    assert_eq!(ends.bounds(), Some((100, 200)));

    // Removing the interior range leaves only (100, 200) x 2 -> demotes back to Single.
    assert_eq!(ends.remove(100, 150), (false, false));
    assert!(matches!(ends, SpanEnds::Single { from: 100, to: 200, count: 2 }));
    assert_eq!(ends.bounds(), Some((100, 200)));

    assert_eq!(ends.remove(100, 200), (false, false));
    assert_eq!(ends.remove(100, 200), (true, true));
    assert_eq!(ends.bounds(), None);
}

#[test]
fn picks_dense_slots_replace_and_watch_queries() {
    let mut picks = Picks::default();
    picks.replace(
        12,
        Some(Picked { copy: None, watch: (0x1000, 0x2000), window: false, entry: Some(7) }),
    );
    picks.replace(
        5,
        Some(Picked { copy: None, watch: (0x1000, 0x2000 + SMALL_WATCH_MAX + 64), window: false, entry: Some(9) }),
    );
    assert_eq!(picks.slot_get(12).and_then(|p| p.entry), Some(7));
    assert_eq!(picks.slot_get(5).and_then(|p| p.entry), Some(9));
    assert!(picks.slot_get(100).is_none());

    // Identical replace is a no-op.
    picks.replace(
        12,
        Some(Picked { copy: None, watch: (0x1000, 0x2000), window: false, entry: Some(7) }),
    );
    assert!(picks.by_entry.get(&7).is_some_and(|e| e.contains(12)));

    // Partial update changes entry and watch cleanly.
    picks.replace(
        12,
        Some(Picked { copy: None, watch: (0x3000, 0x4000), window: false, entry: Some(8) }),
    );
    assert!(!picks.by_entry.get(&7).is_some_and(|e| e.contains(12)));
    assert!(picks.by_entry.get(&8).is_some_and(|e| e.contains(12)));

    let mut matched = Vec::new();
    picks.extend_matching_watches(&[(0x3500, 0x3600)], &mut matched);
    assert!(matched.contains(&12));
    assert!(matched.contains(&5));

    // Sparse high descriptor index allocates only its single page, not the gap.
    picks.replace(
        341_782,
        Some(Picked { copy: None, watch: (0x5000, 0x6000), window: false, entry: Some(11) }),
    );
    assert_eq!(picks.slot_get(341_782).and_then(|p| p.entry), Some(11));
    assert_eq!(picks.slots.iter().filter(|p| p.is_some()).count(), 2);

    picks.replace(12, None);
    picks.replace(5, None);
    picks.replace(341_782, None);
    assert!(picks.slot_get(12).is_none());
    assert!(picks.slot_get(5).is_none());
    assert!(picks.slot_get(341_782).is_none());
    assert!(picks.by_entry.is_empty());
    assert!(picks.by_watch_small.is_empty());
    assert!(picks.by_watch_large.is_empty());
}

#[test]
fn picks_intrusive_swap_remove_cross_bucket_and_shared_entries() {
    let mut picks = Picks::default();
    // Cross-bucket watches straddling the 4 MiB boundary (0x40_0000),
    // single-bucket watches, large watches, and shared `entry` slots.
    let b = SMALL_WATCH_MAX;
    picks.replace(1, Some(Picked { copy: None, watch: (b - 0x1000, b + 0x1000), window: false, entry: Some(42) }));
    picks.replace(2, Some(Picked { copy: None, watch: (b - 0x2000, b - 0x0800), window: false, entry: Some(42) }));
    picks.replace(3, Some(Picked { copy: None, watch: (b + 0x0400, b + 0x2000), window: false, entry: Some(42) }));
    picks.replace(4, Some(Picked { copy: None, watch: (b - 0x0500, b + 0x0500), window: false, entry: Some(42) }));
    picks.replace(5, Some(Picked { copy: None, watch: (b, b + SMALL_WATCH_MAX + 0x1000), window: false, entry: Some(99) }));
    picks.replace(6, Some(Picked { copy: None, watch: (b, b + SMALL_WATCH_MAX + 0x1000), window: false, entry: Some(99) }));

    // Cross-bucket change returns cross-bucket slots without duplicates.
    let mut out = Vec::new();
    picks.extend_matching_watches(&[(b - 0x0900, b + 0x0800)], &mut out);
    out.sort_unstable();
    assert_eq!(out, vec![1, 2, 3, 4, 5, 6]);

    // Multiple disjoint changes inside the same bucket scan it once with zero duplicates.
    let mut out_multi = Vec::new();
    picks.extend_matching_watches(
        &[(b - 0x1800, b - 0x1200), (b - 0x0600, b - 0x0400), (b + 0x0600, b + 0x0900)],
        &mut out_multi,
    );
    out_multi.sort_unstable();
    assert_eq!(out_multi, vec![1, 2, 3, 4, 5, 6]);

    // Swap-remove middle elements in both buckets, large watch, and shared entry.
    picks.replace(1, Some(Picked { copy: None, watch: (b * 3, b * 3 + 0x100), window: false, entry: Some(77) }));
    picks.replace(2, None);
    picks.replace(5, None);

    let mut out2 = Vec::new();
    picks.extend_matching_watches(&[(b - 0x0100, b + 0x0100)], &mut out2);
    out2.sort_unstable();
    assert_eq!(out2, vec![4, 6]);

    // Remaining shared entry 42 holds exactly slots 3 and 4.
    let mut by_e = Vec::new();
    picks.by_entry.get(&42).unwrap().extend_into(&mut by_e);
    by_e.sort_unstable();
    assert_eq!(by_e, vec![3, 4]);

    // Remove all remaining slots and confirm zero leaked buckets/entries.
    for s in [1, 3, 4, 6] {
        picks.replace(s, None);
    }
    assert!(picks.by_entry.is_empty());
    assert!(picks.by_watch_small.is_empty());
    assert!(picks.by_watch_large.is_empty());
}

#[test]
fn heap_pass_publishes_only_after_refresh() {
    let completed = AtomicU64::new(0);
    let lock = std::sync::Mutex::new(());
    let pass = HeapPass::begin(&completed, &lock, 0).unwrap();
    assert_eq!(completed.load(Ordering::Acquire), 0);
    pass.finish();
    assert_eq!(completed.load(Ordering::Acquire), 1);
    assert!(HeapPass::begin(&completed, &lock, 0).is_none());
}

fn run_heap_pass(gate: &AtomicU64, lock: &std::sync::Mutex<()>, frame: u64) -> bool {
    let Some(pass) = HeapPass::begin(gate, lock, frame) else { return false };
    pass.finish();
    true
}

#[test]
fn heap_pass_frame_gate_rejects_out_of_order_and_duplicate_frames() {
    let gate = AtomicU64::new(0);
    let lock = std::sync::Mutex::new(());
    let frames = [0u64, 0, 11, 10, 11, 12];
    let admitted: Vec<bool> = frames.iter().map(|&f| run_heap_pass(&gate, &lock, f)).collect();
    assert_eq!(admitted, vec![true, false, true, false, false, true]);
    assert_eq!(gate.load(Ordering::Relaxed), 13);

    assert!(run_heap_pass(&gate, &lock, u64::MAX - 2));
    assert_eq!(gate.load(Ordering::Acquire), u64::MAX - 1);
    assert!(run_heap_pass(&gate, &lock, u64::MAX - 1));
    assert_eq!(gate.load(Ordering::Acquire), u64::MAX);
    assert!(!run_heap_pass(&gate, &lock, u64::MAX));
    assert!(!run_heap_pass(&gate, &lock, 0));
}

#[test]
fn heap_pass_fast_path_and_gate_agree_at_saturation() {
    let gate = AtomicU64::new(0);
    let lock = std::sync::Mutex::new(());
    let fast_path = |frame: u64| gate.load(Ordering::Acquire) >= frame.saturating_add(1);

    assert!(!fast_path(u64::MAX - 2));
    assert!(run_heap_pass(&gate, &lock, u64::MAX - 2));
    assert!(fast_path(u64::MAX - 2));

    assert!(!fast_path(u64::MAX - 1));
    assert!(!fast_path(u64::MAX));
    assert!(run_heap_pass(&gate, &lock, u64::MAX));
    assert!(!run_heap_pass(&gate, &lock, u64::MAX - 1));

    assert!(fast_path(u64::MAX - 2));
    assert!(fast_path(u64::MAX - 1));
    assert!(fast_path(u64::MAX));
}

#[test]
fn draw_table_shape_and_vertices_fit_guards() {
    assert!(sized_for(0, 1, 1));
    assert!(sized_for(1, 1, 1));
    assert!(sized_for(8, 8, 8));
    assert!(!sized_for(8, 7, 8));
    assert!(!sized_for(8, 8, 7));
    assert!(vertices_fit(10, 30, 16, 640));
    assert!(!vertices_fit(u32::MAX, 3, 16, u64::from(u32::MAX)));
    assert!(!vertices_fit(1, 1, u64::MAX, u64::MAX));
}

#[test]
fn constant_diff_span_finds_minimal_changed_range() {
    assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 2, 3, 4]), None);
    assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 9, 3, 4]), Some((1, 2)));
    assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[9, 2, 3, 4]), Some((0, 1)));
    assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 2, 3, 9]), Some((3, 4)));
    assert_eq!(constant_diff_span(&[1, 2, 3, 4], &[1, 9, 3, 8]), Some((1, 4)));
    assert_eq!(constant_diff_span(&[], &[]), None);
}

#[test]
fn find_made_offset_resolves_sparse_slots_cleanly() {
    let made = [(0u8, 12u32), (5, 96), (17, 4096)];
    assert_eq!(find_made_offset(&made, 0), Some(12));
    assert_eq!(find_made_offset(&made, 5), Some(96));
    assert_eq!(find_made_offset(&made, 17), Some(4096));
    assert_eq!(find_made_offset(&made, 3), None);
    assert_eq!(find_made_offset(&[], 0), None);
}

#[test]
fn mdei_run_union_accepts_up_to_four_descs_three_consts_and_four_vbvs() {
    let mut run = MdeiRun::default();
    let mut c1 = MdeiRootCapture::default();
    c1.descs[0] = (6, crate::indirect::MDEI_DESC_SRV, 0x1000);
    c1.desc_len = 1;
    c1.desc_mask = 1u64 << 6;
    c1.consts[0] = MdeiConstSnap { param: 7, len: 4, diff_start: 1, diff_end: 3, words: [0; SENT_WORDS_INLINE] };
    c1.const_len = 1;
    c1.const_mask = 1u64 << 7;
    let mut in1 = MdeiInputCapture::default();
    in1.vbv_len = 2;
    in1.vbv_mask = (1u32 << 0) | (1u32 << 3);
    in1.ibv = Some(D3D12_INDEX_BUFFER_VIEW { BufferLocation: 0x5000, SizeInBytes: 256, Format: DXGI_FORMAT(57) });
    assert!(run.can_accept_capture(&c1, &in1));
    run.record_capture_union(&c1, &in1);
    assert_eq!(unpack_mdei_mask::<4>(run.union_desc_mask), ([6, 0, 0, 0], 1));
    assert_eq!(unpack_mdei_mask::<3>(run.union_const_mask), ([7, 0, 0], 1));
    assert_eq!(unpack_mdei_vbv_mask(run.union_vbv_mask), ([0, 3, 0, 0], 2));
    assert!(run.union_has_ibv);

    // Adding 3 more distinct descs (SRV/CBV/UAV), 2 more consts, and 2 more VBV slots succeeds sorted.
    let mut c2 = MdeiRootCapture::default();
    c2.descs[0] = (1, crate::indirect::MDEI_DESC_CBV, 0x2000);
    c2.descs[1] = (2, crate::indirect::MDEI_DESC_SRV, 0x2100);
    c2.descs[2] = (3, crate::indirect::MDEI_DESC_UAV, 0x2200);
    c2.descs[3] = (6, crate::indirect::MDEI_DESC_SRV, 0x3000);
    c2.desc_len = 4;
    c2.desc_mask = (1u64 << 1) | (1u64 << 2) | (1u64 << 3) | (1u64 << 6);
    c2.consts[0] = MdeiConstSnap { param: 8, len: 4, diff_start: 0, diff_end: 2, words: [0; SENT_WORDS_INLINE] };
    c2.consts[1] = MdeiConstSnap { param: 14, len: 4, diff_start: 0, diff_end: 1, words: [0; SENT_WORDS_INLINE] };
    c2.const_len = 2;
    c2.const_mask = (1u64 << 8) | (1u64 << 14);
    let mut in2 = MdeiInputCapture::default();
    in2.vbv_len = 2;
    in2.vbv_mask = (1u32 << 1) | (1u32 << 5);
    assert!(run.can_accept_capture(&c2, &in2));
    run.record_capture_union(&c2, &in2);
    assert_eq!(unpack_mdei_mask::<4>(run.union_desc_mask), ([1, 2, 3, 6], 4));
    assert_eq!(unpack_mdei_mask::<3>(run.union_const_mask), ([7, 8, 14], 3));
    assert_eq!(unpack_mdei_vbv_mask(run.union_vbv_mask), ([0, 1, 3, 5], 4));

    // A 5th distinct desc (p4), 4th distinct const (p15), or 5th VBV slot (s2) is cleanly rejected.
    let mut c3 = MdeiRootCapture::default();
    c3.descs[0] = (4, crate::indirect::MDEI_DESC_SRV, 0x4000);
    c3.desc_len = 1;
    c3.desc_mask = 1u64 << 4;
    assert!(!run.can_accept_capture(&c3, &MdeiInputCapture::default()));

    let mut c4 = MdeiRootCapture::default();
    c4.consts[0] = MdeiConstSnap { param: 15, len: 4, diff_start: 0, diff_end: 1, words: [0; SENT_WORDS_INLINE] };
    c4.const_len = 1;
    c4.const_mask = 1u64 << 15;
    assert!(!run.can_accept_capture(&c4, &MdeiInputCapture::default()));

    let mut in5 = MdeiInputCapture::default();
    in5.vbv_len = 1;
    in5.vbv_mask = 1u32 << 2;
    assert!(!run.can_accept_capture(&MdeiRootCapture::default(), &in5));
}

#[test]
fn sent_mdei_capture_preserves_baseline_and_tracks_deltas() {
    let mut sent = Sent::default();
    // Establish Draw #0 baseline directly in Sent (p0 table, p4 CBV, p5 UAV, p6 SRV, p7 constants).
    sent.kinds[0][0] = Arg::Table as u8;
    sent.values[0][0] = 0xAA00;
    sent.kinds[0][4] = Arg::Cbv as u8;
    sent.values[0][4] = 0x2000_0000;
    sent.kinds[0][5] = Arg::Uav as u8;
    sent.values[0][5] = 0x3000_0000;
    sent.kinds[0][6] = Arg::Srv as u8;
    sent.values[0][6] = 0x1000_0000;
    sent.kinds[0][7] = Arg::Constants as u8;
    sent.const_slot[0][7] = 0;
    sent.const_used[0] = 1;
    sent.inline_consts[0][0].param = 7;
    sent.inline_consts[0][0].len = 4;
    sent.inline_consts[0][0].words[..4].copy_from_slice(&[10, 20, 30, 40]);

    sent.begin_mdei_capture();
    sent.capture_table(false, 0, 0xAA00); // unchanged
    sent.capture_desc(false, 4, Arg::Cbv, 0x2000_0200); // CBV changed
    sent.capture_desc(false, 5, Arg::Uav, 0x3000_0300); // UAV changed
    sent.capture_srv(false, 6, 0x1000_0100); // SRV changed
    sent.capture_constants(false, 7, &[10, 99, 30, 40]); // word 1 changed
    let cap = sent.take_mdei_capture();

    assert!(!cap.table_changed);
    assert!(!cap.incompatible);
    assert_eq!(cap.desc_len, 3);
    assert_eq!(cap.descs[0], (4, crate::indirect::MDEI_DESC_CBV, 0x2000_0200));
    assert_eq!(cap.descs[1], (5, crate::indirect::MDEI_DESC_UAV, 0x3000_0300));
    assert_eq!(cap.descs[2], (6, crate::indirect::MDEI_DESC_SRV, 0x1000_0100));
    assert_eq!(cap.const_len, 1);
    assert_eq!(cap.consts[0].param, 7);
    assert_eq!((cap.consts[0].diff_start, cap.consts[0].diff_end), (1, 2));
    assert_eq!(&cap.consts[0].words[..4], &[10, 99, 30, 40]);

    // Baseline inside Sent must remain 100% untouched.
    assert_eq!(sent.baseline_desc(false, 4), Some((crate::indirect::MDEI_DESC_CBV, 0x2000_0000)));
    assert_eq!(sent.baseline_desc(false, 5), Some((crate::indirect::MDEI_DESC_UAV, 0x3000_0000)));
    assert_eq!(sent.baseline_desc(false, 6), Some((crate::indirect::MDEI_DESC_SRV, 0x1000_0000)));
    assert_eq!(sent.baseline_const_words(false, 7), Some(&[10, 20, 30, 40][..]));

    // Table change flags `table_changed` cleanly without mutating Sent.
    sent.begin_mdei_capture();
    sent.capture_table(false, 0, 0xBB00);
    let cap2 = sent.take_mdei_capture();
    assert!(cap2.table_changed);
    assert_eq!(sent.values[0][0], 0xAA00);
}

#[test]
fn mdei_window_visibility_latch_coalesces_consecutive_and_flushes_before_consumers() {
    let mut state = State::default();
    assert!(!state.has_pending_mdei());

    // 1. Consecutive `a1f6cdf8` dispatches on list 42 stay armed without flushing between them.
    state.mdei_run.window_vis_latch.arm(42);
    assert!(state.has_pending_mdei());
    assert!(!state.mdei_run.window_vis_latch.should_flush_before(false, true));
    // Second consecutive matching dispatch re-arms cleanly (still no barrier).
    state.mdei_run.window_vis_latch.arm(42);
    assert!(state.has_pending_mdei());

    // 2. Non-matching dispatch / draw / indirect consumer (`is_window_vis == false`) MUST flush.
    assert!(state.mdei_run.window_vis_latch.should_flush_before(false, false));
    assert!(state.mdei_run.window_vis_latch.take_for_list(42));
    assert!(!state.has_pending_mdei());
    // Consumed once: subsequent take returns false.
    assert!(!state.mdei_run.window_vis_latch.take_for_list(42));

    // 3. Active `window_visibility_barrier` MDEI compute batch must also trigger flush
    //    before any non-`a1f6cdf8` indirect consumer, even before the latch itself is armed.
    assert!(!state.mdei_run.window_vis_latch.should_flush_before(true, true));
    assert!(state.mdei_run.window_vis_latch.should_flush_before(true, false));

    // 4. `clear_for_reuse()` (when splitting MDEI batches across a table change) preserves
    //    an armed `window_vis_latch` while clearing the run's per-batch flag.
    state.mdei_run.active = true;
    state.mdei_run.window_visibility_barrier = true;
    state.mdei_run.window_vis_latch.arm(77);
    state.mdei_run.clear_for_reuse();
    assert!(!state.mdei_run.active);
    assert!(!state.mdei_run.window_visibility_barrier);
    assert!(state.has_pending_mdei());

    // 5. Mismatched list ID clears without firing on the wrong list.
    assert!(!state.mdei_run.window_vis_latch.take_for_list(99));
    assert!(!state.has_pending_mdei());

    // 6. `State::clear()` resets the latch cleanly.
    state.mdei_run.window_vis_latch.arm(101);
    assert!(state.has_pending_mdei());
    state.clear();
    assert!(!state.has_pending_mdei());

    // 7. Scoped buffer capture unions unique buffers across consecutive dispatches,
    //    preserves fail-closed fallback on `None` or >8 unique buffers, and transfers
    //    MDEI batch buffers cleanly through `take_mdei_window_vis_bufs`.
    state.mdei_run.arm_window_visibility(55, Some(&[0x1000, 0x2000]));
    state.mdei_run.arm_window_visibility(55, Some(&[0x2000, 0x3000]));
    match state.mdei_run.take_window_visibility_for_list(55) {
        WindowVisFlush::Scoped(bufs, len) => {
            assert_eq!(len, 3);
            assert_eq!(bufs[0] as usize, 0x1000);
            assert_eq!(bufs[1] as usize, 0x2000);
            assert_eq!(bufs[2] as usize, 0x3000);
        }
        other => panic!("expected scoped 3-buffer flush, got {other:?}"),
    }
    // Fail-closed: any unresolved dispatch (`None`) forces Global fallback.
    state.mdei_run.arm_window_visibility(56, Some(&[0x1000]));
    state.mdei_run.arm_window_visibility(56, None);
    assert_eq!(state.mdei_run.take_window_visibility_for_list(56), WindowVisFlush::Global);

    // Fail-closed: overflow beyond 8 unique buffers forces Global fallback.
    state
        .mdei_run
        .arm_window_visibility(57, Some(&[0x1, 0x2, 0x3, 0x4, 0x5, 0x6, 0x7, 0x8]));
    state.mdei_run.arm_window_visibility(57, Some(&[0x9]));
    assert_eq!(state.mdei_run.take_window_visibility_for_list(57), WindowVisFlush::Global);

    // MDEI batch accumulation deduplicates and clears cleanly on `clear_for_reuse()`.
    state.mdei_run.record_mdei_window_visibility(Some(&[0xA000, 0xB000]));
    state.mdei_run.record_mdei_window_visibility(Some(&[0xB000, 0xC000]));
    let (mdei_bufs, mdei_len) = state.mdei_run.take_mdei_window_vis_bufs().expect("mdei scoped");
    assert_eq!(mdei_len, 3);
    assert_eq!(&mdei_bufs[..3], &[0xA000, 0xB000, 0xC000]);
    state.mdei_run.clear_for_reuse();
    assert!(state.mdei_run.take_mdei_window_vis_bufs().is_none());
}

#[test]
fn diff_and_update_inline_const_matches_constant_diff_span() {
    for len in 0..=SENT_WORDS_INLINE {
        let mut base = [0u32; SENT_WORDS_INLINE];
        for (i, w) in base.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(0x1020_3041).wrapping_add(0x55);
        }
        let mut ic = InlineConst::default();
        ic.words = base;
        // Identical slice returns None and leaves words untouched.
        assert_eq!(diff_and_update_inline_const(&mut ic, &base[..len]), None);
        assert_eq!(ic.words, base);

        // Every single-word mutation matches `constant_diff_span` and leaves tail untouched.
        for pos in 0..len {
            ic.words = base;
            let mut next = base[..len].to_vec();
            next[pos] ^= 0x8000_0001;
            let want = constant_diff_span(&base[..len], &next);
            let got = diff_and_update_inline_const(&mut ic, &next);
            assert_eq!(got, want, "len={len} pos={pos}");
            assert_eq!(&ic.words[..len], &next[..]);
            assert_eq!(&ic.words[len..], &base[len..]);
        }

        // Multi-word mutation (first + last) and interior span.
        if len >= 2 {
            ic.words = base;
            let mut next = base[..len].to_vec();
            next[0] ^= 1;
            next[len - 1] ^= 2;
            assert_eq!(diff_and_update_inline_const(&mut ic, &next), Some((0, len)));
            assert_eq!(&ic.words[..len], &next[..]);
            assert_eq!(&ic.words[len..], &base[len..]);
        }
        if len >= 4 {
            ic.words = base;
            let mut next = base[..len].to_vec();
            next[1] ^= 0xFF;
            next[len - 2] ^= 0xAA00;
            assert_eq!(diff_and_update_inline_const(&mut ic, &next), Some((1, len - 1)));
            assert_eq!(&ic.words[..len], &next[..]);
        }
    }
}

#[test]
fn copy_u32_seq_inline_all_lengths() {
    const SENTINEL: u32 = 0xCAFE_BABE;
    let src: Vec<u32> = (0..180u32).map(|i| i.wrapping_mul(0x9E37_79B9) ^ 0x1357_2468).collect();
    for n in 0..=160 {
        let mut dst = vec![SENTINEL; n + 4];
        // SAFETY: disjoint slices; `dst` has room for `n` plus 4 guard words.
        unsafe { copy_u32_seq_inline(src.as_ptr(), dst.as_mut_ptr(), n) };
        assert_eq!(&dst[..n], &src[..n], "n={n}");
        assert_eq!(&dst[n..], &[SENTINEL; 4], "n={n}");
    }
}

#[test]
fn inline_copy_zero_fill_helpers_all_lengths() {
    const S16: u16 = 0xBEEF;
    let src16: Vec<u16> = (0..180u16).map(|i| i.wrapping_mul(0x9E37) ^ 0x5A3C).collect();
    for n in 0..=160 {
        let mut dst = vec![S16; n + 4];
        unsafe { copy_u16_seq_inline(src16.as_ptr(), dst.as_mut_ptr(), n) };
        assert_eq!(&dst[..n], &src16[..n], "u16 n={n}");
        assert_eq!(&dst[n..], &[S16; 4], "u16 guard n={n}");
    }
    let recs: Vec<RawRecord> = (0..40u64)
        .map(|i| RawRecord([i, i ^ 0xAAAA, i.wrapping_mul(31), !i]))
        .collect();
    assert_eq!((recs.as_ptr() as usize) % 32, 0);
    let sentinel_rec = RawRecord([0xDEAD_BEEF; 4]);
    for n in 0..=40 {
        let mut dst: Vec<RawRecord> = (0..n + 2).map(|_| RawRecord([0xDEAD_BEEF; 4])).collect();
        assert_eq!((dst.as_ptr() as usize) % 32, 0);
        unsafe { copy_raw_records_inline(recs.as_ptr(), dst.as_mut_ptr(), n) };
        for i in 0..n {
            assert_eq!(dst[i].0, recs[i].0, "rec n={n} i={i}");
        }
        assert_eq!(dst[n].0, sentinel_rec.0, "rec guard0 n={n}");
        assert_eq!(dst[n + 1].0, sentinel_rec.0, "rec guard1 n={n}");
    }
    let word_blocks: Vec<table_reuse::WordsBlock> = (0..20usize)
        .map(|b| {
            let base = (b * 8) as u32;
            table_reuse::WordsBlock(std::array::from_fn(|j| {
                (base + j as u32).wrapping_mul(0x9E37_79B9) ^ 0x1357_2468
            }))
        })
        .collect();
    let word_flat: Vec<u32> = word_blocks.iter().flat_map(|b| b.0).collect();
    let at_blocks: Vec<table_reuse::AtBlock> = (0..10usize)
        .map(|b| {
            let base = (b * 16) as u16;
            table_reuse::AtBlock(std::array::from_fn(|j| {
                (base + j as u16).wrapping_mul(0x9E37) ^ 0x5A3C
            }))
        })
        .collect();
    let at_flat: Vec<u16> = at_blocks.iter().flat_map(|b| b.0).collect();
    assert_eq!((word_blocks.as_ptr() as usize) % 32, 0);
    assert_eq!((at_blocks.as_ptr() as usize) % 32, 0);
    for n in 0..=160 {
        let mut dst32 = vec![0xCAFE_BABEu32; n + 4];
        let mut ref32 = vec![0xCAFE_BABEu32; n + 4];
        unsafe {
            copy_u32_aligned32_src_inline(word_blocks.as_ptr().cast(), dst32.as_mut_ptr(), n);
            copy_u32_seq_inline(word_flat.as_ptr(), ref32.as_mut_ptr(), n);
        }
        assert_eq!(dst32, ref32, "u32 aligned32 n={n}");
        let mut dst16 = vec![S16; n + 4];
        let mut ref16 = vec![S16; n + 4];
        unsafe {
            copy_u16_aligned32_src_inline(at_blocks.as_ptr().cast(), dst16.as_mut_ptr(), n);
            copy_u16_seq_inline(at_flat.as_ptr(), ref16.as_mut_ptr(), n);
        }
        assert_eq!(dst16, ref16, "u16 aligned32 n={n}");
        let mut v32 = vec![99u32; 3];
        replace_copy_u32_blocks_inline(&mut v32, &word_blocks[..n.div_ceil(8)], n);
        assert_eq!(v32, word_flat[..n], "replace_copy_u32_blocks n={n}");
        let mut v16 = vec![77u16; 3];
        replace_copy_u16_blocks_inline(&mut v16, &at_blocks[..n.div_ceil(16)], n);
        assert_eq!(v16, at_flat[..n], "replace_copy_u16_blocks n={n}");
    }
    let heap = crate::descriptor::test_view_heap();
    let (h_start, h_shift, h_span) = heap.bounds().expect("view heap bounds");
    assert_eq!(h_shift, 5);
    assert_eq!(h_start + h_span, heap.end());
    assert_eq!(heap.index(h_start), Some(0));
    assert_eq!(heap.index(h_start + h_span), None);
    assert_eq!(entries_in(&heap, h_start) as u64, h_span / 32);
    for n in 0..=300 {
        let mut buf = vec![0xA5u8; n + 8];
        unsafe { zero_bytes_inline(buf.as_mut_ptr(), n) };
        assert!(buf[..n].iter().all(|&b| b == 0), "zero_bytes n={n}");
        assert_eq!(&buf[n..], &[0xA5u8; 8], "zero_bytes guard n={n}");
    }
    let mut vu64 = vec![99u64; 3];
    for n in 0..=12 {
        replace_zero_u64_inline(&mut vu64, n);
        assert_eq!(vu64.len(), n);
        assert!(vu64.iter().all(|&x| x == 0), "u64 n={n}");
    }
    let mut vu16 = vec![7u16; 3];
    grow_zero_u16_inline(&mut vu16, 2);
    assert_eq!(vu16, vec![7u16; 3]);
    grow_zero_u16_inline(&mut vu16, 40);
    assert_eq!(&vu16[..3], &[7u16; 3]);
    assert!(vu16[3..].iter().all(|&x| x == 0));
    let mut vu32 = vec![5u32; 3];
    grow_fill_u32_inline(&mut vu32, 40, 0x1234_5678);
    assert_eq!(&vu32[..3], &[5u32; 3]);
    assert!(vu32[3..].iter().all(|&x| x == 0x1234_5678));
    replace_copy_u32_inline(&mut vu32, &[1, 2, 3, 4, 5]);
    assert_eq!(vu32, vec![1, 2, 3, 4, 5]);
    replace_copy_u16_inline(&mut vu16, &src16[..37]);
    assert_eq!(vu16, src16[..37]);
}

#[test]
fn direct_memo_put_handle_updates_in_place_without_evicting_peer() {
    let mut m = DirectMemo::default();
    let list = (1u64, 2u64);
    let heap = 10u64;
    assert_eq!(m.get_handle(list, heap, 0x1000, 0, 1, 1), None);
    // Find two distinct `slot_va`s that collide in the same 2-way set.
    let va_a = 0x1000u64;
    let set_a = DirectMemo::handle_set(va_a, 16);
    let va_b = (1u64..100_000)
        .map(|i| va_a + i * 32)
        .find(|&va| DirectMemo::handle_set(va, 16) == set_a)
        .expect("colliding handle va");
    m.put_handle(va_a, 16, 1, 1, Some(0xAA));
    m.put_handle(va_b, 16, 2, 1, Some(0xBB));
    // Update va_a (currently in way 1) with a new rec_key; va_b must stay cached.
    m.put_handle(va_a, 16, 1, 2, Some(0xCC));
    assert_eq!(m.get_handle(list, heap, va_a, 16, 1, 2), Some(Some(0xCC)));
    assert_eq!(m.get_handle(list, heap, va_b, 16, 2, 1), Some(Some(0xBB)));
    // Update va_a (now in way 0) in place; va_b must still stay cached.
    m.put_handle(va_a, 16, 1, 3, Some(0xDD));
    assert_eq!(m.get_handle(list, heap, va_a, 16, 1, 3), Some(Some(0xDD)));
    assert_eq!(m.get_handle(list, heap, va_b, 16, 2, 1), Some(Some(0xBB)));
    // Verify MRU hit path for va_b, None-result caching, list/heap invalidation,
    // and generation wrap clearing `handle_mru`.
    assert_eq!(m.get_handle(list, heap, va_b, 16, 2, 1), Some(Some(0xBB)));
    m.put_handle(va_a, 16, 1, 4, None);
    assert_eq!(m.get_handle(list, heap, va_a, 16, 1, 4), Some(None));
    assert_eq!(m.get_handle(list, heap, va_a, 16, 1, 3), None);
    assert_eq!(m.get_handle((9, 9), heap, va_a, 16, 1, 4), None);
    assert_eq!(m.get_handle((9, 9), heap, va_a, 16, 1, 4), None);
    m.put_handle(va_a, 16, 1, 4, Some(0xEE));
    assert_eq!(m.get_handle((9, 9), heap, va_a, 16, 1, 4), Some(Some(0xEE)));
    assert_eq!(m.get_handle((9, 9), heap + 1, va_a, 16, 1, 4), None);
    m.handle_gen = DIRECT_HANDLE_GEN_LIMIT - 1;
    m.put_handle(va_a, 16, 1, 5, Some(0xFF));
    assert_eq!(m.get_handle((9, 9), heap + 1, va_a, 16, 1, 5), Some(Some(0xFF)));
    m.advance_handle_gen();
    assert_eq!(m.handle_gen, 1);
    assert_eq!(m.get_handle((9, 9), heap + 1, va_a, 16, 1, 5), None);
}

#[test]
fn walked_bytes_matches_walked_and_bind_flags_init() {
    let entry = Entry {
        word: larp_shader::emit::BYTES_IN_HEAP | 42,
        owed: false,
        lasts: Lasts::List,
        own: Own::Place,
        domain: 0,
        list_dynamic: false,
    };
    assert!(!word_has_packed_shift(entry.word));
    for base in [0u32, 7, 123 | OWED | UNBUILT | ENTRY_PACKED_SHIFT | ENTRY_LIST_DYNAMIC] {
        assert_eq!(walked_bytes(base), walked(base, &entry, true, false));
    }
    let f = bind_flags();
    assert_ne!(f & BIND_FLAG_INIT, 0);
    assert_eq!((f & BIND_FLAG_PACKED_T252) != 0, packed_t252_fast());
    assert_eq!((f & BIND_FLAG_W4_STATS) != 0, w4_stats_on_fast());
    assert_eq!((f & BIND_FLAG_UNBUILT) != 0, unbuilt_on());
}

#[test]
fn scratch_lists_dirty_clears_only_when_marked() {
    let mut s = Box::<State>::default();
    let mut ls = Box::<ListScratch>::default();
    ls.words.push(1);
    s.scratch.lists = Some(ls);
    s.scratch.lists_dirty = true;
    s.lent = Some(Box::default());
    let mut reap = crate::host::DeferredReap::default();
    s.clear_into(&mut reap);
    assert!(!s.scratch.lists_dirty);
    assert!(s.scratch.lists.as_ref().unwrap().words.is_empty());
    assert!(s.lent.is_some());
}

#[test]
fn logical_state_roundtrip() {
    let mut s = Box::<State>::default();
    s.heaps = HeapPair([0x1111_0000, 0x2222_0000]);
    s.set_topology(4);
    s.set_viewports(&[D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: 2560.0,
        Height: 1440.0,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    }]);
    s.set_scissors(&[RECT { left: 0, top: 0, right: 2560, bottom: 1440 }]);
    s.set_blend_factor(Some(&[0.25, 0.5, 0.75, 1.0]));
    s.set_stencil_ref(7);
    s.set_depth_bounds(0.1, 0.9);
    s.set_shading_rate(5, Some([1, 2]));
    s.set_shading_rate_image(0x3333_0000 as This);
    s.set_quad_mask(0x0001_0000_0001_0001);
    s.set_table_with_layout(false, 2, 0xABCD_1000, Some(0xDEAD_BEEF));
    s.set_view(false, 4, 0x5555_0000, 1024);
    s.set_constants(false, 5, &[10, 20, 30, 40], 1);
    s.set_constants(true, 1, &[99, 88], 0);
    s.set_vertex_buffers(
        1,
        &[VertexView { address: 0x7777_0000, size: 4096, stride: 32 }],
    );
    s.set_index_buffer(Some(&IndexView { address: 0x8888_0000, size: 2048, format: 57 }));
    let rtv = crate::descriptor::RtvRecord::default_zeroed();
    s.set_targets_resolved(&[0x9000], 0x9100, &[rtv], Some(rtv));

    let mut logical = LogicalState::capture_from(&s);
    // Apply additional mutations on the producer side and verify clone_into + apply_to.
    logical.set_constants(false, 5, &[777], 2);
    logical.set_stencil_ref(42);
    logical.set_table_with_layout(false, 2, 0xABCD_1000, None);

    let mut snap = LogicalState::default();
    logical.clone_into(&mut snap);

    let mut dst = Box::<State>::default();
    snap.apply_to(&mut dst);

    assert_eq!(dst.heaps, [0x1111_0000, 0x2222_0000]);
    assert!(dst.topology_set);
    assert_eq!(dst.topology, 4);
    assert_eq!(dst.viewports.len(), 1);
    assert_eq!(dst.viewports[0].Width, 2560.0);
    assert_eq!(dst.scissors.len(), 1);
    assert_eq!(dst.scissors[0].right, 2560);
    assert_eq!(dst.blend, Some([0.25, 0.5, 0.75, 1.0]));
    assert_eq!(dst.stencil, Some(42));
    assert_eq!(dst.depth_bounds, Some([0.1, 0.9]));
    assert_eq!(dst.shading_rate, Some((5, Some([1, 2]))));
    assert_eq!(dst.shading_rate_image, 0x3333_0000);
    assert_eq!(dst.quad_mask, Some(0x0001_0000_0001_0001));
    assert_eq!(dst.table_slots[0][2].table, 0xABCD_1000);
    assert_eq!(dst.table_slots[0][2].described, Described::Transient(0xDEAD_BEEF));
    assert!(matches!(dst.graphics[2], Root::Table(0xABCD_1000)));
    assert!(matches!(dst.graphics[4], Root::View(0x5555_0000, 1024)));
    assert_eq!(dst.root_constants[0][5].as_slice(), &[0, 10, 777, 30, 40]);
    assert_eq!(dst.root_constants[1][1].as_slice(), &[99, 88]);
    assert_eq!(dst.vertex_mask, 1u32 << 1);
    assert_eq!(dst.vertex[1].address, 0x7777_0000);
    assert_eq!(dst.index.address, 0x8888_0000);
    assert!(dst.targets_set);
    assert_eq!(dst.target_handles, vec![0x9000]);
    assert_eq!(dst.depth_handle, 0x9100);
    assert_eq!(dst.target_views.len(), 1);
    assert!(dst.depth_view.is_some());
    assert_ne!(dst.ff_dirty & (FF_TOPOLOGY | FF_TARGETS | FF_VIEWPORTS | FF_SCISSORS | FF_STENCIL), 0);
}
