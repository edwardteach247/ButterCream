use super::*;

fn empty_line() -> Line {
    Line {
        line: Vec::new(),
        side_events: std::collections::VecDeque::new(),
        write_flights: Vec::new(),
        next_write_epoch: 0,
        effects_flights: Vec::new(),
        written: Vec::new(),
        by_copy: Vec::new(),
        poke: false,
        in_hand: Vec::new(),
        pending_by_addr: None,
        wide_pending_writes: std::collections::VecDeque::new(),
        pending_write_count: 0,
    }
}

#[test]
fn queue_flight_ring_spsc_and_hazard_reader_preserve_order() {
    let ring = QueueFlightRing::new();
    assert!(ring.is_empty());
    for i in 1..=12u64 {
        let mut f = dummy_flight(i, 0, i * 10);
        f.lists_count = 3;
        ring.push(Box::new(f));
    }
    assert_eq!(ring.len(), 12);
    assert_eq!(ring.lists(), 36);
    let seen = ring.with_flights(|fs| fs.iter().map(|f| (f.number, f.fence)).collect::<Vec<_>>());
    assert_eq!(seen.len(), 12);
    assert_eq!(seen[0], (1, 10));
    assert_eq!(seen[11], (12, 120));
    for i in 1..=12u64 {
        assert_eq!(ring.peek_head_info(), Some((i, i * 10, false)));
        let popped = ring.pop_head().expect("flight present");
        assert_eq!(popped.number, i);
    }
    assert!(ring.is_empty());
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.lists(), 0);
}

#[test]
fn compute_safe_finished_stays_monotonic_across_out_of_order_queues() {
    // CMP #9 still pending while GFX #10 landed: FINISHED must stay <= 8.
    assert_eq!(compute_safe_finished(10, None, Some(9)), 8);
    // Both #9 (CMP) and #11 (GFX) pending after #10 landed: FINISHED stays <= 8.
    assert_eq!(compute_safe_finished(10, Some(11), Some(9)), 8);
    // CMP #9 finishes while GFX #11 still pending: FINISHED advances cleanly to 10!
    assert_eq!(compute_safe_finished(10, Some(11), None), 10);
    // Both rings empty: FINISHED reaches max_landed = 12.
    assert_eq!(compute_safe_finished(12, None, None), 12);
    // Never exceeds max_landed even if next unlanded has a gap.
    assert_eq!(compute_safe_finished(5, Some(10), None), 5);
}

#[test]
fn note_frame_submitted_advances_last_landed_without_present_ahead() {
    let q = Mutex::new(LandedFrames::new());
    let front = std::sync::atomic::AtomicU64::new(u64::MAX);
    let fin = std::sync::atomic::AtomicU64::new(0);
    let last_landed = std::sync::atomic::AtomicU64::new(0);

    // frame == 0 is a no-op.
    note_frame_submitted_into(&q, &front, &fin, &last_landed, 5, 0);
    assert_eq!(last_landed.load(Ordering::Acquire), 0);
    assert_eq!(front.load(Ordering::Acquire), u64::MAX);

    // Frame 10 submitted at sub 100 while GPU finished == 99 must NOT advance yet.
    fin.store(99, Ordering::SeqCst);
    note_frame_submitted_into(&q, &front, &fin, &last_landed, 100, 10);
    assert_eq!(last_landed.load(Ordering::Acquire), 0);
    assert_eq!(front.load(Ordering::Acquire), 100);

    // Duplicate sub keeps max frame without extra queue entries.
    note_frame_submitted_into(&q, &front, &fin, &last_landed, 100, 11);
    assert_eq!(q.lock().unwrap().pending.len(), 1);

    // Out-of-order sub 105 (frame 12) then sub 102 (frame 11) stay strictly sorted.
    note_frame_submitted_into(&q, &front, &fin, &last_landed, 105, 12);
    note_frame_submitted_into(&q, &front, &fin, &last_landed, 102, 11);
    assert_eq!(front.load(Ordering::Acquire), 100);
    assert_eq!(last_landed.load(Ordering::Acquire), 0);

    // Partial landing advances strictly up to safe_finished (never ahead).
    fin.store(100, Ordering::SeqCst);
    drain_landed_frames_from(&q, &front, &last_landed, 100);
    assert_eq!(last_landed.load(Ordering::Acquire), 11);
    assert_eq!(front.load(Ordering::Acquire), 102);

    // An older landed frame cannot pull last_landed backwards.
    note_frame_submitted_into(&q, &front, &fin, &last_landed, 90, 4);
    assert_eq!(last_landed.load(Ordering::Acquire), 11);

    // Landing 104 does not release sub 105 (frame 12).
    drain_landed_frames_from(&q, &front, &last_landed, 104);
    assert_eq!(last_landed.load(Ordering::Acquire), 11);
    assert_eq!(front.load(Ordering::Acquire), 105);

    // Landing 105 advances to 12 and empties the queue.
    drain_landed_frames_from(&q, &front, &last_landed, 105);
    assert_eq!(last_landed.load(Ordering::Acquire), 12);
    assert_eq!(front.load(Ordering::Acquire), u64::MAX);

    // Already-landed submission advances immediately without enqueueing.
    fin.store(120, Ordering::SeqCst);
    note_frame_submitted_into(&q, &front, &fin, &last_landed, 120, 15);
    assert_eq!(last_landed.load(Ordering::Acquire), 15);
    assert_eq!(front.load(Ordering::Acquire), u64::MAX);

    // Bounded queue coalesces conservatively when saturated (never drops below max_sub).
    for i in 1..=(LANDED_FRAMES_MAX as u64 + 10) {
        note_frame_submitted_into(&q, &front, &fin, &last_landed, 200 + i, 20 + i);
    }
    let len = q.lock().unwrap().pending.len();
    assert_eq!(len, LANDED_FRAMES_MAX);
    // Landing up to 200 + LANDED_FRAMES_MAX + 9 must NOT release the last merged frame.
    let top_sub = 200 + LANDED_FRAMES_MAX as u64 + 10;
    let top_frame = 20 + LANDED_FRAMES_MAX as u64 + 10;
    drain_landed_frames_from(&q, &front, &last_landed, top_sub - 1);
    assert!(last_landed.load(Ordering::Acquire) < top_frame);
    drain_landed_frames_from(&q, &front, &last_landed, top_sub);
    assert_eq!(last_landed.load(Ordering::Acquire), top_frame);
    assert_eq!(front.load(Ordering::Acquire), u64::MAX);
}

fn dummy_flight(number: u64, queue: usize, fence: u64) -> Flight {
    Flight {
        number,
        queue,
        fence,
        marks: Vec::new(),
        groups_of: Vec::new(),
        lists: Vec::new(),
        lists_count: 0,
        order: Vec::new(),
        card: None,
        back: Vec::new(),
        closed: Vec::new(),
        backs: Vec::new(),
        touch: None,
        layers: Vec::new(),
        sent_at: crate::cardzones::Sending::default(),
        effects: false,
        has_land_work: false,
        send_reader_mask: SEND_MASK_ALL,
        waited_other: 0,
    }
}

fn assert_matches_oracle(fifo: &Line, queries: &[(usize, usize, u64)]) {
    let mut oracle = empty_line();
    for item in &fifo.line {
        match item {
            Late::Run(f) => oracle.line.push(Late::Run(dummy_flight(f.number, f.queue, f.fence))),
            Late::Write(at, what, n, mark) => oracle.line.push(Late::Write(*at, *what, *n, *mark)),
            Late::Signal(fence, val) => oracle.line.push(Late::Signal(*fence, *val)),
        }
    }
    oracle.rebuild_pending_writes();
    assert_eq!(fifo.pending_write_count, oracle.pending_write_count);
    assert_eq!(fifo.wide_pending_writes.len(), oracle.wide_pending_writes.len());
    let fifo_keys = fifo.pending_by_addr.as_ref().map_or(0, |m| m.len());
    let oracle_keys = oracle.pending_by_addr.as_ref().map_or(0, |m| m.len());
    assert_eq!(fifo_keys, oracle_keys);
    for &(addr, bytes, target) in queries {
        let mut unsure_fifo = false;
        let mut unsure_oracle = false;
        let res_fifo = fifo.find_pending_write_match(addr, bytes, |v| v >= target, &mut unsure_fifo);
        let res_oracle = oracle.find_pending_write_match(addr, bytes, |v| v >= target, &mut unsure_oracle);
        assert_eq!(res_fifo, res_oracle, "mismatch at ({addr:#x}, {bytes}, target={target})");
        assert_eq!(unsure_fifo, unsure_oracle, "unsure mismatch at ({addr:#x}, {bytes}, target={target})");
    }
}

#[test]
fn fifo_pending_writes_match_rebuild_oracle_and_late_met() {
    use crate::queue::Written;

    let mut line = empty_line();
    let queries = [
        (0x1000, 8, 10),
        (0x1000, 4, 20),
        (0x1004, 4, 30),
        (0x1004, 4, 40),
        (0x2000, 8, 50),
        (0x2000, 8, 100),
        (0x3004, 8, 60), // cross-qword wide write
        (0x4000, 8, 70), // >8B wide write
        (0x6000, 8, 7),  // single-write One -> empty
        (0x5000, 8, 1),  // untouched address
    ];

    let push_flight =
        |line: &mut Line, num: u64, q: usize, fence: u64, writes: &[(usize, Written, usize, u64)]| {
            line.line.push(Late::Run(dummy_flight(num, q, fence)));
            for &(at, what, bytes, mark) in writes {
                line.line.push(Late::Write(at, what, bytes, mark));
                line.push_pending_write(Some((q, fence, mark)), at, what, bytes);
            }
        };
    let drain_prefix = |line: &mut Line, n: usize| {
        let items: Vec<Late> = line.line.drain(..n).collect();
        for item in &items {
            if let Late::Write(at, _, bytes, _) = item {
                line.pop_pending_write(*at, *bytes);
            }
        }
    };

    // Flight 1: single-qword writes (`One`), first colliding dword on 0x1000, and cross-qword wide write.
    push_flight(
        &mut line,
        1,
        0,
        10,
        &[
            (0x6000, Written::Value(7), 8, 7),
            (0x2000, Written::Value(50), 8, 9),
            (0x1000, Written::Value(10), 4, 8),
            (0x3004, Written::Value(60), 8, 10),
        ],
    );
    assert!(matches!(
        line.pending_by_addr.as_ref().unwrap().get(&0x6000),
        Some(PendingSlot::One(_))
    ));
    assert!(matches!(
        line.pending_by_addr.as_ref().unwrap().get(&0x2000),
        Some(PendingSlot::One(_))
    ));
    assert!(matches!(
        line.pending_by_addr.as_ref().unwrap().get(&0x1000),
        Some(PendingSlot::One(_))
    ));
    assert_eq!(line.wide_pending_writes.len(), 1);
    assert_matches_oracle(&line, &queries);

    // Flight 2: collides on qword 0x1000 (`One -> Many`) + >8B wide write.
    push_flight(
        &mut line,
        2,
        1,
        20,
        &[
            (0x1004, Written::Value(30), 4, 15),
            (0x1000, Written::Value(25), 4, 16),
            (0x4000, Written::Value(70), 16, 18),
        ],
    );
    assert!(matches!(
        line.pending_by_addr.as_ref().unwrap().get(&0x1000),
        Some(PendingSlot::Many(dq)) if dq.len() == 3
    ));
    assert_eq!(line.wide_pending_writes.len(), 2);
    assert_matches_oracle(&line, &queries);

    // Flight 3: another collision on 0x1004 + GpuTimestamp on 0x2000 (`One -> Many`).
    push_flight(
        &mut line,
        3,
        0,
        30,
        &[
            (0x1004, Written::Value(40), 4, 25),
            (0x2000, Written::GpuTimestamp, 8, 28),
        ],
    );
    assert_eq!(line.pending_write_count, 9);
    assert_matches_oracle(&line, &queries);

    // Direct `late_met`-equivalent matching checks on colliding, wide, and unsure writes.
    let mut unsure = false;
    assert_eq!(
        line.find_pending_write_match(0x1000, 4, |v| v >= 20, &mut unsure),
        Some(Some((1, 20, 16)))
    );
    assert_eq!(
        line.find_pending_write_match(0x3004, 8, |v| v >= 60, &mut unsure),
        Some(Some((0, 10, 10)))
    );
    assert_eq!(
        line.find_pending_write_match(0x4000, 8, |v| v >= 70, &mut unsure),
        Some(Some((1, 20, 18)))
    );
    let mut unsure_ts = false;
    assert_eq!(
        line.find_pending_write_match(0x2000, 8, |v| v >= 100, &mut unsure_ts),
        None
    );
    assert!(unsure_ts);

    // Drain Flight 1 (1 Run + 4 Writes = 5 items): 0x6000 pops `One -> empty`, 0x1000 pops front of `Many`,
    // 0x2000 pops front of `Many` leaving 1 item, 0x3004 pops front of `wide_pending_writes`.
    drain_prefix(&mut line, 5);
    assert_eq!(line.pending_write_count, 5);
    assert!(line.pending_by_addr.as_ref().unwrap().get(&0x6000).is_none());
    assert_eq!(line.wide_pending_writes.len(), 1);
    assert_matches_oracle(&line, &queries);

    // Drain Flight 2 (1 Run + 3 Writes = 4 items).
    drain_prefix(&mut line, 4);
    assert_eq!(line.pending_write_count, 2);
    assert!(line.wide_pending_writes.is_empty());
    assert_matches_oracle(&line, &queries);

    // Drain Flight 3 (1 Run + 2 Writes = 3 items) -> completely empty, zero leaked entries.
    drain_prefix(&mut line, 3);
    assert!(line.line.is_empty());
    assert_eq!(line.pending_write_count, 0);
    assert!(line.wide_pending_writes.is_empty());
    assert!(line.pending_by_addr.as_ref().is_none_or(|m| m.is_empty()));
    assert_matches_oracle(&line, &queries);

    // Re-inserting after empty returns to zero-alloc `PendingSlot::One`.
    push_flight(&mut line, 4, 0, 40, &[(0x1000, Written::Value(99), 8, 39)]);
    assert!(matches!(
        line.pending_by_addr.as_ref().unwrap().get(&0x1000),
        Some(PendingSlot::One(_))
    ));
    assert_matches_oracle(&line, &queries);
    drain_prefix(&mut line, 2);
    assert_eq!(line.pending_write_count, 0);
    assert!(line.pending_by_addr.as_ref().is_none_or(|m| m.is_empty()));
}

#[test]
fn rdna2_and_rdna4_device_ids_and_env_overrides() {
    assert!(is_rdna2_device(0x73BF)); // RX 6900 XT (Navi 21)
    assert!(is_rdna2_device(0x73DF)); // RX 6700 XT (Navi 22)
    assert!(is_rdna2_device(0x73FF)); // RX 6600 (Navi 23)
    assert!(is_rdna2_device(0x743F)); // RX 6500 XT (Navi 24)
    assert!(!is_rdna2_device(0x744C)); // RX 7900 XTX (RDNA 3)
    assert!(!is_rdna2_device(0x7550)); // RX 9070 XT (RDNA 4)

    assert!(is_rdna4_device(0x7550));
    assert!(is_rdna4_device(0x7590));
    assert!(!is_rdna4_device(0x744C));
    assert!(!is_rdna4_device(0x73BF));

    assert!(parse_env_override(Some("1"), false));
    assert!(!parse_env_override(Some("0"), true));
    assert!(parse_env_override(None, true));
    assert!(!parse_env_override(None, false));
}

#[test]
fn enhanced_barrier_bounds_commands_in_flight() {
    const MARKER: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_SETMARKER;
    const BARRIER: D3D12_AUTO_BREADCRUMB_OP = D3D12_AUTO_BREADCRUMB_OP_BARRIER;
    let history = [
        MARKER,
        D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
        BARRIER,
        MARKER,
        D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT,
        BARRIER,
        MARKER,
        D3D12_AUTO_BREADCRUMB_OP_DISPATCH,
        BARRIER,
    ];
    let markers = [(0, "first".to_owned()), (3, "second".to_owned()), (6, "third".to_owned())];
    let text = in_flight(&history, &markers, 5);
    assert!(text.starts_with(", commands 3..6 between its barriers:"), "{text}");
    assert!(text.contains("command 4 (op 5): second"), "{text}");
    assert!(!text.contains("first") && !text.contains("third"), "{text}");
}

#[test]
fn merge_ask_spans_coalesces_half_open_start_end_ranges() {
    let mut ranges = vec![
        (0x5000_0000usize, 0x5000_2000usize),
        (0x1000_0000, 0x1000_1000),
        (0x1000_1000, 0x1000_3000),
        (0x1000_2000, 0x1000_2800),
        (0x9000_0000, 0x9000_4000),
    ];
    merge_ask_spans(&mut ranges);
    assert_eq!(
        ranges,
        vec![
            (0x1000_0000, 0x1000_3000),
            (0x5000_0000, 0x5000_2000),
            (0x9000_0000, 0x9000_4000),
        ]
    );
}

#[test]
fn gen_containers_o1_clear_wrap_and_dense_drain() {
    let mut set = GenSet::<usize>::default();
    assert!(set.is_empty());
    for i in 1..=64 {
        assert!(set.insert(i * 17));
        assert!(!set.insert(i * 17));
    }
    assert!(set.contains(&(17 * 33)));
    set.epoch = u32::MAX; // force wrap path
    set.clear();
    assert!(set.is_empty());
    assert!(!set.contains(&(17 * 33)));
    assert!(set.insert(17 * 33));
    assert!(set.contains(&(17 * 33)));

    let mut map = GenMap::<usize, u32>::default();
    for i in 0..40 {
        assert_eq!(map.insert(i * 3, i as u32 + 10), None);
    }
    assert_eq!(map.get(&9), Some(&13));
    *map.get_mut(&9).unwrap() = 99;
    assert_eq!(map.get(&9), Some(&99));
    map.epoch = u32::MAX;
    map.reuse();
    assert_eq!(map.get(&9), None);
    assert_eq!(map.insert(9, 77), None);
    assert_eq!(map.get(&9), Some(&77));

    let mut imap = GenIndexMap::<usize, String>::default();
    for i in 0..32 {
        let (v, inserted) = imap.get_or_insert_with(i * 5, || format!("v{i}"));
        assert!(inserted);
        assert_eq!(v, &format!("v{i}"));
        let (_, inserted2) = imap.get_or_insert_with(i * 5, || unreachable!());
        assert!(!inserted2);
    }
    assert_eq!(imap.len(), 32);
    assert_eq!(imap.get(&25).map(String::as_str), Some("v5"));
    imap.epoch = u16::MAX;
    let drained: Vec<_> = imap.drain().collect();
    assert_eq!(drained.len(), 32);
    assert!(imap.is_empty());
    assert_eq!(imap.get(&25), None);
    let (_, inserted) = imap.get_or_insert_with(25, || "fresh".to_string());
    assert!(inserted);
    assert_eq!(imap.get(&25).map(String::as_str), Some("fresh"));
    // Verify reuse + high-collision inserts across epoch wrap keep exact lookups.
    imap.reuse();
    assert!(imap.is_empty());
    assert_eq!(imap.get(&25), None);
    for i in 0..200usize {
        let k = i.wrapping_mul(64) ^ 0x1000_0000;
        let (_, ins) = imap.get_or_insert_with(k, || format!("k{i}"));
        assert!(ins);
    }
    assert_eq!(imap.len(), 200);
    for i in 0..200usize {
        let k = i.wrapping_mul(64) ^ 0x1000_0000;
        assert_eq!(imap.get(&k).map(String::as_str), Some(format!("k{i}").as_str()));
        assert_eq!(imap.get(&(k + 1)), None);
    }
}

#[test]
fn dedup_layout_entry_indices_preserves_order_and_whole_dominance() {
    let whole = crate::barriers::WHOLE;
    let mip0 = [0, 1, 0, 1, 0, 1];
    let mip1 = [1, 1, 0, 1, 0, 1];
    let entries = [
        (1usize, mip0),  // 0: shadowed by 1 (whole)
        (1usize, whole), // 1: kept
        (2usize, mip0),  // 2: shadowed by 4
        (1usize, mip1),  // 3: shadowed by 5
        (2usize, mip0),  // 4: kept
        (1usize, mip1),  // 5: kept
    ];
    let mut seen_whole = GenSet::default();
    let mut seen_sub = GenSet::default();
    let mut keep = Vec::new();
    dedup_layout_entry_indices(entries.iter().copied(), &mut seen_whole, &mut seen_sub, &mut keep);
    let forward: Vec<usize> = keep.into_iter().rev().collect();
    assert_eq!(forward, vec![1, 4, 5]);
}

#[test]
fn list_type_guard_detects_mismatched_command_list_types() {
    assert_eq!(queue_list_type(crate::queues::GRAPHICS), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert_eq!(queue_list_type(crate::queues::COMPUTE), crate::queues::compute_type());
    assert_eq!(queue_list_type_for(crate::queues::GRAPHICS, true), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert_eq!(queue_list_type_for(crate::queues::GRAPHICS, false), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert_eq!(queue_list_type_for(crate::queues::COMPUTE, true), D3D12_COMMAND_LIST_TYPE_COMPUTE);
    // BNT-188: when LARP_COMPUTE_QUEUE=direct (or Intel XeSS-FG auto-defer), host queue
    // COMPUTE is created as DIRECT, so the guard must accept DIRECT lists instead of dropping 100%.
    assert_eq!(queue_list_type_for(crate::queues::COMPUTE, false), D3D12_COMMAND_LIST_TYPE_DIRECT);
    assert!(!mistyped(
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &[D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_DIRECT],
    ));
    assert!(mistyped(
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        &[D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE],
    ));
}

#[test]
fn tail_append_prelude_accepts_only_pure_tail_ops() {
    assert!(!can_tail_append_prelude::<u8>(&[]));
    assert!(can_tail_append_prelude::<u8>(&[PreludeWork::Sync]));
    assert!(can_tail_append_prelude::<u8>(&[
        PreludeWork::TitleBarriers(Vec::new()),
        PreludeWork::VirtSideEffects(Vec::new()),
        PreludeWork::ReadBridges(Vec::new()),
        PreludeWork::Sync,
    ]));
    assert!(!can_tail_append_prelude::<u8>(&[
        PreludeWork::TitleBarriers(Vec::new()),
        PreludeWork::MdeiGather(Vec::new()),
    ]));
    assert!(!can_tail_append_prelude::<u8>(&[PreludeWork::Fills(Vec::new())]));
}

#[test]
fn swap_chain_policy_disables_tearing_when_oversized_and_requests_recreate() {
    let fit = SwapChainPolicy::new((2560, 1440), Some((2560, 1440)), true);
    assert!(!fit.oversized);
    assert!(fit.tearing);
    assert_eq!(fit.resize_action(true, false), ResizeAction::Keep);
    assert_eq!(fit.resize_action(true, true), ResizeAction::Resize);

    let oversized = SwapChainPolicy::new((3840, 2160), Some((2560, 1440)), true);
    assert!(oversized.oversized);
    assert!(!oversized.tearing);
    assert_eq!(oversized.resize_action(true, true), ResizeAction::Recreate);
    assert_eq!(oversized.resize_action(false, true), ResizeAction::Resize);
    assert_eq!(oversized.resize_action(false, false), ResizeAction::Keep);
}

#[test]
fn spare_take_at_least_picks_best_fit_within_ratio() {
    let mut spare: Spare<u32> = Spare::new();
    assert!(spare.give(1, 64 << 10, 16 << 20).is_none());
    assert!(spare.give(2, 256 << 10, 16 << 20).is_none());
    assert!(spare.give(3, 8 << 20, 16 << 20).is_none());
    // 128 KiB picks 256 KiB, not 8 MiB.
    assert_eq!(spare.take_at_least(128 << 10), Some((2, 256 << 10)));
    // 128 KiB does NOT take 8 MiB (> 4x ratio).
    assert_eq!(spare.take_at_least(128 << 10), None);
    // 4 MiB takes 8 MiB.
    assert_eq!(spare.take_at_least(4 << 20), Some((3, 8 << 20)));
}

#[test]
fn watchdog_feed_window_matches_5s_to_60s_bounds() {
    assert!(!should_feed_card_wait_watchdog(std::time::Duration::from_secs(4)));
    assert!(should_feed_card_wait_watchdog(std::time::Duration::from_secs(5)));
    assert!(should_feed_card_wait_watchdog(std::time::Duration::from_secs(30)));
    assert!(should_feed_card_wait_watchdog(std::time::Duration::from_secs(60)));
    assert!(!should_feed_card_wait_watchdog(std::time::Duration::from_secs(61)));
}

#[test]
fn device_removal_advice_gates_tdr_to_timeouts_and_names_nv_heap_exe() {
    assert!(may_be_timeout(None));
    assert!(may_be_timeout(Some(DXGI_DEVICE_HUNG)));
    assert!(may_be_timeout(Some(DXGI_DEVICE_RESET)));
    for non_timeout in [0x887A_0005, 0x887A_0020, 0x887A_0001, 0x8007_000E] {
        assert!(!may_be_timeout(Some(non_timeout)), "{non_timeout:#010X}");
    }

    assert_eq!(nv_heap_removal_note(None, 8192), None);
    let roomy = (Some(1024), NvHeapTarget::Ours(Some(r"C:\larp.exe".to_owned())));
    assert_eq!(nv_heap_removal_note(Some(&roomy), 8192), None);
    let default_small = (None, NvHeapTarget::Ours(Some(r"D:\Games\copy.exe".to_owned())));
    let line = nv_heap_removal_note(Some(&default_small), 8192).unwrap();
    assert!(line.contains("default 512 MiB") && line.contains(r"`D:\Games\copy.exe nv-profile --mb 1024`"));
    let default_large = (Some(768), NvHeapTarget::Ours(None));
    let line2 = nv_heap_removal_note(Some(&default_large), 24_576).unwrap();
    assert!(line2.contains("768 MiB") && line2.contains("--mb 2048") && !line2.contains("larp.exe"));
    let existing = (None, NvHeapTarget::Existing("Other Game".to_owned()));
    let line3 = nv_heap_removal_note(Some(&existing), 8192).unwrap();
    assert!(line3.contains("\"Other Game\"") && !line3.contains("--mb"));
}

#[test]
fn sent_notes_retains_cross_thread_dred_markers_until_removed() {
    let key = 0xDEAD_BEEF_1234usize;
    {
        let mut m = SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner());
        m.entry(key).or_default().push(("dispatch: cs_test".to_owned(), Some((0x1000, 64))));
    }
    {
        let m = SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner());
        let entries = m.get(&key).expect("retained marker present");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, "dispatch: cs_test");
    }
    SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner()).remove(&key);
    assert!(!SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&key));

    // Repeated recycle cycles must not leak entries, and a single list is capped at SENT_NOTES_CAP.
    let key2 = 0xDEAD_BEEF_5678usize;
    for _ in 0..3 {
        push_sent_note(key2, "draw: ps_test".to_owned(), None);
        assert_eq!(SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&key2).map(Vec::len), Some(1));
        remove_sent_notes(key2);
        assert!(!SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&key2));
    }
    {
        let mut m = SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner());
        m.insert(key2, vec![("x".to_owned(), None); SENT_NOTES_CAP]);
    }
    push_sent_note(key2, "overflow".to_owned(), None);
    assert_eq!(
        SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&key2).map(Vec::len),
        Some(SENT_NOTES_CAP)
    );
    remove_sent_notes(key2);
    assert!(!SENT_NOTES.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&key2));
}

#[test]
fn present_vsync_synchronizes_native_and_dlss_only_when_requested() {
    use crate::dlssfg::Generator::*;
    let sync = (1, DXGI_PRESENT(0));
    assert_eq!(parse_present_sync(None, None), PresentSync::Off);
    assert_eq!(parse_present_sync(None, Some("1")), PresentSync::Native);
    assert_eq!(parse_present_sync(Some("1"), None), PresentSync::NativeAndDlss);
    for tearing in [false, true] {
        let imm = (0, present_flags_for(tearing));
        assert_eq!(present_options(PresentSync::Off, None, tearing, false), imm);
        assert_eq!(present_options(PresentSync::Native, None, tearing, false), sync);
        assert_eq!(present_options(PresentSync::NativeAndDlss, None, tearing, false), sync);
        assert_eq!(present_options(PresentSync::Native, Some(Dlss), tearing, false), imm);
        assert_eq!(present_options(PresentSync::NativeAndDlss, Some(Dlss), tearing, false), sync);
        assert_eq!(present_options(PresentSync::NativeAndDlss, Some(Fsr), tearing, false), imm);
        assert_eq!(present_options(PresentSync::Off, Some(Fsr), tearing, true), sync);
    }
}

#[test]
fn heat_haze_env_overrides_runtime_preference() {
    assert!(!parse_heat_haze_stripped(None, true));
    assert!(parse_heat_haze_stripped(None, false));
    assert!(parse_heat_haze_stripped(Some("0"), true));
    assert!(parse_heat_haze_stripped(Some("off"), true));
    assert!(!parse_heat_haze_stripped(Some("1"), false));
}

#[test]
fn watchdog_heartbeat_feeder_increments_heartbeat_and_feed_count() {
    static TEST_HB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let prev_feeder = WATCHDOG_FEEDER.load(Ordering::Acquire);
    let prev_hb = WATCHDOG_HEARTBEAT_ADDR.load(Ordering::Acquire);
    let feeds_before = card_wait_feeds();

    register_watchdog_heartbeat(&TEST_HB);
    // Outside window (4 s, 61 s): no feed.
    maybe_feed_card_wait_watchdog(std::time::Duration::from_secs(4));
    maybe_feed_card_wait_watchdog(std::time::Duration::from_secs(61));
    assert_eq!(TEST_HB.load(Ordering::Relaxed), 0);
    assert_eq!(card_wait_feeds(), feeds_before);

    // Inside window (10 s): feeds heartbeat and increments `card_wait_feeds()`.
    maybe_feed_card_wait_watchdog(std::time::Duration::from_secs(10));
    assert_eq!(TEST_HB.load(Ordering::Relaxed), 1);
    assert_eq!(card_wait_feeds(), feeds_before + 1);

    WATCHDOG_HEARTBEAT_ADDR.store(prev_hb, Ordering::Release);
    WATCHDOG_FEEDER.store(prev_feeder, Ordering::Release);
}

#[test]
fn flight_fg_state_tracks_untagged_streak_and_resets_when_tagged() {
    FLIGHT_UNTAGGED_STREAK.store(0, Ordering::Relaxed);
    let off = encode_current_fg_state(false, false, false, false);
    assert_eq!(larp_core::flight::format_fg_state(off), "off");
    let xefg_tag = encode_current_fg_state(false, true, false, true);
    assert!(larp_core::flight::format_fg_state(xefg_tag).starts_with("xefg:on:"));
    assert!(larp_core::flight::format_fg_state(xefg_tag).ends_with(":tag"));
    let xefg_untag = encode_current_fg_state(false, true, false, false);
    assert!(larp_core::flight::format_fg_state(xefg_untag).contains(":untag1"));
    let dlss_tag = encode_current_fg_state(false, false, true, true);
    assert!(larp_core::flight::format_fg_state(dlss_tag).starts_with("ngx:on:"));
    assert_eq!(FLIGHT_UNTAGGED_STREAK.load(Ordering::Relaxed), 0);
}

#[test]
fn swap_chain_flags_and_tearing_present_args_match_dxgi_contract() {
    let tear = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0;
    let wait = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0;
    assert_eq!(swap_chain_flags(false, false).0, 0);
    assert_eq!(swap_chain_flags(true, false).0, tear);
    assert_eq!(swap_chain_flags(false, true).0, wait);
    assert_eq!(swap_chain_flags(true, true).0, tear | wait);
    assert_eq!(tear | wait, 2112);

    // `ResizeAction::Resize` must preserve tearing when policy still fits the monitor.
    let fit = SwapChainPolicy::new((2560, 1440), Some((2560, 1440)), true);
    assert!(fit.tearing && !fit.oversized);
    assert_eq!(present_options(PresentSync::Off, None, fit.tearing, false), (0, DXGI_PRESENT(512)));
    assert_eq!(present_options(PresentSync::Native, None, fit.tearing, false), (1, DXGI_PRESENT(0)));
    assert_eq!(present_options(PresentSync::NativeAndDlss, None, fit.tearing, false), (1, DXGI_PRESENT(0)));

    // Maximized style bit is stripped on both native Windows and Wine borderless transitions.
    let maximized = (WS_OVERLAPPEDWINDOW | WS_MAXIMIZE | WS_VISIBLE).0 as isize;
    let native = borderless_style(maximized, false);
    assert_eq!(native & (WS_MAXIMIZE.0 as isize), 0);
    assert_eq!(native & (WS_OVERLAPPEDWINDOW.0 as isize), 0);
    assert_eq!(native & (WS_POPUP.0 as isize), 0);
    assert_ne!(native & (WS_VISIBLE.0 as isize), 0);
    let wine = borderless_style(maximized, true);
    assert_eq!(wine & (WS_MAXIMIZE.0 as isize), 0);
    assert_ne!(wine & (WS_POPUP.0 as isize), 0);
}

#[test]
fn uncapped_tearing_fence_gate_honors_waitable_infgpu_reflex_and_fg_guards() {
    // Active ONLY when waitable=off, infgpu=off, gpu_bound_zero_ahead=on, reflex_sleep=off, fg=off.
    assert!(should_use_uncapped_fence_gate(false, false, true, false, false));
    // Suppressed whenever waitable swapchain, infgpu, CPU-bound, Reflex sleep, or FG owns pacing.
    assert!(!should_use_uncapped_fence_gate(true, false, true, false, false));
    assert!(!should_use_uncapped_fence_gate(false, true, true, false, false));
    assert!(!should_use_uncapped_fence_gate(false, false, false, false, false));
    assert!(!should_use_uncapped_fence_gate(false, false, true, true, false));
    assert!(!should_use_uncapped_fence_gate(false, false, true, false, true));

    let saved_last = LAST_PRESENT_GFX_FENCE.swap(0, Ordering::AcqRel);
    let saved_prev = PREV_PRESENT_GFX_FENCE.swap(0, Ordering::AcqRel);
    record_present_gfx_fence(0);
    assert_eq!(LAST_PRESENT_GFX_FENCE.load(Ordering::Acquire), 0);
    assert_eq!(PREV_PRESENT_GFX_FENCE.load(Ordering::Acquire), 0);
    record_present_gfx_fence(10);
    assert_eq!(LAST_PRESENT_GFX_FENCE.load(Ordering::Acquire), 10);
    assert_eq!(PREV_PRESENT_GFX_FENCE.load(Ordering::Acquire), 0);
    record_present_gfx_fence(20);
    assert_eq!(LAST_PRESENT_GFX_FENCE.load(Ordering::Acquire), 20);
    assert_eq!(PREV_PRESENT_GFX_FENCE.load(Ordering::Acquire), 10);
    LAST_PRESENT_GFX_FENCE.store(saved_last, Ordering::Release);
    PREV_PRESENT_GFX_FENCE.store(saved_prev, Ordering::Release);
}

#[test]
fn borderless_reassert_idempotency_and_focus_tearing_gate() {
    let mon = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
    let exact = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
    let short = RECT { left: 0, top: 0, right: 2560, bottom: 1439 };
    let drifted = RECT { left: 1, top: 0, right: 2560, bottom: 1440 };
    let native_ok = WS_VISIBLE.0 as isize;
    let wine_ok = (WS_VISIBLE | WS_POPUP).0 as isize;
    let framed = (WS_VISIBLE | WS_OVERLAPPEDWINDOW).0 as isize;
    let maximized = (WS_VISIBLE | WS_MAXIMIZE).0 as isize;

    assert!(borderless_already_exact(exact, mon, 0, native_ok, false));
    assert!(!borderless_already_exact(drifted, mon, 0, native_ok, false));
    assert!(!borderless_already_exact(exact, mon, 0, framed, false));
    assert!(!borderless_already_exact(exact, mon, 0, maximized, false));
    assert!(borderless_already_exact(short, mon, 1, native_ok, false));
    assert!(!borderless_already_exact(exact, mon, 1, native_ok, false));
    assert!(!borderless_already_exact(exact, mon, 0, native_ok, true));
    assert!(borderless_already_exact(exact, mon, 0, wine_ok, true));

    assert_eq!(focus_from_message(WM_ACTIVATEAPP, 1), Some(true));
    assert_eq!(focus_from_message(WM_ACTIVATEAPP, 0), Some(false));
    assert_eq!(focus_from_message(WM_ACTIVATE, WA_ACTIVE as usize), Some(true));
    assert_eq!(focus_from_message(WM_ACTIVATE, WA_INACTIVE as usize), Some(false));
    assert_eq!(focus_from_message(WM_ACTIVATE, (1 << 16) | WA_ACTIVE as usize), Some(false));
    assert_eq!(focus_from_message(WM_SETFOCUS, 0), Some(true));
    assert_eq!(focus_from_message(WM_KILLFOCUS, 0), Some(false));
    assert_eq!(focus_from_message(WM_SIZE, 0), None);

    assert!(focus_effective(true, 100, 1000));
    assert!(focus_effective(false, 100, 100 + FOCUS_LOSS_DEBOUNCE_MS - 1));
    assert!(!focus_effective(false, 100, 100 + FOCUS_LOSS_DEBOUNCE_MS));
    assert!(!focus_effective(false, 0, 100));

    assert_eq!(parse_tearing_mode(None), TearingMode::Auto);
    assert_eq!(parse_tearing_mode(Some("auto")), TearingMode::Auto);
    assert_eq!(parse_tearing_mode(Some("0")), TearingMode::Off);
    assert_eq!(parse_tearing_mode(Some("off")), TearingMode::Off);
    assert_eq!(parse_tearing_mode(Some("1")), TearingMode::Force);
    assert_eq!(parse_tearing_mode(Some("on")), TearingMode::Force);

    assert!(tearing_allowed_for(TearingMode::Auto, true, true));
    assert!(!tearing_allowed_for(TearingMode::Auto, true, false));
    assert!(!tearing_allowed_for(TearingMode::Auto, false, true));
    assert!(tearing_allowed_for(TearingMode::Force, true, false));
    assert!(!tearing_allowed_for(TearingMode::Force, false, true));
    assert!(!tearing_allowed_for(TearingMode::Off, true, true));

    assert_ne!(WM_APP_REFOCUS, WM_APP_BORDERLESS);
    assert_ne!(WM_APP_REFOCUS, WM_APP_WINDOWED);
    assert_ne!(WM_APP_REFOCUS, crate::display_awake::WM_APP_DISPLAY_AWAKE);

    // `W14A-12`: XeSS tearing coordination never emits ALLOW_TEARING on a non-tearing swapchain.
    assert!(!allow_tearing_with_xess(true, true, false));
    assert!(allow_tearing_with_xess(true, true, true));
    assert!(allow_tearing_with_xess(true, false, false));
    assert!(!allow_tearing_with_xess(false, true, true));
    assert!(!present_tearing_allowed(false, true, false, true));
    assert!(!present_tearing_allowed(true, true, true, false));
    assert!(present_tearing_allowed(true, true, true, true));
    assert!(!present_tearing_allowed(true, false, false, true));

    // `cardmem::amd_aperture_tight()` lowers in-flight cap without full drain.
    assert_eq!(effective_late_most(2048, false, true), 2048);
    assert_eq!(effective_late_most(2048, true, true), 256);
    assert_eq!(effective_late_most(128, true, true), 128);
    assert_eq!(effective_late_most(2048, true, false), 2048);

    // Private registered display-mode messages reject stray external 0x804D / missing nonce / wrong HWND.
    let tok = mode_msg_token();
    assert_ne!(tok, 0);
    let msg_b = wm_app_borderless();
    let msg_w = wm_app_windowed();
    let msg_r = wm_app_refocus();
    assert_ne!(msg_b, msg_w);
    assert_ne!(msg_b, msg_r);
    assert_ne!(msg_w, msg_r);
    assert!(!is_trusted_display_msg(1, 1, WM_APP_WINDOWED, 0, msg_w, tok));
    assert!(!is_trusted_display_msg(1, 1, msg_w, 0, msg_w, tok));
    assert!(!is_trusted_display_msg(1, 1, msg_w, tok ^ 1, msg_w, tok));
    assert!(!is_trusted_display_msg(2, 1, msg_w, tok, msg_w, tok));
    assert!(!is_trusted_display_msg(0, 0, msg_w, tok, msg_w, tok));
    assert!(is_trusted_display_msg(1, 1, msg_w, tok, msg_w, tok));

    // `W14A-4`: `DepthReadState::local_layout` prefers newest whole vs partial sequence.
    let mut dr = DepthReadState::default();
    dr.whole.insert(0x100, (1, crate::barriers::LAYOUT_GENERIC_READ));
    assert_eq!(dr.local_layout(0x100, 0), Some(crate::barriers::LAYOUT_GENERIC_READ));
    assert_eq!(dr.local_layout(0x100, 3), Some(crate::barriers::LAYOUT_GENERIC_READ));
    dr.partial.insert((0x100, 2), (2, crate::barriers::LAYOUT_DIRECT_GENERIC_READ));
    assert_eq!(dr.local_layout(0x100, 2), Some(crate::barriers::LAYOUT_DIRECT_GENERIC_READ));
    assert_eq!(dr.local_layout(0x100, 0), Some(crate::barriers::LAYOUT_GENERIC_READ));
    dr.whole.insert(0x100, (3, crate::barriers::LAYOUT_COMMON));
    assert_eq!(dr.local_layout(0x100, 2), Some(crate::barriers::LAYOUT_COMMON));
    assert_eq!(dr.local_layout(0x200, 0), None);
}

#[test]
fn deferred_cbv_fill_filter_matches_only_non_empty_table_and_root_fills() {
    assert!(is_deferred_cbv_fill(StepFrom::FillTable, 64));
    assert!(is_deferred_cbv_fill(StepFrom::FillRoot, 16));
    assert!(!is_deferred_cbv_fill(StepFrom::FillTable, 0));
    assert!(!is_deferred_cbv_fill(StepFrom::FillRoot, 0));
    for other in [
        StepFrom::CopyRegion,
        StepFrom::CopyResource,
        StepFrom::FillUpload,
        StepFrom::FillFootprint,
        StepFrom::FillGather,
    ] {
        assert!(!is_deferred_cbv_fill(other, 64));
    }
}

#[test]
fn copy_ahead_split_preserves_same_buffer_order_and_separates_tiers() {
    use crate::shadow::InflightRead;
    // Same buffer (0xA) has Disjoint followed by Reader([110, 0]): both promote to Reader.
    // Buffer 0xB is Disjoint -> stays Disjoint.
    // Buffer 0xC has Reader([115, 0]) then Ahead -> both promote to Ahead, and ahead_reader keeps 115.
    let items = [
        (0xA, InflightRead::None),
        (0xB, InflightRead::None),
        (0xA, InflightRead::Fences([110, 0])),
        (0xC, InflightRead::Fences([115, 5])),
        (0xC, InflightRead::Ahead),
    ];
    let (tiers, reader_need, ahead_reader) = assign_copy_tiers(&items);
    assert_eq!(
        tiers,
        vec![CopyTier::Reader, CopyTier::Disjoint, CopyTier::Reader, CopyTier::Ahead, CopyTier::Ahead]
    );
    assert_eq!(reader_need, [110, 0]);
    assert_eq!(ahead_reader, [115, 5]);

    // Reader([110, 0]) strictly earlier than Ahead([149, 20]) -> 3 batches with diff waits.
    let steps = plan_copy_batches(true, true, true, [110, 0], [149, 20]);
    assert_eq!(
        steps,
        vec![
            CopyBatchStep { disjoint: true, reader: false, ahead: false, waits: [0, 0] },
            CopyBatchStep { disjoint: false, reader: true, ahead: false, waits: [110, 0] },
            CopyBatchStep { disjoint: false, reader: false, ahead: true, waits: [149, 20] },
        ]
    );

    // Reader([110, 20]) strictly earlier than Ahead([149, 20]) -> second batch drops redundant compute wait 20.
    let steps2 = plan_copy_batches(false, true, true, [110, 20], [149, 20]);
    assert_eq!(
        steps2,
        vec![
            CopyBatchStep { disjoint: false, reader: true, ahead: false, waits: [110, 20] },
            CopyBatchStep { disjoint: false, reader: false, ahead: true, waits: [149, 0] },
        ]
    );

    // Incomparable waits across queues -> merged into one batch with element-wise max.
    let steps3 = plan_copy_batches(true, true, true, [151, 5], [149, 20]);
    assert_eq!(
        steps3,
        vec![
            CopyBatchStep { disjoint: true, reader: false, ahead: false, waits: [0, 0] },
            CopyBatchStep { disjoint: false, reader: true, ahead: true, waits: [151, 20] },
        ]
    );

    // No active waits -> single unwaited batch.
    let steps4 = plan_copy_batches(true, true, true, [0, 0], [0, 0]);
    assert_eq!(
        steps4,
        vec![CopyBatchStep { disjoint: true, reader: true, ahead: true, waits: [0, 0] }]
    );

    // Only reader wait active (no ahead needed) -> disjoint + reader with exact fence.
    let steps5 = plan_copy_batches(true, true, false, [110, 0], [0, 0]);
    assert_eq!(
        steps5,
        vec![
            CopyBatchStep { disjoint: true, reader: false, ahead: false, waits: [0, 0] },
            CopyBatchStep { disjoint: false, reader: true, ahead: false, waits: [110, 0] },
        ]
    );
}

#[test]
fn queue_flight_ring_with_flights_diag_nested_does_not_deadlock() {
    let r0 = QueueFlightRing::new();
    let r1 = QueueFlightRing::new();
    let seen = r0.with_flights_diag(|gfx| r1.with_flights_diag(|cmp| (gfx.len(), cmp.len())));
    assert_eq!(seen, Some(Some((0, 0))));
    let _held = r0.diag_lock.lock().unwrap();
    assert_eq!(r0.with_flights_diag(|gfx| gfx.len()), None);
}

#[test]
fn all_subresources_ignores_trailing_fields() {
    assert!(is_all_subresources(crate::barriers::WHOLE));
    assert!(is_all_subresources([u32::MAX, 0, 1, 2, 1, 1]));
    assert!(!is_all_subresources([u32::MAX, 1, 0, 0, 0, 0]));
    assert!(!is_all_subresources([0, 0, 0, 0, 0, 0]));
    assert!(!is_all_subresources([0, 1, 0, 1, 0, 1]));
}

#[test]
fn plane_slot_pool_spills_to_overflow_and_plans_single_rebind() {
    let pool = std::sync::Arc::new(PlaneSlotPool::new(3));
    assert_eq!(pool.available(), 3);
    let mut overflow_asked = None;
    let (lease, overflow_count, err) = pool.acquire_plan(5, |n| {
        assert_eq!(pool.available(), 0, "pool mutex must be released before make_overflow");
        overflow_asked = Some(n);
        Ok::<_, ()>(42u32)
    });
    assert_eq!((overflow_asked, overflow_count, err), (Some(2), 2, None));
    assert_eq!(lease.slots, vec![0, 1, 2]);
    assert_eq!(lease.overflow, Some(42));

    let mut initial_binds = Vec::new();
    let mut draws = Vec::new();
    plan_plane_pass_draws(
        1..2,
        2..7,
        &lease.slots,
        overflow_count,
        |h| initial_binds.push(h),
        |s, m, p| draws.push((s, m, p)),
    );
    assert_eq!(initial_binds, vec![PlaneInitialHeap::Primary]);
    assert_eq!(
        draws,
        vec![
            (1, 2, PlaneDrawSlot::Primary(0)),
            (1, 3, PlaneDrawSlot::Primary(1)),
            (1, 4, PlaneDrawSlot::Primary(2)),
            (1, 5, PlaneDrawSlot::Overflow { slot: 0, rebind: true }),
            (1, 6, PlaneDrawSlot::Overflow { slot: 1, rebind: false }),
        ]
    );

    let mut only_over_init = Vec::new();
    let mut only_over = Vec::new();
    plan_plane_pass_draws(
        0..1,
        0..2,
        &[],
        2,
        |h| only_over_init.push(h),
        |s, m, p| only_over.push((s, m, p)),
    );
    assert_eq!(only_over_init, vec![PlaneInitialHeap::Overflow]);
    assert_eq!(
        only_over,
        vec![
            (0, 0, PlaneDrawSlot::Overflow { slot: 0, rebind: false }),
            (0, 1, PlaneDrawSlot::Overflow { slot: 1, rebind: false }),
        ]
    );

    drop(lease);
    // If no submission is active in the test harness, slots return immediately;
    // if another test left STARTED > FINISHED, bury wouldn't have run yet.
    assert!(pool.available() == 3 || STARTED.load(Ordering::Relaxed) > FINISHED.load(Ordering::Relaxed));
}

#[test]
fn copy_tier_rt_boundaries_require_unwaited_launch() {
    use crate::queues::{COMPUTE, GRAPHICS};
    // Wait-only RT boundaries never leave unwaited async launches.
    assert!(!rt_boundaries_leave_unwaited_launch(false, true, false, GRAPHICS, false));
    assert!(!rt_boundaries_leave_unwaited_launch(false, true, true, COMPUTE, true));
    // Launched on dedicated buildq, already waited on GRAPHICS before final signal.
    assert!(!rt_boundaries_leave_unwaited_launch(true, false, false, GRAPHICS, false));
    // Launched on dedicated buildq, still unwaited on GRAPHICS -> fail closed.
    assert!(rt_boundaries_leave_unwaited_launch(true, true, false, GRAPHICS, false));
    assert!(rt_boundaries_leave_unwaited_launch(true, true, false, GRAPHICS, true));
    // Unified COMPUTE queue: FIFO covers already-launched work, but deferred (not-yet-executed)
    // launches must fail closed until submitted onto Host.queues[COMPUTE].
    assert!(!rt_boundaries_leave_unwaited_launch(true, true, false, COMPUTE, true));
    assert!(rt_boundaries_leave_unwaited_launch(true, true, true, COMPUTE, true));
    // Separate COMPUTE queue with unwaited launch -> fail closed.
    assert!(rt_boundaries_leave_unwaited_launch(true, true, false, COMPUTE, false));
}

#[test]
fn copy_batch_required_fence_skips_unreferenced_trailing_tiers() {
    let batches = [(11u64, "reader_only"), (12u64, "ahead_only")];
    // Neither trailing batch is referenced -> wait only on floor (Disjoint = 10).
    assert_eq!(required_copy_fence_for_batches(10, &batches, |_| false), 10);
    // Only Reader (11) referenced -> skip Ahead (12).
    assert_eq!(required_copy_fence_for_batches(10, &batches, |&s| s == "reader_only"), 11);
    // Ahead (12) referenced -> wait on 12 (transitively covers 11 and 10).
    assert_eq!(required_copy_fence_for_batches(10, &batches, |&s| s == "ahead_only"), 12);
    // Floor already above batch 11 -> never drops below floor.
    assert_eq!(required_copy_fence_for_batches(11, &batches, |_| false), 11);

    // Tracker resets trailing batches when an untracked/required fence advances copy_queued.
    let mut tracker = CopyFenceTracker::new(10);
    tracker.note_skippable(11, Vec::new());
    tracker.sync_floor(11);
    assert_eq!(tracker.trailing.len(), 1);
    tracker.sync_floor(12);
    assert_eq!(tracker.floor, 12);
    assert!(tracker.trailing.is_empty());
    tracker.note_skippable(13, Vec::new());
    tracker.note_required(14);
    assert_eq!(tracker.floor, 14);
    assert!(tracker.trailing.is_empty());

    // Slab zero-fill flushed before trailing batches updates floor without
    // defeating subsequent skippable Reader/Ahead batches.
    let mut z_tracker = CopyFenceTracker::new(20);
    z_tracker.note_required(21); // flush_slab_zeros fence
    z_tracker.note_skippable(22, Vec::new()); // trailing skippable batch
    z_tracker.sync_floor(22);
    assert_eq!(z_tracker.floor, 21);
    assert_eq!(z_tracker.trailing.len(), 1);
    let req = required_copy_fence_for_batches(z_tracker.floor, &[(22, "other")], |&s| s == "mine");
    assert_eq!(req.max(21), 21, "slab zero fence at 21 must not force wait on trailing batch 22");
}

#[test]
fn route_pieces_fresh_to_stream_honors_dual_queue_and_kill_switch() {
    assert!(route_pieces_fresh_to_stream(true, true, true));
    assert!(!route_pieces_fresh_to_stream(false, true, true));
    assert!(!route_pieces_fresh_to_stream(true, false, true));
    assert!(!route_pieces_fresh_to_stream(true, true, false));
    assert!(parse_env_override(None, true));
    assert!(!parse_env_override(None, false));
    assert!(!parse_env_override(Some("0"), true));
    assert!(!parse_env_override(Some("off"), true));
    assert!(parse_env_override(Some("1"), true));
    assert!(parse_env_override(Some("1"), false));
}

#[test]
fn scoped_send_tracker_monotonic_per_kind_and_deferred_in_pre() {
    use crate::queues::{SEND_EVENT_TEXTURES, SEND_MIP_HANDLES, SEND_TILES};
    let t = ScopedSendTracker::new();
    assert_eq!(t.pending_mask(), 0);
    assert_eq!(t.required_gfx_fence(SEND_MASK_ALL, true), 0);

    // `deferred_in_pre == true` does NOT call `mark_pending`, so `sends_signal` sees 0.
    assert_eq!(t.take_pending_mask(), 0);
    // Deferred `PreBatch` publishes `SEND_MIP_HANDLES` at `pre_fence = 12`.
    t.publish_gfx_fence(ScopedSendTracker::effective_mask(SEND_MIP_HANDLES, true), 12);
    assert_eq!(t.gfx_generation(SEND_MIP_HANDLES), 1);
    assert_eq!(t.gfx_generation(SEND_TILES), 0);
    // Pure buffer/tile compute reader skips unrelated `SEND_MIP_HANDLES` fence.
    assert_eq!(t.required_gfx_fence(SEND_MASK_BUFFERS_AND_TILES, true), 0);
    // Bindless texture reader waits strictly on `12`.
    assert_eq!(t.required_gfx_fence(SEND_MASK_BINDLESS_TEXTURES, true), 12);

    // Out-of-order / smaller fence publication must remain monotonic and not bump gen.
    t.publish_gfx_fence(SEND_BIT_MIP_HANDLES, 10);
    assert_eq!(t.required_gfx_fence(SEND_BIT_MIP_HANDLES, true), 12);
    assert_eq!(t.gfx_generation(SEND_MIP_HANDLES), 1);
    t.publish_gfx_fence(SEND_BIT_MIP_HANDLES, 12);
    assert_eq!(t.gfx_generation(SEND_MIP_HANDLES), 1);
    t.publish_gfx_fence(SEND_BIT_MIP_HANDLES, 19);
    assert_eq!(t.required_gfx_fence(SEND_BIT_MIP_HANDLES, true), 19);
    assert_eq!(t.gfx_generation(SEND_MIP_HANDLES), 2);

    // Immediate (`!deferred_in_pre`) `SEND_EVENT_TEXTURES` + `SEND_TILES` set only their bits.
    t.mark_pending(SEND_EVENT_TEXTURES, true);
    t.mark_pending(SEND_TILES, true);
    let mask = t.take_pending_mask();
    assert_eq!(mask, SEND_BIT_EVENT_TEXTURES | SEND_BIT_TILES);
    assert_eq!(t.take_pending_mask(), 0);
    t.publish_gfx_fence(mask, 25);
    assert_eq!(t.required_gfx_fence(SEND_BIT_READBACK | SEND_BIT_COPIES, true), 0);
    assert_eq!(t.required_gfx_fence(SEND_BIT_TILES, true), 25);
    assert_eq!(t.required_gfx_fence(SEND_BIT_OBJECT_TEXTURES, true), 0);
    assert_eq!(t.required_gfx_fence(SEND_BIT_EVENT_TEXTURES, true), 25);
    assert_eq!(t.required_gfx_fence(SEND_MASK_ALL, true), 25);
}

#[test]
fn scoped_send_compute_reader_gating_no_missed_waits_and_kill_switch() {
    use crate::queues::{
        SEND_COPIES, SEND_EVENT_TEXTURES, SEND_MIP_HANDLES, SEND_OBJECT_TEXTURES, SEND_TILES,
    };

    // Barrier-only / empty compute submission touches no send kind.
    let empty = compute_send_mask(ComputeSendInputs::default());
    assert_eq!(empty, 0);
    // Pure root-buffer compute dispatch waits on buffers/tiles, not textures or placed RT.
    let buf_only = compute_send_mask(ComputeSendInputs { has_gpu_commands: true, ..Default::default() });
    assert_eq!(buf_only, SEND_MASK_BUFFERS_AND_TILES);
    // Named-texture-only compute (no view heap) includes object textures + placed RT, not event/mip.
    let named_only =
        compute_send_mask(ComputeSendInputs { has_named_textures: true, ..Default::default() });
    assert_eq!(named_only, SEND_BIT_OBJECT_TEXTURES | SEND_BIT_PLACED_RT);
    // View-heap compute covers all bindless textures + placed RT.
    let heap = compute_send_mask(ComputeSendInputs { uses_view_heap: true, ..Default::default() });
    assert_eq!(heap, SEND_MASK_BINDLESS_TEXTURES | SEND_BIT_PLACED_RT);
    // RT, queue jobs, card, own, and readbacks fail closed to SEND_MASK_ALL.
    for inputs in [
        ComputeSendInputs { has_rt: true, ..Default::default() },
        ComputeSendInputs { has_queue_job: true, ..Default::default() },
        ComputeSendInputs { has_card: true, ..Default::default() },
        ComputeSendInputs { own: true, ..Default::default() },
        ComputeSendInputs { has_readback_or_backs: true, ..Default::default() },
    ] {
        assert_eq!(compute_send_mask(inputs), SEND_MASK_ALL);
    }

    let t = ScopedSendTracker::new();
    // Flight 10: view-heap compute reader (frame 100).
    t.publish_compute_reader(heap | buf_only, 10, 100, true, false, true);
    // Flight 11: pure buffer dispatch (no view heap, no named textures, frame 102).
    t.publish_compute_reader(buf_only, 11, 102, false, false, true);
    // Flight 12: named-texture-only compute (no view heap, frame 105).
    t.publish_compute_reader(named_only, 12, 105, false, false, true);

    // `SEND_EVENT_TEXTURES` / `SEND_MIP_HANDLES` stop at Flight 10 (not 12).
    assert_eq!(t.required_compute_fence(SEND_EVENT_TEXTURES, true), (10, false));
    assert_eq!(t.required_compute_fence(SEND_MIP_HANDLES, true), (10, false));
    // `SEND_TILES` / `SEND_COPIES` stop at Flight 11 (not 12).
    assert_eq!(t.required_compute_fence(SEND_TILES, true), (11, false));
    assert_eq!(t.required_compute_fence(SEND_COPIES, true), (11, false));
    // `SEND_OBJECT_TEXTURES` sees Flight 12 (`bindless` stays at 10).
    assert_eq!(t.required_compute_fence(SEND_OBJECT_TEXTURES, true), (12, false));
    assert_eq!(t.bindless_compute_fence(), 10);

    // Per-kind active compute reader window (`window = 4`): at frame 105, Flight 10
    // (frame 100) has expired while Flight 11 (frame 102, buffers/tiles) and Flight 12
    // (frame 105, object textures + placed RT) remain active.
    let active_105 = t.active_compute_reader_mask(105, 4, true);
    assert_eq!(active_105, buf_only | named_only);
    assert!(!pre_needs_compute_split(SEND_BIT_MIP_HANDLES | SEND_BIT_EVENT_TEXTURES, active_105));
    assert!(pre_needs_compute_split(SEND_BIT_OBJECT_TEXTURES, active_105));
    assert!(pre_needs_compute_split(SEND_BIT_COPIES, active_105));
    // Once all compute readers age out (> 4 frames), zero pre_marked splits fire.
    assert_eq!(t.active_compute_reader_mask(110, 4, true), 0);
    assert!(!pre_needs_compute_split(SEND_MASK_ALL, t.active_compute_reader_mask(110, 4, true)));
    // With `scoped = false`, any recently active compute reader fails closed to SEND_MASK_ALL.
    assert_eq!(t.active_compute_reader_mask(105, 4, false), SEND_MASK_ALL);

    // Narrowing `SEND_OBJECT_TEXTURES` past Flight 12 when Flight 12 does not name `tex_A`.
    let flights_disjoint = [(10u64, heap, Some(false)), (11, buf_only, Some(false)), (12, named_only, Some(false))];
    assert_eq!(select_scoped_texture_wait(&flights_disjoint, 10, 12, |&x| x), None);
    // When Flight 12 names `tex_A`, must wait on 12 with `named = true`.
    let flights_hit = [(10u64, heap, Some(false)), (12, named_only, Some(true))];
    assert_eq!(select_scoped_texture_wait(&flights_hit, 10, 12, |&x| x), Some((12, true)));
    // When Flight 12 has unknown touch (`None`), fail closed to `(12, true)`.
    let flights_unknown = [(12u64, named_only, None)];
    assert_eq!(select_scoped_texture_wait(&flights_unknown, 10, 12, |&x| x), Some((12, true)));
    // When Flight 12 is not yet in the ring (`max_seen < obj_fence`), fail closed to `(12, false)`.
    let flights_missing = [(10u64, heap, Some(false))];
    assert_eq!(select_scoped_texture_wait(&flights_missing, 10, 12, |&x| x), Some((12, false)));

    // Kill-switch (`scoped = false`) widens `mark_pending`, `required_gfx_fence`,
    // `required_compute_fence`, and `publish_compute_reader` to all kinds.
    t.mark_pending(SEND_MIP_HANDLES, false);
    assert_eq!(t.take_pending_mask(), SEND_MASK_ALL);
    t.publish_gfx_fence(SEND_BIT_MIP_HANDLES, 40);
    assert_eq!(t.required_gfx_fence(0, false), 40);
    assert_eq!(t.required_compute_fence(SEND_EVENT_TEXTURES, false), (12, false));
    t.publish_compute_reader(0, 15, 106, false, false, false);
    assert_eq!(t.required_compute_fence(SEND_EVENT_TEXTURES, true), (15, false));
    assert_eq!(t.bindless_compute_fence(), 15);
    assert_eq!(t.active_compute_reader_mask(106, 4, true), SEND_MASK_ALL);
}

#[test]
fn send_all_unknown_touch_marks_why_send_and_no_global_bypass() {
    use crate::queues::{SEND_EVENT_TEXTURES, SEND_TILES};
    let t = ScopedSendTracker::new();
    t.publish_compute_reader(0, 7, 50, false, true, true);
    assert_eq!(t.required_compute_fence(SEND_EVENT_TEXTURES, true), (7, true));
    assert_eq!(t.required_compute_fence(SEND_TILES, true), (7, true));
    assert_eq!(t.unknown_compute_fence(), 7);
    assert_eq!(t.active_compute_reader_mask(50, 4, true), SEND_MASK_ALL);
    // Out-of-range kind fails closed to SEND_MASK_ALL.
    assert_eq!(ScopedSendTracker::effective_mask(99, true), SEND_MASK_ALL);
    assert_eq!(t.required_compute_fence(99, true), (7, true));
}

#[test]
fn present_overlay_fold_gate_preserves_hudless_captures_fg_and_two_plane() {
    // Common 1440p single-plane present with F9/F10 visible folds cleanly.
    assert!(can_fold_present_overlay(true, true, false, false, false, false, true, true, false));
    // Every safety exclusion disables folding immediately.
    assert!(!can_fold_present_overlay(false, true, false, false, false, false, true, true, false));
    assert!(!can_fold_present_overlay(true, false, false, false, false, false, true, true, false));
    assert!(!can_fold_present_overlay(true, true, true, false, false, false, true, true, false));
    assert!(!can_fold_present_overlay(true, true, false, true, false, false, true, true, false));
    assert!(!can_fold_present_overlay(true, true, false, false, true, false, true, true, false));
    assert!(!can_fold_present_overlay(true, true, false, false, false, true, true, true, false));
    assert!(!can_fold_present_overlay(true, true, false, false, false, false, false, true, false));
    assert!(!can_fold_present_overlay(true, true, false, false, false, false, true, false, false));
    assert!(!can_fold_present_overlay(true, true, false, false, false, false, true, true, true));
}

#[test]
fn present_scene_srv_allowed_gates_formats_and_casts() {
    let ok = D3D12_RESOURCE_FLAG_NONE;
    let deny = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;

    // Exact swapchain formats pass when DENY_SHADER_RESOURCE is clear.
    assert!(present_scene_srv_allowed(ok, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, &[]));
    assert!(present_scene_srv_allowed(ok, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, &[]));
    assert!(present_scene_srv_allowed(ok, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, &[]));
    assert!(!present_scene_srv_allowed(deny, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, &[]));

    // Matching TYPELESS families pass; mismatched TYPELESS families fail.
    assert!(present_scene_srv_allowed(ok, DXGI_FORMAT_B8G8R8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM, &[]));
    assert!(present_scene_srv_allowed(ok, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, &[]));
    assert!(present_scene_srv_allowed(ok, DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM, &[]));
    assert!(present_scene_srv_allowed(ok, DXGI_FORMAT_R16G16B16A16_TYPELESS, DXGI_FORMAT_R16G16B16A16_FLOAT, &[]));
    assert!(!present_scene_srv_allowed(ok, DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_B8G8R8A8_UNORM, &[]));

    // Concrete _SRGB requires explicit castable format list entry for swap_format.
    assert!(!present_scene_srv_allowed(ok, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, DXGI_FORMAT_B8G8R8A8_UNORM, &[]));
    assert!(present_scene_srv_allowed(
        ok,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        DXGI_FORMAT_B8G8R8A8_UNORM,
        &[DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32],
    ));
    assert!(!present_scene_srv_allowed(
        ok,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        &[DXGI_FORMAT_B8G8R8A8_UNORM.0 as u32],
    ));
    assert!(present_scene_srv_allowed(
        ok,
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        &[DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32],
    ));
}

#[test]
fn send_group_step_skips_empty_execs_and_duplicate_signals_while_fencing_jobs() {
    // Non-empty range always executes and signals.
    assert_eq!(send_group_step(0, 3, false, true), (true, true));
    assert_eq!(send_group_step(3, 5, false, true), (true, true));
    // Empty range with a prior fence and no intervening QueueJob skips both exec and signal.
    assert_eq!(send_group_step(0, 0, false, true), (false, false));
    assert_eq!(send_group_step(3, 3, false, true), (false, false));
    // Empty range after a QueueJob skips exec(&[]) but still signals after the job.
    assert_eq!(send_group_step(3, 3, true, true), (false, true));
    // Very first submission with no prior fence ever still signals without exec(&[]).
    assert_eq!(send_group_step(0, 0, false, false), (false, true));
}

#[test]
fn send_group_rt_step_reuses_prior_fence_on_empty_end_and_signals_launches() {
    // Non-empty cut for end or launch executes and signals.
    assert_eq!(send_group_rt_step(0, 2, true, false, false, true), (true, true));
    assert_eq!(send_group_rt_step(0, 2, false, true, false, true), (true, true));
    // Wait-only RT boundary executes without signalling.
    assert_eq!(send_group_rt_step(0, 2, false, false, false, true), (true, false));
    assert_eq!(send_group_rt_step(2, 2, false, false, true, true), (false, false));
    // Empty end cut without launch reuses prior fence unless a prior job/wait-exec needs signal.
    assert_eq!(send_group_rt_step(0, 0, true, false, false, true), (false, false));
    assert_eq!(send_group_rt_step(2, 2, true, false, true, true), (false, true));
    assert_eq!(send_group_rt_step(0, 0, true, false, false, false), (false, true));
    // Launch at an empty cut still signals so buildq waits behind copy/deferred waits.
    assert_eq!(send_group_rt_step(0, 0, false, true, false, true), (false, true));
    assert_eq!(send_group_rt_step(0, 0, true, true, false, true), (false, true));
}

#[test]
fn owned_copy_waves_skip_disjoint_and_barrier_overlaps() {
    let mut waves = OwnedCopyWaves::default();
    // Disjoint writes to the same buffer share one wave (0 mid-loop barriers).
    assert!(!waves.note(0x1000, 0, 64));
    assert!(!waves.note(0x1000, 64, 64));
    assert!(!waves.note(0x1000, 256, 32));
    // Separate buffer never conflicts.
    assert!(!waves.note(0x2000, 0, 128));
    // Overlapping write on 0x1000 triggers ONE barrier and starts a new wave with [120, 184).
    assert!(waves.note(0x1000, 120, 64));
    // Old interval [0, 64) was cleared by the barrier, so writing [0, 64) now needs no barrier.
    assert!(!waves.note(0x1000, 0, 64));
    // Re-overlapping [120, 184) triggers a barrier again.
    assert!(waves.note(0x1000, 128, 16));
    // Zero-length write never triggers a barrier.
    assert!(!waves.note(0x1000, 128, 0));
}

#[test]
fn object_send_aliasing_detects_shared_resource_and_poolheap_overlap() {
    // Distinct resources with non-pooled or disjoint poolheap spans can batch.
    assert!(!object_send_has_resource_aliasing(&[
        (0x10, None),
        (0x20, Some((0xA, 0, 4096))),
        (0x30, Some((0xA, 4096, 8192))),
        (0x40, Some((0xB, 0, 4096))),
    ]));
    // Duplicate underlying ID3D12Resource pointer forces per-upload ordering.
    assert!(object_send_has_resource_aliasing(&[(0x10, None), (0x10, None)]));
    // Overlapping poolheap byte ranges on the same heap force per-upload ordering.
    assert!(object_send_has_resource_aliasing(&[
        (0x10, Some((0xA, 0, 8192))),
        (0x20, Some((0xA, 4096, 12288))),
    ]));
}

#[test]
fn leading_prebatch_merge_respects_all_hard_cuts() {
    let ok = can_merge_leading_into_prebatch(
        true,
        true,
        true,
        SEND_MASK_ALL,
        false,
        true,
        &[1, 3],
        [1usize, 4],
        [2usize],
    );
    assert!(ok, "cuts strictly after slot 0 allow merging slot 0 into PreBatch");
    assert!(can_merge_leading_into_prebatch(true, true, true, 0, true, true, &[], [], []));
    assert!(!can_merge_leading_into_prebatch(false, true, true, 0, false, true, &[], [], []));
    assert!(!can_merge_leading_into_prebatch(true, false, true, 0, false, true, &[], [], []));
    assert!(!can_merge_leading_into_prebatch(true, true, false, 0, false, true, &[], [], []));
    assert!(!can_merge_leading_into_prebatch(true, true, true, 0, false, false, &[], [], []));
    assert!(!can_merge_leading_into_prebatch(true, true, true, 1, true, true, &[], [], []));
    assert!(!can_merge_leading_into_prebatch(true, true, true, 0, false, true, &[0], [], []));
    assert!(!can_merge_leading_into_prebatch(true, true, true, 0, false, true, &[], [0], []));
    assert!(!can_merge_leading_into_prebatch(true, true, true, 0, false, true, &[], [], [0]));
}

#[test]
fn lately_put_replace_any_and_small_layout_dedup_and_deferred_clear_gating() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use super::{
        Deferred, DeferredClearFlags, DeferredReap, GenSet, dedup_layout_entry_indices,
        dedup_layout_entry_indices_small, lately_put_replace_any,
    };

    // `lately_put_replace_any`: replaces prior class tag across ways 0..3, drops way 3, preserves unrelated ways.
    let cache: [AtomicUsize; 8] = std::array::from_fn(|_| AtomicUsize::new(0));
    let k = 0x100usize;
    let x = 0x200usize;
    let y = 0x300usize;
    let z = 0x400usize;
    cache[0].store(k | 1, Ordering::Relaxed);
    cache[1].store(x, Ordering::Relaxed);
    cache[2].store(y | 2, Ordering::Relaxed);
    cache[3].store(z, Ordering::Relaxed);
    lately_put_replace_any(&cache, 0, k, k | 3);
    let snap = || [0, 1, 2, 3].map(|i| cache[i].load(Ordering::Relaxed));
    assert_eq!(snap(), [k | 3, 0, x, y | 2]);

    // Tag in way 2 is cleared and shifted into way 3 as 0; way 3 is shifted out unconditionally.
    cache[0].store(x, Ordering::Relaxed);
    cache[1].store(y, Ordering::Relaxed);
    cache[2].store(k | 2, Ordering::Relaxed);
    cache[3].store(k | 1, Ordering::Relaxed);
    lately_put_replace_any(&cache, 2, k, k);
    assert_eq!(snap(), [k, x, y, 0]);

    // Absent key shifts `[new, a, b, c]`.
    cache[0].store(x, Ordering::Relaxed);
    cache[1].store(y, Ordering::Relaxed);
    cache[2].store(z, Ordering::Relaxed);
    cache[3].store(0x500, Ordering::Relaxed);
    lately_put_replace_any(&cache, 3, k, k | 1);
    assert_eq!(snap(), [k | 1, x, y, z]);
    // Adjacent set untouched.
    assert_eq!(cache[4].load(Ordering::Relaxed), 0);

    // `dedup_layout_entry_indices_small` matches `dedup_layout_entry_indices` across WHOLE dominance & duplicates.
    let whole = crate::barriers::WHOLE;
    let sub_a = [0, 1, 0, 1, 0, 1];
    let sub_b = [1, 1, 0, 1, 0, 1];
    let sample: &[(usize, [u32; 6])] = &[
        (1, sub_a),
        (2, whole),
        (1, sub_b),
        (1, sub_a),
        (2, sub_a),
        (1, whole),
        (3, sub_b),
        (2, sub_a),
    ];
    let mut seen_whole = GenSet::default();
    let mut seen_sub = GenSet::default();
    let mut expected = Vec::new();
    for n in 0..=8 {
        let slice = &sample[..n];
        seen_whole.clear();
        seen_sub.clear();
        expected.clear();
        dedup_layout_entry_indices(slice.iter().copied(), &mut seen_whole, &mut seen_sub, &mut expected);
        let mut got = [0usize; 8];
        let got_len = dedup_layout_entry_indices_small(slice, &mut got);
        assert_eq!(&got[..got_len], expected.as_slice(), "mismatch for n={n}");
    }

    // `Deferred::clear` MDEI gating: `has_mdei = true` clears & offloads
    // `mdei_batches` and clears reusable `Vec` storage in O(1); `has_mdei = false` skips empty MDEI.
    let mut def = Deferred::default();
    let mut reap = DeferredReap::default();
    def.mdei_words.extend_from_slice(&[1, 2, 3]);
    def.mdei_raw_jobs.push(crate::indirect::MdeiRawJob {
        src_buf_idx: 0,
        dst_buf_idx: 0,
        dst_dw: 0,
        src_dw: 0,
        prefix_dw: 0,
        prefix_len: 0,
        args_len: 4,
    });
    def.card_reads.push((0x1234, 0x100, 0x200));
    def.pipe_ids.push(77);
    def.mdei_batches = Some(std::sync::Arc::new(Vec::new()));
    def.clear(
        &mut reap,
        DeferredClearFlags {
            has_direct_held: false,
            has_fills_writes: false,
            has_mdei: true,
            has_copies_held: false,
            has_held_ranges: false,
            has_buffer_reads: false,
            has_held_spans: false,
            has_staged_dirs: false,
            has_pending_discards: false,
        },
    );
    assert!(def.mdei_words.is_empty());
    assert!(def.mdei_raw_jobs.is_empty());
    assert!(def.card_reads.is_empty());
    assert!(def.pipe_ids.is_empty());
    assert!(def.mdei_batches.is_none());
    assert_eq!(reap.mdei_batches.len(), 1);
    reap.flush();

    // Subsequent clear with `has_mdei = false` leaves empty containers cleanly untouched.
    let mut reap2 = DeferredReap::default();
    def.clear(
        &mut reap2,
        DeferredClearFlags {
            has_direct_held: false,
            has_fills_writes: false,
            has_mdei: false,
            has_copies_held: false,
            has_held_ranges: false,
            has_buffer_reads: false,
            has_held_spans: false,
            has_staged_dirs: false,
            has_pending_discards: false,
        },
    );
    assert!(def.mdei_words.is_empty());
    assert!(def.mdei_raw_jobs.is_empty());
    assert!(def.mdei_batches.is_none());
}

#[test]
fn infoqueue_id_926_filter_requires_share_buffers_and_respects_keep_env() {
    assert!(!should_filter_infoqueue_id_926(false, None));
    assert!(!should_filter_infoqueue_id_926(false, Some("0")));
    assert!(!should_filter_infoqueue_id_926(false, Some("1")));
    assert!(should_filter_infoqueue_id_926(true, None));
    assert!(should_filter_infoqueue_id_926(true, Some("")));
    assert!(should_filter_infoqueue_id_926(true, Some("0")));
    assert!(should_filter_infoqueue_id_926(true, Some("false")));
    assert!(!should_filter_infoqueue_id_926(true, Some("1")));
    assert!(!should_filter_infoqueue_id_926(true, Some(" ON ")));
    assert!(!should_filter_infoqueue_id_926(true, Some("true")));
    assert!(!should_filter_infoqueue_id_926(true, Some("YES")));
}

#[test]
fn coalesce_adjacent_preludes_merges_contiguous_and_preserves_all_cuts() {
    // Layout:
    // slot 0: None (prelude A: Sync + Fills([1]))
    // slot 1: None (prelude B: Sync + Fills([2])) -> merges into slot 0 (no cut at 1)
    // slot 2: Some(100) (title list)
    // slot 3: None (prelude C: Fills([3]))
    // slot 4: None (prelude D: Fills([4])) -> BLOCKED by end cut at 4!
    // slot 5: None (prelude E: Fills([5])) -> merges into slot 4 (no cut at 5)
    // slot 6: None (prelude F: Fills([6])) -> BLOCKED by rt_at cut at 6!
    // slot 7: None (prelude G: Fills([7])) -> BLOCKED by job cut at 7!
    let mut lists: Vec<Option<u32>> = vec![None, None, Some(100), None, None, None, None, None];
    let mut pending: Vec<(usize, Vec<PreludeWork<u32>>)> = vec![
        (0, vec![PreludeWork::Sync, PreludeWork::Fills(vec![1])]),
        (1, vec![PreludeWork::Sync, PreludeWork::Fills(vec![2])]),
        (3, vec![PreludeWork::Fills(vec![3])]),
        (4, vec![PreludeWork::Fills(vec![4])]),
        (5, vec![PreludeWork::Fills(vec![5])]),
        (6, vec![PreludeWork::Fills(vec![6])]),
        (7, vec![PreludeWork::Fills(vec![7])]),
    ];
    let mut ends = vec![4usize, 8usize];
    let mut rt_at = vec![(6usize, "rt")];
    let mut jobs = vec![(7usize, "job")];
    let mut firsts = vec![0usize, 1, 2, 3, 4, 5, 6, 7];
    let mut recycled = 0usize;

    let merged = coalesce_adjacent_preludes(
        &mut pending,
        |_| recycled += 1,
        &mut lists,
        &mut ends,
        &mut rt_at,
        &mut jobs,
        Some(&mut firsts),
    );
    assert_eq!(merged, 2, "slots 1 and 5 must merge into slots 0 and 4");
    assert_eq!(recycled, 2);
    // Remaining 6 slots: [None(A+B), Some(100), None(C), None(D+E), None(F), None(G)]
    assert_eq!(lists, vec![None, Some(100), None, None, None, None]);
    let slots: Vec<usize> = pending.iter().map(|&(s, _)| s).collect();
    assert_eq!(slots, vec![0, 2, 3, 4, 5]);
    // Slot 0 fused Sync + Fills([1]) + Sync + Fills([2]) -> [Sync, Fills([1]), Sync, Fills([2])]
    // (second Sync follows Fills, not a full wait, so ordering is preserved).
    assert_eq!(pending[0].1.len(), 4);
    // Slot 3 (old 4+5) fused Fills([4]) + Fills([5]) -> single Fills([4, 5])!
    match &pending[2].1[..] {
        [PreludeWork::Fills(v)] => assert_eq!(v, &[4, 5]),
        _ => panic!("expected fused Fills([4, 5])"),
    }
    // Cut boundaries remapped cleanly:
    // old end 4 (before old D) -> new 3 (before new D+E); old end 8 -> new 6.
    assert_eq!(ends, vec![3, 6]);
    // old rt_at 6 (before old F) -> new 4 (before new F).
    assert_eq!(rt_at, vec![(4, "rt")]);
    // old job 7 (before old G) -> new 5 (before new G).
    assert_eq!(jobs, vec![(5, "job")]);
    // `firsts` remains monotone and <= lists.len().
    assert!(firsts.windows(2).all(|w| w[0] <= w[1]));
    assert!(*firsts.last().unwrap() <= lists.len());
}

#[test]
fn plan_card_fill_runs_merges_contiguous_and_stride_padding_safely() {
    let mut widths: FastMap<usize, u64> = FastMap::default();
    widths.insert(0x1000, 4096);
    widths.insert(0x2000, 4096);
    widths.insert(0x3000, 4096);

    // Exact contiguous (gap == 0) + stride-aligned 256 B CBV padding (gap == 192 < 256)
    let entries = [
        (0x1000, 0, 0x2000, 100, 64),   // [0..64) <- [100..164)
        (0x1000, 64, 0x2000, 164, 64),  // exact contiguous -> [0..128) <- [100..228)
        (0x1000, 256, 0x2000, 356, 64), // gap 128 < 256, same stride (256) -> [0..320) <- [100..420)
        (0x1000, 768, 0x2000, 868, 64), // gap 448 >= 256 -> split!
        (0x1000, 832, 0x3000, 0, 64),   // different src -> split!
        (0x1000, 896, 0x3000, 100, 64), // mismatched stride (64 != 100) -> split!
    ];
    let (runs, merged) = plan_card_fill_runs(&entries, &widths, true);
    assert_eq!(merged, 2);
    assert_eq!(runs.len(), 4);
    assert_eq!((runs[0].first_idx, runs[0].to_at, runs[0].from_at, runs[0].len), (0, 0, 100, 320));
    assert_eq!((runs[1].first_idx, runs[1].to_at, runs[1].from_at, runs[1].len), (3, 768, 868, 64));
    assert_eq!((runs[2].first_idx, runs[2].to_at, runs[2].from_at, runs[2].len), (4, 832, 0, 64));
    assert_eq!((runs[3].first_idx, runs[3].to_at, runs[3].from_at, runs[3].len), (5, 896, 100, 64));

    // Kill-switch off: zero merges, 6 separate runs
    let (unmerged, saved_off) = plan_card_fill_runs(&entries, &widths, false);
    assert_eq!(saved_off, 0);
    assert_eq!(unmerged.len(), 6);

    // Out-of-order backstep on chunk disables padding merge (Case B) while keeping exact gap==0 (Case A)
    let backstep = [
        (0x1000, 0, 0x2000, 100, 64),
        (0x1000, 256, 0x2000, 356, 64), // gap 192 would merge, EXCEPT next entry backsteps into [128..192)
        (0x1000, 128, 0x2000, 228, 64),
        (0x1000, 192, 0x2000, 292, 64), // exact contiguous with [128..192)!
    ];
    let (bs_runs, bs_saved) = plan_card_fill_runs(&backstep, &widths, true);
    assert_eq!(bs_saved, 1);
    assert_eq!(bs_runs.len(), 3);
    assert_eq!((bs_runs[0].to_at, bs_runs[0].len), (0, 64));
    assert_eq!((bs_runs[1].to_at, bs_runs[1].len), (256, 64));
    assert_eq!((bs_runs[2].to_at, bs_runs[2].len), (128, 128));
}

#[test]
fn coalesce_adjacent_preludes_dedups_back_to_back_sync_and_trailing_ends() {
    let mut lists: Vec<Option<u32>> = vec![None, None];
    let mut pending: Vec<(usize, Vec<PreludeWork<u32>>)> = vec![
        (0, vec![PreludeWork::Sync]),
        (1, vec![PreludeWork::Sync]),
    ];
    let mut ends: Vec<usize> = Vec::new();
    let mut rt_at: Vec<(usize, ())> = Vec::new();
    let mut jobs: Vec<(usize, ())> = Vec::new();
    assert_eq!(
        coalesce_adjacent_preludes(&mut pending, |_| {}, &mut lists, &mut ends, &mut rt_at, &mut jobs, None),
        1
    );
    assert_eq!(lists.len(), 1);
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].1.len(), 1, "back-to-back Sync collapses to one Sync");

    // Trailing ends folding:
    assert_eq!(coalesce_trailing_ends::<()>(true, 3, &[1, 3, 3], &[]), 1);
    assert_eq!(coalesce_trailing_ends::<()>(false, 3, &[1, 3, 3], &[]), 3);
    assert_eq!(coalesce_trailing_ends(true, 3, &[1, 3], &[(3, ())]), 2);
    assert_eq!(coalesce_trailing_ends(true, 3, &[1, 3], &[(1, ())]), 1);
}

#[test]
fn card_const_pool_trims_over_16mib_during_cooldown() {
    let mut pool = CardConstPool::<u32>::new();
    for i in 0..20 {
        assert!(pool.give_sized(i, CARD_CONST_FULL).is_none());
    }
    pool.last_alloc_frame = 90;
    // First window records the baseline untouched count (`min_unused = 20`).
    assert!(pool.trim(45).is_empty());
    // Still within cooldown (90 - 90 < 90), but > 16 MiB escapes cooldown
    // and trims `min(20 - 8, 8) = 8` MiB down toward the 8 MiB floor.
    let removed = pool.trim(90);
    assert_eq!(removed.len(), 8);
    assert_eq!(pool.bytes, 12 << 20);
    // Refill to exactly 16 MiB; cooldown protects `<= 16 MiB` until `90 + 90`.
    for i in 20..24 {
        assert!(pool.give_sized(i, CARD_CONST_FULL).is_none());
    }
    assert_eq!(pool.bytes, 16 << 20);
    assert!(pool.trim(135).is_empty());
    let after_cooldown = pool.trim(180);
    assert_eq!(after_cooldown.len(), 8);
    assert_eq!(pool.bytes, 8 << 20);
}

#[test]
fn scratch_spare_tight_budget_two_window_and_per_bin_cooldown() {
    let mut tight = ScratchSpare::with_budget(|card: &bool| *card, true);
    for _ in 0..8 {
        assert!(tight.give(true, SCRATCH_CHUNK).is_none());
    }
    assert_eq!(tight.bytes, SPARE_MOST_TIGHT);
    assert!(tight.give(true, SCRATCH_CHUNK).is_some());

    let mut pool = ScratchSpare::with_budget(|card: &bool| *card, false);
    for _ in 0..6 {
        assert!(pool.give(true, SCRATCH_CHUNK).is_none());
    }
    for _ in 0..4 {
        assert!(pool.give(true, SCRATCH_MIDDLE).is_none());
    }
    // Only the 4 MiB bin is in cooldown; 1 MiB (`SCRATCH_MIDDLE`) is independent.
    pool.last_alloc_frame = [0, 0, 90];
    // Window 1 primes `min_unused`.
    assert!(pool.trim(45, TrimPressure::Target).is_empty());
    // Window 2: 4 MiB has `prev_min == 0` and is in cooldown, so only `SCRATCH_MIDDLE` trims.
    let trimmed_mid = pool.trim(90, TrimPressure::Target);
    assert_eq!(trimmed_mid.len(), 3);
    assert!(trimmed_mid.iter().all(|&(_, sz)| sz == SCRATCH_MIDDLE));
    assert_eq!(pool.card_bytes, 25 << 20);
    // Window 3: 4 MiB still in cooldown (`135 - 90 < 90`), but now has two cold windows (`prev_min = 6`).
    let trimmed_chunk = pool.trim(135, TrimPressure::Target);
    assert_eq!(trimmed_chunk.len(), 2);
    assert!(trimmed_chunk.iter().all(|&(_, sz)| sz == SCRATCH_CHUNK));
    assert_eq!(pool.card_bytes, 17 << 20);
    // OverBudget lowers the floor from 16 MiB to 8 MiB.
    let trimmed_over = pool.trim(180, TrimPressure::OverBudget);
    assert_eq!(trimmed_over.len(), 2);
    assert_eq!(pool.card_bytes, 9 << 20);
}

#[test]
fn bind_trim_worker_runs_off_thread() {
    let caller = std::thread::current().id();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let tx = bind_trim_worker(move |pressure| {
        let _ = done_tx.send((std::thread::current().id(), pressure == TrimPressure::OverBudget));
    })
    .expect("worker spawns");
    tx.try_send(TrimPressure::OverBudget).expect("send succeeds");
    let (worker, was_over) = done_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("worker ran");
    assert_ne!(worker, caller);
    assert!(was_over);
}

#[test]
fn holding_screen_guard_restores_flag_on_drop() {
    assert!(!HOLDING_SCREEN.with(std::cell::Cell::get));
    let guard = acquire_screen_present();
    assert!(HOLDING_SCREEN.with(std::cell::Cell::get));
    drop(guard);
    assert!(!HOLDING_SCREEN.with(std::cell::Cell::get));
}

#[test]
fn direct_bracket_sanitizer_remaps_compute_queue_layouts_and_undefined_writebacks() {
    const ACCESS_NO_ACCESS: u32 = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    let compute_uav = D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32;
    let compute_srv = D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0 as u32;
    let compute_gr = D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ.0 as u32;
    let compute_cs = D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE.0 as u32;
    let shape = [1, 1, 1];

    // Case 1: shallow-water UAV texture left in COMPUTE_QUEUE_UNORDERED_ACCESS (26)
    // bracketed on a DIRECT PreBatch list (`object_send`) -> remapped to universal UNORDERED_ACCESS (3).
    let mut there = vec![crate::barriers::texture_for_test(
        [crate::barriers::SYNC_ALL, crate::barriers::SYNC_COPY],
        [crate::barriers::ACCESS_COMMON, crate::barriers::ACCESS_COPY_DEST],
        [compute_uav, crate::barriers::LAYOUT_COPY_DEST],
        0x1000,
        crate::barriers::WHOLE,
    )];
    let mut from = vec![crate::barriers::texture_for_test(
        [crate::barriers::SYNC_COPY, crate::barriers::SYNC_ALL],
        [crate::barriers::ACCESS_COPY_DEST, crate::barriers::ACCESS_COMMON],
        [crate::barriers::LAYOUT_COPY_DEST, compute_uav],
        0x1000,
        crate::barriers::WHOLE,
    )];
    let (san, updates) = sanitize_direct_bracket_pair(&mut there, &mut from, shape, true);
    assert_eq!(san, 2);
    assert_eq!(there.len(), 1);
    assert_eq!(from.len(), 1);
    assert_eq!(there[0].layout, [crate::barriers::LAYOUT_UNORDERED_ACCESS, crate::barriers::LAYOUT_COPY_DEST]);
    assert_eq!(from[0].layout, [crate::barriers::LAYOUT_COPY_DEST, crate::barriers::LAYOUT_UNORDERED_ACCESS]);
    assert_eq!(updates, vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_UNORDERED_ACCESS)]);

    // Verify all remaining COMPUTE_QUEUE_* variants remap cleanly off 24..=29.
    for (raw, expected) in [
        (compute_srv, crate::barriers::LAYOUT_SHADER_RESOURCE),
        (compute_gr, crate::barriers::LAYOUT_GENERIC_READ),
        (compute_cs, crate::barriers::LAYOUT_COPY_SOURCE),
        (31u32, crate::barriers::LAYOUT_COMMON),
    ] {
        assert_eq!(direct_legal_layout(raw), (expected, true));
    }

    // Case 2: LAYOUT_UNDEFINED upload bracket settles back in LAYOUT_COMMON (never discards upload).
    let mut there_u = vec![crate::barriers::texture_for_test(
        [crate::barriers::SYNC_ALL, crate::barriers::SYNC_COPY],
        [ACCESS_NO_ACCESS, crate::barriers::ACCESS_COPY_DEST],
        [crate::barriers::LAYOUT_UNDEFINED, crate::barriers::LAYOUT_COPY_DEST],
        0x2000,
        crate::barriers::WHOLE,
    )];
    let mut from_u = vec![crate::barriers::texture_for_test(
        [crate::barriers::SYNC_COPY, crate::barriers::SYNC_ALL],
        [crate::barriers::ACCESS_COPY_DEST, ACCESS_NO_ACCESS],
        [crate::barriers::LAYOUT_COPY_DEST, crate::barriers::LAYOUT_UNDEFINED],
        0x2000,
        crate::barriers::WHOLE,
    )];
    let (san_u, upd_u) = sanitize_direct_bracket_pair(&mut there_u, &mut from_u, shape, true);
    assert_eq!(san_u, 1);
    assert_eq!(there_u[0].layout, [crate::barriers::LAYOUT_UNDEFINED, crate::barriers::LAYOUT_COPY_DEST]);
    assert_eq!(there_u[0].access[0], ACCESS_NO_ACCESS);
    assert_eq!(from_u[0].layout, [crate::barriers::LAYOUT_COPY_DEST, crate::barriers::LAYOUT_COMMON]);
    assert_eq!(from_u[0].access[1], crate::barriers::ACCESS_COMMON);
    assert_eq!(upd_u, vec![(crate::barriers::WHOLE, crate::barriers::LAYOUT_COMMON)]);

    // Case 3: out-of-range subresource barrier is dropped instead of poisoning PreBatch.
    let mut oob_there = vec![crate::barriers::texture_for_test(
        [crate::barriers::SYNC_ALL, crate::barriers::SYNC_COPY],
        [crate::barriers::ACCESS_COMMON, crate::barriers::ACCESS_COPY_DEST],
        [crate::barriers::LAYOUT_SHADER_RESOURCE, crate::barriers::LAYOUT_COPY_DEST],
        0x3000,
        [5, 0, 0, 0, 0, 0],
    )];
    let mut oob_from = Vec::new();
    let (san_oob, _) = sanitize_direct_bracket_pair(&mut oob_there, &mut oob_from, [1, 1, 1], true);
    assert_eq!(san_oob, 1);
    assert!(oob_there.is_empty());
}

#[test]
fn copy_validators_catch_invalid_prebatch_commands_and_upgrade_typeless() {
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 256,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_TYPELESS,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 512,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R32_TYPELESS,
            Width: 256,
            Height: 256,
            Depth: 1,
            RowPitch: 1024,
        },
    };
    assert!(validate_buffer_to_texture_copy(&tex_desc, 512 + 256 * 1024, 0, &mut fp).is_ok());
    assert_eq!(fp.Footprint.Format, DXGI_FORMAT_R32_FLOAT);

    // Buffer overrun, unaligned offset, OOB subresource, MSAA destination rejected.
    assert!(validate_buffer_to_texture_copy(&tex_desc, 512 + 256 * 1024 - 1, 0, &mut fp).is_err());
    assert!(validate_buffer_to_texture_copy(&tex_desc, 1 << 20, 1, &mut fp).is_err());
    fp.Offset = 256;
    assert!(validate_buffer_to_texture_copy(&tex_desc, 1 << 20, 0, &mut fp).is_err());
    fp.Offset = 0;
    let mut msaa = tex_desc;
    msaa.SampleDesc.Count = 4;
    assert!(validate_buffer_to_texture_copy(&msaa, 1 << 20, 0, &mut fp).is_err());

    // BC7 1x1 mip uses 4x4 block footprint -> must be accepted!
    let bc7_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 16,
        Height: 16,
        DepthOrArraySize: 1,
        MipLevels: 5,
        Format: DXGI_FORMAT_BC7_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut bc7_mip4 = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_BC7_UNORM,
            Width: 4,
            Height: 4,
            Depth: 1,
            RowPitch: 256,
        },
    };
    assert!(validate_buffer_to_texture_copy(&bc7_desc, 256, 4, &mut bc7_mip4).is_ok());

    // Texture-to-texture self-copy & OOB checks.
    assert!(validate_texture_to_texture_copy(&tex_desc, &tex_desc, 0x100, 0x100, 0, 0).is_err());
    assert!(validate_texture_to_texture_copy(&tex_desc, &tex_desc, 0x100, 0x200, 0, 0).is_ok());
    assert!(validate_texture_to_texture_copy(&tex_desc, &tex_desc, 0x100, 0x200, 1, 0).is_err());

    // Buffer copy bounds & overlap checks.
    assert!(validate_buffer_copy(0x10, 4096, 0, 0x20, 4096, 0, 0).is_err());
    assert!(validate_buffer_copy(0x10, 4096, 4000, 0x20, 4096, 0, 128).is_err());
    assert!(validate_buffer_copy(0x10, 4096, 100, 0x10, 4096, 150, 100).is_err());
    assert!(validate_buffer_copy(0x10, 4096, 0, 0x10, 4096, 256, 256).is_ok());
}

#[test]
fn prebatch_trace_summary_preserves_exit_code_prefix_and_metadata() {
    let trace = PreBatchTrace {
        opened_lists: 1,
        reused_list: true,
        last_step: "object_send",
        placedrt_clears: 2,
        object_uploads: 10,
        object_copies: 10,
        object_barriers: 20,
        object_sanitized_barriers: 4,
        object_copy_first_feed: 0,
        mips_inline_ops: 0,
        mips_prepared_spliced: 1,
        texture_drain_uploads: 3,
        texture_drain_copies: 5,
        owned_readback_copies: 1,
        prelude_work_items: 2,
        skipped_invalid_cmds: 1,
        rr_active: true,
        water_clears_total: 1,
    };
    let summary = trace.summary(777, 0x15, 190000);
    let msg = format!(
        "the pre-submission upload batch did not close (The parameter is incorrect. (0x80070057)) [{summary}]"
    );
    assert!(msg.starts_with("the pre-submission upload batch did not close (The parameter is incorrect. (0x80070057))"));
    assert!(msg.contains("list_type=DIRECT"));
    assert!(msg.contains("last_step=object_send"));
    assert!(msg.contains("rr_active=true"));
    assert!(msg.contains("water_clears=1"));
    assert!(msg.contains("obj_bar=20(san=4)"));
    assert!(msg.contains("skipped=1"));
}

#[test]
fn retire_as_hold_policy_and_live_list_watermark() {
    use std::ffi::OsStr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    // `W12A-5a` (hotfix 5.0.1): default OFF on AMD too; explicit opt-in still enables.
    assert!(!retire_hold_heaps_default(false));
    assert!(!retire_hold_heaps_default(true));
    assert!(!retire_hold_asked(None, retire_hold_heaps_default(true)));
    assert!(retire_hold_asked(Some(OsStr::new("1")), retire_hold_heaps_default(true)));
    for amd in [false, true] {
        assert_eq!(retire_hold_asked(None, amd), amd);
        for v in ["", "2", "default"] {
            assert_eq!(retire_hold_asked(Some(OsStr::new(v)), amd), amd, "{v:?}");
        }
        for v in ["1", " on ", "ON", "true", "yes"] {
            assert!(retire_hold_asked(Some(OsStr::new(v)), amd), "{v:?}");
        }
        for v in ["0", " off", "OFF", "false", "no"] {
            assert!(!retire_hold_asked(Some(OsStr::new(v)), amd), "{v:?}");
        }
    }
    for kind in [
        Retiring::PlacedTexture,
        Retiring::PlacedHeap,
        Retiring::CopyHeap,
        Retiring::RtStructure,
        Retiring::RtPrebuilt,
    ] {
        assert!(kind.held_by_heaps_hold(), "{kind:?}");
        assert!(waits_for_lists(kind, false, true), "{kind:?}");
        assert!(waits_for_lists(kind, true, false), "{kind:?}");
        assert!(!waits_for_lists(kind, false, false), "{kind:?}");
    }
    assert!(!Retiring::Other.held_by_heaps_hold());
    assert!(!waits_for_lists(Retiring::Other, false, true));
    assert!(waits_for_lists(Retiring::Other, true, false));

    // Object retired while a list is live must survive `bury` until that list ends.
    struct DropFlag(Arc<AtomicBool>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let dropped = Arc::new(AtomicBool::new(false));
    let live_id = live_list_begin();
    let (stamp, oldest) = live_list_watermark();
    assert!(oldest <= stamp && oldest <= live_id);
    push_retired_for_lists(
        stamp,
        4096,
        RetiredListObj::Plain(Retired(Box::new(DropFlag(Arc::clone(&dropped))))),
    );
    bury(u64::MAX);
    assert!(!dropped.load(Ordering::Acquire), "must stay held while live list exists");
    assert!(held_for_lists()[HELD_N] >= 1);
    assert!(held_for_lists()[HELD_BYTES] >= 4096);
    live_list_end(live_id);
    bury(u64::MAX);
    assert!(dropped.load(Ordering::Acquire), "must drop once live list ends and bury runs");

    // Idle closed list lifecycle (`Presenter::copy` / idle `Presenter::ahead`):
    // a newly-created closed list (`live_stamp == 0`) or a closed list whose
    // stamp was ended via `end_live_stamp_slot` must not pin `LIVE_LISTS` or
    // block `bury()` from promoting `RETIRED_LISTS`.
    let idle_closed_stamp = std::sync::atomic::AtomicU64::new(0);
    end_live_stamp_slot(&idle_closed_stamp);
    let dropped_idle = Arc::new(AtomicBool::new(false));
    let (stamp, oldest) = live_list_watermark();
    assert!(oldest > stamp, "idle closed list must not pin LIVE_LISTS");
    push_retired_for_lists(
        stamp,
        4096,
        RetiredListObj::Plain(Retired(Box::new(DropFlag(Arc::clone(&dropped_idle))))),
    );
    bury(u64::MAX);
    assert!(
        dropped_idle.load(Ordering::Acquire),
        "idle closed list with live_stamp=0 must not block bury()"
    );

    let slot_stamp = std::sync::atomic::AtomicU64::new(live_list_begin());
    let dropped_after_end = Arc::new(AtomicBool::new(false));
    let (stamp, oldest) = live_list_watermark();
    assert!(oldest <= stamp);
    push_retired_for_lists(
        stamp,
        4096,
        RetiredListObj::Plain(Retired(Box::new(DropFlag(Arc::clone(&dropped_after_end))))),
    );
    bury(u64::MAX);
    assert!(!dropped_after_end.load(Ordering::Acquire));
    end_live_stamp_slot(&slot_stamp);
    assert_eq!(slot_stamp.load(Ordering::Acquire), 0);
    bury(u64::MAX);
    assert!(
        dropped_after_end.load(Ordering::Acquire),
        "ending an idle closed list's live_stamp must unblock bury()"
    );
}

#[test]
fn land_async_drop_toggle_and_enqueue_caps() {
    // Legacy mode (async_drop=false, e.g. context resets): 256 MiB / 256-batch caps.
    assert_eq!(
        reaper_plan_enqueue(false, 0, 0, 0, REAPER_BYTE_BUDGET, 1),
        ReaperDecision::Enqueue {
            overflow_saved: false
        }
    );
    assert_eq!(
        reaper_plan_enqueue(false, 0, 0, 0, REAPER_BYTE_BUDGET + 1, 1),
        ReaperDecision::Fallback("legacy_budget")
    );
    assert_eq!(
        reaper_plan_enqueue(false, 0, REAPER_BYTE_BUDGET, 0, 1, 1),
        ReaperDecision::Fallback("legacy_budget")
    );
    assert_eq!(
        reaper_plan_enqueue(false, REAPER_LEGACY_MAX_BATCHES, 0, 0, 0, 1),
        ReaperDecision::Fallback("legacy_queue_full")
    );

    // Default async-drop mode: absorbs >256 MiB and >256 batches up to hard caps.
    assert_eq!(
        reaper_plan_enqueue(true, 0, 0, 0, REAPER_BYTE_BUDGET + 1, 1),
        ReaperDecision::Enqueue {
            overflow_saved: true
        }
    );
    assert_eq!(
        reaper_plan_enqueue(true, REAPER_LEGACY_MAX_BATCHES, 0, 0, 0, 1),
        ReaperDecision::Enqueue {
            overflow_saved: true
        }
    );
    assert_eq!(
        reaper_plan_enqueue(true, 0, 0, 0, REAPER_HARD_BYTE_CAP, 1),
        ReaperDecision::Enqueue {
            overflow_saved: true
        }
    );
    // Hard emergency caps protect 8 GB VRAM / RAM from runaway queue growth.
    assert_eq!(
        reaper_plan_enqueue(true, 0, 0, 0, REAPER_HARD_BYTE_CAP + 1, 1),
        ReaperDecision::Fallback("hard_byte_cap")
    );
    assert_eq!(
        reaper_plan_enqueue(true, 0, REAPER_HARD_BYTE_CAP, 0, 1, 1),
        ReaperDecision::Fallback("hard_byte_cap")
    );
    assert_eq!(
        reaper_plan_enqueue(true, 0, 0, REAPER_HARD_MAX_OBJECTS, 0, 1),
        ReaperDecision::Fallback("hard_obj_cap")
    );

    // Isolated ReaperState transitions: tracks bytes, objects, wake edge, and fallback.
    let mut state = ReaperState {
        queue: Vec::new(),
        sleeping: true,
    };
    let bytes = std::sync::atomic::AtomicUsize::new(0);
    let objects = std::sync::atomic::AtomicUsize::new(0);
    let Ok((saved, wake)) = reaper_try_push(
        &mut state,
        &bytes,
        &objects,
        ReaperItem::Release((0, 0, Box::new(1u8))),
        REAPER_BYTE_BUDGET + 64,
        3,
        true,
    ) else {
        panic!("overflow batch must enqueue under async_drop");
    };
    assert!(saved);
    assert!(wake);
    assert!(!state.sleeping);
    assert_eq!(bytes.load(Ordering::Relaxed), REAPER_BYTE_BUDGET + 64);
    assert_eq!(objects.load(Ordering::Relaxed), 3);

    let err = reaper_try_push(
        &mut state,
        &bytes,
        &objects,
        ReaperItem::Release((0, 0, Box::new(2u8))),
        REAPER_HARD_BYTE_CAP,
        1,
        true,
    );
    assert!(matches!(err, Err(("hard_byte_cap", _))));
    assert_eq!(bytes.load(Ordering::Relaxed), REAPER_BYTE_BUDGET + 64);
    assert_eq!(objects.load(Ordering::Relaxed), 3);
}

#[test]
fn reaper_offloads_retired_and_overflow_off_caller_thread() {
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    struct ThreadProbe(mpsc::Sender<std::thread::ThreadId>);
    impl Drop for ThreadProbe {
        fn drop(&mut self) {
            let _ = self.0.send(std::thread::current().id());
        }
    }

    let caller = std::thread::current().id();
    let fallbacks_before = REAPER_INLINE_FALLBACKS.load(Ordering::Acquire);
    let saved_before = REAPER_OVERFLOW_SAVED.load(Ordering::Acquire);
    let retired_before = REAPER_RETIRED_OFFLOADED_OBJECTS.load(Ordering::Acquire);

    // 1. Plain `Retired` batch runs its Drop on `larp-reaper`, not caller thread.
    let (tx, rx) = mpsc::channel();
    enqueue_reaper_item(
        ReaperItem::RetiredBatch(vec![(1, Retired(Box::new(ThreadProbe(tx))))]),
        0,
        1,
        true,
        true,
    );
    let drop_tid = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("retired item dropped on reaper");
    assert_ne!(drop_tid, caller, "retired batch must drop off-thread");
    assert!(REAPER_RETIRED_OFFLOADED_OBJECTS.load(Ordering::Acquire) > retired_before);
    assert!(REAPER_OFFLOADED_BATCHES.load(Ordering::Acquire) >= 1);
    assert!(REAPER_OFFLOADED_OBJECTS.load(Ordering::Acquire) >= 1);

    // 2. >256 MiB release batch is saved from inline drop when async_drop=true.
    let (tx, rx) = mpsc::channel();
    enqueue_reaper_item(
        ReaperItem::Release((0, 0, Box::new(ThreadProbe(tx)))),
        REAPER_BYTE_BUDGET + 4096,
        1,
        false,
        true,
    );
    let drop_tid = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("overflow release dropped on reaper");
    assert_ne!(drop_tid, caller, "overflow release must drop off-thread");
    assert!(REAPER_OVERFLOW_SAVED.load(Ordering::Acquire) > saved_before);

    // Wait for `ReleaseGuard` to release the charged bytes after `Drop` returned.
    let deadline = Instant::now() + Duration::from_secs(5);
    while REAPER_BYTES.load(Ordering::Acquire) >= REAPER_BYTE_BUDGET
        && Instant::now() < deadline
    {
        std::thread::yield_now();
    }
    assert!(
        REAPER_BYTES.load(Ordering::Acquire) < REAPER_BYTE_BUDGET,
        "REAPER_BYTES must drain after Drop finishes"
    );

    // 3. `async_drop=false` (context reset path) falls back inline at >256 MiB.
    let (tx, rx) = mpsc::channel();
    enqueue_reaper_item(
        ReaperItem::Release((0, 0, Box::new(ThreadProbe(tx)))),
        REAPER_BYTE_BUDGET + 1,
        1,
        false,
        false,
    );
    let drop_tid = rx.recv_timeout(Duration::from_secs(1)).expect("legacy fallback dropped");
    assert_eq!(drop_tid, caller, "legacy overflow must drop inline");
    assert!(REAPER_INLINE_FALLBACKS.load(Ordering::Acquire) > fallbacks_before);

    // 4. Hard emergency cap (>1024 MiB) falls back inline even with async_drop=true.
    let fallbacks_mid = REAPER_INLINE_FALLBACKS.load(Ordering::Acquire);
    let (tx, rx) = mpsc::channel();
    enqueue_reaper_item(
        ReaperItem::Release((0, 0, Box::new(ThreadProbe(tx)))),
        REAPER_HARD_BYTE_CAP + 1,
        1,
        false,
        true,
    );
    let drop_tid = rx.recv_timeout(Duration::from_secs(1)).expect("hard-cap fallback dropped");
    assert_eq!(drop_tid, caller, "hard-cap overflow must drop inline");
    assert!(REAPER_INLINE_FALLBACKS.load(Ordering::Acquire) > fallbacks_mid);
}

#[test]
fn held_copy_explicit_writes_order_only_overlapping_ranges() {
    let shadow_key = 0xdead_beefusize;

    // Read-only vs read-only on the same `only_held` copy stays concurrent.
    let mut gfx_ro = Touch::default();
    gfx_ro.held.insert(shadow_key);
    gfx_ro.reads.insert(shadow_key, vec![(0x1000, 0x2000, 1)]);

    let mut cmp_ro = Touch::default();
    cmp_ro.held.insert(shadow_key);
    cmp_ro.reads.insert(shadow_key, vec![(0x1000, 0x2000, 2)]);

    let ro_pair = meet(&gfx_ro, &cmp_ro);
    assert!(ro_pair.held);
    assert!(!ro_pair.order);

    // Disjoint write vs read on the same `only_held` copy stays concurrent.
    let mut cmp_disjoint_w = Touch::default();
    cmp_disjoint_w.held.insert(shadow_key);
    cmp_disjoint_w.writes.insert(shadow_key, vec![(0x4000, 0x5000, 3)]);

    let disjoint_pair = meet(&gfx_ro, &cmp_disjoint_w);
    assert!(disjoint_pair.held);
    assert!(!disjoint_pair.order);

    // Overlapping RAW and WAR both order the pair with exact watermark.
    let mut cmp_overlap_w = Touch::default();
    cmp_overlap_w.held.insert(shadow_key);
    cmp_overlap_w.writes.insert(shadow_key, vec![(0x1800, 0x2800, 42)]);

    let (raw_fence, raw_pair) = gfx_ro.meet_above_detail(&cmp_overlap_w, 0);
    assert_eq!(raw_fence, Some(42));
    assert!(raw_pair.held);
    assert!(raw_pair.order);
    assert!(raw_pair.ranges);

    let (war_fence, war_pair) = cmp_overlap_w.meet_above_detail(&gfx_ro, 0);
    assert_eq!(war_fence, Some(1));
    assert!(war_pair.order);
    assert!(war_pair.ranges);

    // Overlapping WAW orders the pair.
    let mut gfx_overlap_w = Touch::default();
    gfx_overlap_w.held.insert(shadow_key);
    gfx_overlap_w.writes.insert(shadow_key, vec![(0x1000, 0x1900, 5)]);

    let (waw_fence, waw_pair) = gfx_overlap_w.meet_above_detail(&cmp_overlap_w, 0);
    assert_eq!(waw_fence, Some(42));
    assert!(waw_pair.order);
    assert!(waw_pair.ranges);

    // `Deferred::clear` empties `held_reads` and `held_writes` when `has_held_ranges` is true.
    let mut d = Deferred::default();
    d.held_reads.entry(1).or_default().push((0x10, 0x20));
    d.held_writes.entry(2).or_default().push((0x30, 0x40));
    let mut reap = DeferredReap::default();
    d.clear(
        &mut reap,
        DeferredClearFlags {
            has_direct_held: false,
            has_fills_writes: false,
            has_mdei: false,
            has_copies_held: false,
            has_held_ranges: true,
            has_buffer_reads: false,
            has_held_spans: false,
            has_staged_dirs: false,
            has_pending_discards: false,
        },
    );
    assert!(d.held_reads.is_empty());
    assert!(d.held_writes.is_empty());
}

#[test]
fn automatic_borderless_switch_does_not_steal_focus_when_backgrounded() {
    let (fg_bg, flags_bg) = borderless_pos_flags(false, false);
    assert!(!fg_bg);
    assert_ne!(flags_bg.0 & SWP_NOACTIVATE.0, 0);
    assert_ne!(flags_bg.0 & SWP_NOZORDER.0, 0);
    assert_eq!(flags_bg.0 & SWP_SHOWWINDOW.0, 0);

    let (fg_active, flags_active) = borderless_pos_flags(false, true);
    assert!(fg_active);
    assert_eq!(flags_active.0 & SWP_NOACTIVATE.0, 0);
    assert_ne!(flags_active.0 & SWP_SHOWWINDOW.0, 0);

    let (fg_manual, flags_manual) = borderless_pos_flags(true, false);
    assert!(fg_manual);
    assert_eq!(flags_manual.0 & SWP_NOACTIVATE.0, 0);
    assert_ne!(flags_manual.0 & SWP_SHOWWINDOW.0, 0);
}
