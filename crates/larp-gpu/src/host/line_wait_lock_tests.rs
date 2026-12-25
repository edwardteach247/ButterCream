use super::release_submission_lock;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Duration;

#[test]
fn line_wait_does_not_hold_the_submission_lock_before_relay_lands() {
    let submission = Arc::new(Mutex::new([0u64; 2]));
    let line_full = Arc::new((Mutex::new(true), Condvar::new()));
    let (parked, wait) = mpsc::channel();
    let waiter = {
        let submission = Arc::clone(&submission);
        let line_full = Arc::clone(&line_full);
        std::thread::spawn(move || {
            let guard = submission.lock().unwrap_or_else(|e| e.into_inner());
            release_submission_lock(guard);
            parked.send(()).unwrap();
            let (full, cv) = &*line_full;
            let mut full = full.lock().unwrap_or_else(|e| e.into_inner());
            while *full {
                full = cv.wait(full).unwrap_or_else(|e| e.into_inner());
            }
        })
    };
    wait.recv_timeout(Duration::from_secs(5))
        .expect("waiter reached LineWait");
    let guard = submission
        .try_lock()
        .expect("LineWait must not hold the submission lock");
    drop(guard);
    let (full, cv) = &*line_full;
    *full.lock().unwrap_or_else(|e| e.into_inner()) = false;
    cv.notify_all();
    waiter.join().unwrap();
}

#[test]
fn only_a_separate_streamline_present_leaves_the_graphics_turn_free() {
    let turn = super::GraphicsTurn::default();
    for (owner, held) in [(None, true), (Some(1usize), true), (Some(2usize), false)] {
        let result = super::with_present_turn(&turn, 1usize, owner, || {
            assert_eq!(*turn.busy.lock().unwrap(), held, "owner={owner:?}");
            42
        });
        assert_eq!(result, 42);
        assert!(!*turn.busy.lock().unwrap());
    }
    let (done, rx) = mpsc::channel();
    std::thread::scope(|scope| {
        super::with_present_turn(&turn, 1usize, Some(2usize), || {
            scope.spawn(|| {
                super::with_graphics_turn(&turn, crate::queues::GRAPHICS, || {
                    done.send(()).unwrap()
                });
            });
            rx.recv_timeout(Duration::from_secs(5))
                .expect("graphics submit must not stall behind separate proxy present");
        });
    });
}

#[test]
fn inline_piece_copies_gate_defaults_off_and_orders_tiles() {
    use super::{copies_wait_for_tiles, inline_copy_decision, inline_piece_copies_for};
    assert_eq!(inline_piece_copies_for(None), None);
    assert_eq!(inline_piece_copies_for(Some("0")), None);
    assert_eq!(inline_piece_copies_for(Some("off")), None);
    assert_eq!(inline_piece_copies_for(Some("1")), Some(8 << 20));
    assert_eq!(inline_piece_copies_for(Some("4194304")), Some(4 << 20));
    assert!(!inline_copy_decision(crate::queues::GRAPHICS, true, 1024, true, None));
    assert!(inline_copy_decision(crate::queues::GRAPHICS, true, 1024, true, Some(4096)));
    assert!(!inline_copy_decision(crate::queues::GRAPHICS, false, 1024, true, Some(4096)));
    assert!(!inline_copy_decision(crate::queues::COMPUTE, true, 1024, true, Some(4096)));
    assert!(!copies_wait_for_tiles(true, true));
    assert!(copies_wait_for_tiles(true, false));
    assert!(!copies_wait_for_tiles(false, false));
}

#[test]
fn queue_flight_ring_mpsc_and_overflow_preserve_fifo_and_visibility() {
    fn make_flight(num: u64, fence: u64) -> Box<super::Flight> {
        Box::new(super::Flight {
            number: num,
            queue: crate::queues::GRAPHICS,
            fence,
            marks: Vec::new(),
            groups_of: Vec::new(),
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: Vec::new(),
            closed: Vec::new(),
            backs: Vec::new(),
            touch: None,
            layers: Vec::new(),
            sent_at: crate::cardzones::sent_at(),
            effects: false,
            has_land_work: false,
            send_reader_mask: super::SEND_MASK_ALL,
            lists_count: 1,
        })
    }

    let ring = super::QueueFlightRing::new();
    // Force past QUEUE_RING_CAP (512) into FIFO overflow fallback.
    for i in 0..(super::QUEUE_RING_CAP as u64 + 16) {
        ring.push_mpsc(make_flight(i + 1, i + 10));
    }
    assert_eq!(ring.len(), super::QUEUE_RING_CAP + 16);
    assert_eq!(ring.lists(), super::QUEUE_RING_CAP + 16);
    assert!(ring.overflow_pushes.load(std::sync::atomic::Ordering::Relaxed) >= 16);
    ring.with_flights(|fs| assert_eq!(fs.len(), super::QUEUE_RING_CAP + 16));
    assert_eq!(ring.peek_head_info(), Some((1, 10, false)));
    for i in 0..(super::QUEUE_RING_CAP as u64 + 16) {
        let f = ring.pop_head().expect("flight present in strict FIFO order");
        assert_eq!(f.number, i + 1);
        assert_eq!(f.fence, i + 10);
    }
    assert!(ring.is_empty());
    assert_eq!(ring.len(), 0);
    assert_eq!(ring.peek_head_info(), None);

    // Multi-producer concurrent MPSC stress (4 producers x 100 flights).
    let shared = Arc::new(super::QueueFlightRing::new());
    let consumer_done = {
        let r = Arc::clone(&shared);
        std::thread::spawn(move || {
            let mut seen = Vec::with_capacity(400);
            while seen.len() < 400 {
                if let Some(f) = r.pop_head() {
                    seen.push((f.number, f.fence));
                } else {
                    std::thread::yield_now();
                }
            }
            seen
        })
    };
    std::thread::scope(|s| {
        for pid in 0..4u64 {
            let r = Arc::clone(&shared);
            s.spawn(move || {
                for seq in 0..100u64 {
                    r.push_mpsc(make_flight(pid, seq));
                }
            });
        }
    });
    let seen = consumer_done.join().unwrap();
    let mut next = [0u64; 4];
    for (pid, seq) in seen {
        assert_eq!(seq, next[pid as usize], "FIFO violated for producer {pid}");
        next[pid as usize] += 1;
    }
    assert_eq!(next, [100; 4]);
    assert!(shared.is_empty());
}
