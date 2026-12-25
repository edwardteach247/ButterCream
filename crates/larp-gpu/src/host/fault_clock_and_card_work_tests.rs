use super::{
    CardWorkOutstanding, ClockFenceWait, card_work_fetched_trimmable,
    clock_fence_wait_outcome, lock_unless_busy, sign_extended_fault,
};
use std::sync::{Arc, Mutex};

#[test]
fn sign_extends_only_truncated_48_bit_fault_addresses() {
    assert_eq!(sign_extended_fault(0xb802_1004_0000), Some(0xffff_b802_1004_0000));
    assert_eq!(sign_extended_fault(0x8000_0000_0000), Some(0xffff_8000_0000_0000));
    assert_eq!(sign_extended_fault(0xffff_ffff_ffff), Some(u64::MAX));
    for va in [0x1_2345_6000, 0x7fff_ffff_ffff, 0xffff_b802_1004_0000, 0x1_8000_0000_0000] {
        assert_eq!(sign_extended_fault(va), None, "{va:#x}");
    }
}

#[test]
fn clock_fence_wait_requires_completed_value_and_rejects_device_loss() {
    assert_eq!(clock_fence_wait_outcome(10, 10, false), ClockFenceWait::Done);
    assert_eq!(clock_fence_wait_outcome(11, 10, false), ClockFenceWait::Done);
    assert_eq!(clock_fence_wait_outcome(9, 10, false), ClockFenceWait::Retry);
    assert_eq!(clock_fence_wait_outcome(u64::MAX, 10, false), ClockFenceWait::Failed);
    assert_eq!(clock_fence_wait_outcome(10, 10, true), ClockFenceWait::Failed);
}

#[test]
fn card_work_trim_respects_idle_window_outstanding_work_and_busy_lock() {
    let idle = CardWorkOutstanding::default();
    assert!(!card_work_fetched_trimmable(1_000, 5_999, 5_000, idle));
    assert!(card_work_fetched_trimmable(1_000, 6_000, 5_000, idle));
    assert!(!card_work_fetched_trimmable(1_000, 9_000, 5_000, CardWorkOutstanding { live_spans_busy: true, ..idle }));
    assert!(!card_work_fetched_trimmable(1_000, 9_000, 5_000, CardWorkOutstanding { out: 1, ..idle }));
    assert!(!card_work_fetched_trimmable(1_000, 9_000, 5_000, CardWorkOutstanding { inflight_pending: true, ..idle }));

    let held = Mutex::new(1u32);
    let guard = held.lock().unwrap();
    assert!(lock_unless_busy(&held).is_none());
    drop(guard);
    assert_eq!(lock_unless_busy(&held).as_deref(), Some(&1));

    let poisoned = Arc::new(Mutex::new(7u32));
    let clone = Arc::clone(&poisoned);
    let _ = std::thread::spawn(move || {
        let _g = clone.lock().unwrap();
        panic!("poison");
    })
    .join();
    assert_eq!(lock_unless_busy(&poisoned).as_deref(), Some(&7));
}
