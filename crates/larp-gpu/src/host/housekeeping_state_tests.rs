use super::{HousekeepingState, Report5s};

#[test]
fn reuses_spare_buffers_and_preserves_report_fifo_order() {
    let mut s = HousekeepingState::new();
    assert!(!s.has_work());
    let mut iv = Vec::with_capacity(64);
    iv.extend([100, 200, 300]);
    let mut sm = Vec::with_capacity(64);
    sm.push((1, 100, 500));
    s.return_spare_buffers(iv, sm);

    let (iv2, sm2) = s.take_spare_buffers();
    assert!(iv2.is_empty() && iv2.capacity() >= 64);
    assert!(sm2.is_empty() && sm2.capacity() >= 64);

    let mk = |fps: f64| Report5s {
        intervals: Vec::new(),
        samples: Vec::new(),
        frames_5s: 60.0,
        fps,
        ms: 16.6,
        cpu: 1.0,
        gpu: 1.0,
        copy_ms: 0.0,
        copy_mb: 0.0,
        back_ms: 0.0,
        back_mb: 0.0,
        draws: 100.0,
        dropped: 0.0,
        indirect: 0.0,
        left_out: 0.0,
        debug_on: false,
    };
    s.reports_5s.push_back(mk(60.0));
    s.reports_5s.push_back(mk(120.0));
    assert!(s.has_work());
    assert_eq!(s.reports_5s.pop_front().unwrap().fps, 60.0);
    assert_eq!(s.reports_5s.pop_front().unwrap().fps, 120.0);
    assert!(!s.has_work());
}
