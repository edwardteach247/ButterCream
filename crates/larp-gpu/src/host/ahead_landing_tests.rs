use super::effects_before_signal;

#[test]
fn later_frame_effects_do_not_trip_hazard_for_released_signal() {
    let signals = [(100u64, 0x1000usize, 0x70ebu64), (110, 0x1000, 0x70ec)];
    let flights = [(99u64, false), (100, false), (101, true)];
    assert!(!effects_before_signal(flights, true, &signals, 0x1000, 0x70eb));
}

#[test]
fn pending_signal_uses_exact_after_number() {
    // Only the later frame's compute flight landed while 0x70eb is still pending.
    let signals = [(100u64, 0x1000usize, 0x70ebu64)];
    let flights = [(105u64, true)];
    assert!(!effects_before_signal(flights, true, &signals, 0x1000, 0x70eb));
    // First FIFO signal matching (fence, >= value) governs even if a newer signal follows.
    let two = [(100u64, 0x1000usize, 0x70ebu64), (110, 0x1000, 0x70ec)];
    assert!(effects_before_signal([(100u64, true)], true, &two, 0x1000, 0x70ea));
    assert!(!effects_before_signal([(105u64, true)], true, &two, 0x1000, 0x70ea));
}

#[test]
fn real_effect_at_or_before_signal_still_reports_hazard() {
    let signals = [(100u64, 0x1000usize, 0x70ebu64)];
    assert!(effects_before_signal([(100u64, true), (101, false)], true, &signals, 0x1000, 0x70eb));
    assert!(effects_before_signal([(95u64, true)], true, &signals, 0x1000, 0x70eb));
}

#[test]
fn missing_signal_fails_closed_to_any_effects() {
    let signals = [(100u64, 0x2000usize, 0x70ebu64)];
    assert!(effects_before_signal([(105u64, true)], true, &signals, 0x1000, 0x70eb));
    assert!(!effects_before_signal([(105u64, false)], false, &signals, 0x1000, 0x70eb));
}
