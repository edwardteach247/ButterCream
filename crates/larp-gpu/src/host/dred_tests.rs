use super::{DredMode, parse_dred_mode};

#[test]
fn dred_never_auto_enables_full_and_keeps_auto_hw_pagefault_only() {
    assert_eq!(parse_dred_mode(None), DredMode::Off);
    assert_eq!(parse_dred_mode(Some("")), DredMode::Off);
    assert_eq!(parse_dred_mode(Some("0")), DredMode::Off);
    assert_eq!(parse_dred_mode(Some("off")), DredMode::Off);
    assert_eq!(parse_dred_mode(Some("auto")), DredMode::PageFaultOnly);
    assert_eq!(parse_dred_mode(Some("hw")), DredMode::PageFaultOnly);
    assert_eq!(parse_dred_mode(Some("pagefault")), DredMode::PageFaultOnly);
    assert_eq!(parse_dred_mode(Some("1")), DredMode::Full);
    assert_eq!(parse_dred_mode(Some("full")), DredMode::Full);
}

#[test]
fn removal_kind_names_common_dxgi_reasons() {
    use windows::Win32::Graphics::Dxgi::{
        DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
        DXGI_ERROR_DRIVER_INTERNAL_ERROR,
    };
    assert!(super::removal_kind(DXGI_ERROR_DEVICE_HUNG).is_some_and(|s| s.starts_with("DEVICE_HUNG:")));
    assert!(super::removal_kind(DXGI_ERROR_DEVICE_RESET).is_some_and(|s| s.starts_with("DEVICE_RESET:")));
    assert!(
        super::removal_kind(DXGI_ERROR_DRIVER_INTERNAL_ERROR)
            .is_some_and(|s| s.starts_with("DRIVER_INTERNAL_ERROR:"))
    );
    assert!(super::removal_kind(DXGI_ERROR_DEVICE_REMOVED).is_some_and(|s| s.starts_with("DEVICE_REMOVED:")));
    assert_eq!(super::removal_kind(windows::Win32::Foundation::E_FAIL), None);
}

#[test]
fn dred_gate_collects_once_and_skips_self_repeat_or_deadlock() {
    let gate = super::DredGate::new();
    let first = gate.collect(std::time::Duration::from_millis(200), || {
        assert_eq!(
            gate.collect(std::time::Duration::from_millis(200), || panic!("reentered")),
            "; DRED already in progress on this thread"
        );
        "; fault".to_owned()
    });
    assert_eq!(first, "; fault");
    assert!(gate.collect(std::time::Duration::from_millis(200), || panic!("collected twice")).is_empty());
    let loser = std::thread::scope(|scope| {
        scope
            .spawn(|| gate.collect(std::time::Duration::from_millis(200), || panic!("loser collected")))
            .join()
            .unwrap()
    });
    assert_eq!(loser, "; another thread handled DRED");
}

#[test]
fn dred_gate_times_out_for_stuck_owner() {
    let gate = super::DredGate::new();
    gate.owner.store(u32::MAX, std::sync::atomic::Ordering::Release);
    assert_eq!(
        gate.collect(std::time::Duration::from_millis(10), || panic!("timed-out loser collected")),
        "; timed out waiting for DRED on another thread"
    );
}
