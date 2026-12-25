use super::{SharedBufferWarnGate, format_list_close_failure};
use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
use windows::core::HRESULT;

#[test]
fn list_close_failure_distinguishes_oom_from_invalid_command() {
    for (hr, text) in [
        (E_OUTOFMEMORY, "E_OUTOFMEMORY (0x8007000E)"),
        (HRESULT(0x8007_0008_u32 as i32), "ERROR_NOT_ENOUGH_MEMORY"),
        (HRESULT(0x8007_05AF_u32 as i32), "ERROR_COMMITMENT_LIMIT"),
    ] {
        let msg = format_list_close_failure(
            "a host command list did not close",
            hr,
            text,
            "a command recorded into it was invalid",
        );
        assert!(msg.contains("out of memory / commit pressure"), "{msg}");
        assert!(!msg.contains("a command recorded into it was invalid"), "{msg}");
    }
    let invalid = format_list_close_failure(
        "a host command list did not close",
        E_INVALIDARG,
        "E_INVALIDARG (0x80070057)",
        "a command recorded into it was invalid",
    );
    assert!(invalid.contains("a command recorded into it was invalid"), "{invalid}");
    assert!(!invalid.contains("out of memory / commit pressure"), "{invalid}");
}

#[test]
fn shared_buffer_warn_gate_caps_burst_spam() {
    let gate = SharedBufferWarnGate::new();
    // First 5 always log.
    for expected in 1..=5 {
        assert_eq!(gate.record(1_000), Some(expected));
    }
    // Failures 6..=255 within < 1s are suppressed.
    for _ in 6..256 {
        assert_eq!(gate.record(1_500), None);
    }
    // 256th logs even within < 1s.
    assert_eq!(gate.record(1_500), Some(256));
    // Next failure < 1s after 256th is suppressed, >= 1s logs once.
    assert_eq!(gate.record(2_499), None);
    assert_eq!(gate.record(2_500), Some(258));
    assert_eq!(gate.record(2_600), None);
}
