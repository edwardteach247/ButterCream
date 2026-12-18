//! `LARP_CARD_WAIT` (default ON; `=0` reverts to raw `INFINITE` wait):
//! release-build 1 s sliced fence waits with `GetDeviceRemovedReason()` check
//! and configurable hang bound (`LARP_CARD_WAIT_BOUND_S`, default 30 s; `0`
//! disables bound), preventing infinite hangs on silent TDRs while adding zero
//! overhead on normal waits that finish under 1 s.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !matches!(std::env::var("LARP_CARD_WAIT").ok().as_deref().map(str::trim), Some("0" | "off" | "false"));
        if on {
            tracing::info!(
                bound_s = bound().map_or(0, |b| b.as_secs()),
                "card waits: 1 s sliced device-removed check active (LARP_CARD_WAIT=0 disables)"
            );
        }
        on
    })
}

fn bound() -> Option<Duration> {
    static BOUND: OnceLock<u64> = OnceLock::new();
    let s = *BOUND.get_or_init(|| {
        std::env::var("LARP_CARD_WAIT_BOUND_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(30)
    });
    (s > 0).then(|| Duration::from_secs(s))
}

/// Waits for `event` (set by the GPU at a fence value). Fast waits (< 1 s) take
/// a single `WaitForSingleObject(event, 1000)` with zero clock syscalls; slow
/// waits check `GetDeviceRemovedReason()` every 1 s and fail cleanly past
/// `LARP_CARD_WAIT_BOUND_S`.
pub(super) fn wait(event: HANDLE, what: &'static str) {
    if !enabled() {
        // SAFETY: an event of ours.
        let _ = super::card_event_ready(unsafe { WaitForSingleObject(event, INFINITE) }, what);
        return;
    }
    // Fast path: 99.99% of waits complete well under 1 s — avoid even `Instant::now()`.
    // SAFETY: an event of ours.
    if super::card_event_ready(unsafe { WaitForSingleObject(event, 1000) }, what) {
        return;
    }
    let started = Instant::now() - Duration::from_secs(1);
    let mut slow_logged = false;
    loop {
        let elapsed = started.elapsed();
        super::maybe_feed_card_wait_watchdog(elapsed);
        if let Some(host) = super::host_if_initialized()
            // SAFETY: plain device-status query.
            && let Err(reason) = unsafe { host.device.GetDeviceRemovedReason() }
        {
            let ms = elapsed.as_millis() as u64;
            tracing::error!(what, ms, error = %reason, "card wait: host device removed while waiting");
            super::fail(format_args!(
                "card wait: host device removed ({reason}) while waiting on {what} ({ms} ms)"
            ));
        }
        if let Some(b) = bound()
            && elapsed >= b
        {
            let queues = super::host_if_initialized()
                .map_or_else(String::new, |h| format!("; {}", h.hang_summary()));
            super::fail(format_args!(
                "card wait: {what} hung past {} s (LARP_CARD_WAIT_BOUND_S); host submissions started {}, finished {}{queues}",
                elapsed.as_secs(),
                super::STARTED.load(std::sync::atomic::Ordering::Relaxed),
                super::FINISHED.load(std::sync::atomic::Ordering::Relaxed),
            ));
        }
        if !slow_logged && elapsed >= Duration::from_secs(5) {
            slow_logged = true;
            if let Some(host) = super::host_if_initialized() {
                tracing::warn!(what, queues = %host.hang_summary(), "card wait slow (>5 s)");
            }
            let _ = crate::cardmem::trim_spill_now();
        }
        // SAFETY: an event of ours.
        if super::card_event_ready(unsafe { WaitForSingleObject(event, 1000) }, what) {
            return;
        }
    }
}
