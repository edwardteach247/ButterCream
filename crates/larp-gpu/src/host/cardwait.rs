//! `LARP_CARD_WAIT` (default ON; `=0` reverts to raw `INFINITE` wait):
//! release-build 1 s sliced fence waits with `GetDeviceRemovedReason()` check
//! and configurable hang bound (`LARP_CARD_WAIT_BOUND_S`, default 30 s; `0`
//! disables bound), preventing infinite hangs on silent TDRs while adding zero
//! overhead on normal waits that finish under 1 s.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};

/// Brief spin budget before blocking on a host card event so imminent
/// relay/readback completions avoid an OS sleep/wake round-trip (`20-tequila 367020e`, `W14A-15`).
const SPIN: Duration = Duration::from_micros(20);

/// Checks whether `event` is signalled now (consuming an auto-reset event just as
/// the blocking wait does).
#[inline]
fn set_now(event: HANDLE) -> bool {
    // SAFETY: caller owns `event` for the duration of the wait.
    unsafe { WaitForSingleObject(event, 0) == WAIT_OBJECT_0 }
}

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
    if crate::fence::spin_until(|| set_now(event), SPIN) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{CreateEventW, SetEvent};

    struct Event(HANDLE);
    // SAFETY: Win32 event handles are usable across threads.
    unsafe impl Send for Event {}
    // SAFETY: as above.
    unsafe impl Sync for Event {}
    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: owned test event handle.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }

    fn auto_reset() -> Event {
        // SAFETY: unnamed auto-reset event.
        Event(unsafe { CreateEventW(None, false, false, None) }.expect("auto-reset event"))
    }

    #[test]
    fn cardwait_set_event_ends_in_spin_and_consumes_auto_reset() {
        let ev = auto_reset();
        // SAFETY: owned test event handle.
        unsafe { SetEvent(ev.0) }.expect("SetEvent");
        let began = Instant::now();
        wait(ev.0, "test-spin-hit");
        assert!(began.elapsed() < Duration::from_millis(500));
        assert!(!set_now(ev.0));
    }

    #[test]
    fn cardwait_spin_expires_and_waits_for_signal() {
        let ev = std::sync::Arc::new(auto_reset());
        assert!(!crate::fence::spin_until(|| set_now(ev.0), SPIN));
        let setter = {
            let ev = std::sync::Arc::clone(&ev);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(30));
                // SAFETY: owned test event handle alive until thread joins.
                unsafe { SetEvent(ev.0) }.expect("SetEvent");
            })
        };
        let began = Instant::now();
        wait(ev.0, "test-spin-miss");
        let took = began.elapsed();
        assert!(took >= Duration::from_millis(20) && took < Duration::from_secs(2), "{took:?}");
        setter.join().unwrap();
    }
}
