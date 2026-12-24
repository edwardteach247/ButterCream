//! `LARP_CARD_WAIT` (default ON; `=0` reverts to raw `INFINITE` wait):
//! release-build 1 s sliced fence waits with `GetDeviceRemovedReason()` check
//! and configurable hang bound (`LARP_CARD_WAIT_BOUND_S`, default 30 s; `0`
//! disables bound), preventing infinite hangs on silent TDRs while adding zero
//! overhead on normal waits that finish under 1 s.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{HANDLE, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{INFINITE, WaitForSingleObject};

/// Brief spin budget before blocking on a host card event so imminent
/// relay/readback completions avoid an OS sleep/wake round-trip (`20-tequila 367020e`, `W14A-15`).
const SPIN: Duration = Duration::from_micros(20);

/// Waits under way: seconds each has stood with nothing done by the card, plus one (0: free).
static STANDING: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Look {
    Moved,
    Finished,
    Stands,
}

/// Counts slices waited in full so PC sleep or GPU progress resets the hang bound (`#3966`).
#[derive(Default)]
struct Stood {
    all: u64,
    still: u64,
    reached: Option<[u64; 2]>,
}

impl Stood {
    const GAP: Duration = Duration::from_secs(3);

    fn slice(&mut self, took: Duration, reached: [u64; 2], bound_s: Option<u64>) -> bool {
        if self.moved(took, reached) {
            return false;
        }
        self.all += 1;
        self.still += 1;
        bound_s.is_some_and(|b| self.still >= b)
    }

    fn last_look(
        &mut self,
        took: Duration,
        reached: [u64; 2],
        finished: impl FnOnce() -> bool,
    ) -> Look {
        if self.moved(took, reached) {
            Look::Moved
        } else if finished() {
            Look::Finished
        } else {
            Look::Stands
        }
    }

    fn moved(&mut self, took: Duration, reached: [u64; 2]) -> bool {
        let went_on = self
            .reached
            .replace(reached)
            .is_some_and(|before| before != reached);
        let moved = went_on || took >= Self::GAP;
        if moved {
            self.still = 0;
        }
        moved
    }
}

struct Place<'a> {
    of: &'a [AtomicU64],
    at: Option<&'a AtomicU64>,
    left_out: bool,
}

impl Place<'_> {
    fn note(&mut self, s: u64) {
        match self.at {
            Some(at) => at.store(s + 1, Relaxed),
            None => {
                self.at = self
                    .of
                    .iter()
                    .find(|p| p.compare_exchange(0, s + 1, Relaxed, Relaxed).is_ok());
                if self.at.is_none() && !std::mem::replace(&mut self.left_out, true) {
                    let waits = LEFT_OUT.fetch_add(1, Relaxed) + 1;
                    tracing::warn!(waits, "card wait: left out of standing table");
                }
            }
        }
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        if let Some(at) = self.at {
            at.store(0, Relaxed);
        }
    }
}

fn standing(of: &[AtomicU64]) -> Option<u64> {
    let most = of.iter().map(|p| p.load(Relaxed)).max()?;
    most.checked_sub(1).filter(|&s| s >= 5)
}

#[allow(dead_code)] // Ready for coordinator exposure from host.rs.
pub(super) fn standing_now() -> Option<u64> {
    standing(&STANDING)
}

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
    let mut seen = started;
    let mut took = || {
        let now = Instant::now();
        now - std::mem::replace(&mut seen, now)
    };
    let bound_s = bound().map(|b| b.as_secs());
    let mut stood = Stood::default();
    let mut place = Place { of: &STANDING, at: None, left_out: false };
    let mut slow_logged = false;
    loop {
        let elapsed = started.elapsed();
        super::maybe_feed_card_wait_watchdog(elapsed);
        let mut reached = [0u64; 2];
        if let Some(host) = super::host_if_initialized() {
            // SAFETY: plain queries of our fences; check `u64::MAX` before
            // `GetDeviceRemovedReason()` so culprit pipelines are persisted
            // even if the driver query hangs (`01-vodka` `047b9202`, `GPL-3.0-or-later`).
            reached = host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() });
            if let Some(removed) =
                super::check_removal(reached, || super::removed_reason(&host.device))
            {
                let ms = elapsed.as_millis() as u64;
                let reason = super::persist_in_flight_culprits_before_query(
                    host,
                    &format!("card wait: {what} ({ms} ms)"),
                    removed,
                );
                tracing::error!(what, ms, error = %reason, "card wait: host device removed while waiting");
                super::fail(format_args!(
                    "card wait: host device removed ({reason}) while waiting on {what} ({ms} ms)"
                ));
            }
        }
        let stands = stood.slice(took(), reached, bound_s);
        place.note(stood.still);
        if stands {
            let last_reached = super::host_if_initialized().map_or(reached, |host| {
                // SAFETY: plain queries of our fences.
                host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() })
            });
            match stood.last_look(took(), last_reached, || set_now(event)) {
                Look::Moved => place.note(0),
                Look::Finished => return,
                Look::Stands => {
                    let queues = super::host_if_initialized()
                        .map_or_else(String::new, |h| format!("; {}", h.hang_summary()));
                    super::fail(format_args!(
                        "card wait: {what} hung past {} s (LARP_CARD_WAIT_BOUND_S); host submissions started {}, finished {}{queues}",
                        elapsed.as_secs(),
                        super::STARTED.load(Relaxed),
                        super::FINISHED.load(Relaxed),
                    ));
                }
            }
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

    #[test]
    fn stood_resets_on_sleep_or_progress_and_checks_last_look() {
        let second = Duration::from_millis(1005);
        let stand = |stood: &mut Stood, reached: [u64; 2]| {
            (1..=100).find(|_| stood.slice(second, reached, Some(30))).unwrap()
        };
        let mut stood = Stood::default();
        assert_eq!(stand(&mut stood, [7, 3]), 30);
        assert_eq!(stood.last_look(Duration::from_millis(2), [7, 3], || false), Look::Stands);
        assert_eq!(stood.last_look(Duration::from_millis(2), [7, 3], || true), Look::Finished);
        for (took, reached) in [(Duration::from_millis(2), [8, 3]), (Duration::from_secs(60), [7, 3])] {
            let mut s = Stood::default();
            stand(&mut s, [7, 3]);
            assert_eq!(s.last_look(took, reached, || panic!("unexpected check")), Look::Moved);
            assert_eq!(stand(&mut s, reached), 30);
        }
        let mut unbounded = Stood::default();
        assert!((0..100).all(|_| !unbounded.slice(second, [7, 3], None)));
    }

    #[test]
    fn standing_table_tracks_active_wait_and_clears_on_drop() {
        let of = [const { AtomicU64::new(0) }; 2];
        let place = || Place { of: &of, at: None, left_out: false };
        let (mut a, mut b, mut c) = (place(), place(), place());
        assert_eq!(standing(&of), None);
        a.note(0);
        a.note(27);
        b.note(4);
        assert_eq!(standing(&of), Some(27));
        c.note(90);
        assert!(c.left_out && standing(&of) == Some(27));
        drop(a);
        assert_eq!(standing(&of), None);
        b.note(20);
        assert_eq!(standing(&of), Some(20));
        b.note(0);
        assert_eq!(standing(&of), None);
    }
}
