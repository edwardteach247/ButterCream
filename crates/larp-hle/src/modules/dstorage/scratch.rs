// Adapted from VIBox/VIBox (1cd6a071, GPL-3.0-or-later) and Delusion Native Trial 9.74.
// Includes Atlas Package (Atlas, Mid-Layer, Loom) — GPL-3.0-or-later.
// Contains work from Larp-Lite (https://git.gtahub.st/oplite/Larp-Lite), GPL-3.0-or-later.

//! Sustained-low-use and idle release policy for DirectStorage worker scratch buffers.
//!
//! After a streaming burst of large requests, per-worker scratch buffers
//! (`BatchScratch` for batched `IoRing` reads and `store::Reader`'s record read
//! buffer) would otherwise remain at peak capacity for the rest of the run.
//! Each buffer is released at a batch/job boundary once its capacity exceeds
//! [`RATIO`] times the largest need observed over [`SUSTAINED`] consecutive
//! [`WINDOW`] intervals (and sits above [`FLOOR`]), and all buffers are
//! released once a worker stays idle for [`IDLE`]. Buffers currently in use
//! are never touched.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Observation window length checked at worker job/batch boundaries.
pub(super) const WINDOW: Duration = Duration::from_secs(5);
/// Release threshold multiplier: capacity must be strictly over `RATIO * peak`.
pub(super) const RATIO: usize = 4;
/// Minimum retained capacity floor (small buffers stay warm).
pub(super) const FLOOR: usize = 256 << 10;
/// Consecutive oversized windows required before releasing (hysteresis).
pub(super) const SUSTAINED: u8 = 3;
/// Idle duration after which a waiting worker releases all scratch buffers.
pub(super) const IDLE: Duration = Duration::from_secs(15);

static RELEASED_BYTES: AtomicU64 = AtomicU64::new(0);
static RELEASED_IDLE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Records bytes freed due to sustained low usage.
pub(super) fn record_released(bytes: usize) {
    if bytes != 0 {
        RELEASED_BYTES.fetch_add(bytes as u64, Relaxed);
    }
}

/// Records bytes freed due to worker idleness.
pub(super) fn record_released_idle(bytes: usize) {
    if bytes != 0 {
        RELEASED_IDLE_BYTES.fetch_add(bytes as u64, Relaxed);
    }
}

/// Tracks peak requested size for a single buffer (or pool total) across
/// consecutive [`WINDOW`] intervals.
#[derive(Clone, Copy, Debug)]
pub(super) struct WindowTracker {
    window: Option<Instant>,
    peak: usize,
    low: u8,
}

impl WindowTracker {
    pub(super) const fn new() -> Self {
        Self { window: None, peak: 0, low: 0 }
    }

    pub(super) fn note(&mut self, need: usize) {
        self.peak = self.peak.max(need);
    }

    /// Evaluates whether `cap` has stayed oversized for [`SUSTAINED`] windows
    /// when `now` crosses [`WINDOW`]. Returns `Some(peak)` when the caller
    /// should trim (where `peak` is the last window's peak need), else `None`.
    pub(super) fn poll(&mut self, now: Instant, cap: usize) -> Option<usize> {
        let Some(start) = self.window else {
            self.window = Some(now);
            self.peak = 0;
            return None;
        };
        if now.saturating_duration_since(start) < WINDOW {
            return None;
        }
        self.window = Some(now);
        let peak = std::mem::take(&mut self.peak);
        let oversized = cap > FLOOR && cap / RATIO > peak;
        self.low = if oversized { self.low.saturating_add(1) } else { 0 };
        if self.low >= SUSTAINED {
            self.low = 0;
            Some(peak)
        } else {
            None
        }
    }

    pub(super) fn reset(&mut self) {
        *self = Self::new();
    }
}

thread_local! {
    static READER_USAGE: RefCell<WindowTracker> = const { RefCell::new(WindowTracker::new()) };
}

/// Records a `store::Reader` record-buffer request of `need` bytes on this worker.
pub(super) fn note_reader(need: usize) {
    let _ = READER_USAGE.try_with(|c| {
        if let Ok(mut u) = c.try_borrow_mut() {
            u.note(need);
        }
    });
}

/// Whether this worker holds a `store::Reader` scratch buffer.
pub(super) fn holds_reader() -> bool {
    super::store::reader_scratch_capacity() > 0
}

/// Checks `store::Reader`'s scratch buffer at a worker batch boundary (no lock held).
pub(super) fn after_job() {
    let cap = super::store::reader_scratch_capacity();
    if cap == 0 {
        return;
    }
    let trim = READER_USAGE
        .try_with(|c| c.try_borrow_mut().ok().and_then(|mut u| u.poll(Instant::now(), cap)))
        .ok()
        .flatten()
        .is_some();
    if trim {
        record_released(super::store::release_reader_scratch());
    }
}

/// Releases this worker's `store::Reader` scratch buffer after [`IDLE`].
pub(super) fn release_reader_idle() {
    let freed = super::store::release_reader_scratch();
    let _ = READER_USAGE.try_with(|c| {
        if let Ok(mut u) = c.try_borrow_mut() {
            u.reset();
        }
    });
    record_released_idle(freed);
}

/// Total scratch bytes released so far (sustained low use, idle).
#[cfg(feature = "diagnostics")]
pub(super) fn released() -> (u64, u64) {
    (RELEASED_BYTES.load(Relaxed), RELEASED_IDLE_BYTES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    fn run_windows(t: &mut WindowTracker, t0: Instant, n: u32, cap: usize, need: usize) -> Vec<bool> {
        (1..=n)
            .map(|i| {
                t.note(need);
                t.poll(t0 + WINDOW * i, cap).is_some()
            })
            .collect()
    }

    #[test]
    fn oversized_buffer_releases_only_after_three_low_windows() {
        let t0 = Instant::now();
        let mut t = WindowTracker::new();
        assert_eq!(t.poll(t0, 0), None);
        assert_eq!(run_windows(&mut t, t0, 3, 8 * MIB, 64 << 10), vec![false, false, true]);
        assert_eq!(run_windows(&mut t, t0 + WINDOW * 3, 2, 8 * MIB, 64 << 10), vec![false, false]);
    }

    #[test]
    fn spike_resets_sustained_low_counter() {
        let t0 = Instant::now();
        let mut t = WindowTracker::new();
        t.poll(t0, 0);
        assert_eq!(run_windows(&mut t, t0, 2, 8 * MIB, 64 << 10), vec![false, false]);
        t.note(3 * MIB);
        assert_eq!(t.poll(t0 + WINDOW * 3, 8 * MIB), None);
        assert_eq!(run_windows(&mut t, t0 + WINDOW * 3, 3, 8 * MIB, 64 << 10), vec![false, false, true]);
    }

    #[test]
    fn small_or_well_sized_buffers_are_never_released() {
        let t0 = Instant::now();
        let mut t = WindowTracker::new();
        t.poll(t0, 0);
        assert!(!run_windows(&mut t, t0, 12, 4 * MIB, MIB).into_iter().any(|b| b));
        assert!(!run_windows(&mut t, t0 + WINDOW * 12, 12, 128 << 10, 0).into_iter().any(|b| b));
    }

    #[test]
    fn nothing_happens_inside_one_window() {
        let t0 = Instant::now();
        let mut t = WindowTracker::new();
        t.poll(t0, 8 * MIB);
        for i in 1..100u32 {
            assert_eq!(t.poll(t0 + Duration::from_millis(u64::from(i) * 10), 8 * MIB), None);
        }
    }

    #[test]
    fn batch_scratch_trims_on_sustained_low_use_and_idle() {
        let t0 = Instant::now();
        let mut s = super::super::BatchScratch::new();
        let mut held = Vec::new();
        for _ in 0..4 {
            held.push(s.take(2 * MIB));
        }
        for v in held {
            s.give(v);
        }
        assert!(s.holding());
        assert!(s.total_capacity() >= 8 * MIB);
        assert_eq!(s.trim_at(t0), 0);
        for i in 1..=2u32 {
            let v = s.take(32 << 10);
            s.give(v);
            assert_eq!(s.trim_at(t0 + WINDOW * i), 0);
        }
        let v = s.take(32 << 10);
        s.give(v);
        let freed = s.trim_at(t0 + WINDOW * 3);
        assert!(freed >= 6 * MIB, "expected excess batch scratch trimmed, freed {freed}");

        let v = s.take(2 * MIB);
        s.give(v);
        assert!(s.holding());
        let idle_freed = s.release_idle();
        assert!(idle_freed >= 2 * MIB);
        assert!(!s.holding());
    }
}
