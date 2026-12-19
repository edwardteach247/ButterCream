//! Pre-driver byte accounting for committed GPU/host buffer and dedicated heap
//! allocations (`Host` fallbacks, `heaps`, `poolheap`, `resource`).
//!
//! Adapted from `02-larpcity` (`61c32d96e`, ExzoTikStyle & vanya890,
//! GPL-3.0-or-later).
//!
//! D3D12 `CreateCommittedResource*`, `CreateHeap`, and `Map` calls only register
//! bytes with `crate::hostmem` after driver completion, leaving a window where
//! in-flight or recently committed allocations are invisible to `crate::cardmem`
//! and can overshoot budgets across concurrent threads or DXGI sample refreshes.
//!
//! This module tracks two categories per segment (`Place::Card` and `Place::Pc`):
//! - `in_flight`: bytes reserved before calling into the driver, released by RAII
//!   [`Reservation`] on failure/drop/unwind or moved to committed via [`Reservation::commit`].
//! - `committed_since_sample`: bytes committed since the last completed DXGI
//!   `video_memory()` sample started; commits occurring while a sample is running
//!   are retained via `committed_during_sample` so DXGI refreshes never drop them.
//!
//! Lock order: `cardmem::LOOK` -> `admission::TRACKER`. `TRACKER` is strictly a
//! leaf lock: it never acquires another lock and is never held across DXGI or
//! D3D12 driver calls.

use std::sync::Mutex;

use crate::hostmem::Place;

/// Alignment step D3D12 applies to committed buffers (`64 KiB`), matching
/// `crate::hostmem::committed`.
pub(crate) const COMMITTED_BUFFER_ALIGN: u64 = 64 << 10;

/// Returns the 64 KiB-aligned byte footprint of a committed buffer of `size`
/// bytes (`Width: size.max(1)`), or `None` on overflow.
#[allow(dead_code)]
pub(crate) fn committed_buffer_bytes(size: u64) -> Option<u64> {
    size.max(1).checked_next_multiple_of(COMMITTED_BUFFER_ALIGN)
}

const fn segment_index(place: Place) -> usize {
    match place {
        Place::Card => 0,
        Place::Pc => 1,
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Segment {
    in_flight: u64,
    committed_since_sample: u64,
    committed_during_sample: u64,
}

const EMPTY_SEGMENT: Segment = Segment {
    in_flight: 0,
    committed_since_sample: 0,
    committed_during_sample: 0,
};

struct State {
    segments: [Segment; 2],
    active_samples: u32,
    sample_gen: u64,
}

/// Outcome of a budget-checked card reservation attempt.
#[allow(dead_code)]
#[must_use]
#[derive(Debug)]
pub(crate) enum ReserveAttempt<'a> {
    Reserved(Reservation<'a>),
    OverBudget,
    StaleLook,
}

/// RAII reservation of pre-driver allocation bytes.
///
/// Dropping without calling [`Self::commit`] rolls back the exact reserved bytes
/// from `in_flight` on driver error, `Map` failure, early return, or panic unwind.
#[must_use = "committed-allocation reservation rolls back on drop unless commit() is called"]
pub(crate) struct Reservation<'a> {
    tracker: &'a Tracker,
    place: Place,
    bytes: u64,
    committed: bool,
}

impl std::fmt::Debug for Reservation<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reservation")
            .field("place", &self.place)
            .field("bytes", &self.bytes)
            .field("committed", &self.committed)
            .finish()
    }
}

impl Reservation<'_> {
    /// Bytes reserved by this token.
    #[allow(dead_code)]
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Memory segment (`Card` or `Pc`) reserved by this token.
    #[allow(dead_code)]
    pub(crate) fn place(&self) -> Place {
        self.place
    }

    /// Marks the driver allocation as completed and moves its bytes from
    /// `in_flight` to `committed_since_sample` (and `committed_during_sample`
    /// if a DXGI sample is actively in flight).
    pub(crate) fn commit(mut self) {
        let bytes = self.bytes;
        let place = self.place;
        self.committed = true;
        self.bytes = 0;
        if bytes == 0 {
            return;
        }
        self.tracker.with_state(|state| {
            let seg = &mut state.segments[segment_index(place)];
            debug_assert!(
                seg.in_flight >= bytes,
                "in-flight bytes ({}) must cover committed reservation ({bytes})",
                seg.in_flight
            );
            seg.in_flight = seg.in_flight.saturating_sub(bytes);
            seg.committed_since_sample = seg.committed_since_sample.saturating_add(bytes);
            if state.active_samples > 0 {
                seg.committed_during_sample = seg.committed_during_sample.saturating_add(bytes);
            }
        });
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        if self.committed || self.bytes == 0 {
            return;
        }
        let bytes = self.bytes;
        let place = self.place;
        self.bytes = 0;
        self.tracker.with_state(|state| {
            let seg = &mut state.segments[segment_index(place)];
            debug_assert!(
                seg.in_flight >= bytes,
                "in-flight bytes ({}) must cover rolled-back reservation ({bytes})",
                seg.in_flight
            );
            seg.in_flight = seg.in_flight.saturating_sub(bytes);
        });
    }
}

/// Scopes a DXGI `video_memory()` refresh so committed allocations that complete
/// while the query runs are retained rather than wiped when the sample finishes.
#[must_use = "sample guard must finish or drop to release active sample state"]
pub(crate) struct SampleGuard<'a> {
    tracker: &'a Tracker,
    active: bool,
}

impl SampleGuard<'_> {
    /// Finishes the DXGI sample and returns the resulting sample generation.
    ///
    /// When `succeeded` is true and no other sample remains active, commits
    /// recorded before the sample started are absorbed (`committed_since_sample`
    /// is replaced with `committed_during_sample`) and `sample_gen` advances.
    /// When `succeeded` is false, all prior and concurrent commits are retained.
    pub(crate) fn finish(mut self, succeeded: bool) -> u64 {
        self.finish_inner(succeeded)
    }

    fn finish_inner(&mut self, succeeded: bool) -> u64 {
        self.tracker.with_state(|state| {
            if !self.active {
                return state.sample_gen;
            }
            self.active = false;
            debug_assert!(state.active_samples > 0);
            state.active_samples = state.active_samples.saturating_sub(1);
            if state.active_samples == 0 {
                if succeeded {
                    for seg in &mut state.segments {
                        seg.committed_since_sample = seg.committed_during_sample;
                        seg.committed_during_sample = 0;
                    }
                    state.sample_gen = state.sample_gen.wrapping_add(1);
                } else {
                    for seg in &mut state.segments {
                        seg.committed_during_sample = 0;
                    }
                }
            }
            state.sample_gen
        })
    }
}

impl Drop for SampleGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.finish_inner(false);
        }
    }
}

/// Thread-safe pre-driver committed-allocation tracker.
pub(crate) struct Tracker {
    inner: Mutex<State>,
}

impl Tracker {
    /// Creates an empty tracker with generation `0`.
    pub(crate) const fn new() -> Self {
        Self {
            inner: Mutex::new(State {
                segments: [EMPTY_SEGMENT; 2],
                active_samples: 0,
                sample_gen: 0,
            }),
        }
    }

    fn with_state<R>(&self, f: impl FnOnce(&mut State) -> R) -> R {
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        f(&mut guard)
    }

    /// Unconditionally reserves `bytes` in `place` for a required committed
    /// allocation, failing closed (`None`) only on `u64` overflow.
    pub(crate) fn begin_unconditional(&self, place: Place, bytes: u64) -> Option<Reservation<'_>> {
        self.with_state(|state| {
            let seg = &mut state.segments[segment_index(place)];
            let next = seg.in_flight.checked_add(bytes)?;
            seg.in_flight = next;
            Some(Reservation {
                tracker: self,
                place,
                bytes,
                committed: false,
            })
        })
    }

    /// Unconditionally reserves the 64 KiB-aligned committed-buffer size for
    /// `size` bytes in `place`, returning `None` on overflow.
    #[allow(dead_code)]
    pub(crate) fn begin_committed_buffer(&self, place: Place, size: u64) -> Option<Reservation<'_>> {
        let bytes = committed_buffer_bytes(size)?;
        self.begin_unconditional(place, bytes)
    }

    /// Attempts an optional `Place::Card` reservation checked against `figures`,
    /// `placed_bytes`, and live `in_flight` + `committed_since_sample` bytes.
    #[allow(dead_code)]
    pub(crate) fn try_reserve_card(
        &self,
        expected_sample_gen: u64,
        figures: Option<super::Snapshot>,
        placed_bytes: u64,
        bytes: u64,
    ) -> ReserveAttempt<'_> {
        self.try_reserve_card_with(
            expected_sample_gen,
            figures,
            placed_bytes,
            bytes,
            |f, used_before, pending_pc, req| {
                let normal_cap = super::placeable_cap(f.local.budget, super::budget_triggers_low_vram(f.local.budget));
                used_before
                    .checked_add(req)
                    .is_some_and(|total| total <= f.placement_cap_with_pending(used_before, pending_pc, normal_cap))
            },
        )
    }

    /// Attempts an optional `Place::Card` reservation gated by `allow(figures,
    /// used_before, pending_pc, bytes)` while keeping `TRACKER` a leaf lock.
    #[allow(dead_code)]
    pub(crate) fn try_reserve_card_with(
        &self,
        expected_sample_gen: u64,
        figures: Option<super::Snapshot>,
        placed_bytes: u64,
        bytes: u64,
        allow: impl FnOnce(super::Snapshot, u64, u64, u64) -> bool,
    ) -> ReserveAttempt<'_> {
        self.with_state(|state| {
            if state.sample_gen != expected_sample_gen {
                return ReserveAttempt::StaleLook;
            }
            let card = state.segments[segment_index(Place::Card)];
            let pc = state.segments[segment_index(Place::Pc)];
            let Some(new_in_flight) = card.in_flight.checked_add(bytes) else {
                return ReserveAttempt::OverBudget;
            };
            if let Some(f) = figures {
                let Some(pending_card) = card.in_flight.checked_add(card.committed_since_sample) else {
                    return ReserveAttempt::OverBudget;
                };
                let pending_pc = pc.in_flight.saturating_add(pc.committed_since_sample);
                let Some(used_before) = f
                    .local
                    .used
                    .checked_add(pending_card)
                    .and_then(|u| u.checked_add(placed_bytes))
                else {
                    return ReserveAttempt::OverBudget;
                };
                if !allow(f, used_before, pending_pc, bytes) {
                    return ReserveAttempt::OverBudget;
                }
            }
            state.segments[segment_index(Place::Card)].in_flight = new_in_flight;
            ReserveAttempt::Reserved(Reservation {
                tracker: self,
                place: Place::Card,
                bytes,
                committed: false,
            })
        })
    }

    /// Marks the start of a DXGI `video_memory()` query; call outside `TRACKER`'s lock
    /// and finish with [`SampleGuard::finish`] once the query returns.
    pub(crate) fn begin_sample(&self) -> SampleGuard<'_> {
        let active = self.with_state(|state| {
            let Some(next) = state.active_samples.checked_add(1) else {
                return false;
            };
            if state.active_samples == 0 {
                for seg in &mut state.segments {
                    seg.committed_during_sample = 0;
                }
            }
            state.active_samples = next;
            true
        });
        SampleGuard { tracker: self, active }
    }

    /// Pending (`in_flight + committed_since_sample`) bytes for `place`.
    pub(crate) fn pending_bytes(&self, place: Place) -> u64 {
        self.with_state(|state| {
            let seg = state.segments[segment_index(place)];
            seg.in_flight.saturating_add(seg.committed_since_sample)
        })
    }

    /// Pending bytes for `(Place::Card, Place::Pc)` read atomically under one lock.
    pub(crate) fn pending_pair(&self) -> (u64, u64) {
        self.with_state(|state| {
            let card = state.segments[segment_index(Place::Card)];
            let pc = state.segments[segment_index(Place::Pc)];
            (
                card.in_flight.saturating_add(card.committed_since_sample),
                pc.in_flight.saturating_add(pc.committed_since_sample),
            )
        })
    }

    /// Current DXGI sample generation.
    #[allow(dead_code)]
    pub(crate) fn sample_gen(&self) -> u64 {
        self.with_state(|state| state.sample_gen)
    }
}

static TRACKER: Tracker = Tracker::new();

/// Returns the process-wide pre-driver allocation tracker.
#[allow(dead_code)]
pub(crate) fn tracker() -> &'static Tracker {
    &TRACKER
}

/// Unconditionally reserves `bytes` in `place` on the global tracker, failing
/// closed on `u64` overflow.
pub(crate) fn begin_unconditional(place: Place, bytes: u64) -> Option<Reservation<'static>> {
    if bytes == 0 {
        return None;
    }
    TRACKER.begin_unconditional(place, bytes)
}

/// Unconditionally reserves the 64 KiB-aligned committed-buffer footprint for
/// `size` bytes in `place` on the global tracker, failing closed on overflow.
#[allow(dead_code)]
pub(crate) fn begin_committed_buffer(place: Place, size: u64) -> Option<Reservation<'static>> {
    TRACKER.begin_committed_buffer(place, size)
}

/// Begins a DXGI `video_memory()` sample window on the global tracker.
pub(crate) fn begin_sample() -> SampleGuard<'static> {
    TRACKER.begin_sample()
}

/// Returns `in_flight + committed_since_sample` bytes for `place`.
pub(crate) fn pending_bytes(place: Place) -> u64 {
    TRACKER.pending_bytes(place)
}

/// Returns pending bytes for `(Place::Card, Place::Pc)` atomically.
pub(crate) fn pending_pair() -> (u64, u64) {
    TRACKER.pending_pair()
}

/// Returns the global tracker's current DXGI sample generation.
#[allow(dead_code)]
pub(crate) fn sample_gen() -> u64 {
    TRACKER.sample_gen()
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::{Figures, Snapshot};

    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;

    fn sample(local_budget: u64, local_used: u64, non_local_budget: u64, non_local_used: u64) -> Snapshot {
        let local = Figures {
            budget: local_budget,
            system: local_budget,
            used: local_used,
        };
        Snapshot::from_parts(local, non_local_budget, non_local_used, Some(false))
    }

    fn local_sample(budget: u64, used: u64) -> Snapshot {
        sample(budget, used, 0, 0)
    }

    fn segment(tracker: &Tracker, place: Place) -> Segment {
        tracker.with_state(|s| s.segments[segment_index(place)])
    }

    #[test]
    fn committed_buffer_bytes_aligns_to_64kib_and_rejects_overflow() {
        assert_eq!(committed_buffer_bytes(0), Some(64 << 10));
        assert_eq!(committed_buffer_bytes(1), Some(64 << 10));
        assert_eq!(committed_buffer_bytes(64 << 10), Some(64 << 10));
        assert_eq!(committed_buffer_bytes((64 << 10) + 1), Some(128 << 10));

        let max_aligned = u64::MAX - (COMMITTED_BUFFER_ALIGN - 1);
        assert_eq!(committed_buffer_bytes(max_aligned), Some(max_aligned));
        assert_eq!(committed_buffer_bytes(max_aligned + 1), None);
        assert_eq!(committed_buffer_bytes(u64::MAX), None);
    }

    #[test]
    fn committed_fallback_blocks_optional_budget_overshoot_before_driver_completes() {
        let tracker = Tracker::new();
        // 16 GiB budget -> 80% normal cap (12.8 GiB). Leave 80 MiB before cap.
        let cap = (16 * GB) / 10 * 8;
        let snap = local_sample(16 * GB, cap - 80 * MB);

        let pc_res = tracker.begin_committed_buffer(Place::Pc, 512 * MB).expect("pc fallback reserves");
        assert_eq!(tracker.pending_bytes(Place::Pc), 512 * MB);
        assert_eq!(tracker.pending_bytes(Place::Card), 0);

        let card_fallback = tracker
            .begin_committed_buffer(Place::Card, 64 * MB)
            .expect("required card fallback reserves");
        assert_eq!(tracker.pending_bytes(Place::Card), 64 * MB);

        // Before `card_fallback` completes driver allocation, an optional 32 MiB card placement must fail.
        assert!(matches!(
            tracker.try_reserve_card(0, Some(snap), 0, 32 * MB),
            ReserveAttempt::OverBudget
        ));

        // A 16 MiB optional placement still fits cleanly inside the remaining 16 MiB.
        let fits = match tracker.try_reserve_card(0, Some(snap), 0, 16 * MB) {
            ReserveAttempt::Reserved(r) => r,
            other => panic!("16 MiB should fit cleanly, got {other:?}"),
        };
        assert_eq!(fits.bytes(), 16 * MB);
        assert_eq!(fits.place(), Place::Card);
        assert_eq!(tracker.pending_bytes(Place::Card), 80 * MB);

        // Drop without commit -> rolls back both reservations cleanly.
        drop(fits);
        drop(card_fallback);
        drop(pc_res);
        assert_eq!(tracker.pending_pair(), (0, 0));
    }

    #[test]
    fn sample_guard_retains_commits_made_during_dxgi_refresh() {
        let tracker = Tracker::new();
        let before = tracker.begin_unconditional(Place::Card, 32 * MB).unwrap();
        before.commit();
        assert_eq!(tracker.pending_bytes(Place::Card), 32 * MB);

        // Begin DXGI query; another thread commits 16 MiB while the query is in flight.
        let guard = tracker.begin_sample();
        let during = tracker.begin_unconditional(Place::Card, 16 * MB).unwrap();
        during.commit();
        assert_eq!(tracker.pending_bytes(Place::Card), 48 * MB);

        // Failed sample retains all 48 MiB and does not bump generation.
        let gen0 = guard.finish(false);
        assert_eq!(gen0, 0);
        assert_eq!(tracker.pending_bytes(Place::Card), 48 * MB);

        // Successful sample absorbs the pre-sample 48 MiB, retaining only commits during it.
        let guard2 = tracker.begin_sample();
        let during2 = tracker.begin_unconditional(Place::Card, 8 * MB).unwrap();
        during2.commit();
        let gen1 = guard2.finish(true);
        assert_eq!(gen1, 1);
        assert_eq!(tracker.pending_bytes(Place::Card), 8 * MB);
        assert!(matches!(
            tracker.try_reserve_card(0, Some(local_sample(16 * GB, 0)), 0, MB),
            ReserveAttempt::StaleLook
        ));
    }

    #[test]
    fn no_double_charge_when_prereserved_token_commits_and_concurrent_never_overshoots() {
        use std::sync::{Arc, Barrier, Mutex};
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

        let tracker = Arc::new(Tracker::new());
        let budget = 16 * GB;
        let cap = budget / 10 * 8;
        let base_used = cap - 256 * MB;

        let true_used = Arc::new(AtomicU64::new(base_used));
        let published = Arc::new(Mutex::new((local_sample(budget, base_used), 0u64)));
        let stop = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(9));

        let mut workers = Vec::new();
        for tid in 0..8usize {
            let tracker = Arc::clone(&tracker);
            let true_used = Arc::clone(&true_used);
            let published = Arc::clone(&published);
            let barrier = Arc::clone(&barrier);
            workers.push(std::thread::spawn(move || {
                barrier.wait();
                for iter in 0..64usize {
                    let (snap, expected_gen) = *published.lock().unwrap();
                    let req = 8 * MB;
                    if let ReserveAttempt::Reserved(res) = tracker.try_reserve_card(expected_gen, Some(snap), 0, req) {
                        if (tid + iter) % 3 == 0 {
                            drop(res);
                        } else {
                            true_used.fetch_add(req, Ordering::SeqCst);
                            res.commit();
                        }
                    }
                }
            }));
        }

        let refresher = {
            let tracker = Arc::clone(&tracker);
            let true_used = Arc::clone(&true_used);
            let published = Arc::clone(&published);
            let stop = Arc::clone(&stop);
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                while !stop.load(Ordering::Relaxed) {
                    let guard = tracker.begin_sample();
                    let observed = true_used.load(Ordering::SeqCst);
                    let new_gen = guard.finish(true);
                    let mut p = published.lock().unwrap();
                    *p = (local_sample(budget, observed), new_gen);
                    std::thread::yield_now();
                }
            })
        };

        for w in workers {
            w.join().expect("worker joined");
        }
        stop.store(true, Ordering::Relaxed);
        refresher.join().expect("refresher joined");

        assert_eq!(segment(&tracker, Place::Card).in_flight, 0);
        let final_used = true_used.load(Ordering::SeqCst);
        assert!(final_used <= cap, "committed usage ({final_used}) overshot cap ({cap})");
    }
}
