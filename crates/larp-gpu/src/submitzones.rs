//! The submit path's zones in the profiler (builds that are its client,
//! `larp_tracy::ON`; nothing otherwise): the title's queue calls and
//! present, the frame event wait, the layer's places around a submission
//! ([`enter`]), the stages of a submission one after another inside it
//! ([`submission`], [`to`]), and the waits and host calls inside those
//! ([`within`], [`host`]).
//!
//! A place entered is a zone until its guard goes; a stage is a zone from
//! its [`to`] until the next one or the end of the place it is in. A place
//! entered inside a stage is a zone inside the stage's, its own stages end
//! with it, and the stage goes on after it: zones end in the order they
//! began.
//! A reader of the trace finds the frames by "the title's present".

use std::cell::RefCell;
use std::time::Instant;
use larp_tracy::Zone;

/// A place or stage that has a zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Place {
    // `Host::submit`, stage by stage.
    /// Waiting for the submission lock.
    Lock,
    /// `plan_card_order`.
    Plan,
    /// `late_blocked` and the settle or wait it asks for.
    Blocked,
    /// The sweep, with the settle made for it.
    Sweep,
    /// `make_waiting`, `shadow::preparing`.
    Begin,
    /// The one write-watch asking, its rechecks and the settles they ask for.
    AskOnce,
    /// `run_deferred` of each list (with its planned fills' wait).
    Steps,
    /// `prelude` of each list.
    Preludes,
    /// `Batch::flush`.
    Flush,
    /// `ask_once_end`, `take_snapshots`, the settle for card results.
    Snapshots,
    PiecesSend,
    TextureSend,
    SmallSend,
    CardBefore,
    /// The host's `ExecuteCommandLists` of the lists, its `Signal`, the
    /// card clock's signal.
    Execute,
    /// After the send: the ranges the flight declares, until the return.
    After,
    /// A submission that is waited for: from its execute to the return.
    Sync,
    // Outside `Host::submit`.
    /// The title's `ExecuteCommandLists`, outside what is below.
    Queue,
    /// `execute_late` around its submission: joining the line of flights.
    Join,
    /// `execute_late` after the join: the settle or wait it asks for
    /// (fewer than 256 lists in the air; bottom-of-pipe writes).
    Most,
    /// `land`: landed flights' lists reset and kept.
    Land,
    /// `queue::release_held`, outside the submissions it makes.
    Release,
    /// The title's present, outside the above.
    Present,
    /// The title's queue `Signal`.
    Signal,
    /// The title's queue `Wait`.
    Wait,
    /// The frame event wait (`frame::wait`, sleeping to the tick).
    FrameWait,
}

/// A wait or host call inside a place ([`within`]).
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// Waiting for flights to land, or for the card.
    Landings,
    /// Waiting for the submission lock outside a submission.
    #[allow(dead_code)]
    Lock,
    /// A host call of the layer's own: list resets and closes,
    /// `ExecuteCommandLists`, `UpdateTileMappings`, signals.
    Host,
}

/// Single-segment threshold above which `record_place` is emitted immediately
/// (so `LARP_SLOW_CALL_MS`, whose minimum positive threshold is `1 ms`, sees
/// exact per-call durations without false positives from batched sub-ms steps).
const IMMEDIATE_FLUSH_US: u64 = 1_000;

const ALL_PLACES: [Place; crate::hitch::PLACE_COUNT] = [
    Place::Lock,
    Place::Plan,
    Place::Blocked,
    Place::Sweep,
    Place::Begin,
    Place::AskOnce,
    Place::Steps,
    Place::Preludes,
    Place::Flush,
    Place::Snapshots,
    Place::PiecesSend,
    Place::TextureSend,
    Place::SmallSend,
    Place::CardBefore,
    Place::Execute,
    Place::After,
    Place::Sync,
    Place::Queue,
    Place::Join,
    Place::Most,
    Place::Land,
    Place::Release,
    Place::Present,
    Place::Signal,
    Place::Wait,
    Place::FrameWait,
];

const _: () = {
    assert!(crate::hitch::PLACE_COUNT <= 32);
    let mut i = 0;
    while i < crate::hitch::PLACE_COUNT {
        assert!(ALL_PLACES[i] as usize == i);
        i += 1;
    }
};

struct SubmitAccum {
    /// Total exclusive microseconds per stage for `LARP_SLOW_SUBMIT_MS` logging.
    stages: [u64; crate::hitch::PLACE_COUNT],
    /// Sub-millisecond microseconds buffered until submission end to avoid
    /// per-list global `PLACE_US` atomic `fetch_add` contention (`V4-B4`).
    pending: [u64; crate::hitch::PLACE_COUNT],
    /// Bitmask of non-zero entries in `pending`.
    pending_mask: u32,
}

impl SubmitAccum {
    const fn new() -> Self {
        Self {
            stages: [0u64; crate::hitch::PLACE_COUNT],
            pending: [0u64; crate::hitch::PLACE_COUNT],
            pending_mask: 0,
        }
    }

    fn flush_pending(&mut self, mut emit: impl FnMut(Place, u64)) {
        let mut mask = self.pending_mask;
        self.pending_mask = 0;
        let max_chunk = IMMEDIATE_FLUSH_US - 1;
        while mask != 0 {
            let idx = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mut rem = self.pending[idx];
            self.pending[idx] = 0;
            let place = ALL_PLACES[idx];
            while rem > 0 {
                let chunk = rem.min(max_chunk);
                emit(place, chunk);
                rem -= chunk;
            }
        }
    }
}

struct TimingState {
    active: Option<(Place, Instant)>,
    submit: Option<SubmitAccum>,
}

impl TimingState {
    const fn new() -> Self {
        Self { active: None, submit: None }
    }

    #[inline]
    fn charge(&mut self, place: Place, us: u64, mut emit: impl FnMut(Place, u64)) {
        if us == 0 {
            return;
        }
        if let Some(accum) = self.submit.as_mut() {
            let idx = place as usize;
            if idx < accum.stages.len() {
                accum.stages[idx] = accum.stages[idx].saturating_add(us);
                if us < IMMEDIATE_FLUSH_US {
                    accum.pending[idx] = accum.pending[idx].saturating_add(us);
                    accum.pending_mask |= 1u32 << idx;
                    return;
                }
            }
        }
        emit(place, us);
    }

    fn push(&mut self, place: Place, now: Instant, emit: impl FnMut(Place, u64)) -> Option<Place> {
        let prev = self.active.replace((place, now));
        if let Some((prev_place, t0)) = prev {
            let us = now.saturating_duration_since(t0).as_micros() as u64;
            self.charge(prev_place, us, emit);
            Some(prev_place)
        } else {
            None
        }
    }

    fn begin_submission(&mut self, now: Instant, emit: impl FnMut(Place, u64)) -> (Option<Place>, bool) {
        let outer = self.push(Place::Lock, now, emit);
        let owns_submit = if self.submit.is_none() {
            self.submit = Some(SubmitAccum::new());
            true
        } else {
            false
        };
        (outer, owns_submit)
    }

    fn transition(&mut self, place: Place, now_fn: impl FnOnce() -> Instant, emit: impl FnMut(Place, u64)) -> bool {
        if self.active.is_some_and(|(cur, _)| cur == place) {
            return false;
        }
        let now = now_fn();
        let _ = self.push(place, now, emit);
        true
    }

    fn pop(
        &mut self,
        outer_place: Option<Place>,
        owns_submit: bool,
        now: Instant,
        mut emit: impl FnMut(Place, u64),
    ) -> Option<[u64; crate::hitch::PLACE_COUNT]> {
        if let Some((cur, t0)) = self.active.take() {
            let us = now.saturating_duration_since(t0).as_micros() as u64;
            self.charge(cur, us, &mut emit);
        }
        if let Some(outer_p) = outer_place {
            self.active = Some((outer_p, now));
        }
        if owns_submit {
            if let Some(mut accum) = self.submit.take() {
                accum.flush_pending(emit);
                return Some(accum.stages);
            }
        }
        None
    }
}

thread_local! {
    /// The zone of the stage this thread is in.
    static STAGE: RefCell<Option<Zone>> = const { RefCell::new(None) };
    /// Active hitch-timing stage and per-submission accumulator (single TLS slot).
    static TIMING: RefCell<TimingState> = const { RefCell::new(TimingState::new()) };
}

fn of(place: Place) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match place {
        Place::Lock => at!("submit: the submission lock"),
        Place::Plan => at!("submit: plan_card_order"),
        Place::Blocked => at!("submit: late_blocked"),
        Place::Sweep => at!("submit: sweep"),
        Place::Begin => at!("submit: make_waiting"),
        Place::AskOnce => at!("submit: the write-watch asking"),
        Place::Steps => at!("submit: steps (copies, refreshes, fills)"),
        Place::Preludes => at!("submit: preludes"),
        Place::Flush => at!("submit: flushes"),
        Place::Snapshots => at!("submit: snapshots"),
        Place::PiecesSend => at!("submit: pieces_send"),
        Place::TextureSend => at!("submit: texture_send"),
        Place::SmallSend => at!("submit: small_send"),
        Place::CardBefore => at!("submit: card_before"),
        Place::Execute => at!("submit: execute and signal"),
        Place::After => at!("submit: after the send"),
        Place::Sync => at!("submit: waited-for submission"),
        Place::Queue => at!("the title's ExecuteCommandLists"),
        Place::Join => at!("execute_late: join the line"),
        Place::Most => at!("execute_late: the wait under 256 lists"),
        Place::Land => at!("land: lists reset"),
        Place::Release => at!("release_held"),
        Place::Present => at!("the title's present"),
        Place::Signal => at!("the title's queue Signal"),
        Place::Wait => at!("the title's queue Wait"),
        Place::FrameWait => at!("frame event wait"),
    })
}

/// A place's zone and the stage it interrupts, until the guard goes.
#[must_use]
pub(crate) struct Opened {
    zone: Option<Zone>,
    outer: Option<Zone>,
    outer_place: Option<Place>,
    submit_start: Option<Instant>,
    owns_submit: bool,
    timed: bool,
}

#[cold]
#[inline(never)]
fn push_stage_time(place: Place) -> Option<Place> {
    let now = Instant::now();
    TIMING.with(|cell| cell.borrow_mut().push(place, now, crate::hitch::record_place))
}

#[cold]
#[inline(never)]
fn begin_submission_time() -> (Option<Place>, Instant, bool) {
    let now = Instant::now();
    TIMING.with(|cell| {
        let (outer, owns_submit) = cell.borrow_mut().begin_submission(now, crate::hitch::record_place);
        (outer, now, owns_submit)
    })
}

#[cold]
#[inline(never)]
fn transition_stage_time(place: Place) {
    TIMING.with(|cell| {
        let _ = cell
            .borrow_mut()
            .transition(place, Instant::now, crate::hitch::record_place);
    });
}

#[cold]
#[inline(never)]
fn transition_tracy(place: Place) {
    drop(STAGE.with(|s| s.take()));
    if larp_tracy::connected() {
        let next = of(place);
        STAGE.with(|s| *s.borrow_mut() = Some(next));
    }
}

/// In `place` until the guard goes.
#[inline]
pub(crate) fn enter(place: Place) -> Opened {
    let (zone, outer) = if larp_tracy::ON {
        let z = of(place);
        let o = STAGE.with(|s| s.take());
        (Some(z), o)
    } else {
        (None, None)
    };
    let timed = crate::hitch::enabled();
    let outer_place = if timed { push_stage_time(place) } else { None };
    Opened { zone, outer, outer_place, submit_start: None, owns_submit: false, timed }
}

/// `Host::submit` until the guard goes: its first stage is the lock.
#[inline]
pub(crate) fn submission() -> Opened {
    let (zone, outer) = if larp_tracy::ON {
        let z = larp_tracy::zone!("submission");
        let o = STAGE.with(|s| s.replace(Some(of(Place::Lock))));
        (Some(z), o)
    } else {
        (None, None)
    };
    let timed = crate::hitch::enabled();
    let (outer_place, submit_start, owns_submit) = if timed {
        let (outer_p, now, owns) = begin_submission_time();
        (outer_p, Some(now), owns)
    } else {
        (None, None, false)
    };
    Opened { zone, outer, outer_place, submit_start, owns_submit, timed }
}

impl Opened {
    #[cold]
    #[inline(never)]
    fn drop_timed(&mut self) {
        let now = Instant::now();
        let stages = TIMING.with(|cell| {
            cell.borrow_mut()
                .pop(self.outer_place, self.owns_submit, now, crate::hitch::record_place)
        });
        if let Some(t0) = self.submit_start {
            crate::hitch::record_submit(
                now.saturating_duration_since(t0).as_micros() as u64,
                stages.as_ref(),
            );
        }
    }

    #[cold]
    #[inline(never)]
    fn drop_tracy(&mut self) {
        // Its last stage, then itself, then the stage it interrupted
        // goes on: zones end in the order they began.
        drop(STAGE.with(|s| s.take()));
        drop(self.zone.take());
        let outer = self.outer.take();
        STAGE.with(|s| *s.borrow_mut() = outer);
    }
}

impl Drop for Opened {
    #[inline]
    fn drop(&mut self) {
        if self.timed {
            self.drop_timed();
        }
        if larp_tracy::ON {
            self.drop_tracy();
        }
    }
}

/// The next stage of a submission (or the next part of a place).
///
/// On unprofiled release runs (`!hitch::enabled()` and `!larp_tracy::ON`), this
/// inlines to a single relaxed atomic check with zero `Instant::now()` / QPC
/// calls or TLS lookups. When `LARP_HITCH_MS` (or `LARP_SLOW_*` / `LARP_MID_*`)
/// is active, full exclusive per-stage attribution is preserved. `tracy` builds
/// without `LARP_HITCH_MS` also skip `Instant::now()` and record spans via
/// `tracy_client` (RDTSC).
#[inline]
pub(crate) fn to(place: Place) {
    if crate::hitch::enabled() {
        transition_stage_time(place);
    }
    if larp_tracy::ON {
        transition_tracy(place);
    }
}

/// A wait or host call, a zone until it goes.
#[inline]
pub(crate) fn within(kind: Kind) -> Zone {
    use larp_tracy::location as at;
    if !larp_tracy::connected() {
        return Zone::off();
    }
    Zone::at(match kind {
        Kind::Landings => at!("wait: landings or the card"),
        Kind::Lock => at!("wait: the submission lock"),
        Kind::Host => at!("host call"),
    })
}

/// `f`, a host call of the layer's own ([`Kind::Host`]).
#[inline]
pub(crate) fn host<R>(f: impl FnOnce() -> R) -> R {
    let _host = within(Kind::Host);
    f()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn timing_state_skips_same_stage_and_batches_sub_ms_without_false_slow_call() {
        let mut state = TimingState::new();
        let mut emitted: Vec<(Place, u64)> = Vec::new();
        let mut t = Instant::now();

        // Outer `Queue` place before `submission`.
        assert_eq!(state.push(Place::Queue, t, |p, us| emitted.push((p, us))), None);
        t += Duration::from_micros(300);

        // Pre-submit `Queue` work flushes directly outside the submission accumulator.
        let (outer, owns) = state.begin_submission(t, |p, us| emitted.push((p, us)));
        assert_eq!((outer, owns), (Some(Place::Queue), true));
        assert_eq!(emitted, vec![(Place::Queue, 300)]);
        emitted.clear();

        // 20 alternating 800 us `Steps` and 0 us `Preludes` segments (16,000 us total).
        for _ in 0..20 {
            let mut now_calls = 0;
            let changed = state.transition(
                Place::Steps,
                || {
                    now_calls += 1;
                    t
                },
                |p, us| emitted.push((p, us)),
            );
            assert!(changed);
            assert_eq!(now_calls, 1);
            // Redundant transition to the same stage skips `now_fn` (QPC).
            let dup = state.transition(
                Place::Steps,
                || panic!("same-stage transition must not sample Instant::now"),
                |p, us| emitted.push((p, us)),
            );
            assert!(!dup);
            t += Duration::from_micros(800);
            assert!(state.transition(Place::Preludes, || t, |p, us| emitted.push((p, us))));
        }
        // None of the sub-ms segments should have flushed yet.
        assert!(emitted.is_empty());

        // A single 2,500 us `Preludes` segment (>= 1 ms) flushes immediately on transition.
        t += Duration::from_micros(2_500);
        assert!(state.transition(Place::Flush, || t, |p, us| emitted.push((p, us))));
        assert_eq!(emitted, vec![(Place::Preludes, 2_500)]);

        // End submission; buffered sub-ms buckets flush in chunks < 1,000 us.
        t += Duration::from_micros(50);
        let stages = state
            .pop(outer, owns, t, |p, us| emitted.push((p, us)))
            .expect("submission stages");
        assert_eq!(stages[Place::Queue as usize], 0);
        assert_eq!(stages[Place::Steps as usize], 16_000);
        assert_eq!(stages[Place::Preludes as usize], 2_500);
        assert_eq!(stages[Place::Flush as usize], 50);

        let steps_sum: u64 = emitted.iter().filter(|&&(p, _)| p == Place::Steps).map(|&(_, u)| u).sum();
        assert_eq!(steps_sum, 16_000);
        for &(p, u) in &emitted {
            if p == Place::Steps {
                assert!(u < IMMEDIATE_FLUSH_US, "batched sub-ms chunk must stay < 1 ms, got {u}");
            }
        }
        assert_eq!(state.active, Some((Place::Queue, t)));
        // Exiting outer `Queue` outside submission emits directly.
        t += Duration::from_micros(120);
        emitted.clear();
        assert!(state.pop(None, false, t, |p, us| emitted.push((p, us))).is_none());
        assert_eq!(emitted, vec![(Place::Queue, 120)]);
    }
}
