//! Which recorded command lists an alias-pool heap eviction waits for.
//!
//! When a title replaces an alias-pool layout whose heaps still carry zombie
//! COM references (`poolheap::Evicted`), calling `ID3D12Device::Evict` while a
//! pre-recorded copy/clear-only command list has not yet been submitted would
//! leave that list referencing evicted VRAM when submitted later (and even with
//! `LARP_HOLD_FREED=1`, `host::evict_stale_live_lists` may evict abandoned pins
//! after 3-6 s and still promote `Evicted` to run `Evict()`).
//!
//! Every `HostList` that records GPU work or touches a resource counts itself
//! here on one of two cache-line-isolated sides (selected by the low bit of a
//! monotonic generation counter), unconditionally regardless of
//! `LARP_HOLD_FREED`.
//!
//! **Two-sided generation gate:** an eviction calling [`after`] advances the
//! generation once the previous closing side is empty, and fires
//! [`Waited::Out`] only once the side left behind drains to zero (lists entered
//! afterwards do not block it).
//!
//! **10 s timeout cap:** a closed list that the title never submits or resets
//! would hold evictions indefinitely. Once [`LONG_MS`] elapses, [`frame`] fires
//! [`Waited::GivenUp`]: `poolheap` skips `ID3D12Device::Evict()` and drops its
//! heap references off-thread so the heap stays resident until its last
//! resource goes.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Mutex, MutexGuard};

/// How long an eviction waits for pre-recorded lists before giving up.
const LONG_MS: u64 = 10_000;

/// Outcome passed to an [`after`] callback.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Waited {
    /// Every list counted when the wait began has ended (submitted, reset,
    /// empty-closed, or dropped).
    Out,
    /// At least one list stayed live for [`LONG_MS`]; skip eviction.
    GivenUp,
}

type Then = Box<dyn FnOnce(Waited) + Send>;

/// Cache-line-isolated counter so recording threads do not bounce each other's
/// cache line across cores.
#[repr(align(128))]
struct Side(AtomicU64);

struct Gate {
    /// Starts at 1; `0` means not entered ([`AtomicHeld`]).
    generation: AtomicU64,
    inside: [Side; 2],
    /// Fast-path flag read by [`Gate::leave`] / [`Gate::leave_counts`] without
    /// acquiring `line` when no eviction is waiting.
    waits: AtomicBool,
    line: Mutex<Line>,
}

/// Waiting callbacks paired with the millisecond timestamp when queued.
struct Line {
    /// Waiting for the side that `generation` has already left behind.
    closing: Option<(u64, Vec<(u64, Then)>)>,
    /// Waiting for lists currently entering `generation`.
    next: Vec<(u64, Then)>,
}

static GATE: Gate = Gate::new();

impl Gate {
    const fn new() -> Self {
        Gate {
            generation: AtomicU64::new(1),
            inside: [const { Side(AtomicU64::new(0)) }; 2],
            waits: AtomicBool::new(false),
            line: Mutex::new(Line {
                closing: None,
                next: Vec::new(),
            }),
        }
    }

    #[inline]
    fn side(&self, generation: u64) -> &AtomicU64 {
        &self.inside[(generation & 1) as usize].0
    }

    /// Counts a list in and returns the generation it must later leave.
    ///
    /// All operations use `SeqCst` so either `go_on` observes this increment on
    /// `generation`, or this loop observes the advanced generation, undoes the
    /// increment, and retries on the new side.
    #[inline]
    fn enter(&self) -> u64 {
        loop {
            let generation = self.generation.load(SeqCst);
            self.side(generation).fetch_add(1, SeqCst);
            if self.generation.load(SeqCst) == generation {
                return generation;
            }
            self.leave(generation);
        }
    }

    #[inline]
    fn leave(&self, generation: u64) {
        if self.side(generation).fetch_sub(1, SeqCst) == 1 && self.waits.load(SeqCst) {
            self.go_on();
        }
    }

    #[inline]
    fn leave_counts(&self, drop_side: [u64; 2]) {
        let mut hit_zero = false;
        if drop_side[0] != 0 {
            let prev = self.inside[0].0.fetch_sub(drop_side[0], SeqCst);
            debug_assert!(prev >= drop_side[0]);
            if prev == drop_side[0] {
                hit_zero = true;
            }
        }
        if drop_side[1] != 0 {
            let prev = self.inside[1].0.fetch_sub(drop_side[1], SeqCst);
            debug_assert!(prev >= drop_side[1]);
            if prev == drop_side[1] {
                hit_zero = true;
            }
        }
        if hit_zero && self.waits.load(SeqCst) {
            self.go_on();
        }
    }

    fn after(&self, now: u64, then: Then) {
        {
            let mut line = self.line();
            line.next.push((now, then));
            self.waits.store(true, SeqCst);
        }
        self.go_on();
    }

    fn line(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Advances `generation` when possible and invokes callbacks whose side has
    /// drained, strictly outside the `line` mutex.
    #[cold]
    fn go_on(&self) {
        let mut out = Vec::new();
        {
            let mut line = self.line();
            loop {
                match line.closing.take() {
                    Some((left, waiting)) if self.side(left).load(SeqCst) != 0 => {
                        line.closing = Some((left, waiting));
                        break;
                    }
                    Some((_, waiting)) => out.extend(waiting),
                    None if line.next.is_empty() => {
                        self.waits.store(false, SeqCst);
                        break;
                    }
                    None => {
                        let left = self.generation.fetch_add(1, SeqCst);
                        line.closing = Some((left, std::mem::take(&mut line.next)));
                    }
                }
            }
        }
        for (_, then) in out {
            then(Waited::Out);
        }
    }

    /// Expires callbacks that have waited at least [`LONG_MS`], invoking them
    /// strictly outside the `line` mutex.
    fn look(&self, now: u64) {
        let mut out = Vec::new();
        {
            let mut line = self.line();
            out.extend(
                line.next
                    .extract_if(.., |waiting| now.saturating_sub(waiting.0) >= LONG_MS),
            );
            // Keep `closing` set (even with an empty `Vec`) until `side(left)` drains
            // so `go_on` never advances past a side that still has live lists.
            if let Some((_, waiting)) = &mut line.closing {
                out.extend(
                    waiting.extract_if(.., |w| now.saturating_sub(w.0) >= LONG_MS),
                );
            }
        }
        for (_, then) in out {
            then(Waited::GivenUp);
        }
    }
}

/// Thread-safe per-`HostList` membership token in [`GATE`].
///
/// Steady-state cost after the list's first GPU command is one `Relaxed` load
/// and a predicted-not-taken branch. Dropping always leaves the gate so no
/// generation count can leak.
#[derive(Default)]
pub(crate) struct AtomicHeld(AtomicU64);

impl AtomicHeld {
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    #[inline(always)]
    pub(crate) fn is_active(&self) -> bool {
        self.0.load(Relaxed) != 0
    }

    /// Counts this list on the current generation if not already counted.
    #[inline(always)]
    pub(crate) fn enter(&self) {
        if self.0.load(Relaxed) == 0 {
            self.enter_cold(&GATE);
        }
    }

    #[cold]
    #[inline(never)]
    fn enter_cold(&self, gate: &Gate) {
        let generation = gate.enter();
        if self
            .0
            .compare_exchange(0, generation, AcqRel, Relaxed)
            .is_err()
        {
            gate.leave(generation);
        }
    }

    /// Detaches and returns this list's generation (`0` if not entered) for
    /// batched release via [`leave_batch`].
    #[inline]
    pub(crate) fn take(&self) -> u64 {
        if self.0.load(Relaxed) != 0 {
            self.0.swap(0, AcqRel)
        } else {
            0
        }
    }

    /// Lock-free detach for uniquely owned `HostList` release/drop paths.
    #[inline]
    pub(crate) fn take_mut(&mut self) -> u64 {
        std::mem::replace(self.0.get_mut(), 0)
    }

    /// Leaves the gate if currently entered.
    #[inline]
    pub(crate) fn leave(&self) {
        self.leave_in(&GATE);
    }

    #[inline]
    fn leave_in(&self, gate: &Gate) {
        let generation = self.take();
        if generation != 0 {
            gate.leave(generation);
        }
    }
}

impl Drop for AtomicHeld {
    fn drop(&mut self) {
        let generation = self.take_mut();
        if generation != 0 {
            GATE.leave(generation);
        }
    }
}

/// Releases a batch of detached generations (at most two `SeqCst` `fetch_sub`s).
pub(crate) fn leave_batch(generations: &[u64]) {
    let mut drop_side = [0u64; 2];
    for &g in generations {
        if g != 0 {
            drop_side[(g & 1) as usize] += 1;
        }
    }
    if drop_side[0] != 0 || drop_side[1] != 0 {
        GATE.leave_counts(drop_side);
    }
}

/// Runs `then` once every list counted right now has ended (immediately if
/// none is active), or with [`Waited::GivenUp`] after [`LONG_MS`].
pub(crate) fn after(then: impl FnOnce(Waited) + Send + 'static) {
    GATE.after(crate::host::now_ms(), Box::new(then));
}

/// Checks whether any queued eviction has exceeded [`LONG_MS`].
/// One relaxed load when nothing waits. Must be called with no lock held.
pub(crate) fn frame() {
    if GATE.waits.load(Relaxed) {
        GATE.look(crate::host::now_ms());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn waiting(gate: &Gate, now: u64) -> impl Fn() -> Option<Waited> + 'static {
        let said = Arc::new(Mutex::new(None));
        let told = said.clone();
        gate.after(now, Box::new(move |how| *told.lock().unwrap() = Some(how)));
        move || *said.lock().unwrap()
    }

    #[test]
    fn waits_for_lists_counted_before_and_no_other() {
        let gate = Gate::new();
        assert_eq!(waiting(&gate, 0)(), Some(Waited::Out), "no list: at once");

        let (a, b) = (gate.enter(), gate.enter());
        let first = waiting(&gate, 0);
        let c = gate.enter();
        let second = waiting(&gate, 0);

        gate.leave(a);
        assert_eq!((first(), second()), (None, None), "one of two still live");

        gate.leave(b);
        assert_eq!(
            (first(), second()),
            (Some(Waited::Out), None),
            "later list must not hold earlier eviction"
        );

        let d = gate.enter();
        gate.leave(c);
        assert_eq!(second(), Some(Waited::Out), "newer list must not hold second eviction");
        assert!(!gate.waits.load(SeqCst));

        gate.leave(d);
        assert_eq!(waiting(&gate, 0)(), Some(Waited::Out));
    }

    #[test]
    fn list_that_never_ends_gives_up_after_ten_seconds() {
        let gate = Gate::new();
        let kept = gate.enter();
        let first = waiting(&gate, 0);
        let second = waiting(&gate, 5_000);

        gate.look(LONG_MS - 1);
        assert_eq!((first(), second()), (None, None));

        gate.look(LONG_MS);
        assert_eq!((first(), second()), (Some(Waited::GivenUp), None));

        gate.look(LONG_MS + 5_000);
        assert_eq!(second(), Some(Waited::GivenUp));

        let third = waiting(&gate, 20_000);
        gate.leave(kept);
        assert_eq!(third(), Some(Waited::Out), "gate recovers cleanly once stuck list ends");
        assert!(!gate.waits.load(SeqCst));
    }

    #[test]
    fn atomic_held_enters_once_and_releases_cleanly_by_batch() {
        let gate = Gate::new();
        let h1 = AtomicHeld::new();
        let h2 = AtomicHeld::new();

        assert!(!h1.is_active());
        h1.enter_cold(&gate);
        let g1 = h1.0.load(Relaxed);
        assert!(h1.is_active());
        assert_ne!(g1, 0);

        // Entering a second time must not double-count.
        h1.enter_cold(&gate);
        assert_eq!(h1.0.load(Relaxed), g1);
        assert_eq!(gate.side(g1).load(SeqCst), 1);

        let w = waiting(&gate, 0);
        h2.enter_cold(&gate);
        let g2 = h2.0.load(Relaxed);
        assert_eq!(w(), None);

        let mut drop_side = [0u64; 2];
        let t1 = h1.take();
        assert_eq!(t1, g1);
        assert_eq!(h1.take(), 0);
        drop_side[(t1 & 1) as usize] += 1;
        gate.leave_counts(drop_side);
        assert_eq!(w(), Some(Waited::Out));

        h2.leave_in(&gate);
        assert!(!h2.is_active());
        h2.leave_in(&gate);
        assert_eq!(gate.inside[0].0.load(SeqCst), 0);
        assert_eq!(gate.inside[1].0.load(SeqCst), 0);
        assert_ne!(g2, 0);
    }

    #[test]
    fn nothing_goes_before_lists_of_other_threads() {
        let gate = Gate::new();
        let clock = AtomicU64::new(1);
        let since = [const { AtomicU64::new(0) }; 4];
        let done = AtomicBool::new(false);

        std::thread::scope(|s| {
            let (gate, clock, done) = (&gate, &clock, &done);
            let recorders: Vec<_> = since
                .iter()
                .map(|since| {
                    s.spawn(move || {
                        for _ in 0..20_000 {
                            let place = gate.enter();
                            since.store(clock.fetch_add(1, SeqCst), SeqCst);
                            std::hint::spin_loop();
                            since.store(0, SeqCst);
                            gate.leave(place);
                        }
                    })
                })
                .collect();
            let since = &since;
            let waiter = s.spawn(move || {
                while !done.load(SeqCst) {
                    let asked = clock.fetch_add(1, SeqCst);
                    let gone = waiting(gate, 0);
                    while gone().is_none() {
                        std::thread::yield_now();
                    }
                    for since in since {
                        let at = since.load(SeqCst);
                        assert!(at == 0 || at > asked, "a list from before is still active");
                    }
                }
            });
            for r in recorders {
                r.join().unwrap();
            }
            done.store(true, SeqCst);
            waiter.join().unwrap();
        });
        assert_eq!(
            [gate.inside[0].0.load(SeqCst), gate.inside[1].0.load(SeqCst)],
            [0, 0]
        );
    }
}
