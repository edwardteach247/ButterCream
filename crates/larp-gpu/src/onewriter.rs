// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Legend[FAC] (FiXaFAiL)
// Provenance: LEGEND-FAC-ORIG-2026
// Repository: https://github.com/fixafail/Legend
// Adapted for ButterCreme FullNative (adds LARP_ONEWRITER A/B toggle & RAII guard).
//! One writer at a time per slot: for work that threads find done or do
//! themselves, where each slot's work is its own (e.g., rewriting the title's
//! 62 global table blocks on first bind in a frame).
//!
//! One global lock for all slots forces threads rewriting *different* blocks
//! to wait behind one another. With `LARP_ONEWRITER` enabled (default ON; `=0`
//! disables for A/B comparison), each slot has its own writer state and
//! condvar so disjoint blocks proceed in parallel while duplicate writers for
//! the same block still serialize cleanly.
//!
//! Rewriting one slot may transitively ask for another slot on the same
//! thread. [`OneWriter::claim`] detects cycles before waiting and returns
//! [`Claim::Circle`] instead of deadlocking.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

/// Whether per-slot parallel writers are enabled (`LARP_ONEWRITER`, default ON;
/// `0`/`off`/`false`/`no` serializes disjoint slots for A/B comparison).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_ONEWRITER").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(
            on,
            "onewriter: per-block global table writer locks (LARP_ONEWRITER)"
        );
        on
    })
}

/// Returns a stable, non-zero identifier unique to the calling thread.
pub fn this_thread() -> u32 {
    static NEXT: AtomicU32 = AtomicU32::new(1);
    thread_local! {
        static ID: u32 = {
            loop {
                let id = NEXT.fetch_add(1, Ordering::Relaxed);
                if id != 0 {
                    break id;
                }
            }
        };
    }
    ID.with(|&id| id)
}

/// Outcome of [`OneWriter::claim`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Claim {
    /// The slot's work belongs to the caller until [`OneWriter::done`] (or guard drop).
    Mine,
    /// The slot's work was already done before entry or finished while waiting.
    Done,
    /// The caller already owns this slot (re-entrant bind on the same thread).
    Inside,
    /// Waiting would deadlock: the slot's writer waits (directly or transitively)
    /// for a slot the caller currently owns.
    Circle,
}

struct State<const N: usize> {
    /// Thread currently writing each slot (`0` = none).
    writer: [u32; N],
    /// Threads currently waiting, each paired with the slot it waits for.
    waiting: Vec<(u32, usize)>,
    /// Owner when `LARP_ONEWRITER=0` global serialization fallback is active.
    global_owner: u32,
    /// Number of slots currently held by `global_owner`.
    global_depth: usize,
}

impl<const N: usize> State<N> {
    /// True if waiting on `slot` from thread `me` would form a wait-for cycle.
    fn waits_for(&self, slot: usize, me: u32) -> bool {
        let mut cur = self.writer[slot];
        let mut hops = 0usize;
        while cur != 0 {
            if cur == me {
                return true;
            }
            // Bound walk even if caller state were somehow corrupted.
            if hops > self.waiting.len() + N {
                return true;
            }
            hops += 1;
            match self.waiting.iter().find(|&&(tid, _)| tid == cur) {
                Some(&(_, next_slot)) => cur = self.writer[next_slot],
                None => return false,
            }
        }
        false
    }

    fn release_slot(&mut self, slot: usize, me: u32) -> bool {
        if self.writer[slot] == me {
            self.writer[slot] = 0;
        }
        if self.global_owner == me && self.global_depth > 0 {
            self.global_depth -= 1;
            if self.global_depth == 0 {
                self.global_owner = 0;
                return true;
            }
        }
        false
    }
}

/// Per-slot writer coordinator with transitive wait-for cycle detection.
pub struct OneWriter<const N: usize> {
    state: Mutex<State<N>>,
    free: [Condvar; N],
    global_free: Condvar,
    /// Override for unit tests; production uses [`enabled`].
    force_mode: AtomicU32, // 0 = env, 1 = disabled (single lock), 2 = enabled (per-slot)
}

impl<const N: usize> Default for OneWriter<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> OneWriter<N> {
    pub const fn new() -> Self {
        Self {
            state: Mutex::new(State {
                writer: [0; N],
                waiting: Vec::new(),
                global_owner: 0,
                global_depth: 0,
            }),
            free: [const { Condvar::new() }; N],
            global_free: Condvar::new(),
            force_mode: AtomicU32::new(0),
        }
    }

    #[cfg(test)]
    const fn new_with_mode(sharded: bool) -> Self {
        Self {
            state: Mutex::new(State {
                writer: [0; N],
                waiting: Vec::new(),
                global_owner: 0,
                global_depth: 0,
            }),
            free: [const { Condvar::new() }; N],
            global_free: Condvar::new(),
            force_mode: AtomicU32::new(if sharded { 2 } else { 1 }),
        }
    }

    #[inline]
    fn sharded(&self) -> bool {
        match self.force_mode.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => enabled(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State<N>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Claims `slot` for thread `me`, waiting if another thread currently writes it.
    /// `done` reports whether the slot's work is already complete; `on_wait` runs once
    /// before the first sleep.
    pub fn claim(
        &self,
        slot: usize,
        me: u32,
        done: impl Fn() -> bool,
        on_wait: impl FnOnce(),
    ) -> Claim {
        debug_assert!(slot < N, "onewriter slot {slot} >= {N}");
        debug_assert!(me != 0, "onewriter thread id must be non-zero");
        let sharded = self.sharded();
        let mut on_wait = Some(on_wait);
        let mut state = self.state();
        loop {
            match state.writer[slot] {
                at if at == me => return Claim::Inside,
                _ if done() => return Claim::Done,
                0 => {
                    if sharded || state.global_owner == 0 || state.global_owner == me {
                        state.writer[slot] = me;
                        if !sharded {
                            state.global_owner = me;
                            state.global_depth += 1;
                        }
                        return Claim::Mine;
                    }
                    // Global-fallback mode: another thread owns a different slot.
                    if state.waits_for(slot, me) {
                        return Claim::Circle;
                    }
                    if let Some(say) = on_wait.take() {
                        say();
                    }
                    state.waiting.push((me, slot));
                    state = self.global_free.wait(state).unwrap_or_else(|e| e.into_inner());
                    if let Some(pos) = state.waiting.iter().position(|&(tid, s)| tid == me && s == slot) {
                        state.waiting.swap_remove(pos);
                    }
                }
                _ => {
                    if state.waits_for(slot, me) {
                        return Claim::Circle;
                    }
                    if let Some(say) = on_wait.take() {
                        say();
                    }
                    state.waiting.push((me, slot));
                    state = self.free[slot].wait(state).unwrap_or_else(|e| e.into_inner());
                    if let Some(pos) = state.waiting.iter().position(|&(tid, s)| tid == me && s == slot) {
                        state.waiting.swap_remove(pos);
                    }
                }
            }
        }
    }

    /// Releases `slot` owned by thread `me` and wakes all waiters.
    pub fn done(&self, slot: usize, me: u32) {
        debug_assert!(slot < N, "onewriter slot {slot} >= {N}");
        let mut state = self.state();
        let wake_global = state.release_slot(slot, me);
        drop(state);
        self.free[slot].notify_all();
        if wake_global {
            self.global_free.notify_all();
        }
    }

    /// Convenience RAII claim returning a guard when the caller receives [`Claim::Mine`].
    pub fn claim_guard(
        &self,
        slot: usize,
        me: u32,
        done: impl Fn() -> bool,
        on_wait: impl FnOnce(),
    ) -> Result<ClaimGuard<'_, N>, Claim> {
        match self.claim(slot, me, done, on_wait) {
            Claim::Mine => Ok(ClaimGuard {
                owner: self,
                slot,
                me,
                active: AtomicBool::new(true),
            }),
            other => Err(other),
        }
    }
}

/// Releases a claimed [`OneWriter`] slot automatically on drop (including unwind).
pub struct ClaimGuard<'a, const N: usize> {
    owner: &'a OneWriter<N>,
    slot: usize,
    me: u32,
    active: AtomicBool,
}

impl<const N: usize> Drop for ClaimGuard<'_, N> {
    fn drop(&mut self) {
        if self.active.swap(false, Ordering::Relaxed) {
            self.owner.done(self.slot, self.me);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn one_writer_per_slot_and_done_skips_second_writer() {
        let ow = OneWriter::<8>::new_with_mode(true);
        let ready = AtomicBool::new(false);
        let entered = AtomicUsize::new(0);
        let waited = AtomicUsize::new(0);
        let start = Barrier::new(2);
        std::thread::scope(|s| {
            let ow_r = &ow;
            let ready_r = &ready;
            let entered_r = &entered;
            let waited_r = &waited;
            let start_r = &start;
            let h1 = s.spawn(move || {
                let id = this_thread();
                let g = ow_r
                    .claim_guard(2, id, || ready_r.load(Ordering::Acquire), || {})
                    .expect("first writer owns slot");
                entered_r.fetch_add(1, Ordering::Relaxed);
                start_r.wait();
                std::thread::sleep(Duration::from_millis(20));
                ready_r.store(true, Ordering::Release);
                drop(g);
            });
            let h2 = s.spawn(move || {
                let id = this_thread();
                start_r.wait();
                let c = ow_r.claim(
                    2,
                    id,
                    || ready_r.load(Ordering::Acquire),
                    || {
                        waited_r.fetch_add(1, Ordering::Relaxed);
                    },
                );
                assert_eq!(c, Claim::Done);
            });
            h1.join().unwrap();
            h2.join().unwrap();
        });
        assert_eq!(entered.load(Ordering::Relaxed), 1);
        assert!(waited.load(Ordering::Relaxed) <= 1);
    }

    #[test]
    fn different_slots_proceed_side_by_side() {
        let ow = OneWriter::<4>::new_with_mode(true);
        let barrier = Barrier::new(2);
        std::thread::scope(|s| {
            for slot in 0..2 {
                let ow_r = &ow;
                let bar_r = &barrier;
                s.spawn(move || {
                    let me = this_thread();
                    let _g = ow_r.claim_guard(slot, me, || false, || {}).unwrap();
                    // Both threads can only reach this barrier together if disjoint slots run concurrently.
                    bar_r.wait();
                });
            }
        });
    }

    #[test]
    fn global_fallback_serializes_different_slots() {
        let ow = OneWriter::<4>::new_with_mode(false);
        let active = AtomicUsize::new(0);
        let max_active = AtomicUsize::new(0);
        let ready = AtomicBool::new(false);
        std::thread::scope(|s| {
            let h1 = s.spawn(|| {
                let me = this_thread();
                let _g = ow.claim_guard(0, me, || false, || {}).unwrap();
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                max_active.fetch_max(now, Ordering::SeqCst);
                ready.store(true, Ordering::Release);
                std::thread::sleep(Duration::from_millis(25));
                active.fetch_sub(1, Ordering::SeqCst);
            });
            let h2 = s.spawn(|| {
                while !ready.load(Ordering::Acquire) {
                    std::hint::spin_loop();
                }
                let me = this_thread();
                let _g = ow.claim_guard(1, me, || false, || {}).unwrap();
                let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                max_active.fetch_max(now, Ordering::SeqCst);
                active.fetch_sub(1, Ordering::SeqCst);
            });
            h1.join().unwrap();
            h2.join().unwrap();
        });
        assert_eq!(max_active.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn slot_left_undone_transfers_to_next_writer() {
        let ow = OneWriter::<4>::new_with_mode(true);
        let me1 = 10;
        let me2 = 20;
        assert_eq!(ow.claim(1, me1, || false, || {}), Claim::Mine);
        assert_eq!(ow.claim(1, me1, || false, || {}), Claim::Inside);
        ow.done(1, me1);
        assert_eq!(ow.claim(1, me2, || false, || {}), Claim::Mine);
        ow.done(1, me2);
    }

    #[test]
    fn detects_two_and_three_thread_cycles() {
        let ow = OneWriter::<4>::new_with_mode(true);
        // 2-thread cycle: t1 owns 0 and waits on 1; t2 owns 1 and asks for 0.
        assert_eq!(ow.claim(0, 1, || false, || {}), Claim::Mine);
        assert_eq!(ow.claim(1, 2, || false, || {}), Claim::Mine);
        ow.state().waiting.push((1, 1));
        assert_eq!(ow.claim(0, 2, || false, || {}), Claim::Circle);

        // 3-thread cycle: t1 owns 0 -> waits 1; t2 owns 1 -> waits 2; t3 owns 2 -> asks 0.
        assert_eq!(ow.claim(2, 3, || false, || {}), Claim::Mine);
        ow.state().waiting.push((2, 2));
        assert_eq!(ow.claim(0, 3, || false, || {}), Claim::Circle);

        ow.state().waiting.clear();
        ow.done(0, 1);
        ow.done(1, 2);
        ow.done(2, 3);
    }
}
