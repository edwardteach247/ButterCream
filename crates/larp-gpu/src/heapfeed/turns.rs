// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from `121-cointosser` (`Hustler v2.1`, `3d9f4b95a2`,
// `crates/hustler-pc/src/render/turns.rs`, GPL-3.0-or-later).
//! Frame-heap snapshot queue preventing `+0x267_84B0` (`frameheap_flip`) from
//! overtaking the `+0x267_8250` (`FRAME_DONE`) copy job on the upper cached-RAM
//! 100 MiB split of the contiguous graphics heap (`LARP_CONTIGUOUS_GFX_HEAP=1`).
//!
//! At `+0x30_2810` (`counts`), we snapshot the three cached-RAM frame heaps
//! (FH1–FH3: base + bottom cursor) paired with the monotonic count written to
//! `+0x689_1A00`. In `+0x267_8250` (`frame_done`), a worker drains the oldest
//! un-taken snapshot (never whatever `frameheap_flip` rotated to afterwards),
//! copies FH1–FH3 plus the lasting world data pool (`+0x77A_E390`), and signals
//! completed counts strictly in order. Before any heap base can be reused after
//! a flip, [`Turns::turned`] waits for or executes the pending copy so no list
//! ever reads stale skin/descriptor bytes from 2–3 frames earlier.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Cached-RAM frame heaps are indices 1..=3 of the engine's 6 frame heaps.
pub(crate) const FIRST_HEAP: usize = 1;
pub(crate) const HEAP_COUNT: usize = 3;
/// Maximum queued frame snapshots before pruning stale entries.
pub(crate) const MAX_PENDING_FRAMES: usize = 8;
/// Short spin before parking in [`Turns::turned`] on a colliding in-flight copy.
const SPIN_WAIT_LIMIT: Duration = Duration::from_micros(50);
/// Condvar wakeup granularity in [`Turns::turned`] (replaces 100 ms stall sleep).
const WAIT_SLICE: Duration = Duration::from_millis(1);
/// Hard safety ceiling preventing a stalled worker from freezing `frameheap_flip`.
const MAX_TURN_WAIT: Duration = Duration::from_millis(50);
/// Stage 0 periodic log cadence (snapshots).
const STAGE0_LOG_EVERY: u64 = 300;

/// `(base_addr, bottom_used_bytes)` snapshot of FH1–FH3.
pub(crate) type Heaps = [(usize, usize); HEAP_COUNT];
/// `(start_addr, end_addr)` spans copied by a single [`Turns::job_with_spans`]
/// drain (FH1–FH3 + `LASTING`; `(0, 0)` for empty entries).
pub(crate) type CopiedSpans = [(usize, usize); HEAP_COUNT + 1];

/// Retail-image RVA layout passed from `larp_game::hooks::FrameTurns`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TurnsLayout {
    pub(crate) base: usize,
    pub(crate) count_rva: usize,
    pub(crate) frame_heaps_cur_rva: usize,
    pub(crate) frame_heaps_at_rva: usize,
    pub(crate) lasting_rva: usize,
}

struct FrameSnapshot {
    count: u64,
    heaps: Heaps,
    since: Instant,
    taken: bool,
    over: bool,
}

impl FrameSnapshot {
    /// Absorbs bytes appended between `counts()` and `turning()`/`job()` while
    /// the heap still points at the same buffer base.
    fn grow_same_base(&mut self, now: &Heaps) {
        for (mine, cur) in self.heaps.iter_mut().zip(now) {
            if mine.0 == cur.0 {
                mine.1 = mine.1.max(cur.1);
            }
        }
    }
}

/// Sink for copying a cached-RAM span `(addr, len)` to DEFAULT VRAM tiles and
/// publishing monotonic completed frame counts.
pub(crate) trait CardSink {
    fn copy_whole(&self, at: usize, bytes: usize);
    fn copy_whole_fh(&self, at: usize, bytes: usize) {
        self.copy_whole(at, bytes);
    }
    /// Per-FH-slot dirty-span copy (`slot` in `0..HEAP_COUNT` for FH1–FH3).
    /// Defaults to [`Self::copy_whole_fh`] for callers without per-slot prefix tracking.
    fn copy_whole_fh_slot(&self, _slot: usize, at: usize, bytes: usize) {
        self.copy_whole_fh(at, bytes);
    }
    fn copy_whole_lasting(&self, at: usize, bytes: usize) {
        self.copy_whole(at, bytes);
    }
    fn count_completed(&self, count: u64);
}

/// Snapshot queue synchronizing `+0x30_2810` (`counts`), `+0x267_8250`
/// (`frame_done`), and `+0x267_84B0` (`frameheap_flip`).
pub(crate) struct Turns {
    layout: TurnsLayout,
    frames: Mutex<VecDeque<FrameSnapshot>>,
    /// Spans already drained inline by [`Turns::turned`] so the matching
    /// delayed `+0x267_8250` (`FRAME_DONE`) call still receives them for
    /// `FRAME_DONE_COPIED` dedup instead of letting `orig()` re-copy 15 MiB.
    inline_drained: Mutex<VecDeque<CopiedSpans>>,
    ended: Condvar,
    pub(crate) snapshots: AtomicU64,
    went: AtomicU64,
    before_ns: AtomicU64,
    copy_ns: AtomicU64,
    longest_ns: AtomicU64,
    late: AtomicU64,
    held: AtomicU64,
    holding_ns: AtomicU64,
    dropped: AtomicU64,
    stalled: AtomicU64,
}

impl Turns {
    pub(crate) fn new(layout: TurnsLayout) -> Self {
        Self {
            layout,
            frames: Mutex::new(VecDeque::new()),
            inline_drained: Mutex::new(VecDeque::new()),
            ended: Condvar::new(),
            snapshots: AtomicU64::new(0),
            went: AtomicU64::new(0),
            before_ns: AtomicU64::new(0),
            copy_ns: AtomicU64::new(0),
            longest_ns: AtomicU64::new(0),
            late: AtomicU64::new(0),
            held: AtomicU64::new(0),
            holding_ns: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            stalled: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<FrameSnapshot>> {
        self.frames.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn prune_and_push(&self, frames: &mut VecDeque<FrameSnapshot>, count: u64, heaps: Heaps) -> u64 {
        while frames.front().is_some_and(|f| f.over) {
            frames.pop_front();
        }
        while frames.len() >= MAX_PENDING_FRAMES {
            if let Some(idx) = frames.iter().position(|f| f.over) {
                frames.remove(idx);
            } else if let Some(idx) = frames.iter().position(|f| !f.taken) {
                frames.remove(idx);
                self.dropped.fetch_add(1, Relaxed);
            } else {
                break;
            }
        }
        frames.push_back(FrameSnapshot {
            count,
            heaps,
            since: Instant::now(),
            taken: false,
            over: false,
        });
        let total = self.snapshots.fetch_add(1, Relaxed) + 1;
        total
    }

    fn maybe_log_stage0(&self, total_snapshots: u64) {
        if total_snapshots != 0 && total_snapshots % STAGE0_LOG_EVERY == 0 {
            let (snaps, went, late, held) = self.snapshot_counts();
            let wait_us = self.holding_ns.swap(0, Relaxed) / 1000;
            let pending = self.pending_len();
            let dropped = self.dropped.load(Relaxed);
            let stalled = self.stalled.load(Relaxed);
            tracing::info!(
                turns_snapshots = snaps,
                turns_went = went,
                turns_late = late,
                turns_held = held,
                turns_wait_us = wait_us,
                turns_pending = pending,
                turns_dropped = dropped,
                turns_stalled = stalled,
                "turns stage0"
            );
        }
    }

    /// Reads `(base, bottom_bytes)` of FH1–FH3. Reads `bytes` before `base`
    /// (`Acquire`) so a concurrent flip rotating `base` first yields a size
    /// belonging to the new or smaller window rather than pairing an old size
    /// with the wrong buffer.
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    unsafe fn read_now(&self) -> Heaps {
        std::array::from_fn(|i| {
            let idx = i + FIRST_HEAP;
            // SAFETY: title globals remain mapped for the process lifetime.
            unsafe {
                let bytes = AtomicU32::from_ptr(
                    (self.layout.base + self.layout.frame_heaps_cur_rva + 8 * idx) as *mut u32,
                )
                .load(Acquire);
                let at = AtomicUsize::from_ptr(
                    (self.layout.base + self.layout.frame_heaps_at_rva + 8 * idx) as *mut usize,
                )
                .load(Acquire);
                (at, bytes as usize)
            }
        })
    }

    /// Called at `+0x30_2810` (`counts`) when RAGE's own original function will
    /// also run immediately afterwards: snapshots FH1–FH3 *before* `orig()` and
    /// `frameheap_flip` without double-incrementing `+0x689_1A00`.
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    pub(crate) unsafe fn counts_observed(&self) -> u64 {
        let mut frames = self.lock();
        // SAFETY: title global counter `+0x689_1A00` is aligned u64; `orig()` performs the increment.
        let count = unsafe {
            AtomicU64::from_ptr((self.layout.base + self.layout.count_rva) as *mut u64)
                .load(Acquire)
                .wrapping_add(1)
        };
        // SAFETY: caller contract.
        let heaps = unsafe { self.read_now() };
        let total = self.prune_and_push(&mut frames, count, heaps);
        drop(frames);
        self.maybe_log_stage0(total);
        total
    }

    /// Called at `+0x30_2810` (`counts`): atomically increments the title's
    /// frame counter and records the FH1–FH3 snapshot *before* `frameheap_flip`.
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    #[allow(dead_code)]
    pub(crate) unsafe fn counts(&self) -> u64 {
        let mut frames = self.lock();
        // SAFETY: title global counter `+0x689_1A00` is aligned u64.
        let count = unsafe {
            AtomicU64::from_ptr((self.layout.base + self.layout.count_rva) as *mut u64)
                .fetch_add(1, Release)
                + 1
        };
        // SAFETY: caller contract.
        let heaps = unsafe { self.read_now() };
        let total = self.prune_and_push(&mut frames, count, heaps);
        drop(frames);
        self.maybe_log_stage0(total);
        total
    }

    /// Claims an `Event::Flip` range `[from, to)` for an un-taken snapshot so
    /// `heapfeed::written()` skips copying bytes that `Turns::job()` /
    /// `Turns::turned()` will bulk-copy via `whole_copy`. Grows the matching
    /// snapshot's cursor to at least `to - base` under the `frames` lock so
    /// there is zero race with a concurrent `job()` drain. Returns `false` if
    /// `[from, to)` is outside FH1–FH3 or no un-taken snapshot still owns it
    /// (e.g. post-`FRAME_DONE` tail, `Material`, or `Transient*`).
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    pub(crate) unsafe fn claim_flip_range(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        // SAFETY: caller contract.
        let now = unsafe { self.read_now() };
        let mut hit = None;
        for (i, &(base, cur)) in now.iter().enumerate() {
            if base != 0 && from >= base && to <= base.saturating_add(cur) {
                hit = Some((i, base, to - base));
                break;
            }
        }
        let Some((i, base, need)) = hit else {
            return false;
        };
        let mut frames = self.lock();
        for f in frames.iter_mut().rev() {
            if !f.taken && !f.over && f.heaps[i].0 == base {
                f.heaps[i].1 = f.heaps[i].1.max(need);
                return true;
            }
        }
        false
    }

    /// Reads current active base addresses of FH1–FH3 (`frameheap_flip` reset).
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    #[cfg(test)]
    pub(crate) unsafe fn read_active_fh_bases(&self) -> [usize; HEAP_COUNT] {
        // SAFETY: caller contract.
        let now = unsafe { self.read_now() };
        [now[0].0, now[1].0, now[2].0]
    }

    /// Called in `+0x267_8250` (`frame_done`): drains the oldest un-taken frame
    /// snapshot plus the lasting world data pool (`+0x77A_E390`), returning the
    /// exact `(start, end)` spans copied so the caller can skip redundant
    /// `Event::WriteBack` calls made by `orig()` on the same thread. If
    /// [`Turns::turned`] already drained this frame inline, returns those saved
    /// spans so `orig()` still suppresses duplicate `WriteBack` copies.
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    pub(crate) unsafe fn job_with_spans(&self, sink: &impl CardSink) -> Option<CopiedSpans> {
        // SAFETY: caller contract.
        if let Some(spans) = unsafe { self.drain_specific(sink, None) } {
            return Some(spans);
        }
        self.inline_drained
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
    }

    /// Called in `+0x267_8250` (`frame_done`): drains the oldest un-taken frame
    /// snapshot plus the lasting world data pool (`+0x77A_E390`).
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    #[cfg(test)]
    pub(crate) unsafe fn job(&self, sink: &impl CardSink) -> bool {
        // SAFETY: caller contract.
        unsafe { self.drain_specific(sink, None).is_some() }
    }

    /// # Safety
    /// `self.layout` describes the mapped title image.
    unsafe fn drain_specific(&self, sink: &impl CardSink, target_count: Option<u64>) -> Option<CopiedSpans> {
        // SAFETY: caller contract; `[base, len]` at `lasting_rva` is initialized once.
        let (now, lasting) = unsafe {
            let now = self.read_now();
            let lasting = ((self.layout.base + self.layout.lasting_rva) as *const [usize; 2]).read_unaligned();
            (now, lasting)
        };
        let (count, heaps, since) = {
            let mut frames = self.lock();
            let frame = match target_count {
                Some(want) => frames.iter_mut().find(|f| f.count == want && !f.taken),
                None => frames.iter_mut().find(|f| !f.taken),
            };
            let frame = frame?;
            frame.taken = true;
            frame.grow_same_base(&now);
            (frame.count, frame.heaps, frame.since)
        };
        let began = Instant::now();
        let mut copied = [(0usize, 0usize); HEAP_COUNT + 1];
        for (idx, (at, bytes)) in heaps.into_iter().enumerate() {
            if at != 0 && bytes != 0 {
                sink.copy_whole_fh_slot(idx, at, bytes);
                copied[idx] = (at, at.saturating_add(bytes));
            }
        }
        if lasting[0] != 0 && lasting[1] != 0 {
            sink.copy_whole_lasting(lasting[0], lasting[1]);
            copied[HEAP_COUNT] = (lasting[0], lasting[0].saturating_add(lasting[1]));
        }
        self.went.fetch_add(1, Relaxed);
        self.before_ns.fetch_add(began.saturating_duration_since(since).as_nanos() as u64, Relaxed);
        self.copy_ns.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        self.longest_ns.fetch_max(since.elapsed().as_nanos() as u64, Relaxed);

        let mut frames = self.lock();
        for f in frames.iter_mut() {
            if f.count == count {
                f.over = true;
                break;
            }
        }
        let mut last_done = None;
        while frames.front().is_some_and(|f| f.over) {
            last_done = frames.pop_front().map(|f| f.count);
        }
        if let Some(last) = last_done {
            sink.count_completed(last);
        }
        drop(frames);
        self.ended.notify_all();
        Some(copied)
    }

    /// Called right before `+0x267_84B0` (`frameheap_flip`) rotates bases.
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    pub(crate) unsafe fn turning(&self) {
        // SAFETY: caller contract.
        let now = unsafe { self.read_now() };
        let mut frames = self.lock();
        let inflight = frames.iter().filter(|f| !f.over).count() as u64;
        self.late.fetch_add(inflight, Relaxed);
        for f in frames.iter_mut().filter(|f| !f.taken) {
            f.grow_same_base(&now);
        }
    }

    /// Called right after `+0x267_84B0` (`frameheap_flip`) rotates bases:
    /// blocks or catches up copying any pending snapshot whose buffer base is
    /// about to be reused.
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    pub(crate) unsafe fn turned(&self, sink: &impl CardSink) {
        // SAFETY: caller contract.
        let now = unsafe { self.read_now() };
        let collides = |f: &FrameSnapshot| {
            !f.over && f.heaps.iter().zip(&now).any(|(mine, cur)| mine.0 != 0 && mine.0 == cur.0)
        };
        let mut wait_start: Option<Instant> = None;
        loop {
            let mut frames = self.lock();
            while frames.front().is_some_and(|f| f.over) {
                frames.pop_front();
            }
            if !frames.iter().any(collides) {
                break;
            }
            let started = *wait_start.get_or_insert_with(Instant::now);
            // Catch up inline on the specific colliding un-taken snapshot so we
            // never block waiting for a worker or waste time on non-colliding entries.
            if let Some(target) = frames.iter().find(|f| collides(f) && !f.taken).map(|f| f.count) {
                drop(frames);
                // SAFETY: caller contract.
                if let Some(spans) = unsafe { self.drain_specific(sink, Some(target)) } {
                    let mut saved = self.inline_drained.lock().unwrap_or_else(|e| e.into_inner());
                    while saved.len() >= MAX_PENDING_FRAMES {
                        saved.pop_front();
                    }
                    saved.push_back(spans);
                }
                continue;
            }
            let elapsed = started.elapsed();
            if elapsed >= MAX_TURN_WAIT {
                let stalled = self.stalled.fetch_add(1, Relaxed) + 1;
                drop(frames);
                if stalled <= 8 || stalled.is_power_of_two() {
                    tracing::warn!(
                        turns_stalled = stalled,
                        wait_ms = elapsed.as_millis() as u64,
                        "turns: bounded wait exceeded for in-flight snapshot; resuming flip"
                    );
                }
                break;
            }
            if elapsed < SPIN_WAIT_LIMIT {
                drop(frames);
                for _ in 0..16 {
                    std::hint::spin_loop();
                }
            } else {
                let _ = self
                    .ended
                    .wait_timeout(frames, WAIT_SLICE)
                    .unwrap_or_else(|e| e.into_inner());
            }
        }
        if let Some(since) = wait_start {
            self.held.fetch_add(1, Relaxed);
            self.holding_ns.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    /// Returns `(snapshots_total, went_delta, late_delta, held_delta)`.
    pub(crate) fn snapshot_counts(&self) -> (u64, u64, u64, u64) {
        (
            self.snapshots.load(Relaxed),
            self.went.swap(0, Relaxed),
            self.late.swap(0, Relaxed),
            self.held.swap(0, Relaxed),
        )
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.lock().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    struct FakeEngine {
        mem: Vec<u64>,
        turns: Turns,
    }

    const COUNT_RVA: usize = 0x00;
    const CUR_RVA: usize = 0x10;
    const AT_RVA: usize = 0x40;
    const LASTING_RVA: usize = 0x80;
    const LASTING: (usize, usize) = (0x9000, 0x888);

    #[derive(Default)]
    struct Seen {
        copied: Mutex<Vec<(usize, usize)>>,
        told: Mutex<Vec<u64>>,
        gate: Mutex<Option<(usize, mpsc::Receiver<()>)>>,
    }

    impl CardSink for Seen {
        fn copy_whole(&self, at: usize, bytes: usize) {
            let wait = self.gate.lock().unwrap().take_if(|g| g.0 == at);
            if let Some((_, rx)) = wait {
                rx.recv().unwrap();
            }
            self.copied.lock().unwrap().push((at, bytes));
        }

        fn count_completed(&self, count: u64) {
            self.told.lock().unwrap().push(count);
        }
    }

    impl Seen {
        fn take_copied(&self) -> Vec<(usize, usize)> {
            std::mem::take(&mut *self.copied.lock().unwrap())
        }

        fn take_told(&self) -> Vec<u64> {
            std::mem::take(&mut *self.told.lock().unwrap())
        }
    }

    impl FakeEngine {
        fn new() -> Self {
            let mut mem = vec![0u64; 0x100 / 8];
            let base = mem.as_mut_ptr() as usize;
            let turns = Turns::new(TurnsLayout {
                base,
                count_rva: COUNT_RVA,
                frame_heaps_cur_rva: CUR_RVA,
                frame_heaps_at_rva: AT_RVA,
                lasting_rva: LASTING_RVA,
            });
            mem[LASTING_RVA / 8] = LASTING.0 as u64;
            mem[LASTING_RVA / 8 + 1] = LASTING.1 as u64;
            let mut e = Self { mem, turns };
            e.turn(0);
            e
        }

        fn heap_addr(i: usize, n: usize) -> usize {
            0x1000 * (i + 1) + 0x100 * (n % if i == 0 { 2 } else { 3 })
        }

        fn turn(&mut self, n: usize) {
            for i in 0..HEAP_COUNT {
                self.mem[(AT_RVA / 8) + i + FIRST_HEAP] = Self::heap_addr(i, n) as u64;
            }
            self.fill(0);
        }

        fn fill(&mut self, bytes: u64) {
            for i in 0..HEAP_COUNT {
                self.mem[(CUR_RVA / 8) + i + FIRST_HEAP] = (0x77u64 << 32) | (bytes + i as u64);
            }
        }
    }

    fn expected(n: usize, bytes: usize) -> Vec<(usize, usize)> {
        (0..HEAP_COUNT)
            .map(|i| (FakeEngine::heap_addr(i, n), bytes + i))
            .chain([LASTING])
            .collect()
    }

    #[test]
    fn late_job_copies_its_own_snapshot_and_reused_heap_drains_first() {
        let mut e = FakeEngine::new();
        let seen = Seen::default();
        // SAFETY: `FakeEngine::mem` stays alive for the test.
        unsafe {
            // Normal in-time job absorbs writes appended between counts() and job().
            e.fill(10);
            assert_eq!(e.turns.counts(), 1);
            e.fill(20);
            assert!(e.turns.job(&seen));
            assert_eq!(seen.take_copied(), expected(0, 20));
            assert_eq!(seen.take_told(), vec![1]);
            e.turns.turning();
            e.turn(1);
            e.turns.turned(&seen);

            // Late job after flip still copies frame 1 snapshot, not turn 2.
            e.fill(30);
            assert_eq!(e.turns.counts(), 2);
            e.fill(40);
            e.turns.turning();
            e.turn(2);
            e.turns.turned(&seen);
            assert_eq!(seen.take_copied(), vec![]);
            e.fill(50);
            assert!(e.turns.job(&seen));
            assert_eq!(seen.take_copied(), expected(1, 40));
            assert_eq!(seen.take_told(), vec![2]);
            assert!(!e.turns.job(&seen));

            // Two un-drained flips reuse heap 0 -> turned() synchronously drains frame 2 first.
            e.fill(10);
            e.turns.counts();
            e.turns.turning();
            e.turn(3);
            e.turns.turned(&seen);
            e.fill(20);
            e.turns.counts();
            e.turns.turning();
            e.turn(4);
            e.turns.turned(&seen);
            assert_eq!(seen.take_copied(), expected(2, 10));
            assert_eq!(seen.take_told(), vec![3]);
            assert!(e.turns.job(&seen));
            assert_eq!(seen.take_copied(), expected(3, 20));
            assert_eq!(seen.take_told(), vec![4]);
        }
        assert_eq!(e.turns.snapshots.load(Relaxed), 4);
    }

    #[test]
    fn completed_counts_publish_in_strict_order() {
        let mut e = FakeEngine::new();
        let seen = Seen::default();
        let (tx, rx) = mpsc::channel();
        *seen.gate.lock().unwrap() = Some((FakeEngine::heap_addr(1, 0), rx));
        // SAFETY: `FakeEngine::mem` stays alive for the test.
        unsafe {
            e.fill(10);
            e.turns.counts();
            e.turns.turning();
            e.turn(1);
            e.fill(20);
            e.turns.counts();
            e.turns.turning();
            std::thread::scope(|s| {
                let turns = &e.turns;
                let t1 = s.spawn(|| turns.job(&seen));
                while seen.copied.lock().unwrap().is_empty() {
                    std::thread::yield_now();
                }
                assert!(turns.job(&seen));
                assert_eq!(seen.take_told(), Vec::<u64>::new(), "count 2 waits behind in-flight count 1");
                tx.send(()).unwrap();
                assert!(t1.join().unwrap());
            });
            assert_eq!(seen.take_told(), vec![2]);
        }
    }

    #[test]
    fn queue_cap_prunes_stale_entries_and_exposes_stats() {
        let mut e = FakeEngine::new();
        // SAFETY: `FakeEngine::mem` stays alive for the test.
        unsafe {
            for i in 0..(MAX_PENDING_FRAMES + 5) {
                e.fill((i + 1) as u64 * 16);
                e.turns.counts();
            }
        }
        assert_eq!(e.turns.pending_len(), MAX_PENDING_FRAMES);
        assert_eq!(e.turns.dropped.load(Relaxed), 5);
        let (snaps, went, late, held) = e.turns.snapshot_counts();
        assert_eq!((snaps, went, late, held), ((MAX_PENDING_FRAMES + 5) as u64, 0, 0, 0));
    }

    #[test]
    fn turned_drains_colliding_untaken_snapshot_and_bounds_stalled_worker() {
        let mut e = FakeEngine::new();
        let seen = Seen::default();
        // SAFETY: `FakeEngine::mem` stays alive for the test.
        unsafe {
            // Frame 1 on turn 0 (taken in-flight simulated below), frame 2 on turn 1,
            // flip back to turn 1 so frame 2 collides while frame 1 does not.
            e.fill(10);
            e.turns.counts();
            e.turn(1);
            e.fill(20);
            e.turns.counts();
            {
                let mut frames = e.turns.lock();
                frames[0].taken = true;
            }
            // Frame 2 is colliding and !taken -> drained inline immediately without waiting on frame 1.
            e.turns.turned(&seen);
            assert_eq!(seen.take_copied(), expected(1, 20));
            assert_eq!(seen.take_told(), Vec::<u64>::new(), "frame 2 waits behind taken frame 1");

            // Now collide with permanently stalled taken frame 1 -> exits cleanly at MAX_TURN_WAIT.
            e.turn(0);
            let started = Instant::now();
            e.turns.turned(&seen);
            assert!(
                started.elapsed() < Duration::from_millis(95),
                "stalled worker must not hit 100ms timeout stall, took {:?}",
                started.elapsed()
            );
            assert_eq!(e.turns.stalled.load(Relaxed), 1);
            assert!(e.turns.held.load(Relaxed) >= 1);
        }
    }

    #[test]
    fn claim_flip_range_skips_only_untaken_fh_ranges_and_grows_snapshot() {
        let mut e = FakeEngine::new();
        let seen = Seen::default();
        // SAFETY: `FakeEngine::mem` stays alive for the test.
        unsafe {
            e.fill(16);
            assert_eq!(e.turns.counts(), 1);
            // Heap grows before `Event::Flip` arrives.
            e.fill(128);
            let fh1 = FakeEngine::heap_addr(0, 0);
            let fh2 = FakeEngine::heap_addr(1, 0);
            // FH1 range inside active snapshot is claimed and grows snapshot cursor to 128.
            assert!(e.turns.claim_flip_range(fh1 + 16, fh1 + 128));
            // Non-FH / LASTING / out-of-range spans must NOT be skipped.
            assert!(!e.turns.claim_flip_range(LASTING.0, LASTING.0 + LASTING.1));
            assert!(!e.turns.claim_flip_range(0x5000_0000, 0x5000_0100));
            assert!(!e.turns.claim_flip_range(fh1, fh1 + 200));

            let spans = e.turns.job_with_spans(&seen).expect("snapshot drained");
            assert_eq!(spans[0], (fh1, fh1 + 128));
            assert_eq!(spans[3], (LASTING.0, LASTING.0 + LASTING.1));
            assert_eq!(seen.take_copied()[0], (fh1, 128));

            // Once taken/drained, a post-FRAME_DONE Flip tail must NOT be skipped.
            e.fill(256);
            assert!(!e.turns.claim_flip_range(fh2 + 128, fh2 + 256));
        }
    }

    #[test]
    fn inline_turned_drain_preserves_spans_for_delayed_frame_done_dedup() {
        let mut e = FakeEngine::new();
        let seen = Seen::default();
        // SAFETY: `FakeEngine::mem` stays alive for the test.
        unsafe {
            // Frame 1 on turn 0, flip right back to turn 0 so `turned()` drains inline.
            e.fill(64);
            assert_eq!(e.turns.counts(), 1);
            e.turns.turning();
            e.turns.turned(&seen);
            assert_eq!(seen.take_copied(), expected(0, 64));

            // Delayed `FRAME_DONE` (`job_with_spans`) MUST still receive those exact
            // spans so `orig()` suppresses duplicate `WriteBack` copies, without
            // copying a second time.
            let spans = e
                .turns
                .job_with_spans(&seen)
                .expect("inline-drained spans must be returned to delayed job_with_spans");
            assert!(seen.take_copied().is_empty(), "must not copy a second time");
            let fh1 = FakeEngine::heap_addr(0, 0);
            assert_eq!(spans[0], (fh1, fh1 + 64));
            assert_eq!(spans[3], (LASTING.0, LASTING.0 + LASTING.1));
            assert!(e.turns.job_with_spans(&seen).is_none());

            // Verify active FH base readout matches turn rotation.
            e.turn(1);
            assert_eq!(
                e.turns.read_active_fh_bases(),
                [
                    FakeEngine::heap_addr(0, 1),
                    FakeEngine::heap_addr(1, 1),
                    FakeEngine::heap_addr(2, 1),
                ]
            );
        }
    }
}
