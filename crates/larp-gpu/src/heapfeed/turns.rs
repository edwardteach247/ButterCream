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

/// `(base_addr, bottom_used_bytes)` snapshot of FH1–FH3.
pub(crate) type Heaps = [(usize, usize); HEAP_COUNT];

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
    fn count_completed(&self, count: u64);
}

/// Snapshot queue synchronizing `+0x30_2810` (`counts`), `+0x267_8250`
/// (`frame_done`), and `+0x267_84B0` (`frameheap_flip`).
pub(crate) struct Turns {
    layout: TurnsLayout,
    frames: Mutex<VecDeque<FrameSnapshot>>,
    ended: Condvar,
    pub(crate) snapshots: AtomicU64,
    went: AtomicU64,
    before_ns: AtomicU64,
    copy_ns: AtomicU64,
    longest_ns: AtomicU64,
    late: AtomicU64,
    held: AtomicU64,
    holding_ns: AtomicU64,
}

impl Turns {
    pub(crate) fn new(layout: TurnsLayout) -> Self {
        Self {
            layout,
            frames: Mutex::new(VecDeque::new()),
            ended: Condvar::new(),
            snapshots: AtomicU64::new(0),
            went: AtomicU64::new(0),
            before_ns: AtomicU64::new(0),
            copy_ns: AtomicU64::new(0),
            longest_ns: AtomicU64::new(0),
            late: AtomicU64::new(0),
            held: AtomicU64::new(0),
            holding_ns: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, VecDeque<FrameSnapshot>> {
        self.frames.lock().unwrap_or_else(|e| e.into_inner())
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
        frames.push_back(FrameSnapshot {
            count,
            heaps,
            since: Instant::now(),
            taken: false,
            over: false,
        });
        self.snapshots.fetch_add(1, Relaxed) + 1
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
        frames.push_back(FrameSnapshot {
            count,
            heaps,
            since: Instant::now(),
            taken: false,
            over: false,
        });
        self.snapshots.fetch_add(1, Relaxed) + 1
    }

    /// Called in `+0x267_8250` (`frame_done`): drains the oldest un-taken frame
    /// snapshot plus the lasting world data pool (`+0x77A_E390`).
    ///
    /// # Safety
    /// `self.layout` describes the mapped title image.
    pub(crate) unsafe fn job(&self, sink: &impl CardSink) -> bool {
        // SAFETY: caller contract.
        unsafe { self.drain_next(sink) }
    }

    /// # Safety
    /// `self.layout` describes the mapped title image.
    unsafe fn drain_next(&self, sink: &impl CardSink) -> bool {
        // SAFETY: caller contract; `[base, len]` at `lasting_rva` is initialized once.
        let (now, lasting) = unsafe {
            let now = self.read_now();
            let lasting = ((self.layout.base + self.layout.lasting_rva) as *const [usize; 2]).read_unaligned();
            (now, lasting)
        };
        let (count, heaps, since) = {
            let mut frames = self.lock();
            let Some(frame) = frames.iter_mut().find(|f| !f.taken) else {
                return false;
            };
            frame.taken = true;
            frame.grow_same_base(&now);
            (frame.count, frame.heaps, frame.since)
        };
        let began = Instant::now();
        for (at, bytes) in heaps.into_iter().chain([(lasting[0], lasting[1])]) {
            if at != 0 && bytes != 0 {
                sink.copy_whole(at, bytes);
            }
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
        true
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
            let frames = self.lock();
            if !frames.iter().any(collides) {
                break;
            }
            wait_start.get_or_insert_with(Instant::now);
            if frames.iter().any(|f| !f.taken) {
                drop(frames);
                // SAFETY: caller contract.
                unsafe { self.drain_next(sink) };
            } else {
                // Guard against a stalled worker thread by re-checking periodically.
                let _ = self
                    .ended
                    .wait_timeout(frames, Duration::from_millis(100))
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
}
