//! Protect a whole request with a single priority change in each direction
//! (`01-vodka` `dstorage/shield.rs`, `LARP_DSTORAGE_SHIELD=1` default-ON w/ `=0` kill-switch).
//! The two primary readers share 60 ms of non-file CPU time in a rolling 100 ms window.
//! Admission is per read. Already admitted reads can overrun the allowance.

use super::{Destination, Job, notice, set_worker_priority};
use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::Mutex;
#[cfg(test)]
use std::sync::MutexGuard;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Threading::{
    GetCurrentThreadId, OpenThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL,
    THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL, THREAD_SET_INFORMATION,
};

const LIMIT: Duration = Duration::from_millis(60);
const WINDOW: Duration = Duration::from_millis(100);
/// Minimum request size eligible for non-aged priority shielding (matches
/// `UNBUFFERED_MIN_BYTES = 64 KiB`) so tiny fast-churn reads do not storm
/// `SetThreadPriority` + `BUDGET.lock()`.
pub(super) const MIN_BYTES: u32 = 64 << 10;

/// Hard ceiling on concurrent elevated `ShieldGuard` workers (`86-aetos`) so
/// streaming bursts never oversubscribe CPU renderers.
pub(super) const MAX_CONCURRENT_WORKERS: usize = 4;

static RAISES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static CONTENDED_DROPS: AtomicU64 = AtomicU64::new(0);
static SMALL_SKIPPED: AtomicU64 = AtomicU64::new(0);
static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
static CAPPED_WAITS: AtomicU64 = AtomicU64::new(0);
/// Count of blocking DirectStorage disk reads currently in flight (`BNT-099`),
/// read by `stallfeed::layer_waits()` so >30 s OS disk/NVMe timeout retries
/// keep feeding the title watchdog instead of triggering a false 0xC0000005 abort.
static ACTIVE_DISK_READS: AtomicUsize = AtomicUsize::new(0);

/// RAII scope tracking an in-flight blocking disk read (`ReadFile` / `seek_read` /
/// `SubmitIoRing(..., INFINITE, ...)`) for `stallfeed::layer_waits()`.
pub(super) struct DiskIoGuard;

impl DiskIoGuard {
    #[inline]
    pub(super) fn enter() -> Self {
        ACTIVE_DISK_READS.fetch_add(1, Relaxed);
        Self
    }
}

impl Drop for DiskIoGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_DISK_READS.fetch_sub(1, Relaxed);
    }
}

/// Returns `true` while any DirectStorage worker is blocked inside an OS disk read.
#[inline]
pub(super) fn disk_io_wait_open() -> bool {
    ACTIVE_DISK_READS.load(Relaxed) > 0
}

pub(super) fn stats() -> [u64; 5] {
    [
        RAISES.load(Relaxed),
        FALLBACKS.load(Relaxed),
        CONTENDED_DROPS.load(Relaxed),
        SMALL_SKIPPED.load(Relaxed),
        CAPPED_WAITS.load(Relaxed),
    ]
}

#[inline]
fn try_acquire_worker_slot(active: &AtomicUsize, cap: usize, capped: &AtomicU64) -> bool {
    if active
        .fetch_update(Acquire, Relaxed, |cur| (cur < cap).then_some(cur + 1))
        .is_ok()
    {
        true
    } else {
        capped.fetch_add(1, Relaxed);
        false
    }
}

#[inline]
fn release_worker_slot() {
    if ACTIVE_SLOT.replace(false) {
        ACTIVE_WORKERS.fetch_sub(1, Release);
    }
}

#[inline]
pub(super) fn eligible_flags(
    burst: bool,
    reader: usize,
    class: usize,
    aged: bool,
    is_buffer: bool,
    req_bytes: u32,
) -> bool {
    if burst || reader >= 2 || !(class >= 2 || aged || is_buffer) {
        return false;
    }
    if !aged && req_bytes < MIN_BYTES {
        SMALL_SKIPPED.fetch_add(1, Relaxed);
        return false;
    }
    true
}

pub(super) fn eligible(burst: bool, reader: usize, job: &Job) -> bool {
    eligible_flags(
        burst,
        reader,
        job.class,
        job.aged,
        matches!(job.into, Some(Destination::Buffer(_))),
        job.request.destination_size.max(job.request.source_size),
    )
}

#[derive(Default)]
struct Budget {
    spent: Duration,
    charges: VecDeque<(Instant, Duration)>,
}

impl Budget {
    fn available(&mut self, now: Instant) -> bool {
        while let Some(&(end, cost)) = self.charges.front() {
            if now.saturating_duration_since(end) < WINDOW {
                break;
            }
            self.charges.pop_front();
            self.spent = self.spent.saturating_sub(cost);
        }
        self.spent < LIMIT
    }

    fn charge(&mut self, now: Instant, wall: Duration, file: Duration) -> (Duration, bool) {
        let cost = wall.saturating_sub(file);
        let available = self.available(now);
        self.spent = self.spent.saturating_add(cost);
        self.charges.push_back((now, cost));
        (cost, available && self.spent >= LIMIT)
    }
}

// Acquired strictly outside `lanes`, before promotion or after restoration.
// Timestamp charges under the lock so concurrent finishes stay ordered.
static BUDGET: Mutex<Budget> = Mutex::new(Budget {
    spent: Duration::ZERO,
    charges: VecDeque::new(),
});

#[derive(Clone, Copy)]
enum Active {
    High { start: Instant, file: Duration },
    Fallback { refused: bool },
}

thread_local! {
    // Nested archive, recovery and store reads all use this worker's guard.
    static ACTIVE: Cell<Option<Active>> = const { Cell::new(None) };
    // Tracks whether this thread holds one of `MAX_CONCURRENT_WORKERS` slots so
    // `retry_wait()` + `Drop` never double-decrement `ACTIVE_WORKERS`.
    static ACTIVE_SLOT: Cell<bool> = const { Cell::new(false) };
    #[cfg(test)]
    static FILE_READ_CALLS: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
pub(super) fn file_read_calls() -> u64 {
    FILE_READ_CALLS.get()
}

#[cfg(test)]
pub(super) fn active_file_duration() -> Option<Duration> {
    match ACTIVE.get() {
        Some(Active::High { file, .. }) => Some(file),
        _ => None,
    }
}

#[cfg(test)]
pub(super) fn raise_with_for_test(available: bool) -> Guard {
    raise_with(available)
}

// Time just the synchronous `seek_read` / overlapped `ReadFile` wait,
// including short and failed reads. Memory copies, unpacking and any
// preemption outside it still count.
#[inline]
pub(super) fn file_read<T>(read: impl FnOnce() -> T) -> T {
    let _io_guard = DiskIoGuard::enter();
    #[cfg(test)]
    FILE_READ_CALLS.set(FILE_READ_CALLS.get().saturating_add(1));
    let Some(Active::High { start, file }) = ACTIVE.get() else {
        return read();
    };
    let before = Instant::now();
    let result = read();
    ACTIVE.set(Some(Active::High {
        start,
        file: file.saturating_add(before.elapsed()),
    }));
    result
}

fn restore() {
    if set_worker_priority(THREAD_PRIORITY_NORMAL, false) {
        return;
    }
    // SAFETY: retry with an independent handle to this reader thread only.
    unsafe {
        let thread = OpenThread(THREAD_SET_INFORMATION, 0, GetCurrentThreadId());
        if thread.is_null() || SetThreadPriority(thread, THREAD_PRIORITY_NORMAL) == 0 {
            tracing::error!("dstorage: reader priority restoration failed on both handles");
        }
        if !thread.is_null() {
            CloseHandle(thread);
        }
    }
}

// Never move a guard to another thread. Its `Drop` also covers unwinding.
pub(super) struct Guard(std::marker::PhantomData<*mut ()>);

pub(super) fn raise() -> Guard {
    if !try_acquire_worker_slot(&ACTIVE_WORKERS, MAX_CONCURRENT_WORKERS, &CAPPED_WAITS) {
        // Non-blocking fail-open: stay at NORMAL priority rather than stalling I/O.
        return Guard(std::marker::PhantomData);
    }
    ACTIVE_SLOT.set(true);
    let available = BUDGET
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .available(Instant::now());
    raise_with(available)
}

fn raise_with(available: bool) -> Guard {
    debug_assert!(ACTIVE.get().is_none());
    if available && set_worker_priority(THREAD_PRIORITY_HIGHEST, false) {
        RAISES.fetch_add(1, Relaxed);
        ACTIVE.set(Some(Active::High {
            start: Instant::now(),
            file: Duration::ZERO,
        }));
    } else if set_worker_priority(THREAD_PRIORITY_ABOVE_NORMAL, false) {
        FALLBACKS.fetch_add(1, Relaxed);
        ACTIVE.set(Some(Active::Fallback {
            refused: !available,
        }));
    } else {
        restore();
        release_worker_slot();
        if !available {
            notice::shield(None);
        }
    }
    Guard(std::marker::PhantomData)
}

// Helpers can own `lanes` at below-normal priority. Keep the guard on
// uncontended updates only; a contended update relinquishes it once,
// strictly BEFORE the blocking lock acquisition.
#[cfg(test)]
fn try_protected<'a, T>(mutex: &'a Mutex<T>, guard: &mut Option<Guard>) -> Option<MutexGuard<'a, T>> {
    guard.as_ref()?;
    match mutex.try_lock() {
        Ok(locked) => Some(locked),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => {
            CONTENDED_DROPS.fetch_add(1, Relaxed);
            drop(guard.take());
            None
        }
    }
}

#[cfg(test)]
pub(super) fn lock<'a, T>(mutex: &'a Mutex<T>, guard: &mut Option<Guard>) -> MutexGuard<'a, T> {
    try_protected(mutex, guard).unwrap_or_else(|| mutex.lock().unwrap_or_else(|e| e.into_inner()))
}

// A transient resource failure can require a long explicit sleep. End
// protection permanently for this read before entering the retry backoff.
pub(super) fn retry_wait(delay: Duration) {
    end();
    if !delay.is_zero() {
        std::thread::sleep(delay);
    }
}

fn end() {
    match ACTIVE.take() {
        Some(Active::High { start, file }) => {
            // Demotion can itself deschedule us. Stop the clock first.
            let wall = start.elapsed();
            restore();
            let (charged, expired) = BUDGET
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .charge(Instant::now(), wall, file);
            notice::shield(Some((charged, wall, expired)));
        }
        Some(Active::Fallback { refused }) => {
            restore();
            if refused {
                notice::shield(None);
            }
        }
        None => {}
    }
    release_worker_slot();
}

impl Drop for Guard {
    fn drop(&mut self) {
        end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_raise_covers_file_and_restores_on_errors_backoff_and_unwind() {
        std::thread::spawn(|| {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
            assert!(set_worker_priority(THREAD_PRIORITY_NORMAL, false));
            // SAFETY: the pseudo-handle denotes the isolated test thread.
            let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
            let fail = || -> Result<(), ()> {
                let _guard = raise_with(true);
                let result = file_read(|| {
                    assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
                    Err(())
                });
                assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
                result
            };
            assert_eq!(fail(), Err(()));
            assert_eq!(priority(), THREAD_PRIORITY_NORMAL);
            let unwind = std::panic::catch_unwind(|| {
                let _guard = raise_with(true);
                panic!("exercise cleanup");
            });
            assert!(unwind.is_err());
            assert_eq!(priority(), THREAD_PRIORITY_NORMAL);
            let guard = raise_with(false);
            assert_eq!(priority(), THREAD_PRIORITY_ABOVE_NORMAL);
            retry_wait(Duration::ZERO);
            assert_eq!(priority(), THREAD_PRIORITY_NORMAL);
            drop(guard);
            assert_eq!(priority(), THREAD_PRIORITY_NORMAL);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn contention_relinquishes_the_guard_before_the_worker_can_block() {
        std::thread::spawn(|| {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
            // SAFETY: the pseudo-handle denotes the isolated test thread.
            let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
            let mutex = Mutex::new(());
            let mut guard = Some(raise_with(true));
            let held = lock(&mutex, &mut guard);
            assert_eq!(priority(), THREAD_PRIORITY_HIGHEST);
            assert!(try_protected(&mutex, &mut guard).is_none());
            assert!(guard.is_none());
            assert_eq!(priority(), THREAD_PRIORITY_NORMAL);
            drop(held);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn two_readers_share_a_rolling_allowance_and_charge_the_last_overrun() {
        let mut b = Budget::default();
        let at = Instant::now();
        let ms = Duration::from_millis;
        assert_eq!(b.charge(at, ms(90), ms(50)), (ms(40), false));
        assert!(b.available(at + ms(20)));
        assert_eq!(b.charge(at + ms(30), ms(24), ms(3)), (ms(21), true));
        assert!(!b.available(at + ms(99)));
        assert!(b.available(at + ms(100)));
        assert_eq!(b.spent, ms(21));
        assert!(b.available(at + ms(130)));
        assert_eq!(b.spent, Duration::ZERO);
    }

    #[test]
    fn concurrent_worker_cap_bounds_active_shields_at_four() {
        assert_eq!(MAX_CONCURRENT_WORKERS, 4);
        let active = AtomicUsize::new(0);
        let capped = AtomicU64::new(0);
        for expected in 1..=MAX_CONCURRENT_WORKERS {
            assert!(try_acquire_worker_slot(&active, MAX_CONCURRENT_WORKERS, &capped));
            assert_eq!(active.load(Relaxed), expected);
        }
        assert!(!try_acquire_worker_slot(&active, MAX_CONCURRENT_WORKERS, &capped));
        assert_eq!(active.load(Relaxed), MAX_CONCURRENT_WORKERS);
        assert_eq!(capped.load(Relaxed), 1);
        active.fetch_sub(1, Release);
        assert!(try_acquire_worker_slot(&active, MAX_CONCURRENT_WORKERS, &capped));
        assert_eq!(capped.load(Relaxed), 1);

        // Verify `retry_wait` + `Drop` releases the slot strictly once.
        std::thread::spawn(|| {
            let before = ACTIVE_WORKERS.load(Relaxed);
            let guard = raise();
            let after_raise = ACTIVE_WORKERS.load(Relaxed);
            assert!(after_raise <= MAX_CONCURRENT_WORKERS);
            retry_wait(Duration::ZERO);
            assert!(ACTIVE_WORKERS.load(Relaxed) <= before);
            drop(guard);
            assert!(ACTIVE_WORKERS.load(Relaxed) <= before);
        })
        .join()
        .unwrap();
    }
}
