//! Shared single-OS-thread timer wheel for periodic/delayed low-frequency
//! watchers (`LARP_UNIFIED_WORK_POOL=1` / `LARP_CHASE_LEV_POOL=1`).
//!
//! Replaces many standalone sleeping watcher threads (e.g. `larp jobpool`,
//! `larp-pipelines-later`, pool telemetry) with one min-heap timer thread
//! (`larp-timer-wheel`) using panic-isolated callbacks and clean cancellation.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomOrd};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

enum TaskKind {
    Periodic {
        interval: Duration,
        cb: Box<dyn FnMut() -> bool + Send + 'static>,
    },
    Once(Option<Box<dyn FnOnce() + Send + 'static>>),
}

struct TimerTask {
    name: &'static str,
    next_due: Instant,
    seq: u64,
    cancelled: Arc<AtomicBool>,
    kind: TaskKind,
}

impl PartialEq for TimerTask {
    fn eq(&self, other: &Self) -> bool {
        self.next_due == other.next_due && self.seq == other.seq
    }
}

impl Eq for TimerTask {}

impl PartialOrd for TimerTask {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Min-heap order: earliest `next_due` (then lowest `seq`) pops first.
impl Ord for TimerTask {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .next_due
            .cmp(&self.next_due)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Cancellation handle returned when scheduling a task on [`TimerWheel`].
/// Dropping the handle leaves the task running until it returns `false` or fires once;
/// call [`Self::cancel`] to stop it early.
#[derive(Clone)]
pub struct TimerHandle {
    cancelled: Arc<AtomicBool>,
}

impl TimerHandle {
    /// Marks the scheduled task cancelled; it will be discarded without firing again.
    #[cfg(test)]
    pub fn cancel(&self) {
        self.cancelled.store(true, AtomOrd::Release);
    }

    #[allow(dead_code)]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(AtomOrd::Acquire)
    }
}

struct Shared {
    heap: Mutex<BinaryHeap<TimerTask>>,
    wake: Condvar,
    shutdown: AtomicBool,
    next_seq: AtomicU64,
    active: AtomicUsize,
    ticks: AtomicU64,
    panics: AtomicU64,
}

/// Single-OS-thread min-heap timer wheel driving periodic and one-shot tasks.
pub struct TimerWheel {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl TimerWheel {
    /// Spawns a dedicated `larp-timer-wheel` OS thread.
    pub fn new(name: &'static str) -> Self {
        let shared = Arc::new(Shared {
            heap: Mutex::new(BinaryHeap::new()),
            wake: Condvar::new(),
            shutdown: AtomicBool::new(false),
            next_seq: AtomicU64::new(1),
            active: AtomicUsize::new(0),
            ticks: AtomicU64::new(0),
            panics: AtomicU64::new(0),
        });
        let s = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || wheel_loop(&s))
            .expect("spawn timer wheel");
        Self {
            shared,
            thread: Mutex::new(Some(handle)),
        }
    }

    /// Schedules a periodic callback running every `interval` until it returns `false`
    /// or its [`TimerHandle`] is cancelled.
    pub fn schedule_periodic(
        &self,
        name: &'static str,
        interval: Duration,
        cb: impl FnMut() -> bool + Send + 'static,
    ) -> TimerHandle {
        let interval = interval.max(Duration::from_millis(1));
        let cancelled = Arc::new(AtomicBool::new(false));
        let task = TimerTask {
            name,
            next_due: Instant::now() + interval,
            seq: self.shared.next_seq.fetch_add(1, AtomOrd::Relaxed),
            cancelled: Arc::clone(&cancelled),
            kind: TaskKind::Periodic {
                interval,
                cb: Box::new(cb),
            },
        };
        self.push_task(task);
        TimerHandle { cancelled }
    }

    fn deadline_after(now: Instant, delay: Duration) -> Instant {
        now.checked_add(delay).unwrap_or_else(|| {
            let mut step = delay / 2;
            let mut clamped = now;
            while !step.is_zero() {
                if let Some(next) = clamped.checked_add(step) {
                    clamped = next;
                }
                step /= 2;
            }
            clamped
        })
    }

    /// Schedules a one-shot callback firing once after `delay` unless cancelled.
    pub fn schedule_once(
        &self,
        name: &'static str,
        delay: Duration,
        cb: impl FnOnce() + Send + 'static,
    ) -> TimerHandle {
        let cancelled = Arc::new(AtomicBool::new(false));
        let task = TimerTask {
            name,
            next_due: Self::deadline_after(Instant::now(), delay),
            seq: self.shared.next_seq.fetch_add(1, AtomOrd::Relaxed),
            cancelled: Arc::clone(&cancelled),
            kind: TaskKind::Once(Some(Box::new(cb))),
        };
        self.push_task(task);
        TimerHandle { cancelled }
    }

    fn push_task(&self, task: TimerTask) {
        if self.shared.shutdown.load(AtomOrd::Acquire) {
            return;
        }
        let mut heap = self.shared.heap.lock().unwrap_or_else(|e| e.into_inner());
        let wake = heap.peek().is_none_or(|top| task.next_due < top.next_due);
        heap.push(task);
        self.shared.active.fetch_add(1, AtomOrd::Relaxed);
        if wake {
            self.shared.wake.notify_one();
        }
    }

    /// Number of scheduled (not yet completed/removed) timer tasks.
    pub fn active_tasks(&self) -> usize {
        self.shared.active.load(AtomOrd::Relaxed)
    }

    /// Total callback invocations executed on this wheel.
    #[allow(dead_code)]
    pub fn ticks_executed(&self) -> u64 {
        self.shared.ticks.load(AtomOrd::Relaxed)
    }

    /// Total panics caught and isolated from callbacks.
    #[allow(dead_code)]
    pub fn panic_count(&self) -> u64 {
        self.shared.panics.load(AtomOrd::Relaxed)
    }

    /// Stops the timer wheel thread cleanly and joins it.
    pub fn shutdown(&self) {
        self.shared.shutdown.store(true, AtomOrd::Release);
        {
            let _g = self.shared.heap.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.wake.notify_all();
        }
        if let Some(handle) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

impl Drop for TimerWheel {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn wheel_loop(shared: &Shared) {
    loop {
        let mut task = {
            let mut heap = shared.heap.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if shared.shutdown.load(AtomOrd::Acquire) {
                    return;
                }
                let Some(top) = heap.peek() else {
                    heap = shared.wake.wait(heap).unwrap_or_else(|e| e.into_inner());
                    continue;
                };
                if top.cancelled.load(AtomOrd::Acquire) {
                    let _ = heap.pop();
                    shared.active.fetch_sub(1, AtomOrd::Relaxed);
                    continue;
                }
                let now = Instant::now();
                if top.next_due <= now {
                    break heap.pop().unwrap();
                }
                let wait_for = top.next_due.saturating_duration_since(now);
                let (next_heap, _) = shared
                    .wake
                    .wait_timeout(heap, wait_for)
                    .unwrap_or_else(|e| e.into_inner());
                heap = next_heap;
            }
        };

        if task.cancelled.load(AtomOrd::Acquire) {
            shared.active.fetch_sub(1, AtomOrd::Relaxed);
            continue;
        }

        let name = task.name;
        let reschedule = match task.kind {
            TaskKind::Periodic { interval, ref mut cb } => {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb()));
                shared.ticks.fetch_add(1, AtomOrd::Relaxed);
                match res {
                    Ok(keep) => keep.then_some(interval),
                    Err(_) => {
                        shared.panics.fetch_add(1, AtomOrd::Relaxed);
                        tracing::error!(task = name, "timer wheel: periodic callback panicked; removing task");
                        None
                    }
                }
            }
            TaskKind::Once(ref mut slot) => {
                if let Some(cb) = slot.take() {
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(cb));
                    shared.ticks.fetch_add(1, AtomOrd::Relaxed);
                    if res.is_err() {
                        shared.panics.fetch_add(1, AtomOrd::Relaxed);
                        tracing::error!(task = name, "timer wheel: one-shot callback panicked");
                    }
                }
                None
            }
        };

        if let Some(interval) = reschedule
            && !task.cancelled.load(AtomOrd::Acquire)
            && !shared.shutdown.load(AtomOrd::Acquire)
        {
            task.next_due = Instant::now() + interval;
            let mut heap = shared.heap.lock().unwrap_or_else(|e| e.into_inner());
            let wake = heap.peek().is_none_or(|top| task.next_due < top.next_due);
            heap.push(task);
            if wake {
                shared.wake.notify_one();
            }
        } else {
            shared.active.fetch_sub(1, AtomOrd::Relaxed);
        }
    }
}

static GLOBAL: OnceLock<TimerWheel> = OnceLock::new();

/// Lazily initializes and returns the process-wide shared timer wheel (`1` OS thread).
/// Never spawns a thread unless a caller schedules a watcher.
pub fn global() -> &'static TimerWheel {
    GLOBAL.get_or_init(|| {
        tracing::info!("jobpool_timer: shared TimerWheel (1 OS thread) started");
        TimerWheel::new("larp-timer-wheel")
    })
}

/// Number of active tasks on the global timer wheel (`0` if never initialized).
pub fn global_active_tasks() -> usize {
    GLOBAL.get().map_or(0, TimerWheel::active_tasks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timer_wheel_runs_periodic_once_cancel_and_isolates_panic() {
        let wheel = TimerWheel::new("larp-timer-test");
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticks_cb = Arc::clone(&ticks);
        let _h = wheel.schedule_periodic("counter", Duration::from_millis(5), move || {
            ticks_cb.fetch_add(1, AtomOrd::Relaxed) + 1 < 3
        });

        let once_fired = Arc::new(AtomicBool::new(false));
        let once_cb = Arc::clone(&once_fired);
        let _o = wheel.schedule_once("once", Duration::from_millis(8), move || {
            once_cb.store(true, AtomOrd::Release);
        });

        let cancel_fired = Arc::new(AtomicBool::new(false));
        let cancel_cb = Arc::clone(&cancel_fired);
        let ch = wheel.schedule_once("cancelled", Duration::from_millis(120), move || {
            cancel_cb.store(true, AtomOrd::Release);
        });
        ch.cancel();

        let _p = wheel.schedule_once("panic-task", Duration::from_millis(3), || {
            panic!("intentional test panic");
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while (ticks.load(AtomOrd::Relaxed) < 3 || !once_fired.load(AtomOrd::Acquire))
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(ticks.load(AtomOrd::Relaxed), 3);
        assert!(once_fired.load(AtomOrd::Acquire));
        assert!(!cancel_fired.load(AtomOrd::Acquire));
        assert_eq!(wheel.panic_count(), 1);
        assert!(wheel.ticks_executed() >= 5);

        let drain_deadline = Instant::now() + Duration::from_secs(1);
        while wheel.active_tasks() > 0 && Instant::now() < drain_deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(wheel.active_tasks(), 0);
        wheel.shutdown();
    }
}
