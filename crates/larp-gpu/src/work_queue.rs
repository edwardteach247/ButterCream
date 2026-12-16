//! Bounded multi-worker background task queue for parallel texture detiling
//! and ahead-of-time host texture pre-creation (`02-larpcity #6797`, `Mangrove 5765dd7`).
//!
//! Callers use non-blocking [`try_push`] so title and recording threads never
//! block on backpressure; if the bounded queue is full, work simply runs later
//! on the normal drain path.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, OnceLock};

type Job = Box<dyn FnOnce() + Send + 'static>;

const MAX_QUEUED_JOBS: usize = 512;

struct QueueState {
    jobs: VecDeque<Job>,
}

struct SharedPool {
    state: Mutex<QueueState>,
    cond: Condvar,
}

static SHARED: OnceLock<std::sync::Arc<SharedPool>> = OnceLock::new();

fn worker_threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        if let Some(n) = std::env::var("LARP_WORK_QUEUE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            return n.clamp(1, 8);
        }
        let usable = crate::cpus::usable();
        if usable >= 24 { 2 } else { 1 }
    })
}

fn shared() -> &'static std::sync::Arc<SharedPool> {
    SHARED.get_or_init(|| {
        let shared = std::sync::Arc::new(SharedPool {
            state: Mutex::new(QueueState { jobs: VecDeque::with_capacity(64) }),
            cond: Condvar::new(),
        });
        let n = worker_threads();
        for i in 0..n {
            let p = std::sync::Arc::clone(&shared);
            let _ = std::thread::Builder::new()
                .name(format!("larp-work-{i}"))
                .spawn(move || {
                    #[cfg(windows)]
                    unsafe {
                        use windows_sys::Win32::System::Threading::{
                            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                        };
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                    }
                    loop {
                        let job = {
                            let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
                            while st.jobs.is_empty() {
                                st = p.cond.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            st.jobs.pop_front()
                        };
                        if let Some(job) = job {
                            job();
                        }
                    }
                });
        }
        shared
    })
}

/// Non-blocking enqueue onto the bounded background work pool. Returns `true`
/// if queued, `false` if the queue is at capacity (`MAX_QUEUED_JOBS`).
pub(crate) fn try_push(job: impl FnOnce() + Send + 'static) -> bool {
    let p = shared();
    let mut st = p.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.jobs.len() >= MAX_QUEUED_JOBS {
        return false;
    }
    st.jobs.push_back(Box::new(job));
    drop(st);
    p.cond.notify_one();
    true
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use super::*;

    #[test]
    fn work_queue_executes_submitted_jobs() {
        let done = Arc::new(AtomicUsize::new(0));
        for _ in 0..8 {
            let d = Arc::clone(&done);
            assert!(try_push(move || {
                d.fetch_add(1, Ordering::Release);
            }));
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while done.load(Ordering::Acquire) < 8 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(done.load(Ordering::Acquire), 8);
    }
}
