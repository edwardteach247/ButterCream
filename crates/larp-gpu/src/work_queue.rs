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

/// `LARP_UPLOAD_ARENA_ONE` (`26-mandy 6558d1d06..78e75f11a`, default ON unless `0`):
/// when the upload arena is full, coordinates streaming threads so only ONE
/// thread allocates the next arena while peers wait up to 4 x 250 ms instead of
/// racing to create redundant heaps and discarding all but one.
#[allow(dead_code)]
pub(crate) mod upload_arena_one {
    use std::cell::Cell;
    use std::marker::PhantomData;
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::Duration;

    const WAIT_STEPS: usize = 4;
    const WAIT_STEP: Duration = Duration::from_millis(250);

    thread_local! {
        static NO_WAIT_DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    /// `!Send` RAII guard preventing a thread holding a critical lock (e.g.
    /// submit/present path) from blocking on a peer's arena allocation.
    pub(crate) struct NoArenaWait {
        _not_send: PhantomData<*const ()>,
    }

    impl NoArenaWait {
        pub(crate) fn enter() -> Self {
            NO_WAIT_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
            Self { _not_send: PhantomData }
        }
    }

    impl Drop for NoArenaWait {
        fn drop(&mut self) {
            NO_WAIT_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }

    pub(crate) fn parse_enabled(raw: Option<&str>) -> bool {
        !matches!(
            raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    }

    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = parse_enabled(
                std::env::var("LARP_UPLOAD_ARENA_ONE")
                    .or_else(|_| std::env::var("LEONIDA_UPLOAD_ARENA_ONE"))
                    .ok()
                    .as_deref(),
            );
            tracing::info!(on, "upload arena: single-maker coordination (LARP_UPLOAD_ARENA_ONE)");
            on
        })
    }

    #[derive(Default)]
    struct State {
        making: bool,
        generation: u64,
    }

    static GATE: OnceLock<(Mutex<State>, Condvar)> = OnceLock::new();

    fn gate() -> &'static (Mutex<State>, Condvar) {
        GATE.get_or_init(|| (Mutex::new(State::default()), Condvar::new()))
    }

    /// Role returned by [`enter`]: either `Maker` (caller allocates the arena
    /// and signals peers on drop) or `Retry` (a peer just published a fresh
    /// arena so the caller should re-check before allocating).
    #[derive(Debug, PartialEq, Eq)]
    pub(crate) enum Turn {
        Maker(MakerGuard),
        Retry,
        Bypass,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) struct MakerGuard {
        active: bool,
    }

    impl Drop for MakerGuard {
        fn drop(&mut self) {
            if !self.active {
                return;
            }
            let (lock, cv) = gate();
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            st.making = false;
            st.generation = st.generation.wrapping_add(1);
            cv.notify_all();
        }
    }

    /// Coordinates arena creation: if another thread is already creating an
    /// arena and this thread is not inside [`NoArenaWait`], waits up to
    /// `4 x 250 ms` for it to finish and returns [`Turn::Retry`].
    pub(crate) fn enter() -> Turn {
        if !enabled() || NO_WAIT_DEPTH.with(Cell::get) > 0 {
            return Turn::Bypass;
        }
        let (lock, cv) = gate();
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !st.making {
            st.making = true;
            return Turn::Maker(MakerGuard { active: true });
        }
        let seen_gen = st.generation;
        for _ in 0..WAIT_STEPS {
            let (next, _) = cv.wait_timeout(st, WAIT_STEP).unwrap_or_else(|e| e.into_inner());
            st = next;
            if st.generation != seen_gen || !st.making {
                return Turn::Retry;
            }
        }
        Turn::Bypass
    }
}

/// Async `"larp-clamp"` helper (`26-mandy 12ebe9c0c`): compiles the indirect-
/// argument clamp pipeline on a dedicated startup thread so the first indirect
/// draw in play never pays a 35–60 ms FXC compile stall.
#[allow(dead_code)]
pub(crate) fn spawn_clamp_prewarm(init: fn()) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("larp-clamp".into()).spawn(init);
    });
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

    #[test]
    fn upload_arena_one_coordinates_single_maker_and_respects_no_wait_guard() {
        assert!(upload_arena_one::parse_enabled(None));
        assert!(upload_arena_one::parse_enabled(Some("1")));
        assert!(!upload_arena_one::parse_enabled(Some("0")));
        assert!(!upload_arena_one::parse_enabled(Some("off")));

        // Inside `NoArenaWait`, `enter()` always bypasses without blocking.
        let _guard = upload_arena_one::NoArenaWait::enter();
        assert_eq!(upload_arena_one::enter(), upload_arena_one::Turn::Bypass);
        drop(_guard);

        // Outside `NoArenaWait`, first caller becomes Maker and peer retries once Maker drops.
        let maker = upload_arena_one::enter();
        assert!(matches!(maker, upload_arena_one::Turn::Maker(_)));
        std::thread::scope(|s| {
            let peer = s.spawn(upload_arena_one::enter);
            std::thread::sleep(Duration::from_millis(20));
            drop(maker);
            assert_eq!(peer.join().unwrap(), upload_arena_one::Turn::Retry);
        });
    }
}
