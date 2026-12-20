//! One FIFO for synchronous access and accepted background save commits
//! (`01-vodka`, GPL-3.0-or-later). The mutex protects admission and turn
//! changes only, never disk I/O.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::xasync::{self, Background as Task};
use super::{HRESULT, S_OK};

/// Upper bound on queued off-game-thread save commits (`CR-5`).
/// Keeps memory bounded during runaway update bursts while staying well above
/// normal gameplay bursts (1-2 updates per autosave) and test backlogs (64).
const MAX_PENDING_JOBS: usize = 128;

struct Job {
    ticket: u64,
    // Publishes status and returns any work that can run title code.
    run: Box<dyn FnOnce(Turn<'_>) -> Option<Task> + Send>,
}

#[derive(Default)]
struct State {
    issued: u64,
    finished: u64,
    last_save: u64,
    deadline: Option<Instant>,
    pending: VecDeque<Job>,
    in_flight_saves: usize,
    draining: bool,
}

pub(super) struct Order {
    state: Mutex<State>,
    changed: Condvar,
    // Host dispatch is never inline. Tests can inject launch failures.
    launch: fn(Task) -> Result<(), Task>,
}

impl Default for Order {
    fn default() -> Self {
        Self {
            state: Mutex::default(),
            changed: Condvar::new(),
            launch: xasync::background,
        }
    }
}

pub(super) struct Turn<'a>(&'a Order);

impl Order {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait(&self, ticket: u64) -> Turn<'_> {
        let _ready = self
            .changed
            .wait_while(self.lock(), |s| s.finished != ticket)
            .unwrap_or_else(|e| e.into_inner());
        Turn(self)
    }

    pub(super) fn enter(&self) -> Turn<'_> {
        let mut state = self.lock();
        let ticket = state.issued;
        state.issued += 1;
        drop(state);
        self.wait(ticket)
    }

    /// Register under the ticket lock. As soon as registration publishes
    /// E_PENDING, cancellation may run a callback that reads or deletes.
    /// It cannot acquire a ticket ahead of this save. Registration itself
    /// must only register the call, never run a completion.
    pub(super) fn schedule<F>(
        self: &Arc<Self>,
        register: impl FnOnce() -> Result<F, HRESULT>,
        apply: impl FnOnce(Turn<'_>) -> HRESULT + Send + 'static,
    ) -> HRESULT
    where
        F: FnOnce(HRESULT) -> Option<Task> + Send + 'static,
    {
        let mut state = self.lock();
        let publish = match register() {
            Ok(publish) => publish,
            Err(hr) => return hr,
        };
        let start_drainer = || {
            let order = self.clone();
            (self.launch)(Box::new(move || order.drain()))
        };
        if state.deadline.is_some()
            || state.in_flight_saves >= MAX_PENDING_JOBS
            || (!state.draining && start_drainer().is_err())
        {
            let full = state.deadline.is_none() && state.in_flight_saves >= MAX_PENDING_JOBS;
            // No ticket was issued. The block is registered, so report
            // failure through the exact call, even if it was already canceled.
            drop(state);
            if full {
                tracing::warn!(
                    limit = MAX_PENDING_JOBS,
                    "game save: pending async save queue full; aborting excess update"
                );
            }
            if let Some(deliver) = publish(xasync::E_ABORT) {
                deliver();
            }
            return S_OK;
        }

        let ticket = state.issued;
        state.issued += 1;
        state.last_save = state.issued;
        state.in_flight_saves += 1;
        state.draining = true;
        state.pending.push_back(Job {
            ticket,
            run: Box::new(move |turn| publish(apply(turn))),
        });
        S_OK
    }

    fn drain(&self) {
        let mut deferred = Vec::new();
        loop {
            let mut state = self.lock();
            let Some(job) = state.pending.pop_front() else {
                // Retire atomically with the empty check. The next submission
                // will start its own drainer even if a fallback blocks here.
                state.draining = false;
                break;
            };
            drop(state);
            let deliver = (job.run)(self.wait(job.ticket));
            {
                let mut s = self.lock();
                s.in_flight_saves = s.in_flight_saves.saturating_sub(1);
            }
            if let Some(deliver) = deliver
                && let Err(deliver) = (self.launch)(deliver)
            {
                deferred.push(deliver);
            }
        }
        // Every result is published and the drainer has retired. A refused
        // callback can now wait for a later status or reenter the FIFO.
        for deliver in deferred {
            deliver();
        }
    }

    /// A later console handler may consume the signal and keep playing.
    /// Wait only for the saves accepted so far and leave admission open.
    pub(super) fn flush(&self, grace: Duration) -> bool {
        let state = self.lock();
        let through = state.last_save;
        let (state, _) = self
            .changed
            .wait_timeout_while(state, grace, |s| s.finished < through)
            .unwrap_or_else(|e| e.into_inner());
        state.finished >= through
    }

    /// Seal admission and wait only through the last accepted commit. Even
    /// concurrent or repeated exit paths share one absolute deadline.
    pub(super) fn shutdown(&self, grace: Duration) -> bool {
        let mut state = self.lock();
        let deadline = *state.deadline.get_or_insert_with(|| Instant::now() + grace);
        let (state, _) = self
            .changed
            .wait_timeout_while(
                state,
                deadline.saturating_duration_since(Instant::now()),
                |s| s.finished < s.last_save,
            )
            .unwrap_or_else(|e| e.into_inner());
        state.finished >= state.last_save
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.0.lock().finished += 1;
        self.0.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc;

    use super::*;

    const TIMEOUT: Duration = Duration::from_secs(10);

    fn callback(f: impl FnOnce(HRESULT) + Send + 'static) -> impl FnOnce(HRESULT) -> Option<Task> {
        move |hr| -> Option<Task> { Some(Box::new(move || f(hr))) }
    }

    fn launch_first(launches: &AtomicUsize, task: Task) -> Result<(), Task> {
        if launches.fetch_add(1, Ordering::Relaxed) == 0 {
            xasync::background(task)
        } else {
            Err(task)
        }
    }

    #[test]
    fn a_console_signal_waits_only_for_accepted_writes_and_does_not_seal_admission() {
        let order = Order::default();
        let turn = order.enter();
        assert!(order.flush(Duration::ZERO)); // no save pending
        order.lock().last_save = 1;
        assert!(!order.flush(Duration::ZERO));
        drop(turn);
        assert!(order.flush(Duration::ZERO));
        assert!(order.lock().deadline.is_none());
    }

    #[test]
    fn rejected_launch_completes_outside_the_lock_without_a_ticket() {
        let order = Arc::new(Order {
            launch: Err,
            ..Order::default()
        });
        let (send, received) = mpsc::channel();
        let check = order.clone();
        assert_eq!(
            order.schedule(
                || Ok(callback(move |hr| {
                    assert!(check.state.try_lock().is_ok());
                    send.send(hr).unwrap();
                })),
                |_| unreachable!(),
            ),
            S_OK
        );
        assert_eq!(received.recv_timeout(TIMEOUT).unwrap(), xasync::E_ABORT);
        assert_eq!(order.lock().issued, 0);
        let _reader = order.enter();
        assert!(order.shutdown(Duration::ZERO));
    }

    #[test]
    fn one_drainer_for_a_backlog_even_when_completion_launches_fail() {
        const COUNT: usize = 64;
        static LAUNCHES: AtomicUsize = AtomicUsize::new(0);
        LAUNCHES.store(0, Ordering::Relaxed);
        let order = Arc::new(Order {
            launch: |task| launch_first(&LAUNCHES, task),
            ..Order::default()
        });
        let prior = order.enter();
        let (writes, written) = mpsc::channel();
        let (send, received) = mpsc::channel();
        for i in 0..COUNT {
            let writes = writes.clone();
            let send = send.clone();
            assert_eq!(
                order.schedule(
                    || Ok(callback(move |hr| send.send((i, hr)).unwrap())),
                    move |_turn| {
                        writes.send(i).unwrap();
                        S_OK
                    },
                ),
                S_OK
            );
        }
        drop(prior);
        for i in 0..COUNT {
            assert_eq!(written.recv_timeout(TIMEOUT).unwrap(), i);
            assert_eq!(received.recv_timeout(TIMEOUT).unwrap(), (i, S_OK));
        }
        assert!(order.shutdown(TIMEOUT));
    }

    #[test]
    fn queue_bound_rejects_excess_commits_outside_lock_with_e_abort() {
        let order = Arc::new(Order::default());
        let prior = order.enter();
        let (send, received) = mpsc::channel();
        for i in 0..MAX_PENDING_JOBS {
            let send = send.clone();
            assert_eq!(
                order.schedule(
                    || Ok(callback(move |hr| send.send((i, hr)).unwrap())),
                    |_| S_OK,
                ),
                S_OK
            );
        }
        let check = order.clone();
        let (rej_send, rej_rx) = mpsc::channel();
        assert_eq!(
            order.schedule(
                || Ok(callback(move |hr| {
                    assert!(check.state.try_lock().is_ok());
                    rej_send.send(hr).unwrap();
                })),
                |_| unreachable!("excess job must not run"),
            ),
            S_OK
        );
        assert_eq!(rej_rx.recv_timeout(TIMEOUT).unwrap(), xasync::E_ABORT);
        drop(prior);
        for _ in 0..MAX_PENDING_JOBS {
            assert_eq!(received.recv_timeout(TIMEOUT).unwrap().1, S_OK);
        }
        assert!(order.shutdown(TIMEOUT));
    }
}
