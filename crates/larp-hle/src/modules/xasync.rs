//! XTaskQueue and XAsync: the runtime's callback queues and async-call
//! blocks, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! As documented for the public API: a queue has a work port and a
//! completion port, each dispatched manually (the title calls dispatch),
//! on a thread pool, serialised on one thread, or immediately on the
//! submitting thread. A null queue handle means the process queue. An
//! async block's system area holds its status and result size, so both
//! stay readable after our state for the call is gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, OnceLock};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// The task-queue provider; it is also the interface id titles ask for.
pub const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const WORK: u32 = 0;
const COMPLETION: u32 = 1;
const INFINITE: u32 = u32::MAX;

type Callback = extern "system" fn(*mut c_void, bool);
type DropContext = extern "system" fn(*mut c_void);
type MonitorCallback = extern "system" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "system" fn(*mut c_void);
type CompletionRoutine = extern "system" fn(*mut AsyncBlock);
type Provider = extern "system" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

/// Host work run on the async worker pool (`01-vodka`, used by `xgamesave::order`).
pub(super) type Background = Box<dyn FnOnce() + Send>;

/// A queued callback (either a task-queue callback or host background work).
enum TaskCallback {
    Queue(Callback),
    Background(Background),
}

/// A title callback and its context (addresses, so tasks can cross threads).
///
/// Move-only so a task whose context owns a reference (an `Arc<Call>` from
/// `XAsyncSchedule`, reclaimed by `on_drop`; `02-larpcity #4913`) runs at most
/// once and automatically reclaims its reference if dropped without running
/// (e.g. refused submission or a manual queue closed with pending work).
struct Task {
    context: usize,
    callback: Option<TaskCallback>,
    on_drop: usize,
    owner: Option<std::sync::Weak<Queue>>,
    in_flight: Option<WorkGuard>,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: Some(TaskCallback::Queue(callback)),
            on_drop: 0,
            owner: None,
            in_flight: None,
        }
    }

    /// [`Self::new`] with a context that owns a reference `on_drop` drops back
    /// (called once if the task is discarded without running).
    fn owning(context: *mut c_void, callback: Callback, on_drop: DropContext) -> Task {
        Task {
            context: context as usize,
            callback: Some(TaskCallback::Queue(callback)),
            on_drop: on_drop as usize,
            owner: None,
            in_flight: None,
        }
    }

    fn run_raw(mut self, canceled: bool) {
        // The callback takes the owned context reference back, so `Drop` must
        // not reclaim it.
        self.on_drop = 0;
        let context = self.context;
        let Some(callback) = self.callback.take() else {
            return;
        };
        match callback {
            TaskCallback::Queue(callback) => callback(context as *mut c_void, canceled),
            TaskCallback::Background(work) => work(),
        }
    }

    fn run(mut self, canceled: bool) {
        let queue = self.owner.as_ref().and_then(std::sync::Weak::upgrade);
        let guard = self.in_flight.take().or_else(|| queue.as_ref().map(WorkGuard::enter));
        let running = queue.as_ref().map(Running::enter);
        self.run_raw(canceled);
        drop(running);
        drop(guard);
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        if self.on_drop != 0 {
            // SAFETY: stored from a `DropContext` in `owning`; cleared before
            // `run` invokes the callback, so this fires at most once when the
            // task is discarded without running.
            let on_drop: DropContext = unsafe { std::mem::transmute(self.on_drop) };
            self.on_drop = 0;
            on_drop(self.context as *mut c_void);
        }
    }
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<Task>>,
    ready: Condvar,
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized {
            let worker = port.clone();
            let started = std::thread::Builder::new()
                .name("xasync-serial".into())
                .spawn(move || {
                    larp_tracy::thread_name("xasync: serialized port");
                    super::placement::title_thread();
                    loop {
                        match worker.take(1000, || false) {
                            Some(task) => task.run(false),
                            // Final recheck once strong_count == 1 closes the race where a task
                            // arrived between `take` returning `None` and the last queue closing
                            // (`W23A-10(b)`, ref `11-larp-rtx 9ade3dee`, `GPL-3.0-or-later`).
                            None if worker.finished() => break,
                            None => {}
                        }
                    }
                });
            if let Err(error) = started {
                tracing::warn!(%error, "xasync: serialized port worker refused by OS; tasks will run inline");
            }
        }
        port
    }

    fn finished(self: &Arc<Self>) -> bool {
        Arc::strong_count(self) == 1 && lock(&self.tasks).is_empty()
    }

    fn submit_checked(&self, task: Task, ended: impl Fn() -> bool) -> bool {
        match self.mode {
            Mode::Immediate => {
                if ended() {
                    return false;
                }
                task.run(false);
            }
            Mode::ThreadPool => {
                if ended() {
                    return false;
                }
                if let Err(task) = POOL.submit(task) {
                    task.run(false);
                }
            }
            Mode::Manual | Mode::Serialized => {
                let mut tasks = lock(&self.tasks);
                if ended() {
                    return false;
                }
                tasks.push_back(task);
                self.ready.notify_one();
            }
        }
        true
    }

    /// The next queued task, waiting up to `timeout_ms`, or until `ended`
    /// (checked whenever the port is woken) says no task will come.
    fn take(&self, timeout_ms: u32, ended: impl Fn() -> bool) -> Option<Task> {
        let waiting = |t: &mut VecDeque<Task>| t.is_empty() && !ended();
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, waiting)
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, waiting)
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        tasks.pop_front()
    }
}

thread_local! {
    /// Queues whose tasks or termination callbacks this thread is currently
    /// executing, as `(Arc::as_ptr(queue), count)` (`02-larpcity #433`).
    static RUNNING: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct Running;

impl Running {
    fn enter(queue: &Arc<Queue>) -> Self {
        Self::holding(queue, 1)
    }

    fn holding(queue: &Arc<Queue>, count: usize) -> Self {
        RUNNING.with(|r| r.borrow_mut().push((Arc::as_ptr(queue) as usize, count)));
        Self
    }

    fn depth(queue: &Arc<Queue>) -> usize {
        let at = Arc::as_ptr(queue) as usize;
        RUNNING.with(|r| {
            r.borrow()
                .iter()
                .filter(|&&(q, _)| q == at)
                .map(|&(_, n)| n)
                .sum()
        })
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        RUNNING.with(|r| r.borrow_mut().pop());
    }
}

struct TermCallback {
    context: usize,
    callback: TerminatedCallback,
}

impl TermCallback {
    fn run(self) {
        (self.callback)(self.context as *mut c_void);
    }
}

#[derive(Default)]
struct TermState {
    terminated: bool,
    outstanding: usize,
    running_callbacks: usize,
    held_by_waiters: usize,
    pending_callbacks: Vec<TermCallback>,
}

struct WorkGuard(Arc<Queue>);

impl WorkGuard {
    fn enter(queue: &Arc<Queue>) -> Self {
        let mut term = lock(&queue.term);
        term.outstanding += 1;
        drop(term);
        Self(Arc::clone(queue))
    }
}

impl Drop for WorkGuard {
    fn drop(&mut self) {
        let dispatch = {
            let mut term = lock(&self.0.term);
            term.outstanding = term.outstanding.saturating_sub(1);
            if term.outstanding == 0 || term.terminated {
                self.0.term_cv.notify_all();
            }
            if term.outstanding == 0 {
                self.0.take_ready_termination_callbacks(&mut term)
            } else {
                None
            }
        };
        if let Some((callbacks, guard)) = dispatch {
            Queue::spawn_termination_callbacks(callbacks, guard);
        }
    }
}

struct RunningCallbackGuard(Arc<Queue>);

impl Drop for RunningCallbackGuard {
    fn drop(&mut self) {
        let mut term = lock(&self.0.term);
        term.running_callbacks = term.running_callbacks.saturating_sub(1);
        let next = self.0.take_ready_termination_callbacks(&mut term);
        self.0.term_cv.notify_all();
        drop(term);
        if let Some((callbacks, guard)) = next {
            Queue::spawn_termination_callbacks(callbacks, guard);
        }
    }
}

fn run_for_queue(queue: &Arc<Queue>, mut task: Task, canceled: bool) {
    let _guard = task.in_flight.take().unwrap_or_else(|| WorkGuard::enter(queue));
    let _running = Running::enter(queue);
    task.run_raw(canceled);
}

fn cancel_pending_for_queue(queue: &Arc<Queue>, pending: Vec<Task>) {
    let items: Vec<(Task, WorkGuard)> = pending
        .into_iter()
        .map(|mut task| {
            let guard = task.in_flight.take().unwrap_or_else(|| WorkGuard::enter(queue));
            (task, guard)
        })
        .collect();
    let total = items.len();
    for (idx, (task, guard)) in items.into_iter().enumerate() {
        let _siblings = Running::holding(queue, total - idx - 1);
        let _running = Running::enter(queue);
        task.run_raw(true);
        drop(_running);
        drop(_siblings);
        drop(guard);
    }
}

/// Lean bounded overflow worker pool (`FN2-CPU.1`): normal gameplay routes up to
/// [`MAX_XASYNC_BG_INFLIGHT`] concurrent callbacks onto the unified Tier-2 BG
/// pool (`0` dedicated `xasync: worker` OS threads), overflowing here only when
/// saturated or before pool installation. Down from `32` to `4` max workers, and
/// retires idle workers all the way down to `0` after [`IDLE_TIMEOUT`].
const MAX_WORKERS: usize = 4;
const MAX_XASYNC_BG_INFLIGHT: usize = 2;
const IDLE_TIMEOUT: Duration = Duration::from_secs(10);

static XASYNC_POOL_ACTIVE: AtomicUsize = AtomicUsize::new(0);
static XASYNC_BG_INFLIGHT: AtomicUsize = AtomicUsize::new(0);
static XASYNC_BG_DISPATCHED: AtomicU64 = AtomicU64::new(0);
static XASYNC_SHARED_TIMER_SCHEDULED: AtomicU64 = AtomicU64::new(0);

/// Returns `(active_overflow_workers, max_overflow_workers, unified_bg_dispatched)`.
pub fn pool_stats() -> (usize, usize, u64) {
    (
        XASYNC_POOL_ACTIVE.load(Ordering::Relaxed),
        MAX_WORKERS,
        XASYNC_BG_DISPATCHED.load(Ordering::Relaxed),
    )
}

/// Number of delayed `XTaskQueue` callbacks routed onto the shared timer wheel.
pub fn shared_timer_scheduled() -> u64 {
    XASYNC_SHARED_TIMER_SCHEDULED.load(Ordering::Relaxed)
}

pub type DelayHook = fn(&'static str, Duration, Box<dyn FnOnce() + Send + 'static>);
static SHARED_TIMER_HOOK: OnceLock<DelayHook> = OnceLock::new();

/// Routes delayed `XTaskQueue` callbacks onto the process-wide shared
/// `jobpool_timer::TimerWheel` (`1` timer OS thread total instead of spawning
/// `larp-xtaskqueue-timer`).
pub fn install_timer_hook(hook: DelayHook) {
    let _ = SHARED_TIMER_HOOK.set(hook);
}

struct BgInflightGuard;
impl Drop for BgInflightGuard {
    fn drop(&mut self) {
        XASYNC_BG_INFLIGHT.fetch_sub(1, Ordering::Release);
    }
}

fn try_claim_bg_slot() -> bool {
    if !larp_gpu::gpu_decomp::global_pool::is_installed() {
        return false;
    }
    let mut cur = XASYNC_BG_INFLIGHT.load(Ordering::Relaxed);
    while cur < MAX_XASYNC_BG_INFLIGHT {
        match XASYNC_BG_INFLIGHT.compare_exchange_weak(
            cur,
            cur + 1,
            Ordering::AcqRel,
            Ordering::Relaxed,
        ) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
    false
}

struct PoolState {
    queue: VecDeque<Task>,
    workers: usize,
    available: usize,
}

struct Pool {
    state: Mutex<PoolState>,
    ready: Condvar,
}

static POOL: Pool = Pool::new();

impl Pool {
    const fn new() -> Self {
        Self {
            state: Mutex::new(PoolState {
                queue: VecDeque::new(),
                workers: 0,
                available: 0,
            }),
            ready: Condvar::new(),
        }
    }

    fn spawn(&'static self) -> std::io::Result<()> {
        std::thread::Builder::new()
            .name("xasync: worker".into())
            .spawn(move || {
                larp_tracy::thread_name("xasync: worker");
                super::placement::title_thread();
                self.work()
            })
            .map(drop)
    }

    fn start_worker(state: &mut PoolState, spawn: impl FnOnce() -> std::io::Result<()>) {
        match spawn() {
            Ok(()) => {
                state.workers += 1;
                state.available += 1;
                XASYNC_POOL_ACTIVE.store(state.workers, Ordering::Release);
            }
            Err(err) => {
                static WARN: std::sync::Once = std::sync::Once::new();
                WARN.call_once(|| {
                    tracing::warn!("xasync: worker start failed ({err}), check available memory (said once)");
                });
            }
        }
    }

    fn worker_unwound(state: &mut PoolState, spawn: impl FnOnce() -> std::io::Result<()>) {
        state.workers = state.workers.saturating_sub(1);
        XASYNC_POOL_ACTIVE.store(state.workers, Ordering::Release);
        if state.available == 0 && !state.queue.is_empty() {
            Self::start_worker(state, spawn);
        }
    }

    fn submit_with(&self, task: Task, spawn: impl FnOnce() -> std::io::Result<()>) -> Result<(), Task> {
        let mut state = lock(&self.state);
        let can_grow = state.workers < MAX_WORKERS || state.available == 0;
        if state.queue.len() >= state.available && can_grow {
            Self::start_worker(&mut state, spawn);
            if state.workers == 0 {
                return Err(task);
            }
        }
        state.queue.push_back(task);
        drop(state);
        self.ready.notify_one();
        Ok(())
    }

    fn submit(&'static self, task: Task) -> Result<(), Task> {
        if try_claim_bg_slot() {
            // `try_claim_bg_slot` verified `global_pool::is_installed()`, which is backed
            // by a monotonic `OnceLock` so `submit_bg` cannot fail after returning true.
            let submitted = larp_gpu::gpu_decomp::global_pool::submit_bg(move || {
                let _guard = BgInflightGuard;
                task.run(false);
            });
            debug_assert!(submitted);
            if submitted {
                XASYNC_BG_DISPATCHED.fetch_add(1, Ordering::Relaxed);
            } else {
                XASYNC_BG_INFLIGHT.fetch_sub(1, Ordering::Release);
            }
            return Ok(());
        }
        self.submit_with(task, || self.spawn())
    }

    fn work(&'static self) {
        struct Busy(&'static Pool);
        impl Drop for Busy {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let mut state = lock(&self.0.state);
                    Pool::worker_unwound(&mut state, || self.0.spawn());
                }
            }
        }
        let mut state = lock(&self.state);
        loop {
            while state.queue.is_empty() {
                let (guard, timeout) = self
                    .ready
                    .wait_timeout(state, IDLE_TIMEOUT)
                    .unwrap_or_else(|e| e.into_inner());
                state = guard;
                if timeout.timed_out() && state.workers > 0 && state.queue.is_empty() {
                    state.workers -= 1;
                    state.available = state.available.saturating_sub(1);
                    XASYNC_POOL_ACTIVE.store(state.workers, Ordering::Release);
                    return;
                }
            }
            state.available = state.available.saturating_sub(1);
            let task = state.queue.pop_front().expect("queue checked non-empty");
            if state.available == 0 && !state.queue.is_empty() {
                Self::start_worker(&mut state, || self.spawn());
            }
            drop(state);
            let busy = Busy(self);
            task.run(false);
            drop(busy);
            state = lock(&self.state);
            state.available += 1;
        }
    }
}

type TimerKey = (Instant, u64);

struct TimerEntry {
    id: u64,
    port: u32,
    queue: Arc<Queue>,
}

/// Advances `now` by `delay`, clamping at the largest `Instant` representable
/// on the host clock instead of panicking on overflow (`02-larpcity #259`).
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

struct TimerState {
    deadlines: BTreeMap<TimerKey, (usize, TimerEntry)>,
    by_queue: BTreeMap<usize, BTreeSet<TimerKey>>,
    running: bool,
    #[cfg(test)]
    worker_thread_id: Option<std::thread::ThreadId>,
    #[cfg(test)]
    worker_spawns: usize,
    #[cfg(test)]
    shutdown: bool,
    #[cfg(test)]
    fail_once: bool,
}

impl TimerState {
    fn new() -> Self {
        Self {
            deadlines: BTreeMap::new(),
            by_queue: BTreeMap::new(),
            running: false,
            #[cfg(test)]
            worker_thread_id: None,
            #[cfg(test)]
            worker_spawns: 0,
            #[cfg(test)]
            shutdown: false,
            #[cfg(test)]
            fail_once: false,
        }
    }
}

/// Respawns the timer worker outside `state` if it unwinds or exits while
/// deadlines remain queued (`02-larpcity 48c22fed5 #259`).
struct WorkerExit(Arc<TimerWheel>);

impl Drop for WorkerExit {
    fn drop(&mut self) {
        let respawn = {
            let mut state = lock(&self.0.state);
            #[cfg(test)]
            let stopped = state.shutdown;
            #[cfg(not(test))]
            let stopped = false;
            if !stopped && !state.deadlines.is_empty() {
                state.running = true;
                true
            } else {
                state.running = false;
                false
            }
        };
        if !respawn {
            return;
        }
        if let Err(err) = self.0.spawn_worker() {
            lock(&self.0.state).running = false;
            tracing::error!("xasync: failed to respawn delay timer worker after unwind: {err}");
        }
    }
}

/// Shared timer wheel for delayed `XTaskQueue` callbacks (`08-victory-xmem 6aa2ae2`,
/// hardened by `02-larpcity 48c22fed5 #259`): keeps the timer thread strictly for
/// waiting on deadlines by offloading title-executing deliveries to [`POOL`] and
/// respawning on unwind if entries remain.
struct TimerWheel {
    state: Mutex<TimerState>,
    wake: Condvar,
}

static TIMERS: OnceLock<Arc<TimerWheel>> = OnceLock::new();
static NEXT_TIMER_SEQ: AtomicU64 = AtomicU64::new(0);
static NEXT_DELAYED_ID: AtomicU64 = AtomicU64::new(1);

impl TimerWheel {
    fn new() -> Arc<TimerWheel> {
        Arc::new(TimerWheel {
            state: Mutex::new(TimerState::new()),
            wake: Condvar::new(),
        })
    }

    fn get() -> &'static Arc<TimerWheel> {
        TIMERS.get_or_init(TimerWheel::new)
    }

    fn spawn_worker(self: &Arc<Self>) -> std::io::Result<()> {
        let worker = self.clone();
        std::thread::Builder::new()
            .name("larp-xtaskqueue-timer".into())
            .spawn(move || {
                larp_tracy::thread_name("xasync: timer wheel");
                super::placement::title_thread();
                worker.run();
            })
            .map(drop)
    }

    fn schedule(self: &Arc<Self>, queue: Arc<Queue>, port: u32, id: u64, delay_ms: u32) {
        if queue.terminated.load(Ordering::Acquire) {
            return;
        }
        if let Some(hook) = SHARED_TIMER_HOOK.get() {
            if queue.terminated.load(Ordering::SeqCst) {
                return;
            }
            let weak = Arc::downgrade(&queue);
            XASYNC_SHARED_TIMER_SCHEDULED.fetch_add(1, Ordering::Relaxed);
            hook(
                "xasync-delayed",
                Duration::from_millis(delay_ms.into()),
                Box::new(move || {
                    let Some(queue) = weak.upgrade() else {
                        return;
                    };
                    if queue.terminated.load(Ordering::Acquire) {
                        return;
                    }
                    TimerWheel::deliver_due(TimerEntry { id, port, queue });
                }),
            );
            return;
        }
        let owner = Arc::as_ptr(&queue) as usize;
        let due = deadline_after(Instant::now(), Duration::from_millis(delay_ms.into()));
        let key = (due, NEXT_TIMER_SEQ.fetch_add(1, Ordering::Relaxed));
        let entry = TimerEntry { id, port, queue };
        let (need_spawn, earlier) = {
            let mut state = lock(&self.state);
            if entry.queue.terminated.load(Ordering::SeqCst) {
                return;
            }
            let earlier = state
                .deadlines
                .first_key_value()
                .is_none_or(|(&(top_due, _), _)| due < top_due);
            state.deadlines.insert(key, (owner, entry));
            state.by_queue.entry(owner).or_default().insert(key);
            let need_spawn = if !state.running {
                state.running = true;
                true
            } else {
                false
            };
            (need_spawn, earlier)
        };
        if need_spawn && let Err(err) = self.spawn_worker() {
            lock(&self.state).running = false;
            tracing::error!("xasync: failed to spawn delay timer worker: {err}");
        } else if earlier {
            self.wake.notify_one();
        }
    }

    fn cancel_for(queue: &Arc<Queue>) {
        let Some(wheel) = TIMERS.get() else {
            return;
        };
        let owner = Arc::as_ptr(queue) as usize;
        let removed: Vec<TimerEntry> = {
            let mut state = lock(&wheel.state);
            let Some(keys) = state.by_queue.remove(&owner) else {
                return;
            };
            let removed = keys
                .into_iter()
                .filter_map(|key| state.deadlines.remove(&key).map(|(_, entry)| entry))
                .collect();
            wheel.wake.notify_one();
            removed
        };
        drop(removed);
    }

    fn deliver_due(entry: TimerEntry) {
        let mut delayed = lock(&entry.queue.delayed);
        let Some(mut task) = delayed.remove(&entry.id) else {
            return;
        };
        // Keep `term.outstanding` elevated across the handoff to the worker
        // pool / monitor invocation so `XTaskQueueTerminate(wait=true)` waits.
        let guard = WorkGuard::enter(&entry.queue);
        task.owner = Some(Arc::downgrade(&entry.queue));
        if entry.queue.delayed_runs_title_code(entry.port) {
            drop(delayed);
            let queue = entry.queue;
            let port = entry.port;
            task.in_flight = Some(guard);
            let offload = Task {
                context: 0,
                callback: Some(TaskCallback::Background(Box::new(move || {
                    if queue.terminated.load(Ordering::Acquire) {
                        task.run(true);
                    } else {
                        // Drop `in_flight` before queueing onto a manual port
                        // (no `Arc<Queue>` cycle) while keeping `outstanding`
                        // raised until `deliver` (and its monitors) returns.
                        let keep = task.in_flight.take();
                        let _ = queue.deliver(port, task);
                        drop(keep);
                    }
                }))),
                on_drop: 0,
                owner: None,
                in_flight: None,
            };
            if let Err(fallback) = POOL.submit(offload) {
                fallback.run(false);
            }
            return;
        }
        // Hold `delayed` across `submit_checked` (lock order `delayed` -> `port.tasks`)
        // so a delayed item cannot slip onto a shared port after termination drains it.
        let queue = Arc::clone(&entry.queue);
        let port = entry.port;
        let ended = || queue.terminated.load(Ordering::Acquire);
        if queue.ports[port as usize].mode != Mode::Manual {
            task.in_flight = Some(guard);
            let accepted = queue.ports[port as usize].submit_checked(task, ended);
            drop(delayed);
            if !accepted {
                return;
            }
        } else {
            let accepted = queue.ports[port as usize].submit_checked(task, ended);
            drop(delayed);
            drop(guard);
            if !accepted {
                return;
            }
        }
        let monitors = lock(&queue.monitors).clone();
        if !monitors.is_empty() {
            let offload = Task {
                context: 0,
                callback: Some(TaskCallback::Background(Box::new(move || {
                    queue.invoke_monitors(port, monitors);
                }))),
                on_drop: 0,
                owner: None,
                in_flight: None,
            };
            if let Err(fallback) = POOL.submit(offload) {
                fallback.run(false);
            }
        }
    }

    fn run(self: Arc<Self>) {
        let _exit = WorkerExit(self.clone());
        let mut state = lock(&self.state);
        #[cfg(test)]
        {
            state.worker_spawns += 1;
            state.worker_thread_id = Some(std::thread::current().id());
        }
        loop {
            #[cfg(test)]
            if state.shutdown {
                break;
            }
            let Some((&(due, _), _)) = state.deadlines.first_key_value() else {
                state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let now = Instant::now();
            if due > now {
                let wait = due.saturating_duration_since(now);
                state = self
                    .wake
                    .wait_timeout(state, wait)
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
                continue;
            }
            #[cfg(test)]
            if state.fail_once {
                state.fail_once = false;
                drop(state);
                panic!("synthetic timer worker unwind");
            }
            let mut ready = Vec::new();
            while state.deadlines.first_key_value().is_some_and(|(&(d, _), _)| d <= now) {
                if let Some((key, (owner, entry))) = state.deadlines.pop_first() {
                    if let Some(keys) = state.by_queue.get_mut(&owner) {
                        keys.remove(&key);
                        if keys.is_empty() {
                            state.by_queue.remove(&owner);
                        }
                    }
                    ready.push(entry);
                }
            }
            drop(state);
            for entry in ready {
                Self::deliver_due(entry);
            }
            state = lock(&self.state);
        }
    }
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<(u64, usize, usize)>>,
    terminated: AtomicBool,
    delayed: Mutex<BTreeMap<u64, Task>>,
    term: Mutex<TermState>,
    term_cv: Condvar,
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            terminated: AtomicBool::new(false),
            delayed: Mutex::new(BTreeMap::new()),
            term: Mutex::new(TermState::default()),
            term_cv: Condvar::new(),
        })
    }

    fn take_ready_termination_callbacks(
        self: &Arc<Self>,
        term: &mut TermState,
    ) -> Option<(Vec<TermCallback>, RunningCallbackGuard)> {
        if !term.terminated
            || term.outstanding != 0
            || term.running_callbacks != 0
            || term.pending_callbacks.is_empty()
        {
            return None;
        }
        let callbacks = std::mem::take(&mut term.pending_callbacks);
        term.running_callbacks += 1;
        Some((callbacks, RunningCallbackGuard(Arc::clone(self))))
    }

    fn spawn_termination_callbacks(callbacks: Vec<TermCallback>, guard: RunningCallbackGuard) {
        let run = move || {
            larp_tracy::thread_name("xasync: terminated callback");
            super::placement::title_thread();
            let _running = Running::enter(&guard.0);
            for cb in callbacks {
                cb.run();
            }
            drop(_running);
            drop(guard);
        };
        if let Err(error) = std::thread::Builder::new().name("xasync-term".into()).spawn(run) {
            tracing::warn!(%error, "xasync: termination callback thread refused by OS");
        }
    }

    fn dispatch_pending_termination_callbacks(self: &Arc<Self>) {
        let dispatch = {
            let mut term = lock(&self.term);
            self.take_ready_termination_callbacks(&mut term)
        };
        if let Some((callbacks, guard)) = dispatch {
            Self::spawn_termination_callbacks(callbacks, guard);
        }
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, mut task: Task) -> HRESULT {
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        task.owner = Some(Arc::downgrade(self));
        if delay_ms == 0 {
            if !self.deliver(port, task) {
                return E_ABORT;
            }
        } else {
            let id = NEXT_DELAYED_ID.fetch_add(1, Ordering::Relaxed);
            {
                let mut delayed = lock(&self.delayed);
                if self.terminated.load(Ordering::SeqCst) {
                    return E_ABORT;
                }
                delayed.insert(id, task);
            }
            TimerWheel::get().schedule(self.clone(), port, id, delay_ms);
        }
        S_OK
    }

    /// Whether delivering a due delayed item on `port` executes title code
    /// directly (`Immediate` port, registered monitors, or canceled delivery).
    fn delayed_runs_title_code(&self, port: u32) -> bool {
        self.terminated.load(Ordering::Acquire)
            || self.ports[port as usize].mode == Mode::Immediate
            || !lock(&self.monitors).is_empty()
    }

    fn invoke_monitors(self: &Arc<Self>, port: u32, monitors: Vec<(u64, usize, usize)>) {
        for (_, context, callback) in monitors {
            // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
            let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
            callback(context as *mut c_void, Arc::as_ptr(self), port);
        }
    }

    fn deliver(self: &Arc<Self>, port: u32, mut task: Task) -> bool {
        if self.ports[port as usize].mode != Mode::Manual && task.in_flight.is_none() {
            task.in_flight = Some(WorkGuard::enter(self));
        }
        if !self.ports[port as usize].submit_checked(task, || self.terminated.load(Ordering::Acquire)) {
            return false;
        }
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        self.invoke_monitors(port, monitors);
        true
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// A new reference to the queue behind `handle` (null: the process queue).
fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    // SAFETY: a handle we returned, which the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

pub fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(work), Port::new(completion)]);
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

/// A port handle points at the port, which its queue keeps alive.
pub fn XTaskQueueGetPort(handle: *const Queue, port: u32, out: *mut *const c_void) -> HRESULT {
    if handle.is_null() || port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::as_ptr(&queue.ports[port as usize]).cast()) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let port = |p: *const c_void| {
        // SAFETY: a port handle from `XTaskQueueGetPort`, whose queue is open.
        unsafe {
            Arc::increment_strong_count(p.cast::<Port>());
            Arc::from_raw(p.cast::<Port>())
        }
    };
    let queue = Queue::new([port(work), port(completion)]);
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    match queue(handle) {
        Some(queue) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(Arc::into_raw(queue)) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

pub fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: a handle we returned; this drops its reference.
        unsafe { Arc::decrement_strong_count(handle) };
    }
}

/// Runs one queued callback of a manual port; false if none came in time,
/// or none can come: the queue was terminated (which ends a wait under way,
/// as a dispatcher thread's loop expects).
pub fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let Some(queue) = queue(handle) else {
        return false;
    };
    let Some(port) = queue.ports.get(port as usize) else {
        return false;
    };
    if port.mode != Mode::Manual {
        return false;
    }
    match port.take(timeout_ms, || queue.terminated.load(Ordering::Acquire)) {
        Some(task) => {
            run_for_queue(&queue, task, false);
            true
        }
        None => false,
    }
}

pub fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (queue(handle), callback) {
        (Some(queue), Some(callback)) => queue.submit(port, delay_ms, Task::new(context, callback)),
        _ => E_INVALIDARG,
    }
}

/// Cancels what is still queued (callbacks see `canceled`), refuses new
/// work, waits for other outstanding tasks when `wait == true`, and invokes
/// `callback`. Uses a TLS `RUNNING` depth guard (`02-larpcity #433`) so a
/// task or termination callback terminating its own queue never self-deadlocks.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    let mut term_cb = callback.map(|cb| TermCallback {
        context: context as usize,
        callback: cb,
    });
    {
        let mut term = lock(&queue.term);
        term.terminated = true;
        queue.terminated.store(true, Ordering::SeqCst);
        if !wait && let Some(cb) = term_cb.take() {
            term.pending_callbacks.push(cb);
        }
        queue.term_cv.notify_all();
    }
    TimerWheel::cancel_for(&queue);
    let mut pending: Vec<Task> = std::mem::take(&mut *lock(&queue.delayed)).into_values().collect();
    // Shared-port cancel safety (`WL3-A1`): only cancel tasks owned by THIS queue
    // so terminating a composite queue never discards another queue's pending work.
    for port in &queue.ports {
        let mut tasks = lock(&port.tasks);
        let mut kept = VecDeque::with_capacity(tasks.len());
        while let Some(task) = tasks.pop_front() {
            let mine = task
                .owner
                .as_ref()
                .is_none_or(|w| std::ptr::eq(w.as_ptr(), Arc::as_ptr(&queue)));
            if mine {
                pending.push(task);
            } else {
                kept.push_back(task);
            }
        }
        *tasks = kept;
        port.ready.notify_all();
    }
    if !wait {
        if !pending.is_empty() {
            let q = Arc::clone(&queue);
            let spawned = std::thread::Builder::new()
                .name("xasync-cancel".into())
                .spawn(move || {
                    larp_tracy::thread_name("xasync: cancel pending");
                    super::placement::title_thread();
                    cancel_pending_for_queue(&q, pending);
                });
            if let Err(error) = spawned {
                tracing::warn!(%error, "xasync: cancel thread refused by OS; pending cancellations dropped");
            }
        }
        queue.dispatch_pending_termination_callbacks();
        return S_OK;
    }

    cancel_pending_for_queue(&queue, pending);
    queue.dispatch_pending_termination_callbacks();

    let own = Running::depth(&queue);
    if own > 0 {
        let mut term = lock(&queue.term);
        if term.outstanding == 0 {
            if let Some(cb) = term_cb {
                term.pending_callbacks.push(cb);
            }
            return S_OK;
        }
        term.held_by_waiters += own;
        queue.term_cv.notify_all();
        let mut term = queue
            .term_cv
            .wait_while(term, |t| t.outstanding > t.held_by_waiters)
            .unwrap_or_else(|e| e.into_inner());
        term.held_by_waiters = term.held_by_waiters.saturating_sub(own);
        if let Some(cb) = term_cb {
            term.pending_callbacks.push(cb);
        }
        return S_OK;
    }

    let sync_cb = {
        let term = lock(&queue.term);
        let mut term = queue
            .term_cv
            .wait_while(term, |t| t.outstanding != 0 || t.running_callbacks != 0)
            .unwrap_or_else(|e| e.into_inner());
        term_cb.map(|cb| {
            term.running_callbacks += 1;
            (cb, RunningCallbackGuard(Arc::clone(&queue)))
        })
    };
    if let Some((cb, guard)) = sync_cb {
        let _running = Running::enter(&guard.0);
        cb.run();
        drop(_running);
        drop(guard);
    }
    S_OK
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

pub fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    lock(&queue.monitors).push((id, context as usize, callback as usize));
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        lock(&queue.monitors).retain(|m| m.0 != token);
    }
}

/// A new handle to the process queue, if there is one.
pub fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let found = process_queue();
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(found.clone().map_or(std::ptr::null(), Arc::into_raw)) };
    }
    found.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let new = if handle.is_null() {
        None
    } else {
        queue(handle)
    };
    *lock(&PROCESS_QUEUE) = Some(new);
}

/// An async block: what the title fills in, then the system area.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// Ours: [unused, status, result size, unused].
    pub internal: [usize; 4],
}

#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

/// Host work bypasses the title's ports (`01-vodka`). Returns the task intact
/// on thread-pool refusal so callers can choose a safe point for inline delivery.
pub(super) fn background(work: Background) -> Result<(), Background> {
    let task = Task {
        context: 0,
        callback: Some(TaskCallback::Background(work)),
        on_drop: 0,
        owner: None,
        in_flight: None,
    };
    POOL.submit(task).map_err(|mut rejected| match rejected.callback.take() {
        Some(TaskCallback::Background(work)) => work,
        _ => unreachable!("submitted host work"),
    })
}

/// How long an `XAsyncGetStatus(wait=true)` wait may last before warning once.
const WAIT_NOTE_AFTER: Duration = Duration::from_secs(10);

#[derive(Default)]
struct CallState {
    /// Cached result once completed so waiters never re-read a freed `AsyncBlock`.
    done: Option<HRESULT>,
    retiring: bool,
    cancel_sent: bool,
    /// True once the completion routine has returned, been discarded with its queue, or there is none.
    routine_over: bool,
    /// Thread currently executing the completion routine (allows re-entrant `XAsyncGetStatus`).
    routine_on: Option<ThreadId>,
}

/// Completion routine tracked until the last reference drops (after returning or
/// being discarded with a closed manual queue), keeping `XAsyncGetStatus(_, true)`
/// waiters blocked until the routine can no longer touch the caller's `AsyncBlock`.
struct Routine {
    call: Arc<Call>,
    routine: CompletionRoutine,
}

impl Routine {
    fn run(&self) {
        struct ClearOn<'a>(&'a Call);
        impl Drop for ClearOn<'_> {
            fn drop(&mut self) {
                lock(&self.0.state).routine_on = None;
            }
        }
        lock(&self.call.state).routine_on = Some(std::thread::current().id());
        let _clear = ClearOn(&self.call);
        (self.routine)(self.call.block as *mut AsyncBlock);
    }

    fn task(self: &Arc<Self>) -> Task {
        extern "system" fn run(context: *mut c_void, _canceled: bool) {
            // SAFETY: reference from `Arc::into_raw` below; `Task::run_raw` clears
            // `on_drop` before calling `run`, so it is reclaimed exactly once.
            let routine = unsafe { Arc::from_raw(context.cast_const().cast::<Routine>()) };
            routine.run();
        }
        extern "system" fn discard(context: *mut c_void) {
            // SAFETY: as in `run`, for a task discarded without running.
            drop(unsafe { Arc::from_raw(context.cast_const().cast::<Routine>()) });
        }
        Task::owning(
            Arc::into_raw(Arc::clone(self)).cast_mut().cast(),
            run,
            discard,
        )
    }
}

impl Drop for Routine {
    fn drop(&mut self) {
        lock(&self.call.state).routine_over = true;
        self.call.finished.notify_all();
    }
}

/// Stable heap copy of the title's `AsyncBlock` passed to providers (`WL3-A1`,
/// `113-build-z3r0 cd307a8` concept). Freed only when the last `Arc<Call>`
/// drops so late workers never touch a freed or reused title block.
struct OwnBlock(*mut AsyncBlock);

// SAFETY: header fields are immutable after copy at `XAsyncBegin`; `internal`
// status/size words are accessed via `AtomicUsize` just like the title block.
unsafe impl Send for OwnBlock {}
unsafe impl Sync for OwnBlock {}

impl OwnBlock {
    fn copy_from(title_block: *mut AsyncBlock) -> Self {
        let (queue, context, callback) = if title_block.is_null() {
            (std::ptr::null(), std::ptr::null_mut(), None)
        } else {
            // SAFETY: caller validated `title_block` is live at registration.
            unsafe {
                (
                    (*title_block).queue,
                    (*title_block).context,
                    (*title_block).callback,
                )
            }
        };
        let copy = Box::new(AsyncBlock {
            queue,
            context,
            callback,
            internal: [0, E_PENDING as u32 as usize, 0, 0],
        });
        Self(Box::into_raw(copy))
    }

    #[inline]
    fn as_ptr(&self) -> *mut AsyncBlock {
        self.0
    }
}

/// Bounded FIFO quarantine of retired `OwnBlock` allocations (`256 × 56 B ≈ 14 KiB`).
/// Prevents immediate heap-allocator ABA address reuse right after `XAsyncCancel` /
/// retirement so a late worker calling `XAsyncComplete(old_own_addr)` can never
/// collide with a newly started call's `OwnBlock` address in `OWN_CALLS`.
const RETIRED_OWN_BLOCK_CAP: usize = 256;
static RETIRED_OWN_BLOCKS: Mutex<VecDeque<usize>> = Mutex::new(VecDeque::new());

impl Drop for OwnBlock {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let addr = self.0 as usize;
            lock(&OWN_CALLS).remove(&addr);
            let evicted = {
                let mut q = lock(&RETIRED_OWN_BLOCKS);
                q.push_back(addr);
                if q.len() > RETIRED_OWN_BLOCK_CAP {
                    q.pop_front()
                } else {
                    None
                }
            };
            if let Some(old) = evicted {
                // SAFETY: allocated via `Box::into_raw` in `OwnBlock::copy_from`
                // and removed from `OWN_CALLS` before entering quarantine.
                drop(unsafe { Box::from_raw(old as *mut AsyncBlock) });
            }
        }
    }
}

#[derive(Default)]
struct DrainState {
    in_flight: u32,
    deferred_cleanup: Option<usize>,
    cleanup_started: bool,
    cleanup_finished: bool,
}

thread_local! {
    static ACTIVE_PROVIDER_CALLS: std::cell::RefCell<Vec<usize>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// One call in flight, until its result is taken or it fails.
struct Call {
    provider: Provider,
    context: usize,
    identity: usize,
    /// The title's block address, for matching `CALLS`.
    block: usize,
    /// Per-call heap copy handed to the provider (`WL3-A1`).
    own_block: OwnBlock,
    /// Captured at registration for host status-only calls (`pending_status`)
    /// so completion delivery stays valid even if the title closes its queue
    /// handle before disk work finishes.
    host_completion: Mutex<Option<(Arc<Queue>, Option<CompletionRoutine>)>>,
    state: Mutex<CallState>,
    finished: Condvar,
    /// In-flight non-`OP_CLEANUP` provider invocation count (`W18A-7 #8`).
    provider_in_flight: std::sync::atomic::AtomicU32,
    drain: Mutex<DrainState>,
    provider_idle: Condvar,
}

struct ProviderInFlightGuard<'a>(&'a Call);

impl Drop for ProviderInFlightGuard<'_> {
    fn drop(&mut self) {
        let self_addr = self.0 as *const Call as usize;
        let still_reentrant = ACTIVE_PROVIDER_CALLS.with(|s| {
            let mut v = s.borrow_mut();
            if let Some(pos) = v.iter().rposition(|&a| a == self_addr) {
                v.remove(pos);
            }
            v.contains(&self_addr)
        });
        let run_cleanup = {
            let mut d = lock(&self.0.drain);
            d.in_flight = d.in_flight.saturating_sub(1);
            self.0
                .provider_in_flight
                .store(d.in_flight, Ordering::Release);
            if d.in_flight == 0 {
                self.0.provider_idle.notify_all();
                if !still_reentrant && !d.cleanup_started {
                    d.deferred_cleanup.take().map(|addr| {
                        d.cleanup_started = true;
                        addr
                    })
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(block_addr) = run_cleanup {
            let _ = block_addr;
            self.0.run_cleanup_unchecked(self.0.own_block_ptr());
        }
    }
}

impl Call {
    fn new(
        provider: Provider,
        context: usize,
        identity: usize,
        block: *mut AsyncBlock,
        host_completion: Option<(Arc<Queue>, Option<CompletionRoutine>)>,
    ) -> Arc<Call> {
        let own_block = OwnBlock::copy_from(block);
        let own_addr = own_block.as_ptr() as usize;
        let call = Arc::new(Call {
            provider,
            context,
            identity,
            block: block as usize,
            own_block,
            host_completion: Mutex::new(host_completion),
            state: Mutex::default(),
            finished: Condvar::new(),
            provider_in_flight: std::sync::atomic::AtomicU32::new(0),
            drain: Mutex::default(),
            provider_idle: Condvar::new(),
        });
        lock(&OWN_CALLS).insert(own_addr, Arc::downgrade(&call));
        call
    }

    #[inline]
    fn own_block_ptr(&self) -> *mut AsyncBlock {
        self.own_block.as_ptr()
    }

    fn enter_provider(&self) -> ProviderInFlightGuard<'_> {
        let mut d = lock(&self.drain);
        d.in_flight = d.in_flight.checked_add(1).expect("provider_in_flight overflow");
        self.provider_in_flight
            .store(d.in_flight, Ordering::Release);
        drop(d);
        let self_addr = self as *const Call as usize;
        ACTIVE_PROVIDER_CALLS.with(|s| s.borrow_mut().push(self_addr));
        ProviderInFlightGuard(self)
    }

    fn provider(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        debug_assert_ne!(op, OP_CLEANUP, "use Call::cleanup for OP_CLEANUP");
        let _guard = self.enter_provider();
        let data = ProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }

    fn run_cleanup_unchecked(&self, block: *mut AsyncBlock) {
        struct Done<'a>(&'a Call);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                let mut d = lock(&self.0.drain);
                d.cleanup_finished = true;
                self.0.provider_idle.notify_all();
            }
        }
        let _done = Done(self);
        let data = ProviderData {
            block,
            buffer_size: 0,
            buffer: std::ptr::null_mut(),
            context: self.context as *mut c_void,
        };
        (self.provider)(OP_CLEANUP, &data);
    }

    /// Drains all concurrent in-flight non-`OP_CLEANUP` provider invocations
    /// before invoking `OP_CLEANUP` exactly once (`W18A-7 #8`). If called
    /// reentrantly on a thread currently inside `self.provider`, defers cleanup
    /// until the last in-flight guard exits so completion never self-deadlocks.
    fn cleanup(&self, block: *mut AsyncBlock) {
        let self_addr = self as *const Call as usize;
        let on_current_thread = ACTIVE_PROVIDER_CALLS.with(|s| s.borrow().contains(&self_addr));
        let should_run = {
            let mut d = lock(&self.drain);
            if d.cleanup_finished {
                return;
            }
            if on_current_thread {
                if !d.cleanup_started && d.deferred_cleanup.is_none() {
                    d.deferred_cleanup = Some(block as usize);
                }
                return;
            }
            while d.in_flight > 0 || (d.cleanup_started && !d.cleanup_finished) {
                d = self
                    .provider_idle
                    .wait(d)
                    .unwrap_or_else(|e| e.into_inner());
            }
            if d.cleanup_finished {
                return;
            }
            d.cleanup_started = true;
            true
        };
        if should_run {
            self.run_cleanup_unchecked(block);
        }
    }
}

/// Calls by title block address.
static CALLS: LazyLock<Mutex<HashMap<usize, Arc<Call>>>> = LazyLock::new(Default::default);
/// Calls by per-call copied provider `AsyncBlock` address (`WL3-A1`, weak so calls drop cleanly).
static OWN_CALLS: LazyLock<Mutex<HashMap<usize, std::sync::Weak<Call>>>> = LazyLock::new(Default::default);

fn call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    let addr = block as usize;
    if let Some(c) = lock(&CALLS).get(&addr).cloned() {
        return Some(c);
    }
    lock(&OWN_CALLS).get(&addr).and_then(std::sync::Weak::upgrade)
}

/// The block's status and result-size words.
fn words(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: the title's block outlives the call; its system area is ours.
    unsafe {
        let internal = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*internal.add(1), &*internal.add(2))
    }
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    words(block).0.load(Ordering::Acquire) as u32 as i32
}

/// Whether the block's system area is all zero, as in a freshly initialized
/// `AsyncBlock`. A completed call still awaiting `XAsyncGetResult` keeps a
/// non-zero result size in `internal[2]` (`#6493`).
fn zeroed(block: *mut AsyncBlock) -> bool {
    // SAFETY: `block` is a valid non-null `AsyncBlock`; `internal` is 4 `usize`-aligned words.
    unsafe {
        let internal = std::ptr::addr_of!((*block).internal).cast::<AtomicUsize>();
        // Acquire pairs with Release stores on the status/size words.
        (0..4).all(|i| (*internal.add(i)).load(Ordering::Acquire) == 0)
    }
}

fn retiring(calls: &HashMap<usize, Arc<Call>>, block: *mut AsyncBlock) -> bool {
    calls
        .get(&(block as usize))
        .is_some_and(|c| lock(&c.state).retiring)
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() {
        return E_INVALIDARG;
    }
    let call = Call::new(
        provider,
        context as usize,
        identity as usize,
        block,
        None,
    );
    let file = |calls: &mut HashMap<usize, Arc<Call>>| {
        let (status, size) = words(block);
        status.store(E_PENDING as u32 as usize, Ordering::Release);
        size.store(0, Ordering::Release);
        calls.insert(block as usize, call.clone());
    };
    let left_behind = {
        let mut calls = lock(&CALLS);
        match calls.get(&(block as usize)) {
            None => {
                file(&mut calls);
                None
            }
            // A completed call left behind with an unfetched result is kept
            // reserved in `CALLS` (`retiring = true`, lock order `CALLS` ->
            // `call.state`) until `OP_CLEANUP` returns outside `CALLS` (`#6493`).
            Some(prev) => {
                let mut state = lock(&prev.state);
                if !(state.done.is_some() && !state.retiring && zeroed(block)) {
                    return E_INVALIDARG;
                }
                state.retiring = true;
                Some(Arc::clone(prev))
            }
        }
    };
    if let Some(prev) = left_behind {
        prev.cleanup(prev.own_block_ptr());
        let mut calls = lock(&CALLS);
        file(&mut calls);
    }
    // A failed begin fails the call, so the completion routine still runs.
    let hr = call.provider(OP_BEGIN, call.own_block_ptr(), 0, std::ptr::null_mut());
    if hr < 0 {
        complete_call(call, hr, 0);
    }
    S_OK
}

/// Captures the exact call at registration for a status-only host operation
/// (`01-vodka`, used by async `xgamesave`). Publishes against this call before
/// returning any reentrant completion delivery work; a late finish after
/// cancellation does nothing even if the title reuses `block`.
pub(super) fn pending_status(
    block: *mut AsyncBlock,
    identity: *const c_void,
) -> Result<impl FnOnce(HRESULT) -> Option<Background> + Send + 'static, HRESULT> {
    extern "system" fn noop(_: u32, _: *const ProviderData) -> HRESULT {
        S_OK
    }
    if block.is_null() {
        return Err(E_INVALIDARG);
    }
    let mut calls = lock(&CALLS);
    if calls.contains_key(&(block as usize)) {
        return Err(E_INVALIDARG);
    }
    // SAFETY: the title supplies a live block and queue handle at entry.
    let (handle, routine) = unsafe { ((*block).queue, (*block).callback) };
    let Some(q) = queue(handle) else {
        return Err(E_INVALIDARG);
    };
    if q.terminated.load(Ordering::Acquire) {
        return Err(E_ABORT);
    }
    let call = Call::new(noop, 0, identity as usize, block, Some((q, routine)));
    let (status, size) = words(block);
    size.store(0, Ordering::Release);
    status.store(E_PENDING as u32 as usize, Ordering::Release);
    calls.insert(block as usize, call.clone());
    drop(calls);
    Ok(move |hr| -> Option<Background> {
        let completion = publish_call(call, hr, 0)?;
        completion.routine.as_ref()?;
        Some(Box::new(move || completion.deliver()))
    })
}

/// Queues the provider's `DoWork` on the block's work port, for the call
/// on the block now. The work holds that call, not the block: a call that
/// ends first (canceled, or completed from elsewhere) leaves its work
/// queued, and a new call on the same block must not get its `DoWork` run
/// or be completed by it (a canceled queue's work completes with
/// `E_ABORT`; `02-larpcity #4913`).
pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    extern "system" fn work(context: *mut c_void, canceled: bool) {
        // SAFETY: a reference from `Arc::into_raw` below, taken back once:
        // a task runs at most once.
        let scheduled = unsafe { Arc::from_raw(context.cast_const().cast::<Call>()) };
        let title_block = scheduled.block as *mut AsyncBlock;
        let current = lock(&CALLS)
            .get(&(title_block as usize))
            .is_some_and(|c| Arc::ptr_eq(c, &scheduled));
        if !current || lock(&scheduled.state).done.is_some() {
            return;
        }
        let hr = if canceled {
            E_ABORT
        } else {
            scheduled.provider(OP_DO_WORK, scheduled.own_block_ptr(), 0, std::ptr::null_mut())
        };
        if hr != E_PENDING {
            complete_call(scheduled, hr, 0);
        }
    }
    extern "system" fn drop_call(context: *mut c_void) {
        // SAFETY: a reference from `Arc::into_raw` below, taken back once
        // when the task is discarded without running.
        drop(unsafe { Arc::from_raw(context.cast_const().cast::<Call>()) });
    }
    if block.is_null() {
        return E_INVALIDARG;
    }
    let Some(call) = call(block) else {
        return E_INVALIDARG;
    };
    if lock(&call.state).retiring {
        return E_INVALIDARG;
    }
    // SAFETY: a block in flight is valid.
    let handle = unsafe { (*block).queue };
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    let context = Arc::into_raw(call);
    // The reference is the task's now: `work` takes it back when the task
    // runs, `drop_call` when the task is discarded without running
    // (refused by the queue, or left in a manual port a closed queue drops).
    queue.submit(
        WORK,
        delay_ms,
        Task::owning(context.cast_mut().cast(), work, drop_call),
    )
}

/// Records the result (the first one wins) and queues the completion routine
/// on the block's completion port. Waiters wake once the routine has returned
/// (or is discarded with its queue).
pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    let Some(call) = call(block) else { return };
    complete_call(call, result, required_size);
}

struct Completion {
    queue: Option<Arc<Queue>>,
    routine: Option<Arc<Routine>>,
}

impl Completion {
    fn deliver(self) {
        if let Some(routine) = self.routine {
            // Keep our local `Arc<Routine>` alive across `submit` so a refused
            // task's `discard` callback cannot unblock waiters before `routine.run()`.
            let queued = self
                .queue
                .is_some_and(|queue| queue.submit(COMPLETION, 0, routine.task()) == S_OK);
            if !queued {
                routine.run();
            }
        }
    }
}

fn complete_call(call: Arc<Call>, result: HRESULT, required_size: usize) {
    if let Some(completion) = publish_call(call, result, required_size) {
        completion.deliver();
    }
}

fn publish_call(
    call: Arc<Call>,
    result: HRESULT,
    required_size: usize,
) -> Option<Completion> {
    if result == E_PENDING {
        return None;
    }
    let mut state = lock(&call.state);
    if state.done.is_some() {
        return None;
    }
    let own = call.own_block_ptr();
    let (own_status, own_size) = words(own);
    own_size.store(required_size, Ordering::Release);
    own_status.store(result as u32 as usize, Ordering::Release);

    let (completion_queue, routine) = match lock(&call.host_completion).take() {
        Some((q, routine)) => (Some(q), routine),
        // SAFETY: `own` is owned by `call` and stays valid for its lifetime.
        None => unsafe {
            let routine = (*own).callback;
            let q = routine.and_then(|_| queue((*own).queue));
            (q, routine)
        },
    };
    let title_block = call.block as *mut AsyncBlock;
    // Update and detach `title_block` ONLY if it still belongs to this exact `call`
    // (`WL3-A1`), so a late worker can never overwrite a reused block's next call.
    let removed = {
        let mut calls = lock(&CALLS);
        let is_current = calls
            .get(&(title_block as usize))
            .is_some_and(|current| Arc::ptr_eq(current, &call));
        if is_current {
            let (status, size) = words(title_block);
            size.store(required_size, Ordering::Release);
            status.store(result as u32 as usize, Ordering::Release);
            if result < 0 || required_size == 0 {
                calls.remove(&(title_block as usize))
            } else {
                None
            }
        } else {
            None
        }
    };
    let routine_arc = routine.map(|routine| {
        Arc::new(Routine {
            call: Arc::clone(&call),
            routine,
        })
    });
    state.done = Some(result);
    if routine_arc.is_none() {
        state.routine_over = true;
        call.finished.notify_all();
    }
    drop(state);
    if let Some(removed) = removed {
        removed.cleanup(removed.own_block_ptr());
    }
    Some(Completion {
        queue: completion_queue,
        routine: routine_arc,
    })
}

/// The call's status. With `wait`, a call still filed is waited for until its
/// completion routine has returned (or is discarded with its queue), preventing
/// callers from freeing `AsyncBlock` underneath an active routine (`W37-S02`).
/// Re-entrant waits from inside the routine itself return immediately, and the
/// cached result is returned without re-reading `block`. Warns once past 10 s.
pub fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    let call = {
        let calls = lock(&CALLS);
        let call = calls.get(&(block as usize)).cloned();
        if call.as_ref().is_some_and(|c| lock(&c.state).retiring) {
            return E_ILLEGAL_METHOD_CALL;
        }
        if !wait {
            return status(block);
        }
        call
    };
    let Some(call) = call else {
        return status(block);
    };
    let me = std::thread::current().id();
    let waiting = |s: &mut CallState| !(s.routine_over || (s.done.is_some() && s.routine_on == Some(me)));
    let (mut state, late) = call
        .finished
        .wait_timeout_while(lock(&call.state), WAIT_NOTE_AFTER, waiting)
        .unwrap_or_else(|e| e.into_inner());
    if late.timed_out() {
        static SAID: std::sync::Once = std::sync::Once::new();
        let ended = state.done.is_some();
        SAID.call_once(|| {
            tracing::warn!(
                "xasync: a wait for a call lasts longer than {} s: {} (said once)",
                WAIT_NOTE_AFTER.as_secs(),
                if ended {
                    "its completion routine has not returned"
                } else {
                    "the call has not ended"
                },
            );
        });
        state = call
            .finished
            .wait_while(state, waiting)
            .unwrap_or_else(|e| e.into_inner());
    }
    state.done.expect("finished async call has a result")
}

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let calls = lock(&CALLS);
    if retiring(&calls, block) {
        return E_ILLEGAL_METHOD_CALL;
    }
    let hr = status(block);
    // Any nonnegative completion carries a result, not just S_OK: S_FALSE
    // is a success code too and a provider may return data with it.
    if hr >= 0 {
        // SAFETY: checked non-null.
        unsafe { out.write(words(block).1.load(Ordering::Acquire)) };
    }
    hr
}

/// Asks the provider to cancel; the call fails with `E_ABORT` unless the
/// provider completed it first.
pub fn XAsyncCancel(block: *mut AsyncBlock) {
    if let Some(call) = call(block) {
        let should_cancel = {
            let mut state = lock(&call.state);
            if state.retiring || state.done.is_some() || state.cancel_sent {
                false
            } else {
                state.cancel_sent = true;
                true
            }
        };
        if should_cancel {
            call.provider(OP_CANCEL, call.own_block_ptr(), 0, std::ptr::null_mut());
            complete_call(call, E_ABORT, 0);
        }
    }
}

/// Has the provider write the result into `buffer`, then ends the call.
pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    // Check `retiring` under `CALLS` before the `hr < 0 || size == 0` early
    // return so a zeroed abandoned block mid-cleanup cannot report premature
    // `S_OK` / `used = 0`, and validate/remove atomically (`#6493`).
    let (call, size) = {
        let mut calls = lock(&CALLS);
        if retiring(&calls, block) {
            return E_ILLEGAL_METHOD_CALL;
        }
        let hr = status(block);
        let size = words(block).1.load(Ordering::Acquire);
        if hr < 0 || size == 0 {
            if hr >= 0 && !used.is_null() {
                // SAFETY: checked non-null.
                unsafe { used.write(0) };
            }
            return hr;
        }
        let Some(call) = calls.get(&(block as usize)) else {
            return E_ILLEGAL_METHOD_CALL;
        };
        if call.identity != identity as usize {
            return E_INVALIDARG;
        }
        if buffer_size < size || buffer.is_null() {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        (calls.remove(&(block as usize)).expect("checked present"), size)
    };
    let hr = call.provider(OP_GET_RESULT, call.own_block_ptr(), buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    call.cleanup(call.own_block_ptr());
    hr
}

/// Starts a call on `block` that is already over: it completes with `hr`
/// and no result data, through the block's completion port as usual.
pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

/// Like [`finished`], with the bytes `XAsyncGetResult` hands out for
/// `identity` (an error has none).
pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type Data = Result<Vec<u8>, HRESULT>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed result until cleanup frees it.
        let data = unsafe { &*data };
        let result = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(result) }),
            OP_BEGIN => {
                // SAFETY: as above. Copied out: completing may clean up.
                let (hr, len) = match unsafe { &*result } {
                    Ok(bytes) => (S_OK, bytes.len()),
                    Err(hr) => (*hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                if let Ok(bytes) = &*result {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // Refused before the call existed, so no cleanup will come.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Like [`finished_with`], but the result comes from `work`, run on a
/// thread of ours; the call stays pending until it returns (a dialog, say).
/// If `XAsyncCancel` arrives first, `cancel` runs once on the cancelling
/// thread so blocking work can close promptly (`02-larpcity 102514e1a`, `#1051`).
pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
    cancel: impl FnOnce() + Send + 'static,
) -> HRESULT {
    type WorkFn = Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>;
    type CancelFn = Box<dyn FnOnce() + Send>;
    struct PendingData {
        inner: Mutex<(Option<WorkFn>, Option<CancelFn>, Vec<u8>)>,
        cleaned: AtomicBool,
    }
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context holds an
        // owned `Arc<PendingData>` reference until `OP_CLEANUP` consumes it once.
        let data = unsafe { &*data };
        let state = data.context.cast::<PendingData>();
        match op {
            OP_CANCEL => {
                let cancel = {
                    // SAFETY: `OP_CLEANUP` has not run yet.
                    let pending = unsafe { &*state };
                    pending
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .1
                        .take()
                };
                if let Some(cancel) = cancel {
                    cancel();
                }
            }
            OP_CLEANUP => {
                // SAFETY: owned `Arc` reference from `pending_with`.
                let arc = unsafe { Arc::from_raw(state) };
                if arc.cleaned.swap(true, Ordering::AcqRel) {
                    // Defensive against duplicate cleanup; restore refcount leak-free? Never hit under runtime.
                    std::mem::forget(arc);
                }
            }
            OP_BEGIN => {
                // SAFETY: `OP_CLEANUP` cannot run before `OP_BEGIN` returns.
                let (work, worker_state) = unsafe {
                    Arc::increment_strong_count(state);
                    let worker_state = Arc::from_raw(state);
                    let work = worker_state
                        .inner
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                        .take();
                    (work, worker_state)
                };
                let block = data.block as usize;
                let spawned = std::thread::Builder::new()
                    .name("xasync-work".into())
                    .spawn(move || {
                        larp_tracy::thread_name("xasync: asynchronous work");
                        // (Its completion can run the title's callback on this thread.)
                        super::placement::title_thread();
                        let result = work.map_or(Err(E_ABORT), |work| work());
                        let (hr, len) = match &result {
                            Ok(bytes) => (S_OK, bytes.len()),
                            Err(hr) => (*hr, 0),
                        };
                        if let Ok(bytes) = result {
                            worker_state
                                .inner
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .2 = bytes;
                        }
                        // Keep `worker_state` alive across `XAsyncComplete` so `context` stays valid.
                        XAsyncComplete(block as *mut AsyncBlock, hr, len);
                        drop(worker_state);
                    });
                if let Err(error) = spawned {
                    tracing::warn!(%error, "xasync: async work thread refused by OS; failing block with E_OUTOFMEMORY");
                    XAsyncComplete(block as *mut AsyncBlock, windows_sys::Win32::Foundation::E_OUTOFMEMORY, 0);
                }
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let inner = (*state).inner.lock().unwrap_or_else(|e| e.into_inner());
                data.buffer
                    .cast::<u8>()
                    .copy_from(inner.2.as_ptr(), inner.2.len());
            },
            _ => {}
        }
        S_OK
    }
    let state = Arc::new(PendingData {
        inner: Mutex::new((Some(Box::new(work)), Some(Box::new(cancel)), Vec::new())),
        cleaned: AtomicBool::new(false),
    });
    let context = Arc::into_raw(state);
    let hr = XAsyncBegin(block, context.cast_mut().cast(), identity, std::ptr::null(), Some(provider));
    if hr < 0 {
        // SAFETY: refused before the call existed; still ours.
        drop(unsafe { Arc::from_raw(context) });
    }
    hr
}

/// The result of a call begun with [`finished_with`] for `identity`, as a
/// `T` written through `out`.
pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

/// The bytes of a value, for [`finished_with`].
pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a `Copy` value is plain data; padding bytes are never read.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

type Work = extern "system" fn(*mut AsyncBlock) -> HRESULT;

/// Runs `work` on the block's work port as an async call of its own; its
/// return value is the call's result.
pub fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                work(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work as *mut c_void,
        identity,
        std::ptr::null(),
        Some(provider),
    )
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.

pub static OBJECT: Object = Object::new("task queue", &VTABLE);

/// Its interface id is the provider's.
pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;
extern "system" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "system" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "system" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "system" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "system" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "system" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "system" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "system" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "system" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "system" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "system" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "system" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "system" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "system" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "system" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "system" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "system" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "system" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "system" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "system" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "system" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
/// The runtime's debug check that the caller is not a time-critical thread,
/// which every runtime call in a title makes first.
extern "system" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release: the object is static
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),        // 0xa0 register a wait handle
    missing::<21> as *const (),        // 0xa8 unregister it
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8 thread time-sensitivity
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
    use super::*;

    fn manual_queue() -> *const Queue {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        assert!(!q.is_null());
        q
    }

    #[test]
    fn work_queued_by_a_canceled_call_is_not_run_for_the_next_call_on_its_block() {
        use std::sync::atomic::AtomicU32;
        static FIRST_WORK: AtomicU32 = AtomicU32::new(0);
        static SECOND_WORK: AtomicU32 = AtomicU32::new(0);
        extern "system" fn first(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    FIRST_WORK.fetch_add(1, Ordering::SeqCst);
                    S_OK
                }
                _ => S_OK,
            }
        }
        extern "system" fn second(op: u32, _: *const ProviderData) -> HRESULT {
            if op == OP_DO_WORK {
                SECOND_WORK.fetch_add(1, Ordering::SeqCst);
            }
            S_OK
        }

        for terminate in [false, true] {
            FIRST_WORK.store(0, Ordering::SeqCst);
            SECOND_WORK.store(0, Ordering::SeqCst);
            let q = manual_queue();
            let block = Box::into_raw(Box::new(AsyncBlock {
                queue: q,
                context: std::ptr::null_mut(),
                callback: None,
                internal: [0; 4],
            }));
            assert_eq!(
                XAsyncBegin(
                    block,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    Some(first)
                ),
                S_OK
            );
            XAsyncCancel(block);
            assert_eq!(XAsyncGetStatus(block, false), E_ABORT);

            // The block is reused while the canceled call's work is queued.
            assert_eq!(
                XAsyncBegin(
                    block,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    Some(second)
                ),
                S_OK
            );
            if terminate {
                assert_eq!(
                    XTaskQueueTerminate(q, true, std::ptr::null_mut(), None),
                    S_OK
                );
            } else {
                assert!(
                    XTaskQueueDispatch(q, WORK, 0),
                    "the stale work is dispatched"
                );
            }
            assert_eq!(
                FIRST_WORK.load(Ordering::SeqCst),
                0,
                "terminate={terminate}"
            );
            assert_eq!(
                SECOND_WORK.load(Ordering::SeqCst),
                0,
                "terminate={terminate}"
            );
            assert_eq!(
                XAsyncGetStatus(block, false),
                E_PENDING,
                "terminate={terminate}"
            );

            XAsyncComplete(block, S_OK, 0);
            assert_eq!(XAsyncGetStatus(block, false), S_OK);
            XTaskQueueCloseHandle(q);
            // SAFETY: from `Box::into_raw` above; nothing refers to the block now.
            drop(unsafe { Box::from_raw(block) });
        }
    }

    #[test]
    fn scheduled_work_runs_once_for_its_own_call_and_a_refused_schedule_is_not_run() {
        use std::sync::atomic::AtomicU32;
        static WORK_RUNS: AtomicU32 = AtomicU32::new(0);
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    WORK_RUNS.fetch_add(1, Ordering::SeqCst);
                    XAsyncComplete(data.block, S_OK, 0);
                    S_OK
                }
                _ => S_OK,
            }
        }
        let q = manual_queue();
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(WORK_RUNS.load(Ordering::SeqCst), 1);
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);

        // A schedule on a terminated queue is refused, and its call fails.
        assert_eq!(
            XTaskQueueTerminate(q, true, std::ptr::null_mut(), None),
            S_OK
        );
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        assert_eq!(WORK_RUNS.load(Ordering::SeqCst), 1);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn scheduled_work_discarded_with_its_queue_does_not_leak_its_call() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncSchedule(data.block, 0),
                _ => S_OK,
            }
        }
        let q = manual_queue();
        let block = Box::into_raw(Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }));
        assert_eq!(
            XAsyncBegin(
                block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        let weak = Arc::downgrade(&call(block).expect("the call is on the block"));
        XAsyncCancel(block);
        assert_eq!(XAsyncGetStatus(block, false), E_ABORT);
        assert!(weak.upgrade().is_some(), "the queued work still holds the call");
        XTaskQueueCloseHandle(q);
        assert!(weak.upgrade().is_none(), "the discarded work leaked its call");
        // SAFETY: from `Box::into_raw` above; nothing refers to the block now.
        drop(unsafe { Box::from_raw(block) });
    }

    #[test]
    fn blocking_immediate_delayed_callback_does_not_block_sibling_delayed_callback() {
        struct Ctx {
            a_entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            b_ran_tx: Mutex<Option<std::sync::mpsc::Sender<std::thread::ThreadId>>>,
            b_ran_rx: Mutex<Option<std::sync::mpsc::Receiver<std::thread::ThreadId>>>,
            a_done_tx: Mutex<Option<std::sync::mpsc::Sender<(std::thread::ThreadId, Option<std::thread::ThreadId>)>>>,
        }

        extern "system" fn first_cb(ctx: *mut c_void, _canceled: bool) {
            // SAFETY: `ctx` outlives both callbacks via `a_done_rx`.
            let ctx = unsafe { &*ctx.cast::<Ctx>() };
            if let Some(tx) = lock(&ctx.a_entered_tx).take() {
                let _ = tx.send(());
            }
            let b_tid = lock(&ctx.b_ran_rx)
                .take()
                .and_then(|rx| rx.recv_timeout(Duration::from_secs(5)).ok());
            if let Some(tx) = lock(&ctx.a_done_tx).take() {
                let _ = tx.send((std::thread::current().id(), b_tid));
            }
        }

        extern "system" fn second_cb(ctx: *mut c_void, _canceled: bool) {
            // SAFETY: `ctx` outlives both callbacks via `a_done_rx`.
            let ctx = unsafe { &*ctx.cast::<Ctx>() };
            if let Some(tx) = lock(&ctx.b_ran_tx).take() {
                let _ = tx.send(std::thread::current().id());
            }
        }

        let (a_entered_tx, a_entered_rx) = std::sync::mpsc::channel();
        let (b_ran_tx, b_ran_rx) = std::sync::mpsc::channel();
        let (a_done_tx, a_done_rx) = std::sync::mpsc::channel();
        let ctx = Box::new(Ctx {
            a_entered_tx: Mutex::new(Some(a_entered_tx)),
            b_ran_tx: Mutex::new(Some(b_ran_tx)),
            b_ran_rx: Mutex::new(Some(b_ran_rx)),
            a_done_tx: Mutex::new(Some(a_done_tx)),
        });

        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(3, 3, &mut q), S_OK);
        let raw = (&*ctx as *const Ctx).cast_mut().cast();
        assert_eq!(XTaskQueueSubmitDelayedCallback(q, WORK, 1, raw, Some(first_cb)), S_OK);
        a_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first immediate delayed callback started");
        assert_eq!(XTaskQueueSubmitDelayedCallback(q, WORK, 1, raw, Some(second_cb)), S_OK);
        let (a_tid, b_tid) = a_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("blocking immediate callback completed once sibling ran");
        let b_tid = b_tid.expect("sibling delayed callback must not be blocked by first");
        let timer_tid = lock(&TimerWheel::get().state).worker_thread_id.expect("timer worker running");
        assert_ne!(a_tid, b_tid);
        assert_ne!(a_tid, timer_tid);
        assert_ne!(b_tid, timer_tid);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn timer_wheel_respawns_after_worker_unwind_and_delivers_pending_entry() {
        let wheel = TimerWheel::new();
        lock(&wheel.state).fail_once = true;
        let q = Queue::new([Port::new(Mode::Manual), Port::new(Mode::Manual)]);
        let (tx, rx) = std::sync::mpsc::channel();
        let id = NEXT_DELAYED_ID.fetch_add(1, Ordering::Relaxed);
        lock(&q.delayed).insert(
            id,
            Task {
                context: 0,
                callback: Some(TaskCallback::Background(Box::new(move || {
                    let _ = tx.send(());
                }))),
                on_drop: 0,
                owner: None,
                in_flight: None,
            },
        );
        wheel.schedule(q.clone(), WORK, id, 1);
        assert!(
            q.ports[WORK as usize].take(5_000, || false).is_some_and(|task| {
                task.run(false);
                true
            }),
            "respawned timer worker must deliver pending deadline after unwind"
        );
        rx.recv_timeout(Duration::from_secs(2)).expect("task ran");
        let spawns = lock(&wheel.state).worker_spawns;
        assert!(spawns >= 2, "expected respawn after unwind, got {spawns}");
        lock(&wheel.state).shutdown = true;
        wheel.wake.notify_all();
    }

    #[test]
    fn self_terminate_from_running_task_waits_for_other_thread_without_deadlock() {
        use std::sync::mpsc;
        static OTHER_STARTED: Mutex<Option<mpsc::Sender<()>>> = Mutex::new(None);
        static OTHER_RELEASE: Mutex<Option<mpsc::Receiver<()>>> = Mutex::new(None);
        static TERM_DONE: AtomicBool = AtomicBool::new(false);

        extern "system" fn other_task(_ctx: *mut c_void, _canceled: bool) {
            if let Some(tx) = lock(&OTHER_STARTED).take() {
                let _ = tx.send(());
            }
            if let Some(rx) = lock(&OTHER_RELEASE).take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
        }
        extern "system" fn term_cb(_ctx: *mut c_void) {
            TERM_DONE.store(true, Ordering::Release);
        }
        extern "system" fn self_term_task(ctx: *mut c_void, _canceled: bool) {
            let q = ctx as *const Queue;
            assert_eq!(XTaskQueueTerminate(q, true, std::ptr::null_mut(), Some(term_cb)), S_OK);
        }

        TERM_DONE.store(false, Ordering::Release);
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        *lock(&OTHER_STARTED) = Some(started_tx);
        *lock(&OTHER_RELEASE) = Some(release_rx);

        let mut handle: *const Queue = std::ptr::null();
        assert_eq!(
            XTaskQueueCreate(Mode::ThreadPool as u32, Mode::ThreadPool as u32, &mut handle),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(handle, WORK, 0, std::ptr::null_mut(), Some(other_task)),
            S_OK
        );
        started_rx.recv_timeout(Duration::from_secs(5)).expect("other task started");

        let (done_tx, done_rx) = mpsc::channel();
        let h_addr = handle as usize;
        let t = std::thread::spawn(move || {
            let q = h_addr as *const Queue;
            let q_arc = queue(q).expect("queue");
            run_for_queue(
                &q_arc,
                Task::new(h_addr as *mut c_void, self_term_task),
                false,
            );
            let _ = done_tx.send(());
        });
        // While `other_task` is still running, self-terminate must not finish early.
        assert!(done_rx.recv_timeout(Duration::from_millis(80)).is_err());
        release_tx.send(()).expect("release other task");
        done_rx.recv_timeout(Duration::from_secs(5)).expect("self-terminate completed");
        t.join().expect("join");
        let deadline = Instant::now() + Duration::from_secs(5);
        while !TERM_DONE.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(TERM_DONE.load(Ordering::Acquire), "deferred termination callback must fire");
        XTaskQueueCloseHandle(handle);
    }

    #[test]
    fn cancel_pending_reentrant_terminate_does_not_deadlock() {
        static FIRED: AtomicUsize = AtomicUsize::new(0);
        extern "system" fn reentrant(ctx: *mut c_void, canceled: bool) {
            assert!(canceled);
            FIRED.fetch_add(1, Ordering::Relaxed);
            assert_eq!(
                XTaskQueueTerminate(ctx as *const Queue, true, std::ptr::null_mut(), None),
                S_OK
            );
        }
        FIRED.store(0, Ordering::Relaxed);
        let mut handle: *const Queue = std::ptr::null();
        assert_eq!(
            XTaskQueueCreate(Mode::Manual as u32, Mode::Manual as u32, &mut handle),
            S_OK
        );
        for _ in 0..3 {
            assert_eq!(
                XTaskQueueSubmitDelayedCallback(handle, WORK, 0, handle.cast_mut().cast(), Some(reentrant)),
                S_OK
            );
        }
        assert_eq!(XTaskQueueTerminate(handle, true, std::ptr::null_mut(), None), S_OK);
        assert_eq!(FIRED.load(Ordering::Relaxed), 3);
        XTaskQueueCloseHandle(handle);
    }

    #[test]
    fn pool_idle_cap_spawn_failure_and_unwind_replacement() {
        let mut state = PoolState {
            queue: VecDeque::new(),
            workers: 1,
            available: 0,
        };
        let mut spawns = 0usize;
        Pool::worker_unwound(&mut state, || {
            spawns += 1;
            Err(std::io::Error::other("simulated"))
        });
        assert_eq!(state.workers, 0);
        assert_eq!(spawns, 0, "empty queue must not respawn");

        state.queue.push_back(Task::new(std::ptr::null_mut(), {
            extern "system" fn noop(_: *mut c_void, _: bool) {}
            noop
        }));
        Pool::worker_unwound(&mut state, || {
            spawns += 1;
            Err(std::io::Error::other("simulated"))
        });
        assert_eq!(spawns, 1, "pending work must attempt respawn");
        assert_eq!(state.workers, 0);

        let pool = Pool::new();
        let err_task = Task::new(std::ptr::null_mut(), {
            extern "system" fn noop(_: *mut c_void, _: bool) {}
            noop
        });
        assert!(pool.submit_with(err_task, || Err(std::io::Error::other("oom"))).is_err());

        // Overflow past MAX_WORKERS is allowed when `available == 0`.
        {
            let mut st = lock(&pool.state);
            st.workers = MAX_WORKERS;
            st.available = 0;
        }
        let mut overflow_spawned = 0usize;
        let ok_task = Task::new(std::ptr::null_mut(), {
            extern "system" fn noop(_: *mut c_void, _: bool) {}
            noop
        });
        assert!(
            pool.submit_with(ok_task, || {
                overflow_spawned += 1;
                Ok(())
            })
            .is_ok()
        );
        assert_eq!(overflow_spawned, 1);
    }

    #[test]
    fn timer_wheel_cancel_for_preserves_other_queues() {
        let wheel = TimerWheel::new();
        let q1 = Queue::new([Port::new(Mode::Manual), Port::new(Mode::Manual)]);
        let q2 = Queue::new([Port::new(Mode::Manual), Port::new(Mode::Manual)]);
        let id1 = NEXT_DELAYED_ID.fetch_add(1, Ordering::Relaxed);
        let id2 = NEXT_DELAYED_ID.fetch_add(1, Ordering::Relaxed);
        let noop = || Task {
            context: 0,
            callback: Some(TaskCallback::Background(Box::new(|| {}))),
            on_drop: 0,
            owner: None,
            in_flight: None,
        };
        lock(&q1.delayed).insert(id1, noop());
        lock(&q2.delayed).insert(id2, noop());
        {
            let mut state = lock(&wheel.state);
            let due = Instant::now() + Duration::from_secs(60);
            let o1 = Arc::as_ptr(&q1) as usize;
            let o2 = Arc::as_ptr(&q2) as usize;
            state.deadlines.insert((due, id1), (o1, TimerEntry { id: id1, port: WORK, queue: q1.clone() }));
            state.by_queue.entry(o1).or_default().insert((due, id1));
            state.deadlines.insert((due, id2), (o2, TimerEntry { id: id2, port: WORK, queue: q2.clone() }));
            state.by_queue.entry(o2).or_default().insert((due, id2));
        }
        // Cancel q1 via wheel state directly (same logic as `TimerWheel::cancel_for`).
        {
            let owner = Arc::as_ptr(&q1) as usize;
            let mut state = lock(&wheel.state);
            let keys = state.by_queue.remove(&owner).expect("q1 entries");
            for key in keys {
                state.deadlines.remove(&key);
            }
        }
        let state = lock(&wheel.state);
        assert_eq!(state.deadlines.len(), 1);
        assert!(state.by_queue.contains_key(&(Arc::as_ptr(&q2) as usize)));
        assert!(!state.by_queue.contains_key(&(Arc::as_ptr(&q1) as usize)));
        drop(state);
        lock(&wheel.state).shutdown = true;
        wheel.wake.notify_all();
    }

    #[test]
    fn get_port_rejects_null_queue_handle_and_works_with_owned_handles() {
        let sentinel = 0x1234usize as *const c_void;
        for port in [WORK, COMPLETION, COMPLETION + 1] {
            let mut out = sentinel;
            assert_eq!(XTaskQueueGetPort(std::ptr::null(), port, &mut out), E_INVALIDARG);
            assert_eq!(out, sentinel, "out must remain untouched on error");
        }
        assert_eq!(XTaskQueueGetPort(std::ptr::null(), WORK, std::ptr::null_mut()), E_INVALIDARG);

        let mut owned = std::ptr::null();
        assert_eq!(XTaskQueueCreate(Mode::ThreadPool as u32, Mode::ThreadPool as u32, &mut owned), S_OK);
        assert!(!owned.is_null());
        let mut work_port = std::ptr::null();
        let mut comp_port = std::ptr::null();
        assert_eq!(XTaskQueueGetPort(owned, WORK, &mut work_port), S_OK);
        assert_eq!(XTaskQueueGetPort(owned, COMPLETION, &mut comp_port), S_OK);
        assert!(!work_port.is_null() && !comp_port.is_null());
        let mut bad_out = sentinel;
        assert_eq!(XTaskQueueGetPort(owned, COMPLETION + 1, &mut bad_out), E_INVALIDARG);
        assert_eq!(bad_out, sentinel);
        XTaskQueueCloseHandle(owned);
    }

    #[test]
    fn op_cleanup_waits_for_concurrent_in_flight_provider_call() {
        use std::sync::mpsc;

        struct Gate {
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release_rx: Mutex<Option<mpsc::Receiver<()>>>,
            cleanup_ran: AtomicBool,
            in_flight_during_cleanup: AtomicBool,
            provider_inside: AtomicBool,
        }

        extern "system" fn gate_provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: test keeps `Gate` alive across the entire call.
            let gate = unsafe { &*(*data).context.cast::<Gate>() };
            match op {
                OP_DO_WORK => {
                    gate.provider_inside.store(true, Ordering::Release);
                    if let Some(tx) = lock(&gate.entered_tx).take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = lock(&gate.release_rx).take() {
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                    gate.provider_inside.store(false, Ordering::Release);
                    S_OK
                }
                OP_CLEANUP => {
                    if gate.provider_inside.load(Ordering::Acquire) {
                        gate.in_flight_during_cleanup.store(true, Ordering::Release);
                    }
                    gate.cleanup_ran.store(true, Ordering::Release);
                    S_OK
                }
                _ => S_OK,
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let gate = Arc::new(Gate {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            cleanup_ran: AtomicBool::new(false),
            in_flight_during_cleanup: AtomicBool::new(false),
            provider_inside: AtomicBool::new(false),
        });
        let call = Call::new(
            gate_provider,
            Arc::as_ptr(&gate) as usize,
            0,
            std::ptr::null_mut(),
            None,
        );
        let worker_call = Arc::clone(&call);
        let worker = std::thread::spawn(move || {
            assert_eq!(
                worker_call.provider(OP_DO_WORK, std::ptr::null_mut(), 0, std::ptr::null_mut()),
                S_OK
            );
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).expect("provider entered");
        assert_eq!(call.provider_in_flight.load(Ordering::Acquire), 1);

        let (cleanup_done_tx, cleanup_done_rx) = mpsc::channel();
        let cleaner_call = Arc::clone(&call);
        let cleaner = std::thread::spawn(move || {
            cleaner_call.cleanup(std::ptr::null_mut());
            let _ = cleanup_done_tx.send(());
        });

        // While provider is held in flight, OP_CLEANUP must NOT run yet.
        assert!(cleanup_done_rx.recv_timeout(Duration::from_millis(80)).is_err());
        assert!(!gate.cleanup_ran.load(Ordering::Acquire));

        release_tx.send(()).expect("release provider");
        worker.join().expect("join worker");
        cleanup_done_rx.recv_timeout(Duration::from_secs(5)).expect("cleanup finished");
        cleaner.join().expect("join cleaner");
        assert!(gate.cleanup_ran.load(Ordering::Acquire));
        assert!(!gate.in_flight_during_cleanup.load(Ordering::Acquire));
        assert_eq!(call.provider_in_flight.load(Ordering::Acquire), 0);

        // Calling cleanup a second time is strictly a no-op (no double-free).
        gate.cleanup_ran.store(false, Ordering::Release);
        call.cleanup(std::ptr::null_mut());
        assert!(!gate.cleanup_ran.load(Ordering::Acquire));
    }

    #[test]
    fn op_cleanup_defers_reentrant_completion_without_deadlock() {
        static CLEANUP_COUNT: AtomicUsize = AtomicUsize::new(0);
        static SAW_INSIDE_BEGIN: AtomicBool = AtomicBool::new(false);
        static INSIDE_BEGIN: AtomicBool = AtomicBool::new(false);

        extern "system" fn reentrant_provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: runtime provides valid block pointer.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => {
                    INSIDE_BEGIN.store(true, Ordering::Release);
                    XAsyncComplete(data.block, S_OK, 0);
                    // Cleanup must be deferred until OP_BEGIN returns.
                    assert_eq!(CLEANUP_COUNT.load(Ordering::Acquire), 0);
                    INSIDE_BEGIN.store(false, Ordering::Release);
                    S_OK
                }
                OP_CLEANUP => {
                    if INSIDE_BEGIN.load(Ordering::Acquire) {
                        SAW_INSIDE_BEGIN.store(true, Ordering::Release);
                    }
                    CLEANUP_COUNT.fetch_add(1, Ordering::AcqRel);
                    S_OK
                }
                _ => S_OK,
            }
        }

        CLEANUP_COUNT.store(0, Ordering::Release);
        SAW_INSIDE_BEGIN.store(false, Ordering::Release);
        INSIDE_BEGIN.store(false, Ordering::Release);
        let q = manual_queue();
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            XAsyncBegin(
                &mut block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(reentrant_provider)
            ),
            S_OK
        );
        assert_eq!(CLEANUP_COUNT.load(Ordering::Acquire), 1);
        assert!(!SAW_INSIDE_BEGIN.load(Ordering::Acquire));
        assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn terminating_composite_queue_preserves_sibling_tasks_on_shared_port() {
        static RAN_B: AtomicBool = AtomicBool::new(false);
        static CANCELED_A: AtomicBool = AtomicBool::new(false);

        extern "system" fn cb_a(_: *mut c_void, canceled: bool) {
            CANCELED_A.store(canceled, Ordering::SeqCst);
        }
        extern "system" fn cb_b(_: *mut c_void, canceled: bool) {
            assert!(!canceled, "sibling task on shared port must not be canceled");
            RAN_B.store(true, Ordering::SeqCst);
        }

        RAN_B.store(false, Ordering::SeqCst);
        CANCELED_A.store(false, Ordering::SeqCst);
        let q_owner = manual_queue();
        let mut shared_work: *const c_void = std::ptr::null();
        let mut shared_comp: *const c_void = std::ptr::null();
        assert_eq!(XTaskQueueGetPort(q_owner, WORK, &mut shared_work), S_OK);
        assert_eq!(XTaskQueueGetPort(q_owner, COMPLETION, &mut shared_comp), S_OK);
        let mut q_a: *const Queue = std::ptr::null();
        let mut q_b: *const Queue = std::ptr::null();
        assert_eq!(XTaskQueueCreateComposite(shared_work, shared_comp, &mut q_a), S_OK);
        assert_eq!(XTaskQueueCreateComposite(shared_work, shared_comp, &mut q_b), S_OK);

        assert_eq!(XTaskQueueSubmitDelayedCallback(q_a, WORK, 0, std::ptr::null_mut(), Some(cb_a)), S_OK);
        assert_eq!(XTaskQueueSubmitDelayedCallback(q_b, WORK, 0, std::ptr::null_mut(), Some(cb_b)), S_OK);

        assert_eq!(XTaskQueueTerminate(q_a, true, std::ptr::null_mut(), None), S_OK);
        assert!(CANCELED_A.load(Ordering::SeqCst));
        assert!(!RAN_B.load(Ordering::SeqCst));

        assert!(XTaskQueueDispatch(q_b, WORK, 0));
        assert!(RAN_B.load(Ordering::SeqCst));
        XTaskQueueCloseHandle(q_a);
        XTaskQueueCloseHandle(q_b);
        XTaskQueueCloseHandle(q_owner);
    }

    #[test]
    fn provider_receives_own_copied_async_block_and_cancel_is_idempotent() {
        static FIRST_DATA_BLOCK: AtomicUsize = AtomicUsize::new(0);
        static CANCEL_CALLS: AtomicU64 = AtomicU64::new(0);

        extern "system" fn first_provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: valid runtime provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => {
                    FIRST_DATA_BLOCK.store(data.block as usize, Ordering::SeqCst);
                    S_OK
                }
                OP_CANCEL => {
                    CANCEL_CALLS.fetch_add(1, Ordering::SeqCst);
                    S_OK
                }
                _ => S_OK,
            }
        }
        extern "system" fn second_provider(op: u32, _: *const ProviderData) -> HRESULT {
            let _ = op;
            S_OK
        }

        FIRST_DATA_BLOCK.store(0, Ordering::SeqCst);
        CANCEL_CALLS.store(0, Ordering::SeqCst);
        let q = manual_queue();
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let title_addr = &raw mut block as usize;
        assert_eq!(
            XAsyncBegin(&mut block, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), Some(first_provider)),
            S_OK
        );
        let own_addr = FIRST_DATA_BLOCK.load(Ordering::SeqCst);
        assert_ne!(own_addr, 0);
        assert_ne!(own_addr, title_addr, "provider must receive a per-call copied AsyncBlock");

        XAsyncCancel(&mut block);
        XAsyncCancel(&mut block);
        assert_eq!(CANCEL_CALLS.load(Ordering::SeqCst), 1, "OP_CANCEL must be sent at most once");
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);

        // Reuse title_block for a second call; stale completion on `own_addr` must NOT touch call 2!
        assert_eq!(
            XAsyncBegin(&mut block, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), Some(second_provider)),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        XAsyncComplete(own_addr as *mut AsyncBlock, S_OK, 128);
        assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
        XAsyncCancel(&mut block);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn pending_with_invokes_cancel_once_before_worker_finishes() {
        let q = manual_queue();
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let (cancel_tx, cancel_rx) = std::sync::mpsc::channel::<()>();
        let identity = 0x1111usize as *const c_void;
        assert_eq!(
            pending_with(
                &mut block,
                identity,
                move || {
                    let _ = rx.recv();
                    let _ = done_tx.send(());
                    Ok(vec![1, 2, 3, 4])
                },
                move || {
                    let _ = cancel_tx.send(());
                },
            ),
            S_OK
        );
        XAsyncCancel(&mut block);
        XAsyncCancel(&mut block);
        assert!(cancel_rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok());
        assert!(cancel_rx.try_recv().is_err());
        let _ = tx.send(());
        assert!(done_rx.recv_timeout(std::time::Duration::from_secs(2)).is_ok());
        assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_serialized_worker_stays_for_a_task_queued_before_close() {
        extern "system" fn ignore(_: *mut c_void, _: bool) {}
        let port = Arc::new(Port {
            mode: Mode::Serialized,
            tasks: Mutex::default(),
            ready: Condvar::new(),
        });
        let queue = Queue::new([port.clone(), port.clone()]);
        assert!(port.take(0, || false).is_none());
        assert!(!port.finished(), "queue still open");
        let task = Task::new(std::ptr::null_mut(), ignore);
        assert!(port.submit_checked(task, || false));
        drop(queue);
        assert!(!port.finished(), "queued task must run before worker exits");
        port.take(0, || false).unwrap().run(false);
        assert!(port.finished());
    }

    const S_FALSE: HRESULT = 1;

    #[derive(Default)]
    struct WaitSeen {
        ran: AtomicBool,
        inner: AtomicUsize,
    }

    fn wait_for_result(
        block: &mut AsyncBlock,
        queue: *const Queue,
        routine: CompletionRoutine,
        seen: &'static WaitSeen,
    ) -> (
        impl FnOnce(HRESULT) + use<>,
        std::sync::mpsc::Receiver<(HRESULT, bool)>,
    ) {
        extern "system" fn provider(_op: u32, _data: *const ProviderData) -> HRESULT {
            S_OK
        }
        *block = AsyncBlock {
            queue,
            context: std::ptr::from_ref(seen).cast_mut().cast(),
            callback: Some(routine),
            internal: [0; 4],
        };
        let at = std::ptr::from_mut(block) as usize;
        assert_eq!(
            XAsyncBegin(
                block,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                Some(provider),
            ),
            S_OK
        );
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let hr = XAsyncGetStatus(at as *mut AsyncBlock, true);
            let _ = tx.send((hr, seen.ran.load(Ordering::SeqCst)));
        });
        // Give the waiter thread a moment to enter `XAsyncGetStatus` before completion fires.
        std::thread::sleep(Duration::from_millis(20));
        (move |hr| XAsyncComplete(at as *mut AsyncBlock, hr, 4), rx)
    }

    extern "system" fn note_run(block: *mut AsyncBlock) {
        // SAFETY: test block and `WaitSeen` remain alive for the entire test.
        unsafe { &*(*block).context.cast::<WaitSeen>() }
            .ran
            .store(true, Ordering::SeqCst);
    }

    #[test]
    fn get_status_wait_lasts_until_completion_routine_returns() {
        static SEEN: WaitSeen = WaitSeen {
            ran: AtomicBool::new(false),
            inner: AtomicUsize::new(0),
        };
        let q = manual_queue();
        let block = Box::leak(Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }));
        let (complete, answer) = wait_for_result(block, q, note_run, &SEEN);
        complete(S_FALSE);
        assert_eq!(XAsyncGetStatus(block, false), S_FALSE);
        assert!(
            answer.recv_timeout(Duration::from_millis(100)).is_err(),
            "XAsyncGetStatus(wait=true) returned before completion routine ran"
        );
        assert!(XTaskQueueDispatch(q, COMPLETION, 0));
        assert_eq!(
            answer.recv_timeout(Duration::from_secs(10)).unwrap(),
            (S_FALSE, true)
        );
        assert_eq!(XAsyncGetStatus(block, true), S_FALSE);
        let mut out = [0u8; 4];
        assert_eq!(
            XAsyncGetResult(
                block,
                std::ptr::null(),
                4,
                out.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            ),
            S_OK
        );
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn get_status_wait_lasts_across_refused_inline_completion_routine() {
        static SEEN: WaitSeen = WaitSeen {
            ran: AtomicBool::new(false),
            inner: AtomicUsize::new(0),
        };
        extern "system" fn slow(block: *mut AsyncBlock) {
            std::thread::sleep(Duration::from_millis(50));
            note_run(block);
        }
        let q = manual_queue();
        let block = Box::leak(Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }));
        let (complete, answer) = wait_for_result(block, q, slow, &SEEN);
        assert_eq!(
            XTaskQueueTerminate(q, false, std::ptr::null_mut(), None),
            S_OK
        );
        complete(S_OK);
        assert_eq!(
            answer.recv_timeout(Duration::from_secs(10)).unwrap(),
            (S_OK, true)
        );
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn get_status_wait_ends_when_completion_routine_discarded_on_close() {
        static SEEN: WaitSeen = WaitSeen {
            ran: AtomicBool::new(false),
            inner: AtomicUsize::new(0),
        };
        let q = manual_queue();
        let block = Box::leak(Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }));
        let (complete, answer) = wait_for_result(block, q, note_run, &SEEN);
        complete(S_OK);
        XTaskQueueCloseHandle(q);
        assert_eq!(
            answer.recv_timeout(Duration::from_secs(10)).unwrap(),
            (S_OK, false)
        );
    }

    #[test]
    fn get_status_wait_reentrant_inside_completion_routine_returns_immediately() {
        static SEEN: WaitSeen = WaitSeen {
            ran: AtomicBool::new(false),
            inner: AtomicUsize::new(0),
        };
        extern "system" fn waits(block: *mut AsyncBlock) {
            // SAFETY: test block and `WaitSeen` remain alive for the entire test.
            let seen = unsafe { &*(*block).context.cast::<WaitSeen>() };
            seen.inner
                .store(XAsyncGetStatus(block, true) as u32 as usize, Ordering::SeqCst);
            note_run(block);
        }
        let q = manual_queue();
        let block = Box::leak(Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        }));
        let (complete, answer) = wait_for_result(block, q, waits, &SEEN);
        complete(S_FALSE);
        let at = q as usize;
        std::thread::spawn(move || XTaskQueueDispatch(at as *const Queue, COMPLETION, 0));
        assert_eq!(
            answer.recv_timeout(Duration::from_secs(10)).unwrap(),
            (S_FALSE, true)
        );
        assert_eq!(SEEN.inner.load(Ordering::SeqCst) as u32 as i32, S_FALSE);
        XTaskQueueCloseHandle(q);
    }
}
