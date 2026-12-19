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

use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, OnceLock};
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

/// A queued callback (either a task-queue callback, an async completion routine,
/// or host background work).
enum TaskCallback {
    Queue(Callback),
    Completion(CompletionRoutine),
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
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: Some(TaskCallback::Queue(callback)),
            on_drop: 0,
        }
    }

    fn completion(block: *mut AsyncBlock, routine: CompletionRoutine) -> Task {
        Task {
            context: block as usize,
            callback: Some(TaskCallback::Completion(routine)),
            on_drop: 0,
        }
    }

    /// [`Self::new`] with a context that owns a reference `on_drop` drops back
    /// (called once if the task is discarded without running).
    fn owning(context: *mut c_void, callback: Callback, on_drop: DropContext) -> Task {
        Task {
            context: context as usize,
            callback: Some(TaskCallback::Queue(callback)),
            on_drop: on_drop as usize,
        }
    }

    fn run(mut self, canceled: bool) {
        // The callback takes the owned context reference back, so `Drop` must
        // not reclaim it.
        self.on_drop = 0;
        let context = self.context;
        let Some(callback) = self.callback.take() else {
            return;
        };
        match callback {
            TaskCallback::Queue(callback) => callback(context as *mut c_void, canceled),
            TaskCallback::Completion(routine) => routine(context as *mut AsyncBlock),
            TaskCallback::Background(work) => work(),
        }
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
            // The worker ends once it holds the last reference (every queue
            // using the port is closed) and nothing is left to run.
            let worker = port.clone();
            std::thread::spawn(move || {
                larp_tracy::thread_name("xasync: serialized port");
                super::placement::title_thread();
                loop {
                    match worker.take(1000, || false) {
                        Some(task) => task.run(false),
                        None if Arc::strong_count(&worker) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    fn submit(&self, task: Task) {
        match self.mode {
            Mode::Immediate => task.run(false),
            Mode::ThreadPool => {
                if let Err(task) = POOL.submit(task) {
                    task.run(false);
                }
            }
            Mode::Manual | Mode::Serialized => {
                lock(&self.tasks).push_back(task);
                self.ready.notify_one();
            }
        }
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

/// The thread pool behind thread-pool ports: idle workers are reused, and a
/// new one starts whenever more tasks wait than workers idle, so a callback
/// that blocks on another never starves it. Workers stay for reuse.
struct Pool {
    /// Queued tasks and the number of idle workers.
    state: Mutex<(VecDeque<Task>, usize)>,
    ready: Condvar,
}

static POOL: Pool = Pool {
    state: Mutex::new((VecDeque::new(), 0)),
    ready: Condvar::new(),
};

impl Pool {
    fn submit(&'static self, task: Task) -> Result<(), Task> {
        let mut state = lock(&self.state);
        if state.0.len() >= state.1 {
            let spawned = std::thread::Builder::new()
                .name("xasync: worker".into())
                .spawn(move || {
                    larp_tracy::thread_name("xasync: worker");
                    super::placement::title_thread();
                    self.work()
                });
            if spawned.is_err() {
                return Err(task);
            }
        }
        state.0.push_back(task);
        self.ready.notify_one();
        Ok(())
    }

    fn work(&self) {
        let mut state = lock(&self.state);
        loop {
            while state.0.is_empty() {
                state.1 += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.1 -= 1;
            }
            let task = state.0.pop_front();
            drop(state);
            if let Some(task) = task {
                task.run(false);
            }
            state = lock(&self.state);
        }
    }
}

struct TimerEntry {
    due: Instant,
    seq: u64,
    id: u64,
    port: u32,
    queue: Arc<Queue>,
}

impl PartialEq for TimerEntry {
    fn eq(&self, other: &Self) -> bool {
        (self.due, self.seq) == (other.due, other.seq)
    }
}

impl Eq for TimerEntry {}

impl PartialOrd for TimerEntry {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for TimerEntry {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        (self.due, self.seq).cmp(&(other.due, other.seq))
    }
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
    entries: BinaryHeap<Reverse<TimerEntry>>,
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
            entries: BinaryHeap::new(),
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
            if !stopped && !state.entries.is_empty() {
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
        let entry = TimerEntry {
            due: deadline_after(Instant::now(), Duration::from_millis(delay_ms.into())),
            seq: NEXT_TIMER_SEQ.fetch_add(1, Ordering::Relaxed),
            id,
            port,
            queue,
        };
        let (need_spawn, earlier) = {
            let mut state = lock(&self.state);
            if entry.queue.terminated.load(Ordering::SeqCst) {
                return;
            }
            let earlier = state
                .entries
                .peek()
                .is_none_or(|Reverse(top)| entry.due < top.due);
            state.entries.push(Reverse(entry));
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
        let mut removed = Vec::new();
        {
            let mut state = lock(&wheel.state);
            let old = std::mem::take(&mut state.entries);
            for item in old.into_vec() {
                if Arc::ptr_eq(&item.0.queue, queue) {
                    removed.push(item.0);
                } else {
                    state.entries.push(item);
                }
            }
            if !removed.is_empty() {
                wheel.wake.notify_one();
            }
        }
        drop(removed);
    }

    fn deliver_due(entry: TimerEntry) {
        let Some(task) = lock(&entry.queue.delayed).remove(&entry.id) else {
            return;
        };
        if entry.queue.delayed_runs_title_code(entry.port) {
            let queue = entry.queue;
            let port = entry.port;
            let offload = Task {
                context: 0,
                callback: Some(TaskCallback::Background(Box::new(move || {
                    if queue.terminated.load(Ordering::Acquire) {
                        task.run(true);
                    } else {
                        queue.deliver(port, task);
                    }
                }))),
                on_drop: 0,
            };
            if let Err(fallback) = POOL.submit(offload) {
                fallback.run(false);
            }
            return;
        }
        let queue = entry.queue;
        let port = entry.port;
        queue.ports[port as usize].submit(task);
        let monitors = lock(&queue.monitors).clone();
        if !monitors.is_empty() {
            let offload = Task {
                context: 0,
                callback: Some(TaskCallback::Background(Box::new(move || {
                    queue.invoke_monitors(port, monitors);
                }))),
                on_drop: 0,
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
            let Some(Reverse(top)) = state.entries.peek() else {
                state = self.wake.wait(state).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let now = Instant::now();
            if top.due > now {
                let wait = top.due.saturating_duration_since(now);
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
            while state.entries.peek().is_some_and(|Reverse(e)| e.due <= now) {
                if let Some(Reverse(entry)) = state.entries.pop() {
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
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            terminated: AtomicBool::new(false),
            delayed: Mutex::new(BTreeMap::new()),
        })
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        if delay_ms == 0 {
            self.deliver(port, task);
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

    fn deliver(self: &Arc<Self>, port: u32, task: Task) {
        self.ports[port as usize].submit(task);
        // Copied out: a monitor may unregister itself.
        let monitors = lock(&self.monitors).clone();
        self.invoke_monitors(port, monitors);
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
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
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
            task.run(false);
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
/// work, then calls `callback`.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    _wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    queue.terminated.store(true, Ordering::SeqCst);
    TimerWheel::cancel_for(&queue);
    let delayed: Vec<Task> = std::mem::take(&mut *lock(&queue.delayed)).into_values().collect();
    for task in delayed {
        task.run(true);
    }
    for port in &queue.ports {
        let pending: Vec<Task> = lock(&port.tasks).drain(..).collect();
        // Dispatches waiting on this queue end: nothing more will come.
        // (Those of other queues on the port see theirs is open and wait
        // on.) After the lock above, so none misses both flag and wake.
        port.ready.notify_all();
        for task in pending {
            task.run(true);
        }
    }
    if let Some(callback) = callback {
        callback(context);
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
    };
    POOL.submit(task).map_err(|mut rejected| match rejected.callback.take() {
        Some(TaskCallback::Background(work)) => work,
        _ => unreachable!("submitted host work"),
    })
}

#[derive(Default)]
struct CallState {
    done: Option<HRESULT>,
    retiring: bool,
}

/// One call in flight, until its result is taken or it fails.
struct Call {
    provider: Provider,
    context: usize,
    identity: usize,
    /// The block it runs on, for work queued for it ([`XAsyncSchedule`]).
    block: usize,
    /// Captured at registration for host status-only calls (`pending_status`)
    /// so completion delivery stays valid even if the title closes its queue
    /// handle before disk work finishes.
    host_completion: Mutex<Option<(Arc<Queue>, Option<CompletionRoutine>)>>,
    state: Mutex<CallState>,
    finished: Condvar,
}

impl Call {
    fn provider(
        &self,
        op: u32,
        block: *mut AsyncBlock,
        size: usize,
        buffer: *mut c_void,
    ) -> HRESULT {
        let data = ProviderData {
            block,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }
}

/// Calls by block address.
static CALLS: LazyLock<Mutex<HashMap<usize, Arc<Call>>>> = LazyLock::new(Default::default);

fn call(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    lock(&CALLS).get(&(block as usize)).cloned()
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

fn release_call(block: *mut AsyncBlock, target: &Arc<Call>) {
    let removed = {
        let mut calls = lock(&CALLS);
        if calls
            .get(&(block as usize))
            .is_some_and(|current| Arc::ptr_eq(current, target))
        {
            calls.remove(&(block as usize))
        } else {
            None
        }
    };
    if let Some(call) = removed {
        call.provider(OP_CLEANUP, block, 0, std::ptr::null_mut());
    }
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
    let call = Arc::new(Call {
        provider,
        context: context as usize,
        identity: identity as usize,
        block: block as usize,
        host_completion: Mutex::new(None),
        state: Mutex::default(),
        finished: Condvar::new(),
    });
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
        prev.provider(OP_CLEANUP, block, 0, std::ptr::null_mut());
        let mut calls = lock(&CALLS);
        file(&mut calls);
    }
    // A failed begin fails the call, so the completion routine still runs.
    let hr = call.provider(OP_BEGIN, block, 0, std::ptr::null_mut());
    if hr < 0 {
        complete_call(call, block, hr, 0);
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
    let call = Arc::new(Call {
        provider: noop,
        context: 0,
        identity: identity as usize,
        block: block as usize,
        host_completion: Mutex::new(Some((q, routine))),
        state: Mutex::default(),
        finished: Condvar::new(),
    });
    let (status, size) = words(block);
    size.store(0, Ordering::Release);
    status.store(E_PENDING as u32 as usize, Ordering::Release);
    calls.insert(block as usize, call.clone());
    drop(calls);
    let address = block as usize;
    Ok(move |hr| -> Option<Background> {
        let completion = publish_call(call, address as *mut AsyncBlock, hr, 0)?;
        completion.routine?;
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
        let block = scheduled.block as *mut AsyncBlock;
        let current = call(block).is_some_and(|call| Arc::ptr_eq(&call, &scheduled));
        if !current || lock(&scheduled.state).done.is_some() {
            return;
        }
        let hr = if canceled {
            E_ABORT
        } else {
            scheduled.provider(OP_DO_WORK, block, 0, std::ptr::null_mut())
        };
        if hr != E_PENDING {
            complete_call(scheduled, block, hr, 0);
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

/// Records the result (the first one wins), wakes waiters and queues the
/// completion routine on the block's completion port.
pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    let Some(call) = call(block) else { return };
    complete_call(call, block, result, required_size);
}

struct Completion {
    address: usize,
    queue: Option<Arc<Queue>>,
    routine: Option<CompletionRoutine>,
}

impl Completion {
    fn deliver(self) {
        if let Some(routine) = self.routine {
            let block = self.address as *mut AsyncBlock;
            let queued = self
                .queue
                .is_some_and(|queue| queue.submit(COMPLETION, 0, Task::completion(block, routine)) == S_OK);
            if !queued {
                Task::completion(block, routine).run(true);
            }
        }
    }
}

fn complete_call(call: Arc<Call>, block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if let Some(completion) = publish_call(call, block, result, required_size) {
        completion.deliver();
    }
}

fn publish_call(
    call: Arc<Call>,
    block: *mut AsyncBlock,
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
    // Read and retain before publishing: once the status is set, the title may
    // free or reuse the block and close its queue handle.
    let (completion_queue, routine) = match lock(&call.host_completion).take() {
        Some((q, routine)) => (Some(q), routine),
        // SAFETY: an ordinary provider's block is valid until publication.
        None => unsafe {
            let routine = (*block).callback;
            let q = routine.and_then(|_| queue((*block).queue));
            (q, routine)
        },
    };
    let (status, size) = words(block);
    let release_now = result < 0 || required_size == 0;
    if release_now {
        release_call(block, &call);
    }
    size.store(required_size, Ordering::Release);
    status.store(result as u32 as usize, Ordering::Release);
    state.done = Some(result);
    call.finished.notify_all();
    drop(state);
    Some(Completion {
        address: block as usize,
        queue: completion_queue,
        routine,
    })
}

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
    if let Some(call) = call {
        let state = lock(&call.state);
        let state = call
            .finished
            .wait_while(state, |s| s.done.is_none())
            .unwrap_or_else(|e| e.into_inner());
        return state.done.expect("finished async call has a result");
    }
    status(block)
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
    if let Some(call) = call(block)
        && !lock(&call.state).retiring
    {
        call.provider(OP_CANCEL, block, 0, std::ptr::null_mut());
        XAsyncComplete(block, E_ABORT, 0);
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
    let hr = call.provider(OP_GET_RESULT, block, buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    call.provider(OP_CLEANUP, block, 0, std::ptr::null_mut());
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
pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    type Data = Mutex<(Option<Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>>, Vec<u8>)>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed state until cleanup frees it.
        let data = unsafe { &*data };
        let state = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `pending_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(state) }),
            OP_BEGIN => {
                // SAFETY: as above; cleanup waits for completion.
                let work = unsafe { &*state }.lock().unwrap_or_else(|e| e.into_inner()).0.take();
                let (block, state) = (data.block as usize, state as usize);
                std::thread::spawn(move || {
                    larp_tracy::thread_name("xasync: asynchronous work");
                    // (Its completion can run the title's callback on this thread.)
                    super::placement::title_thread();
                    let result = work.map_or(Err(E_ABORT), |work| work());
                    let (hr, len) = match &result {
                        Ok(bytes) => (S_OK, bytes.len()),
                        Err(hr) => (*hr, 0),
                    };
                    if let Ok(bytes) = result {
                        // SAFETY: the call is pending, so its state lives.
                        let state = unsafe { &*(state as *const Data) };
                        state.lock().unwrap_or_else(|e| e.into_inner()).1 = bytes;
                    }
                    XAsyncComplete(block as *mut AsyncBlock, hr, len);
                });
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let state = (*state).lock().unwrap_or_else(|e| e.into_inner());
                data.buffer
                    .cast::<u8>()
                    .copy_from(state.1.as_ptr(), state.1.len());
            },
            _ => {}
        }
        S_OK
    }
    let state: Box<Data> = Box::new(Mutex::new((Some(Box::new(work)), Vec::new())));
    let context = Box::into_raw(state);
    let hr = XAsyncBegin(block, context.cast(), identity, std::ptr::null(), Some(provider));
    if hr < 0 {
        // SAFETY: refused before the call existed; still ours.
        drop(unsafe { Box::from_raw(context) });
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
}
