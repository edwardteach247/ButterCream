//! `LARP_RT_BUILD_QUEUE=compute` (opt-in, off by default): runs movable bottom-level
//! ray-tracing acceleration structure builds/refits/rehydrates on a dedicated
//! `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue so they overlap with graphics work
//! between the build call and the first trace/TLAS/copy reader.
//!
//! When unset/0, every hook is a single cached check with zero overhead.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::host::HostList;

pub(crate) const OFF: u8 = 0;
pub(crate) const COMPUTE: u8 = 1;

/// `LARP_RT_BUILD_QUEUE`: runs movable bottom-level ray-tracing acceleration
/// structure builds/refits/rehydrates on a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE`
/// queue so they overlap with graphics work between the build call and the first
/// trace/TLAS/copy reader. Default ON (`compute`) when late submissions are active;
/// set `0`/`off` to force inline on the title queue.
static MODE_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);

#[cold]
#[inline(never)]
fn mode_init() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    let m = *MODE.get_or_init(|| {
        let text = std::env::var("LARP_RT_BUILD_QUEUE").unwrap_or_default();
        let trimmed = text.trim();
        let m = match trimmed.to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => OFF,
            "" | "compute" | "1" | "on" if crate::host::late() => COMPUTE,
            "" | "compute" | "1" | "on" => {
                if !trimmed.is_empty() {
                    tracing::warn!("LARP_RT_BUILD_QUEUE=compute requires late submissions (LARP_GPU_TIMING unset); disabled");
                }
                OFF
            }
            other => {
                tracing::warn!(value = other, "LARP_RT_BUILD_QUEUE: off or compute; anything else is off");
                OFF
            }
        };
        if m == COMPUTE {
            tracing::info!("LARP_RT_BUILD_QUEUE=compute: movable BLAS builds routed to a dedicated compute queue (default ON; 0/off disables)");
        }
        m
    });
    MODE_CACHE.store(m, Ordering::Release);
    m
}

#[inline(always)]
pub(crate) fn mode() -> u8 {
    let m = MODE_CACHE.load(Ordering::Relaxed);
    if m != u8::MAX { m } else { mode_init() }
}

/// Must-be-zero safety guard indices.
pub(crate) const TRACE_EARLY: usize = 0;
pub(crate) const TRACE_UNCUT: usize = 1;
pub(crate) const WRONG_QUEUE: usize = 2;
static MBZ: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn guard(at: usize) {
    let n = MBZ[at].fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        let label = match at {
            TRACE_EARLY => "trace waited before its own builds launched",
            TRACE_UNCUT => "trace could not be cut cleanly",
            WRONG_QUEUE => "moved build not on compute list/queue",
            _ => "unknown guard",
        };
        tracing::error!("LARP_RT_BUILD_QUEUE=compute: must-be-zero violated: {label}");
    }
}

/// `LARP_RT_BUILD_TLAS_COMPUTE` (default ON, `=0` disables): also routes
/// in-place TLAS rebuilds (already registered in view-heap slots, with no
/// post-build compacted-size query) onto the dedicated `COMPUTE` RT build
/// queue so BLAS + TLAS builds execute back-to-back asynchronously without
/// stalling the graphics queue between them.
#[inline]
fn tlas_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_BUILD_TLAS_COMPUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("LARP_RT_BUILD_TLAS_COMPUTE=0: keeping TLAS builds inline on graphics queue");
        }
        on
    })
}

/// `LARP_RT_BUILD_POSTBUILD_COMPUTE` (default ON, `=0` disables): routes
/// compacted-size BLAS builds (`!j.posts.is_empty()` whose destinations are
/// GPU-owned staging slots) onto the dedicated `COMPUTE` RT build queue.
#[inline]
fn postbuild_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_BUILD_POSTBUILD_COMPUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("LARP_RT_BUILD_POSTBUILD_COMPUTE=0: keeping postbuild BLAS builds inline on graphics queue");
        }
        on
    })
}

/// `LARP_RT_COPY_COMPUTE` (default ON, `=0` disables): routes bottom-level
/// compaction/clone copies (`CopyRaytracingAccelerationStructure`) onto the
/// dedicated `COMPUTE` RT build queue instead of stalling graphics.
#[inline]
pub(super) fn copy_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_COPY_COMPUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("LARP_RT_COPY_COMPUTE=0: keeping RT compaction copies inline on graphics queue");
        }
        on
    })
}

/// Movable builds: BLAS builds (with no post-build asks, or with GPU-owned
/// staging post-build asks when `LARP_RT_BUILD_POSTBUILD_COMPUTE=1`), plus
/// in-place TLAS rebuilds (`LARP_RT_BUILD_TLAS_COMPUTE=1`, default ON).
pub(super) fn movable(jobs: &[super::Job]) -> bool {
    let allow_top = tlas_compute_enabled();
    let allow_posts = postbuild_compute_enabled();
    jobs.iter().all(|j| {
        let posts_ok = j.posts.is_empty()
            || (allow_posts
                && j.posts.iter().all(|&dest| {
                    crate::regions::owned(dest as usize, 8) || crate::pieces::holds(dest, 8)
                }));
        posts_ok && (!j.top || (allow_top && super::is_top_shown_built(j.dest)))
    })
}

/// Number of created `Pending` BLAS compute lists that have not yet launched or dropped.
static PENDING_UNLAUNCHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(crate) fn has_any_work() -> bool {
    if PENDING_UNLAUNCHED.load(Ordering::Acquire) > 0 {
        return true;
    }
    QUEUE.get().and_then(|q| q.as_ref()).is_some_and(|q| {
        let sig = q.signaled.load(Ordering::Acquire);
        sig > 0
            && (sig > q.waited[0].load(Ordering::Acquire)
                || (crate::queues::compute_queue() && sig > q.waited[1].load(Ordering::Acquire)))
    })
}

/// True when the RT build compute queue has signaled work that `queue_idx`
/// has not yet issued a GPU `Wait` on.
#[inline]
pub(crate) fn has_unwaited_on(queue_idx: usize) -> bool {
    QUEUE.get().and_then(|q| q.as_ref()).is_some_and(|q| {
        let sig = q.signaled.load(Ordering::Acquire);
        sig > 0 && sig > q.waited[queue_idx.min(1)].load(Ordering::Acquire)
    })
}

/// A title-queue reader of host acceleration structures (TLAS build, compacted-size build,
/// or AS copy): cut the list before it with a wait on the RT build compute queue if work
/// is already in flight, or mark the list to wait at submission time if another parallel
/// recording thread later records an RT build ahead of this list.
pub(super) fn reader(list: usize) {
    if mode() != COMPUTE {
        return;
    }
    let Some(host) = crate::list::host_list(list as crate::object::This) else { return };
    if host.rt_waits_before() {
        return;
    }
    if has_any_work() {
        if !crate::list::rt_trace_cut(list as crate::object::This) {
            guard(TRACE_UNCUT);
        }
    } else {
        host.rt_wait_before(Vec::new());
    }
}

/// Ensures `queue` waits on all signaled work on the RT build compute queue
/// before executing commands (e.g. `UpdateTileMappings` on sparse RT resources).
pub(crate) fn wait_queue(queue_idx: usize, queue: &ID3D12CommandQueue) {
    if mode() != COMPUTE {
        return;
    }
    let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) else {
        return;
    };
    let value = q.signaled.load(Ordering::Acquire);
    let slot = queue_idx.min(1);
    if value == 0 || value <= q.waited[slot].load(Ordering::Acquire) {
        return;
    }
    // SAFETY: plain fence query.
    if unsafe { q.fence.GetCompletedValue() } >= value {
        q.waited[slot].store(value, Ordering::Release);
        return;
    }
    // SAFETY: our queue and compute build queue's fence at an already-signalled value.
    if let Err(e) = unsafe { queue.Wait(&q.fence, value) } {
        guard(TRACE_EARLY);
        tracing::warn!(error = %e, "LARP_RT_BUILD_QUEUE=compute: wait failed");
    } else {
        q.waited[slot].store(value, Ordering::Release);
    }
}

struct Queue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: Mutex<u64>,
    signaled: AtomicU64,
    /// Highest RT-compute fence value each host title queue (`GRAPHICS`, `COMPUTE`)
    /// has already executed a `Wait` on, avoiding redundant GPU pipeline flushes.
    waited: [AtomicU64; 2],
    /// Highest host queue (`GRAPHICS`, `COMPUTE`) fence value the RT build compute
    /// queue has already executed a `Wait` on.
    waited_src: [AtomicU64; 2],
}

// SAFETY: D3D12 command queues and fences are free-threaded.
unsafe impl Send for Queue {}
unsafe impl Sync for Queue {}

static QUEUE: OnceLock<Option<Queue>> = OnceLock::new();

fn queue() -> Option<&'static Queue> {
    QUEUE
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain D3D12 compute queue and fence creation.
            let made = unsafe {
                host.device
                    .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                        ..Default::default()
                    })
                    .and_then(|q| host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).map(|f| (q, f)))
            };
            match made {
                Ok((queue, fence)) => {
                    crate::host::name(&queue, || "host ray tracing: structure builds (compute)".into());
                    tracing::info!("LARP_RT_BUILD_QUEUE=compute: dedicated compute queue created");
                    Some(Queue {
                        queue,
                        fence,
                        value: Mutex::new(0),
                        signaled: AtomicU64::new(0),
                        waited: [AtomicU64::new(0), AtomicU64::new(0)],
                        waited_src: [AtomicU64::new(0), AtomicU64::new(0)],
                    })
                }
                Err(e) => {
                    tracing::warn!(error = %e, "LARP_RT_BUILD_QUEUE=compute: compute queue creation failed; staying inline");
                    None
                }
            }
        })
        .as_ref()
}

/// Pending compute command list recorded for moved RT builds/copies at a title-list boundary.
pub(crate) struct Pending {
    list: Mutex<Option<HostList>>,
    launched: AtomicBool,
    /// Compute-queue fence value signaled when this list launched (`0` = not yet launched,
    /// `u64::MAX` = dropped without launch). Shared via `Arc` so deferred compactions held
    /// by the compute `HostList` can inspect completion without creating a reference cycle.
    fence: Arc<AtomicU64>,
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !*self.launched.get_mut() {
            self.fence.store(u64::MAX, Ordering::Release);
            PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Shared fence handle for a pending async-compute RT list (no ownership cycle with `Pending`).
pub(super) fn fence_handle(p: &Pending) -> Arc<AtomicU64> {
    Arc::clone(&p.fence)
}

/// Non-blocking check: true iff the compute-queue work for `fence` was launched and has
/// completed on the GPU. Never blocks or waits (safe under `rt::MAP` read locks).
pub(super) fn is_fence_done(fence: &AtomicU64) -> bool {
    let v = fence.load(Ordering::Acquire);
    if v == 0 || v == u64::MAX {
        return false;
    }
    let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) else {
        return false;
    };
    // SAFETY: plain fence query.
    unsafe { q.fence.GetCompletedValue() >= v }
}

/// Non-blocking check: true iff `p`'s async-compute list was launched and has completed on the GPU.
pub(super) fn is_pending_done(p: &Pending) -> bool {
    is_fence_done(&p.fence)
}

struct ThreadEvent(HANDLE);

impl Drop for ThreadEvent {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: owned Win32 event handle created by this thread.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

thread_local! {
    static WAIT_EVENT: Option<ThreadEvent> = unsafe { CreateEventW(None, false, false, None) }.ok().map(ThreadEvent);
}

/// Ensures the compute-queue work for `p` has completed on the GPU so CPU-mapped
/// post-build readback slots written by `p` are visible.
pub(crate) fn wait_pending(p: &Pending) {
    let v = p.fence.load(Ordering::Acquire);
    if v == 0 || v == u64::MAX {
        return;
    }
    let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) else {
        return;
    };
    // SAFETY: plain fence query.
    if unsafe { q.fence.GetCompletedValue() } >= v {
        return;
    }
    WAIT_EVENT.with(|ev| {
        if let Some(ev) = ev {
            // SAFETY: live fence and valid auto-reset event handle; bounded 5s timeout.
            if unsafe { q.fence.SetEventOnCompletion(v, ev.0) }.is_ok() {
                unsafe { WaitForSingleObject(ev.0, 5_000) };
            }
        } else {
            let start = std::time::Instant::now();
            while unsafe { q.fence.GetCompletedValue() } < v && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
        }
    });
}

// SAFETY: `HostList` is accessed exclusively under `list` mutex; D3D12 objects are free-threaded.
unsafe impl Send for Pending {}
unsafe impl Sync for Pending {}

/// Launches and/or wait attached immediately before a title `HostList`.
#[derive(Default, Clone)]
pub(crate) struct Boundary {
    pub(crate) launches: Vec<Arc<Pending>>,
    pub(crate) wait: bool,
    pub(crate) own: Vec<Arc<Pending>>,
}

impl Boundary {
    pub(crate) fn is_empty(&self) -> bool {
        self.launches.is_empty() && !self.wait
    }

    pub(crate) fn clear(&mut self) {
        self.launches.clear();
        self.wait = false;
        self.own.clear();
    }
}

struct IdleList(HostList);
// SAFETY: idle list is unshared until checked out.
unsafe impl Send for IdleList {}

static IDLE: Mutex<Vec<IdleList>> = Mutex::new(Vec::new());
const IDLE_MOST: usize = 32;
static RUNNING: Mutex<VecDeque<(u64, IdleList)>> = Mutex::new(VecDeque::new());
static RUNNING_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn take_list() -> Option<HostList> {
    let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let list = match idle {
        Some(IdleList(list)) => {
            list.open();
            Some(list)
        }
        None => crate::host::host()?.new_list_of(crate::allocators::COMPUTE).ok(),
    }?;
    crate::cardzones::own(&list, "layer: ray tracing BLAS build (async compute)");
    Some(list)
}

pub(super) fn pending_at(after: &HostList) -> Option<Arc<Pending>> {
    let _q = queue()?;
    if let Some(p) = after.rt_last_launch().filter(|p| !p.launched.load(Ordering::Acquire)) {
        return Some(p);
    }
    let list = take_list()?;
    // SAFETY: plain query on our list.
    if unsafe { list.list.GetType() } != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        guard(WRONG_QUEUE);
        return None;
    }
    PENDING_UNLAUNCHED.fetch_add(1, Ordering::AcqRel);
    let p = Arc::new(Pending {
        list: Mutex::new(Some(list)),
        launched: AtomicBool::new(false),
        fence: Arc::new(AtomicU64::new(0)),
    });
    after.rt_launch_before(p.clone());
    Some(p)
}

pub(super) fn with_list<R>(p: &Pending, f: impl FnOnce(&HostList) -> R) -> Option<R> {
    let list = p.list.lock().unwrap_or_else(|e| e.into_inner());
    list.as_ref().map(f)
}

/// Executes launches and/or places the wait at a submission boundary on `queue`.
/// `fences` and `signalled` cover both host queues (`GRAPHICS`, `COMPUTE`) so RT
/// builds wait for earlier sparse `UpdateTileMappings`, inline RT builds, and
/// `counts`/positions writes regardless of which host queue launched them.
pub(crate) fn boundary(
    queue_idx: usize,
    queue: &ID3D12CommandQueue,
    fences: &[ID3D12Fence; 2],
    mark: Option<u64>,
    signalled: [u64; 2],
    b: &Boundary,
) {
    let Some(q) = self::queue() else {
        if !b.launches.is_empty() {
            guard(WRONG_QUEUE);
        }
        return;
    };
    let mut wait_vals = signalled;
    let slot = queue_idx.min(1);
    if let Some(m) = mark {
        wait_vals[slot] = wait_vals[slot].max(m);
    }
    for p in &b.launches {
        launch(q, p, fences, wait_vals);
    }
    if b.wait {
        if b.own.iter().any(|p| !p.launched.load(Ordering::Acquire)) {
            guard(TRACE_EARLY);
        }
        let value = *q.value.lock().unwrap_or_else(|e| e.into_inner());
        if value > 0 && value > q.waited[slot].load(Ordering::Acquire) {
            // SAFETY: plain fence query.
            if unsafe { q.fence.GetCompletedValue() } >= value {
                q.waited[slot].store(value, Ordering::Release);
            } else {
                // SAFETY: our queue and compute build queue's fence at an already-signalled value.
                if let Err(e) = unsafe { queue.Wait(&q.fence, value) } {
                    guard(TRACE_EARLY);
                    tracing::warn!(error = %e, "LARP_RT_BUILD_QUEUE=compute: wait failed");
                } else {
                    q.waited[slot].store(value, Ordering::Release);
                }
            }
        }
    }
    retire(q);
}

fn launch(q: &Queue, p: &Pending, fences: &[ID3D12Fence; 2], wait_vals: [u64; 2]) {
    if p.launched.swap(true, Ordering::AcqRel) {
        return;
    }
    let Some(list) = p.list.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
        return;
    };
    list.close();
    // SAFETY: plain query on our closed list.
    if unsafe { list.list.GetType() } != D3D12_COMMAND_LIST_TYPE_COMPUTE {
        guard(WRONG_QUEUE);
    }
    let mut value = q.value.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: closed compute list; `wait_vals` were signalled on `fences` ahead of this call.
    let sent = (|| -> windows::core::Result<()> {
        unsafe {
            for src in 0..2 {
                if src == crate::queues::COMPUTE && !crate::queues::compute_queue() {
                    continue;
                }
                let target = wait_vals[src];
                if target > 0 && target > q.waited_src[src].load(Ordering::Acquire) {
                    if fences[src].GetCompletedValue() < target {
                        q.queue.Wait(&fences[src], target)?;
                    }
                    q.waited_src[src].store(target, Ordering::Release);
                }
            }
            q.queue.ExecuteCommandLists(&[Some(list.list.clone().into())]);
            q.queue.Signal(&q.fence, *value + 1)
        }
    })();
    if let Err(e) = sent {
        crate::host::fail(format_args!("LARP_RT_BUILD_QUEUE=compute: launch failed ({e})"));
    }
    *value += 1;
    // Publish fence value BEFORE `signaled` and before decrementing `PENDING_UNLAUNCHED`.
    p.fence.store(*value, Ordering::Release);
    q.signaled.store(*value, Ordering::Release);
    PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
    RUNNING.lock().unwrap_or_else(|e| e.into_inner()).push_back((*value, IdleList(list)));
    RUNNING_COUNT.fetch_add(1, Ordering::Release);
}

/// Retires any completed async-compute RT lists (running their deferred post-build
/// CPU writes and recycling their command lists). Safe to call from `larp-land`.
pub(crate) fn retire_completed() {
    if RUNNING_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) {
        retire(q);
    }
}

fn retire(q: &Queue) {
    if RUNNING_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    // SAFETY: plain fence query.
    let done = unsafe { q.fence.GetCompletedValue() };
    let ran: Vec<(u64, IdleList)> = {
        let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        let n = running.iter().take_while(|r| r.0 <= done).count();
        if n > 0 {
            RUNNING_COUNT.fetch_sub(n, Ordering::Release);
        }
        running.drain(..n).collect()
    };
    if ran.is_empty() {
        return;
    }
    let mut reap = crate::host::DeferredReap::default();
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    for (_, IdleList(mut list)) in ran {
        crate::cardzones::landed(crate::queues::COMPUTE, &list, crate::cardzones::Sending::default());
        list.run_writes();
        list.release_owned(&mut reap);
        if idle.len() < IDLE_MOST {
            idle.push(IdleList(list));
        }
    }
    drop(idle);
    reap.flush();
}

/// Fallback if a synchronous submission ever carries RT build boundaries.
pub(crate) fn sync_sent(fence: &ID3D12Fence, value: u64, boundaries: &[(usize, Boundary)]) {
    let Some(q) = queue() else { return };
    let fences = [fence.clone(), fence.clone()];
    for (_, b) in boundaries {
        for p in &b.launches {
            launch(q, p, &fences, [value, 0]);
        }
        if b.wait {
            guard(TRACE_EARLY);
        }
    }
    retire(q);
}
