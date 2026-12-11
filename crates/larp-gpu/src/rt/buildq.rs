//! `LARP_RT_BUILD_QUEUE=compute` (opt-in, off by default): runs movable bottom-level
//! ray-tracing acceleration structure builds/refits/rehydrates on a dedicated
//! `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue so they overlap with graphics work
//! between the build call and the first trace/TLAS/copy reader.
//!
//! When unset/0, every hook is a single cached check with zero overhead.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::HostList;

pub(crate) const OFF: u8 = 0;
pub(crate) const COMPUTE: u8 = 1;

/// `LARP_RT_BUILD_QUEUE`: runs movable bottom-level ray-tracing acceleration
/// structure builds/refits/rehydrates on a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE`
/// queue so they overlap with graphics work between the build call and the first
/// trace/TLAS/copy reader. Default ON (`compute`) when late submissions are active;
/// set `0`/`off` to force inline on the title queue.
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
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
    })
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

/// Movable builds: BLAS builds with no post-build compacted-size query, plus
/// in-place TLAS rebuilds (`LARP_RT_BUILD_TLAS_COMPUTE=1`, default ON).
pub(super) fn movable(jobs: &[super::Job]) -> bool {
    let allow_top = tlas_compute_enabled();
    jobs.iter().all(|j| {
        j.posts.is_empty() && (!j.top || (allow_top && super::is_top_shown_built(j.dest)))
    })
}

/// Number of created `Pending` BLAS compute lists that have not yet launched or dropped.
static PENDING_UNLAUNCHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn has_any_work() -> bool {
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

#[inline]
pub(crate) fn trace_needs_cut(host: &HostList) -> bool {
    mode() == COMPUTE && !host.rt_waits_before() && has_any_work()
}

/// A title-queue reader of host acceleration structures (TLAS build, compacted-size build,
/// or AS copy): cut the list before it with a wait on the RT build compute queue.
pub(super) fn reader(list: usize) {
    if mode() != COMPUTE {
        return;
    }
    let Some(host) = crate::list::host_list(list as crate::object::This) else { return };
    if trace_needs_cut(host) && !crate::list::rt_trace_cut(list as crate::object::This) {
        guard(TRACE_UNCUT);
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

/// Pending compute command list recorded for moved BLAS builds at a title-list boundary.
pub(crate) struct Pending {
    list: Mutex<Option<HostList>>,
    launched: AtomicBool,
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !*self.launched.get_mut() {
            PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
        }
    }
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
    let p = Arc::new(Pending { list: Mutex::new(Some(list)), launched: AtomicBool::new(false) });
    after.rt_launch_before(p.clone());
    Some(p)
}

pub(super) fn with_list<R>(p: &Pending, f: impl FnOnce(&HostList) -> R) -> Option<R> {
    let list = p.list.lock().unwrap_or_else(|e| e.into_inner());
    list.as_ref().map(f)
}

/// Executes launches and/or places the wait at a submission boundary on `queue`.
pub(crate) fn boundary(queue_idx: usize, queue: &ID3D12CommandQueue, fence: &ID3D12Fence, mark: Option<u64>, b: &Boundary) {
    let Some(q) = self::queue() else {
        if !b.launches.is_empty() {
            guard(WRONG_QUEUE);
        }
        return;
    };
    for p in &b.launches {
        launch(q, p, fence, mark);
    }
    if b.wait {
        if b.own.iter().any(|p| !p.launched.load(Ordering::Acquire)) {
            guard(TRACE_EARLY);
        }
        let value = *q.value.lock().unwrap_or_else(|e| e.into_inner());
        let slot = queue_idx.min(1);
        if value > 0 && value > q.waited[slot].load(Ordering::Acquire) {
            // SAFETY: our queue and compute build queue's fence at an already-signalled value.
            if let Err(e) = unsafe { queue.Wait(&q.fence, value) } {
                guard(TRACE_EARLY);
                tracing::warn!(error = %e, "LARP_RT_BUILD_QUEUE=compute: wait failed");
            } else {
                q.waited[slot].store(value, Ordering::Release);
            }
        }
    }
    retire(q);
}

fn launch(q: &Queue, p: &Pending, fence: &ID3D12Fence, mark: Option<u64>) {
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
    // SAFETY: closed compute list; `mark` was signalled on `fence` ahead of this call.
    let sent = (|| -> windows::core::Result<()> {
        unsafe {
            if let Some(m) = mark {
                q.queue.Wait(fence, m)?;
            }
            q.queue.ExecuteCommandLists(&[Some(list.list.clone().into())]);
            q.queue.Signal(&q.fence, *value + 1)
        }
    })();
    if let Err(e) = sent {
        crate::host::fail(format_args!("LARP_RT_BUILD_QUEUE=compute: launch failed ({e})"));
    }
    *value += 1;
    // Publish `signaled` BEFORE decrementing `PENDING_UNLAUNCHED` so `has_any_work()`
    // never observes a gap where both are zero/stale.
    q.signaled.store(*value, Ordering::Release);
    PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
    RUNNING.lock().unwrap_or_else(|e| e.into_inner()).push_back((*value, IdleList(list)));
}

fn retire(q: &Queue) {
    // SAFETY: plain fence query.
    let done = unsafe { q.fence.GetCompletedValue() };
    let ran: Vec<(u64, IdleList)> = {
        let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        let n = running.iter().take_while(|r| r.0 <= done).count();
        running.drain(..n).collect()
    };
    if ran.is_empty() {
        return;
    }
    let mut reap = crate::host::DeferredReap::default();
    let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    for (_, IdleList(mut list)) in ran {
        crate::cardzones::landed(crate::queues::COMPUTE, &list, crate::cardzones::Sending::default());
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
    for (_, b) in boundaries {
        for p in &b.launches {
            launch(q, p, fence, Some(value));
        }
        if b.wait {
            guard(TRACE_EARLY);
        }
    }
    retire(q);
}
