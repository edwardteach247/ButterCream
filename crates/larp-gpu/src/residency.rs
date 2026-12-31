//! Video memory residency priorities (`ID3D12Device1::SetResidencyPriority`,
//! JAXE `64eb9a0` / upstream #1450).
//!
//! Every heap and committed resource starts at `D3D12_RESIDENCY_PRIORITY_NORMAL`.
//! On 8–12 GB cards under WDDM pressure, setting explicit tiers ensures WDDM
//! evicts cold streamed textures (`NORMAL`) and system upload/readback buffers
//! (`LOW`) before paging out hot render targets, depth-stencils, frame-gen
//! surfaces, or card heaps (`HIGH` / `Elevated`).
//!
//! On by default; `LARP_RESIDENCY_PRIORITY=0` (or off/false/no) disables it.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, E_NOINTERFACE, E_NOTIMPL, ERROR_TIMEOUT, HANDLE, WAIT_FAILED};
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT,
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_FLAGS, D3D12_HEAP_TYPE, D3D12_HEAP_TYPE_DEFAULT,
    D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET, D3D12_RESIDENCY_FLAG_NONE, D3D12_RESIDENCY_PRIORITY,
    D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW, D3D12_RESIDENCY_PRIORITY_MINIMUM,
    D3D12_RESIDENCY_PRIORITY_NORMAL,
    ID3D12CommandQueue, ID3D12Device, ID3D12Device1, ID3D12Device3, ID3D12DeviceChild, ID3D12Fence,
    ID3D12Heap, ID3D12Pageable, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// Halfway between `D3D12_RESIDENCY_PRIORITY_NORMAL` (`0x7800_0000`) and
/// `D3D12_RESIDENCY_PRIORITY_HIGH` (`0xA001_0000`). Keeping UAV at `HIGH` and
/// RT/DSV strictly above `HIGH` (`W20A-7`) prevents WDDM from paging out hot
/// writeable surfaces before streamed read-only textures.
const PRIORITY_CRITICAL: D3D12_RESIDENCY_PRIORITY =
    D3D12_RESIDENCY_PRIORITY(0xA101_0000_u32 as i32);
/// Upper ceiling for `+10 MB` residency step bumps (strictly below `MAXIMUM` = `0xC800_0000`).
const PRIORITY_STEP_CAP: u32 = 0xC000_0000;
/// Size quantum (10 MiB) for stepping `>= HIGH` residency priority upward.
const PRIORITY_STEP_BYTES: u64 = 10 * 1024 * 1024;
/// Priority increment per [`PRIORITY_STEP_BYTES`] chunk (64 KiB steps fit 1000+ chunks under cap).
const PRIORITY_STEP_DELTA: u32 = 0x0001_0000;
/// Sub-priority rank within `D3D12_RESIDENCY_PRIORITY_LOW` placing live
/// read-only streamed texture heaps strictly above cold spares (`Low`) and
/// strictly below DLSS/FSR/FG/driver allocations (`Normal`) (`W37-A03` /
/// `02-larpcity #1654`).
const STREAMED_RANK: i32 = 0x8000;
/// Dedicated VRAM cutoff (`7 GiB`): 8 GB+ cards report `>= 7,168 MiB`, while
/// 6 GB and smaller cards stay below so streamed textures are not demoted there.
const STREAMED_FIRST_MIN_MB: u32 = 7 * 1024;

/// A residency tier for a committed resource or heap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Priority {
    /// Hot render targets and depth-stencil surfaces (always strictly above `HIGH`).
    Critical,
    /// Hot UAV surfaces (always `>= HIGH`).
    Elevated,
    /// Default WDDM priority (used to restore demoted heaps without pinning them above streamed textures).
    Normal,
    /// Live read-only streamed texture heaps (`D3D12_RESIDENCY_PRIORITY_LOW | 0x8000`).
    Streamed,
    /// Cold upload/readback buffers and cold idle spare texture heaps.
    Low,
    /// Minimum guaranteed residency priority.
    Minimum,
    /// Non-critical eviction candidate (evicted before `Low`/`Normal` under pressure).
    #[allow(dead_code)]
    Last,
}

impl Priority {
    const fn raw(self) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Self::Critical => PRIORITY_CRITICAL,
            Self::Elevated => D3D12_RESIDENCY_PRIORITY_HIGH,
            Self::Normal => D3D12_RESIDENCY_PRIORITY_NORMAL,
            Self::Streamed => D3D12_RESIDENCY_PRIORITY(D3D12_RESIDENCY_PRIORITY_LOW.0 | STREAMED_RANK),
            Self::Low => D3D12_RESIDENCY_PRIORITY_LOW,
            Self::Minimum | Self::Last => D3D12_RESIDENCY_PRIORITY_MINIMUM,
        }
    }
}

/// Steps `>= HIGH` priorities upward in 10 MiB increments (capped below
/// `MAXIMUM`) so larger RT/DSV/UAV surfaces keep priority under WDDM pressure
/// without exceeding the valid D3D12 range (`W20A-7`).
fn stepped_priority(priority: Priority, bytes: u64) -> D3D12_RESIDENCY_PRIORITY {
    let base = priority.raw().0 as u32;
    let high = D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32;
    if base < high {
        return priority.raw();
    }
    let steps = (bytes / PRIORITY_STEP_BYTES).min(64) as u32;
    let bumped = base.saturating_add(steps.saturating_mul(PRIORITY_STEP_DELTA));
    D3D12_RESIDENCY_PRIORITY(bumped.min(PRIORITY_STEP_CAP) as i32)
}

/// Never demotes an already-assigned priority (`W20A-7`), except when
/// `stale_demote` is explicitly requested to lower a replaced or stale RT/heap
/// to `D3D12_RESIDENCY_PRIORITY_MINIMUM` (`09-darner daa6ec58`).
#[inline]
fn never_demote_unless_stale(
    current: D3D12_RESIDENCY_PRIORITY,
    requested: D3D12_RESIDENCY_PRIORITY,
    stale_demote: bool,
) -> D3D12_RESIDENCY_PRIORITY {
    if stale_demote && requested == D3D12_RESIDENCY_PRIORITY_MINIMUM {
        return requested;
    }
    if (requested.0 as u32) < (current.0 as u32) {
        current
    } else {
        requested
    }
}

#[cfg(test)]
#[inline]
fn never_demote(current: D3D12_RESIDENCY_PRIORITY, requested: D3D12_RESIDENCY_PRIORITY) -> D3D12_RESIDENCY_PRIORITY {
    never_demote_unless_stale(current, requested, false)
}

/// Stage 0 counter: `>= HIGH` priority calls issued with `W20A-7` stepping.
static HIGH_STEPPED: AtomicU64 = AtomicU64::new(0);

/// Cleared once the runtime says it lacks `ID3D12Device1` or `SetResidencyPriority`.
static SUPPORTED: AtomicBool = AtomicBool::new(true);
/// Cleared once the runtime says it lacks `ID3D12Device3` or `EnqueueMakeResident`.
static ENQUEUE_SUPPORTED: AtomicBool = AtomicBool::new(true);

/// Default ON at or below 4 GiB VRAM and above 9 GiB VRAM, default OFF strictly in
/// `4,097..=9,216 MiB` (`LARP_ENQUEUE_RESIDENT=0|1` overrides): background heap warmers
/// (`larp-texheap-warm`, `larp-heap-warm`) create heaps with
/// `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT` and page them into VRAM off-thread via
/// `ID3D12Device3::EnqueueMakeResident`, keeping residency refcount == 1 while preventing
/// 50–90 ms WDDM lazy-paging stalls in `ExecuteCommandLists`. In the `4,097..=9,216 MiB`
/// band (`8 GB` Blackwell/Pascal), pinning empty spares resident synchronously on the
/// shared paging fence doubled `compact_backoff_skips` and hurt `create_heap` /
/// `dstorage_wait` (`7-for-7` cross-arch win with `=0`). At `<= 4 GiB` (`3 GB` Maxwell,
/// `own_mb=3017`), off-thread pre-warming stayed a `6-for-6` zero-overlap win (`+14.3%`
/// Motion, `-51.5 ms` p95, `+0.69` PM>=20ms, `-13.5 s` slow `CardWait`).
pub(crate) fn enqueue_resident_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_ENQUEUE_RESIDENT").ok();
        let own_mb = crate::vendor::own_mb();
        let on = on_by_card_band(
            asked.as_deref(),
            own_mb,
            ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            ENQUEUE_RESIDENT_SMALL_CARD_MB,
        );
        tracing::info!(
            on,
            own_mb,
            low_exempt_mb = ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            threshold_mb = ENQUEUE_RESIDENT_SMALL_CARD_MB,
            "residency: off-thread EnqueueMakeResident heap pre-warming (LARP_ENQUEUE_RESIDENT)"
        );
        on
    })
}

struct ResidencyFence {
    fence: ID3D12Fence,
    next: std::sync::atomic::AtomicU64,
}
// SAFETY: `ID3D12Fence` is free-threaded.
unsafe impl Send for ResidencyFence {}
unsafe impl Sync for ResidencyFence {}

fn residency_fence(device: &ID3D12Device) -> Option<&'static ResidencyFence> {
    static FENCE: OnceLock<Option<ResidencyFence>> = OnceLock::new();
    FENCE
        .get_or_init(|| {
            // SAFETY: plain fence creation on live device.
            let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
            Some(ResidencyFence {
                fence,
                next: std::sync::atomic::AtomicU64::new(0),
            })
        })
        .as_ref()
}

struct ThreadEvent(HANDLE);
impl Drop for ThreadEvent {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: owned Win32 event handle.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

thread_local! {
    static RESIDENT_EVENT: Option<ThreadEvent> = unsafe { CreateEventW(None, false, false, None) }.ok().map(ThreadEvent);
}

/// Creates a heap off the critical path and pages it into VRAM via
/// `ID3D12Device3::EnqueueMakeResident` before returning (so foreground
/// `ExecuteCommandLists` never hits a 50–90 ms WDDM residency stall and the
/// heap's residency refcount stays at exactly 1). Falls back transparently to
/// synchronous `CreateHeap` if `LARP_ENQUEUE_RESIDENT=0` or `ID3D12Device3` is
/// unavailable.
pub(crate) fn create_resident_heap(
    device: &ID3D12Device,
    desc: &D3D12_HEAP_DESC,
    priority: Option<Priority>,
) -> windows::core::Result<ID3D12Heap> {
    if enqueue_resident_enabled()
        && ENQUEUE_SUPPORTED.load(Ordering::Relaxed)
        && let Ok(device3) = device.cast::<ID3D12Device3>()
        && let Some(rf) = residency_fence(device)
    {
        let mut nr_desc = *desc;
        nr_desc.Flags |= D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT;
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: valid heap desc on live device.
        let made = unsafe { device.CreateHeap(&nr_desc, &mut heap) };
        if let Ok(()) = made
            && let Some(h) = heap
        {
            if let Some(p) = priority {
                set_heap(device, &h, p);
            }
            if let Ok(pageable) = h.cast::<ID3D12Pageable>() {
                let target = rf.next.fetch_add(1, Ordering::AcqRel) + 1;
                let objs = [Some(pageable)];
                // SAFETY: live device3, pageable, and fence.
                match unsafe {
                    device3.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &objs, &rf.fence, target)
                } {
                    Ok(()) => {
                        // Wait on this background warmer thread so the heap is
                        // 100% resident in VRAM before any foreground list uses it.
                        if crate::host::fence_completed_value(&rf.fence) < target {
                            RESIDENT_EVENT.with(|ev| {
                                if let Some(ev) = ev
                                    && unsafe { rf.fence.SetEventOnCompletion(target, ev.0) }.is_ok()
                                {
                                    unsafe { WaitForSingleObject(ev.0, 10_000) };
                                } else {
                                    let t0 = std::time::Instant::now();
                                    while crate::host::fence_completed_value(&rf.fence) < target
                                        && t0.elapsed().as_secs() < 10
                                    {
                                        std::thread::yield_now();
                                    }
                                }
                            });
                        }
                        return Ok(h);
                    }
                    Err(e) if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE => {
                        if ENQUEUE_SUPPORTED.swap(false, Ordering::Relaxed) {
                            tracing::info!(error = %e, "residency: EnqueueMakeResident unsupported; falling back to CreateHeap");
                        }
                        // Drop the non-resident heap and fall through to standard CreateHeap.
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain D3D12 CreateHeap on live device.
    unsafe { device.CreateHeap(desc, &mut heap)? };
    let h = heap.ok_or_else(windows::core::Error::empty)?;
    if let Some(p) = priority {
        set_heap(device, &h, p);
    }
    Ok(h)
}

// ----- Asynchronous residency for committed read-only textures (W10C-1) -----
//
// Ported from larp-amd 4.7.3 `paging.rs` (iPixzl/larp `a0267cf`,
// `L5-thanos-doomsday` `8f378041`, `L6-extrasousacy` `da2b12ed`, GPL-3.0-or-later).
// Committed read-only default-heap textures (`(flags & 0x7) == 0`) are created
// with `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT` on native Windows and queued onto
// `ID3D12Device3::EnqueueMakeResident` with one dedicated fence per in-flight
// enqueue (the paging queue need not signal fences in order). `gate`
// inserts a GPU `ID3D12CommandQueue::Wait` once per queue before submission.
// Default ON; `LARP_ASYNC_RESIDENT=0` (or off/false/no) disables.

struct PagingFence {
    device: usize,
    fence: ID3D12Fence,
    value: u64,
}

const WAITED_INLINE: usize = 8;

/// Inline set of command-queue raw pointers that already waited on a pending
/// paging fence (avoids per-texture `Vec` heap allocation for the 2-5 host queues).
#[derive(Default)]
struct WaitedQueues {
    inline: [usize; WAITED_INLINE],
    len: u8,
    overflow: Vec<usize>,
}

impl WaitedQueues {
    #[inline]
    fn contains(&self, key: usize) -> bool {
        self.inline[..self.len as usize].contains(&key) || self.overflow.contains(&key)
    }

    #[inline]
    fn insert(&mut self, key: usize) {
        if self.contains(key) {
            return;
        }
        let n = self.len as usize;
        if n < WAITED_INLINE {
            self.inline[n] = key;
            self.len += 1;
        } else {
            self.overflow.push(key);
        }
    }
}

/// Lock-free per-queue high-watermark cache of the latest `ASYNC_STATE` generation
/// waited on by each long-lived host queue. Slots are assigned once under
/// `ASYNC_PAGING` (never reassigned to another pointer), so readers are wait-free.
struct QueueGateCache {
    keys: [AtomicUsize; WAITED_INLINE],
    gens: [AtomicU64; WAITED_INLINE],
}

impl QueueGateCache {
    const fn new() -> Self {
        Self {
            keys: [const { AtomicUsize::new(0) }; WAITED_INLINE],
            gens: [const { AtomicU64::new(0) }; WAITED_INLINE],
        }
    }

    #[inline]
    fn is_gated(&self, key: usize, epoch: u64) -> bool {
        for i in 0..WAITED_INLINE {
            let k = self.keys[i].load(Ordering::Acquire);
            if k == 0 {
                return false;
            }
            if k == key {
                return self.gens[i].load(Ordering::Acquire) >= epoch;
            }
        }
        false
    }

    /// Must be called while holding `ASYNC_PAGING`.
    #[inline]
    fn mark_locked(&self, key: usize, epoch: u64) {
        if key == 0 {
            return;
        }
        for i in 0..WAITED_INLINE {
            let k = self.keys[i].load(Ordering::Relaxed);
            if k == key {
                self.gens[i].store(epoch, Ordering::Release);
                return;
            }
            if k == 0 {
                self.gens[i].store(epoch, Ordering::Relaxed);
                self.keys[i].store(key, Ordering::Release);
                return;
            }
        }
    }
}

/// Retains the COM resource until its paging fence signals so concurrent
/// title-side destruction cannot race with an in-flight `EnqueueMakeResident`.
struct PendingTexture {
    device: usize,
    resource: ID3D12Resource,
    fence: ID3D12Fence,
    value: u64,
    waited: WaitedQueues,
}

struct AsyncPaging {
    free: Vec<PagingFence>,
    pending: Vec<PendingTexture>,
    epoch: u64,
}

// SAFETY: D3D12 resources and fences are free-threaded.
unsafe impl Send for AsyncPaging {}

struct AsyncDevice(Option<ID3D12Device3>);
// SAFETY: `ID3D12Device3` is free-threaded.
unsafe impl Send for AsyncDevice {}
// SAFETY: `ID3D12Device3` is free-threaded.
unsafe impl Sync for AsyncDevice {}

static ASYNC_DEVICE: OnceLock<AsyncDevice> = OnceLock::new();
static ASYNC_PAGING: Mutex<AsyncPaging> = Mutex::new(AsyncPaging { free: Vec::new(), pending: Vec::new(), epoch: 0 });
/// `0` when `AsyncPaging::pending` is empty; otherwise the nonzero monotonic
/// generation of the most recently pushed pending texture. Lets [`gate`]
/// return without locking when idle or when the queue already waited on `gen`.
static ASYNC_STATE: AtomicU64 = AtomicU64::new(0);
static WAITED_QUEUES: QueueGateCache = QueueGateCache::new();
/// Periodic non-blocking prune cadence when a single queue keeps hitting `WAITED_QUEUES`.
static PRUNE_SKIP: AtomicU64 = AtomicU64::new(0);
/// `[enqueued, refused, cpu_waits, queue_waits]`.
static ASYNC_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Set after a bounded paging fence wait times out; pauses new async paging
/// enqueues until `AsyncPaging::pending` drains (`57-larp-more-better af6892c`).
static PAGING_BACKOFF: AtomicBool = AtomicBool::new(false);
const SETTLE_WAIT: Duration = Duration::from_millis(50);
const GATE_WAIT: Duration = Duration::from_secs(2);
const PAGING_FALLBACK_POLL: Duration = Duration::from_millis(1);

thread_local! {
    static PAGING_EVENT: Option<HANDLE> =
        // SAFETY: unnamed auto-reset event intentionally left open so a late
        // fence signal after timeout can never hit a closed/reused handle.
        unsafe { CreateEventW(None, false, false, None) }.ok();
}

#[inline]
fn may_page_async(room: Option<u64>, backing_off: bool) -> bool {
    !backing_off && room != Some(0)
}

#[inline]
fn admits_async_paging() -> bool {
    may_page_async(crate::cardmem::room().1, PAGING_BACKOFF.load(Ordering::Acquire))
}

/// Derives a consistent device identity key from any D3D12 device child via
/// `ID3D12DeviceChild::GetDevice`.
fn device_key_of(child: &ID3D12DeviceChild) -> Option<usize> {
    let mut dev: Option<ID3D12Device> = None;
    // SAFETY: live D3D12 device child; out pointer receives an owning AddRef.
    unsafe { child.GetDevice(&mut dev) }
        .ok()
        .and(dev)
        .map(|d| d.as_raw() as usize)
}

/// Returns `true` only when the queue's owning device matches the pending
/// residency entry's device; mismatch or missing key fails closed to CPU wait.
#[inline]
fn gate_uses_queue_wait(queue_dev_key: Option<usize>, pending_device: usize) -> bool {
    queue_dev_key == Some(pending_device)
}

fn async_paging() -> std::sync::MutexGuard<'static, AsyncPaging> {
    ASYNC_PAGING.lock().unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn next_paging_value(prev: u64) -> Option<u64> {
    prev.checked_add(1).filter(|&v| v != u64::MAX)
}

#[inline]
fn can_recycle_fence(completed: u64, target: u64) -> bool {
    completed >= target && completed != u64::MAX
}

#[inline]
fn pending_completed(completed: u64, target: u64) -> bool {
    target != 0 && can_recycle_fence(completed, target)
}

#[inline]
fn should_enable_async_resident(
    env_on: bool,
    on_wine: bool,
    null_exec: bool,
    enqueue_supported: bool,
) -> bool {
    env_on && !on_wine && !null_exec && enqueue_supported
}

fn async_resident_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_ASYNC_RESIDENT").ok();
        let on = flag_on(asked.as_deref());
        tracing::info!(
            on,
            "residency: async EnqueueMakeResident for committed read-only textures (LARP_ASYNC_RESIDENT)"
        );
        on
    })
}

/// Strictly allows default-heap committed textures with no RT (`0x1`),
/// depth-stencil (`0x2`), or UAV (`0x4`) resource flags.
#[inline]
pub(crate) fn async_texture_eligible(heap_type: D3D12_HEAP_TYPE, flags: u32) -> bool {
    heap_type == D3D12_HEAP_TYPE_DEFAULT && (flags & 0x7) == 0
}

/// Returns `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT` when async texture residency is
/// active on native Windows with `ID3D12Device3` (caller MUST pass the created
/// texture to [`enqueue_texture`] before publishing it), else `D3D12_HEAP_FLAG_NONE`.
pub(crate) fn async_texture_heap_flag(device: &ID3D12Device) -> D3D12_HEAP_FLAGS {
    let paging = ASYNC_DEVICE.get_or_init(|| {
        if crate::host::on_wine() || !async_resident_enabled() {
            return AsyncDevice(None);
        }
        AsyncDevice(
            device
                .cast::<ID3D12Device3>()
                .map_err(|err| {
                    tracing::info!(
                        %err,
                        "residency: ID3D12Device3 unavailable; using synchronous committed texture residency"
                    );
                })
                .ok(),
        )
    });
    if should_enable_async_resident(
        paging.0.is_some(),
        crate::host::on_wine(),
        crate::draw::is_null_exec(),
        ENQUEUE_SUPPORTED.load(Ordering::Relaxed),
    ) && admits_async_paging()
    {
        D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT
    } else {
        D3D12_HEAP_FLAG_NONE
    }
}

/// Hands `resource` (created with `D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT`) to the
/// paging queue. Returns `false` if rejected so the caller drops it and falls
/// back to a synchronous resident `CreateCommittedResource3`.
pub(crate) fn enqueue_texture(device: &ID3D12Device, resource: &ID3D12Resource) -> bool {
    if !ENQUEUE_SUPPORTED.load(Ordering::Relaxed) || !admits_async_paging() {
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    let Ok(pageable) = resource.cast::<ID3D12Pageable>() else {
        return false;
    };
    let Some(AsyncDevice(Some(paging_device))) = ASYNC_DEVICE.get() else {
        return false;
    };
    let device_key = device_key_of(resource).unwrap_or_else(|| device.as_raw() as usize);
    let mut retired = Vec::new();
    let free = {
        let mut p = async_paging();
        if p.free.is_empty() && !p.pending.is_empty() {
            prune_async(&mut p, &mut retired);
        }
        p.free
            .iter()
            .rposition(|f| f.device == device_key)
            .map(|i| p.free.swap_remove(i))
    };
    drop(retired);
    let mut f = match free {
        Some(f) => f,
        // SAFETY: plain fence creation on live device.
        None => match unsafe { device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) } {
            Ok(fence) => PagingFence { device: device_key, fence, value: 0 },
            Err(_) => {
                ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                return false;
            }
        },
    };
    let Some(value) = next_paging_value(f.value) else {
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        return false;
    };
    // SAFETY: live device3, pageable, and dedicated fence not shared with any
    // other in-flight enqueue; caller has not published `resource` yet.
    let asked = unsafe {
        paging_device.EnqueueMakeResident(
            D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET,
            &[Some(pageable)],
            &f.fence,
            value,
        )
    };
    let mut p = async_paging();
    if let Err(e) = asked {
        p.free.push(f);
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE {
            ENQUEUE_SUPPORTED.store(false, Ordering::Relaxed);
        }
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::info!(
                error = %e,
                "residency: EnqueueMakeResident refused; falling back to synchronous texture residency (said once)"
            );
        }
        return false;
    }
    f.value = value;
    // If WDDM already completed residency synchronously, recycle the fence without
    // bumping `ASYNC_STATE`, retaining a COM ref, or waking `gate`.
    // SAFETY: plain fence completion query (`u64::MAX` once the device is removed).
    let completed = unsafe { f.fence.GetCompletedValue() };
    if completed == u64::MAX {
        ASYNC_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    if completed >= value {
        if can_recycle_fence(completed, value) {
            p.free.push(f);
        }
        ASYNC_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        return true;
    }
    p.epoch = p.epoch.wrapping_add(1).max(1);
    p.pending.push(PendingTexture {
        device: device_key,
        resource: resource.clone(),
        fence: f.fence,
        value,
        waited: WaitedQueues::default(),
    });
    ASYNC_STATE.store(p.epoch, Ordering::Release);
    ASYNC_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    true
}

fn prune_async(p: &mut AsyncPaging, retired: &mut Vec<ID3D12Resource>) {
    let mut i = 0;
    while i < p.pending.len() {
        // `fence_completed_value` maps `u64::MAX` (device removed) to `0`, and
        // `pending_completed` also rejects `target == 0` so lost devices never
        // retire in-flight resources, recycle fences, or clear `ASYNC_STATE`.
        let completed = crate::host::fence_completed_value(&p.pending[i].fence);
        if pending_completed(completed, p.pending[i].value) {
            let done = p.pending.swap_remove(i);
            retired.push(done.resource);
            p.free.push(PagingFence { device: done.device, fence: done.fence, value: done.value });
        } else {
            i += 1;
        }
    }
    if p.pending.is_empty() {
        PAGING_BACKOFF.store(false, Ordering::Release);
        ASYNC_STATE.store(0, Ordering::Release);
    }
}

/// Inserts a GPU `queue.Wait` for every still-pending async texture residency
/// that `queue` has not already waited on. If a queue wait cannot be placed and
/// the bounded [`GATE_WAIT`] CPU fallback fails (timeout or device removal),
/// returns `Err` so the caller can abort submission.
#[inline]
pub(crate) fn gate(queue: &ID3D12CommandQueue) -> windows::core::Result<()> {
    let epoch = ASYNC_STATE.load(Ordering::Acquire);
    if epoch == 0 {
        return Ok(());
    }
    gate_queue_slow(queue, epoch)
}

#[cold]
fn gate_queue_slow(queue: &ID3D12CommandQueue, seen_gen: u64) -> windows::core::Result<()> {
    let key = queue.as_raw() as usize;
    if WAITED_QUEUES.is_gated(key, seen_gen) {
        // Still try-prune periodically so a completed resource is never pinned
        // indefinitely if only one queue remains active.
        if (PRUNE_SKIP.fetch_add(1, Ordering::Relaxed) & 63) == 0 {
            let mut retired = Vec::new();
            if let Ok(mut p) = ASYNC_PAGING.try_lock()
                && !p.pending.is_empty()
            {
                prune_async(&mut p, &mut retired);
            }
            drop(retired);
        }
        return Ok(());
    }
    let queue_dev_key = device_key_of(queue);
    let mut retired = Vec::new();
    let mut fallback = Vec::new();
    {
        let mut p = async_paging();
        prune_async(&mut p, &mut retired);
        let cur_epoch = p.epoch;
        for e in &mut p.pending {
            if e.waited.contains(key) {
                continue;
            }
            if !gate_uses_queue_wait(queue_dev_key, e.device) {
                fallback.push((e.fence.clone(), e.value));
                ASYNC_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        queue_device = ?queue_dev_key,
                        pending_device = e.device,
                        "residency: device key mismatch in gate; falling back to CPU wait (said once)"
                    );
                }
                continue;
            }
            // SAFETY: live command queue and paging fence on the same device.
            match unsafe { queue.Wait(&e.fence, e.value) } {
                Ok(()) => {
                    e.waited.insert(key);
                    ASYNC_COUNTS[3].fetch_add(1, Ordering::Relaxed);
                }
                Err(err) => {
                    fallback.push((e.fence.clone(), e.value));
                    ASYNC_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicBool = AtomicBool::new(false);
                    if !SAID.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            error = %err,
                            "residency: queue.Wait failed for async texture residency; falling back to CPU wait (said once)"
                        );
                    }
                }
            }
        }
        if !p.pending.is_empty() && fallback.is_empty() && cur_epoch != 0 {
            WAITED_QUEUES.mark_locked(key, cur_epoch);
        }
    }
    let mut result = Ok(());
    if !fallback.is_empty() {
        let deadline = Instant::now() + GATE_WAIT;
        for (fence, value) in fallback {
            if let Err(err) = wait_for(&fence, value, deadline) {
                result = Err(err);
                break;
            }
        }
    }
    drop(retired);
    result
}

#[derive(Clone)]
pub(crate) struct PublicationFence {
    fence: ID3D12Fence,
    value: u64,
}

// SAFETY: `ID3D12Fence` is free-threaded.
unsafe impl Send for PublicationFence {}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Publication {
    Ready,
    Waiting,
    Lost,
}

impl PublicationFence {
    #[inline(never)]
    pub(crate) fn status(&self) -> Publication {
        // SAFETY: plain fence query on a live fence.
        match unsafe { self.fence.GetCompletedValue() } {
            u64::MAX => Publication::Lost,
            value if value >= self.value => Publication::Ready,
            _ => Publication::Waiting,
        }
    }
}

/// Ensures `resource` is resident before publishing an SRV/UAV into a descriptor
/// slot (`57-larp-more-better af6892c`). Returns `Ok(())` when resident,
/// `Err(Some(fence))` when still paging (nonblocking, backed off, or timed out
/// after [`SETTLE_WAIT`]), or `Err(None)` on device removal.
#[inline]
pub(crate) fn settle(resource: &ID3D12Resource, nonblocking: bool) -> Result<(), Option<PublicationFence>> {
    if ASYNC_STATE.load(Ordering::Acquire) == 0 {
        return Ok(());
    }
    settle_pending(resource, nonblocking)
}

#[inline(never)]
fn settle_pending(resource: &ID3D12Resource, nonblocking: bool) -> Result<(), Option<PublicationFence>> {
    let mut retired = Vec::new();
    let key = resource.as_raw() as usize;
    let waits: Vec<_> = {
        let mut p = async_paging();
        let waits = p
            .pending
            .iter()
            .filter(|e| e.resource.as_raw() as usize == key)
            .map(|e| PublicationFence { fence: e.fence.clone(), value: e.value })
            .collect();
        prune_async(&mut p, &mut retired);
        waits
    };
    drop(retired);
    let mut deadline = None;
    for wait in waits {
        match wait.status() {
            Publication::Ready => continue,
            Publication::Lost => return Err(None),
            Publication::Waiting => {}
        }
        if !nonblocking && !PAGING_BACKOFF.load(Ordering::Acquire) {
            ASYNC_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            let _zone = larp_tracy::zone!("residency: a view waits for its texture");
            let deadline = *deadline.get_or_insert_with(|| Instant::now() + SETTLE_WAIT);
            if wait_for(&wait.fence, wait.value, deadline).is_ok() {
                continue;
            }
            if wait.status() == Publication::Lost {
                return Err(None);
            }
        }
        return Err(Some(wait));
    }
    Ok(())
}

#[inline(never)]
fn wait_for(fence: &ID3D12Fence, value: u64, deadline: Instant) -> windows::core::Result<()> {
    let _note = crate::stall::doing(crate::stall::Doing::CardWait, value);
    let result = wait_until(
        value,
        deadline,
        // SAFETY: query a live fence.
        || unsafe { fence.GetCompletedValue() },
        // SAFETY: live fence; the event handle stays open after a timeout.
        |event| unsafe { fence.SetEventOnCompletion(value, event) },
    );
    if let Err(error) = &result
        && error.code() == ERROR_TIMEOUT.to_hresult()
    {
        let p = async_paging();
        let first = !p.pending.is_empty() && !PAGING_BACKOFF.swap(true, Ordering::AcqRel);
        drop(p);
        if first {
            tracing::warn!(value, "residency: paging fence timed out; pausing async paging until the queue drains");
        }
    }
    result
}

/// Heartbeat slice for paging waits: counts waits that outlive one beat so
/// VRAM pressure tracking can inspect [`paging_stalls`] without taking locks
/// inside a descriptor-heap or submission wait (`82-cal 4bb9eca`, vodka#4608).
const BEAT: Duration = Duration::from_millis(50);
const STALL_LOG_EVERY_MS: u64 = 1_000;
static STALLS: AtomicU64 = AtomicU64::new(0);
static LAST_STALL_LOG_MS: AtomicU64 = AtomicU64::new(0);

/// Number of paging waits that have outlived one 50 ms [`BEAT`].
pub(crate) fn paging_stalls() -> u64 {
    STALLS.load(Ordering::Relaxed)
}

/// Whether a paging stall at/past VRAM target sheds VRAM immediately and triggers
/// an urgent empty card-heap trim (`LARP_PAGING_SHED`, default ON unless `0`).
pub(crate) fn paging_shed_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = flag_on(std::env::var("LARP_PAGING_SHED").ok().as_deref());
        tracing::info!(on, "residency: shed VRAM after paging stall (LARP_PAGING_SHED)");
        on
    })
}

fn note_paging_stall_drain(value: u64, began: Instant, result: &windows::core::Result<()>) {
    let now_ms = crate::host::now_ms();
    let prev = LAST_STALL_LOG_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) < STALL_LOG_EVERY_MS
        || LAST_STALL_LOG_MS
            .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    tracing::info!(
        value,
        waited_ms = began.elapsed().as_millis() as u64,
        stalls = paging_stalls(),
        timed_out = result.is_err(),
        "residency: paging wait outlived 50 ms beat"
    );
}

#[inline(never)]
fn wait_until(
    value: u64,
    deadline: Instant,
    completed: impl FnMut() -> u64,
    register: impl FnOnce(HANDLE) -> windows::core::Result<()>,
) -> windows::core::Result<()> {
    let began = Instant::now();
    let mut stalled = false;
    let res = wait_until_with(
        value,
        deadline,
        Instant::now,
        BEAT,
        completed,
        register,
        |handle, timeout_ms| {
            // SAFETY: the TLS event handle stays open through this wait.
            unsafe { WaitForSingleObject(handle, timeout_ms) != WAIT_FAILED }
        },
        std::thread::sleep,
        || {
            stalled = true;
            STALLS.fetch_add(1, Ordering::Relaxed);
        },
    );
    if stalled {
        note_paging_stall_drain(value, began, &res);
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn wait_until_with(
    value: u64,
    deadline: Instant,
    now: impl Fn() -> Instant,
    beat: Duration,
    mut completed: impl FnMut() -> u64,
    register: impl FnOnce(HANDLE) -> windows::core::Result<()>,
    mut wait_event: impl FnMut(HANDLE, u32) -> bool,
    mut sleep_poll: impl FnMut(Duration),
    mut on_stall: impl FnMut(),
) -> windows::core::Result<()> {
    let mut done = completed();
    let began = now();
    let mut stalled = false;
    if done < value && began < deadline {
        let mut event = PAGING_EVENT.with(|event| *event).filter(|&event| register(event).is_ok());
        let mut spins = 32;
        while done < value {
            let cur = now();
            let left = deadline.saturating_duration_since(cur);
            if left.is_zero() {
                break;
            }
            let slice = left.min(beat);
            if let Some(handle) = event {
                let rem_ms = slice.as_millis().clamp(1, u128::from(u32::MAX - 1)) as u32;
                if !wait_event(handle, rem_ms) {
                    event = None;
                }
            } else if spins > 0 {
                spins -= 1;
                std::hint::spin_loop();
            } else {
                sleep_poll(slice.min(PAGING_FALLBACK_POLL));
            }
            done = completed();
            if !stalled && done < value && now().saturating_duration_since(began) >= beat {
                stalled = true;
                on_stall();
            }
        }
    }
    if done < value {
        done = completed();
    }
    match done {
        u64::MAX => Err(DXGI_ERROR_DEVICE_REMOVED.into()),
        done if done >= value => Ok(()),
        _ => Err(ERROR_TIMEOUT.to_hresult().into()),
    }
}

/// `[enqueued, refused, cpu_waits, queue_waits]` since startup.
#[allow(dead_code)]
pub(crate) fn async_counts() -> [u64; 4] {
    ASYNC_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

fn flag_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        v != "0"
            && !v.eq_ignore_ascii_case("off")
            && !v.eq_ignore_ascii_case("false")
            && !v.eq_ignore_ascii_case("no")
    })
}

/// Dedicated VRAM lower exemption (4 GiB) and upper cutoff (12.5 GiB): cards
/// strictly inside `4,097..=12,800 MiB` default `LARP_RESIDENCY_PRIORITY` off
/// (`05-larp-dilih`). Ultra-low-VRAM cards (`<= 4,096 MiB`, e.g. 3 GB Maxwell)
/// default ON because raising hot RT/DSV/FG/slab priorities above streamed
/// textures beat default across all regimes (`OFF`: `+6.4% PM`, `5/5` quintiles,
/// `h4 -12.0%`; `1,282`/`1,536` `+0.36..+0.98 PM`; `vg12 3/3 PASS`). Explicit
/// `LARP_RESIDENCY_PRIORITY=0|1` overrides.
const RESIDENCY_LOW_EXEMPT_MB: u32 = 4_096;
const SMALL_CARD_MB: u32 = 12_800;

/// Dedicated VRAM lower exemption (4 GiB) and upper cutoff (9 GiB): cards
/// strictly inside `4,097..=9,216 MiB` default `LARP_ENQUEUE_RESIDENT` off
/// because synchronous `EnqueueMakeResident` on empty spare heaps increases
/// `compact_backoff_skips`, `create_heap`, and `dstorage_wait` (`7-for-7`
/// across 8 GB Blackwell & Pascal). Ultra-low-VRAM cards (`<= 4,096 MiB`, e.g.
/// 3 GB Maxwell) keep it default ON (`6-for-6` zero-overlap win). Explicit
/// `LARP_ENQUEUE_RESIDENT=0|1` overrides.
const ENQUEUE_RESIDENT_LOW_EXEMPT_MB: u32 = 4_096;
const ENQUEUE_RESIDENT_SMALL_CARD_MB: u32 = 9_216;

fn on_by_card_band(
    asked: Option<&str>,
    own_mb: u32,
    low_exempt_mb: u32,
    threshold_mb: u32,
) -> bool {
    match asked.map(str::trim) {
        Some("") | None => own_mb == 0 || own_mb <= low_exempt_mb || own_mb > threshold_mb,
        Some(v) => flag_on(Some(v)),
    }
}

fn on_by_card_threshold(asked: Option<&str>, own_mb: u32, threshold_mb: u32) -> bool {
    match asked.map(str::trim) {
        Some("") | None => own_mb == 0 || own_mb > threshold_mb,
        Some(v) => flag_on(Some(v)),
    }
}

fn on_by_card(asked: Option<&str>, own_mb: u32) -> bool {
    on_by_card_band(asked, own_mb, RESIDENCY_LOW_EXEMPT_MB, SMALL_CARD_MB)
}

fn env_flag() -> Option<&'static str> {
    static ENV: OnceLock<Option<String>> = OnceLock::new();
    ENV.get_or_init(|| std::env::var("LARP_RESIDENCY_PRIORITY").ok()).as_deref()
}

fn explicitly_off() -> bool {
    env_flag().is_some_and(|v| !flag_on(Some(v)))
}

/// Whether residency priorities are enabled (`LARP_RESIDENCY_PRIORITY`:
/// default on above 12.5 GiB VRAM, default off at or below 12.5 GiB).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = env_flag();
        let own_mb = crate::vendor::own_mb();
        let on = on_by_card(asked, own_mb);
        tracing::info!(
            on,
            own_mb,
            low_exempt_mb = RESIDENCY_LOW_EXEMPT_MB,
            threshold_mb = SMALL_CARD_MB,
            "residency: card memory priorities by kind (LARP_RESIDENCY_PRIORITY)"
        );
        on
    })
}

fn prioritize_committed_for(
    budget: Option<u64>,
    sharing: impl FnOnce() -> bool,
    own_mb: u32,
) -> bool {
    let ultra_low = own_mb > 0 && own_mb <= RESIDENCY_LOW_EXEMPT_MB;
    budget.is_some_and(|b| b != 0) && (ultra_low || !sharing())
}

#[cfg(test)]
fn prioritize_committed(budget: Option<u64>, sharing: impl FnOnce() -> bool) -> bool {
    prioritize_committed_for(budget, sharing, 12_288)
}

fn texture_tier(flags: u32) -> Option<Priority> {
    const ALLOW_RENDER_TARGET: u32 = 0x1;
    const ALLOW_DEPTH_STENCIL: u32 = 0x2;
    const ALLOW_UNORDERED_ACCESS: u32 = 0x4;
    if flags & (ALLOW_RENDER_TARGET | ALLOW_DEPTH_STENCIL) != 0 {
        Some(Priority::Critical)
    } else if flags & ALLOW_UNORDERED_ACCESS != 0 {
        Some(Priority::Elevated)
    } else {
        None
    }
}

/// The tier of a committed texture by its `D3D12_RESOURCE_FLAGS`, or `None` to
/// leave read-only / streamed textures at default `NORMAL`. Follows the latched
/// alias-pool sharing decision (`!share_pool()`) so a later budget dip cannot
/// change priority independently of the heap backing (`01-vodka 05c43d6b`).
pub(crate) fn for_texture_flags(flags: u32) -> Option<Priority> {
    let tier = texture_tier(flags)?;
    prioritize_committed_for(
        crate::cardmem::figures().map(|f| f.budget),
        crate::cardmem::share_pool,
        crate::vendor::own_mb(),
    )
    .then_some(tier)
}

/// Sets the priority of a committed resource (never a placed one: set its heap's).
pub(crate) fn set_resource(device: &ID3D12Device, resource: &ID3D12Resource, priority: Priority) {
    if !enabled() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    let bytes = if (priority.raw().0 as u32) >= (D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32) {
        // SAFETY: plain descriptor read on live committed resource.
        let desc = unsafe { resource.GetDesc() };
        desc.Width.saturating_mul(u64::from(desc.Height.max(1)))
    } else {
        0
    };
    let effective = stepped_priority(priority, bytes);
    if (effective.0 as u32) >= (D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32)
        && HIGH_STEPPED.fetch_add(1, Ordering::Relaxed) == 0
    {
        tracing::info!(
            priority = ?priority,
            bytes,
            raw_priority = format_args!("{:#x}", effective.0 as u32),
            "residency: UAV/RT/DSV >= HIGH stepped priority active (W20A-7)"
        );
    }
    if let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        set_pageable_raw(device, &pageable, effective, Some(priority));
    }
}

#[inline]
const fn streamed_first_for(explicitly_off: bool, own_mb: u32, wine: bool) -> bool {
    !explicitly_off && !wine && own_mb >= STREAMED_FIRST_MIN_MB
}

/// Whether live read-only streamed texture heaps use [`Priority::Streamed`]
/// (`LOW | 0x8000`, `W37-A03` / `02-larpcity #1654`): active on native Windows
/// GPUs with `>= 7 GiB` dedicated VRAM unless `LARP_RESIDENCY_PRIORITY=0`.
/// Reconciled with the `4,097..=12,800 MiB` `enabled()` guard (which only gates
/// raising RT/DS/UAV above `NORMAL`) so 8–12 GB cards still keep DLSS/FSR/FG
/// allocations at `NORMAL` above streamed texture heaps while leaving `<= 6 GiB`
/// cards untouched.
pub(crate) fn streamed_first_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let off = explicitly_off();
        let own_mb = crate::vendor::own_mb();
        let wine = crate::host::on_wine();
        let on = streamed_first_for(off, own_mb, wine);
        tracing::info!(
            on,
            own_mb,
            min_mb = STREAMED_FIRST_MIN_MB,
            wine,
            explicitly_off = off,
            "residency: live read-only streamed texture heaps use LOW|0x8000 (above cold spares, below DLSS/FSR/FG)"
        );
        on
    })
}

#[inline]
const fn texheap_target_priority(cold: bool, enabled: bool, streamed_first: bool) -> Option<Priority> {
    if cold {
        if enabled || streamed_first {
            Some(Priority::Low)
        } else {
            None
        }
    } else if streamed_first {
        Some(Priority::Streamed)
    } else if enabled {
        Some(Priority::Normal)
    } else {
        None
    }
}

/// Applies residency priority for a non-RT/DS texture heap (`cold = true`
/// demotes idle spares to `Low`; `cold = false` sets/restores live heaps to
/// `Streamed` when active, or `Normal` when only `enabled()` is on).
/// Returns `true` when a priority was submitted to a supported device.
pub(crate) fn set_texheap_residency(
    device: &ID3D12Device,
    heap: &ID3D12Heap,
    cold: bool,
) -> bool {
    if explicitly_off() || !SUPPORTED.load(Ordering::Relaxed) {
        return false;
    }
    let Some(priority) = texheap_target_priority(cold, enabled(), streamed_first_enabled()) else {
        return false;
    };
    let Ok(pageable) = heap.cast::<ID3D12Pageable>() else {
        return false;
    };
    set_pageable_raw(device, &pageable, priority.raw(), Some(priority));
    SUPPORTED.load(Ordering::Relaxed)
}

/// Sets the priority of a heap, covering all resources placed in it.
pub(crate) fn set_heap(device: &ID3D12Device, heap: &ID3D12Heap, priority: Priority) {
    let allowed = if priority == Priority::Streamed {
        !explicitly_off() && streamed_first_enabled()
    } else {
        enabled()
    };
    if !allowed || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    let bytes = if (priority.raw().0 as u32) >= (D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32) {
        // SAFETY: plain descriptor read on live heap.
        unsafe { heap.GetDesc() }.SizeInBytes
    } else {
        0
    };
    let effective = stepped_priority(priority, bytes);
    if (effective.0 as u32) >= (D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32)
        && HIGH_STEPPED.fetch_add(1, Ordering::Relaxed) == 0
    {
        tracing::info!(
            priority = ?priority,
            bytes,
            raw_priority = format_args!("{:#x}", effective.0 as u32),
            "residency: UAV/RT/DSV >= HIGH stepped priority active (W20A-7)"
        );
    }
    if let Ok(pageable) = heap.cast::<ID3D12Pageable>() {
        set_pageable_raw(device, &pageable, effective, Some(priority));
    }
}

/// Demotes a replaced or stale memory heap (`ID3D12Heap` — never a shader-visible
/// `ID3D12DescriptorHeap`) to `D3D12_RESIDENCY_PRIORITY_MINIMUM` unless the
/// player explicitly disabled `LARP_RESIDENCY_PRIORITY=0`.
pub(crate) fn set_heap_stale_minimum(device: &ID3D12Device, heap: &ID3D12Heap) {
    if explicitly_off() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    let target = never_demote_unless_stale(
        D3D12_RESIDENCY_PRIORITY_HIGH,
        Priority::Minimum.raw(),
        true,
    );
    if let Ok(pageable) = heap.cast::<ID3D12Pageable>() {
        set_pageable_raw(device, &pageable, target, Some(Priority::Minimum));
    }
}

#[inline]
fn restore_priority_raw(
    priority: Option<Priority>,
    bytes: u64,
    enabled: bool,
) -> D3D12_RESIDENCY_PRIORITY {
    match priority.filter(|_| enabled) {
        Some(p) => stepped_priority(p, bytes),
        None => D3D12_RESIDENCY_PRIORITY_NORMAL,
    }
}

/// Demotes a stale committed resource (never a placed one) to
/// `D3D12_RESIDENCY_PRIORITY_MINIMUM` unless the player explicitly disabled
/// `LARP_RESIDENCY_PRIORITY=0`.
pub(crate) fn set_resource_stale_minimum(device: &ID3D12Device, resource: &ID3D12Resource) {
    if explicitly_off() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    let target = never_demote_unless_stale(
        D3D12_RESIDENCY_PRIORITY_HIGH,
        Priority::Minimum.raw(),
        true,
    );
    if let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        set_pageable_raw(device, &pageable, target, Some(Priority::Minimum));
    }
}

/// Restores a previously stale-demoted committed resource (never a placed one)
/// back to its stepped `priority` tier when `LARP_RESIDENCY_PRIORITY` is active,
/// or to `D3D12_RESIDENCY_PRIORITY_NORMAL` otherwise (unless explicitly `=0`).
pub(crate) fn restore_resource_priority(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    priority: Option<Priority>,
) {
    if explicitly_off() || !SUPPORTED.load(Ordering::Relaxed) {
        return;
    }
    let active_prio = priority.filter(|_| enabled());
    let bytes = if active_prio.is_some() {
        // SAFETY: plain descriptor read on live committed resource.
        let desc = unsafe { resource.GetDesc() };
        desc.Width.saturating_mul(u64::from(desc.Height.max(1)))
    } else {
        0
    };
    let raw = restore_priority_raw(priority, bytes, enabled());
    if let Ok(pageable) = resource.cast::<ID3D12Pageable>() {
        set_pageable_raw(device, &pageable, raw, active_prio);
    }
}

fn set_pageable_raw(
    device: &ID3D12Device,
    pageable: &ID3D12Pageable,
    raw_priority: D3D12_RESIDENCY_PRIORITY,
    priority: Option<Priority>,
) {
    let Ok(device1) = device.cast::<ID3D12Device1>() else {
        if SUPPORTED.swap(false, Ordering::Relaxed) {
            tracing::info!("residency: no ID3D12Device1; default priorities stay");
        }
        return;
    };
    let objects = [Some(pageable.clone())];
    let priorities = [raw_priority];
    // SAFETY: one live object and one priority matching count 1.
    match unsafe { device1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) } {
        Ok(()) => {}
        Err(e) if e.code() == E_NOTIMPL || e.code() == E_NOINTERFACE => {
            if SUPPORTED.swap(false, Ordering::Relaxed) {
                tracing::info!(
                    error = %e,
                    "residency: SetResidencyPriority not supported; default priorities stay"
                );
            }
        }
        Err(e) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    error = %e,
                    ?priority,
                    raw = format_args!("{:#x}", raw_priority.0 as u32),
                    "residency: SetResidencyPriority failed (said once)"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Priority, flag_on, prioritize_committed, texture_tier};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESIDENCY_PRIORITY_MAXIMUM, D3D12_RESIDENCY_PRIORITY_MINIMUM,
        D3D12_RESIDENCY_PRIORITY_NORMAL,
    };

    #[test]
    fn on_unless_turned_off() {
        assert!(flag_on(None));
        assert!(flag_on(Some("1")));
        assert!(flag_on(Some("")));
        for off in ["0", "off", "OFF", "false", "no", " 0 ", "off\r\n"] {
            assert!(!flag_on(Some(off)), "{off:?}");
        }
        assert!(super::on_by_card(None, 0));
        assert!(super::on_by_card(None, 3_017));
        assert!(super::on_by_card(None, 4_096));
        assert!(!super::on_by_card(None, 4_097));
        assert!(super::on_by_card(None, 16_384));
        assert!(!super::on_by_card(None, 12_288));
        assert!(!super::on_by_card(None, 8_192));
        assert!(super::on_by_card(Some("1"), 8_192));
        assert!(!super::on_by_card(Some("0"), 3_017));
        assert!(!super::on_by_card(Some("0"), 24_576));
        assert!(super::on_by_card_band(
            None,
            0,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(super::on_by_card_band(
            None,
            3_017,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(super::on_by_card_band(
            None,
            4_096,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(!super::on_by_card_band(
            None,
            4_097,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(!super::on_by_card_band(
            None,
            7_891,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(!super::on_by_card_band(
            None,
            8_192,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(!super::on_by_card_band(
            None,
            9_216,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(super::on_by_card_band(
            None,
            9_217,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(super::on_by_card_band(
            None,
            12_288,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(super::on_by_card_band(
            Some(""),
            3_017,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(!super::on_by_card_band(
            Some(""),
            7_891,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(super::on_by_card_band(
            Some("1"),
            7_891,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(!super::on_by_card_band(
            Some("0"),
            3_017,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
        assert!(!super::on_by_card_band(
            Some("0"),
            16_384,
            super::ENQUEUE_RESIDENT_LOW_EXEMPT_MB,
            super::ENQUEUE_RESIDENT_SMALL_CARD_MB,
        ));
    }

    #[test]
    fn tiers_in_order_within_guaranteed_range() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESIDENCY_PRIORITY_HIGH;
        let [min, last, low, normal, high, elevated, critical, max] = [
            D3D12_RESIDENCY_PRIORITY_MINIMUM,
            Priority::Last.raw(),
            Priority::Low.raw(),
            D3D12_RESIDENCY_PRIORITY_NORMAL,
            D3D12_RESIDENCY_PRIORITY_HIGH,
            Priority::Elevated.raw(),
            Priority::Critical.raw(),
            D3D12_RESIDENCY_PRIORITY_MAXIMUM,
        ]
        .map(|p| p.0 as u32);
        assert!(min == last && last < low && low < normal && normal < high);
        assert_eq!(Priority::Normal.raw().0 as u32, normal);
        assert!(elevated >= high && critical > elevated && critical < max);
        // W20A-7: +10 MiB steps keep >= HIGH surfaces monotonic and bounded under MAXIMUM.
        let base_uav = super::stepped_priority(Priority::Elevated, 0).0 as u32;
        let big_uav = super::stepped_priority(Priority::Elevated, 100 << 20).0 as u32;
        let huge_rt = super::stepped_priority(Priority::Critical, 16 << 30).0 as u32;
        assert_eq!(base_uav, high);
        assert!(big_uav > base_uav && big_uav < max);
        assert!(huge_rt > critical && huge_rt <= super::PRIORITY_STEP_CAP && huge_rt < max);
        assert_eq!(super::stepped_priority(Priority::Low, 500 << 20).0 as u32, low);
        assert_eq!(super::never_demote(Priority::Critical.raw(), Priority::Low.raw()).0 as u32, critical);
        assert_eq!(super::never_demote(Priority::Elevated.raw(), Priority::Critical.raw()).0 as u32, critical);
        assert_eq!(
            super::never_demote_unless_stale(Priority::Critical.raw(), Priority::Minimum.raw(), false).0 as u32,
            critical
        );
        assert_eq!(
            super::never_demote_unless_stale(Priority::Critical.raw(), Priority::Minimum.raw(), true).0 as u32,
            min
        );
        // Stale-demote override only allows Minimum, never arbitrary Low demotions.
        assert_eq!(
            super::never_demote_unless_stale(Priority::Critical.raw(), Priority::Low.raw(), true).0 as u32,
            critical
        );
        // Restoring stale-demoted committed resources returns stepped tier when enabled,
        // or NORMAL when disabled (<= 12.5 GiB cards) or for non-RT/non-UAV textures.
        assert_eq!(super::restore_priority_raw(Some(Priority::Critical), 100 << 20, true).0 as u32,
            super::stepped_priority(Priority::Critical, 100 << 20).0 as u32);
        assert_eq!(super::restore_priority_raw(Some(Priority::Elevated), 0, true).0 as u32, high);
        assert_eq!(super::restore_priority_raw(Some(Priority::Critical), 100 << 20, false).0 as u32, normal);
        assert_eq!(super::restore_priority_raw(None, 100 << 20, true).0 as u32, normal);
        assert_eq!(super::restore_priority_raw(None, 0, false).0 as u32, normal);
    }

    #[test]
    fn residency_streamed_tex_tier_and_card_policy() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_LOW,
            D3D12_RESIDENCY_PRIORITY_MINIMUM, D3D12_RESIDENCY_PRIORITY_NORMAL,
        };
        let streamed = Priority::Streamed.raw().0 as u32;
        assert_eq!(streamed, (D3D12_RESIDENCY_PRIORITY_LOW.0 as u32) | 0x8000);
        assert_eq!(super::stepped_priority(Priority::Streamed, 500 << 20).0 as u32, streamed);
        assert!((D3D12_RESIDENCY_PRIORITY_MINIMUM.0 as u32) < (D3D12_RESIDENCY_PRIORITY_LOW.0 as u32));
        assert!((D3D12_RESIDENCY_PRIORITY_LOW.0 as u32) < streamed);
        assert!(streamed < (D3D12_RESIDENCY_PRIORITY_NORMAL.0 as u32));
        assert!((D3D12_RESIDENCY_PRIORITY_NORMAL.0 as u32) < (D3D12_RESIDENCY_PRIORITY_HIGH.0 as u32));

        // Active on native Windows >= 7 GiB unless explicitly turned off.
        for own_mb in [0, 3_017, 4_096, 5_980, 6_144, 7_167] {
            assert!(!super::streamed_first_for(false, own_mb, false), "{own_mb}");
        }
        for own_mb in [7_168, 7_891, 8_192, 12_288, 16_384, 24_576] {
            assert!(super::streamed_first_for(false, own_mb, false), "{own_mb}");
            assert!(!super::streamed_first_for(true, own_mb, false), "explicitly off {own_mb}");
            assert!(!super::streamed_first_for(false, own_mb, true), "wine {own_mb}");
        }

        // Cold spares drop to Low; live heaps target Streamed when active or Normal on <= 4 GiB.
        assert_eq!(super::texheap_target_priority(true, false, true), Some(Priority::Low));
        assert_eq!(super::texheap_target_priority(true, true, false), Some(Priority::Low));
        assert_eq!(super::texheap_target_priority(true, false, false), None);
        assert_eq!(super::texheap_target_priority(false, false, true), Some(Priority::Streamed));
        assert_eq!(super::texheap_target_priority(false, true, true), Some(Priority::Streamed));
        assert_eq!(super::texheap_target_priority(false, true, false), Some(Priority::Normal));
        assert_eq!(super::texheap_target_priority(false, false, false), None);
    }

    #[test]
    fn texture_tiers() {
        assert_eq!(texture_tier(0), None);
        assert_eq!(texture_tier(0x8), None);
        assert_eq!(texture_tier(0x1), Some(Priority::Critical));
        assert_eq!(texture_tier(0x2 | 0x4), Some(Priority::Critical));
        assert_eq!(texture_tier(0x4), Some(Priority::Elevated));
    }

    #[test]
    fn committed_priority_tracks_the_sharing_decision_across_budget_changes() {
        for budget in [None, Some(0)] {
            assert!(!prioritize_committed(budget, || panic!("no usable figures")));
        }
        // Automatic sharing stays latched across a dip. Explicit sharing
        // and disabling sharing use the same decision at either budget.
        for budget in [12 << 30, 9953 << 20, 8 << 30, 12 << 30] {
            assert!(prioritize_committed(Some(budget), || false));
            assert!(!prioritize_committed(Some(budget), || true));
        }
        // Ultra-low-VRAM (`<= 4,096 MiB`) still prioritizes hot committed RT/DSV/UAV textures
        // even when `share_pool()` is active.
        assert!(super::prioritize_committed_for(Some(2_497 << 20), || true, 3_017));
        assert!(super::prioritize_committed_for(Some(2_497 << 20), || true, 4_096));
        assert!(!super::prioritize_committed_for(Some(2_497 << 20), || true, 4_097));
    }

    #[test]
    fn async_resident_eligibility_and_gates() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
            D3D12_HEAP_TYPE_UPLOAD,
        };
        assert!(super::async_texture_eligible(D3D12_HEAP_TYPE_DEFAULT, 0));
        assert!(super::async_texture_eligible(D3D12_HEAP_TYPE_DEFAULT, 0x8));
        for rw in [0x1, 0x2, 0x4, 0x1 | 0x4, 0x2 | 0x4, 0x7] {
            assert!(!super::async_texture_eligible(D3D12_HEAP_TYPE_DEFAULT, rw), "{rw:#x}");
        }
        for heap in [D3D12_HEAP_TYPE_UPLOAD, D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_CUSTOM] {
            assert!(!super::async_texture_eligible(heap, 0), "{heap:?}");
        }
        assert!(super::should_enable_async_resident(flag_on(None), false, false, true));
        assert!(super::should_enable_async_resident(flag_on(Some("1")), false, false, true));
        assert!(!super::should_enable_async_resident(flag_on(Some("0")), false, false, true));
        assert!(!super::should_enable_async_resident(flag_on(Some("off")), false, false, true));
        assert!(!super::should_enable_async_resident(true, true, false, true));
        assert!(!super::should_enable_async_resident(true, false, true, true));
        assert!(!super::should_enable_async_resident(true, false, false, false));

        assert_eq!(super::next_paging_value(0), Some(1));
        assert_eq!(super::next_paging_value(u64::MAX - 2), Some(u64::MAX - 1));
        assert_eq!(super::next_paging_value(u64::MAX - 1), None);
        assert_eq!(super::next_paging_value(u64::MAX), None);
        assert!(super::can_recycle_fence(1, 1));
        assert!(super::can_recycle_fence(2, 1));
        assert!(!super::can_recycle_fence(0, 1));
        assert!(!super::can_recycle_fence(u64::MAX, 1));
        assert!(super::pending_completed(1, 1));
        assert!(super::pending_completed(2, 1));
        assert!(!super::pending_completed(0, 1));
        assert!(!super::pending_completed(0, 0));
        assert!(!super::pending_completed(u64::MAX, 0));
        assert!(!super::pending_completed(u64::MAX, 1));
    }

    #[test]
    fn waited_queues_inline_overflow_and_gate_cache_generations() {
        let mut w = super::WaitedQueues::default();
        for i in 1..=10usize {
            w.insert(i * 0x100);
            w.insert(i * 0x100); // duplicate ignored
        }
        assert_eq!(w.len as usize, super::WAITED_INLINE);
        assert_eq!(w.overflow.len(), 2);
        for i in 1..=10usize {
            assert!(w.contains(i * 0x100));
        }
        assert!(!w.contains(0x9999));

        let cache = super::QueueGateCache::new();
        assert!(!cache.is_gated(0x1000, 1));
        cache.mark_locked(0x1000, 1);
        assert!(cache.is_gated(0x1000, 1));
        assert!(!cache.is_gated(0x1000, 2));
        assert!(!cache.is_gated(0x2000, 1));
        cache.mark_locked(0x1000, 3);
        assert!(cache.is_gated(0x1000, 2));
        assert!(cache.is_gated(0x1000, 3));
        // Beyond inline capacity stays conservatively `false`.
        for i in 1..=super::WAITED_INLINE {
            cache.mark_locked(0x10000 + i * 0x10, 5);
        }
        assert!(!cache.is_gated(0x99990, 1));
    }

    #[test]
    fn bounded_paging_admission_device_keys_and_wait_until() {
        use std::cell::Cell;
        use std::os::windows::io::{AsRawHandle, BorrowedHandle};
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{Duration, Instant};
        use windows::Win32::Foundation::{E_NOTIMPL, ERROR_TIMEOUT, HANDLE, WAIT_TIMEOUT};
        use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
        use windows::Win32::System::Threading::{SetEvent, WaitForSingleObject};

        assert!(super::gate_uses_queue_wait(Some(0x1000), 0x1000));
        assert!(!super::gate_uses_queue_wait(Some(0x2000), 0x1000));
        assert!(!super::gate_uses_queue_wait(None, 0x1000));

        assert!(super::may_page_async(Some(256 << 20), false));
        assert!(super::may_page_async(None, false));
        assert!(!super::may_page_async(Some(0), false));
        assert!(!super::may_page_async(Some(256 << 20), true));
        assert!(!super::may_page_async(None, true));

        let deadline = Instant::now() + Duration::from_secs(2);
        super::wait_until(7, deadline, || 7, |_| panic!("completed fence must not register")).unwrap();

        let completed = AtomicU64::new(0);
        let mut queries = 0;
        std::thread::scope(|scope| {
            super::wait_until(
                7,
                deadline,
                || {
                    queries += 1;
                    completed.load(Ordering::Acquire)
                },
                |event| {
                    // SAFETY: the TLS event handle stays open through the scoped thread.
                    let event = unsafe { BorrowedHandle::borrow_raw(event.0) };
                    let completed = &completed;
                    scope.spawn(move || {
                        std::thread::sleep(Duration::from_millis(10));
                        completed.store(7, Ordering::Release);
                        // SAFETY: event handle is still open.
                        unsafe { SetEvent(HANDLE(event.as_raw_handle())) }.unwrap();
                    });
                    Ok(())
                },
            )
            .unwrap();
        });
        assert_eq!(queries, 2);
        assert!(Instant::now() < deadline);

        let event = Cell::new(None::<HANDLE>);
        let mut reports = [0, 0, 7].into_iter();
        super::wait_until(
            7,
            Instant::now() + Duration::from_secs(2),
            || {
                let done = reports.next().unwrap();
                if done == 0
                    && let Some(handle) = event.get()
                {
                    // SAFETY: event handle is still open.
                    unsafe { SetEvent(handle) }.unwrap();
                }
                done
            },
            |handle| {
                event.set(Some(handle));
                // SAFETY: event handle is still open.
                unsafe { SetEvent(handle) }
            },
        )
        .unwrap();
        assert!(reports.next().is_none());
        // SAFETY: event handle is still open.
        assert_eq!(unsafe { WaitForSingleObject(event.get().unwrap(), 0) }, WAIT_TIMEOUT);

        let removed = super::wait_until(1, Instant::now() + Duration::from_secs(2), || u64::MAX, |_| {
            panic!("removed device must not register")
        })
        .unwrap_err();
        assert_eq!(removed.code(), DXGI_ERROR_DEVICE_REMOVED);

        let mut recheck = [0, 1].into_iter();
        super::wait_until(1, Instant::now(), || recheck.next().unwrap(), |_| {
            panic!("expired deadline must not register")
        })
        .unwrap();

        for registration in [Ok(()), Err(E_NOTIMPL.into())] {
            let began = Instant::now();
            let err = super::wait_until(1, began + Duration::from_millis(5), || 0, |_| registration).unwrap_err();
            assert_eq!(err.code(), ERROR_TIMEOUT.to_hresult());
        }
    }

    #[test]
    fn wait_until_counts_paging_stall_once_after_one_beat() {
        use std::cell::Cell;
        use std::time::{Duration, Instant};

        let t0 = Instant::now();
        let clock = Cell::new(t0);
        let looks = Cell::new(0u32);
        let stalls = Cell::new(0u32);
        let ok = super::wait_until_with(
            1,
            t0 + Duration::from_secs(5),
            || clock.get(),
            super::BEAT,
            || u64::from(looks.get() >= 5),
            |_| Err(windows::Win32::Foundation::E_NOTIMPL.into()),
            |_, _| false,
            |_| {
                looks.set(looks.get() + 1);
                clock.set(clock.get() + Duration::from_millis(30));
            },
            || stalls.set(stalls.get() + 1),
        );
        assert!(ok.is_ok());
        assert_eq!(looks.get(), 5);
        assert_eq!(stalls.get(), 1);

        let fast_stalls = Cell::new(0u32);
        let fast_looks = Cell::new(0u32);
        let fast_ok = super::wait_until_with(
            1,
            t0 + Duration::from_secs(5),
            || t0 + Duration::from_millis(10),
            super::BEAT,
            || {
                fast_looks.set(fast_looks.get() + 1);
                u64::from(fast_looks.get() >= 2)
            },
            |_| Err(windows::Win32::Foundation::E_NOTIMPL.into()),
            |_, _| false,
            |_| {},
            || fast_stalls.set(fast_stalls.get() + 1),
        );
        assert!(fast_ok.is_ok());
        assert_eq!(fast_stalls.get(), 0);
    }
}
