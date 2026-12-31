//! Host descriptor-heap buffer mirror pass, async heap worker pool, and view
//! window/watch indexing (`State::heap_buffers` companion subsystem).

use super::*;

/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Stage 0 counters for `Picks::name_changed` `by_window` spatial index:
/// `[0]` envelope/bucket skips, `[1]` matching window key hits, `[2]` bucket/large probes.
pub(crate) static HEAP_WINDOW_INDEX_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
pub(super) const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
pub(super) struct Picked {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    pub(super) copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    pub(super) watch: (u64, u64),
    /// Loose windows depend on adjacent takes even while no copy is available (`#6873`).
    pub(super) window: bool,
    /// The view table's entry the slot's record names, if it names one.
    pub(super) entry: Option<u32>,
}

/// Joined once per pass, separately so ordinary writes only meet exact watches (`#6873`).
pub(super) struct JoinedChanges {
    pub(super) ranges: Vec<(u64, u64)>,
    pub(super) taken: Vec<(u64, u64)>,
}

impl JoinedChanges {
    pub(super) fn new(changes: crate::descriptor::stage::Changes) -> Self {
        Self { ranges: joined(changes.ranges), taken: joined(changes.taken) }
    }
}

/// Outcome of mirroring one buffer slot in the heap buffer pass (`W8A-14`, `#6873`).
pub(super) enum SlotMirror {
    /// Slot is a freed buffer slot held back by `slotfree`: keep its existing
    /// `Picked` entry until `buffer_slot_returning` clears the hold.
    KeepHeld,
    /// Slot was mirrored (either valid `Some(Picked)` or empty `None`), plus
    /// whether a contested or transient-alias replacement must be retried.
    Replace {
        picked: Option<Picked>,
        retry: bool,
    },
}

/// Minimum changed buffer slots before fanning out across `HeapMirrorPool`.
/// Serial mirroring of `< 512` slots takes `< 0.35 ms` on the caller, whereas
/// waking sleeping `larp-heap-mirror-*` threads against `HIGHEST`-priority
/// recording workers on 8C/16T incurred `2.4–5.4 ms` Windows scheduling tails
/// (`slots=205 pool=5.4 ms`, `slots=442 pool=3.4 ms`).
pub(super) const HEAP_PASS_PAR_MIN_SLOTS: usize = 512;

/// Computes `(wake_helpers, chunk_size)` for `HeapMirrorPool::run`: stays
/// serial below [`HEAP_PASS_PAR_MIN_SLOTS`], then scales conservatively at 1
/// additional helper per 256 slots (`1` helper at `512..767`, `2` at `768..1023`,
/// `3` at `1024..1279`, full `helpers` at `>= 2048` on 8-worker pools) with
/// `32..=128` work-stealing chunks so large streaming bursts keep parallel
/// throughput without small-pass OS wakeup spikes.
#[inline]
pub(super) fn heap_mirror_dispatch_plan(slots_len: usize, helpers: usize) -> (usize, usize) {
    if helpers == 0 || slots_len < HEAP_PASS_PAR_MIN_SLOTS {
        return (0, 128);
    }
    let total_workers = (slots_len / 256).clamp(2, helpers + 1);
    let wake_helpers = total_workers - 1;
    let chunk = (slots_len / (total_workers * 4)).clamp(32, 128);
    (wake_helpers, chunk)
}

/// Persistent work-stealing worker pool for parallelizing large
/// `State::heap_buffers` mirror bursts (64-7,500+ changed buffer slots in a
/// single streaming frame) across up to 8 cores.
pub(super) struct HeapMirrorJob {
    pub(super) heap: *const crate::descriptor::Heap,
    pub(super) host: *const crate::descriptor::host::HostHeap,
    pub(super) slots_ptr: *const u32,
    pub(super) slots_len: usize,
    pub(super) chunk: usize,
    pub(super) out_ptr: *mut SlotMirror,
    pub(super) next: std::sync::atomic::AtomicUsize,
}

// SAFETY: pointers are valid for the exact duration of `HeapMirrorPool::run`
// while `active_helpers > 0`, and `Heap`/`HostHeap`/`u32`/`Option<Picked>` are
// all safe to access across threads (each `out[k]` is written by one worker).
unsafe impl Send for HeapMirrorJob {}
unsafe impl Sync for HeapMirrorJob {}

pub(super) struct HeapMirrorDispatch {
    pub(super) epoch: u64,
    pub(super) tickets: usize,
}

pub(super) struct HeapMirrorShared {
    pub(super) dispatch: std::sync::Mutex<HeapMirrorDispatch>,
    pub(super) work_cv: std::sync::Condvar,
    pub(super) done_lock: std::sync::Mutex<()>,
    pub(super) done_cv: std::sync::Condvar,
    pub(super) active_helpers: std::sync::atomic::AtomicUsize,
    pub(super) job: std::cell::UnsafeCell<HeapMirrorJob>,
}

// SAFETY: `job` is written only under `dispatch` while `active_helpers == 0`
// and read only after helpers observe a new `dispatch.epoch` under the same mutex.
unsafe impl Send for HeapMirrorShared {}
unsafe impl Sync for HeapMirrorShared {}

pub(super) struct HeapMirrorPool {
    pub(super) run_lock: std::sync::Mutex<()>,
    pub(super) helpers: usize,
    pub(super) shared: &'static HeapMirrorShared,
}

pub(super) fn resolve_buffer_pick(
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    installed: crate::descriptor::host::BufferPick,
) -> (Option<Picked>, bool) {
    let Some(ranges) = installed.watch else {
        return (None, false);
    };
    let watch = ranges.watch;
    let retry = installed.retry;
    // A failed loose lookup has no Shadow to ask. Keep watching the possible
    // loose window until a successful lookup proves it registered (`#6873`).
    let window = installed.shadow.as_ref().is_none_or(|s| s.window());
    let copy = installed.shadow.and_then(|shadow| {
        let (address, len) = ranges.checked_read(|address| crate::shadow::logical_offset(shadow.span(), address))?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        Some((shadow, address, address + len))
    });
    let _ = (host, index);
    (Some(Picked { window, copy, watch, entry: installed.entry }), retry)
}

#[inline(always)]
fn prefetch_heap_mirror_slot(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
) {
    host.prefetch_pick_slot(index, heap.handle(index).unwrap_or(0));
}

pub(super) fn mirror_heap_slot(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
) -> SlotMirror {
    if host.buffer_slot_held(index) {
        return SlotMirror::KeepHeld;
    }
    let Some(handle) = heap.handle(index) else {
        return SlotMirror::Replace { picked: None, retry: false };
    };
    let installed = host.pick_buffer_slot_no_view(index, handle);
    record_pick_path(installed.path, installed.remake_was_zero);
    if installed.held {
        return SlotMirror::KeepHeld;
    }
    let (picked, retry) = resolve_buffer_pick(host, index, installed);
    SlotMirror::Replace { picked, retry }
}

pub(super) fn process_heap_mirror_chunks(job: &HeapMirrorJob) {
    let chunk = job.chunk.max(1);
    let _walk = crate::descriptor::host::HeapPassWalk::enter();
    let _retire_batch = crate::descriptor::host::batch_retire_guard();
    // SAFETY: valid for the duration of the active job.
    let heap = unsafe { &*job.heap };
    let host = unsafe { &*job.host };
    let len = job.slots_len;
    loop {
        let start = job.next.fetch_add(chunk, Ordering::Relaxed);
        if start >= len {
            break;
        }
        let end = (start + chunk).min(len);
        let prime_end = end.min(start + 4);
        for j in start..prime_end {
            // SAFETY: `j < prime_end <= end <= len`.
            let next_idx = unsafe { *job.slots_ptr.add(j) };
            prefetch_heap_mirror_slot(heap, host, next_idx);
        }
        for k in start..end {
            if k + 4 < end {
                // SAFETY: `k + 4 < end <= len`.
                let next_idx = unsafe { *job.slots_ptr.add(k + 4) };
                prefetch_heap_mirror_slot(heap, host, next_idx);
            }
            // SAFETY: `k < len`; every `k` is owned exclusively by this chunk.
            let index = unsafe { *job.slots_ptr.add(k) };
            let picked = mirror_heap_slot(heap, host, index);
            // SAFETY: disjoint write to `out[k]`.
            unsafe { *job.out_ptr.add(k) = picked };
        }
    }
    flush_pick_path_tls();
}

/// Reclaims any unclaimed dispatch tickets after all chunks are exhausted, then
/// spins briefly before falling back to `done_cv.wait` for helpers still running
/// their final chunk. Prevents `larp-heap-pass` from stalling for milliseconds on
/// sleeping helpers that have zero work left to process.
pub(super) fn reclaim_and_wait_helpers(shared: &HeapMirrorShared) {
    if shared.active_helpers.load(Ordering::Acquire) == 0 {
        return;
    }
    let unclaimed = {
        let mut g = shared.dispatch.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut g.tickets, 0)
    };
    if unclaimed != 0 && shared.active_helpers.fetch_sub(unclaimed, Ordering::AcqRel) == unclaimed {
        return;
    }
    for _ in 0..256 {
        if shared.active_helpers.load(Ordering::Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }
    if shared.active_helpers.load(Ordering::Acquire) != 0 {
        let mut done = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
        while shared.active_helpers.load(Ordering::Acquire) != 0 {
            done = shared.done_cv.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl HeapMirrorPool {
    pub(super) fn get() -> &'static HeapMirrorPool {
        static POOL: std::sync::OnceLock<HeapMirrorPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let logical = crate::cpus::usable();
            // Allow up to 7 helpers (8 total threads with caller) at above-normal priority
            // (matching `larp-heap-pass`) so massive sweeps scale without priority-inversion
            // stalls when `larp-heap-pass` waits on helpers while recording workers are busy.
            let helpers = (logical / 2).clamp(1, 7);
            let shared: &'static HeapMirrorShared = Box::leak(Box::new(HeapMirrorShared {
                dispatch: std::sync::Mutex::new(HeapMirrorDispatch { epoch: 0, tickets: 0 }),
                work_cv: std::sync::Condvar::new(),
                done_lock: std::sync::Mutex::new(()),
                done_cv: std::sync::Condvar::new(),
                active_helpers: std::sync::atomic::AtomicUsize::new(0),
                job: std::cell::UnsafeCell::new(HeapMirrorJob {
                    heap: std::ptr::null(),
                    host: std::ptr::null(),
                    slots_ptr: std::ptr::null(),
                    slots_len: 0,
                    chunk: 128,
                    out_ptr: std::ptr::null_mut(),
                    next: std::sync::atomic::AtomicUsize::new(0),
                }),
            }));
            let mut spawned = 0usize;
            for i in 0..helpers {
                if std::thread::Builder::new()
                    .name(format!("larp-heap-mirror-{i}"))
                    .spawn(move || {
                        crate::host::frame_thread();
                        // Match `larp-drain-mirror-*` and RAGE recording workers (`THREAD_PRIORITY_HIGHEST`)
                        // so helpers aren't preempted while MMCSS `larp-submit` waits on `larp-heap-pass`
                        // or `HeapMirrorPool::run` during `heap_catch_up_for_submit`.
                        #[cfg(windows)]
                        unsafe {
                            use windows_sys::Win32::System::Threading::{
                                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
                            };
                            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
                        }
                        let mut seen = 0u64;
                        loop {
                            {
                                let mut g = shared.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                                while g.epoch == seen || g.tickets == 0 {
                                    g = shared.work_cv.wait(g).unwrap_or_else(|e| e.into_inner());
                                }
                                seen = g.epoch;
                                g.tickets -= 1;
                            }
                            // SAFETY: `dispatch` acquire established visibility of `job`;
                            // caller will not return until `active_helpers` drops to 0.
                            let job = unsafe { &*shared.job.get() };
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                process_heap_mirror_chunks(job);
                            }));
                            if shared.active_helpers.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let _done = shared.done_lock.lock().unwrap_or_else(|e| e.into_inner());
                                shared.done_cv.notify_one();
                            }
                        }
                    })
                    .is_ok()
                {
                    spawned += 1;
                }
            }
            tracing::info!(workers = spawned + 1, "heap_pass: parallel mirror pool ready (LARP_HEAP_PASS_PAR)");
            HeapMirrorPool {
                run_lock: std::sync::Mutex::new(()),
                helpers: spawned,
                shared,
            }
        })
    }

    pub(super) fn run(
        &self,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        slots: &[u32],
        out: &mut [SlotMirror],
    ) {
        debug_assert_eq!(slots.len(), out.len());
        if self.helpers == 0 {
            for (k, &index) in slots.iter().enumerate() {
                out[k] = mirror_heap_slot(heap, host, index);
            }
            return;
        }
        let (wake_helpers, chunk) = heap_mirror_dispatch_plan(slots.len(), self.helpers);
        if wake_helpers == 0 {
            let _walk = crate::descriptor::host::HeapPassWalk::enter();
            let _retire_batch = crate::descriptor::host::batch_retire_guard();
            for (k, &index) in slots.iter().enumerate() {
                out[k] = mirror_heap_slot(heap, host, index);
            }
            return;
        }
        let _run = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
        let shared = self.shared;
        {
            let mut g = shared.dispatch.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: `active_helpers == 0` and we hold `run_lock` + `dispatch`.
            unsafe {
                *shared.job.get() = HeapMirrorJob {
                    heap: std::ptr::from_ref(heap),
                    host: std::ptr::from_ref(host),
                    slots_ptr: slots.as_ptr(),
                    slots_len: slots.len(),
                    chunk,
                    out_ptr: out.as_mut_ptr(),
                    next: std::sync::atomic::AtomicUsize::new(0),
                };
            }
            shared.active_helpers.store(wake_helpers, Ordering::Release);
            g.epoch = g.epoch.wrapping_add(1);
            g.tickets = wake_helpers;
            for _ in 0..wake_helpers {
                shared.work_cv.notify_one();
            }
        }
        struct WaitHelpers(&'static HeapMirrorShared);
        impl Drop for WaitHelpers {
            fn drop(&mut self) {
                reclaim_and_wait_helpers(self.0);
                // SAFETY: all claimed helpers have finished and unclaimed tickets were zeroed;
                // scrub dangling pointers under `dispatch`.
                let mut g = self.0.dispatch.lock().unwrap_or_else(|e| e.into_inner());
                g.tickets = 0;
                unsafe {
                    let job = &mut *self.0.job.get();
                    job.heap = std::ptr::null();
                    job.host = std::ptr::null();
                    job.slots_ptr = std::ptr::null();
                    job.slots_len = 0;
                    job.out_ptr = std::ptr::null_mut();
                }
            }
        }
        let _wait = WaitHelpers(shared);
        // SAFETY: job pointers stay valid until `_wait` drops after all helpers exit.
        let job = unsafe { &*shared.job.get() };
        process_heap_mirror_chunks(job);
    }
}

#[inline(always)]
pub(super) fn heap_pass_parallel_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        let on = true;
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// `LARP_HEAP_PASS_ASYNC` (default ON, `=0` disables): runs the once-per-frame
/// descriptor-heap buffer view sweep on a dedicated `larp-heap-pass` background
/// thread instead of convoy-blocking all 8 game recording workers on
/// `WHOLE_PASS.lock()`, synchronizing on `larp-submit` only before a list that
/// uses the heap is submitted to the GPU.
#[inline(always)]
pub(super) fn heap_pass_async_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = true;
            if !on {
                tracing::info!("LARP_HEAP_PASS_ASYNC=0: running heap_pass inline on recording thread");
            }
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// `LARP_HEAP_PASS_PREWARM` (default ON; `0`/`off`/`false`/`no` disables):
/// incrementally mirrors cold buffer descriptors on `larp-heap-pass` during
/// the loading screen (`world_frames_drawn() == 0`) so World Frame 0 runs a
/// small incremental delta (~1–3 ms) instead of an 85k–90k-slot `all=true` cliff.
#[inline(always)]
pub(super) fn heap_pass_prewarm_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = true;
            if !on {
                tracing::info!("LARP_HEAP_PASS_PREWARM=0: loading-screen heap_pass prewarm disabled");
            }
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// `LARP_VIEW_PASS_CATCHUP` (default ON; `0`/`off` disables; `DropItLikeItsHot`
/// `viewpass.rs` adapted onto `LARP_HEAP_PASS_ASYNC`): catches up mid-frame
/// buffer descriptor writes after the frame's async heap pass claimed its stamp,
/// eliminating 1-frame stale bone/vertex views (ped T-pose / missing weapons).
#[inline(always)]
pub(super) fn view_pass_catchup_enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            let on = true;
            if !on {
                tracing::info!("LARP_VIEW_PASS_CATCHUP=0: mid-frame heap buffer catch-up disabled");
            }
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// Persistent per-heap buffer view mirror state shared between `run_heap_pass_core`
/// and `State::heap_catch_up`.
pub(super) static HEAP_PICKS: std::sync::Mutex<Option<crate::host::FastMap<usize, Picks>>> =
    std::sync::Mutex::new(None);
/// Fast lock-free flag: true only when at least one mixed GPU/CPU gathered
/// shadow (`W9C-6`) currently lives in `HEAP_PICKS`.
pub(super) static HAS_HEAP_GATHERS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) static ASYNC_HEAP_CLAIMED: AtomicU64 = AtomicU64::new(0);
pub(super) static ASYNC_HEAP_COMPLETED: AtomicU64 = AtomicU64::new(0);
/// Bitmask of populated `pending_refresh` double-buffer slots (`bit 0` = even stamp, `bit 1` = odd stamp).
pub(super) static ASYNC_HEAP_PENDING_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub(super) static ASYNC_HEAP_LAST_HEAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(super) type PendingHeapRefresh = (u64, u64, std::sync::Arc<crate::host::HeapPassSpans>);

/// Spin budget before entering `worker.done_cond.wait` when `larp-heap-pass` is
/// nearly done (matches `reclaim_and_wait_helpers` and `run_parallel_raw`).
const ASYNC_HEAP_SPIN_ITERS: usize = 256;

/// Stage 0 counters for `wait_async_heap_pass_for_submit` / `heap_catch_up_for_submit`
/// so `Place::Lock` latency splits cleanly across `done_cond`, `apply_refresh`, and
/// `catch_up` (`drain`, `mirror`, `replace`, `refresh`).
static HEAP_WAIT_CALLS: AtomicU64 = AtomicU64::new(0);
static HEAP_WAIT_SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static HEAP_WAIT_COND_WAITS: AtomicU64 = AtomicU64::new(0);
static HEAP_WAIT_DONE_US: AtomicU64 = AtomicU64::new(0);
static HEAP_WAIT_APPLY_US: AtomicU64 = AtomicU64::new(0);
static HEAP_WAIT_CATCHUP_US: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_CALLS: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_EMPTY: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_SLOTS: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_PAR: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_DRAIN_US: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_MIRROR_US: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_REPLACE_US: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_REFRESH_US: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_HELD: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_NONE: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_COPY: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_UNCHANGED: AtomicU64 = AtomicU64::new(0);
static HEAP_CATCHUP_PICK_PATHS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static HEAP_CATCHUP_REMAKE_ZERO: AtomicU64 = AtomicU64::new(0);
static HEAP_WAIT_LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);
thread_local! {
    static PICK_PATH_TLS: std::cell::Cell<([u64; 8], u64)> = const { std::cell::Cell::new(([0; 8], 0)) };
}

#[inline]
fn record_pick_path(path: crate::descriptor::host::PickPath, remake_was_zero: bool) {
    let idx = (path as usize).min(7);
    let _ = PICK_PATH_TLS.try_with(|c| {
        let (mut counts, mut rz) = c.get();
        counts[idx] += 1;
        if path == crate::descriptor::host::PickPath::DiffRemake && remake_was_zero {
            rz += 1;
        }
        c.set((counts, rz));
    });
}

#[inline]
fn flush_pick_path_tls() {
    let _ = PICK_PATH_TLS.try_with(|c| {
        let (counts, rz) = c.replace(([0; 8], 0));
        for (dst, n) in HEAP_CATCHUP_PICK_PATHS.iter().zip(counts) {
            if n != 0 {
                dst.fetch_add(n, Ordering::Relaxed);
            }
        }
        if rz != 0 {
            HEAP_CATCHUP_REMAKE_ZERO.fetch_add(rz, Ordering::Relaxed);
        }
    });
}
static HEAP_WAIT_EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

#[inline]
fn maybe_log_heap_wait_stats(now: std::time::Instant) {
    let calls = HEAP_WAIT_CALLS.load(Ordering::Relaxed);
    if calls == 0 || (calls & 255) != 0 {
        return;
    }
    let epoch = *HEAP_WAIT_EPOCH.get_or_init(|| now);
    let now_ms = now.saturating_duration_since(epoch).as_millis() as u64;
    let prev = HEAP_WAIT_LAST_LOG_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(prev) < 5_000 {
        return;
    }
    if HEAP_WAIT_LAST_LOG_MS
        .compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    tracing::info!(
        calls,
        spin_hits = HEAP_WAIT_SPIN_HITS.load(Ordering::Relaxed),
        cond_waits = HEAP_WAIT_COND_WAITS.load(Ordering::Relaxed),
        done_ms = HEAP_WAIT_DONE_US.load(Ordering::Relaxed) as f64 / 1000.0,
        apply_ms = HEAP_WAIT_APPLY_US.load(Ordering::Relaxed) as f64 / 1000.0,
        catchup_ms = HEAP_WAIT_CATCHUP_US.load(Ordering::Relaxed) as f64 / 1000.0,
        catchup_calls = HEAP_CATCHUP_CALLS.load(Ordering::Relaxed),
        catchup_empty = HEAP_CATCHUP_EMPTY.load(Ordering::Relaxed),
        catchup_slots = HEAP_CATCHUP_SLOTS.load(Ordering::Relaxed),
        catchup_par = HEAP_CATCHUP_PAR.load(Ordering::Relaxed),
        drain_ms = HEAP_CATCHUP_DRAIN_US.load(Ordering::Relaxed) as f64 / 1000.0,
        mirror_ms = HEAP_CATCHUP_MIRROR_US.load(Ordering::Relaxed) as f64 / 1000.0,
        replace_ms = HEAP_CATCHUP_REPLACE_US.load(Ordering::Relaxed) as f64 / 1000.0,
        refresh_ms = HEAP_CATCHUP_REFRESH_US.load(Ordering::Relaxed) as f64 / 1000.0,
        pick_held = HEAP_CATCHUP_HELD.load(Ordering::Relaxed),
        pick_none = HEAP_CATCHUP_NONE.load(Ordering::Relaxed),
        pick_copy = HEAP_CATCHUP_COPY.load(Ordering::Relaxed),
        pick_unchanged = HEAP_CATCHUP_UNCHANGED.load(Ordering::Relaxed),
        p_null0 = HEAP_CATCHUP_PICK_PATHS[1].load(Ordering::Relaxed),
        p_nullnz = HEAP_CATCHUP_PICK_PATHS[2].load(Ordering::Relaxed),
        p_nonbuf = HEAP_CATCHUP_PICK_PATHS[3].load(Ordering::Relaxed),
        p_keep = HEAP_CATCHUP_PICK_PATHS[4].load(Ordering::Relaxed),
        p_repl = HEAP_CATCHUP_PICK_PATHS[5].load(Ordering::Relaxed),
        p_remake = HEAP_CATCHUP_PICK_PATHS[6].load(Ordering::Relaxed),
        p_remake_zero = HEAP_CATCHUP_REMAKE_ZERO.load(Ordering::Relaxed),
        p_held = HEAP_CATCHUP_PICK_PATHS[7].load(Ordering::Relaxed),
        "heap_wait: submit-side async heap pass breakdown"
    );
}

#[inline]
pub(super) fn completed_heap_matches(completed_heap: usize, last_heap: usize) -> bool {
    last_heap != 0 && completed_heap == last_heap
}

#[inline]
pub(super) fn spin_wait_completed(completed: &AtomicU64, need_stamp: u64, max_iters: usize) -> bool {
    for _ in 0..max_iters {
        if completed.load(Ordering::Acquire) >= need_stamp {
            return true;
        }
        std::hint::spin_loop();
    }
    completed.load(Ordering::Acquire) >= need_stamp
}

/// Drains every pending refresh slot with `stamp <= need_stamp` in ascending
/// stamp order while preserving any newer pre-kicked refresh (`stamp > need_stamp`).
#[inline]
pub(super) fn drain_pending_refreshes<T>(
    pending_refresh: &mut [Option<(u64, u64, T)>; 2],
    need_stamp: u64,
) -> ([Option<(u64, u64, T)>; 2], usize) {
    let mut taken: [Option<(u64, u64, T)>; 2] = [None, None];
    let mut n = 0usize;
    for slot in pending_refresh {
        if slot.as_ref().is_some_and(|(s, _, _)| *s <= need_stamp) {
            taken[n] = slot.take();
            n += 1;
        }
    }
    if n == 2
        && let (Some((s0, ..)), Some((s1, ..))) = (&taken[0], &taken[1])
        && s0 > s1
    {
        taken.swap(0, 1);
    }
    (taken, n)
}

pub(super) struct AsyncHeapState {
    pub(super) queue: std::collections::VecDeque<(usize, u64, u64)>,
    pub(super) busy: bool,
    pub(super) completed: u64,
    /// Double-buffered pending refreshes indexed by `(stamp as usize) & 1` so kicking off
    /// frame `N+1` at `frame::begin` never clobbers frame `N`'s still-unapplied refresh.
    pub(super) pending_refresh: [Option<PendingHeapRefresh>; 2],
    /// Last active shader-visible view heap (one owned ref held across frames
    /// for submit-thread `heap_catch_up` and `frame::begin` pre-kick without dangling-pointer hazards).
    pub(super) last_heap: usize,
    /// Heap address matching `last_heap` that has completed at least one
    /// `run_heap_pass_core` (`picks.passes >= 1`), proving `heap_catch_up_for_submit`
    /// can skip its pre-drain `HEAP_PICKS.lock()` with zero ABA risk while `last_heap`
    /// holds its refcount.
    pub(super) completed_heap: usize,
}

#[inline]
pub(super) fn pending_refresh_mask(slots: &[Option<PendingHeapRefresh>; 2]) -> u8 {
    u8::from(slots[0].is_some()) | (u8::from(slots[1].is_some()) << 1)
}

pub(super) struct AsyncHeapWorker {
    pub(super) state: std::sync::Mutex<AsyncHeapState>,
    pub(super) work_cond: std::sync::Condvar,
    pub(super) done_cond: std::sync::Condvar,
}

pub(super) static ASYNC_HEAP_WORKER: std::sync::OnceLock<Option<&'static AsyncHeapWorker>> = std::sync::OnceLock::new();

pub(super) fn async_heap_worker() -> Option<&'static AsyncHeapWorker> {
    *ASYNC_HEAP_WORKER.get_or_init(|| {
        let worker: &'static AsyncHeapWorker = Box::leak(Box::new(AsyncHeapWorker {
            state: std::sync::Mutex::new(AsyncHeapState {
                queue: std::collections::VecDeque::new(),
                busy: false,
                completed: 0,
                pending_refresh: [None, None],
                last_heap: 0,
                completed_heap: 0,
            }),
            work_cond: std::sync::Condvar::new(),
            done_cond: std::sync::Condvar::new(),
        }));
        let spawned = std::thread::Builder::new().name("larp-heap-pass".into()).spawn(move || {
            // Raise `larp-heap-pass` to `THREAD_PRIORITY_HIGHEST` (matching `larp-drain-mirror-*`
            // and title recording workers) so RAGE recorders never preempt it and cause
            // priority-inversion stalls when MMCSS `larp-submit` joins
            // `wait_async_heap_pass_for_submit` (`dsvk/bandaid` a0dd1ec).
            #[cfg(windows)]
            unsafe {
                use windows::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
                };
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            }
            loop {
                let (heap_addr, stamp, frame) = {
                    let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(job) = st.queue.pop_front() {
                            st.busy = true;
                            break job;
                        }
                        st = worker.work_cond.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let heap_this = heap_addr as This;
                let heap = crate::descriptor::heap(heap_this);
                let result = heap.host().map(|host| run_heap_pass_core(heap, host, frame));
                {
                    let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
                    // `stamp == 0` is a loading-screen prewarm (`prewarm_heap_pass_tick`):
                    // mirror cold buffer slots into `Picks` and advance `picks.passes`
                    // without touching `pending_refresh` or `ASYNC_HEAP_COMPLETED`.
                    if stamp != 0 {
                        if let Some((spans, ..)) = result.as_ref() {
                            let slot = (stamp as usize) & 1;
                            st.pending_refresh[slot] = Some((stamp, frame, spans.clone()));
                            ASYNC_HEAP_PENDING_MASK.store(
                                pending_refresh_mask(&st.pending_refresh),
                                Ordering::Release,
                            );
                            if st.last_heap == heap_addr {
                                st.completed_heap = heap_addr;
                            }
                        }
                        if stamp > st.completed {
                            st.completed = stamp;
                            ASYNC_HEAP_COMPLETED.store(stamp, Ordering::Release);
                        }
                    }
                    st.busy = false;
                    worker.done_cond.notify_all();
                }
                crate::descriptor::release_heap(heap_this);
                if let Some((spans, slots_len, timings)) = result {
                    if stamp != 0 {
                        record_heap_pass_stats(frame, slots_len, &spans, &timings);
                    } else if slots_len > 0 {
                        tracing::debug!(
                            frame,
                            all = timings.all,
                            slots = slots_len,
                            spans = spans.all.len(),
                            ms = timings.started.elapsed().as_millis(),
                            "heap_pass: load-screen prewarm completed"
                        );
                    }
                }
            }
        });
        match spawned {
            Ok(_) => {
                tracing::info!("heap_pass: async off-thread worker started (LARP_HEAP_PASS_ASYNC=1)");
                Some(worker)
            }
            Err(e) => {
                tracing::warn!(error = %e, "heap_pass: failed to start larp-heap-pass worker; falling back to inline");
                None
            }
        }
    })
}

/// Periodic loading-screen tick (called from `Host::present` every ~250 ms
/// while `world_frames_drawn() == 0`) that pre-mirrors cold buffer views on
/// `larp-heap-pass` (`stamp = 0`) so World Frame 0 hits the fast incremental
/// path (`17F-2`). Allocates 0 bytes VRAM (`buffer_srv`/`buffer_uav` call
/// read-only `shadow::found()`).
pub(crate) fn prewarm_heap_pass_tick() {
    if !heap_pass_prewarm_enabled()
        || !heap_pass_async_enabled()
        || crate::hitch::world_frames_drawn() != 0
    {
        return;
    }
    let heaps = crate::descriptor::initialized_view_heaps();
    if heaps.is_empty() {
        return;
    }
    let mut enqueued = false;
    for heap_this in heaps {
        let mut transferred = false;
        if !enqueued {
            let heap = crate::descriptor::heap(heap_this);
            if let Some(host) = heap.host() {
                let mut needs_work = host.has_buffer_changes();
                if !needs_work && host.has_buffers()
                    && let Ok(kept) = HEAP_PICKS.try_lock()
                {
                    let passes = kept
                        .as_ref()
                        .and_then(|m| m.get(&(std::ptr::from_ref(host) as usize)))
                        .map_or(0, |p| p.passes);
                    needs_work = passes == 0;
                }
                if needs_work
                    && let Some(worker) = async_heap_worker()
                {
                    let frame = crate::frame::current();
                    let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
                    if st.queue.is_empty() && !st.busy {
                        st.queue.push_back((heap_this as usize, 0, frame));
                        drop(st);
                        worker.work_cond.notify_one();
                        transferred = true;
                        enqueued = true;
                    }
                }
            }
        }
        if !transferred {
            crate::descriptor::release_heap(heap_this);
        }
    }
}

/// Wave 3 (`V3-3.1`): kicks off frame `frame`'s `larp-heap-pass` immediately at
/// `frame::begin` instead of waiting lazily for the first draw call, giving the
/// background thread the entire subrender window before `larp-submit` needs it.
/// Reads `st.last_heap` and takes `object::add_ref` strictly inside `worker.state.lock()`
/// so the held heap pointer can never race with a concurrent heap swap.
pub(crate) fn kick_async_heap_pass_at_frame_begin(frame: u64) {
    if !heap_pass_async_enabled() || ASYNC_HEAP_LAST_HEAP.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(worker) = ASYNC_HEAP_WORKER.get().and_then(|w| *w) else {
        return;
    };
    let stamp = frame.saturating_add(1);
    if ASYNC_HEAP_CLAIMED.load(Ordering::Acquire) >= stamp {
        return;
    }
    let queued = {
        let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
        let heap = st.last_heap;
        if heap != 0 && ASYNC_HEAP_CLAIMED.fetch_max(stamp, Ordering::AcqRel) < stamp {
            crate::object::add_ref(heap as This);
            st.queue.push_back((heap, stamp, frame));
            true
        } else {
            false
        }
    };
    if queued {
        worker.work_cond.notify_one();
    }
}

/// Submit-thread fast path for `LARP_VIEW_PASS_CATCHUP` replacing the double-locked,
/// allocating `State::heap_catch_up` call inside `wait_async_heap_pass_for_submit`:
/// - Reuses TLS scratch buffers (`results`, `asks`, `seen_only_held`) with zero steady-state allocs.
/// - Skips the pre-drain `HEAP_PICKS.lock()` when `known_initialized` proves `picks.passes >= 1`
///   for the refcounted `st.last_heap` (ABA-safe).
/// - Mirrors dirty slots completely unlocked (`HeapMirrorPool` when `>= HEAP_PASS_PAR_MIN_SLOTS`).
/// - Leaves `picks.retired_*` for `larp-heap-pass` to send to `larp-reaper` off the submit thread.
fn heap_catch_up_for_submit(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    list: &HostList,
    known_initialized: bool,
) -> Option<usize> {
    #[derive(Default)]
    struct CatchUpScratch {
        slots: Vec<u32>,
        results: Vec<SlotMirror>,
        asks: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        seen_only_held: crate::host::FastSet<usize>,
    }
    thread_local! {
        static CATCHUP_SCRATCH: std::cell::RefCell<CatchUpScratch> =
            std::cell::RefCell::new(CatchUpScratch::default());
    }
    struct ScratchGuard(CatchUpScratch);
    impl Drop for ScratchGuard {
        fn drop(&mut self) {
            self.0.slots.clear();
            if self.0.slots.capacity() > 16_384 {
                self.0.slots.shrink_to(2048);
            }
            self.0.results.clear();
            if self.0.results.capacity() > 16_384 {
                self.0.results.shrink_to(2048);
            }
            self.0.asks.clear();
            if self.0.asks.capacity() > 8_192 {
                self.0.asks.shrink_to(1024);
            }
            self.0.seen_only_held.clear();
            if self.0.seen_only_held.capacity() > 8_192 {
                self.0.seen_only_held.shrink_to(1024);
            }
            let taken = std::mem::take(&mut self.0);
            let _ = CATCHUP_SCRATCH.try_with(|c| {
                if let Ok(mut slot) = c.try_borrow_mut() {
                    *slot = taken;
                }
            });
        }
    }

    let _zone = larp_tracy::zone_fine!("heap_wait: catch_up");
    let t0 = std::time::Instant::now();
    let mut guard = ScratchGuard(CATCHUP_SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut())));
    let CatchUpScratch { slots, results, asks, seen_only_held } = &mut guard.0;
    if known_initialized {
        let _drain_zone = larp_tracy::zone_fine!("heap_catchup: drain");
        host.buffer_changes_into(slots);
    } else {
        let _drain_zone = larp_tracy::zone_fine!("heap_catchup: drain");
        let kept = larp_tracy::lock_mutex(&HEAP_PICKS, larp_tracy::location!("lock wait: HEAP_PICKS"));
        let Some(picks) = kept.as_ref().and_then(|m| m.get(&(std::ptr::from_ref(host) as usize))) else {
            return None;
        };
        if picks.passes == 0 {
            return None;
        }
        host.buffer_changes_into(slots);
    }
    let t_after_drain = std::time::Instant::now();
    HEAP_CATCHUP_DRAIN_US.fetch_add(t_after_drain.saturating_duration_since(t0).as_micros() as u64, Ordering::Relaxed);
    HEAP_CATCHUP_CALLS.fetch_add(1, Ordering::Relaxed);
    if slots.is_empty() {
        HEAP_CATCHUP_EMPTY.fetch_add(1, Ordering::Relaxed);
        return Some(0);
    }
    HEAP_CATCHUP_SLOTS.fetch_add(slots.len() as u64, Ordering::Relaxed);

    results.clear();
    {
        let _mirror_zone = larp_tracy::zone_fine!("heap_catchup: mirror");
        if slots.len() >= HEAP_PASS_PAR_MIN_SLOTS && heap_pass_parallel_enabled() {
            HEAP_CATCHUP_PAR.fetch_add(1, Ordering::Relaxed);
            results.resize_with(slots.len(), || SlotMirror::Replace { picked: None, retry: false });
            HeapMirrorPool::get().run(heap, host, slots, results);
        } else {
            results.reserve(slots.len());
            let _walk = crate::descriptor::host::HeapPassWalk::enter();
            let _retire_batch = crate::descriptor::host::batch_retire_guard();
            let prime = slots.len().min(4);
            for &next_idx in &slots[..prime] {
                prefetch_heap_mirror_slot(heap, host, next_idx);
            }
            for (pos, &index) in slots.iter().enumerate() {
                if let Some(&next_idx) = slots.get(pos + 4) {
                    prefetch_heap_mirror_slot(heap, host, next_idx);
                }
                results.push(mirror_heap_slot(heap, host, index));
            }
        }
    }
    let t_after_mirror = std::time::Instant::now();
    flush_pick_path_tls();
    HEAP_CATCHUP_MIRROR_US.fetch_add(
        t_after_mirror.saturating_duration_since(t_after_drain).as_micros() as u64,
        Ordering::Relaxed,
    );

    asks.clear();
    seen_only_held.clear();
    let (mut n_held, mut n_none, mut n_copy, mut n_unchanged) = (0u64, 0u64, 0u64, 0u64);
    {
        let _replace_zone = larp_tracy::zone_fine!("heap_catchup: replace");
        let mut kept = larp_tracy::lock_mutex(&HEAP_PICKS, larp_tracy::location!("lock wait: HEAP_PICKS"));
        if let Some(picks) = kept.as_mut().and_then(|m| m.get_mut(&(std::ptr::from_ref(host) as usize))) {
            debug_assert!(!known_initialized || picks.passes > 0);
            let prime = slots.len().min(4);
            for &next_idx in &slots[..prime] {
                picks.prefetch_slot(next_idx);
            }
            let mut last_only_held_ptr: usize = 0;
            for (pos, (&index, outcome)) in slots.iter().zip(results.drain(..)).enumerate() {
                if let Some(&next_idx) = slots.get(pos + 4) {
                    picks.prefetch_slot(next_idx);
                }
                let SlotMirror::Replace { picked: now, retry } = outcome else {
                    n_held += 1;
                    continue;
                };
                if retry {
                    picks.retry.push(index);
                }
                if now.is_none() {
                    n_none += 1;
                } else if let Some((shadow, from, to)) = now.as_ref().and_then(|p| p.copy.as_ref()) {
                    n_copy += 1;
                    let ptr = std::sync::Arc::as_ptr(shadow) as usize;
                    if ptr != last_only_held_ptr {
                        if shadow.only_held() {
                            last_only_held_ptr = ptr;
                            if seen_only_held.insert(ptr) {
                                asks.push((shadow.clone(), *from, *to));
                            }
                        } else {
                            asks.push((shadow.clone(), *from, *to));
                        }
                    }
                }
                if picks.replace(index, now) {
                    n_unchanged += 1;
                }
            }
        }
    }
    if n_held != 0 {
        HEAP_CATCHUP_HELD.fetch_add(n_held, Ordering::Relaxed);
    }
    if n_none != 0 {
        HEAP_CATCHUP_NONE.fetch_add(n_none, Ordering::Relaxed);
    }
    if n_copy != 0 {
        HEAP_CATCHUP_COPY.fetch_add(n_copy, Ordering::Relaxed);
    }
    if n_unchanged != 0 {
        HEAP_CATCHUP_UNCHANGED.fetch_add(n_unchanged, Ordering::Relaxed);
    }
    let t_after_replace = std::time::Instant::now();
    HEAP_CATCHUP_REPLACE_US.fetch_add(
        t_after_replace.saturating_duration_since(t_after_mirror).as_micros() as u64,
        Ordering::Relaxed,
    );

    {
        let _refresh_zone = larp_tracy::zone_fine!("heap_catchup: refresh");
        for (shadow, from, to) in asks.drain(..) {
            shadow.refresh(list, from, to - from, Ask::sized(Who::HeapViews, to - from));
        }
    }
    HEAP_CATCHUP_REFRESH_US.fetch_add(
        t_after_replace.elapsed().as_micros() as u64,
        Ordering::Relaxed,
    );
    Some(slots.len())
}

/// Ensures any off-thread `HeapPass` up through `need_stamp` has completed
/// before `Host::submit` plans/executes a submission whose lists bound the
/// view heap, and attaches the pass's buffer-copy refreshes to `target`.
pub(crate) fn wait_async_heap_pass_for_submit(need_stamp: u64, target: &HostList) {
    if need_stamp == 0 {
        return;
    }
    if ASYNC_HEAP_COMPLETED.load(Ordering::Acquire) >= need_stamp
        && ASYNC_HEAP_PENDING_MASK.load(Ordering::Acquire) == 0
        && (!view_pass_catchup_enabled() || !crate::descriptor::host::any_buffer_changes())
    {
        return;
    }
    let Some(worker) = ASYNC_HEAP_WORKER.get().and_then(|w| *w) else {
        return;
    };
    let _zone = larp_tracy::zone_fine!("submit: wait async heap pass");
    HEAP_WAIT_CALLS.fetch_add(1, Ordering::Relaxed);
    let t_enter = std::time::Instant::now();
    if ASYNC_HEAP_COMPLETED.load(Ordering::Acquire) < need_stamp {
        if spin_wait_completed(&ASYNC_HEAP_COMPLETED, need_stamp, ASYNC_HEAP_SPIN_ITERS) {
            HEAP_WAIT_SPIN_HITS.fetch_add(1, Ordering::Relaxed);
        }
    }
    let (pending, catchup_heap, completed_heap_matches_last) = {
        let _wait_zone = larp_tracy::zone_fine!("heap_wait: done_cond");
        let mut st = worker.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        while st.completed < need_stamp {
            waited = true;
            st = worker.done_cond.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if waited {
            HEAP_WAIT_COND_WAITS.fetch_add(1, Ordering::Relaxed);
        }
        // Drain every pending refresh with `stamp <= need_stamp` while preserving any
        // newer frame's pre-kicked refresh (`stamp > need_stamp`) in its double-buffer slot!
        let (taken, n) = drain_pending_refreshes(&mut st.pending_refresh, need_stamp);
        if n != 0 {
            ASYNC_HEAP_PENDING_MASK.store(pending_refresh_mask(&st.pending_refresh), Ordering::Release);
        }
        let heap = if view_pass_catchup_enabled()
            && st.last_heap != 0
            && crate::descriptor::host::any_buffer_changes()
        {
            crate::object::add_ref(st.last_heap as This);
            st.last_heap
        } else {
            0
        };
        let initialized = heap != 0 && completed_heap_matches(st.completed_heap, heap);
        (taken, heap, initialized)
    };
    let t_after_done = std::time::Instant::now();
    HEAP_WAIT_DONE_US.fetch_add(t_after_done.saturating_duration_since(t_enter).as_micros() as u64, Ordering::Relaxed);
    let mut had_pending = false;
    {
        let _apply_zone = larp_tracy::zone_fine!("heap_wait: apply_refresh");
        for item in pending.into_iter().flatten() {
            had_pending = true;
            let (_, frame, spans) = item;
            apply_heap_pass_refresh(target, &spans, frame);
        }
    }
    let t_after_apply = std::time::Instant::now();
    if had_pending {
        HEAP_WAIT_APPLY_US.fetch_add(
            t_after_apply.saturating_duration_since(t_after_done).as_micros() as u64,
            Ordering::Relaxed,
        );
    }
    if catchup_heap != 0 {
        let heap_this = catchup_heap as This;
        let heap = crate::descriptor::heap(heap_this);
        if let Some(host) = heap.host()
            && host.has_buffer_changes()
        {
            heap_catch_up_for_submit(heap, host, target, completed_heap_matches_last);
        }
        crate::descriptor::release_heap(heap_this);
        HEAP_WAIT_CATCHUP_US.fetch_add(t_after_apply.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    maybe_log_heap_wait_stats(t_after_apply);
}

pub(super) fn apply_heap_pass_refresh(list: &HostList, spans: &std::sync::Arc<crate::host::HeapPassSpans>, frame: u64) {
    list.heap_pass_refresh(spans, frame);
}

pub(super) struct HeapPassTimings {
    pub(super) started: std::time::Instant,
    pub(super) lock_dur: std::time::Duration,
    pub(super) buf_dur: std::time::Duration,
    pub(super) name_dur: std::time::Duration,
    pub(super) sort_dur: std::time::Duration,
    pub(super) defer_dur: std::time::Duration,
    pub(super) t_collect: std::time::Duration,
    pub(super) pool_dur: std::time::Duration,
    pub(super) replace_dur: std::time::Duration,
    pub(super) serial_dur: std::time::Duration,
    pub(super) t_mirror: std::time::Duration,
    pub(super) all: bool,
}

pub(super) fn record_heap_pass_stats(
    frame: u64,
    slots_len: usize,
    spans: &std::sync::Arc<crate::host::HeapPassSpans>,
    timings: &HeapPassTimings,
) {
    HEAP_PASS_VIEWS[0].fetch_add(slots_len as u64, Ordering::Relaxed);
    HEAP_PASS_VIEWS[1].fetch_add(spans.all.len() as u64, Ordering::Relaxed);
    HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
    let pass_us = timings.started.elapsed().as_micros() as u64;
    HEAP_BUFFER_MICROS.fetch_add(pass_us, Ordering::Relaxed);
    crate::hitch::record_extra(crate::hitch::Extra::HeapPass, pass_us, spans.all.len() as u64);
    if pass_us >= 5_000 && crate::hitch::enabled() {
        let collect_ms = timings.t_collect.as_secs_f64() * 1000.0;
        let lock_ms = timings.lock_dur.as_secs_f64() * 1000.0;
        let buf_ms = timings.buf_dur.as_secs_f64() * 1000.0;
        let name_ms = timings.name_dur.as_secs_f64() * 1000.0;
        let sort_ms = timings.sort_dur.as_secs_f64() * 1000.0;
        let defer_ms = timings.defer_dur.as_secs_f64() * 1000.0;
        let win_skip = HEAP_WINDOW_INDEX_STATS[0].load(Ordering::Relaxed);
        let win_hit = HEAP_WINDOW_INDEX_STATS[1].load(Ordering::Relaxed);
        let win_probe = HEAP_WINDOW_INDEX_STATS[2].load(Ordering::Relaxed);
        let pool_ms = timings.pool_dur.as_secs_f64() * 1000.0;
        let serial_ms = timings.serial_dur.as_secs_f64() * 1000.0;
        let replace_ms = timings.replace_dur.as_secs_f64() * 1000.0;
        let mirror_ms = (timings.t_mirror.saturating_sub(timings.t_collect)).as_secs_f64() * 1000.0;
        let refresh_ms = (timings.started.elapsed().saturating_sub(timings.t_mirror)).as_secs_f64() * 1000.0;
        tracing::warn!(
            target: "larp_gpu::hitch",
            "heap_pass_detail frame={frame} all={} slots={slots_len} spans={} total_ms={:.1} collect_ms={collect_ms:.1} (lock={lock_ms:.1} buf={buf_ms:.1} name={name_ms:.1} sort={sort_ms:.1} defer={defer_ms:.1} win_idx={win_skip}/{win_hit}/{win_probe}) mirror_ms={mirror_ms:.1} (pool={pool_ms:.1} serial={serial_ms:.1} replace={replace_ms:.1}) refresh_ms={refresh_ms:.1}",
            timings.all,
            spans.all.len(),
            pass_us as f64 / 1000.0,
        );
    }
}

/// Conflict-free per-pass `(from, to) -> bool` cache backed by a reusable
/// `FastMap` plus a 1-entry inline MRU slot (`(0, 0)` is an unused sentinel
/// because `should_skip_stale_taken_slot` guarantees `to > from`). Eliminates
/// 32-entry direct-mapped thrashing against `regions::touches_taken` /
/// `shadow::keep_mirror` during `run_heap_pass_core` `slots.retain`.
pub(super) struct StaleWatchBoolCache<'a> {
    pub(super) last: ((u64, u64), bool),
    pub(super) map: &'a mut crate::host::FastMap<(u64, u64), bool>,
}

impl<'a> StaleWatchBoolCache<'a> {
    #[inline(always)]
    pub(super) fn new(map: &'a mut crate::host::FastMap<(u64, u64), bool>) -> Self {
        map.clear();
        Self { last: ((0, 0), false), map }
    }

    #[inline(always)]
    pub(super) fn get_or_compute(&mut self, from: u64, to: u64, f: impl FnOnce(u64, u64) -> bool) -> bool {
        let key = (from, to);
        if self.last.0 == key {
            return self.last.1;
        }
        let v = match self.map.entry(key) {
            std::collections::hash_map::Entry::Occupied(o) => *o.get(),
            std::collections::hash_map::Entry::Vacant(vac) => *vac.insert(f(from, to)),
        };
        self.last = (key, v);
        v
    }
}

/// Core once-per-frame descriptor-heap buffer sweep (`Picks` update + descriptor
/// mirroring + cached span snapshot). Runs either on `larp-heap-pass` (default)
/// or inline when `LARP_HEAP_PASS_ASYNC=0`.
pub(super) fn run_heap_pass_core(
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
    frame: u64,
) -> (std::sync::Arc<crate::host::HeapPassSpans>, usize, HeapPassTimings) {
    let _zone = larp_tracy::zone!("heap_pass: core sweep");
    let started = std::time::Instant::now();
    // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
    let mut kept = larp_tracy::lock_mutex(&HEAP_PICKS, larp_tracy::location!("lock wait: HEAP_PICKS"));
    let lock_dur = started.elapsed();
    let picks = kept
        .get_or_insert_with(Default::default)
        .entry(std::ptr::from_ref(host) as usize)
        .or_default();
    let seq = crate::descriptor::stage::seq();
    let ended = crate::descriptor::ended_count();
    let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
    let entries = crate::descriptor::ended_in(picks.ended, ended);
    let mut slots = host.buffer_changes();
    let written = slots.len();
    let may_add_non_written = picks.passes == 0
        || !picks.retry.is_empty()
        || changes.as_ref().is_none_or(|c| !c.ranges.is_empty() || !c.taken.is_empty())
        || entries.as_ref().is_none_or(|e| !e.is_empty());
    let mut written_slots = std::mem::take(&mut picks.written_scratch);
    written_slots.clear();
    if may_add_non_written && written > 0 {
        written_slots.extend_from_slice(&slots);
        written_slots.sort_unstable();
        written_slots.dedup();
    }
    slots.append(&mut picks.retry);
    let t_after_buf = started.elapsed();
    let buf_dur = t_after_buf.saturating_sub(lock_dur);
    let mut why = [0u64; 5];
    let all = match (picks.passes, changes, entries) {
        (1.., Some(changes), Some(entries)) => {
            let before_releases = slots.len();
            for entry in entries {
                if let Some(at) = picks.by_entry.get(&entry) {
                    at.extend_into(&mut slots);
                }
            }
            let released = slots.len();
            picks.name_changed(&mut slots, changes);
            why[0] = written as u64;
            why[1] = (released - before_releases) as u64;
            why[2] = (slots.len() - released) as u64;
            false
        }
        (passes, changes_opt, entries_opt) => {
            if passes > 0 {
                static LOGGED_FALLBACK: AtomicU64 = AtomicU64::new(0);
                let n = LOGGED_FALLBACK.fetch_add(1, Ordering::Relaxed);
                if n < 16 || n.is_power_of_two() {
                    tracing::warn!(
                        frame,
                        passes,
                        changes_overflow = changes_opt.is_none(),
                        entries_overflow = entries_opt.is_none(),
                        picks_seq = picks.seq,
                        seq,
                        picks_ended = picks.ended,
                        ended,
                        "heap_pass: mid-run all=true fallback triggered (log overflow)"
                    );
                }
            }
            slots.extend(host.buffer_slots());
            for (page_idx, page) in picks.slots.iter().enumerate() {
                if let Some(page) = page.as_deref() {
                    let base = (page_idx << PICKS_PAGE_BITS) as u32;
                    for (off, s) in page.iter().enumerate() {
                        if s.is_some() {
                            slots.push(base + off as u32);
                        }
                    }
                }
            }
            true
        }
    };
    let t_after_name = started.elapsed();
    let name_dur = t_after_name.saturating_sub(t_after_buf);
    slots.sort_unstable();
    slots.dedup();
    let t_after_sort = started.elapsed();
    let sort_dur = t_after_sort.saturating_sub(t_after_name);
    if all {
        why[3] = slots.len() as u64;
        if picks.passes == 0 && slots.len() > 1024 {
            picks.by_entry.reserve(slots.len());
            picks.by_watch_small.reserve((slots.len() / 8).max(2048));
            picks.spans.reserve(8192);
            picks.span_index.reserve(8192);
        }
    }
    picks.seq = seq;
    picks.ended = ended;
    picks.passes += 1;
    // Skip untouched pre-reset slots whose previously watched range overlaps
    // GPU-taken memory with no registered buffer (`#5071`), before both the
    // parallel `HeapMirrorPool` and serial mirroring paths.
    // Fast skip: if every slot came from `buffer_changes()`, `was_written` is
    // true for all of them so `defer_taken` can never fire.
    let defer_start = started.elapsed();
    if may_add_non_written && slots.len() > written_slots.len() {
        let mut w_pos = 0usize;
        let mut taken_map = std::mem::take(&mut picks.taken_watch_cache);
        let mut reg_map = std::mem::take(&mut picks.reg_watch_cache);
        let mut live_placed_cache = std::mem::take(&mut picks.live_placed_cache);
        live_placed_cache.clear();
        {
            let mut taken_cache = StaleWatchBoolCache::new(&mut taken_map);
            let mut reg_cache = StaleWatchBoolCache::new(&mut reg_map);
            slots.retain(|&index| {
                while w_pos < written_slots.len() && written_slots[w_pos] < index {
                    w_pos += 1;
                }
                let was_written = w_pos < written_slots.len() && written_slots[w_pos] == index;
                !picks.defer_taken(
                    index,
                    was_written,
                    |from, to| {
                        taken_cache.get_or_compute(from, to, |from, to| {
                            crate::regions::touches_taken(from as usize, (to - from) as usize)
                        })
                    },
                    |from, to| {
                        reg_cache.get_or_compute(from, to, |from, to| crate::shadow::keep_mirror(from, to - from))
                    },
                    || {
                        heap.handle(index)
                            .is_some_and(|h| crate::descriptor::is_live_placed_buffer_cached(h, &mut live_placed_cache))
                    },
                )
            });
        }
        taken_map.clear();
        if taken_map.capacity() > 4096 {
            taken_map.shrink_to(512);
        }
        reg_map.clear();
        if reg_map.capacity() > 4096 {
            reg_map.shrink_to(512);
        }
        live_placed_cache.clear();
        if live_placed_cache.capacity() > 4096 {
            live_placed_cache.shrink_to(512);
        }
        picks.taken_watch_cache = taken_map;
        picks.reg_watch_cache = reg_map;
        picks.live_placed_cache = live_placed_cache;
    } else {
        #[cfg(feature = "diagnostics")]
        if !may_add_non_written && written > 0 && crate::perf_flags::diag_checks() {
            written_slots.extend_from_slice(&slots);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = &mut written_slots;
    }
    let defer_dur = started.elapsed().saturating_sub(defer_start);
    #[cfg(feature = "diagnostics")]
    let named = slots.len();
    #[cfg(feature = "diagnostics")]
    if !all && crate::perf_flags::diag_checks() {
        let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
        let swept = host.buffer_slots_from(picks.cursor, share);
        picks.cursor = match swept.last() {
            Some(&last) if swept.len() == share => last.saturating_add(1),
            _ => 0,
        };
        for slot in swept {
            if slots[..named].binary_search(&slot).is_err() {
                slots.push(slot);
            }
        }
        why[4] = (slots.len() - named) as u64;
    }
    for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
        count.fetch_add(n, Ordering::Relaxed);
    }
    let t_collect = started.elapsed();
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    #[cfg(feature = "diagnostics")]
    let par_len = if crate::perf_flags::diag_checks() { named } else { slots.len() };
    #[cfg(not(feature = "diagnostics"))]
    let par_len = slots.len();
    let mut pool_dur = std::time::Duration::ZERO;
    let mut replace_dur = std::time::Duration::ZERO;
    let serial_start = if par_len >= HEAP_PASS_PAR_MIN_SLOTS && heap_pass_parallel_enabled() {
        let mut results = std::mem::take(&mut picks.results_scratch);
        results.clear();
        results.resize_with(par_len, || SlotMirror::Replace { picked: None, retry: false });
        HeapMirrorPool::get().run(heap, host, &slots[..par_len], &mut results);
        let t_after_pool = started.elapsed();
        pool_dur = t_after_pool.saturating_sub(t_collect);
        if alive && let Some(why) = crate::descriptor::host::device_removed() {
            alive = false;
            GONE.store(true, Ordering::Relaxed);
            tracing::error!(why, slots = par_len, "host device: removed during parallel heap buffer pass");
            crate::host::log_removal_context();
        }
        for (&index, outcome) in slots[..par_len].iter().zip(results.drain(..)) {
            if let SlotMirror::Replace { picked: now, retry } = outcome {
                if retry {
                    picks.retry.push(index);
                }
                if now.is_some() || picks.slot_get(index).is_some() {
                    picks.replace(index, now);
                }
            }
        }
        replace_dur = started.elapsed().saturating_sub(t_after_pool);
        picks.results_scratch = results;
        par_len
    } else {
        0
    };
    let mut serial_dur = std::time::Duration::ZERO;
    if serial_start < slots.len() {
        let t_serial_start = started.elapsed();
        let _walk = crate::descriptor::host::HeapPassWalk::enter();
        let _retire_batch = crate::descriptor::host::batch_retire_guard();
        for (n, &index) in slots.iter().enumerate().skip(serial_start) {
            if host.buffer_slot_held(index) {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            let swept = (n >= named).then(|| {
                (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count())
            });
            let handle = heap.handle(index);
            #[cfg(feature = "diagnostics")]
            if n >= named
                && picks.defer_taken(
                    index,
                    written_slots.binary_search(&index).is_ok(),
                    |from, to| crate::regions::touches_taken(from as usize, (to - from) as usize),
                    |from, to| crate::shadow::keep_mirror(from, to - from),
                    || {
                        matches!(
                            handle.and_then(crate::descriptor::view),
                            Some(crate::descriptor::View::Placed(_, resource, _)) if resource[0] == 1
                        )
                    },
                )
            {
                continue;
            }
            let (view, now) = match handle {
                Some(h) => {
                    #[cfg(feature = "diagnostics")]
                    let (view, installed) = host.pick_buffer_slot(index, h);
                    #[cfg(not(feature = "diagnostics"))]
                    let installed = host.pick_buffer_slot_no_view(index, h);
                    #[cfg(not(feature = "diagnostics"))]
                    let view: Option<()> = None;
                    if installed.held {
                        continue;
                    }
                    if alive
                        && n % 64 == 63
                        && let Some(why) = crate::descriptor::host::device_removed()
                    {
                        alive = false;
                        GONE.store(true, Ordering::Relaxed);
                        let last: Vec<String> = slots[n - 63..=n]
                            .iter()
                            .filter_map(|&i| {
                                crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}"))
                            })
                            .map(|s| s.chars().take(200).collect())
                            .collect();
                        tracing::error!(
                            why,
                            slot = index,
                            "host device: removed while buffer views of the heap were made; one of: {last:#?}"
                        );
                        crate::host::log_removal_context();
                    }
                    let (picked, retry) = resolve_buffer_pick(host, index, installed);
                    if retry {
                        picks.retry.push(index);
                    }
                    (view, picked)
                }
                None => (None, None),
            };
            #[cfg(not(feature = "diagnostics"))]
            let _ = view;
            #[cfg(feature = "diagnostics")]
            if let Some((written, seq_then, ended_then)) = swept
                && let before = picks.slot_get(index)
                && let Some(what) = Picks::unheard(before, view.is_some(), now.as_ref())
                && !written
            {
                let watches = [
                    before.map(|p| (p.watch, p.window)),
                    now.as_ref().map(|p| (p.watch, p.window)),
                ];
                let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                    let told = JoinedChanges::new(told);
                    watches.iter().flatten().any(|&(watch, window)| {
                        meets(&told.ranges, watch)
                            || (window
                                && !told.taken.is_empty()
                                && meets(&told.taken, crate::shadow::window_watch(watch)))
                    })
                });
                let released = crate::descriptor::ended_in(ended, ended_then).is_none_or(|gone| {
                    before.and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry))
                });
                if !changed && !released {
                    HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                        const WHAT: [&str; 5] = [
                            "its view had ended",
                            "its memory has no copy any more",
                            "its memory has a copy where it had none",
                            "its memory has another copy",
                            "its view reads another range of the same copy",
                        ];
                        let text: String = view
                            .as_ref()
                            .map(|v| format!("{v:?}"))
                            .unwrap_or_default()
                            .chars()
                            .take(200)
                            .collect();
                        tracing::warn!(
                            slot = index,
                            found = WHAT[what],
                            watched = ?before.map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                            entry = ?before.and_then(|p| p.entry),
                            view = %text,
                            "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                             first 32 are said)"
                        );
                    }
                }
            }
            picks.replace(index, now);
        }
        serial_dur = started.elapsed().saturating_sub(t_serial_start);
    }
    written_slots.clear();
    if written_slots.capacity() > 16_384 {
        written_slots.shrink_to(2048);
    }
    picks.written_scratch = written_slots;
    let t_mirror = started.elapsed();
    let views = picks.views;
    let spans = picks.cached_spans();
    let retired = picks.take_retired();
    drop(kept);
    if let Some(retired) = retired {
        crate::host::reap_now(0, retired);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        let bytes: u64 = if u64::from(views) > 0 { spans.total_bytes } else { 0 };
        tracing::debug!(
            frame,
            slots = slots.len(),
            views,
            copies = spans.all.len(),
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views picked by index: those of the heap made ready"
        );
    }
    (
        spans,
        slots.len(),
        HeapPassTimings {
            started,
            lock_dur,
            buf_dur,
            name_dur,
            sort_dur,
            defer_dur,
            t_collect,
            pool_dur,
            replace_dur,
            serial_dur,
            t_mirror,
            all,
        },
    )
}

/// Threshold separating bucket-indexed small watched ranges (`<= 4 MiB`,
/// spanning at most 2 buckets of `SMALL_WATCH_MAX` bytes for O(1) swap-remove)
/// from rare large watched ranges (`> 4 MiB`, linear scan).
pub(super) const SMALL_WATCH_SHIFT: u32 = 22;
pub(super) const SMALL_WATCH_MAX: u64 = 1 << SMALL_WATCH_SHIFT;

#[inline]
pub(super) fn small_watch_buckets(watch: (u64, u64)) -> Option<(u64, Option<u64>)> {
    let (start, end) = watch;
    if end.saturating_sub(start) > SMALL_WATCH_MAX {
        return None;
    }
    let b0 = start >> SMALL_WATCH_SHIFT;
    let b1 = if end > start { (end - 1) >> SMALL_WATCH_SHIFT } else { b0 };
    debug_assert!(b1 == b0 || b1 == b0 + 1);
    Some((b0, (b1 != b0).then_some(b1)))
}

pub(super) const PICKS_PAGE_BITS: u32 = 9;
pub(super) const PICKS_PAGE: usize = 1 << PICKS_PAGE_BITS;
pub(super) const PICKS_PAGE_MASK: usize = PICKS_PAGE - 1;

/// Per-slot record stored inside `Picks::slots` alongside intrusive O(1)
/// swap-remove indices into `by_entry`, `by_watch_small`/`by_watch_large`,
/// and `by_window`.
pub(super) struct PickedSlot {
    pub(super) picked: Picked,
    pub(super) entry_pos: u32,
    pub(super) watch_pos: [u32; 2],
    pub(super) window_pos: u32,
}

/// Compact slot list for `Picks::by_entry`: inline for the 99% single-slot case
/// (zero heap allocations) with O(1) intrusive `swap_remove` for shared entries
/// instead of O(N) linear `Vec` scans.
pub(super) enum EntrySlots {
    One(u32),
    Many(Vec<u32>),
}

impl EntrySlots {
    #[inline]
    pub(super) fn push(&mut self, slot: u32) -> u32 {
        match self {
            Self::One(existing) => {
                let first = *existing;
                debug_assert_ne!(first, slot);
                *self = Self::Many(vec![first, slot]);
                1
            }
            Self::Many(list) => {
                let pos = list.len() as u32;
                list.push(slot);
                pos
            }
        }
    }

    #[inline]
    pub(super) fn extend_into(&self, out: &mut Vec<u32>) {
        match self {
            Self::One(s) => out.push(*s),
            Self::Many(list) => out.extend_from_slice(list),
        }
    }

    #[cfg(test)]
    pub(super) fn contains(&self, slot: u32) -> bool {
        match self {
            Self::One(s) => *s == slot,
            Self::Many(list) => list.contains(&slot),
        }
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
#[derive(Default)]
pub(super) struct Picks {
    pub(super) passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    pub(super) seq: u64,
    pub(super) ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    pub(super) cursor: u32,
    /// Two-level paged slot table (`512` slots / ~32 KiB per allocated page):
    /// O(1) direct indexing without paying 30+ MB for sparse high descriptor indices.
    pub(super) slots: Vec<Option<Box<[Option<PickedSlot>]>>>,
    /// View-table entry -> descriptor slots naming that entry (O(1) hash map
    /// with intrusive `swap_remove` indices stored in `PickedSlot::entry_pos`).
    pub(super) by_entry: crate::host::FastMap<u32, EntrySlots>,
    /// Small watched ranges (`len <= SMALL_WATCH_MAX`) bucketed by
    /// `addr >> SMALL_WATCH_SHIFT` (`4 MiB`), each spanning at most 2 buckets
    /// with intrusive O(1) `swap_remove` (replaces 85k-node `BTreeSet`).
    pub(super) by_watch_small: crate::host::FastMap<u64, Vec<(u64, u64, u32)>>,
    /// Rare watched ranges larger than `SMALL_WATCH_MAX` with intrusive O(1) `swap_remove`.
    pub(super) by_watch_large: crate::host::FastMap<(u64, u64), Vec<u32>>,
    /// Loose-window slots (`window == true`) bucketed by aligned
    /// `shadow::window_watch(watch)` grid range with intrusive O(1)
    /// `swap_remove` (replaces linear per-slot scans over tens of thousands of
    /// window slots during `name_changed`, `#6873`).
    pub(super) by_window: crate::host::FastMap<(u64, u64), Vec<u32>>,
    /// Spatial 4 MiB bucket index of distinct `by_window` keys (`len <= SMALL_WATCH_MAX`).
    pub(super) by_window_buckets: crate::host::FastMap<u64, Vec<(u64, u64)>>,
    /// Rare distinct `by_window` keys larger than `SMALL_WATCH_MAX`.
    pub(super) by_window_large: Vec<(u64, u64)>,
    /// Conservative `[min_ws, max_we)` envelope over all keys currently in `by_window`
    /// (reset to `(0, 0)` when `by_window` becomes empty).
    pub(super) window_min: u64,
    pub(super) window_max: u64,
    /// Contested or transient-alias slots to retry on the next pass (`#6873`).
    pub(super) retry: Vec<u32>,
    /// Mixed GPU/CPU gathered shadows currently referenced by the heap (`W9C-6`).
    pub(super) gathers: std::sync::Arc<[std::sync::Arc<crate::shadow::Shadow>]>,
    /// Per host copy that slots' views read: dense `Vec<Span>` indexed by
    /// `span_index` (`shadow_ptr -> vec index`) with a 1-entry MRU cache
    /// (`last_span = (shadow_ptr, vec_index)`) so contiguous descriptor slots
    /// referencing the same shadow skip repeated `FastMap` probes (`17F-2`).
    pub(super) spans: Vec<Span>,
    pub(super) span_index: crate::host::FastMap<usize, usize>,
    pub(super) last_span: (usize, usize),
    /// Cached pre-partitioned snapshot of `spans` (rebuilt only when `spans` mutates).
    pub(super) spans_cache: Option<std::sync::Arc<crate::host::HeapPassSpans>>,
    /// Deferred invalidation flag so multi-slot `picks.replace` batches drop/rebuild
    /// `spans_cache` at most once per `heap_pass` instead of per slot.
    pub(super) spans_dirty: bool,
    /// Invalidated last-ref `HeapPassSpans` snapshots deferred to `larp-reaper`
    /// at the end of `heap_pass` so dropping ~6,100 `Arc<Shadow>` refs and their
    /// COM resources never stalls the submit thread inside `picks.replace`.
    pub(super) retired_caches: Vec<std::sync::Arc<crate::host::HeapPassSpans>>,
    /// Last-ref `Arc<Shadow>` instances removed during `picks.replace`, deferred
    /// to `larp-reaper` at the end of `heap_pass`.
    pub(super) retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// Reusable scratch buffer for parallel `HeapMirrorPool` outputs.
    pub(super) results_scratch: Vec<SlotMirror>,
    /// Reusable scratch buffer for sorted/deduped written slots during `defer_taken`.
    pub(super) written_scratch: Vec<u32>,
    /// Conflict-free per-pass cache for `regions::touches_taken` during `slots.retain`.
    pub(super) taken_watch_cache: crate::host::FastMap<(u64, u64), bool>,
    /// Conflict-free per-pass cache for `shadow::keep_mirror` during `slots.retain`.
    pub(super) reg_watch_cache: crate::host::FastMap<(u64, u64), bool>,
    /// Per-pass `(generation << 32 | i) -> bool` cache for `is_live_placed_buffer_cached`.
    pub(super) live_placed_cache: crate::host::FastMap<u64, bool>,
    /// The slots whose view reads a copy.
    pub(super) views: u32,
}

/// Monotonic frame gate + mutex serializing `heap_pass` across concurrent
/// recording threads. Publishes the completed stamp (`frame.saturating_add(1)`)
/// with `Release` only after all descriptor mirroring and `heap_pass_refresh`
/// recording complete (`finish`), so concurrent threads never observe a half-done
/// pass or regress the gate on out-of-order frames.
pub(super) struct HeapPass<'a> {
    pub(super) completed: &'a AtomicU64,
    pub(super) stamp: u64,
    pub(super) _lock: std::sync::MutexGuard<'a, ()>,
}

impl<'a> HeapPass<'a> {
    pub(super) fn begin(completed: &'a AtomicU64, lock: &'a std::sync::Mutex<()>, frame: u64) -> Option<Self> {
        let stamp = frame.saturating_add(1);
        if completed.load(Ordering::Acquire) >= stamp {
            return None;
        }
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        (completed.load(Ordering::Relaxed) < stamp).then_some(Self { completed, stamp, _lock: guard })
    }

    pub(super) fn finish(self) {
        self.completed.store(self.stamp, Ordering::Release);
    }
}

thread_local! {
    pub(super) static DEFER_HEAP_PASS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the current thread as running a critical-path phase (lighting / RT BVH)
/// so synchronous fallback heap sweeps defer to a non-critical worker (`15-larpception`).
pub fn set_defer_heap_pass(defer: bool) {
    DEFER_HEAP_PASS.with(|d| d.set(defer));
}

/// Flat sorted `Vec<(u64, u32)>` threshold before promoting [`SpanEnds::Small`]
/// to dual `BTreeMap`s (`Multi`): keeps almost all multi-view shadow buffers in
/// contiguous L1-friendly memory instead of allocating `BTreeMap` nodes per slot.
pub(super) const SPAN_SMALL_MAX: usize = 32;

#[inline]
pub(super) fn span_vec_inc(v: &mut Vec<(u64, u32)>, key: u64) {
    match v.binary_search_by_key(&key, |&(k, _)| k) {
        Ok(i) => v[i].1 += 1,
        Err(i) => v.insert(i, (key, 1)),
    }
}

#[inline]
pub(super) fn span_vec_dec(v: &mut Vec<(u64, u32)>, key: u64) -> bool {
    if let Ok(i) = v.binary_search_by_key(&key, |&(k, _)| k) {
        v[i].1 -= 1;
        if v[i].1 == 0 {
            v.remove(i);
            return true;
        }
    }
    false
}

/// Start/end range multiset for one [`Span`]:
/// - `CountOnly(u32)` for `shadow.only_held()` copies (fed graphics heap, streamed
///   pieces, uploaded bufobjs, taken wcheap buffers — ~85–95% of all heap slots!)
///   whose per-view `(from, to)` endpoints are never read by `cached_spans()`,
///   eliminating 4 cold 60k-node `BTreeMap` lookups per streaming slot!
/// - `Single` inline for mirrored copies sharing one `(from, to)` range,
/// - `Small` flat sorted `Vec` up to [`SPAN_SMALL_MAX`] endpoints,
/// - `Multi` dual `BTreeMap`s only for high-cardinality mirrored buffers.
pub(super) enum SpanEnds {
    CountOnly(u32),
    Single {
        from: u64,
        to: u64,
        count: u32,
    },
    Small {
        min_from: u64,
        max_to: u64,
        from: Vec<(u64, u32)>,
        to: Vec<(u64, u32)>,
    },
    Multi {
        min_from: u64,
        max_to: u64,
        from: std::collections::BTreeMap<u64, u32>,
        to: std::collections::BTreeMap<u64, u32>,
    },
}

impl SpanEnds {
    #[cfg(test)]
    #[inline]
    pub(super) fn new(from: u64, to: u64) -> Self {
        Self::Single { from, to, count: 1 }
    }

    #[inline]
    pub(super) fn new_for_shadow(shadow: &crate::shadow::Shadow, from: u64, to: u64) -> Self {
        if shadow.only_held() {
            Self::CountOnly(1)
        } else {
            Self::Single { from, to, count: 1 }
        }
    }

    #[inline]
    pub(super) fn bounds(&self) -> Option<(u64, u64)> {
        match self {
            Self::CountOnly(n) => (*n > 0).then_some((0, 0)),
            Self::Single { from, to, count } => (*count > 0).then_some((*from, *to)),
            Self::Small { min_from, max_to, from, .. } => (!from.is_empty()).then_some((*min_from, *max_to)),
            Self::Multi { min_from, max_to, from, .. } => (!from.is_empty()).then_some((*min_from, *max_to)),
        }
    }

    /// Inserts `(f, t)`. Returns `true` if the overall `(min_from, max_to)` changed.
    pub(super) fn insert(&mut self, f: u64, t: u64) -> bool {
        match self {
            Self::CountOnly(n) => {
                *n += 1;
                false
            }
            Self::Single { from, to, count } => {
                if f == *from && t == *to {
                    *count += 1;
                    return false;
                }
                let (old_from, old_to, old_count) = (*from, *to, *count);
                let mut from_v = Vec::with_capacity(4);
                from_v.push((old_from, old_count));
                span_vec_inc(&mut from_v, f);
                let mut to_v = Vec::with_capacity(4);
                to_v.push((old_to, old_count));
                span_vec_inc(&mut to_v, t);
                let new_min = old_from.min(f);
                let new_max = old_to.max(t);
                *self = Self::Small {
                    min_from: new_min,
                    max_to: new_max,
                    from: from_v,
                    to: to_v,
                };
                new_min != old_from || new_max != old_to
            }
            Self::Small { min_from, max_to, from, to } => {
                span_vec_inc(from, f);
                span_vec_inc(to, t);
                let mut changed = false;
                if f < *min_from {
                    *min_from = f;
                    changed = true;
                }
                if t > *max_to {
                    *max_to = t;
                    changed = true;
                }
                if from.len() > SPAN_SMALL_MAX || to.len() > SPAN_SMALL_MAX {
                    let from_map: std::collections::BTreeMap<u64, u32> = from.drain(..).collect();
                    let to_map: std::collections::BTreeMap<u64, u32> = to.drain(..).collect();
                    let (mf, mt) = (*min_from, *max_to);
                    *self = Self::Multi {
                        min_from: mf,
                        max_to: mt,
                        from: from_map,
                        to: to_map,
                    };
                }
                changed
            }
            Self::Multi { min_from, max_to, from, to } => {
                *from.entry(f).or_default() += 1;
                *to.entry(t).or_default() += 1;
                let mut changed = false;
                if f < *min_from {
                    *min_from = f;
                    changed = true;
                }
                if t > *max_to {
                    *max_to = t;
                    changed = true;
                }
                changed
            }
        }
    }

    /// Removes one occurrence of `(f, t)`. Returns `(is_empty, bounds_changed)`.
    pub(super) fn remove(&mut self, f: u64, t: u64) -> (bool, bool) {
        match self {
            Self::CountOnly(n) => {
                *n = n.saturating_sub(1);
                let empty = *n == 0;
                (empty, empty)
            }
            Self::Single { from, to, count } => {
                if f == *from && t == *to && *count > 0 {
                    *count -= 1;
                    if *count == 0 {
                        return (true, true);
                    }
                }
                (false, false)
            }
            Self::Small { min_from, max_to, from, to } => {
                let removed_from = span_vec_dec(from, f);
                let removed_to = span_vec_dec(to, t);
                if from.is_empty() {
                    return (true, true);
                }
                let mut changed = false;
                if removed_from && f == *min_from {
                    *min_from = from[0].0;
                    changed = true;
                }
                if removed_to && t == *max_to {
                    *max_to = to[to.len() - 1].0;
                    changed = true;
                }
                if from.len() == 1 && to.len() == 1 {
                    let (sf, cnt) = from[0];
                    let (st, _) = to[0];
                    *self = Self::Single { from: sf, to: st, count: cnt };
                }
                (false, changed)
            }
            Self::Multi { min_from, max_to, from, to } => {
                let mut removed_from_key = false;
                if let std::collections::btree_map::Entry::Occupied(mut o) = from.entry(f) {
                    let n = o.get_mut();
                    *n -= 1;
                    if *n == 0 {
                        o.remove();
                        removed_from_key = true;
                    }
                }
                let mut removed_to_key = false;
                if let std::collections::btree_map::Entry::Occupied(mut o) = to.entry(t) {
                    let n = o.get_mut();
                    *n -= 1;
                    if *n == 0 {
                        o.remove();
                        removed_to_key = true;
                    }
                }
                if from.is_empty() {
                    return (true, true);
                }
                let mut changed = false;
                if removed_from_key && f == *min_from {
                    if let Some((&k, _)) = from.first_key_value() {
                        *min_from = k;
                        changed = true;
                    }
                }
                if removed_to_key && t == *max_to {
                    if let Some((&k, _)) = to.last_key_value() {
                        *max_to = k;
                        changed = true;
                    }
                }
                if from.len() == 1 && to.len() == 1 {
                    let (&sf, &cnt) = from.first_key_value().unwrap();
                    let (&st, _) = to.first_key_value().unwrap();
                    *self = Self::Single { from: sf, to: st, count: cnt };
                }
                (false, changed)
            }
        }
    }

    /// Replaces one occurrence of `(old_f, old_t)` with `(new_f, new_t)` in place.
    /// Returns `true` if `(min_from, max_to)` changed.
    pub(super) fn replace_range(&mut self, old_f: u64, old_t: u64, new_f: u64, new_t: u64) -> bool {
        if matches!(self, Self::CountOnly(_)) || (old_f == new_f && old_t == new_t) {
            return false;
        }
        if let Self::Single { from, to, count } = self {
            if *count == 1 && *from == old_f && *to == old_t {
                *from = new_f;
                *to = new_t;
                return true;
            }
        }
        let ins_changed = self.insert(new_f, new_t);
        let (_, rem_changed) = self.remove(old_f, old_t);
        ins_changed || rem_changed
    }
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
pub(super) struct Span {
    pub(super) shadow: std::sync::Arc<crate::shadow::Shadow>,
    pub(super) ends: SpanEnds,
}

pub(super) type RetiredPicks = (
    Vec<std::sync::Arc<crate::host::HeapPassSpans>>,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);

impl Picks {
    #[inline]
    pub(super) fn slot_get(&self, slot: u32) -> Option<&Picked> {
        let idx = slot as usize;
        self.slots
            .get(idx >> PICKS_PAGE_BITS)?
            .as_deref()?
            .get(idx & PICKS_PAGE_MASK)?
            .as_ref()
            .map(|s| &s.picked)
    }

    #[inline]
    pub(super) fn slot_cell_mut(&mut self, slot: u32) -> Option<&mut Option<PickedSlot>> {
        let idx = slot as usize;
        self.slots
            .get_mut(idx >> PICKS_PAGE_BITS)?
            .as_deref_mut()?
            .get_mut(idx & PICKS_PAGE_MASK)
    }

    #[inline]
    pub(super) fn slot_entry_mut(&mut self, slot: u32) -> Option<&mut PickedSlot> {
        self.slot_cell_mut(slot)?.as_mut()
    }

    #[inline]
    pub(super) fn slot_cell_or_alloc(&mut self, slot: u32) -> &mut Option<PickedSlot> {
        let idx = slot as usize;
        let page = idx >> PICKS_PAGE_BITS;
        if page >= self.slots.len() {
            self.slots.resize_with(page + 1, || None);
        }
        let slice = self.slots[page].get_or_insert_with(|| {
            std::iter::repeat_with(|| None)
                .take(PICKS_PAGE)
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        &mut slice[idx & PICKS_PAGE_MASK]
    }

    #[inline(always)]
    pub(super) fn prefetch_slot(&self, slot: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            let idx = slot as usize;
            if let Some(Some(page)) = self.slots.get(idx >> PICKS_PAGE_BITS) {
                // SAFETY: `_mm_prefetch` is a non-faulting hint; `idx & PICKS_PAGE_MASK < PICKS_PAGE`.
                unsafe {
                    std::arch::x86_64::_mm_prefetch(
                        page.as_ptr().add(idx & PICKS_PAGE_MASK).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                }
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = slot;
    }

    #[inline]
    pub(super) fn invalidate_spans_cache(&mut self) {
        self.spans_dirty = true;
    }

    #[inline]
    pub(super) fn flush_dirty_spans_cache(&mut self) {
        if self.spans_dirty {
            self.spans_dirty = false;
            if let Some(old) = self.spans_cache.take()
                && std::sync::Arc::strong_count(&old) == 1
            {
                self.retired_caches.push(old);
            }
        }
    }

    #[inline]
    pub(super) fn retire_shadow(&mut self, shadow: std::sync::Arc<crate::shadow::Shadow>) {
        if std::sync::Arc::strong_count(&shadow) == 1 {
            self.retired_shadows.push(shadow);
        }
    }

    pub(super) fn take_retired(&mut self) -> Option<RetiredPicks> {
        self.flush_dirty_spans_cache();
        if self.retired_caches.is_empty() && self.retired_shadows.is_empty() {
            return None;
        }
        Some((
            std::mem::take(&mut self.retired_caches),
            std::mem::take(&mut self.retired_shadows),
        ))
    }

    #[inline]
    pub(super) fn insert_entry(&mut self, entry: u32, slot: u32) -> u32 {
        match self.by_entry.entry(entry) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(EntrySlots::One(slot));
                0
            }
            std::collections::hash_map::Entry::Occupied(mut o) => o.get_mut().push(slot),
        }
    }

    #[inline]
    pub(super) fn remove_entry(&mut self, entry: u32, slot: u32, pos: u32) {
        let moved = if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_entry.entry(entry) {
            match o.get_mut() {
                EntrySlots::One(existing) => {
                    debug_assert_eq!(*existing, slot);
                    o.remove();
                    None
                }
                EntrySlots::Many(list) => {
                    let idx = pos as usize;
                    debug_assert!(idx < list.len() && list[idx] == slot);
                    list.swap_remove(idx);
                    let moved = list.get(idx).copied();
                    if list.len() == 1 {
                        let only = list[0];
                        *o.get_mut() = EntrySlots::One(only);
                    } else if list.is_empty() {
                        o.remove();
                    }
                    moved
                }
            }
        } else {
            None
        };
        if let Some(moved_slot) = moved
            && let Some(cell) = self.slot_entry_mut(moved_slot)
        {
            cell.entry_pos = pos;
        }
    }

    #[inline]
    pub(super) fn insert_watch(&mut self, slot: u32, watch: (u64, u64)) -> [u32; 2] {
        if let Some((b0, b1)) = small_watch_buckets(watch) {
            let bucket0 = self.by_watch_small.entry(b0).or_default();
            let pos0 = bucket0.len() as u32;
            bucket0.push((watch.0, watch.1, slot));
            let pos1 = if let Some(b1) = b1 {
                let bucket1 = self.by_watch_small.entry(b1).or_default();
                let pos = bucket1.len() as u32;
                bucket1.push((watch.0, watch.1, slot));
                pos
            } else {
                u32::MAX
            };
            [pos0, pos1]
        } else {
            let list = self.by_watch_large.entry(watch).or_default();
            let pos0 = list.len() as u32;
            list.push(slot);
            [pos0, u32::MAX]
        }
    }

    #[inline]
    pub(super) fn remove_from_watch_bucket(&mut self, b: u64, pos: u32, slot: u32) {
        let moved = if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_watch_small.entry(b) {
            let bucket = o.get_mut();
            let idx = pos as usize;
            debug_assert!(idx < bucket.len() && bucket[idx].2 == slot);
            bucket.swap_remove(idx);
            let moved = bucket.get(idx).map(|&(_, _, s)| s);
            if bucket.is_empty() {
                o.remove();
            }
            moved
        } else {
            None
        };
        if let Some(moved_slot) = moved
            && let Some(cell) = self.slot_entry_mut(moved_slot)
        {
            let moved_b0 = cell.picked.watch.0 >> SMALL_WATCH_SHIFT;
            if moved_b0 == b {
                cell.watch_pos[0] = pos;
            } else {
                cell.watch_pos[1] = pos;
            }
        }
    }

    #[inline]
    pub(super) fn remove_watch(&mut self, slot: u32, watch: (u64, u64), watch_pos: [u32; 2]) {
        if let Some((b0, b1)) = small_watch_buckets(watch) {
            self.remove_from_watch_bucket(b0, watch_pos[0], slot);
            if let Some(b1) = b1 {
                self.remove_from_watch_bucket(b1, watch_pos[1], slot);
            }
        } else {
            let pos = watch_pos[0];
            let moved = if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_watch_large.entry(watch) {
                let list = o.get_mut();
                let idx = pos as usize;
                debug_assert!(idx < list.len() && list[idx] == slot);
                list.swap_remove(idx);
                let moved = list.get(idx).copied();
                if list.is_empty() {
                    o.remove();
                }
                moved
            } else {
                None
            };
            if let Some(moved_slot) = moved
                && let Some(cell) = self.slot_entry_mut(moved_slot)
            {
                cell.watch_pos[0] = pos;
            }
        }
    }

    #[inline]
    pub(super) fn index_window_key(&mut self, win: (u64, u64)) {
        if self.by_window.len() == 1 {
            self.window_min = win.0;
            self.window_max = win.1;
        } else {
            if win.0 < self.window_min {
                self.window_min = win.0;
            }
            if win.1 > self.window_max {
                self.window_max = win.1;
            }
        }
        if let Some((b0, b1)) = small_watch_buckets(win) {
            self.by_window_buckets.entry(b0).or_default().push(win);
            if let Some(b1) = b1 {
                self.by_window_buckets.entry(b1).or_default().push(win);
            }
        } else {
            self.by_window_large.push(win);
        }
    }

    #[inline]
    pub(super) fn remove_from_window_bucket(&mut self, b: u64, win: (u64, u64)) {
        if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_window_buckets.entry(b) {
            let keys = o.get_mut();
            let idx = keys.iter().position(|&k| k == win);
            debug_assert!(idx.is_some());
            if let Some(idx) = idx {
                keys.swap_remove(idx);
            }
            if keys.is_empty() {
                o.remove();
            }
        }
    }

    #[inline]
    pub(super) fn unindex_window_key(&mut self, win: (u64, u64)) {
        if let Some((b0, b1)) = small_watch_buckets(win) {
            self.remove_from_window_bucket(b0, win);
            if let Some(b1) = b1 {
                self.remove_from_window_bucket(b1, win);
            }
        } else if let Some(idx) = self.by_window_large.iter().position(|&k| k == win) {
            self.by_window_large.swap_remove(idx);
        }
        if self.by_window.is_empty() {
            self.window_min = 0;
            self.window_max = 0;
        }
    }

    #[inline]
    pub(super) fn insert_window(&mut self, win: (u64, u64), slot: u32) -> u32 {
        let list = self.by_window.entry(win).or_default();
        let is_new = list.is_empty();
        let pos = list.len() as u32;
        list.push(slot);
        if is_new {
            self.index_window_key(win);
        }
        pos
    }

    #[inline]
    pub(super) fn remove_window(&mut self, win: (u64, u64), slot: u32, pos: u32) {
        let mut emptied = false;
        let moved = if let std::collections::hash_map::Entry::Occupied(mut o) = self.by_window.entry(win) {
            let list = o.get_mut();
            let idx = pos as usize;
            debug_assert!(idx < list.len() && list[idx] == slot);
            list.swap_remove(idx);
            let moved = list.get(idx).copied();
            if list.is_empty() {
                o.remove();
                emptied = true;
            }
            moved
        } else {
            None
        };
        if emptied {
            self.unindex_window_key(win);
        }
        if let Some(moved_slot) = moved
            && let Some(cell) = self.slot_entry_mut(moved_slot)
        {
            cell.window_pos = pos;
        }
    }

    /// Replaces `slot`'s picked record, skipping all index mutations and
    /// `spans_cache` invalidation when the new record is identical to the old,
    /// avoiding redundant `entry`/`watch` remove+insert when unchanged, and
    /// collapsing `slot_get` + repeated `slot_entry_mut` two-level page walks
    /// into a single lookup + one optional pos writeback.
    pub(super) fn replace(&mut self, slot: u32, next: Option<Picked>) -> bool {
        enum ReplaceAction {
            Put(Picked),
            Take,
            Update {
                was: Picked,
                was_entry_pos: u32,
                was_watch_pos: [u32; 2],
                was_window_pos: u32,
                cur_entry: Option<u32>,
                cur_watch: (u64, u64),
                cur_window: bool,
                same_copy: bool,
                same_shadow_range: Option<(bool, usize, u64, u64, u64, u64)>,
                new_copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
            },
        }
        let action = match (self.slot_entry_mut(slot), next) {
            (None, None) => return true,
            (Some(cell), Some(new)) => {
                let (same_copy, same_shadow_range) = match (&cell.picked.copy, &new.copy) {
                    (None, None) => (true, None),
                    (Some((sa, fa, ta)), Some((sb, fb, tb))) if std::sync::Arc::ptr_eq(sa, sb) => {
                        if fa == fb && ta == tb {
                            (true, None)
                        } else {
                            // For `only_held()` shadows (`SpanEnds::CountOnly`), endpoint changes
                            // do not change the span count or cached spans at all.
                            (
                                false,
                                Some((!sa.only_held(), std::sync::Arc::as_ptr(sa) as usize, *fa, *ta, *fb, *tb)),
                            )
                        }
                    }
                    _ => (false, None),
                };
                if same_copy
                    && cell.picked.window == new.window
                    && cell.picked.entry == new.entry
                    && cell.picked.watch == new.watch
                {
                    return true;
                }
                let was_entry_pos = cell.entry_pos;
                let was_watch_pos = cell.watch_pos;
                let was_window_pos = cell.window_pos;
                let was = std::mem::replace(&mut cell.picked, new);
                let cur = &cell.picked;
                let cur_entry = cur.entry;
                let cur_watch = cur.watch;
                let cur_window = cur.window;
                let new_copy = if !same_copy && same_shadow_range.is_none() {
                    cur.copy.as_ref().map(|(s, f, t)| (s.clone(), *f, *t))
                } else {
                    None
                };
                ReplaceAction::Update {
                    was,
                    was_entry_pos,
                    was_watch_pos,
                    was_window_pos,
                    cur_entry,
                    cur_watch,
                    cur_window,
                    same_copy,
                    same_shadow_range,
                    new_copy,
                }
            }
            (None, Some(new)) => ReplaceAction::Put(new),
            (Some(_), None) => ReplaceAction::Take,
        };
        match action {
            ReplaceAction::Put(new) => {
                self.put(slot, new);
            }
            ReplaceAction::Take => {
                if let Some(was) = self.take(slot)
                    && let Some((shadow, _, _)) = was.copy
                {
                    self.retire_shadow(shadow);
                }
            }
            ReplaceAction::Update {
                was,
                was_entry_pos,
                was_watch_pos,
                was_window_pos,
                cur_entry,
                cur_watch,
                cur_window,
                same_copy,
                same_shadow_range,
                new_copy,
            } => {
                let mut new_entry_pos = None;
                if was.entry != cur_entry {
                    if let Some(entry) = was.entry {
                        self.remove_entry(entry, slot, was_entry_pos);
                    }
                    new_entry_pos = Some(cur_entry.map_or(0, |entry| self.insert_entry(entry, slot)));
                }
                let mut new_watch_pos = None;
                if was.watch != cur_watch {
                    // Fast path: when old and new watches occupy the exact same 1 or 2
                    // 4 MiB buckets, update bucket entries in place (avoids `swap_remove`
                    // and the random DRAM miss chasing `moved_slot`).
                    let updated_in_place = match (small_watch_buckets(was.watch), small_watch_buckets(cur_watch)) {
                        (Some((ob0, None)), Some((nb0, None))) if ob0 == nb0 => {
                            if let Some(bucket) = self.by_watch_small.get_mut(&ob0)
                                && let Some(entry) = bucket.get_mut(was_watch_pos[0] as usize)
                            {
                                debug_assert_eq!(entry.2, slot);
                                entry.0 = cur_watch.0;
                                entry.1 = cur_watch.1;
                                true
                            } else {
                                false
                            }
                        }
                        (Some((ob0, Some(ob1))), Some((nb0, Some(nb1))))
                            if ob0 == nb0 && ob1 == nb1 && ob0 != ob1 =>
                        {
                            let ok0 = self
                                .by_watch_small
                                .get(&ob0)
                                .and_then(|b| b.get(was_watch_pos[0] as usize))
                                .is_some_and(|e| e.2 == slot);
                            let ok1 = self
                                .by_watch_small
                                .get(&ob1)
                                .and_then(|b| b.get(was_watch_pos[1] as usize))
                                .is_some_and(|e| e.2 == slot);
                            if ok0 && ok1 {
                                if let Some(entry) = self
                                    .by_watch_small
                                    .get_mut(&ob0)
                                    .and_then(|b| b.get_mut(was_watch_pos[0] as usize))
                                {
                                    entry.0 = cur_watch.0;
                                    entry.1 = cur_watch.1;
                                }
                                if let Some(entry) = self
                                    .by_watch_small
                                    .get_mut(&ob1)
                                    .and_then(|b| b.get_mut(was_watch_pos[1] as usize))
                                {
                                    entry.0 = cur_watch.0;
                                    entry.1 = cur_watch.1;
                                }
                                true
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if !updated_in_place {
                        self.remove_watch(slot, was.watch, was_watch_pos);
                        new_watch_pos = Some(self.insert_watch(slot, cur_watch));
                    }
                }
                let mut new_window_pos = None;
                let old_win = was.window.then(|| crate::shadow::window_watch(was.watch));
                let new_win = cur_window.then(|| crate::shadow::window_watch(cur_watch));
                if old_win != new_win {
                    if let Some(win) = old_win {
                        self.remove_window(win, slot, was_window_pos);
                    }
                    new_window_pos = Some(new_win.map_or(0, |win| self.insert_window(win, slot)));
                }
                if (new_entry_pos.is_some() || new_watch_pos.is_some() || new_window_pos.is_some())
                    && let Some(cell) = self.slot_entry_mut(slot)
                {
                    if let Some(pos) = new_entry_pos {
                        cell.entry_pos = pos;
                    }
                    if let Some(pos) = new_watch_pos {
                        cell.watch_pos = pos;
                    }
                    if let Some(pos) = new_window_pos {
                        cell.window_pos = pos;
                    }
                }
                if let Some((needs_update, key, old_f, old_t, new_f, new_t)) = same_shadow_range {
                    if needs_update {
                        let idx = if self.last_span.0 == key {
                            Some(self.last_span.1)
                        } else {
                            self.span_index.get(&key).copied()
                        };
                        if let Some(idx) = idx {
                            self.last_span = (key, idx);
                            if self.spans[idx].ends.replace_range(old_f, old_t, new_f, new_t) {
                                self.invalidate_spans_cache();
                            }
                        }
                    }
                } else if !same_copy {
                    if let Some((shadow, from, to)) = was.copy {
                        self.remove_span(&shadow, from, to);
                        self.retire_shadow(shadow);
                    }
                    if let Some((shadow, from, to)) = new_copy {
                        self.insert_span(&shadow, from, to);
                    }
                }
            }
        }
        false
    }

    pub(super) fn remove_span(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: u64, to: u64) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let idx = if self.last_span.0 == key {
            Some(self.last_span.1)
        } else {
            self.span_index.get(&key).copied()
        };
        if let Some(idx) = idx {
            let (is_empty, bounds_changed) = self.spans[idx].ends.remove(from, to);
            if is_empty {
                self.span_index.remove(&key);
                let removed = self.spans.swap_remove(idx);
                if idx < self.spans.len() {
                    let moved_key = std::sync::Arc::as_ptr(&self.spans[idx].shadow) as usize;
                    if let Some(entry) = self.span_index.get_mut(&moved_key) {
                        *entry = idx;
                    }
                    if self.last_span.0 == moved_key {
                        self.last_span.1 = idx;
                    }
                }
                if self.last_span.0 == key {
                    self.last_span = (0, 0);
                }
                self.retire_shadow(removed.shadow);
                self.invalidate_spans_cache();
            } else {
                self.last_span = (key, idx);
                if bounds_changed {
                    self.invalidate_spans_cache();
                }
            }
            self.views -= 1;
        }
    }

    pub(super) fn insert_span(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, from: u64, to: u64) {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.last_span.0 == key
            && let Some(span) = self.spans.get_mut(self.last_span.1)
        {
            debug_assert_eq!(std::sync::Arc::as_ptr(&span.shadow) as usize, key);
            if span.ends.insert(from, to) {
                self.invalidate_spans_cache();
            }
            self.views += 1;
            return;
        }
        let (idx, bounds_changed) = match self.span_index.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                let idx = self.spans.len();
                v.insert(idx);
                self.spans.push(Span {
                    shadow: shadow.clone(),
                    ends: SpanEnds::new_for_shadow(shadow, from, to),
                });
                (idx, true)
            }
            std::collections::hash_map::Entry::Occupied(o) => {
                let idx = *o.get();
                let changed = self.spans[idx].ends.insert(from, to);
                (idx, changed)
            }
        };
        self.last_span = (key, idx);
        if bounds_changed {
            self.invalidate_spans_cache();
        }
        self.views += 1;
    }

    pub(super) fn take(&mut self, slot: u32) -> Option<Picked> {
        let was = self.slot_cell_mut(slot)?.take()?;
        if let Some(entry) = was.picked.entry {
            self.remove_entry(entry, slot, was.entry_pos);
        }
        if let Some((shadow, from, to)) = &was.picked.copy {
            self.remove_span(shadow, *from, *to);
        }
        self.remove_watch(slot, was.picked.watch, was.watch_pos);
        if was.picked.window {
            self.remove_window(crate::shadow::window_watch(was.picked.watch), slot, was.window_pos);
        }
        Some(was.picked)
    }

    pub(super) fn put(&mut self, slot: u32, picked: Picked) {
        let entry_pos = picked.entry.map_or(0, |entry| self.insert_entry(entry, slot));
        if let Some((shadow, from, to)) = &picked.copy {
            self.insert_span(shadow, *from, *to);
        }
        let watch_pos = self.insert_watch(slot, picked.watch);
        let window_pos = if picked.window {
            self.insert_window(crate::shadow::window_watch(picked.watch), slot)
        } else {
            0
        };
        *self.slot_cell_or_alloc(slot) = Some(PickedSlot { picked, entry_pos, watch_pos, window_pos });
    }

    /// An untouched placed view over GPU-owned memory keeps its watch for the next
    /// change or release, but no copy for the heap pass to refresh (`#5071`).
    pub(super) fn defer_taken(
        &mut self,
        slot: u32,
        written: bool,
        touches_taken: impl FnOnce(u64, u64) -> bool,
        has_registered: impl FnOnce(u64, u64) -> bool,
        live_table_placed: impl FnOnce() -> bool,
    ) -> bool {
        let Some(pick) = self.slot_get(slot) else { return false };
        let (watch, window, entry, has_copy) = (pick.watch, pick.window, pick.entry, pick.copy.is_some());
        let (from, to) = watch;
        if !should_skip_stale_taken_slot(written, watch, || touches_taken(from, to), || has_registered(from, to)) {
            return false;
        }
        // Large placed addresses can require a table entry. An ended entry or a
        // resource-backed view must still go through the ordinary mirror path.
        if entry.is_some() && !live_table_placed() {
            return false;
        }
        if has_copy {
            self.replace(slot, Some(Picked { window, copy: None, watch, entry }));
        }
        true
    }

    pub(super) fn name_changed(&self, slots: &mut Vec<u32>, changes: crate::descriptor::stage::Changes) {
        if changes.ranges.is_empty() && changes.taken.is_empty() {
            return;
        }
        let changes = JoinedChanges::new(changes);
        if !changes.ranges.is_empty() {
            self.extend_matching_watches(&changes.ranges, slots);
        }
        if !changes.taken.is_empty() && !self.by_window.is_empty() {
            let (skip, hit, probe) = self.extend_matching_windows(&changes.taken, slots);
            if skip != 0 {
                HEAP_WINDOW_INDEX_STATS[0].fetch_add(skip, Ordering::Relaxed);
            }
            if hit != 0 {
                HEAP_WINDOW_INDEX_STATS[1].fetch_add(hit, Ordering::Relaxed);
            }
            if probe != 0 {
                HEAP_WINDOW_INDEX_STATS[2].fetch_add(probe, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub(super) fn scan_window_bucket(
        &self,
        keys: &[(u64, u64)],
        sub: &[(u64, u64)],
        prev_end: u64,
        out: &mut Vec<u32>,
        hit: &mut u64,
    ) {
        if sub.len() == 1 {
            let (ts, te) = sub[0];
            for &(ws, we) in keys {
                if ws < te && ts < we && ws >= prev_end
                    && let Some(at) = self.by_window.get(&(ws, we))
                {
                    out.extend_from_slice(at);
                    *hit += 1;
                }
            }
        } else {
            for &win in keys {
                if win.0 >= prev_end && meets(sub, win)
                    && let Some(at) = self.by_window.get(&win)
                {
                    out.extend_from_slice(at);
                    *hit += 1;
                }
            }
        }
    }

    pub(super) fn extend_matching_windows(&self, taken: &[(u64, u64)], out: &mut Vec<u32>) -> (u64, u64, u64) {
        let taken_lo = taken[0].0;
        let taken_hi = taken[taken.len() - 1].1;
        if taken_hi <= self.window_min || taken_lo >= self.window_max {
            return (1, 0, 0);
        }
        let mut skip = 0u64;
        let mut hit = 0u64;
        let mut probe = 0u64;
        if !self.by_window_buckets.is_empty() {
            let mut spanned_buckets = 0u64;
            for &(ts, te) in taken {
                if te > ts {
                    let b_lo = ts >> SMALL_WATCH_SHIFT;
                    let b_hi = (te - 1) >> SMALL_WATCH_SHIFT;
                    spanned_buckets = spanned_buckets.saturating_add(b_hi - b_lo + 1);
                }
            }
            if spanned_buckets <= self.by_window_buckets.len() as u64 {
                let mut last_bucket = u64::MAX;
                for (idx, &(ts, te)) in taken.iter().enumerate() {
                    if te <= ts {
                        continue;
                    }
                    let b_lo = ts >> SMALL_WATCH_SHIFT;
                    let b_hi = (te - 1) >> SMALL_WATCH_SHIFT;
                    let start_b = if last_bucket == u64::MAX {
                        b_lo
                    } else {
                        b_lo.max(last_bucket.saturating_add(1))
                    };
                    if start_b > b_hi {
                        continue;
                    }
                    for b in start_b..=b_hi {
                        last_bucket = b;
                        probe += 1;
                        if let Some(keys) = self.by_window_buckets.get(&b) {
                            let b_start = b << SMALL_WATCH_SHIFT;
                            let b_end = b.saturating_add(1).saturating_mul(SMALL_WATCH_MAX);
                            let mut end_idx = idx + 1;
                            while end_idx < taken.len() && taken[end_idx].0 < b_end {
                                end_idx += 1;
                            }
                            let sub = &taken[idx..end_idx];
                            let prev_end = if sub[0].0 < b_start {
                                b_start
                            } else if idx > 0 {
                                taken[idx - 1].1
                            } else {
                                0
                            };
                            self.scan_window_bucket(keys, sub, prev_end, out, &mut hit);
                        } else {
                            skip += 1;
                        }
                    }
                }
            } else {
                for (&b, keys) in &self.by_window_buckets {
                    let b_start = b << SMALL_WATCH_SHIFT;
                    let b_end = b.saturating_add(1).saturating_mul(SMALL_WATCH_MAX);
                    let lo = taken.partition_point(|r| r.1 <= b_start);
                    if lo >= taken.len() || taken[lo].0 >= b_end {
                        skip += 1;
                        continue;
                    }
                    probe += 1;
                    let mut hi = lo + 1;
                    while hi < taken.len() && taken[hi].0 < b_end {
                        hi += 1;
                    }
                    let sub = &taken[lo..hi];
                    let prev_end = if sub[0].0 < b_start {
                        b_start
                    } else if lo > 0 {
                        taken[lo - 1].1
                    } else {
                        0
                    };
                    self.scan_window_bucket(keys, sub, prev_end, out, &mut hit);
                }
            }
        }
        for &win in &self.by_window_large {
            probe += 1;
            if meets(taken, win)
                && let Some(at) = self.by_window.get(&win)
            {
                out.extend_from_slice(at);
                hit += 1;
            }
        }
        (skip, hit, probe)
    }

    #[inline]
    pub(super) fn scan_watch_bucket(
        bucket: &[(u64, u64, u32)],
        sub: &[(u64, u64)],
        b_start: u64,
        b_end: u64,
        prev_end: u64,
        out: &mut Vec<u32>,
    ) {
        if sub.len() == 1 {
            let (cs, ce) = sub[0];
            if cs <= b_start && ce >= b_end {
                for &(w_start, _, slot) in bucket {
                    if w_start >= prev_end {
                        out.push(slot);
                    }
                }
            } else {
                for &(w_start, w_end, slot) in bucket {
                    if w_end > cs && w_start < ce && w_start >= prev_end {
                        out.push(slot);
                    }
                }
            }
        } else {
            for &(w_start, w_end, slot) in bucket {
                if w_start >= prev_end && meets(sub, (w_start, w_end)) {
                    out.push(slot);
                }
            }
        }
    }

    pub(super) fn extend_matching_watches(&self, changes: &[(u64, u64)], out: &mut Vec<u32>) {
        if changes.is_empty() {
            return;
        }
        // Scan each touched 4 MiB bucket AT MOST ONCE even when `changes`
        // contains hundreds of small sub-ranges inside the same hot heap bucket.
        if !self.by_watch_small.is_empty() {
            let mut spanned_buckets = 0u64;
            for &(c_start, c_end) in changes {
                if c_end > c_start {
                    let b_lo = c_start >> SMALL_WATCH_SHIFT;
                    let b_hi = (c_end - 1) >> SMALL_WATCH_SHIFT;
                    spanned_buckets = spanned_buckets.saturating_add(b_hi - b_lo + 1);
                }
            }
            if spanned_buckets <= self.by_watch_small.len() as u64 {
                let mut last_bucket = u64::MAX;
                for (idx, &(c_start, c_end)) in changes.iter().enumerate() {
                    if c_end <= c_start {
                        continue;
                    }
                    let b_lo = c_start >> SMALL_WATCH_SHIFT;
                    let b_hi = (c_end - 1) >> SMALL_WATCH_SHIFT;
                    let start_b = if last_bucket == u64::MAX {
                        b_lo
                    } else {
                        b_lo.max(last_bucket.saturating_add(1))
                    };
                    if start_b > b_hi {
                        continue;
                    }
                    for b in start_b..=b_hi {
                        last_bucket = b;
                        if let Some(bucket) = self.by_watch_small.get(&b) {
                            let b_start = b << SMALL_WATCH_SHIFT;
                            let b_end = b.saturating_add(1).saturating_mul(SMALL_WATCH_MAX);
                            let mut end_idx = idx + 1;
                            while end_idx < changes.len() && changes[end_idx].0 < b_end {
                                end_idx += 1;
                            }
                            let sub = &changes[idx..end_idx];
                            let prev_end = if sub[0].0 < b_start {
                                b_start
                            } else if idx > 0 {
                                changes[idx - 1].1
                            } else {
                                0
                            };
                            Self::scan_watch_bucket(bucket, sub, b_start, b_end, prev_end, out);
                        }
                    }
                }
            } else {
                for (&b, bucket) in &self.by_watch_small {
                    let b_start = b << SMALL_WATCH_SHIFT;
                    let b_end = b.saturating_add(1).saturating_mul(SMALL_WATCH_MAX);
                    let lo = changes.partition_point(|r| r.1 <= b_start);
                    if lo >= changes.len() || changes[lo].0 >= b_end {
                        continue;
                    }
                    let mut hi = lo + 1;
                    while hi < changes.len() && changes[hi].0 < b_end {
                        hi += 1;
                    }
                    let sub = &changes[lo..hi];
                    let prev_end = if sub[0].0 < b_start {
                        b_start
                    } else if lo > 0 {
                        changes[lo - 1].1
                    } else {
                        0
                    };
                    Self::scan_watch_bucket(bucket, sub, b_start, b_end, prev_end, out);
                }
            }
        }
        for (&watch, at) in &self.by_watch_large {
            if meets(changes, watch) {
                out.extend_from_slice(at);
            }
        }
    }

    pub(super) fn cached_spans(&mut self) -> std::sync::Arc<crate::host::HeapPassSpans> {
        self.flush_dirty_spans_cache();
        if let Some(cached) = &self.spans_cache {
            return cached.clone();
        }
        let n = self.spans.len();
        let mut all = Vec::with_capacity(n);
        let mut uploaded = Vec::new();
        let mut refresh = Vec::new();
        let mut only_held_ptrs = crate::host::FastSet::default();
        only_held_ptrs.reserve(n);
        #[cfg(feature = "diagnostics")]
        let mut all_ptrs = crate::host::FastSet::default();
        #[cfg(feature = "diagnostics")]
        all_ptrs.reserve(n);
        let mut direct_bufobjs = Vec::new();
        let mut slab_buffers = crate::host::FastSet::default();
        let mut raw_vas: Vec<(u64, u64)> = Vec::with_capacity(n);
        let mut total_bytes = 0u64;
        for span in &self.spans {
            let Some((from, to)) = span.ends.bounds() else {
                continue;
            };
            let shadow = &span.shadow;
            if shadow.is_slab() {
                slab_buffers.insert(shadow.buffer.as_raw() as usize);
            }
            total_bytes += if matches!(span.ends, SpanEnds::CountOnly(_)) {
                shadow.span().1
            } else {
                to.saturating_sub(from)
            };
            let ptr = std::sync::Arc::as_ptr(shadow) as usize;
            all.push(shadow.clone());
            let (s_start, s_len) = shadow.span();
            if s_start != 0 {
                let eff_len = if s_len == 0 {
                    larp_rendergraph::overlap::UNSAID_RANGE_BYTES
                } else {
                    s_len
                };
                let s_end = s_start.saturating_add(eff_len);
                if s_start < s_end {
                    raw_vas.push((s_start, s_end));
                }
            }
            #[cfg(feature = "diagnostics")]
            all_ptrs.insert(ptr);
            if shadow.only_held() {
                only_held_ptrs.insert(ptr);
                if shadow.has_direct() {
                    shadow.mark_in_heap_spans();
                    direct_bufobjs.push(shadow.clone());
                } else if shadow.tracks_inflight() {
                    // Pre-mark on `larp-heap-pass` while the span is warm in L1/L2
                    // so `mark_heap_spans_slow` on `larp-submit` skips `SeqCst` stores.
                    shadow.mark_in_heap_spans();
                }
                if let Some(object) = shadow.uploaded_object() {
                    uploaded.push(object.clone());
                }
            } else {
                refresh.push((shadow.clone(), from, to));
            }
        }
        self.gathers = self
            .spans
            .iter()
            .filter(|s| s.shadow.gathered())
            .map(|s| s.shadow.clone())
            .collect();
        if !self.gathers.is_empty() {
            HAS_HEAP_GATHERS.store(true, Ordering::Relaxed);
        }
        let mut va_spans = larp_rendergraph::overlap::VaSpans::new();
        if !raw_vas.is_empty() {
            let coalesced = joined(raw_vas);
            va_spans = larp_rendergraph::overlap::VaSpans::with_capacity(coalesced.len());
            for (s_start, s_end) in coalesced {
                va_spans.insert(s_start, s_end);
            }
        }
        let built = std::sync::Arc::new(crate::host::HeapPassSpans {
            all,
            uploaded,
            direct_bufobjs,
            refresh,
            only_held_ptrs,
            slab_buffers,
            va_spans,
            #[cfg(feature = "diagnostics")]
            all_ptrs,
            total_bytes,
        });
        self.spans_cache = Some(built.clone());
        built
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    pub(super) fn unheard(before: Option<&Picked>, alive: bool, now: Option<&Picked>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
pub(super) fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        match out.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => out.push((start, end)),
        }
    }
    out
}

/// Whether one of the ranges of [`joined`] meets `[start, end)`.
pub(super) fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_heap_matches_requires_nonzero_exact_match() {
        assert!(!completed_heap_matches(0, 0));
        assert!(!completed_heap_matches(0x1000, 0));
        assert!(!completed_heap_matches(0, 0x1000));
        assert!(!completed_heap_matches(0x1000, 0x2000));
        assert!(completed_heap_matches(0x1000, 0x1000));
    }

    #[test]
    fn spin_wait_completed_observes_immediate_and_concurrent_progress() {
        let stamp = AtomicU64::new(5);
        assert!(spin_wait_completed(&stamp, 5, 4));
        assert!(spin_wait_completed(&stamp, 4, 0));
        assert!(!spin_wait_completed(&stamp, 6, 8));

        let shared = std::sync::Arc::new(AtomicU64::new(1));
        let tx = std::sync::Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(1));
            tx.store(2, Ordering::Release);
        });
        // Even if the short spin budget expires, waiting on the mutex/condvar finishes safely.
        let _ = spin_wait_completed(&shared, 2, 16);
        handle.join().unwrap();
        assert!(spin_wait_completed(&shared, 2, 1));
    }

    #[test]
    fn drain_pending_refreshes_sorts_ascending_and_preserves_newer_slot() {
        let mut slots = [Some((11u64, 10u64, "newer")), Some((10u64, 9u64, "older"))];
        let (taken, n) = drain_pending_refreshes(&mut slots, 11);
        assert_eq!(n, 2);
        assert_eq!(taken, [Some((10, 9, "older")), Some((11, 10, "newer"))]);
        assert_eq!(slots, [None, None]);

        let mut slots = [Some((12u64, 11u64, "future")), Some((11u64, 10u64, "cur"))];
        let (taken, n) = drain_pending_refreshes(&mut slots, 11);
        assert_eq!(n, 1);
        assert_eq!(taken, [Some((11, 10, "cur")), None]);
        assert_eq!(slots, [Some((12, 11, "future")), None]);

        let (taken_empty, n_empty) = drain_pending_refreshes(&mut slots, 11);
        assert_eq!(n_empty, 0);
        assert_eq!(taken_empty, [None, None]);
        assert_eq!(slots, [Some((12, 11, "future")), None]);
    }

    #[test]
    fn picks_replace_preserves_intrusive_indices_across_all_transitions() {
        let mut picks = Picks::default();
        let mk = |entry, watch, window| Picked {
            copy: None,
            watch,
            window,
            entry,
        };
        // None -> None is a no-op returning unchanged=true.
        assert!(picks.replace(10, None));
        assert!(picks.slot_get(10).is_none());

        // Populate two slots sharing an entry, 4 MiB watch bucket, and loose window.
        let w0 = (0x1000_0000, 0x1000_1000);
        let win0 = crate::shadow::window_watch(w0);
        assert!(!picks.replace(10, Some(mk(Some(7), w0, true))));
        assert!(!picks.replace(20, Some(mk(Some(7), w0, true))));
        assert_eq!(picks.by_entry[&7].contains(10), true);
        assert_eq!(picks.by_entry[&7].contains(20), true);
        assert_eq!(picks.by_window[&win0], vec![10, 20]);

        // Some -> Some(eq) returns unchanged=true without moving indices.
        assert!(picks.replace(10, Some(mk(Some(7), w0, true))));

        // Some -> Some changing entry + cross-bucket watch + window triggers
        // swap_remove on slot 10 and must keep slot 20's intrusive positions valid.
        let w1 = (0x2000_0000, 0x2000_2000);
        let win1 = crate::shadow::window_watch(w1);
        assert!(!picks.replace(10, Some(mk(Some(9), w1, true))));
        assert!(picks.by_entry[&7].contains(20));
        assert!(!picks.by_entry[&7].contains(10));
        assert!(picks.by_entry[&9].contains(10));
        assert_eq!(picks.by_window[&win0], vec![20]);
        assert_eq!(picks.by_window[&win1], vec![10]);

        // Slot 10 same-bucket watch update hits the in-place fast path and keeps pos intact.
        let w1b = (0x2000_0100, 0x2000_2100);
        assert!(!picks.replace(10, Some(mk(Some(9), w1b, true))));
        let b1 = w1b.0 >> SMALL_WATCH_SHIFT;
        let p10 = picks.slot_entry_mut(10).unwrap().watch_pos[0] as usize;
        assert_eq!(picks.by_watch_small[&b1][p10], (w1b.0, w1b.1, 10));

        // Slot 20 must still cleanly remove itself using its updated intrusive indices.
        assert!(!picks.replace(20, None));
        assert!(picks.slot_get(20).is_none());
        assert!(!picks.by_entry.contains_key(&7));
        assert!(!picks.by_window.contains_key(&win0));

        // Slot 10 transitions to window=false and then None cleanly.
        assert!(!picks.replace(10, Some(mk(None, w1b, false))));
        assert!(!picks.by_entry.contains_key(&9));
        assert!(!picks.by_window.contains_key(&win1));
        assert!(!picks.replace(10, None));
        assert!(picks.by_watch_small.is_empty());
        assert!(picks.by_window_buckets.is_empty());
    }

    #[test]
    fn picks_replace_updates_same_two_buckets_in_place() {
        let mut picks = Picks::default();
        let mk = |watch| Picked { copy: None, watch, window: false, entry: None };
        let w_cross_a = (0x003F_F000, 0x0040_1000);
        let w_cross_b = (0x003F_E000, 0x0040_2000);
        let (b0, b1) = match small_watch_buckets(w_cross_a) {
            Some((a, Some(b))) => (a, b),
            other => panic!("expected 2-bucket watch, got {other:?}"),
        };
        assert_eq!(small_watch_buckets(w_cross_b), Some((b0, Some(b1))));

        assert!(!picks.replace(42, Some(mk(w_cross_a))));
        assert!(!picks.replace(43, Some(mk(w_cross_a))));
        let pos42 = picks.slot_entry_mut(42).unwrap().watch_pos;
        let pos43 = picks.slot_entry_mut(43).unwrap().watch_pos;

        assert!(!picks.replace(42, Some(mk(w_cross_b))));
        assert_eq!(picks.slot_entry_mut(42).unwrap().watch_pos, pos42);
        assert_eq!(picks.slot_entry_mut(43).unwrap().watch_pos, pos43);
        assert_eq!(picks.by_watch_small[&b0][pos42[0] as usize], (w_cross_b.0, w_cross_b.1, 42));
        assert_eq!(picks.by_watch_small[&b1][pos42[1] as usize], (w_cross_b.0, w_cross_b.1, 42));
        assert_eq!(picks.by_watch_small[&b0][pos43[0] as usize], (w_cross_a.0, w_cross_a.1, 43));
        assert_eq!(picks.by_watch_small[&b1][pos43[1] as usize], (w_cross_a.0, w_cross_a.1, 43));

        assert!(!picks.replace(42, None));
        assert!(!picks.replace(43, None));
        assert!(picks.by_watch_small.is_empty());
    }
}
