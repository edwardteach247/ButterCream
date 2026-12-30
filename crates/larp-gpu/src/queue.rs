//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub mod ahead;

// ---------------------------------------------------------------------------
// 5-queue causal vector clock for cross-queue fence wait elision (`A-23`,
// `BNT-034`, clean-room adaptation of `50-larp-nerr f971a34ae`).
//
// Maps the host's 5 monotonic fence timelines:
//   0: GRAPHICS (`Host::fences[GRAPHICS]`)
//   1: COMPUTE  (`Host::fences[COMPUTE]`)
//   2: COPY     (`Host::copy_fence`)
//   3: STREAM   (`Host::stream_copy_fence`)
//   4: UPLOAD   (`Host::upload_fence`)
//
// Safety invariants:
// - `u64::MAX` (`GetCompletedValue()` device-removed sentinel) is ALWAYS rejected
//   and never treated as completion or recorded as a monotonic observation.
// - Any strictly decreasing signal or completed value permanently latches
//   `ever_fell = true`, clears all cached clocks/snapshots, and disables elision.
// - Each `record_wait` merges ONLY the snapshot whose signalled value is `<=`
//   the waited value, never a newer tail clock from the source queue.
// - Leaf mutex only: never acquires any other lock while held.

pub(crate) const CAUSAL_QUEUES: usize = 5;
pub(crate) const CAUSAL_GFX: usize = 0;
pub(crate) const CAUSAL_CMP: usize = 1;
pub(crate) const CAUSAL_COPY: usize = 2;
pub(crate) const CAUSAL_STREAM: usize = 3;
pub(crate) const CAUSAL_UPLOAD: usize = 4;

const _: () = assert!(CAUSAL_GFX == crate::queues::GRAPHICS);
const _: () = assert!(CAUSAL_CMP == crate::queues::COMPUTE);

const CAUSAL_SNAPSHOTS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CausalElideReason {
    ZeroOrSelf,
    KnownOrDuplicate,
    Transitive,
    Completed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CausalWaitPlan {
    Elided(CausalElideReason),
    Wait,
}

struct CausalState {
    ever_fell: bool,
    last_signal: [u64; CAUSAL_QUEUES],
    last_completed: [u64; CAUSAL_QUEUES],
    direct_waited: [[u64; CAUSAL_QUEUES]; CAUSAL_QUEUES],
    clock: [[u64; CAUSAL_QUEUES]; CAUSAL_QUEUES],
    snapshots: [[(u64, [u64; CAUSAL_QUEUES]); CAUSAL_SNAPSHOTS]; CAUSAL_QUEUES],
    snap_next: [u8; CAUSAL_QUEUES],
}

impl CausalState {
    const fn new() -> Self {
        Self {
            ever_fell: false,
            last_signal: [0; CAUSAL_QUEUES],
            last_completed: [0; CAUSAL_QUEUES],
            direct_waited: [[0; CAUSAL_QUEUES]; CAUSAL_QUEUES],
            clock: [[0; CAUSAL_QUEUES]; CAUSAL_QUEUES],
            snapshots: [[(0, [0; CAUSAL_QUEUES]); CAUSAL_SNAPSHOTS]; CAUSAL_QUEUES],
            snap_next: [0; CAUSAL_QUEUES],
        }
    }

    fn trip_non_monotonic(&mut self) {
        self.ever_fell = true;
        self.direct_waited = [[0; CAUSAL_QUEUES]; CAUSAL_QUEUES];
        self.clock = [[0; CAUSAL_QUEUES]; CAUSAL_QUEUES];
        self.snapshots = [[(0, [0; CAUSAL_QUEUES]); CAUSAL_SNAPSHOTS]; CAUSAL_QUEUES];
        self.snap_next = [0; CAUSAL_QUEUES];
    }

    fn merge_snapshot_at_most(&mut self, to: usize, from: usize, bound: u64) {
        let mut best_val = 0u64;
        let mut best_vc = [0u64; CAUSAL_QUEUES];
        for &(s_val, s_vc) in &self.snapshots[from] {
            if s_val != 0 && s_val <= bound && s_val >= best_val {
                best_val = s_val;
                best_vc = s_vc;
            }
        }
        if best_val != 0 {
            for (dst, src) in self.clock[to].iter_mut().zip(best_vc) {
                if src > *dst {
                    *dst = src;
                }
            }
        }
    }

    fn observe_completed(&mut self, from: usize, completed: u64) -> Option<u64> {
        if completed == u64::MAX {
            return None;
        }
        if completed < self.last_completed[from] {
            self.trip_non_monotonic();
            return None;
        }
        self.last_completed[from] = completed;
        Some(completed)
    }
}

pub(crate) struct QueueCausalClock {
    state: Mutex<CausalState>,
    ever_fell: AtomicBool,
    /// Stage 0 counters indexed by [`CausalElideReason`] discriminant:
    /// `[zero_or_self, known_or_dup, transitive, completed]`.
    elided_waits: [AtomicU64; 4],
}

impl QueueCausalClock {
    pub(crate) const fn new() -> Self {
        Self {
            state: Mutex::new(CausalState::new()),
            ever_fell: AtomicBool::new(false),
            elided_waits: [const { AtomicU64::new(0) }; 4],
        }
    }

    #[inline]
    pub(crate) fn ever_fell(&self) -> bool {
        self.ever_fell.load(Ordering::Acquire)
    }

    /// Snapshots `queue`'s causal vector clock right after `queue.Signal(fence, value)` succeeds.
    /// Rejects non-monotonic decreases by permanently disabling causal elision.
    pub(crate) fn record_signal(&self, queue: usize, value: u64) {
        if queue >= CAUSAL_QUEUES || value == 0 || self.ever_fell() {
            return;
        }
        let mut s = lock(&self.state);
        if s.ever_fell {
            return;
        }
        if value < s.last_signal[queue] {
            s.trip_non_monotonic();
            self.ever_fell.store(true, Ordering::Release);
            drop(s);
            tracing::warn!(
                queue,
                value,
                "causal clock: non-monotonic fence signal observed; permanently disabling wait elision"
            );
            return;
        }
        if value == s.last_signal[queue] {
            // Do not overwrite an existing value's snapshot with a newer causal tail.
            return;
        }
        s.last_signal[queue] = value;
        s.clock[queue][queue] = value;
        let vc = s.clock[queue];
        let slot = usize::from(s.snap_next[queue]) % CAUSAL_SNAPSHOTS;
        s.snapshots[queue][slot] = (value, vc);
        s.snap_next[queue] = ((slot + 1) % CAUSAL_SNAPSHOTS) as u8;
    }

    /// Records a real `queue_wait(to, from, value)` issued on `to` after it succeeds.
    pub(crate) fn record_wait(&self, to: usize, from: usize, value: u64) {
        if to >= CAUSAL_QUEUES || from >= CAUSAL_QUEUES || value == 0 || to == from || self.ever_fell() {
            return;
        }
        let mut s = lock(&self.state);
        if s.ever_fell {
            return;
        }
        if value > s.direct_waited[to][from] {
            s.direct_waited[to][from] = value;
        }
        if value > s.clock[to][from] {
            s.clock[to][from] = value;
        }
        s.merge_snapshot_at_most(to, from, value);
    }

    /// Records a wait placed on a physical queue shared by two logical timelines
    /// (`stream_copy_queue` serves both `CAUSAL_STREAM` and `CAUSAL_UPLOAD`).
    pub(crate) fn record_wait_pair(&self, to_a: usize, to_b: usize, from: usize, value: u64) {
        if to_a >= CAUSAL_QUEUES
            || to_b >= CAUSAL_QUEUES
            || from >= CAUSAL_QUEUES
            || value == 0
            || self.ever_fell()
        {
            return;
        }
        let mut s = lock(&self.state);
        if s.ever_fell {
            return;
        }
        for to in [to_a, to_b] {
            if to == from {
                continue;
            }
            if value > s.direct_waited[to][from] {
                s.direct_waited[to][from] = value;
            }
            if value > s.clock[to][from] {
                s.clock[to][from] = value;
            }
            s.merge_snapshot_at_most(to, from, value);
        }
    }

    /// Records a newly observed valid GPU completed value (`!= u64::MAX`) on `from`
    /// satisfying `>= target` (e.g. after a copy-fence linger hit).
    pub(crate) fn record_completed(&self, to: usize, from: usize, completed: u64, target: u64) {
        if to >= CAUSAL_QUEUES || from >= CAUSAL_QUEUES || completed == u64::MAX || self.ever_fell() {
            return;
        }
        let mut tripped = false;
        {
            let mut s = lock(&self.state);
            if s.ever_fell {
                return;
            }
            let Some(valid) = s.observe_completed(from, completed) else {
                if s.ever_fell {
                    self.ever_fell.store(true, Ordering::Release);
                    tripped = true;
                }
                drop(s);
                if tripped {
                    tracing::warn!(
                        from,
                        completed,
                        "causal clock: non-monotonic completed value observed; permanently disabling wait elision"
                    );
                }
                return;
            };
            if valid >= target && to != from {
                if valid > s.direct_waited[to][from] {
                    s.direct_waited[to][from] = valid;
                }
                if valid > s.clock[to][from] {
                    s.clock[to][from] = valid;
                }
                s.merge_snapshot_at_most(to, from, valid);
            }
        }
        if tripped {
            tracing::warn!(
                from,
                completed,
                "causal clock: non-monotonic completed value observed; permanently disabling wait elision"
            );
        }
    }

    /// Evaluates whether `to.Wait(from, value)` can be safely elided.
    ///
    /// Pass the RAW `ID3D12Fence::GetCompletedValue()` result in `raw_completed`;
    /// `u64::MAX` is strictly rejected. Under `debug == true` (D3D12 Debug Layer)
    /// or once `ever_fell == true`, always returns [`CausalWaitPlan::Wait`].
    pub(crate) fn plan_wait(
        &self,
        to: usize,
        from: usize,
        value: u64,
        raw_completed: u64,
        debug: bool,
    ) -> CausalWaitPlan {
        if debug || to >= CAUSAL_QUEUES || from >= CAUSAL_QUEUES || self.ever_fell() {
            return CausalWaitPlan::Wait;
        }
        let mut fell_now = false;
        let reason = {
            let mut s = lock(&self.state);
            if s.ever_fell {
                return CausalWaitPlan::Wait;
            }
            if value == 0 || to == from {
                Some(CausalElideReason::ZeroOrSelf)
            } else if s.direct_waited[to][from] >= value {
                Some(CausalElideReason::KnownOrDuplicate)
            } else if s.clock[to][from] >= value {
                Some(CausalElideReason::Transitive)
            } else {
                match s.observe_completed(from, raw_completed) {
                    Some(valid) if valid >= value => {
                        if valid > s.direct_waited[to][from] {
                            s.direct_waited[to][from] = valid;
                        }
                        if valid > s.clock[to][from] {
                            s.clock[to][from] = valid;
                        }
                        s.merge_snapshot_at_most(to, from, valid);
                        Some(CausalElideReason::Completed)
                    }
                    None if s.ever_fell => {
                        self.ever_fell.store(true, Ordering::Release);
                        fell_now = true;
                        None
                    }
                    _ => None,
                }
            }
        };
        if fell_now {
            tracing::warn!(
                from,
                raw_completed,
                "causal clock: non-monotonic completed value observed; permanently disabling wait elision"
            );
            return CausalWaitPlan::Wait;
        }
        let Some(reason) = reason else {
            return CausalWaitPlan::Wait;
        };
        let total = self.record_elided(reason);
        if total == 1 || total.is_multiple_of(4096) {
            tracing::info!(
                elided_waits = total,
                ?reason,
                to,
                from,
                value,
                "causal clock: elided redundant cross-queue Wait (Stage 0)"
            );
        }
        CausalWaitPlan::Elided(reason)
    }

    #[inline]
    fn record_elided(&self, reason: CausalElideReason) -> u64 {
        let idx = reason as usize;
        self.elided_waits[idx].fetch_add(1, Ordering::Relaxed);
        self.elided_waits[0].load(Ordering::Relaxed)
            + self.elided_waits[1].load(Ordering::Relaxed)
            + self.elided_waits[2].load(Ordering::Relaxed)
            + self.elided_waits[3].load(Ordering::Relaxed)
    }

    /// Swaps and returns `[zero_or_self, known_or_dup, transitive, completed]`.
    pub(crate) fn take_elided_waits(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.elided_waits[i].swap(0, Ordering::Relaxed))
    }
}

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    held: std::sync::Mutex<VecDeque<Held>>,
    /// True while `drain_held` has popped a `Held::Run` from `held` and dropped
    /// the `held` lock to dispatch it without blocking concurrent `submit_cut`/
    /// `signal`/`wait` callers on this queue.
    running: AtomicBool,
    /// Monotonic count of entries popped from `held` (`67-moist-larp 2f23d6f7`,
    /// `W14A-15`): scopes a Present timeout escape strictly to waits that were
    /// already queued when Present began. Written/read only with `held` locked.
    taken: AtomicU64,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

/// Lock-free fixed-slot table of active `Held::Wait` fence addresses so
/// `submit_worker` can check `waiting_has_fence(addr)` while holding
/// `SubmitLane::state` without ever acquiring `WAITING` or `Queue::held`.
struct WaitingFenceTable<const N: usize> {
    count: AtomicUsize,
    overflow: AtomicUsize,
    slots: [AtomicUsize; N],
}

impl<const N: usize> WaitingFenceTable<N> {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            overflow: AtomicUsize::new(0),
            slots: [const { AtomicUsize::new(0) }; N],
        }
    }

    fn register(&self, addr: usize) -> (Option<usize>, bool) {
        if addr == 0 {
            return (None, false);
        }
        let mut claimed = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot
                .compare_exchange(0, addr, Ordering::Release, Ordering::Relaxed)
                .is_ok()
            {
                claimed = Some(i);
                break;
            }
        }
        if claimed.is_none() {
            self.overflow.fetch_add(1, Ordering::Release);
        }
        self.count.fetch_add(1, Ordering::Release);
        (claimed, true)
    }

    fn unregister(&self, slot: Option<usize>, active: bool) {
        if !active {
            return;
        }
        if let Some(i) = slot {
            self.slots[i].store(0, Ordering::Release);
        } else {
            self.overflow.fetch_sub(1, Ordering::Release);
        }
        self.count.fetch_sub(1, Ordering::Release);
    }

    #[inline]
    fn contains(&self, addr: usize) -> bool {
        if addr == 0 || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        if self.overflow.load(Ordering::Acquire) > 0 {
            return true;
        }
        self.slots.iter().any(|slot| slot.load(Ordering::Acquire) == addr)
    }
}

static WAITING_FENCES: WaitingFenceTable<32> = WaitingFenceTable::new();

struct WaitingFenceGuard {
    slot: Option<usize>,
    active: bool,
}

impl WaitingFenceGuard {
    fn register(addr: usize) -> Self {
        let (slot, active) = WAITING_FENCES.register(addr);
        Self { slot, active }
    }
}

impl Drop for WaitingFenceGuard {
    fn drop(&mut self) {
        WAITING_FENCES.unregister(self.slot, self.active);
    }
}

/// Lock-free check whether any queue in `WAITING` currently holds a `Held::Wait`
/// for `addr`. Safe to call while holding `SubmitLane::state`.
#[inline]
fn waiting_has_fence(addr: usize) -> bool {
    WAITING_FENCES.contains(addr)
}

/// Count of live `Held::Value` entries across all waiting queues. Lets
/// `submit_worker` skip acquiring `VALUE_WAKE` when `WAITING` only holds fence
/// waits (`Held::Wait`) with zero active value waits.
static ACTIVE_VALUE_WAITS: AtomicUsize = AtomicUsize::new(0);

struct ValueWaitGuard;

impl ValueWaitGuard {
    #[inline]
    fn register() -> Self {
        ACTIVE_VALUE_WAITS.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ValueWaitGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_VALUE_WAITS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Lock-free check whether any waiting queue currently holds a `Held::Value`.
#[inline]
fn has_value_waiters() -> bool {
    ACTIVE_VALUE_WAITS.load(Ordering::Acquire) != 0
}

/// Fixed-capacity lock-free ring of memory addresses previously satisfied by
/// GPU writes (`crate::host::late_met`). Lets [`watch_values`] keep GPU-written
/// waits at the short 25 us spin budget while giving CPU-written gates the
/// extended `LARP_VALUE_WATCH_CPU_SPIN_US` spin budget to eliminate Windows
/// timer-tick overshoot.
struct KnownGpuWaitAddrs<const N: usize> {
    cursor: AtomicUsize,
    count: AtomicUsize,
    slots: [AtomicUsize; N],
}

impl<const N: usize> KnownGpuWaitAddrs<N> {
    const fn new() -> Self {
        Self {
            cursor: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            slots: [const { AtomicUsize::new(0) }; N],
        }
    }

    #[inline]
    fn contains(&self, addr: usize) -> bool {
        if addr == 0 {
            return false;
        }
        let n = self.count.load(Ordering::Acquire).min(N);
        self.slots[..n].iter().any(|s| s.load(Ordering::Acquire) == addr)
    }

    fn record(&self, addr: usize) {
        if addr == 0 || N == 0 || self.contains(addr) {
            return;
        }
        let idx = self.cursor.fetch_add(1, Ordering::Relaxed) % N;
        self.slots[idx].store(addr, Ordering::Release);
        self.count.fetch_max(idx + 1, Ordering::AcqRel);
    }
}

static KNOWN_GPU_WAIT_ADDRS: KnownGpuWaitAddrs<64> = KnownGpuWaitAddrs::new();

/// One thing a waiting queue holds back.
enum Held {
    /// The queue waits for the fence to reach the value (`#6859`).
    Wait(crate::fence::FenceWait, #[allow(dead_code)] WaitingFenceGuard),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait, #[allow(dead_code)] ValueWaitGuard),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in; and per
    /// host queue (`crate::queues`) the fence value from which the card has
    /// run what came before the bottom-of-pipe write that met a wait before
    /// it ([`value_met`]; 0: none).
    Run(Vec<crate::list::Detached>, Vec<usize>, [u64; 2]),
    /// A signal of the queue's, due after what it holds before it.
    Signal(crate::fence::FenceRef, u64),
}

/// The queues that hold something (their addresses). A queue is taken off
/// it and freed with this lock and [`RELEASING`] held ([`release`]): who
/// reads a queue through it holds one of the two.
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
/// Lock-free per-host-queue bitmask mirror of `!WAITING.is_empty()`
/// (bit `1 << GRAPHICS`, bit `1 << COMPUTE`) for zero-contention fast paths
/// in `release_held`, `release_held_at_present`, and `can_async_present`
/// (Wave B.2 / Wall V2-12: compute holds never defeat graphics async present).
static WAITING_NONEMPTY_MASK: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[inline(always)]
pub(crate) fn waiting_any() -> bool {
    WAITING_NONEMPTY_MASK.load(Ordering::Acquire) != 0
}

#[inline(always)]
fn waiting_graphics() -> bool {
    (WAITING_NONEMPTY_MASK.load(Ordering::Acquire) & (1u8 << crate::queues::GRAPHICS)) != 0
}

#[inline]
fn sync_waiting_mask(waiting: &[usize]) {
    let mut mask = 0u8;
    for &q in waiting {
        // SAFETY: queues in `WAITING` stay live until removed under lock.
        let kind = unsafe { (*(q as *const Queue)).kind };
        mask |= 1u8 << crate::queues::for_kind(kind);
    }
    WAITING_NONEMPTY_MASK.store(mask, Ordering::Release);
}
/// Signalled whenever a value wait or held queue may have become ready so
/// `release_held_at_present` wakes immediately without Windows `sleep()` overshoot.
static VALUE_WAKE: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());
/// Win32 auto-reset event woken alongside `VALUE_WAKE` ONLY when `watch_values`
/// is actually sleeping in `WaitForMultipleObjects` (`VALUE_WAIT_SLEEPING`),
/// eliminating both Windows 15.6 ms `Condvar` quantization AND wasted `SetEvent`
/// kernel syscalls on submit/relay threads!
static VALUE_WAKE_EVENT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static VALUE_WAIT_SLEEPING: AtomicBool = AtomicBool::new(false);

#[inline]
fn value_wake_event() -> usize {
    *VALUE_WAKE_EVENT.get_or_init(|| {
        // SAFETY: anonymous auto-reset event living for the process.
        unsafe {
            windows_sys::Win32::System::Threading::CreateEventW(
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
            ) as usize
        }
    })
}

fn notify_value_wake() {
    let mut g = lock(&VALUE_WAKE.0);
    *g = g.wrapping_add(1);
    drop(g);
    VALUE_WAKE.1.notify_all();
    if VALUE_WAIT_SLEEPING.load(Ordering::SeqCst) {
        let evt = value_wake_event();
        if evt != 0 {
            // SAFETY: live process-lifetime Win32 event handle.
            unsafe {
                windows_sys::Win32::System::Threading::SetEvent(evt as *mut std::ffi::c_void);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Decoupled async submit lane (`LARP_ASYNC_SUBMIT`, default ON when late):
// Offloads `Host::execute_late` (AskOnce, Refresh, Steps, Preludes, CardBefore,
// ExecuteCommandLists, Signal) onto dedicated thread `larp-submit` so the
// title's render/submit thread returns immediately after `list::detach`.

const SUBMIT_COALESCE_MAX_LISTS: usize = 128;
const SUBMIT_COALESCE_MAX_SIGNALS: usize = 8;

/// Diagnostic counters for submit-lane coalescing merges.
static COALESCE_DIRECT_MERGES: AtomicU64 = AtomicU64::new(0);
static COALESCE_CROSS_SIGNAL_MERGES: AtomicU64 = AtomicU64::new(0);

trait SignalFence {
    fn fence_addr(&self) -> usize;
}

impl SignalFence for crate::fence::FenceRef {
    #[inline(always)]
    fn fence_addr(&self) -> usize {
        self.addr()
    }
}

enum CoalesceJob<L, F> {
    Run {
        lists: Vec<L>,
        order: Vec<usize>,
        queue: usize,
        after: [u64; 2],
    },
    Signal {
        fence: F,
        value: u64,
        queue: Option<usize>,
    },
    Present {
        scene: std::sync::Arc<crate::resource::HostTexture>,
        over: Vec<(std::sync::Arc<crate::resource::HostTexture>, bool)>,
        frame: u64,
    },
}

type SubmitJob = CoalesceJob<crate::list::Detached, crate::fence::FenceRef>;

// SAFETY: `Detached` and `FenceRef` are exclusively owned once detached/retained
// and only accessed on `larp-submit` in strict FIFO order.
unsafe impl Send for CoalesceJob<crate::list::Detached, crate::fence::FenceRef> {}

struct CoalesceResult<F> {
    deferred_signals: Vec<(F, u64)>,
    merged_direct: usize,
    merged_cross: usize,
}

#[allow(clippy::too_many_arguments)]
fn coalesce_run<L, F: SignalFence>(
    jobs: &mut VecDeque<CoalesceJob<L, F>>,
    lists: &mut Vec<L>,
    order: &mut Vec<usize>,
    queue: usize,
    after: &mut [u64; 2],
    coalesce_across_signals: bool,
    mut has_gpu_to_cpu_fn: impl FnMut(&[L]) -> bool,
    mut has_cpu_steps_fn: impl FnMut(&[L]) -> bool,
    mut is_present_fence_fn: impl FnMut(usize) -> bool,
    mut has_waiters_fn: impl FnMut(usize) -> bool,
    mut waiting_has_fence_fn: impl FnMut(usize) -> bool,
) -> CoalesceResult<F> {
    let mut deferred_signals = Vec::new();
    let mut merged_direct = 0usize;
    let mut merged_cross = 0usize;
    if jobs.is_empty() {
        return CoalesceResult {
            deferred_signals,
            merged_direct,
            merged_cross,
        };
    }
    let other = crate::queues::other(queue);
    let mut has_gpu_to_cpu = has_gpu_to_cpu_fn(lists.as_slice());

    loop {
        // Look ahead without popping until a mergeable `Run(B)` is confirmed
        // behind 0 or more verified same-queue `Signal`s.
        let mut scan = 0usize;
        let mut found_run = false;
        while let Some(peek) = jobs.get(scan) {
            match peek {
                CoalesceJob::Signal {
                    fence,
                    queue: sig_queue,
                    ..
                } => {
                    if !coalesce_across_signals {
                        break;
                    }
                    // GUARD #4: same-queue provenance + deferred signal cap.
                    if *sig_queue != Some(queue) {
                        break;
                    }
                    if deferred_signals.len() + scan + 1 > SUBMIT_COALESCE_MAX_SIGNALS {
                        break;
                    }
                    let addr = fence.fence_addr();
                    // GUARD #2: never coalesce past LARP_FRAME_AHEAD present fence.
                    if is_present_fence_fn(addr) {
                        break;
                    }
                    // GUARD #3: stop if any CPU waiter or waiting queue depends on this fence.
                    if has_waiters_fn(addr) || waiting_has_fence_fn(addr) {
                        break;
                    }
                    scan += 1;
                }
                CoalesceJob::Run {
                    lists: next_lists,
                    queue: next_queue,
                    after: next_after,
                    ..
                } => {
                    // Same host queue + GUARD #4 list cap.
                    if *next_queue != queue
                        || lists.len().saturating_add(next_lists.len()) > SUBMIT_COALESCE_MAX_LISTS
                    {
                        break;
                    }
                    // GUARD #3: when coalescing across a Signal (`scan > 0`), opposite-queue
                    // `after` must not grow (so merging `B` never stalls `A`'s signal behind
                    // an unrelated opposite-queue flight). Direct `Run+Run` merges (`scan == 0`)
                    // retain Phase 16's `after[other].max(na[other])` behavior.
                    if scan > 0 && next_after[other] > after[other] {
                        break;
                    }
                    // GUARD #1: intra-submission GPU->CPU memory hazard (applies
                    // to BOTH direct Run+Run and cross-signal Run+Signal+Run).
                    if has_gpu_to_cpu && has_cpu_steps_fn(next_lists.as_slice()) {
                        break;
                    }
                    found_run = true;
                    break;
                }
                CoalesceJob::Present { .. } => {
                    break;
                }
            }
        }

        if !found_run {
            break;
        }

        // All 4 guards verified: pop the `scan` intervening signals in exact FIFO
        // order, then pop and merge the confirmed `Run(B)`.
        for _ in 0..scan {
            if let Some(CoalesceJob::Signal { fence, value, .. }) = jobs.pop_front() {
                deferred_signals.push((fence, value));
            }
        }
        let Some(CoalesceJob::Run {
            lists: nl,
            order: no,
            after: na,
            ..
        }) = jobs.pop_front()
        else {
            break;
        };
        if !has_gpu_to_cpu {
            has_gpu_to_cpu = has_gpu_to_cpu_fn(nl.as_slice());
        }
        let base = lists.len();
        lists.extend(nl);
        order.extend(no.into_iter().map(|idx| idx + base));
        after[0] = after[0].max(na[0]);
        after[1] = after[1].max(na[1]);
        if scan == 0 {
            merged_direct += 1;
        } else {
            merged_cross += 1;
        }
    }

    CoalesceResult {
        deferred_signals,
        merged_direct,
        merged_cross,
    }
}

struct SubmitLaneState {
    jobs: VecDeque<SubmitJob>,
    busy: bool,
    queued_runs: usize,
    queued_presents: usize,
}

struct SubmitLane {
    state: Mutex<SubmitLaneState>,
    has_work: Condvar,
    drained: Condvar,
}

const SUBMIT_LANE_MAX_RUNS: usize = 64;
const SUBMIT_LANE_MAX_PRESENTS: usize = 2;
/// Number of threads currently blocked inside `SubmitLane::drained.wait(...)`
/// so `submit_worker` skips `notify_all()` on the uncontended 99.9% fast path.
static SUBMIT_DRAIN_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline(always)]
fn notify_submit_drained(lane: &SubmitLane) {
    if SUBMIT_DRAIN_WAITERS.load(Ordering::Acquire) != 0 {
        lane.drained.notify_all();
    }
}

struct SubmitDrainWaitGuard;
impl SubmitDrainWaitGuard {
    #[inline(always)]
    fn enter() -> Self {
        SUBMIT_DRAIN_WAITERS.fetch_add(1, Ordering::SeqCst);
        Self
    }
}
impl Drop for SubmitDrainWaitGuard {
    #[inline(always)]
    fn drop(&mut self) {
        SUBMIT_DRAIN_WAITERS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Number of `SubmitJob::Run`s enqueued or currently executing before `Host::submit`
/// has incremented `STARTED`. Added to `host::submissions().0` so `retire_release`
/// never frees textures/pieces ahead of queued async submissions.
static PENDING_SUBMIT_RUNS: AtomicU64 = AtomicU64::new(0);
/// Lock-free count of total queued + active jobs on `larp-submit` (both `Run` and `Signal`)
/// so `drain_submit_lane()` returns in a single Acquire load when already drained.
static SUBMIT_LANE_INFLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static IN_SUBMIT_LANE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn pending_submit_runs() -> u64 {
    PENDING_SUBMIT_RUNS.load(Ordering::Acquire)
}

pub(crate) fn submit_lane_busy() -> bool {
    SUBMIT_LANE_INFLIGHT.load(Ordering::Relaxed) != 0
}

/// Logical-CPU floor (`>= 9`, i.e. 6C/12T+) for auto-enabling the decoupled
/// `larp-submit` MMCSS thread. On `ultra_low_vram` (`<= 4.5 GiB`, e.g. GTX 970M
/// 3 GB) or `<= 8`-thread CPUs (e.g. 4C/8T mobile/desktop), `larp-submit` lags
/// behind the title thread while global upload queues (`OWNED_SENDS`/`heapfeed`)
/// and live title RAM (`Step::Fill`/`Step::Refresh`/`open_uses`) advance ahead
/// of queued submissions (causing 1-frame torn hair explosions) and MMCSS thread
/// contention costs ~15–20% FPS. Explicit `LARP_ASYNC_SUBMIT=1|0` always wins.
const ASYNC_SUBMIT_MIN_LOGICAL_CPUS: usize = 9;

fn parse_async_submit_override(val: Option<&str>) -> Option<bool> {
    let v = val?.trim();
    if v.is_empty() {
        return None;
    }
    match v.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Some(false),
        "1" | "on" | "true" | "yes" => Some(true),
        _ => None,
    }
}

fn async_submit_enabled_for(
    late: bool,
    ultra_low_vram: bool,
    logical_cpus: usize,
    env_raw: Option<&str>,
) -> bool {
    if !late {
        return false;
    }
    if let Some(explicit) = parse_async_submit_override(env_raw) {
        return explicit;
    }
    !ultra_low_vram && logical_cpus >= ASYNC_SUBMIT_MIN_LOGICAL_CPUS
}

pub(crate) fn async_submit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let late = crate::host::late();
    let env_raw = std::env::var("LARP_ASYNC_SUBMIT").ok();
    let figs = crate::cardmem::cached_figures().or_else(crate::cardmem::figures);
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0);
    // Avoid permanently latching `ultra_low_vram = false` if single-flight
    // `LOOK_QUERY_IN_FLIGHT` returns `None` during early startup.
    if env_raw.is_none()
        && (crate::host::host_if_initialized().is_none() || figs.is_none_or(|f| f.budget == 0))
    {
        return false;
    }
    *ON.get_or_init(|| {
        let ultra_low_vram =
            figs.is_some_and(|f| crate::texheap::is_ultra_low_vram_budget(f.budget));
        let on = async_submit_enabled_for(
            late,
            ultra_low_vram,
            logical_cpus,
            env_raw.as_deref(),
        );
        if on {
            tracing::info!(
                ultra_low_vram,
                logical_cpus,
                "queues: decoupled async submit thread (larp-submit) enabled (LARP_ASYNC_SUBMIT=0 disables)"
            );
        } else if late {
            tracing::info!(
                ultra_low_vram,
                logical_cpus,
                env_override = env_raw.as_deref().unwrap_or(""),
                "queues: inline late submission on title thread (LARP_ASYNC_SUBMIT=0; auto-disabled on ultra_low_vram <=4.5 GiB or <=8 logical threads, set LARP_ASYNC_SUBMIT=1 to force)"
            );
        }
        on
    })
}

fn submit_lane() -> Option<&'static SubmitLane> {
    if !async_submit_enabled() {
        return None;
    }
    static LANE: OnceLock<Option<SubmitLane>> = OnceLock::new();
    LANE.get_or_init(|| {
        let lane = SubmitLane {
            state: Mutex::new(SubmitLaneState {
                jobs: VecDeque::with_capacity(32),
                busy: false,
                queued_runs: 0,
                queued_presents: 0,
            }),
            has_work: Condvar::new(),
            drained: Condvar::new(),
        };
        let ptr: usize = std::ptr::from_ref(&lane) as usize;
        let _ = ptr;
        Some(lane)
    })
    .as_ref()
}

fn ensure_submit_worker(lane: &'static SubmitLane) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new()
            .name("larp-submit".into())
            .spawn(move || submit_worker(lane))
        {
            tracing::error!(error = %e, "queues: failed to spawn larp-submit thread");
        }
    });
}

/// Whether `submit_worker` may coalesce consecutive `SubmitJob::Run` jobs.
/// Disabled while any waiting queue holds a `Held::Value` (`id=1334`), so a
/// producer submission publishes its bottom-of-pipe `WriteValue` flight mark
/// before any later same-queue submission can overtake the cross-queue waiter.
#[inline]
const fn should_coalesce_submit_runs(coalesce: bool, has_value_waiters: bool) -> bool {
    coalesce && !has_value_waiters
}

/// Whether `drain_held` should drain the async `SubmitLane` before concluding
/// that a `Held::Value` wait is unmet, so already-submitted flights publish
/// their `WriteValue` marks into `LINE` and convert the wait into a GPU fence
/// dependency (`after = [mark, 0]`) instead of letting another queue overtake.
#[inline]
const fn should_drain_submit_lane_for_value_wait(
    force: bool,
    late: bool,
    drained_for_value: bool,
    submit_lane_busy: bool,
) -> bool {
    !force && late && !drained_for_value && submit_lane_busy
}

/// Whether `drain_held` should yield out of the current queue's inner drain
/// loop after dispatching a `Held::Run` so other queues waiting on `Held::Value`
/// can resolve against that submission's flight mark before this queue submits
/// a subsequent pass (`id=1334` cross-queue overtaking prevention).
#[inline]
const fn should_yield_held_queue_after_run(
    force: bool,
    has_value_waiters: bool,
    waiting_queues_len: usize,
) -> bool {
    !force && has_value_waiters && waiting_queues_len > 1
}

/// Whether `release_held` must acquire `RELEASING` synchronously instead of
/// bailing on `WouldBlock`. Always true for `Fence`, `Present`, `all`, and
/// `Queue` calls while any `Held::Value` waiter is active so the submit thread
/// never races ahead of an in-progress release pass and submits Pass 3 ahead
/// of a waiting cross-queue Pass 2.
#[inline]
fn should_take_releasing_sync(opt: bool, all: bool, by: Releaser, has_value_waiters: bool) -> bool {
    !opt
        || all
        || matches!(by, Releaser::Fence | Releaser::Present)
        || (matches!(by, Releaser::Queue) && has_value_waiters)
}

fn submit_worker(lane: &'static SubmitLane) {
    crate::host::frame_thread();
    // Elevate `larp-submit` to MMCSS "Games" (fallback ABOVE_NORMAL) so
    // `Host::submit` / `ExecuteCommandLists` is never preempted by the 8
    // NORMAL-priority title recording threads or BELOW_NORMAL bulk workers.
    let _mmcss = crate::host::boost_mmcss_games();
    IN_SUBMIT_LANE.with(|c| c.set(true));
    let Some(host) = crate::host::host() else {
        return;
    };
    /// Default ON (`LARP_SUBMIT_COALESCE=0` disables): coalesce consecutive
    /// queued `SubmitJob::Run` jobs targeting the same host queue, reducing
    /// WDDM `ExecuteCommandLists` / `Signal` crossings and per-submit overhead.
    #[inline(always)]
    const fn submit_coalesce_enabled() -> bool {
        true
    }
    /// Default ON (`LARP_SUBMIT_COALESCE_ACROSS_SIGNALS=0` reverts to direct
    /// `Run+Run` coalescing only): also coalesce same-queue `Run+Signal+Run`
    /// sequences when all 4 fence/memory/waiter/provenance guards hold.
    #[inline(always)]
    const fn submit_coalesce_across_signals_enabled() -> bool {
        true
    }
    let coalesce = submit_coalesce_enabled();
    let coalesce_across_signals = coalesce && submit_coalesce_across_signals_enabled();
    loop {
        let (job, deferred_signals, merged_runs) = {
            let mut s = lock(&lane.state);
            loop {
                if let Some(mut job) = s.jobs.pop_front() {
                    s.busy = true;
                    let mut deferred_signals = Vec::new();
                    let mut merged = 0usize;
                    if should_coalesce_submit_runs(coalesce, has_value_waiters())
                        && let SubmitJob::Run {
                            ref mut lists,
                            ref mut order,
                            queue,
                            ref mut after,
                        } = job
                    {
                        let res = coalesce_run(
                            &mut s.jobs,
                            lists,
                            order,
                            queue,
                            after,
                            coalesce_across_signals,
                            crate::host::batch_has_gpu_to_cpu_effects,
                            crate::host::batch_has_cpu_steps,
                            ahead::is_present_fence,
                            crate::fence::has_waiters,
                            waiting_has_fence,
                        );
                        if res.merged_direct > 0 {
                            COALESCE_DIRECT_MERGES.fetch_add(res.merged_direct as u64, Ordering::Relaxed);
                        }
                        if res.merged_cross > 0 {
                            COALESCE_CROSS_SIGNAL_MERGES.fetch_add(res.merged_cross as u64, Ordering::Relaxed);
                        }
                        merged = res.merged_direct + res.merged_cross;
                        deferred_signals = res.deferred_signals;
                    }
                    break (job, deferred_signals, merged);
                }
                s.busy = false;
                notify_submit_drained(lane);
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                s = lane.has_work.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        match job {
            SubmitJob::Run { lists, order, queue, after } => {
                host.execute_late(lists, order, queue, after);
                let deferred_count = deferred_signals.len();
                for (fence, value) in deferred_signals {
                    if !crate::host::late_signal_on(Some(queue), fence.addr(), value) {
                        if ahead::on() {
                            ahead::fence_set(fence.addr(), value);
                        }
                        crate::fence::set(fence.as_this(), value);
                    }
                }
                let total_runs = 1 + merged_runs;
                PENDING_SUBMIT_RUNS.fetch_sub(total_runs as u64, Ordering::Release);
                {
                    let mut s = lock(&lane.state);
                    s.queued_runs = s.queued_runs.saturating_sub(total_runs);
                    if s.jobs.is_empty() {
                        s.busy = false;
                    }
                    SUBMIT_LANE_INFLIGHT.fetch_sub(total_runs + deferred_count, Ordering::Release);
                    notify_submit_drained(lane);
                }
                // Deadlock-freedom: `submit_worker` MUST NOT call `release_held`
                // directly because `release_held` -> `late_met` -> `settle_now` ->
                // `drain_submit_lane` (or `release_held_at_present` holding
                // `RELEASING` across `drain_submit_lane`) would AB-BA deadlock.
                // Skip `VALUE_WAKE` lock when `WAITING` only holds fence waits.
                if waiting_any() {
                    if has_value_waiters() {
                        notify_value_wake();
                    }
                    crate::host::poke_late_helper();
                }
            }
            SubmitJob::Signal { fence, value, queue } => {
                if !crate::host::late_signal_on(queue, fence.addr(), value) {
                    if ahead::on() {
                        ahead::fence_set(fence.addr(), value);
                    }
                    crate::fence::set(fence.as_this(), value);
                }
                {
                    let mut s = lock(&lane.state);
                    if s.jobs.is_empty() {
                        s.busy = false;
                    }
                    SUBMIT_LANE_INFLIGHT.fetch_sub(1, Ordering::Release);
                    notify_submit_drained(lane);
                }
                if waiting_any() {
                    if has_value_waiters() {
                        notify_value_wake();
                    }
                    crate::host::poke_late_helper();
                }
            }
            SubmitJob::Present { scene, over, frame } => {
                let reflex = crate::reflex::presentation();
                if ahead::on() {
                    ahead::present_number(reflex.id());
                }
                // Submits `execute_present_copy` (~40 us) on `larp-submit` and
                // offloads `DXGI::Present()` + `Meter::frame()` + `ON_PRESENT`
                // onto dedicated `larp-present` so `larp-submit` immediately
                // reaches `SubmitJob::Signal(present_fence)` & Frame N+1!
                host.present_on_submit_lane(&scene, &over, frame, reflex, ON_PRESENT.get().copied());
                {
                    let mut s = lock(&lane.state);
                    s.queued_presents = s.queued_presents.saturating_sub(1);
                    if s.jobs.is_empty() {
                        s.busy = false;
                    }
                    SUBMIT_LANE_INFLIGHT.fetch_sub(1, Ordering::Release);
                    notify_submit_drained(lane);
                }
            }
        }
    }
}

pub(crate) fn enqueue_execute_late(
    host: &crate::host::Host,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    queue: usize,
    after: [u64; 2],
) {
    if order.is_empty() {
        crate::list::recycle(lists, &order);
        return;
    }
    if let Some(lane) = submit_lane()
        && !IN_SUBMIT_LANE.with(std::cell::Cell::get)
    {
        ensure_submit_worker(lane);
        let mut s = lock(&lane.state);
        if s.queued_runs >= SUBMIT_LANE_MAX_RUNS {
            let _wg = SubmitDrainWaitGuard::enter();
            while s.queued_runs >= SUBMIT_LANE_MAX_RUNS {
                s = lane.drained.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        }
        PENDING_SUBMIT_RUNS.fetch_add(1, Ordering::AcqRel);
        SUBMIT_LANE_INFLIGHT.fetch_add(1, Ordering::AcqRel);
        s.queued_runs += 1;
        s.jobs.push_back(SubmitJob::Run { lists, order, queue, after });
        drop(s);
        lane.has_work.notify_one();
        return;
    }
    host.execute_late(lists, order, queue, after);
}

fn enqueue_present(
    scene: std::sync::Arc<crate::resource::HostTexture>,
    over: Vec<(std::sync::Arc<crate::resource::HostTexture>, bool)>,
    frame: u64,
) -> bool {
    if !async_submit_enabled() || IN_SUBMIT_LANE.with(std::cell::Cell::get) {
        return false;
    }
    let Some(lane) = submit_lane() else {
        return false;
    };
    ensure_submit_worker(lane);
    let mut s = lock(&lane.state);
    if s.queued_presents >= SUBMIT_LANE_MAX_PRESENTS {
        let _wg = SubmitDrainWaitGuard::enter();
        while s.queued_presents >= SUBMIT_LANE_MAX_PRESENTS {
            s = lane.drained.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
    SUBMIT_LANE_INFLIGHT.fetch_add(1, Ordering::AcqRel);
    s.queued_presents += 1;
    s.jobs.push_back(SubmitJob::Present { scene, over, frame });
    drop(s);
    lane.has_work.notify_one();
    true
}

fn enqueue_signal(fence: This, value: u64, queue: Option<usize>) -> bool {
    if let Some(lane) = submit_lane()
        && !IN_SUBMIT_LANE.with(std::cell::Cell::get)
    {
        let mut s = lock(&lane.state);
        if s.busy || !s.jobs.is_empty() {
            SUBMIT_LANE_INFLIGHT.fetch_add(1, Ordering::AcqRel);
            s.jobs.push_back(SubmitJob::Signal {
                fence: crate::fence::FenceRef::retain(fence),
                value,
                queue,
            });
            drop(s);
            lane.has_work.notify_one();
            return true;
        }
    }
    false
}

/// Waits until all queued async submissions and signals have been handed to
/// `Host::execute_late` / `late_signal`. Fast-path 1 Acquire load when idle.
pub(crate) fn drain_submit_lane() {
    if SUBMIT_LANE_INFLIGHT.load(Ordering::Acquire) == 0 || IN_SUBMIT_LANE.with(std::cell::Cell::get) {
        return;
    }
    let Some(lane) = submit_lane() else {
        return;
    };
    let mut s = lock(&lane.state);
    if s.busy || !s.jobs.is_empty() {
        let _wg = SubmitDrainWaitGuard::enter();
        while s.busy || !s.jobs.is_empty() {
            s = lane.drained.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// One pass of [`release_held`] at a time. A queue's own submissions keep
/// their order without it: a pass holds the queue's `held` lock from
/// taking a submission off its front until the submission is sent, so a
/// second pass cannot send the one behind it first. What it orders is the
/// pass's last word, [`STANDS_AT_VALUE`]: each pass says whether a queue
/// is left standing at an unmet memory value, and with two passes at once
/// an older pass's "no" could land after a newer pass's "yes", and the
/// watcher ([`watch_values`]) would sleep while a queue stands at the gate.
/// It is held for the whole pass, waits for the card included, and is not
/// narrowed: every wait for the card inside a pass is also under the host's
/// submission lock (a submission sent or waited for, a settle for a value
/// wait), which any caller that could send work needs as well, so a
/// narrower lock would free no one to send. It also keeps a queue from
/// being freed while a pass reads it from its copy of [`WAITING`]
/// ([`release`]).
static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Set when a speculative `release_held(false, _)` sees `RELEASING` busy and
/// returns without blocking; the current holder re-checks after its pass.
static RECHECK: AtomicBool = AtomicBool::new(false);

/// Who waits to take [`RELEASING`] ([`RELEASE_WAITED`]'s places).
#[derive(Clone, Copy)]
pub(crate) enum Releaser {
    /// The title's queue calls: a submission, a wait, the release of a
    /// queue.
    Queue = 0,
    /// The title's present.
    Present = 1,
    /// A fence set at once by a signal (`crate::fence`): the title's
    /// signal on the fence, or a queue's that nothing holds back.
    Fence = 2,
    /// The thread that looks at the queues after a landing
    /// (`crate::host`).
    Helper = 3,
    /// The thread that watches the memory value a queue stands at
    /// ([`watch_values`]).
    Watcher = 4,
}

/// Since the last frame-rate line: microseconds spent waiting to take
/// [`RELEASING`], by [`Releaser`].
static RELEASE_WAITED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`RELEASING`], taken for `by`, its wait counted.
fn releasing(by: Releaser) -> std::sync::MutexGuard<'static, ()> {
    let waiting = std::time::Instant::now();
    let one = larp_tracy::lock_mutex(&RELEASING, larp_tracy::location!("lock wait: RELEASING"));
    RELEASE_WAITED[by as usize].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
    one
}

/// For the frame-rate line: [`RELEASE_WAITED`] since the last one, and
/// zeroed.
pub(crate) fn release_waited() -> [u64; 5] {
    RELEASE_WAITED.each_ref().map(|w| w.swap(0, Ordering::Relaxed))
}

/// Whether a queue stands at a wait for a memory value that is not met
/// ([`release_held`] says so each time it has looked), and the word for the
/// thread that watches such memory ([`watch_values`]).
static STANDS_AT_VALUE: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// How often the memory of a value wait a queue stands at is read.
const VALUE_WATCH: std::time::Duration = std::time::Duration::from_micros(100);

/// The thread that reads the memory value a queue stands at, while one
/// does, and has the queues looked at once it is met.
///
/// A queue's wait for a memory value is the card's on the console: the
/// card goes on when the value is there, whoever stored it. The title
/// stores one such value with its CPU, with no call of ours behind the
/// store: its CPU gate word, by a job that nothing on its CPU waits for.
/// Everything else that
/// looks at the queues is a call of the title's or a landing of ours
/// ([`release_held`]'s callers), and the title need not make one: its
/// render thread, in a synchronous texture read-back, submits and then
/// spins on its fence's memory, the signal of which the queue holds behind
/// the gate's wait. With the store after the last look, no frame followed
/// (five runs, the first frame of the world at a cap of
/// 60).
/// Short spin-yield budget for GPU-written waits (1-5 ms away on the card) so
/// [`watch_values`] never burns CPU cores waiting on the GPU.
const VALUE_WATCH_GPU_SPIN_US: u64 = 25;
/// Default extended spin-yield budget (`LARP_VALUE_WATCH_CPU_SPIN_US`) for
/// CPU-written gate words so they wake in ~1-20 us instead of overshooting
/// 0.5-1.0 ms on Windows' condvar timer tick.
const VALUE_WATCH_CPU_SPIN_DEFAULT_US: u64 = 200;
const VALUE_WATCH_CPU_SPIN_MAX_US: u64 = 1000;

/// Parses `LARP_VALUE_WATCH_CPU_SPIN_US` (default `200` us, clamped `0..=1000`;
/// `=0` reverts CPU gates to the existing 25 us spin).
fn parse_value_watch_cpu_spin_us(raw: Option<&str>) -> u64 {
    match raw.and_then(|s| s.trim().parse::<u64>().ok()) {
        Some(us) => us.min(VALUE_WATCH_CPU_SPIN_MAX_US),
        None => VALUE_WATCH_CPU_SPIN_DEFAULT_US,
    }
}

fn value_watch_cpu_spin_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        let raw = std::env::var("LARP_VALUE_WATCH_CPU_SPIN_US").ok();
        let us = parse_value_watch_cpu_spin_us(raw.as_deref());
        tracing::info!(
            cpu_spin_us = us,
            gpu_spin_us = VALUE_WATCH_GPU_SPIN_US,
            "queues: adaptive value-wait spin configured (LARP_VALUE_WATCH_CPU_SPIN_US)"
        );
        us
    })
}

/// Selects the spin-yield budget in microseconds for a front `Held::Value`:
/// GPU-written waits always stay at [`VALUE_WATCH_GPU_SPIN_US`] (25 us);
/// CPU-written gates use `cpu_spin_us` when `> VALUE_WATCH_GPU_SPIN_US`
/// (`=0` reverts to 25 us).
#[inline]
fn select_value_watch_spin_us(is_cpu_gate: bool, cpu_spin_us: u64) -> u64 {
    if is_cpu_gate && cpu_spin_us > VALUE_WATCH_GPU_SPIN_US {
        cpu_spin_us
    } else {
        VALUE_WATCH_GPU_SPIN_US
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ValueWaitPoll {
    met: bool,
    is_cpu_gate: bool,
    front_addr: usize,
}

#[inline]
fn is_cpu_gate_wait(addr: usize, bytes: usize) -> bool {
    if addr == 0 || submit_lane_busy() || KNOWN_GPU_WAIT_ADDRS.contains(addr) {
        return false;
    }
    !crate::host::flights_write(addr, addr.saturating_add(bytes))
}

fn poll_value_waits() -> ValueWaitPoll {
    let mut out = ValueWaitPoll::default();
    let Ok(waiting) = WAITING.try_lock() else {
        return out;
    };
    for &q in waiting.iter() {
        // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
        let held = unsafe { &(*(q as *const Queue)).held };
        let Ok(held) = held.try_lock() else {
            continue;
        };
        if let Some(Held::Value(wait, _)) = held.front() {
            if wait.met() {
                out.met = true;
                return out;
            }
            let (addr, bytes) = wait.place();
            if out.front_addr == 0 {
                out.front_addr = addr;
            }
            if is_cpu_gate_wait(addr, bytes) {
                out.is_cpu_gate = true;
                out.front_addr = addr;
            }
        }
    }
    out
}

fn check_value_waits_met() -> bool {
    WAITING.try_lock().is_ok_and(|waiting| {
        waiting.iter().any(|&q| {
            // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
            let held = unsafe { &(*(q as *const Queue)).held };
            held.try_lock()
                .is_ok_and(|held| matches!(held.front(), Some(Held::Value(wait, _)) if wait.met()))
        })
    })
}

fn watch_values() {
    crate::host::frame_thread();
    let cpu_spin_us = value_watch_cpu_spin_us();
    let mut spun_us = 0u64;
    let mut last_addr = 0usize;
    // Create a high-resolution Windows waitable timer once for this thread so
    // the 100 us poll interval never quantizes to 0.5-15.6 ms OS timer ticks.
    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    let hr_timer: *mut std::ffi::c_void = unsafe {
        windows_sys::Win32::System::Threading::CreateWaitableTimerExW(
            std::ptr::null(),
            std::ptr::null(),
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            TIMER_ALL_ACCESS,
        )
    };
    let wake_evt = value_wake_event() as *mut std::ffi::c_void;
    loop {
        {
            let mut stands = lock(&STANDS_AT_VALUE.0);
            while !*stands {
                spun_us = 0;
                last_addr = 0;
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                stands = STANDS_AT_VALUE.1.wait(stands).unwrap_or_else(|e| e.into_inner());
            }
        }
        let poll = poll_value_waits();
        let mut met = poll.met;
        if !met {
            if poll.front_addr != 0 && poll.front_addr != last_addr {
                last_addr = poll.front_addr;
                spun_us = 0;
            }
            let budget_us = select_value_watch_spin_us(poll.is_cpu_gate, cpu_spin_us);
            let rem_us = budget_us.saturating_sub(spun_us);
            if rem_us > 0 && waiting_any() {
                let started = std::time::Instant::now();
                let deadline = started + std::time::Duration::from_micros(rem_us);
                let mut spins = 16u32;
                while waiting_any() && std::time::Instant::now() < deadline {
                    for _ in 0..spins {
                        std::hint::spin_loop();
                    }
                    spins = (spins << 1).min(128);
                    // SAFETY: Win32 yield to ready threads without sleeping on the OS timer tick.
                    unsafe { windows_sys::Win32::System::Threading::SwitchToThread() };
                    if check_value_waits_met() {
                        met = true;
                        break;
                    }
                }
                spun_us = spun_us.saturating_add(started.elapsed().as_micros().max(1) as u64);
            }
        }
        if !met {
            let wake_epoch = *lock(&VALUE_WAKE.0);
            // Re-check after capturing `wake_epoch` so a concurrent submit wake is not missed.
            met = check_value_waits_met();
            if !met {
                if !hr_timer.is_null() && !wake_evt.is_null() {
                    VALUE_WAIT_SLEEPING.store(true, Ordering::SeqCst);
                    let still_same = *lock(&VALUE_WAKE.0) == wake_epoch;
                    if still_same {
                        // 500 us high-res fallback timer (30x tighter than Windows 15.6 ms tick,
                        // 5x fewer kernel timer wakes than 100 us; GPU write/signal wakes immediately
                        // via `VALUE_WAKE_EVENT`).
                        const FALLBACK_POLL_100NS: i64 = -5_000;
                        let handles = [wake_evt, hr_timer];
                        // SAFETY: valid high-res timer + process-lifetime event handle.
                        unsafe {
                            let _ = windows_sys::Win32::System::Threading::SetWaitableTimer(
                                hr_timer,
                                &FALLBACK_POLL_100NS,
                                0,
                                None,
                                std::ptr::null(),
                                0,
                            );
                            windows_sys::Win32::System::Threading::WaitForMultipleObjects(
                                2,
                                handles.as_ptr(),
                                0,
                                windows_sys::Win32::System::Threading::INFINITE,
                            );
                        }
                    }
                    VALUE_WAIT_SLEEPING.store(false, Ordering::Release);
                } else {
                    let g = lock(&VALUE_WAKE.0);
                    if *g == wake_epoch {
                        let _ = VALUE_WAKE.1.wait_timeout(g, VALUE_WATCH);
                    }
                }
                // Without a wait for a lock a looker holds: it looks itself.
                met = check_value_waits_met();
            }
        }
        if met {
            spun_us = 0;
            last_addr = 0;
            notify_value_wake();
            static SEEN: AtomicU64 = AtomicU64::new(0);
            let seen = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
            if seen <= 4 || seen.is_power_of_two() {
                tracing::debug!(
                    times = seen,
                    "queues: a memory value a queue stood at was stored with no call behind it; the queues are looked at"
                );
            }
            release_held(false, Releaser::Watcher);
        }
    }
}

/// Says whether a queue stands at an unmet wait for a memory value
/// ([`STANDS_AT_VALUE`]), and starts the thread that watches for it.
fn stands_at_value(stands: bool) {
    let mut now = lock(&STANDS_AT_VALUE.0);
    if *now == stands {
        return;
    }
    *now = stands;
    drop(now);
    if stands {
        static WATCHER: std::sync::Once = std::sync::Once::new();
        WATCHER.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("larp-value-wait".into()).spawn(watch_values) {
                tracing::warn!(error = %e, "queues: no thread to watch the memory values they wait for");
            }
        });
        STANDS_AT_VALUE.1.notify_one();
    }
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// Queues wait for fences, and a list is cut into host lists at its waits
// for memory values (`crate::list::cut`): a queue runs a submission part by
// part ([`submit_cut`]), standing at each wait until the value is in
// memory, with everything recorded before the wait run and its
// bottom-of-pipe writes done, as on the console.
//
// Holding a submission whole made the title's queues wait for each other:
// a graphics submission was held for a value a compute list writes, and
// that compute list for a value an earlier list of the same graphics
// submission writes. Nothing moved until the present forced it, and the
// title reached its present only after waiting about 2.5 s, every frame
// (four runs: 2.4-2.9 s from the last submission to the present call,
// 13-32 ms before waits were honoured; the frame's main graphics
// submissions, 88 lists, ran forced, the compute lists before them).
// Held list by list a wait still held its whole list: the title's lists
// are chains of jobs, each behind a wait for a value another queue's list
// writes in the middle of its own chain (one frame: a compute
// list of 433 commands with 13 waits; graphics lists of the form "341
// dispatches, wait, draws"), so two lists each waited for a write behind
// the other's wait and only the present moved them, in the wrong order.
//
// A present runs what queues still hold: a wait is not kept across frames.

/// A submission to a queue whose lists are cut at their waits.
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = {
        let q = queue(this);
        let held = lock(&q.held);
        if held.is_empty() && !q.running.load(Ordering::Acquire) {
            lists
                .iter()
                .position(|&l| crate::list::cut_list(l))
                .unwrap_or(lists.len())
        } else {
            0
        }
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::host_list(l) {
                Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    let split_held = if first < lists.len() && crate::copyback::buffers::whole_enabled() {
        let head_has_lists =
            first > 0 && lists[..first].iter().any(|&l| crate::list::has_any_host_lists(l));
        let tail_has_lists = lists[first..].iter().any(|&l| crate::list::has_any_host_lists(l));
        if head_has_lists && tail_has_lists {
            let held = std::sync::Arc::new(crate::copyback::buffers::Held::default());
            for &l in &lists[..first] {
                for h in crate::list::host_lists_of(l) {
                    h.hold_readbacks(std::sync::Arc::clone(&held), false);
                }
            }
            Some(held)
        } else {
            None
        }
    } else {
        None
    };
    if first > 0 && crate::host::late() {
        // Before enqueueing a non-waiting submission (e.g. DIRECT Pass 3) while
        // another queue stands on `Held::Value` (e.g. COMPUTE Pass 2 waiting on
        // DIRECT Pass 1's `WriteValue` still in `SubmitLane`), flush ready value
        // waits first so Pass 2 converts to a GPU `queue_wait` and queues ahead
        // of Pass 3 (`id=1334`).
        if has_value_waiters() {
            release_held(false, Releaser::Queue);
        }
        let host_queue = crate::queues::for_kind(queue(this).kind);
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        enqueue_execute_late(host, taken, order, host_queue, [0; 2]);
    } else if first > 0 {
        let now: Vec<_> = lists[..first]
            .iter()
            .flat_map(|&l| crate::list::host_lists_of(l))
            .collect();
        host.execute(&now);
        // They have run: their descriptor tables' slots are free again, as
        // on the path without cuts ([`execute`]). This path replaced that
        // one without the call, so the lists that run at once kept their
        // slots until the title's reset and the ring ran out as before
        // (one run: 3,143 of 15,942 tables refused in one frame).
        crate::list::tables_done(&lists[..first]);
    }
    // An upscaler dispatch among them is the one the next present's frame
    // generation goes by, whether its list runs now or is held at a wait:
    // the present runs what the queues still hold before it shows anything.
    crate::dlssfg::submitted(lists);
    if first < lists.len() {
        let mut parts = crate::list::detach_parts(&lists[first..]);
        if crate::copyback::buffers::whole_enabled() {
            let last_nonempty = parts.iter().rposition(|(_, taken, _)| !taken.is_empty());
            let nonempty_parts = parts.iter().filter(|(_, taken, _)| !taken.is_empty()).count();
            let held = split_held.or_else(|| {
                (nonempty_parts >= 2).then(|| std::sync::Arc::new(crate::copyback::buffers::Held::default()))
            });
            if let (Some(held), Some(last_idx)) = (held, last_nonempty) {
                for (idx, (_, taken, _)) in parts.iter_mut().enumerate() {
                    let part_is_last = idx == last_idx;
                    for d in taken.iter_mut() {
                        d.hold_readbacks(std::sync::Arc::clone(&held), part_is_last);
                    }
                }
            }
        }
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::debug!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "queues: a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(|w| Held::Value(w, ValueWaitGuard::register())));
                held.push_back(Held::Run(taken, order, [0; 2]));
            }
        }
        let mut waiting = lock(&WAITING);
        if !waiting.contains(&(this as usize)) {
            waiting.push(this as usize);
            sync_waiting_mask(&waiting);
        }
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false, Releaser::Queue);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence) or is currently dispatching a held submission: whether it was added.
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let q = queue(this);
    let mut held = lock(&q.held);
    if held.is_empty() && !q.running.load(Ordering::Acquire) {
        return false;
    }
    held.push_back(what());
    true
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum DrainForce {
    /// Only drain queues whose waits are met.
    None,
    /// Allow only this presenting queue address past unmet waits that were
    /// already queued before `end` (`queue.taken < end`, `67-moist-larp 2f23d6f7`).
    QueueUpTo(usize, u64),
    /// Allow every waiting queue past unmet waits (used only on `SuspendX`).
    All,
}

impl DrainForce {
    #[inline]
    fn forces(self, q: usize, taken: u64) -> bool {
        match self {
            Self::None => false,
            Self::QueueUpTo(presenting, end) => presenting == q && taken < end,
            Self::All => true,
        }
    }

    #[inline]
    fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::QueueUpTo(..) => "present",
            Self::All => "suspend_all",
        }
    }
}

/// Classifies an unmet `ValueWait` passed under a forced drain (`BNT-058`) so
/// logs separate benign world-load CPU escapes from missing GPU `WriteBufferImmediate`
/// signals on known GPU-written wait addresses.
#[inline]
fn unmet_value_wait_cause(
    flights_write: bool,
    submit_lane_busy: bool,
    known_gpu_addr: bool,
) -> &'static str {
    if flights_write {
        "in_flight_gpu_write"
    } else if submit_lane_busy {
        "submit_lane_pending"
    } else if known_gpu_addr {
        "known_gpu_addr_no_flight"
    } else {
        "cpu_or_unseen_gpu_signal"
    }
}

/// G3-equivalent counters for presenting-queue wait escapes (BC has no `gates.rs`).
static UNMET_WAITS_AT_PRESENT: AtomicU64 = AtomicU64::new(0);
static PRESENTS_PAST_FENCE: AtomicU64 = AtomicU64::new(0);
static PRESENT_WAITS_TIMED_OUT: AtomicU64 = AtomicU64::new(0);

/// Default ON (`LARP_PRESENT_DEP_WAIT=0` disables scoped `QueueUpTo` and
/// `Held::Wait` grace waiting at Present for A/B testing).
#[inline(always)]
const fn present_dep_wait_enabled() -> bool {
    true
}

/// Returns `true` when the pass stopped early because too many host lists are
/// in flight; the caller MUST drop `RELEASING` before waiting via
/// `host.wait_for_fewer_lists()` and then re-enter (`W23A-9(a)`, ref
/// `02-larpcity 5b377f3f8 #1374`, `GPL-3.0-or-later`).
fn drain_held(forcing: DrainForce) -> bool {
    let _drain_timer = crate::framewaits::call(crate::framewaits::Call::ListDrain);
    // Whether a queue is left standing at a memory value: the last pass
    // over the queues says (it moves nothing).
    let mut at_value;
    let mut passed_unmet = false;
    let mut drained_for_value = false;
    let mut full = false;
    loop {
        at_value = false;
        let queues = lock(&WAITING).clone();
        let waiting_queues_len = queues.len();
        let mut moved = false;
        for q in queues {
            // SAFETY: a live queue: one is freed and taken off the list
            // only with `RELEASING` held, which this pass holds
            // ([`release`]).
            let queue_ref = unsafe { &*(q as *const Queue) };
            let mut held = lock(&queue_ref.held);
            loop {
                let force = forcing.forces(q, queue_ref.taken.load(Ordering::Relaxed));
                let met = match held.front() {
                    None => break,
                    Some(Held::Wait(wait, _)) if !force && !wait.met() => {
                        break;
                    }
                    Some(Held::Wait(wait, _)) if !wait.met() => {
                        passed_unmet = true;
                        None
                    }
                    Some(Held::Value(wait, _)) => match value_met(wait) {
                        None if should_drain_submit_lane_for_value_wait(
                            force,
                            crate::host::late(),
                            drained_for_value,
                            submit_lane_busy(),
                        ) =>
                        {
                            // Earlier submissions (e.g. DIRECT Pass 1) are still
                            // in `SubmitLane` and have not yet published their
                            // `WriteValue` flight marks into `LINE`. Drain the
                            // CPU submit lane without holding `queue_ref.held`,
                            // then re-check so this wait resolves to a GPU
                            // `queue_wait` instead of letting another queue overtake.
                            drained_for_value = true;
                            drop(held);
                            drain_submit_lane();
                            held = lock(&queue_ref.held);
                            continue;
                        }
                        None if !force => {
                            at_value = true;
                            break;
                        }
                        met => met,
                    },
                    Some(_) => None,
                };
                let front = held.pop_front().unwrap();
                queue_ref.taken.fetch_add(1, Ordering::Relaxed);
                let mut yield_after_run = false;
                match front {
                    Held::Wait(..) => {}
                    Held::Value(wait, _guard) => {
                        // The part behind the wait goes behind the write
                        // that meets it, on whichever host queue.
                        if let Some(after) = met
                            && let Some(Held::Run(_, _, behind)) = held.iter_mut().find(|h| matches!(h, Held::Run(..)))
                        {
                            for (b, a) in behind.iter_mut().zip(after) {
                                *b = (*b).max(a);
                            }
                        }
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if force && met.is_none() {
                            passed_unmet = true;
                            UNMET_WAITS_AT_PRESENT.fetch_add(1, Ordering::Relaxed);
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                let (addr, bytes) = wait.place();
                                let now = wait.now();
                                let known_gpu_addr = KNOWN_GPU_WAIT_ADDRS.contains(addr);
                                let flights_write =
                                    crate::host::flights_write(addr, addr.saturating_add(bytes));
                                let lane_busy = submit_lane_busy();
                                let cause = unmet_value_wait_cause(
                                    flights_write,
                                    lane_busy,
                                    known_gpu_addr,
                                );
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    queue_kind = queue_ref.kind,
                                    forced_by = forcing.label(),
                                    cause,
                                    now = ?now,
                                    known_gpu_addr,
                                    flights_write,
                                    late = crate::host::late(),
                                    submit_lane_busy = lane_busy,
                                    drained_for_value,
                                    remaining_held = held.len(),
                                    waiting_queues = waiting_queues_len,
                                    ?wait,
                                    "queues: a wait for a memory value was not met at a present; the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(mut lists, mut order, after) => {
                        // Mark queue as dispatching and drop `held` lock so concurrent
                        // `submit_cut`/`signal`/`wait` never block during submission
                        // while strict FIFO ordering is preserved via `queue_ref.running`.
                        queue_ref.running.store(true, Ordering::Release);
                        drop(held);
                        // Diagnostics: the fed heap's check names the
                        // lists a released part (`crate::heapfeed::Released`).
                        #[cfg(feature = "diagnostics")]
                        let _released = crate::heapfeed::Released::part();
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {force})",
                                order.len()
                            )
                        });
                        if crate::host::late()
                            && let Some(host) = crate::host::host()
                        {
                            // Not waited for: the host keeps the lists
                            // until they are settled.
                            let kind = queue_ref.kind;
                            if force {
                                drain_submit_lane();
                                full = host.execute_late_unwaited(
                                    lists,
                                    order,
                                    crate::queues::for_kind(kind),
                                    after,
                                );
                            } else {
                                enqueue_execute_late(host, lists, order, crate::queues::for_kind(kind), after);
                            }
                        } else {
                            let _ = after;
                            let ran = match crate::host::host() {
                                Some(host) => {
                                    crate::list::resolve_detached(&mut lists, &mut order);
                                    crate::list::materialize_barriers_in(&mut lists, &mut order);
                                    let runs: Vec<&crate::host::HostList> =
                                        order.iter().filter_map(|&i| lists[i].as_host()).collect();
                                    if !runs.is_empty() {
                                        host.execute(&runs);
                                    }
                                    true
                                }
                                None => false,
                            };
                            // They have run: their host lists are used again.
                            if ran {
                                crate::list::recycle(lists, &order);
                            }
                        }
                        if force {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "queues: a queue still held a submission at a present; its fence was not reached"
                                );
                            }
                        }
                        held = lock(&queue_ref.held);
                        queue_ref.running.store(false, Ordering::Release);
                        drained_for_value = false;
                        yield_after_run = should_yield_held_queue_after_run(
                            force,
                            has_value_waiters(),
                            waiting_queues_len,
                        );
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, value) => {
                        let host_queue = crate::queues::for_kind(queue_ref.kind);
                        if !force && enqueue_signal(fence.as_this(), value, Some(host_queue)) {
                            // Ordered behind queued SubmitJob::Runs on `larp-submit`.
                        } else if !crate::host::late_signal_on(Some(host_queue), fence.addr(), value) {
                            if ahead::on() {
                                ahead::fence_set(fence.addr(), value);
                            }
                            crate::fence::set(fence.as_this(), value);
                        }
                        drained_for_value = false;
                    }
                }
                moved = true;
                if full {
                    break;
                }
                if yield_after_run {
                    break;
                }
            }
            if held.is_empty() {
                let mut waiting = lock(&WAITING);
                waiting.retain(|&w| w != q);
                sync_waiting_mask(&waiting);
            }
            if full {
                if passed_unmet {
                    PRESENTS_PAST_FENCE.fetch_add(1, Ordering::Relaxed);
                }
                return true;
            }
        }
        if !moved {
            break;
        }
    }
    if passed_unmet {
        PRESENTS_PAST_FENCE.fetch_add(1, Ordering::Relaxed);
    }
    stands_at_value(at_value);
    false
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one. `by` says who calls, for the count of waits to take
/// [`RELEASING`].
pub(crate) fn release_held(all: bool, by: Releaser) {
    if !waiting_any() {
        return;
    }
    let opt = crate::perf_flags::opt_release_held();
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Release);
    // Only speculative helper/watcher (and queue calls with no active value waits)
    // may return on contention; fence signals stay synchronous so a rapid fence
    // rewind cannot hide an intermediate signal value, present drains synchronously,
    // and queue calls with active `Held::Value` waiters drain synchronously so a
    // later DIRECT pass never overtakes a waiting COMPUTE pass (`id=1334`).
    let mut guard = if !should_take_releasing_sync(opt, all, by, has_value_waiters()) {
        RECHECK.store(true, Ordering::SeqCst);
        match RELEASING.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return,
        }
    } else {
        releasing(by)
    };
    loop {
        RECHECK.store(false, Ordering::SeqCst);
        let full = drain_held(if all { DrainForce::All } else { DrainForce::None });
        drop(guard);
        if full {
            if let Some(host) = crate::host::host() {
                host.wait_for_fewer_lists();
            }
            guard = releasing(by);
            continue;
        }
        if !crate::perf_flags::opt_release_held() || !RECHECK.load(Ordering::SeqCst) {
            break;
        }
        guard = match RELEASING.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => break,
        };
    }
}

/// Bounded grace wait at `PresentX` before forcing unmet `Held::Value` waits
/// (`LARP_PRESENT_WAIT_MS`, default `1` ms, `0` disables grace polling, max `20` ms).
fn present_wait_grace() -> std::time::Duration {
    static GRACE: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *GRACE.get_or_init(|| {
        let ms = std::env::var("LARP_PRESENT_WAIT_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1)
            .min(20);
        std::time::Duration::from_millis(ms)
    })
}

fn has_held_value_waits() -> bool {
    if !has_value_waiters() {
        return false;
    }
    let waiting = lock(&WAITING);
    for &q in waiting.iter() {
        // SAFETY: queue entries stay live while present in `WAITING` (held under lock).
        let held = unsafe { &(*(q as *const Queue)).held };
        if let Ok(h) = held.try_lock()
            && matches!(h.front(), Some(Held::Value(..)))
        {
            return true;
        }
    }
    false
}

fn has_held_dep_waits(presenting: This, include_fence_waits: bool) -> bool {
    if !include_fence_waits {
        return has_held_value_waits();
    }
    if has_held_value_waits() {
        return true;
    }
    if presenting.is_null() {
        return false;
    }
    let q = queue(presenting);
    if let Ok(h) = q.held.try_lock() {
        return matches!(h.front(), Some(Held::Wait(..) | Held::Value(..)));
    }
    false
}

/// Snapshots the exclusive `taken` upper bound of `presenting`'s currently
/// queued items so the Present escape never bypasses waits queued later.
fn present_escape_end(presenting: This) -> Option<u64> {
    if presenting.is_null() {
        return None;
    }
    let q = queue(presenting);
    let held = lock(&q.held);
    (!held.is_empty()).then(|| q.taken.load(Ordering::Relaxed) + held.len() as u64)
}

/// At a present: drains queued async submissions first, drains ready held work,
/// briefly waits via spin/yield + condvar (zero Windows `sleep()` timer overshoot!)
/// for any CPU-gate `Held::Value` wait (and presenting-queue `Held::Wait` fence
/// wait when `LARP_PRESENT_DEP_WAIT` is enabled) up to `LARP_PRESENT_WAIT_MS`
/// (default 1 ms), and only forces waits queued before Present began.
fn release_held_at_present(presenting: This, late: bool) {
    drain_submit_lane();
    if !waiting_any() {
        return;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Release);
    let dep_wait = present_dep_wait_enabled();
    let grace = present_wait_grace();
    let mut timed_out = false;
    if !grace.is_zero() {
        {
            let _guard = releasing(Releaser::Present);
            RECHECK.store(false, Ordering::SeqCst);
            drain_held(DrainForce::None);
        }
        drain_submit_lane();
        if waiting_any() && has_held_dep_waits(presenting, dep_wait) {
            let started = std::time::Instant::now();
            while started.elapsed() < grace {
                let elapsed = started.elapsed();
                if elapsed < std::time::Duration::from_micros(400) {
                    for _ in 0..16 {
                        std::hint::spin_loop();
                    }
                    std::thread::yield_now();
                } else {
                    // Wait on VALUE_WAKE condvar (woken immediately by larp-submit
                    // or larp-value-wait) capped tightly to remaining grace.
                    let rem = grace.saturating_sub(elapsed).min(std::time::Duration::from_micros(250));
                    if rem.is_zero() {
                        break;
                    }
                    let g = lock(&VALUE_WAKE.0);
                    if has_value_waiters() || dep_wait {
                        let _ = VALUE_WAKE.1.wait_timeout(g, rem);
                    }
                }
                {
                    let _guard = releasing(Releaser::Present);
                    RECHECK.store(false, Ordering::SeqCst);
                    drain_held(DrainForce::None);
                }
                drain_submit_lane();
                if !waiting_any() || !has_held_dep_waits(presenting, dep_wait) {
                    break;
                }
            }
            timed_out = waiting_any() && has_held_dep_waits(presenting, dep_wait);
        }
        if !waiting_any() {
            return;
        }
    }
    let mut guard = releasing(Releaser::Present);
    loop {
        RECHECK.store(false, Ordering::SeqCst);
        let mut full = false;
        if late {
            full = drain_held(DrainForce::None);
        }
        // Scope the PresentX wait override strictly to the presenting queue (#6286)
        // and, when `LARP_PRESENT_DEP_WAIT` is on, only to entries already queued
        // before the escape pass (`67-moist-larp 2f23d6f7`).
        if !full {
            let forcing = if dep_wait {
                match present_escape_end(presenting) {
                    Some(end) => {
                        if timed_out {
                            PRESENT_WAITS_TIMED_OUT.fetch_add(1, Ordering::Relaxed);
                        }
                        DrainForce::QueueUpTo(presenting as usize, end)
                    }
                    None => DrainForce::None,
                }
            } else {
                DrainForce::QueueUpTo(presenting as usize, u64::MAX)
            };
            full = drain_held(forcing);
        }
        if full {
            drop(guard);
            if let Some(host) = crate::host::host() {
                host.wait_for_fewer_lists();
            }
            guard = releasing(Releaser::Present);
            continue;
        }
        drop(guard);
        break;
    }
    drain_submit_lane();
    if crate::perf_flags::opt_release_held() && RECHECK.load(Ordering::SeqCst) {
        release_held(false, Releaser::Present);
        drain_submit_lane();
    }
}

/// What each waiting queue holds, for the stall report (`crate::stall`):
/// its kind, what it stands at with the value there now, and what is
/// behind that. A title thread that waits for a fence a queue holds a
/// signal of, before the present that would run the queue on, waits for
/// good (the title's synchronous texture read-back does, in three runs).
/// Looks without waiting: a lock found held is said.
pub(crate) fn held_report() -> Vec<String> {
    let Ok(waiting) = WAITING.try_lock() else {
        return vec!["queues: the list of waiting queues is locked".into()];
    };
    let mut lines = Vec::new();
    for &q in waiting.iter() {
        // SAFETY: a live queue: one is freed and taken off the list with the list locked ([`release`]).
        let queue = unsafe { &*(q as *const Queue) };
        let Ok(held) = queue.held.try_lock() else {
            lines.push(format!("queue {q:#x} kind {}: what it holds is locked", queue.kind));
            continue;
        };
        let stands = match held.front() {
            None => "nothing".to_string(),
            Some(Held::Wait(wait, _)) => {
                format!(
                    "a wait for the fence {:#x} to reach {} (now {})",
                    wait.fence.addr(),
                    wait.target,
                    crate::fence::value(wait.fence.as_this())
                )
            }
            Some(Held::Value(wait, _)) => format!("{wait:?} (in memory now: {:?})", wait.now()),
            Some(Held::Run(_, order, _)) => format!("a submission of {} lists", order.len()),
            Some(Held::Signal(fence, value)) => format!("a signal of the fence {:#x} to {value}", fence.addr()),
        };
        let count = |f: fn(&Held) -> bool| held.iter().filter(|h| f(h)).count();
        let signals: Vec<String> = held
            .iter()
            .filter_map(|h| match h {
                Held::Signal(fence, value) => {
                    Some(format!("{:#x} to {value} (now {})", fence.addr(), crate::fence::value(fence.as_this())))
                }
                _ => None,
            })
            .take(4)
            .collect();
        lines.push(format!(
            "queue {q:#x} kind {} stands at {stands}; behind it {} fence waits, {} value waits, {} submissions, {} signals {signals:?}",
            queue.kind,
            count(|h| matches!(h, Held::Wait(..))),
            count(|h| matches!(h, Held::Value(..))),
            count(|h| matches!(h, Held::Run(..))),
            count(|h| matches!(h, Held::Signal(..))),
        ));
    }
    lines
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run. If it may, per host queue the
/// fence value from which the card has run what came before the
/// bottom-of-pipe write that meets it (0: none), which the part behind the
/// wait goes behind.
fn value_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    if wait.met() {
        return Some([0; 2]);
    }
    if crate::host::late() {
        let met = crate::host::late_met(wait);
        if met.is_some() {
            let (addr, _) = wait.place();
            KNOWN_GPU_WAIT_ADDRS.record(addr);
        }
        met
    } else {
        None
    }
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "queues: command queue made");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        held: Default::default(),
        running: AtomicBool::new(false),
        taken: AtomicU64::new(0),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "queues: console command queue made");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
/// The title's release of a queue reference. The last one frees the queue,
/// which may still be in [`WAITING`]; whoever reads a queue through that
/// list holds [`RELEASING`] (a pass of [`release_held`], from its copy of
/// the list to its end) or the list's own lock (the memory value watcher,
/// the stall report). So the last release takes both, in a pass's order,
/// takes the queue off the list and frees it before either is let go: no
/// one finds it there freed. A release that leaves a reference takes
/// neither.
extern "system" fn release(this: This) -> u32 {
    let mut held_releasing = false;
    let count = object::release_boxed_held::<Queue, _>(this, || {
        let one = releasing(Releaser::Queue);
        held_releasing = true;
        let mut waiting = lock(&WAITING);
        waiting.retain(|&q| q != this as usize);
        sync_waiting_mask(&waiting);
        (one, waiting)
    });
    // Hand off any speculative rescan that saw `RELEASING` busy while this
    // queue was being destroyed.
    if held_releasing && RECHECK.load(Ordering::SeqCst) {
        release_held(false, Releaser::Queue);
    }
    count
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _timed = crate::framewaits::call(crate::framewaits::Call::Execute);
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        larp_tracy::title_thread_name("title: submits");
        crate::profile::role(crate::profile::SUBMITS);
        let _zones = crate::submitzones::enter(crate::submitzones::Place::Queue);
        #[cfg(feature = "diagnostics")]
        crate::passes::submitted(
            this as usize,
            if this.is_null() { u32::MAX } else { queue(this).kind },
            lists.iter().flat_map(|&l| crate::list::host_parts(l)),
        );
        if !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order, [0; 2])
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::host_list(l) {
                    Some(h) => format!("{:#x}", std::ptr::from_ref(h) as usize),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        let host_lists: Vec<_> = lists
            .iter()
            .flat_map(|&l| crate::list::host_lists_of(l))
            .collect();
        host.execute(&host_lists);
        crate::list::tables_done(lists);
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false, Releaser::Queue);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "queues: command lists submitted with no host device to run them");
    }
}

/// A present's plane as the title fills it (`frame_submit_thread_main`,
/// 72 bytes each): frame token, the plane's resources, then the part of
/// each that is shown and where on the screen (the title gives the whole
/// of one resource over the whole screen, `crate::planes`) and its colour
/// space.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _source: *const u8,
    _placement: *const u8,
    colour_space: u32,
    _rest: [u32; 7],
}
const _: () = assert!(std::mem::size_of::<Plane>() == 72);

/// Classifies a present plane as HDR from its GDKX `DXGI_COLOR_SPACE_TYPE`
/// (offset `0x28`), falling back to format + `LARP_HDR` when `colour_space == 0`.
fn is_hdr_plane(tex: &crate::resource::HostTexture, cs: u32) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT,
    };
    if matches!(cs, 1 | 12 | 14 | 0x1000_0000..=0x1000_0003) {
        return true;
    }
    if cs == 0 && crate::hdr::hdr_enabled() {
        // SAFETY: live host texture resource.
        let fmt = unsafe { tex.texture.GetDesc().Format };
        return matches!(fmt, DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R16G16B16A16_FLOAT);
    }
    false
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Signal);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Signal);
    crate::framewaits::signalled(fence as usize, value);
    // A queue that waits signals after what it holds.
    if hold(this, || Held::Signal(crate::fence::FenceRef::retain(fence), value)) {
        return S_OK;
    }
    // Behind queued async submissions on `larp-submit` if any are pending.
    let host_queue = (!this.is_null()).then(|| crate::queues::for_kind(queue(this).kind));
    if enqueue_signal(fence, value, host_queue) {
        return S_OK;
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    if crate::host::late_signal_on(host_queue, fence as usize, value) {
        return S_OK;
    }
    if ahead::on() {
        ahead::fence_set(fence as usize, value);
    }
    let _ = this;
    crate::fence::signal(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Wait);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Wait);
    if !this.is_null() {
        let (now, behind) = {
            // Lock order: queue held, then fence waiters (`#6859`).
            let q = queue(this);
            let mut held = lock(&q.held);
            let now = crate::fence::value(fence);
            let behind = !held.is_empty() || q.running.load(Ordering::Acquire);
            if (behind || now < value)
                && let Some(wait) = crate::fence::FenceWait::register(fence, value, behind)
            {
                let guard = WaitingFenceGuard::register(wait.fence.addr());
                held.push_back(Held::Wait(wait, guard));
            }
            (now, !held.is_empty())
        };
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::debug!(kind = queue(this).kind, now, value, "queues: a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::debug!(
                    kind = queue(this).kind,
                    now,
                    value,
                    "queues: a queue waits for a fence not reached yet"
                );
            }
        }
        if behind {
            {
                let mut waiting = lock(&WAITING);
                if !waiting.contains(&(this as usize)) {
                    waiting.push(this as usize);
                    sync_waiting_mask(&waiting);
                }
            }
            // The fence may have got there meanwhile.
            release_held(false, Releaser::Queue);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
    /// The qword at this address of a mapped host buffer the list keeps,
    /// as the list's work left it (a host structure's compacted size).
    Mapped(usize),
    /// Same as [`Written::Mapped`], but produced by `rt::buildq`'s async
    /// compute queue: waits for the `buildq::Pending` (second word, kept
    /// alive by the list holding `Arc<PostBuild>`) before reading the qword.
    MappedAfterRt(usize, usize),
    /// The answer of a title query at this address (`crate::query`), as
    /// the lists that counted it left it.
    Answer(usize),
    /// Into the layer's own memory, not the title's (`crate::query`'s
    /// answers): this value.
    Own(u64),
    /// Into the layer's own memory: the qword there plus the one at this
    /// address of a mapped host buffer the list keeps (a host query's
    /// count).
    Add(usize),
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        // The layer's own words: an aligned qword held while the list that
        // writes it is.
        let own = || {
            // SAFETY: as above.
            unsafe { &*at.cast::<std::sync::atomic::AtomicU64>() }
        };
        match self {
            Written::Own(v) => {
                own().store(v, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            Written::Add(from) => {
                // SAFETY: a qword of a mapping the list keeps.
                let n = unsafe { std::ptr::read_volatile(from as *const u64) };
                own().fetch_add(n, std::sync::atomic::Ordering::Relaxed);
                return;
            }
            _ => {}
        }
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
            // SAFETY: a mapped buffer the list keeps until its reset.
            Written::Mapped(from) => unsafe { std::ptr::read_volatile(from as *const u64) },
            // SAFETY: `pending` is `Arc::as_ptr(&post.pending)` kept alive by the
            // list holding `Arc<PostBuild>` until after `Late::Write` completes.
            Written::MappedAfterRt(from, pending) => unsafe {
                crate::rt::buildq::wait_pending(&*(pending as *const crate::rt::buildq::Pending));
                std::ptr::read_volatile(from as *const u64)
            },
            Written::Answer(from) => crate::query::landed(from),
            Written::Own(_) | Written::Add(_) => return,
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
        // Into a live piece's system copy: the piece does not see it
        // (counted).
        #[cfg(feature = "diagnostics")]
        crate::pieces::ours(at as usize, bytes, crate::pieces::Ours::BottomOfPipe);
        // Into the heap fed in the card's memory: likewise.
        crate::heapfeed::layer_wrote(at as usize, bytes);
    }
}

fn system_timestamp() -> u64 {
    let mut count = 0;
    // SAFETY: a valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
    count as u64
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// What runs after each present, on the presenting thread, once the host's
/// Present has returned (`larp-hle` gameinput: the time from a change of
/// pad state to the presents after it).
static ON_PRESENT: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

/// Sets what runs after each present.
pub fn on_present(hook: fn()) {
    let _ = ON_PRESENT.set(hook);
}

/// Frames presented so far ([`FRAMES`]).
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the planes' first resources in our window, the later planes laid
/// over the first (`crate::planes`).
///
/// shortcut: every plane whole over the whole window, whatever part and
/// placement its parameters give; the sources expected in the common
/// state.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    larp_tracy::title_thread_name("title: presents");
    crate::profile::role(crate::profile::PRESENTS);
    let _zones = crate::submitzones::enter(crate::submitzones::Place::Present);
    let _timed = crate::framewaits::call(crate::framewaits::Call::Present);
    #[cfg(feature = "diagnostics")]
    crate::copystat::present_begins();
    #[cfg(feature = "diagnostics")]
    crate::passrec::present_begins();
    // The present is sent ahead too: what waits for a value a flight will
    // write runs behind that flight, and nothing is settled here; what a
    // queue holds runs in its own order before anything is forced. Both the
    // normal pass and the forced pass execute under one `RELEASING` guard.
    //
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence or memory value: a wait is not kept across frames.
    //
    // On the console the queue that stands at a wait stays there, and the
    // present, posted behind it on the same queue, waits with it. The one
    // wait the title leaves to time is its CPU gate:
    // the frame's
    // graphics lists wait on the GPU for the gate word, which a write-back
    // job stores, and nothing on the title's CPU waits for that job before
    // the present of the same frame is posted. So only time orders the
    // gate's store before the present; on the console the present simply
    // runs once the queue has passed the gate. Serving that faithfully
    // means a present held in the queue behind the wait and made by another
    // thread once the queue reaches it. The layer instead runs, at the
    // present, everything a queue still holds, the wait passed unmet. A
    // run's log shows when it happens: "a wait for a memory value was not
    // met at a present" (each wait passed so, the first 16) and "a queue
    // still held a submission at a present" (once).
    // Async PresentX fast path (Wall 12): when no queue holds a pending wait
    // (`!WAITING_NONEMPTY`) and we are not capturing/diagnosing/using FG proxies,
    // enqueue `SubmitJob::Present` directly onto `larp-submit` in strict FIFO
    // order behind Frame N's last `SubmitJob::Run` and ahead of Frame N's
    // `Signal(present_fence)` — ZERO `drain_submit_lane()` stall on the title's
    // submit thread!
    // Wave B.2 (Wall V2-12): check ONLY graphics-queue holds so compute-queue
    // `Held::Wait` never defeats `can_async_present` on the presenting graphics queue.
    let has_held = waiting_graphics();
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    let can_async_present = !has_held
        && !cfg!(feature = "diagnostics")
        && async_submit_enabled()
        && !crate::capture::wanted(frame)
        && !crate::capture::listed(frame)
        && !crate::slfg::live()
        && !crate::xefg::presents()
        && crate::dlssfg::generated_each() == 0;
    if !can_async_present {
        release_held_at_present(this, crate::host::late());
    }
    if cfg!(feature = "diagnostics") && frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        tracing::debug!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "present: draws and dispatches since the last line, and those run on the host"
        );
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::debug!(hits, misses, "shaders: from the cache and translated so far");
        }
        let direct_merges = COALESCE_DIRECT_MERGES.swap(0, Ordering::Relaxed);
        let cross_signal_merges = COALESCE_CROSS_SIGNAL_MERGES.swap(0, Ordering::Relaxed);
        if direct_merges > 0 || cross_signal_merges > 0 {
            tracing::debug!(
                frame,
                direct_merges,
                cross_signal_merges,
                "queues: submit coalescing merges since the last line"
            );
        }
    }
    crate::capture::frame_drew(frame, crate::draw::drawn());
    #[cfg(feature = "diagnostics")]
    if crate::capture::listed(frame) {
        crate::capture::dump_targets(frame);
    }
    if planes > 0
        && !plane_parameters.is_null()
        && let Some(host) = crate::host::host()
    {
        // Collect all valid present planes with their title resource pointer and GDKX color space.
        let mut resolved: Vec<(This, std::sync::Arc<crate::resource::HostTexture>, u32)> =
            Vec::with_capacity(planes as usize);
        for i in 0..planes as usize {
            // SAFETY: the title passes `planes` plane descriptions; each lists `count` resources.
            let plane = unsafe { &*plane_parameters.add(i) };
            if plane.count > 0 && !plane.resources.is_null() {
                // SAFETY: checked non-null and count > 0.
                let res = unsafe { *plane.resources };
                if let Some((tex, _)) = crate::resource::host_side(res) {
                    resolved.push((res, tex, plane.colour_space));
                }
            }
        }
        if let Some((scene_res, scene, over)) = match resolved.len() {
            0 => None,
            1 => {
                let (r0, t0, _) = resolved.remove(0);
                Some((r0, t0, Vec::new()))
            }
            2 => {
                let (r1, t1, cs1) = resolved.pop().unwrap();
                let (r0, t0, cs0) = resolved.pop().unwrap();
                let h0 = is_hdr_plane(&t0, cs0);
                let h1 = is_hdr_plane(&t1, cs1);
                match (h0, h1) {
                    // SDR scene + SDR UI
                    (false, false) => Some((r0, t0, vec![(t1, false)])),
                    // GDKX HDR + SDR UI ordering: plane[0] = SDR UI, plane[1] = HDR scene -> SWAP!
                    (false, true) => {
                        static SWAPPED_ONCE: AtomicBool = AtomicBool::new(false);
                        if !SWAPPED_ONCE.swap(true, Ordering::Relaxed) {
                            tracing::info!(
                                cs0,
                                cs1,
                                "present: GDKX HDR + SDR UI plane order detected (swapping plane[1] scene under plane[0] UI)"
                            );
                        }
                        Some((r1, t1, vec![(t0, false)]))
                    }
                    // GDKX HDR + GameDVR SDR tone-mapped duplicate: drop plane[1]!
                    (true, false) => {
                        static DROPPED_ONCE: AtomicBool = AtomicBool::new(false);
                        if !DROPPED_ONCE.swap(true, Ordering::Relaxed) {
                            tracing::info!(
                                cs0,
                                cs1,
                                "present: GDKX HDR + GameDVR SDR duplicate plane detected (dropping SDR plane[1])"
                            );
                        }
                        Some((r0, t0, Vec::new()))
                    }
                    // HDR scene + HDR UI
                    (true, true) => Some((r0, t0, vec![(t1, true)])),
                }
            }
            _ => {
                let mut iter = resolved.into_iter();
                let (r0, t0, _) = iter.next().unwrap();
                let over = iter
                    .map(|(_, t, cs)| {
                        let is_hdr = is_hdr_plane(&t, cs);
                        (t, is_hdr)
                    })
                    .collect();
                Some((r0, t0, over))
            }
        } {
            #[cfg(feature = "diagnostics")]
            if crate::capture::listed(frame) {
                tracing::debug!(
                    frame,
                    resource = ?scene_res,
                    layouts = ?scene.layouts(),
                    "present: a captured frame's picture"
                );
            }
            if can_async_present && enqueue_present(scene.clone(), over.clone(), frame) {
                return S_OK;
            }
            let reflex = crate::reflex::presentation();
            if ahead::on() {
                ahead::present_number(reflex.id());
            }
            let shown = host.present(&scene, &over, frame, reflex);
            #[cfg(feature = "diagnostics")]
            blinks(frame, scene_res, shown);
            #[cfg(not(feature = "diagnostics"))]
            let _ = (scene_res, shown);
        }
    }
    // Diagnostics: the pass recorder's frame, triggers and saves.
    #[cfg(feature = "diagnostics")]
    crate::passrec::presented(frame);
    if let Some(hook) = ON_PRESENT.get() {
        hook();
    }
    // The profiler's frame: from present to present.
    larp_tracy::frame_mark();
    S_OK
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(feature = "diagnostics")]
fn blinks(frame: u64, resource: This, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::debug!(
            frame,
            resource = ?resource,
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "present: a black frame after a frame that was not"
        );
        for d in draws {
            tracing::trace!("present: black frame {frame}, draw: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::debug!(frame, levels = ?crate::capture::recent_levels(), "present: levels six frames after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// `ID3D12CommandQueue::SuspendX(flags)` (older slot 21 / Scarlett slot 23 `0xb8`):
/// flushes held submissions and settles in-flight GPU work cleanly on suspend/shutdown.
extern "system" fn suspend_x(_this: This, flags: u32) -> HRESULT {
    static IN_SUSPEND: AtomicBool = AtomicBool::new(false);
    tracing::debug!(flags, "queues: SuspendX");
    if !IN_SUSPEND.swap(true, Ordering::AcqRel) {
        release_held(true, Releaser::Queue);
        crate::host::settle_now(crate::host::WHY_SYNC);
        IN_SUSPEND.store(false, Ordering::Release);
    }
    S_OK
}

/// `ID3D12CommandQueue::ResumeX()` (older slot 22 / Scarlett slot 24 `0xc0`).
extern "system" fn resume_x(_this: This) -> HRESULT {
    tracing::debug!("queues: ResumeX");
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 16] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (21, suspend_x as *const ()),            // 0xa8 (0xb8 on Scarlett)
    (22, resume_x as *const ()),             // 0xb0 (0xc0 on Scarlett)
    (26, desc as *const ()),                 // 0xd0
    // 29 (0xe8) `CopyPageMappingsBatchX`: the title's streaming pager calls
    // it, and it does not run (`crate::pager`); a call is said by the
    // slot's report.
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// The table has the newer queues' length, 38 methods (to 0x128): a call of
/// one we do not have is answered and said, not a jump past the table.
const fn queue_table(newer: bool) -> [*const (); 38] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 38>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<38> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<38> = Table(queue_table(true));

#[cfg(test)]
mod coalesce_tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct MockList {
        id: usize,
        gpu_to_cpu: bool,
        cpu_steps: bool,
    }

    impl SignalFence for usize {
        fn fence_addr(&self) -> usize {
            *self
        }
    }

    type MockJob = CoalesceJob<MockList, usize>;

    fn run_job(lists: Vec<MockList>, queue: usize, after: [u64; 2]) -> MockJob {
        let order = (0..lists.len()).collect();
        CoalesceJob::Run {
            lists,
            order,
            queue,
            after,
        }
    }

    fn sig_job(fence: usize, value: u64, queue: Option<usize>) -> MockJob {
        CoalesceJob::Signal { fence, value, queue }
    }

    fn list(id: usize, gpu_to_cpu: bool, cpu_steps: bool) -> MockList {
        MockList {
            id,
            gpu_to_cpu,
            cpu_steps,
        }
    }

    fn has_g2c(ls: &[MockList]) -> bool {
        ls.iter().any(|l| l.gpu_to_cpu)
    }

    fn has_cpu(ls: &[MockList]) -> bool {
        ls.iter().any(|l| l.cpu_steps)
    }

    #[test]
    fn guard1_blocks_gpu_to_cpu_followed_by_cpu_steps_direct_and_cross_signal() {
        // Direct Run+Run blocked when A writes GPU->CPU and B has CPU steps.
        let mut jobs = VecDeque::from([run_job(vec![list(2, false, true)], crate::queues::GRAPHICS, [0; 2])]);
        let mut lists = vec![list(1, true, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_direct, 0);
        assert_eq!(res.merged_cross, 0);
        assert_eq!(lists.len(), 1);
        assert_eq!(jobs.len(), 1);

        // Cross-signal Run+Signal+Run blocked identically, leaving Signal unpopped.
        let mut jobs = VecDeque::from([
            sig_job(0x100, 1, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(2, false, true)], crate::queues::GRAPHICS, [0; 2]),
        ]);
        let mut lists = vec![list(1, true, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_cross, 0);
        assert!(res.deferred_signals.is_empty());
        assert_eq!(jobs.len(), 2);

        // Transitive accumulation: A (clean) merges B (gpu->cpu), then stops before C (cpu_steps).
        let mut jobs = VecDeque::from([
            run_job(vec![list(2, true, false)], crate::queues::GRAPHICS, [0; 2]),
            sig_job(0x100, 2, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(3, false, true)], crate::queues::GRAPHICS, [0; 2]),
        ]);
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_direct, 1);
        assert_eq!(res.merged_cross, 0);
        assert_eq!(lists.len(), 2);
        assert_eq!(jobs.len(), 2);

        // Safe: A (gpu->cpu) + Signal + B (no cpu steps) DOES coalesce.
        let mut jobs = VecDeque::from([
            sig_job(0x100, 3, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [0; 2]),
        ]);
        let mut lists = vec![list(1, true, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_cross, 1);
        assert_eq!(res.deferred_signals, vec![(0x100, 3)]);
        assert_eq!(lists.len(), 2);
        assert!(jobs.is_empty());
    }

    #[test]
    fn guard2_blocks_present_fence_without_popping_preceding_signals() {
        const PRESENT_FENCE: usize = 0x9000;
        let mut jobs = VecDeque::from([
            sig_job(0x1000, 1, Some(crate::queues::GRAPHICS)),
            sig_job(PRESENT_FENCE, 2, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [0; 2]),
        ]);
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |addr| addr == PRESENT_FENCE,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_cross, 0);
        assert!(res.deferred_signals.is_empty());
        // Lookahead must NOT pop the earlier safe signal when the later present fence blocks.
        assert_eq!(jobs.len(), 3);
    }

    #[test]
    fn guard3_blocks_waiters_waiting_fences_and_opposite_queue_after_growth() {
        const WAITED_FENCE: usize = 0xA000;
        const QUEUE_WAITED_FENCE: usize = 0xB000;

        // CPU waiter blocks coalescing.
        let mut jobs = VecDeque::from([
            sig_job(WAITED_FENCE, 5, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [0; 2]),
        ]);
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |addr| addr == WAITED_FENCE,
            |_| false,
        );
        assert_eq!(res.merged_cross, 0);
        assert_eq!(jobs.len(), 2);

        // Live `WaitingFenceGuard` blocks via `waiting_has_fence`, then allows after drop.
        {
            let _guard = WaitingFenceGuard::register(QUEUE_WAITED_FENCE);
            assert!(waiting_has_fence(QUEUE_WAITED_FENCE));
            let mut jobs = VecDeque::from([
                sig_job(QUEUE_WAITED_FENCE, 6, Some(crate::queues::GRAPHICS)),
                run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [0; 2]),
            ]);
            let mut lists = vec![list(1, false, false)];
            let mut order = vec![0];
            let mut after = [0; 2];
            let res = coalesce_run(
                &mut jobs,
                &mut lists,
                &mut order,
                crate::queues::GRAPHICS,
                &mut after,
                true,
                has_g2c,
                has_cpu,
                |_| false,
                |_| false,
                waiting_has_fence,
            );
            assert_eq!(res.merged_cross, 0);
            assert_eq!(jobs.len(), 2);
        }
        assert!(!waiting_has_fence(QUEUE_WAITED_FENCE));

        // Opposite-queue `after[COMPUTE]` growth blocks merge on GRAPHICS.
        let mut jobs = VecDeque::from([
            sig_job(0x2000, 7, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [9, 11]),
        ]);
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [5, 10];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_cross, 0);
        assert_eq!(jobs.len(), 2);
        assert_eq!(after, [5, 10]);

        // Same-queue `after[GRAPHICS]` growth with opposite-queue <= current IS allowed.
        let mut jobs = VecDeque::from([
            sig_job(0x2000, 7, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [9, 10]),
        ]);
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [5, 10];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_cross, 1);
        assert_eq!(after, [9, 10]);
        assert!(jobs.is_empty());
    }

    #[test]
    fn guard4_enforces_provenance_fifo_caps_trailing_signals_and_inflight_accounting() {
        // Wrong queue provenance (COMPUTE or None) blocks GRAPHICS coalescing.
        for bad_q in [Some(crate::queues::COMPUTE), None] {
            let mut jobs = VecDeque::from([
                sig_job(0x3000, 1, bad_q),
                run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [0; 2]),
            ]);
            let mut lists = vec![list(1, false, false)];
            let mut order = vec![0];
            let mut after = [0; 2];
            let res = coalesce_run(
                &mut jobs,
                &mut lists,
                &mut order,
                crate::queues::GRAPHICS,
                &mut after,
                true,
                has_g2c,
                has_cpu,
                |_| false,
                |_| false,
                |_| false,
            );
            assert_eq!(res.merged_cross, 0);
            assert_eq!(jobs.len(), 2);
        }

        // Exact FIFO signal order, trailing signal NOT popped, exact inflight count.
        let mut jobs = VecDeque::from([
            sig_job(0x10, 1, Some(crate::queues::GRAPHICS)),
            sig_job(0x20, 2, Some(crate::queues::GRAPHICS)),
            run_job(
                vec![list(2, false, false), list(3, false, false)],
                crate::queues::GRAPHICS,
                [0; 2],
            ),
            sig_job(0x10, 3, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(4, false, false)], crate::queues::GRAPHICS, [0; 2]),
            sig_job(0x30, 4, Some(crate::queues::GRAPHICS)), // trailing signal with no Run behind it
        ]);
        let initial_inflight = 1 + jobs.len(); // 1 popped Run(A) + 6 queued jobs = 7
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_direct, 0);
        assert_eq!(res.merged_cross, 2);
        assert_eq!(res.deferred_signals, vec![(0x10, 1), (0x20, 2), (0x10, 3)]);
        assert_eq!(lists.iter().map(|l| l.id).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
        assert_eq!(order, vec![0, 1, 2, 3]);
        assert_eq!(jobs.len(), 1); // trailing Signal(0x30, 4) preserved in queue
        let total_runs = 1 + res.merged_direct + res.merged_cross;
        let inflight_decrement = total_runs + res.deferred_signals.len();
        assert_eq!(inflight_decrement + jobs.len(), initial_inflight);

        // Max deferred signal cap (8): 8 signals + Run merges; 9 signals + Run stops.
        let mut jobs = VecDeque::new();
        for v in 1..=SUBMIT_COALESCE_MAX_SIGNALS as u64 {
            jobs.push_back(sig_job(0x40, v, Some(crate::queues::GRAPHICS)));
        }
        jobs.push_back(run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [0; 2]));
        jobs.push_back(sig_job(0x40, 99, Some(crate::queues::GRAPHICS)));
        jobs.push_back(run_job(vec![list(3, false, false)], crate::queues::GRAPHICS, [0; 2]));
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.deferred_signals.len(), SUBMIT_COALESCE_MAX_SIGNALS);
        assert_eq!(res.merged_cross, 1);
        assert_eq!(jobs.len(), 2); // 9th signal + Run(3) untouched

        // Max list cap (128): 100 + 28 merges, next + 1 stops.
        let mut jobs = VecDeque::from([
            run_job(
                (0..28).map(|i| list(100 + i, false, false)).collect(),
                crate::queues::GRAPHICS,
                [0; 2],
            ),
            run_job(vec![list(200, false, false)], crate::queues::GRAPHICS, [0; 2]),
        ]);
        let mut lists: Vec<_> = (0..100).map(|i| list(i, false, false)).collect();
        let mut order: Vec<_> = (0..100).collect();
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            true,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_direct, 1);
        assert_eq!(lists.len(), SUBMIT_COALESCE_MAX_LISTS);
        assert_eq!(jobs.len(), 1);

        // `coalesce_across_signals = false` allows direct Run+Run but stops at Signal.
        let mut jobs = VecDeque::from([
            run_job(vec![list(2, false, false)], crate::queues::GRAPHICS, [0; 2]),
            sig_job(0x50, 1, Some(crate::queues::GRAPHICS)),
            run_job(vec![list(3, false, false)], crate::queues::GRAPHICS, [0; 2]),
        ]);
        let mut lists = vec![list(1, false, false)];
        let mut order = vec![0];
        let mut after = [0; 2];
        let res = coalesce_run(
            &mut jobs,
            &mut lists,
            &mut order,
            crate::queues::GRAPHICS,
            &mut after,
            false,
            has_g2c,
            has_cpu,
            |_| false,
            |_| false,
            |_| false,
        );
        assert_eq!(res.merged_direct, 1);
        assert_eq!(res.merged_cross, 0);
        assert!(res.deferred_signals.is_empty());
        assert_eq!(jobs.len(), 2);
    }

    #[test]
    fn waiting_fence_table_handles_duplicates_and_overflow() {
        let table: WaitingFenceTable<2> = WaitingFenceTable::new();
        assert!(!table.contains(0));
        assert!(!table.contains(0x1111));

        let (s1, a1) = table.register(0x1111);
        let (s2, a2) = table.register(0x1111);
        assert!(table.contains(0x1111));
        assert!(!table.contains(0x2222));

        // Third entry overflows slot capacity -> conservative `true`.
        let (s3, a3) = table.register(0x2222);
        assert!(s3.is_none());
        assert!(table.contains(0x2222));
        assert!(table.contains(0x3333));

        table.unregister(s3, a3);
        assert!(!table.contains(0x3333));
        assert!(table.contains(0x1111));

        // Dropping one duplicate still keeps 0x1111 registered until the second drops.
        table.unregister(s1, a1);
        assert!(table.contains(0x1111));
        table.unregister(s2, a2);
        assert!(!table.contains(0x1111));
        assert_eq!(table.count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn value_watch_cpu_spin_env_parsing_and_clamping() {
        assert_eq!(parse_value_watch_cpu_spin_us(None), VALUE_WATCH_CPU_SPIN_DEFAULT_US);
        assert_eq!(parse_value_watch_cpu_spin_us(Some("")), VALUE_WATCH_CPU_SPIN_DEFAULT_US);
        assert_eq!(parse_value_watch_cpu_spin_us(Some("not-a-number")), VALUE_WATCH_CPU_SPIN_DEFAULT_US);
        assert_eq!(parse_value_watch_cpu_spin_us(Some("-5")), VALUE_WATCH_CPU_SPIN_DEFAULT_US);
        assert_eq!(parse_value_watch_cpu_spin_us(Some("0")), 0);
        assert_eq!(parse_value_watch_cpu_spin_us(Some(" 150 ")), 150);
        assert_eq!(parse_value_watch_cpu_spin_us(Some("1000")), 1000);
        assert_eq!(parse_value_watch_cpu_spin_us(Some("5000")), VALUE_WATCH_CPU_SPIN_MAX_US);
    }

    #[test]
    fn adaptive_spin_budget_protects_gpu_waits_and_extends_cpu_gates() {
        // GPU-written waits stay capped at 25 us regardless of CPU spin setting.
        assert_eq!(select_value_watch_spin_us(false, 0), VALUE_WATCH_GPU_SPIN_US);
        assert_eq!(select_value_watch_spin_us(false, 200), VALUE_WATCH_GPU_SPIN_US);
        assert_eq!(select_value_watch_spin_us(false, 1000), VALUE_WATCH_GPU_SPIN_US);

        // CPU-written gates revert to 25 us at =0, otherwise extend up to cpu_spin_us.
        assert_eq!(select_value_watch_spin_us(true, 0), VALUE_WATCH_GPU_SPIN_US);
        assert_eq!(select_value_watch_spin_us(true, 10), VALUE_WATCH_GPU_SPIN_US);
        assert_eq!(select_value_watch_spin_us(true, 25), VALUE_WATCH_GPU_SPIN_US);
        assert_eq!(select_value_watch_spin_us(true, 200), 200);
        assert_eq!(select_value_watch_spin_us(true, 1000), 1000);
    }

    #[test]
    fn known_gpu_wait_addrs_deduplicates_and_wraps() {
        let ring: KnownGpuWaitAddrs<2> = KnownGpuWaitAddrs::new();
        assert!(!ring.contains(0));
        ring.record(0);
        assert!(!ring.contains(0));

        ring.record(0x1000);
        ring.record(0x1000); // duplicate does not consume second slot
        assert!(ring.contains(0x1000));
        assert!(!ring.contains(0x2000));

        ring.record(0x2000);
        assert!(ring.contains(0x1000));
        assert!(ring.contains(0x2000));

        // Third unique address evicts the oldest slot cleanly.
        ring.record(0x3000);
        assert!(!ring.contains(0x1000));
        assert!(ring.contains(0x2000));
        assert!(ring.contains(0x3000));
    }

    #[test]
    fn value_wait_guard_tracks_active_waiters() {
        let base = ACTIVE_VALUE_WAITS.load(Ordering::Acquire);
        {
            let _g1 = ValueWaitGuard::register();
            assert!(has_value_waiters());
            assert_eq!(ACTIVE_VALUE_WAITS.load(Ordering::Acquire), base + 1);
            {
                let _g2 = ValueWaitGuard::register();
                assert_eq!(ACTIVE_VALUE_WAITS.load(Ordering::Acquire), base + 2);
            }
            assert_eq!(ACTIVE_VALUE_WAITS.load(Ordering::Acquire), base + 1);
        }
        assert_eq!(ACTIVE_VALUE_WAITS.load(Ordering::Acquire), base);
    }

    #[test]
    fn drain_force_queue_up_to_scopes_escape_and_flag_parses() {
        let q = 0x1000usize;
        assert!(DrainForce::QueueUpTo(q, 3).forces(q, 2));
        assert!(!DrainForce::QueueUpTo(q, 3).forces(q, 3));
        assert!(!DrainForce::QueueUpTo(q, 3).forces(0x2000, 0));
        assert!(DrainForce::All.forces(0x2000, 99));
        assert!(!DrainForce::None.forces(q, 0));
        assert_eq!(DrainForce::None.label(), "none");
        assert_eq!(DrainForce::QueueUpTo(q, 3).label(), "present");
        assert_eq!(DrainForce::All.label(), "suspend_all");
    }

    #[test]
    fn unmet_value_wait_cause_classifies_all_states() {
        assert_eq!(unmet_value_wait_cause(true, true, true), "in_flight_gpu_write");
        assert_eq!(unmet_value_wait_cause(true, false, false), "in_flight_gpu_write");
        assert_eq!(unmet_value_wait_cause(false, true, true), "submit_lane_pending");
        assert_eq!(unmet_value_wait_cause(false, true, false), "submit_lane_pending");
        assert_eq!(unmet_value_wait_cause(false, false, true), "known_gpu_addr_no_flight");
        assert_eq!(unmet_value_wait_cause(false, false, false), "cpu_or_unseen_gpu_signal");
    }

    #[test]
    fn async_submit_auto_disables_on_ultra_low_vram_or_low_core_cpus_with_overrides() {
        // Never enabled when `!late()`.
        assert!(!async_submit_enabled_for(false, false, 16, None));
        assert!(!async_submit_enabled_for(false, false, 16, Some("1")));

        // Auto-disabled on ultra_low_vram (<=4.5 GiB, e.g. GTX 970M 3 GB) or <=8 logical threads.
        assert!(!async_submit_enabled_for(true, true, 8, None));
        assert!(!async_submit_enabled_for(true, true, 16, None));
        assert!(!async_submit_enabled_for(true, false, 8, None));
        assert!(!async_submit_enabled_for(true, false, 4, None));

        // Auto-enabled on >=12-thread / >=8 GB desktop & gaming laptop rigs (6C/12T+).
        assert!(async_submit_enabled_for(true, false, 12, None));
        assert!(async_submit_enabled_for(true, false, 16, None));
        assert!(async_submit_enabled_for(true, false, 16, Some("")));
        assert!(async_submit_enabled_for(true, false, 16, Some("garbage")));

        // Explicit LARP_ASYNC_SUBMIT=1|0 overrides auto policy in both directions.
        assert!(async_submit_enabled_for(true, true, 8, Some("1")));
        assert!(async_submit_enabled_for(true, true, 8, Some(" true ")));
        assert!(!async_submit_enabled_for(true, false, 16, Some("0")));
        assert!(!async_submit_enabled_for(true, false, 16, Some("OFF")));
    }

    #[test]
    fn value_wait_drain_and_overtake_prevention_helpers() {
        // Submit-lane drain triggers once per dispatch cycle when late, not forced, and lane is busy.
        assert!(should_drain_submit_lane_for_value_wait(false, true, false, true));
        assert!(!should_drain_submit_lane_for_value_wait(false, true, true, true));
        assert!(!should_drain_submit_lane_for_value_wait(false, true, false, false));
        assert!(!should_drain_submit_lane_for_value_wait(true, true, false, true));
        assert!(!should_drain_submit_lane_for_value_wait(false, false, false, true));

        // Held-queue inner loop yields after dispatching a Run when another queue holds a ValueWait.
        assert!(should_yield_held_queue_after_run(false, true, 2));
        assert!(!should_yield_held_queue_after_run(false, true, 1));
        assert!(!should_yield_held_queue_after_run(false, false, 2));
        assert!(!should_yield_held_queue_after_run(true, true, 2));

        // Coalescing stops while any queue holds a ValueWait so Pass 1 + Pass 3 never merge over Pass 2.
        assert!(should_coalesce_submit_runs(true, false));
        assert!(!should_coalesce_submit_runs(true, true));
        assert!(!should_coalesce_submit_runs(false, false));

        // Releaser::Queue takes RELEASING synchronously when value waits are active,
        // while Helper/Watcher stay speculative and Fence/Present stay synchronous.
        assert!(should_take_releasing_sync(true, false, Releaser::Queue, true));
        assert!(!should_take_releasing_sync(true, false, Releaser::Queue, false));
        assert!(!should_take_releasing_sync(true, false, Releaser::Helper, true));
        assert!(!should_take_releasing_sync(true, false, Releaser::Watcher, true));
        assert!(should_take_releasing_sync(true, false, Releaser::Fence, false));
        assert!(should_take_releasing_sync(true, false, Releaser::Present, false));
        assert!(should_take_releasing_sync(false, false, Releaser::Helper, false));
        assert!(should_take_releasing_sync(true, true, Releaser::Helper, false));

        // Simulate DIRECT Pass 1 (WriteValue -> flight mark 42) -> COMPUTE Pass 2 (Held::Value)
        // -> DIRECT Pass 3: draining the pending submit lane resolves Pass 2 to GPU after=[42, 0]
        // and submits Pass 2 strictly ahead of Pass 3 (preventing id=1334 UA != UNDEFINED/SRV).
        let mut lane: VecDeque<(&str, Option<(u64, u64)>)> = VecDeque::new();
        let mut published_marks: Vec<(u64, u64)> = Vec::new();
        let mut submitted_order: Vec<(&str, [u64; 2])> = Vec::new();
        let mut compute_held: VecDeque<(Option<u64>, &str, [u64; 2])> = VecDeque::new();

        // 1. DIRECT Pass 1 queued on SubmitLane (not yet published to LINE).
        lane.push_back(("direct_pass1", Some((0xA000, 42))));
        // 2. COMPUTE Pass 2 waits on 0xA000.
        compute_held.push_back((Some(0xA000), "compute_pass2", [0; 2]));

        // 3. Before DIRECT Pass 3 submits, drain_held checks COMPUTE Pass 2:
        //    initially unmet because Pass 1 is still in `lane`.
        let mut drained = false;
        loop {
            let Some(&(need_addr, name, mut after)) = compute_held.front() else {
                break;
            };
            let met = need_addr.and_then(|addr| {
                published_marks
                    .iter()
                    .find(|&&(a, _)| a == addr)
                    .map(|&(_, mark)| [mark, 0])
            });
            if met.is_none()
                && should_drain_submit_lane_for_value_wait(false, true, drained, !lane.is_empty())
            {
                drained = true;
                while let Some((job, write_mark)) = lane.pop_front() {
                    submitted_order.push((job, [0; 2]));
                    if let Some(wm) = write_mark {
                        published_marks.push(wm);
                    }
                }
                continue;
            }
            if let Some(a) = met {
                compute_held.pop_front();
                after[0] = after[0].max(a[0]);
                after[1] = after[1].max(a[1]);
                lane.push_back((name, None));
                submitted_order.push((name, after));
                lane.pop_front();
            } else {
                break;
            }
        }
        // 4. DIRECT Pass 3 submits after COMPUTE Pass 2.
        submitted_order.push(("direct_pass3", [0; 2]));

        assert!(compute_held.is_empty());
        assert_eq!(
            submitted_order,
            vec![
                ("direct_pass1", [0, 0]),
                ("compute_pass2", [42, 0]),
                ("direct_pass3", [0, 0]),
            ]
        );
    }

    #[test]
    fn causal_clock_elides_transitive_waits_and_isolates_snapshots() {
        use super::{
            CAUSAL_CMP, CAUSAL_COPY, CAUSAL_GFX, CAUSAL_STREAM, CAUSAL_UPLOAD,
            CausalElideReason, CausalWaitPlan, QueueCausalClock,
        };
        let clock = QueueCausalClock::new();

        // Zero and self waits elide when not in debug mode.
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_CMP, 0, 0, false),
            CausalWaitPlan::Elided(CausalElideReason::ZeroOrSelf)
        );
        assert_eq!(
            clock.plan_wait(CAUSAL_CMP, CAUSAL_CMP, 5, 0, false),
            CausalWaitPlan::Elided(CausalElideReason::ZeroOrSelf)
        );
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_CMP, 0, 0, true),
            CausalWaitPlan::Wait
        );

        // CMP signals 10 (no GFX dep).
        clock.record_signal(CAUSAL_CMP, 10);
        // GFX signals 20; CMP waits on GFX 20 and signals 11.
        clock.record_signal(CAUSAL_GFX, 20);
        clock.record_wait(CAUSAL_CMP, CAUSAL_GFX, 20);
        clock.record_signal(CAUSAL_CMP, 11);

        // COPY waits on CMP 10 (NOT 11!) and signals 5.
        assert_eq!(clock.plan_wait(CAUSAL_COPY, CAUSAL_CMP, 10, 0, false), CausalWaitPlan::Wait);
        clock.record_wait(CAUSAL_COPY, CAUSAL_CMP, 10);
        clock.record_signal(CAUSAL_COPY, 5);

        // STREAM waits on COPY 5 -> inherits CMP 10 transitively, NOT GFX 20 (snapshot isolation)!
        clock.record_wait(CAUSAL_STREAM, CAUSAL_COPY, 5);
        assert_eq!(
            clock.plan_wait(CAUSAL_STREAM, CAUSAL_CMP, 10, 0, false),
            CausalWaitPlan::Elided(CausalElideReason::Transitive)
        );
        assert_eq!(
            clock.plan_wait(CAUSAL_STREAM, CAUSAL_CMP, 11, 0, false),
            CausalWaitPlan::Wait
        );
        assert_eq!(
            clock.plan_wait(CAUSAL_STREAM, CAUSAL_GFX, 20, 0, false),
            CausalWaitPlan::Wait
        );

        // UPLOAD shares physical queue waits via record_wait_pair and observes CMP 10 transitively.
        clock.record_wait_pair(CAUSAL_STREAM, CAUSAL_UPLOAD, CAUSAL_COPY, 5);
        assert_eq!(
            clock.plan_wait(CAUSAL_UPLOAD, CAUSAL_CMP, 10, 0, false),
            CausalWaitPlan::Elided(CausalElideReason::Transitive)
        );
        // Duplicate wait on direct COPY 5 elides as KnownOrDuplicate.
        assert_eq!(
            clock.plan_wait(CAUSAL_UPLOAD, CAUSAL_COPY, 5, 0, false),
            CausalWaitPlan::Elided(CausalElideReason::KnownOrDuplicate)
        );
        // Completed value advances direct_waited and merges snapshot <= completed.
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_COPY, 5, 5, false),
            CausalWaitPlan::Elided(CausalElideReason::Completed)
        );
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_CMP, 10, 0, false),
            CausalWaitPlan::Elided(CausalElideReason::Transitive)
        );
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_CMP, 11, 0, false),
            CausalWaitPlan::Wait
        );
        assert_eq!(clock.take_elided_waits(), [2, 1, 3, 1]);
    }

    #[test]
    fn causal_clock_rejects_u64_max_and_disables_permanently_on_decrease() {
        use super::{CAUSAL_CMP, CAUSAL_COPY, CAUSAL_GFX, CausalElideReason, CausalWaitPlan, QueueCausalClock};
        let clock = QueueCausalClock::new();

        // u64::MAX (device-removed sentinel) must NEVER elide or trip monotonicity.
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_COPY, 7, u64::MAX, false),
            CausalWaitPlan::Wait
        );
        assert!(!clock.ever_fell());
        clock.record_completed(CAUSAL_GFX, CAUSAL_COPY, u64::MAX, 7);
        assert!(!clock.ever_fell());
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_COPY, 7, 0, false),
            CausalWaitPlan::Wait
        );
        // Valid completed value still works after u64::MAX was rejected.
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_COPY, 7, 8, false),
            CausalWaitPlan::Elided(CausalElideReason::Completed)
        );

        // Non-monotonic completed value (8 -> 7) permanently disables all elision.
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_COPY, 9, 7, false),
            CausalWaitPlan::Wait
        );
        assert!(clock.ever_fell());
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_COPY, 1, 100, false),
            CausalWaitPlan::Wait
        );
        assert_eq!(
            clock.plan_wait(CAUSAL_GFX, CAUSAL_GFX, 1, 0, false),
            CausalWaitPlan::Wait
        );

        // Non-monotonic signal also permanently disables all elision.
        let clock2 = QueueCausalClock::new();
        clock2.record_signal(CAUSAL_CMP, 10);
        clock2.record_wait(CAUSAL_GFX, CAUSAL_CMP, 10);
        assert_eq!(
            clock2.plan_wait(CAUSAL_GFX, CAUSAL_CMP, 10, 0, false),
            CausalWaitPlan::Elided(CausalElideReason::KnownOrDuplicate)
        );
        clock2.record_signal(CAUSAL_CMP, 9);
        assert!(clock2.ever_fell());
        assert_eq!(
            clock2.plan_wait(CAUSAL_GFX, CAUSAL_CMP, 10, 100, false),
            CausalWaitPlan::Wait
        );

        // Equal-value duplicate signal does not poison earlier snapshot with a later tail dep.
        let clock3 = QueueCausalClock::new();
        clock3.record_signal(CAUSAL_CMP, 5);
        clock3.record_signal(CAUSAL_GFX, 99);
        clock3.record_wait(CAUSAL_CMP, CAUSAL_GFX, 99);
        clock3.record_signal(CAUSAL_CMP, 5);
        assert!(!clock3.ever_fell());
        clock3.record_wait(CAUSAL_COPY, CAUSAL_CMP, 5);
        assert_eq!(
            clock3.plan_wait(CAUSAL_COPY, CAUSAL_GFX, 99, 0, false),
            CausalWaitPlan::Wait
        );
    }
}
