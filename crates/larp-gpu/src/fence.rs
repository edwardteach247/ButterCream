//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Registration and publication of each signal share this lock (`#6859`).
    waiters: Mutex<Vec<(u64, Completion)>>,
    /// Signalled whenever [`set`] publishes a new fence value so null-event
    /// blocking callers wake without lost signals.
    changed: Condvar,
    /// Number of queued waiters in `waiters`.
    waiter_count: AtomicUsize,
    /// Highest value a title queue `Signal` asked this fence to reach (`20-tequila 367020e`,
    /// `W14A-15`), lowered on rewind. A null-event wait at or below `asked` sleeps only until
    /// that signal's [`set`] instead of settling every unrelated in-flight submission.
    asked: AtomicU64,
}

enum Completion {
    Event(usize),
    /// Remembers a reached threshold across deferred signal batches / rewinds (`#6859`).
    Threshold(Arc<OnceLock<()>>),
}

/// One pending queue or null-event wait, retaining its fence until consumed.
pub(crate) struct FenceWait {
    pub(crate) fence: FenceRef,
    pub(crate) target: u64,
    reached: Arc<OnceLock<()>>,
}

impl FenceWait {
    /// Register before settling or draining. A wait behind queued work must
    /// still take its place in line even if the current value is high enough.
    pub(crate) fn register(this: This, target: u64, behind_work: bool) -> Option<Self> {
        let fence = fence(this);
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if !behind_work && fence.value.load(Ordering::Acquire) >= target {
            return None;
        }
        let reached = Arc::new(OnceLock::new());
        waiters.push((target, Completion::Threshold(Arc::clone(&reached))));
        fence.waiter_count.fetch_add(1, Ordering::Release);
        Some(Self {
            fence: FenceRef::retain(this),
            target,
            reached,
        })
    }

    /// A signal reached the target, or a bottom-of-pipe write meets it now.
    pub(crate) fn met(&self) -> bool {
        value(self.fence.as_this()) >= self.target || self.reached.get().is_some()
    }
}

impl Drop for FenceWait {
    fn drop(&mut self) {
        if self.reached.get().is_none() {
            let fence = fence(self.fence.as_this());
            let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
            let before = waiters.len();
            waiters.retain(|(_, w)| {
                !matches!(w, Completion::Threshold(r) if Arc::ptr_eq(r, &self.reached))
            });
            let removed = before - waiters.len();
            if removed > 0 {
                fence.waiter_count.fetch_sub(removed, Ordering::Release);
            }
        }
    }
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence: made");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
        changed: Condvar::new(),
        waiter_count: AtomicUsize::new(0),
        asked: AtomicU64::new(0),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    // SAFETY: the title passed an event handle.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void) };
}

type WakeAddress = unsafe extern "system" fn(*const c_void);
type WaitAddress = unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32;

struct AddressWait {
    wake: Option<WakeAddress>,
    wake_single: Option<WakeAddress>,
    wait: Option<WaitAddress>,
}

fn address_wait() -> &'static AddressWait {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

    static API: OnceLock<AddressWait> = OnceLock::new();
    API.get_or_init(|| {
        let name = windows::core::w!("api-ms-win-core-synch-l1-2-0.dll");
        // SAFETY: NUL-terminated library and procedure names. A loaded
        // API set remains available for the life of the process.
        unsafe {
            let mut module = GetModuleHandleW(name.as_ptr());
            if module.is_null() {
                module = LoadLibraryW(name.as_ptr());
            }
            if module.is_null() {
                return AddressWait { wake: None, wake_single: None, wait: None };
            }
            type Procedure = unsafe extern "system" fn() -> isize;
            AddressWait {
                wake: GetProcAddress(module, c"WakeByAddressAll".as_ptr().cast())
                    .map(|proc| std::mem::transmute::<Procedure, WakeAddress>(proc)),
                wake_single: GetProcAddress(module, c"WakeByAddressSingle".as_ptr().cast())
                    .map(|proc| std::mem::transmute::<Procedure, WakeAddress>(proc)),
                wait: GetProcAddress(module, c"WaitOnAddress".as_ptr().cast())
                    .map(|proc| std::mem::transmute::<Procedure, WaitAddress>(proc)),
            }
        }
    })
}

pub(crate) fn wake_address(addr: *const c_void) {
    if let Some(wake) = address_wait().wake {
        // SAFETY: the live address is a key for waking blocked threads.
        unsafe { wake(addr) };
    }
}

pub(crate) fn wake_address_single(addr: *const c_void) {
    if let Some(wake) = address_wait().wake_single.or_else(|| address_wait().wake) {
        // SAFETY: the live address is a key for waking one blocked thread.
        unsafe { wake(addr) };
    }
}

/// Lock-free fixed-slot registry of active 8-byte `wait_on_address` addresses
/// (such as the title's `WaitOnAddress` fence-wait detour waiting on
/// `&fence.value`), avoiding any pointer arithmetic on arbitrary futex words.
struct AddrWaitTable<const N: usize> {
    count: AtomicUsize,
    overflow: AtomicUsize,
    slots: [AtomicUsize; N],
}

impl<const N: usize> AddrWaitTable<N> {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            overflow: AtomicUsize::new(0),
            slots: [const { AtomicUsize::new(0) }; N],
        }
    }

    fn enter(&self, addr: *const c_void, size: usize) -> (Option<usize>, bool) {
        if size != 8 || addr.is_null() {
            return (None, false);
        }
        let key = addr as usize;
        let mut claimed = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if slot
                .compare_exchange(0, key, Ordering::Release, Ordering::Relaxed)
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

    fn leave(&self, slot: Option<usize>, active: bool) {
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
    fn contains(&self, key: usize) -> bool {
        if key == 0 || self.count.load(Ordering::Acquire) == 0 {
            return false;
        }
        if self.overflow.load(Ordering::Acquire) > 0 {
            return true;
        }
        self.slots.iter().any(|slot| slot.load(Ordering::Acquire) == key)
    }
}

static ADDR_WAITERS: AddrWaitTable<16> = AddrWaitTable::new();

struct AddrWaitGuard<'a, const N: usize> {
    table: &'a AddrWaitTable<N>,
    slot: Option<usize>,
    active: bool,
}

impl<'a, const N: usize> AddrWaitGuard<'a, N> {
    fn enter(table: &'a AddrWaitTable<N>, addr: *const c_void, size: usize) -> Self {
        let (slot, active) = table.enter(addr, size);
        Self { table, slot, active }
    }
}

impl<const N: usize> Drop for AddrWaitGuard<'_, N> {
    fn drop(&mut self) {
        self.table.leave(self.slot, self.active);
    }
}

/// Wait for a value change, or a short fallback sleep if `WaitOnAddress` is unavailable.
///
/// # Safety
///
/// `addr` and `cmp` must be valid, readable, and properly aligned for `size`
/// bytes for the full duration of the call, and `size` must be one of the
/// widths accepted by `WaitOnAddress` (1, 2, 4, or 8 bytes).
pub unsafe fn wait_on_address(addr: *const c_void, cmp: *const c_void, size: usize, timeout_ms: u32) -> bool {
    let _guard = AddrWaitGuard::enter(&ADDR_WAITERS, addr, size);
    if let Some(wait) = address_wait().wait {
        // SAFETY: the caller passes live equally sized values.
        unsafe { wait(addr, cmp, size, timeout_ms) != 0 }
    } else {
        // Without address waits nothing wakes a sleeper: poll each millisecond at most,
        // so a 25 ms WaitOnAddress safety-net timeout is never slept through (Darner).
        std::thread::sleep(std::time::Duration::from_millis(u64::from(timeout_ms.min(1))));
        false
    }
}

/// Whether to install the title's native `WaitOnAddress` fence wait detour on supported
/// builds (`LARP_OPT_FENCE_WAIT=0`/`off`/`false`/`no` to disable; default on).
pub fn opt_fence_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_OPT_FENCE_WAIT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("perf: title fence wait disabled via LARP_OPT_FENCE_WAIT");
        }
        on
    })
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}

/// Owned COM reference to a [`Fence`], preventing use-after-free when a queue
/// holds a `Wait` or `Signal` after the title releases its own reference (`#3033`).
pub(crate) struct FenceRef(usize);

impl FenceRef {
    pub(crate) fn retain(this: This) -> Self {
        object::add_ref(this);
        Self(this as usize)
    }

    pub(crate) fn as_this(&self) -> This {
        self.0 as This
    }

    pub(crate) fn addr(&self) -> usize {
        self.0
    }
}

impl Drop for FenceRef {
    fn drop(&mut self) {
        release(self.as_this());
    }
}
/// Outcome of waiting on a host D3D12 fence completion event (`W14A-18`,
/// clean-room auto-reset event hygiene after `90-blackwall-core` #966).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FenceWaitStatus {
    /// Event signalled AND `GetCompletedValue()` confirmed `>= target` (and `!= u64::MAX`).
    Signalled,
    /// Timed out, or event carried a stale signal while `GetCompletedValue() < target`.
    Timeout,
    /// `GetCompletedValue()` returned `u64::MAX` (device removed / lost).
    DeviceLost,
    /// `SetEventOnCompletion` or `WaitForSingleObject` failed.
    Failed,
}

/// Pure classification of a Win32 wait outcome against the fence's live completed value.
#[inline]
pub(crate) fn classify_fence_wait(wait_result: u32, completed: u64, target: u64) -> FenceWaitStatus {
    use windows::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    if completed == u64::MAX {
        return FenceWaitStatus::DeviceLost;
    }
    if wait_result == WAIT_OBJECT_0.0 {
        if completed >= target {
            FenceWaitStatus::Signalled
        } else {
            FenceWaitStatus::Timeout
        }
    } else if wait_result == WAIT_TIMEOUT.0 {
        FenceWaitStatus::Timeout
    } else {
        FenceWaitStatus::Failed
    }
}

/// Waits on a live host `ID3D12Fence` using an auto-reset Win32 `event` while
/// preventing stale leftover signals from causing premature completion (`W14A-18`,
/// clean-room): clears `event` before arming and after waiting, treats `u64::MAX`
/// as `DeviceLost`, and only reports `Signalled` when `GetCompletedValue() >= target`.
///
/// # Safety
/// `fence` must be a live `ID3D12Fence` and `event` must be a valid auto-reset event handle.
pub(crate) unsafe fn wait_d3d12_fence_event(
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    target: u64,
    event: windows::Win32::Foundation::HANDLE,
    timeout_ms: u32,
) -> FenceWaitStatus {
    use windows::Win32::System::Threading::{ResetEvent, WaitForSingleObject};
    // SAFETY: caller guarantees live fence and valid auto-reset event handle.
    unsafe {
        if fence.GetCompletedValue() == u64::MAX {
            return FenceWaitStatus::DeviceLost;
        }
        let _ = ResetEvent(event);
        if fence.SetEventOnCompletion(target, event).is_err() {
            return if fence.GetCompletedValue() == u64::MAX {
                FenceWaitStatus::DeviceLost
            } else {
                FenceWaitStatus::Failed
            };
        }
        let res = WaitForSingleObject(event, timeout_ms);
        // Always leave the auto-reset event clear for the next wait.
        let _ = ResetEvent(event);
        let done = fence.GetCompletedValue();
        classify_fence_wait(res.0, done, target)
    }
}

/// The title's call: the value.
extern "system" fn completed(this: This) -> u64 {
    let _zone = larp_tracy::zone_fine!("fence: completed value");
    fence(this).value.load(Ordering::Acquire)
}
/// The value, for the layer's own looks.
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// Whether any CPU waiter is currently waiting on fence `addr` (either via
/// `SetEventOnCompletion` or an active 8-byte `wait_on_address` on its value).
///
/// Caller must guarantee `addr` refers to a live [`Fence`] (e.g. via a held
/// [`FenceRef`]).
#[inline]
pub(crate) fn has_waiters(addr: usize) -> bool {
    if addr == 0 {
        return false;
    }
    let f = fence(addr as This);
    if f.waiter_count.load(Ordering::Acquire) > 0 {
        return true;
    }
    ADDR_WAITERS.contains((&raw const f.value) as usize)
}
/// Records that a title queue `Signal` asked `this` to reach `value`
/// (`crate::framewaits::signalled`, before queueing/submission).
pub(crate) fn asked(this: This, value: u64) {
    if !this.is_null() {
        fence(this).asked.fetch_max(value, Ordering::AcqRel);
    }
}

/// Whether a queued title `Signal` already covers `value`.
#[cfg(test)]
pub(crate) fn covers(this: This, value: u64) -> bool {
    fence(this).signal_coming(value)
}

/// Short `PAUSE` spin budget before settling/sleeping on a null-event fence wait
/// or blocking on a host card event (`20-tequila 367020e`, `W14A-15`).
const NULL_EVENT_SPIN: std::time::Duration = std::time::Duration::from_micros(20);

/// Sleep slice for a covered null-event wait so a rewind dropping `asked`
/// falls back promptly to settling flights.
const NULL_EVENT_SLICE: std::time::Duration = std::time::Duration::from_millis(2);

/// Spins with `PAUSE` until `ready` holds or `budget` elapses; returns whether
/// `ready` became true within the budget.
pub(crate) fn spin_until(mut ready: impl FnMut() -> bool, budget: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    loop {
        if ready() {
            return true;
        }
        if start.elapsed() >= budget {
            return false;
        }
        for _ in 0..32 {
            std::hint::spin_loop();
        }
    }
}

impl Fence {
    #[inline]
    fn signal_coming(&self, value: u64) -> bool {
        self.asked.load(Ordering::Acquire) >= value
    }
}

/// Register before draining or settling: either can reach and rewind the fence (`#6859`).
/// When a queued title `Signal` already covers `target`, waits for that signal's [`set`]
/// instead of stalling behind unrelated in-flight submissions (`20-tequila 367020e`, `W14A-15`).
fn wait_null_event_with(
    this: This,
    target: u64,
    drain: impl FnOnce(),
    settle: impl FnOnce(),
) -> HRESULT {
    if value(this) >= target {
        return S_OK;
    }
    let Some(wait) = FenceWait::register(this, target, false) else {
        return S_OK;
    };
    drain();
    if spin_until(|| wait.met(), NULL_EVENT_SPIN) {
        return S_OK;
    }
    let fence = fence(this);
    let mut settle = Some(settle);
    let mut settle_unless_coming = || {
        if !fence.signal_coming(target)
            && let Some(settle) = settle.take()
        {
            settle();
        }
    };
    settle_unless_coming();
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let (guard, slept) = fence
            .changed
            .wait_timeout_while(waiters, NULL_EVENT_SLICE, |_| !wait.met())
            .unwrap_or_else(|e| e.into_inner());
        waiters = guard;
        if !slept.timed_out() {
            break;
        }
        if !fence.signal_coming(target) {
            // Rewind lowered the covering signal; settle without holding `waiters`.
            drop(waiters);
            settle_unless_coming();
            waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        }
    }
    drop(waiters);
    S_OK
}

extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _zone = larp_tracy::zone!("fence: SetEventOnCompletion");
    if event.is_null() {
        if crate::host::late() {
            return wait_null_event_with(
                this,
                value,
                crate::queue::drain_submit_lane,
                crate::host::settle_for_fence,
            );
        }
        if crate::fence::value(this) >= value {
            return S_OK;
        }
        tracing::warn!(value, "fence: a blocking wait (no event) is not implemented; refused");
        return E_NOTIMPL;
    }
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    if fence.value.load(Ordering::Acquire) >= value {
        set_event(event as usize);
        return S_OK;
    }
    waiters.push((value, Completion::Event(event as usize)));
    fence.waiter_count.fetch_add(1, Ordering::Release);
    #[cfg(feature = "diagnostics")]
    crate::copystat::fence_asked(event as usize);
    S_OK
}
/// Moves the fence to `value` and sets the events / thresholds that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    {
        let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
        publish_locked(this, value, &mut waiters);
    }
    fence.changed.notify_all();
    wake_address((&raw const fence.value).cast());
}

fn publish_locked(this: This, value: u64, waiters: &mut Vec<(u64, Completion)>) {
    let fence = fence(this);
    let prev = fence.value.load(Ordering::Acquire);
    if value < prev {
        // A signal asked for before a rewind no longer guarantees the value
        // will arrive: waits above `value` must settle again.
        fence.asked.fetch_min(value, Ordering::AcqRel);
    }
    fence.value.store(value, Ordering::Release);
    crate::framewaits::reached(this as usize, value);
    let mut removed = 0usize;
    waiters.retain(|(wanted, completion)| {
        if *wanted > value {
            return true;
        }
        removed += 1;
        match completion {
            Completion::Event(event) => {
                set_event(*event);
                #[cfg(feature = "diagnostics")]
                crate::copystat::fence_set(*event);
            }
            Completion::Threshold(reached) => {
                let _ = reached.set(());
            }
        }
        false
    });
    if removed > 0 {
        fence.waiter_count.fetch_sub(removed, Ordering::Release);
    }
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    crate::queue::release_held(false, crate::queue::Releaser::Fence);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;

    fn new_test_fence(initial: u64) -> This {
        let mut out: This = std::ptr::null();
        let hr = create(std::ptr::null(), initial, 0, FENCE_IIDS.as_ptr(), &mut out);
        assert_eq!(hr, S_OK);
        assert!(!out.is_null());
        out
    }

    #[test]
    fn waiter_count_tracks_events_and_wakes() {
        use windows::Win32::Foundation::CloseHandle;
        use windows::Win32::System::Threading::CreateEventW;

        assert!(!has_waiters(0));
        let f = new_test_fence(10);
        let addr = f as usize;
        assert!(!has_waiters(addr));

        // SAFETY: creating two standard manual-reset Win32 events for test.
        let ev1 = unsafe { CreateEventW(None, true, false, None) }.expect("event 1");
        let ev2 = unsafe { CreateEventW(None, true, false, None) }.expect("event 2");

        // Already reached value: sets event immediately without leaving a waiter.
        assert_eq!(set_event_on_completion(f, 10, ev1.0), S_OK);
        assert!(!has_waiters(addr));

        // Queue two pending waiters at 20 and 30.
        assert_eq!(set_event_on_completion(f, 20, ev1.0), S_OK);
        assert_eq!(set_event_on_completion(f, 30, ev2.0), S_OK);
        assert!(has_waiters(addr));
        assert_eq!(fence(f).waiter_count.load(Ordering::Acquire), 2);

        // Reaching 20 wakes 1 waiter and leaves 1 pending.
        set(f, 20);
        assert!(has_waiters(addr));
        assert_eq!(fence(f).waiter_count.load(Ordering::Acquire), 1);

        // Reaching 30 wakes the remaining waiter.
        set(f, 30);
        assert!(!has_waiters(addr));
        assert_eq!(fence(f).waiter_count.load(Ordering::Acquire), 0);

        // SAFETY: handles created above.
        unsafe {
            let _ = CloseHandle(ev1);
            let _ = CloseHandle(ev2);
        }
        release(f);
    }

    #[test]
    fn addr_wait_guard_tracks_8_byte_waiters_and_overflow() {
        let f = new_test_fence(0);
        let f_addr = f as usize;
        let val_ptr = gpu_address(f) as *const c_void;
        assert!(!has_waiters(f_addr));

        {
            // 4-byte futex waits are ignored.
            let _futex = AddrWaitGuard::enter(&ADDR_WAITERS, val_ptr, 4);
            assert!(!has_waiters(f_addr));

            // 8-byte fence value wait is detected and cleared on drop.
            let _wait = AddrWaitGuard::enter(&ADDR_WAITERS, val_ptr, 8);
            assert!(has_waiters(f_addr));
        }
        assert!(!has_waiters(f_addr));
        release(f);

        // Isolated table verifies overflow conservatively returns true until drained.
        let small: AddrWaitTable<2> = AddrWaitTable::new();
        let g1 = AddrWaitGuard::enter(&small, 0x1000 as *const c_void, 8);
        let g2 = AddrWaitGuard::enter(&small, 0x2000 as *const c_void, 8);
        assert!(small.contains(0x1000));
        assert!(small.contains(0x2000));
        assert!(!small.contains(0x3000));
        {
            let _g3 = AddrWaitGuard::enter(&small, 0x3000 as *const c_void, 8);
            assert!(small.contains(0x3000));
            assert!(small.contains(0x4000)); // conservative under overflow
        }
        assert!(!small.contains(0x4000));
        drop(g1);
        drop(g2);
        assert!(!small.contains(0x1000));
        assert_eq!(small.count.load(Ordering::Acquire), 0);
    }

    #[test]
    fn null_event_and_fence_wait_remember_threshold_across_rewind() {
        let f = new_test_fence(0);
        assert_eq!(
            wait_null_event_with(f, 10, || {}, || {
                set(f, 10);
                set(f, 5);
            }),
            S_OK
        );
        assert_eq!(completed(f), 5);
        let w1 = FenceWait::register(f, 10, false).expect("below target");
        let w2 = FenceWait::register(f, 11, false).expect("below target");
        set(f, 10);
        set(f, 5);
        assert!(w1.met());
        assert!(!w2.met());
        fence(f).value.store(11, Ordering::Release);
        assert!(w2.met());
        drop(w1);
        drop(w2);
        assert_eq!(fence(f).waiter_count.load(Ordering::Acquire), 0);
        release(f);
    }

    #[test]
    fn classify_fence_wait_guards_stale_event_and_device_loss() {
        use windows::Win32::Foundation::{WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
        assert_eq!(classify_fence_wait(WAIT_OBJECT_0.0, 42, 42), FenceWaitStatus::Signalled);
        assert_eq!(classify_fence_wait(WAIT_OBJECT_0.0, 43, 42), FenceWaitStatus::Signalled);
        // Stale leftover signal with completed value still below target must not pass as signalled.
        assert_eq!(classify_fence_wait(WAIT_OBJECT_0.0, 41, 42), FenceWaitStatus::Timeout);
        // Device removal (u64::MAX) always reports DeviceLost regardless of wait result.
        assert_eq!(classify_fence_wait(WAIT_OBJECT_0.0, u64::MAX, 42), FenceWaitStatus::DeviceLost);
        assert_eq!(classify_fence_wait(WAIT_TIMEOUT.0, u64::MAX, 42), FenceWaitStatus::DeviceLost);
        assert_eq!(classify_fence_wait(WAIT_TIMEOUT.0, 10, 42), FenceWaitStatus::Timeout);
        assert_eq!(classify_fence_wait(WAIT_FAILED.0, 10, 42), FenceWaitStatus::Failed);
    }

    #[test]
    fn null_event_covered_by_queue_signal_waits_without_settling() {
        let f = new_test_fence(0);
        let addr = f as usize;
        asked(f, 5);
        assert!(covers(f, 5));
        assert!(!covers(f, 6));
        let drained = AtomicUsize::new(0);
        let signaller = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(15));
            set(addr as This, 5);
        });
        let hr = wait_null_event_with(
            f,
            5,
            || {
                drained.fetch_add(1, Ordering::Relaxed);
            },
            || panic!("must not settle flights covered by a queued signal"),
        );
        assert_eq!(hr, S_OK);
        assert_eq!(drained.load(Ordering::Relaxed), 1);
        assert_eq!(value(f), 5);
        signaller.join().unwrap();
        release(f);
    }

    #[test]
    fn null_event_rewind_drops_covering_signal_and_settles() {
        let f = new_test_fence(5);
        let addr = f as usize;
        asked(f, 9);
        assert!(covers(f, 8));
        let settled = Arc::new(AtomicUsize::new(0));
        let settled_w = Arc::clone(&settled);
        let waiter = std::thread::spawn(move || {
            wait_null_event_with(
                addr as This,
                8,
                || {},
                || {
                    settled_w.fetch_add(1, Ordering::Relaxed);
                    set(addr as This, 8);
                },
            )
        });
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert_eq!(settled.load(Ordering::Relaxed), 0);
        // Rewind drops `asked` from 9 -> 2 so the waiter settles on the next slice.
        set(f, 2);
        assert!(!covers(f, 8));
        assert_eq!(waiter.join().unwrap(), S_OK);
        assert_eq!(settled.load(Ordering::Relaxed), 1);
        assert_eq!(value(f), 8);
        release(f);
    }

    #[test]
    fn null_event_met_by_drain_skips_settle_and_sleep() {
        let f = new_test_fence(0);
        asked(f, 3);
        let hr = wait_null_event_with(
            f,
            3,
            || set(f, 3),
            || panic!("must not settle a value already met by drain"),
        );
        assert_eq!(hr, S_OK);
        release(f);
    }
}
