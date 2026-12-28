//! Where every thread is: `LARP_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory,
};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
    SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

use crate::crash::{MAX_FRAMES, locate, unwind_copy};

/// The initial stack copy size ([`frames_of`]), maximum retry growth cap
/// (`64 MiB`), trailing zeros after the copied bytes, page size for
/// guard-page acceptance, and suspend-window watchdog timeout.
const COPY_BYTES: usize = 512 << 10;
const MAX_COPY_BYTES: usize = 64 << 20;
const COPY_SLACK: usize = 64 << 10;
const STACK_PAGE_BYTES: usize = 4096;
const WATCHDOG_TIMEOUT: Duration = Duration::from_secs(1);
const MAX_COPY_RETRIES: usize = 8;

/// Serializes concurrent stack snapshots so two callers never simultaneously
/// suspend/resume threads or allocate parallel oversized copy buffers.
static SNAPSHOT_LOCK: Mutex<()> = Mutex::new(());

/// Computes the stack slice length to copy for `(rsp, high, low)`, allowing a
/// `< 1 page` (`4096`-byte) guard-page frame when `rsp < low` and clamping to
/// `cap` (never exceeding `MAX_COPY_BYTES`).
fn plan_stack_copy(rsp: usize, high: usize, low: usize, cap: usize) -> Option<usize> {
    if low >= high || rsp >= high {
        return None;
    }
    if rsp < low && low.saturating_sub(rsp) >= STACK_PAGE_BYTES {
        return None;
    }
    let want = high.saturating_sub(rsp).min(cap).min(MAX_COPY_BYTES);
    (want > 0).then_some(want)
}

/// Computes the next buffer size (up to `MAX_COPY_BYTES`) when a stack spans
/// more bytes than `current_cap`.
fn next_copy_cap(current_cap: usize, needed: usize) -> Option<usize> {
    if current_cap >= MAX_COPY_BYTES || needed <= current_cap {
        return None;
    }
    let doubled = current_cap.saturating_mul(2);
    let next = doubled.max(needed).min(MAX_COPY_BYTES);
    (next > current_cap).then_some(next)
}

/// Grows `copy` to hold `next_cap + COPY_SLACK` bytes outside the suspend window.
/// Returns `false` if allocation fails or `copy` is already large enough.
fn try_grow_copy_buffer(copy: &mut Vec<u8>, next_cap: usize) -> bool {
    let target = next_cap.min(MAX_COPY_BYTES).saturating_add(COPY_SLACK);
    if target <= copy.len() {
        return false;
    }
    if copy.try_reserve(target - copy.len()).is_err() {
        return false;
    }
    copy.resize(target, 0);
    true
}

const WATCH_IDLE: u8 = 0;
const WATCH_ARMED: u8 = 1;
const WATCH_DISARMED: u8 = 2;
const WATCH_FIRED: u8 = 3;
const WATCH_FIRED_BEFORE_ARM: u8 = 4;

struct WatchJob {
    handle: usize,
    deadline: Instant,
}

struct WatchState {
    active: Option<WatchJob>,
    stop: bool,
}

struct WatchdogInner {
    state: AtomicU8,
    mu: Mutex<WatchState>,
    cv: Condvar,
}

impl WatchdogInner {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(WATCH_DISARMED),
            mu: Mutex::new(WatchState {
                active: None,
                stop: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn arm(&self, handle: HANDLE, timeout: Duration) {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.state.store(WATCH_IDLE, Ordering::Release);
        st.active = Some(WatchJob {
            handle: handle as usize,
            deadline: Instant::now() + timeout,
        });
        self.cv.notify_one();
    }

    fn mark_suspended(&self) -> bool {
        self.state
            .compare_exchange(WATCH_IDLE, WATCH_ARMED, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn finish_suspended(&self) -> bool {
        self.state
            .compare_exchange(
                WATCH_ARMED,
                WATCH_DISARMED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    fn disarm(&self) {
        let mut st = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.state.store(WATCH_DISARMED, Ordering::Release);
        st.active = None;
        self.cv.notify_one();
    }

    /// Runs the watchdog timeout transition. Returns `Some(handle)` iff the
    /// watchdog won the race and must call `ResumeThread(handle)`.
    fn try_fire_timeout(&self, st: &mut WatchState, handle: usize) -> Option<usize> {
        loop {
            match self.state.compare_exchange(
                WATCH_ARMED,
                WATCH_FIRED,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    st.active = None;
                    return Some(handle);
                }
                Err(WATCH_IDLE) => {
                    if self
                        .state
                        .compare_exchange(
                            WATCH_IDLE,
                            WATCH_FIRED_BEFORE_ARM,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        st.active = None;
                        return None;
                    }
                    // Lost race to `mark_suspended` (`IDLE -> ARMED`); retry immediately.
                }
                Err(_) => {
                    st.active = None;
                    return None;
                }
            }
        }
    }
}

/// Background 1-second watchdog that resumes a suspended target thread if the
/// stack-copy window stalls. Spawned once per [`dump_stacks`] call after the
/// thread snapshot so it can never appear in `ids` and suspend itself.
struct Watchdog {
    inner: Arc<WatchdogInner>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Watchdog {
    fn start() -> Option<Self> {
        let inner = Arc::new(WatchdogInner::new());
        let worker = Arc::clone(&inner);
        let thread = std::thread::Builder::new()
            .name("larp-stack-watchdog".into())
            .spawn(move || {
                let mut st = worker.mu.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.stop {
                        break;
                    }
                    let Some(job) = st.active.as_ref() else {
                        st = worker.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        continue;
                    };
                    let now = Instant::now();
                    if now < job.deadline {
                        let wait = job.deadline.saturating_duration_since(now);
                        let (next, _) = worker
                            .cv
                            .wait_timeout(st, wait)
                            .unwrap_or_else(|e| e.into_inner());
                        st = next;
                        continue;
                    }
                    let handle = job.handle;
                    if let Some(resume_handle) = worker.try_fire_timeout(&mut st, handle) {
                        // SAFETY: `st` (`worker.mu`) is held until `ResumeThread`
                        // returns, and `disarm()` acquires `worker.mu` before
                        // the caller closes `thread`.
                        unsafe { ResumeThread(resume_handle as HANDLE) };
                    }
                }
            })
            .ok()?;
        Some(Self {
            inner,
            thread: Some(thread),
        })
    }

    fn arm(&self, handle: HANDLE) {
        self.inner.arm(handle, WATCHDOG_TIMEOUT);
    }

    fn mark_suspended(&self) -> bool {
        self.inner.mark_suspended()
    }

    fn finish_suspended(&self) -> bool {
        self.inner.finish_suspended()
    }

    fn disarm(&self) {
        self.inner.disarm();
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        {
            let mut st = self.inner.mu.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
            st.active = None;
            self.inner.cv.notify_one();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

/// Reads `LARP_STACKS` and, if set, starts a thread that prints every
/// thread's stack at each listed time (seconds from now).
pub fn dump_stacks_on_schedule() {
    let Ok(list) = std::env::var("LARP_STACKS") else {
        return;
    };
    let mut times: Vec<f64> = list
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .collect();
    times.sort_by(f64::total_cmp);
    let start = std::time::Instant::now();
    std::thread::spawn(move || {
        for t in times {
            let at = std::time::Duration::from_secs_f64(t.max(0.0));
            std::thread::sleep(at.saturating_sub(start.elapsed()));
            dump_stacks();
        }
    });
}

/// `THREAD_BASIC_INFORMATION` (ntddk).
#[repr(C)]
struct BasicInfo {
    exit_status: i32,
    teb: *const usize,
    client_id: [usize; 2],
    affinity: usize,
    priority: i32,
    base_priority: i32,
}

/// `GetThreadContext` wants a 16-byte aligned context.
#[repr(C, align(16))]
struct Aligned(CONTEXT);

/// Prints every other thread's stack to stderr. Each thread is suspended
/// only while its context is read and unwound into a buffer allocated
/// beforehand (it may hold the heap lock).
pub fn dump_stacks() {
    let out = {
        let _snapshot_guard = SNAPSHOT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain queries and a snapshot of this process's threads.
        let (me, process, snapshot) = unsafe {
            (
                GetCurrentThreadId(),
                GetCurrentProcessId(),
                CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
            )
        };
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let mut ids = Vec::new();
        // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
        let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
        entry.dwSize = size_of::<THREADENTRY32>() as u32;
        // SAFETY: `snapshot` is open; `entry` is sized.
        let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
        while more {
            if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
                ids.push(entry.th32ThreadID);
            }
            // SAFETY: as above.
            more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(snapshot) };
        let watchdog = Watchdog::start();
        let mut copy = vec![0u8; COPY_BYTES + COPY_SLACK];
        // Assemble the whole dump into a single String before emitting so
        // concurrent stderr writers cannot interleave thread stack frames (`W12E-2`).
        use std::fmt::Write as _;
        let mut out = String::with_capacity(ids.len().saturating_mul(256).max(128));
        let _ = writeln!(out, "larp: stacks of {} threads", ids.len());
        for id in ids {
            // SAFETY: opens a thread of our own process.
            let thread = unsafe {
                OpenThread(
                    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                    0,
                    id,
                )
            };
            if thread.is_null() {
                continue;
            }
            let (frames, (priority, base)) = frames_of(thread, &mut copy, watchdog.as_ref());
            let _ = writeln!(
                out,
                "  thread {id} \"{}\" start {} priority {priority} (base {base})",
                name_of(thread),
                locate(start_of(thread))
            );
            for (i, pc) in frames.into_iter().enumerate() {
                let _ = writeln!(out, "    #{i:<2} {}", locate(pc as usize));
            }
            // SAFETY: we opened it.
            unsafe { CloseHandle(thread) };
        }
        drop(watchdog);
        out
    };
    eprint!("{out}");
}

/// `STATUS_PENDING` / `STILL_ACTIVE`: `THREAD_BASIC_INFORMATION.ExitStatus`
/// for a thread that has not exited.
const STILL_ACTIVE: i32 = 0x103;

/// Reads `(stack_high, stack_low)` from a thread's `NT_TIB` (`teb + 8` and
/// `teb + 0x10`) via `ReadProcessMemory` so a concurrently exiting thread
/// whose TEB was unmapped fails cleanly instead of faulting.
/// Zero heap allocation and zero raw dereference of `teb`.
fn read_teb_stack_bounds(teb: *const usize) -> Option<(usize, usize)> {
    if teb.is_null() {
        return None;
    }
    let addr = (teb as usize).checked_add(size_of::<usize>())?;
    let mut bounds = [0usize; 2];
    let mut read = 0usize;
    // SAFETY: kernel-guarded read into stack-allocated `bounds`; zero heap
    // allocation and zero raw dereference of `teb`.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            addr as *const c_void,
            bounds.as_mut_ptr().cast(),
            size_of::<[usize; 2]>(),
            &mut read,
        )
    };
    if ok == 0 || read != size_of::<[usize; 2]>() {
        return None;
    }
    let [high, low] = bounds;
    (low < high).then_some((high, low))
}

/// The thread's frames and its current and base scheduling priority (0-31).
fn frames_of(
    thread: HANDLE,
    copy: &mut Vec<u8>,
    watchdog: Option<&Watchdog>,
) -> (Vec<u64>, (i32, i32)) {
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    let mut info: BasicInfo = BasicInfo {
        exit_status: 0,
        teb: std::ptr::null(),
        client_id: [0; 2],
        affinity: 0,
        priority: 0,
        base_priority: 0,
    };
    // SAFETY: writes `info`, whose layout and size are the system's.
    let status = unsafe {
        NtQueryInformationThread(
            thread,
            ThreadBasicInformation,
            (&raw mut info).cast(),
            size_of::<BasicInfo>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status != 0 || info.exit_status != STILL_ACTIVE || info.teb.is_null() {
        return (frames, (0, 0));
    }
    // SAFETY: zeroed is a valid CONTEXT.
    let mut context = Aligned(unsafe { std::mem::zeroed() });
    context.0.ContextFlags = CONTEXT_FULL_AMD64;
    // Context is captured first and TEB stack bounds are read *after*
    // `GetThreadContext` while the thread remains suspended via
    // `ReadProcessMemory`. The copy is unwound after resume (`unwind_copy`),
    // and `copy` grows up to `MAX_COPY_BYTES` outside the suspend window when
    // an oversized stack is observed.
    let mut can_grow = true;
    let mut got = None;
    for attempt in 0..MAX_COPY_RETRIES {
        let cap = copy
            .len()
            .saturating_sub(COPY_SLACK)
            .clamp(COPY_BYTES, MAX_COPY_BYTES);
        if let Some(wd) = watchdog {
            wd.arm(thread);
        }
        let mut grow_to = None;
        let mut attempt_got = None;
        let mut timed_out = false;
        // SAFETY: suspends, reads and resumes a thread that is not this one;
        // nothing between suspend and resume allocates or takes a lock the
        // thread could hold.
        unsafe {
            if SuspendThread(thread) == u32::MAX {
                if let Some(wd) = watchdog {
                    wd.disarm();
                }
                return (frames, (info.priority, info.base_priority));
            }
            if let Some(wd) = watchdog
                && !wd.mark_suspended()
            {
                ResumeThread(thread);
                wd.disarm();
                break;
            }
            if GetThreadContext(thread, &mut context.0) != 0
                && let Some((high, low)) = read_teb_stack_bounds(info.teb)
            {
                let rsp = context.0.Rsp as usize;
                let full_span = high.saturating_sub(rsp);
                if let Some(want) = plan_stack_copy(rsp, high, low, cap) {
                    if can_grow
                        && attempt + 1 < MAX_COPY_RETRIES
                        && let Some(next_cap) = next_copy_cap(cap, full_span)
                    {
                        grow_to = Some(next_cap);
                    } else {
                        let mut read = 0usize;
                        let ok = ReadProcessMemory(
                            GetCurrentProcess(),
                            rsp as *const c_void,
                            copy.as_mut_ptr().cast(),
                            want,
                            &mut read,
                        ) != 0;
                        let copied = if ok { want } else { read.min(want) };
                        if copied > 0 {
                            attempt_got = Some(copied);
                        }
                    }
                }
            }
            let we_resume = watchdog.is_none_or(Watchdog::finish_suspended);
            if we_resume {
                ResumeThread(thread);
            } else {
                // Watchdog resumed the target thread mid-copy; discard any torn snapshot.
                timed_out = true;
                attempt_got = None;
                grow_to = None;
            }
        }
        if let Some(wd) = watchdog {
            wd.disarm();
        }
        if timed_out {
            break;
        }
        if let Some(next_cap) = grow_to {
            if !try_grow_copy_buffer(copy, next_cap) {
                can_grow = false;
            }
            continue;
        }
        got = attempt_got;
        break;
    }
    if let Some(len) = got
        && len > 0
        && len <= copy.len()
    {
        let zero_end = len.saturating_add(COPY_SLACK).min(copy.len());
        copy[len..zero_end].fill(0);
        unwind_copy(context.0, copy, len, &mut frames);
    }
    (frames, (info.priority, info.base_priority))
}

fn start_of(thread: HANDLE) -> usize {
    let mut start = 0usize;
    // SAFETY: writes one pointer-sized start address.
    unsafe {
        NtQueryInformationThread(
            thread,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    start
}

fn name_of(thread: HANDLE) -> String {
    let mut name = std::ptr::null_mut();
    // SAFETY: the system allocates the string; we free it with LocalFree.
    unsafe {
        if GetThreadDescription(thread, &mut name) < 0 || name.is_null() {
            return String::new();
        }
        let len = (0..).take_while(|&i| *name.add(i) != 0).count();
        let text = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast::<c_void>());
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_teb_stack_bounds_handles_invalid_and_valid_addresses() {
        assert_eq!(read_teb_stack_bounds(std::ptr::null()), None);
        assert_eq!(read_teb_stack_bounds(0x1000 as *const usize), None);
        assert_eq!(read_teb_stack_bounds(usize::MAX as *const usize), None);

        let valid_teb = [0usize, 0x2000usize, 0x1000usize];
        assert_eq!(read_teb_stack_bounds(valid_teb.as_ptr()), Some((0x2000, 0x1000)));

        let inverted_teb = [0usize, 0x1000usize, 0x2000usize];
        assert_eq!(read_teb_stack_bounds(inverted_teb.as_ptr()), None);

        let empty_teb = [0usize, 0x1000usize, 0x1000usize];
        assert_eq!(read_teb_stack_bounds(empty_teb.as_ptr()), None);
    }

    #[test]
    fn plan_stack_copy_accepts_sub_page_guard_frame_and_clamps_to_64_mib() {
        let low = 0x10_000usize;
        let high = 0x20_000usize;
        let cap = COPY_BYTES;

        // Inside normal bounds.
        assert_eq!(plan_stack_copy(low, high, low, cap), Some(0x10_000));
        assert_eq!(plan_stack_copy(low + 0x100, high, low, cap), Some(0xFF00));

        // `< 1 page` (4096 B) guard-page frame below `low` is accepted.
        assert_eq!(plan_stack_copy(low - 1, high, low, cap), Some(0x10_001));
        assert_eq!(
            plan_stack_copy(low - (STACK_PAGE_BYTES - 1), high, low, cap),
            Some(0x10_000 + STACK_PAGE_BYTES - 1)
        );

        // `>= 1 page` below `low`, at/above `high`, or inverted bounds are rejected.
        assert_eq!(plan_stack_copy(low - STACK_PAGE_BYTES, high, low, cap), None);
        assert_eq!(plan_stack_copy(low - 8192, high, low, cap), None);
        assert_eq!(plan_stack_copy(high, high, low, cap), None);
        assert_eq!(plan_stack_copy(high + 16, high, low, cap), None);
        assert_eq!(plan_stack_copy(low, low, low, cap), None);

        // Clamps to current cap and never exceeds 64 MiB even if caller passes larger cap.
        let huge_high = low + (100 << 20);
        assert_eq!(plan_stack_copy(low, huge_high, low, COPY_BYTES), Some(COPY_BYTES));
        assert_eq!(
            plan_stack_copy(low, huge_high, low, MAX_COPY_BYTES * 2),
            Some(MAX_COPY_BYTES)
        );
    }

    #[test]
    fn next_copy_cap_and_buffer_growth_stop_at_64_mib() {
        assert_eq!(next_copy_cap(COPY_BYTES, COPY_BYTES), None);
        assert_eq!(next_copy_cap(COPY_BYTES, COPY_BYTES + 1), Some(COPY_BYTES * 2));
        assert_eq!(next_copy_cap(COPY_BYTES, 4 << 20), Some(4 << 20));
        assert_eq!(next_copy_cap(COPY_BYTES, 128 << 20), Some(MAX_COPY_BYTES));
        assert_eq!(next_copy_cap(MAX_COPY_BYTES, 128 << 20), None);

        let mut buf = vec![0u8; COPY_BYTES + COPY_SLACK];
        assert!(!try_grow_copy_buffer(&mut buf, COPY_BYTES));
        assert!(try_grow_copy_buffer(&mut buf, COPY_BYTES * 2));
        assert_eq!(buf.len(), COPY_BYTES * 2 + COPY_SLACK);
    }

    #[test]
    fn watchdog_state_transitions_resume_exactly_once() {
        let inner = WatchdogInner::new();
        // Normal fast copy: main resumes, timeout sees DISARMED.
        inner.arm(0x1234 as HANDLE, WATCHDOG_TIMEOUT);
        assert!(inner.mark_suspended());
        assert!(inner.finish_suspended());
        {
            let mut st = inner.mu.lock().unwrap();
            assert_eq!(inner.try_fire_timeout(&mut st, 0x1234), None);
            assert!(st.active.is_none());
        }

        // Stalled copy: watchdog claims resume, main must NOT double-resume.
        inner.arm(0x5678 as HANDLE, WATCHDOG_TIMEOUT);
        assert!(inner.mark_suspended());
        {
            let mut st = inner.mu.lock().unwrap();
            assert_eq!(inner.try_fire_timeout(&mut st, 0x5678), Some(0x5678));
            assert!(st.active.is_none());
        }
        assert!(!inner.finish_suspended());

        // Timeout before `mark_suspended`: watchdog does NOT resume unsuspended thread.
        inner.arm(0x9ABC as HANDLE, WATCHDOG_TIMEOUT);
        {
            let mut st = inner.mu.lock().unwrap();
            assert_eq!(inner.try_fire_timeout(&mut st, 0x9ABC), None);
            assert!(st.active.is_none());
        }
        assert!(!inner.mark_suspended());
    }
}
