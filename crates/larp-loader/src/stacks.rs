//! Where every thread is: `LARP_STACKS=<seconds>[,<seconds>...]` prints
//! each thread's unwound stack as `module+rva` that many seconds after
//! [`dump_stacks_on_schedule`], to find what a title waits on.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Wdk::System::Threading::{
    NtQueryInformationThread, ThreadBasicInformation, ThreadQuerySetWin32StartAddress,
};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, LocalFree};
use windows_sys::Win32::System::Diagnostics::Debug::{
    CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, GetThreadDescription, OpenThread, ResumeThread,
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

/// Logs every other thread's stack as `tracing::warn!` entries (one warning
/// per thread so file logs capture hung threads immediately; falls back to
/// `stderr` when no WARN subscriber is active). Each thread is suspended only
/// while its context is read and unwound into a pre-allocated buffer.
pub fn dump_stacks() {
    let entries = {
        let _snapshot_guard = SNAPSHOT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: plain query of the calling thread ID.
        let me = unsafe { GetCurrentThreadId() };
        let ids: Vec<u32> = crate::process_thread_ids()
            .into_iter()
            .filter(|&id| id != me)
            .collect();
        let watchdog = Watchdog::start();
        let mut copy = vec![0u8; COPY_BYTES + COPY_SLACK];
        let mut out = Vec::with_capacity(ids.len() + 1);
        out.push(format!("larp: stacks of {} threads", ids.len()));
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
            let (frames, priority) = frames_of(thread, &mut copy, watchdog.as_ref());
            let stack = StackRecord {
                id,
                name: name_of(thread),
                start: start_of(thread),
                priority,
                frames,
            };
            // SAFETY: we opened it.
            unsafe { CloseHandle(thread) };
            out.push(stack.format_entry());
        }
        drop(watchdog);
        out
    };
    emit_stack_entries(&entries);
}

fn emit_stack_entries(entries: &[String]) {
    if tracing::enabled!(tracing::Level::WARN) {
        for entry in entries {
            tracing::warn!("{entry}");
        }
    } else {
        let mut joined = String::with_capacity(entries.iter().map(|s| s.len() + 1).sum());
        for entry in entries {
            joined.push_str(entry);
            joined.push('\n');
        }
        eprint!("{joined}");
    }
}

struct StackRecord {
    id: u32,
    name: String,
    start: usize,
    priority: (i32, i32),
    frames: Vec<u64>,
}

impl StackRecord {
    fn format_entry(&self) -> String {
        use std::fmt::Write as _;
        let (priority, base) = self.priority;
        let mut text = format!(
            "  thread {} \"{}\" start {} priority {priority} (base {base})",
            self.id,
            self.name,
            locate(self.start)
        );
        for (i, &pc) in self.frames.iter().enumerate() {
            let _ = write!(text, "\n    #{i:<2} {}", locate(pc as usize));
        }
        text
    }
}

const KILL_BYTES: usize = 256 << 10;
const KILL_END_BYTES: usize = 256;
const KILL_WAIT: Duration = Duration::from_secs(5);
const NAME_CHARS: usize = 64;

fn plain_name(name: &str) -> String {
    let file = name.rsplit(['\\', '/']).next().unwrap_or(name);
    file.chars()
        .take(NAME_CHARS)
        .map(|c| if c.is_control() { '?' } else { c })
        .collect()
}

/// Deduplicated, byte-bounded stack listing for crash/watchdog dumps (`B-06`).
struct Listing {
    room: usize,
    seen: HashMap<Vec<u64>, usize>,
    alike: Vec<(u32, Vec<String>)>,
    left_out: usize,
}

impl Listing {
    fn new(room: usize) -> Self {
        Self {
            room: room.saturating_sub(KILL_END_BYTES),
            seen: HashMap::new(),
            alike: Vec::new(),
            left_out: 0,
        }
    }

    fn head(&mut self, threads: usize) -> String {
        let text = format!("larp: stacks of {threads} threads as the title ends itself, each place once");
        self.room = self.room.saturating_sub(text.len() + 1);
        text
    }

    fn group(first: u32) -> String {
        format!("  where thread {first} is: ")
    }

    fn takes(&mut self, bytes: usize) -> bool {
        if bytes <= self.room {
            self.room -= bytes;
            true
        } else {
            self.left_out += 1;
            false
        }
    }

    fn add(&mut self, stack: StackRecord) -> Option<String> {
        if let Some(&at) = self.seen.get(&stack.frames) {
            let name = format!("{} \"{}\"", stack.id, stack.name);
            let (first, others) = &self.alike[at];
            let around = if others.is_empty() { Self::group(*first).len() + 1 } else { 2 };
            if self.takes(name.len() + around) {
                self.alike[at].1.push(name);
            }
            return None;
        }
        let text = stack.format_entry();
        if !self.takes(text.len() + 1) {
            return None;
        }
        if !stack.frames.is_empty() {
            self.seen.insert(stack.frames, self.alike.len());
            self.alike.push((stack.id, Vec::new()));
        }
        Some(text)
    }

    fn end(self) -> Vec<String> {
        let mut lines: Vec<String> = self
            .alike
            .into_iter()
            .filter(|(_, others)| !others.is_empty())
            .map(|(first, others)| Self::group(first) + &others.join(", "))
            .collect();
        if self.left_out != 0 {
            lines.push(format!(
                "  {} more threads left out, the list is long enough",
                self.left_out
            ));
        }
        lines
    }
}

struct AtKill {
    writer: std::sync::OnceLock<std::thread::Thread>,
    writer_id: AtomicU32,
    killer: AtomicU32,
    asked: AtomicBool,
    done: AtomicBool,
    late: AtomicBool,
}

static AT_KILL: AtKill = AtKill::new();

impl AtKill {
    const fn new() -> Self {
        Self {
            writer: std::sync::OnceLock::new(),
            writer_id: AtomicU32::new(0),
            killer: AtomicU32::new(0),
            asked: AtomicBool::new(false),
            done: AtomicBool::new(false),
            late: AtomicBool::new(false),
        }
    }

    fn write(&self, id: u32, list: impl FnOnce()) {
        struct Writing<'a>(&'a AtKill);
        impl Drop for Writing<'_> {
            fn drop(&mut self) {
                self.0.writer_id.store(0, Ordering::Relaxed);
                self.0.done.store(true, Ordering::Release);
            }
        }
        self.writer_id.store(id, Ordering::Relaxed);
        let _writing = Writing(self);
        list();
    }

    fn is_writer(&self, id: u32) -> bool {
        self.writer_id.load(Ordering::Relaxed) == id
    }

    fn wait_done(&self, most: Duration) -> bool {
        let since = Instant::now();
        while !self.done.load(Ordering::Acquire) {
            if since.elapsed() >= most {
                self.late.store(true, Ordering::Relaxed);
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        true
    }
}

/// Spawns the pre-allocated kill/watchdog stack-dumper thread before title code runs
/// so crash/hang paths never call `LoadLibrary` or contend on the loader lock (`B-06`).
pub(crate) fn prepare_at_kill() {
    if AT_KILL.writer.get().is_some() {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("larp-kill-stacks".into())
        .spawn(|| {
            let mut copy = vec![0u8; COPY_BYTES + COPY_SLACK];
            while !AT_KILL.asked.load(Ordering::Acquire) {
                std::thread::park();
            }
            // SAFETY: plain thread ID query.
            AT_KILL.write(unsafe { GetCurrentThreadId() }, || write_at_kill(&mut copy));
        });
    match spawned {
        Ok(writer) => {
            let _ = AT_KILL.writer.set(writer.thread().clone());
        }
        Err(e) => tracing::warn!(error = %e, "stacks: failed to pre-spawn watchdog dumper"),
    }
}

/// Wakes the pre-spawned stack dumper and waits up to [`KILL_WAIT`].
pub(crate) fn dump_at_kill() {
    let Some(writer) = AT_KILL.writer.get() else {
        dump_stacks();
        return;
    };
    // SAFETY: plain thread ID query.
    AT_KILL.killer.store(unsafe { GetCurrentThreadId() }, Ordering::Relaxed);
    AT_KILL.asked.store(true, Ordering::Release);
    writer.unpark();
    AT_KILL.wait_done(KILL_WAIT);
}

fn write_at_kill(copy: &mut Vec<u8>) {
    let since = Instant::now();
    let killer = AT_KILL.killer.load(Ordering::Relaxed);
    // SAFETY: plain thread ID query.
    let me = unsafe { GetCurrentThreadId() };
    let ids: Vec<u32> = crate::process_thread_ids()
        .into_iter()
        .filter(|&id| id != killer && id != me)
        .collect();
    let watchdog = Watchdog::start();
    let mut listing = Listing::new(KILL_BYTES);
    let mut entries = Vec::with_capacity(ids.len() + 2);
    entries.push(listing.head(ids.len()));
    for id in ids {
        if AT_KILL.late.load(Ordering::Relaxed) {
            entries.push(format!(
                "larp: stacks: cut off, they took more than {} s",
                KILL_WAIT.as_secs()
            ));
            emit_stack_entries(&entries);
            return;
        }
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
        let (frames, priority) = frames_of(thread, copy, watchdog.as_ref());
        let stack = StackRecord {
            id,
            name: name_of(thread),
            start: start_of(thread),
            priority,
            frames,
        };
        // SAFETY: we opened it.
        unsafe { CloseHandle(thread) };
        if let Some(text) = listing.add(stack) {
            entries.push(text);
        }
    }
    drop(watchdog);
    entries.extend(listing.end());
    entries.push(format!("larp: stacks: done in {} ms", since.elapsed().as_millis()));
    emit_stack_entries(&entries);
}

pub(crate) fn writing_at_kill() -> bool {
    // SAFETY: plain thread ID query.
    AT_KILL.is_writer(unsafe { GetCurrentThreadId() })
}

pub(crate) fn give_up_at_kill() -> ! {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        tracing::warn!("larp: stacks: cut off, a stack could not be read");
    }
    AT_KILL.done.store(true, Ordering::Release);
    loop {
        std::thread::park();
    }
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
        plain_name(&text)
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

    fn make_record(id: u32, name: &str, frames: &[u64]) -> StackRecord {
        StackRecord {
            id,
            name: name.into(),
            start: 0,
            priority: (8, 0),
            frames: frames.to_vec(),
        }
    }

    #[test]
    fn listing_deduplicates_matching_stacks_and_bounds_output() {
        let mut listing = Listing::new(10_000);
        let main = listing.add(make_record(1, "main", &[0x10, 0x20])).unwrap();
        assert!(main.contains("thread 1 \"main\""));
        assert!(listing.add(make_record(2, "worker", &[0x10, 0x30])).is_some());
        assert_eq!(listing.add(make_record(3, "idle", &[0x10, 0x20])), None);
        // Empty stacks never collapse into each other.
        assert!(listing.add(make_record(4, "", &[])).is_some());
        assert!(listing.add(make_record(5, "", &[])).is_some());
        assert_eq!(listing.add(make_record(6, "idle", &[0x10, 0x20])), None);
        assert_eq!(listing.end(), ["  where thread 1 is: 3 \"idle\", 6 \"idle\""]);

        let mut capped = Listing::new(900);
        let _ = capped.head(50);
        for id in 0..50u32 {
            let _ = capped.add(make_record(id, "t", &[u64::from(id) + 1, 2, 3]));
        }
        let tail = capped.end();
        assert!(tail.iter().any(|l| l.contains("more threads left out")));
    }

    #[test]
    fn plain_name_and_at_kill_timeout_behave_safely() {
        assert_eq!(plain_name("larp-relay"), "larp-relay");
        assert_eq!(plain_name("C:\\Users\\Alice\\tool.exe"), "tool.exe");
        assert_eq!(plain_name("a\nb"), "a?b");
        assert_eq!(plain_name(&"x".repeat(200)).len(), NAME_CHARS);

        let at_kill = AtKill::new();
        assert!(!at_kill.is_writer(7));
        at_kill.write(7, || assert!(at_kill.is_writer(7) && !at_kill.is_writer(8)));
        assert!(!at_kill.is_writer(7) && at_kill.wait_done(Duration::ZERO));

        let stalled = AtKill::new();
        assert!(!stalled.wait_done(Duration::from_millis(1)));
        assert!(stalled.late.load(Ordering::Relaxed));
        stalled.done.store(true, Ordering::Release);
        assert!(stalled.wait_done(Duration::ZERO));
    }
}
