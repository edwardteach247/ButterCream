//! 1 Hz busiest-thread & process CPU% sampler for the F9 Full overlay
//! (ported from `04-jaxe`, GPL-3.0-or-later). Spawns only while the Full
//! overlay is shown; zero runtime cost when hidden.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetProcessTimes, GetThreadDescription, GetThreadTimes,
    OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
};

const SHOWN: usize = 3;
const TH32CS_SNAPTHREAD: u32 = 0x0000_0004;

#[repr(C)]
struct ThreadEntry32 {
    dw_size: u32,
    cnt_usage: u32,
    th32_thread_id: u32,
    th32_owner_process_id: u32,
    tp_base_pri: i32,
    tp_delta_pri: i32,
    dw_flags: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, process_id: u32) -> HANDLE;
    fn Thread32First(snapshot: HANDLE, entry: *mut ThreadEntry32) -> i32;
    fn Thread32Next(snapshot: HANDLE, entry: *mut ThreadEntry32) -> i32;
}

#[derive(Clone)]
pub(crate) struct Busy {
    pub(crate) id: u32,
    pub(crate) name: String,
    pub(crate) percent: f32,
}

#[derive(Clone, Default)]
pub(crate) struct Figures {
    pub(crate) process: f32,
    pub(crate) top: Vec<Busy>,
    pub(crate) submitter: Option<Busy>,
}

static LAST: Mutex<Option<Figures>> = Mutex::new(None);
static RUNNING: AtomicBool = AtomicBool::new(false);
static SUBMITTER: AtomicU32 = AtomicU32::new(0);

pub(crate) fn submitter_is(thread: u32) {
    if SUBMITTER.load(Ordering::Relaxed) != thread {
        SUBMITTER.store(thread, Ordering::Relaxed);
    }
}

pub(crate) fn figures(shown: fn() -> bool) -> Option<Figures> {
    // Win #004: never spawn the Toolhelp32 sampler during automated benchmarks
    // (`LARP_BENCH=1`) where no human is viewing the F9 per-thread breakdown.
    if crate::bench_ipc::is_active() {
        return None;
    }
    if RUNNING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        let spawned = std::thread::Builder::new()
            .name("larp-f9-threads".into())
            .spawn(move || run(shown));
        if spawned.is_err() {
            RUNNING.store(false, Ordering::Release);
        }
    }
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn run(shown: fn() -> bool) {
    // Keep interactive F9 thread sampling at LOWEST priority so it never
    // preempts render/recording threads on P-cores.
    unsafe {
        windows_sys::Win32::System::Threading::SetThreadPriority(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            windows_sys::Win32::System::Threading::THREAD_PRIORITY_LOWEST,
        );
    }
    let mut sampler = Sampler::default();
    loop {
        while shown() {
            let figures = sampler.sample();
            *LAST.lock().unwrap_or_else(|e| e.into_inner()) = figures;
            std::thread::sleep(Duration::from_secs(1));
        }
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = None;
        RUNNING.store(false, Ordering::Release);
        if !shown()
            || RUNNING
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
        {
            return;
        }
        sampler = Sampler::default();
    }
}

#[derive(Default)]
struct Sampler {
    times: HashMap<u32, u64>,
    handles: HashMap<u32, usize>,
    last_enum: Option<Instant>,
    process: u64,
    at: Option<Instant>,
}

impl Drop for Sampler {
    fn drop(&mut self) {
        for (_, raw) in self.handles.drain() {
            // SAFETY: owned thread handles opened with `OpenThread`.
            unsafe { CloseHandle(raw as HANDLE) };
        }
    }
}

impl Sampler {
    fn sample(&mut self) -> Option<Figures> {
        let now = Instant::now();
        // Only run full-system `CreateToolhelp32Snapshot` once every 5 seconds
        // (5x less kernel process-list lock pressure); read cached `HANDLE`s in between.
        let need_enum = self
            .last_enum
            .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(5));
        if need_enum {
            refresh_thread_handles(&mut self.handles);
            self.last_enum = Some(now);
        }
        let mut threads = Vec::with_capacity(self.handles.len());
        let mut dead = Vec::new();
        for (&id, &raw) in &self.handles {
            if let Some(time) = unsafe { thread_time(raw as HANDLE) } {
                threads.push((id, time));
            } else {
                dead.push(id);
            }
        }
        for id in dead {
            if let Some(raw) = self.handles.remove(&id) {
                unsafe { CloseHandle(raw as HANDLE) };
            }
        }
        let process = process_time();
        let before = std::mem::replace(&mut self.times, threads.iter().copied().collect());
        let process_before = std::mem::replace(&mut self.process, process);
        let at = self.at.replace(now)?;
        let wall = now.duration_since(at).as_nanos() as f64 / 100.0;
        if wall <= 0.0 {
            return None;
        }
        let percent = |used: u64| (used as f64 / wall * 100.0) as f32;
        let mut busy: Vec<(u32, f32)> = threads
            .iter()
            .filter_map(|&(id, time)| {
                before
                    .get(&id)
                    .map(|&was| (id, percent(time.saturating_sub(was))))
            })
            .collect();
        busy.sort_by(|a, b| b.1.total_cmp(&a.1));
        let submitter_id = SUBMITTER.load(Ordering::Relaxed);
        let named = |(id, percent): (u32, f32)| Busy {
            id,
            name: label(id, submitter_id),
            percent,
        };
        let top: Vec<Busy> = busy.iter().take(SHOWN).map(|&b| named(b)).collect();
        let submitter = (submitter_id != 0)
            .then(|| busy.iter().find(|b| b.0 == submitter_id).map(|&b| named(b)))
            .flatten();
        let processors = std::thread::available_parallelism().map_or(1, |n| n.get()) as f32;
        Some(Figures {
            process: percent(process.saturating_sub(process_before)) / processors,
            top,
            submitter,
        })
    }
}

fn label(id: u32, submitter: u32) -> String {
    if id == submitter {
        return "larp submit".to_owned();
    }
    let name = name_of(id);
    if name.trim().is_empty() {
        format!("tid {id}")
    } else {
        name
    }
}

fn refresh_thread_handles(handles: &mut HashMap<u32, usize>) {
    let mut seen = std::collections::HashSet::with_capacity(handles.len().max(64));
    // SAFETY: standard Toolhelp32 snapshot closed before return.
    unsafe {
        let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snapshot == INVALID_HANDLE_VALUE {
            return;
        }
        let me = GetCurrentProcessId();
        let mut entry: ThreadEntry32 = std::mem::zeroed();
        entry.dw_size = size_of::<ThreadEntry32>() as u32;
        let mut more = Thread32First(snapshot, &mut entry) != 0;
        while more {
            if entry.th32_owner_process_id == me {
                let tid = entry.th32_thread_id;
                seen.insert(tid);
                if let std::collections::hash_map::Entry::Vacant(slot) = handles.entry(tid) {
                    let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
                    if !handle.is_null() {
                        slot.insert(handle as usize);
                    }
                }
            }
            more = Thread32Next(snapshot, &mut entry) != 0;
        }
        CloseHandle(snapshot);
    }
    handles.retain(|tid, raw| {
        if seen.contains(tid) {
            true
        } else {
            unsafe { CloseHandle(*raw as HANDLE) };
            false
        }
    });
}

unsafe fn thread_time(handle: HANDLE) -> Option<u64> {
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: caller's thread handle with query permission.
    (unsafe { GetThreadTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) } != 0)
        .then(|| ticks(kernel) + ticks(user))
}

fn process_time() -> u64 {
    let zero = FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    // SAFETY: current process pseudo-handle.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    } != 0;
    if ok { ticks(kernel) + ticks(user) } else { 0 }
}

fn ticks(t: FILETIME) -> u64 {
    (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime)
}

fn name_of(thread: u32) -> String {
    // SAFETY: opens and closes limited thread handle; frees `LocalFree` buffer.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, thread);
        if handle.is_null() {
            return String::new();
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        let mut name = String::new();
        if GetThreadDescription(handle, &mut text) >= 0 && !text.is_null() {
            let mut n = 0;
            while n < 256 && *text.add(n) != 0 {
                n += 1;
            }
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            windows_sys::Win32::Foundation::LocalFree(text.cast());
        }
        CloseHandle(handle);
        name
    }
}
