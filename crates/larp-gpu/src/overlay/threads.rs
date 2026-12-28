//! 1 Hz busiest-thread & process CPU% sampler for the F9 Full overlay
//! (ported from `04-jaxe`, GPL-3.0-or-later). Spawns only while the Full
//! overlay is shown; zero runtime cost when hidden.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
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
static HB_EPOCH: OnceLock<Instant> = OnceLock::new();
static LAST_FRAME_HB_MS: AtomicU64 = AtomicU64::new(0);
static LAST_SAMPLER_HB_MS: AtomicU64 = AtomicU64::new(0);
static LAST_PSO_DONE: AtomicU64 = AtomicU64::new(0);
static LAST_PSO_PROGRESS_MS: AtomicU64 = AtomicU64::new(0);

/// Health status for one live F9 subsystem heartbeat pill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeartbeatState {
    Idle,
    Ok,
    Warn,
    Stall,
}

impl HeartbeatState {
    /// Whipped ButterCream status color (`#6EE7A8` OK / `#F5B942` Warn / `#F26D7D` Stall).
    #[inline]
    pub(super) const fn color(self, pal: &super::OverlayPalette) -> [u8; 3] {
        match self {
            Self::Idle => [140, 120, 104], // Cinnamon Mist
            Self::Ok => pal.ok,            // Mint Pass (#6EE7A8)
            Self::Warn => pal.warn,        // Caramel Warn (#F5B942)
            Self::Stall => pal.danger,     // Cherry Glaze (#F26D7D)
        }
    }
}

/// Fixed-size zero-alloc snapshot of one live subsystem heartbeat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Heartbeat {
    pub(super) label: &'static str,
    pub(super) state: HeartbeatState,
    pub(super) age_ms: u64,
}

#[inline]
fn hb_now_ms() -> u64 {
    HB_EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Records a title frame present on the hot path (single relaxed atomic store, no mutex).
#[inline]
pub(super) fn note_frame_heartbeat() {
    LAST_FRAME_HB_MS.store(hb_now_ms().max(1), Ordering::Relaxed);
}

#[inline]
fn note_sampler_heartbeat() {
    LAST_SAMPLER_HB_MS.store(hb_now_ms().max(1), Ordering::Relaxed);
}

#[inline]
fn evaluate_age(last_ms: u64, now_ms: u64, warn_ms: u64, stall_ms: u64) -> (HeartbeatState, u64) {
    if last_ms == 0 {
        return (HeartbeatState::Idle, 0);
    }
    let age = now_ms.saturating_sub(last_ms);
    let state = if age > stall_ms {
        HeartbeatState::Stall
    } else if age > warn_ms {
        HeartbeatState::Warn
    } else {
        HeartbeatState::Ok
    };
    (state, age)
}

fn evaluate_heartbeats(
    now_ms: u64,
    last_frame_ms: u64,
    relay: crate::relaywatch::RelayStatus,
    copied_mb: Option<f32>,
    prep_ms: Option<f32>,
    pso_counts: [u64; 4],
    last_pso_progress_ms: u64,
    last_sampler_ms: u64,
) -> [Heartbeat; 5] {
    let (frame_state, frame_age) = evaluate_age(last_frame_ms, now_ms, 250, 2_000);
    let (submit_state, submit_age) = if relay.submitted == 0 {
        (HeartbeatState::Idle, 0)
    } else if relay.stalled {
        (HeartbeatState::Stall, relay.stalled_ms)
    } else if relay.backlog > 0 && relay.stalled_ms >= 250 {
        (HeartbeatState::Warn, relay.stalled_ms)
    } else {
        (HeartbeatState::Ok, relay.stalled_ms)
    };
    let (copy_state, copy_age) = match (copied_mb, prep_ms) {
        (None, None) => (HeartbeatState::Idle, 0),
        (_, Some(p)) if p.is_finite() && p >= 25.0 => (HeartbeatState::Stall, p.max(0.0).round() as u64),
        (_, Some(p)) if p.is_finite() && p >= 10.0 => (HeartbeatState::Warn, p.max(0.0).round() as u64),
        (_, Some(p)) if p.is_finite() => (HeartbeatState::Ok, p.max(0.0).round() as u64),
        (Some(_), _) => (HeartbeatState::Ok, 0),
        (None, Some(_)) => (HeartbeatState::Idle, 0),
    };
    let [made, loaded, making, waiting] = pso_counts;
    let done = made.saturating_add(loaded);
    let (pso_state, pso_age) = if done == 0 && making == 0 && waiting == 0 {
        (HeartbeatState::Idle, 0)
    } else if waiting == 0 {
        (HeartbeatState::Ok, 0)
    } else {
        let age = if last_pso_progress_ms == 0 {
            0
        } else {
            now_ms.saturating_sub(last_pso_progress_ms)
        };
        let state = if age >= 5_000 {
            HeartbeatState::Stall
        } else {
            HeartbeatState::Warn
        };
        (state, age)
    };
    let (poll_state, poll_age) = evaluate_age(last_sampler_ms, now_ms, 2_500, 6_000);
    [
        Heartbeat { label: "Frame", state: frame_state, age_ms: frame_age },
        Heartbeat { label: "Submit", state: submit_state, age_ms: submit_age },
        Heartbeat { label: "Copy", state: copy_state, age_ms: copy_age },
        Heartbeat { label: "PSO", state: pso_state, age_ms: pso_age },
        Heartbeat { label: "Poll", state: poll_state, age_ms: poll_age },
    ]
}

/// Returns zero-alloc live subsystem heartbeats from relaxed atomic timestamps.
pub(super) fn heartbeats(
    copied_mb: Option<f32>,
    prep_ms: Option<f32>,
    pso_counts: [u64; 4],
) -> [Heartbeat; 5] {
    let now = hb_now_ms().max(1);
    let done = pso_counts[0].saturating_add(pso_counts[1]);
    let prev_done = LAST_PSO_DONE.load(Ordering::Relaxed);
    if done != prev_done {
        LAST_PSO_DONE.store(done, Ordering::Relaxed);
        LAST_PSO_PROGRESS_MS.store(now, Ordering::Relaxed);
    } else if LAST_PSO_PROGRESS_MS.load(Ordering::Relaxed) == 0
        && (pso_counts[2] > 0 || pso_counts[3] > 0)
    {
        LAST_PSO_PROGRESS_MS.store(now, Ordering::Relaxed);
    }
    evaluate_heartbeats(
        now,
        LAST_FRAME_HB_MS.load(Ordering::Relaxed),
        crate::relaywatch::status(crate::relaywatch::DEFAULT_STALL_MS),
        copied_mb,
        prep_ms,
        pso_counts,
        LAST_PSO_PROGRESS_MS.load(Ordering::Relaxed),
        LAST_SAMPLER_HB_MS.load(Ordering::Relaxed),
    )
}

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
            note_sampler_heartbeat();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heartbeats_classify_idle_ok_warn_stall_with_buttercream_tokens() {
        let pal = super::super::OverlayPalette::BUTTERCREAM;
        assert_eq!(HeartbeatState::Ok.color(&pal), [0x6E, 0xE7, 0xA8]);
        assert_eq!(HeartbeatState::Warn.color(&pal), [0xF5, 0xB9, 0x42]);
        assert_eq!(HeartbeatState::Stall.color(&pal), [0xF2, 0x6D, 0x7D]);

        let idle_relay = crate::relaywatch::evaluate(0, 0, 0, 0, 0, 10_000, 5_000);
        let idle = evaluate_heartbeats(10_000, 0, idle_relay, None, None, [0; 4], 0, 0);
        assert!(idle.iter().all(|h| h.state == HeartbeatState::Idle));

        let ok_relay = crate::relaywatch::evaluate(20, 20, 2, 9_900, 9_950, 10_000, 5_000);
        let ok = evaluate_heartbeats(10_000, 9_980, ok_relay, Some(12.0), Some(3.0), [100, 50, 0, 0], 9_000, 9_500);
        assert!(ok.iter().all(|h| h.state == HeartbeatState::Ok));
        assert_eq!(ok[0].age_ms, 20);
        assert_eq!(ok[2].age_ms, 3);

        let warn_relay = crate::relaywatch::evaluate(21, 20, 2, 9_500, 9_500, 10_000, 5_000);
        let warn = evaluate_heartbeats(10_000, 9_200, warn_relay, Some(30.0), Some(14.0), [100, 50, 2, 4], 9_000, 6_500);
        assert!(warn.iter().all(|h| h.state == HeartbeatState::Warn));

        let stall_relay = crate::relaywatch::evaluate(22, 20, 2, 4_000, 4_000, 10_000, 5_000);
        let stall = evaluate_heartbeats(10_000, 7_000, stall_relay, Some(80.0), Some(30.0), [100, 50, 1, 8], 4_000, 2_000);
        assert!(stall.iter().all(|h| h.state == HeartbeatState::Stall));
    }
}
