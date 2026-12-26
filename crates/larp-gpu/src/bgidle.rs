//! `LARP_D3D_BG_IDLE` (on by default only when the runtime refused to switch
//! its background shader work off, `crate::background`; `=0` off, `=1` on
//! whatever the runtime said, `=driver` also the driver compiler's unnamed
//! threads): the graphics driver's background compile threads are set to
//! idle priority, with dynamic priority boost disabled, EcoQoS enabled, and
//! affinity capped via `LARP_D3D_BG_CORES` (default `2` highest logical
//! processors on `>= 8` logical CPUs, `1` on `>= 4`, else unpinned; `0`/`all`
//! disables pinning).
//!
//! Ported from `05-larp-dilih` `fc49d61` (credit `cRxw21`, GPL-3.0-or-later).

use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree, STILL_ACTIVE};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetExitCodeThread,
    GetProcessAffinityMask, GetThreadDescription, GetThreadPriority, OpenThread, SetThreadAffinityMask,
    SetThreadInformation, SetThreadPriority, SetThreadPriorityBoost, THREAD_POWER_THROTTLING_CURRENT_VERSION,
    THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_IDLE,
    THREAD_PRIORITY_NORMAL, THREAD_QUERY_INFORMATION, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION, ThreadPowerThrottling,
};

/// Seconds after the device was made at which new threads are looked for via
/// `CreateToolhelp32Snapshot` (and every `60 s` thereafter).
const PASSES_S: [u64; 15] = [0, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600];

/// Snapshot discovery cadence once [`PASSES_S`] finishes.
const TAIL_SCAN_INTERVAL_S: u64 = 60;

/// Stage 0 counter: periodic sweeps deferred because a pipeline wait/boost was active.
static DEFERRED_FOR_WAIT: AtomicU64 = AtomicU64::new(0);
/// Stage 0 counter: Streamline `nv.sl.dlss_g.thread.flip-tracker` quieted while FG is off (`W20C-5`).
static FLIP_TRACKER_QUIETED: AtomicU64 = AtomicU64::new(0);

/// Streamline frame-generation flip-tracker spin thread name (`W20C-5`).
const FLIP_TRACKER_THREAD: &str = "nv.sl.dlss_g.thread.flip-tracker";

/// Whether `name` is Streamline's DLSS-G flip-tracker thread.
pub(crate) fn is_flip_tracker_name(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case(FLIP_TRACKER_THREAD)
}

/// Whether a thread should be quieted as an idle FG flip-tracker spin thread.
#[inline]
fn should_quiet_flip_tracker(name: &str, fg_active: bool) -> bool {
    !fg_active && is_flip_tracker_name(name)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlipTrackerAction {
    Ignore,
    KeepClamped,
    Quiet,
    Restore,
}

#[inline]
const fn flip_tracker_action(
    is_flip_tracker: bool,
    fg_active: bool,
    currently_quieted: bool,
) -> FlipTrackerAction {
    if !is_flip_tracker {
        return FlipTrackerAction::Ignore;
    }
    if fg_active {
        if currently_quieted {
            FlipTrackerAction::Restore
        } else {
            FlipTrackerAction::Ignore
        }
    } else if currently_quieted {
        FlipTrackerAction::KeepClamped
    } else {
        FlipTrackerAction::Quiet
    }
}

#[inline]
const fn eco_qos_state(enabled: bool) -> THREAD_POWER_THROTTLING_STATE {
    THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: if enabled {
            THREAD_POWER_THROTTLING_EXECUTION_SPEED
        } else {
            0
        },
    }
}

#[inline]
fn streamline_fg_active() -> bool {
    crate::slfg::generating() > 0 || crate::slfg::asked_per_frame() > 0
}

#[inline]
fn should_defer_clamp(fix_enabled: bool, wait_active: bool) -> bool {
    fix_enabled && wait_active
}

/// Returns `Some(new_count)` when `bgidle` must skip clamping & scanning so it
/// never re-lowers `D3D Background Thread`s while a foreground thread waits.
#[inline]
fn maybe_defer_for_wait(fix_enabled: bool, wait_active: bool, counter: &AtomicU64) -> Option<u64> {
    if should_defer_clamp(fix_enabled, wait_active) {
        Some(counter.fetch_add(1, Ordering::Relaxed) + 1)
    } else {
        None
    }
}

/// Minimum seconds between steady-state re-lower summary logs.
const RELOWER_LOG_INTERVAL_S: u64 = 30;

/// The driver modules whose unnamed threads `=driver` lowers too (`WL3-M3`).
const COMPILERS: &[&str] = &["nvgpucomp64.dll", "amdxc64.dll"];

/// What is lowered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wanted {
    Off,
    /// The threads named as the runtime's background threads.
    Named,
    /// Those, and the unnamed threads begun in a driver compiler ([`COMPILERS`]).
    NamedAndCompiler,
}

/// What `LARP_D3D_BG_IDLE` (`value`, `None` unset) asks for, when the
/// runtime's background work `still_runs` (the call was refused or missing).
pub(crate) fn wanted(still_runs: bool, value: Option<&OsStr>) -> Wanted {
    let Some(value) = value else {
        return if still_runs { Wanted::Named } else { Wanted::Off };
    };
    let s = value.to_string_lossy();
    let t = s.trim();
    if t.eq_ignore_ascii_case("driver") {
        return Wanted::NamedAndCompiler;
    }
    if t.is_empty()
        || t == "0"
        || t.eq_ignore_ascii_case("off")
        || t.eq_ignore_ascii_case("false")
        || t.eq_ignore_ascii_case("no")
    {
        Wanted::Off
    } else {
        Wanted::Named
    }
}

/// Parses `LARP_D3D_BG_CORES`: `None` uses [`default_bg_cores`], `Some(0)`
/// disables affinity pinning (`0` or `all`), and `Some(n)` pins to the highest
/// `n` logical processors in the process affinity mask.
pub(crate) fn parse_bg_cores(value: Option<&OsStr>) -> Option<usize> {
    let value = value?;
    let s = value.to_string_lossy();
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("all") {
        return Some(0);
    }
    if let Ok(n) = t.parse::<usize>() {
        return Some(n);
    }
    tracing::warn!(value = t, "LARP_D3D_BG_CORES: expected non-negative integer or 'all'; using default");
    None
}

/// Default logical-processor cap for background compile threads given `avail`
/// set bits in the process affinity mask (`V7-A2`: tightened to `1` on `>= 4`
/// CPUs so non-DevMode `nvgpucomp64` background threads stay capped to a single
/// core; `LARP_D3D_BG_CORES=<N|all|0>` overrides for A/B).
#[inline]
pub(crate) fn default_bg_cores(avail: usize) -> usize {
    if avail >= 4 {
        1
    } else {
        0
    }
}

/// Picks a mask containing the highest `wanted_cores` set bits of
/// `process_mask`, or `None` (unpinned, fail-closed) when `wanted_cores == 0`,
/// `process_mask == 0`, or `wanted_cores >= process_mask.count_ones()`.
pub(crate) fn pick_bg_affinity_mask(process_mask: usize, wanted_cores: usize) -> Option<usize> {
    let avail = process_mask.count_ones() as usize;
    if wanted_cores == 0 || avail == 0 || wanted_cores >= avail {
        return None;
    }
    let mut remaining = process_mask;
    let mut picked = 0usize;
    for _ in 0..wanted_cores {
        let bit = 1usize << (usize::BITS - 1 - remaining.leading_zeros());
        picked |= bit;
        remaining &= !bit;
    }
    Some(picked)
}

/// Cached-handle poll cadence: `1 s` for the first `120 s`, `2 s` thereafter.
#[inline]
fn poll_interval_s(elapsed_s: u64) -> u64 {
    if elapsed_s < 120 { 1 } else { 2 }
}

/// Advances `pass_idx` past `elapsed_s` and returns the next snapshot timestamp
/// without generating a catch-up burst after process suspend or pause.
fn next_scan_after(pass_idx: &mut usize, elapsed_s: u64) -> Duration {
    let last = PASSES_S[PASSES_S.len() - 1];
    *pass_idx += 1;
    while *pass_idx < PASSES_S.len() && PASSES_S[*pass_idx] <= elapsed_s {
        *pass_idx += 1;
    }
    let target_s = if *pass_idx < PASSES_S.len() {
        PASSES_S[*pass_idx]
    } else {
        let extra = (*pass_idx - PASSES_S.len() + 1) as u64;
        let candidate = last.saturating_add(extra.saturating_mul(TAIL_SCAN_INTERVAL_S));
        if candidate > elapsed_s {
            candidate
        } else {
            let steps = (elapsed_s - last) / TAIL_SCAN_INTERVAL_S + 1;
            *pass_idx = PASSES_S.len() - 1 + steps as usize;
            last.saturating_add(steps.saturating_mul(TAIL_SCAN_INTERVAL_S))
        }
    };
    Duration::from_secs(target_s)
}

/// Whether a thread's description names one of the runtime's background
/// threads ("D3D Background Thread", "D3D12 Background ..."), and not one of
/// larp's own.
pub(crate) fn is_background_name(name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    !name.starts_with("larp") && name.contains("d3d") && name.contains("background")
}

/// Whether `module` (a path or a file name) is one of [`COMPILERS`].
pub(crate) fn is_compiler_module(module: &str) -> bool {
    let file = module.rsplit(['\\', '/']).next().unwrap_or(module);
    COMPILERS.iter().any(|c| file.eq_ignore_ascii_case(c))
}

/// Starts the background monitor, if [`wanted`]; called once the device is made.
pub(crate) fn start(still_runs: bool) {
    let wanted = wanted(still_runs, std::env::var_os("LARP_D3D_BG_IDLE").as_deref());
    if wanted == Wanted::Off {
        if still_runs {
            tracing::info!("LARP_D3D_BG_IDLE=0: the driver's background compile threads keep their priority");
        }
        return;
    }
    tracing::info!(
        ?wanted,
        "LARP_D3D_BG_IDLE: the driver's background compile threads go to idle priority with EcoQoS and affinity cap (enable Windows Developer Mode to disable them at the D3D12 runtime; LARP_D3D_BG_IDLE=0 turns this fallback off)"
    );
    if let Err(e) = std::thread::Builder::new()
        .name("larp-d3d-bg-idle".into())
        .spawn(move || run(wanted))
    {
        tracing::warn!("LARP_D3D_BG_IDLE: the thread could not start: {e}");
    }
}

/// Owned Win32 thread handle closed automatically on drop.
struct ThreadHandle(HANDLE);

impl Drop for ThreadHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: owned handle returned by `OpenThread`.
            unsafe { CloseHandle(self.0) };
        }
    }
}

struct Tracked {
    tid: u32,
    handle: ThreadHandle,
    name: String,
    module: String,
    flip_tracker: bool,
    quieted: bool,
}

fn open_thread(tid: u32) -> Option<ThreadHandle> {
    const FULL: u32 = THREAD_SET_INFORMATION
        | THREAD_SET_LIMITED_INFORMATION
        | THREAD_QUERY_INFORMATION
        | THREAD_QUERY_LIMITED_INFORMATION;
    const LIMITED: u32 =
        THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION;
    // SAFETY: thread belongs to the current process; wrapped in `ThreadHandle` which calls `CloseHandle`.
    let handle = unsafe {
        let h = OpenThread(FULL, 0, tid);
        if h.is_null() { OpenThread(LIMITED, 0, tid) } else { h }
    };
    (!handle.is_null() && handle != INVALID_HANDLE_VALUE).then_some(ThreadHandle(handle))
}

fn is_thread_alive(handle: HANDLE) -> bool {
    let mut code = 0u32;
    // SAFETY: open thread handle with query rights.
    unsafe { GetExitCodeThread(handle, &mut code) != 0 && code == STILL_ACTIVE as u32 }
}

fn set_eco_qos(handle: HANDLE, enabled: bool) -> bool {
    let state = eco_qos_state(enabled);
    // SAFETY: open thread handle; `state` is initialized and valid for the duration of the call.
    unsafe {
        SetThreadInformation(
            handle,
            ThreadPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        ) != 0
    }
}

fn enable_eco_qos(handle: HANDLE) -> bool {
    set_eco_qos(handle, true)
}

fn disable_eco_qos(handle: HANDLE) -> bool {
    set_eco_qos(handle, false)
}

fn apply_affinity(handle: HANDLE, mask: usize) -> bool {
    // SAFETY: open thread handle and subset mask derived from `GetProcessAffinityMask`.
    unsafe { SetThreadAffinityMask(handle, mask) != 0 }
}

fn current_process_affinity_mask() -> Option<usize> {
    let mut process_mask = 0usize;
    let mut system_mask = 0usize;
    // SAFETY: current-process pseudo-handle and writable out pointers.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) } == 0 {
        return None;
    }
    (process_mask != 0).then_some(process_mask)
}

fn resolve_affinity_mask(value: Option<&OsStr>, process_mask: Option<usize>) -> Option<usize> {
    let parsed = parse_bg_cores(value);
    if parsed == Some(0) {
        return None;
    }
    let process_mask = process_mask?;
    let wanted_cores = parsed.unwrap_or_else(|| default_bg_cores(process_mask.count_ones() as usize));
    pick_bg_affinity_mask(process_mask, wanted_cores)
}

fn run(wanted: Wanted) {
    // Keep the monitor thread itself at idle priority with dynamic boost disabled.
    // SAFETY: current-thread pseudo-handle.
    unsafe {
        let me = GetCurrentThread();
        let _ = SetThreadPriority(me, THREAD_PRIORITY_IDLE);
        let _ = SetThreadPriorityBoost(me, 1);
    }

    let process_mask = current_process_affinity_mask();
    let affinity_mask = resolve_affinity_mask(std::env::var_os("LARP_D3D_BG_CORES").as_deref(), process_mask);
    let affinity_label = affinity_mask.map_or_else(|| "none".to_owned(), |m| format!("{m:#x}"));

    let began = Instant::now();
    let mut tracked: Vec<Tracked> = Vec::new();
    let mut pass_idx = 0usize;
    let mut next_scan = Duration::from_secs(PASSES_S[0]);
    let mut next_poll = Duration::ZERO;
    let mut pending_relowered = 0usize;
    let mut last_relower_log: Option<Instant> = None;
    let mut deferred_active = false;
    let mut last_defer_log: Option<Instant> = None;

    loop {
        let wake = if deferred_active {
            next_poll
        } else if tracked.is_empty() {
            next_scan
        } else {
            next_scan.min(next_poll)
        };
        if let Some(wait) = wake.checked_sub(began.elapsed())
            && !wait.is_zero()
        {
            std::thread::sleep(wait);
        }

        let now = Instant::now();
        let elapsed = now.saturating_duration_since(began);
        let elapsed_s = elapsed.as_secs();
        let do_scan = elapsed >= next_scan;

        if let Some(deferred) = maybe_defer_for_wait(
            crate::pipeline::make::pipe_hitch_fix_enabled(),
            crate::pipeline::make::is_wait_active(),
            &DEFERRED_FOR_WAIT,
        ) {
            deferred_active = true;
            next_poll = elapsed + Duration::from_secs(poll_interval_s(elapsed_s));
            if deferred == 1
                || deferred.is_power_of_two()
                || last_defer_log
                    .is_none_or(|prev| now.duration_since(prev) >= Duration::from_secs(RELOWER_LOG_INTERVAL_S))
            {
                last_defer_log = Some(now);
                tracing::info!(
                    after_s = elapsed_s,
                    found = tracked.len(),
                    bgidle_deferred_for_wait = deferred,
                    "LARP_D3D_BG_IDLE: deferred clamp while pipeline wait/boost active (bgidle_deferred_for_wait)"
                );
            }
            continue;
        }
        deferred_active = false;

        tracked.retain(|t| is_thread_alive(t.handle.0));

        let fg_active = streamline_fg_active();
        let mut pass = Pass::default();
        for t in &mut tracked {
            match flip_tracker_action(t.flip_tracker, fg_active, t.quieted) {
                FlipTrackerAction::Restore => {
                    restore_thread(t.handle.0, process_mask);
                    t.quieted = false;
                }
                FlipTrackerAction::Quiet => {
                    let failed_before = pass.failed;
                    clamp_thread(t.handle.0, true, affinity_mask, &mut pass);
                    if pass.failed == failed_before {
                        FLIP_TRACKER_QUIETED.fetch_add(1, Ordering::Relaxed);
                        t.quieted = true;
                    }
                }
                FlipTrackerAction::KeepClamped => {
                    clamp_thread(t.handle.0, false, affinity_mask, &mut pass);
                }
                FlipTrackerAction::Ignore if t.flip_tracker => {}
                FlipTrackerAction::Ignore => {
                    clamp_thread(t.handle.0, false, affinity_mask, &mut pass);
                }
            }
        }

        let mut is_pass_zero = false;
        if do_scan {
            is_pass_zero = pass_idx == 0;
            scan(wanted, &mut tracked, affinity_mask, &mut pass);
            next_scan = next_scan_after(&mut pass_idx, elapsed_s);
        }
        next_poll = elapsed + Duration::from_secs(poll_interval_s(elapsed_s));

        pending_relowered += pass.relowered;
        if is_pass_zero || pass.new > 0 || pass.failed > 0 {
            let relowered = pending_relowered;
            if relowered > 0 {
                pending_relowered = 0;
                last_relower_log = Some(now);
            }
            tracing::info!(
                after_s = elapsed_s,
                found = tracked.len(),
                new = pass.new,
                lowered = pass.lowered,
                relowered,
                already_idle = pass.already,
                failed = pass.failed,
                eco_qos = pass.eco_qos,
                pinned = pass.pinned,
                affinity_mask = %affinity_label,
                bgidle_deferred_for_wait = DEFERRED_FOR_WAIT.load(Ordering::Relaxed),
                flip_tracker_quieted = FLIP_TRACKER_QUIETED.load(Ordering::Relaxed),
                bgidle_sl_flip_quieted = FLIP_TRACKER_QUIETED.load(Ordering::Relaxed),
                unnamed_compiler_threads_left = pass.compiler_left,
                threads = %summary_of(&tracked),
                "LARP_D3D_BG_IDLE: the driver's background compile threads at idle priority"
            );
        } else if pending_relowered > 0
            && last_relower_log.is_none_or(|prev| now.duration_since(prev) >= Duration::from_secs(RELOWER_LOG_INTERVAL_S))
        {
            let relowered = std::mem::take(&mut pending_relowered);
            last_relower_log = Some(now);
            tracing::info!(
                after_s = elapsed_s,
                found = tracked.len(),
                relowered,
                already_idle = pass.already,
                affinity_mask = %affinity_label,
                bgidle_deferred_for_wait = DEFERRED_FOR_WAIT.load(Ordering::Relaxed),
                flip_tracker_quieted = FLIP_TRACKER_QUIETED.load(Ordering::Relaxed),
                bgidle_sl_flip_quieted = FLIP_TRACKER_QUIETED.load(Ordering::Relaxed),
                threads = %summary_of(&tracked),
                "LARP_D3D_BG_IDLE: re-lowered background compile threads back to idle priority"
            );
        }
    }
}

#[derive(Default)]
struct Pass {
    new: usize,
    lowered: usize,
    relowered: usize,
    already: usize,
    failed: usize,
    eco_qos: usize,
    pinned: usize,
    compiler_left: usize,
}

fn format_summary<'a>(items: impl IntoIterator<Item = (&'a str, &'a str)>) -> String {
    let mut groups: Vec<(String, usize)> = Vec::new();
    for (name, module) in items {
        let key = format!("{name} ({module})");
        match groups.iter_mut().find(|g| g.0 == key) {
            Some(g) => g.1 += 1,
            None => groups.push((key, 1)),
        }
    }
    if groups.is_empty() {
        return "none".to_owned();
    }
    groups.iter().map(|(k, n)| format!("{k} x{n}")).collect::<Vec<_>>().join(", ")
}

fn summary_of(tracked: &[Tracked]) -> String {
    format_summary(tracked.iter().map(|t| (t.name.as_str(), t.module.as_str())))
}

fn thread_ids() -> Vec<u32> {
    let mut ids = Vec::new();
    // SAFETY: standard ToolHelp thread snapshot of the current process.
    let pid = unsafe { GetCurrentProcessId() };
    let snap = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0) };
    if snap == INVALID_HANDLE_VALUE || snap.is_null() {
        return ids;
    }
    let mut entry = THREADENTRY32 {
        dwSize: size_of::<THREADENTRY32>() as u32,
        ..unsafe { std::mem::zeroed() }
    };
    if unsafe { Thread32First(snap, &mut entry) } != 0 {
        loop {
            if entry.th32OwnerProcessID == pid {
                ids.push(entry.th32ThreadID);
            }
            if unsafe { Thread32Next(snap, &mut entry) } == 0 {
                break;
            }
        }
    }
    unsafe { CloseHandle(snap) };
    ids
}

fn thread_name(handle: HANDLE) -> String {
    let mut ptr: *mut u16 = std::ptr::null_mut();
    // SAFETY: `GetThreadDescription` allocates a NUL-terminated UTF-16 buffer freed via `LocalFree`.
    let hr = unsafe { GetThreadDescription(handle, &mut ptr) };
    if hr < 0 || ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    unsafe {
        while len < 512 && *ptr.add(len) != 0 {
            len += 1;
        }
    }
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(ptr, len) });
    unsafe { LocalFree(ptr.cast()) };
    s
}

fn scan(wanted: Wanted, tracked: &mut Vec<Tracked>, affinity_mask: Option<usize>, pass: &mut Pass) {
    // SAFETY: plain query.
    let me = unsafe { GetCurrentThreadId() };
    let fg_active = streamline_fg_active();
    for id in thread_ids() {
        if id == me || tracked.iter().any(|t| t.tid == id) {
            continue;
        }
        let Some(handle) = open_thread(id) else {
            continue;
        };
        let name = thread_name(handle.0);
        let (hit, flip_tracker) = if is_background_name(&name) {
            let module = start_module(handle.0).map_or_else(|| "?".to_owned(), |m| file_name(&m).to_owned());
            (Some((name, module)), false)
        } else if is_flip_tracker_name(&name) {
            let module = start_module(handle.0).map_or_else(|| "?".to_owned(), |m| file_name(&m).to_owned());
            (Some((name, module)), true)
        } else if name.is_empty() {
            let module = start_module(handle.0);
            if let Some(m) = module.filter(|m| is_compiler_module(m)) {
                if wanted == Wanted::NamedAndCompiler {
                    (Some(("unnamed".to_owned(), file_name(&m).to_owned())), false)
                } else {
                    pass.compiler_left += 1;
                    (None, false)
                }
            } else {
                (None, false)
            }
        } else {
            (None, false)
        };
        if let Some((name, module)) = hit {
            let quieted = if flip_tracker {
                if should_quiet_flip_tracker(&name, fg_active) {
                    let failed_before = pass.failed;
                    clamp_thread(handle.0, true, affinity_mask, pass);
                    if pass.failed == failed_before {
                        FLIP_TRACKER_QUIETED.fetch_add(1, Ordering::Relaxed);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                clamp_thread(handle.0, true, affinity_mask, pass);
                true
            };
            pass.new += 1;
            tracked.push(Tracked { tid: id, handle, name, module, flip_tracker, quieted });
        }
    }
}

/// Restores a previously quieted flip-tracker thread (priority, dynamic boost,
/// EcoQoS, and full process affinity) once Streamline FG turns back on.
fn restore_thread(handle: HANDLE, process_mask: Option<usize>) {
    // SAFETY: open thread handle with set rights.
    unsafe {
        if GetThreadPriority(handle) == THREAD_PRIORITY_IDLE {
            let _ = SetThreadPriority(handle, THREAD_PRIORITY_NORMAL);
            let _ = SetThreadPriorityBoost(handle, 0);
        }
    }
    let _ = disable_eco_qos(handle);
    if let Some(mask) = process_mask {
        let _ = apply_affinity(handle, mask);
    }
}

fn clamp_thread(handle: HANDLE, first_seen: bool, affinity_mask: Option<usize>, pass: &mut Pass) {
    // SAFETY: open handle with query and set rights.
    let now = unsafe { GetThreadPriority(handle) };
    if !first_seen && now == THREAD_PRIORITY_IDLE {
        pass.already += 1;
        return;
    }
    // SAFETY: open handle with set rights; dynamic boost disabled to stop OS boosting idle compilers.
    let ok = unsafe { SetThreadPriority(handle, THREAD_PRIORITY_IDLE) } != 0;
    unsafe {
        let _ = SetThreadPriorityBoost(handle, 1);
    }
    if first_seen {
        if now == THREAD_PRIORITY_IDLE {
            pass.already += 1;
        } else if ok {
            pass.lowered += 1;
        } else {
            pass.failed += 1;
        }
        if enable_eco_qos(handle) {
            pass.eco_qos += 1;
        }
        if let Some(mask) = affinity_mask
            && apply_affinity(handle, mask)
        {
            pass.pinned += 1;
        }
    } else {
        if ok {
            pass.lowered += 1;
            pass.relowered += 1;
        } else {
            pass.failed += 1;
        }
        if let Some(mask) = affinity_mask {
            let _ = apply_affinity(handle, mask);
        }
    }
}

fn file_name(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

fn start_module(handle: HANDLE) -> Option<String> {
    use windows_sys::Wdk::System::Threading::{NtQueryInformationThread, ThreadQuerySetWin32StartAddress};
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut start = 0usize;
    // SAFETY: pointer-sized out value.
    let status = unsafe {
        NtQueryInformationThread(
            handle,
            ThreadQuerySetWin32StartAddress,
            (&raw mut start).cast(),
            size_of::<usize>() as u32,
            std::ptr::null_mut(),
        )
    };
    if status < 0 || start == 0 {
        return None;
    }
    let mut module = std::ptr::null_mut();
    // SAFETY: address lookup only; refcount unchanged.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            start as *const u16,
            &mut module,
        )
    };
    if found == 0 || module.is_null() {
        return None;
    }
    let mut path = [0u16; 520];
    // SAFETY: buffer of length `path.len()`.
    let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    (n > 0).then(|| String::from_utf16_lossy(&path[..n.min(path.len())]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn background_names() {
        for name in ["D3D Background Thread", "D3D12 Background Thread", "d3d background", " D3D Background Thread 3 "] {
            assert!(is_background_name(name), "{name:?}");
        }
        for name in [
            "",
            "D3D12 Present",
            "Background",
            "larp-d3d-background",
            "larp-pipelines-3",
            "NV Background Worker",
            "DXGI Watchdog",
        ] {
            assert!(!is_background_name(name), "{name:?}");
        }
    }

    #[test]
    fn compiler_modules() {
        assert!(is_compiler_module(r"C:\Windows\System32\DriverStore\FileRepository\nv_dispi.inf_amd64_x\nvgpucomp64.dll"));
        assert!(is_compiler_module("NVGPUCOMP64.DLL"));
        assert!(is_compiler_module(r"C:\Windows\System32\DriverStore\FileRepository\u0400000.inf_amd64_x\B400000\amdxc64.dll"));
        assert!(is_compiler_module("AMDXC64.DLL"));
        assert!(!is_compiler_module(r"C:\Windows\System32\d3d12core.dll"));
        assert!(!is_compiler_module("nvwgf2umx.dll"));
        assert!(!is_compiler_module("x-nvgpucomp64.dll"));
        assert!(!is_compiler_module("x-amdxc64.dll"));
    }

    #[test]
    fn on_by_default_only_when_the_runtime_refused() {
        let v = |s: &str| Some(OsStr::new(s).to_owned());
        assert_eq!(wanted(true, None), Wanted::Named);
        assert_eq!(wanted(false, None), Wanted::Off);
        for off in ["0", "off", "", " 0 "] {
            assert_eq!(wanted(true, v(off).as_deref()), Wanted::Off, "{off:?}");
        }
        assert_eq!(wanted(false, v("1").as_deref()), Wanted::Named);
        assert_eq!(wanted(true, v("1").as_deref()), Wanted::Named);
        assert_eq!(wanted(false, v("driver").as_deref()), Wanted::NamedAndCompiler);
        assert_eq!(wanted(true, v(" Driver ").as_deref()), Wanted::NamedAndCompiler);
    }

    #[test]
    fn parse_bg_cores_handles_unset_all_numbers_and_invalid() {
        let v = |s: &str| Some(OsStr::new(s).to_owned());
        assert_eq!(parse_bg_cores(None), None);
        assert_eq!(parse_bg_cores(v("").as_deref()), None);
        assert_eq!(parse_bg_cores(v("   ").as_deref()), None);
        assert_eq!(parse_bg_cores(v("0").as_deref()), Some(0));
        assert_eq!(parse_bg_cores(v("all").as_deref()), Some(0));
        assert_eq!(parse_bg_cores(v(" ALL ").as_deref()), Some(0));
        assert_eq!(parse_bg_cores(v("1").as_deref()), Some(1));
        assert_eq!(parse_bg_cores(v(" 4 ").as_deref()), Some(4));
        assert_eq!(parse_bg_cores(v("-2").as_deref()), None);
        assert_eq!(parse_bg_cores(v("bogus").as_deref()), None);

        assert_eq!(default_bg_cores(2), 0);
        assert_eq!(default_bg_cores(3), 0);
        assert_eq!(default_bg_cores(4), 1);
        assert_eq!(default_bg_cores(7), 1);
        assert_eq!(default_bg_cores(8), 1);
        assert_eq!(default_bg_cores(16), 1);
        assert_eq!(default_bg_cores(32), 1);
    }

    #[test]
    fn pick_bg_affinity_mask_selects_highest_bits_and_fails_closed() {
        assert_eq!(pick_bg_affinity_mask(0xFFFF, 2), Some(0xC000));
        assert_eq!(pick_bg_affinity_mask(0xFFFF, 1), Some(0x8000));
        assert_eq!(pick_bg_affinity_mask(0b1010_0101, 2), Some(0b1010_0000));
        assert_eq!(pick_bg_affinity_mask(0b1010_0101, 3), Some(0b1010_0100));
        assert_eq!(pick_bg_affinity_mask((1usize << (usize::BITS - 1)) | 1, 1), Some(1usize << (usize::BITS - 1)));

        // Fail-closed when disabled, empty, or asking for >= available bits.
        assert_eq!(pick_bg_affinity_mask(0xFFFF, 0), None);
        assert_eq!(pick_bg_affinity_mask(0, 1), None);
        assert_eq!(pick_bg_affinity_mask(0x0F, 4), None);
        assert_eq!(pick_bg_affinity_mask(0x0F, 8), None);
        assert_eq!(pick_bg_affinity_mask(1usize << (usize::BITS - 1), 1), None);
    }

    #[test]
    fn scan_schedule_and_poll_cadence() {
        assert_eq!(poll_interval_s(0), 1);
        assert_eq!(poll_interval_s(119), 1);
        assert_eq!(poll_interval_s(120), 2);
        assert_eq!(poll_interval_s(900), 2);

        let mut idx = 0;
        assert_eq!(next_scan_after(&mut idx, 0), Duration::from_secs(2));
        assert_eq!(idx, 1);
        assert_eq!(next_scan_after(&mut idx, 600), Duration::from_secs(660));
        assert_eq!(next_scan_after(&mut idx, 660), Duration::from_secs(720));
        // Resume after long suspend jumps cleanly ahead without catch-up burst.
        assert_eq!(next_scan_after(&mut idx, 845), Duration::from_secs(900));
    }

    #[test]
    fn summary_groups_by_name_and_module() {
        assert_eq!(format_summary(std::iter::empty()), "none");
        let items = [
            ("D3D Background Thread", "d3d12core.dll"),
            ("D3D Background Thread", "d3d12core.dll"),
            ("D3D Background Thread", "d3d12core.dll"),
            ("unnamed", "nvgpucomp64.dll"),
        ];
        assert_eq!(format_summary(items), "D3D Background Thread (d3d12core.dll) x3, unnamed (nvgpucomp64.dll) x1");
    }

    #[test]
    fn a_pass_here_never_touches_our_own_threads() {
        let mut tracked = Vec::new();
        let mut pass = Pass::default();
        scan(Wanted::NamedAndCompiler, &mut tracked, None, &mut pass);
        assert!(tracked.iter().all(|t| !t.name.starts_with("larp")));
    }

    #[test]
    fn defer_clamp_only_when_fix_enabled_and_wait_active() {
        let counter = AtomicU64::new(0);
        assert_eq!(maybe_defer_for_wait(true, false, &counter), None);
        assert_eq!(maybe_defer_for_wait(false, true, &counter), None);
        assert_eq!(maybe_defer_for_wait(false, false, &counter), None);
        assert_eq!(counter.load(Ordering::Relaxed), 0);
        assert_eq!(maybe_defer_for_wait(true, true, &counter), Some(1));
        assert_eq!(maybe_defer_for_wait(true, true, &counter), Some(2));
        assert_eq!(counter.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn flip_tracker_quieted_only_when_fg_off() {
        assert!(is_flip_tracker_name("nv.sl.dlss_g.thread.flip-tracker"));
        assert!(is_flip_tracker_name(" NV.SL.DLSS_G.THREAD.FLIP-TRACKER "));
        assert!(!is_flip_tracker_name("nv.sl.other"));
        assert!(should_quiet_flip_tracker("nv.sl.dlss_g.thread.flip-tracker", false));
        assert!(!should_quiet_flip_tracker("nv.sl.dlss_g.thread.flip-tracker", true));
        assert!(!should_quiet_flip_tracker("D3D Background Thread", false));
        assert_eq!(flip_tracker_action(false, false, false), FlipTrackerAction::Ignore);
        assert_eq!(flip_tracker_action(true, false, false), FlipTrackerAction::Quiet);
        assert_eq!(flip_tracker_action(true, false, true), FlipTrackerAction::KeepClamped);
        assert_eq!(flip_tracker_action(true, true, true), FlipTrackerAction::Restore);
        assert_eq!(flip_tracker_action(true, true, false), FlipTrackerAction::Ignore);
        assert_eq!(eco_qos_state(true).StateMask, THREAD_POWER_THROTTLING_EXECUTION_SPEED);
        assert_eq!(eco_qos_state(false).StateMask, 0);
        assert_eq!(eco_qos_state(false).ControlMask, THREAD_POWER_THROTTLING_EXECUTION_SPEED);
    }
}
