//! In-world graphics driver compiler thread throttling with wait-triggered
//! priority boost (`LARP_THROTTLE_NV_COMPILER`, `12-funk-larp` `737e95e`..`f79f1f8`,
//! GPL-3.0-or-later).
//!
//! Default ON on NVIDIA (`LARP_THROTTLE_NV_COMPILER=0` disables; `=all`/`=amd`
//! also covers `amdxc64.dll`), and strictly **in-world only** (never active
//! during startup pipeline warmup). Lowers unnamed/compiler threads started in
//! `nvgpucomp64.dll` / `nvwgf2umx.dll` to `THREAD_PRIORITY_BELOW_NORMAL` during
//! gameplay so background driver re-compilation cannot steal 2–3 Zen 4 cores
//! when Windows Developer Mode is OFF, while immediately boosting them back to
//! `THREAD_PRIORITY_NORMAL` whenever a foreground render/draw thread blocks
//! waiting on a PSO compile (`boost_guard()`), preventing priority inversion.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId,
    GetProcessAffinityMask, GetThreadDescription, GetThreadPriority, OpenThread,
    SetThreadAffinityMask, SetThreadInformation, SetThreadPriority,
    THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
    THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_IDLE,
    THREAD_PRIORITY_NORMAL, THREAD_QUERY_INFORMATION, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION, ThreadPowerThrottling,
};

const NVIDIA_COMPILER_MODULES: &[&str] = &["nvgpucomp64.dll", "nvwgf2umx.dll"];
const AMD_COMPILER_MODULES: &[&str] = &["amdxc64.dll"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Policy {
    Off,
    Nvidia,
    All,
}

fn parse_policy(raw: Option<&OsStr>, is_nvidia: bool) -> Policy {
    let Some(val) = raw else {
        return if is_nvidia { Policy::Nvidia } else { Policy::Off };
    };
    let s = val.to_string_lossy();
    match s.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => Policy::Off,
        "all" | "amd" | "both" => Policy::All,
        "" | "1" | "on" | "true" | "yes" | "nv" | "nvidia" => Policy::Nvidia,
        other => {
            tracing::warn!(value = other, "LARP_THROTTLE_NV_COMPILER: unknown value; using default");
            if is_nvidia { Policy::Nvidia } else { Policy::Off }
        }
    }
}

fn is_target_module(module: &str, policy: Policy) -> bool {
    let file = module.rsplit(['\\', '/']).next().unwrap_or(module);
    match policy {
        Policy::Off => false,
        Policy::Nvidia => NVIDIA_COMPILER_MODULES.iter().any(|m| file.eq_ignore_ascii_case(m)),
        Policy::All => NVIDIA_COMPILER_MODULES
            .iter()
            .chain(AMD_COMPILER_MODULES.iter())
            .any(|m| file.eq_ignore_ascii_case(m)),
    }
}

fn is_named_d3d_bg(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    !lower.starts_with("larp") && lower.contains("d3d") && lower.contains("background")
}

/// Active foreground PSO waiter count (`> 0` => boost tracked compiler threads to NORMAL).
static ACTIVE_WAITERS: AtomicUsize = AtomicUsize::new(0);
/// Whether in-world throttling is active.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// Optional Intel hybrid E-core affinity mask (`>= 4` slower LPs, `NS3-9.4` /
/// `20-tequila 891d8c8f`), populated by `larp_hle::modules::placement::start()`.
static HYBRID_ECORE_MASK: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
/// Tracked driver compiler thread IDs currently managed by `drivercomp`.
static TRACKED_TIDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static STARTED: OnceLock<()> = OnceLock::new();

/// Publishes the Intel hybrid E-core affinity mask (`>= 4` E-cores) so D3D
/// driver background compile threads stay off fast P-cores (`20-tequila 891d8c8f`).
pub fn set_intel_hybrid_ecore_mask(mask: usize) {
    HYBRID_ECORE_MASK.store(mask, Ordering::Relaxed);
}

#[inline]
fn resolve_affinity_mask_with(
    parsed: Option<usize>,
    dev_mode_off: bool,
    process_mask: usize,
    hybrid_ecore_mask: usize,
) -> Option<usize> {
    if parsed.is_none() && hybrid_ecore_mask != 0 {
        let masked = hybrid_ecore_mask & process_mask;
        if masked != 0 && masked != process_mask {
            return Some(masked);
        }
    }
    let wanted_cores = resolve_drivercomp_cores(
        parsed,
        dev_mode_off,
        process_mask.count_ones() as usize,
    )?;
    crate::bgidle::pick_bg_affinity_mask(process_mask, wanted_cores)
}

fn default_idle_on_non_devmode(dev_mode: Option<bool>) -> bool {
    dev_mode == Some(false)
}

fn parse_idle_priority(raw: Option<&str>, dev_mode: Option<bool>) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => true,
        Some("0" | "off" | "false" | "no") => false,
        _ => default_idle_on_non_devmode(dev_mode),
    }
}

/// Resolves the logical-processor cap for throttled driver compiler / D3D
/// background threads (`LARP_D3D_BG_CORES`). When Developer Mode is OFF (so
/// `SetBackgroundProcessingMode` fails with `0x887A002D`) and `LARP_D3D_BG_CORES`
/// is unset, defaults to `1` highest logical core on `>= 4`-CPU systems while
/// remaining fully A/B-able via `LARP_D3D_BG_CORES=0|all|<N>`.
fn resolve_drivercomp_cores(
    parsed: Option<usize>,
    dev_mode_off: bool,
    avail: usize,
) -> Option<usize> {
    match parsed {
        Some(0) => None,
        Some(n) => Some(n),
        None if dev_mode_off && avail >= 4 => Some(1),
        None => None,
    }
}

fn resolve_affinity_mask(dev_mode_off: bool) -> Option<usize> {
    let parsed = crate::bgidle::parse_bg_cores(std::env::var_os("LARP_D3D_BG_CORES").as_deref());
    let mut process_mask = 0usize;
    let mut system_mask = 0usize;
    // SAFETY: current-process pseudo-handle and writable out pointers.
    if unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) } == 0
    {
        return None;
    }
    resolve_affinity_mask_with(
        parsed,
        dev_mode_off,
        process_mask,
        HYBRID_ECORE_MASK.load(Ordering::Relaxed),
    )
}

fn use_idle_and_eco_qos() -> bool {
    static IDLE: OnceLock<bool> = OnceLock::new();
    *IDLE.get_or_init(|| {
        let dev_mode = crate::background::developer_mode();
        parse_idle_priority(
            std::env::var("LARP_THROTTLE_NV_COMPILER_IDLE").ok().as_deref(),
            dev_mode,
        )
    })
}

fn throttled_priority() -> i32 {
    if use_idle_and_eco_qos() {
        THREAD_PRIORITY_IDLE
    } else {
        THREAD_PRIORITY_BELOW_NORMAL
    }
}

fn set_thread_eco_qos(handle: HANDLE, enable: bool) {
    let state = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        StateMask: if enable {
            THREAD_POWER_THROTTLING_EXECUTION_SPEED
        } else {
            0
        },
    };
    // SAFETY: valid open thread handle and initialized `THREAD_POWER_THROTTLING_STATE`.
    unsafe {
        let _ = SetThreadInformation(
            handle,
            ThreadPowerThrottling,
            (&raw const state).cast(),
            size_of_val(&state) as u32,
        );
    }
}

fn open_driver_thread(tid: u32) -> HANDLE {
    const FULL: u32 = THREAD_QUERY_INFORMATION
        | THREAD_QUERY_LIMITED_INFORMATION
        | THREAD_SET_INFORMATION
        | THREAD_SET_LIMITED_INFORMATION;
    const LIMITED: u32 =
        THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION;
    // SAFETY: thread in current process; caller closes handle.
    unsafe {
        let h = OpenThread(FULL, 0, tid);
        if h.is_null() { OpenThread(LIMITED, 0, tid) } else { h }
    }
}

/// Starts in-world driver compiler thread throttling after startup warmup ends
/// (`make::finish_warm_hold`). Never runs during startup pipeline prewarming.
pub(crate) fn start() {
    let is_nvidia = crate::host::host().is_some_and(|h| h.nvidia_driver_version().is_some());
    let policy = parse_policy(std::env::var_os("LARP_THROTTLE_NV_COMPILER").as_deref(), is_nvidia);
    if policy == Policy::Off {
        return;
    }
    if STARTED.set(()).is_err() {
        return;
    }
    ACTIVE.store(true, Ordering::Release);
    let dev_mode_off = default_idle_on_non_devmode(crate::background::developer_mode());
    let prio = throttled_priority();
    let eco_qos = use_idle_and_eco_qos();
    let affinity_mask = resolve_affinity_mask(dev_mode_off);
    tracing::info!(
        ?policy,
        priority = prio,
        eco_qos,
        dev_mode_off,
        affinity_mask = ?affinity_mask.map(|m| format!("{m:#x}")),
        "LARP_THROTTLE_NV_COMPILER: in-world driver compiler thread throttling active (wait-triggered boost enabled; LARP_D3D_BG_CORES/LARP_THROTTLE_NV_COMPILER_IDLE override)"
    );
    let _ = std::thread::Builder::new()
        .name("larp-drivercomp".into())
        .spawn(move || {
            // Keep periodic Toolhelp32 driver-thread scans strictly below
            // gameplay, render, and present threads.
            // SAFETY: current-thread pseudo-handle.
            unsafe {
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            let mut seen: HashSet<u32> = HashSet::new();
            let intervals_s = [0u64, 3, 10, 20, 30, 60];
            let mut step = 0usize;
            loop {
                if super::exiting() {
                    break;
                }
                let wait_s = intervals_s[step.min(intervals_s.len() - 1)];
                if wait_s > 0 {
                    for _ in 0..wait_s {
                        if super::exiting() {
                            return;
                        }
                        std::thread::sleep(Duration::from_secs(1));
                    }
                }
                step = step.saturating_add(1);
                let found = scan_and_apply(policy, eco_qos, affinity_mask, &mut seen);
                if step == 1 || found > 0 {
                    tracing::debug!(
                        pass = step,
                        new_threads = found,
                        tracked = seen.len(),
                        "LARP_THROTTLE_NV_COMPILER: scan pass complete"
                    );
                }
            }
        });
}

/// RAII guard boosting tracked driver compiler threads back to `THREAD_PRIORITY_NORMAL`
/// while any foreground render/draw thread blocks waiting on a PSO compile.
pub(crate) struct BoostGuard(bool);

#[inline]
pub(crate) fn boost_guard() -> BoostGuard {
    if !ACTIVE.load(Ordering::Acquire) {
        return BoostGuard(false);
    }
    if ACTIVE_WAITERS.fetch_add(1, Ordering::AcqRel) == 0 {
        set_tracked_priority(THREAD_PRIORITY_NORMAL, false);
    }
    BoostGuard(true)
}

impl Drop for BoostGuard {
    #[inline]
    fn drop(&mut self) {
        if !self.0 {
            return;
        }
        if ACTIVE_WAITERS.fetch_sub(1, Ordering::AcqRel) == 1 {
            set_tracked_priority(throttled_priority(), use_idle_and_eco_qos());
        }
    }
}

fn set_tracked_priority(prio: i32, eco_qos: bool) {
    let tids: Vec<u32> = TRACKED_TIDS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for tid in tids {
        // SAFETY: thread in current process; handle closed immediately.
        let h = open_driver_thread(tid);
        if !h.is_null() {
            unsafe {
                let _ = SetThreadPriority(h, prio);
                set_thread_eco_qos(h, eco_qos);
                CloseHandle(h);
            }
        }
    }
}

fn scan_and_apply(
    policy: Policy,
    eco_qos: bool,
    affinity_mask: Option<usize>,
    seen: &mut HashSet<u32>,
) -> usize {
    // SAFETY: plain query.
    let me = unsafe { GetCurrentThreadId() };
    let boosted = ACTIVE_WAITERS.load(Ordering::Acquire) > 0;
    let desired = if boosted {
        THREAD_PRIORITY_NORMAL
    } else {
        throttled_priority()
    };
    let want_eco = !boosted && eco_qos;
    let mut live_tids = Vec::new();
    let mut newly_found = 0usize;
    for tid in process_thread_ids() {
        if tid == me {
            continue;
        }
        let h = open_driver_thread(tid);
        if h.is_null() {
            continue;
        }
        let name = thread_name(h);
        let is_target = if name.starts_with("larp") || name.starts_with("LARP") {
            false
        } else if is_named_d3d_bg(&name) {
            true
        } else if name.is_empty() {
            start_module(h).as_deref().is_some_and(|m| is_target_module(m, policy))
        } else {
            false
        };
        if is_target {
            live_tids.push(tid);
            if seen.insert(tid) {
                newly_found += 1;
            }
            // SAFETY: open handle with query/set rights.
            let cur = unsafe { GetThreadPriority(h) };
            if cur != desired && (boosted || cur > desired) {
                unsafe {
                    let _ = SetThreadPriority(h, desired);
                }
            }
            set_thread_eco_qos(h, want_eco);
            if let Some(mask) = affinity_mask {
                // SAFETY: subset mask derived from `GetProcessAffinityMask`.
                unsafe {
                    let _ = SetThreadAffinityMask(h, mask);
                }
            }
        }
        // SAFETY: opened above.
        unsafe { CloseHandle(h) };
    }
    *TRACKED_TIDS.lock().unwrap_or_else(|e| e.into_inner()) = live_tids;
    newly_found
}

fn process_thread_ids() -> Vec<u32> {
    let mut ids = Vec::new();
    // SAFETY: ToolHelp snapshot of threads in this process.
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
    // SAFETY: `GetThreadDescription` allocates UTF-16 freed via `LocalFree`.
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

fn start_module(handle: HANDLE) -> Option<String> {
    use windows_sys::Wdk::System::Threading::{NtQueryInformationThread, ThreadQuerySetWin32StartAddress};
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        GetModuleFileNameW, GetModuleHandleExW,
    };
    let mut addr: usize = 0;
    let mut ret_len: u32 = 0;
    // SAFETY: `ThreadQuerySetWin32StartAddress` writes a pointer-sized address.
    let status = unsafe {
        NtQueryInformationThread(
            handle,
            ThreadQuerySetWin32StartAddress,
            (&raw mut addr).cast(),
            size_of::<usize>() as u32,
            &raw mut ret_len,
        )
    };
    if status < 0 || addr == 0 {
        return None;
    }
    let mut module = std::ptr::null_mut();
    // SAFETY: unchanged-refcount query for module containing `addr`.
    if unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            addr as *const u16,
            &raw mut module,
        )
    } == 0
        || module.is_null()
    {
        return None;
    }
    let mut buf = [0u16; 512];
    // SAFETY: valid module handle and stack buffer.
    let n = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), buf.len() as u32) } as usize;
    if n == 0 || n >= buf.len() {
        return None;
    }
    Some(String::from_utf16_lossy(&buf[..n]))
}

// ---------------------------------------------------------------------------
// Driver PSO admission gate (`12-funk-larp 8dfb38d4`, `drivercomp::admit`):
// demanded PSOs (asked for by a draw/dispatch) never queue behind bulk prewarm
// compiles, and native non-RDNA4 AMD enforces an 8-slot ceiling reserving 1
// slot for foreground demand.

/// Whether a draw or dispatch has asked for the pipeline being created: its
/// `Pending::asked` (`u64::MAX`: not yet), whose address also names the
/// creation to [`promote`] and [`abandon`].
#[derive(Clone, Copy)]
pub(crate) struct Demand<'a>(pub(super) &'a AtomicU64);

impl Demand<'_> {
    fn key(self) -> usize {
        std::ptr::from_ref(self.0) as usize
    }

    fn asked(self) -> bool {
        self.0.load(Ordering::Relaxed) != u64::MAX
    }
}

/// How many creations may be in the driver at once: of bulk ones, and of all.
/// What `total` has over `bulk` is reserved for demanded creations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Budget {
    bulk: usize,
    total: usize,
}

impl Budget {
    const UNLIMITED: Budget = Budget { bulk: usize::MAX, total: usize::MAX };

    fn new(workers: usize, cap: Option<usize>, asked: Option<usize>) -> Budget {
        let ceiling = match (asked, cap) {
            (Some(asked), Some(cap)) => Some(asked.min(cap)),
            (asked, cap) => asked.or(cap),
        };
        let Some(total) = ceiling.map(|n| n.max(1)) else {
            return Budget { bulk: workers.max(1), total: usize::MAX };
        };
        let reserved = if total == 1 { 0 } else { total.div_ceil(8) };
        Budget { bulk: workers.clamp(1, total - reserved), total }
    }
}

fn parse_concurrency(value: Option<&str>) -> Option<usize> {
    let value = value?.trim();
    if value.is_empty() {
        return None;
    }
    match value.parse::<usize>() {
        Ok(n @ 1..=64) => Some(n),
        _ => {
            tracing::warn!(
                value,
                "LARP_DRIVER_CONCURRENCY: expected a number from 1 to 64, using the default"
            );
            None
        }
    }
}

static BUDGET: OnceLock<Budget> = OnceLock::new();

/// Configures the admission gate for `workers` pipeline workers and optional
/// hardware ceiling `cap` (8 on native non-RDNA4 AMD; RAM-scaled on Intel Arc).
pub(super) fn configure(workers: usize, cap: Option<usize>) {
    let asked = parse_concurrency(std::env::var("LARP_DRIVER_CONCURRENCY").ok().as_deref());
    let budget = *BUDGET.get_or_init(|| Budget::new(workers, cap, asked));
    tracing::info!(
        bulk = budget.bulk,
        total = (budget.total != usize::MAX).then_some(budget.total),
        "pipelines: creations in the driver at once (LARP_DRIVER_CONCURRENCY)"
    );
}

struct Entry {
    ticket: u64,
    key: usize,
    demanded: bool,
    admitted: bool,
}

struct Entries {
    next: u64,
    list: Vec<Entry>,
}

impl Entries {
    fn admissible(&self, ticket: u64, budget: Budget, yields: bool) -> bool {
        let count = |f: fn(&Entry) -> bool| self.list.iter().filter(|e| f(e)).count();
        if count(|e| e.admitted) >= budget.total {
            return false;
        }
        if self.list.iter().any(|e| e.ticket == ticket && e.demanded) {
            return true;
        }
        count(|e| e.admitted && !e.demanded) < budget.bulk
            && count(|e| !e.admitted && e.demanded) == 0
            && !(yields && count(|e| e.admitted && e.demanded) > 0)
    }
}

struct Gate {
    entries: Mutex<Entries>,
    changed: Condvar,
}

impl Gate {
    const fn new() -> Gate {
        Gate {
            entries: Mutex::new(Entries { next: 0, list: Vec::new() }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Entries> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn admit(&self, demand: Demand, budget: Budget, yields: impl Fn() -> bool) -> Admitted<'_> {
        let mut entries = self.lock();
        let ticket = entries.next;
        entries.next += 1;
        entries.list.push(Entry {
            ticket,
            key: demand.key(),
            demanded: demand.asked(),
            admitted: false,
        });
        let mut began = None;
        while !entries.admissible(ticket, budget, yields()) {
            began.get_or_insert_with(Instant::now);
            entries = self.changed.wait(entries).unwrap_or_else(|e| e.into_inner());
        }
        let mut demanded = false;
        if let Some(entry) = entries.list.iter_mut().find(|e| e.ticket == ticket) {
            entry.admitted = true;
            demanded = entry.demanded;
        }
        drop(entries);
        if let Some(began) = began {
            if demanded {
                self.changed.notify_all();
            }
            let [waits, us] = &WAITS[usize::from(demanded)];
            waits.fetch_add(1, Ordering::Relaxed);
            us.fetch_add(u64::try_from(began.elapsed().as_micros()).unwrap_or(u64::MAX), Ordering::Relaxed);
        }
        Admitted { gate: self, ticket }
    }

    fn promote(&self, key: usize) {
        let mut changed = false;
        for entry in self.lock().list.iter_mut().filter(|e| e.key == key && !e.demanded) {
            entry.demanded = true;
            changed = true;
        }
        if changed {
            self.changed.notify_all();
        }
    }

    fn remove(&self, gone: impl Fn(&Entry) -> bool) {
        self.lock().list.retain(|e| !gone(e));
        self.changed.notify_all();
    }
}

#[must_use]
pub(crate) struct Admitted<'a> {
    gate: &'a Gate,
    ticket: u64,
}

impl Drop for Admitted<'_> {
    fn drop(&mut self) {
        self.gate.remove(|e| e.ticket == self.ticket);
    }
}

static GATE: Gate = Gate::new();
static WAITS: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

/// Count and total ms of gate waits (`demanded = false` for bulk, `true` for foreground).
#[allow(dead_code)]
pub(super) fn gate_waits(demanded: bool) -> (u64, u64) {
    let [waits, us] = &WAITS[usize::from(demanded)];
    (waits.load(Ordering::Relaxed), us.load(Ordering::Relaxed) / 1_000)
}

/// Waits for a driver compilation slot; drop immediately after `Create*PipelineState`.
pub(crate) fn admit(demand: Demand) -> Admitted<'static> {
    let budget = BUDGET.get().copied().unwrap_or(Budget::UNLIMITED);
    GATE.admit(demand, budget, || !super::make::bulk_building())
}

/// Promotes a waiting/in-flight bulk creation to demanded when a draw asks for it.
pub(super) fn promote(demand: Demand) {
    GATE.promote(demand.key());
}

/// Releases a slot whose worker thread crashed inside the driver compiler (`make::lost`).
pub(super) fn abandon(demand: Demand) {
    GATE.remove(|e| e.key == demand.key());
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_ASK: u64 = u64::MAX;

    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let began = Instant::now();
        while !done() {
            assert!(began.elapsed() < Duration::from_secs(20), "timed out: {what}");
            std::thread::yield_now();
        }
    }

    fn counts(gate: &Gate) -> (usize, usize) {
        let entries = gate.lock();
        let admitted = entries.list.iter().filter(|e| e.admitted).count();
        (admitted, entries.list.len() - admitted)
    }

    #[test]
    fn policy_and_module_matching_respect_vendor_and_env() {
        assert_eq!(parse_policy(None, true), Policy::Nvidia);
        assert_eq!(parse_policy(None, false), Policy::Off);
        assert_eq!(parse_policy(Some(OsStr::new("0")), true), Policy::Off);
        assert_eq!(parse_policy(Some(OsStr::new("all")), false), Policy::All);
        assert!(is_target_module(r"C:\Windows\System32\DriverStore\nvgpucomp64.dll", Policy::Nvidia));
        assert!(is_target_module(r"C:\Windows\System32\nvwgf2umx.dll", Policy::Nvidia));
        assert!(!is_target_module(r"C:\Windows\System32\amdxc64.dll", Policy::Nvidia));
        assert!(is_target_module(r"C:\Windows\System32\amdxc64.dll", Policy::All));
        assert!(is_named_d3d_bg("D3D Background Thread"));
        assert!(is_named_d3d_bg("D3D Background Thread 4"));
        assert!(!is_named_d3d_bg("larp-d3d-bg-idle"));
    }

    #[test]
    fn non_devmode_defaults_to_idle_eco_qos_and_one_bg_core_overridable() {
        // DevMode OFF defaults to IDLE + 1 core (on >= 4 CPUs).
        assert!(parse_idle_priority(None, Some(false)));
        assert!(!parse_idle_priority(Some("0"), Some(false)));
        assert!(!parse_idle_priority(None, Some(true)));
        assert!(parse_idle_priority(Some("1"), Some(true)));
        assert!(!parse_idle_priority(None, None));

        assert_eq!(resolve_drivercomp_cores(None, true, 16), Some(1));
        assert_eq!(resolve_drivercomp_cores(None, true, 4), Some(1));
        assert_eq!(resolve_drivercomp_cores(None, true, 2), None);
        assert_eq!(resolve_drivercomp_cores(None, false, 16), None);
        assert_eq!(resolve_drivercomp_cores(Some(0), true, 16), None);
        assert_eq!(resolve_drivercomp_cores(Some(2), true, 16), Some(2));
        assert_eq!(resolve_drivercomp_cores(Some(3), false, 16), Some(3));

        // Intel hybrid >=4 E-cores pins D3D BG compile threads even with DevMode ON,
        // while explicit LARP_D3D_BG_CORES=0|N overrides cleanly (`20-tequila 891d8c8f`).
        let proc_16 = 0xFFFFusize;
        let ecore_8 = 0xFF00usize;
        assert_eq!(resolve_affinity_mask_with(None, false, proc_16, ecore_8), Some(ecore_8));
        assert_eq!(resolve_affinity_mask_with(None, true, proc_16, ecore_8), Some(ecore_8));
        assert_eq!(resolve_affinity_mask_with(Some(0), false, proc_16, ecore_8), None);
        assert_eq!(resolve_affinity_mask_with(None, false, proc_16, 0), None);
    }

    #[test]
    fn admission_budget_reserves_demand_slot_under_amd_cap_and_override() {
        let b = |bulk, total| Budget { bulk, total };
        assert_eq!(Budget::new(14, None, None), b(14, usize::MAX));
        assert_eq!(Budget::new(8, Some(8), None), b(7, 8));
        assert_eq!(Budget::new(4, Some(8), None), b(4, 8));
        assert_eq!(Budget::new(14, None, Some(12)), b(10, 12));
        assert_eq!(Budget::new(16, Some(8), Some(32)), b(7, 8));
        assert_eq!(Budget::new(8, None, Some(1)), b(1, 1));
        assert_eq!(parse_concurrency(None), None);
        assert_eq!(parse_concurrency(Some("0")), None);
        assert_eq!(parse_concurrency(Some("65")), None);
        assert_eq!(parse_concurrency(Some("12")), Some(12));
    }

    #[test]
    fn demanded_creation_preempts_bulk_promotes_and_releases_on_abandon() {
        let gate = Gate::new();
        let budget = Budget { bulk: 1, total: 2 };
        let [held, waiting] = [const { AtomicU64::new(NO_ASK) }; 2];
        std::thread::scope(|s| {
            let _slot = gate.admit(Demand(&held), budget, || false);
            let made = s.spawn(|| drop(gate.admit(Demand(&waiting), budget, || false)));
            wait_until("bulk waits", || counts(&gate) == (1, 1));
            waiting.store(3, Ordering::Relaxed);
            gate.promote(Demand(&waiting).key());
            made.join().unwrap();
        });
        assert_eq!(counts(&gate), (0, 0));

        // Crashed thread releases slot on abandon.
        let crashed = AtomicU64::new(NO_ASK);
        let next = AtomicU64::new(NO_ASK);
        std::mem::forget(gate.admit(Demand(&crashed), Budget { bulk: 1, total: 1 }, || false));
        gate.remove(|e| e.key == Demand(&crashed).key());
        drop(gate.admit(Demand(&next), Budget { bulk: 1, total: 1 }, || false));
        assert_eq!(counts(&gate), (0, 0));
    }
}
