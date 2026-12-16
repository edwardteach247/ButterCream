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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, GetThreadPriority, OpenThread,
    SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_IDLE, THREAD_PRIORITY_NORMAL,
    THREAD_QUERY_INFORMATION, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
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
/// Tracked driver compiler thread IDs currently managed by `drivercomp`.
static TRACKED_TIDS: Mutex<Vec<u32>> = Mutex::new(Vec::new());
static STARTED: OnceLock<()> = OnceLock::new();

fn throttled_priority() -> i32 {
    static PRIO: OnceLock<i32> = OnceLock::new();
    *PRIO.get_or_init(|| {
        let idle = std::env::var("LARP_THROTTLE_NV_COMPILER_IDLE").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        if idle { THREAD_PRIORITY_IDLE } else { THREAD_PRIORITY_BELOW_NORMAL }
    })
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
    let prio = throttled_priority();
    tracing::info!(
        ?policy,
        priority = prio,
        "LARP_THROTTLE_NV_COMPILER: in-world driver compiler thread throttling active (wait-triggered boost enabled)"
    );
    let _ = std::thread::Builder::new()
        .name("larp-drivercomp".into())
        .spawn(move || {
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
                let found = scan_and_apply(policy, &mut seen);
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
        set_tracked_priority(THREAD_PRIORITY_NORMAL);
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
            set_tracked_priority(throttled_priority());
        }
    }
}

fn set_tracked_priority(prio: i32) {
    let tids: Vec<u32> = TRACKED_TIDS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for tid in tids {
        // SAFETY: thread in current process; handle closed immediately.
        let h = unsafe { OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, tid) };
        if !h.is_null() {
            unsafe {
                let _ = SetThreadPriority(h, prio);
                CloseHandle(h);
            }
        }
    }
}

fn scan_and_apply(policy: Policy, seen: &mut HashSet<u32>) -> usize {
    // SAFETY: plain query.
    let me = unsafe { GetCurrentThreadId() };
    let desired = if ACTIVE_WAITERS.load(Ordering::Acquire) > 0 {
        THREAD_PRIORITY_NORMAL
    } else {
        throttled_priority()
    };
    let mut live_tids = Vec::new();
    let mut newly_found = 0usize;
    for tid in process_thread_ids() {
        if tid == me {
            continue;
        }
        // SAFETY: thread of this process; closed below.
        let h = unsafe {
            OpenThread(
                THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION,
                0,
                tid,
            )
        };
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
            if cur != desired && cur > desired {
                unsafe {
                    let _ = SetThreadPriority(h, desired);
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(!is_named_d3d_bg("larp-d3d-bg-idle"));
    }
}
