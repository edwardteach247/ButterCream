//! `LARP_D3D_BG_IDLE` (on by default only when the runtime refused to switch
//! its background shader work off, `crate::background`; `=0` off, `=1` on
//! whatever the runtime said, `=driver` also the driver compiler's unnamed
//! threads): the graphics driver's background compile threads are set to
//! idle priority, so they run only on processors nothing else wants.
//!
//! Ported from `05-larp-dilih` `fc49d61` (credit `cRxw21`, GPL-3.0-or-later).

use std::collections::HashSet;
use std::ffi::OsStr;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, LocalFree};
use windows_sys::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, GetThreadPriority, OpenThread,
    SetThreadPriority, THREAD_PRIORITY_IDLE, THREAD_QUERY_INFORMATION,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
};

/// Seconds after the device was made at which the threads are looked for.
const PASSES_S: [u64; 15] = [0, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600];

/// The driver modules whose unnamed threads `=driver` lowers too.
const COMPILERS: &[&str] = &["nvgpucomp64.dll"];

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

/// Starts the passes, if [`wanted`]; called once the device is made.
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
        "LARP_D3D_BG_IDLE: the driver's background compile threads go to idle priority (enable Windows Developer Mode to disable them at the D3D12 runtime; LARP_D3D_BG_IDLE=0 turns this fallback off)"
    );
    if let Err(e) = std::thread::Builder::new()
        .name("larp-d3d-bg-idle".into())
        .spawn(move || run(wanted))
    {
        tracing::warn!("LARP_D3D_BG_IDLE: the thread could not start: {e}");
    }
}

fn run(wanted: Wanted) {
    let began = Instant::now();
    let mut seen: HashSet<u32> = HashSet::new();
    let mut total = 0usize;
    for (n, at) in PASSES_S.iter().enumerate() {
        std::thread::sleep(Duration::from_secs(*at).saturating_sub(began.elapsed()));
        let pass = pass(wanted);
        let new = pass.threads.iter().filter(|t| seen.insert(t.0)).count();
        total += new;
        if n == 0 || n == PASSES_S.len() - 1 || new > 0 || pass.lowered > 0 || pass.failed > 0 {
            tracing::info!(
                after_s = at,
                found = pass.threads.len(),
                new,
                lowered = pass.lowered,
                already_idle = pass.already,
                failed = pass.failed,
                unnamed_compiler_threads_left = pass.compiler_left,
                threads = %pass.summary(),
                "LARP_D3D_BG_IDLE: the driver's background compile threads at idle priority"
            );
        }
    }
    tracing::info!(threads_seen = total, "LARP_D3D_BG_IDLE: last pass done");
}

#[derive(Default)]
struct Pass {
    threads: Vec<(u32, String, String)>,
    lowered: usize,
    already: usize,
    failed: usize,
    compiler_left: usize,
}

impl Pass {
    fn summary(&self) -> String {
        let mut groups: Vec<(String, usize)> = Vec::new();
        for (_, name, module) in &self.threads {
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

fn pass(wanted: Wanted) -> Pass {
    // SAFETY: plain query.
    let me = unsafe { GetCurrentThreadId() };
    let mut pass = Pass::default();
    for id in thread_ids() {
        if id == me {
            continue;
        }
        // SAFETY: thread of this process; closed below.
        let handle = unsafe {
            OpenThread(
                THREAD_QUERY_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION | THREAD_SET_LIMITED_INFORMATION,
                0,
                id,
            )
        };
        if handle.is_null() {
            continue;
        }
        let name = thread_name(handle);
        let hit = if is_background_name(&name) {
            Some(name)
        } else if name.is_empty() {
            let module = start_module(handle);
            if module.as_deref().is_some_and(is_compiler_module) {
                if wanted == Wanted::NamedAndCompiler {
                    Some("unnamed".to_owned())
                } else {
                    pass.compiler_left += 1;
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(name) = hit {
            let module = start_module(handle).map_or_else(|| "?".to_owned(), |m| file_name(&m).to_owned());
            lower(handle, &mut pass);
            pass.threads.push((id, name, module));
        }
        // SAFETY: opened above.
        unsafe { CloseHandle(handle) };
    }
    pass
}

fn lower(handle: HANDLE, pass: &mut Pass) {
    // SAFETY: open handle with query and set rights.
    let now = unsafe { GetThreadPriority(handle) };
    if now == THREAD_PRIORITY_IDLE {
        pass.already += 1;
    } else if unsafe { SetThreadPriority(handle, THREAD_PRIORITY_IDLE) } != 0 {
        pass.lowered += 1;
    } else {
        pass.failed += 1;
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
        assert!(!is_compiler_module(r"C:\Windows\System32\d3d12core.dll"));
        assert!(!is_compiler_module("nvwgf2umx.dll"));
        assert!(!is_compiler_module("x-nvgpucomp64.dll"));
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
    fn summary_groups_by_name_and_module() {
        let mut p = Pass::default();
        assert_eq!(p.summary(), "none");
        for id in 0..3 {
            p.threads.push((id, "D3D Background Thread".into(), "d3d12core.dll".into()));
        }
        p.threads.push((9, "unnamed".into(), "nvgpucomp64.dll".into()));
        assert_eq!(p.summary(), "D3D Background Thread (d3d12core.dll) x3, unnamed (nvgpucomp64.dll) x1");
    }

    #[test]
    fn a_pass_here_never_touches_our_own_threads() {
        let p = pass(Wanted::NamedAndCompiler);
        assert!(p.threads.iter().all(|t| !t.1.starts_with("larp")));
    }
}
