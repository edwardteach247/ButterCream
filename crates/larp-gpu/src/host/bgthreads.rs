use std::ffi::OsStr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const NAME_PREFIX: &str = "D3D Background Thread";
const EVERY: Duration = Duration::from_secs(30);
const QUIET_CORES: f64 = 0.10;

struct State {
    at: Instant,
    seen: Vec<(u32, u64)>,
    said_any: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Stage 0 counter: total `CreateToolhelp32Snapshot` invocations inside `bgthreads::read()`.
static SNAPSHOT_CALLS: AtomicU64 = AtomicU64::new(0);

fn parse_override(raw: Option<&OsStr>) -> Option<bool> {
    let s = raw?.to_string_lossy();
    match s.trim().to_ascii_lowercase().as_str() {
        "" => None,
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        other => {
            tracing::warn!(
                value = other,
                "LARP_BG_THREAD_STATS: expected 0/1/on/off; defaulting to debug logging only"
            );
            None
        }
    }
}

fn resolve_enabled(over: Option<bool>, debug_on: bool) -> bool {
    over.unwrap_or(debug_on)
}

fn env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_override(std::env::var_os("LARP_BG_THREAD_STATS").as_deref()))
}

pub(super) fn enabled() -> bool {
    resolve_enabled(env_override(), tracing::enabled!(tracing::Level::DEBUG))
}

#[allow(dead_code)]
pub(super) fn snapshot_calls() -> u64 {
    SNAPSHOT_CALLS.load(Ordering::Relaxed)
}

fn tick_with(
    enabled: bool,
    state: &mut Option<State>,
    now: Instant,
    mut read_fn: impl FnMut() -> Vec<(u32, u64)>,
) -> Option<(usize, f64, u64, bool)> {
    if !enabled {
        return None;
    }
    let Some(last) = state.as_mut() else {
        *state = Some(State { at: now, seen: read_fn(), said_any: false });
        return None;
    };
    let span = now.duration_since(last.at);
    if span < EVERY {
        return None;
    }
    let seen = read_fn();
    let (threads, busy) = busy_since(&last.seen, &seen);
    let cores = busy as f64 / (span.as_nanos() as f64 / 100.0);
    let report = if cores >= QUIET_CORES {
        last.said_any = true;
        Some((threads, cores, span.as_secs(), true))
    } else if last.said_any {
        last.said_any = false;
        Some((threads, cores, span.as_secs(), false))
    } else {
        None
    };
    last.at = now;
    last.seen = seen;
    report
}

pub(super) fn second() {
    if !enabled() {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((threads, cores, seconds, busy)) = tick_with(true, &mut state, Instant::now(), read) else {
        return;
    };
    if busy {
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        tracing::info!(
            threads,
            cores = format_args!("{cores:.2}"),
            of_pc = format_args!("{:.0}%", 100.0 * cores / logical as f64),
            seconds,
            "D3D Background Thread: background shader recompilation took {cores:.2} cores ({:.0}% of the PC) over the last {seconds} s",
            100.0 * cores / logical as f64,
        );
    } else {
        tracing::info!(
            seconds,
            "D3D Background Thread: quiet again (under 0.10 core over the last {seconds} s)",
        );
    }
}

fn is_d3d_bg_thread_name(name: &str) -> bool {
    name.trim_start().starts_with(NAME_PREFIX)
}

fn busy_since(before: &[(u32, u64)], after: &[(u32, u64)]) -> (usize, u64) {
    let busy = after
        .iter()
        .map(|&(id, total)| {
            let was = before.iter().find(|&&(b, _)| b == id).map_or(0, |&(_, t)| t);
            total.saturating_sub(was)
        })
        .sum();
    (after.len(), busy)
}

fn read() -> Vec<(u32, u64)> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, INVALID_HANDLE_VALUE, LocalFree};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetThreadDescription, GetThreadTimes, OpenThread,
        THREAD_QUERY_LIMITED_INFORMATION,
    };
    SNAPSHOT_CALLS.fetch_add(1, Ordering::Relaxed);
    let ft = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
    let mut found = Vec::new();
    // SAFETY: plain read-only queries of this process's own threads; every handle is closed.
    unsafe {
        let pid = GetCurrentProcessId();
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return found;
        }
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..std::mem::zeroed()
        };
        if Thread32First(snap, &mut entry) != 0 {
            loop {
                if entry.th32OwnerProcessID == pid {
                    let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, entry.th32ThreadID);
                    if !h.is_null() {
                        let mut desc: *mut u16 = std::ptr::null_mut();
                        if GetThreadDescription(h, &mut desc) >= 0 && !desc.is_null() {
                            let mut len = 0usize;
                            while len < 128 && *desc.add(len) != 0 {
                                len += 1;
                            }
                            let name = String::from_utf16_lossy(std::slice::from_raw_parts(desc, len));
                            LocalFree(desc.cast());
                            if is_d3d_bg_thread_name(&name) {
                                let (mut c, mut e, mut k, mut u) = (
                                    FILETIME::default(),
                                    FILETIME::default(),
                                    FILETIME::default(),
                                    FILETIME::default(),
                                );
                                if GetThreadTimes(h, &mut c, &mut e, &mut k, &mut u) != 0 {
                                    found.push((entry.th32ThreadID, ft(k).saturating_add(ft(u))));
                                }
                            }
                        }
                        CloseHandle(h);
                    }
                }
                if Thread32Next(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_numbered_d3d_bg_threads_and_deltas_cleanly() {
        assert!(is_d3d_bg_thread_name("D3D Background Thread"));
        assert!(is_d3d_bg_thread_name("D3D Background Thread 4"));
        assert!(!is_d3d_bg_thread_name("larp-d3d-bg-idle"));
        assert_eq!(busy_since(&[(1, 100), (2, 50)], &[(1, 250), (3, 40)]), (2, 190));
        let before = snapshot_calls();
        let _ = read();
        assert!(snapshot_calls() > before);
    }

    #[test]
    fn disabled_by_default_and_honors_explicit_env_overrides() {
        assert!(!resolve_enabled(parse_override(None), false));
        assert!(resolve_enabled(parse_override(None), true));
        for on in ["1", "on", "TRUE", " yes "] {
            assert!(resolve_enabled(parse_override(Some(OsStr::new(on))), false), "{on}");
        }
        for off in ["0", "off", "FALSE", " no "] {
            assert!(!resolve_enabled(parse_override(Some(OsStr::new(off))), true), "{off}");
        }
        assert!(!resolve_enabled(parse_override(Some(OsStr::new(""))), false));
        assert!(resolve_enabled(parse_override(Some(OsStr::new(""))), true));
        assert!(!resolve_enabled(parse_override(Some(OsStr::new("bogus"))), false));
    }

    #[test]
    fn tick_when_disabled_runs_zero_snapshots_and_enabled_samples_every_30s() {
        let mut state = None;
        let mut reads = 0usize;
        let t0 = Instant::now();
        assert_eq!(
            tick_with(false, &mut state, t0, || {
                reads += 1;
                vec![(1, 0)]
            }),
            None
        );
        assert_eq!(reads, 0);
        assert!(state.is_none());

        // Baseline read on enable.
        assert_eq!(
            tick_with(true, &mut state, t0, || {
                reads += 1;
                vec![(1, 0)]
            }),
            None
        );
        assert_eq!(reads, 1);

        // Skipped before 30 s elapsed.
        assert_eq!(
            tick_with(true, &mut state, t0 + Duration::from_secs(29), || {
                reads += 1;
                vec![(1, 50_000_000)]
            }),
            None
        );
        assert_eq!(reads, 1);

        // Reports busy at 30 s (0.50 core = 15 s of 100 ns ticks over 30 s).
        let busy = tick_with(true, &mut state, t0 + Duration::from_secs(30), || {
            reads += 1;
            vec![(1, 150_000_000)]
        })
        .expect("busy report");
        assert_eq!(reads, 2);
        assert_eq!((busy.0, busy.2, busy.3), (1, 30, true));
        assert!((busy.1 - 0.50).abs() < 0.01);

        // Reports quiet transition once after returning below 0.10 core.
        let quiet = tick_with(true, &mut state, t0 + Duration::from_secs(60), || {
            reads += 1;
            vec![(1, 150_000_000)]
        })
        .expect("quiet report");
        assert_eq!(reads, 3);
        assert_eq!((quiet.0, quiet.2, quiet.3), (1, 30, false));

        // Stays silent while remaining quiet.
        assert_eq!(
            tick_with(true, &mut state, t0 + Duration::from_secs(90), || {
                reads += 1;
                vec![(1, 150_000_000)]
            }),
            None
        );
        assert_eq!(reads, 4);
    }
}
