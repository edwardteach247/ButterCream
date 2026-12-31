//! Names the faulting code when title code crashes.
//!
//! A vectored handler sees every exception first, so it only prints the
//! kinds that end a process (access violations and the like, and
//! breakpoints: titles assert with `int3`, fatal without a debugger) as
//! first-chance, since a handler may still take them (ntdll's loader does
//! with its own probes). What nobody handles, of any kind (an uncaught C++
//! exception too), is reported from the unhandled-exception filter
//! (`report_unhandled`, which the runtime calls ahead of the title's own)
//! and appended to the crash log, with the title's last debug output, which
//! often states the reason. Panics of ours go to the crash log too.
//!
//! Heap corruption (`0xC0000374`) is the exception: the unhandled filter
//! does not run for it, and the damaged heap cannot be used to describe it,
//! so the vectored handler reports it at once without allocating (see
//! `heap_report`).

use std::ptr::null_mut;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_STACK_OVERFLOW, HMODULE,
};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, M128A, RtlLookupFunctionEntry,
    RtlVirtualUnwind, SetUnhandledExceptionFilter, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// Frames listed per report.
pub(crate) const MAX_FRAMES: usize = 40;

/// The file crash reports are appended to, besides being printed.
static LOG: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
/// Pre-opened append handle for allocation-free `0xC0000374` reporting (`01-vodka 7fc23cf`).
static SEH_LOG: std::sync::OnceLock<std::fs::File> = std::sync::OnceLock::new();
/// Tags crash reports with `bench_mode=off|bench` for clean bug triage.
static BENCH_MODE: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// Number of scripted streaming-stop `0x80000003` breakpoints stepped over (`02-larpcity #1399`).
static STREAM_STOP_PASSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total streaming-stop breakpoints passed (`02-larpcity #1399`, `LARP_STREAM_STOP`).
pub fn stream_stop_passed() -> u64 {
    STREAM_STOP_PASSED.load(Relaxed)
}

/// Escalating streaming-pause loan floor (`>= 256 MiB`, adding `256 MiB` per pass,
/// capped by caller budget) so a stalled scripted streaming wait can proceed (`#1399`).
pub fn stream_stop_loan_bytes(passes: u64) -> u64 {
    let base = larp_titledb::w22_b2::STREAM_STOP_LEAST_BYTES;
    base.saturating_mul(passes.saturating_add(1))
}

/// Optional arena describer for diag-only `LARP_CRASH_ARENA_DUMP` (`104-favela 175b6c4`).
static ARENA_DESCRIBE: std::sync::OnceLock<fn(usize) -> Option<String>> = std::sync::OnceLock::new();

/// Points `LARP_CRASH_ARENA_DUMP` at a pager arena describer callback (`Q-2.2`).
pub fn describe_arena_with(describe: fn(usize) -> Option<String>) {
    let _ = ARENA_DESCRIBE.set(describe);
}

/// Optional callback returning the active PSO key/hash currently being compiled
/// or bound on the faulting thread (`WL-B12`, `[CLEAN-ROOM]`; wire to
/// `larp_gpu::pipeline::making_on_this_thread` via `lib.rs` re-export).
static ACTIVE_PSO: std::sync::OnceLock<fn() -> Option<String>> = std::sync::OnceLock::new();

/// Registers the active-PSO provider queried during CPU crash & panic reporting (`WL-B12`).
pub fn describe_active_pso_with(active: fn() -> Option<String>) {
    let _ = ACTIVE_PSO.set(active);
}

fn active_pso_line_from(getter: Option<fn() -> Option<String>>) -> Option<String> {
    let pso = getter?()?;
    let trimmed = pso.trim();
    (!trimmed.is_empty()).then(|| format!("  active PSO on faulting thread: {trimmed}"))
}

fn active_pso_line() -> Option<String> {
    active_pso_line_from(ACTIVE_PSO.get().copied())
}

/// Parsed Windows System Event Log `Display` Event ID `4101` (GPU TDR recovery)
/// record (`WL-B12`, `[CLEAN-ROOM]`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Display4101Event {
    time_utc: String,
    driver: String,
}

fn xml_attr<'a>(xml: &'a str, tag: &str, attr: &str) -> Option<&'a str> {
    let start = xml.find(tag)?;
    let rest = &xml[start..];
    let tag_end = rest.find('>')?;
    let header = &rest[..tag_end];
    for quote in ['\'', '"'] {
        let needle = format!("{attr}={quote}");
        if let Some(at) = header.find(&needle) {
            let val = &header[at + needle.len()..];
            if let Some(end) = val.find(quote) {
                return Some(&val[..end]);
            }
        }
    }
    None
}

fn parse_display_4101_xml(xml: &str) -> Option<Display4101Event> {
    let time_utc = xml_attr(xml, "<TimeCreated", "SystemTime")?.trim().to_owned();
    if time_utc.is_empty() {
        return None;
    }
    let mut driver = String::new();
    let mut rest = xml;
    while let Some(open) = rest.find("<Data") {
        rest = &rest[open + 5..];
        let Some(gt) = rest.find('>') else { break };
        if rest[..gt].ends_with('/') {
            rest = &rest[gt + 1..];
            continue;
        }
        rest = &rest[gt + 1..];
        let Some(close) = rest.find("</Data>") else { break };
        let val = rest[..close].trim();
        if !val.is_empty() {
            driver = val.to_owned();
            break;
        }
        rest = &rest[close + 7..];
    }
    if driver.is_empty() {
        driver = "unknown".to_owned();
    }
    Some(Display4101Event { time_utc, driver })
}

fn format_display_4101_summary(events: &[Display4101Event], window_label: &str) -> Option<String> {
    if events.is_empty() {
        return None;
    }
    let latest = &events[0];
    Some(format!(
        "  Windows Event Log Display 4101 (GPU TDR): {} event(s) in the last {window_label}; latest driver={} at {}",
        events.len(),
        latest.driver,
        latest.time_utc
    ))
}

/// Queries the Windows `System` Event Log for recent `Display` Event ID `4101`
/// GPU driver-reset (TDR) records via dynamically loaded `wevtapi.dll`
/// (`WL-B12`, `[CLEAN-ROOM]`). Bounded timeout; clean empty `Vec` on Wine or
/// restricted hosts.
fn query_recent_display_4101(window_ms: u64, max_events: usize, timeout_ms: u32) -> Vec<Display4101Event> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    type EvtHandle = isize;
    type EvtQueryFn = unsafe extern "system" fn(EvtHandle, *const u16, *const u16, u32) -> EvtHandle;
    type EvtNextFn = unsafe extern "system" fn(EvtHandle, u32, *mut EvtHandle, u32, u32, *mut u32) -> i32;
    type EvtRenderFn = unsafe extern "system" fn(EvtHandle, EvtHandle, u32, u32, *mut u16, *mut u32, *mut u32) -> i32;
    type EvtCloseFn = unsafe extern "system" fn(EvtHandle) -> i32;

    const EVT_QUERY_CHANNEL_PATH: u32 = 0x1;
    const EVT_QUERY_REVERSE_DIRECTION: u32 = 0x200;
    const EVT_RENDER_EVENT_XML: u32 = 1;

    struct WevtApi {
        query: EvtQueryFn,
        next: EvtNextFn,
        render: EvtRenderFn,
        close: EvtCloseFn,
    }
    static API: std::sync::OnceLock<Option<WevtApi>> = std::sync::OnceLock::new();
    let Some(api) = API.get_or_init(|| {
        let dll: Vec<u16> = "wevtapi.dll".encode_utf16().chain([0]).collect();
        // SAFETY: loads Windows Event Log system DLL from System32 for process lifetime.
        let module = unsafe { LoadLibraryExW(dll.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32) };
        if module.is_null() {
            return None;
        }
        let get = |name: &std::ffi::CStr| {
            // SAFETY: loaded module and NUL-terminated ASCII export name.
            unsafe { GetProcAddress(module, name.as_ptr().cast()) }
        };
        // SAFETY: exact `winevt.h` C ABI signatures.
        unsafe {
            Some(WevtApi {
                query: std::mem::transmute(get(c"EvtQuery")?),
                next: std::mem::transmute(get(c"EvtNext")?),
                render: std::mem::transmute(get(c"EvtRender")?),
                close: std::mem::transmute(get(c"EvtClose")?),
            })
        }
    }) else {
        return Vec::new();
    };

    let channel: Vec<u16> = "System".encode_utf16().chain([0]).collect();
    let xpath = format!(
        "*[System[Provider[@Name='Display'] and EventID=4101 and TimeCreated[timediff(@SystemTime) <= {window_ms}]]]"
    );
    let query_w: Vec<u16> = xpath.encode_utf16().chain([0]).collect();
    // SAFETY: NUL-terminated UTF-16 channel & XPath query strings.
    let results = unsafe {
        (api.query)(
            0,
            channel.as_ptr(),
            query_w.as_ptr(),
            EVT_QUERY_CHANNEL_PATH | EVT_QUERY_REVERSE_DIRECTION,
        )
    };
    if results == 0 {
        return Vec::new();
    }
    let want = max_events.clamp(1, 8);
    let mut handles = [0isize; 8];
    let mut returned = 0u32;
    // SAFETY: live result handle and stack output buffer of `want <= 8` handles.
    let ok = unsafe {
        (api.next)(results, want as u32, handles.as_mut_ptr(), timeout_ms, 0, &mut returned)
    };
    let mut parsed = Vec::new();
    if ok != 0 {
        let mut xml_buf = vec![0u16; 4096];
        for &event in handles.iter().take((returned as usize).min(want)) {
            if event == 0 {
                continue;
            }
            let mut used_bytes = 0u32;
            let mut props = 0u32;
            // SAFETY: live event handle and writable UTF-16 buffer whose byte capacity is passed.
            let rendered = unsafe {
                (api.render)(
                    0,
                    event,
                    EVT_RENDER_EVENT_XML,
                    (xml_buf.len() * 2) as u32,
                    xml_buf.as_mut_ptr(),
                    &mut used_bytes,
                    &mut props,
                )
            };
            if rendered != 0 {
                let units = (used_bytes as usize / 2).min(xml_buf.len());
                let trimmed = xml_buf[..units]
                    .iter()
                    .position(|&u| u == 0)
                    .unwrap_or(units);
                let xml = String::from_utf16_lossy(&xml_buf[..trimmed]);
                if let Some(ev) = parse_display_4101_xml(&xml) {
                    parsed.push(ev);
                }
            }
            // SAFETY: closes the event handle returned by `EvtNext`.
            unsafe { (api.close)(event) };
        }
    }
    // SAFETY: closes the result set returned by `EvtQuery`.
    unsafe { (api.close)(results) };
    parsed
}

fn spawn_startup_display_4101_check() {
    static CHECKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if CHECKED.swap(true, Relaxed) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-tdr-eventlog".into())
        .spawn(|| {
            const DAY_MS: u64 = 24 * 60 * 60 * 1000;
            let events = query_recent_display_4101(DAY_MS, 5, 500);
            if let Some(summary) = format_display_4101_summary(&events, "24h") {
                tracing::warn!(
                    tdr_count_24h = events.len(),
                    latest_driver = %events[0].driver,
                    latest_time = %events[0].time_utc,
                    "{}",
                    summary.trim()
                );
            }
        });
}

fn arena_dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_CRASH_ARENA_DUMP") {
        Ok(set) => !set.is_empty() && set != "0",
        Err(_) => false,
    })
}

fn pool_dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("LARP_CRASH_POOL_DUMP") {
        Ok(set) => !set.is_empty() && set != "0",
        Err(_) => false,
    })
}

#[derive(Clone, Copy)]
struct Pool {
    flags: u64,
    base: u64,
    head: u64,
    stride: u64,
}

fn pool_head_index(head: u64) -> u64 {
    head & 0x1_ffff
}

fn pool_head_is_nil(head: u64) -> bool {
    pool_head_index(head) == 0x1_ffff
}

pub fn set_bench_mode(mode: &'static str) {
    let _ = BENCH_MODE.set(mode);
}

fn bench_mode() -> &'static str {
    BENCH_MODE.get().copied().unwrap_or("off")
}

/// Also appends every unhandled-exception report and panic to `file`, so a
/// crash can be read after the console is gone.
pub fn log_crashes_to(file: std::path::PathBuf) {
    if let Some(folder) = file.parent() {
        crate::crash_dump::prepare(folder);
    }
    if LOG.set(file).is_ok() {
        if let Some(handle) = LOG
            .get()
            .and_then(|path| std::fs::OpenOptions::new().create(true).append(true).open(path).ok())
        {
            let _ = SEH_LOG.set(handle);
        }
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            print(info);
            let pso = active_pso_line().map_or_else(String::new, |l| format!("{l}\n"));
            append_to_log(&format!(
                "larp: panic on thread {:?}: {info}\n{pso}{}",
                std::thread::current().name().unwrap_or("?"),
                title_output()
            ));
        }));
    }
}

/// Appends a failure that is not an exception (the host GPU's) to the crash
/// log, with the title's last debug output, active PSO hash, and recent
/// Windows Event Log `Display 4101` TDR records (`WL-B12`), and prints it.
pub fn log_crash(text: &str) {
    let pso = active_pso_line().map_or_else(String::new, |l| format!("{l}\n"));
    let tdr = format_display_4101_summary(&query_recent_display_4101(5 * 60 * 1000, 3, 250), "5m")
        .map_or_else(String::new, |l| format!("{l}\n"));
    let text = format!("{text}\n{pso}{tdr}{}", title_output());
    eprint!("{text}");
    append_to_log(&text);
}

/// Cap `crashes.log` at 512 KiB (`32-tequesta` `3de09f8`, GPL-3.0), retaining
/// the newest 256 KiB tail whenever an append would exceed the cap.
const MAX_CRASH_LOG_BYTES: u64 = 512 * 1024;
const KEEP_CRASH_LOG_TAIL: usize = 256 * 1024;
/// Serializes `append_to_log` rotation and single-buffer writes across concurrent
/// crashing/panicking threads (`W12A-22f`, `02-larpcity` / `47-clancy-larp 98dbb10`).
static LOG_WRITE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn append_to_log(text: &str) {
    use std::io::Write;
    let Some(file) = LOG.get() else { return };
    let _guard = LOG_WRITE.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(meta) = std::fs::metadata(file)
        && meta.len() >= MAX_CRASH_LOG_BYTES
        && let Ok(bytes) = std::fs::read(file)
    {
        let start = bytes.len().saturating_sub(KEEP_CRASH_LOG_TAIL);
        let cut = bytes[start..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(start, |p| start + p + 1);
        let _ = std::fs::write(file, &bytes[cut..]);
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let report = format!(
        "unix time {now}, process {}, bench_mode={}\n{text}\n",
        std::process::id(),
        bench_mode()
    );
    let opened = std::fs::OpenOptions::new().create(true).append(true).open(file);
    if let Ok(mut f) = opened {
        let _ = f.write_all(report.as_bytes());
    }
}

/// Default hard-exit watchdog timeout (seconds) after an unhandled exception begins
/// (`LARP_CRASH_EXIT_S`, default 15 s; `0` disables). Guarantees a hung minidump or
/// title crash filter cannot wedge the process indefinitely (`W12E-2`, `W11E++-2`).
const DEFAULT_CRASH_EXIT_S: u64 = 15;
/// Maximum seconds spent gathering crash context before giving up (`W12E-2`, `W11E++-2`).
const CRASH_CONTEXT_TIMEOUT_S: u64 = 3;

fn parse_crash_exit_s(raw: Option<&str>) -> u64 {
    match raw.map(str::trim) {
        Some("") | None => DEFAULT_CRASH_EXIT_S,
        Some(v) => v.parse::<u64>().unwrap_or(DEFAULT_CRASH_EXIT_S),
    }
}

fn arm_crash_exit_timer(exit_code: u32) {
    static ARMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if ARMED.swap(true, Relaxed) {
        return;
    }
    let secs = parse_crash_exit_s(std::env::var("LARP_CRASH_EXIT_S").ok().as_deref());
    if secs == 0 {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-crash-exit".into())
        .spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(secs));
            // SAFETY: hard-exit fallback after crash reporting timed out.
            unsafe {
                windows_sys::Win32::System::Threading::TerminateProcess(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    exit_code,
                );
            }
        });
}

/// Collects crash context with a hard 3 s bound (`CRASH_CONTEXT_TIMEOUT_S`) so a
/// stalled title-output mutex or slow symbol probe cannot block minidump generation.
fn bounded_title_output() -> String {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(CRASH_CONTEXT_TIMEOUT_S);
    loop {
        if let Ok(said) = SAID.try_lock() {
            return said.iter().map(|l| format!("  title said: {l}\n")).collect();
        }
        if std::time::Instant::now() >= deadline {
            return "  title said: <unavailable: crash context timed out after 3s>\n".to_owned();
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The title's last lines of debug output, kept for crash reports.
static SAID: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const SAID_LINES: usize = 8;

/// Keeps a line of the title's debug output for the next crash report.
pub fn note_title_output(line: &str) {
    if line.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_LINES {
        said.pop_front();
    }
    said.push_back(line.to_owned());
}

/// The kept lines, one per report line; bounded to `CRASH_CONTEXT_TIMEOUT_S` (3 s)
/// if another thread holds them (it may be the one that faulted).
fn title_output() -> String {
    bounded_title_output()
}

/// Installs the handlers; call once before running title code.
pub fn report_crashes() {
    if default_on(std::env::var("LARP_STACKS_AT_KILL").ok().as_deref()) {
        STACKS_AT_KILL.store(true, std::sync::atomic::Ordering::Relaxed);
        crate::stacks::prepare_at_kill();
    }
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        unsafe { report_unhandled(info) };
        EXCEPTION_CONTINUE_SEARCH
    }
    // SAFETY: registers handlers that only read the exception they are
    // given; the title's own filter, once it sets one, takes the place of
    // ours and calls `report_unhandled` first.
    unsafe {
        AddVectoredExceptionHandler(0, Some(handler));
        SetUnhandledExceptionFilter(Some(filter));
    }
    spawn_startup_display_4101_check();
    #[cfg(feature = "diagnostics")]
    crate::tls_watch::install();
}

/// `STATUS_HEAP_CORRUPTION`: ntdll found a damaged heap block (double free,
/// write past an allocation). Nothing continues after it.
const HEAP_CORRUPTION: i32 = 0xC000_0374_u32 as i32;

/// What the vectored handler reports as it happens.
const FATAL: [i32; 7] = [
    EXCEPTION_ACCESS_VIOLATION,
    EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_PRIV_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO,
    EXCEPTION_STACK_OVERFLOW,
    EXCEPTION_BREAKPOINT,
    HEAP_CORRUPTION,
];

fn is_fatal(code: i32) -> bool {
    FATAL.contains(&code)
}

/// Faulting places that are given a full first-chance report only a few times (`04-jaxe`).
const REPORT_SITES: usize = 32;
/// Full reports each place gets as it happens; after them only a line at each power of ten.
const FULL_REPORTS: u32 = 3;

/// Lock-free first-chance fault rate limiter so a mod probing memory under its
/// own SEH handler cannot stall the thread with 35-line reports per probe.
struct Repeats {
    at: [AtomicUsize; REPORT_SITES],
    seen: [AtomicU32; REPORT_SITES],
}

#[derive(Debug, PartialEq, Eq)]
enum Verdict {
    Full,
    Count(u32),
    Nothing,
}

impl Repeats {
    const fn new() -> Self {
        Repeats {
            at: [const { AtomicUsize::new(0) }; REPORT_SITES],
            seen: [const { AtomicU32::new(0) }; REPORT_SITES],
        }
    }

    fn note(&self, at: usize) -> Verdict {
        if at == 0 {
            return Verdict::Full;
        }
        for i in 0..REPORT_SITES {
            let mut have = self.at[i].load(Relaxed);
            if have == 0 {
                have = self.at[i]
                    .compare_exchange(0, at, Relaxed, Relaxed)
                    .map_or_else(|other| other, |_| at);
            }
            if have == at {
                let n = self.seen[i].fetch_add(1, Relaxed).saturating_add(1);
                return if n <= FULL_REPORTS {
                    Verdict::Full
                } else if n >= 10 && is_power_of_ten(n) {
                    Verdict::Count(n)
                } else {
                    Verdict::Nothing
                };
            }
        }
        Verdict::Full
    }
}

fn fault_key(code: i32, at: usize, data: usize) -> usize {
    let mut key = at as u64;
    key = key.rotate_left(21) ^ u64::from(code as u32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    key = key.rotate_left(21) ^ (data as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    (key | 1) as usize
}

fn is_power_of_ten(mut n: u32) -> bool {
    while n >= 10 && n.is_multiple_of(10) {
        n /= 10;
    }
    n == 1
}

static REPEATS: Repeats = Repeats::new();

/// Console CPUs are Zen 2: titles use AMD-only instructions Intel CPUs
/// lack. Does their job instead: `clzero` (`0f 01 fc`) zeroes the 64-byte
/// line at `rax`; `monitorx`/`mwaitx` (`0f 01 fa`/`fb`) are wait hints, so
/// a spin loop around them works with mwaitx as a yield.
unsafe fn emulate_amd_only(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: the system passes valid exception pointers; the faulting
    // instruction's bytes are readable, as the CPU just fetched them.
    unsafe {
        let record = &*(*info).ExceptionRecord;
        let context = &mut *(*info).ContextRecord;
        if record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
            return false;
        }
        let code = context.Rip as *const u8;
        // Only bytes inside the faulting instruction's page are read: the next
        // page may not be mapped (`18-larpcity-neo 4c0d9f0`).
        let room = 0x1000 - (context.Rip as usize & 0xfff);
        let mut bytes = [0u8; 32];
        let n = room.min(bytes.len());
        std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n);
        let slice = &bytes[..n];
        match slice {
            [0x0f, 0x01, 0xfc, ..] => ((context.Rax & !63) as *mut u8).write_bytes(0, 64),
            [0x0f, 0x01, 0xfa, ..] => {}
            [0x0f, 0x01, 0xfb, ..] => std::thread::yield_now(),
            _ => {
                if let Some(pass) = clwb_loop(slice) {
                    // A whole write-back loop in one exception (see `clwb_loop`).
                    let limit = *gpr(context, pass.limit);
                    let base = gpr(context, pass.base);
                    *base = if *base <= limit {
                        base.wrapping_add(((limit - *base) / 64 + 1) * 64)
                    } else {
                        base.wrapping_add(64)
                    };
                    let flags = cmp_flags(*base, limit);
                    context.EFlags = context.EFlags & !CMP_FLAGS | flags;
                    context.Rip += pass.len as u64;
                    return true;
                }
                if n >= 15
                    && let Some(len) = clwb_len(bytes[..15].try_into().unwrap_or([0; 15]))
                {
                    // A write-back hint: the PC's memory is coherent, so it has nothing to do.
                    context.Rip += len as u64;
                    return true;
                }
                let Some(len) = sse4a(slice, &mut context.Anonymous.FltSave.XmmRegisters) else {
                    return false;
                };
                context.Rip += len as u64;
                return true;
            }
        }
        context.Rip += 3;
    }
    true
}

/// `clwb m8` (`66 [rex] 0f ae /6`, a memory operand), which Intel CPUs before
/// Ice Lake lack: its length, or `None` for any other instruction.
fn clwb_len(code: [u8; 15]) -> Option<usize> {
    let at = if code[1] & 0xf0 == 0x40 { 2 } else { 1 };
    if code[0] != 0x66 || code[at] != 0x0f || code[at + 1] != 0xae {
        return None;
    }
    let modrm = code[at + 2];
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = code[len] & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    Some(len)
}

/// A `clwb` write-back loop as the title's compilers build it, one cache line a
/// pass (`base` and `limit` any registers):
///
/// ```text
/// top: clwb [base]
///      add  base, 0x40
///      cmp  base, limit
///      jbe  top
/// ```
///
/// An exception costs about a microsecond and the title writes back whole
/// buffers this way while it loads, so the loop is done in one: `clwb` has
/// nothing to do on the PC, `base` ends past `limit` as the last pass leaves it.
struct ClwbLoop {
    base: u8,
    limit: u8,
    /// Bytes from `clwb` to the instruction after `jbe`.
    len: usize,
}

fn clwb_loop(code: &[u8]) -> Option<ClwbLoop> {
    // clwb [base]: 66 [40|41] 0f ae, ModRM mod 00, reg 6, no SIB or displacement.
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    // add base, 0x40: REX.W(+B) 83 /0 ib.
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | base >> 3, 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    // cmp base, limit: REX.W 39 /r with base in r/m.
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || (cmp_modrm & 7 | (cmp_rex & 1) << 3) != base {
        return None;
    }
    let limit = (cmp_modrm >> 3) & 7 | (cmp_rex & 4) << 1;
    // jbe top.
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some(ClwbLoop { base, limit, len })
}

/// The general register numbered `n` as instructions encode it.
fn gpr(context: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut context.Rax,
        1 => &mut context.Rcx,
        2 => &mut context.Rdx,
        3 => &mut context.Rbx,
        4 => &mut context.Rsp,
        5 => &mut context.Rbp,
        6 => &mut context.Rsi,
        7 => &mut context.Rdi,
        8 => &mut context.R8,
        9 => &mut context.R9,
        10 => &mut context.R10,
        11 => &mut context.R11,
        12 => &mut context.R12,
        13 => &mut context.R13,
        14 => &mut context.R14,
        _ => &mut context.R15,
    }
}

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
const CMP_FLAGS: u32 = 0x8d5;

/// SSE4a's `extrq`/`insertq` (register forms, the only ones there are) on
/// the saved XMM registers; returns the instruction's length. `code` is the
/// page-bounded snapshot of the faulting instruction's readable bytes.
fn sse4a(code: &[u8], xmm: &mut [M128A; 16]) -> Option<usize> {
    if code.len() < 2 {
        return None;
    }
    let prefix = code[0];
    let (rex, at) = if code[1] & 0xf0 == 0x40 {
        (code[1], 2)
    } else {
        (0, 1)
    };
    let op = *code.get(at + 1)?;
    if !matches!(prefix, 0x66 | 0xf2) || *code.get(at)? != 0x0f || !matches!(op, 0x78 | 0x79) {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    if modrm >> 6 != 3 {
        return None;
    }
    let dst = usize::from((modrm >> 3) & 7 | (rex & 4) << 1);
    let src = usize::from(modrm & 7 | (rex & 1) << 3);
    let immediate = op == 0x78;
    let (fields, len) = if immediate {
        ((*code.get(at + 3)?, *code.get(at + 4)?), at + 5)
    } else {
        // extrq reads its fields from src's low half, insertq from its high.
        let f = if prefix == 0x66 { xmm[src].Low } else { xmm[src].High as u64 };
        ((f as u8, (f >> 8) as u8), at + 3)
    };
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if prefix == 0x66 {
        // extrq: register form takes its fields from src, works on dst.
        if immediate && (modrm >> 3) & 7 != 0 {
            return None;
        }
        let target = if immediate { src } else { dst };
        xmm[target].Low = (xmm[target].Low >> at_bit) & mask;
    } else {
        let value = (xmm[src].Low & mask) << at_bit;
        xmm[dst].Low = xmm[dst].Low & !(mask << at_bit) | value;
    }
    Some(len)
}

/// Frame-pool "no room" `int3` in retail `b99f876b74d4a77f` and the site that
/// reads a pool's packed low/high word (`09-darner 62dfe406`).
const POOL_BREAK: (usize, [u8; 5]) = (0x31f50, [0xcc, 0x48, 0x89, 0xe9, 0xe8]);
const POOL_STATE_READ: (usize, [u8; 11]) = (
    0x31ee0,
    [0x48, 0x8d, 0x05, 0x59, 0xc4, 0x77, 0x07, 0x4e, 0x8b, 0x34, 0xe0],
);
/// Continuation after the read and flag test (with state reloaded into `r14`).
const POOL_GOES_ON: usize = 0x31ef4;
/// Array of the six per-frame graphics pool state words.
const POOL_STATES: usize = 0x77a_e340;
/// Maximum wait for frame-pool initialization during startup.
const POOL_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

#[derive(Debug, PartialEq, Eq)]
enum PoolBreak {
    Other,
    NeverSetUp,
    GoesOn { state: u64, at: u64 },
}

/// Waits when a worker hits the `+0x31f50` frame-pool `int3` during startup
/// after reading `0` before the setup thread has initialized the six pool words
/// (`09-darner 62dfe406`). Leaves non-zero (genuinely full) pools untouched.
///
/// # Safety
/// `info` is a live `EXCEPTION_POINTERS` delivered by Windows VEH.
unsafe fn pool_not_set_up_yet(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: `info` and its record/context pointers are valid for the VEH call.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_BREAKPOINT {
        return false;
    }
    let at = record.ExceptionAddress as usize;
    let started = std::time::Instant::now();
    let read = |addr: u64, buf: &mut [u8]| diagnostic_read(addr as usize, buf);
    match pool_goes_on(at, context.R12, context.R14, || module_of(at), read, POOL_WAIT) {
        PoolBreak::Other => false,
        PoolBreak::NeverSetUp => {
            tracing::warn!(
                pool = context.R12,
                "crash: title queried uninitialized frame pool and it remained 0 after wait; leaving stop"
            );
            false
        }
        PoolBreak::GoesOn { state, at } => {
            static TOLD: AtomicU32 = AtomicU32::new(0);
            if TOLD.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(
                    pool = context.R12,
                    waited_ms = started.elapsed().as_millis() as u64,
                    "crash: waited for startup frame-pool initialization; resuming allocation"
                );
            }
            context.R14 = state;
            context.Rip = at;
            true
        }
    }
}

fn pool_goes_on(
    at: usize,
    r12: u64,
    r14: u64,
    site: impl FnOnce() -> Option<String>,
    read: impl Fn(u64, &mut [u8]) -> bool,
    most: std::time::Duration,
) -> PoolBreak {
    if r14 != 0 || r12 >= 6 {
        return PoolBreak::Other;
    }
    let Some(site) = site() else {
        return PoolBreak::Other;
    };
    let Some((module, offset)) = split_module_offset(&site) else {
        return PoolBreak::Other;
    };
    if !is_retail_image(module) || offset != POOL_BREAK.0 {
        return PoolBreak::Other;
    }
    let Some(base) = at.checked_sub(POOL_BREAK.0) else {
        return PoolBreak::Other;
    };
    let (mut here, mut code) = ([0u8; 5], [0u8; 11]);
    if !read(at as u64, &mut here)
        || here != POOL_BREAK.1
        || !read((base + POOL_STATE_READ.0) as u64, &mut code)
        || code != POOL_STATE_READ.1
    {
        return PoolBreak::Other;
    }
    let word = (base + POOL_STATES + r12 as usize * 8) as u64;
    let state = || {
        let mut bytes = [0u8; 8];
        read(word, &mut bytes).then(|| u64::from_le_bytes(bytes))
    };
    match pool_written(state, most) {
        Some(state) => PoolBreak::GoesOn { state, at: (base + POOL_GOES_ON) as u64 },
        None => PoolBreak::NeverSetUp,
    }
}

fn pool_written(state: impl Fn() -> Option<u64>, most: std::time::Duration) -> Option<u64> {
    let started = std::time::Instant::now();
    loop {
        match state()? {
            0 if started.elapsed() < most => std::thread::sleep(std::time::Duration::from_millis(1)),
            0 => return None,
            now => return Some(now),
        }
    }
}

/// Known benign title `int3` assertion sites whose `int3; jmp short` (`0xcc 0xeb`)
/// sequence recovers cleanly when stepped over (`09-darner` `ab62c477`).
/// ButterCream names the prepared image `larp-image-<hash16>.dll`.
const BENIGN_ASSERTS: &[(&str, &str)] = &[
    ("larp-image-b99f876b74d4a77f", "+0x2279daa"),
    // Retail 1.0.2.1 lock-free strRef race (`lock cmpxchg` lost to `+0x4fefc40` writer);
    // `+0x4e7acd8` already jumps directly to `+0x4e7ac86` (`return false`).
    ("larp-image-b99f876b74d4a77f", "+0x4e7acd7"),
];

/// Retail 1.0.2.1 `+0x4e7ad76` (`int3; jmp +0x4e7ace5`) fires when unlocked reader
/// `+0x4e7ac17` observes bit 31 (`0x80000000`) held by `+0x4fefc40`'s `lock xadd`
/// during teardown/swap (proven in `crash-1798405782-3648.dmp`: `esi=0xd004fe34`
/// flipped to `0x0fffffff` ms later). Redirecting to `+0x4e7ac86` (`return false`)
/// matches sibling `+0x4e7acd7` instead of stepping into `+0x4e7ace5` (`return true`).
const STR_REF_RACE_ASSERT_RVA: usize = 0x4e7ad76;
const STR_REF_RACE_ASSERT_BYTES: [u8; 6] = [0xcc, 0xe9, 0x69, 0xff, 0xff, 0xff];
const STR_REF_RACE_RET_FALSE_RVA: usize = 0x4e7ac86;
const STR_REF_RACE_RET_FALSE_BYTES: [u8; 4] = [0x31, 0xc0, 0xeb, 0xab];

fn str_ref_race_redirect_target(
    site: &str,
    at: usize,
    assert_bytes: [u8; 6],
    ret_bytes: [u8; 4],
) -> Option<u64> {
    let (module, off) = split_module_offset(site)?;
    if !is_retail_image(module)
        || off != STR_REF_RACE_ASSERT_RVA
        || assert_bytes != STR_REF_RACE_ASSERT_BYTES
        || ret_bytes != STR_REF_RACE_RET_FALSE_BYTES
    {
        return None;
    }
    let base = at.checked_sub(STR_REF_RACE_ASSERT_RVA)?;
    Some(base.checked_add(STR_REF_RACE_RET_FALSE_RVA)? as u64)
}

/// Whether the byte following `int3` begins a recovery jump (`jmp rel8`, `jmp rel32`,
/// `mov`, `xor`, etc.) when `LARP_SKIP_TITLE_ASSERTS=1` is explicitly enabled.
fn goes_on_after(next: u8) -> bool {
    matches!(next, 0xeb | 0xe9)
}

/// Steps past a known benign title watchdog `int3` (`0xcc 0xeb`) before fatal
/// reporting, preventing 1-minute soft-hang watchdog kills during long shader
/// compiles (`+0x2279daa`).
///
/// # Safety
/// `info` is a live `EXCEPTION_POINTERS` delivered by Windows VEH.
unsafe fn skip_title_assert(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: `info` and its record/context pointers are valid for the VEH call.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    if record.ExceptionCode != EXCEPTION_BREAKPOINT {
        return false;
    }
    let at = context.Rip as usize;
    if !readable(at, 2) {
        return false;
    }
    // SAFETY: `readable(at, 2)` confirmed `[at, at + 2)` is committed readable memory.
    let code = unsafe { [*(at as *const u8), *((at + 1) as *const u8)] };
    if code[0] != 0xcc {
        return false;
    }
    let Some(site) = module_of(at) else {
        return false;
    };
    if let Some(base) = at.checked_sub(STR_REF_RACE_ASSERT_RVA)
        && split_module_offset(&site)
            .is_some_and(|(m, off)| is_retail_image(m) && off == STR_REF_RACE_ASSERT_RVA)
    {
        let ret_at = base.wrapping_add(STR_REF_RACE_RET_FALSE_RVA);
        if readable(at, 6) && readable(ret_at, 4) {
            // SAFETY: `readable` confirmed both byte windows are committed readable memory.
            let assert_bytes = unsafe { *(at as *const [u8; 6]) };
            let ret_bytes = unsafe { *(ret_at as *const [u8; 4]) };
            if let Some(target) = str_ref_race_redirect_target(&site, at, assert_bytes, ret_bytes) {
                static RACE_LOGGED: std::sync::atomic::AtomicU32 =
                    std::sync::atomic::AtomicU32::new(0);
                if RACE_LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        site = %site,
                        redirect = format_args!("{target:#x}"),
                        "crash: redirected retail strRef bit-31 TOCTOU assert (+0x4e7ad76 -> +0x4e7ac86 false)"
                    );
                }
                context.Rip = target;
                return true;
            }
        }
    }
    let is_stream_stop = split_module_offset(&site)
        .is_some_and(|(m, off)| is_retail_image(m) && off == larp_titledb::w22_b2::STREAM_STOP_RVA);
    if is_stream_stop && std::env::var_os("LARP_STREAM_STOP").is_some_and(|v| v == "0") {
        return false;
    }
    let known = code[1] == 0xeb
        && BENIGN_ASSERTS
            .iter()
            .any(|(image, offset)| site.starts_with(image) && site.ends_with(offset));
    let forced = !known
        && goes_on_after(code[1])
        && site.starts_with("larp-image-")
        && std::env::var_os("LARP_SKIP_TITLE_ASSERTS").is_some_and(|v| v == "1");
    if !known && !forced {
        return false;
    }
    if is_stream_stop {
        let passes = STREAM_STOP_PASSED.fetch_add(1, Relaxed) + 1;
        if passes.is_power_of_two() {
            tracing::warn!(
                passes,
                loan_mib = stream_stop_loan_bytes(passes) >> 20,
                "stream_stop: passed scripted streaming-stop int3 (#1399, LARP_STREAM_STOP=0 disables)"
            );
        }
    }
    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        tracing::warn!(
            site = %site,
            bytes = format_args!("{:#04x} {:#04x}", code[0], code[1]),
            known,
            "crash: stepped over recoverable title int3 watchdog assert"
        );
    }
    context.Rip = (at as u64).wrapping_add(1);
    true
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // A fault raised inside the heap-corruption report (e.g. unwinding a
    // damaged frame) must bypass recovery, emulation, and recursive reporting.
    if heap_report::reporting_on_this_thread() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // an instruction of the console's CPU this one lacks: emulated, the title goes on
    // SAFETY: the system passes valid exception pointers.
    if unsafe { (*(*info).ExceptionRecord).ExceptionCode } == EXCEPTION_ILLEGAL_INSTRUCTION {
        // SAFETY: the faulting thread's context, for the exception being dispatched.
        let r = unsafe { crate::console_insn::emulate(&mut *(*info).ContextRecord) };
        if r != 0 {
            return r;
        }
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { emulate_amd_only(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // NS3-1.5 (`W23A-4` #1405): pack-entry null-type read -> NO_TYPE (0xff).
    // SAFETY: the system passes valid exception pointers.
    if unsafe { crate::entry_type::answer(&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { pool_not_set_up_yet(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { skip_title_assert(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // Opt-in parachute mission null-receiver guard (`LARP_PARACHUTE_GUARD=1`, `01-vodka`).
    // SAFETY: the system passes valid exception pointers.
    if unsafe { crate::parachute_guard::recover(&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // Checked retail 1.0.2.1 script handle-release and entity-search guards (`LARP_SCRIPT_GUARD=0` disables).
    // SAFETY: the system passes valid exception pointers.
    if unsafe {
        let fault = &*(*info).ExceptionRecord;
        fault.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
            && crate::script_guard::recover(fault, &mut *(*info).ContextRecord)
    } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: as above.
    let (code, at, data) = unsafe {
        let record = &*(*info).ExceptionRecord;
        let data = if record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2 {
            record.ExceptionInformation[1]
        } else {
            0
        };
        (record.ExceptionCode, record.ExceptionAddress as usize, data)
    };
    if code == HEAP_CORRUPTION {
        // SAFETY: `info` points to the live heap-corruption exception being dispatched.
        unsafe { heap_report::report(info) };
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if heap_report::started() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    if is_fatal(code) {
        if crate::stacks::writing_at_kill() {
            crate::stacks::give_up_at_kill();
        }
        // SAFETY: `info` points to live exception record and context for this VEH call.
        unsafe { crate::fixup_miss::report(&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
        match REPEATS.note(fault_key(code, at, data)) {
            // SAFETY: as above.
            Verdict::Full => unsafe { report("first-chance exception", info, false) },
            Verdict::Count(n) => eprintln!(
                "larp: first-chance exception {:#010x} at {} again: {n} times so far (the full report is said {FULL_REPORTS} times for one fault at one place)",
                code as u32,
                locate(at)
            ),
            Verdict::Nothing => {}
        }
        // SAFETY: as above.
        if unsafe { kills_itself(&*(*info).ExceptionRecord) } && stacks_at_kill() {
            crate::stacks::dump_at_kill();
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// `mov dword ptr [0], <imm32>` prefix used by the title's deliberate self-kill watchdog.
const KILL_CODE: [u8; 7] = [0xc7, 0x04, 0x25, 0, 0, 0, 0];

/// True when `record` writes to address `0` via `KILL_CODE` (page-checked so
/// arbitrary null-pointer faults do not trigger full thread-stack dumps).
///
/// # Safety
/// `record` refers to a live exception record being dispatched on this thread.
unsafe fn kills_itself(record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD) -> bool {
    let at = record.ExceptionAddress as usize;
    if !writes_zero(record) {
        return false;
    }
    diagnostic_bytes::<7>(at).is_some_and(|bytes| bytes == KILL_CODE)
}

/// A write to address 0: how the title kills itself on purpose. Its
/// watchdog (`hooks::HEARTBEAT`) writes there 30 s after the frame loop
/// stops (`+0x23cf683`).
fn writes_zero(record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD) -> bool {
    record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && record.ExceptionInformation[0] == 1
        && record.ExceptionInformation[1] == 0
}

static STACKS_AT_KILL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Default-ON kill stack dump (pre-spawned in [`report_crashes`]); set
/// `LARP_STACKS_AT_KILL=0` to disable.
fn stacks_at_kill() -> bool {
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    STACKS_AT_KILL.load(std::sync::atomic::Ordering::Relaxed)
        && !DONE.swap(true, std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn default_on(value: Option<&str>) -> bool {
    !value.is_some_and(|v| ["0", "off", "false", "no"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

/// For an unhandled-exception filter: reports the exception that is about
/// to end the process, and appends it to the crash log.
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched.
pub unsafe fn report_unhandled(info: *const EXCEPTION_POINTERS) {
    // SAFETY: forwarded from the caller.
    let code = unsafe { (*(*info).ExceptionRecord).ExceptionCode };
    if code == HEAP_CORRUPTION {
        // SAFETY: forwarded from the caller.
        unsafe { heap_report::report(info) };
        return;
    }
    if heap_report::started() {
        return;
    }
    arm_crash_exit_timer(code as u32);
    // SAFETY: forwarded from the caller.
    unsafe { report("unhandled exception", info, true) };
    // SAFETY: as above.
    unsafe { dump(info) };
}

/// Writes a memory dump next to the crash log (`LARP_CRASH_DUMP`, see
/// [`crate::crash_dump`]) and logs where it landed (`#6188`).
///
/// # Safety
/// See [`report_unhandled`].
unsafe fn dump(info: *const EXCEPTION_POINTERS) {
    // SAFETY: forwarded from the caller.
    let line = match unsafe { crate::crash_dump::write(info) } {
        Ok((path, size)) => format!("larp: memory dump written: {} ({} MB)", path.display(), size >> 20),
        Err(why) => format!("larp: no memory dump: {why}"),
    };
    eprintln!("{line}");
    append_to_log(&line);
}

/// The bytes at `at` as hex, as many as the longest x86 instruction (15),
/// but none past the end of `at`'s page: the next page may not be mapped.
/// For an instruction the CPU refused, they name it (`0f 01 fd` is
/// `rdpru`), which the address alone does not.
///
/// # Safety
/// `at`'s page is readable.
unsafe fn instruction_bytes(at: usize) -> String {
    let n = (0x1000 - (at & 0xfff)).min(15);
    // SAFETY: `n` bytes from `at` stay inside its page, which the caller
    // says is readable.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, n) };
    let hex: Vec<_> = bytes.iter().map(|b| format!("{b:02x}")).collect();
    hex.join(" ")
}

/// Reads `bytes.len()` bytes from `address` via `ReadProcessMemory` so stale or
/// unmapped diagnostic pointers return `false` instead of faulting (`01-vodka 7fc23cf`).
fn diagnostic_read(address: usize, bytes: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if address == 0 || address.checked_add(bytes.len()).is_none() {
        return false;
    }
    let mut copied = 0usize;
    // SAFETY: `bytes` is a valid writable slice; the kernel validates `address`.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut copied,
        )
    };
    ok != 0 && copied == bytes.len()
}

fn diagnostic_bytes<const N: usize>(address: usize) -> Option<[u8; N]> {
    let mut bytes = [0u8; N];
    diagnostic_read(address, &mut bytes).then_some(bytes)
}

/// Reads a `u32` only when `[at, at + 4)` is committed readable memory.
fn read_u32_if_readable(at: usize) -> Option<u32> {
    if at == 0 || !readable(at, size_of::<u32>()) {
        return None;
    }
    // SAFETY: `[at, at + 4)` is committed readable memory per `readable`.
    Some(unsafe { (at as *const u32).read_unaligned() })
}

/// Reads a `usize` only when `[at, at + size_of::<usize>())` is committed
/// readable memory.
pub(crate) fn read_usize_if_readable(at: usize) -> Option<usize> {
    if at == 0 || !readable(at, size_of::<usize>()) {
        return None;
    }
    // SAFETY: `[at, at + size_of::<usize>())` is committed readable memory per `readable`.
    Some(unsafe { (at as *const usize).read_unaligned() })
}

/// Reads a NUL-terminated byte string up to `max_len` bytes, checking
/// page-by-page with [`readable`] so dangling pointers never fault in the crash handler.
fn read_cstr_if_readable(at: usize, max_len: usize) -> Option<String> {
    if at == 0 || max_len == 0 {
        return None;
    }
    let mut cur = at;
    let mut buf = Vec::new();
    while buf.len() < max_len {
        let remain = max_len - buf.len();
        let room_in_page = 0x1000 - (cur & 0xfff);
        let take = remain.min(room_in_page);
        if !readable(cur, take) {
            return None;
        }
        // SAFETY: `[cur, cur + take)` is committed readable memory per `readable`.
        let slice = unsafe { std::slice::from_raw_parts(cur as *const u8, take) };
        if let Some(nul) = slice.iter().position(|&b| b == 0) {
            buf.extend_from_slice(&slice[..nul]);
            return Some(String::from_utf8_lossy(&buf).into_owned());
        }
        buf.extend_from_slice(slice);
        cur = cur.checked_add(take)?;
    }
    Some(format!("{}...", String::from_utf8_lossy(&buf)))
}

/// Reads the title TLS block's `+0x180..+0x1d0` diagnostic words only when
/// `block` is committed readable memory.
fn read_tls_block_words_at(block: usize) -> Option<(usize, [u64; 10])> {
    if block == 0 || block.checked_add(0x1D0).is_none() || !readable(block, 0x1D0) {
        return None;
    }
    let mut words = [0u64; 10];
    for (i, word) in words.iter_mut().enumerate() {
        // SAFETY: `[block, block + 0x1D0)` is committed readable memory per `readable`.
        *word = unsafe { ((block + 0x180 + i * 8) as *const u64).read_unaligned() };
    }
    Some((block, words))
}

/// Whether `len` bytes at `address` are committed memory that reads do not
/// fault on (no guard page, some access), queried via `VirtualQuery`.
pub(crate) fn readable(address: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let mut at = address;
    while at < end {
        // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: reads the address space's bookkeeping, not `at` itself.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0
            || info.State != MEM_COMMIT
            || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0
            || info.Protect & 0xff == 0
        {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

/// MSVC's code for a C++ `throw`, and its magic first parameter.
const CPP_EXCEPTION: i32 = 0xE06D_7363_u32 as i32;
const CPP_MAGIC: usize = 0x1993_0520;

/// What a C++ throw threw: the decorated name of its type, then its value
/// where that names the cause (an integer, e.g. an HRESULT; a standard
/// exception's message).
///
/// # Safety
/// `p` are the parameters of a live MSVC throw (`p[0]` the magic).
unsafe fn thrown(p: &[usize]) -> Option<String> {
    if p.len() < 4 || p[0] != CPP_MAGIC || p[2] == 0 || p[3] == 0 {
        return None;
    }
    const MAX_CATCHABLE_TYPES: usize = 64;
    let rva = |at: usize| -> Option<usize> {
        let value = read_u32_if_readable(at)? as usize;
        (value != 0).then_some(value)
    };
    let types = p[3].checked_add(rva(p[2].checked_add(12)?)?)?;
    let count = read_u32_if_readable(types)? as usize;
    if count == 0 || count > MAX_CATCHABLE_TYPES {
        return None;
    }
    let name = |i: usize| -> Option<String> {
        let entry = types.checked_add(4usize.checked_add(i.checked_mul(4)?)?)?;
        let catchable = p[3].checked_add(rva(entry)?)?;
        let descriptor = p[3].checked_add(rva(catchable.checked_add(4)?)?)?;
        let at = descriptor.checked_add(16)?;
        read_cstr_if_readable(at, 256)
    };
    let first = name(0)?;
    let value = match first.as_str() {
        ".H" | ".I" | ".J" | ".K" if p[1] != 0 => {
            if let Some(value) = read_u32_if_readable(p[1]) {
                format!(" = {value:#010x}")
            } else {
                String::new()
            }
        }
        _ if (0..count).any(|i| name(i).as_deref() == Some(".?AVexception@std@@")) => {
            if let Some(at) = (p[1] != 0).then(|| p[1].checked_add(size_of::<usize>())).flatten()
                && let Some(message) = read_usize_if_readable(at)
                && let Some(text) = read_cstr_if_readable(message, 512)
            {
                format!(": {text}")
            } else {
                String::new()
            }
        }
        _ => String::new(),
    };
    Some(format!("{first}{value}"))
}

/// Retail 1.0.2.1 title image prefix (`larp-image-<blake3[..16]>.dll`).
const RETAIL_IMAGE_PREFIX: &str = "larp-image-b99f876b74d4a77f";

fn is_retail_image(module: &str) -> bool {
    let lower = module.to_ascii_lowercase();
    lower.starts_with(RETAIL_IMAGE_PREFIX) || lower == "game_scarlett_master.exe"
}

fn split_module_offset(site: &str) -> Option<(&str, usize)> {
    let (module, off_hex) = site.rsplit_once("+0x")?;
    let offset = usize::from_str_radix(off_hex, 16).ok()?;
    Some((module, offset))
}

/// Known retail 1.0.2.1 title assertion RVAs and the registers carrying their
/// diagnostics (offsets and meanings attributed to `46-ravana 9c7fadae`/`c29bb994`, `#1400`, `#1399`).
const KNOWN_STOPS: [(usize, &str); 7] = [
    (
        0x3_1F50,
        "title assertion: per-frame graphics pool exhausted at top (r12=pool, r14=bottom|(top<<32), r15=requested top)",
    ),
    (
        0x3_202C,
        "title assertion: per-frame graphics pool exhausted at bottom (r12=pool, r14=bottom|(top<<32), rsi=requested bottom)",
    ),
    (
        larp_titledb::rvadb::w24::series_s_heap::HEAP_OOM_ASSERT_RVA,
        "title assertion: main graphics heap out of room (Series S retail 1,277 MiB filled, e.g. under RT; hooks::capacities lifts to 3,840 MiB WC_HEAP and poolfix floor keeps >= 2,199 MiB when host RAM >= 16 GiB)",
    ),
    (
        0x4DA_6315,
        "title assertion: resource pointer outside its data blocks (rdx=pointer, rax=blocks)",
    ),
    (
        0x524_8F91,
        "title assertion: worker-thread object pool full / empty free list (rcx=pool, eax=head, 0x1fffe=empty; LARP_POOL_ROOM doubles these pools unless set to 0)",
    ),
    (
        0x27_EFBE,
        "stale job worker: object destroyed while queued (#1400; LARP_STALE_JOB_GUARD=0 disables pre-lock guard)",
    ),
    (
        0x227_9DAA,
        "scripted streaming-stop watchdog int3 (#1399; LARP_STREAM_STOP=0 disables step-over and loan floor)",
    ),
];

fn known_stop(offset: usize) -> Option<&'static str> {
    KNOWN_STOPS
        .iter()
        .find(|&&(known, _)| known == offset)
        .map(|&(_, meaning)| meaning)
}

/// Guard so sibling thread stacks are dumped at most once for a title watchdog abort.
static WATCHDOG_STACKS_DUMPED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Recognizes the retail 1.0.2.1 title's hang watchdog abort (`08-victory-xmem`):
/// deliberate store to address 0 after 30 s without a frame heartbeat or a 300 s
/// watched entry (`+0x2215c35`, `+0x2215da9`, `+0x23cf683`).
fn title_watchdog_reason(
    module: &str,
    offset: usize,
    code: &[u8],
    written: Option<usize>,
    rbx: u64,
    rbp: u64,
) -> Option<String> {
    const STORE_TO_ZERO: [u8; 7] = [0xc7, 0x04, 0x25, 0, 0, 0, 0];
    let value: u32 = match offset {
        0x23c_f683 => 0x4d8b_d421,
        0x221_5c35 | 0x221_5da9 => 0,
        _ => return None,
    };
    if written != Some(0) {
        return None;
    }
    if !is_retail_image(module) {
        return None;
    }
    let mut expected = [0u8; 11];
    expected[..7].copy_from_slice(&STORE_TO_ZERO);
    expected[7..].copy_from_slice(&value.to_le_bytes());
    if !code.starts_with(&expected) {
        return None;
    }
    let why = if rbx == 0 && rbp == 0 {
        "no frame heartbeat for 30 s".to_owned()
    } else {
        format!("a watched entry 300 s old (countdown {rbp})")
    };
    let during = if value != 0 {
        ", via the GPU wait handler (+0x23cf6a0)"
    } else {
        ""
    };
    Some(format!(
        "title hang watchdog: {why}{during}; the cause is the thread that stopped, not this one"
    ))
}

/// Checks whether recent title output indicates corrupt `packs.rpf` reads (`01-vodka #927`).
fn packs_rpf_hint(title_log: &str) -> Option<&'static str> {
    let lower = title_log.to_ascii_lowercase();
    if lower.contains("packs.rpf") && (lower.contains("error") || lower.contains("fail") || lower.contains("corrupt")) {
        Some("hint: recent title output reported packs.rpf read failures — verify your game files and try again")
    } else {
        None
    }
}

/// Checks whether an unexpected access-violation target `address` is a single
/// flipped bit away (`bit >= 12`) from a live mapped region (`WL2-E1`, RAM/XMP/OC
/// instability diagnostic). Skips null-pointer struct offsets (`< 1 MiB`, e.g.
/// `grcContext + 0x12810` from GH #90) and `usize::MAX`.
const ONE_BIT_OFF_NULL_STRUCT_FLOOR: usize = 0x10_0000;

fn one_bit_off(address: usize, is_mapped: impl Fn(usize) -> bool) -> Option<(usize, u32)> {
    if address < ONE_BIT_OFF_NULL_STRUCT_FLOOR || address == usize::MAX || is_mapped(address) {
        return None;
    }
    for bit in 12..usize::BITS {
        let candidate = address ^ (1usize << bit);
        if candidate >= ONE_BIT_OFF_NULL_STRUCT_FLOOR
            && candidate < 0x0000_8000_0000_0000
            && is_mapped(candidate)
        {
            return Some((candidate, bit));
        }
    }
    None
}

/// Returns `true` when `bytes` starts with an x86-64 `mov` (`REX? 88/89/8A/8B`)
/// dereferencing `[base + disp8/disp32]` where `regs[base] == 0` and the
/// sign-extended displacement matches `fault_addr` (e.g. `4c 8b 91 10 28 01 00`
/// = `mov r10, [rcx + 0x12810]` with `rcx == 0`, GH #90).
fn is_null_base_mov_deref(bytes: &[u8], fault_addr: usize, regs: &[u64; 16]) -> bool {
    let (rex, rest) = match bytes.first().copied() {
        Some(b @ 0x40..=0x4f) => (b, &bytes[1..]),
        _ => (0, bytes),
    };
    let Some(&op) = rest.first() else { return false };
    if !matches!(op, 0x88 | 0x89 | 0x8a | 0x8b) {
        return false;
    }
    let Some(&modrm) = rest.get(1) else { return false };
    let mode = (modrm >> 6) & 3;
    let rm_low = modrm & 7;
    if rm_low == 4 || !matches!(mode, 1 | 2) {
        return false;
    }
    let base_idx = usize::from(rm_low | ((rex & 1) << 3));
    if regs[base_idx] != 0 {
        return false;
    }
    let disp_opt = match mode {
        1 => rest.get(2).map(|&d| (d as i8) as isize as usize),
        2 => rest
            .get(2..6)
            .and_then(|s| s.try_into().ok())
            .map(|arr| i32::from_le_bytes(arr) as isize as usize),
        _ => None,
    };
    disp_opt == Some(fault_addr)
}

fn one_bit_off_hint(address: usize, null_base_deref: bool) -> Option<String> {
    if null_base_deref {
        return None;
    }
    let (candidate, bit) = one_bit_off(address, |addr| query(addr).is_some_and(|info| {
        info.State == windows_sys::Win32::System::Memory::MEM_COMMIT
    }))?;
    Some(format!(
        "hint: faulting address {address:#x} is 1 bit off (bit {bit}) from committed address {candidate:#x} — possible unstable RAM/XMP/EXPO or OC bit flip"
    ))
}

/// # Safety
/// See [`report_unhandled`].
unsafe fn report(what: &str, info: *const EXCEPTION_POINTERS, to_file: bool) {
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    let code = record.ExceptionCode;
    if code == HEAP_CORRUPTION {
        // SAFETY: forwarded from the caller.
        unsafe { heap_report::report(info) };
        return;
    }
    if heap_report::started() {
        return;
    }
    let at = record.ExceptionAddress as usize;
    let p = record.ExceptionInformation;
    let site = module_of(at);
    let parsed_site = site.as_deref().and_then(split_module_offset);
    let watchdog = if code == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && p[0] == 1
        && readable(at, 11)
        && let Some((module, offset)) = parsed_site
    {
        // SAFETY: `readable(at, 11)` confirmed `[at, at + 11)` is committed readable memory.
        let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 11) };
        title_watchdog_reason(module, offset, bytes, Some(p[1]), context.Rbx, context.Rbp)
    } else {
        None
    };
    let known = parsed_site
        .filter(|(module, _)| is_retail_image(module))
        .and_then(|(_, offset)| known_stop(offset));
    let detail = if code == EXCEPTION_ACCESS_VIOLATION {
        let kind = match p[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        format!(" ({kind} {:#x}: {})", p[1], memory_at(p[1]))
    } else if code == CPP_EXCEPTION && record.NumberParameters >= 4 && p[0] == CPP_MAGIC {
        // SAFETY: a live MSVC throw, guarded by `readable`.
        match unsafe { thrown(&p) } {
            Some(thrown) => format!(" (C++ {thrown} thrown)"),
            None => " (C++ exception metadata unavailable)".into(),
        }
    } else if (code == EXCEPTION_ILLEGAL_INSTRUCTION || code == EXCEPTION_PRIV_INSTRUCTION) && readable(at, 1) {
        // SAFETY: `at`'s page is readable, checked above.
        format!(" (code {})", unsafe { instruction_bytes(at) })
    } else {
        String::new()
    };
    // Printed line by line (a fault while unwinding must not lose the
    // lines before it), and kept for the file.
    let mut text = String::new();
    let mut line = |l: String| {
        eprintln!("{l}");
        text.push_str(&l);
        text.push('\n');
    };
    let location = site.unwrap_or_else(|| format!("{at:#x}"));
    line(format!(
        "larp: {what} {:#010x} at {location}{detail}",
        code as u32,
    ));
    if let Some(pso) = active_pso_line() {
        line(pso);
    }
    if let Some(why) = &watchdog {
        line(format!("  {why}"));
    }
    if let Some(why) = known {
        line(format!("  known stop: {why}"));
    }
    if code == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && watchdog.is_none()
        && known.is_none()
    {
        let regs = [
            context.Rax,
            context.Rcx,
            context.Rdx,
            context.Rbx,
            context.Rsp,
            context.Rbp,
            context.Rsi,
            context.Rdi,
            context.R8,
            context.R9,
            context.R10,
            context.R11,
            context.R12,
            context.R13,
            context.R14,
            context.R15,
        ];
        let null_base_deref = readable(at, 8) && {
            // SAFETY: `readable(at, 8)` confirmed `[at, at + 8)` is committed readable memory.
            let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, 8) };
            is_null_base_mov_deref(bytes, p[1], &regs)
        };
        if let Some(hint) = one_bit_off_hint(p[1], null_base_deref) {
            line(format!("  {hint}"));
        }
    }
    // A crash a refused commit may explain: the refusal and the system's
    // commit, with what the player can do, before the frames too (`W9A-9`).
    if to_file && let Some(note) = commit_note(record) {
        for l in note.lines() {
            line(l.to_owned());
        }
    }
    line(format!(
        "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
        context.Rax,
        context.Rbx,
        context.Rcx,
        context.Rdx,
        context.Rsi,
        context.Rdi,
        context.Rsp,
        context.Rbp
    ));
    line(format!(
        "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
        context.R8,
        context.R9,
        context.R10,
        context.R11,
        context.R12,
        context.R13,
        context.R14,
        context.R15
    ));
    for (i, pc) in unwind(*context).into_iter().enumerate() {
        line(format!("  #{i:<2} {}", locate(pc as usize)));
    }
    if let Some(counts) = crate::script_guard::counts() {
        line(format!("  {counts}"));
    }
    if to_file && let Some(note) = crate::script_guard::empty_read_note() {
        line(note);
    }
    if to_file {
        let passed = stream_stop_passed();
        if passed != 0 {
            line(format!(
                "  before this, {passed} scripted streaming-stop int3(s) were passed (#1399, LARP_STREAM_STOP)"
            ));
        }
    }
    // `Q-2.2` (`104-favela 175b6c4`): diag-only arena dump when `LARP_CRASH_ARENA_DUMP` is set.
    if code == EXCEPTION_ACCESS_VIOLATION && arena_dump_on() {
        line(format!(
            "  arena dump: fault {:#x} ({}), instruction at {}",
            p[1],
            match p[0] {
                0 => "read",
                1 => "write",
                _ => "execute",
            },
            locate(at)
        ));
        line(format!(
            "  arena dump: r10 {:#x} = {} (index), rsi {:#x} = {} (pair), r10 - rsi = {}",
            context.R10,
            context.R10 as i64,
            context.Rsi,
            context.Rsi as i64,
            (context.R10 as i64).wrapping_sub(context.Rsi as i64)
        ));
        let rcx = context.Rcx as usize;
        if let Some(base) = read_usize_if_readable(rcx.wrapping_add(0x30)) {
            line(format!(
                "  arena dump: [rcx+0x30] = {base:#x}; (fault - base) / 64 = {}",
                (p[1] as i128 - base as i128) / 64
            ));
            match ARENA_DESCRIBE.get() {
                Some(describe) => {
                    if let Some(what) = describe(base) {
                        line(format!("  arena dump: at the base: {what}"));
                    }
                    if let Some(what) = describe(p[1]) {
                        line(format!("  arena dump: at the fault: {what}"));
                    }
                }
                None => line("  arena dump: no describer registered".to_owned()),
            }
        } else {
            line(format!("  arena dump: [rcx+0x30] not readable (rcx {:#x})", context.Rcx));
        }
    }
    // `Q-2.2` (`104-favela 175b6c4`): diag-only 48-byte record allocator free-list dump.
    if code == EXCEPTION_ACCESS_VIOLATION && p[1] < 0x1000 && pool_dump_on() {
        line(format!(
            "  pool dump: fault {:#x} ({}), instruction at {}",
            p[1],
            match p[0] {
                0 => "read",
                1 => "write",
                _ => "execute",
            },
            locate(at)
        ));
        line(format!(
            "  pool dump: rdi {:#x}, rsi {:#x}, rcx {:#x}, rbx {:#x}, r14 {:#x}",
            context.Rdi, context.Rsi, context.Rcx, context.Rbx, context.R14
        ));
        match title_image_base(at) {
            Some(image) => {
                let pool_a_rva = larp_titledb::w22_b2::CRASH_POOL_A_GLOBAL_RVA;
                let pool_b_rva = larp_titledb::w22_b2::CRASH_POOL_B_RVA;
                match read_qword(image + pool_a_rva) {
                    Some(ptr) => line(pool_line(
                        "A",
                        &format!("pool at {ptr:#x}, from global image+{pool_a_rva:#x}"),
                        read_pool(ptr as usize),
                    )),
                    None => line(format!(
                        "  pool dump: A: global image+{pool_a_rva:#x} not readable"
                    )),
                }
                line(pool_line(
                    "B",
                    &format!("struct at image+{pool_b_rva:#x}"),
                    read_pool(image + pool_b_rva),
                ));
            }
            None => line(format!(
                "  pool dump: faulting instruction not in title image ({})",
                locate(at)
            )),
        }
    }
    if let Some(read) = crate::script_report::empty_read(record, context) {
        use std::fmt::Write;
        let mut text = String::from("  script");
        let _ = match read.script {
            Some((id, at)) => write!(text, " {id:#010x} at {at:#x}, stack"),
            None => write!(text, " unknown, stack"),
        };
        for slot in read.stack {
            let _ = match slot {
                Some(value) => write!(text, " {value:#x}"),
                None => write!(text, " unreadable"),
            };
        }
        line(text);
        if let Some((kind, slot, args)) = read.method {
            line(format!(
                "  script called method {kind:#x} slot {slot}, {args} arguments, on no object"
            ));
        }
        if read.callers[0].is_some() {
            let mut text = String::from("  script called from");
            for (id, at) in read.callers.into_iter().flatten() {
                let _ = write!(text, " {id:#010x} at {at:#x},");
            }
            line(text.trim_end_matches(',').to_owned());
        }
        if let Some(code) = read.code {
            let mut text = String::from("  script code up to there: ");
            for byte in code {
                let _ = write!(text, "{byte:02x}");
            }
            line(text);
        }
        // The published count stops at 16. The whole title's queue, not this script's.
        match read.backlog {
            Some((waiting, ms)) => {
                let more = if waiting >= 16 { " or more" } else { "" };
                line(format!(
                    "  storage reads queued in the title: {waiting}{more}, oldest for {ms} ms"
                ));
            }
            None => line("  storage reads queued in the title: unknown".to_owned()),
        }
    }
    // A breakpoint is a title assertion. One of them fires on a pointer
    // read from the thread's static block (the texture-request job's lists
    // at +0x188 to +0x1C8): the words
    // there say how wide the write that spoiled it was.
    if code as u32 == 0x8000_0003 {
        // SAFETY: reads the calling thread's title static TLS block via direct inline TEB
        // slots (supporting both manual large-page mapping and OS loader TLS).
        let block = unsafe { crate::tls::current_title_tls_block() };
        if let Some((block, words)) = read_tls_block_words_at(block) {
            let formatted: Vec<String> = words.iter().map(|w| format!("{w:#x}")).collect();
            line(format!(
                "  the title's thread-local block at {block:#x}, +0x180 to +0x1c8: {}",
                formatted.join(" ")
            ));
            #[cfg(feature = "diagnostics")]
            line(crate::tls_watch::at_assertion(block));
        }
    }
    if watchdog.is_some()
        && !WATCHDOG_STACKS_DUMPED.swap(true, std::sync::atomic::Ordering::Relaxed)
    {
        tracing::warn!("larp: title hang watchdog triggered; every thread's stack:");
        crate::stacks::dump_at_kill();
    }
    if to_file {
        let said = title_output();
        if let Some(hint) = packs_rpf_hint(&said) {
            line(format!("  {hint}"));
        }
        eprint!("{said}");
        text.push_str(&said);
        append_to_log(&text);
    }
}

/// Return addresses of the faulting thread's frames, from the faulting
/// instruction up, by the unwind data of each image (the Windows loader
/// registered it for title images too). Code without unwind data (our
/// thunks, leaf functions) is taken to have its return address at `rsp`.
pub(crate) fn unwind(context: CONTEXT) -> Vec<u64> {
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    unwind_into(context, low, high, &mut frames);
    frames
}

/// A `CONTEXT` at the 16-byte alignment the unwind and capture functions need.
#[repr(C, align(16))]
pub(crate) struct Aligned16(pub(crate) CONTEXT);

/// [`unwind`] for any thread of the process, its stack being `low..high`;
/// pushes no more than `MAX_FRAMES`, so it does not allocate when `frames`
/// has that capacity (another thread may be suspended holding the heap).
pub(crate) fn unwind_into(context: CONTEXT, low: usize, high: usize, frames: &mut Vec<u64>) {
    walk_frames(context, low, high, |_, pc| {
        if frames.len() < MAX_FRAMES {
            frames.push(pc);
        }
    });
}

fn walk_frames(context: CONTEXT, low: usize, high: usize, mut frame_at: impl FnMut(usize, u64)) {
    // `RtlVirtualUnwind` writes the context with 16-byte aligned stores, and
    // windows-sys declares `CONTEXT` without that alignment: a by-value copy on
    // the stack can land 8 bytes off and fault (seen in a debug build).
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frame_at(0, context.Rip);
    for i in 1..MAX_FRAMES {
        // Stop where reading the stack would fault inside this handler.
        let rsp = context.Rsp as usize;
        let Some(rsp_end) = rsp.checked_add(8) else {
            break;
        };
        if rsp < low || rsp_end > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            let Some(ret) = diagnostic_bytes::<8>(rsp) else {
                break;
            };
            context.Rip = u64::from_le_bytes(ret);
            context.Rsp = rsp_end as u64;
        } else {
            // A function that keeps a frame register is unwound through it:
            // RtlVirtualUnwind reads the stack at that register. Walking a
            // thread that was stopped anywhere (`stacks::dump_stacks`), the
            // register can hold anything, and the read faulted inside ntdll.
            // Stop where it does not point into this thread's stack.
            // SAFETY: `entry` is the table entry the lookup gave for `image`.
            let unwind_rva = unsafe { (*entry).Anonymous.UnwindInfoAddress as usize };
            let Some(byte3) = (image as usize)
                .checked_add(unwind_rva)
                .and_then(|info| info.checked_add(3))
                .and_then(diagnostic_bytes::<1>)
                .map(|b| b[0])
            else {
                break;
            };
            let frame_register = byte3 & 0x0F;
            if frame_register != 0 {
                let value = register(context, frame_register) as usize;
                if value < low || value >= high {
                    break;
                }
            }
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
        frame_at(i, context.Rip);
    }
}

/// The general register an unwind code numbers `n` (0 rax .. 15 r15).
fn register(context: &CONTEXT, n: u8) -> u64 {
    match n {
        1 => context.Rcx,
        2 => context.Rdx,
        3 => context.Rbx,
        4 => context.Rsp,
        5 => context.Rbp,
        6 => context.Rsi,
        7 => context.Rdi,
        8 => context.R8,
        9 => context.R9,
        10 => context.R10,
        11 => context.R11,
        12 => context.R12,
        13 => context.R13,
        14 => context.R14,
        15 => context.R15,
        _ => context.Rax,
    }
}

/// [`unwind_into`] over a copy of a thread's stack: `copy` holds the bytes
/// from `context.Rsp` up (`len` of them, then zeros), taken while the
/// thread was suspended. Every address the unwind data makes it read is
/// then in the copy, never in a live stack the thread may have grown or
/// left (walking live threads read reserved stack pages and faulted).
/// Registers that point into the copied range are moved into the copy; a
/// frame register that points elsewhere ends the walk.
pub(crate) fn unwind_copy(context: CONTEXT, copy: &[u8], len: usize, frames: &mut Vec<u64>) {
    if len == 0 || len > copy.len() {
        return;
    }
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    let (real_lo, buf_lo) = (context.Rsp as usize, copy.as_ptr() as usize);
    let (Some(real_hi), Some(buf_hi)) = (real_lo.checked_add(len), buf_lo.checked_add(len)) else {
        return;
    };
    if frames.len() < MAX_FRAMES {
        frames.push(context.Rip);
    }
    let moved = |x: u64| -> u64 {
        let x = x as usize;
        (if x >= real_lo && x < real_hi { x - real_lo + buf_lo } else { x }) as u64
    };
    let move_all = |c: &mut CONTEXT| {
        for r in [
            &mut c.Rbx, &mut c.Rbp, &mut c.Rsi, &mut c.Rdi, &mut c.R12, &mut c.R13, &mut c.R14,
            &mut c.R15,
        ] {
            *r = moved(*r);
        }
    };
    context.Rsp = buf_lo as u64;
    move_all(context);
    while frames.len() < MAX_FRAMES {
        let rsp = context.Rsp as usize;
        let Some(rsp_end) = rsp.checked_add(8) else {
            break;
        };
        if rsp < buf_lo || rsp_end > buf_hi {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // SAFETY: `rsp..rsp + 8` is inside `copy[..len]`.
            context.Rip = unsafe { (rsp as *const u64).read_unaligned() };
            context.Rsp = rsp_end as u64;
        } else {
            use windows_sys::Win32::System::Diagnostics::Debug::IMAGE_RUNTIME_FUNCTION_ENTRY;
            // Guard against concurrent DLL unload between `RtlLookupFunctionEntry`
            // and reading the entry / unwind header byte (`ReadProcessMemory`).
            // SAFETY: zeroed is a valid POD `IMAGE_RUNTIME_FUNCTION_ENTRY`.
            let mut rt_entry: IMAGE_RUNTIME_FUNCTION_ENTRY = unsafe { std::mem::zeroed() };
            // SAFETY: `rt_entry` is exclusively owned local stack storage.
            let entry_bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    (&raw mut rt_entry).cast::<u8>(),
                    size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>(),
                )
            };
            if !diagnostic_read(entry as usize, entry_bytes) {
                break;
            }
            // SAFETY: `rt_entry` is a copied local `IMAGE_RUNTIME_FUNCTION_ENTRY`.
            let unwind_rva = unsafe { rt_entry.Anonymous.UnwindInfoAddress as usize };
            let Some(byte3) = (image as usize)
                .checked_add(unwind_rva)
                .and_then(|info| info.checked_add(3))
                .and_then(diagnostic_bytes::<1>)
                .map(|b| b[0])
            else {
                break;
            };
            let frame_register = byte3 & 0x0F;
            if frame_register != 0 {
                let register = match frame_register {
                    1 => &mut context.Rcx,
                    2 => &mut context.Rdx,
                    3 => &mut context.Rbx,
                    5 => &mut context.Rbp,
                    6 => &mut context.Rsi,
                    7 => &mut context.Rdi,
                    8 => &mut context.R8,
                    9 => &mut context.R9,
                    10 => &mut context.R10,
                    11 => &mut context.R11,
                    12 => &mut context.R12,
                    13 => &mut context.R13,
                    14 => &mut context.R14,
                    15 => &mut context.R15,
                    _ => break,
                };
                *register = moved(*register);
                let at = *register as usize;
                if at < buf_lo || at >= buf_hi {
                    break;
                }
            }
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy and
            // its stack registers point into `copy`, whose zeros after `len`
            // take reads past the frames copied.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
            move_all(context);
        }
        if context.Rip == 0 {
            break;
        }
        frames.push(context.Rip);
    }
}

/// `module+rva`, the title loop a stub of `crate::zeroloops` stands for, or
/// the bare address.
pub fn locate(address: usize) -> String {
    module_of(address)
        .or_else(|| {
            let site = crate::zeroloops::stub_site(address)?;
            let loop_at = module_of(site).unwrap_or_else(|| format!("{site:#x}"));
            Some(format!("{address:#x} (zero-loop stub for {loop_at})"))
        })
        .unwrap_or_else(|| format!("{address:#x}"))
}

static MANUAL_MODULES: std::sync::Mutex<Vec<(usize, usize, String)>> = std::sync::Mutex::new(Vec::new());

/// Registers a manually mapped (`V3-2.4` `MEM_LARGE_PAGES`) image range so crash
/// stack walks resolve `larp-image+0x...` even without `LoadLibraryExW`.
pub(crate) fn register_manual_module(base: usize, size: usize, name: String) {
    if let Ok(mut list) = MANUAL_MODULES.lock() {
        list.retain(|(b, _, _)| *b != base);
        list.push((base, base.saturating_add(size), name));
    }
}

pub(crate) fn unregister_manual_module(base: usize) {
    if let Ok(mut list) = MANUAL_MODULES.lock() {
        list.retain(|(b, _, _)| *b != base);
    }
}

fn module_of(address: usize) -> Option<String> {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        if let Ok(list) = MANUAL_MODULES.try_lock() {
            for (base, end, name) in list.iter() {
                if address >= *base && address < *end {
                    return Some(format!("{name}+{:#x}", address - *base));
                }
            }
        }
        return None;
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    let offset = address.checked_sub(module as usize)?;
    if let Some((sym, sym_off)) = pe_export_symbol(module as usize, offset) {
        return Some(format!("{name}!{sym}+{sym_off:#x}"));
    }
    Some(format!("{name}+{offset:#x}"))
}

/// Page-checked bounded PE export resolver (`B-06`, adapted from `18-larpcity-neo d11c70e5`).
/// Never dereferences raw pointers; every header, RVA table entry, and export name
/// byte span is validated with [`diagnostic_read`] / `checked_*` arithmetic.
fn pe_export_symbol(module: usize, target_rva: usize) -> Option<(String, usize)> {
    const MAX_EXPORT_NAME: usize = 128;
    const MAX_EXPORTS_SCAN: usize = 8192;
    let mz = diagnostic_bytes::<2>(module)?;
    if mz != *b"MZ" {
        return None;
    }
    let e_lfanew = u32::from_le_bytes(diagnostic_bytes::<4>(module.checked_add(0x3C)?)?) as usize;
    let nt = module.checked_add(e_lfanew)?;
    let sig = diagnostic_bytes::<4>(nt)?;
    if sig != *b"PE\0\0" {
        return None;
    }
    let size_of_opt = u16::from_le_bytes(diagnostic_bytes::<2>(nt.checked_add(20)?)?) as usize;
    if size_of_opt < 0x70 {
        return None;
    }
    let opt = nt.checked_add(24)?;
    let magic = u16::from_le_bytes(diagnostic_bytes::<2>(opt)?);
    let data_dir_off = match magic {
        0x20B => 112usize, // PE32+
        0x10B => 96usize,  // PE32
        _ => return None,
    };
    if size_of_opt < data_dir_off.checked_add(8)? {
        return None;
    }
    let exp_dir_rva =
        u32::from_le_bytes(diagnostic_bytes::<4>(opt.checked_add(data_dir_off)?)?) as usize;
    let exp_dir_size =
        u32::from_le_bytes(diagnostic_bytes::<4>(opt.checked_add(data_dir_off + 4)?)?) as usize;
    if exp_dir_rva == 0 || exp_dir_size < 40 {
        return None;
    }
    let exp = module.checked_add(exp_dir_rva)?;
    let num_funcs = u32::from_le_bytes(diagnostic_bytes::<4>(exp.checked_add(20)?)?) as usize;
    let num_names = u32::from_le_bytes(diagnostic_bytes::<4>(exp.checked_add(24)?)?) as usize;
    let funcs_rva = u32::from_le_bytes(diagnostic_bytes::<4>(exp.checked_add(28)?)?) as usize;
    let names_rva = u32::from_le_bytes(diagnostic_bytes::<4>(exp.checked_add(32)?)?) as usize;
    let ords_rva = u32::from_le_bytes(diagnostic_bytes::<4>(exp.checked_add(36)?)?) as usize;
    let count = num_names.min(MAX_EXPORTS_SCAN);
    let funcs = module.checked_add(funcs_rva)?;
    let names = module.checked_add(names_rva)?;
    let ords = module.checked_add(ords_rva)?;
    let exp_end = exp_dir_rva.checked_add(exp_dir_size)?;

    let mut best: Option<(usize, usize)> = None; // (name_index, func_rva)
    for idx in 0..count {
        let ord_addr = ords.checked_add(idx.checked_mul(2)?)?;
        let ord = usize::from(u16::from_le_bytes(diagnostic_bytes::<2>(ord_addr)?));
        if ord >= num_funcs {
            continue;
        }
        let fn_addr = funcs.checked_add(ord.checked_mul(4)?)?;
        let fn_rva = u32::from_le_bytes(diagnostic_bytes::<4>(fn_addr)?) as usize;
        // Skip forwarder exports whose RVA points inside the export directory.
        if fn_rva == 0 || (fn_rva >= exp_dir_rva && fn_rva < exp_end) || fn_rva > target_rva {
            continue;
        }
        if target_rva - fn_rva > 0x10_000 {
            continue;
        }
        if best.is_none_or(|(_, best_rva)| fn_rva > best_rva) {
            best = Some((idx, fn_rva));
        }
    }
    let (name_idx, fn_rva) = best?;
    let name_rva_addr = names.checked_add(name_idx.checked_mul(4)?)?;
    let name_rva = u32::from_le_bytes(diagnostic_bytes::<4>(name_rva_addr)?) as usize;
    let name_addr = module.checked_add(name_rva)?;
    let sym = read_export_name_bounded(name_addr, MAX_EXPORT_NAME)?;
    Some((sym, target_rva - fn_rva))
}

fn read_export_name_bounded(addr: usize, max_len: usize) -> Option<String> {
    let mut buf = [0u8; 128];
    let limit = max_len.min(buf.len());
    let mut len = 0usize;
    while len < limit {
        let cur = addr.checked_add(len)?;
        let room_in_page = 0x1000 - (cur & 0xfff);
        let take = (limit - len).min(room_in_page);
        if !diagnostic_read(cur, &mut buf[len..len + take]) {
            return None;
        }
        if let Some(nul) = buf[len..len + take].iter().position(|&b| b == 0) {
            let end = len + nul;
            if end == 0 {
                return None;
            }
            return std::str::from_utf8(&buf[..end]).ok().map(str::to_owned);
        }
        len += take;
    }
    None
}

/// The commit note ([`larp_core::commit::format_crash_note`]) for the
/// exception `record`, when a refused commit may explain it
/// ([`commit_may_explain`]).
fn commit_note(record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD) -> Option<String> {
    let failure = larp_core::commit::last_failure();
    let recorded_limit = failure.is_some_and(|f| larp_core::commit::is_commitment_limit_code(Some(f.os_error)));
    let reserved = record.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        && record.NumberParameters >= 2
        && reserved_uncommitted(record.ExceptionInformation[1]);
    if !commit_may_explain(record.ExceptionCode, reserved, recorded_limit) {
        return None;
    }
    larp_core::commit::format_crash_note(failure, larp_core::commit::system_commit_mib())
}

/// Whether a refused commit may explain an exception of `code`: one was
/// recorded in this run, the access hit memory reserved but never committed
/// (`reserved_target`: an allocation whose commit failed), or a stack could
/// not grow (a stack overflow is also what a refused commit of the next
/// stack page raises).
fn commit_may_explain(code: i32, reserved_target: bool, recorded: bool) -> bool {
    recorded || code == EXCEPTION_STACK_OVERFLOW || (code == EXCEPTION_ACCESS_VIOLATION && reserved_target)
}

/// The address space's record of the region holding `address`, or `None`
/// above the process's address space.
fn query(address: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: reads the address space's bookkeeping, not `address` itself.
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    (n != 0).then_some(info)
}

/// Whether `address` is memory reserved but never committed.
fn reserved_uncommitted(address: usize) -> bool {
    query(address).is_some_and(|info| info.State == windows_sys::Win32::System::Memory::MEM_RESERVE)
}

/// What is at `address`, for an access violation there: nothing, memory
/// reserved but never committed, a guard page, or the protection the access
/// broke (with the module, for an image's pages). Each points at a different
/// cause: a wild pointer, an allocation whose commit failed, a stack
/// overrun, a write to code or constants.
fn memory_at(address: usize) -> String {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_IMAGE, MEM_RESERVE, PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    let Some(info) = query(address) else {
        // Above the process's address space: Windows reports a
        // non-canonical address as all ones.
        return "outside the address space".into();
    };
    let protect = match info.State {
        MEM_FREE => return "nothing mapped there".into(),
        MEM_RESERVE => return "reserved, never committed".into(),
        _ if info.Protect & PAGE_GUARD != 0 => return "a guard page".into(),
        _ => match info.Protect & 0xff {
            PAGE_NOACCESS => "no access".into(),
            PAGE_READONLY => "read-only".into(),
            PAGE_READWRITE => "read-write".into(),
            PAGE_WRITECOPY => "copy-on-write".into(),
            PAGE_EXECUTE => "execute-only".into(),
            PAGE_EXECUTE_READ => "read-execute".into(),
            PAGE_EXECUTE_READWRITE => "read-write-execute".into(),
            PAGE_EXECUTE_WRITECOPY => "copy-on-write, executable".into(),
            _ => format!("protection {:#x}", info.Protect),
        },
    };
    match module_of(address) {
        Some(module) if info.Type == MEM_IMAGE || crate::windows::in_mapped_image(address as u64) => {
            format!("{protect}, in {module}")
        }
        _ => protect,
    }
}

/// Allocation-free report for [`HEAP_CORRUPTION`] (`01-vodka 7fc23cf`).
/// The heap is damaged and its lock may be held, so nothing here allocates,
/// logs via `tracing`, or acquires the loader lock: lines format into a stack
/// buffer, modules are resolved via `VirtualQuery` + checked PEB reads (plus a
/// non-blocking `MANUAL_MODULES.try_lock()` fallback for large-page mappings),
/// and each line is written with `WriteFile` to the pre-opened crash log first
/// and then stderr.
mod heap_report {
    use std::fmt::Write as _;
    use std::os::windows::io::AsRawHandle;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    use windows_sys::Win32::Foundation::{HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_POINTERS, EXCEPTION_RECORD};
    use windows_sys::Win32::System::Memory::{MEM_IMAGE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, GetCurrentThreadStackLimits};

    use super::{MANUAL_MODULES, MAX_FRAMES, SEH_LOG, bench_mode, diagnostic_bytes, diagnostic_read, walk_frames};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(which: u32) -> HANDLE;
        fn WriteFile(
            file: HANDLE,
            bytes: *const u8,
            len: u32,
            written: *mut u32,
            overlapped: *mut std::ffi::c_void,
        ) -> i32;
    }
    const STD_ERROR_HANDLE: u32 = -12_i32 as u32;
    const STACK_WORDS: usize = 32;

    static REPORTED: AtomicBool = AtomicBool::new(false);
    static REPORTER: AtomicU32 = AtomicU32::new(0);

    pub(super) fn started() -> bool {
        REPORTED.load(Ordering::Acquire)
    }

    pub(super) fn reporting_on_this_thread() -> bool {
        let reporter = REPORTER.load(Ordering::Acquire);
        // SAFETY: `GetCurrentThreadId` has no preconditions.
        reporter != 0 && reporter == unsafe { GetCurrentThreadId() }
    }

    pub(super) struct Line {
        bytes: [u8; 256],
        len: usize,
    }

    impl Line {
        pub(super) const fn new() -> Self {
            Self { bytes: [0; 256], len: 0 }
        }

        pub(super) fn finish(&mut self) -> &[u8] {
            self.bytes[self.len] = b'\n';
            &self.bytes[..=self.len]
        }
    }

    impl std::fmt::Write for Line {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            // Reserve the final byte for '\n' and keep valid UTF-8 boundaries.
            let mut n = s.len().min(self.bytes.len() - 1 - self.len);
            while n > 0 && !s.is_char_boundary(n) {
                n -= 1;
            }
            self.bytes[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
            self.len += n;
            Ok(())
        }
    }

    fn write_all(handle: HANDLE, mut bytes: &[u8]) {
        if handle.is_null() || handle == INVALID_HANDLE_VALUE {
            return;
        }
        while !bytes.is_empty() {
            let mut written = 0u32;
            // SAFETY: valid buffer of `len` bytes and a synchronous Win32 handle.
            let ok = unsafe {
                WriteFile(
                    handle,
                    bytes.as_ptr(),
                    bytes.len().min(u32::MAX as usize) as u32,
                    &mut written,
                    std::ptr::null_mut(),
                )
            };
            if ok == 0 || written == 0 {
                return;
            }
            bytes = &bytes[(written as usize).min(bytes.len())..];
        }
    }

    fn image_base(address: usize) -> Option<usize> {
        // SAFETY: zeroed `MEMORY_BASIC_INFORMATION` is valid.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries virtual memory metadata without dereferencing `address`.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.Type == MEM_IMAGE && !info.AllocationBase.is_null())
            .then_some(info.AllocationBase as usize)
    }

    fn image_name(base: usize, name: &mut [u16; 128]) -> Option<usize> {
        let word = |at: usize| diagnostic_bytes::<8>(at).map(usize::from_le_bytes);
        let peb: usize;
        // SAFETY: `gs:[0x60]` holds the current process's PEB pointer on x86-64 Windows.
        unsafe {
            std::arch::asm!("mov {}, gs:[0x60]", out(reg) peb, options(nostack, readonly, preserves_flags));
        }
        let head = word(peb.wrapping_add(0x18))?.wrapping_add(0x10);
        let mut entry = word(head)?;
        for _ in 0..4096 {
            if entry == head {
                return None;
            }
            if word(entry.wrapping_add(0x30))? == base {
                let bytes = u16::from_le_bytes(diagnostic_bytes(entry.wrapping_add(0x58))?);
                let units = (usize::from(bytes) / 2).min(name.len());
                let buffer = word(entry.wrapping_add(0x60))?;
                // SAFETY: `units` `u16` elements of `name` viewed as writable bytes.
                let out = unsafe { std::slice::from_raw_parts_mut(name.as_mut_ptr().cast::<u8>(), units * 2) };
                return diagnostic_read(buffer, out).then_some(units);
            }
            entry = word(entry)?;
        }
        None
    }

    pub(super) fn locate(out: &mut Line, address: usize) {
        let mut name = [0u16; 128];
        if let Some(base) = image_base(address)
            && let Some(units) = image_name(base, &mut name)
            && units > 0
        {
            for c in char::decode_utf16(name[..units].iter().copied()) {
                let _ = out.write_char(c.unwrap_or(char::REPLACEMENT_CHARACTER));
            }
            let _ = write!(out, "+{:#x}", address.wrapping_sub(base));
        } else if let Ok(list) = MANUAL_MODULES.try_lock()
            && let Some((base, _, label)) = list.iter().find(|(b, e, _)| address >= *b && address < *e)
        {
            let _ = write!(out, "{label}+{:#x}", address.wrapping_sub(*base));
        } else {
            let _ = write!(out, "{address:#x}");
        }
    }

    pub(super) fn stack_word(rsp: usize, index: usize, low: usize, high: usize) -> Result<u64, &'static str> {
        let Some(at) = index
            .checked_mul(8)
            .and_then(|offset| rsp.checked_add(offset))
            .filter(|&at| at >= low && at.checked_add(8).is_some_and(|end| end <= high))
        else {
            return Err("off-stack");
        };
        diagnostic_bytes::<8>(at).map(u64::from_le_bytes).ok_or("unreadable")
    }

    fn write_core(handle: HANDLE, record: &EXCEPTION_RECORD, context: &CONTEXT, low: usize, high: usize) {
        let emit = |line: &mut Line| write_all(handle, line.finish());

        let mut line = Line::new();
        let _ = write!(line, "larp: unhandled exception {:#010x} at ", record.ExceptionCode as u32);
        locate(&mut line, record.ExceptionAddress as usize);
        let _ = write!(line, " (heap corruption: reported before the process ends, without using the heap)");
        emit(&mut line);

        let count = (record.NumberParameters as usize).min(record.ExceptionInformation.len());
        if count > 0 {
            let mut line = Line::new();
            let _ = write!(line, "  parameters:");
            for p in &record.ExceptionInformation[..count] {
                let _ = write!(line, " {p:#x}");
            }
            emit(&mut line);
        }

        let mut line = Line::new();
        let _ = write!(
            line,
            "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
            context.Rax, context.Rbx, context.Rcx, context.Rdx, context.Rsi, context.Rdi, context.Rsp, context.Rbp
        );
        emit(&mut line);
        let mut line = Line::new();
        let _ = write!(
            line,
            "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
            context.R8, context.R9, context.R10, context.R11, context.R12, context.R13, context.R14, context.R15
        );
        emit(&mut line);

        let rsp = context.Rsp as usize;
        for row in (0..STACK_WORDS).step_by(4) {
            let mut line = Line::new();
            let _ = write!(line, "  stack rsp+{:#04x}:", row * 8);
            for i in row..row + 4 {
                match stack_word(rsp, i, low, high) {
                    Ok(word) => {
                        let _ = write!(line, " {word:#018x}");
                    }
                    Err(why) => {
                        let _ = write!(line, " {why}");
                    }
                }
            }
            emit(&mut line);
        }
    }

    fn write_frames(handle: HANDLE, frames: &[u64]) {
        for (index, &pc) in frames.iter().enumerate() {
            let mut line = Line::new();
            let _ = write!(line, "  #{index:<2} ");
            locate(&mut line, pc as usize);
            write_all(handle, line.finish());
        }
    }

    /// # Safety
    /// `info` points to the live `EXCEPTION_POINTERS` for the exception being dispatched.
    pub(super) unsafe fn report(info: *const EXCEPTION_POINTERS) {
        if REPORTED
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        // SAFETY: `GetCurrentThreadId` has no preconditions.
        REPORTER.store(unsafe { GetCurrentThreadId() }, Ordering::Release);
        // SAFETY: caller guarantees `info` points to valid exception record and context.
        let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
        // SAFETY: `STD_ERROR_HANDLE` is a valid standard handle selector.
        let stderr = unsafe { GetStdHandle(STD_ERROR_HANDLE) };
        let log = SEH_LOG.get().map_or(std::ptr::null_mut(), |file| file.as_raw_handle());
        let has_log = !log.is_null() && log != INVALID_HANDLE_VALUE;
        let (mut low, mut high) = (0usize, 0usize);
        // SAFETY: queries the current thread's stack bounds.
        unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };

        let mut line = Line::new();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let _ = write!(
            line,
            "unix time {now}, process {}, bench_mode={}",
            std::process::id(),
            bench_mode()
        );
        write_all(log, line.finish());
        write_core(log, record, context, low, high);
        if !has_log {
            write_core(stderr, record, context, low, high);
        }

        let mut frames = [0u64; MAX_FRAMES];
        let mut count = 0usize;
        walk_frames(*context, low, high, |i, pc| {
            frames[i] = pc;
            count = i + 1;
        });
        write_frames(log, &frames[..count]);

        if has_log {
            write_core(stderr, record, context, low, high);
        }
        write_frames(stderr, &frames[..count]);
    }
}

#[cfg(test)]
mod w9_commit_tests {
    use super::*;

    #[test]
    fn a_commit_note_is_for_crashes_a_refused_commit_may_explain() {
        for code in [EXCEPTION_ACCESS_VIOLATION, EXCEPTION_STACK_OVERFLOW, EXCEPTION_BREAKPOINT] {
            assert!(commit_may_explain(code, false, true), "{code:#x}");
        }
        assert!(commit_may_explain(EXCEPTION_STACK_OVERFLOW, false, false));
        assert!(commit_may_explain(EXCEPTION_ACCESS_VIOLATION, true, false));
        assert!(!commit_may_explain(EXCEPTION_ACCESS_VIOLATION, false, false));
        assert!(!commit_may_explain(EXCEPTION_BREAKPOINT, true, false));
        assert!(!commit_may_explain(EXCEPTION_ILLEGAL_INSTRUCTION, false, false));
    }

    #[test]
    fn reserved_uncommitted_tells_a_reservation_from_committed_and_free_memory() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: reserves two pages, released below; the second is committed.
        let reserved = unsafe { VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(reserved, 0);
        // SAFETY: the second page of the reservation above.
        let committed = unsafe { VirtualAlloc((reserved + 0x1000) as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!committed.is_null());
        assert!(reserved_uncommitted(reserved + 0x10));
        assert_eq!(memory_at(reserved + 0x10), "reserved, never committed");
        assert!(!reserved_uncommitted(reserved + 0x1010), "a committed page");
        let local = 0u64;
        assert!(!reserved_uncommitted(std::ptr::from_ref(&local) as usize), "the stack's committed page");
        assert!(!reserved_uncommitted(usize::MAX - 7), "outside the address space");
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(reserved as *mut _, 0, MEM_RELEASE) };
        assert!(!reserved_uncommitted(reserved + 0x10), "released: free now");
    }

    #[test]
    fn default_on_parses_off_words_cleanly() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("yes")] {
            assert!(default_on(on), "{on:?}");
        }
        for off in [Some("0"), Some("0 "), Some("OFF"), Some("false"), Some(" no")] {
            assert!(!default_on(off), "{off:?}");
        }
    }
}

#[cfg(test)]
mod w11_crash_tests {
    use super::*;
    use std::fmt::Write as _;
    use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    #[test]
    fn pool_written_waits_for_init_and_respects_timeout() {
        assert_eq!(pool_written(|| Some(0x4000_0000_0000_0000), Duration::ZERO), Some(0x4000_0000_0000_0000));
        let word = std::sync::Arc::new(AtomicU64::new(0));
        let writer = {
            let word = word.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                word.store(0x0010_0000_0000_0000, Ordering::Release);
            })
        };
        assert_eq!(pool_written(|| Some(word.load(Ordering::Acquire)), Duration::from_secs(5)), Some(0x0010_0000_0000_0000));
        writer.join().unwrap();
        let started = Instant::now();
        assert_eq!(pool_written(|| Some(0), Duration::from_millis(25)), None);
        assert!(started.elapsed() >= Duration::from_millis(20));
        assert_eq!(pool_written(|| None, Duration::from_secs(5)), None);
    }

    fn pool_image(base: usize, word: u64) -> impl Fn(u64, &mut [u8]) -> bool {
        move |at, buf: &mut [u8]| {
            let at = at as usize;
            let from: &[u8] = if at == base + POOL_BREAK.0 {
                &POOL_BREAK.1
            } else if at == base + POOL_STATE_READ.0 {
                &POOL_STATE_READ.1
            } else if at == base + POOL_STATES + 8 {
                &word.to_le_bytes()
            } else {
                return false;
            };
            buf.copy_from_slice(&from[..buf.len()]);
            true
        }
    }

    #[test]
    fn pool_break_only_recovers_uninitialized_retail_pool() {
        let base = 0x7ff8_0000_0000usize;
        let at = base + POOL_BREAK.0;
        let here = || Some("larp-image-b99f876b74d4a77f.dll+0x31f50".to_owned());
        let size = 0x0040_0000_0000_0000u64;
        let short = Duration::from_millis(5);
        assert_eq!(
            pool_goes_on(at, 1, 0, here, pool_image(base, size), short),
            PoolBreak::GoesOn { state: size, at: (base + POOL_GOES_ON) as u64 }
        );
        let raw = || Some("Game_Scarlett_Master.exe+0x31f50".to_owned());
        assert!(matches!(pool_goes_on(at, 1, 0, raw, pool_image(base, size), short), PoolBreak::GoesOn { .. }));
        assert_eq!(pool_goes_on(at, 1, 0, here, pool_image(base, 0), short), PoolBreak::NeverSetUp);
        let unasked = || -> Option<String> { panic!("module_of should not be called") };
        assert_eq!(pool_goes_on(at, 1, size, unasked, pool_image(base, size), short), PoolBreak::Other);
        assert_eq!(pool_goes_on(at, 6, 0, unasked, pool_image(base, size), short), PoolBreak::Other);
        let elsewhere = || Some("larp-image-b99f876b74d4a77f.dll+0x131f50".to_owned());
        assert_eq!(pool_goes_on(at, 1, 0, elsewhere, pool_image(base, size), short), PoolBreak::Other);
        let other = || Some("larp-image-0000000000000000.dll+0x31f50".to_owned());
        assert_eq!(pool_goes_on(at, 1, 0, other, pool_image(base, size), short), PoolBreak::Other);
        assert_eq!(pool_goes_on(0x10, 1, 0, here, pool_image(base, size), short), PoolBreak::Other);
        assert_eq!(pool_goes_on(at, 1, 0, here, |_, _| false, short), PoolBreak::Other);
        assert_eq!(pool_goes_on(at, 2, 0, here, pool_image(base, size), short), PoolBreak::NeverSetUp);
        assert_eq!(POOL_STATE_READ.0 + POOL_STATE_READ.1.len() + 9, POOL_GOES_ON);
        assert_eq!(POOL_BREAK.1[0], 0xcc);
    }

    #[test]
    fn sse4a_rejects_truncated_page_end_slices_and_decodes_valid_extrq() {
        let mut xmm = [M128A { Low: 0, High: 0 }; 16];
        for short in [
            &[][..],
            &[0x66],
            &[0x66, 0x0f],
            &[0x66, 0x41, 0x0f],
            &[0x66, 0x0f, 0x79],
            &[0x66, 0x0f, 0x78, 0xc0],
            &[0x66, 0x0f, 0x78, 0xc0, 0x08],
            &[0x66, 0x41, 0x0f, 0x78, 0xc0, 0x08],
        ] {
            assert_eq!(sse4a(short, &mut xmm), None, "{short:02x?}");
        }
        xmm[0].Low = 0x1234_5678_9abc_def0;
        // extrq xmm0, 8, 4 -> 0xef
        assert_eq!(sse4a(&[0x66, 0x0f, 0x78, 0xc0, 8, 4], &mut xmm), Some(6));
        assert_eq!(xmm[0].Low, 0xef);
    }

    #[test]
    fn known_stops_label_four_retail_assertions_only() {
        for rva in [0x3_1F50, 0x3_202C, 0x4DA_6315, 0x524_8F91] {
            let text = known_stop(rva).unwrap_or_else(|| panic!("missing known stop {rva:#x}"));
            assert!(!text.contains("RAVANA_POOL_ROOM"));
            assert_eq!(known_stop(rva - 1), None);
            assert_eq!(known_stop(rva + 1), None);
        }
        assert!(known_stop(0x524_8F91).unwrap().contains("LARP_POOL_ROOM"));
        let oom = larp_titledb::rvadb::w24::series_s_heap::HEAP_OOM_ASSERT_RVA;
        assert!(known_stop(oom).unwrap().contains("main graphics heap"));
        assert_eq!(known_stop(oom - 1), None);
        assert_eq!(known_stop(oom + 1), None);
    }

    #[test]
    fn fatal_codes_include_heap_corruption() {
        for (code, fatal) in [
            (EXCEPTION_ACCESS_VIOLATION, true),
            (EXCEPTION_ILLEGAL_INSTRUCTION, true),
            (EXCEPTION_PRIV_INSTRUCTION, true),
            (EXCEPTION_INT_DIVIDE_BY_ZERO, true),
            (EXCEPTION_STACK_OVERFLOW, true),
            (EXCEPTION_BREAKPOINT, true),
            (0xC000_0374_u32 as i32, true),
            (CPP_EXCEPTION, false),
            (0x4001_0006, false),
            (0xC000_0409_u32 as i32, false),
            (0, false),
        ] {
            assert_eq!(is_fatal(code), fatal, "{:#010x}", code as u32);
        }
    }

    #[test]
    fn heap_report_line_truncates_on_utf8_boundary_and_keeps_newline() {
        let mut line = heap_report::Line::new();
        let _ = write!(line, "larp: {}", "é".repeat(200));
        let bytes = line.finish();
        assert!(bytes.len() <= 256);
        assert_eq!(bytes.last(), Some(&b'\n'));
        assert!(std::str::from_utf8(bytes).is_ok());

        let mut line = heap_report::Line::new();
        heap_report::locate(&mut line, 0x10);
        assert_eq!(line.finish(), b"0x10\n");
    }

    #[test]
    fn heap_report_stack_words_stay_within_bounds() {
        let words = [0x11_u64, 0x22, 0x33, 0x44, 0x55];
        let base = words.as_ptr() as usize;
        let (low, high) = (base, base + 32);
        assert_eq!(heap_report::stack_word(base, 0, low, high), Ok(0x11));
        assert_eq!(heap_report::stack_word(base, 3, low, high), Ok(0x44));
        assert_eq!(heap_report::stack_word(base, 4, low, high), Err("off-stack"));
        assert_eq!(heap_report::stack_word(base - 8, 0, low, high), Err("off-stack"));
        assert_eq!(heap_report::stack_word(usize::MAX - 7, 1, 0, usize::MAX), Err("off-stack"));
        assert_eq!(heap_report::stack_word(8, usize::MAX, 0, usize::MAX), Err("off-stack"));
        assert_eq!(heap_report::stack_word(0x10, 0, 0, 0x1000), Err("unreadable"));
    }

    static HELD: AtomicU8 = AtomicU8::new(0);

    fn child_with_heap_locked(log: std::path::PathBuf) {
        use windows_sys::Win32::System::Diagnostics::Debug::{
            SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX, SetErrorMode,
        };
        use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapLock};
        use windows_sys::Win32::System::Threading::Sleep;

        // SAFETY: suppresses Windows fault dialog in this isolated child process.
        unsafe { SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX) };
        log_crashes_to(log);
        std::thread::spawn(|| {
            // SAFETY: intentionally holds the process heap lock until process exit.
            let held = unsafe { HeapLock(GetProcessHeap()) } != 0;
            HELD.store(if held { 1 } else { 2 }, Ordering::Release);
            // SAFETY: sleeps forever while holding the lock.
            unsafe { Sleep(u32::MAX) };
        });
        let held = loop {
            match HELD.load(Ordering::Acquire) {
                0 => std::hint::spin_loop(),
                state => break state == 1,
            }
        };
        if !held {
            end_process(97);
        }
    }

    fn end_process(code: u32) -> ! {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
        // SAFETY: terminates this isolated child test process without touching the heap.
        unsafe { TerminateProcess(GetCurrentProcess(), code) };
        unreachable!();
    }

    fn run_child(var: &str) -> (bool, Option<i32>, String, String) {
        use std::io::Read as _;

        let exe = std::env::current_exe().unwrap();
        let log = exe.with_file_name(format!("{}-{}.log", var.to_ascii_lowercase(), std::process::id()));
        let _ = std::fs::remove_file(&log);
        let mut child = std::process::Command::new(&exe)
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture", "--test-threads=1"])
            .env(var, &log)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let drain = |mut pipe: Box<dyn std::io::Read + Send>| {
            std::thread::spawn(move || {
                let mut bytes = Vec::new();
                let _ = pipe.read_to_end(&mut bytes);
                bytes
            })
        };
        let stdout = drain(Box::new(child.stdout.take().unwrap()));
        let stderr = drain(Box::new(child.stderr.take().unwrap()));
        let started = Instant::now();
        let ended = loop {
            if child.try_wait().unwrap().is_some() {
                break true;
            }
            if started.elapsed() > Duration::from_secs(30) {
                let _ = child.kill();
                break false;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let status = child.wait().unwrap();
        let _ = stdout.join();
        let stderr = String::from_utf8_lossy(&stderr.join().unwrap()).into_owned();
        let file = std::fs::read_to_string(&log).unwrap_or_default();
        let _ = std::fs::remove_file(&log);
        (ended, status.code(), stderr, file)
    }

    #[test]
    fn heap_corruption_crash_is_reported_without_the_heap() {
        const CHILD: &str = "LARP_TEST_HEAP_CORRUPTION_LOG";
        if let Some(log) = std::env::var_os(CHILD) {
            use windows_sys::Win32::System::Diagnostics::Debug::RaiseException;

            unsafe extern "system" fn end(info: *mut EXCEPTION_POINTERS) -> i32 {
                // SAFETY: live exception pointers from Windows VEH.
                let code = unsafe { (*(*info).ExceptionRecord).ExceptionCode };
                if code == HEAP_CORRUPTION {
                    end_process(code as u32);
                }
                EXCEPTION_CONTINUE_SEARCH
            }
            // SAFETY: handlers remain valid until process termination.
            unsafe {
                AddVectoredExceptionHandler(1, Some(handler));
                AddVectoredExceptionHandler(0, Some(end));
            }
            child_with_heap_locked(log.into());
            // SAFETY: raises non-continuable `STATUS_HEAP_CORRUPTION`.
            unsafe { RaiseException(HEAP_CORRUPTION as u32, 1, 0, std::ptr::null()) };
            unreachable!();
        }
        let (ended, code, stderr, file) = run_child(CHILD);
        assert!(ended, "heap report blocked on locked heap:\n{stderr}");
        assert_eq!(code, Some(HEAP_CORRUPTION), "{stderr}");
        let exe = std::env::current_exe().unwrap();
        let binary = exe.file_name().unwrap().to_string_lossy().to_ascii_lowercase();
        for report in [&stderr, &file] {
            let lower = report.to_ascii_lowercase();
            assert_eq!(lower.matches("larp: unhandled exception 0xc0000374 at ").count(), 1, "{report}");
            assert!(
                lower.lines().any(|l| l.trim_start().starts_with('#') && l.contains(&format!(" {binary}+0x"))),
                "missing frame in {binary}:\n{report}"
            );
            assert!(lower.contains("\n  stack rsp+0x00: 0x"), "{report}");
        }
        assert!(file.starts_with("unix time "), "{file}");
        assert!(file.lines().next().unwrap().contains("bench_mode=off"), "{file}");
        assert!(file.find("\n  stack rsp+0xe0:").unwrap() < file.find("\n  #0 ").unwrap(), "{file}");
    }

    #[test]
    fn exceptions_after_heap_corruption_skip_heap_reporting() {
        const CHILD: &str = "LARP_TEST_HEAP_CORRUPTION_THEN_FAULT_LOG";
        const PASSED_ON: u32 = 0x2A;
        if let Some(log) = std::env::var_os(CHILD) {
            use windows_sys::Win32::System::Diagnostics::Debug::{EXCEPTION_RECORD, RtlCaptureContext};

            child_with_heap_locked(log.into());
            // SAFETY: zeroed `CONTEXT` is valid before `RtlCaptureContext`.
            let mut context = Aligned16(unsafe { std::mem::zeroed() });
            // SAFETY: 16-byte aligned writable `CONTEXT`.
            unsafe { RtlCaptureContext(&mut context.0) };
            // SAFETY: zeroed `EXCEPTION_RECORD` is valid.
            let mut record: EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
            record.ExceptionCode = HEAP_CORRUPTION;
            record.ExceptionAddress = context.0.Rip as *mut _;
            let mut info = EXCEPTION_POINTERS { ExceptionRecord: &mut record, ContextRecord: &mut context.0 };
            // SAFETY: valid pointers for the call.
            unsafe { handler(&mut info) };
            // SAFETY: `info.ExceptionRecord` points to our local `record`; not aliased while mutated.
            unsafe {
                let rec = &mut *info.ExceptionRecord;
                rec.ExceptionCode = EXCEPTION_ACCESS_VIOLATION;
                rec.NumberParameters = 2;
                rec.ExceptionInformation[0] = 0;
                rec.ExceptionInformation[1] = 0x10;
            }
            // SAFETY: valid pointers for the call.
            if unsafe { handler(&mut info) } != EXCEPTION_CONTINUE_SEARCH {
                end_process(98);
            }
            // SAFETY: valid pointers for the call.
            unsafe { report_unhandled(&info) };
            end_process(PASSED_ON);
        }
        let (ended, code, stderr, file) = run_child(CHILD);
        assert!(ended, "nested fault blocked on locked heap:\n{stderr}");
        assert_eq!(code, Some(PASSED_ON as i32), "{stderr}");
        for report in [&stderr, &file] {
            let lower = report.to_ascii_lowercase();
            assert_eq!(lower.matches("larp: unhandled exception 0xc0000374 at ").count(), 1, "{report}");
            assert!(!lower.contains("0xc0000005"), "{report}");
        }
    }

    #[test]
    fn unwind_copy_guards_empty_overflow_and_zeroed_buffer() {
        let copy = [0u8; 64];
        let mut frames = Vec::new();
        // SAFETY: zeroed `CONTEXT` is valid for unit testing early guards.
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = 0x1234;
        ctx.Rsp = 0x1000;

        unwind_copy(ctx, &copy, 0, &mut frames);
        assert!(frames.is_empty());

        unwind_copy(ctx, &copy, copy.len() + 1, &mut frames);
        assert!(frames.is_empty());

        ctx.Rsp = u64::MAX - 4;
        unwind_copy(ctx, &copy, 16, &mut frames);
        assert!(frames.is_empty());

        ctx.Rip = 0;
        ctx.Rsp = 0x1000;
        unwind_copy(ctx, &copy, copy.len(), &mut frames);
        assert_eq!(frames, [0]);
    }

    #[test]
    fn crash_exit_timer_env_parsing_and_defaults() {
        assert_eq!(parse_crash_exit_s(None), DEFAULT_CRASH_EXIT_S);
        assert_eq!(parse_crash_exit_s(Some("")), DEFAULT_CRASH_EXIT_S);
        assert_eq!(parse_crash_exit_s(Some("0")), 0);
        assert_eq!(parse_crash_exit_s(Some(" 25 ")), 25);
        assert_eq!(parse_crash_exit_s(Some("bad")), DEFAULT_CRASH_EXIT_S);
    }

    #[test]
    fn one_bit_off_detects_single_bit_flips_and_skips_null_or_multi_bit() {
        let valid: usize = 0x0000_0002_3456_7000;
        let is_mapped = |a: usize| a == valid;
        // High non-canonical bit flip (e.g. bit 52) -> mapped canonical pointer.
        let high_flip = valid ^ (1usize << 52);
        assert_eq!(one_bit_off(high_flip, is_mapped), Some((valid, 52)));
        // Lower page/address bit flip (bit 20).
        let mid_flip = valid ^ (1usize << 20);
        assert_eq!(one_bit_off(mid_flip, is_mapped), Some((valid, 20)));
        // Null-page / < 1 MiB struct offsets (incl. GH #90 `0x12810` vs `0x40012810`),
        // usize::MAX, already-mapped, and 2-bit flip are ignored.
        assert_eq!(one_bit_off(0x100, is_mapped), None);
        assert_eq!(one_bit_off(0x12810, |a| a == 0x4001_2810), None);
        assert_eq!(one_bit_off(usize::MAX, is_mapped), None);
        assert_eq!(one_bit_off(valid, is_mapped), None);
        assert_eq!(one_bit_off(valid ^ (1usize << 20) ^ (1usize << 24), is_mapped), None);
        // Exact GH #90 bytes: `mov r10, [rcx + 0x12810]` with `rcx == 0`.
        let mut regs = [1u64; 16];
        regs[1] = 0; // rcx
        let mov_r10_rcx = [0x4c, 0x8b, 0x91, 0x10, 0x28, 0x01, 0x00, 0x90];
        assert!(is_null_base_mov_deref(&mov_r10_rcx, 0x12810, &regs));
        assert!(!is_null_base_mov_deref(&mov_r10_rcx, 0x12814, &regs));
        regs[1] = 0x4000_0000;
        assert!(!is_null_base_mov_deref(&mov_r10_rcx, 0x12810, &regs));
        assert_eq!(one_bit_off_hint(valid ^ (1usize << 20), true), None);
    }

    #[test]
    fn stream_stop_loan_starts_at_256_mib_and_escalates() {
        const MIB: u64 = 1 << 20;
        assert_eq!(stream_stop_loan_bytes(0), 256 * MIB);
        assert_eq!(stream_stop_loan_bytes(1), 512 * MIB);
        assert_eq!(stream_stop_loan_bytes(3), 1024 * MIB);
        assert_eq!(stream_stop_loan_bytes(u64::MAX), u64::MAX);
    }

    #[test]
    fn str_ref_race_redirect_matches_only_verified_retail_bytes() {
        let base = 0x1_4000_0000usize;
        let at = base + STR_REF_RACE_ASSERT_RVA;
        let expected = Some((base + STR_REF_RACE_RET_FALSE_RVA) as u64);
        assert_eq!(
            str_ref_race_redirect_target(
                "larp-image-b99f876b74d4a77f+0x4e7ad76",
                at,
                STR_REF_RACE_ASSERT_BYTES,
                STR_REF_RACE_RET_FALSE_BYTES,
            ),
            expected
        );
        assert_eq!(
            str_ref_race_redirect_target(
                "larp-image-b99f876b74d4a77f+0x4e7ad77",
                at + 1,
                STR_REF_RACE_ASSERT_BYTES,
                STR_REF_RACE_RET_FALSE_BYTES,
            ),
            None
        );
        assert_eq!(
            str_ref_race_redirect_target(
                "other.dll+0x4e7ad76",
                at,
                STR_REF_RACE_ASSERT_BYTES,
                STR_REF_RACE_RET_FALSE_BYTES,
            ),
            None
        );
        let mut bad_assert = STR_REF_RACE_ASSERT_BYTES;
        bad_assert[1] = 0xeb;
        assert_eq!(
            str_ref_race_redirect_target(
                "larp-image-b99f876b74d4a77f+0x4e7ad76",
                at,
                bad_assert,
                STR_REF_RACE_RET_FALSE_BYTES,
            ),
            None
        );
        let mut bad_ret = STR_REF_RACE_RET_FALSE_BYTES;
        bad_ret[0] = 0x90;
        assert_eq!(
            str_ref_race_redirect_target(
                "larp-image-b99f876b74d4a77f+0x4e7ad76",
                at,
                STR_REF_RACE_ASSERT_BYTES,
                bad_ret,
            ),
            None
        );
    }
}

fn title_image_base(address: usize) -> Option<usize> {
    let mut module: HMODULE = null_mut();
    // SAFETY: queries module containing `address` without taking a reference.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is loaded; buffer capacity passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let path = String::from_utf16_lossy(&path[..len as usize]);
    let name = path.rsplit('\\').next().unwrap_or(&path);
    name.to_ascii_lowercase().starts_with("larp-image").then_some(module as usize)
}

fn read_qword(address: usize) -> Option<u64> {
    if !readable(address, 8) {
        return None;
    }
    // SAFETY: `[address, address + 8)` verified committed & readable above.
    Some(unsafe { (address as *const u64).read_unaligned() })
}

fn read_pool(at: usize) -> Option<Pool> {
    if !readable(at, 0x28) {
        return None;
    }
    Some(Pool {
        flags: read_qword(at)?,
        base: read_qword(at + 0x10)?,
        head: read_qword(at + 0x18)?,
        stride: read_qword(at + 0x20)?,
    })
}

fn pool_line(name: &str, read_from: &str, pool: Option<Pool>) -> String {
    match pool {
        Some(pool) => {
            let index = pool_head_index(pool.head);
            let state = if pool_head_is_nil(pool.head) {
                "NIL (list empty)".to_owned()
            } else {
                format!("record {index}")
            };
            format!(
                "  pool dump: {name} ({read_from}): flags {:#x}, base {:#x}, head {:#x} (index {:#x}: {state}), stride {:#x} ({})",
                pool.flags, pool.base, pool.head, index, pool.stride, pool.stride
            )
        }
        None => format!("  pool dump: {name} ({read_from}): not readable"),
    }
}

#[cfg(test)]
mod pool_tests {
    use super::{Pool, pool_head_index, pool_head_is_nil, pool_line};

    #[test]
    fn a_nil_head_is_all_ones_in_the_low_17_bits() {
        assert!(pool_head_is_nil(0x1_ffff));
        assert!(pool_head_is_nil(0x1_ffff | (0x2a << 17) | (0x3fff << 34)));
        assert_eq!(pool_head_index(0x1_ffff | (0x2a << 17)), 0x1_ffff);
        assert!(!pool_head_is_nil(0));
        assert!(!pool_head_is_nil(0x1_fffe));
        assert_eq!(pool_head_index(0x1_fffe | (1 << 17)), 0x1_fffe);
    }

    #[test]
    fn the_pool_line_marks_nil_and_names_a_live_index() {
        let empty = Pool { flags: 0x1000, base: 0x2000, head: 0x1_ffff, stride: 0x30 };
        let line = pool_line("A", "test", Some(empty));
        assert!(line.contains("pool dump: A"), "{line}");
        assert!(line.contains("NIL (list empty)"), "{line}");
        assert!(line.contains("stride 0x30 (48)"), "{line}");
        let live = Pool { head: 7, ..empty };
        let line = pool_line("B", "test", Some(live));
        assert!(line.contains("record 7"), "{line}");
        assert!(!line.contains("NIL"), "{line}");
        assert!(pool_line("B", "test", None).contains("not readable"));
    }

    #[test]
    fn wlb12_display_4101_xml_parser_and_active_pso_line() {
        let sample = "<Event><System><Provider Name='Display'/><EventID>4101</EventID>\
            <TimeCreated SystemTime='2026-12-29T18:10:00.1234567Z'/></System>\
            <EventData><Data>nvlddmkm</Data><Data></Data></EventData></Event>";
        let ev = super::parse_display_4101_xml(sample).expect("must parse 4101 XML");
        assert_eq!(ev.driver, "nvlddmkm");
        assert_eq!(ev.time_utc, "2026-12-29T18:10:00.1234567Z");
        let summary = super::format_display_4101_summary(&[ev], "24h").unwrap();
        assert!(summary.contains("Display 4101"));
        assert!(summary.contains("nvlddmkm"));
        assert_eq!(super::format_display_4101_summary(&[], "24h"), None);
        assert_eq!(super::parse_display_4101_xml("<Event/>"), None);

        let self_closing = "<Event><System><TimeCreated SystemTime='2026-12-29T19:00:00Z'/></System>\
            <EventData><Data Name='empty'/><Data>amdkmdag</Data></EventData></Event>";
        let ev2 = super::parse_display_4101_xml(self_closing).expect("must skip self-closing Data");
        assert_eq!(ev2.driver, "amdkmdag");

        assert_eq!(super::active_pso_line_from(None), None);
        assert_eq!(super::active_pso_line_from(Some(|| None)), None);
        assert_eq!(super::active_pso_line_from(Some(|| Some("   ".into()))), None);
        assert_eq!(
            super::active_pso_line_from(Some(|| Some("ps_9a1b2c3d".into()))).as_deref(),
            Some("  active PSO on faulting thread: ps_9a1b2c3d")
        );
    }

    #[test]
    fn wlb12_describe_active_pso_with_registers_callback() {
        fn sample_active_pso() -> Option<String> {
            Some("vs_11223344:ps_55667788".into())
        }
        super::describe_active_pso_with(sample_active_pso);
        assert_eq!(
            super::active_pso_line().as_deref(),
            Some("  active PSO on faulting thread: vs_11223344:ps_55667788")
        );
    }

    #[test]
    fn b06_pe_export_symbol_walks_valid_pe_and_rejects_bad_headers() {
        let mut img = vec![0u8; 0x2000];
        // DOS header: MZ + e_lfanew = 0x80.
        img[0..2].copy_from_slice(b"MZ");
        img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        // NT headers: PE\0\0 + SizeOfOptionalHeader = 0xF0 + PE32+ magic 0x20B.
        img[0x80..0x84].copy_from_slice(b"PE\0\0");
        img[0x80 + 20..0x80 + 22].copy_from_slice(&0xF0u16.to_le_bytes());
        let opt = 0x80 + 24;
        img[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
        // Export directory at RVA 0x400, size 0x100.
        img[opt + 112..opt + 116].copy_from_slice(&0x400u32.to_le_bytes());
        img[opt + 116..opt + 120].copy_from_slice(&0x100u32.to_le_bytes());
        // IMAGE_EXPORT_DIRECTORY: 2 functions, 2 names (1 forwarder inside export dir, 1 real).
        let exp = 0x400;
        img[exp + 20..exp + 24].copy_from_slice(&2u32.to_le_bytes()); // NumberOfFunctions
        img[exp + 24..exp + 28].copy_from_slice(&2u32.to_le_bytes()); // NumberOfNames
        img[exp + 28..exp + 32].copy_from_slice(&0x430u32.to_le_bytes()); // AddressOfFunctions
        img[exp + 32..exp + 36].copy_from_slice(&0x440u32.to_le_bytes()); // AddressOfNames
        img[exp + 36..exp + 40].copy_from_slice(&0x450u32.to_le_bytes()); // AddressOfNameOrdinals
        // Functions: [0] = 0x1000 (real), [1] = 0x480 (forwarder inside 0x400..0x500).
        img[0x430..0x434].copy_from_slice(&0x1000u32.to_le_bytes());
        img[0x434..0x438].copy_from_slice(&0x480u32.to_le_bytes());
        // Names: [0] -> 0x460 ("RealEntry"), [1] -> 0x470 ("Fwd").
        img[0x440..0x444].copy_from_slice(&0x460u32.to_le_bytes());
        img[0x444..0x448].copy_from_slice(&0x470u32.to_le_bytes());
        // Ordinals: [0] = 0, [1] = 1.
        img[0x450..0x452].copy_from_slice(&0u16.to_le_bytes());
        img[0x452..0x454].copy_from_slice(&1u16.to_le_bytes());
        img[0x460..0x46A].copy_from_slice(b"RealEntry\0");
        img[0x470..0x474].copy_from_slice(b"Fwd\0");

        let base = img.as_ptr() as usize;
        assert_eq!(super::pe_export_symbol(base, 0x1024), Some(("RealEntry".into(), 0x24)));
        assert_eq!(super::pe_export_symbol(base, 0x488), None);
        assert_eq!(super::pe_export_symbol(0, 0x10), None);
        assert_eq!(super::pe_export_symbol(0x1000, 0x10), None);

        img[0] = b'X';
        assert_eq!(super::pe_export_symbol(img.as_ptr() as usize, 0x1024), None);

        // Unterminated string returns None cleanly.
        let unterminated = [b'A'; 128];
        assert_eq!(super::read_export_name_bounded(unterminated.as_ptr() as usize, 128), None);
    }
}
