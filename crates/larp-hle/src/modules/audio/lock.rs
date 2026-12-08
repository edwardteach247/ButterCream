//! `LARP_AUDIO_LOCK=report|1`: keeps the audio path's memory resident in the
//! process working set so a trimmed working set late in a session does not
//! page it out (off unless set).
//!
//! Covered ranges, by kind:
//! - APU heap blocks (XMA input packets, output rings, context arrays)
//! - XMA decoder PCM queues / scratch buffers
//! - WASAPI render buffer staging pages (`dev`)
//! - Audio thread stacks (XMA decoder, title XMA reader, WASAPI feeder; top 256 KiB)
//!
//! Total locked memory is capped at `LARP_AUDIO_LOCK_MB` (default and max: 64 MiB).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Off,
    Report,
    On,
}

pub(super) fn parse_mode(raw: Option<&str>) -> Mode {
    match raw.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("report") => Mode::Report,
        Some(v)
            if v == "1"
                || v.eq_ignore_ascii_case("on")
                || v.eq_ignore_ascii_case("true") =>
        {
            Mode::On
        }
        None => Mode::Off,
        Some(v)
            if v.is_empty()
                || v == "0"
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false") =>
        {
            Mode::Off
        }
        Some(other) => {
            tracing::warn!("LARP_AUDIO_LOCK={other}: not report or 1; off");
            Mode::Off
        }
    }
}

pub(super) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var("LARP_AUDIO_LOCK").ok().as_deref());
        if mode != Mode::Off {
            tracing::info!(
                ?mode,
                cap_mb = cap() >> 20,
                "audio lock (LARP_AUDIO_LOCK): APU heap blocks, decoder PCM queues, WASAPI render buffer pages and \
                 audio thread stacks; a line every 5 s while voices play"
            );
        }
        mode
    })
}

fn cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("LARP_AUDIO_LOCK_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(64);
        mb.clamp(1, 64) << 20
    })
}

const PAGE: usize = 4096;

pub(super) const HEAP: usize = 0;
pub(super) const DECODE: usize = 1;
pub(super) const STAGING: usize = 2;
pub(super) const STACK: usize = 3;
const KINDS: usize = 4;
const KIND_NAMES: [&str; KINDS] = ["APU heap", "decode state", "WASAPI staging", "thread stacks"];

#[derive(Default)]
struct Locks {
    /// Bytes counted (report: would be locked; 1: locked), by kind.
    bytes: [u64; KINDS],
    /// Bytes past the cap, by kind.
    over: [u64; KINDS],
    /// Heap blocks counted: start to length (page multiple).
    heap: HashMap<usize, usize>,
    /// Pages counted of the other kinds.
    pages: HashSet<usize>,
    /// Ranges of the other kinds, for the check.
    ranges: Vec<(usize, usize)>,
    raised: bool,
    failed: u64,
    check_from: usize,
}

static LOCKS: Mutex<Option<Locks>> = Mutex::new(None);
static FAILED_SAID: AtomicU64 = AtomicU64::new(0);

fn locks() -> std::sync::MutexGuard<'static, Option<Locks>> {
    LOCKS.lock().unwrap_or_else(|e| e.into_inner())
}

fn total(l: &Locks) -> u64 {
    l.bytes.iter().sum()
}

/// The size and alignment an APU heap block is allocated with: whole pages
/// when `LARP_AUDIO_LOCK=1` so unlocking one block never unlocks a neighbour's page.
pub(super) fn heap_layout(size: usize, align: usize) -> (usize, usize) {
    if mode() == Mode::On {
        (size.max(1).next_multiple_of(PAGE), align.max(PAGE))
    } else {
        (size, align)
    }
}

/// Once, before the first lock: raises the process minimum working set by the
/// cap plus 16 MiB (soft limits).
#[cfg(windows)]
fn raise(l: &mut Locks) {
    use windows_sys::Win32::System::Memory::{
        GetProcessWorkingSetSizeEx, QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE,
        SetProcessWorkingSetSizeEx,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if l.raised {
        return;
    }
    l.raised = true;
    let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
    // SAFETY: own process; out parameters.
    let ok = unsafe {
        GetProcessWorkingSetSizeEx(GetCurrentProcess(), &mut min, &mut max, &mut flags) != 0 && {
            let new_min = min + cap() + (16 << 20);
            let new_max = max.max(new_min + (16 << 20));
            SetProcessWorkingSetSizeEx(
                GetCurrentProcess(),
                new_min,
                new_max,
                QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE,
            ) != 0
        }
    };
    if ok {
        tracing::info!(
            before_min_mb = min >> 20,
            raised_by_mb = (cap() + (16 << 20)) >> 20,
            "audio lock: the process's minimum working set raised (soft limits)"
        );
    } else {
        // SAFETY: plain query.
        let error = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        tracing::warn!(
            error,
            "audio lock: the minimum working set could not be raised; locks may fail (each is said)"
        );
    }
}

/// `VirtualLock` of a page range; a failure is counted and logged.
#[cfg(windows)]
fn lock_range(l: &mut Locks, at: usize, len: usize, kind: usize) -> bool {
    raise(l);
    // SAFETY: committed memory of this process (a live block, a stack, a mapped buffer).
    if unsafe { windows_sys::Win32::System::Memory::VirtualLock(at as *const c_void, len) } != 0 {
        return true;
    }
    // SAFETY: plain query.
    let error = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    l.failed += 1;
    FAILED_SAID.fetch_add(1, Relaxed);
    tracing::warn!(
        error,
        kind = KIND_NAMES[kind],
        kb = len >> 10,
        at = format_args!("{at:#x}"),
        "audio lock: VirtualLock failed (lock_failed, must be 0)"
    );
    false
}

#[cfg(not(windows))]
fn lock_range(_l: &mut Locks, _at: usize, _len: usize, _kind: usize) -> bool {
    false
}

/// An APU heap block made (`ptr`, its layout's size).
pub(super) fn heap_block(ptr: usize, len: usize) {
    let mode = mode();
    if mode == Mode::Off || len == 0 {
        return;
    }
    let len = len.next_multiple_of(PAGE);
    let mut guard = locks();
    let l = guard.get_or_insert_with(Locks::default);
    if total(l) + len as u64 > cap() as u64 {
        l.over[HEAP] += len as u64;
        return;
    }
    if mode == Mode::On && !lock_range(l, ptr, len, HEAP) {
        return;
    }
    l.heap.insert(ptr, len);
    l.bytes[HEAP] += len as u64;
}

/// An APU heap block about to be freed.
pub(super) fn heap_unblock(ptr: usize) {
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let mut guard = locks();
    let Some(l) = guard.as_mut() else {
        return;
    };
    if let Some(len) = l.heap.remove(&ptr) {
        l.bytes[HEAP] -= len as u64;
        #[cfg(windows)]
        if mode == Mode::On {
            // SAFETY: a range this module locked, still allocated.
            unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(ptr as *const c_void, len) };
        }
    }
}

/// A range of another kind; its pages counted (and locked) once, never unlocked.
pub(super) fn region(kind: usize, at: usize, len: usize) {
    let mode = mode();
    if mode == Mode::Off || len == 0 {
        return;
    }
    let first = at & !(PAGE - 1);
    let end = (at + len).next_multiple_of(PAGE);
    let mut guard = locks();
    let l = guard.get_or_insert_with(Locks::default);
    let mut page = first;
    while page < end {
        if l.pages.contains(&page) {
            page += PAGE;
            continue;
        }
        let run = page;
        while page < end && !l.pages.contains(&page) {
            page += PAGE;
        }
        let bytes = page - run;
        if total(l) + bytes as u64 > cap() as u64 {
            l.over[kind] += bytes as u64;
            continue;
        }
        if mode == Mode::On && !lock_range(l, run, bytes, kind) {
            continue;
        }
        l.pages.extend((run..page).step_by(PAGE));
        l.ranges.push((run, bytes));
        l.bytes[kind] += bytes as u64;
    }
}

/// The calling thread's stack, its top 256 KiB of committed pages; once a thread.
pub(super) fn this_thread_stack(_who: &'static str) {
    thread_local! {
        static DONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if mode() == Mode::Off || DONE.with(|d| d.replace(true)) {
        return;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let (mut low, mut high) = (0usize, 0usize);
        // SAFETY: plain queries of the calling thread's own stack.
        unsafe {
            windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits(&mut low, &mut high);
            if high <= low {
                return;
            }
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if VirtualQuery((high - PAGE) as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
                return;
            }
            let base = (info.BaseAddress as usize)
                .max(high.saturating_sub(256 << 10))
                .max(low);
            region(STACK, base, high - base);
        }
    }
}

/// `PSAPI_WORKING_SET_EX_INFORMATION`.
#[repr(C)]
#[derive(Clone, Copy)]
struct WsEx {
    at: usize,
    attributes: usize,
}

/// Every 5 s from the decoder thread: checks up to 1024 pages of the counted
/// ranges via `K32QueryWorkingSetEx`. Zero cost when `LARP_AUDIO_LOCK` is unset.
pub(super) fn tick() {
    static AT: Mutex<Option<Instant>> = Mutex::new(None);
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    {
        let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        match *at {
            Some(t) if now.duration_since(t).as_secs() < 5 => return,
            _ => *at = Some(now),
        }
    }
    let (pages, bytes, over, failed) = {
        let mut guard = locks();
        let Some(l) = guard.as_mut() else {
            return;
        };
        let mut all: Vec<usize> = Vec::new();
        for (&at, &len) in &l.heap {
            all.extend((at..at + len).step_by(PAGE));
        }
        for &(at, len) in &l.ranges {
            all.extend((at..at + len).step_by(PAGE));
        }
        let from = if all.is_empty() { 0 } else { l.check_from % all.len() };
        l.check_from = from + 1024;
        let pages: Vec<usize> = all
            .iter()
            .cycle()
            .skip(from)
            .take(all.len().min(1024))
            .copied()
            .collect();
        (pages, l.bytes, l.over, l.failed)
    };
    let mut query: Vec<WsEx> = pages.iter().map(|&at| WsEx { at, attributes: 0 }).collect();
    let (mut out, mut lost) = (0u64, 0u64);
    #[cfg(windows)]
    if !query.is_empty() {
        // SAFETY: own process; an array of the entries the call fills.
        let ok = unsafe {
            windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                query.as_mut_ptr().cast(),
                (query.len() * size_of::<WsEx>()) as u32,
            ) != 0
        };
        if ok {
            for q in &query {
                let valid = q.attributes & 1 != 0;
                let locked = q.attributes >> 22 & 1 != 0;
                out += u64::from(!valid);
                lost += u64::from(mode == Mode::On && !locked);
            }
        }
    }
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let kinds: Vec<String> = (0..KINDS)
        .map(|i| format!("{} {:.2}", KIND_NAMES[i], mb(bytes[i])))
        .collect();
    let over_text: Vec<String> = (0..KINDS)
        .filter(|&i| over[i] > 0)
        .map(|i| format!("{} {:.2}", KIND_NAMES[i], mb(over[i])))
        .collect();
    tracing::info!(
        "audio lock (LARP_AUDIO_LOCK={}): MB {} {:.2} in all (cap {}) by kind: {}; past the cap MB: {}; of {} sampled \
         pages {} out of the working set{}; lock_failed {failed} (must be 0)",
        if mode == Mode::On { "1" } else { "report" },
        if mode == Mode::On { "locked" } else { "that would be locked" },
        mb(bytes.iter().sum()),
        cap() >> 20,
        kinds.join(", "),
        if over_text.is_empty() {
            "none".to_string()
        } else {
            over_text.join(", ")
        },
        pages.len(),
        out,
        if mode == Mode::On {
            format!(", lock_lost {lost} (must be 0)")
        } else {
            String::new()
        },
    );
}
