//! Opt-in RAM accounting & working-set trim (`LARP_RAM=off|count|trim`, default
//! `off`; adapted from `Mangrove VIr 5765dd7`/`c9bf210`, GPL-3.0).
//!
//! When `LARP_RAM` is unset or `off` (default): ZERO syscall hooks are
//! installed, ZERO background threads are spawned, ZERO overhead is incurred.
//!
//! When `LARP_RAM=count` or `LARP_RAM=trim`:
//! - Records allocation call sites via 5 lock-free syscall detours installed in
//!   `apps/larp/src/ramhooks.rs`.
//! - Every 5 s on `larp-ram-cut` (`THREAD_PRIORITY_BELOW_NORMAL`), walks VAS
//!   (`VirtualQuery`) + working set (`K32QueryWorkingSet`) and logs top
//!   resident modules/owners plus `allocators::ram_counts()`.
//! - In `trim` mode: trims `LARP_RAM_TRIM_ALSO` modules (default
//!   `NvMemMapStoragex.dll`, or `"none"` to skip) up to `LARP_RAM_TRIM_MB`
//!   (default `1024 MiB` per walk) using **4 MiB chunked `VirtualUnlock`**
//!   (matching `drivercache.rs` so `WorkingSetMutex` never stalls 65–144 ms),
//!   with 60 s hot-page hold-off on any pages that fault back in, while
//!   excluding `*.nvph` shader-cache views whenever `drivercache` is active.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION,
    PAGE_GUARD, PAGE_WRITECOMBINE, VirtualQuery, VirtualUnlock,
};

const PAGE: usize = 4096;
const USER_TOP: usize = 0x7FFF_FFFF_0000;
/// 4 MiB chunk size per `VirtualUnlock` call (matches `drivercache::PIECE`,
/// preventing long `WorkingSetMutex` holds mid-gameplay).
const TRIM_PIECE: usize = 4 << 20;

/// What `LARP_RAM` asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    Count,
    Trim,
}

/// Parses `LARP_RAM`: `count`, `trim`; anything else (or unset) is `Off`.
pub fn mode_of(v: Option<&str>) -> Mode {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("count") => Mode::Count,
        Some("trim") => Mode::Trim,
        _ => Mode::Off,
    }
}

/// Active `LARP_RAM` mode (read once; default `Mode::Off`).
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("LARP_RAM").ok().as_deref()))
}

fn trim_cap_of(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1024)
        .min(1 << 20)
        << 20
}

fn trim_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| trim_cap_of(std::env::var("LARP_RAM_TRIM_MB").ok().as_deref()))
}

fn also_of(v: Option<&str>) -> Vec<String> {
    match v {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.eq_ignore_ascii_case("none") || trimmed.eq_ignore_ascii_case("off") {
                return Vec::new();
            }
            trimmed
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        }
        None => vec!["nvmemmapstoragex.dll".to_owned()],
    }
}

fn trim_also() -> &'static [String] {
    static ALSO: OnceLock<Vec<String>> = OnceLock::new();
    ALSO.get_or_init(|| also_of(std::env::var("LARP_RAM_TRIM_ALSO").ok().as_deref()))
}

/// Origin of an intercepted allocation base.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Via {
    Alloc = 1,
    View = 2,
    Wddm = 3,
}

const SLOTS: usize = 1 << 16;
const FRAMES: usize = 3;

struct Entry {
    base: AtomicUsize,
    size: AtomicUsize,
    via: AtomicU8,
    frames: [AtomicUsize; FRAMES],
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY: Entry = Entry {
    base: AtomicUsize::new(0),
    size: AtomicUsize::new(0),
    via: AtomicU8::new(0),
    frames: [const { AtomicUsize::new(0) }; FRAMES],
};

static TABLE: [Entry; SLOTS] = [EMPTY; SLOTS];
static FULL: AtomicU64 = AtomicU64::new(0);
static RECORDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SKIP: [[AtomicUsize; 2]; 8] = [const { [AtomicUsize::new(0), AtomicUsize::new(0)] }; 8];
static ARMED: AtomicU8 = AtomicU8::new(0);
static COLLECT: OnceLock<fn()> = OnceLock::new();

fn slot_of(base: usize) -> usize {
    ((base >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 48) & (SLOTS - 1)
}

fn skipped(at: usize) -> bool {
    SKIP.iter().any(|r| {
        let (a, b) = (r[0].load(Relaxed), r[1].load(Relaxed));
        a != 0 && a <= at && at < b
    })
}

/// Registers a system DLL address range to skip when capturing call sites.
pub fn skip_module(base: usize, size: usize) {
    for r in &SKIP {
        if r[0].load(Relaxed) == 0 {
            r[1].store(base.saturating_add(size), Relaxed);
            r[0].store(base, Relaxed);
            return;
        }
    }
}

/// Records the bitmask of armed hooks (5 bits).
pub fn armed(mask: u8) {
    ARMED.store(mask, Relaxed);
}

/// Registers an optional allocator purge callback (e.g. `mi_collect(true)`).
pub fn collect_with(f: fn()) {
    let _ = COLLECT.set(f);
}

#[inline(never)]
fn record_skip(base: usize, size: usize, via: Via, skip: u32) {
    if base == 0 {
        return;
    }
    let mut raw = [std::ptr::null_mut::<core::ffi::c_void>(); 32];
    // SAFETY: captures up to 32 stack frames from the current thread.
    let n = unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(
            skip,
            32,
            raw.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    } as usize;
    let mut frames = [0usize; FRAMES];
    let mut k = 0usize;
    for &f in &raw[..n.min(raw.len())] {
        let addr = f as usize;
        if skipped(addr) {
            continue;
        }
        if k < FRAMES {
            frames[k] = addr;
            k += 1;
            if k == FRAMES {
                break;
            }
        }
    }
    let mut i = slot_of(base);
    for _ in 0..64 {
        let e = &TABLE[i];
        let old = e.base.load(Relaxed);
        if old == base {
            if via == Via::Wddm {
                return;
            }
        } else if old != 0 || e.base.compare_exchange(0, base, Relaxed, Relaxed).is_err() {
            i = (i + 1) & (SLOTS - 1);
            continue;
        }
        e.size.store(size, Relaxed);
        e.via.store(via as u8, Relaxed);
        for (slot, f) in e.frames.iter().zip(frames) {
            slot.store(f, Relaxed);
        }
        RECORDS[via as usize].fetch_add(1, Relaxed);
        return;
    }
    FULL.fetch_add(1, Relaxed);
}

/// Returns the recorded call-site frames for an allocation base (if any).
pub fn site_of(base: usize) -> Option<[usize; FRAMES]> {
    let mut i = slot_of(base);
    for _ in 0..64 {
        let e = &TABLE[i];
        let b = e.base.load(Relaxed);
        if b == base {
            return Some([
                e.frames[0].load(Relaxed),
                e.frames[1].load(Relaxed),
                e.frames[2].load(Relaxed),
            ]);
        }
        if b == 0 {
            return None;
        }
        i = (i + 1) & (SLOTS - 1);
    }
    None
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: querying our own process address space.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    (n != 0).then_some(info)
}

const SELF: isize = -1;

pub static ORIGINAL_ALLOC: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_ALLOC_EX: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_VIEW: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_VIEW_EX: AtomicUsize = AtomicUsize::new(0);
pub static ORIGINAL_LOCK2: AtomicUsize = AtomicUsize::new(0);

type Alloc = unsafe extern "system" fn(isize, *mut *mut core::ffi::c_void, usize, *mut usize, u32, u32) -> i32;
type AllocEx = unsafe extern "system" fn(
    isize,
    *mut *mut core::ffi::c_void,
    *mut usize,
    u32,
    u32,
    *mut core::ffi::c_void,
    u32,
) -> i32;
type View = unsafe extern "system" fn(
    isize,
    isize,
    *mut *mut core::ffi::c_void,
    usize,
    usize,
    *mut i64,
    *mut usize,
    u32,
    u32,
    u32,
) -> i32;
type ViewEx = unsafe extern "system" fn(
    isize,
    isize,
    *mut *mut core::ffi::c_void,
    *mut i64,
    *mut usize,
    u32,
    u32,
    *mut core::ffi::c_void,
    u32,
) -> i32;
type Lock2 = unsafe extern "system" fn(*mut Lock2Args) -> i32;

/// `D3DKMT_LOCK2`: device, allocation, flags, then CPU pointer.
#[repr(C)]
pub struct Lock2Args {
    device: u32,
    allocation: u32,
    flags: u32,
    data: *mut core::ffi::c_void,
}

/// `NtAllocateVirtualMemory` detour.
///
/// # Safety
/// Called by the Windows syscall stub with OS arguments.
#[inline(never)]
pub unsafe extern "system" fn hook_alloc(
    process: isize,
    base: *mut *mut core::ffi::c_void,
    zero: usize,
    size: *mut usize,
    kind: u32,
    protect: u32,
) -> i32 {
    // SAFETY: detour stored original stub before publishing hook.
    let f: Alloc = unsafe { std::mem::transmute(ORIGINAL_ALLOC.load(Relaxed)) };
    let status = unsafe { f(process, base, zero, size, kind, protect) };
    if status >= 0 && process == SELF && kind & MEM_RESERVE != 0 && !base.is_null() && !size.is_null() {
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::Alloc, 2);
    }
    status
}

/// `NtAllocateVirtualMemoryEx` detour.
///
/// # Safety
/// Called by the Windows syscall stub with OS arguments.
#[inline(never)]
pub unsafe extern "system" fn hook_alloc_ex(
    process: isize,
    base: *mut *mut core::ffi::c_void,
    size: *mut usize,
    kind: u32,
    protect: u32,
    params: *mut core::ffi::c_void,
    count: u32,
) -> i32 {
    // SAFETY: detour stored original stub before publishing hook.
    let f: AllocEx = unsafe { std::mem::transmute(ORIGINAL_ALLOC_EX.load(Relaxed)) };
    let status = unsafe { f(process, base, size, kind, protect, params, count) };
    if status >= 0 && process == SELF && kind & MEM_RESERVE != 0 && !base.is_null() && !size.is_null() {
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::Alloc, 2);
    }
    status
}

/// `NtMapViewOfSection` detour.
///
/// # Safety
/// Called by the Windows syscall stub with OS arguments.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe extern "system" fn hook_view(
    section: isize,
    process: isize,
    base: *mut *mut core::ffi::c_void,
    zero: usize,
    commit: usize,
    offset: *mut i64,
    size: *mut usize,
    inherit: u32,
    kind: u32,
    protect: u32,
) -> i32 {
    // SAFETY: detour stored original stub before publishing hook.
    let f: View = unsafe { std::mem::transmute(ORIGINAL_VIEW.load(Relaxed)) };
    let status = unsafe { f(section, process, base, zero, commit, offset, size, inherit, kind, protect) };
    if status >= 0 && process == SELF && !base.is_null() && !size.is_null() {
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::View, 2);
    }
    status
}

/// `NtMapViewOfSectionEx` detour.
///
/// # Safety
/// Called by the Windows syscall stub with OS arguments.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub unsafe extern "system" fn hook_view_ex(
    section: isize,
    process: isize,
    base: *mut *mut core::ffi::c_void,
    offset: *mut i64,
    size: *mut usize,
    kind: u32,
    protect: u32,
    params: *mut core::ffi::c_void,
    count: u32,
) -> i32 {
    // SAFETY: detour stored original stub before publishing hook.
    let f: ViewEx = unsafe { std::mem::transmute(ORIGINAL_VIEW_EX.load(Relaxed)) };
    let status = unsafe { f(section, process, base, offset, size, kind, protect, params, count) };
    if status >= 0 && process == SELF && !base.is_null() && !size.is_null() {
        record_skip(unsafe { *base } as usize, unsafe { *size }, Via::View, 2);
    }
    status
}

/// `NtGdiDdDDILock2` detour.
///
/// # Safety
/// Called by the Windows syscall stub with OS arguments.
#[inline(never)]
pub unsafe extern "system" fn hook_lock2(args: *mut Lock2Args) -> i32 {
    // SAFETY: detour stored original stub before publishing hook.
    let f: Lock2 = unsafe { std::mem::transmute(ORIGINAL_LOCK2.load(Relaxed)) };
    let status = unsafe { f(args) };
    if status >= 0 && !args.is_null() {
        let data = unsafe { (*args).data } as usize;
        if let Some(info) = query(data) {
            record_skip(info.AllocationBase as usize, info.RegionSize, Via::Wddm, 2);
        }
    }
    status
}

/// Maps loaded DLL address ranges to lowercase base filenames.
fn loaded_modules() -> Vec<(usize, usize, String)> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32EnumProcessModules, K32GetModuleFileNameExW, K32GetModuleInformation, MODULEINFO,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let proc = unsafe { GetCurrentProcess() };
    let mut handles = vec![std::ptr::null_mut(); 512];
    let mut needed = 0u32;
    // SAFETY: querying loaded modules of our own process.
    let ok = unsafe {
        K32EnumProcessModules(
            proc,
            handles.as_mut_ptr(),
            (handles.len() * size_of::<*mut core::ffi::c_void>()) as u32,
            &mut needed,
        )
    };
    if ok == 0 {
        return Vec::new();
    }
    let count = (needed as usize / size_of::<*mut core::ffi::c_void>()).min(handles.len());
    let mut out = Vec::with_capacity(count);
    let mut name_buf = [0u16; 512];
    for &h in &handles[..count] {
        let mut mi = MODULEINFO::default();
        // SAFETY: valid module handle from K32EnumProcessModules.
        if unsafe { K32GetModuleInformation(proc, h, &mut mi, size_of::<MODULEINFO>() as u32) } == 0 {
            continue;
        }
        let n = unsafe { K32GetModuleFileNameExW(proc, h, name_buf.as_mut_ptr(), name_buf.len() as u32) } as usize;
        let full = String::from_utf16_lossy(&name_buf[..n.min(name_buf.len())]);
        let base_name = full
            .rsplit(['\\', '/'])
            .next()
            .unwrap_or(&full)
            .to_ascii_lowercase();
        let base = mi.lpBaseOfDll as usize;
        out.push((base, base.saturating_add(mi.SizeOfImage as usize), base_name));
    }
    out.sort_unstable_by_key(|m| m.0);
    out
}

fn module_for(mods: &[(usize, usize, String)], addr: usize) -> Option<&str> {
    if addr == 0 {
        return None;
    }
    let idx = mods.partition_point(|m| m.0 <= addr);
    if idx == 0 {
        return None;
    }
    let (lo, hi, name) = &mods[idx - 1];
    (addr >= *lo && addr < *hi).then_some(name.as_str())
}

fn mapped_file_name(addr: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut buf = [0u16; 512];
    // SAFETY: querying mapped file path for a committed MEM_MAPPED view in our process.
    let n = unsafe { K32GetMappedFileNameW(GetCurrentProcess(), addr as *const _, buf.as_mut_ptr(), buf.len() as u32) }
        as usize;
    (n != 0).then(|| String::from_utf16_lossy(&buf[..n.min(buf.len())]))
}

fn working_set_pages() -> Vec<usize> {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSet;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut cap = 1usize << 19; // 512K entries (~4 MiB buffer)
    for _ in 0..4 {
        let mut buf: Vec<usize> = vec![0usize; cap];
        let bytes = (buf.len() * size_of::<usize>()) as u32;
        // SAFETY: `buf` holds `bytes` bytes for `PSAPI_WORKING_SET_INFORMATION`.
        let ok = unsafe { K32QueryWorkingSet(GetCurrentProcess(), buf.as_mut_ptr().cast(), bytes) };
        let count = buf[0];
        if ok != 0 {
            let mut pages: Vec<usize> = buf[1..=count.min(buf.len() - 1)]
                .iter()
                .map(|&entry| entry & !0xFFF)
                .filter(|&a| a < USER_TOP)
                .collect();
            pages.sort_unstable();
            pages.dedup();
            return pages;
        }
        cap = (count + count / 4 + 4096).min(16 << 20);
    }
    Vec::new()
}

fn resident_runs(pages: &[usize], ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    for &(lo, hi) in ranges {
        if lo >= hi {
            continue;
        }
        let start = pages.partition_point(|&p| p < lo);
        let mut cur: Option<(usize, usize)> = None;
        for &p in &pages[start..] {
            if p >= hi {
                break;
            }
            let p_end = p + PAGE;
            match cur {
                Some((a, b)) if b == p => cur = Some((a, p_end)),
                Some(run) => {
                    runs.push(run);
                    cur = Some((p, p_end));
                }
                None => cur = Some((p, p_end)),
            }
        }
        if let Some(run) = cur {
            runs.push(run);
        }
    }
    runs
}

/// Takes resident pages of `runs` out of the working set in **4 MiB pieces**
/// (preventing long `WorkingSetMutex` stalls mid-gameplay).
fn trim_runs(runs: &[(usize, usize)]) -> u64 {
    let mut bytes = 0u64;
    for &(a, b) in runs {
        let mut at = a;
        while at < b {
            let chunk = (b - at).min(TRIM_PIECE);
            // SAFETY: committed pages of this process; unlocking non-locked pages
            // moves them from working set to standby without changing their data.
            unsafe { VirtualUnlock(at as *const _, chunk) };
            bytes += chunk as u64;
            at += chunk;
            if at < b {
                std::thread::yield_now();
            }
        }
    }
    bytes
}

#[derive(Default)]
struct Trim {
    last: Vec<(usize, usize)>,
    hot: Vec<(usize, usize, Instant)>,
    totals: [u64; 2],
    last_us: u64,
}

impl Trim {
    fn cut(&mut self, pages: &[usize], targets: &[(usize, usize)], cap: usize) -> (u64, u64) {
        let now = Instant::now();
        let back = resident_runs(pages, &self.last);
        let back_bytes: u64 = back.iter().map(|r| (r.1 - r.0) as u64).sum();
        for &(a, b) in &back {
            self.hot.push((a, b, now + Duration::from_secs(60)));
        }
        self.hot.retain(|h| h.2 > now);
        let mut runs = resident_runs(pages, targets);
        if !self.hot.is_empty() {
            runs.retain(|&(a, b)| !self.hot.iter().any(|h| h.0 < b && a < h.1));
        }
        let mut left = cap;
        let mut taken = Vec::new();
        for (a, b) in runs {
            if left == 0 {
                break;
            }
            let b = b.min(a + left);
            left -= b - a;
            taken.push((a, b));
        }
        let t0 = Instant::now();
        let trimmed = trim_runs(&taken);
        self.last_us = t0.elapsed().as_micros() as u64;
        self.last = taken;
        self.totals[0] += trimmed;
        self.totals[1] += back_bytes;
        (trimmed, back_bytes)
    }
}

fn os_figures() -> (u64, u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut p: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    p.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: querying our own process memory counters.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut p).cast::<PROCESS_MEMORY_COUNTERS>(), p.cb) };
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: querying system memory status.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (p.WorkingSetSize as u64, p.PrivateUsage as u64, m.ullAvailPhys)
}

fn resident_ex(at: usize, count: usize) -> Vec<bool> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = (0..count)
        .map(|i| {
            let mut e: PSAPI_WORKING_SET_EX_INFORMATION = Default::default();
            e.VirtualAddress = (at + i * PAGE) as *mut _;
            e
        })
        .collect();
    let bytes = (info.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
    // SAFETY: `info` holds `bytes` bytes.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), bytes) } != 0;
    info.iter()
        .map(|e| ok && unsafe { e.VirtualAttributes.Flags } & 1 != 0)
        .collect()
}

/// Positive control: allocates 1 MiB, writes pattern, trims via 4 MiB chunked
/// `VirtualUnlock`, verifies pages left working set AND read back intact.
pub fn control() -> (bool, bool) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const LEN: usize = 1 << 20;
    // SAFETY: fresh private allocation owned by this check.
    let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    if at == 0 {
        return (false, false);
    }
    let pattern = |i: usize| (i.wrapping_mul(2654435761) >> 7) as u8 | 1;
    // SAFETY: `LEN` committed bytes at `at`.
    let bytes = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = pattern(i);
    }
    trim_runs(&[(at, at + LEN)]);
    let left = !resident_ex(at, LEN / PAGE).iter().any(|&r| r);
    let right = bytes.iter().enumerate().all(|(i, &b)| b == pattern(i));
    // SAFETY: releasing our own allocation.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    (left, right)
}

fn is_nvph_driver_cache(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".nvph") || lower.contains("\\nvidia\\dxcache\\")
}

/// Starts the background `larp-ram-cut` thread once (no-op when `Mode::Off`).
pub fn start() {
    let m = mode();
    if m == Mode::Off {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(move || {
        if m == Mode::Trim {
            let (left, right) = control();
            tracing::info!(
                left,
                right,
                cap_mb = trim_cap() >> 20,
                targets = ?trim_also(),
                "ram cut: positive control completed (4 MiB chunked VirtualUnlock)"
            );
        }
        let _ = std::thread::Builder::new()
            .name("larp-ram-cut".into())
            .spawn(move || run(m));
    });
}

fn run(m: Mode) {
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let mut trim = Trim::default();
    let mut walk = 0u64;
    let skip_nvph = crate::drivercache::active();
    loop {
        std::thread::sleep(Duration::from_secs(5));
        walk += 1;
        let pages = working_set_pages();
        let mods = loaded_modules();
        let also = trim_also();
        let mut by_owner: HashMap<String, u64> = HashMap::new();
        let mut targets: Vec<(usize, usize)> = Vec::new();
        let mut at = 0usize;
        while at < USER_TOP {
            let Some(info) = query(at) else { break };
            if info.RegionSize == 0 {
                break;
            }
            let next = at.saturating_add(info.RegionSize);
            if info.State == MEM_COMMIT
                && info.Protect & (PAGE_GUARD | PAGE_WRITECOMBINE) == 0
                && (info.Type == MEM_PRIVATE || info.Type == MEM_MAPPED || info.Type == MEM_IMAGE)
            {
                let start_idx = pages.partition_point(|&p| p < at);
                let end_idx = pages.partition_point(|&p| p < next);
                let res_bytes = ((end_idx - start_idx) * PAGE) as u64;
                if res_bytes > 0 {
                    let alloc_base = info.AllocationBase as usize;
                    let mut owner = site_of(alloc_base)
                        .and_then(|frames| frames.iter().find_map(|&f| module_for(&mods, f)))
                        .map(str::to_owned);
                    let mut nvph_view = false;
                    if info.Type == MEM_MAPPED
                        && let Some(path) = mapped_file_name(at)
                    {
                        if is_nvph_driver_cache(&path) {
                            nvph_view = true;
                        }
                        if owner.is_none() {
                            owner = Some(
                                path.rsplit(['\\', '/'])
                                    .next()
                                    .unwrap_or("mapped")
                                    .to_ascii_lowercase(),
                            );
                        }
                    }
                    let label = owner.unwrap_or_else(|| {
                        if info.Type == MEM_IMAGE {
                            "image".to_owned()
                        } else if info.Type == MEM_MAPPED {
                            "mapped".to_owned()
                        } else {
                            "private".to_owned()
                        }
                    });
                    *by_owner.entry(label.clone()).or_insert(0) += res_bytes;
                    if m == Mode::Trim
                        && !(skip_nvph && nvph_view)
                        && also.iter().any(|t| t == &label)
                    {
                        targets.push((at, next));
                    }
                }
            }
            at = next;
        }
        let trim_out = if m == Mode::Trim {
            let out = trim.cut(&pages, &targets, trim_cap());
            if let Some(collect) = COLLECT.get() {
                collect();
            }
            Some(out)
        } else {
            None
        };
        let os = os_figures();
        let alloc = crate::allocators::ram_counts();
        let mut top: Vec<(String, u64)> = by_owner.into_iter().collect();
        top.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let top_str: String = top
            .iter()
            .take(8)
            .map(|(k, v)| format!("{k}={}MB", v >> 20))
            .collect::<Vec<_>>()
            .join(", ");
        tracing::info!(
            walk,
            mode = ?m,
            hooks = ARMED.load(Relaxed).count_ones(),
            ws_mb = os.0 >> 20,
            private_mb = os.1 >> 20,
            avail_mb = os.2 >> 20,
            alloc_alive = alloc[0],
            alloc_free = alloc[1],
            alloc_idle_gone = alloc[2],
            alloc_renew_gone = alloc[3],
            trimmed_mb = trim_out.map_or(0, |(t, _)| t >> 20),
            came_back_mb = trim_out.map_or(0, |(_, b)| b >> 20),
            trim_ms = trim.last_us / 1000,
            top = %top_str,
            "ram cut"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ram_mode_and_also_parsing_default_off() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("")), Mode::Off);
        assert_eq!(mode_of(Some("off")), Mode::Off);
        assert_eq!(mode_of(Some("count")), Mode::Count);
        assert_eq!(mode_of(Some("TRIM")), Mode::Trim);
        assert_eq!(also_of(None), vec!["nvmemmapstoragex.dll"]);
        assert!(also_of(Some("none")).is_empty());
        assert_eq!(
            also_of(Some("NvMemMapStoragex.dll, nvwgf2umx.dll")),
            vec!["nvmemmapstoragex.dll", "nvwgf2umx.dll"]
        );
        assert!(is_nvph_driver_cache(r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\a.nvph"));
        assert!(!is_nvph_driver_cache(r"\Device\HarddiskVolume3\Windows\System32\nvmemmapstoragex.dll"));
    }

    #[test]
    fn positive_control_trims_working_set_and_preserves_bytes() {
        let (left, right) = control();
        assert!(left, "4 MiB chunked VirtualUnlock must take 1 MiB out of working set");
        assert!(right, "trimmed pages must fault back with identical bytes");
    }
}
