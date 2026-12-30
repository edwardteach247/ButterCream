//! `xmem.dll`: console memory, served from host memory. The GPU side works
//! from CPU addresses (unified memory), so memory types and bandwidth
//! classes change nothing here; what constrains addresses (alignment,
//! 2 MiB pages, address-bit limits) is honoured.
#![allow(non_snake_case)]
// Title code calls these through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::{Layout, alloc, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use windows_sys::Win32::Foundation::{
    CloseHandle, ERROR_INVALID_ADDRESS, ERROR_NOT_ALL_ASSIGNED, GetLastError, HANDLE,
    INVALID_HANDLE_VALUE, LUID, SetLastError,
};
use windows_sys::Win32::Security::{
    AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_PRIVILEGE_ENABLED,
    TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, GetLargePageMinimum, GetWriteWatch, MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT,
    MEM_DECOMMIT, MEM_EXTENDED_PARAMETER, MEM_LARGE_PAGES, MEM_MAPPED, MEM_PRESERVE_PLACEHOLDER,
    MEM_PRIVATE, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
    MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3,
    MemExtendedParameterAddressRequirements, MemoryRegionInfo, PAGE_NOACCESS, PAGE_READWRITE,
    QueryVirtualMemoryInformation, SEC_COMMIT, SEC_LARGE_PAGES, SEC_RESERVE, UnmapViewOfFile2,
    VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualProtect, VirtualQuery, VirtualQueryEx,
    WIN32_MEMORY_REGION_INFORMATION,
};
use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
use windows_sys::core::BOOL;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;

/// Win32 commit-exhaustion error codes eligible for one lock-free reclaim + retry (`WL-A9`, `66-native-runtime-amd` `c3433d88`).
#[inline]
fn is_commit_oom_win32(code: u32) -> bool {
    matches!(code, 8 | 14 | 1455)
}

/// Whether `LARP_COMMIT_OOM_RETRY` (default ON; `0`/`off`/`false`/`no` disables) allows one
/// lock-free CPU reclaim and retry when a commit call fails with Win32 `8`/`14`/`1455`.
fn commit_oom_retry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_COMMIT_OOM_RETRY")
                .ok()
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

static COMMIT_OOM_RETRIES: AtomicU64 = AtomicU64::new(0);
static COMMIT_OOM_RECOVERED: AtomicU64 = AtomicU64::new(0);
static COMMIT_OOM_FAILED: AtomicU64 = AtomicU64::new(0);

/// `(retries, recovered, failed)` counters for `LARP_COMMIT_OOM_RETRY` in `xmem`.
#[allow(dead_code)]
pub(crate) fn commit_oom_counters() -> (u64, u64, u64) {
    (
        COMMIT_OOM_RETRIES.load(Ordering::Relaxed),
        COMMIT_OOM_RECOVERED.load(Ordering::Relaxed),
        COMMIT_OOM_FAILED.load(Ordering::Relaxed),
    )
}

/// Strictly lock-free CPU-side commit reclaimers invoked before retrying a failed commit (`WL-A9`).
fn reclaim_cpu_commit_lockfree() {
    let _ = super::dstorage::try_release_zlib_cache_on_oom();
    #[cfg(feature = "mimalloc")]
    {
        unsafe extern "C" {
            fn mi_collect(force: bool);
        }
        // SAFETY: mimalloc's `mi_collect` is thread-safe and touches no runtime lock.
        unsafe { mi_collect(true) };
    }
    use windows_sys::Win32::System::Memory::{GetProcessHeap, HeapCompact};
    // SAFETY: compacting the process heap is safe on any thread and holds no runtime lock.
    unsafe {
        let heap = GetProcessHeap();
        if !heap.is_null() {
            let _ = HeapCompact(heap, 0);
        }
    }
}

/// Optional zero-cost callback registered by `apps/larp/src/poolfix.rs` when
/// `LARP_ARENA4_CANARY=1` (and `+disableSharedPools` is absent) to arm the
/// lock-free `PAGE_NOACCESS` VEH canary on the committed Arena 4 span (`NS3-7.3`).
static ARENA4_CANARY_HOOK: OnceLock<fn(usize, usize) -> bool> = OnceLock::new();

pub fn register_arena4_canary_hook(hook: fn(usize, usize) -> bool) {
    let _ = ARENA4_CANARY_HOOK.set(hook);
}

/// Optional zero-cost hooks registered by `apps/larp/src/poolfix.rs` when
/// `LARP_LAZY_ARENA4` is active (default ON, skipped when `+disableSharedPools`
/// is present) to reserve Arena 4 with `MEM_RESERVE` only and demand-commit
/// 64 KiB chunks in the lock-free VEH (`NS3-7.3 WL3-M2`).
static ARENA4_LAZY_PREDICATE: OnceLock<fn(usize, u32, u64, u32) -> bool> = OnceLock::new();
static ARENA4_LAZY_ON_RESERVE: OnceLock<fn(usize, usize, bool, u32, u64, u32)> = OnceLock::new();

pub fn register_arena4_lazy_hooks(
    should_reserve: fn(usize, u32, u64, u32) -> bool,
    on_reserve: fn(usize, usize, bool, u32, u64, u32),
) {
    let _ = ARENA4_LAZY_PREDICATE.set(should_reserve);
    let _ = ARENA4_LAZY_ON_RESERVE.set(on_reserve);
}

/// Records demand-committed chunks from a non-VEH thread (e.g., `poolfix`'s 10 s
/// logger) so the lock-free VEH never acquires `VALLOC_REGIONS`.
pub fn track_deferred_valloc_commit(base: usize, size: usize, gpu_opt: bool) {
    track_valloc_commit(base, size, gpu_opt);
}

#[allow(clippy::too_many_arguments)]
fn is_arena4_lazy_eligible(
    base: usize,
    size: usize,
    asked_kind: u32,
    flags: u64,
    asked_protect: u32,
    on_demand: bool,
    placeholder: bool,
    use_large_pages: bool,
    used_awe: bool,
    predicate: Option<fn(usize, u32, u64, u32) -> bool>,
) -> bool {
    !on_demand
        && !placeholder
        && !use_large_pages
        && !used_awe
        && base == 0
        && asked_kind & MEM_COMMIT != 0
        && predicate.is_some_and(|pred| pred(size, asked_kind, flags, asked_protect))
}

fn commit_with_oom_retry<T>(
    retry_on: bool,
    is_oom: impl Fn(u32) -> bool,
    reclaim: impl FnOnce(),
    mut attempt: impl FnMut() -> Result<T, u32>,
) -> Result<T, u32> {
    match attempt() {
        Ok(v) => Ok(v),
        Err(code) if retry_on && is_oom(code) => {
            COMMIT_OOM_RETRIES.fetch_add(1, Ordering::Relaxed);
            reclaim();
            match attempt() {
                Ok(v) => {
                    COMMIT_OOM_RECOVERED.fetch_add(1, Ordering::Relaxed);
                    Ok(v)
                }
                Err(code2) => {
                    COMMIT_OOM_FAILED.fetch_add(1, Ordering::Relaxed);
                    Err(code2)
                }
            }
        }
        Err(code) => Err(code),
    }
}

/// Standard memory the title has handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

// Lock-free title memory accounting for `XMemGetWorkingSetStatistics` (WP-BC8).
/// `XMEM_GPU_OPTIMAL_BANDWIDTH_REQUIRED` (0x280) / `_PREFERRED` (0x380) flag bit.
const GPU_OPTIMAL_BIT: u64 = 0x200;
/// GDKX 120-byte `XMEM_WORKING_SET_STATISTICS` flag bit (`which & 0x2000_0000 != 0`).
const WORKING_SET_GDKX_FLAG: u32 = 0x2000_0000;
static PHYS_PAGES_TOTAL: AtomicUsize = AtomicUsize::new(0);
static PHYS_PAGES_GPU_OPT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_DEFAULT_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Trusted 32-shard layout registry for live `XMemAllocDefault` blocks keyed by user pointer
/// (`#4929`; sharded after `error_890/mothercore` `0306298`, GPL-3.0-or-later).
static ALLOC_REGISTRY: [LazyLock<Mutex<HashMap<usize, Layout>>>; 32] =
    [const { LazyLock::new(|| Mutex::new(HashMap::new())) }; 32];

fn alloc_registry_for(user: usize) -> &'static Mutex<HashMap<usize, Layout>> {
    // Mix higher bits so page-aligned blocks also spread across shards.
    &ALLOC_REGISTRY[((user >> 6) ^ (user >> 14)) & (ALLOC_REGISTRY.len() - 1)]
}

fn register_block(
    registry: &Mutex<HashMap<usize, Layout>>,
    user: usize,
    layout: Layout,
    reserve: impl FnOnce(&mut HashMap<usize, Layout>) -> Result<(), std::collections::TryReserveError>,
) -> bool {
    let mut registry = registry.lock().unwrap_or_else(|e| e.into_inner());
    if reserve(&mut registry).is_err() {
        return false;
    }
    registry.insert(user, layout);
    true
}
struct VallocRegion {
    size: usize,
    gpu_opt: bool,
    generation: u64,
}

static VALLOC_COMMITTED: AtomicUsize = AtomicUsize::new(0);
static VALLOC_GPU_OPT: AtomicUsize = AtomicUsize::new(0);
static TITLE_USED_PEAK: AtomicUsize = AtomicUsize::new(0);
static VALLOC_NEXT_GEN: AtomicU64 = AtomicU64::new(1);
static VALLOC_REGIONS: LazyLock<Mutex<BTreeMap<usize, VallocRegion>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));
static LAST_SWEEP_MS: AtomicU64 = AtomicU64::new(0);

fn atomic_sub_sat(counter: &AtomicUsize, delta: usize) {
    let _ = counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
        Some(cur.saturating_sub(delta))
    });
}

fn track_valloc_commit(base: usize, size: usize, gpu_opt: bool) {
    let aligned = size.next_multiple_of(4096);
    if aligned == 0 {
        return;
    }
    let generation = VALLOC_NEXT_GEN.fetch_add(1, Ordering::Relaxed);
    let mut regions = VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = regions.insert(base, VallocRegion { size: aligned, gpu_opt, generation }) {
        atomic_sub_sat(&VALLOC_COMMITTED, old.size);
        if old.gpu_opt {
            atomic_sub_sat(&VALLOC_GPU_OPT, old.size);
        }
    }
    VALLOC_COMMITTED.fetch_add(aligned, Ordering::Relaxed);
    if gpu_opt {
        VALLOC_GPU_OPT.fetch_add(aligned, Ordering::Relaxed);
    }
}

fn release_valloc_commit(base: usize, release: impl FnOnce() -> bool) -> bool {
    let mut regions = VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    if !release() {
        return false;
    }
    if let Some(old) = regions.remove(&base) {
        atomic_sub_sat(&VALLOC_COMMITTED, old.size);
        if old.gpu_opt {
            atomic_sub_sat(&VALLOC_GPU_OPT, old.size);
        }
    }
    true
}

#[cfg(test)]
fn untrack_valloc_commit(base: usize) {
    let mut regions = VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = regions.remove(&base) {
        atomic_sub_sat(&VALLOC_COMMITTED, old.size);
        if old.gpu_opt {
            atomic_sub_sat(&VALLOC_GPU_OPT, old.size);
        }
    }
}

fn sweep_valloc_regions(force: bool) {
    // SAFETY: pseudo-handle to our own process.
    let proc = unsafe { GetCurrentProcess() };
    sweep_valloc_regions_with(force, |base| {
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: querying our own process's address space without holding `VALLOC_REGIONS`.
        let got = unsafe {
            VirtualQueryEx(proc, base as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>())
        };
        got != 0 && mbi.State == MEM_COMMIT
    });
}

fn sweep_valloc_regions_with(force: bool, mut is_committed: impl FnMut(usize) -> bool) {
    static START: OnceLock<Instant> = OnceLock::new();
    let now_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    if !force {
        let prev = LAST_SWEEP_MS.load(Ordering::Relaxed);
        if now_ms.saturating_sub(prev) < 100 {
            return;
        }
        if LAST_SWEEP_MS
            .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
    } else {
        LAST_SWEEP_MS.store(now_ms, Ordering::Relaxed);
    }
    let mut candidates: Vec<(usize, u64)> = {
        let regions = VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        if regions.is_empty() {
            return;
        }
        regions.iter().map(|(&base, r)| (base, r.generation)).collect()
    };
    candidates.retain(|&(base, _)| !is_committed(base));
    if candidates.is_empty() {
        return;
    }
    let mut freed_total = 0usize;
    let mut freed_gpu = 0usize;
    {
        let mut regions = VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
        for (base, generation) in candidates {
            // Re-check presence and generation so a concurrently untracked or
            // freed-and-reused region at the same VA is neither double-subtracted nor dropped.
            if regions.get(&base).is_some_and(|r| r.generation == generation)
                && let Some(removed) = regions.remove(&base)
            {
                freed_total = freed_total.saturating_add(removed.size);
                if removed.gpu_opt {
                    freed_gpu = freed_gpu.saturating_add(removed.size);
                }
            }
        }
    }
    if freed_total > 0 {
        atomic_sub_sat(&VALLOC_COMMITTED, freed_total);
    }
    if freed_gpu > 0 {
        atomic_sub_sat(&VALLOC_GPU_OPT, freed_gpu);
    }
}

// Console additions to the host's flags.
/// 2 MiB pages; the host reads this bit as large pages, which need a
/// privilege.
const PAGES_2M: u32 = 0x2000_0000;
const _: () = assert!(PAGES_2M == MEM_LARGE_PAGES);
/// With `PAGES_2M`: 64 KiB pages; the host reads it as AWE memory (`MEM_PHYSICAL`).
const PAGES_64K_BIT: u32 = 0x40_0000;
const MEM_PHYSICAL: u32 = 0x0040_0000;
const _: () = assert!(PAGES_64K_BIT == MEM_PHYSICAL);
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// The host's protection constants and `PAGE_GUARD`. Above them the console
/// adds GPU access bits (0x800-0x40000). Write-combining and uncached are
/// dropped too: our GPU side reads this memory through the CPU.
const HOST_PROTECTION: u32 = 0x1ff;
/// XMem flags of memory both processors reach: all of ours.
const GRAPHICS: u64 = 3;
/// XMem flag bit of 32-bit graphics memory.
const ADDRESS_32BIT: u64 = 4;
/// The host's write watching (not in windows-sys' memory module).
const MEM_WRITE_WATCH: u32 = 0x20_0000;
/// `MEM_RESET` / `MEM_RESET_UNDO` bits (incompatible with `MEM_LARGE_PAGES`).
const MEM_RESET_FLAG: u32 = 0x8_0000;
const MEM_RESET_UNDO_FLAG: u32 = 0x100_0000;
/// With `MEM_RELEASE`: joins placeholders that lie side by side (not in
/// windows-sys' memory module).
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

/// Count of standalone 2 MiB commits refused for small textures (`< 64 KiB`).
static SMALL_TEX_REFUSED: AtomicU64 = AtomicU64::new(0);

/// Returns how many standalone 2 MiB small-texture commits were refused so
/// RAGE falls back to its GPU heap instead of leaking 2 MiB VA per texture.
#[allow(dead_code)]
pub(crate) fn small_tex_refused_count() -> u64 {
    SMALL_TEX_REFUSED.load(Ordering::Relaxed)
}

/// Refuses a standalone 2 MiB page commit for textures smaller than 64 KiB
/// (`flags == 0x283, protect == 0x2004`; `07-oceandrive b2366c6`, GPL-3.0-or-later).
/// Guards retail `1.0.2.1` call sites registered in `larp_titledb` as
/// `SymbolId::XmemSmallTex` and `SymbolId::XmemSmallTexHelper`.
/// Returning null makes the title allocate from its GPU heap and record
/// ownership so release frees it instead of leaking 2 MiB of VA per texture.
#[inline]
fn small_texture_commit(size: usize, kind: u32, flags: u64, protect: u32) -> bool {
    size < (64 << 10)
        && (kind & PAGES_64K) == PAGES_2M
        && (kind & MEM_COMMIT) != 0
        && flags == 0x283
        && protect == 0x2004
}

/// Policy for `LARP_XMEM_LARGE_PAGES=auto|1|0` (default `auto`, strictly fail-closed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LargePagesMode {
    Auto,
    On,
    Off,
}

fn parse_large_pages_mode(raw: Option<&str>) -> Option<LargePagesMode> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => Some(LargePagesMode::Auto),
        Some("1" | "on" | "true" | "yes") => Some(LargePagesMode::On),
        Some("0" | "off" | "false" | "no") => Some(LargePagesMode::Off),
        Some(_) => None,
    }
}

fn large_pages_mode() -> LargePagesMode {
    static MODE: OnceLock<LargePagesMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_XMEM_LARGE_PAGES").ok();
        match parse_large_pages_mode(raw.as_deref()) {
            Some(mode) => mode,
            None => {
                tracing::warn!(
                    value = raw.as_deref().unwrap_or(""),
                    "xmem: unknown LARP_XMEM_LARGE_PAGES value (expected auto|1|0); defaulting to off"
                );
                LargePagesMode::Off
            }
        }
    })
}

/// Attempts to enable `SeLockMemoryPrivilege` on the current process token
/// without altering OS security policy or registry state; returns `Err` when
/// unassigned (e.g. `ERROR_NOT_ALL_ASSIGNED`).
fn enable_lock_memory_privilege() -> Result<(), String> {
    let mut token: HANDLE = std::ptr::null_mut();
    // SAFETY: queries and adjusts only this process's token.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) } == 0 {
        return Err(format!("OpenProcessToken failed: {}", std::io::Error::last_os_error()));
    }
    let name: Vec<u16> = "SeLockMemoryPrivilege".encode_utf16().chain(Some(0)).collect();
    let mut luid = LUID { LowPart: 0, HighPart: 0 };
    // SAFETY: NUL-terminated privilege name.
    let lookup_ok = unsafe { LookupPrivilegeValueW(std::ptr::null(), name.as_ptr(), &mut luid) } != 0;
    if !lookup_ok {
        let err = std::io::Error::last_os_error();
        // SAFETY: valid token handle opened above.
        unsafe { CloseHandle(token) };
        return Err(format!("LookupPrivilegeValueW(SeLockMemoryPrivilege) failed: {err}"));
    }
    let tp = TOKEN_PRIVILEGES {
        PrivilegeCount: 1,
        Privileges: [LUID_AND_ATTRIBUTES {
            Luid: luid,
            Attributes: SE_PRIVILEGE_ENABLED,
        }],
    };
    // SAFETY: valid token handle and matching `TOKEN_PRIVILEGES` buffer.
    let ok = unsafe {
        AdjustTokenPrivileges(
            token,
            0,
            &tp,
            size_of::<TOKEN_PRIVILEGES>() as u32,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    } != 0;
    // SAFETY: reads thread-local Win32 error immediately after `AdjustTokenPrivileges`.
    let last_err = unsafe { GetLastError() };
    // SAFETY: valid token handle opened above.
    unsafe { CloseHandle(token) };
    if !ok || last_err == ERROR_NOT_ALL_ASSIGNED {
        return Err(
            "SeLockMemoryPrivilege not assigned to current Windows user (grant 'Lock pages in memory' in secpol.msc and sign out/in for 2 MiB large pages)".to_owned()
        );
    }
    Ok(())
}

/// SDK-verified `winnt.h` constants for `AllocateUserPhysicalPages2` true 2 MiB
/// hardware PDE/dTLB pages (`Windows Kits/10/Include/10.0.26100.0/um/winnt.h`).
const MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS_TYPE: u64 = 5;
const MEM_EXTENDED_PARAMETER_NONPAGED_LARGE: u64 = 0x0000_0008;

static SE_LOCK_MEMORY_GRANTED: AtomicBool = AtomicBool::new(false);
static SEC_LARGE_PAGES_AVAILABLE: AtomicBool = AtomicBool::new(false);
static LARGE_PAGE_2MB_ALLOCS: AtomicU64 = AtomicU64::new(0);
static LARGE_PAGE_2MB_BYTES: AtomicU64 = AtomicU64::new(0);
static SEC_LARGE_PAGES_OK: AtomicU64 = AtomicU64::new(0);
static SEC_LARGE_PAGES_FALLBACK: AtomicU64 = AtomicU64::new(0);
static AWE_LARGE_2MB_ALLOCS: AtomicU64 = AtomicU64::new(0);
static AWE_LARGE_2MB_BYTES: AtomicU64 = AtomicU64::new(0);

/// Snapshot of true 2 MiB hardware TLB backing counters across contiguous
/// `MEM_LARGE_PAGES` heaps, `SEC_LARGE_PAGES` sections, and AWE chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LargePageStats {
    pub se_lock_memory_granted: bool,
    pub large_page_2mb_allocs: u64,
    pub large_page_2mb_mb: u64,
    pub sec_large_pages_ok: u64,
    pub sec_large_pages_fallback: u64,
    pub awe_large_2mb_allocs: u64,
    pub awe_large_2mb_mb: u64,
}

#[allow(dead_code)]
pub(crate) fn large_page_stats_snapshot() -> LargePageStats {
    LargePageStats {
        se_lock_memory_granted: SE_LOCK_MEMORY_GRANTED.load(Ordering::Acquire),
        large_page_2mb_allocs: LARGE_PAGE_2MB_ALLOCS.load(Ordering::Relaxed),
        large_page_2mb_mb: LARGE_PAGE_2MB_BYTES.load(Ordering::Relaxed) / (MIB as u64),
        sec_large_pages_ok: SEC_LARGE_PAGES_OK.load(Ordering::Relaxed),
        sec_large_pages_fallback: SEC_LARGE_PAGES_FALLBACK.load(Ordering::Relaxed),
        awe_large_2mb_allocs: AWE_LARGE_2MB_ALLOCS.load(Ordering::Relaxed),
        awe_large_2mb_mb: AWE_LARGE_2MB_BYTES.load(Ordering::Relaxed) / (MIB as u64),
    }
}

/// Returns `true` iff a `CreateFileMappingW` request is safe for `SEC_LARGE_PAGES`:
/// whole 2 MiB-aligned contiguous non-placeholder mapping (`NEVER` 64 KiB
/// `XMemMapPhysicalPages` slices or placeholders) with `SEC_COMMIT`.
fn sec_large_pages_eligible(
    size: usize,
    kind: u32,
    is_placeholder: bool,
    is_64k_slice: bool,
) -> bool {
    !is_placeholder
        && !is_64k_slice
        && kind & SEC_COMMIT != 0
        && size >= 2 * MIB
        && size.is_multiple_of(2 * MIB)
}

fn try_create_sec_large_pages_raw(size: usize) -> HANDLE {
    // SAFETY: caller ensures `size` is a non-zero multiple of 2 MiB.
    unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | SEC_COMMIT | SEC_LARGE_PAGES,
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    }
}

/// Creates a pagefile-backed section, opportunistically trying `SEC_LARGE_PAGES`
/// **only** for whole 2 MiB-aligned non-placeholder contiguous mappings (never
/// 64 KiB `XMemMapPhysicalPages` slices), with instant fail-closed fallback to
/// normal 4 KiB pages and `sec_large_pages_ok`/`sec_large_pages_fallback` counters.
fn create_file_mapping_2mb_safe(
    size: usize,
    kind: u32,
    is_placeholder: bool,
    is_64k_slice: bool,
) -> (HANDLE, bool) {
    let eligible = sec_large_pages_eligible(size, kind, is_placeholder, is_64k_slice);
    if eligible
        && large_pages_available()
        && SEC_LARGE_PAGES_AVAILABLE.load(Ordering::Acquire)
    {
        let lp_handle = try_create_sec_large_pages_raw(size);
        if !lp_handle.is_null() {
            let ok = SEC_LARGE_PAGES_OK.fetch_add(1, Ordering::Relaxed) + 1;
            if ok <= 4 || ok.is_power_of_two() {
                tracing::info!(
                    size_mb = size / MIB,
                    sec_large_pages_ok = ok,
                    sec_large_pages_fallback = SEC_LARGE_PAGES_FALLBACK.load(Ordering::Relaxed),
                    "xmem: CreateFileMappingW(SEC_LARGE_PAGES) succeeded for 2 MiB contiguous section"
                );
            }
            return (lp_handle, true);
        }
        let err = std::io::Error::last_os_error();
        let fb = SEC_LARGE_PAGES_FALLBACK.fetch_add(1, Ordering::Relaxed) + 1;
        if fb <= 4 || fb.is_power_of_two() {
            tracing::info!(
                size_mb = size / MIB,
                error = %err,
                sec_large_pages_ok = SEC_LARGE_PAGES_OK.load(Ordering::Relaxed),
                sec_large_pages_fallback = fb,
                "xmem: CreateFileMappingW(SEC_LARGE_PAGES) fell back to normal 4 KiB pages"
            );
        }
    }
    // SAFETY: plain section creation (`SEC_RESERVE` or `SEC_COMMIT`, never `SEC_LARGE_PAGES`).
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | kind,
            (size as u64 >> 32) as u32,
            size as u32,
            std::ptr::null(),
        )
    };
    (handle, false)
}

/// Cached one-time availability probe for `2 MiB MEM_LARGE_PAGES` in `xmem`.
/// Also probes `CreateFileMappingW(..., SEC_LARGE_PAGES, ...)` for diagnostics
/// (physical-page sections remain 64 KiB `SEC_RESERVE` because `XMemMapPhysicalPages`
/// maps arbitrary 64 KiB slices). Strictly fail-closed; logs once.
fn large_pages_available() -> bool {
    let mode = large_pages_mode();
    if mode == LargePagesMode::Off {
        return false;
    }
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        // SAFETY: pure kernel constant query.
        let min_page = unsafe { GetLargePageMinimum() };
        if min_page != 2 * MIB {
            tracing::info!(
                mode = ?mode,
                min_page,
                "xmem: 2 MiB large-page TLB backing unavailable (SeLockMemoryPrivilege=false, GetLargePageMinimum != 2 MiB); falling back cleanly to 64 KiB / 4 KiB path"
            );
            return false;
        }
        if let Err(reason) = enable_lock_memory_privilege() {
            SE_LOCK_MEMORY_GRANTED.store(false, Ordering::Release);
            if mode == LargePagesMode::On {
                tracing::warn!(
                    reason,
                    "xmem: 2 MiB large-page TLB backing unavailable (SeLockMemoryPrivilege=false, mode=On); falling back cleanly to 64 KiB / 4 KiB path"
                );
            } else {
                tracing::info!(
                    reason,
                    "xmem: 2 MiB large-page TLB backing unavailable (SeLockMemoryPrivilege=false, mode=Auto); falling back cleanly to 64 KiB / 4 KiB path"
                );
            }
            return false;
        }
        SE_LOCK_MEMORY_GRANTED.store(true, Ordering::Release);
        // SAFETY: one-time 2 MiB probe allocation immediately released below.
        let probe = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * MIB,
                MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                PAGE_READWRITE,
            )
        };
        if probe.is_null() {
            let error = std::io::Error::last_os_error();
            if mode == LargePagesMode::On {
                tracing::warn!(
                    %error,
                    "xmem: 2 MiB large-page TLB backing unavailable (SeLockMemoryPrivilege=true, VirtualAlloc probe failed); falling back cleanly to 64 KiB / 4 KiB path"
                );
            } else {
                tracing::info!(
                    %error,
                    "xmem: 2 MiB large-page TLB backing unavailable (SeLockMemoryPrivilege=true, VirtualAlloc probe failed); falling back cleanly to 64 KiB / 4 KiB path"
                );
            }
            return false;
        }
        // SAFETY: releases the probe allocation above.
        unsafe { VirtualFree(probe, 0, MEM_RELEASE) };

        // SAFETY: one-time 2 MiB `SEC_LARGE_PAGES` probe section immediately closed below.
        let sec = try_create_sec_large_pages_raw(2 * MIB);
        let sec_ok = !sec.is_null();
        SEC_LARGE_PAGES_AVAILABLE.store(sec_ok, Ordering::Release);
        if sec_ok {
            SEC_LARGE_PAGES_OK.fetch_add(1, Ordering::Relaxed);
            // SAFETY: closes the probe section handle above.
            unsafe { CloseHandle(sec) };
        } else {
            SEC_LARGE_PAGES_FALLBACK.fetch_add(1, Ordering::Relaxed);
        }
        tracing::info!(
            mode = ?mode,
            sec_large_pages = sec_ok,
            sec_large_pages_ok = SEC_LARGE_PAGES_OK.load(Ordering::Relaxed),
            sec_large_pages_fallback = SEC_LARGE_PAGES_FALLBACK.load(Ordering::Relaxed),
            "xmem: 2 MiB large-page TLB backing active (SeLockMemoryPrivilege=true, LARP_XMEM_LARGE_PAGES=0 disables)"
        );
        true
    })
}

/// Returns `true` iff an `XMemVirtualAlloc` request is eligible for a single
/// whole-region `MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES` allocation.
/// Excludes fixed-address commits, 64 KiB placeholder reservations (`PAGES_64K`),
/// placeholder replacements, `wcdemand` on-demand reservations, non-2-MiB-multiple
/// sizes, `MEM_WRITE_WATCH`/`MEM_RESET*`, and non-`PAGE_READWRITE` protections.
fn is_large_page_eligible(
    base: usize,
    size: usize,
    asked_kind: u32,
    asked_protect: u32,
    on_demand: bool,
) -> bool {
    const FORBIDDEN_KIND: u32 = MEM_RESERVE_PLACEHOLDER
        | MEM_REPLACE_PLACEHOLDER
        | MEM_WRITE_WATCH
        | MEM_RESET_FLAG
        | MEM_RESET_UNDO_FLAG
        | PAGES_64K_BIT;
    base == 0
        && !on_demand
        && size >= 2 * MIB
        && size.is_multiple_of(2 * MIB)
        && asked_kind & PAGES_2M != 0
        && asked_kind & (MEM_RESERVE | MEM_COMMIT) == (MEM_RESERVE | MEM_COMMIT)
        && asked_kind & FORBIDDEN_KIND == 0
        && (asked_protect & HOST_PROTECTION) == PAGE_READWRITE
}

/// Extended eligibility used only when the user explicitly opts into
/// `LARP_XMEM_LARGE_PAGES=1`, upgrading contiguous `>= 2 MiB` heaps even when
/// `PAGES_2M` is omitted (`auto` keeps `MEM_WRITE_WATCH` intact for dirty tracking).
fn is_large_page_contiguous_heap_eligible(
    mode: LargePagesMode,
    base: usize,
    size: usize,
    asked_kind: u32,
    asked_protect: u32,
    on_demand: bool,
) -> bool {
    if is_large_page_eligible(base, size, asked_kind, asked_protect, on_demand) {
        return true;
    }
    mode == LargePagesMode::On
        && is_large_page_eligible(base, size, asked_kind | PAGES_2M, asked_protect, on_demand)
}

/// The addresses XMem `flags` allow, first and last: the low 4 GiB for
/// 32-bit memory; else from 4 GiB (kept for 32-bit requests, which the
/// title's big pools would otherwise crowd out) up to 46 down to 40 bits
/// from the field at bit 12, or 40 bits without one: the console keeps
/// title memory there, and its ray-tracing structures must be (
/// the title's BVH builder refuses one above; the title asks for its GPU heap
/// with no field). Decision 0001.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field,
        _ => return (0, u32::MAX as usize),
    };
    (1 << 32, (1 << bits) - 1)
}

/// Counts a commit-limit refusal at one site and reports `(count, say)`, where
/// `say` is `true` only on powers of two (`1, 2, 4, 8, ...`) so a title retry
/// loop at os error 1455 cannot flood the log.
fn commit_limit_hit(counter: &AtomicU64) -> (u64, bool) {
    let count = counter.fetch_add(1, Ordering::Relaxed).saturating_add(1);
    (count, count.is_power_of_two())
}

static VALLOC_COMMIT_LIMIT: AtomicU64 = AtomicU64::new(0);
static PHYS_WHOLE_COMMIT_LIMIT: AtomicU64 = AtomicU64::new(0);
static PHYS_ALLOC_COMMIT_LIMIT: AtomicU64 = AtomicU64::new(0);
static COMMIT_LIMIT_SAID: AtomicBool = AtomicBool::new(false);
static REPORTS_PLACEHOLDERS: AtomicBool = AtomicBool::new(false);

fn query_region(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries our own address space into `info`.
    let known = unsafe {
        VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>())
    } != 0;
    known.then_some(info)
}

pub use larp_gpu::regions::{
    ExistingHeapSubrange, GraphicsHeapTier, classify_graphics_heap_subrange,
    is_open_existing_heap_aligned, query_open_existing_heap_ready,
};

/// Policy for `LARP_XMEM_AWE=auto|1|0` 2 MiB AWE (`AllocateUserPhysicalPages` /
/// `MapUserPhysicalPagesScatter` / `FreeUserPhysicalPages`) arena.
///
/// - `Off` (`0`/`off`/`false`/`no`): zero syscalls; standard 64 KiB section views.
/// - `Auto` (default / `auto`): probes `SeLockMemoryPrivilege` + 2 MiB AWE availability
///   once and logs readiness, then stays off (falling back to 2 MiB `MEM_LARGE_PAGES` /
///   64 KiB `SEC_RESERVE` section views). `XMemAllocatePhysicalPages` cannot know ahead
///   of time whether a reservation will be `MEM_PHYSICAL` or a 64 KiB placeholder, so
///   enabling AWE automatically caused `XMemMapPhysicalPages` to refuse mapping AWE
///   pages into placeholder reservations and crash the v1.0.2.1 game at boot (`0x80000003`, GH #35);
///   additionally Windows `MEM_PHYSICAL` forbids `VirtualProtect` (`larp-gpu::watch`),
///   sub-range `MEM_COMMIT` (`#6901`), and multi-VA PFN aliasing.
/// - `On` (`1`/`on`/`true`/`yes`): opt-in only — activates the real `MEM_RESERVE | MEM_PHYSICAL`
///   2 MiB AWE arena for all non-alias-pool allocations when `SeLockMemoryPrivilege`
///   is granted (falling back cleanly if unavailable or refused).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AweMode {
    Auto,
    On,
    Off,
}

fn parse_awe_mode(raw: Option<&str>) -> Option<AweMode> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "auto") => Some(AweMode::Auto),
        Some("1" | "on" | "true" | "yes") => Some(AweMode::On),
        Some("0" | "off" | "false" | "no") => Some(AweMode::Off),
        Some(_) => None,
    }
}

fn awe_mode() -> AweMode {
    static MODE: OnceLock<AweMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let raw = std::env::var("LARP_XMEM_AWE").ok();
        match parse_awe_mode(raw.as_deref()) {
            Some(mode) => mode,
            None => {
                tracing::warn!(
                    value = raw.as_deref().unwrap_or(""),
                    "xmem: unknown LARP_XMEM_AWE value (expected auto|1|0); defaulting to off"
                );
                AweMode::Off
            }
        }
    })
}

/// 4 KiB OS PFN page size backing Windows AWE calls.
const AWE_4K_PAGE: usize = 4096;
/// 2 MiB AWE allocation chunk size (`32 × 64 KiB` guest pages = `512 × 4 KiB` PFNs).
const AWE_2MB_BYTES: usize = 2 * MIB;
const AWE_PFNS_PER_64K: usize = PAGE / AWE_4K_PAGE;
const AWE_PFNS_PER_2MB: usize = AWE_2MB_BYTES / AWE_4K_PAGE;
const AWE_64K_PER_2MB: usize = AWE_2MB_BYTES / PAGE;
/// Bounded per-syscall batch size (`256 × 64 KiB = 16 MiB = 4096` PFNs) for
/// `MapUserPhysicalPagesScatter` so scratch arrays stay small.
const AWE_SCATTER_BATCH_64K: usize = 256;
/// Sanity cap on a single AWE physical allocation (`1,048,576 × 64 KiB = 64 GiB`).
const MAX_AWE_PAGES_64K: usize = 1 << 20;

const _: () = assert!(AWE_PFNS_PER_64K == 16);
const _: () = assert!(AWE_PFNS_PER_2MB == 512);
const _: () = assert!(AWE_64K_PER_2MB == 32);

/// Validates and computes `(num_2mb_chunks, total_4k_pfns)` for an AWE request
/// of `page_count_64k` 64 KiB pages with checked arithmetic.
fn awe_page_span(page_count_64k: usize) -> Option<(usize, usize)> {
    if page_count_64k == 0 || page_count_64k > MAX_AWE_PAGES_64K {
        return None;
    }
    let total_4k_pfns = page_count_64k.checked_mul(AWE_PFNS_PER_64K)?;
    let num_2mb_chunks = page_count_64k.div_ceil(AWE_64K_PER_2MB);
    Some((num_2mb_chunks, total_4k_pfns))
}

/// Computes `(pfn_start, pfn_end)` slice indices for 64 KiB `page_index` inside
/// an `AweChunk` holding `total_pfns` 4 KiB PFNs.
fn awe_pfn_range(page_index: usize, total_pfns: usize) -> Option<(usize, usize)> {
    let start = page_index.checked_mul(AWE_PFNS_PER_64K)?;
    let end = start.checked_add(AWE_PFNS_PER_64K)?;
    (end <= total_pfns).then_some((start, end))
}

type AllocUserPhysFn = unsafe extern "system" fn(HANDLE, *mut usize, *mut usize) -> BOOL;
type AllocUserPhys2Fn = unsafe extern "system" fn(
    HANDLE,
    *mut usize,
    *mut usize,
    *mut MEM_EXTENDED_PARAMETER,
    u32,
) -> BOOL;
type FreeUserPhysFn = unsafe extern "system" fn(HANDLE, *mut usize, *mut usize) -> BOOL;
type MapUserPhysFn = unsafe extern "system" fn(*mut c_void, usize, *const usize) -> BOOL;
type MapUserPhysScatterFn = unsafe extern "system" fn(*mut *mut c_void, usize, *const usize) -> BOOL;

#[derive(Clone, Copy)]
struct AweApi {
    alloc: AllocUserPhysFn,
    alloc2: Option<AllocUserPhys2Fn>,
    use_nonpaged_large: bool,
    free: FreeUserPhysFn,
    map: MapUserPhysFn,
    map_scatter: MapUserPhysScatterFn,
}

/// Latched if any `MEM_RESERVE | MEM_PHYSICAL` reservation falls back so later
/// `XMemAllocatePhysicalPages` calls do not allocate mismatched AWE chunks.
static AWE_RESERVATION_FAILED: AtomicBool = AtomicBool::new(false);
static AWE_LIVE_CHUNKS: AtomicUsize = AtomicUsize::new(0);
static AWE_PEAK_CHUNKS: AtomicUsize = AtomicUsize::new(0);
static AWE_LIVE_PFNS: AtomicUsize = AtomicUsize::new(0);
static AWE_TOTAL_ALLOCS: AtomicU64 = AtomicU64::new(0);
static AWE_TOTAL_FREES: AtomicU64 = AtomicU64::new(0);
static AWE_TOTAL_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static AWE_MMVADS_COLLAPSED: AtomicU64 = AtomicU64::new(0);

/// Snapshot of 2 MiB AWE arena page-frame accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AweStats {
    pub live_chunks_2mb: usize,
    pub peak_chunks_2mb: usize,
    pub live_pfns_4k: usize,
    pub live_bytes: usize,
    pub total_allocs: u64,
    pub total_frees: u64,
    pub total_fallbacks: u64,
    pub estimated_mmvads_collapsed: u64,
}

#[allow(dead_code)]
pub(crate) fn awe_stats_snapshot() -> AweStats {
    let live_pfns_4k = AWE_LIVE_PFNS.load(Ordering::Acquire);
    AweStats {
        live_chunks_2mb: AWE_LIVE_CHUNKS.load(Ordering::Acquire),
        peak_chunks_2mb: AWE_PEAK_CHUNKS.load(Ordering::Acquire),
        live_pfns_4k,
        live_bytes: live_pfns_4k.saturating_mul(AWE_4K_PAGE),
        total_allocs: AWE_TOTAL_ALLOCS.load(Ordering::Acquire),
        total_frees: AWE_TOTAL_FREES.load(Ordering::Acquire),
        total_fallbacks: AWE_TOTAL_FALLBACKS.load(Ordering::Acquire),
        estimated_mmvads_collapsed: AWE_MMVADS_COLLAPSED.load(Ordering::Acquire),
    }
}

/// Pure eligibility gate for 2 MiB AWE physical section allocations.
/// - `Off` / `Auto`: never allocates AWE pages (avoids placeholder/MEM_PHYSICAL mismatch, GH #35).
/// - `On`: opt-in only — activates non-pool allocations when probe succeeded and no fallback latched.
fn awe_should_back_pages(
    mode: AweMode,
    available: bool,
    failed: bool,
    is_alias_pool: bool,
    pages_64k: usize,
) -> bool {
    if !available || failed || is_alias_pool || pages_64k == 0 || pages_64k > MAX_AWE_PAGES_64K {
        return false;
    }
    matches!(mode, AweMode::On)
}

/// Pure eligibility gate for `MEM_RESERVE | MEM_PHYSICAL` AWE reservations.
fn awe_should_back_reservation(mode: AweMode, available: bool, failed: bool, size: usize) -> bool {
    if !available || failed || size < PAGE || !size.is_multiple_of(PAGE) {
        return false;
    }
    matches!(mode, AweMode::On)
}

/// Computes how many 64 KiB `MMVAD`s are collapsed into 2 MiB AWE chunks for `pages_64k` pages.
fn awe_mmvads_saved(pages_64k: usize) -> usize {
    let chunks_2mb = pages_64k.div_ceil(AWE_64K_PER_2MB);
    pages_64k.saturating_sub(chunks_2mb)
}

fn load_awe_api() -> Result<AweApi, String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

    // SAFETY: `kernel32.dll` is loaded in every Win32 process and exports standard AWE symbols.
    unsafe {
        let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr().cast());
        if k32.is_null() {
            return Err("GetModuleHandleA(kernel32.dll) failed".to_owned());
        }
        let alloc_sym = GetProcAddress(k32, c"AllocateUserPhysicalPages".as_ptr().cast())
            .ok_or_else(|| "AllocateUserPhysicalPages export unavailable".to_owned())?;
        let free_sym = GetProcAddress(k32, c"FreeUserPhysicalPages".as_ptr().cast())
            .ok_or_else(|| "FreeUserPhysicalPages export unavailable".to_owned())?;
        let map_sym = GetProcAddress(k32, c"MapUserPhysicalPages".as_ptr().cast())
            .ok_or_else(|| "MapUserPhysicalPages export unavailable".to_owned())?;
        let map_scatter_sym = GetProcAddress(k32, c"MapUserPhysicalPagesScatter".as_ptr().cast())
            .ok_or_else(|| "MapUserPhysicalPagesScatter export unavailable".to_owned())?;
        // Dynamically resolve `AllocateUserPhysicalPages2` (kernelbase.dll first, then kernel32.dll)
        // for true 2 MiB hardware PDE/dTLB backing via `MEM_EXTENDED_PARAMETER_NONPAGED_LARGE`.
        let kb = GetModuleHandleA(c"kernelbase.dll".as_ptr().cast());
        let alloc2_sym = (!kb.is_null())
            .then(|| GetProcAddress(kb, c"AllocateUserPhysicalPages2".as_ptr().cast()))
            .flatten()
            .or_else(|| GetProcAddress(k32, c"AllocateUserPhysicalPages2".as_ptr().cast()));
        let alloc2 = alloc2_sym.map(|sym| {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, AllocUserPhys2Fn>(sym)
        });
        Ok(AweApi {
            alloc: std::mem::transmute::<unsafe extern "system" fn() -> isize, AllocUserPhysFn>(alloc_sym),
            alloc2,
            use_nonpaged_large: false,
            free: std::mem::transmute::<unsafe extern "system" fn() -> isize, FreeUserPhysFn>(free_sym),
            map: std::mem::transmute::<unsafe extern "system" fn() -> isize, MapUserPhysFn>(map_sym),
            map_scatter: std::mem::transmute::<unsafe extern "system" fn() -> isize, MapUserPhysScatterFn>(map_scatter_sym),
        })
    }
}

fn awe_api() -> Option<AweApi> {
    let mode = awe_mode();
    if mode == AweMode::Off {
        return None;
    }
    static API: OnceLock<Option<AweApi>> = OnceLock::new();
    *API.get_or_init(|| match probe_awe_2mb() {
        Ok(api) => {
            if mode == AweMode::On {
                tracing::info!(
                    "xmem: LARP_XMEM_AWE=1 active (2 MiB AllocateUserPhysicalPages / MapUserPhysicalPagesScatter arena)"
                );
            } else {
                    tracing::info!(
                        "xmem: LARP_XMEM_AWE=auto probe passed (SeLockMemoryPrivilege present); staying on 2 MiB MEM_LARGE_PAGES / 64 KiB SEC_RESERVE to avoid placeholder mismatch (GH #35; LARP_XMEM_AWE=1 opts in)"
                    );
            }
            Some(api)
        }
        Err(reason) => {
            if mode == AweMode::On {
                tracing::warn!(
                    reason,
                    "xmem: LARP_XMEM_AWE=1 unavailable; falling back cleanly to 2 MiB MEM_LARGE_PAGES / 64 KiB section views"
                );
            } else {
                tracing::info!(
                    reason,
                    "xmem: AWE 2 MiB unavailable; falling back cleanly to 2 MiB MEM_LARGE_PAGES / 64 KiB section views"
                );
            }
            None
        }
    })
}

/// Returns `true` when `SeLockMemoryPrivilege` and a 2 MiB AWE probe succeed
/// (`LARP_XMEM_AWE != 0`). Zero cost when `LARP_XMEM_AWE=0`.
pub(crate) fn awe_available() -> bool {
    awe_api().is_some()
}

/// Returns `true` iff a non-alias-pool `XMemAllocatePhysicalPages` call of `n`
/// 64 KiB pages should allocate from the 2 MiB AWE arena.
fn awe_arena_active_for_pages(n: usize) -> bool {
    let mode = awe_mode();
    if mode == AweMode::Off || AWE_RESERVATION_FAILED.load(Ordering::Acquire) {
        return false;
    }
    awe_should_back_pages(mode, awe_available(), false, false, n)
}

/// Returns `true` iff a placeholder reservation of `size` bytes should use
/// `MEM_RESERVE | MEM_PHYSICAL` so `MapUserPhysicalPagesScatter` can map AWE pages.
fn awe_arena_active_for_reservation(size: usize) -> bool {
    let mode = awe_mode();
    if mode == AweMode::Off || AWE_RESERVATION_FAILED.load(Ordering::Acquire) {
        return false;
    }
    awe_should_back_reservation(mode, awe_available(), false, size)
}

/// Returns `true` iff any AWE scatter-map reservation could be live in this process.
fn awe_arena_active() -> bool {
    awe_mode() != AweMode::Off
        && !AWE_RESERVATION_FAILED.load(Ordering::Acquire)
        && awe_available()
}

fn make_nonpaged_large_param() -> MEM_EXTENDED_PARAMETER {
    let mut param = MEM_EXTENDED_PARAMETER::default();
    param.Anonymous1._bitfield = MEM_EXTENDED_PARAMETER_ATTRIBUTE_FLAGS_TYPE;
    param.Anonymous2.ULong64 = MEM_EXTENDED_PARAMETER_NONPAGED_LARGE;
    param
}

fn probe_awe_2mb() -> Result<AweApi, String> {
    enable_lock_memory_privilege()?;
    SE_LOCK_MEMORY_GRANTED.store(true, Ordering::Release);
    let mut api = load_awe_api()?;

    let mut pfns = vec![0usize; AWE_PFNS_PER_2MB];
    let mut count = AWE_PFNS_PER_2MB;
    // SAFETY: `GetCurrentProcess()` pseudo-handle and live `pfns` slice of length `count`.
    let proc = unsafe { GetCurrentProcess() };
    let mut ok = 0;
    if let Some(alloc2) = api.alloc2 {
        let mut param = make_nonpaged_large_param();
        // SAFETY: SDK-verified `AllocateUserPhysicalPages2` signature + `MEM_EXTENDED_PARAMETER_NONPAGED_LARGE`.
        ok = unsafe { alloc2(proc, &mut count, pfns.as_mut_ptr(), &mut param, 1) };
        if ok != 0 && count == AWE_PFNS_PER_2MB {
            api.use_nonpaged_large = true;
            tracing::info!(
                "xmem: AllocateUserPhysicalPages2(MEM_EXTENDED_PARAMETER_NONPAGED_LARGE) 2 MiB hardware TLB backing active"
            );
        } else {
            if ok != 0 && count > 0 {
                let mut free_count = count;
                unsafe { (api.free)(proc, &mut free_count, pfns.as_mut_ptr()) };
            }
            count = AWE_PFNS_PER_2MB;
            ok = 0;
        }
    }
    if ok == 0 {
        // SAFETY: fallback to classic `AllocateUserPhysicalPages` (4 KiB PFNs).
        ok = unsafe { (api.alloc)(proc, &mut count, pfns.as_mut_ptr()) };
    }
    if ok == 0 {
        return Err(format!(
            "AllocateUserPhysicalPages(2 MiB) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    let got = count;
    // Verify a 2 MiB `MEM_RESERVE | MEM_PHYSICAL` window can map and unmap before accepting AWE.
    let window_ok = if got == AWE_PFNS_PER_2MB {
        // SAFETY: one-time 2 MiB AWE probe window released immediately below.
        let win = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                AWE_2MB_BYTES,
                MEM_RESERVE | MEM_PHYSICAL,
                PAGE_READWRITE,
            )
        };
        if win.is_null() {
            let err = std::io::Error::last_os_error();
            let mut free_count = got;
            // SAFETY: releases the probed PFN array back to the OS on failure.
            let _ = unsafe { (api.free)(proc, &mut free_count, pfns.as_mut_ptr()) };
            return Err(format!("VirtualAlloc(MEM_PHYSICAL, 2 MiB) failed: {err}"));
        }
        // SAFETY: `win` is a fresh 2 MiB `MEM_PHYSICAL` reservation and `pfns` holds 512 valid PFNs.
        let mapped = unsafe { (api.map)(win, AWE_PFNS_PER_2MB, pfns.as_ptr()) } != 0;
        let map_err = (!mapped).then(std::io::Error::last_os_error);
        if mapped {
            let _ = unsafe { (api.map)(win, AWE_PFNS_PER_2MB, std::ptr::null()) };
        }
        unsafe { VirtualFree(win, 0, MEM_RELEASE) };
        if let Some(err) = map_err {
            let mut free_count = got;
            let _ = unsafe { (api.free)(proc, &mut free_count, pfns.as_mut_ptr()) };
            return Err(format!("MapUserPhysicalPages(2 MiB) failed: {err}"));
        }
        true
    } else {
        false
    };
    // SAFETY: immediately release the probed PFN array back to the OS.
    if got > 0 {
        let mut free_count = got;
        let _ = unsafe { (api.free)(proc, &mut free_count, pfns.as_mut_ptr()) };
    }
    if !window_ok {
        return Err(format!(
            "AllocateUserPhysicalPages returned {got} of {AWE_PFNS_PER_2MB} pages (< 2 MiB)"
        ));
    }
    Ok(api)
}

/// Owned 2 MiB-capped chunk of locked 4 KiB PFNs from `AllocateUserPhysicalPages`.
/// Windows forbids mapping the same PFN at two VAs simultaneously, so `mapped_va`
/// tracks per-64-KiB-page ownership atomically. PFNs are returned via
/// `FreeUserPhysicalPages` automatically on `Drop` (outside `PAGES.lock()`).
struct AweChunk {
    pfns: Box<[usize]>,
    mapped_va: Box<[AtomicUsize]>,
    free_fn: FreeUserPhysFn,
    pages_64k: usize,
}

// SAFETY: PFN arrays are process-wide physical frame numbers safe to share across threads;
// mapping ownership is synchronized via per-page atomics and `ReservationVa`.
unsafe impl Send for AweChunk {}
unsafe impl Sync for AweChunk {}

impl AweChunk {
    fn allocate(api: AweApi, pages_64k: usize) -> Result<Self, String> {
        let (_, pfn_count) = awe_page_span(pages_64k)
            .ok_or_else(|| format!("invalid AWE chunk size: {pages_64k} 64 KiB pages"))?;
        if pages_64k > AWE_64K_PER_2MB {
            return Err(format!("AWE chunk {pages_64k} exceeds 2 MiB ({AWE_64K_PER_2MB} pages)"));
        }
        let mut pfns = vec![0usize; pfn_count];
        let mut got = pfn_count;
        // SAFETY: `GetCurrentProcess()` pseudo-handle and live `pfns` slice of length `got`.
        let proc = unsafe { GetCurrentProcess() };
        let mut used_nonpaged_large = false;
        let mut ok = 0;
        if api.use_nonpaged_large
            && pages_64k == AWE_64K_PER_2MB
            && let Some(alloc2) = api.alloc2
        {
            let mut param = make_nonpaged_large_param();
            // SAFETY: exact SDK-verified `AllocateUserPhysicalPages2` + `NONPAGED_LARGE`.
            ok = unsafe { alloc2(proc, &mut got, pfns.as_mut_ptr(), &mut param, 1) };
            if ok != 0 && got == pfn_count {
                used_nonpaged_large = true;
            } else {
                if ok != 0 && got > 0 {
                    let mut free_count = got;
                    unsafe { (api.free)(proc, &mut free_count, pfns.as_mut_ptr()) };
                }
                got = pfn_count;
                ok = 0;
            }
        }
        if ok == 0 {
            ok = unsafe { (api.alloc)(proc, &mut got, pfns.as_mut_ptr()) };
        }
        if ok == 0 {
            return Err(format!(
                "AllocateUserPhysicalPages({} KiB) failed: {}",
                pages_64k * (PAGE / 1024),
                std::io::Error::last_os_error()
            ));
        }
        if used_nonpaged_large {
            AWE_LARGE_2MB_ALLOCS.fetch_add(1, Ordering::Relaxed);
            AWE_LARGE_2MB_BYTES.fetch_add(AWE_2MB_BYTES as u64, Ordering::Relaxed);
            LARGE_PAGE_2MB_ALLOCS.fetch_add(1, Ordering::Relaxed);
            LARGE_PAGE_2MB_BYTES.fetch_add(AWE_2MB_BYTES as u64, Ordering::Relaxed);
        }
        if got < pfn_count {
            if got > 0 {
                let mut free_count = got;
                // SAFETY: release partial allocation immediately so no locked RAM leaks.
                let _ = unsafe { (api.free)(proc, &mut free_count, pfns.as_mut_ptr()) };
            }
            return Err(format!(
                "AllocateUserPhysicalPages returned {got} of {pfn_count} 4 KiB PFNs"
            ));
        }
        let mapped_va = (0..pages_64k).map(|_| AtomicUsize::new(0)).collect();
        let live = AWE_LIVE_CHUNKS.fetch_add(1, Ordering::Relaxed) + 1;
        AWE_PEAK_CHUNKS.fetch_max(live, Ordering::Relaxed);
        AWE_LIVE_PFNS.fetch_add(pfn_count, Ordering::Relaxed);
        Ok(Self {
            pfns: pfns.into_boxed_slice(),
            mapped_va,
            free_fn: api.free,
            pages_64k,
        })
    }

    #[cfg(test)]
    fn from_fake_pfns_with_free(
        pfns: Vec<usize>,
        pages_64k: usize,
        free_fn: FreeUserPhysFn,
    ) -> Self {
        let mapped_va = (0..pages_64k).map(|_| AtomicUsize::new(0)).collect();
        let live = AWE_LIVE_CHUNKS.fetch_add(1, Ordering::Relaxed) + 1;
        AWE_PEAK_CHUNKS.fetch_max(live, Ordering::Relaxed);
        AWE_LIVE_PFNS.fetch_add(pfns.len(), Ordering::Relaxed);
        Self {
            pfns: pfns.into_boxed_slice(),
            mapped_va,
            free_fn,
            pages_64k,
        }
    }

    #[cfg(test)]
    fn from_fake_pfns(pfns: Vec<usize>, pages_64k: usize) -> Self {
        unsafe extern "system" fn noop_free(_: HANDLE, _: *mut usize, _: *mut usize) -> BOOL {
            1
        }
        Self::from_fake_pfns_with_free(pfns, pages_64k, noop_free)
    }

    fn pfns_for_page(&self, page_index: usize) -> Option<&[usize]> {
        let (start, end) = awe_pfn_range(page_index, self.pfns.len())?;
        Some(&self.pfns[start..end])
    }

    fn mapped_owner(&self, page_index: usize) -> Option<usize> {
        self.mapped_va.get(page_index).map(|slot| slot.load(Ordering::Acquire))
    }

    /// Atomically claims `page_index` for `target_va`. Allows re-claiming the
    /// same VA (`Ok(())`) and rejects double-mapping at a different VA (`Err(owner)`).
    fn try_claim_page(&self, page_index: usize, target_va: usize) -> Result<(), usize> {
        let Some(slot) = self.mapped_va.get(page_index) else {
            return Err(usize::MAX);
        };
        match slot.compare_exchange(0, target_va, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => Ok(()),
            Err(existing) if existing == target_va => Ok(()),
            Err(existing) => Err(existing),
        }
    }

    fn release_page(&self, page_index: usize, owner_va: usize) {
        if let Some(slot) = self.mapped_va.get(page_index) {
            let _ = slot.compare_exchange(owner_va, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

impl Drop for AweChunk {
    fn drop(&mut self) {
        let mut count = self.pfns.len();
        if count == 0 {
            return;
        }
        let expected = count;
        // SAFETY: `Arc<AweChunk>` dropped only after `PAGES` and all `va.awe_views`
        // have dropped their references; returns PFNs to the OS cleanly.
        let ok = unsafe { (self.free_fn)(GetCurrentProcess(), &mut count, self.pfns.as_mut_ptr()) };
        if ok == 0 || count != expected {
            tracing::warn!(
                expected,
                freed = count,
                error = %std::io::Error::last_os_error(),
                "xmem: FreeUserPhysicalPages did not release all PFNs"
            );
        }
        atomic_sub_sat(&AWE_LIVE_CHUNKS, 1);
        atomic_sub_sat(&AWE_LIVE_PFNS, expected);
        AWE_TOTAL_FREES.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Clone)]
struct AweSlice {
    chunk: Arc<AweChunk>,
    page_index: usize,
}

impl AweSlice {
    fn synthetic_section_id(&self) -> usize {
        Arc::as_ptr(&self.chunk) as usize
    }
}

/// Returns `true` iff `addr` falls inside a tracked `XMemVirtualAlloc` placeholder reservation.
pub(crate) fn owns_address(addr: usize) -> bool {
    pages_table().reservation_entry(addr).is_some()
}

/// Synchronizes placeholder/private-commit bookkeeping when title code calls `VirtualFree`.
pub(crate) fn on_title_virtual_free(
    address: *mut c_void,
    size: usize,
    kind: u32,
    free: impl FnOnce() -> BOOL,
) -> BOOL {
    if address.is_null() {
        return free();
    }
    let base = address as usize;
    let lookup = {
        let tbl = pages_table();
        tbl.reservation_entry(base)
    };
    let Some((_, _, res_va)) = lookup else {
        return free();
    };
    let region = allocation_region(base);
    let mut va = lock_va(&res_va);
    let freed = free();
    if freed != 0
        && let Some(region) = region
    {
        if va.awe_window {
            if kind & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS) == 0 {
                let rlen = region.RegionSize;
                let dropped = release_awe_views_in_range(&mut va, base, base.saturating_add(rlen));
                drop(va);
                drop(dropped);
                pages_table().forget_reservation_only(base, rlen);
                larp_gpu::regions::unreserved(base, rlen);
            }
        } else if kind & MEM_PRESERVE_PLACEHOLDER != 0 {
            va.private_commits.remove(&base);
            va.placeholders.split(base, size);
        } else if kind & MEM_COALESCE_PLACEHOLDERS != 0 {
            va.placeholders.one(base, size);
        } else {
            let rlen = region.RegionSize;
            va.placeholders.forget(base, rlen);
            forget_allocations(&mut va.private_commits, base, base.saturating_add(rlen));
            drop(va);
            pages_table().forget_reservation_only(base, rlen);
            larp_gpu::regions::unreserved(base, rlen);
        }
    }
    freed
}

pub extern "system" fn XMemVirtualAlloc(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
) -> *mut c_void {
    virtual_alloc_with(base, size, kind, flags, protect, commit_private)
}

fn virtual_alloc_with(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    commit_span: impl FnMut(&Range<usize>, u32, u32) -> Result<(), u32>,
) -> *mut c_void {
    virtual_alloc_aligned(base, size, kind, flags, protect, 0, commit_span)
}

fn virtual_alloc_aligned(
    base: *mut c_void,
    size: usize,
    kind: u32,
    flags: u64,
    protect: u32,
    mut alignment: usize,
    commit_span: impl FnMut(&Range<usize>, u32, u32) -> Result<(), u32>,
) -> *mut c_void {
    if base.is_null() && small_texture_commit(size, kind, flags, protect) {
        let n = SMALL_TEX_REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
            let site_rva = db
                .get(larp_loader::larp_titledb::SymbolId::XmemSmallTex)
                .map_or(0, |e| e.rva);
            let helper_rva = db
                .get(larp_loader::larp_titledb::SymbolId::XmemSmallTexHelper)
                .map_or(0, |e| e.rva);
            tracing::info!(
                small_tex_refused = n,
                size,
                site_rva = format_args!("{site_rva:#x}"),
                helper_rva = format_args!("{helper_rva:#x}"),
                "xmem: refused standalone 2 MiB commit for small texture; title falls back to GPU heap"
            );
        }
        return std::ptr::null_mut();
    }
    let (asked_kind, asked_protect) = (kind, protect);
    let (lowest, highest) = address_range(flags);
    if kind & (PAGES_2M | PAGES_64K_BIT) == PAGES_2M {
        alignment = alignment.max(2 * MIB);
    }
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut c_void,
        HighestEndingAddress: highest as *mut c_void,
        Alignment: alignment,
    };
    let mut protect = match protect & HOST_PROTECTION {
        0 => PAGE_NOACCESS,
        p => p,
    };
    // A reservation of 64 KiB pages takes physical pages later
    // (`XMemMapPhysicalPages`); on the host only a placeholder can.
    // A later commit replaces only the placeholders between physical views (`#6901`).
    let placeholder = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    if placeholder {
        if kind & MEM_REPLACE_PLACEHOLDER != 0 {
            // Part of a placeholder the title split: it stays one.
            larp_gpu::regions::reserved(base as usize, size, asked_kind, flags, asked_protect, true);
            return base;
        }
        protect = PAGE_NOACCESS;
    }
    // The write-combined heap is committed as the title allocates from it
    // (`larp_gpu::wcdemand`), where its allocator's entries are hooked.
    let on_demand = base.is_null() && larp_gpu::wcdemand::on_demand(asked_kind, flags, asked_protect);
    // Keep `PAGES_2M` (`MEM_LARGE_PAGES`) only when the privilege + probe passed
    // and the call is an unsplit 2 MiB-multiple, non-placeholder, non-on-demand
    // `MEM_RESERVE | MEM_COMMIT` `PAGE_READWRITE` allocation (`V4-E2`).
    let use_large_pages = !placeholder
        && is_large_page_contiguous_heap_eligible(
            large_pages_mode(),
            base as usize,
            size,
            asked_kind,
            asked_protect,
            on_demand,
        )
        && large_pages_available();
    let mut used_large_pages = use_large_pages;
    let mut kind = if use_large_pages {
        (kind & !PAGES_64K_BIT) | MEM_LARGE_PAGES
    } else {
        kind & !(PAGES_2M | PAGES_64K_BIT)
    };
    // 2 MiB AWE (`LARP_XMEM_AWE=1`, or `auto` on `>= 2 MiB` aligned reservations
    // when `SeLockMemoryPrivilege` is granted): reserve `MEM_RESERVE | MEM_PHYSICAL`
    // (`PAGE_READWRITE`) instead of placeholders so `MapUserPhysicalPagesScatter`
    // collapses ~98k 64 KiB `MMVAD`s into `< 1k` `MMVAD`s.
    let use_awe = placeholder
        && base.is_null()
        && kind & MEM_REPLACE_PLACEHOLDER == 0
        && awe_arena_active_for_reservation(size);
    let mut used_awe = use_awe;
    let lazy_arena4 = is_arena4_lazy_eligible(
        base as usize,
        size,
        asked_kind,
        flags,
        asked_protect,
        on_demand,
        placeholder,
        use_large_pages,
        used_awe,
        ARENA4_LAZY_PREDICATE.get().copied(),
    );
    if on_demand || lazy_arena4 {
        kind &= !MEM_COMMIT;
    }
    if used_awe {
        kind = (kind & !(MEM_RESERVE_PLACEHOLDER | MEM_WRITE_WATCH)) | MEM_RESERVE | MEM_PHYSICAL;
        protect = PAGE_READWRITE;
    } else if placeholder {
        kind |= MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
    }
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // Address requirements apply to reservations at an address of our choice.
    let constrained = base.is_null();
    if constrained {
        kind |= MEM_RESERVE;
        // Windows rejects `MEM_WRITE_WATCH` when combined with `MEM_LARGE_PAGES`,
        // placeholders, or `MEM_PHYSICAL`.
        if kind & (MEM_RESERVE_PLACEHOLDER | MEM_LARGE_PAGES | MEM_PHYSICAL) == 0 {
            kind |= MEM_WRITE_WATCH;
        }
    }
    let alloc = |alloc_kind: u32, alloc_protect: u32, parameter: &mut MEM_EXTENDED_PARAMETER| unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            base,
            size,
            alloc_kind,
            alloc_protect,
            if constrained {
                parameter
            } else {
                std::ptr::null_mut()
            },
            constrained.into(),
        );
        if at.is_null() {
            Err(GetLastError())
        } else {
            Ok(at)
        }
    };
    let mut placeholder_commit = false;
    let result = if !constrained
        && kind == MEM_COMMIT
        && let Some(done) = commit_placeholders_with(base as usize, size, protect, commit_span)
    {
        placeholder_commit = true;
        done.map(|()| base)
    } else {
        let low_hit = if constrained
            && !used_awe
            && flags & ADDRESS_32BIT != 0
            && kind & MEM_RESERVE_PLACEHOLDER != 0
            && kind & MEM_COMMIT == 0
        {
            take_low_window(size, requirements.Alignment)
        } else {
            std::ptr::null_mut()
        };
        if !low_hit.is_null() {
            Ok(low_hit)
        } else {
            let first = alloc(kind, protect, &mut parameter);
            let first = if let Err(awe_err) = first
                && used_awe
            {
                // Latch fallback so subsequent `XMemAllocatePhysicalPages` calls do
                // not mix AWE PFNs into placeholder reservations.
                AWE_RESERVATION_FAILED.store(true, Ordering::Release);
                AWE_TOTAL_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                used_awe = false;
                kind = (kind & !MEM_PHYSICAL) | MEM_RESERVE | MEM_RESERVE_PLACEHOLDER;
                protect = PAGE_NOACCESS;
                let fallback = alloc(kind, protect, &mut parameter);
                tracing::warn!(
                    size_mb = size / MIB,
                    flags = format_args!("{flags:#x}"),
                    error = %std::io::Error::from_raw_os_error(awe_err as i32),
                    fallback_ok = fallback.is_ok(),
                    "xmem: MEM_PHYSICAL AWE reservation failed; latched fallback to 64 KiB placeholder reservation"
                );
                fallback
            } else {
                first
            };
            let first = if let Err(lp_err) = first
                && used_large_pages
            {
                // Strictly fail-closed fallback (e.g. physical fragmentation or
                // address-range constraint rejecting `MEM_LARGE_PAGES`).
                kind = (kind & !MEM_LARGE_PAGES) | MEM_WRITE_WATCH;
                used_large_pages = false;
                let fallback = alloc(kind, protect, &mut parameter);
                static LP_FALLBACK_COUNT: AtomicU64 = AtomicU64::new(0);
                let n = LP_FALLBACK_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 8 || n.is_power_of_two() {
                    tracing::info!(
                        size_mb = size / MIB,
                        flags = format_args!("{flags:#x}"),
                        error = %std::io::Error::from_raw_os_error(lp_err as i32),
                        fallback_ok = fallback.is_ok(),
                        "xmem: MEM_LARGE_PAGES allocation failed; retried on standard 4 KiB path"
                    );
                }
                fallback
            } else {
                first
            };
            if first.is_err() && constrained && highest <= LOW_END && low_room::give_up() {
                let retry = alloc(kind, protect, &mut parameter);
                low_room::hold();
                retry
            } else {
                first
            }
        }
    };
    let (at, code) = match result {
        Ok(at) => (at, 0),
        Err(code) => (std::ptr::null_mut(), code),
    };
    if at.is_null() {
        let error = std::io::Error::from_raw_os_error(code as i32);
        if larp_core::commit::is_commitment_limit(&error) {
            let (refused, say) = commit_limit_hit(&VALLOC_COMMIT_LIMIT);
            if refused == 1 {
                larp_loader::log_crash(&larp_core::commit::format_limit_message(
                    "XMemVirtualAlloc",
                    size,
                    &error,
                    larp_core::commit::system_commit_mib(),
                ));
            }
            if say {
                tracing::warn!(
                    base = format_args!("{base:p}"),
                    size,
                    size_mb = size / MIB,
                    asked_kind = format_args!("{asked_kind:#x}"),
                    kind = format_args!("{kind:#x}"),
                    flags = format_args!("{flags:#x}"),
                    lowest = format_args!("{lowest:#x}"),
                    highest = format_args!("{highest:#x}"),
                    %error,
                    refused,
                    "XMemVirtualAlloc: refused at the commit limit (said at each power of two)"
                );
            }
        } else {
            tracing::warn!(
                base = format_args!("{base:p}"),
                size,
                size_mb = size / MIB,
                asked_kind = format_args!("{asked_kind:#x}"),
                kind = format_args!("{kind:#x}"),
                flags = format_args!("{flags:#x}"),
                lowest = format_args!("{lowest:#x}"),
                highest = format_args!("{highest:#x}"),
                %error,
                "XMemVirtualAlloc: failed"
            );
        }
        // SAFETY: diagnostics may have overwritten the calling thread's error.
        unsafe { SetLastError(code) };
        return at;
    }
    if used_large_pages {
        let n = LARGE_PAGE_2MB_ALLOCS.fetch_add(1, Ordering::Relaxed) + 1;
        LARGE_PAGE_2MB_BYTES.fetch_add(size as u64, Ordering::Relaxed);
        if n <= 8 || n.is_power_of_two() {
            let stats = large_page_stats_snapshot();
            tracing::info!(
                at = format_args!("{at:p}"),
                size_mb = size / MIB,
                flags = format_args!("{flags:#x}"),
                protect = format_args!("{asked_protect:#x}"),
                large_page_2mb_allocs = stats.large_page_2mb_allocs,
                large_page_2mb_mb = stats.large_page_2mb_mb,
                "xmem: committed 2 MiB MEM_LARGE_PAGES region (MEM_WRITE_WATCH omitted)"
            );
        }
    }
    if base.is_null() {
        tracing::debug!(
            size,
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            at = format_args!("{at:p}"),
            "XMemVirtualAlloc: placed by the host"
        );
    }
    // Remappable views need safecopy's mapping guard, even in a coherent
    // reservation. Only a heap committed at reservation may bypass it.
    if !placeholder_commit
        && !constrained
        && kind & (MEM_COMMIT | MEM_RESERVE) == MEM_COMMIT
        && (!(base as usize).is_multiple_of(PAGE) || !size.is_multiple_of(PAGE))
    {
        placeholder_commit = pages_table().reservation_entry(at as usize).is_some();
    }
    let regions_kind = if placeholder_commit { asked_kind & !MEM_COMMIT } else { asked_kind };
    larp_gpu::regions::reserved(at as usize, size, regions_kind, flags, asked_protect, !base.is_null());
    super::heapkeep::reserved(at as usize, size, asked_kind, flags, asked_protect);
    if on_demand {
        larp_gpu::wcdemand::reserved(at as usize, size, protect);
    } else if lazy_arena4 {
        tracing::info!(
            at = format_args!("{at:p}"),
            size,
            size_mib = size >> 20,
            asked_kind = format_args!("{asked_kind:#x}"),
            kind = format_args!("{kind:#x}"),
            flags = format_args!("{flags:#x}"),
            protect = format_args!("{asked_protect:#x}"),
            "xmem: arena4_lazy reserved without eager MEM_COMMIT"
        );
        if let Some(on_reserve) = ARENA4_LAZY_ON_RESERVE.get() {
            on_reserve(
                at as usize,
                size,
                flags & GPU_OPTIMAL_BIT != 0,
                asked_kind,
                flags,
                asked_protect,
            );
        }
    } else if kind & MEM_COMMIT != 0 {
        track_valloc_commit(at as usize, size, flags & GPU_OPTIMAL_BIT != 0);
        if !placeholder_commit
            && let Some(hook) = ARENA4_CANARY_HOOK.get()
        {
            let _ = hook(at as usize, size);
        }
    }
    // Keep BC Wave 1.1 per-reservation `ReservationVa` + 64 KiB leaf placeholders intact,
    // while invalidating any stale reservation/placeholder/private-commit entries on reuse.
    if kind & MEM_RESERVE != 0 {
        let start = at as usize;
        forget_range_across_reservations(start, size);
        if used_awe {
            let res_va = Arc::new(Mutex::new(ReservationVa::seeded_awe(start, size)));
            pages_table().register_reservation(start, size, res_va);
        } else if kind & MEM_RESERVE_PLACEHOLDER != 0 {
            if !REPORTS_PLACEHOLDERS.load(Ordering::Relaxed)
                && allocation_region(start).as_ref().is_some_and(is_placeholder)
            {
                REPORTS_PLACEHOLDERS.store(true, Ordering::Release);
            }
            let res_va = if split_lock_enabled() {
                let va = if flags & ADDRESS_32BIT != 0 {
                    tracing::info!(
                        base = format_args!("{start:#x}"),
                        size_mb = size / MIB,
                        view_most_mb = (SECTION_CHUNK_PAGES * PAGE) / MIB,
                        "xmem: ADDRESS_32BIT placeholder reservation using coalesced views (leaf_only=false) for L0"
                    );
                    ReservationVa::seeded_low_window(start, size)
                } else {
                    ReservationVa::seeded(start, size)
                };
                Arc::new(Mutex::new(va))
            } else {
                let va = Arc::clone(&FALLBACK_VA);
                lock_va(&va).placeholders.one(start, size);
                va
            };
            pages_table().register_reservation(start, size, res_va);
        }
    }
    at
}

/// `MEMORY_BASIC_INFORMATION` (the console's first 0x30 bytes are the
/// same), then the XMem flags and tag.
#[repr(C)]
pub struct BasicInformation {
    host: MEMORY_BASIC_INFORMATION,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

// shortcut: every committed page reports graphics memory and no tag, since
// all of it is GPU-reachable here (the title's BVH builder, the
// only caller, wants graphics memory); remember the flags of
// `XMemVirtualAlloc` regions if a title tells CPU-only memory apart.
pub extern "system" fn XMemVirtualQuery(
    process: HANDLE,
    address: *const c_void,
    out: *mut BasicInformation,
) -> BOOL {
    let size = size_of::<MEMORY_BASIC_INFORMATION>();
    // SAFETY: the title passes room for the whole structure; the host
    // fails on a null one.
    unsafe {
        if VirtualQueryEx(process, address, out.cast(), size) == 0 {
            return 0;
        }
        let info = &mut *out;
        info.flags = if info.host.State == MEM_COMMIT {
            GRAPHICS
        } else {
            0
        };
        info.tag_code = 0;
        info.tag = [0; 4];
    }
    1
}

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24, 4 bytes and up
// from 2), then the memory type, then bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header: the block's size and alignment, just below the
/// pointer handed out.
const HEADER: usize = 2 * size_of::<usize>();

fn layout(size: usize, attributes: u64) -> Option<Layout> {
    // An alignment of at least 16 leaves room for the header.
    let align = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
    Layout::from_size_align(size.checked_add(align)?, align).ok()
}

type AllocRoutine = extern "system" fn(usize, u64) -> *mut c_void;
type FreeRoutine = extern "system" fn(*mut c_void, u64);

/// The allocation and free routines the title's exe exports as
/// `__XMemAllocationHooks__` (the title does): `XMemAlloc` and
/// `XMemFree` call them, for the title's own calls and its middleware's;
/// the `…Default` exports do not.
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        // Looked up once the title is mapped, which is before it runs.
        None => match crate::runtime::main_image() {
            Some(base) => *AT.get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
                let sym = c"__XMemAllocationHooks__".as_ptr().cast::<u8>();
                // Resolve directly from the mapped PE export directory first so
                // manually mapped `2 MiB MEM_LARGE_PAGES` images (`V3-2.4`) work
                // identically to `LoadLibraryExW` images.
                let at = unsafe { crate::runtime::resolve_image_export(base, sym) }
                    .or_else(|| {
                        // SAFETY: a mapped image and a NUL-terminated name.
                        unsafe { GetProcAddress(base as _, sym) }.map(|f| f as usize)
                    })
                    .unwrap_or(0);
                tracing::debug!(found = at != 0, "xmem allocation hooks: looked up");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

/// The title's general allocator, for middleware too: its hook if it has
/// one, else [`XMemAllocDefault`].
pub extern "system" fn XMemAlloc(size: usize, attributes: u64) -> *mut c_void {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

/// See [`XMemAlloc`].
pub extern "system" fn XMemFree(address: *mut c_void, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

/// The system allocator behind [`XMemAlloc`].
pub extern "system" fn XMemAllocDefault(size: usize, attributes: u64) -> *mut c_void {
    if attributes & ALLOC_32BIT != 0 {
        let alignment = 1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4);
        // The host aligns below 4 GiB to its 64 KiB allocation granularity;
        // finer requests already hold, and both attempts take any coarser one.
        return virtual_alloc_aligned(
            std::ptr::null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_READWRITE,
            if alignment > PAGE { alignment } else { 0 },
            commit_private,
        );
    }
    alloc_default(size, attributes, |user, layout| {
        register_block(alloc_registry_for(user), user, layout, |registry| registry.try_reserve(1))
    })
}

fn alloc_default(
    size: usize,
    attributes: u64,
    register: impl FnOnce(usize, Layout) -> bool,
) -> *mut c_void {
    let Some(layout) = layout(size, attributes) else {
        return std::ptr::null_mut();
    };
    // SAFETY: the layout has a non-zero size.
    let block = unsafe { alloc(layout) };
    if block.is_null() {
        return block.cast();
    }
    // SAFETY: the block holds the alignment (at least the header) and then `size` bytes.
    let user = unsafe { block.add(layout.align()) };
    if !register(user as usize, layout) {
        // SAFETY: `block` came from `alloc(layout)` above and was never published or counted.
        unsafe { dealloc(block, layout) };
        return std::ptr::null_mut();
    }
    ALLOC_DEFAULT_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
    // SAFETY: as above.
    unsafe {
        user.sub(HEADER)
            .cast::<[usize; 2]>()
            .write([layout.size(), layout.align()]);
    }
    user.cast()
}

/// Frees what [`XMemAllocDefault`] returned, given the same attributes.
pub extern "system" fn XMemFreeDefault(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        return;
    }
    // SAFETY: the address came from `XMemAlloc` with these attributes: a
    // whole reservation, or a header-prefixed block registered in `ALLOC_REGISTRY`.
    unsafe {
        if attributes & ALLOC_32BIT != 0 {
            release_valloc_commit(address as usize, || VirtualFree(address, 0, MEM_RELEASE) != 0);
            return;
        }
        let user = address.cast::<u8>();
        let Some(layout) = alloc_registry_for(user as usize).lock().unwrap_or_else(|e| e.into_inner()).remove(&(user as usize)) else {
            tracing::warn!(
                "xmem: free of {:#x}, which is no live block of this allocator; nothing is freed",
                user as usize
            );
            return;
        };
        atomic_sub_sat(&ALLOC_DEFAULT_BYTES, layout.size());
        dealloc(user.sub(layout.align()), layout);
    }
}

/// A retail console has no tools memory.
pub extern "system" fn XMemIsToolsMemAvailable() -> BOOL {
    0
}

// Physical pages: on the console, 64 KiB frames a title maps into its own
// reservations, at more than one address if it likes. Here each allocation
// is a pagefile-backed section, its pages are 64 KiB slices of it, and a
// mapping is a view of consecutive slices in place of a host placeholder.

const PAGE: usize = 64 << 10;

/// A section, and which of its pages are committed (a bit each, in order;
/// `commit`; all of them from the start in a section committed whole): once
/// committed through any view, a page is committed for all.
/// Then its bytes, which of its places hold a page, and whether it is the
/// alias pool's ([`alias_pool_pages`]). (Per-page GPU-optimal bandwidth is
/// tracked on [`Page::gpu_optimal`].)
struct Section(HANDLE, Box<[std::sync::atomic::AtomicU64]>, usize, Mutex<Places>, bool);

/// Tries of a page's commit the host refused in a fault handler, again,
/// after a yield each: a free on another thread meanwhile gives commit back.
const COMMIT_RETRIES: usize = 3;

/// The count of pages the title asks for its alias pool, 0 when not known
/// ([`alias_pool_pages`]).
static ALIAS_POOL_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Pages of the alias pool committed for an access of title memory there.
static ALIAS_POOL_TOUCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The title's alias pool is the allocation of `count` physical pages (the
/// count the build's hooks gave the title in place of the console's). The
/// pool's targets and buffers live on the card only and neither the title
/// nor the layer reads or writes their bytes in title memory
/// (`larp_gpu::regions`), so its pages are a reserved section whose
/// views stay uncommitted: addresses for the title to place resources at,
/// and no memory. An access there all the same commits its page, with a
/// warning that counts them. Call before the title runs.
pub fn alias_pool_pages(count: usize) {
    ALIAS_POOL_PAGES.store(count, std::sync::atomic::Ordering::Relaxed);
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn touched(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] > 1 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Whether the page is the pool's is read from the host's own record
        // of it, with no lock: the mapping table is held across a whole
        // change of mapping, a wait for readers included, and a fault passed
        // on while it is held is one no later handler serves: the process
        // dies. A reserved page of a mapped view, outside a change of
        // mapping, is a page of the pool:
        // - only this module of the layer makes sections
        //   (`XMemAllocatePhysicalPages`), so a mapped view of ours is a
        //   view of physical pages (a reserved page of a mapped view made
        //   by another library in the process is committed as well, and
        //   warned of below as the pool's: the address it names tells);
        // - a section committed whole has no reserved page;
        // - a section made reserved because it could not be committed whole
        //   has every page of a view committed (`commit`) before the change
        //   that maps it ends, or the view is taken away again;
        // - during a change, a fault inside it is waited out by
        //   `larp_gpu::title_memory_remapping`'s handler, which is registered
        //   after this one (at the first change; this one before the title
        //   runs) and so is called first.
        // The state test also keeps a committed page, whatever protection
        // another part of the layer set on it, from being committed again
        // read-write: its fault is not this handler's.
        let page = at & !0xFFF;
        // SAFETY: MEMORY_BASIC_INFORMATION is plain data.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: queries the process's own address space into `info`.
        let known = unsafe { VirtualQuery(page as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) } != 0;
        if !known || info.Type != MEM_MAPPED || info.State != MEM_RESERVE {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: a reserved page of a view of the pool's reserved section.
        // The pool's pages are never marked in `Section`'s committed bits
        // (`commit` returns at once for the pool), so none is left unset here
        // for a later `commit` to trust.
        let commit_page = || unsafe { VirtualAlloc(page as *const c_void, 0x1000, MEM_COMMIT, PAGE_READWRITE) };
        let mut done = commit_page();
        for _ in 0..COMMIT_RETRIES {
            if !done.is_null() {
                break;
            }
            std::thread::yield_now();
            done = commit_page();
        }
        if done.is_null() {
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            larp_core::commit::record_failure(larp_core::commit::Subsystem::AliasPoolFault, page, 0x1000, code);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let n = ALIAS_POOL_TOUCHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            tracing::warn!(
                n,
                at = format_args!("{at:#x}"),
                code = format_args!("{:#x}", r.ExceptionAddress as usize),
                write = r.ExceptionInformation[0] == 1,
                "alias pool: the title accessed its memory, the page committed"
            );
        }
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and commits
    // memory of a view of ours.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(touched));
    });
}


/// Which places of a section (64 KiB each, in order) hold a page, a bit
/// each, and where the search for a free one starts.
#[derive(Default)]
struct Places {
    taken: Vec<u64>,
    next: usize,
}

impl Section {
    /// Takes a place for a page: `wanted` if it is in the section and
    /// free, else the first free one. There is one for every page of the
    /// allocation, and none is given back.
    fn take(&self, wanted: Option<usize>) -> usize {
        let n = self.2 / PAGE;
        let mut places = self.3.lock().unwrap_or_else(|e| e.into_inner());
        if places.taken.is_empty() {
            places.taken = vec![0; n.div_ceil(64)];
        }
        let free = |places: &Places, i: usize| places.taken[i / 64] >> (i % 64) & 1 == 0;
        let at = match wanted.filter(|&i| i < n && free(&places, i)) {
            Some(i) => i,
            None => {
                while places.next < n && !free(&places, places.next) {
                    places.next += 1;
                }
                places.next.min(n.saturating_sub(1))
            }
        };
        places.taken[at / 64] |= 1 << (at % 64);
        at
    }
}

// SAFETY: a section handle may be used from any thread.
unsafe impl Send for Section {}
// SAFETY: as above.
unsafe impl Sync for Section {}

impl Drop for Section {
    fn drop(&mut self) {
        // SAFETY: our handle; views keep the section alive on their own.
        unsafe { CloseHandle(self.0) };
    }
}

/// Where a page lives, or what a view starts with: a section and a page
/// index in it.
#[derive(Clone)]
struct Slice {
    section: Arc<Section>,
    index: usize,
}

/// Backing storage for one 64 KiB physical page returned by `XMemAllocatePhysicalPages`.
enum PageBacking {
    Section {
        section: Arc<Section>,
        place: Option<usize>,
    },
    Awe(AweSlice),
}

#[derive(Clone)]
enum ResolvedPage {
    Section(Slice),
    Awe(AweSlice),
}

/// A page the title holds and whether it was requested with GPU-optimal bandwidth.
struct Page {
    backing: PageBacking,
    gpu_optimal: bool,
}

/// Env toggle for the `PAGES` / per-reservation `ReservationVa` lock split and
/// out-of-lock `title_memory_remapping` retry loop (`LARP_XMEM_SPLIT_LOCK=1`, default ON).
fn split_lock_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_XMEM_SPLIT_LOCK")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// V3-1.1.4: Fixed 64 KiB leaf-placeholder mode on native Windows
/// (`LARP_XMEM_LEAF_PLACEHOLDERS=0` disables; auto-off under Wine where Wine walks
/// linear view lists). Maps every physical page as an exact 64 KiB (`PAGE`) leaf view
/// instead of coalescing 1 MiB views via `map_joined`/`lift`/`join` (`MEM_COALESCE_PLACEHOLDERS`).
/// Eliminates ALL gameplay `MEM_COALESCE_PLACEHOLDERS` calls, ALL innocent neighbor-view
/// cuts (`title_memory_view_cut`), and ALL `vm_split` syscalls on reused 64 KiB pages while
/// keeping untouched reservations intact for title-issued `VirtualFree(MEM_PRESERVE_PLACEHOLDER)`.
fn leaf_placeholders_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if let Ok(v) = std::env::var("LARP_XMEM_LEAF_PLACEHOLDERS") {
            return !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no");
        }
        // Check `ntdll!wine_get_version` directly so `larp-hle` needs no extra dep.
        let wine = unsafe {
            let ntdll = windows_sys::Win32::System::LibraryLoader::GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null()
                && windows_sys::Win32::System::LibraryLoader::GetProcAddress(
                    ntdll,
                    c"wine_get_version".as_ptr().cast(),
                )
                .is_some()
        };
        let on = !wine;
        if on {
            tracing::info!("xmem: fixed 64 KiB leaf-placeholder mode active (V3-1.1.4; LARP_XMEM_LEAF_PLACEHOLDERS=0 disables)");
        }
        on
    })
}

/// Per-reservation virtual-address view & placeholder state. Windows
/// placeholders and mapped views never cross `XMemVirtualAlloc` reservation
/// boundaries, so locking per reservation isolates placeholder split/coalesce
/// and `map_joined` neighbor mutations without global cross-reservation contention.
#[derive(Default)]
struct ReservationVa {
    /// Mapped views by address: their length and what they show.
    views: BTreeMap<usize, (usize, Slice)>,
    /// Uncommitted views whose cleanup `UnmapViewOfFile2` failed (`W12A-7`,
    /// `18-larpcity-neo` `2b69763`). Kept out of `views` so readers/GPU never
    /// observe uncommitted pages; drained on the next `unmap` over their range.
    pending_views: BTreeMap<usize, usize>,
    /// The placeholders known to cover exactly a range (`map` needs no
    /// split there).
    placeholders: Placeholders,
    /// Full write-watched allocations made by replacing placeholders (`#6901`).
    private_commits: BTreeMap<usize, usize>,
    /// True on native Windows (`V3-1.1.4`): map fixed 64 KiB leaf views only,
    /// never coalescing multi-page views or cutting neighbor views.
    leaf_only: bool,
    /// Per-reservation `map_joined`/`joins` coalescing cap (`0` => `VIEW_MOST`).
    /// `ADDRESS_32BIT` (`low_window`) graphics-heap reservations use
    /// `SECTION_CHUNK_PAGES * PAGE` (16 MiB) so `OpenExistingHeapFromAddress1`
    /// sees multi-MiB contiguous VADs (`FN2-MEM.3`).
    view_most: usize,
    /// True when this reservation was created with `MEM_RESERVE | MEM_PHYSICAL`
    /// for `LARP_XMEM_AWE=1` (`MapUserPhysicalPages` / `MapUserPhysicalPagesScatter`).
    awe_window: bool,
    /// Live 64 KiB AWE pages mapped inside this `MEM_PHYSICAL` reservation.
    awe_views: BTreeMap<usize, AweSlice>,
}

impl ReservationVa {
    fn seeded(base: usize, size: usize) -> Self {
        Self::seeded_with_mode(base, size, leaf_placeholders_enabled(), VIEW_MOST)
    }

    fn seeded_low_window(base: usize, size: usize) -> Self {
        Self::seeded_with_mode(base, size, false, SECTION_CHUNK_PAGES * PAGE)
    }

    fn seeded_with_mode(base: usize, size: usize, leaf_only: bool, view_most: usize) -> Self {
        let mut va = Self {
            views: BTreeMap::new(),
            pending_views: BTreeMap::new(),
            placeholders: Placeholders::default(),
            private_commits: BTreeMap::new(),
            leaf_only,
            view_most,
            awe_window: false,
            awe_views: BTreeMap::new(),
        };
        va.placeholders.one(base, size);
        va
    }

    fn seeded_awe(_base: usize, _size: usize) -> Self {
        Self {
            views: BTreeMap::new(),
            pending_views: BTreeMap::new(),
            placeholders: Placeholders::default(),
            private_commits: BTreeMap::new(),
            leaf_only: true,
            view_most: VIEW_MOST,
            awe_window: true,
            awe_views: BTreeMap::new(),
        }
    }

    #[inline]
    fn view_most(&self) -> usize {
        if self.view_most == 0 {
            VIEW_MOST
        } else {
            self.view_most
        }
    }
}

fn release_awe_views_in_range(
    va: &mut ReservationVa,
    base: usize,
    end: usize,
) -> Vec<(usize, AweSlice)> {
    if va.awe_views.is_empty() || base >= end {
        return Vec::new();
    }
    let keys: Vec<usize> = va.awe_views.range(base..end).map(|(&at, _)| at).collect();
    let mut dropped = Vec::with_capacity(keys.len());
    for at in keys {
        if let Some(slice) = va.awe_views.remove(&at) {
            slice.chunk.release_page(slice.page_index, at);
            dropped.push((at, slice));
        }
    }
    dropped
}

/// Leaf lock holding physical-page allocations and reservation descriptors.
/// NEVER held across `ReservationVa`, kernel VM syscalls, or `larp_gpu` callbacks.
#[derive(Default)]
struct PageTable {
    next_page: usize,
    pages: HashMap<usize, Page>,
    /// The title's reservations that take physical pages, by base: their
    /// length ([`PageTable::reservation_and_wanted`]) and per-reservation VA lock.
    reservations: BTreeMap<usize, (usize, Arc<Mutex<ReservationVa>>)>,
}

/// Placeholders known to cover exactly `[start, start + len)`, by start:
/// what our own calls left behind. A view taken away with its placeholder
/// kept leaves one of exactly its range, and a split one of exactly the
/// range split out (and, if the placeholder split was known, one of exactly
/// each part left over on either side). The system never joins
/// placeholders on its own, and we never ask it to. A mapping, or anything
/// that makes a belief doubtful, forgets every placeholder it touches.
/// Belief is never trusted: a view mapped where a placeholder is believed
/// to be, and failing, is mapped again after the split the belief spared.
#[derive(Default)]
struct Placeholders(BTreeMap<usize, usize>);

/// Both maps contain disjoint allocations. Any overlap invalidates an
/// exact allocation record, including one starting before the new range.
fn forget_allocations(map: &mut BTreeMap<usize, usize>, base: usize, end: usize) {
    while let Some((&at, &size)) = map.range(..end).next_back() {
        if at < base && base - at >= size {
            break;
        }
        map.remove(&at);
    }
}

impl Placeholders {
    /// Whether `[base, base + len)` is known to be exactly one placeholder.
    fn exact(&self, base: usize, len: usize) -> bool {
        self.0.get(&base) == Some(&len)
    }

    /// Whether a known placeholder begins at `base`.
    fn starts_at(&self, base: usize) -> bool {
        self.0.contains_key(&base)
    }

    /// Whether a known placeholder ends at `end`.
    fn ends_at(&self, end: usize) -> bool {
        self.0
            .range(..end)
            .next_back()
            .is_some_and(|(&start, &len)| start.checked_add(len) == Some(end))
    }

    /// Forgets the placeholders known to meet `[base, base + len)`.
    fn forget(&mut self, base: usize, len: usize) {
        forget_allocations(&mut self.0, base, base.saturating_add(len));
    }

    /// `[base, base + len)` is now exactly one placeholder: a view of it
    /// taken away with its placeholder kept.
    fn one(&mut self, base: usize, len: usize) {
        self.forget(base, len);
        self.0.insert(base, len);
    }

    /// `[base, base + len)` was split out of the placeholder holding it.
    fn split(&mut self, base: usize, len: usize) {
        let end = base + len;
        let holder = self
            .0
            .range(..=base)
            .next_back()
            .map(|(&at, &size)| (at, at + size))
            .filter(|&(_, past)| past >= end);
        self.one(base, len);
        if let Some((at, past)) = holder {
            if at < base {
                self.0.insert(at, base - at);
            }
            if past > end {
                self.0.insert(end, past - end);
            }
        }
    }

    /// Returns maximal contiguous runs `(start, end)` strictly inside
    /// `[base, end)` composed of at least `min_pieces` distinct known
    /// placeholders.
    fn contiguous_runs_in(&self, base: usize, end: usize, min_pieces: usize) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        if base >= end || min_pieces < 2 {
            return runs;
        }
        let mut run_start = 0usize;
        let mut run_end = 0usize;
        let mut pieces = 0usize;
        for (&at, &len) in self.0.range(base..end) {
            if len == 0 {
                continue;
            }
            let Some(past) = at.checked_add(len) else {
                break;
            };
            if past > end {
                break;
            }
            if pieces > 0 && at == run_end {
                run_end = past;
                pieces += 1;
            } else {
                if pieces >= min_pieces {
                    runs.push((run_start, run_end));
                }
                run_start = at;
                run_end = past;
                pieces = 1;
            }
        }
        if pieces >= min_pieces {
            runs.push((run_start, run_end));
        }
        runs
    }
}

/// Minimum contiguous freed placeholder count (`32 * 64 KiB = 2 MiB`) required
/// before a bulk `XMemMapPhysicalPages(..., null)` unmap coalesces fragmented
/// placeholders back into a single kernel `MMVAD` (`V4-E2`). Small unmaps stay
/// split so hot 64 KiB leaf slots avoid re-split syscalls on immediate reuse.
const COALESCE_UNMAP_MIN_PAGES: usize = 32;

/// Coalesces any contiguous run of `>= COALESCE_UNMAP_MIN_PAGES` known
/// placeholders strictly inside a just-unmapped `[base, base + len)` span.
/// Never crosses outside the caller's unmap range or touches live views.
fn coalesce_unmapped_placeholders(va: &mut ReservationVa, base: usize, len: usize) {
    if len < COALESCE_UNMAP_MIN_PAGES * PAGE || va.placeholders.exact(base, len) {
        return;
    }
    let Some(end) = base.checked_add(len) else {
        return;
    };
    let runs = va.placeholders.contiguous_runs_in(base, end, COALESCE_UNMAP_MIN_PAGES);
    for (start, past) in runs {
        let run_len = past - start;
        // SAFETY: `start..past` lies strictly inside the caller's just-unmapped
        // range under `ReservationVa` and `title_memory_remapping`; Windows
        // validates adjacency and same-reservation ownership and leaves the
        // address space untouched if any belief is stale.
        let joined = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe {
                VirtualFree(start as *mut c_void, run_len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0
            },
            |&joined| joined,
        );
        if joined {
            va.placeholders.one(start, run_len);
        } else {
            va.placeholders.forget(start, run_len);
        }
    }
}

impl PageTable {
    /// Where `page` lives. A page gets its place in its section the first
    /// time it is asked for: `wanted` if that place is free, else the
    /// first free one. The title chooses which of an allocation's pages go
    /// where, and maps one allocation over a whole reservation in an order
    /// of its own (its graphics heap: the fourth region first); with the
    /// place taken from the address ([`PageTable::reservation_and_wanted`]) the section
    /// follows the addresses, and memory that is consecutive for the
    /// title is consecutive in the section.
    fn resolve_page(&mut self, page: usize, wanted: Option<usize>) -> Option<ResolvedPage> {
        let p = self.pages.get_mut(&page)?;
        match &mut p.backing {
            PageBacking::Section { section, place } => {
                let index = match *place {
                    Some(index) => index,
                    None => {
                        let cap = (section.2 / PAGE).max(1);
                        let index = section.take(wanted.map(|w| w % cap));
                        *place = Some(index);
                        index
                    }
                };
                Some(ResolvedPage::Section(Slice { section: section.clone(), index }))
            }
            PageBacking::Awe(awe) => Some(ResolvedPage::Awe(awe.clone())),
        }
    }

    /// Where `page` lives, if it has a place yet (or is AWE-backed).
    fn placed_resolved(&self, page: usize) -> Option<ResolvedPage> {
        let p = self.pages.get(&page)?;
        match &p.backing {
            PageBacking::Section { section, place } => {
                Some(ResolvedPage::Section(Slice { section: section.clone(), index: (*place)? }))
            }
            PageBacking::Awe(awe) => Some(ResolvedPage::Awe(awe.clone())),
        }
    }

    fn register_reservation(&mut self, base: usize, size: usize, va: Arc<Mutex<ReservationVa>>) {
        self.reservations.insert(base, (size, va));
    }

    /// Returns `(res_base, res_len, res_va)` for the recorded reservation holding `address`.
    fn reservation_entry(&self, address: usize) -> Option<(usize, usize, Arc<Mutex<ReservationVa>>)> {
        let (&base, (len, va)) = self.reservations.range(..=address).next_back()?;
        (address - base < *len).then(|| (base, *len, Arc::clone(va)))
    }

    /// Removes/splits overlapping reservation intervals from `reservations` only
    /// and returns the distinct `ReservationVa`s touched so the caller can clean
    /// them up strictly after dropping `PAGES`.
    fn forget_reservation_only(&mut self, base: usize, len: usize) -> Vec<Arc<Mutex<ReservationVa>>> {
        let Some(end) = base.checked_add(len) else {
            return Vec::new();
        };
        let first = self
            .reservations
            .range(..=base)
            .next_back()
            .filter(|&(&at, &(size, _))| base - at < size)
            .map_or(base, |(&at, _)| at);
        let mut touched: Vec<Arc<Mutex<ReservationVa>>> = Vec::new();
        while let Some((&at, &(size, _))) = self.reservations.range(first..end).next_back() {
            let Some((_, va)) = self.reservations.remove(&at) else {
                break;
            };
            if !touched.iter().any(|existing| Arc::ptr_eq(existing, &va)) {
                touched.push(Arc::clone(&va));
            }
            if let Some(past) = at.checked_add(size)
                && past > end
            {
                self.reservations.insert(end, (past - end, Arc::clone(&va)));
            }
            if at < base {
                self.reservations.insert(at, (base - at, va));
                break;
            }
        }
        touched
    }

    /// Returns the per-reservation `ReservationVa` holding `address`, or the
    /// shared fallback lock if `address` is outside recorded reservations.
    fn reservation_for(&self, address: usize) -> Arc<Mutex<ReservationVa>> {
        if let Some((&base, (len, va))) = self.reservations.range(..=address).next_back()
            && address < base + *len
        {
            return Arc::clone(va);
        }
        Arc::clone(&FALLBACK_VA)
    }

    /// Returns `(reservation_va, wanted_section_page_index)` for `address`.
    fn reservation_and_wanted(&self, address: usize) -> (Arc<Mutex<ReservationVa>>, Option<usize>) {
        if let Some((&base, (len, va))) = self.reservations.range(..=address).next_back()
            && address < base + *len
        {
            return (Arc::clone(va), Some((address - base) / PAGE));
        }
        (Arc::clone(&FALLBACK_VA), None)
    }
}

static PAGES: LazyLock<Mutex<PageTable>> = LazyLock::new(|| {
    Mutex::new(PageTable {
        // Page numbers are opaque to titles; 0 stays unused.
        next_page: 0x10_0000,
        ..Default::default()
    })
});

/// Shared fallback `ReservationVa` used when `LARP_XMEM_SPLIT_LOCK=0` or for
/// any address outside a recorded `XMemVirtualAlloc` reservation.
static FALLBACK_VA: LazyLock<Arc<Mutex<ReservationVa>>> =
    LazyLock::new(|| Arc::new(Mutex::new(ReservationVa::default())));

/// Total live mapped views across all reservations (for diagnostics telemetry).
static TOTAL_VIEWS: AtomicUsize = AtomicUsize::new(0);

fn pages_table() -> MutexGuard<'static, PageTable> {
    PAGES.lock().unwrap_or_else(|e| e.into_inner())
}

fn lock_va(va: &Mutex<ReservationVa>) -> MutexGuard<'_, ReservationVa> {
    va.lock().unwrap_or_else(|e| e.into_inner())
}

/// Invalidates `[base, base + len)` across `PAGES.reservations` and every touched
/// `ReservationVa`'s placeholders and `private_commits` while preserving strict
/// leaf-lock ordering (`PAGES` dropped before acquiring any `ReservationVa`).
fn forget_range_across_reservations(base: usize, len: usize) {
    let touched = pages_table().forget_reservation_only(base, len);
    let end = base.saturating_add(len);
    for va in touched {
        let dropped = {
            let mut guard = lock_va(&va);
            guard.placeholders.forget(base, len);
            forget_allocations(&mut guard.private_commits, base, end);
            release_awe_views_in_range(&mut guard, base, end)
        };
        drop(dropped);
    }
    if !split_lock_enabled() {
        let mut guard = lock_va(&FALLBACK_VA);
        guard.placeholders.forget(base, len);
        forget_allocations(&mut guard.private_commits, base, end);
    }
}

/// `V3-4.5`: Chunk `XMemAllocatePhysicalPages` into 16 MiB (`256`-page) `SEC_RESERVE`
/// sub-sections so `XMemFreePhysicalPages` closes each chunk's handle (`CloseHandle`)
/// as soon as its 256 pages are freed & unmapped, immediately reclaiming 2–3 GB of
/// Windows System Pagefile Commit instead of pinning a single 6.1 GiB section forever.
const SECTION_CHUNK_PAGES: usize = 256;

/// Allocates `n` 64 KiB physical pages as 2 MiB-capped `AweChunk`s via
/// `AllocateUserPhysicalPages`. Returns `None` on failure after releasing all
/// partial PFNs so the caller falls back cleanly to `SEC_RESERVE` sections.
fn try_allocate_awe_pages(flags: u64, n: usize, pages: *mut usize) -> Option<()> {
    let Some((num_chunks, total_pfns)) = awe_page_span(n) else {
        return None;
    };
    let api = awe_api()?;
    let gpu_optimal = flags & GPU_OPTIMAL_BIT != 0;
    let mut chunks: Vec<Arc<AweChunk>> = Vec::with_capacity(num_chunks);
    let mut rem = n;
    while rem > 0 {
        let c_pages = rem.min(AWE_64K_PER_2MB);
        match AweChunk::allocate(api, c_pages) {
            Ok(chunk) => {
                chunks.push(Arc::new(chunk));
                rem -= c_pages;
            }
            Err(reason) => {
                let fallbacks = AWE_TOTAL_FALLBACKS.fetch_add(1, Ordering::Relaxed) + 1;
                if fallbacks <= 4 || fallbacks.is_power_of_two() {
                    tracing::warn!(
                        n,
                        chunk_pages = c_pages,
                        fallbacks,
                        reason,
                        "xmem: 2 MiB AWE chunk allocation failed; releasing partial PFNs and falling back to SEC_RESERVE sections"
                    );
                }
                // Drop all chunks allocated so far (calls `FreeUserPhysicalPages`).
                drop(chunks);
                return None;
            }
        }
    }
    let mut tbl = pages_table();
    let first = tbl.next_page;
    tbl.next_page += n * FRAMES;
    let mut index = 0usize;
    for chunk in chunks {
        for page_index in 0..chunk.pages_64k {
            let number = first + index * FRAMES;
            tbl.pages.insert(
                number,
                Page {
                    backing: PageBacking::Awe(AweSlice {
                        chunk: Arc::clone(&chunk),
                        page_index,
                    }),
                    gpu_optimal,
                },
            );
            // SAFETY: caller verified `pages` is non-null and holds `n` entries.
            unsafe { pages.add(index).write(number) };
            index += 1;
        }
    }
    drop(tbl);
    PHYS_PAGES_TOTAL.fetch_add(n, Ordering::Relaxed);
    if gpu_optimal {
        PHYS_PAGES_GPU_OPT.fetch_add(n, Ordering::Relaxed);
    }
    let allocs = AWE_TOTAL_ALLOCS.fetch_add(1, Ordering::Relaxed) + 1;
    AWE_MMVADS_COLLAPSED.fetch_add(awe_mmvads_saved(n) as u64, Ordering::Relaxed);
    if allocs == 1 {
        tracing::info!(
            pages_64k = n,
            chunks_2mb = num_chunks,
            pfns_4k = total_pfns,
            mmvads_saved = awe_mmvads_saved(n),
            "xmem: allocated first 2 MiB AWE physical-page arena (LARP_XMEM_AWE)"
        );
    }
    Some(())
}

fn awe_already_mapped_at(va: &ReservationVa, at: usize, want: &AweSlice) -> bool {
    va.awe_views
        .get(&at)
        .is_some_and(|old| Arc::ptr_eq(&old.chunk, &want.chunk) && old.page_index == want.page_index)
}

fn awe_unmapped_already(va: &ReservationVa, base: usize, n: usize) -> bool {
    if n == 0 {
        return true;
    }
    let Some(end) = n.checked_mul(PAGE).and_then(|len| base.checked_add(len)) else {
        return false;
    };
    base != 0 && base.is_multiple_of(PAGE) && va.awe_views.range(base..end).next().is_none()
}

fn validate_awe_targets(
    targets: &[(usize, AweSlice)],
    replacing_range: Option<(usize, usize)>,
) -> Result<(), &'static str> {
    let mut keys: Vec<(usize, usize)> = Vec::with_capacity(targets.len());
    for (at, slice) in targets {
        if *at == 0 || !at.is_multiple_of(PAGE) {
            return Err("unaligned target VA");
        }
        if slice.chunk.pfns_for_page(slice.page_index).is_none() {
            return Err("AWE page index out of bounds");
        }
        if let Some(owner) = slice.chunk.mapped_owner(slice.page_index)
            && owner != 0
            && owner != *at
            && !replacing_range.is_some_and(|(from, to)| owner >= from && owner < to)
            && !targets.iter().any(|(va, _)| *va == owner)
        {
            return Err("Windows AWE forbids aliasing one physical page across multiple VAs");
        }
        keys.push((slice.synthetic_section_id(), slice.page_index));
    }
    keys.sort_unstable();
    if keys.windows(2).any(|w| w[0] == w[1]) {
        return Err("Windows AWE forbids aliasing one physical page twice in one map call");
    }
    Ok(())
}

fn notify_awe_runs(slices: &[(usize, AweSlice)]) {
    let mut i = 0;
    while i < slices.len() {
        let (base, ref first) = slices[i];
        let mut run = 1usize;
        while i + run < slices.len() {
            let (next_at, ref next) = slices[i + run];
            if next_at == base + run * PAGE
                && Arc::ptr_eq(&next.chunk, &first.chunk)
                && next.page_index == first.page_index + run
            {
                run += 1;
            } else {
                break;
            }
        }
        notify_view(
            base,
            run * PAGE,
            first.synthetic_section_id(),
            (first.page_index * PAGE) as u64,
        );
        i += run;
    }
}

fn unmap_awe_range(va: &mut ReservationVa, base: usize, n: usize) -> bool {
    if n == 0 {
        return true;
    }
    let Some(api) = awe_api() else {
        return false;
    };
    let Some(num_4k) = n.checked_mul(AWE_PFNS_PER_64K) else {
        return false;
    };
    let Some(end) = n.checked_mul(PAGE).and_then(|len| base.checked_add(len)) else {
        return false;
    };
    if base == 0 || !base.is_multiple_of(PAGE) {
        return false;
    }
    notify_remapped(base, n * PAGE);
    // SAFETY: `va.awe_window` guarantees `base..end` lies in a `MEM_PHYSICAL` reservation.
    let ok = unsafe { (api.map)(base as *mut c_void, num_4k, std::ptr::null()) } != 0;
    if !ok {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            pages_64k = n,
            error = %std::io::Error::last_os_error(),
            "xmem: MapUserPhysicalPages unmap failed; keeping ownership"
        );
        return false;
    }
    let dropped = release_awe_views_in_range(va, base, end);
    drop(dropped);
    true
}

fn map_awe_contiguous(va: &mut ReservationVa, base: usize, slices: &[AweSlice]) -> bool {
    let n = slices.len();
    if n == 0 {
        return true;
    }
    let Some(api) = awe_api() else {
        return false;
    };
    let Some(num_4k) = n.checked_mul(AWE_PFNS_PER_64K) else {
        return false;
    };
    let Some(end) = n.checked_mul(PAGE).and_then(|len| base.checked_add(len)) else {
        return false;
    };
    let targets: Vec<(usize, AweSlice)> = slices
        .iter()
        .enumerate()
        .map(|(k, s)| (base + k * PAGE, s.clone()))
        .collect();
    if let Err(reason) = validate_awe_targets(&targets, Some((base, end))) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                address = format_args!("{base:#x}"),
                pages_64k = n,
                reason,
                "xmem: AWE map refused (said once)"
            );
        }
        return false;
    }
    let displaced = release_awe_views_in_range(va, base, end);
    let mut claimed = 0usize;
    for (at, slice) in &targets {
        if slice.chunk.try_claim_page(slice.page_index, *at).is_err() {
            for (prev_at, prev) in &targets[..claimed] {
                prev.chunk.release_page(prev.page_index, *prev_at);
            }
            restore_awe_displaced(va, api, &displaced);
            return false;
        }
        claimed += 1;
    }
    let mut pfns = Vec::with_capacity(num_4k);
    for (_, slice) in &targets {
        let Some(page_pfns) = slice.chunk.pfns_for_page(slice.page_index) else {
            for (prev_at, prev) in &targets {
                prev.chunk.release_page(prev.page_index, *prev_at);
            }
            restore_awe_displaced(va, api, &displaced);
            return false;
        };
        pfns.extend_from_slice(page_pfns);
    }
    notify_remapped(base, n * PAGE);
    // SAFETY: `va.awe_window` is `MEM_PHYSICAL`, `num_4k == pfns.len()`, and `base` is 64 KiB aligned.
    let ok = unsafe { (api.map)(base as *mut c_void, num_4k, pfns.as_ptr()) } != 0;
    if !ok {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            pages_64k = n,
            error = %std::io::Error::last_os_error(),
            "xmem: MapUserPhysicalPages failed; rolling back claims"
        );
        for (at, slice) in &targets {
            slice.chunk.release_page(slice.page_index, *at);
        }
        restore_awe_displaced(va, api, &displaced);
        return false;
    }
    for (at, slice) in &targets {
        va.awe_views.insert(*at, slice.clone());
    }
    notify_awe_runs(&targets);
    drop(displaced);
    true
}

fn restore_awe_displaced(va: &mut ReservationVa, api: AweApi, displaced: &[(usize, AweSlice)]) {
    if displaced.is_empty() {
        return;
    }
    let mut restored: Vec<(usize, AweSlice)> = Vec::with_capacity(displaced.len());
    for chunk in displaced.chunks(AWE_SCATTER_BATCH_64K) {
        let mut claimed = Vec::with_capacity(chunk.len());
        let mut vas_4k = Vec::with_capacity(chunk.len() * AWE_PFNS_PER_64K);
        let mut pfns_4k = Vec::with_capacity(chunk.len() * AWE_PFNS_PER_64K);
        for (at, slice) in chunk {
            if slice.chunk.try_claim_page(slice.page_index, *at).is_err() {
                continue;
            }
            let Some(page_pfns) = slice.chunk.pfns_for_page(slice.page_index) else {
                slice.chunk.release_page(slice.page_index, *at);
                continue;
            };
            claimed.push((*at, slice.clone()));
            for k in 0..AWE_PFNS_PER_64K {
                vas_4k.push((*at + k * AWE_4K_PAGE) as *mut c_void);
            }
            pfns_4k.extend_from_slice(page_pfns);
        }
        if claimed.is_empty() {
            continue;
        }
        // SAFETY: `vas_4k` lies inside `va.awe_window` (`MEM_PHYSICAL`), and every PFN is owned and claimed.
        let ok = unsafe { (api.map_scatter)(vas_4k.as_mut_ptr(), vas_4k.len(), pfns_4k.as_ptr()) } != 0;
        if !ok {
            tracing::error!(
                count_64k = claimed.len(),
                error = %std::io::Error::last_os_error(),
                "xmem: restoring displaced AWE views failed"
            );
            for (at, slice) in claimed {
                slice.chunk.release_page(slice.page_index, at);
            }
            continue;
        }
        for (at, slice) in claimed {
            va.awe_views.insert(at, slice.clone());
            restored.push((at, slice));
        }
    }
    notify_awe_runs(&restored);
}

fn map_awe_scatter_batch(va: &mut ReservationVa, ops: &[(usize, Option<AweSlice>)]) -> bool {
    let Some(api) = awe_api() else {
        return false;
    };
    let mut clears: Vec<usize> = Vec::new();
    let mut maps: Vec<(usize, AweSlice)> = Vec::new();
    for (at, target) in ops {
        match target {
            None => clears.push(*at),
            Some(slice) => maps.push((*at, slice.clone())),
        }
    }
    if let Err(reason) = validate_awe_targets(&maps, None) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(reason, "xmem: AWE scatter map refused (said once)");
        }
        return false;
    }
    for chunk in clears.chunks(AWE_SCATTER_BATCH_64K) {
        let mut vas_4k = Vec::with_capacity(chunk.len() * AWE_PFNS_PER_64K);
        for &at in chunk {
            notify_remapped(at, PAGE);
            for k in 0..AWE_PFNS_PER_64K {
                vas_4k.push((at + k * AWE_4K_PAGE) as *mut c_void);
            }
        }
        // SAFETY: `vas_4k` holds `len` 4 KiB-aligned addresses inside `va.awe_window` (`MEM_PHYSICAL`).
        let ok = unsafe { (api.map_scatter)(vas_4k.as_mut_ptr(), vas_4k.len(), std::ptr::null()) } != 0;
        if !ok {
            tracing::warn!(
                count_64k = chunk.len(),
                error = %std::io::Error::last_os_error(),
                "xmem: MapUserPhysicalPagesScatter unmap failed"
            );
            return false;
        }
        for &at in chunk {
            let dropped = release_awe_views_in_range(va, at, at + PAGE);
            drop(dropped);
        }
    }
    for chunk in maps.chunks(AWE_SCATTER_BATCH_64K) {
        let mut displaced: Vec<(usize, AweSlice)> = Vec::with_capacity(chunk.len());
        for (at, _) in chunk {
            displaced.extend(release_awe_views_in_range(va, *at, *at + PAGE));
        }
        let mut claimed = 0usize;
        for (at, slice) in chunk {
            if slice.chunk.try_claim_page(slice.page_index, *at).is_err() {
                for (prev_at, prev) in &chunk[..claimed] {
                    prev.chunk.release_page(prev.page_index, *prev_at);
                }
                restore_awe_displaced(va, api, &displaced);
                return false;
            }
            claimed += 1;
        }
        let mut vas_4k = Vec::with_capacity(chunk.len() * AWE_PFNS_PER_64K);
        let mut pfns_4k = Vec::with_capacity(chunk.len() * AWE_PFNS_PER_64K);
        for (at, slice) in chunk {
            let Some(page_pfns) = slice.chunk.pfns_for_page(slice.page_index) else {
                for (prev_at, prev) in chunk {
                    prev.chunk.release_page(prev.page_index, *prev_at);
                }
                restore_awe_displaced(va, api, &displaced);
                return false;
            };
            notify_remapped(*at, PAGE);
            for k in 0..AWE_PFNS_PER_64K {
                vas_4k.push((*at + k * AWE_4K_PAGE) as *mut c_void);
            }
            pfns_4k.extend_from_slice(page_pfns);
        }
        // SAFETY: `vas_4k.len() == pfns_4k.len()`, every VA lies inside `MEM_PHYSICAL`, and every PFN is owned & claimed.
        let ok = unsafe { (api.map_scatter)(vas_4k.as_mut_ptr(), vas_4k.len(), pfns_4k.as_ptr()) } != 0;
        if !ok {
            tracing::warn!(
                count_64k = chunk.len(),
                error = %std::io::Error::last_os_error(),
                "xmem: MapUserPhysicalPagesScatter map failed"
            );
            for (at, slice) in chunk {
                slice.chunk.release_page(slice.page_index, *at);
            }
            restore_awe_displaced(va, api, &displaced);
            return false;
        }
        for (at, slice) in chunk {
            va.awe_views.insert(*at, slice.clone());
        }
        notify_awe_runs(chunk);
        drop(displaced);
    }
    true
}

/// `count` is in and out (pages wanted, pages given); all or nothing here.
pub extern "system" fn XMemAllocatePhysicalPages(
    flags: u64,
    count: *mut usize,
    pages: *mut usize,
) -> BOOL {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: checked non-null.
    let n = unsafe { *count };
    let Some(total_size) = n.checked_mul(PAGE).filter(|&s| s > 0) else {
        return 0;
    };
    let pool = n == ALIAS_POOL_PAGES.load(std::sync::atomic::Ordering::Relaxed);
    if !pool && awe_arena_active_for_pages(n) {
        if let Some(()) = try_allocate_awe_pages(flags, n, pages) {
            return 1;
        }
        // Latch fallback so future reservations and allocations stay homogeneous on `Section`.
        AWE_RESERVATION_FAILED.store(true, Ordering::Release);
    }
    let make = |chunk_bytes: usize, kind: u32| {
        // Physical-page sections are mapped in arbitrary 64 KiB slices by
        // `XMemMapPhysicalPages`, so `is_64k_slice = true` strictly forbids `SEC_LARGE_PAGES`.
        create_file_mapping_2mb_safe(chunk_bytes, kind, false, true).0
    };
    // Wave B.5 (Wall V2-22): Default `SEC_RESERVE` demand commit for ALL
    // `XMemAllocatePhysicalPages` sections (`LARP_XMEM_COMMIT_WHOLE=1` opts back in).
    static COMMIT_WHOLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let commit_whole = !pool
        && *COMMIT_WHOLE.get_or_init(|| {
            std::env::var("LARP_XMEM_COMMIT_WHOLE")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
        });
    let gpu_optimal = flags & GPU_OPTIMAL_BIT != 0;
    // Keep alias pool intact as one reservation if tiny, otherwise chunk all large allocations
    // into 16 MiB (`SECTION_CHUNK_PAGES`) independent `SEC_RESERVE` sub-sections.
    let chunk_cap = SECTION_CHUNK_PAGES;
    let num_chunks = n.div_ceil(chunk_cap);
    let mut chunks: Vec<(Arc<Section>, usize)> = Vec::with_capacity(num_chunks);
    let mut rem = n;
    let mut warned_fallback = false;
    while rem > 0 {
        let c_pages = rem.min(chunk_cap);
        let c_bytes = c_pages * PAGE;
        let mut handle = if commit_whole {
            match commit_with_oom_retry(
                commit_oom_retry_on(),
                is_commit_oom_win32,
                reclaim_cpu_commit_lockfree,
                || {
                    let h = make(c_bytes, SEC_COMMIT);
                    if h.is_null() {
                        Err(unsafe { GetLastError() })
                    } else {
                        Ok(h)
                    }
                },
            ) {
                Ok(h) => h,
                Err(code) => {
                    // SAFETY: preserve the OS error from the final failed `make`.
                    unsafe { SetLastError(code) };
                    std::ptr::null_mut()
                }
            }
        } else {
            make(c_bytes, SEC_RESERVE)
        };
        let whole = commit_whole && !handle.is_null();
        if !whole && commit_whole {
            if !warned_fallback {
                warned_fallback = true;
                let error = std::io::Error::last_os_error();
                if larp_core::commit::is_commitment_limit(&error) {
                    let (refused, say) = commit_limit_hit(&PHYS_WHOLE_COMMIT_LIMIT);
                    if say {
                        tracing::warn!(
                            n,
                            %error,
                            refused,
                            "physical pages: a section could not be committed whole at the commit limit, made reserved with its pages committed as they are mapped (said at each power of two)"
                        );
                    }
                } else {
                    tracing::warn!(
                        n,
                        %error,
                        "physical pages: a section could not be committed whole, made reserved with its pages committed as they are mapped"
                    );
                }
            }
            handle = make(c_bytes, SEC_RESERVE);
        }
        if handle.is_null() {
            let error = std::io::Error::last_os_error();
            if larp_core::commit::is_commitment_limit(&error) {
                larp_core::commit::record_failure(
                    larp_core::commit::Subsystem::PhysicalPages,
                    0,
                    total_size,
                    larp_core::commit::ERROR_COMMITMENT_LIMIT,
                );
                let (refused, say) = commit_limit_hit(&PHYS_ALLOC_COMMIT_LIMIT);
                if !COMMIT_LIMIT_SAID.swap(true, Ordering::Relaxed) {
                    larp_loader::log_crash(&larp_core::commit::format_limit_message(
                        "physical pages",
                        total_size,
                        &error,
                        larp_core::commit::system_commit_mib(),
                    ));
                } else if say {
                    tracing::warn!(
                        n,
                        chunk_pages = c_pages,
                        total_size,
                        %error,
                        refused,
                        "XMemAllocatePhysicalPages: refused at the commit limit (said at each power of two)"
                    );
                }
            } else {
                tracing::warn!(n, chunk_pages = c_pages, %error, "XMemAllocatePhysicalPages: failed");
            }
            drop(chunks);
            // SAFETY: checked non-null.
            unsafe { count.write(0) };
            return 0;
        }
        let committed = (0..c_pages.div_ceil(64))
            .map(|_| std::sync::atomic::AtomicU64::new(if whole { u64::MAX } else { 0 }))
            .collect();
        let section = Arc::new(Section(handle, committed, c_bytes, Mutex::default(), pool));
        chunks.push((section, c_pages));
        rem -= c_pages;
    }
    tracing::debug!(
        n,
        chunks = chunks.len(),
        flags = format_args!("{flags:#x}"),
        "XMemAllocatePhysicalPages: allocated chunked sub-sections"
    );
    let mut tbl = pages_table();
    let first = tbl.next_page;
    tbl.next_page += n * FRAMES;
    let mut index = 0usize;
    for (section, c_pages) in chunks {
        for _ in 0..c_pages {
            let number = first + index * FRAMES;
            tbl.pages.insert(
                number,
                Page {
                    backing: PageBacking::Section {
                        section: section.clone(),
                        place: None,
                    },
                    gpu_optimal,
                },
            );
            // SAFETY: the title passes room for `n` page numbers.
            unsafe { pages.add(index).write(number) };
            index += 1;
        }
    }
    drop(tbl);
    PHYS_PAGES_TOTAL.fetch_add(n, Ordering::Relaxed);
    if gpu_optimal {
        PHYS_PAGES_GPU_OPT.fetch_add(n, Ordering::Relaxed);
    }
    1
}

/// Page numbers count 4 KiB frames, so a 64 KiB page's is a multiple of
/// 16: the title keeps them as 21-bit `number >> 4` and rebuilds
/// them with `<< 4` (128 GiB of pages at most).
const FRAMES: usize = PAGE >> 12;

/// Pages still mapped stay readable through their views until unmapped.
pub extern "system" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> BOOL {
    if n == 0 {
        return 1;
    }
    if pages.is_null()
        || n.checked_mul(size_of::<usize>()).is_none()
        || n.checked_mul(PAGE).is_none()
    {
        return 0;
    }
    let mut freed_pages: Vec<Page> = Vec::with_capacity(n);
    let mut freed_gpu_opt = 0usize;
    {
        let mut tbl = pages_table();
        for i in 0..n {
            // SAFETY: the title passes `n` page numbers.
            if let Some(page) = tbl.pages.remove(&unsafe { *pages.add(i) }) {
                if page.gpu_optimal {
                    freed_gpu_opt += 1;
                }
                freed_pages.push(page);
            }
        }
    }
    let freed_total = freed_pages.len();
    // `V3-4.5`: Drop freed `Page`s strictly OUTSIDE `PAGES.lock()` so `Section::drop`
    // -> `CloseHandle()` reclaims 16 MiB sub-sections lock-free!
    drop(freed_pages);
    if freed_total > 0 {
        atomic_sub_sat(&PHYS_PAGES_TOTAL, freed_total);
    }
    if freed_gpu_opt > 0 {
        atomic_sub_sat(&PHYS_PAGES_GPU_OPT, freed_gpu_opt);
    }
    1
}

/// Maps `n` pages at `address`, in place of what is mapped there; null
/// `pages` unmaps. Returns `address`, or null if a page or the host fails.
pub extern "system" fn XMemMapPhysicalPages(
    address: *mut c_void,
    n: usize,
    pages: *const usize,
) -> *mut c_void {
    let base = address as usize;
    let Some(total_len) = n
        .checked_mul(PAGE)
        .filter(|&len| base.checked_add(len).is_some())
    else {
        return std::ptr::null_mut();
    };
    #[cfg(feature = "diagnostics")]
    count_change(n, !pages.is_null());
    // Acquire leaf lock `PAGES` briefly (< 1 us) to look up the reservation's
    // `ReservationVa` and resolve `Slice`s (assigning section places for pages
    // mapped for the first time), then drop `PAGES` BEFORE taking `ReservationVa`,
    // waiting on `larp_gpu::title_memory_remapping`, or issuing any VM syscall.
    let (res_va, resolved): (Arc<Mutex<ReservationVa>>, Vec<(usize, Option<ResolvedPage>)>) = {
        let mut tbl = pages_table();
        let (res_va, wanted) = tbl.reservation_and_wanted(base);
        let resolved = if !pages.is_null() && n > 0 {
            // SAFETY: the title passes `n` page numbers (`n * PAGE` did not overflow).
            let page_nums = unsafe { std::slice::from_raw_parts(pages, n) };
            page_nums
                .iter()
                .enumerate()
                .map(|(k, &page)| (page, tbl.resolve_page(page, wanted.map(|w| w + k))))
                .collect()
        } else {
            Vec::new()
        };
        (res_va, resolved)
    };
    // W12A-7: Validate every requested page BEFORE unmapping existing live views.
    if let Some((bad, _)) = resolved.iter().find(|(_, page)| page.is_none()) {
        tracing::warn!(page = *bad, "XMemMapPhysicalPages: unknown page");
        return std::ptr::null_mut();
    }
    let is_awe_res = lock_va(&res_va).awe_window;
    if is_awe_res {
        let awe_slices: Vec<AweSlice> = if pages.is_null() {
            Vec::new()
        } else {
            let mut out = Vec::with_capacity(resolved.len());
            for (num, entry) in &resolved {
                match entry {
                    Some(ResolvedPage::Awe(awe)) => out.push(awe.clone()),
                    _ => {
                        tracing::warn!(
                            page = *num,
                            "xmem: refused mapping non-AWE section page into MEM_PHYSICAL AWE reservation"
                        );
                        return std::ptr::null_mut();
                    }
                }
            }
            out
        };
        let _changing = larp_gpu::title_memory_remapping(base, total_len);
        let mut va = lock_va(&res_va);
        if pages.is_null() {
            if awe_unmapped_already(&va, base, n) {
                return address;
            }
            return if unmap_awe_range(&mut va, base, n) { address } else { std::ptr::null_mut() };
        }
        if awe_slices.iter().enumerate().all(|(k, s)| awe_already_mapped_at(&va, base + k * PAGE, s)) {
            return address;
        }
        return if map_awe_contiguous(&mut va, base, &awe_slices) {
            address
        } else {
            std::ptr::null_mut()
        };
    }
    let mut slices: Vec<(usize, Option<Slice>)> = Vec::with_capacity(resolved.len());
    for (num, entry) in resolved {
        match entry {
            Some(ResolvedPage::Section(slice)) => slices.push((num, Some(slice))),
            Some(ResolvedPage::Awe(_)) => {
                tracing::warn!(
                    page = num,
                    "xmem: refused mapping AWE page into placeholder reservation"
                );
                return std::ptr::null_mut();
            }
            None => slices.push((num, None)),
        }
    }
    let compute_range = |va: &ReservationVa| -> (usize, usize) {
        let (from, to) = reach(va, base, total_len);
        if pages.is_null() { (from, to) } else { joins(va, from, to) }
    };
    let execute_locked = |va: &mut ReservationVa| -> *mut c_void {
        // W12A-7: Snapshot views displaced inside `[base, base + total_len)` so
        // if unmap or any new map/commit fails we can restore prior mappings.
        let displaced = if !pages.is_null() && total_len > 0 {
            snapshot_displaced_views(va, base, total_len)
        } else {
            Vec::new()
        };
        if !unmap(va, base, total_len) {
            restore_displaced_views(va, &displaced);
            return std::ptr::null_mut();
        }
        if pages.is_null() {
            coalesce_unmapped_placeholders(va, base, total_len);
            return address;
        }
        if va.leaf_only {
            // V3-1.1.4: Map each 64 KiB page as an independent leaf view (zero
            // `map_joined`/`MEM_COALESCE_PLACEHOLDERS`, zero neighbor-view cuts,
            // and zero `vm_split` syscalls once a slot has been mapped once).
            for (i, (_, slice)) in slices.iter().enumerate() {
                let Some(slice) = slice.as_ref() else {
                    if i > 0 {
                        let _ = unmap(va, base, i * PAGE);
                    }
                    restore_displaced_views(va, &displaced);
                    return std::ptr::null_mut();
                };
                let at = base + i * PAGE;
                if !map(va, at, PAGE, slice.clone(), (at, at + PAGE)) {
                    if i > 0 {
                        let _ = unmap(va, base, i * PAGE);
                    }
                    restore_displaced_views(va, &displaced);
                    return std::ptr::null_mut();
                }
            }
            return address;
        }
        let mut i = 0;
        while i < n {
            let (_, Some(ref first)) = slices[i] else {
                tracing::warn!(page = slices[i].0, "XMemMapPhysicalPages: unknown page");
                if i > 0 {
                    let _ = unmap(va, base, i * PAGE);
                }
                restore_displaced_views(va, &displaced);
                return std::ptr::null_mut();
            };
            let first = first.clone();
            // One view per run of consecutive slices of one section.
            let run = 1 + slices[i + 1..]
                .iter()
                .zip(1..)
                .take_while(|&((_, slice), k)| {
                    slice.as_ref().is_some_and(|s| {
                        Arc::ptr_eq(&s.section, &first.section) && s.index == first.index + k
                    })
                })
                .count();
            if let Some((_, Some(next))) = slices.get(i + run) {
                let why = if Arc::ptr_eq(&next.section, &first.section) {
                    larp_gpu::ViewShort::Place
                } else {
                    larp_gpu::ViewShort::Section
                };
                larp_gpu::title_memory_view_short(why, 1);
            }
            if !map_joined(va, base + i * PAGE, run * PAGE, first) {
                // Unwind every earlier run mapped in this request (cutting back
                // any left-hand neighbour that run 0 coalesced with) and restore
                // any displaced prior views.
                if i > 0 {
                    let _ = unmap(va, base, i * PAGE);
                }
                restore_displaced_views(va, &displaced);
                return std::ptr::null_mut();
            }
            i += run;
        }
        address
    };
    if !split_lock_enabled() {
        let mut va = lock_va(&res_va);
        if !slices.is_empty() && shown_already_slices(&va, base, &slices) {
            larp_gpu::mapping_note(3, n as u64);
            return address;
        } else if pages.is_null() && unmapped_already(&va, base, n) {
            if n > 0 {
                larp_gpu::mapping_note(3, n as u64);
            }
            return address;
        }
        let (from, to) = compute_range(&va);
        let _changing = larp_gpu::title_memory_remapping(from, to - from);
        return execute_locked(&mut va);
    }
    // Lock order is strictly `watch::SPANS` (`title_memory_remapping` wait) ->
    // `ReservationVa` -> `watch::BLOCK_STRIPES` -> `watch::GUARDS` -> `titleviews::VIEWS`.
    // `PAGES` is a leaf lock never held across `ReservationVa` or `larp_gpu`.
    let (mut from, mut to) = {
        let va = lock_va(&res_va);
        if !slices.is_empty() && shown_already_slices(&va, base, &slices) {
            larp_gpu::mapping_note(3, n as u64);
            return address;
        } else if pages.is_null() && unmapped_already(&va, base, n) {
            if n > 0 {
                larp_gpu::mapping_note(3, n as u64);
            }
            return address;
        }
        compute_range(&va)
    };
    loop {
        let _changing = larp_gpu::title_memory_remapping(from, to - from);
        let mut va = lock_va(&res_va);
        if !slices.is_empty() && shown_already_slices(&va, base, &slices) {
            larp_gpu::mapping_note(3, n as u64);
            return address;
        } else if pages.is_null() && unmapped_already(&va, base, n) {
            if n > 0 {
                larp_gpu::mapping_note(3, n as u64);
            }
            return address;
        }
        let (from2, to2) = compute_range(&va);
        if from2 >= from && to2 <= to {
            return execute_locked(&mut va);
        }
        drop(va);
        drop(_changing);
        from = from.min(from2);
        to = to.max(to2);
    }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// Whether the thread is in `XMemMapPhysicalPagesScatter`.
    static IN_SCATTER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics: an `XMemMapPhysicalPages` call of `n` pages, mapping them
/// (`map`) or clearing them, counted by who called: the scattered mapping,
/// or the title from where it returns to (taken from the stack; first frame
/// skipped is this function, the second `XMemMapPhysicalPages`).
#[cfg(feature = "diagnostics")]
#[inline(never)]
fn count_change(n: usize, map: bool) {
    let origin = if IN_SCATTER.get() {
        larp_gpu::MappingOrigin::Scatter
    } else {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frame = std::ptr::null_mut();
        // SAFETY: room for one frame.
        let found = unsafe { RtlCaptureStackBackTrace(2, 1, &mut frame, std::ptr::null_mut()) } == 1;
        larp_gpu::MappingOrigin::Title {
            at: if found { frame as usize } else { 0 },
            image: crate::runtime::main_image().unwrap_or(0),
        }
    };
    larp_gpu::mapping_change(origin, map, n as u64);
}

fn collect_views_in_range(va: &ReservationVa, from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) {
    let first = va
        .views
        .range(..=from)
        .next_back()
        .filter(|(base, (len, _))| **base + len > from)
        .map_or(from, |(&base, _)| base);
    for (&base, (len, slice)) in va.views.range(first..to) {
        let section = Arc::as_ptr(&slice.section) as usize;
        let mut at = if base < from { base + (from - base).next_multiple_of(PAGE) } else { base };
        while at < (base + len).min(to) {
            out.push((at, [section, slice.index + (at - base) / PAGE]));
            at += PAGE;
        }
    }
    if !va.awe_views.is_empty() {
        let start = from.saturating_sub(PAGE - 1);
        for (&at, awe) in va.awe_views.range(start..to) {
            if at + PAGE > from {
                out.push((at, [awe.synthetic_section_id(), awe.page_index]));
            }
        }
    }
}

/// For the alias pool's layout on the host and its diagnostics line
/// (`larp_gpu::regions::pool_pages`, `log_pool`): each 64 KiB page of `[from, to)` a view shows now, as its address and
/// the physical page it shows, named by its section and its place there
/// ([`PageTable::slice`]: one place for each page, kept while the page
/// lives). The views are what is mapped, so nothing more is kept for it.
/// Finds the owning reservation via `PAGES.try_lock()`, drops `PAGES`, and
/// `try_lock()`s only that reservation's `ReservationVa` so mappings in other
/// reservations never starve `mapped_pages`.
fn mapped_pages(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool {
    if from >= to {
        return true;
    }
    let tbl = match PAGES.try_lock() {
        Ok(tbl) => tbl,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    // Fast path: `[from, to)` lies inside a single reservation (zero heap allocations).
    if let Some((&base, (len, va))) = tbl.reservations.range(..=from).next_back()
        && base + *len >= to
    {
        let va = Arc::clone(va);
        drop(tbl);
        let va = match va.try_lock() {
            Ok(va) => va,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        collect_views_in_range(&va, from, to, out);
        return true;
    }
    let mut vas: Vec<Arc<Mutex<ReservationVa>>> = Vec::new();
    if let Some((&base, (len, va))) = tbl.reservations.range(..=from).next_back()
        && base + *len > from
    {
        vas.push(Arc::clone(va));
    }
    for (_, (_, va)) in tbl.reservations.range(from.saturating_add(1)..to) {
        if !vas.iter().any(|existing| Arc::ptr_eq(existing, va)) {
            vas.push(Arc::clone(va));
        }
    }
    drop(tbl);
    if vas.is_empty() {
        vas.push(Arc::clone(&FALLBACK_VA));
    }
    let start_len = out.len();
    for va in vas {
        let va = match va.try_lock() {
            Ok(va) => va,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                out.truncate(start_len);
                return false;
            }
        };
        collect_views_in_range(&va, from, to, out);
    }
    true
}

/// Whether no mapped view in `va` overlaps `[base, base + n * PAGE)`: unmapping
/// it changes nothing and needs neither `title_memory_remapping` nor `unmap`.
/// Views do not overlap, so only the last start strictly below `end` can reach
/// into `[base, end)` from the left (`skuza-oss/vodka` `d494eb0`,
/// `error_890/mothercore` `0306298`).
fn unmapped_already(va: &ReservationVa, base: usize, n: usize) -> bool {
    if n == 0 {
        return true;
    }
    let Some(end) = n.checked_mul(PAGE).and_then(|len| base.checked_add(len)) else {
        return false;
    };
    if base == 0 || !base.is_multiple_of(PAGE) {
        return false;
    }
    let no_pending = va.pending_views.range(..end).next_back().is_none_or(|(&at, &size)| {
        size != 0 && at.checked_add(size).is_some_and(|to| to <= base)
    });
    no_pending
        && va.views.range(..end).next_back().is_none_or(|(&at, &(size, _))| {
            size != 0
                && at.is_multiple_of(PAGE)
                && size.is_multiple_of(PAGE)
                && at.checked_add(size).is_some_and(|to| to <= base)
        })
}

/// Whether `want` is already shown at `at` by a view in `va`.
fn shown_already_one(va: &ReservationVa, at: usize, want: &Slice) -> bool {
    va.views
        .range(..=at)
        .next_back()
        .filter(|(start, (size, _))| at < *start + size)
        .is_some_and(|(start, (_, slice))| {
            Arc::ptr_eq(&slice.section, &want.section) && slice.index + (at - start) / PAGE == want.index
        })
}

/// Whether every page of `slices` is already shown at `base` on, page after page,
/// by the views mapped now in `va`: mapping them there again changes nothing.
fn shown_already_slices(va: &ReservationVa, base: usize, slices: &[(usize, Option<Slice>)]) -> bool {
    slices.iter().enumerate().all(|(k, (_, want))| {
        let Some(want) = want.as_ref() else {
            return false;
        };
        shown_already_one(va, base + k * PAGE, want)
    })
}

/// One page at each address; null `pages`, or a page number 0, unmaps
/// (the title passes 0 for addresses to clear).
pub extern "system" fn XMemMapPhysicalPagesScatter(
    addresses: *const *mut c_void,
    n: usize,
    pages: *const usize,
) -> BOOL {
    if addresses.is_null() {
        return 0;
    }
    // Addresses that follow one another and are all mapped or all cleared
    // go to `XMemMapPhysicalPages` as one run: one view for the pages that
    // also follow one another in their section, one call to take a run
    // away. A view per page made tens of thousands of views, and under
    // Wine every view mapped or taken away costs a walk of the server's
    // list of them all, under the lock over the process's memory map (0.3
    // to 0.4 ms each with the world loaded). Windows cannot cut
    // a mapped view, so a later change of one page of a run takes its view
    // away whole and maps the rest again; a title thread touching the rest
    // in that moment faults, waits and goes on
    // (`larp_gpu::title_memory_remapping`'s handler).
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
        let (addresses, pages) = unsafe {
            (std::slice::from_raw_parts(addresses, n), (!pages.is_null()).then(|| std::slice::from_raw_parts(pages, n)))
        };
        let clear = |i: usize| pages.is_none_or(|p| p[i] == 0);
        let runs = (0..n)
            .filter(|&i| i == 0 || addresses[i] as usize != addresses[i - 1] as usize + PAGE || clear(i) != clear(i - 1))
            .count();
        larp_gpu::mapping_note(0, 1);
        larp_gpu::mapping_note(1, n as u64);
        larp_gpu::mapping_note(2, runs as u64);
    }
    // The runs' calls below are counted as the scattered mapping's.
    #[cfg(feature = "diagnostics")]
    let _scattering = {
        struct Scattering;
        impl Drop for Scattering {
            fn drop(&mut self) {
                IN_SCATTER.set(false);
            }
        }
        IN_SCATTER.set(true);
        Scattering
    };
    // SAFETY: the title passes `n` addresses and, unless null, `n` pages.
    let address = |i: usize| unsafe { *addresses.add(i) };
    // SAFETY: as above.
    let clear = |i: usize| pages.is_null() || unsafe { *pages.add(i) } == 0;
    // Pages shown already where the title maps them stay out of the runs
    // (a run with one of them inside would be taken away and mapped again
    // whole, a gap over a page that does not change). Resolve slices + owning
    // reservations under leaf lock `PAGES` first, then drop `PAGES` before
    // locking at most one `ReservationVa` at a time.
    let shown: Vec<bool> = if n == 0 {
        Vec::new()
    } else {
        let probes: Vec<Option<(usize, Arc<Mutex<ReservationVa>>, Option<ResolvedPage>)>> = {
            let tbl = pages_table();
            (0..n)
                .map(|i| {
                    let at = address(i) as usize;
                    if clear(i) {
                        return Some((at, tbl.reservation_for(at), None));
                    }
                    // SAFETY: inside the title's `n` pages.
                    let page = unsafe { *pages.add(i) };
                    let resolved = tbl.placed_resolved(page)?;
                    let va = tbl.reservation_for(at);
                    Some((at, va, Some(resolved)))
                })
                .collect()
        };
        let mut out = vec![false; n];
        let mut i = 0;
        while i < n {
            let Some((_, ref va, _)) = probes[i] else {
                i += 1;
                continue;
            };
            let guard = lock_va(va);
            while i < n {
                let Some((at, ref next_va, ref want)) = probes[i] else {
                    break;
                };
                if !Arc::ptr_eq(va, next_va) {
                    break;
                }
                out[i] = match want.as_ref() {
                    Some(ResolvedPage::Section(slice)) => shown_already_one(&guard, at, slice),
                    Some(ResolvedPage::Awe(awe)) => awe_already_mapped_at(&guard, at, awe),
                    None if guard.awe_window => awe_unmapped_already(&guard, at, 1),
                    None => unmapped_already(&guard, at, 1),
                };
                i += 1;
            }
        }
        out
    };
    if n > 0 && awe_arena_active() {
        // Resolve reservations + pages strictly under leaf lock `PAGES` first, then
        // drop `PAGES` before acquiring any `ReservationVa`.
        let mut awe_groups: Vec<(Arc<Mutex<ReservationVa>>, Vec<(usize, Option<AweSlice>)>)> = Vec::new();
        let mut all_awe = true;
        {
            let mut tbl = pages_table();
            for i in 0..n {
                if shown[i] {
                    continue;
                }
                let at = address(i) as usize;
                let va = tbl.reservation_for(at);
                let target = if clear(i) {
                    None
                } else {
                    // SAFETY: inside the title's `n` pages.
                    let page = unsafe { *pages.add(i) };
                    match tbl.resolve_page(page, None) {
                        Some(ResolvedPage::Awe(awe)) => Some(awe),
                        _ => {
                            all_awe = false;
                            break;
                        }
                    }
                };
                if let Some((_, ops)) = awe_groups.iter_mut().find(|(g, _)| Arc::ptr_eq(g, &va)) {
                    ops.push((at, target));
                } else {
                    awe_groups.push((va, vec![(at, target)]));
                }
            }
        }
        if all_awe && awe_groups.iter().all(|(res_va, _)| lock_va(res_va).awe_window) {
            for (res_va, ops) in awe_groups {
                if ops.is_empty() {
                    continue;
                }
                let min_at = ops.iter().map(|(at, _)| *at).min().unwrap_or(0);
                let max_end = ops
                    .iter()
                    .map(|(at, _)| at.saturating_add(PAGE))
                    .max()
                    .unwrap_or(min_at);
                let _changing = larp_gpu::title_memory_remapping(min_at, max_end - min_at);
                let mut va = lock_va(&res_va);
                if !map_awe_scatter_batch(&mut va, &ops) {
                    return 0;
                }
            }
            return 1;
        }
    }
    let mut i = 0;
    while i < n {
        if shown[i] {
            larp_gpu::mapping_note(3, 1);
            i += 1;
            continue;
        }
        let mut run = 1;
        while i + run < n
            && !shown[i + run]
            && address(i + run) as usize == address(i) as usize + run * PAGE
            && clear(i + run) == clear(i)
        {
            run += 1;
        }
        // SAFETY: inside the title's `n` pages.
        let page = if clear(i) { std::ptr::null() } else { unsafe { pages.add(i) } };
        if XMemMapPhysicalPages(address(i), run, page).is_null() {
            return 0;
        }
        i += run;
    }
    1
}

/// Wave B.5 (Wall V2-20): Cap coalesced view size to 16 pages (1 MiB) instead
/// of 64 pages (4 MiB) so single-page eviction does 4x less unmap+split+remap
/// work while still collapsing 47k startup pages into ~3k VADs.
const VIEW_MOST: usize = 16 * PAGE;

/// [`map`], after joining the view to its neighbours: where the view that
/// ends at `base` shows the places just before `slice`'s in the same
/// section, or the view that starts at the range's end those just after,
/// that view is taken away and one view is mapped over both, up to
/// [`VIEW_MOST`]. So the views follow the places whatever the order the
/// title maps its pages in: its pool at start-up goes page by page, 47,380
/// calls, and one view a page left as many views for the system to keep,
/// which under Wine every later change of mapping walks (the server's list
/// of a process's views: 0.3 to 0.4 ms a call with 50,000 of them,
/// in two runs). The caller's change of mapping holds the neighbours
/// too ([`joins`]).
fn map_joined(va: &mut ReservationVa, mut base: usize, mut len: usize, mut slice: Slice) -> bool {
    let fresh = (base, base + len);
    let mut joined = 0;
    let mut lifted_left: Option<(usize, usize, Slice)> = None;
    let mut lifted_right: Option<(usize, usize, Slice)> = None;
    let limit = va.view_most();
    if let Some((&at, (size, s))) = va.views.range(..base).next_back()
        && at + size == base
        && size + len <= limit
        && Arc::ptr_eq(&s.section, &slice.section)
        && s.index + size / PAGE == slice.index
        && let Some((size, s)) = lift(va, at)
    {
        lifted_left = Some((at, size, s.clone()));
        (base, len, slice) = (at, len + size, s);
        joined += 1;
    }
    if let Some((size, s)) = va.views.get(&(base + len))
        && size + len <= limit
        && Arc::ptr_eq(&s.section, &slice.section)
        && s.index == slice.index + len / PAGE
        && let Some((size, s)) = lift(va, base + len)
    {
        lifted_right = Some((base + len, size, s));
        len += size;
        joined += 1;
    }
    if joined > 0 {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Joined, joined);
        // One placeholder under the view to be: `map` then maps at once.
        join(va, base, len);
    }
    if map(va, base, len, slice, fresh) {
        return true;
    }
    if let Some((at, size, s)) = lifted_left {
        restore_lifted(va, at, size, s);
    }
    if let Some((at, size, s)) = lifted_right {
        restore_lifted(va, at, size, s);
    }
    false
}

/// Captures the portion of every live view in `va.views` overlapping
/// `[base, base + len)` so a failed remap can restore displaced views (`W12A-7`).
fn snapshot_displaced_views(va: &ReservationVa, base: usize, len: usize) -> Vec<(usize, usize, Slice)> {
    let mut out = Vec::new();
    let Some(end) = base.checked_add(len) else {
        return out;
    };
    if len == 0 {
        return out;
    }
    let first = va
        .views
        .range(..=base)
        .next_back()
        .filter(|&(&at, &(size, _))| at + size > base)
        .map(|(&at, _)| at);
    for (&at, (size, slice)) in first
        .into_iter()
        .filter_map(|at| va.views.get_key_value(&at))
        .chain(va.views.range(base.saturating_add(1)..end))
    {
        let gone = at.max(base);
        let gone_end = (at + *size).min(end);
        if gone < gone_end {
            out.push((
                gone,
                gone_end - gone,
                Slice {
                    section: slice.section.clone(),
                    index: slice.index + (gone - at) / PAGE,
                },
            ));
        }
    }
    out
}

/// Restores any displaced prior views whose address ranges are not occupied by
/// an existing view or failed-cleanup pending view (`W12A-7`).
fn restore_displaced_views(va: &mut ReservationVa, displaced: &[(usize, usize, Slice)]) {
    for (at, len, slice) in displaced {
        let at = *at;
        let len = *len;
        let end = at + len;
        let mut occupied: Vec<(usize, usize)> = va
            .views
            .range(..end)
            .filter_map(|(&start, &(vlen, _))| (start + vlen > at).then_some((start.max(at), (start + vlen).min(end))))
            .chain(
                va.pending_views
                    .range(..end)
                    .filter_map(|(&start, &vlen)| (start + vlen > at).then_some((start.max(at), (start + vlen).min(end)))),
            )
            .collect();
        occupied.sort_unstable_by_key(|&(s, _)| s);
        let mut cursor = at;
        for (occ_start, occ_end) in occupied {
            if cursor < occ_start {
                let gap = occ_start - cursor;
                let gap_slice = Slice {
                    section: slice.section.clone(),
                    index: slice.index + (cursor - at) / PAGE,
                };
                if !map(va, cursor, gap, gap_slice, (cursor, cursor)) {
                    tracing::error!(
                        address = format_args!("{cursor:#x}"),
                        size = gap,
                        "physical pages: restoring displaced view failed"
                    );
                }
            }
            cursor = cursor.max(occ_end);
        }
        if cursor < end {
            let gap = end - cursor;
            let gap_slice = Slice {
                section: slice.section.clone(),
                index: slice.index + (cursor - at) / PAGE,
            };
            if !map(va, cursor, gap, gap_slice, (cursor, cursor)) {
                tracing::error!(
                    address = format_args!("{cursor:#x}"),
                    size = gap,
                    "physical pages: restoring displaced view failed"
                );
            }
        }
    }
}

fn restore_lifted(va: &mut ReservationVa, at: usize, size: usize, slice: Slice) {
    let end = at + size;
    if va.views.range(at..end).next().is_none() {
        if !map(va, at, size, slice, (at, at)) {
            tracing::error!(
                address = format_args!("{at:#x}"),
                size,
                "physical pages: restoring lifted neighbour view failed"
            );
        }
        return;
    }
    let existing: Vec<(usize, usize)> = va
        .views
        .range(at..end)
        .map(|(&start, &(len, _))| (start, len))
        .collect();
    let mut cursor = at;
    for (start, len) in existing {
        if cursor < start {
            let gap = start - cursor;
            let gap_slice = Slice {
                index: slice.index + (cursor - at) / PAGE,
                section: slice.section.clone(),
            };
            if !map(va, cursor, gap, gap_slice, (cursor, cursor)) {
                tracing::error!(
                    address = format_args!("{cursor:#x}"),
                    size = gap,
                    "physical pages: restoring lifted neighbour gap failed"
                );
            }
        }
        cursor = cursor.max(start + len);
    }
    if cursor < end {
        let gap = end - cursor;
        let gap_slice = Slice {
            index: slice.index + (cursor - at) / PAGE,
            section: slice.section.clone(),
        };
        if !map(va, cursor, gap, gap_slice, (cursor, cursor)) {
            tracing::error!(
                address = format_args!("{cursor:#x}"),
                size = gap,
                "physical pages: restoring lifted neighbour gap failed"
            );
        }
    }
}

/// The bytes a mapping of `[from, to)` changes with the neighbours
/// [`map_joined`] may join: the view ending at `from` and the one starting
/// at `to`, where they could still grow.
fn joins(va: &ReservationVa, from: usize, to: usize) -> (usize, usize) {
    if va.leaf_only {
        return (from, to);
    }
    let limit = va.view_most();
    let mut reach = (from, to);
    if let Some((&at, &(size, _))) = va.views.range(..from).next_back()
        && at + size == from
        && size < limit
    {
        reach.0 = at;
    }
    if let Some(&(size, _)) = va.views.get(&to)
        && size < limit
    {
        reach.1 = to + size;
    }
    reach
}

/// Takes the whole view at `at` away, to be mapped again at once as part
/// of a longer one: what it shows does not change, and the GPU side is
/// told so (`larp_gpu::title_memory_view_again`: as for what stays of a
/// view `unmap` cuts).
fn lift(va: &mut ReservationVa, at: usize) -> Option<(usize, Slice)> {
    let (size, slice) = va.views.get(&at).map(|(size, slice)| (*size, slice.clone()))?;
    notify_view_again(at, size);
    // SAFETY: a view we mapped; it becomes a placeholder again.
    let unmapped = unmap_view_call(at, size, || {
        larp_gpu::mapping_call(true, || unsafe {
            UnmapViewOfFile2(
                GetCurrentProcess(),
                MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void },
                MEM_PRESERVE_PLACEHOLDER,
            )
        })
    });
    if unmapped == 0 {
        tracing::warn!(
            address = format_args!("{at:#x}"),
            size,
            error = %std::io::Error::last_os_error(),
            "physical pages: lifting neighbour view failed; keeping ownership"
        );
        larp_gpu::title_memory_view_stays(at, size);
        notify_view(at, size, slice.section.0 as usize, (slice.index * PAGE) as u64);
        return None;
    }
    larp_gpu::title_memory_unmapped(at, size);
    va.views.remove(&at);
    let total_views = TOTAL_VIEWS.fetch_sub(1, Ordering::Relaxed).saturating_sub(1);
    va.placeholders.one(at, size);
    larp_gpu::title_memory_view_call(false, size / PAGE, total_views);
    Some((size, slice))
}

/// Joins the placeholders `[base, base + len)` lies over into one of
/// exactly that range: skips splitting an edge when `Placeholders` already
/// knows a placeholder boundary there (`starts_at(base)` / `ends_at(base + len)`),
/// eliminating redundant `VirtualFree(SPLIT)` syscalls during boot `map_joined`
/// coalescing. If `MEM_COALESCE_PLACEHOLDERS` fails (stale belief), falls back
/// to the unconditional 2-edge split + coalesce.
fn join(va: &mut ReservationVa, base: usize, len: usize) -> bool {
    if va.placeholders.exact(base, len) {
        return true;
    }
    let split_edge = |va: &mut ReservationVa, edge: usize| {
        // SAFETY: splits a placeholder around one page (failing harmlessly
        // when the page is the whole placeholder); acts only on
        // placeholders.
        let split = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe { VirtualFree(edge as *mut c_void, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
            |&split| split,
        );
        if split {
            va.placeholders.split(edge, PAGE);
        }
    };
    let coalesce = |va: &mut ReservationVa| {
        // SAFETY: joins placeholders that lie side by side over exactly the
        // range; fails and changes nothing otherwise.
        let joined = larp_gpu::mapping_call_of(
            larp_gpu::MappingCall::Split,
            || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0 },
            |&joined| joined,
        );
        if joined {
            va.placeholders.one(base, len);
        }
        joined
    };
    let skip_start = va.placeholders.starts_at(base);
    let skip_end = va.placeholders.ends_at(base + len);
    if !skip_start {
        split_edge(va, base);
    }
    if !skip_end {
        split_edge(va, base + len - PAGE);
    }
    if coalesce(va) {
        return true;
    }
    // Stale-belief safety fallback: forget stale beliefs in `[base, base + len)`
    // and execute the unconditional 2-edge split + coalesce.
    if skip_start || skip_end {
        va.placeholders.forget(base, len);
        for edge in [base, base + len - PAGE] {
            split_edge(va, edge);
        }
        return coalesce(va);
    }
    false
}

/// The full allocation, even if its pages have different protections or
/// commitment states. VirtualQuery alone cannot identify a placeholder.
fn allocation_region(at: usize) -> Option<WIN32_MEMORY_REGION_INFORMATION> {
    let mut region = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: query this process into the matching, fully sized region buffer.
    let ok = unsafe {
        QueryVirtualMemoryInformation(
            GetCurrentProcess(),
            at as *const c_void,
            MemoryRegionInfo,
            (&raw mut region).cast(),
            size_of::<WIN32_MEMORY_REGION_INFORMATION>(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(region)
}

fn is_placeholder(region: &WIN32_MEMORY_REGION_INFORMATION) -> bool {
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    // SAFETY: Flags is the integer representation of the region's bit field.
    unsafe { region.Anonymous.Flags & PLACEHOLDER_RESERVATION != 0 }
}

fn region_bytes(info: &MEMORY_BASIC_INFORMATION, at: usize, end: usize) -> Option<usize> {
    let past = (info.BaseAddress as usize).checked_add(info.RegionSize)?;
    past.min(end).checked_sub(at)
}

fn commit_private(span: &Range<usize>, kind: u32, protect: u32) -> Result<(), u32> {
    // SAFETY: fixed addresses only; Windows validates reservation / exact placeholder.
    unsafe {
        let at = VirtualAlloc2(
            GetCurrentProcess(),
            span.start as *const c_void,
            span.len(),
            kind | MEM_COMMIT,
            protect,
            std::ptr::null_mut(),
            0,
        );
        if at.is_null() {
            Err(GetLastError())
        } else {
            Ok(())
        }
    }
}

fn write_watched(allocation: usize) -> bool {
    let mut page = std::ptr::null_mut();
    let mut count = 1;
    let mut granularity = 0;
    // SAFETY: kernel validates address; probes one byte without resetting dirty bits.
    unsafe {
        GetWriteWatch(0, allocation as *const c_void, 1, &mut page, &mut count, &mut granularity) == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorState {
    Decommitted,
    Committed { protect: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PrivateSpan {
    range: Range<usize>,
    prior: PriorState,
}

/// A fixed-address commit inside a 64 KiB placeholder reservation (`#6901`).
/// `None` leaves ordinary reservations to `VirtualAlloc2`.
fn commit_placeholders_with(
    base: usize,
    len: usize,
    protect: u32,
    commit_span: impl FnMut(&Range<usize>, u32, u32) -> Result<(), u32>,
) -> Option<Result<(), u32>> {
    let (start, size, res_va) = {
        let tbl = pages_table();
        tbl.reservation_entry(base)?
    };
    let invalid = || Some(Err(ERROR_INVALID_ADDRESS));
    let Some(end) = base.checked_add(len) else {
        return invalid();
    };
    if len == 0 {
        return invalid();
    }
    let aligned = base.is_multiple_of(PAGE) && len.is_multiple_of(PAGE) && end - start <= size;
    let reports_placeholders = REPORTS_PLACEHOLDERS.load(Ordering::Acquire);
    let mut va = lock_va(&res_va);
    if va.awe_window {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                base = format_args!("{base:#x}"),
                len,
                "xmem: MEM_COMMIT inside a MEM_PHYSICAL AWE reservation is unsupported by Windows; use LARP_XMEM_AWE=auto or 0 (said once)"
            );
        }
        return invalid();
    }
    let mut gaps: Vec<Range<usize>> = Vec::new();
    let mut private: Vec<PrivateSpan> = Vec::new();
    let mut views: Vec<(Range<usize>, Slice)> = Vec::new();
    let mut at = base;
    while at < end {
        let Some(info) = query_region(at) else {
            return invalid();
        };
        let allocation = info.AllocationBase as usize;
        if info.Type != MEM_PRIVATE && (info.Type != MEM_MAPPED || !va.views.contains_key(&allocation)) {
            if let Some((&old, &old_len)) = va.private_commits.range(..=at).next_back()
                && at - old < old_len
            {
                va.placeholders.forget(old, old_len);
                forget_allocations(&mut va.private_commits, old, old.saturating_add(old_len));
                drop(va);
                pages_table().forget_reservation_only(old, old_len);
                return if at == base { None } else { invalid() };
            }
            return if at == base { None } else { invalid() };
        }
        let mut placeholder = false;
        if info.Type == MEM_PRIVATE {
            let Some(region) = allocation_region(at) else {
                return invalid();
            };
            if region.AllocationBase != info.AllocationBase {
                return invalid();
            }
            placeholder = info.State == MEM_RESERVE
                && info.AllocationProtect == PAGE_NOACCESS
                && if reports_placeholders {
                    is_placeholder(&region)
                } else {
                    va.placeholders.starts_at(allocation)
                };
            if placeholder {
                va.private_commits.remove(&allocation);
            } else if va.private_commits.get(&allocation) != Some(&region.RegionSize)
                || !write_watched(allocation)
            {
                let rlen = region.RegionSize;
                va.placeholders.forget(allocation, rlen);
                forget_allocations(&mut va.private_commits, allocation, allocation.saturating_add(rlen));
                drop(va);
                pages_table().forget_reservation_only(allocation, rlen);
                return if at == base { None } else { invalid() };
            }
            if placeholder
                && at == base
                && !reports_placeholders
                && end - allocation <= region.RegionSize
                && commit_private(&(base..end), 0, protect).is_ok()
            {
                let rlen = region.RegionSize;
                va.placeholders.forget(allocation, rlen);
                forget_allocations(&mut va.private_commits, allocation, allocation.saturating_add(rlen));
                drop(va);
                pages_table().forget_reservation_only(allocation, rlen);
                return Some(Ok(()));
            }
        }
        if !aligned {
            return if at == base && !placeholder { None } else { invalid() };
        }
        if info.Type == MEM_MAPPED
            && let Some((vsize, slice)) = va.views.get(&allocation)
            && at - allocation < *vsize
        {
            let bytes = (vsize - (at - allocation)).min(end - at);
            let Some(index) = slice.index.checked_add((at - allocation) / PAGE) else {
                return invalid();
            };
            let part = Slice {
                section: slice.section.clone(),
                index,
            };
            views.push((at..at + bytes, part));
            at += bytes;
            continue;
        }
        let Some(bytes) = region_bytes(&info, at, end) else {
            return invalid();
        };
        if info.Type != MEM_PRIVATE || bytes == 0 {
            return invalid();
        }
        if placeholder {
            if !at.is_multiple_of(PAGE) || !bytes.is_multiple_of(PAGE) {
                return invalid();
            }
            if let Some(last) = gaps.last_mut()
                && last.end == at
            {
                last.end += bytes;
            } else {
                gaps.push(at..at + bytes);
            }
        } else if info.State == MEM_RESERVE {
            private.push(PrivateSpan {
                range: at..at + bytes,
                prior: PriorState::Decommitted,
            });
        } else if info.State == MEM_COMMIT {
            private.push(PrivateSpan {
                range: at..at + bytes,
                prior: PriorState::Committed { protect: info.Protect },
            });
        } else {
            return invalid();
        }
        at += bytes;
    }
    let done = commit_ranges_with(&mut va, &gaps, &private, &views, protect, commit_span, commit);
    Some(done)
}

fn commit_ranges_with(
    va: &mut ReservationVa,
    gaps: &[Range<usize>],
    private: &[PrivateSpan],
    views: &[(Range<usize>, Slice)],
    protect: u32,
    mut commit_span: impl FnMut(&Range<usize>, u32, u32) -> Result<(), u32>,
    mut commit_view: impl FnMut(usize, usize, &Slice) -> bool,
) -> Result<(), u32> {
    let mut made = 0;
    let mut result = Ok(());
    for gap in gaps {
        let replaced = replace_placeholder(va, gap.start, gap.len(), || {
            result = commit_span(gap, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER | MEM_WRITE_WATCH, protect);
            if let Err(code) = result {
                // SAFETY: propagate failure code so `replace_placeholder` stops on 1455 immediately.
                unsafe { SetLastError(code) };
            }
            result.is_ok()
        });
        if !replaced {
            break;
        }
        va.private_commits.insert(gap.start, gap.len());
        made += 1;
    }
    let mut committed_private = 0;
    if result.is_ok() {
        for span in private {
            if let Err(err) = commit_span(&span.range, 0, protect) {
                result = Err(err);
                break;
            }
            committed_private += 1;
        }
    }
    if result.is_ok() {
        for (span, slice) in views {
            if !commit_view(span.start, span.len(), slice) {
                // SAFETY: `commit` restored this thread's Win32 error code.
                result = Err(unsafe { GetLastError() });
                break;
            }
        }
    }
    let Err(error) = result else {
        return Ok(());
    };
    for span in private[..committed_private].iter().rev() {
        match span.prior {
            PriorState::Decommitted => {
                if unsafe { VirtualFree(span.range.start as *mut c_void, span.range.len(), MEM_DECOMMIT) } == 0 {
                    let error = std::io::Error::last_os_error();
                    static WARN: std::sync::Once = std::sync::Once::new();
                    WARN.call_once(|| {
                        tracing::warn!(%error, "XMemVirtualAlloc: decommitting a rolled-back span failed (said once)");
                    });
                }
            }
            PriorState::Committed { protect: prior_protect } if prior_protect != protect => {
                let mut unused = 0;
                if unsafe {
                    VirtualProtect(
                        span.range.start as *const c_void,
                        span.range.len(),
                        prior_protect,
                        &mut unused,
                    )
                } == 0
                {
                    let error = std::io::Error::last_os_error();
                    static WARN: std::sync::Once = std::sync::Once::new();
                    WARN.call_once(|| {
                        tracing::warn!(%error, "XMemVirtualAlloc: restoring protection on rollback failed (said once)");
                    });
                }
            }
            PriorState::Committed { .. } => {}
        }
    }
    for old in gaps[..made].iter().rev() {
        if unsafe { VirtualFree(old.start as *mut c_void, old.len(), MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) } != 0 {
            va.private_commits.remove(&old.start);
            va.placeholders.one(old.start, old.len());
        } else {
            let error = std::io::Error::last_os_error();
            static WARN: std::sync::Once = std::sync::Once::new();
            WARN.call_once(|| {
                tracing::warn!(%error, "XMemVirtualAlloc: restoring a placeholder failed (said once)");
            });
        }
    }
    // SAFETY: rollback calls above may overwrite the calling thread's error.
    unsafe { SetLastError(error) };
    Err(error)
}

/// Replaces exactly one placeholder with a view or private memory, splitting
/// or joining as needed.
fn replace_placeholder(va: &mut ReservationVa, base: usize, len: usize, mut replace: impl FnMut() -> bool) -> bool {
    let was_exact = va.placeholders.exact(base, len);
    if was_exact {
        larp_gpu::mapping_note(4, 1);
        if replace() {
            va.placeholders.forget(base, len);
            return true;
        }
        // Do not split/retry on commitment-limit failure (`1455`): the placeholder
        // shape already matched, and retrying would waste a syscall or mask rollback.
        if unsafe { GetLastError() } == larp_core::commit::ERROR_COMMITMENT_LIMIT as u32 {
            return false;
        }
        larp_gpu::mapping_note(5, 1);
        va.placeholders.forget(base, len);
    }
    // SAFETY: splits the placeholder around the range (failing harmlessly
    // when the range is the whole placeholder or lies over several).
    let split = larp_gpu::mapping_call_of(
        larp_gpu::MappingCall::Split,
        || unsafe { VirtualFree(base as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 },
        |&split| split,
    );
    if split {
        va.placeholders.split(base, len);
    }
    let done = replace() || (len > PAGE && join(va, base, len) && replace());
    if done {
        va.placeholders.forget(base, len);
    } else if !split && was_exact {
        let error = unsafe { GetLastError() };
        if query_region(base).is_some_and(|info| {
            info.AllocationBase as usize == base
                && info.RegionSize == len
                && info.Type == MEM_PRIVATE
                && info.State == MEM_RESERVE
                && info.AllocationProtect == PAGE_NOACCESS
        }) {
            va.placeholders.one(base, len);
        }
        unsafe { SetLastError(error) };
    }
    done
}

/// Maps `slice` and the slices after it over `[base, base + len)`, which
/// must lie in one placeholder. `fresh` (start, end) is the part of the
/// range that shows the title something new; the rest showed the same
/// pages a moment ago in a view taken away for this one (what stays of a
/// view cut, a neighbour joined), and the GPU side is told nothing of it
/// but the view.
fn map(va: &mut ReservationVa, base: usize, len: usize, slice: Slice, fresh: (usize, usize)) -> bool {
    let mapped = replace_placeholder(va, base, len, || {
        #[cfg(test)]
        if test_faults::should_fail_map(base, len) {
            return false;
        }
        larp_gpu::mapping_call(false, || unsafe {
            MapViewOfFile3(
                slice.section.0,
                GetCurrentProcess(),
                base as *const c_void,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        })
        .Value as usize
            == base
    });
    // Still not: page by page, each inside the placeholder that holds it.
    if !mapped && len > PAGE {
        larp_gpu::title_memory_view_short(larp_gpu::ViewShort::Placeholders, len / PAGE);
        for k in 0..len / PAGE {
            let page = Slice {
                index: slice.index + k,
                section: slice.section.clone(),
            };
            if !map(va, base + k * PAGE, PAGE, page, fresh) {
                unmap_rollback(va, base, k * PAGE, fresh);
                return false;
            }
        }
        return true;
    }
    if !mapped {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "physical pages: mapping failed"
        );
        return false;
    }
    if !commit(base, len, &slice) {
        let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut c_void };
        // SAFETY: the view just mapped, back to a placeholder.
        let unmapped = unmap_view_call(base, len, || unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER)
        });
        if unmapped != 0 {
            larp_gpu::title_memory_unmapped(base, len);
            va.placeholders.one(base, len);
        } else {
            // W12A-7 (`18-larpcity-neo` `2b69763`): track failed cleanup views in
            // `pending_views` rather than publishing uncommitted pages to `va.views`
            // / GPU; the next `unmap` over this range retries cleanup.
            tracing::warn!(
                address = format_args!("{base:#x}"),
                len,
                error = %std::io::Error::last_os_error(),
                "physical pages: unmapping uncommitted view failed; tracking as pending cleanup"
            );
            va.pending_views.insert(base, len);
        }
        return false;
    }
    #[cfg(test)]
    test_faults::at_mapped(base, len);
    let (from, to) = (fresh.0.clamp(base, base + len), fresh.1.clamp(base, base + len));
    if from < to {
        notify_mapped(from, to - from);
    }
    notify_view(base, len, slice.section.0 as usize, (slice.index * PAGE) as u64);
    let total_views = if va.views.insert(base, (len, slice)).is_none() {
        TOTAL_VIEWS.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        TOTAL_VIEWS.load(Ordering::Relaxed)
    };
    larp_gpu::title_memory_view_call(true, len / PAGE, total_views);
    true
}

fn unmap_rollback(va: &mut ReservationVa, base: usize, mapped: usize, fresh: (usize, usize)) {
    if mapped == 0 {
        return;
    }
    let end = base + mapped;
    let (fresh_from, fresh_to) = (fresh.0.clamp(base, end), fresh.1.clamp(base, end));
    if fresh_from < fresh_to {
        let _ = unmap(va, fresh_from, fresh_to - fresh_from);
    }
    for (from, to) in [(base, fresh_from), (fresh_to, end)] {
        if from >= to {
            continue;
        }
        let views: Vec<usize> = va.views.range(from..to).map(|(&at, _)| at).collect();
        for at in views {
            let _ = lift(va, at);
        }
    }
}

/// Commits the section pages a view shows, `slice` and those after it (once
/// per page, whichever view: a page committed through one view is committed
/// in the section, for all).
fn commit(base: usize, len: usize, slice: &Slice) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Release};
    #[cfg(test)]
    if test_faults::should_fail_commit(base, len) {
        unsafe { SetLastError(larp_core::commit::ERROR_COMMITMENT_LIMIT as u32) };
        return false;
    }
    let pages = slice.index..slice.index + len.div_ceil(PAGE);
    if slice.section.4 {
        return true;
    }
    let committed = &slice.section.1;
    if pages.clone().all(|i| committed[i / 64].load(Acquire) >> (i % 64) & 1 != 0) {
        return true;
    }
    // SAFETY: `[base, base + len)` is a view of a reserved section.
    let res = commit_with_oom_retry(
        commit_oom_retry_on(),
        is_commit_oom_win32,
        reclaim_cpu_commit_lockfree,
        || {
            if !unsafe { VirtualAlloc(base as *const c_void, len, MEM_COMMIT, PAGE_READWRITE) }.is_null() {
                Ok(())
            } else {
                Err(unsafe { GetLastError() })
            }
        },
    );
    if res.is_ok() {
        for i in pages {
            committed[i / 64].fetch_or(1 << (i % 64), Release);
        }
        return true;
    }
    let code = res.unwrap_err();
    let error = std::io::Error::from_raw_os_error(code as i32);
    if larp_core::commit::is_commitment_limit(&error) {
        let n = larp_core::commit::record_failure(
            larp_core::commit::Subsystem::PhysicalPages,
            base,
            len,
            larp_core::commit::ERROR_COMMITMENT_LIMIT,
        );
        if !COMMIT_LIMIT_SAID.swap(true, Ordering::Relaxed) {
            larp_loader::log_crash(&larp_core::commit::format_limit_message(
                "physical pages",
                len,
                &error,
                larp_core::commit::system_commit_mib(),
            ));
        } else if n.is_power_of_two() {
            tracing::warn!(
                len,
                %error,
                refused = n,
                "physical pages: committing refused at the commit limit again (said at each power of two)"
            );
        }
    } else {
        tracing::warn!(len, %error, "physical pages: committing failed");
    }
    unsafe { SetLastError(code) };
    false
}

/// Start and end of the bytes whose mapping `unmap(va, base, len)`
/// and mapping `[base, base + len)` again change: the range, and the whole
/// of the views reaching out of it (`unmap` takes them away and maps what
/// stays of them again).
fn reach(va: &ReservationVa, base: usize, len: usize) -> (usize, usize) {
    let end = base.saturating_add(len);
    if len == 0 {
        return (base, end); // `unmap` changes nothing
    }
    let mut reach = (base, end);
    // As `unmap` finds them: the view holding `base`, the last starting
    // inside (views do not overlap).
    if let Some((&at, &(size, _))) = va.views.range(..=base).next_back()
        && at + size > base
    {
        reach = (at, end.max(at + size));
    }
    if let Some((&at, &(size, _))) = va.views.range(base + 1..end).next_back() {
        reach.1 = reach.1.max(at + size);
    }
    reach
}

/// Returns `[base, base + len)` to placeholders; views reaching past it
/// are mapped again outside it. Returns `false` if any `UnmapViewOfFile2`
/// or survivor restoration failed.
fn unmap(va: &mut ReservationVa, base: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let end = base + len;
    let mut all_unmapped = true;
    // W12A-7 (`18-larpcity-neo` `2b69763`): drain any uncommitted pending views
    // whose earlier cleanup `UnmapViewOfFile2` failed before unmapping live views.
    let pending_first = va
        .pending_views
        .range(..=base)
        .next_back()
        .filter(|&(&at, &size)| at + size > base)
        .map(|(&at, _)| at);
    let pending_hit: Vec<usize> = pending_first
        .into_iter()
        .chain(va.pending_views.range(base + 1..end).map(|(&at, _)| at))
        .collect();
    for at in pending_hit {
        let Some(&size) = va.pending_views.get(&at) else {
            continue;
        };
        // SAFETY: an uncommitted view we mapped whose previous cleanup failed.
        let unmapped = unmap_view_call(at, size, || {
            larp_gpu::mapping_call(true, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: at as *mut c_void,
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            })
        });
        if unmapped == 0 {
            all_unmapped = false;
            continue;
        }
        va.pending_views.remove(&at);
        va.placeholders.one(at, size);
    }
    let first = va
        .views
        .range(..=base)
        .next_back()
        .filter(|(at, (size, _))| *at + size > base)
        .map(|(at, _)| *at);
    let hit: Vec<usize> = first
        .into_iter()
        .chain(va.views.range(base + 1..end).map(|(at, _)| *at))
        .collect();
    for at in hit {
        let Some((size, slice)) = va.views.get(&at).map(|(size, slice)| (*size, slice.clone())) else {
            continue;
        };
        let (gone, gone_end) = (at.max(base), (at + size).min(end));
        notify_remapped(gone, gone_end - gone);
        if at < gone {
            notify_view_again(at, gone - at);
        }
        if gone_end < at + size {
            notify_view_again(gone_end, at + size - gone_end);
        }
        // SAFETY: a view we mapped; it becomes a placeholder again.
        let unmapped = unmap_view_call(at, size, || {
            larp_gpu::mapping_call(true, || unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: at as *mut c_void,
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            })
        });
        if unmapped == 0 {
            tracing::warn!(
                address = format_args!("{at:#x}"),
                size,
                error = %std::io::Error::last_os_error(),
                "physical pages: unmapping view failed; keeping ownership"
            );
            larp_gpu::title_memory_view_stays(at, size);
            notify_view(at, size, slice.section.0 as usize, (slice.index * PAGE) as u64);
            all_unmapped = false;
            continue;
        }
        larp_gpu::title_memory_unmapped(at, size);
        va.views.remove(&at);
        let total_views = TOTAL_VIEWS.fetch_sub(1, Ordering::Relaxed).saturating_sub(1);
        va.placeholders.one(at, size);
        larp_gpu::title_memory_view_call(false, size / PAGE, total_views);
        let again = base.saturating_sub(at) + (at + size).saturating_sub(end);
        if again > 0 {
            larp_gpu::title_memory_view_cut(again / PAGE);
        }
        let prefix = (at < base).then(|| (at, base - at, slice.clone()));
        let suffix = (at + size > end).then(|| {
            let index = slice.index + (end - at) / PAGE;
            (end, at + size - end, Slice { index, section: slice.section.clone() })
        });
        if !restore_unmap_survivors(va, at, size, &slice, prefix, suffix) {
            all_unmapped = false;
        }
    }
    all_unmapped
}

fn restore_unmap_survivors(
    va: &mut ReservationVa,
    at: usize,
    size: usize,
    whole: &Slice,
    prefix: Option<(usize, usize, Slice)>,
    suffix: Option<(usize, usize, Slice)>,
) -> bool {
    let try_map = |va: &mut ReservationVa, start: usize, len: usize, s: &Slice| -> bool {
        map(va, start, len, s.clone(), (start, start))
            || map(va, start, len, s.clone(), (start, start))
    };

    let prefix_ok = match &prefix {
        Some((p_at, p_len, p_slice)) => try_map(va, *p_at, *p_len, p_slice),
        None => true,
    };
    if !prefix_ok {
        if map(va, at, size, whole.clone(), (at, at)) {
            tracing::warn!(
                address = format_args!("{at:#x}"),
                size,
                "physical pages: surviving prefix failed; recovered original whole view"
            );
            return false;
        }
        if let Some((s_at, s_len, s_slice)) = &suffix
            && !try_map(va, *s_at, *s_len, s_slice)
        {
            tracing::error!(
                address = format_args!("{s_at:#x}"),
                len = *s_len,
                "physical pages: restoring surviving suffix after unmap failed"
            );
        }
        tracing::error!(
            address = format_args!("{at:#x}"),
            len = prefix.as_ref().map_or(0, |p| p.1),
            "physical pages: restoring surviving prefix after unmap failed"
        );
        return false;
    }

    let suffix_ok = match &suffix {
        Some((s_at, s_len, s_slice)) => try_map(va, *s_at, *s_len, s_slice),
        None => true,
    };
    if !suffix_ok {
        let prefix_lifted = if let Some((p_at, p_len, _)) = &prefix {
            let views: Vec<usize> = va.views.range(*p_at..*p_at + *p_len).map(|(&v, _)| v).collect();
            views.into_iter().all(|v| lift(va, v).is_some())
        } else {
            true
        };
        if prefix_lifted && map(va, at, size, whole.clone(), (at, at)) {
            tracing::warn!(
                address = format_args!("{at:#x}"),
                size,
                "physical pages: surviving suffix failed; recovered original whole view"
            );
            return false;
        }
        if let Some((p_at, p_len, p_slice)) = &prefix {
            restore_lifted(va, *p_at, *p_len, p_slice.clone());
        }
        tracing::error!(
            address = format_args!("{:#x}", suffix.as_ref().map_or(at + size, |s| s.0)),
            len = suffix.as_ref().map_or(0, |s| s.1),
            "physical pages: restoring surviving suffix after unmap failed"
        );
        return false;
    }

    true
}

#[inline]
fn notify_view(at: usize, len: usize, section: usize, offset: u64) {
    larp_gpu::title_memory_view(at, len, section, offset);
    #[cfg(test)]
    test_faults::record_gpu(test_faults::GpuEvent::View { at, len, section, offset });
}

#[inline]
fn notify_view_again(at: usize, len: usize) {
    larp_gpu::title_memory_view_again(at, len);
    #[cfg(test)]
    test_faults::record_gpu(test_faults::GpuEvent::ViewAgain { at, len });
}

#[inline]
fn notify_remapped(at: usize, len: usize) {
    larp_gpu::title_memory_remapped(at, len);
    #[cfg(test)]
    test_faults::record_gpu(test_faults::GpuEvent::Remapped { at, len });
}

/// [`notify_remapped`] for contents that are mapped already.
#[inline]
fn notify_mapped(at: usize, len: usize) {
    larp_gpu::title_memory_mapped(at, len);
    #[cfg(test)]
    test_faults::record_gpu(test_faults::GpuEvent::Remapped { at, len });
}

#[inline]
fn unmap_view_call(at: usize, size: usize, call: impl FnOnce() -> BOOL) -> BOOL {
    #[cfg(test)]
    if test_faults::should_fail_unmap(at, size) {
        return 0;
    }
    #[cfg(not(test))]
    let _ = (at, size);
    call()
}

#[cfg(test)]
mod test_faults {
    use std::cell::RefCell;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    #[allow(dead_code)]
    pub(super) enum GpuEvent {
        View { at: usize, len: usize, section: usize, offset: u64 },
        ViewAgain { at: usize, len: usize },
        Remapped { at: usize, len: usize },
    }

    #[derive(Default)]
    struct State {
        fail_map: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_commit: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_unmap: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        on_mapped: Option<Box<dyn FnMut(usize, usize)>>,
        events: Option<Vec<GpuEvent>>,
    }

    thread_local! {
        static STATE: RefCell<State> = RefCell::new(State::default());
    }

    pub(super) struct Guard;

    impl Drop for Guard {
        fn drop(&mut self) {
            STATE.with(|s| *s.borrow_mut() = State::default());
        }
    }

    pub(super) fn install(
        fail_map: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_commit: Option<Box<dyn FnMut(usize, usize) -> bool>>,
        fail_unmap: Option<Box<dyn FnMut(usize, usize) -> bool>>,
    ) -> Guard {
        STATE.with(|s| {
            *s.borrow_mut() = State {
                fail_map,
                fail_commit,
                fail_unmap,
                on_mapped: None,
                events: Some(Vec::new()),
            };
        });
        Guard
    }

    /// Hooks the two race windows during mapping changes:
    /// - `unmapping`: after pre-unmap notice, before `UnmapViewOfFile2`
    /// - `mapped`: after `MapViewOfFile3` + commit, before `notify_mapped`
    pub(super) fn between(
        mut unmapping: impl FnMut(usize, usize) + 'static,
        mapped: impl FnMut(usize, usize) + 'static,
    ) -> Guard {
        let unmapping = move |at, size| {
            unmapping(at, size);
            false
        };
        STATE.with(|s| {
            *s.borrow_mut() = State {
                fail_unmap: Some(Box::new(unmapping)),
                on_mapped: Some(Box::new(mapped)),
                ..State::default()
            };
        });
        Guard
    }

    pub(super) fn at_mapped(base: usize, len: usize) {
        STATE.with(|s| {
            if let Some(f) = s.borrow_mut().on_mapped.as_mut() {
                f(base, len);
            }
        });
    }

    pub(super) fn should_fail_map(base: usize, len: usize) -> bool {
        STATE.with(|s| s.borrow_mut().fail_map.as_mut().is_some_and(|f| f(base, len)))
    }

    pub(super) fn should_fail_commit(base: usize, len: usize) -> bool {
        STATE.with(|s| s.borrow_mut().fail_commit.as_mut().is_some_and(|f| f(base, len)))
    }

    pub(super) fn should_fail_unmap(at: usize, size: usize) -> bool {
        STATE.with(|s| s.borrow_mut().fail_unmap.as_mut().is_some_and(|f| f(at, size)))
    }

    pub(super) fn record_gpu(event: GpuEvent) {
        STATE.with(|s| {
            if let Some(events) = s.borrow_mut().events.as_mut() {
                events.push(event);
            }
        });
    }
}

/// 80-byte ERA `XMEM_WORKING_SET_STATISTICS` prefix (`0x00..0x50`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}
const _: () = assert!(size_of::<WorkingSet>() == 80);

/// 120-byte GDKX `XMEM_WORKING_SET_STATISTICS` (`which & 0x2000_0000 != 0`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct WorkingSetGdkx {
    pub base: WorkingSet,
    pub direct_storage_used: u32,
    pub frame_preserve_buffer_size: u32,
    pub game_used_peak: usize,
    pub gpu_page_table_size: u32,
    pub cpu_page_table_size: u32,
    pub reserved1: [usize; 2],
}
const _: () = assert!(size_of::<WorkingSetGdkx>() == 120);

/// Reports accurate title memory statistics from lock-free title counters +
/// `wcdemand::committed_bytes()` + lazy 100 ms `VirtualQueryEx` sweep (zero
/// `K32GetProcessMemoryInfo` syscalls, no host D3D12/driver inflation).
pub extern "system" fn XMemGetWorkingSetStatistics(which: u32, out: *mut WorkingSet) -> BOOL {
    if out.is_null() {
        return 0;
    }
    sweep_valloc_regions(false);
    let (gpu_optimal, standard) = larp_gpu::console::current().title_memory();
    let title_limit = (gpu_optimal + standard).saturating_sub(TRANSFERRED.load(Ordering::Relaxed));
    let wc = larp_gpu::wcdemand::committed_bytes();
    let phys_pages = PHYS_PAGES_TOTAL.load(Ordering::Relaxed);
    let phys_gpu_pages = PHYS_PAGES_GPU_OPT.load(Ordering::Relaxed);
    let valloc_total = VALLOC_COMMITTED.load(Ordering::Relaxed);
    let valloc_gpu = VALLOC_GPU_OPT.load(Ordering::Relaxed);
    let default_bytes = ALLOC_DEFAULT_BYTES.load(Ordering::Relaxed);
    let gpu_opt_used = phys_gpu_pages
        .saturating_mul(PAGE)
        .saturating_add(valloc_gpu)
        .saturating_add(wc)
        .min(gpu_optimal);
    let title_used = phys_pages
        .saturating_mul(PAGE)
        .saturating_add(valloc_total)
        .saturating_add(wc)
        .saturating_add(default_bytes);
    let peak = TITLE_USED_PEAK.fetch_max(title_used, Ordering::Relaxed).max(title_used);
    let base = WorkingSet {
        title_limit,
        title_used,
        tools_limit: 0,
        tools_used: 0,
        stack_used: 0,
        physical_pages: phys_pages.min(u32::MAX as usize) as u32,
        gpu_optimal_limit: gpu_optimal,
        gpu_optimal_used: gpu_opt_used,
        tools_gpu_optimal_limit: 0,
        tools_gpu_optimal_used: 0,
        kernel_pool_used: 0,
        kernel_pool_limit: 0,
    };
    static ASKED: AtomicU64 = AtomicU64::new(0);
    let asked = ASKED.fetch_add(1, Ordering::Relaxed);
    if asked.is_multiple_of(1024) {
        tracing::debug!(
            asked = asked + 1,
            which = format_args!("{which:#x}"),
            gdkx = (which & WORKING_SET_GDKX_FLAG) != 0,
            limit_mb = base.title_limit >> 20,
            used_mb = base.title_used >> 20,
            peak_mb = peak >> 20,
            gpu_opt_mb = base.gpu_optimal_used >> 20,
            phys_pages = base.physical_pages,
            "title memory: the title asked how much it uses"
        );
    }
    // CRITICAL ABI SAFETY GUARD: write the trailing 40 GDKX bytes ONLY when
    // `which & 0x2000_0000 != 0` so 80-byte ERA callers are never overwritten.
    if which & WORKING_SET_GDKX_FLAG != 0 {
        let gdkx = WorkingSetGdkx {
            base,
            direct_storage_used: 0,
            frame_preserve_buffer_size: 0,
            game_used_peak: peak,
            gpu_page_table_size: 0,
            cpu_page_table_size: 0,
            reserved1: [0; 2],
        };
        // SAFETY: GDKX caller passed a 120-byte `XMEM_WORKING_SET_STATISTICS`.
        unsafe { out.cast::<WorkingSetGdkx>().write(gdkx) };
    } else {
        // SAFETY: ERA caller passed an 80-byte `WorkingSet`.
        unsafe { out.write(base) };
    }
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system. The other
/// transfers involve tools memory, which a retail console has none of.
pub extern "system" fn XMemTransferMemory(kind: u32, size: usize) -> BOOL {
    const TITLE_TO_SYSTEM: u32 = 0;
    tracing::debug!(kind, size, "XMemTransferMemory: called");
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else {
        return 0;
    };
    let standard = larp_gpu::console::current().title_memory().1;
    let moved = kind == TITLE_TO_SYSTEM
        && TRANSFERRED
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |t| {
                t.checked_add(size).filter(|&t| t <= standard)
            })
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    larp_gpu::regions::mapped_pages_from(mapped_pages);
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

/// End of the 32-bit virtual address space.
const LOW_END: usize = 0xffff_ffff;

/// Pre-reserved placeholder window under 4 GiB (`(base, size)`) handed to
/// 32-bit placeholder `XMemVirtualAlloc` calls without releasing `low_room`
/// (`27-cnf-kittygasm d73298e`).
static LOW_WINDOW: Mutex<Option<(usize, usize)>> = Mutex::new(None);

fn low_window_wanted() -> usize {
    std::env::var("LARP_LOW_WINDOW_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(256)
        * MIB
}

/// Reserves a contiguous placeholder window under 4 GiB early at startup
/// (before driver DLLs/mods load) so 32-bit graphics placeholder allocations
/// can split exact slices without racing `low_room::give_up()`.
pub fn reserve_low_window() {
    let wanted = low_window_wanted();
    let mut slot = LOW_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if wanted == 0 || slot.is_some() {
        return;
    }
    let candidates = [wanted, 192 * MIB, 128 * MIB, 64 * MIB];
    let mut prev = usize::MAX;
    let mut last_error = 0u32;
    for sz in candidates {
        let size = sz.min(wanted) & !0xffff;
        if size == 0 || size >= prev {
            continue;
        }
        prev = size;
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: std::ptr::null_mut(),
            HighestEndingAddress: LOW_END as *mut c_void,
            Alignment: 2 * MIB,
        };
        let mut param = MEM_EXTENDED_PARAMETER::default();
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&raw mut req).cast();
        // SAFETY: reserving an uncommitted placeholder under 4 GiB in our own process.
        let at = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null_mut(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                &mut param,
                1,
            )
        };
        if !at.is_null() {
            *slot = Some((at as usize, size));
            tracing::info!(
                base = format_args!("{:#x}", at as usize),
                mb = size / MIB,
                "memory: 32-bit placeholder window reserved under 4 GiB (LARP_LOW_WINDOW_MB)"
            );
            return;
        }
        // SAFETY: captures error of the failing `VirtualAlloc2` before next call.
        last_error = unsafe { GetLastError() };
    }
    tracing::warn!(
        wanted_mb = wanted / MIB,
        error = last_error,
        "memory: 32-bit placeholder window under 4 GiB not reserved"
    );
    low_room::log_va_layout("low_window", last_error);
}

fn take_low_window(size: usize, align: usize) -> *mut c_void {
    if size == 0 || !size.is_multiple_of(64 << 10) {
        return std::ptr::null_mut();
    }
    let mut slot = LOW_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    let Some((base, cap)) = *slot else {
        return std::ptr::null_mut();
    };
    if size > cap || (align != 0 && !base.is_multiple_of(align)) {
        return std::ptr::null_mut();
    }
    if size == cap {
        *slot = None;
        return base as *mut c_void;
    }
    // SAFETY: `base` is our live placeholder of length `cap`, `size < cap` is 64 KiB aligned;
    // `MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER` splits `[base, base+cap)` into two placeholders.
    let ok = unsafe { VirtualFree(base as *mut c_void, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
    if ok == 0 {
        return std::ptr::null_mut();
    }
    *slot = Some((base + size, cap - size));
    base as *mut c_void
}

/// Virtual-address-only reservation under 4 GiB held before D3D12 device
/// creation so large driver mappings (e.g. AMD's `DxcCache`) cannot crowd out
/// the title's 32-bit graphics allocations. Controlled by `LARP_LOW_ROOM_MB`
/// (default `1024`, `0` disables); costs 0 bytes of physical RAM.
pub mod low_room {
    use std::ffi::c_void;
    use std::sync::Mutex;

    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_FREE, MEM_RELEASE,
        MEM_RESERVE, MEMORY_BASIC_INFORMATION, MemExtendedParameterAddressRequirements,
        PAGE_NOACCESS, VirtualAlloc, VirtualAlloc2, VirtualFree, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    use super::{LOW_END, MIB};

    static HELD: Mutex<Option<usize>> = Mutex::new(None);

    fn wanted() -> usize {
        std::env::var("LARP_LOW_ROOM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1024)
            * MIB
    }

    fn largest() -> (usize, usize) {
        let mut at = 0x1_0000usize;
        let mut best = (0, 0);
        while at < LOW_END {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: querying our own process address space into `info`.
            let n = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            if n == 0 || info.RegionSize == 0 {
                break;
            }
            let size = info.RegionSize.min(LOW_END + 1 - at);
            if info.State == MEM_FREE && size > best.1 {
                best = (at, size);
            }
            at += info.RegionSize;
        }
        best
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct LowVaRegion {
        pub(super) base: usize,
        pub(super) size: usize,
        pub(super) state: u32,
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct LowVaSummary {
        pub(super) free_bytes: usize,
        pub(super) reserved_bytes: usize,
        pub(super) committed_bytes: usize,
        pub(super) top_free: Vec<(usize, usize)>,
        pub(super) top_used: Vec<(usize, usize, u32)>,
    }

    pub(super) fn summarize_low_va_regions(regions: &[LowVaRegion], limit: usize) -> LowVaSummary {
        let mut free_bytes = 0usize;
        let mut reserved_bytes = 0usize;
        let mut committed_bytes = 0usize;
        let mut free_runs = Vec::new();
        let mut used_runs = Vec::new();
        for &r in regions {
            match r.state {
                MEM_FREE => {
                    free_bytes = free_bytes.saturating_add(r.size);
                    free_runs.push((r.base, r.size));
                }
                MEM_RESERVE => {
                    reserved_bytes = reserved_bytes.saturating_add(r.size);
                    used_runs.push((r.base, r.size, r.state));
                }
                MEM_COMMIT => {
                    committed_bytes = committed_bytes.saturating_add(r.size);
                    used_runs.push((r.base, r.size, r.state));
                }
                _ => {}
            }
        }
        free_runs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        used_runs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        free_runs.truncate(limit);
        used_runs.truncate(limit);
        LowVaSummary {
            free_bytes,
            reserved_bytes,
            committed_bytes,
            top_free: free_runs,
            top_used: used_runs,
        }
    }

    /// Summarizes and formats `< 4 GiB` virtual address space regions for
    /// diagnostic logging when low-window reservation fails.
    pub(super) fn format_low_va_layout(
        regions: &[LowVaRegion],
        limit: usize,
    ) -> (LowVaSummary, String, String) {
        let s = summarize_low_va_regions(regions, limit);
        let fmt_free = if s.top_free.is_empty() {
            "none".to_string()
        } else {
            s.top_free
                .iter()
                .map(|(b, sz)| format!("{b:#x}:{}MiB", sz / MIB))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let fmt_used = if s.top_used.is_empty() {
            "none".to_string()
        } else {
            s.top_used
                .iter()
                .map(|(b, sz, st)| {
                    let kind = if *st == MEM_COMMIT { "commit" } else { "reserve" };
                    format!("{b:#x}:{}MiB({kind})", sz / MIB)
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        (s, fmt_free, fmt_used)
    }

    /// Dumps `< 4 GiB` virtual address space layout via `VirtualQuery` to aid
    /// diagnosis when reserving the 32-bit placeholder window fails.
    pub(crate) fn log_va_layout(caller: &str, error: u32) {
        let mut regions = Vec::new();
        let mut at = 0x1_0000usize;
        while at < LOW_END {
            let mut info = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: querying our own process address space into `info`.
            let n = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
            if n == 0 || info.RegionSize == 0 {
                break;
            }
            let size = info.RegionSize.min(LOW_END.saturating_sub(at).saturating_add(1));
            regions.push(LowVaRegion {
                base: at,
                size,
                state: info.State,
            });
            at = at.saturating_add(info.RegionSize);
        }
        let (s, fmt_free, fmt_used) = format_low_va_layout(&regions, 5);
        tracing::warn!(
            caller,
            error,
            free_mb = s.free_bytes / MIB,
            reserved_mb = s.reserved_bytes / MIB,
            committed_mb = s.committed_bytes / MIB,
            top_free = %fmt_free,
            top_used = %fmt_used,
            "memory: <4 GiB VA layout snapshot"
        );
    }

    /// Reserves the largest free VA run under 4 GiB, up to `LARP_LOW_ROOM_MB`,
    /// falling back through `[512, 384, 256, 128, 64]` MiB via `VirtualAlloc2`
    /// if the largest contiguous gap is contested (`27-cnf-kittygasm d73298e`).
    pub fn hold() {
        let wanted = wanted();
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        if wanted == 0 || held.is_some() {
            return;
        }
        let (start, free) = largest();
        let base = (start + 0xffff) & !0xffff;
        let size = free.saturating_sub(base - start).min(wanted) & !0xffff;
        if size != 0 {
            // SAFETY: reserving a free VA range in our own process (no physical commit).
            let at = unsafe { VirtualAlloc(base as *const c_void, size, MEM_RESERVE, PAGE_NOACCESS) };
            if !at.is_null() {
                *held = Some(at as usize);
                tracing::info!(
                    base = format_args!("{:#x}", at as usize),
                    mb = size / MIB,
                    "memory: room under 4 GiB held for 32-bit graphics memory (LARP_LOW_ROOM_MB)"
                );
                return;
            }
        }
        let ladder = [512 * MIB, 384 * MIB, 256 * MIB, 128 * MIB, 64 * MIB];
        for cand in ladder {
            let sz = cand.min(wanted) & !0xffff;
            if sz == 0 {
                continue;
            }
            let mut req = MEM_ADDRESS_REQUIREMENTS {
                LowestStartingAddress: std::ptr::null_mut(),
                HighestEndingAddress: LOW_END as *mut c_void,
                Alignment: 0,
            };
            let mut param = MEM_EXTENDED_PARAMETER::default();
            param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
            param.Anonymous2.Pointer = (&raw mut req).cast();
            // SAFETY: reserving an uncommitted VA cushion under 4 GiB in our own process.
            let at = unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null_mut(),
                    sz,
                    MEM_RESERVE,
                    PAGE_NOACCESS,
                    &mut param,
                    1,
                )
            };
            if !at.is_null() {
                *held = Some(at as usize);
                tracing::info!(
                    base = format_args!("{:#x}", at as usize),
                    mb = sz / MIB,
                    "memory: room under 4 GiB held via fallback ladder for 32-bit graphics memory"
                );
                return;
            }
        }
        // SAFETY: no arguments.
        let error = unsafe { windows_sys::Win32::Foundation::GetLastError() };
        tracing::warn!(
            error,
            base = format_args!("{base:#x}"),
            mb = size / MIB,
            "memory: room under 4 GiB not held"
        );
        log_va_layout("low_room", error);
    }

    /// Releases the held reservation for a 32-bit allocation retry.
    pub(crate) fn give_up() -> bool {
        let Some(base) = HELD.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return false;
        };
        // SAFETY: our own reservation, released whole.
        unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        tracing::info!("memory: room under 4 GiB given up to a 32-bit request");
        true
    }
}

/// Virtual-address window reserved strictly across AMD D3D12 device
/// initialization so an oversized driver reservation near 8 GiB lands above
/// 128 GiB instead of crowding out the title's 24 GiB VA range.
///
/// Start is `8 GiB + 16 MiB` (`0x2_0100_0000`), end is `128 GiB` (`1 << 37`).
#[cfg(target_pointer_width = "64")]
pub const HIGH_VA_INIT_START: usize = (8usize << 30) + (16usize << 20);
#[cfg(target_pointer_width = "64")]
pub const HIGH_VA_INIT_END: usize = 1usize << 37;
#[cfg(target_pointer_width = "64")]
pub const HIGH_VA_INIT_CHUNK_MAX: usize = 8usize << 30;
#[cfg(target_pointer_width = "64")]
const HIGH_VA_GRANULARITY: usize = 64 << 10;

/// Free/occupied region snapshot fed into [`plan_high_va_chunks`].
#[cfg(target_pointer_width = "64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HighVaRegion {
    pub base: usize,
    pub size: usize,
    pub is_free: bool,
}

/// Computes non-overlapping, 64 KiB-aligned chunks within `[start, end)` from
/// free regions, splitting spans larger than `max_chunk` (`0` = unchunked).
#[cfg(target_pointer_width = "64")]
pub fn plan_high_va_chunks(
    regions: &[HighVaRegion],
    start: usize,
    end: usize,
    max_chunk: usize,
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if start >= end {
        return out;
    }
    let align_mask = HIGH_VA_GRANULARITY - 1;
    let max_step = if max_chunk == 0 {
        usize::MAX
    } else {
        max_chunk & !align_mask
    };
    if max_step == 0 {
        return out;
    }
    for r in regions {
        if !r.is_free || r.size == 0 {
            continue;
        }
        let raw_lo = r.base.max(start);
        let raw_hi = r.base.saturating_add(r.size).min(end);
        let Some(lo_padded) = raw_lo.checked_add(align_mask) else {
            continue;
        };
        let lo = lo_padded & !align_mask;
        let hi = raw_hi & !align_mask;
        if lo >= hi {
            continue;
        }
        let mut cur = lo;
        while cur < hi {
            let len = (hi - cur).min(max_step);
            out.push((cur, len));
            cur = cur.saturating_add(len);
        }
    }
    out
}

#[cfg(all(windows, target_pointer_width = "64"))]
fn win32_release_high_va(base: usize) {
    // SAFETY: `base` is an exact base returned by `VirtualAlloc(..., MEM_RESERVE, ...)`.
    let ok = unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
    if ok == 0 {
        let error = unsafe { GetLastError() };
        tracing::warn!(
            base = format_args!("{base:#x}"),
            error,
            "xmem: failed to release high VA init chunk"
        );
    }
}

#[cfg(not(all(windows, target_pointer_width = "64")))]
fn noop_release_high_va(_base: usize) {}

/// RAII guard holding uncommitted `MEM_RESERVE | PAGE_NOACCESS` chunks across
/// `[HIGH_VA_INIT_START, HIGH_VA_INIT_END)` during AMD D3D12 device init and
/// releasing every allocated chunk via `VirtualFree(MEM_RELEASE)` on `Drop`.
pub struct HighVaInitGuard {
    chunks: Vec<(usize, usize)>,
    failed_chunks: usize,
    release: fn(usize),
}

impl std::fmt::Debug for HighVaInitGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HighVaInitGuard")
            .field("chunks", &self.chunks.len())
            .field("reserved_bytes", &self.reserved_bytes())
            .field("failed_chunks", &self.failed_chunks)
            .finish()
    }
}

impl HighVaInitGuard {
    fn empty() -> Self {
        #[cfg(all(windows, target_pointer_width = "64"))]
        let release = win32_release_high_va;
        #[cfg(not(all(windows, target_pointer_width = "64")))]
        let release = noop_release_high_va;
        Self {
            chunks: Vec::new(),
            failed_chunks: 0,
            release,
        }
    }

    /// Reserves `(8 GiB + 16 MiB)..128 GiB` free spans when `is_amd` is `true`
    /// on 64-bit Windows. Partial/unavailable regions are skipped cleanly.
    pub fn reserve_if_amd(is_amd: bool) -> Self {
        #[cfg(all(windows, target_pointer_width = "64"))]
        {
            if !is_amd {
                return Self::empty();
            }
            let regions = query_high_va_regions(HIGH_VA_INIT_START, HIGH_VA_INIT_END);
            let planned = plan_high_va_chunks(
                &regions,
                HIGH_VA_INIT_START,
                HIGH_VA_INIT_END,
                HIGH_VA_INIT_CHUNK_MAX,
            );
            let guard = Self::reserve_planned_with(
                &planned,
                |base, len| {
                    // SAFETY: uncommitted VA reservation only (0 bytes physical commit);
                    // released by `win32_release_high_va` on `Drop`.
                    let at = unsafe {
                        VirtualAlloc(base as *const c_void, len, MEM_RESERVE, PAGE_NOACCESS)
                    };
                    (!at.is_null()).then_some(at as usize)
                },
                win32_release_high_va,
            );
            tracing::info!(
                range_start = format_args!("{HIGH_VA_INIT_START:#x}"),
                range_end = format_args!("{HIGH_VA_INIT_END:#x}"),
                chunks = guard.chunk_count(),
                reserved_mib = guard.reserved_bytes() / MIB,
                failed_chunks = guard.failed_chunks(),
                "xmem: high VA init guard reserved across AMD D3D12 init"
            );
            guard
        }
        #[cfg(not(all(windows, target_pointer_width = "64")))]
        {
            let _ = is_amd;
            Self::empty()
        }
    }

    /// Reserves `planned` chunks using injectable alloc/release callbacks so
    /// partial failures and RAII cleanup can be unit-tested deterministically.
    pub fn reserve_planned_with(
        planned: &[(usize, usize)],
        mut alloc: impl FnMut(usize, usize) -> Option<usize>,
        release: fn(usize),
    ) -> Self {
        let mut chunks = Vec::with_capacity(planned.len());
        let mut failed_chunks = 0usize;
        for &(base, len) in planned {
            if len == 0 {
                continue;
            }
            match alloc(base, len) {
                Some(got) => chunks.push((got, len)),
                None => failed_chunks += 1,
            }
        }
        Self {
            chunks,
            failed_chunks,
            release,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.chunks.is_empty()
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn reserved_bytes(&self) -> usize {
        self.chunks.iter().fold(0usize, |acc, &(_, len)| acc.saturating_add(len))
    }

    pub fn failed_chunks(&self) -> usize {
        self.failed_chunks
    }
}

impl Drop for HighVaInitGuard {
    fn drop(&mut self) {
        if self.chunks.is_empty() {
            return;
        }
        let released_chunks = self.chunks.len();
        let released_bytes = self.reserved_bytes();
        for (base, _) in self.chunks.drain(..) {
            (self.release)(base);
        }
        #[cfg(all(windows, target_pointer_width = "64"))]
        if (self.release as *const ()) as usize == (win32_release_high_va as *const ()) as usize {
            tracing::info!(
                released_chunks,
                released_mib = released_bytes / MIB,
                "xmem: high VA init guard released"
            );
        }
        let _ = (released_chunks, released_bytes);
    }
}

#[cfg(all(windows, target_pointer_width = "64"))]
fn query_high_va_regions(start: usize, end: usize) -> Vec<HighVaRegion> {
    use windows_sys::Win32::System::Memory::MEM_FREE;

    let mut regions = Vec::new();
    let mut at = start;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: querying our own process address space into `info`.
        let n = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0 || info.RegionSize == 0 {
            break;
        }
        let next = at.saturating_add(info.RegionSize);
        let size = next.min(end).saturating_sub(at);
        if size > 0 {
            regions.push(HighVaRegion {
                base: at,
                size,
                is_free: info.State == MEM_FREE,
            });
        }
        if next <= at {
            break;
        }
        at = next;
    }
    regions
}

#[cfg(test)]
mod high_va_init_tests {
    use super::*;
    use std::cell::RefCell;

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn range_math_clamps_aligns_inward_skips_occupied_and_chunks() {
        assert_eq!(HIGH_VA_INIT_START, (8usize << 30) + (16usize << 20));
        assert_eq!(HIGH_VA_INIT_END, 1usize << 37);
        assert_eq!(HIGH_VA_INIT_CHUNK_MAX, 8usize << 30);

        let g = HIGH_VA_GRANULARITY;
        let regions = [
            // Partially before start, ends unaligned inside window -> aligned inward.
            HighVaRegion {
                base: HIGH_VA_INIT_START - 0x4000,
                size: 0x4000 + (3 * g) + 0x1234,
                is_free: true,
            },
            // Occupied region -> skipped.
            HighVaRegion {
                base: HIGH_VA_INIT_START + (4 * g),
                size: 16 * MIB,
                is_free: false,
            },
            // Too small after inward alignment -> skipped.
            HighVaRegion {
                base: HIGH_VA_INIT_START + 32 * MIB + 0x1000,
                size: g - 0x1000,
                is_free: true,
            },
            // Large span requiring splitting across max_chunk = 8 GiB.
            HighVaRegion {
                base: HIGH_VA_INIT_START + 64 * MIB,
                size: 18usize << 30,
                is_free: true,
            },
            // Span extending past end -> clamped to HIGH_VA_INIT_END.
            HighVaRegion {
                base: HIGH_VA_INIT_END - 2 * g,
                size: 8 * g,
                is_free: true,
            },
        ];

        let chunks = plan_high_va_chunks(
            &regions,
            HIGH_VA_INIT_START,
            HIGH_VA_INIT_END,
            HIGH_VA_INIT_CHUNK_MAX,
        );
        assert_eq!(
            chunks,
            vec![
                (HIGH_VA_INIT_START, 3 * g),
                (HIGH_VA_INIT_START + 64 * MIB, 8usize << 30),
                (HIGH_VA_INIT_START + 64 * MIB + (8usize << 30), 8usize << 30),
                (HIGH_VA_INIT_START + 64 * MIB + (16usize << 30), 2usize << 30),
                (HIGH_VA_INIT_END - 2 * g, 2 * g),
            ]
        );
        assert!(chunks.iter().all(|&(b, l)| b % g == 0 && l % g == 0));
        assert!(plan_high_va_chunks(&regions, HIGH_VA_INIT_END, HIGH_VA_INIT_START, 0).is_empty());
        // Overflowing region end saturates cleanly.
        let tail = [HighVaRegion {
            base: usize::MAX - 0x1000,
            size: 0x10_0000,
            is_free: true,
        }];
        assert!(plan_high_va_chunks(&tail, HIGH_VA_INIT_START, HIGH_VA_INIT_END, 0).is_empty());
    }

    #[test]
    fn guard_handles_partial_failure_and_releases_exact_allocated_chunks_on_drop() {
        thread_local! {
            static RELEASED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        }
        fn record_release(base: usize) {
            RELEASED.with(|v| v.borrow_mut().push(base));
        }
        RELEASED.with(|v| v.borrow_mut().clear());

        let planned = [(0x1000_0000usize, 0x20000), (0x2000_0000, 0x30000), (0x3000_0000, 0x40000)];
        let guard = HighVaInitGuard::reserve_planned_with(
            &planned,
            |base, _len| (base != 0x2000_0000).then_some(base),
            record_release,
        );
        assert!(guard.is_active());
        assert_eq!(guard.chunk_count(), 2);
        assert_eq!(guard.reserved_bytes(), 0x60000);
        assert_eq!(guard.failed_chunks(), 1);
        assert!(RELEASED.with(|v| v.borrow().is_empty()));

        drop(guard);
        assert_eq!(
            RELEASED.with(|v| v.borrow().clone()),
            vec![0x1000_0000, 0x3000_0000]
        );

        let inactive = HighVaInitGuard::reserve_if_amd(false);
        assert!(!inactive.is_active());
        assert_eq!(inactive.chunk_count(), 0);
        assert_eq!(inactive.reserved_bytes(), 0);
    }

    #[cfg(all(windows, target_pointer_width = "64"))]
    #[test]
    fn guard_win32_reserve_and_release_round_trip() {
        use windows_sys::Win32::System::Memory::MEM_FREE;

        let probe_size = 256 * 1024usize;
        // SAFETY: obtain a fresh free aligned range inside our process and release it before re-reserving.
        let probe = unsafe {
            VirtualAlloc(std::ptr::null(), probe_size, MEM_RESERVE, PAGE_NOACCESS)
        };
        assert!(!probe.is_null());
        let base = probe as usize;
        unsafe { assert_ne!(VirtualFree(probe, 0, MEM_RELEASE), 0) };

        let guard = HighVaInitGuard::reserve_planned_with(
            &[(base, probe_size)],
            |b, l| {
                let at = unsafe { VirtualAlloc(b as *const c_void, l, MEM_RESERVE, PAGE_NOACCESS) };
                (!at.is_null()).then_some(at as usize)
            },
            win32_release_high_va,
        );
        assert_eq!(guard.chunk_count(), 1);
        assert_eq!(guard.reserved_bytes(), probe_size);
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        assert_ne!(
            unsafe { VirtualQuery(base as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) },
            0
        );
        assert_eq!(mbi.State, MEM_RESERVE);

        drop(guard);
        assert_ne!(
            unsafe { VirtualQuery(base as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) },
            0
        );
        assert_eq!(mbi.State, MEM_FREE);
    }
}

#[cfg(test)]
mod working_set_tests {
    use super::*;

    /// Serializes tests that mutate process-global `XMem` page-table / reservation state.
    static XMEM_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn working_set_respects_era_80b_and_gdkx_120b_abi_and_tracks_allocs() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Guard against any 80-byte ERA overwrite using a 120-byte buffer with canary bytes.
        let mut buf = [0xA5u8; 120];
        let ok = XMemGetWorkingSetStatistics(1, buf.as_mut_ptr().cast::<WorkingSet>());
        assert_eq!(ok, 1);
        assert!(
            buf[80..120].iter().all(|&b| b == 0xA5),
            "ERA call (which=1) must NEVER touch bytes 80..120"
        );

        // Allocate 2 GPU-optimal physical pages (128 KiB) + 64 KiB XMemVirtualAlloc.
        let mut count = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(XMemAllocatePhysicalPages(0x280, &mut count, pages.as_mut_ptr()), 1);
        let va = XMemVirtualAlloc(std::ptr::null_mut(), 64 * 1024, MEM_RESERVE | MEM_COMMIT, GRAPHICS | GPU_OPTIMAL_BIT, PAGE_READWRITE);
        assert!(!va.is_null());

        let mut gdkx = WorkingSetGdkx::default();
        assert_eq!(
            XMemGetWorkingSetStatistics(0x2000_001F, (&raw mut gdkx).cast::<WorkingSet>()),
            1
        );
        assert!(gdkx.base.physical_pages >= 2);
        assert!(gdkx.base.title_used >= 3 * 64 * 1024);
        assert!(gdkx.base.gpu_optimal_used >= 3 * 64 * 1024);
        assert!(gdkx.game_used_peak >= gdkx.base.title_used);

        let before_free_used = gdkx.base.title_used;
        let before_free_peak = gdkx.game_used_peak;

        // Free physical pages and release the VA directly via Win32 VirtualFree.
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        // SAFETY: releasing our own allocation from above.
        unsafe { VirtualFree(va, 0, MEM_RELEASE) };
        sweep_valloc_regions(true);

        let mut after = WorkingSetGdkx::default();
        assert_eq!(
            XMemGetWorkingSetStatistics(0x2000_001F, (&raw mut after).cast::<WorkingSet>()),
            1
        );
        assert!(
            after.base.title_used <= before_free_used.saturating_sub(3 * 64 * 1024),
            "freed physical pages and VirtualFree region must be pruned from title_used"
        );
        assert!(
            after.game_used_peak >= before_free_peak,
            "peak must stay monotonic after frees"
        );
    }

    #[test]
    fn sweep_valloc_regions_releases_lock_during_query_and_checks_generation() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Real committed pages keep concurrent tests' `VirtualQueryEx` sweeps from dropping them.
        // SAFETY: private committed test pages released at the end of the test.
        let p_reused = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        let p_stale = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        let p_untracked = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) };
        assert!(!p_reused.is_null() && !p_stale.is_null() && !p_untracked.is_null());
        let (reused, stale, untracked) = (p_reused as usize, p_stale as usize, p_untracked as usize);

        track_valloc_commit(reused, 4096, true);
        track_valloc_commit(stale, 4096, false);
        track_valloc_commit(untracked, 4096, false);

        sweep_valloc_regions_with(true, |base| {
            if base == reused {
                // Re-acquiring `VALLOC_REGIONS` inside the query proves the lock is not held,
                // and re-tracking at the same VA bumps the generation so prune skips it.
                track_valloc_commit(reused, 4096, true);
                false
            } else if base == stale {
                false
            } else if base == untracked {
                untrack_valloc_commit(untracked);
                false
            } else {
                true
            }
        });

        {
            let regions = VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner());
            assert!(regions.contains_key(&reused), "reused VA with newer generation must stay tracked");
            assert!(!regions.contains_key(&stale), "stale VA must be pruned");
            assert!(!regions.contains_key(&untracked), "untracked VA must stay absent");
        }

        untrack_valloc_commit(reused);
        // SAFETY: freeing our own test pages above.
        unsafe {
            VirtualFree(p_reused, 0, MEM_RELEASE);
            VirtualFree(p_stale, 0, MEM_RELEASE);
            VirtualFree(p_untracked, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn placeholders_starts_at_and_ends_at_track_seeded_and_split_bounds() {
        let mut p = Placeholders::default();
        assert!(!p.starts_at(0x10_0000));
        assert!(!p.ends_at(0));
        assert!(!p.ends_at(0x10_0000));

        // Seed a 4-page reservation `[base, base + 4*PAGE)` as `XMemVirtualAlloc` does.
        let base = 0x4000_0000usize;
        p.one(base, 4 * PAGE);
        assert!(p.exact(base, 4 * PAGE));
        assert!(p.starts_at(base));
        assert!(p.ends_at(base + 4 * PAGE));
        assert!(!p.starts_at(base + PAGE));
        assert!(!p.ends_at(base + PAGE));

        // Split the first page out: `[base, base + PAGE)` and remainder `[base + PAGE, base + 4*PAGE)`.
        p.split(base, PAGE);
        assert!(p.exact(base, PAGE));
        assert!(p.exact(base + PAGE, 3 * PAGE));
        assert!(p.starts_at(base));
        assert!(p.ends_at(base + PAGE));
        assert!(p.starts_at(base + PAGE));
        assert!(p.ends_at(base + 4 * PAGE));
        assert!(!p.ends_at(base + 2 * PAGE));

        // Mapping `[base, base + PAGE)` forgets that page while keeping the remainder intact.
        p.forget(base, PAGE);
        assert!(!p.starts_at(base));
        assert!(!p.ends_at(base + PAGE));
        assert!(p.starts_at(base + PAGE));
        assert!(p.ends_at(base + 4 * PAGE));

        // Lifting `[base, base + PAGE)` restores it as an exact placeholder before joining
        // `[base, base + 2*PAGE)`: front boundary is already known (`starts_at(base)`),
        // back boundary (`base + 2*PAGE`) is not yet a boundary (`!ends_at(base + 2*PAGE)`).
        p.one(base, PAGE);
        assert!(p.starts_at(base));
        assert!(!p.ends_at(base + 2 * PAGE));

        // Split the 2nd page out and coalesce `[base, base + 2*PAGE)`: both ends are now known.
        p.split(base + PAGE, PAGE);
        assert!(p.ends_at(base + 2 * PAGE));
        p.one(base, 2 * PAGE);
        assert!(p.exact(base, 2 * PAGE));
        assert!(p.starts_at(base));
        assert!(p.ends_at(base + 2 * PAGE));
        assert!(p.starts_at(base + 2 * PAGE));
        assert!(p.ends_at(base + 4 * PAGE));
    }

    #[test]
    fn split_lock_isolates_reservations_and_keeps_pages_table_unblocked() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Reserve two distinct 64 KiB placeholder reservations via `XMemVirtualAlloc`.
        let size = 4 * PAGE;
        let a_ptr = XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        let b_ptr = XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!a_ptr.is_null());
        assert!(!b_ptr.is_null());
        let a = a_ptr as usize;
        let b = b_ptr as usize;

        let (va_a, wanted_a, va_b, wanted_b) = {
            let tbl = pages_table();
            let (va_a, wanted_a) = tbl.reservation_and_wanted(a + PAGE);
            let (va_b, wanted_b) = tbl.reservation_and_wanted(b + 2 * PAGE);
            (va_a, wanted_a, va_b, wanted_b)
        };
        assert_eq!(wanted_a, Some(1));
        assert_eq!(wanted_b, Some(2));
        assert!(!Arc::ptr_eq(&va_a, &va_b), "distinct reservations must use distinct ReservationVa locks");

        // Both reservations must be pre-seeded with their full initial placeholder bounds.
        {
            let g_a = lock_va(&va_a);
            assert!(g_a.placeholders.exact(a, size));
            assert!(g_a.placeholders.starts_at(a));
            assert!(g_a.placeholders.ends_at(a + size));
        }

        // Hold Reservation B's lock and verify:
        // 1. `XMemAllocatePhysicalPages` / `XMemFreePhysicalPages` (`PAGES` leaf lock) never block.
        // 2. `mapped_pages` on Reservation A succeeds without cross-reservation starvation.
        // 3. `mapped_pages` on Reservation B returns `false` via `try_lock()` without deadlocking.
        let guard_b = lock_va(&va_b);
        assert!(guard_b.placeholders.exact(b, size));

        let mut count = 1usize;
        let mut page = [0usize; 1];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, page.as_mut_ptr()), 1);
        assert_eq!(XMemFreePhysicalPages(1, page.as_ptr()), 1);

        let mut out_a = Vec::new();
        assert!(mapped_pages(a, a + size, &mut out_a));
        assert!(out_a.is_empty());

        let mut out_b = Vec::new();
        assert!(!mapped_pages(b, b + size, &mut out_b));
        drop(guard_b);

        let mut out_b_after = Vec::new();
        assert!(mapped_pages(b, b + size, &mut out_b_after));

        // Clean up both reservations from our test process address space and PageTable.
        {
            let mut tbl = pages_table();
            tbl.reservations.remove(&a);
            tbl.reservations.remove(&b);
        }
        // SAFETY: releasing the two unsplit placeholder reservations allocated above.
        unsafe {
            VirtualFree(a_ptr, 0, MEM_RELEASE);
            VirtualFree(b_ptr, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn reserve_low_window_splits_placeholders_under_4gib() {
        reserve_low_window();
        let initial = *LOW_WINDOW.lock().unwrap();
        let Some((base, cap)) = initial else {
            // Environment may have no contiguous >=64 MiB free range under 4 GiB.
            return;
        };
        assert!(base + cap - 1 <= LOW_END);
        assert!(cap >= 64 * MIB);
        let slice_len = 2 * MIB;
        let p1 = take_low_window(slice_len, 2 * MIB);
        assert_eq!(p1 as usize, base);
        let p2 = take_low_window(64 << 10, 0);
        assert_eq!(p2 as usize, base + slice_len);
        // Clean up the split slices and remaining window so tests stay self-contained.
        let rem = LOW_WINDOW.lock().unwrap().take();
        // SAFETY: releasing our own split placeholder slices.
        unsafe {
            assert_ne!(VirtualFree(p1, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(p2, 0, MEM_RELEASE), 0);
            if let Some((rbase, _)) = rem {
                assert_ne!(VirtualFree(rbase as *mut c_void, 0, MEM_RELEASE), 0);
            }
        }
    }

    #[test]
    fn address_32bit_placeholder_uses_coalesced_views_not_leaf() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * PAGE;
        // 64-bit placeholder keeps leaf_only == leaf_placeholders_enabled() and 1 MiB VIEW_MOST.
        let hi_ptr = XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!hi_ptr.is_null());
        let hi = hi_ptr as usize;
        // 32-bit placeholder disables leaf_only and raises coalescing limit to 16 MiB.
        let lo_ptr = XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            PAGES_64K,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_NOACCESS,
        );
        assert!(!lo_ptr.is_null());
        let lo = lo_ptr as usize;
        assert!(lo + size - 1 <= LOW_END);

        let (va_hi, va_lo) = {
            let tbl = pages_table();
            (tbl.reservation_for(hi), tbl.reservation_for(lo))
        };
        {
            let g_hi = lock_va(&va_hi);
            assert_eq!(g_hi.leaf_only, leaf_placeholders_enabled());
            assert_eq!(g_hi.view_most(), VIEW_MOST);
        }
        {
            let g_lo = lock_va(&va_lo);
            assert!(!g_lo.leaf_only);
            assert_eq!(g_lo.view_most(), SECTION_CHUNK_PAGES * PAGE);
        }

        // Map 4 contiguous physical pages one-by-one into the 32-bit reservation;
        // `map_joined` must coalesce them into ONE 256 KiB `AllocationBase` VAD.
        let mut count = 4usize;
        let mut pages = [0usize; 4];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(count, 4);
        for (i, &page) in pages.iter().enumerate() {
            let dst = (lo + i * PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(dst, 1, &page), dst);
        }
        {
            let g_lo = lock_va(&va_lo);
            assert_eq!(g_lo.views.len(), 1, "expected 4 adjacent pages coalesced into 1 view");
            assert_eq!(g_lo.views.get(&lo).map(|&(len, _)| len), Some(size));
        }
        let mut mbi = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries our own live mapped view.
        let queried = unsafe { VirtualQuery(lo as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
        assert_ne!(queried, 0);
        assert_eq!(mbi.AllocationBase as usize, lo);
        assert_eq!(mbi.RegionSize, size);

        // Clean up views, physical pages, and reservations.
        assert_eq!(XMemMapPhysicalPages(lo_ptr, 4, std::ptr::null()), lo_ptr);
        assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
        {
            let mut tbl = pages_table();
            tbl.reservations.remove(&hi);
            tbl.reservations.remove(&lo);
        }
        // SAFETY: releasing the two test reservations allocated above.
        unsafe {
            assert_ne!(VirtualFree(hi_ptr, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(lo_ptr, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn commit_limit_warnings_rate_limit_to_powers_of_two() {
        let counter = AtomicU64::new(0);
        let said: Vec<u64> = (0..20)
            .filter_map(|_| {
                let (n, say) = commit_limit_hit(&counter);
                say.then_some(n)
            })
            .collect();
        assert_eq!(said, vec![1, 2, 4, 8, 16]);
    }

    #[test]
    fn late_partial_commit_in_64k_placeholder_commits_and_rolls_back_on_error() {
        let _zlib_guard =
            super::super::dstorage::GLOBAL_ZLIB_CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * PAGE;
        let base_ptr = XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;

        // Commit the middle 2 pages `[base + PAGE, base + 3*PAGE)` via late `MEM_COMMIT`.
        let mid = (base + PAGE) as *mut c_void;
        let got = XMemVirtualAlloc(mid, 2 * PAGE, MEM_COMMIT, GRAPHICS, PAGE_READWRITE);
        assert_eq!(got, mid);
        unsafe {
            *(mid as *mut u64) = 0xCAFE_BABE_1234_5678;
            assert_eq!(*(mid as *const u64), 0xCAFE_BABE_1234_5678);
        }

        // Inject a failure on the 2nd private-span step to verify reverse-order rollback
        // restores the newly replaced gap back to a placeholder while leaving the prior
        // middle private allocation intact.
        let mut calls = 0usize;
        let fail_res = virtual_alloc_with(
            base_ptr,
            4 * PAGE,
            MEM_COMMIT,
            GRAPHICS,
            PAGE_READWRITE,
            |span, kind, prot| {
                calls += 1;
                if calls == 2 {
                    Err(larp_core::commit::ERROR_COMMITMENT_LIMIT as u32)
                } else {
                    commit_private(span, kind, prot)
                }
            },
        );
        assert!(fail_res.is_null());
        assert_eq!(
            unsafe { GetLastError() },
            larp_core::commit::ERROR_COMMITMENT_LIMIT as u32
        );
        // Middle committed data must remain intact after rollback.
        assert_eq!(unsafe { *(mid as *const u64) }, 0xCAFE_BABE_1234_5678);

        // Retry full 4-page commit cleanly now without injected failure.
        let ok = XMemVirtualAlloc(base_ptr, 4 * PAGE, MEM_COMMIT, GRAPHICS, PAGE_READWRITE);
        assert_eq!(ok, base_ptr);

        // Clean up.
        forget_range_across_reservations(base, size);
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
            let _ = VirtualFree(mid, 0, MEM_RELEASE);
            let _ = VirtualFree((base + 3 * PAGE) as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn failed_unmap_keeps_view_ownership_and_failed_run_unwinds_earlier_pages() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * PAGE;
        let base_ptr = XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;

        let mut count = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);

        // Fail commit on page 2 -> page 1 must be unwound cleanly so `va.views` stays empty.
        {
            let _faults = test_faults::install(
                None,
                Some(Box::new(move |at, _| at == base + PAGE)),
                None,
            );
            assert!(XMemMapPhysicalPages(base_ptr, 2, pages.as_ptr()).is_null());
        }
        let va = pages_table().reservation_for(base);
        assert!(lock_va(&va).views.is_empty(), "earlier run must be unwound on page 2 failure");

        // Map page 0 cleanly, then fail `UnmapViewOfFile2` -> ownership stays in `va.views`.
        assert_eq!(XMemMapPhysicalPages(base_ptr, 1, &pages[0]), base_ptr);
        {
            let _faults = test_faults::install(
                None,
                None,
                Some(Box::new(move |at, _| at == base)),
            );
            assert!(XMemMapPhysicalPages(base_ptr, 1, std::ptr::null()).is_null());
        }
        assert!(lock_va(&va).views.contains_key(&base), "failed unmap must preserve view ownership");

        // Clean unmap + free.
        assert_eq!(XMemMapPhysicalPages(base_ptr, 1, std::ptr::null()), base_ptr);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
        forget_range_across_reservations(base, size);
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
            let _ = VirtualFree((base + PAGE) as *mut c_void, 0, MEM_RELEASE);
        }
    }

    fn s15_write_is_seen(at: usize, value: u64) {
        let protection = query_region(at).unwrap().Protect;
        let refreshed = larp_gpu::title_memory_refreshed(at, PAGE).expect("mapped view");
        if protection == PAGE_READWRITE {
            assert!(!refreshed.is_empty(), "{at:#x}: writable, yet treated as unwritten");
        }
        assert_eq!(
            query_region(at).unwrap().Protect,
            windows_sys::Win32::System::Memory::PAGE_READONLY
        );
        // SAFETY: mapped test view; write-guard fault handler opens it to RW.
        unsafe { (at as *mut u64).write_volatile(value) };
        assert!(
            !larp_gpu::title_memory_refreshed(at, PAGE)
                .expect("mapped view")
                .is_empty(),
            "{at:#x}: write after guard reset was not seen"
        );
    }

    fn s15_read_only_without_note(at: usize) -> bool {
        query_region(at).unwrap().Protect == windows_sys::Win32::System::Memory::PAGE_READONLY
            && !larp_gpu::title_memory_refreshed(at, PAGE)
                .expect("mapped view")
                .is_empty()
    }

    #[test]
    fn guard_armed_while_view_unmaps_does_not_outlive_it() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * PAGE;
        // Use a coalesced (non-leaf) 32-bit reservation so mapping/unmapping page 1
        // lifts, rejoins, and cuts the view covering `base` as asserted below.
        let base_ptr = XMemVirtualAlloc(
            std::ptr::null_mut(),
            size,
            PAGES_64K,
            GRAPHICS | ADDRESS_32BIT,
            PAGE_NOACCESS,
        );
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        let (mut count, mut p) = (2usize, [0usize; 2]);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, p.as_mut_ptr()), 1);
        assert_eq!(
            XMemMapPhysicalPages(base as *mut c_void, 1, &p[0]) as usize,
            base
        );
        let armed = std::rc::Rc::new(std::cell::Cell::new(0usize));
        let seen = armed.clone();
        let hook = test_faults::between(
            move |at, _| {
                larp_gpu::title_memory_refreshed(at, PAGE);
                if at == base && query_region(at).unwrap().Protect != PAGE_READWRITE {
                    seen.set(seen.get() + 1);
                }
            },
            |_, _| {},
        );
        // Lifted and rejoined with page 1.
        assert_eq!(
            XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, &p[1]) as usize,
            base + PAGE
        );
        assert_eq!(armed.get(), 1, "refresh did not guard the view before unmap");
        s15_write_is_seen(base, 1);
        // Cut again when page 1 unmaps.
        assert_eq!(
            XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, std::ptr::null()) as usize,
            base + PAGE
        );
        assert_eq!(armed.get(), 2, "refresh did not guard the view before cut");
        s15_write_is_seen(base, 2);
        drop(hook);
        assert_eq!(
            XMemMapPhysicalPages(base as *mut c_void, 1, std::ptr::null()) as usize,
            base
        );
        assert_eq!(XMemFreePhysicalPages(2, p.as_ptr()), 1);
        forget_range_across_reservations(base, size);
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn guard_armed_on_new_view_before_notice_leaves_no_page_read_only() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * PAGE;
        let base_ptr =
            XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        let (mut count, mut p) = (3usize, [0usize; 3]);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, p.as_mut_ptr()), 1);
        for pages in [1usize, 3] {
            let armed = std::rc::Rc::new(std::cell::Cell::new(0usize));
            let seen = armed.clone();
            let hook = test_faults::between(
                |_, _| {},
                move |at, len| {
                    larp_gpu::title_memory_refreshed(at, len);
                    seen.set(
                        seen.get()
                            + usize::from(query_region(at).unwrap().Protect != PAGE_READWRITE),
                    );
                },
            );
            assert_eq!(
                XMemMapPhysicalPages(base as *mut c_void, pages, p.as_ptr()) as usize,
                base
            );
            assert!(armed.get() > 0, "refresh did not guard the newly mapped view");
            for k in 0..pages {
                assert!(!s15_read_only_without_note(base + k * PAGE), "page {k} of {pages}");
                s15_write_is_seen(base + k * PAGE, k as u64);
            }
            drop(hook);
            assert_eq!(
                XMemMapPhysicalPages(base as *mut c_void, pages, std::ptr::null()) as usize,
                base
            );
        }
        assert_eq!(XMemFreePhysicalPages(3, p.as_ptr()), 1);
        forget_range_across_reservations(base, size);
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn view_whose_unmap_fails_is_writable_again() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * PAGE;
        let base_ptr =
            XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        let (mut count, mut p) = (2usize, [0usize; 2]);
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, p.as_mut_ptr()), 1);
        for lifted in [false, true] {
            assert_eq!(
                XMemMapPhysicalPages(base as *mut c_void, 1, &p[0]) as usize,
                base
            );
            larp_gpu::title_memory_refreshed(base, PAGE);
            assert_ne!(
                query_region(base).unwrap().Protect,
                PAGE_READWRITE,
                "refresh did not guard the view"
            );
            let fault = test_faults::install(None, None, Some(Box::new(move |at, _| at == base)));
            if lifted {
                assert_eq!(
                    XMemMapPhysicalPages((base + PAGE) as *mut c_void, 1, &p[1]) as usize,
                    base + PAGE
                );
            } else {
                assert!(XMemMapPhysicalPages(base as *mut c_void, 1, std::ptr::null()).is_null());
            }
            drop(fault);
            assert!(!s15_read_only_without_note(base), "lifted: {lifted}");
            s15_write_is_seen(base, 1);
            assert_eq!(
                XMemMapPhysicalPages(base as *mut c_void, 2, std::ptr::null()) as usize,
                base
            );
        }
        assert_eq!(XMemFreePhysicalPages(2, p.as_ptr()), 1);
        forget_range_across_reservations(base, size);
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn large_pages_mode_parsing_and_eligibility() {
        assert_eq!(parse_large_pages_mode(None), Some(LargePagesMode::Auto));
        assert_eq!(parse_large_pages_mode(Some("")), Some(LargePagesMode::Auto));
        assert_eq!(parse_large_pages_mode(Some(" Auto ")), Some(LargePagesMode::Auto));
        for v in ["1", "on", "ON", "true", "yes"] {
            assert_eq!(parse_large_pages_mode(Some(v)), Some(LargePagesMode::On));
        }
        for v in ["0", "off", "OFF", "false", "no"] {
            assert_eq!(parse_large_pages_mode(Some(v)), Some(LargePagesMode::Off));
        }
        assert_eq!(parse_large_pages_mode(Some("bogus")), None);

        let rw_commit_2m = PAGES_2M | MEM_RESERVE | MEM_COMMIT;
        // Eligible: null base, >= 2 MiB & 2 MiB-multiple, PAGES_2M, RESERVE|COMMIT, PAGE_READWRITE (with or without GPU bits).
        assert!(is_large_page_eligible(0, 2 * MIB, rw_commit_2m, PAGE_READWRITE, false));
        assert!(is_large_page_eligible(0, 64 * MIB, rw_commit_2m, 0x22004, false));

        // Ineligible cases:
        assert!(!is_large_page_eligible(0x1_0000_0000, 2 * MIB, rw_commit_2m, PAGE_READWRITE, false)); // fixed base
        assert!(!is_large_page_eligible(0, 2 * MIB, rw_commit_2m, PAGE_READWRITE, true)); // on_demand (wcdemand)
        assert!(!is_large_page_eligible(0, 0, rw_commit_2m, PAGE_READWRITE, false)); // zero size
        assert!(!is_large_page_eligible(0, PAGE, rw_commit_2m, PAGE_READWRITE, false)); // < 2 MiB
        assert!(!is_large_page_eligible(0, 3 * MIB, rw_commit_2m, PAGE_READWRITE, false)); // not 2 MiB-multiple
        assert!(!is_large_page_eligible(0, 2 * MIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, false)); // no PAGES_2M
        assert!(!is_large_page_contiguous_heap_eligible(LargePagesMode::Auto, 0, 2 * MIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, false));
        assert!(is_large_page_contiguous_heap_eligible(LargePagesMode::On, 0, 2 * MIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, false));
        assert!(!is_large_page_contiguous_heap_eligible(LargePagesMode::On, 0, 3 * MIB, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, false));
        let ext = make_nonpaged_large_param();
        assert_eq!(ext.Anonymous1._bitfield, 5); // MemExtendedParameterAttributeFlags
        assert_eq!(unsafe { ext.Anonymous2.ULong64 }, 0x8); // MEM_EXTENDED_PARAMETER_NONPAGED_LARGE
        assert!(!is_large_page_eligible(0, 2 * MIB, PAGES_64K | MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, false)); // 64 KiB AWE
        assert!(!is_large_page_eligible(0, 2 * MIB, PAGES_2M | MEM_RESERVE, PAGE_READWRITE, false)); // reserve-only
        assert!(!is_large_page_eligible(0, 2 * MIB, PAGES_2M | MEM_COMMIT, PAGE_READWRITE, false)); // commit-only
        assert!(!is_large_page_eligible(0, 2 * MIB, rw_commit_2m | MEM_WRITE_WATCH, PAGE_READWRITE, false));
        assert!(!is_large_page_eligible(0, 2 * MIB, rw_commit_2m | MEM_RESERVE_PLACEHOLDER, PAGE_READWRITE, false));
        assert!(!is_large_page_eligible(0, 2 * MIB, rw_commit_2m | MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, false));
        assert!(!is_large_page_eligible(0, 2 * MIB, rw_commit_2m, PAGE_NOACCESS, false));
        assert!(!is_large_page_eligible(0, 2 * MIB, rw_commit_2m, PAGE_READWRITE | 0x100, false)); // PAGE_GUARD

        // V7-E6c: SEC_LARGE_PAGES strictly permits only whole 2 MiB contiguous non-placeholder SEC_COMMIT mappings.
        assert!(sec_large_pages_eligible(2 * MIB, SEC_COMMIT, false, false));
        assert!(sec_large_pages_eligible(8 * MIB, SEC_COMMIT, false, false));
        assert!(!sec_large_pages_eligible(2 * MIB, SEC_RESERVE, false, false)); // SEC_RESERVE forbidden
        assert!(!sec_large_pages_eligible(2 * MIB, SEC_COMMIT, true, false)); // placeholder forbidden
        assert!(!sec_large_pages_eligible(2 * MIB, SEC_COMMIT, false, true)); // 64 KiB slice forbidden
        assert!(!sec_large_pages_eligible(3 * MIB, SEC_COMMIT, false, false)); // non-2 MiB multiple
        assert!(!sec_large_pages_eligible(PAGE, SEC_COMMIT, false, false)); // < 2 MiB
        assert!(!sec_large_pages_eligible(0, SEC_COMMIT, false, false)); // zero size
        let (sec_h, _used_lp) = create_file_mapping_2mb_safe(2 * MIB, SEC_COMMIT, false, false);
        assert!(!sec_h.is_null(), "2 MiB safe section must succeed (large page or 4 KiB fallback)");
        unsafe { CloseHandle(sec_h) };
        let (slice_h, slice_lp) = create_file_mapping_2mb_safe(2 * MIB, SEC_COMMIT, false, true);
        assert!(!slice_h.is_null() && !slice_lp, "64 KiB slice must never use SEC_LARGE_PAGES");
        unsafe { CloseHandle(slice_h) };

        // End-to-end allocation with PAGES_2M succeeds cleanly (large pages if held, else 4 KiB fallback).
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let p = XMemVirtualAlloc(std::ptr::null_mut(), 2 * MIB, rw_commit_2m, GRAPHICS, PAGE_READWRITE);
        assert!(!p.is_null());
        assert_eq!((p as usize) % (2 * MIB), 0);
        // SAFETY: freshly committed 2 MiB region of ours.
        unsafe {
            *(p as *mut u64) = 0xDEAD_BEEF_1234_5678;
            assert_eq!(*(p as *const u64), 0xDEAD_BEEF_1234_5678);
            untrack_valloc_commit(p as usize);
            assert_ne!(VirtualFree(p, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn bulk_unmap_coalesces_fragmented_placeholders_and_allows_remap() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let n = COALESCE_UNMAP_MIN_PAGES;
        let size = n * PAGE;
        let base_ptr = XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;

        let mut count = n;
        let mut pages = vec![0usize; n];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(XMemMapPhysicalPages(base_ptr, n, pages.as_ptr()), base_ptr);

        // Bulk unmap of 32 pages collapses all fragmented 64 KiB placeholders into 1 2 MiB placeholder.
        assert_eq!(XMemMapPhysicalPages(base_ptr, n, std::ptr::null()), base_ptr);
        let va = pages_table().reservation_for(base);
        assert!(lock_va(&va).placeholders.exact(base, size));
        let region = allocation_region(base).expect("coalesced placeholder region");
        assert_eq!(region.AllocationBase as usize, base);
        assert_eq!(region.RegionSize, size);

        // Lazily re-mapping a single 64 KiB page inside the coalesced placeholder still works.
        let slot = (base + 5 * PAGE) as *mut c_void;
        assert_eq!(XMemMapPhysicalPages(slot, 1, &pages[0]), slot);
        // SAFETY: mapped committed 64 KiB page.
        unsafe {
            *(slot as *mut u64) = 0x1122_3344_5566_7788;
            assert_eq!(*(slot as *const u64), 0x1122_3344_5566_7788);
        }
        assert_eq!(XMemMapPhysicalPages(slot, 1, std::ptr::null()), slot);
        // Single-page unmap stays split (does not coalesce below COALESCE_UNMAP_MIN_PAGES).
        assert!(lock_va(&va).placeholders.exact(base + 5 * PAGE, PAGE));

        assert_eq!(XMemFreePhysicalPages(n, pages.as_ptr()), 1);
        forget_range_across_reservations(base, size);
        // SAFETY: releasing the 3 split placeholder pieces `[0..5)`, `[5..6)`, `[6..32)`.
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
            let _ = VirtualFree(slot, 0, MEM_RELEASE);
            let _ = VirtualFree((base + 6 * PAGE) as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn free_physical_pages_handles_zero_null_and_overflowing_counts() {
        assert_eq!(XMemFreePhysicalPages(0, std::ptr::null()), 1);
        assert_eq!(XMemFreePhysicalPages(1, std::ptr::null()), 0);
        let dangling = PAGE as *const usize;
        assert_eq!(XMemFreePhysicalPages(usize::MAX, dangling), 0);
        assert_eq!(XMemFreePhysicalPages(usize::MAX / PAGE + 1, dangling), 0);
    }

    #[test]
    fn map_validates_slices_before_unmap_restores_displaced_and_tracks_pending_cleanup() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let size = 4 * PAGE;
        let base_ptr = XMemVirtualAlloc(std::ptr::null_mut(), size, PAGES_64K, GRAPHICS, PAGE_NOACCESS);
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        assert!(owns_address(base));
        assert!(owns_address(base + PAGE));

        let mut count = 3usize;
        let mut pages = [0usize; 3];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);

        // Map page 0 and write a recognizable marker.
        assert_eq!(XMemMapPhysicalPages(base_ptr, 1, &pages[0]), base_ptr);
        unsafe {
            *(base as *mut u64) = 0x55AA_1234_ABCD_9876;
        }

        // Attempt to map `[pages[1], 0xDEAD_BEEF (unknown)]` over `base`: must fail
        // BEFORE unmapping `pages[0]`, leaving existing view and data completely untouched.
        let bad = [pages[1], 0xDEAD_BEEF];
        assert!(XMemMapPhysicalPages(base_ptr, 2, bad.as_ptr()).is_null());
        assert_eq!(unsafe { *(base as *const u64) }, 0x55AA_1234_ABCD_9876);

        // Overwrite `base` with `pages[1]` while injecting a one-shot commit failure on
        // `pages[1]`: `pages[0]` must be restored cleanly with its original data intact!
        {
            let mut once = true;
            let _faults = test_faults::install(
                None,
                Some(Box::new(move |at, _| {
                    if once && at == base {
                        once = false;
                        true
                    } else {
                        false
                    }
                })),
                None,
            );
            assert!(XMemMapPhysicalPages(base_ptr, 1, &pages[1]).is_null());
        }
        assert_eq!(unsafe { *(base as *const u64) }, 0x55AA_1234_ABCD_9876);

        // Unmap `base`, then fail both `commit` AND cleanup `UnmapViewOfFile2` on `pages[2]`:
        // the uncommitted view must be tracked in `pending_views` (NOT `va.views`), and a
        // subsequent unmap must retry cleanup and drain `pending_views`.
        assert_eq!(XMemMapPhysicalPages(base_ptr, 1, std::ptr::null()), base_ptr);
        {
            let _faults = test_faults::install(
                None,
                Some(Box::new(move |at, _| at == base)),
                Some(Box::new(move |at, _| at == base)),
            );
            assert!(XMemMapPhysicalPages(base_ptr, 1, &pages[2]).is_null());
        }
        let va = pages_table().reservation_for(base);
        {
            let g = lock_va(&va);
            assert!(!g.views.contains_key(&base), "uncommitted view must NOT enter va.views");
            assert_eq!(g.pending_views.get(&base), Some(&PAGE));
            assert!(!unmapped_already(&g, base, 1));
        }
        // Retry unmap cleanly now -> drains `pending_views`.
        assert_eq!(XMemMapPhysicalPages(base_ptr, 1, std::ptr::null()), base_ptr);
        assert!(lock_va(&va).pending_views.is_empty());

        assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
        forget_range_across_reservations(base, size);
        unsafe {
            let _ = VirtualFree(base_ptr, 0, MEM_RELEASE);
            let _ = VirtualFree((base + PAGE) as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn awe_mode_parsing_page_arithmetic_and_alias_guard() {
        assert_eq!(parse_awe_mode(None), Some(AweMode::Auto));
        assert_eq!(parse_awe_mode(Some("")), Some(AweMode::Auto));
        assert_eq!(parse_awe_mode(Some("auto")), Some(AweMode::Auto));
        assert_eq!(parse_awe_mode(Some("0")), Some(AweMode::Off));
        assert_eq!(parse_awe_mode(Some("off")), Some(AweMode::Off));
        assert_eq!(parse_awe_mode(Some("1")), Some(AweMode::On));
        assert_eq!(parse_awe_mode(Some("on")), Some(AweMode::On));
        assert_eq!(parse_awe_mode(Some("true")), Some(AweMode::On));
        assert_eq!(parse_awe_mode(Some("bogus")), None);

        // Strict checked page arithmetic for 2 MiB chunks (32 x 64 KiB = 512 x 4 KiB PFNs).
        assert_eq!(awe_page_span(0), None);
        assert_eq!(awe_page_span(MAX_AWE_PAGES_64K + 1), None);
        assert_eq!(awe_page_span(usize::MAX), None);
        assert_eq!(awe_page_span(1), Some((1, 16)));
        assert_eq!(awe_page_span(32), Some((1, 512)));
        assert_eq!(awe_page_span(33), Some((2, 528)));

        // PFN slicing bounds checks and double-map alias guard.
        let fake = Arc::new(AweChunk::from_fake_pfns((100..132).collect(), 2));
        assert_eq!(fake.pfns_for_page(0).unwrap().len(), 16);
        assert_eq!(fake.pfns_for_page(1).unwrap()[0], 116);
        assert!(fake.pfns_for_page(2).is_none());
        assert_eq!(awe_pfn_range(usize::MAX, 32), None);

        assert_eq!(fake.try_claim_page(0, 0x10_0000), Ok(()));
        assert_eq!(fake.try_claim_page(0, 0x10_0000), Ok(()));
        assert_eq!(fake.try_claim_page(0, 0x20_0000), Err(0x10_0000));
        fake.release_page(0, 0x20_0000); // wrong owner cannot release
        assert_eq!(fake.mapped_owner(0), Some(0x10_0000));
        fake.release_page(0, 0x10_0000);
        assert_eq!(fake.mapped_owner(0), Some(0));

        // Swap inside replacing range passes validation; aliasing outside fails.
        let s0 = AweSlice { chunk: Arc::clone(&fake), page_index: 0 };
        let s1 = AweSlice { chunk: Arc::clone(&fake), page_index: 1 };
        fake.try_claim_page(0, 0x10_0000).unwrap();
        fake.try_claim_page(1, 0x11_0000).unwrap();
        assert!(validate_awe_targets(&[(0x10_0000, s1.clone()), (0x11_0000, s0.clone())], Some((0x10_0000, 0x12_0000))).is_ok());
        assert!(validate_awe_targets(&[(0x30_0000, s0.clone()), (0x31_0000, s0.clone())], None).is_err());
        assert!(validate_awe_targets(&[(0x30_0000, s0)], None).is_err());
        fake.release_page(0, 0x10_0000);
        fake.release_page(1, 0x11_0000);

        // Direct probe must never panic regardless of whether SeLockMemoryPrivilege is held.
        let _ = probe_awe_2mb();
    }

    #[test]
    fn awe_auto_eligibility_fallback_accounting_and_free_teardown() {
        // `Off` and `Auto` stay off (avoiding GH #35 placeholder/AWE mismatch); `On` opts in.
        assert!(!awe_should_back_pages(AweMode::Off, true, false, false, 64));
        assert!(!awe_should_back_pages(AweMode::Auto, false, false, false, 64));
        assert!(!awe_should_back_pages(AweMode::Auto, true, true, false, 64));
        assert!(!awe_should_back_pages(AweMode::Auto, true, false, true, 64));
        assert!(!awe_should_back_pages(AweMode::Auto, true, false, false, 31));
        assert!(!awe_should_back_pages(AweMode::Auto, true, false, false, 32));
        assert!(!awe_should_back_pages(AweMode::Auto, true, false, false, 1024));
        assert!(awe_should_back_pages(AweMode::On, true, false, false, 1));
        assert!(!awe_should_back_pages(AweMode::On, true, false, false, MAX_AWE_PAGES_64K + 1));

        // Reservation gate: `Auto` stays on placeholders; `On` opts in for 64 KiB-aligned sizes.
        assert!(!awe_should_back_reservation(AweMode::Auto, true, false, PAGE));
        assert!(!awe_should_back_reservation(AweMode::Auto, true, false, AWE_2MB_BYTES + PAGE));
        assert!(!awe_should_back_reservation(AweMode::Auto, true, false, AWE_2MB_BYTES));
        assert!(!awe_should_back_reservation(AweMode::Auto, true, false, 4 * AWE_2MB_BYTES));
        assert!(awe_should_back_reservation(AweMode::On, true, false, PAGE));
        assert!(!awe_should_back_reservation(AweMode::On, true, false, PAGE + 1));

        // 98,304 x 64 KiB (6 GiB) collapses to 3,072 x 2 MiB chunks (saving 95,232 MMVADs).
        assert_eq!(awe_mmvads_saved(32), 31);
        assert_eq!(awe_mmvads_saved(33), 31);
        assert_eq!(awe_mmvads_saved(98_304), 95_232);

        // Clean `FreeUserPhysicalPages` teardown & 2 MiB PFN accounting verification.
        static TEST_FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static TEST_FREED_PFNS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "system" fn count_free(
            _: HANDLE,
            count: *mut usize,
            pfns: *mut usize,
        ) -> BOOL {
            assert!(!count.is_null() && !pfns.is_null());
            let n = unsafe { *count };
            TEST_FREE_CALLS.fetch_add(1, Ordering::Relaxed);
            TEST_FREED_PFNS.fetch_add(n, Ordering::Relaxed);
            1
        }
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = awe_stats_snapshot();
        let before_calls = TEST_FREE_CALLS.load(Ordering::Relaxed);
        let before_pfns = TEST_FREED_PFNS.load(Ordering::Relaxed);

        {
            let chunk_2mb = Arc::new(AweChunk::from_fake_pfns_with_free(
                (1..=AWE_PFNS_PER_2MB).collect(),
                AWE_64K_PER_2MB,
                count_free,
            ));
            let mid = awe_stats_snapshot();
            assert_eq!(mid.live_chunks_2mb, before.live_chunks_2mb + 1);
            assert_eq!(mid.live_pfns_4k, before.live_pfns_4k + AWE_PFNS_PER_2MB);
            assert_eq!(mid.live_bytes, (before.live_pfns_4k + AWE_PFNS_PER_2MB) * AWE_4K_PAGE);
            assert!(mid.peak_chunks_2mb >= mid.live_chunks_2mb);
            drop(chunk_2mb);
        }

        let after = awe_stats_snapshot();
        assert_eq!(after.live_chunks_2mb, before.live_chunks_2mb);
        assert_eq!(after.live_pfns_4k, before.live_pfns_4k);
        assert_eq!(after.total_frees, before.total_frees + 1);
        assert_eq!(TEST_FREE_CALLS.load(Ordering::Relaxed), before_calls + 1);
        assert_eq!(TEST_FREED_PFNS.load(Ordering::Relaxed), before_pfns + AWE_PFNS_PER_2MB);

        // Fallback path: when SeLockMemoryPrivilege is absent on this host, `XMemAllocatePhysicalPages`
        // falls back cleanly to standard section backing with zero errors.
        let mut count = AWE_64K_PER_2MB;
        let mut pages = vec![0usize; count];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut count, pages.as_mut_ptr()), 1);
        assert_eq!(count, AWE_64K_PER_2MB);
        assert_eq!(XMemFreePhysicalPages(count, pages.as_ptr()), 1);
    }

    #[test]
    fn commit_oom_retry_retries_only_oom_codes_once_and_respects_disable() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for code in [8u32, 14, 1455] {
            let mut calls = 0usize;
            let mut reclaimed = 0usize;
            let res = commit_with_oom_retry(true, is_commit_oom_win32, || reclaimed += 1, || {
                calls += 1;
                if calls == 1 { Err(code) } else { Ok(42usize) }
            });
            assert_eq!(res, Ok(42), "code {code} should recover on retry");
            assert_eq!((calls, reclaimed), (2, 1));
        }

        // Second failure returns the retry error without looping.
        let mut calls = 0usize;
        let mut reclaimed = 0usize;
        let res: Result<(), u32> =
            commit_with_oom_retry(true, is_commit_oom_win32, || reclaimed += 1, || {
                calls += 1;
                Err(1455)
            });
        assert_eq!(res, Err(1455));
        assert_eq!((calls, reclaimed), (2, 1));

        // Non-OOM code (487 = ERROR_INVALID_ADDRESS) never retries.
        let mut calls = 0usize;
        let mut reclaimed = 0usize;
        let res: Result<(), u32> =
            commit_with_oom_retry(true, is_commit_oom_win32, || reclaimed += 1, || {
                calls += 1;
                Err(487)
            });
        assert_eq!(res, Err(487));
        assert_eq!((calls, reclaimed), (1, 0));

        // Disabled switch never retries even on 1455.
        let mut calls = 0usize;
        let mut reclaimed = 0usize;
        let res: Result<(), u32> =
            commit_with_oom_retry(false, is_commit_oom_win32, || reclaimed += 1, || {
                calls += 1;
                Err(1455)
            });
        assert_eq!(res, Err(1455));
        assert_eq!((calls, reclaimed), (1, 0));
    }

    #[test]
    fn split_graphics_heap_classification_and_open_existing_alignment() {
        assert!(!is_open_existing_heap_aligned(0, 65536));
        assert!(!is_open_existing_heap_aligned(0x10000, 0));
        assert!(!is_open_existing_heap_aligned(0x11000, 65536));
        assert!(!is_open_existing_heap_aligned(0x10000, 4096));
        assert!(!is_open_existing_heap_aligned(usize::MAX - 0xFFFF, 0x20000));
        assert!(is_open_existing_heap_aligned(0x10000, 65536));

        // Frame Heaps 4/5 (gpu_only) -> L1 VRAM.
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 65536, true, false, false, true).tier,
            GraphicsHeapTier::L1GpuOnly
        );
        // Multi-read geometry/textures/BLAS NEVER go to L0 even if cpu_reads=true!
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 65536, false, true, true, false).tier,
            GraphicsHeapTier::L1GpuOnly
        );
        // Write-only transient/frame rings on ReBAR -> GPU_UPLOAD direct.
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 65536, false, false, false, true).tier,
            GraphicsHeapTier::ReBarWriteOnly
        );
        // CPU-read + 1x-GPU-read aligned constants -> L0 OpenExistingHeapFromAddress.
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 65536, false, true, false, false).tier,
            GraphicsHeapTier::L0CpuReadOnce
        );
        // Unaligned CPU-read constants -> HostFallback.
        assert_eq!(
            classify_graphics_heap_subrange(0x11000, 4096, false, true, false, false).tier,
            GraphicsHeapTier::HostFallback
        );
        // Live VirtualAlloc commit check passes for committed RW 64 KiB page and fails for unaligned.
        // SAFETY: allocates and immediately releases a 64 KiB private test page.
        let page = unsafe { VirtualAlloc(std::ptr::null(), 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!page.is_null());
        assert!(query_open_existing_heap_ready(page as usize, 65536));
        assert!(!query_open_existing_heap_ready((page as usize) + 4096, 65536));
        // SAFETY: matches allocation above.
        unsafe { VirtualFree(page, 0, MEM_RELEASE) };
    }

    #[test]
    fn only_small_texture_own_2m_commit_is_refused() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let commit = MEM_RESERVE | MEM_COMMIT;
        for (size, kind, flags, protect, refused) in [
            (4096, PAGES_2M | commit, 0x283, 0x2004, true),
            (16384, PAGES_2M | commit, 0x283, 0x2004, true),
            ((64 << 10) - 1, PAGES_2M | commit, 0x283, 0x2004, true),
            (64 << 10, PAGES_2M | commit, 0x283, 0x2004, false),
            (4096, PAGES_64K | commit, 0x283, 0x2004, false),
            (4096, commit, 0x283, 0x2004, false),
            (4096, PAGES_2M | commit, 0x283, 0x2404, false),
            (4096, PAGES_2M | commit, 0x183, 0x2004, false),
        ] {
            assert_eq!(
                small_texture_commit(size, kind, flags, protect),
                refused,
                "{size:#x} {kind:#x} {flags:#x} {protect:#x}"
            );
        }
        let before = small_tex_refused_count();
        let at = XMemVirtualAlloc(std::ptr::null_mut(), 4096, PAGES_2M | commit, 0x283, 0x2004);
        assert!(at.is_null());
        assert!(small_tex_refused_count() > before);
        let at = XMemVirtualAlloc(
            std::ptr::null_mut(),
            64 << 10,
            PAGES_2M | commit,
            0x283,
            0x2004,
        );
        assert!(!at.is_null());
        // SAFETY: freeing the allocation created directly above.
        assert!(release_valloc_commit(at as usize, || unsafe {
            VirtualFree(at, 0, MEM_RELEASE) != 0
        }));
    }

    #[test]
    fn small_texture_2m_refusal_stress_zero_va_leaks() {
        let _guard = XMEM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let db = larp_loader::larp_titledb::TitleDb::retail_1_0_2_1();
        for id in [
            larp_loader::larp_titledb::SymbolId::XmemSmallTex,
            larp_loader::larp_titledb::SymbolId::XmemSmallTexHelper,
        ] {
            let entry = db.get(id).expect("small-tex symbol registered in TitleDb");
            assert_ne!(entry.rva, 0);
            assert_eq!(entry.subsystem, larp_loader::larp_titledb::Subsystem::Memory);
        }

        let commit = MEM_RESERVE | MEM_COMMIT;
        // Simulate a backing internal GPU heap pool (non-PAGES_2M) where RAGE suballocates
        // `< 64 KiB` textures once standalone 2 MiB commits are refused.
        let pool = XMemVirtualAlloc(std::ptr::null_mut(), 2 * MIB, commit, 0x283, 0x2004);
        assert!(!pool.is_null());

        let refused_before = small_tex_refused_count();
        let committed_before = VALLOC_COMMITTED.load(Ordering::Relaxed);
        let gpu_opt_before = VALLOC_GPU_OPT.load(Ordering::Relaxed);
        let regions_before = VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner()).len();
        assert!(committed_before >= 2 * MIB);
        assert!(gpu_opt_before >= 2 * MIB);
        assert!(regions_before >= 1);

        let sizes = [256usize, 1024, 4096, 8192, 16384, 32768, 49152, (64 << 10) - 1];
        const EXPORT_CALLS: usize = 256;
        const GUARD_CALLS: usize = 64;
        for i in 0..EXPORT_CALLS {
            let sz = sizes[i % sizes.len()];
            let at = XMemVirtualAlloc(std::ptr::null_mut(), sz, PAGES_2M | commit, 0x283, 0x2004);
            assert!(at.is_null(), "expected refusal for {sz}B standalone 2 MiB commit");
        }
        // Under simulated pool pressure, verify zero OS commit attempts reach `commit_span`.
        for i in 0..GUARD_CALLS {
            let sz = sizes[i % sizes.len()];
            let at = virtual_alloc_with(
                std::ptr::null_mut(),
                sz,
                PAGES_2M | commit,
                0x283,
                0x2004,
                |_, _, _| panic!("refused small texture must never attempt commit_span"),
            );
            assert!(at.is_null(), "expected refusal for {sz}B under pool pressure");
        }

        let refused_after = small_tex_refused_count();
        assert!(
            refused_after >= refused_before + (EXPORT_CALLS + GUARD_CALLS) as u64,
            "expected >= {} refusals, got {}",
            EXPORT_CALLS + GUARD_CALLS,
            refused_after.saturating_sub(refused_before)
        );
        assert_eq!(VALLOC_COMMITTED.load(Ordering::Relaxed), committed_before);
        assert_eq!(VALLOC_GPU_OPT.load(Ordering::Relaxed), gpu_opt_before);
        assert_eq!(
            VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner()).len(),
            regions_before
        );

        // Verify a 64 KiB heap-sized commit still succeeds and is tracked (proving leak checks are live).
        let chunk = XMemVirtualAlloc(
            std::ptr::null_mut(),
            64 << 10,
            PAGES_2M | commit,
            0x283,
            0x2004,
        );
        assert!(!chunk.is_null());
        assert_eq!(
            VALLOC_COMMITTED.load(Ordering::Relaxed),
            committed_before + (64 << 10)
        );
        assert_eq!(
            VALLOC_GPU_OPT.load(Ordering::Relaxed),
            gpu_opt_before + (64 << 10)
        );

        // SAFETY: freeing allocations created directly above.
        assert!(release_valloc_commit(chunk as usize, || unsafe {
            VirtualFree(chunk, 0, MEM_RELEASE) != 0
        }));
        assert!(release_valloc_commit(pool as usize, || unsafe {
            VirtualFree(pool, 0, MEM_RELEASE) != 0
        }));
        assert_eq!(VALLOC_COMMITTED.load(Ordering::Relaxed), committed_before - 2 * MIB);
        assert_eq!(VALLOC_GPU_OPT.load(Ordering::Relaxed), gpu_opt_before - 2 * MIB);
        assert_eq!(
            VALLOC_REGIONS.lock().unwrap_or_else(|e| e.into_inner()).len(),
            regions_before - 1
        );
    }

    #[test]
    fn low_va_summary_tracks_totals_and_top_runs() {
        use windows_sys::Win32::System::Memory::MEM_FREE;
        let regions = [
            low_room::LowVaRegion { base: 0x0010_0000, size: 64 * MIB, state: MEM_FREE },
            low_room::LowVaRegion { base: 0x0410_0000, size: 16 * MIB, state: MEM_COMMIT },
            low_room::LowVaRegion { base: 0x0510_0000, size: 192 * MIB, state: MEM_FREE },
            low_room::LowVaRegion { base: 0x1110_0000, size: 128 * MIB, state: MEM_RESERVE },
            low_room::LowVaRegion { base: 0x1910_0000, size: 32 * MIB, state: MEM_FREE },
        ];
        let s = low_room::summarize_low_va_regions(&regions, 2);
        assert_eq!(s.free_bytes, (64 + 192 + 32) * MIB);
        assert_eq!(s.reserved_bytes, 128 * MIB);
        assert_eq!(s.committed_bytes, 16 * MIB);
        assert_eq!(s.top_free, vec![(0x0510_0000, 192 * MIB), (0x0010_0000, 64 * MIB)]);
        assert_eq!(
            s.top_used,
            vec![(0x1110_0000, 128 * MIB, MEM_RESERVE), (0x0410_0000, 16 * MIB, MEM_COMMIT)]
        );
    }

    #[test]
    fn low_va_layout_formatter_renders_synthetic_regions_and_empty_sets() {
        use windows_sys::Win32::System::Memory::MEM_FREE;
        let regions = [
            low_room::LowVaRegion { base: 0x0010_0000, size: 64 * MIB, state: MEM_FREE },
            low_room::LowVaRegion { base: 0x0410_0000, size: 16 * MIB, state: MEM_COMMIT },
            low_room::LowVaRegion { base: 0x0510_0000, size: 192 * MIB, state: MEM_FREE },
            low_room::LowVaRegion { base: 0x1110_0000, size: 128 * MIB, state: MEM_RESERVE },
            low_room::LowVaRegion { base: 0x1910_0000, size: 192 * MIB, state: MEM_FREE },
        ];
        let (s, fmt_free, fmt_used) = low_room::format_low_va_layout(&regions, 2);
        assert_eq!(s.free_bytes, (64 + 192 + 192) * MIB);
        assert_eq!(s.reserved_bytes, 128 * MIB);
        assert_eq!(s.committed_bytes, 16 * MIB);
        // Tie on 192 MiB breaks deterministically by ascending base address.
        assert_eq!(fmt_free, "0x5100000:192MiB, 0x19100000:192MiB");
        assert_eq!(fmt_used, "0x11100000:128MiB(reserve), 0x4100000:16MiB(commit)");

        let (empty_s, empty_free, empty_used) = low_room::format_low_va_layout(&[], 5);
        assert_eq!(empty_s.free_bytes, 0);
        assert_eq!(empty_s.reserved_bytes, 0);
        assert_eq!(empty_s.committed_bytes, 0);
        assert_eq!(empty_free, "none");
        assert_eq!(empty_used, "none");

        let used_only = [
            low_room::LowVaRegion { base: 0x0020_0000, size: 48 * MIB, state: MEM_COMMIT },
        ];
        let (_, free_str, used_str) = low_room::format_low_va_layout(&used_only, 5);
        assert_eq!(free_str, "none");
        assert_eq!(used_str, "0x200000:48MiB(commit)");
    }

    #[test]
    fn arena4_lazy_eligibility_skips_special_alloc_kinds_and_matches_predicate() {
        fn match_563m(size: usize, _kind: u32, _flags: u64, _protect: u32) -> bool {
            size == 563 * MIB
        }
        let sz = 563 * MIB;
        let commit_kind = MEM_RESERVE | MEM_COMMIT;
        assert!(is_arena4_lazy_eligible(0, sz, commit_kind, 0x200, PAGE_READWRITE, false, false, false, false, Some(match_563m)));
        // Missing predicate or mismatched size.
        assert!(!is_arena4_lazy_eligible(0, sz, commit_kind, 0x200, PAGE_READWRITE, false, false, false, false, None));
        assert!(!is_arena4_lazy_eligible(0, 128 * MIB, commit_kind, 0x200, PAGE_READWRITE, false, false, false, false, Some(match_563m)));
        // Skip non-null base, reserve-only, on_demand, placeholder, large_pages, awe.
        assert!(!is_arena4_lazy_eligible(0x10000, sz, commit_kind, 0x200, PAGE_READWRITE, false, false, false, false, Some(match_563m)));
        assert!(!is_arena4_lazy_eligible(0, sz, MEM_RESERVE, 0x200, PAGE_READWRITE, false, false, false, false, Some(match_563m)));
        assert!(!is_arena4_lazy_eligible(0, sz, commit_kind, 0x200, PAGE_READWRITE, true, false, false, false, Some(match_563m)));
        assert!(!is_arena4_lazy_eligible(0, sz, commit_kind, 0x200, PAGE_READWRITE, false, true, false, false, Some(match_563m)));
        assert!(!is_arena4_lazy_eligible(0, sz, commit_kind, 0x200, PAGE_READWRITE, false, false, true, false, Some(match_563m)));
        assert!(!is_arena4_lazy_eligible(0, sz, commit_kind, 0x200, PAGE_READWRITE, false, false, false, true, Some(match_563m)));
    }

    #[test]
    fn arena4_lazy_virtual_query_reports_reserve_then_commit_graphics() {
        let len = 256 * 1024usize;
        // SAFETY: owned temporary reservation freed below.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) };
        assert!(!mem.is_null());
        let mut info = BasicInformation {
            host: MEMORY_BASIC_INFORMATION::default(),
            flags: 0xDEAD,
            tag_code: 0xDEAD,
            tag: [0xFF; 4],
        };
        // SAFETY: own process handle and live local `BasicInformation`.
        assert_ne!(unsafe { XMemVirtualQuery(GetCurrentProcess(), mem, &mut info) }, 0);
        assert_eq!(info.host.State, MEM_RESERVE);
        assert_eq!(info.flags, 0);

        // Commit a single 64 KiB chunk like the lazy VEH does.
        let committed = unsafe { VirtualAlloc(mem, 64 * 1024, MEM_COMMIT, PAGE_READWRITE) };
        assert_eq!(committed, mem);
        assert_ne!(unsafe { XMemVirtualQuery(GetCurrentProcess(), mem, &mut info) }, 0);
        assert_eq!(info.host.State, MEM_COMMIT);
        assert_eq!(info.flags, GRAPHICS);
        // Trailing 192 KiB stays reserved.
        let tail = (mem as usize + 64 * 1024) as *const c_void;
        assert_ne!(unsafe { XMemVirtualQuery(GetCurrentProcess(), tail, &mut info) }, 0);
        assert_eq!(info.host.State, MEM_RESERVE);
        assert_eq!(info.flags, 0);

        // SAFETY: owned reservation released cleanly.
        unsafe {
            assert_ne!(VirtualFree(mem, 0, MEM_RELEASE), 0);
        }
    }
}
