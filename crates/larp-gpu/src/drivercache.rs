//! The graphics driver's shader cache files, mapped into the process, kept
//! out of its working set.
//!
//! NVIDIA's driver maps its disk cache of compiled shaders
//! (`%LOCALAPPDATA%\NVIDIA\DXCache\*.nvph`) whole into the process, and the
//! pages it has read stay in the process's working set: in one run at 1440p,
//! views of 8 and 2 GB with 6.9 GB of them in memory, of a working set of
//! 17.5 GB, while the PC had under 1 GB available and paged the layer's own
//! memory out (hundreds of reads from disk a second). They are pages of a
//! file, shared, so a task manager's private column never shows them.
//!
//! The driver reads its whole cache file in at the start (5 of the 8 GB in
//! the first two minutes, stale entries of earlier shader builds included)
//! and afterwards only the entries of the pipelines it makes. So each view
//! is taken out of the working set once, at the first look that finds it,
//! and never again: what the start-up read and nothing used since leaves,
//! and every page the driver reads after that stays where it is. A thread of
//! its own looks [`LOOKS`] times, [`every`] seconds apart (the driver maps
//! one of its files only once loading is under way), then ends.
//! `VirtualUnlock` on memory that is not locked takes the pages out. They are
//! clean pages of a file, never in the page file: they go to the standby
//! list, still in memory and counted as available, and one read again is a
//! soft fault (or a read of the cache file, if the system has reused it).
//! Pieces of [`PIECE`] bytes with a pause between keep page faults of other
//! threads from waiting on the working set's lock for long.
//!
//! `LARP_DRIVER_CACHE_TRIM`: seconds between looks, 0 for none (default
//! [`DEFAULT_EVERY`]).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

const DEFAULT_EVERY: u64 = 60;
/// Looks after which a view found new is said to be mapped late.
const LOOKS: u32 = 5;
/// 4 MiB per `VirtualUnlock` chunk (was 64 MiB): cuts Windows `WorkingSetMutex`
/// / `AddressCreationLock` hold duration ~16x while avoiding 4x extra lock
/// acquisitions from 1 MiB slicing; `memman` enforces time budgets and cooldowns.
const PIECE: usize = 4 << 20;
/// Skip trimming tiny mapped driver-cache views (< 32 MiB) so periodic scans
/// do not acquire Windows' `WorkingSetMutex` (`VirtualUnlock`) for ~0 MB gain.
const MIN_VIEW_BYTES: usize = 32 << 20;
/// Minimum working-set reduction (8 MiB) required for a low-RAM re-trim pass
/// to be considered productive; smaller gains trigger exponential backoff so
/// we do not repeatedly scan VAS and lock `WorkingSetMutex` for 0 MB freed.
const MIN_PRESSURE_GAIN_BYTES: u64 = 8 << 20;
/// Maximum cooldown between zero-gain low-RAM pressure re-trims (seconds).
const MAX_PRESSURE_BACKOFF_SECS: u64 = 600;
/// Idle poll period once initial warmup views are handled (seconds).
const IDLE_POLL_SECS: u64 = 300;
/// Discovery retry interval while the one-shot post-warmup trim has not yet
/// observed a mapped driver-cache view (seconds; bounded to `LOOKS`).
const ONCE_EMPTY_RETRY_SECS: u64 = 10;
/// Poll interval while deferring the one-shot trim behind active pipeline compilation.
const BUSY_DEFER_POLL_SECS: u64 = 5;
/// Maximum consecutive busy-deferral polls per look (12 × 5 s = 60 s bound).
const MAX_BUSY_DEFERS_PER_LOOK: u32 = 12;
/// Backoff ceiling (seconds) while retrying an interrupted non-final one-shot trim.
const MAX_INTERRUPTED_RETRY_SECS: u64 = 30;
/// Bounded retries past `LOOKS` when RAM is healthy before parking at `IDLE_POLL_SECS`.
const MAX_NON_SHORT_INTERRUPTED_RETRIES: u32 = 3;
/// Gentle inter-chunk pause (`PIECE` = 4 MiB) during post-warmup early trim so
/// multi-GiB `VirtualUnlock` loops release `WorkingSetMutex` between chunks
/// instead of running back-to-back (`Duration::ZERO`) during world entry.
const EARLY_TRIM_PAUSE: Duration = Duration::from_millis(1);
/// Chunk stride between `EARLY_TRIM_PAUSE` sleeps (4 MiB per chunk):
/// sleeping every 4 MiB on a 16 GiB `.nvph` view (4,096 sleeps) took ~12.5 s and
/// overlapped world entry while dipping host `free_mb` to ~314 MiB (`LARP_MEM: Red`).
/// Sleeping every 16 chunks (64 MiB) before world entry drains clean `.nvph` pages
/// to Standby ~16x faster while still releasing `WorkingSetMutex` every 4 MiB and
/// yielding between chunks; if it overlaps world entry, pause every 4 chunks (16 MiB).
const EARLY_TRIM_PAUSE_EVERY_BOOT: usize = 16;
const EARLY_TRIM_PAUSE_EVERY_WORLD: usize = 4;
/// Inter-chunk pause during periodic / low-RAM background trims.
const TRIM_PAUSE: Duration = Duration::from_millis(2);
/// Reuse a recent VAS scan result across `drivercache::run()` and `LARP_MEM`
/// (`trim_now`) so low-RAM pressure ticks never re-walk the 128 TB VAS every
/// 10s burning `ntoskrnl!MiGetPageProtection`.
const FIND_CACHE_TTL: Duration = Duration::from_secs(120);
/// Available memory under which views are taken out again, in MB.
const DEFAULT_LOW_MB: u64 = 2048;
/// Periodic re-trim cadence (seconds) while physical RAM remains under `low_mb`
/// (`W14C-6` / `W15A-0`, adapted from `20-tequila` `049a896`, GPL-3.0-or-later).
/// Default **OFF** (one-shot at pressure onset) to avoid DXCache refaults during
/// new-area compiles; set `LARP_DRIVER_CACHE_RETRIM=1` to opt back in.
const PRESSURE_RETRIM_SECS: u64 = 30;
/// On `>= 64 GB` RAM workstations (`>= 48 GiB` usable), keep NVIDIA `*.nvph` shader
/// cache views warm in physical RAM while `>= 4 GiB` physical RAM remains
/// available after the **one-shot post-warmup trim** has completed (or always when
/// explicitly opted in via `LARP_DRIVER_CACHE_KEEP_WARM=1`). By default even on
/// `32–64 GB` hosts, `drivercache` performs ONE bounded `4 MiB`-chunked trim once
/// warmup compilation settles (reclaiming 3–5 GB of dead boot-scanned `*.nvph`
/// views), then parks permanently unless low-RAM pressure hits (`W15A-0`).
const KEEP_WARM_MIN_TOTAL: u64 = 48 << 30;
const KEEP_WARM_MIN_AVAIL: u64 = 4 << 30;

fn keep_warm_env() -> Option<&'static str> {
    static ENV: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ENV.get_or_init(|| std::env::var("LARP_DRIVER_CACHE_KEEP_WARM").ok())
        .as_deref()
}

fn explicit_keep_warm(env: Option<&str>) -> bool {
    matches!(
        env.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

fn keep_warm_for(total: Option<u64>, available: u64, env: Option<&str>) -> bool {
    match env.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => return false,
        Some("1" | "on" | "true" | "yes") => return available >= KEEP_WARM_MIN_AVAIL,
        _ => {}
    }
    total.is_some_and(|t| t >= KEEP_WARM_MIN_TOTAL) && available >= KEEP_WARM_MIN_AVAIL
}

/// Whether the current tick should be skipped due to keep-warm policy.
/// Never suppresses the default one-shot post-warmup trim on `32–64 GB` PCs
/// unless the user explicitly passed `LARP_DRIVER_CACHE_KEEP_WARM=1`.
fn should_skip_for_keep_warm(
    is_early: bool,
    is_retrim: bool,
    one_shot_done: bool,
    total: Option<u64>,
    available: u64,
    env: Option<&str>,
) -> bool {
    if is_retrim {
        return false;
    }
    if !one_shot_done {
        return explicit_keep_warm(env) && available >= KEEP_WARM_MIN_AVAIL;
    }
    !is_early && keep_warm_for(total, available, env)
}

/// Defer non-emergency trims (both initial one-shot and healthy-RAM `long_wait`
/// retrims) while pipelines are pending or compiling. Under `short_mem`
/// (`< low_mb`), trim immediately so 16 GB hosts avoid pagefile thrash / OOM.
fn should_defer_for_busy(is_retrim: bool, short_mem: bool, one_shot_done: bool) -> bool {
    !short_mem && (!one_shot_done || is_retrim)
}

/// Interrupt chunked `VirtualUnlock` passes on `pipeline_busy()` whenever
/// physical RAM is healthy; under `short_mem` (`< low_mb`) moving dead `.nvph`
/// pages to Standby prevents pagefile thrash / OOM (shutdown always stops).
fn should_interrupt_for_busy(short_mem: bool) -> bool {
    !short_mem
}

fn interrupted_retry_period(
    base_period: Duration,
    looks: u32,
    interrupted_streak: u32,
    short_mem: bool,
) -> Duration {
    if looks < LOOKS {
        return Duration::from_secs(BUSY_DEFER_POLL_SECS);
    }
    if short_mem {
        let secs = if interrupted_streak <= 1 {
            BUSY_DEFER_POLL_SECS.saturating_mul(3)
        } else {
            MAX_INTERRUPTED_RETRY_SECS
        };
        return Duration::from_secs(secs.min(MAX_INTERRUPTED_RETRY_SECS));
    }
    if interrupted_streak <= MAX_NON_SHORT_INTERRUPTED_RETRIES {
        let secs = if interrupted_streak <= 1 { 15 } else { MAX_INTERRUPTED_RETRY_SECS };
        Duration::from_secs(secs)
    } else {
        base_period.max(Duration::from_secs(IDLE_POLL_SECS))
    }
}

fn partial_offset_for(offsets: &[(usize, usize)], base: usize) -> usize {
    offsets.iter().find(|&&(b, _)| b == base).map_or(0, |&(_, off)| off)
}

fn set_partial_offset(offsets: &mut Vec<(usize, usize)>, base: usize, offset: usize) {
    if offset == 0 {
        clear_partial_offset(offsets, base);
        return;
    }
    if let Some((_, existing)) = offsets.iter_mut().find(|(b, _)| *b == base) {
        *existing = offset;
    } else {
        offsets.push((base, offset));
    }
}

fn clear_partial_offset(offsets: &mut Vec<(usize, usize)>, base: usize) {
    offsets.retain(|&(b, _)| b != base);
}

fn prune_partial_offsets(offsets: &mut Vec<(usize, usize)>, live: &[(usize, usize)]) {
    offsets.retain(|&(base, _)| live.iter().any(|&(b, _)| b == base));
}

#[inline]
fn is_pipeline_busy(making_now: u64, bg_gfx_pending: usize) -> bool {
    making_now > 0 || bg_gfx_pending > 0
}

#[inline]
fn should_stop_trim(
    exiting: bool,
    emergency_mem: bool,
    making_now: u64,
    bg_gfx_pending: usize,
) -> bool {
    exiting || (!emergency_mem && is_pipeline_busy(making_now, bg_gfx_pending))
}

#[inline]
fn pipeline_busy() -> bool {
    let making = crate::pipeline::make::making_now();
    if making > 0 {
        return is_pipeline_busy(making, 0);
    }
    is_pipeline_busy(0, crate::pipeline::make::bg_gfx_pending_count())
}

#[inline]
fn stop_trim(emergency_mem: bool) -> bool {
    let exiting = crate::pipeline::exiting();
    if exiting || emergency_mem {
        return should_stop_trim(exiting, emergency_mem, 0, 0);
    }
    let making = crate::pipeline::make::making_now();
    if making > 0 {
        return should_stop_trim(false, false, making, 0);
    }
    should_stop_trim(false, false, 0, crate::pipeline::make::bg_gfx_pending_count())
}

/// Sleeps up to `dur` during busy-defer polling while waking promptly if
/// `WAKE` is signaled (e.g. rising RAM pressure or `long_wait`).
fn wait_defer_poll(dur: Duration) {
    let (lock, cv) = &WAKE;
    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
    if !*pending {
        let (g, _) = cv.wait_timeout(pending, dur).unwrap_or_else(|e| e.into_inner());
        pending = g;
    }
    *pending = false;
}

/// Available physical RAM ceiling above which `long_wait()` skips re-trimming
/// already-trimmed `*.nvph` views (prevents 10 s world-entry thrash on 32 GB
/// hosts when `5+ GiB` RAM is free).
const LONG_WAIT_RETRIM_MAX_AVAIL: u64 = 4 << 30;

fn should_retrim_after_long_wait(available: u64, low_mb: u64) -> bool {
    let ceil = LONG_WAIT_RETRIM_MAX_AVAIL.max(low_mb.saturating_mul(1 << 20));
    available < ceil
}

fn trim_pause(is_early: bool) -> Duration {
    if is_early { EARLY_TRIM_PAUSE } else { TRIM_PAUSE }
}

fn trim_pause_every(is_early: bool, in_world: bool) -> usize {
    if !is_early {
        // Avoid 10.6–11.6 s `WorkingSetMutex` holds on 16 GiB views during
        // `again=true` / pressure-wake retrims; still releases the lock and
        // yields every 4 MiB chunk and sleeps every 16 MiB (`~2.7 s`).
        EARLY_TRIM_PAUSE_EVERY_WORLD
    } else if in_world {
        EARLY_TRIM_PAUSE_EVERY_WORLD
    } else {
        EARLY_TRIM_PAUSE_EVERY_BOOT
    }
}

/// Whether `run()` should skip a VAS scan on this tick (`V4-A12`):
/// - Always scans on explicit `long_wait()` retrims or when physical RAM is tight.
/// - Skips periodic ticks once initial views were already trimmed (`has_done`).
/// - Skips periodic ticks when no views are known (`!has_done && !warm_mapped`)
///   and either no cold pipelines compiled yet (`blobs_made == 0` on non-early ticks)
///   or an earlier scan at this exact `blobs_made` already returned empty.
fn should_skip_scan(
    is_early: bool,
    is_retrim: bool,
    short_mem: bool,
    has_done: bool,
    warm_mapped: bool,
    blobs_made: u64,
    last_empty_made: Option<u64>,
) -> bool {
    if is_retrim || short_mem {
        return false;
    }
    if !is_early && has_done {
        return true;
    }
    !has_done
        && !warm_mapped
        && ((!is_early && blobs_made == 0) || last_empty_made == Some(blobs_made))
}

fn pressure_backoff(base_period: Duration, zero_gain_streak: u32) -> Duration {
    let mult: u64 = match zero_gain_streak {
        0 => 1,
        1 => 3,
        _ => 10,
    };
    let secs = base_period.as_secs().saturating_mul(mult).clamp(base_period.as_secs(), MAX_PRESSURE_BACKOFF_SECS);
    Duration::from_secs(secs)
}

fn parse_retrim_enabled(env: Option<&str>) -> bool {
    matches!(
        env.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

fn retrim_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_retrim_enabled(std::env::var("LARP_DRIVER_CACHE_RETRIM").ok().as_deref());
        if on {
            tracing::info!(
                "driver shader cache: 30 s RAM-pressure re-trim opted in (LARP_DRIVER_CACHE_RETRIM=1)"
            );
        }
        on
    })
}

/// Computes the next poll/re-trim interval: while physical RAM stays below
/// `low_mb` and `LARP_DRIVER_CACHE_RETRIM` is enabled, tightens the base
/// cadence to `PRESSURE_RETRIM_SECS` (30 s), scaling up with zero-gain backoff
/// (`30 s -> 90 s -> 300 s`, capped at `MAX_PRESSURE_BACKOFF_SECS`).
fn pressure_retrim_period(
    base_period: Duration,
    short_mem: bool,
    retrim_on: bool,
    zero_gain_streak: u32,
) -> Duration {
    let effective_base = if retrim_on && short_mem {
        base_period.min(Duration::from_secs(PRESSURE_RETRIM_SECS))
    } else {
        base_period
    };
    pressure_backoff(effective_base, zero_gain_streak)
}

/// `LARP_DRIVER_CACHE_PRESSURE_MB`: available MB under which every view is
/// taken out again at each look, 0 for never.
fn low_mb() -> u64 {
    std::env::var("LARP_DRIVER_CACHE_PRESSURE_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_LOW_MB)
}

/// Hysteresis headroom (MiB) above `low_mb` required before clearing the
/// rising-edge physical-pressure latch (`V6-C2`).
const PRESSURE_HYSTERESIS_MB: u64 = 256;

/// Whether the views are taken out again: the PC has under `low_mb`
/// available (and `low_mb` is not 0).
fn short_of_memory(available: u64, low_mb: u64) -> bool {
    low_mb != 0 && available < low_mb << 20
}

/// Edge-triggered physical-RAM pressure latch with `PRESSURE_HYSTERESIS_MB`
/// recovery hysteresis (`V6-C2`). Returns `true` only on the rising edge when
/// `available` drops below `low_mb`; clears once `available` recovers to
/// `>= low_mb + PRESSURE_HYSTERESIS_MB` (or when `low_mb == 0`).
fn pressure_rose_transition(latched: &AtomicBool, available: u64, low_mb: u64) -> bool {
    if low_mb == 0 {
        latched.store(false, Ordering::Release);
        return false;
    }
    let low = low_mb.saturating_mul(1 << 20);
    if available < low {
        return !latched.swap(true, Ordering::AcqRel);
    }
    let recover = low_mb
        .saturating_add(PRESSURE_HYSTERESIS_MB)
        .saturating_mul(1 << 20);
    if available >= recover {
        latched.store(false, Ordering::Release);
    }
    false
}

fn every_for(env: Option<&str>, vendor_id: u32) -> u64 {
    if let Some(secs) = env.and_then(|v| v.trim().parse::<u64>().ok()) {
        return secs;
    }
    // `60-vodka-rdna 80690b8`: default ON only on NVIDIA (`DXCache\*.nvph`).
    if vendor_id == crate::vendor::NVIDIA {
        DEFAULT_EVERY
    } else {
        0
    }
}

/// Seconds between looks, 0 for none.
/// Defaults to [`DEFAULT_EVERY`] on NVIDIA only; non-NVIDIA vendors default to
/// `0` unless overridden explicitly via `LARP_DRIVER_CACHE_TRIM`.
fn every() -> u64 {
    every_for(
        std::env::var("LARP_DRIVER_CACHE_TRIM").ok().as_deref(),
        crate::vendor::vendor(),
    )
}

/// Whether `drivercache` trimming is enabled (`LARP_DRIVER_CACHE_TRIM != 0`).
pub(crate) fn active() -> bool {
    every() != 0
}

/// Whether a mapped file is the driver's shader cache, by its NT device path
/// (`\Device\HarddiskVolume3\Users\...\NVIDIA\DXCache\x.nvph`) or under a
/// junction/symlink-relocated `%LOCALAPPDATA%\NVIDIA\DXCache` target
/// (`54-opex 7914410` / `vodka#3816`, GPL-3.0-or-later).
fn is_driver_cache(path: &str) -> bool {
    in_driver_cache(path, relocated_driver_cache())
}

fn in_driver_cache(path: &str, relocated: Option<&str>) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains("\\nvidia\\dxcache\\")
        || lower.contains("\\nvidia\\nv_cache\\")
        || lower.contains("\\nv_cache\\")
        || relocated.is_some_and(|dir| lower.starts_with(dir) && lower.ends_with(".nvph"))
}

/// Resolves `%LOCALAPPDATA%\NVIDIA\DXCache` once to its lowercase NT device
/// prefix (`\device\harddiskvolume...\`) so NTFS junctions/symlinks relocating
/// NVIDIA's cache folder still match `.nvph` mappings (`54-opex 7914410`).
fn relocated_driver_cache() -> Option<&'static str> {
    static DIR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let local = std::env::var_os("LOCALAPPDATA")?;
        let dir = std::path::PathBuf::from(local).join("NVIDIA").join("DXCache");
        final_nt_path(&dir)
    })
    .as_deref()
}

fn final_nt_path(dir: &std::path::Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, GetFinalPathNameByHandleW, OPEN_EXISTING, VOLUME_NAME_NT,
    };
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: NUL-terminated path; zero access rights, directory handle only to query its NT path.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return None;
    }
    let mut name = [0u16; 1024];
    // SAFETY: valid open handle; writes at most `name.len()` UTF-16 code units.
    let n = unsafe {
        GetFinalPathNameByHandleW(handle, name.as_mut_ptr(), name.len() as u32, VOLUME_NAME_NT)
    };
    // SAFETY: closes the handle opened above.
    unsafe { CloseHandle(handle) };
    let n = n as usize;
    (n > 0 && n < name.len()).then(|| cache_prefix(&String::from_utf16_lossy(&name[..n])))?
}

/// Normalizes an NT device path to lowercase with one trailing backslash so
/// `...\DXCache2` never matches, rejecting bare volume roots.
fn cache_prefix(nt: &str) -> Option<String> {
    let trimmed = nt.trim_end_matches('\\');
    let rest = trimmed.strip_prefix("\\Device\\")?;
    // Require at least volume + one directory component.
    (rest.matches('\\').count() >= 1).then(|| format!("{}\\", trimmed.to_ascii_lowercase()))
}

/// Starts the thread once (the frame line's second calls this).
pub(crate) fn second() {
    spawn_dxcache_prune_once();
    crate::memman::start();
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let every = every();
        if every == 0 {
            if crate::vendor::vendor() == crate::vendor::NVIDIA {
                tracing::info!(
                    "driver shader cache: left in the working set (LARP_DRIVER_CACHE_TRIM=0)"
                );
            } else {
                tracing::info!(
                    vendor = crate::vendor::name(crate::vendor::vendor()),
                    "driver shader cache: trim disabled by default on non-NVIDIA (set LARP_DRIVER_CACHE_TRIM=60 to opt in)"
                );
            }
            return;
        }
        let _ = std::thread::Builder::new()
            .name("larp driver cache trim".into())
            .spawn(move || run(every));
    });
}

static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());
static EARLY_PENDING: AtomicBool = AtomicBool::new(false);
static RETRIM_PENDING: AtomicBool = AtomicBool::new(false);
static PRESSURE_LATCH: AtomicBool = AtomicBool::new(false);
static PRESSURE_WAKE_PENDING: AtomicBool = AtomicBool::new(false);
static WARM_MAPPED: AtomicBool = AtomicBool::new(false);
static COLD_COMPILED: AtomicBool = AtomicBool::new(false);
static LAST_MAPPED_MB: AtomicU64 = AtomicU64::new(0);
static ONE_SHOT_TRIMMED_MB: AtomicU64 = AtomicU64::new(0);
static TRIMMED_VIEWS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Checks for a rising edge into low physical RAM (`available < low_mb`) with
/// `PRESSURE_HYSTERESIS_MB` recovery hysteresis (`V6-C2`) and immediately wakes
/// the DXCache trim thread on transition instead of waiting for the 60–300 s
/// idle poll timer. Returns `true` iff a rising edge occurred.
pub(crate) fn physical_pressure_rose() -> bool {
    if !active() {
        return false;
    }
    let low = low_mb();
    if low == 0 {
        PRESSURE_LATCH.store(false, Ordering::Release);
        return false;
    }
    let Some(available) = crate::host::available_physical_ram() else {
        return false;
    };
    let rose = pressure_rose_transition(&PRESSURE_LATCH, available, low);
    if rose {
        PRESSURE_WAKE_PENDING.store(true, Ordering::Release);
        if crate::host::host_if_initialized().is_some() {
            second();
            let (lock, cv) = &WAKE;
            let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
            *pending = true;
            cv.notify_one();
        }
    }
    rose
}

/// Whether the startup NVIDIA DXCache warm-map found or triggered a large
/// (`>= 1 GiB`) mapped cache file (`01-vodka a40d8cf`).
pub(crate) fn warm_mapped() -> bool {
    WARM_MAPPED.load(Ordering::Relaxed)
}

/// Pure predicate for [`cold_dxcache`]: only native Windows NVIDIA hosts with
/// `drivercache` trimming active, no `>= 1 GiB` `DXCache\*.nvph` view mapped
/// yet, and no completed in-world cold compile yet can hit NVIDIA's first-time
/// 4–12 s synchronous `.nvph` mapping stall on an uncached PSO compile (`V5-A4`).
fn cold_dxcache_for(
    active: bool,
    is_native_nvidia: bool,
    warm_mapped: bool,
    cold_compiled: bool,
) -> bool {
    active && is_native_nvidia && !warm_mapped && !cold_compiled
}

/// Whether an uncached in-world PSO compile can still trigger NVIDIA's initial
/// lazy multi-GiB `DXCache\*.nvph` map (`V5-A4`).
pub(crate) fn cold_dxcache() -> bool {
    let is_native_nvidia =
        !crate::host::on_wine() && crate::host::host().is_some_and(|h| h.is_nvidia());
    cold_dxcache_for(
        active(),
        is_native_nvidia,
        warm_mapped(),
        COLD_COMPILED.load(Ordering::Relaxed),
    )
}

/// Records that an in-world cold PSO compile completed (`blobs::MADE` advanced
/// after startup hold ended). On native Windows NVIDIA where startup skipped
/// probing (`MADE == 0`), this marks `.nvph` as no longer cold-unmapped and
/// wakes the trim thread once (subject to `should_keep_warm` on `>= 48 GiB`
/// hosts) so any late-mapped `.nvph` view is trimmed once cleanly (`V5-A4`).
pub(crate) fn note_cold_compile() {
    if crate::host::on_wine() || !crate::host::host().is_some_and(|h| h.is_nvidia()) {
        return;
    }
    if !COLD_COMPILED.swap(true, Ordering::AcqRel) && active() && !warm_mapped() {
        second();
        let (lock, cv) = &WAKE;
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        cv.notify_one();
    }
}

/// Last observed total mapped NVIDIA DXCache size in MiB.
pub(crate) fn last_mapped_mb() -> u64 {
    LAST_MAPPED_MB.load(Ordering::Relaxed)
}

/// Returns `true` when no `>= 1 GiB` NVIDIA DXCache mapping is present yet,
/// meaning the driver has not yet lazily mapped its disk cache (`01-vodka a40d8cf`).
fn needs_probe(views: &[(usize, usize)]) -> bool {
    !views.iter().any(|&(_, len)| len >= 1 << 30)
}

/// Requests an asynchronous re-trim of mapped DXCache views when an in-world
/// pipeline compile waits `>= 1 s` (`01-vodka a40d8cf`): the driver can fault a
/// previously trimmed mapping back in before returning from `Create*PipelineState`.
pub(crate) fn long_wait(preloading: bool) {
    if !active() || preloading {
        return;
    }
    if !RETRIM_PENDING.swap(true, Ordering::AcqRel) {
        second();
        let (lock, cv) = &WAKE;
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        cv.notify_one();
    }
}

/// Internal, never-dispatched compute PSO whose literal changes every launch
/// so NVIDIA's driver maps its `DXCache\*.nvph` file during startup rather than
/// causing a 4–12 s mid-gameplay freeze on the first uncached compile (`01-vodka a40d8cf`).
fn compile_probe() -> windows::core::Result<()> {
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    let device = &crate::host::host().ok_or_else(windows::core::Error::empty)?.device;
    let literal = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_millis() as u32;
    let source = format!(
        "RWByteAddressBuffer u : register(u0); [numthreads(1,1,1)] void main() {{ u.Store(0, {literal}u); }}"
    );
    let code = crate::host::compile(&source, s!("main"), s!("cs_5_0"))?;
    let params = [D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: 0, RegisterSpace: 0 },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let root = crate::host::root_signature_from_params(device, &params)?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    // SAFETY: root signature and shader bytecode live across creation.
    let result = unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
    result.map(drop)
}

fn run_probe_bounded() -> &'static str {
    use std::sync::mpsc::{RecvTimeoutError, channel};
    let (send, recv) = channel();
    let worker = std::thread::Builder::new()
        .name("larp-cache-probe".into())
        .spawn(move || {
            let _ = send.send(compile_probe().is_ok());
        });
    if worker.is_err() {
        return "spawn failed";
    }
    let received = {
        let _planned = crate::stall::planned_wait();
        recv.recv_timeout(Duration::from_secs(15))
    };
    match received {
        Ok(true) => "compiled",
        Ok(false) => "compile failed",
        Err(RecvTimeoutError::Timeout) => "timed out",
        Err(RecvTimeoutError::Disconnected) => "thread exited",
    }
}

/// Startup NVIDIA DXCache warm-map (`01-vodka a40d8cf`): if cold pipeline
/// compilation actually occurred (`blobs::MADE > 0`, or explicit `LARP_DXCACHE_WARM=1`)
/// and no `>= 1 GiB` `DXCache\*.nvph` mapping exists yet on native Windows NVIDIA,
/// compiles a unique never-dispatched probe PSO (bounded 15 s) so the driver maps its
/// cache now instead of freezing mid-gameplay for 4–12 s on the first uncached PSO,
/// then wakes [`trigger_early_trim`] asynchronously instead of looping `VirtualUnlock`
/// with 2 ms sleeps across multi-GiB views (which held `WorkingSetMutex` for 16–128 s
/// and stalled `vm_split`/`vm_map` mid-tour). When all boot pipelines loaded warm from
/// `ID3D12PipelineLibrary1` (`MADE == 0`), `auto` skips probing to avoid gratuitously
/// mapping multi-GiB `*.nvph` into RAM. Skippable via `LARP_DXCACHE_WARM=0`.
const LARGE_VIEW_BYTES: u64 = 1 << 30;
const RAM_MARGIN: u64 = 512 << 20;
/// With this much RAM free and one large file already mapped, only the largest
/// unmapped file plus [`ONE_FILE_MARGIN`] must fit (`01-vodka 01a27665`, `#4984`).
/// Below 16 GiB free, all unmapped large files plus [`RAM_MARGIN`] must fit.
const ONE_FILE_FREE: u64 = 16 << 30;
const ONE_FILE_MARGIN: u64 = 256 << 20;
/// When the driver-cache worker's cooldown ends (`c6e423b3`): published on every
/// pass (even a pass that found nothing to trim).
static RESTED_MS: AtomicU64 = AtomicU64::new(0);
const PRESSURE_RETRIM_COOLDOWN_MS: u64 = 60_000;

/// Opt-in hook called by `crate::ram::second`. Preserves `W15A-0`: returns
/// `false` unless `LARP_DRIVER_CACHE_RETRIM=1` is explicitly enabled and the
/// worker cooldown has expired.
pub(crate) fn on_low_ram(headroom: Option<(u64, u64)>) -> bool {
    if !retrim_enabled() || last_mapped_mb() == 0 {
        return false;
    }
    let Some((_, physical)) = headroom else {
        return false;
    };
    if physical >= (2 << 30) {
        return false;
    }
    let now = crate::host::now_ms();
    if now < RESTED_MS.load(Ordering::Relaxed) {
        return false;
    }
    RESTED_MS.store(now.saturating_add(PRESSURE_RETRIM_COOLDOWN_MS), Ordering::Relaxed);
    RETRIM_PENDING.store(true, Ordering::Release);
    let (lock, cv) = &WAKE;
    let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
    *pending = true;
    cv.notify_one();
    true
}

/// What the driver's folder holds for a startup probe to map (`01-vodka 01a27665`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Inventory {
    files: usize,
    bytes: u64,
    unmapped: u64,
    largest: u64,
}

impl Inventory {
    fn of(files: &[(String, u64)], mapped_paths: &[String]) -> Self {
        let mut all = Self { files: files.len(), ..Self::default() };
        for (name, size) in files {
            all.bytes = all.bytes.saturating_add(*size);
            if *size >= LARGE_VIEW_BYTES
                && !mapped_paths.iter().any(|path| {
                    path.rsplit('\\').next().unwrap_or_default().eq_ignore_ascii_case(name)
                })
            {
                all.unmapped = all.unmapped.saturating_add(*size);
                all.largest = all.largest.max(*size);
            }
        }
        all
    }
}

fn cache_dir() -> Option<std::path::PathBuf> {
    let local = std::env::var_os("LOCALAPPDATA")?;
    Some(std::path::PathBuf::from(local).join("NVIDIA").join("DXCache"))
}

/// Top-level NVIDIA DXCache file inventory `(name, len)` without opening files
/// (`01-vodka b968b0a`, `#4984`). Capped at 65,536 entries.
fn cache_inventory(dir: &std::path::Path) -> Option<Vec<(String, u64)>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(Vec::new()),
        Err(_) => return None,
    };
    let mut files = Vec::new();
    for (i, entry) in entries.enumerate() {
        if i >= 65_536 {
            return None;
        }
        let entry = entry.ok()?;
        let metadata = entry.metadata().ok()?;
        if metadata.is_file() {
            files.push((entry.file_name().into_string().ok()?, metadata.len()));
        }
    }
    Some(files)
}

/// Matches disk cache files against NT leaf names across NTFS junctions
/// (`01-vodka b968b0a`, `#4984`). Returns total bytes of unmapped `>= 1 GiB` files.
#[cfg(test)]
fn unmapped_large_bytes(files: &[(String, u64)], mapped_paths: &[String]) -> u64 {
    files
        .iter()
        .filter(|(name, size)| {
            *size >= LARGE_VIEW_BYTES
                && !mapped_paths.iter().any(|path| {
                    path.rsplit('\\').next().unwrap_or_default().eq_ignore_ascii_case(name)
                })
        })
        .fold(0u64, |sum, (_, size)| sum.saturating_add(*size))
}

/// Free RAM required to probe `files` (`None`: unknown refuses the probe).
/// On `>= 16 GiB` free with one large file already mapped, checks the largest
/// unmapped file + `256 MiB`; below `16 GiB` free (or when nothing is mapped
/// yet), checks all unmapped large files + `512 MiB` (`01-vodka 01a27665`).
fn probe_ram(free: u64, first: bool, files: Option<Inventory>) -> Option<u64> {
    let files = files?;
    let all = if first { files.bytes } else { files.unmapped }.checked_add(RAM_MARGIN)?;
    let one = files.largest.saturating_add(ONE_FILE_MARGIN);
    Some(if !first && free >= ONE_FILE_FREE { all.min(one) } else { all })
}

/// Decides whether repeat-launch startup (`MADE == 0`) should probe for an unmapped
/// large NVIDIA DXCache file while keeping low-RAM hosts safe (`#4984`, `01a27665`,
/// `9c450bb5`). Refuses when the folder inventory is unknown (`None`) or empty.
fn should_probe_repeat_launch(
    made: u64,
    first: bool,
    files: Option<Inventory>,
    avail_phys: Option<u64>,
) -> bool {
    if made > 0 {
        return true;
    }
    let Some(files) = files else {
        return false;
    };
    if files.files == 0 || (!first && files.unmapped == 0) {
        return false;
    }
    let Some(free) = avail_phys else {
        return false;
    };
    probe_ram(free, first, Some(files)).is_some_and(|needed| free >= needed)
}

/// Returns mapped DXCache NT paths for views `>= LARGE_VIEW_BYTES` (no locks held).
fn find_mapped_cache_paths() -> Vec<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut paths = Vec::new();
    let mut views = Vec::new();
    let _ = find_stepped_matching(0, LARGE_VIEW_BYTES as usize, &mut views, None, |base, name| {
        // SAFETY: our own process; `name` holds that many UTF-16 code units.
        let n = unsafe {
            K32GetMappedFileNameW(
                GetCurrentProcess(),
                base as *const _,
                name.as_mut_ptr(),
                name.len() as u32,
            )
        };
        if n == 0 {
            return false;
        }
        let path = String::from_utf16_lossy(&name[..n as usize]);
        if is_driver_cache(&path) {
            paths.push(path);
            true
        } else {
            false
        }
    });
    paths
}

/// NVIDIA `DXCache` 4 GiB `.toc` overflow guard constants (`WL30-A05` Part 2,
/// clean-room, zero `winsqlite3.dll`).
const DXCACHE_PRUNE_TRIGGER_BYTES: u64 = 3_900 << 20;
const DXCACHE_PRUNE_TARGET_BYTES: u64 = 3 << 30;
const DXCACHE_PRUNE_MIN_AGE: Duration = Duration::from_secs(3600);

#[derive(Debug, Default, PartialEq, Eq)]
struct DxcachePruneReport {
    total_before: u64,
    remaining_bytes: u64,
    freed_bytes: u64,
    pruned_groups: usize,
    pruned_files: usize,
    skipped_locked: usize,
}

fn dxcache_group_stem(name: &str) -> String {
    match name.rsplit_once('.') {
        Some((stem, _)) if !stem.is_empty() => stem.to_ascii_lowercase(),
        _ => name.to_ascii_lowercase(),
    }
}

/// Atomically locks every file in `paths` with `DELETE` access and `share_mode=0`,
/// marks them `FileDispositionInfo { DeleteFile: 1 }`, and closes the handles so
/// locked/in-use files are skipped cleanly with zero TOCTOU race and zero partial
/// group deletions (keeping `.nvph`/`.bin` + `.toc` pairs coherent).
#[cfg(windows)]
fn delete_group_if_unlocked(paths: &[std::path::PathBuf]) -> Result<(), ()> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_DISPOSITION_INFO, FILE_FLAGS_AND_ATTRIBUTES, FileDispositionInfo,
        OPEN_EXISTING, SetFileInformationByHandle,
    };
    const DELETE_ACCESS: u32 = 0x0001_0000;
    const FILE_READ_ATTRIBUTES: u32 = 0x0080;

    struct OwnedHandles(Vec<HANDLE>);
    impl Drop for OwnedHandles {
        fn drop(&mut self) {
            for h in self.0.drain(..) {
                // SAFETY: each handle in `self.0` was opened here and is closed once.
                unsafe { CloseHandle(h) };
            }
        }
    }

    let mut handles = OwnedHandles(Vec::with_capacity(paths.len()));
    for path in paths {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        // SAFETY: NUL-terminated path; `share_mode = 0` rejects any file held open by another process.
        let h = unsafe {
            CreateFileW(
                wide.as_ptr(),
                DELETE_ACCESS | FILE_READ_ATTRIBUTES,
                0,
                std::ptr::null(),
                OPEN_EXISTING,
                0 as FILE_FLAGS_AND_ATTRIBUTES,
                std::ptr::null_mut(),
            )
        };
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            return Err(());
        }
        handles.0.push(h);
    }

    let mark = FILE_DISPOSITION_INFO { DeleteFile: true };
    let unmark = FILE_DISPOSITION_INFO { DeleteFile: false };
    for (idx, &h) in handles.0.iter().enumerate() {
        // SAFETY: valid handle opened with `DELETE` access and initialized disposition struct.
        let ok = unsafe {
            SetFileInformationByHandle(
                h,
                FileDispositionInfo,
                (&raw const mark).cast(),
                size_of::<FILE_DISPOSITION_INFO>() as u32,
            )
        };
        if ok == 0 {
            for &prev in &handles.0[..idx] {
                // SAFETY: rollback earlier marks in this group so no half-deleted pair remains.
                unsafe {
                    SetFileInformationByHandle(
                        prev,
                        FileDispositionInfo,
                        (&raw const unmark).cast(),
                        size_of::<FILE_DISPOSITION_INFO>() as u32,
                    );
                }
            }
            return Err(());
        }
    }
    Ok(())
}

#[cfg(not(windows))]
fn delete_group_if_unlocked(_paths: &[std::path::PathBuf]) -> Result<(), ()> {
    Err(())
}

/// Scans top-level regular files in `dir` and, when total size exceeds
/// `trigger_bytes`, removes oldest unlocked stem groups strictly older than
/// `min_age` until remaining bytes drop to `<= target_bytes`.
fn prune_dxcache_dir(
    dir: &std::path::Path,
    now: std::time::SystemTime,
    trigger_bytes: u64,
    target_bytes: u64,
    min_age: Duration,
) -> DxcachePruneReport {
    use std::collections::HashMap;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return DxcachePruneReport::default();
    };
    struct Group {
        bytes: u64,
        newest: Option<std::time::SystemTime>,
        all_dated: bool,
        paths: Vec<std::path::PathBuf>,
    }
    let mut groups: HashMap<String, Group> = HashMap::new();
    let mut total_before = 0u64;
    for (i, entry) in entries.enumerate() {
        if i >= 65_536 {
            return DxcachePruneReport::default();
        }
        let Ok(entry) = entry else {
            continue;
        };
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        // Never traverse directories, symlinks, or NTFS junctions.
        if !ft.is_file() {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        let len = meta.len();
        total_before = total_before.saturating_add(len);
        let modified = meta.modified().ok();
        let name = entry.file_name();
        let stem = dxcache_group_stem(&name.to_string_lossy());
        let g = groups.entry(stem).or_insert_with(|| Group {
            bytes: 0,
            newest: None,
            all_dated: true,
            paths: Vec::new(),
        });
        g.bytes = g.bytes.saturating_add(len);
        g.paths.push(entry.path());
        match modified {
            Some(t) => g.newest = Some(g.newest.map_or(t, |cur| cur.max(t))),
            None => g.all_dated = false,
        }
    }

    let mut report = DxcachePruneReport {
        total_before,
        remaining_bytes: total_before,
        ..DxcachePruneReport::default()
    };
    if total_before <= trigger_bytes {
        return report;
    }

    let mut eligible: Vec<(std::time::SystemTime, Group)> = groups
        .into_values()
        .filter_map(|g| {
            let newest = g.newest?;
            if !g.all_dated {
                return None;
            }
            let age = now.duration_since(newest).ok()?;
            (age > min_age).then_some((newest, g))
        })
        .collect();
    eligible.sort_by_key(|(newest, _)| *newest);

    for (_, g) in eligible {
        if report.remaining_bytes <= target_bytes {
            break;
        }
        if delete_group_if_unlocked(&g.paths).is_ok() {
            report.pruned_groups += 1;
            report.pruned_files += g.paths.len();
            report.freed_bytes = report.freed_bytes.saturating_add(g.bytes);
            report.remaining_bytes = report.remaining_bytes.saturating_sub(g.bytes);
        } else {
            report.skipped_locked += 1;
        }
    }
    report
}

/// One-shot below-normal startup guard keeping NVIDIA `DXCache` under the 4 GiB
/// `.toc` overflow cliff (`> 3,900 MiB` -> oldest unlocked `> 1 h` pruned to
/// `3 GiB`; zero `winsqlite3.dll`).
fn spawn_dxcache_prune_once() {
    if crate::host::on_wine() || !crate::host::host().is_some_and(|h| h.is_nvidia()) {
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("larp-dxcache-prune".into())
            .spawn(|| {
                // SAFETY: standard Win32 priority adjustment for current background thread.
                unsafe {
                    windows_sys::Win32::System::Threading::SetThreadPriority(
                        windows_sys::Win32::System::Threading::GetCurrentThread(),
                        windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL as i32,
                    );
                }
                let Some(dir) = cache_dir() else {
                    return;
                };
                let report = prune_dxcache_dir(
                    &dir,
                    std::time::SystemTime::now(),
                    DXCACHE_PRUNE_TRIGGER_BYTES,
                    DXCACHE_PRUNE_TARGET_BYTES,
                    DXCACHE_PRUNE_MIN_AGE,
                );
                if report.total_before > DXCACHE_PRUNE_TRIGGER_BYTES {
                    tracing::info!(
                        before_mb = report.total_before >> 20,
                        after_mb = report.remaining_bytes >> 20,
                        freed_mb = report.freed_bytes >> 20,
                        pruned_groups = report.pruned_groups,
                        pruned_files = report.pruned_files,
                        skipped_locked = report.skipped_locked,
                        "driver shader cache: startup NVIDIA DXCache 4 GiB .toc overflow guard pruned oldest unlocked entries"
                    );
                }
            });
    });
}

pub(crate) fn warm_at_startup() {
    if crate::host::on_wine() || !crate::host::host().is_some_and(|h| h.is_nvidia()) {
        return;
    }
    spawn_dxcache_prune_once();
    let env_warm = std::env::var("LARP_DXCACHE_WARM").ok();
    let mode = env_warm.as_deref().map(str::trim);
    if matches!(mode, Some("0" | "off" | "false" | "no")) {
        tracing::info!("driver shader cache: startup warm-map disabled (LARP_DXCACHE_WARM=0)");
        return;
    }
    let force_on = matches!(mode, Some("1" | "on" | "true" | "yes"));
    let made = crate::pipeline::blobs::MADE.load(Ordering::Relaxed);
    let avail_early = crate::host::available_physical_ram();
    let (files, first) = if !force_on && made == 0 {
        let mapped_paths = find_mapped_cache_paths();
        let first = mapped_paths.is_empty();
        let inv = cache_dir()
            .and_then(|dir| cache_inventory(&dir))
            .map(|list| Inventory::of(&list, &mapped_paths));
        (inv, first)
    } else {
        (None, true)
    };
    if !force_on && !should_probe_repeat_launch(made, first, files, avail_early) {
        tracing::info!(
            unmapped_mb = files.map(|f| f.unmapped >> 20),
            largest_mb = files.map(|f| f.largest >> 20),
            avail_mb = avail_early.map(|b| b >> 20),
            "driver shader cache: startup warm-map skipped (all boot pipelines warm; no probeable unmapped >=1 GiB DXCache)"
        );
        return;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // Keep background VAS scans + shader cache probe below render/encode threads.
        // SAFETY: standard Win32 priority call on current thread.
        unsafe {
            windows_sys::Win32::System::Threading::SetThreadPriority(
                windows_sys::Win32::System::Threading::GetCurrentThread(),
                windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL as i32,
            );
        }
        let started = Instant::now();
        let total_mb = crate::host::total_physical_ram().unwrap_or(0) >> 20;
        let avail_before_mb = crate::host::available_physical_ram().unwrap_or(0) >> 20;
        let mut views = find_full();
        let forced = force_on || needs_probe(&views);
        // NOTE: Do not skip `run_probe_bounded()` on <= 32 GiB hosts or unmap NVIDIA's
        // `.nvph` view (owned by `nvwgf2umx.dll`), as leaving `WARM_MAPPED == false`
        // risks re-introducing `4.1.0`'s 4.5 s `.nvph` cold-PSO stall (compute/lasting
        // waits still block up to 10 s in `pipeline/make.rs`). Instead, the follow-up
        // `is_early` trim paces `VirtualUnlock` at `EARLY_TRIM_PAUSE_EVERY_BOOT` so
        // clean `.nvph` pages return to Standby ~16x faster before world entry.
        let status = if forced {
            let s = run_probe_bounded();
            views = find_full();
            s
        } else {
            "already mapped"
        };
        let avail_after_mb = crate::host::available_physical_ram().unwrap_or(0) >> 20;
        let mapped = !needs_probe(&views);
        WARM_MAPPED.store(mapped, Ordering::Relaxed);
        if active() && views.iter().any(|&(_, len)| len >= MIN_VIEW_BYTES) {
            trigger_early_trim();
        }
        tracing::info!(
            forced,
            status,
            views = views.len(),
            mapped_mb = last_mapped_mb(),
            total_mb,
            avail_before_mb,
            avail_after_mb,
            warm_mapped = mapped,
            elapsed_ms = started.elapsed().as_millis(),
            "driver shader cache: startup warm-map"
        );
    });
}

/// Wakes the driver shader-cache trim thread once right after pipeline warmup
/// drains so NVIDIA `DXCache\*.nvph` boot working-set bloat is released before
/// world entry rather than waiting for the first 60-second timer tick.
pub(crate) fn trigger_early_trim() {
    static TRIGGERED: std::sync::Once = std::sync::Once::new();
    TRIGGERED.call_once(|| {
        EARLY_PENDING.store(true, Ordering::Release);
        second();
        let (lock, cv) = &WAKE;
        let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        cv.notify_one();
    });
}

fn run(every: u64) {
    // Keep background VAS scans below gameplay/render/lander threads.
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
        };
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
    let mut done = Vec::new();
    let mut one_shot_done = false;
    let low_mb = low_mb();
    let retrim_on = retrim_enabled();
    let mut looks = 0u32;
    let base_period = Duration::from_secs(every);
    let mut period = Duration::from_secs(ONCE_EMPTY_RETRY_SECS.min(every));
    let mut zero_gain_streak = 0u32;
    let mut next_pressure_at: Option<Instant> = None;
    let mut last_empty_made: Option<u64> = None;
    let mut partial_offsets: Vec<(usize, usize)> = Vec::new();
    let mut interrupted_streak = 0u32;
    loop {
        {
            let (lock, cv) = &WAKE;
            let deadline = Instant::now() + period;
            let mut pending = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*pending {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (g, res) = cv.wait_timeout(pending, rem).unwrap_or_else(|e| e.into_inner());
                pending = g;
                if res.timed_out() {
                    break;
                }
            }
            *pending = false;
        }
        if crate::pipeline::exiting() {
            return;
        }
        looks = looks.saturating_add(1);
        RESTED_MS.store(
            crate::host::now_ms().saturating_add(PRESSURE_RETRIM_COOLDOWN_MS),
            Ordering::Relaxed,
        );
        let is_early = EARLY_PENDING.swap(false, Ordering::AcqRel);
        let raw_retrim = RETRIM_PENDING.swap(false, Ordering::AcqRel);
        let is_pressure_wake = PRESSURE_WAKE_PENDING.swap(false, Ordering::AcqRel);
        // Win #007: check available RAM / keep-warm BEFORE walking the entire
        // process VAS with `VirtualQuery` + `K32GetMappedFileNameW` (saves ~641 ms
        // of NT kernel CPU per 10s on >= 32 GB hosts!). Always allow the one-shot
        // post-warmup trim even on 32-64 GB PCs (unless explicitly disabled via
        // `LARP_DRIVER_CACHE_TRIM=0` or `LARP_DRIVER_CACHE_KEEP_WARM=1`) so dead
        // boot-scanned `*.nvph` views leave the working set once, then park.
        let mut available = crate::host::available_physical_ram().unwrap_or(u64::MAX);
        let _ = pressure_rose_transition(&PRESSURE_LATCH, available, low_mb);
        let mut short_mem = short_of_memory(available, low_mb);
        let now_check = Instant::now();
        let retrim_cooldown_ok = next_pressure_at.is_none_or(|at| now_check >= at);
        let mut is_retrim = raw_retrim && (short_mem || (should_retrim_after_long_wait(available, low_mb) && retrim_cooldown_ok));
        if raw_retrim && !is_retrim {
            tracing::debug!(
                avail_mb = available >> 20,
                low_mb,
                "driver shader cache: skipping long_wait re-trim with healthy free RAM or active cooldown"
            );
        }
        if should_skip_for_keep_warm(
            is_early,
            is_retrim,
            one_shot_done,
            crate::host::total_physical_ram(),
            available,
            keep_warm_env(),
        ) {
            static LOGGED_KEEP_WARM: AtomicBool = AtomicBool::new(false);
            if !LOGGED_KEEP_WARM.swap(true, Ordering::Relaxed) {
                tracing::info!(
                    avail_mb = available >> 20,
                    one_shot_done,
                    "driver shader cache: keeping *.nvph warm in RAM (LARP_DRIVER_CACHE_KEEP_WARM=0 restores trim)"
                );
            }
            if one_shot_done || looks >= LOOKS {
                period = base_period.max(Duration::from_secs(IDLE_POLL_SECS));
            }
            continue;
        }
        let defer_for_busy = should_defer_for_busy(is_retrim, short_mem, one_shot_done);
        if defer_for_busy {
            let mut busy_defers = 0u32;
            while !short_mem && pipeline_busy() && busy_defers < MAX_BUSY_DEFERS_PER_LOOK {
                if crate::pipeline::exiting() {
                    return;
                }
                busy_defers += 1;
                wait_defer_poll(Duration::from_secs(BUSY_DEFER_POLL_SECS));
                if crate::pipeline::exiting() {
                    return;
                }
                available = crate::host::available_physical_ram().unwrap_or(u64::MAX);
                let _ = pressure_rose_transition(&PRESSURE_LATCH, available, low_mb);
                short_mem = short_of_memory(available, low_mb);
                if raw_retrim && short_mem {
                    is_retrim = true;
                }
            }
            if !short_mem && pipeline_busy() {
                tracing::debug!(
                    looks,
                    busy_defers,
                    bg_gfx_pending = crate::pipeline::make::bg_gfx_pending_count(),
                    making_now = crate::pipeline::make::making_now(),
                    "driver shader cache: trim deferred while pipelines are pending/compiling"
                );
                if is_retrim {
                    interrupted_streak = interrupted_streak.saturating_add(1);
                    if interrupted_streak <= MAX_NON_SHORT_INTERRUPTED_RETRIES {
                        RETRIM_PENDING.store(true, Ordering::Release);
                        period = interrupted_retry_period(base_period, looks, interrupted_streak, false);
                    } else {
                        interrupted_streak = 0;
                        period = base_period.max(Duration::from_secs(IDLE_POLL_SECS));
                    }
                } else {
                    period = if looks >= LOOKS {
                        base_period.max(Duration::from_secs(IDLE_POLL_SECS))
                    } else {
                        Duration::from_secs(BUSY_DEFER_POLL_SECS)
                    };
                }
                continue;
            }
        }
        // Once the one-shot post-warmup trim has completed, or when no cold pipelines
        // compiled past the bounded discovery window, skip VAS walks unless RAM is
        // under `low_mb` pressure or `long_wait()` requested a retrim (`V4-A12`, `W15A-0`).
        let blobs_made = crate::pipeline::blobs::MADE.load(Ordering::Relaxed);
        if is_pressure_wake && !short_mem {
            tracing::debug!(
                avail_mb = available >> 20,
                low_mb,
                "driver shader cache: pressure wake cleared before trim"
            );
        }
        let retry_one_shot = !one_shot_done && looks <= LOOKS;
        let effective_is_early = is_early || retry_one_shot;
        let effective_last_empty = if retry_one_shot { None } else { last_empty_made };
        if should_skip_scan(
            effective_is_early,
            is_retrim,
            short_mem,
            one_shot_done || !done.is_empty(),
            WARM_MAPPED.load(Ordering::Relaxed),
            blobs_made,
            effective_last_empty,
        ) {
            if one_shot_done || !done.is_empty() || last_empty_made == Some(blobs_made) {
                period = base_period.max(Duration::from_secs(IDLE_POLL_SECS));
            }
            continue;
        }
        let t_find = Instant::now();
        let raw_found = if is_retrim {
            find_full()
        } else if let Some(cached) = cached_find()
            && (!effective_is_early || !cached.is_empty())
        {
            cached
        } else {
            find_full()
        };
        let found: Vec<(usize, usize)> = raw_found.into_iter().filter(|&(_, len)| len >= MIN_VIEW_BYTES).collect();
        prune_partial_offsets(&mut partial_offsets, &found);
        let find_ms = t_find.elapsed().as_millis();
        if !needs_probe(&found) {
            WARM_MAPPED.store(true, Ordering::Relaxed);
        }
        if found.is_empty() {
            last_empty_made = Some(blobs_made);
            if retrim_on && short_mem {
                period = pressure_retrim_period(base_period, true, true, zero_gain_streak);
            } else if !one_shot_done && looks < LOOKS {
                period = Duration::from_secs(ONCE_EMPTY_RETRY_SECS.min(every));
            } else {
                period = base_period.max(Duration::from_secs(IDLE_POLL_SECS));
            }
            continue;
        }
        last_empty_made = None;
        let views = fresh(found.clone(), &done);
        let now = Instant::now();
        let pressure_ready = next_pressure_at.is_none_or(|at| now >= at);
        let (views, again) = if is_retrim {
            (found, true)
        } else if views.is_empty() && short_mem && pressure_ready {
            (found, true)
        } else {
            (views, false)
        };
        if views.is_empty() {
            if retrim_on && short_mem {
                let target = next_pressure_at
                    .map(|at| {
                        at.saturating_duration_since(now)
                            .max(Duration::from_secs(1))
                    })
                    .unwrap_or_else(|| pressure_retrim_period(base_period, true, true, zero_gain_streak));
                period = target.min(Duration::from_secs(MAX_PRESSURE_BACKOFF_SECS));
            } else if one_shot_done || looks >= LOOKS {
                let target = next_pressure_at
                    .map(|at| at.saturating_duration_since(now).max(base_period))
                    .unwrap_or_else(|| base_period.max(Duration::from_secs(IDLE_POLL_SECS)));
                period = target.min(Duration::from_secs(MAX_PRESSURE_BACKOFF_SECS));
            }
            continue;
        }
        let before = working_set();
        let t_unlock = Instant::now();
        let in_world = crate::hitch::world_frames_drawn() > 0;
        let fast_boot_trim = is_early || (!again && !one_shot_done);
        let pause = trim_pause(fast_boot_trim);
        let pause_every = trim_pause_every(fast_boot_trim, in_world);
        let mut completed_views = Vec::with_capacity(views.len());
        let mut bytes_unlocked = 0u64;
        let mut interrupted = false;
        let mut any_unmapped = false;
        let emergency_mem = !should_interrupt_for_busy(short_mem);
        for &(base, len) in &views {
            if crate::pipeline::exiting() {
                return;
            }
            let start_offset = if again && short_mem {
                clear_partial_offset(&mut partial_offsets, base);
                0
            } else {
                partial_offset_for(&partial_offsets, base).min(len)
            };
            let outcome = take_out_budgeted(
                base,
                start_offset,
                len,
                pause,
                pause_every,
                None,
                || stop_trim(emergency_mem),
            );
            bytes_unlocked = bytes_unlocked.saturating_add(outcome.bytes_unlocked);
            if outcome.completed {
                clear_partial_offset(&mut partial_offsets, base);
                completed_views.push((base, len));
            } else if outcome.unmapped {
                clear_partial_offset(&mut partial_offsets, base);
                any_unmapped = true;
            } else {
                set_partial_offset(&mut partial_offsets, base, outcome.next_offset);
                interrupted = true;
                break;
            }
        }
        if crate::pipeline::exiting() {
            return;
        }
        let unlock_ms = t_unlock.elapsed().as_millis();
        let after = working_set();
        let avail_after = crate::host::available_physical_ram().unwrap_or(0);
        let freed = before.saturating_sub(after);
        let mb = |b: u64| b >> 20;
        if again {
            record_trimmed_views(&completed_views, &mut done);
            if !completed_views.is_empty() {
                one_shot_done = true;
            }
            if interrupted {
                interrupted_streak = interrupted_streak.saturating_add(1);
                let retry_short = short_mem || short_of_memory(avail_after, low_mb);
                if retry_short || interrupted_streak <= MAX_NON_SHORT_INTERRUPTED_RETRIES {
                    RETRIM_PENDING.store(true, Ordering::Release);
                    period = interrupted_retry_period(base_period, looks, interrupted_streak, retry_short);
                } else {
                    interrupted_streak = 0;
                    period = base_period.max(Duration::from_secs(IDLE_POLL_SECS));
                }
                tracing::debug!(
                    looks,
                    interrupted_streak,
                    unlock_ms,
                    unlocked_mb = mb(bytes_unlocked),
                    freed_mb = mb(freed),
                    bg_gfx_pending = crate::pipeline::make::bg_gfx_pending_count(),
                    making_now = crate::pipeline::make::making_now(),
                    "driver shader cache: re-trim paused while pipelines are pending/compiling"
                );
                continue;
            }
            interrupted_streak = 0;
            if freed < MIN_PRESSURE_GAIN_BYTES {
                zero_gain_streak = zero_gain_streak.saturating_add(1);
                let cooldown = pressure_retrim_period(base_period, short_mem, retrim_on, zero_gain_streak);
                next_pressure_at = Some(Instant::now() + cooldown);
                period = cooldown;
                tracing::debug!(
                    "driver shader cache: low-RAM re-trim freed {} MB (< {} MB); backing off for {}s (working set {} -> {} MB)",
                    mb(freed),
                    mb(MIN_PRESSURE_GAIN_BYTES),
                    cooldown.as_secs(),
                    mb(before),
                    mb(after),
                );
            } else {
                zero_gain_streak = 0;
                next_pressure_at = if !short_mem {
                    Some(Instant::now() + Duration::from_secs(60))
                } else {
                    None
                };
                period = pressure_retrim_period(base_period, short_mem, retrim_on, 0);
                let reason = if short_mem {
                    format!("under LARP_DRIVER_CACHE_PRESSURE_MB {low_mb}")
                } else {
                    format!("after >= 1 s PSO compile wait; LARP_DRIVER_CACHE_PRESSURE_MB {low_mb}")
                };
                tracing::info!(
                    find_ms,
                    unlock_ms,
                    pause_every,
                    pressure_wake = is_pressure_wake,
                    unlocked_mb = mb(bytes_unlocked),
                    freed_mb = mb(freed),
                    avail_after_mb = mb(avail_after),
                    "driver shader cache: the PC has {} MB available ({reason}): {} views of {} MB taken out of the working set again; the working set {} -> {} MB",
                    mb(available),
                    completed_views.len(),
                    mb(completed_views.iter().map(|v| v.1 as u64).sum()),
                    mb(before),
                    mb(after),
                );
            }
        } else {
            zero_gain_streak = 0;
            next_pressure_at = None;
            record_trimmed_views(&completed_views, &mut done);
            let finish_one_shot = !interrupted && (!completed_views.is_empty() || !any_unmapped);
            if finish_one_shot {
                one_shot_done = true;
            }
            let total_unlocked_mb = if bytes_unlocked > 0 {
                ONE_SHOT_TRIMMED_MB.fetch_add(mb(bytes_unlocked), Ordering::Relaxed)
                    + mb(bytes_unlocked)
            } else {
                ONE_SHOT_TRIMMED_MB.load(Ordering::Relaxed)
            };
            if interrupted {
                interrupted_streak = interrupted_streak.saturating_add(1);
            } else {
                interrupted_streak = 0;
            }
            // Park permanently at `IDLE_POLL_SECS` (300 s) once the one-shot pass
            // completes unless physical RAM is already tight with opt-in
            // `LARP_DRIVER_CACHE_RETRIM=1` (`W15A-0`).
            let retry_short = short_mem || short_of_memory(avail_after, low_mb);
            period = if interrupted && !one_shot_done {
                interrupted_retry_period(base_period, looks, interrupted_streak, retry_short)
            } else if retrim_on && short_of_memory(avail_after, low_mb) {
                pressure_retrim_period(base_period, true, true, 0)
            } else {
                base_period.max(Duration::from_secs(IDLE_POLL_SECS))
            };
            tracing::info!(
                one_shot = finish_one_shot,
                early = is_early,
                interrupted,
                find_ms,
                unlock_ms,
                pause_every,
                views = completed_views.len(),
                views_mb = mb(completed_views.iter().map(|v| v.1 as u64).sum()),
                unlocked_mb = mb(bytes_unlocked),
                total_unlocked_mb,
                freed_mb = mb(freed),
                ws_before_mb = mb(before),
                ws_after_mb = mb(after),
                avail_before_mb = mb(available),
                avail_after_mb = mb(avail_after),
                "driver shader cache: {} views of {} MB taken out of the working set once{} (unlocked {} MB, WS freed {} MB); parking unless low-RAM pressure (LARP_DRIVER_CACHE_TRIM=0 disables)",
                completed_views.len(),
                mb(completed_views.iter().map(|v| v.1 as u64).sum()),
                if is_early { " (post-warmup)" } else if looks > LOOKS { " (mapped late)" } else { "" },
                mb(bytes_unlocked),
                mb(freed),
            );
        }
    }
}

/// The views of `found` whose base is not among those taken out already.
fn fresh(found: Vec<(usize, usize)>, done: &[usize]) -> Vec<(usize, usize)> {
    found.into_iter().filter(|v| !done.contains(&v.0)).collect()
}

/// Records trimmed view base addresses in both `run()`'s local `done` list and
/// the global `TRIMMED_VIEWS` set without duplicates.
fn record_trimmed_views(views: &[(usize, usize)], done: &mut Vec<usize>) {
    for &(base, _) in views {
        if !done.contains(&base) {
            done.push(base);
        }
    }
    let mut trimmed = TRIMMED_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    for &(base, _) in views {
        if !trimmed.contains(&base) {
            trimmed.push(base);
        }
    }
}

#[derive(Default)]
struct TrimCursor {
    views: Vec<(usize, usize)>,
    idx: usize,
    offset: usize,
    /// Incremental VAS scan resume cursor when a budgeted `trim_now` scan hits
    /// its deadline mid-scan (`0` = no scan in flight).
    scan_at: usize,
    scan_views: Vec<(usize, usize)>,
}

static TRIM_CURSOR: Mutex<TrimCursor> = Mutex::new(TrimCursor {
    views: Vec::new(),
    idx: 0,
    offset: 0,
    scan_at: 0,
    scan_views: Vec::new(),
});

static LAST_FIND: Mutex<Option<(Instant, Vec<(usize, usize)>)>> = Mutex::new(None);

fn cached_find() -> Option<Vec<(usize, usize)>> {
    let g = LAST_FIND.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref()
        .filter(|(at, _)| at.elapsed() < FIND_CACHE_TTL)
        .map(|(_, v)| v.clone())
}

fn store_find_cache(views: &[(usize, usize)]) {
    let total: u64 = views.iter().map(|&(_, len)| len as u64).sum();
    LAST_MAPPED_MB.store(total >> 20, Ordering::Relaxed);
    let mut g = LAST_FIND.lock().unwrap_or_else(|e| e.into_inner());
    *g = Some((Instant::now(), views.to_vec()));
}

/// Takes mapped driver cache views out of the working set incrementally within
/// `budget` (used by `LARP_MEM`), preventing multi-second `WorkingSetMutex`
/// stalls mid-gameplay while returning approximate bytes trimmed.
/// When `include_done` is false (normal `Pressure` band), views already trimmed
/// post-warmup are skipped unless `Red` memory pressure requires a re-sweep.
pub(crate) fn trim_now(budget: Duration, include_done: bool) -> u64 {
    if stop_trim(include_done) {
        return 0;
    }
    let deadline = Instant::now() + budget;
    let mut cursor = TRIM_CURSOR.lock().unwrap_or_else(|e| e.into_inner());
    if cursor.idx >= cursor.views.len() {
        let found = if cursor.scan_at == 0
            && let Some(cached) = cached_find()
        {
            cached
        } else {
            let start_at = cursor.scan_at;
            if let Some(resume_at) = find_stepped(start_at, &mut cursor.scan_views, Some(deadline)) {
                cursor.scan_at = resume_at;
                return 0;
            }
            cursor.scan_at = 0;
            let completed = std::mem::take(&mut cursor.scan_views);
            store_find_cache(&completed);
            completed
        };
        let found: Vec<(usize, usize)> = found.into_iter().filter(|&(_, len)| len >= MIN_VIEW_BYTES).collect();
        let views = if include_done {
            found
        } else {
            let trimmed = TRIMMED_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
            fresh(found, &trimmed)
        };
        if views.is_empty() {
            return 0;
        }
        cursor.views = views;
        cursor.idx = 0;
        cursor.offset = 0;
    }
    let before = working_set();
    while cursor.idx < cursor.views.len() && Instant::now() < deadline {
        let (base, len) = cursor.views[cursor.idx];
        let outcome = take_out_budgeted(
            base,
            cursor.offset,
            len,
            Duration::from_millis(2),
            1,
            Some(deadline),
            || stop_trim(include_done),
        );
        if outcome.next_offset >= len {
            if !outcome.unmapped {
                let mut trimmed = TRIMMED_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
                if !trimmed.contains(&base) {
                    trimmed.push(base);
                }
            }
            cursor.idx += 1;
            cursor.offset = 0;
        } else {
            cursor.offset = outcome.next_offset;
            break;
        }
    }
    let after = working_set();
    before.saturating_sub(after)
}

/// `WIN32_MEMORY_REGION_INFORMATION::Flags` bit positions (`memoryapi.h`).
const REGION_MAPPED_DATA_FILE: u32 = 1 << 1;
const REGION_MAPPED_PAGE_FILE: u32 = 1 << 3;
const REGION_MAPPED_PHYSICAL: u32 = 1 << 4;
const REGION_DIRECT_MAPPED: u32 = 1 << 5;
/// File-backed section views that can name an NVIDIA `DXCache\*.nvph` file.
const REGION_DATA_FILE_MASK: u32 = REGION_MAPPED_DATA_FILE | REGION_DIRECT_MAPPED;
/// Any `MEM_MAPPED`-class view (including pagefile-backed views used by tests).
const REGION_ANY_MAPPED_MASK: u32 =
    REGION_MAPPED_DATA_FILE | REGION_MAPPED_PAGE_FILE | REGION_MAPPED_PHYSICAL | REGION_DIRECT_MAPPED;

/// O(1) VAD-only allocation query via `QueryVirtualMemoryInformation`
/// (`MemoryRegionInfo`): returns the full allocation (`AllocationBase`,
/// `RegionSize`, `Flags`) regardless of differing per-page protections or
/// commitment states, without triggering `ntoskrnl!MiQueryAddressState` /
/// `MiGetPageProtection` PTE walks on untracked D3D12/NVIDIA AWE or rotated
/// VADs. Returns `None` on `MEM_FREE` holes, past end-of-VAS, or if unsupported.
fn query_region(at: usize) -> Option<windows_sys::Win32::System::Memory::WIN32_MEMORY_REGION_INFORMATION> {
    use windows_sys::Win32::System::Memory::{
        MemoryRegionInfo, QueryVirtualMemoryInformation, WIN32_MEMORY_REGION_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut region = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: queries our own process into a matching, fully sized output struct.
    let ok = unsafe {
        QueryVirtualMemoryInformation(
            GetCurrentProcess(),
            at as *const _,
            MemoryRegionInfo,
            (&raw mut region).cast(),
            size_of::<WIN32_MEMORY_REGION_INFORMATION>(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(region)
}

#[inline]
fn region_flags(r: &windows_sys::Win32::System::Memory::WIN32_MEMORY_REGION_INFORMATION) -> u32 {
    // SAFETY: `Flags` is the integer view of the `WIN32_MEMORY_REGION_INFORMATION` bitfield union.
    unsafe { r.Anonymous.Flags }
}

#[inline]
fn is_data_file_region(flags: u32) -> bool {
    (flags & REGION_DATA_FILE_MASK) != 0
}

#[inline]
fn is_mapped_region(flags: u32) -> bool {
    (flags & REGION_ANY_MAPPED_MASK) != 0
}

fn query(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
}

/// Skips permanent private title heaps (`regions::COMMITTED`) and our own
/// streaming pager arena (`pager::arena_range`) in O(1) without issuing
/// `VirtualQuery` (which walks millions of PTEs in `ntoskrnl!MiGetPageProtection`).
/// Neither range can ever hold an NVIDIA `DXCache\*.nvph` file mapping.
#[inline]
fn skip_known_private_end(at: usize) -> Option<usize> {
    let mut best = crate::regions::committed_heap_end(at);
    if let Some(res_end) = crate::regions::reserved_end(at) {
        best = Some(best.map_or(res_end, |cur| cur.max(res_end)));
    }
    let (p_base, p_len) = crate::pager::arena_range();
    if p_len != 0 && at >= p_base {
        let p_end = p_base.saturating_add(p_len);
        if at < p_end {
            best = Some(best.map_or(p_end, |cur| cur.max(p_end)));
        }
    }
    best
}

/// Finds the end of a contiguous `AllocationBase` starting from `from` in O(log N)
/// `VirtualQuery` calls (galloping + 4 KiB binary search, VODKA `abd2817`),
/// returning `(end, next_mbi, timed_out)` so callers never re-query `end` and
/// strictly obey `deadline`.
fn skip_allocation_next(
    alloc_base: usize,
    from: usize,
    prefetched: Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>,
    deadline: Option<Instant>,
) -> (usize, Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION>, bool) {
    const PAGE: usize = 4096;
    if let Some(r) = query_region(from)
        && r.AllocationBase as usize == alloc_base
        && let Some(end) = (r.AllocationBase as usize).checked_add(r.RegionSize)
        && end >= from
    {
        return (end, None, false);
    }
    let Some(first) = prefetched.or_else(|| query(from)) else {
        return (from, None, false);
    };
    if first.AllocationBase as usize != alloc_base {
        return (from, Some(first), false);
    }
    let mut lo = (first.BaseAddress as usize).saturating_add(first.RegionSize);
    let mut step = 64usize << 10;
    let mut hi: Option<usize> = None;
    let mut hi_mbi: Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> = None;
    while let Some(probe) = lo.checked_add(step) {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return (lo, None, true);
        }
        if let Some(m) = query(probe) {
            if m.AllocationBase as usize == alloc_base {
                lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
                step = step.saturating_mul(2).min(1usize << 30);
            } else {
                hi = Some(probe);
                hi_mbi = Some(m);
                break;
            }
        } else {
            hi = Some(probe);
            break;
        }
    }
    let Some(mut hi) = hi else {
        return (lo, None, false);
    };
    while lo < hi {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return (lo, None, true);
        }
        let mid = lo + ((hi - lo) / 2);
        let aligned = mid & !(PAGE - 1);
        if aligned <= lo {
            if let Some(m) = query(lo) {
                if m.AllocationBase as usize == alloc_base {
                    lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
                    return (lo, None, false);
                }
                return (lo, Some(m), false);
            }
            return (lo, None, false);
        }
        if let Some(m) = query(aligned) {
            if m.AllocationBase as usize == alloc_base {
                lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            } else {
                hi = aligned;
                hi_mbi = Some(m);
            }
        } else {
            hi = aligned;
            hi_mbi = None;
        }
    }
    let reuse = hi_mbi.filter(|m| {
        let b = m.BaseAddress as usize;
        b <= lo && lo < b.saturating_add(m.RegionSize)
    });
    (lo, reuse, false)
}

#[cfg(test)]
fn skip_allocation(alloc_base: usize, from: usize) -> usize {
    skip_allocation_next(alloc_base, from, None, None).0
}

fn mapped_is_driver_cache(base: usize, name: &mut [u16; 1024]) -> bool {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: our own process; `name` holds that many UTF-16 code units.
    let n = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            base as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    n > 0 && is_driver_cache(&String::from_utf16_lossy(&name[..n as usize]))
}

/// Scans the process VAS starting at `start_at` for NVIDIA `DXCache\*.nvph`
/// views (`>= MIN_VIEW_BYTES`), appending hits to `views`.
/// Returns `None` when the scan finishes, or `Some(resume_at)` if `deadline`
/// expired mid-scan.
///
/// Skips permanent title heaps & the pager arena in O(1), then prefers
/// `QueryVirtualMemoryInformation(MemoryRegionInfo)` so every allocated VAD
/// (including fragmented/AWE/WDDM/rotated GPU allocations not tracked in
/// `ALL_RESERVED`) is jumped in a single O(1) VAD lookup with zero PTE walks.
/// `VirtualQuery` is used only to step across `MEM_FREE` gaps (which have no
/// VAD or PTEs) or as a fallback if a concurrent mapping raced `query_region`
/// or the host lacks `QueryVirtualMemoryInformation`.
fn find_stepped(
    start_at: usize,
    views: &mut Vec<(usize, usize)>,
    deadline: Option<Instant>,
) -> Option<usize> {
    find_stepped_matching(start_at, MIN_VIEW_BYTES, views, deadline, mapped_is_driver_cache)
}

fn find_stepped_matching(
    start_at: usize,
    min_view_bytes: usize,
    views: &mut Vec<(usize, usize)>,
    deadline: Option<Instant>,
    mut matches: impl FnMut(usize, &mut [u16; 1024]) -> bool,
) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_MAPPED, MEMORY_BASIC_INFORMATION};
    const FRAGMENTED_STREAK_TRIGGER: u32 = 8;
    let mut at = start_at;
    let mut cur: Option<MEMORY_BASIC_INFORMATION> = None;
    let mut steps = 0u32;
    let mut prev_alloc = 0usize;
    let mut same_alloc_streak = 0u32;
    let mut name = [0u16; 1024];
    loop {
        while let Some(skip_end) = skip_known_private_end(at) {
            if skip_end <= at {
                break;
            }
            at = skip_end;
            cur = None;
            prev_alloc = 0;
            same_alloc_streak = 0;
        }
        if let Some(dl) = deadline
            && steps.is_multiple_of(16)
            && Instant::now() >= dl
        {
            return Some(at);
        }
        if cur.is_none()
            && let Some(r) = query_region(at)
        {
            let base = r.AllocationBase as usize;
            if base != 0
                && let Some(end) = base.checked_add(r.RegionSize)
                && end > at
            {
                if is_data_file_region(region_flags(&r))
                    && r.RegionSize >= min_view_bytes
                    && !views.iter().any(|&(b, _)| b == base)
                    && matches(base, &mut name)
                {
                    views.push((base, r.RegionSize));
                }
                prev_alloc = 0;
                same_alloc_streak = 0;
                steps = steps.wrapping_add(1);
                if deadline.is_none() && steps.is_multiple_of(128) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                at = end;
                continue;
            }
        }
        let Some(m) = cur.take().or_else(|| query(at)) else {
            break;
        };
        let base = m.BaseAddress as usize;
        let region_end = base.checked_add(m.RegionSize);
        let alloc = m.AllocationBase as usize;
        let mut next = region_end;
        if m.State == MEM_FREE {
            prev_alloc = 0;
            same_alloc_streak = 0;
        } else if m.Type == MEM_MAPPED && alloc == base {
            prev_alloc = alloc;
            same_alloc_streak = 1;
            if m.RegionSize >= min_view_bytes {
                if !views.iter().any(|&(b, _)| b == base) && matches(base, &mut name) {
                    let (end, after, timed_out) = match region_end {
                        Some(re) => skip_allocation_next(base, re, None, deadline),
                        None => (base, None, false),
                    };
                    if timed_out {
                        return Some(base);
                    }
                    let len = end.saturating_sub(base).max(m.RegionSize);
                    views.push((base, len));
                    if end > base {
                        next = Some(end);
                        cur = after;
                    }
                }
            } else if let Some(re) = region_end {
                // Single-region < 32 MiB MEM_MAPPED views (XMem's thousands of
                // 64 KiB physical-page views) have a distinct `AllocationBase`
                // on the very next region: carry `peek` forward as `cur` so we
                // never query `re` twice and never call `skip_allocation_next`.
                if let Some(peek) = query(re) {
                    if peek.AllocationBase as usize == base {
                        let (end, after, timed_out) = skip_allocation_next(base, re, Some(peek), deadline);
                        if timed_out {
                            return Some(base);
                        }
                        let len = end.saturating_sub(base);
                        if len >= min_view_bytes
                            && !views.iter().any(|&(b, _)| b == base)
                            && matches(base, &mut name)
                        {
                            views.push((base, len));
                        }
                        if end > base {
                            next = Some(end);
                            cur = after;
                        }
                    } else {
                        cur = Some(peek);
                    }
                } else {
                    break;
                }
            }
        } else {
            if alloc != 0 && alloc == prev_alloc {
                same_alloc_streak = same_alloc_streak.saturating_add(1);
                if same_alloc_streak >= FRAGMENTED_STREAK_TRIGGER
                    && let Some(re) = region_end
                {
                    let (end, after, timed_out) = skip_allocation_next(alloc, re, None, deadline);
                    if timed_out {
                        return Some(end.max(re));
                    }
                    if end > base {
                        next = Some(end);
                        cur = after;
                    }
                    same_alloc_streak = 0;
                }
            } else {
                prev_alloc = alloc;
                same_alloc_streak = u32::from(alloc != 0);
            }
        }
        steps = steps.wrapping_add(1);
        if deadline.is_none() && steps.is_multiple_of(128) {
            std::thread::sleep(Duration::from_millis(1));
        }
        match next {
            Some(n) if n > at => at = n,
            _ => break,
        }
    }
    None
}

/// The views of the driver's shader cache in the process: base and length.
fn find_full() -> Vec<(usize, usize)> {
    let mut views = Vec::new();
    let _ = find_stepped(0, &mut views, None);
    store_find_cache(&views);
    views
}

/// Whether `at` still lies in a mapped view whose allocation base is `base`.
fn still_view(base: usize, at: usize) -> bool {
    use windows_sys::Win32::System::Memory::MEM_MAPPED;
    query(at).is_some_and(|m| m.Type == MEM_MAPPED && m.AllocationBase as usize == base)
}

/// Whether `[at, at + len)` still lies inside a mapped view rooted at `base`.
/// Uses a single O(1) `QueryVirtualMemoryInformation` call instead of two
/// `VirtualQuery` PTE walks per 4 MiB chunk, falling back to `still_view` only
/// when `query_region` returns `None` (unmapped hole or unsupported host).
fn still_view_range(base: usize, at: usize, len: usize) -> bool {
    if let Some(end) = at.checked_add(len)
        && let Some(r) = query_region(at)
    {
        let r_base = r.AllocationBase as usize;
        return r_base == base
            && at >= r_base
            && r_base.checked_add(r.RegionSize).is_some_and(|r_end| end <= r_end)
            && is_mapped_region(region_flags(&r));
    }
    still_view(base, at) && still_view(base, at.saturating_add(len.saturating_sub(1)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TakeOutOutcome {
    next_offset: usize,
    bytes_unlocked: u64,
    completed: bool,
    unmapped: bool,
}

/// Takes `[base + offset, base + len)` out of the working set, [`PIECE`] bytes
/// at a time, sleeping `pause` every `pause_every` chunks (yielding in between),
/// stopping early if `stop()` becomes true, the view was unmapped, or `deadline`
/// is reached.
fn take_out_budgeted(
    base: usize,
    mut offset: usize,
    len: usize,
    pause: Duration,
    pause_every: usize,
    deadline: Option<Instant>,
    stop: impl Fn() -> bool,
) -> TakeOutOutcome {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    let stride = pause_every.max(1);
    let mut chunks = 0usize;
    let mut bytes_unlocked = 0u64;
    while offset < len {
        if stop() {
            return TakeOutOutcome {
                next_offset: offset,
                bytes_unlocked,
                completed: false,
                unmapped: false,
            };
        }
        let n = PIECE.min(len - offset);
        let at = base.saturating_add(offset);
        if !still_view_range(base, at, n) {
            return TakeOutOutcome {
                next_offset: len,
                bytes_unlocked,
                completed: false,
                unmapped: true,
            };
        }
        // SAFETY: a view of the process's own, verified just above; on memory
        // that is not locked the call fails with ERROR_NOT_LOCKED and has taken
        // the pages out of the working set.
        unsafe { VirtualUnlock(at as *const _, n) };
        offset += n;
        bytes_unlocked = bytes_unlocked.saturating_add(n as u64);
        chunks += 1;
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return TakeOutOutcome {
                next_offset: offset,
                bytes_unlocked,
                completed: offset >= len,
                unmapped: false,
            };
        }
        if pause.is_zero() || !chunks.is_multiple_of(stride) {
            std::thread::yield_now();
        } else {
            std::thread::sleep(pause);
        }
    }
    TakeOutOutcome {
        next_offset: offset,
        bytes_unlocked,
        completed: true,
        unmapped: false,
    }
}

/// Takes `[base, base + len)` out of the working set, [`PIECE`] bytes at a
/// time with `pause` between, stopping early if the view was unmapped or
/// replaced meanwhile.
#[cfg(test)]
fn take_out(base: usize, len: usize, pause: Duration) {
    let _ = take_out_budgeted(base, 0, len, pause, 1, None, || false);
}

/// The process's working set in bytes.
fn working_set() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.WorkingSetSize as u64
}

/// Minimum physical RAM reserved for the game before sequential `D3DSCache`
/// read-ahead touches Windows' page cache (`FN2-P0.6`, `121-cointosser`).
const D3DSCACHE_READAHEAD_RESERVE_BYTES: u64 = 12 << 30;
/// 4 MiB sequential read chunk for `D3DSCache\*_VEN_*.dxcache` page-cache priming.
const D3DSCACHE_READAHEAD_CHUNK_BYTES: usize = 4 << 20;

fn parse_dxcache_readahead(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn dxcache_readahead_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parse_dxcache_readahead(std::env::var("LARP_DXCACHE_READAHEAD").ok().as_deref())
    })
}

/// Extracts a valid hex bucket directory name from an NT mapped path under
/// `\AppData\Local\D3DSCache\<hex-bucket>\...`.
fn parse_d3dscache_bucket(nt_path: &str) -> Option<String> {
    let lower = nt_path.to_ascii_lowercase();
    const NEEDLE: &str = r"\appdata\local\d3dscache\";
    let start = lower.find(NEEDLE)? + NEEDLE.len();
    let rest = &nt_path[start..];
    let (bucket, _) = rest.split_once('\\')?;
    if (1..=32).contains(&bucket.len()) && bucket.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(bucket.to_owned())
    } else {
        None
    }
}

/// Locates the largest `*_VEN_*.dxcache` file inside `<local>\D3DSCache\<bucket>\`.
fn select_ven_dxcache_file(local: &std::path::Path, bucket: &str) -> Option<(std::path::PathBuf, u64)> {
    if !(1..=32).contains(&bucket.len()) || !bucket.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let dir = local.join("D3DSCache").join(bucket);
    let rd = std::fs::read_dir(&dir).ok()?;
    rd.flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("dxcache"))
                && path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_uppercase().contains("_VEN_"))
        })
        .filter_map(|path| std::fs::metadata(&path).ok().map(|m| (path, m.len())))
        .filter(|(_, len)| *len > 0)
        .max_by_key(|(_, len)| *len)
}

/// Reads `path` sequentially in 4 MiB chunks into the OS page cache if its size
/// fits within `max_bytes` (`ullAvailPhys.saturating_sub(12 GiB)`). Returns
/// `Ok(None)` when skipped due to insufficient free physical RAM.
fn read_through_with_headroom(path: &std::path::Path, max_bytes: u64) -> std::io::Result<Option<u64>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    if len == 0 || len > max_bytes {
        return Ok(None);
    }
    let mut buf = vec![0u8; D3DSCACHE_READAHEAD_CHUNK_BYTES];
    let mut total = 0u64;
    loop {
        match file.read(&mut buf)? {
            0 => return Ok(Some(total)),
            n => total = total.saturating_add(n as u64),
        }
    }
}

/// Scans this process's mapped data-file VADs (zero PTE walk) for the active
/// `D3DSCache\<hex-bucket>\` directory mapped by Windows D3D12.
fn find_mapped_d3dscache_bucket() -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut found: Option<String> = None;
    let mut views = Vec::new();
    let _ = find_stepped_matching(0, 0, &mut views, None, |base, name| {
        if found.is_some() {
            return false;
        }
        // SAFETY: queries mapped file name for our own process into `name`.
        let n = unsafe {
            K32GetMappedFileNameW(
                GetCurrentProcess(),
                base as *const _,
                name.as_mut_ptr(),
                name.len() as u32,
            )
        };
        if n > 0 {
            let text = String::from_utf16_lossy(&name[..n as usize]);
            if let Some(bucket) = parse_d3dscache_bucket(&text) {
                found = Some(bucket);
                return true;
            }
        }
        false
    });
    found
}

/// Extracts a valid hex filename stem from `\AppData\Local\NVIDIA\DXCache\<hex>.nvph`.
fn parse_app_nvph_relative(nt_path: &str) -> Option<String> {
    let lower = nt_path.to_ascii_lowercase();
    const NEEDLE: &str = r"\appdata\local\nvidia\dxcache\";
    let start = lower.find(NEEDLE)? + NEEDLE.len();
    let rest = &nt_path[start..];
    if rest.contains('\\') || rest.contains('/') {
        return None;
    }
    let stem = rest
        .strip_suffix(".nvph")
        .or_else(|| rest.strip_suffix(".NVPH"))?;
    if (1..=32).contains(&stem.len()) && stem.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(format!(r"NVIDIA\DXCache\{rest}"))
    } else {
        None
    }
}

fn forget_app_nvph_in(local: &std::path::Path, nt_paths: &[String]) -> u64 {
    let mut unique = std::collections::BTreeSet::new();
    for p in nt_paths {
        if let Some(rel) = parse_app_nvph_relative(p) {
            unique.insert(local.join(rel));
        }
    }
    let mut removed = 0u64;
    for path in unique {
        let len = std::fs::metadata(&path).map_or(0, |m| m.len());
        match std::fs::remove_file(&path) {
            Ok(()) => removed = removed.saturating_add(len),
            Err(e) => tracing::debug!(path = %path.display(), error = %e, "drivercache: app .nvph kept (in use or absent)"),
        }
    }
    removed
}

/// Deletes only this process's mapped `NVIDIA\DXCache\<hex>.nvph` file(s)
/// (never touching Windows `D3DSCache` or other apps' `.nvph`, `121-cointosser`
/// `driver::forget`). Called after offline precompile finishes so a fresh
/// multi-GiB `.nvph` is not left behind to stall later launches.
pub fn forget_app_nvph() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::host::on_wine() {
        return 0;
    }
    let Some(local) = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from) else {
        return 0;
    };
    let mut paths = Vec::new();
    let mut views = Vec::new();
    let _ = find_stepped_matching(0, 0, &mut views, None, |base, name| {
        // SAFETY: queries mapped file name for our own process into `name`.
        let n = unsafe {
            K32GetMappedFileNameW(
                GetCurrentProcess(),
                base as *const _,
                name.as_mut_ptr(),
                name.len() as u32,
            )
        };
        if n > 0 {
            let text = String::from_utf16_lossy(&name[..n as usize]);
            if parse_app_nvph_relative(&text).is_some() {
                paths.push(text);
                return true;
            }
        }
        false
    });
    let removed = forget_app_nvph_in(&local, &paths);
    if removed > 0 {
        tracing::info!(
            removed_mib = removed >> 20,
            "drivercache: removed precompile NVIDIA\\DXCache .nvph (keeping Windows D3DSCache intact)"
        );
    }
    removed
}

/// Below this pipeline cache size (`512 MiB`), Windows `D3DSCache` ratio is too
/// noisy to judge truncation (`NS3-9.1` / `20-tequila ea419880`).
const MIN_CODE_FOR_CACHE_RATIO: u64 = 512 << 20;
/// Minimum prior `D3DSCache` size (`64 MiB`) before a `< prev / 4` drop counts
/// as an externally emptied driver store (`B-08` / `BNT-015`, `02-larpcity 2de537e4f`).
const MIN_PREV_FOR_EMPTIED: u64 = 64 << 20;
/// Consecutive unexplained truncation losses before stopping automatic refill forgiveness.
const MAX_UNEXPLAINED_LOSSES: u32 = 2;

static D3DSCACHE_TRUNCATED: AtomicBool = AtomicBool::new(false);
static D3DSCACHE_EMPTIED: AtomicBool = AtomicBool::new(false);
static D3DSCACHE_TRUNCATION_HITS: AtomicU64 = AtomicU64::new(0);
static D3DSCACHE_ID: Mutex<Option<(u64, u64, u64)>> = Mutex::new(None);

/// Persistent exe-scoped record of the observed Windows `D3DSCache` size so an
/// externally emptied store (after driver update/cleanup or exe move) is
/// distinguished from a driver that repeatedly drops compiled pipelines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct DriverStoreRecord {
    last_bytes: u64,
    losses: u32,
    gave_up: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StoreVerdict {
    emptied: bool,
    truncated: bool,
    refill_allowed: bool,
    next: DriverStoreRecord,
}

fn parse_driver_store_record(text: &str) -> DriverStoreRecord {
    let mut rec = DriverStoreRecord::default();
    for tok in text.split_whitespace() {
        if let Some(v) = tok.strip_prefix("last=") {
            rec.last_bytes = v.parse().unwrap_or(0);
        } else if let Some(v) = tok.strip_prefix("losses=") {
            rec.losses = v.parse().unwrap_or(0);
        } else if let Some(v) = tok.strip_prefix("gave_up=") {
            rec.gave_up = v == "1";
        }
    }
    rec
}

fn format_driver_store_record(rec: DriverStoreRecord) -> String {
    format!(
        "v=1 last={} losses={} gave_up={}\n",
        rec.last_bytes,
        rec.losses,
        u8::from(rec.gave_up)
    )
}

fn driver_store_state_path(dir: &std::path::Path, exe_hash: u64) -> std::path::PathBuf {
    dir.join(format!("d3dscache-state-{exe_hash:016x}.txt"))
}

fn judge_driver_store(
    prev: DriverStoreRecord,
    now_bytes: u64,
    code_bytes: u64,
) -> StoreVerdict {
    let ratio_truncated = !d3dscache_healthy(now_bytes, code_bytes);
    let emptied = prev.last_bytes >= MIN_PREV_FOR_EMPTIED && now_bytes < prev.last_bytes / 4;
    if emptied {
        // Externally emptied store: forgive prior losses and allow a clean refill.
        return StoreVerdict {
            emptied: true,
            truncated: true,
            refill_allowed: true,
            next: DriverStoreRecord {
                last_bytes: now_bytes,
                losses: 0,
                gave_up: false,
            },
        };
    }
    if ratio_truncated {
        if prev.gave_up {
            return StoreVerdict {
                emptied: false,
                truncated: true,
                refill_allowed: false,
                next: DriverStoreRecord {
                    last_bytes: prev.last_bytes.max(now_bytes),
                    losses: prev.losses,
                    gave_up: true,
                },
            };
        }
        let losses = prev.losses.saturating_add(1);
        let gave_up = losses >= MAX_UNEXPLAINED_LOSSES;
        return StoreVerdict {
            emptied: false,
            truncated: true,
            refill_allowed: !gave_up,
            next: DriverStoreRecord {
                last_bytes: prev.last_bytes.max(now_bytes),
                losses,
                gave_up,
            },
        };
    }
    StoreVerdict {
        emptied: false,
        truncated: false,
        refill_allowed: false,
        next: DriverStoreRecord {
            last_bytes: now_bytes,
            losses: 0,
            gave_up: false,
        },
    }
}

fn record_driver_store_probe(dir: &std::path::Path, exe_hash: u64, now_bytes: u64, code_bytes: u64) -> StoreVerdict {
    let path = driver_store_state_path(dir, exe_hash);
    let prev = std::fs::read_to_string(&path)
        .ok()
        .map(|s| parse_driver_store_record(&s))
        .unwrap_or_default();
    let verdict = judge_driver_store(prev, now_bytes, code_bytes);
    if verdict.next != prev {
        let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
        let text = format_driver_store_record(verdict.next);
        if std::fs::write(&tmp, text.as_bytes()).is_ok() {
            if std::fs::rename(&tmp, &path).is_err() {
                let _ = std::fs::remove_file(&tmp);
            }
        }
    }
    verdict
}

/// Returns `true` when Windows' `D3DSCache` file is healthy relative to our
/// compiled pipeline code cache (`code_bytes < 512 MiB || cache_bytes >= code_bytes / 32`).
/// Using `/ 32` (instead of `/ 4`) avoids false truncation alarms on compact
/// healthy driver stores (e.g. `298 MiB` driver cache vs `3.7 GiB` code cache, `W37-B26a`).
pub(crate) fn d3dscache_healthy(cache_bytes: u64, code_bytes: u64) -> bool {
    code_bytes < MIN_CODE_FOR_CACHE_RATIO || cache_bytes >= code_bytes / 32
}

/// True when the active `D3DSCache` file was detected as truncated or emptied
/// relative to the local pipeline code cache or its prior exe-scoped size;
/// callers keep the driver's own shader cache enabled.
pub(crate) fn d3dscache_truncated() -> bool {
    D3DSCACHE_TRUNCATED.load(Ordering::Acquire)
}

/// True when this executable's active Windows `D3DSCache` dropped below a quarter
/// of its previously recorded size (`>= 64 MiB`), indicating an external cleanup
/// or emptied store (`B-08` / `BNT-015`).
pub(crate) fn d3dscache_emptied() -> bool {
    D3DSCACHE_EMPTIED.load(Ordering::Acquire)
}

/// Stable `(bucket_hash, file_hash, creation_time)` tuple identifying this
/// executable's active Windows `D3DSCache` file for once-per-cache stale tracking.
pub(crate) fn d3dscache_identity() -> Option<(u64, u64, u64)> {
    *D3DSCACHE_ID.lock().unwrap_or_else(|e| e.into_inner())
}

fn cache_code_bytes_in(dir: &std::path::Path) -> u64 {
    let mut total = 0u64;
    for name in ["created-pipelines.bin", "created-shaders.bin", "pipelines.bin"] {
        if let Ok(m) = std::fs::metadata(dir.join(name)) {
            total = total.saturating_add(m.len());
        }
    }
    if let Ok(rd) = std::fs::read_dir(dir.join("lib")) {
        for entry in rd.flatten() {
            if let Ok(m) = entry.metadata()
                && m.is_file()
            {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

fn bucket_hash_u64(bucket: &str) -> u64 {
    let h = blake3::hash(bucket.as_bytes());
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap_or_default())
}

/// Spawns a detached warm-startup sequential 4 MiB read-ahead of Windows'
/// `%LOCALAPPDATA%\D3DSCache\<app-bucket>\*_VEN_*.dxcache` into the OS page
/// cache when `ullAvailPhys > 12 GiB` (`FN2-P0.6`, `121-cointosser`), turning
/// hundreds of small random driver lookups during warmup & first-draws into
/// fast page-cache hits (`LARP_DXCACHE_READAHEAD=0` disables).
pub(crate) fn spawn_d3dscache_readahead() {
    static SPAWNED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    if crate::host::on_wine() {
        return;
    }
    if SPAWNED.set(()).is_err() {
        return;
    }
    let do_readahead = dxcache_readahead_enabled();
    let _ = std::thread::Builder::new()
        .name("larp-d3dscache-readahead".into())
        .spawn(move || {
            use std::os::windows::fs::MetadataExt;
            let Some(local) = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from) else {
                return;
            };
            // Windows maps the app's `D3DSCache\<bucket>\*.dxcache-shm` on first
            // D3D12 shader-cache access, which may happen slightly after `listed()`
            // launches; poll briefly before giving up cleanly.
            let mut bucket = find_mapped_d3dscache_bucket();
            for _ in 0..40 {
                if bucket.is_some() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(250));
                bucket = find_mapped_d3dscache_bucket();
            }
            let Some(bucket) = bucket else {
                tracing::info!(
                    dxcache_readahead_bytes = 0u64,
                    "D3DSCache read-ahead skipped: no mapped D3DSCache bucket found"
                );
                return;
            };
            let Some((path, file_len)) = select_ven_dxcache_file(&local, &bucket) else {
                tracing::info!(
                    bucket = %bucket,
                    dxcache_readahead_bytes = 0u64,
                    "D3DSCache read-ahead skipped: no *_VEN_*.dxcache file in bucket"
                );
                return;
            };
            // Initialize B4 per-key D3DSCache warmth tracking + NS3-9.1 cache
            // identity & truncation guard (`20-tequila ea419880`).
            if let Ok(meta) = std::fs::metadata(&path) {
                let bucket_hash = bucket_hash_u64(&bucket);
                let file_name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                let file_hash = bucket_hash_u64(file_name);
                let made = meta.creation_time();
                *D3DSCACHE_ID.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some((bucket_hash, file_hash, made));
                let blob_dir = crate::pipeline::blobs::dir();
                let code_bytes = blob_dir.map_or(0, |d| cache_code_bytes_in(d.as_path()));
                let exe_hash = std::env::current_exe().ok().map_or(0u64, |p| {
                    bucket_hash_u64(&p.to_string_lossy())
                });
                let verdict = if let Some(dir) = blob_dir {
                    record_driver_store_probe(dir, exe_hash, file_len, code_bytes)
                } else {
                    judge_driver_store(DriverStoreRecord::default(), file_len, code_bytes)
                };
                if verdict.emptied {
                    D3DSCACHE_EMPTIED.store(true, Ordering::Release);
                    D3DSCACHE_TRUNCATED.store(true, Ordering::Release);
                    let hits = D3DSCACHE_TRUNCATION_HITS.fetch_add(1, Ordering::Relaxed) + 1;
                    tracing::warn!(
                        d3dscache_truncation_hits = hits,
                        d3dscache_emptied = true,
                        d3dscache_mib = file_len >> 20,
                        code_mib = code_bytes >> 20,
                        exe_hash = format_args!("{exe_hash:016x}"),
                        "drivercache: Windows D3DSCache dropped below 1/4 of prior recorded size (emptied store); resetting loss counter and keeping driver shader cache active (B-08/BNT-015)"
                    );
                } else if verdict.truncated {
                    D3DSCACHE_TRUNCATED.store(true, Ordering::Release);
                    let hits = D3DSCACHE_TRUNCATION_HITS.fetch_add(1, Ordering::Relaxed) + 1;
                    tracing::warn!(
                        d3dscache_truncation_hits = hits,
                        d3dscache_emptied = false,
                        losses = verdict.next.losses,
                        refill_allowed = verdict.refill_allowed,
                        gave_up = verdict.next.gave_up,
                        d3dscache_mib = file_len >> 20,
                        code_mib = code_bytes >> 20,
                        exe_hash = format_args!("{exe_hash:016x}"),
                        "drivercache: Windows D3DSCache appears truncated (< code_bytes/4); keeping driver shader cache active (d3dscache_truncation_hits)"
                    );
                }
                crate::pipeline::opening::init_d3dscache_warm(bucket_hash, made);
            }
            if !do_readahead {
                return;
            }
            let avail = crate::host::available_physical_ram().unwrap_or(0);
            let headroom = avail.saturating_sub(D3DSCACHE_READAHEAD_RESERVE_BYTES);
            let t0 = Instant::now();
            match read_through_with_headroom(&path, headroom) {
                Ok(Some(bytes)) => {
                    tracing::info!(
                        bucket = %bucket,
                        file = %path.file_name().and_then(|n| n.to_str()).unwrap_or(""),
                        dxcache_readahead_bytes = bytes,
                        dxcache_readahead_mib = bytes >> 20,
                        avail_mib = avail >> 20,
                        ms = t0.elapsed().as_millis() as u64,
                        "D3DSCache sequential 4 MiB read-ahead complete (LARP_DXCACHE_READAHEAD=0 disables)"
                    );
                }
                Ok(None) => {
                    tracing::info!(
                        bucket = %bucket,
                        file_mib = file_len >> 20,
                        avail_mib = avail >> 20,
                        reserve_mib = D3DSCACHE_READAHEAD_RESERVE_BYTES >> 20,
                        dxcache_readahead_bytes = 0u64,
                        "D3DSCache read-ahead skipped: insufficient free physical RAM (>12 GiB reserve)"
                    );
                }
                Err(e) => {
                    tracing::info!(
                        bucket = %bucket,
                        error = %e,
                        dxcache_readahead_bytes = 0u64,
                        "D3DSCache read-ahead skipped on I/O error"
                    );
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_are_taken_out_again_only_when_short() {
        assert!(short_of_memory(2 << 30, 3072));
        assert!(!short_of_memory(4 << 30, 3072));
        assert!(!short_of_memory(0, 0));
    }

    #[test]
    fn physical_pressure_rose_edge_triggers_with_hysteresis() {
        let latched = AtomicBool::new(false);
        const LOW_MB: u64 = 2048;
        const MB: u64 = 1 << 20;

        // Above threshold never fires.
        assert!(!pressure_rose_transition(&latched, LOW_MB * MB, LOW_MB));
        assert!(!latched.load(Ordering::Acquire));

        // First drop below threshold fires once (rising edge).
        assert!(pressure_rose_transition(&latched, (LOW_MB - 1) * MB, LOW_MB));
        assert!(latched.load(Ordering::Acquire));

        // Remaining below threshold does not re-fire.
        assert!(!pressure_rose_transition(&latched, 512 * MB, LOW_MB));

        // Hovering inside `[LOW_MB, LOW_MB + PRESSURE_HYSTERESIS_MB)` keeps latch armed.
        assert!(!pressure_rose_transition(&latched, LOW_MB * MB, LOW_MB));
        assert!(!pressure_rose_transition(
            &latched,
            (LOW_MB + PRESSURE_HYSTERESIS_MB - 1) * MB,
            LOW_MB,
        ));
        assert!(latched.load(Ordering::Acquire));
        assert!(!pressure_rose_transition(&latched, (LOW_MB - 64) * MB, LOW_MB));

        // Recovery to `>= LOW_MB + PRESSURE_HYSTERESIS_MB` resets latch so next drop fires.
        assert!(!pressure_rose_transition(
            &latched,
            (LOW_MB + PRESSURE_HYSTERESIS_MB) * MB,
            LOW_MB,
        ));
        assert!(!latched.load(Ordering::Acquire));
        assert!(pressure_rose_transition(&latched, (LOW_MB - 10) * MB, LOW_MB));

        // `low_mb == 0` disables detection and clears latch.
        assert!(!pressure_rose_transition(&latched, 0, 0));
        assert!(!latched.load(Ordering::Acquire));

        // Huge `low_mb` saturates cleanly without wrapping.
        assert!(pressure_rose_transition(&latched, u64::MAX - 1, u64::MAX));
        assert!(latched.load(Ordering::Acquire));
    }

    #[test]
    fn zero_gain_pressure_retrim_backs_off() {
        let base = Duration::from_secs(60);
        assert_eq!(pressure_backoff(base, 0), Duration::from_secs(60));
        assert_eq!(pressure_backoff(base, 1), Duration::from_secs(180));
        assert_eq!(pressure_backoff(base, 2), Duration::from_secs(600));
        assert_eq!(pressure_backoff(base, 10), Duration::from_secs(600));
    }

    #[test]
    fn pressure_retrim_uses_30s_cadence_when_enabled_and_short() {
        assert!(!parse_retrim_enabled(None));
        assert!(parse_retrim_enabled(Some("1")));
        assert!(parse_retrim_enabled(Some("on")));
        assert!(!parse_retrim_enabled(Some("0")));
        assert!(!parse_retrim_enabled(Some("off")));
        let base = Duration::from_secs(60);
        assert_eq!(pressure_retrim_period(base, true, true, 0), Duration::from_secs(30));
        assert_eq!(pressure_retrim_period(base, true, true, 1), Duration::from_secs(90));
        assert_eq!(pressure_retrim_period(base, true, true, 2), Duration::from_secs(300));
        assert_eq!(pressure_retrim_period(base, true, false, 0), Duration::from_secs(60));
        assert_eq!(pressure_retrim_period(base, false, true, 0), Duration::from_secs(60));
        assert_eq!(
            pressure_retrim_period(Duration::from_secs(15), true, true, 0),
            Duration::from_secs(15)
        );
    }

    #[test]
    fn a_view_is_taken_out_once() {
        let found = vec![(0x1000_0000, 8 << 30), (0x9000_0000, 2 << 30)];
        assert_eq!(fresh(found.clone(), &[]), found);
        assert_eq!(
            fresh(found.clone(), &[0x1000_0000]),
            vec![(0x9000_0000, 2 << 30)]
        );
        assert!(fresh(found, &[0x1000_0000, 0x9000_0000]).is_empty());
    }

    #[test]
    fn names_the_driver_cache() {
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\408da91c99a368bd.nvph"
        ));
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DxCache\0002a91c.nvph"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\31ef\a.dxcache-shm"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume3\Windows\System32\locale.nls"
        ));
    }

    #[test]
    fn keep_warm_gates_trim_by_ram_and_headroom() {
        let g16 = Some(16u64 << 30);
        let g32 = Some(32u64 << 30);
        let g64 = Some(64u64 << 30);
        let avail_high = 6u64 << 30;
        let avail_low = 2u64 << 30;
        assert!(!keep_warm_for(g16, avail_high, None));
        assert!(!keep_warm_for(g32, avail_high, None));
        assert!(keep_warm_for(g64, avail_high, None));
        assert!(!keep_warm_for(g64, avail_low, None));
        assert!(!keep_warm_for(g64, avail_high, Some("0")));
        assert!(keep_warm_for(g32, avail_high, Some("1")));
        assert!(!keep_warm_for(g32, avail_low, Some("1")));
    }

    #[test]
    fn skip_scan_and_early_trim_pause_rules() {
        // Early post-warmup trim never spins with `Duration::ZERO`.
        assert!(!trim_pause(true).is_zero());
        assert!(trim_pause(true) <= trim_pause(false));
        assert_eq!(trim_pause_every(true, false), EARLY_TRIM_PAUSE_EVERY_BOOT);
        assert_eq!(trim_pause_every(true, true), EARLY_TRIM_PAUSE_EVERY_WORLD);
        assert_eq!(trim_pause_every(false, false), EARLY_TRIM_PAUSE_EVERY_WORLD);
        assert_eq!(trim_pause_every(false, true), EARLY_TRIM_PAUSE_EVERY_WORLD);
        // Periodic tick with `blobs::MADE == 0` and no mapped views is skipped.
        assert!(should_skip_scan(false, false, false, false, false, 0, None));
        // One-time early post-warmup scan still runs once even when `MADE == 0` (catches DLSS/internal PSOs),
        // then skips once recorded empty at `MADE == 0`.
        assert!(!should_skip_scan(true, false, false, false, false, 0, None));
        assert!(should_skip_scan(true, false, false, false, false, 0, Some(0)));
        // Once `MADE` advances past the last empty scan, periodic scan resumes.
        assert!(!should_skip_scan(false, false, false, false, false, 5, Some(0)));
        assert!(should_skip_scan(false, false, false, false, false, 5, Some(5)));
        // Already-trimmed views skip periodic ticks, unless low RAM or explicit retrim.
        assert!(should_skip_scan(false, false, false, true, true, 5, None));
        assert!(!should_skip_scan(false, true, false, true, true, 5, None));
        assert!(!should_skip_scan(false, false, true, true, true, 5, None));
        // A warm-mapped view (e.g. forced probe) is not skipped on periodic tick before being trimmed.
        assert!(!should_skip_scan(false, false, false, false, true, 0, Some(0)));
        // `long_wait()` re-trim runs only when free RAM is below max(4 GiB, low_mb).
        assert!(should_retrim_after_long_wait(3 << 30, 2048));
        assert!(!should_retrim_after_long_wait(5 << 30, 2048));
        assert!(should_retrim_after_long_wait(5 << 30, 6144));
    }

    /// A touched view of a section is in the working set, and out of it
    /// after `take_out`; its bytes stay readable.
    #[test]
    fn takes_a_view_out_of_the_working_set() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile,
        };
        use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const LEN: usize = 8 << 20;
        let resident = |base: usize| {
            let mut q: Vec<[usize; 2]> = (0..LEN / 4096).map(|i| [base + i * 4096, 0]).collect();
            // SAFETY: our own process; `q` holds that many entries of two words.
            assert!(
                unsafe {
                    K32QueryWorkingSetEx(
                        GetCurrentProcess(),
                        q.as_mut_ptr().cast(),
                        (q.len() * 16) as u32,
                    )
                } != 0
            );
            q.iter().filter(|e| e[1] & 1 != 0).count()
        };
        // SAFETY: a section of ours, mapped, written, read and unmapped here.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                LEN as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as *mut u8;
            assert!(!view.is_null());
            for i in (0..LEN).step_by(4096) {
                view.add(i).write(i as u8 | 1);
            }
            let base = view as usize;
            assert_eq!(resident(base), LEN / 4096);
            let (end, next_mbi, timed_out) = skip_allocation_next(base, base, None, None);
            assert!(!timed_out);
            assert_eq!(end.saturating_sub(base), LEN);
            if let Some(m) = next_mbi {
                let mb = m.BaseAddress as usize;
                assert!(mb <= end && end < mb.saturating_add(m.RegionSize));
            }
            assert_eq!(skip_allocation(base, base).saturating_sub(base), LEN);
            // Verify `find_stepped` honors an already-expired deadline immediately.
            let mut partial = Vec::new();
            let resumed = find_stepped(0, &mut partial, Some(Instant::now()));
            assert!(resumed.is_some());
            take_out(base, LEN, Duration::ZERO);
            assert!(
                resident(base) < LEN / 4096 / 8,
                "{} pages still in the working set",
                resident(base)
            );
            assert!(
                (0..LEN)
                    .step_by(4096)
                    .all(|i| view.add(i).read() == i as u8 | 1)
            );
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view.cast() });
            CloseHandle(section);
        }
    }

    #[test]
    fn every_defaults_to_nvidia_only_and_honors_explicit_override() {
        assert_eq!(every_for(None, crate::vendor::NVIDIA), DEFAULT_EVERY);
        assert_eq!(every_for(None, crate::vendor::AMD), 0);
        assert_eq!(every_for(None, crate::vendor::INTEL), 0);
        assert_eq!(every_for(None, 0), 0);
        assert_eq!(every_for(Some("1"), crate::vendor::AMD), 1);
        assert_eq!(every_for(Some(" 30 "), crate::vendor::INTEL), 30);
        assert_eq!(every_for(Some("0"), crate::vendor::NVIDIA), 0);
        assert_eq!(every_for(Some("invalid"), crate::vendor::AMD), 0);
        assert_eq!(every_for(Some("invalid"), crate::vendor::NVIDIA), DEFAULT_EVERY);
    }

    #[test]
    fn cold_dxcache_gate_only_fires_on_unwarmed_native_nvidia() {
        // Native NVIDIA + trim active + not yet warm-mapped + no cold compile yet -> cold!
        assert!(cold_dxcache_for(true, true, false, false));
        // Already warm-mapped at startup -> not cold.
        assert!(!cold_dxcache_for(true, true, true, false));
        // An in-world cold compile already completed -> driver already mapped `.nvph`.
        assert!(!cold_dxcache_for(true, true, false, true));
        // Non-NVIDIA / Wine -> never uses NVIDIA `.nvph`.
        assert!(!cold_dxcache_for(true, false, false, false));
        // `LARP_DRIVER_CACHE_TRIM=0` -> disabled.
        assert!(!cold_dxcache_for(false, true, false, false));
    }

    #[test]
    fn record_trimmed_views_prevents_redundant_late_retrim() {
        let views = vec![(0x7FF0_0000_0000usize, 16 << 30)];
        let mut done = Vec::new();
        record_trimmed_views(&views, &mut done);
        record_trimmed_views(&views, &mut done);
        assert_eq!(done, vec![0x7FF0_0000_0000usize]);
        assert!(fresh(views, &done).is_empty());
        // With `has_done == true`, periodic ticks skip VAS walks unless low RAM or explicit retrim.
        assert!(should_skip_scan(false, false, false, !done.is_empty(), true, 1, None));
    }

    #[test]
    fn needs_probe_detects_missing_gigabyte_dxcache_mapping() {
        let small = (0x1000, 16 << 20);
        assert!(needs_probe(&[]));
        assert!(needs_probe(&[small]));
        assert!(needs_probe(&[small, (0x2000, (1 << 30) - 4096)]));
        assert!(!needs_probe(&[small, (0x2000, 1 << 30)]));
        assert!(!needs_probe(&[(0x2000, (1 << 30) + 4096)]));
    }

    #[test]
    fn find_stepped_uses_region_info_for_split_data_file_and_skips_private() {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::{CloseHandle, GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::Storage::FileSystem::{
            CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_DELETE, FILE_SHARE_READ,
            FILE_SHARE_WRITE, OPEN_EXISTING,
        };
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE, UnmapViewOfFile,
            VirtualAlloc, VirtualFree, VirtualProtect,
        };

        const FILE_LEN: usize = 2 << 20;
        const PRIV_LEN: usize = 4 << 20;
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("larp-dc-test-{}-{unique}.tmp", std::process::id()));
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        std::fs::write(&path, vec![0x5au8; FILE_LEN]).unwrap();

        // SAFETY: temporary file, mapping, and private allocation created and freed in this test.
        unsafe {
            let file = CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                std::ptr::null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                std::ptr::null_mut(),
            );
            assert_ne!(file, INVALID_HANDLE_VALUE);
            let section = CreateFileMappingW(file, std::ptr::null(), PAGE_READWRITE, 0, FILE_LEN as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, FILE_LEN).Value as usize;
            assert_ne!(view, 0);
            let mut old = 0u32;
            // Split the first page's protection so `VirtualQuery` would see 2 regions,
            // while `QueryVirtualMemoryInformation` must still report one 2 MiB region.
            assert_ne!(VirtualProtect(view as *const _, 4096, PAGE_READONLY, &mut old), 0);

            // Fragmented private allocation must be skipped in one region jump and never matched.
            let priv_base = VirtualAlloc(std::ptr::null(), PRIV_LEN, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(priv_base, 0);
            for off in (0..PRIV_LEN).step_by(256 << 10) {
                assert_ne!(VirtualProtect((priv_base + off) as *const _, 4096, PAGE_READONLY, &mut old), 0);
            }
            assert_eq!(skip_allocation(priv_base, priv_base), priv_base + PRIV_LEN);

            // Pagefile-backed view must not be flagged as a data file, though `still_view_range` accepts it.
            let anon = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, FILE_LEN as u32, std::ptr::null());
            assert!(!anon.is_null());
            let anon_view = MapViewOfFile(anon, FILE_MAP_WRITE, 0, 0, FILE_LEN).Value as usize;
            assert_ne!(anon_view, 0);

            assert!(still_view_range(view, view, FILE_LEN));
            assert!(!still_view_range(view, view, FILE_LEN + 4096));
            assert!(!still_view_range(priv_base, priv_base, PRIV_LEN));
            assert!(still_view_range(anon_view, anon_view, FILE_LEN));

            let mut checked = Vec::new();
            let mut found = Vec::new();
            let stopped = find_stepped_matching(0, FILE_LEN, &mut found, None, |base, _| {
                checked.push(base);
                base == view || base == priv_base || base == anon_view
            });
            assert_eq!(stopped, None);
            assert!(checked.contains(&view));
            assert!(!checked.contains(&priv_base));
            assert!(!checked.contains(&anon_view));
            assert_eq!(found, vec![(view, FILE_LEN)]);

            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: anon_view as *mut _ });
            CloseHandle(anon);
            assert!(!still_view_range(anon_view, anon_view, 4096));
            VirtualFree(priv_base as *mut _, 0, MEM_RELEASE);
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
            CloseHandle(section);
            CloseHandle(file);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn names_a_relocated_driver_cache() {
        let dir = cache_prefix(r"\Device\HarddiskVolume7\Shaders\DXCache").unwrap();
        assert_eq!(dir, r"\device\harddiskvolume7\shaders\dxcache\");
        let dir = Some(dir.as_str());
        assert!(in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\408da91c.nvph", dir));
        assert!(in_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\a.nvph",
            dir
        ));
        assert!(in_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\NV_Cache\a.bin",
            None
        ));
        assert!(in_driver_cache(
            r"\Device\HarddiskVolume3\ProgramData\NV_Cache\a.toc",
            None
        ));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\other.bin", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache2\a.nvph", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\other.bin", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\a.nvph", None));
    }

    #[test]
    fn one_shot_post_warmup_trim_runs_on_64gb_and_parks_afterwards() {
        let g32 = Some(32u64 << 30);
        let g64 = Some(64u64 << 30);
        let avail_high = 40u64 << 30;
        let avail_low = 2u64 << 30;
        // One-shot post-warmup trim runs even on 32–64 GB PCs with plenty of free RAM.
        assert!(!should_skip_for_keep_warm(false, false, false, g64, avail_high, None));
        assert!(!should_skip_for_keep_warm(true, false, false, g64, avail_high, None));
        assert!(!should_skip_for_keep_warm(false, false, false, g32, avail_high, None));
        // Only explicit `LARP_DRIVER_CACHE_KEEP_WARM=1` suppresses the one-shot pass (when free >= 4 GiB).
        assert!(should_skip_for_keep_warm(false, false, false, g64, avail_high, Some("1")));
        assert!(!should_skip_for_keep_warm(false, false, false, g64, avail_low, Some("1")));
        // Once the one-shot pass completes, 64 GB hosts keep remaining/new views warm (no periodic retrim).
        assert!(should_skip_for_keep_warm(false, false, true, g64, avail_high, None));
        assert!(!should_skip_for_keep_warm(false, false, true, g64, avail_low, None));
        assert!(!should_skip_for_keep_warm(false, false, true, g32, avail_high, None));
        assert!(!should_skip_for_keep_warm(false, true, true, g64, avail_high, None));
        // Busy deferral applies to non-emergency trims (never low-RAM `short_mem`).
        assert!(should_defer_for_busy(false, false, false));
        assert!(!should_defer_for_busy(false, false, true));
        assert!(should_defer_for_busy(true, false, false));
        assert!(should_defer_for_busy(true, false, true));
        assert!(!should_defer_for_busy(false, true, false));
        assert!(!should_defer_for_busy(false, true, true));
        assert!(!should_defer_for_busy(true, true, false));
        assert!(!should_defer_for_busy(true, true, true));
    }

    #[test]
    fn refuses_a_volume_root_as_the_cache_folder() {
        assert_eq!(cache_prefix(r"\Device\HarddiskVolume7\"), None);
        assert_eq!(cache_prefix(r"\Device\HarddiskVolume7"), None);
        assert_eq!(cache_prefix(r"C:\Shaders\DXCache"), None);
        assert_eq!(
            cache_prefix(r"\Device\HarddiskVolume7\DXCache\").as_deref(),
            Some(r"\device\harddiskvolume7\dxcache\")
        );
    }

    #[test]
    fn resolves_a_real_folder_through_a_junction() {
        struct Cleanup {
            base: std::path::PathBuf,
            link: std::path::PathBuf,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir(&self.link);
                let _ = std::fs::remove_dir_all(&self.base);
            }
        }
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("larp-dxcache-{}-{unique}", std::process::id()));
        let target = base.join("Target").join("DXCache");
        let link = base.join("Link");
        std::fs::create_dir(&base).unwrap();
        let _cleanup = Cleanup { base: base.clone(), link: link.clone() };
        std::fs::create_dir_all(&target).unwrap();
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&link)
            .arg(&target)
            .output()
            .expect("cmd /C mklink /J could not be started");
        assert!(
            made.status.success(),
            "mklink /J failed: {}",
            String::from_utf8_lossy(&made.stdout)
        );
        let via_link = final_nt_path(&link).unwrap();
        assert_eq!(via_link, final_nt_path(&target).unwrap());
        assert!(via_link.ends_with("\\target\\dxcache\\"), "{via_link}");
        assert_eq!(final_nt_path(&base.join("missing")), None);
    }

    #[test]
    fn unmapped_large_dxcache_probe_matches_leaf_names_and_guards_low_ram() {
        let large = LARGE_VIEW_BYTES;
        let files = vec![
            ("a.NVPH".to_owned(), large),
            ("B.nvph".to_owned(), 2 * large),
            ("small.nvph".to_owned(), large - 1),
        ];
        let mapped = vec![r"\Device\HarddiskVolume5\Other\a.nvph".to_owned()];
        assert_eq!(unmapped_large_bytes(&files, &mapped), 2 * large);
        assert_eq!(unmapped_large_bytes(&files[..1], &mapped), 0);
        // Repeat launch (`made == 0`) refuses unknown/empty inventory, checks
        // largest unmapped + 256 MiB at >= 16 GiB free, and all unmapped + 512 MiB
        // below 16 GiB free (`01-vodka 01a27665`, `9c450bb5`).
        let empty = Inventory::default();
        let inv = Inventory::of(&files, &mapped);
        assert!(!should_probe_repeat_launch(0, false, Some(empty), Some(32 << 30)));
        assert!(!should_probe_repeat_launch(0, true, Some(empty), Some(32 << 30)));
        assert!(!should_probe_repeat_launch(0, false, None, Some(32 << 30)));
        assert!(!should_probe_repeat_launch(0, true, None, Some(32 << 30)));
        assert!(!should_probe_repeat_launch(0, false, Some(inv), Some(2 * large + RAM_MARGIN - 1)));
        assert!(!should_probe_repeat_launch(0, false, Some(inv), None));
        assert!(should_probe_repeat_launch(0, false, Some(inv), Some(2 * large + RAM_MARGIN)));
        // #4984: two 16 GiB + three 1 GiB files, one 16 GiB mapped, 16,808 MiB free.
        let mut h_files = vec![("a.nvph".to_owned(), 16 * large), ("b.nvph".to_owned(), 16 * large)];
        h_files.extend(["c", "d", "e"].map(|n| (format!("{n}.nvph"), large)));
        let h_inv = Inventory::of(&h_files, &[r"\Device\HarddiskVolume3\NVIDIA\DXCache\a.nvph".to_owned()]);
        assert!(should_probe_repeat_launch(0, false, Some(h_inv), Some(16_808 << 20)));
        assert!(!should_probe_repeat_launch(0, false, Some(h_inv), Some(16 * large + ONE_FILE_MARGIN - 1)));
        assert!(should_probe_repeat_launch(0, false, Some(h_inv), Some(16 * large + ONE_FILE_MARGIN)));
        assert!(!should_probe_repeat_launch(0, true, Some(h_inv), Some(16_808 << 20)));
        assert!(should_probe_repeat_launch(1, true, Some(empty), None));
        // W15A-0 preserved: on_low_ram is a no-op when LARP_DRIVER_CACHE_RETRIM is unset.
        assert!(!retrim_enabled());
        assert!(!on_low_ram(Some((8 * large, large))));
    }

    #[test]
    fn d3dscache_bucket_selection_and_readahead_respect_ram_headroom() {
        assert!(parse_dxcache_readahead(None));
        assert!(parse_dxcache_readahead(Some("1")));
        assert!(!parse_dxcache_readahead(Some("0")));
        assert!(!parse_dxcache_readahead(Some("off")));

        assert_eq!(
            parse_d3dscache_bucket(
                r"\Device\HarddiskVolume3\Users\User\AppData\Local\D3DSCache\5b2c7ac7e4c6900b\6F75_VEN_10DE.dxcache-shm"
            )
            .as_deref(),
            Some("5b2c7ac7e4c6900b")
        );
        assert_eq!(
            parse_d3dscache_bucket(r"\Device\HarddiskVolume3\Users\User\AppData\Local\D3DSCache\..\bad\a.dxcache"),
            None
        );
        assert_eq!(
            parse_d3dscache_bucket(r"\Device\HarddiskVolume3\Users\User\AppData\Local\NVIDIA\DXCache\1234.nvph"),
            None
        );

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("larp-d3dscache-ra-{}-{unique}", std::process::id()));
        let bucket_dir = base.join("D3DSCache").join("5b2c7ac7e4c6900b");
        std::fs::create_dir_all(&bucket_dir).unwrap();
        let other = bucket_dir.join("F4EB.dxcache");
        let ven_wal = bucket_dir.join("6F75_VEN_10DE&DEV_2F04.dxcache-wal");
        let ven = bucket_dir.join("6F75_VEN_10DE&DEV_2F04.dxcache");
        std::fs::write(&other, vec![1u8; 8192]).unwrap();
        std::fs::write(&ven_wal, vec![2u8; 16384]).unwrap();
        assert_eq!(select_ven_dxcache_file(&base, "5b2c7ac7e4c6900b"), None);

        let payload = vec![7u8; (4 << 20) + 123];
        std::fs::write(&ven, &payload).unwrap();
        let (picked, len) = select_ven_dxcache_file(&base, "5b2c7ac7e4c6900b").unwrap();
        assert_eq!(picked, ven);
        assert_eq!(len, payload.len() as u64);
        assert_eq!(read_through_with_headroom(&picked, 5 << 20).unwrap(), Some(payload.len() as u64));
        assert_eq!(read_through_with_headroom(&picked, 4 << 20).unwrap(), None);
        assert!(read_through_with_headroom(&base.join("missing.dxcache"), u64::MAX).is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn forget_app_nvph_deletes_only_our_mapped_nvph_files() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("larp-forget-nvph-{}-{unique}", std::process::id()));
        let make = |rel: &str| {
            let p = base.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, [9u8; 64]).unwrap();
        };
        let ours = [r"NVIDIA\DXCache\0002a91ab3aa6b95.nvph", r"NVIDIA\DXCache\7c2aa91a6a9d96db.nvph"];
        let keep = [
            r"NVIDIA\DXCache\deadbeef12345678.nvph",
            r"NVIDIA\DXCache\settings.txt",
            r"D3DSCache\5b2c7ac7e4c6900b\6F75_VEN_10DE.dxcache",
        ];
        for f in ours.iter().chain(&keep) {
            make(f);
        }
        let mapped = vec![
            r"\Device\HarddiskVolume3\Users\U\AppData\Local\NVIDIA\DXCache\0002a91ab3aa6b95.nvph".to_owned(),
            r"\Device\HarddiskVolume3\Users\U\AppData\Local\NVIDIA\DXCache\7c2aa91a6a9d96db.nvph".to_owned(),
            r"\Device\HarddiskVolume3\Users\U\AppData\Local\NVIDIA\DXCache\settings.txt".to_owned(),
            r"\Device\HarddiskVolume3\Users\U\AppData\Local\D3DSCache\5b2c7ac7e4c6900b\6F75_VEN_10DE.dxcache".to_owned(),
        ];
        assert_eq!(forget_app_nvph_in(&base, &mapped), 128);
        assert!(ours.iter().all(|f| !base.join(f).exists()));
        assert!(keep.iter().all(|f| base.join(f).exists()));
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn should_interrupt_for_busy_overrides_under_short_mem() {
        assert!(should_interrupt_for_busy(false));
        assert!(!should_interrupt_for_busy(true));
    }

    #[test]
    fn pipeline_busy_and_stop_trim_respect_bg_gfx_short_mem_and_shutdown() {
        assert!(!is_pipeline_busy(0, 0));
        assert!(is_pipeline_busy(1, 0));
        assert!(is_pipeline_busy(0, 1));
        assert!(is_pipeline_busy(2, 3));

        // Healthy RAM pauses on either active compiles or queued BG PSOs.
        assert!(!should_stop_trim(false, false, 0, 0));
        assert!(should_stop_trim(false, false, 1, 0));
        assert!(should_stop_trim(false, false, 0, 1));

        // Emergency low-RAM (`short_mem` / `Band::Red`) overrides busy pauses.
        assert!(!should_stop_trim(false, true, 0, 0));
        assert!(!should_stop_trim(false, true, 2, 0));
        assert!(!should_stop_trim(false, true, 0, 5));
        assert!(!should_stop_trim(false, true, 2, 5));

        // Shutdown always stops immediately, even during emergency low-RAM trims.
        assert!(should_stop_trim(true, false, 0, 0));
        assert!(should_stop_trim(true, false, 1, 1));
        assert!(should_stop_trim(true, true, 0, 0));
        assert!(should_stop_trim(true, true, 2, 5));
    }

    #[test]
    fn take_out_budgeted_pauses_on_bg_gfx_pending_resumes_and_overrides_on_short_mem_and_exit() {
        use std::sync::atomic::AtomicUsize;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            PAGE_READWRITE, UnmapViewOfFile,
        };
        const LEN: usize = PIECE * 2;
        // SAFETY: anonymous section mapped, trimmed, and unmapped solely in this test.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                LEN as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let base = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, LEN).Value as usize;
            assert_ne!(base, 0);

            // Pause between 4 MiB chunks once `bg_gfx_pending` rises above 0.
            let calls = AtomicUsize::new(0);
            let bg_pending = AtomicUsize::new(0);
            let paused = take_out_budgeted(base, 0, LEN, Duration::ZERO, 1, None, || {
                if calls.fetch_add(1, Ordering::Relaxed) == 1 {
                    bg_pending.store(1, Ordering::Relaxed);
                }
                should_stop_trim(false, false, 0, bg_pending.load(Ordering::Relaxed))
            });
            assert_eq!(paused.next_offset, PIECE);
            assert_eq!(paused.bytes_unlocked, PIECE as u64);
            assert!(!paused.completed);
            assert!(!paused.unmapped);

            // Resume cleanly once `bg_gfx_pending` drains to 0.
            bg_pending.store(0, Ordering::Relaxed);
            let resumed = take_out_budgeted(base, paused.next_offset, LEN, Duration::ZERO, 1, None, || {
                should_stop_trim(false, false, 0, bg_pending.load(Ordering::Relaxed))
            });
            assert_eq!(resumed.next_offset, LEN);
            assert_eq!(resumed.bytes_unlocked, PIECE as u64);
            assert!(resumed.completed);
            assert!(!resumed.unmapped);

            // `short_mem` / emergency override ignores pending BG PSOs and completes.
            let emergency = take_out_budgeted(base, 0, LEN, Duration::ZERO, 1, None, || {
                should_stop_trim(false, true, 2, 5)
            });
            assert_eq!(emergency.next_offset, LEN);
            assert_eq!(emergency.bytes_unlocked, LEN as u64);
            assert!(emergency.completed);
            assert!(!emergency.unmapped);

            // Shutdown stops before the very first `VirtualUnlock` chunk even on emergency.
            let exiting = take_out_budgeted(base, 0, LEN, Duration::ZERO, 1, None, || {
                should_stop_trim(true, true, 0, 0)
            });
            assert_eq!(exiting.next_offset, 0);
            assert_eq!(exiting.bytes_unlocked, 0);
            assert!(!exiting.completed);
            assert!(!exiting.unmapped);

            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: base as *mut _ });
            CloseHandle(section);
        }
    }

    #[test]
    fn partial_offsets_resume_clear_and_prune() {
        let mut offsets = Vec::new();
        assert_eq!(partial_offset_for(&offsets, 0x1000), 0);
        set_partial_offset(&mut offsets, 0x1000, 0);
        assert!(offsets.is_empty());

        set_partial_offset(&mut offsets, 0x1000, 4 << 20);
        assert_eq!(partial_offset_for(&offsets, 0x1000), 4 << 20);
        set_partial_offset(&mut offsets, 0x1000, 12 << 20);
        assert_eq!(offsets.len(), 1);
        assert_eq!(partial_offset_for(&offsets, 0x1000), 12 << 20);

        set_partial_offset(&mut offsets, 0x2000, 8 << 20);
        prune_partial_offsets(&mut offsets, &[(0x2000, 64 << 20)]);
        assert_eq!(partial_offset_for(&offsets, 0x1000), 0);
        assert_eq!(partial_offset_for(&offsets, 0x2000), 8 << 20);

        clear_partial_offset(&mut offsets, 0x2000);
        assert!(offsets.is_empty());
    }

    #[test]
    fn interrupted_retry_period_backs_off_then_parks() {
        let base = Duration::from_secs(60);
        assert_eq!(interrupted_retry_period(base, 1, 1, false), Duration::from_secs(5));
        assert_eq!(interrupted_retry_period(base, LOOKS - 1, 3, false), Duration::from_secs(5));
        assert_eq!(interrupted_retry_period(base, LOOKS, 1, false), Duration::from_secs(15));
        assert_eq!(interrupted_retry_period(base, LOOKS, 2, false), Duration::from_secs(30));
        assert_eq!(interrupted_retry_period(base, LOOKS, 3, false), Duration::from_secs(30));
        assert_eq!(interrupted_retry_period(base, LOOKS, 4, false), Duration::from_secs(IDLE_POLL_SECS));
        assert_eq!(interrupted_retry_period(base, LOOKS, 1, true), Duration::from_secs(15));
        assert_eq!(interrupted_retry_period(base, LOOKS, 5, true), Duration::from_secs(30));
    }

    #[test]
    fn d3dscache_ratio_guard_detects_truncation_only_above_512_mib() {
        const MIB: u64 = 1 << 20;
        assert!(d3dscache_healthy(0, 0));
        assert!(d3dscache_healthy(10 * MIB, 511 * MIB));
        // Compact healthy store (298 MiB vs 3,715 MiB code cache) must not trip `/ 32` (`W37-B26a`).
        assert!(d3dscache_healthy(298 * MIB, 3715 * MIB));
        assert!(!d3dscache_healthy(100 * MIB, 3715 * MIB));
        assert!(d3dscache_healthy(1500 * MIB, 3715 * MIB));
        let code = 4000 * MIB;
        assert!(d3dscache_healthy(code / 32, code));
        assert!(!d3dscache_healthy(code / 32 - 1, code));
    }

    #[test]
    fn judge_driver_store_forgives_emptied_store_and_caps_unexplained_losses() {
        const MIB: u64 = 1 << 20;
        let code = 16_000 * MIB; // code / 32 = 500 MiB
        // Healthy initial store records size cleanly.
        let v0 = judge_driver_store(DriverStoreRecord::default(), 1000 * MIB, code);
        assert!(!v0.emptied && !v0.truncated);
        assert_eq!(v0.next, DriverStoreRecord { last_bytes: 1000 * MIB, losses: 0, gave_up: false });

        // First unexplained truncation (still >= prev / 4 = 250 MiB, < code / 32 = 500 MiB) is forgiven once.
        let v1 = judge_driver_store(v0.next, 400 * MIB, code);
        assert!(!v1.emptied && v1.truncated && v1.refill_allowed && !v1.next.gave_up);
        assert_eq!(v1.next.losses, 1);

        // Second unexplained truncation (still >= prev / 4 = 100 MiB, < code / 32 = 500 MiB) marks gave_up.
        let v2 = judge_driver_store(v1.next, 350 * MIB, code);
        assert!(!v2.emptied && v2.truncated && !v2.refill_allowed && v2.next.gave_up);
        assert_eq!(v2.next.losses, 2);

        // Externally emptied store (< prev / 4 = 87.5 MiB with prev >= MIN_PREV_FOR_EMPTIED) resets gave_up.
        let v3 = judge_driver_store(v2.next, 80 * MIB, code);
        assert!(v3.emptied && v3.truncated && v3.refill_allowed && !v3.next.gave_up);
        assert_eq!(v3.next, DriverStoreRecord { last_bytes: 80 * MIB, losses: 0, gave_up: false });

        // Prior store below MIN_PREV_FOR_EMPTIED (64 MiB) must not trigger emptied forgiveness.
        let tiny = DriverStoreRecord { last_bytes: 63 * MIB, losses: 1, gave_up: false };
        let v4 = judge_driver_store(tiny, 10 * MIB, code);
        assert!(!v4.emptied && v4.truncated && v4.next.gave_up);

        // Round-trip serialization.
        assert_eq!(parse_driver_store_record(&format_driver_store_record(v2.next)), v2.next);
    }

    #[cfg(windows)]
    #[test]
    fn dxcache_prune_guards_4gib_cliff_skips_recent_and_locked_groups() {
        use std::os::windows::fs::OpenOptionsExt;
        use std::time::{Duration, SystemTime};
        let root = std::env::temp_dir().join(format!("larp-dxcache-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let make = |name: &str, bytes: usize, age_secs: u64| {
            let p = root.join(name);
            let f = std::fs::File::create(&p).unwrap();
            f.set_len(bytes as u64).unwrap();
            let t = SystemTime::now() - Duration::from_secs(age_secs);
            f.set_modified(t).unwrap();
            p
        };

        // Group A (oldest, unlocked, >1h): should be pruned first (pair .nvph + .toc).
        let a_nvph = make("aaa.nvph", 4096, 7200);
        let a_toc = make("aaa.toc", 512, 7100);
        // Group B (older than C, locked by open handle): must be skipped cleanly, keeping .toc.
        let b_nvph = make("bbb.nvph", 4096, 6500);
        let b_toc = make("bbb.toc", 512, 6400);
        let _b_lock = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&b_nvph)
            .unwrap();
        // Group C (unlocked, >1h, next oldest): pruned to reach target.
        let c_nvph = make("ccc.nvph", 4096, 5400);
        // Group D (young, <1h): must stay untouched even if we still exceed target.
        let d_nvph = make("ddd.nvph", 4096, 600);
        // Total = 4*4096 + 2*512 = 17,408 bytes. Trigger = 10,000, target = 10,000.
        let report = prune_dxcache_dir(
            &root,
            SystemTime::now(),
            10_000,
            10_000,
            Duration::from_secs(3600),
        );
        assert_eq!(report.total_before, 17_408);
        assert_eq!(report.pruned_groups, 2);
        assert_eq!(report.pruned_files, 3);
        assert_eq!(report.skipped_locked, 1);
        assert_eq!(report.freed_bytes, 4096 + 512 + 4096);
        assert_eq!(report.remaining_bytes, 4096 + 512 + 4096);
        assert!(!a_nvph.exists() && !a_toc.exists());
        assert!(b_nvph.exists() && b_toc.exists());
        assert!(!c_nvph.exists());
        assert!(d_nvph.exists());

        // Below trigger: no deletions occur.
        let noop = prune_dxcache_dir(
            &root,
            SystemTime::now(),
            report.remaining_bytes,
            0,
            Duration::from_secs(0),
        );
        assert_eq!(noop.pruned_files, 0);
        assert!(d_nvph.exists());

        drop(_b_lock);
        let _ = std::fs::remove_dir_all(&root);
    }
}
