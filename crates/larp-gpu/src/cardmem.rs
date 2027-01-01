//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), which the
//!   title then streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

pub(crate) mod admission;
pub(crate) mod commit;
pub(crate) mod placeline;
pub(crate) mod trim;
pub(crate) use crate::cardmem_observed::observe_adapter;

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool
        | Pool::RayReconstruction => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// True iff an explicit `--card-budget` was requested at launch (`38-neon-tequila`).
#[inline]
pub(crate) fn has_explicit_budget() -> bool {
    ASKED.load(Relaxed) > 0
}

/// The explicit `--card-budget` requested at launch in bytes, if any.
#[inline]
pub(crate) fn asked_budget() -> Option<u64> {
    let asked = ASKED.load(Relaxed);
    (asked > 0).then_some(asked)
}

/// Optional system-RAM budget override (`LARP_RAM_BUDGET_MB`) for low-RAM testing/tuning.
pub(crate) fn ram_budget_bytes() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("LARP_RAM_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb >= 1024)
            .map(|mb| mb << 20)
    })
}

/// AMD APU UMA Auto Mode (`38-neon-tequila a7a6b1f/1fcbf04`, `LARP_UMA_MODE=1|on|true|auto|0|off|false`):
/// active by default on UMA adapters when no explicit `--card-budget` is set, disabled on discrete GPUs.
pub fn uma_mode() -> bool {
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *MODE.get_or_init(|| {
        match std::env::var("LARP_UMA_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("1" | "on" | "true" | "yes") => Some(true),
            Some("0" | "off" | "false" | "no") => Some(false),
            _ => None,
        }
    });
    if let Some(v) = forced {
        return v && (crate::host::uma_opt() || crate::host::is_uma_if_ready());
    }
    gpu_textures_use_os_ram()
}

/// True when the active card budget is tight (`< 12,800 MiB`, `27-cnf-kittygasm d73298e`).
#[inline]
pub(crate) fn tight_budget() -> bool {
    cached_figures().is_some_and(|f| f.budget > 0 && f.budget < (12_800 << 20))
}

/// Lock-free, syscall-free `(budget, used, target)` VRAM snapshot for sibling
/// crates (`larp-hle` `W22C-3(c)` texture-upgrade stepping).
#[inline]
pub fn vram_budget_and_used() -> Option<(u64, u64, u64)> {
    let f = cached_figures()?;
    Some((f.budget, f.used, f.target()))
}

/// Clean-room UMA guard (`W22C-8`, `38-neon-tequila` concept): returns `true`
/// only on integrated/UMA adapters where GPU textures reside directly in OS RAM
/// (never on discrete GPUs with dedicated VRAM or explicit `--card-budget`).
#[inline]
pub(crate) fn gpu_textures_use_os_ram() -> bool {
    gpu_textures_use_os_ram_for(
        crate::host::uma_opt() || crate::host::is_uma_if_ready(),
        has_explicit_budget(),
    )
}

#[inline]
const fn gpu_textures_use_os_ram_for(is_uma: bool, explicit_budget: bool) -> bool {
    is_uma && !explicit_budget
}

/// Minimum external-process dedicated VRAM usage logged by [`log_vram_neighbours`]
/// (`Q-2.2`, `42-yotikz 206b4a4`).
pub(crate) const VRAM_NEIGHBOUR_MIN_MB: u64 = 200;

/// Extracts `(pid, name)` from a PDH `\GPU Process Memory(*)\Dedicated Usage`
/// instance name (format `pid_<digits>_luid_...` or `pid_<digits>`).
fn parse_pdh_gpu_process_pid(instance: &str) -> Option<u32> {
    let rest = instance.strip_prefix("pid_")?;
    let digits = rest.split('_').next()?;
    digits.parse::<u32>().ok()
}

/// Filters external VRAM neighbours holding `>= min_mb` MiB, excluding `self_pid`,
/// sorted largest-first (`Q-2.2`, `42-yotikz 206b4a4`).
fn filter_vram_neighbours(samples: &[(u32, u64)], self_pid: u32, min_mb: u64) -> Vec<(u32, u64)> {
    let min_bytes = min_mb.saturating_mul(1 << 20);
    let mut by_pid: Vec<(u32, u64)> = Vec::new();
    for &(pid, bytes) in samples {
        if pid == 0 || pid == self_pid {
            continue;
        }
        if let Some(entry) = by_pid.iter_mut().find(|(p, _)| *p == pid) {
            entry.1 = entry.1.saturating_add(bytes);
        } else {
            by_pid.push((pid, bytes));
        }
    }
    by_pid.retain(|&(_, bytes)| bytes >= min_bytes);
    by_pid.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    by_pid
}

/// Threshold (`192 MiB`) of Windows-evicted shared memory above baseline before
/// arming eviction recovery once local VRAM headroom holds positive for 10 s
/// (`NS3-8.2 #1`, `09-darner dadeba34` `#1255`).
const SHARED_OUTSIDE_MIN_BYTES: u64 = 192 << 20;
const SHARED_RECOVERY_HOLD_MS: u64 = 10_000;
const SHARED_POLL_INTERVAL: Duration = Duration::from_secs(3);
const SHARED_OUTSIDE_LOG_INTERVAL_MS: u64 = 5_000;

static SHARED_OUTSIDE_BYTES: AtomicU64 = AtomicU64::new(0);
static EVICTION_RECOVERY_DUE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
static SHARED_OUTSIDE_LOG_LAST_MS: AtomicU64 = AtomicU64::new(0);

/// Latest PDH-measured bytes held in shared RAM above DXGI non-local usage and
/// the session's lowest baseline (`NS3-8.2 #1`, `09-darner dadeba34`).
#[inline]
pub(crate) fn shared_outside_bytes() -> u64 {
    SHARED_OUTSIDE_BYTES.load(Relaxed)
}

/// Consumes the lock-free eviction recovery signal armed when `outside >= 192 MiB`
/// and local VRAM headroom (`budget - usage`) held positive for `>= 10 s`.
///
/// Polled from `texheap::notify_headroom()` to trigger one non-blocking off-thread
/// eviction recovery pass (spare trim + single-heap streamed-texture migration).
#[inline]
pub(crate) fn take_eviction_recovery_due() -> bool {
    if !EVICTION_RECOVERY_DUE.load(Relaxed) {
        return false;
    }
    EVICTION_RECOVERY_DUE.swap(false, std::sync::atomic::Ordering::AcqRel)
}

#[cfg(test)]
pub(crate) fn arm_eviction_recovery_for_test(outside_bytes: u64) {
    SHARED_OUTSIDE_BYTES.store(outside_bytes, Relaxed);
    EVICTION_RECOVERY_DUE.store(true, std::sync::atomic::Ordering::Release);
}

/// Tracks Windows-evicted shared memory (`PDH \Shared Usage - DXGI non-local - min_baseline`)
/// and arms a one-shot recovery signal after `>= 192 MiB` stays outside with positive
/// local VRAM headroom for `>= 10 s` continuously.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct SharedOutsideTracker {
    min_baseline_bytes: Option<u64>,
    outside_bytes: u64,
    headroom_since_ms: Option<u64>,
    last_recovery_outside: u64,
}

impl SharedOutsideTracker {
    const fn new() -> Self {
        Self {
            min_baseline_bytes: None,
            outside_bytes: 0,
            headroom_since_ms: None,
            last_recovery_outside: 0,
        }
    }

    fn observe(
        &mut self,
        shared_bytes: u64,
        dxgi_non_local_bytes: u64,
        local_budget: u64,
        local_used: u64,
        now_ms: u64,
    ) -> bool {
        let excess = shared_bytes.saturating_sub(dxgi_non_local_bytes);
        let baseline = self.min_baseline_bytes.map_or(excess, |b| b.min(excess));
        self.min_baseline_bytes = Some(baseline);
        let outside = excess.saturating_sub(baseline);
        self.outside_bytes = outside;
        if outside < SHARED_OUTSIDE_MIN_BYTES {
            self.headroom_since_ms = None;
            if outside < self.last_recovery_outside {
                self.last_recovery_outside = outside;
            }
            return false;
        }
        if self.last_recovery_outside > 0 && outside <= self.last_recovery_outside {
            self.headroom_since_ms = None;
            return false;
        }
        if local_budget == 0 || local_budget <= local_used {
            self.headroom_since_ms = None;
            return false;
        }
        let since = *self.headroom_since_ms.get_or_insert(now_ms);
        if now_ms.saturating_sub(since) >= SHARED_RECOVERY_HOLD_MS {
            self.headroom_since_ms = None;
            self.last_recovery_outside = outside;
            return true;
        }
        false
    }

    fn baseline_bytes(&self) -> u64 {
        self.min_baseline_bytes.unwrap_or(0)
    }
}

fn pdh_instance_matches_luid(instance: &str, luid_tag: Option<&str>) -> bool {
    let Some(tag) = luid_tag else {
        return true;
    };
    let lower = instance.to_ascii_lowercase();
    !lower.contains("_luid_") || lower.contains(tag)
}

fn sum_process_shared_bytes(samples: &[(u32, bool, u64)], self_pid: u32) -> Option<u64> {
    let mut saw_self = false;
    let mut total = 0u64;
    for &(pid, luid_ok, bytes) in samples {
        if pid == self_pid && luid_ok {
            saw_self = true;
            total = total.saturating_add(bytes);
        }
    }
    saw_self.then_some(total)
}

#[cfg(windows)]
mod pdh {
    use std::ffi::c_void;
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{s, w};

    type PdhOpenQueryW = unsafe extern "system" fn(*const u16, usize, *mut isize) -> i32;
    type PdhAddEnglishCounterW =
        unsafe extern "system" fn(isize, *const u16, usize, *mut isize) -> i32;
    type PdhCollectQueryData = unsafe extern "system" fn(isize) -> i32;
    type PdhCloseQuery = unsafe extern "system" fn(isize) -> i32;
    type PdhGetFormattedCounterArrayW =
        unsafe extern "system" fn(isize, u32, *mut u32, *mut u32, *mut c_void) -> i32;

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        _pad: u32,
        large_value: i64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        name: *mut u16,
        value: PdhFmtCounterValue,
    }

    const PDH_FMT_LARGE: u32 = 0x0000_0400;
    const PDH_MORE_DATA: i32 = 0x8000_07D2u32 as i32;

    #[derive(Clone, Copy)]
    pub(super) struct PdhApi {
        open: PdhOpenQueryW,
        add: PdhAddEnglishCounterW,
        collect: PdhCollectQueryData,
        get_arr: PdhGetFormattedCounterArrayW,
        close: PdhCloseQuery,
    }

    pub(super) struct PdhQuery {
        close: PdhCloseQuery,
        handle: isize,
        counter: isize,
    }

    impl Drop for PdhQuery {
        fn drop(&mut self) {
            if self.handle != 0 {
                // SAFETY: handle opened by `PdhOpenQueryW` and closed once on drop.
                unsafe { (self.close)(self.handle) };
            }
        }
    }

    impl PdhApi {
        pub(super) fn load() -> Option<Self> {
            // SAFETY: dynamic symbol resolution from standard system `pdh.dll`.
            let pdh = unsafe { LoadLibraryW(w!("pdh.dll")) }.ok()?;
            // SAFETY: exact Win32 PDH entry point signatures.
            unsafe {
                Some(Self {
                    open: GetProcAddress(pdh, s!("PdhOpenQueryW"))
                        .map(|f| std::mem::transmute::<_, PdhOpenQueryW>(f))?,
                    add: GetProcAddress(pdh, s!("PdhAddEnglishCounterW"))
                        .map(|f| std::mem::transmute::<_, PdhAddEnglishCounterW>(f))?,
                    collect: GetProcAddress(pdh, s!("PdhCollectQueryData"))
                        .map(|f| std::mem::transmute::<_, PdhCollectQueryData>(f))?,
                    get_arr: GetProcAddress(pdh, s!("PdhGetFormattedCounterArrayW"))
                        .map(|f| std::mem::transmute::<_, PdhGetFormattedCounterArrayW>(f))?,
                    close: GetProcAddress(pdh, s!("PdhCloseQuery"))
                        .map(|f| std::mem::transmute::<_, PdhCloseQuery>(f))?,
                })
            }
        }

        pub(super) fn open_counter(&self, counter_path_utf16: &[u16]) -> Option<PdhQuery> {
            let mut handle: isize = 0;
            // SAFETY: PDH query opened and wrapped in `PdhQuery` for unconditional close.
            if unsafe { (self.open)(std::ptr::null(), 0, &mut handle) } != 0 || handle == 0 {
                return None;
            }
            let mut query = PdhQuery {
                close: self.close,
                handle,
                counter: 0,
            };
            // SAFETY: live query handle and NUL-terminated UTF-16 counter path.
            if unsafe { (self.add)(query.handle, counter_path_utf16.as_ptr(), 0, &mut query.counter) }
                != 0
            {
                return None;
            }
            Some(query)
        }

        pub(super) fn collect_instances(&self, query: &PdhQuery) -> Option<Vec<(String, u64)>> {
            // SAFETY: live query handle and counter handle.
            if unsafe { (self.collect)(query.handle) } != 0 {
                return None;
            }
            let mut buf_bytes: u32 = 0;
            let mut item_count: u32 = 0;
            // SAFETY: sizing probe with null buffer.
            let st = unsafe {
                (self.get_arr)(
                    query.counter,
                    PDH_FMT_LARGE,
                    &mut buf_bytes,
                    &mut item_count,
                    std::ptr::null_mut(),
                )
            };
            if (st != PDH_MORE_DATA && st != 0) || buf_bytes == 0 || buf_bytes > (4 << 20) {
                return None;
            }
            let mut buf = vec![0u8; buf_bytes as usize];
            // SAFETY: writable buffer sized to `buf_bytes`.
            if unsafe {
                (self.get_arr)(
                    query.counter,
                    PDH_FMT_LARGE,
                    &mut buf_bytes,
                    &mut item_count,
                    buf.as_mut_ptr().cast(),
                )
            } != 0
            {
                return None;
            }
            let count = (item_count as usize)
                .min(buf.len() / std::mem::size_of::<PdhFmtCounterValueItemW>());
            // SAFETY: buffer sized by PDH for `item_count` contiguous items.
            let items = unsafe {
                std::slice::from_raw_parts(buf.as_ptr().cast::<PdhFmtCounterValueItemW>(), count)
            };
            let mut out = Vec::with_capacity(count);
            for item in items {
                if item.name.is_null() || item.value.c_status > 1 || item.value.large_value < 0 {
                    continue;
                }
                let mut len = 0usize;
                // SAFETY: NUL-terminated UTF-16 instance name bounded to 256 code units.
                while len < 256 && unsafe { *item.name.add(len) } != 0 {
                    len += 1;
                }
                let inst =
                    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(item.name, len) });
                out.push((inst, item.value.large_value as u64));
            }
            Some(out)
        }
    }
}

#[cfg(windows)]
fn ensure_shared_outside_watch_started() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if crate::host::on_wine() {
            return;
        }
        let luid_tag = crate::host::host_if_initialized()
            .and_then(|h| h.adapter())
            // SAFETY: plain read-only DXGI adapter description query.
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .map(|d| {
                format!(
                    "_luid_0x{:08x}_0x{:08x}_",
                    d.AdapterLuid.HighPart as u32, d.AdapterLuid.LowPart
                )
            });
        let _ = std::thread::Builder::new()
            .name("larp-pdh-shared".into())
            .spawn(move || pdh_shared_watch_thread(luid_tag));
    });
}

#[cfg(not(windows))]
fn ensure_shared_outside_watch_started() {}

#[cfg(windows)]
fn pdh_shared_watch_thread(luid_tag: Option<String>) {
    let Some(api) = pdh::PdhApi::load() else {
        return;
    };
    let counter_path: Vec<u16> = "\\GPU Process Memory(*)\\Shared Usage\0"
        .encode_utf16()
        .collect();
    let self_pid = std::process::id();
    let mut query: Option<pdh::PdhQuery> = None;
    let mut tracker = SharedOutsideTracker::new();
    loop {
        std::thread::sleep(SHARED_POLL_INTERVAL);
        if !LAST_VALID.load(std::sync::atomic::Ordering::Acquire) {
            continue;
        }
        if query.is_none() {
            query = api.open_counter(&counter_path);
        }
        let Some(ref q) = query else {
            continue;
        };
        let Some(raw_samples) = api.collect_instances(q) else {
            query = None;
            continue;
        };
        let parsed: Vec<(u32, bool, u64)> = raw_samples
            .iter()
            .filter_map(|(inst, bytes)| {
                let pid = parse_pdh_gpu_process_pid(inst)?;
                let luid_ok = pdh_instance_matches_luid(inst, luid_tag.as_deref());
                Some((pid, luid_ok, *bytes))
            })
            .collect();
        let Some(shared) = sum_process_shared_bytes(&parsed, self_pid) else {
            continue;
        };
        let dxgi_non_local = LAST_NON_LOCAL_USED.load(Relaxed);
        let local_budget = LAST_BUDGET.load(Relaxed);
        let local_used = LAST_USED.load(Relaxed);
        let now_ms = spike_now_ms();
        let triggered = tracker.observe(shared, dxgi_non_local, local_budget, local_used, now_ms);
        SHARED_OUTSIDE_BYTES.store(tracker.outside_bytes, Relaxed);
        if triggered {
            EVICTION_RECOVERY_DUE.store(true, std::sync::atomic::Ordering::Release);
            tracing::warn!(
                outside_mib = tracker.outside_bytes >> 20,
                shared_mib = shared >> 20,
                dxgi_non_local_mib = dxgi_non_local >> 20,
                baseline_mib = tracker.baseline_bytes() >> 20,
                headroom_mib = local_budget.saturating_sub(local_used) >> 20,
                "card memory: >=192 MiB evicted to shared RAM with positive VRAM headroom for >=10s; armed eviction recovery signal (PDH)"
            );
        } else if tracker.outside_bytes > 0 {
            let prev = SHARED_OUTSIDE_LOG_LAST_MS.load(Relaxed);
            if (prev == 0 || now_ms.saturating_sub(prev) >= SHARED_OUTSIDE_LOG_INTERVAL_MS)
                && SHARED_OUTSIDE_LOG_LAST_MS
                    .compare_exchange(prev, now_ms.max(1), Relaxed, Relaxed)
                    .is_ok()
            {
                tracing::info!(
                    outside_mib = tracker.outside_bytes >> 20,
                    shared_mib = shared >> 20,
                    dxgi_non_local_mib = dxgi_non_local >> 20,
                    baseline_mib = tracker.baseline_bytes() >> 20,
                    recovery_due = EVICTION_RECOVERY_DUE.load(Relaxed),
                    "card memory: Windows shared-RAM evicted bytes telemetry (PDH)"
                );
            }
        }
    }
}

/// Best-effort PDH logger for external processes holding `>= 200 MB` dedicated
/// VRAM (`Q-2.2`, `42-yotikz 206b4a4`). Rate-limited to once per 30 s and loaded
/// dynamically from `pdh.dll` (zero link-time dependency, zero hot-path cost).
pub(crate) fn log_vram_neighbours() {
    static LAST_MS: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let prev = LAST_MS.load(Relaxed);
    if prev != 0 && now.saturating_sub(prev) < 30_000 {
        return;
    }
    if LAST_MS.compare_exchange(prev, now, Relaxed, Relaxed).is_err() {
        return;
    }
    #[cfg(windows)]
    {
        let Some(api) = pdh::PdhApi::load() else {
            return;
        };
        let counter_path: Vec<u16> = "\\GPU Process Memory(*)\\Dedicated Usage\0"
            .encode_utf16()
            .collect();
        let Some(query) = api.open_counter(&counter_path) else {
            return;
        };
        let samples: Vec<(u32, u64)> = api
            .collect_instances(&query)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(inst, bytes)| {
                (bytes > 0)
                    .then(|| parse_pdh_gpu_process_pid(&inst).map(|pid| (pid, bytes)))
                    .flatten()
            })
            .collect();
        drop(query);

        let heavy = filter_vram_neighbours(&samples, std::process::id(), VRAM_NEIGHBOUR_MIN_MB);
        if !heavy.is_empty() {
            let summary: Vec<String> = heavy
                .iter()
                .take(6)
                .map(|(pid, bytes)| format!("pid={pid}:{}MiB", bytes >> 20))
                .collect();
            tracing::info!(
                target: "larp_gpu::cardmem",
                threshold_mb = VRAM_NEIGHBOUR_MIN_MB,
                neighbours = %summary.join(", "),
                "card memory: external GPU VRAM neighbours >= 200 MiB (PDH)"
            );
        }
    }
}

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's held against WDDM inflation ([`calm_budget`]), or
    /// the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own raw budget (never modified by [`calm_budget`]).
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

impl Figures {
    /// What the layer aims to stay under: the budget less a safety margin
    /// (at least [`MARGIN_LEAST`]). 6–12 GB-class GPUs (`4..13 GiB` DXGI budget)
    /// reserve a 10% margin instead of 1/16 so kept-mip eviction and idle
    /// sparse-tile unmapping engage before physical VRAM reaches the WDDM
    /// paging cliff (~90–94%+ alongside desktop/DWM overhead). A 6 GB card
    /// reports ~5.0–5.2 GiB DXGI budget, so `< 6 GiB` previously fell through
    /// to the `1/16` branch (`BNT-194`).
    pub(crate) fn target(&self) -> u64 {
        let margin = if self.budget >= (4 << 30) && self.budget < HIGH_VRAM_FROM {
            self.budget / 10
        } else {
            self.budget / 16
        };
        self.budget.saturating_sub(margin.max(MARGIN_LEAST))
    }

    /// Whether current usage exceeds the active non-zero budget.
    #[inline]
    pub(crate) fn over_budget(&self) -> bool {
        self.budget != 0 && self.used > self.budget
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`] (or fixed
    /// `128 MiB` on AMD APU UMA per `17-revive 53ba261`).
    pub(crate) fn reserve(&self) -> u64 {
        reserve_for_with_slim(self.budget, crate::host::uma_opt(), slim_vram_reserve())
    }

    /// Free space wanted in streamed-texture heaps right now (`W23C-3`, ref
    /// `42-yotikz 0eab4e1`, `GPL-3.0-or-later`).
    ///
    /// Past `target()` but still below the halfway point to `budget`, cap
    /// eviction demand to `cushion` (what upcoming frames actually allocate)
    /// so `< 10 GiB` cards do not drop and re-read 300–1000 kept textures/s
    /// for a small overshoot that evicting kept textures cannot lower; above
    /// [`Self::most`], request the full excess so whole heaps return to DXGI.
    #[inline]
    pub(crate) fn free_wanted(&self, cushion: u64) -> u64 {
        let aim = self.used.saturating_add(self.reserve());
        aim.saturating_sub(self.target())
            .min(cushion.max(aim.saturating_sub(self.most())))
    }

    /// Half the margin past [`Self::target`]: above this point VRAM usage must
    /// come down even at the cost of dropping kept textures.
    #[inline]
    pub(crate) fn most(&self) -> u64 {
        let target = self.target();
        self.budget.saturating_sub(self.budget.saturating_sub(target) / 2)
    }

    /// True once usage exceeds [`Self::most`] and whole heaps must be reclaimed.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn short(&self) -> bool {
        self.used > self.most()
    }
}

/// `LARP_SLIM_VRAM_RESERVE` (default ON unless `0|off|false|no`, `85-vodka-slim`):
/// tighter VRAM reserve (`budget/32`, floor `128 MiB`) on `<10 GiB` cards and
/// `budget/4` auto stream cap on `<5.6 GiB` cards.
pub(crate) fn slim_vram_reserve() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_SLIM_VRAM_RESERVE")
                .ok()
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Some("0" | "off" | "false" | "no")
        )
    })
}

/// `LARP_ALIAS_PACK_BEST` (default ON unless `0|off|false|no`, `47-clancy f669d65`):
/// leaves `3 GiB` headroom before keeping alias-pool members apart on `<10 GiB` cards.
#[inline(always)]
pub(crate) const fn alias_pack_best() -> bool {
    true
}

/// Room left for the world before keeping alias-pool members apart (`47-clancy f669d65`).
pub(crate) fn apart_slack(f: Figures) -> u64 {
    apart_slack_for(f, alias_pack_best())
}

#[inline]
const fn apart_slack_for(f: Figures, pack_best: bool) -> u64 {
    if pack_best && f.budget != 0 && f.budget < LOW_VRAM_UNDER {
        APART_SLACK_SMALL
    } else {
        APART_SLACK
    }
}

#[inline]
#[cfg_attr(not(test), allow(dead_code))]
fn reserve_for(budget: u64, uma: bool) -> u64 {
    reserve_for_with_slim(budget, uma, true)
}

#[inline]
fn reserve_for_with_slim(budget: u64, uma: bool, slim: bool) -> u64 {
    if uma {
        128 << 20
    } else if slim && budget != 0 && budget < LOW_VRAM_UNDER {
        (budget / 32).clamp(RESERVE_LEAST_TIGHT, RESERVE_MOST)
    } else {
        (budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// Effective DXGI budget cap for AMD APU UMA (`17-revive 53ba261` + `38-neon-tequila a7a6b1f`,
/// GPL-3.0): returns `0` if `shared == 0` (Windows already accounts all memory in LOCAL,
/// preventing double-counting); handles BIOS `Auto` (`dedicated < 2 GiB`) by scaling from
/// `shared` (`<= 12 GiB`).
#[inline]
fn uma_budget_cap(dedicated: u64, shared: u64) -> u64 {
    if shared == 0 {
        return 0;
    }
    if dedicated < (2 << 30) {
        return dedicated.saturating_add(shared.saturating_mul(3) / 4).min(12 << 30);
    }
    dedicated.max(12 << 30).min(dedicated.saturating_add(shared / 2))
}

/// Unified UMA budget cap across BIOS `Auto` (512 MB L1) & fixed-carveout APUs
/// (`38-neon-tequila a7a6b1f/1fcbf04`): when `full_uma_mode` is active, sizes the
/// GPU budget from `dedicated + os_total` RAM (`32+ GB -> 15 GiB`, `24 GB -> 10.5 GiB`,
/// `16 GB -> 6.5 GiB`, `<= 12 GB -> 4 GiB`).
#[inline]
fn uma_budget_cap_for(dedicated: u64, shared: u64, os_total: u64, full_uma_mode: bool) -> u64 {
    if !full_uma_mode {
        return uma_budget_cap(dedicated, shared);
    }
    if shared == 0 {
        return 0;
    }
    let total_uma = dedicated.saturating_add(os_total);
    if total_uma >= (56 << 30) {
        dedicated.max(20 << 30)
    } else if total_uma >= (28 << 30) {
        dedicated.max(15 << 30)
    } else if total_uma >= (20 << 30) {
        10_752 << 20
    } else if total_uma >= (13_500 << 20) {
        6_656 << 20
    } else if total_uma > 0 {
        4_096 << 20
    } else {
        uma_budget_cap(dedicated, shared)
    }
}

/// Prevents UMA L0 `Place::Pc` double-counting when Windows reports `shared_budget == 0`
/// under fixed presets (`38-neon-tequila 1fcbf04`).
#[inline]
fn effective_vram_used(own_used: u64, shared_budget: u64) -> u64 {
    if crate::host::is_uma_if_ready() && shared_budget == 0 && !uma_mode() {
        let pc = crate::hostmem::now().total(crate::hostmem::Place::Pc);
        own_used.saturating_sub(pc)
    } else {
        own_used
    }
}

/// Resolves `(budget, used)` from DXGI local + shared memory figures without
/// double-counting on Windows UMA adapters where `shared == 0`.
#[inline]
fn uma_figures(
    uma: bool,
    own_budget: u64,
    own_used: u64,
    shared_budget: u64,
    shared_used: u64,
    cap: u64,
) -> (u64, u64) {
    if !uma || cap == 0 {
        (own_budget, own_used)
    } else {
        (
            own_budget.saturating_add(shared_budget / 2).min(cap),
            own_used.saturating_add(shared_used),
        )
    }
}

/// The least margin between the budget and the target.
const MARGIN_LEAST: u64 = 256 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_LEAST_TIGHT: u64 = 128 << 20;
const RESERVE_MOST: u64 = 1 << 30;
/// Alias-pool isolation headroom (`47-clancy f669d65`: `3 GiB` on `<10 GiB` cards).
const APART_SLACK: u64 = 1536 << 20;
const APART_SLACK_SMALL: u64 = 3 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// Treat the last 5% of the shared budget as headroom for required uploads (`02-larpcity #6911`).
const NON_LOCAL_MARGIN_DIVISOR: u64 = 20;

/// One DXGI memory snapshot capturing both local VRAM and discrete non-local shared pressure
/// (`02-larpcity #6911`) plus the `< 10 GiB` discrete `NonLocal` spill latch (`PEG-12b`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Snapshot {
    pub(crate) local: Figures,
    pub(crate) non_local_budget: u64,
    pub(crate) non_local_used: u64,
    pub(crate) non_local_tight: bool,
    pub(crate) non_local_spill_latched: bool,
    discrete: bool,
}

impl Snapshot {
    pub(crate) fn from_parts(local: Figures, non_local_budget: u64, non_local_used: u64, uma: Option<bool>) -> Self {
        Self::from_parts_with_spill(local, non_local_budget, non_local_used, uma, false)
    }

    pub(crate) fn from_parts_with_spill(
        local: Figures,
        non_local_budget: u64,
        non_local_used: u64,
        uma: Option<bool>,
        non_local_spill_latched: bool,
    ) -> Self {
        let discrete = uma == Some(false);
        Self {
            local,
            non_local_budget,
            non_local_used,
            // Only discrete adapters (`uma == Some(false)`) supply an independent shared-memory pressure signal.
            non_local_tight: discrete
                && non_local_budget != 0
                && non_local_used >= non_local_budget.saturating_sub(non_local_budget / NON_LOCAL_MARGIN_DIVISOR),
            non_local_spill_latched: discrete && non_local_spill_latched,
            discrete,
        }
    }

    fn non_local_tight_with(self, pending_pc: u64) -> bool {
        self.non_local_tight
            || (self.discrete
                && self.non_local_budget != 0
                && self.non_local_used.saturating_add(pending_pc)
                    >= self.non_local_budget.saturating_sub(self.non_local_budget / NON_LOCAL_MARGIN_DIVISOR))
    }

    fn spill_cap_with(self, used: u64, pending_pc: u64) -> Option<u64> {
        let threshold = self.local.budget.saturating_sub(self.local.budget / 4);
        (self.non_local_tight_with(pending_pc) && self.local.budget != 0 && used >= threshold).then_some(threshold)
    }

    fn spill_cap(self, used: u64) -> Option<u64> {
        self.spill_cap_with(used, 0)
    }

    pub(crate) fn spill_pressure(self) -> bool {
        self.non_local_spill_latched || self.spill_cap(self.local.used).is_some()
    }

    pub(crate) fn under_pressure(self) -> bool {
        self.local.budget != 0 && (self.local.used > self.local.target() || self.spill_pressure())
    }

    /// Copy placement cap under discrete shared-memory pressure (`#6911`): if shared RAM
    /// is >= 95% full and local VRAM has already crossed 75%, hold copies at 75%; otherwise
    /// allow requests up to `normal_cap` (normally 80% / tier cap) so a single copy can cross
    /// 75% without prematurely spilling to the already-full shared segment.
    #[cfg(test)]
    fn placement_cap(self, used_before_request: u64, normal_cap: u64) -> u64 {
        self.placement_cap_with_pending(used_before_request, 0, normal_cap)
    }

    /// Copy placement cap accounting for in-flight / recently committed PC
    /// allocations (`02-larpcity 61c32d96e`).
    pub(crate) fn placement_cap_with_pending(
        self,
        used_before_request: u64,
        pending_pc: u64,
        normal_cap: u64,
    ) -> u64 {
        match self.spill_cap_with(used_before_request, pending_pc) {
            Some(spill) => spill.min(normal_cap),
            None => normal_cap,
        }
    }
}

/// Checks `used + grown + bytes <= target` without u64 overflow (`02-larpcity #6911`).
#[inline]
fn fits_growth(used: u64, grown: u64, bytes: u64, target: u64) -> bool {
    u128::from(used) + u128::from(grown) + u128::from(bytes) <= u128::from(target)
}

/// `< 10 GiB` discrete `NonLocal` spill hysteresis latch thresholds (`PEG-12b` `[CLEAN-ROOM]`):
/// asserts `+1` mip-drop bias only after `non_local_used >= 1,152 MiB` stays sustained for
/// `NON_LOCAL_SPILL_HOLD_MS` (`BNT-096`), and releases only at `<= 864 MiB`.
const NON_LOCAL_SPILL_ON_BYTES: u64 = 1_152 << 20;
const NON_LOCAL_SPILL_OFF_BYTES: u64 = 864 << 20;
const NON_LOCAL_SPILL_HOLD_MS: u64 = 2_000;

#[inline]
const fn non_local_spill_eligible(discrete: bool, local_budget: u64, dedicated: u64) -> bool {
    discrete
        && local_budget != 0
        && (local_budget < LOW_VRAM_UNDER || (dedicated != 0 && dedicated < LOW_VRAM_UNDER))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct NonLocalSpillLatch {
    latched: bool,
    latches: u64,
    on_since_ms: Option<u64>,
}

impl NonLocalSpillLatch {
    const fn new() -> Self {
        Self { latched: false, latches: 0, on_since_ms: None }
    }

    /// Steps the hysteresis latch and returns `(latched, edge_changed)`.
    fn observe(
        &mut self,
        discrete: bool,
        local_budget: u64,
        dedicated: u64,
        non_local_used: u64,
        now_ms: u64,
    ) -> (bool, bool) {
        if !non_local_spill_eligible(discrete, local_budget, dedicated) {
            let changed = self.latched;
            self.latched = false;
            self.on_since_ms = None;
            return (false, changed);
        }
        if !self.latched {
            if non_local_used >= NON_LOCAL_SPILL_ON_BYTES {
                let since = *self.on_since_ms.get_or_insert(now_ms);
                if now_ms.saturating_sub(since) >= NON_LOCAL_SPILL_HOLD_MS {
                    self.latched = true;
                    self.on_since_ms = None;
                    self.latches = self.latches.saturating_add(1);
                    return (true, true);
                }
            } else {
                self.on_since_ms = None;
            }
            return (false, false);
        }
        if non_local_used <= NON_LOCAL_SPILL_OFF_BYTES {
            self.latched = false;
            self.on_since_ms = None;
            return (false, true);
        }
        (true, false)
    }
}

/// Adaptive 5 s-drop spill margin for `<= 8 GiB` cards (`W37-A10`, adapted
/// from `20-tequila @ a3166915` `limit::Falls`, zero env flags).
///
/// Tracks the largest drop in remaining local VRAM headroom over any 5 s window
/// within the last 60 s (`384..=768 MiB`, `512 MiB` floor on `<= 5.5 GiB` 6 GB
/// cards). Holds `768 MiB` during loading and for 15 s of settled gameplay, and
/// resets immediately on eviction, refusal, or lost DXGI samples.
pub(crate) struct Falls {
    left: VecDeque<(Instant, i64)>,
    fell: VecDeque<(Instant, u64)>,
}

impl Falls {
    pub(crate) const WITHIN: Duration = Duration::from_secs(5);
    const KEPT: Duration = Duration::from_secs(60);
    const WARM: Duration = Duration::from_secs(15);
    const APART: Duration = Duration::from_millis(100);
    pub(crate) const LEAST: u64 = 384 << 20;
    pub(crate) const MOST: u64 = 768 << 20;
    pub(crate) const SMALL_ROOM_MAX: u64 = 8 << 30;
    pub(crate) const SIX_ROOM: u64 = 5_632 << 20;
    pub(crate) const SIX_LEAST: u64 = 512 << 20;

    pub(crate) const fn new() -> Self {
        Self { left: VecDeque::new(), fell: VecDeque::new() }
    }

    pub(crate) fn reset(&mut self) {
        self.left.clear();
        self.fell.clear();
    }

    pub(crate) fn observe(&mut self, now: Instant, left: i64, settled: bool) -> u64 {
        if !settled {
            self.reset();
            return Self::MOST;
        }
        self.look(now, left)
    }

    pub(crate) fn look(&mut self, now: Instant, left: i64) -> u64 {
        match self.left.back_mut() {
            Some((at, most)) if now.saturating_duration_since(*at) < Self::APART => {
                *most = (*most).max(left);
            }
            _ => self.left.push_back((now, left)),
        }
        while self
            .left
            .front()
            .is_some_and(|&(at, _)| now.saturating_duration_since(at) > Self::WITHIN)
        {
            self.left.pop_front();
        }
        let most = self.left.iter().map(|&(_, m)| m).max().unwrap_or(left);
        let fell = u64::try_from(i128::from(most) - i128::from(left)).unwrap_or(0);
        match self.fell.back_mut() {
            Some((at, most)) if now.saturating_duration_since(*at) < Self::APART => {
                *most = (*most).max(fell);
            }
            _ => self.fell.push_back((now, fell)),
        }
        while self
            .fell
            .front()
            .is_some_and(|&(at, _)| now.saturating_duration_since(at) > Self::KEPT)
        {
            self.fell.pop_front();
        }
        self.margin()
    }

    fn margin(&self) -> u64 {
        let enough = self
            .fell
            .front()
            .zip(self.fell.back())
            .is_some_and(|(first, last)| last.0.saturating_duration_since(first.0) >= Self::WARM);
        if !enough {
            return Self::MOST;
        }
        self.fell
            .iter()
            .map(|&(_, fell)| fell)
            .max()
            .unwrap_or(Self::MOST)
            .clamp(Self::LEAST, Self::MOST)
    }
}

/// Floor margin that [`Falls`] never drops below for `budget`: 6 GB cards
/// reserve `512 MiB` so they stay below what Windows grants; larger `<= 8 GiB`
/// cards floor at `384 MiB`.
#[inline]
const fn falls_least_left(budget: u64) -> u64 {
    if budget <= Falls::SIX_ROOM {
        Falls::SIX_LEAST
    } else {
        Falls::LEAST
    }
}

/// Clamps a measured [`Falls`] margin for `budget`, returning `None` when
/// `budget` is zero or exceeds `8 GiB`.
#[inline]
fn adaptive_spill_margin_for(budget: u64, measured: u64) -> Option<u64> {
    if budget == 0 || budget > Falls::SMALL_ROOM_MAX {
        return None;
    }
    Some(measured.max(falls_least_left(budget)).min(Falls::MOST))
}

#[cfg(test)]
#[inline]
fn local_spill_room_fits(budget: u64, used: u64, bytes: u64, measured_margin: u64) -> bool {
    if budget == 0 {
        return false;
    }
    let after = used.saturating_add(bytes);
    match adaptive_spill_margin_for(budget, measured_margin) {
        Some(margin) => budget.saturating_sub(after) >= margin,
        None => after <= budget,
    }
}

/// Lock-free shadow of the latest adaptive 5 s-drop spill margin (`W37-A10`).
static ADAPTIVE_SPILL_MARGIN: AtomicU64 = AtomicU64::new(Falls::MOST);
/// Lock-free one-shot reset signal raised when a VRAM heap allocation is refused.
static FALLS_RESET_DUE: AtomicBool = AtomicBool::new(false);

/// Latest adaptive 5 s-drop spill margin in bytes (`384..=768 MiB` on `<= 8 GiB`,
/// `768 MiB` during load+15 s or after eviction/refusal).
#[inline]
pub(crate) fn adaptive_spill_margin() -> u64 {
    ADAPTIVE_SPILL_MARGIN.load(Relaxed)
}

/// Resets the adaptive spill margin back to `768 MiB` (`Falls::MOST`) without
/// acquiring `LOOK`, so callers holding subsystem locks can report a refused
/// local VRAM heap allocation safely.
#[inline]
pub(crate) fn note_allocation_refused() {
    FALLS_RESET_DUE.store(true, std::sync::atomic::Ordering::Release);
    ADAPTIVE_SPILL_MARGIN.store(Falls::MOST, Relaxed);
}

/// The last look at the system: the frame and the time of it, what it
/// gave, the bytes of the streamed textures' heaps then, and copies admitted
/// against this exact sample (`63-sixseven 4c003a2`).
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Snapshot>,
    heaps: u64,
    placed: u64,
    sample_gen: u64,
    seen_budget_epoch: u64,
    non_local_spill: NonLocalSpillLatch,
    falls: Falls,
}

impl Look {
    /// Charges `bytes` against this exact DXGI sample (`63-sixseven 4c003a2`),
    /// accounting for pre-driver in-flight/committed allocations from
    /// [`admission`]. Two concurrent callers cannot double-spend the same room
    /// or race a frame reset.
    fn admit_copy(&mut self, bytes: u64, pending_card: u64, pending_pc: u64, normal_cap: u64) -> bool {
        let Some(s) = self.figures else { return true };
        if s.local.budget == 0 {
            return true;
        }
        let Some(next_placed) = self.placed.checked_add(bytes) else {
            return false;
        };
        let Some(used_before) = s
            .local
            .used
            .checked_add(self.placed)
            .and_then(|u| u.checked_add(pending_card))
        else {
            return false;
        };
        let cap = s.placement_cap_with_pending(used_before, pending_pc, normal_cap);
        if !fits_growth(s.local.used, self.placed.saturating_add(pending_card), bytes, cap) {
            return false;
        }
        self.placed = next_placed;
        true
    }
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0,
    at: None,
    figures: None,
    heaps: 0,
    placed: 0,
    sample_gen: 0,
    seen_budget_epoch: 0,
    non_local_spill: NonLocalSpillLatch::new(),
    falls: Falls::new(),
});
/// Monotonic counter incremented every time [`look`] refreshes DXGI figures (`02-larpcity #100`),
/// closing same-frame loading-screen trim blind spots in `mips::Store::trim`.
static LOOK_COUNT: AtomicU64 = AtomicU64::new(0);
/// Event-driven DXGI budget-change epoch (`NS3-7.5` `HA-PF5`): bumped whenever
/// `IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent` fires so the
/// 50 ms `HELD` snapshot invalidates immediately on alt-tab / background-app / FG events.
static BUDGET_CHANGE_EPOCH: AtomicU64 = AtomicU64::new(0);
/// Minimum interval between `BUDGET_CHANGE_EPOCH` invalidations so rapid ±3–5 MiB
/// DXGI budget-jitter bursts don't thrash the 50 ms `HELD` cache (`GH #86`).
const BUDGET_CHANGE_COOLDOWN_MS: u64 = 250;
/// Total DXGI budget-change notification events observed (Stage-0 raw telemetry).
static BUDGET_CHANGE_EVENTS: AtomicU64 = AtomicU64::new(0);
/// Monotonic `now_ms()` of the last debounced `BUDGET_CHANGE_EPOCH` bump (`0` = never).
static BUDGET_CHANGE_LAST_MS: AtomicU64 = AtomicU64::new(0);
/// Total rising edges of the `< 10 GiB` discrete `NonLocal` spill latch (Stage-0 telemetry).
static NON_LOCAL_SPILL_LATCHES: AtomicU64 = AtomicU64::new(0);

#[inline]
fn budget_change_epoch() -> u64 {
    BUDGET_CHANGE_EPOCH.load(Relaxed)
}

#[inline]
fn budget_change_should_invalidate(last_ms: u64, now_ms: u64, min_gap_ms: u64) -> bool {
    last_ms == 0 || now_ms.saturating_sub(last_ms) >= min_gap_ms
}

fn record_budget_change_event_at(now_ms: u64) -> (u64, bool) {
    let n = BUDGET_CHANGE_EVENTS.fetch_add(1, Relaxed) + 1;
    let mut prev = BUDGET_CHANGE_LAST_MS.load(Relaxed);
    loop {
        if !budget_change_should_invalidate(prev, now_ms, BUDGET_CHANGE_COOLDOWN_MS) {
            return (n, false);
        }
        match BUDGET_CHANGE_LAST_MS.compare_exchange_weak(
            prev,
            now_ms.max(1),
            Relaxed,
            Relaxed,
        ) {
            Ok(_) => {
                BUDGET_CHANGE_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
                return (n, true);
            }
            Err(actual) => prev = actual,
        }
    }
}

#[cfg(windows)]
mod budget_watch {
    use super::record_budget_change_event_at;
    use std::thread::JoinHandle;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Dxgi::IDXGIAdapter3;
    use windows::Win32::System::Threading::{CreateEventW, INFINITE, SetEvent, WaitForMultipleObjects};

    struct OwnedEvent(HANDLE);
    // SAFETY: Win32 event handles are thread-safe kernel objects.
    unsafe impl Send for OwnedEvent {}
    // SAFETY: as above.
    unsafe impl Sync for OwnedEvent {}

    impl Drop for OwnedEvent {
        fn drop(&mut self) {
            if !self.0.is_invalid() {
                // SAFETY: handle uniquely owned by `OwnedEvent`.
                let _ = unsafe { CloseHandle(self.0) };
            }
        }
    }

    struct SendAdapter(IDXGIAdapter3);
    // SAFETY: DXGI adapter interfaces are free-threaded COM objects.
    unsafe impl Send for SendAdapter {}
    // SAFETY: as above.
    unsafe impl Sync for SendAdapter {}

    pub(super) struct BudgetChangeWatch {
        adapter: SendAdapter,
        cookie: u32,
        _event: OwnedEvent,
        stop: OwnedEvent,
        worker: Option<JoinHandle<()>>,
    }

    impl BudgetChangeWatch {
        pub(super) fn register(adapter: &IDXGIAdapter3) -> Option<Self> {
            // SAFETY: creates anonymous auto-reset DXGI event and manual-reset stop event.
            let event = OwnedEvent(unsafe { CreateEventW(None, false, false, None) }.ok()?);
            let stop = OwnedEvent(unsafe { CreateEventW(None, true, false, None) }.ok()?);
            // SAFETY: `event.0` stays valid until `UnregisterVideoMemoryBudgetChangeNotification` in `Drop`.
            let cookie = match unsafe { adapter.RegisterVideoMemoryBudgetChangeNotificationEvent(event.0) } {
                Ok(c) => c,
                Err(e) => {
                    tracing::debug!(error = %e, "card memory: RegisterVideoMemoryBudgetChangeNotificationEvent unavailable");
                    return None;
                }
            };
            let wait_event = event.0.0 as usize;
            let wait_stop = stop.0.0 as usize;
            let worker = match std::thread::Builder::new()
                .name("larp-vram-budget".into())
                .spawn(move || {
                    // Put `stop` at index 0 so shutdown always preempts DXGI event floods.
                    let handles = [HANDLE(wait_stop as *mut _), HANDLE(wait_event as *mut _)];
                    loop {
                        // SAFETY: both handles remain alive until this thread exits and joins in `Drop`.
                        let res = unsafe { WaitForMultipleObjects(&handles, false, INFINITE) };
                        if res.0 == WAIT_OBJECT_0.0 + 1 {
                            let (events, invalidated) = record_budget_change_event_at(crate::host::now_ms());
                            if invalidated {
                                tracing::debug!(events, "card memory: DXGI budget change event invalidated HELD cache");
                            } else {
                                tracing::trace!(events, "card memory: DXGI budget change event debounced (<250 ms)");
                            }
                        } else {
                            break;
                        }
                    }
                }) {
                Ok(t) => t,
                Err(e) => {
                    // SAFETY: unregister cookie before closing `event` when thread spawn fails.
                    unsafe { adapter.UnregisterVideoMemoryBudgetChangeNotification(cookie) };
                    tracing::debug!(error = %e, "card memory: could not spawn larp-vram-budget thread");
                    return None;
                }
            };
            tracing::info!(
                "card memory: registered DXGI video memory budget change event (HA-PF5)"
            );
            Some(Self {
                adapter: SendAdapter(adapter.clone()),
                cookie,
                _event: event,
                stop,
                worker: Some(worker),
            })
        }
    }

    impl Drop for BudgetChangeWatch {
        fn drop(&mut self) {
            // Stop waiter thread before unregistering cookie and closing event handles.
            // SAFETY: `self.stop.0` is a live manual-reset event owned by `self`.
            let _ = unsafe { SetEvent(self.stop.0) };
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            // SAFETY: `self.cookie` was registered on `self.adapter.0` and not yet unregistered.
            unsafe { self.adapter.0.UnregisterVideoMemoryBudgetChangeNotification(self.cookie) };
        }
    }

    static WATCH: std::sync::Mutex<Option<BudgetChangeWatch>> = std::sync::Mutex::new(None);

    fn shutdown() {
        let watch = WATCH.try_lock().ok().and_then(|mut g| g.take());
        drop(watch);
    }

    pub(super) fn ensure_registered(adapter: &IDXGIAdapter3) {
        static INIT: std::sync::Once = std::sync::Once::new();
        INIT.call_once(|| {
            let Some(watch) = BudgetChangeWatch::register(adapter) else {
                return;
            };
            *WATCH
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(watch);
            unsafe extern "C" {
                fn atexit(func: extern "C" fn()) -> std::ffi::c_int;
            }
            extern "C" fn shutdown_budget_watch_at_exit() {
                shutdown();
            }
            // SAFETY: idempotent process-exit cleanup stopping `larp-vram-budget`,
            // calling `UnregisterVideoMemoryBudgetChangeNotification`, and closing handles.
            unsafe {
                let _ = atexit(shutdown_budget_watch_at_exit);
            }
        });
    }
}

/// Single-flight claim so DXGI `QueryVideoMemoryInfo` and `texheap` scans run
/// outside `LOOK`, preventing a slow driver query from blocking concurrent
/// `look_full()` / `may_place()` callers (34.9 ms observed on GTX 970M).
static LOOK_QUERY_IN_FLIGHT: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

struct LookQueryGuard<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for LookQueryGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Returns `true` and sets `in_flight` iff `l` is stale for `(frame, budget_epoch)` and no
/// other thread currently owns the out-of-lock DXGI refresh.
fn try_begin_look_refresh(
    l: &Look,
    frame: u64,
    now: Instant,
    budget_epoch: u64,
    in_flight: &std::sync::atomic::AtomicBool,
) -> bool {
    if l.at.is_some_and(|at| {
        l.frame == frame
            && l.seen_budget_epoch == budget_epoch
            && now.saturating_duration_since(at) < HELD
    }) {
        return false;
    }
    in_flight
        .compare_exchange(
            false,
            true,
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
        )
        .is_ok()
}

#[inline]
pub(crate) fn look_count() -> u64 {
    LOOK_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// The card's room under the target at the last look packed with the look count
/// in one `AtomicU64` (`02-larpcity #2203`): high 32 bits = look count, low 32
/// bits = room in 64 KiB units (`NO_FIGURES` when unknown).
static ROOM_LOOK: AtomicU64 = AtomicU64::new(NO_FIGURES as u64);
const ROOM_UNIT: u64 = 64 << 10;
const NO_FIGURES: u32 = u32::MAX;

fn publish_room(word: &AtomicU64, room: Option<u64>) {
    let units = room.map_or(NO_FIGURES, |r| (r / ROOM_UNIT).min(u64::from(NO_FIGURES - 1)) as u32);
    let _ = word.fetch_update(std::sync::atomic::Ordering::Release, Relaxed, |w| {
        Some(((w >> 32).wrapping_add(1) & 0xFFFF_FFFF) << 32 | u64::from(units))
    });
}

fn read_room(word: &AtomicU64) -> (u64, Option<u64>) {
    let w = word.load(std::sync::atomic::Ordering::Acquire);
    let units = w as u32;
    (w >> 32, (units != NO_FIGURES).then(|| u64::from(units) * ROOM_UNIT))
}

/// Computes `ROOM_LOOK` headroom subtracting resident idle `empty_spare_bytes`
/// net of pre-driver pending admitted card allocations so budget checks never
/// double-count idle spare texture heaps.
#[inline]
fn room_look_bytes(local: Figures, empty_spare: u64, pending_card: u64) -> Option<u64> {
    if local.budget == 0 {
        return None;
    }
    let spare_credit = empty_spare.saturating_sub(pending_card);
    Some(local.target().saturating_sub(local.used.saturating_sub(spare_credit)))
}

/// Split local vs discrete-shared `>75%` pressure detector with calm hysteresis
/// (`<70%` for 12 consecutive samples before clearing the latched pressure flag).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct LocalSharedPressure {
    local_over_75: bool,
    shared_over_75: bool,
    calm_streak: u32,
}

const PRESSURE_75_CALM_STREAK: u32 = 12;

impl LocalSharedPressure {
    fn observe(&mut self, snap: Snapshot) -> (bool, bool) {
        let local_hi = snap.local.budget != 0
            && u128::from(snap.local.used) * 100 > u128::from(snap.local.budget) * 75;
        let local_calm = snap.local.budget == 0
            || u128::from(snap.local.used) * 100 < u128::from(snap.local.budget) * 70;
        let shared_hi = snap.discrete
            && snap.non_local_budget != 0
            && u128::from(snap.non_local_used) * 100 > u128::from(snap.non_local_budget) * 75;
        let shared_calm = !snap.discrete
            || snap.non_local_budget == 0
            || u128::from(snap.non_local_used) * 100 < u128::from(snap.non_local_budget) * 70;
        if local_hi || shared_hi {
            self.local_over_75 |= local_hi;
            self.shared_over_75 |= shared_hi;
            self.calm_streak = 0;
        } else if local_calm && shared_calm && (self.local_over_75 || self.shared_over_75) {
            self.calm_streak = self.calm_streak.saturating_add(1);
            if self.calm_streak >= PRESSURE_75_CALM_STREAK {
                self.local_over_75 = false;
                self.shared_over_75 = false;
                self.calm_streak = 0;
            }
        } else if !(local_calm && shared_calm) {
            self.calm_streak = 0;
        }
        (self.local_over_75, self.shared_over_75)
    }
}

fn process_focused_cached(now_ms: u64) -> bool {
    static AT_MS: AtomicU64 = AtomicU64::new(0);
    static FOCUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    let prev = AT_MS.load(Relaxed);
    if now_ms.saturating_sub(prev) >= 1_000
        && AT_MS.compare_exchange(prev, now_ms, Relaxed, Relaxed).is_ok()
    {
        // SAFETY: plain read-only query of desktop foreground window and PID.
        let mine = unsafe {
            let w = windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow();
            let mut pid = 0u32;
            windows::Win32::UI::WindowsAndMessaging::GetWindowThreadProcessId(w, Some(&mut pid));
            pid == std::process::id()
        };
        FOCUSED.store(mine, Relaxed);
    }
    FOCUSED.load(Relaxed)
}

static LOCAL_SHARED_PRESSURE: Mutex<LocalSharedPressure> = Mutex::new(LocalSharedPressure {
    local_over_75: false,
    shared_over_75: false,
    calm_streak: 0,
});

/// Lock-free last-look `(look_count, room_under_target)` for callers holding
/// title locks (`crate::pager` streaming-pause loan, `02-larpcity #2203`).
pub(crate) fn room() -> (u64, Option<u64>) {
    read_room(&ROOM_LOOK)
}

/// Lock-free shadow of the most recent [`Figures`] snapshot from [`look`],
/// updated whenever DXGI is queried so hot callers (e.g. `mips::Store::trim`
/// under `MIPS.lock()`, `texheap::make::recycle_cap`) never acquire `LOOK`
/// or issue a WDDM `QueryVideoMemoryInfo` syscall under another subsystem lock.
static LAST_BUDGET: AtomicU64 = AtomicU64::new(0);
static LAST_SYSTEM: AtomicU64 = AtomicU64::new(0);

/// Latest local VRAM budget in bytes from [`look`] (`0` before the first DXGI
/// query). Lock-free shadow for eviction flight-cap gating (`BNT-146`).
#[inline]
pub(crate) fn last_budget_bytes() -> u64 {
    LAST_BUDGET.load(Relaxed)
}
static LAST_USED: AtomicU64 = AtomicU64::new(0);
static LAST_DEDICATED: AtomicU64 = AtomicU64::new(0);
static TIER_WAIT_START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
/// Raw DXGI local-segment `CurrentUsage` and `Budget` from the most recent
/// [`look`], plus the monotonic millisecond timestamp of that look, so the
/// 30 s VRAM reserve log (`L2-king-crimson` `19edb64`, W10D-3) never issues
/// per-frame `QueryVideoMemoryInfo` calls.
static LAST_RAW_USAGE: AtomicU64 = AtomicU64::new(0);
static LAST_RAW_BUDGET: AtomicU64 = AtomicU64::new(0);
static LAST_LOOK_MS: AtomicU64 = AtomicU64::new(0);
static LAST_NON_LOCAL_USED: AtomicU64 = AtomicU64::new(0);
static LAST_NON_LOCAL_TIGHT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_NON_LOCAL_SPILL_LATCHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_VALID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

const RESERVE_LOG_INTERVAL_MS: u64 = 30_000;
const RESERVE_LOG_STALE_MS: u64 = 1_000;
static RESERVE_LOG_LAST_MS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn try_claim_reserve_log(last_ms: &AtomicU64, now_ms: u64) -> bool {
    let prev = last_ms.load(Relaxed);
    now_ms.saturating_sub(prev) >= RESERVE_LOG_INTERVAL_MS
        && last_ms
            .compare_exchange(prev, now_ms, Relaxed, Relaxed)
            .is_ok()
}

#[inline]
fn reserve_untracked_bytes(driver_usage: u64, tracked_card: u64) -> u64 {
    driver_usage.saturating_sub(tracked_card)
}

fn log_driver_reserve(driver_usage: u64, driver_budget: u64) {
    let tracked = crate::hostmem::now().total(crate::hostmem::Place::Card);
    let untracked = reserve_untracked_bytes(driver_usage, tracked);
    let adapter_bytes = crate::host::host().map_or(0, |h| h.adapter_memory());
    let kept_mips_mb = crate::mips::kept_bytes() >> 20;
    let auto_drop = PRESSURE_LEVEL.load(Relaxed);
    tracing::info!(
        driver_usage_mib = driver_usage >> 20,
        driver_budget_mib = driver_budget >> 20,
        tracked_mib = tracked >> 20,
        untracked_mib = untracked >> 20,
        adapter_mib = adapter_bytes >> 20,
        kept_mips_mb,
        auto_drop,
        "card memory: driver usage {} MiB of budget {} MiB (adapter {} MiB); tracked {} MiB (untracked/reserve {} MiB, kept mips {} MiB, auto_drop {})",
        driver_usage >> 20,
        driver_budget >> 20,
        adapter_bytes >> 20,
        tracked >> 20,
        untracked >> 20,
        kept_mips_mb,
        auto_drop,
    );
}

fn maybe_log_driver_reserve(driver_usage: u64, driver_budget: u64, now_ms: u64) {
    if driver_budget == 0
        || !tracing::enabled!(tracing::Level::INFO)
        || !try_claim_reserve_log(&RESERVE_LOG_LAST_MS, now_ms)
    {
        return;
    }
    log_driver_reserve(driver_usage, driver_budget);
}

/// Most recent cached card memory figures, lock-free and syscall-free.
/// Returns `None` before the first [`figures`] query succeeds.
pub(crate) fn cached_figures() -> Option<Figures> {
    if !LAST_VALID.load(std::sync::atomic::Ordering::Acquire) {
        return None;
    }
    Some(Figures {
        budget: LAST_BUDGET.load(Relaxed),
        system: LAST_SYSTEM.load(Relaxed),
        used: LAST_USED.load(Relaxed),
    })
}

/// True when the latest DXGI sample showed discrete non-local shared memory >= 95% full (`#6911`).
#[inline]
pub(crate) fn non_local_tight() -> bool {
    LAST_NON_LOCAL_TIGHT.load(Relaxed)
}

/// Mip-drop bias asserted by the `< 10 GiB` discrete `NonLocal` spill latch (`PEG-12b`):
/// returns `1` once `non_local_used >= 1,152 MiB` until it drops to `<= 864 MiB`, else `0`.
#[inline]
pub(crate) fn non_local_spill_mip_bias() -> u32 {
    u32::from(LAST_NON_LOCAL_SPILL_LATCHED.load(Relaxed))
}

/// Lock-free, syscall-free VRAM + system RAM snapshot for fatal GPU error /
/// `DEVICE_REMOVED` logs (`W15E-2`, `37-legend 0e99b3d5`, GPL-3.0-or-later).
pub(crate) fn fatal_snapshot_line() -> String {
    let mb = |b: u64| b >> 20;
    let vram = match cached_figures() {
        Some(f) => format!(
            "vram_used={}MiB vram_budget={}MiB vram_target={}MiB vram_sys={}MiB",
            mb(f.used),
            mb(f.budget),
            mb(f.target()),
            mb(f.system)
        ),
        None => "vram=unavailable".to_owned(),
    };
    let avail = crate::host::available_physical_ram().map_or_else(|| "?".to_owned(), |b| format!("{}MiB", mb(b)));
    let total = crate::host::total_physical_ram().map_or_else(|| "?".to_owned(), |b| format!("{}MiB", mb(b)));
    format!(
        "{vram} non_local_tight={} non_local_spill_bias={} spill_margin_mib={} outside_mib={} moved_off_mib={} moved_off_trim_mib={} budget_events={} ram_avail={avail} ram_total={total}",
        non_local_tight(),
        non_local_spill_mip_bias(),
        adaptive_spill_margin() >> 20,
        shared_outside_bytes() >> 20,
        crate::movedoff::moved_bytes() >> 20,
        crate::movedoff::extra_free_bytes() >> 20,
        BUDGET_CHANGE_EVENTS.load(Relaxed)
    )
}

/// Current VRAM usage as a percentage of [`Figures::target`] (`0..=u32::MAX`),
/// lock-free via [`cached_figures`] so callers (e.g. `texheap` adaptive spare
/// sizing) never issue a DXGI syscall under a subsystem mutex.
pub(crate) fn used_target_percent() -> Option<u32> {
    let f = cached_figures()?;
    let target = f.target();
    if target == 0 {
        return Some(100);
    }
    Some(((f.used.saturating_mul(100)) / target).min(u64::from(u32::MAX)) as u32)
}

/// Raw DXGI and `texheap` sample gathered strictly outside `LOOK`.
struct LookSample<'a> {
    sample_guard: admission::SampleGuard<'a>,
    figures: Option<Snapshot>,
    raw_local: Option<(u64, u64)>,
    dedicated: u64,
    budget_epoch: u64,
    heaps: u64,
    empty_spare: u64,
}

/// Post-refresh side effects from [`commit_look_sample`], returned so they run
/// strictly **after** `LOOK` is dropped.
struct LookRefresh {
    snap: Option<Snapshot>,
    raw_local: Option<(u64, u64)>,
    spill_edge: Option<(bool, u64, u64, u64, u64)>,
    now_ms: u64,
}

/// Resolves a zero DXGI local budget (`WL-A5`, `26-mandy` `75174021a`): on a
/// discrete GPU (`uma == Some(false)`), falls back to the adapter's dedicated
/// physical memory so every byte in use is not falsely treated as over budget.
/// Integrated GPUs / unknown adapters keep `0` (BIOS-reserved carve-out is
/// far below real working-set size).
#[inline]
fn effective_own_budget(own_budget: u64, adapter_mem: u64, uma: Option<bool>) -> u64 {
    if own_budget == 0 && uma == Some(false) {
        adapter_mem
    } else {
        own_budget
    }
}

/// How long a sustained foreground VRAM budget holds later WDDM-inflated rises down (`S-10`).
const BUDGET_HOLD_DURATION: Duration = Duration::from_secs(30 * 60);
/// A dip shorter than this (e.g. an Alt-Tab or transient desktop spike) is not held.
const BUDGET_SLOT: Duration = Duration::from_secs(20);
/// Floor (% of dedicated VRAM) below which a transient external dip (e.g. a brief
/// desktop app drop `6,950 -> 3,469 MiB`) is NOT latched into `BudgetHold::lows`
/// for 30 minutes; the live `system` value still applies immediately while reported.
const BUDGET_HOLD_FLOOR_PCT: u64 = 60;
/// Matches `crate::texheap::is_ultra_low_vram_budget()` (`4,608 MiB`) so non-ultra-low
/// cards never latch down into the ultra-low-VRAM tier from a transient dip.
const BUDGET_HOLD_ULTRA_LOW_CEILING: u64 = 4_608 << 20;

#[inline]
const fn budget_hold_floor(dedicated: u64) -> u64 {
    if dedicated == 0 {
        return 0;
    }
    let pct_floor = ((dedicated as u128) * (BUDGET_HOLD_FLOOR_PCT as u128) / 100) as u64;
    if dedicated > BUDGET_HOLD_ULTRA_LOW_CEILING && pct_floor <= BUDGET_HOLD_ULTRA_LOW_CEILING {
        BUDGET_HOLD_ULTRA_LOW_CEILING + 1
    } else {
        pct_floor
    }
}

/// WDDM inflates `DXGI::Budget` as a process allocates more VRAM, creating a
/// feedback spiral (`12.0 -> 13.8 GB` on 16 GB cards -> PCIe thrash cliff).
/// Tracks the lowest sustained focused foreground budget per [`BUDGET_SLOT`] over
/// [`BUDGET_HOLD_DURATION`] (monotone deque; front is lowest, expires automatically).
struct BudgetHold {
    /// End of the active slot, and the highest budget seen in it.
    slot: Option<(Instant, u64)>,
    /// Sustained lows: `(recorded_at, budget_bytes)`, increasing in both fields.
    lows: std::collections::VecDeque<(Instant, u64)>,
}

impl BudgetHold {
    const fn new() -> Self {
        Self { slot: None, lows: std::collections::VecDeque::new() }
    }

    fn step(&mut self, system: u64, dedicated: u64, front: bool, now: Instant, hold: Duration) -> u64 {
        if !front || system == 0 {
            self.slot = None;
        } else {
            let floor = budget_hold_floor(dedicated);
            match &mut self.slot {
                Some((end, most)) if now < *end => *most = system.max(*most),
                slot => {
                    if let Some((_, most)) = slot.replace((now + BUDGET_SLOT, system))
                        && most >= floor
                    {
                        while self.lows.back().is_some_and(|&(_, low)| low >= most) {
                            self.lows.pop_back();
                        }
                        self.lows.push_back((now, most));
                    }
                }
            }
        }
        while self.lows.front().is_some_and(|&(at, _)| now.saturating_duration_since(at) >= hold) {
            self.lows.pop_front();
        }
        self.lows.front().map_or(system, |&(_, low)| low.min(system))
    }
}

/// Maximum time to wait for a transiently halved boot DXGI budget to recover
/// before latching `OnceLock` VRAM tiers (`BNT-124`).
const TIER_BUDGET_READY_TIMEOUT: Duration = Duration::from_secs(15);

#[inline]
fn tier_budget_ready_for(system: u64, dedicated: u64, elapsed: Duration) -> bool {
    if system == 0 {
        return false;
    }
    // Genuine <= 4.5 GiB GPUs (e.g. GTX 970M 3072 MiB) and unknown dedicated
    // sizes latch immediately so `ultra_low_vram` stays intact.
    if dedicated == 0 || dedicated <= BUDGET_HOLD_ULTRA_LOW_CEILING {
        return true;
    }
    system >= budget_hold_floor(dedicated) || elapsed >= TIER_BUDGET_READY_TIMEOUT
}

/// Whether the live DXGI system budget is reliable enough to latch `OnceLock`
/// VRAM tiers (`BNT-124`). Leaves live `Figures.budget` unmasked for pressure.
pub(crate) fn tier_budget_ready() -> bool {
    if !LAST_VALID.load(std::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let system = LAST_SYSTEM.load(Relaxed);
    if system == 0 {
        return false;
    }
    let dedicated = LAST_DEDICATED.load(Relaxed);
    let start = *TIER_WAIT_START.get_or_init(Instant::now);
    tier_budget_ready_for(system, dedicated, start.elapsed())
}

fn calm_budget(system: u64, dedicated: u64, front: bool) -> u64 {
    static STATE: Mutex<BudgetHold> = Mutex::new(BudgetHold::new());
    STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .step(system, dedicated, front, Instant::now(), BUDGET_HOLD_DURATION)
}

/// Queries DXGI `video_memory()` and `texheap` totals strictly outside `LOOK`.
fn query_look_sample() -> LookSample<'static> {
    let asked = ASKED.load(Relaxed);
    let pascal = crate::hostcaps::pretend_pascal().then_some(crate::hostcaps::PASCAL_BUDGET_MB << 20);
    let cap = match (asked, pascal) {
        (0, p) => p,
        (a, None) => Some(a),
        (a, Some(p)) => Some(a.min(p)),
    };
    let mut raw_local: Option<(u64, u64)> = None;
    let mut dedicated = 0u64;
    let mut budget_epoch = budget_change_epoch();
    let sample_guard = admission::begin_sample();
    let figures = crate::host::host().and_then(|h| {
        #[cfg(windows)]
        if let Some(adapter) = h.adapter() {
            budget_watch::ensure_registered(adapter);
            // Re-read after first-time registration so an immediate DXGI
            // registration signal does not make this fresh sample look stale.
            budget_epoch = budget_change_epoch();
        }
        static ADAPTER_DEDICATED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        dedicated = *ADAPTER_DEDICATED.get_or_init(|| h.adapter_memory());
        let [dxgi_budget, own_used, shared_budget, shared_used] = h.video_memory()?;
        let uma_cls = h.uma_classification();
        let own_budget = if dxgi_budget == 0 {
            let fallback = effective_own_budget(0, dedicated, uma_cls);
            static ZERO_BUDGET_SAID: std::sync::Once = std::sync::Once::new();
            ZERO_BUDGET_SAID.call_once(|| {
                if fallback > 0 {
                    tracing::info!(
                        fallback_mb = fallback >> 20,
                        "card memory: DXGI reported budget 0 on discrete card; falling back to dedicated adapter memory ({} MB)",
                        fallback >> 20
                    );
                } else {
                    tracing::info!(
                        "card memory: DXGI reported budget 0 (UMA or unknown adapter memory); leaving system budget unbounded unless --card-budget is set"
                    );
                }
            });
            fallback
        } else {
            dxgi_budget
        };
        raw_local = Some((own_used, own_budget));
        let uma = crate::host::uma_opt() || crate::host::is_uma_if_ready();
        let full_uma = uma_mode();
        let uma_cap = if uma {
            let os_total = ram_budget_bytes()
                .or_else(crate::host::total_physical_ram)
                .unwrap_or(0);
            uma_budget_cap_for(h.adapter_memory(), h.adapter_shared_memory(), os_total, full_uma)
        } else {
            0
        };
        let eff_own_used = effective_vram_used(own_used, shared_budget);
        let (system, used) = if uma && asked > 0 && !full_uma && shared_budget > 0 {
            (own_budget.saturating_add(shared_budget / 2), eff_own_used.saturating_add(shared_used))
        } else {
            uma_figures(uma, own_budget, eff_own_used, shared_budget, shared_used, uma_cap)
        };
        let held_budget = if uma {
            system
        } else {
            calm_budget(system, dedicated, process_focused_cached(spike_now_ms()))
        };
        let local = Figures {
            budget: cap.map_or(held_budget, |c| held_budget.min(c)),
            system,
            used,
        };
        Some(Snapshot::from_parts(local, shared_budget, shared_used, uma_cls))
    });
    let heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    let empty_spare = crate::texheap::empty_spare_bytes();
    LookSample {
        sample_guard,
        figures,
        raw_local,
        dedicated,
        budget_epoch,
        heaps,
        empty_spare,
    }
}

/// Commits an out-of-lock [`LookSample`] under `LOOK`, preserving `LOOK -> TRACKER`
/// lock order and retaining any concurrent `may_place` admissions above `placed_at_start`.
fn commit_look_sample(
    l: &mut Look,
    frame: u64,
    placed_at_start: u64,
    sample: LookSample<'_>,
) -> LookRefresh {
    let look_now_ms = spike_now_ms();
    let mut spill_edge = None;
    l.figures = sample.figures.map(|mut s| {
        let (latched, changed) = l.non_local_spill.observe(
            s.discrete,
            s.local.budget,
            sample.dedicated,
            s.non_local_used,
            look_now_ms,
        );
        s.non_local_spill_latched = latched;
        if changed {
            let latches = l.non_local_spill.latches;
            if latched {
                NON_LOCAL_SPILL_LATCHES.store(latches, Relaxed);
            }
            spill_edge = Some((latched, s.non_local_used, s.local.budget, sample.dedicated, latches));
        }
        s
    });
    let raw_local = sample.raw_local;
    let sample_gen = sample.sample_guard.finish(raw_local.is_some());
    if let Some((raw_used, raw_budget)) = raw_local {
        LAST_RAW_USAGE.store(raw_used, Relaxed);
        LAST_RAW_BUDGET.store(raw_budget, Relaxed);
        LAST_LOOK_MS.store(look_now_ms, Relaxed);
    }
    if sample.dedicated != 0 {
        LAST_DEDICATED.store(sample.dedicated, Relaxed);
    }
    if let Some(s) = l.figures {
        LAST_BUDGET.store(s.local.budget, Relaxed);
        LAST_SYSTEM.store(s.local.system, Relaxed);
        LAST_USED.store(s.local.used, Relaxed);
        LAST_NON_LOCAL_USED.store(s.non_local_used, Relaxed);
        LAST_NON_LOCAL_TIGHT.store(s.non_local_tight, Relaxed);
        LAST_NON_LOCAL_SPILL_LATCHED.store(s.non_local_spill_latched, Relaxed);
        LAST_VALID.store(true, std::sync::atomic::Ordering::Release);
    }
    l.heaps = sample.heaps;
    let room_under = l.figures.and_then(|s| {
        room_look_bytes(
            s.local,
            sample.empty_spare,
            admission::pending_bytes(crate::hostmem::Place::Card),
        )
    });
    publish_room(&ROOM_LOOK, room_under);
    let now = Instant::now();
    let reset_due = FALLS_RESET_DUE.swap(false, std::sync::atomic::Ordering::AcqRel);
    let evicted = reset_due
        || l.figures.is_none()
        || l.figures.is_some_and(|s| {
            s.local.budget == 0
                || s.non_local_spill_latched
                || shared_outside_bytes() >= SHARED_OUTSIDE_MIN_BYTES
        })
        || crate::movedoff::moved_bytes() > 0;
    let settled = !evicted && crate::hdr::world_drawn_for().is_some_and(|d| d >= Falls::WITHIN);
    if let Some(s) = l.figures
        && s.local.budget > 0
        && s.local.budget <= Falls::SMALL_ROOM_MAX
    {
        let left = i64::try_from(i128::from(s.local.budget) - i128::from(s.local.used))
            .unwrap_or(if s.local.budget >= s.local.used { i64::MAX } else { i64::MIN });
        let measured = l.falls.observe(now, left, settled);
        if let Some(clamped) = adaptive_spill_margin_for(s.local.budget, measured) {
            ADAPTIVE_SPILL_MARGIN.store(clamped, Relaxed);
        }
    } else {
        l.falls.reset();
        ADAPTIVE_SPILL_MARGIN.store(Falls::MOST, Relaxed);
    }
    l.placed = l.placed.saturating_sub(placed_at_start);
    l.sample_gen = sample_gen;
    l.seen_budget_epoch = sample.budget_epoch;
    PLACED_SINCE.store(l.placed, Relaxed);
    (l.frame, l.at) = (frame, Some(now));
    LOOK_COUNT.fetch_add(1, std::sync::atomic::Ordering::Release);
    add(LOOKS, 1);
    if l.figures.is_some_and(Snapshot::under_pressure) {
        add(LOOKS_OVER, 1);
    }
    LookRefresh {
        snap: l.figures,
        raw_local,
        spill_edge,
        now_ms: look_now_ms,
    }
}

/// Maximum bytes of empty D3D12MA texture heaps kept together (`1 GiB`,
/// `47-clancy-larp c3da859`).
const EMPTY_BLOCK_MOST: u64 = 1 << 30;

/// Ceiling in bytes for retained empty D3D12MA placed-texture blocks:
/// `min(room / 2, cap)` with a floor of `2 * block` while comfortably below
/// `target()` (`47-clancy-larp c3da859`), dropping immediately to `0` once
/// VRAM reaches `target()` / `over_budget()` or OS `CommitPressure::Tight | Critical`
/// so 8–12 GB GPUs never hold empty heaps into a WDDM eviction storm.
fn empty_block_ceiling(
    figures: Option<Figures>,
    kept_empty: u64,
    block: u64,
    commit: crate::commit_pressure::CommitPressure,
) -> u64 {
    if commit >= crate::commit_pressure::CommitPressure::Tight || amd_aperture_tight() {
        return 0;
    }
    let Some(f) = figures else {
        return block.saturating_mul(2);
    };
    if f.budget != 0 && f.used > f.target() {
        return 0;
    }
    if crate::texheap::is_ultra_low_vram_budget(f.budget) {
        let target = f.target();
        if target == 0 || (u128::from(f.used) * 100) >= (u128::from(target) * 75) {
            return 0;
        }
        return block;
    }
    let least = block.saturating_mul(2);
    // 8 GB-class GPUs (`< 9 GiB` DXGI budget, `NS3-2.3` / `5060ti-lead` finding):
    // cap idle empty texture heaps at `64 MiB` and drop to `0` once VRAM passes
    // `85%` of `target()` so `texheap` never eats back headroom freed by `h4`/`t8`.
    if f.budget != 0 && f.budget < (9u64 << 30) {
        let target = f.target();
        if target == 0 || (u128::from(f.used) * 100) >= (u128::from(target) * 85) {
            return 0;
        }
        let cap = (64u64 << 20).max(least);
        let room = target.saturating_sub(f.used.saturating_sub(kept_empty));
        return (room / 2).clamp(least, cap);
    }
    let cap = if f.budget != 0 && f.budget <= (12u64 << 30) {
        (256u64 << 20).max(least)
    } else {
        EMPTY_BLOCK_MOST.max(least)
    };
    let room = f.target().saturating_sub(f.used.saturating_sub(kept_empty));
    (room / 2).clamp(least, cap)
}

thread_local! {
    static IN_FINISH_LOOK_REFRESH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct FinishLookRefreshGuard;

impl FinishLookRefreshGuard {
    #[inline]
    fn try_enter() -> Option<Self> {
        IN_FINISH_LOOK_REFRESH.with(|active| {
            if active.replace(true) {
                None
            } else {
                Some(Self)
            }
        })
    }
}

impl Drop for FinishLookRefreshGuard {
    fn drop(&mut self) {
        IN_FINISH_LOOK_REFRESH.with(|active| active.set(false));
    }
}

fn finish_look_refresh(refresh: LookRefresh) {
    let Some(_reentrancy_guard) = FinishLookRefreshGuard::try_enter() else {
        return;
    };
    if let Some((latched, non_local_used, local_budget, dedicated, latches)) = refresh.spill_edge {
        tracing::info!(
            latched,
            non_local_used_mib = non_local_used >> 20,
            local_budget_mib = local_budget >> 20,
            dedicated_mib = dedicated >> 20,
            latches,
            mip_bias = u32::from(latched),
            "card memory: <10 GiB discrete NonLocal spill latch {}",
            if latched { "ON (+1 mip drop bias)" } else { "OFF" }
        );
    }
    if let Some((raw_used, raw_budget)) = refresh.raw_local {
        maybe_log_driver_reserve(raw_used, raw_budget, refresh.now_ms);
    }
    if crate::texheap::keep_empty_on() {
        let ceiling = empty_block_ceiling(
            refresh.snap.map(|s| s.local),
            crate::texheap::empty_bytes(),
            crate::texheap::block_size(),
            crate::commit_pressure::current(),
        );
        crate::texheap::keep_empty(ceiling);
    }
    if let Some(s) = refresh.snap {
        if s.discrete {
            ensure_shared_outside_watch_started();
        }
        let f = s.local;
        if f.budget != 0 {
            note_spike(f);
            check_wddm_spill_guard(f);
            // Rate-limit physical-RAM rising-edge DXCache wake checks to 1 Hz.
            const DC_PRESSURE_INTERVAL_MS: u64 = 1000;
            static LAST_DC_PRESSURE_MS: AtomicU64 = AtomicU64::new(0);
            let prev = LAST_DC_PRESSURE_MS.load(Relaxed);
            if refresh.now_ms.saturating_sub(prev) >= DC_PRESSURE_INTERVAL_MS
                && LAST_DC_PRESSURE_MS
                    .compare_exchange(prev, refresh.now_ms, Relaxed, Relaxed)
                    .is_ok()
            {
                let _ = crate::drivercache::physical_pressure_rose();
            }
            if s.under_pressure() {
                let _ = crate::texheap::maybe_recover_evicted_vram();
                let excess = f.used.saturating_sub(f.target()).max(if s.spill_pressure() { 64 << 20 } else { 0 });
                if excess > 0 {
                    crate::texheap::request_trim(excess);
                }
            } else {
                crate::texheap::maybe_trim_to_adaptive();
                let block = crate::texheap::block_size();
                let margin = crate::texheap::refill_headroom_margin(block);
                if f.used.saturating_add(block).saturating_add(margin) <= f.target() {
                    crate::texheap::notify_headroom();
                }
            }
            let (local_75, shared_75) = LOCAL_SHARED_PRESSURE
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .observe(s);
            let focused = process_focused_cached(refresh.now_ms);
            let tick_ms = crate::host::now_ms();
            let pressure_75 = local_75 || shared_75;
            crate::texheap::note_focus_and_pressure_tick(tick_ms, focused, pressure_75);
            crate::heaps::note_focus_and_pressure_tick(tick_ms, focused, pressure_75);
            crate::pager::note_focus_and_quiet_tick(tick_ms, focused);
            trim::tick(s);
        }
    }
}

/// The figures of this frame, the streamed textures' heaps' bytes at the look
/// that gave them, and copies placed since that sample; the system is asked at
/// the first call of a frame (and after [`HELD`] where none begins). Concurrent
/// callers during an in-flight DXGI query read the last committed snapshot
/// without blocking on `QueryVideoMemoryInfo`. `None`: the system reports none.
fn look_full() -> (Option<Snapshot>, u64, u64) {
    let frame = crate::frame::current();
    let now = Instant::now();
    let budget_epoch = budget_change_epoch();
    let placed_at_start = {
        let l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !try_begin_look_refresh(&l, frame, now, budget_epoch, &LOOK_QUERY_IN_FLIGHT) {
            return (l.figures, l.heaps, l.placed);
        }
        l.placed
    };
    let guard = LookQueryGuard(&LOOK_QUERY_IN_FLIGHT);
    let sample = query_look_sample();
    let (out, refresh) = {
        let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let refresh = commit_look_sample(&mut l, frame, placed_at_start, sample);
        ((l.figures, l.heaps, l.placed), refresh)
    };
    drop(guard);
    finish_look_refresh(refresh);
    out
}

fn look() -> (Option<Snapshot>, u64) {
    let (snap, heaps, _) = look_full();
    (snap, heaps)
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().0.map(|s| s.local)
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four (`0..=3`),
/// and `band.saturating_sub(3)` keeps the coarsest band `0` (opt-in `3` is for
/// 3–4 GB VRAM survival presets; default stays `0` / `"full"`).
const MOST_TEXTURE_DROP: u32 = 3;
/// Cap for automatic `LARP_THIN_FAR` pressure thinning (preserves finer near bands).
const MOST_AUTO_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// Opt-in pressure-adaptive far-texture thinning (`LARP_THIN_FAR=1`,
/// `03-gimzzy` `70206f3`, GPL-3.0). Default OFF.
fn thin_far() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("LARP_THIN_FAR").ok().as_deref().map(str::trim),
            Some("1" | "on" | "ON" | "true" | "TRUE" | "yes" | "YES")
        )
    })
}

const MOST_PRESSURE: u32 = 4;
const CARD_OVER_MOST: u32 = 2;
const RAISE_FRAMES: u32 = 8;
const LOWER_EMERGENCY_FRAMES: u32 = 120;
/// `7.5 s` in sixtieths of a second ([`Pace`]; previously raw frames, which took
/// `18 s` at `25 FPS` and `12 min` at `bounces = 4`).
const LOWER_FRAMES: u32 = 450;
/// `32.5 s` in sixtieths of a second ([`Pace`]).
const BOUNCE_FRAMES: u32 = 1950;
const MOST_BOUNCES: u32 = 4;

/// Maximum sixtieths of a second one frame can credit toward calm recovery: a
/// longer frame (load/stall/pause) is not calm (`02-larpcity #1653`, `A-08`).
const PACE_MOST: u64 = 6;

#[derive(Clone, Copy, Debug, Default)]
struct Pace {
    last_us: Option<u64>,
    /// Uncredited remainder in 60ths of a microsecond.
    rest: u64,
}

impl Pace {
    const NEW: Self = Self { last_us: None, rest: 0 };

    fn frame(&mut self, now_us: u64) -> u32 {
        let passed = self.last_us.replace(now_us).map_or(0, |last| now_us.saturating_sub(last));
        let units = passed.saturating_mul(60).saturating_add(self.rest);
        let sixtieths = units / 1_000_000;
        // Keep fractional carry on sub-1/60s (120/240 FPS) and normal frames;
        // drop carry only when clamping a stall/load frame.
        if sixtieths > PACE_MOST {
            self.rest = 0;
            PACE_MOST as u32
        } else {
            self.rest = units % 1_000_000;
            sixtieths as u32
        }
    }
}

fn pace_clock_us() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

static PRESSURE_LEVEL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[derive(Clone, Copy, Debug)]
struct PressureSampleInput {
    refused: u64,
    /// Whether the elastic budget would have grown for these refusals if the
    /// PC itself were not short of memory: the card has room, so near textures
    /// stay whole (`01-vodka 002f402b`).
    ram_held: bool,
    /// Whether the PC is short of memory (`heaps::low_ram`), blocking near-mip
    /// recovery/drop churn while finer mips would take PC memory (`cd44b4d4`).
    low_ram: bool,
    card_over: bool,
    card_over_budget: bool,
    protect_near: bool,
}

struct Pressure {
    level: u32,
    hot: u32,
    calm: u32,
    last_frame: u64,
    last_lower_frame: u64,
    since_lower: u32,
    bounces: u32,
    pace: Pace,
}

impl Pressure {
    const fn new() -> Self {
        Self {
            level: 0,
            hot: 0,
            calm: 0,
            last_frame: 0,
            last_lower_frame: 0,
            since_lower: u32::MAX,
            bounces: 0,
            pace: Pace::NEW,
        }
    }

    #[cfg(test)]
    fn step(&mut self, s: PressureSampleInput, frame: u64) -> Option<(u32, bool)> {
        let elapsed = if self.last_frame == 0 {
            1u32
        } else {
            frame.saturating_sub(self.last_frame).clamp(1, 16) as u32
        };
        self.step_paced(s, frame, elapsed)
    }

    fn step_paced(&mut self, s: PressureSampleInput, frame: u64, calm: u32) -> Option<(u32, bool)> {
        let elapsed = if self.last_frame == 0 {
            1u32
        } else {
            frame.saturating_sub(self.last_frame).clamp(1, 16) as u32
        };
        self.last_frame = frame;
        if self.since_lower != u32::MAX {
            let prev = self.since_lower;
            self.since_lower = prev.saturating_add(calm);
            if prev / BOUNCE_FRAMES < self.since_lower / BOUNCE_FRAMES {
                self.bounces = self.bounces.saturating_sub(1);
            }
        }
        let card_cap = if s.card_over_budget { MOST_PRESSURE } else { CARD_OVER_MOST };
        let card_pressed = (s.card_over || s.card_over_budget) && self.level < card_cap;
        let can_thin = self.level < CARD_OVER_MOST || (!s.protect_near && !(s.ram_held && !s.card_over_budget));
        let want_raise = card_pressed || (s.refused > 0 && can_thin);
        if want_raise && self.level < MOST_PRESSURE {
            self.calm = 0;
            self.hot = self.hot.saturating_add(elapsed);
            if self.hot >= RAISE_FRAMES {
                if self.since_lower < BOUNCE_FRAMES {
                    self.bounces = (self.bounces + 1).min(MOST_BOUNCES);
                    self.since_lower = u32::MAX;
                }
                let max_target = if s.card_over_budget {
                    MOST_PRESSURE
                } else if s.ram_held {
                    CARD_OVER_MOST
                } else if s.refused > 0 && can_thin {
                    MOST_PRESSURE
                } else {
                    card_cap
                };
                self.level = (self.level + 1).min(max_target);
                self.hot = 0;
                return Some((self.level, true));
            }
            return None;
        }
        self.hot = 0;
        if self.level == 0 {
            // Expire residual bounce backoff after a full quiet interval at level 0
            // so a later unrelated spike does not pay stale backoff (`02-larpcity #708`).
            if self.bounces != 0 {
                self.calm = self.calm.saturating_add(calm);
                if self.calm >= LOWER_FRAMES {
                    self.bounces = 0;
                    self.calm = 0;
                }
            } else {
                self.calm = 0;
            }
            return None;
        }
        // Above `CARD_OVER_MOST` (emergency L3/L4): recover quickly (120 sixtieths = 2 s) once
        // card is under budget and refusals stopped or near-band protection holds (`12-funk-larp 485522a7`).
        // Do not restore finer near mips while the PC itself is short of RAM (`01-vodka cd44b4d4`).
        if self.level > CARD_OVER_MOST {
            if !s.card_over_budget && !s.low_ram && (s.refused == 0 || s.protect_near) {
                self.calm = self.calm.saturating_add(calm);
                if self.calm >= LOWER_EMERGENCY_FRAMES {
                    self.level -= 1;
                    self.calm = 0;
                    self.last_lower_frame = frame;
                    self.since_lower = 0;
                    return Some((self.level, false));
                }
            } else {
                self.calm = 0;
            }
            return None;
        }
        // Levels 1..=2 (`#6865`): drop full-pool hold — hold only while refusals or card pressure persist.
        let hold = s.refused > 0 || ((s.card_over || s.card_over_budget) && self.level <= card_cap);
        if hold {
            self.calm = 0;
            return None;
        }
        let need_calm = LOWER_FRAMES << self.bounces;
        self.calm = self.calm.saturating_add(calm);
        if self.calm >= need_calm {
            self.level -= 1;
            self.calm = 0;
            self.last_lower_frame = frame;
            self.since_lower = 0;
            return Some((self.level, false));
        }
        None
    }
}

static PRESSURE: Mutex<Pressure> = Mutex::new(Pressure::new());

/// Per-interval VRAM headroom & overrun summary (`96-vdl-fsr` `BudgetWindow`, `W15E-5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BudgetWindow {
    samples: u64,
    over_target: u64,
    at_budget: u64,
    min_headroom_mb: Option<i64>,
}

impl BudgetWindow {
    const EMPTY: Self = Self { samples: 0, over_target: 0, at_budget: 0, min_headroom_mb: None };

    fn record(&mut self, f: Figures) {
        if f.budget == 0 {
            return;
        }
        self.samples += 1;
        self.over_target += u64::from(f.used > f.target());
        self.at_budget += u64::from(f.used >= f.budget);
        // Subtract before rounding to MiB so even a 1-byte overrun stays negative.
        let room = ((i128::from(f.budget) - i128::from(f.used)) >> 20) as i64;
        self.min_headroom_mb = Some(self.min_headroom_mb.map_or(room, |min| min.min(room)));
    }

    fn take(&mut self) -> Self {
        std::mem::replace(self, Self::EMPTY)
    }
}

static BUDGET_WINDOW: Mutex<BudgetWindow> = Mutex::new(BudgetWindow::EMPTY);
static PAGING_SEEN: AtomicU64 = AtomicU64::new(0);
static URGENT_TRIM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a paging stall asked for an urgent empty card-heap trim (`idle_ms = 0`)
/// since the last sweep (`V7-A7d`, `LARP_PAGING_SHED`).
pub(crate) fn take_urgent_trim() -> bool {
    URGENT_TRIM.swap(false, Relaxed)
}

/// Whether a new paging stall sheds VRAM now: requires `LARP_PAGING_SHED` on and
/// card usage at or past target (`82-cal 4bb9eca`, `96-vdl-fsr`).
fn sheds_for_stall(new_stall: bool, on: bool, card: Option<Figures>) -> bool {
    new_stall && on && card.is_some_and(|f| f.used >= f.target())
}

/// Post-spill card heap residency repromotion (`12-funk-larp 485522a7`): once VRAM
/// crosses `f.budget` and later settles `>= 128 MiB` below budget, re-apply `Critical`.
/// Lower bound is `2 GiB` so 3 GiB discrete GPUs (e.g. GTX 970M `3,017 MiB`) are covered.
const SPILL_GUARD_MIN_DEDICATED: u64 = 2 << 30;
const SPILL_GUARD_MAX_DEDICATED: u64 = 17 << 30;
const SPILL_SUSTAINED_LOOKS: u32 = 12;
const SPILL_TRIM_COOLDOWN_LOOKS: u32 = 30;
/// Proactive tight-VRAM trim threshold (`92%` of OS budget, `12-funk-larp f5c1c35`)
/// to release idle card heap spares before WDDM starts PCIe demotion.
const SPILL_TIGHT_PCT: u64 = 92;
/// Hysteresis release threshold (`88%`): keeps cooldown held while hovering in
/// the `88%..92%` deadband, resetting cooldown decay once clearly below `88%`.
const SPILL_TIGHT_CLEAR_PCT: u64 = 88;
/// Cooldown (looks) between proactive tight-VRAM spare trims.
const SPILL_TIGHT_COOLDOWN_LOOKS: u32 = 120;

#[inline]
const fn spill_guard_eligible(dedicated: u64) -> bool {
    dedicated >= SPILL_GUARD_MIN_DEDICATED && dedicated <= SPILL_GUARD_MAX_DEDICATED
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct TightTrimGuard {
    streak: u32,
    cooldown: u32,
}

impl TightTrimGuard {
    const fn new() -> Self {
        Self { streak: 0, cooldown: 0 }
    }

    fn observe(&mut self, dedicated: u64, figures: Figures) -> bool {
        if !spill_guard_eligible(dedicated) || figures.system == 0 {
            self.streak = 0;
            return false;
        }
        let threshold = (u128::from(figures.system) * u128::from(SPILL_TIGHT_PCT) / 100) as u64;
        let clear_threshold =
            (u128::from(figures.system) * u128::from(SPILL_TIGHT_CLEAR_PCT) / 100) as u64;
        if figures.used < clear_threshold {
            self.streak = 0;
            self.cooldown = self.cooldown.saturating_sub(1);
            return false;
        }
        if figures.used < threshold {
            // Deadband `[88%, 92%)`: drop streak so wobble cannot trip, hold cooldown.
            self.streak = 0;
            return false;
        }
        self.streak = self.streak.saturating_add(1);
        if self.streak < SPILL_SUSTAINED_LOOKS {
            return false;
        }
        if self.cooldown == 0 {
            self.cooldown = SPILL_TIGHT_COOLDOWN_LOOKS;
            true
        } else {
            self.cooldown -= 1;
            false
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct WddmSpillAction {
    warn: bool,
    trim: bool,
    sustained: u32,
}

/// Sustained WDDM VRAM over-budget detector (`57-larp-more-better af6892c`).
/// Tracks consecutive over-budget `look()` samples on `7..=17 GiB` GPUs and
/// latches a deferred trim after 12 sustained looks with a 30-look cooldown.
#[derive(Default)]
struct WddmSpillGuard {
    over_streak: u32,
    cooldown: u32,
    trim_streak: u32,
    warned: bool,
}

impl WddmSpillGuard {
    const fn new() -> Self {
        Self { over_streak: 0, cooldown: 0, trim_streak: 0, warned: false }
    }

    fn observe(&mut self, dedicated: u64, figures: Figures) -> WddmSpillAction {
        if !spill_guard_eligible(dedicated) {
            self.over_streak = 0;
            self.trim_streak = 0;
            return WddmSpillAction::default();
        }
        if figures.system > 0 && figures.used > figures.system {
            self.over_streak = self.over_streak.saturating_add(1);
            if self.over_streak >= SPILL_SUSTAINED_LOOKS {
                let warn = !self.warned;
                self.warned = true;
                let trim = self.cooldown == 0;
                if trim {
                    self.cooldown = SPILL_TRIM_COOLDOWN_LOOKS;
                    self.trim_streak = self.trim_streak.saturating_add(1);
                } else {
                    self.cooldown -= 1;
                }
                return WddmSpillAction { warn, trim, sustained: self.over_streak };
            }
        } else {
            self.over_streak = 0;
            self.trim_streak = 0;
            self.cooldown = self.cooldown.saturating_sub(1);
        }
        WddmSpillAction { warn: false, trim: false, sustained: self.over_streak }
    }
}

/// Escalates VRAM-only `WddmSpillGuard` kept-mip trimming in two steps (`A-30`,
/// `134-doomsday a0bd3ad` concept): first sustained over-budget window halves
/// kept mips (`Tight`) instead of nuking `100%` + virtual shells immediately; a
/// second sustained window, `Critical` OS commit, or an active stall escalates
/// to `Critical` (`limit = 0`).
#[inline]
const fn spill_trim_mip_level(
    commit: crate::commit_pressure::CommitPressure,
    consecutive_trims: u32,
    urgent_stall: bool,
) -> crate::commit_pressure::CommitPressure {
    if urgent_stall
        || matches!(commit, crate::commit_pressure::CommitPressure::Critical)
        || consecutive_trims >= 2
    {
        crate::commit_pressure::CommitPressure::Critical
    } else {
        crate::commit_pressure::CommitPressure::Tight
    }
}

static WDDM_SPILL_GUARD: Mutex<WddmSpillGuard> = Mutex::new(WddmSpillGuard::new());
static TIGHT_TRIM_GUARD: Mutex<TightTrimGuard> = Mutex::new(TightTrimGuard::new());
static SPILL_TRIM_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPILL_TRIM_STREAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static TIGHT_TRIM_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static MOVEDOFF_TRIM_ASKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SPILL_TRIM_RUNNING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn check_wddm_spill_guard(figures: Figures) {
    let dedicated = crate::host::host_if_initialized().map_or(0, |h| h.adapter_memory());
    if !spill_guard_eligible(dedicated) {
        return;
    }
    let (action, trim_streak) = {
        let mut g = WDDM_SPILL_GUARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let a = g.observe(dedicated, figures);
        (a, g.trim_streak)
    };
    let tight_trim = !action.trim
        && TIGHT_TRIM_GUARD
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .observe(dedicated, figures);
    if action.warn {
        tracing::warn!(
            used_mb = figures.used >> 20,
            budget_mb = figures.system >> 20,
            dedicated_mb = dedicated >> 20,
            sustained_looks = action.sustained,
            "WDDM VRAM budget exceeded; consider lowering RT/GI/streaming settings"
        );
        log_vram_neighbours();
    }
    SPILL_TRIM_STREAK.store(trim_streak, Relaxed);
    if action.trim {
        SPILL_TRIM_ASKED.store(true, std::sync::atomic::Ordering::Release);
        crate::mips::request_spill_trim();
    } else if tight_trim {
        TIGHT_TRIM_ASKED.store(true, std::sync::atomic::Ordering::Release);
        crate::mips::request_spill_trim();
    }
}

/// Whether `WddmSpillGuard`, `TightTrimGuard`, or `movedoff` unshown-texture
/// trim has latched a deferred cache trim waiting to run outside the `MIPS` lock.
#[allow(dead_code)]
#[inline]
pub(crate) fn spill_trim_pending() -> bool {
    SPILL_TRIM_ASKED.load(std::sync::atomic::Ordering::Acquire)
        || TIGHT_TRIM_ASKED.load(std::sync::atomic::Ordering::Acquire)
        || MOVEDOFF_TRIM_ASKED.load(std::sync::atomic::Ordering::Acquire)
}

/// Runs [`trim_spill_caches`] if `WddmSpillGuard` latched a trim request,
/// idle card-heap spare trimming if `TightTrimGuard` (92% proactive) fired,
/// and/or `mips::trim_if_needed()` if `movedoff` requested unshown-texture headroom.
/// Must be called **outside** the `MIPS` lock.
pub(crate) fn trim_spill() {
    if !SPILL_TRIM_ASKED.load(Relaxed)
        && !TIGHT_TRIM_ASKED.load(Relaxed)
        && !MOVEDOFF_TRIM_ASKED.load(Relaxed)
    {
        return;
    }
    if SPILL_TRIM_ASKED.swap(false, std::sync::atomic::Ordering::AcqRel) {
        TIGHT_TRIM_ASKED.store(false, std::sync::atomic::Ordering::Release);
        MOVEDOFF_TRIM_ASKED.store(false, std::sync::atomic::Ordering::Release);
        let level = spill_trim_mip_level(
            crate::commit_pressure::current(),
            SPILL_TRIM_STREAK.load(Relaxed),
            false,
        );
        trim_spill_caches_with(level);
        return;
    }
    if TIGHT_TRIM_ASKED.swap(false, std::sync::atomic::Ordering::AcqRel) {
        trim_tight_spares();
    }
    if MOVEDOFF_TRIM_ASKED.swap(false, std::sync::atomic::Ordering::AcqRel) {
        // Consumes `ROOM_ASKED` from `movedoff` without forcing `Critical` kept-mip drops.
        crate::mips::trim_if_needed();
    }
}

fn trim_tight_spares() {
    crate::heaps::trim_idle(crate::host::now_ms());
    let (heaps, bytes) = crate::heaps::trim_empty_over_budget();
    if heaps > 0 {
        tracing::info!(
            heaps,
            heaps_mb = bytes >> 20,
            "card memory: proactive 92% tight-VRAM trim released idle card heaps"
        );
    }
}

/// Trims non-required GPU caches across subsystems without touching
/// `Class::Required` or `Class::TitleDemand`. Must be called **outside** the
/// `MIPS` lock (`57-larp-more-better af6892c`).
pub(crate) fn trim_spill_caches() {
    trim_spill_caches_with(crate::commit_pressure::CommitPressure::Critical);
}

fn trim_spill_caches_with(mip_level: crate::commit_pressure::CommitPressure) {
    crate::texheap::request_trim(crate::texheap::block_size().max(64 << 20));
    crate::texheap::trim_empty_for_commit_pressure();
    crate::rt::trim_pools();
    crate::mips::trim_kept(mip_level);
    crate::mips::trim_if_needed();
    crate::heaps::trim_idle(crate::host::now_ms());
    let _ = crate::heaps::trim_empty_over_budget();
    let _ = crate::heaps::trim_empty_critical_pc();
    crate::ownedslab::sweep();
}

/// Pure gate for proactive VRAM trimming before an upscaler mode change grows
/// render-target dimensions (`BNT-226`). Fires when `new_scale > prev_scale` on
/// `<10 GiB` dedicated GPUs or whenever local usage is already `>= 70%` of budget.
#[inline]
fn should_trim_for_upscaler_resize(
    prev_scale: f32,
    new_scale: f32,
    dedicated: u64,
    used: u64,
    budget: u64,
) -> bool {
    const LOW_VRAM_BYTES: u64 = 10 << 30;
    if !prev_scale.is_finite() || !new_scale.is_finite() || new_scale <= prev_scale + 1e-3 {
        return false;
    }
    (dedicated > 0 && dedicated < LOW_VRAM_BYTES)
        || (budget > 0 && used.saturating_mul(100) >= budget.saturating_mul(70))
}

/// Proactively frees reclaimable caches and idle heaps on `dlss::resetting()`
/// before the title reallocates larger render targets (prevents 8 GB WDDM VRAM
/// overflow + 15x eviction thrash when switching `upscaler_mode` to `native` /
/// `ultra quality`; `BNT-226`). Non-blocking `try` paths only (safe outside `MIPS`).
pub(crate) fn trim_for_upscaler_resize(prev_scale: f32, new_scale: f32) {
    let dedicated = crate::host::host_if_initialized().map_or(0, |h| h.adapter_memory());
    let fig = figures();
    let (used, budget) = fig.map_or((0, 0), |f| (f.used, f.budget));
    if !should_trim_for_upscaler_resize(prev_scale, new_scale, dedicated, used, budget) {
        return;
    }
    tracing::info!(
        prev_scale,
        new_scale,
        used_mb = used >> 20,
        budget_mb = budget >> 20,
        dedicated_mb = dedicated >> 20,
        "card memory: proactive VRAM trim before upscaler render-scale increase (BNT-226)"
    );
    crate::texheap::request_trim(crate::texheap::block_size().max(64 << 20));
    crate::texheap::trim_empty_for_commit_pressure();
    let _ = crate::rt::trim_pools_try();
    crate::mips::trim_kept_try(crate::commit_pressure::CommitPressure::Tight);
    crate::mips::trim_if_needed();
    crate::heaps::trim_idle(crate::host::now_ms());
    let _ = crate::heaps::trim_empty_over_budget();
    crate::ownedslab::sweep();
}

fn near_or_over_budget(system: u64, used: u64) -> bool {
    system > 0 && used > Figures { budget: system, system, used }.target()
}

/// Direct uncached DXGI check used by `stall`'s 500 ms sampler thread so a
/// hung `QueryVideoMemoryInfo` or WDDM paging storm is detected without
/// touching `LOOK` (`57-larp-more-better af6892c`).
pub(crate) fn past_target_now() -> Option<bool> {
    crate::host::host_if_initialized()?
        .video_memory_groups()
        .map(|[own, _]| near_or_over_budget(own[0], own[1]))
}

struct SpillTrimRunning;

impl Drop for SpillTrimRunning {
    fn drop(&mut self) {
        SPILL_TRIM_RUNNING.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Outcome of [`trim_spill_now`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpillTrim {
    Started,
    StillRunning,
    NoThread,
}

/// Spawns an asynchronous `larp-spill-trim` worker (at most one in flight) to
/// break WDDM paging storms without blocking the caller.
pub(crate) fn trim_spill_now() -> SpillTrim {
    if SPILL_TRIM_RUNNING.swap(true, std::sync::atomic::Ordering::AcqRel) {
        return SpillTrim::StillRunning;
    }
    let running = SpillTrimRunning;
    let spawned = std::thread::Builder::new().name("larp-spill-trim".into()).spawn(move || {
        let _running = running;
        let started = Instant::now();
        trim_spill_caches();
        tracing::info!(
            "card memory: the stalled submission's trim took {} ms",
            started.elapsed().as_millis()
        );
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "card memory: no thread for the stalled submission's trim");
        return SpillTrim::NoThread;
    }
    SpillTrim::Started
}

/// residency priority to all live card heaps so WDDM promotes them back out of system RAM.
const SPILL_CLEAR: u64 = 128 << 20;
const REPROMOTE_STRANDED_COOLDOWN_MS: u64 = 15_000;
static SPILLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LAST_STRANDED_REPROMOTE_MS: AtomicU64 = AtomicU64::new(0);

fn repromote_after_spill(f: Figures) {
    if f.budget == 0 {
        return;
    }
    if f.used > f.budget {
        SPILLED.store(true, Relaxed);
    } else if SPILLED.load(Relaxed)
        && f.used.saturating_add(SPILL_CLEAR) <= f.budget
        && SPILLED.swap(false, Relaxed)
        && let Some(host) = crate::host::host()
    {
        crate::heaps::repromote_card_heaps(&host.device);
        tracing::info!(
            used_mib = f.used >> 20,
            budget_mib = f.budget >> 20,
            "vram: settled below budget after spill; re-promoted card heaps to high residency"
        );
    } else {
        let normal_moved = crate::movedoff::moved_by_priority()[2];
        let below_85_pct = u128::from(f.used) * 100 < u128::from(f.budget) * 85;
        if normal_moved > 0 && below_85_pct {
            let now_ms = spike_now_ms();
            let prev = LAST_STRANDED_REPROMOTE_MS.load(Relaxed);
            if (prev == 0 || now_ms.saturating_sub(prev) >= REPROMOTE_STRANDED_COOLDOWN_MS)
                && LAST_STRANDED_REPROMOTE_MS
                    .compare_exchange(prev, now_ms.max(1), Relaxed, Relaxed)
                    .is_ok()
                && let Some(host) = crate::host::host()
            {
                crate::heaps::repromote_card_heaps(&host.device);
                tracing::info!(
                    used_mib = f.used >> 20,
                    budget_mib = f.budget >> 20,
                    normal_moved_mib = normal_moved.div_ceil(1 << 20),
                    "vram: re-promoted stranded normal-priority card heaps via SetResidencyPriority (BNT-124)"
                );
            }
        }
    }
}

/// Near-band protection (`37-legend 14b6b39`): auto-capped pools with zero arena-room
/// refusals and `>= reserve()` card headroom stay at `<= CARD_OVER_MOST` (never thin near bands).
#[inline]
fn protect_near(automatic: bool, room_refusals: u64, card: Option<Figures>) -> bool {
    automatic
        && room_refusals == 0
        && card.is_some_and(|f| f.used.saturating_add(f.reserve()) <= f.target())
}

#[inline]
fn adaptive_drop(level: u32, band: u32) -> u32 {
    // `12-funk-larp 485522a7`: preserve band 3 (closest surfaces) at L3 (`0` drop) and
    // cap L4 band 3 at `1` instead of dropping all bands by 2!
    match level {
        0 => 0,
        1 => u32::from(band <= 1),
        2 => u32::from(band <= 2),
        3 => match band {
            0 | 1 => 2,
            2 => 1,
            _ => 0,
        },
        _ => if band <= 2 { MOST_AUTO_TEXTURE_DROP } else { 1 },
    }
}

/// Effective mip-band drop for a streamed texture at `band` (`0..=3`),
/// combining player `texture_drop()`, `< 10 GiB` discrete `NonLocal` spill
/// latch bias (`PEG-12b`), and opt-in `LARP_THIN_FAR=1` pressure thinning.
#[inline]
pub fn band_drop(band: u32) -> u32 {
    let base = texture_drop()
        .saturating_add(non_local_spill_mip_bias())
        .min(MOST_TEXTURE_DROP);
    let lvl = PRESSURE_LEVEL.load(Relaxed);
    if lvl == 0 {
        base
    } else {
        base.max(adaptive_drop(lvl, band))
    }
}

const OBSERVED_WINDOW_MS: u64 = 60_000;
static OBSERVED_WINDOW: Mutex<(crate::cardmem_observed::Window, u64)> =
    Mutex::new((crate::cardmem_observed::Window::EMPTY, 0));

fn record_observed_sample(f: Figures, level: u32, now_ms: u64) {
    let publish = {
        let Ok(mut state) = OBSERVED_WINDOW.try_lock() else {
            return;
        };
        let (window, started_ms) = &mut *state;
        if *started_ms == 0 {
            *started_ms = now_ms;
        }
        window.sample_figures(f, level);
        if now_ms.saturating_sub(*started_ms) >= OBSERVED_WINDOW_MS {
            *started_ms = now_ms;
            Some(std::mem::replace(window, crate::cardmem_observed::Window::EMPTY))
        } else {
            None
        }
    };
    if let Some(window) = publish {
        window.publish();
    }
}

/// Periodic housekeeping tick: always runs post-spill heap repromotion & elastic
/// stream budget (`12-funk-larp 485522a7`), plus opt-in `LARP_THIN_FAR=1` pressure thinning.
pub(crate) fn pressure_tick() {
    let fig = cached_figures().filter(|f| f.budget != 0);
    let mut held = false;
    if let Some(f) = fig {
        let now_ms = spike_now_ms();
        if let Ok(mut w) = BUDGET_WINDOW.try_lock() {
            w.record(f);
        }
        record_observed_sample(f, PRESSURE_LEVEL.load(Relaxed), now_ms);
        repromote_after_spill(f);
        // `A-07` + `WL-A13`: 3 s off-frame WDDM evicted-VRAM telemetry & non-`fetch_back`
        // unshown-texture trim step (`256 MiB / 12 s` up to `1 GiB` when spill > 0 & VRAM > 75%).
        crate::movedoff::poll_if_due(f.used, f.budget, now_ms);
        let movedoff_trim = crate::movedoff::take_unshown_trim_bytes();
        if movedoff_trim > 0 {
            ask_room(movedoff_trim);
            MOVEDOFF_TRIM_ASKED.store(true, std::sync::atomic::Ordering::Release);
            crate::mips::request_spill_trim();
        }
        let elastic_cap = elastic_cap_for(f, ASKED.load(Relaxed));
        let (_next, h) = crate::pager::elastic_tick(f.used, elastic_cap);
        if f.budget < LOW_VRAM_UNDER {
            crate::pager::aim_tick(f.used, elastic_cap);
        }
        held = h;
    }
    // Check lock-free paging stall counter outside descriptor-heap and submit locks (`V7-A7d`).
    let stalls = crate::residency::paging_stalls();
    let seen = PAGING_SEEN.swap(stalls, Relaxed);
    if sheds_for_stall(stalls > seen, crate::residency::paging_shed_enabled(), fig) {
        URGENT_TRIM.store(true, Relaxed);
        crate::mips::request_spill_trim();
        tracing::info!(
            stalls,
            new_stalls = stalls - seen,
            used_mb = fig.map_or(0, |f| f.used >> 20),
            target_mb = fig.map_or(0, |f| f.target() >> 20),
            "card memory: paging stall at/past target; requested urgent heap trim (LARP_PAGING_SHED)"
        );
    }
    if tracing::enabled!(tracing::Level::INFO) {
        let now_ms = spike_now_ms();
        let prev = RESERVE_LOG_LAST_MS.load(Relaxed);
        if now_ms.saturating_sub(prev) >= RESERVE_LOG_INTERVAL_MS
            && LAST_VALID.load(std::sync::atomic::Ordering::Acquire)
            && try_claim_reserve_log(&RESERVE_LOG_LAST_MS, now_ms)
        {
            if now_ms.saturating_sub(LAST_LOOK_MS.load(Relaxed)) >= RESERVE_LOG_STALE_MS {
                let _ = look();
            }
            let raw_used = LAST_RAW_USAGE.load(Relaxed);
            let raw_budget = LAST_RAW_BUDGET.load(Relaxed);
            if raw_budget != 0 {
                log_driver_reserve(raw_used, raw_budget);
            }
        }
    }
    if !thin_far() {
        return;
    }
    let Some(ps) = crate::pager::pressure_sample() else {
        return;
    };
    let non_local_spill = fig.is_some_and(|f| {
        non_local_tight() && f.used >= f.budget.saturating_sub(f.budget / 4)
    }) || non_local_spill_mip_bias() > 0;
    let card_over = fig.is_some_and(|f| f.used > f.target()) || non_local_spill;
    let card_over_budget = fig.is_some_and(|f| f.used > f.budget);
    // W9A-8 (`47-clancy-larp 3944eff`): if elastic budget has been stalled under budget
    // refusals for >= 30 frames, re-arm pressure by disabling `protect_near`.
    let elastic_stalled = crate::pager::elastic_stalled();
    // An allocation the arena has no space for still needs full relief (`01-vodka 002f402b`).
    let ram_held = held && ps.room_refusals == 0;
    let low_ram = crate::heaps::low_ram();
    let sample = PressureSampleInput {
        refused: ps.budget_refusals.saturating_add(ps.room_refusals),
        ram_held,
        low_ram,
        card_over,
        card_over_budget,
        protect_near: !low_ram && !elastic_stalled && protect_near(ps.automatic, ps.room_refusals, fig),
    };
    let frame = crate::frame::current();
    let Ok(mut p) = PRESSURE.try_lock() else { return };
    let calm = p.pace.frame(pace_clock_us());
    if let Some((lvl, raised)) = p.step_paced(sample, frame, calm) {
        PRESSURE_LEVEL.store(lvl, Relaxed);
        tracing::info!(
            level = lvl,
            bounces = p.bounces,
            raised,
            "LARP_THIN_FAR: {} far-texture thinning level",
            if raised { "raised" } else { "lowered" }
        );
    }
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        larp_core::i18n::text("status.texture_drop_inactive").to_owned()
    }
}

/// Elastic streaming ceiling by VRAM tier (`48-amer 77c3047` cherry-pick):
/// on unasked `6.5..=9 GiB` (8 GB-class) GPUs, cap the elastic target at
/// `(budget - 384 MiB).min(6,400 MiB)` (never above `f.target()`) so DLSS/FG
/// stays clear of the ~7 GB WDDM paging cliff.
#[inline]
fn elastic_cap_for(f: Figures, asked: u64) -> u64 {
    let default_cap = f.target();
    if asked == 0 && f.budget > (6_656 << 20) && f.budget <= (9_216 << 20) {
        let safe_8gb = f.budget.saturating_sub(384 << 20).min(6_400 << 20);
        return default_cap.min(safe_8gb);
    }
    default_cap
}

/// Whether the parts together (usage, copies placed and heaps grown since the
/// look, and requested bytes) stay within `target` without wrapping (`47-clancy-larp 88e7a72`).
#[inline]
fn stays_under(target: u64, parts: [u64; 4]) -> bool {
    parts
        .iter()
        .try_fold(0u64, |total, &part| total.checked_add(part))
        .is_some_and(|total| total <= target)
}

/// Whether the streamed textures' heaps may grow by `bytes`: the use, with
/// copies placed since the frame's look, pre-driver pending card commitments,
/// and heap growth since the look, stays at or under the target across **all**
/// vendors (`60-vodka-rdna bebf12f` + `63-sixseven 4c003a2` + `02-larpcity 61c32d96e`).
/// With no figures, they may.
pub(crate) fn may_grow(bytes: u64) -> bool {
    let (Some(s), at_look, placed) = look_full() else { return true };
    if s.local.budget == 0 {
        return true;
    }
    let grown = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps.saturating_sub(at_look));
    let pending = admission::pending_bytes(crate::hostmem::Place::Card);
    let Some(charged_placed) = placed.checked_add(pending) else {
        return false;
    };
    stays_under(s.local.target(), [s.local.used, charged_placed, grown, bytes])
}

/// Whether the card should use low-VRAM limits (`budget < LOW_VRAM_UNDER`, or
/// overridden with `LARP_LOW_VRAM=1`/`0`). Latched once budget figures exist.
pub(crate) fn low_vram() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_LOW_VRAM").as_deref().map(str::trim) {
            Ok("1" | "on" | "true") => Some(true),
            Ok("0" | "off" | "false") => Some(false),
            _ => None,
        });
    static BY_BUDGET: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    ASKED.unwrap_or_else(|| match BY_BUDGET.get() {
        Some(&low) => low,
        None => figures().is_some_and(|f| {
            let low = budget_triggers_low_vram(f.budget);
            if tier_budget_ready() {
                *BY_BUDGET.get_or_init(|| low)
            } else {
                low
            }
        }),
    })
}

/// Whether card memory use currently exceeds the layer's target (lock-free via
/// cached figures so `heaps::put_back` / `trim_idle` never issue a DXGI syscall
/// while holding a pool mutex).
pub(crate) fn over_target() -> bool {
    cached_figures().or_else(figures).is_some_and(|f| f.budget != 0 && f.used > f.target())
}

/// Whether card memory use currently exceeds the hard DXGI budget (lock-free via
/// cached figures).
pub(crate) fn over_budget() -> bool {
    cached_figures().or_else(figures).is_some_and(|f| f.over_budget())
}

/// Whether the card has <= 12 GB VRAM budget (`budget < HIGH_VRAM_FROM`), lock-free
/// once DXGI figures have been queried.
pub(crate) fn mid_or_low_vram() -> bool {
    low_vram() || cached_figures().is_some_and(|f| f.budget < HIGH_VRAM_FROM)
}

fn placeable_cap(budget: u64, low_vram: bool) -> u64 {
    if crate::host::uma_opt() {
        let margin = (budget / 16).max(MARGIN_LEAST);
        return budget.saturating_sub(margin);
    }
    if low_vram {
        budget / 2
    } else if budget < HIGH_VRAM_FROM {
        // 12 GB-class GPUs: spill late-arriving `Pool::Copies` past 70% of DXGI
        // budget to system RAM before physical VRAM nears the WDDM paging cliff.
        budget / 10 * 7
    } else {
        budget / 10 * 8
    }
}

/// `LARP_DLSS_VRAM_RESERVE_MB` (`05-larp-dilih`, default `512` MiB on `< 13 GiB`
/// cards while Ray Reconstruction or Frame Generation is active; `0`/`off` disables;
/// `1..=2048` overrides): lowers the copy-placement cap on cards under 13 GiB so
/// NGX / Streamline features keep dedicated VRAM headroom.
const DLSS_RESERVE_UNDER: u64 = 13 << 30;
const UPSCALER_ROOM: u64 = 512 << 20;
const FG_BASE_ROOM: u64 = 512 << 20;
const FG_EXTRA_FRAME_ROOM: u64 = 128 << 20;

/// Explicit `LARP_DLSS_VRAM_RESERVE_MB` override (`None` = auto stacked RR+FG+MFG,
/// `Some(0)` = disabled, `Some(bytes)` = fixed override in bytes).
fn parse_dlss_reserve_override(v: Option<&str>) -> Option<u64> {
    let raw = v.map(str::trim).filter(|s| !s.is_empty())?;
    if matches!(raw.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no") {
        return Some(0);
    }
    raw.parse::<u64>().ok().filter(|mb| (1..=2048).contains(mb)).map(|mb| mb << 20)
}

fn dlss_vram_reserve_override() -> Option<u64> {
    static OVERRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        let ov = parse_dlss_reserve_override(std::env::var("LARP_DLSS_VRAM_RESERVE_MB").ok().as_deref());
        if let Some(bytes) = ov {
            tracing::debug!(
                reserve_mb = bytes >> 20,
                "cardmem: VRAM feature reserve override (LARP_DLSS_VRAM_RESERVE_MB)"
            );
        }
        ov
    })
}

/// Stacked NGX / Streamline / XeFG VRAM headroom (`vodka v0.7.6` via `16-darlinglucia c75b97f`):
/// `512 MiB` RR + `512 MiB` FG + `128 MiB` per extra generated frame (capped at 2 extra for 4x MFG).
#[inline]
fn feature_reserve_bytes(rr: bool, fg_generated_each: u32) -> u64 {
    let mut reserve = 0u64;
    if rr {
        reserve += UPSCALER_ROOM;
    }
    if fg_generated_each > 0 {
        let extra = u64::from(fg_generated_each.saturating_sub(1).min(2));
        reserve += FG_BASE_ROOM + extra * FG_EXTRA_FRAME_ROOM;
    }
    reserve
}

/// FSR FG keeps its `fsrfg::Context` alive across `LARP_FG_PAUSE_IDLE`, menu
/// skips, and dynamic-res drops below `max_render` (and drops the old context
/// before recreating on resize/flags change), so it does not need the
/// 512–768 MiB DLSS-G recreate headroom reserve on `<13 GiB` GPUs.
fn fg_generated_each_for(
    generated_each: u32,
    running: Option<crate::dlssfg::Generator>,
    asked_count: u32,
    dlss_chosen: bool,
    skodar_asked: bool,
    xe_fg: u32,
) -> u32 {
    let dlss_asked = if dlss_chosen || skodar_asked { asked_count } else { 0 };
    let dlss_fg = if running == Some(crate::dlssfg::Generator::Fsr) {
        dlss_asked
    } else {
        generated_each
            .max(u32::from(running.is_some()))
            .max(dlss_asked)
    };
    dlss_fg.max(xe_fg)
}

fn active_fg_generated_each() -> u32 {
    // Check `xefg::on()` pre-first-present as well as `xefg::presents()`.
    let xe_fg = crate::dlssfg::asked_xess_multiplier()
        .saturating_sub(1)
        .max(u32::from(crate::xefg::on() || crate::xefg::presents()));
    fg_generated_each_for(
        crate::dlssfg::generated_each(),
        crate::dlssfg::running(),
        crate::dlssfg::asked_count(),
        crate::dlssfg::dlss_chosen(),
        crate::dlssfg::skodar_asked(),
        xe_fg,
    )
}

pub(crate) fn effective_placeable_cap(budget: u64) -> u64 {
    let base = match placeline::percent() {
        Some(p) => budget / 100 * p,
        None => placeable_cap(budget, low_vram()),
    };
    if budget >= DLSS_RESERVE_UNDER {
        return base;
    }
    let rr = crate::dlss::rr_active();
    let fg_each = active_fg_generated_each();
    if !rr && fg_each == 0 {
        return base;
    }
    let reserve = match dlss_vram_reserve_override() {
        Some(explicit) => explicit,
        None => feature_reserve_bytes(rr, fg_each),
    };
    base.saturating_sub(reserve.min(base / 2))
}

/// `cardmem::frame_reset()` grace period (`04-jaxe a3f6f5c`): after the 2nd
/// title/upscaler frame reset (resolution / settings / mode reset), places
/// copies against the pre-reset usage up to `target` for 10 seconds so transient
/// double-buffered reset spikes do not spill copies into system RAM.
const RESET_GRACE: Duration = Duration::from_secs(10);
static FRAME_RESETS: AtomicU64 = AtomicU64::new(0);
static RESET_GRACE_STATE: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
static PLACED_SINCE_RESET: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
pub(crate) fn frame_reset() {
    // `[CLEAN-ROOM]` `<=12 GB` VRAM stale `KeptSlots` sweep (two-phase order-serial guarded).
    let _ = crate::descriptor::host::sweep_kept_on_frame_reset();
    let n = FRAME_RESETS.fetch_add(1, Relaxed) + 1;
    if n < 2 {
        return;
    }
    let Some(f) = figures() else { return };
    PLACED_SINCE_RESET.store(0, Relaxed);
    *RESET_GRACE_STATE.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), f.used));
    tracing::info!(
        reset = n,
        used_mb = f.used >> 20,
        target_mb = f.target() >> 20,
        grace_s = RESET_GRACE.as_secs(),
        "card memory: frame reset placement grace active"
    );
}

fn after_reset() -> Option<u64> {
    let g = RESET_GRACE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    g.and_then(|(at, used)| (at.elapsed() < RESET_GRACE).then_some(used))
}

fn admit_may_place_locked(l: &mut Look, bytes: u64, reset_used: Option<u64>) -> bool {
    match l.figures {
        None => true,
        Some(s) if s.local.budget == 0 => true,
        Some(s) => {
            if let Some(base_used) = reset_used {
                let cap = s.local.target();
                let pending_card = admission::pending_bytes(crate::hostmem::Place::Card);
                PLACED_SINCE_RESET
                    .fetch_update(Relaxed, Relaxed, |since| {
                        let next = since.checked_add(bytes)?;
                        fits_growth(base_used, since.saturating_add(pending_card), bytes, cap).then_some(next)
                    })
                    .is_ok()
            } else {
                let normal_cap = effective_placeable_cap(s.local.budget);
                let (pending_card, pending_pc) = admission::pending_pair();
                let ok = l.admit_copy(bytes, pending_card, pending_pc, normal_cap);
                if ok {
                    PLACED_SINCE.store(l.placed, Relaxed);
                }
                ok
            }
        }
    }
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): under half of budget on
/// low-VRAM cards (`< 10 GiB`), 70% on 12 GB cards, 80% on larger cards, or
/// the explicit `LARP_PLACE_LINE` percentage. Charges against the exact `LOOK`
/// sample that granted admission (`63-sixseven 4c003a2`) plus pre-driver
/// pending reservations (`02-larpcity 61c32d96e`). Concurrent callers during
/// an in-flight DXGI query evaluate against the last committed snapshot without
/// blocking on `QueryVideoMemoryInfo`.
pub(crate) fn may_place(bytes: u64) -> bool {
    let reset_used = after_reset();
    let frame = crate::frame::current();
    let now = Instant::now();
    let budget_epoch = budget_change_epoch();
    let placed_at_start = {
        let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !try_begin_look_refresh(&l, frame, now, budget_epoch, &LOOK_QUERY_IN_FLIGHT) {
            return admit_may_place_locked(&mut l, bytes, reset_used);
        }
        l.placed
    };
    let guard = LookQueryGuard(&LOOK_QUERY_IN_FLIGHT);
    let sample = query_look_sample();
    let (admitted, refresh) = {
        let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let refresh = commit_look_sample(&mut l, frame, placed_at_start, sample);
        let ok = admit_may_place_locked(&mut l, bytes, reset_used);
        (ok, refresh)
    };
    drop(guard);
    finish_look_refresh(refresh);
    admitted
}

/// Alias-pool sharing mode (`LARP_ALIAS_SHARE=0|1|textures|buffers|uav`, or auto below [`SHARE_UNDER`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AliasMode {
    Off,
    All,
    Textures,
    /// Shares only buffers while keeping all textures private (`03-gimzzy f1a69e6`).
    Buffers,
    /// Shares buffers and non-RT/DS UAV textures (excluding `TEXTURE3D` on Intel,
    /// `52-larp-on-arc 1e2b0ed7` + `bcb59421`).
    Uav,
}

fn parse_alias_mode(value: Option<&str>) -> Option<AliasMode> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "all" | "true" | "yes") => Some(AliasMode::All),
        Some("textures") => Some(AliasMode::Textures),
        Some("buffers") => Some(AliasMode::Buffers),
        Some("uav") => Some(AliasMode::Uav),
        Some("0" | "off" | "false" | "no" | "none") => Some(AliasMode::Off),
        _ => None,
    }
}

fn alias_mode_asked() -> Option<AliasMode> {
    static ASKED: std::sync::LazyLock<Option<AliasMode>> = std::sync::LazyLock::new(|| {
        parse_alias_mode(std::env::var("LARP_ALIAS_SHARE").ok().as_deref())
    });
    *ASKED
}

/// Live Windows commit headroom threshold below which alias-pool sharing
/// activates automatically even on roomy VRAM GPUs (`02-larpcity 278237d48`).
const SHARE_COMMIT_UNDER: u64 = 3 << 30;
/// Percentage of live commit headroom past which an alias pool's separate
/// allocations trigger commit-pressure sharing (`> 50%`, `02-larpcity 278237d48`).
const SHARE_COMMIT_OVER: u64 = 50;

#[cfg(test)]
static TEST_COMMIT_HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);

/// Scoped live-commit headroom override for isolated unit tests.
#[cfg(test)]
#[must_use = "the override stays active only while the guard is held"]
pub(crate) struct TestCommitHeadroom(u64);

#[cfg(test)]
pub(crate) fn test_commit_headroom(headroom: u64) -> TestCommitHeadroom {
    debug_assert_ne!(headroom, u64::MAX, "u64::MAX is reserved as the unset sentinel");
    TestCommitHeadroom(TEST_COMMIT_HEADROOM.swap(headroom, Relaxed))
}

#[cfg(test)]
impl Drop for TestCommitHeadroom {
    fn drop(&mut self) {
        TEST_COMMIT_HEADROOM.store(self.0, Relaxed);
    }
}

fn live_commit_headroom() -> Option<u64> {
    #[cfg(test)]
    {
        let sample = TEST_COMMIT_HEADROOM.load(Relaxed);
        if sample != u64::MAX {
            return Some(sample);
        }
    }
    crate::host::system_commit().map(|(used, limit)| limit.saturating_sub(used))
}

#[inline]
fn over_share_pct(bytes: u64, of: u64, pct: u64) -> bool {
    u128::from(bytes) * 100 > u128::from(of) * u128::from(pct)
}

#[inline]
fn commit_triggers_share(asked: Option<AliasMode>, on_wine: bool, headroom: Option<u64>) -> bool {
    asked.is_none() && !on_wine && headroom.is_some_and(|h| h < SHARE_COMMIT_UNDER)
}

#[inline]
fn commit_needs_share_for(asked: Option<AliasMode>, on_wine: bool, own: u64, headroom: Option<u64>) -> bool {
    asked.is_none()
        && !on_wine
        && headroom.is_some_and(|h| h < SHARE_COMMIT_UNDER || over_share_pct(own, h, SHARE_COMMIT_OVER))
}

pub(crate) fn alias_mode() -> AliasMode {
    static BY_BUDGET: std::sync::OnceLock<AliasMode> = std::sync::OnceLock::new();
    if let Some(asked) = alias_mode_asked() {
        return asked;
    }
    let by_budget = match BY_BUDGET.get() {
        Some(&m) => m,
        None => figures().map_or(AliasMode::Off, |f| {
            let mode = if budget_triggers_share(f.budget) { AliasMode::All } else { AliasMode::Off };
            if tier_budget_ready() {
                *BY_BUDGET.get_or_init(|| mode)
            } else {
                mode
            }
        }),
    };
    if by_budget != AliasMode::Off {
        return by_budget;
    }
    if commit_triggers_share(None, crate::host::on_wine(), live_commit_headroom()) {
        return AliasMode::All;
    }
    AliasMode::Off
}

/// Whether the host copies of the title's alias pool share memory (textures, buffers, UAV, or all).
pub(crate) fn share_pool() -> bool {
    alias_mode() != AliasMode::Off
}

/// Whether live native Windows commit headroom may trigger alias-pool sharing
/// on a placement (`< 3 GiB` or separate allocations `> 50%` of headroom,
/// `02-larpcity 278237d48`).
pub(crate) fn may_share_by_commit() -> bool {
    alias_mode_asked().is_none() && !crate::host::on_wine() && !share_pool() && live_commit_headroom().is_some()
}

/// Whether the alias pool may share by need (`02-larpcity #6272`/`#6148`): on native
/// Windows GPUs with `13..16 GiB` DXGI budget (e.g., 16 GB cards at 4K where pool members
/// exceed `SHARE_OVER = 25%` of budget) when `LARP_ALIAS_SHARE` is not explicitly set.
pub(crate) fn may_share_by_need() -> bool {
    if alias_mode_asked().is_some() || share_pool() {
        return false;
    }
    figures().is_some_and(|f| f.budget < SHARE_NEED_UNDER)
}

#[inline]
fn share_by_need_for(own: u64, budget: Option<u64>) -> bool {
    budget.is_some_and(|b| b > 0 && b < SHARE_NEED_UNDER && over_share_pct(own, b, SHARE_OVER))
}

#[inline]
const fn shares_for_room(own: u64, target: u64, used: u64) -> bool {
    target > 0 && own > target.saturating_sub(used)
}

/// Decides whether an alias pool whose own-memory sum is `own` bytes should share on
/// a card with DXGI `budget` (`02-larpcity #6272` + `278237d48` + `A-08` `edf0595d8`):
/// true when unconditional sharing is on, when `may_share_by_need()` and
/// `own > budget * SHARE_OVER / 100`, when live VRAM headroom (`target - used`) is
/// smaller than `own` on an auto-mode GPU, or on native Windows when live commit
/// headroom is `< 3 GiB` or `own > 50%` of headroom.
pub(crate) fn share_pool_of(own: u64, budget: Option<u64>) -> bool {
    if share_pool() {
        return true;
    }
    if may_share_by_need() && share_by_need_for(own, budget) {
        return true;
    }
    if alias_mode_asked().is_none()
        && figures().is_some_and(|f| shares_for_room(own, f.target(), f.used))
    {
        return true;
    }
    commit_needs_share_for(alias_mode_asked(), crate::host::on_wine(), own, live_commit_headroom())
}

/// Whether alias-pool buffers share memory (false under `LARP_ALIAS_SHARE=textures` or `0`).
pub(crate) fn share_buffers() -> bool {
    matches!(alias_mode(), AliasMode::All | AliasMode::Buffers | AliasMode::Uav)
        || may_share_by_need()
        || may_share_by_commit()
}

/// Whether all alias-pool textures share memory (false under `LARP_ALIAS_SHARE=buffers`, `uav`, or `0`).
pub(crate) fn share_textures() -> bool {
    matches!(alias_mode(), AliasMode::All | AliasMode::Textures)
        || may_share_by_need()
        || may_share_by_commit()
}

/// Whether non-RT/DS UAV alias-pool textures share memory (`LARP_ALIAS_SHARE=uav|textures|all|1`,
/// or need/commit-triggered sharing; `52-larp-on-arc 1e2b0ed7`).
pub(crate) fn share_uav_textures() -> bool {
    matches!(alias_mode(), AliasMode::All | AliasMode::Textures | AliasMode::Uav)
        || may_share_by_need()
        || may_share_by_commit()
}

fn pack_copies_for(is_amd: bool, budget: Option<u64>, env_override: Option<&str>) -> bool {
    match env_override.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "yes" | "on") => true,
        Some("0" | "false" | "no" | "off") => false,
        _ => crate::host::uma_opt() || (is_amd && budget.is_some_and(|b| b < SHARE_UNDER)),
    }
}

/// Whether 48–192 KiB shadow copies should be packed into shared 256 KiB
/// `DEFAULT` heaps (`copyheaps.rs`, JAXE RMV AMD `<13 GiB` optimization).
/// Always false on NVIDIA and `>=16 GB` GPUs unless `LARP_PACK_COPIES=1`.
pub(crate) fn pack_copies() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let is_amd = crate::host::host().is_some_and(|h| h.is_amd());
        let budget = figures().map(|f| f.budget);
        let env = std::env::var("LARP_PACK_COPIES").ok();
        pack_copies_for(is_amd, budget, env.as_deref())
    })
}

/// Budget under which aggressive 8 GB low-VRAM caps engage (`< 10 GiB` DXGI budget).
pub(crate) const LOW_VRAM_UNDER: u64 = 10 << 30;
/// Budget at or above which high-VRAM 16/24 GB relaxed margins apply (`>= 13 GiB` DXGI budget).
const HIGH_VRAM_FROM: u64 = 13 << 30;

/// Budget under which alias-pool sharing engages (`< 13 GiB` DXGI budget, matching
/// [`HIGH_VRAM_FROM`]). Enables `poolheap` aliasing on both 8 GB and 12 GB GPUs
/// (~750–1,000 MiB VRAM saved on 12 GB cards); `barriers.rs` auto-clears aliased
/// render targets on `LAYOUT_UNDEFINED` / `DISCARD` acquisition so unwritten
/// water/translucency pixels never inherit stale `#8080FF` bytes from siblings.
/// Override with `LARP_ALIAS_SHARE=0|1|textures`.
const SHARE_UNDER: u64 = HIGH_VRAM_FROM;
/// Budget under which Wine/Proton unconditionally shares the alias pool (`02-larpcity #6148`).
const SHARE_UNDER_WINE: u64 = 16 << 30;
/// Budget ceiling for need-based alias pool sharing (`02-larpcity #6272`, `17-revive 8e77947`).
/// Capped at 13.5 GiB (since `<13 GiB` already shares unconditionally) and `SHARE_OVER = 25`
/// so 16 GB discrete GPUs (~15.1-15.4 GiB DXGI budget) with normal 21-24% alias pools stay
/// unshared and lazy-committed instead of paying +5.5-7.5 ms/frame of texture zeroing & barriers.
const SHARE_NEED_UNDER: u64 = 13_824 << 20;
/// Percentage of DXGI budget past which a pool triggers need-based sharing (restored to 25).
const SHARE_OVER: u64 = 25;

fn budget_triggers_low_vram(budget: u64) -> bool {
    budget < LOW_VRAM_UNDER
}

fn budget_triggers_share_for(
    budget: u64,
    is_uma: bool,
    has_explicit: bool,
    eff_mem: u64,
    on_wine: bool,
    rt_off: bool,
) -> bool {
    // With RT off on discrete <10 GiB GPUs (e.g. GTX 1660 Super), no scene structures
    // consume VRAM and auto alias-pool sharing caused black phone / color-block artifacts
    // (`09-darner 4a8a3193`); explicit `LARP_ALIAS_SHARE=1` still overrides in `alias_mode`.
    if rt_off && !on_wine && !has_explicit && budget < LOW_VRAM_UNDER {
        return false;
    }
    if is_uma && !has_explicit {
        // On AMD APU UMA (e.g., Strix Halo RDNA 3.5 with >= 10 GiB effective GPU memory),
        // avoid unnecessary alias-pool sharing to prevent edge halos while still sharing on
        // constrained < 10 GiB APUs (`17-revive 53ba261`; explicit `--card-budget` honored per `38-neon-tequila`).
        return eff_mem < LOW_VRAM_UNDER;
    }
    let limit = if on_wine { SHARE_UNDER_WINE } else { SHARE_UNDER };
    budget < limit
}

fn budget_triggers_share(budget: u64) -> bool {
    let is_uma = crate::host::uma_opt();
    let has_explicit = has_explicit_budget();
    let eff_mem = if is_uma && !has_explicit {
        crate::host::host().map_or(0, |h| h.effective_gpu_memory())
    } else {
        0
    };
    let on_wine = crate::host::on_wine();
    let rt_off = crate::rt::hw_rt_expected_off();
    budget_triggers_share_for(budget, is_uma, has_explicit, eff_mem, on_wine, rt_off)
}

/// Extra VRAM bytes requested back by other pools (`heaps::take` allocating a new
/// card heap while `over_target()`) so `mips::Store::trim()` sheds matching kept-mip
/// bytes on the very next frame (`larp-dilih` `2409bb1a` `cardmem::ask_room`).
const MAX_ROOM_ASKED: u64 = 512 << 20;
static ROOM_ASKED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn ask_room(bytes: u64) {
    if bytes == 0 {
        return;
    }
    let _ = ROOM_ASKED.fetch_update(Relaxed, Relaxed, |cur| {
        Some(cur.saturating_add(bytes).min(MAX_ROOM_ASKED))
    });
}

pub(crate) fn take_room_asked() -> u64 {
    ROOM_ASKED.swap(0, Relaxed)
}

// ------------------------------------------------------------ post-burst spike give-back

/// `LARP_SPIKE_GIVE_BACK` (default ON; `0`/`off`/`false`/`no` disables):
/// adapted from `larp-dilih` `2409bb1a` (ParkerMcI + Claude Opus 5.5, GPL-3.0-or-later).
/// Detects VRAM bursts (`used > budget` or `+10%` of budget within 10 s, e.g. map/cutscene);
/// once VRAM stays settled back under budget for 10 s, holds a 60 s tight-spare window
/// so accumulated empty heaps/spares return cleanly instead of staying pinned.
const SPIKE_WINDOW_MS: u64 = 10_000;
const SPIKE_SETTLE_MS: u64 = 10_000;
const SPIKE_BURST_MOST_MS: u64 = 60_000;
const SPIKE_HOLD_MS: u64 = 60_000;

fn spike_give_back_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_SPIKE_GIVE_BACK").map(|v| v.trim().to_ascii_lowercase()).as_deref(),
            Ok("0" | "off" | "false" | "no")
        )
    })
}

#[inline]
fn spike_now_ms() -> u64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpikePhase {
    Calm { low: u64, low_at: u64 },
    Burst { peak: u64, began: u64, back_since: Option<u64> },
    Hold { until: u64 },
}

impl SpikePhase {
    fn step(&mut self, used: u64, budget: u64, now: u64) {
        if budget == 0 {
            return;
        }
        let rise = budget / 10;
        let is_burst = |low: u64| used > budget || used >= low.saturating_add(rise);
        match *self {
            SpikePhase::Calm { low, low_at } => {
                if is_burst(low) {
                    *self = SpikePhase::Burst { peak: used, began: now, back_since: None };
                } else if used <= low || now.saturating_sub(low_at) > SPIKE_WINDOW_MS {
                    *self = SpikePhase::Calm { low: used, low_at: now };
                }
            }
            SpikePhase::Burst { peak, began, back_since } => {
                let peak = peak.max(used);
                let back = used <= budget
                    && (peak.saturating_sub(used) >= budget / 20 || now.saturating_sub(began) >= SPIKE_BURST_MOST_MS);
                let back_since = if back { Some(back_since.unwrap_or(now)) } else { None };
                if back_since.is_some_and(|t| now.saturating_sub(t) >= SPIKE_SETTLE_MS) {
                    *self = SpikePhase::Hold { until: now.saturating_add(SPIKE_HOLD_MS) };
                } else {
                    *self = SpikePhase::Burst { peak, began, back_since };
                }
            }
            SpikePhase::Hold { until } => {
                if used > budget {
                    *self = SpikePhase::Burst { peak: used, began: now, back_since: None };
                } else if now >= until {
                    *self = SpikePhase::Calm { low: used, low_at: now };
                }
            }
        }
    }
}

static SPIKE_STATE: Mutex<Option<SpikePhase>> = Mutex::new(None);
static SETTLING_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Lock-free check: true while post-burst spare give-back is active (`LARP_SPIKE_GIVE_BACK`).
#[inline]
pub(crate) fn settling() -> bool {
    let until = SETTLING_UNTIL.load(Relaxed);
    until != 0 && spike_now_ms() < until
}

fn note_spike(f: Figures) {
    if !spike_give_back_on() || f.budget == 0 {
        return;
    }
    let now = spike_now_ms();
    let Ok(mut g) = SPIKE_STATE.try_lock() else { return };
    let phase = g.get_or_insert(SpikePhase::Calm { low: f.used, low_at: now });
    phase.step(f.used, f.budget, now);
    if let SpikePhase::Hold { until } = *phase {
        SETTLING_UNTIL.store(until, Relaxed);
    } else {
        SETTLING_UNTIL.store(0, Relaxed);
    }
}

/// The bytes [`may_place`] allowed since the last look at the system.
static PLACED_SINCE: AtomicU64 = AtomicU64::new(0);

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
/// Kept textures dropped for the kept side's own ceiling (`#6865`), and their bytes.
const KEPT_CEILING: usize = 9;
const KEPT_CEILING_BYTES: usize = 10;
const COUNTS: usize = 11;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Why a kept mip texture was dropped (`#6865`): over card target vs kept-side ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeptDrop {
    Target,
    Ceiling,
}

pub(crate) fn kept_dropped(why: KeptDrop, bytes: u64) {
    match why {
        KeptDrop::Target => {
            add(KEPT_DROPPED, 1);
            add(KEPT_DROPPED_BYTES, bytes);
        }
        KeptDrop::Ceiling => {
            add(KEPT_CEILING, 1);
            add(KEPT_CEILING_BYTES, bytes);
        }
    }
}

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(snap) = look().0 else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let f = snap.local;
    let non_local_str = if snap.non_local_budget != 0 {
        let tag = match (snap.non_local_tight, snap.non_local_spill_latched) {
            (true, true) => " (tight, spill+1)",
            (true, false) => " (tight)",
            (false, true) => " (spill+1)",
            (false, false) => "",
        };
        format!(
            ", shared {}/{} MB{tag}",
            mb(snap.non_local_used),
            mb(snap.non_local_budget),
        )
    } else {
        String::new()
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        let empty = crate::texheap::empty_since_line().map_or(String::new(), |[most, ceiling, oldest]| {
            format!(
                "; empty heaps kept: at most {} MB since last line, ceiling {} MB, oldest {} s",
                mb(most),
                mb(ceiling),
                oldest / 1000
            )
        });
        format!(
            "; the streamed textures' heaps: {blocks} heaps ({} MB pooled; reg {} / small {} / large {} MB), {} MB in heaps of one texture{empty}",
            mb(pooled),
            mb(crate::texheap::block_size()),
            mb(crate::texheap::small_block_size()),
            mb(crate::texheap::large_block_size()),
            mb(all.saturating_sub(pooled))
        )
    });
    let compacted = crate::mips::compacted();
    let compact_tp = crate::mips::compact_two_phase_stats();
    let compact_str = if compacted[0] > 0 || compacted[2] > 0 || compacted[3] > 0 || compact_tp[0] > 0 {
        let tp_str = if compact_tp[0] > 0 {
            format!(" (2p={}/{}/{})", compact_tp[0], compact_tp[1], compact_tp[2])
        } else {
            String::new()
        };
        format!(
            "; compacted: {} textures ({} MB){tp_str}, {} kept dropped, {} refused",
            compacted[0],
            mb(compacted[1]),
            compacted[2],
            compacted[3]
        )
    } else {
        String::new()
    };
    let commit_str = commit::summary_line();
    let trim_str = trim::summary_line();
    let movedoff_str = crate::movedoff::summary_line();
    let win = BUDGET_WINDOW.lock().unwrap_or_else(|e| e.into_inner()).take();
    let win_str = if win.samples > 0 {
        format!(
            "; budget_window: over_target={}/{} at_budget={} min_headroom_mb={}",
            win.over_target,
            win.samples,
            win.at_budget,
            win.min_headroom_mb.unwrap_or(0)
        )
    } else {
        String::new()
    };
    let [tex_live, placed_n, placed_b, held_n, held_b] = crate::resource::texture_memory_summary();
    let tex_str = format!(
        "; tex_mem: live={} MB placed={} ({} MB) evicted_held={} ({} MB)",
        mb(tex_live),
        placed_n,
        mb(placed_b),
        held_n,
        mb(held_b)
    );
    let [rt_slabs, rt_staging, rt_scratch] = crate::rt::vram_split();
    let rt_committed = crate::hostmem::committed_rt_card();
    let [rt_wait, rt_wait_large, rt_unread] = crate::rt::slim_waiting_telemetry();
    let rt_split_str = if rt_slabs | rt_staging | rt_scratch | rt_committed | rt_wait | rt_wait_large != 0 {
        format!(
            "; rt_split: slabs={}MB staging={}MB scratch_idle={}MB committed={}MB waiting={} waiting_large={} unread={}",
            mb(rt_slabs),
            mb(rt_staging),
            mb(rt_scratch),
            mb(rt_committed),
            rt_wait,
            rt_wait_large,
            rt_unread,
        )
    } else {
        String::new()
    };
    let kept_mips_mb = mb(kept);
    let auto_drop = PRESSURE_LEVEL.load(Relaxed);
    let budget_events = BUDGET_CHANGE_EVENTS.load(Relaxed);
    let non_local_spill_latches = NON_LOCAL_SPILL_LATCHES.load(Relaxed);
    let non_local_spill_bias = non_local_spill_mip_bias();
    let outside_mib = mb(shared_outside_bytes());
    let eviction_recovery_due = EVICTION_RECOVERY_DUE.load(Relaxed);
    // `85-vodka-slim`: driver/DLSS/swap-chain VRAM not tracked by any named pool.
    let unnamed_card_mb = mb(f.used) as i64 - mb(a.total(crate::hostmem::Place::Card)) as i64;
    format!(
        "; the card's budget: target {} of a budget of {}{}{non_local_str}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}{compact_str}; unnamed_card_mb={unnamed_card_mb}, kept_mips_mb={kept_mips_mb}, auto_drop={auto_drop}, \
         budget_events={budget_events}, non_local_spill_latches={non_local_spill_latches}, non_local_spill_bias={non_local_spill_bias}, \
         outside_mib={outside_mib}, eviction_recovery_due={eviction_recovery_due}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB) and {} for the kept side's ceiling ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB{win_str}{tex_str}{rt_split_str}{commit_str}{trim_str}{movedoff_str}",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[KEPT_CEILING],
        mb(c[KEPT_CEILING_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

/// AMD aperture-segment pressure monitor (`W14A-18`, `88-victory-low-end`
/// `8382649..6fa8ab7`, GPL-3.0-or-later): queries `D3DKMTQueryStatistics` on
/// `gdi32.dll` (using `&raw mut q`) for the 2 GiB system-memory aperture
/// segments DXGI's local budget omits. AMD discrete/APU adapters only
/// (`vendor::AMD`). Tunable via `LARP_SEGMENT_TIGHT` (percent, default `80`,
/// `0` disables; releases 10 points below).
/// Exact `d3dkmthk.h` x64 `D3DKMT_QUERYSTATISTICS` layout (`0x328` = `808` bytes),
/// shared with `movedoff.rs` (`A-07`). Offset `0x320` (`segment_id`) is a union slot
/// holding `SegmentId` for `SEGMENT` and `MemorySegmentGroup` for `PROCESS_SEGMENT_GROUP`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct D3dkmtQueryStatistics {
    pub(crate) kind: i32,
    pub(crate) luid_low: u32,
    pub(crate) luid_high: i32,
    pub(crate) _pad: u32,
    pub(crate) h_process: usize,
    pub(crate) result: [u64; 97],
    pub(crate) segment_id: u32,
    pub(crate) _tail: u32,
}

const _: () = assert!(std::mem::size_of::<D3dkmtQueryStatistics>() == 0x328);

impl Default for D3dkmtQueryStatistics {
    fn default() -> Self {
        Self {
            kind: 0,
            luid_low: 0,
            luid_high: 0,
            _pad: 0,
            h_process: 0,
            result: [0; 97],
            segment_id: 0,
            _tail: 0,
        }
    }
}

const D3DKMT_QUERYSTATISTICS_ADAPTER: i32 = 0;
const D3DKMT_QUERYSTATISTICS_SEGMENT: i32 = 3;
const SEGMENT_LOOK_MS: u64 = 100;

pub(crate) type D3dkmtQueryStatisticsFn =
    unsafe extern "system" fn(*mut D3dkmtQueryStatistics) -> i32;

pub(crate) fn d3dkmt_query_statistics_fn() -> Option<D3dkmtQueryStatisticsFn> {
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};
    static FN: OnceLock<Option<D3dkmtQueryStatisticsFn>> = OnceLock::new();
    *FN.get_or_init(|| {
        let dll: Vec<u16> = "gdi32.dll\0".encode_utf16().collect();
        // SAFETY: NUL-terminated System32 DLL name; `gdi32.dll` stays loaded for process lifetime.
        let module = unsafe {
            let h = GetModuleHandleW(dll.as_ptr());
            if !h.is_null() { h } else { LoadLibraryW(dll.as_ptr()) }
        };
        if module.is_null() {
            return None;
        }
        // SAFETY: exact Win32 export name matching `D3DKMTQueryStatistics` signature.
        let sym = unsafe { GetProcAddress(module, c"D3DKMTQueryStatistics".as_ptr().cast())? };
        Some(unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, D3dkmtQueryStatisticsFn>(sym) })
    })
}

fn aperture_tight_percent() -> u64 {
    static PCT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PCT.get_or_init(|| {
        std::env::var("LARP_SEGMENT_TIGHT")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(80)
    })
}

#[inline]
fn aperture_tight_update(was_tight: bool, resident: u64, limit: u64, percent: u64) -> bool {
    if percent == 0 || limit == 0 {
        return false;
    }
    let threshold = if was_tight { percent.saturating_sub(10) } else { percent };
    u128::from(resident) * 100 > u128::from(limit) * u128::from(threshold)
}

fn query_amd_aperture_fullest() -> Option<(u32, u64, u64)> {
    if crate::host::on_wine() || crate::vendor::vendor() != crate::vendor::AMD {
        return None;
    }
    let h = crate::host::host()?;
    let adapter = h.adapter()?;
    // SAFETY: plain DXGI descriptor read.
    let luid = unsafe { adapter.GetDesc1() }.ok()?.AdapterLuid;
    let query_fn = d3dkmt_query_statistics_fn()?;
    let mut q = D3dkmtQueryStatistics {
        kind: D3DKMT_QUERYSTATISTICS_ADAPTER,
        luid_low: luid.LowPart,
        luid_high: luid.HighPart,
        ..Default::default()
    };
    // SAFETY: exact 808-byte `D3DKMT_QUERYSTATISTICS` x64 ABI passed via `&raw mut q`.
    if unsafe { query_fn(&raw mut q) } != 0 {
        return None;
    }
    let count = q.result[0] as u32;
    let mut fullest: Option<(u32, u64, u64)> = None;
    for id in 0..count.min(64) {
        let mut qs = D3dkmtQueryStatistics {
            kind: D3DKMT_QUERYSTATISTICS_SEGMENT,
            luid_low: luid.LowPart,
            luid_high: luid.HighPart,
            segment_id: id,
            ..Default::default()
        };
        // SAFETY: exact 808-byte `D3DKMT_QUERYSTATISTICS` x64 ABI passed via `&raw mut qs`.
        if unsafe { query_fn(&raw mut qs) } != 0 {
            continue;
        }
        let limit = qs.result[0];
        let resident = qs.result[2];
        let aperture = (qs.result[5] as u32) != 0;
        if !aperture || limit == 0 {
            continue;
        }
        let ratio = u128::from(resident) * 1000 / u128::from(limit);
        if fullest.is_none_or(|(_, r, l)| ratio > u128::from(r) * 1000 / u128::from(l)) {
            fullest = Some((id, resident, limit));
        }
    }
    fullest
}

/// Returns whether an AMD system-memory aperture segment currently exceeds
/// `LARP_SEGMENT_TIGHT` (default `80%`, `100 ms` cadence).
pub(crate) fn amd_aperture_tight() -> bool {
    use std::sync::atomic::AtomicBool;
    static TIGHT: AtomicBool = AtomicBool::new(false);
    static LOOKED_MS: AtomicU64 = AtomicU64::new(0);
    static LOOKING: Mutex<()> = Mutex::new(());
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let percent = aperture_tight_percent();
    if percent == 0 || crate::vendor::vendor() != crate::vendor::AMD {
        return false;
    }
    let now_ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    if now_ms >= LOOKED_MS.load(Relaxed).saturating_add(SEGMENT_LOOK_MS)
        && let Ok(_guard) = LOOKING.try_lock()
    {
        LOOKED_MS.store(now_ms, Relaxed);
        if let Some((seg_id, resident, limit)) = query_amd_aperture_fullest() {
            let was = TIGHT.load(Relaxed);
            let tight = aperture_tight_update(was, resident, limit, percent);
            if TIGHT.swap(tight, Relaxed) != tight {
                tracing::info!(
                    tight,
                    segment = seg_id,
                    resident_mb = resident >> 20,
                    limit_mb = limit >> 20,
                    percent,
                    "card memory: AMD aperture segment {} {}% threshold (empty texture heaps {})",
                    if tight { "exceeded" } else { "dropped below" },
                    if tight { percent } else { percent.saturating_sub(10) },
                    if tight { "dropped to 0" } else { "restored" },
                );
            }
        }
    }
    TIGHT.load(Relaxed)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;
    use super::{
        Figures, NO_FIGURES, ROOM_UNIT, budget_triggers_low_vram, budget_triggers_share,
        placeable_cap, publish_room, read_room, should_trim_for_upscaler_resize,
    };

    #[test]
    fn low_vram_placeable_cap_reserves_half_budget() {
        let b8 = 8u64 << 30;
        assert_eq!(placeable_cap(b8, true), b8 / 2);
        let b12 = (10u64 << 30) + (716u64 << 20);
        assert_eq!(placeable_cap(b12, false), b12 / 10 * 7);
        let b16 = 14u64 << 30;
        assert_eq!(placeable_cap(b16, false), b16 / 10 * 8);
    }

    #[test]
    fn mid_vram_target_reserves_ten_percent_headroom() {
        let f6 = Figures { budget: 5_186u64 << 20, system: 5_186u64 << 20, used: 0 };
        assert_eq!(f6.target(), f6.budget - f6.budget / 10);
        let f12 = Figures { budget: 10_380u64 << 20, system: 10_380u64 << 20, used: 0 };
        assert_eq!(f12.target(), f12.budget - f12.budget / 10);
        let f16 = Figures { budget: 14_800u64 << 20, system: 14_800u64 << 20, used: 0 };
        assert_eq!(f16.target(), f16.budget - f16.budget / 16);
    }

    #[test]
    fn eight_and_twelve_gb_share_alias_pool_while_16gb_stays_unshared() {
        let b8 = 7_200u64 << 20;
        assert!(budget_triggers_low_vram(b8));
        assert!(budget_triggers_share(b8));

        let b12 = (10u64 << 30) + (716u64 << 20);
        assert!(!budget_triggers_low_vram(b12));
        assert!(budget_triggers_share(b12));

        let b16 = (14u64 << 30) + (800u64 << 20);
        assert!(!budget_triggers_low_vram(b16));
        assert!(!budget_triggers_share(b16));
    }

    #[test]
    fn pack_copies_enabled_only_for_amd_under_13gb() {
        use super::pack_copies_for;
        let b12 = 11u64 << 30;
        let b16 = 15u64 << 30;
        assert!(!pack_copies_for(false, Some(b12), None));
        assert!(!pack_copies_for(true, Some(b16), None));
        assert!(pack_copies_for(true, Some(b12), None));
        assert!(pack_copies_for(false, Some(b16), Some("1")));
        assert!(!pack_copies_for(true, Some(b12), Some("0")));
    }

    #[test]
    fn spike_phase_transitions_calm_burst_hold_calm() {
        use super::{SPIKE_HOLD_MS, SPIKE_SETTLE_MS, SpikePhase};
        let budget = 10u64 << 30;
        let mut p = SpikePhase::Calm { low: 5 << 30, low_at: 0 };
        p.step((6 << 30) + (512 << 20), budget, 2_000);
        assert!(matches!(p, SpikePhase::Burst { .. }));
        p.step(5 << 30, budget, 5_000);
        assert!(matches!(p, SpikePhase::Burst { back_since: Some(5_000), .. }));
        p.step(5 << 30, budget, 5_000 + SPIKE_SETTLE_MS);
        assert!(matches!(p, SpikePhase::Hold { .. }));
        p.step(5 << 30, budget, 5_000 + SPIKE_SETTLE_MS + SPIKE_HOLD_MS + 1);
        assert!(matches!(p, SpikePhase::Calm { .. }));
    }

    #[test]
    fn room_look_packs_count_and_room_atomically() {
        let word = AtomicU64::new(NO_FIGURES as u64);
        assert_eq!(read_room(&word), (0, None));
        publish_room(&word, Some(300 << 20));
        assert_eq!(read_room(&word), (1, Some(300 << 20)));
        publish_room(&word, Some((1 << 20) + 1));
        assert_eq!(read_room(&word), (2, Some(1 << 20)));
        publish_room(&word, None);
        assert_eq!(read_room(&word), (3, None));
        publish_room(&word, Some(u64::MAX));
        assert_eq!(read_room(&word), (4, Some(u64::from(NO_FIGURES - 1) * ROOM_UNIT)));
    }

    #[test]
    fn uma_budget_cap_and_figures_avoid_double_count() {
        use super::{reserve_for, uma_budget_cap, uma_figures};
        // Fixed 128 MiB reserve on UMA.
        assert_eq!(reserve_for(24 << 30, true), 128 << 20);
        // When Windows reports shared == 0 on UMA, cap == 0 and local figures pass through.
        assert_eq!(uma_budget_cap(16 << 30, 0), 0);
        assert_eq!(uma_figures(true, 16 << 30, 4 << 30, 16 << 30, 2 << 30, 0), (16 << 30, 4 << 30));
        // Typical 4 GiB carve-out + 28 GiB shared (32 GiB APU): cap = max(4, 12).min(4 + 14) = 12 GiB.
        let cap = uma_budget_cap(4 << 30, 28 << 30);
        assert_eq!(cap, 12 << 30);
        assert_eq!(
            uma_figures(true, 4 << 30, 1 << 30, 20 << 30, 2 << 30, cap),
            (12 << 30, 3 << 30)
        );
        // Discrete GPU ignores shared budget completely.
        assert_eq!(uma_figures(false, 12 << 30, 5 << 30, 16 << 30, 1 << 30, cap), (12 << 30, 5 << 30));
    }

    #[test]
    fn slim_vram_reserve_apart_slack_and_bounce_decay() {
        use super::{
            APART_SLACK, APART_SLACK_SMALL, BOUNCE_FRAMES, Figures, MOST_BOUNCES, Pressure,
            PressureSampleInput, apart_slack_for, reserve_for_with_slim,
        };
        assert_eq!(reserve_for_with_slim(7064 << 20, false, true), (7064 << 20) / 32);
        assert_eq!(reserve_for_with_slim(3000 << 20, false, true), 128 << 20);
        assert_eq!(reserve_for_with_slim(16 << 30, false, true), 1 << 30);
        assert_eq!(reserve_for_with_slim(7064 << 20, false, false), (7064 << 20) / 16);

        let small = Figures { budget: 8 << 30, system: 8 << 30, used: 0 };
        let large = Figures { budget: 12 << 30, system: 12 << 30, used: 0 };
        assert_eq!(apart_slack_for(small, true), APART_SLACK_SMALL);
        assert_eq!(apart_slack_for(small, false), APART_SLACK);
        assert_eq!(apart_slack_for(large, true), APART_SLACK);

        let mut p = Pressure::new();
        let hot = PressureSampleInput { refused: 0, ram_held: false, low_ram: false, card_over: true, card_over_budget: false, protect_near: false };
        let calm = PressureSampleInput { refused: 0, ram_held: false, low_ram: false, card_over: false, card_over_budget: false, protect_near: false };
        let mut frame = 1u64;
        for _ in 0..8 {
            p.step(hot, frame);
            frame += 1;
        }
        assert_eq!(p.level, 1);
        for _ in 0..450 {
            p.step(calm, frame);
            frame += 1;
        }
        assert_eq!(p.level, 0);
        assert_eq!(p.since_lower, 0);
        for _ in 0..8 {
            p.step(hot, frame);
            frame += 1;
        }
        assert_eq!(p.bounces, 1);
        assert_eq!(BOUNCE_FRAMES, 1950);
        assert_eq!(MOST_BOUNCES, 4);
        // Holding calm for a full BOUNCE_FRAMES window decays `bounces` by 1.
        p.since_lower = BOUNCE_FRAMES - 1;
        p.step(calm, frame);
        assert_eq!(p.bounces, 0);
    }

    #[test]
    fn uma_auto_mode_and_bios_auto_512mb_budget_cap_scale_by_system_ram() {
        use super::uma_budget_cap_for;
        // 32 GB Strix Halo / UMA Auto Mode -> 15 GiB cap.
        assert_eq!(uma_budget_cap_for(4 << 30, 16 << 30, 28 << 30, true), 15 << 30);
        // 24 GB Ally X UMA Auto Mode -> 10.5 GiB cap.
        assert_eq!(uma_budget_cap_for(4 << 30, 12 << 30, 20 << 30, true), 10_752 << 20);
        // 16 GB Ally Z1E UMA Auto Mode -> 6.5 GiB cap.
        assert_eq!(uma_budget_cap_for(512 << 20, 8 << 30, 15_500 << 20, true), 6_656 << 20);
        // Non-Auto BIOS 512 MB carve-out (dedicated < 2 GiB): 512M + 3/4 shared capped at 12 GiB.
        assert_eq!(uma_budget_cap_for(512 << 20, 8 << 30, 16 << 30, false), (512 << 20) + (6 << 30));
        // W9A-1 (`17-revive 8e77947`): SHARE_OVER restored to 25 and SHARE_NEED_UNDER capped at
        // 13.5 GiB so 16 GB discrete GPUs (~15.2 GiB DXGI budget) with 24% alias pools stay unshared.
        assert_eq!(super::SHARE_OVER, 25);
        let b16_discrete = 15_565u64 << 20; // ~15.2 GiB DXGI budget on a 16 GB card
        assert!(!super::share_by_need_for(b16_discrete * 24 / 100, Some(b16_discrete)));
        assert!(!super::share_by_need_for(b16_discrete * 30 / 100, Some(b16_discrete)));
        let b13_2 = 13_516u64 << 20; // 13.2 GiB edge budget
        assert!(!super::share_by_need_for(b13_2 * 24 / 100, Some(b13_2)));
        assert!(super::share_by_need_for(b13_2 * 26 / 100, Some(b13_2)));
    }

    #[test]
    fn protect_near_blocks_l3_l4_and_allows_recovery_while_over_budget_reaches_l4() {
        use super::{
            CARD_OVER_MOST, Figures, MOST_PRESSURE, Pressure, PressureSampleInput, adaptive_drop,
            protect_near,
        };
        assert_eq!(adaptive_drop(3, 3), 0);
        assert_eq!(adaptive_drop(4, 3), 1);
        let healthy = Figures { budget: 8 << 30, system: 8 << 30, used: 6 << 30 };
        assert!(protect_near(true, 0, Some(healthy)));
        assert!(!protect_near(true, 1, Some(healthy)));
        assert!(!protect_near(false, 0, Some(healthy)));
        // With `protect_near == true`, automatic budget refusals stay capped at L2 (CARD_OVER_MOST).
        let mut p = Pressure::new();
        let mut frame = 1u64;
        for _ in 0..40 {
            p.step(
                PressureSampleInput {
                    refused: 1,
                    ram_held: false,
                    low_ram: false,
                    card_over: false,
                    card_over_budget: false,
                    protect_near: true,
                },
                frame,
            );
            frame += 1;
        }
        assert_eq!(p.level, CARD_OVER_MOST);
        // True DXGI over-budget reaches L4 (MOST_PRESSURE), then steps back cleanly when calm.
        for _ in 0..40 {
            p.step(
                PressureSampleInput {
                    refused: 0,
                    ram_held: false,
                    low_ram: false,
                    card_over: true,
                    card_over_budget: true,
                    protect_near: false,
                },
                frame,
            );
            frame += 1;
        }
        assert_eq!(p.level, MOST_PRESSURE);
        for _ in 0..120 {
            p.step(
                PressureSampleInput {
                    refused: 0,
                    ram_held: false,
                    low_ram: false,
                    card_over: false,
                    card_over_budget: false,
                    protect_near: true,
                },
                frame,
            );
            frame += 1;
        }
        assert_eq!(p.level, MOST_PRESSURE - 1);
    }

    #[test]
    fn refusals_held_by_the_pcs_memory_leave_the_nearest_textures_whole() {
        use super::{CARD_OVER_MOST, MOST_PRESSURE, Pressure, PressureSampleInput, adaptive_drop};
        let held = PressureSampleInput {
            refused: 1000,
            ram_held: true,
            low_ram: true,
            card_over: false,
            card_over_budget: false,
            protect_near: false,
        };
        let mut p = Pressure::new();
        for frame in 1..=200 {
            p.step(held, frame);
        }
        assert_eq!(p.level, CARD_OVER_MOST);
        assert_eq!(adaptive_drop(p.level, 3), 0);

        // True card over-budget still reaches MOST_PRESSURE, and low_ram holds near recovery.
        for frame in 201..=260 {
            p.step(PressureSampleInput { card_over: true, card_over_budget: true, ..held }, frame);
        }
        assert_eq!(p.level, MOST_PRESSURE);
        for frame in 261..=450 {
            p.step(
                PressureSampleInput {
                    refused: 0,
                    ram_held: false,
                    low_ram: true,
                    card_over: false,
                    card_over_budget: false,
                    protect_near: true,
                },
                frame,
            );
        }
        assert_eq!(p.level, MOST_PRESSURE);
        // Once RAM recovers, near mips recover cleanly.
        for frame in 451..=600 {
            p.step(
                PressureSampleInput {
                    refused: 0,
                    ram_held: false,
                    low_ram: false,
                    card_over: false,
                    card_over_budget: false,
                    protect_near: true,
                },
                frame,
            );
        }
        assert_eq!(p.level, MOST_PRESSURE - 1);
    }

    #[test]
    fn discrete_non_local_pressure_and_u128_growth_checks() {
        use super::{Snapshot, fits_growth};
        let local = Figures { budget: 16 << 30, system: 16 << 30, used: 12 << 30 }; // 75% local
        // Discrete GPU with 96% shared usage triggers non_local_tight & spill_pressure at >=75% local.
        let tight = Snapshot::from_parts(local, 16 << 30, (16u64 << 30) * 96 / 100, Some(false));
        assert!(tight.non_local_tight);
        assert!(tight.spill_pressure());
        assert!(tight.under_pressure());
        // Below 75% local: lets a copy cross 75% up to normal 80% cap.
        assert_eq!(tight.placement_cap(11 << 30, (16u64 << 30) / 10 * 8), (16u64 << 30) / 10 * 8);
        // Already at 75% local: caps at 75%.
        assert_eq!(tight.placement_cap(12 << 30, (16u64 << 30) / 10 * 8), 12 << 30);
        // UMA ignores non_local_tight.
        let uma = Snapshot::from_parts(local, 16 << 30, (16u64 << 30) * 98 / 100, Some(true));
        assert!(!uma.non_local_tight);
        // Zero budget is never under_pressure.
        let zero = Snapshot::from_parts(Figures { budget: 0, system: 0, used: 4 << 30 }, 0, 0, Some(false));
        assert!(!zero.under_pressure());
        // u128 fits_growth never wraps on huge bytes.
        assert!(!fits_growth(u64::MAX - 10, 20, 5, u64::MAX));
        assert!(fits_growth(4 << 30, 1 << 30, 512 << 20, 6 << 30));
    }

    #[test]
    fn driver_reserve_log_throttles_to_30s_and_computes_untracked_gap() {
        use super::{RESERVE_LOG_INTERVAL_MS, reserve_untracked_bytes, try_claim_reserve_log};
        let last = AtomicU64::new(0);
        assert_eq!(RESERVE_LOG_INTERVAL_MS, 30_000);
        assert!(!try_claim_reserve_log(&last, 0));
        assert!(!try_claim_reserve_log(&last, 29_999));
        assert!(try_claim_reserve_log(&last, 30_000));
        assert!(!try_claim_reserve_log(&last, 30_000));
        assert!(!try_claim_reserve_log(&last, 59_999));
        assert!(try_claim_reserve_log(&last, 60_000));
        assert!(try_claim_reserve_log(&last, 125_000));
        assert!(!try_claim_reserve_log(&last, 154_999));
        assert!(try_claim_reserve_log(&last, 155_000));

        assert_eq!(reserve_untracked_bytes(10_500 << 20, 9_000 << 20), 1_500 << 20);
        assert_eq!(reserve_untracked_bytes(8_000 << 20, 8_500 << 20), 0);
    }

    #[test]
    fn wave11_elastic_cap_amd_growth_feature_reserve_and_uma_64gb() {
        use super::{
            Figures, elastic_cap_for, feature_reserve_bytes, stays_under, uma_budget_cap_for,
        };
        // W11C-7b: 8 GiB unasked capped at min(budget - 384 MiB, 6400 MiB, target()).
        let f6 = Figures { budget: 5_152 << 20, system: 5_152 << 20, used: 0 };
        assert_eq!(elastic_cap_for(f6, 0), f6.target());
        let f8 = Figures { budget: 7_400 << 20, system: 7_400 << 20, used: 0 };
        assert_eq!(elastic_cap_for(f8, 0), 6_400 << 20);
        let f8_asked = Figures { budget: 7_400 << 20, system: 7_400 << 20, used: 0 };
        assert_eq!(elastic_cap_for(f8_asked, 7_400 << 20), f8_asked.target());
        let f12 = Figures { budget: 11_264 << 20, system: 11_264 << 20, used: 0 };
        assert_eq!(elastic_cap_for(f12, 0), f12.target());

        // W11C-7c: checked_add growth sum with PLACED_SINCE.
        assert!(stays_under(100, [70, 10, 15, 5]));
        assert!(!stays_under(100, [70, 10, 15, 6]));
        assert!(!stays_under(u64::MAX, [u64::MAX, 1, 0, 1]));

        // W11C-7d: stacked RR + FG + MFG reserve.
        assert_eq!(feature_reserve_bytes(false, 0), 0);
        assert_eq!(feature_reserve_bytes(true, 0), 512 << 20);
        assert_eq!(feature_reserve_bytes(false, 1), 512 << 20);
        assert_eq!(feature_reserve_bytes(true, 1), 1_024 << 20);
        assert_eq!(feature_reserve_bytes(true, 3), 1_280 << 20);
        assert_eq!(feature_reserve_bytes(true, 7), 1_280 << 20);

        // W11C-7i: clean-room 64 GB+ UMA Auto Mode tier.
        assert_eq!(uma_budget_cap_for(4 << 30, 32 << 30, 60 << 30, true), 20 << 30);
        assert_eq!(uma_budget_cap_for(24 << 30, 32 << 30, 40 << 30, true), 24 << 30);
        assert_eq!(uma_budget_cap_for(4 << 30, 16 << 30, 50 << 30, true), 15 << 30);
    }

    #[test]
    fn wddm_spill_guard_triggers_after_sustained_looks_with_cooldown_and_tier_bounds() {
        use super::{
            Figures, SPILL_SUSTAINED_LOOKS, SPILL_TRIM_COOLDOWN_LOOKS, WddmSpillAction,
            WddmSpillGuard,
        };
        let over = Figures { budget: 12 << 30, system: 12 << 30, used: (12 << 30) + 1 };
        let ok = Figures { budget: 12 << 30, system: 12 << 30, used: 10 << 30 };

        // Out-of-tier GPUs (<2 GiB or >17 GiB) are never tripped; 3 GiB (e.g. Laptop-970M 3,017 MiB) is eligible.
        let mut excluded = WddmSpillGuard::new();
        for dedicated in [1 << 30, 24 << 30] {
            for _ in 0..(SPILL_SUSTAINED_LOOKS + 5) {
                assert_eq!(excluded.observe(dedicated, over), WddmSpillAction::default());
            }
        }
        let mut low3 = WddmSpillGuard::new();
        for _ in 1..SPILL_SUSTAINED_LOOKS {
            assert!(!low3.observe(3 << 30, over).trim);
        }
        assert!(low3.observe(3 << 30, over).trim);

        let mut g = WddmSpillGuard::new();
        for i in 1..SPILL_SUSTAINED_LOOKS {
            let a = g.observe(12 << 30, over);
            assert_eq!(a, WddmSpillAction { warn: false, trim: false, sustained: i });
        }
        // 12th look warns once and triggers first-step (`Tight`) trim.
        assert_eq!(
            g.observe(12 << 30, over),
            WddmSpillAction { warn: true, trim: true, sustained: SPILL_SUSTAINED_LOOKS }
        );
        assert_eq!(g.trim_streak, 1);
        assert_eq!(
            super::spill_trim_mip_level(crate::commit_pressure::CommitPressure::Normal, g.trim_streak, false),
            crate::commit_pressure::CommitPressure::Tight
        );
        assert_eq!(
            super::spill_trim_mip_level(crate::commit_pressure::CommitPressure::Critical, g.trim_streak, false),
            crate::commit_pressure::CommitPressure::Critical
        );
        assert_eq!(
            super::spill_trim_mip_level(crate::commit_pressure::CommitPressure::Normal, g.trim_streak, true),
            crate::commit_pressure::CommitPressure::Critical
        );
        // Cooldown suppresses trim for 30 looks, then escalates to `Critical` without re-warning.
        for _ in 0..SPILL_TRIM_COOLDOWN_LOOKS {
            let a = g.observe(12 << 30, over);
            assert!(!a.warn && !a.trim);
            assert_eq!(g.trim_streak, 1);
        }
        let again = g.observe(12 << 30, over);
        assert!(!again.warn && again.trim);
        assert_eq!(g.trim_streak, 2);
        assert_eq!(
            super::spill_trim_mip_level(crate::commit_pressure::CommitPressure::Normal, g.trim_streak, false),
            crate::commit_pressure::CommitPressure::Critical
        );

        // Dropping back under budget resets both streak and escalation stage.
        assert_eq!(g.observe(12 << 30, ok), WddmSpillAction::default());
        assert_eq!(g.trim_streak, 0);
        assert_eq!(g.observe(12 << 30, over).sustained, 1);
    }

    #[test]
    fn look_admit_charges_exact_sample_and_respects_pending_bytes() {
        use super::{Figures, Look, Snapshot};
        const GB: u64 = 1 << 30;
        const MB: u64 = 1 << 20;
        let snap = Snapshot::from_parts(
            Figures { budget: 16 * GB, system: 16 * GB, used: 10 * GB },
            16 * GB,
            15 * GB,
            Some(false),
        );
        let mut l = Look {
            frame: 1,
            at: None,
            figures: Some(snap),
            heaps: 0,
            placed: 0,
            sample_gen: 1,
            seen_budget_epoch: 0,
            non_local_spill: super::NonLocalSpillLatch::new(),
            falls: super::Falls::new(),
        };
        let normal_cap = 12 * GB;
        // 2 GiB remaining before 12 GiB cap.
        assert!(l.admit_copy(1 * GB, 0, 0, normal_cap));
        assert_eq!(l.placed, 1 * GB);
        // 512 MiB pending card leaves only 512 MiB room.
        assert!(!l.admit_copy(768 * MB, 512 * MB, 0, normal_cap));
        assert!(l.admit_copy(512 * MB, 512 * MB, 0, normal_cap));
        assert_eq!(l.placed, 1 * GB + 512 * MB);
        // Overflow rejected safely without mutating `placed`.
        assert!(!l.admit_copy(u64::MAX, 0, 0, normal_cap));
        assert_eq!(l.placed, 1 * GB + 512 * MB);
    }

    #[test]
    fn empty_block_ceiling_respects_half_room_floor_cap_and_commit_pressure() {
        use super::{EMPTY_BLOCK_MOST, Figures, empty_block_ceiling};
        use crate::commit_pressure::CommitPressure;
        const GB: u64 = 1 << 30;
        const MB: u64 = 1 << 20;
        const BLK: u64 = 32 * MB;

        // 8 GB tier (< 9 GiB): caps retained empty blocks at 64 MiB under 85% of target
        // and drops immediately to 0 once used >= 85% of target (`NS3-2.3` eat-back fix).
        let f8 = Figures { budget: 8 * GB, system: 8 * GB, used: 5 * GB };
        let expected = ((f8.target() - 5 * GB) / 2).clamp(2 * BLK, 64 * MB);
        assert_eq!(empty_block_ceiling(Some(f8), 0, BLK, CommitPressure::Normal), expected);
        // Kept empty blocks do not shrink their own ceiling while under 85% of target.
        let f8_with = Figures { budget: 8 * GB, system: 8 * GB, used: 5 * GB + expected };
        assert_eq!(empty_block_ceiling(Some(f8_with), expected, BLK, CommitPressure::Normal), expected);
        // At >= 85% of target on 8 GB GPUs, empty-block retention drops to 0.
        let f8_85 = Figures { budget: 8 * GB, system: 8 * GB, used: (f8.target() * 85) / 100 + MB };
        assert_eq!(empty_block_ceiling(Some(f8_85), 0, BLK, CommitPressure::Normal), 0);
        // 9..=12 GiB cards cap retained empty heaps at 256 MiB; >= 16 GiB caps at 1 GiB.
        let f12 = Figures { budget: 12 * GB, system: 12 * GB, used: 4 * GB };
        assert_eq!(empty_block_ceiling(Some(f12), 0, BLK, CommitPressure::Normal), 256 * MB);
        let f16 = Figures { budget: 16 * GB, system: 16 * GB, used: 4 * GB };
        assert_eq!(empty_block_ceiling(Some(f16), 0, BLK, CommitPressure::Normal), EMPTY_BLOCK_MOST);
        // Reaching or exceeding VRAM target drops empty-block retention to 0 immediately.
        let f8_over = Figures { budget: 8 * GB, system: 8 * GB, used: 8 * GB };
        assert_eq!(empty_block_ceiling(Some(f8_over), 0, BLK, CommitPressure::Normal), 0);
        // Tight or Critical OS commit trims ceiling to 0 immediately.
        assert_eq!(empty_block_ceiling(Some(f16), 0, BLK, CommitPressure::Tight), 0);
        assert_eq!(empty_block_ceiling(Some(f16), 0, BLK, CommitPressure::Critical), 0);
    }

    #[test]
    fn empty_block_ceiling_ultra_low_vram_caps_at_one_block_and_drops_at_75pct() {
        use super::{Figures, empty_block_ceiling};
        use crate::commit_pressure::CommitPressure;
        const MB: u64 = 1 << 20;
        const BLK: u64 = 32 * MB;

        // GTX 970M (2,564 MiB budget, target = 2,308 MiB, 75% of target = 1,731 MiB).
        let budget = 2_564 * MB;
        let target = Figures { budget, system: budget, used: 0 }.target();
        assert_eq!(target, 2_308 * MB);
        let under_75 = Figures { budget, system: budget, used: 1_730 * MB };
        let at_75 = Figures { budget, system: budget, used: 1_731 * MB };
        let low = Figures { budget, system: budget, used: 512 * MB };
        assert_eq!(empty_block_ceiling(Some(low), 0, BLK, CommitPressure::Normal), BLK);
        assert_eq!(empty_block_ceiling(Some(under_75), 0, BLK, CommitPressure::Normal), BLK);
        assert_eq!(empty_block_ceiling(Some(at_75), 0, BLK, CommitPressure::Normal), 0);
        assert_eq!(empty_block_ceiling(Some(low), 0, BLK, CommitPressure::Tight), 0);

        // Exact 4,608 MiB boundary uses ultra-low tier; 4,609 MiB uses tight <9 GiB tier (64 MiB cap).
        let b_edge = 4_608 * MB;
        let f_edge = Figures { budget: b_edge, system: b_edge, used: 512 * MB };
        assert_eq!(empty_block_ceiling(Some(f_edge), 0, BLK, CommitPressure::Normal), BLK);
        let b_above = 4_609 * MB;
        let f_above = Figures { budget: b_above, system: b_above, used: 512 * MB };
        assert_eq!(empty_block_ceiling(Some(f_above), 0, BLK, CommitPressure::Normal), 64 * MB);
    }

    #[test]
    fn alias_mode_uav_and_live_commit_headroom_gate() {
        use super::{
            AliasMode, SHARE_COMMIT_UNDER, commit_needs_share_for, commit_triggers_share,
            live_commit_headroom, over_share_pct, parse_alias_mode, test_commit_headroom,
        };
        const GB: u64 = 1 << 30;

        assert_eq!(parse_alias_mode(Some("uav")), Some(AliasMode::Uav));
        assert_eq!(parse_alias_mode(Some(" UAV ")), Some(AliasMode::Uav));
        assert_eq!(parse_alias_mode(Some("textures")), Some(AliasMode::Textures));
        assert_eq!(parse_alias_mode(Some("buffers")), Some(AliasMode::Buffers));
        assert_eq!(parse_alias_mode(Some("0")), Some(AliasMode::Off));
        assert_eq!(parse_alias_mode(Some("1")), Some(AliasMode::All));
        assert_eq!(parse_alias_mode(Some("auto")), None);

        // < 3 GiB live commit headroom triggers unconditional sharing on native Windows.
        assert!(commit_triggers_share(None, false, Some(SHARE_COMMIT_UNDER - 1)));
        assert!(!commit_triggers_share(None, false, Some(SHARE_COMMIT_UNDER)));
        // Wine or explicit LARP_ALIAS_SHARE=0 never share via commit headroom.
        assert!(!commit_triggers_share(None, true, Some(0)));
        assert!(!commit_triggers_share(Some(AliasMode::Off), false, Some(0)));

        // > 50% of live commit headroom triggers pool sharing; <= 50% does not.
        assert!(!commit_needs_share_for(None, false, 2 * GB, Some(4 * GB)));
        assert!(commit_needs_share_for(None, false, 2 * GB + 1, Some(4 * GB)));
        assert!(!commit_needs_share_for(None, false, 5 * GB, Some(24 * GB)));
        assert!(!commit_needs_share_for(None, true, 10 * GB, Some(4 * GB)));
        assert!(!commit_needs_share_for(Some(AliasMode::Off), false, 10 * GB, Some(1 * GB)));

        assert!(over_share_pct(u64::MAX, u64::MAX, 50));
        assert!(!over_share_pct(0, 0, 50));

        // Scoped test override cleanly sets and restores live_commit_headroom.
        {
            let _guard = test_commit_headroom(2 * GB);
            assert_eq!(live_commit_headroom(), Some(2 * GB));
        }
    }

    #[test]
    fn tight_trim_guard_triggers_at_92pct_with_hysteresis_and_cooldown() {
        use super::{
            Figures, SPILL_SUSTAINED_LOOKS, SPILL_TIGHT_COOLDOWN_LOOKS, TightTrimGuard,
        };
        const SYS: u64 = 16 << 30;
        let fig = |pct: u64| Figures {
            budget: SYS,
            system: SYS,
            used: (u128::from(SYS) * u128::from(pct) / 100) as u64,
        };
        let fig_92_exact = Figures {
            budget: SYS,
            system: SYS,
            used: (u128::from(SYS) * 92 / 100) as u64,
        };

        // Out-of-tier GPUs (<2 GiB or >17 GiB) and zero budget never fire; 3 GiB (e.g. Laptop-970M) is eligible.
        let mut g = TightTrimGuard::new();
        for dedicated in [1 << 30, 24 << 30] {
            for _ in 0..(SPILL_SUSTAINED_LOOKS + 4) {
                assert!(!g.observe(dedicated, fig(95)));
            }
        }
        let mut low3 = TightTrimGuard::new();
        for _ in 1..SPILL_SUSTAINED_LOOKS {
            assert!(!low3.observe(3 << 30, fig(95)));
        }
        assert!(low3.observe(3 << 30, fig(95)));
        assert!(!g.observe(16 << 30, Figures { budget: 0, system: 0, used: 1 }));

        // 91% never triggers.
        for _ in 0..(SPILL_SUSTAINED_LOOKS + 4) {
            assert!(!g.observe(16 << 30, fig(91)));
        }

        // Exact 92% triggers on the sustained threshold look.
        for _ in 1..SPILL_SUSTAINED_LOOKS {
            assert!(!g.observe(16 << 30, fig_92_exact));
        }
        assert!(g.observe(16 << 30, fig_92_exact));
        assert_eq!(g.cooldown, SPILL_TIGHT_COOLDOWN_LOOKS);

        // Deadband `[88%, 92%)` resets streak and holds cooldown (no premature decay).
        assert!(!g.observe(16 << 30, fig(90)));
        assert_eq!(g.streak, 0);
        assert_eq!(g.cooldown, SPILL_TIGHT_COOLDOWN_LOOKS);

        // Sustained 92%+ counts down the full cooldown before re-firing.
        for _ in 1..SPILL_SUSTAINED_LOOKS {
            assert!(!g.observe(16 << 30, fig_92_exact));
        }
        for _ in 0..SPILL_TIGHT_COOLDOWN_LOOKS {
            assert!(!g.observe(16 << 30, fig_92_exact));
        }
        assert!(g.observe(16 << 30, fig_92_exact));

        // Dropping below 88% resets streak and decays cooldown.
        let cd_before = g.cooldown;
        assert!(!g.observe(16 << 30, fig(87)));
        assert_eq!(g.streak, 0);
        assert_eq!(g.cooldown, cd_before - 1);

        // Huge `system` value computes 92%/88% via u128 without overflow.
        let mut huge = TightTrimGuard::new();
        let huge_fig = Figures { budget: u64::MAX, system: u64::MAX, used: u64::MAX };
        for _ in 1..SPILL_SUSTAINED_LOOKS {
            assert!(!huge.observe(12 << 30, huge_fig));
        }
        assert!(huge.observe(12 << 30, huge_fig));
    }

    #[test]
    fn effective_own_budget_falls_back_only_on_discrete_zero_budget() {
        assert_eq!(super::effective_own_budget(0, 12 << 30, Some(false)), 12 << 30);
        assert_eq!(super::effective_own_budget(0, 12 << 30, Some(true)), 0);
        assert_eq!(super::effective_own_budget(0, 12 << 30, None), 0);
        assert_eq!(super::effective_own_budget(8 << 30, 12 << 30, Some(false)), 8 << 30);
    }

    #[test]
    fn d3dkmt_querystatistics_abi_and_aperture_hysteresis() {
        assert_eq!(std::mem::size_of::<super::D3dkmtQueryStatistics>(), 808);
        assert_eq!(std::mem::offset_of!(super::D3dkmtQueryStatistics, luid_low), 4);
        assert_eq!(std::mem::offset_of!(super::D3dkmtQueryStatistics, h_process), 16);
        assert_eq!(std::mem::offset_of!(super::D3dkmtQueryStatistics, result), 24);
        assert_eq!(std::mem::offset_of!(super::D3dkmtQueryStatistics, segment_id), 800);

        let limit = 2u64 << 30;
        assert!(!super::aperture_tight_update(false, limit * 80 / 100, limit, 80));
        assert!(super::aperture_tight_update(false, limit * 81 / 100, limit, 80));
        assert!(super::aperture_tight_update(true, limit * 71 / 100, limit, 80));
        assert!(!super::aperture_tight_update(true, limit * 70 / 100, limit, 80));
        assert!(!super::aperture_tight_update(false, limit, limit, 0));
        assert!(!super::aperture_tight_update(false, limit, 0, 80));
    }

    #[test]
    fn budget_window_paging_shed_bounce_expiry_and_rt_off_share_guard() {
        let mut w = super::BudgetWindow::EMPTY;
        w.record(Figures { budget: 10 << 30, system: 10 << 30, used: (10 << 30) + 1 });
        assert_eq!(w.samples, 1);
        assert_eq!(w.over_target, 1);
        assert_eq!(w.at_budget, 1);
        assert_eq!(w.min_headroom_mb, Some(-1)); // 1-byte overrun stays negative
        let taken = w.take();
        assert_eq!(taken.samples, 1);
        assert_eq!(w, super::BudgetWindow::EMPTY);

        let f_over = Figures { budget: 10 << 30, system: 10 << 30, used: 10 << 30 };
        let f_under = Figures { budget: 10 << 30, system: 10 << 30, used: 4 << 30 };
        assert!(super::sheds_for_stall(true, true, Some(f_over)));
        assert!(!super::sheds_for_stall(false, true, Some(f_over)));
        assert!(!super::sheds_for_stall(true, false, Some(f_over)));
        assert!(!super::sheds_for_stall(true, true, Some(f_under)));

        // `02-larpcity #708`: bounces expire only after a full quiet interval at level 0.
        let mut p = super::Pressure::new();
        p.bounces = 2;
        let mut frame = 1u64;
        let calm = super::PressureSampleInput {
            refused: 0,
            ram_held: false,
            low_ram: false,
            card_over: false,
            card_over_budget: false,
            protect_near: false,
        };
        for _ in 0..(super::LOWER_FRAMES - 1) {
            assert!(p.step(calm, frame).is_none());
            frame += 1;
        }
        assert_eq!(p.bounces, 2);
        assert!(p.step(calm, frame).is_none());
        assert_eq!(p.bounces, 0);

        // `09-darner 4a8a3193`: disable auto alias_share on <10 GiB when RT is off.
        assert!(!super::budget_triggers_share_for(6 << 30, false, false, 0, false, true));
        assert!(super::budget_triggers_share_for(6 << 30, false, false, 0, false, false));
        assert!(super::budget_triggers_share_for(6 << 30, false, true, 0, false, true));
    }

    #[test]
    fn pace_recovers_by_wall_clock_and_clamps_stall_frames() {
        use super::{PACE_MOST, Pace, Pressure, PressureSampleInput};

        let mut pace = Pace::NEW;
        assert_eq!(pace.frame(0), 0);
        // 25 FPS = 40,000 us/frame => 2.4 sixtieths/frame -> [2, 2, 3, 2, 3] (sum = 12 = 0.2 s).
        let got: Vec<u32> = (1..=5).map(|i| pace.frame(i * 40_000)).collect();
        assert_eq!(got, vec![2, 2, 3, 2, 3]);
        // Stall of 2 s clamps to PACE_MOST (6) and drops fractional remainder.
        assert_eq!(pace.frame(200_000 + 2_000_000), PACE_MOST as u32);
        assert_eq!(pace.rest, 0);
        // 60 FPS = 16,667 us/frame -> 1 sixtieth.
        assert_eq!(pace.frame(2_200_000 + 16_667), 1);

        // 120 FPS = 8,333 us/frame accumulates sub-1/60s carry instead of forcing >=1/frame.
        let mut pace120 = Pace::NEW;
        assert_eq!(pace120.frame(0), 0);
        assert_eq!(pace120.frame(8_333), 0);
        assert_eq!(pace120.frame(16_666), 0);
        assert_eq!(pace120.frame(24_999), 1);

        // Full recovery at 25 FPS completes in ~7.5 s (~188 elapsed intervals), not 450 frames (18 s).
        let hot = PressureSampleInput {
            refused: 0,
            ram_held: false,
            low_ram: false,
            card_over: true,
            card_over_budget: false,
            protect_near: false,
        };
        let calm = PressureSampleInput { card_over: false, ..hot };
        let mut p = Pressure::new();
        let mut frame = 1u64;
        for _ in 0..8 {
            p.step_paced(hot, frame, 1);
            frame += 1;
        }
        assert_eq!(p.level, 1);
        let mut now_us = 0u64;
        let mut calm_frames = 0u32;
        while p.level > 0 && calm_frames < 250 {
            let units = p.pace.frame(now_us);
            p.step_paced(calm, frame, units);
            frame += 1;
            calm_frames += 1;
            now_us += 40_000;
        }
        assert_eq!(p.level, 0);
        assert!(
            (187..=190).contains(&calm_frames),
            "expected ~7.5s recovery at 25 FPS, got {calm_frames} frames"
        );

        // Full recovery at 120 FPS (8,333 us/frame) also takes ~7.5 s (~901 elapsed intervals,
        // 902 calls incl. initial seed), not ~450 frames (3.75 s).
        let mut p120 = Pressure::new();
        let mut frame120 = 1u64;
        for _ in 0..8 {
            p120.step_paced(hot, frame120, 1);
            frame120 += 1;
        }
        assert_eq!(p120.level, 1);
        let mut now120_us = 0u64;
        let mut calm120_frames = 0u32;
        while p120.level > 0 && calm120_frames < 1000 {
            let units = p120.pace.frame(now120_us);
            p120.step_paced(calm, frame120, units);
            frame120 += 1;
            calm120_frames += 1;
            now120_us += 8_333;
        }
        assert_eq!(p120.level, 0);
        assert!(
            (900..=904).contains(&calm120_frames),
            "expected ~7.5s recovery at 120 FPS, got {calm120_frames} frames"
        );
    }

    #[test]
    fn budget_hold_caps_wddm_inflation_ignores_short_unfocused_and_extreme_dips_and_expires() {
        use super::{BUDGET_HOLD_ULTRA_LOW_CEILING, BudgetHold, budget_hold_floor};
        use std::time::{Duration, Instant};

        const MIB: u64 = 1 << 20;
        let start = Instant::now();
        let at = |s: u64| start + Duration::from_secs(s);
        let hold = Duration::from_secs(1800);
        let ded16 = 16_384 * MIB;
        let ded8 = 8_192 * MIB;
        let ded6 = 6_144 * MIB;
        let ded3 = 3_072 * MIB;

        // Floor guards non-ultra-low cards from latching below 4,608 MiB while keeping 3 GB normal.
        assert_eq!(budget_hold_floor(0), 0);
        assert_eq!(budget_hold_floor(ded3), ded3 * 60 / 100);
        assert!(budget_hold_floor(ded6) > BUDGET_HOLD_ULTRA_LOW_CEILING);
        assert!(budget_hold_floor(ded8) > BUDGET_HOLD_ULTRA_LOW_CEILING);

        // Sustained drop on 16 GB holds later WDDM inflation down, then expires after `hold`.
        let mut b = BudgetHold::new();
        assert_eq!(b.step(15_209 * MIB, ded16, true, at(0), hold), 15_209 * MIB);
        assert_eq!(b.step(12_020 * MIB, ded16, true, at(10), hold), 12_020 * MIB);
        assert_eq!(b.step(12_020 * MIB, ded16, true, at(20), hold), 12_020 * MIB);
        assert_eq!(b.step(12_460 * MIB, ded16, true, at(41), hold), 12_020 * MIB);
        assert_eq!(b.step(13_806 * MIB, ded16, true, at(300), hold), 12_020 * MIB);
        assert_eq!(b.step(13_806 * MIB, ded16, true, at(1841), hold), 12_460 * MIB);
        assert_eq!(b.step(13_806 * MIB, ded16, true, at(2100), hold), 13_806 * MIB);

        // Short focused dip (5 s) is forgotten.
        let mut b = BudgetHold::new();
        for (s, sys) in [(0, 12_000), (5, 10_000), (10, 12_000), (25, 12_000)] {
            b.step(sys * MIB, ded16, true, at(s), hold);
        }
        assert_eq!(b.step(12_100 * MIB, ded16, true, at(30), hold), 12_000 * MIB);

        // Unfocused (Alt-Tab) budget cuts apply live but are never latched.
        for s in 40..400 {
            assert!(b.step(4_000 * MIB, ded16, false, at(s), hold) <= 4_000 * MIB);
        }
        assert_eq!(b.step(12_100 * MIB, ded16, true, at(400), hold), 12_000 * MIB);

        // Extreme focused desktop dip on 8 GB (e.g. 6,950 -> 3,469 MiB for 25 s) applies live
        // while reported, then snaps straight back to normal without latching for 30 min.
        let mut b = BudgetHold::new();
        assert_eq!(b.step(6_950 * MIB, ded8, true, at(0), hold), 6_950 * MIB);
        assert_eq!(b.step(3_469 * MIB, ded8, true, at(20), hold), 3_469 * MIB);
        assert_eq!(b.step(3_469 * MIB, ded8, true, at(45), hold), 3_469 * MIB);
        assert_eq!(b.step(6_928 * MIB, ded8, true, at(46), hold), 6_928 * MIB);
        assert_eq!(b.step(7_123 * MIB, ded8, true, at(70), hold), 6_928 * MIB);
    }

    #[test]
    fn tier_budget_ready_gates_boot_dips_without_stalling_3gb_gpus() {
        use super::{TIER_BUDGET_READY_TIMEOUT, tier_budget_ready_for};
        use std::time::Duration;

        const MIB: u64 = 1 << 20;
        let ded8 = 8_192 * MIB;
        let ded6 = 6_144 * MIB;
        let ded3 = 3_072 * MIB; // GTX 970M 3 GB

        // Zero system budget never latches.
        assert!(!tier_budget_ready_for(0, ded8, Duration::ZERO));
        assert!(!tier_budget_ready_for(0, ded3, Duration::from_secs(60)));
        // 8 GB transiently dipped to 3.7 GB blocks tier latching until recovery or timeout.
        assert!(!tier_budget_ready_for(3_700 * MIB, ded8, Duration::ZERO));
        assert!(!tier_budget_ready_for(3_700 * MIB, ded8, TIER_BUDGET_READY_TIMEOUT - Duration::from_millis(1)));
        assert!(tier_budget_ready_for(3_700 * MIB, ded8, TIER_BUDGET_READY_TIMEOUT));
        // 8 GB normal 6.8 GB latches immediately.
        assert!(tier_budget_ready_for(6_800 * MIB, ded8, Duration::ZERO));
        // 6 GB dipped to 3.7 GB waits; normal 5.0 GB latches immediately.
        assert!(!tier_budget_ready_for(3_700 * MIB, ded6, Duration::ZERO));
        assert!(tier_budget_ready_for(5_000 * MIB, ded6, Duration::ZERO));
        // Real 3 GB GTX 970M at 2.5 GB (and <= 4,608 MiB cards) latches immediately.
        assert!(tier_budget_ready_for(2_560 * MIB, ded3, Duration::ZERO));
        assert!(tier_budget_ready_for(4_000 * MIB, 4_608 * MIB, Duration::ZERO));
        // Unknown dedicated memory with non-zero budget latches immediately.
        assert!(tier_budget_ready_for(3_700 * MIB, 0, Duration::ZERO));
    }

    #[test]
    fn fsr_fg_skips_dlssg_headroom_reserve_while_dlss_and_skodar_keep_it() {
        use super::{feature_reserve_bytes, fg_generated_each_for};
        use crate::dlssfg::Generator;

        // FSR FG running, paused, or pre-first-present returns 0 (no 512–768 MiB reserve).
        assert_eq!(fg_generated_each_for(1, Some(Generator::Fsr), 1, false, false, 0), 0);
        assert_eq!(fg_generated_each_for(0, Some(Generator::Fsr), 1, false, false, 0), 0);
        assert_eq!(fg_generated_each_for(0, None, 1, false, false, 0), 0);
        assert_eq!(feature_reserve_bytes(false, fg_generated_each_for(1, Some(Generator::Fsr), 1, false, false, 0)), 0);
        // Switching mid-run from FSR to DLSS or Skodar reserves headroom for next present.
        assert_eq!(fg_generated_each_for(1, Some(Generator::Fsr), 1, true, false, 0), 1);
        assert_eq!(fg_generated_each_for(1, Some(Generator::Fsr), 2, false, true, 0), 2);
        // DLSS-G and Skodar keep full reserve across active, paused, and pre-first-present states.
        assert_eq!(fg_generated_each_for(1, Some(Generator::Dlss), 1, true, false, 0), 1);
        assert_eq!(fg_generated_each_for(0, Some(Generator::Dlss), 1, true, false, 0), 1);
        assert_eq!(fg_generated_each_for(0, None, 3, true, false, 0), 3);
        assert_eq!(fg_generated_each_for(0, None, 1, false, true, 0), 1);
        assert_eq!(
            feature_reserve_bytes(false, fg_generated_each_for(1, Some(Generator::Dlss), 1, true, false, 0)),
            512 << 20
        );
        // Non-FSR generators retain their existing reserve while running, and XeFG is untouched.
        assert_eq!(fg_generated_each_for(1, Some(Generator::Mvfg), 1, false, false, 0), 1);
        assert_eq!(fg_generated_each_for(1, Some(Generator::Fsr), 1, false, false, 2), 2);
    }

    #[test]
    fn room_look_subtracts_empty_spare_net_of_pending_and_splits_75pct_pressure() {
        use super::{Figures, LocalSharedPressure, PRESSURE_75_CALM_STREAK, Snapshot, room_look_bytes};

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let f = Figures { budget: 10 * GIB, system: 10 * GIB, used: 7 * GIB };
        let target = f.target();
        assert_eq!(room_look_bytes(f, 0, 0), Some(target - 7 * GIB));
        // 512 MiB idle spare minus 128 MiB pending admitted gives 384 MiB credit.
        assert_eq!(
            room_look_bytes(f, 512 * MIB, 128 * MIB),
            Some(target - (7 * GIB - 384 * MIB))
        );
        // Pending > empty_spare clamps credit at 0 (never underflows or adds negative credit).
        assert_eq!(room_look_bytes(f, 128 * MIB, 512 * MIB), Some(target - 7 * GIB));
        assert_eq!(room_look_bytes(Figures { budget: 0, system: 0, used: 100 }, 512 * MIB, 0), None);

        let mut p = LocalSharedPressure::default();
        // Local 76%, shared 40% -> only local_over_75.
        let s_loc = Snapshot::from_parts(
            Figures { budget: 10 * GIB, system: 10 * GIB, used: 76 * GIB / 10 },
            16 * GIB,
            4 * GIB,
            Some(false),
        );
        assert_eq!(p.observe(s_loc), (true, false));
        // Discrete shared 76%, local 50% -> latches shared_over_75 too.
        let s_sh = Snapshot::from_parts(
            Figures { budget: 10 * GIB, system: 10 * GIB, used: 5 * GIB },
            16 * GIB,
            76 * 16 * GIB / 100,
            Some(false),
        );
        assert_eq!(p.observe(s_sh), (true, true));
        // Deadband 72% stays latched and resets calm streak.
        let s_dead = Snapshot::from_parts(
            Figures { budget: 10 * GIB, system: 10 * GIB, used: 72 * GIB / 10 },
            16 * GIB,
            72 * 16 * GIB / 100,
            Some(false),
        );
        assert_eq!(p.observe(s_dead), (true, true));
        // Calm <70% clears only after PRESSURE_75_CALM_STREAK consecutive looks.
        let s_calm = Snapshot::from_parts(
            Figures { budget: 10 * GIB, system: 10 * GIB, used: 6 * GIB },
            16 * GIB,
            6 * 16 * GIB / 10,
            Some(false),
        );
        for _ in 0..(PRESSURE_75_CALM_STREAK - 1) {
            assert_eq!(p.observe(s_calm), (true, true));
        }
        assert_eq!(p.observe(s_calm), (false, false));
    }

    #[test]
    fn free_wanted_eviction_cushion_caps_small_overshoot() {
        use super::Figures;
        const MIB: u64 = 1 << 20;
        let f_8g = Figures {
            budget: 8192 * MIB,
            system: 8192 * MIB,
            used: 7700 * MIB,
        };
        let target = f_8g.target();
        let most = f_8g.most();
        let expected_target = 8192 * MIB - (8192 * MIB) / 10;
        let expected_most = 8192 * MIB - (8192 * MIB - expected_target) / 2;
        assert_eq!(target, expected_target);
        assert_eq!(most, expected_most);
        let cushion = 256 * MIB;
        // Slightly above target with aim <= most + cushion -> capped to `cushion`.
        let small_over = Figures {
            budget: 8192 * MIB,
            system: 8192 * MIB,
            used: target + 128 * MIB,
        };
        assert!(!small_over.short());
        assert_eq!(small_over.free_wanted(cushion), cushion);
        // Past `most` -> asks full excess above `target()` so whole heaps drain.
        let high_over = Figures {
            budget: 8192 * MIB,
            system: 8192 * MIB,
            used: most + 256 * MIB,
        };
        assert!(high_over.short());
        assert!(high_over.free_wanted(cushion) > cushion);
        // Well below target -> 0.
        let calm = Figures {
            budget: 8192 * MIB,
            system: 8192 * MIB,
            used: target - 1024 * MIB,
        };
        assert!(!calm.short());
        assert_eq!(calm.free_wanted(cushion), 0);
    }

    #[test]
    fn uma_gpu_textures_guard_and_pdh_vram_neighbour_filter() {
        use super::{
            VRAM_NEIGHBOUR_MIN_MB, filter_vram_neighbours, gpu_textures_use_os_ram_for,
            parse_pdh_gpu_process_pid,
        };
        assert!(gpu_textures_use_os_ram_for(true, false));
        assert!(!gpu_textures_use_os_ram_for(true, true));
        assert!(!gpu_textures_use_os_ram_for(false, false));
        assert!(!gpu_textures_use_os_ram_for(false, true));

        assert_eq!(parse_pdh_gpu_process_pid("pid_1234_luid_0x00000000_0x0001_phys_0"), Some(1234));
        assert_eq!(parse_pdh_gpu_process_pid("pid_42"), Some(42));
        assert_eq!(parse_pdh_gpu_process_pid("_Total"), None);

        let mib = 1u64 << 20;
        let samples = vec![
            (999, 500 * mib),   // self_pid
            (100, 120 * mib),   // below 200 MiB
            (200, 150 * mib),   // split across 2 LUIDs -> 250 MiB total
            (200, 100 * mib),
            (300, 600 * mib),
        ];
        assert_eq!(
            filter_vram_neighbours(&samples, 999, VRAM_NEIGHBOUR_MIN_MB),
            vec![(300, 600 * mib), (200, 250 * mib)]
        );
    }

    #[test]
    fn non_local_spill_latch_gates_discrete_sub_10gib_with_hysteresis_and_uma_exclusion() {
        use super::{
            Figures, NON_LOCAL_SPILL_HOLD_MS, NON_LOCAL_SPILL_OFF_BYTES, NON_LOCAL_SPILL_ON_BYTES,
            NonLocalSpillLatch, Snapshot,
        };
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Discrete >= 10 GiB (both local.budget and dedicated) never latches.
        let mut high = NonLocalSpillLatch::new();
        assert_eq!(high.observe(true, 10 * GIB, 10 * GIB, 2 * GIB, 0), (false, false));
        assert_eq!(high.observe(true, 16 * GIB, 16 * GIB, 4 * GIB, 5_000), (false, false));
        assert_eq!(high.latches, 0);

        // UMA (`discrete = false`) and zero budget are strictly excluded even with huge non_local_used.
        let mut uma = NonLocalSpillLatch::new();
        assert_eq!(uma.observe(false, 8 * GIB, 8 * GIB, 2 * GIB, 0), (false, false));
        assert_eq!(uma.observe(true, 0, 8 * GIB, 2 * GIB, 5_000), (false, false));
        assert_eq!(uma.latches, 0);

        // Discrete < 10 GiB: single transient spike < HOLD_MS is rejected; sustained >= ON for
        // HOLD_MS latches ON, holds inside (864, 1,152), releases at <= 864 MiB.
        let mut low = NonLocalSpillLatch::new();
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES - 1, 0), (false, false));
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES, 100), (false, false));
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES, 100 + NON_LOCAL_SPILL_HOLD_MS - 1), (false, false));
        // Brief dip below ON resets the hold timer.
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES - MIB, 100 + NON_LOCAL_SPILL_HOLD_MS), (false, false));
        assert_eq!(low.latches, 0);
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES, 3_000), (false, false));
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES, 3_000 + NON_LOCAL_SPILL_HOLD_MS), (true, true));
        assert_eq!(low.latches, 1);
        // Deadband holds latched ON with zero extra latch transitions.
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES - MIB, 6_000), (true, false));
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_OFF_BYTES + 1, 7_000), (true, false));
        assert_eq!(low.latches, 1);
        // Releases OFF at <= 864 MiB.
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_OFF_BYTES, 8_000), (false, true));
        assert_eq!(low.latches, 1);
        // Re-latching requires sustained HOLD_MS and increments counter.
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES + MIB, 9_000), (false, false));
        assert_eq!(low.observe(true, 8 * GIB, 8 * GIB, NON_LOCAL_SPILL_ON_BYTES + MIB, 9_000 + NON_LOCAL_SPILL_HOLD_MS), (true, true));
        assert_eq!(low.latches, 2);
        // Budget rising >= 10 GiB on a >= 10 GiB card immediately clears the latch.
        assert_eq!(low.observe(true, 12 * GIB, 12 * GIB, NON_LOCAL_SPILL_ON_BYTES + MIB, 12_000), (false, true));

        // Simulated --card-budget < 10 GiB on a 12 GiB discrete card also engages the latch after HOLD_MS.
        let mut capped = NonLocalSpillLatch::new();
        assert_eq!(capped.observe(true, 8 * GIB, 12 * GIB, NON_LOCAL_SPILL_ON_BYTES, 0), (false, false));
        assert_eq!(capped.observe(true, 8 * GIB, 12 * GIB, NON_LOCAL_SPILL_ON_BYTES, NON_LOCAL_SPILL_HOLD_MS), (true, true));

        // Snapshot::spill_pressure / under_pressure propagate the latch on discrete only.
        let local_calm = Figures { budget: 8 * GIB, system: 8 * GIB, used: 4 * GIB };
        let latched_snap = Snapshot::from_parts_with_spill(
            local_calm,
            16 * GIB,
            NON_LOCAL_SPILL_ON_BYTES,
            Some(false),
            true,
        );
        assert!(latched_snap.non_local_spill_latched);
        assert!(latched_snap.spill_pressure());
        assert!(latched_snap.under_pressure());
        let uma_snap = Snapshot::from_parts_with_spill(
            local_calm,
            16 * GIB,
            NON_LOCAL_SPILL_ON_BYTES,
            Some(true),
            true,
        );
        assert!(!uma_snap.non_local_spill_latched);
        assert!(!uma_snap.spill_pressure());
        assert!(!uma_snap.under_pressure());

        // `<= 4.5 GiB` Maxwell (e.g. 3 GB GTX 970M: 3,017 MiB dedicated / 2,564 MiB budget)
        // latches cleanly with `1,152 / 864 MiB` hysteresis, and `+1` mip bias clamps cleanly
        // at `MOST_TEXTURE_DROP = 3` (no wrap on 3 GB survival preset).
        let mut maxwell = NonLocalSpillLatch::new();
        assert_eq!(maxwell.observe(true, 2_564 * MIB, 3_017 * MIB, 1_151 * MIB, 0), (false, false));
        assert_eq!(maxwell.observe(true, 2_564 * MIB, 3_017 * MIB, NON_LOCAL_SPILL_ON_BYTES, 100), (false, false));
        assert_eq!(maxwell.observe(true, 2_564 * MIB, 3_017 * MIB, NON_LOCAL_SPILL_ON_BYTES, 100 + NON_LOCAL_SPILL_HOLD_MS), (true, true));
        assert_eq!(maxwell.observe(true, 2_564 * MIB, 3_017 * MIB, 900 * MIB, 3_000), (true, false));
        assert_eq!(maxwell.observe(true, 2_564 * MIB, 3_017 * MIB, NON_LOCAL_SPILL_OFF_BYTES, 4_000), (false, true));
        for user_drop in 0..=super::MOST_TEXTURE_DROP {
            let clamped = user_drop.saturating_add(1).min(super::MOST_TEXTURE_DROP);
            assert!(clamped <= super::MOST_TEXTURE_DROP);
            assert_eq!(clamped, (user_drop + 1).min(3));
        }

        // `> 10 GiB` discrete GPUs (12/16/24 GiB) never engage the sub-10 GiB spill latch.
        let mut big = NonLocalSpillLatch::new();
        for (budget_mib, ded_mib) in [(10_752, 12_288), (15_360, 16_384), (23_552, 24_576)] {
            assert_eq!(
                big.observe(true, budget_mib * MIB, ded_mib * MIB, 3 * GIB, 10_000),
                (false, false)
            );
        }
        assert_eq!(big.latches, 0);
    }

    #[test]
    fn try_begin_look_refresh_is_single_flight_and_respects_held_window() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use super::{HELD, Look, LookQueryGuard, NonLocalSpillLatch, try_begin_look_refresh};

        let t0 = std::time::Instant::now();
        let in_flight = AtomicBool::new(false);
        let mut l = Look {
            frame: 10,
            at: None,
            figures: None,
            heaps: 0,
            placed: 0,
            sample_gen: 0,
            seen_budget_epoch: 5,
            non_local_spill: NonLocalSpillLatch::new(),
            falls: super::Falls::new(),
        };

        // Never sampled yet -> first caller claims single-flight.
        assert!(try_begin_look_refresh(&l, 10, t0, 5, &in_flight));
        assert!(in_flight.load(Ordering::Acquire));

        // Second caller sees in-flight and returns immediately without blocking.
        assert!(!try_begin_look_refresh(&l, 10, t0, 5, &in_flight));
        assert!(in_flight.load(Ordering::Acquire));

        // Guard drop releases single-flight claim.
        drop(LookQueryGuard(&in_flight));
        assert!(!in_flight.load(Ordering::Acquire));

        // Fresh snapshot within HELD on same frame & same budget epoch -> no refresh claimed.
        l.at = Some(t0);
        assert!(!try_begin_look_refresh(&l, 10, t0, 5, &in_flight));
        assert!(!in_flight.load(Ordering::Acquire));

        // DXGI budget change event epoch bump immediately invalidates HELD cache on the same frame!
        assert!(try_begin_look_refresh(&l, 10, t0, 6, &in_flight));
        assert!(in_flight.load(Ordering::Acquire));
        drop(LookQueryGuard(&in_flight));

        // New frame -> claims refresh immediately even within HELD.
        assert!(try_begin_look_refresh(&l, 11, t0, 5, &in_flight));
        assert!(in_flight.load(Ordering::Acquire));
        drop(LookQueryGuard(&in_flight));

        // Same frame once HELD elapses -> claims refresh again.
        assert!(try_begin_look_refresh(&l, 10, t0 + HELD, 5, &in_flight));
        assert!(in_flight.load(Ordering::Acquire));
    }

    #[test]
    fn budget_change_should_invalidate_debounces_jitter_bursts() {
        use super::{BUDGET_CHANGE_COOLDOWN_MS, budget_change_should_invalidate};

        assert_eq!(BUDGET_CHANGE_COOLDOWN_MS, 250);
        // First event always invalidates immediately (even at t = 0).
        assert!(budget_change_should_invalidate(0, 0, BUDGET_CHANGE_COOLDOWN_MS));
        assert!(budget_change_should_invalidate(0, 42, BUDGET_CHANGE_COOLDOWN_MS));
        // Rapid jitter within 250 ms is debounced.
        assert!(!budget_change_should_invalidate(1_000, 1_000, BUDGET_CHANGE_COOLDOWN_MS));
        assert!(!budget_change_should_invalidate(1_000, 1_043, BUDGET_CHANGE_COOLDOWN_MS));
        assert!(!budget_change_should_invalidate(1_000, 1_249, BUDGET_CHANGE_COOLDOWN_MS));
        // Clock regression saturates to 0 < min_gap_ms -> stays debounced.
        assert!(!budget_change_should_invalidate(1_000, 900, BUDGET_CHANGE_COOLDOWN_MS));
        // At/after cooldown boundary -> invalidates immediately again.
        assert!(budget_change_should_invalidate(1_000, 1_250, BUDGET_CHANGE_COOLDOWN_MS));
        assert!(budget_change_should_invalidate(1_000, 5_000, BUDGET_CHANGE_COOLDOWN_MS));
    }

    #[test]
    fn shared_outside_tracker_tracks_baseline_suppresses_below_192_and_holds_10s() {
        use super::{
            SHARED_OUTSIDE_MIN_BYTES, SHARED_RECOVERY_HOLD_MS, SharedOutsideTracker,
            pdh_instance_matches_luid, sum_process_shared_bytes,
        };

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let mut t = SharedOutsideTracker::new();

        // First valid sample establishes baseline (1748 - 1720 = 28 MiB -> outside = 0).
        assert!(!t.observe(1748 * MIB, 1720 * MIB, 12 * GIB, 8 * GIB, 0));
        assert_eq!(t.baseline_bytes(), 28 * MIB);
        assert_eq!(t.outside_bytes, 0);

        // Lower reading lowers baseline (1717 - 1689 = 28 MiB, then 1700 - 1689 = 11 MiB).
        assert!(!t.observe(1700 * MIB, 1689 * MIB, 12 * GIB, 8 * GIB, 3_000));
        assert_eq!(t.baseline_bytes(), 11 * MIB);
        assert_eq!(t.outside_bytes, 0);

        // Below 192 MiB threshold stays suppressed even after 30 s with huge headroom.
        let just_under = 1689 * MIB + 11 * MIB + (SHARED_OUTSIDE_MIN_BYTES - 1);
        assert!(!t.observe(just_under, 1689 * MIB, 12 * GIB, 4 * GIB, 6_000));
        assert!(!t.observe(just_under, 1689 * MIB, 12 * GIB, 4 * GIB, 36_000));
        assert!(t.outside_bytes < SHARED_OUTSIDE_MIN_BYTES);

        // >= 192 MiB with zero/negative headroom never arms timer.
        let outside_500 = 1745 * MIB + 11 * MIB + 500 * MIB;
        assert!(!t.observe(outside_500, 1745 * MIB, 12 * GIB, 12 * GIB, 40_000));
        assert!(!t.observe(outside_500, 1745 * MIB, 12 * GIB, 13 * GIB, 55_000));
        assert_eq!(t.outside_bytes, 500 * MIB);

        // Positive headroom starts 10 s hold; brief zero-headroom dip resets timer.
        assert!(!t.observe(outside_500, 1745 * MIB, 12 * GIB, 10 * GIB, 60_000));
        assert!(!t.observe(outside_500, 1745 * MIB, 12 * GIB, 10 * GIB, 69_000));
        assert!(!t.observe(outside_500, 1745 * MIB, 12 * GIB, 12 * GIB, 70_000));

        // Fresh 10 s continuous positive headroom fires once at exact boundary.
        assert!(!t.observe(outside_500, 1745 * MIB, 12 * GIB, 10 * GIB, 73_000));
        assert!(!t.observe(
            outside_500,
            1745 * MIB,
            12 * GIB,
            10 * GIB,
            73_000 + SHARED_RECOVERY_HOLD_MS - 1
        ));
        assert!(t.observe(
            outside_500,
            1745 * MIB,
            12 * GIB,
            10 * GIB,
            73_000 + SHARED_RECOVERY_HOLD_MS
        ));

        // Same or smaller residual footprint does not re-trigger repeatedly.
        let outside_400 = 1745 * MIB + 11 * MIB + 400 * MIB;
        assert!(!t.observe(outside_400, 1745 * MIB, 12 * GIB, 8 * GIB, 100_000));
        assert!(!t.observe(outside_400, 1745 * MIB, 12 * GIB, 8 * GIB, 120_000));

        // Dropping back to 0 clears the high-water mark so future >= 192 MiB spikes re-arm.
        assert!(!t.observe(1745 * MIB + 11 * MIB, 1745 * MIB, 12 * GIB, 8 * GIB, 125_000));
        assert_eq!(t.outside_bytes, 0);
        let outside_192 = 1745 * MIB + 11 * MIB + SHARED_OUTSIDE_MIN_BYTES;
        assert!(!t.observe(outside_192, 1745 * MIB, 12 * GIB, 8 * GIB, 130_000));
        assert!(t.observe(
            outside_192,
            1745 * MIB,
            12 * GIB,
            8 * GIB,
            130_000 + SHARED_RECOVERY_HOLD_MS
        ));

        // LUID filter and self-PID summation reject other processes and other GPUs.
        assert!(pdh_instance_matches_luid(
            "pid_42_luid_0x00000000_0x0000ABCD_phys_0",
            Some("_luid_0x00000000_0x0000abcd_")
        ));
        assert!(!pdh_instance_matches_luid(
            "pid_42_luid_0x00000000_0x00001234_phys_0",
            Some("_luid_0x00000000_0x0000abcd_")
        ));
        assert!(pdh_instance_matches_luid("pid_42", Some("_luid_0x00000000_0x0000abcd_")));
        assert_eq!(
            sum_process_shared_bytes(&[(7, true, 100 * MIB), (42, false, 999 * MIB)], 42),
            None
        );
        assert_eq!(
            sum_process_shared_bytes(
                &[
                    (42, true, 120 * MIB),
                    (7, true, 900 * MIB),
                    (42, false, 500 * MIB),
                    (42, true, 80 * MIB),
                ],
                42
            ),
            Some(200 * MIB)
        );
    }

    #[test]
    fn falls_tracks_five_second_drop_warm_window_and_resets_on_eviction() {
        use std::time::{Duration, Instant};
        use super::Falls;

        const MIB: i64 = 1 << 20;
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut falls = Falls::new();

        // Loading drops gigabytes; history clears so load spikes never linger in play.
        assert_eq!(falls.observe(at(0), 5_300 * MIB, false), Falls::MOST);
        assert_eq!(falls.observe(at(4_000), 1_300 * MIB, false), Falls::MOST);
        assert!(falls.left.is_empty() && falls.fell.is_empty());

        // Holds MOST (768 MiB) until 15 s of settled samples accumulate.
        assert_eq!(falls.observe(at(10_000), 900 * MIB, true), Falls::MOST);
        assert_eq!(falls.observe(at(20_000), 900 * MIB, true), Falls::MOST);
        for s in 21..=40 {
            let got = falls.observe(at(s * 1_000), 900 * MIB, true);
            assert_eq!(got == Falls::LEAST, s >= 25, "settled at second {s}");
        }

        // A 450 MiB drop within 2 s lifts the margin to 450 MiB for the next 60 s.
        assert_eq!(falls.look(at(41_000), 675 * MIB), Falls::LEAST);
        assert_eq!(falls.look(at(42_000), 450 * MIB), 450 << 20);

        // Slow drain (100 MiB every 6 s) never adds to the 5 s drop window.
        for (n, s) in (48..=90).step_by(6).enumerate() {
            assert_eq!(
                falls.look(at(s * 1_000), (1_500 - 100 * n as i64) * MIB),
                450 << 20,
                "slow drain at {s}s"
            );
        }

        // Recovery does not record a fall, and old spikes expire after 60 s.
        assert_eq!(falls.look(at(100_000), 900 * MIB), 450 << 20);
        assert_eq!(falls.look(at(102_500), 900 * MIB), Falls::LEAST);

        // Negative headroom (over budget) is measured accurately instead of saturating at 0.
        assert_eq!(falls.look(at(110_000), 200 * MIB), Falls::LEAST);
        assert_eq!(falls.look(at(112_000), -300 * MIB), 500 << 20);
        assert_eq!(falls.look(at(120_000), -50 * MIB), 500 << 20);
        assert_eq!(falls.look(at(123_000), -600 * MIB), 550 << 20);

        // Clamp upper bound at MOST (768 MiB).
        assert_eq!(falls.look(at(125_000), -2_000 * MIB), Falls::MOST);

        // Eviction / loading resets history and restores MOST immediately.
        assert_eq!(falls.observe(at(126_000), 1_000 * MIB, false), Falls::MOST);
        assert!(falls.left.is_empty() && falls.fell.is_empty());

        // Samples closer than 100 ms coalesce into one entry.
        let mut twice = Falls::new();
        twice.look(at(0), 500 * MIB);
        twice.look(at(50), 400 * MIB);
        assert_eq!((twice.left.len(), twice.fell.len()), (1, 1));
    }

    #[test]
    fn falls_clamps_6gb_floor_and_skips_cards_over_8gib() {
        use super::{
            ADAPTIVE_SPILL_MARGIN, FALLS_RESET_DUE, Falls, adaptive_spill_margin,
            adaptive_spill_margin_for, falls_least_left, local_spill_room_fits,
            note_allocation_refused,
        };
        use std::sync::atomic::Ordering::Relaxed;

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // 6 GB-class cards (<= 5.5 GiB) clamp at 512 MiB; 6.77..8.0 GiB floor at 384 MiB.
        assert_eq!(falls_least_left(5_120 * MIB), 512 * MIB);
        assert_eq!(falls_least_left(Falls::SIX_ROOM), 512 * MIB);
        assert_eq!(falls_least_left(6_771 * MIB), Falls::LEAST);
        assert_eq!(falls_least_left(8 * GIB), Falls::LEAST);

        assert_eq!(adaptive_spill_margin_for(5_152 * MIB, 384 * MIB), Some(512 * MIB));
        assert_eq!(adaptive_spill_margin_for(7_400 * MIB, 384 * MIB), Some(384 * MIB));
        assert_eq!(adaptive_spill_margin_for(7_400 * MIB, 600 * MIB), Some(600 * MIB));
        assert_eq!(adaptive_spill_margin_for(7_400 * MIB, 1_024 * MIB), Some(Falls::MOST));
        assert_eq!(adaptive_spill_margin_for(0, 384 * MIB), None);
        assert_eq!(adaptive_spill_margin_for(8 * GIB + 1, 384 * MIB), None);

        assert!(local_spill_room_fits(7_400 * MIB, 6_900 * MIB, 100 * MIB, 384 * MIB));
        assert!(!local_spill_room_fits(7_400 * MIB, 6_900 * MIB, 150 * MIB, 384 * MIB));
        assert!(local_spill_room_fits(5_152 * MIB, 4_540 * MIB, 100 * MIB, 384 * MIB));
        assert!(!local_spill_room_fits(5_152 * MIB, 4_540 * MIB, 101 * MIB, 384 * MIB));
        assert!(!local_spill_room_fits(0, 0, 1, 384 * MIB));
        assert!(local_spill_room_fits(12 * GIB, 11 * GIB, 1 * GIB, Falls::MOST));
        assert!(!local_spill_room_fits(12 * GIB, 11 * GIB, 1 * GIB + 1, Falls::MOST));

        ADAPTIVE_SPILL_MARGIN.store(Falls::LEAST, Relaxed);
        FALLS_RESET_DUE.store(false, Relaxed);
        note_allocation_refused();
        assert_eq!(adaptive_spill_margin(), Falls::MOST);
        assert!(FALLS_RESET_DUE.swap(false, Relaxed));
    }

    #[test]
    fn bnt226_should_trim_for_upscaler_resize_gates_upscale_and_pressure() {
        const GIB: u64 = 1 << 30;
        // Downscale or equal scale never triggers proactive resize trim.
        assert!(!should_trim_for_upscaler_resize(1.0, 0.667, 8 * GIB, 7 * GIB, 7 * GIB));
        assert!(!should_trim_for_upscaler_resize(0.667, 0.667, 8 * GIB, 7 * GIB, 7 * GIB));
        // NaN inputs fail closed.
        assert!(!should_trim_for_upscaler_resize(f32::NAN, 1.0, 8 * GIB, 7 * GIB, 7 * GIB));
        // Upscale on <10 GiB VRAM GPU triggers even below 70% budget.
        assert!(should_trim_for_upscaler_resize(0.667, 1.0, 8 * GIB, 3 * GIB, 7 * GIB));
        // Upscale on >=10 GiB VRAM GPU skips when comfortably below 70% budget,
        // and triggers once >=70% of budget is used.
        assert!(!should_trim_for_upscaler_resize(0.5, 1.0, 12 * GIB, 6 * GIB, 11 * GIB));
        assert!(should_trim_for_upscaler_resize(0.5, 1.0, 12 * GIB, 8 * GIB, 11 * GIB));
    }
}
