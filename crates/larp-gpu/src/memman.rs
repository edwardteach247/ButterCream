//! `LARP_MEM=1|verify|report|0` (default ON, `Mode::Live`): background host
//! RAM manager for tight RAM PCs.
//!
//! Set `LARP_MEM=0|off|false|no` to disable (`Spillable` then holds a plain
//! `Vec<u8>` with zero overhead). When enabled, a below-normal background
//! thread watches free physical RAM (`LARP_MEM_LINES=enter:leave:red`, default
//! `1536:3072:768` MiB on `>=24 GiB` hosts or `3000:4500:1500` MiB otherwise)
//! and releases reclaimable host RAM in priority order:
//! 1. Driver shader-cache working-set views (`drivercache::trim_now`)
//! 2. `HeapOptimizeResources` on process heaps (auto-disabled if slow > 30 ms)
//! 3. Extra empty placed-buffer PC heaps (`heaps::ram_release_spare_pc`)
//! 4. Snapshot pool & spare command allocators (`shadow::ram_trim_pool`, `allocators::ram_trim_free`)
//! 5. Cold shader containers unread >= 60 s spilled to pack file (`memman::spill`)
//! 6. Red-only: cold DXIL translations unread >= 60 s spilled to pack file

mod spill;
pub(crate) use spill::{Code, Kind, Slot, Spillable};

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const MB: u64 = 1 << 20;
const GB: u64 = 1 << 30;
const MIN_GAP: Duration = Duration::from_secs(10);
const MAX_BACKOFF_GAP: Duration = Duration::from_secs(120);
const MIN_PRODUCTIVE_BYTES: u64 = 16 * MB;
const CAP: u64 = 128 * MB;
const PRESSURE_PASS_MS: Duration = Duration::from_millis(20);
const RED_PASS_MS: Duration = Duration::from_millis(50);
const SHADER_CAP: u64 = 32 * MB;
const SHADER_ITEMS: u64 = 1024;
/// Tight per-pass cap on `spill_cold` matching `RED_PASS_MS` (and further clamped
/// to remaining `pass_budget`, so `Pressure` stays <= 20 ms and `Red` <= 50 ms).
const SHADER_MS: Duration = RED_PASS_MS;
const SPILL_SLOW_MS: u128 = 100;
const SPILL_UNPRODUCTIVE_COOLDOWN: Duration = Duration::from_secs(120);
const SPILL_EMERGENCY_FREE: u64 = 512 * MB;
const SPILL_EMERGENCY_COOLDOWN: Duration = Duration::from_secs(30);
const COLD_S: u32 = 60;
/// Only run last-resort `HeapOptimizeResources` / allocator trimming under true
/// imminent-OOM physical RAM (`< 768 MiB` free) so `32+ GB` hosts never suffer
/// periodic 100-270 ms process-heap lock stalls during gameplay.
const EMERGENCY_HEAP_FREE: u64 = 768 * MB;
const SLOW_HEAP_OPT_US: u64 = 10_000;

// ---- Unified Soft-LRU VM Budgeter (`LARP_VM_BUDGET_MB`, `V4-E4`) ------------
// Default `0` (or unset / `"auto"`): `min(total_ram * 0.55, total_ram - max(6 GiB, floor))`
// consistent with `LARP_HOST_RAM_FLOOR_MB` (default `768 MiB`). Under soft pressure or
// sustained idle high-water excess (`> 15 s`), trims ONLY provably idle/recycled slabs
// in `staging` and `wcdemand` while preserving a warm `~128 MiB` combined headroom floor
// (`64 MiB` `wcdemand` + `64 MiB` `staging` idle spares). `streamed` is tracked for
// telemetry only and NEVER blind-decommitted (`C9-1`).

pub(crate) const BUDGET_CALM: u8 = 0;
pub(crate) const BUDGET_IDLE_EXCESS: u8 = 1;
pub(crate) const BUDGET_SOFT: u8 = 2;

const BUDGET_TICK_INTERVAL_MS: u64 = 1_500;
const BUDGET_TRIM_COOLDOWN_MS: u64 = 5_000;
const BUDGET_MAX_COOLDOWN_MS: u64 = 30_000;
const BUDGET_IDLE_HIGH_WATER: u64 = 160 * MB;
const BUDGET_IDLE_LOW_WATER: u64 = 128 * MB;
const BUDGET_IDLE_SUSTAIN_MS: u64 = 15_000;
const BUDGET_WC_WARM_FLOOR: u64 = 64 * MB;
const BUDGET_WC_TRIM_CAP: u64 = 32 * MB;
const BUDGET_WC_TIME_MS: u64 = 3;
const BUDGET_SOFT_AGE_S: u32 = 10;
const BUDGET_IDLE_AGE_S: u32 = 15;
const BUDGET_FALLBACK_BYTES: u64 = 8 * GB;
const BUDGET_SOFT_UPLOAD_TARGET: u64 = 32 * MB;
const BUDGET_SOFT_UPLOAD_IDLE_FRAMES: u64 = 30;
const BUDGET_SOFT_SPILL_MIN_COMMIT_FREE: u64 = 3 * GB;

static BUDGET_HINT: AtomicU8 = AtomicU8::new(BUDGET_CALM);
static ZLIB_RELEASE_HOOK: OnceLock<fn()> = OnceLock::new();

/// Registers the lock-free `ZlibRamCache` release signal from `larp-hle` without
/// reversing the `larp-hle -> larp-gpu` crate dependency (`BNT-182`).
pub fn register_zlib_release(hook: fn()) {
    let _ = ZLIB_RELEASE_HOOK.set(hook);
}

/// Current unified VM budgeter band (`BUDGET_CALM`, `BUDGET_IDLE_EXCESS`, or
/// `BUDGET_SOFT`), read lock-free by `staging` and `streamed`.
#[inline(always)]
pub(crate) fn budget_hint() -> u8 {
    BUDGET_HINT.load(Relaxed)
}

fn budget_band_name(band: u8) -> &'static str {
    match band {
        BUDGET_SOFT => "Soft",
        BUDGET_IDLE_EXCESS => "IdleExcess",
        _ => "Calm",
    }
}

fn host_ram_floor_mb() -> u64 {
    std::env::var("LARP_HOST_RAM_FLOOR_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(768)
        .min(1 << 26)
}

fn auto_budget_bytes(total_ram: Option<u64>, floor_mb: u64) -> u64 {
    let Some(total) = total_ram else {
        return BUDGET_FALLBACK_BYTES;
    };
    let pct = ((u128::from(total) * 55) / 100) as u64;
    let reserve = (6 * GB).max(floor_mb.saturating_mul(MB));
    let minus_reserve = total.saturating_sub(reserve);
    pct.min(minus_reserve).max((total / 4).min(2 * GB))
}

fn parse_vm_budget(raw: Option<&str>, total_ram: Option<u64>, floor_mb: u64) -> Option<u64> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Some(auto_budget_bytes(total_ram, floor_mb));
    };
    let lower = text.to_ascii_lowercase();
    match lower.as_str() {
        "0" | "auto" => Some(auto_budget_bytes(total_ram, floor_mb)),
        "off" | "false" | "no" | "none" | "disable" => None,
        _ => match text.parse::<u64>() {
            Ok(0) => Some(auto_budget_bytes(total_ram, floor_mb)),
            Ok(mb) => Some(mb.min(1 << 26).saturating_mul(MB)),
            Err(_) => {
                tracing::warn!(value = text, "LARP_VM_BUDGET_MB: expected MiB, 0/auto, or off; using auto");
                Some(auto_budget_bytes(total_ram, floor_mb))
            }
        },
    }
}

fn vm_budget_config() -> (Option<u64>, u64) {
    static CFG: OnceLock<(Option<u64>, u64)> = OnceLock::new();
    *CFG.get_or_init(|| {
        let floor_mb = host_ram_floor_mb();
        let total_ram = crate::host::total_physical_ram();
        let budget = parse_vm_budget(std::env::var("LARP_VM_BUDGET_MB").ok().as_deref(), total_ram, floor_mb);
        tracing::info!(
            budget_mb = budget.map(|b| b / MB),
            total_ram_mb = total_ram.map(|t| t / MB),
            floor_mb,
            wc_warm_floor_mb = BUDGET_WC_WARM_FLOOR / MB,
            "LARP_VM_BUDGET_MB: unified soft-LRU VM budgeter configured"
        );
        (budget, floor_mb.saturating_mul(MB))
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BudgetDecision {
    band: u8,
    should_trim: bool,
    age_s: u32,
}

#[derive(Default)]
struct BudgetState {
    band: u8,
    excess_since_ms: Option<u64>,
    last_trim_ms: Option<u64>,
    empty_streak: u32,
}

impl BudgetState {
    #[allow(clippy::too_many_arguments)]
    fn evaluate(
        &mut self,
        now_ms: u64,
        budget: u64,
        floor_bytes: u64,
        proc_bytes: u64,
        avail_ram: Option<u64>,
        commit_tight: bool,
        reclaimable_bytes: u64,
    ) -> BudgetDecision {
        let leave_bytes = ((u128::from(budget) * 88) / 100) as u64;
        let below_floor = floor_bytes > 0 && avail_ram.is_some_and(|a| a < floor_bytes);
        let clear_of_floor =
            floor_bytes == 0 || avail_ram.is_none_or(|a| a >= floor_bytes.saturating_add(GB));
        let enter_soft = proc_bytes >= budget || commit_tight || below_floor;
        let leave_soft = proc_bytes <= leave_bytes && !commit_tight && clear_of_floor;

        if self.band == BUDGET_SOFT {
            if leave_soft {
                self.band = BUDGET_CALM;
                self.empty_streak = 0;
            }
        } else if enter_soft {
            self.band = BUDGET_SOFT;
            self.empty_streak = 0;
            self.excess_since_ms = None;
        } else if reclaimable_bytes > BUDGET_IDLE_HIGH_WATER {
            let since = *self.excess_since_ms.get_or_insert(now_ms);
            if now_ms.saturating_sub(since) >= BUDGET_IDLE_SUSTAIN_MS {
                self.band = BUDGET_IDLE_EXCESS;
            }
        } else if reclaimable_bytes <= BUDGET_IDLE_LOW_WATER {
            self.excess_since_ms = None;
            if self.band == BUDGET_IDLE_EXCESS {
                self.band = BUDGET_CALM;
                self.empty_streak = 0;
            }
        }

        let cooldown = (BUDGET_TRIM_COOLDOWN_MS << self.empty_streak.min(3)).min(BUDGET_MAX_COOLDOWN_MS);
        let should_trim =
            self.band != BUDGET_CALM && self.last_trim_ms.is_none_or(|t| now_ms.saturating_sub(t) >= cooldown);
        let age_s = if self.band == BUDGET_SOFT { BUDGET_SOFT_AGE_S } else { BUDGET_IDLE_AGE_S };
        BudgetDecision { band: self.band, should_trim, age_s }
    }

    fn note_trim_result(&mut self, now_ms: u64, saved_bytes: u64) {
        self.last_trim_ms = Some(now_ms);
        if saved_bytes > 0 {
            self.empty_streak = 0;
        } else {
            self.empty_streak = self.empty_streak.saturating_add(1);
        }
    }
}

/// Periodic unified soft-LRU VM budget tick (`V4-E4`).
///
/// Internally throttled to at most once every `1.5 s` via a single relaxed atomic
/// load/CAS (safe to invoke from `memman::run`, `host::sweep`, or once per frame).
/// Never queries OS memory APIs on skipped ticks, never blocks on contention, never
/// trims below the warm headroom floor, and never decommits live `streamed` geometry.
pub(crate) fn budget_tick() {
    let now_ms = crate::host::now_ms();
    static LAST_TICK_MS: AtomicU64 = AtomicU64::new(0);
    let prev = LAST_TICK_MS.load(Relaxed);
    if prev != 0 && now_ms.saturating_sub(prev) < BUDGET_TICK_INTERVAL_MS {
        return;
    }
    if LAST_TICK_MS
        .compare_exchange(prev, now_ms.max(1), Relaxed, Relaxed)
        .is_err()
    {
        return;
    }
    let (Some(budget), floor_bytes) = vm_budget_config() else {
        if BUDGET_HINT.load(Relaxed) != BUDGET_CALM {
            BUDGET_HINT.store(BUDGET_CALM, Relaxed);
        }
        return;
    };
    static STATE: Mutex<BudgetState> = Mutex::new(BudgetState {
        band: BUDGET_CALM,
        excess_since_ms: None,
        last_trim_ms: None,
        empty_streak: 0,
    });
    let Ok(mut state) = STATE.try_lock() else {
        return;
    };
    let avail_ram = crate::host::available_physical_ram();
    // Use committed private bytes (`PagefileUsage`) rather than `private_resident()`
    // (`PrivateWorkingSetSize`), which drops when Windows pages cold memory out to
    // pagefile.sys and previously kept `BUDGET_SOFT` dead across 20.9 GiB commit sessions
    // (BNT-182). Fall back to `private_resident()` only if `PagefileUsage` returns 0.
    let pb = crate::host::private_bytes();
    let proc_bytes = if pb != 0 { pb } else { crate::host::private_resident() };
    let commit_tight = crate::commit_pressure::current() != crate::commit_pressure::CommitPressure::Normal;
    let (staging_live, staging_idle) = crate::staging::pool_bytes();
    let (wc_committed, wc_kept) = crate::wcdemand::live_bytes();
    let reclaimable = staging_idle.saturating_add(wc_kept);
    let prev_band = state.band;
    let decision = state.evaluate(now_ms, budget, floor_bytes, proc_bytes, avail_ram, commit_tight, reclaimable);
    BUDGET_HINT.store(decision.band, Relaxed);
    if decision.band != prev_band {
        tracing::info!(
            was = budget_band_name(prev_band),
            now = budget_band_name(decision.band),
            proc_mb = proc_bytes / MB,
            budget_mb = budget / MB,
            staging_live_mb = staging_live / MB,
            staging_idle_mb = staging_idle / MB,
            wc_kept_mb = wc_kept / MB,
            "LARP_VM_BUDGET_MB: soft-LRU band changed"
        );
    }
    if !decision.should_trim {
        return;
    }
    if decision.band == BUDGET_SOFT {
        if let Some(hook) = ZLIB_RELEASE_HOOK.get() {
            hook();
        }
    }
    let t0 = Instant::now();
    let wc_saved = crate::wcdemand::ram_trim_keep_aged(
        BUDGET_WC_WARM_FLOOR as usize,
        decision.age_s,
        BUDGET_WC_TRIM_CAP,
        Duration::from_millis(BUDGET_WC_TIME_MS),
    );
    let finished = crate::host::finished();
    crate::shadow::trim_uploads(finished, now_ms);
    crate::heapfeed::trim_uploads(finished, now_ms);
    let staging_saved = crate::staging::take_budget_released_bytes();
    let total_saved = wc_saved.saturating_add(staging_saved);
    state.note_trim_result(now_ms, total_saved);
    if total_saved > 0 {
        let (staging_live_after, staging_idle_after) = crate::staging::pool_bytes();
        let (wc_committed_after, wc_kept_after) = crate::wcdemand::live_bytes();
        let streamed_mb = crate::streamed::telemetry_bytes() / MB;
        tracing::info!(
            saved_mb = total_saved / MB,
            staging_saved_mb = staging_saved / MB,
            wcdemand_saved_mb = wc_saved / MB,
            staging_live_mb = staging_live_after / MB,
            staging_idle_mb = staging_idle_after / MB,
            wc_committed_mb = wc_committed_after / MB,
            wc_kept_mb = wc_kept_after / MB,
            wc_committed_before_mb = wc_committed / MB,
            streamed_mb,
            proc_mb = proc_bytes / MB,
            budget_mb = budget / MB,
            band = budget_band_name(decision.band),
            age_s = decision.age_s,
            ms = t0.elapsed().as_millis(),
            "LARP_VM_BUDGET_MB: soft-LRU trimmed idle pools"
        );
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    Report,
    Verify,
    Live,
}

/// `LARP_MEM`, read once. Default ON (`Mode::Live` gentle mode — only trims
/// reclaimable buffers/caches when free physical RAM drops below `LARP_MEM_LINES`;
/// set `0`/`off`/`false` to disable).
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("LARP_MEM").as_deref().map(str::trim) {
        Ok("0" | "off" | "false" | "no") => Mode::Off,
        Ok("report") => Mode::Report,
        Ok("verify") => Mode::Verify,
        Ok("1" | "on" | "true") | Err(_) | Ok("") => Mode::Live,
        _ => Mode::Live,
    })
}

#[inline]
pub(crate) fn tracks() -> bool {
    mode() != Mode::Off
}

pub(crate) fn now_s() -> u32 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs() as u32 + 1
}

fn default_lines_for(total_ram: Option<u64>) -> [u64; 3] {
    // 24+ GiB hosts keep headroom for normal multi-app 1440p gameplay without
    // tripping Red band every 10 s; <= 16 GiB hosts keep the tighter OOM guard.
    if total_ram.is_some_and(|t| t >= 24 * GB) {
        [1536, 3072, 768]
    } else {
        [3000, 4500, 1500]
    }
}

fn backoff_gap(low_gain_streak: u32) -> Duration {
    let mult: u64 = match low_gain_streak {
        0 => 1,
        1 => 3,
        2 => 6,
        _ => 12,
    };
    Duration::from_secs(MIN_GAP.as_secs().saturating_mul(mult)).min(MAX_BACKOFF_GAP)
}

fn lines() -> [u64; 3] {
    let default = default_lines_for(crate::host::total_physical_ram());
    let Ok(v) = std::env::var("LARP_MEM_LINES") else { return default };
    let n: Vec<u64> = v.trim().split(':').filter_map(|s| s.trim().parse().ok()).collect();
    match n[..] {
        [enter, leave, red] if red < enter && enter < leave => [enter, leave, red],
        _ => default,
    }
}

/// Starts the RAM manager worker once unless `LARP_MEM` disables it.
pub(crate) fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let m = mode();
    if m == Mode::Off {
        return;
    }
    STARTED.call_once(|| {
        let [enter, leave, red] = lines();
        let spill_dir = if m == Mode::Report { None } else { spill::prepare() };
        tracing::info!(
            ?m,
            enter_mb = enter,
            leave_mb = leave,
            red_mb = red,
            spill = spill_dir.as_deref().unwrap_or("none"),
            "LARP_MEM: host RAM manager active"
        );
        let _ = std::thread::Builder::new()
            .name("larp-mem".into())
            .spawn(move || run(m, [enter * MB, leave * MB, red * MB]));
    });
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Band {
    Normal,
    Pressure,
    Red,
}

fn background_io(on: bool) {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN, THREAD_MODE_BACKGROUND_END,
    };
    // SAFETY: calling thread's own background I/O mode.
    unsafe {
        SetThreadPriority(
            GetCurrentThread(),
            if on { THREAD_MODE_BACKGROUND_BEGIN } else { THREAD_MODE_BACKGROUND_END },
        );
    }
}

fn give_back_heaps() -> u64 {
    use windows_sys::Win32::System::Memory::{GetProcessHeaps, HeapOptimizeResources, HeapSetInformation};
    #[repr(C)]
    struct Optimize {
        version: u32,
        flags: u32,
    }
    let info = Optimize { version: 1, flags: 0 };
    let mut heaps = vec![std::ptr::null_mut(); 256];
    // SAFETY: valid buffer for process heap handles.
    let n = (unsafe { GetProcessHeaps(heaps.len() as u32, heaps.as_mut_ptr()) } as usize).min(heaps.len());
    let mut longest = 0u64;
    for &heap in &heaps[..n] {
        let t0 = Instant::now();
        // SAFETY: valid process heap handle and sized struct.
        unsafe { HeapSetInformation(heap, HeapOptimizeResources, (&raw const info).cast(), size_of::<Optimize>()) };
        longest = longest.max(t0.elapsed().as_micros() as u64);
    }
    longest
}

fn spill_cooldown(elapsed_ms: u128, bytes: u64, free: u64) -> Option<Duration> {
    if elapsed_ms < SPILL_SLOW_MS && bytes >= MIN_PRODUCTIVE_BYTES {
        return None;
    }
    if free < SPILL_EMERGENCY_FREE {
        Some(SPILL_EMERGENCY_COOLDOWN)
    } else {
        Some(SPILL_UNPRODUCTIVE_COOLDOWN)
    }
}

fn spill_ready(cooldown: Option<(Instant, Duration)>, now: Instant, free: u64) -> bool {
    let Some((since, wait)) = cooldown else {
        return true;
    };
    let effective = if free < SPILL_EMERGENCY_FREE {
        wait.min(SPILL_EMERGENCY_COOLDOWN)
    } else {
        wait
    };
    now.saturating_duration_since(since) >= effective
}

fn spill_cold(
    shaders: &[std::sync::Arc<crate::pipeline::Shader>],
    kind: Kind,
    want: u64,
    verify: bool,
    now: u32,
    deadline: Instant,
) -> u64 {
    use std::cmp::Reverse;
    if want == 0 || Instant::now() >= deadline {
        return 0;
    }
    let mut cands: Vec<(u32, usize, usize, u8)> = Vec::new();
    for (si, s) in shaders.iter().enumerate() {
        if si.is_multiple_of(256) && Instant::now() >= deadline {
            break;
        }
        for (i, part) in s.mem_parts().iter().enumerate() {
            if let Some((k, slot)) = part
                && *k == kind
                && slot.resident()
                && now.saturating_sub(slot.last_s()) >= COLD_S
            {
                cands.push((slot.last_s(), slot.len(), si, i as u8));
            }
        }
    }
    if cands.is_empty() || Instant::now() >= deadline {
        return 0;
    }
    // Order oldest-first (1 s granularity), breaking ties by largest payload so
    // bulk warmup shaders reclaim megabytes instead of burning syscalls on tiny ones.
    let cap_items = SHADER_ITEMS as usize;
    if cands.len() > cap_items {
        cands.select_nth_unstable_by_key(cap_items, |&(last, len, _, _)| (last, Reverse(len)));
        cands.truncate(cap_items);
    }
    cands.sort_unstable_by_key(|&(last, len, _, _)| (last, Reverse(len)));
    let mut bytes = 0u64;
    let mut items = 0u64;
    let want = want.min(SHADER_CAP);
    background_io(true);
    for (_, _, si, i) in cands {
        if bytes >= want || items >= SHADER_ITEMS || Instant::now() >= deadline {
            break;
        }
        if let Some((_, slot)) = shaders[si].mem_parts()[i as usize]
            && let Ok(n) = slot.release(kind, verify)
        {
            bytes += n;
            items += 1;
            if items.is_multiple_of(32) {
                if deadline.saturating_duration_since(Instant::now()) < Duration::from_millis(2) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
    background_io(false);
    bytes
}

fn run(mode: Mode, [enter, leave, red]: [u64; 3]) {
    use windows_sys::Win32::System::Memory::{CreateMemoryResourceNotification, LowMemoryResourceNotification};
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, WaitForSingleObject,
    };
    // SAFETY: calling thread's own priority.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    crate::host::bulk_thread("mem");
    // SAFETY: plain notification handle creation.
    let low = unsafe { CreateMemoryResourceNotification(LowMemoryResourceNotification) };
    let target = (enter + leave) / 2;
    let mut band = Band::Normal;
    let mut last_pass: Option<Instant> = None;
    let mut dc_retrim_after: Option<Instant> = None;
    let mut dc_slow_until: Option<Instant> = None;
    let mut spill_cooldowns: [Option<(Instant, Duration)>; 2] = [None; 2];
    let mut low_gain_streak = 0u32;
    let mut give_back_off = false;

    loop {
        if band == Band::Normal && !low.is_null() {
            // SAFETY: valid handle created above.
            if unsafe { WaitForSingleObject(low, 1000) } == 0 {
                std::thread::sleep(Duration::from_secs(1));
            }
        } else {
            std::thread::sleep(Duration::from_secs(1));
        }

        let free = crate::host::available_physical_ram().unwrap_or(u64::MAX);
        let was = band;
        band = match band {
            Band::Normal if free < red => Band::Red,
            Band::Normal if free < enter => Band::Pressure,
            Band::Pressure if free > leave => Band::Normal,
            Band::Pressure if free < red => Band::Red,
            Band::Red if free > leave => Band::Normal,
            Band::Red if free > enter => Band::Pressure,
            b => b,
        };
        if band != was {
            tracing::info!(?was, now = ?band, free_mb = free / MB, "LARP_MEM: memory band changed");
            if band == Band::Red || band == Band::Normal {
                low_gain_streak = 0;
            }
            if band == Band::Normal {
                spill_cooldowns = [None; 2];
            }
        }
        if mode == Mode::Report {
            continue;
        }
        if band == Band::Normal {
            budget_tick();
            if budget_hint() == BUDGET_SOFT {
                let commit_free = crate::host::system_commit()
                    .map(|(used, limit)| limit.saturating_sub(used));
                if commit_free.is_some_and(|free_c| free_c > BUDGET_SOFT_SPILL_MIN_COMMIT_FREE) {
                    let soft_t0 = Instant::now();
                    let upload_saved = crate::host::trim_upload_pool_pressure(
                        BUDGET_SOFT_UPLOAD_TARGET,
                        BUDGET_SOFT_UPLOAD_IDLE_FRAMES,
                    );
                    let mut spill_saved = 0u64;
                    let age_now = now_s();
                    if age_now > COLD_S
                        && spill::resident_bytes() > 0
                        && spill_ready(spill_cooldowns[Kind::Container as usize], soft_t0, free)
                    {
                        let spill_deadline = soft_t0 + PRESSURE_PASS_MS;
                        if let Some(shaders) = crate::pipeline::mem_shaders() {
                            let got = spill_cold(
                                &shaders,
                                Kind::Container,
                                CAP,
                                mode == Mode::Verify,
                                age_now,
                                spill_deadline,
                            );
                            spill_saved = got;
                            let kind_ms = soft_t0.elapsed().as_millis();
                            if let Some(wait) = spill_cooldown(kind_ms, got, free) {
                                spill_cooldowns[Kind::Container as usize] = Some((Instant::now(), wait));
                            }
                        }
                    }
                    let saved = upload_saved.saturating_add(spill_saved);
                    if saved > 0 {
                        tracing::info!(
                            upload_mb = upload_saved / MB,
                            spill_mb = spill_saved / MB,
                            ms = soft_t0.elapsed().as_millis(),
                            "LARP_VM_BUDGET_MB: background soft trim"
                        );
                    }
                }
            }
            continue;
        }
        if band == Band::Red {
            // Defer to strict OOM `TrimPolicy::PRESSURE` (min_idle = 0) under Red band.
            BUDGET_HINT.store(BUDGET_CALM, Relaxed);
        }
        if last_pass.is_some_and(|p| p.elapsed() < backoff_gap(low_gain_streak)) {
            continue;
        }
        last_pass = Some(Instant::now());
        let verify = mode == Mode::Verify;
        let pass_budget = if band == Band::Red { RED_PASS_MS } else { PRESSURE_PASS_MS };
        let t0 = Instant::now();
        let mut released = 0u64;
        let (mut pc_heap_bytes, mut spill_bytes) = (0u64, 0u64);
        let (mut dc_ms, mut heap_ms, mut wc_ms, mut spill_ms) = (0u128, 0u128, 0u128, 0u128);

        // 1. Driver shader-cache working set (strictly time-budgeted in 1 MiB slices
        //    so `WorkingSetMutex` never stalls mid-gameplay; re-sweeps trimmed views
        //    under Red only when outside the productive/latency cooldown, and pauses
        //    further trim_now calls for 120s whenever any call exceeds 100 ms).
        let now_dc = Instant::now();
        if free < target
            && t0.elapsed() < pass_budget
            && dc_slow_until.is_none_or(|until| now_dc >= until)
        {
            let include_done = band == Band::Red
                && dc_retrim_after.is_none_or(|at| now_dc >= at);
            let s = Instant::now();
            let rem = pass_budget.saturating_sub(t0.elapsed());
            let dc_bytes = crate::drivercache::trim_now(rem, include_done);
            released += dc_bytes;
            dc_ms = s.elapsed().as_millis();
            if dc_ms >= 100 {
                dc_slow_until = Some(Instant::now() + Duration::from_secs(120));
            }
            if include_done {
                let wait = if dc_ms >= 100 || dc_bytes < MIN_PRODUCTIVE_BYTES {
                    Duration::from_secs(120)
                } else {
                    Duration::from_secs(45)
                };
                dc_retrim_after = Some(Instant::now() + wait);
            }
        }
        // 2. Process heap optimization: only under true imminent OOM (`Red` & `< 768 MiB` free),
        //    auto-disabled after the first slow heap (`> 10 ms`) because `HeapOptimizeResources`
        //    locks D3D12Core / driver / process heap critical sections across all threads.
        if !give_back_off
            && band == Band::Red
            && free < EMERGENCY_HEAP_FREE
            && released < CAP
            && t0.elapsed() < pass_budget
        {
            let s = Instant::now();
            let longest_us = give_back_heaps();
            heap_ms = s.elapsed().as_millis();
            if longest_us > SLOW_HEAP_OPT_US {
                give_back_off = true;
            }
        }
        // 3. Extra empty PC placed-buffer heaps + kept freed write-combined pages
        if released < CAP && t0.elapsed() < pass_budget {
            let (bytes, _) = crate::heaps::ram_release_spare_pc();
            pc_heap_bytes += bytes;
            released += bytes;
        }
        if released < CAP && t0.elapsed() < pass_budget {
            let s = Instant::now();
            let keep_target = if band == Band::Red && free < 512 * MB {
                0
            } else if band == Band::Red {
                (16 * MB) as usize
            } else {
                (64 * MB) as usize
            };
            let wc_budget = Duration::from_millis(4).min(pass_budget.saturating_sub(t0.elapsed()));
            released += crate::wcdemand::ram_trim_keep(keep_target, 16 * MB, wc_budget);
            wc_ms = s.elapsed().as_millis();
        }
        // 4. Snapshot pool + spare command allocators (offloaded to `larp-reaper` in Red only)
        if released < CAP && t0.elapsed() < pass_budget {
            released += crate::shadow::ram_trim_pool();
            if band == Band::Red && free < EMERGENCY_HEAP_FREE {
                let _ = crate::allocators::ram_trim_free(4);
            }
        }
        // 5–6. Cold shader containers (and Red-only cold DXIL translations):
        //      share one `mem_shaders()` snapshot inside the pass deadline,
        //      skip immediately before `COLD_S` or when zero `Slot` bytes are
        //      resident, and cool down unproductive/slow kinds like `dc_retrim_after`
        //      so 64 MiB spare PC-heap releases cannot mask 0–2 MB spill thrash.
        let spill_now = Instant::now();
        let age_now = now_s();
        let may_spill = age_now > COLD_S
            && spill::resident_bytes() > 0
            && released < CAP
            && t0.elapsed() < pass_budget;
        let want_container = may_spill && spill_ready(spill_cooldowns[Kind::Container as usize], spill_now, free);
        let want_dxil = may_spill
            && band == Band::Red
            && spill_ready(spill_cooldowns[Kind::Dxil as usize], spill_now, free);
        if want_container || want_dxil {
            let spill_start = Instant::now();
            let spill_deadline = spill_start + SHADER_MS.min(pass_budget.saturating_sub(t0.elapsed()));
            if let Some(shaders) = crate::pipeline::mem_shaders() {
                for (kind, enabled) in [(Kind::Container, want_container), (Kind::Dxil, want_dxil)] {
                    if !enabled || released >= CAP {
                        continue;
                    }
                    let kind_start = Instant::now();
                    if kind_start >= spill_deadline {
                        break;
                    }
                    let got = spill_cold(&shaders, kind, CAP - released, verify, age_now, spill_deadline);
                    let kind_ms = kind_start.elapsed().as_millis();
                    released += got;
                    spill_bytes += got;
                    if let Some(wait) = spill_cooldown(kind_ms, got, free) {
                        spill_cooldowns[kind as usize] = Some((Instant::now(), wait));
                    }
                }
            }
            spill_ms = spill_start.elapsed().as_millis();
            if spill_ms >= SPILL_SLOW_MS {
                let now_done = Instant::now();
                let wait = spill_cooldown(spill_ms, 0, free).unwrap_or(SPILL_UNPRODUCTIVE_COOLDOWN);
                if want_container {
                    spill_cooldowns[Kind::Container as usize] = Some((now_done, wait));
                }
                if want_dxil {
                    spill_cooldowns[Kind::Dxil as usize] = Some((now_done, wait));
                }
            }
        }
        if released < MIN_PRODUCTIVE_BYTES {
            low_gain_streak = low_gain_streak.saturating_add(1);
        } else {
            low_gain_streak = 0;
        }
        if released > 0 {
            tracing::info!(
                released_mb = released / MB,
                pc_heap_mb = pc_heap_bytes / MB,
                spill_mb = spill_bytes / MB,
                ms = t0.elapsed().as_millis(),
                dc_ms,
                heap_ms,
                wc_ms,
                spill_ms,
                ?band,
                "LARP_MEM: reclaimed host RAM"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_lines_scale_with_total_ram_and_backoff_grows() {
        assert_eq!(default_lines_for(Some(16 * GB)), [3000, 4500, 1500]);
        assert_eq!(default_lines_for(None), [3000, 4500, 1500]);
        assert_eq!(default_lines_for(Some(32 * GB)), [1536, 3072, 768]);
        assert_eq!(default_lines_for(Some(64 * GB)), [1536, 3072, 768]);
        assert_eq!(backoff_gap(0), Duration::from_secs(10));
        assert_eq!(backoff_gap(1), Duration::from_secs(30));
        assert_eq!(backoff_gap(2), Duration::from_secs(60));
        assert_eq!(backoff_gap(3), Duration::from_secs(120));
        assert_eq!(backoff_gap(10), Duration::from_secs(120));
    }

    #[test]
    fn spill_cooldown_throttles_low_gain_and_slow_passes_while_keeping_oom_escape() {
        let normal_red = 600 * MB;
        let emergency = 400 * MB;
        // Productive fast pass -> no cooldown.
        assert_eq!(spill_cooldown(25, MIN_PRODUCTIVE_BYTES, normal_red), None);
        // Unproductive pass above emergency floor -> 120 s cooldown.
        assert_eq!(
            spill_cooldown(40, MIN_PRODUCTIVE_BYTES - 1, normal_red),
            Some(SPILL_UNPRODUCTIVE_COOLDOWN)
        );
        // Slow pass even if productive -> cooldown.
        assert_eq!(
            spill_cooldown(SPILL_SLOW_MS, 32 * MB, normal_red),
            Some(SPILL_UNPRODUCTIVE_COOLDOWN)
        );
        // Below emergency floor -> shorter 30 s cooldown.
        assert_eq!(spill_cooldown(200, 0, emergency), Some(SPILL_EMERGENCY_COOLDOWN));

        // Dropping below emergency floor mid-cooldown shortens the active wait.
        let t0 = Instant::now();
        let cd = Some((t0, SPILL_UNPRODUCTIVE_COOLDOWN));
        assert!(spill_ready(None, t0, normal_red));
        assert!(!spill_ready(cd, t0 + Duration::from_secs(35), normal_red));
        assert!(spill_ready(cd, t0 + Duration::from_secs(35), emergency));
        assert!(spill_ready(cd, t0 + SPILL_UNPRODUCTIVE_COOLDOWN, normal_red));
    }

    #[test]
    fn vm_auto_budget_scales_with_ram_and_respects_floor_and_overrides() {
        assert_eq!(auto_budget_bytes(None, 768), 8 * GB);
        assert_eq!(auto_budget_bytes(Some(16 * GB), 768), ((16 * GB as u128 * 55) / 100) as u64);
        assert_eq!(auto_budget_bytes(Some(32 * GB), 768), ((32 * GB as u128 * 55) / 100) as u64);
        assert_eq!(auto_budget_bytes(Some(64 * GB), 768), ((64 * GB as u128 * 55) / 100) as u64);
        // 12 GiB: min(6.6 GiB, 12 - 6 GiB) = 6 GiB.
        assert_eq!(auto_budget_bytes(Some(12 * GB), 768), 6 * GB);
        // 8 GiB: min(4.4 GiB, 8 - 6 GiB) = 2 GiB.
        assert_eq!(auto_budget_bytes(Some(8 * GB), 768), 2 * GB);
        // Tiny 4 GiB host clamps to `total / 4 = 1 GiB` instead of 0.
        assert_eq!(auto_budget_bytes(Some(4 * GB), 768), GB);
        // Large `LARP_HOST_RAM_FLOOR_MB` (10 GiB on 16 GiB) reduces budget to 6 GiB.
        assert_eq!(auto_budget_bytes(Some(16 * GB), 10 * 1024), 6 * GB);

        let auto32 = auto_budget_bytes(Some(32 * GB), 768);
        assert_eq!(parse_vm_budget(None, Some(32 * GB), 768), Some(auto32));
        assert_eq!(parse_vm_budget(Some("0"), Some(32 * GB), 768), Some(auto32));
        assert_eq!(parse_vm_budget(Some("auto"), Some(32 * GB), 768), Some(auto32));
        assert_eq!(parse_vm_budget(Some("12288"), Some(32 * GB), 768), Some(12_288 * MB));
        assert_eq!(parse_vm_budget(Some("off"), Some(32 * GB), 768), None);
        assert_eq!(parse_vm_budget(Some("invalid"), Some(32 * GB), 768), Some(auto32));
    }

    #[test]
    fn vm_budget_state_enforces_hysteresis_idle_sustain_and_cooldown_backoff() {
        let budget = 10 * GB;
        let floor = 768 * MB;
        let mut s = BudgetState::default();

        // Calm below budget and below idle high-water.
        let d = s.evaluate(1_000, budget, floor, 8 * GB, Some(8 * GB), false, 100 * MB);
        assert_eq!(d, BudgetDecision { band: BUDGET_CALM, should_trim: false, age_s: BUDGET_IDLE_AGE_S });

        // Sustained idle excess > 160 MiB must persist for 15 s before trimming.
        let d = s.evaluate(2_000, budget, floor, 8 * GB, Some(8 * GB), false, 200 * MB);
        assert_eq!(d.band, BUDGET_CALM);
        assert!(!d.should_trim);
        let d = s.evaluate(16_999, budget, floor, 8 * GB, Some(8 * GB), false, 200 * MB);
        assert_eq!(d.band, BUDGET_CALM);
        let d = s.evaluate(17_000, budget, floor, 8 * GB, Some(8 * GB), false, 200 * MB);
        assert_eq!(d.band, BUDGET_IDLE_EXCESS);
        assert!(d.should_trim);
        assert_eq!(d.age_s, BUDGET_IDLE_AGE_S);
        // Dropping to 140 MiB (between 128 MiB low-water and 160 MiB high-water) stays IdleExcess.
        let d = s.evaluate(18_000, budget, floor, 8 * GB, Some(8 * GB), false, 140 * MB);
        assert_eq!(d.band, BUDGET_IDLE_EXCESS);
        // Dropping to <= 128 MiB returns to Calm.
        let d = s.evaluate(19_000, budget, floor, 8 * GB, Some(8 * GB), false, 128 * MB);
        assert_eq!(d.band, BUDGET_CALM);

        // Exceeding budget enters Soft; 89% stays Soft; 88% returns to Calm.
        let d = s.evaluate(20_000, budget, floor, 10 * GB, Some(8 * GB), false, 64 * MB);
        assert_eq!(d, BudgetDecision { band: BUDGET_SOFT, should_trim: true, age_s: BUDGET_SOFT_AGE_S });
        s.note_trim_result(20_000, 0);
        // Empty streak 1 -> 10 s cooldown.
        assert!(!s.evaluate(29_999, budget, floor, 9 * GB, Some(8 * GB), false, 64 * MB).should_trim);
        let d = s.evaluate(30_000, budget, floor, 9 * GB, Some(8 * GB), false, 64 * MB);
        assert_eq!(d.band, BUDGET_SOFT);
        assert!(d.should_trim);
        // Productive trim resets cooldown to 5 s (`9_100 MiB` stays above `88% = 9_011 MiB` leave line).
        s.note_trim_result(30_000, 32 * MB);
        assert!(!s.evaluate(34_999, budget, floor, 9_100 * MB, Some(8 * GB), false, 64 * MB).should_trim);
        assert!(s.evaluate(35_000, budget, floor, 9_100 * MB, Some(8 * GB), false, 64 * MB).should_trim);
        // At 88% (leave_bytes = 8.8 GiB) exits Soft back to Calm.
        let leave = ((u128::from(budget) * 88) / 100) as u64;
        let d = s.evaluate(36_000, budget, floor, leave, Some(8 * GB), false, 64 * MB);
        assert_eq!(d.band, BUDGET_CALM);

        // Below host RAM floor enters Soft; requires floor + 1 GiB to leave.
        assert_eq!(s.evaluate(40_000, budget, floor, 4 * GB, Some(floor - 1), false, 64 * MB).band, BUDGET_SOFT);
        assert_eq!(s.evaluate(41_000, budget, floor, 4 * GB, Some(floor + 512 * MB), false, 64 * MB).band, BUDGET_SOFT);
        assert_eq!(s.evaluate(42_000, budget, floor, 4 * GB, Some(floor + GB), false, 64 * MB).band, BUDGET_CALM);
    }
}
