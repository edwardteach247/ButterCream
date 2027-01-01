//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

pub(crate) mod make;

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_LAYOUT, D3D12_CLEAR_VALUE, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES, D3D12_HEAP_FLAGS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DESC1, D3D12_RESOURCE_STATES, ID3D12Device10, ID3D12Heap,
    ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

/// Explicit user override for spare texture heap count (`LARP_TEXHEAP_SPARES`,
/// `0` disables). When unset, [`adaptive_spare_target`] scales automatically by
/// live VRAM headroom: 8 spares (6 non-RTDS + 2 RTDS) below 65% of VRAM target
/// to absorb initial world-streaming bursts with zero 50 ms `CreateHeap` misses,
/// tapering off-thread to 4 spares (65–79%) and 2 spares (>= 80%) to reclaim
/// 64–128 MiB peak VRAM under steady 1440p gameplay.
fn spare_target_env() -> Option<usize> {
    static ENV: OnceLock<Option<usize>> = OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("LARP_TEXHEAP_SPARES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.min(16))
    })
}

fn spare_pool_enabled() -> bool {
    spare_target_env() != Some(0)
}

/// Burn-in kill-switch for RTDS + sharded-small spare prewarming, priority
/// replenishment, and 8 GB VRAM large-bucket gating (`LARP_TEXHEAP_PREWARM_RTDS`,
/// default ON; `0|off|false|no` restores legacy `non_small_planned` / 4-small behavior).
#[cfg(test)]
fn parse_prewarm_rtds(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

const fn prewarm_rtds_enabled() -> bool {
    true
}

#[inline]
fn warmer_count() -> usize {
    if crate::cpus::usable() >= 8 { 3 } else { 1 }
}

/// Ultra-low-VRAM budget ceiling (`4.5 GiB`, e.g. 3 GB GTX 970M / 4 GB GPUs)
/// for tightly capped spare pools and D3D12MA empty-block retention.
pub(crate) const ULTRA_LOW_VRAM_MAX: u64 = 4_608 << 20;

/// True when DXGI reports a non-zero local budget `<= 4.5 GiB` (`4,608 MiB`).
#[inline]
pub(crate) const fn is_ultra_low_vram_budget(budget: u64) -> bool {
    budget > 0 && budget <= ULTRA_LOW_VRAM_MAX
}

/// Burn-in kill-switch for ultra-low-VRAM D3D12MA block sizing
/// (`8 MiB` regular / `4 MiB` small / `32 MiB` large, `MinBlockCount = 0`;
/// `LARP_TEXHEAP_ULTRA_LOW_BLOCKS`, default ON; `0|off|false|no` restores
/// legacy `32 / 8 / 64 MiB` and `MinBlockCount = 1`).
fn parse_ultra_low_blocks_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub(crate) fn ultra_low_blocks_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_ultra_low_blocks_enabled(
            std::env::var("LARP_TEXHEAP_ULTRA_LOW_BLOCKS").ok().as_deref(),
        )
    })
}

/// Opt-in flag for `4 MiB` regular D3D12MA blocks on `ultra_low_vram`
/// (`<= 4,608 MiB`, when `LARP_TEXHEAP_ULTRA_LOW_BLOCKS` is ON). Default OFF
/// (`8/4/16 MiB`: `+3.4%` Avg / `+3.3%` PM / `-5.1%` p95 / `-6.1%` p99 /
/// `-15.5%` `>=100ms` / `-82.5 MiB` `drv_max` / `-30.6%` `create_heap` in
/// `2x2 A-B-A-B` on 3 GB Maxwell; also matches `8 MiB > 4 MiB` on 8 GB
/// Blackwell 4K). `LARP_TEXHEAP_4MB=1|on|true|yes` opts back in for 1 release.
fn parse_ultra_low_4mb_enabled(val: Option<&str>) -> bool {
    matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "on" | "true" | "yes")
    )
}

pub(crate) fn ultra_low_4mb_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_ultra_low_4mb_enabled(std::env::var("LARP_TEXHEAP_4MB").ok().as_deref())
    })
}

const ULTRA_LARGE_MB_DEFAULT: u64 = 16;

fn parse_ultra_large_mb(val: Option<&str>) -> u64 {
    val.and_then(|v| v.trim().parse::<u64>().ok())
        .map(|mb| mb.clamp(16, 64))
        .unwrap_or(ULTRA_LARGE_MB_DEFAULT)
}

/// Large-pool floor (`LARGE_NON_RT_POOL` / `LARGE_RT_DS_POOL`) on
/// `ultra_low_vram` (`<= 4,608 MiB`). Defaults to `16 MiB` even at `8 MiB`
/// regular blocks so 9..16 MiB textures don't pin 32 MiB blocks; override via
/// `LARP_TEXHEAP_ULTRA_LARGE_MB=16..=64` (`=32` restores the prior 32 MiB floor).
pub(crate) fn ultra_large_mb() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| parse_ultra_large_mb(std::env::var("LARP_TEXHEAP_ULTRA_LARGE_MB").ok().as_deref()))
}

/// Burn-in kill-switch for marking compaction source heaps `m_LarpCompactDrain`
/// once a texture is evacuated out of them (`LARP_COMPACT_DRAIN_BLOCKS`, default
/// ON; `0|off|false|no` lets new allocations refill evacuating heaps).
fn parse_compact_drain_blocks_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub(crate) fn compact_drain_blocks_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_compact_drain_blocks_enabled(
            std::env::var("LARP_COMPACT_DRAIN_BLOCKS").ok().as_deref(),
        )
    })
}

/// Burn-in kill-switch for post-trim spare-heap cooldown, exponential backoff,
/// and refill hysteresis (`LARP_TEXHEAP_TRIM_COOLDOWN`, default ON;
/// `0|off|false|no` restores legacy immediate refill).
fn parse_trim_cooldown_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn trim_cooldown_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_trim_cooldown_enabled(std::env::var("LARP_TEXHEAP_TRIM_COOLDOWN").ok().as_deref())
    })
}

/// Burn-in kill-switch for demand-driven `ultra_low_vram` refill during post-trim
/// cooldown (`LARP_TEXHEAP_ULTRA_REFILL`, default ON; `0|off|false|no` restores
/// strict cooldown blocking until expiry or a spare hit).
fn parse_ultra_refill_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

fn ultra_refill_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_ultra_refill_enabled(std::env::var("LARP_TEXHEAP_ULTRA_REFILL").ok().as_deref())
    })
}

/// Burn-in kill-switch for the `>= 1` `small` spare heap floor on `low_vram` /
/// `ultra_low_vram` GPUs (`LARP_TEXHEAP_SMALL_FLOOR`, default ON;
/// `0|off|false|no` restores legacy `0` small spares under over-target / trim).
fn parse_small_floor_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub(crate) fn small_floor_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_small_floor_enabled(std::env::var("LARP_TEXHEAP_SMALL_FLOOR").ok().as_deref())
    })
}

/// Burn-in kill-switch for exponential compaction refusal/no-progress backoff
/// (`LARP_TEXHEAP_REFUSE_BACKOFF`, default ON; `0|off|false|no` restores legacy
/// flat `NoFit=16f` / `Rejected=8f` per-texture cooldowns with no pass backoff).
fn parse_refuse_backoff_enabled(val: Option<&str>) -> bool {
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub(crate) fn refuse_backoff_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        parse_refuse_backoff_enabled(std::env::var("LARP_TEXHEAP_REFUSE_BACKOFF").ok().as_deref())
    })
}

/// Lock-free `over_budget` check (never issues a DXGI syscall when called
/// under `D3D12MA::BlockVector::m_Mutex`).
#[inline]
fn cached_over_budget() -> bool {
    crate::cardmem::cached_figures().is_some_and(|f| f.over_budget())
}

/// Returns the protected `small` spare heap floor (`1` on `low_vram` / `ultra_low_vram`
/// unless `ultra_low_vram && over_budget`, true OOM, `CommitPressure::Critical`,
/// device lost, UMA low host RAM, `LARP_TEXHEAP_SPARES=0`, or `LARP_TEXHEAP_SMALL_FLOOR=0`).
/// Keeps `1 x 4 MiB` (`ultra_low_vram`) or `1 x 8 MiB` (`low_vram`) resident to
/// eliminate synchronous 55–82 ms `CreateHeap` stalls during texture streaming.
#[inline]
const fn small_spare_floor(
    low_vram: bool,
    ultra_low_vram: bool,
    over_budget: bool,
    commit_critical: bool,
    is_oom_or_lost: bool,
    floor_enabled: bool,
    spare_enabled: bool,
    uma_low_ram: bool,
) -> usize {
    if (low_vram || ultra_low_vram)
        && !(ultra_low_vram && over_budget)
        && !commit_critical
        && !is_oom_or_lost
        && floor_enabled
        && spare_enabled
        && !uma_low_ram
    {
        1
    } else {
        0
    }
}

/// Lock-free `small` spare floor query (safe under `D3D12MA::BlockVector::m_Mutex`).
#[inline]
fn small_spare_floor_now() -> usize {
    let avail_ram = crate::host::available_physical_ram();
    let is_uma = crate::host::host().and_then(|h| h.uma_classification()).unwrap_or(false);
    let uma_low_ram = is_uma && avail_ram.is_some_and(|a| a < (512u64 << 20));
    let commit_critical =
        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
    small_spare_floor(
        cached_low_vram(),
        cached_ultra_low_vram(),
        cached_over_budget(),
        commit_critical,
        crate::heaps::device_lost(),
        small_floor_enabled(),
        spare_pool_enabled(),
        uma_low_ram,
    )
}

/// Protected **recycle-only** `reg_non_rtds` spare floor (`<= 8 MiB` regular blocks):
/// - `low_vram` (`<= 8.5 GiB`, `!ultra_low_vram`): retains up to `16 x 8 MiB = 128 MiB` of
///   already-allocated heaps returned from `D3D12MA` during active bursts instead of dumping
///   them to `st.garbage` under `over_target` / `trim_cooldown` / preemptive `TRIM_EXCESS`
///   (`501..600` drops vs `524..584` misses on `8 GB 4K`, incl. a `10 x 8 MiB = 629.5 ms`
///   `CreateHeap` storm across `0.7 s` right after `over-budget reclaim`).
/// - `ultra_low_vram` (`<= 4.5 GiB`): retains `4 x <= 8 MiB = 32 MiB` below budget, and drops
///   to `0` when `over_budget` (`BNT-144`: reclaims `24–32 MiB` off the `BNT-095` cliff).
/// - Idle `>= 15 s` under `>75%` pressure and non-OOM explicit drains cap back to `4` (`32 MiB`),
///   and OOM / `CommitPressure::Critical` / device-lost / unfocused `>= 15 s` drain to `0`.
const REG_RECYCLE_FLOOR_LOW: usize = 16;
const REG_RECYCLE_FLOOR_ULTRA: usize = 4;
const REG_RECYCLE_FLOOR_IDLE: usize = 4;

#[inline]
const fn reg_recycle_floor(
    low_vram: bool,
    ultra_low_vram: bool,
    over_budget: bool,
    regular_block: u64,
    commit_critical: bool,
    is_oom_or_lost: bool,
    spare_enabled: bool,
    uma_low_ram: bool,
) -> usize {
    if regular_block <= (8u64 << 20)
        && !commit_critical
        && !is_oom_or_lost
        && spare_enabled
        && !uma_low_ram
    {
        if ultra_low_vram {
            if over_budget { 0 } else { REG_RECYCLE_FLOOR_ULTRA }
        } else if low_vram {
            REG_RECYCLE_FLOOR_LOW
        } else {
            0
        }
    } else {
        0
    }
}

#[inline]
const fn reg_recycle_idle_floor(reg_floor: usize) -> usize {
    if reg_floor < REG_RECYCLE_FLOOR_IDLE {
        reg_floor
    } else {
        REG_RECYCLE_FLOOR_IDLE
    }
}

/// Lock-free `reg_non_rtds` recycle-only floor query (safe under `D3D12MA::BlockVector::m_Mutex`).
#[inline]
fn reg_recycle_floor_now(regular_block: u64) -> usize {
    let avail_ram = crate::host::available_physical_ram();
    let is_uma = crate::host::host().and_then(|h| h.uma_classification()).unwrap_or(false);
    let uma_low_ram = is_uma && avail_ram.is_some_and(|a| a < (512u64 << 20));
    let commit_critical =
        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
    reg_recycle_floor(
        cached_low_vram(),
        cached_ultra_low_vram(),
        cached_over_budget(),
        regular_block,
        commit_critical,
        crate::heaps::device_lost(),
        spare_pool_enabled(),
        uma_low_ram,
    )
}

#[inline]
fn bucket_floor_for(spec: SpareSpec, regular_block: u64, small_floor: usize, reg_floor: usize) -> usize {
    if is_small_bucket(spec, regular_block) {
        small_floor
    } else if is_reg_non_rtds_bucket(spec, regular_block) {
        reg_floor
    } else {
        0
    }
}

#[cfg(test)]
#[inline]
const fn can_drop_from_bucket(is_small: bool, heaps_in_bucket: usize, small_floor: usize) -> bool {
    !is_small || heaps_in_bucket > small_floor
}

#[inline]
const fn trim_victim_key(heaps_in_bucket: usize, rtds: bool, is_small: bool) -> (usize, bool, bool) {
    (heaps_in_bucket, rtds, !is_small)
}

#[cfg(test)]
fn pick_trim_victim_index(buckets: &[(usize, bool, bool)], small_floor: usize) -> Option<usize> {
    buckets
        .iter()
        .enumerate()
        .filter(|&(_, &(heaps, _, is_small))| heaps > 0 && can_drop_from_bucket(is_small, heaps, small_floor))
        .max_by_key(|&(_, &(heaps, rtds, is_small))| trim_victim_key(heaps, rtds, is_small))
        .map(|(i, _)| i)
}

static LAST_OOM_DRAIN_SEEN: AtomicU64 = AtomicU64::new(0);
static LAST_OOM_BLOCKS_SEEN: AtomicU64 = AtomicU64::new(0);
static LAST_OOM_COMPACT_SEEN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn current_oom_urgent_count() -> u64 {
    let s = crate::cardmem::trim::stats();
    s.urgent_runs.saturating_sub(s.over_budget_urgent)
}

#[inline]
const fn should_log_spare_floor_kept_info(kept: u64) -> bool {
    kept == 1 || kept.is_multiple_of(1024)
}

fn record_spare_floor_kept(source: &'static str, small_floor: usize) {
    let kept = SPARE_FLOOR_KEPT.fetch_add(1, Ordering::Relaxed) + 1;
    if should_log_spare_floor_kept_info(kept) {
        tracing::info!(
            target: "larp_gpu::texheap",
            source,
            small_floor,
            spare_floor_kept = kept,
            small_mb = small_block_size() >> 20,
            low_vram = cached_low_vram(),
            ultra_low_vram = cached_ultra_low_vram(),
            "texheap_small_floor_kept"
        );
    } else {
        tracing::debug!(
            target: "larp_gpu::texheap",
            source,
            small_floor,
            spare_floor_kept = kept,
            small_mb = small_block_size() >> 20,
            low_vram = cached_low_vram(),
            ultra_low_vram = cached_ultra_low_vram(),
            "texheap_small_floor_kept"
        );
    }
}

pub(crate) fn set_compact_refusal_streak(streak: u32) {
    COMPACT_REFUSAL_STREAK.store(streak, Ordering::Relaxed);
}

pub(crate) fn record_compact_backoff_skip(streak: u32, wait_frames: u64) {
    COMPACT_REFUSAL_STREAK.store(streak, Ordering::Relaxed);
    let skips = COMPACT_BACKOFF_SKIPS.fetch_add(1, Ordering::Relaxed) + 1;
    if skips == 1 || skips.is_multiple_of(64) {
        tracing::info!(
            target: "larp_gpu::texheap",
            compact_backoff_skips = skips,
            compact_refusal_streak = streak,
            wait_frames,
            refuse_backoff = refuse_backoff_enabled(),
            "texheap_compact_refusal_backoff"
        );
    }
}

const TRIM_COOLDOWN_BASE_MS: u64 = 5_000;
const TRIM_COOLDOWN_MAX_MS: u64 = 30_000;
const TRIM_STREAK_DEBOUNCE_MS: u64 = 250;
const TRIM_RESET_HEADROOM_BYTES: u64 = 256 << 20;
const TRIM_RESET_CAP_MARGIN_BYTES: u64 = 64 << 20;
const ULTRA_REFILL_MIN_DELAY_MS: u64 = 500;
const TRIM_TS_MASK: u64 = (1u64 << 48) - 1;

#[inline]
const fn trim_reset_headroom_bytes(cap_bytes: u64) -> u64 {
    let needed = cap_bytes.saturating_add(TRIM_RESET_CAP_MARGIN_BYTES);
    if needed > TRIM_RESET_HEADROOM_BYTES {
        needed
    } else {
        TRIM_RESET_HEADROOM_BYTES
    }
}

#[inline]
const fn trim_cooldown_ms_for_streak(streak: u32) -> u64 {
    if streak == 0 {
        0
    } else {
        let raw_shift = streak - 1;
        let shift = if raw_shift > 3 { 3 } else { raw_shift };
        let ms = TRIM_COOLDOWN_BASE_MS.saturating_mul(1u64 << shift);
        if ms > TRIM_COOLDOWN_MAX_MS {
            TRIM_COOLDOWN_MAX_MS
        } else {
            ms
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TrimCooldownState {
    last_trim_ms: u64,
    streak: u32,
}

impl TrimCooldownState {
    fn arm(&mut self, now_ms: u64) {
        let ts = now_ms.max(1) & TRIM_TS_MASK;
        let ts = if ts == 0 { 1 } else { ts };
        let escalate =
            self.last_trim_ms == 0 || ts.saturating_sub(self.last_trim_ms) >= TRIM_STREAK_DEBOUNCE_MS;
        if escalate {
            self.streak = self.streak.saturating_add(1).min(u16::MAX as u32);
        } else if self.streak == 0 {
            self.streak = 1;
        }
        self.last_trim_ms = ts;
    }

    fn is_cooling_down(&self, now_ms: u64) -> bool {
        if self.last_trim_ms == 0 || self.streak == 0 {
            return false;
        }
        let ts = now_ms & TRIM_TS_MASK;
        ts.saturating_sub(self.last_trim_ms) < trim_cooldown_ms_for_streak(self.streak)
    }

    fn reset_on_hit(&mut self) {
        self.last_trim_ms = 0;
        self.streak = 0;
    }

    #[cfg(test)]
    fn try_reset_with_headroom(
        &mut self,
        now_ms: u64,
        figures: Option<crate::cardmem::Figures>,
        required_headroom: u64,
    ) -> bool {
        self.try_reset_with_headroom_ex(now_ms, figures, required_headroom, false, false)
    }

    /// Clears cooldown early (after `1 s` debounce) strictly when VRAM is `<= 65%`
    /// of budget with `required_headroom` to spare, OS commit pressure is `Normal`,
    /// and no excess trim is pending (`BNT-227`: prevents a transient boot RAM dip
    /// before `drivercache` trims from locking `trim_streak=4` for `30 s` at `28%` VRAM).
    fn try_reset_with_headroom_ex(
        &mut self,
        now_ms: u64,
        figures: Option<crate::cardmem::Figures>,
        required_headroom: u64,
        commit_normal: bool,
        trim_excess_zero: bool,
    ) -> bool {
        const EARLY_RESET_DEBOUNCE_MS: u64 = 1_000;
        const EARLY_RESET_MAX_USED_PCT: u64 = 65;
        if self.last_trim_ms == 0 && self.streak == 0 {
            return false;
        }
        let clean = figures.is_some_and(|f| {
            f.budget != 0 && f.used <= f.target().saturating_sub(required_headroom)
        });
        if !clean {
            return false;
        }
        if self.is_cooling_down(now_ms) {
            let ts = now_ms & TRIM_TS_MASK;
            let abundant = figures.is_some_and(|f| {
                f.budget != 0
                    && f.used.saturating_mul(100) <= f.budget.saturating_mul(EARLY_RESET_MAX_USED_PCT)
            });
            if !commit_normal
                || !trim_excess_zero
                || !abundant
                || ts.saturating_sub(self.last_trim_ms) < EARLY_RESET_DEBOUNCE_MS
            {
                return false;
            }
        }
        self.reset_on_hit();
        true
    }
}

#[inline]
const fn pack_trim_cooldown(state: TrimCooldownState) -> u64 {
    let streak = if state.streak > u16::MAX as u32 { u16::MAX as u32 } else { state.streak };
    ((streak as u64) << 48) | (state.last_trim_ms & TRIM_TS_MASK)
}

#[inline]
const fn unpack_trim_cooldown(raw: u64) -> TrimCooldownState {
    TrimCooldownState {
        last_trim_ms: raw & TRIM_TS_MASK,
        streak: (raw >> 48) as u32,
    }
}

/// Packed `(TRIM_STREAK << 48) | LAST_TRIM_MS` so cooldown arm/reset updates
/// are linearizable and lock-free even under `D3D12MA::BlockVector::m_Mutex`.
static TRIM_COOLDOWN: AtomicU64 = AtomicU64::new(0);

#[inline]
fn trim_streak() -> u32 {
    unpack_trim_cooldown(TRIM_COOLDOWN.load(Ordering::Relaxed)).streak
}

#[inline]
fn trim_cooldown_state() -> TrimCooldownState {
    unpack_trim_cooldown(TRIM_COOLDOWN.load(Ordering::Acquire))
}

#[inline]
fn trim_cooldown_active(now_ms: u64) -> bool {
    trim_cooldown_state().is_cooling_down(now_ms)
}

#[inline]
fn ultra_demand_refill_delay_elapsed(cooldown: TrimCooldownState, now_ms: u64) -> bool {
    let ts = now_ms & TRIM_TS_MASK;
    cooldown.is_cooling_down(now_ms)
        && ts.saturating_sub(cooldown.last_trim_ms) >= ULTRA_REFILL_MIN_DELAY_MS
}

/// Only arm the exponential spare-pool cooldown when a drop happened under
/// real VRAM/commit pressure (`TRIM_EXCESS`, `pressure_75`, `over_target`, or
/// `CommitPressure >= Tight`). Routine idle reaping and calm adaptive cap
/// tapers must NOT stall `reg_non_rtds` refill into synchronous `CreateHeap`
/// misses (`texheap_spare_miss: trim_drops=20 cooldown_skips=1154 may_grow=true`).
#[inline]
const fn should_arm_cooldown_on_sweep(
    excess_trim: bool,
    pressure_75: bool,
    over_target: bool,
    commit_tight: bool,
) -> bool {
    excess_trim || pressure_75 || over_target || commit_tight
}

/// Allows demand-driven refill of a completely empty `reg_non_rtds` bucket
/// during cooldown once [`ULTRA_REFILL_MIN_DELAY_MS`] has elapsed and
/// `may_grow` confirms live VRAM headroom — covering `>= 10 GiB` discrete GPUs
/// as well as low-VRAM tiers without changing `ultra_demand_refill_ready`'s
/// strict low/ultra contract.
#[inline]
#[allow(clippy::too_many_arguments)]
fn reg_non_rtds_miss_refill_ready(
    enabled: bool,
    may_grow: bool,
    reg_non_rtds_bucket: bool,
    demand_refill: bool,
    planned: usize,
    cap: usize,
    effective: usize,
    trim_excess: u64,
    commit_critical: bool,
    cooldown: TrimCooldownState,
    now_ms: u64,
) -> bool {
    enabled
        && may_grow
        && reg_non_rtds_bucket
        && demand_refill
        && planned == 0
        && cap > 0
        && effective > 0
        && trim_excess == 0
        && !commit_critical
        && ultra_demand_refill_delay_elapsed(cooldown, now_ms)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ultra_demand_refill_ready(
    enabled: bool,
    ultra_low_vram: bool,
    low_vram: bool,
    demand_refill: bool,
    planned: usize,
    cap: usize,
    effective: usize,
    trim_excess: u64,
    commit_critical: bool,
    cooldown: TrimCooldownState,
    now_ms: u64,
    small_floor_bucket: bool,
    reg_non_rtds_bucket: bool,
) -> bool {
    let tier_ok = ultra_low_vram || (low_vram && (small_floor_bucket || reg_non_rtds_bucket));
    enabled
        && tier_ok
        && demand_refill
        && planned == 0
        && cap > 0
        && (effective > 0 || small_floor_bucket)
        && trim_excess == 0
        && !commit_critical
        && ultra_demand_refill_delay_elapsed(cooldown, now_ms)
}

fn arm_trim_cooldown(now_ms: u64) {
    if !trim_cooldown_enabled() {
        return;
    }
    let _ = TRIM_COOLDOWN.try_update(Ordering::AcqRel, Ordering::Relaxed, |raw| {
        let mut st = unpack_trim_cooldown(raw);
        st.arm(now_ms);
        Some(pack_trim_cooldown(st))
    });
}

fn try_reset_trim_cooldown(now_ms: u64, figures: Option<crate::cardmem::Figures>) {
    let raw = TRIM_COOLDOWN.load(Ordering::Acquire);
    if raw == 0 {
        return;
    }
    let cap_bytes = adaptive_cap_bytes_with_floor(
        cached_spare_target(),
        block_size(),
        cached_low_vram(),
        cached_ultra_low_vram(),
        prewarm_rtds_enabled(),
        small_spare_floor_now(),
    );
    let required_headroom = trim_reset_headroom_bytes(cap_bytes);
    let commit_normal =
        crate::commit_pressure::current() == crate::commit_pressure::CommitPressure::Normal;
    let trim_excess_zero = TRIM_EXCESS.load(Ordering::Acquire) == 0;
    let mut check = unpack_trim_cooldown(raw);
    let was_cooling = check.is_cooling_down(now_ms);
    let prev_streak = check.streak;
    if !check.try_reset_with_headroom_ex(
        now_ms,
        figures,
        required_headroom,
        commit_normal,
        trim_excess_zero,
    ) {
        return;
    }
    let updated = TRIM_COOLDOWN.try_update(Ordering::AcqRel, Ordering::Relaxed, |cur| {
        let mut st = unpack_trim_cooldown(cur);
        st.try_reset_with_headroom_ex(
            now_ms,
            figures,
            required_headroom,
            commit_normal,
            trim_excess_zero,
        )
        .then_some(pack_trim_cooldown(st))
    });
    if updated.is_ok() && was_cooling && prev_streak >= 2 {
        tracing::info!(
            prev_streak,
            used_mb = figures.map_or(0, |f| f.used >> 20),
            budget_mb = figures.map_or(0, |f| f.budget >> 20),
            "texheap: early-reset stuck trim_cooldown under abundant VRAM headroom and Normal commit pressure (BNT-227)"
        );
    }
}

#[inline]
const fn needs_refill_hysteresis(streak: u32, low_or_ultra_vram: bool) -> bool {
    streak > 0 || low_or_ultra_vram
}

/// Extra VRAM headroom below `cardmem::Figures::target()` required before
/// `cardmem::finish_look_refresh` notifies the spare prewarmer to refill.
#[inline]
pub(crate) fn refill_headroom_margin(block: u64) -> u64 {
    if trim_cooldown_enabled()
        && needs_refill_hysteresis(trim_streak(), cached_low_vram() || cached_ultra_low_vram())
    {
        block.saturating_mul(2)
    } else {
        0
    }
}

/// Pure adaptive spare-target curve combining `LARP_TEXHEAP_SPARES`, live VRAM
/// `%` of `cardmem::Figures::target()`, ultra-low-VRAM (`<= 4.5 GiB`) capping,
/// and severe physical RAM pressure taper:
/// - `ultra_low_vram` (`<= 4,608 MiB`): `2` (`< 65%`: 1 non-RTDS + 1 RTDS + 1 small = `72 MiB`),
///   `1` (`65–79%`), `0` (`>= 80%`).
/// - `< 65%` (boot & initial world streaming): `12` spares (`10 non-RTDS + 2 RTDS`)
///   so 10-heap world-entry texture bursts hit zero synchronous 50 ms `CreateHeap` convoys.
/// - `65–82%`: `6` spares (`4 non-RTDS + 2 RTDS`).
/// - `83–91%`: `4` spares (`3 non-RTDS + 1 RTDS`) — absorbs 1440p cutscene/streaming bursts
///   with zero `texheap_spare_miss` while saving ~256 MiB vs flat 12 spares.
/// - `92–97%`: `3` spares (`2 non-RTDS + 1 RTDS`, strictly gated by `may_grow(block)`).
/// - `>= 98%`: `1` emergency non-RT/DS spare (`0` when over target by `>= 2 * block`).
#[inline]
fn adaptive_spare_target_for_tier(
    env_override: Option<usize>,
    used_pct: Option<u32>,
    avail_ram: Option<u64>,
    is_uma: bool,
    ultra_low_vram: bool,
) -> usize {
    const MIB: u64 = 1024 * 1024;
    let base = match env_override {
        Some(0) => return 0,
        Some(v) => v.min(16),
        None if ultra_low_vram => match used_pct {
            Some(pct) if pct >= 80 => 0,
            Some(pct) if pct >= 65 => 1,
            _ => 2,
        },
        None => match used_pct {
            Some(pct) if pct >= 98 => 1,
            Some(pct) if pct >= 92 => 3,
            Some(pct) if pct >= 83 => 4,
            Some(pct) if pct >= 65 => 6,
            _ => 12,
        },
    };
    // `D3D12_HEAP_TYPE_DEFAULT` texture heaps reside in dedicated VRAM on discrete
    // GPUs (governed by `used_pct` / `may_grow`), not host RAM. Only taper aggressively
    // on host RAM at 512/1024 MiB on UMA APUs; discrete GPUs keep >= 8 total spares
    // (guaranteeing >= 4 regular non-RTDS spares alongside small/large/RTDS coverage)
    // down to 128 MiB free host RAM and >= 4 below 128 MiB so transient host-RAM dips
    // (e.g. startup `.nvph` mapping) never starve VRAM spares into CreateHeap convoys.
    if is_uma {
        match avail_ram {
            Some(avail) if avail < 512 * MIB => 0,
            Some(avail) if avail < 1024 * MIB => base.min(2),
            _ => base,
        }
    } else {
        match avail_ram {
            Some(avail) if avail < 128 * MIB => base.min(4),
            Some(avail) if avail < 512 * MIB => base.min(8),
            _ => base,
        }
    }
}

#[cfg(test)]
#[inline]
fn adaptive_spare_target_for(
    env_override: Option<usize>,
    used_pct: Option<u32>,
    avail_ram: Option<u64>,
    is_uma: bool,
) -> usize {
    adaptive_spare_target_for_tier(env_override, used_pct, avail_ram, is_uma, false)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_effective_spare_guards_for_tier(
    env_override: Option<usize>,
    mut base: usize,
    used_pct: Option<u32>,
    avail_ram: Option<u64>,
    is_uma: bool,
    ultra_low_vram: bool,
    vram_headroom_2g: bool,
    may_grow: bool,
    settling: bool,
    trim_active: bool,
    over_target: bool,
    world_frames: u64,
    commit: crate::commit_pressure::CommitPressure,
) -> usize {
    const MIB: u64 = 1024 * 1024;
    let runway_ram_ok = if is_uma {
        avail_ram.is_none_or(|avail| avail >= 1024 * MIB)
    } else {
        (vram_headroom_2g && commit < crate::commit_pressure::CommitPressure::Critical && may_grow)
            || avail_ram.is_none_or(|avail| avail >= 512 * MIB)
    };
    // Keep initial world-entry streaming runway warm (>= 10 spares) during the
    // first 30 world frames ONLY when dedicated VRAM genuinely has >= 2 GiB
    // headroom (and is not `ultra_low_vram`), VRAM < 80%, and physical RAM >= floor
    // so slow boot / post-settling on 3–4 GB cards never blasts 10 spares (~368 MiB).
    if env_override.is_none()
        && !ultra_low_vram
        && vram_headroom_2g
        && world_frames < 30
        && used_pct.is_none_or(|pct| pct < 80)
        && runway_ram_ok
    {
        base = base.max(10);
    }
    // Only clamp spares to 2 during the 60 s startup settling window when VRAM
    // headroom is genuinely tight (< 2 GiB free); high-headroom GPUs (12–32 GB)
    // keep their spare runway so world entry doesn't hit 50–120 ms CreateHeap stalls!
    if env_override.is_none() && settling && !vram_headroom_2g {
        base = base.min(2);
    }
    if env_override.is_none() && (trim_active || over_target) {
        base = base.min(1);
    }
    // W9A-9 (`02-larpcity #123`): under Windows commit pressure, drop empty texture
    // heaps to floor on UMA or at `Critical`. On discrete GPUs with >= 2 GiB dedicated
    // VRAM headroom and `may_grow`, `Tight` keeps an anti-hitch spare floor (10 during
    // world entry, 8 in steady state) because `DEFAULT` heaps reside in VRAM, not RAM.
    if commit >= crate::commit_pressure::CommitPressure::Critical {
        base = 0;
    } else if commit >= crate::commit_pressure::CommitPressure::Tight {
        if !is_uma && !ultra_low_vram && vram_headroom_2g && may_grow {
            let cap = if world_frames < 30 && used_pct.is_none_or(|pct| pct < 80) { 10 } else { 8 };
            base = base.min(cap);
        } else {
            base = 0;
        }
    }
    base
}

#[cfg(test)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_effective_spare_guards(
    env_override: Option<usize>,
    base: usize,
    used_pct: Option<u32>,
    avail_ram: Option<u64>,
    is_uma: bool,
    vram_headroom_2g: bool,
    may_grow: bool,
    settling: bool,
    trim_active: bool,
    over_target: bool,
    world_frames: u64,
    commit: crate::commit_pressure::CommitPressure,
) -> usize {
    apply_effective_spare_guards_for_tier(
        env_override,
        base,
        used_pct,
        avail_ram,
        is_uma,
        false,
        vram_headroom_2g,
        may_grow,
        settling,
        trim_active,
        over_target,
        world_frames,
        commit,
    )
}

#[cfg(test)]
#[inline]
fn adaptive_spare_target(env_override: Option<usize>, used_pct: Option<u32>, avail_ram: Option<u64>) -> usize {
    adaptive_spare_target_for(env_override, used_pct, avail_ram, true)
}

/// 256 MiB hysteresis band on spare-target lowering (`27-cnf-kittygasm 99a6382`)
/// so small frame-to-frame VRAM dips never thrash spare heap create/destroy.
const SPARE_HYSTERESIS_BYTES: u64 = 256 << 20;
static LAST_SPARE_TARGET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static LAST_MAY_GROW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
static LAST_LOW_VRAM: AtomicBool = AtomicBool::new(false);
static LAST_ULTRA_LOW_VRAM: AtomicBool = AtomicBool::new(false);

/// Lock-free cached `cardmem::low_vram()` safe under `D3D12MA::BlockVector::m_Mutex`.
#[inline]
fn cached_low_vram() -> bool {
    LAST_LOW_VRAM.load(Ordering::Relaxed)
}

/// Lock-free cached ultra-low-VRAM flag (`<= 4,608 MiB` budget).
#[inline]
fn cached_ultra_low_vram() -> bool {
    LAST_ULTRA_LOW_VRAM.load(Ordering::Relaxed)
}

/// Lock-free spare target safe to call while `D3D12MA::BlockVector::m_Mutex` is held
/// (`larp_texheap_take_spare`): never invokes `cardmem::may_grow()`, `cardmem::over_target()`,
/// or `cardmem::figures()`, which can re-enter `D3D12MA::Pool::GetEmptyBlockBytes()` and
/// self-deadlock on the non-recursive SRWLOCK.
fn cached_spare_target() -> usize {
    let prev = LAST_SPARE_TARGET.load(Ordering::Relaxed);
    if prev != 0 {
        return prev;
    }
    let env = spare_target_env();
    let figures = crate::cardmem::cached_figures();
    let used_pct = crate::cardmem::used_target_percent();
    let avail_ram = crate::host::available_physical_ram();
    let is_uma = crate::host::host().and_then(|h| h.uma_classification()).unwrap_or(false);
    let ultra_low_vram = figures
        .map_or_else(cached_ultra_low_vram, |f| is_ultra_low_vram_budget(f.budget));
    let raw = adaptive_spare_target_for_tier(env, used_pct, avail_ram, is_uma, ultra_low_vram);
    let vram_headroom_2g = figures.is_some_and(|f| f.budget.saturating_sub(f.used) >= (2u64 << 30));
    let over_target = figures.is_some_and(|f| f.budget != 0 && f.used > f.target());
    apply_effective_spare_guards_for_tier(
        env,
        raw,
        used_pct,
        avail_ram,
        is_uma,
        ultra_low_vram,
        vram_headroom_2g,
        LAST_MAY_GROW.load(Ordering::Relaxed),
        crate::cardmem::settling(),
        TRIM_EXCESS.load(Ordering::Acquire) > 0,
        over_target,
        crate::hitch::world_frames_drawn(),
        crate::commit_pressure::current(),
    )
}

fn apply_spare_hysteresis(
    raw: usize,
    previous: usize,
    figures: Option<crate::cardmem::Figures>,
    env_override: Option<usize>,
    avail_ram: Option<u64>,
    is_uma: bool,
    ultra_low_vram: bool,
) -> usize {
    if env_override.is_some() || raw >= previous {
        return raw;
    }
    let Some(f) = figures else {
        return raw;
    };
    let target = f.target();
    if f.used > target || target == 0 {
        return raw;
    }
    // Re-evaluate `adaptive_spare_target_for_tier` with 256 MiB of hysteresis headroom;
    // only drop `previous` once even the padded percentage crosses the threshold.
    let padded_used = f.used.saturating_sub(SPARE_HYSTERESIS_BYTES);
    let padded_pct = ((padded_used.saturating_mul(100)) / target).min(u32::MAX as u64) as u32;
    let padded = adaptive_spare_target_for_tier(None, Some(padded_pct), avail_ram, is_uma, ultra_low_vram);
    if padded < previous { padded } else { previous }
}

fn effective_spare_target() -> usize {
    let env = spare_target_env();
    let figures = crate::cardmem::cached_figures().or_else(crate::cardmem::figures);
    let ultra_low_vram = figures.is_some_and(|f| is_ultra_low_vram_budget(f.budget));
    LAST_ULTRA_LOW_VRAM.store(ultra_low_vram, Ordering::Relaxed);
    if trim_cooldown_enabled() {
        try_reset_trim_cooldown(crate::host::now_ms(), figures);
    }
    let used_pct = crate::cardmem::used_target_percent().or_else(|| {
        figures.map(|f| {
            let target = f.target();
            if target == 0 {
                100
            } else {
                ((f.used.saturating_mul(100)) / target).min(u64::from(u32::MAX)) as u32
            }
        })
    });
    let avail_ram = crate::host::available_physical_ram();
    let is_uma = crate::host::host().and_then(|h| h.uma_classification()).unwrap_or(false);
    let raw = adaptive_spare_target_for_tier(env, used_pct, avail_ram, is_uma, ultra_low_vram);
    let vram_headroom_2g = figures.is_some_and(|f| f.budget.saturating_sub(f.used) >= (2u64 << 30));
    let may_grow = crate::cardmem::may_grow(block_size());
    LAST_MAY_GROW.store(may_grow, Ordering::Relaxed);
    LAST_LOW_VRAM.store(crate::cardmem::low_vram(), Ordering::Relaxed);
    let settling = crate::cardmem::settling();
    let trim_active = TRIM_EXCESS.load(Ordering::Acquire) > 0;
    let over_target = crate::cardmem::over_target();
    let commit = crate::commit_pressure::current();
    let base = apply_effective_spare_guards_for_tier(
        env,
        raw,
        used_pct,
        avail_ram,
        is_uma,
        ultra_low_vram,
        vram_headroom_2g,
        may_grow,
        settling,
        trim_active,
        over_target,
        crate::hitch::world_frames_drawn(),
        commit,
    );
    let prev = LAST_SPARE_TARGET.load(Ordering::Relaxed);
    let next = if env.is_none()
        && !ultra_low_vram
        && !settling
        && !trim_active
        && !over_target
        && commit == crate::commit_pressure::CommitPressure::Normal
    {
        apply_spare_hysteresis(base, prev, figures, env, avail_ram, is_uma, ultra_low_vram)
    } else {
        base
    };
    LAST_SPARE_TARGET.store(next, Ordering::Relaxed);
    next
}

/// Whether title texture objects (`resource.rs::host_texture`) sub-allocate from
/// D3D12MA 64 MiB heaps via `CreatePlacedResource2` instead of WDDM-blocking
/// `CreateCommittedResource3` (`LARP_PLACED_TITLE_TEXTURES`, default ON).
pub(crate) fn placed_title_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_PLACED_TITLE_TEXTURES").ok().as_deref(),
            Some("0" | "false" | "off")
        )
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SpareSpec {
    size: u64,
    alignment: u64,
    flags: u32,
}

struct SpareHeap {
    heap: ID3D12Heap,
    /// True once `larp-texheap-warm` demoted this cold non-RT/DS spare heap to
    /// `D3D12_RESIDENCY_PRIORITY_LOW` so WDDM evicts idle spares before live pools.
    cold_demoted: bool,
}

struct SpareBucket {
    spec: SpareSpec,
    heaps: Vec<SpareHeap>,
    in_flight: usize,
    demand_refill: bool,
    last_used_ms: u64,
}

const SPARE_IDLE_REAP_MS: u64 = 15_000;
const SPARE_COLD_IDLE_MS: u64 = 60_000;
static SPARE_FOCUS_LOST_AT_MS: AtomicU64 = AtomicU64::new(0);
static SPARE_PRESSURE_75: AtomicBool = AtomicBool::new(false);
static SPARE_UNFOCUSED_TRIM_DONE: AtomicBool = AtomicBool::new(false);
static SPARE_IDLE_TICK_MS: AtomicU64 = AtomicU64::new(0);
static SPARE_COLD_DEMOTED_LOW: AtomicU64 = AtomicU64::new(0);

/// Pure policy returning true when a retained non-RT/DS spare texture heap has
/// sat idle for `>= 15 s` (`SPARE_IDLE_REAP_MS`) and should be demoted to
/// `D3D12_RESIDENCY_PRIORITY_LOW`. Requiring the same `15 s` idle grace as
/// [`spare_bucket_idle_reap_count`] prevents immediate `NORMAL <-> LOW`
/// residency thrash when Windows denies initial borderless foreground focus
/// while actively rendering. RT/DS spare heaps stay `Critical` so frame-start
/// render targets never stall on WDDM page-in.
#[inline]
const fn should_demote_spare_cold(
    last_used_ms: u64,
    now_ms: u64,
    _focused: bool,
    is_rtds_bucket: bool,
) -> bool {
    if is_rtds_bucket {
        return false;
    }
    now_ms.saturating_sub(last_used_ms) >= SPARE_IDLE_REAP_MS
}

/// Priority assigned to newly pre-warmed spare texture heaps: RT/DS stays
/// `Critical`; non-RT/DS read-only streamed texture heaps use `Streamed`
/// (`LOW | 0x8000`) when active (above cold spares, below DLSS/FSR/FG).
#[inline]
const fn spare_heap_creation_priority(
    is_rtds_bucket: bool,
    streamed_first: bool,
) -> Option<crate::residency::Priority> {
    if is_rtds_bucket {
        Some(crate::residency::Priority::Critical)
    } else if streamed_first {
        Some(crate::residency::Priority::Streamed)
    } else {
        None
    }
}

/// Restores a previously `LOW`-demoted non-RT/DS texture spare heap back to
/// `Priority::Streamed` (`LOW | 0x8000`) when streamed-first is active, or
/// `D3D12_RESIDENCY_PRIORITY_NORMAL` otherwise, when popped for active allocation.
/// Must be called strictly outside `pool.state` (never on descriptor heaps).
fn restore_spare_heap_residency(heap: &ID3D12Heap) {
    let Some(host) = crate::host::host_if_initialized() else {
        return;
    };
    let _ = crate::residency::set_texheap_residency(&host.device, heap, false);
}

/// Pure policy returning how many idle heaps to reap from a spare bucket:
/// - Under local or discrete shared `>75%` pressure: reap excess above `small_floor`
///   once unused for `>= 15 s` (`SPARE_IDLE_REAP_MS`).
/// - When unfocused AND unused for `>= 15 s` (`SPARE_IDLE_REAP_MS`), OR unused for
///   `>= 60 s` (`SPARE_COLD_IDLE_MS`): reap cold container heaps (retaining
///   `small_floor` only while focused and non-critical). Requiring the `15 s` idle
///   grace when unfocused prevents immediate thrash loops when Windows denies
///   initial borderless foreground focus while actively rendering.
#[inline]
const fn spare_bucket_idle_reap_count(
    len: usize,
    last_used_ms: u64,
    now_ms: u64,
    focused: bool,
    pressure_75: bool,
    small_floor: usize,
    is_small: bool,
    commit_critical: bool,
) -> usize {
    if len == 0 {
        return 0;
    }
    let idle_ms = now_ms.saturating_sub(last_used_ms);
    let cold_or_unfocused =
        (!focused && idle_ms >= SPARE_IDLE_REAP_MS) || idle_ms >= SPARE_COLD_IDLE_MS;
    let pressured_idle = pressure_75 && idle_ms >= SPARE_IDLE_REAP_MS;
    if !cold_or_unfocused && !pressured_idle {
        return 0;
    }
    let keep = if is_small && focused && !commit_critical {
        small_floor
    } else {
        0
    };
    len.saturating_sub(keep)
}

#[inline]
const fn should_drain_unfocused_spares(lost_at_ms: u64, now_ms: u64) -> bool {
    lost_at_ms != 0 && now_ms.saturating_sub(lost_at_ms) >= SPARE_IDLE_REAP_MS
}

/// Receives periodic focus and split `>75%` local/shared pressure updates from
/// `cardmem::finish_look_refresh`, waking `larp-texheap-warm` to reap idle spare
/// heaps (`15 s` under `>75%`, `>60 s` cold, or focus-loss container trim).
pub(crate) fn note_focus_and_pressure_tick(now_ms: u64, focused: bool, pressure_75: bool) {
    SPARE_PRESSURE_75.store(pressure_75, Ordering::Relaxed);
    if focused {
        SPARE_FOCUS_LOST_AT_MS.store(0, Ordering::Relaxed);
        SPARE_UNFOCUSED_TRIM_DONE.store(false, Ordering::Relaxed);
    } else {
        let _ = SPARE_FOCUS_LOST_AT_MS.compare_exchange(
            0,
            now_ms.max(1),
            Ordering::Relaxed,
            Ordering::Relaxed,
        );
    }
    let prev = SPARE_IDLE_TICK_MS.load(Ordering::Relaxed);
    let focus_just_lost = !focused && !SPARE_UNFOCUSED_TRIM_DONE.load(Ordering::Relaxed);
    if (focus_just_lost || now_ms.saturating_sub(prev) >= 5_000)
        && SPARE_IDLE_TICK_MS
            .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        if let Some(pool) = SPARE_POOL.get() {
            pool.wake.notify_all();
        }
    }
}

struct SpareState {
    buckets: Vec<SpareBucket>,
    warming_workers: usize,
}

// SAFETY: `ID3D12Heap` is free-threaded.
unsafe impl Send for SpareState {}

struct SparePool {
    state: Mutex<SpareState>,
    wake: Condvar,
}

const DEALLOC_URGENT_QUEUE_DEPTH: usize = 32;
const DEALLOC_MAX_PAUSE: std::time::Duration = std::time::Duration::from_millis(2);

/// Driver-yield pause between individual off-thread `ID3D12Heap::drop` calls
/// (`WL-A09` / `09-darner e2781bed`): leaves the WDDM kernel lock open to
/// foreground `CreateHeap` calls unless the queue is empty, an OOM flush is
/// active, or VRAM is short with deep backlog (`waiting > 32`).
#[inline]
fn dealloc_pause(
    took: std::time::Duration,
    waiting: usize,
    vram_short: bool,
    flushing: bool,
) -> std::time::Duration {
    if flushing || waiting == 0 || (vram_short && waiting > DEALLOC_URGENT_QUEUE_DEPTH) {
        std::time::Duration::ZERO
    } else {
        took.min(DEALLOC_MAX_PAUSE)
    }
}

struct DeallocHeap(ID3D12Heap);
// SAFETY: `ID3D12Heap` is free-threaded COM.
unsafe impl Send for DeallocHeap {}

struct DeallocInner<T> {
    worked: bool,
    items: VecDeque<T>,
}

struct DeallocQueue<T> {
    inner: Mutex<DeallocInner<T>>,
    wake: Condvar,
    flush_depth: AtomicU32,
}

impl<T: Send> DeallocQueue<T> {
    const fn new() -> Self {
        Self {
            inner: Mutex::new(DeallocInner {
                worked: false,
                items: VecDeque::new(),
            }),
            wake: Condvar::new(),
            flush_depth: AtomicU32::new(0),
        }
    }

    /// Enqueues `items` onto the dedicated low-priority deallocator thread, or
    /// bypasses deferral and drops them synchronously outside all locks when
    /// `bypass_deferral` is true (VRAM tight/OOM), a flush is active, or no
    /// worker is running. Returns `(deferred_count, sync_dropped_count)`.
    fn enqueue(&self, items: impl IntoIterator<Item = T>, bypass_deferral: bool) -> (usize, usize) {
        let batch: Vec<T> = items.into_iter().collect();
        if batch.is_empty() {
            return (0, 0);
        }
        if bypass_deferral || self.flush_depth.load(Ordering::Acquire) > 0 {
            let n = batch.len();
            drop(batch);
            return (0, n);
        }
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !q.worked {
            drop(q);
            let n = batch.len();
            drop(batch);
            return (0, n);
        }
        let n = batch.len();
        q.items.extend(batch);
        drop(q);
        self.wake.notify_one();
        (n, 0)
    }

    /// Enqueues `items` strictly without ever dropping inline while the worker
    /// is marked live (used inside `D3D12MA::BlockVector::m_Mutex` so
    /// `ID3D12Heap::Release` never runs under D3D12MA's pool lock).
    fn enqueue_deferred_only(&self, items: impl IntoIterator<Item = T>) {
        let batch: Vec<T> = items.into_iter().collect();
        if batch.is_empty() {
            return;
        }
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !q.worked {
            drop(q);
            drop(batch);
            return;
        }
        q.items.extend(batch);
        drop(q);
        self.wake.notify_one();
    }

    /// Synchronously drains and drops ALL queued items strictly outside the
    /// queue mutex (`NS3-9.4` / `20-tequila 278bccfa` OOM retry flush).
    fn flush_sync(&self) -> usize {
        struct Guard<'a>(&'a AtomicU32);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.flush_depth.fetch_add(1, Ordering::AcqRel);
        let _guard = Guard(&self.flush_depth);
        let drained: Vec<T> = {
            let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            q.items.drain(..).collect()
        };
        let n = drained.len();
        drop(drained);
        n
    }

    /// Dedicated worker loop: pops and drops one item at a time outside the
    /// mutex with driver-yield pacing ([`dealloc_pause`]).
    fn work(&self, keep_running: impl Fn() -> bool, is_vram_short: impl Fn() -> bool) {
        let mut q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        q.worked = true;
        loop {
            while let Some(item) = q.items.pop_front() {
                let waiting = q.items.len();
                drop(q);
                let began = std::time::Instant::now();
                drop(item);
                let pause = dealloc_pause(
                    began.elapsed(),
                    waiting,
                    is_vram_short(),
                    self.flush_depth.load(Ordering::Acquire) > 0,
                );
                if !pause.is_zero() {
                    std::thread::sleep(pause);
                }
                q = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            }
            if !keep_running() {
                q.worked = false;
                return;
            }
            q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
}

static TEXHEAP_DEALLOC: DeallocQueue<DeallocHeap> = DeallocQueue::new();

#[inline]
const fn should_bypass_texheap_deferral(
    is_oom: bool,
    commit_critical: bool,
    device_lost: bool,
    over_budget_ms: u64,
) -> bool {
    is_oom
        || commit_critical
        || device_lost
        || over_budget_ms >= crate::heaps::OVER_BUDGET_GRACE_MS
}

#[inline]
fn is_texheap_vram_short() -> bool {
    let commit_critical =
        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
    let device_lost = crate::heaps::device_lost();
    let over_budget_ms = if commit_critical || device_lost {
        0
    } else {
        crate::heaps::observe_over_budget_ms(crate::host::now_ms())
    };
    should_bypass_texheap_deferral(false, commit_critical, device_lost, over_budget_ms)
}

fn start_dealloc_worker() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        // Mark live BEFORE spawn so concurrent D3D12MA callbacks never fall
        // back to inline `ID3D12Heap::Release` under `BlockVector::m_Mutex`.
        {
            let mut q = TEXHEAP_DEALLOC.inner.lock().unwrap_or_else(|e| e.into_inner());
            q.worked = true;
        }
        let spawned = std::thread::Builder::new()
            .name("larp-texheap-dealloc".into())
            .spawn(|| {
                #[cfg(windows)]
                // SAFETY: lowers only this background texture-heap deallocator thread's priority.
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                TEXHEAP_DEALLOC.work(|| true, is_texheap_vram_short);
            });
        if spawned.is_err() {
            let drained: Vec<DeallocHeap> = {
                let mut q = TEXHEAP_DEALLOC.inner.lock().unwrap_or_else(|e| e.into_inner());
                q.worked = false;
                q.items.drain(..).collect()
            };
            drop(drained);
        }
    });
}

fn enqueue_texheap_dealloc(heaps: impl IntoIterator<Item = ID3D12Heap>, bypass_deferral: bool) {
    let iter = heaps.into_iter().map(DeallocHeap);
    if !bypass_deferral {
        start_dealloc_worker();
    }
    let _ = TEXHEAP_DEALLOC.enqueue(iter, bypass_deferral);
}

/// Synchronously flushes all pending deferred texture-heap drops outside locks
/// (`NS3-9.4` / `20-tequila 278bccfa` OOM retry flush).
pub(crate) fn flush_deferred_drops_now() -> usize {
    TEXHEAP_DEALLOC.flush_sync()
}

thread_local! {
    /// While `Some`, `larp_texheap_return_heap` captures freed D3D12MA heaps
    /// here instead of re-recycling into `SPARE_POOL` or deferring off-thread,
    /// so OOM [`drain_empty_blocks_now`] drops them synchronously right after
    /// `larp_d3d12ma_keep_empty` unlocks `D3D12MA::BlockVector::m_Mutex`.
    static OOM_SYNC_DROP_HEAPS: std::cell::RefCell<Option<Vec<ID3D12Heap>>> =
        const { std::cell::RefCell::new(None) };
}

struct OomSyncDropGuard {
    prev: Option<Vec<ID3D12Heap>>,
}

impl OomSyncDropGuard {
    fn enter() -> Self {
        let prev = OOM_SYNC_DROP_HEAPS.with(|cell| cell.borrow_mut().replace(Vec::new()));
        Self { prev }
    }

    fn finish(mut self) -> Vec<ID3D12Heap> {
        let prev = self.prev.take();
        OOM_SYNC_DROP_HEAPS
            .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), prev))
            .unwrap_or_default()
    }
}

impl Drop for OomSyncDropGuard {
    fn drop(&mut self) {
        let prev = self.prev.take();
        let leftover = OOM_SYNC_DROP_HEAPS
            .with(|cell| std::mem::replace(&mut *cell.borrow_mut(), prev));
        drop(leftover);
    }
}

#[inline]
fn try_capture_oom_sync_drop(heap: ID3D12Heap) -> Option<ID3D12Heap> {
    let mut slot = Some(heap);
    let captured = OOM_SYNC_DROP_HEAPS.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut()
            && let Some(vec) = guard.as_mut()
        {
            if let Some(h) = slot.take() {
                vec.push(h);
            }
            true
        } else {
            false
        }
    });
    if captured { None } else { slot }
}

static SPARE_POOL: OnceLock<Arc<SparePool>> = OnceLock::new();
static SPARE_HITS: AtomicU64 = AtomicU64::new(0);
static SPARE_RECYCLED: AtomicU64 = AtomicU64::new(0);
static SPARE_REG_RECYCLE_KEPT: AtomicU64 = AtomicU64::new(0);
static SPARE_REG_GARBAGE_DROPPED: AtomicU64 = AtomicU64::new(0);
static SPARE_MISSES: AtomicU64 = AtomicU64::new(0);
static SPARE_BYTES: AtomicU64 = AtomicU64::new(0);
// Stage 0 per-category spare telemetry (`[RegNonRtds, RegRtds, Small, Large]`).
static SPARE_HITS_BY_KIND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SPARE_MISSES_BY_KIND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SPARE_WARMED_BY_KIND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SPARE_DROPPED_POST: AtomicU64 = AtomicU64::new(0);
static SPARE_MAY_GROW_DENIED: AtomicU64 = AtomicU64::new(0);
static SPARE_CREATE_FAIL: AtomicU64 = AtomicU64::new(0);
static SPARE_TRIM_DROPS: AtomicU64 = AtomicU64::new(0);
static SPARE_COOLDOWN_SKIPS: AtomicU64 = AtomicU64::new(0);
static SPARE_ULTRA_DEMAND_REFILLS: AtomicU64 = AtomicU64::new(0);
static SPARE_FLOOR_KEPT: AtomicU64 = AtomicU64::new(0);
static COMPACT_BACKOFF_SKIPS: AtomicU64 = AtomicU64::new(0);
static COMPACT_REFUSAL_STREAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Excess VRAM bytes to trim off idle spare heaps (0 = no trim requested).
static TRIM_EXCESS: AtomicU64 = AtomicU64::new(0);
/// One-shot eviction-recovery pass queued when PDH saw `>= 192 MiB` evicted
/// to shared RAM and local VRAM headroom held positive for `>= 10 s`.
static EVICTION_RECOVERY_PENDING: AtomicBool = AtomicBool::new(false);
static EVICTION_RECOVERY_PASSES: AtomicU64 = AtomicU64::new(0);
/// True while at least one known bucket is below its spare target (fast-path
/// gate for `notify_headroom` so steady-state frames take zero locks).
static SPARE_NEEDED: AtomicBool = AtomicBool::new(false);
/// True while an empty `ultra_low_vram` bucket recorded a live `take_spare` miss
/// during post-trim cooldown and awaits a single demand-driven off-thread refill.
static ULTRA_REFILL_PENDING: AtomicBool = AtomicBool::new(false);

/// Extra headroom below `cardmem::Figures::target()` required before the
/// background prewarmer mints *additional* spare heaps. Non-RT/DS keeps `0`
/// extra headroom for `have < 2` (so both spares covering the 4 non-RT/DS
/// shards use exact `may_grow(block)`), and RT/DS keeps `0` for `have == 0`;
/// further spares require 1 full `block` of extra headroom.
#[inline]
fn prewarm_headroom(have: usize, block: u64, is_rtds: bool) -> u64 {
    if is_rtds {
        if have == 0 { 0 } else { block }
    } else if have < 2 {
        0
    } else {
        block
    }
}

/// Refill-aware headroom check: when `extra_hysteresis` is active (`TRIM_STREAK > 0`
/// or `low_vram` / `ultra_low_vram`), requires at least `2 * regular_block` extra
/// margin below `target()` so minting a spare cannot push VRAM right back over `target()`.
#[inline]
fn prewarm_headroom_for(
    have: usize,
    spec_size: u64,
    regular_block: u64,
    is_rtds: bool,
    extra_hysteresis: bool,
) -> u64 {
    let base = prewarm_headroom(have, spec_size, is_rtds);
    if extra_hysteresis {
        base.max(regular_block.saturating_mul(2))
    } else {
        base
    }
}

/// Computes how many spare heaps to drop when VRAM exceeds `target()` by
/// `excess` bytes: trims only enough heaps to cover `excess`, retaining one
/// emergency anti-hitch spare under minor overshoots (`excess < 2 * block`)
/// while dropping everything under heavy pressure (`excess >= 2 * block`).
#[inline]
fn heaps_to_trim(total_heaps: usize, excess: u64, block: u64) -> usize {
    if total_heaps == 0 || excess == 0 || block == 0 {
        return 0;
    }
    if excess >= 2 * block {
        return total_heaps;
    }
    let want = excess.div_ceil(block) as usize;
    want.min(total_heaps.saturating_sub(1))
}

#[inline]
fn is_rtds(spec: SpareSpec) -> bool {
    // Note: ALLOW_ONLY_RT_DS_TEXTURES (0x84) and ALLOW_ONLY_NON_RT_DS_TEXTURES (0x44)
    // both share the DENY_BUFFERS bit (0x04), so testing `(flags & ALLOW_ONLY_RT_DS_TEXTURES) != 0`
    // falsely classifies non-RTDS texture heaps as RTDS! Check the deny bits directly.
    let deny_non_rtds = D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES.0 as u32;
    let deny_rtds = D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES.0 as u32;
    (spec.flags & deny_non_rtds) != 0 && (spec.flags & deny_rtds) == 0
}

#[inline]
pub(crate) const fn small_block_size_for(block: u64) -> u64 {
    let quarter = block / 4;
    let lo = 4 << 20;
    let hi = 16 << 20;
    let clamped = if quarter < lo {
        lo
    } else if quarter > hi {
        hi
    } else {
        quarter
    };
    if clamped < block { clamped } else { block }
}

#[inline]
pub(crate) fn small_block_size() -> u64 {
    small_block_size_for(block_size())
}

#[inline]
const fn large_block_size_for_tier(block: u64, ultra_low_blocks: bool, ultra_large_mb_val: u64) -> u64 {
    let doubled = block.saturating_mul(2);
    // On `ultra_low_vram` (<= 4.5 GiB), default the large-pool floor to 16 MiB
    // even at 8 MiB regular blocks (`LARP_TEXHEAP_ULTRA_LARGE_MB=16..=64`); keep
    // 64 MiB otherwise (including 8 GB DXR GPUs, where 16 MiB + MinBlockCount=0
    // caused 2.3x `d3d12ma_tex` / 4.7x `create_tex` regression on Blackwell). Must mirror `shim.cpp`.
    let floor = if ultra_low_blocks {
        let mb = if ultra_large_mb_val < 16 {
            16
        } else if ultra_large_mb_val > 64 {
            64
        } else {
            ultra_large_mb_val
        };
        mb << 20
    } else {
        64 << 20
    };
    if doubled > floor { doubled } else { floor }
}

#[cfg(test)]
#[inline]
const fn large_block_size_for(block: u64) -> u64 {
    large_block_size_for_tier(block, false, ULTRA_LARGE_MB_DEFAULT)
}

#[inline]
pub(crate) fn large_block_size() -> u64 {
    let cfg = block_config();
    large_block_size_for_tier(cfg.block, cfg.ultra_low_blocks, cfg.ultra_large_mb)
}

#[inline]
fn is_pooled_block_size(size: u64) -> bool {
    size == block_size() || size == large_block_size() || size == small_block_size()
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
enum SpareKind {
    RegNonRtds = 0,
    RegRtds = 1,
    Small = 2,
    Large = 3,
}

impl SpareKind {
    const fn label(self) -> &'static str {
        match self {
            Self::RegNonRtds => "reg_non_rtds",
            Self::RegRtds => "reg_rtds",
            Self::Small => "small",
            Self::Large => "large",
        }
    }
}

#[inline]
fn spare_kind(spec: SpareSpec, regular_block: u64) -> SpareKind {
    if spec.size > regular_block {
        SpareKind::Large
    } else if !is_rtds(spec) && spec.size < regular_block {
        SpareKind::Small
    } else if is_rtds(spec) {
        SpareKind::RegRtds
    } else {
        SpareKind::RegNonRtds
    }
}

#[inline]
fn is_large_bucket(spec: SpareSpec, regular_block: u64) -> bool {
    spec.size > regular_block
}

#[inline]
fn small_bucket_target_for_tier(
    effective_base: usize,
    low_vram: bool,
    ultra_low_vram: bool,
    prewarm_rtds: bool,
) -> usize {
    if ultra_low_vram {
        // <= 4.5 GiB cards cap small spares at 1 (8 MiB) when < 65% VRAM (`effective >= 2`),
        // dropping to 0 at >= 65% so total idle spares stay <= 72 MiB.
        return usize::from(effective_base >= 2);
    }
    if !prewarm_rtds {
        return if effective_base >= 6 {
            4
        } else if effective_base >= 4 {
            2
        } else if effective_base >= 3 {
            1
        } else {
            0
        };
    }
    if low_vram {
        // 8 GB GPUs (`low_vram = true`) run only 1+1 small shards (1 cold pool):
        // hold 4 warm 8 MiB spares (32 MiB) when headroom allows (`effective >= 6`)
        // to absorb driving bursts without sync CreateHeap hitches (BNT-199).
        if effective_base >= 6 {
            4
        } else if effective_base >= 4 {
            2
        } else {
            0
        }
    } else if effective_base >= 6 {
        // >= 10 GiB GPUs run 4+2 small shards (5 cold pools): hold 6 warm spares
        // (<= 48 MiB on 32 MiB blocks) to absorb simultaneous load/burst misses.
        6
    } else if effective_base >= 4 {
        3
    } else if effective_base >= 3 {
        1
    } else {
        0
    }
}

#[cfg(test)]
#[inline]
fn small_bucket_target(effective_base: usize, low_vram: bool, prewarm_rtds: bool) -> usize {
    small_bucket_target_for_tier(effective_base, low_vram, false, prewarm_rtds)
}

#[inline]
fn large_bucket_target_for_tier(
    effective_base: usize,
    low_vram: bool,
    ultra_low_vram: bool,
    prewarm_rtds: bool,
) -> usize {
    if ultra_low_vram {
        return 0;
    }
    if !prewarm_rtds {
        return usize::from(effective_base >= 4);
    }
    if low_vram {
        // Never reserve idle 64 MiB large spares on 8 GB GPUs (`128 MiB` saved).
        0
    } else {
        usize::from(effective_base >= 6)
    }
}

#[cfg(test)]
#[inline]
fn large_bucket_target(effective_base: usize, low_vram: bool, prewarm_rtds: bool) -> usize {
    large_bucket_target_for_tier(effective_base, low_vram, false, prewarm_rtds)
}

#[inline]
fn warm_priority_key_for(
    planned: usize,
    rtds: bool,
    size: u64,
    regular_block: u64,
    prewarm_rtds: bool,
) -> (u8, usize, bool, bool) {
    let is_regular_non_rtds = !rtds && size == regular_block;
    let is_regular_rtds = rtds && size == regular_block;
    let is_small = !rtds && size < regular_block;
    if !prewarm_rtds {
        let defer = u8::from(!is_regular_non_rtds && planned >= 1);
        return (defer, planned, rtds, size != regular_block);
    }
    // Tier 0: 1 spare in every active bucket first.
    // Tier 1: small non-RT/DS burst depth (tiny) + 2nd regular RT/DS spare (32 MiB 0x84)
    //         before filling regular non-RT/DS past 1 (prevents RTDS/small starvation).
    // Tier 2: regular non-RT/DS & remaining regular RT/DS spares balanced by depth.
    // Tier 3: large/MSAA overflow spares.
    let tier = if planned == 0 {
        0
    } else if is_small || (is_regular_rtds && planned < 2) {
        1
    } else if is_regular_non_rtds || is_regular_rtds {
        2
    } else {
        3
    };
    (tier, planned, rtds, size != regular_block)
}

#[cfg(test)]
#[inline]
fn warm_priority_key(planned: usize, rtds: bool, size: u64, regular_block: u64) -> (u8, usize, bool, bool) {
    warm_priority_key_for(planned, rtds, size, regular_block, false)
}

#[inline]
fn bucket_target_for_vram(
    spec: SpareSpec,
    effective_base: usize,
    has_rtds: bool,
    regular_block: u64,
    low_vram: bool,
    ultra_low_vram: bool,
    prewarm_rtds: bool,
) -> usize {
    if is_large_bucket(spec, regular_block) {
        return large_bucket_target_for_tier(effective_base, low_vram, ultra_low_vram, prewarm_rtds);
    }
    if spec.size < regular_block {
        return small_bucket_target_for_tier(effective_base, low_vram, ultra_low_vram, prewarm_rtds);
    }
    // On <= 8 GB GPUs (`low_vram = true`), reserve at most 1 RT/DS spare so
    // non-RT/DS streaming pools keep the extra slots instead of repeatedly
    // warming and trimming unused RT/DS heaps.
    let rtds_share = if low_vram {
        usize::from(effective_base >= 2)
    } else if effective_base >= 10 {
        3
    } else if effective_base >= 4 {
        2
    } else if effective_base >= 2 {
        1
    } else {
        0
    };
    if is_rtds(spec) {
        rtds_share
    } else if has_rtds && effective_base > rtds_share {
        effective_base - rtds_share
    } else {
        effective_base
    }
}

#[cfg(test)]
#[inline]
fn bucket_target_for_tier(
    spec: SpareSpec,
    effective_base: usize,
    has_rtds: bool,
    regular_block: u64,
    low_vram: bool,
    prewarm_rtds: bool,
) -> usize {
    bucket_target_for_vram(spec, effective_base, has_rtds, regular_block, low_vram, false, prewarm_rtds)
}

#[cfg(test)]
#[inline]
fn bucket_target_for(spec: SpareSpec, effective_base: usize, has_rtds: bool, regular_block: u64) -> usize {
    bucket_target_for_tier(spec, effective_base, has_rtds, regular_block, false, false)
}

#[inline]
fn is_small_bucket(spec: SpareSpec, regular_block: u64) -> bool {
    !is_rtds(spec) && spec.size < regular_block
}

#[inline]
fn is_reg_non_rtds_bucket(spec: SpareSpec, regular_block: u64) -> bool {
    !is_rtds(spec) && spec.size == regular_block
}

/// Whether `spec` counts against the shared `effective` regular spare quota.
/// Small non-RT/DS buckets (`4–16 MiB`) always carry their own bounded cap;
/// when `prewarm_rtds` is enabled, large (`> regular_block`) buckets also carry
/// their own VRAM-gated cap so they never steal slots from regular `0x84` RTDS
/// or `0x1044` non-RT/DS pools.
#[inline]
fn counts_in_group_quota(spec: SpareSpec, regular_block: u64, prewarm_rtds: bool) -> bool {
    !is_small_bucket(spec, regular_block) && !(prewarm_rtds && is_large_bucket(spec, regular_block))
}

/// Whether `spec` may warm another spare heap given the group (`regular` when
/// `prewarm_rtds`, else `regular + large`) planned count vs `effective`.
#[inline]
fn bucket_needs_warm_for(
    spec: SpareSpec,
    planned_here: usize,
    cap: usize,
    group_planned: usize,
    effective: usize,
    regular_block: u64,
    prewarm_rtds: bool,
) -> bool {
    if planned_here >= cap {
        return false;
    }
    if counts_in_group_quota(spec, regular_block, prewarm_rtds) {
        group_planned < effective
    } else {
        true
    }
}

#[cfg(test)]
#[inline]
fn bucket_needs_warm(
    spec: SpareSpec,
    planned_here: usize,
    cap: usize,
    non_small_planned: usize,
    effective: usize,
    regular_block: u64,
) -> bool {
    bucket_needs_warm_for(spec, planned_here, cap, non_small_planned, effective, regular_block, false)
}

/// Whether a newly minted or recycled heap matching `spec` may be retained in
/// its spare bucket under `effective` (matching [`bucket_needs_warm_for`] accounting).
#[inline]
fn bucket_can_store_for(
    spec: SpareSpec,
    heaps_here: usize,
    cap: usize,
    group_heaps: usize,
    effective: usize,
    regular_block: u64,
    prewarm_rtds: bool,
) -> bool {
    if heaps_here >= cap {
        return false;
    }
    if counts_in_group_quota(spec, regular_block, prewarm_rtds) {
        group_heaps < effective
    } else {
        true
    }
}

#[cfg(test)]
#[inline]
fn bucket_can_store(
    spec: SpareSpec,
    heaps_here: usize,
    cap: usize,
    non_small_heaps: usize,
    effective: usize,
    regular_block: u64,
) -> bool {
    bucket_can_store_for(spec, heaps_here, cap, non_small_heaps, effective, regular_block, false)
}

#[inline]
fn small_bucket_target_with_floor(
    effective_base: usize,
    low_vram: bool,
    ultra_low_vram: bool,
    prewarm_rtds: bool,
    small_floor: usize,
) -> usize {
    small_bucket_target_for_tier(effective_base, low_vram, ultra_low_vram, prewarm_rtds).max(small_floor)
}

#[inline]
fn adaptive_cap_bytes_with_floor(
    effective: usize,
    regular_block: u64,
    low_vram: bool,
    ultra_low_vram: bool,
    prewarm_rtds: bool,
    small_floor: usize,
) -> u64 {
    let small_bytes = (small_bucket_target_with_floor(
        effective,
        low_vram,
        ultra_low_vram,
        prewarm_rtds,
        small_floor,
    ) as u64)
        .saturating_mul(small_block_size_for(regular_block));
    let large_bytes = if prewarm_rtds && large_bucket_target_for_tier(effective, low_vram, ultra_low_vram, true) > 0 {
        2u64.saturating_mul(large_block_size_for_tier(
            regular_block,
            ultra_low_vram,
            ULTRA_LARGE_MB_DEFAULT,
        ))
    } else {
        0u64
    };
    (effective as u64)
        .saturating_mul(regular_block)
        .saturating_add(small_bytes)
        .saturating_add(large_bytes)
}

#[cfg(test)]
#[inline]
fn adaptive_cap_bytes_for_tier(
    effective: usize,
    regular_block: u64,
    low_vram: bool,
    ultra_low_vram: bool,
    prewarm_rtds: bool,
) -> u64 {
    adaptive_cap_bytes_with_floor(effective, regular_block, low_vram, ultra_low_vram, prewarm_rtds, 0)
}

#[cfg(test)]
#[inline]
fn adaptive_cap_bytes_for(effective: usize, regular_block: u64, low_vram: bool, prewarm_rtds: bool) -> u64 {
    adaptive_cap_bytes_for_tier(effective, regular_block, low_vram, false, prewarm_rtds)
}

#[cfg(test)]
#[inline]
fn adaptive_cap_bytes(effective: usize, regular_block: u64) -> u64 {
    adaptive_cap_bytes_for(effective, regular_block, false, false)
}

#[inline]
fn bucket_target(spec: SpareSpec, effective_base: usize, has_rtds: bool) -> usize {
    let regular_block = block_size();
    let base = bucket_target_for_vram(
        spec,
        effective_base,
        has_rtds,
        regular_block,
        cached_low_vram(),
        cached_ultra_low_vram(),
        prewarm_rtds_enabled(),
    );
    if is_small_bucket(spec, regular_block) {
        base.max(small_spare_floor_now())
    } else {
        base
    }
}

fn log_spare_stats(reason: &'static str) {
    tracing::info!(
        target: "larp_gpu::texheap",
        reason,
        prewarm_rtds = prewarm_rtds_enabled(),
        trim_cooldown = trim_cooldown_enabled(),
        ultra_refill = ultra_refill_enabled(),
        refuse_backoff = refuse_backoff_enabled(),
        small_floor = small_spare_floor_now(),
        spare_floor_kept = SPARE_FLOOR_KEPT.load(Ordering::Relaxed),
        compact_backoff_skips = COMPACT_BACKOFF_SKIPS.load(Ordering::Relaxed),
        compact_refusal_streak = COMPACT_REFUSAL_STREAK.load(Ordering::Relaxed),
        low_vram = cached_low_vram(),
        ultra_low_vram = cached_ultra_low_vram(),
        hits_total = SPARE_HITS.load(Ordering::Relaxed),
        misses_total = SPARE_MISSES.load(Ordering::Relaxed),
        recycled = SPARE_RECYCLED.load(Ordering::Relaxed),
        hits_reg_non_rtds = SPARE_HITS_BY_KIND[SpareKind::RegNonRtds as usize].load(Ordering::Relaxed),
        hits_reg_rtds = SPARE_HITS_BY_KIND[SpareKind::RegRtds as usize].load(Ordering::Relaxed),
        hits_small = SPARE_HITS_BY_KIND[SpareKind::Small as usize].load(Ordering::Relaxed),
        hits_large = SPARE_HITS_BY_KIND[SpareKind::Large as usize].load(Ordering::Relaxed),
        misses_reg_non_rtds = SPARE_MISSES_BY_KIND[SpareKind::RegNonRtds as usize].load(Ordering::Relaxed),
        misses_reg_rtds = SPARE_MISSES_BY_KIND[SpareKind::RegRtds as usize].load(Ordering::Relaxed),
        misses_small = SPARE_MISSES_BY_KIND[SpareKind::Small as usize].load(Ordering::Relaxed),
        misses_large = SPARE_MISSES_BY_KIND[SpareKind::Large as usize].load(Ordering::Relaxed),
        warmed_reg_non_rtds = SPARE_WARMED_BY_KIND[SpareKind::RegNonRtds as usize].load(Ordering::Relaxed),
        warmed_reg_rtds = SPARE_WARMED_BY_KIND[SpareKind::RegRtds as usize].load(Ordering::Relaxed),
        warmed_small = SPARE_WARMED_BY_KIND[SpareKind::Small as usize].load(Ordering::Relaxed),
        warmed_large = SPARE_WARMED_BY_KIND[SpareKind::Large as usize].load(Ordering::Relaxed),
        dropped_post = SPARE_DROPPED_POST.load(Ordering::Relaxed),
        may_grow_denied = SPARE_MAY_GROW_DENIED.load(Ordering::Relaxed),
        create_fail = SPARE_CREATE_FAIL.load(Ordering::Relaxed),
        trim_drops = SPARE_TRIM_DROPS.load(Ordering::Relaxed),
        cold_demoted_low = SPARE_COLD_DEMOTED_LOW.load(Ordering::Relaxed),
        cooldown_skips = SPARE_COOLDOWN_SKIPS.load(Ordering::Relaxed),
        ultra_demand_refills = SPARE_ULTRA_DEMAND_REFILLS.load(Ordering::Relaxed),
        trim_streak = trim_streak(),
        idle_mb = SPARE_BYTES.load(Ordering::Relaxed) >> 20,
        reg_recycle_kept = SPARE_REG_RECYCLE_KEPT.load(Ordering::Relaxed),
        reg_garbage_dropped = SPARE_REG_GARBAGE_DROPPED.load(Ordering::Relaxed),
        "texheap_spare_stats"
    );
}

/// Signals the background prewarmer thread to gradually trim idle spare heaps
/// when VRAM exceeds `cardmem::Figures::target()` by `excess` bytes. Never
/// blocks the caller and drops `ID3D12Heap` COM handles off-thread so the
/// render/submit thread never stalls. Short-circuits without arming cooldown
/// or waking the worker when only protected `small_floor` spares remain.
pub(crate) fn request_trim(excess: u64) {
    if excess == 0 || SPARE_BYTES.load(Ordering::Relaxed) == 0 {
        return;
    }
    if reclaimable_spare_bytes_try() == Some(0) {
        return;
    }
    arm_trim_cooldown(crate::host::now_ms());
    TRIM_EXCESS.fetch_max(excess, Ordering::Release);
    if let Some(pool) = SPARE_POOL.get() {
        let _guard = pool.state.try_lock();
        pool.wake.notify_all();
    }
}

/// Lock-free check called from `cardmem::look()`: wakes `larp-texheap-warm` to
/// asynchronously drop excess idle spares whenever the adaptive VRAM curve
/// tapers down (e.g. crossing 65% or 80% of VRAM target).
pub(crate) fn maybe_trim_to_adaptive() {
    let bytes = SPARE_BYTES.load(Ordering::Relaxed);
    if bytes == 0 {
        return;
    }
    let effective = effective_spare_target();
    let cap_bytes = adaptive_cap_bytes_with_floor(
        effective,
        block_size(),
        cached_low_vram(),
        cached_ultra_low_vram(),
        prewarm_rtds_enabled(),
        small_spare_floor_now(),
    );
    if bytes > cap_bytes
        && let Some(pool) = SPARE_POOL.get()
    {
        let _guard = pool.state.try_lock();
        pool.wake.notify_all();
    }
}

/// Lock-free peek indicating whether a one-shot PDH eviction-recovery compaction
/// pass is waiting to run on `larp-mip-compaction`.
#[inline]
pub(crate) fn eviction_recovery_pending() -> bool {
    EVICTION_RECOVERY_PENDING.load(Ordering::Relaxed)
}

/// Consumes the one-shot PDH eviction-recovery compaction pass once the
/// `larp-mip-compaction` worker slot is free.
#[inline]
pub(crate) fn take_eviction_recovery_pending() -> bool {
    if !EVICTION_RECOVERY_PENDING.load(Ordering::Relaxed) {
        return false;
    }
    EVICTION_RECOVERY_PENDING.swap(false, Ordering::AcqRel)
}

/// Consumes a one-shot PDH eviction-recovery pulse (`cardmem::take_eviction_recovery_due`)
/// and schedules one non-blocking off-thread recovery pass:
/// - wakes `larp-mip-compaction` to migrate one sparse streamed-texture heap into
///   denser resident memory (`EVICTION_RECOVERY_PENDING` + `wake_compaction()`), and
/// - trims up to one idle spare heap off-thread on `larp-texheap-warm` when any
///   reclaimable spare exists above protected floors.
///
/// Never blocks the render thread and never calls PDH on the render thread.
pub(crate) fn maybe_recover_evicted_vram() -> bool {
    if !crate::cardmem::take_eviction_recovery_due() {
        return false;
    }
    let outside_mib = crate::cardmem::shared_outside_bytes() >> 20;
    let pass = EVICTION_RECOVERY_PASSES.fetch_add(1, Ordering::Relaxed) + 1;
    tracing::info!(
        outside_mib,
        pass,
        "card memory: triggering VRAM eviction recovery pass (PDH outside_mib)"
    );
    EVICTION_RECOVERY_PENDING.store(true, Ordering::Release);
    wake_compaction();
    if SPARE_BYTES.load(Ordering::Relaxed) > 0 {
        request_trim(block_size());
    }
    true
}

/// Called from `cardmem::look()` when VRAM headroom opens back up below
/// `target() - block_size() - margin` so trimmed spares refill proactively
/// *before* the next streaming burst rather than waiting for a synchronous miss.
pub(crate) fn notify_headroom() {
    if maybe_recover_evicted_vram() {
        return;
    }
    let now_ms = crate::host::now_ms();
    if trim_cooldown_enabled() {
        try_reset_trim_cooldown(now_ms, crate::cardmem::cached_figures());
    }
    if !SPARE_NEEDED.load(Ordering::Relaxed) {
        return;
    }
    let cooldown_on = trim_cooldown_enabled();
    let cooldown = if cooldown_on { trim_cooldown_state() } else { TrimCooldownState::default() };
    if cooldown_on && cooldown.is_cooling_down(now_ms) {
        let allow_ultra_refill = ultra_refill_enabled()
            && (cached_ultra_low_vram() || cached_low_vram() || LAST_MAY_GROW.load(Ordering::Relaxed))
            && ULTRA_REFILL_PENDING.load(Ordering::Acquire)
            && TRIM_EXCESS.load(Ordering::Acquire) == 0
            && crate::commit_pressure::current() < crate::commit_pressure::CommitPressure::Critical
            && ultra_demand_refill_delay_elapsed(cooldown, now_ms);
        if !allow_ultra_refill {
            SPARE_COOLDOWN_SKIPS.fetch_add(1, Ordering::Relaxed);
            return;
        }
    }
    if let Some(pool) = SPARE_POOL.get() {
        if let Ok(st) = pool.state.try_lock()
            && st.warming_workers < warmer_count()
        {
            drop(st);
            pool.wake.notify_all();
        }
    }
}

fn spare_pool() -> &'static Arc<SparePool> {
    SPARE_POOL.get_or_init(|| {
        start_dealloc_worker();
        let pool = Arc::new(SparePool {
            state: Mutex::new(SpareState { buckets: Vec::new(), warming_workers: 0 }),
            wake: Condvar::new(),
        });
        let warmers = warmer_count();
        for worker_idx in 0..warmers {
            let worker_pool = Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("larp-texheap-warm-{worker_idx}"))
                .spawn(move || {
                    let pool = worker_pool;
                    loop {
                        let mut effective = effective_spare_target();
                        let (spec, target, is_demand_refill) = {
                            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                let excess = if should_trim_empty_heaps(crate::host::on_wine()) {
                                    TRIM_EXCESS.swap(0, Ordering::AcqRel)
                                } else {
                                    TRIM_EXCESS.store(0, Ordering::Relaxed);
                                    0
                                };
                                if excess > 0 {
                                    let regular_block = block_size();
                                    let small_floor = small_spare_floor_now();
                                    let reg_floor = reg_recycle_floor_now(regular_block);
                                    let total_heaps: usize = st.buckets.iter().map(|b| b.heaps.len()).sum();
                                    let drop_n = heaps_to_trim(total_heaps, excess, regular_block);
                                    let mut to_drop = Vec::with_capacity(drop_n);
                                    let mut dropped_bytes = 0u64;
                                    let mut floor_saved = false;
                                    for _ in 0..drop_n {
                                        // Drop from the fullest bucket first, breaking ties in favor of
                                        // dropping RT/DS and regular/large heaps before the single `small`
                                        // spare floor (`4 MiB` on `ultra_low_vram`, `8 MiB` on `low_vram`)
                                        // and the single recycle-only `reg_non_rtds` floor (`8 MiB`).
                                        if let Some(b) = st
                                            .buckets
                                            .iter_mut()
                                            .filter(|b| {
                                                let keep = bucket_floor_for(
                                                    b.spec,
                                                    regular_block,
                                                    small_floor,
                                                    reg_floor,
                                                );
                                                b.heaps.len() > keep
                                            })
                                            .max_by_key(|b| {
                                                trim_victim_key(
                                                    b.heaps.len(),
                                                    is_rtds(b.spec),
                                                    is_small_bucket(b.spec, regular_block),
                                                )
                                            })
                                            && let Some(h) = b.heaps.pop()
                                        {
                                            dropped_bytes += b.spec.size;
                                            to_drop.push(h.heap);
                                        } else {
                                            if small_floor > 0 && total_heaps > to_drop.len() {
                                                floor_saved = true;
                                            }
                                            break;
                                        }
                                    }
                                    if floor_saved {
                                        record_spare_floor_kept("trim_excess", small_floor);
                                    }
                                    if dropped_bytes > 0 {
                                        let _ = SPARE_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                                            Some(cur.saturating_sub(dropped_bytes))
                                        });
                                    }
                                    if !to_drop.is_empty() {
                                        for b in &mut st.buckets {
                                            b.demand_refill = false;
                                        }
                                        ULTRA_REFILL_PENDING.store(false, Ordering::Release);
                                        SPARE_TRIM_DROPS.fetch_add(to_drop.len() as u64, Ordering::Relaxed);
                                        arm_trim_cooldown(crate::host::now_ms());
                                        drop(st);
                                        // Hand off to dedicated low-priority deallocator (or drop
                                        // immediately outside locks when VRAM is short).
                                        enqueue_texheap_dealloc(to_drop, is_texheap_vram_short());
                                        effective = effective_spare_target();
                                        st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                                        continue;
                                    }
                                }
                                let has_rtds = st.buckets.iter().any(|b| is_rtds(b.spec));
                                let regular_block = block_size();
                                let prewarm_rtds = prewarm_rtds_enabled();
                                // First trim any bucket strictly above its own target (skipped on Wine/vkd3d-proton
                                // so emptied heaps stay resident for reuse).
                                let mut to_drop = Vec::new();
                                let mut dropped_bytes = 0u64;
                                let reg_floor = reg_recycle_floor_now(regular_block);
                                if should_trim_empty_heaps(crate::host::on_wine()) {
                                    for b in &mut st.buckets {
                                        let cap = bucket_target(b.spec, effective, has_rtds);
                                        let keep_floor =
                                            bucket_floor_for(b.spec, regular_block, small_spare_floor_now(), reg_floor);
                                        let keep = cap.max(keep_floor);
                                        while b.heaps.len() > keep {
                                            if let Some(h) = b.heaps.pop() {
                                                dropped_bytes += b.spec.size;
                                                to_drop.push(h.heap);
                                            } else {
                                                break;
                                            }
                                        }
                                    }
                                }
                                // Then enforce the quota-group (`regular` when `prewarm_rtds`, else
                                // `regular` + `large`) cap <= `effective`, sparing the recycle-only
                                // `reg_non_rtds` floor (`<= 8 MiB`).
                                let group_heaps: usize = st
                                    .buckets
                                    .iter()
                                    .filter(|b| counts_in_group_quota(b.spec, regular_block, prewarm_rtds))
                                    .map(|b| b.heaps.len())
                                    .sum();
                                if should_trim_empty_heaps(crate::host::on_wine()) && group_heaps > effective {
                                    let drop_n = group_heaps - effective;
                                    for _ in 0..drop_n {
                                        if let Some(b) = st
                                            .buckets
                                            .iter_mut()
                                            .filter(|b| {
                                                counts_in_group_quota(b.spec, regular_block, prewarm_rtds)
                                                    && b.heaps.len()
                                                        > if is_reg_non_rtds_bucket(b.spec, regular_block) {
                                                            reg_floor
                                                        } else {
                                                            0
                                                        }
                                            })
                                            .max_by_key(|b| {
                                                let excess_here = b
                                                    .heaps
                                                    .len()
                                                    .saturating_sub(bucket_target(b.spec, effective, has_rtds));
                                                (excess_here, is_rtds(b.spec), b.heaps.len())
                                            })
                                            && let Some(h) = b.heaps.pop()
                                        {
                                            dropped_bytes += b.spec.size;
                                            to_drop.push(h.heap);
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                let now_reap = crate::host::now_ms();
                                let focused = SPARE_FOCUS_LOST_AT_MS.load(Ordering::Relaxed) == 0;
                                if should_trim_empty_heaps(crate::host::on_wine()) {
                                    let pressure_75 = SPARE_PRESSURE_75.load(Ordering::Relaxed);
                                    let small_floor = small_spare_floor_now();
                                    let commit_critical =
                                        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
                                    for b in &mut st.buckets {
                                        let floor = bucket_floor_for(
                                            b.spec,
                                            regular_block,
                                            small_floor,
                                            reg_recycle_idle_floor(reg_floor),
                                        );
                                        let reap_n = spare_bucket_idle_reap_count(
                                            b.heaps.len(),
                                            b.last_used_ms,
                                            now_reap,
                                            focused,
                                            pressure_75,
                                            floor,
                                            floor > 0,
                                            commit_critical,
                                        );
                                        for _ in 0..reap_n {
                                            if let Some(h) = b.heaps.pop() {
                                                dropped_bytes += b.spec.size;
                                                to_drop.push(h.heap);
                                            }
                                        }
                                        if (!focused || now_reap.saturating_sub(b.last_used_ms) >= SPARE_COLD_IDLE_MS)
                                            && b.heaps.is_empty()
                                            && b.heaps.capacity() > 0
                                        {
                                            b.heaps.shrink_to_fit();
                                        }
                                    }
                                }
                                if dropped_bytes > 0 {
                                    let _ = SPARE_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                                        Some(cur.saturating_sub(dropped_bytes))
                                    });
                                }
                                if !to_drop.is_empty() {
                                    SPARE_TRIM_DROPS.fetch_add(to_drop.len() as u64, Ordering::Relaxed);
                                    let pressure_75 = SPARE_PRESSURE_75.load(Ordering::Relaxed);
                                    let over_target = crate::cardmem::cached_figures()
                                        .is_some_and(|f| f.budget != 0 && f.used > f.target());
                                    let commit_tight = crate::commit_pressure::current()
                                        >= crate::commit_pressure::CommitPressure::Tight;
                                    if should_arm_cooldown_on_sweep(false, pressure_75, over_target, commit_tight) {
                                        arm_trim_cooldown(crate::host::now_ms());
                                    }
                                    drop(st);
                                    enqueue_texheap_dealloc(to_drop, is_texheap_vram_short());
                                    effective = effective_spare_target();
                                    st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                                    continue;
                                }
                                // Demote retained cold non-RT/DS spare heaps (`>= 15 s` idle or
                                // unfocused) to `D3D12_RESIDENCY_PRIORITY_LOW` strictly outside
                                // `pool.state` so WDDM evicts idle spares before active heaps.
                                let demote_active = crate::residency::enabled()
                                    || crate::residency::streamed_first_enabled();
                                let mut to_demote: Vec<ID3D12Heap> = Vec::new();
                                if demote_active {
                                    for b in &mut st.buckets {
                                        if should_demote_spare_cold(b.last_used_ms, now_reap, focused, is_rtds(b.spec)) {
                                            for entry in &mut b.heaps {
                                                if !entry.cold_demoted {
                                                    entry.cold_demoted = true;
                                                    to_demote.push(entry.heap.clone());
                                                }
                                            }
                                        }
                                    }
                                }
                                if !to_demote.is_empty() {
                                    drop(st);
                                    if let Some(host) = crate::host::host_if_initialized() {
                                        let mut demoted = 0u64;
                                        for heap in &to_demote {
                                            if crate::residency::set_texheap_residency(&host.device, heap, true) {
                                                demoted += 1;
                                            }
                                        }
                                        if demoted > 0 {
                                            SPARE_COLD_DEMOTED_LOW
                                                .fetch_add(demoted, Ordering::Relaxed);
                                        }
                                    }
                                    drop(to_demote);
                                    effective = effective_spare_target();
                                    st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                                    continue;
                                }
                                if should_trim_empty_heaps(crate::host::on_wine())
                                    && should_drain_unfocused_spares(
                                        SPARE_FOCUS_LOST_AT_MS.load(Ordering::Relaxed),
                                        crate::host::now_ms(),
                                    )
                                    && !SPARE_UNFOCUSED_TRIM_DONE.swap(true, Ordering::Relaxed)
                                {
                                    drop(st);
                                    let _ = drain_empty_blocks_now(0);
                                    effective = effective_spare_target();
                                    st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                                    continue;
                                }
                                let group_planned: usize = st
                                    .buckets
                                    .iter()
                                    .filter(|b| counts_in_group_quota(b.spec, regular_block, prewarm_rtds))
                                    .map(|b| b.heaps.len() + b.in_flight)
                                    .sum();
                                let in_flight_bytes: u64 =
                                    st.buckets.iter().map(|b| (b.in_flight as u64).saturating_mul(b.spec.size)).sum();
                                let any_demand_pending = st.buckets.iter().any(|b| b.demand_refill);
                                ULTRA_REFILL_PENDING.store(any_demand_pending, Ordering::Release);
                                let now_ms = crate::host::now_ms();
                                let cooldown_on = trim_cooldown_enabled();
                                let cooldown = if cooldown_on {
                                    trim_cooldown_state()
                                } else {
                                    TrimCooldownState::default()
                                };
                                let cooling_down = cooldown_on && cooldown.is_cooling_down(now_ms);
                                let ultra_on = ultra_refill_enabled();
                                let ultra_low = cached_ultra_low_vram();
                                let trim_excess_now = TRIM_EXCESS.load(Ordering::Acquire);
                                let commit_critical =
                                    crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
                                let mut any_needed = false;
                                let needed = st
                                    .buckets
                                    .iter()
                                    .enumerate()
                                    .filter_map(|(i, b)| {
                                        let t = bucket_target(b.spec, effective, has_rtds);
                                        let planned = b.heaps.len() + b.in_flight;
                                        if !bucket_needs_warm_for(
                                            b.spec,
                                            planned,
                                            t,
                                            group_planned,
                                            effective,
                                            regular_block,
                                            prewarm_rtds,
                                        ) {
                                            return None;
                                        }
                                        any_needed = true;
                                        let small_floor_bucket =
                                            is_small_bucket(b.spec, regular_block) && small_spare_floor_now() > 0;
                                        let reg_non_rtds_bucket = is_reg_non_rtds_bucket(b.spec, regular_block);
                                        let demand_ok = ultra_demand_refill_ready(
                                            ultra_on,
                                            ultra_low,
                                            cached_low_vram(),
                                            b.demand_refill,
                                            planned,
                                            t,
                                            effective,
                                            trim_excess_now,
                                            commit_critical,
                                            cooldown,
                                            now_ms,
                                            small_floor_bucket,
                                            reg_non_rtds_bucket,
                                        ) || reg_non_rtds_miss_refill_ready(
                                            ultra_on,
                                            LAST_MAY_GROW.load(Ordering::Relaxed),
                                            reg_non_rtds_bucket,
                                            b.demand_refill,
                                            planned,
                                            t,
                                            effective,
                                            trim_excess_now,
                                            commit_critical,
                                            cooldown,
                                            now_ms,
                                        );
                                        if cooling_down && !demand_ok {
                                            return None;
                                        }
                                        Some((
                                            warm_priority_key_for(
                                                planned,
                                                is_rtds(b.spec),
                                                b.spec.size,
                                                regular_block,
                                                prewarm_rtds,
                                            ),
                                            planned,
                                            is_rtds(b.spec),
                                            i,
                                            b.spec,
                                            t,
                                            demand_ok,
                                        ))
                                    })
                                    .min_by_key(|&(key, ..)| key)
                                    .map(|(_, planned, rtds, i, spec, t, demand_ok)| {
                                        (planned, rtds, i, spec, t, demand_ok)
                                    });
                                SPARE_NEEDED.store(any_needed, Ordering::Relaxed);
                                if let Some((planned, rtds, idx, spec, target, demand_ok)) = needed {
                                    let extra_hysteresis = cooldown_on
                                        && needs_refill_hysteresis(
                                            cooldown.streak,
                                            cached_low_vram() || ultra_low,
                                        );
                                    let req_bytes = in_flight_bytes
                                        .saturating_add(spec.size)
                                        .saturating_add(prewarm_headroom_for(
                                            planned,
                                            spec.size,
                                            regular_block,
                                            rtds,
                                            extra_hysteresis,
                                        ));
                                    // Reserve slot, drop `pool.state`, and check `cardmem::may_grow`
                                    // strictly off-lock to prevent AB-BA deadlock with
                                    // `D3D12MA::BlockVector::m_Mutex` (`take_spare` -> `pool.state`
                                    // vs `may_grow` -> `look_full` -> `GetEmptyBlockBytes`).
                                    st.buckets[idx].in_flight += 1;
                                    if demand_ok {
                                        st.buckets[idx].demand_refill = false;
                                        ULTRA_REFILL_PENDING.store(
                                            st.buckets.iter().any(|b| b.demand_refill),
                                            Ordering::Release,
                                        );
                                    }
                                    st.warming_workers += 1;
                                    drop(st);
                                    if crate::cardmem::may_grow(req_bytes) {
                                        if demand_ok {
                                            SPARE_ULTRA_DEMAND_REFILLS.fetch_add(1, Ordering::Relaxed);
                                        }
                                        break (spec, target, demand_ok);
                                    }
                                    SPARE_MAY_GROW_DENIED.fetch_add(1, Ordering::Relaxed);
                                    st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                                    st.warming_workers = st.warming_workers.saturating_sub(1);
                                    if let Some(b) = st.buckets.iter_mut().find(|b| b.spec == spec) {
                                        b.in_flight = b.in_flight.saturating_sub(1);
                                    }
                                    if TRIM_EXCESS.load(Ordering::Acquire) > 0 {
                                        continue;
                                    }
                                } else if any_needed && cooling_down {
                                    SPARE_COOLDOWN_SKIPS.fetch_add(1, Ordering::Relaxed);
                                }
                                let (guard, _) = pool
                                    .wake
                                    .wait_timeout(st, std::time::Duration::from_secs(5))
                                    .unwrap_or_else(|e| e.into_inner());
                                st = guard;
                                drop(st);
                                effective = effective_spare_target();
                                st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                            }
                        };
                        let made_heap = if let Some(host) = crate::host::host() {
                            let desc = D3D12_HEAP_DESC {
                                SizeInBytes: spec.size,
                                Properties: D3D12_HEAP_PROPERTIES {
                                    Type: D3D12_HEAP_TYPE_DEFAULT,
                                    ..Default::default()
                                },
                                Alignment: spec.alignment,
                                Flags: D3D12_HEAP_FLAGS(spec.flags as i32),
                            };
                            let prio = spare_heap_creation_priority(
                                is_rtds(spec),
                                crate::residency::streamed_first_enabled(),
                            );
                            // Runs off-thread on `larp-texheap-warm` so intentionally excluded from
                            // foreground `Extra::CreateHeap` hitch attribution; pre-warms WDDM
                            // residency via `EnqueueMakeResident` before entering the spare pool.
                            if crate::heaps::device_lost() {
                                None
                            } else {
                                match crate::residency::create_resident_heap(&host.device, &desc, prio) {
                                    Ok(h) => Some(h),
                                    Err(e) => {
                                        let fails = SPARE_CREATE_FAIL.fetch_add(1, Ordering::Relaxed) + 1;
                                        if !crate::heaps::creation_lost(&e, "a prewarmed texture heap's creation")
                                            && fails <= 8
                                        {
                                            tracing::warn!(
                                                target: "larp_gpu::texheap",
                                                fails,
                                                size_mb = spec.size >> 20,
                                                alignment = spec.alignment,
                                                flags = format_args!("{:#x}", spec.flags),
                                                error = %e,
                                                "texheap_spare_create_fail"
                                            );
                                        }
                                        None
                                    }
                                }
                            }
                        } else {
                            std::thread::sleep(std::time::Duration::from_millis(25));
                            None
                        };
                        let mut drop_outside = None;
                        let failed = made_heap.is_none();
                        let post_effective = if made_heap.is_some() { effective_spare_target() } else { 0 };
                        {
                            let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                            st.warming_workers = st.warming_workers.saturating_sub(1);
                            if let Some(b) = st.buckets.iter_mut().find(|b| b.spec == spec) {
                                b.in_flight = b.in_flight.saturating_sub(1);
                            }
                            if let Some(h) = made_heap {
                                let regular_block = block_size();
                                let prewarm_rtds = prewarm_rtds_enabled();
                                let has_rtds = st.buckets.iter().any(|b| is_rtds(b.spec));
                                let post_cap = bucket_target(spec, post_effective, has_rtds).min(target);
                                let group_heaps: usize = st
                                    .buckets
                                    .iter()
                                    .filter(|b| counts_in_group_quota(b.spec, regular_block, prewarm_rtds))
                                    .map(|b| b.heaps.len())
                                    .sum();
                                let cooling_down =
                                    trim_cooldown_enabled() && trim_cooldown_active(crate::host::now_ms());
                                let small_floor = small_spare_floor_now();
                                let under_pressure = TRIM_EXCESS.load(Ordering::Acquire) != 0 || cooling_down;
                                let keep_for_small_floor = is_small_bucket(spec, regular_block)
                                    && small_floor > 0
                                    && st
                                        .buckets
                                        .iter()
                                        .find(|b| b.spec == spec)
                                        .is_some_and(|b| b.heaps.len() < small_floor);
                                let keep_for_demand_refill = is_demand_refill
                                    && TRIM_EXCESS.load(Ordering::Acquire) == 0
                                    && post_cap > 0
                                    && st
                                        .buckets
                                        .iter()
                                        .find(|b| b.spec == spec)
                                        .is_some_and(|b| b.heaps.is_empty());
                                if (!under_pressure || keep_for_small_floor || keep_for_demand_refill)
                                    && let Some(b) = st.buckets.iter_mut().find(|b| b.spec == spec)
                                    && bucket_can_store_for(
                                        spec,
                                        b.heaps.len(),
                                        post_cap.max(if keep_for_small_floor { small_floor } else { 0 }),
                                        group_heaps,
                                        post_effective,
                                        regular_block,
                                        prewarm_rtds,
                                    )
                                {
                                    b.heaps.push(SpareHeap { heap: h, cold_demoted: false });
                                    b.last_used_ms = crate::host::now_ms();
                                    SPARE_BYTES.fetch_add(spec.size, Ordering::Relaxed);
                                    SPARE_WARMED_BY_KIND[spare_kind(spec, regular_block) as usize]
                                        .fetch_add(1, Ordering::Relaxed);
                                    if under_pressure && keep_for_small_floor {
                                        record_spare_floor_kept("warm_post", small_floor);
                                    }
                                } else {
                                    SPARE_DROPPED_POST.fetch_add(1, Ordering::Relaxed);
                                    drop_outside = Some(h);
                                }
                            }
                        }
                        if let Some(h) = drop_outside {
                            enqueue_texheap_dealloc(std::iter::once(h), is_texheap_vram_short());
                        }
                        if failed {
                            // Avoid hot-looping if WDDM refuses heap creation under pressure.
                            std::thread::sleep(std::time::Duration::from_millis(250));
                        }
                    }
                });
        }
        pool
    })
}

/// Called from `D3D12MA::MemoryBlock::~MemoryBlock` (`d3d12ma/D3D12MemAlloc.cpp`)
/// instead of synchronously calling `m_Heap->Release()` inside D3D12MA's pool
/// mutex. Recycles the already-resident texture heap straight back into the
/// matching spare bucket when under target, or hands it to `larp-texheap-warm`
/// to `Release()` off-thread with zero WDDM kernel lock-convoy stall.
/// Returns `1` if Rust took ownership of `heap`, `0` if caller must `Release()`.
#[unsafe(no_mangle)]
pub extern "C" fn larp_texheap_return_heap(heap: *mut c_void, size: u64, alignment: u64, flags: u32) -> i32 {
    if heap.is_null() {
        return 0;
    }
    let tex_flags = (D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0 as u32)
        | (D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32);
    if !spare_pool_enabled() || !is_pooled_block_size(size) || (flags & tex_flags) == 0 || crate::host::host().is_none() {
        return 0;
    }
    let Some(pool) = SPARE_POOL.get() else {
        return 0;
    };
    // SAFETY: D3D12MA transfers its single COM ownership reference to us when we return 1.
    let heap = unsafe { ID3D12Heap::from_raw(heap) };
    // During an active OOM `drain_empty_blocks_now`, bypass both spare recycling
    // and async deferral: capture into TLS so the caller drops every freed block
    // synchronously immediately after `larp_d3d12ma_keep_empty` unlocks `m_Mutex`.
    let Some(heap) = try_capture_oom_sync_drop(heap) else {
        return 1;
    };
    let spec = SpareSpec { size, alignment, flags };
    // Use lock-free cached target/may_grow: `MemoryBlock::~MemoryBlock()` can execute
    // under `D3D12MA::BlockVector::m_Mutex` write lock.
    let effective = cached_spare_target();
    let cooling_down = trim_cooldown_enabled() && trim_cooldown_active(crate::host::now_ms());
    let under_target = TRIM_EXCESS.load(Ordering::Acquire) == 0
        && LAST_MAY_GROW.load(Ordering::Relaxed)
        && !cooling_down;
    let rejected = {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        let regular_block = block_size();
        let prewarm_rtds = prewarm_rtds_enabled();
        let small_floor = small_spare_floor_now();
        let reg_floor = reg_recycle_floor_now(regular_block);
        let is_small = is_small_bucket(spec, regular_block);
        let is_reg = is_reg_non_rtds_bucket(spec, regular_block);
        let group_heaps: usize = st
            .buckets
            .iter()
            .filter(|b| counts_in_group_quota(b.spec, regular_block, prewarm_rtds))
            .map(|b| b.heaps.len())
            .sum();
        let has_rtds = st.buckets.iter().any(|b| is_rtds(b.spec));
        let cap = bucket_target(spec, effective, has_rtds);
        let bucket_idx = st.buckets.iter().position(|b| b.spec == spec).or_else(|| {
            if ((is_small && small_floor > 0) || (is_reg && reg_floor > 0)) && st.buckets.len() < 8 {
                st.buckets.push(SpareBucket {
                    spec,
                    heaps: Vec::new(),
                    in_flight: 0,
                    demand_refill: false,
                    last_used_ms: crate::host::now_ms(),
                });
                Some(st.buckets.len() - 1)
            } else {
                None
            }
        });
        let keep_for_small_floor = is_small
            && small_floor > 0
            && bucket_idx.is_some_and(|i| st.buckets[i].heaps.len() < small_floor);
        let keep_for_reg_floor = is_reg
            && reg_floor > 0
            && bucket_idx.is_some_and(|i| st.buckets[i].heaps.len() < reg_floor);
        let can_store = keep_for_reg_floor
            || ((under_target || keep_for_small_floor)
                && bucket_idx.is_some_and(|i| {
                    bucket_can_store_for(
                        spec,
                        st.buckets[i].heaps.len(),
                        cap.max(if keep_for_small_floor { small_floor } else { 0 }),
                        group_heaps,
                        effective,
                        regular_block,
                        prewarm_rtds,
                    )
                }));
        if can_store && let Some(i) = bucket_idx {
            st.buckets[i].heaps.push(SpareHeap { heap, cold_demoted: false });
            st.buckets[i].last_used_ms = crate::host::now_ms();
            SPARE_BYTES.fetch_add(spec.size, Ordering::Relaxed);
            SPARE_RECYCLED.fetch_add(1, Ordering::Relaxed);
            if !under_target && keep_for_small_floor {
                record_spare_floor_kept("return_heap", small_floor);
            }
            if !under_target && keep_for_reg_floor {
                SPARE_REG_RECYCLE_KEPT.fetch_add(1, Ordering::Relaxed);
            }
            None
        } else {
            if is_reg {
                SPARE_REG_GARBAGE_DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            Some(heap)
        }
    };
    // Hand off strictly outside `pool.state` to `larp-texheap-dealloc` so
    // `ID3D12Heap::Release` never runs under `D3D12MA::BlockVector::m_Mutex`.
    if let Some(heap) = rejected {
        start_dealloc_worker();
        TEXHEAP_DEALLOC.enqueue_deferred_only(std::iter::once(DeallocHeap(heap)));
    }
    1
}

/// Called from `D3D12MA::MemoryBlock::Init` (`d3d12ma/D3D12MemAlloc.cpp`) right
/// before `CreateHeap` for standard `D3D12_HEAP_TYPE_DEFAULT` blocks. Pops a
/// pre-warmed 64 MiB non-RT/DS or RT/DS texture heap in microseconds and wakes
/// the background prewarmer to mint the next spare outside D3D12MA's pool lock.
#[unsafe(no_mangle)]
pub extern "C" fn larp_texheap_take_spare(size: u64, alignment: u64, flags: u32) -> *mut c_void {
    let tex_flags = (D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0 as u32)
        | (D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32);
    if !spare_pool_enabled() || !is_pooled_block_size(size) || (flags & tex_flags) == 0 {
        return std::ptr::null_mut();
    }
    let spec = SpareSpec { size, alignment, flags };
    let regular_block = block_size();
    let kind = spare_kind(spec, regular_block);
    let prewarm_rtds = prewarm_rtds_enabled();
    let pool = spare_pool();
    let (popped, target, cap, in_flight) = {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        let idx = match st.buckets.iter().position(|b| b.spec == spec) {
            Some(i) => i,
            None => {
                // Keep at most 8 distinct texture heap specs (small, regular, large × non-RTDS/RTDS).
                if st.buckets.len() >= 8 {
                    return std::ptr::null_mut();
                }
                st.buckets.push(SpareBucket {
                    spec,
                    heaps: Vec::new(),
                    in_flight: 0,
                    demand_refill: false,
                    last_used_ms: crate::host::now_ms(),
                });
                st.buckets.len() - 1
            }
        };
        let popped = st.buckets[idx].heaps.pop();
        if popped.is_some() {
            st.buckets[idx].last_used_ms = crate::host::now_ms();
            st.buckets[idx].demand_refill = false;
            let _ = SPARE_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(spec.size))
            });
        }
        // Use lock-free cached target: we execute under `D3D12MA::BlockVector::m_Mutex`
        // write lock, so calling `cardmem::may_grow()` -> `look_full()` -> `empty_bytes()`
        // would self-deadlock on `m_Mutex`. `larp-texheap-warm` refreshes the target off-lock.
        let effective = cached_spare_target();
        let group_planned: usize = st
            .buckets
            .iter()
            .filter(|b| counts_in_group_quota(b.spec, regular_block, prewarm_rtds))
            .map(|b| b.heaps.len() + b.in_flight)
            .sum();
        let has_rtds = st.buckets.iter().any(|b| is_rtds(b.spec));
        let cap = bucket_target(spec, effective, has_rtds);
        let in_flight = st.buckets[idx].in_flight;
        let planned_here = st.buckets[idx].heaps.len() + in_flight;
        let need_more = bucket_needs_warm_for(
            spec,
            planned_here,
            cap,
            group_planned,
            effective,
            regular_block,
            prewarm_rtds,
        );
        let is_small_floor = is_small_bucket(spec, regular_block) && small_spare_floor_now() > 0;
        let is_reg_non_rtds = is_reg_non_rtds_bucket(spec, regular_block);
        if popped.is_none()
            && need_more
            && ultra_refill_enabled()
            && (cached_ultra_low_vram()
                || (cached_low_vram() && (is_small_floor || is_reg_non_rtds))
                || (is_reg_non_rtds && LAST_MAY_GROW.load(Ordering::Relaxed)))
            && cap > 0
            && (effective > 0 || is_small_floor)
            && planned_here == 0
            && TRIM_EXCESS.load(Ordering::Acquire) == 0
        {
            st.buckets[idx].demand_refill = true;
            ULTRA_REFILL_PENDING.store(true, Ordering::Release);
        }
        if need_more {
            SPARE_NEEDED.store(true, Ordering::Relaxed);
        }
        let need_wake = need_more && st.warming_workers < warmer_count();
        drop(st);
        if need_wake {
            pool.wake.notify_all();
        }
        (popped, effective, cap, in_flight)
    };
    match popped {
        Some(entry) => {
            if entry.cold_demoted {
                restore_spare_heap_residency(&entry.heap);
            }
            let hits = SPARE_HITS.fetch_add(1, Ordering::Relaxed) + 1;
            SPARE_HITS_BY_KIND[kind as usize].fetch_add(1, Ordering::Relaxed);
            if hits == 1 {
                tracing::info!(
                    target,
                    block_mb = regular_block >> 20,
                    prewarm_rtds,
                    low_vram = cached_low_vram(),
                    "placed textures: async spare texture heap pool active (LARP_TEXHEAP_SPARES)"
                );
                log_spare_stats("first_hit");
            } else if hits.is_multiple_of(32) {
                log_spare_stats("periodic");
            }
            entry.heap.into_raw()
        }
        None => {
            let misses = SPARE_MISSES.fetch_add(1, Ordering::Relaxed) + 1;
            let kind_misses = SPARE_MISSES_BY_KIND[kind as usize].fetch_add(1, Ordering::Relaxed) + 1;
            if SPARE_HITS.load(Ordering::Relaxed) > 0 && crate::hitch::enabled() && misses <= 32 {
                tracing::warn!(
                    target: "larp_gpu::hitch",
                    misses,
                    kind = kind.label(),
                    kind_misses,
                    hits = SPARE_HITS.load(Ordering::Relaxed),
                    recycled = SPARE_RECYCLED.load(Ordering::Relaxed),
                    size = format_args!("{size:#x}"),
                    size_mb = size >> 20,
                    alignment,
                    flags = format_args!("{flags:#x}"),
                    effective = target,
                    cap,
                    in_flight,
                    warmed = SPARE_WARMED_BY_KIND[kind as usize].load(Ordering::Relaxed),
                    dropped_post = SPARE_DROPPED_POST.load(Ordering::Relaxed),
                    may_grow_denied = SPARE_MAY_GROW_DENIED.load(Ordering::Relaxed),
                    create_fail = SPARE_CREATE_FAIL.load(Ordering::Relaxed),
                    trim_drops = SPARE_TRIM_DROPS.load(Ordering::Relaxed),
                    cooldown_skips = SPARE_COOLDOWN_SKIPS.load(Ordering::Relaxed),
                    ultra_demand_refills = SPARE_ULTRA_DEMAND_REFILLS.load(Ordering::Relaxed),
                    low_vram = cached_low_vram(),
                    ultra_low_vram = cached_ultra_low_vram(),
                    small_floor = small_spare_floor_now(),
                    spare_floor_kept = SPARE_FLOOR_KEPT.load(Ordering::Relaxed),
                    prewarm_rtds,
                    ultra_refill = ultra_refill_enabled(),
                    may_grow = LAST_MAY_GROW.load(Ordering::Relaxed),
                    "texheap_spare_miss: synchronous CreateHeap fallback"
                );
            }
            std::ptr::null_mut()
        }
    }
}

thread_local! {
    static IN_CREATE_TEX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static NESTED_CREATE_HEAP_US: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

struct CreateTexScope {
    prev_in: bool,
    prev_heap_us: u64,
}

impl CreateTexScope {
    fn enter() -> Self {
        let prev_in = IN_CREATE_TEX.with(|c| c.replace(true));
        let prev_heap_us = NESTED_CREATE_HEAP_US.with(|c| c.replace(0));
        Self { prev_in, prev_heap_us }
    }

    fn take_nested_heap_us(&self) -> u64 {
        NESTED_CREATE_HEAP_US.with(|c| c.replace(0))
    }
}

impl Drop for CreateTexScope {
    fn drop(&mut self) {
        IN_CREATE_TEX.with(|c| c.set(self.prev_in));
        NESTED_CREATE_HEAP_US.with(|c| c.set(self.prev_heap_us));
    }
}

/// Called from `D3D12MA::MemoryBlock::Init` (`d3d12ma/D3D12MemAlloc.cpp`) when
/// the synchronous `CreateHeap`/`CreateHeap1` fallback executes after a spare miss.
#[unsafe(no_mangle)]
pub extern "C" fn larp_texheap_record_sync_create_heap(us: u64, bytes: u64) {
    if !crate::hitch::enabled() {
        return;
    }
    IN_CREATE_TEX.with(|in_tex| {
        if in_tex.get() {
            NESTED_CREATE_HEAP_US.with(|acc| acc.set(acc.get().saturating_add(us)));
        }
    });
    crate::hitch::record_extra(crate::hitch::Extra::CreateHeap, us, bytes);
    if us >= 15_000 && crate::hitch::world_frames_drawn() >= 10 {
        tracing::warn!(
            target: "larp_gpu::hitch",
            source = "texheap",
            ms = format_args!("{:.1}", us as f64 / 1000.0),
            size = format_args!("{bytes:#x}"),
            frame = crate::frame::current(),
            "create_heap_src"
        );
    }
}

unsafe extern "C" {
    fn larp_d3d12ma_set_low_vram(low_vram: i32);
    fn larp_d3d12ma_set_ultra_low_vram(ultra_low_vram: i32);
    fn larp_d3d12ma_set_ultra_large_mb(mb: u64);
    fn larp_d3d12ma_create(
        device: *mut c_void,
        adapter: *mut c_void,
        block: u64,
        rtds_high_priority: i32,
        heaps: *mut *mut c_void,
    ) -> HRESULT;
    fn larp_d3d12ma_texture_late(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        late_grow: extern "C" fn(u64) -> i32,
        texture: *mut *mut c_void,
        out_heap: *mut u64,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_tex_timing_begin();
    fn larp_d3d12ma_tex_timing_end(
        out_info_us: *mut u64,
        out_alloc_us: *mut u64,
        out_grow_us: *mut u64,
        out_placed_us: *mut u64,
        out_pool_idx: *mut i32,
    );
    fn larp_d3d12ma_alloc_bytes(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
    ) -> u64;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
    fn larp_d3d12ma_alloc_late(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        late_grow: extern "C" fn(u64) -> i32,
        allow_4k: i32,
        out_heap: *mut *mut c_void,
        out_offset: *mut u64,
        out_piece: *mut *mut c_void,
        out_bytes: *mut u64,
        out_alignment: *mut u64,
        out_how: *mut u32,
        out_saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_attach_piece(texture: *mut c_void, piece: *mut c_void) -> HRESULT;
    fn larp_d3d12ma_release_piece(piece: *mut c_void);
    fn larp_d3d12ma_tight_alignment(heaps: *mut c_void) -> i32;
    fn larp_d3d12ma_where(heaps: *mut c_void, texture: *mut c_void, heap: *mut u64, taken: *mut u64, size: *mut u64);
    fn larp_d3d12ma_sparse(heaps: *mut c_void, most: u64, sparse: *mut u64, cap: u64, count: *mut u64, free: *mut u64);
    fn larp_d3d12ma_relocate(
        heaps: *mut c_void,
        device: *mut c_void,
        old: *mut c_void,
        state: i32,
        mark_drain: i32,
        texture: *mut *mut c_void,
        out_heap: *mut u64,
        bytes: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_keep_empty_heaps(keep: i32);
    fn larp_d3d12ma_empty_bytes(heaps: *mut c_void) -> u64;
    fn larp_d3d12ma_oldest_empty_ms(heaps: *mut c_void) -> u64;
    fn larp_d3d12ma_keep_empty(heaps: *mut c_void, max_bytes: u64) -> u64;
    fn larp_d3d12ma_leaving_resource(texture: *mut c_void) -> i32;
    fn larp_d3d12ma_pool_count() -> u32;
    fn larp_d3d12ma_pool_state(heaps: *mut c_void, out_state: *mut u64, pool_cap: u32);
    fn larp_d3d12ma_sparse_pool(
        heaps: *mut c_void,
        pool: u32,
        revision: u64,
        most: u64,
        pairs: *mut u64,
        capacity: u64,
        count: *mut u64,
    ) -> i32;
    fn larp_d3d12ma_drain_pool(heaps: *mut c_void, pool: u32, heap: u64, taken: u64) -> i32;
}

/// Number of fixed D3D12MA pools in `shim.cpp` (`POOL_COUNT`).
const D3D12MA_POOL_COUNT: usize = 12;

fn parse_keep_empty(larp: Option<&str>, clancy: Option<&str>) -> bool {
    let val = larp.or(clancy);
    !matches!(
        val.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

/// Whether D3D12MA pools retain emptied texture blocks (always `true` on
/// Wine/vkd3d-proton to avoid heap destroy/recreate churn, otherwise controlled
/// by `LARP_TEXHEAP_KEEP_EMPTY`, falling back to `CLANCY_TEXHEAP_KEEP_EMPTY`,
/// default ON; `0|off|false|no` disables — `47-clancy-larp c3da859` + `c56565b`).
#[inline]
pub(crate) const fn should_keep_empty_heaps(on_wine: bool, env_enabled: bool) -> bool {
    on_wine || env_enabled
}

#[inline]
pub(crate) const fn should_trim_empty_heaps(on_wine: bool) -> bool {
    !on_wine
}

pub(crate) fn keep_empty_on() -> bool {
    if crate::host::on_wine() {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let larp = std::env::var("LARP_TEXHEAP_KEEP_EMPTY").ok();
        let on = should_keep_empty_heaps(false, parse_keep_empty(larp.as_deref(), None));
        tracing::info!(
            on,
            "placed textures: empty D3D12MA heaps kept under room ceiling (LARP_TEXHEAP_KEEP_EMPTY)"
        );
        on
    })
}

static EMPTY_MOST: AtomicU64 = AtomicU64::new(0);
static EMPTY_CEILING: AtomicU64 = AtomicU64::new(0);

/// Total bytes of completely empty blocks currently held inside D3D12MA pools.
pub(crate) fn empty_bytes() -> u64 {
    let Some(allocator) = ALLOCATOR.get() else { return 0 };
    // SAFETY: live allocator for the run.
    unsafe { larp_d3d12ma_empty_bytes(allocator.0) }
}

/// Trims empty D3D12MA blocks oldest-first down to `ceiling` bytes and updates
/// diagnostic high-water metrics for [`empty_since_line`].
pub(crate) fn keep_empty(ceiling: u64) {
    if !should_trim_empty_heaps(crate::host::on_wine()) {
        return;
    }
    let Some(allocator) = ALLOCATOR.get() else { return };
    EMPTY_CEILING.store(ceiling, Ordering::Relaxed);
    // SAFETY: live allocator for the run.
    let before = unsafe { larp_d3d12ma_empty_bytes(allocator.0) };
    EMPTY_MOST.fetch_max(before, Ordering::Relaxed);
    if before > ceiling {
        // SAFETY: live allocator for the run.
        let _ = unsafe { larp_d3d12ma_keep_empty(allocator.0, ceiling) };
    }
}

/// Pure policy for whether [`drain_empty_blocks_now`] should arm the spare-pool
/// trim cooldown: skips arming during brief (`< 2_000 ms`) non-OOM focused
/// over-budget grace so soft urgent passes do not trigger `cooldown_skips` loops.
#[inline]
const fn drain_blocks_should_arm_cooldown(
    is_oom: bool,
    focused: bool,
    commit_critical: bool,
    device_lost: bool,
    over_budget_ms: u64,
) -> bool {
    !crate::heaps::over_budget_grace_active(
        is_oom,
        focused,
        commit_critical,
        device_lost,
        over_budget_ms,
    )
}

/// Synchronously trims empty D3D12MA blocks down to `max_bytes` during
/// `E_OUTOFMEMORY` / over-budget emergency reclaim; returns bytes released.
/// On true OOM, bypasses `larp_texheap_return_heap` recycling/deferral so freed
/// blocks are dropped synchronously outside `D3D12MA::BlockVector::m_Mutex` and
/// flushes all queued deferred texture-heap drops before retry (`278bccfa`).
pub(crate) fn drain_empty_blocks_now(max_bytes: u64) -> u64 {
    if !should_trim_empty_heaps(crate::host::on_wine()) {
        return 0;
    }
    let oom_now = current_oom_urgent_count();
    let is_oom = oom_now > LAST_OOM_BLOCKS_SEEN.fetch_max(oom_now, Ordering::AcqRel);
    let Some(allocator) = ALLOCATOR.get() else {
        if is_oom {
            let _ = flush_deferred_drops_now();
        }
        return 0;
    };
    let now_ms = crate::host::now_ms();
    let focused = SPARE_FOCUS_LOST_AT_MS.load(Ordering::Relaxed) == 0;
    let commit_critical =
        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
    let device_lost = crate::heaps::device_lost();
    let over_budget_ms = crate::heaps::observe_over_budget_ms(now_ms);
    let arm_cooldown = drain_blocks_should_arm_cooldown(
        is_oom,
        focused,
        commit_critical,
        device_lost,
        over_budget_ms,
    );
    if max_bytes == 0 && arm_cooldown {
        arm_trim_cooldown(now_ms);
    }
    let released = if is_oom {
        let guard = OomSyncDropGuard::enter();
        // SAFETY: live allocator for the run.
        let released = unsafe { larp_d3d12ma_keep_empty(allocator.0, max_bytes) };
        let sync_heaps = guard.finish();
        // Drop freed blocks strictly outside `D3D12MA::BlockVector::m_Mutex`,
        // then flush any previously deferred texture-heap drops before retry.
        drop(sync_heaps);
        let _ = flush_deferred_drops_now();
        released
    } else {
        // SAFETY: live allocator for the run.
        unsafe { larp_d3d12ma_keep_empty(allocator.0, max_bytes) }
    };
    if released > 0 && arm_cooldown {
        arm_trim_cooldown(now_ms);
    }
    released
}

/// `[most_kept_since_last_line, current_ceiling, oldest_empty_ms]` when
/// [`keep_empty_on`] is active and the allocator exists.
pub(crate) fn empty_since_line() -> Option<[u64; 3]> {
    if !keep_empty_on() {
        return None;
    }
    let allocator = ALLOCATOR.get()?;
    let most = EMPTY_MOST.swap(0, Ordering::Relaxed);
    let ceiling = EMPTY_CEILING.load(Ordering::Relaxed);
    // SAFETY: live allocator for the run.
    let oldest = unsafe { larp_d3d12ma_oldest_empty_ms(allocator.0) };
    Some([most, ceiling, oldest])
}

/// Credits `texture`'s D3D12MA placed allocation as pending return until its
/// `ID3D12Resource` is destroyed after GPU retirement (`02-larpcity e20f8f16f`).
pub(crate) fn mark_leaving(texture: &ID3D12Resource) -> bool {
    // SAFETY: live D3D12 resource; `shim.cpp` queries PIECE private data safely.
    unsafe { larp_d3d12ma_leaving_resource(texture.as_raw()) != 0 }
}

/// A nonempty non-target texture heap eligible for thin-heap draining.
/// Its `heap` identity is compared numerically only, never dereferenced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrainBlock {
    pub(crate) pool: usize,
    pub(crate) heap: u64,
    pub(crate) taken: u64,
    pub(crate) block_size: u64,
}

#[derive(Default)]
struct SparsePool {
    blocks: Vec<[u64; 2]>,
    block_size: u64,
    revision: Option<u64>,
    last_sparse_most: u64,
}

impl SparsePool {
    fn refresh(&mut self, revision: u64, most: u64, block_size: u64, scan: impl FnOnce(&mut Vec<[u64; 2]>) -> bool) -> bool {
        if self.revision == Some(revision) && self.last_sparse_most == most {
            return false;
        }
        self.last_sparse_most = most;
        self.block_size = block_size;
        self.revision = scan(&mut self.blocks).then_some(revision);
        if self.revision.is_none() {
            self.blocks.clear();
        }
        true
    }
}

/// Revision-cached sparse block snapshot across all D3D12MA pools (`02-larpcity e20f8f16f`).
pub(crate) struct SparseCache {
    pools: [SparsePool; D3D12MA_POOL_COUNT],
}

impl Default for SparseCache {
    fn default() -> Self {
        Self {
            pools: std::array::from_fn(|_| SparsePool::default()),
        }
    }
}

type PoolState = [[u64; 6]; D3D12MA_POOL_COUNT];

fn pool_state(allocator: &Allocator) -> PoolState {
    let mut state = [[0u64; 6]; D3D12MA_POOL_COUNT];
    // SAFETY: live allocator and `state` has `D3D12MA_POOL_COUNT * 6` u64 slots.
    unsafe {
        let cap = (larp_d3d12ma_pool_count() as usize).min(D3D12MA_POOL_COUNT) as u32;
        larp_d3d12ma_pool_state(allocator.0, state.as_mut_ptr().cast(), cap);
    }
    state
}

/// Use still owed by a pool after pieces marked leaving return (`02-larpcity e20f8f16f`).
#[inline]
pub(crate) fn sweep_taken(taken: u64, pending: u64) -> u64 {
    taken.saturating_sub(pending)
}

/// Pool bytes and effective occupied bytes after crediting pending returns
/// across all active D3D12MA pools.
pub(crate) fn sweep_bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let mut totals = [0u64; 2];
    for [_, pending, _, blocks, taken, bsize] in pool_state(allocator) {
        totals[0] = totals[0].saturating_add(blocks.saturating_mul(bsize));
        totals[1] = totals[1].saturating_add(sweep_taken(taken, pending));
    }
    Some(totals)
}

impl SparseCache {
    /// Refreshes only pools whose D3D12MA revision or occupancy threshold changed.
    /// Returns `(draining_bytes, changed)` where `draining_bytes` credits whole
    /// blocks already marked draining against the over-budget deficit.
    pub(crate) fn refresh(&mut self, most: u64) -> Option<(u64, bool)> {
        let allocator = ALLOCATOR.get()?;
        let state = pool_state(allocator);
        let mut draining_bytes = 0u64;
        let mut changed = false;
        for (i, &[revision, _, marked, capacity, _, bsize]) in state.iter().enumerate() {
            // Skip RT/DS target pools (indices 2 and 11) and inactive pools.
            if i == 2 || i == 11 || bsize == 0 {
                continue;
            }
            draining_bytes = draining_bytes.saturating_add(marked.saturating_mul(bsize));
            changed |= self.pools[i].refresh(revision, most, bsize, |blocks| {
                let Ok(cap) = usize::try_from(capacity) else { return false };
                blocks.clear();
                if cap == 0 {
                    return true;
                }
                if blocks.try_reserve(cap).is_err() {
                    return false;
                }
                blocks.resize(cap, [0; 2]);
                let mut count = 0u64;
                // SAFETY: `blocks` holds `capacity` pairs of u64, checked under pool lock.
                let ok = unsafe {
                    larp_d3d12ma_sparse_pool(
                        allocator.0,
                        i as u32,
                        revision,
                        most,
                        blocks.as_mut_ptr().cast(),
                        capacity,
                        &mut count,
                    )
                };
                blocks.truncate(usize::try_from(count).unwrap_or(cap).min(cap));
                ok != 0
            });
        }
        Some((draining_bytes, changed))
    }

    /// Nonempty non-target heaps currently eligible for draining.
    pub(crate) fn blocks(&self) -> impl Iterator<Item = DrainBlock> + '_ {
        self.pools.iter().enumerate().flat_map(|(pool, snapshot)| {
            let block_size = snapshot.block_size;
            snapshot.blocks.iter().map(move |&[heap, taken]| DrainBlock {
                pool,
                heap,
                taken,
                block_size,
            })
        })
    }
}

/// Marks `b` as draining in its D3D12MA pool only if it still holds exactly
/// `b.taken` bytes (never allocates or dereferences `b.heap`).
pub(crate) fn drain_block(b: DrainBlock) -> bool {
    let Some(allocator) = ALLOCATOR.get() else { return false };
    // SAFETY: live allocator; `shim.cpp` compares numeric heap ID under lock.
    unsafe { larp_d3d12ma_drain_pool(allocator.0, b.pool as u32, b.heap, b.taken) != 0 }
}

extern "C" fn late_may_grow(block: u64) -> i32 {
    i32::from(!crate::heaps::device_lost() && crate::cardmem::may_grow(block))
}

/// The size of a heap of the pools':
/// - `64 MiB` on `>= 13 GiB` VRAM GPUs;
/// - `32 MiB` on `9..13 GiB` (and `< 9 GiB` <= 1080p) GPUs;
/// - `8 MiB` on `< 9 GiB` GPUs at `>= 1440p` (`> 3.5 MP`, `gtx1080-lead` +
///   `5060ti-lead` `NS3-2.3` finding: reclaims `~220+ MiB` trapped D3D12MA slack
///   and clears the 8 GB Blackwell `7,345 MiB` `WithFar` PCIe eviction cliff);
/// Override via `LARP_TEXHEAP_BLOCK_MB` or `LNX_TEX_BLOCK_MB` (`8..=256`;
/// `87-lnx-xsp` `c006062`).
pub(crate) const BLOCK: u64 = 64 << 20;
const BLOCK_LOW_VRAM: u64 = 32 << 20;
const BLOCK_LOW_VRAM_4K: u64 = 8 << 20;
const BLOCK_ULTRA_LOW_VRAM: u64 = 4 << 20;
const BLOCK_TIGHT_UNDER: u64 = 9 << 30;
const BLOCK_4K_PIXELS: u64 = 3_500_000;

#[inline]
fn parse_block_mb_env(primary: Option<&str>, lnx_alias: Option<&str>) -> Option<u64> {
    primary
        .and_then(|v| v.trim().parse::<u64>().ok())
        .or_else(|| {
            lnx_alias
                .and_then(|v| v.trim().parse::<u64>().ok())
                .filter(|mb| (8..=256).contains(mb))
        })
}

#[derive(Clone, Copy)]
struct BlockConfig {
    block: u64,
    ultra_low_blocks: bool,
    ultra_large_mb: u64,
}

#[inline]
fn choose_block_size_for_tier_ex(
    budget: Option<u64>,
    low_vram: bool,
    pixels: u64,
    env_mb: Option<u64>,
    ultra_low_blocks: bool,
    ultra_low_4mb: bool,
) -> u64 {
    if let Some(mb) = env_mb {
        return mb.clamp(4, 256) << 20;
    }
    const HIGH_VRAM_BUDGET: u64 = 13 << 30;
    if ultra_low_blocks && budget.is_some_and(is_ultra_low_vram_budget) {
        if ultra_low_4mb {
            BLOCK_ULTRA_LOW_VRAM
        } else {
            BLOCK_LOW_VRAM_4K
        }
    } else if budget.is_some_and(|b| b > 0 && b < BLOCK_TIGHT_UNDER)
        && (pixels == 0 || pixels > BLOCK_4K_PIXELS)
    {
        // When `LARP_RESOLUTION` is unset (`pixels == 0`), the title keeps its own
        // Series X default (`3840x2160`); without this guard, `< 9 GiB` GPUs silently
        // fell back to 32/8 MiB blocks (`cap_mb=400`, 810..1,273 MiB `streamed_free`).
        BLOCK_LOW_VRAM_4K
    } else if low_vram || budget.is_some_and(|b| b < HIGH_VRAM_BUDGET) {
        BLOCK_LOW_VRAM
    } else {
        BLOCK
    }
}

#[inline]
fn block_sizes_for_budget_full(
    budget: Option<u64>,
    low_vram: bool,
    pixels: u64,
    env_mb: Option<u64>,
    kill_switch_on: bool,
    ultra_low_4mb_on: bool,
    ultra_large_mb_val: u64,
) -> (u64, u64, u64, bool) {
    let ultra_low_blocks = kill_switch_on && budget.is_some_and(is_ultra_low_vram_budget);
    let reg = choose_block_size_for_tier_ex(
        budget,
        low_vram,
        pixels,
        env_mb,
        ultra_low_blocks,
        ultra_low_blocks && ultra_low_4mb_on,
    );
    let small = small_block_size_for(reg);
    let large = large_block_size_for_tier(reg, ultra_low_blocks, ultra_large_mb_val);
    (reg, small, large, ultra_low_blocks)
}

#[cfg(test)]
#[inline]
fn block_sizes_for_budget_ex(
    budget: Option<u64>,
    low_vram: bool,
    pixels: u64,
    env_mb: Option<u64>,
    kill_switch_on: bool,
    ultra_low_4mb_on: bool,
) -> (u64, u64, u64, bool) {
    block_sizes_for_budget_full(
        budget,
        low_vram,
        pixels,
        env_mb,
        kill_switch_on,
        ultra_low_4mb_on,
        ULTRA_LARGE_MB_DEFAULT,
    )
}

#[cfg(test)]
#[inline]
fn choose_block_size_for_tier(
    budget: Option<u64>,
    low_vram: bool,
    pixels: u64,
    env_mb: Option<u64>,
    ultra_low_blocks: bool,
) -> u64 {
    choose_block_size_for_tier_ex(budget, low_vram, pixels, env_mb, ultra_low_blocks, false)
}

#[cfg(test)]
#[inline]
fn block_sizes_for_budget(
    budget: Option<u64>,
    low_vram: bool,
    pixels: u64,
    env_mb: Option<u64>,
    kill_switch_on: bool,
) -> (u64, u64, u64, bool) {
    block_sizes_for_budget_ex(budget, low_vram, pixels, env_mb, kill_switch_on, false)
}

#[cfg(test)]
#[inline]
fn choose_block_size(budget: Option<u64>, low_vram: bool, env_mb: Option<u64>) -> u64 {
    choose_block_size_for_tier(budget, low_vram, 0, env_mb, false)
}

fn block_config() -> BlockConfig {
    static CFG: OnceLock<BlockConfig> = OnceLock::new();
    if let Some(&cfg) = CFG.get() {
        return cfg;
    }
    let primary = std::env::var("LARP_TEXHEAP_BLOCK_MB").ok();
    let env_mb = parse_block_mb_env(primary.as_deref(), None);
    let build = |budget: Option<u64>, low_vram: bool| {
        if env_mb.is_none() && crate::host::uma_opt() {
            return BlockConfig {
                block: 16 << 20,
                ultra_low_blocks: false,
                ultra_large_mb: ULTRA_LARGE_MB_DEFAULT,
            };
        }
        let (w, h) = crate::output_mode::selected().unwrap_or((0, 0));
        let pixels = u64::from(w).saturating_mul(u64::from(h));
        let large_mb = ultra_large_mb();
        let (block, _, _, ultra_low_blocks) = block_sizes_for_budget_full(
            budget,
            low_vram,
            pixels,
            env_mb,
            ultra_low_blocks_enabled(),
            ultra_low_4mb_enabled(),
            large_mb,
        );
        BlockConfig {
            block,
            ultra_low_blocks,
            ultra_large_mb: large_mb,
        }
    };
    let budget = crate::cardmem::cached_figures()
        .or_else(crate::cardmem::figures)
        .map(|f| f.budget);
    // Evaluate `cardmem::low_vram()` strictly OUTSIDE `CFG.get_or_init` so a
    // budget-change refresh during boot (`finish_look_refresh -> block_size()`)
    // can never re-enter `CFG` on the same thread and self-deadlock.
    let low_vram = crate::cardmem::low_vram();
    // Never latch default 32/8/64 MiB blocks before DXGI reports a reliable
    // non-zero VRAM budget (`LOOK_QUERY_IN_FLIGHT` or transient boot dip, `BNT-124`).
    if env_mb.is_none()
        && !crate::host::uma_opt()
        && (budget.is_none_or(|b| b == 0) || !crate::cardmem::tier_budget_ready())
    {
        return build(budget, low_vram);
    }
    *CFG.get_or_init(|| build(budget, low_vram))
}

pub(crate) fn block_size() -> u64 {
    block_config().block
}

#[inline]
fn ultra_low_blocks_active() -> bool {
    block_config().ultra_low_blocks
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

/// Base rest after a failed allocator make; repeated failures back off exponentially up to 60s (`#4950`).
const RETRY_AFTER_MS: u64 = 1000;
const MAX_RETRY_AFTER_MS: u64 = 60_000;

static MAKE_FAILURE_LOGGED: AtomicBool = AtomicBool::new(false);

fn retry_delay_ms(failures: u32) -> u64 {
    let shift = failures.saturating_sub(1).min(6);
    RETRY_AFTER_MS
        .saturating_mul(1u64 << shift)
        .min(MAX_RETRY_AFTER_MS)
}

fn retry_due(last_fail_ms: u64, failures: u32, now_ms: u64) -> bool {
    last_fail_ms == 0 || now_ms.saturating_sub(last_fail_ms) >= retry_delay_ms(failures)
}

struct MakingGuard<'a>(&'a Mutex<bool>);

impl Drop for MakingGuard<'_> {
    fn drop(&mut self) {
        let mut making = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *making = false;
    }
}

struct AllocatorCell {
    allocator: OnceLock<Allocator>,
    making: Mutex<bool>,
    last_fail_ms: AtomicU64,
    failures: std::sync::atomic::AtomicU32,
}

impl AllocatorCell {
    const fn new() -> Self {
        Self {
            allocator: OnceLock::new(),
            making: Mutex::new(false),
            last_fail_ms: AtomicU64::new(0),
            failures: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn get(&self) -> Option<&Allocator> {
        self.allocator.get()
    }

    fn get_or_make(
        &self,
        now: impl Fn() -> u64,
        make: impl FnOnce() -> Option<Allocator>,
    ) -> Option<&Allocator> {
        if let Some(a) = self.get() {
            return Some(a);
        }
        let now_ms = now();
        if !retry_due(
            self.last_fail_ms.load(Ordering::Acquire),
            self.failures.load(Ordering::Relaxed),
            now_ms,
        ) {
            return None;
        }
        let mut making = match self.making.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::WouldBlock) => return None,
            Err(std::sync::TryLockError::Poisoned(error)) => error.into_inner(),
        };
        if *making {
            return None;
        }
        *making = true;
        drop(making);
        let _making = MakingGuard(&self.making);
        if let Some(a) = self.get() {
            return Some(a);
        }
        if !retry_due(
            self.last_fail_ms.load(Ordering::Acquire),
            self.failures.load(Ordering::Relaxed),
            now(),
        ) {
            return None;
        }
        match make() {
            Some(a) => {
                self.failures.store(0, Ordering::Relaxed);
                self.last_fail_ms.store(0, Ordering::Release);
                let _ = self.allocator.set(a);
                self.get()
            }
            None => {
                let _ = self
                    .failures
                    .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |failures| {
                        Some(failures.saturating_add(1))
                    });
                self.last_fail_ms.store(now().max(1), Ordering::Release);
                None
            }
        }
    }
}

static ALLOCATOR: AllocatorCell = AllocatorCell::new();

/// Pre-registers BOTH active D3D12MA texture heap buckets at startup:
/// - Non-RT/DS (`CREATE_NOT_ZEROED | ALLOW_ONLY_NON_RT_DS_TEXTURES`, 64 KiB align)
/// - RT/DS (`CREATE_NOT_ZEROED | ALLOW_ONLY_RT_DS_TEXTURES`, 4 MiB align)
/// Called BEFORE `larp_d3d12ma_create()` so background warmers start minting boot
/// spares ahead of `CreatePool(MinBlockCount = 1)` and world-entry bursts.
/// Deadlock-free: `HOST` is already initialized (caller holds `&Host`), `block_size()`
/// is already initialized, and `texheap::bytes()` uses non-blocking `ALLOCATOR.get()`.
fn preseed_boot_spares(block: u64) {
    if !spare_pool_enabled() {
        return;
    }
    let low_vram = crate::cardmem::low_vram();
    LAST_LOW_VRAM.store(low_vram, Ordering::Relaxed);
    let ultra_low_vram = crate::cardmem::cached_figures()
        .or_else(crate::cardmem::figures)
        .is_some_and(|f| is_ultra_low_vram_budget(f.budget));
    LAST_ULTRA_LOW_VRAM.store(ultra_low_vram, Ordering::Relaxed);
    let prewarm_rtds = prewarm_rtds_enabled();
    let effective = effective_spare_target();
    let ultra_low_blocks = ultra_low_blocks_active();
    let small = small_block_size_for(block);
    let large = large_block_size_for_tier(block, ultra_low_blocks, ultra_large_mb());
    let small_floor = small_spare_floor_now();
    let small_cap = small_bucket_target_with_floor(
        effective,
        low_vram,
        ultra_low_vram,
        prewarm_rtds,
        small_floor,
    );
    let large_cap = large_bucket_target_for_tier(effective, low_vram, ultra_low_vram, prewarm_rtds);
    let rtds_spec = SpareSpec {
        size: block,
        alignment: 4 << 20,
        // Match `d3d12ma/shim.cpp`: RT/DS pools omit `CREATE_NOT_ZEROED` (`id=1422`).
        flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32,
    };
    let mut specs = vec![
        SpareSpec {
            size: block,
            alignment: 64 << 10,
            flags: (D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0 | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0) as u32,
        },
        rtds_spec,
    ];
    if small < block && small_cap > 0 {
        specs.push(SpareSpec {
            size: small,
            alignment: 64 << 10,
            flags: (D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0 | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0) as u32,
        });
    }
    if large > block && large_cap > 0 {
        specs.push(SpareSpec {
            size: large,
            alignment: 64 << 10,
            flags: (D3D12_HEAP_FLAG_CREATE_NOT_ZEROED.0 | D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0) as u32,
        });
        specs.push(SpareSpec {
            size: large,
            alignment: 4 << 20,
            flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32,
        });
    }
    static BOOT_LOGGED: std::sync::Once = std::sync::Once::new();
    BOOT_LOGGED.call_once(|| {
        let reg_rtds_cap =
            bucket_target_for_vram(rtds_spec, effective, true, block, low_vram, ultra_low_vram, prewarm_rtds);
        let cap_mb = adaptive_cap_bytes_with_floor(
            effective,
            block,
            low_vram,
            ultra_low_vram,
            prewarm_rtds,
            small_floor,
        ) >> 20;
        tracing::info!(
            target: "larp_gpu::texheap",
            prewarm_rtds,
            trim_cooldown = trim_cooldown_enabled(),
            ultra_refill = ultra_refill_enabled(),
            refuse_backoff = refuse_backoff_enabled(),
            small_floor,
            low_vram,
            ultra_low_vram,
            ultra_low_blocks,
            block_mb = block >> 20,
            small_mb = small >> 20,
            large_mb = large >> 20,
            effective,
            reg_rtds_cap,
            small_cap,
            large_cap,
            cap_mb,
            "texheap_prewarm_rtds: spare pool configured (LARP_TEXHEAP_PREWARM_RTDS)"
        );
    });
    let pool = spare_pool();
    {
        let mut st = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        for spec in specs {
            if !st.buckets.iter().any(|b| b.spec == spec) && st.buckets.len() < 8 {
                st.buckets.push(SpareBucket {
                    spec,
                    heaps: Vec::new(),
                    in_flight: 0,
                    demand_refill: false,
                    last_used_ms: crate::host::now_ms(),
                });
            }
        }
        SPARE_NEEDED.store(true, Ordering::Relaxed);
    }
    pool.wake.notify_all();
}

/// Starts pre-minting boot spare texture heaps immediately upon D3D12 device
/// creation (10–15 s before world entry, Stage 2.2 Wall 16) so initial texture
/// creation bursts never suffer synchronous `texheap_spare_miss` `CreateHeap` stalls.
/// Spawned asynchronously so `host::host()` never recurses into `block_size()`.
pub(crate) fn prewarm_boot() {
    if !spare_pool_enabled() || cfg!(test) {
        return;
    }
    let _ = std::thread::Builder::new()
        .name("larp-texheap-boot".into())
        .spawn(|| {
            preseed_boot_spares(block_size());
        });
}

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR.get_or_make(crate::host::now_ms, || make_allocator(host))
}

fn make_allocator(host: &crate::host::Host) -> Option<Allocator> {
    let cfg = block_config();
    let block = cfg.block;
    preseed_boot_spares(block);
    // SAFETY: plain queries and object creation; the allocator
    // holds the device and the adapter it is given.
    let made = unsafe {
        (|| -> windows::core::Result<Allocator> {
            let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
            let mut allocator = std::ptr::null_mut();
            larp_d3d12ma_set_low_vram(i32::from(crate::cardmem::low_vram()));
            larp_d3d12ma_set_ultra_low_vram(i32::from(cfg.ultra_low_blocks));
            larp_d3d12ma_set_ultra_large_mb(cfg.ultra_large_mb);
            larp_d3d12ma_keep_empty_heaps(i32::from(keep_empty_on()));
            larp_d3d12ma_create(
                host.device.as_raw(),
                adapter.as_raw(),
                block,
                i32::from(crate::residency::enabled()),
                &mut allocator,
            )
            .ok()?;
            Ok(Allocator(allocator))
        })()
    };
    match made {
        Ok(allocator) => {
            MAKE_FAILURE_LOGGED.store(false, Ordering::Relaxed);
            // SAFETY: live allocator pointer just returned by `larp_d3d12ma_create`.
            let tight = unsafe { larp_d3d12ma_tight_alignment(allocator.0) } != 0;
            let small_mb = small_block_size_for(block) >> 20;
            let large_mb = large_block_size_for_tier(block, cfg.ultra_low_blocks, cfg.ultra_large_mb) >> 20;
            let min_blocks = u32::from(!cfg.ultra_low_blocks);
            tracing::info!(
                tight_alignment = tight,
                ultra_low_blocks = cfg.ultra_low_blocks,
                reg_mb = block >> 20,
                small_mb,
                large_mb,
                min_blocks,
                "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                 layer's pools, a heap made while the card's budget allows",
                block >> 20
            );
            Some(allocator)
        }
        Err(e) => {
            if MAKE_FAILURE_LOGGED.swap(true, Ordering::Relaxed) {
                tracing::debug!(error = %e, "placed textures: no allocator for their host textures: none is made");
            } else {
                tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
            }
            None
        }
    }
}

// Consume-once thread-local handoff `(res_raw, heap_id)` from `texture_placed` /
// `relocate` to the immediately following `heap_of(&texture)` on the same thread
// (eliminating a D3D12 `GetPrivateData(PIECE)` COM crossing on every created or
// relocated placed texture while remaining strictly ABA-safe).
thread_local! {
    static LAST_PLACED_HEAP: std::cell::Cell<(usize, u64)> = const { std::cell::Cell::new((0, 0)) };
}

#[inline]
fn record_last_placed_heap(res_raw: usize, heap: u64) {
    LAST_PLACED_HEAP.with(|cell| cell.set((res_raw, heap)));
}

#[inline]
fn clear_last_placed_heap() {
    LAST_PLACED_HEAP.with(|cell| cell.set((0, 0)));
}

#[inline]
fn take_last_placed_heap(res_raw: usize) -> Option<u64> {
    if res_raw == 0 {
        return None;
    }
    LAST_PLACED_HEAP.with(|cell| {
        let (ptr, heap) = cell.get();
        if ptr == res_raw {
            cell.set((0, 0));
            Some(heap)
        } else {
            None
        }
    })
}

/// Cached `GetResourceAllocationInfo(0, 1, desc).SizeInBytes` backed by
/// `shim.cpp`'s TLS L1 + SRWLOCK shape cache (`None` before D3D12MA init).
#[inline]
pub(crate) fn cached_alloc_bytes(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    let allocator = ALLOCATOR.get()?;
    // SAFETY: live allocator, device, and valid `desc` pointer.
    let bytes = unsafe { larp_d3d12ma_alloc_bytes(allocator.0, host.device.as_raw(), desc) };
    (bytes != 0).then_some(bytes)
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    clear_last_placed_heap();
    texture_inner(host, desc, state, false)
}

/// As [`texture`], additionally seeding the consume-once TLS `heap_of` handoff
/// for callers (`resource::placed_host_texture` -> `texevents::Hosted`) that
/// immediately query `texheap::heap_of(&texture)` on the same thread.
#[track_caller]
pub(crate) fn texture_placed(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    texture_inner(host, desc, state, true)
}

#[track_caller]
fn texture_inner(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
    record_heap_hint: bool,
) -> Option<(ID3D12Resource, u64)> {
    if crate::heaps::device_lost() {
        return None;
    }
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut heap_id, mut bytes, mut how, mut saved) = (0u64, 0u64, 0u32, 0u64);
    let t0 = crate::hitch::enabled().then(std::time::Instant::now);
    let tex_scope = t0.map(|_| {
        // SAFETY: sets thread-local timing flags only.
        unsafe { larp_d3d12ma_tex_timing_begin() };
        CreateTexScope::enter()
    });
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours. `late_may_grow`
    // is invoked only when existing heaps have no free block and a new heap is needed.
    let made = crate::cardmem::commit::retry_once_with(
        crate::cardmem::commit::give_back_on(),
        "texheap::texture",
        block_size(),
        |hr: &HRESULT| crate::cardmem::commit::is_oom_hresult(*hr),
        crate::cardmem::commit::reclaim_emergency,
        || {
            texture = std::ptr::null_mut();
            heap_id = 0;
            bytes = 0;
            how = 0;
            saved = 0;
            let hr = unsafe {
                larp_d3d12ma_texture_late(
                    allocator.0,
                    host.device.as_raw(),
                    desc,
                    state.0,
                    late_may_grow,
                    &mut texture,
                    &mut heap_id,
                    &mut bytes,
                    &mut how,
                    &mut saved,
                )
            };
            if hr.is_ok() { Ok(()) } else { Err(hr) }
        },
    )
    .err()
    .unwrap_or(windows::Win32::Foundation::S_OK);
    let nested_heap_us = tex_scope.as_ref().map_or(0, CreateTexScope::take_nested_heap_us);
    let (mut info_us, mut alloc_us, mut grow_us, mut placed_us, mut pool_idx) = (0u64, 0u64, 0u64, 0u64, -2i32);
    if tex_scope.is_some() {
        // SAFETY: reads and clears thread-local timing fields.
        unsafe {
            larp_d3d12ma_tex_timing_end(&mut info_us, &mut alloc_us, &mut grow_us, &mut placed_us, &mut pool_idx);
        }
    }
    drop(tex_scope);
    if let Some(t0) = t0 {
        // Avoid double-counting nested synchronous `CreateHeap` time inside `create_tex`.
        let us = (t0.elapsed().as_micros() as u64).saturating_sub(nested_heap_us);
        crate::hitch::record_extra(crate::hitch::Extra::CreateTex, us, bytes);
        if us >= 5_000 && crate::hitch::world_frames_drawn() >= 10 {
            tracing::warn!(
                target: "larp_gpu::hitch",
                ms = format_args!("{:.1}", us as f64 / 1000.0),
                info_ms = format_args!("{:.1}", info_us as f64 / 1000.0),
                alloc_ms = format_args!("{:.1}", alloc_us as f64 / 1000.0),
                grow_ms = format_args!("{:.1}", grow_us as f64 / 1000.0),
                placed_ms = format_args!("{:.1}", placed_us as f64 / 1000.0),
                pool = pool_idx,
                nested_heap_ms = format_args!("{:.1}", nested_heap_us as f64 / 1000.0),
                bytes,
                how,
                frame = crate::frame::current(),
                "slow_tex what=d3d12ma_tex"
            );
        }
    }
    if made.is_err() || texture.is_null() {
        if made.is_err() && crate::heaps::creation_lost(&made.into(), "a placed texture's creation") {
            return None;
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    crate::hitch::add_tex_made(1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    if record_heap_hint {
        record_last_placed_heap(texture as usize, heap_id);
    }
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// Places a single-sample title texture object inside D3D12MA's 64 MiB heaps
/// via `ID3D12Device10::CreatePlacedResource2` (preserving enhanced-barrier
/// initial layout, clear value, and castable format list). Eliminates 5-8 ms
/// WDDM kernel `CreateCommittedResource3` stalls during streaming bursts.
/// Returns `None` cleanly so the caller falls back to `CreateCommittedResource3`.
#[track_caller]
#[allow(clippy::too_many_arguments)]
pub(crate) fn place_texture2(
    host: &crate::host::Host,
    device10: &ID3D12Device10,
    plain: &D3D12_RESOURCE_DESC,
    desc1: &D3D12_RESOURCE_DESC1,
    layout: D3D12_BARRIER_LAYOUT,
    clear_value: Option<*const D3D12_CLEAR_VALUE>,
    casts: Option<&[DXGI_FORMAT]>,
) -> Option<ID3D12Resource> {
    if !placed_title_enabled() || crate::heaps::device_lost() {
        return None;
    }
    let allocator = allocator(host)?;
    let allow_4k = casts.is_none() && plain.SampleDesc.Count == 1;
    let mut heap_raw = std::ptr::null_mut();
    let mut offset = 0u64;
    let mut piece = std::ptr::null_mut();
    let (mut bytes, mut alignment, mut how, mut saved) = (0u64, 0u64, 0u32, 0u64);
    let t0 = crate::hitch::enabled().then(std::time::Instant::now);
    let tex_scope = t0.map(|_| {
        // SAFETY: sets thread-local timing flags only.
        unsafe { larp_d3d12ma_tex_timing_begin() };
        CreateTexScope::enter()
    });
    // SAFETY: live allocator/device and valid out pointers. `late_may_grow` is
    // queried only when existing pools cannot fit the allocation.
    let alloc_hr = crate::cardmem::commit::retry_once_with(
        crate::cardmem::commit::give_back_on(),
        "texheap::place_texture2",
        block_size(),
        |hr: &HRESULT| crate::cardmem::commit::is_oom_hresult(*hr),
        crate::cardmem::commit::reclaim_emergency,
        || {
            heap_raw = std::ptr::null_mut();
            offset = 0;
            piece = std::ptr::null_mut();
            bytes = 0;
            alignment = 0;
            how = 0;
            saved = 0;
            let hr = unsafe {
                larp_d3d12ma_alloc_late(
                    allocator.0,
                    host.device.as_raw(),
                    plain,
                    late_may_grow,
                    allow_4k.into(),
                    &mut heap_raw,
                    &mut offset,
                    &mut piece,
                    &mut bytes,
                    &mut alignment,
                    &mut how,
                    &mut saved,
                )
            };
            if hr.is_ok() { Ok(()) } else { Err(hr) }
        },
    )
    .err()
    .unwrap_or(windows::Win32::Foundation::S_OK);
    let nested_heap_us = tex_scope.as_ref().map_or(0, CreateTexScope::take_nested_heap_us);
    let (mut info_us, mut alloc_us, mut grow_us, mut placed_us, mut pool_idx) = (0u64, 0u64, 0u64, 0u64, -2i32);
    if tex_scope.is_some() {
        // SAFETY: reads and clears thread-local timing fields.
        unsafe {
            larp_d3d12ma_tex_timing_end(&mut info_us, &mut alloc_us, &mut grow_us, &mut placed_us, &mut pool_idx);
        }
    }
    drop(tex_scope);
    if alloc_hr.is_err() || heap_raw.is_null() || piece.is_null() {
        if alloc_hr.is_err() {
            let _ = crate::heaps::creation_lost(&alloc_hr.into(), "a placed texture allocation");
        }
        return None;
    }
    let mut placed_desc = *desc1;
    if alignment != 0 {
        placed_desc.Alignment = alignment;
    }
    if how & 8 != 0 {
        // `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` (0x400, Agility SDK 1.616+).
        placed_desc.Flags =
            windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS(placed_desc.Flags.0 | 0x400);
    }
    let mut texture: Option<ID3D12Resource> = None;
    let t_place = t0.map(|_| std::time::Instant::now());
    // SAFETY: `heap_raw` is non-owning (kept alive by `piece` until attached or
    // released below); wrap in `ManuallyDrop` so Rust never calls `Release()`.
    let created = unsafe {
        let heap_ref = std::mem::ManuallyDrop::new(ID3D12Heap::from_raw(heap_raw));
        device10.CreatePlacedResource2(
            &*heap_ref,
            offset,
            &placed_desc,
            layout,
            clear_value,
            casts,
            &mut texture,
        )
    };
    let Some(tex) = created.as_ref().ok().and(texture) else {
        // SAFETY: `piece` was returned by `larp_d3d12ma_alloc` and not attached.
        unsafe { larp_d3d12ma_release_piece(piece) };
        if let Err(e) = &created {
            let _ = crate::heaps::creation_lost(e, "an enhanced placed texture's creation");
        }
        return None;
    };
    // SAFETY: `tex` is live; on success `larp_d3d12ma_attach_piece` attaches `piece`
    // and drops our temporary ref. On failure drop `tex` FIRST while `piece` is still
    // held so the placed ID3D12Resource never outlives its D3D12MA allocation.
    if unsafe { larp_d3d12ma_attach_piece(tex.as_raw(), piece) }.is_err() {
        drop(tex);
        // SAFETY: attachment failed so `piece` still holds our temporary ref.
        unsafe { larp_d3d12ma_release_piece(piece) };
        return None;
    }
    if let Some(tp) = t_place {
        placed_us = tp.elapsed().as_micros() as u64;
    }
    if let Some(t0) = t0 {
        // Avoid double-counting nested synchronous `CreateHeap` time inside `create_tex`.
        let us = (t0.elapsed().as_micros() as u64).saturating_sub(nested_heap_us);
        crate::hitch::record_extra(crate::hitch::Extra::CreateTex, us, bytes);
        if us >= 5_000 && crate::hitch::world_frames_drawn() >= 10 {
            tracing::warn!(
                target: "larp_gpu::hitch",
                ms = format_args!("{:.1}", us as f64 / 1000.0),
                info_ms = format_args!("{:.1}", info_us as f64 / 1000.0),
                alloc_ms = format_args!("{:.1}", alloc_us as f64 / 1000.0),
                grow_ms = format_args!("{:.1}", grow_us as f64 / 1000.0),
                placed_ms = format_args!("{:.1}", placed_us as f64 / 1000.0),
                pool = pool_idx,
                nested_heap_ms = format_args!("{:.1}", nested_heap_us as f64 / 1000.0),
                bytes,
                how,
                frame = crate::frame::current(),
                "slow_tex what=d3d12ma_tex2"
            );
        }
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::info!(
            "placed textures: title texture objects sub-allocated in D3D12MA heaps via CreatePlacedResource2 (LARP_PLACED_TITLE_TEXTURES=1)"
        );
    });
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    crate::hitch::add_tex_made(1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("title texture placed in a heap", bytes);
    Some(tex)
}

/// The bytes of the allocator's heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    block_usage().map(|[count, pooled, all, _]| [count, pooled, all])
}

/// `[block_count, pooled_bytes, all_bytes, taken_bytes]` for `#5691` compaction.
pub(crate) fn block_usage() -> Option<[u64; 4]> {
    let allocator = ALLOCATOR.get()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: live allocator and our own out pointers.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all, taken])
}

/// Resolves `(reg_floor, should_arm_cooldown)` for [`drain_spares_now`]:
/// - During brief (`< 2_000 ms`) non-OOM focused, non-critical over-budget ticks:
///   preserves full `base_reg_floor` (`12` on `8 GB <= 8 MiB` blocks; `4` on
///   `<= 4.5 GiB` Maxwell; `0` on `> 8.5 GiB`) instead of slashing `12 -> 4`,
///   and skips `arm_trim_cooldown` to break the `cooldown_skips` feedback loop.
/// - Immediately drains to `0` on `keep > 0`, `is_oom`, `CommitPressure::Critical`,
///   `device_lost`, or unfocused, and slashes `12 -> 4` once `over_budget_ms >= 2_000`,
///   arming trim cooldown normally.
#[inline]
const fn drain_spares_reg_floor_and_cooldown(
    keep: usize,
    base_reg_floor: usize,
    is_oom: bool,
    focused: bool,
    commit_critical: bool,
    device_lost: bool,
    over_budget_ms: u64,
) -> (usize, bool) {
    if keep > 0 || is_oom || commit_critical || device_lost || !focused {
        return (0, true);
    }
    if crate::heaps::over_budget_grace_active(
        is_oom,
        focused,
        commit_critical,
        device_lost,
        over_budget_ms,
    ) {
        (base_reg_floor, false)
    } else {
        (reg_recycle_idle_floor(base_reg_floor), true)
    }
}

/// Synchronously drains idle pre-warmed spare texture heaps (down to `keep`
/// heaps) off-lock for emergency `E_OUTOFMEMORY` reclaim (`278bccfa`: also
/// flushing queued deferred texture-heap drops).
/// During brief (`< 2_000 ms`) non-OOM focused, non-critical `OverBudget` ticks,
/// preserves `small_floor` AND full `reg_floor` (`12` on `8 GB`, unchanged `4`/`0`
/// on `<= 4.5 GiB`/`> 8.5 GiB`), skips `arm_trim_cooldown` to cure `cooldown_skips`,
/// and offloads any excess drops to `larp-texheap-dealloc`. Uses `try_lock` so it
/// is always deadlock-free.
pub(crate) fn drain_spares_now(keep: usize) -> u64 {
    let oom_now = current_oom_urgent_count();
    let is_oom = oom_now > LAST_OOM_DRAIN_SEEN.fetch_max(oom_now, Ordering::AcqRel);
    let now_ms = crate::host::now_ms();
    let focused = SPARE_FOCUS_LOST_AT_MS.load(Ordering::Relaxed) == 0;
    let commit_critical =
        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
    let device_lost = crate::heaps::device_lost();
    let over_budget_ms = crate::heaps::observe_over_budget_ms(now_ms);
    let Some(pool) = SPARE_POOL.get() else {
        if is_oom {
            let _ = flush_deferred_drops_now();
        }
        return 0;
    };
    let (to_drop, dropped_bytes, floor_saved, small_floor) = {
        let Ok(mut st) = pool.state.try_lock() else {
            if is_oom {
                let _ = flush_deferred_drops_now();
            }
            return 0;
        };
        let regular_block = block_size();
        let small_floor = if keep > 0 || is_oom || !focused {
            0
        } else {
            small_spare_floor_now()
        };
        let base_reg_floor = reg_recycle_floor_now(regular_block);
        let (reg_floor, arm_cooldown) = drain_spares_reg_floor_and_cooldown(
            keep,
            base_reg_floor,
            is_oom,
            focused,
            commit_critical,
            device_lost,
            over_budget_ms,
        );
        let mut total: usize = st.buckets.iter().map(|b| b.heaps.len()).sum();
        let mut to_drop = Vec::new();
        let mut dropped_bytes = 0u64;
        let mut floor_saved = false;
        while total > keep {
            if let Some(b) = st
                .buckets
                .iter_mut()
                .filter(|b| {
                    let keep_here = bucket_floor_for(b.spec, regular_block, small_floor, reg_floor);
                    b.heaps.len() > keep_here
                })
                .max_by_key(|b| {
                    trim_victim_key(
                        b.heaps.len(),
                        is_rtds(b.spec),
                        is_small_bucket(b.spec, regular_block),
                    )
                })
                && let Some(h) = b.heaps.pop()
            {
                dropped_bytes = dropped_bytes.saturating_add(b.spec.size);
                to_drop.push(h.heap);
                total -= 1;
            } else {
                if small_floor > 0 && total > keep {
                    floor_saved = true;
                }
                break;
            }
        }
        if dropped_bytes > 0 {
            for b in &mut st.buckets {
                b.demand_refill = false;
            }
            ULTRA_REFILL_PENDING.store(false, Ordering::Release);
            SPARE_TRIM_DROPS.fetch_add(to_drop.len() as u64, Ordering::Relaxed);
            if arm_cooldown {
                arm_trim_cooldown(now_ms);
            }
            let _ = SPARE_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                Some(cur.saturating_sub(dropped_bytes))
            });
        }
        (to_drop, dropped_bytes, floor_saved, small_floor)
    };
    if floor_saved {
        record_spare_floor_kept("drain_spares_now", small_floor);
    }
    let bypass_deferral =
        should_bypass_texheap_deferral(is_oom, commit_critical, device_lost, over_budget_ms);
    enqueue_texheap_dealloc(to_drop, bypass_deferral);
    if is_oom {
        let _ = flush_deferred_drops_now();
    }
    dropped_bytes
}

/// Wakes the spare-pool trimmer immediately when Windows commit pressure rises (`02-larpcity #123`).
pub(crate) fn trim_empty_for_commit_pressure() {
    if !should_trim_empty_heaps(crate::host::on_wine()) {
        return;
    }
    if let Some(pool) = SPARE_POOL.get() {
        pool.wake.notify_all();
    }
}

/// Bytes droppable from one spare bucket without violating `small_floor`.
#[inline]
pub(crate) const fn reclaimable_bytes_for_bucket(
    size: u64,
    count: usize,
    is_small: bool,
    small_floor: usize,
) -> u64 {
    let floor = if is_small { small_floor } else { 0 };
    let droppable = count.saturating_sub(floor);
    size.saturating_mul(droppable as u64)
}

/// Computes droppable idle spare bytes across `SPARE_POOL` without violating
/// the per-small-bucket `small_floor`. Uses `try_lock` so it is deadlock-free;
/// returns `None` only when `pool.state` is momentarily contended.
pub(crate) fn reclaimable_spare_bytes_try() -> Option<u64> {
    let total = SPARE_BYTES.load(Ordering::Relaxed);
    if total == 0 {
        return Some(0);
    }
    let small_floor = small_spare_floor_now();
    let regular_block = block_size();
    let reg_floor = reg_recycle_floor_now(regular_block);
    if small_floor == 0 && reg_floor == 0 {
        return Some(total);
    }
    let pool = SPARE_POOL.get()?;
    let st = pool.state.try_lock().ok()?;
    Some(
        st.buckets
            .iter()
            .map(|b| {
                let floor = bucket_floor_for(b.spec, regular_block, small_floor, reg_floor);
                reclaimable_bytes_for_bucket(b.spec.size, b.heaps.len(), floor > 0, floor)
            })
            .sum(),
    )
}

/// Total bytes currently sitting idle in `SPARE_POOL` (including any protected
/// `small_floor` spare; use `reclaimable_spare_bytes_try` for trim/backoff decisions).
#[allow(dead_code)]
#[inline]
pub(crate) fn empty_spare_bytes() -> u64 {
    SPARE_BYTES.load(Ordering::Relaxed)
}

/// Normal per-look compaction limits, expanded when `used > target()`
/// (`51-larp-battlemage e6533d5`, tightened for crisp `larp-submit` slices).
#[allow(dead_code)]
pub(crate) const COMPACT_MOST_BYTES: u64 = 16 << 20;
#[allow(dead_code)]
pub(crate) const COMPACT_MOST_TEXTURES: usize = 16;
#[allow(dead_code)]
pub(crate) const COMPACT_MOST_REFUSED: u32 = 2;
const COMPACT_NEAR: u64 = 256 << 20;
const COMPACT_NEAR_SMALL: u64 = 512 << 20;
const COMPACT_PROACTIVE_UNDER: u64 = 10 << 30;

#[allow(dead_code)]
#[inline]
pub(crate) const fn compact_limits(card_over: bool) -> (u64, usize, u32) {
    if card_over {
        (128 << 20, 192, 8)
    } else {
        (COMPACT_MOST_BYTES, COMPACT_MOST_TEXTURES, COMPACT_MOST_REFUSED)
    }
}

/// Lock-free wake flags for `CompactionGate` when a pooled texture is freed
/// under `MIPS` (`51-larp-battlemage e6533d5`) or on urgent OOM wake.
static POOLED_FREED: AtomicBool = AtomicBool::new(false);
static POOLED_FREED_BYTES: AtomicU64 = AtomicU64::new(0);
static COMPACT_OOM_RESET: AtomicBool = AtomicBool::new(false);

#[allow(dead_code)]
#[inline]
pub(crate) fn notify_pooled_release() {
    POOLED_FREED.store(true, Ordering::Relaxed);
}

/// Records pooled bytes released/evicted so compaction refusal backoff resets
/// only after meaningful VRAM (`>= block_size()`) opens up, not on tiny 4 KiB churn.
#[inline]
pub(crate) fn notify_pooled_release_bytes(bytes: u64) {
    POOLED_FREED.store(true, Ordering::Relaxed);
    if bytes > 0 {
        POOLED_FREED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Consumes accumulated freed bytes once they reach `threshold` (returning `true`
/// and resetting the accumulator).
#[inline]
pub(crate) fn take_significant_pooled_freed(threshold: u64) -> bool {
    if threshold == 0 {
        return false;
    }
    let cur = POOLED_FREED_BYTES.load(Ordering::Relaxed);
    if cur < threshold {
        return false;
    }
    POOLED_FREED_BYTES.swap(0, Ordering::AcqRel) >= threshold
}

/// Wakes the compaction scheduler on the next `check_compaction` pass (e.g.
/// from `cardmem::trim` when pressure escalates or on OOM) and requests an
/// immediate refusal-backoff reset.
#[allow(dead_code)]
#[inline]
pub(crate) fn wake_compaction() {
    COMPACT_OOM_RESET.store(true, Ordering::Release);
    notify_pooled_release();
}

/// Returns `true` when an urgent wake or real `E_OUTOFMEMORY` `trim_urgent()`
/// occurred since the last compaction check.
#[inline]
pub(crate) fn take_compact_oom_reset() -> bool {
    let wake = COMPACT_OOM_RESET.swap(false, Ordering::AcqRel);
    let oom_now = current_oom_urgent_count();
    let oom = oom_now > LAST_OOM_COMPACT_SEEN.fetch_max(oom_now, Ordering::AcqRel);
    wake || oom
}

#[allow(dead_code)]
#[inline]
pub(crate) fn take_pooled_freed() -> bool {
    POOLED_FREED.swap(false, Ordering::Relaxed)
}

/// Exponential refusal/no-progress cooldown backoff (`32 -> 64 -> 128 -> 256 -> 512` frames).
pub(crate) const REFUSAL_BACKOFF_BASE: u64 = 32;
pub(crate) const REFUSAL_BACKOFF_MAX: u64 = 512;
/// Minimum bytes relocated in a pass with refusals to count as real reclamation progress.
pub(crate) const COMPACT_PROGRESS_RESET_BYTES: u64 = 1 << 20;

#[inline]
pub(crate) const fn refusal_backoff_frames(streak: u32) -> u64 {
    if streak == 0 {
        0
    } else {
        let raw_shift = streak - 1;
        let shift = if raw_shift > 4 { 4 } else { raw_shift };
        let frames = REFUSAL_BACKOFF_BASE.saturating_mul(1u64 << shift);
        if frames > REFUSAL_BACKOFF_MAX {
            REFUSAL_BACKOFF_MAX
        } else {
            frames
        }
    }
}

/// Minimum frame cooldown between compaction scans even when `moved > 0`,
/// preventing frequent `check_compaction` stalls on `< 10 GiB` GPUs.
/// On `<= 4.5 GiB` GPUs running at low FPS, an 8-frame over-budget cooldown
/// (`~0.8-1.0 s` at `8-10 FPS` instead of `3.2-4.5 s`) lets background
/// compaction reclaim fragmented texture heaps promptly.
pub(crate) const MIN_SCAN_GAP_OVER_ULTRA_LOW: u64 = 8;
pub(crate) const MIN_SCAN_GAP_OVER: u64 = 32;
pub(crate) const MIN_SCAN_GAP_NORMAL: u64 = 96;

/// Flight-gated compaction scheduler with minimum frame cooldown,
/// 1..=64-frame exponential backoff on empty scans (`51-larp-battlemage e6533d5`),
/// and 32..=512-frame exponential backoff on futile refusal passes.
/// Exposed for `mips.rs` to wire.
#[allow(dead_code)]
#[derive(Default)]
pub(crate) struct CompactionGate {
    last_compact_flight: u64,
    last_scan_frame: u64,
    has_scanned: bool,
    was_over: bool,
    ultra_low_vram: bool,
    skip_frames: u64,
    retry_at: u64,
    refusal_streak: u32,
    last_budget: u64,
    last_blocks: u64,
    has_blocks: bool,
}

#[allow(dead_code)]
impl CompactionGate {
    #[inline]
    pub(crate) fn set_ultra_low_vram(&mut self, ultra_low_vram: bool) {
        self.ultra_low_vram = ultra_low_vram;
    }

    #[inline]
    pub(crate) fn refusal_streak(&self) -> u32 {
        self.refusal_streak
    }

    #[inline]
    pub(crate) fn retry_at(&self) -> u64 {
        self.retry_at
    }

    #[inline]
    const fn min_gap(card_over: bool, ultra_low_vram: bool) -> u64 {
        if card_over {
            if ultra_low_vram { MIN_SCAN_GAP_OVER_ULTRA_LOW } else { MIN_SCAN_GAP_OVER }
        } else {
            MIN_SCAN_GAP_NORMAL
        }
    }

    /// Returns `true` when pooled block count strictly dropped (a heap was freed).
    pub(crate) fn note_block_count(&mut self, blocks: u64) -> bool {
        let freed = self.has_blocks && blocks < self.last_blocks;
        self.last_blocks = blocks;
        self.has_blocks = true;
        freed
    }

    pub(crate) fn notify_freed(&mut self) {
        // Tiny single-texture releases must not defeat active futile-refusal backoff;
        // use `notify_significant_free()` / `notify_heap_freed()` / `notify_oom()`.
        if self.refusal_streak > 0 {
            return;
        }
        self.skip_frames = 0;
        if self.has_scanned && self.retry_at != 0 {
            let floor = self
                .last_scan_frame
                .saturating_add(Self::min_gap(self.was_over, self.ultra_low_vram));
            self.retry_at = floor;
        }
    }

    pub(crate) fn notify_significant_free(&mut self) {
        self.refusal_streak = 0;
        self.skip_frames = 0;
        if self.has_scanned && self.retry_at != 0 {
            let floor = self
                .last_scan_frame
                .saturating_add(Self::min_gap(self.was_over, self.ultra_low_vram));
            self.retry_at = floor;
        }
    }

    pub(crate) fn notify_heap_freed(&mut self) {
        self.notify_significant_free();
    }

    pub(crate) fn notify_oom(&mut self) {
        self.refusal_streak = 0;
        self.skip_frames = 0;
        self.retry_at = 0;
    }

    /// Resets refusal backoff once live DXGI budget recovers meaningfully
    /// (`>= +25%` above the recorded trough or crosses out of `<= ULTRA_LOW_VRAM_MAX`,
    /// `BNT-124`). Keeps the lowest unseen baseline until recovery triggers so
    /// gradual ramps still reset.
    pub(crate) fn notify_budget_recovered(&mut self, budget: u64) -> bool {
        if budget == 0 {
            return false;
        }
        let prev = self.last_budget;
        if prev == 0 || budget < prev {
            self.last_budget = budget;
            return false;
        }
        if budget == prev {
            return false;
        }
        let jumped_25pct = u128::from(budget) * 4 >= u128::from(prev) * 5;
        let exited_ultra_low = prev <= ULTRA_LOW_VRAM_MAX && budget > ULTRA_LOW_VRAM_MAX;
        if jumped_25pct || exited_ultra_low {
            self.last_budget = budget;
            self.refusal_streak = 0;
            self.skip_frames = 0;
            self.retry_at = 0;
            return true;
        }
        false
    }

    #[inline]
    pub(crate) fn last_flight_done(&self, finished: u64) -> bool {
        finished >= self.last_compact_flight
    }

    pub(crate) fn ready(&mut self, frame: u64, finished: u64, card_over: bool) -> bool {
        let rising_over = card_over && !self.was_over;
        self.was_over = card_over;
        if rising_over && self.refusal_streak == 0 {
            self.skip_frames = 0;
            self.retry_at = 0;
        }
        finished >= self.last_compact_flight && frame >= self.retry_at
    }

    pub(crate) fn scanned(&mut self, frame: u64, flight: u64, moved: usize) {
        self.scanned_with_refusals(frame, flight, moved, 0, 0, false);
    }

    pub(crate) fn scanned_with_refusals(
        &mut self,
        frame: u64,
        flight: u64,
        moved: usize,
        moved_bytes: u64,
        refused: u32,
        backoff_enabled: bool,
    ) {
        self.last_scan_frame = frame;
        self.has_scanned = true;
        let min_gap = Self::min_gap(self.was_over, self.ultra_low_vram);
        let progress = moved > 0 && (refused == 0 || moved_bytes >= COMPACT_PROGRESS_RESET_BYTES);
        if backoff_enabled && refused > 0 {
            if progress {
                self.last_compact_flight = flight;
                self.refusal_streak = 0;
                self.skip_frames = 0;
                self.retry_at = frame.saturating_add(min_gap);
            } else {
                if moved > 0 {
                    self.last_compact_flight = flight;
                }
                self.refusal_streak = self.refusal_streak.saturating_add(1).min(32);
                let backoff = refusal_backoff_frames(self.refusal_streak);
                self.skip_frames = 0;
                self.retry_at = frame.saturating_add(backoff.max(min_gap));
            }
            return;
        }
        if moved > 0 {
            self.last_compact_flight = flight;
            self.refusal_streak = 0;
            self.skip_frames = 0;
            self.retry_at = frame.saturating_add(min_gap);
        } else {
            self.skip_frames = (self.skip_frames * 2).clamp(1, 64);
            self.retry_at = frame.saturating_add((1 + self.skip_frames).max(min_gap));
        }
    }
}

/// Returns `Some(card_over)` when compaction may run:
/// - `< 10 GiB` GPUs (`0 < budget < 10 GiB`): scans only once VRAM is within
///   `COMPACT_NEAR_SMALL` (512 MiB) of `target()`, avoiding 50–75% VRAM churn.
/// - `>= 10 GiB` GPUs (16–32 GB): preserves the `COMPACT_NEAR` (256 MiB)
///   margin so roomy cards skip scans until near target.
#[allow(dead_code)]
#[inline]
pub(crate) fn compaction_pressure_for(figures: Option<(u64, u64)>, budget: u64) -> Option<bool> {
    let (used, target) = figures?;
    let margin = if budget > 0 && budget < COMPACT_PROACTIVE_UNDER {
        COMPACT_NEAR_SMALL
    } else {
        COMPACT_NEAR
    };
    (used > target.saturating_sub(margin)).then_some(used > target)
}

/// Excludes whole idle spare blocks when measuring fragmentation in occupied
/// pooled heaps (`40-delusion 5121e31`).
#[allow(dead_code)]
#[inline]
pub(crate) fn compaction_occupied_bytes(pooled: u64, taken: u64, empty: u64) -> u64 {
    pooled.saturating_sub(empty).max(taken.min(pooled))
}

/// Gradual idle spare-reserve release tracker (`40-delusion 5121e31`): waits
/// 5 s without spare consumption, then releases at most 1 block per second
/// above the headroom-adjusted floor.
#[allow(dead_code)]
#[derive(Default)]
struct Reserve {
    previous: Option<u64>,
    quiet_since: Option<std::time::Instant>,
    last_release: Option<std::time::Instant>,
}

#[allow(dead_code)]
impl Reserve {
    fn sample(&mut self, now: std::time::Instant, empty: u64, room: u64, block: u64) -> bool {
        use std::time::Duration;
        if block == 0 {
            return false;
        }
        let floor = block.saturating_mul(2);
        if self.previous.replace(empty).is_some_and(|n| n > empty) {
            self.quiet_since = Some(now);
        }
        let quiet = now.saturating_duration_since(*self.quiet_since.get_or_insert(now));
        let extra = if room >= 1024 << 20 { 2 } else if room >= 512 << 20 { 1 } else { 0 };
        let target = floor.saturating_add(block.saturating_mul(extra));
        empty >= target.saturating_add(block)
            && quiet >= Duration::from_secs(5)
            && self.last_release.is_none_or(|t| now.saturating_duration_since(t) >= Duration::from_secs(1))
    }
}

/// Gradually releases at most one idle spare texture heap per second after 5 s
/// of quiet spare usage when VRAM headroom shrinks (`40-delusion 5121e31`).
#[allow(dead_code)]
pub(crate) fn trim_reserve(room: Option<u64>) {
    static STATE: std::sync::LazyLock<Mutex<Reserve>> = std::sync::LazyLock::new(Default::default);
    let Some(room) = room else { return };
    let empty = empty_spare_bytes();
    if empty == 0 {
        return;
    }
    let block = block_size();
    let now = std::time::Instant::now();
    let eligible = {
        let mut st = STATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let ok = st.sample(now, empty, room, block);
        if ok {
            st.last_release = Some(now);
            st.previous = Some(empty.saturating_sub(block));
        }
        ok
    };
    if eligible {
        request_trim(block);
    }
}

const COMPACT_WANTED_FLOOR: u64 = 192 << 20;
const COMPACT_WANTED_FLOOR_ULTRA_LOW: u64 = 64 << 20;
/// Severe fragmentation threshold (`NS3-9.4` / `20-tequila b08df173`): when
/// pooled file-texture heaps have at least `256 MiB` free AND `>= 1/3` of
/// occupied bytes are stranded holes, override the non-pressure streaming wait
/// (only when `refusal_streak == 0` so low-VRAM refusal backoff stays intact).
const SEVERE_HOLES_FLOOR: u64 = 256 << 20;

#[inline]
pub(crate) const fn severe_fragmentation_for(occupied: u64, taken: u64) -> bool {
    if occupied <= taken {
        return false;
    }
    let free = occupied.saturating_sub(taken);
    free >= SEVERE_HOLES_FLOOR && free.saturating_mul(3) >= occupied
}

static SEVERE_FRAG_OVERRIDES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
pub(crate) fn note_severe_frag_override() -> u64 {
    SEVERE_FRAG_OVERRIDES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

#[cfg(test)]
mod severe_frag_tests {
    use super::*;

    #[test]
    fn severe_fragmentation_requires_256mib_and_one_third_free() {
        const MIB: u64 = 1 << 20;
        assert!(!severe_fragmentation_for(512 * MIB, 300 * MIB)); // 212 MiB < 256 MiB
        assert!(!severe_fragmentation_for(1024 * MIB, 768 * MIB)); // 256 MiB but 256*3=768 < 1024
        assert!(severe_fragmentation_for(768 * MIB, 512 * MIB)); // 256 MiB and 256*3=768 >= 768
        assert!(severe_fragmentation_for(1200 * MIB, 800 * MIB)); // 400 MiB and 400*3=1200 >= 1200
        assert!(!severe_fragmentation_for(500 * MIB, 500 * MIB)); // 0 free
    }
}

/// Whether stranded free space across pooled texture heaps warrants compaction
/// (`LarpCity #5691` + `26-mandy e9d164e48`): pin minimum floor to
/// `(192 << 20).max(block * 3)` on normal/low-VRAM cards so small 8/16/32 MiB
/// heaps don't thrash compaction on 16-96 MiB slack (-4.5% FPS / 2.3x hitches),
/// and `(64 << 20).max(block * 3)` on `ultra_low_vram` (`<= 4,608 MiB`) cards.
#[inline]
pub(crate) const fn compaction_wanted_for(
    pooled: u64,
    taken: u64,
    block: u64,
    _card_over: bool,
    ultra_low_vram: bool,
) -> bool {
    if block == 0 || pooled <= taken {
        return false;
    }
    let free = pooled.saturating_sub(taken);
    let floor = if ultra_low_vram {
        COMPACT_WANTED_FLOOR_ULTRA_LOW
    } else {
        COMPACT_WANTED_FLOOR
    };
    let triple = block.saturating_mul(3);
    let slack = if floor > triple { floor } else { triple };
    free >= slack
}

#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) fn compaction_wanted(pooled: u64, taken: u64, block: u64, card_over: bool) -> bool {
    !crate::host::on_wine()
        && compaction_wanted_for(pooled, taken, block, card_over, cached_ultra_low_vram())
}

/// The pool heap holding `texture` as a non-zero ID (`None` for own-heap or unplaced).
pub(crate) fn heap_of(texture: &ID3D12Resource) -> Option<u64> {
    if let Some(heap) = take_last_placed_heap(texture.as_raw() as usize) {
        return (heap != 0).then_some(heap);
    }
    let allocator = ALLOCATOR.get()?;
    let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
    // SAFETY: live allocator & resource, our own out pointers.
    unsafe { larp_d3d12ma_where(allocator.0, texture.as_raw(), &mut heap, &mut taken, &mut size) };
    (heap != 0).then_some(heap)
}

/// Non-target pool heaps holding at most `most_milli` thousandths of a block,
/// sparsest first (up to `cap`), plus free bytes in denser heaps (`LarpCity #5691`).
pub(crate) fn sparse(most_milli: u64, cap: usize) -> Option<(Vec<u64>, u64)> {
    let allocator = ALLOCATOR.get()?;
    let mut heaps = vec![0u64; cap];
    let (mut count, mut free) = (0u64, 0u64);
    // SAFETY: live allocator and our own output buffer of `cap` u64s.
    unsafe { larp_d3d12ma_sparse(allocator.0, most_milli, heaps.as_mut_ptr(), cap as u64, &mut count, &mut free) };
    heaps.truncate((count as usize).min(cap));
    Some((heaps, free))
}

thread_local! {
    static LAST_RELOCATE_OOM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Consumes whether the most recent [`relocate`] failure on this thread was
/// an OOM / commitment-limit HRESULT (`FN2-MEM.2` 10 s retry queue).
pub(crate) fn take_last_relocate_oom() -> bool {
    LAST_RELOCATE_OOM.replace(false)
}

#[inline]
const fn is_oom_hr(hr: i32) -> bool {
    let code = hr as u32;
    code == 0x8007_000E || code == 0x8007_05AF
}

/// Places a clone of `old` in an existing denser heap of the same pool
/// (`NEVER_ALLOCATE`; `LarpCity #5691`), starting in `COMMON` when eligible
/// for hardware `COPY` DMA uploads or `COPY_DEST` otherwise.
pub(crate) fn relocate(host: &crate::host::Host, old: &ID3D12Resource) -> Option<(ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
    LAST_RELOCATE_OOM.set(false);
    if crate::heaps::device_lost() {
        return None;
    }
    let allocator = ALLOCATOR.get()?;
    let mut texture = std::ptr::null_mut();
    let mut heap_id = 0u64;
    let mut bytes = 0u64;
    // SAFETY: plain desc query on a live resource.
    let desc = unsafe { old.GetDesc() };
    let initial = if crate::resource::copy_queue_eligible(&desc) {
        D3D12_RESOURCE_STATE_COMMON
    } else {
        D3D12_RESOURCE_STATE_COPY_DEST
    };
    // SAFETY: live allocator, device, and `old` resource; our own out pointers.
    let hr = unsafe {
        larp_d3d12ma_relocate(
            allocator.0,
            host.device.as_raw(),
            old.as_raw(),
            initial.0,
            i32::from(compact_drain_blocks_enabled()),
            &mut texture,
            &mut heap_id,
            &mut bytes,
        )
    };
    if hr.is_err() || texture.is_null() {
        if hr.is_err() {
            if is_oom_hr(hr.0) {
                LAST_RELOCATE_OOM.set(true);
            }
            let _ = crate::heaps::creation_lost(&hr.into(), "a relocated texture's creation");
        }
        return None;
    }
    record_last_placed_heap(texture as usize, heap_id);
    // SAFETY: `larp_d3d12ma_relocate` transferred one COM ref to us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, BLOCK_LOW_VRAM, choose_block_size, heaps_to_trim, prewarm_headroom};

    #[test]
    fn first_spare_matches_d3d12ma_grow_gate_and_trim_is_gradual() {
        // Non-RT/DS keeps 0 extra headroom for `have < 2` (both spares match exact `may_grow(block)`);
        // RT/DS keeps 0 for `have == 0`; additional spares require 1 block of headroom.
        assert_eq!(prewarm_headroom(0, BLOCK, false), 0);
        assert_eq!(prewarm_headroom(1, BLOCK, false), 0);
        assert_eq!(prewarm_headroom(2, BLOCK, false), BLOCK);
        assert_eq!(prewarm_headroom(4, BLOCK, false), BLOCK);
        assert_eq!(prewarm_headroom(0, BLOCK, true), 0);
        assert_eq!(prewarm_headroom(1, BLOCK, true), BLOCK);
        assert_eq!(prewarm_headroom(4, BLOCK, true), BLOCK);

        // Minor VRAM overshoot (< 2 blocks) trims only the excess while keeping 1 emergency spare.
        assert_eq!(heaps_to_trim(5, 1, BLOCK), 1);
        assert_eq!(heaps_to_trim(5, BLOCK, BLOCK), 1);
        assert_eq!(heaps_to_trim(5, BLOCK + 1, BLOCK), 2);
        assert_eq!(heaps_to_trim(2, BLOCK + 1, BLOCK), 1);
        assert_eq!(heaps_to_trim(1, BLOCK, BLOCK), 0);
        // Heavy overshoot (>= 2 blocks) drops all idle spares.
        assert_eq!(heaps_to_trim(5, 2 * BLOCK, BLOCK), 5);
        assert_eq!(heaps_to_trim(1, 2 * BLOCK, BLOCK), 1);
        assert_eq!(heaps_to_trim(0, 2 * BLOCK, BLOCK), 0);

        // <= 12 GB cards use 32 MiB blocks for higher reclamation granularity; 16+ GB stay 64 MiB.
        assert_eq!(choose_block_size(Some(10 << 30), false, None), BLOCK_LOW_VRAM);
        assert_eq!(choose_block_size(Some(14 << 30), false, None), BLOCK);
        assert_eq!(choose_block_size(Some(14 << 30), true, None), BLOCK_LOW_VRAM);
        assert_eq!(choose_block_size(Some(10 << 30), false, Some(64)), BLOCK);
        assert_eq!(choose_block_size(Some(10 << 30), false, Some(256)), 256 << 20);
        assert_eq!(super::parse_block_mb_env(Some("48"), Some("32")), Some(48));
        assert_eq!(super::parse_block_mb_env(None, Some("32")), Some(32));
        assert_eq!(super::parse_block_mb_env(None, Some("256")), Some(256));
        assert_eq!(super::parse_block_mb_env(None, Some("4")), None);
        assert_eq!(super::parse_block_mb_env(None, Some("512")), None);

        // RTDS (0x1084) vs non-RTDS (0x1044): must not confuse the shared DENY_BUFFERS bit (0x04).
        let rtds = super::SpareSpec {
            size: BLOCK_LOW_VRAM,
            alignment: 4 << 20,
            flags: 0x1000 | (windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32),
        };
        let non_rtds = super::SpareSpec {
            size: BLOCK_LOW_VRAM,
            alignment: 64 << 10,
            flags: 0x1000 | (windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0 as u32),
        };
        assert!(super::is_rtds(rtds));
        assert!(!super::is_rtds(non_rtds));
        assert_eq!(super::bucket_target_for(rtds, 10, true, BLOCK_LOW_VRAM), 3);
        assert_eq!(super::bucket_target_for(non_rtds, 10, true, BLOCK_LOW_VRAM), 7);
        assert_eq!(super::bucket_target_for(rtds, 5, true, BLOCK_LOW_VRAM), 2);
        assert_eq!(super::bucket_target_for(non_rtds, 5, true, BLOCK_LOW_VRAM), 3);
        assert_eq!(super::bucket_target_for(rtds, 4, true, BLOCK_LOW_VRAM), 2);
        assert_eq!(super::bucket_target_for(non_rtds, 4, true, BLOCK_LOW_VRAM), 2);
        assert_eq!(super::bucket_target_for(rtds, 3, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(non_rtds, 3, true, BLOCK_LOW_VRAM), 2);
        assert_eq!(super::bucket_target_for(rtds, 8, true, BLOCK_LOW_VRAM), 2);
        assert_eq!(super::bucket_target_for(non_rtds, 8, true, BLOCK_LOW_VRAM), 6);
        assert_eq!(super::bucket_target_for(rtds, 2, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(non_rtds, 2, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(rtds, 1, true, BLOCK_LOW_VRAM), 0);
        assert_eq!(super::bucket_target_for(non_rtds, 1, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(rtds, 0, true, BLOCK_LOW_VRAM), 0);
        assert_eq!(super::bucket_target_for(non_rtds, 0, true, BLOCK_LOW_VRAM), 0);

        // Adaptive VRAM-aware spare target curve: 12 (<65%), 6 (65-82%), 4 (83-91%),
        // 3 (92-97%: 2 non-RTDS + 1 RTDS), 1 (>=98%: 1 emergency non-RTDS), with RAM taper.
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(super::adaptive_spare_target(None, None, Some(8 * GIB)), 12);
        assert_eq!(super::adaptive_spare_target(None, Some(40), Some(8 * GIB)), 12);
        assert_eq!(super::adaptive_spare_target(None, Some(65), Some(8 * GIB)), 6);
        assert_eq!(super::adaptive_spare_target(None, Some(82), Some(8 * GIB)), 6);
        assert_eq!(super::adaptive_spare_target(None, Some(83), Some(8 * GIB)), 4);
        assert_eq!(super::adaptive_spare_target(None, Some(91), Some(8 * GIB)), 4);
        assert_eq!(super::adaptive_spare_target(None, Some(92), Some(8 * GIB)), 3);
        assert_eq!(super::adaptive_spare_target(None, Some(97), Some(8 * GIB)), 3);
        assert_eq!(super::adaptive_spare_target(None, Some(98), Some(8 * GIB)), 1);
        assert_eq!(super::adaptive_spare_target(None, Some(105), Some(8 * GIB)), 1);
        assert_eq!(super::adaptive_spare_target(Some(0), Some(20), Some(8 * GIB)), 0);
        assert_eq!(super::adaptive_spare_target(Some(6), Some(90), Some(8 * GIB)), 6);
        assert_eq!(super::adaptive_spare_target(None, Some(20), Some(768 << 20)), 2);
        assert_eq!(super::adaptive_spare_target(None, Some(20), Some(256 << 20)), 0);
        // Discrete GPU (`is_uma = false`): default texture heaps live in dedicated VRAM,
        // so transient host-RAM dips keep >= 8 spares down to 128 MiB and >= 4 below 128 MiB.
        assert_eq!(super::adaptive_spare_target_for(None, Some(20), Some(768 << 20), false), 12);
        assert_eq!(super::adaptive_spare_target_for(None, Some(20), Some(400 << 20), false), 8);
        assert_eq!(super::adaptive_spare_target_for(None, Some(20), Some(314 << 20), false), 8);
        assert_eq!(super::adaptive_spare_target_for(None, Some(20), Some(200 << 20), false), 8);
        assert_eq!(super::adaptive_spare_target_for(None, Some(20), Some(100 << 20), false), 4);

        // Effective guards: discrete GPUs keep world-entry runway (>= 10) and Tight-commit
        // floor when dedicated VRAM has >= 2 GiB headroom and `may_grow` holds; UMA/Critical drop to 0.
        use crate::commit_pressure::CommitPressure;
        assert_eq!(
            super::apply_effective_spare_guards(
                None, 8, Some(45), Some(314 << 20), false, true, true, true, false, false, 5, CommitPressure::Normal,
            ),
            10
        );
        assert_eq!(
            super::apply_effective_spare_guards(
                None, 8, Some(45), Some(314 << 20), false, true, true, false, false, false, 5, CommitPressure::Tight,
            ),
            10
        );
        assert_eq!(
            super::apply_effective_spare_guards(
                None, 12, Some(45), Some(314 << 20), false, true, true, false, false, false, 50, CommitPressure::Tight,
            ),
            8
        );
        assert_eq!(
            super::apply_effective_spare_guards(
                None, 12, Some(45), Some(314 << 20), false, true, true, false, false, false, 5, CommitPressure::Critical,
            ),
            0
        );
        assert_eq!(
            super::apply_effective_spare_guards(
                None, 12, Some(45), Some(314 << 20), true, true, true, false, false, false, 5, CommitPressure::Tight,
            ),
            0
        );
        assert_eq!(
            super::apply_effective_spare_guards(
                None, 12, Some(45), Some(314 << 20), false, false, true, false, false, false, 50, CommitPressure::Tight,
            ),
            0
        );

        // Warm priority gives every bucket 1 spare first, then prioritizes regular non-RTDS.
        assert!(super::warm_priority_key(0, false, BLOCK_LOW_VRAM, BLOCK_LOW_VRAM)
            < super::warm_priority_key(0, false, BLOCK_LOW_VRAM * 2, BLOCK_LOW_VRAM));
        assert!(super::warm_priority_key(0, true, BLOCK_LOW_VRAM, BLOCK_LOW_VRAM)
            < super::warm_priority_key(1, false, BLOCK_LOW_VRAM, BLOCK_LOW_VRAM));
        assert!(super::warm_priority_key(1, false, BLOCK_LOW_VRAM, BLOCK_LOW_VRAM)
            < super::warm_priority_key(1, false, BLOCK_LOW_VRAM * 2, BLOCK_LOW_VRAM));
        assert!(super::warm_priority_key(3, false, BLOCK_LOW_VRAM, BLOCK_LOW_VRAM)
            < super::warm_priority_key(1, true, BLOCK_LOW_VRAM, BLOCK_LOW_VRAM));

        // W9A+-5 (`26-mandy e9d164e48`): compaction floor is pinned to max(192 MiB, block * 3).
        assert!(!super::compaction_wanted(128 << 20, 0, 8 << 20, true));
        assert!(super::compaction_wanted(192 << 20, 0, 8 << 20, false));
        assert!(!super::compaction_wanted(160 << 20, 0, 32 << 20, true));
        assert!(super::compaction_wanted(192 << 20, 0, 32 << 20, false));
        assert!(!super::compaction_wanted(256 << 20, 0, 128 << 20, true));
        assert!(super::compaction_wanted(384 << 20, 0, 128 << 20, false));

        // Large/MSAA spare buckets (> regular_block) cap at 1 when effective_base >= 4, else 0.
        let large_non_rtds = super::SpareSpec {
            size: BLOCK_LOW_VRAM * 2,
            alignment: 64 << 10,
            flags: non_rtds.flags,
        };
        assert_eq!(super::bucket_target_for(large_non_rtds, 10, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(large_non_rtds, 6, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(large_non_rtds, 4, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(large_non_rtds, 3, true, BLOCK_LOW_VRAM), 0);

        // Sharded small (<=128 KiB) block sizing & spare targets across 8/12/16+ GB GPUs.
        assert_eq!(super::small_block_size_for(8 << 20), 4 << 20);
        assert_eq!(super::small_block_size_for(16 << 20), 4 << 20);
        assert_eq!(super::small_block_size_for(32 << 20), 8 << 20);
        assert_eq!(super::small_block_size_for(64 << 20), 16 << 20);
        assert_eq!(super::small_block_size_for(128 << 20), 16 << 20);
        let small_non_rtds = super::SpareSpec {
            size: super::small_block_size_for(BLOCK_LOW_VRAM),
            alignment: 64 << 10,
            flags: non_rtds.flags,
        };
        assert_eq!(super::bucket_target_for(small_non_rtds, 12, true, BLOCK_LOW_VRAM), 4);
        assert_eq!(super::bucket_target_for(small_non_rtds, 6, true, BLOCK_LOW_VRAM), 4);
        assert_eq!(super::bucket_target_for(small_non_rtds, 5, true, BLOCK_LOW_VRAM), 2);
        assert_eq!(super::bucket_target_for(small_non_rtds, 4, true, BLOCK_LOW_VRAM), 2);
        assert_eq!(super::bucket_target_for(small_non_rtds, 3, true, BLOCK_LOW_VRAM), 1);
        assert_eq!(super::bucket_target_for(small_non_rtds, 2, true, BLOCK_LOW_VRAM), 0);
    }

    #[test]
    fn texheap_last_placed_heap_tls_is_consume_once_and_aba_safe() {
        super::clear_last_placed_heap();
        assert_eq!(super::take_last_placed_heap(0x1000), None);
        super::record_last_placed_heap(0x1000, 0xDEAD_BEEF);
        // Mismatched resource pointer must not consume the hint.
        assert_eq!(super::take_last_placed_heap(0x2000), None);
        // Exact resource pointer hits once and immediately clears to prevent ABA.
        assert_eq!(super::take_last_placed_heap(0x1000), Some(0xDEAD_BEEF));
        assert_eq!(super::take_last_placed_heap(0x1000), None);
        // Own-heap texture (`heap_id == 0`) still consumes once as `Some(0)`.
        super::record_last_placed_heap(0x3000, 0);
        assert_eq!(super::take_last_placed_heap(0x3000), Some(0));
        assert_eq!(super::take_last_placed_heap(0x3000), None);
        // `clear_last_placed_heap` scrubs any unconsumed hint.
        super::record_last_placed_heap(0x4000, 0xCAFE);
        super::clear_last_placed_heap();
        assert_eq!(super::take_last_placed_heap(0x4000), None);
    }

    #[test]
    fn compaction_gate_limits_pressure_and_reserve_helpers() {
        use std::time::{Duration, Instant};
        use super::{
            CompactionGate, Reserve, compact_limits, compaction_occupied_bytes,
            compaction_pressure_for,
        };

        assert_eq!(compact_limits(false), (16 << 20, 16, 2));
        assert_eq!(compact_limits(true), (128 << 20, 192, 8));
        // Wine/vkd3d-proton retains empty heaps unconditionally and skips trims.
        assert!(super::should_keep_empty_heaps(true, false));
        assert!(super::should_keep_empty_heaps(false, true));
        assert!(!super::should_keep_empty_heaps(false, false));
        assert!(!super::should_trim_empty_heaps(true));
        assert!(super::should_trim_empty_heaps(false));

        let target = 7_000 << 20;
        // < 10 GiB uses COMPACT_NEAR_SMALL (512 MiB); >= 10 GiB preserves COMPACT_NEAR (256 MiB).
        assert_eq!(compaction_pressure_for(Some((0, target)), 8 << 30), None);
        assert_eq!(compaction_pressure_for(Some((target * 3 / 4, target)), 8 << 30), None);
        assert_eq!(compaction_pressure_for(Some((target - (512 << 20), target)), 8 << 30), None);
        assert_eq!(compaction_pressure_for(Some((target - (512 << 20) + 1, target)), 8 << 30), Some(false));
        assert_eq!(compaction_pressure_for(Some((target + 1, target)), 8 << 30), Some(true));
        assert_eq!(compaction_pressure_for(Some((target - (256 << 20), target)), 16 << 30), None);
        assert_eq!(compaction_pressure_for(Some((target - (256 << 20) + 1, target)), 16 << 30), Some(false));
        assert_eq!(compaction_pressure_for(None, 8 << 30), None);

        let b = BLOCK_LOW_VRAM;
        assert_eq!(compaction_occupied_bytes(12 * b, 6 * b, 6 * b), 6 * b);
        assert_eq!(compaction_occupied_bytes(12 * b, 6 * b, 14 * b), 6 * b);
        assert_eq!(compaction_occupied_bytes(12 * b, 14 * b, 0), 12 * b);

        let mut gate = CompactionGate::default();
        assert!(gate.ready(10, 40, false));
        gate.scanned(10, 44, 1);
        gate.notify_freed();
        // Normal cooldown blocks consecutive-frame rescans even after notify_freed.
        assert!(!gate.ready(11, 44, false));
        // Rising edge (false -> true) triggers promptly once flight completes, then cools down.
        assert!(!gate.ready(11, 43, true));
        assert!(gate.ready(11, 44, true));
        gate.scanned(11, 45, 1);
        assert!(!gate.ready(42, 45, true));
        assert!(gate.ready(43, 45, true));

        // Empty-scan backoff enforces at least MIN_SCAN_GAP_NORMAL (96).
        let mut frame = 200;
        gate = CompactionGate::default();
        for skip in [1u64, 2, 4, 8, 16, 32, 64, 64] {
            assert!(gate.ready(frame, 44, false));
            gate.scanned(frame, 44, 0);
            let wait = (1 + skip).max(super::MIN_SCAN_GAP_NORMAL);
            assert!(!gate.ready(frame + wait - 1, 44, false));
            frame += wait;
        }
        // notify_freed keeps the cooldown floor at MIN_SCAN_GAP_NORMAL.
        assert!(gate.ready(frame, 44, false));
        gate.scanned(frame, 44, 0);
        gate.notify_freed();
        assert!(!gate.ready(frame + super::MIN_SCAN_GAP_NORMAL - 1, 44, false));
        assert!(gate.ready(frame + super::MIN_SCAN_GAP_NORMAL, 44, false));

        let t = Instant::now();
        let mut r = Reserve::default();
        assert!(!r.sample(t, 5 * b, 0, b));
        assert!(!r.sample(t + Duration::from_secs(4), 5 * b, 0, b));
        assert!(r.sample(t + Duration::from_secs(5), 5 * b, 0, b));
        r.last_release = Some(t + Duration::from_secs(5));
        assert!(!r.sample(t + Duration::from_secs(5), 5 * b, 0, b));
        // Spare consumption resets quiet timer.
        assert!(!r.sample(t + Duration::from_secs(6), 4 * b, 0, b));
        assert!(!r.sample(t + Duration::from_secs(10), 4 * b, 0, b));
        assert!(r.sample(t + Duration::from_secs(11), 4 * b, 0, b));
    }

    #[test]
    fn compaction_gate_enforces_min_cooldown_across_moves_and_frees() {
        use super::{CompactionGate, MIN_SCAN_GAP_NORMAL, MIN_SCAN_GAP_OVER};

        // Repeated moved > 0 scans still wait >= 32 frames when card_over.
        let mut gate = CompactionGate::default();
        assert!(gate.ready(0, 10, true));
        gate.scanned(0, 11, 3);
        for f in 1..MIN_SCAN_GAP_OVER {
            gate.notify_freed();
            assert!(!gate.ready(f, 99, true), "card_over scan fired early at frame {f}");
        }
        assert!(gate.ready(MIN_SCAN_GAP_OVER, 99, true));

        // Repeated moved > 0 scans wait >= 96 frames when !card_over, even with frees every frame.
        let mut gate = CompactionGate::default();
        assert!(gate.ready(100, 10, false));
        gate.scanned(100, 11, 2);
        for f in 101..(100 + MIN_SCAN_GAP_NORMAL) {
            gate.notify_freed();
            assert!(!gate.ready(f, 99, false), "normal scan fired early at frame {f}");
        }
        assert!(gate.ready(100 + MIN_SCAN_GAP_NORMAL, 99, false));

        // Long 64-frame empty-scan backoff wakes at last_scan_frame + MIN_SCAN_GAP_OVER when card_over.
        let mut gate = CompactionGate::default();
        let mut f = 0u64;
        assert!(gate.ready(f, 0, true));
        for skip in [1u64, 2, 4, 8, 16, 32, 64] {
            gate.scanned(f, 0, 0);
            f += (1 + skip).max(MIN_SCAN_GAP_OVER);
            assert!(gate.ready(f, 0, true));
        }
        // Now skip_frames == 64 -> next empty scan backs off 65 frames.
        gate.scanned(f, 0, 0);
        assert!(!gate.ready(f + 64, 0, true));
        gate.notify_freed();
        assert!(!gate.ready(f + MIN_SCAN_GAP_OVER - 1, 0, true));
        assert!(gate.ready(f + MIN_SCAN_GAP_OVER, 0, true));
    }

    #[test]
    fn small_bucket_refills_independently_of_full_regular_target() {
        use windows::Win32::Graphics::Direct3D12::D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;

        let non_rtds_flags = 0x1000 | (D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0 as u32);
        let regular_non_rtds = super::SpareSpec {
            size: BLOCK_LOW_VRAM,
            alignment: 64 << 10,
            flags: non_rtds_flags,
        };
        let small_non_rtds = super::SpareSpec {
            size: super::small_block_size_for(BLOCK_LOW_VRAM),
            alignment: 64 << 10,
            flags: non_rtds_flags,
        };
        assert!(super::is_small_bucket(small_non_rtds, BLOCK_LOW_VRAM));
        assert!(!super::is_small_bucket(regular_non_rtds, BLOCK_LOW_VRAM));

        // Even when regular non-RTDS + RTDS consume the entire effective budget (e.g. 6/6 or 12/12),
        // the 8 MiB small bucket still refills up to its bounded cap (4 spares = 32 MiB).
        for (effective, expected_small_cap) in [(12, 4), (6, 4), (5, 2), (4, 2), (3, 1)] {
            let cap = super::bucket_target_for(small_non_rtds, effective, true, BLOCK_LOW_VRAM);
            assert_eq!(cap, expected_small_cap);
            assert!(super::bucket_needs_warm(small_non_rtds, 0, cap, effective, effective, BLOCK_LOW_VRAM));
            assert!(super::bucket_can_store(small_non_rtds, 0, cap, effective, effective, BLOCK_LOW_VRAM));
            assert!(!super::bucket_needs_warm(small_non_rtds, cap, cap, effective, effective, BLOCK_LOW_VRAM));
            assert!(!super::bucket_can_store(small_non_rtds, cap, cap, effective, effective, BLOCK_LOW_VRAM));
            // Regular pools remain strictly capped by `effective`.
            assert!(!super::bucket_needs_warm(regular_non_rtds, 0, effective, effective, effective, BLOCK_LOW_VRAM));
            assert!(!super::bucket_can_store(regular_non_rtds, 0, effective, effective, effective, BLOCK_LOW_VRAM));
        }

        // Under heavy pressure (effective <= 2), small bucket target drops to 0 and refuses refills.
        for effective in [0, 1, 2] {
            let cap = super::bucket_target_for(small_non_rtds, effective, true, BLOCK_LOW_VRAM);
            assert_eq!(cap, 0);
            assert!(!super::bucket_needs_warm(small_non_rtds, 0, cap, 0, effective, BLOCK_LOW_VRAM));
            assert!(!super::bucket_can_store(small_non_rtds, 0, cap, 0, effective, BLOCK_LOW_VRAM));
        }

        // Adaptive byte ceiling accounts for the bounded small-bucket reserve (<= 32 MiB on 32 MiB blocks).
        assert_eq!(super::adaptive_cap_bytes(12, BLOCK_LOW_VRAM), 12 * BLOCK_LOW_VRAM + (32 << 20));
        assert_eq!(super::adaptive_cap_bytes(6, BLOCK_LOW_VRAM), 6 * BLOCK_LOW_VRAM + (32 << 20));
        assert_eq!(super::adaptive_cap_bytes(5, BLOCK_LOW_VRAM), 5 * BLOCK_LOW_VRAM + (16 << 20));
        assert_eq!(super::adaptive_cap_bytes(4, BLOCK_LOW_VRAM), 4 * BLOCK_LOW_VRAM + (16 << 20));
        assert_eq!(super::adaptive_cap_bytes(3, BLOCK_LOW_VRAM), 3 * BLOCK_LOW_VRAM + (8 << 20));
        assert_eq!(super::adaptive_cap_bytes(2, BLOCK_LOW_VRAM), 2 * BLOCK_LOW_VRAM);
    }

    #[test]
    fn keep_empty_env_and_sparse_pool_revision_cache_and_sweep_taken() {
        use std::cell::Cell;
        use super::{SparsePool, parse_keep_empty, sweep_taken};

        assert!(parse_keep_empty(None, None));
        assert!(parse_keep_empty(Some("1"), Some("0")));
        assert!(!parse_keep_empty(Some("0"), Some("1")));
        assert!(!parse_keep_empty(None, Some("0")));
        assert!(!parse_keep_empty(Some("off"), None));
        assert!(parse_keep_empty(None, Some("1")));

        assert_eq!(sweep_taken(100, 40), 60);
        assert_eq!(sweep_taken(40, 100), 0);

        let mut pool = SparsePool::default();
        let scans = Cell::new(0);
        for (revision, most, expected) in [(7, 500, 1), (7, 500, 1), (8, 500, 2), (8, 750, 3)] {
            pool.refresh(revision, most, 32 << 20, |blocks| {
                scans.set(scans.get() + 1);
                blocks.clear();
                blocks.push([revision, 64]);
                true
            });
            assert_eq!(scans.get(), expected);
            assert_eq!(pool.blocks, [[revision, 64]]);
        }
        pool.refresh(9, 750, 32 << 20, |_| false);
        assert!(pool.blocks.is_empty(), "a failed scan must not publish stale ids");
        pool.refresh(9, 750, 32 << 20, |blocks| {
            blocks.push([19, 32]);
            true
        });
        assert_eq!(pool.blocks, [[19, 32]]);
    }

    #[test]
    fn prewarm_rtds_locks_8gb_vs_12gb_caps_bucket_matching_and_kill_switch() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        };
        use super::{
            SpareKind, SpareSpec, adaptive_cap_bytes_for, bucket_can_store_for, bucket_needs_warm_for,
            bucket_target_for_tier, counts_in_group_quota, is_rtds, large_block_size_for,
            parse_prewarm_rtds, small_block_size_for, spare_kind, warm_priority_key_for,
        };

        // Kill-switch parser (`LARP_TEXHEAP_PREWARM_RTDS`, default ON).
        assert!(parse_prewarm_rtds(None));
        assert!(parse_prewarm_rtds(Some("1")));
        assert!(parse_prewarm_rtds(Some("on")));
        assert!(!parse_prewarm_rtds(Some("0")));
        assert!(!parse_prewarm_rtds(Some("off")));
        assert!(!parse_prewarm_rtds(Some("FALSE")));
        assert!(!parse_prewarm_rtds(Some("no")));

        // Exact bucket matching for observed w17-d2-default misses:
        // 8 MiB flags=0x1044, 32 MiB flags=0x1044, 32 MiB flags=0x84 align=4 MiB.
        let b32 = 32u64 << 20;
        let b8 = 8u64 << 20;
        assert_eq!(small_block_size_for(b32), b8);
        assert_eq!(large_block_size_for(b32), 64 << 20);
        assert_eq!(large_block_size_for(b8), 64 << 20);

        let non_rtds_flags = 0x1000 | (D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0 as u32);
        let rtds_flags = D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32;
        assert_eq!(non_rtds_flags, 0x1044);
        assert_eq!(rtds_flags, 0x84);

        let small_8m = SpareSpec { size: b8, alignment: 64 << 10, flags: non_rtds_flags };
        let reg_32m = SpareSpec { size: b32, alignment: 64 << 10, flags: non_rtds_flags };
        let rtds_32m = SpareSpec { size: b32, alignment: 4 << 20, flags: rtds_flags };
        let large_64m = SpareSpec { size: 64 << 20, alignment: 64 << 10, flags: non_rtds_flags };
        let large_rtds_64m = SpareSpec { size: 64 << 20, alignment: 4 << 20, flags: rtds_flags };

        assert!(!is_rtds(small_8m));
        assert!(!is_rtds(reg_32m));
        assert!(is_rtds(rtds_32m));
        assert!(!is_rtds(large_64m));
        assert!(is_rtds(large_rtds_64m));

        assert!(spare_kind(small_8m, b32) == SpareKind::Small);
        assert!(spare_kind(reg_32m, b32) == SpareKind::RegNonRtds);
        assert!(spare_kind(rtds_32m, b32) == SpareKind::RegRtds);
        assert!(spare_kind(large_64m, b32) == SpareKind::Large);
        assert!(spare_kind(large_rtds_64m, b32) == SpareKind::Large);

        // 8 GB VRAM (`low_vram = true`): strictly leaner than legacy at every effective level,
        // with RT/DS capped to 1 spare and 4/2 small 8 MiB spares to absorb driving bursts (BNT-199).
        for (eff, exp_reg, exp_rtds, exp_small, exp_large, exp_cap_mb) in [
            (12usize, 11usize, 1usize, 4usize, 0usize, 416u64), // legacy: 480 MiB (-64 MiB)
            (6, 5, 1, 4, 0, 224),                               // legacy: 352 MiB (-128 MiB)
            (4, 3, 1, 2, 0, 144),                               // legacy: 208 MiB (-64 MiB)
            (3, 2, 1, 0, 0, 96),                                // legacy: 104 MiB (-8 MiB)
            (2, 1, 1, 0, 0, 64),
            (1, 1, 0, 0, 0, 32),
            (0, 0, 0, 0, 0, 0),
        ] {
            assert_eq!(bucket_target_for_tier(reg_32m, eff, true, b32, true, true), exp_reg);
            assert_eq!(bucket_target_for_tier(rtds_32m, eff, true, b32, true, true), exp_rtds);
            assert_eq!(bucket_target_for_tier(small_8m, eff, true, b32, true, true), exp_small);
            assert_eq!(bucket_target_for_tier(large_64m, eff, true, b32, true, true), exp_large);
            assert_eq!(bucket_target_for_tier(large_rtds_64m, eff, true, b32, true, true), exp_large);
            assert_eq!(adaptive_cap_bytes_for(eff, b32, true, true), exp_cap_mb << 20);
        }

        // 12 GB VRAM (`low_vram = false`): full 6-spare 8 MiB burst coverage + unstarved RTDS 32 MiB
        // + large gated off at eff <= 4 (saves 56 MiB at 83-91% VRAM vs legacy 208 MiB).
        for (eff, exp_reg, exp_rtds, exp_small, exp_large, exp_cap_mb) in [
            (12usize, 9usize, 3usize, 6usize, 1usize, 560u64),
            (6, 4, 2, 6, 1, 368),
            (4, 2, 2, 3, 0, 152),
            (3, 2, 1, 1, 0, 104),
            (2, 1, 1, 0, 0, 64),
            (1, 1, 0, 0, 0, 32),
            (0, 0, 0, 0, 0, 0),
        ] {
            assert_eq!(bucket_target_for_tier(reg_32m, eff, true, b32, false, true), exp_reg);
            assert_eq!(bucket_target_for_tier(rtds_32m, eff, true, b32, false, true), exp_rtds);
            assert_eq!(bucket_target_for_tier(small_8m, eff, true, b32, false, true), exp_small);
            assert_eq!(bucket_target_for_tier(large_64m, eff, true, b32, false, true), exp_large);
            assert_eq!(bucket_target_for_tier(large_rtds_64m, eff, true, b32, false, true), exp_large);
            assert_eq!(adaptive_cap_bytes_for(eff, b32, false, true), exp_cap_mb << 20);
        }

        // Large buckets never steal regular slots when `prewarm_rtds = true`, but share quota when off.
        assert!(!counts_in_group_quota(large_64m, b32, true));
        assert!(counts_in_group_quota(large_64m, b32, false));
        assert!(counts_in_group_quota(rtds_32m, b32, true));
        assert!(counts_in_group_quota(reg_32m, b32, true));
        assert!(!counts_in_group_quota(small_8m, b32, true));

        assert!(bucket_needs_warm_for(large_64m, 0, 1, 12, 12, b32, true));
        assert!(bucket_can_store_for(large_64m, 0, 1, 12, 12, b32, true));
        assert!(!bucket_needs_warm_for(large_64m, 0, 1, 12, 12, b32, false));
        assert!(!bucket_can_store_for(large_64m, 0, 1, 12, 12, b32, false));

        // Kill-switch off (`prewarm_rtds = false`) restores legacy 4-small & eff>=4 large caps.
        assert_eq!(bucket_target_for_tier(small_8m, 12, true, b32, false, false), 4);
        assert_eq!(bucket_target_for_tier(small_8m, 12, true, b32, true, false), 4);
        assert_eq!(bucket_target_for_tier(large_64m, 4, true, b32, true, false), 1);
        assert_eq!(adaptive_cap_bytes_for(12, b32, false, false), 12 * b32 + (32 << 20));

        // Warm priority with `prewarm_rtds = true`: 1st spare in every bucket first,
        // then small 8 MiB burst depth & 2nd RTDS 32 MiB before 2nd..9th regular 32 MiB.
        assert!(
            warm_priority_key_for(0, false, b32, b32, true)
                < warm_priority_key_for(0, true, b32, b32, true)
        );
        assert!(
            warm_priority_key_for(0, true, 64 << 20, b32, true)
                < warm_priority_key_for(1, false, b8, b32, true)
        );
        assert!(
            warm_priority_key_for(1, false, b8, b32, true)
                < warm_priority_key_for(1, false, b32, b32, true)
        );
        assert!(
            warm_priority_key_for(1, true, b32, b32, true)
                < warm_priority_key_for(1, false, b32, b32, true)
        );
        assert!(
            warm_priority_key_for(2, false, b32, b32, true)
                < warm_priority_key_for(2, true, b32, b32, true)
        );
        assert!(
            warm_priority_key_for(8, false, b32, b32, true)
                < warm_priority_key_for(1, false, 64 << 20, b32, true)
        );
    }

    #[test]
    fn trim_cooldown_backs_off_exponentially_and_resets_on_hit_or_clean_headroom() {
        use super::{
            TRIM_COOLDOWN_BASE_MS, TRIM_COOLDOWN_MAX_MS, TRIM_RESET_HEADROOM_BYTES,
            TrimCooldownState, needs_refill_hysteresis, pack_trim_cooldown,
            parse_trim_cooldown_enabled, prewarm_headroom_for, trim_cooldown_ms_for_streak,
            unpack_trim_cooldown,
        };
        use crate::cardmem::Figures;

        assert!(parse_trim_cooldown_enabled(None));
        assert!(parse_trim_cooldown_enabled(Some("1")));
        assert!(parse_trim_cooldown_enabled(Some("on")));
        assert!(!parse_trim_cooldown_enabled(Some("0")));
        assert!(!parse_trim_cooldown_enabled(Some("off")));
        assert!(!parse_trim_cooldown_enabled(Some("FALSE")));
        assert!(!parse_trim_cooldown_enabled(Some("no")));

        assert_eq!(trim_cooldown_ms_for_streak(0), 0);
        assert_eq!(trim_cooldown_ms_for_streak(1), TRIM_COOLDOWN_BASE_MS);
        assert_eq!(trim_cooldown_ms_for_streak(2), 10_000);
        assert_eq!(trim_cooldown_ms_for_streak(3), 20_000);
        assert_eq!(trim_cooldown_ms_for_streak(4), TRIM_COOLDOWN_MAX_MS);
        assert_eq!(trim_cooldown_ms_for_streak(9), TRIM_COOLDOWN_MAX_MS);

        let mut st = TrimCooldownState::default();
        assert!(!st.is_cooling_down(1_000));
        // Trim episode #1 at t=1_000 -> streak 1 (5s cooldown).
        st.arm(1_000);
        assert_eq!(st.streak, 1);
        assert!(st.is_cooling_down(1_000));
        assert!(st.is_cooling_down(5_999));
        // Same-burst trim within debounce refreshes timestamp without inflating streak.
        st.arm(1_100);
        assert_eq!(st.streak, 1);
        assert!(st.is_cooling_down(6_099));
        assert!(!st.is_cooling_down(6_100));

        // Trim episode #2 -> streak 2 (10s), #3 -> 3 (20s), #4 -> 4 (30s cap), #5 -> 5 (still 30s).
        st.arm(6_200);
        assert_eq!(st.streak, 2);
        assert!(st.is_cooling_down(16_199));
        assert!(!st.is_cooling_down(16_200));

        st.arm(16_300);
        assert_eq!(st.streak, 3);
        assert!(st.is_cooling_down(36_299));
        assert!(!st.is_cooling_down(36_300));

        st.arm(36_400);
        assert_eq!(st.streak, 4);
        assert!(st.is_cooling_down(66_399));
        assert!(!st.is_cooling_down(66_400));

        st.arm(66_500);
        assert_eq!(st.streak, 5);
        assert!(st.is_cooling_down(96_499));
        assert!(!st.is_cooling_down(96_500));

        // Pack/unpack round-trips timestamp and streak losslessly.
        assert_eq!(unpack_trim_cooldown(pack_trim_cooldown(st)), st);

        // Clean headroom reset must wait until cooldown expires AND used <= target - 256 MiB.
        let budget = 7_162u64 << 20;
        let target = Figures { budget, system: budget, used: 0 }.target();
        let clean = Some(Figures {
            budget,
            system: budget,
            used: target - TRIM_RESET_HEADROOM_BYTES,
        });
        let tight = Some(Figures {
            budget,
            system: budget,
            used: target - TRIM_RESET_HEADROOM_BYTES + 1,
        });
        assert!(!st.try_reset_with_headroom(96_499, clean, TRIM_RESET_HEADROOM_BYTES));
        assert_eq!(st.streak, 5);
        assert!(!st.try_reset_with_headroom(96_500, tight, TRIM_RESET_HEADROOM_BYTES));
        assert_eq!(st.streak, 5);
        // When spare pool cap is 400 MiB (> 256 MiB), reset headroom must cover cap + 64 MiB
        // so refilling the pool cannot immediately exceed `target()` and re-trigger `request_trim()`.
        let cap400_headroom = super::trim_reset_headroom_bytes(400u64 << 20);
        assert_eq!(cap400_headroom, 464u64 << 20);
        assert_eq!(super::trim_reset_headroom_bytes(72u64 << 20), TRIM_RESET_HEADROOM_BYTES);
        assert!(!st.try_reset_with_headroom(96_500, clean, cap400_headroom));
        assert_eq!(st.streak, 5);
        let clean400 = Some(Figures {
            budget,
            system: budget,
            used: target - cap400_headroom,
        });
        assert!(st.try_reset_with_headroom(96_500, clean400, cap400_headroom));
        assert_eq!(st, TrimCooldownState::default());

        // BNT-227: transient boot RAM dip can escalate streak=4 at 28% VRAM usage.
        // Once commit pressure returns to Normal and TRIM_EXCESS == 0, abundant
        // VRAM headroom (<=65% budget) clears cooldown after 1s debounce, while
        // tight VRAM (>65%) or active commit/excess pressure keep cooldown armed.
        let mut stuck = TrimCooldownState::default();
        stuck.arm(1_000);
        stuck.arm(2_000);
        stuck.arm(3_000);
        stuck.arm(4_000);
        assert_eq!(stuck.streak, 4);
        assert!(stuck.is_cooling_down(10_000));
        let abundant = Some(Figures { budget: 7_131u64 << 20, system: 7_131u64 << 20, used: 2_023u64 << 20 });
        let mid_busy = Some(Figures { budget: 7_131u64 << 20, system: 7_131u64 << 20, used: 5_000u64 << 20 });
        // Debounce < 1s stays locked.
        assert!(!stuck.try_reset_with_headroom_ex(4_999, abundant, TRIM_RESET_HEADROOM_BYTES, true, true));
        // Non-Normal commit or pending trim excess stays locked.
        assert!(!stuck.try_reset_with_headroom_ex(5_500, abundant, TRIM_RESET_HEADROOM_BYTES, false, true));
        assert!(!stuck.try_reset_with_headroom_ex(5_500, abundant, TRIM_RESET_HEADROOM_BYTES, true, false));
        // >65% VRAM budget stays locked even with Normal commit.
        assert!(!stuck.try_reset_with_headroom_ex(5_500, mid_busy, TRIM_RESET_HEADROOM_BYTES, true, true));
        assert_eq!(stuck.streak, 4);
        // Abundant headroom + Normal commit + zero excess + >=1s clears immediately.
        assert!(stuck.try_reset_with_headroom_ex(5_000, abundant, TRIM_RESET_HEADROOM_BYTES, true, true));
        assert_eq!(stuck, TrimCooldownState::default());

        // Real `take_spare` hit resets streak and timestamp immediately.
        st.arm(1_000);
        st.arm(2_000);
        assert_eq!(st.streak, 2);
        st.reset_on_hit();
        assert_eq!(st, TrimCooldownState::default());
        assert!(!st.is_cooling_down(2_001));

        // Refill hysteresis requires >= 2 * regular_block on low/ultra-low VRAM or streak > 0.
        let b32 = 32u64 << 20;
        let b8 = 8u64 << 20;
        assert!(!needs_refill_hysteresis(0, false));
        assert!(needs_refill_hysteresis(1, false));
        assert!(needs_refill_hysteresis(0, true));
        assert_eq!(prewarm_headroom_for(0, b32, b32, false, false), 0);
        assert_eq!(prewarm_headroom_for(0, b32, b32, false, true), 2 * b32);
        assert_eq!(prewarm_headroom_for(1, b32, b32, false, true), 2 * b32);
        assert_eq!(prewarm_headroom_for(2, b32, b32, false, true), 2 * b32);
        assert_eq!(prewarm_headroom_for(0, b8, b32, false, false), 0);
        assert_eq!(prewarm_headroom_for(0, b8, b32, false, true), 2 * b32);
        assert_eq!(prewarm_headroom_for(0, b32, b32, true, false), 0);
        assert_eq!(prewarm_headroom_for(0, b32, b32, true, true), 2 * b32);
    }

    #[test]
    fn ultra_demand_refill_breaks_empty_pool_cooldown_deadlock_safely() {
        use super::{
            TrimCooldownState, ULTRA_REFILL_MIN_DELAY_MS, parse_ultra_refill_enabled,
            ultra_demand_refill_ready,
        };

        assert!(parse_ultra_refill_enabled(None));
        assert!(parse_ultra_refill_enabled(Some("1")));
        assert!(parse_ultra_refill_enabled(Some("on")));
        assert!(!parse_ultra_refill_enabled(Some("0")));
        assert!(!parse_ultra_refill_enabled(Some("off")));
        assert!(!parse_ultra_refill_enabled(Some("FALSE")));
        assert!(!parse_ultra_refill_enabled(Some("no")));

        let mut cd = TrimCooldownState::default();
        cd.arm(1_000);
        // Too soon after trim (< 500 ms): must stay blocked to avoid trim/warm thrash.
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 1, 2, 0, false, cd, 1_000 + ULTRA_REFILL_MIN_DELAY_MS - 1, false, false));
        // At >= 500 ms during active cooldown with live miss demand and clean pressure: allow ONE refill.
        assert!(ultra_demand_refill_ready(true, true, false, true, 0, 1, 2, 0, false, cd, 1_000 + ULTRA_REFILL_MIN_DELAY_MS, false, false));
        // Kill-switch, non-ultra/non-low GPU, no demand miss, already planned, cap=0, effective=0 (non-small-floor),
        // pending trim excess, critical commit pressure, or expired cooldown all return false.
        assert!(!ultra_demand_refill_ready(false, true, false, true, 0, 1, 2, 0, false, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, false, false, true, 0, 1, 2, 0, false, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, false, false, true, 0, 1, 2, 0, false, cd, 1_500, true, false));
        assert!(!ultra_demand_refill_ready(true, false, false, true, 0, 1, 2, 0, false, cd, 1_500, false, true));
        assert!(!ultra_demand_refill_ready(true, false, true, true, 0, 1, 2, 0, false, cd, 1_500, false, false));
        assert!(ultra_demand_refill_ready(true, false, true, true, 0, 1, 2, 0, false, cd, 1_500, true, false));
        // Regular non-RT/DS on `low_vram` may refill 1 spare at `effective > 0`, but stays blocked at `effective == 0`
        // and when delay/planned/trim_excess/commit guards trip.
        assert!(ultra_demand_refill_ready(true, false, true, true, 0, 1, 2, 0, false, cd, 1_500, false, true));
        assert!(!ultra_demand_refill_ready(true, false, true, true, 0, 1, 2, 0, false, cd, 1_000 + ULTRA_REFILL_MIN_DELAY_MS - 1, false, true));
        assert!(!ultra_demand_refill_ready(true, false, true, true, 0, 1, 0, 0, false, cd, 1_500, false, true));
        assert!(!ultra_demand_refill_ready(true, false, true, true, 1, 1, 2, 0, false, cd, 1_500, false, true));
        assert!(!ultra_demand_refill_ready(true, false, true, true, 0, 1, 2, 1, false, cd, 1_500, false, true));
        assert!(!ultra_demand_refill_ready(true, false, true, true, 0, 1, 2, 0, true, cd, 1_500, false, true));
        assert!(!ultra_demand_refill_ready(true, true, false, false, 0, 1, 2, 0, false, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 1, 1, 2, 0, false, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 0, 2, 0, false, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 1, 0, 0, false, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 1, 2, 1, false, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 1, 2, 0, true, cd, 1_500, false, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 1, 2, 0, false, cd, 6_000, false, false));
        // Small-floor bucket (`small_floor=1`, `cap=1`) must remain refill-eligible at `effective=0` (`>=80%` VRAM)
        // when pressure/trim/commit guards are clean, while still honoring trim_excess/commit_critical/cap=0.
        assert!(ultra_demand_refill_ready(true, true, false, true, 0, 1, 0, 0, false, cd, 1_500, true, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 0, 0, 0, false, cd, 1_500, true, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 1, 0, 1, false, cd, 1_500, true, false));
        assert!(!ultra_demand_refill_ready(true, true, false, true, 0, 1, 0, 0, true, cd, 1_500, true, false));

        // Live Wave 8.1-A `texheap_spare_miss` fix: calm idle reap/adaptive taper never arms cooldown;
        // `>= 10 GiB` reg_non_rtds miss refill breaks cooldown once delay elapsed and may_grow=true.
        assert!(!super::should_arm_cooldown_on_sweep(false, false, false, false));
        assert!(super::should_arm_cooldown_on_sweep(true, false, false, false));
        assert!(super::should_arm_cooldown_on_sweep(false, true, false, false));
        assert!(super::should_arm_cooldown_on_sweep(false, false, true, false));
        assert!(super::should_arm_cooldown_on_sweep(false, false, false, true));
        assert!(super::reg_non_rtds_miss_refill_ready(true, true, true, true, 0, 1, 2, 0, false, cd, 1_500));
        assert!(!super::reg_non_rtds_miss_refill_ready(true, false, true, true, 0, 1, 2, 0, false, cd, 1_500));
        assert!(!super::reg_non_rtds_miss_refill_ready(true, true, false, true, 0, 1, 2, 0, false, cd, 1_500));
        assert!(!super::reg_non_rtds_miss_refill_ready(true, true, true, true, 0, 1, 2, 0, false, cd, 1_499));
        assert!(!super::reg_non_rtds_miss_refill_ready(true, true, true, true, 0, 1, 2, 1, false, cd, 1_500));
        assert!(!super::reg_non_rtds_miss_refill_ready(true, true, true, true, 0, 1, 2, 0, true, cd, 1_500));
    }

    #[test]
    fn ultra_low_vram_caps_spares_blocks_10_spare_burst_and_preserves_12gb() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        };
        use crate::commit_pressure::CommitPressure;
        use super::{
            SpareSpec, adaptive_cap_bytes_for_tier, adaptive_spare_target_for_tier,
            apply_effective_spare_guards_for_tier, bucket_target_for_vram,
            is_ultra_low_vram_budget,
        };

        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        assert!(!is_ultra_low_vram_budget(0));
        assert!(is_ultra_low_vram_budget(2_564 * MIB)); // GTX 970M 3 GB
        assert!(is_ultra_low_vram_budget(4_608 * MIB)); // exact 4.5 GiB boundary
        assert!(!is_ultra_low_vram_budget(4_609 * MIB));
        assert!(!is_ultra_low_vram_budget(7_162 * MIB)); // GTX 1080 8 GB
        assert!(!is_ultra_low_vram_budget(11_264 * MIB)); // RTX 3080 Ti 12 GB

        // Ultra-low-VRAM spare target curve: 2 (<65%), 1 (65-79%), 0 (>=80%).
        assert_eq!(adaptive_spare_target_for_tier(None, None, Some(8 * GIB), false, true), 2);
        assert_eq!(adaptive_spare_target_for_tier(None, Some(40), Some(8 * GIB), false, true), 2);
        assert_eq!(adaptive_spare_target_for_tier(None, Some(64), Some(8 * GIB), false, true), 2);
        assert_eq!(adaptive_spare_target_for_tier(None, Some(65), Some(8 * GIB), false, true), 1);
        assert_eq!(adaptive_spare_target_for_tier(None, Some(79), Some(8 * GIB), false, true), 1);
        assert_eq!(adaptive_spare_target_for_tier(None, Some(80), Some(8 * GIB), false, true), 0);
        assert_eq!(adaptive_spare_target_for_tier(None, Some(95), Some(8 * GIB), false, true), 0);

        let b32 = 32 * MIB;
        let b8 = 8 * MIB;
        let non_rtds_flags = 0x1000 | (D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES.0 as u32);
        let rtds_flags = D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32;
        let reg_32m = SpareSpec { size: b32, alignment: 64 << 10, flags: non_rtds_flags };
        let rtds_32m = SpareSpec { size: b32, alignment: 4 << 20, flags: rtds_flags };
        let small_8m = SpareSpec { size: b8, alignment: 64 << 10, flags: non_rtds_flags };
        let large_64m = SpareSpec { size: 64 * MIB, alignment: 64 << 10, flags: non_rtds_flags };

        // <65% (eff=2): 1 reg + 1 RTDS + 1 small + 0 large = 72 MiB.
        assert_eq!(bucket_target_for_vram(reg_32m, 2, true, b32, true, true, true), 1);
        assert_eq!(bucket_target_for_vram(rtds_32m, 2, true, b32, true, true, true), 1);
        assert_eq!(bucket_target_for_vram(small_8m, 2, true, b32, true, true, true), 1);
        assert_eq!(bucket_target_for_vram(large_64m, 2, true, b32, true, true, true), 0);
        assert_eq!(adaptive_cap_bytes_for_tier(2, b32, true, true, true), 72 * MIB);
        // 65-79% (eff=1): 1 reg + 0 RTDS + 0 small + 0 large = 32 MiB.
        assert_eq!(bucket_target_for_vram(reg_32m, 1, true, b32, true, true, true), 1);
        assert_eq!(bucket_target_for_vram(rtds_32m, 1, true, b32, true, true, true), 0);
        assert_eq!(bucket_target_for_vram(small_8m, 1, true, b32, true, true, true), 0);
        assert_eq!(adaptive_cap_bytes_for_tier(1, b32, true, true, true), 32 * MIB);
        // >=80% (eff=0): 0 across all buckets = 0 MiB.
        assert_eq!(adaptive_cap_bytes_for_tier(0, b32, true, true, true), 0);

        // `world_frames < 30` MUST NOT blast 10 spares when `vram_headroom_2g == false` or `ultra_low_vram`.
        assert_eq!(
            apply_effective_spare_guards_for_tier(
                None, 2, Some(50), Some(8 * GIB), false, true, false, true, false, false, false, 5, CommitPressure::Normal,
            ),
            2
        );
        assert_eq!(
            apply_effective_spare_guards_for_tier(
                None, 2, Some(50), Some(8 * GIB), false, true, true, false, false, false, false, 5, CommitPressure::Normal,
            ),
            2
        );
        assert_eq!(
            apply_effective_spare_guards_for_tier(
                None, 6, Some(70), Some(8 * GIB), false, false, false, true, false, false, false, 5, CommitPressure::Normal,
            ),
            6
        );
        // 12 GB+ high-headroom GPU keeps full world-entry 10-spare runway and 560 MiB cap at <65%.
        assert_eq!(
            apply_effective_spare_guards_for_tier(
                None, 8, Some(45), Some(8 * GIB), false, false, true, true, true, false, false, 5, CommitPressure::Normal,
            ),
            10
        );
        assert_eq!(adaptive_cap_bytes_for_tier(12, b32, false, false, true), 560 * MIB);
    }

    #[test]
    fn ultra_low_vram_blocks_and_compaction_thresholds_scale_cleanly() {
        use super::{
            block_sizes_for_budget, compaction_wanted_for, parse_ultra_low_blocks_enabled,
            take_pooled_freed, wake_compaction,
        };

        const MIB: u64 = 1024 * 1024;
        const PX_540P: u64 = 960 * 540;
        const PX_720P: u64 = 1280 * 720;
        const PX_1080P: u64 = 1920 * 1080;
        const PX_1440P: u64 = 2560 * 1440;
        const PX_4K: u64 = 3840 * 2160;

        // Burn-in kill-switch (`LARP_TEXHEAP_ULTRA_LOW_BLOCKS`, default ON).
        assert!(parse_ultra_low_blocks_enabled(None));
        assert!(parse_ultra_low_blocks_enabled(Some("1")));
        assert!(parse_ultra_low_blocks_enabled(Some("on")));
        assert!(!parse_ultra_low_blocks_enabled(Some("0")));
        assert!(!parse_ultra_low_blocks_enabled(Some("off")));
        assert!(!parse_ultra_low_blocks_enabled(Some("FALSE")));
        assert!(!parse_ultra_low_blocks_enabled(Some("no")));

        // LARP_TEXHEAP_4MB defaults OFF (8/4/16 MiB default; 1-release opt-in 1|on|true|yes restores 4 MiB); LARP_COMPACT_DRAIN_BLOCKS defaults ON.
        assert!(!super::parse_ultra_low_4mb_enabled(None));
        assert!(super::parse_ultra_low_4mb_enabled(Some("1")));
        assert!(super::parse_ultra_low_4mb_enabled(Some("on")));
        assert!(super::parse_ultra_low_4mb_enabled(Some("TRUE")));
        assert!(super::parse_ultra_low_4mb_enabled(Some("yes")));
        assert!(!super::parse_ultra_low_4mb_enabled(Some("0")));
        assert!(!super::parse_ultra_low_4mb_enabled(Some("off")));
        assert!(!super::parse_ultra_low_4mb_enabled(Some("FALSE")));
        assert!(!super::parse_ultra_low_4mb_enabled(Some("no")));
        assert!(super::parse_compact_drain_blocks_enabled(None));
        assert!(!super::parse_compact_drain_blocks_enabled(Some("0")));
        assert_eq!(super::parse_ultra_large_mb(None), 16);
        assert_eq!(super::parse_ultra_large_mb(Some("32")), 32);
        assert_eq!(super::parse_ultra_large_mb(Some("8")), 16);
        assert_eq!(super::parse_ultra_large_mb(Some("128")), 64);

        // ultra_low_vram with LARP_TEXHEAP_4MB=1 opt-in: (4 MiB, 4 MiB, 16 MiB, true).
        assert_eq!(
            super::block_sizes_for_budget_ex(Some(2_494 * MIB), true, PX_720P, None, true, true),
            (4 * MIB, 4 * MIB, 16 * MIB, true)
        );
        // 8 GB at 4K stays (8, 4, 64, false) even when ultra_low_4mb_on=true.
        assert_eq!(
            super::block_sizes_for_budget_ex(Some(7_162 * MIB), true, PX_4K, None, true, true),
            (8 * MIB, 4 * MIB, 64 * MIB, false)
        );
        // Explicit LARP_TEXHEAP_BLOCK_MB=4 allowed on ultra_low_vram.
        assert_eq!(
            super::block_sizes_for_budget_ex(Some(2_494 * MIB), true, PX_720P, Some(4), true, false),
            (4 * MIB, 4 * MIB, 16 * MIB, true)
        );
        // ultra_low_vram default (LARP_TEXHEAP_4MB unset / 0, <= 4,608 MiB): (8 MiB, 4 MiB, 16 MiB) + MinBlockCount = 0 flag.
        assert_eq!(
            block_sizes_for_budget(Some(2_488 * MIB), true, PX_540P, None, true),
            (8 * MIB, 4 * MIB, 16 * MIB, true)
        );
        assert_eq!(
            block_sizes_for_budget(Some(4_608 * MIB), true, PX_720P, None, true),
            (8 * MIB, 4 * MIB, 16 * MIB, true)
        );
        // LARP_TEXHEAP_ULTRA_LARGE_MB=32 restores the prior 32 MiB large-pool floor.
        assert_eq!(
            super::block_sizes_for_budget_full(Some(2_488 * MIB), true, PX_720P, None, true, false, 32),
            (8 * MIB, 4 * MIB, 32 * MIB, true)
        );
        // Kill-switch off restores legacy (32 MiB, 8 MiB, 64 MiB) + MinBlockCount = 1.
        assert_eq!(
            block_sizes_for_budget(Some(2_488 * MIB), true, PX_540P, None, false),
            (32 * MIB, 8 * MIB, 64 * MIB, false)
        );
        // Explicit LARP_TEXHEAP_BLOCK_MB=32 still honors block override and max(2*block, 32 MiB).
        assert_eq!(
            block_sizes_for_budget(Some(2_488 * MIB), true, PX_540P, Some(32), true),
            (32 * MIB, 8 * MIB, 64 * MIB, true)
        );
        // Normal low_vram (8 GB) and > 4,608 MiB stay strictly unchanged: (32, 8, 64, false).
        assert_eq!(
            block_sizes_for_budget(Some(4_609 * MIB), true, PX_1080P, None, true),
            (32 * MIB, 8 * MIB, 64 * MIB, false)
        );
        assert_eq!(
            block_sizes_for_budget(Some(7_162 * MIB), true, PX_1080P, None, true),
            (32 * MIB, 8 * MIB, 64 * MIB, false)
        );
        // 8 GB at 1440p and 4K uses 8 MiB regular / 4 MiB small / 64 MiB large / MinBlockCount = 1.
        assert_eq!(
            block_sizes_for_budget(Some(7_162 * MIB), true, PX_1440P, None, true),
            (8 * MIB, 4 * MIB, 64 * MIB, false)
        );
        assert_eq!(
            block_sizes_for_budget(Some(7_162 * MIB), true, PX_4K, None, true),
            (8 * MIB, 4 * MIB, 64 * MIB, false)
        );
        // Unset resolution (`pixels == 0`, e.g. Series X default 3840x2160) and ultrawides
        // (`5120x2160`, `7680x1440`) on < 9 GiB GPUs must also use 8/4/64 MiB blocks.
        assert_eq!(
            block_sizes_for_budget(Some(7_162 * MIB), true, 0, None, true),
            (8 * MIB, 4 * MIB, 64 * MIB, false)
        );
        assert_eq!(
            block_sizes_for_budget(Some(7_162 * MIB), true, 5120 * 2160, None, true),
            (8 * MIB, 4 * MIB, 64 * MIB, false)
        );
        assert_eq!(
            block_sizes_for_budget(Some(7_162 * MIB), true, 7680 * 1440, None, true),
            (8 * MIB, 4 * MIB, 64 * MIB, false)
        );
        // 16 GB+ stays (64 MiB, 16 MiB, 128 MiB, false).
        assert_eq!(
            block_sizes_for_budget(Some(16_384 * MIB), false, PX_1080P, None, true),
            (64 * MIB, 16 * MIB, 128 * MIB, false)
        );

        // Compaction threshold: max(64 MiB, 3 * block) on ultra_low_vram vs max(192 MiB, 3 * block).
        assert!(!compaction_wanted_for(64 * MIB - 1, 0, 8 * MIB, false, true));
        assert!(compaction_wanted_for(64 * MIB, 0, 8 * MIB, false, true));
        assert!(!compaction_wanted_for(96 * MIB - 1, 0, 32 * MIB, true, true));
        assert!(compaction_wanted_for(96 * MIB, 0, 32 * MIB, false, true));
        assert!(!compaction_wanted_for(192 * MIB - 1, 0, 8 * MIB, true, false));
        assert!(compaction_wanted_for(192 * MIB, 0, 8 * MIB, false, false));
        assert!(!compaction_wanted_for(192 * MIB - 1, 0, 32 * MIB, true, false));
        assert!(compaction_wanted_for(192 * MIB, 0, 32 * MIB, false, false));
        assert!(!compaction_wanted_for(384 * MIB - 1, 0, 128 * MIB, true, true));
        assert!(compaction_wanted_for(384 * MIB, 0, 128 * MIB, false, true));

        // wake_compaction signals POOLED_FREED consumed by take_pooled_freed.
        let _ = take_pooled_freed();
        wake_compaction();
        assert!(take_pooled_freed());
        assert!(!take_pooled_freed());

        // ultra_low_vram compaction gate uses 8-frame over-budget cooldown (vs 32 normal).
        let mut gate = super::CompactionGate::default();
        gate.set_ultra_low_vram(true);
        assert!(gate.ready(10, 1, true));
        gate.scanned(10, 2, 1);
        assert!(!gate.ready(17, 2, true));
        assert!(gate.ready(18, 2, true));
    }

    #[test]
    fn refusal_backoff_escalates_and_resets_on_progress_free_heap_or_oom() {
        use super::{
            COMPACT_PROGRESS_RESET_BYTES, CompactionGate, MIN_SCAN_GAP_OVER_ULTRA_LOW,
            REFUSAL_BACKOFF_BASE, REFUSAL_BACKOFF_MAX, notify_pooled_release_bytes,
            parse_refuse_backoff_enabled, refusal_backoff_frames, take_significant_pooled_freed,
        };

        assert!(parse_refuse_backoff_enabled(None));
        assert!(parse_refuse_backoff_enabled(Some("1")));
        assert!(parse_refuse_backoff_enabled(Some("on")));
        assert!(!parse_refuse_backoff_enabled(Some("0")));
        assert!(!parse_refuse_backoff_enabled(Some("off")));
        assert!(!parse_refuse_backoff_enabled(Some("FALSE")));
        assert!(!parse_refuse_backoff_enabled(Some("no")));

        assert_eq!(refusal_backoff_frames(0), 0);
        assert_eq!(refusal_backoff_frames(1), REFUSAL_BACKOFF_BASE);
        assert_eq!(refusal_backoff_frames(2), 64);
        assert_eq!(refusal_backoff_frames(3), 128);
        assert_eq!(refusal_backoff_frames(4), 256);
        assert_eq!(refusal_backoff_frames(5), REFUSAL_BACKOFF_MAX);
        assert_eq!(refusal_backoff_frames(9), REFUSAL_BACKOFF_MAX);

        let mut gate = CompactionGate::default();
        gate.set_ultra_low_vram(true);
        let mut frame = 100u64;
        for (i, expected_wait) in [32u64, 64, 128, 256, 512, 512].into_iter().enumerate() {
            assert!(gate.ready(frame, 10, true));
            gate.scanned_with_refusals(frame, 10, 0, 0, 8, true);
            assert_eq!(gate.refusal_streak(), (i + 1) as u32);
            // Tiny single-texture release must not cancel refusal backoff.
            gate.notify_freed();
            assert!(!gate.ready(frame + expected_wait - 1, 10, true));
            // Oscillating card_over (false -> true) must not bypass active refusal backoff.
            assert!(!gate.ready(frame + expected_wait - 1, 10, false));
            assert!(!gate.ready(frame + expected_wait - 1, 10, true));
            frame += expected_wait;
        }
        // Low-yield pass (1 tiny 64 KiB move + 8 refusals) keeps escalating.
        assert!(gate.ready(frame, 10, true));
        gate.scanned_with_refusals(frame, 11, 1, 64 << 10, 8, true);
        assert_eq!(gate.refusal_streak(), 7);
        assert!(!gate.ready(frame + REFUSAL_BACKOFF_MAX - 1, 11, true));
        frame += REFUSAL_BACKOFF_MAX;

        // Reclaiming >= 1 MiB resets refusal streak immediately.
        assert!(gate.ready(frame, 11, true));
        gate.scanned_with_refusals(frame, 12, 4, COMPACT_PROGRESS_RESET_BYTES, 8, true);
        assert_eq!(gate.refusal_streak(), 0);
        assert!(gate.ready(frame + MIN_SCAN_GAP_OVER_ULTRA_LOW, 12, true));

        // Clean move (refused == 0) resets refusal streak immediately.
        gate.scanned_with_refusals(frame, 12, 0, 0, 8, true);
        assert_eq!(gate.refusal_streak(), 1);
        gate.scanned_with_refusals(frame + 32, 13, 1, 4096, 0, true);
        assert_eq!(gate.refusal_streak(), 0);

        // Significant free (evicted >= block) resets refusal streak and enforces min_gap floor.
        let f2 = frame + 100;
        gate.scanned_with_refusals(f2, 13, 0, 0, 8, true);
        gate.scanned_with_refusals(f2 + 32, 13, 0, 0, 8, true);
        assert_eq!(gate.refusal_streak(), 2);
        gate.notify_significant_free();
        assert_eq!(gate.refusal_streak(), 0);
        assert!(gate.ready(f2 + 32 + MIN_SCAN_GAP_OVER_ULTRA_LOW, 13, true));

        // Freeing a heap (block count strictly dropped) resets refusal streak.
        assert!(!gate.note_block_count(10));
        assert!(!gate.note_block_count(10));
        assert!(gate.note_block_count(9));
        gate.scanned_with_refusals(f2 + 200, 13, 0, 0, 8, true);
        assert_eq!(gate.refusal_streak(), 1);
        gate.notify_heap_freed();
        assert_eq!(gate.refusal_streak(), 0);

        // OOM resets refusal streak and retry_at to 0 immediately.
        gate.scanned_with_refusals(f2 + 300, 13, 0, 0, 8, true);
        assert_eq!(gate.refusal_streak(), 1);
        gate.notify_oom();
        assert_eq!(gate.refusal_streak(), 0);
        assert!(gate.ready(f2 + 301, 13, true));

        // Kill-switch off (`backoff_enabled = false`) keeps legacy empty-scan backoff (no refusal streak).
        let mut off_gate = CompactionGate::default();
        off_gate.set_ultra_low_vram(true);
        off_gate.scanned_with_refusals(10, 1, 0, 0, 8, false);
        assert_eq!(off_gate.refusal_streak(), 0);
        assert!(off_gate.ready(10 + MIN_SCAN_GAP_OVER_ULTRA_LOW, 1, true));

        // POOLED_FREED_BYTES threshold ignores tiny churn and triggers once >= threshold.
        super::POOLED_FREED_BYTES.store(0, std::sync::atomic::Ordering::Release);
        notify_pooled_release_bytes(64 << 10);
        assert!(!take_significant_pooled_freed(8 << 20));
        notify_pooled_release_bytes(8 << 20);
        assert!(take_significant_pooled_freed(8 << 20));
        assert!(!take_significant_pooled_freed(8 << 20));
    }

    #[test]
    fn compaction_gate_resets_backoff_on_budget_recovery() {
        use super::{CompactionGate, ULTRA_LOW_VRAM_MAX};

        const MIB: u64 = 1 << 20;
        let mut gate = CompactionGate::default();
        assert!(!gate.notify_budget_recovered(0));
        assert!(!gate.notify_budget_recovered(3_700 * MIB));
        gate.scanned_with_refusals(100, 1, 0, 0, 8, true);
        assert_eq!(gate.refusal_streak(), 1);
        assert!(!gate.ready(110, 1, true));

        // Sub-25% bump inside ultra-low keeps refusal backoff active and preserves trough.
        assert!(!gate.notify_budget_recovered(4_200 * MIB));
        assert_eq!(gate.refusal_streak(), 1);
        assert!(!gate.ready(110, 1, true));

        // Crossing +25% from trough (3,700 -> 4,625 MiB) resets backoff immediately.
        assert!(gate.notify_budget_recovered(4_650 * MIB));
        assert_eq!(gate.refusal_streak(), 0);
        assert!(gate.ready(110, 1, true));

        // Crossing from <= ULTRA_LOW_VRAM_MAX to > ULTRA_LOW_VRAM_MAX resets even below +25%.
        let mut cross = CompactionGate::default();
        assert!(!cross.notify_budget_recovered(ULTRA_LOW_VRAM_MAX));
        cross.scanned_with_refusals(50, 1, 0, 0, 4, true);
        assert_eq!(cross.refusal_streak(), 1);
        assert!(cross.notify_budget_recovered(ULTRA_LOW_VRAM_MAX + MIB));
        assert_eq!(cross.refusal_streak(), 0);
        assert!(cross.ready(51, 1, true));

        // Subsequent rise establishes higher baseline, then dip tracks new trough and resets at +25%.
        assert!(cross.notify_budget_recovered(7_000 * MIB));
        assert!(!cross.notify_budget_recovered(5_000 * MIB));
        cross.scanned_with_refusals(80, 1, 0, 0, 4, true);
        assert!(!cross.notify_budget_recovered(6_000 * MIB));
        assert_eq!(cross.refusal_streak(), 1);
        assert!(cross.notify_budget_recovered(6_250 * MIB));
        assert_eq!(cross.refusal_streak(), 0);
        assert!(cross.ready(81, 1, true));
    }

    #[test]
    fn small_spare_floor_protects_low_vram_and_drops_on_oom() {
        use super::{
            adaptive_cap_bytes_with_floor, can_drop_from_bucket, parse_small_floor_enabled,
            pick_trim_victim_index, small_bucket_target_with_floor, small_spare_floor,
        };

        const MIB: u64 = 1024 * 1024;
        assert!(parse_small_floor_enabled(None));
        assert!(parse_small_floor_enabled(Some("1")));
        assert!(parse_small_floor_enabled(Some("on")));
        assert!(!parse_small_floor_enabled(Some("0")));
        assert!(!parse_small_floor_enabled(Some("off")));
        assert!(!parse_small_floor_enabled(Some("FALSE")));
        assert!(!parse_small_floor_enabled(Some("no")));

        // ultra_low_vram (3 GB) and low_vram (8 GB) keep 1 small spare below budget;
        // ultra_low_vram drops to 0 when over_budget (BNT-144), while 8 GB keeps 1.
        assert_eq!(small_spare_floor(false, true, false, false, false, true, true, false), 1);
        assert_eq!(small_spare_floor(true, false, false, false, false, true, true, false), 1);
        assert_eq!(small_spare_floor(true, true, false, false, false, true, true, false), 1);
        assert_eq!(small_spare_floor(true, true, true, false, false, true, true, false), 0);
        assert_eq!(small_spare_floor(false, true, true, false, false, true, true, false), 0);
        assert_eq!(small_spare_floor(true, false, true, false, false, true, true, false), 1);
        // 12 GB+ stays unchanged (0 floor).
        assert_eq!(small_spare_floor(false, false, false, false, false, true, true, false), 0);
        // Drops to 0 on CommitPressure::Critical, OOM/device_lost, kill-switch off, spares=0, or UMA low RAM.
        assert_eq!(small_spare_floor(true, true, false, true, false, true, true, false), 0);
        assert_eq!(small_spare_floor(true, true, false, false, true, true, true, false), 0);
        assert_eq!(small_spare_floor(true, true, false, false, false, false, true, false), 0);
        assert_eq!(small_spare_floor(true, true, false, false, false, true, false, false), 0);
        assert_eq!(small_spare_floor(true, true, false, false, false, true, true, true), 0);

        // On ultra_low_vram (8/4 MiB blocks), effective=0/1 retains exactly 1x 4 MiB small spare.
        assert_eq!(small_bucket_target_with_floor(0, true, true, true, 1), 1);
        assert_eq!(small_bucket_target_with_floor(1, true, true, true, 1), 1);
        assert_eq!(small_bucket_target_with_floor(2, true, true, true, 1), 1);
        assert_eq!(adaptive_cap_bytes_with_floor(0, 8 * MIB, true, true, true, 1), 4 * MIB);
        assert_eq!(adaptive_cap_bytes_with_floor(1, 8 * MIB, true, true, true, 1), 12 * MIB);
        // On low_vram 8 GB (32/8 MiB blocks), effective=0..=3 retains 1x 8 MiB small spare;
        // effective>=4 holds 2 and effective>=6 holds 4 to absorb driving bursts (BNT-199).
        assert_eq!(small_bucket_target_with_floor(0, true, false, true, 1), 1);
        assert_eq!(small_bucket_target_with_floor(3, true, false, true, 1), 1);
        assert_eq!(small_bucket_target_with_floor(4, true, false, true, 1), 2);
        assert_eq!(small_bucket_target_with_floor(6, true, false, true, 1), 4);
        assert_eq!(adaptive_cap_bytes_with_floor(0, 32 * MIB, true, false, true, 1), 8 * MIB);
        // True OOM (floor=0) returns 0 MiB.
        assert_eq!(adaptive_cap_bytes_with_floor(0, 8 * MIB, true, true, true, 0), 0);
        assert_eq!(adaptive_cap_bytes_with_floor(0, 32 * MIB, true, false, true, 0), 0);

        // Trim victim selection drops RT/DS and regular before small, and protects last small spare when floor=1.
        assert!(can_drop_from_bucket(false, 1, 1));
        assert!(!can_drop_from_bucket(true, 1, 1));
        assert!(can_drop_from_bucket(true, 2, 1));
        assert!(can_drop_from_bucket(true, 1, 0));

        // `[reg_non_rtds(1), small(1)]`: picks reg (0) over small (1).
        assert_eq!(pick_trim_victim_index(&[(1, false, false), (1, false, true)], 1), Some(0));
        // `[rtds(1), reg_non_rtds(1), small(1)]`: picks rtds (0) first.
        assert_eq!(
            pick_trim_victim_index(&[(1, true, false), (1, false, false), (1, false, true)], 1),
            Some(0)
        );
        // `[small(1)]`: protected under normal/over-budget (floor=1), dropped on OOM (floor=0).
        assert_eq!(pick_trim_victim_index(&[(1, false, true)], 1), None);
        assert_eq!(pick_trim_victim_index(&[(1, false, true)], 0), Some(0));
        // `[small(2)]`: drops down to 1 under floor=1.
        assert_eq!(pick_trim_victim_index(&[(2, false, true)], 1), Some(0));
    }

    #[test]
    fn reclaimable_bytes_and_floor_log_throttle_invariants() {
        use super::{reclaimable_bytes_for_bucket, should_log_spare_floor_kept_info};

        const MIB: u64 = 1024 * 1024;
        // Single kept 4 MiB small spare under floor=1 contributes 0 reclaimable bytes.
        assert_eq!(reclaimable_bytes_for_bucket(4 * MIB, 1, true, 1), 0);
        // Second 4 MiB small spare is reclaimable; last one remains protected.
        assert_eq!(reclaimable_bytes_for_bucket(4 * MIB, 2, true, 1), 4 * MIB);
        // Non-small 8 MiB regular spare is always reclaimable even when floor=1.
        assert_eq!(reclaimable_bytes_for_bucket(8 * MIB, 1, false, 1), 8 * MIB);
        // True OOM (floor=0) makes the single 4 MiB small spare reclaimable.
        assert_eq!(reclaimable_bytes_for_bucket(4 * MIB, 1, true, 0), 4 * MIB);
        // Empty bucket stays 0.
        assert_eq!(reclaimable_bytes_for_bucket(4 * MIB, 0, true, 1), 0);
        assert_eq!(reclaimable_bytes_for_bucket(8 * MIB, 0, false, 1), 0);

        // Log throttle: INFO only on #1 and every multiple of 1024 (3 lines at 2880 vs 91 at % 32).
        assert!(should_log_spare_floor_kept_info(1));
        assert!(!should_log_spare_floor_kept_info(2));
        assert!(!should_log_spare_floor_kept_info(32));
        assert!(!should_log_spare_floor_kept_info(512));
        assert!(should_log_spare_floor_kept_info(1024));
        assert!(should_log_spare_floor_kept_info(2048));
        assert!(!should_log_spare_floor_kept_info(2880));
        let info_count = (1..=2880).filter(|&k| should_log_spare_floor_kept_info(k)).count();
        assert_eq!(info_count, 3);
    }

    #[test]
    fn reg_recycle_floor_scales_8gb_bursts_and_caps_idle() {
        use super::{bucket_floor_for, reg_recycle_floor, reg_recycle_idle_floor, SpareSpec};

        const MIB: u64 = 1024 * 1024;
        // 8 GB low_vram retains up to 16 x 8 MiB (128 MiB) during bursts, shedding to 4 when idle;
        // <= 4.5 GiB ultra_low_vram keeps 4 x <= 8 MiB (32 MiB) below budget and drops to 0 when
        // over_budget (BNT-144).
        assert_eq!(reg_recycle_floor(true, false, false, 8 * MIB, false, false, true, false), 16);
        assert_eq!(reg_recycle_floor(true, false, true, 8 * MIB, false, false, true, false), 16);
        assert_eq!(reg_recycle_floor(true, true, false, 8 * MIB, false, false, true, false), 4);
        assert_eq!(reg_recycle_floor(false, true, false, 8 * MIB, false, false, true, false), 4);
        assert_eq!(reg_recycle_floor(true, true, true, 8 * MIB, false, false, true, false), 0);
        assert_eq!(reg_recycle_floor(false, true, true, 8 * MIB, false, false, true, false), 0);
        assert_eq!(reg_recycle_idle_floor(16), 4);
        assert_eq!(reg_recycle_idle_floor(4), 4);
        assert_eq!(reg_recycle_idle_floor(0), 0);
        // > 8 MiB blocks (12 GB 32 MiB, >= 13 GB 64 MiB) keep 0.
        assert_eq!(reg_recycle_floor(true, false, false, 32 * MIB, false, false, true, false), 0);
        assert_eq!(reg_recycle_floor(false, false, false, 8 * MIB, false, false, true, false), 0);
        // Disabled on CommitPressure::Critical, device lost/OOM, spares off, or UMA low RAM.
        assert_eq!(reg_recycle_floor(true, false, false, 8 * MIB, true, false, true, false), 0);
        assert_eq!(reg_recycle_floor(true, false, false, 8 * MIB, false, true, true, false), 0);
        assert_eq!(reg_recycle_floor(true, false, false, 8 * MIB, false, false, false, false), 0);
        assert_eq!(reg_recycle_floor(true, false, false, 8 * MIB, false, false, true, true), 0);

        let reg = SpareSpec { size: 8 * MIB, alignment: 65536, flags: 0x1044 };
        let small = SpareSpec { size: 4 * MIB, alignment: 65536, flags: 0x1044 };
        let rtds = SpareSpec {
            size: 8 * MIB,
            alignment: 65536,
            flags: super::D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES.0 as u32,
        };
        let large = SpareSpec { size: 64 * MIB, alignment: 65536, flags: 0x1044 };
        assert_eq!(bucket_floor_for(reg, 8 * MIB, 1, 12), 12);
        assert_eq!(bucket_floor_for(reg, 8 * MIB, 1, 4), 4);
        assert_eq!(bucket_floor_for(small, 8 * MIB, 1, 12), 1);
        assert_eq!(bucket_floor_for(rtds, 8 * MIB, 1, 12), 0);
        assert_eq!(bucket_floor_for(large, 8 * MIB, 1, 12), 0);
    }

    #[test]
    fn spare_bucket_idle_reap_respects_15s_pressure_60s_cold_focus_and_floor() {
        use super::{SPARE_COLD_IDLE_MS, SPARE_IDLE_REAP_MS, spare_bucket_idle_reap_count};

        // Focused, calm, 20 s idle -> keep all.
        assert_eq!(spare_bucket_idle_reap_count(3, 1_000, 21_000, true, false, 1, false, false), 0);
        // Focused, >75% pressure, 14.9 s idle -> keep all; 15 s idle -> reap all regular spares.
        assert_eq!(
            spare_bucket_idle_reap_count(3, 1_000, 1_000 + SPARE_IDLE_REAP_MS - 1, true, true, 1, false, false),
            0
        );
        assert_eq!(
            spare_bucket_idle_reap_count(3, 1_000, 1_000 + SPARE_IDLE_REAP_MS, true, true, 1, false, false),
            3
        );
        // Small bucket under pressure protects `small_floor = 1` while focused, drops on critical.
        assert_eq!(
            spare_bucket_idle_reap_count(2, 1_000, 1_000 + SPARE_IDLE_REAP_MS, true, true, 1, true, false),
            1
        );
        assert_eq!(
            spare_bucket_idle_reap_count(2, 1_000, 1_000 + SPARE_IDLE_REAP_MS, true, true, 1, true, true),
            2
        );
        // Calm idle >= 60 s reaps cold containers (retaining focused small_floor).
        assert_eq!(
            spare_bucket_idle_reap_count(2, 1_000, 1_000 + SPARE_COLD_IDLE_MS, true, false, 1, false, false),
            2
        );
        assert_eq!(
            spare_bucket_idle_reap_count(2, 1_000, 1_000 + SPARE_COLD_IDLE_MS, true, false, 1, true, false),
            1
        );
        // Unfocused respects the 15 s idle grace (avoiding instant thrash when borderless
        // startup lacks foreground focus), then reaps everything including small_floor.
        assert_eq!(spare_bucket_idle_reap_count(2, 10_000, 10_500, false, false, 1, true, false), 0);
        assert_eq!(
            spare_bucket_idle_reap_count(2, 10_000, 10_000 + SPARE_IDLE_REAP_MS - 1, false, false, 1, true, false),
            0
        );
        assert_eq!(
            spare_bucket_idle_reap_count(2, 10_000, 10_000 + SPARE_IDLE_REAP_MS, false, false, 1, true, false),
            2
        );
        assert!(!super::should_drain_unfocused_spares(0, 100_000));
        assert!(!super::should_drain_unfocused_spares(10_000, 10_000 + SPARE_IDLE_REAP_MS - 1));
        assert!(super::should_drain_unfocused_spares(10_000, 10_000 + SPARE_IDLE_REAP_MS));
    }

    #[test]
    fn cold_spare_residency_demotion_skips_rtds_and_requires_idle_grace() {
        use super::{SPARE_IDLE_REAP_MS, should_demote_spare_cold};

        // RT/DS spares stay Critical even when unfocused or long-idle.
        assert!(!should_demote_spare_cold(0, 120_000, true, true));
        assert!(!should_demote_spare_cold(0, 120_000, false, true));
        // Actively used non-RT/DS spares (< 15 s idle) stay Normal even if unfocused.
        assert!(!should_demote_spare_cold(10_000, 10_000 + SPARE_IDLE_REAP_MS - 1, true, false));
        assert!(!should_demote_spare_cold(10_000, 10_000 + SPARE_IDLE_REAP_MS - 1, false, false));
        // Cold non-RT/DS spares (>= 15 s idle) demote to LOW whether focused or unfocused.
        assert!(should_demote_spare_cold(10_000, 10_000 + SPARE_IDLE_REAP_MS, true, false));
        assert!(should_demote_spare_cold(10_000, 10_000 + SPARE_IDLE_REAP_MS, false, false));
    }

    #[test]
    fn residency_streamed_tex_spare_creation_keeps_rtds_critical() {
        use super::spare_heap_creation_priority;
        use crate::residency::Priority;

        assert_eq!(spare_heap_creation_priority(true, false), Some(Priority::Critical));
        assert_eq!(spare_heap_creation_priority(true, true), Some(Priority::Critical));
        assert_eq!(spare_heap_creation_priority(false, true), Some(Priority::Streamed));
        assert_eq!(spare_heap_creation_priority(false, false), None);
    }

    #[test]
    fn eviction_recovery_consumes_pdh_pulse_once_and_queues_off_thread_pass() {
        use super::{
            EVICTION_RECOVERY_PASSES, eviction_recovery_pending, notify_headroom,
            take_eviction_recovery_pending,
        };
        use std::sync::atomic::Ordering;

        let _ = crate::cardmem::take_eviction_recovery_due();
        let _ = take_eviction_recovery_pending();
        let before = EVICTION_RECOVERY_PASSES.load(Ordering::Relaxed);

        // No pulse armed -> no recovery pass queued.
        notify_headroom();
        assert_eq!(EVICTION_RECOVERY_PASSES.load(Ordering::Relaxed), before);
        assert!(!eviction_recovery_pending());

        // Arm one PDH pulse -> consumed exactly once, queues one off-thread pass.
        crate::cardmem::arm_eviction_recovery_for_test(256 << 20);
        notify_headroom();
        assert!(!crate::cardmem::take_eviction_recovery_due());
        assert_eq!(EVICTION_RECOVERY_PASSES.load(Ordering::Relaxed), before + 1);
        assert!(eviction_recovery_pending());
        assert!(take_eviction_recovery_pending());
        assert!(!take_eviction_recovery_pending());

        // Second tick without a fresh PDH pulse stays quiet.
        notify_headroom();
        assert_eq!(EVICTION_RECOVERY_PASSES.load(Ordering::Relaxed), before + 1);
        assert!(!eviction_recovery_pending());
    }

    #[test]
    fn drain_spares_soft_grace_keeps_reg_floor_and_skips_trim_cooldown() {
        use super::{
            REG_RECYCLE_FLOOR_IDLE, REG_RECYCLE_FLOOR_LOW, REG_RECYCLE_FLOOR_ULTRA,
            TrimCooldownState, drain_blocks_should_arm_cooldown,
            drain_spares_reg_floor_and_cooldown,
        };
        let grace = crate::heaps::OVER_BUDGET_GRACE_MS;

        // (a)+(d) Soft OverBudget (< 2_000 ms, focused, non-critical, !device_lost):
        // preserves full 8 GB reg_floor=12 (does NOT slash 12 -> 4) AND skips arm_trim_cooldown.
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, REG_RECYCLE_FLOOR_LOW, false, true, false, false, 0),
            (REG_RECYCLE_FLOOR_LOW, false)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(
                0,
                REG_RECYCLE_FLOOR_LOW,
                false,
                true,
                false,
                false,
                grace - 1,
            ),
            (REG_RECYCLE_FLOOR_LOW, false)
        );
        assert!(!drain_blocks_should_arm_cooldown(false, true, false, false, 0));
        assert!(!drain_blocks_should_arm_cooldown(false, true, false, false, grace - 1));

        // Verify cooldown state stays untouched on soft grace ticks and arms once grace ends.
        let mut cd = TrimCooldownState::default();
        let (_, arm_soft) = drain_spares_reg_floor_and_cooldown(
            0,
            REG_RECYCLE_FLOOR_LOW,
            false,
            true,
            false,
            false,
            1_000,
        );
        if arm_soft {
            cd.arm(10_000);
        }
        assert_eq!(cd.streak, 0);
        assert!(!cd.is_cooling_down(10_001));

        // (b) Immediate drain & cooldown arm on >= 2_000 ms (slashes 12 -> 4),
        // is_oom (0), CommitPressure::Critical (0), device_lost (0), unfocused (0), or keep > 0.
        let (floor_expired, arm_expired) = drain_spares_reg_floor_and_cooldown(
            0,
            REG_RECYCLE_FLOOR_LOW,
            false,
            true,
            false,
            false,
            grace,
        );
        assert_eq!((floor_expired, arm_expired), (REG_RECYCLE_FLOOR_IDLE, true));
        assert!(drain_blocks_should_arm_cooldown(false, true, false, false, grace));
        if arm_expired {
            cd.arm(12_000);
        }
        assert_eq!(cd.streak, 1);
        assert!(cd.is_cooling_down(12_001));

        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, REG_RECYCLE_FLOOR_LOW, true, true, false, false, 0),
            (0, true)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, REG_RECYCLE_FLOOR_LOW, false, true, true, false, 0),
            (0, true)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, REG_RECYCLE_FLOOR_LOW, false, true, false, true, 0),
            (0, true)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, REG_RECYCLE_FLOOR_LOW, false, false, false, false, 0),
            (0, true)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(1, REG_RECYCLE_FLOOR_LOW, false, true, false, false, 0),
            (0, true)
        );
        assert!(drain_blocks_should_arm_cooldown(true, true, false, false, 0));
        assert!(drain_blocks_should_arm_cooldown(false, false, false, false, 0));
        assert!(drain_blocks_should_arm_cooldown(false, true, true, false, 0));
        assert!(drain_blocks_should_arm_cooldown(false, true, false, true, 0));

        // Deferral bypass stays OFF during calm and < 2_000 ms soft grace (even if
        // keep > 0 or unfocused arms cooldown), and flips ON for OOM, Critical,
        // device_lost, or sustained over_budget_ms >= 2_000.
        assert!(!super::should_bypass_texheap_deferral(false, false, false, 0));
        assert!(!super::should_bypass_texheap_deferral(false, false, false, grace - 1));
        assert!(super::should_bypass_texheap_deferral(true, false, false, 0));
        assert!(super::should_bypass_texheap_deferral(false, true, false, 0));
        assert!(super::should_bypass_texheap_deferral(false, false, true, 0));
        assert!(super::should_bypass_texheap_deferral(false, false, false, grace));

        // (c) <= 4.5 GiB Maxwell (base_reg_floor=4) keeps 4 under grace & >= 2_000 ms (0 on OOM/unfocused);
        // > 8.5 GiB (base_reg_floor=0) stays 0 everywhere.
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, REG_RECYCLE_FLOOR_ULTRA, false, true, false, false, 500),
            (REG_RECYCLE_FLOOR_ULTRA, false)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, REG_RECYCLE_FLOOR_ULTRA, false, true, false, false, grace),
            (REG_RECYCLE_FLOOR_ULTRA, true)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, 0, false, true, false, false, 500),
            (0, false)
        );
        assert_eq!(
            drain_spares_reg_floor_and_cooldown(0, 0, false, true, false, false, grace),
            (0, true)
        );
    }

    #[test]
    fn off_thread_dealloc_queue_supports_tight_bypass_and_deterministic_oom_retry_flush() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc::{Receiver, Sender, channel};
        use std::thread::ThreadId;
        use std::time::Duration;
        use super::{DEALLOC_MAX_PAUSE, DEALLOC_URGENT_QUEUE_DEPTH, DeallocQueue, dealloc_pause};

        // Pacing helper: yields up to 2 ms unless empty, flushing, or short+deep backlog.
        let ms = Duration::from_millis;
        assert_eq!(dealloc_pause(ms(1), 5, false, false), ms(1));
        assert_eq!(dealloc_pause(ms(25), 5, false, false), DEALLOC_MAX_PAUSE);
        assert_eq!(dealloc_pause(ms(1), 0, false, false), Duration::ZERO);
        assert_eq!(dealloc_pause(ms(1), 5, false, true), Duration::ZERO);
        assert_eq!(dealloc_pause(ms(1), DEALLOC_URGENT_QUEUE_DEPTH, true, false), ms(1));
        assert_eq!(
            dealloc_pause(ms(1), DEALLOC_URGENT_QUEUE_DEPTH + 1, true, false),
            Duration::ZERO
        );

        struct TrackedDrop {
            id: u32,
            tx: Sender<(u32, ThreadId)>,
            gate: Option<Receiver<()>>,
        }
        impl Drop for TrackedDrop {
            fn drop(&mut self) {
                if let Some(gate) = &self.gate {
                    let _ = gate.recv();
                }
                let _ = self.tx.send((self.id, std::thread::current().id()));
            }
        }

        let caller = std::thread::current().id();
        let queue = Arc::new(DeallocQueue::<TrackedDrop>::new());
        let running = Arc::new(AtomicBool::new(true));
        let (tx, rx) = channel();

        // No worker active yet -> drops inline on caller thread cleanly.
        assert_eq!(
            queue.enqueue([TrackedDrop { id: 1, tx: tx.clone(), gate: None }], false),
            (0, 1)
        );
        assert_eq!(rx.try_recv().unwrap(), (1, caller));

        // Start dedicated off-thread worker.
        let worker = {
            let q = Arc::clone(&queue);
            let run = Arc::clone(&running);
            std::thread::spawn(move || q.work(|| run.load(Ordering::Acquire), || false))
        };
        let worker_id = worker.thread().id();
        while !queue.inner.lock().unwrap().worked {
            std::thread::yield_now();
        }

        // Tight/OOM bypass drops synchronously on caller thread even while worker is active!
        assert_eq!(
            queue.enqueue([TrackedDrop { id: 2, tx: tx.clone(), gate: None }], true),
            (0, 1)
        );
        assert_eq!(rx.try_recv().unwrap(), (2, caller));

        // Calm enqueue hands off to worker thread; while worker is blocked on item 3,
        // flush_sync() deterministically drains & drops queued items 4 & 5 on caller thread!
        let (release_tx, release_rx) = channel();
        assert_eq!(
            queue.enqueue(
                [
                    TrackedDrop { id: 3, tx: tx.clone(), gate: Some(release_rx) },
                    TrackedDrop { id: 4, tx: tx.clone(), gate: None },
                    TrackedDrop { id: 5, tx: tx.clone(), gate: None },
                ],
                false,
            ),
            (3, 0)
        );
        // Wait until worker has popped item 3 (leaving 4 and 5 queued behind it).
        while queue.inner.lock().unwrap().items.len() > 2 {
            std::thread::yield_now();
        }
        assert!(rx.try_recv().is_err());

        // `278bccfa` OOM retry flush synchronously drops queued items 4 & 5 off-lock!
        assert_eq!(queue.flush_sync(), 2);
        let mut flushed = vec![rx.try_recv().unwrap(), rx.try_recv().unwrap()];
        flushed.sort_by_key(|&(id, _)| id);
        assert_eq!(flushed, vec![(4, caller), (5, caller)]);

        // Unblock worker item 3, enqueue calm item 6 to verify worker drops it off-thread.
        release_tx.send(()).unwrap();
        assert_eq!(rx.recv().unwrap(), (3, worker_id));
        assert_eq!(
            queue.enqueue([TrackedDrop { id: 6, tx: tx.clone(), gate: None }], false),
            (1, 0)
        );
        assert_eq!(rx.recv().unwrap(), (6, worker_id));

        running.store(false, Ordering::Release);
        queue.wake.notify_one();
        worker.join().unwrap();
        assert!(!queue.inner.lock().unwrap().worked);
        assert!(queue.inner.lock().unwrap().items.is_empty());
    }
}
