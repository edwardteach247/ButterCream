//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Condvar, Mutex, Once, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::E_OUTOFMEMORY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_DEVICE_HUNG, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
    DXGI_ERROR_DRIVER_INTERNAL_ERROR,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// Heap sizes by kind, and the largest buffer cut from one (larger ones are
/// committed, as before). All device-local (`Card*`), `ReadBack`, and `Shared`
/// pools use 32 MiB heaps by default so freeing bursts return full heaps
/// promptly instead of leaving 128 MiB heaps pinned by a single 64 KiB buffer.
/// On `ultra_low_vram` GPUs (`0 < budget <= 4,608 MiB`), card pools auto-select
/// 8 MiB heaps (exact multiple of 4 MiB geometry chunks) unless overridden via
/// `LARP_HEAP_SMALL_16MB=0` (32 MiB) or `LARP_HEAP_SMALL_16MB=1` (16 MiB, also
/// opt-in on `> 4,608 MiB` GPUs). `Upload` uses 64 MiB heaps (two max-size
/// 32 MiB upload buffers) to trim idle PC RAM slack with zero upload-ring churn.
const HEAP_UPLOAD: u64 = 64 << 20;
const HEAP_SMALL: u64 = 32 << 20;
const HEAP_SMALL_LOW_VRAM: u64 = 16 << 20;
const HEAP_SMALL_ULTRA_LOW_VRAM: u64 = 8 << 20;
/// `W14C-8` (`84-victory-ma b3816bd`): fixed 4 MiB RT tile heap size.
/// Auto-enabled on `ultra_low_vram` (`0 < budget <= 4,608 MiB`) unless
/// `LARP_RT_TILES_4MB=0`; opt-in (`LARP_RT_TILES_4MB=1`) on larger GPUs.
const FIXED_TILE_HEAP: u64 = 4 << 20;
const MOST: u64 = 32 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HeapTierConfig {
    ultra_low_vram: bool,
    tight_vram: bool,
    tight_dxr_vram: bool,
    budget_mb: u64,
    card_heap_bytes: u64,
    pinned_heap_bytes: u64,
    blas_heap_bytes: u64,
    rt_tiles_4mb: bool,
    rt_tile_heap_bytes: u64,
    geom_heap_bytes: u64,
    textiles_heap_bytes: u64,
    fine_textiles_heap_bytes: u64,
}

fn parse_env_tristate(val: Option<&str>) -> Option<bool> {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

fn parse_env_tile_heap_mb(val: Option<&str>) -> Option<u64> {
    match val.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Some(0),
        Some(s) => s.parse::<u64>().ok().filter(|&mb| matches!(mb, 2 | 4 | 8 | 16 | 32)),
        None => None,
    }
}

/// DXGI VRAM budget ceiling (`<= 8.5 GiB`) for 8 GB DXR/RT-capable GPUs that
/// automatically engage `h8` (`8/8/4/16` MiB geom/textiles/RT-tile/card heaps)
/// per `5060-lead` Cycle 20+21 double-sealed 2×2 `A-B-A-B` proof (SR + FG=2x:
/// `>=100ms -71.4%`, `Burst 1%/0.1% +2.90/+4.60`, `geom heaps -50.2%`, `FG 1% Low +0.35`;
/// non-DXR 8 GB Pascal stays at `32 MiB`; `<= 4.5 GiB` ultra-low VRAM stays `4/4/4/8`).
const TIGHT_DXR_VRAM_MAX_BYTES: u64 = 8_704 << 20;
const TIGHT_DXR_TILE_HEAP: u64 = 8 << 20;
/// On tight `<= 8.5 GiB` GPUs:
/// - DXR GPUs keep `CardPinned` (max common slab `DECODE_SLAB = 2 MiB`) at `4 MiB` (shrunk from `16 MiB`;
///   `2 MiB` doubled heap churn under `4K PortWatch` VRAM pressure: `26 / 1.3s -> 157 / 7.6s` in `sbd0`,
///   `267 / 13.7s` in `base-r2`, `BNT-068`), and `CardTilesFixed` (`POOL_CHUNK = 256 KiB`, `BLOCK_CHUNK = 64 KiB`) `4 -> 1 MiB`.
/// - Non-DXR GPUs (8 GB Pascal) and `ultra_low_vram` (`<= 4.5 GiB`) shrink `CardPinned`
///   to `4 MiB` (`cyc85-tv-nondxr`: `pinned 4/256 -> 1/128 MB [99.2% packed]`,
///   `Mem max -578 MiB`, `PM_G -13.6%`, `>=100ms -51.4%`; prevents `3 GB` Maxwell from
///   inheriting `8 MiB` `card_heap_bytes` while `8 GB` gets `4 MiB`).
const TIGHT_DXR_PINNED_HEAP: u64 = 4 << 20;
const TIGHT_NON_DXR_PINNED_HEAP: u64 = 4 << 20;
/// Lifetime-matched heap size for surging/draining BLAS slabs & structure blocks
/// (`rt.rs::structure_buffer_tracked_va`, `SLAB = 4 MiB` on `>= 10 GiB`): segregated
/// out of `CardPinned` so tiny permanent buffers stop pinning `69..160` non-empty
/// `32 MiB` heaps (`BNT-091`). Never `2 MiB` (per `BNT-068`).
const BLAS_HEAP: u64 = 8 << 20;
const TIGHT_DXR_RT_TILE_HEAP: u64 = 1 << 20;
/// `8 MiB` `CardTilesFixed` heap size on `> 8.5 GiB` DXR GPUs (down from `32 MiB`
/// `Kind::Card`, which stranded `318..476 / 544 MiB` across `17` non-empty heaps in
/// `BNT-091` `083333`/`083834`/`084225`).
const LARGE_DXR_RT_TILE_HEAP: u64 = 8 << 20;

#[inline]
const fn blas_heap_bytes_for(
    ultra_low_vram: bool,
    tight_vram: bool,
    tight_dxr_vram: bool,
    card_heap_bytes: u64,
    card_env: Option<bool>,
) -> u64 {
    if card_env.is_some() {
        card_heap_bytes
    } else if tight_dxr_vram {
        TIGHT_DXR_PINNED_HEAP
    } else if ultra_low_vram || tight_vram {
        TIGHT_NON_DXR_PINNED_HEAP
    } else {
        BLAS_HEAP
    }
}

#[inline]
const fn pinned_heap_bytes_for(
    ultra_low_vram: bool,
    tight_vram: bool,
    tight_dxr_vram: bool,
    card_heap_bytes: u64,
    card_env: Option<bool>,
) -> u64 {
    if card_env.is_some() {
        card_heap_bytes
    } else if tight_dxr_vram {
        TIGHT_DXR_PINNED_HEAP
    } else if ultra_low_vram || tight_vram {
        TIGHT_NON_DXR_PINNED_HEAP
    } else {
        card_heap_bytes
    }
}

#[inline]
const fn rt_tile_heap_bytes_for(
    ultra_low_vram: bool,
    tight_dxr_vram: bool,
    dxr_capable: bool,
    card_env: Option<bool>,
    rt_env: Option<bool>,
) -> u64 {
    if card_env.is_none() && rt_env.is_none() {
        if ultra_low_vram {
            FIXED_TILE_HEAP
        } else if tight_dxr_vram {
            TIGHT_DXR_RT_TILE_HEAP
        } else if dxr_capable {
            LARGE_DXR_RT_TILE_HEAP
        } else {
            FIXED_TILE_HEAP
        }
    } else {
        FIXED_TILE_HEAP
    }
}

/// Pure resolver for `CardGeometry` (`4`) / `CardTexTilesBase` (`9`) / `CardTexTilesFine` (`10`) pool heap size.
/// Defaults to `4 MiB` (`FIXED_TILE_HEAP`) on `ultra_low_vram` (`<= 4,608 MiB`) and
/// `8 MiB` (`TIGHT_DXR_TILE_HEAP`, `NS3-2.3` `h8` promotion) on tight `<= 8.5 GiB`
/// DXR/RT-capable GPUs when `LARP_HEAP_SMALL_16MB` is unset.
/// Override with `=0` (keep `card_heap_bytes`) or `=2|4|8|16|32` (MiB).
#[inline]
const fn tile_pool_heap_bytes_for(
    ultra_low_vram: bool,
    tight_dxr_vram: bool,
    card_heap_bytes: u64,
    card_env: Option<bool>,
    tile_env_mb: Option<u64>,
) -> u64 {
    match tile_env_mb {
        Some(0) => card_heap_bytes,
        Some(mb) => mb << 20,
        None if ultra_low_vram && card_env.is_none() => FIXED_TILE_HEAP,
        None if tight_dxr_vram && card_env.is_none() => TIGHT_DXR_TILE_HEAP,
        None => card_heap_bytes,
    }
}

/// Pure resolver for `CardTexTilesFine` (`10`) arena block size (`NS3-2.2`):
/// defaults to `8 MiB` on `>= 10 GiB` GPUs and `4 MiB` on `< 10 GiB` GPUs (single
/// truth via `larp_vram::fine_tile_heap_bytes_for_vram`), never inheriting `32 MiB`
/// blocks that strand thousands of free tiles. Explicit `LARP_TEXTILES_HEAP_MB`
/// still overrides cleanly.
#[inline]
const fn fine_tile_pool_heap_bytes_for(
    budget_bytes: u64,
    card_heap_bytes: u64,
    tile_env_mb: Option<u64>,
) -> u64 {
    let sized = match tile_env_mb {
        Some(0) => card_heap_bytes,
        Some(mb) => mb << 20,
        None if budget_bytes == 0 => card_heap_bytes,
        None => larp_vram::fine_tile_heap_bytes_for_vram(budget_bytes),
    };
    if sized < card_heap_bytes { sized } else { card_heap_bytes }
}

/// Pure resolver for card pool heap size (`Card`, `CardGeometry`,
/// `CardTransient`, `CardPinned`, `CardUpload`).
#[inline]
const fn card_heap_bytes_for(
    ultra_low_vram: bool,
    tight_dxr_vram: bool,
    env_override: Option<bool>,
) -> u64 {
    match env_override {
        Some(false) => HEAP_SMALL,
        Some(true) => HEAP_SMALL_LOW_VRAM,
        None if ultra_low_vram => HEAP_SMALL_ULTRA_LOW_VRAM,
        None if tight_dxr_vram => HEAP_SMALL_LOW_VRAM,
        None => HEAP_SMALL,
    }
}

/// Pure resolver for `4 MiB` fixed RT tile heaps (`CardTilesFixed`).
#[inline]
const fn rt_tile_heap_4mb_for(compact_tile_heaps: bool, env_override: Option<bool>) -> bool {
    match env_override {
        Some(v) => v,
        None => compact_tile_heaps,
    }
}

fn card_heap_env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_env_tristate(std::env::var("LARP_HEAP_SMALL_16MB").ok().as_deref()))
}

fn rt_tiles_4mb_env_override() -> Option<bool> {
    static OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_env_tristate(std::env::var("LARP_RT_TILES_4MB").ok().as_deref()))
}

fn geom_heap_env_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_env_tile_heap_mb(std::env::var("LARP_GEOM_HEAP_MB").ok().as_deref()))
}

fn textiles_heap_env_override() -> Option<u64> {
    static OVERRIDE: OnceLock<Option<u64>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| parse_env_tile_heap_mb(std::env::var("LARP_TEXTILES_HEAP_MB").ok().as_deref()))
}

fn resolve_heap_tier_full(
    figures: Option<crate::cardmem::Figures>,
    card_env: Option<bool>,
    rt_env: Option<bool>,
    geom_env_mb: Option<u64>,
    textiles_env_mb: Option<u64>,
    dxr_capable: bool,
) -> HeapTierConfig {
    let budget = figures.map_or(0, |f| f.budget);
    let ultra_low_vram = crate::texheap::is_ultra_low_vram_budget(budget);
    let tight_vram = !ultra_low_vram && budget > 0 && budget <= TIGHT_DXR_VRAM_MAX_BYTES;
    let tight_dxr_vram = tight_vram && dxr_capable;
    let compact_tile_heaps = ultra_low_vram || tight_dxr_vram;
    let card_heap_bytes = card_heap_bytes_for(ultra_low_vram, tight_dxr_vram, card_env);
    HeapTierConfig {
        ultra_low_vram,
        tight_vram,
        tight_dxr_vram,
        budget_mb: budget >> 20,
        card_heap_bytes,
        pinned_heap_bytes: pinned_heap_bytes_for(
            ultra_low_vram,
            tight_vram,
            tight_dxr_vram,
            card_heap_bytes,
            card_env,
        ),
        blas_heap_bytes: blas_heap_bytes_for(
            ultra_low_vram,
            tight_vram,
            tight_dxr_vram,
            card_heap_bytes,
            card_env,
        ),
        rt_tiles_4mb: rt_tile_heap_4mb_for(
            compact_tile_heaps || (dxr_capable && card_env.is_none()),
            rt_env,
        ),
        rt_tile_heap_bytes: rt_tile_heap_bytes_for(
            ultra_low_vram,
            tight_dxr_vram,
            dxr_capable,
            card_env,
            rt_env,
        ),
        geom_heap_bytes: tile_pool_heap_bytes_for(ultra_low_vram, tight_vram, card_heap_bytes, card_env, geom_env_mb),
        textiles_heap_bytes: tile_pool_heap_bytes_for(ultra_low_vram, tight_dxr_vram, card_heap_bytes, card_env, textiles_env_mb),
        fine_textiles_heap_bytes: fine_tile_pool_heap_bytes_for(budget, card_heap_bytes, textiles_env_mb),
    }
}

fn resolve_heap_tier_ex(
    figures: Option<crate::cardmem::Figures>,
    card_env: Option<bool>,
    rt_env: Option<bool>,
    geom_env_mb: Option<u64>,
    textiles_env_mb: Option<u64>,
) -> HeapTierConfig {
    resolve_heap_tier_full(figures, card_env, rt_env, geom_env_mb, textiles_env_mb, false)
}

#[cfg(test)]
fn resolve_heap_tier(
    figures: Option<crate::cardmem::Figures>,
    card_env: Option<bool>,
    rt_env: Option<bool>,
) -> HeapTierConfig {
    resolve_heap_tier_ex(figures, card_env, rt_env, None, None)
}

#[inline]
const fn should_latch_heap_tier(
    host_ready: bool,
    figures: Option<crate::cardmem::Figures>,
    budget_ready: bool,
) -> bool {
    match figures {
        Some(f) => host_ready && f.budget > 0 && budget_ready,
        None => false,
    }
}

fn heap_tier() -> HeapTierConfig {
    static CONFIG: OnceLock<HeapTierConfig> = OnceLock::new();
    if let Some(&cfg) = CONFIG.get() {
        return cfg;
    }
    let cached = crate::cardmem::cached_figures();
    let host_ready = crate::host::host_if_initialized().is_some();
    if !host_ready {
        // Avoid spinning up D3D12 (or latching a pre-host fallback) in unit
        // tests or early calls before `Host` finishes initializing.
        return resolve_heap_tier_ex(
            cached,
            card_heap_env_override(),
            rt_tiles_4mb_env_override(),
            geom_heap_env_override(),
            textiles_heap_env_override(),
        );
    }
    let figures = cached.or_else(crate::cardmem::figures);
    let dxr_capable = crate::rt::expected_on();
    if !should_latch_heap_tier(host_ready, figures, crate::cardmem::tier_budget_ready()) {
        // Single-flight `cardmem::look_full()` (`LOOK_QUERY_IN_FLIGHT`) can return
        // `None` on frame 0 before `LOOK.figures` populates; never latch
        // `budget_mb=0` (`32 MiB` heaps, `tight_vram=false`, `tight_dxr_vram=false`).
        return resolve_heap_tier_full(
            figures,
            card_heap_env_override(),
            rt_tiles_4mb_env_override(),
            geom_heap_env_override(),
            textiles_heap_env_override(),
            dxr_capable,
        );
    }
    *CONFIG.get_or_init(|| {
        let cfg = resolve_heap_tier_full(
            figures,
            card_heap_env_override(),
            rt_tiles_4mb_env_override(),
            geom_heap_env_override(),
            textiles_heap_env_override(),
            dxr_capable,
        );
        if cfg.ultra_low_vram
            || cfg.card_heap_bytes != HEAP_SMALL
            || cfg.blas_heap_bytes != HEAP_SMALL
            || cfg.rt_tiles_4mb
            || cfg.geom_heap_bytes != HEAP_SMALL
            || cfg.textiles_heap_bytes != HEAP_SMALL
        {
            let rt_tile_heap_mb = if cfg.rt_tiles_4mb {
                cfg.rt_tile_heap_bytes >> 20
            } else {
                cfg.card_heap_bytes >> 20
            };
            tracing::info!(
                ultra_low_vram = cfg.ultra_low_vram,
                budget_mb = cfg.budget_mb,
                card_heap_mb = cfg.card_heap_bytes >> 20,
                pinned_heap_mb = cfg.pinned_heap_bytes >> 20,
                blas_heap_mb = cfg.blas_heap_bytes >> 20,
                rt_tile_heap_mb,
                geom_heap_mb = cfg.geom_heap_bytes >> 20,
                textiles_heap_mb = cfg.textiles_heap_bytes >> 20,
                "heaps: ultra_low_vram={} card_heap_mb={} pinned_heap_mb={} blas_heap_mb={} rt_tile_heap_mb={} geom_heap_mb={} textiles_heap_mb={}",
                cfg.ultra_low_vram,
                cfg.card_heap_bytes >> 20,
                cfg.pinned_heap_bytes >> 20,
                cfg.blas_heap_bytes >> 20,
                rt_tile_heap_mb,
                cfg.geom_heap_bytes >> 20,
                cfg.textiles_heap_bytes >> 20,
            );
        }
        cfg
    })
}

/// True on tight `<= 8.5 GiB` non-ultra-low-VRAM GPUs (incl. non-DXR 8 GB Pascal).
pub(crate) fn is_tight_vram() -> bool {
    heap_tier().tight_vram
}

/// True on tight `<= 8.5 GiB` DXR/RT-capable GPUs (e.g. RTX 5060 / 5060 Ti 8 GB).
pub(crate) fn is_tight_dxr_vram() -> bool {
    heap_tier().tight_dxr_vram
}

/// True when `4 MiB` fixed RT tile heaps (`W14C-8`, `84-victory-ma b3816bd`)
/// are active (auto-enabled on `ultra_low_vram` unless `LARP_RT_TILES_4MB=0`;
/// opt-in `=1` on `> 4,608 MiB` GPUs).
pub(crate) fn rt_tiles_4mb_enabled() -> bool {
    heap_tier().rt_tiles_4mb
}

/// Returns the heap `Kind` used for RT sparse/fixed tiles (`CardTilesFixed` when
/// `rt_tiles_4mb_enabled()` is true, else `Card`).
#[inline]
pub(crate) fn rt_tile_kind() -> Kind {
    if rt_tiles_4mb_enabled() {
        Kind::CardTilesFixed
    } else {
        Kind::Card
    }
}

/// Lean `< 10 GiB` RT small-buffer heap policy (`W22C-6`, `02-larpcity 60298999b` `#1422`):
/// pieces `<= 4 MiB` on `< 10 GiB` GPUs use `8 MiB` heaps instead of pinning `32/128 MiB`
/// blocks. Override with `LARP_RT_SMALL_HEAPS=0|1`.
const RAYS_SMALL_CARD: u64 = 10 << 30;
const RAYS_HEAP: u64 = 8 << 20;
const RAYS_MOST: u64 = RAYS_HEAP / 2;
const RAYS_SPARES: usize = (HEAP_SMALL / RAYS_HEAP) as usize;

#[inline]
const fn rays_heaps_for(asked: Option<bool>, dedicated: u64) -> bool {
    match asked {
        Some(v) => v,
        None => dedicated != 0 && dedicated < RAYS_SMALL_CARD,
    }
}

/// True when `< 10 GiB` RT small-buffer heaps (`<= 4 MiB` into 4 MiB `CardTilesFixed`
/// heaps) are active (`W22C-6`, `02-larpcity #1422`).
pub(crate) fn rt_small_heaps_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let asked = parse_env_tristate(std::env::var("LARP_RT_SMALL_HEAPS").ok().as_deref());
    let Some(figures) = crate::cardmem::cached_figures() else {
        return rays_heaps_for(asked, 0);
    };
    *ON.get_or_init(|| rays_heaps_for(asked, figures.budget))
}

/// Attempts allocation from the dedicated small RT heap pool first when
/// `small` is enabled and `pool == Pool::RayTracing` and `len <= RAYS_MOST`.
fn take_rays_first<T>(
    kind: Kind,
    pool: crate::hostmem::Pool,
    len: u64,
    small: bool,
    mut take: impl FnMut(Kind) -> Option<T>,
) -> Option<(Kind, T)> {
    if small && kind == Kind::Card && pool == crate::hostmem::Pool::RayTracing && len <= RAYS_MOST {
        if let Some(got) = take(Kind::CardTilesFixed) {
            return Some((Kind::CardTilesFixed, got));
        }
    }
    take(kind).map(|got| (kind, got))
}

#[cfg(test)]
#[inline]
const fn heap_size_for_tier_ex(
    kind: usize,
    card_heap_bytes: u64,
    textiles_follow_card: bool,
    geom_heap_bytes: u64,
    textiles_heap_bytes: u64,
) -> u64 {
    heap_size_for_tier_full(
        kind,
        card_heap_bytes,
        textiles_follow_card,
        geom_heap_bytes,
        textiles_heap_bytes,
        textiles_heap_bytes,
    )
}

#[inline]
const fn heap_size_for_tier_v3(
    kind: usize,
    card_heap_bytes: u64,
    pinned_heap_bytes: u64,
    blas_heap_bytes: u64,
    rt_tile_heap_bytes: u64,
    textiles_follow_card: bool,
    geom_heap_bytes: u64,
    textiles_heap_bytes: u64,
    fine_textiles_heap_bytes: u64,
) -> u64 {
    match kind {
        1 => HEAP_UPLOAD,
        8 => rt_tile_heap_bytes,
        4 => geom_heap_bytes,
        6 => pinned_heap_bytes,
        11 => blas_heap_bytes,
        0 | 5 | 7 => card_heap_bytes,
        9 if textiles_follow_card => textiles_heap_bytes,
        10 if textiles_follow_card => fine_textiles_heap_bytes,
        _ => HEAP_SMALL,
    }
}

#[cfg(test)]
#[inline]
const fn heap_size_for_tier_v2(
    kind: usize,
    card_heap_bytes: u64,
    pinned_heap_bytes: u64,
    rt_tile_heap_bytes: u64,
    textiles_follow_card: bool,
    geom_heap_bytes: u64,
    textiles_heap_bytes: u64,
    fine_textiles_heap_bytes: u64,
) -> u64 {
    heap_size_for_tier_v3(
        kind,
        card_heap_bytes,
        pinned_heap_bytes,
        pinned_heap_bytes,
        rt_tile_heap_bytes,
        textiles_follow_card,
        geom_heap_bytes,
        textiles_heap_bytes,
        fine_textiles_heap_bytes,
    )
}

#[cfg(test)]
#[inline]
const fn heap_size_for_tier_full(
    kind: usize,
    card_heap_bytes: u64,
    textiles_follow_card: bool,
    geom_heap_bytes: u64,
    textiles_heap_bytes: u64,
    fine_textiles_heap_bytes: u64,
) -> u64 {
    heap_size_for_tier_v3(
        kind,
        card_heap_bytes,
        card_heap_bytes,
        card_heap_bytes,
        FIXED_TILE_HEAP,
        textiles_follow_card,
        geom_heap_bytes,
        textiles_heap_bytes,
        fine_textiles_heap_bytes,
    )
}

#[cfg(test)]
#[inline]
const fn heap_size_for_card_bytes_ex(kind: usize, card_heap_bytes: u64, textiles_follow_card: bool) -> u64 {
    heap_size_for_tier_ex(kind, card_heap_bytes, textiles_follow_card, card_heap_bytes, card_heap_bytes)
}

#[cfg(test)]
#[inline]
const fn heap_size_for_card_bytes(kind: usize, card_heap_bytes: u64) -> u64 {
    heap_size_for_card_bytes_ex(kind, card_heap_bytes, true)
}

/// Independent burn-in kill-switch (`LARP_TEXTILES_8MB=0` keeps `CardTexTilesBase` /
/// `CardTexTilesFine` at `32 MiB` for isolated A/B; default ON lets both arenas follow
/// `card_heap_bytes` so `ultra_low_vram` uses `8 MiB` heaps instead of `32 MiB`,
/// curing `142..332 MiB` trapped empty VRAM on 3 GiB GPUs).
fn textiles_follow_card_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_env_tristate(std::env::var("LARP_TEXTILES_8MB").ok().as_deref()).unwrap_or(true);
        if !on {
            tracing::info!("heaps: CardTexTilesBase/Fine kept at 32 MiB (LARP_TEXTILES_8MB=0)");
        }
        on
    })
}

#[cfg(test)]
#[inline]
const fn heap_size_for(kind: usize, low_vram_16mb: bool) -> u64 {
    heap_size_for_card_bytes(
        kind,
        card_heap_bytes_for(false, false, if low_vram_16mb { Some(true) } else { None }),
    )
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Idle hysteresis before releasing empty heaps above `spare_cap` (ms).
/// Tight / PC pools return idle heaps promptly (2.5 s) so streaming bursts do
/// not hoard hundreds of MiB of empty heaps; calm card VRAM (`< 82%` target on
/// non-low-VRAM GPUs) holds empty 32 MiB card heaps for 15 s so brief streaming
/// lulls (e.g. between explosion/city waves at 69% VRAM) do not drop heaps and
/// immediately stall on a 24 ms synchronous `CreateHeap(32 MiB)` on the next wave.
const IDLE_MS: u64 = 2_500;
const IDLE_MS_CALM_CARD: u64 = 15_000;
/// Under calm PC RAM & commit headroom (`!LOW_RAM && CommitPressure::Normal`,
/// both physical RAM and commit headroom `>= 4 GiB`), hold the 2nd empty
/// 64 MiB `Upload` spare for 8 s instead of 2.5 s so HighwayGlide/streaming
/// bursts don't drop it between waves and stall on a 34-59 ms synchronous
/// `CreateHeap(64 MiB)`. Kill-switch: `LARP_UPLOAD_WARM_FIX=0`.
const IDLE_MS_CALM_UPLOAD: u64 = 8_000;
const CALM_UPLOAD_HEADROOM_FLOOR: u64 = 4 << 30;
/// Bounded wait & retry cap for `larp-heap-warm` when foreground momentarily
/// holds `UPLOAD_REFILL` while an `Upload` spare is still needed.
const UPLOAD_WARM_RETRY_WAIT: Duration = Duration::from_millis(25);
const UPLOAD_WARM_MAX_RETRIES: u32 = 8;
/// VRAM target usage threshold below which non-low-VRAM card pools get calm
/// idle hysteresis & `CardPinned`/`CardUpload` burst slack.
const CALM_CARD_VRAM_PERCENT: u32 = 82;
/// Hard burst headroom above `spare_cap` before `put_back` immediately sheds
/// excess empty heaps even within the idle hysteresis window.
const BURST_SLACK: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdleClass {
    Standard,
    CalmCard,
    CalmUpload,
}

#[inline]
const fn burst_slack_for(kind: usize, calm_vram: bool) -> usize {
    match kind {
        // Under tight/pressured/low VRAM, `CardPinned` and `CardUpload` shed empty
        // heaps immediately (0 burst slack). When VRAM is comfortably calm (<82%
        // target on non-low-VRAM GPUs), allow 1 heap of burst slack for
        // `IDLE_MS_CALM_CARD` so BLAS/placed-shadow churn doesn't hit 24 ms `CreateHeap`.
        6 | 7 => if calm_vram { BURST_SLACK } else { 0 },
        _ => BURST_SLACK,
    }
}

#[inline]
const fn idle_ms_for_class(card_pressure: bool, class: IdleClass) -> u64 {
    if card_pressure {
        0
    } else {
        match class {
            IdleClass::Standard => IDLE_MS,
            IdleClass::CalmCard => IDLE_MS_CALM_CARD,
            IdleClass::CalmUpload => IDLE_MS_CALM_UPLOAD,
        }
    }
}

/// Kill-switch `LARP_UPLOAD_WARM_FIX` (default ON; `0|off|false|no` restores
/// legacy 2.5 s `Upload` idle hold and skip-on-busy warm behavior).
#[cfg(test)]
fn parse_upload_warm_fix(asked: Option<&str>) -> bool {
    !asked.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

#[inline(always)]
const fn upload_warm_fix_enabled() -> bool {
    true
}

static UPLOAD_WARM_RETRIES: AtomicU64 = AtomicU64::new(0);
static UPLOAD_WARM_FILLED: AtomicU64 = AtomicU64::new(0);
static UPLOAD_OFFER_DEFERRED: AtomicU64 = AtomicU64::new(0);

#[inline]
fn note_upload_warm_retry() -> u64 {
    let n = UPLOAD_WARM_RETRIES.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(retries = n, "heaps: upload warm retry after busy UPLOAD_REFILL");
    }
    n
}

#[inline]
fn note_upload_warm_filled(after_retry: bool) -> u64 {
    let n = UPLOAD_WARM_FILLED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(filled = n, retried = after_retry, "heaps: upload warm filled spare heap");
    }
    n
}

#[inline]
fn note_upload_offer_deferred(empty_count: usize, cap: usize) -> u64 {
    let n = UPLOAD_OFFER_DEFERRED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_power_of_two() {
        tracing::info!(
            deferred = n,
            empty_count,
            cap,
            "heaps: upload offer deferred (UPLOAD_OFFER_DEFERRED)"
        );
    }
    n
}

const KINDS: usize = 12;

#[inline]
pub(crate) fn heap_size(kind: Kind) -> u64 {
    heap_size_idx(kind as usize)
}

#[inline]
fn heap_size_idx(kind: usize) -> u64 {
    let tier = heap_tier();
    heap_size_for_tier_v3(
        kind,
        tier.card_heap_bytes,
        tier.pinned_heap_bytes,
        tier.blas_heap_bytes,
        tier.rt_tile_heap_bytes,
        textiles_follow_card_enabled(),
        tier.geom_heap_bytes,
        tier.textiles_heap_bytes,
        tier.fine_textiles_heap_bytes,
    )
}

/// Largest single tile allocation (`bytes`) accepted by [`tiles`] for `kind`.
#[inline]
pub(crate) fn max_tile_chunk_bytes(kind: Kind) -> u64 {
    MOST.min(heap_size(kind))
}

#[inline]
const fn is_card_idx(kind: usize) -> bool {
    matches!(kind, 0 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11)
}

#[inline]
const fn place_idx(kind: usize) -> crate::hostmem::Place {
    if is_card_idx(kind) {
        crate::hostmem::Place::Card
    } else {
        crate::hostmem::Place::Pc
    }
}

/// Where a buffer's memory is and how it is reached. Device-local pools are
/// segregated by lifetime and chunk granularity so long-lived 64 KiB buffers
/// never pin heaps filled with transient per-frame scratch or 4 MiB sparse
/// geometry chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// Device-local dynamic sparse RT tiles (`Positions` 1 MiB, `Structures` 64 KiB).
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
    /// Device-local sparse geometry chunks (exact 4 MiB multiples -> zero external
    /// fragmentation in 32 MiB heaps).
    CardGeometry = 4,
    /// Device-local transient per-frame buffers (RT build scratch, decoded inputs,
    /// instance arrays): surge and drain back to 0–1 spare heaps cleanly.
    CardTransient = 5,
    /// Device-local long-lived / pinned small buffers (placed shadows,
    /// `HostList::indirect_scratch`, permanent empty TLAS): packed densely without
    /// pinning dynamic sparse or transient heaps.
    CardPinned = 6,
    /// ReBAR CPU-visible device-local buffers (`D3D12_HEAP_TYPE_GPU_UPLOAD`) for
    /// CPU-written / GPU-read uploaded buffer objects (`Shadow::uploaded_copy`).
    CardUpload = 7,
    /// Fixed 4 MiB device-local RT tile heaps (`W14C-8`, `84-victory-ma b3816bd`,
    /// opt-in `LARP_RT_TILES_4MB=1`).
    CardTilesFixed = 8,
    /// Device-local 64 KiB `ALLOW_ONLY_NON_RT_DS_TEXTURES` tile heaps for
    /// persistent packed tails and coarse/mid mips (`mip >= 3`) of
    /// `CreateReservedResource` virtual streamed mip textures (`NS3-2.2`).
    CardTexTilesBase = 9,
    /// Device-local 64 KiB `ALLOW_ONLY_NON_RT_DS_TEXTURES` tile heaps for
    /// transient streamed fine mips (`mip 0..2`) so fast churn empties whole
    /// heaps cleanly back to DXGI without being pinned by persistent tails (`NS3-2.2`).
    CardTexTilesFine = 10,
    /// Device-local lifetime-matched heaps (`8 MiB` on `> 8.5 GiB`, `4 MiB` on
    /// `<= 8.5 GiB`) for surging/draining BLAS slabs and structure blocks
    /// (`rt.rs::structure_buffer_tracked_va`), kept separate from `CardPinned` so
    /// permanent small buffers never pin drained `2.7..4.4 GiB` RT waves (`BNT-091`).
    CardBlas = 11,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        place_idx(self as usize)
    }

    #[inline]
    fn is_card(self) -> bool {
        is_card_idx(self as usize)
    }
}

struct Heap {
    heap: ID3D12Heap,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    /// Monotonic `host::now_ms()` (ms) when this heap became completely empty,
    /// or `None` while any piece is live. Used by [`trim_idle`] and cold-heap
    /// residency hygiene so burst waves do not thrash `DestroyHeap`/`CreateHeap`
    /// while truly idle heaps demote to `LOW` (>= 15 s) and retire (>= 60 s / unfocused).
    empty_since: Option<u64>,
    /// True once this empty device-local heap was demoted to
    /// `D3D12_RESIDENCY_PRIORITY_LOW`; restored to `residency_priority(kind)`
    /// strictly off-lock upon next allocation.
    cold_demoted: bool,
}

impl Heap {
    fn empty(&self, heap_bytes: u64) -> bool {
        self.free_bytes == heap_bytes
    }
}

/// Give memory pressure time to ease before retrying a pooled heap creation (`#4620`).
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    const fn ready() -> Self {
        Self::Ready(0)
    }

    fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    fn can_grow(&self, now: impl FnOnce() -> Instant) -> bool {
        match *self {
            Self::Ready(_) => true,
            Self::Cooling(_, until) => now() >= until,
            Self::Retrying(_) | Self::Refused => false,
        }
    }

    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(E_OUTOFMEMORY) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Cached sum of `free_bytes` across live heaps in this pool.
    total_free: u64,
    /// Cached count of completely empty heaps (`free_bytes == HEAP`) in this pool.
    empty_count: usize,
    /// Transient OOM cooldown / retry epoch state (`#4620`).
    creation: HeapCreation,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: [Mutex<Pool>; KINDS] = [
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
    Mutex::new(Pool { heaps: Vec::new(), total_free: 0, empty_count: 0, creation: HeapCreation::ready() }),
];

/// Per-kind single-flight guard around `CreateHeap` so a thundering herd of
/// recording threads hitting an empty pool never creates 16 concurrent heaps
/// at once.
static CREATING: [Mutex<()>; KINDS] = [
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
    Mutex::new(()),
];

/// Bounded 2 s single-flight upload-heap growth coordinator (`01-vodka #677`),
/// preventing a stalled `CreateHeap(Upload)` or same-thread re-entry from hanging
/// title threads indefinitely (falling back to a committed buffer instead).
static UPLOAD_REFILL: crate::refill::Refill = crate::refill::Refill::new();
const UPLOAD_GROW_LIMIT: Duration = Duration::from_secs(2);

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Heaps released per `Kind` since startup (for `compact::tick` & RAM stats).
static GONE_BY_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Stage-0 read-only observability counter for live `Kind::CardPinned` heap bytes
/// across ALL pools (not solely `Pool::Copies`) and active placed piece bytes split
/// by pool (`[Copies, Bind, RayTracing, Other]`).
static CARD_PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
static CARD_PINNED_USED_BY_POOL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CardPinnedBreakdown {
    pub(crate) heap_bytes: u64,
    pub(crate) free_bytes: Option<u64>,
    pub(crate) copies_bytes: u64,
    pub(crate) bind_bytes: u64,
    pub(crate) rt_bytes: u64,
    pub(crate) other_bytes: u64,
}

#[inline]
const fn card_pinned_pool_slot(pool: crate::hostmem::Pool) -> usize {
    match pool {
        crate::hostmem::Pool::Copies => 0,
        crate::hostmem::Pool::Bind => 1,
        crate::hostmem::Pool::RayTracing => 2,
        _ => 3,
    }
}

#[inline]
fn note_card_pinned_piece_in(
    slots: &[AtomicU64; 4],
    kind: Kind,
    pool: crate::hostmem::Pool,
    len: u64,
    add: bool,
) {
    if kind != Kind::CardPinned {
        return;
    }
    let slot = &slots[card_pinned_pool_slot(pool)];
    if add {
        slot.fetch_add(len, Ordering::Relaxed);
    } else {
        slot.fetch_sub(len, Ordering::Relaxed);
    }
}

#[inline]
fn note_card_pinned_piece(kind: Kind, pool: crate::hostmem::Pool, len: u64, add: bool) {
    note_card_pinned_piece_in(&CARD_PINNED_USED_BY_POOL, kind, pool, len, add);
}

#[inline]
fn note_heap_gone(kind: usize, hs: u64) {
    GONE_BY_KIND[kind].fetch_add(1, Ordering::Relaxed);
    if kind == Kind::CardPinned as usize {
        CARD_PINNED_BYTES.fetch_sub(hs, Ordering::Relaxed);
    }
}

/// Snapshot of live `Kind::CardPinned` heap, free (`try_lock`, `None` if contended),
/// and per-pool active piece bytes (Stage-0 telemetry).
pub(crate) fn card_pinned_breakdown() -> CardPinnedBreakdown {
    let free_bytes = POOLS[Kind::CardPinned as usize]
        .try_lock()
        .ok()
        .map(|p| p.total_free);
    CardPinnedBreakdown {
        heap_bytes: CARD_PINNED_BYTES.load(Ordering::Relaxed),
        free_bytes,
        copies_bytes: CARD_PINNED_USED_BY_POOL[0].load(Ordering::Relaxed),
        bind_bytes: CARD_PINNED_USED_BY_POOL[1].load(Ordering::Relaxed),
        rt_bytes: CARD_PINNED_USED_BY_POOL[2].load(Ordering::Relaxed),
        other_bytes: CARD_PINNED_USED_BY_POOL[3].load(Ordering::Relaxed),
    }
}
static BURST_KEPT_BY_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static BURST_DROP_BY_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static PREWARM_HEADROOM_ALLOWED: AtomicU64 = AtomicU64::new(0);

fn pool(kind: usize) -> std::sync::MutexGuard<'static, Pool> {
    POOLS[kind].lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once make a heap each; one
/// that empties goes by the rule for empty heaps, as any other.
fn heap_desc(kind: Kind) -> D3D12_HEAP_DESC {
    let allow_flag = if matches!(kind, Kind::CardTexTilesBase | Kind::CardTexTilesFine) {
        D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES
    } else {
        D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS
    };
    D3D12_HEAP_DESC {
        SizeInBytes: heap_size(kind),
        Properties: match kind {
            Kind::Card
            | Kind::CardGeometry
            | Kind::CardTransient
            | Kind::CardPinned
            | Kind::CardTilesFixed
            | Kind::CardTexTilesBase
            | Kind::CardTexTilesFine
            | Kind::CardBlas => {
                D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }
            }
            Kind::CardUpload => crate::host::gpu_upload_heap_props(),
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: allow_flag | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED,
    }
}

fn prewarm_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(std::env::var("LARP_PREWARM_HEAPS").ok().as_deref(), Some("0" | "false" | "off"))
    })
}

/// Set once a D3D12 creation observes a removed/hung device (`47-clancy-larp`
/// `0a004a2`/`94a275f`/`d2b807e`): subsequent creations return `None` without
/// issuing further driver calls. Exposed as `pub(crate)` so `host.rs` and
/// `pipeline/host.rs` can delegate `host::lost()` / `host::creation_lost()`.
static DEVICE_LOST: AtomicBool = AtomicBool::new(false);

/// Whether a creation has already observed the host device removed.
#[inline]
pub(crate) fn device_lost() -> bool {
    DEVICE_LOST.load(Ordering::Acquire)
}

/// Latches the removed-device flag directly (e.g. from `host::fail`).
#[allow(dead_code)]
#[inline]
pub(crate) fn mark_device_lost() {
    DEVICE_LOST.store(true, Ordering::Release);
}

#[inline]
fn is_loss_code(code: HRESULT) -> bool {
    matches!(
        code,
        DXGI_ERROR_DEVICE_HUNG
            | DXGI_ERROR_DEVICE_REMOVED
            | DXGI_ERROR_DEVICE_RESET
            | DXGI_ERROR_DRIVER_INTERNAL_ERROR
    )
}

fn loss_of(e: &windows::core::Error, removed: impl FnOnce() -> windows::core::Result<()>) -> bool {
    let code = e.code();
    if code == DXGI_ERROR_DEVICE_REMOVED {
        return true;
    }
    match removed() {
        Ok(()) => false,
        Err(r) => is_loss_code(r.code()) || is_loss_code(code),
    }
}

/// Checks whether creation error `e` indicates a removed host device. On the
/// first loss, latches [`DEVICE_LOST`] and reports via `host::fail` on a
/// dedicated `larp-device-lost` thread (with inline fallback if thread spawn
/// fails per `47-clancy-larp d2b807e`). Out-of-memory on a healthy device
/// returns `false`.
pub(crate) fn creation_lost(e: &windows::core::Error, what: &str) -> bool {
    if device_lost() {
        return true;
    }
    let removed = || {
        crate::host::host_if_initialized().map_or(Ok(()), |host| {
            // SAFETY: plain query of the live device.
            unsafe { host.device.GetDeviceRemovedReason() }
        })
    };
    if !loss_of(e, removed) {
        return false;
    }
    if !DEVICE_LOST.swap(true, Ordering::AcqRel) {
        let text = format!("host GPU failure: {what} on a removed device: {e}");
        let inline = text.clone();
        if std::thread::Builder::new()
            .name("larp-device-lost".into())
            .spawn(move || crate::host::fail(format_args!("{text}")))
            .is_err()
        {
            crate::host::fail(format_args!("{inline}"));
        }
    }
    true
}

/// Per-kind bitmask of pools awaiting background `create_resident_heap` prewarm.
/// Off-thread `DestroyHeap` drops run on a dedicated `larp-heap-retire` thread so
/// slow WDDM destruction never delays urgent prewarm heap creation.
static WARM_MASK: AtomicU16 = AtomicU16::new(0);
static WARM_LOCK: Mutex<()> = Mutex::new(());
static WARM_WAKE: Condvar = Condvar::new();

struct RetiredHeap {
    heap: ID3D12Heap,
    place: crate::hostmem::Place,
    bytes: u64,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for RetiredHeap {}

static RETIRE: Mutex<VecDeque<RetiredHeap>> = Mutex::new(VecDeque::new());
static RETIRE_WAKE: Condvar = Condvar::new();
/// Active depth of synchronous OOM retirement flushes (`278bccfa`); while > 0,
/// `larp-heap-retire` drops without pacing pauses and new card retirements
/// bypass deferral so the single OOM retry sees freed VRAM immediately.
static RETIRE_FLUSH_DEPTH: AtomicU32 = AtomicU32::new(0);

fn kind_from_index(i: usize) -> Option<Kind> {
    match i {
        0 => Some(Kind::Card),
        1 => Some(Kind::Upload),
        2 => Some(Kind::ReadBack),
        3 => Some(Kind::Shared),
        4 => Some(Kind::CardGeometry),
        5 => Some(Kind::CardTransient),
        6 => Some(Kind::CardPinned),
        7 => Some(Kind::CardUpload),
        8 => Some(Kind::CardTilesFixed),
        9 => Some(Kind::CardTexTilesBase),
        10 => Some(Kind::CardTexTilesFine),
        11 => Some(Kind::CardBlas),
        _ => None,
    }
}

#[inline]
fn warm_threshold(kind: Kind) -> u64 {
    let hs = heap_size(kind);
    match kind {
        // Upload heaps are 64 MiB while `pieces.rs` cuts 32 MiB upload rings:
        // prewarm as soon as no single heap has strictly > 32 MiB left so a
        // full 32 MiB slot still sits ready while the next 64 MiB heap builds.
        Kind::Upload => MOST + STEP,
        // Geometry streams 4 MiB chunks in sudden zone-teleport bursts: start
        // background `CreateHeap(32 MiB)` once no active heap has >= 24 MiB
        // free (6 chunks of runway while the 35 ms driver CreateHeap completes).
        Kind::CardGeometry => (hs * 3) / 4,
        // Long-lived pinned small buffers fill gradually; lazily prewarm a single
        // 32 MiB spare only once no active heap has >= 8 MiB free (retired after
        // `IDLE_MS` if unused -> 0 MiB steady-state VRAM cost).
        Kind::CardPinned => hs / 4,
        // For other 32 MiB card/PC pools, prewarm once no active heap has >= 16 MiB free.
        _ => hs / 2,
    }
}

/// System-memory (`Upload`/`ReadBack`/`Shared`) spare heap limit under live OS
/// commit & physical RAM pressure (`54-opex a3646e6`, `02-larpcity`):
/// returns `0` under `CommitPressure::Critical` (or `< 2560 MiB` commit headroom
/// or `< 1 GiB` available RAM) so ALL empty `ReadBack`/`Shared`/`Upload` spares
/// retire off-lock immediately.
const PC_CRITICAL_COMMIT_FLOOR: u64 = 2_560 << 20;
const PC_CRITICAL_RAM_FLOOR: u64 = 1 << 30;
/// Hard floor below which even the single recycle-only `64 MiB` `Upload` spare
/// (`0 MiB` VRAM) drains to `0` (`BNT-102`). Speculative prewarming stays
/// strictly gated by `pc_spare_limit() > 0`.
const UPLOAD_HARD_COMMIT_FLOOR: u64 = 512 << 20;
const UPLOAD_HARD_RAM_FLOOR: u64 = 512 << 20;
static LOW_RAM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Shared low-RAM flag updated by `crate::ram::tick` (`01-vodka f1a64c91`).
#[inline]
pub(crate) fn low_ram() -> bool {
    LOW_RAM.load(Ordering::Relaxed)
}

pub(crate) fn set_low_ram(low: bool) {
    LOW_RAM.store(low, Ordering::Relaxed);
}

#[inline]
const fn pc_spare_limit_for(
    commit: crate::commit_pressure::CommitPressure,
    commit_headroom: Option<u64>,
    avail_ram: Option<u64>,
) -> usize {
    if matches!(commit, crate::commit_pressure::CommitPressure::Critical) {
        return 0;
    }
    if let Some(c) = commit_headroom
        && c < PC_CRITICAL_COMMIT_FLOOR
    {
        return 0;
    }
    if let Some(r) = avail_ram
        && r < PC_CRITICAL_RAM_FLOOR
    {
        return 0;
    }
    1
}

#[inline]
fn pc_commit_headroom() -> Option<u64> {
    let raw = crate::host::system_commit().map(|(used, limit)| limit.saturating_sub(used));
    crate::commit_pressure::usable_headroom_bytes(raw)
}

#[inline]
fn pc_spare_limit() -> usize {
    let commit = crate::commit_pressure::current();
    let headroom = pc_commit_headroom();
    let avail_ram = crate::host::available_physical_ram();
    pc_spare_limit_for(commit, headroom, avail_ram)
}

/// Recycle-only `Kind::Upload` spare floor (`BNT-102`): keeps at most `1`
/// already-allocated `64 MiB` `Upload` heap (`0 MiB` VRAM) during non-OOM
/// focused pressure dips while `>= 512 MiB` commit headroom and RAM remain,
/// dropping immediately to `0` on `is_oom`, `!focused`, unknown probes, or
/// `< 512 MiB` commit/RAM.
#[inline]
const fn upload_recycle_limit_for(
    is_oom: bool,
    focused: bool,
    pc_limit: usize,
    commit_headroom: Option<u64>,
    avail_ram: Option<u64>,
) -> usize {
    if is_oom || !focused {
        return 0;
    }
    if pc_limit > 0 {
        return pc_limit;
    }
    match (commit_headroom, avail_ram) {
        (Some(c), Some(r)) if c >= UPLOAD_HARD_COMMIT_FLOOR && r >= UPLOAD_HARD_RAM_FLOOR => 1,
        _ => 0,
    }
}

/// Recycle-only `Kind::CardGeometry` (`<= 4 MiB`) spare floor (`BNT-102` idiom):
/// retains at most `1` already-allocated `4 MiB` geometry chunk heap during
/// non-OOM focused pressure dips while `!Critical` and `>= 512 MiB` commit/RAM
/// remain, eliminating back-to-back `25..84 ms` `CreateHeap(0x400000)` stalls
/// (`Laptop-970M` `180404`: `16/16` `create_heap_src`, `674 ms`). Drops strictly
/// to `0` on `is_oom`, `!focused`, `> 4 MiB` heaps, `CommitPressure::Critical`,
/// unknown probes, or `< 512 MiB` commit/RAM. Never enables speculative prewarm.
#[inline]
const fn geom_recycle_limit_for(
    hs: u64,
    is_oom: bool,
    focused: bool,
    commit: crate::commit_pressure::CommitPressure,
    commit_headroom: Option<u64>,
    avail_ram: Option<u64>,
) -> usize {
    if hs > FIXED_TILE_HEAP
        || is_oom
        || !focused
        || matches!(commit, crate::commit_pressure::CommitPressure::Critical)
    {
        return 0;
    }
    match (commit_headroom, avail_ram) {
        (Some(c), Some(r)) if c >= UPLOAD_HARD_COMMIT_FLOOR && r >= UPLOAD_HARD_RAM_FLOOR => 1,
        _ => 0,
    }
}

#[inline]
const fn effective_pc_limit_for_kind(
    kind: usize,
    pc_limit: usize,
    upload_recycle_limit: usize,
) -> usize {
    if kind == Kind::Upload as usize {
        upload_recycle_limit
    } else {
        pc_limit
    }
}

#[inline]
const fn calm_upload_for(
    fix_on: bool,
    kind: usize,
    low_ram: bool,
    commit: crate::commit_pressure::CommitPressure,
    commit_headroom: Option<u64>,
    avail_ram: Option<u64>,
) -> bool {
    if !fix_on || kind != Kind::Upload as usize || low_ram {
        return false;
    }
    if !matches!(commit, crate::commit_pressure::CommitPressure::Normal) {
        return false;
    }
    let commit_ok = match commit_headroom {
        Some(c) => c >= CALM_UPLOAD_HEADROOM_FLOOR,
        None => false,
    };
    let ram_ok = match avail_ram {
        Some(r) => r >= CALM_UPLOAD_HEADROOM_FLOOR,
        None => false,
    };
    commit_ok && ram_ok
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UploadWarmBusyAction {
    Drop,
    WaitAndRetry,
}

#[inline]
const fn upload_warm_busy_action(
    fix_on: bool,
    needs_warm: bool,
    retries_used: u32,
) -> UploadWarmBusyAction {
    if fix_on && needs_warm && retries_used < UPLOAD_WARM_MAX_RETRIES {
        UploadWarmBusyAction::WaitAndRetry
    } else {
        UploadWarmBusyAction::Drop
    }
}

fn upload_needs_warm_now(hs: u64) -> bool {
    let pc_limit = pc_spare_limit();
    if device_lost() || pc_limit == 0 {
        return false;
    }
    let target_spares = effective_pc_spare_cap(
        Kind::Upload as usize,
        spare_cap_for(Kind::Upload as usize, false, false),
        pc_limit,
        crate::cardmem::over_target(),
    );
    let pool = pool(Kind::Upload as usize);
    pool_needs_warm(&pool, Kind::Upload, hs, target_spares)
}

/// Effective spare cap for `kind` including critical OS commit/RAM pressure
/// (`54-opex a3646e6`) and over-target PC `ReadBack`/`Shared` trimming
/// (`52-larp-on-arc 65eebacb`).
#[inline]
const fn effective_pc_spare_cap(
    kind: usize,
    base: usize,
    pc_limit: usize,
    card_over_target: bool,
) -> usize {
    if is_card_idx(kind) {
        return base;
    }
    if pc_limit == 0 {
        return 0;
    }
    // Under card VRAM target overshoot, retire empty `ReadBack`/`Shared` PC
    // spares too (even on low-VRAM cards) while leaving `Upload` ring spares warm.
    if card_over_target && matches!(kind, 2 | 3) {
        return 0;
    }
    base
}

#[inline]
const fn spare_cap_for(kind: usize, card_pressure: bool, tight_vram: bool) -> usize {
    match kind {
        // Under VRAM budget pressure, drop all empty card spares immediately;
        // otherwise keep 2 spares for `CardGeometry` while VRAM headroom is
        // ample (<88% target) to absorb teleport bursts without 67 ms back-to-back
        // CreateHeap stalls, tapering to 1 spare at >=88% / low-VRAM GPUs.
        4 => if card_pressure { 0 } else if tight_vram { 1 } else { 2 },
        0 | 5 => if card_pressure { 0 } else { 1 },
        // `CardPinned` (lazy <8 MiB spare, retired after IDLE_MS), ReBAR
        // `CardUpload`, and virtual mip texture tile pools (`CardTexTilesBase` /
        // `CardTexTilesFine`) keep 1 spare when VRAM headroom is ample (<88%),
        // 0 when tight or under pressure so empty fine-mip heaps return cleanly to DXGI.
        6 | 7 | 9 | 10 | 11 => if card_pressure || tight_vram { 0 } else { 1 },
        // Small 4 MiB RT heap pool (`CardTilesFixed`, `W22C-6` `#1422`).
        8 => if card_pressure || tight_vram { 0 } else { RAYS_SPARES },
        // Upload (64 MiB PC RAM) keeps 2 empty spares during active bursts
        // (128 MiB = 4 x 32 MiB upload rings, 0 MiB VRAM) so world-entry and
        // teleport bursts never hit a 51 ms synchronous `CreateHeap(64 MiB)`.
        // Idle `trim_idle` keeps 2 while `upload_calm` holds, else tapers to 1 after `IDLE_MS`.
        1 => 2,
        // Other PC pools keep 1 empty spare.
        _ => 1,
    }
}

#[inline]
const fn trim_idle_cap_for(
    kind: usize,
    card_pressure: bool,
    tight_vram: bool,
    calm_vram: bool,
    upload_calm: bool,
) -> usize {
    match kind {
        // Keep 2 warm 64 MiB `Upload` spares (128 MiB PC RAM, 0 MiB VRAM) while
        // `LARP_UPLOAD_WARM_FIX` is ON and host RAM/commit headroom are calm
        // (`!LOW_RAM`, `CommitPressure::Normal`, `>= 4 GiB` headroom & RAM);
        // taper immediately back to 1 under `LOW_RAM`, pressure, or kill-switch OFF.
        1 => if upload_calm { 2 } else { 1 },
        // Retain 1 warm 32 MiB `CardPinned` spare while VRAM is comfortably calm
        // (<82% target) so BLAS slab waves don't drop & synchronously `CreateHeap`,
        // tapering immediately back to 0 once VRAM crosses 82% or enters pressure.
        6 | 11 => if !card_pressure && !tight_vram && calm_vram { 1 } else { 0 },
        _ => spare_cap_for(kind, card_pressure, tight_vram),
    }
}

/// Effective `(spare_cap, idle_class)` for `offer_idle_pc_spares`.
/// Keeps calm `Upload` spares up to `2` for `IDLE_MS_CALM_UPLOAD` (8 s) when
/// `LARP_UPLOAD_WARM_FIX` is ON with ample RAM & commit headroom, while
/// preserving strict `pc_limit` (`1`, or `0` under critical pressure) and
/// `IDLE_MS` (2.5 s) for `ReadBack`/`Shared` and any pressured or `LOW_RAM` host.
#[inline]
const fn offer_idle_policy_for(kind: usize, pc_limit: usize, upload_calm: bool) -> (usize, IdleClass) {
    if kind == Kind::Upload as usize && pc_limit > 0 && upload_calm {
        (2, IdleClass::CalmUpload)
    } else {
        (pc_limit, IdleClass::Standard)
    }
}

/// Preserves at least 1 empty card spare while heap creation is cooling down,
/// retrying, or permanently refused (`41-allan 79d1f0b` / `hodenbaer` VODKA #1541).
#[inline]
const fn spare_cap_with_cooldown(kind: usize, base: usize, creation_ready: bool) -> usize {
    if is_card_idx(kind) && !creation_ready && base < 1 {
        1
    } else {
        base
    }
}

#[inline]
fn tight_card_vram(kind: usize) -> bool {
    is_card_idx(kind)
        && (crate::cardmem::low_vram() || crate::cardmem::used_target_percent().is_some_and(|pct| pct >= 88))
}

#[inline]
const fn calm_card_vram_for(kind: usize, low_vram: bool, used_pct: Option<u32>) -> bool {
    match used_pct {
        Some(pct) => is_card_idx(kind) && !low_vram && pct < CALM_CARD_VRAM_PERCENT,
        None => false,
    }
}

#[inline]
fn calm_card_vram(kind: usize) -> bool {
    calm_card_vram_for(kind, crate::cardmem::low_vram(), crate::cardmem::used_target_percent())
}

#[inline]
fn pool_needs_warm(pool: &Pool, kind: Kind, hs: u64, target_spares: usize) -> bool {
    if !pool.creation.is_ready() || target_spares == 0 || pool.empty_count >= target_spares {
        return false;
    }
    if pool.empty_count + 1 < target_spares {
        return true;
    }
    let max_active_free = pool
        .heaps
        .iter()
        .flatten()
        .filter(|h| !h.empty(hs))
        .map(|h| h.free_bytes)
        .max()
        .unwrap_or(0);
    max_active_free < warm_threshold(kind)
}

/// Reserve at least 64 MiB below hard DXGI budget before retaining the single
/// empty `CardTransient` spare (`16 MiB` on `<= 8.5 GiB` DXR GPUs), avoiding
/// repeated `19..52 ms` `CreateHeap(16 MiB)` stalls when `used` hovers at
/// `92..105%` of `target` while still staying safely below budget.
const CARD_TRANSIENT_SPARE_HEADROOM_BYTES: u64 = 64 << 20;

#[inline]
const fn card_transient_has_headroom_for(used: u64, hs: u64, budget: u64) -> bool {
    budget > 0 && used.saturating_add(hs).saturating_add(CARD_TRANSIENT_SPARE_HEADROOM_BYTES) <= budget
}

#[inline]
fn card_transient_has_headroom(hs: u64) -> bool {
    crate::cardmem::cached_figures()
        .is_some_and(|f| card_transient_has_headroom_for(f.used, hs, f.budget))
}

/// Live hard-budget headroom check (`used + hs + 64 MiB <= budget`) for card pools
/// that retain 1 tiny spare on `< 10 GiB` GPUs (`CardTransient`, and `CardTilesFixed`
/// when `!ultra_low_vram`, keeping `3–4 GB` Maxwell/GTX 1650 strictly at `0`).
#[inline]
fn card_pool_has_headroom(kind: usize, hs: u64) -> bool {
    match kind {
        x if x == Kind::CardTransient as usize => card_transient_has_headroom(hs),
        x if x == Kind::CardTilesFixed as usize => {
            !heap_tier().ultra_low_vram && card_transient_has_headroom(hs)
        }
        _ => false,
    }
}

/// Effective spare cap honoring the single live-headroom `CardTilesFixed` spare
/// on non-`ultra_low_vram` tight/`low_vram()` GPUs (`BNT-180`).
#[inline]
const fn effective_card_spare_cap(
    kind: usize,
    card_pressure: bool,
    tight_vram: bool,
    headroom_ok: bool,
) -> usize {
    if kind == Kind::CardTilesFixed as usize && !card_pressure && tight_vram && headroom_ok {
        return 1;
    }
    spare_cap_for(kind, card_pressure, tight_vram)
}

/// Non-OOM over-budget grace window (`2_000 ms`, strictly under `IDLE_MS = 2_500`):
/// retains already-allocated recycle caps across brief DXGI `used > budget`
/// excursions on focused, non-critical hosts so `8 GB` DXR `4K` avoids repeated
/// urgent drains and synchronous WDDM `CreateHeap` convoys without altering
/// `<= 4.5 GiB` Maxwell or `> 8.5 GiB` GPUs.
pub(crate) const OVER_BUDGET_GRACE_MS: u64 = 2_000;

/// Single lock-free monotonic timestamp (`started_ms + 1`) when DXGI first
/// reported `used > budget`, or `0` while `used <= budget` (shared with `texheap`).
static OVER_BUDGET_SINCE_MS: AtomicU64 = AtomicU64::new(0);

/// Advances an `OVER_BUDGET_SINCE_MS` atomic (`0` = at/below budget, `>= 1` =
/// `started_ms + 1`) and returns continuous over-budget duration in ms.
#[inline]
fn step_over_budget_ms(since: &AtomicU64, over_budget: bool, now_ms: u64) -> u64 {
    if !over_budget {
        if since.load(Ordering::Relaxed) != 0 {
            since.store(0, Ordering::Release);
        }
        return 0;
    }
    let encoded = now_ms.saturating_add(1);
    let prev = since.load(Ordering::Acquire);
    if prev != 0 {
        return encoded.saturating_sub(prev);
    }
    match since.compare_exchange(0, encoded, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) | Err(0) => 0,
        Err(actual) => encoded.saturating_sub(actual),
    }
}

/// Updates and returns the current continuous DXGI `used > budget` duration in ms.
/// Reuses `cardmem::cached_figures()` (which already reflects `BudgetHold` from `S-10`).
#[inline]
pub(crate) fn observe_over_budget_ms(now_ms: u64) -> u64 {
    let over = crate::cardmem::cached_figures().is_some_and(|f| f.over_budget());
    step_over_budget_ms(&OVER_BUDGET_SINCE_MS, over, now_ms)
}

/// Pure non-OOM over-budget grace predicate shared by `heaps` and `texheap`.
/// Immediately returns `false` on true OOM, `CommitPressure::Critical`,
/// `device_lost`, unfocused window, or once `over_budget_ms >= OVER_BUDGET_GRACE_MS`.
#[inline]
pub(crate) const fn over_budget_grace_active(
    is_oom: bool,
    focused: bool,
    commit_critical: bool,
    device_lost: bool,
    over_budget_ms: u64,
) -> bool {
    !is_oom
        && focused
        && !commit_critical
        && !device_lost
        && over_budget_ms < OVER_BUDGET_GRACE_MS
}

/// Pure recycle-only budget gate for [`burst_recycle_cap_for`]:
/// - Fails closed (`false`) when DXGI budget is unknown (`!budget_known`).
/// - Immediately drops to `false` on true OOM, `CommitPressure::Critical`,
///   `device_lost`, or unfocused window.
/// - Permits retaining already-allocated burst heaps while `used <= budget`
///   OR during the non-OOM `2_000 ms` grace window (`over_budget_ms < 2_000`).
/// Never gates speculative prewarming (`start_warmer`/`request_warm`).
#[inline]
const fn recycle_budget_allows(
    budget_known: bool,
    below_budget: bool,
    is_oom: bool,
    focused: bool,
    commit_critical: bool,
    device_lost: bool,
    over_budget_ms: u64,
) -> bool {
    if !budget_known || is_oom || commit_critical || device_lost || !focused {
        return false;
    }
    below_budget || over_budget_ms < OVER_BUDGET_GRACE_MS
}

#[inline]
fn recycle_budget_allows_now(now_ms: u64, is_oom: bool, focused: bool) -> (bool, bool) {
    let figs = crate::cardmem::cached_figures();
    let budget_known = figs.is_some_and(|f| f.budget > 0);
    let below_budget = figs.is_some_and(|f| f.budget > 0 && f.used <= f.budget);
    let over_budget = figs.is_some_and(|f| f.over_budget());
    let over_budget_ms = step_over_budget_ms(&OVER_BUDGET_SINCE_MS, over_budget, now_ms);
    let commit_critical =
        crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical;
    let allowed = recycle_budget_allows(
        budget_known,
        below_budget,
        is_oom,
        focused,
        commit_critical,
        device_lost(),
        over_budget_ms,
    );
    (below_budget, allowed)
}

#[inline]
fn is_heaps_vram_short() -> bool {
    if crate::commit_pressure::current() >= crate::commit_pressure::CommitPressure::Critical
        || device_lost()
    {
        return true;
    }
    observe_over_budget_ms(crate::host::now_ms()) >= OVER_BUDGET_GRACE_MS
}

/// Bounded recycle-only retention cap for already-allocated empty heaps on
/// `4.5..=8.5 GiB` (`tier.tight_vram && !ultra_low_vram`) cards and `> 8.5 GiB`
/// cards hovering at `>= 88%` target (`tight_card_vram`, e.g. 16 GB 4K HW-RT
/// `BNT-084`) while below hard DXGI budget or within the non-OOM `2_000 ms`
/// over-budget grace window. Caps worst-case empty retention to `<= 28 MiB`
/// (`16 + 8 + 4 MiB`) on 8 GB and `<= 68 MiB` (`32 + 32 + 4 MiB`) on `12..16 GB`,
/// retiring after `IDLE_MS` (2.5 s) or immediately on `is_oom`,
/// `CommitPressure::Critical`, `device_lost`, unfocused, or `over_budget_ms >= 2_000`.
/// `3 GB` Maxwell (`ultra_low_vram`) and calm `< 88%` `> 8.5 GiB` GPUs stay at `0`.
#[inline]
const fn burst_recycle_cap_for(
    kind: usize,
    hs: u64,
    ultra_low_vram: bool,
    tight_vram: bool,
    focused: bool,
    below_budget: bool,
) -> usize {
    if ultra_low_vram || !tight_vram || !focused || !below_budget {
        return 0;
    }
    match kind {
        5 => 1,
        6 => if hs <= (4 << 20) { 2 } else { 1 },
        8 => if hs <= (1 << 20) { 4 } else { 1 },
        11 => 1,
        _ => 0,
    }
}

/// Pure keep count for [`drain_empty_heaps_now`]: drains to `0` on OOM or
/// non-`Upload` PC pools, preserves `upload_keep` (<= 1 recycle-only spare) for
/// `Kind::Upload` during non-OOM pressure while `>= 512 MiB` commit/RAM remain,
/// and honors [`burst_recycle_cap_for`] for card pools during soft grace.
#[inline]
const fn drain_empty_keep_for(
    kind: usize,
    hs: u64,
    is_oom: bool,
    ultra_low_vram: bool,
    tight_vram: bool,
    focused: bool,
    recycle_budget_ok: bool,
    upload_keep: usize,
) -> usize {
    if is_oom {
        0
    } else if kind == Kind::Upload as usize {
        upload_keep
    } else if !is_card_idx(kind) {
        0
    } else {
        burst_recycle_cap_for(kind, hs, ultra_low_vram, tight_vram, focused, recycle_budget_ok)
    }
}

/// Pure keep count for [`trim_empty_over_budget`]: honors [`burst_recycle_cap_for`]
/// during below-budget / non-OOM `2_000 ms` grace and `spare_cap_with_cooldown`.
#[inline]
const fn trim_empty_over_budget_keep_for(
    kind: usize,
    hs: u64,
    ultra_low_vram: bool,
    tight_vram: bool,
    focused: bool,
    recycle_budget_ok: bool,
    creation_ready: bool,
) -> usize {
    let burst_keep =
        burst_recycle_cap_for(kind, hs, ultra_low_vram, tight_vram, focused, recycle_budget_ok);
    spare_cap_with_cooldown(kind, burst_keep, creation_ready)
}

/// Allows `larp-heap-warm` to prewarm the single `CardTransient` (or non-ultra-low
/// `CardTilesFixed`, `BNT-180`) spare while `used + hs + 64 MiB <= budget`, instead
/// of blocking it unconditionally on `cardmem::may_grow(hs)` (`used <= 90% budget`),
/// which is `false` on 100% of `8 GB` `4K` looks. All other card pools stay strictly
/// gated by `may_grow`. Callers pass `headroom_ok = false` for `CardTilesFixed` on
/// `ultra_low_vram` (`<= 4.5 GiB`) GPUs.
#[inline]
const fn may_prewarm_card_for(kind: usize, may_grow: bool, transient_headroom: bool) -> bool {
    may_grow
        || ((kind == Kind::CardTransient as usize || kind == Kind::CardTilesFixed as usize)
            && transient_headroom)
}

#[inline]
const fn release_now_with_burst(
    kind: usize,
    empty_count: usize,
    spare_cap: usize,
    burst_cap: usize,
    pressure: bool,
    calm_vram: bool,
) -> bool {
    if burst_cap > 0 && empty_count <= burst_cap {
        return false;
    }
    should_release_immediately(kind, empty_count, spare_cap, pressure, calm_vram)
}

#[inline]
const fn trim_idle_slot_pressure(pressure: bool, empty_count: usize, burst_cap: usize) -> bool {
    pressure && empty_count > burst_cap
}

#[inline]
const fn card_pressure_for(
    kind: usize,
    urgent_trim: bool,
    low_vram: bool,
    over_target: bool,
    settling: bool,
    used_ge_92: bool,
    transient_headroom: bool,
) -> bool {
    if !is_card_idx(kind) || !(urgent_trim || low_vram || over_target || settling || used_ge_92) {
        return false;
    }
    if kind == Kind::CardTransient as usize || kind == Kind::CardTilesFixed as usize {
        // `cardmem::low_vram()` is a static `< 10 GiB` tier flag, so gate the single
        // `CardTransient` / `CardTilesFixed` (non-`ultra_low_vram`, `BNT-180`) spare on
        // live headroom (`>= 64 MiB` below DXGI budget), `urgent_trim`, and `settling`
        // rather than disabling it permanently on 8 GB GPUs.
        urgent_trim || settling || !transient_headroom
    } else {
        true
    }
}

const RETIRE_URGENT_QUEUE_DEPTH: usize = 32;
const RETIRE_MAX_PAUSE: Duration = Duration::from_millis(2);

/// Driver-yield pause between individual off-thread `ID3D12Heap::drop` calls on
/// `larp-heap-retire` (`WL-A09` / `09-darner e2781bed`): yields the WDDM kernel
/// lock to foreground `CreateHeap` unless the queue is empty, an OOM flush is
/// active, or VRAM is short with deep backlog (`waiting > 32`).
#[inline]
fn retire_dealloc_pause(took: Duration, waiting: usize, vram_short: bool, flushing: bool) -> Duration {
    if flushing || waiting == 0 || (vram_short && waiting > RETIRE_URGENT_QUEUE_DEPTH) {
        Duration::ZERO
    } else {
        took.min(RETIRE_MAX_PAUSE)
    }
}

/// Drains matching queued retirements from `q` (all when `include_pc`, or only
/// card entries when `!include_pc`), preserving FIFO order for retained entries.
fn drain_retired_matching<T>(
    q: &mut VecDeque<T>,
    include_pc: bool,
    is_card: impl Fn(&T) -> bool,
) -> Vec<T> {
    if include_pc {
        return q.drain(..).collect();
    }
    let mut matched = Vec::new();
    let mut kept = VecDeque::new();
    while let Some(item) = q.pop_front() {
        if is_card(&item) {
            matched.push(item);
        } else {
            kept.push_back(item);
        }
    }
    *q = kept;
    matched
}

fn start_retirer() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("larp-heap-retire".into()).spawn(|| {
            #[cfg(windows)]
            // SAFETY: lowers only this background heap-retirement thread's priority.
            unsafe {
                use windows::Win32::System::Threading::{
                    GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                };
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            loop {
                let (item, waiting) = {
                    let mut q = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(one) = q.pop_front() {
                            break (one, q.len());
                        }
                        q = RETIRE_WAKE.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let RetiredHeap { heap, place, bytes } = item;
                let began = Instant::now();
                drop(heap);
                crate::hostmem::heap_of_pieces_gone(place, bytes);
                COUNT[3].fetch_add(1, Ordering::Relaxed);
                let pause = retire_dealloc_pause(
                    began.elapsed(),
                    waiting,
                    is_heaps_vram_short(),
                    RETIRE_FLUSH_DEPTH.load(Ordering::Acquire) > 0,
                );
                if !pause.is_zero() {
                    std::thread::sleep(pause);
                }
            }
        });
    });
}

fn start_warmer() {
    static STARTED: Once = Once::new();
    if !prewarm_enabled() {
        return;
    }
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("larp-heap-warm".into()).spawn(|| {
            // Keep default NORMAL priority: this thread sleeps on a condvar 99.99%
            // of the time and only wakes to asynchronously CreateHeap before a
            // foreground render/submit thread runs out of runway. DestroyHeap drops
            // run on the dedicated `larp-heap-retire` thread so they never block here.
            let mut upload_retry: Option<(Instant, u32)> = None;
            loop {
                let mask = {
                    let mut g = WARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        let mut m = WARM_MASK.swap(0, Ordering::AcqRel);
                        if let Some((deadline, _)) = upload_retry
                            && Instant::now() >= deadline
                        {
                            m |= 1u16 << (Kind::Upload as u16);
                        }
                        if m != 0 {
                            break m;
                        }
                        if let Some((deadline, _)) = upload_retry {
                            let wait = deadline.saturating_duration_since(Instant::now());
                            let (g2, _) = WARM_WAKE.wait_timeout(g, wait).unwrap_or_else(|e| e.into_inner());
                            g = g2;
                        } else {
                            g = WARM_WAKE.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                };
                let Some(host) = crate::host::host() else { continue };
                for idx in 0..KINDS {
                    if mask & (1u16 << idx) == 0 {
                        continue;
                    }
                    let Some(kind) = kind_from_index(idx) else { continue };
                    let hs = heap_size(kind);
                    // Don't compete with a foreground CreateHeap of the same kind,
                    // except bounded retry for `Upload` when a spare is still needed.
                    let mut upload_retried = false;
                    let _upload_permit = if kind == Kind::Upload {
                        if let Some(p) = UPLOAD_REFILL.begin(Duration::ZERO) {
                            upload_retry = None;
                            Some(p)
                        } else {
                            let fix_on = upload_warm_fix_enabled();
                            let needs_warm = fix_on && upload_needs_warm_now(hs);
                            let retries_used = upload_retry.map_or(0, |(_, n)| n);
                            match upload_warm_busy_action(fix_on, needs_warm, retries_used) {
                                UploadWarmBusyAction::Drop => {
                                    upload_retry = None;
                                    continue;
                                }
                                UploadWarmBusyAction::WaitAndRetry => {
                                    note_upload_warm_retry();
                                    upload_retried = true;
                                    if let Some(p) = UPLOAD_REFILL.begin(UPLOAD_WARM_RETRY_WAIT) {
                                        upload_retry = None;
                                        Some(p)
                                    } else {
                                        if upload_needs_warm_now(hs) && retries_used + 1 < UPLOAD_WARM_MAX_RETRIES {
                                            upload_retry = Some((
                                                Instant::now() + UPLOAD_WARM_RETRY_WAIT,
                                                retries_used + 1,
                                            ));
                                        } else {
                                            upload_retry = None;
                                        }
                                        continue;
                                    }
                                }
                            }
                        }
                    } else {
                        None
                    };
                    let _creating = if kind == Kind::Upload {
                        None
                    } else {
                        let Ok(g) = CREATING[idx].try_lock() else { continue };
                        Some(g)
                    };
                    loop {
                        let transient_headroom = card_pool_has_headroom(idx, hs);
                        let card_pressure = card_pressure_for(
                            idx,
                            false,
                            crate::cardmem::low_vram(),
                            crate::cardmem::over_target(),
                            crate::cardmem::settling(),
                            false,
                            transient_headroom,
                        );
                        let tight = tight_card_vram(idx);
                        let target_spares = effective_pc_spare_cap(
                            idx,
                            effective_card_spare_cap(idx, card_pressure, tight, transient_headroom),
                            if kind.is_card() { 1 } else { pc_spare_limit() },
                            crate::cardmem::over_target(),
                        );
                        if target_spares == 0 {
                            break;
                        }
                        // Never overshoot the card's VRAM budget by speculatively prewarming Card heaps;
                        // `CardTransient` / non-ultra-low `CardTilesFixed` use their 64 MiB hard-budget headroom guard.
                        let may_grow = !kind.is_card() || crate::cardmem::may_grow(hs);
                        if kind.is_card() && !may_prewarm_card_for(idx, may_grow, transient_headroom) {
                            break;
                        }
                        if matches!(kind, Kind::CardTransient | Kind::CardTilesFixed)
                            && !may_grow
                            && transient_headroom
                        {
                            PREWARM_HEADROOM_ALLOWED.fetch_add(1, Ordering::Relaxed);
                        }
                        // Re-check under the per-kind pool lock before allocating.
                        let need = {
                            let pool = pool(idx);
                            pool_needs_warm(&pool, kind, hs, target_spares)
                        };
                        if !need {
                            break;
                        }
                        if device_lost() {
                            break;
                        }
                        let desc = heap_desc(kind);
                        // Runs off the critical path (POOLS not held), pre-warming WDDM residency
                        // via `EnqueueMakeResident` before entering the spare pool.
                        let prio = residency_priority(kind);
                        let heap = match crate::residency::create_resident_heap(
                            &host.device,
                            &desc,
                            (prio != crate::residency::Priority::Normal).then_some(prio),
                        ) {
                            Ok(h) => h,
                            Err(e) => {
                                let _ = creation_lost(&e, "a prewarmed heap's creation");
                                break;
                            }
                        };
                        crate::made::at("heap of placed buffers (prewarmed)", hs);
                        crate::hostmem::heap_of_pieces(kind.place(), hs);
                        crate::host::name(&heap, || "a prewarmed heap of placed buffers".into());
                        let mut free = BTreeMap::new();
                        free.insert(0, hs);
                        let entry = Heap {
                            heap,
                            free,
                            free_bytes: hs,
                            empty_since: Some(crate::host::now_ms()),
                            cold_demoted: false,
                        };
                        if kind == Kind::CardPinned {
                            CARD_PINNED_BYTES.fetch_add(hs, Ordering::Relaxed);
                        }
                        let mut pool = pool(idx);
                        match pool.heaps.iter().position(Option::is_none) {
                            Some(i) => pool.heaps[i] = Some(entry),
                            None => pool.heaps.push(Some(entry)),
                        }
                        pool.total_free += hs;
                        pool.empty_count += 1;
                        drop(pool);
                        if kind == Kind::Upload {
                            note_upload_warm_filled(upload_retried);
                        }
                    }
                    drop(_creating);
                    drop(_upload_permit);
                }
            }
        });
    });
}

#[inline]
const fn should_bypass_heap_deferral(
    is_card: bool,
    force_sync: bool,
    flush_active: bool,
    vram_short: bool,
) -> bool {
    force_sync || (is_card && (flush_active || vram_short))
}

fn finish_retire_heap(item: RetiredHeap, force_sync: bool) {
    let RetiredHeap { heap, place, bytes } = item;
    let is_card = matches!(place, crate::hostmem::Place::Card);
    let flush_active = RETIRE_FLUSH_DEPTH.load(Ordering::Acquire) > 0;
    let vram_short = is_card && is_heaps_vram_short();
    if should_bypass_heap_deferral(is_card, force_sync, flush_active, vram_short) {
        drop(heap);
        crate::hostmem::heap_of_pieces_gone(place, bytes);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        return;
    }
    if !prewarm_enabled() {
        crate::hostmem::heap_of_pieces_gone(place, bytes);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        // Even with `LARP_PREWARM_HEAPS=0`, route final `ID3D12Heap::Release`
        // (`DestroyHeap`) off-thread via `host::reap_now` so `larp-submit` /
        // `larp-land` never stall synchronously on WDDM heap teardown.
        crate::host::reap_now(0, heap);
        return;
    }
    start_retirer();
    let mut q = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
    let was_empty = q.is_empty();
    q.push_back(RetiredHeap { heap, place, bytes });
    if was_empty {
        RETIRE_WAKE.notify_one();
    }
}

struct SafeRetiredHeap {
    inner: Option<RetiredHeap>,
    force_sync: bool,
}

impl Drop for SafeRetiredHeap {
    fn drop(&mut self) {
        if let Some(item) = self.inner.take() {
            finish_retire_heap(item, self.force_sync);
        }
    }
}

fn retire_heap_with_bypass(
    heap: ID3D12Heap,
    place: crate::hostmem::Place,
    bytes: u64,
    force_sync: bool,
) {
    // Always pass empty placed-buffer heaps through `Retiring::PlacedHeap` so no
    // `ID3D12Heap` can be destroyed while live command lists, `rt::buildq`, or
    // submitted GPU fences can still reference a virtual address inside it
    // (`BNT-138`: RDNA2 `0x887A0006` inside freed `"a heap of placed buffers"`).
    // Once those clear, `SafeRetiredHeap::drop` hands off to `RETIRE` / `reap_now`
    // for off-thread paced teardown.
    crate::host::retire_as(
        crate::host::Retiring::PlacedHeap,
        bytes,
        SafeRetiredHeap {
            inner: Some(RetiredHeap { heap, place, bytes }),
            force_sync,
        },
    );
}

fn retire_heap(heap: ID3D12Heap, place: crate::hostmem::Place, bytes: u64) {
    retire_heap_with_bypass(heap, place, bytes, false);
}

/// Synchronously flushes queued deferred heap drops from [`RETIRE`] strictly
/// outside the queue lock so an imminent OOM retry sees freed VRAM immediately
/// (`NS3-9.4` / `20-tequila 278bccfa`).
pub(crate) fn flush_retired_heaps_now(include_pc: bool) -> u64 {
    struct FlushGuard;
    impl Drop for FlushGuard {
        fn drop(&mut self) {
            RETIRE_FLUSH_DEPTH.fetch_sub(1, Ordering::AcqRel);
        }
    }
    RETIRE_FLUSH_DEPTH.fetch_add(1, Ordering::AcqRel);
    let _guard = FlushGuard;
    let drained = {
        let mut q = RETIRE.lock().unwrap_or_else(|e| e.into_inner());
        drain_retired_matching(&mut q, include_pc, |item| {
            matches!(item.place, crate::hostmem::Place::Card)
        })
    };
    let mut bytes = 0u64;
    for RetiredHeap { heap, place, bytes: hs } in drained {
        drop(heap);
        crate::hostmem::heap_of_pieces_gone(place, hs);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        bytes = bytes.saturating_add(hs);
    }
    bytes
}

/// Asynchronously prewarms burst-critical buffer heaps during startup/menu so
/// world-entry never stalls on synchronous `CreateHeap` calls on render/submit
/// threads: all PC-memory pools (`Upload`, `ReadBack`, `Shared` — 0 MiB VRAM)
/// plus device-local `CardGeometry`, `Card`, and `CardTransient` (each gated by
/// `cardmem::may_grow`). Must be called *outside* `host::HOST.get_or_init` so
/// `larp-heap-warm` never blocks waiting on `crate::host::host()`.
pub(crate) fn prewarm_boot() {
    if !prewarm_enabled() {
        return;
    }
    // PC-memory pools (0 MiB VRAM).
    request_warm(Kind::Upload);
    request_warm(Kind::ReadBack);
    request_warm(Kind::Shared);
    // Device-local pools (gated by `may_grow` in `request_warm` and `larp-heap-warm`).
    request_warm(Kind::CardGeometry);
    request_warm(Kind::Card);
    request_warm(Kind::CardTransient);
    if !heap_tier().ultra_low_vram {
        request_warm(Kind::CardTilesFixed);
    }
}

fn request_warm(kind: Kind) {
    if !prewarm_enabled() || device_lost() {
        return;
    }
    if kind.is_card() {
        let hs = heap_size(kind);
        let transient_headroom = card_pool_has_headroom(kind as usize, hs);
        let blocked = card_pressure_for(
            kind as usize,
            false,
            crate::cardmem::low_vram(),
            crate::cardmem::over_target(),
            crate::cardmem::settling(),
            false,
            transient_headroom,
        ) || !may_prewarm_card_for(kind as usize, crate::cardmem::may_grow(hs), transient_headroom);
        if blocked {
            return;
        }
    }
    if !kind.is_card() && pc_spare_limit() == 0 {
        return;
    }
    start_warmer();
    let bit = 1u16 << (kind as u16);
    if WARM_MASK.fetch_or(bit, Ordering::AcqRel) & bit == 0 {
        let _g = WARM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        WARM_WAKE.notify_one();
    }
}

enum TakeAttempt {
    Existing(ID3D12Heap, usize, u64, bool, bool),
    Grow(u64),
    Unavailable,
}

/// Slices `len` bytes from an existing heap of `kind` under `POOLS`, preferring
/// the fullest heap and the shortest fitting free piece inside it (best-fit,
/// reducing intra-heap fragmentation). If `begin_grow` is false (fast path
/// before `CREATING[kind]`), checks `can_grow` without mutating `creation`; if
/// true (under `CREATING[kind]`), opens a creation epoch via `creation.begin`.
fn try_take_locked(kind: Kind, len: u64, begin_grow: bool) -> TakeAttempt {
    let mut pool = pool(kind as usize);
    let mut fullest: Option<(u64, usize, u64, u64)> = None;
    for (i, h) in pool.heaps.iter().enumerate() {
        let Some(h) = h.as_ref() else { continue };
        if h.free_bytes < len {
            continue;
        }
        if let Some((&at, &n)) = h.free.iter().filter(|&(_, &n)| n >= len).min_by_key(|&(_, &n)| n) {
            if fullest.is_none_or(|(best_free, ..)| h.free_bytes < best_free) {
                fullest = Some((h.free_bytes, i, at, n));
            }
        }
    }
    let hs = heap_size(kind);
    if let Some((_, i, at, n)) = fullest
        && let Some(h) = pool.heaps[i].as_mut()
    {
        let was_empty = h.empty(hs);
        h.free.remove(&at);
        if n > len {
            h.free.insert(at + len, n - len);
        }
        h.free_bytes -= len;
        if was_empty && len > 0 {
            h.empty_since = None;
        }
        let was_demoted = std::mem::take(&mut h.cold_demoted);
        let heap = h.heap.clone();
        pool.total_free -= len;
        if was_empty && len > 0 {
            pool.empty_count = pool.empty_count.saturating_sub(1);
        }
        let target_spares = effective_card_spare_cap(
            kind as usize,
            false,
            tight_card_vram(kind as usize),
            card_pool_has_headroom(kind as usize, hs),
        );
        let should_warm = pool_needs_warm(&pool, kind, hs, target_spares);
        return TakeAttempt::Existing(heap, i, at, should_warm, was_demoted);
    }
    if begin_grow {
        match pool.creation.begin(Instant::now) {
            Some(attempt) => TakeAttempt::Grow(attempt),
            None => TakeAttempt::Unavailable,
        }
    } else if pool.creation.can_grow(Instant::now) {
        TakeAttempt::Grow(0)
    } else {
        TakeAttempt::Unavailable
    }
}

#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    match try_take_locked(kind, len, false) {
        TakeAttempt::Existing(heap, i, at, should_warm, was_demoted) => {
            if was_demoted {
                crate::residency::set_heap(device, &heap, residency_priority(kind));
            }
            if should_warm {
                request_warm(kind);
            }
            return Some((heap, i, at));
        }
        TakeAttempt::Unavailable => return None,
        TakeAttempt::Grow(_) => {}
    }
    // Single-flight per-kind creation: serialize only callers that missed the
    // pool so 16 threads never issue 16 concurrent CreateHeap calls,
    // while never holding POOLS across the driver call. Upload heaps use a
    // bounded 2 s timeout (`UPLOAD_REFILL`) with safe re-entry fallback.
    let (_upload_permit, _creating) = if kind == Kind::Upload {
        let Some(p) = UPLOAD_REFILL.begin(UPLOAD_GROW_LIMIT) else {
            return match try_take_locked(kind, len, false) {
                TakeAttempt::Existing(heap, i, at, should_warm, was_demoted) => {
                    if was_demoted {
                        crate::residency::set_heap(device, &heap, residency_priority(kind));
                    }
                    if should_warm {
                        request_warm(kind);
                    }
                    Some((heap, i, at))
                }
                _ => None,
            };
        };
        (Some(p), None)
    } else {
        (None, Some(CREATING[kind as usize].lock().unwrap_or_else(|e| e.into_inner())))
    };
    // Re-check: another thread or larp-heap-warm may have installed a heap while we waited.
    let attempt = match try_take_locked(kind, len, true) {
        TakeAttempt::Existing(heap, i, at, should_warm, was_demoted) => {
            drop(_creating);
            drop(_upload_permit);
            if was_demoted {
                crate::residency::set_heap(device, &heap, residency_priority(kind));
            }
            if should_warm {
                request_warm(kind);
            }
            return Some((heap, i, at));
        }
        TakeAttempt::Unavailable => return None,
        TakeAttempt::Grow(attempt) => attempt,
    };
    if device_lost() {
        return None;
    }
    let hs = heap_size(kind);
    let desc = heap_desc(kind);
    let admission_res = crate::cardmem::admission::begin_unconditional(kind.place(), hs);
    let t0 = crate::hitch::enabled().then(Instant::now);
    // SAFETY: plain creation; POOLS is not held and `reclaim_emergency` uses try_lock only.
    let made: windows::core::Result<Option<ID3D12Heap>> =
        crate::cardmem::commit::retry_d3d12_oom("heaps::CreateHeap", hs, || {
            let mut heap: Option<ID3D12Heap> = None;
            unsafe { device.CreateHeap(&desc, &mut heap) }.map(|()| heap)
        });
    if let Some(t0) = t0 {
        let us = t0.elapsed().as_micros() as u64;
        crate::hitch::record_extra(crate::hitch::Extra::CreateHeap, us, hs);
        if us >= 15_000 && crate::hitch::world_frames_drawn() >= 10 {
            let empty_count = pool(kind as usize).empty_count;
            tracing::warn!(
                target: "larp_gpu::hitch",
                source = "heaps",
                kind = ?kind,
                ms = format_args!("{:.1}", us as f64 / 1000.0),
                size = format_args!("{hs:#x}"),
                empty_count,
                frame = crate::frame::current(),
                "create_heap_src"
            );
        }
    }
    let Some(heap) = made.as_ref().ok().and_then(Clone::clone) else {
        drop(admission_res);
        if let Err(e) = &made
            && creation_lost(e, "a heap of placed buffers' creation")
        {
            return None;
        }
        let error = made.err().map(|err| err.code());
        let notice = pool(kind as usize).creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers: buffers of this kind are committed from now on"
            ),
            None => {}
        }
        return None;
    };
    if let Some(r) = admission_res {
        r.commit();
    }
    let prio = residency_priority(kind);
    if prio != crate::residency::Priority::Normal {
        crate::residency::set_heap(device, &heap, prio);
    }
    crate::made::at("heap of placed buffers", hs);
    crate::hostmem::heap_of_pieces(kind.place(), hs);
    crate::host::name(&heap, || format!("a heap of placed buffers ({kind:?})"));
    let mut free = BTreeMap::new();
    let free_bytes = hs - len;
    if free_bytes > 0 {
        free.insert(len, free_bytes);
    }
    let is_empty = free_bytes == hs;
    let made = Heap {
        heap: heap.clone(),
        free,
        free_bytes,
        empty_since: is_empty.then(crate::host::now_ms),
        cold_demoted: false,
    };
    if kind == Kind::CardPinned {
        CARD_PINNED_BYTES.fetch_add(hs, Ordering::Relaxed);
    }
    let mut pool = pool(kind as usize);
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    pool.total_free += free_bytes;
    if is_empty {
        pool.empty_count += 1;
    }
    let recovered = pool.creation.succeeded(attempt);
    let target_spares = spare_cap_for(kind as usize, false, tight_card_vram(kind as usize));
    // After a synchronous foreground miss, immediately replenish up to
    // `target_spares` off-thread so rapid streaming bursts never chain two
    // synchronous 35 ms CreateHeap stalls back-to-back. `CardPinned` stays lazy
    // until its active heap drops below `warm_threshold` (8 MiB free).
    let should_warm = if kind == Kind::CardPinned {
        pool_needs_warm(&pool, kind, hs, target_spares)
    } else {
        (target_spares > 0 && pool.empty_count < target_spares)
            || pool_needs_warm(&pool, kind, hs, target_spares)
    };
    drop(pool);
    drop(_creating);
    drop(_upload_permit);
    if recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers recovered after out of memory");
    }
    if kind.is_card() && crate::cardmem::over_target() {
        crate::cardmem::ask_room(hs);
    }
    if should_warm {
        request_warm(kind);
    }
    Some((heap, number, 0))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

#[inline]
const fn should_release_immediately(
    kind: usize,
    empty_count: usize,
    spare_cap: usize,
    card_pressure: bool,
    calm_vram: bool,
) -> bool {
    if card_pressure {
        empty_count > spare_cap
    } else {
        empty_count > spare_cap + burst_slack_for(kind, calm_vram)
    }
}

#[inline]
const fn idle_expired_class(
    empty_since: Option<u64>,
    now: u64,
    pressure: bool,
    class: IdleClass,
) -> bool {
    if pressure {
        return true;
    }
    match empty_since {
        Some(t) => now.saturating_sub(t) >= idle_ms_for_class(false, class),
        None => true,
    }
}

#[cfg(test)]
#[inline]
const fn idle_expired(empty_since: Option<u64>, now: u64, card_pressure: bool, calm_vram: bool) -> bool {
    idle_expired_class(
        empty_since,
        now,
        card_pressure,
        if calm_vram { IdleClass::CalmCard } else { IdleClass::Standard },
    )
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released immediately under VRAM pressure or above the burst
/// slack ceiling; otherwise it rests warm until [`trim_idle`] retires it after
/// [`IDLE_MS`] so frame-to-frame release waves never thrash `CreateHeap`.
fn put_back(kind: usize, heap: usize, mut at: u64, mut len: u64) {
    let hs = heap_size_idx(kind);
    let tier = heap_tier();
    let now_ms = crate::host::now_ms();
    let (released, bypass_deferral) = {
        let mut pool = pool(kind);
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        let was_empty = h.empty(hs);
        let added = len;
        h.free_bytes += added;
        if let Some((&before, &n)) = h.free.range(..at).next_back()
            && before + n == at
        {
            h.free.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = h.free.get(&(at + len)) {
            h.free.remove(&(at + len));
            len += n;
        }
        h.free.insert(at, len);
        let now_empty = h.empty(hs);
        if !was_empty && now_empty {
            h.empty_since = Some(now_ms);
        }
        pool.total_free += added;
        if !was_empty && now_empty {
            pool.empty_count += 1;
        }
        // Under VRAM budget pressure drop empty card spares immediately;
        // otherwise keep up to `spare_cap + BURST_SLACK` warm for `IDLE_MS`
        // (and on `4.5..=8.5 GiB` retain up to `burst_cap` across brief `< 2_000 ms`
        // non-OOM over-budget excursions) so burst release waves reuse heaps
        // instead of triggering 45 ms `CreateHeap` driver locks on the next frame.
        let card_over_target = crate::cardmem::over_target();
        let settling = crate::cardmem::settling();
        let focused = HEAPS_FOCUSED.load(Ordering::Relaxed);
        let (below_budget, recycle_budget_ok) = recycle_budget_allows_now(now_ms, false, focused);
        let headroom_ok = card_pool_has_headroom(kind, hs);
        let card_pressure = card_pressure_for(
            kind,
            false,
            crate::cardmem::low_vram(),
            card_over_target,
            settling,
            crate::cardmem::used_target_percent().is_some_and(|pct| pct >= 92),
            headroom_ok,
        );
        let (raw_pc_limit, upload_recycle_limit, geom_keep) = if is_card_idx(kind) {
            let gk = if kind == Kind::CardGeometry as usize && hs <= FIXED_TILE_HEAP && focused {
                geom_recycle_limit_for(
                    hs,
                    false,
                    focused,
                    crate::commit_pressure::current(),
                    pc_commit_headroom(),
                    crate::host::available_physical_ram(),
                )
            } else {
                0
            };
            (1, 1, gk)
        } else {
            let commit = crate::commit_pressure::current();
            let headroom = pc_commit_headroom();
            let avail_ram = crate::host::available_physical_ram();
            let raw = pc_spare_limit_for(commit, headroom, avail_ram);
            (raw, upload_recycle_limit_for(false, focused, raw, headroom, avail_ram), 0)
        };
        let pc_limit = if is_card_idx(kind) {
            1
        } else {
            effective_pc_limit_for_kind(kind, raw_pc_limit, upload_recycle_limit)
        };
        let pc_pressure = !is_card_idx(kind)
            && (raw_pc_limit == 0 || (card_over_target && matches!(kind, 2 | 3)));
        let tight = tight_card_vram(kind);
        let calm = !card_pressure && !tight && calm_card_vram(kind);
        let raw_base = effective_card_spare_cap(kind, card_pressure, tight, headroom_ok);
        let clamped_base = if kind == Kind::Upload as usize && raw_pc_limit == 0 {
            raw_base.min(1)
        } else {
            raw_base
        };
        let base_cap = effective_pc_spare_cap(
            kind,
            clamped_base,
            pc_limit,
            card_over_target,
        );
        let spare_cap = spare_cap_with_cooldown(
            kind,
            base_cap,
            pool.creation.is_ready(),
        );
        let burst_cap = burst_recycle_cap_for(
            kind,
            hs,
            tier.ultra_low_vram,
            tier.tight_vram || tight,
            focused,
            !settling && recycle_budget_ok,
        )
        .max(geom_keep);
        let fine_reclaim_now = if kind == Kind::CardTexTilesFine as usize && now_empty && pool.creation.is_ready() {
            let count = pool.heaps.iter().filter(|h| h.is_some()).count() as u64;
            let total = count * hs;
            let free = pool.total_free.min(total);
            larp_vram::should_reclaim_empty_fine_heap(
                pool.empty_count,
                (total - free) / STEP,
                free / STEP,
                card_pressure,
            )
        } else {
            false
        };
        let drop_now = now_empty
            && (fine_reclaim_now
                || release_now_with_burst(
                    kind,
                    pool.empty_count,
                    spare_cap,
                    burst_cap,
                    card_pressure || pc_pressure,
                    calm,
                ));
        let bypass_deferral = is_card_idx(kind) && !pool.creation.is_ready();
        if drop_now {
            if matches!(kind, 5 | 6 | 8 | 11) && !below_budget {
                BURST_DROP_BY_KIND[kind].fetch_add(1, Ordering::Relaxed);
            }
            pool.total_free -= hs;
            pool.empty_count -= 1;
            (pool.heaps[heap].take(), bypass_deferral)
        } else {
            if now_empty && burst_cap > 0 && card_pressure && pool.empty_count <= burst_cap {
                BURST_KEPT_BY_KIND[kind].fetch_add(1, Ordering::Relaxed);
            }
            (None, false)
        }
    };
    // Dropped off the critical path on `larp-heap-retire` (or synchronously
    // outside `POOLS` when this card pool is recovering from OOM).
    if let Some(h) = released {
        note_heap_gone(kind, hs);
        retire_heap_with_bypass(h.heap, place_idx(kind), hs, bypass_deferral);
    }
}

/// Periodic sweep (called every ~1 s from `Host::sweep`): retires empty heaps
/// above `spare_cap` that have sat idle for at least [`IDLE_MS`] (or immediately
/// for card heaps under VRAM pressure), offloaded to `larp-heap-retire`.
pub(crate) fn trim_idle(now: u64) {
    let mut to_retire: Vec<(usize, ID3D12Heap, crate::hostmem::Place, u64)> = Vec::new();
    let card_over_target = crate::cardmem::over_target();
    let urgent_trim = crate::cardmem::take_urgent_trim();
    let commit = crate::commit_pressure::current();
    let commit_headroom = pc_commit_headroom();
    let avail_ram = crate::host::available_physical_ram();
    let pc_limit = pc_spare_limit_for(commit, commit_headroom, avail_ram);
    let upload_calm = calm_upload_for(
        upload_warm_fix_enabled(),
        Kind::Upload as usize,
        low_ram(),
        commit,
        commit_headroom,
        avail_ram,
    );
    let tier = heap_tier();
    let settling = crate::cardmem::settling();
    let focused = HEAPS_FOCUSED.load(Ordering::Relaxed);
    let upload_recycle_limit =
        upload_recycle_limit_for(false, focused, pc_limit, commit_headroom, avail_ram);
    let (below_budget, recycle_budget_ok) = recycle_budget_allows_now(now, false, focused);
    for kind in 0..KINDS {
        let hs = heap_size_idx(kind);
        let kind_pc_limit = effective_pc_limit_for_kind(kind, pc_limit, upload_recycle_limit);
        let headroom_ok = card_pool_has_headroom(kind, hs);
        let card_pressure = card_pressure_for(
            kind,
            urgent_trim,
            crate::cardmem::low_vram(),
            card_over_target,
            settling,
            crate::cardmem::used_target_percent().is_some_and(|pct| pct >= 92),
            headroom_ok,
        );
        let pc_pressure = !is_card_idx(kind) && (pc_limit == 0 || (card_over_target && matches!(kind, 2 | 3)));
        let tight = tight_card_vram(kind);
        let geom_keep = if kind == Kind::CardGeometry as usize {
            geom_recycle_limit_for(hs, false, focused, commit, commit_headroom, avail_ram)
        } else {
            0
        };
        let burst_cap = burst_recycle_cap_for(
            kind,
            hs,
            tier.ultra_low_vram,
            tier.tight_vram || tight,
            focused,
            !urgent_trim && !settling && recycle_budget_ok,
        )
        .max(geom_keep);
        let calm = !card_pressure && !tight && calm_card_vram(kind);
        let idle_class = if calm {
            IdleClass::CalmCard
        } else if kind == Kind::Upload as usize && !pc_pressure && upload_calm {
            IdleClass::CalmUpload
        } else {
            IdleClass::Standard
        };
        let raw_idle_cap =
            if kind == Kind::CardTilesFixed as usize && !card_pressure && tight && headroom_ok {
                1
            } else {
                trim_idle_cap_for(kind, card_pressure, tight, calm, upload_calm)
            };
        let clamped_idle_cap = if kind == Kind::Upload as usize && pc_limit == 0 {
            raw_idle_cap.min(1)
        } else {
            raw_idle_cap
        };
        let spare_cap = effective_pc_spare_cap(
            kind,
            clamped_idle_cap,
            kind_pc_limit,
            card_over_target,
        );
        let Ok(mut guard) = POOLS[kind].try_lock() else { continue };
        let p = &mut *guard;
        let spare_cap = spare_cap_with_cooldown(kind, spare_cap, p.creation.is_ready());
        let fine_defrag = if kind == Kind::CardTexTilesFine as usize && p.empty_count > 0 {
            let count = p.heaps.iter().filter(|h| h.is_some()).count() as u64;
            let total = count * hs;
            let free = p.total_free.min(total);
            larp_vram::fine_tile_defrag_pressure((total - free) / STEP, free / STEP)
        } else {
            false
        };
        let eff_spare_cap = if fine_defrag && p.creation.is_ready() { 0 } else { spare_cap };
        if p.empty_count <= eff_spare_cap {
            continue;
        }
        for slot in &mut p.heaps {
            if p.empty_count <= eff_spare_cap {
                break;
            }
            let slot_pressure = trim_idle_slot_pressure(
                card_pressure || pc_pressure,
                p.empty_count,
                burst_cap,
            );
            if slot.as_ref().is_some_and(|h| {
                h.empty(hs)
                    && (fine_defrag
                        || idle_expired_class(
                            h.empty_since,
                            now,
                            slot_pressure,
                            idle_class,
                        ))
            }) && let Some(h) = slot.take()
            {
                if matches!(kind, 5 | 6 | 8 | 11) && slot_pressure && !below_budget {
                    BURST_DROP_BY_KIND[kind].fetch_add(1, Ordering::Relaxed);
                }
                p.total_free -= hs;
                p.empty_count -= 1;
                to_retire.push((kind, h.heap, place_idx(kind), hs));
            }
        }
    }
    for (kind, heap, place, hs) in to_retire {
        note_heap_gone(kind, hs);
        retire_heap(heap, place, hs);
    }
}

const COLD_HEAP_DEMOTE_MS: u64 = 15_000;
const COLD_HEAP_RETIRE_MS: u64 = 60_000;
static HEAPS_PRESSURE_75: AtomicBool = AtomicBool::new(false);
static HEAPS_FOCUSED: AtomicBool = AtomicBool::new(true);
static HEAPS_COLD_DEMOTED_LOW: AtomicU64 = AtomicU64::new(0);
static HEAPS_FOCUS_TRIM_RETIRED: AtomicU64 = AtomicU64::new(0);
static HEAPS_IDLE_TICK_MS: AtomicU64 = AtomicU64::new(0);
static HEAPS_UNFOCUSED_TRIM_DONE: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ColdHeapAction {
    Keep,
    DemoteLow,
    Retire,
}

/// Pure cold-heap residency & container-trim policy (`NS3-2.3`):
/// - Unfocused OR idle empty `>= 60 s`: retire empty heap immediately.
/// - Under local/shared `>75%` pressure AND idle empty `>= 15 s` above `spare_cap`: retire.
/// - Retained idle empty device-local card heap `>= 15 s`: demote to `RESIDENCY_PRIORITY_LOW`
///   so WDDM evicts idle empty pools before live geometry/texture heaps.
#[inline]
const fn cold_heap_action(
    empty_ms: u64,
    focused: bool,
    pressure_75: bool,
    is_card: bool,
    above_spare_cap: bool,
) -> ColdHeapAction {
    if !focused || empty_ms >= COLD_HEAP_RETIRE_MS {
        return ColdHeapAction::Retire;
    }
    if pressure_75 && empty_ms >= COLD_HEAP_DEMOTE_MS && above_spare_cap {
        return ColdHeapAction::Retire;
    }
    if is_card && empty_ms >= COLD_HEAP_DEMOTE_MS {
        return ColdHeapAction::DemoteLow;
    }
    ColdHeapAction::Keep
}

/// Trims trailing released (`None`) slots from a pool table and shrinks excess
/// vector capacity on focus loss or when completely empty (`NS3-2.3`).
fn shrink_pool_slots<T>(heaps: &mut Vec<Option<T>>, shrink_capacity: bool) -> usize {
    let before = heaps.len();
    while heaps.last().is_some_and(Option::is_none) {
        heaps.pop();
    }
    let popped = before.saturating_sub(heaps.len());
    if shrink_capacity && heaps.capacity() > heaps.len() {
        heaps.shrink_to_fit();
    }
    popped
}

/// Periodic focus & split `>75%` pressure hygiene tick called from
/// `cardmem::finish_look_refresh`:
/// - On focus loss or `>= 60 s` idle: retires empty heaps off-lock and shrinks
///   trailing pool container slots (`shrink_pool_slots`).
/// - Under `>75%` pressure (`>= 15 s` idle): retires excess empty heaps above
///   `spare_cap`.
/// - For retained empty card heaps (`>= 15 s` idle): demotes residency priority
///   to `Priority::Low` strictly off-lock (`residency::set_heap`).
pub(crate) fn note_focus_and_pressure_tick(now_ms: u64, focused: bool, pressure_75: bool) {
    HEAPS_PRESSURE_75.store(pressure_75, Ordering::Relaxed);
    HEAPS_FOCUSED.store(focused, Ordering::Relaxed);
    let _ = observe_over_budget_ms(now_ms);
    if focused {
        HEAPS_UNFOCUSED_TRIM_DONE.store(false, Ordering::Relaxed);
    }
    let focus_edge = !focused && !HEAPS_UNFOCUSED_TRIM_DONE.swap(true, Ordering::Relaxed);
    let prev = HEAPS_IDLE_TICK_MS.load(Ordering::Relaxed);
    if !focus_edge {
        if now_ms.saturating_sub(prev) < 5_000 {
            return;
        }
        if HEAPS_IDLE_TICK_MS
            .compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
    } else {
        HEAPS_IDLE_TICK_MS.store(now_ms, Ordering::Relaxed);
    }

    let mut to_retire: Vec<(usize, ID3D12Heap, crate::hostmem::Place, u64)> = Vec::new();
    let mut to_demote: Vec<ID3D12Heap> = Vec::new();
    let card_over_target = crate::cardmem::over_target();
    let card_settling = crate::cardmem::settling();
    let commit = crate::commit_pressure::current();
    let commit_headroom = pc_commit_headroom();
    let avail_ram = crate::host::available_physical_ram();
    let pc_limit = pc_spare_limit_for(commit, commit_headroom, avail_ram);
    let upload_recycle_limit =
        upload_recycle_limit_for(false, focused, pc_limit, commit_headroom, avail_ram);

    for kind in 0..KINDS {
        let hs = heap_size_idx(kind);
        let is_card = is_card_idx(kind);
        let kind_pc_limit = effective_pc_limit_for_kind(kind, pc_limit, upload_recycle_limit);
        let headroom_ok = card_pool_has_headroom(kind, hs);
        let card_pressure = card_pressure_for(
            kind,
            false,
            crate::cardmem::low_vram(),
            card_over_target,
            card_settling,
            pressure_75,
            headroom_ok,
        );
        let tight = tight_card_vram(kind);
        let base_cap = if !focused {
            0
        } else {
            let raw_base = effective_card_spare_cap(kind, card_pressure, tight, headroom_ok);
            let clamped_base = if kind == Kind::Upload as usize && pc_limit == 0 {
                raw_base.min(1)
            } else {
                raw_base
            };
            effective_pc_spare_cap(
                kind,
                clamped_base,
                kind_pc_limit,
                card_over_target,
            )
        };
        let Ok(mut guard) = POOLS[kind].try_lock() else { continue };
        let p = &mut *guard;
        let spare_cap = if !focused {
            0
        } else {
            spare_cap_with_cooldown(kind, base_cap, p.creation.is_ready())
        };
        for slot in &mut p.heaps {
            let Some(h) = slot.as_mut() else { continue };
            if !h.empty(hs) {
                continue;
            }
            let empty_ms = h.empty_since.map_or(COLD_HEAP_RETIRE_MS, |t| now_ms.saturating_sub(t));
            match cold_heap_action(empty_ms, focused, pressure_75, is_card, p.empty_count > spare_cap) {
                ColdHeapAction::Retire => {
                    if let Some(removed) = slot.take() {
                        p.total_free = p.total_free.saturating_sub(hs);
                        p.empty_count = p.empty_count.saturating_sub(1);
                        to_retire.push((kind, removed.heap, place_idx(kind), hs));
                    }
                }
                ColdHeapAction::DemoteLow => {
                    if !h.cold_demoted {
                        h.cold_demoted = true;
                        to_demote.push(h.heap.clone());
                    }
                }
                ColdHeapAction::Keep => {}
            }
        }
        let shrink_cap = !focused || p.heaps.iter().all(Option::is_none);
        let _ = shrink_pool_slots(&mut p.heaps, shrink_cap);
    }

    if !to_retire.is_empty() {
        HEAPS_FOCUS_TRIM_RETIRED.fetch_add(to_retire.len() as u64, Ordering::Relaxed);
        for (kind, heap, place, hs) in to_retire {
            note_heap_gone(kind, hs);
            retire_heap(heap, place, hs);
        }
    }
    if !to_demote.is_empty()
        && let Some(host) = crate::host::host_if_initialized()
    {
        for heap in &to_demote {
            crate::residency::set_heap(&host.device, heap, crate::residency::Priority::Low);
        }
        HEAPS_COLD_DEMOTED_LOW.fetch_add(to_demote.len() as u64, Ordering::Relaxed);
    }
}

/// Maximum queued relief offers before `offer_idle_spare` leaves a spare in
/// the pool for retry on the next 1 s tick instead of stalling the caller.
const IDLE_OFFER_CAP: usize = 4;

/// Non-blocking single-heap offer for idle empty PC spares (`01-vodka f1a64c91`):
/// takes at most one empty spare whose idle time elapsed and hands it to the
/// caller's `offer` closure. If `offer` returns `Some(heap)` (queue busy), the
/// spare is restored untouched for retry on the next tick.
fn offer_idle_spare<H>(
    heaps: &mut [Option<H>],
    empty: impl Fn(&H) -> bool,
    offer: impl FnOnce(H) -> Option<H>,
) -> bool {
    for slot in heaps.iter_mut() {
        if slot.as_ref().is_some_and(&empty)
            && let Some(heap) = slot.take()
        {
            if let Some(back) = offer(heap) {
                *slot = Some(back);
                return false;
            }
            return true;
        }
    }
    false
}

/// Result of evaluating one PC pool in `offer_idle_pc_spares`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OfferOutcome {
    Offered,
    Deferred,
    NoneEligible,
}

#[allow(clippy::too_many_arguments)]
fn offer_idle_pc_with_policy<H>(
    heaps: &mut [Option<H>],
    empty_count: usize,
    kind: usize,
    pc_limit: usize,
    upload_calm: bool,
    now: u64,
    is_empty: impl Fn(&H) -> bool,
    empty_since: impl Fn(&H) -> Option<u64>,
    offer: impl FnOnce(H) -> Option<H>,
) -> OfferOutcome {
    let (spare_cap, idle_class) = offer_idle_policy_for(kind, pc_limit, upload_calm);
    let urgent = pc_limit == 0;
    let is_calm_upload = kind == Kind::Upload as usize && pc_limit > 0 && upload_calm;
    if empty_count <= spare_cap {
        let saved_by_calm = is_calm_upload
            && empty_count > pc_limit
            && heaps.iter().flatten().any(|h| {
                is_empty(h) && idle_expired_class(empty_since(h), now, urgent, IdleClass::Standard)
            });
        return if saved_by_calm { OfferOutcome::Deferred } else { OfferOutcome::NoneEligible };
    }
    if offer_idle_spare(
        heaps,
        |h| is_empty(h) && idle_expired_class(empty_since(h), now, urgent, idle_class),
        offer,
    ) {
        return OfferOutcome::Offered;
    }
    let held_by_calm = is_calm_upload
        && heaps.iter().flatten().any(|h| {
            is_empty(h)
                && idle_expired_class(empty_since(h), now, urgent, IdleClass::Standard)
                && !idle_expired_class(empty_since(h), now, urgent, idle_class)
        });
    if held_by_calm { OfferOutcome::Deferred } else { OfferOutcome::NoneEligible }
}

/// Offers at most one idle empty PC-memory spare per kind (`Upload`, `ReadBack`,
/// `Shared`) to the background retirer thread without blocking or destroying on
/// the caller thread (`01-vodka f1a64c91`). Skips any busy pool lock.
/// Under `LARP_UPLOAD_WARM_FIX` on calm hosts (`!LOW_RAM`, `CommitPressure::Normal`,
/// `>= 4 GiB` commit headroom & available RAM), `Upload` honors `IDLE_MS_CALM_UPLOAD`
/// (8 s) and keeps up to `2` spares (128 MiB PC RAM, 0 VRAM).
pub(crate) fn offer_idle_pc_spares() {
    let now = crate::host::now_ms();
    let kinds = [Kind::Upload as usize, Kind::ReadBack as usize, Kind::Shared as usize];
    let commit = crate::commit_pressure::current();
    let commit_headroom = pc_commit_headroom();
    let avail_ram = crate::host::available_physical_ram();
    let pc_limit = pc_spare_limit_for(commit, commit_headroom, avail_ram);
    let focused = HEAPS_FOCUSED.load(Ordering::Relaxed);
    let upload_recycle_limit =
        upload_recycle_limit_for(false, focused, pc_limit, commit_headroom, avail_ram);
    let upload_calm = calm_upload_for(
        upload_warm_fix_enabled(),
        Kind::Upload as usize,
        low_ram(),
        commit,
        commit_headroom,
        avail_ram,
    );
    for kind in kinds {
        let hs = heap_size_idx(kind);
        let Ok(mut guard) = POOLS[kind].try_lock() else { continue };
        let p = &mut *guard;
        let kind_pc_limit = effective_pc_limit_for_kind(kind, pc_limit, upload_recycle_limit);
        let (spare_cap, _) = offer_idle_policy_for(kind, kind_pc_limit, upload_calm);
        let outcome = offer_idle_pc_with_policy(
            &mut p.heaps,
            p.empty_count,
            kind,
            kind_pc_limit,
            upload_calm,
            now,
            |h| h.empty(hs),
            |h| h.empty_since,
            |heap| {
                let Ok(mut q) = RETIRE.try_lock() else {
                    return Some(heap);
                };
                if q.len() >= IDLE_OFFER_CAP {
                    return Some(heap);
                }
                let was_empty = q.is_empty();
                q.push_back(RetiredHeap { heap: heap.heap, place: place_idx(kind), bytes: hs });
                drop(q);
                if was_empty {
                    RETIRE_WAKE.notify_one();
                }
                None
            },
        );
        match outcome {
            OfferOutcome::Offered => {
                p.total_free -= hs;
                p.empty_count -= 1;
                note_heap_gone(kind, hs);
                crate::ram::gave(crate::ram::Source::Heaps, hs);
            }
            OfferOutcome::Deferred => {
                note_upload_offer_deferred(p.empty_count, spare_cap);
            }
            OfferOutcome::NoneEligible => {}
        }
    }
    if prewarm_enabled() {
        start_retirer();
    }
}

/// Under critical commit/RAM pressure (`pc_spare_limit() == 0`), immediately
/// retires ALL empty `ReadBack` and `Shared` PC spares off-lock
/// (`54-opex a3646e6`), and drains `Upload` down to `upload_recycle_limit_for`
/// (`1` while focused with `>= 512 MiB` commit/RAM, else `0`; `BNT-102`).
/// Returns `(heaps_retired, bytes_retired)`.
pub(crate) fn trim_empty_critical_pc() -> (usize, u64) {
    let commit = crate::commit_pressure::current();
    let commit_headroom = pc_commit_headroom();
    let avail_ram = crate::host::available_physical_ram();
    let pc_limit = pc_spare_limit_for(commit, commit_headroom, avail_ram);
    if pc_limit > 0 {
        return (0, 0);
    }
    let focused = HEAPS_FOCUSED.load(Ordering::Relaxed);
    let upload_keep =
        upload_recycle_limit_for(false, focused, pc_limit, commit_headroom, avail_ram);
    let mut to_retire: Vec<(usize, ID3D12Heap, u64)> = Vec::new();
    let mut total_bytes = 0u64;
    for kind in [Kind::ReadBack as usize, Kind::Shared as usize, Kind::Upload as usize] {
        let hs = heap_size_idx(kind);
        let keep = if kind == Kind::Upload as usize { upload_keep } else { 0 };
        let Ok(mut guard) = POOLS[kind].try_lock() else { continue };
        let p = &mut *guard;
        if p.empty_count <= keep {
            continue;
        }
        for slot in &mut p.heaps {
            if p.empty_count <= keep {
                break;
            }
            if slot.as_ref().is_some_and(|h| h.empty(hs))
                && let Some(h) = slot.take()
            {
                p.total_free -= hs;
                p.empty_count -= 1;
                total_bytes += hs;
                to_retire.push((kind, h.heap, hs));
            }
        }
    }
    let count = to_retire.len();
    for (kind, heap, hs) in to_retire {
        note_heap_gone(kind, hs);
        retire_heap(heap, crate::hostmem::Place::Pc, hs);
    }
    (count, total_bytes)
}

fn residency_priority_for(kind: Kind, own_mb: u32) -> crate::residency::Priority {
    match kind {
        // On `<= 4 GiB` GPUs (`3 GB` Maxwell), `CardGeometry` (`~430..550 MiB`)
        // competes directly with streamed textures; leaving it at `NORMAL` keeps
        // `Critical` reserved for hot RTs, alias pool, FG, and pinned card heaps.
        Kind::CardGeometry if own_mb > 0 && own_mb <= 4_096 => crate::residency::Priority::Normal,
        Kind::Card
        | Kind::CardGeometry
        | Kind::CardTransient
        | Kind::CardPinned
        | Kind::CardTilesFixed
        | Kind::CardTexTilesBase
        | Kind::CardTexTilesFine
        | Kind::CardBlas => {
            crate::residency::Priority::Critical
        }
        Kind::CardUpload => crate::residency::Priority::Elevated,
        Kind::Upload | Kind::ReadBack | Kind::Shared => crate::residency::Priority::Low,
    }
}

fn residency_priority(kind: Kind) -> crate::residency::Priority {
    residency_priority_for(kind, crate::vendor::own_mb())
}

/// Re-applies high residency priority to all live card heaps after a VRAM spill
/// settles back below budget (`12-funk-larp 485522a7`), prompting WDDM to migrate
/// evicted heaps back into local VRAM. Clones handles under lock, then calls
/// `SetResidencyPriority` strictly outside pool locks.
pub(crate) fn repromote_card_heaps(device: &ID3D12Device) {
    let kinds = [
        Kind::Card,
        Kind::CardGeometry,
        Kind::CardTransient,
        Kind::CardPinned,
        Kind::CardUpload,
        Kind::CardTilesFixed,
        Kind::CardTexTilesBase,
        Kind::CardTexTilesFine,
        Kind::CardBlas,
    ];
    for kind in kinds {
        let prio = residency_priority(kind);
        let heaps: Vec<ID3D12Heap> = {
            let guard = pool(kind as usize);
            guard
                .heaps
                .iter()
                .filter_map(|s| s.as_ref().filter(|h| !h.cold_demoted).map(|h| h.heap.clone()))
                .collect()
        };
        for heap in heaps {
            crate::residency::set_heap(device, &heap, prio);
        }
    }
}

/// Synchronously drains empty heaps (`in_use == 0`) off-lock during emergency
/// `E_OUTOFMEMORY` / commit-refusal reclaim (`is_oom == true`) — also flushing
/// queued deferred heap drops (`278bccfa`) before the single retry runs.
/// During routine non-OOM `OverBudget` ticks (`is_oom == false`), preserves the
/// bounded recycle-only cap (`<= 28 MiB` on `4.5..=8.5 GiB`) for `OVER_BUDGET_GRACE_MS`
/// (`2_000 ms`) while focused and non-critical, and drains immediately to `0` on
/// `is_oom`, `CommitPressure::Critical`, `device_lost`, unfocused, or `>= 2_000 ms`.
/// Uses `try_lock` on each pool so it is always deadlock-free.
pub(crate) fn drain_empty_heaps_now(include_pc: bool, is_oom: bool) -> u64 {
    let mut to_drop: Vec<(usize, ID3D12Heap, crate::hostmem::Place, u64)> = Vec::new();
    let mut total_bytes = 0u64;
    let now_ms = crate::host::now_ms();
    let tier = heap_tier();
    let focused = HEAPS_FOCUSED.load(Ordering::Relaxed);
    let (_, recycle_budget_ok) = recycle_budget_allows_now(now_ms, is_oom, focused);
    let (upload_keep, geom_keep_base) = if !is_oom && focused {
        let commit = crate::commit_pressure::current();
        let headroom = pc_commit_headroom();
        let avail_ram = crate::host::available_physical_ram();
        let up = if include_pc {
            let pc_limit = pc_spare_limit_for(commit, headroom, avail_ram);
            upload_recycle_limit_for(false, true, pc_limit, headroom, avail_ram)
        } else {
            0
        };
        let gk = geom_recycle_limit_for(
            heap_size_idx(Kind::CardGeometry as usize),
            false,
            true,
            commit,
            headroom,
            avail_ram,
        );
        (up, gk)
    } else {
        (0, 0)
    };
    for kind in 0..KINDS {
        if !include_pc && !is_card_idx(kind) {
            continue;
        }
        let hs = heap_size_idx(kind);
        let geom_keep = if kind == Kind::CardGeometry as usize { geom_keep_base } else { 0 };
        let keep = drain_empty_keep_for(
            kind,
            hs,
            is_oom,
            tier.ultra_low_vram,
            tier.tight_vram,
            focused,
            recycle_budget_ok,
            upload_keep,
        )
        .max(geom_keep);
        let Ok(mut guard) = POOLS[kind].try_lock() else { continue };
        let p = &mut *guard;
        if p.empty_count <= keep {
            continue;
        }
        for slot in &mut p.heaps {
            if p.empty_count <= keep {
                break;
            }
            if slot.as_ref().is_some_and(|h| h.empty(hs))
                && let Some(h) = slot.take()
            {
                p.total_free -= hs;
                p.empty_count -= 1;
                total_bytes += hs;
                to_drop.push((kind, h.heap, place_idx(kind), hs));
            }
        }
    }
    for (kind, heap, place, hs) in to_drop {
        note_heap_gone(kind, hs);
        if is_oom {
            retire_heap_with_bypass(heap, place, hs, true);
        } else {
            retire_heap(heap, place, hs);
        }
    }
    if is_oom {
        total_bytes = total_bytes.saturating_add(flush_retired_heaps_now(include_pc));
    }
    total_bytes
}

/// Immediately retires excess empty card heaps (`in_use == 0`) off-thread via
/// `retire_heap` when WDDM approaches or exceeds budget (`P8E` over-budget reclaim).
/// Respects the non-OOM `2_000 ms` recycle-only grace window on `4.5..=8.5 GiB`
/// while focused and non-critical, draining to `0` immediately on `>= 2_000 ms`,
/// unfocused, `CommitPressure::Critical`, `device_lost`, `<= 4.5 GiB`, or `> 8.5 GiB`.
/// Returns `(heaps_retired, bytes_retired)`.
pub(crate) fn trim_empty_over_budget() -> (usize, u64) {
    let mut to_retire: Vec<(usize, ID3D12Heap, crate::hostmem::Place, u64)> = Vec::new();
    let mut total_bytes = 0u64;
    let now_ms = crate::host::now_ms();
    let tier = heap_tier();
    let focused = HEAPS_FOCUSED.load(Ordering::Relaxed);
    let (_, recycle_budget_ok) = recycle_budget_allows_now(now_ms, false, focused);
    let geom_keep_base = if focused && heap_size_idx(Kind::CardGeometry as usize) <= FIXED_TILE_HEAP {
        geom_recycle_limit_for(
            heap_size_idx(Kind::CardGeometry as usize),
            false,
            true,
            crate::commit_pressure::current(),
            pc_commit_headroom(),
            crate::host::available_physical_ram(),
        )
    } else {
        0
    };
    for kind in 0..KINDS {
        if !is_card_idx(kind) {
            continue;
        }
        let hs = heap_size_idx(kind);
        let geom_keep = if kind == Kind::CardGeometry as usize { geom_keep_base } else { 0 };
        let Ok(mut guard) = POOLS[kind].try_lock() else { continue };
        let p = &mut *guard;
        let keep = trim_empty_over_budget_keep_for(
            kind,
            hs,
            tier.ultra_low_vram,
            tier.tight_vram,
            focused,
            recycle_budget_ok,
            p.creation.is_ready(),
        )
        .max(geom_keep);
        if p.empty_count <= keep {
            continue;
        }
        for slot in &mut p.heaps {
            if p.empty_count <= keep {
                break;
            }
            if slot.as_ref().is_some_and(|h| h.empty(hs))
                && let Some(h) = slot.take()
            {
                p.total_free -= hs;
                p.empty_count -= 1;
                total_bytes += hs;
                to_retire.push((kind, h.heap, place_idx(kind), hs));
            }
        }
    }
    let count = to_retire.len();
    for (kind, heap, place, hs) in to_retire {
        note_heap_gone(kind, hs);
        retire_heap(heap, place, hs);
    }
    (count, total_bytes)
}

/// Opt-in `LARP_MEM`: releases extra empty PC-memory placed-buffer heaps
/// (keeping at least 1 spare per kind) off-thread and returns `(bytes, heaps)`.
pub(crate) fn ram_release_spare_pc() -> (u64, u64) {
    let mut dropped: Vec<(usize, ID3D12Heap, u64)> = Vec::new();
    for kind in [Kind::Upload as usize, Kind::ReadBack as usize, Kind::Shared as usize] {
        let hs = heap_size_idx(kind);
        let Ok(mut guard) = POOLS[kind].try_lock() else { continue };
        let p = &mut *guard;
        if p.empty_count <= 1 {
            continue;
        }
        for slot in &mut p.heaps {
            if p.empty_count <= 1 {
                break;
            }
            if slot.as_ref().is_some_and(|h| h.empty(hs)) {
                if let Some(h) = slot.take() {
                    p.total_free -= hs;
                    p.empty_count -= 1;
                    dropped.push((kind, h.heap, hs));
                }
            }
        }
    }
    let n = dropped.len() as u64;
    let mut bytes = 0u64;
    for (kind, heap, hs) in dropped {
        bytes += hs;
        note_heap_gone(kind, hs);
        retire_heap(heap, crate::hostmem::Place::Pc, hs);
    }
    (bytes, n)
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            note_card_pinned_piece(piece.kind, piece.pool, piece.len, false);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// Normalizes a placed buffer's `InitialState` for `CreatePlacedResource`
/// (`02-larpcity df50b06c`).
///
/// Per D3D12 rules, buffers on `DEFAULT` (`Card*`), `GPU_UPLOAD` (`CardUpload`),
/// and `CUSTOM` (`Shared`) heaps start in `D3D12_RESOURCE_STATE_COMMON` (except
/// `RAYTRACING_ACCELERATION_STRUCTURE` on `DEFAULT` heaps), while `UPLOAD`
/// starts in `GENERIC_READ` and `READBACK` in `COPY_DEST`.
pub(crate) fn placed_buffer_initial_state(
    kind: Kind,
    requested: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_STATES {
    match kind {
        Kind::Upload => D3D12_RESOURCE_STATE_GENERIC_READ,
        Kind::ReadBack => D3D12_RESOURCE_STATE_COPY_DEST,
        Kind::Card | Kind::CardGeometry | Kind::CardTransient | Kind::CardPinned | Kind::CardTilesFixed | Kind::CardBlas
            if requested == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE =>
        {
            requested
        }
        Kind::Card
        | Kind::CardGeometry
        | Kind::CardTransient
        | Kind::CardPinned
        | Kind::CardTilesFixed
        | Kind::CardTexTilesBase
        | Kind::CardTexTilesFine
        | Kind::CardBlas
        | Kind::CardUpload
        | Kind::Shared => D3D12_RESOURCE_STATE_COMMON,
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST.min(heap_size(kind)) || device_lost() {
        return None;
    }
    let (used_kind, (heap, number, at)) = take_rays_first(
        kind,
        pool,
        len,
        rt_small_heaps_enabled() && len <= max_tile_chunk_bytes(Kind::CardTilesFixed),
        |k| take(device, k, len),
    )?;
    let initial_state = placed_buffer_initial_state(used_kind, state);
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, initial_state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        // No placed buffer was counted, so roll back the range without charging a release.
        put_back(used_kind as usize, number, at, len);
        if let Err(e) = &placed
            && creation_lost(e, "a placed buffer's creation")
        {
            return None;
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = used_kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let caller = std::panic::Location::caller();
    crate::host::name(&buffer, || format!("placed buf {used_kind:?} {caller}"));
    attach_piece(buffer, pool, used_kind, number, at, len)
}

/// Like [`buffer`], but places the resource via `ID3D12Device10::CreatePlacedResource2`
/// with `D3D12_BARRIER_LAYOUT_UNDEFINED` so callers using enhanced barriers keep
/// the resource in the enhanced-barrier layout model.
#[track_caller]
pub(crate) fn buffer_enhanced(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST.min(heap_size(kind)) || device_lost() {
        return None;
    }
    let device10 = device.cast::<ID3D12Device10>().ok()?;
    let (used_kind, (heap, number, at)) = take_rays_first(
        kind,
        pool,
        len,
        rt_small_heaps_enabled() && len <= max_tile_chunk_bytes(Kind::CardTilesFixed),
        |k| take(device, k, len),
    )?;
    let desc = D3D12_RESOURCE_DESC1 {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe {
        device10.CreatePlacedResource2(&heap, at, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut made)
    };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        put_back(used_kind as usize, number, at, len);
        if let Err(e) = &placed
            && creation_lost(e, "an enhanced placed buffer's creation")
        {
            return None;
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = used_kind as usize,
                "an enhanced-barrier buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let caller = std::panic::Location::caller();
    crate::host::name(&buffer, || format!("placed buf2 {used_kind:?} {caller}"));
    attach_piece(buffer, pool, used_kind, number, at, len)
}

fn attach_piece(
    buffer: ID3D12Resource,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
) -> Option<ID3D12Resource> {
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    let attached = unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) };
    crate::hostmem::piece(pool, kind.place(), len);
    note_card_pinned_piece(kind, pool, len, true);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    if let Err(err) = attached {
        // No caller has seen this buffer. Drop `buffer` FIRST while its
        // backing `Piece` is still alive, then let `unknown` drop and recycle
        // the heap range cleanly so the caller can fall back to committed storage.
        drop(buffer);
        drop(unknown);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = %err,
                len,
                kind = kind as usize,
                "a placed buffer could not keep its heap allocation, trying committed storage (said once)"
            );
        });
        return None;
    }
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    /// Stored as `Option` so `Drop` releases our COM clone BEFORE `put_back` can
    /// retire the pool's last ref off-thread — preventing a race where `larp-heap-retire`
    /// drops first and leaves this thread (`larp-submit` / `larp-land`) running final `DestroyHeap`.
    heap: Option<ID3D12Heap>,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        self.heap.as_ref().expect("Tiles::heap live until Drop")
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }

    /// The number of the heap it lies in, among its kind's.
    pub(crate) fn number(&self) -> usize {
        self.number
    }
}

/// The card's movable geometry chunk heaps (`Kind::CardGeometry`): each one's
/// `(heap_number, free_bytes, size_bytes)`.
pub(crate) fn tile_heaps() -> Vec<(usize, u64, u64)> {
    let hs = heap_size(Kind::CardGeometry);
    pool(Kind::CardGeometry as usize)
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| h.as_ref().map(|h| (i, h.free_bytes, hs)))
        .collect()
}

/// Strict total order on `(heap_number, free_bytes)`: fewer free bytes is fuller;
/// lower heap number breaks ties so equally full heaps still consolidate (`#5692`).
fn fuller(a: (usize, u64), b: (usize, u64)) -> bool {
    (a.1, a.0) < (b.1, b.0)
}

/// Allocates a `len`-byte tile range from an existing `Kind::CardGeometry` heap
/// strictly fuller than `than = (heap_number, free_bytes)`. Never calls `CreateHeap`.
pub(crate) fn tiles_fuller(pool_kind: crate::hostmem::Pool, len: u64, than: (usize, u64)) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) {
        return None;
    }
    let kind = Kind::CardGeometry;
    let hs = heap_size(kind);
    let (heap, number, at, was_demoted) = {
        let mut p = pool(kind as usize);
        let (_, i, at, n) = p
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref().filter(|h| fuller((i, h.free_bytes), than))?;
                let (&at, &n) = h.free.iter().find(|&(_, &n)| n >= len)?;
                Some((h.free_bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free)?;
        let h = p.heaps[i].as_mut()?;
        let was_empty = h.empty(hs);
        h.free.remove(&at);
        if n > len {
            h.free.insert(at + len, n - len);
        }
        h.free_bytes -= len;
        h.empty_since = None;
        let was_demoted = std::mem::take(&mut h.cold_demoted);
        let out = (h.heap.clone(), i, at, was_demoted);
        p.total_free -= len;
        if was_empty {
            p.empty_count = p.empty_count.saturating_sub(1);
        }
        out
    };
    if was_demoted
        && let Some(host) = crate::host::host_if_initialized()
    {
        crate::residency::set_heap(&host.device, &heap, residency_priority(kind));
    }
    crate::hostmem::piece(pool_kind, kind.place(), len);
    note_card_pinned_piece(kind, pool_kind, len, true);
    Some(Tiles { heap: Some(heap), number, at, len, kind, pool: pool_kind })
}

/// Count of `Kind::CardGeometry` chunk heaps returned to D3D12 since startup.
pub(crate) fn tile_heaps_gone() -> u64 {
    GONE_BY_KIND[Kind::CardGeometry as usize].load(Ordering::Relaxed)
}

/// Census of `[placed_pinned, movable_geometry_tiles, fixed_rt_tiles]`, each as
/// `[heap_count, free_bytes, largest_free_piece]` (`#5692`).
pub(crate) fn card_census() -> [[u64; 3]; 3] {
    [Kind::CardPinned, Kind::CardGeometry, Kind::Card].map(|kind| {
        let p = pool(kind as usize);
        let mut out = [0u64; 3];
        for h in p.heaps.iter().flatten() {
            out[0] += 1;
            out[1] += h.free_bytes;
            out[2] = out[2].max(h.free.values().copied().max().unwrap_or(0));
        }
        out
    })
}

/// Count of `Kind::CardTexTilesFine` heaps reclaimed back to DXGI since startup (`NS3-2.2`).
pub(crate) fn fine_tile_heaps_reclaimed() -> u64 {
    GONE_BY_KIND[Kind::CardTexTilesFine as usize].load(Ordering::Relaxed)
}

/// Non-blocking snapshot of `(live_tiles, free_tiles, empty_heaps_reclaimed)` for a
/// 64 KiB texture tile arena (`CardTexTilesBase` or `CardTexTilesFine`).
pub(crate) fn tile_arena_stats(kind: Kind) -> larp_vram::TileArenaCounters {
    let empty_heaps_reclaimed = GONE_BY_KIND[kind as usize].load(Ordering::Relaxed);
    let hs = heap_size(kind);
    let Ok(p) = POOLS[kind as usize].try_lock() else {
        return larp_vram::TileArenaCounters {
            live_tiles: 0,
            free_tiles: 0,
            empty_heaps_reclaimed,
        };
    };
    let count = p.heaps.iter().filter(|h| h.is_some()).count() as u64;
    let total = count * hs;
    let free = p.total_free.min(total);
    larp_vram::TileArenaCounters {
        live_tiles: (total - free) / STEP,
        free_tiles: free / STEP,
        empty_heaps_reclaimed,
    }
}

/// Non-blocking per-kind card-heap free-space breakdown for `LARP_VRAM_BREAKDOWN=1`.
pub(crate) fn card_free_summary() -> String {
    const CARDS: [(Kind, &str); 9] = [
        (Kind::Card, "rt_tiles"),
        (Kind::CardGeometry, "geom"),
        (Kind::CardTransient, "transient"),
        (Kind::CardPinned, "pinned"),
        (Kind::CardUpload, "upload"),
        (Kind::CardTilesFixed, "rt4m"),
        (Kind::CardTexTilesBase, "textiles_base"),
        (Kind::CardTexTilesFine, "textiles_fine"),
        (Kind::CardBlas, "blas"),
    ];
    let mut parts = Vec::new();
    for (kind, name) in CARDS {
        let hs = heap_size(kind);
        let Ok(p) = POOLS[kind as usize].try_lock() else {
            parts.push(format!("{name}=busy"));
            continue;
        };
        let count = p.heaps.iter().filter(|h| h.is_some()).count();
        if count == 0 {
            continue;
        }
        let total = (count as u64) * hs;
        let idx = kind as usize;
        let kept = BURST_KEPT_BY_KIND[idx].load(Ordering::Relaxed);
        let drop = BURST_DROP_BY_KIND[idx].load(Ordering::Relaxed);
        if matches!(idx, 5 | 6 | 8 | 11) && (kept > 0 || drop > 0) {
            parts.push(format!(
                "{name}={}MB/{}MB({count}h,{}e,k={kept},d={drop})",
                p.total_free >> 20,
                total >> 20,
                p.empty_count
            ));
        } else {
            parts.push(format!(
                "{name}={}MB/{}MB({count}h,{}e)",
                p.total_free >> 20,
                total >> 20,
                p.empty_count
            ));
        }
    }
    let pw_hr = PREWARM_HEADROOM_ALLOWED.load(Ordering::Relaxed);
    if pw_hr > 0 {
        parts.push(format!("pw_hr={pw_hr}"));
    }
    if parts.is_empty() {
        "none".to_owned()
    } else {
        parts.join(", ")
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        // Release our COM clone BEFORE `put_back` can remove the heap from `POOLS`,
        // guaranteeing `POOLS` still holds a live ref so our `Release()` only drops
        // refcount `>= 2 -> >= 1` and final `DestroyHeap` ALWAYS runs off-thread.
        drop(self.heap.take());
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        note_card_pinned_piece(self.kind, self.pool, self.len, false);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST.min(heap_size(kind)) || device_lost() {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    note_card_pinned_piece(kind, pool, len, true);
    Some(Tiles { heap: Some(heap), number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps: u64 = (0..KINDS).map(|k| pool(k).heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ultra_low_vram_auto_sizes_card_heaps_and_rt_tile_heaps_with_overrides() {
        use crate::cardmem::Figures;
        const MIB: u64 = 1 << 20;
        let fig = |mb: u64| Figures { budget: mb * MIB, system: mb * MIB, used: 0 };

        // Pure tristate parser.
        assert_eq!(parse_env_tristate(None), None);
        assert_eq!(parse_env_tristate(Some("")), None);
        assert_eq!(parse_env_tristate(Some("maybe")), None);
        for on in ["1", " on ", "TRUE", "Yes"] {
            assert_eq!(parse_env_tristate(Some(on)), Some(true), "{on}");
        }
        for off in ["0", " off ", "FALSE", "No"] {
            assert_eq!(parse_env_tristate(Some(off)), Some(false), "{off}");
        }

        // Pure card_heap_bytes_for / rt_tile_heap_4mb_for matrix.
        assert_eq!(card_heap_bytes_for(true, false, None), 8 << 20);
        assert_eq!(card_heap_bytes_for(true, false, Some(false)), 32 << 20);
        assert_eq!(card_heap_bytes_for(true, false, Some(true)), 16 << 20);
        assert_eq!(card_heap_bytes_for(false, false, None), 32 << 20);
        assert_eq!(card_heap_bytes_for(false, false, Some(false)), 32 << 20);
        assert_eq!(card_heap_bytes_for(false, false, Some(true)), 16 << 20);
        assert_eq!(card_heap_bytes_for(false, true, None), 16 << 20);
        assert_eq!(card_heap_bytes_for(false, true, Some(false)), 32 << 20);

        assert!(rt_tile_heap_4mb_for(true, None));
        assert!(!rt_tile_heap_4mb_for(true, Some(false)));
        assert!(rt_tile_heap_4mb_for(true, Some(true)));
        assert!(!rt_tile_heap_4mb_for(false, None));
        assert!(!rt_tile_heap_4mb_for(false, Some(false)));
        assert!(rt_tile_heap_4mb_for(false, Some(true)));

        // Laptop-970M (3 GB, 2,488 MiB budget) and exact 4,608 MiB boundary.
        for mb in [2_488, 4_608] {
            let auto = resolve_heap_tier(Some(fig(mb)), None, None);
            assert!(auto.ultra_low_vram, "{mb} MiB");
            assert_eq!(auto.budget_mb, mb);
            assert_eq!(auto.card_heap_bytes, 8 << 20);
            assert_eq!(auto.card_heap_bytes % (4 << 20), 0);
            assert_eq!(MOST.min(auto.card_heap_bytes), 8 << 20);
            assert!(auto.rt_tiles_4mb);

            // Kill-switch =0 restores 32 MiB card heaps and disables 4 MiB RT tile heaps.
            let off = resolve_heap_tier(Some(fig(mb)), Some(false), Some(false));
            assert!(off.ultra_low_vram);
            assert_eq!(off.card_heap_bytes, 32 << 20);
            assert!(!off.rt_tiles_4mb);

            // Explicit =1 on ultra_low_vram selects 16 MiB card heaps (A/B vs 8 & 32).
            let mid = resolve_heap_tier(Some(fig(mb)), Some(true), Some(true));
            assert!(mid.ultra_low_vram);
            assert_eq!(mid.card_heap_bytes, 16 << 20);
            assert_eq!(mid.card_heap_bytes % (4 << 20), 0);
            assert!(mid.rt_tiles_4mb);
        }

        // Just above threshold (4,609 MiB), low_vram 8 GB (7,162 MiB), high VRAM 12 GB (11,264 MiB),
        // and unknown budget (0) stay 100% unchanged unless explicitly overridden.
        for mb in [0, 4_609, 7_162, 11_264] {
            let auto = resolve_heap_tier(Some(fig(mb)), None, None);
            assert!(!auto.ultra_low_vram, "{mb} MiB");
            assert_eq!(auto.card_heap_bytes, 32 << 20);
            assert!(!auto.rt_tiles_4mb);

            let opt_in = resolve_heap_tier(Some(fig(mb)), Some(true), Some(true));
            assert!(!opt_in.ultra_low_vram, "{mb} MiB");
            assert_eq!(opt_in.card_heap_bytes, 16 << 20);
            assert_eq!(opt_in.card_heap_bytes % (4 << 20), 0);
            assert!(opt_in.rt_tiles_4mb);
        }
        assert_eq!(resolve_heap_tier(None, None, None).card_heap_bytes, 32 << 20);
        assert!(!resolve_heap_tier(None, None, None).rt_tiles_4mb);
        assert!(!super::should_latch_heap_tier(false, None, true));
        assert!(!super::should_latch_heap_tier(false, Some(fig(7_123)), true));
        assert!(!super::should_latch_heap_tier(true, None, true));
        assert!(!super::should_latch_heap_tier(true, Some(fig(0)), true));
        assert!(!super::should_latch_heap_tier(true, Some(fig(3_700)), false));
        assert!(super::should_latch_heap_tier(true, Some(fig(7_123)), true));

        // Verify per-kind sizing: only Card* shrink; Upload stays 64 MiB, ReadBack/Shared stay 32 MiB,
        // CardTilesFixed stays 4 MiB, and every card pool remains a multiple of 4 MiB.
        for card_bytes in [8 << 20, 16 << 20, 32 << 20] {
            assert_eq!(card_bytes % (4 << 20), 0);
            for k in [Kind::Card, Kind::CardGeometry, Kind::CardTransient, Kind::CardPinned, Kind::CardUpload] {
                assert_eq!(heap_size_for_card_bytes(k as usize, card_bytes), card_bytes);
                assert_eq!(heap_size_for_card_bytes(k as usize, card_bytes) % (4 << 20), 0);
            }
            assert_eq!(heap_size_for_card_bytes(Kind::Upload as usize, card_bytes), 64 << 20);
            assert_eq!(heap_size_for_card_bytes(Kind::ReadBack as usize, card_bytes), 32 << 20);
            assert_eq!(heap_size_for_card_bytes(Kind::Shared as usize, card_bytes), 32 << 20);
            assert_eq!(heap_size_for_card_bytes(Kind::CardTilesFixed as usize, card_bytes), 4 << 20);
        }
    }

    #[test]
    fn card_pools_are_segregated_and_fit_most() {
        for idx in 0..KINDS {
            let k = kind_from_index(idx).expect("every kind index valid");
            assert_eq!(k as usize, idx);
            if k == Kind::CardTilesFixed {
                assert_eq!(heap_size_for(idx, false), 4 << 20);
            } else {
                assert!(heap_size_for(idx, false) >= MOST, "heap_size({k:?}) must accommodate MOST");
            }
            assert_eq!(heap_size(k), heap_size_idx(idx));
            assert_eq!(k.is_card(), is_card_idx(idx));
        }
        assert_eq!(heap_size_for(Kind::Card as usize, true), 16 << 20);
        assert_eq!(heap_size_for(Kind::Upload as usize, true), 64 << 20);
        assert_eq!(MOST.min(heap_size_for(Kind::Card as usize, true)), 16 << 20);
        assert!(kind_from_index(KINDS).is_none());
        // All card pools are 32 MiB (exact multiples of 4 MiB geometry chunks).
        for k in [
            Kind::Card,
            Kind::CardGeometry,
            Kind::CardTransient,
            Kind::CardPinned,
            Kind::CardUpload,
            Kind::CardTexTilesBase,
            Kind::CardTexTilesFine,
        ] {
            assert!(k.is_card());
            assert_eq!(heap_size(k), 32 << 20);
            assert_eq!(heap_size(k) % (4 << 20), 0);
        }
        for k in [Kind::CardTexTilesBase, Kind::CardTexTilesFine] {
            assert_eq!(
                heap_desc(k).Flags,
                D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
            );
            assert_eq!(max_tile_chunk_bytes(k), MOST);
            assert_eq!(heap_size_for_card_bytes(k as usize, 8 << 20), 8 << 20);
            assert_eq!(heap_size_for_card_bytes(k as usize, 16 << 20), 16 << 20);
            assert_eq!(heap_size_for_card_bytes_ex(k as usize, 8 << 20, false), 32 << 20);
        }
        // Ultra-low-VRAM tile pools (`CardGeometry`, `CardTexTilesBase`, `CardTexTilesFine`) default to 4 MiB,
        // honor =0 (keep card_heap_bytes), =2/=8/=16/=32 overrides, and stay untouched
        // above 4,608 MiB or when `LARP_TEXTILES_8MB=0`.
        assert_eq!(parse_env_tile_heap_mb(Some("0")), Some(0));
        assert_eq!(parse_env_tile_heap_mb(Some("2")), Some(2));
        assert_eq!(parse_env_tile_heap_mb(Some("4")), Some(4));
        assert_eq!(parse_env_tile_heap_mb(Some("8")), Some(8));
        assert_eq!(parse_env_tile_heap_mb(Some("3")), None);
        let fig = |mb: u64| crate::cardmem::Figures { budget: mb << 20, system: mb << 20, used: 0 };
        let ulv = resolve_heap_tier_ex(Some(fig(2_494)), None, None, None, None);
        assert_eq!(ulv.geom_heap_bytes, 4 << 20);
        assert_eq!(ulv.textiles_heap_bytes, 4 << 20);
        assert_eq!(
            heap_size_for_tier_ex(4, ulv.card_heap_bytes, true, ulv.geom_heap_bytes, ulv.textiles_heap_bytes),
            4 << 20
        );
        for tex_idx in [9, 10] {
            assert_eq!(
                heap_size_for_tier_ex(tex_idx, ulv.card_heap_bytes, true, ulv.geom_heap_bytes, ulv.textiles_heap_bytes),
                4 << 20
            );
            assert_eq!(
                heap_size_for_tier_ex(tex_idx, ulv.card_heap_bytes, false, ulv.geom_heap_bytes, ulv.textiles_heap_bytes),
                32 << 20
            );
        }
        assert_eq!(
            heap_size_for_tier_ex(0, ulv.card_heap_bytes, true, ulv.geom_heap_bytes, ulv.textiles_heap_bytes),
            8 << 20
        );
        let ulv_off = resolve_heap_tier_ex(Some(fig(2_494)), None, None, Some(0), Some(0));
        assert_eq!(ulv_off.geom_heap_bytes, 8 << 20);
        assert_eq!(ulv_off.textiles_heap_bytes, 8 << 20);
        let ulv_2m = resolve_heap_tier_ex(Some(fig(2_494)), None, None, Some(2), Some(2));
        assert_eq!(ulv_2m.geom_heap_bytes, 2 << 20);
        assert_eq!(ulv_2m.textiles_heap_bytes, 2 << 20);
        let ulv_card_off = resolve_heap_tier_ex(Some(fig(2_494)), Some(false), None, None, None);
        assert_eq!(ulv_card_off.geom_heap_bytes, 32 << 20);
        assert_eq!(ulv_card_off.textiles_heap_bytes, 32 << 20);
        // Non-DXR 8 GB Pascal (`tight_vram && !tight_dxr_vram`, cyc75 `drv_max -294 MiB`,
        // `1% +13.1%`, `0` CreateHeap stalls) gets 8 MiB `CardGeometry` and 4 MiB `CardPinned`
        // heaps while keeping `textiles`/`card` at 32/32 MiB unless overridden.
        let non_ulv = resolve_heap_tier_ex(Some(fig(7_162)), None, None, None, None);
        assert!(non_ulv.tight_vram);
        assert!(!non_ulv.tight_dxr_vram);
        assert_eq!(non_ulv.geom_heap_bytes, 8 << 20);
        assert_eq!(non_ulv.pinned_heap_bytes, 4 << 20);
        assert_eq!(non_ulv.textiles_heap_bytes, 32 << 20);
        assert_eq!(non_ulv.card_heap_bytes, 32 << 20);
        let non_ulv_geom_off = resolve_heap_tier_ex(Some(fig(7_162)), None, None, Some(0), None);
        assert_eq!(non_ulv_geom_off.geom_heap_bytes, 32 << 20);
        let non_ulv_card_off = resolve_heap_tier_ex(Some(fig(7_162)), Some(false), None, None, None);
        assert_eq!(non_ulv_card_off.pinned_heap_bytes, 32 << 20);
        // Ultra-low-VRAM (<= 4,608 MiB) stays at 4 MiB geom heaps and is NOT flagged tight_vram.
        assert!(!ulv.tight_vram);
        // NS3-2.3 `h8` promotion (5060-lead Cycle 20+21 double-sealed): <=8.5 GiB DXR/RT-capable
        // GPUs (RTX 5060 / 5060 Ti 8 GB) auto-enable 8/8/4/16 MiB heaps; 12 GB DXR and 8 GB
        // non-DXR (Pascal) stay at 32 MiB; <=4.5 GiB ultra-low VRAM stays 4/4/4/8 MiB.
        let rtx_8g = resolve_heap_tier_full(Some(fig(7_380)), None, None, None, None, true);
        assert!(!rtx_8g.ultra_low_vram);
        assert!(rtx_8g.tight_dxr_vram);
        assert_eq!(rtx_8g.card_heap_bytes, 16 << 20);
        assert_eq!(rtx_8g.pinned_heap_bytes, 4 << 20);
        assert_eq!(rtx_8g.blas_heap_bytes, 4 << 20);
        assert_eq!(rtx_8g.geom_heap_bytes, 8 << 20);
        assert_eq!(rtx_8g.textiles_heap_bytes, 8 << 20);
        assert_eq!(rtx_8g.rt_tile_heap_bytes, 1 << 20);
        assert!(rtx_8g.rt_tiles_4mb);
        assert_eq!(
            heap_size_for_tier_v2(
                Kind::CardPinned as usize,
                rtx_8g.card_heap_bytes,
                rtx_8g.pinned_heap_bytes,
                rtx_8g.rt_tile_heap_bytes,
                true,
                rtx_8g.geom_heap_bytes,
                rtx_8g.textiles_heap_bytes,
                rtx_8g.fine_textiles_heap_bytes,
            ),
            4 << 20
        );
        assert_eq!(
            heap_size_for_tier_v2(
                Kind::CardTilesFixed as usize,
                rtx_8g.card_heap_bytes,
                rtx_8g.pinned_heap_bytes,
                rtx_8g.rt_tile_heap_bytes,
                true,
                rtx_8g.geom_heap_bytes,
                rtx_8g.textiles_heap_bytes,
                rtx_8g.fine_textiles_heap_bytes,
            ),
            1 << 20
        );
        let rtx_8g_off = resolve_heap_tier_full(Some(fig(7_380)), Some(false), Some(false), None, None, true);
        assert_eq!(rtx_8g_off.card_heap_bytes, 32 << 20);
        assert_eq!(rtx_8g_off.pinned_heap_bytes, 32 << 20);
        assert_eq!(rtx_8g_off.blas_heap_bytes, 32 << 20);
        assert_eq!(rtx_8g_off.geom_heap_bytes, 32 << 20);
        assert_eq!(rtx_8g_off.rt_tile_heap_bytes, 4 << 20);
        assert!(!rtx_8g_off.rt_tiles_4mb);
        let rtx_8g_rt_explicit = resolve_heap_tier_full(Some(fig(7_380)), None, Some(true), None, None, true);
        assert_eq!(rtx_8g_rt_explicit.rt_tile_heap_bytes, 4 << 20);
        let rtx_12g = resolve_heap_tier_full(Some(fig(11_264)), None, None, None, None, true);
        assert!(!rtx_12g.tight_dxr_vram);
        assert_eq!(rtx_12g.card_heap_bytes, 32 << 20);
        assert_eq!(rtx_12g.pinned_heap_bytes, 32 << 20);
        assert_eq!(rtx_12g.blas_heap_bytes, 8 << 20);
        assert_eq!(rtx_12g.geom_heap_bytes, 32 << 20);
        assert_eq!(rtx_12g.rt_tile_heap_bytes, 8 << 20);
        assert!(rtx_12g.rt_tiles_4mb);
        assert_eq!(
            heap_size_for_tier_v3(
                Kind::CardBlas as usize,
                rtx_12g.card_heap_bytes,
                rtx_12g.pinned_heap_bytes,
                rtx_12g.blas_heap_bytes,
                rtx_12g.rt_tile_heap_bytes,
                true,
                rtx_12g.geom_heap_bytes,
                rtx_12g.textiles_heap_bytes,
                rtx_12g.fine_textiles_heap_bytes,
            ),
            8 << 20
        );
        let rtx_12g_rt_off = resolve_heap_tier_full(Some(fig(11_264)), None, Some(false), None, None, true);
        assert!(!rtx_12g_rt_off.rt_tiles_4mb);
        assert_eq!(rtx_12g_rt_off.blas_heap_bytes, 8 << 20);
        let ulv_check = resolve_heap_tier_full(Some(fig(2_494)), None, None, None, None, false);
        assert_eq!(ulv_check.pinned_heap_bytes, 4 << 20);
        assert_eq!(ulv_check.blas_heap_bytes, 4 << 20);
        let ulv_dxr = resolve_heap_tier_full(Some(fig(2_494)), None, None, None, None, true);
        assert_eq!(ulv_dxr.rt_tile_heap_bytes, 4 << 20);
        assert!(ulv_dxr.rt_tiles_4mb);
        assert_eq!(Kind::CardBlas as usize, 11);
        assert_eq!(kind_from_index(11), Some(Kind::CardBlas));
        assert!(Kind::CardBlas.is_card());
        assert_eq!(residency_priority(Kind::CardBlas), crate::residency::Priority::Critical);
        assert_eq!(
            placed_buffer_initial_state(Kind::CardBlas, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE
        );
        assert_eq!(
            placed_buffer_initial_state(Kind::CardBlas, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON
        );
        assert_eq!(spare_cap_for(Kind::CardBlas as usize, false, false), 1);
        assert_eq!(spare_cap_for(Kind::CardBlas as usize, true, false), 0);
        assert_eq!(trim_idle_cap_for(Kind::CardBlas as usize, false, false, true, false), 1);
        assert_eq!(trim_idle_cap_for(Kind::CardBlas as usize, false, false, false, false), 0);
        assert_eq!(burst_recycle_cap_for(Kind::CardBlas as usize, 8 << 20, false, true, true, true), 1);
        assert_eq!(burst_recycle_cap_for(Kind::CardBlas as usize, 8 << 20, true, true, true, true), 0);
        assert_eq!(ulv_check.rt_tile_heap_bytes, 4 << 20);
        let ulv_dxr_check = resolve_heap_tier_full(Some(fig(2_494)), None, None, None, None, true);
        assert_eq!(ulv_dxr_check.pinned_heap_bytes, 4 << 20);
        assert_eq!(ulv_card_off.pinned_heap_bytes, 32 << 20);
        assert_eq!(heap_size(Kind::Upload), 64 << 20);
        assert!(warm_threshold(Kind::Upload) > MOST);
        assert_eq!(warm_threshold(Kind::CardGeometry), 24 << 20);
        assert_eq!(warm_threshold(Kind::CardPinned), 8 << 20);
        assert_eq!(spare_cap_for(Kind::CardGeometry as usize, false, false), 2);
        assert_eq!(spare_cap_for(Kind::CardGeometry as usize, false, true), 1);
        assert_eq!(spare_cap_for(Kind::CardGeometry as usize, true, true), 0);
        assert_eq!(spare_cap_for(Kind::Upload as usize, false, false), 2);
        assert_eq!(trim_idle_cap_for(Kind::Upload as usize, false, false, false, false), 1);
        assert_eq!(trim_idle_cap_for(Kind::Upload as usize, false, false, false, true), 2);
        // CardPinned lazily allows 1 spare when VRAM has headroom (<88%), keeps 1 idle spare
        // & 1 burst slack while VRAM is comfortably calm (<82%), and drops both to 0 once
        // VRAM crosses 82% / tight / pressured.
        assert_eq!(spare_cap_for(Kind::CardPinned as usize, false, false), 1);
        assert_eq!(spare_cap_for(Kind::CardPinned as usize, false, true), 0);
        assert_eq!(spare_cap_for(Kind::CardPinned as usize, true, true), 0);
        assert_eq!(burst_slack_for(Kind::CardPinned as usize, false), 0);
        assert_eq!(burst_slack_for(Kind::CardPinned as usize, true), BURST_SLACK);
        assert_eq!(trim_idle_cap_for(Kind::CardPinned as usize, false, false, true, false), 1);
        assert_eq!(trim_idle_cap_for(Kind::CardPinned as usize, false, false, false, false), 0);
        assert_eq!(trim_idle_cap_for(Kind::CardPinned as usize, false, true, false, false), 0);
        assert_eq!(trim_idle_cap_for(Kind::CardPinned as usize, true, false, true, true), 0);
        assert_eq!(spare_cap_for(Kind::CardUpload as usize, false, false), 1);
        assert_eq!(spare_cap_for(Kind::CardUpload as usize, false, true), 0);
        assert_eq!(spare_cap_for(Kind::CardUpload as usize, true, true), 0);
        assert_eq!(burst_slack_for(Kind::CardUpload as usize, false), 0);
        assert_eq!(burst_slack_for(Kind::CardUpload as usize, true), BURST_SLACK);
        for k in [Kind::Card, Kind::CardTransient] {
            assert_eq!(spare_cap_for(k as usize, false, false), 1);
            assert_eq!(spare_cap_for(k as usize, true, true), 0);
        }
        assert!(KINDS <= u16::BITS as usize);
    }

    #[test]
    fn idle_hysteresis_retains_burst_slack_and_respects_vram_pressure() {
        // Without pressure, Upload (spare_cap=2) absorbs up to 2 + BURST_SLACK empties
        // without immediate DestroyHeap thrash, and sheds immediately once above ceiling.
        assert!(!should_release_immediately(Kind::Upload as usize, 2, 2, false, false));
        assert!(!should_release_immediately(Kind::Upload as usize, 3, 2, false, false));
        assert!(!should_release_immediately(Kind::Upload as usize, 2 + BURST_SLACK, 2, false, false));
        assert!(should_release_immediately(Kind::Upload as usize, 2 + BURST_SLACK + 1, 2, false, false));

        // CardPinned / CardUpload have 0 burst slack when not calm, 1 when calm (<82% VRAM).
        assert!(should_release_immediately(Kind::CardPinned as usize, 1, 0, false, false));
        assert!(!should_release_immediately(Kind::CardPinned as usize, 1, 1, false, false));
        assert!(should_release_immediately(Kind::CardPinned as usize, 2, 1, false, false));
        assert!(!should_release_immediately(Kind::CardPinned as usize, 2, 1, false, true));
        assert!(should_release_immediately(Kind::CardPinned as usize, 3, 1, false, true));
        assert!(should_release_immediately(Kind::CardUpload as usize, 1, 0, false, false));
        assert!(!should_release_immediately(Kind::CardUpload as usize, 2, 1, false, true));

        // Under VRAM pressure, card pools shed immediately whenever empty_count > spare_cap (0).
        assert!(!should_release_immediately(Kind::Card as usize, 0, 0, true, false));
        assert!(should_release_immediately(Kind::Card as usize, 1, 0, true, false));
        assert!(should_release_immediately(Kind::CardPinned as usize, 1, 0, true, true));

        // Idle expiration holds for IDLE_MS when not calm, IDLE_MS_CALM_CARD when calm,
        // and expires immediately under card pressure.
        assert!(!idle_expired(Some(10_000), 10_000 + IDLE_MS - 1, false, false));
        assert!(idle_expired(Some(10_000), 10_000 + IDLE_MS, false, false));
        assert!(!idle_expired(Some(10_000), 10_000 + IDLE_MS_CALM_CARD - 1, false, true));
        assert!(idle_expired(Some(10_000), 10_000 + IDLE_MS_CALM_CARD, false, true));
        assert!(idle_expired(Some(10_000), 10_001, true, true));

        // `calm_card_vram_for` requires card pool, !low_vram, and sampled usage < CALM_CARD_VRAM_PERCENT.
        assert!(calm_card_vram_for(Kind::CardPinned as usize, false, Some(69)));
        assert!(calm_card_vram_for(Kind::CardTransient as usize, false, Some(81)));
        assert!(!calm_card_vram_for(Kind::CardPinned as usize, false, Some(82)));
        assert!(!calm_card_vram_for(Kind::CardPinned as usize, true, Some(50)));
        assert!(!calm_card_vram_for(Kind::CardPinned as usize, false, None));
        assert!(!calm_card_vram_for(Kind::Upload as usize, false, Some(50)));

        // `CardTransient` retains its single spare while >= 64 MiB below hard DXGI budget
        // (even on `< 10 GiB` `low_vram()` hardware) unless urgent_trim or settling is active;
        // other card pools stay strict.
        let hs = 16 << 20;
        let budget = 6_915 << 20;
        assert!(!card_transient_has_headroom_for(budget, hs, 0));
        assert!(card_transient_has_headroom_for(6_653 << 20, hs, budget));
        assert!(card_transient_has_headroom_for(budget - hs - (64 << 20), hs, budget));
        assert!(!card_transient_has_headroom_for(budget - hs - (64 << 20) + 1, hs, budget));
        assert!(!card_pressure_for(Kind::CardTransient as usize, false, false, true, false, true, true));
        assert!(!card_pressure_for(Kind::CardTransient as usize, false, true, true, false, true, true));
        assert!(card_pressure_for(Kind::CardTransient as usize, false, false, true, false, true, false));
        assert!(card_pressure_for(Kind::CardTransient as usize, true, false, false, false, false, true));
        assert!(card_pressure_for(Kind::CardTransient as usize, false, false, false, true, false, true));
        assert!(card_pressure_for(Kind::Card as usize, false, false, true, false, false, true));
        assert!(card_pressure_for(Kind::CardGeometry as usize, false, false, false, false, true, true));
        assert!(!card_pressure_for(Kind::Upload as usize, true, true, true, true, true, false));
    }

    #[test]
    fn burst_recycle_caps_and_card_transient_prewarm_headroom() {
        let mib = 1u64 << 20;
        // `ultra_low_vram` (3 GB Maxwell), non-tight (>8.5 GiB), unfocused, and over-budget always return 0.
        for k in [Kind::CardTransient, Kind::CardPinned, Kind::CardTilesFixed] {
            assert_eq!(burst_recycle_cap_for(k as usize, mib, true, true, true, true), 0);
            assert_eq!(burst_recycle_cap_for(k as usize, mib, false, false, true, true), 0);
            assert_eq!(burst_recycle_cap_for(k as usize, mib, false, true, false, true), 0);
            assert_eq!(burst_recycle_cap_for(k as usize, mib, false, true, true, false), 0);
        }
        // Tight non-ultra-low (8 GB) focused and below hard DXGI budget keeps <= 28 MiB across the 3 pools.
        assert_eq!(burst_recycle_cap_for(Kind::CardTransient as usize, 16 * mib, false, true, true, true), 1);
        assert_eq!(burst_recycle_cap_for(Kind::CardPinned as usize, 4 * mib, false, true, true, true), 2);
        assert_eq!(burst_recycle_cap_for(Kind::CardPinned as usize, 8 * mib, false, true, true, true), 1);
        assert_eq!(burst_recycle_cap_for(Kind::CardTilesFixed as usize, 1 * mib, false, true, true, true), 4);
        assert_eq!(burst_recycle_cap_for(Kind::CardTilesFixed as usize, 4 * mib, false, true, true, true), 1);
        // Tight >8.5 GiB (16 GB 4K HW-RT >=88% target, <=budget, BNT-084) keeps 1 each (<=68 MiB).
        assert_eq!(burst_recycle_cap_for(Kind::CardTransient as usize, 32 * mib, false, true, true, true), 1);
        assert_eq!(burst_recycle_cap_for(Kind::CardPinned as usize, 32 * mib, false, true, true, true), 1);
        assert_eq!(burst_recycle_cap_for(Kind::CardTilesFixed as usize, 4 * mib, false, true, true, true), 1);
        assert_eq!(burst_recycle_cap_for(Kind::Card as usize, 16 * mib, false, true, true, true), 0);
        assert_eq!(burst_recycle_cap_for(Kind::CardGeometry as usize, 8 * mib, false, true, true, true), 0);

        // `may_prewarm_card_for` lifts `may_grow` ONLY for `CardTransient` / non-ultra-low
        // `CardTilesFixed` (`BNT-180`) with 64 MiB headroom.
        assert!(may_prewarm_card_for(Kind::Card as usize, true, false));
        assert!(!may_prewarm_card_for(Kind::Card as usize, false, true));
        assert!(!may_prewarm_card_for(Kind::CardPinned as usize, false, true));
        assert!(may_prewarm_card_for(Kind::CardTransient as usize, false, true));
        assert!(!may_prewarm_card_for(Kind::CardTransient as usize, false, false));
        assert!(may_prewarm_card_for(Kind::CardTilesFixed as usize, false, true));
        assert!(!may_prewarm_card_for(Kind::CardTilesFixed as usize, false, false));
        assert!(!card_pressure_for(Kind::CardTilesFixed as usize, false, true, true, false, true, true));
        assert!(card_pressure_for(Kind::CardTilesFixed as usize, false, true, true, false, true, false));
        assert!(card_pressure_for(Kind::CardTilesFixed as usize, true, false, false, false, false, true));
        assert!(card_pressure_for(Kind::CardTilesFixed as usize, false, false, false, true, false, true));
        assert_eq!(effective_card_spare_cap(Kind::CardTilesFixed as usize, false, true, true), 1);
        assert_eq!(effective_card_spare_cap(Kind::CardTilesFixed as usize, false, true, false), 0);
        assert_eq!(effective_card_spare_cap(Kind::CardTilesFixed as usize, true, true, true), 0);
        assert_eq!(effective_card_spare_cap(Kind::CardTilesFixed as usize, false, false, false), RAYS_SPARES);

        // Release & trim_idle retain up to `burst_cap` for `IDLE_MS` and shed excess immediately.
        assert!(!release_now_with_burst(Kind::CardPinned as usize, 1, 0, 2, true, false));
        assert!(!release_now_with_burst(Kind::CardPinned as usize, 2, 0, 2, true, false));
        assert!(release_now_with_burst(Kind::CardPinned as usize, 3, 0, 2, true, false));
        assert!(release_now_with_burst(Kind::CardPinned as usize, 1, 0, 0, true, false));
        assert!(trim_idle_slot_pressure(true, 3, 2));
        assert!(!trim_idle_slot_pressure(true, 2, 2));
        assert!(trim_idle_slot_pressure(true, 1, 0));
        assert!(!trim_idle_slot_pressure(false, 3, 0));
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::ready();
        let attempt = creation.begin(|| start).unwrap();
        assert_eq!(creation.begin(|| start), Some(attempt));
        assert_eq!(
            creation.failed(attempt, Some(E_OUTOFMEMORY), || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert!(!creation.is_ready());
        let due = start + HEAP_RETRY_DELAY;
        assert!(!creation.can_grow(|| due - Duration::from_millis(1)));
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        assert!(creation.can_grow(|| due));
        let retry = creation.begin(|| due).unwrap();
        assert!(!creation.can_grow(|| due));
        assert_eq!(creation.begin(|| due), None);
        assert_eq!(creation.failed(retry, Some(E_OUTOFMEMORY), || due), None);
        let next_due = due + HEAP_RETRY_DELAY;
        let retry2 = creation.begin(|| next_due).unwrap();
        assert!(creation.succeeded(retry2));
        assert!(creation.is_ready());
        // Non-OOM failure permanently refuses.
        assert_eq!(
            creation.failed(retry2, Some(HRESULT(-1)), || next_due),
            Some(CreationNotice::Refused)
        );
        assert!(!creation.can_grow(|| next_due + Duration::from_secs(60)));
    }

    #[test]
    fn of_two_heaps_one_is_the_fuller_and_never_both() {
        let heaps = [(0, 12), (1, 12), (2, 4), (3, 16)];
        for a in heaps {
            for b in heaps {
                assert_eq!(fuller(a, b) ^ fuller(b, a), a != b, "{a:?} {b:?}");
            }
        }
        assert!(fuller((2, 4), (0, 12)) && fuller((0, 12), (1, 12)));
    }

    #[test]
    fn placed_buffer_initial_state_normalizes_buffers_to_d3d12_rules() {
        for kind in [Kind::Card, Kind::CardGeometry, Kind::CardTransient, Kind::CardPinned] {
            assert_eq!(
                placed_buffer_initial_state(kind, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON
            );
            assert_eq!(
                placed_buffer_initial_state(kind, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE
            );
        }
        for kind in [Kind::Shared, Kind::CardUpload] {
            assert_eq!(
                placed_buffer_initial_state(kind, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE),
                D3D12_RESOURCE_STATE_COMMON
            );
            assert_eq!(
                placed_buffer_initial_state(kind, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON
            );
        }
        assert_eq!(
            placed_buffer_initial_state(Kind::Upload, D3D12_RESOURCE_STATE_COMMON),
            D3D12_RESOURCE_STATE_GENERIC_READ
        );
        assert_eq!(
            placed_buffer_initial_state(Kind::ReadBack, D3D12_RESOURCE_STATE_COMMON),
            D3D12_RESOURCE_STATE_COPY_DEST
        );
    }

    #[test]
    fn loss_of_distinguishes_removed_device_from_healthy_oom() {
        use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_OUTOFMEMORY};
        for code in [E_INVALIDARG, E_OUTOFMEMORY, E_FAIL] {
            assert!(!loss_of(&code.into(), || Ok(())), "{code:?}");
        }
        assert!(loss_of(&E_OUTOFMEMORY.into(), || Err(DXGI_ERROR_DEVICE_REMOVED.into())));
        assert!(loss_of(&E_FAIL.into(), || Err(DXGI_ERROR_DEVICE_HUNG.into())));
        assert!(!loss_of(&E_INVALIDARG.into(), || Err(E_FAIL.into())));
        assert!(loss_of(&DXGI_ERROR_DEVICE_REMOVED.into(), || panic!("must not query")));
        assert!(loss_of(&DXGI_ERROR_DEVICE_RESET.into(), || Err(E_FAIL.into())));
        assert!(!loss_of(&DXGI_ERROR_DEVICE_HUNG.into(), || Ok(())));
    }

    #[test]
    fn cooldown_preserves_one_empty_card_spare() {
        for kind in [Kind::Card, Kind::CardGeometry, Kind::CardTransient, Kind::CardPinned, Kind::CardUpload] {
            let k = kind as usize;
            assert_eq!(spare_cap_with_cooldown(k, 0, true), 0);
            assert_eq!(spare_cap_with_cooldown(k, 0, false), 1);
            assert_eq!(spare_cap_with_cooldown(k, 2, false), 2);
        }
        // PC pools are unaffected by card cooldown clamping.
        assert_eq!(spare_cap_with_cooldown(Kind::Upload as usize, 0, false), 0);
    }

    #[test]
    fn critical_pressure_and_over_target_retire_pc_spares() {
        use crate::commit_pressure::CommitPressure;
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        assert_eq!(pc_spare_limit_for(CommitPressure::Normal, Some(8 * GIB), Some(8 * GIB)), 1);
        assert_eq!(pc_spare_limit_for(CommitPressure::Critical, Some(8 * GIB), Some(8 * GIB)), 0);
        assert_eq!(pc_spare_limit_for(CommitPressure::Normal, Some(2560 * MIB - 1), Some(8 * GIB)), 0);
        assert_eq!(pc_spare_limit_for(CommitPressure::Normal, Some(2560 * MIB), Some(GIB - 1)), 0);
        assert_eq!(pc_spare_limit_for(CommitPressure::Normal, Some(2560 * MIB), Some(GIB)), 1);

        // At pc_limit == 0 (critical), Upload, ReadBack, and Shared drop to 0 spares while card pools are untouched.
        for k in [Kind::Upload, Kind::ReadBack, Kind::Shared] {
            assert_eq!(effective_pc_spare_cap(k as usize, 1, 0, false), 0);
            assert_eq!(effective_pc_spare_cap(k as usize, 2, 0, true), 0);
        }
        assert_eq!(effective_pc_spare_cap(Kind::Card as usize, 1, 0, false), 1);

        // When card is over target (non-critical commit), ReadBack & Shared trim to 0 while Upload keeps spares.
        assert_eq!(effective_pc_spare_cap(Kind::ReadBack as usize, 1, 1, true), 0);
        assert_eq!(effective_pc_spare_cap(Kind::Shared as usize, 1, 1, true), 0);
        assert_eq!(effective_pc_spare_cap(Kind::Upload as usize, 2, 1, true), 2);
        assert_eq!(effective_pc_spare_cap(Kind::ReadBack as usize, 1, 1, false), 1);
    }

    #[test]
    fn upload_warm_fix_holds_calm_8s_and_retries_only_when_needed() {
        use crate::commit_pressure::CommitPressure;
        const GIB: u64 = 1 << 30;
        let up = Kind::Upload as usize;

        assert!(parse_upload_warm_fix(None));
        assert!(parse_upload_warm_fix(Some("1")));
        assert!(parse_upload_warm_fix(Some("")));
        for off in ["0", " off ", "false", "NO"] {
            assert!(!parse_upload_warm_fix(Some(off)), "{off}");
        }

        // Calm Upload requires fix ON, Upload kind, !low_ram, Normal commit, and >= 4 GiB headroom & RAM.
        assert!(calm_upload_for(true, up, false, CommitPressure::Normal, Some(4 * GIB), Some(4 * GIB)));
        assert!(!calm_upload_for(false, up, false, CommitPressure::Normal, Some(8 * GIB), Some(8 * GIB)));
        assert!(!calm_upload_for(true, Kind::ReadBack as usize, false, CommitPressure::Normal, Some(8 * GIB), Some(8 * GIB)));
        assert!(!calm_upload_for(true, up, true, CommitPressure::Normal, Some(8 * GIB), Some(8 * GIB)));
        assert!(!calm_upload_for(true, up, false, CommitPressure::Tight, Some(8 * GIB), Some(8 * GIB)));
        assert!(!calm_upload_for(true, up, false, CommitPressure::Critical, Some(8 * GIB), Some(8 * GIB)));
        assert!(!calm_upload_for(true, up, false, CommitPressure::Normal, Some(4 * GIB - 1), Some(8 * GIB)));
        assert!(!calm_upload_for(true, up, false, CommitPressure::Normal, Some(8 * GIB), Some(4 * GIB - 1)));
        assert!(!calm_upload_for(true, up, false, CommitPressure::Normal, None, Some(8 * GIB)));
        assert!(!calm_upload_for(true, up, false, CommitPressure::Normal, Some(8 * GIB), None));

        // 8 s calm Upload hold vs 2.5 s standard/pressure vs 15 s calm card.
        assert_eq!(idle_ms_for_class(false, IdleClass::Standard), 2_500);
        assert_eq!(idle_ms_for_class(false, IdleClass::CalmUpload), 8_000);
        assert_eq!(idle_ms_for_class(false, IdleClass::CalmCard), 15_000);
        assert_eq!(idle_ms_for_class(true, IdleClass::CalmUpload), 0);
        assert!(!idle_expired_class(Some(10_000), 17_999, false, IdleClass::CalmUpload));
        assert!(idle_expired_class(Some(10_000), 18_000, false, IdleClass::CalmUpload));
        assert!(idle_expired_class(Some(10_000), 12_500, false, IdleClass::Standard));
        assert!(idle_expired_class(Some(10_000), 10_001, true, IdleClass::CalmUpload));

        // Retry policy: waits & retries only when fix ON, spare genuinely needed, and below cap.
        assert_eq!(upload_warm_busy_action(true, true, 0), UploadWarmBusyAction::WaitAndRetry);
        assert_eq!(upload_warm_busy_action(true, true, UPLOAD_WARM_MAX_RETRIES - 1), UploadWarmBusyAction::WaitAndRetry);
        assert_eq!(upload_warm_busy_action(true, true, UPLOAD_WARM_MAX_RETRIES), UploadWarmBusyAction::Drop);
        assert_eq!(upload_warm_busy_action(true, false, 0), UploadWarmBusyAction::Drop);
        assert_eq!(upload_warm_busy_action(false, true, 0), UploadWarmBusyAction::Drop);

        // `trim_idle_cap_for(Upload)` follows `calm_upload_for`: 2 only when calm & fix ON, else 1.
        let cap_for = |fix_on, low, pressure, commit_hr, ram| {
            let calm = calm_upload_for(fix_on, up, low, pressure, commit_hr, ram);
            trim_idle_cap_for(up, false, false, false, calm)
        };
        assert_eq!(cap_for(true, false, CommitPressure::Normal, Some(8 * GIB), Some(8 * GIB)), 2);
        assert_eq!(cap_for(false, false, CommitPressure::Normal, Some(8 * GIB), Some(8 * GIB)), 1);
        assert_eq!(cap_for(true, true, CommitPressure::Normal, Some(8 * GIB), Some(8 * GIB)), 1);
        assert_eq!(cap_for(true, false, CommitPressure::Tight, Some(8 * GIB), Some(8 * GIB)), 1);
        assert_eq!(cap_for(true, false, CommitPressure::Critical, Some(8 * GIB), Some(8 * GIB)), 1);
        assert_eq!(cap_for(true, false, CommitPressure::Normal, Some(4 * GIB - 1), Some(8 * GIB)), 1);
        assert_eq!(cap_for(true, false, CommitPressure::Normal, Some(8 * GIB), Some(4 * GIB - 1)), 1);

        // `offer_idle_policy_for` honors `cap=2` + 8 s `CalmUpload` only for calm Upload when pc_limit > 0.
        assert_eq!(offer_idle_policy_for(up, 1, true), (2, IdleClass::CalmUpload));
        assert_eq!(offer_idle_policy_for(up, 1, false), (1, IdleClass::Standard));
        assert_eq!(offer_idle_policy_for(up, 0, true), (0, IdleClass::Standard));
        assert_eq!(offer_idle_policy_for(Kind::ReadBack as usize, 1, true), (1, IdleClass::Standard));
        assert_eq!(offer_idle_policy_for(Kind::Shared as usize, 1, true), (1, IdleClass::Standard));
    }

    #[test]
    fn offer_idle_pc_with_policy_honors_calm_upload_8s_and_low_ram_trim() {
        let up = Kind::Upload as usize;
        let rb = Kind::ReadBack as usize;
        let t0 = 10_000u64;
        // Exact 3.18 s gap observed on 32 GiB `pc-gtx1080` between f=16360 and f=16411.
        let t_gap = t0 + 3_180;

        // Calm Upload with 2 spares at 3.18 s: keeps both (cap=2) and reports Deferred.
        let mut two = vec![Some(t0), Some(t_gap)];
        let outcome = offer_idle_pc_with_policy(&mut two, 2, up, 1, true, t_gap, |_| true, |&t| Some(t), |_| None);
        assert_eq!(outcome, OfferOutcome::Deferred);
        assert_eq!(two, vec![Some(t0), Some(t_gap)]);

        // Calm Upload with 2 spares below 2.5 s: legacy wouldn't evict either, so NoneEligible.
        let mut fresh = vec![Some(t0), Some(t0 + 1_000)];
        let outcome = offer_idle_pc_with_policy(&mut fresh, 2, up, 1, true, t0 + 2_000, |_| true, |&t| Some(t), |_| None);
        assert_eq!(outcome, OfferOutcome::NoneEligible);
        assert_eq!(fresh.len(), 2);

        // Calm Upload with 3 spares all at 3.18 s: held by 8 s CalmUpload window, reports Deferred.
        let mut three_warm = vec![Some(t0), Some(t0), Some(t0)];
        let outcome = offer_idle_pc_with_policy(&mut three_warm, 3, up, 1, true, t_gap, |_| true, |&t| Some(t), |_| None);
        assert_eq!(outcome, OfferOutcome::Deferred);
        assert_eq!(three_warm, vec![Some(t0), Some(t0), Some(t0)]);

        // Calm Upload with 3 spares once 8 s elapsed: offers exactly one, leaving 2 warm.
        let mut three_old = vec![Some(t0), Some(t0 + 5_000), Some(t0 + 6_000)];
        let mut popped = None;
        let outcome = offer_idle_pc_with_policy(&mut three_old, 3, up, 1, true, t0 + 8_000, |_| true, |&t| Some(t), |v| {
            popped = Some(v);
            None
        });
        assert_eq!(outcome, OfferOutcome::Offered);
        assert_eq!(popped, Some(t0));
        assert_eq!(three_old, vec![None, Some(t0 + 5_000), Some(t0 + 6_000)]);

        // LOW_RAM / pressure / kill-switch OFF (`upload_calm=false`) with 2 spares at 3.18 s:
        // trims immediately down to pc_limit=1 after 2.5 s!
        let mut pressured = vec![Some(t0), Some(t_gap)];
        let outcome = offer_idle_pc_with_policy(&mut pressured, 2, up, 1, false, t_gap, |_| true, |&t| Some(t), |_| None);
        assert_eq!(outcome, OfferOutcome::Offered);
        assert_eq!(pressured, vec![None, Some(t_gap)]);

        // Critical commit/RAM pressure (`pc_limit=0`): trims immediately even before 2.5 s.
        let mut critical = vec![Some(t0)];
        let outcome = offer_idle_pc_with_policy(&mut critical, 1, up, 0, false, t0 + 1, |_| true, |&t| Some(t), |_| None);
        assert_eq!(outcome, OfferOutcome::Offered);
        assert_eq!(critical, vec![None]);

        // ReadBack is unaffected by `upload_calm=true` and still trims at 2.5 s to pc_limit=1.
        let mut readback = vec![Some(t0), Some(t_gap)];
        let outcome = offer_idle_pc_with_policy(&mut readback, 2, rb, 1, true, t_gap, |_| true, |&t| Some(t), |_| None);
        assert_eq!(outcome, OfferOutcome::Offered);
        assert_eq!(readback, vec![None, Some(t_gap)]);
    }

    #[test]
    fn offer_idle_spare_keeps_entry_when_queue_busy_and_pops_when_ready() {
        let mut heaps = vec![Some(10u64), Some(20u64)];
        // Queue busy: restores heap unchanged.
        assert!(!offer_idle_spare(&mut heaps, |&v| v == 20, Some));
        assert_eq!(heaps, vec![Some(10), Some(20)]);
        // Queue ready: removes exactly one matching idle heap.
        let mut taken = None;
        assert!(offer_idle_spare(&mut heaps, |&v| v == 20, |v| {
            taken = Some(v);
            None
        }));
        assert_eq!(taken, Some(20));
        assert_eq!(heaps, vec![Some(10), None]);
    }

    #[test]
    fn textiles_base_and_fine_arenas_are_distinct_and_reclaim_independently() {
        assert_ne!(Kind::CardTexTilesBase, Kind::CardTexTilesFine);
        assert_eq!(Kind::CardTexTilesBase as usize, 9);
        assert_eq!(Kind::CardTexTilesFine as usize, 10);
        assert_eq!(kind_from_index(9), Some(Kind::CardTexTilesBase));
        assert_eq!(kind_from_index(10), Some(Kind::CardTexTilesFine));
        assert!(Kind::CardTexTilesBase.is_card());
        assert!(Kind::CardTexTilesFine.is_card());
        assert_eq!(
            residency_priority(Kind::CardTexTilesBase),
            crate::residency::Priority::Critical
        );
        assert_eq!(
            residency_priority(Kind::CardTexTilesFine),
            crate::residency::Priority::Critical
        );
        assert_eq!(
            residency_priority_for(Kind::CardGeometry, 3_017),
            crate::residency::Priority::Normal
        );
        assert_eq!(
            residency_priority_for(Kind::CardGeometry, 4_096),
            crate::residency::Priority::Normal
        );
        assert_eq!(
            residency_priority_for(Kind::CardGeometry, 8_192),
            crate::residency::Priority::Critical
        );
        assert_eq!(
            residency_priority_for(Kind::Card, 3_017),
            crate::residency::Priority::Critical
        );
        assert_eq!(
            spare_cap_for(Kind::CardTexTilesBase as usize, false, false),
            1
        );
        assert_eq!(
            spare_cap_for(Kind::CardTexTilesFine as usize, false, false),
            1
        );
        assert_eq!(
            spare_cap_for(Kind::CardTexTilesFine as usize, true, false),
            0
        );
        assert_eq!(
            spare_cap_for(Kind::CardTexTilesFine as usize, false, true),
            0
        );
        assert_eq!(
            heap_desc(Kind::CardTexTilesBase).Flags,
            heap_desc(Kind::CardTexTilesFine).Flags
        );
        assert_eq!(
            heap_desc(Kind::Card).Flags,
            D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
        );
        let base_stats = tile_arena_stats(Kind::CardTexTilesBase);
        let fine_stats = tile_arena_stats(Kind::CardTexTilesFine);
        assert_eq!(fine_stats.empty_heaps_reclaimed, fine_tile_heaps_reclaimed());
        assert_eq!(
            base_stats.empty_heaps_reclaimed,
            GONE_BY_KIND[Kind::CardTexTilesBase as usize].load(Ordering::Relaxed)
        );
    }

    #[test]
    fn cold_heap_residency_policy_and_pool_slot_container_shrink() {
        // Warm focused heap (< 15 s) stays Keep even under >75% pressure.
        assert_eq!(cold_heap_action(COLD_HEAP_DEMOTE_MS - 1, true, true, true, true), ColdHeapAction::Keep);
        // >75% pressure + >= 15 s idle above spare_cap retires immediately.
        assert_eq!(cold_heap_action(COLD_HEAP_DEMOTE_MS, true, true, true, true), ColdHeapAction::Retire);
        // Retained card heap >= 15 s idle (calm or within spare_cap) demotes to LOW.
        assert_eq!(cold_heap_action(COLD_HEAP_DEMOTE_MS, true, false, true, false), ColdHeapAction::DemoteLow);
        assert_eq!(cold_heap_action(COLD_HEAP_DEMOTE_MS, true, true, true, false), ColdHeapAction::DemoteLow);
        // Retained PC heap < 60 s stays Keep (already Priority::Low).
        assert_eq!(cold_heap_action(COLD_HEAP_DEMOTE_MS, true, false, false, false), ColdHeapAction::Keep);
        // >= 60 s idle OR focus loss always retires.
        assert_eq!(cold_heap_action(COLD_HEAP_RETIRE_MS, true, false, true, false), ColdHeapAction::Retire);
        assert_eq!(cold_heap_action(0, false, false, true, false), ColdHeapAction::Retire);

        // Trailing None slots are popped and capacity shrinks on focus loss / empty pool.
        let mut slots: Vec<Option<u32>> = Vec::with_capacity(32);
        slots.extend([Some(1), None, Some(2), None, None]);
        assert_eq!(shrink_pool_slots(&mut slots, false), 2);
        assert_eq!(slots, vec![Some(1), None, Some(2)]);
        slots[0] = None;
        slots[2] = None;
        assert_eq!(shrink_pool_slots(&mut slots, true), 3);
        assert!(slots.is_empty());
        assert_eq!(slots.capacity(), 0);
    }

    #[test]
    fn fine_tile_arenas_shrink_below_32mb_and_small_card_buffer_heaps_stay_compact() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        // NS3-2.2: CardTexTilesFine is 8 MiB on >= 10 GiB, 4 MiB on < 10 GiB (never 32 MiB!).
        assert_eq!(fine_tile_pool_heap_bytes_for(12 * GIB, 32 * MIB, None), 8 * MIB);
        assert_eq!(fine_tile_pool_heap_bytes_for(16 * GIB, 32 * MIB, None), 8 * MIB);
        assert_eq!(fine_tile_pool_heap_bytes_for(8 * GIB, 16 * MIB, None), 4 * MIB);
        assert_eq!(fine_tile_pool_heap_bytes_for(3 * GIB, 8 * MIB, None), 4 * MIB);
        assert_eq!(
            heap_size_for_tier_full(
                Kind::CardTexTilesFine as usize,
                32 * MIB,
                true,
                32 * MIB,
                32 * MIB,
                8 * MIB,
            ),
            8 * MIB
        );
        // W23C-3: < 10 GiB card buffer heaps are <= 64 MiB (32/16/8 MiB).
        assert!(card_heap_bytes_for(false, true, None) <= 64 * MIB);
        assert!(card_heap_bytes_for(true, false, None) <= 64 * MIB);
        assert!(card_heap_bytes_for(false, false, None) <= 64 * MIB);
        // Explicit LARP_TEXTILES_HEAP_MB=4 overrides fine arena cleanly.
        assert_eq!(fine_tile_pool_heap_bytes_for(12 * GIB, 32 * MIB, Some(4)), 4 * MIB);

        // W22C-6 (#1422): <10 GiB RT small-buffer heaps cover <= 4 MiB RT pieces cleanly.
        assert!(rays_heaps_for(None, 8 * GIB));
        assert!(rays_heaps_for(None, 9 * GIB));
        assert!(!rays_heaps_for(None, 10 * GIB));
        assert!(!rays_heaps_for(None, 12 * GIB));
        assert!(!rays_heaps_for(None, 0));
        assert!(rays_heaps_for(Some(true), 16 * GIB));
        assert!(!rays_heaps_for(Some(false), 6 * GIB));
        assert_eq!(RAYS_HEAP, 8 * MIB);
        assert_eq!(RAYS_MOST, 4 * MIB);
        assert_eq!(RAYS_SPARES, 4);

        let rt_pick = take_rays_first(Kind::Card, crate::hostmem::Pool::RayTracing, 2 * MIB, true, |k| Some(k));
        assert_eq!(rt_pick, Some((Kind::CardTilesFixed, Kind::CardTilesFixed)));
        let rt_big = take_rays_first(Kind::Card, crate::hostmem::Pool::RayTracing, 8 * MIB, true, |k| Some(k));
        assert_eq!(rt_big, Some((Kind::Card, Kind::Card)));
        let non_rt = take_rays_first(Kind::Card, crate::hostmem::Pool::Geometry, 2 * MIB, true, |k| Some(k));
        assert_eq!(non_rt, Some((Kind::Card, Kind::Card)));
    }

    #[test]
    fn over_budget_grace_retains_8gb_recycle_caps_and_drains_on_oom_critical_unfocused_or_expiry() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let since = AtomicU64::new(0);

        // (a) Single atomic tracks continuous over-budget duration from 0 ms (incl. t=0),
        // resets immediately to 0 when used <= budget, and starts a fresh window on re-entry.
        assert_eq!(step_over_budget_ms(&since, false, 0), 0);
        assert_eq!(since.load(Ordering::Relaxed), 0);
        assert_eq!(step_over_budget_ms(&since, true, 0), 0);
        assert_eq!(step_over_budget_ms(&since, true, OVER_BUDGET_GRACE_MS - 1), OVER_BUDGET_GRACE_MS - 1);
        assert_eq!(step_over_budget_ms(&since, true, OVER_BUDGET_GRACE_MS), OVER_BUDGET_GRACE_MS);
        assert_eq!(step_over_budget_ms(&since, false, OVER_BUDGET_GRACE_MS + 10), 0);
        assert_eq!(since.load(Ordering::Relaxed), 0);
        assert_eq!(step_over_budget_ms(&since, true, 50_000), 0);
        assert_eq!(step_over_budget_ms(&since, true, 51_999), 1_999);
        assert_eq!(step_over_budget_ms(&since, true, 52_000), 2_000);
        assert!(OVER_BUDGET_GRACE_MS < IDLE_MS);

        // Soft OverBudget (< 2_000 ms) while focused, non-critical, !device_lost retains
        // <= 28 MiB recycle caps on 4.5..=8.5 GiB across drain_empty_heaps_now & trim_empty_over_budget.
        assert!(over_budget_grace_active(false, true, false, false, 0));
        assert!(over_budget_grace_active(false, true, false, false, OVER_BUDGET_GRACE_MS - 1));
        assert!(recycle_budget_allows(true, false, false, true, false, false, OVER_BUDGET_GRACE_MS - 1));
        assert_eq!(
            drain_empty_keep_for(Kind::CardTransient as usize, 16 * MIB, false, false, true, true, true, 0),
            1
        );
        assert_eq!(
            drain_empty_keep_for(Kind::CardPinned as usize, 4 * MIB, false, false, true, true, true, 0),
            2
        );
        assert_eq!(
            drain_empty_keep_for(Kind::CardTilesFixed as usize, MIB, false, false, true, true, true, 0),
            4
        );
        assert_eq!(
            trim_empty_over_budget_keep_for(Kind::CardPinned as usize, 4 * MIB, false, true, true, true, true),
            2
        );
        // Speculative prewarming NEVER opens over budget (strictly recycle-only).
        assert!(!card_transient_has_headroom_for(8_192 * MIB, 16 * MIB, 8_000 * MIB));
        assert!(!may_prewarm_card_for(Kind::CardTransient as usize, false, false));

        // (b) Immediate drain to 0 on is_oom, CommitPressure::Critical, device_lost, unfocused,
        // unknown budget, or over_budget_ms >= 2_000.
        assert!(!over_budget_grace_active(true, true, false, false, 0));
        assert!(!over_budget_grace_active(false, false, false, false, 0));
        assert!(!over_budget_grace_active(false, true, true, false, 0));
        assert!(!over_budget_grace_active(false, true, false, true, 0));
        assert!(!over_budget_grace_active(false, true, false, false, OVER_BUDGET_GRACE_MS));

        assert!(!recycle_budget_allows(false, true, false, true, false, false, 0));
        assert!(!recycle_budget_allows(true, false, true, true, false, false, 0));
        assert!(!recycle_budget_allows(true, false, false, false, false, false, 0));
        assert!(!recycle_budget_allows(true, false, false, true, true, false, 0));
        assert!(!recycle_budget_allows(true, false, false, true, false, true, 0));
        assert!(!recycle_budget_allows(true, false, false, true, false, false, OVER_BUDGET_GRACE_MS));
        // Below-budget still works while focused/non-critical, and fails closed on OOM/Critical/unfocused.
        assert!(recycle_budget_allows(true, true, false, true, false, false, 0));
        assert!(!recycle_budget_allows(true, true, true, true, false, false, 0));
        assert!(!recycle_budget_allows(true, true, false, true, true, false, 0));
        assert!(!recycle_budget_allows(true, true, false, false, false, false, 0));

        for k in [Kind::CardTransient, Kind::CardPinned, Kind::CardTilesFixed] {
            assert_eq!(drain_empty_keep_for(k as usize, 4 * MIB, true, false, true, true, true, 0), 0);
            assert_eq!(drain_empty_keep_for(k as usize, 4 * MIB, false, false, true, false, true, 0), 0);
            assert_eq!(drain_empty_keep_for(k as usize, 4 * MIB, false, false, true, true, false, 0), 0);
            assert_eq!(
                trim_empty_over_budget_keep_for(k as usize, 4 * MIB, false, true, true, false, true),
                0
            );
        }
        // PC ReadBack/Shared always drain to 0; Upload retains 1 recycle-only spare on
        // non-OOM dips when >= 512 MiB commit/RAM remain, and drains to 0 on OOM / <512 MiB.
        assert_eq!(drain_empty_keep_for(Kind::ReadBack as usize, 64 * MIB, false, false, true, true, true, 1), 0);
        assert_eq!(drain_empty_keep_for(Kind::Shared as usize, 64 * MIB, false, false, true, true, true, 1), 0);
        assert_eq!(drain_empty_keep_for(Kind::Upload as usize, 64 * MIB, false, false, true, true, true, 1), 1);
        assert_eq!(drain_empty_keep_for(Kind::Upload as usize, 64 * MIB, false, false, true, true, true, 0), 0);
        assert_eq!(drain_empty_keep_for(Kind::Upload as usize, 64 * MIB, true, false, true, true, true, 1), 0);

        assert_eq!(upload_recycle_limit_for(false, true, 0, Some(512 * MIB), Some(512 * MIB)), 1);
        assert_eq!(upload_recycle_limit_for(false, true, 0, Some(512 * MIB - 1), Some(GIB)), 0);
        assert_eq!(upload_recycle_limit_for(false, true, 0, Some(GIB), Some(512 * MIB - 1)), 0);
        assert_eq!(upload_recycle_limit_for(false, true, 0, None, Some(GIB)), 0);
        assert_eq!(upload_recycle_limit_for(false, true, 0, Some(GIB), None), 0);
        assert_eq!(upload_recycle_limit_for(true, true, 1, Some(8 * GIB), Some(8 * GIB)), 0);
        assert_eq!(upload_recycle_limit_for(false, false, 1, Some(8 * GIB), Some(8 * GIB)), 0);
        assert_eq!(upload_recycle_limit_for(false, true, 1, Some(8 * GIB), Some(8 * GIB)), 1);
        assert_eq!(effective_pc_limit_for_kind(Kind::Upload as usize, 0, 1), 1);
        assert_eq!(effective_pc_limit_for_kind(Kind::ReadBack as usize, 0, 1), 0);
        assert_eq!(effective_pc_limit_for_kind(Kind::Shared as usize, 0, 1), 0);
        assert!(should_release_immediately(Kind::Upload as usize, 2, 1, true, false));
        assert!(!should_release_immediately(Kind::Upload as usize, 1, 1, true, false));

        // CardGeometry <= 4 MiB keeps 1 recycle-only spare on non-OOM focused pressure
        // when !Critical and >= 512 MiB commit/RAM remain; >4 MiB, OOM, !focused, Critical,
        // unknown probes, or <512 MiB all drain strictly to 0.
        let norm = crate::commit_pressure::CommitPressure::Normal;
        let crit = crate::commit_pressure::CommitPressure::Critical;
        assert_eq!(geom_recycle_limit_for(4 * MIB, false, true, norm, Some(512 * MIB), Some(512 * MIB)), 1);
        assert_eq!(geom_recycle_limit_for(8 * MIB, false, true, norm, Some(8 * GIB), Some(8 * GIB)), 0);
        assert_eq!(geom_recycle_limit_for(4 * MIB, true, true, norm, Some(8 * GIB), Some(8 * GIB)), 0);
        assert_eq!(geom_recycle_limit_for(4 * MIB, false, false, norm, Some(8 * GIB), Some(8 * GIB)), 0);
        assert_eq!(geom_recycle_limit_for(4 * MIB, false, true, crit, Some(8 * GIB), Some(8 * GIB)), 0);
        assert_eq!(geom_recycle_limit_for(4 * MIB, false, true, norm, Some(512 * MIB - 1), Some(GIB)), 0);
        assert_eq!(geom_recycle_limit_for(4 * MIB, false, true, norm, Some(GIB), Some(512 * MIB - 1)), 0);
        assert_eq!(geom_recycle_limit_for(4 * MIB, false, true, norm, None, Some(GIB)), 0);
        assert_eq!(geom_recycle_limit_for(4 * MIB, false, true, norm, Some(GIB), None), 0);
        assert!(!release_now_with_burst(Kind::CardGeometry as usize, 1, 0, 1, true, false));
        assert!(release_now_with_burst(Kind::CardGeometry as usize, 2, 0, 1, true, false));
        assert!(!trim_idle_slot_pressure(true, 1, 1));
        assert!(trim_idle_slot_pressure(true, 2, 1));

        // (c) <= 4.5 GiB Maxwell (ultra_low_vram = true) and > 8.5 GiB (tight_vram = false)
        // stay strictly untouched (keep == 0 even during < 2_000 ms soft grace).
        for k in [Kind::CardTransient, Kind::CardPinned, Kind::CardTilesFixed] {
            assert_eq!(drain_empty_keep_for(k as usize, 4 * MIB, false, true, true, true, true, 0), 0);
            assert_eq!(drain_empty_keep_for(k as usize, 4 * MIB, false, true, false, true, true, 0), 0);
            assert_eq!(drain_empty_keep_for(k as usize, 4 * MIB, false, false, false, true, true, 0), 0);
            assert_eq!(
                trim_empty_over_budget_keep_for(k as usize, 4 * MIB, true, false, true, true, true),
                0
            );
            assert_eq!(
                trim_empty_over_budget_keep_for(k as usize, 4 * MIB, false, false, true, true, true),
                0
            );
        }
    }

    #[test]
    fn retire_queue_flush_and_tight_bypass_semantics() {
        let ms = Duration::from_millis;
        // Driver-yield pacing yields up to 2 ms unless empty, flushing, or short+deep backlog.
        assert_eq!(retire_dealloc_pause(ms(1), 5, false, false), ms(1));
        assert_eq!(retire_dealloc_pause(ms(25), 5, false, false), RETIRE_MAX_PAUSE);
        assert_eq!(retire_dealloc_pause(ms(1), 0, false, false), Duration::ZERO);
        assert_eq!(retire_dealloc_pause(ms(1), 5, false, true), Duration::ZERO);
        assert_eq!(
            retire_dealloc_pause(ms(1), RETIRE_URGENT_QUEUE_DEPTH, true, false),
            ms(1)
        );
        assert_eq!(
            retire_dealloc_pause(ms(1), RETIRE_URGENT_QUEUE_DEPTH + 1, true, false),
            Duration::ZERO
        );

        // Bypass deferral for Card when flushing, VRAM short (CommitPressure::Critical,
        // device_lost, or over_budget_ms >= 2_000), or forced (OOM cooldown).
        assert!(!should_bypass_heap_deferral(true, false, false, false));
        assert!(should_bypass_heap_deferral(true, true, false, false));
        assert!(should_bypass_heap_deferral(true, false, true, false));
        assert!(should_bypass_heap_deferral(true, false, false, true));
        assert!(!should_bypass_heap_deferral(false, false, true, true));
        assert!(should_bypass_heap_deferral(false, true, false, false));

        // Selective flush drains only Card entries when include_pc=false, or all when include_pc=true.
        let mut q = VecDeque::from([(true, 1u32), (false, 2), (true, 3), (false, 4)]);
        let card_only = drain_retired_matching(&mut q, false, |&(is_card, _)| is_card);
        assert_eq!(card_only, vec![(true, 1), (true, 3)]);
        assert_eq!(q.into_iter().collect::<Vec<_>>(), vec![(false, 2), (false, 4)]);

        let mut q2 = VecDeque::from([(true, 1u32), (false, 2), (true, 3)]);
        let all = drain_retired_matching(&mut q2, true, |&(is_card, _)| is_card);
        assert_eq!(all, vec![(true, 1), (false, 2), (true, 3)]);
        assert!(q2.is_empty());
    }

    #[test]
    fn card_pinned_pool_slot_and_breakdown_accounting() {
        use super::{card_pinned_pool_slot, note_card_pinned_piece_in, Kind};
        use crate::hostmem::Pool;
        use std::sync::atomic::{AtomicU64, Ordering};

        assert_eq!(card_pinned_pool_slot(Pool::Copies), 0);
        assert_eq!(card_pinned_pool_slot(Pool::Bind), 1);
        assert_eq!(card_pinned_pool_slot(Pool::RayTracing), 2);
        assert_eq!(card_pinned_pool_slot(Pool::Textures), 3);
        assert_eq!(card_pinned_pool_slot(Pool::AliasPool), 3);

        let slots = [const { AtomicU64::new(0) }; 4];
        note_card_pinned_piece_in(&slots, Kind::Card, Pool::Copies, 4 << 20, true);
        note_card_pinned_piece_in(&slots, Kind::CardTransient, Pool::Bind, 2 << 20, true);
        assert_eq!(slots.iter().map(|a| a.load(Ordering::Relaxed)).collect::<Vec<_>>(), vec![0, 0, 0, 0]);

        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::Copies, 8 << 20, true);
        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::Bind, 2 << 20, true);
        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::RayTracing, 16 << 20, true);
        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::Textures, 1 << 20, true);
        assert_eq!(
            slots.iter().map(|a| a.load(Ordering::Relaxed)).collect::<Vec<_>>(),
            vec![8 << 20, 2 << 20, 16 << 20, 1 << 20]
        );

        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::Copies, 8 << 20, false);
        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::Bind, 2 << 20, false);
        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::RayTracing, 16 << 20, false);
        note_card_pinned_piece_in(&slots, Kind::CardPinned, Pool::Textures, 1 << 20, false);
        assert_eq!(slots.iter().map(|a| a.load(Ordering::Relaxed)).collect::<Vec<_>>(), vec![0, 0, 0, 0]);
    }
}
