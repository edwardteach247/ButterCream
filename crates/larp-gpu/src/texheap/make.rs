//! `LARP_TEX_MAKE=off|recycle|ahead` + `LARP_TEX_RECYCLE_SHARDED=1` (default ON):
//! - `recycle` (auto-enabled on >= 10 GiB GPUs): parks dropped mip-handle textures by
//!   host resource shape in a 64-shard non-blocking cache with dynamic VRAM-headroom-gated
//!   ceilings (`2 MiB -> 512 KiB -> 128 KiB -> 0` on 12 GiB; `256 MiB / 2 MiB` on 16+ GiB)
//!   and hands them back to matching makes once their last submission has finished,
//!   skipping `CreatePlacedResource` + D3D12MA pool-mutex allocation overhead.
//!   Textures rejected at drop time only because an external COM ref (`HostList`/`KeptSlots`)
//!   is still live return `ParkOutcome::Deferred(DeferredPark)` so `larp-reaper` re-parks
//!   them straight into the shard with `started = 0` once the GPU fence completes.
//!   Evicted proactively on VRAM tier transitions (`trim_for_vram`) and in a single batch
//!   before kept textures under VRAM budget pressure (`evict_for_budget`), dropping to
//!   `0 MiB` at `>= 95%` / over target on 12 GiB GPUs.
//! - `ahead`: `recycle` plus an off-thread worker that pre-creates mip-handle
//!   textures as soon as a kept-store miss opens a change.
//! - `off` / `0`: disables parking and pre-creation.

use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATES, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::FastMap;

pub(crate) const KIND_MIP: u8 = 0;
pub(crate) const KIND_LOADED: u8 = 1;
pub(crate) const KIND_PLACED: u8 = 2;

fn parse_mode(text: &str) -> Option<u8> {
    match text.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" => Some(0),
        "recycle" | "1" => Some(1),
        "ahead" => Some(2),
        _ => None,
    }
}

/// Env toggle for the 64-shard non-blocking recycler + dynamic VRAM tiers + `DeferredPark`
/// (`LARP_TEX_RECYCLE_SHARDED=1`, default ON). Setting `0`/`off`/`false`/`no` falls back to
/// single-shard blocking lock, static legacy limits, and no deferred re-parking.
fn sharded_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !matches!(
            std::env::var("LARP_TEX_RECYCLE_SHARDED")
                .map(|v| v.trim().to_ascii_lowercase())
                .as_deref(),
            Ok("0" | "false" | "off" | "no")
        )
    })
}

/// Small-texture-only legacy recycler limits (used when `LARP_TEX_RECYCLE_SHARDED=0` in mode `3`).
const SMALL_ONLY_MAX_BYTES: u64 = 128 << 10;
const SMALL_ONLY_CAP_BYTES: u64 = 32 << 20;

/// 13.5 GiB target threshold separating 16+ GiB GPUs from 12 GiB-class GPUs (`14_495_514_624`).
const HIGH_VRAM_TARGET: u64 = (13 << 30) + (512 << 20);
const TIER_HIGH_MAX_ITEM: u64 = 2 << 20;
const TIER_MID_MAX_ITEM: u64 = 512 << 10;
const TIER_TIGHT_MAX_ITEM: u64 = 128 << 10;
const TIER_HIGH_CAP_16G: u64 = 256 << 20;
const TIER_HIGH_CAP_12G: u64 = 64 << 20;
const TIER_MID_CAP_12G: u64 = 48 << 20;
const TIER_TIGHT_CAP_12G: u64 = 32 << 20;
/// Bounded tiny-texture floor (`BNT-181`/`BNT-179`): keeps `<= 128 KiB` (`pool=3..6`
/// `SMALL_TINY_BASE` + `pool=7..8` `SMALL_MID_BASE`, matching `shim.cpp`'s
/// `SMALL_MID_SPLIT_BYTES`) textures recycled in `<= 4–8 MiB` (`< 0.2%` of VRAM)
/// even on `<= 8 GiB` GPUs and near/over budget, bypassing fixed ~12–55 ms
/// `CreatePlacedResource` WDDM device-lock spikes that stall `Place::Execute` and
/// `CardWait`. Routine soft/urgent trims preserve this floor; only true `is_oom`
/// emergency reclaim or explicit `LARP_TEX_RECYCLE_MB=0` drains shards to `0 MiB`.
const TINY_FLOOR_MAX_ITEM: u64 = 128 << 10;
const TINY_FLOOR_CAP: u64 = 4 << 20;
const TINY_FLOOR_CAP_5G: u64 = 6 << 20;
const LOW_VRAM_SMALL_CAP: u64 = 8 << 20;
const LOW_VRAM_5G_TARGET: u64 = 5 << 30;

/// Auto-enable full `recycle` (`1`) on >= 16 GiB GPUs (VRAM target >= 13.5 GiB),
/// bounded/dynamic `recycle` (`3`) on 10–13.5 GiB GPUs, and tiny `<= 128 KiB`
/// `recycle` (`4`) on <= 8 GiB GPUs (4–8 MiB cap, `DeferredPark` enabled).
fn default_mode_for_target(target: Option<u64>) -> u8 {
    const MID_VRAM_SMALL_RECYCLE: u64 = 9 << 30;
    match target {
        Some(t) if t >= HIGH_VRAM_TARGET => 1,
        Some(t) if t >= MID_VRAM_SMALL_RECYCLE => 3,
        Some(_) => 4,
        None => 0,
    }
}

/// Resolves `LARP_TEX_MAKE` and whether the result is safe to latch:
/// explicit env overrides latch immediately; auto mode waits until the first
/// DXGI `cardmem` sample (`target.is_some()`) so pre-init texture creation
/// cannot permanently pin auto recycling to OFF (`0`).
fn resolve_mode(env: Option<&str>, target: Option<u64>) -> (u8, bool, bool) {
    match env.map(str::trim) {
        None | Some("") => (default_mode_for_target(target), target.is_some(), false),
        Some(text) => match parse_mode(text) {
            Some(m) => (m, true, false),
            None => (0, true, true),
        },
    }
}

fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    if let Some(&m) = MODE.get() {
        return m;
    }
    let env = std::env::var("LARP_TEX_MAKE").ok();
    let target = crate::cardmem::cached_figures().map(|f| f.target());
    let (m, should_latch, invalid) = resolve_mode(env.as_deref(), target);
    if !should_latch {
        return m;
    }
    *MODE.get_or_init(|| {
        if invalid && let Some(text) = env.as_deref().map(str::trim) {
            tracing::warn!(value = %text, "LARP_TEX_MAKE: off, recycle, or ahead; anything else is off");
        }
        let sharded = sharded_enabled();
        if m == 1 {
            tracing::info!(
                cap_mb = recycle_cap() >> 20,
                sharded,
                "LARP_TEX_MAKE=recycle: shape-keyed texture park enabled"
            );
        } else if m == 2 {
            tracing::info!(
                cap_mb = recycle_cap() >> 20,
                sharded,
                "LARP_TEX_MAKE=ahead: shape-keyed texture park + off-thread pre-creation enabled"
            );
        } else if m == 3 {
            if sharded {
                tracing::info!(
                    cap_mb = recycle_cap_override().unwrap_or(TIER_HIGH_CAP_12G) >> 20,
                    max_kb = TIER_HIGH_MAX_ITEM >> 10,
                    "LARP_TEX_MAKE=auto(sharded-dynamic): 64-shard VRAM-gated texture recycler active"
                );
            } else {
                tracing::info!(
                    cap_mb = SMALL_ONLY_CAP_BYTES >> 20,
                    max_kb = SMALL_ONLY_MAX_BYTES >> 10,
                    "LARP_TEX_MAKE=auto(small-4k): bounded small-texture recycler active"
                );
            }
        } else if m == 4 {
            tracing::info!(
                cap_mb = LOW_VRAM_SMALL_CAP >> 20,
                floor_mb = TINY_FLOOR_CAP >> 20,
                max_kb = TINY_FLOOR_MAX_ITEM >> 10,
                sharded,
                "LARP_TEX_MAKE=auto(tiny-128k): bounded <=128KiB sharded texture recycler active for <=8GiB GPU"
            );
        }
        m
    })
}

#[inline]
pub(crate) fn recycle_on() -> bool {
    mode() >= 1
}

#[inline]
pub(crate) fn ahead_on() -> bool {
    mode() == 2
}

#[inline]
fn default_recycle_cap_for_target(target: Option<u64>) -> u64 {
    const MID_VRAM_TARGET: u64 = 9 << 30;
    const HIGH_VRAM_TARGET_CAP: u64 = 13 << 30;
    match target {
        Some(t) if t >= HIGH_VRAM_TARGET_CAP => 256 << 20,
        Some(t) if t >= MID_VRAM_TARGET => 128 << 20,
        Some(_) => 64 << 20,
        None => 128 << 20,
    }
}

fn recycle_cap_override() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LARP_TEX_RECYCLE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb < (1 << 20))
            .map(|mb| mb << 20)
    })
}

#[inline]
pub(crate) fn recycle_cap() -> u64 {
    if let Some(bytes) = recycle_cap_override() {
        return bytes;
    }
    let target = crate::cardmem::cached_figures().map(|f| f.target());
    default_recycle_cap_for_target(target)
}

/// Computes dynamic `(cap_bytes, max_item_bytes)` from lock-free VRAM headroom:
/// - `used_pct >= 95` OR `over_target`: `(0, 0)` (0 MiB parked at/near 12 GiB ceiling!).
/// - `target >= 13.5 GiB` (16+ GiB GPUs): `max_item = 2 MiB`, `cap = 256 MiB` (or override).
/// - 12 GiB `< 75%` (not settling): `max_item = 2 MiB`, `cap = 64 MiB` (or override).
/// - 12 GiB `75–84%` (not settling): `max_item = 512 KiB` (unpins `pools[1]`), `cap = 48 MiB`.
/// - 12 GiB `85–94%` OR `settling`: `max_item = 128 KiB` (4K pools only), `cap = 32 MiB`.
#[inline]
fn tiny_floor_cap_for(target: Option<u64>, cap_override: Option<u64>) -> u64 {
    let base = if target.is_some_and(|t| t < LOW_VRAM_5G_TARGET) {
        TINY_FLOOR_CAP
    } else {
        TINY_FLOOR_CAP_5G
    };
    cap_override.map_or(base, |c| c.min(base))
}

/// Active tiny-texture floor preserved across routine soft/non-OOM urgent budget
/// trims so `pool=3..8` (`<= 128 KiB`) shapes keep bypassing `CreatePlacedResource`
/// WDDM lock convoys. Returns `0` when recycling or the floor is disabled.
#[inline]
pub(crate) fn tiny_floor_bytes() -> u64 {
    let m = mode();
    if m == 0 || m == 1 || m == 2 {
        return 0;
    }
    let target = crate::cardmem::cached_figures().map(|f| f.target());
    tiny_floor_cap_for(target, recycle_cap_override())
}

#[inline]
fn dynamic_limits_for(
    m: u8,
    target: Option<u64>,
    used_pct: Option<u32>,
    over_target: bool,
    settling: bool,
    cap_override: Option<u64>,
) -> (u64, u64) {
    if m == 0 {
        return (0, 0);
    }
    if m == 4 {
        let base_cap = if over_target
            || used_pct.is_some_and(|pct| pct >= 95)
            || target.is_some_and(|t| t < LOW_VRAM_5G_TARGET)
        {
            tiny_floor_cap_for(target, cap_override)
        } else {
            cap_override.map_or(LOW_VRAM_SMALL_CAP, |c| c.min(LOW_VRAM_SMALL_CAP))
        };
        return (base_cap, TINY_FLOOR_MAX_ITEM.min(base_cap));
    }
    if over_target || used_pct.is_some_and(|pct| pct >= 95) {
        if m == 3 {
            let cap = tiny_floor_cap_for(target, cap_override);
            return (cap, TINY_FLOOR_MAX_ITEM.min(cap));
        }
        return (0, 0);
    }
    if target.is_some_and(|t| t >= HIGH_VRAM_TARGET) {
        let cap = cap_override.unwrap_or(TIER_HIGH_CAP_16G);
        return (cap, TIER_HIGH_MAX_ITEM.min(cap));
    }
    if settling || used_pct.is_some_and(|pct| pct >= 85) {
        let cap = cap_override.map_or(TIER_TIGHT_CAP_12G, |c| c.min(TIER_TIGHT_CAP_12G));
        return (cap, TIER_TIGHT_MAX_ITEM.min(cap));
    }
    if used_pct.is_some_and(|pct| pct >= 75) {
        let cap = cap_override.map_or(TIER_MID_CAP_12G, |c| c.min(TIER_MID_CAP_12G));
        return (cap, TIER_MID_MAX_ITEM.min(cap));
    }
    let cap = cap_override.unwrap_or(TIER_HIGH_CAP_12G);
    (cap, TIER_HIGH_MAX_ITEM.min(cap))
}

#[inline]
fn current_limits() -> (u64, u64) {
    let m = mode();
    if m == 0 {
        return (0, 0);
    }
    if !sharded_enabled() {
        return match m {
            3 => (recycle_cap_override().unwrap_or(SMALL_ONLY_CAP_BYTES), SMALL_ONLY_MAX_BYTES),
            4 => {
                let cap = recycle_cap_override().map_or(TINY_FLOOR_CAP, |c| c.min(TINY_FLOOR_CAP));
                (cap, TINY_FLOOR_MAX_ITEM.min(cap))
            }
            _ => {
                let c = recycle_cap();
                (c, c)
            }
        };
    }
    let figs = crate::cardmem::cached_figures();
    let target = figs.map(|f| f.target());
    let over_target = figs.is_some_and(|f| f.used > f.target());
    let used_pct = crate::cardmem::used_target_percent();
    dynamic_limits_for(
        m,
        target,
        used_pct,
        over_target,
        crate::cardmem::settling(),
        recycle_cap_override(),
    )
}

/// Exact shape key of a host `D3D12_RESOURCE_DESC`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    dim: i32,
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
    format: i32,
    samples: u32,
    flags: i32,
}

/// `D3D12_RESOURCE_FLAG_USE_TIGHT_ALIGNMENT` (`0x400`, Agility SDK 1.616+): added
/// transparently inside `d3d12ma/shim.cpp` during `CreatePlacedResource`, so
/// `ID3D12Resource::GetDesc().Flags` carries it while the caller's `desc` does not.
const USE_TIGHT_ALIGNMENT_FLAG: i32 = 0x400;

fn key(d: &D3D12_RESOURCE_DESC) -> Key {
    Key {
        dim: d.Dimension.0,
        width: d.Width,
        height: d.Height,
        depth: d.DepthOrArraySize,
        mips: d.MipLevels,
        format: d.Format.0,
        samples: d.SampleDesc.Count,
        flags: d.Flags.0 & !USE_TIGHT_ALIGNMENT_FLAG,
    }
}

#[inline]
fn fast_hash(k: Key) -> u64 {
    let mut h = k.width.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (u64::from(k.height) << 32) | u64::from(k.dim as u32);
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (u64::from(k.depth) << 48) | (u64::from(k.mips) << 32) | u64::from(k.format as u32);
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= (u64::from(k.samples) << 32) | u64::from(k.flags as u32);
    h ^= h >> 31;
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^ (h >> 27)
}

// ---------------------------------------------------------------- ahead worker

static AHEAD: OnceLock<Option<Mutex<std::sync::mpsc::Sender<std::sync::Weak<crate::texevents::Hosted>>>>> =
    OnceLock::new();

pub(crate) fn ahead(hosted: &std::sync::Arc<crate::texevents::Hosted>) {
    if !ahead_on() {
        return;
    }
    let tx = AHEAD.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<std::sync::Weak<crate::texevents::Hosted>>();
        let spawned = std::thread::Builder::new().name("larp-texmake-ahead".into()).spawn(move || {
            for weak in rx {
                let Some(h) = weak.upgrade() else { continue };
                if h.made().is_some() || h.unmade() {
                    continue;
                }
                h.make_ahead();
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(tx)),
            Err(e) => {
                tracing::warn!(error = %e, "LARP_TEX_MAKE=ahead: failed to start worker");
                None
            }
        }
    });
    if let Some(tx) = tx {
        let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send(std::sync::Arc::downgrade(hosted));
    }
}

// ---------------------------------------------------------------- 64-shard recycle cache

const NUM_SHARDS: usize = 64;

#[repr(align(64))]
struct CachePadded<T>(T);

struct Parked<T = ID3D12Resource> {
    seq: u64,
    texture: T,
    bytes: u64,
    started: u64,
    state: D3D12_RESOURCE_STATES,
}

struct Shard<T = ID3D12Resource> {
    by: FastMap<Key, VecDeque<Parked<T>>>,
    bytes: u64,
}

impl<T> Default for Shard<T> {
    fn default() -> Self {
        Self { by: FastMap::default(), bytes: 0 }
    }
}

enum PopReady<T> {
    Hit(Parked<T>),
    Empty,
    NotReady,
}

impl<T> Shard<T> {
    #[inline]
    fn is_empty(&self) -> bool {
        self.by.is_empty()
    }

    /// Inserts a newly parked entry (monotonically non-decreasing `started`) at the back.
    fn insert_back(&mut self, k: Key, p: Parked<T>) {
        self.bytes = self.bytes.saturating_add(p.bytes);
        self.by.entry(k).or_default().push_back(p);
    }

    /// Inserts an already GPU-finished (`started == 0`) deferred entry at the front so
    /// `q.front()` always remains the earliest-ready entry.
    fn insert_front(&mut self, k: Key, p: Parked<T>) {
        self.bytes = self.bytes.saturating_add(p.bytes);
        self.by.entry(k).or_default().push_front(p);
    }

    /// Pops the front entry for `k` if its submission has already completed (`started <= finished`).
    fn pop_ready(&mut self, k: Key, finished: u64) -> PopReady<T> {
        let Some(q) = self.by.get_mut(&k) else {
            return PopReady::Empty;
        };
        let Some(front) = q.front() else {
            return PopReady::Empty;
        };
        if front.started > finished {
            return PopReady::NotReady;
        }
        let Some(p) = q.pop_front() else {
            return PopReady::Empty;
        };
        if q.is_empty() {
            self.by.remove(&k);
        }
        self.bytes = self.bytes.saturating_sub(p.bytes);
        PopReady::Hit(p)
    }

    /// Pops the lowest-`seq` entry in this shard. Deferred re-parks take a
    /// fresh `seq` and insert at the front, so a deque is not seq-sorted:
    /// the minimum may sit in the interior, so scan every entry.
    fn pop_oldest(&mut self) -> Option<Parked<T>> {
        let mut best: Option<(Key, usize, u64)> = None;
        for (&k, q) in &self.by {
            for (idx, p) in q.iter().enumerate() {
                if best.is_none_or(|(_, _, s)| p.seq < s) {
                    best = Some((k, idx, p.seq));
                }
            }
        }
        let (k, idx, _) = best?;
        let q = self.by.get_mut(&k)?;
        let p = q.remove(idx)?;
        if q.is_empty() {
            self.by.remove(&k);
        }
        self.bytes = self.bytes.saturating_sub(p.bytes);
        Some(p)
    }

    /// Evicts every entry in this shard larger than `max_item`, appending payloads to `evicted`.
    /// Returns `(freed_bytes, remaining_max_item_bytes)`.
    fn evict_above(&mut self, max_item: u64, evicted: &mut Vec<T>) -> (u64, u64) {
        let mut freed = 0u64;
        let mut remaining_max = 0u64;
        self.by.retain(|_, q| {
            let mut i = 0;
            while i < q.len() {
                if q[i].bytes > max_item {
                    if let Some(p) = q.remove(i) {
                        freed += p.bytes;
                        evicted.push(p.texture);
                    }
                } else {
                    remaining_max = remaining_max.max(q[i].bytes);
                    i += 1;
                }
            }
            !q.is_empty()
        });
        self.bytes = self.bytes.saturating_sub(freed);
        (freed, remaining_max)
    }
}

static SHARDS: [CachePadded<Mutex<Option<Shard<ID3D12Resource>>>>; NUM_SHARDS] =
    [const { CachePadded(Mutex::new(None)) }; NUM_SHARDS];
/// Bitmask of non-empty shards (bit `s` is set/cleared strictly under `SHARDS[s]`).
static NONEMPTY_MASK: AtomicU64 = AtomicU64::new(0);
static PARKED_BYTES: AtomicU64 = AtomicU64::new(0);
static EVICT_CURSOR: AtomicUsize = AtomicUsize::new(0);
static NEXT_SEQ: AtomicU64 = AtomicU64::new(0);
/// Upper bound on the largest single texture size currently parked (fast-path gate for `trim_for_vram`).
static MAX_PARKED_ITEM: AtomicU64 = AtomicU64::new(0);
static MBZ: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static MISS_EMPTY: AtomicU64 = AtomicU64::new(0);
static MISS_FENCE: AtomicU64 = AtomicU64::new(0);
static MISS_CONTENDED: AtomicU64 = AtomicU64::new(0);
static PARK_DROP_OVER_MAX: AtomicU64 = AtomicU64::new(0);
static PARK_DROP_QUEUED: AtomicU64 = AtomicU64::new(0);
static PARK_DROP_STATE: AtomicU64 = AtomicU64::new(0);
static PARK_DROP_CONTENDED: AtomicU64 = AtomicU64::new(0);
static PARK_DEFERRED: AtomicU64 = AtomicU64::new(0);
static PARK_DEFERRED_OK: AtomicU64 = AtomicU64::new(0);
static PARK_DEFERRED_REF: AtomicU64 = AtomicU64::new(0);
static PARK_DEFERRED_CAP: AtomicU64 = AtomicU64::new(0);
static PARK_DEFERRED_CONTENDED: AtomicU64 = AtomicU64::new(0);
static EVICT_CAP_DROPS: AtomicU64 = AtomicU64::new(0);
static WAITING_LEN: AtomicUsize = AtomicUsize::new(0);
static WAIT_OK: AtomicU64 = AtomicU64::new(0);
static WAIT_DROP: AtomicU64 = AtomicU64::new(0);

/// Bounded queue holding `DeferredPark` entries that still have an external COM ref
/// (primarily `descriptor::host::KeptSlots`, which stores raw `ID3D12Resource` without
/// `Arc<Hosted>`) until that holder drops its ref. Adds `0` extra VRAM while `ref >= 2`
/// (already pinned alive by the external holder) and `<= ~224 KiB` CPU RAM.
const WAITING_PARK_CAP: usize = 4096;
const WAITING_DRAIN_PER_SUBMIT: usize = 256;

struct WaitingPark {
    kind: u8,
    key: Key,
    texture: ID3D12Resource,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
}

static WAITING_PARK: Mutex<VecDeque<WaitingPark>> = Mutex::new(VecDeque::new());

fn push_waiting_park(entry: WaitingPark) {
    let mut dropped = None;
    {
        let Ok(mut q) = WAITING_PARK.try_lock() else {
            PARK_DEFERRED_CONTENDED.fetch_add(1, Relaxed);
            return;
        };
        if q.len() >= WAITING_PARK_CAP {
            dropped = q.pop_front();
        }
        q.push_back(entry);
        WAITING_LEN.store(q.len(), Release);
    }
    if let Some(old) = dropped {
        WAIT_DROP.fetch_add(1, Relaxed);
        drop(old);
    }
}

/// Inserts a ready-to-park `ID3D12Resource` into `SHARDS[s]` (at the front when `front == true`
/// for `started == 0` entries, or back for newly-stamped `started = submissions().0` entries so
/// `q.front()` stays monotonically non-decreasing), evicting oldest in-shard entries when over
/// `cap`. Returns `(evicted, total_after)` so callers drop COM handles outside all shard locks.
fn insert_into_shard(
    key: Key,
    texture: ID3D12Resource,
    bytes: u64,
    started: u64,
    state: D3D12_RESOURCE_STATES,
    cap: u64,
    front: bool,
) -> Result<(Vec<ID3D12Resource>, u64), ID3D12Resource> {
    let s = shard_idx(key);
    let Ok(mut guard) = SHARDS[s].0.try_lock() else {
        return Err(texture);
    };
    let mut evicted = Vec::new();
    let shard = guard.get_or_insert_with(Shard::default);
    let cur_total = PARKED_BYTES.load(Relaxed);
    let mut freed_here = 0u64;
    while cur_total.saturating_sub(freed_here).saturating_add(bytes) > cap && !shard.is_empty() {
        let Some(p) = shard.pop_oldest() else { break };
        freed_here += p.bytes;
        evicted.push(p.texture);
    }
    if freed_here > 0 {
        if shard.is_empty() {
            NONEMPTY_MASK.fetch_and(!(1u64 << s), Release);
        }
        let _ = sub_parked_bytes(freed_here);
        EVICT_CAP_DROPS.fetch_add(evicted.len() as u64, Relaxed);
    }
    let seq = NEXT_SEQ.fetch_add(1, Relaxed) + 1;
    let parked = Parked { seq, texture, bytes, started, state };
    if front {
        shard.insert_front(key, parked);
    } else {
        shard.insert_back(key, parked);
    }
    NONEMPTY_MASK.fetch_or(1u64 << s, Release);
    let after = PARKED_BYTES.fetch_add(bytes, Relaxed).saturating_add(bytes);
    MAX_PARKED_ITEM.fetch_max(bytes, Relaxed);
    Ok((evicted, after))
}

/// Checks up to `WAITING_DRAIN_PER_SUBMIT` entries (or all entries when `force_drop_all`)
/// and promotes any whose external COM ref has cleared (`com_refcount == 1`) straight
/// into `SHARDS[s]` stamped with `submissions().0` so GPU-fence safety holds regardless
/// of which holder dropped ref #2.
fn drain_waiting_park(cap: u64, max_item: u64, force_drop_all: bool) {
    if WAITING_LEN.load(Acquire) == 0 {
        return;
    }
    let batch: Vec<WaitingPark> = {
        let mut q = if force_drop_all {
            WAITING_PARK.lock().unwrap_or_else(|e| e.into_inner())
        } else {
            let Ok(g) = WAITING_PARK.try_lock() else { return };
            g
        };
        if q.is_empty() {
            WAITING_LEN.store(0, Release);
            return;
        }
        let n = if force_drop_all { q.len() } else { q.len().min(WAITING_DRAIN_PER_SUBMIT) };
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(item) = q.pop_front() {
                out.push(item);
            }
        }
        WAITING_LEN.store(q.len(), Release);
        out
    };
    if force_drop_all || cap == 0 || !recycle_on() || !sharded_enabled() {
        let count = batch.len() as u64;
        if count > 0 {
            for item in &batch {
                let _ = crate::texheap::mark_leaving(&item.texture);
            }
            WAIT_DROP.fetch_add(count, Relaxed);
            crate::host::retire_release(0, batch);
        }
        return;
    }
    let started = crate::host::submissions().0;
    let mut still_waiting = Vec::new();
    let mut evicted = Vec::new();
    let mut dropped = Vec::new();
    let mut max_after = 0u64;
    for item in batch {
        if item.bytes == 0
            || item.bytes > max_item
            || item.bytes > cap
            || !valid_park_state(item.state)
            || !matches!(item.kind, KIND_MIP | KIND_LOADED | KIND_PLACED)
        {
            dropped.push(item.texture);
            continue;
        }
        if com_refcount(&item.texture) != 1 {
            still_waiting.push(item);
            continue;
        }
        match insert_into_shard(item.key, item.texture, item.bytes, started, item.state, cap, false)
        {
            Ok((mut ev, after)) => {
                WAIT_OK.fetch_add(1, Relaxed);
                evicted.append(&mut ev);
                max_after = max_after.max(after);
            }
            Err(texture) => {
                // Shard contended: retry on a future submission instead of discarding.
                still_waiting.push(WaitingPark {
                    kind: item.kind,
                    key: item.key,
                    texture,
                    bytes: item.bytes,
                    state: item.state,
                });
            }
        }
    }
    if max_after > cap {
        let before = evicted.len();
        evict_excess_to_cap(cap, &mut evicted);
        if evicted.len() > before {
            EVICT_CAP_DROPS.fetch_add((evicted.len() - before) as u64, Relaxed);
        }
    }
    if !still_waiting.is_empty() {
        let mut q = WAITING_PARK.lock().unwrap_or_else(|e| e.into_inner());
        for item in still_waiting {
            if q.len() >= WAITING_PARK_CAP {
                if let Some(old) = q.pop_front() {
                    dropped.push(old.texture);
                }
            }
            q.push_back(item);
        }
        WAITING_LEN.store(q.len(), Release);
    }
    if !dropped.is_empty() {
        for tex in &dropped {
            let _ = crate::texheap::mark_leaving(tex);
        }
        WAIT_DROP.fetch_add(dropped.len() as u64, Relaxed);
        crate::host::retire_release(0, dropped);
    }
    if !evicted.is_empty() {
        for tex in &evicted {
            let _ = crate::texheap::mark_leaving(tex);
        }
        crate::host::retire_release(0, evicted);
    }
}

#[inline]
fn shard_idx(k: Key) -> usize {
    if !sharded_enabled() {
        return 0;
    }
    (fast_hash(k) as usize) & (NUM_SHARDS - 1)
}

#[inline]
fn sub_parked_bytes(delta: u64) -> u64 {
    if delta == 0 {
        return PARKED_BYTES.load(Relaxed);
    }
    let prev = PARKED_BYTES
        .fetch_update(Relaxed, Relaxed, |cur| Some(cur.saturating_sub(delta)))
        .unwrap_or(0);
    prev.saturating_sub(delta)
}

#[inline]
fn com_refcount(texture: &ID3D12Resource) -> u32 {
    // SAFETY: live COM object; AddRef + Release probe leaves refcount unchanged.
    unsafe {
        let raw = texture.as_raw();
        let vtable = texture.vtable();
        (vtable.base__.base__.base__.base__.AddRef)(raw);
        (vtable.base__.base__.base__.base__.Release)(raw)
    }
}

#[inline]
fn valid_park_state(state: D3D12_RESOURCE_STATES) -> bool {
    let rest = D3D12_RESOURCE_STATES(
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
    );
    // `Hosted::for_loaded` (`KIND_LOADED`) rests in `COMMON` (Wave D.1 copy-eligible)
    // or `SHADER_READ | COPY_SOURCE` (`0x8C0`).
    let rest_loaded = D3D12_RESOURCE_STATES(rest.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
    state == D3D12_RESOURCE_STATE_COMMON
        || state == D3D12_RESOURCE_STATE_COPY_DEST
        || state == rest
        || state == rest_loaded
}

/// Carries a retired texture through `crate::host::retire_release` until its GPU fence
/// completes on `larp-reaper`. When dropped, if all external COM references have cleared
/// (`refs == 1`) and the texture still fits the current dynamic VRAM ceiling, it re-parks
/// straight into `SHARDS[s]` with `started = 0` (already GPU-finished); otherwise it drops
/// the `ID3D12Resource` directly on `larp-reaper`.
pub(crate) struct DeferredPark {
    kind: u8,
    key: Key,
    texture: Option<ID3D12Resource>,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
}

// Compile-time guarantee that `DeferredPark` satisfies `crate::host::retire_release<T: Send + 'static>`.
const _: () = {
    const fn assert_send_static<T: Send + 'static>() {}
    assert_send_static::<DeferredPark>();
};

impl Drop for DeferredPark {
    fn drop(&mut self) {
        let Some(texture) = self.texture.take() else { return };
        if !sharded_enabled() || !recycle_on() || !matches!(self.kind, KIND_MIP | KIND_LOADED | KIND_PLACED) {
            drop(texture);
            return;
        }
        let (cap, max_item) = current_limits();
        if self.bytes == 0 || self.bytes > max_item || self.bytes > cap || !valid_park_state(self.state) {
            drop(texture);
            return;
        }
        if com_refcount(&texture) != 1 {
            // External COM holder (typically `descriptor::host::KeptSlots`) still pins
            // this resource alive (0 extra VRAM). Keep it in `WAITING_PARK` and promote
            // once `com_refcount == 1` with `started = submissions().0`.
            PARK_DEFERRED_REF.fetch_add(1, Relaxed);
            push_waiting_park(WaitingPark {
                kind: self.kind,
                key: self.key,
                texture,
                bytes: self.bytes,
                state: self.state,
            });
            return;
        }
        let started = crate::host::submissions().0;
        match insert_into_shard(self.key, texture, self.bytes, started, self.state, cap, false) {
            Ok((mut evicted, total_after)) => {
                PARK_DEFERRED_OK.fetch_add(1, Relaxed);
                if total_after > cap {
                    evict_excess_to_cap(cap, &mut evicted);
                    if PARKED_BYTES.load(Relaxed) > cap {
                        PARK_DEFERRED_CAP.fetch_add(1, Relaxed);
                    }
                }
                if !evicted.is_empty() {
                    crate::host::retire_release(0, evicted);
                }
            }
            Err(texture) => {
                PARK_DEFERRED_CONTENDED.fetch_add(1, Relaxed);
                drop(texture);
            }
        }
    }
}

/// Outcome of [`park`]: parked immediately, deferred until post-fence drop on `larp-reaper`,
/// or returned for normal retirement.
pub(crate) enum ParkOutcome {
    Parked,
    Deferred(DeferredPark),
    Retire(ID3D12Resource),
}

/// Sweeps non-empty shards round-robin from `EVICT_CURSOR` using non-blocking `try_lock()`
/// until `PARKED_BYTES <= cap`. Evicted resources are pushed into `evicted` so COM drops
/// happen outside all shard locks.
fn evict_excess_to_cap(cap: u64, evicted: &mut Vec<ID3D12Resource>) {
    let mask = NONEMPTY_MASK.load(Acquire);
    if mask == 0 {
        return;
    }
    let start = EVICT_CURSOR.fetch_add(1, Relaxed) & (NUM_SHARDS - 1);
    for step in 0..NUM_SHARDS {
        if PARKED_BYTES.load(Relaxed) <= cap {
            break;
        }
        let idx = (start + step) & (NUM_SHARDS - 1);
        if mask & (1u64 << idx) == 0 {
            continue;
        }
        let Ok(mut guard) = SHARDS[idx].0.try_lock() else { continue };
        let Some(shard) = guard.as_mut() else { continue };
        let mut freed = 0u64;
        while PARKED_BYTES.load(Relaxed).saturating_sub(freed) > cap {
            let Some(p) = shard.pop_oldest() else { break };
            freed += p.bytes;
            evicted.push(p.texture);
        }
        if freed > 0 {
            if shard.is_empty() {
                NONEMPTY_MASK.fetch_and(!(1u64 << idx), Release);
            }
            sub_parked_bytes(freed);
        }
    }
}

/// Parks a dropped mip-handle texture by shape (`ParkOutcome::Parked`), defers it until
/// external COM refs clear after the GPU fence (`ParkOutcome::Deferred`), or returns it
/// (`ParkOutcome::Retire`) for normal retirement. Never blocks on shard contention.
pub(crate) fn park(
    kind: u8,
    desc: &D3D12_RESOURCE_DESC,
    texture: ID3D12Resource,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
    queued: u32,
) -> ParkOutcome {
    let m = mode();
    if m == 0 || !matches!(kind, KIND_MIP | KIND_LOADED | KIND_PLACED) {
        return ParkOutcome::Retire(texture);
    }
    if queued > 0 {
        PARK_DROP_QUEUED.fetch_add(1, Relaxed);
        return ParkOutcome::Retire(texture);
    }
    let (cap, max_item) = current_limits();
    if bytes == 0 || bytes > max_item || bytes > cap {
        PARK_DROP_OVER_MAX.fetch_add(1, Relaxed);
        return ParkOutcome::Retire(texture);
    }
    if !valid_park_state(state) {
        PARK_DROP_STATE.fetch_add(1, Relaxed);
        return ParkOutcome::Retire(texture);
    }
    let k = key(desc);
    // If an external COM ref (`HostList` / `KeptSlots` / `RETIRED_RELEASE`) is still held,
    // hand off a `DeferredPark` so `larp-reaper` re-parks it once the GPU fence finishes.
    if com_refcount(&texture) != 1 {
        if sharded_enabled() {
            PARK_DEFERRED.fetch_add(1, Relaxed);
            return ParkOutcome::Deferred(DeferredPark {
                kind,
                key: k,
                texture: Some(texture),
                bytes,
                state,
            });
        }
        return ParkOutcome::Retire(texture);
    }
    // Stamp with `submissions().0` (which includes pending `SUBMIT_LANE` runs) so a
    // parked texture can never be reused ahead of an unsubmitted list referencing it.
    let started = crate::host::submissions().0;
    let sharded = sharded_enabled();
    let s = shard_idx(k);
    let mut evicted = Vec::new();
    let total_after = {
        let mut guard = if sharded {
            match SHARDS[s].0.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    PARK_DROP_CONTENDED.fetch_add(1, Relaxed);
                    return ParkOutcome::Retire(texture);
                }
            }
        } else {
            SHARDS[s].0.lock().unwrap_or_else(|e| e.into_inner())
        };
        let shard = guard.get_or_insert_with(Shard::default);
        let seq = NEXT_SEQ.fetch_add(1, Relaxed) + 1;
        shard.insert_back(k, Parked { seq, texture, bytes, started, state });
        NONEMPTY_MASK.fetch_or(1u64 << s, Release);
        let after = PARKED_BYTES.fetch_add(bytes, Relaxed).saturating_add(bytes);
        MAX_PARKED_ITEM.fetch_max(bytes, Relaxed);
        let mut cur_total = after;
        if cur_total > cap {
            let mut freed_here = 0u64;
            // Evict older entries from this shard first without immediately evicting
            // the brand-new texture we just inserted (other shards are swept below).
            while cur_total.saturating_sub(freed_here) > cap && shard.bytes > bytes {
                let Some(p) = shard.pop_oldest() else { break };
                freed_here += p.bytes;
                evicted.push(p.texture);
            }
            if freed_here > 0 {
                if shard.is_empty() {
                    NONEMPTY_MASK.fetch_and(!(1u64 << s), Release);
                }
                cur_total = sub_parked_bytes(freed_here);
            }
        }
        cur_total
    };
    if total_after > cap && sharded {
        let before = evicted.len();
        evict_excess_to_cap(cap, &mut evicted);
        if evicted.len() > before {
            EVICT_CAP_DROPS.fetch_add((evicted.len() - before) as u64, Relaxed);
        }
    }
    if !evicted.is_empty() {
        crate::host::retire_release(0, evicted);
    }
    ParkOutcome::Parked
}

/// Takes a GPU-finished parked texture matching `desc`, verifying `refs == 1`, valid state,
/// and (in debug/diagnostics builds) exact `GetDesc()` match. Rejects empty shards with a
/// single lock-free `NONEMPTY_MASK` load and never blocks on shard lock contention.
pub(crate) fn take(
    kind: u8,
    desc: &D3D12_RESOURCE_DESC,
) -> Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)> {
    if !recycle_on() || !matches!(kind, KIND_MIP | KIND_LOADED | KIND_PLACED) {
        return None;
    }
    let k = key(desc);
    let s = shard_idx(k);
    if NONEMPTY_MASK.load(Acquire) & (1u64 << s) == 0 {
        MISSES.fetch_add(1, Relaxed);
        MISS_EMPTY.fetch_add(1, Relaxed);
        return None;
    }
    let finished = crate::host::finished();
    let p = {
        let mut guard = if sharded_enabled() {
            match SHARDS[s].0.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    MISSES.fetch_add(1, Relaxed);
                    MISS_CONTENDED.fetch_add(1, Relaxed);
                    return None;
                }
            }
        } else {
            SHARDS[s].0.lock().unwrap_or_else(|e| e.into_inner())
        };
        let Some(shard) = guard.as_mut() else {
            MISSES.fetch_add(1, Relaxed);
            MISS_EMPTY.fetch_add(1, Relaxed);
            return None;
        };
        let p = match shard.pop_ready(k, finished) {
            PopReady::Hit(p) => p,
            PopReady::Empty => {
                MISSES.fetch_add(1, Relaxed);
                MISS_EMPTY.fetch_add(1, Relaxed);
                return None;
            }
            PopReady::NotReady => {
                MISSES.fetch_add(1, Relaxed);
                MISS_FENCE.fetch_add(1, Relaxed);
                return None;
            }
        };
        if shard.is_empty() {
            NONEMPTY_MASK.fetch_and(!(1u64 << s), Release);
        }
        sub_parked_bytes(p.bytes);
        p
    };
    let refs = com_refcount(&p.texture);
    let failed = if refs != 1 {
        Some(0usize)
    } else if !valid_park_state(p.state) {
        Some(2usize)
    } else {
        #[cfg(any(debug_assertions, feature = "diagnostics"))]
        {
            // SAFETY: plain GetDesc query on live resource.
            let made = unsafe { p.texture.GetDesc() };
            if key(&made) != k { Some(1usize) } else { None }
        }
        #[cfg(not(any(debug_assertions, feature = "diagnostics")))]
        {
            None
        }
    };
    if let Some(idx) = failed {
        MBZ[idx].fetch_add(1, Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                refs,
                state = p.state.0,
                "LARP_TEX_MAKE=recycle: parked texture failed take verification; retiring instead"
            );
        });
        let _ = crate::texheap::mark_leaving(&p.texture);
        crate::host::retire_release(0, p.texture);
        MISSES.fetch_add(1, Relaxed);
        return None;
    }
    // Clear any stale cross-list Enhanced Barrier layout cached against this COM pointer
    // before handing the recycled resource to a new `Hosted` owner (`BNT-190`).
    crate::barriers::graph::invalidate_cross_list_resource_entries(p.texture.as_raw() as usize);
    HITS.fetch_add(1, Relaxed);
    Some((p.texture, p.bytes, p.state))
}

/// Called once per submission from `mips::submission()`: enforces dynamic VRAM headroom
/// tiers by evicting parked items `> max_item` and trimming total bytes `<= cap` (flushing
/// to `0 MiB` at `>= 95%` / over target on 12 GiB). Fast-path atomic loads when nothing
/// needs trimming; COM handles retire outside all shard locks via `host::retire_release`.
pub(crate) fn trim_for_vram() {
    if !recycle_on() {
        return;
    }
    let (cap, max_item) = current_limits();
    drain_waiting_park(cap, max_item, cap == 0);
    let parked = PARKED_BYTES.load(Relaxed);
    if parked == 0 {
        return;
    }
    let prev_max = MAX_PARKED_ITEM.load(Relaxed);
    let need_size_evict = prev_max > max_item;
    if parked <= cap && !need_size_evict {
        return;
    }
    let mut evicted = Vec::new();
    if cap == 0 {
        let (_, resources) = evict_for_budget(u64::MAX);
        evicted = resources;
        if PARKED_BYTES.load(Relaxed) == 0 {
            let _ = MAX_PARKED_ITEM.compare_exchange(prev_max, 0, Relaxed, Relaxed);
        }
    } else {
        if need_size_evict {
            let mut observed_max = 0u64;
            let mut skipped_any = false;
            let mask = NONEMPTY_MASK.load(Acquire);
            for idx in 0..NUM_SHARDS {
                if mask & (1u64 << idx) == 0 {
                    continue;
                }
                let Ok(mut guard) = SHARDS[idx].0.try_lock() else {
                    skipped_any = true;
                    continue;
                };
                let Some(shard) = guard.as_mut() else { continue };
                let (freed, shard_max) = shard.evict_above(max_item, &mut evicted);
                observed_max = observed_max.max(shard_max);
                if freed > 0 {
                    if shard.is_empty() {
                        NONEMPTY_MASK.fetch_and(!(1u64 << idx), Release);
                    }
                    sub_parked_bytes(freed);
                }
            }
            if !skipped_any {
                let _ = MAX_PARKED_ITEM.compare_exchange(prev_max, observed_max, Relaxed, Relaxed);
            }
        }
        if PARKED_BYTES.load(Relaxed) > cap {
            evict_excess_to_cap(cap, &mut evicted);
        }
    }
    if !evicted.is_empty() {
        crate::host::retire_release(0, evicted);
    }
}

/// Evicts up to `need` bytes of oldest parked textures across non-empty shards under VRAM
/// budget pressure, draining down to `0 MiB` (reserved for true OOM emergencies and
/// explicit `cap == 0` shutdown). Returns `(freed_bytes, resources_to_retire)` so the
/// caller can retire COM handles outside `MIPS.lock()`.
pub(crate) fn evict_for_budget(need: u64) -> (u64, Vec<ID3D12Resource>) {
    evict_for_budget_above_floor(need, 0)
}

/// Evicts up to `need` bytes of oldest parked textures while keeping at least `floor`
/// bytes parked so routine soft/non-OOM urgent budget pressure does not wipe the bounded
/// `<= 128 KiB` recycler floor.
pub(crate) fn evict_for_budget_above_floor(need: u64, floor: u64) -> (u64, Vec<ID3D12Resource>) {
    if floor == 0 && need == u64::MAX {
        // True OOM emergency or shutdown drain: release all waiting refs too.
        drain_waiting_park(0, 0, true);
    }
    let parked = PARKED_BYTES.load(Relaxed);
    if !recycle_on() || need == 0 || parked <= floor {
        return (0, Vec::new());
    }
    let effective_need = need.min(parked.saturating_sub(floor));
    if effective_need == 0 {
        return (0, Vec::new());
    }
    let mask = NONEMPTY_MASK.load(Acquire);
    if mask == 0 {
        return (0, Vec::new());
    }
    let mut freed = 0u64;
    let mut evicted = Vec::new();
    let start = EVICT_CURSOR.fetch_add(1, Relaxed) & (NUM_SHARDS - 1);
    for step in 0..NUM_SHARDS {
        if freed >= effective_need {
            break;
        }
        let idx = (start + step) & (NUM_SHARDS - 1);
        if mask & (1u64 << idx) == 0 {
            continue;
        }
        let mut guard = SHARDS[idx].0.lock().unwrap_or_else(|e| e.into_inner());
        let Some(shard) = guard.as_mut() else { continue };
        let mut shard_freed = 0u64;
        while freed.saturating_add(shard_freed) < effective_need {
            let Some(p) = shard.pop_oldest() else { break };
            shard_freed += p.bytes;
            evicted.push(p.texture);
        }
        if shard_freed > 0 {
            if shard.is_empty() {
                NONEMPTY_MASK.fetch_and(!(1u64 << idx), Release);
            }
            sub_parked_bytes(shard_freed);
            freed = freed.saturating_add(shard_freed);
        }
    }
    (freed, evicted)
}

/// Lock-free diagnostic breakdown of recycler misses and park rejections for `hostmem.rs`.
pub(crate) struct StatsDetail {
    pub hits: u64,
    pub misses: u64,
    pub parked_bytes: u64,
    pub miss_empty: u64,
    pub miss_fence: u64,
    pub miss_contended: u64,
    pub park_drop_over_max: u64,
    pub park_drop_queued: u64,
    pub park_drop_state: u64,
    pub park_drop_contended: u64,
    pub park_deferred: u64,
    pub park_deferred_ok: u64,
    pub park_deferred_ref: u64,
    pub park_deferred_cap: u64,
    pub park_deferred_contended: u64,
    pub evict_cap_drops: u64,
    pub wait_len: usize,
    pub wait_ok: u64,
    pub wait_drop: u64,
}

/// Detailed recycler counters including miss and park-rejection causes.
pub(crate) fn stats_detail() -> StatsDetail {
    StatsDetail {
        hits: HITS.load(Relaxed),
        misses: MISSES.load(Relaxed),
        parked_bytes: PARKED_BYTES.load(Relaxed),
        miss_empty: MISS_EMPTY.load(Relaxed),
        miss_fence: MISS_FENCE.load(Relaxed),
        miss_contended: MISS_CONTENDED.load(Relaxed),
        park_drop_over_max: PARK_DROP_OVER_MAX.load(Relaxed),
        park_drop_queued: PARK_DROP_QUEUED.load(Relaxed),
        park_drop_state: PARK_DROP_STATE.load(Relaxed),
        park_drop_contended: PARK_DROP_CONTENDED.load(Relaxed),
        park_deferred: PARK_DEFERRED.load(Relaxed),
        park_deferred_ok: PARK_DEFERRED_OK.load(Relaxed),
        park_deferred_ref: PARK_DEFERRED_REF.load(Relaxed),
        park_deferred_cap: PARK_DEFERRED_CAP.load(Relaxed),
        park_deferred_contended: PARK_DEFERRED_CONTENDED.load(Relaxed),
        evict_cap_drops: EVICT_CAP_DROPS.load(Relaxed),
        wait_len: WAITING_LEN.load(Relaxed),
        wait_ok: WAIT_OK.load(Relaxed),
        wait_drop: WAIT_DROP.load(Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(width: u64, height: u32, mips: u16, format: i32) -> Key {
        Key { dim: 3, width, height, depth: 1, mips, format, samples: 1, flags: 0 }
    }

    #[test]
    fn parses_mode_values() {
        assert_eq!(parse_mode(""), Some(0));
        assert_eq!(parse_mode("0"), Some(0));
        assert_eq!(parse_mode("off"), Some(0));
        assert_eq!(parse_mode("recycle"), Some(1));
        assert_eq!(parse_mode("1"), Some(1));
        assert_eq!(parse_mode("ahead"), Some(2));
        assert_eq!(parse_mode("unknown"), None);
    }

    #[test]
    fn default_cap_scales_with_vram_target() {
        assert_eq!(default_recycle_cap_for_target(Some(7 << 30)), 64 << 20);
        assert_eq!(default_recycle_cap_for_target(Some(10 << 30)), 128 << 20);
        assert_eq!(default_recycle_cap_for_target(Some(14 << 30)), 256 << 20);
        assert_eq!(default_recycle_cap_for_target(None), 128 << 20);
    }

    #[test]
    fn key_distinguishes_dimensions_and_format() {
        let mut a = D3D12_RESOURCE_DESC::default();
        a.Width = 512;
        a.Height = 512;
        a.MipLevels = 4;
        let mut b = a;
        b.MipLevels = 5;
        assert_ne!(key(&a), key(&b));
    }

    #[test]
    fn dynamic_vram_tiers_enforce_12gb_ceiling_and_16gb_headroom() {
        let t12 = Some(10_184u64 << 20);
        let t16 = Some(14_495_514_624u64); // 13.5 GiB exact
        // Disabled mode always returns (0, 0).
        assert_eq!(dynamic_limits_for(0, t16, Some(20), false, false, None), (0, 0));

        // 16+ GiB GPU: 256 MiB cap / 2 MiB max_item while < 95% and under target.
        assert_eq!(dynamic_limits_for(1, t16, Some(50), false, false, None), (256 << 20, 2 << 20));
        assert_eq!(dynamic_limits_for(1, t16, Some(88), false, true, None), (256 << 20, 2 << 20));
        assert_eq!(dynamic_limits_for(1, t16, Some(50), false, false, Some(128 << 20)), (128 << 20, 2 << 20));
        assert_eq!(dynamic_limits_for(1, t16, Some(95), false, false, None), (0, 0));

        // 12 GiB GPU dynamic headroom tiers:
        // < 75%: 64 MiB / 2 MiB
        assert_eq!(dynamic_limits_for(3, t12, Some(60), false, false, None), (64 << 20, 2 << 20));
        assert_eq!(dynamic_limits_for(3, t12, Some(74), false, false, None), (64 << 20, 2 << 20));
        // 75..85%: 48 MiB / 512 KiB (unpins pools[1])
        assert_eq!(dynamic_limits_for(3, t12, Some(75), false, false, None), (48 << 20, 512 << 10));
        assert_eq!(dynamic_limits_for(3, t12, Some(84), false, false, None), (48 << 20, 512 << 10));
        // 85..95% OR settling: 32 MiB / 128 KiB (4K pools only)
        assert_eq!(dynamic_limits_for(3, t12, Some(85), false, false, None), (32 << 20, 128 << 10));
        assert_eq!(dynamic_limits_for(3, t12, Some(94), false, false, None), (32 << 20, 128 << 10));
        assert_eq!(dynamic_limits_for(3, t12, Some(50), false, true, None), (32 << 20, 128 << 10));
        // >= 95% OR over_target on 12 GiB: retains tiny 6 MiB / 128 KiB floor (BNT-181/179);
        // explicit cap_override=0 or OOM evict_for_budget still drains to 0.
        assert_eq!(dynamic_limits_for(3, t12, Some(95), false, false, None), (TINY_FLOOR_CAP_5G, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(3, t12, Some(100), false, false, None), (TINY_FLOOR_CAP_5G, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(3, t12, Some(90), true, false, None), (TINY_FLOOR_CAP_5G, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(3, t12, Some(95), false, false, Some(0)), (0, 0));

        // <= 8 GiB GPU (mode 4): strictly <= 128 KiB, 8 MiB on 5..9 GiB under budget,
        // 6 MiB on >= 5 GiB over_target / >= 95%, 4 MiB on < 5 GiB.
        let t4 = Some(3_344u64 << 20);
        let t6 = Some(5_186u64 << 20);
        assert_eq!(dynamic_limits_for(4, t6, Some(70), false, false, None), (LOW_VRAM_SMALL_CAP, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(4, t6, Some(95), false, false, None), (TINY_FLOOR_CAP_5G, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(4, t6, Some(80), true, false, None), (TINY_FLOOR_CAP_5G, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(4, t4, Some(50), false, false, None), (TINY_FLOOR_CAP, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(4, t4, Some(99), true, true, None), (TINY_FLOOR_CAP, TINY_FLOOR_MAX_ITEM));
        assert_eq!(dynamic_limits_for(4, t6, Some(70), false, false, Some(0)), (0, 0));
    }

    #[test]
    fn fast_hash_distributes_keys_across_64_shards() {
        let mut seen = 0u64;
        for w in [64u64, 128, 256, 512, 1024, 2048] {
            for h in [64u32, 128, 256, 512] {
                for mips in 1u16..=6 {
                    for fmt in [71i32, 77, 83, 98] {
                        let s = (fast_hash(test_key(w, h, mips, fmt)) as usize) & (NUM_SHARDS - 1);
                        seen |= 1u64 << s;
                    }
                }
            }
        }
        assert!(seen.count_ones() >= 56, "expected broad shard spread, got {} / 64", seen.count_ones());
    }

    #[test]
    fn resolve_mode_defers_latch_until_first_dxgi_sample() {
        assert_eq!(resolve_mode(None, None), (0, false, false));
        assert_eq!(resolve_mode(Some(""), None), (0, false, false));
        assert_eq!(resolve_mode(None, Some(11 << 30)), (3, true, false));
        assert_eq!(resolve_mode(None, Some(6 << 30)), (4, true, false));
        assert_eq!(resolve_mode(None, Some(16 << 30)), (1, true, false));
        assert_eq!(resolve_mode(Some("recycle"), None), (1, true, false));
        assert_eq!(resolve_mode(Some("off"), None), (0, true, false));
        assert_eq!(resolve_mode(Some("bogus"), None), (0, true, true));
    }

    #[test]
    fn pop_oldest_finds_interior_minimum_after_deferred_front_insert() {
        // Deferred re-parks take a fresh (newer) seq and insert at the
        // front, so the deque is not seq-sorted: the oldest entry can sit
        // in the interior. pop_oldest must still return it first.
        let mut shard: Shard<u32> = Shard::default();
        let k = test_key(256, 256, 4, 71);
        let state = D3D12_RESOURCE_STATE_COPY_DEST;
        shard.insert_back(k, Parked { seq: 1, texture: 100, bytes: 64 << 10, started: 50, state });
        shard.insert_back(k, Parked { seq: 2, texture: 101, bytes: 64 << 10, started: 50, state });
        shard.insert_back(k, Parked { seq: 3, texture: 102, bytes: 64 << 10, started: 50, state });
        // Deferred re-park: newest seq, inserted at front.
        shard.insert_front(k, Parked { seq: 4, texture: 200, bytes: 64 << 10, started: 0, state });
        assert_eq!(shard.pop_oldest().unwrap().texture, 100);
        assert_eq!(shard.pop_oldest().unwrap().texture, 101);
        assert_eq!(shard.pop_oldest().unwrap().texture, 102);
        assert_eq!(shard.pop_oldest().unwrap().texture, 200);
        assert!(shard.pop_oldest().is_none());
        assert_eq!(shard.bytes, 0);
    }

    #[test]
    fn shard_deferred_front_insert_nonempty_mask_and_cap_eviction() {
        let mut shards: [Shard<u32>; NUM_SHARDS] = std::array::from_fn(|_| Shard::default());
        let mut mask = 0u64;
        let mut total_bytes = 0u64;
        let mut seq = 0u64;
        let state = D3D12_RESOURCE_STATE_COPY_DEST;

        // Park one in-flight item (started=50) then a deferred GPU-finished item (started=0)
        // under the same key; pop_ready(finished=10) must serve the deferred item first.
        let k0 = test_key(256, 256, 4, 71);
        let s0 = (fast_hash(k0) as usize) & (NUM_SHARDS - 1);
        seq += 1;
        shards[s0].insert_back(k0, Parked { seq, texture: 100, bytes: 64 << 10, started: 50, state });
        seq += 1;
        shards[s0].insert_front(k0, Parked { seq, texture: 200, bytes: 64 << 10, started: 0, state });
        mask |= 1u64 << s0;
        total_bytes += 128 << 10;

        let got = match shards[s0].pop_ready(k0, 10) {
            PopReady::Hit(p) => p,
            _ => panic!("deferred started=0 item must be ready"),
        };
        assert_eq!(got.texture, 200);
        total_bytes -= got.bytes;
        assert!(matches!(shards[s0].pop_ready(k0, 10), PopReady::NotReady), "started=50 item must wait for fence");
        assert_ne!(mask & (1u64 << s0), 0);

        let got2 = match shards[s0].pop_ready(k0, 50) {
            PopReady::Hit(p) => p,
            _ => panic!("started=50 item ready once finished >= 50"),
        };
        assert_eq!(got2.texture, 100);
        assert!(matches!(shards[s0].pop_ready(k0, 50), PopReady::Empty));
        total_bytes -= got2.bytes;
        if shards[s0].is_empty() {
            mask &= !(1u64 << s0);
        }
        assert_eq!(mask, 0);
        assert_eq!(total_bytes, 0);

        // Populate multiple shards with mixed sizes and test size-tier eviction + cap trimming.
        for i in 0u32..32 {
            let k = test_key(64 + u64::from(i) * 16, 128, 3, 77);
            let s = (fast_hash(k) as usize) & (NUM_SHARDS - 1);
            let bytes = if i % 2 == 0 { 1 << 20 } else { 64 << 10 };
            seq += 1;
            shards[s].insert_back(k, Parked { seq, texture: i, bytes, started: 0, state });
            mask |= 1u64 << s;
            total_bytes += bytes;
        }
        assert_eq!(total_bytes, 16 * (1 << 20) + 16 * (64 << 10));

        // Tier drop to max_item = 128 KiB must evict all 16 x 1 MiB items and keep all 16 x 64 KiB items.
        let mut evicted_large = Vec::new();
        for idx in 0..NUM_SHARDS {
            if mask & (1u64 << idx) == 0 {
                continue;
            }
            let (freed, rem_max) = shards[idx].evict_above(128 << 10, &mut evicted_large);
            assert!(rem_max <= 128 << 10);
            total_bytes -= freed;
            if shards[idx].is_empty() {
                mask &= !(1u64 << idx);
            }
        }
        assert_eq!(evicted_large.len(), 16);
        assert_eq!(total_bytes, 16 * (64 << 10));

        // Round-robin cap eviction down to 256 KiB leaves <= 256 KiB and exact NONEMPTY_MASK.
        let cap = 256 << 10;
        let mut evicted_cap = Vec::new();
        for idx in 0..NUM_SHARDS {
            if total_bytes <= cap {
                break;
            }
            if mask & (1u64 << idx) == 0 {
                continue;
            }
            while total_bytes > cap {
                let Some(p) = shards[idx].pop_oldest() else { break };
                total_bytes -= p.bytes;
                evicted_cap.push(p.texture);
            }
            if shards[idx].is_empty() {
                mask &= !(1u64 << idx);
            }
        }
        assert!(total_bytes <= cap);
        assert_eq!(evicted_cap.len(), 12);
        for (idx, shard) in shards.iter().enumerate() {
            assert_eq!(!shard.is_empty(), (mask & (1u64 << idx)) != 0);
        }
    }

    #[test]
    fn key_masks_tight_alignment_flag() {
        let mut plain = D3D12_RESOURCE_DESC::default();
        plain.Dimension = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        plain.Width = 256;
        plain.Height = 256;
        plain.DepthOrArraySize = 1;
        plain.MipLevels = 5;
        plain.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC7_UNORM;
        plain.SampleDesc.Count = 1;
        plain.Flags = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS(0);

        let mut tight = plain;
        tight.Flags = windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS(USE_TIGHT_ALIGNMENT_FLAG);

        assert_eq!(key(&plain), key(&tight));
        assert_eq!(key(&tight).flags, 0);
    }

    #[test]
    fn tiny_floor_cap_covers_pool3_and_pool7_without_starving_4gb() {
        assert_eq!(TINY_FLOOR_MAX_ITEM, 128 << 10);
        assert_eq!(tiny_floor_cap_for(Some(3_344u64 << 20), None), TINY_FLOOR_CAP);
        assert_eq!(tiny_floor_cap_for(Some(5_186u64 << 20), None), TINY_FLOOR_CAP_5G);
        assert_eq!(tiny_floor_cap_for(Some(5_186u64 << 20), Some(2 << 20)), 2 << 20);
        assert_eq!(tiny_floor_cap_for(Some(5_186u64 << 20), Some(0)), 0);
        // `evict_for_budget_above_floor` respects floor when parked <= floor.
        let prev_parked = PARKED_BYTES.load(Relaxed);
        assert_eq!(evict_for_budget_above_floor(u64::MAX, prev_parked).0, 0);
    }
}
