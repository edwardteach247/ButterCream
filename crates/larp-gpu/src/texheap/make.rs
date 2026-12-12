//! `LARP_TEX_MAKE=off|recycle|ahead` (opt-in, off by default):
//! - `recycle`: parks dropped mip-handle textures by host resource shape (up to
//!   `LARP_TEX_RECYCLE_MB`, default VRAM-tiered: 64 MiB on <9 GiB, 128 MiB on 9-13 GiB,
//!   256 MiB on >=13 GiB) and hands them back to matching makes once their last submission
//!   has finished, skipping `CreatePlacedResource` + D3D12MA pool-mutex allocation overhead.
//!   Evicted in a single batch before kept textures under VRAM budget pressure (`evict_for_budget`).
//!   Note: kept opt-in because parked textures pin 32 MiB D3D12MA blocks on 12 GB GPUs (+226 MiB VRAM).
//! - `ahead`: `recycle` plus an off-thread worker that pre-creates mip-handle
//!   textures as soon as a kept-store miss opens a change.
//! - `off` / `0` (default): disables parking and pre-creation.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATES, ID3D12Resource,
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

/// Small-texture-only recycler mode (`3`) for 10–13.5 GiB GPUs (e.g. 12 GB RTX 3080 Ti):
/// parks only <= 128 KiB 4K-pool textures (strictly capped at 32 MiB) so 32 MiB large
/// blocks in `pools[0]` are never pinned while high-churn small mip creates bypass D3D12MA.
const SMALL_ONLY_MAX_BYTES: u64 = 128 << 10;
const SMALL_ONLY_CAP_BYTES: u64 = 32 << 20;

/// Auto-enable full `recycle` (`1`) on >= 16 GiB GPUs (VRAM target >= 13.5 GiB)
/// and small-only 4K-pool `recycle` (`3`, <= 128 KiB, 32 MiB cap) on 10–13.5 GiB GPUs;
/// stay OFF (`0`) on <= 8 GiB GPUs.
fn default_mode_for_target(target: Option<u64>) -> u8 {
    const HIGH_VRAM_AUTO_RECYCLE: u64 = (13 << 30) + (512 << 20);
    const MID_VRAM_SMALL_RECYCLE: u64 = 9 << 30;
    match target {
        Some(t) if t >= HIGH_VRAM_AUTO_RECYCLE => 1,
        Some(t) if t >= MID_VRAM_SMALL_RECYCLE => 3,
        _ => 0,
    }
}

fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("LARP_TEX_MAKE").ok();
        let m = match env.as_deref().map(str::trim) {
            None | Some("") => default_mode_for_target(crate::cardmem::cached_figures().map(|f| f.target())),
            Some(text) => match parse_mode(text) {
                Some(m) => m,
                None => {
                    tracing::warn!(value = %text, "LARP_TEX_MAKE: off, recycle, or ahead; anything else is off");
                    0
                }
            },
        };
        if m == 1 {
            tracing::info!(cap_mb = recycle_cap() >> 20, "LARP_TEX_MAKE=recycle: shape-keyed texture park enabled");
        } else if m == 2 {
            tracing::info!(
                cap_mb = recycle_cap() >> 20,
                "LARP_TEX_MAKE=ahead: shape-keyed texture park + off-thread pre-creation enabled"
            );
        } else if m == 3 {
            tracing::info!(
                cap_mb = SMALL_ONLY_CAP_BYTES >> 20,
                max_kb = SMALL_ONLY_MAX_BYTES >> 10,
                "LARP_TEX_MAKE=auto(small-4k): bounded small-texture recycler active"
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
    const HIGH_VRAM_TARGET: u64 = 13 << 30;
    match target {
        Some(t) if t >= HIGH_VRAM_TARGET => 256 << 20,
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
fn recycle_cap() -> u64 {
    if let Some(bytes) = recycle_cap_override() {
        return bytes;
    }
    let target = crate::cardmem::cached_figures().map(|f| f.target());
    default_recycle_cap_for_target(target)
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

fn key(d: &D3D12_RESOURCE_DESC) -> Key {
    Key {
        dim: d.Dimension.0,
        width: d.Width,
        height: d.Height,
        depth: d.DepthOrArraySize,
        mips: d.MipLevels,
        format: d.Format.0,
        samples: d.SampleDesc.Count,
        flags: d.Flags.0,
    }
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

// ---------------------------------------------------------------- recycle park

struct Parked {
    seq: u64,
    texture: ID3D12Resource,
    bytes: u64,
    started: u64,
    state: D3D12_RESOURCE_STATES,
}

#[derive(Default)]
struct Park {
    by: FastMap<Key, VecDeque<Parked>>,
    order: BTreeMap<u64, Key>,
    seq: u64,
    bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Park {}

static PARK: Mutex<Option<Park>> = Mutex::new(None);
static MBZ: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static PARKED_BYTES: AtomicU64 = AtomicU64::new(0);

impl Park {
    fn pop_oldest(&mut self) -> Option<Parked> {
        let (seq, k) = self.order.pop_first()?;
        let q = self.by.get_mut(&k)?;
        // Entries are pushed in monotonically increasing `seq` order, so the oldest
        // entry for `k` is at the front of `q`.
        let p = if q.front().is_some_and(|f| f.seq == seq) {
            q.pop_front()?
        } else {
            let i = q.iter().position(|p| p.seq == seq)?;
            q.remove(i)?
        };
        if q.is_empty() {
            self.by.remove(&k);
        }
        self.bytes = self.bytes.saturating_sub(p.bytes);
        Some(p)
    }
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
    // `Hosted::for_loaded` (`KIND_LOADED`) rests in `SHADER_READ | COPY_SOURCE` (`0x8C0`).
    let rest_loaded = D3D12_RESOURCE_STATES(rest.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0);
    state == D3D12_RESOURCE_STATE_COPY_DEST || state == rest || state == rest_loaded
}

/// Parks a dropped mip-handle texture by shape (`None`), or hands it back (`Some`) for normal retirement.
pub(crate) fn park(
    kind: u8,
    desc: &D3D12_RESOURCE_DESC,
    texture: ID3D12Resource,
    bytes: u64,
    state: D3D12_RESOURCE_STATES,
    queued: u32,
) -> Option<ID3D12Resource> {
    let m = mode();
    if m == 0 || !matches!(kind, KIND_MIP | KIND_LOADED | KIND_PLACED) || queued > 0 {
        return Some(texture);
    }
    let (cap, max_item) = if m == 3 {
        (recycle_cap_override().unwrap_or(SMALL_ONLY_CAP_BYTES), SMALL_ONLY_MAX_BYTES)
    } else {
        let c = recycle_cap();
        (c, c)
    };
    if bytes == 0 || bytes > max_item || bytes > cap {
        return Some(texture);
    }
    // Verify exclusive ownership (`refs == 1`) and valid rest state BEFORE parking:
    // if a descriptor slot / `HostList` / `RETIRED_RELEASE` still holds an external
    // COM clone, retire cleanly instead of parking a shared resource.
    if !valid_park_state(state) || com_refcount(&texture) != 1 {
        return Some(texture);
    }
    let k = key(desc);
    // Stamp with `submissions().0` (which includes pending `SUBMIT_LANE` runs) so a
    // parked texture can never be reused ahead of an unsubmitted list referencing it.
    let started = crate::host::submissions().0;
    let mut evicted = Vec::new();
    {
        let mut park = PARK.lock().unwrap_or_else(|e| e.into_inner());
        let park = park.get_or_insert_with(Park::default);
        park.seq += 1;
        let seq = park.seq;
        park.by
            .entry(k)
            .or_default()
            .push_back(Parked { seq, texture, bytes, started, state });
        park.order.insert(seq, k);
        park.bytes += bytes;
        while park.bytes > cap {
            let Some(p) = park.pop_oldest() else { break };
            evicted.push(p.texture);
        }
        PARKED_BYTES.store(park.bytes, Relaxed);
    }
    if !evicted.is_empty() {
        crate::host::retire_release(0, evicted);
    }
    None
}

/// Takes a GPU-finished parked texture matching `desc`, verifying refcount == 1, exact desc, and valid state.
pub(crate) fn take(
    kind: u8,
    desc: &D3D12_RESOURCE_DESC,
) -> Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)> {
    if !recycle_on() || !matches!(kind, KIND_MIP | KIND_LOADED | KIND_PLACED) {
        return None;
    }
    if PARKED_BYTES.load(Relaxed) == 0 {
        MISSES.fetch_add(1, Relaxed);
        return None;
    }
    let k = key(desc);
    let finished = crate::host::finished();
    let p = {
        let mut park = PARK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(park) = park.as_mut() else {
            MISSES.fetch_add(1, Relaxed);
            return None;
        };
        let Some(q) = park.by.get_mut(&k) else {
            MISSES.fetch_add(1, Relaxed);
            return None;
        };
        // `park()` pushes to the back with monotonically non-decreasing `started`,
        // so `front()` is always the oldest submission; if it is not finished, none are.
        if q.front().is_none_or(|f| f.started > finished) {
            MISSES.fetch_add(1, Relaxed);
            return None;
        }
        let Some(p) = q.pop_front() else {
            MISSES.fetch_add(1, Relaxed);
            return None;
        };
        if q.is_empty() {
            park.by.remove(&k);
        }
        park.order.remove(&p.seq);
        park.bytes = park.bytes.saturating_sub(p.bytes);
        PARKED_BYTES.store(park.bytes, Relaxed);
        p
    };
    let refs = com_refcount(&p.texture);
    // SAFETY: plain GetDesc query on live resource.
    let made = unsafe { p.texture.GetDesc() };
    let failed = if refs != 1 {
        Some(0usize)
    } else if key(&made) != k {
        Some(1usize)
    } else if !valid_park_state(p.state) {
        Some(2usize)
    } else {
        None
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
        crate::host::retire_release(0, p.texture);
        MISSES.fetch_add(1, Relaxed);
        return None;
    }
    HITS.fetch_add(1, Relaxed);
    Some((p.texture, p.bytes, p.state))
}

/// Evicts up to `need` bytes of oldest parked textures under VRAM budget pressure
/// in a single lock acquisition, returning `(freed_bytes, resources_to_retire)` so the
/// caller (`crate::mips::Store::trim`) can retire COM handles outside `MIPS.lock()`.
pub(crate) fn evict_for_budget(need: u64) -> (u64, Vec<ID3D12Resource>) {
    if !recycle_on() || need == 0 || PARKED_BYTES.load(Relaxed) == 0 {
        return (0, Vec::new());
    }
    let mut freed = 0u64;
    let mut evicted = Vec::new();
    let mut park = PARK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(park) = park.as_mut() else {
        return (0, evicted);
    };
    while freed < need {
        let Some(p) = park.pop_oldest() else { break };
        freed += p.bytes;
        evicted.push(p.texture);
    }
    PARKED_BYTES.store(park.bytes, Relaxed);
    (freed, evicted)
}

/// Recycler counters: `(hits, misses, parked_bytes)`.
pub(crate) fn stats() -> (u64, u64, u64) {
    (HITS.load(Relaxed), MISSES.load(Relaxed), PARKED_BYTES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
