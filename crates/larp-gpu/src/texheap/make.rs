//! `LARP_TEX_MAKE=recycle|ahead` (opt-in, off by default):
//! - `recycle`: parks dropped mip-handle textures by host resource shape (up to
//!   `LARP_TEX_RECYCLE_MB`, default 256 MiB) and hands them back to matching makes
//!   once their last submission has finished, skipping `CreatePlacedResource` +
//!   D3D12MA allocation overhead. Evicted before kept textures under VRAM budget
//!   pressure (`evict_for_budget`).
//! - `ahead`: `recycle` plus an off-thread worker that pre-creates mip-handle
//!   textures as soon as a kept-store miss opens a change.
//!
//! When unset/0, every hook is a single cached check with zero overhead.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATES, ID3D12Resource,
};
use windows::core::Interface;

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

fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let text = std::env::var("LARP_TEX_MAKE").unwrap_or_default();
        let m = match parse_mode(&text) {
            Some(m) => m,
            None => {
                tracing::warn!(value = %text, "LARP_TEX_MAKE: off, recycle, or ahead; anything else is off");
                0
            }
        };
        if m == 1 {
            tracing::info!(cap_mb = recycle_cap() >> 20, "LARP_TEX_MAKE=recycle: shape-keyed mip texture park enabled");
        } else if m == 2 {
            tracing::info!(
                cap_mb = recycle_cap() >> 20,
                "LARP_TEX_MAKE=ahead: shape-keyed mip texture park + off-thread pre-creation enabled"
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
    mode() >= 2
}

fn recycle_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("LARP_TEX_RECYCLE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb < (1 << 20))
            .unwrap_or(256)
            << 20
    })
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
    by: HashMap<Key, VecDeque<Parked>>,
    order: BTreeMap<u64, Key>,
    seq: u64,
    bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Park {}

static PARK: Mutex<Option<Park>> = Mutex::new(None);
static MBZ: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Park {
    fn pop_oldest(&mut self) -> Option<Parked> {
        let (seq, k) = self.order.pop_first()?;
        let q = self.by.get_mut(&k)?;
        let i = q.iter().position(|p| p.seq == seq)?;
        let p = q.remove(i)?;
        if q.is_empty() {
            self.by.remove(&k);
        }
        self.bytes = self.bytes.saturating_sub(p.bytes);
        Some(p)
    }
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
    if !recycle_on() || kind != KIND_MIP || queued > 0 {
        return Some(texture);
    }
    let cap = recycle_cap();
    if bytes == 0 || bytes > cap {
        return Some(texture);
    }
    let k = key(desc);
    let mut evicted = Vec::new();
    {
        let mut park = PARK.lock().unwrap_or_else(|e| e.into_inner());
        let park = park.get_or_insert_with(Park::default);
        park.seq += 1;
        let seq = park.seq;
        park.by
            .entry(k)
            .or_default()
            .push_back(Parked { seq, texture, bytes, started: crate::host::started(), state });
        park.order.insert(seq, k);
        park.bytes += bytes;
        while park.bytes > cap {
            let Some(p) = park.pop_oldest() else { break };
            evicted.push(p.texture);
        }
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
    if !recycle_on() || kind != KIND_MIP {
        return None;
    }
    let k = key(desc);
    let finished = crate::host::finished();
    let p = {
        let mut park = PARK.lock().unwrap_or_else(|e| e.into_inner());
        let park = park.as_mut()?;
        let q = park.by.get_mut(&k)?;
        let i = q.iter().position(|p| p.started <= finished)?;
        let p = q.remove(i)?;
        if q.is_empty() {
            park.by.remove(&k);
        }
        park.order.remove(&p.seq);
        park.bytes = park.bytes.saturating_sub(p.bytes);
        p
    };
    // SAFETY: live COM object; AddRef + Release probe leaves refcount unchanged.
    let refs = unsafe {
        let raw = p.texture.as_raw();
        let vtable = p.texture.vtable();
        (vtable.base__.base__.base__.base__.AddRef)(raw);
        (vtable.base__.base__.base__.base__.Release)(raw)
    };
    // SAFETY: plain GetDesc query on live resource.
    let made = unsafe { p.texture.GetDesc() };
    let rest = D3D12_RESOURCE_STATES(
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
    );
    let failed = if refs != 1 {
        Some(0usize)
    } else if key(&made) != k {
        Some(1usize)
    } else if p.state != D3D12_RESOURCE_STATE_COPY_DEST && p.state != rest {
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
        return None;
    }
    Some((p.texture, p.bytes, p.state))
}

/// Evicts the oldest parked texture under VRAM budget pressure before `crate::mips` drops kept textures.
pub(crate) fn evict_for_budget() -> Option<u64> {
    if !recycle_on() {
        return None;
    }
    let p = {
        let mut park = PARK.lock().unwrap_or_else(|e| e.into_inner());
        let park = park.as_mut()?;
        park.pop_oldest()?
    };
    let bytes = p.bytes;
    crate::host::retire_release(0, p.texture);
    Some(bytes)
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
