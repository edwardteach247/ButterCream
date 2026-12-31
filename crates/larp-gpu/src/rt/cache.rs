//! `LARP_RT_STRUCT_CACHE` (default ON, `=0` disables): caches static rehydrated
//! bottom-level acceleration structures by a sampled 128-bit content hash of
//! their inputs (ignoring virtual addresses), so reloaded assets reuse the
//! already-built BLAS instead of rebuilding on the GPU.
//!
//! Bound: `LARP_RT_STRUCT_CACHE_MB` (default 64 MiB), aged out after
//! `LARP_RT_STRUCT_CACHE_SECS` (default 30 s). Automatically relieved whole
//! via [`relieve`] whenever a slab or positions-pool allocation runs out of
//! room.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::{Lease, PostBuild, Range};
use crate::host::FastMap;

pub(crate) const OFF: u8 = 0;
pub(crate) const REPORT: u8 = 1;
pub(crate) const VERIFY: u8 = 2;
pub(crate) const LIVE: u8 = 3;

/// Switch, read once. Defaults to `LIVE` (`=0` / `off` disables).
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let text = std::env::var("LARP_RT_STRUCT_CACHE").unwrap_or_default();
        let mode = match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => OFF,
            "report" => REPORT,
            "verify" => VERIFY,
            "" | "1" | "on" | "true" | "yes" => LIVE,
            other => {
                tracing::warn!("LARP_RT_STRUCT_CACHE={other} is not 0, 1, report or verify; using 1");
                LIVE
            }
        };
        if mode != OFF {
            tracing::info!(
                mode = match mode {
                    REPORT => "report",
                    VERIFY => "verify",
                    _ => "1",
                },
                mb = bound() >> 20,
                secs = age().as_secs(),
                "LARP_RT_STRUCT_CACHE: rehydrated BLASes cached by sampled input hash"
            );
        }
        mode
    })
}

fn default_cache_mb_for(adapter_vram: u64, tight_vram: bool) -> u64 {
    // Tier by dedicated VRAM so <=9 GiB cards stay tight, >9..=13 GiB GPUs get 128 MiB
    // while headroom >= 1 GiB (clamping to 48 MiB under tight VRAM, matching sparse.rs:854),
    // and 16/24/32 GB GPUs (RTX 4080/4090/5090) retain the Vice City BLAS working set.
    if adapter_vram > 0 && adapter_vram <= (9 << 30) {
        48
    } else if adapter_vram > (9 << 30) && adapter_vram <= (13 << 30) {
        if tight_vram { 48 } else { 128 }
    } else if adapter_vram == 0 || adapter_vram <= (18 << 30) {
        256
    } else if adapter_vram <= (26 << 30) {
        512
    } else {
        1024
    }
}

#[cfg(test)]
fn default_cache_mb(adapter_vram: u64) -> u64 {
    let tight_vram = crate::cardmem::cached_figures()
        .is_some_and(|f| f.budget.saturating_sub(f.used) < (1u64 << 30));
    default_cache_mb_for(adapter_vram, tight_vram)
}

fn default_cache_secs(adapter_vram: u64) -> u64 {
    if adapter_vram > (18 << 30) { 180 } else { 60 }
}

/// Resolves a VRAM-tiered setting without latching before the Host exists:
/// an explicit env override latches immediately, but the tier lookup uses
/// `host_if_initialized` and returns `None` (caller falls back to the
/// `0`-VRAM tier *without* latching), so a pre-init call cannot pin a
/// 12 GiB card to the 256 MiB tier (nor trigger lazy D3D12 device
/// creation via `host()`).
fn tiered_setting(env: &str, tier: impl Fn(u64) -> u64) -> Option<u64> {
    if let Some(v) = std::env::var(env).ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        return Some(v);
    }
    crate::host::host_if_initialized().map(|h| tier(h.adapter_memory()))
}

fn bound() -> u64 {
    static ENV_MB: OnceLock<Option<u64>> = OnceLock::new();
    let env_mb = *ENV_MB.get_or_init(|| {
        std::env::var("LARP_RT_STRUCT_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
    });
    if let Some(mb) = env_mb {
        return mb << 20;
    }
    let Some(adapter_vram) = crate::host::host_if_initialized().map(|h| h.adapter_memory()) else {
        return default_cache_mb_for(0, false) << 20;
    };
    let tight_vram = crate::cardmem::cached_figures()
        .is_some_and(|f| f.budget.saturating_sub(f.used) < (1u64 << 30));
    default_cache_mb_for(adapter_vram, tight_vram) << 20
}

fn age() -> std::time::Duration {
    static SECS: OnceLock<u64> = OnceLock::new();
    if let Some(&secs) = SECS.get() {
        return std::time::Duration::from_secs(secs);
    }
    let Some(secs) = tiered_setting("LARP_RT_STRUCT_CACHE_SECS", default_cache_secs) else {
        return std::time::Duration::from_secs(default_cache_secs(0));
    };
    let _ = SECS.set(secs);
    std::time::Duration::from_secs(secs)
}

// ---- sampled 128-bit content key ----

struct Hasher([u64; 2]);

impl Hasher {
    const K: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F];

    fn new(seed: u64) -> Hasher {
        Hasher([seed ^ 0x243F_6A88_85A3_08D3, seed.rotate_left(32) ^ 0x1319_8A2E_0370_7344])
    }

    #[inline(always)]
    fn word(&mut self, w: u64) {
        for (h, k) in self.0.iter_mut().zip(Self::K) {
            let x = (*h ^ w).wrapping_mul(k);
            *h = x ^ (x >> 31) ^ (x << 17);
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        let mut chunks = b.chunks_exact(8);
        for c in &mut chunks {
            self.word(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.word(u64::from_le_bytes(w) ^ ((rest.len() as u64) << 56));
        }
        self.word(b.len() as u64);
    }

    fn finish(&self) -> Key {
        Key(self.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Key([u64; 2]);

pub(super) struct Keyed {
    key: Key,
    places: u64,
    full: Option<Key>,
}

const W_TOP: usize = 0;
const W_UPDATE: usize = 1;
const W_OWNED: usize = 2;
const W_UNREADABLE: usize = 3;

fn readable(at: u64, len: u64) -> Result<(), usize> {
    match crate::pieces::check_unwritten_range(at, len) {
        crate::pieces::UnwrittenRead::Ok => Ok(()),
        crate::pieces::UnwrittenRead::Owned => Err(W_OWNED),
        crate::pieces::UnwrittenRead::Unreadable => Err(W_UNREADABLE),
    }
}

fn content(h: &mut Hasher, at: u64, len: u64, full: bool, is_piece: bool) -> Result<(), usize> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with_borrow_mut(|buf| {
        let mut take = |h: &mut Hasher, from: u64, n: u64| -> Result<(), usize> {
            let n = n as usize;
            if buf.len() < n {
                buf.resize(n, 0);
            }
            let slice = &mut buf[..n];
            if is_piece {
                match crate::pieces::read_unwritten_into(at, from, slice) {
                    crate::pieces::UnwrittenRead::Ok => {}
                    crate::pieces::UnwrittenRead::Owned => return Err(W_OWNED),
                    crate::pieces::UnwrittenRead::Unreadable => return Err(W_UNREADABLE),
                }
            } else if !crate::host::read_into(at.wrapping_add(from) as *const u8, slice) {
                return Err(W_UNREADABLE);
            }
            h.word(from);
            h.bytes(slice);
            Ok(())
        };
        if full || len <= 8 << 10 {
            let mut from = 0;
            while from < len {
                let n = (len - from).min(64 << 10);
                take(h, from, n)?;
                from += n;
            }
        } else {
            take(h, 0, 4 << 10)?;
            let span = len - (8 << 10);
            for k in 0..32u64 {
                let from = (4 << 10) + (span * k / 32) / 256 * 256;
                take(h, from, 256u64.min(len - (4 << 10) - from))?;
            }
            take(h, len - (4 << 10), 4 << 10)?;
        }
        h.word(len);
        Ok(())
    })
}

#[inline]
fn hash_buffer(h: &mut Hasher, f: Option<&mut Hasher>, at: u64, len: u64, known_unowned: bool) -> Result<(), usize> {
    if len == 0 {
        h.word(0);
        if let Some(f) = f {
            f.word(0);
        }
        return Ok(());
    }
    let is_piece = if at.checked_add(len).is_none() {
        readable(at, len)?;
        true
    } else if known_unowned {
        false
    } else if !crate::pieces::holds(at, len) {
        if crate::regions::owned(at as usize, len as usize) {
            return Err(W_OWNED);
        }
        false
    } else {
        // For `len <= 8 KiB`, `content()` issues a single `read_unwritten_into(at, 0, ..len)`
        // that validates `written`, `decommitted`, and `used` under one `STATE` read lock.
        if len > 8 << 10 {
            readable(at, len)?;
        }
        true
    };
    content(h, at, len, false, is_piece)?;
    if let Some(f) = f {
        content(f, at, len, true, is_piece)?;
    }
    Ok(())
}

/// Clean-room extension (`W8C-4` #19): also cache static immutable `built()`
/// BLASes (`!top && !ALLOW_UPDATE && posts.is_empty()`) whenever
/// `LARP_RT_STRUCT_CACHE` is `LIVE`.
#[inline]
pub(super) fn built_cache_enabled() -> bool {
    mode() == LIVE
}

#[cfg(test)]
pub(super) fn key_from_header(hdr_words: [u32; 6]) -> Option<Keyed> {
    let mut last_committed = (0u64, 0u64);
    key_from_header_with(hdr_words, &mut last_committed, None, &[], None, false, crate::bvh::packed_indices)
}

#[inline]
pub(super) fn note_unreadable() {
    add(K_UNKEYED + W_UNREADABLE, 1);
}

/// Computes the sampled content key for `hdr_words`, reusing the caller's cached
/// committed-span cursor, pre-read 56-byte geometry descriptors (when all `h.count`
/// words were already bulk-read), sorted pre-read `(geom_idx, [u32; 12])` transforms,
/// and cached packed-IB byte-length lookup so `rehydrated()` and static `built()` do
/// not re-read descriptors/transforms or bypass `PackedIbCache`.
///
/// When `known_unowned` is `true`, the caller has already confirmed `!pieces::holds`
/// and `!regions::owned` for every VB/IB referenced by `hdr_words` in the current call.
/// When `out_transforms` is `Some`, every non-null transform (whether reused from
/// `pre_transforms` or read here) is appended in ascending geometry-index order.
#[allow(clippy::too_many_arguments)]
pub(super) fn key_from_header_with(
    hdr_words: [u32; 6],
    last_committed: &mut (u64, u64),
    pre_read_geoms: Option<&[[u32; 14]]>,
    pre_transforms: &[(u32, [u32; 12])],
    out_transforms: Option<&mut Vec<(u32, [u32; 12])>>,
    known_unowned: bool,
    packed_ib_len: impl FnMut(u64) -> u64,
) -> Option<Keyed> {
    let h = super::header_words(hdr_words).ok()?;
    match key_of_header(h, last_committed, pre_read_geoms, pre_transforms, out_transforms, known_unowned, packed_ib_len) {
        Ok(k) => {
            add(K_KEYED, 1);
            Some(k)
        }
        Err(w) => {
            add(K_UNKEYED + w, 1);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn key_of_header(
    h: super::Header,
    last_committed: &mut (u64, u64),
    pre_read_geoms: Option<&[[u32; 14]]>,
    pre_transforms: &[(u32, [u32; 12])],
    mut out_transforms: Option<&mut Vec<(u32, [u32; 12])>>,
    known_unowned: bool,
    mut packed_ib_len: impl FnMut(u64) -> u64,
) -> Result<Keyed, usize> {
    if h.top {
        return Err(W_TOP);
    }
    if h.flags & 0x1 != 0 {
        return Err(W_UPDATE);
    }
    let full = mode() == VERIFY;
    let mut k = Hasher::new(1);
    let mut f = Hasher::new(2);
    let mut places = Hasher::new(3);
    k.word(u64::from(h.flags));
    k.word(u64::from(h.count));
    let count = h.count as usize;
    let pre = match pre_read_geoms {
        Some(slice) if slice.len() == count => Some(slice),
        _ => {
            let n = super::committed_array_cap_cached(h.descs, h.count, 56, last_committed);
            if n < count {
                return Err(W_UNREADABLE);
            }
            None
        }
    };
    let mut xf_pos = 0usize;
    for i in 0..count {
        let gw = match pre {
            Some(slice) => slice[i],
            None => super::read::<[u32; 14]>(h.descs + (i as u64) * 56).ok_or(W_UNREADABLE)?,
        };
        let desc = super::describe_words(gw, 0).map_err(|_| W_UNREADABLE)?;
        let w64 = |j: usize| u64::from(gw[2 * j]) | (u64::from(gw[2 * j + 1]) << 32);
        k.word(w64(0));
        k.word(u64::from(desc.transform != 0));
        k.word(w64(2));
        k.word(w64(3));
        k.word(0);
        k.word(0);
        k.word(w64(6));
        places.word(desc.ib);
        places.word(desc.vb);
        if desc.transform != 0 {
            let gi = i as u32;
            while xf_pos < pre_transforms.len() && pre_transforms[xf_pos].0 < gi {
                xf_pos += 1;
            }
            let t_words = if xf_pos < pre_transforms.len() && pre_transforms[xf_pos].0 == gi {
                let w = pre_transforms[xf_pos].1;
                xf_pos += 1;
                w
            } else {
                super::read::<[u32; 12]>(desc.transform).ok_or(W_UNREADABLE)?
            };
            if let Some(out) = out_transforms.as_deref_mut() {
                out.push((gi, t_words));
            }
            for j in 0..6usize {
                k.word(u64::from(t_words[2 * j]) | (u64::from(t_words[2 * j + 1]) << 32));
            }
        }
        if desc.vertices > 0 {
            let len = u64::from(desc.vertices - 1) * desc.stride + super::vertex_bytes(desc.vertex_format);
            let (at, len) = if desc.vertex_format == 16 {
                (desc.vb.checked_sub(super::HEADER).ok_or(W_UNREADABLE)?, len + super::HEADER)
            } else {
                (desc.vb, len)
            };
            hash_buffer(&mut k, full.then_some(&mut f), at, len, known_unowned)?;
        }
        let indices = match desc.index_format {
            0 => 0,
            57 => u64::from(desc.indices) * 2,
            42 => u64::from(desc.indices) * 4,
            _ => packed_ib_len(desc.ib),
        };
        if desc.index_format != 0 {
            if indices == 0 {
                return Err(W_UNREADABLE);
            }
            hash_buffer(&mut k, full.then_some(&mut f), desc.ib, indices, known_unowned)?;
        }
    }
    Ok(Keyed { key: k.finish(), places: places.finish().0[0], full: full.then(|| f.finish()) })
}

// ---- the cache ----

/// Linked opacity-micromap bundle retained alongside a cached (including
/// compacted) BLAS entry (`PEG-10`). Holds `Arc<super::Omms>` keep-alive
/// ownership alongside the per-geometry OMM array GPU VAs, originating source
/// key, monotonic generation, and whether the BLAS entry is compacted.
#[derive(Clone)]
pub(super) struct OmmBundleLink {
    pub(super) omm_arrays: Vec<u64>,
    pub(super) omms: Option<Arc<super::Omms>>,
    pub(super) source_key: u64,
    pub(super) generation: u64,
    pub(super) compacted: bool,
}

impl std::fmt::Debug for OmmBundleLink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OmmBundleLink")
            .field("omm_arrays_len", &self.omm_arrays.len())
            .field("has_omms", &self.omms.is_some())
            .field("source_key", &format_args!("{:#x}", self.source_key))
            .field("generation", &self.generation)
            .field("compacted", &self.compacted)
            .finish()
    }
}

impl OmmBundleLink {
    /// Returns a cloned bundle only when all non-zero OMM array GPU VAs are
    /// backed by a live `Arc<Omms>` keep-alive handle (never returns dangling VAs).
    #[inline]
    fn sanitized_for_hit(&self) -> Option<Self> {
        if self.omm_arrays.iter().any(|&va| va != 0) && self.omms.is_none() {
            return None;
        }
        Some(self.clone())
    }
}

static OMM_BUNDLE_GEN: AtomicU64 = AtomicU64::new(1);

struct Entry {
    bytes: u64,
    used: std::time::Instant,
    /// Monotonic touch sequence number mirrored in `Cache::lru` for O(log N) exact LRU eviction.
    seq: u64,
    places: u64,
    full: Option<Key>,
    kept: Option<Kept>,
    /// Optional compacted BLAS + OMM bundle link retained across cache hits (`PEG-10`).
    omm_bundle: Option<OmmBundleLink>,
}

/// Layer-owned slab backing for a cached immutable BLAS.
///
/// Only layer-owned `Lease` allocations may enter `CACHE`: title-arena placed
/// blocks (`Structure::lease.is_none()`) are owned by the title's BVH arena
/// allocator and can be freed & overwritten at any time while another cached
/// alias is still live in a TLAS (causing infinite BVH traversal -> `0x887A0006`).
struct Kept {
    lease: Arc<Lease>,
    range: Option<Arc<Range>>,
    compacted: Option<(Arc<PostBuild>, u32)>,
    compactable: bool,
    sent: Arc<AtomicBool>,
}

// SAFETY: D3D12 objects are free-threaded; post-build mapping is read-only.
unsafe impl Send for Kept {}

struct Cache {
    by_key: FastMap<Key, Entry>,
    /// Monotonically ordered LRU index (`seq -> Key`) replacing O(N) full-map scans.
    lru: BTreeMap<u64, Key>,
    /// Reverse index (`source_key -> Vec<Key>`) for O(1) OMM bundle invalidation.
    omm_by_source: FastMap<u64, Vec<Key>>,
    next_seq: u64,
    bytes: u64,
    last_sweep: std::time::Instant,
}

impl Cache {
    fn new(now: std::time::Instant) -> Self {
        Self {
            by_key: FastMap::default(),
            lru: BTreeMap::new(),
            omm_by_source: FastMap::default(),
            next_seq: 0,
            bytes: 0,
            last_sweep: now,
        }
    }

    #[inline]
    fn alloc_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        seq
    }

    fn link_omm_index(&mut self, key: Key, source_key: u64) {
        let bucket = self.omm_by_source.entry(source_key).or_default();
        if !bucket.contains(&key) {
            bucket.push(key);
        }
    }

    fn unlink_omm_index(&mut self, key: Key, source_key: u64) {
        let empty = if let Some(bucket) = self.omm_by_source.get_mut(&source_key) {
            if let Some(pos) = bucket.iter().position(|&k| k == key) {
                bucket.swap_remove(pos);
            }
            bucket.is_empty()
        } else {
            false
        };
        if empty {
            self.omm_by_source.remove(&source_key);
        }
    }

    fn insert_entry(&mut self, key: Key, mut entry: Entry, max_bytes: u64) -> Vec<Entry> {
        let mut gone = Vec::new();
        let seq = self.alloc_seq();
        entry.seq = seq;
        let bytes = entry.bytes;
        let new_omm_src = entry.omm_bundle.as_ref().map(|b| b.source_key);
        if let Some(old) = self.by_key.insert(key, entry) {
            self.lru.remove(&old.seq);
            self.bytes = self.bytes.saturating_sub(old.bytes);
            if let Some(ref b) = old.omm_bundle {
                self.unlink_omm_index(key, b.source_key);
            }
            gone.push(old);
        }
        if let Some(src) = new_omm_src {
            self.link_omm_index(key, src);
        }
        self.lru.insert(seq, key);
        self.bytes = self.bytes.saturating_add(bytes);
        while self.bytes > max_bytes {
            let Some((_, oldest)) = self.lru.pop_first() else { break };
            if let Some(e) = self.by_key.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(e.bytes);
                if let Some(ref b) = e.omm_bundle {
                    self.unlink_omm_index(oldest, b.source_key);
                    add(K_OMM_EVICTED, 1);
                }
                add(K_EVICTED, 1);
                gone.push(e);
            }
        }
        gone
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn update_omm_bundle(&mut self, key: Key, bundle: Option<OmmBundleLink>) -> Option<OmmBundleLink> {
        let old = self.by_key.get_mut(&key)?.omm_bundle.take();
        if let Some(ref prev) = old {
            self.unlink_omm_index(key, prev.source_key);
        }
        if let Some(ref next) = bundle {
            self.link_omm_index(key, next.source_key);
        }
        if let Some(entry) = self.by_key.get_mut(&key) {
            entry.omm_bundle = bundle;
        }
        old
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn invalidate_key(&mut self, key: Key) -> Option<Entry> {
        let e = self.by_key.remove(&key)?;
        self.lru.remove(&e.seq);
        self.bytes = self.bytes.saturating_sub(e.bytes);
        if let Some(ref b) = e.omm_bundle {
            self.unlink_omm_index(key, b.source_key);
            add(K_OMM_INVALIDATED, 1);
        }
        Some(e)
    }

    /// Detaches stale OMM bundle links indexed under `source_key` (all when
    /// `max_stale_gen` is `None`, or those with `generation <= g`), returning
    /// detached bundles so `Arc<Omms>` drops outside the cache mutex.
    #[cfg_attr(not(test), allow(dead_code))]
    fn invalidate_omm_source(
        &mut self,
        source_key: u64,
        max_stale_gen: Option<u64>,
    ) -> Vec<OmmBundleLink> {
        let Some(keys) = self.omm_by_source.get(&source_key).cloned() else {
            return Vec::new();
        };
        let mut dropped = Vec::new();
        for key in keys {
            let stale = self
                .by_key
                .get(&key)
                .and_then(|e| e.omm_bundle.as_ref())
                .is_some_and(|b| b.source_key == source_key && max_stale_gen.is_none_or(|g| b.generation <= g));
            if !stale {
                continue;
            }
            if let Some(entry) = self.by_key.get_mut(&key)
                && let Some(prev) = entry.omm_bundle.take()
            {
                self.unlink_omm_index(key, prev.source_key);
                add(K_OMM_INVALIDATED, 1);
                dropped.push(prev);
            }
        }
        dropped
    }

    fn touch_entry(&mut self, key: Key, now: std::time::Instant) -> Option<&Entry> {
        let seq = self.alloc_seq();
        let old_seq = {
            let e = self.by_key.get_mut(&key)?;
            let prev = e.seq;
            e.used = now;
            e.seq = seq;
            prev
        };
        self.lru.remove(&old_seq);
        self.lru.insert(seq, key);
        self.by_key.get(&key)
    }

    fn age_out_with(&mut self, now: std::time::Instant, max_age: std::time::Duration) -> Vec<Entry> {
        let mut gone = Vec::new();
        // `lru` is strictly monotonic with `used`, so pop expired entries from the front in O(K log N).
        while let Some((&seq, &key)) = self.lru.first_key_value() {
            let expired = self
                .by_key
                .get(&key)
                .is_none_or(|e| now.saturating_duration_since(e.used) > max_age);
            if !expired {
                break;
            }
            self.lru.remove(&seq);
            if let Some(e) = self.by_key.remove(&key) {
                self.bytes = self.bytes.saturating_sub(e.bytes);
                if let Some(ref b) = e.omm_bundle {
                    self.unlink_omm_index(key, b.source_key);
                    add(K_OMM_EVICTED, 1);
                }
                add(K_AGED, 1);
                gone.push(e);
            }
        }
        gone
    }

    /// Evicts oldest LRU entries eligible under `eligible_bytes` until at least
    /// `need_bytes` are reclaimed (or drains every eligible entry when `need_bytes == 0`).
    fn relieve_entries(&mut self, need_bytes: u64, mut eligible_bytes: impl FnMut(&Entry) -> u64) -> Vec<Entry> {
        let mut freed = 0u64;
        let mut pick: Vec<(u64, Key)> = Vec::new();
        for (&seq, &key) in &self.lru {
            let Some(e) = self.by_key.get(&key) else {
                pick.push((seq, key));
                continue;
            };
            let b = eligible_bytes(e);
            if b == 0 {
                continue;
            }
            pick.push((seq, key));
            freed = freed.saturating_add(b);
            if need_bytes > 0 && freed >= need_bytes {
                break;
            }
        }
        let mut gone = Vec::with_capacity(pick.len());
        for (seq, key) in pick {
            self.lru.remove(&seq);
            if let Some(e) = self.by_key.remove(&key) {
                self.bytes = self.bytes.saturating_sub(e.bytes);
                if let Some(ref b) = e.omm_bundle {
                    self.unlink_omm_index(key, b.source_key);
                    add(K_OMM_EVICTED, 1);
                }
                gone.push(e);
            }
        }
        gone
    }
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Cache) -> R) -> R {
    let mut c = larp_tracy::lock_mutex(&CACHE, larp_tracy::location!("lock wait: RT::CACHE"));
    f(c.get_or_insert_with(|| Cache::new(std::time::Instant::now())))
}

pub(super) struct Hit {
    pub(super) lease: Arc<Lease>,
    pub(super) range: Option<Arc<Range>>,
    pub(super) compacted: Option<(Arc<PostBuild>, u32)>,
    pub(super) compactable: bool,
    pub(super) omm_bundle: Option<OmmBundleLink>,
}

pub(super) fn look(keyed: &Keyed) -> Option<Hit> {
    let now = std::time::Instant::now();
    let (hit, gone) = with(|c| {
        // Periodic O(1) amortized age sweep (every 5 s) instead of scanning all
        // cache entries on every single `look()` call.
        let gone = if now.saturating_duration_since(c.last_sweep) >= std::time::Duration::from_secs(5) {
            c.last_sweep = now;
            age_out(c, now)
        } else {
            Vec::new()
        };
        let Some(e) = c.touch_entry(keyed.key, now) else {
            add(K_MISSES, 1);
            return (None, gone);
        };
        if e.places != keyed.places {
            add(K_HITS_MOVED, 1);
        }
        if let (Some(a), Some(b)) = (&e.full, &keyed.full) {
            add(K_COMPARED, 1);
            if a != b {
                add(K_MISMATCH, 1);
            }
        }
        let hit = match &e.kept {
            Some(k) if k.sent.load(Ordering::Acquire) => {
                let omm_bundle = e.omm_bundle.as_ref().and_then(OmmBundleLink::sanitized_for_hit);
                if omm_bundle.is_some() {
                    add(K_OMM_HITS, 1);
                }
                Some(Hit {
                    lease: k.lease.clone(),
                    range: k.range.clone(),
                    compacted: k.compacted.clone(),
                    compactable: k.compactable,
                    omm_bundle,
                })
            }
            Some(_) => {
                add(K_UNSENT, 1);
                None
            }
            None => None,
        };
        add(K_HITS, 1);
        add(K_HIT_BYTES, e.bytes);
        (hit, gone)
    });
    drop(gone);
    if hit.is_some() {
        add(K_REUSED, 1);
    }
    hit
}

pub(super) fn built(l: &crate::host::HostList, dest: u64, keyed: Keyed, result_bytes: u64) {
    let sent = Arc::new(AtomicBool::new(false));
    let mark = Arc::clone(&sent);
    if built_with_sent(sent, dest, keyed, result_bytes) {
        l.defer_host(move || mark.store(true, Ordering::Release));
    }
}

/// Inserts a newly built/rehydrated immutable BLAS into the cache using a caller-owned
/// `sent` completion flag (allowing `larp-rt-record` async batches to populate the cache
/// without forcing `allow_async = false` or stalling the title thread!).
pub(super) fn built_with_sent(
    sent: Arc<AtomicBool>,
    dest: u64,
    keyed: Keyed,
    result_bytes: u64,
) -> bool {
    let now = std::time::Instant::now();
    let (kept, omm_bundle) = if mode() == LIVE {
        let m = super::map_read();
        let Some(s) = m.as_ref().and_then(|m| m.get(&dest)).filter(|s| !s.top && !s.updatable) else {
            return false;
        };
        let Some(lease) = s.lease.clone() else {
            return false;
        };
        lease.cached.store(true, Ordering::Relaxed);
        let omm_bundle = if s.omms.is_some() && !s.omm_arrays.is_empty() {
            Some(OmmBundleLink {
                omm_arrays: s.omm_arrays.clone(),
                omms: s.omms.clone(),
                source_key: dest,
                generation: OMM_BUNDLE_GEN.fetch_add(1, Ordering::Relaxed),
                compacted: !s.compactable && s.compacted.is_some(),
            })
        } else {
            None
        };
        (
            Some(Kept {
                lease,
                range: s.range.as_ref().map(super::RangeOwner::arc),
                compacted: s.compacted.clone(),
                compactable: s.compactable,
                sent,
            }),
            omm_bundle,
        )
    } else {
        (None, None)
    };
    let has_kept = kept.is_some();
    let bytes = kept.as_ref().map_or(result_bytes, |k| k.lease.len + k.range.as_ref().map_or(0, |r| r.len));
    let gone = with(|c| {
        add(K_KEPT, 1);
        c.insert_entry(
            keyed.key,
            Entry { bytes, used: now, seq: 0, places: keyed.places, full: keyed.full, kept, omm_bundle },
            bound(),
        )
    });
    drop(gone);
    has_kept
}

fn age_out(c: &mut Cache, now: std::time::Instant) -> Vec<Entry> {
    c.age_out_with(now, age())
}

/// Which backing pool a targeted [`relieve_for`] eviction must free bytes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RelieveTarget {
    Any,
    Pool,
    Slab { staging: bool },
}

/// Drops cached BLAS entries in LRU order until at least `need_bytes` are freed
/// (or drains the entire cache when `need_bytes == 0`).
pub(super) fn relieve(need_bytes: u64) -> bool {
    relieve_for(need_bytes, RelieveTarget::Any)
}

/// Drops oldest LRU cached BLAS entries holding `target` backing until at least
/// `need_bytes` are freed (or all matching entries when `need_bytes == 0`).
pub(super) fn relieve_for(need_bytes: u64, target: RelieveTarget) -> bool {
    if mode() != LIVE {
        return false;
    }
    let gone: Vec<Entry> = {
        let Ok(mut c) = CACHE.try_lock() else { return false };
        let Some(c) = c.as_mut() else { return false };
        if need_bytes == 0 && target == RelieveTarget::Any {
            c.bytes = 0;
            c.lru.clear();
            c.omm_by_source.clear();
            c.by_key.drain().map(|(_, e)| e).collect()
        } else {
            c.relieve_entries(need_bytes, |e| {
                let Some(k) = e.kept.as_ref() else { return 0 };
                match target {
                    RelieveTarget::Any => e.bytes,
                    RelieveTarget::Pool => k.range.as_ref().map_or(0, |r| r.len),
                    RelieveTarget::Slab { staging } => if k.lease.staging == staging { k.lease.len } else { 0 },
                }
            })
        }
    };
    let any = gone.iter().any(|e| e.kept.is_some());
    add(K_RELIEVED, gone.len() as u64);
    drop(gone);
    any
}

// ---- lightweight counters ----

const K_KEYED: usize = 0;
const K_UNKEYED: usize = 1;
const K_MISSES: usize = 5;
const K_HITS: usize = 6;
const K_HIT_BYTES: usize = 7;
const K_HITS_MOVED: usize = 8;
const K_REUSED: usize = 9;
const K_UNSENT: usize = 10;
const K_KEPT: usize = 11;
const K_EVICTED: usize = 12;
const K_AGED: usize = 13;
const K_RELIEVED: usize = 14;
const K_COMPARED: usize = 15;
const K_MISMATCH: usize = 16;
const K_OMM_HITS: usize = 17;
const K_OMM_EVICTED: usize = 18;
const K_OMM_INVALIDATED: usize = 19;
static K: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

fn add(at: usize, n: u64) {
    K[at].fetch_add(n, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let k = K.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let m = mode();
    if m == OFF {
        return;
    }
    let (entries, bytes) = {
        let c = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        c.as_ref().map_or((0, 0), |c| (c.by_key.len(), c.bytes))
    };
    let f = |i: usize| k[i] as f64 / frames.max(1.0);
    tracing::debug!(
        "LARP_RT_STRUCT_CACHE={} per frame: keyed {:.2}, hits {:.2} ({:.2} MB, moved {:.2}, reused {:.2}, unsent {:.2}, omm_hits {:.2}), \
         misses {:.2}, evicted {:.2} (omm {:.2}), aged {:.2}, omm_invalidated {:.2}, relieved {:.2}; kept {} ({:.1} MB / {} MB); mismatch {}",
        match m {
            REPORT => "report",
            VERIFY => "verify",
            _ => "1",
        },
        f(K_KEYED),
        f(K_HITS),
        f(K_HIT_BYTES) / 1_048_576.0,
        f(K_HITS_MOVED),
        f(K_REUSED),
        f(K_UNSENT),
        f(K_OMM_HITS),
        f(K_MISSES),
        f(K_EVICTED),
        f(K_OMM_EVICTED),
        f(K_AGED),
        f(K_OMM_INVALIDATED),
        f(K_RELIEVED),
        entries,
        bytes as f64 / 1_048_576.0,
        bound() >> 20,
        k[K_MISMATCH],
    );
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{Cache, Entry, Key, OmmBundleLink, default_cache_mb, default_cache_mb_for, default_cache_secs};

    fn dummy_entry(bytes: u64, used: Instant) -> Entry {
        Entry { bytes, used, seq: 0, places: 0, full: None, kept: None, omm_bundle: None }
    }

    fn dummy_entry_with_omm(bytes: u64, used: Instant, source_key: u64, generation: u64, compacted: bool) -> Entry {
        Entry {
            bytes,
            used,
            seq: 0,
            places: 0,
            full: None,
            kept: None,
            omm_bundle: Some(OmmBundleLink {
                omm_arrays: Vec::new(),
                omms: None,
                source_key,
                generation,
                compacted,
            }),
        }
    }

    #[test]
    fn rt_struct_cache_default_scales_across_vram_tiers() {
        assert_eq!(default_cache_mb_for(8 << 30, false), 48);
        assert_eq!(default_cache_mb_for(9 << 30, false), 48);
        assert_eq!(default_cache_mb_for((9 << 30) + 1, false), 128);
        assert_eq!(default_cache_mb_for(12 << 30, false), 128);
        assert_eq!(default_cache_mb_for(13 << 30, false), 128);
        assert_eq!(default_cache_mb_for(12 << 30, true), 48);
        assert_eq!(default_cache_mb_for(13 << 30, true), 48);
        assert_eq!(default_cache_mb_for(16 << 30, false), 256);
        assert_eq!(default_cache_mb_for(24 << 30, false), 512);
        assert_eq!(default_cache_mb_for(32 << 30, false), 1024);
        assert_eq!(default_cache_mb_for(0, false), 256);
        assert_eq!(default_cache_mb(8 << 30), 48);
        assert_eq!(default_cache_mb(16 << 30), 256);
        assert_eq!(default_cache_secs(12 << 30), 60);
        assert_eq!(default_cache_secs(16 << 30), 60);
        assert_eq!(default_cache_secs(24 << 30), 180);
        assert_eq!(default_cache_secs(32 << 30), 180);
    }

    #[test]
    fn lru_eviction_and_age_out_are_exact_in_btreemap_order() {
        let t0 = Instant::now();
        let mut c = Cache::new(t0);
        let k1 = Key([1, 10]);
        let k2 = Key([2, 20]);
        let k3 = Key([3, 30]);
        let k4 = Key([4, 40]);

        assert!(c.insert_entry(k1, dummy_entry(100, t0), 250).is_empty());
        assert!(c.insert_entry(k2, dummy_entry(100, t0 + Duration::from_secs(1)), 250).is_empty());
        // Touch k1 so k2 becomes the LRU entry.
        assert!(c.touch_entry(k1, t0 + Duration::from_secs(2)).is_some());
        // Inserting k3 (100 bytes -> 300 > 250) must evict k2, keeping k1 and k3.
        let evicted = c.insert_entry(k3, dummy_entry(100, t0 + Duration::from_secs(3)), 250);
        assert_eq!(evicted.len(), 1);
        assert_eq!(c.bytes, 200);
        assert!(c.by_key.contains_key(&k1));
        assert!(!c.by_key.contains_key(&k2));
        assert!(c.by_key.contains_key(&k3));
        assert_eq!(c.lru.len(), 2);

        // Age out entries older than 5 s at t0 + 8 s: k1 (t0 + 2s, age 6s) expires, k3 (t0 + 3s, age 5s) stays.
        let aged = c.age_out_with(t0 + Duration::from_secs(8), Duration::from_secs(5));
        assert_eq!(aged.len(), 1);
        assert!(!c.by_key.contains_key(&k1));
        assert!(c.by_key.contains_key(&k3));
        assert_eq!(c.bytes, 100);
        assert_eq!(c.lru.len(), 1);

        // Replacing k3 must not leak stale `lru` entries.
        let replaced = c.insert_entry(k3, dummy_entry(150, t0 + Duration::from_secs(9)), 250);
        assert_eq!(replaced.len(), 1);
        assert_eq!(c.bytes, 150);
        assert_eq!(c.lru.len(), 1);

        // Inserting k4 (120 -> 270 > 250) evicts k3 cleanly.
        let evicted2 = c.insert_entry(k4, dummy_entry(120, t0 + Duration::from_secs(10)), 250);
        assert_eq!(evicted2.len(), 1);
        assert_eq!(c.bytes, 120);
        assert!(c.by_key.contains_key(&k4));
        assert_eq!(c.lru.len(), 1);
    }

    #[test]
    fn key_from_header_with_matches_key_from_header_and_reuses_preread() {
        use super::{Hasher, W_TOP, W_UNREADABLE, W_UPDATE, key_of_header};

        let mut vb = vec![0u8; 12 * 1024];
        for (i, b) in vb.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ (i >> 3)) as u8;
        }
        let mut ib = vec![0u16; 18];
        for (i, v) in ib.iter_mut().enumerate() {
            *v = (i as u16) % 12;
        }
        let mut packed_ib = vec![0u8; 64];
        for (i, b) in packed_ib.iter_mut().enumerate() {
            *b = (i.wrapping_mul(13) + 5) as u8;
        }
        let xform0: [u32; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let xform1: [u32; 12] = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
        let make_geom = |flags: u32, xform: u64, ifmt: u32, vfmt: u32, ic: u32, vc: u32, ib_p: u64, vb_p: u64, stride: u64| -> [u32; 14] {
            [
                0,
                flags,
                xform as u32,
                (xform >> 32) as u32,
                ifmt,
                vfmt,
                ic,
                vc,
                ib_p as u32,
                (ib_p >> 32) as u32,
                vb_p as u32,
                (vb_p >> 32) as u32,
                stride as u32,
                (stride >> 32) as u32,
            ]
        };
        let g0 = make_geom(1, xform0.as_ptr() as u64, 57, 6, 18, 1000, ib.as_ptr() as u64, vb.as_ptr() as u64, 12);
        let g1 = make_geom(2, xform1.as_ptr() as u64, 57, 6, 12, 8, ib.as_ptr() as u64, vb.as_ptr() as u64, 12);
        let geoms = [g0, g1];
        let descs_ptr = geoms.as_ptr() as u64;
        let hdr = [1, 0x04, 2, 0, descs_ptr as u32, (descs_ptr >> 32) as u32];
        let parsed = super::super::header_words(hdr).unwrap();

        let base = super::key_from_header(hdr).expect("base key");
        // Verify pre-read geoms + partial pre-transform (only g0) + known_unowned produces identical key
        // and records both transforms into `out_xforms`.
        let mut last = (0u64, 0u64);
        let mut out_xforms = Vec::new();
        let with_pre = super::key_from_header_with(
            hdr,
            &mut last,
            Some(&geoms),
            &[(0, xform0)],
            Some(&mut out_xforms),
            true,
            |_| panic!("packed_ib_len must not be called for R16_UINT"),
        )
        .expect("pre-read key");
        assert_eq!(base.key, with_pre.key);
        assert_eq!(base.places, with_pre.places);
        assert_eq!(base.full, with_pre.full);
        assert_eq!(out_xforms, vec![(0, xform0), (1, xform1)]);

        // Verify `pre_read_geoms` and `pre_transforms` are actually used without dereferencing invalid pointers.
        let mut bad_g0 = g0;
        bad_g0[2] = 0x1000;
        bad_g0[3] = 0;
        let mut bad_hdr = hdr;
        bad_hdr[4] = 0x1000;
        bad_hdr[5] = 0;
        let bad_parsed = super::super::header_words(bad_hdr).unwrap();
        let mut out_xforms2 = Vec::new();
        let from_pre = key_of_header(
            bad_parsed,
            &mut last,
            Some(&[bad_g0, g1]),
            &[(0, xform0)],
            Some(&mut out_xforms2),
            false,
            |_| 0,
        )
        .expect("pre-read bypasses header descriptor pointer and xform0 pointer");
        assert_eq!(base.key, from_pre.key);
        assert_eq!(base.places, from_pre.places);
        assert_eq!(out_xforms2, vec![(0, xform0), (1, xform1)]);

        // Verify `packed_ib_len` callback is used for packed index format 53.
        let gp = make_geom(0, 0, 53, 6, 3, 4, packed_ib.as_ptr() as u64, vb.as_ptr() as u64, 12);
        let p_hdr = super::super::header_words([1, 0, 1, 0, 0x1000, 0]).unwrap();
        let mut ib_calls = 0usize;
        let pk = key_of_header(p_hdr, &mut last, Some(&[gp]), &[], None, true, |addr| {
            ib_calls += 1;
            assert_eq!(addr, packed_ib.as_ptr() as u64);
            64
        })
        .expect("packed key");
        assert_eq!(ib_calls, 1);
        assert_ne!(pk.key, Hasher::new(1).finish());

        // Verify error classification matches `W_TOP`, `W_UPDATE`, `W_UNREADABLE`.
        let top_h = super::super::header_words([0, 0, 1, 0, 0, 0]).unwrap();
        assert_eq!(key_of_header(top_h, &mut last, None, &[], None, false, |_| 0).err(), Some(W_TOP));
        let upd_h = super::super::header_words([1, 0x1, 1, 0, 0, 0]).unwrap();
        assert_eq!(key_of_header(upd_h, &mut last, None, &[], None, false, |_| 0).err(), Some(W_UPDATE));
        let bad_h = super::super::header_words([1, 0, 1, 0, 0x1000, 0]).unwrap();
        assert_eq!(key_of_header(bad_h, &mut last, None, &[], None, false, |_| 0).err(), Some(W_UNREADABLE));
        // Wrong pre-read slice length falls back to reading `parsed.descs`.
        let fallback = key_of_header(parsed, &mut last, Some(&geoms[..1]), &[], None, false, |_| 0).expect("fallback");
        assert_eq!(base.key, fallback.key);
        // Zero packed-IB length yields `W_UNREADABLE`.
        let p_hdr0 = super::super::header_words([1, 0, 1, 0, 0x1000, 0]).unwrap();
        assert_eq!(key_of_header(p_hdr0, &mut last, Some(&[gp]), &[], None, true, |_| 0).err(), Some(W_UNREADABLE));
    }

    #[test]
    fn compacted_blas_omm_bundle_link_store_lookup_update_invalidate_and_evict() {
        let t0 = Instant::now();
        let mut c = Cache::new(t0);
        let k1 = Key([10, 100]);
        let k2 = Key([20, 200]);
        let k3 = Key([30, 300]);
        let src_a = 0xAA00_1000u64;
        let src_b = 0xBB00_2000u64;

        // Dangling-handle guard: non-zero GPU VA without live `Arc<Omms>` must never expose on hit.
        let dangling = OmmBundleLink {
            omm_arrays: vec![0x9999_0000],
            omms: None,
            source_key: src_a,
            generation: 1,
            compacted: true,
        };
        assert!(dangling.sanitized_for_hit().is_none());

        // Store two compacted BLAS entries sharing `src_a` (generations 1 and 3) and one on `src_b`.
        assert!(c.insert_entry(k1, dummy_entry_with_omm(100, t0, src_a, 1, true), 350).is_empty());
        assert!(c.insert_entry(k2, dummy_entry_with_omm(100, t0 + Duration::from_secs(1), src_a, 3, true), 350).is_empty());
        assert!(c.insert_entry(k3, dummy_entry_with_omm(100, t0 + Duration::from_secs(2), src_b, 2, false), 350).is_empty());
        assert_eq!(c.omm_by_source.get(&src_a).map(Vec::len), Some(2));
        assert_eq!(c.omm_by_source.get(&src_b).map(Vec::len), Some(1));

        // Lookup preserves compacted OMM link metadata.
        let b1 = c.touch_entry(k1, t0 + Duration::from_secs(3)).unwrap().omm_bundle.as_ref().unwrap();
        assert_eq!((b1.source_key, b1.generation, b1.compacted), (src_a, 1, true));

        // Stale-generation invalidation drops only gen <= 2 on `src_a`, preserving k2 (gen 3) and k3.
        let dropped = c.invalidate_omm_source(src_a, Some(2));
        assert_eq!(dropped.len(), 1);
        assert_eq!(dropped[0].generation, 1);
        assert!(c.by_key.get(&k1).unwrap().omm_bundle.is_none());
        assert_eq!(c.by_key.get(&k2).unwrap().omm_bundle.as_ref().unwrap().generation, 3);
        assert_eq!(c.omm_by_source.get(&src_a).map(Vec::len), Some(1));

        // Updating k2's bundle to a new source re-indexes cleanly and removes the empty `src_a` bucket.
        let prev = c.update_omm_bundle(
            k2,
            Some(OmmBundleLink {
                omm_arrays: Vec::new(),
                omms: None,
                source_key: src_b,
                generation: 4,
                compacted: true,
            }),
        );
        assert_eq!(prev.unwrap().source_key, src_a);
        assert!(!c.omm_by_source.contains_key(&src_a));
        assert_eq!(c.omm_by_source.get(&src_b).map(Vec::len), Some(2));

        // Invalidating k3 drops both cache entry and reverse index link.
        let removed = c.invalidate_key(k3).expect("k3 removed");
        assert_eq!(removed.omm_bundle.unwrap().source_key, src_b);
        assert_eq!(c.omm_by_source.get(&src_b).map(Vec::len), Some(1));

        // Replacing k2 with an unlinked entry drops its `src_b` bucket completely.
        let replaced = c.insert_entry(k2, dummy_entry(100, t0 + Duration::from_secs(4)), 350);
        assert_eq!(replaced.len(), 1);
        assert!(c.omm_by_source.is_empty());

        // LRU eviction cleans reverse index for evicted entries.
        let k4 = Key([40, 400]);
        let k5 = Key([50, 500]);
        assert!(c.insert_entry(k4, dummy_entry_with_omm(150, t0 + Duration::from_secs(5), src_a, 5, true), 350).is_empty());
        let evicted = c.insert_entry(k5, dummy_entry(200, t0 + Duration::from_secs(6)), 350);
        // k1 (100) + k2 (100) + k4 (150) = 350; inserting k5 (200) evicts k1 and k2 (LRU), keeping k4.
        assert_eq!(evicted.len(), 2);
        assert_eq!(c.omm_by_source.get(&src_a).map(Vec::len), Some(1));
        let aged = c.age_out_with(t0 + Duration::from_secs(20), Duration::from_secs(10));
        assert_eq!(aged.len(), 2);
        assert!(c.by_key.is_empty());
        assert!(c.omm_by_source.is_empty());
    }

    #[test]
    fn targeted_lru_relieve_preserves_newer_and_unmatched_entries() {
        let t0 = Instant::now();
        let mut c = Cache::new(t0);
        let k1 = Key([1, 1]);
        let k2 = Key([2, 2]);
        let k3 = Key([3, 3]);
        let k4 = Key([4, 4]);
        c.insert_entry(k1, dummy_entry_with_omm(100, t0, 0xA, 1, true), 1000);
        c.insert_entry(k2, dummy_entry(150, t0 + Duration::from_secs(1)), 1000);
        c.insert_entry(k3, dummy_entry(200, t0 + Duration::from_secs(2)), 1000);
        c.insert_entry(k4, dummy_entry(250, t0 + Duration::from_secs(3)), 1000);
        // Touch k1 so k2 becomes the oldest LRU entry.
        c.touch_entry(k1, t0 + Duration::from_secs(4));

        // Asking for 180 bytes must evict k2 (150) and k3 (200) = 350, preserving k4 and k1.
        let gone = c.relieve_entries(180, |e| e.bytes);
        assert_eq!(gone.len(), 2);
        assert!(!c.by_key.contains_key(&k2) && !c.by_key.contains_key(&k3));
        assert!(c.by_key.contains_key(&k4) && c.by_key.contains_key(&k1));
        assert_eq!(c.bytes, 350);

        // Predicate skips non-matching entries (only k1 has an OMM bundle).
        let omm_gone = c.relieve_entries(50, |e| if e.omm_bundle.is_some() { e.bytes } else { 0 });
        assert_eq!(omm_gone.len(), 1);
        assert!(!c.by_key.contains_key(&k1));
        assert!(c.omm_by_source.is_empty());
        assert!(c.by_key.contains_key(&k4));
        assert_eq!(c.bytes, 250);

        // need_bytes == 0 drains all remaining eligible entries.
        let all = c.relieve_entries(0, |e| e.bytes);
        assert_eq!(all.len(), 1);
        assert!(c.by_key.is_empty());
        assert_eq!(c.bytes, 0);
    }
}
