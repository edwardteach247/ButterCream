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

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use super::{Lease, PostBuild, Range, Span};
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

fn default_cache_mb(adapter_vram: u64) -> u64 {
    // Tier by dedicated VRAM so 12 GB cards stay tight while 16/24/32 GB GPUs
    // (RTX 4080/4090/5090) retain the Vice City BLAS working set across districts.
    if adapter_vram > 0 && adapter_vram <= (13 << 30) {
        48
    } else if adapter_vram == 0 || adapter_vram <= (18 << 30) {
        256
    } else if adapter_vram <= (26 << 30) {
        512
    } else {
        1024
    }
}

fn default_cache_secs(adapter_vram: u64) -> u64 {
    if adapter_vram > (18 << 30) { 180 } else { 60 }
}

fn bound() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("LARP_RT_STRUCT_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or_else(|| {
                let vram = crate::host::host().map_or(0, |h| h.adapter_memory());
                default_cache_mb(vram)
            })
    }) << 20
}

fn age() -> std::time::Duration {
    static SECS: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_secs(*SECS.get_or_init(|| {
        std::env::var("LARP_RT_STRUCT_CACHE_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or_else(|| {
                let vram = crate::host::host().map_or(0, |h| h.adapter_memory());
                default_cache_secs(vram)
            })
    }))
}

// ---- sampled 128-bit content key ----

struct Hasher([u64; 2]);

impl Hasher {
    const K: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xC2B2_AE3D_27D4_EB4F];

    fn new(seed: u64) -> Hasher {
        Hasher([seed ^ 0x243F_6A88_85A3_08D3, seed.rotate_left(32) ^ 0x1319_8A2E_0370_7344])
    }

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

fn content(h: &mut Hasher, at: u64, len: u64, full: bool) -> Result<(), usize> {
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
            match crate::pieces::read_unwritten_into(at, from, slice) {
                crate::pieces::UnwrittenRead::Ok => {}
                crate::pieces::UnwrittenRead::Owned => return Err(W_OWNED),
                crate::pieces::UnwrittenRead::Unreadable => return Err(W_UNREADABLE),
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

/// Clean-room extension (`W8C-4` #19): also cache static immutable `built()`
/// BLASes (`!top && !ALLOW_UPDATE && posts.is_empty()`), defaulting ON whenever
/// `LARP_RT_STRUCT_CACHE` is `LIVE` (`LARP_RT_BUILT_CACHE=0` disables).
#[inline]
pub(super) fn built_cache_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() == LIVE
            && !std::env::var("LARP_RT_BUILT_CACHE").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            })
    })
}

pub(super) fn key(d: u64) -> Option<Keyed> {
    match key_of(d) {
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

pub(super) fn key_from_header(hdr_words: [u32; 6]) -> Option<Keyed> {
    let h = super::header_words(hdr_words).ok()?;
    match key_of_header(h) {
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

fn key_of(d: u64) -> Result<Keyed, usize> {
    let h = super::header(d + 8).map_err(|_| W_UNREADABLE)?;
    key_of_header(h)
}

fn key_of_header(h: super::Header) -> Result<Keyed, usize> {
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
    let n = super::committed_array_cap(h.descs, h.count, 56) as u64;
    if n < u64::from(h.count) {
        return Err(W_UNREADABLE);
    }
    for i in 0..n {
        let g = h.descs + i * 56;
        let mut raw = super::read::<[u64; 7]>(g).ok_or(W_UNREADABLE)?;
        let desc = super::describe(g, 0).map_err(|_| W_UNREADABLE)?;
        raw[1] = u64::from(raw[1] != 0);
        raw[4] = 0;
        raw[5] = 0;
        for w in raw {
            k.word(w);
        }
        places.word(desc.ib);
        places.word(desc.vb);
        if desc.transform != 0 {
            let t = super::read::<[u64; 6]>(desc.transform).ok_or(W_UNREADABLE)?;
            for w in t {
                k.word(w);
            }
        }
        if desc.vertices > 0 {
            let len = u64::from(desc.vertices - 1) * desc.stride + super::vertex_bytes(desc.vertex_format);
            let (at, len) = if desc.vertex_format == 16 {
                (desc.vb.checked_sub(super::HEADER).ok_or(W_UNREADABLE)?, len + super::HEADER)
            } else {
                (desc.vb, len)
            };
            readable(at, len)?;
            content(&mut k, at, len, false)?;
            if full {
                content(&mut f, at, len, true)?;
            }
        }
        let indices = match desc.index_format {
            0 => 0,
            57 => u64::from(desc.indices) * 2,
            42 => u64::from(desc.indices) * 4,
            _ => crate::bvh::packed_indices(desc.ib),
        };
        if desc.index_format != 0 {
            if indices == 0 {
                return Err(W_UNREADABLE);
            }
            readable(desc.ib, indices)?;
            content(&mut k, desc.ib, indices, false)?;
            if full {
                content(&mut f, desc.ib, indices, true)?;
            }
        }
    }
    Ok(Keyed { key: k.finish(), places: places.finish().0[0], full: full.then(|| f.finish()) })
}

// ---- the cache ----

struct Entry {
    bytes: u64,
    used: std::time::Instant,
    /// Monotonic touch sequence number mirrored in `Cache::lru` for O(log N) exact LRU eviction.
    seq: u64,
    places: u64,
    full: Option<Key>,
    kept: Option<Kept>,
}

/// Clean-room backing storage for a cached immutable BLAS: either a slab lease
/// (`rehydrated()`) or a placed block resource + optional sparse span (`built()`).
#[derive(Clone)]
pub(super) enum Backing {
    Lease(Arc<Lease>),
    Placed {
        resource: ID3D12Resource,
        gpu: u64,
        size: u64,
        span: Option<Arc<Span>>,
    },
}

impl Backing {
    fn bytes(&self) -> u64 {
        match self {
            Backing::Lease(l) => l.len,
            Backing::Placed { size, .. } => *size,
        }
    }
}

struct Kept {
    backing: Backing,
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
    next_seq: u64,
    bytes: u64,
    last_sweep: std::time::Instant,
}

impl Cache {
    fn new(now: std::time::Instant) -> Self {
        Self {
            by_key: FastMap::default(),
            lru: BTreeMap::new(),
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

    fn insert_entry(&mut self, key: Key, mut entry: Entry, max_bytes: u64) -> Vec<Entry> {
        let mut gone = Vec::new();
        let seq = self.alloc_seq();
        entry.seq = seq;
        let bytes = entry.bytes;
        if let Some(old) = self.by_key.insert(key, entry) {
            self.lru.remove(&old.seq);
            self.bytes = self.bytes.saturating_sub(old.bytes);
            gone.push(old);
        }
        self.lru.insert(seq, key);
        self.bytes = self.bytes.saturating_add(bytes);
        while self.bytes > max_bytes {
            let Some((_, oldest)) = self.lru.pop_first() else { break };
            if let Some(e) = self.by_key.remove(&oldest) {
                self.bytes = self.bytes.saturating_sub(e.bytes);
                add(K_EVICTED, 1);
                gone.push(e);
            }
        }
        gone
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
                add(K_AGED, 1);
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
    pub(super) backing: Backing,
    pub(super) range: Option<Arc<Range>>,
    pub(super) compacted: Option<(Arc<PostBuild>, u32)>,
    pub(super) compactable: bool,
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
            Some(k) if k.sent.load(Ordering::Acquire) => Some(Hit {
                backing: k.backing.clone(),
                range: k.range.clone(),
                compacted: k.compacted.clone(),
                compactable: k.compactable,
            }),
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
    let kept = if mode() == LIVE {
        let m = super::map_read();
        let Some(s) = m.as_ref().and_then(|m| m.get(&dest)).filter(|s| !s.top && !s.updatable) else {
            return false;
        };
        let backing = if let Some(lease) = s.lease.clone() {
            lease.cached.store(true, Ordering::Relaxed);
            Backing::Lease(lease)
        } else {
            Backing::Placed {
                resource: s.resource.clone(),
                gpu: s.gpu,
                size: s.size,
                span: s.span.clone(),
            }
        };
        Some(Kept {
            backing,
            range: s.range.as_ref().map(super::RangeOwner::arc),
            compacted: s.compacted.clone(),
            compactable: s.compactable,
            sent,
        })
    } else {
        None
    };
    let has_kept = kept.is_some();
    let bytes = kept.as_ref().map_or(result_bytes, |k| k.backing.bytes() + k.range.as_ref().map_or(0, |r| r.len));
    let gone = with(|c| {
        add(K_KEPT, 1);
        c.insert_entry(
            keyed.key,
            Entry { bytes, used: now, seq: 0, places: keyed.places, full: keyed.full, kept },
            bound(),
        )
    });
    drop(gone);
    has_kept
}

fn age_out(c: &mut Cache, now: std::time::Instant) -> Vec<Entry> {
    c.age_out_with(now, age())
}

/// Drops all cached BLAS entries on slab/pool OOM so the caller can retry.
pub(super) fn relieve() -> bool {
    if mode() != LIVE {
        return false;
    }
    let gone: Vec<Entry> = {
        let Ok(mut c) = CACHE.try_lock() else { return false };
        let Some(c) = c.as_mut() else { return false };
        c.bytes = 0;
        c.lru.clear();
        c.by_key.drain().map(|(_, e)| e).collect()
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
static K: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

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
        "LARP_RT_STRUCT_CACHE={} per frame: keyed {:.2}, hits {:.2} ({:.2} MB, moved {:.2}, reused {:.2}, unsent {:.2}), \
         misses {:.2}, evicted {:.2}, aged {:.2}, relieved {:.2}; kept {} ({:.1} MB / {} MB); mismatch {}",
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
        f(K_MISSES),
        f(K_EVICTED),
        f(K_AGED),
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

    use super::{Cache, Entry, Key, default_cache_mb, default_cache_secs};

    fn dummy_entry(bytes: u64, used: Instant) -> Entry {
        Entry { bytes, used, seq: 0, places: 0, full: None, kept: None }
    }

    #[test]
    fn rt_struct_cache_default_scales_across_vram_tiers() {
        assert_eq!(default_cache_mb(8 << 30), 48);
        assert_eq!(default_cache_mb(12 << 30), 48);
        assert_eq!(default_cache_mb(13 << 30), 48);
        assert_eq!(default_cache_mb(16 << 30), 256);
        assert_eq!(default_cache_mb(24 << 30), 512);
        assert_eq!(default_cache_mb(32 << 30), 1024);
        assert_eq!(default_cache_mb(0), 256);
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
}
