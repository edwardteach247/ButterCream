//! Clean-room intra-list descriptor table reuse (`W14C-10`, `83-vividia 98f7ac6`
//! `KeptLists` concept only — intentionally NO cross-list `RecordWords`, which
//! regressed `36.2 -> 35.3` FPS).
//!
//! Caches resolved transient descriptor tables strictly within a single
//! command list's ground state `(part, list_id, live_serial, heap_key, moved,
//! buffers, textures, objects, shift_epoch, pack_t252)` so repeated transient
//! tables at different addresses with identical layout, `is_read` mask, and
//! raw 32-byte guest descriptors skip `list_entry` resolution and `TableSlab`
//! uploads.
#![deny(unsafe_code)]

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::host::Reuse;

/// Entry bits defining the layout shape of a table entry (`INDEX | CLASS`).
pub(super) const SHAPE: u32 = crate::tablefill::INDEX | (3 << crate::tablefill::CLASS_SHIFT);
/// Maximum descriptor count eligible for intra-list reuse (fits `[u64; 2]` read mask).
pub(super) const MAX_REUSE_COUNT: u32 = 128;

const LISTS_MOST: usize = 512;
const ENTRIES_MOST: usize = 8192;
const WORDS_MOST: usize = 16384;
const NONE: u32 = u32::MAX;

static LOOKED: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);

const STAT_FLUSH_EVERY: u64 = 4096;

struct TlsStats {
    looked: Cell<u64>,
    hits: Cell<u64>,
    stored: Cell<u64>,
}

impl TlsStats {
    const fn new() -> Self {
        Self {
            looked: Cell::new(0),
            hits: Cell::new(0),
            stored: Cell::new(0),
        }
    }

    #[cold]
    #[inline(never)]
    fn flush_into(&self, looked_dst: &AtomicU64, hits_dst: &AtomicU64, stored_dst: &AtomicU64) {
        let looked = self.looked.replace(0);
        if looked != 0 {
            looked_dst.fetch_add(looked, Ordering::Relaxed);
        }
        let hits = self.hits.replace(0);
        if hits != 0 {
            hits_dst.fetch_add(hits, Ordering::Relaxed);
        }
        let stored = self.stored.replace(0);
        if stored != 0 {
            stored_dst.fetch_add(stored, Ordering::Relaxed);
        }
    }

    #[inline]
    fn flush(&self) {
        self.flush_into(&LOOKED, &HITS, &STORED);
    }

    #[inline]
    fn bump(&self, slot: &Cell<u64>, looked_dst: &AtomicU64, hits_dst: &AtomicU64, stored_dst: &AtomicU64) {
        let next = slot.get() + 1;
        slot.set(next);
        if next >= STAT_FLUSH_EVERY {
            self.flush_into(looked_dst, hits_dst, stored_dst);
        }
    }
}

impl Drop for TlsStats {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static TLS_STATS: TlsStats = const { TlsStats::new() };
}

#[inline]
fn record_looked() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.looked, &LOOKED, &HITS, &STORED))
        .is_err()
    {
        LOOKED.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_hit() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.hits, &LOOKED, &HITS, &STORED))
        .is_err()
    {
        HITS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_stored() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.stored, &LOOKED, &HITS, &STORED))
        .is_err()
    {
        STORED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Flushes the calling thread's batched `table_reuse` counters into the globals.
#[cfg(test)]
pub(super) fn flush_tls_stats() {
    let _ = TLS_STATS.try_with(TlsStats::flush);
}

#[inline]
pub(super) fn parse_flag_on(value: Option<&str>) -> bool {
    value.map(str::trim).is_none_or(|v| {
        !matches!(v.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Default ON (`LARP_INTRA_LIST_TABLE_REUSE=0` disables for A/B testing).
#[inline(always)]
pub(super) fn enabled() -> bool {
    static STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        let on = *ON.get_or_init(|| {
            let val = std::env::var("LARP_INTRA_LIST_TABLE_REUSE").ok();
            let on = parse_flag_on(val.as_deref());
            tracing::info!(
                on,
                "draw: intra-list transient table reuse (LARP_INTRA_LIST_TABLE_REUSE)"
            );
            on
        });
        STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
        on
    }
    init()
}

/// Ground state under which cached tables are valid. Any change clears the cache.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Ground {
    pub(super) part: u64,
    pub(super) list_id: u64,
    pub(super) live_serial: u64,
    pub(super) heap_key: usize,
    pub(super) moved: [u64; 3],
    pub(super) buffers: u64,
    pub(super) textures: u64,
    pub(super) objects: u64,
    pub(super) shift_epoch: u64,
    pub(super) pack_t252: bool,
}

#[derive(Clone, Copy)]
pub(super) struct Kept {
    pub(super) layout: u64,
    pub(super) layout_hdr: u64,
    pub(super) count: u32,
    pub(super) word_len: u32,
    next: u32,
    words_at: u32,
    at_at: u32,
    entries_at: u32,
    entries_len: u32,
    reads_lo: u64,
    reads_hi: u64,
    pub(super) chunk: usize,
    pub(super) offset: u64,
    pub(super) ring_quad_abs: u64,
    pub(super) lasts_mask: u8,
    pub(super) stage_domains: u8,
    pub(super) has_dynamic_slots: bool,
    pub(super) has_fed_heap_ref: bool,
}

pub(super) struct KeptInsert<'a> {
    pub(super) key: u64,
    pub(super) layout: u64,
    pub(super) layout_hdr: u64,
    pub(super) count: u32,
    pub(super) reads_mask: [u64; 2],
    pub(super) entries: &'a [u32],
    pub(super) words: &'a [u32],
    pub(super) at_slots: &'a [u16],
    pub(super) chunk: usize,
    pub(super) offset: u64,
    pub(super) ring_quad_abs: u64,
    pub(super) lasts_mask: u8,
    pub(super) stage_domains: u8,
    pub(super) has_dynamic_slots: bool,
    pub(super) has_fed_heap_ref: bool,
}

/// Intra-list cache of resolved transient descriptor tables keyed by
/// `(layout, count, entries.len(), reads_mask, entry shapes, raw 32B records)`.
#[derive(Default)]
pub(super) struct KeptLists {
    ground: Ground,
    heads: crate::host::FastMap<u64, u32>,
    lists: Vec<Kept>,
    words: Vec<u32>,
    at: Vec<u16>,
    entries: Vec<u32>,
    records: Vec<[u64; 4]>,
    looked: Vec<[u64; 4]>,
}

impl KeptLists {
    #[inline]
    pub(super) fn set_ground(&mut self, ground: Ground) {
        if self.ground != ground {
            self.ground = ground;
            self.forget();
        }
    }

    fn forget(&mut self) {
        self.heads.reuse();
        self.lists.reuse();
        self.words.reuse();
        self.at.reuse();
        self.entries.reuse();
        self.records.reuse();
        self.looked.reuse();
    }

    pub(super) fn clear(&mut self) {
        self.ground = Ground::default();
        self.forget();
    }

    pub(super) fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.heads.capacity() * std::mem::size_of::<(u64, u32)>()
            + self.lists.capacity() * std::mem::size_of::<Kept>()
            + self.words.capacity() * std::mem::size_of::<u32>()
            + self.at.capacity() * std::mem::size_of::<u16>()
            + self.entries.capacity() * std::mem::size_of::<u32>()
            + self.records.capacity() * std::mem::size_of::<[u64; 4]>()
            + self.looked.capacity() * std::mem::size_of::<[u64; 4]>()
    }

    /// Reads the raw 32-byte guest descriptors for `entries` via `read_record`
    /// and hashes `(layout, count, entries, reads_mask, raw records)`.
    pub(super) fn prepare(
        &mut self,
        entries: &[u32],
        layout: u64,
        count: u32,
        reads_mask: [u64; 2],
        mut read_record: impl FnMut(u32) -> [u64; 4],
    ) -> u64 {
        record_looked();
        self.looked.clear();
        self.looked.reserve(entries.len());
        let mut h = Hasher::new(layout, count, entries.len(), reads_mask);
        for &e in entries {
            let k = e & crate::tablefill::INDEX;
            let rec = read_record(k);
            h.entry(e & SHAPE, &rec);
            self.looked.push(rec);
        }
        h.finish()
    }

    /// Looks up a previously built transient table matching the last `prepare`
    /// call. `ring_quad_now` is `slot_table_ring_current_quad()` (checked when
    /// `kept.ring_quad_abs != 0` so rotated ReBAR ring slabs never alias).
    pub(super) fn find(
        &self,
        key: u64,
        layout: u64,
        count: u32,
        reads_mask: [u64; 2],
        entries: &[u32],
        ring_quad_now: u64,
    ) -> Option<&Kept> {
        let mut at = *self.heads.get(&key)?;
        while at != NONE {
            let kept = &self.lists[at as usize];
            if kept.layout == layout
                && kept.count == count
                && kept.entries_len as usize == entries.len()
                && kept.reads_lo == reads_mask[0]
                && kept.reads_hi == reads_mask[1]
                && (kept.ring_quad_abs == 0 || ring_quad_now == kept.ring_quad_abs - 1)
            {
                let from = kept.entries_at as usize;
                let kept_entries = &self.entries[from..from + entries.len()];
                let shape_ok = kept_entries
                    .iter()
                    .zip(entries)
                    .all(|(a, b)| (a ^ b) & SHAPE == 0);
                if shape_ok && self.records[from..from + entries.len()] == self.looked[..] {
                    record_hit();
                    return Some(kept);
                }
            }
            at = kept.next;
        }
        None
    }

    #[inline]
    pub(super) fn slices<'a>(
        &'a self,
        kept: &Kept,
    ) -> (&'a [u32], &'a [u16], &'a [u32], &'a [[u64; 4]]) {
        let wf = kept.words_at as usize;
        let wl = kept.word_len as usize;
        let af = kept.at_at as usize;
        let ef = kept.entries_at as usize;
        let el = kept.entries_len as usize;
        (
            &self.words[wf..wf + wl],
            &self.at[af..af + wl],
            &self.entries[ef..ef + el],
            &self.records[ef..ef + el],
        )
    }

    /// Inserts a clean, non-owed, non-bytes, non-packed, non-list-owned
    /// transient table into the intra-list cache.
    pub(super) fn insert(&mut self, ins: KeptInsert<'_>) -> bool {
        let n = ins.entries.len();
        let wl = ins.words.len();
        if ins.count > MAX_REUSE_COUNT
            || ins.chunk == 0
            || self.looked.len() != n
            || ins.at_slots.len() < wl
            || self.lists.len() >= LISTS_MOST
            || self.entries.len() + n > ENTRIES_MOST
            || self.words.len() + wl > WORDS_MOST
            || self.at.len() + wl > WORDS_MOST
        {
            return false;
        }
        let idx = self.lists.len() as u32;
        let next = self.heads.insert(ins.key, idx).unwrap_or(NONE);
        self.lists.push(Kept {
            layout: ins.layout,
            layout_hdr: ins.layout_hdr,
            count: ins.count,
            word_len: wl as u32,
            next,
            words_at: self.words.len() as u32,
            at_at: self.at.len() as u32,
            entries_at: self.entries.len() as u32,
            entries_len: n as u32,
            reads_lo: ins.reads_mask[0],
            reads_hi: ins.reads_mask[1],
            chunk: ins.chunk,
            offset: ins.offset,
            ring_quad_abs: ins.ring_quad_abs,
            lasts_mask: ins.lasts_mask,
            stage_domains: ins.stage_domains,
            has_dynamic_slots: ins.has_dynamic_slots,
            has_fed_heap_ref: ins.has_fed_heap_ref,
        });
        self.words.extend_from_slice(ins.words);
        self.at.extend_from_slice(&ins.at_slots[..wl]);
        self.entries.extend_from_slice(ins.entries);
        self.records.extend_from_slice(&self.looked);
        record_stored();
        true
    }
}

struct Hasher(u64);

impl Hasher {
    #[inline]
    fn new(layout: u64, count: u32, n: usize, reads_mask: [u64; 2]) -> Self {
        let mut h = Self(0x6C69_7374_9E37_79B9);
        h.word(layout);
        h.word(u64::from(count) << 32 | n as u64);
        h.word(reads_mask[0]);
        h.word(reads_mask[1]);
        h
    }

    #[inline]
    fn entry(&mut self, shape: u32, rec: &[u64; 4]) {
        self.word(u64::from(shape));
        for &w in rec {
            self.word(w);
        }
    }

    #[inline]
    fn word(&mut self, x: u64) {
        let v = (self.0 ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = v ^ (v >> 31);
    }

    #[inline]
    fn finish(self) -> u64 {
        let v = (self.0 ^ (self.0 >> 33)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        v ^ (v >> 29)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_parsing_defaults_on_and_honors_disable() {
        assert!(parse_flag_on(None));
        assert!(parse_flag_on(Some("1")));
        assert!(parse_flag_on(Some("true")));
        assert!(!parse_flag_on(Some("0")));
        assert!(!parse_flag_on(Some("off")));
        assert!(!parse_flag_on(Some("FALSE")));
        assert!(!parse_flag_on(Some("no")));
    }

    #[test]
    fn kept_lists_hit_miss_reads_mask_ring_quad_and_ground_invalidation() {
        let mut cache = KeptLists::default();
        let g = Ground {
            part: 1,
            list_id: 10,
            live_serial: 2,
            heap_key: 3,
            moved: [4, 0, 0],
            buffers: 5,
            textures: 6,
            objects: 7,
            shift_epoch: 8,
            pack_t252: true,
        };
        cache.set_ground(g);
        let raw = [[10u64, 20, 30, 40], [50, 60, 70, 80]];
        let entries = [0u32, 1u32 | (1 << crate::tablefill::CLASS_SHIFT)];
        let reads = [0b11u64, 0u64];

        let key = cache.prepare(&entries, 0xABCD, 2, reads, |k| raw[k as usize]);
        assert!(cache.find(key, 0xABCD, 2, reads, &entries, 2).is_none());
        assert!(cache.insert(KeptInsert {
            key,
            layout: 0xABCD,
            layout_hdr: 0x99,
            count: 2,
            reads_mask: reads,
            entries: &entries,
            words: &[11, 22],
            at_slots: &[1, 2],
            chunk: 7,
            offset: 64,
            ring_quad_abs: 3,
            lasts_mask: 1,
            stage_domains: 2,
            has_dynamic_slots: true,
            has_fed_heap_ref: false,
        }));

        // Exact match with matching ReBAR ring quadrant hits.
        let hit = cache.find(key, 0xABCD, 2, reads, &entries, 2).expect("cache hit");
        assert_eq!((hit.chunk, hit.offset, hit.word_len), (7, 64, 2));
        let (w, a, e, r) = cache.slices(hit);
        assert_eq!((w, a, e, r), (&[11, 22][..], &[1, 2][..], &entries[..], &raw[..]));

        // Rotated ReBAR ring quadrant refuses stale slab pointer.
        assert!(cache.find(key, 0xABCD, 2, reads, &entries, 3).is_none());

        // Different reads mask misses.
        let key_diff_reads = cache.prepare(&entries, 0xABCD, 2, [0b01, 0], |k| raw[k as usize]);
        assert!(cache.find(key_diff_reads, 0xABCD, 2, [0b01, 0], &entries, 2).is_none());

        // Ground change (new list_id or moved epoch) invalidates immediately.
        cache.set_ground(Ground { list_id: 11, ..g });
        let key2 = cache.prepare(&entries, 0xABCD, 2, reads, |k| raw[k as usize]);
        assert!(cache.find(key2, 0xABCD, 2, reads, &entries, 2).is_none());
    }

    #[test]
    fn tls_stats_batch_flush_at_threshold_explicit_flush_and_thread_drop() {
        let looked = AtomicU64::new(0);
        let hits = AtomicU64::new(0);
        let stored = AtomicU64::new(0);
        let local = TlsStats::new();

        for _ in 0..(STAT_FLUSH_EVERY - 1) {
            local.bump(&local.looked, &looked, &hits, &stored);
        }
        local.bump(&local.hits, &looked, &hits, &stored);
        local.bump(&local.stored, &looked, &hits, &stored);
        assert_eq!(
            (looked.load(Ordering::Relaxed), hits.load(Ordering::Relaxed), stored.load(Ordering::Relaxed)),
            (0, 0, 0)
        );

        // Hitting STAT_FLUSH_EVERY on one counter flushes all three atomically per counter.
        local.bump(&local.looked, &looked, &hits, &stored);
        assert_eq!(
            (looked.load(Ordering::Relaxed), hits.load(Ordering::Relaxed), stored.load(Ordering::Relaxed)),
            (STAT_FLUSH_EVERY, 1, 1)
        );

        // Remaining buffered increments flush cleanly via explicit flush_into.
        local.bump(&local.looked, &looked, &hits, &stored);
        local.bump(&local.hits, &looked, &hits, &stored);
        local.bump(&local.hits, &looked, &hits, &stored);
        local.bump(&local.stored, &looked, &hits, &stored);
        local.flush_into(&looked, &hits, &stored);
        assert_eq!(
            (looked.load(Ordering::Relaxed), hits.load(Ordering::Relaxed), stored.load(Ordering::Relaxed)),
            (STAT_FLUSH_EVERY + 1, 3, 2)
        );

        // Real TLS path flushes deterministically via flush_tls_stats().
        flush_tls_stats();
        let l0 = LOOKED.load(Ordering::Relaxed);
        let h0 = HITS.load(Ordering::Relaxed);
        let s0 = STORED.load(Ordering::Relaxed);
        for _ in 0..4 {
            record_looked();
        }
        record_hit();
        record_hit();
        record_stored();
        flush_tls_stats();
        assert!(LOOKED.load(Ordering::Relaxed) >= l0 + 4);
        assert!(HITS.load(Ordering::Relaxed) >= h0 + 2);
        assert!(STORED.load(Ordering::Relaxed) >= s0 + 1);

        // Real TLS Drop flushes buffered counts on thread exit.
        let l1 = LOOKED.load(Ordering::Relaxed);
        let h1 = HITS.load(Ordering::Relaxed);
        let s1 = STORED.load(Ordering::Relaxed);
        std::thread::spawn(|| {
            for _ in 0..7 {
                record_looked();
            }
            for _ in 0..5 {
                record_hit();
            }
            for _ in 0..3 {
                record_stored();
            }
        })
        .join()
        .expect("tls stats worker thread");
        assert!(LOOKED.load(Ordering::Relaxed) >= l1 + 7);
        assert!(HITS.load(Ordering::Relaxed) >= h1 + 5);
        assert!(STORED.load(Ordering::Relaxed) >= s1 + 3);
    }
}
