//! Clean-room intra-list descriptor table reuse (`W14C-10`, `83-vividia 98f7ac6`
//! `KeptLists` concept only — intentionally NO cross-list `RecordWords`, which
//! regressed `36.2 -> 35.3` FPS).
//!
//! Caches resolved transient descriptor tables strictly within a single
//! command list's hard ground state `(part, list_id, live_serial, heap_key,
//! pack_t252)` while preserving independent entries across soft epoch deltas
//! `(moved, buffers, textures, objects, shift_epoch)` and validating dependent
//! entries per-`Kept` on lookup via `(stage_domains, lasts_mask,
//! has_dynamic_slots)`. Repeated transient tables at different addresses with
//! identical layout, `is_read` mask, and raw 32-byte guest descriptors skip
//! `list_entry` resolution and `TableSlab` uploads.
#![deny(unsafe_code)]

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::host::Reuse;
use super::RawRecord;

/// 32-byte-aligned block of 8 `u32` words (`words` / `entries` slab storage) so
/// every cached table starts on a 32-byte boundary for aligned AVX2 loads without
/// introducing `unsafe` in this module.
#[repr(C, align(32))]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct WordsBlock(pub(super) [u32; 8]);

/// 32-byte-aligned block of 16 `u16` slot indices (`at` slab storage) so every
/// cached table starts on a 32-byte boundary for aligned AVX2 loads without
/// introducing `unsafe` in this module.
#[repr(C, align(32))]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct AtBlock(pub(super) [u16; 16]);

const _: () = {
    assert!(std::mem::size_of::<WordsBlock>() == 32);
    assert!(std::mem::align_of::<WordsBlock>() == 32);
    assert!(!std::mem::needs_drop::<WordsBlock>());
    assert!(std::mem::size_of::<AtBlock>() == 32);
    assert!(std::mem::align_of::<AtBlock>() == 32);
    assert!(!std::mem::needs_drop::<AtBlock>());
};

/// Entry bits defining the layout shape of a table entry (`INDEX | CLASS`).
pub(super) const SHAPE: u32 = crate::tablefill::INDEX | (3 << crate::tablefill::CLASS_SHIFT);
/// Maximum descriptor count eligible for intra-list reuse (fits `[u64; 2]` read mask).
pub(super) const MAX_REUSE_COUNT: u32 = 128;

const LISTS_MOST: usize = 512;
const ENTRIES_MOST: usize = 8192;
const WORDS_MOST: usize = 16384;
// Block caps include worst-case per-table 32-byte tail padding so every insert
// set allowed by the original unpadded caps still fits (+14/+15/+14 KiB max).
const WORDS_BLOCKS_MOST: usize = (WORDS_MOST + LISTS_MOST * 7).div_ceil(8);
const AT_BLOCKS_MOST: usize = (WORDS_MOST + LISTS_MOST * 15).div_ceil(16);
const ENTRIES_BLOCKS_MOST: usize = (ENTRIES_MOST + LISTS_MOST * 7).div_ceil(8);
const NONE: u32 = u32::MAX;

static LOOKED: AtomicU64 = AtomicU64::new(0);
static HITS: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);
static ALIGNED_RECORD_COPIES: AtomicU64 = AtomicU64::new(0);
static UNALIGNED_RECORD_COPIES: AtomicU64 = AtomicU64::new(0);
static SKIPS_UNREAD: AtomicU64 = AtomicU64::new(0);
static SOFT_PRESERVED: AtomicU64 = AtomicU64::new(0);
static SOFT_REJECTED: AtomicU64 = AtomicU64::new(0);
static LAST_STATS_LOG_MS: AtomicU64 = AtomicU64::new(0);

const STAT_FLUSH_EVERY: u64 = 4096;
const STATS_LOG_EVERY_MS: u64 = 5_000;

struct TlsStats {
    looked: Cell<u64>,
    hits: Cell<u64>,
    stored: Cell<u64>,
    aligned_record_copies: Cell<u64>,
    unaligned_record_copies: Cell<u64>,
    skips_unread: Cell<u64>,
    soft_preserved: Cell<u64>,
    soft_rejected: Cell<u64>,
}

impl TlsStats {
    const fn new() -> Self {
        Self {
            looked: Cell::new(0),
            hits: Cell::new(0),
            stored: Cell::new(0),
            aligned_record_copies: Cell::new(0),
            unaligned_record_copies: Cell::new(0),
            skips_unread: Cell::new(0),
            soft_preserved: Cell::new(0),
            soft_rejected: Cell::new(0),
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn flush_into(
        &self,
        looked_dst: &AtomicU64,
        hits_dst: &AtomicU64,
        stored_dst: &AtomicU64,
        aligned_dst: &AtomicU64,
        unaligned_dst: &AtomicU64,
        skips_unread_dst: &AtomicU64,
        soft_preserved_dst: &AtomicU64,
        soft_rejected_dst: &AtomicU64,
    ) -> bool {
        let mut flushed_logged = false;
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
        let aligned = self.aligned_record_copies.replace(0);
        if aligned != 0 {
            aligned_dst.fetch_add(aligned, Ordering::Relaxed);
            flushed_logged = true;
        }
        let unaligned = self.unaligned_record_copies.replace(0);
        if unaligned != 0 {
            unaligned_dst.fetch_add(unaligned, Ordering::Relaxed);
            flushed_logged = true;
        }
        let skips_unread = self.skips_unread.replace(0);
        if skips_unread != 0 {
            skips_unread_dst.fetch_add(skips_unread, Ordering::Relaxed);
            flushed_logged = true;
        }
        let soft_preserved = self.soft_preserved.replace(0);
        if soft_preserved != 0 {
            soft_preserved_dst.fetch_add(soft_preserved, Ordering::Relaxed);
            flushed_logged = true;
        }
        let soft_rejected = self.soft_rejected.replace(0);
        if soft_rejected != 0 {
            soft_rejected_dst.fetch_add(soft_rejected, Ordering::Relaxed);
            flushed_logged = true;
        }
        flushed_logged
    }

    #[inline]
    fn flush(&self) {
        let flushed_logged = self.flush_into(
            &LOOKED,
            &HITS,
            &STORED,
            &ALIGNED_RECORD_COPIES,
            &UNALIGNED_RECORD_COPIES,
            &SKIPS_UNREAD,
            &SOFT_PRESERVED,
            &SOFT_REJECTED,
        );
        if flushed_logged {
            maybe_log_stats_cold();
        }
    }

    #[inline]
    fn bump(&self, slot: &Cell<u64>, flush_global: bool) {
        let next = slot.get() + 1;
        slot.set(next);
        if next >= STAT_FLUSH_EVERY && flush_global {
            self.flush();
        }
    }
}

#[cold]
#[inline(never)]
fn maybe_log_stats_cold() {
    let now = crate::host::now_ms();
    let last = LAST_STATS_LOG_MS.load(Ordering::Relaxed);
    if (last == 0 || now.saturating_sub(last) >= STATS_LOG_EVERY_MS)
        && LAST_STATS_LOG_MS
            .compare_exchange(last, now.max(1), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    {
        tracing::info!(
            looked = LOOKED.load(Ordering::Relaxed),
            hits = HITS.load(Ordering::Relaxed),
            stored = STORED.load(Ordering::Relaxed),
            aligned_record_copies = ALIGNED_RECORD_COPIES.load(Ordering::Relaxed),
            unaligned_record_copies = UNALIGNED_RECORD_COPIES.load(Ordering::Relaxed),
            reuse_skips_unread = SKIPS_UNREAD.load(Ordering::Relaxed),
            reuse_soft_preserved = SOFT_PRESERVED.load(Ordering::Relaxed),
            reuse_soft_rejected = SOFT_REJECTED.load(Ordering::Relaxed),
            "draw: table_reuse aligned copy stats"
        );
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
        .try_with(|s| s.bump(&s.looked, true))
        .is_err()
    {
        LOOKED.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_hit() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.hits, true))
        .is_err()
    {
        HITS.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_stored() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.stored, true))
        .is_err()
    {
        STORED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Records whether a `table_reuse` hit copy had all 32-byte-aligned backing
/// slice pointers (`aligned_record_copies` vs `unaligned_record_copies`).
#[inline]
pub(super) fn record_copy_alignment(aligned: bool) {
    let res = TLS_STATS.try_with(|s| {
        if aligned {
            s.bump(&s.aligned_record_copies, true);
        } else {
            s.bump(&s.unaligned_record_copies, true);
        }
    });
    if res.is_err() {
        if aligned {
            ALIGNED_RECORD_COPIES.fetch_add(1, Ordering::Relaxed);
        } else {
            UNALIGNED_RECORD_COPIES.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records a guaranteed-unstorable skip (`unbuilt && any_unread`) that avoided
/// 32B descriptor hashing and `KeptLists::find`.
#[inline]
pub(super) fn record_skip_unread() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.skips_unread, true))
        .is_err()
    {
        SKIPS_UNREAD.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_soft_preserved() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.soft_preserved, true))
        .is_err()
    {
        SOFT_PRESERVED.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
fn record_soft_rejected() {
    if TLS_STATS
        .try_with(|s| s.bump(&s.soft_rejected, true))
        .is_err()
    {
        SOFT_REJECTED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Flushes the calling thread's batched `table_reuse` counters into the globals.
#[cfg(test)]
pub(super) fn flush_tls_stats() {
    let _ = TLS_STATS.try_with(TlsStats::flush);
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
            let on = true;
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

/// Ground state under which cached tables are evaluated.
///
/// Hard keys (`part`, `list_id`, `live_serial`, `heap_key`, `pack_t252`) clear
/// the entire cache on change. Soft epochs (`moved`, `buffers`, `textures`,
/// `objects`, `shift_epoch`) preserve independent entries and are validated
/// per-`Kept` against `(stage_domains, lasts_mask, has_dynamic_slots)`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Ground {
    // Hard keys: any change clears the cache.
    pub(super) part: u64,
    pub(super) list_id: u64,
    pub(super) live_serial: u64,
    pub(super) heap_key: usize,
    pub(super) pack_t252: bool,
    // Soft epochs: validated per-`Kept` on lookup.
    pub(super) moved: [u64; 3],
    pub(super) buffers: u64,
    pub(super) textures: u64,
    pub(super) objects: u64,
    pub(super) shift_epoch: u64,
}

impl Ground {
    #[inline]
    pub(super) fn hard_eq(&self, other: &Self) -> bool {
        self.part == other.part
            && self.list_id == other.list_id
            && self.live_serial == other.live_serial
            && self.heap_key == other.heap_key
            && self.pack_t252 == other.pack_t252
    }
}

#[derive(Clone, Copy)]
pub(super) struct Kept {
    pub(super) layout: u64,
    pub(super) layout_hdr: u64,
    pub(super) count: u32,
    pub(super) word_len: u32,
    next: u32,
    words_block: u32,
    at_block: u32,
    entries_block: u32,
    records_at: u32,
    entries_len: u32,
    reads_lo: u64,
    reads_hi: u64,
    pub(super) chunk: usize,
    pub(super) offset: u64,
    pub(super) ring_quad_abs: u64,
    moved: [u64; 3],
    buffers: u64,
    textures: u64,
    objects: u64,
    shift_epoch: u64,
    pub(super) lasts_mask: u8,
    pub(super) stage_domains: u8,
    pub(super) has_dynamic_slots: bool,
    pub(super) has_fed_heap_ref: bool,
}

#[inline]
fn kept_fresh_for_ground(kept: &Kept, ground: &Ground) -> bool {
    let d = kept.stage_domains;
    if d != 0
        && (((d & crate::descriptor::stage::DOMAIN_TABLE) != 0 && kept.moved[0] != ground.moved[0])
            || ((d & crate::descriptor::stage::DOMAIN_PLACED) != 0
                && kept.moved[1] != ground.moved[1])
            || ((d & crate::descriptor::stage::DOMAIN_SHARED_FRAMED) != 0
                && kept.moved[2] != ground.moved[2]))
    {
        return false;
    }
    let lm = kept.lasts_mask;
    if (lm & super::LASTS_MASK_COUNTS) != 0
        && (kept.buffers != ground.buffers || kept.textures != ground.textures)
    {
        return false;
    }
    if (lm & super::LASTS_MASK_OPENING) != 0 && kept.objects != ground.objects {
        return false;
    }
    if ground.pack_t252 && kept.has_dynamic_slots && kept.shift_epoch != ground.shift_epoch {
        return false;
    }
    true
}

#[inline]
fn kept_soft_differs(kept: &Kept, ground: &Ground) -> bool {
    kept.moved != ground.moved
        || kept.buffers != ground.buffers
        || kept.textures != ground.textures
        || kept.objects != ground.objects
        || (ground.pack_t252 && kept.shift_epoch != ground.shift_epoch)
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
/// Every slice backing (`words`, `at`, `entries`, `records`, `looked`) is
/// 32-byte aligned and per-table slice starts begin on fresh 32-byte blocks.
#[derive(Default)]
pub(super) struct KeptLists {
    ground: Ground,
    heads: crate::host::FastMap<u64, u32>,
    lists: Vec<Kept>,
    words: Vec<WordsBlock>,
    at: Vec<AtBlock>,
    entries: Vec<WordsBlock>,
    records: Vec<RawRecord>,
    looked: Vec<RawRecord>,
}

impl KeptLists {
    #[inline]
    pub(super) fn set_ground(&mut self, ground: Ground) {
        if !self.ground.hard_eq(&ground) {
            self.ground = ground;
            if !self.lists.is_empty() || !self.looked.is_empty() {
                self.forget();
            }
        } else {
            self.ground = ground;
        }
    }

    #[inline(always)]
    pub(super) fn lists_empty(&self) -> bool {
        self.lists.is_empty()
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
            + self.words.capacity() * std::mem::size_of::<WordsBlock>()
            + self.at.capacity() * std::mem::size_of::<AtBlock>()
            + self.entries.capacity() * std::mem::size_of::<WordsBlock>()
            + self.records.capacity() * std::mem::size_of::<RawRecord>()
            + self.looked.capacity() * std::mem::size_of::<RawRecord>()
    }

    /// Reads the raw 32-byte guest descriptors for `entries` via `read_record`
    /// and hashes `(layout, count, entries, reads_mask, raw records)`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn prepare(
        &mut self,
        entries: &[u32],
        layout: u64,
        count: u32,
        reads_mask: [u64; 2],
        read_record: impl FnMut(u32) -> [u64; 4],
    ) -> u64 {
        self.prepare_with_prefetch(entries, layout, count, reads_mask, false, |_| {}, read_record)
    }

    /// Like [`Self::prepare`], optionally issuing `prefetch_record(k)` four
    /// entries ahead so transient table descriptor loads overlap with hashing.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_with_prefetch(
        &mut self,
        entries: &[u32],
        layout: u64,
        count: u32,
        reads_mask: [u64; 2],
        prefetch: bool,
        mut prefetch_record: impl FnMut(u32),
        mut read_record: impl FnMut(u32) -> [u64; 4],
    ) -> u64 {
        record_looked();
        self.looked.clear();
        self.looked.reserve(entries.len());
        let mut h = Hasher::new(layout, count, entries.len(), reads_mask);
        let n = entries.len();
        for i in 0..n {
            if prefetch && i + 4 < n {
                prefetch_record(entries[i + 4] & crate::tablefill::INDEX);
            }
            let e = entries[i];
            let k = e & crate::tablefill::INDEX;
            let rec = read_record(k);
            h.entry(e & SHAPE, &rec);
            self.looked.push(RawRecord(rec));
        }
        h.finish()
    }

    #[inline(always)]
    pub(super) fn looked_len(&self) -> usize {
        self.looked.len()
    }

    /// Mutable access to the raw descriptor snapshot populated by the last
    /// `prepare*` call so `stand_build_fresh` can swap it into `built.records`
    /// without re-reading `req.table` on a cache miss.
    #[inline(always)]
    pub(super) fn looked_mut(&mut self) -> &mut Vec<RawRecord> {
        &mut self.looked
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
        if self.lists.is_empty() {
            return None;
        }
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
                if !kept_fresh_for_ground(kept, &self.ground) {
                    record_soft_rejected();
                    at = kept.next;
                    continue;
                }
                let eb_from = kept.entries_block as usize;
                let eb_len = entries.len().div_ceil(8);
                let rf = kept.records_at as usize;
                let shape_ok = entries_shape_eq(&self.entries[eb_from..eb_from + eb_len], entries);
                if shape_ok && self.records[rf..rf + entries.len()] == self.looked[..] {
                    if kept_soft_differs(kept, &self.ground) {
                        record_soft_preserved();
                    }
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
    ) -> (
        &'a [WordsBlock],
        &'a [AtBlock],
        &'a [WordsBlock],
        &'a [RawRecord],
    ) {
        let wb_from = kept.words_block as usize;
        let wb_len = (kept.word_len as usize).div_ceil(8);
        let ab_from = kept.at_block as usize;
        let ab_len = (kept.word_len as usize).div_ceil(16);
        let eb_from = kept.entries_block as usize;
        let eb_len = (kept.entries_len as usize).div_ceil(8);
        let rf = kept.records_at as usize;
        let el = kept.entries_len as usize;
        (
            &self.words[wb_from..wb_from + wb_len],
            &self.at[ab_from..ab_from + ab_len],
            &self.entries[eb_from..eb_from + eb_len],
            &self.records[rf..rf + el],
        )
    }

    /// Inserts a clean, non-owed, non-bytes, non-packed, non-list-owned
    /// transient table into the intra-list cache using `self.looked`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn insert(&mut self, ins: KeptInsert<'_>) -> bool {
        self.insert_inner(ins, None)
    }

    /// Like [`Self::insert`], copying raw descriptor records from `records`
    /// (used when `stand_build_fresh` swapped `self.looked` into `built.records`).
    pub(super) fn insert_with_records(&mut self, ins: KeptInsert<'_>, records: &[RawRecord]) -> bool {
        self.insert_inner(ins, Some(records))
    }

    fn insert_inner(&mut self, ins: KeptInsert<'_>, records_override: Option<&[RawRecord]>) -> bool {
        let n = ins.entries.len();
        let wl = ins.words.len();
        let wb = wl.div_ceil(8);
        let ab = wl.div_ceil(16);
        let eb = n.div_ceil(8);
        let recs_len = records_override.map_or(self.looked.len(), <[RawRecord]>::len);
        if ins.count > MAX_REUSE_COUNT
            || ins.chunk == 0
            || recs_len != n
            || ins.at_slots.len() < wl
            || self.lists.len() >= LISTS_MOST
            || self.entries.len() + eb > ENTRIES_BLOCKS_MOST
            || self.records.len() + n > ENTRIES_MOST
            || self.words.len() + wb > WORDS_BLOCKS_MOST
            || self.at.len() + ab > AT_BLOCKS_MOST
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
            words_block: self.words.len() as u32,
            at_block: self.at.len() as u32,
            entries_block: self.entries.len() as u32,
            records_at: self.records.len() as u32,
            entries_len: n as u32,
            reads_lo: ins.reads_mask[0],
            reads_hi: ins.reads_mask[1],
            chunk: ins.chunk,
            offset: ins.offset,
            ring_quad_abs: ins.ring_quad_abs,
            moved: self.ground.moved,
            buffers: self.ground.buffers,
            textures: self.ground.textures,
            objects: self.ground.objects,
            shift_epoch: self.ground.shift_epoch,
            lasts_mask: ins.lasts_mask,
            stage_domains: ins.stage_domains,
            has_dynamic_slots: ins.has_dynamic_slots,
            has_fed_heap_ref: ins.has_fed_heap_ref,
        });
        push_words_blocks(&mut self.words, ins.words);
        push_at_blocks(&mut self.at, &ins.at_slots[..wl]);
        push_words_blocks(&mut self.entries, ins.entries);
        self.records.extend_from_slice(records_override.unwrap_or(&self.looked));
        record_stored();
        true
    }
}

#[inline]
fn entries_shape_eq(blocks: &[WordsBlock], want: &[u32]) -> bool {
    let mut chunks = want.chunks_exact(8);
    for (blk, chunk) in blocks.iter().zip(&mut chunks) {
        let mut diff = 0u32;
        for i in 0..8 {
            diff |= blk.0[i] ^ chunk[i];
        }
        if (diff & SHAPE) != 0 {
            return false;
        }
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let blk = &blocks[want.len() / 8];
        let mut diff = 0u32;
        for (i, &w) in rem.iter().enumerate() {
            diff |= blk.0[i] ^ w;
        }
        if (diff & SHAPE) != 0 {
            return false;
        }
    }
    true
}

#[inline]
fn push_words_blocks(dst: &mut Vec<WordsBlock>, src: &[u32]) {
    let blocks = src.len().div_ceil(8);
    if blocks == 0 {
        return;
    }
    dst.reserve(blocks);
    let mut chunks = src.chunks_exact(8);
    dst.extend(chunks.by_ref().map(|c| {
        let mut blk = [0u32; 8];
        blk.copy_from_slice(c);
        WordsBlock(blk)
    }));
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u32; 8];
        tail[..rem.len()].copy_from_slice(rem);
        dst.push(WordsBlock(tail));
    }
}

#[inline]
fn push_at_blocks(dst: &mut Vec<AtBlock>, src: &[u16]) {
    let blocks = src.len().div_ceil(16);
    if blocks == 0 {
        return;
    }
    dst.reserve(blocks);
    let mut chunks = src.chunks_exact(16);
    dst.extend(chunks.by_ref().map(|c| {
        let mut blk = [0u16; 16];
        blk.copy_from_slice(c);
        AtBlock(blk)
    }));
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u16; 16];
        tail[..rem.len()].copy_from_slice(rem);
        dst.push(AtBlock(tail));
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

    fn flatten_words(blocks: &[WordsBlock], len: usize) -> Vec<u32> {
        blocks.iter().flat_map(|b| b.0).take(len).collect()
    }

    fn flatten_at(blocks: &[AtBlock], len: usize) -> Vec<u16> {
        blocks.iter().flat_map(|b| b.0).take(len).collect()
    }

    fn flatten_records(recs: &[RawRecord]) -> Vec<[u64; 4]> {
        recs.iter().map(|r| r.0).collect()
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

        // Exact match with matching ReBAR ring quadrant hits and stays 32B-aligned.
        let hit = cache.find(key, 0xABCD, 2, reads, &entries, 2).expect("cache hit");
        assert_eq!((hit.chunk, hit.offset, hit.word_len), (7, 64, 2));
        let (wb, ab, eb, r) = cache.slices(hit);
        assert_eq!((wb.as_ptr() as usize) % 32, 0);
        assert_eq!((ab.as_ptr() as usize) % 32, 0);
        assert_eq!((eb.as_ptr() as usize) % 32, 0);
        assert_eq!((r.as_ptr() as usize) % 32, 0);
        assert_eq!(flatten_words(wb, hit.word_len as usize), vec![11, 22]);
        assert_eq!(flatten_at(ab, hit.word_len as usize), vec![1, 2]);
        assert_eq!(flatten_words(eb, hit.entries_len as usize), entries);
        assert_eq!(flatten_records(r), raw);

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
    fn kept_lists_slices_are_32b_aligned_and_match_unaligned_reference() {
        let mut cache = KeptLists::default();
        let g = Ground {
            part: 7,
            list_id: 99,
            live_serial: 1,
            heap_key: 4,
            moved: [0, 0, 0],
            buffers: 1,
            textures: 2,
            objects: 3,
            shift_epoch: 5,
            pack_t252: false,
        };
        cache.set_ground(g);

        let shapes: &[(usize, usize)] = &[(1, 1), (3, 3), (9, 7), (17, 13), (33, 25), (8, 8), (16, 16)];
        struct Expected {
            key: u64,
            layout: u64,
            count: u32,
            reads: [u64; 2],
            entries: Vec<u32>,
            words: Vec<u32>,
            at_slots: Vec<u16>,
            raw: Vec<[u64; 4]>,
        }
        let mut expected = Vec::new();
        for (idx, &(wl, el)) in shapes.iter().enumerate() {
            let layout = 0x1000 + idx as u64;
            let count = wl as u32;
            let reads = [0xAAAA_5555_1234_5678u64 ^ idx as u64, idx as u64];
            let entries: Vec<u32> = (0..el)
                .map(|j| j as u32 | (((j + idx) & 3) as u32) << crate::tablefill::CLASS_SHIFT)
                .collect();
            let raw: Vec<[u64; 4]> = (0..el)
                .map(|j| {
                    let s = (idx as u64) << 16 | j as u64;
                    [s, s ^ 0xDEAD_BEEF, s.wrapping_mul(37), !s]
                })
                .collect();
            let words: Vec<u32> = (0..wl).map(|j| (idx as u32 * 1000) + j as u32 + 1).collect();
            let at_slots: Vec<u16> = (0..wl).map(|j| (idx as u16 * 100) + j as u16 + 1).collect();
            let key = cache.prepare(&entries, layout, count, reads, |k| raw[k as usize]);
            assert!(cache.insert(KeptInsert {
                key,
                layout,
                layout_hdr: layout ^ 0x55,
                count,
                reads_mask: reads,
                entries: &entries,
                words: &words,
                at_slots: &at_slots,
                chunk: idx + 1,
                offset: (idx * 64) as u64,
                ring_quad_abs: 0,
                lasts_mask: 0,
                stage_domains: 0,
                has_dynamic_slots: false,
                has_fed_heap_ref: false,
            }));
            expected.push(Expected {
                key,
                layout,
                count,
                reads,
                entries,
                words,
                at_slots,
                raw,
            });
        }

        // Verify every table keeps 32B-aligned slice starts, zeroed tail padding,
        // exact logical slices, and tail-lane shape sensitivity.
        for ex in &expected {
            let key = cache.prepare(&ex.entries, ex.layout, ex.count, ex.reads, |k| ex.raw[k as usize]);
            assert_eq!(key, ex.key);
            let hit = cache
                .find(key, ex.layout, ex.count, ex.reads, &ex.entries, 0)
                .expect("aligned hit");
            let (wb, ab, eb, r) = cache.slices(hit);
            assert_eq!((wb.as_ptr() as usize) % 32, 0);
            assert_eq!((ab.as_ptr() as usize) % 32, 0);
            assert_eq!((eb.as_ptr() as usize) % 32, 0);
            assert_eq!((r.as_ptr() as usize) % 32, 0);
            assert_eq!(hit.word_len as usize, ex.words.len());
            assert_eq!(hit.entries_len as usize, ex.entries.len());
            assert_eq!(flatten_words(wb, ex.words.len()), ex.words);
            assert_eq!(flatten_at(ab, ex.at_slots.len()), ex.at_slots);
            assert_eq!(flatten_words(eb, ex.entries.len()), ex.entries);
            assert_eq!(flatten_records(r), ex.raw);
            let w_rem = ex.words.len() % 8;
            if w_rem != 0 {
                assert!(wb.last().unwrap().0[w_rem..].iter().all(|&x| x == 0));
            }
            let a_rem = ex.at_slots.len() % 16;
            if a_rem != 0 {
                assert!(ab.last().unwrap().0[a_rem..].iter().all(|&x| x == 0));
            }
            let e_rem = ex.entries.len() % 8;
            if e_rem != 0 {
                assert!(eb.last().unwrap().0[e_rem..].iter().all(|&x| x == 0));
            }
            if ex.entries.len() > 8 {
                let mut mutated = ex.entries.clone();
                let tail = mutated.len() - 1;
                mutated[tail] ^= 1 << crate::tablefill::CLASS_SHIFT;
                assert!(
                    cache
                        .find(ex.key, ex.layout, ex.count, ex.reads, &mutated, 0)
                        .is_none(),
                    "mutated tail entry shape must miss"
                );
            }
        }

        // Verify worst-case awkward odd lengths still accept all LISTS_MOST tables.
        cache.clear();
        cache.set_ground(g);
        let odd_entries: Vec<u32> = (0..9u32).collect();
        let odd_raw: Vec<[u64; 4]> = (0..9u64).map(|j| [j, j + 1, j + 2, j + 3]).collect();
        let odd_words = [1u32; 17];
        let odd_at = [1u16; 17];
        for i in 0..LISTS_MOST {
            let key = cache.prepare(&odd_entries, 0x5000 + i as u64, 17, [1, 0], |k| odd_raw[k as usize]);
            assert!(
                cache.insert(KeptInsert {
                    key,
                    layout: 0x5000 + i as u64,
                    layout_hdr: 0,
                    count: 17,
                    reads_mask: [1, 0],
                    entries: &odd_entries,
                    words: &odd_words,
                    at_slots: &odd_at,
                    chunk: 1,
                    offset: i as u64 * 32,
                    ring_quad_abs: 0,
                    lasts_mask: 0,
                    stage_domains: 0,
                    has_dynamic_slots: false,
                    has_fed_heap_ref: false,
                }),
                "LISTS_MOST table {i} should fit with 32B block padding"
            );
        }
    }

    #[test]
    fn tls_stats_batch_flush_at_threshold_explicit_flush_and_thread_drop() {
        let looked = AtomicU64::new(0);
        let hits = AtomicU64::new(0);
        let stored = AtomicU64::new(0);
        let aligned = AtomicU64::new(0);
        let unaligned = AtomicU64::new(0);
        let skips_unread = AtomicU64::new(0);
        let soft_preserved = AtomicU64::new(0);
        let soft_rejected = AtomicU64::new(0);
        let local = TlsStats::new();

        for _ in 0..(STAT_FLUSH_EVERY - 1) {
            local.bump(&local.looked, false);
        }
        local.bump(&local.hits, false);
        local.bump(&local.stored, false);
        local.bump(&local.aligned_record_copies, false);
        local.bump(&local.aligned_record_copies, false);
        local.bump(&local.unaligned_record_copies, false);
        local.bump(&local.skips_unread, false);
        local.bump(&local.soft_preserved, false);
        local.bump(&local.soft_preserved, false);
        local.bump(&local.soft_rejected, false);
        assert_eq!(
            (
                looked.load(Ordering::Relaxed),
                hits.load(Ordering::Relaxed),
                stored.load(Ordering::Relaxed),
                aligned.load(Ordering::Relaxed),
                unaligned.load(Ordering::Relaxed),
                skips_unread.load(Ordering::Relaxed),
                soft_preserved.load(Ordering::Relaxed),
                soft_rejected.load(Ordering::Relaxed),
            ),
            (0, 0, 0, 0, 0, 0, 0, 0)
        );

        // Explicit flush reports all eight counters and signals loggable activity.
        local.bump(&local.looked, false);
        assert!(local.flush_into(
            &looked,
            &hits,
            &stored,
            &aligned,
            &unaligned,
            &skips_unread,
            &soft_preserved,
            &soft_rejected,
        ));
        assert_eq!(
            (
                looked.load(Ordering::Relaxed),
                hits.load(Ordering::Relaxed),
                stored.load(Ordering::Relaxed),
                aligned.load(Ordering::Relaxed),
                unaligned.load(Ordering::Relaxed),
                skips_unread.load(Ordering::Relaxed),
                soft_preserved.load(Ordering::Relaxed),
                soft_rejected.load(Ordering::Relaxed),
            ),
            (STAT_FLUSH_EVERY, 1, 1, 2, 1, 1, 2, 1)
        );

        // Flushing again with zero logged-counter increments reports false.
        local.bump(&local.looked, false);
        assert!(!local.flush_into(
            &looked,
            &hits,
            &stored,
            &aligned,
            &unaligned,
            &skips_unread,
            &soft_preserved,
            &soft_rejected,
        ));
        assert_eq!(looked.load(Ordering::Relaxed), STAT_FLUSH_EVERY + 1);

        // Real TLS path flushes deterministically via flush_tls_stats().
        flush_tls_stats();
        let l0 = LOOKED.load(Ordering::Relaxed);
        let h0 = HITS.load(Ordering::Relaxed);
        let s0 = STORED.load(Ordering::Relaxed);
        let a0 = ALIGNED_RECORD_COPIES.load(Ordering::Relaxed);
        let u0 = UNALIGNED_RECORD_COPIES.load(Ordering::Relaxed);
        let su0 = SKIPS_UNREAD.load(Ordering::Relaxed);
        let sp0 = SOFT_PRESERVED.load(Ordering::Relaxed);
        let sr0 = SOFT_REJECTED.load(Ordering::Relaxed);
        for _ in 0..4 {
            record_looked();
        }
        record_hit();
        record_hit();
        record_stored();
        record_copy_alignment(true);
        record_copy_alignment(true);
        record_copy_alignment(false);
        record_skip_unread();
        record_soft_preserved();
        record_soft_rejected();
        flush_tls_stats();
        assert!(LOOKED.load(Ordering::Relaxed) >= l0 + 4);
        assert!(HITS.load(Ordering::Relaxed) >= h0 + 2);
        assert!(STORED.load(Ordering::Relaxed) >= s0 + 1);
        assert!(ALIGNED_RECORD_COPIES.load(Ordering::Relaxed) >= a0 + 2);
        assert!(UNALIGNED_RECORD_COPIES.load(Ordering::Relaxed) >= u0 + 1);
        assert!(SKIPS_UNREAD.load(Ordering::Relaxed) >= su0 + 1);
        assert!(SOFT_PRESERVED.load(Ordering::Relaxed) >= sp0 + 1);
        assert!(SOFT_REJECTED.load(Ordering::Relaxed) >= sr0 + 1);

        // Real TLS Drop flushes buffered counts on thread exit.
        let l1 = LOOKED.load(Ordering::Relaxed);
        let h1 = HITS.load(Ordering::Relaxed);
        let s1 = STORED.load(Ordering::Relaxed);
        let a1 = ALIGNED_RECORD_COPIES.load(Ordering::Relaxed);
        let u1 = UNALIGNED_RECORD_COPIES.load(Ordering::Relaxed);
        let su1 = SKIPS_UNREAD.load(Ordering::Relaxed);
        let sp1 = SOFT_PRESERVED.load(Ordering::Relaxed);
        let sr1 = SOFT_REJECTED.load(Ordering::Relaxed);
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
            record_copy_alignment(true);
            record_copy_alignment(true);
            record_copy_alignment(true);
            record_copy_alignment(false);
            record_skip_unread();
            record_soft_preserved();
            record_soft_preserved();
            record_soft_rejected();
        })
        .join()
        .expect("tls stats worker thread");
        assert!(LOOKED.load(Ordering::Relaxed) >= l1 + 7);
        assert!(HITS.load(Ordering::Relaxed) >= h1 + 5);
        assert!(STORED.load(Ordering::Relaxed) >= s1 + 3);
        assert!(ALIGNED_RECORD_COPIES.load(Ordering::Relaxed) >= a1 + 3);
        assert!(UNALIGNED_RECORD_COPIES.load(Ordering::Relaxed) >= u1 + 1);
        assert!(SKIPS_UNREAD.load(Ordering::Relaxed) >= su1 + 1);
        assert!(SOFT_PRESERVED.load(Ordering::Relaxed) >= sp1 + 2);
        assert!(SOFT_REJECTED.load(Ordering::Relaxed) >= sr1 + 1);
    }

    #[test]
    fn prepare_with_prefetch_and_looked_swap_matches_raw_records() {
        let mut cache = KeptLists::default();
        let g = Ground {
            part: 1,
            list_id: 7,
            live_serial: 3,
            heap_key: 11,
            moved: [1, 2, 3],
            buffers: 4,
            textures: 5,
            objects: 6,
            shift_epoch: 0,
            pack_t252: false,
        };
        cache.set_ground(g);
        let entries: Vec<u32> = (0..10u32).rev().collect();
        let raw: Vec<[u64; 4]> = (0..10u64)
            .map(|k| [k * 10 + 1, k * 10 + 2, k * 10 + 3, k * 10 + 4])
            .collect();
        let reads = [0b10101u64, 0];
        let mut prefetched = Vec::new();
        let key = cache.prepare_with_prefetch(
            &entries,
            0x9001,
            10,
            reads,
            true,
            |k| prefetched.push(k),
            |k| raw[k as usize],
        );
        // Should prefetch entries[4..10] in exact order.
        let expected_prefetch: Vec<u32> = entries[4..].iter().map(|&e| e & crate::tablefill::INDEX).collect();
        assert_eq!(prefetched, expected_prefetch);
        assert_eq!(cache.looked_len(), entries.len());
        assert!(cache.find(key, 0x9001, 10, reads, &entries, 0).is_none());

        // Swap `looked` into caller-owned `built_records` and confirm identical bytes.
        let mut built_records = Vec::new();
        std::mem::swap(&mut built_records, cache.looked_mut());
        assert_eq!(built_records.len(), entries.len());
        for (i, &e) in entries.iter().enumerate() {
            let k = (e & crate::tablefill::INDEX) as usize;
            assert_eq!(built_records[i].0, raw[k]);
        }

        // Inserting with `built_records` preserves caller bytes and serves subsequent hits.
        let words = [0xAAu32; 10];
        let at = [1u16; 10];
        assert!(cache.insert_with_records(
            KeptInsert {
                key,
                layout: 0x9001,
                layout_hdr: 0,
                count: 10,
                reads_mask: reads,
                entries: &entries,
                words: &words,
                at_slots: &at,
                chunk: 2,
                offset: 64,
                ring_quad_abs: 0,
                lasts_mask: 0,
                stage_domains: 0,
                has_dynamic_slots: false,
                has_fed_heap_ref: false,
            },
            &built_records,
        ));
        assert_eq!(built_records.len(), entries.len());
        let key_hit = cache.prepare_with_prefetch(
            &entries,
            0x9001,
            10,
            reads,
            false,
            |_| panic!("prefetch must be skipped when disabled"),
            |k| raw[k as usize],
        );
        assert_eq!(key_hit, key);
        let kept = cache
            .find(key_hit, 0x9001, 10, reads, &entries, 0)
            .expect("inserted records must match");
        let (_, _, _, cached_recs) = cache.slices(kept);
        assert!(cached_recs == built_records.as_slice());
    }

    #[test]
    fn kept_lists_hard_vs_soft_ground_invalidation_and_empty_short_circuit() {
        let base = Ground {
            part: 1,
            list_id: 42,
            live_serial: 7,
            heap_key: 3,
            pack_t252: true,
            moved: [10, 20, 30],
            buffers: 100,
            textures: 200,
            objects: 300,
            shift_epoch: 50,
        };
        let entries = [0u32];
        let reads = [1u64, 0u64];
        let raw = [[11u64, 22, 33, 44]];
        let insert_one = |cache: &mut KeptLists,
                          layout: u64,
                          lasts_mask: u8,
                          stage_domains: u8,
                          has_dynamic_slots: bool,
                          offset: u64| {
            let key = cache.prepare(&entries, layout, 1, reads, |k| raw[k as usize]);
            assert!(cache.insert(KeptInsert {
                key,
                layout,
                layout_hdr: 0,
                count: 1,
                reads_mask: reads,
                entries: &entries,
                words: &[77],
                at_slots: &[1],
                chunk: 5,
                offset,
                ring_quad_abs: 0,
                lasts_mask,
                stage_domains,
                has_dynamic_slots,
                has_fed_heap_ref: false,
            }));
            key
        };

        // Empty cache reports `lists_empty()` and short-circuits `find` without panicking.
        let mut cache = KeptLists::default();
        assert!(cache.lists_empty());
        assert!(cache.find(123, 0x1, 1, reads, &entries, 0).is_none());

        // Every hard key change MUST wipe the entire cache.
        let hard_cases = [
            Ground { part: 2, ..base },
            Ground { list_id: 43, ..base },
            Ground { live_serial: 8, ..base },
            Ground { heap_key: 4, ..base },
            Ground { pack_t252: false, ..base },
        ];
        for (i, next_g) in hard_cases.iter().enumerate() {
            cache.clear();
            cache.set_ground(base);
            let k = insert_one(&mut cache, 0x100 + i as u64, 0, 0, false, 0);
            assert!(!cache.lists_empty());
            cache.set_ground(*next_g);
            assert!(cache.lists_empty(), "hard case {i} must wipe cache");
            let k2 = cache.prepare(&entries, 0x100 + i as u64, 1, reads, |j| raw[j as usize]);
            assert_eq!(k2, k);
            assert!(cache.find(k2, 0x100 + i as u64, 1, reads, &entries, 0).is_none());
        }

        // Soft epoch deltas MUST preserve independent entries and reject only dependent ones.
        cache.clear();
        cache.set_ground(base);
        let k_indep = insert_one(&mut cache, 0x200, 0, 0, false, 0);
        let k_dom_table = insert_one(
            &mut cache,
            0x201,
            0,
            crate::descriptor::stage::DOMAIN_TABLE,
            false,
            16,
        );
        let k_dom_placed = insert_one(
            &mut cache,
            0x202,
            0,
            crate::descriptor::stage::DOMAIN_PLACED,
            false,
            32,
        );
        let k_dom_shared = insert_one(
            &mut cache,
            0x203,
            0,
            crate::descriptor::stage::DOMAIN_SHARED_FRAMED,
            false,
            48,
        );
        let k_counts = insert_one(&mut cache, 0x204, crate::draw::LASTS_MASK_COUNTS, 0, false, 64);
        let k_opening = insert_one(&mut cache, 0x205, crate::draw::LASTS_MASK_OPENING, 0, false, 80);
        let k_dynamic = insert_one(&mut cache, 0x206, 0, 0, true, 96);

        flush_tls_stats();
        let sp0 = SOFT_PRESERVED.load(Ordering::Relaxed);
        let sr0 = SOFT_REJECTED.load(Ordering::Relaxed);

        // Bump `moved[0]` (DOMAIN_TABLE): only `k_dom_table` is rejected.
        cache.set_ground(Ground { moved: [11, 20, 30], ..base });
        assert!(!cache.lists_empty());
        assert!(cache.find(k_indep, 0x200, 1, reads, &entries, 0).is_some());
        assert!(cache.find(k_dom_table, 0x201, 1, reads, &entries, 0).is_none());
        assert!(cache.find(k_dom_placed, 0x202, 1, reads, &entries, 0).is_some());
        assert!(cache.find(k_dom_shared, 0x203, 1, reads, &entries, 0).is_some());
        assert!(cache.find(k_counts, 0x204, 1, reads, &entries, 0).is_some());
        assert!(cache.find(k_opening, 0x205, 1, reads, &entries, 0).is_some());
        assert!(cache.find(k_dynamic, 0x206, 1, reads, &entries, 0).is_some());

        // Bump `moved[1]` and `moved[2]`: only their respective domain entries reject.
        cache.set_ground(Ground { moved: [11, 21, 30], ..base });
        assert!(cache.find(k_dom_placed, 0x202, 1, reads, &entries, 0).is_none());
        assert!(cache.find(k_dom_shared, 0x203, 1, reads, &entries, 0).is_some());
        cache.set_ground(Ground { moved: [11, 21, 31], ..base });
        assert!(cache.find(k_dom_shared, 0x203, 1, reads, &entries, 0).is_none());
        assert!(cache.find(k_indep, 0x200, 1, reads, &entries, 0).is_some());

        // Bump `buffers` / `textures` (`LASTS_MASK_COUNTS`) and `objects` (`LASTS_MASK_OPENING`).
        cache.set_ground(Ground { moved: [11, 21, 31], buffers: 101, ..base });
        assert!(cache.find(k_counts, 0x204, 1, reads, &entries, 0).is_none());
        assert!(cache.find(k_opening, 0x205, 1, reads, &entries, 0).is_some());
        cache.set_ground(Ground { moved: [11, 21, 31], buffers: 100, textures: 201, ..base });
        assert!(cache.find(k_counts, 0x204, 1, reads, &entries, 0).is_none());
        assert!(cache.find(k_opening, 0x205, 1, reads, &entries, 0).is_some());
        cache.set_ground(Ground { moved: [11, 21, 31], objects: 301, ..base });
        assert!(cache.find(k_opening, 0x205, 1, reads, &entries, 0).is_none());
        assert!(cache.find(k_counts, 0x204, 1, reads, &entries, 0).is_some());
        assert!(cache.find(k_dynamic, 0x206, 1, reads, &entries, 0).is_some());

        // Bump `shift_epoch` with `pack_t252 == true`: only `k_dynamic` rejects.
        cache.set_ground(Ground { moved: [11, 21, 31], shift_epoch: 51, ..base });
        assert!(cache.find(k_dynamic, 0x206, 1, reads, &entries, 0).is_none());
        assert!(cache.find(k_indep, 0x200, 1, reads, &entries, 0).is_some());

        // Re-inserting under the new soft ground prepends ahead of the stale chain entry.
        let k_dyn_new = insert_one(&mut cache, 0x206, 0, 0, true, 160);
        assert_eq!(k_dyn_new, k_dynamic);
        let refreshed = cache
            .find(k_dyn_new, 0x206, 1, reads, &entries, 0)
            .expect("fresh entry must prepend ahead of stale entry");
        assert_eq!(refreshed.offset, 160);

        flush_tls_stats();
        assert!(SOFT_PRESERVED.load(Ordering::Relaxed) > sp0);
        assert!(SOFT_REJECTED.load(Ordering::Relaxed) >= sr0 + 7);
        assert!(!cache.lists_empty());

        // When `pack_t252 == false`, `shift_epoch` bumps never reject dynamic-slot entries.
        cache.clear();
        let no_pack = Ground { pack_t252: false, ..base };
        cache.set_ground(no_pack);
        let k_dyn_nopack = insert_one(&mut cache, 0x300, 0, 0, true, 200);
        cache.set_ground(Ground { shift_epoch: 99, ..no_pack });
        assert!(cache.find(k_dyn_nopack, 0x300, 1, reads, &entries, 0).is_some());
    }
}
