//! The title's reservations of memory, with the labels the title gave them.
//!
//! On the console every reservation says who may touch the memory:
//! `XMemVirtualAlloc`'s flags name the processors that reach it (CPU, GPU or
//! both) and its protection carries, above the host's bits, the GPU's access
//! (none, read-only, read-write), write-combining and coherence. The host has
//! no such bits and `larp_hle` drops them when it makes the reservation;
//! this table keeps them, by address.
//!
//! In diagnostics builds it also counts, per reservation, what this crate
//! does with the memory: the refreshes asked of its host copies of buffers,
//! the bytes read from it into them, the bytes read from it for any purpose
//! (textures, compares and diagnostics too), and the bytes fetched back and
//! compared after submissions. That is the title's own classification of memory set against
//! our copying, logged with the copy statistics.

// Only diagnostics builds count and log.
#![cfg_attr(not(feature = "diagnostics"), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

/// What is counted per reservation.
#[derive(Clone, Copy)]
enum Count {
    /// Refreshes of a host copy whose range starts here.
    Refreshes,
    /// The bytes those refreshes were asked about.
    Asked,
    /// Their time in microseconds.
    RefreshUs,
    /// Reads of title memory into a buffer's host copy that start here.
    Reads,
    /// Bytes read from here into buffers' host copies.
    Read,
    /// Reads of title memory for any purpose that start here.
    AllReads,
    /// Bytes read from here for any purpose.
    AllRead,
    /// Ranges compared after a submission that start here.
    Compares,
    /// Bytes of here compared after submissions.
    Compared,
    /// Bytes of those written back into title memory.
    WrittenBack,
    /// Microseconds refreshes that start here spent asking the write watch
    /// or the guards which pages were written.
    AskUs,
    /// Bytes read into buffers' host copies, by [`Why`] ([`WHYS`] counts).
    Why,
    /// In memory the GPU owns ([`owned`]): refreshes of
    /// its host copies asked for and not made, and their bytes.
    Kept = 16,
    KeptBytes,
    /// Shader writes declared on its host copies and not compared or put
    /// back, and their bytes.
    Unbacked,
    UnbackedBytes,
    /// The title's GPU copies with a side here, done on the card between
    /// host copies instead of in title memory, and their bytes.
    OnCard,
    OnCardBytes,
    /// Bytes written into title memory here by copies done in title memory
    /// (`crate::host::copy_mapped`), counted only in memory the GPU owns
    /// (copy-backs are [`Count::WrittenBack`]).
    Into,
}

const COUNTS: usize = 23;

/// Why a buffer's host copy read title memory.
#[derive(Clone, Copy)]
pub(crate) enum Why {
    /// The page was never copied before.
    First,
    /// The write watch or the guards said the page was written since.
    Written,
    /// The memory is not watched: copied whole at every refresh.
    Unwatched,
    /// A root view read by the engine's size: copied whole, nothing asked.
    BySize,
    /// A final range, copied once per generation (`crate::finals`).
    Final,
}

const WHYS: usize = 5;
const WHY_WORDS: [&str; WHYS] =
    ["never copied before", "said written", "not watched", "a root view by size", "a final range's one copy"];

struct Region {
    base: usize,
    len: usize,
    /// The allocation type, XMem flags and protection as the title passed
    /// them.
    kind: u32,
    flags: u64,
    protect: u32,
    counts: [AtomicU64; COUNTS],
}

static REGIONS: RwLock<Vec<Region>> = RwLock::new(Vec::new());
/// The same counts for memory in no reservation.
static OUTSIDE: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// The title's alias pool is owned by the GPU: its host copies are the
/// only holders of its bytes.
///
/// The pool is the reservation `xmem_aliaspool_reserve_va` makes for the
/// render targets and pass-lifetime buffers of the alias groups; the
/// placer maps the same physical pages under resources whose pass ranges
/// do not overlap. No CPU write or read of a pool resource's bytes is in
/// the title's code, and no resource there gets initial data.
/// Mirrored like other title memory, every
/// copy-back into one resource's range marked the pages of every resource
/// sharing them as written, and the next refresh of each read them again
/// (128 MB a frame, with no write of the title's there).
///
/// A host copy of a range wholly in the pool is a buffer in the card's
/// memory with no CPU side: it is never refreshed from title memory,
/// shader writes to it are not snapshotted, compared or put back, and the
/// title's GPU copies to or from it are done on the card between host
/// copies (`crate::list`). What still reads or writes pool bytes in title
/// memory is counted per reservation ([`log`]).
///
/// How the title reserves its alias pool: `XMemVirtualAlloc(0, size,
/// MEM_RESERVE | 64 KiB pages, 0x23, 0x2404)` (`xmem_aliaspool_reserve_va`
/// RVA 0x05EB_1FA0 / `rvadb::gpu::XMEM_ALIASPOOL_RESERVE_VA_RVA`, its only call). Of the title's 23 calls of
/// `XMemVirtualAlloc` no other passes these three: the pager's pool view
/// reserves with 0x23 and 0x2004 (GPU read-write, not write-combined), the
/// write-combined heap and the graphics heap's region 3 commit, and the
/// latter with flags 0x27. Write-combined, GPU read-write memory that only
/// physical pages ever back.
const POOL: (u32, u64, u32) = (0x2040_2000, 0x23, 0x2404);

/// Who made a range of [`OWNED`] the GPU's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Owner {
    /// An alias pool reservation.
    Pool,
    /// A buffer of the write-combined heap taken from its creation to its
    /// release (`crate::wcheap`).
    Taken,
}

/// The ranges the GPU owns, by start: (end, who made it the GPU's). They do
/// not overlap, so the range an address lies in is the last one starting
/// at or below it: a lookup by address, however many buffers are taken.
/// The alias pool's reservation alive: the title gives a pool back with
/// `VirtualFree`, which we do not see; its next pool's reservation, or
/// another reservation over its addresses, is what says it is gone
/// ([`reserved`]). Taken buffers come and
/// go with the title's creation and release ([`take`], [`untake`]).
static OWNED: RwLock<BTreeMap<usize, (usize, Owner)>> = RwLock::new(BTreeMap::new());
/// Whether [`OWNED`] holds any range (asked first by [`owned`] and
/// [`touches_owned`], which draws and copies call).
static ANY_OWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Whether [`OWNED`] holds a taken buffer (asked first by [`touches_taken`],
/// which every read of title memory calls): never set without the heap's
/// hooks.
static ANY_TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Taken buffers now, and their bytes.
static TAKEN_NOW: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Lock-free seqlock summary of [`OWNED`]: inline alias-pool ranges (normally
/// 0 or 1) plus the bounding envelope `[taken_min, taken_max)` of all taken WC
/// buffers. Mutated only under `OWNED.write()`. Allows hot queries (`owned`,
/// `touches_owned`, `touches_taken`, `in_taken`, `pool_range_of`) to answer
/// pool hits and non-overlapping misses in ~2 ns with zero locks and zero
/// `BTreeMap` traversal.
const OWNED_POOL_INLINE: usize = 8;
static OWNED_SEQ: AtomicUsize = AtomicUsize::new(0);
/// Monotonic generation bumped under `OWNED.write()` on every mutation of
/// `OWNED` (`take`, `untake`, `own`) to validate per-thread slow-path caches.
static OWNED_GEN: AtomicU64 = AtomicU64::new(0);
static OWNED_POOL_COUNT: AtomicUsize = AtomicUsize::new(0); // `usize::MAX` => overflow
static OWNED_POOL_PLACEMENT: AtomicU64 = AtomicU64::new(0);
static OWNED_POOL_SPANS: [(AtomicUsize, AtomicUsize); OWNED_POOL_INLINE] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; OWNED_POOL_INLINE];
static OWNED_TAKEN_MIN: AtomicUsize = AtomicUsize::new(usize::MAX);
static OWNED_TAKEN_MAX: AtomicUsize = AtomicUsize::new(0);

/// Lock-free 32 KiB occupancy bitmaps over up to [`TAKEN_CHUNKS`] disjoint
/// 4 GiB-aligned chunks (`addr >> 32`) at 64 KiB page granularity covering taken
/// buffers (`Owner::Taken`, e.g. WC-heap buffers and coherent readback objects in
/// separate 4 GiB virtual address regions). A zero bit guarantees no taken buffer
/// overlaps that 64 KiB page, eliminating `OWNED` `RwLock` + `BTreeMap` lookups
/// for non-taken gaps.
const TAKEN_PAGE_SHIFT: usize = 16; // 64 KiB pages
const TAKEN_PAGE_SIZE: usize = 1 << TAKEN_PAGE_SHIFT;
const TAKEN_PAGE_WORDS: usize = 1024; // 65,536 pages = 4 GiB
const TAKEN_PAGE_PAGES: usize = TAKEN_PAGE_WORDS * 64;
const TAKEN_CHUNK_SHIFT: usize = 32;
const TAKEN_CHUNK_SIZE: usize = 1usize << TAKEN_CHUNK_SHIFT;
const TAKEN_CHUNK_MASK: usize = TAKEN_CHUNK_SIZE - 1;
const TAKEN_CHUNKS: usize = 4;

const fn zero_chunk_bits() -> [AtomicU64; TAKEN_PAGE_WORDS] {
    [const { AtomicU64::new(0) }; TAKEN_PAGE_WORDS]
}

static TAKEN_CHUNK_COUNT: AtomicUsize = AtomicUsize::new(0);
static TAKEN_CHUNK_IDS: [AtomicUsize; TAKEN_CHUNKS] = [const { AtomicUsize::new(0) }; TAKEN_CHUNKS];
static TAKEN_CHUNK_BITS: [[AtomicU64; TAKEN_PAGE_WORDS]; TAKEN_CHUNKS] = [const { zero_chunk_bits() }; TAKEN_CHUNKS];

/// Inline seqlock-guarded fallback list of `Owner::Taken` spans lying outside the
/// [`TAKEN_CHUNKS`] tracked 4 GiB chunks. Empty (`TAKEN_OVERFLOW_COUNT == 0`) in
/// normal operation when taken buffers live in at most 4 distinct 4 GiB regions.
const TAKEN_OVERFLOW_INLINE: usize = 128;
static TAKEN_OVERFLOW_COUNT: AtomicUsize = AtomicUsize::new(0);
static TAKEN_OVERFLOW_SPANS: [(AtomicUsize, AtomicUsize); TAKEN_OVERFLOW_INLINE] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; TAKEN_OVERFLOW_INLINE];

#[inline]
fn find_taken_chunk(n: usize, cid: usize) -> Option<usize> {
    for i in 0..n {
        if TAKEN_CHUNK_IDS[i].load(Relaxed) == cid {
            return Some(i);
        }
    }
    None
}

fn span_covered_by_chunks(n: usize, start: usize, end: usize) -> bool {
    if start >= end {
        return true;
    }
    let c0 = start >> TAKEN_CHUNK_SHIFT;
    let c1 = (end - 1) >> TAKEN_CHUNK_SHIFT;
    if c1 - c0 >= n {
        return false;
    }
    for c in c0..=c1 {
        if find_taken_chunk(n, c).is_none() {
            return false;
        }
    }
    true
}

/// Rebuilds [`TAKEN_OVERFLOW_SPANS`] from `owned` for all `Owner::Taken` entries
/// not fully covered by [`TAKEN_CHUNK_IDS`]. Must hold `OWNED.write()`.
fn owned_publish_taken_overflow(owned: &BTreeMap<usize, (usize, Owner)>) {
    let n = TAKEN_CHUNK_COUNT.load(Relaxed);
    let mut spans = [(0usize, 0usize); TAKEN_OVERFLOW_INLINE];
    let mut count = 0usize;
    let mut overflow = false;
    for (&s, &(e, o)) in owned {
        if o == Owner::Taken && !span_covered_by_chunks(n, s, e) {
            if count < TAKEN_OVERFLOW_INLINE {
                spans[count] = (s, e);
                count += 1;
            } else {
                overflow = true;
                break;
            }
        }
    }
    let seq = OWNED_SEQ.load(Relaxed);
    OWNED_SEQ.store(seq.wrapping_add(1), Release);
    std::sync::atomic::fence(Release);
    if overflow {
        TAKEN_OVERFLOW_COUNT.store(usize::MAX, Release);
    } else {
        for (i, &(s, e)) in spans.iter().enumerate().take(count) {
            TAKEN_OVERFLOW_SPANS[i].0.store(s, Relaxed);
            TAKEN_OVERFLOW_SPANS[i].1.store(e, Relaxed);
        }
        TAKEN_OVERFLOW_COUNT.store(count, Release);
    }
    OWNED_SEQ.store(seq.wrapping_add(2), Release);
}

fn set_chunk_bits(bits: &[AtomicU64; TAKEN_PAGE_WORDS], first: usize, last: usize) {
    let w0 = first >> 6;
    let w1 = last >> 6;
    if w0 == w1 {
        let mask = (u64::MAX << (first & 63)) & (u64::MAX >> (63 - (last & 63)));
        bits[w0].fetch_or(mask, Release);
    } else {
        bits[w0].fetch_or(u64::MAX << (first & 63), Release);
        for w in (w0 + 1)..w1 {
            bits[w].store(u64::MAX, Release);
        }
        bits[w1].fetch_or(u64::MAX >> (63 - (last & 63)), Release);
    }
}

#[inline]
fn chunk_bits_empty(bits: &[AtomicU64; TAKEN_PAGE_WORDS], first: usize, last: usize) -> bool {
    if last - first > 256 {
        return false;
    }
    let w0 = first >> 6;
    let w1 = last >> 6;
    if w0 == w1 {
        let mask = (u64::MAX << (first & 63)) & (u64::MAX >> (63 - (last & 63)));
        return bits[w0].load(Acquire) & mask == 0;
    }
    if bits[w0].load(Acquire) & (u64::MAX << (first & 63)) != 0 {
        return false;
    }
    for w in (w0 + 1)..w1 {
        if bits[w].load(Acquire) != 0 {
            return false;
        }
    }
    bits[w1].load(Acquire) & (u64::MAX >> (63 - (last & 63))) == 0
}

/// Marks 64 KiB pages covered by `[start, end)` across 4 GiB-aligned chunks in
/// [`TAKEN_CHUNK_BITS`], allocating new chunk slots before publishing
/// `TAKEN_CHUNK_COUNT` (`Release`), or falling back to [`TAKEN_OVERFLOW_SPANS`]
/// if more than [`TAKEN_CHUNKS`] distinct 4 GiB chunks hold taken buffers.
/// Must hold `OWNED.write()` and run BEFORE updating `OWNED_TAKEN_MIN`/`MAX`.
fn taken_pages_add(owned: &BTreeMap<usize, (usize, Owner)>, start: usize, end: usize) {
    let mut n = TAKEN_CHUNK_COUNT.load(Relaxed);
    let mut overflow = false;
    let mut cur = start;
    while cur < end {
        let cid = cur >> TAKEN_CHUNK_SHIFT;
        let chunk_base = cid << TAKEN_CHUNK_SHIFT;
        let seg_end = match chunk_base.checked_add(TAKEN_CHUNK_SIZE) {
            Some(next) => end.min(next),
            None => end,
        };
        let first = (cur & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT;
        let last = ((seg_end - 1) & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT;
        if let Some(idx) = find_taken_chunk(n, cid) {
            set_chunk_bits(&TAKEN_CHUNK_BITS[idx], first, last);
        } else if n < TAKEN_CHUNKS {
            let idx = n;
            TAKEN_CHUNK_IDS[idx].store(cid, Relaxed);
            set_chunk_bits(&TAKEN_CHUNK_BITS[idx], first, last);
            n = idx + 1;
            TAKEN_CHUNK_COUNT.store(n, Release);
        } else {
            overflow = true;
        }
        cur = seg_end;
    }
    if overflow {
        owned_publish_taken_overflow(owned);
    }
}

/// Clears any 64 KiB page bit in `[start, end)` that no remaining `Owner::Taken`
/// entry in `owned` overlaps. Must hold `OWNED.write()` after removing `start`.
fn taken_pages_remove(owned: &BTreeMap<usize, (usize, Owner)>, start: usize, end: usize) {
    let n = TAKEN_CHUNK_COUNT.load(Relaxed);
    let mut overflow = false;
    let mut cur = start;
    while cur < end {
        let cid = cur >> TAKEN_CHUNK_SHIFT;
        let chunk_base = cid << TAKEN_CHUNK_SHIFT;
        let seg_end = match chunk_base.checked_add(TAKEN_CHUNK_SIZE) {
            Some(next) => end.min(next),
            None => end,
        };
        if let Some(idx) = find_taken_chunk(n, cid) {
            let first = (cur & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT;
            let last = ((seg_end - 1) & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT;
            for page in first..=last {
                let p_start = chunk_base + (page << TAKEN_PAGE_SHIFT);
                let p_end = p_start.saturating_add(TAKEN_PAGE_SIZE);
                if !meeting(owned, p_start, p_end).any(|r| r.2 == Owner::Taken) {
                    TAKEN_CHUNK_BITS[idx][page >> 6].fetch_and(!(1u64 << (page & 63)), Release);
                }
            }
        } else {
            overflow = true;
        }
        cur = seg_end;
    }
    if overflow {
        owned_publish_taken_overflow(owned);
    }
}

/// Returns `true` if `[at, end)` is guaranteed to overlap NO out-of-chunk
/// `Owner::Taken` buffer in [`TAKEN_OVERFLOW_SPANS`].
#[cold]
#[inline(never)]
fn taken_overflow_empty(at: usize, end: usize) -> bool {
    loop {
        let s1 = OWNED_SEQ.load(Acquire);
        if s1 & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let count = TAKEN_OVERFLOW_COUNT.load(Relaxed);
        if count > TAKEN_OVERFLOW_INLINE {
            return false;
        }
        let mut hit = false;
        for slot in TAKEN_OVERFLOW_SPANS.iter().take(count) {
            let s = slot.0.load(Relaxed);
            let e = slot.1.load(Relaxed);
            if s < end && at < e {
                hit = true;
                break;
            }
        }
        std::sync::atomic::fence(Acquire);
        if OWNED_SEQ.load(Relaxed) == s1 {
            return !hit;
        }
    }
}

/// Returns `true` if `[at, end)` is guaranteed to overlap NO `Owner::Taken`
/// buffer according to [`TAKEN_OVERFLOW_SPANS`] + the lock-free 4-chunk 64 KiB
/// page bitmaps ([`TAKEN_CHUNK_BITS`]).
#[inline]
fn taken_pages_empty(at: usize, end: usize) -> bool {
    if at >= end {
        return true;
    }
    if TAKEN_OVERFLOW_COUNT.load(Acquire) != 0 && !taken_overflow_empty(at, end) {
        return false;
    }
    let n = TAKEN_CHUNK_COUNT.load(Acquire);
    if n == 0 {
        return true;
    }
    let c0 = at >> TAKEN_CHUNK_SHIFT;
    let c1 = (end - 1) >> TAKEN_CHUNK_SHIFT;
    if c0 == c1 {
        let Some(idx) = find_taken_chunk(n, c0) else {
            return true;
        };
        let first = (at & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT;
        let last = ((end - 1) & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT;
        return chunk_bits_empty(&TAKEN_CHUNK_BITS[idx], first, last);
    }
    if c1 - c0 >= TAKEN_CHUNKS {
        return false;
    }
    for c in c0..=c1 {
        let Some(idx) = find_taken_chunk(n, c) else {
            continue;
        };
        let first = if c == c0 { (at & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT } else { 0 };
        let last = if c == c1 { ((end - 1) & TAKEN_CHUNK_MASK) >> TAKEN_PAGE_SHIFT } else { TAKEN_PAGE_PAGES - 1 };
        if !chunk_bits_empty(&TAKEN_CHUNK_BITS[idx], first, last) {
            return false;
        }
    }
    true
}

/// Lightweight seqlock read of `(OWNED_TAKEN_MIN, OWNED_TAKEN_MAX)` only,
/// skipping pool span loads for taken-only queries.
#[inline]
fn taken_bounds_snapshot() -> (usize, usize) {
    loop {
        let s1 = OWNED_SEQ.load(Acquire);
        if s1 & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let taken_min = OWNED_TAKEN_MIN.load(Relaxed);
        let taken_max = OWNED_TAKEN_MAX.load(Relaxed);
        std::sync::atomic::fence(Acquire);
        if OWNED_SEQ.load(Relaxed) == s1 {
            return (taken_min, taken_max);
        }
    }
}

#[derive(Clone, Copy)]
enum PoolCheck {
    /// `[at, end)` overlaps an inline alias-pool span (`all_inside` => wholly contained).
    Hit { all_inside: bool },
    /// No inline alias-pool span overlaps `[at, end)`.
    Miss { pool_overflow: bool, taken_min: usize, taken_max: usize },
}

/// Seqlock check of `OWNED_POOL_SPANS[..count]` + `(OWNED_TAKEN_MIN, OWNED_TAKEN_MAX)`
/// scanned directly inside the retry loop with zero stack array initialization.
#[inline]
fn pool_check_and_taken_bounds(at: usize, end: usize) -> PoolCheck {
    loop {
        let s1 = OWNED_SEQ.load(Acquire);
        if s1 & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let raw_count = OWNED_POOL_COUNT.load(Relaxed);
        let pool_overflow = raw_count > OWNED_POOL_INLINE;
        let pool_count = if pool_overflow { 0 } else { raw_count };
        let mut hit = false;
        let mut all_inside = false;
        for i in 0..pool_count {
            let s = OWNED_POOL_SPANS[i].0.load(Relaxed);
            let e = OWNED_POOL_SPANS[i].1.load(Relaxed);
            if s < end && at < e {
                hit = true;
                all_inside = s <= at && end <= e;
                break;
            }
        }
        let (taken_min, taken_max) = if hit {
            (0, 0)
        } else {
            (OWNED_TAKEN_MIN.load(Relaxed), OWNED_TAKEN_MAX.load(Relaxed))
        };
        std::sync::atomic::fence(Acquire);
        if OWNED_SEQ.load(Relaxed) == s1 {
            return if hit {
                PoolCheck::Hit { all_inside }
            } else {
                PoolCheck::Miss { pool_overflow, taken_min, taken_max }
            };
        }
    }
}

/// Publishes updated pool ranges from `owned` (must hold `OWNED.write()`).
fn owned_publish_pools(owned: &BTreeMap<usize, (usize, Owner)>) {
    let mut pools = [(0usize, 0usize); OWNED_POOL_INLINE];
    let mut count = 0usize;
    let mut overflow = false;
    for (&s, &(e, o)) in owned {
        if o == Owner::Pool {
            if count < OWNED_POOL_INLINE {
                pools[count] = (s, e);
                count += 1;
            } else {
                overflow = true;
                break;
            }
        }
    }
    let seq = OWNED_SEQ.load(Relaxed);
    OWNED_SEQ.store(seq.wrapping_add(1), Release);
    std::sync::atomic::fence(Release);
    OWNED_POOL_PLACEMENT.store(POOL_PLACEMENTS.load(Relaxed), Relaxed);
    if overflow {
        OWNED_POOL_COUNT.store(usize::MAX, Relaxed);
    } else {
        for (i, &(s, e)) in pools.iter().enumerate().take(count) {
            OWNED_POOL_SPANS[i].0.store(s, Relaxed);
            OWNED_POOL_SPANS[i].1.store(e, Relaxed);
        }
        OWNED_POOL_COUNT.store(count, Relaxed);
    }
    OWNED_SEQ.store(seq.wrapping_add(2), Release);
}

/// Publishes updated taken bounding envelope `[min, max)` (must hold `OWNED.write()`).
fn owned_publish_taken_bounds(min: usize, max: usize) {
    let seq = OWNED_SEQ.load(Relaxed);
    OWNED_SEQ.store(seq.wrapping_add(1), Release);
    std::sync::atomic::fence(Release);
    OWNED_TAKEN_MIN.store(min, Relaxed);
    OWNED_TAKEN_MAX.store(max, Relaxed);
    OWNED_SEQ.store(seq.wrapping_add(2), Release);
}

fn recompute_taken_bounds(owned: &BTreeMap<usize, (usize, Owner)>) -> (usize, usize) {
    let mut min = usize::MAX;
    let mut max = 0usize;
    for (&s, &(e, o)) in owned {
        if o == Owner::Taken {
            if s < min {
                min = s;
            }
            if e > max {
                max = e;
            }
        }
    }
    (min, max)
}
/// The frame each taken buffer was taken in, by start: said with what met
/// the buffer ([`taken_met`]). Locked after [`OWNED`], never before it.
static TAKEN_FRAME: std::sync::Mutex<BTreeMap<usize, u64>> = std::sync::Mutex::new(BTreeMap::new());

/// The taken buffers sharing a byte with `[at, at + len)`, for a log line:
/// of each its start, its length and the frame it was taken in.
fn taken_met(at: usize, len: usize) -> String {
    let end = at.saturating_add(len.max(1));
    let owned = owned_map();
    let frames = TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let mut met: Vec<String> = meeting(&owned, at, end)
        .filter(|r| r.2 == Owner::Taken)
        .map(|r| match frames.get(&r.0) {
            Some(frame) => format!("{:#x}+{:#x} taken in frame {frame}", r.0, r.1 - r.0),
            None => format!("{:#x}+{:#x}", r.0, r.1 - r.0),
        })
        .collect();
    met.reverse();
    met.join(", ")
}

/// How many of a kind of read of bytes the GPU does not keep in title
/// memory are said one by one ([`stale_read`], [`window_over_taken`]);
/// after them, each one that doubles the count.
const SAID_EACH: u64 = 16;

fn owned_map() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, (usize, Owner)>> {
    OWNED.read().unwrap_or_else(|e| e.into_inner())
}

/// The ranges of `map` sharing a byte with `[at, end)`, highest first.
fn meeting(map: &BTreeMap<usize, (usize, Owner)>, at: usize, end: usize) -> impl Iterator<Item = (usize, usize, Owner)> + '_ {
    map.range(..end).rev().take_while(move |(_, v)| v.0 > at).map(|(&s, &(e, o))| (s, e, o))
}

/// How the title reserves its write-combined heap: `XMemVirtualAlloc(0,
/// size, MEM_COMMIT | MEM_RESERVE | 2 MiB pages, 0x283, 0x2404)` (memtype
/// 2, RVA 0x01E1_D4D6 / `rvadb::gpu::XMEM_WC_HEAP_ALLOC_SITE_RVA`, its only call; `xmem_alloc_from_wc_heap` allocates from
/// it). Of the title's 23 calls of `XMemVirtualAlloc` no other passes these
/// three: the coherent heaps pass 0x183 and 0x22004, the nocache arena 64
/// KiB pages and 0x42404, the depth targets' private allocations 0x2004,
/// the alias pool 64 KiB pages and 0x23. CPU write-combined, GPU
/// read-write memory that the title's buffers with cpu_kind 0/1 are
/// allocated from (`crate::wcheap`).
const WC_HEAP: (u32, u64, u32) = (0x2000_3000, 0x283, 0x2404);

/// Lock-free append-only table of `[base, end)` ranges.
///
/// The title reserves only a handful of heaps (one write-combined, a few
/// coherent and committed) and keeps them for the whole run. Up to `INLINE`
/// ranges live in atomic `(base, end)` slots published by a single `Release`
/// store to `count`, so hot queries (`in_wc_heap`, `meets_wc_heap`,
/// `in_coherent`, `in_committed_heap`) take zero locks and zero atomic RMWs.
/// Any further ranges spill into `overflow`.
struct RangeSet<const INLINE: usize> {
    count: AtomicUsize,
    slots: [(AtomicUsize, AtomicUsize); INLINE],
    overflow: RwLock<Vec<(usize, usize)>>,
}

impl<const INLINE: usize> RangeSet<INLINE> {
    const fn new() -> Self {
        Self {
            count: AtomicUsize::new(0),
            slots: [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; INLINE],
            overflow: RwLock::new(Vec::new()),
        }
    }

    /// Inserts `[base, base + len)` unless an existing range already covers it.
    /// Returns `true` if a new entry was added.
    fn add(&self, base: usize, len: usize) -> bool {
        let end = base.saturating_add(len);
        let mut overflow = self.overflow.write().unwrap_or_else(|e| e.into_inner());
        let count = self.count.load(Relaxed);
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= base && end <= e {
                return false;
            }
        }
        if overflow.iter().any(|&(b, e)| b <= base && end <= e) {
            return false;
        }
        if count < INLINE {
            self.slots[count].0.store(base, Relaxed);
            self.slots[count].1.store(end, Relaxed);
            self.count.store(count + 1, Release);
        } else {
            overflow.push((base, end));
            self.count.store(count + 1, Release);
        }
        true
    }

    /// Removes any stored range overlapping `[base, base + len)` when a top-level
    /// reservation is freed so VAS scanners (`drivercache`) never skip reused VA.
    fn remove_overlapping(&self, base: usize, len: usize) {
        let end = base.saturating_add(len);
        if end <= base {
            return;
        }
        let mut overflow = self.overflow.write().unwrap_or_else(|e| e.into_inner());
        let count = self.count.load(Relaxed);
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b < end && base < e {
                self.slots[i].0.store(0, Relaxed);
                self.slots[i].1.store(0, Relaxed);
            }
        }
        overflow.retain(|&(b, e)| !(b < end && base < e));
    }

    /// Whether all of `[at, at + len)` lies inside one range; `len == 0` asks
    /// about the single byte at `at`.
    #[inline]
    fn contains(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= at && end <= e {
                return true;
            }
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b <= at && end <= e)
    }

    /// If `at` lies inside any stored `[b, e)`, returns the highest `e`
    /// covering `at` so VAS scanners can skip permanent reservations in O(1).
    #[inline]
    fn end_at(&self, at: usize) -> Option<usize> {
        let count = self.count.load(Acquire);
        if count == 0 {
            return None;
        }
        let mut best: Option<usize> = None;
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b <= at && at < e {
                best = Some(best.map_or(e, |cur| cur.max(e)));
            }
        }
        if count > INLINE {
            for &(b, e) in self.overflow.read().unwrap_or_else(|e| e.into_inner()).iter() {
                if b <= at && at < e {
                    best = Some(best.map_or(e, |cur| cur.max(e)));
                }
            }
        }
        best
    }

    /// Whether any byte of `[at, at + len)` lies inside a range; `len == 0`
    /// asks about the single byte at `at`.
    #[inline]
    fn meets(&self, at: usize, len: usize) -> bool {
        let count = self.count.load(Acquire);
        if count == 0 {
            return false;
        }
        let end = at.saturating_add(len.max(1));
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b < end && at < e {
                return true;
            }
        }
        if count <= INLINE {
            return false;
        }
        self.overflow
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(b, e)| b < end && at < e)
    }

    #[cfg(feature = "diagnostics")]
    fn parts(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let count = self.count.load(Acquire);
        if count == 0 || from >= to {
            return Vec::new();
        }
        let mut parts = Vec::new();
        let inline = count.min(INLINE);
        for i in 0..inline {
            let b = self.slots[i].0.load(Relaxed);
            let e = self.slots[i].1.load(Relaxed);
            if b < to && from < e {
                parts.push((from.max(b), to.min(e)));
            }
        }
        if count > INLINE {
            for &(b, e) in self.overflow.read().unwrap_or_else(|e| e.into_inner()).iter() {
                if b < to && from < e {
                    parts.push((from.max(b), to.min(e)));
                }
            }
        }
        parts.sort_unstable();
        parts
    }
}

/// Inline capacity for [`WC_HEAPS`], [`COHERENT`] and [`COMMITTED`].
/// Sized to hold all top-level committed `XMemVirtualAlloc` heaps lock-free
/// without spilling into the `RwLock` overflow path.
const HEAP_INLINE: usize = 16;

/// The write-combined heap's reservations.
static WC_HEAPS: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in the write-combined heap's
/// reservation; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.contains(at, len)
}

/// Whether any of `[at, at + len)` lies in the write-combined heap.
#[inline]
pub(crate) fn meets_wc_heap(at: usize, len: usize) -> bool {
    WC_HEAPS.meets(at, len)
}

/// The parts of `[from, to)` in the write-combined heap, in order.
#[cfg(feature = "diagnostics")]
pub(crate) fn wc_heap_parts(from: usize, to: usize) -> Vec<(usize, usize)> {
    WC_HEAPS.parts(from, to)
}

/// Whether these arguments of `XMemVirtualAlloc` are the write-combined
/// heap's ([`WC_HEAP`]).
pub(crate) fn is_wc_heap(kind: u32, flags: u64, protect: u32) -> bool {
    (kind, flags, protect) == WC_HEAP
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is the write-combined heap's.
fn wc_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32) {
    if (kind, flags, protect) != WC_HEAP {
        return;
    }
    if !WC_HEAPS.add(base, len) {
        return;
    }
    tracing::debug!(
        base = format_args!("{base:#x}"),
        len = format_args!("{len:#x}"),
        "write-combined heap: its reservation (its buffers' final ranges)"
    );
}

/// The console's "GPU coherent" label in a reservation's protection. The
/// title's coherent heaps (memtypes 0, 4 and 5, its general heap) are made
/// with flags 0x183 and protection 0x22004; buffers with cpu_kind 2 or 3
/// are allocated from them.
const GPU_COHERENT: u32 = 0x2_0000;

/// The reservations whose protection carries [`GPU_COHERENT`].
static COHERENT: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// coherent; a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn in_coherent(at: usize, len: usize) -> bool {
    COHERENT.contains(at, len)
}

/// A reservation of `[base, base + len)` with protection `protect`: noted
/// if it is labelled GPU coherent.
fn coherent(base: usize, len: usize, protect: u32) {
    if protect & GPU_COHERENT == 0 {
        return;
    }
    COHERENT.add(base, len);
}

/// The title's heaps committed at their reservation: the write-combined
/// heap and the coherent heaps, each made by one call that reserves and
/// commits it read-write (memtype 2,
/// and memtypes 0, 4 and 5, "commit 2 MB"). The runtime answers such a call
/// with plain committed memory and maps no view into it, the title has no
/// call that changes a protection, and it frees them only as it ends: their
/// bytes are readable for the run (`crate::safecopy::read`). The
/// write-combined heap committed as it is used (`crate::wcdemand`) stays
/// one of them: a read outside a live allocation commits its page.
static COMMITTED: RangeSet<HEAP_INLINE> = RangeSet::new();

/// Every top-level title reservation (`XMemVirtualAlloc`, including AWE /
/// placeholder pools), so O(1) bounds checks (`rt::committed_array_cap`) never
/// call `VirtualQuery` on an AWE VAD (`ntoskrnl!MiGetPageProtection` /
/// `MiPureAweVad`, which walked millions of PTEs under the kernel VAD lock).
static ALL_RESERVED: RangeSet<64> = RangeSet::new();

/// If `at` lies inside any tracked title reservation, returns the end of that
/// reservation in O(1) without calling `VirtualQuery`.
#[inline]
pub(crate) fn reserved_end(at: usize) -> Option<usize> {
    ALL_RESERVED.end_at(at)
}

/// Whether all of `[at, at + len)` lies in one of the title's heaps
/// committed at their reservation; a `len` of 0 asks about the byte at
/// `at`.
#[inline]
pub(crate) fn in_committed_heap(at: usize, len: usize) -> bool {
    COMMITTED.contains(at, len)
}

/// If `at` lies inside one of the title's permanent committed heaps, returns
/// the end of that heap reservation so VAS scanners (`drivercache`) skip it in
/// O(1) without calling `VirtualQuery` (`ntoskrnl!MiGetPageProtection`).
#[inline]
pub(crate) fn committed_heap_end(at: usize) -> Option<usize> {
    COMMITTED.end_at(at)
}

/// A reservation of `[base, base + len)` with these arguments: noted if it
/// is a top-level `XMemVirtualAlloc` heap committed readable and writable
/// without `PAGE_GUARD` (the write-combined heap, coherent heaps, and other
/// plain committed graphics/video heaps).
fn committed_heap(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_READWRITE: u32 = 4;
    const HOST_PROTECTION: u32 = 0x1ff;
    // Reject placeholder/split reservations, sub-allocations (`title_placed`),
    // non-committed reservations, and anything with `PAGE_GUARD` or non-RW protection.
    if title_placed || kind & MEM_COMMIT == 0 || protect & HOST_PROTECTION != PAGE_READWRITE {
        return;
    }
    let _ = flags;
    COMMITTED.add(base, len);
}

/// Whether all of `[at, at + len)` is memory the GPU owns, and whether any of
/// `[at, at + len)` is memory the GPU owns, computed in one seqlock snapshot +
/// interval lookup (`draw::table_constants`).
#[inline]
pub(crate) fn ownership(at: usize, len: usize) -> (bool, bool) {
    if !ANY_OWNED.load(Acquire) {
        return (false, false);
    }
    let end = at.saturating_add(len.max(1));
    match pool_check_and_taken_bounds(at, end) {
        PoolCheck::Hit { all_inside } => (all_inside, true),
        PoolCheck::Miss { pool_overflow, taken_min, taken_max } => {
            if !pool_overflow && (end <= taken_min || at >= taken_max || taken_pages_empty(at, end)) {
                return (false, false);
            }
            ownership_slow(at, end)
        }
    }
}

/// Whether all of `[at, at + len)` is memory the GPU owns;
/// a `len` of 0 asks about the byte at `at`.
#[inline]
pub(crate) fn owned(at: usize, len: usize) -> bool {
    if !ANY_OWNED.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    match pool_check_and_taken_bounds(at, end) {
        PoolCheck::Hit { all_inside } => all_inside,
        PoolCheck::Miss { pool_overflow, taken_min, taken_max } => {
            if !pool_overflow && (end <= taken_min || at >= taken_max || taken_pages_empty(at, end)) {
                return false;
            }
            owned_slow(at, end)
        }
    }
}

const OWNED_TLS_SETS: usize = 64;
const OWNED_TLS_MASK: usize = OWNED_TLS_SETS - 1;
const OWNED_ENTRY_EMPTY: u8 = 0;
/// Unowned gap `[start, end)` containing no `OWNED` entry at all.
const OWNED_ENTRY_GAP: u8 = 1;
/// Contiguous `OWNED` entry `[start, end)` (`owner == 0` Pool, `1` Taken).
const OWNED_ENTRY_SPAN: u8 = 2;

#[derive(Clone, Copy)]
struct OwnedTlsWay {
    epoch: u64,
    kind: u8,
    owner: u8,
    start: usize,
    end: usize,
}

impl OwnedTlsWay {
    const EMPTY: Self = Self {
        epoch: u64::MAX,
        kind: OWNED_ENTRY_EMPTY,
        owner: 0,
        start: 0,
        end: 0,
    };
}

struct OwnedTlsCache {
    /// 64 sets x 2 ways (64 bytes per set = 1 cache line), indexed by `(at >> 12) & 63`.
    sets: [[OwnedTlsWay; 2]; OWNED_TLS_SETS],
    /// 1-bit LRU victim way (`0` or `1`) per set.
    lru: u64,
}

impl OwnedTlsCache {
    const fn new() -> Self {
        Self {
            sets: [[OwnedTlsWay::EMPTY; 2]; OWNED_TLS_SETS],
            lru: 0,
        }
    }
}

thread_local! {
    /// Per-thread O(1) 64-set x 2-way (128-entry) 4 KiB-page-indexed interval cache
    /// for `OWNED` slow-path queries (caching both whole owned spans and maximal
    /// unowned gaps), invalidated lock-free in O(1) via per-way `epoch != OWNED_GEN`.
    static OWNED_TLS: std::cell::UnsafeCell<OwnedTlsCache> = const {
        std::cell::UnsafeCell::new(OwnedTlsCache::new())
    };
}

#[inline]
fn owned_tls_store(at: usize, way: OwnedTlsWay) {
    let set = (at >> 12) & OWNED_TLS_MASK;
    let bit = 1u64 << set;
    OWNED_TLS.with(|cell| {
        // SAFETY: thread-local cell accessed only inside non-reentrant leaf helpers.
        let c = unsafe { &mut *cell.get() };
        let ways = &mut c.sets[set];
        for (i, w) in ways.iter().enumerate() {
            if w.epoch == way.epoch
                && w.kind == way.kind
                && w.owner == way.owner
                && w.start == way.start
                && w.end == way.end
            {
                if i == 0 {
                    c.lru |= bit;
                } else {
                    c.lru &= !bit;
                }
                return;
            }
        }
        let victim = if ways[0].epoch != way.epoch {
            0
        } else if ways[1].epoch != way.epoch {
            1
        } else {
            usize::from((c.lru & bit) != 0)
        };
        ways[victim] = way;
        if victim == 0 {
            c.lru |= bit;
        } else {
            c.lru &= !bit;
        }
    });
}

#[inline]
fn owned_tls_ownership(at: usize, end: usize) -> Option<(bool, bool)> {
    let g = OWNED_GEN.load(Acquire);
    let set = (at >> 12) & OWNED_TLS_MASK;
    let bit = 1u64 << set;
    OWNED_TLS.with(|cell| {
        // SAFETY: thread-local cell accessed only inside non-reentrant leaf helpers.
        let c = unsafe { &mut *cell.get() };
        for i in 0..2 {
            let w = c.sets[set][i];
            if w.epoch != g {
                continue;
            }
            match w.kind {
                OWNED_ENTRY_GAP if w.start <= at && end <= w.end => {
                    if i == 0 {
                        c.lru |= bit;
                    } else {
                        c.lru &= !bit;
                    }
                    return Some((false, false));
                }
                OWNED_ENTRY_SPAN if w.start < end && at < w.end => {
                    if i == 0 {
                        c.lru |= bit;
                    } else {
                        c.lru &= !bit;
                    }
                    return Some((w.start <= at && end <= w.end, true));
                }
                _ => {}
            }
        }
        None
    })
}

#[inline]
fn owned_tls_touches_taken(at: usize, end: usize) -> Option<bool> {
    let g = OWNED_GEN.load(Acquire);
    let set = (at >> 12) & OWNED_TLS_MASK;
    let bit = 1u64 << set;
    OWNED_TLS.with(|cell| {
        // SAFETY: thread-local cell accessed only inside non-reentrant leaf helpers.
        let c = unsafe { &mut *cell.get() };
        for i in 0..2 {
            let w = c.sets[set][i];
            if w.epoch != g {
                continue;
            }
            match w.kind {
                OWNED_ENTRY_GAP if w.start <= at && end <= w.end => {
                    if i == 0 {
                        c.lru |= bit;
                    } else {
                        c.lru &= !bit;
                    }
                    return Some(false);
                }
                OWNED_ENTRY_SPAN if w.owner == 1 && w.start < end && at < w.end => {
                    if i == 0 {
                        c.lru |= bit;
                    } else {
                        c.lru &= !bit;
                    }
                    return Some(true);
                }
                OWNED_ENTRY_SPAN if w.owner == 0 && w.start <= at && end <= w.end => {
                    if i == 0 {
                        c.lru |= bit;
                    } else {
                        c.lru &= !bit;
                    }
                    return Some(false);
                }
                _ => {}
            }
        }
        None
    })
}

#[inline]
fn owned_tls_in_taken(at: usize, end: usize) -> Option<bool> {
    let g = OWNED_GEN.load(Acquire);
    let set = (at >> 12) & OWNED_TLS_MASK;
    let bit = 1u64 << set;
    OWNED_TLS.with(|cell| {
        // SAFETY: thread-local cell accessed only inside non-reentrant leaf helpers.
        let c = unsafe { &mut *cell.get() };
        for i in 0..2 {
            let w = c.sets[set][i];
            if w.epoch != g {
                continue;
            }
            match w.kind {
                OWNED_ENTRY_GAP if w.start <= at && end <= w.end => {
                    if i == 0 {
                        c.lru |= bit;
                    } else {
                        c.lru &= !bit;
                    }
                    return Some(false);
                }
                OWNED_ENTRY_SPAN if w.start < end && at < w.end => {
                    if i == 0 {
                        c.lru |= bit;
                    } else {
                        c.lru &= !bit;
                    }
                    return Some(w.owner == 1 && w.start <= at && end <= w.end);
                }
                _ => {}
            }
        }
        None
    })
}

#[inline]
fn owner_tag(owner: Owner) -> u8 {
    u8::from(owner == Owner::Taken)
}

#[cold]
#[inline(never)]
fn ownership_slow(at: usize, end: usize) -> (bool, bool) {
    if let Some(hit) = owned_tls_ownership(at, end) {
        return hit;
    }
    let map = owned_map();
    let g = OWNED_GEN.load(Relaxed);
    let prev = map.range(..=at).next_back();
    if let Some((&s, &(e, o))) = prev
        && e > at
    {
        let res = (end <= e, true);
        drop(map);
        owned_tls_store(
            at,
            OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_SPAN, owner: owner_tag(o), start: s, end: e },
        );
        return res;
    }
    let gap_lo = prev.map_or(0, |(_, &(e, _))| e);
    let next = map.range(at..).next();
    let (res, entry) = match next {
        Some((&ns, &(ne, no))) if ns < end => (
            (false, true),
            OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_SPAN, owner: owner_tag(no), start: ns, end: ne },
        ),
        Some((&ns, _)) => (
            (false, false),
            OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_GAP, owner: 0, start: gap_lo, end: ns },
        ),
        None => (
            (false, false),
            OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_GAP, owner: 0, start: gap_lo, end: usize::MAX },
        ),
    };
    drop(map);
    owned_tls_store(at, entry);
    res
}

#[cold]
#[inline(never)]
fn owned_slow(at: usize, end: usize) -> bool {
    ownership_slow(at, end).0
}

/// Whether any of `[at, at + len)` is memory the GPU owns.
#[inline]
pub(crate) fn touches_owned(at: usize, len: usize) -> bool {
    if !ANY_OWNED.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    match pool_check_and_taken_bounds(at, end) {
        PoolCheck::Hit { .. } => true,
        PoolCheck::Miss { pool_overflow, taken_min, taken_max } => {
            if !pool_overflow && (end <= taken_min || at >= taken_max || taken_pages_empty(at, end)) {
                return false;
            }
            touches_owned_slow(at, end)
        }
    }
}

#[cold]
#[inline(never)]
fn touches_owned_slow(at: usize, end: usize) -> bool {
    ownership_slow(at, end).1
}

/// Whether any of `[at, at + len)` lies in a taken buffer
/// (`crate::wcheap`): a read of title memory there reads bytes the GPU no
/// longer keeps in it. One atomic load while no buffer is taken.
#[inline]
pub(crate) fn touches_taken(at: usize, len: usize) -> bool {
    if !ANY_TAKEN.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    let (taken_min, taken_max) = taken_bounds_snapshot();
    if end <= taken_min || at >= taken_max || taken_pages_empty(at, end) {
        return false;
    }
    touches_taken_slow(at, end)
}

#[cold]
#[inline(never)]
fn touches_taken_slow(at: usize, end: usize) -> bool {
    if let Some(hit) = owned_tls_touches_taken(at, end) {
        return hit;
    }
    let map = owned_map();
    let g = OWNED_GEN.load(Relaxed);
    let mut found_taken: Option<(usize, usize)> = None;
    let mut any_owned = false;
    let mut covering_pool: Option<(usize, usize)> = None;
    for (s, e, o) in meeting(&map, at, end) {
        any_owned = true;
        if o == Owner::Taken {
            found_taken = Some((s, e));
            break;
        }
        if s <= at && end <= e {
            covering_pool = Some((s, e));
        }
    }
    let cache_entry = if let Some((s, e)) = found_taken {
        Some(OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_SPAN, owner: 1, start: s, end: e })
    } else if let Some((s, e)) = covering_pool {
        Some(OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_SPAN, owner: 0, start: s, end: e })
    } else if !any_owned {
        let gap_lo = map.range(..=at).next_back().map_or(0, |(_, &(e, _))| e);
        let gap_hi = map.range(at..).next().map_or(usize::MAX, |(&s, _)| s);
        Some(OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_GAP, owner: 0, start: gap_lo, end: gap_hi })
    } else {
        None
    };
    drop(map);
    if let Some(entry) = cache_entry {
        owned_tls_store(at, entry);
    }
    found_taken.is_some()
}

/// Whether all of `[at, at + len)` lies in one taken buffer.
#[inline]
pub(crate) fn in_taken(at: usize, len: usize) -> bool {
    if !ANY_TAKEN.load(Acquire) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    let (taken_min, taken_max) = taken_bounds_snapshot();
    if end <= taken_min || at >= taken_max || taken_pages_empty(at, end) {
        return false;
    }
    in_taken_slow(at, end)
}

#[cold]
#[inline(never)]
fn in_taken_slow(at: usize, end: usize) -> bool {
    if let Some(hit) = owned_tls_in_taken(at, end) {
        return hit;
    }
    let map = owned_map();
    let g = OWNED_GEN.load(Relaxed);
    let prev = map.range(..=at).next_back();
    if let Some((&s, &(e, o))) = prev
        && e > at
    {
        let res = end <= e && o == Owner::Taken;
        drop(map);
        owned_tls_store(
            at,
            OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_SPAN, owner: owner_tag(o), start: s, end: e },
        );
        return res;
    }
    let gap_lo = prev.map_or(0, |(_, &(e, _))| e);
    let next = map.range(at..).next();
    let entry = match next {
        Some((&ns, &(ne, no))) if ns < end => {
            OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_SPAN, owner: owner_tag(no), start: ns, end: ne }
        }
        Some((&ns, _)) => OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_GAP, owner: 0, start: gap_lo, end: ns },
        None => OwnedTlsWay { epoch: g, kind: OWNED_ENTRY_GAP, owner: 0, start: gap_lo, end: usize::MAX },
    };
    drop(map);
    owned_tls_store(at, entry);
    false
}

/// Taken-buffer sub-ranges intersecting `[from, to)`, clipped to `[from, to)`,
/// highest first. Lock-free and without allocating when no taken buffer meets
/// `[from, to)` (gated by `ANY_TAKEN` and the 64 KiB `TAKEN_CHUNK_BITS` bitmaps).
pub(crate) fn taken_in(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to || !ANY_TAKEN.load(Acquire) {
        return Vec::new();
    }
    let (taken_min, taken_max) = taken_bounds_snapshot();
    if to <= taken_min || from >= taken_max || taken_pages_empty(from, to) {
        return Vec::new();
    }
    taken_in_slow(from, to)
}

/// The parts of `[at, at + len)` inside taken buffers, as `(start, end)`,
/// lowest first. Lock-free and allocation-free when no taken buffer meets
/// `[at, at + len)` (`18-larpcity-neo 5745f291`).
pub(crate) fn taken_parts(at: usize, len: usize) -> Vec<(usize, usize)> {
    if len == 0 || !ANY_TAKEN.load(Acquire) {
        return Vec::new();
    }
    let end = at.saturating_add(len);
    if end <= at {
        return Vec::new();
    }
    let (taken_min, taken_max) = taken_bounds_snapshot();
    if end <= taken_min || at >= taken_max || taken_pages_empty(at, end) {
        return Vec::new();
    }
    let mut out = taken_in_slow(at, end);
    out.reverse();
    debug_assert!(out.windows(2).all(|w| w[0].1 <= w[1].0));
    out
}

/// Held shared by copy merges ([`TakesHeld`]), exclusively by [`take`].
/// Lock order: `TAKES_GATE` is ALWAYS acquired before `OWNED` (and before
/// `TAKEN_FRAME`). Never call [`take`] while holding [`TakesHeld`] on the
/// same thread.
static TAKES_GATE: RwLock<()> = RwLock::new(());
thread_local! {
    static TAKES_HELD_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static TAKES_HELD_GUARD: std::cell::RefCell<Option<std::sync::RwLockReadGuard<'static, ()>>> =
        const { std::cell::RefCell::new(None) };
}

/// RAII guard preventing [`take`] from running between a copy merge's
/// [`taken_parts`] check and its stores into title memory
/// (`18-larpcity-neo 410f1bd9`). Nested holds on one thread are coalesced so a
/// waiting writer cannot deadlock a reentrant SRWLock reader.
pub(crate) struct TakesHeld(std::marker::PhantomData<*const ()>);

impl TakesHeld {
    #[inline]
    pub(crate) fn new() -> Self {
        TAKES_HELD_DEPTH.with(|depth| {
            let cur = depth.get();
            if cur == 0 {
                let guard = TAKES_GATE.read().unwrap_or_else(|e| e.into_inner());
                TAKES_HELD_GUARD.with(|slot| {
                    *slot.borrow_mut() = Some(guard);
                });
            }
            depth.set(cur.checked_add(1).expect("TakesHeld depth overflow"));
        });
        Self(std::marker::PhantomData)
    }
}

impl Drop for TakesHeld {
    #[inline]
    fn drop(&mut self) {
        TAKES_HELD_DEPTH.with(|depth| {
            let next = depth.get().saturating_sub(1);
            depth.set(next);
            if next == 0 {
                let guard = TAKES_HELD_GUARD.with(|slot| slot.borrow_mut().take());
                drop(guard);
            }
        });
    }
}

#[cold]
#[inline(never)]
fn taken_in_slow(from: usize, to: usize) -> Vec<(usize, usize)> {
    meeting(&owned_map(), from, to)
        .filter(|r| r.2 == Owner::Taken)
        .map(|(s, e, _)| (s.max(from), e.min(to)))
        .collect()
}

/// Clamps candidate loose window `[start, start + len)` to the maximal gap
/// inside it containing `[address, end)` that overlaps no `Owner::Taken` range.
/// Returns `None` if `[address, end)` itself touches a taken buffer.
fn clamp_in_map(
    owned: &BTreeMap<usize, (usize, Owner)>,
    address: usize,
    end: usize,
    start: usize,
    len: usize,
) -> Option<(usize, usize)> {
    if address >= end {
        return None;
    }
    let win_end = start.saturating_add(len);
    if meeting(owned, address, end).any(|r| r.2 == Owner::Taken) {
        return None;
    }
    // The ranges do not overlap, so walking down from the ask their ends
    // fall: the first taken one ending above the window's start bounds the
    // gap, and one ending at or below it ends the walk.
    let mut gap_lo = start;
    for (_, &(e, o)) in owned.range(..address).rev() {
        if e <= gap_lo {
            break;
        }
        if o == Owner::Taken && e <= address {
            gap_lo = e;
            break;
        }
    }
    let mut gap_hi = win_end;
    for (&s, &(_, o)) in owned.range(end..win_end) {
        if o == Owner::Taken {
            gap_hi = s;
            break;
        }
    }
    if gap_lo > address || gap_hi < end {
        return None;
    }
    for align in [64usize << 10, 4usize << 10] {
        // A gap that starts within `align` of the top of the address space
        // has no aligned start: that alignment is passed over.
        let Some(a_lo) = gap_lo.checked_add(align - 1).map(|a| a & !(align - 1)) else {
            continue;
        };
        let a_hi = gap_hi & !(align - 1);
        if a_lo <= address && a_hi >= end && a_hi > a_lo {
            return Some((a_lo, a_hi - a_lo));
        }
    }
    Some((gap_lo, gap_hi - gap_lo))
}

/// The loose window `[start, start + len)` for the ask `[address, end)`,
/// clamped clear of taken buffers where it can be ([`clamp_in_map`]), and
/// whether the result still meets one (only when the ask itself does).
/// Both from one read of the map, so a buffer taken meanwhile cannot make
/// a window clamped clear of the old map count as over a taken one.
pub(crate) fn window_clear_of_taken(address: usize, end: usize, start: usize, len: usize) -> (usize, usize, bool) {
    if !touches_taken(start, len) {
        return (start, len, false);
    }
    let owned = owned_map();
    if !meeting(&owned, start, start.saturating_add(len)).any(|r| r.2 == Owner::Taken) {
        return (start, len, false);
    }
    match clamp_in_map(&owned, address, end, start, len) {
        Some((s, l)) => (s, l, false),
        None => (start, len, true),
    }
}

/// The starts of the taken buffers sharing a byte with `[at, at + len)`.
pub(crate) fn taken_meeting(at: usize, len: usize) -> Vec<usize> {
    if !ANY_TAKEN.load(Acquire) {
        return Vec::new();
    }
    let end = at.saturating_add(len.max(1));
    let (taken_min, taken_max) = taken_bounds_snapshot();
    if end <= taken_min || at >= taken_max || taken_pages_empty(at, end) {
        return Vec::new();
    }
    meeting(&owned_map(), at, end).filter(|r| r.2 == Owner::Taken).map(|r| r.0).collect()
}

/// The buffer at `[start, start + len)` of the write-combined heap is the
/// GPU's from now on (`crate::wcheap`). False, and nothing changes, if any
/// of it is the GPU's already. Waits while any [`TakesHeld`] is active.
pub(crate) fn take(start: usize, len: usize) -> bool {
    let Some(end) = start.checked_add(len).filter(|_| len > 0) else { return false };
    debug_assert_eq!(
        TAKES_HELD_DEPTH.with(std::cell::Cell::get),
        0,
        "regions::take must never be called while TakesHeld is held on the same thread"
    );
    let _takes_gate = TAKES_GATE.write().unwrap_or_else(|e| e.into_inner());
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    if meeting(&owned, start, end).next().is_some() {
        return false;
    }
    owned.insert(start, (end, Owner::Taken));
    taken_pages_add(&owned, start, end);
    let prev_min = OWNED_TAKEN_MIN.load(Relaxed);
    let prev_max = OWNED_TAKEN_MAX.load(Relaxed);
    let new_min = prev_min.min(start);
    let new_max = prev_max.max(end);
    if new_min != prev_min || new_max != prev_max {
        owned_publish_taken_bounds(new_min, new_max);
    }
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).insert(start, crate::frame::current());
    TAKEN_NOW[0].fetch_add(1, Relaxed);
    TAKEN_NOW[1].fetch_add(len as u64, Relaxed);
    ANY_OWNED.store(true, Release);
    ANY_TAKEN.store(true, Release);
    OWNED_GEN.fetch_add(1, Release);
    true
}

/// The taken buffer at `start` is no longer the GPU's (its release, or a
/// creation that failed). Returns the exclusive end of the released range (`#5071`).
pub(crate) fn untake(start: usize) -> Option<usize> {
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    let &(end, Owner::Taken) = owned.get(&start)? else { return None };
    owned.remove(&start);
    taken_pages_remove(&owned, start, end);
    let prev_min = OWNED_TAKEN_MIN.load(Relaxed);
    let prev_max = OWNED_TAKEN_MAX.load(Relaxed);
    if start == prev_min || end == prev_max {
        let (new_min, new_max) = recompute_taken_bounds(&owned);
        owned_publish_taken_bounds(new_min, new_max);
    }
    TAKEN_FRAME.lock().unwrap_or_else(|e| e.into_inner()).remove(&start);
    let left = TAKEN_NOW[0].fetch_sub(1, Relaxed) - 1;
    TAKEN_NOW[1].fetch_sub((end - start) as u64, Relaxed);
    ANY_OWNED.store(!owned.is_empty(), Release);
    if left == 0 {
        ANY_TAKEN.store(false, Release);
    }
    OWNED_GEN.fetch_add(1, Release);
    Some(end)
}

/// Taken buffers now and their bytes.
pub(crate) fn taken_now() -> [u64; 2] {
    std::array::from_fn(|i| TAKEN_NOW[i].load(Relaxed))
}

/// The alias pool's reservations now: (start, end).
pub(crate) fn pool_ranges() -> Vec<(usize, usize)> {
    owned_map().iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&s, v)| (s, v.0)).collect()
}

/// The alias pool's reservations the title has made ([`own`]): one for each
/// time it places the pool, the first and at every frame reset.
static POOL_PLACEMENTS: AtomicU64 = AtomicU64::new(0);
/// Bumped whenever the alias pool is placed or a pool reservation is cut by
/// another reservation, so `poolheap::replaced_due` observes cuts without a
/// new placement (`01-vodka 658fe2e`).
static POOL_GEN: AtomicU64 = AtomicU64::new(0);

/// How many times the title has reserved its alias pool: a reservation at
/// addresses an earlier one had is another placement, with other pages
/// under them.
pub(crate) fn pool_placements() -> u64 {
    POOL_PLACEMENTS.load(Relaxed)
}

/// Monotonic generation bumped on every alias-pool placement or cut.
pub(crate) fn pool_generation() -> u64 {
    POOL_GEN.load(Acquire)
}

/// Atomically returns the alias pool's placement counter paired with the
/// reservation containing `address` (`01-vodka 658fe2e`).
#[inline]
pub(crate) fn pool_at(address: usize) -> Option<(u64, (usize, usize))> {
    if !ANY_OWNED.load(Acquire) {
        return None;
    }
    loop {
        let s1 = OWNED_SEQ.load(Acquire);
        if s1 & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let placement = OWNED_POOL_PLACEMENT.load(Relaxed);
        let raw_count = OWNED_POOL_COUNT.load(Relaxed);
        let pool_overflow = raw_count > OWNED_POOL_INLINE;
        let pool_count = if pool_overflow { 0 } else { raw_count };
        let mut found = None;
        for i in 0..pool_count {
            let s = OWNED_POOL_SPANS[i].0.load(Relaxed);
            let e = OWNED_POOL_SPANS[i].1.load(Relaxed);
            if s <= address && address < e {
                found = Some((s, e));
                break;
            }
        }
        std::sync::atomic::fence(Acquire);
        if OWNED_SEQ.load(Relaxed) == s1 {
            if let Some(range) = found {
                return Some((placement, range));
            }
            if !pool_overflow {
                return None;
            }
            break;
        }
    }
    pool_in(&owned_map(), address)
}

fn pool_in(owned: &BTreeMap<usize, (usize, Owner)>, address: usize) -> Option<(u64, (usize, usize))> {
    let placement = POOL_PLACEMENTS.load(Relaxed);
    owned
        .range(..=address)
        .next_back()
        .filter(|(_, v)| v.1 == Owner::Pool && address < v.0)
        .map(|(&s, v)| (placement, (s, v.0)))
}

/// Runs `f` while `range` still belongs to alias-pool `placement` ([`pool_at`]).
/// Holds `OWNED.read()` so [`own`] cannot replace or cut the pool mid-call;
/// `f` must neither block nor call back into `regions` lock-acquiring helpers.
pub(crate) fn while_placed<T>(
    range: (usize, usize),
    placement: u64,
    f: impl FnOnce() -> T,
) -> Option<T> {
    let owned = owned_map();
    (pool_in(&owned, range.0) == Some((placement, range))).then(f)
}

/// Atomically returns the current alias-pool placement and all remaining pool
/// reservations belonging to it, including fragments after cuts.
pub(crate) fn pool_snapshot() -> (u64, Vec<(usize, usize)>) {
    let owned = owned_map();
    let placement = POOL_PLACEMENTS.load(Relaxed);
    let ranges = owned.iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&s, v)| (s, v.0)).collect();
    (placement, ranges)
}

/// The alias pool's reservation that holds `address`.
#[inline]
pub(crate) fn pool_range_of(address: usize) -> Option<(usize, usize)> {
    pool_at(address).map(|(_, range)| range)
}

/// The pages of title memory in `[from, to)` that show a physical page now,
/// in address order, each with that page's name ([`MappedPages`]). `None`
/// where `larp_hle` cannot say without waiting, or gave no way to ask.
pub(crate) fn pool_pages(from: usize, to: usize) -> Option<Vec<(usize, [usize; 2])>> {
    let mut pages = Vec::new();
    MAPPED_PAGES.get()?(from, to, &mut pages).then_some(pages)
}

/// What `larp_hle`, which maps the title's physical pages
/// (`XMemMapPhysicalPages`), says is mapped in `[from, to)` now: for each
/// 64 KiB page of title memory there that shows a physical page, its
/// address and that page as two numbers, the same for one physical page
/// at every address it is mapped at. `false`, with nothing listed, where
/// it cannot say now without waiting.
pub type MappedPages = fn(from: usize, to: usize, out: &mut Vec<(usize, [usize; 2])>) -> bool;

/// [`MappedPages`], once `larp_hle` gives it ([`mapped_pages_from`]).
static MAPPED_PAGES: std::sync::OnceLock<MappedPages> = std::sync::OnceLock::new();

/// `larp_hle` gives the way to ask what physical pages are mapped where
/// ([`MappedPages`]): for the alias pool's layout on the host
/// ([`pool_pages`]) and its line ([`log_pool`]).
pub fn mapped_pages_from(pages: MappedPages) {
    let _ = MAPPED_PAGES.set(pages);
}

/// Logs what the alias pool's reservation holds on the card and in
/// physical pages: the host copies of buffers in it (`crate::shadow`), of
/// textures in it (`textures`: each one's title memory, start and end, and
/// its host copy's bytes, from `crate::resource::census`), and the
/// physical pages the title mapped under it ([`MappedPages`]): how many
/// distinct ones, how many of its addresses show one, and which of them
/// lie under a host copy. The title maps one physical page under several
/// resources whose passes do not overlap; a host copy is memory of its own
/// per resource.
///
/// `LARP_ALIAS_POOL_DUMP=1`: with it, a line for each resource of the
/// pool the layer knows (`all`: every texture whose object lies in it,
/// with its host copy's bytes or 0 and its kind; and the buffers' host
/// copies), with the physical pages under it as numbers of this dump's own
/// (runs `a-b`): which resources the title has share pages, for working out
/// offline how the host could share memory between them.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_pool(textures: &[(usize, usize, u64)], all: &[(usize, usize, u64, usize)]) {
    const PAGE: usize = 64 << 10;
    let mib = |v: u64| v as f64 / (1 << 20) as f64;
    let pool = pool_ranges();
    if pool.is_empty() {
        tracing::debug!("memory of the alias pool: no reservation of it alive");
        return;
    }
    let reserved: usize = pool.iter().map(|&(s, e)| e - s).sum();
    // The ranges of each kind of host copy, by start, each with the
    // highest end up to it (windows may overlap): an address page lies
    // under one of them if the highest end among those starting before the
    // page's end is past the page's start.
    fn under(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        ranges.sort_unstable();
        let mut high = 0;
        for range in &mut ranges {
            high = high.max(range.1);
            range.1 = high;
        }
        ranges
    }
    fn lies(ranges: &[(usize, usize)], at: usize) -> bool {
        let i = ranges.partition_point(|&(s, _)| s < at + PAGE);
        i > 0 && ranges[i - 1].1 > at
    }
    // Buffers' copies and windows', each as `crate::shadow` makes it in
    // the card's memory (64 KiB steps).
    let mut buffers = [0u64; 4];
    let mut buffer_ranges = Vec::new();
    static DUMP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("LARP_ALIAS_POOL_DUMP").is_some_and(|v| v == "1"));
    let mut window_ranges = Vec::new();
    for &(from, to) in &pool {
        for (start, len, window) in crate::shadow::owned_in(from as u64, to as u64) {
            let i = if window { 2 } else { 0 };
            buffers[i] += 1;
            buffers[i + 1] += len.next_multiple_of(PAGE as u64);
            let range = (start as usize, (start + len) as usize);
            if window { window_ranges.push(range) } else { buffer_ranges.push(range) }
        }
    }
    let buffer_raw = buffer_ranges.clone();
    let buffer_ranges = under(buffer_ranges);
    let window_ranges = under(window_ranges);
    let texture_ranges = under(textures.iter().map(|&(s, e, _)| (s, e)).collect());
    let texture_host: u64 = textures.iter().map(|t| t.2).sum();
    let texture_title: u64 = textures.iter().map(|t| (t.1 - t.0) as u64).sum();
    let pages = match MAPPED_PAGES.get() {
        None => "physical pages not known: larp_hle gave no way to ask".to_owned(),
        Some(ask) => {
            // Asked with no lock of ours held: `larp_hle` calls into
            // this crate under its own lock.
            let mut mapped = Vec::new();
            let known = pool.iter().all(|&(from, to)| ask(from, to, &mut mapped));
            if known && *DUMP {
                // The physical pages by a number of this dump's, in the
                // order of their own names.
                let mut names: Vec<[usize; 2]> = mapped.iter().map(|m| m.1).collect();
                names.sort_unstable();
                names.dedup();
                let number: std::collections::HashMap<[usize; 2], usize> = names.iter().enumerate().map(|(i, &n)| (n, i)).collect();
                let by_address: std::collections::BTreeMap<usize, usize> = mapped.iter().map(|&(at, page)| (at, number[&page])).collect();
                let line = |kind: &str, start: usize, end: usize, host: u64| {
                    let mut runs = String::new();
                    let mut run: Option<(usize, usize)> = None;
                    let close = |run: (usize, usize), runs: &mut String| {
                        if !runs.is_empty() {
                            runs.push(',');
                        }
                        if run.0 == run.1 { runs.push_str(&run.0.to_string()) } else { runs.push_str(&format!("{}-{}", run.0, run.1)) }
                    };
                    for (_, &page) in by_address.range(start & !(PAGE - 1)..end) {
                        run = match run {
                            Some((a, b)) if page == b + 1 => Some((a, page)),
                            Some(r) => {
                                close(r, &mut runs);
                                Some((page, page))
                            }
                            None => Some((page, page)),
                        };
                    }
                    if let Some(r) = run {
                        close(r, &mut runs);
                    }
                    tracing::debug!("alias pool dump: {kind} at {start:#x} title bytes {} host bytes {host} pages {runs}", end - start);
                };
                tracing::debug!("alias pool dump: begins, {} physical pages, {} textures, {} buffers", names.len(), all.len(), buffer_raw.len());
                for &(start, end, host, kind) in all {
                    line(crate::resource::KINDS[kind], start, end, host);
                }
                for &(start, end) in &buffer_raw {
                    line("buffer", start, end, ((end - start) as u64).next_multiple_of(PAGE as u64));
                }
                tracing::debug!("alias pool dump: ends");
            }
            // Per address page: under a buffer's copy (1), a texture's (2),
            // a window's (4). Per physical page: how many address pages
            // show it, and the kinds of copy any of them lies under.
            let mut by_address = [0u64; 4];
            let mut physical: std::collections::HashMap<[usize; 2], (u64, u8)> =
                std::collections::HashMap::with_capacity(mapped.len());
            for &(at, page) in &mapped {
                let kinds = u8::from(lies(&buffer_ranges, at))
                    | u8::from(lies(&texture_ranges, at)) << 1
                    | u8::from(lies(&window_ranges, at)) << 2;
                for (bit, n) in by_address.iter_mut().take(3).enumerate() {
                    *n += u64::from(kinds >> bit & 1);
                }
                by_address[3] += u64::from(kinds == 0);
                let entry = physical.entry(page).or_default();
                entry.0 += 1;
                entry.1 |= kinds;
            }
            let shared: u64 = physical.values().filter(|p| p.0 > 1).map(|p| p.0).sum();
            let most = physical.values().map(|p| p.0).max().unwrap_or(0);
            // Distinct physical pages any of whose address pages lies under
            // a buffer's copy, a texture's, either, a window's, none of
            // these at any address.
            let mut distinct = [0u64; 5];
            for &(_, kinds) in physical.values() {
                distinct[0] += u64::from(kinds & 1 != 0);
                distinct[1] += u64::from(kinds & 2 != 0);
                distinct[2] += u64::from(kinds & 3 != 0);
                distinct[3] += u64::from(kinds & 4 != 0);
                distinct[4] += u64::from(kinds == 0);
            }
            let page_mib = |n: u64| mib(n * PAGE as u64);
            let [b, t, e, w, none] = distinct;
            if !known {
                "physical pages not known this time: a mapping call held their table".to_owned()
            } else {
                format!(
                    "address pages mapped {} ({:.1} MiB) of {}; distinct physical pages under them {} ({:.1} MiB); \
                     address pages whose physical page another address page of the pool shows too {}, the most address \
                     pages one physical page shows at {most}; distinct physical pages any of whose address pages lies \
                     under a buffer's host copy {b} ({:.1} MiB), a texture's {t} ({:.1} MiB), either {e} ({:.1} MiB), a \
                     window's {w} ({:.1} MiB), none of these at any address {none} ({:.1} MiB); address pages under a \
                     buffer's host copy {}, a texture's {}, a window's {}, none {}",
                    mapped.len(),
                    page_mib(mapped.len() as u64),
                    reserved / PAGE,
                    physical.len(),
                    page_mib(physical.len() as u64),
                    shared,
                    page_mib(b),
                    page_mib(t),
                    page_mib(e),
                    page_mib(w),
                    page_mib(none),
                    by_address[0],
                    by_address[1],
                    by_address[2],
                    by_address[3],
                )
            }
        }
    };
    tracing::debug!(
        "memory of the alias pool: reserved {} ({:.1} MiB); host copies of buffers in it {} {:.1} MiB, of windows \
         outside buffers {} {:.1} MiB, of textures {} {:.1} MiB ({:.1} MiB of title memory); {pages}",
        pool.iter().map(|&(s, e)| format!("{s:#x}+{:#x}", e - s)).collect::<Vec<_>>().join(", "),
        mib(reserved as u64),
        buffers[0],
        mib(buffers[1]),
        buffers[2],
        mib(buffers[3]),
        textures.len(),
        mib(texture_host),
        mib(texture_title),
    );
}

/// The owned ranges as they change with a reservation of `[base, base +
/// len)`: added if it is the pool's, else, where we chose the address (not
/// a part of a reservation the title placed itself), cut out of the pool's
/// ranges: the pool that held those addresses was given back. Taken buffers
/// lie in the write-combined heap, which is never given back.
fn own(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if title_placed && (kind, flags, protect) != POOL {
        return;
    }
    let mut owned = OWNED.write().unwrap_or_else(|e| e.into_inner());
    let end = base + len;
    if (kind, flags, protect) == POOL {
        POOL_PLACEMENTS.fetch_add(1, Relaxed);
        let held = owned.range(..=base).next_back().is_some_and(|(_, v)| end <= v.0);
        if !held {
            // One pool at a time: the title releases the whole pool before
            // it reserves the next (a frame reset, a rebuild), so the
            // ranges of an earlier one are free addresses by now.
            let gone: Vec<(usize, usize)> =
                owned.iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&b, v)| (b, v.0)).collect();
            for &(b, e) in &gone {
                owned.remove(&b);
                tracing::debug!(
                    base = format_args!("{b:#x}"),
                    len = format_args!("{:#x}", e - b),
                    "alias pool: a reservation of it was given back: the title reserved its next pool"
                );
            }
            owned.insert(base, (end, Owner::Pool));
            tracing::debug!(
                base = format_args!("{base:#x}"),
                len = format_args!("{len:#x}"),
                "alias pool: its reservation (its memory is the GPU's)"
            );
            owned_publish_pools(&owned);
            POOL_GEN.fetch_add(1, Release);
            ANY_OWNED.store(!owned.is_empty(), Release);
            OWNED_GEN.fetch_add(1, Release);
            drop(owned);
            if !gone.is_empty() {
                crate::poolheap::given_back(&gone);
            }
            return;
        }
        owned_publish_pools(&owned);
        POOL_GEN.fetch_add(1, Release);
        ANY_OWNED.store(!owned.is_empty(), Release);
        OWNED_GEN.fetch_add(1, Release);
        return;
    } else {
        let cut: Vec<(usize, usize)> =
            meeting(&owned, base, end).filter(|r| r.2 == Owner::Pool).map(|r| (r.0, r.1)).collect();
        let did_cut = !cut.is_empty();
        for &(b, e) in &cut {
            tracing::debug!(
                base = format_args!("{b:#x}"),
                len = format_args!("{:#x}", e - b),
                by = format_args!("{base:#x}+{len:#x}"),
                "alias pool: a reservation of it was given back: another reservation lies over it"
            );
            owned.remove(&b);
            if b < base {
                owned.insert(b, (base, Owner::Pool));
            }
            if end < e {
                owned.insert(end, (e, Owner::Pool));
            }
        }
        owned_publish_pools(&owned);
        if did_cut {
            POOL_GEN.fetch_add(1, Release);
        }
        ANY_OWNED.store(!owned.is_empty(), Release);
        OWNED_GEN.fetch_add(1, Release);
        drop(owned);
        if did_cut {
            crate::poolheap::given_back(&cut);
        }
    }
}

/// The title reserved `[base, base + len)` with these arguments of
/// `XMemVirtualAlloc`. A reservation inside an earlier one (the parts of a
/// placeholder the title split, each with its own protection) is kept beside
/// it: an address belongs to the smallest reservation that holds it.
/// `title_placed`: the title gave the address (a part of a reservation of
/// its own), we did not choose it.
pub fn reserved(base: usize, len: usize, kind: u32, flags: u64, protect: u32, title_placed: bool) {
    if len == 0 {
        return;
    }
    RESERVED.fetch_add(1, Relaxed);
    own(base, len, kind, flags, protect, title_placed);
    wc_heap(base, len, kind, flags, protect);
    coherent(base, len, protect);
    committed_heap(base, len, kind, flags, protect, title_placed);
    if !title_placed {
        ALL_RESERVED.add(base, len);
    }
    let mut regions = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    let removed_exec = if !title_placed {
        forget_freed(&mut regions, base, len)
    } else {
        false
    };
    let end = base.saturating_add(len);
    if let Some(r) = regions.iter_mut().find(|r| r.base == base && r.len == len) {
        let old_had_exec = (r.protect & GPU_EXECUTE_READ) != 0;
        (r.kind, r.flags, r.protect) = (kind, flags, protect);
        if removed_exec
            || (protect & GPU_EXECUTE_READ) != 0
            || old_had_exec
            || regions
                .iter()
                .any(|o| (o.protect & GPU_EXECUTE_READ) != 0 && o.base < end && o.base.saturating_add(o.len) > base)
        {
            rebuild_exec_read_cache(&regions);
        }
        return;
    }
    let affects_exec = removed_exec
        || (protect & GPU_EXECUTE_READ) != 0
        || regions
            .iter()
            .any(|o| (o.protect & GPU_EXECUTE_READ) != 0 && o.base < end && o.base.saturating_add(o.len) > base);
    regions.push(Region {
        base,
        len,
        kind,
        flags,
        protect,
        counts: [const { AtomicU64::new(0) }; COUNTS],
    });
    if affects_exec {
        rebuild_exec_read_cache(&regions);
    }
}

/// Drops stale overlapping entries when the host chose `[base, base + len)`
/// (`!title_placed`), since the host only allocates inside free address space
/// (`02-larpcity 1b3be7de8 #1437`, GPL-3.0-or-later). Returns whether any removed
/// entry carried `GPU_EXECUTE_READ`.
fn forget_freed(regions: &mut Vec<Region>, base: usize, len: usize) -> bool {
    let end = base.saturating_add(len);
    let mut removed_exec = false;
    regions.retain(|r| {
        let keep = (r.base, r.len) == (base, len) || r.base >= end || r.base.saturating_add(r.len) <= base;
        if !keep && (r.protect & GPU_EXECUTE_READ) != 0 {
            removed_exec = true;
        }
        keep
    });
    removed_exec
}

/// Removes freed top-level reservation `[base, base + len)` from `ALL_RESERVED`
/// and `COMMITTED` so VAS scanners (`drivercache`) never skip reused VA.
pub fn unreserved(base: usize, len: usize) {
    if len == 0 {
        return;
    }
    ALL_RESERVED.remove_overlapping(base, len);
    COMMITTED.remove_overlapping(base, len);
}

fn smallest(regions: &[Region], at: usize) -> Option<&Region> {
    regions.iter().filter(|r| r.base <= at && at - r.base < r.len).min_by_key(|r| r.len)
}

/// The counters of the reservation `at` lies in, and where the next border
/// of any reservation above `at` is.
fn counters(regions: &[Region], at: usize) -> (&[AtomicU64; COUNTS], usize) {
    let border = regions
        .iter()
        .flat_map(|r| [r.base, r.base + r.len])
        .filter(|&b| b > at)
        .min()
        .unwrap_or(usize::MAX);
    (smallest(regions, at).map_or(&OUTSIDE, |r| &r.counts), border)
}

/// One event at `from` with `bytes[from..to)` split at the borders of the
/// reservations.
fn count(from: usize, to: usize, event: Count, bytes: Count) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        if at == from {
            c[event as usize].fetch_add(1, Relaxed);
        }
        let upto = border.min(to);
        c[bytes as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// The console's "GPU execute-read" label in a reservation's protection:
/// on the graphics heap only the transient pool carries it (R2;
/// the census line of reservation
/// 0xce90000+0x1b00000, protection 0x8404). The GPU never writes such
/// memory.
const GPU_EXECUTE_READ: u32 = 0x8000;

/// Lock-free seqlock cache of maximal `[start, end)` spans where `in_execute_read`
/// holds (rebuilt only under `REGIONS.write()`), avoiding `REGIONS.read()` contention
/// and linear scans on every `FillTable` constant view in `fillclose::AtClose::hold`.
const EXEC_READ_INLINE: usize = 32;
static EXEC_READ_SEQ: AtomicU64 = AtomicU64::new(0);
static EXEC_READ_COUNT: AtomicUsize = AtomicUsize::new(0);
static EXEC_READ_SPANS: [(AtomicUsize, AtomicUsize); EXEC_READ_INLINE] =
    [const { (AtomicUsize::new(0), AtomicUsize::new(0)) }; EXEC_READ_INLINE];

fn compute_exec_read_spans(regions: &[Region]) -> Option<Vec<(usize, usize)>> {
    // Reject equal-length overlapping execute-read regions into the exact slow fallback.
    for (i, a) in regions.iter().enumerate() {
        if a.protect & GPU_EXECUTE_READ == 0 {
            continue;
        }
        let a_end = a.base.saturating_add(a.len);
        for (j, b) in regions.iter().enumerate() {
            if i != j && b.len == a.len && b.base < a_end && b.base.saturating_add(b.len) > a.base {
                return None;
            }
        }
    }
    let mut pts = Vec::with_capacity(regions.len() * 2);
    for r in regions {
        pts.push(r.base);
        pts.push(r.base.saturating_add(r.len));
    }
    pts.sort_unstable();
    pts.dedup();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a >= b {
            continue;
        }
        let holder = regions
            .iter()
            .enumerate()
            .filter(|(_, r)| r.base <= a && a - r.base < r.len)
            .min_by_key(|(_, r)| r.len);
        if let Some((idx, r)) = holder
            && r.protect & GPU_EXECUTE_READ != 0
        {
            if let Some(last) = spans.last_mut()
                && last.0 == idx
                && last.2 == a
            {
                last.2 = b;
            } else {
                spans.push((idx, a, b));
            }
        }
    }
    if spans.len() > EXEC_READ_INLINE {
        return None;
    }
    Some(spans.into_iter().map(|(_, a, b)| (a, b)).collect())
}

fn rebuild_exec_read_cache(regions: &[Region]) {
    let computed = compute_exec_read_spans(regions);
    let seq = EXEC_READ_SEQ.load(Relaxed);
    EXEC_READ_SEQ.store(seq.wrapping_add(1), Release);
    std::sync::atomic::fence(Release);
    match computed {
        Some(spans) => {
            for (i, &(a, b)) in spans.iter().enumerate() {
                EXEC_READ_SPANS[i].0.store(a, Relaxed);
                EXEC_READ_SPANS[i].1.store(b, Relaxed);
            }
            EXEC_READ_COUNT.store(spans.len(), Relaxed);
        }
        None => {
            EXEC_READ_COUNT.store(usize::MAX, Relaxed);
        }
    }
    EXEC_READ_SEQ.store(seq.wrapping_add(2), Release);
}

#[cold]
#[inline(never)]
fn in_execute_read_slow(at: usize, end: usize) -> bool {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(holder) = smallest(&regions, at) else {
        return false;
    };
    holder.protect & GPU_EXECUTE_READ != 0
        && end <= holder.base + holder.len
        && !regions.iter().any(|r| r.base > at && r.base < end && r.len < holder.len)
}

/// Whether all of `[at, at + len)` lies in one reservation labelled GPU
/// execute-read that is the smallest holding each of its bytes (no
/// reservation with labels of its own inside it meets the range).
#[inline]
pub(crate) fn in_execute_read(at: usize, len: usize) -> bool {
    let end = at.saturating_add(len.max(1));
    loop {
        let s1 = EXEC_READ_SEQ.load(Acquire);
        if s1 & 1 != 0 {
            std::hint::spin_loop();
            continue;
        }
        let count = EXEC_READ_COUNT.load(Relaxed);
        if count > EXEC_READ_INLINE {
            return in_execute_read_slow(at, end);
        }
        let mut hit = false;
        for i in 0..count {
            let base = EXEC_READ_SPANS[i].0.load(Relaxed);
            let span_end = EXEC_READ_SPANS[i].1.load(Relaxed);
            if base <= at && end <= span_end {
                hit = true;
                break;
            }
        }
        std::sync::atomic::fence(Acquire);
        if EXEC_READ_SEQ.load(Relaxed) == s1 {
            return hit;
        }
    }
}

/// The base of the smallest reservation that holds `address`, 0 if none does.
#[cfg(feature = "diagnostics")]
pub(crate) fn base_of(address: usize) -> usize {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions
        .iter()
        .filter(|r| r.base <= address && address - r.base < r.len)
        .min_by_key(|r| r.len)
        .map_or(0, |r| r.base)
}

/// The reservation at `base` (as [`base_of`] gives it) in words: its range
/// and what it is, by the class the layer knows it as, else by its labels.
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(base: usize) -> String {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let Some(r) = regions.iter().filter(|r| r.base == base).min_by_key(|r| r.len) else {
        return "memory in no reservation".to_owned();
    };
    let class = if in_wc_heap(r.base, r.len) {
        "the write-combined heap".to_owned()
    } else if owned(r.base, r.len) {
        "the alias pool".to_owned()
    } else {
        format!("flags {:#x}, protection {:#x}: {}", r.flags, r.protect, words(r.flags, r.protect))
    };
    format!("reservation {:#x}+{:#x} ({class})", r.base, r.len)
}

/// A refresh of a host copy was asked about title memory `[from, from + len)`
/// and took `us`. The time goes to the reservation the range starts in.
pub(crate) fn refreshed(from: usize, len: usize, us: u64) {
    count(from, from + len, Count::Refreshes, Count::Asked);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::RefreshUs as usize].fetch_add(us, Relaxed);
}

/// Title memory `[from, to)` was read into a buffer's host copy.
pub(crate) fn read(from: usize, to: usize) {
    count(from, to, Count::Reads, Count::Read);
}

/// Title memory `[from, to)` is read into a buffer's host copy for this
/// reason (counted beside [`read`]; what no caller gives a reason for shows
/// as the difference).
pub(crate) fn why(from: usize, to: usize, why: Why) {
    #[cfg(feature = "diagnostics")]
    crate::finals::reading(match why {
        Why::First | Why::Written | Why::Unwatched => crate::finals::Reader::Refresh,
        Why::BySize => crate::finals::Reader::BySize,
        Why::Final => crate::finals::Reader::Once,
    });
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = from;
    while at < to {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to);
        c[Count::Why as usize + why as usize].fetch_add((upto - at) as u64, Relaxed);
        at = upto;
    }
}

/// A refresh that starts at `from` spent `us` asking which pages were
/// written.
pub(crate) fn asked(from: usize, us: u64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::AskUs as usize].fetch_add(us, Relaxed);
}

/// Reservations told since the start ([`reserved`]): what a list taken
/// from [`with_flags`] is as old as.
static RESERVED: AtomicU64 = AtomicU64::new(0);

/// The count of reservations told so far.
pub(crate) fn told() -> u64 {
    RESERVED.load(Relaxed)
}

/// The reservations made with these XMem flags, as (base, bytes).
pub(crate) fn with_flags(flags: u64) -> Vec<(usize, usize)> {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    regions.iter().filter(|r| r.flags == flags).map(|r| (r.base, r.len)).collect()
}

/// The flags of the title's reservations that make up its graphics heap.
const GRAPHICS_HEAP: u64 = 0x27;

/// Whether `[at, end)` lies in the title's graphics heap.
pub(crate) fn in_graphics_heap(at: usize, end: usize) -> bool {
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut reached = at;
    for (base, len) in regions {
        if base <= reached && base + len > reached {
            reached = base + len;
        }
    }
    reached >= end
}

/// Physical memory placement tier for split graphics-heap sub-ranges (`FN2-MEM.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphicsHeapTier {
    /// Pure GPU-owned or multi-read data (Frame Heaps 4 & 5, static geometry,
    /// textures, RT BLAS): MUST reside in `DEFAULT` L1 VRAM (never `L0`!).
    L1GpuOnly,
    /// Write-only CPU->GPU fed sub-ranges on ReBAR GPUs (write-only pools):
    /// direct `D3D12_HEAP_TYPE_GPU_UPLOAD` write-through.
    ReBarWriteOnly,
    /// CPU-read + 1x-GPU-read constant sub-ranges (dynamic constants / material /
    /// record pools): eligible for zero-copy `ID3D12Device13::OpenExistingHeapFromAddress1`
    /// (whole-alloc fallback `ID3D12Device3::OpenExistingHeapFromAddress`) on `WRITE_BACK` `L0`.
    /// NEVER use `OpenExistingHeapFromFileMapping` (leaks Windows commit after exit).
    L0CpuReadOnce,
    /// Unaligned or fallback sub-range served by staging copy queue.
    HostFallback,
}

/// Classification result for a graphics-heap sub-range (`FN2-MEM.3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExistingHeapSubrange {
    pub base: usize,
    pub size: usize,
    pub tier: GraphicsHeapTier,
    pub open_existing_aligned: bool,
}

/// `OpenExistingHeapFromAddress*` requires non-null 64 KiB-aligned base and size
/// with no address overflow (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
#[inline]
pub fn is_open_existing_heap_aligned(base: usize, size: usize) -> bool {
    base != 0
        && size != 0
        && (base & 0xFFFF) == 0
        && (size & 0xFFFF) == 0
        && base.checked_add(size).is_some()
}

/// Classifies a graphics-heap sub-range onto its optimal PC memory tier (`FN2-MEM.3`),
/// enforcing hard physics guardrails:
/// - `gpu_only` or `multi_gpu_read` (Frame Heaps 4/5, geometry/textures/RT BLAS) NEVER enter `L0`.
/// - Write-only ranges prefer ReBAR `GPU_UPLOAD` when available.
/// - CPU-read + 1x-GPU-read ranges enter `L0` `OpenExistingHeapFromAddress*` only when 64 KiB aligned.
pub fn classify_graphics_heap_subrange(
    base: usize,
    size: usize,
    gpu_only: bool,
    cpu_reads: bool,
    multi_gpu_read: bool,
    rebar_available: bool,
) -> ExistingHeapSubrange {
    let aligned = is_open_existing_heap_aligned(base, size);
    let tier = if gpu_only || multi_gpu_read {
        GraphicsHeapTier::L1GpuOnly
    } else if !cpu_reads && rebar_available {
        GraphicsHeapTier::ReBarWriteOnly
    } else if cpu_reads && aligned {
        GraphicsHeapTier::L0CpuReadOnce
    } else {
        GraphicsHeapTier::HostFallback
    };
    ExistingHeapSubrange { base, size, tier, open_existing_aligned: aligned }
}

/// Verifies that `[base, base + size)` is 64 KiB aligned and currently backed
/// wholly by committed writable non-guard `MEM_PRIVATE`/`MEM_MAPPED` pages
/// within a SINGLE `AllocationBase` VAD suitable for
/// `ID3D12Device13::OpenExistingHeapFromAddress1` / `ID3D12Device3::OpenExistingHeapFromAddress`.
pub fn query_open_existing_heap_ready(base: usize, size: usize) -> bool {
    if !is_open_existing_heap_aligned(base, size) {
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_READWRITE, VirtualQuery,
        };
        let end = base + size;
        let mut cur = base;
        let mut alloc_base: Option<usize> = None;
        while cur < end {
            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: queries our own address space into `mbi`.
            let known = unsafe {
                VirtualQuery(cur as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>())
            } != 0;
            let is_private_or_mapped = mbi.Type == MEM_PRIVATE || mbi.Type == MEM_MAPPED;
            if !known
                || !is_private_or_mapped
                || mbi.State != MEM_COMMIT
                || (mbi.Protect & 0xFF) != PAGE_READWRITE
                || (mbi.Protect & PAGE_GUARD) != 0
            {
                return false;
            }
            let cur_alloc = mbi.AllocationBase as usize;
            if *alloc_base.get_or_insert(cur_alloc) != cur_alloc {
                return false;
            }
            let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
            if region_end <= cur {
                return false;
            }
            cur = region_end.min(end);
        }
        true
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Minimum contiguous single-VAD size eligible for `OpenExistingHeapFromAddress*` L0 opening.
pub(crate) const L0_MIN_VAD_BYTES: usize = 256 << 10;

/// Pure snapshot of one `VirtualQuery` region entry for [`split_vad_runs_64k`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VmRegionInfo {
    pub(crate) allocation_base: usize,
    pub(crate) base: usize,
    pub(crate) size: usize,
    pub(crate) committed_rw_non_guard: bool,
    pub(crate) is_private_or_mapped: bool,
}

/// Splits `[start, end)` into maximal contiguous 64 KiB-aligned single-VAD runs
/// sharing the same `allocation_base`, committed `PAGE_READWRITE` non-guard,
/// `MEM_PRIVATE` or `MEM_MAPPED`, clamping ends to `[start, end)` and dropping
/// any VAD run smaller than `min_bytes`.
pub(crate) fn split_vad_runs_64k(
    start: usize,
    end: usize,
    regions: &[VmRegionInfo],
    min_bytes: usize,
) -> Vec<(usize, usize)> {
    const PAGE: usize = 0x10000;
    let mut out = Vec::new();
    let (Some(lo), hi) = (start.checked_next_multiple_of(PAGE), end & !(PAGE - 1)) else {
        return out;
    };
    if lo >= hi {
        return out;
    }
    let flush = |cur: &mut Option<(usize, usize, usize)>, out: &mut Vec<(usize, usize)>| {
        if let Some((_, rs, re)) = cur.take()
            && let Some(s64) = rs.checked_next_multiple_of(PAGE)
        {
            let e64 = re & !(PAGE - 1);
            if s64 < e64 && e64 - s64 >= min_bytes {
                out.push((s64, e64));
            }
        }
    };
    let mut cur_run: Option<(usize, usize, usize)> = None;
    for r in regions {
        let seg_lo = r.base.max(lo);
        let seg_hi = r.base.saturating_add(r.size).min(hi);
        if seg_lo >= seg_hi {
            continue;
        }
        if r.committed_rw_non_guard && r.is_private_or_mapped {
            if let Some((ab, _, re)) = cur_run.as_mut()
                && *ab == r.allocation_base
                && *re == seg_lo
            {
                *re = seg_hi;
                continue;
            }
            flush(&mut cur_run, &mut out);
            cur_run = Some((r.allocation_base, seg_lo, seg_hi));
        } else {
            flush(&mut cur_run, &mut out);
        }
    }
    flush(&mut cur_run, &mut out);
    out
}

/// Walks `[start, end)` via `VirtualQuery` and returns maximal contiguous
/// 64 KiB-aligned single-VAD (`AllocationBase`) committed RW non-guard
/// `MEM_PRIVATE`/`MEM_MAPPED` runs of at least `min_bytes` bytes.
pub(crate) fn committed_rw_vad_runs_64k(start: usize, end: usize, min_bytes: usize) -> Vec<(usize, usize)> {
    const PAGE: usize = 0x10000;
    let (Some(lo), hi) = (start.checked_next_multiple_of(PAGE), end & !(PAGE - 1)) else {
        return Vec::new();
    };
    if lo >= hi {
        return Vec::new();
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, PAGE_GUARD,
            PAGE_READWRITE, VirtualQuery,
        };
        let mut regions = Vec::new();
        let mut cur = lo;
        while cur < hi {
            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: queries our own address space into `mbi`.
            let known = unsafe {
                VirtualQuery(cur as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>())
            } != 0;
            if !known {
                break;
            }
            let region_base = mbi.BaseAddress as usize;
            let region_end = region_base.saturating_add(mbi.RegionSize);
            if region_end <= cur {
                break;
            }
            regions.push(VmRegionInfo {
                allocation_base: mbi.AllocationBase as usize,
                base: cur,
                size: region_end.min(hi) - cur,
                committed_rw_non_guard: mbi.State == MEM_COMMIT
                    && (mbi.Protect & 0xFF) == PAGE_READWRITE
                    && (mbi.Protect & PAGE_GUARD) == 0,
                is_private_or_mapped: mbi.Type == MEM_PRIVATE || mbi.Type == MEM_MAPPED,
            });
            cur = region_end.min(hi);
        }
        split_vad_runs_64k(lo, hi, &regions, min_bytes)
    }
    #[cfg(not(windows))]
    {
        let _ = (lo, hi, min_bytes);
        Vec::new()
    }
}

/// Scans `[start, end)` via `VirtualQuery` and returns maximal contiguous
/// 64 KiB-aligned `MEM_COMMIT` `PAGE_READWRITE` (non-`PAGE_GUARD`) sub-ranges.
#[cfg(test)]
pub(crate) fn committed_rw_runs_64k(start: usize, end: usize) -> Vec<(usize, usize)> {
    const PAGE: usize = 0x10000;
    let mut out = Vec::new();
    let lo = start.checked_next_multiple_of(PAGE);
    let hi = end & !(PAGE - 1);
    let (Some(lo), hi) = (lo, hi) else {
        return out;
    };
    if lo >= hi {
        return out;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE, VirtualQuery,
        };
        let mut cur = lo;
        let mut run_start: Option<usize> = None;
        while cur < hi {
            let mut mbi = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: queries our own address space into `mbi`.
            let known = unsafe {
                VirtualQuery(cur as *const _, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>())
            } != 0;
            if !known {
                if let Some(rs) = run_start.take() {
                    let re = cur & !(PAGE - 1);
                    if re > rs {
                        out.push((rs, re));
                    }
                }
                break;
            }
            let region_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
            if region_end <= cur {
                break;
            }
            let next = region_end.min(hi);
            let ok = mbi.State == MEM_COMMIT
                && (mbi.Protect & 0xFF) == PAGE_READWRITE
                && (mbi.Protect & PAGE_GUARD) == 0;
            if ok {
                if run_start.is_none() {
                    let aligned_start = cur.checked_next_multiple_of(PAGE);
                    if let Some(s64) = aligned_start
                        && s64 < next
                    {
                        run_start = Some(s64);
                    }
                }
            } else if let Some(rs) = run_start.take() {
                let re = cur & !(PAGE - 1);
                if re > rs {
                    out.push((rs, re));
                }
            }
            cur = next;
        }
        if let Some(rs) = run_start {
            let re = hi & !(PAGE - 1);
            if re > rs {
                out.push((rs, re));
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (lo, hi);
    out
}

/// Computes strictly 64 KiB-disjoint `L0CpuReadOnce` candidate sub-ranges across
/// `runs` after expanding `cards_own` (Frame Heaps 4 & 5) outward to 64 KiB page
/// boundaries so `cards_own` NEVER shares a page with an opened `L0` heap.
pub(crate) fn plan_l0_subranges_from_runs(
    runs: &[(u64, u64)],
    cards_own: &[(usize, usize)],
    rebar_available: bool,
) -> Vec<ExistingHeapSubrange> {
    const PAGE: usize = 0x10000;
    let mut exclude: Vec<(usize, usize)> = cards_own
        .iter()
        .filter(|&&(a, b)| a < b)
        .map(|&(a, b)| (a & !(PAGE - 1), b.saturating_add(PAGE - 1) & !(PAGE - 1)))
        .collect();
    exclude.sort_unstable();
    let mut out = Vec::new();
    for &(rs, re) in runs {
        let lo = rs as usize;
        let hi = re as usize;
        let mut at = lo;
        for &(ea, eb) in &exclude {
            if ea >= hi {
                break;
            }
            if eb <= at {
                continue;
            }
            if ea > at {
                let Some(s64) = at.checked_next_multiple_of(PAGE) else { break };
                let e64 = ea & !(PAGE - 1);
                if s64 < e64 {
                    let c = classify_graphics_heap_subrange(s64, e64 - s64, false, true, false, rebar_available);
                    if c.tier == GraphicsHeapTier::L0CpuReadOnce {
                        out.push(c);
                    }
                }
            }
            at = at.max(eb);
        }
        if at < hi
            && let Some(s64) = at.checked_next_multiple_of(PAGE)
        {
            let e64 = hi & !(PAGE - 1);
            if s64 < e64 {
                let c = classify_graphics_heap_subrange(s64, e64 - s64, false, true, false, rebar_available);
                if c.tier == GraphicsHeapTier::L0CpuReadOnce {
                    out.push(c);
                }
            }
        }
    }
    out
}

/// Returns committed, 64 KiB-aligned single-VAD `L0CpuReadOnce` sub-ranges inside
/// `graphics_heap()` (optionally clamped to `heap_bounds`, strictly excluding
/// page-expanded `cards_own` Frame Heaps 4 & 5 and VAD runs `< L0_MIN_VAD_BYTES`).
pub(crate) fn graphics_heap_l0_candidates_in_bounds(
    heap_bounds: Option<(usize, usize)>,
    cards_own: &[(usize, usize)],
    rebar_available: bool,
) -> Vec<ExistingHeapSubrange> {
    let mut runs = graphics_heap();
    if let Some((bl, bh)) = heap_bounds {
        runs = runs
            .into_iter()
            .filter_map(|(rs, re)| {
                let lo = (rs as usize).max(bl);
                let hi = (re as usize).min(bh);
                (lo < hi).then_some((lo as u64, hi as u64))
            })
            .collect();
    }
    let mut out = Vec::new();
    for sub in plan_l0_subranges_from_runs(&runs, cards_own, rebar_available) {
        for (a, b) in committed_rw_vad_runs_64k(sub.base, sub.base + sub.size, L0_MIN_VAD_BYTES) {
            let c = classify_graphics_heap_subrange(a, b - a, false, true, false, rebar_available);
            if c.tier == GraphicsHeapTier::L0CpuReadOnce {
                out.push(c);
            }
        }
    }
    out
}

/// Returns committed, 64 KiB-aligned single-VAD `L0CpuReadOnce` sub-ranges inside
/// `graphics_heap()` (strictly excluding page-expanded `cards_own` Frame Heaps 4 & 5).
#[allow(dead_code)]
pub(crate) fn graphics_heap_l0_candidates(
    cards_own: &[(usize, usize)],
    rebar_available: bool,
) -> Vec<ExistingHeapSubrange> {
    graphics_heap_l0_candidates_in_bounds(None, cards_own, rebar_available)
}

/// The title's graphics heap as runs of addresses `[start, end)`, in
/// order, reservations that touch joined: its transient pool and its frame
/// heaps, with the pools and record regions beside them.
/// The title hands memory there out anew
/// every frame; the reservations themselves stand for the run.
pub(crate) fn graphics_heap() -> Vec<(u64, u64)> {
    let mut regions = with_flags(GRAPHICS_HEAP);
    regions.sort_unstable();
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for (base, len) in regions {
        let (start, end) = (base as u64, (base + len) as u64);
        match runs.last_mut() {
            Some(run) if start <= run.1 => run.1 = run.1.max(end),
            _ => runs.push((start, end)),
        }
    }
    runs
}

/// `len` bytes at `from` were read by one of the two functions every read
/// of title memory goes through (`crate::host::copy_mapped`, `read_into`).
pub(crate) fn read_any(from: usize, len: usize) {
    count(from, from + len, Count::AllReads, Count::AllRead);
    #[cfg(feature = "diagnostics")]
    crate::finals::read(from, len);
}

/// Title memory `[from, from + len)` was compared with what shaders left in
/// its host copy after a submission, and `written` bytes of it put back.
pub(crate) fn compared(from: usize, len: usize, written: usize) {
    count(from, from + len, Count::Compares, Count::Compared);
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    counters(&regions, from).0[Count::WrittenBack as usize].fetch_add(written as u64, Relaxed);
}

/// A refresh of a host copy of memory the GPU owns was
/// asked for `[from, from + len)` and not made.
pub(crate) fn kept(from: usize, len: usize) {
    count(from, from + len, Count::Kept, Count::KeptBytes);
}

/// Shaders of a list may write `[from, from + len)` of
/// a host copy of memory the GPU owns; nothing is snapshotted, compared or
/// put back.
pub(crate) fn unbacked(from: usize, len: usize) {
    count(from, from + len, Count::Unbacked, Count::UnbackedBytes);
}

/// A GPU copy of the title's of `len` bytes from `src`
/// to `dst` was done on the card between host copies; counted where the
/// side the GPU owns is (the destination if both are).
pub(crate) fn on_card(dst: usize, src: usize, len: usize) {
    let at = if owned(dst, len) { dst } else { src };
    count(at, at + len, Count::OnCard, Count::OnCardBytes);
}

/// A copy done in title memory writes `[to, to + len)`.
pub(crate) fn into(to: usize, len: usize) {
    if !touches_owned(to, len) {
        return;
    }
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    let mut at = to;
    while at < to + len {
        let (c, border) = counters(&regions, at);
        let upto = border.min(to + len);
        // (Only where the GPU owns the memory: the line is the pool's.)
        if owned(at, 1) {
            c[Count::Into as usize].fetch_add((upto - at) as u64, Relaxed);
        }
        at = upto;
    }
}

/// What still went through title memory where the GPU
/// owns it, by kind ([`REFUSED_WORDS`]): left undone, or done as before
/// where nothing else can be. Counted in every build, said once each.
pub(crate) static REFUSED: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

const REFUSED_WORDS: [&str; 9] = [
    "rectangle lists whose vertices lie in it not drawn",
    "read backs into it not made (a pitch or offset the host cannot copy to)",
    "bottom-of-pipe writes into it made in title memory only",
    "constants in it read from title memory (no room on the card for the list)",
    "title copies over it not made (no host copy)",
    "windows of title memory outside buffers made in it",
    "windows of title memory made partly over a taken buffer (mirrored: their bytes there are title memory's)",
    "windows of title memory already over a buffer when it was taken (mirrored as before)",
    "title copies partly over it made in title memory (a side neither wholly the GPU's nor wholly not)",
];

/// Kinds of [`REFUSED`].
#[derive(Clone, Copy)]
pub(crate) enum Refused {
    Rects,
    ReadBack,
    Write,
    Constants,
    Copy,
    Window,
    /// A window outside buffers made partly over a taken buffer.
    WindowPart,
    /// A window outside buffers that lay over a buffer when it was taken.
    WindowBefore,
    /// A title copy with a side partly in memory the GPU owns.
    CopyPart,
}

/// Something of kind `kind` at `[at, at + len)` went through title memory
/// that the GPU owns ([`REFUSED`]); said once per kind.
pub(crate) fn refused(kind: Refused, at: usize, len: usize) {
    if REFUSED[kind as usize].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            len,
            "memory the GPU owns: {} (said once; diagnostics builds count them with the reservations)",
            REFUSED_WORDS[kind as usize]
        );
    }
}

/// A window of title memory outside buffers, `[start, start + bytes)` for
/// an ask of `[at, at + len)` made at `asker`, lies partly over a taken
/// buffer: it is mirrored as any window, so on the card it shows title
/// memory's bytes there and not what the GPU wrote into the buffer.
/// Counted with [`REFUSED`]. Harmless while no ask reads those bytes (an
/// ask inside the buffer gets the buffer's copy, and a view through the
/// window reads only its own range), so said only at the debug level; an
/// ask that reads them is [`ask_reaches_taken`].
#[cold]
pub(crate) fn window_over_taken(at: usize, len: usize, start: usize, bytes: usize, asker: &'static std::panic::Location<'static>) {
    let nth = REFUSED[Refused::WindowPart as usize].fetch_add(1, Relaxed) + 1;
    tracing::debug!(
        at = format_args!("{at:#x}"),
        len,
        window = format_args!("{start:#x}+{bytes:#x}"),
        asker = %asker,
        nth,
        "memory the GPU owns: a window of title memory outside buffers is made partly over a buffer the GPU \
         owns (harmless unless an ask through it reads there)"
    );
}

/// Asks through windows of title memory that read part of a taken buffer,
/// since the start.
pub(crate) static WINDOW_READS_TAKEN: AtomicU64 = AtomicU64::new(0);

/// An ask of `[at, at + len)` made at `asker`, through the window
/// `[start, start + bytes)` of title memory outside buffers, reads part of
/// a taken buffer: on the card it gets title memory's bytes there, not
/// what the GPU wrote into the buffer. Counted, and said as an error, the
/// first [`SAID_EACH`] one by one with the buffers met and the frame.
#[cold]
pub(crate) fn ask_reaches_taken(at: usize, len: usize, start: usize, bytes: usize, asker: &'static std::panic::Location<'static>) {
    let nth = WINDOW_READS_TAKEN.fetch_add(1, Relaxed) + 1;
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            window = format_args!("{start:#x}+{bytes:#x}"),
            asker = %asker,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(at, len),
            "memory the GPU owns: an ask through a window of title memory outside buffers reads part of a \
             buffer the GPU owns: it gets title memory's bytes there, not what the GPU holds (the first 16 \
             said, then each that doubles the count)"
        );
    }
}

/// Reads of title memory inside taken buffers by the layer
/// (`crate::host::copy_mapped`, `read_into`): bytes the GPU no longer keeps
/// there, read all the same by a reader with no path to the card. Since the
/// start: reads, bytes; and per frame (taken by the frame lines).
pub(crate) static STALE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`STALE`] by where in the layer the read was made.
static STALE_AT: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// A read of title memory `[at, at + len)` made at `from` met a taken
/// buffer ([`touches_taken`]): counted, and said as an error, a reader's
/// first [`SAID_EACH`] one by one with the buffers met and the frame: what
/// was read is not what the GPU holds, and whatever is made of it (a
/// buffer's copy on the card, a compare) is wrong from there on. (Said
/// once per reader as a warning, it stood unread at the second of the
/// upscaler's level change in three runs.)
#[cold]
pub(crate) fn stale_read(at: usize, len: usize, from: &'static std::panic::Location<'static>) {
    STALE[0].fetch_add(1, Relaxed);
    STALE[1].fetch_add(len as u64, Relaxed);
    STALE[2].fetch_add(1, Relaxed);
    STALE[3].fetch_add(len as u64, Relaxed);
    let nth = {
        let mut by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
        match by.iter_mut().find(|e| std::ptr::eq(e.0, from)) {
            Some(e) => {
                e.1 += 1;
                e.2 += len as u64;
                e.1
            }
            None => {
                by.push((from, 1, len as u64));
                1
            }
        }
    };
    if nth <= SAID_EACH || nth.is_power_of_two() {
        tracing::error!(
            at = format_args!("{at:#x}"),
            len,
            reader = %from,
            nth,
            frame = crate::frame::current(),
            buffers = %taken_met(at, len),
            "title memory read inside a buffer the GPU owns: the bytes there are not what the GPU holds \
             (a reader's first 16 said, then each that doubles its count)"
        );
    }
}

/// The stale reads by reader since the start, most bytes first.
pub(crate) fn stale_readers() -> Vec<(String, u64, u64)> {
    let by = STALE_AT.lock().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(String, u64, u64)> = by.iter().map(|e| (e.0.to_string(), e.1, e.2)).collect();
    out.sort_by(|a, b| b.2.cmp(&a.2));
    out
}

/// The console's protection bits in words.
fn words(flags: u64, protect: u32) -> String {
    let mut w = Vec::new();
    w.push(match flags & 3 {
        1 => "reached by the CPU only",
        2 => "reached by the GPU only",
        3 => "reached by both",
        _ => "reached by neither",
    });
    w.push(match protect & 0xff {
        1 => "CPU no access",
        2 => "CPU read-only",
        4 => "CPU read-write",
        _ => "CPU other",
    });
    for (bit, word) in [
        (0x400, "write-combined"),
        (0x800, "GPU no access"),
        (0x1000, "GPU read-only"),
        (0x2000, "GPU read-write"),
        (0x4000, "GPU execute"),
        (0x8000, "GPU execute-read"),
        (0x1_0000, "GPU execute-read-write"),
        (0x2_0000, "GPU coherent"),
        (0x4_0000, "GPU uncached"),
    ] {
        if protect & bit != 0 {
            w.push(word);
        }
    }
    w.join(", ")
}

/// Logs the counts per frame, the reservations with most bytes read first,
/// and once the whole table.
pub(crate) fn log(frames: f64) {
    let regions = REGIONS.read().unwrap_or_else(|e| e.into_inner());
    static TABLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if TABLE.swap(regions.len(), Relaxed) != regions.len() {
        tracing::debug!("  the title's reservations: {} (an address belongs to the smallest that holds it)", regions.len());
        let mut all: Vec<&Region> = regions.iter().collect();
        all.sort_by_key(|r| (r.base, std::cmp::Reverse(r.len)));
        for r in all {
            tracing::debug!(
                "  reservation {:#x}+{:#x} ({:.1} MB): allocation type {:#x}, XMem flags {:#x}, protection {:#x} ({})",
                r.base,
                r.len,
                r.len as f64 / 1e6,
                r.kind,
                r.flags,
                r.protect,
                words(r.flags, r.protect),
            );
        }
    }
    let take = |c: &[AtomicU64; COUNTS]| -> [f64; COUNTS] { std::array::from_fn(|i| c[i].swap(0, Relaxed) as f64 / frames) };
    let mut rows: Vec<(String, [f64; COUNTS])> = regions
        .iter()
        .map(|r| {
            (
                format!("{:#x}+{:#x} (flags {:#x}, protection {:#x}: {})", r.base, r.len, r.flags, r.protect, words(r.flags, r.protect)),
                take(&r.counts),
            )
        })
        .collect();
    rows.push(("none (memory in no reservation)".to_string(), take(&OUTSIDE)));
    rows.retain(|(_, c)| c.iter().any(|&v| v > 0.0));
    rows.sort_by(|a, b| b.1[Count::AllRead as usize].total_cmp(&a.1[Count::AllRead as usize]));
    let sum = |i: Count| rows.iter().map(|(_, c)| c[i as usize]).sum::<f64>();
    tracing::debug!(
        "  title memory by the title's reservations, per frame: {:.0} refreshes of buffers' host copies asked about {:.1} MB \
         in {:.1} ms; {:.1} MB read into those copies in {:.0} reads; {:.1} MB read for any purpose in {:.0} reads; {:.1} MB \
         compared after submissions in {:.0} ranges, {:.2} MB of it written back (bytes are split at the reservations' \
         borders; a refresh's time and a range's written-back bytes go where it starts)",
        sum(Count::Refreshes),
        sum(Count::Asked) / 1e6,
        sum(Count::RefreshUs) / 1e3,
        sum(Count::Read) / 1e6,
        sum(Count::Reads),
        sum(Count::AllRead) / 1e6,
        sum(Count::AllReads),
        sum(Count::Compared) / 1e6,
        sum(Count::Compares),
        sum(Count::WrittenBack) / 1e6,
    );
    for (name, c) in rows {
        let v = |i: Count| c[i as usize];
        tracing::debug!(
            "  by reservation {name}: {:.0} refreshes asked about {:.1} MB in {:.1} ms; {:.2} MB read into copies in {:.0} \
             reads; {:.2} MB read for any purpose in {:.0} reads; {:.2} MB compared in {:.0} ranges, {:.3} MB written back",
            v(Count::Refreshes),
            v(Count::Asked) / 1e6,
            v(Count::RefreshUs) / 1e3,
            v(Count::Read) / 1e6,
            v(Count::Reads),
            v(Count::AllRead) / 1e6,
            v(Count::AllReads),
            v(Count::Compared) / 1e6,
            v(Count::Compares),
            v(Count::WrittenBack) / 1e6,
        );
        let given: f64 = (0..WHYS).map(|i| c[Count::Why as usize + i]).sum();
        if v(Count::Read) > 0.0 || v(Count::AskUs) > 0.0 {
            let whys: Vec<String> = (0..WHYS)
                .filter(|&i| c[Count::Why as usize + i] > 0.0)
                .map(|i| format!("{} {:.2} MB", WHY_WORDS[i], c[Count::Why as usize + i] / 1e6))
                .collect();
            tracing::debug!(
                "    its refreshes asked what was written for {:.1} ms; read into copies because: {}; no reason given {:.2} MB",
                v(Count::AskUs) / 1e3,
                if whys.is_empty() { "nothing".to_owned() } else { whys.join(", ") },
                (v(Count::Read) - given).max(0.0) / 1e6,
            );
        }
        if (Count::Kept as usize..=Count::Into as usize).any(|i| c[i] > 0.0) {
            tracing::debug!(
                "    owned by the GPU: {:.0} refreshes of its host copies not made ({:.1} MB asked); {:.0} ranges shaders \
                 may write not compared ({:.1} MB); {:.1} of the title's copies done on the card between host copies \
                 ({:.2} MB); {:.3} MB written into its title memory by copies done there",
                v(Count::Kept),
                v(Count::KeptBytes) / 1e6,
                v(Count::Unbacked),
                v(Count::UnbackedBytes) / 1e6,
                v(Count::OnCard),
                v(Count::OnCardBytes) / 1e6,
                v(Count::Into) / 1e6,
            );
        }
    }
    {
        let owned: Vec<(usize, usize)> =
            owned_map().iter().filter(|(_, v)| v.1 == Owner::Pool).map(|(&s, v)| (s, v.0 - s)).collect();
        let [copies, bytes, windows] = crate::shadow::owned_copies();
        let refused: Vec<String> = REFUSED
            .iter()
            .zip(REFUSED_WORDS)
            .filter(|(n, _)| n.load(Relaxed) > 0)
            .map(|(n, w)| format!("{} {w}", n.load(Relaxed)))
            .collect();
        let [taken, taken_bytes] = taken_now();
        tracing::debug!(
            "  memory the GPU owns: {} alias pool ranges ({}) and {taken} taken buffers of the write-combined heap \
             ({:.1} MB); {copies} host copies alive in the card's memory ({:.1} MB), {windows} of them windows \
             outside buffers; since the start: {}",
            owned.len(),
            owned.iter().map(|(b, n)| format!("{b:#x}+{n:#x}")).collect::<Vec<_>>().join(", "),
            taken_bytes as f64 / 1e6,
            bytes as f64 / 1e6,
            if refused.is_empty() { "nothing went through title memory".to_owned() } else { refused.join("; ") },
        );
        if ANY_TAKEN.load(Relaxed) || STALE[0].load(Relaxed) > 0 {
            let frame = [STALE[2].swap(0, Relaxed), STALE[3].swap(0, Relaxed)];
            let readers = stale_readers();
            tracing::debug!(
                "  memory the GPU owns, title memory read inside taken buffers by readers with no path to the card \
                 (stale bytes): per frame {:.1} reads, {:.3} MB; since the start {} reads, {:.2} MB; by reader: {}",
                frame[0] as f64 / frames,
                frame[1] as f64 / 1e6 / frames,
                STALE[0].load(Relaxed),
                STALE[1].load(Relaxed) as f64 / 1e6,
                if readers.is_empty() {
                    "none".to_owned()
                } else {
                    readers.iter().take(12).map(|(at, n, b)| format!("{at} {n} reads {:.2} MB", *b as f64 / 1e6)).collect::<Vec<_>>().join(", ")
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_set_inline_and_overflow_contains_and_meets() {
        let set: RangeSet<2> = RangeSet::new();
        assert!(!set.contains(0x1000, 0x100));
        assert!(!set.meets(0x1000, 0x100));

        assert!(set.add(0x1000, 0x1000));
        // Duplicate or sub-range must be ignored.
        assert!(!set.add(0x1200, 0x400));
        assert_eq!(set.count.load(Relaxed), 1);

        assert!(set.contains(0x1000, 0x1000));
        assert!(set.contains(0x1FFF, 0));
        assert!(!set.contains(0x2000, 0));
        assert!(!set.contains(0x1800, 0x1000));
        assert!(set.meets(0x1800, 0x1000));
        assert!(set.meets(0x0800, 0x0801));
        assert!(!set.meets(0x0800, 0x0800));

        // Fill second inline slot and spill a third into overflow.
        assert!(set.add(0x4000, 0x1000));
        assert!(set.add(0x8000, 0x2000));
        assert_eq!(set.count.load(Relaxed), 3);
        assert!(!set.add(0x8100, 0x100));

        assert!(set.contains(0x4000, 0x100));
        assert!(set.contains(0x8000, 0x2000));
        assert!(set.meets(0x9FFF, 0x100));
        assert!(!set.meets(0xA000, 0x100));

        // Near usize::MAX must saturate cleanly without overflow.
        assert!(set.add(usize::MAX - 0xFF, 0x100));
        assert!(set.contains(usize::MAX - 0xFF, 0xFF));
        assert!(!set.contains(usize::MAX - 0x100, 0x100));
    }

    #[test]
    fn range_set_concurrent_publish_and_overflow_stress() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicBool;

        const ROUNDS: usize = 32;
        const WRITERS: usize = 2;
        const READERS: usize = 4;
        // Exceeds HEAP_INLINE (8) so every round crosses the inline-to-overflow boundary.
        const TOTAL: usize = HEAP_INLINE * 3;
        const STRIDE: usize = 0x10_0000;
        const LEN: usize = 0x1000;

        for _ in 0..ROUNDS {
            let set: RangeSet<HEAP_INLINE> = RangeSet::new();
            let published: [AtomicBool; TOTAL] = [const { AtomicBool::new(false) }; TOTAL];
            let done = AtomicBool::new(false);
            let writers_done = AtomicUsize::new(0);
            let start = Barrier::new(WRITERS + READERS);

            let (set_ref, published_ref, done_ref, writers_done_ref, start_ref) =
                (&set, &published, &done, &writers_done, &start);

            std::thread::scope(|s| {
                for r in 0..READERS {
                    s.spawn(move || {
                        let mut seen = [false; TOTAL];
                        start_ref.wait();
                        let mut iter = 0usize;
                        loop {
                            let finished = done_ref.load(Acquire);
                            // Low address below all ranges catches torn `(0, end)` slot visibility.
                            assert!(!set_ref.contains(0x1000, 0x100));
                            assert!(!set_ref.meets(0x1000, 0x100));

                            for k in 0..TOTAL {
                                let base = (k + 1) * STRIDE;
                                let gap = base + LEN + 0x1000;
                                assert!(!set_ref.contains(gap, 0x100));
                                assert!(!set_ref.meets(gap, 0x100));

                                let was_published = published_ref[k].load(Acquire);
                                let has = set_ref.contains(base, LEN);
                                let touches = set_ref.meets(base + LEN / 2, LEN);
                                if was_published {
                                    assert!(has, "published range {k} missing from contains");
                                    assert!(touches, "published range {k} missing from meets");
                                }
                                if seen[k] {
                                    assert!(has, "previously visible range {k} disappeared");
                                }
                                if has {
                                    seen[k] = true;
                                    // Exact boundaries must never be torn.
                                    assert!(set_ref.contains(base, 0));
                                    assert!(set_ref.contains(base + LEN - 1, 0));
                                    assert!(!set_ref.contains(base + LEN, 0));
                                    assert!(!set_ref.meets(base - 0x100, 0x100));
                                }
                            }

                            iter += 1;
                            if finished && iter > 2 {
                                break;
                            }
                            if (iter + r).is_multiple_of(8) {
                                std::thread::yield_now();
                            }
                        }
                        assert!(seen.iter().all(|&ok| ok));
                    });
                }

                for w in 0..WRITERS {
                    s.spawn(move || {
                        start_ref.wait();
                        for k in (w..TOTAL).step_by(WRITERS) {
                            let base = (k + 1) * STRIDE;
                            assert!(set_ref.add(base, LEN));
                            // Duplicate/sub-range insert under contention must be a no-op.
                            assert!(!set_ref.add(base + 0x100, 0x200));
                            published_ref[k].store(true, Release);
                        }
                        if writers_done_ref.fetch_add(1, Release) + 1 == WRITERS {
                            done_ref.store(true, Release);
                        }
                    });
                }
            });

            assert_eq!(set.count.load(Acquire), TOTAL);
            for k in 0..TOTAL {
                let base = (k + 1) * STRIDE;
                assert!(set.contains(base, LEN));
                assert!(set.meets(base + LEN - 1, 0x100));
                assert!(!set.contains(base + LEN, 1));
            }
        }
    }

    #[test]
    fn untake_clears_any_taken_when_last_buffer_released() {
        let start = 0x5555_0000_0000usize;
        assert!(take(start, 0x1000));
        assert!(ANY_TAKEN.load(Acquire));
        assert!(in_taken(start, 0x1000));
        assert!(touches_taken(start + 0x800, 0x1000));
        assert_eq!(untake(start), Some(start + 0x1000));
        assert!(!in_taken(start, 0x1000));
        assert!(!touches_taken(start, 0x1000));
        if TAKEN_NOW[0].load(Relaxed) == 0 {
            assert!(!ANY_TAKEN.load(Acquire));
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_range_set_vs_rwlock() {
        use std::time::Instant;

        let ranges = [
            (0x1_0000_0000usize, 0x4000_0000usize),
            (0x2_0000_0000usize, 0x4000_0000usize),
            (0x3_0000_0000usize, 0x4000_0000usize),
            (0x4_0000_0000usize, 0x4000_0000usize),
        ];
        let old: RwLock<Vec<(usize, usize)>> = RwLock::new(ranges.to_vec());
        let new: RangeSet<HEAP_INLINE> = RangeSet::new();
        for &(b, n) in &ranges {
            new.add(b, n);
        }

        let probes = [
            (0x1_1234_0000usize, 0x1000usize),
            (0x4_2000_0000usize, 0x4000usize),
            (0x9_0000_0000usize, 0x1000usize),
            (0x3_3FFF_F000usize, 0x1000usize),
        ];
        let threads = 8usize;
        let iters = 1_000_000usize;

        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        let end = at.saturating_add(len.max(1));
                        let ok = old
                            .read()
                            .unwrap()
                            .iter()
                            .any(|&(b, n)| b <= at && end <= b + n);
                        hits += usize::from(ok);
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    let mut hits = 0usize;
                    for i in 0..iters {
                        let (at, len) = probes[i & 3];
                        hits += usize::from(new.contains(at, len));
                    }
                    std::hint::black_box(hits);
                });
            }
        });
        let new_dt = t1.elapsed();

        eprintln!(
            "8T x {iters} queries (4 committed heaps): old(RwLock)={:.2} ms -> new(RangeSet)={:.2} ms, speedup={:.2}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }

    #[test]
    fn exec_read_spans_matches_reference_for_nested_and_adjacent_regions() {
        let mk = |base, len, protect| Region {
            base,
            len,
            kind: 0,
            flags: 0,
            protect,
            counts: [const { AtomicU64::new(0) }; COUNTS],
        };
        let regions = vec![
            mk(0x1000, 0x4000, 0),                    // outer non-exec-read
            mk(0x1400, 0x2000, GPU_EXECUTE_READ),     // nested exec-read [0x1400..0x3400)
            mk(0x2000, 0x0400, 0),                    // inner non-exec-read hole [0x2000..0x2400)
            mk(0x3400, 0x1000, GPU_EXECUTE_READ),     // adjacent separate exec-read [0x3400..0x4400)
            mk(0x3800, 0x0200, GPU_EXECUTE_READ),     // inner nested exec-read [0x3800..0x3a00)
        ];
        let spans = compute_exec_read_spans(&regions).expect("expected inline spans");
        let ref_check = |at: usize, len: usize| -> bool {
            let end = at.saturating_add(len.max(1));
            let Some(holder) = smallest(&regions, at) else {
                return false;
            };
            holder.protect & GPU_EXECUTE_READ != 0
                && end <= holder.base + holder.len
                && !regions.iter().any(|r| r.base > at && r.base < end && r.len < holder.len)
        };
        let fast_check = |at: usize, len: usize| -> bool {
            let end = at.saturating_add(len.max(1));
            spans.iter().any(|&(a, b)| a <= at && end <= b)
        };
        for at in (0x0f00..=0x4500).step_by(0x100) {
            for len in [0usize, 1, 0x100, 0x200, 0x400, 0x800, 0x1000] {
                assert_eq!(
                    fast_check(at, len),
                    ref_check(at, len),
                    "mismatch at={at:#x} len={len:#x} spans={spans:#x?}"
                );
            }
        }
    }

    #[test]
    fn owned_fast_cache_matches_btree_across_pool_and_taken_updates() {
        // Use distinct high virtual addresses so parallel tests cannot collide.
        let pool_base = 0x7000_1000_0000usize;
        let pool_len = 0x0010_0000usize;
        let taken_a = 0x7100_2000_0000usize;
        let taken_b = 0x7100_2008_0000usize;
        own(pool_base, pool_len, POOL.0, POOL.1, POOL.2, false);
        assert!(owned(pool_base + 0x100, 0x200));
        assert!(touches_owned(pool_base - 0x100, 0x200));
        assert!(!touches_taken(pool_base + 0x100, 0x200));
        assert_eq!(pool_range_of(pool_base + 0x400), Some((pool_base, pool_base + pool_len)));

        assert!(take(taken_a, 0x4000));
        assert!(take(taken_a + 0x5000, 0x2000)); // shares 64 KiB page with `taken_a`
        assert!(take(taken_b, 0x28000)); // spans multiple 64 KiB pages
        assert!(owned(taken_a + 0x100, 0x200));
        assert!(in_taken(taken_b, 0x28000));
        assert!(touches_taken(taken_a - 0x100, 0x200));
        assert!(!touches_taken(taken_a + 0x4000, 0x1000));
        assert!(!touches_taken(taken_a + 0x20000, 0x1000)); // empty 64 KiB page gap inside [taken_min, taken_max)
        assert!(!touches_owned(0x7200_0000_0000, 0x1000));

        assert!(untake(taken_a).is_some());
        assert!(!touches_taken(taken_a, 0x4000));
        assert!(in_taken(taken_a + 0x5000, 0x2000)); // shared page bit stays set!
        assert!(untake(taken_a + 0x5000).is_some());
        assert!(!touches_taken(taken_a, 0x10000));
        assert!(in_taken(taken_b + 0x100, 0x100));
        assert!(untake(taken_b).is_some());
        assert!(!touches_taken(taken_b, 0x28000));

        // Cut the pool away to restore global state.
        own(pool_base, pool_len, 0, 0, 0, false);
        assert_eq!(pool_range_of(pool_base + 0x400), None);
        assert!(!owned(pool_base + 0x100, 0x200));

        // Verify `pool_at` and `pool_snapshot` reflect cuts atomically without bumping placement.
        let pool_start = 0x7000_2000_0000usize;
        own(pool_start, 0x4_0000, POOL.0, POOL.1, POOL.2, false);
        let (pl, r) = pool_at(pool_start + 0x100).unwrap();
        assert_eq!(r, (pool_start, pool_start + 0x4_0000));
        let gen_before = pool_generation();
        own(pool_start + 0x1_0000, 0x1_0000, 0, 0, 0, false);
        assert!(pool_generation() > gen_before);
        assert_eq!(pool_at(pool_start + 0x100), Some((pl, (pool_start, pool_start + 0x1_0000))));
        assert_eq!(pool_at(pool_start + 0x1_0000), None);
        assert_eq!(while_placed((pool_start, pool_start + 0x1_0000), pl, || 42), Some(42));
        assert_eq!(while_placed((pool_start, pool_start + 0x1_0000), pl.wrapping_add(1), || 42), None);
        assert_eq!(while_placed((pool_start, pool_start + 0x2_0000), pl, || 42), None);
        assert_eq!(
            pool_snapshot(),
            (pl, vec![(pool_start, pool_start + 0x1_0000), (pool_start + 0x2_0000, pool_start + 0x4_0000)])
        );
        own(pool_start, 0x4_0000, 0, 0, 0, false);
    }

    #[test]
    fn pool_in_matches_pool_bounds_and_owner() {
        let mut map = BTreeMap::new();
        map.insert(0x1000usize, (0x2000usize, Owner::Pool));
        map.insert(0x3000usize, (0x4000usize, Owner::Taken));
        let pl = POOL_PLACEMENTS.load(Relaxed);
        assert_eq!(pool_in(&map, 0x0fff), None);
        assert_eq!(pool_in(&map, 0x1000), Some((pl, (0x1000, 0x2000))));
        assert_eq!(pool_in(&map, 0x1fff), Some((pl, (0x1000, 0x2000))));
        assert_eq!(pool_in(&map, 0x2000), None);
        assert_eq!(pool_in(&map, 0x3500), None);
    }

    #[test]
    fn taken_four_chunk_bitmap_and_tls_match_btree() {
        // Reuse chunk 0x7100 (disjoint offset above 0x7100_8000_0000) plus chunk
        // 0x7101 so parallel tests across this module stay within TAKEN_CHUNKS (4).
        let wc_start = 0x7100_8000_0000usize;
        let coh_start = 0x7101_1863_0000usize;
        let coloc_wc_a = 0x7100_9000_1000usize;
        let coloc_wc_b = 0x7100_9000_8000usize;
        let coloc_coh_a = 0x7101_4000_0800usize;
        let coloc_coh_b = 0x7101_4000_9000usize;
        let cross_start = 0x7100_FFFF_0000usize;
        let cross_len = 0x0003_0000usize; // [0x7100_FFFF_0000, 0x7101_0002_0000)

        let mut taken_starts = Vec::new();

        // WC-heap taken objects (stride 0x4_0000 maps all of them into the same
        // 64-set x 2-way TLS set to exercise 2-way hits + LRU replacement).
        for i in 0..8usize {
            let s = wc_start + i * 0x4_0000;
            assert!(take(s, 0x1_0000));
            taken_starts.push(s);
        }
        // Co-located WC objects sharing a single 64 KiB page.
        assert!(take(coloc_wc_a, 0x2000));
        assert!(take(coloc_wc_b, 0x3000));

        // > 80 taken objects in a disjoint 4 GiB chunk (reproduces the 75+ coherent
        // readback objects that previously overflowed TAKEN_OVERFLOW_INLINE = 32).
        const COH_COUNT: usize = 96;
        for i in 0..COH_COUNT {
            let s = coh_start + i * 0x2_0000;
            assert!(take(s, 0x4000));
            taken_starts.push(s);
        }
        // Co-located coherent objects sharing a single 64 KiB page.
        assert!(take(coloc_coh_a, 0x1800));
        assert!(take(coloc_coh_b, 0x2000));

        // Cross-4 GiB-boundary taken span covering tail of 0x7100 and head of 0x7101.
        assert!(take(cross_start, cross_len));

        assert_eq!(TAKEN_OVERFLOW_COUNT.load(Acquire), 0);
        assert!(TAKEN_CHUNK_COUNT.load(Acquire) <= TAKEN_CHUNKS);

        let assert_parity = |at: usize, len: usize| {
            let end = at.saturating_add(len.max(1));
            let (exp_all, exp_any, exp_touches_taken, exp_in_taken, exp_taken_in, exp_taken_meeting) = {
                let map = owned_map();
                let prev = map.range(..=at).next_back();
                let (all, any) = if let Some((_, &(e, _))) = prev
                    && e > at
                {
                    (end <= e, true)
                } else if let Some((&ns, _)) = map.range(at..).next()
                    && ns < end
                {
                    (false, true)
                } else {
                    (false, false)
                };
                let in_t = prev.is_some_and(|(_, &(e, o))| e >= end && o == Owner::Taken);
                let mut t_in = Vec::new();
                let mut t_meet = Vec::new();
                for (s, e, o) in meeting(&map, at, end) {
                    if o == Owner::Taken {
                        t_in.push((s.max(at), e.min(end)));
                        t_meet.push(s);
                    }
                }
                let touches_t = !t_meet.is_empty();
                (all, any, touches_t, in_t, t_in, t_meet)
            };
            // Probe twice so the second pass verifies O(1) 64x2-way TLS hits.
            for pass in 0..2 {
                assert_eq!(ownership(at, len), (exp_all, exp_any), "ownership pass={pass} at={at:#x} len={len:#x}");
                assert_eq!(owned(at, len), exp_all, "owned pass={pass} at={at:#x} len={len:#x}");
                assert_eq!(touches_owned(at, len), exp_any, "touches_owned pass={pass} at={at:#x} len={len:#x}");
                assert_eq!(touches_taken(at, len), exp_touches_taken, "touches_taken pass={pass} at={at:#x} len={len:#x}");
                assert_eq!(in_taken(at, len), exp_in_taken, "in_taken pass={pass} at={at:#x} len={len:#x}");
                assert_eq!(taken_in(at, end), exp_taken_in, "taken_in pass={pass} at={at:#x} len={len:#x}");
                assert_eq!(taken_meeting(at, len), exp_taken_meeting, "taken_meeting pass={pass} at={at:#x} len={len:#x}");
            }
        };

        // Empty 64 KiB gaps inside both chunks and untracked chunks must be fast-empty.
        assert!(taken_pages_empty(wc_start + 0x2_0000, wc_start + 0x3_0000));
        assert!(taken_pages_empty(coh_start + 0x1_0000, coh_start + 0x2_0000));
        assert!(taken_pages_empty(0x7200_0000_0000, 0x7200_0004_0000));
        assert!(taken_pages_empty(0x7101_FFFF_0000, 0x7102_0001_0000));
        assert!(!taken_pages_empty(cross_start, cross_start + 0x1000));
        assert!(!taken_pages_empty(0x7101_0001_0000, 0x7101_0002_0000));

        // Parity across WC objects (also hammers same-set 2-way TLS eviction).
        for i in 0..8usize {
            let s = wc_start + i * 0x4_0000;
            assert_parity(s, 0x1_0000);
            assert_parity(s + 0x400, 0x800);
            assert_parity(s - 0x400, 0x800);
            assert_parity(s + 0x1_0000, 0x1_0000);
            assert_parity(s + 0x2_0000, 0x1_0000);
        }
        // Parity across all 96 coherent objects and their interleaved empty pages.
        for i in 0..COH_COUNT {
            let s = coh_start + i * 0x2_0000;
            assert_parity(s, 0x4000);
            assert_parity(s + 0x4000, 0x1000);
            assert_parity(s + 0x1_0000, 0x4000);
        }
        // Parity across co-located same-64 KiB-page pairs.
        for &(a, a_len, b, b_len) in &[
            (coloc_wc_a, 0x2000, coloc_wc_b, 0x3000),
            (coloc_coh_a, 0x1800, coloc_coh_b, 0x2000),
        ] {
            assert_parity(a, a_len);
            assert_parity(a + a_len, b - (a + a_len));
            assert_parity(b, b_len);
            assert_parity(a, (b + b_len) - a);
        }
        // Parity across cross-4 GiB span and boundary queries.
        assert_parity(cross_start - 0x1_0000, 0x1_0000);
        assert_parity(cross_start - 0x1000, 0x2000);
        assert_parity(cross_start, 0x1_0000);
        assert_parity(0x7100_FFFF_F000, 0x2000);
        assert_parity(0x7101_0000_0000, 0x2_0000);
        assert_parity(cross_start, cross_len);
        assert_parity(cross_start + cross_len - 0x1000, 0x2000);
        assert_parity(cross_start + cross_len, 0x1_0000);
        assert_parity(0x7101_FFFF_0000, 0x2_0000);
        assert_parity(0x7200_0000_0000, 0x4000);

        // Removing one co-located object must NOT clear the shared 64 KiB page bit.
        assert!(untake(coloc_wc_a).is_some());
        assert!(untake(coloc_coh_a).is_some());
        assert_eq!(TAKEN_OVERFLOW_COUNT.load(Acquire), 0);
        assert!(!taken_pages_empty(coloc_wc_b, coloc_wc_b + 0x3000));
        assert!(!taken_pages_empty(coloc_coh_b, coloc_coh_b + 0x2000));
        assert_parity(coloc_wc_a, 0x2000);
        assert_parity(coloc_wc_b, 0x3000);
        assert_parity(coloc_coh_a, 0x1800);
        assert_parity(coloc_coh_b, 0x2000);

        // Removing the second co-located object must clear the shared 64 KiB page bit.
        assert!(untake(coloc_wc_b).is_some());
        assert!(untake(coloc_coh_b).is_some());
        assert!(taken_pages_empty(0x7100_9000_0000, 0x7100_9001_0000));
        assert!(taken_pages_empty(0x7101_4000_0000, 0x7101_4001_0000));
        assert_parity(coloc_wc_b, 0x3000);
        assert_parity(coloc_coh_b, 0x2000);

        // Removing the cross-4 GiB span clears both chunks' boundary pages.
        assert!(untake(cross_start).is_some());
        assert!(taken_pages_empty(cross_start, cross_start + cross_len));
        assert_parity(cross_start, cross_len);
        assert_parity(0x7100_FFFF_F000, 0x2000);

        // Clean up all remaining test objects and verify zero overflow.
        for s in taken_starts {
            assert!(untake(s).is_some());
        }
        assert_eq!(TAKEN_OVERFLOW_COUNT.load(Acquire), 0);
        assert!(taken_pages_empty(wc_start, wc_start + 8 * 0x4_0000));
        assert!(taken_pages_empty(coh_start, coh_start + COH_COUNT * 0x2_0000));
        assert_parity(wc_start, 0x1_0000);
        assert_parity(coh_start, 0x4000);
    }

    #[test]
    fn split_graphics_heap_l0_plan_excludes_cards_own_and_multi_read() {
        // Hard physics guardrails: Frame Heaps 4/5 (gpu_only) and multi_gpu_read NEVER enter L0.
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 0x20000, true, false, false, true).tier,
            GraphicsHeapTier::L1GpuOnly
        );
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 0x20000, false, true, true, true).tier,
            GraphicsHeapTier::L1GpuOnly
        );
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 0x20000, false, false, false, true).tier,
            GraphicsHeapTier::ReBarWriteOnly
        );
        assert_eq!(
            classify_graphics_heap_subrange(0x10000, 0x20000, false, true, false, true).tier,
            GraphicsHeapTier::L0CpuReadOnce
        );
        assert_eq!(
            classify_graphics_heap_subrange(0x11000, 0x10000, false, true, false, true).tier,
            GraphicsHeapTier::HostFallback
        );

        // `cards_own` expanded outward to 64 KiB page boundaries so NO L0 heap shares a page.
        let runs = [(0x1000_0000u64, 0x1010_0000u64)];
        let cards = [(0x1003_2000usize, 0x1005_E000usize)];
        let planned = plan_l0_subranges_from_runs(&runs, &cards, true);
        assert_eq!(planned.len(), 2);
        assert_eq!((planned[0].base, planned[0].size), (0x1000_0000, 0x3_0000));
        assert_eq!((planned[1].base, planned[1].size), (0x1006_0000, 0xA_0000));
        for p in &planned {
            assert_eq!(p.tier, GraphicsHeapTier::L0CpuReadOnce);
            assert!(p.open_existing_aligned);
            let pend = p.base + p.size;
            assert!(pend <= 0x1003_0000 || p.base >= 0x1006_0000);
        }

        // Live VirtualAlloc check: contiguous RW 64 KiB sub-ranges succeed; unaligned rejected.
        // SAFETY: allocates and immediately releases a 128 KiB private test buffer.
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            };
            let p = VirtualAlloc(std::ptr::null(), 0x20000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!p.is_null());
            let buf_addr = p as usize;
            assert!(query_open_existing_heap_ready(buf_addr, 0x20000));
            assert!(!query_open_existing_heap_ready(buf_addr + 0x1000, 0x10000));
            assert_eq!(committed_rw_runs_64k(buf_addr, buf_addr + 0x20000), vec![(buf_addr, buf_addr + 0x20000)]);
            VirtualFree(p, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn split_vad_runs_64k_splits_allocation_bases_clamps_and_skips_tiny() {
        let regions = [
            // Same AllocationBase across two contiguous segments -> merges into 0x1000_0000..0x1010_0000.
            VmRegionInfo {
                allocation_base: 0x1000_0000,
                base: 0x0FFF_0000, // clamped to lo = 0x1000_0000
                size: 0x0009_0000,
                committed_rw_non_guard: true,
                is_private_or_mapped: true,
            },
            VmRegionInfo {
                allocation_base: 0x1000_0000,
                base: 0x1008_0000,
                size: 0x0008_0000,
                committed_rw_non_guard: true,
                is_private_or_mapped: true,
            },
            // Adjacent DIFFERENT AllocationBase (0x1010_0000) -> MUST split!
            VmRegionInfo {
                allocation_base: 0x1010_0000,
                base: 0x1010_0000,
                size: 0x0008_0000,
                committed_rw_non_guard: true,
                is_private_or_mapped: true,
            },
            // Tiny 128 KiB VAD (< 256 KiB L0_MIN_VAD_BYTES) -> MUST be skipped.
            VmRegionInfo {
                allocation_base: 0x1018_0000,
                base: 0x1018_0000,
                size: 0x0002_0000,
                committed_rw_non_guard: true,
                is_private_or_mapped: true,
            },
            // Non-private/mapped (e.g. MEM_IMAGE) -> breaks run.
            VmRegionInfo {
                allocation_base: 0x101A_0000,
                base: 0x101A_0000,
                size: 0x0010_0000,
                committed_rw_non_guard: true,
                is_private_or_mapped: false,
            },
            // Non-RW/guard region inside same AllocationBase -> breaks run.
            VmRegionInfo {
                allocation_base: 0x102A_0000,
                base: 0x102A_0000,
                size: 0x0004_0000,
                committed_rw_non_guard: false,
                is_private_or_mapped: true,
            },
            // Valid tail clamped to hi = 0x1034_0000.
            VmRegionInfo {
                allocation_base: 0x102A_0000,
                base: 0x102E_0000,
                size: 0x0010_0000,
                committed_rw_non_guard: true,
                is_private_or_mapped: true,
            },
        ];
        let got = split_vad_runs_64k(0x1000_0000, 0x1034_0000, &regions, L0_MIN_VAD_BYTES);
        assert_eq!(
            got,
            vec![
                (0x1000_0000, 0x1010_0000),
                (0x1010_0000, 0x1018_0000),
                (0x102E_0000, 0x1034_0000),
            ]
        );
        // Unaligned bounds clamp inward to 64 KiB pages.
        let clamped = split_vad_runs_64k(0x1000_1000, 0x100F_F000, &regions, L0_MIN_VAD_BYTES);
        assert_eq!(clamped, vec![(0x1001_0000, 0x100F_0000)]);

        // Live Windows check: 256 KiB passes `L0_MIN_VAD_BYTES`, 128 KiB is skipped.
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            };
            let small = VirtualAlloc(std::ptr::null(), 128 << 10, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            let big = VirtualAlloc(std::ptr::null(), 256 << 10, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!small.is_null() && !big.is_null());
            assert!(committed_rw_vad_runs_64k(small as usize, small as usize + (128 << 10), L0_MIN_VAD_BYTES).is_empty());
            assert_eq!(
                committed_rw_vad_runs_64k(big as usize, big as usize + (256 << 10), L0_MIN_VAD_BYTES),
                vec![(big as usize, big as usize + (256 << 10))]
            );
            VirtualFree(small, 0, MEM_RELEASE);
            VirtualFree(big, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn forget_freed_drops_stale_overlapping_entries_and_reports_exec_read() {
        let make = |base, len, protect| Region {
            base,
            len,
            kind: 0,
            flags: 0,
            protect,
            counts: [const { AtomicU64::new(0) }; COUNTS],
        };
        let mut list = vec![
            make(0x1000, 0x2000, GPU_EXECUTE_READ),
            make(0x4000, 0x1000, 0),
            make(0x6000, 0x1000, 0),
        ];
        assert!(forget_freed(&mut list, 0x1000, 0x4000));
        let kept: Vec<(usize, usize)> = list.iter().map(|r| (r.base, r.len)).collect();
        assert_eq!(kept, vec![(0x6000, 0x1000)]);

        // Exact same `(base, len)` is preserved for in-place update; non-exec removal returns false.
        let mut list2 = vec![make(0x1000, 0x2000, 0), make(0x1800, 0x0400, 0)];
        assert!(!forget_freed(&mut list2, 0x1000, 0x2000));
        let kept2: Vec<(usize, usize)> = list2.iter().map(|r| (r.base, r.len)).collect();
        assert_eq!(kept2, vec![(0x1000, 0x2000)]);
    }

    #[test]
    fn taken_parts_returns_sorted_clipped_disjoint_subranges() {
        const BASE: usize = 0x7e00_0500_0000;
        assert!(taken_parts(BASE, 0).is_empty());
        assert!(taken_parts(usize::MAX, 16).is_empty());
        assert!(take(BASE + 0x100, 0x100));
        assert!(take(BASE + 0x300, 0x080));
        // Disjoint ranges.
        assert!(taken_parts(BASE, 0x100).is_empty());
        assert!(taken_parts(BASE + 0x200, 0x100).is_empty());
        assert!(taken_parts(BASE + 0x380, 0x100).is_empty());
        // Full overlap (query inside taken buffer).
        assert_eq!(taken_parts(BASE + 0x120, 0x40), vec![(BASE + 0x120, BASE + 0x160)]);
        // Partial left overlap.
        assert_eq!(taken_parts(BASE + 0x080, 0x100), vec![(BASE + 0x100, BASE + 0x180)]);
        // Partial right overlap.
        assert_eq!(taken_parts(BASE + 0x180, 0x100), vec![(BASE + 0x180, BASE + 0x200)]);
        // Middle split (taken buffer strictly inside query).
        assert_eq!(taken_parts(BASE + 0x2c0, 0x100), vec![(BASE + 0x300, BASE + 0x380)]);
        // Multiple taken buffers returned strictly ascending.
        assert_eq!(
            taken_parts(BASE + 0x080, 0x400),
            vec![(BASE + 0x100, BASE + 0x200), (BASE + 0x300, BASE + 0x380)]
        );
        assert!(untake(BASE + 0x100).is_some());
        assert!(untake(BASE + 0x300).is_some());
        assert!(taken_parts(BASE + 0x080, 0x400).is_empty());
    }

    #[test]
    fn takes_held_blocks_concurrent_take_and_coalesces_nesting() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Duration;

        const ADDR: usize = 0x7e00_0600_0000;
        let entered = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let ok = Arc::new(AtomicBool::new(false));

        let outer = TakesHeld::new();
        let inner = TakesHeld::new();
        let (entered_t, done_t, ok_t) = (Arc::clone(&entered), Arc::clone(&done), Arc::clone(&ok));
        let handle = std::thread::spawn(move || {
            entered_t.store(true, Ordering::Release);
            let taken = take(ADDR, 0x80);
            ok_t.store(taken, Ordering::Release);
            done_t.store(true, Ordering::Release);
        });
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(25));
        assert!(!done.load(Ordering::Acquire), "take must wait while nested TakesHeld is held");
        drop(inner);
        std::thread::sleep(Duration::from_millis(15));
        assert!(!done.load(Ordering::Acquire), "take must wait until outer TakesHeld drops");
        drop(outer);
        handle.join().unwrap();
        assert!(done.load(Ordering::Acquire));
        assert!(ok.load(Ordering::Acquire));
        assert_eq!(taken_parts(ADDR, 0x80), vec![(ADDR, ADDR + 0x80)]);
        assert!(untake(ADDR).is_some());
    }
}
