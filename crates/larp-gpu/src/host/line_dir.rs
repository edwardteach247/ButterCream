//! `V5-D2` Lock-Free 64 KiB Page-Epoch Directory fronting `LINE: Mutex<Line>`:
//!
//! `plan_card_order`, `late_blocked`, `wait_for_planned_fills`, `late_met`,
//! `flights_write`, and `flights_write_only` frequently check whether CPU-side
//! title memory ranges overlap any in-flight GPU shader/copy-back/read-back
//! write tracked inside `LINE`. Taking `LINE.lock()` and cloning `line.written`
//! / `line.by_copy` on every submission costs `~86.5 us/submit` (`~3.04 ms/f`
//! on `larp-submit`) even when zero pages overlap.
//!
//! [`LineDir`] maintains a direct-mapped 65,536-slot atomic 64 KiB page-epoch
//! table (`512 KiB`) indexed by mixed page number plus a monotonic
//! `completed_epoch` watermark:
//! - Publishers (`execute_late` / `execute_own`, under `LINE`) allocate a
//!   strictly ascending `write_epoch`, publish every touched 64 KiB page via
//!   `slots[idx].fetch_max(write_epoch, Release)` (or `overflow_epoch` for
//!   spans > 256 MiB), and record `write_epoch` on `WriteFlightMeta`.
//! - Landers (`relay_land_batch`, under `LINE`, strictly after CPU writebacks
//!   and `line.written` / `IN_AIR` removal) advance
//!   `completed_epoch.fetch_max(safe_write_epoch, Release)` where
//!   `safe_write_epoch = oldest_live_write_epoch - 1` (or `next_write_epoch`
//!   when no write flights remain).
//! - Lock-free readers load `completed = completed_epoch.load(Acquire)` FIRST,
//!   then check `overflow_epoch > completed` and each queried page's
//!   `slots[idx].load(Acquire) > completed`. Because `completed` only increases
//!   and stays `< E` for the entire lifetime of any live flight with epoch `E`,
//!   returning `false` proves ZERO overlap with zero false negatives and skips
//!   `LINE.lock()` completely. Any hit (or hash collision, wide query, or
//!   `LARP_LINE_DIR=0`) seamlessly falls back to `LINE.lock()`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

/// 64 KiB page granularity (`1 << 16 = 65536` bytes).
pub(crate) const PAGE_SHIFT: u32 = 16;
/// Direct-mapped slot count (`65,536 * 8 B = 512 KiB`).
const SLOT_COUNT: usize = 1 << 16;
const SLOT_MASK: usize = SLOT_COUNT - 1;
/// Ranges larger than `4096 * 64 KiB = 256 MiB` bump `overflow_epoch` in `O(1)`.
const MAX_DIRECT_WRITE_PAGES: usize = 4096;
/// Queries larger than `64 * 64 KiB = 4 MiB` conservatively fall back to `LINE.lock()`.
const MAX_DIRECT_QUERY_PAGES: usize = 64;

#[repr(align(64))]
struct CachePadded<T>(T);

#[inline(always)]
fn slot_index(page: usize) -> usize {
    // Mix upper address bits (48-bit Windows/Xbox VA) into 16 bits to avoid
    // aliasing across 4 GiB-strided heaps.
    let p = page as u64;
    let mixed = p ^ (p >> 16) ^ (p >> 32);
    (mixed as usize) & SLOT_MASK
}

const STAT_FAST_HITS: usize = 0;
const STAT_FALLBACKS: usize = 1;
const STAT_PUBLISHES: usize = 2;
const STAT_LANDINGS: usize = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct LineDirStats {
    pub(crate) fast_hits: u64,
    pub(crate) fallbacks: u64,
    pub(crate) publishes: u64,
    pub(crate) landings: u64,
}

/// Lock-free 64 KiB page-epoch filter fronting `LINE.written`.
pub(crate) struct LineDir {
    completed_epoch: CachePadded<AtomicU64>,
    overflow_epoch: CachePadded<AtomicU64>,
    stats: CachePadded<[AtomicU64; 4]>,
    slots: Box<[AtomicU64]>,
}

impl LineDir {
    pub(crate) fn new() -> Self {
        let mut slots = Vec::with_capacity(SLOT_COUNT);
        slots.resize_with(SLOT_COUNT, || AtomicU64::new(0));
        Self {
            completed_epoch: CachePadded(AtomicU64::new(0)),
            overflow_epoch: CachePadded(AtomicU64::new(0)),
            stats: CachePadded([const { AtomicU64::new(0) }; 4]),
            slots: slots.into_boxed_slice(),
        }
    }

    /// Publishes `[from, to)` at strictly ascending `write_epoch` before the
    /// write flight becomes visible to lock-free readers.
    #[inline]
    pub(crate) fn publish_range(&self, write_epoch: u64, from: usize, to: usize) {
        if write_epoch == 0 || from >= to {
            return;
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        let count = last_page - first_page + 1;
        if count > MAX_DIRECT_WRITE_PAGES {
            self.overflow_epoch.0.fetch_max(write_epoch, Ordering::Release);
        } else {
            for page in first_page..=last_page {
                self.slots[slot_index(page)].fetch_max(write_epoch, Ordering::Release);
            }
        }
    }

    /// Publishes all `(from, to)` write ranges belonging to `write_epoch`.
    #[inline]
    pub(crate) fn publish_ranges(
        &self,
        write_epoch: u64,
        ranges: impl IntoIterator<Item = (usize, usize)>,
    ) {
        if write_epoch == 0 {
            return;
        }
        let mut published = false;
        for (from, to) in ranges {
            if from < to {
                self.publish_range(write_epoch, from, to);
                published = true;
            }
        }
        if published {
            self.stats.0[STAT_PUBLISHES].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Advances the completed write-epoch watermark to `safe_write_epoch`
    /// (`oldest_live_write_epoch - 1`, or `next_write_epoch` when empty)
    /// strictly AFTER CPU writebacks and `LINE.written` / `IN_AIR` removal.
    #[inline]
    pub(crate) fn mark_landed(&self, safe_write_epoch: u64) {
        if safe_write_epoch == 0 {
            return;
        }
        let prev = self.completed_epoch.0.fetch_max(safe_write_epoch, Ordering::Release);
        if safe_write_epoch > prev {
            self.stats.0[STAT_LANDINGS].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Lock-free conservative overlap predicate for `[from, to)`.
    ///
    /// - Returns `false` ONLY when it is mathematically guaranteed that NO
    ///   currently live write flight in `LINE.written` overlaps `[from, to)`.
    /// - Returns `true` on real overlap, direct-mapped hash collision, active
    ///   >256 MiB overflow write, or >4 MiB query span (caller falls back to
    ///   exact `LINE.lock()` check).
    #[inline]
    pub(crate) fn may_overlap(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return false;
        }
        // Load `completed` FIRST (`Acquire`) so any write published before this
        // call with `epoch > completed` is guaranteed visible in `overflow_epoch`
        // or `slots[idx]`.
        let completed = self.completed_epoch.0.load(Ordering::Acquire);
        if self.overflow_epoch.0.load(Ordering::Acquire) > completed {
            self.stats.0[STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let first_page = from >> PAGE_SHIFT;
        let last_page = (to - 1) >> PAGE_SHIFT;
        let count = last_page - first_page + 1;
        if count > MAX_DIRECT_QUERY_PAGES {
            self.stats.0[STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
            return true;
        }
        for page in first_page..=last_page {
            if self.slots[slot_index(page)].load(Ordering::Acquire) > completed {
                self.stats.0[STAT_FALLBACKS].fetch_add(1, Ordering::Relaxed);
                return true;
            }
        }
        self.stats.0[STAT_FAST_HITS].fetch_add(1, Ordering::Relaxed);
        false
    }

    #[allow(dead_code)]
    pub(crate) fn stats(&self) -> LineDirStats {
        LineDirStats {
            fast_hits: self.stats.0[STAT_FAST_HITS].load(Ordering::Relaxed),
            fallbacks: self.stats.0[STAT_FALLBACKS].load(Ordering::Relaxed),
            publishes: self.stats.0[STAT_PUBLISHES].load(Ordering::Relaxed),
            landings: self.stats.0[STAT_LANDINGS].load(Ordering::Relaxed),
        }
    }
}

/// Kill switch `LARP_LINE_DIR=1|0` (default ON; `=0` forces fallback to `LINE.lock()`).
static ENABLED_CACHE: AtomicU8 = AtomicU8::new(0);

#[inline(always)]
pub(crate) fn enabled() -> bool {
    match ENABLED_CACHE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init_enabled(),
    }
}

#[cold]
#[inline(never)]
fn init_enabled() -> bool {
    let on = !matches!(
        std::env::var("LARP_LINE_DIR").ok().as_deref().map(str::trim),
        Some("0" | "false" | "FALSE" | "off" | "OFF" | "no" | "NO")
    );
    ENABLED_CACHE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    tracing::info!(on, "line_dir: lock-free 64 KiB page-epoch directory (LARP_LINE_DIR)");
    on
}

static GLOBAL: OnceLock<LineDir> = OnceLock::new();

#[inline]
fn global() -> &'static LineDir {
    GLOBAL.get_or_init(LineDir::new)
}

#[inline]
pub(crate) fn publish_ranges(
    write_epoch: u64,
    ranges: impl IntoIterator<Item = (usize, usize)>,
) {
    if !enabled() {
        return;
    }
    global().publish_ranges(write_epoch, ranges);
}

#[inline]
pub(crate) fn mark_landed(safe_write_epoch: u64) {
    if !enabled() {
        return;
    }
    if let Some(dir) = GLOBAL.get() {
        dir.mark_landed(safe_write_epoch);
    }
}

#[inline]
pub(crate) fn may_overlap(from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    if !enabled() {
        return true;
    }
    match GLOBAL.get() {
        Some(dir) => dir.may_overlap(from, to),
        None => false,
    }
}

#[allow(dead_code)]
pub(crate) fn stats() -> LineDirStats {
    match GLOBAL.get() {
        Some(dir) => dir.stats(),
        None => LineDirStats { fast_hits: 0, fallbacks: 0, publishes: 0, landings: 0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};

    #[test]
    fn basic_publish_overlap_disjoint_and_o1_landing() {
        let dir = LineDir::new();
        assert!(!dir.may_overlap(0x1000, 0x2000));
        assert!(!dir.may_overlap(0x1000, 0x1000)); // empty range

        // Flight epoch 1 writes [0x10_0000, 0x12_0001) -> pages 0x10, 0x11, 0x12.
        dir.publish_ranges(1, [(0x10_0000, 0x12_0001)]);
        assert!(dir.may_overlap(0x10_0000, 0x10_0010));
        assert!(dir.may_overlap(0x11_8000, 0x11_9000));
        assert!(dir.may_overlap(0x12_0000, 0x12_0001));
        // Adjacent untouched pages 0x0F and 0x13 are guaranteed disjoint.
        assert!(!dir.may_overlap(0x0F_0000, 0x10_0000));
        assert!(!dir.may_overlap(0x13_0000, 0x14_0000));

        // Flight epoch 2 writes page 0x20.
        dir.publish_ranges(2, [(0x20_0000, 0x20_1000)]);
        assert!(dir.may_overlap(0x20_0000, 0x20_0100));

        // Out-of-order landing: flight 2 lands while flight 1 is still live ->
        // safe_write_epoch remains 0, so both stay conservatively visible (zero false negatives).
        dir.mark_landed(0);
        assert!(dir.may_overlap(0x10_0000, 0x10_0010));
        assert!(dir.may_overlap(0x20_0000, 0x20_0100));

        // Flight 1 lands -> safe_write_epoch advances to 1: page 0x10..0x12 clears in O(1),
        // while epoch 2 (page 0x20) remains live!
        dir.mark_landed(1);
        assert!(!dir.may_overlap(0x10_0000, 0x12_0001));
        assert!(dir.may_overlap(0x20_0000, 0x20_0100));

        // Flight 2 lands -> safe_write_epoch advances to 2: everything clears in O(1).
        dir.mark_landed(2);
        assert!(!dir.may_overlap(0x20_0000, 0x20_0100));
        let s = dir.stats();
        assert_eq!(s.publishes, 2);
        assert_eq!(s.landings, 2);
        assert!(s.fast_hits >= 5);
        assert!(s.fallbacks >= 6);
    }

    #[test]
    fn overflow_write_and_wide_query_fail_closed() {
        let dir = LineDir::new();
        // > 4096 pages (300 MiB) triggers overflow_epoch at epoch 5.
        dir.publish_ranges(5, [(0x1_0000_0000, 0x1_0000_0000 + (300 << 20))]);
        // Every non-empty query conservatively returns true until epoch 5 lands.
        assert!(dir.may_overlap(0x50_0000, 0x50_0100));
        assert!(dir.may_overlap(0x9000_0000, 0x9000_0004));
        dir.mark_landed(4);
        assert!(dir.may_overlap(0x50_0000, 0x50_0100));
        dir.mark_landed(5);
        assert!(!dir.may_overlap(0x50_0000, 0x50_0100));

        // Wide query (> 64 pages = > 4 MiB) always fails closed even when empty.
        assert!(dir.may_overlap(0x100_0000, 0x100_0000 + (5 << 20)));
    }

    #[test]
    fn multithreaded_stress_zero_false_negatives() {
        // Models exact `LINE` synchronization: a mutex guards `(next_epoch, live_flights)`.
        // Publishers allocate ascending epochs and publish into `LineDir` under the mutex;
        // landers remove arbitrary flights (including out of order) and advance
        // `LineDir::mark_landed(oldest - 1)` under the mutex.
        // Readers snapshot a live flight's range while holding the mutex (proving it is
        // live before the query), drop the mutex, OR verify that for any flight kept
        // live across the query, `may_overlap` NEVER returns `false`!
        #[derive(Default)]
        struct Model {
            next_epoch: u64,
            /// `(epoch, ranges, pinned_readers)` - a flight is not landed while pinned.
            live: Vec<(u64, Vec<(usize, usize)>, bool)>,
        }

        let dir = Arc::new(LineDir::new());
        let model = Arc::new(Mutex::new(Model::default()));
        let stop = Arc::new(AtomicBool::new(false));

        // 2 producer threads publishing writes in hot bands [0x1000_0000..0x1800_0000).
        let mut producers = Vec::new();
        for tid in 0..2usize {
            let dir = Arc::clone(&dir);
            let model = Arc::clone(&model);
            producers.push(std::thread::spawn(move || {
                let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ ((tid as u64 + 1) << 32);
                for _ in 0..1500 {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let page = ((state >> 20) as usize) & 0x3FF; // 1024 pages in hot band
                    let span_pages = (((state >> 12) as usize) & 3) + 1;
                    let from = 0x1000_0000usize + (page << PAGE_SHIFT) + (((state >> 4) as usize) & 0xFF0);
                    let to = from + (span_pages << PAGE_SHIFT);
                    let ranges = vec![(from, to)];
                    {
                        let mut m = model.lock().unwrap();
                        m.next_epoch += 1;
                        let epoch = m.next_epoch;
                        dir.publish_ranges(epoch, ranges.iter().copied());
                        m.live.push((epoch, ranges, false));
                    }
                    if (state & 3) == 0 {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        // 1 lander thread removing unpinned flights (sometimes out of order!) and
        // advancing `mark_landed(safe_write_epoch)`.
        let lander = {
            let dir = Arc::clone(&dir);
            let model = Arc::clone(&model);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut rng = 0x1234_5678_9ABC_DEF0u64;
                while !stop.load(Ordering::Relaxed) || !model.lock().unwrap().live.is_empty() {
                    let mut m = model.lock().unwrap();
                    if !m.live.is_empty() {
                        rng = rng.wrapping_mul(2862933555777941757).wrapping_add(3037000493);
                        // Pick either oldest or second-oldest unpinned flight to test out-of-order landings.
                        let pick = if m.live.len() >= 2 && (rng & 1) == 1 && !m.live[1].2 {
                            Some(1)
                        } else if !m.live[0].2 {
                            Some(0)
                        } else {
                            m.live.iter().position(|f| !f.2)
                        };
                        if let Some(idx) = pick {
                            m.live.remove(idx);
                            let safe = match m.live.first() {
                                Some(&(oldest_epoch, _, _)) => oldest_epoch - 1,
                                None => m.next_epoch,
                            };
                            dir.mark_landed(safe);
                        }
                    }
                    drop(m);
                    std::thread::yield_now();
                }
            })
        };

        // 4 concurrent lock-free reader threads verifying:
        // (a) ZERO false negatives on pinned live flights (guaranteed live across query)
        // (b) Cold disjoint band [0x8000_0000..0x8100_0000) hits the fast path (`false`).
        let mut readers = Vec::new();
        for tid in 0..4usize {
            let dir = Arc::clone(&dir);
            let model = Arc::clone(&model);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut checked_live = 0u64;
                let mut cold_hits = 0u64;
                let mut iter = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    // Cold untouched page band -> must pass lock-free fast path.
                    let cold_addr = 0x8000_0000usize + (((iter + tid * 37) & 0xFF) << PAGE_SHIFT);
                    assert!(
                        !dir.may_overlap(cold_addr, cold_addr + 256),
                        "untouched cold page should not alias hot band"
                    );
                    cold_hits += 1;

                    // Pin one live flight so it cannot land during our lock-free query.
                    let pinned = {
                        let mut m = model.lock().unwrap();
                        if let Some(pos) = m.live.iter().position(|f| !f.2) {
                            m.live[pos].2 = true;
                            Some((m.live[pos].0, m.live[pos].1[0]))
                        } else {
                            None
                        }
                    };
                    if let Some((epoch, (from, to))) = pinned {
                        // Lock-free query OUTSIDE mutex MUST return `true`!
                        assert!(
                            dir.may_overlap(from, to),
                            "FALSE NEGATIVE for live epoch {epoch} range {from:#x}..{to:#x}"
                        );
                        // Sub-range at end of write MUST also return `true`!
                        assert!(
                            dir.may_overlap(to - 1, to),
                            "FALSE NEGATIVE at tail byte for live epoch {epoch}"
                        );
                        checked_live += 1;
                        let mut m = model.lock().unwrap();
                        if let Some(f) = m.live.iter_mut().find(|f| f.0 == epoch) {
                            f.2 = false;
                        }
                    }
                    iter = iter.wrapping_add(1);
                }
                (checked_live, cold_hits)
            }));
        }

        for p in producers {
            p.join().expect("producer completed");
        }
        stop.store(true, Ordering::Release);
        let mut total_checked = 0u64;
        let mut total_cold = 0u64;
        for r in readers {
            let (c, h) = r.join().expect("reader completed");
            total_checked += c;
            total_cold += h;
        }
        lander.join().expect("lander completed");

        assert!(total_checked > 0, "readers must exercise live overlap checks");
        assert!(total_cold > 0, "readers must exercise lock-free cold fast hits");
        // After all flights land, hot band must clear cleanly in O(1).
        for page in 0..1024usize {
            let addr = 0x1000_0000usize + (page << PAGE_SHIFT);
            assert!(!dir.may_overlap(addr, addr + 64), "hot page {page} did not clear on land");
        }
    }
}
