//! The title's views of its physical pages, as the runtime maps them
//! (`larp_hle` xmem: each allocation of physical pages a section, each
//! mapping a view of consecutive pages of it): which title memory views
//! show now ([`shown`], what makes it readable in place), and which other
//! addresses show the same bytes ([`aliases_of_block`], for the write
//! guards).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Monotonic generation bumped on every `title_memory_view` / `views_gone` mutation
/// so `shown()` checks an immutable coalesced sorted interval snapshot cached in TLS
/// with ZERO mutex locks on the hot path (`W8C-4` `#1260`).
///
/// Updates maintain `Views::coalesced` incrementally in O(log M) and only publish
/// a new `Arc<[(usize, usize)]>` once two consecutive slow-path reads observe the
/// same generation, eliminating the O(N^2) rebuild stall during 50k-view bursts
/// (`When::Reset` / `XMemMapPhysicalPages`).
static VIEWS_GEN: AtomicU64 = AtomicU64::new(0);
static PUBLISHED_GEN: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT: OnceLock<Mutex<(u64, Arc<[(usize, usize)]>)>> = OnceLock::new();

fn snapshot_lock() -> std::sync::MutexGuard<'static, (u64, Arc<[(usize, usize)]>)> {
    SNAPSHOT
        .get_or_init(|| Mutex::new((0, Arc::from([]))))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[inline]
fn slice_contains(snap: &[(usize, usize)], at: usize, end: usize) -> bool {
    let idx = snap.partition_point(|&(start, _)| start <= at);
    if idx == 0 {
        return false;
    }
    let (start, hi) = snap[idx - 1];
    start <= at && hi >= end
}

#[inline]
fn coalesced_contains(coalesced: &BTreeMap<usize, usize>, at: usize, end: usize) -> bool {
    coalesced
        .range(..=at)
        .next_back()
        .is_some_and(|(&start, &hi)| start <= at && hi >= end)
}

fn coalesced_insert(coalesced: &mut BTreeMap<usize, usize>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    let mut lo = start;
    let mut hi = end;
    if let Some((&ps, &pe)) = coalesced.range(..=lo).next_back()
        && pe >= lo
    {
        coalesced.remove(&ps);
        lo = lo.min(ps);
        hi = hi.max(pe);
    }
    while let Some((&ns, &ne)) = coalesced.range(lo..=hi).next() {
        coalesced.remove(&ns);
        hi = hi.max(ne);
    }
    coalesced.insert(lo, hi);
}

fn coalesced_remove_disjoint(coalesced: &mut BTreeMap<usize, usize>, start: usize, end: usize) -> bool {
    if start >= end {
        return true;
    }
    let Some((&cs, &ce)) = coalesced.range(..=start).next_back() else {
        return false;
    };
    if ce < end {
        return false;
    }
    coalesced.remove(&cs);
    if cs < start {
        coalesced.insert(cs, start);
    }
    if end < ce {
        coalesced.insert(end, ce);
    }
    true
}

fn views_overlap_neighbor(views: &BTreeMap<usize, (usize, usize, u64)>, at: usize, end: usize) -> bool {
    if let Some((&prev_base, &(prev_len, ..))) = views.range(..at).next_back()
        && prev_base.saturating_add(prev_len) > at
    {
        return true;
    }
    if let Some((&next_base, _)) = views.range(at.saturating_add(1)..).next()
        && next_base < end
    {
        return true;
    }
    false
}

thread_local! {
    static LOCAL_SNAP: std::cell::RefCell<(u64, Arc<[(usize, usize)]>)> =
        std::cell::RefCell::new((u64::MAX, Arc::from([])));
}

struct SectionViews {
    /// Sorted by `(section_offset, va_at) -> aligned_len` for O(log N) insert/remove
    /// and O(1) bounded alias range lookup even with 50k × 64 KiB leaf views (`V3-1.1.4`).
    entries: BTreeMap<(u64, usize), usize>,
    max_len: usize,
}

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// Disjoint, non-adjacent coalesced `[start, end)` intervals kept in sync in O(log M).
    coalesced: BTreeMap<usize, usize>,
    /// True once an overlapping view is inserted until `ensure_coalesced` verifies disjointness.
    has_overlap: bool,
    /// True if `coalesced` must be rebuilt from `views` before reading/publishing.
    coalesced_dirty: bool,
    /// Current mutation epoch (always mirrors `VIEWS_GEN` while locked).
    epoch: u64,
    /// Last `epoch` observed by a slow-path `shown()` call; snapshot publishes once quiet.
    seen_epoch: u64,
    /// By section handle: aligned views indexed by `(section_offset, at)`.
    by_section: crate::host::FastMap<usize, SectionViews>,
}

static VIEWS: OnceLock<Mutex<Views>> = OnceLock::new();

/// The unit of [`Views::by_section`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

impl Views {
    fn new() -> Self {
        Self {
            views: BTreeMap::new(),
            coalesced: BTreeMap::new(),
            has_overlap: false,
            coalesced_dirty: false,
            epoch: 0,
            seen_epoch: u64::MAX,
            by_section: crate::host::FastMap::default(),
        }
    }

    fn ensure_coalesced(&mut self) {
        if !self.coalesced_dirty {
            return;
        }
        self.coalesced.clear();
        let mut overlap = false;
        let mut cur: Option<(usize, usize)> = None;
        let mut raw_prev_end = 0usize;
        for (&base, &(bytes, ..)) in &self.views {
            if bytes == 0 {
                continue;
            }
            if base < raw_prev_end {
                overlap = true;
            }
            let end = base.saturating_add(bytes);
            raw_prev_end = raw_prev_end.max(end);
            match cur {
                Some((cs, ce)) if base <= ce => cur = Some((cs, ce.max(end))),
                Some((cs, ce)) => {
                    self.coalesced.insert(cs, ce);
                    cur = Some((base, end));
                }
                None => cur = Some((base, end)),
            }
        }
        if let Some((cs, ce)) = cur {
            self.coalesced.insert(cs, ce);
        }
        self.has_overlap = overlap;
        self.coalesced_dirty = false;
    }

    fn note_inserted(&mut self, at: usize, len: usize, old_len: Option<usize>) {
        if let Some(prev_len) = old_len
            && prev_len > 0
            && !self.coalesced_dirty
        {
            if self.has_overlap {
                self.coalesced_dirty = true;
            } else if !coalesced_remove_disjoint(&mut self.coalesced, at, at.saturating_add(prev_len)) {
                self.coalesced_dirty = true;
            }
        }
        if len > 0 {
            let end = at.saturating_add(len);
            if !self.has_overlap && views_overlap_neighbor(&self.views, at, end) {
                self.has_overlap = true;
            }
            if !self.coalesced_dirty {
                coalesced_insert(&mut self.coalesced, at, end);
            }
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn bump_gen(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        VIEWS_GEN.store(self.epoch, Ordering::Release);
    }

    fn note_removed(&mut self, base: usize, len: usize) {
        if len == 0 || self.coalesced_dirty {
            return;
        }
        if self.has_overlap || !coalesced_remove_disjoint(&mut self.coalesced, base, base.saturating_add(len)) {
            self.coalesced_dirty = true;
        }
    }

    fn publish_now(&mut self) -> (u64, Arc<[(usize, usize)]>) {
        self.ensure_coalesced();
        let vec: Vec<(usize, usize)> = self.coalesced.iter().map(|(&s, &e)| (s, e)).collect();
        let arc: Arc<[(usize, usize)]> = Arc::from(vec);
        let epoch = self.epoch;
        *snapshot_lock() = (epoch, arc.clone());
        PUBLISHED_GEN.store(epoch, Ordering::Release);
        (epoch, arc)
    }

    /// Adds (or, with `add` false, removes) the aligned view at `at`
    /// in [`Views::by_section`]. Views not aligned to blocks are left out.
    fn index(&mut self, at: usize, (len, section, offset): (usize, usize, u64), add: bool) {
        if at % ALIAS_BLOCK != 0 || offset % ALIAS_BLOCK as u64 != 0 {
            return;
        }
        let aligned_len = (len / ALIAS_BLOCK) * ALIAS_BLOCK;
        if aligned_len == 0 {
            return;
        }
        if add {
            let sec = self
                .by_section
                .entry(section)
                .or_insert_with(|| SectionViews { entries: BTreeMap::new(), max_len: 0 });
            sec.entries.insert((offset, at), aligned_len);
            if aligned_len > sec.max_len {
                sec.max_len = aligned_len;
            }
        } else if let Some(sec) = self.by_section.get_mut(&section) {
            sec.entries.remove(&(offset, at));
            if sec.entries.is_empty() {
                self.by_section.remove(&section);
            }
        }
    }
}

/// The other addresses (block starts) whose views show the same section
/// bytes as the block at `block` (a block start), if a view holds it.
pub(crate) fn aliases_of_block(block: usize) -> Vec<usize> {
    let v = views();
    let Some((&base, &(_, section, offset))) = v.views.range(..=block).next_back().filter(|(b, w)| **b + w.0 > block)
    else {
        return Vec::new();
    };
    let sec_off = offset + (block - base) as u64;
    if sec_off % ALIAS_BLOCK as u64 != 0 {
        return Vec::new();
    }
    let Some(sec) = v.by_section.get(&section) else {
        return Vec::new();
    };
    if sec.entries.len() <= 1 {
        return Vec::new();
    }
    let lo = sec_off.saturating_sub(sec.max_len as u64);
    let mut out = Vec::new();
    for (&(v_off, v_at), &v_len) in sec.entries.range((lo, 0)..=(sec_off, usize::MAX)) {
        if sec_off >= v_off && sec_off < v_off + v_len as u64 {
            let alias = v_at + (sec_off - v_off) as usize;
            if alias != block && !out.contains(&alias) {
                out.push(alias);
            }
        }
    }
    out
}

/// For each block of `[at, at + len)` (block starts, from the one `at`
/// lies in): the other addresses that show its bytes, as
/// [`aliases_of_block`] gives them, where they are fewer than `fewer_than`
/// (else none). One look at the views for the whole range: a view's blocks
/// follow one another, so the view a block lies in is looked up again only
/// past the end of the last one.
pub(crate) fn aliases_of_range(
    at: usize,
    len: usize,
    fewer_than: usize,
    mut each: impl FnMut(usize),
) {
    if len == 0 {
        return;
    }
    let v = views();
    let first = at / ALIAS_BLOCK;
    let end = at.saturating_add(len).div_ceil(ALIAS_BLOCK);
    // The view the last block lay in: its base and (bytes, section, offset).
    let mut view: Option<(usize, (usize, usize, u64))> = None;
    let mut scratch: Vec<usize> = Vec::new();
    let mut b = first;
    while b < end {
        let block = b * ALIAS_BLOCK;
        if !view.is_some_and(|(base, w)| base <= block && base + w.0 > block) {
            view = v
                .views
                .range(..=block)
                .next_back()
                .filter(|(base, w)| **base + w.0 > block)
                .map(|(&base, &w)| (base, w));
        }
        let Some((base, (v_bytes, section, offset))) = view else {
            b += 1;
            continue;
        };
        let Some(sec) = v.by_section.get(&section) else {
            let view_end_b = base.saturating_add(v_bytes).div_ceil(ALIAS_BLOCK);
            b = view_end_b.max(b + 1);
            continue;
        };
        if sec.entries.len() <= 1 {
            let view_end_b = base.saturating_add(v_bytes).div_ceil(ALIAS_BLOCK);
            b = view_end_b.max(b + 1);
            continue;
        }
        let sec_off = offset + (block - base) as u64;
        if sec_off % ALIAS_BLOCK as u64 == 0 {
            let lo = sec_off.saturating_sub(sec.max_len as u64);
            scratch.clear();
            for (&(v_off, v_at), &v_len) in sec.entries.range((lo, 0)..=(sec_off, usize::MAX)) {
                if sec_off >= v_off && sec_off < v_off + v_len as u64 {
                    let alias = v_at + (sec_off - v_off) as usize;
                    if alias != block && !scratch.contains(&alias) {
                        scratch.push(alias);
                    }
                }
            }
            if scratch.len() < fewer_than {
                for &alias in &scratch {
                    each(alias);
                }
            }
        }
        b += 1;
    }
}

fn views() -> std::sync::MutexGuard<'static, Views> {
    VIEWS
        .get_or_init(|| Mutex::new(Views::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    {
        let mut v = views();
        let old = v.views.insert(at, (len, section, offset));
        let old_len = old.map(|o| o.0);
        if let Some(old) = old {
            v.index(at, old, false);
        }
        v.index(at, (len, section, offset), true);
        v.note_inserted(at, len, old_len);
        VIEWS_GEN.store(v.epoch, Ordering::Release);
    }
    // Writable from now on: guarded blocks at other addresses of these
    // bytes are noted written (`crate::watch`; not under our lock, which
    // the guards take after their own).
    crate::watch::views_mapped(at, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    let mut v = views();
    if v.views.is_empty() {
        return;
    }
    let end = at.saturating_add(len);
    let first = v.views.range(..=at).next_back().filter(|(base, view)| *base + view.0 > at).map(|(base, _)| *base);
    let gone: Vec<usize> = first.into_iter().chain(v.views.range(at.saturating_add(1)..end).map(|(base, _)| *base)).collect();
    if gone.is_empty() {
        return;
    }
    for base in gone {
        if let Some(view) = v.views.remove(&base) {
            v.index(base, view, false);
            v.note_removed(base, view.0);
        }
    }
    v.bump_gen();
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Lock-free TLS-cached coalesced interval lookup (`W8C-4` `#1260`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    let cur_gen = VIEWS_GEN.load(Ordering::Acquire);
    let end = at.saturating_add(len.max(1));
    let fast = LOCAL_SNAP.with_borrow(|(local_gen, snap)| {
        (*local_gen == cur_gen).then(|| slice_contains(snap, at, end))
    });
    if let Some(ans) = fast {
        return ans;
    }
    if PUBLISHED_GEN.load(Ordering::Acquire) == cur_gen {
        let copied = {
            let g = snapshot_lock();
            (g.0 == cur_gen).then(|| (g.0, g.1.clone()))
        };
        if let Some((epoch, arc)) = copied {
            let ans = slice_contains(&arc, at, end);
            LOCAL_SNAP.with_borrow_mut(|slot| {
                *slot = (epoch, arc);
            });
            return ans;
        }
    }
    let (ans, published) = {
        let mut v = views();
        v.ensure_coalesced();
        let ans = coalesced_contains(&v.coalesced, at, end);
        let pub_now = if v.seen_epoch == v.epoch && PUBLISHED_GEN.load(Ordering::Acquire) != v.epoch {
            Some(v.publish_now())
        } else {
            v.seen_epoch = v.epoch;
            None
        };
        (ans, pub_now)
    };
    if let Some((epoch, arc)) = published {
        LOCAL_SNAP.with_borrow_mut(|slot| {
            *slot = (epoch, arc);
        });
    }
    ans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_coalesced(views: &BTreeMap<usize, (usize, usize, u64)>) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (&base, &(bytes, ..)) in views {
            if bytes == 0 {
                continue;
            }
            let end = base.saturating_add(bytes);
            match out.last_mut() {
                Some((_, prev_end)) if base <= *prev_end => *prev_end = (*prev_end).max(end),
                _ => out.push((base, end)),
            }
        }
        out
    }

    fn as_vec(coalesced: &BTreeMap<usize, usize>) -> Vec<(usize, usize)> {
        coalesced.iter().map(|(&s, &e)| (s, e)).collect()
    }

    #[test]
    fn incremental_coalesced_matches_naive_disjoint_and_adjacent() {
        let mut v = Views::new();
        let ops: &[(bool, usize, usize)] = &[
            (true, 0x1_0000, 0x1_0000),
            (true, 0x3_0000, 0x1_0000),
            (true, 0x2_0000, 0x1_0000), // bridges into [0x1_0000, 0x4_0000)
            (false, 0x2_0000, 0x1_0000), // splits into two intervals
            (true, 0x2_0000, 0x0_8000), // extends left only
            (true, 0x2_0000, 0x1_0000), // grows replace, bridges again
            (true, 0x2_0000, 0x0_4000), // shrinks replace
            (false, 0x1_0000, 0x1_0000), // trims left
            (false, 0x3_0000, 0x1_0000), // trims right
            (false, 0x2_0000, 0x0_4000), // removes last
        ];
        for &(add, at, len) in ops {
            if add {
                let old = v.views.insert(at, (len, 1, 0));
                v.note_inserted(at, len, old.map(|o| o.0));
            } else if let Some(old) = v.views.remove(&at) {
                v.note_removed(at, old.0);
            }
            v.ensure_coalesced();
            assert_eq!(as_vec(&v.coalesced), naive_coalesced(&v.views));
            assert!(!v.has_overlap);
        }
    }

    #[test]
    fn incremental_coalesced_handles_overlaps_and_recovers() {
        let mut v = Views::new();
        let add = |v: &mut Views, at: usize, len: usize| {
            let old = v.views.insert(at, (len, 1, 0));
            v.note_inserted(at, len, old.map(|o| o.0));
            v.ensure_coalesced();
            assert_eq!(as_vec(&v.coalesced), naive_coalesced(&v.views));
        };
        add(&mut v, 0x1_0000, 0x2_0000);
        add(&mut v, 0x2_0000, 0x2_0000);
        assert!(v.has_overlap);
        // Removing one overlapping view marks dirty and rebuilds exact state.
        let old = v.views.remove(&0x2_0000).unwrap();
        v.note_removed(0x2_0000, old.0);
        v.ensure_coalesced();
        assert_eq!(as_vec(&v.coalesced), naive_coalesced(&v.views));
        assert!(!v.has_overlap);
    }

    #[test]
    fn fifty_thousand_leaf_views_stay_sub_quadratic() {
        let mut v = Views::new();
        let n = 50_000usize;
        let t0 = std::time::Instant::now();
        for i in 0..n {
            let at = 0x1_0000_0000 + i * 0x1_0000;
            let old = v.views.insert(at, (0x1_0000, 1, (i * 0x1_0000) as u64));
            v.note_inserted(at, 0x1_0000, old.map(|o| o.0));
        }
        assert!(t0.elapsed() < std::time::Duration::from_secs(2), "took {:?}", t0.elapsed());
        assert_eq!(v.coalesced.len(), 1);
        assert!(coalesced_contains(&v.coalesced, 0x1_0000_0000, 0x1_0000_0000 + n * 0x1_0000));
        assert!(!coalesced_contains(&v.coalesced, 0x1_0000_0000, 0x1_0000_0000 + n * 0x1_0000 + 1));
    }
}
