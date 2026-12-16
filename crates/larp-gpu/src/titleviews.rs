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
static VIEWS_GEN: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT: OnceLock<Mutex<Arc<[(usize, usize)]>>> = OnceLock::new();

fn snapshot_lock() -> std::sync::MutexGuard<'static, Arc<[(usize, usize)]>> {
    SNAPSHOT
        .get_or_init(|| Mutex::new(Arc::from([])))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn publish_snapshot(views: &BTreeMap<usize, (usize, usize, u64)>) {
    let mut coalesced: Vec<(usize, usize)> = Vec::with_capacity(views.len().min(64));
    for (&base, &(bytes, ..)) in views {
        if bytes == 0 {
            continue;
        }
        let end = base.saturating_add(bytes);
        match coalesced.last_mut() {
            Some((_, prev_end)) if base <= *prev_end => {
                *prev_end = (*prev_end).max(end);
            }
            _ => coalesced.push((base, end)),
        }
    }
    let arc: Arc<[(usize, usize)]> = Arc::from(coalesced);
    *snapshot_lock() = arc;
    VIEWS_GEN.fetch_add(1, Ordering::Release);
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
    /// By section handle: aligned views indexed by `(section_offset, at)`.
    by_section: crate::host::FastMap<usize, SectionViews>,
}

static VIEWS: OnceLock<Mutex<Views>> = OnceLock::new();

/// The unit of [`Views::by_section`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

impl Views {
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
        .get_or_init(|| {
            Mutex::new(Views {
                views: BTreeMap::new(),
                by_section: crate::host::FastMap::default(),
            })
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    {
        let mut v = views();
        if let Some(old) = v.views.insert(at, (len, section, offset)) {
            v.index(at, old, false);
        }
        v.index(at, (len, section, offset), true);
        publish_snapshot(&v.views);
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
        }
    }
    publish_snapshot(&v.views);
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Lock-free TLS-cached coalesced interval lookup (`W8C-4` `#1260`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    let cur_gen = VIEWS_GEN.load(Ordering::Acquire);
    let end = at.saturating_add(len.max(1));
    LOCAL_SNAP.with_borrow_mut(|(local_gen, snap)| {
        if *local_gen != cur_gen {
            *snap = snapshot_lock().clone();
            *local_gen = cur_gen;
        }
        let idx = snap.partition_point(|&(start, _)| start <= at);
        if idx == 0 {
            return false;
        }
        let (start, hi) = snap[idx - 1];
        start <= at && hi >= end
    })
}
