//! `LARP_CAP_GUARD` (default `1`; `0`/`off` disables; `verify` verifies carried
//! views and eviction decisions against the table) and `LARP_SHAPE_CAP=<n>`
//! (optional test hook to exercise cap-full behavior earlier than 4,194,304 shapes).
//!
//! Ported from Gimzzy larp v4.0.4 (`descriptor/bound.rs`) with ButterCream
//! zero-overhead fast-path gating:
//! - While placed-view shapes remain below the cap (`!placed_active()`), hot
//!   descriptor bind paths (`quick`, `take`, `find`, `view_at`, `carried_bytes`)
//!   perform only a single L1-cached relaxed atomic load and pay zero `rdtsc`,
//!   `USED`, or `MARKS` overhead.
//! - Once any placed view spills into the global `Views` table, `LARP_CAP_GUARD=1`
//!   preserves carried fast paths (`CarryFramed` + `CarryBytes`), tracks per-entry
//!   recency across writes/reads/binds, permanently keeps long-lived entries
//!   (used past `SPAN` frames after creation), bounds idle one-frame placed entries
//!   to `BOUND` (`1 << 19`), and retains evicted entries in a bounded `grave` +
//!   `pinned` fallback so stale records recover seamlessly instead of turning null.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Maximum live one-frame placed table entries before idle entries are retired.
pub(super) const BOUND: usize = 1 << 19;
/// Idle frames before an unused placed table entry may be retired.
pub(super) const AGE: u64 = 300;
/// Bounded grave capacity (max entries kept for late recovery — 64k ring keeps RAM bounded).
pub(super) const GRAVE: usize = 1 << 16;
/// Minimum entries kept in the grave before age-based trimming.
pub(super) const GRAVE_MIN: usize = 1 << 14;
/// Minimum frames a retired entry stays in the grave.
pub(super) const GRAVE_FRAMES: u64 = 3600;
/// Entries reused past `SPAN` frames after creation are promoted to long-lived.
pub(super) const SPAN: u64 = 4;

const MARK_PAGE: usize = 1 << 12;
const MARK_PAGES: usize = 1 << 14;

/// Set true once at least one placed view has spilled into the `Views` table
/// while the guard is active. Keeps normal pre-cap descriptor binds zero-cost.
static PLACED_ACTIVE: AtomicBool = AtomicBool::new(false);

#[inline(always)]
pub(super) fn placed_active() -> bool {
    PLACED_ACTIVE.load(Relaxed)
}

#[inline]
pub(super) fn note_placed_active() {
    if !PLACED_ACTIVE.load(Relaxed) {
        PLACED_ACTIVE.store(true, Relaxed);
    }
}

/// Number of placed table entries ended (`verify`: would have ended) since start.
static ENDS: AtomicU64 = AtomicU64::new(0);

/// Per table entry: `(generation << 32) | (ends_seq & 0xFFFF_FFFF)` when ended by the bound; 0 = unmarked.
static MARKS: [OnceLock<Box<[AtomicU64]>>; MARK_PAGES] = [const { OnceLock::new() }; MARK_PAGES];

/// Per table entry: frame + 1 of last bind (updated lock-free on any bind path).
static USED: [OnceLock<Box<[AtomicU64]>>; MARK_PAGES] = [const { OnceLock::new() }; MARK_PAGES];

pub(super) fn mark(i: u32, generation: u32) {
    let Some(page) = MARKS.get(i as usize / MARK_PAGE) else {
        return;
    };
    if generation == 0 {
        if let Some(p) = page.get() {
            p[i as usize % MARK_PAGE].store(0, Relaxed);
        }
        return;
    }
    let p = page.get_or_init(|| (0..MARK_PAGE).map(|_| AtomicU64::new(0)).collect());
    let n = ENDS.fetch_add(1, Relaxed) + 1;
    p[i as usize % MARK_PAGE].store(u64::from(generation) << 32 | (n & 0xFFFF_FFFF), Relaxed);
}

#[inline]
pub(super) fn touch(i: u32) {
    let Some(page) = USED.get(i as usize / MARK_PAGE) else {
        return;
    };
    let p = page.get_or_init(|| (0..MARK_PAGE).map(|_| AtomicU64::new(0)).collect());
    let now = crate::frame::current() + 1;
    let used = &p[i as usize % MARK_PAGE];
    if used.load(Relaxed) != now {
        used.store(now, Relaxed);
    }
}

pub(super) fn last_bind(i: u32) -> u64 {
    USED.get(i as usize / MARK_PAGE)
        .and_then(OnceLock::get)
        .map_or(0, |p| p[i as usize % MARK_PAGE].load(Relaxed))
}

/// Returns `(ended_generation, still_in_grave_window)`.
pub(super) fn marked(i: u32) -> (u32, bool) {
    let Some(p) = MARKS.get(i as usize / MARK_PAGE).and_then(OnceLock::get) else {
        return (0, false);
    };
    let v = p[i as usize % MARK_PAGE].load(Relaxed);
    if v == 0 {
        return (0, false);
    }
    let since = (ENDS.load(Relaxed) & 0xFFFF_FFFF).wrapping_sub(v & 0xFFFF_FFFF) & 0xFFFF_FFFF;
    ((v >> 32) as u32, since < GRAVE as u64)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Guard {
    Off,
    Verify,
    On,
}

struct Switches {
    report: bool,
    guard: Guard,
    cap: usize,
}

fn parse_guard(raw: Option<&str>) -> Guard {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => Guard::Off,
        Some("verify") => Guard::Verify,
        None | Some("") | Some("1" | "on" | "true") => Guard::On,
        Some(other) => {
            tracing::warn!("LARP_CAP_GUARD={other:?}: expected 0, 1, or verify; using 1");
            Guard::On
        }
    }
}

static GUARD_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cold]
#[inline(never)]
fn switches_init() -> &'static Switches {
    switches_lock()
}

fn switches_lock() -> &'static Switches {
    static S: OnceLock<Switches> = OnceLock::new();
    S.get_or_init(|| {
        let report = std::env::var("LARP_HEAP_BOUND")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "report" | "1" | "on"));
        let guard = parse_guard(std::env::var("LARP_CAP_GUARD").ok().as_deref());
        let cap_max = if super::setnames::on() {
            super::setnames::FRAMED_SHAPE as usize
        } else {
            super::SHAPES
        };
        let cap = std::env::var("LARP_SHAPE_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map_or(cap_max, |n| n.min(cap_max));
        if report || guard == Guard::Verify || cap != cap_max {
            tracing::info!(
                "LARP_CAP_GUARD={guard:?} LARP_HEAP_BOUND={} LARP_SHAPE_CAP={cap} (bound={BOUND}, age={AGE}, span={SPAN})",
                if report { "report" } else { "off" },
            );
        } else if guard == Guard::Off {
            tracing::info!("LARP_CAP_GUARD=0: cap guard disabled");
        }
        let encoded = match guard {
            Guard::Off => 1,
            Guard::On => 2,
            Guard::Verify => 3,
        };
        GUARD_CACHE.store(encoded, std::sync::atomic::Ordering::Release);
        Switches { report, guard, cap }
    })
}

#[inline]
fn switches() -> &'static Switches {
    switches_lock()
}

#[inline(always)]
pub(super) fn guard() -> Guard {
    match GUARD_CACHE.load(std::sync::atomic::Ordering::Relaxed) {
        2 => Guard::On,
        1 => Guard::Off,
        3 => Guard::Verify,
        _ => switches_init().guard,
    }
}

#[inline(always)]
pub(super) fn reporting() -> bool {
    let s = switches();
    s.report || s.guard == Guard::Verify
}

#[inline(always)]
pub(super) fn cap() -> usize {
    switches().cap
}

#[derive(Clone, Copy)]
pub(super) enum C {
    GuardFramed,
    GuardBytes,
    GuardBytesWould,
    GuardServed,
    GuardChecked,
    GuardDiffer,
    BoundEnded,
    BoundKept,
    BoundLongLived,
    BoundUsed,
    BoundRead,
    BoundRecovered,
    BoundWouldRecover,
    GravePinned,
    GraveLeft,
    End,
}

const N: usize = C::End as usize;
static TOTAL: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

#[inline]
pub(super) fn add(c: C) {
    TOTAL[c as usize].fetch_add(1, Relaxed);
}

pub(super) fn shapes_reached(shapes: usize) {
    let cap = cap();
    for (k, percent) in [50usize, 75, 90, 100].into_iter().enumerate() {
        let at = (cap / 100 * percent).max(1);
        if shapes == at || (percent == 100 && shapes == cap) {
            static ONCE: [std::sync::Once; 4] = [const { std::sync::Once::new() }; 4];
            ONCE[k].call_once(|| {
                tracing::warn!(
                    shapes,
                    cap,
                    frame = crate::frame::current(),
                    "placed views' shapes reached {percent}% of cap (guard={:?})",
                    guard(),
                );
            });
        }
    }
}

static LAST_LOG: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// Periodic 60 s summary when reporting/verify is active, or when any must-be-zero
/// invariant tripped while the guard was active.
pub(crate) fn tick() {
    let report = reporting();
    let bad = TOTAL[C::GuardDiffer as usize].load(Relaxed) + TOTAL[C::BoundUsed as usize].load(Relaxed);
    if !report && bad == 0 {
        return;
    }
    let now = std::time::Instant::now();
    {
        let Ok(mut last) = LAST_LOG.try_lock() else {
            return;
        };
        match *last {
            Some(prev) if now.duration_since(prev).as_secs() < 60 => return,
            _ => *last = Some(now),
        }
    }
    log_summary("60s");
}

pub(super) fn log_summary(when: &str) {
    let t = |c: C| TOTAL[c as usize].load(Relaxed);
    let (shapes, list_len, placed_live, grave_len, pinned_len, kept_good) = {
        let Ok(v) = super::VIEWS.try_read() else {
            return;
        };
        (
            v.shapes,
            v.list.len(),
            v.placed_live,
            v.grave.len(),
            v.pinned.as_ref().map_or(0, |p| p.len()),
            v.placed_kept,
        )
    };
    tracing::info!(
        "cap guard (LARP_CAP_GUARD={:?}) {when}: shapes {shapes}/{}, table {list_len}, placed_live {placed_live} (bound {BOUND}), \
         carried(framed {}, bytes {}, would {}), served {}, checked {}, ended {}, kept {}, long_lived {kept_good}, \
         recovered {} (would {}), grave {grave_len} (left {}, pinned {pinned_len}); \
         MUST BE ZERO: views_differing {}, bound_used {}, bound_read {}",
        guard(),
        cap(),
        t(C::GuardFramed),
        t(C::GuardBytes),
        t(C::GuardBytesWould),
        t(C::GuardServed),
        t(C::GuardChecked),
        t(C::BoundEnded),
        t(C::BoundKept),
        t(C::BoundRecovered),
        t(C::BoundWouldRecover),
        t(C::GraveLeft),
        t(C::GuardDiffer),
        t(C::BoundUsed),
        t(C::BoundRead),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_guard_modes() {
        assert_eq!(parse_guard(None), Guard::On);
        assert_eq!(parse_guard(Some("")), Guard::On);
        assert_eq!(parse_guard(Some("1")), Guard::On);
        assert_eq!(parse_guard(Some("on")), Guard::On);
        assert_eq!(parse_guard(Some("0")), Guard::Off);
        assert_eq!(parse_guard(Some("off")), Guard::Off);
        assert_eq!(parse_guard(Some("verify")), Guard::Verify);
    }

    #[test]
    fn mark_and_clear_generation() {
        let idx = 42_001;
        mark(idx, 7);
        let (gen_id, in_grave) = marked(idx);
        assert_eq!(gen_id, 7);
        assert!(in_grave);
        mark(idx, 0);
        assert_eq!(marked(idx), (0, false));
    }
}
