//! `LARP_RT_PARALLEL_BUILDS` (on by default, `0` turns it off; the Atlas package's
//! Loom C50A, C65A, C66 and C67A, GPL-3.0-or-later, with LarpCeption `a521335`
//! `rt_post_global(is_compute_list)` & `LARP_BARRIERS_SORTED_RT` O(M log K) coalesced
//! sorted VA interval tracking): back-to-back host ray-tracing build calls of the
//! same level overlap on the GPU.
//!
//! Each build call (`crate::rt::record_jobs`) is normally fenced by a barrier before
//! and after its builds. With this switch on, the barrier after a pure-BLAS or
//! pure-TLAS call (with no card-copied compacted sizes) is held on the list
//! ([`defer`]) together with the GPU VA ranges `[start, end)` its builds write
//! (destinations and scratch). When the next call is of the same level and writes
//! disjoint VA ranges with no intervening title commands, [`prepare`] skips its
//! pre-build barrier and merges its ranges into the held set so both calls execute
//! side-by-side on the GPU. Any other GPU work, title barrier, level switch, range
//! overlap, compaction copy, or list close calls [`settle`] first to emit the held
//! enhanced global barrier.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release}};

use super::{
    ACCESS_COPY_SOURCE, ACCESS_RTAS_READ, ACCESS_RTAS_WRITE, ACCESS_SHADER_RESOURCE,
    ACCESS_UNORDERED_ACCESS, Global, SYNC_ALL, SYNC_ALL_SHADING, SYNC_BUILD_RTAS,
    SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_COPY_RTAS, SYNC_RAYTRACING,
};
use crate::host::HostList;

fn env_on_by_default(name: &str) -> bool {
    !std::env::var(name).is_ok_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

/// Whether `LARP_RT_PARALLEL_BUILDS` is on (default ON; `=0` disables).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_on_by_default("LARP_RT_PARALLEL_BUILDS");
        tracing::info!(
            on,
            "ray tracing: back-to-back same-level build overlap (LARP_RT_PARALLEL_BUILDS, Atlas Loom C50A/C66/C67A + LarpCeption a521335)"
        );
        on
    })
}

/// Whether sorted/coalesced O(M log K) RT range overlap tracking is on (`LARP_BARRIERS_SORTED_RT`, default ON).
fn sorted_rt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on_by_default("LARP_BARRIERS_SORTED_RT"))
}

/// A host list's held post-build RT barrier state.
#[derive(Default)]
pub(crate) struct RtState {
    held: AtomicBool,
    inner: Mutex<Held>,
}

impl RtState {
    #[inline(always)]
    pub(super) fn has_held(&self) -> bool {
        self.held.load(Acquire)
    }
}

#[derive(Default)]
struct Held {
    /// True when the held builds are TLASes, false for BLASes.
    top: bool,
    /// GPU VA ranges `[start, end)` written by the held builds (sorted & coalesced when `sorted_rt()`).
    ranges: Vec<(u64, u64)>,
    /// Combined `[before, after]` sync masks for the held post-build barrier.
    syncs: [u32; 2],
}

/// Outcome of [`prepare`] for an incoming RT build call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Prep {
    /// Same level, disjoint ranges: pre-build barrier omitted and ranges merged.
    Overlap,
    /// Nothing was held.
    First,
    /// Held builds were the other level (BLAS vs TLAS): settled first.
    Level,
    /// Incoming VA ranges overlap held ranges: settled first.
    Ranges,
}

const C_OVERLAP_BOTTOM: usize = 0;
const C_OVERLAP_TOP: usize = 1;
const C_FIRST: usize = 2;
const C_LEVEL: usize = 3;
const C_RANGES: usize = 4;
const C_SETTLED: usize = 5;
static C: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Builds the raw pre-narrowing post-build RTAS global barrier while keeping
/// `SYNC_ALL` strictly normalized (never OR-ing `SYNC_ALL` with narrower bits).
#[inline]
fn raw_post_global(syncs: [u32; 2], is_compute_list: bool) -> Global {
    let before = if (syncs[0] & SYNC_ALL) != 0 {
        SYNC_ALL
    } else {
        syncs[0] | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING
    };
    let after = if (syncs[1] & SYNC_ALL) != 0 {
        SYNC_ALL
    } else {
        let shading = if is_compute_list {
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING
        } else {
            SYNC_ALL_SHADING | SYNC_RAYTRACING
        };
        let mut a = syncs[1] | shading | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY;
        if is_compute_list {
            a &= !SYNC_ALL_SHADING;
        }
        a
    };
    Global {
        sync: [before, after],
        access: [
            ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS,
            ACCESS_RTAS_READ | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE,
        ],
    }
}

/// Scoped enhanced global barrier emitted when a held RT build batch settles
/// (LarpCeption `a521335` `rt_post_global(is_compute_list)` + Atlas Loom C50A/C67A),
/// routed through [`super::graph::narrow_rtas_sync`] (`V5-D3`) so compute->graphics
/// and compute->compute RTAS handoffs use exact `SYNC_RAYTRACING` / `SYNC_BUILD_RTAS`
/// scopes instead of unnecessary `SYNC_ALL` pipeline drains.
///
/// On a Direct list (`!is_compute_list`), `SYNC_ALL_SHADING | SYNC_RAYTRACING` is
/// included so both inline `RayQuery` (VS/PS/CS) and `DispatchRays` observe TLAS/BLAS
/// updates. On a Compute list (`is_compute_list`), `SYNC_ALL_SHADING` is stripped and
/// `SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS` is
/// always preserved (Wave B `4dae749`).
pub(crate) fn post_global(syncs: [u32; 2], is_compute_list: bool) -> Global {
    let raw = raw_post_global(syncs, is_compute_list);
    if super::graph::on() {
        super::graph::narrow_rtas_sync(raw, false, is_compute_list, false, true)
    } else {
        raw
    }
}

/// Brute-force half-open range intersection check.
pub(crate) fn ranges_meet(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(s1, e1)| b.iter().any(|&(s2, e2)| s1 < e2 && s2 < e1))
}

/// True if any half-open range `[s, e)` in `incoming` overlaps any range in `sorted`
/// (which must be sorted ascending by start and coalesced).
pub(crate) fn ranges_overlap_sorted(sorted: &[(u64, u64)], incoming: &[(u64, u64)]) -> bool {
    if sorted.is_empty() || incoming.is_empty() {
        return false;
    }
    let min_s = sorted[0].0;
    let max_e = sorted[sorted.len() - 1].1;
    for &(s, e) in incoming {
        if e <= s || e <= min_s || s >= max_e {
            continue;
        }
        let idx = sorted.partition_point(|&(es, _)| es < e);
        if idx > 0 && sorted[idx - 1].1 > s {
            return true;
        }
    }
    false
}

/// Coalesces an already start-sorted slice of half-open intervals in place.
#[inline]
fn coalesce_sorted(v: &mut Vec<(u64, u64)>) {
    if v.len() <= 1 {
        return;
    }
    let mut write = 0usize;
    for read in 1..v.len() {
        let (s, e) = v[read];
        if s <= v[write].1 {
            if e > v[write].1 {
                v[write].1 = e;
            }
        } else {
            write += 1;
            v[write] = (s, e);
        }
    }
    v.truncate(write + 1);
}

/// Inserts a single valid half-open range `[s, e)` (`s < e`) into an already
/// sorted, coalesced `dst` without re-sorting.
#[inline]
fn insert_one_sorted(dst: &mut Vec<(u64, u64)>, s: u64, e: u64) {
    // Fast path: appending at or past the tail (common for monotonic scratch/VA batches).
    if let Some(last) = dst.last_mut() {
        if s > last.1 {
            dst.push((s, e));
            return;
        }
        if s >= last.0 {
            if e > last.1 {
                last.1 = e;
            }
            return;
        }
    } else {
        dst.push((s, e));
        return;
    }
    let pos = dst.partition_point(|&(es, _)| es < s);
    let mut start = s;
    let mut end = e;
    let mut lo = pos;
    if lo > 0 && dst[lo - 1].1 >= start {
        lo -= 1;
        start = dst[lo].0;
        if dst[lo].1 > end {
            end = dst[lo].1;
        }
    }
    let mut hi = pos;
    while hi < dst.len() && dst[hi].0 <= end {
        if dst[hi].1 > end {
            end = dst[hi].1;
        }
        hi += 1;
    }
    if lo == hi {
        dst.insert(lo, (start, end));
    } else {
        dst[lo] = (start, end);
        if hi > lo + 1 {
            dst.drain((lo + 1)..hi);
        }
    }
}

/// Inserts `incoming` into `dst` (which is already sorted ascending and coalesced)
/// and keeps `dst` sorted ascending and coalesced (merging overlapping or touching
/// half-open intervals `[s1, e1)` and `[s2, e2)`).
pub(crate) fn merge_sorted_ranges(dst: &mut Vec<(u64, u64)>, incoming: &[(u64, u64)]) {
    if incoming.is_empty() {
        return;
    }
    // Small incoming batch into an existing sorted `dst`: binary-insert without quicksort.
    if !dst.is_empty() && incoming.len() <= 8 {
        for &(s, e) in incoming {
            if s < e {
                insert_one_sorted(dst, s, e);
            }
        }
        return;
    }
    if dst.is_empty() {
        dst.reserve(incoming.len());
        let mut sorted = true;
        let mut prev_s = 0u64;
        for &(s, e) in incoming {
            if s < e {
                if !dst.is_empty() && s < prev_s {
                    sorted = false;
                }
                prev_s = s;
                dst.push((s, e));
            }
        }
        if dst.len() > 1 {
            if !sorted {
                dst.sort_unstable_by_key(|&(s, _)| s);
            }
            coalesce_sorted(dst);
        }
        return;
    }
    // Large incoming batch into non-empty sorted `dst`: sort only `incoming` and
    // do an O(K + M) linear two-pointer merge + coalesce reusing TLS scratch vectors.
    thread_local! {
        static MERGE_INC: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
        static MERGE_OUT: std::cell::RefCell<Vec<(u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    const MAX_SCRATCH_CAP: usize = 4096;
    MERGE_INC.with_borrow_mut(|inc| {
        inc.clear();
        inc.reserve(incoming.len());
        let mut inc_sorted = true;
        let mut prev_s = 0u64;
        for &(s, e) in incoming {
            if s < e {
                if !inc.is_empty() && s < prev_s {
                    inc_sorted = false;
                }
                prev_s = s;
                inc.push((s, e));
            }
        }
        if inc.is_empty() {
            return;
        }
        if inc.len() > 1 && !inc_sorted {
            inc.sort_unstable_by_key(|&(s, _)| s);
        }
        MERGE_OUT.with_borrow_mut(|out| {
            out.clear();
            out.reserve(dst.len() + inc.len());
            let (mut i, mut j) = (0usize, 0usize);
            let mut push_coalesced = |s: u64, e: u64| {
                if let Some(last) = out.last_mut()
                    && s <= last.1
                {
                    if e > last.1 {
                        last.1 = e;
                    }
                    return;
                }
                out.push((s, e));
            };
            while i < dst.len() && j < inc.len() {
                if dst[i].0 <= inc[j].0 {
                    push_coalesced(dst[i].0, dst[i].1);
                    i += 1;
                } else {
                    push_coalesced(inc[j].0, inc[j].1);
                    j += 1;
                }
            }
            while i < dst.len() {
                push_coalesced(dst[i].0, dst[i].1);
                i += 1;
            }
            while j < inc.len() {
                push_coalesced(inc[j].0, inc[j].1);
                j += 1;
            }
            std::mem::swap(dst, out);
            out.clear();
            if out.capacity() > MAX_SCRATCH_CAP {
                *out = Vec::new();
            }
        });
        inc.clear();
        if inc.capacity() > MAX_SCRATCH_CAP {
            *inc = Vec::new();
        }
    });
}

fn decide(held: Option<(bool, &[(u64, u64)])>, top: bool, ranges: &[(u64, u64)], sorted: bool) -> Prep {
    match held {
        None => Prep::First,
        Some((held_top, _)) if held_top != top => Prep::Level,
        Some((_, held))
            if if sorted {
                ranges_overlap_sorted(held, ranges)
            } else {
                ranges_meet(held, ranges)
            } =>
        {
            Prep::Ranges
        }
        Some(_) => Prep::Overlap,
    }
}

#[inline]
fn settled_global(
    syncs: [u32; 2],
    held_top: bool,
    is_compute: bool,
    next_is_tlas_build_only: bool,
    has_dispatch_rays: bool,
    graph_on: bool,
) -> Global {
    if graph_on && held_top && !next_is_tlas_build_only && has_dispatch_rays {
        return post_global(syncs, is_compute);
    }
    let raw = raw_post_global(syncs, is_compute);
    if graph_on {
        super::graph::narrow_rtas_sync(
            raw,
            !held_top,
            is_compute,
            next_is_tlas_build_only,
            has_dispatch_rays,
        )
    } else {
        raw
    }
}

/// Called right before recording an RT build call's builds (after its input passes).
/// On [`Prep::Overlap`], its VA ranges are merged into the held set and the caller
/// omits its pre-build barrier; otherwise any held post-build barrier is settled now
/// under the same lock acquisition (narrowing `BLAS -> TLAS` when `graph::on()`).
pub(crate) fn prepare(list: &HostList, ranges: &[(u64, u64)], top: bool) -> Prep {
    list.loom.mark_rt_producers_dirty();
    let s = &list.loom.rt;
    let use_sorted = sorted_rt();
    let (prep, settle_info) = if s.held.load(Acquire) {
        let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !s.held.load(Relaxed) {
            (Prep::First, None)
        } else {
            let prep = decide(Some((h.top, &h.ranges)), top, ranges, use_sorted);
            if prep == Prep::Overlap {
                if use_sorted {
                    merge_sorted_ranges(&mut h.ranges, ranges);
                } else {
                    h.ranges.extend_from_slice(ranges);
                }
                (prep, None)
            } else {
                let info = (h.top, h.syncs);
                h.ranges.clear();
                s.held.store(false, Release);
                (prep, Some(info))
            }
        }
    } else {
        (Prep::First, None)
    };
    let i = match prep {
        Prep::Overlap if top => C_OVERLAP_TOP,
        Prep::Overlap => C_OVERLAP_BOTTOM,
        Prep::First => C_FIRST,
        Prep::Level => C_LEVEL,
        Prep::Ranges => C_RANGES,
    };
    C[i].fetch_add(1, Relaxed);
    if let Some((held_top, syncs)) = settle_info {
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        let next_is_tlas_build_only = prep == Prep::Level && !held_top && top;
        let g = settled_global(
            syncs,
            held_top,
            is_compute,
            next_is_tlas_build_only,
            list.loom.has_raytracing(),
            super::graph::on(),
        );
        super::record_plain(&list.list7, &[g], &[], &[]);
        C[C_SETTLED].fetch_add(1, Relaxed);
    }
    prep
}

/// Holds the post-build barrier for a call of level `top` writing `ranges` on `list`.
pub(crate) fn defer(list: &HostList, ranges: &[(u64, u64)], top: bool, syncs: [u32; 2]) {
    list.loom.mark_rt_producers_dirty();
    let s = &list.loom.rt;
    let use_sorted = sorted_rt();
    let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
    if s.held.load(Relaxed) {
        // Overlapped call: ranges were already merged in `prepare`.
        h.syncs = [h.syncs[0] | syncs[0], h.syncs[1] | syncs[1]];
    } else {
        h.top = top;
        h.ranges.clear();
        if use_sorted {
            merge_sorted_ranges(&mut h.ranges, ranges);
        } else {
            h.ranges.extend_from_slice(ranges);
        }
        h.syncs = syncs;
        s.held.store(true, Release);
    }
}

/// Consumes any held post-build RT barrier on `list` for absorption into `loom::Pending`.
/// Always call BEFORE locking `list.loom.pending` so locks never nest.
#[inline]
pub(super) fn take_held(list: &HostList, has_dispatch_rays: bool) -> Option<Global> {
    if list.loom.rt.held.load(Acquire) {
        take_held_slow(list, has_dispatch_rays)
    } else {
        None
    }
}

#[cold]
fn take_held_slow(list: &HostList, has_dispatch_rays: bool) -> Option<Global> {
    let s = &list.loom.rt;
    let (held_top, syncs) = {
        let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !s.held.swap(false, AcqRel) {
            return None;
        }
        h.ranges.clear();
        (h.top, h.syncs)
    };
    let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
    C[C_SETTLED].fetch_add(1, Relaxed);
    Some(settled_global(syncs, held_top, is_compute, false, has_dispatch_rays, super::graph::on()))
}

/// Emits any held post-build RT barrier on `list`. Returns `true` if a barrier was recorded.
#[inline]
pub(crate) fn settle(list: &HostList) -> bool {
    if list.loom.rt.held.load(Acquire) {
        settle_slow(list)
    } else {
        false
    }
}

#[cold]
fn settle_slow(list: &HostList) -> bool {
    let Some(g) = take_held_slow(list, list.loom.has_raytracing()) else {
        return false;
    };
    super::record_plain(&list.list7, &[g], &[], &[]);
    list.loom.mark_rt_producers_dirty();
    true
}

/// Resets held RT barrier state when `list` is opened/reset.
pub(crate) fn opened(list: &HostList) {
    let s = &list.loom.rt;
    if s.held.swap(false, AcqRel) {
        s.inner.lock().unwrap_or_else(|e| e.into_inner()).ranges.clear();
    }
}

/// Periodic 30 s telemetry report (invoked by `loom::second`).
pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    let per = |i: usize| C[i].swap(0, Relaxed) as f64 / frames.max(1.0);
    let [bottom, top, first, level, ranges, settled] =
        [C_OVERLAP_BOTTOM, C_OVERLAP_TOP, C_FIRST, C_LEVEL, C_RANGES, C_SETTLED].map(per);
    if bottom + top + first + level + ranges + settled == 0.0 {
        return;
    }
    tracing::info!(
        overlapped_bottom = format_args!("{bottom:.1}"),
        overlapped_top = format_args!("{top:.1}"),
        nothing_held = format_args!("{first:.1}"),
        other_level = format_args!("{level:.1}"),
        ranges_met = format_args!("{ranges:.1}"),
        held_barriers_recorded = format_args!("{settled:.1}"),
        "ray tracing: LARP_RT_PARALLEL_BUILDS per frame over the last 30 s"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_meet_half_open_and_sorted_match() {
        assert!(!ranges_meet(&[(0x1000, 0x2000)], &[(0x2000, 0x3000)]));
        assert!(ranges_meet(&[(0x1000, 0x2000)], &[(0x1fff, 0x3000)]));
        assert!(ranges_meet(&[(0x1000, 0x2000), (0x5000, 0x6000)], &[(0x5800, 0x5900)]));
        assert!(!ranges_meet(&[], &[(0x1000, 0x2000)]));

        let mut merged = Vec::new();
        merge_sorted_ranges(&mut merged, &[(0x3000, 0x4000), (0x1000, 0x2000), (0x2000, 0x2800)]);
        assert_eq!(merged, vec![(0x1000, 0x2800), (0x3000, 0x4000)]);
        assert!(!ranges_overlap_sorted(&merged, &[(0x2800, 0x3000), (0x4000, 0x5000)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x27ff, 0x3000)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x0, 0x1001)]));
        assert!(ranges_overlap_sorted(&merged, &[(0x3500, 0x3600)]));
        merge_sorted_ranges(&mut merged, &[(0x2800, 0x3000)]);
        assert_eq!(merged, vec![(0x1000, 0x4000)]);
    }

    #[test]
    fn overlap_requires_same_level_and_disjoint_ranges() {
        let held = [(0x1000u64, 0x2000u64)];
        for sorted in [false, true] {
            assert_eq!(decide(None, false, &[(0x3000, 0x4000)], sorted), Prep::First);
            assert_eq!(decide(Some((false, &held)), false, &[(0x3000, 0x4000)], sorted), Prep::Overlap);
            assert_eq!(decide(Some((true, &held)), true, &[(0x3000, 0x4000)], sorted), Prep::Overlap);
            assert_eq!(decide(Some((false, &held)), true, &[(0x3000, 0x4000)], sorted), Prep::Level);
            assert_eq!(decide(Some((true, &held)), false, &[(0x3000, 0x4000)], sorted), Prep::Level);
            assert_eq!(decide(Some((false, &held)), false, &[(0x1800, 0x1900)], sorted), Prep::Ranges);
        }
    }

    #[test]
    fn post_global_respects_direct_vs_compute_list() {
        let direct = post_global([SYNC_BUILD_RTAS, SYNC_COMPUTE_SHADING], false);
        assert_ne!(direct.sync[0] & SYNC_BUILD_RTAS, 0);
        assert_ne!(direct.sync[0] & SYNC_COPY_RTAS, 0);
        assert_ne!(direct.sync[0] & SYNC_COMPUTE_SHADING, 0);
        assert_ne!(direct.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(direct.sync[1] & SYNC_BUILD_RTAS, 0);
        assert_ne!(direct.sync[1] & SYNC_COPY_RTAS, 0);
        assert_ne!(direct.sync[1] & SYNC_COPY, 0);
        assert_ne!(direct.access[0] & ACCESS_RTAS_WRITE, 0);
        assert_ne!(direct.access[1] & ACCESS_RTAS_READ, 0);
        assert_ne!(direct.access[1] & ACCESS_COPY_SOURCE, 0);

        let compute = post_global([SYNC_BUILD_RTAS, SYNC_ALL_SHADING], true);
        assert_eq!(compute.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(compute.sync[1] & SYNC_COMPUTE_SHADING, 0);
        assert_ne!(compute.sync[1] & SYNC_RAYTRACING, 0);
        assert_ne!(compute.sync[1] & SYNC_BUILD_RTAS, 0);
        assert_ne!(compute.sync[1] & SYNC_COPY_RTAS, 0);
    }

    #[test]
    fn post_global_routes_through_narrow_rtas_sync_and_eliminates_sync_all_drains() {
        // Compute -> graphics handoff passed with SYNC_ALL narrows cleanly via graph::narrow_rtas_sync
        // instead of stalling the whole pipeline or illegally OR-ing onto SYNC_ALL.
        let direct_from_all = post_global([SYNC_ALL, SYNC_ALL], false);
        assert_eq!(direct_from_all.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
        assert_eq!(direct_from_all.sync[0] & SYNC_ALL, 0);
        assert_eq!(
            direct_from_all.sync[1],
            SYNC_ALL_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY
        );
        assert_eq!(direct_from_all.sync[1] & SYNC_ALL, 0);

        // Compute-list handoff with SYNC_ALL strips SYNC_ALL and SYNC_ALL_SHADING while
        // preserving Wave B (4dae749) SYNC_RAYTRACING + SYNC_COMPUTE_SHADING + BUILD/COPY_RTAS.
        let compute_from_all = post_global([SYNC_ALL, SYNC_ALL], true);
        assert_eq!(compute_from_all.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
        assert_eq!(
            compute_from_all.sync[1],
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY
        );
        assert_eq!(compute_from_all.sync[1] & (SYNC_ALL | SYNC_ALL_SHADING), 0);

        // BLAS -> TLAS settled_global with SYNC_ALL still narrows cleanly to BUILD_RTAS | COPY_RTAS.
        let blas_all = settled_global([SYNC_ALL, SYNC_ALL], false, false, true, false, true);
        assert_eq!(blas_all.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
        assert_eq!(blas_all.sync[1], SYNC_BUILD_RTAS | SYNC_COPY_RTAS);
        assert_eq!(blas_all.access[1] & ACCESS_COPY_SOURCE, 0);

        // When graph_on == false, raw_post_global still never ORs onto SYNC_ALL.
        let raw_all = settled_global([SYNC_ALL, SYNC_ALL], false, false, false, false, false);
        assert_eq!(raw_all.sync, [SYNC_ALL, SYNC_ALL]);
    }

    #[test]
    fn settled_global_narrows_only_blas_to_tlas_and_preserves_inline_rayquery() {
        let syncs = [SYNC_BUILD_RTAS, SYNC_COMPUTE_SHADING];
        // BLAS -> TLAS on Direct list narrows to BUILD_RTAS | COPY_RTAS and drops COPY_SOURCE.
        let blas_to_tlas = settled_global(syncs, false, false, true, false, true);
        assert_eq!(blas_to_tlas.sync[1], SYNC_BUILD_RTAS | SYNC_COPY_RTAS);
        assert_eq!(blas_to_tlas.access[1] & ACCESS_COPY_SOURCE, 0);
        assert_ne!(blas_to_tlas.access[1] & ACCESS_RTAS_READ, 0);
        assert_ne!(blas_to_tlas.access[1] & ACCESS_RTAS_WRITE, 0);
        assert_ne!(blas_to_tlas.access[1] & ACCESS_UNORDERED_ACCESS, 0);
        // With graph off, BLAS -> TLAS keeps full post_global.
        let blas_no_graph = settled_global(syncs, false, false, true, false, false);
        assert_ne!(blas_no_graph.sync[1] & SYNC_ALL_SHADING, 0);
        // TLAS -> anything keeps SYNC_ALL_SHADING so inline RayQuery in PS/VS/CS is covered.
        let tlas_settled = settled_global(syncs, true, false, false, false, true);
        assert_ne!(tlas_settled.sync[1] & SYNC_ALL_SHADING, 0);
        let tlas_next_blas = settled_global(syncs, true, false, true, false, true);
        assert_ne!(tlas_next_blas.sync[1] & SYNC_ALL_SHADING, 0);
        // BLAS -> non-TLAS keeps SYNC_ALL_SHADING (never assumes no shader/copy reads it).
        let blas_general = settled_global(syncs, false, false, false, false, true);
        assert_ne!(blas_general.sync[1] & SYNC_ALL_SHADING, 0);
        // DispatchRays on Direct list also sets SYNC_RAYTRACING alongside SYNC_ALL_SHADING.
        let tlas_dr = settled_global(syncs, true, false, false, true, true);
        assert_ne!(tlas_dr.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(tlas_dr.sync[1] & super::super::SYNC_RAYTRACING, 0);
    }

    #[test]
    fn merge_sorted_ranges_matches_reference_across_small_and_large_batches() {
        fn reference(dst: &mut Vec<(u64, u64)>, incoming: &[(u64, u64)]) {
            dst.extend(incoming.iter().copied().filter(|&(s, e)| s < e));
            if dst.len() <= 1 {
                return;
            }
            dst.sort_unstable_by_key(|&(s, _)| s);
            coalesce_sorted(dst);
        }
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for batch_sizes in [
            &[1usize, 1, 2, 3, 4, 8, 16, 2, 1][..],
            &[32, 16, 4, 1, 24, 3, 8, 64][..],
            &[0, 5, 0, 12, 2, 9][..],
        ] {
            let mut got = Vec::new();
            let mut want = Vec::new();
            for &n in batch_sizes {
                let mut inc = Vec::with_capacity(n);
                for _ in 0..n {
                    let a = (next() % 200) * 16;
                    let len = (next() % 40) * 16; // includes 0-length invalid ranges
                    inc.push((a, a + len));
                }
                merge_sorted_ranges(&mut got, &inc);
                reference(&mut want, &inc);
                assert_eq!(got, want);
            }
        }
    }
}
