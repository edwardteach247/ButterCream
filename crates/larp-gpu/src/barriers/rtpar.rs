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

/// Maximum consecutive BLAS calls absorbed into one super-batch wave before
/// forcing a trailing UAV flush barrier (`PEG-9`).
const SUPER_BATCH_MAX_BUILDS: usize = 64;

/// Whether cross-call BLAS super-batch barrier absorption is on
/// (`LARP_RT_SUPER_BATCH`, default ON whenever `LARP_RT_PARALLEL_BUILDS` is on).
pub(crate) fn super_batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = env_on_by_default("LARP_RT_SUPER_BATCH") && self::on();
        if !on {
            tracing::info!(
                "ray tracing: super-batch barrier absorption disabled (LARP_RT_SUPER_BATCH=0 or LARP_RT_PARALLEL_BUILDS=0)"
            );
        }
        on
    })
}

#[inline]
const fn super_batch_cap_reached_with(held_builds: usize, top: bool, sb_on: bool, cap: usize) -> bool {
    sb_on && !top && cap > 0 && held_builds >= cap
}

#[cfg(test)]
#[inline]
const fn super_batch_cap_reached(held_builds: usize, top: bool, sb_on: bool) -> bool {
    super_batch_cap_reached_with(held_builds, top, sb_on, SUPER_BATCH_MAX_BUILDS)
}

#[inline]
fn effective_super_batch_max() -> usize {
    let hw_cap = crate::rt::rt_max_concurrent_builds() as usize;
    if hw_cap > 0 { hw_cap.min(SUPER_BATCH_MAX_BUILDS) } else { SUPER_BATCH_MAX_BUILDS }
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
    /// Number of consecutive BLAS calls absorbed into the current held super-batch wave.
    super_batch_builds: usize,
    /// True when any held build call recorded compute writes to `_pool` (requiring
    /// `SYNC_COMPUTE_SHADING` before and `ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE` +
    /// `SYNC_COPY` after).
    has_writes: bool,
    /// True when any held build call wrote non-staged compaction-size buffers that may
    /// later be read via `CopyBufferRegion` (`SYNC_COPY` + `ACCESS_COPY_SOURCE`).
    has_post_copy: bool,
    /// True when any held call recorded `CopyRaytracingAccelerationStructure`
    /// (`SYNC_COPY_RTAS` before + `ACCESS_RTAS_WRITE` after for WAW safety).
    has_copy_rtas: bool,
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
const C_SB_ABSORBED: usize = 6;
const C_SB_FLUSH_CAP: usize = 7;
const C_COPY_OVERLAP: usize = 8;
const C_COPY_DEFERRED: usize = 9;
static C: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Builds the raw pre-narrowing post-build RTAS global barrier while keeping
/// `SYNC_ALL` strictly normalized (never OR-ing `SYNC_ALL` with narrower bits).
#[inline]
fn raw_post_global_for(
    syncs: [u32; 2],
    is_compute_list: bool,
    has_writes: bool,
    has_post_copy: bool,
    include_copy_rtas_before: bool,
    has_dispatch_rays: bool,
) -> Global {
    let needs_copy = has_writes || has_post_copy;
    let before = if (syncs[0] & SYNC_ALL) != 0 {
        SYNC_ALL
    } else {
        syncs[0]
            | SYNC_BUILD_RTAS
            | if include_copy_rtas_before { SYNC_COPY_RTAS } else { 0 }
            | if has_writes { SYNC_COMPUTE_SHADING } else { 0 }
    };
    let after = if (syncs[1] & SYNC_ALL) != 0 {
        SYNC_ALL
    } else {
        let shading = if is_compute_list {
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING
        } else if has_dispatch_rays {
            SYNC_ALL_SHADING | SYNC_RAYTRACING
        } else {
            // `SYNC_ALL_SHADING` already covers `VS/PS/CS/RayQuery/DispatchRays` on Direct lists.
            SYNC_ALL_SHADING
        };
        let mut a = syncs[1] | shading | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
        if needs_copy {
            a |= SYNC_COPY;
        }
        if is_compute_list {
            a &= !SYNC_ALL_SHADING;
        }
        a
    };
    let mut access_after = ACCESS_RTAS_READ | ACCESS_UNORDERED_ACCESS;
    if include_copy_rtas_before {
        access_after |= ACCESS_RTAS_WRITE;
    }
    if has_writes {
        access_after |= ACCESS_SHADER_RESOURCE;
    }
    if needs_copy {
        access_after |= ACCESS_COPY_SOURCE;
    }
    Global {
        sync: [before, after],
        access: [ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS, access_after],
    }
}

#[cfg(test)]
#[inline]
fn raw_post_global(syncs: [u32; 2], is_compute_list: bool) -> Global {
    raw_post_global_for(syncs, is_compute_list, true, true, true, true)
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
#[cfg(test)]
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

#[allow(clippy::too_many_arguments)]
#[inline]
fn settled_global_for(
    syncs: [u32; 2],
    held_top: bool,
    is_compute: bool,
    next_is_tlas_build_only: bool,
    has_dispatch_rays: bool,
    graph_on: bool,
    has_writes: bool,
    has_post_copy: bool,
    include_copy_rtas_before: bool,
) -> Global {
    let raw = raw_post_global_for(
        syncs,
        is_compute,
        has_writes,
        has_post_copy,
        include_copy_rtas_before,
        has_dispatch_rays,
    );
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

#[cfg(test)]
#[inline]
fn settled_global(
    syncs: [u32; 2],
    held_top: bool,
    is_compute: bool,
    next_is_tlas_build_only: bool,
    has_dispatch_rays: bool,
    graph_on: bool,
) -> Global {
    settled_global_for(
        syncs,
        held_top,
        is_compute,
        next_is_tlas_build_only,
        has_dispatch_rays,
        graph_on,
        true,
        true,
        true,
    )
}

/// Called right before recording an RT build call's builds (after its input passes).
/// On [`Prep::Overlap`], its VA ranges are merged into the held set and the caller
/// omits its pre-build barrier; otherwise any held post-build barrier is settled now
/// under the same lock acquisition (narrowing `BLAS -> TLAS` when `graph::on()`).
pub(crate) fn prepare(list: &HostList, ranges: &[(u64, u64)], top: bool) -> Prep {
    list.loom.mark_rt_producers_dirty();
    let s = &list.loom.rt;
    let use_sorted = sorted_rt();
    let sb_on = super_batch_on();
    let sb_cap = if sb_on && !top { effective_super_batch_max() } else { SUPER_BATCH_MAX_BUILDS };
    let (prep, settle_info) = if s.held.load(Acquire) {
        let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !s.held.load(Relaxed) {
            (Prep::First, None)
        } else {
            let mut prep = decide(Some((h.top, &h.ranges)), top, ranges, use_sorted);
            if prep == Prep::Overlap && super_batch_cap_reached_with(h.super_batch_builds, top, sb_on, sb_cap) {
                C[C_SB_FLUSH_CAP].fetch_add(1, Relaxed);
                prep = Prep::Ranges;
            }
            if prep == Prep::Overlap {
                if use_sorted {
                    merge_sorted_ranges(&mut h.ranges, ranges);
                } else {
                    h.ranges.extend_from_slice(ranges);
                }
                if !top && sb_on {
                    h.super_batch_builds = h.super_batch_builds.saturating_add(1);
                    C[C_SB_ABSORBED].fetch_add(1, Relaxed);
                }
                (prep, None)
            } else {
                let info = (h.top, h.syncs, h.has_writes, h.has_post_copy, h.has_copy_rtas);
                h.ranges.clear();
                h.super_batch_builds = 0;
                h.has_writes = false;
                h.has_post_copy = false;
                h.has_copy_rtas = false;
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
    if let Some((held_top, syncs, has_writes, has_post_copy, has_copy_rtas)) = settle_info {
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        let next_is_tlas_build_only = prep == Prep::Level && !held_top && top;
        let mut g = settled_global_for(
            syncs,
            held_top,
            is_compute,
            next_is_tlas_build_only,
            list.loom.has_raytracing(),
            super::graph::on(),
            has_writes,
            has_post_copy,
            has_copy_rtas,
        );
        // Overlapping build-after-build (`Prep::Ranges`) reuses destination/scratch VA
        // in place and needs `ACCESS_RTAS_WRITE` in `access[1]` for a legal WAW barrier
        // (matching `prepare_copy`).
        if prep == Prep::Ranges && g.access[1] != super::ACCESS_COMMON && g.access[1] != super::ACCESS_NO_ACCESS {
            g.access[1] |= ACCESS_RTAS_WRITE;
        }
        emit_rtpar_global(list, g);
        C[C_SETTLED].fetch_add(1, Relaxed);
    }
    prep
}

/// Checks whether a `CopyRaytracingAccelerationStructure` reading `source_range` and
/// writing `dest_range` on level `top` can overlap the held RT batch on `list`.
/// Only `dest_range` is recorded into `h.ranges` on overlap (via [`defer_copy`]) so
/// multiple clones reading the same immutable source run concurrently with zero stall,
/// while RAW (`source_range` overlaps a held write) and WAW (`dest_range` overlaps a
/// held write) settle first with `ACCESS_RTAS_WRITE` preserved.
pub(crate) fn prepare_copy(
    list: &HostList,
    source_range: (u64, u64),
    dest_range: (u64, u64),
    top: bool,
) -> Prep {
    list.loom.mark_rt_producers_dirty();
    let s = &list.loom.rt;
    let use_sorted = sorted_rt();
    let sb_on = super_batch_on();
    let sb_cap = if sb_on && !top { effective_super_batch_max() } else { SUPER_BATCH_MAX_BUILDS };
    let check = [source_range, dest_range];
    let (prep, settle_info) = if s.held.load(Acquire) {
        let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !s.held.load(Relaxed) {
            (Prep::First, None)
        } else {
            let mut prep = decide(Some((h.top, &h.ranges)), top, &check, use_sorted);
            if prep == Prep::Overlap && super_batch_cap_reached_with(h.super_batch_builds, top, sb_on, sb_cap) {
                C[C_SB_FLUSH_CAP].fetch_add(1, Relaxed);
                prep = Prep::Ranges;
            }
            if prep == Prep::Overlap {
                if use_sorted {
                    merge_sorted_ranges(&mut h.ranges, &[dest_range]);
                } else {
                    h.ranges.push(dest_range);
                }
                if !top && sb_on {
                    h.super_batch_builds = h.super_batch_builds.saturating_add(1);
                    C[C_SB_ABSORBED].fetch_add(1, Relaxed);
                }
                C[C_COPY_OVERLAP].fetch_add(1, Relaxed);
                (prep, None)
            } else {
                let info = (h.top, h.syncs, h.has_writes, h.has_post_copy, h.has_copy_rtas);
                h.ranges.clear();
                h.super_batch_builds = 0;
                h.has_writes = false;
                h.has_post_copy = false;
                h.has_copy_rtas = false;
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
    if let Some((held_top, syncs, has_writes, has_post_copy, has_copy_rtas)) = settle_info {
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        let next_is_tlas_build_only = prep == Prep::Level && !held_top && top;
        let mut g = settled_global_for(
            syncs,
            held_top,
            is_compute,
            next_is_tlas_build_only,
            list.loom.has_raytracing(),
            super::graph::on(),
            has_writes,
            has_post_copy,
            has_copy_rtas,
        );
        if g.access[1] != super::ACCESS_COMMON && g.access[1] != super::ACCESS_NO_ACCESS {
            g.access[1] |= ACCESS_RTAS_WRITE;
        }
        emit_rtpar_global(list, g);
        C[C_SETTLED].fetch_add(1, Relaxed);
    }
    prep
}

/// Defers the post-copy RTAS barrier for a `CopyRaytracingAccelerationStructure`
/// writing `dest_range` on level `top`, collapsing consecutive disjoint copies into
/// one trailing enhanced global barrier instead of per-copy `SYNC_ALL_SHADING` drains.
pub(crate) fn defer_copy(list: &HostList, dest_range: (u64, u64), top: bool) {
    list.loom.mark_rt_producers_dirty();
    let s = &list.loom.rt;
    let use_sorted = sorted_rt();
    let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
    if s.held.load(Relaxed) {
        h.syncs = [h.syncs[0] | SYNC_COPY_RTAS, h.syncs[1] | SYNC_COPY_RTAS];
        h.has_copy_rtas = true;
    } else {
        h.top = top;
        h.ranges.clear();
        if use_sorted {
            merge_sorted_ranges(&mut h.ranges, &[dest_range]);
        } else {
            h.ranges.push(dest_range);
        }
        h.syncs = [SYNC_COPY_RTAS, SYNC_COPY_RTAS];
        h.super_batch_builds = usize::from(!top);
        h.has_writes = false;
        h.has_post_copy = false;
        h.has_copy_rtas = true;
        s.held.store(true, Release);
    }
    C[C_COPY_DEFERRED].fetch_add(1, Relaxed);
}

/// Holds the post-build barrier for a call of level `top` writing `ranges` on `list`.
/// `has_writes` tracks `_pool` compute writes; `has_post_copy` tracks non-staged
/// compaction-size buffers that may be copied via `SYNC_COPY`/`ACCESS_COPY_SOURCE`.
pub(crate) fn defer(
    list: &HostList,
    ranges: &[(u64, u64)],
    top: bool,
    syncs: [u32; 2],
    has_writes: bool,
    has_post_copy: bool,
) {
    list.loom.mark_rt_producers_dirty();
    let s = &list.loom.rt;
    let use_sorted = sorted_rt();
    let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
    if s.held.load(Relaxed) {
        // Overlapped call: ranges were already merged in `prepare`.
        h.syncs = [h.syncs[0] | syncs[0], h.syncs[1] | syncs[1]];
        h.has_writes |= has_writes;
        h.has_post_copy |= has_post_copy;
    } else {
        h.top = top;
        h.ranges.clear();
        if use_sorted {
            merge_sorted_ranges(&mut h.ranges, ranges);
        } else {
            h.ranges.extend_from_slice(ranges);
        }
        h.syncs = syncs;
        h.super_batch_builds = usize::from(!top);
        h.has_writes = has_writes;
        h.has_post_copy = has_post_copy;
        h.has_copy_rtas = false;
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
    let (held_top, syncs, has_writes, has_post_copy, has_copy_rtas) = {
        let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !s.held.swap(false, AcqRel) {
            return None;
        }
        h.ranges.clear();
        h.super_batch_builds = 0;
        let out = (h.top, h.syncs, h.has_writes, h.has_post_copy, h.has_copy_rtas);
        h.has_writes = false;
        h.has_post_copy = false;
        h.has_copy_rtas = false;
        out
    };
    let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
    C[C_SETTLED].fetch_add(1, Relaxed);
    Some(settled_global_for(
        syncs,
        held_top,
        is_compute,
        false,
        has_dispatch_rays,
        super::graph::on(),
        has_writes,
        has_post_copy,
        has_copy_rtas,
    ))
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
    emit_rtpar_global(list, g);
    list.loom.mark_rt_producers_dirty();
    true
}

#[inline]
fn emit_rtpar_global(list: &HostList, g: Global) {
    if !crate::rt::enhanced_barriers() {
        // SAFETY: `list` is open during `prepare` / `prepare_copy` / `settle`.
        unsafe { crate::rt::emit_legacy_uav_barrier(list) };
    } else {
        super::record_for_list(list, &[g], &[], &[]);
    }
}

/// Resets held RT barrier state when `list` is opened/reset.
pub(crate) fn opened(list: &HostList) {
    let s = &list.loom.rt;
    if s.held.swap(false, AcqRel) {
        let mut h = s.inner.lock().unwrap_or_else(|e| e.into_inner());
        h.ranges.clear();
        h.super_batch_builds = 0;
        h.has_writes = false;
        h.has_post_copy = false;
        h.has_copy_rtas = false;
    }
}

/// Periodic 30 s telemetry report (invoked by `loom::second`).
pub(crate) fn report(frames: f64) {
    if !on() {
        return;
    }
    let per = |i: usize| C[i].swap(0, Relaxed) as f64 / frames.max(1.0);
    let [bottom, top, first, level, ranges, settled, sb_absorbed, sb_cap, copy_ov, copy_def] = [
        C_OVERLAP_BOTTOM,
        C_OVERLAP_TOP,
        C_FIRST,
        C_LEVEL,
        C_RANGES,
        C_SETTLED,
        C_SB_ABSORBED,
        C_SB_FLUSH_CAP,
        C_COPY_OVERLAP,
        C_COPY_DEFERRED,
    ]
    .map(per);
    if bottom + top + first + level + ranges + settled + sb_absorbed + sb_cap + copy_ov + copy_def
        == 0.0
    {
        return;
    }
    tracing::info!(
        overlapped_bottom = format_args!("{bottom:.1}"),
        overlapped_top = format_args!("{top:.1}"),
        nothing_held = format_args!("{first:.1}"),
        other_level = format_args!("{level:.1}"),
        ranges_met = format_args!("{ranges:.1}"),
        held_barriers_recorded = format_args!("{settled:.1}"),
        super_batch_absorbed = format_args!("{sb_absorbed:.1}"),
        super_batch_cap_flushes = format_args!("{sb_cap:.1}"),
        copies_overlapped = format_args!("{copy_ov:.1}"),
        copies_deferred = format_args!("{copy_def:.1}"),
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

        // Pure TLAS/BLAS settle (`has_writes=false, has_post_copy=false`) strips
        // SYNC_COPY, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING (before),
        // and SYNC_COPY_RTAS (before) — even when DispatchRays is active — while keeping
        // RTAS_WRITE | UAV -> RTAS_READ | UAV legal.
        let tlas_pure = settled_global_for(
            [SYNC_BUILD_RTAS, SYNC_ALL_SHADING | SYNC_BUILD_RTAS],
            true,
            false,
            false,
            true,
            true,
            false,
            false,
            false,
        );
        assert_eq!(tlas_pure.sync[0], SYNC_BUILD_RTAS);
        assert_eq!(tlas_pure.sync[1] & SYNC_COPY, 0);
        assert_ne!(tlas_pure.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(tlas_pure.sync[1] & SYNC_RAYTRACING, 0);
        assert_eq!(tlas_pure.access[0], ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS);
        assert_eq!(tlas_pure.access[1], ACCESS_RTAS_READ | ACCESS_UNORDERED_ACCESS);

        let blas_compute_pure = settled_global_for(
            [SYNC_BUILD_RTAS, SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS],
            false,
            true,
            false,
            false,
            true,
            false,
            false,
            false,
        );
        assert_eq!(blas_compute_pure.sync[0], SYNC_BUILD_RTAS);
        assert_eq!(blas_compute_pure.sync[1] & (SYNC_ALL_SHADING | SYNC_COPY), 0);
        assert_ne!(blas_compute_pure.sync[1] & SYNC_COMPUTE_SHADING, 0);
        assert_ne!(blas_compute_pure.sync[1] & SYNC_RAYTRACING, 0);
        assert_eq!(blas_compute_pure.access[1], ACCESS_RTAS_READ | ACCESS_UNORDERED_ACCESS);

        // Deferred RTAS copy (`has_copy_rtas=true`) includes SYNC_COPY_RTAS before
        // and ACCESS_RTAS_WRITE after so consecutive copies followed by a build/copy
        // overlap cleanly and settle RAW/WAW-legally.
        let copy_settled = settled_global_for(
            [SYNC_COPY_RTAS, SYNC_COPY_RTAS],
            false,
            false,
            false,
            false,
            true,
            false,
            false,
            true,
        );
        assert_ne!(copy_settled.sync[0] & SYNC_COPY_RTAS, 0);
        assert_ne!(copy_settled.sync[1] & (SYNC_ALL_SHADING | SYNC_COPY_RTAS | SYNC_BUILD_RTAS), 0);
        assert_ne!(copy_settled.access[0] & ACCESS_RTAS_WRITE, 0);
        assert_ne!(copy_settled.access[1] & ACCESS_RTAS_READ, 0);
        assert_ne!(copy_settled.access[1] & ACCESS_RTAS_WRITE, 0);

        // Copy overlap check: two clones reading the same source into disjoint dests
        // overlap, while RAW (src hits held dst) and WAW (dst hits held dst) settle first.
        let held_dsts = [(0x2000u64, 0x3000u64)];
        assert_eq!(
            decide(Some((false, &held_dsts)), false, &[(0x1000, 0x1800), (0x4000, 0x5000)], true),
            Prep::Overlap
        );
        assert_eq!(
            decide(Some((false, &held_dsts)), false, &[(0x2400, 0x2800), (0x4000, 0x5000)], true),
            Prep::Ranges
        );
        assert_eq!(
            decide(Some((false, &held_dsts)), false, &[(0x1000, 0x1800), (0x2800, 0x3800)], true),
            Prep::Ranges
        );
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

    #[test]
    fn super_batch_absorbs_twenty_disjoint_blas_into_one_trailing_barrier_and_splits_on_hazards() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Step {
            First,
            Absorb,
            SplitDest,
            FlushScratch,
            FlushCap,
        }
        struct Sim {
            held_dest: Vec<(u64, u64)>,
            held_scratch: Vec<(u64, u64)>,
            epoch: Option<u64>,
            builds: usize,
            flushes: usize,
            absorbed: usize,
            max_builds: usize,
            enabled: bool,
        }
        impl Sim {
            fn push(&mut self, dest: (u64, u64), scratch: (u64, u64), epoch: u64, wrapped: bool) -> Step {
                if self.builds == 0 {
                    self.held_dest = vec![dest];
                    self.held_scratch = vec![scratch];
                    self.epoch = Some(epoch);
                    self.builds = 1;
                    return Step::First;
                }
                let step = if !self.enabled || super_batch_cap_reached(self.builds, false, true) || self.builds >= self.max_builds {
                    Step::FlushCap
                } else if wrapped
                    || self.epoch != Some(epoch)
                    || scratch.1 <= scratch.0
                    || ranges_overlap_sorted(&self.held_scratch, &[scratch])
                {
                    Step::FlushScratch
                } else if dest.1 <= dest.0 || ranges_overlap_sorted(&self.held_dest, &[dest]) {
                    Step::SplitDest
                } else {
                    Step::Absorb
                };
                if step == Step::Absorb {
                    merge_sorted_ranges(&mut self.held_dest, &[dest]);
                    merge_sorted_ranges(&mut self.held_scratch, &[scratch]);
                    self.builds += 1;
                    self.absorbed += 1;
                } else {
                    self.flushes += 1;
                    self.held_dest = vec![dest];
                    self.held_scratch = vec![scratch];
                    self.epoch = Some(epoch);
                    self.builds = 1;
                }
                step
            }
            fn settle_trailing(&mut self) {
                if self.builds > 0 {
                    self.flushes += 1;
                    self.held_dest.clear();
                    self.held_scratch.clear();
                    self.epoch = None;
                    self.builds = 0;
                }
            }
        }

        // (a) 20 consecutive disjoint BLAS builds -> 19 absorbed, 1 trailing compute-list UAV barrier.
        let mut sim = Sim {
            held_dest: Vec::new(),
            held_scratch: Vec::new(),
            epoch: None,
            builds: 0,
            flushes: 0,
            absorbed: 0,
            max_builds: SUPER_BATCH_MAX_BUILDS,
            enabled: true,
        };
        for i in 0..20u64 {
            let dest = (0x1000_0000 + i * 0x10000, 0x1000_0000 + i * 0x10000 + 0x4000);
            let scratch = (0x2000_0000 + i * 0x2000, 0x2000_0000 + (i + 1) * 0x2000);
            let step = sim.push(dest, scratch, 1, false);
            assert_eq!(step, if i == 0 { Step::First } else { Step::Absorb });
        }
        sim.settle_trailing();
        assert_eq!(sim.absorbed, 19);
        assert_eq!(sim.flushes, 1);

        // Async Compute trailing barrier preserves RTAS/compute/raytracing syncs and strips ALL_SHADING.
        let trailing = settled_global([SYNC_BUILD_RTAS, SYNC_ALL_SHADING], false, true, false, true, true);
        assert_eq!(trailing.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(trailing.sync[1] & SYNC_COMPUTE_SHADING, 0);
        assert_ne!(trailing.sync[1] & SYNC_RAYTRACING, 0);
        assert_ne!(trailing.sync[1] & SYNC_BUILD_RTAS, 0);
        assert_ne!(trailing.sync[1] & SYNC_COPY_RTAS, 0);

        // (b) Overlapping dest BLAS forces a split barrier even when scratch slices are disjoint.
        assert_eq!(sim.push((0x3000_0000, 0x3000_2000), (0x4000_0000, 0x4000_1000), 1, false), Step::First);
        assert_eq!(sim.push((0x3000_1000, 0x3000_3000), (0x4000_1000, 0x4000_2000), 1, false), Step::SplitDest);
        assert_eq!(sim.flushes, 2);

        // (c) Scratch pool wrap/overflow or epoch bump forces a flush barrier.
        assert_eq!(sim.push((0x3000_4000, 0x3000_5000), (0x4000_0000, 0x4000_1000), 2, true), Step::FlushScratch);
        assert_eq!(sim.flushes, 3);
        assert_eq!(sim.push((0x3000_6000, 0x3000_7000), (0x4000_1000, 0x4000_2000), 2, false), Step::Absorb);
        assert_eq!(sim.push((0x3000_8000, 0x3000_9000), (0x4000_2000, 0x4000_3000), 3, false), Step::FlushScratch);
        assert_eq!(sim.flushes, 4);

        // Cap check helper enforces SUPER_BATCH_MAX_BUILDS (and RDNA2/custom per-HW caps) strictly for BLAS when enabled.
        assert!(!super_batch_cap_reached(SUPER_BATCH_MAX_BUILDS - 1, false, true));
        assert!(super_batch_cap_reached(SUPER_BATCH_MAX_BUILDS, false, true));
        assert!(!super_batch_cap_reached(SUPER_BATCH_MAX_BUILDS, true, true));
        assert!(!super_batch_cap_reached(SUPER_BATCH_MAX_BUILDS, false, false));
        assert!(!super_batch_cap_reached_with(3, false, true, 4));
        assert!(super_batch_cap_reached_with(4, false, true, 4));
        assert!(!super_batch_cap_reached_with(4, true, true, 4));

        // Kill switch disables absorption (every build flushes immediately).
        sim.settle_trailing();
        sim.flushes = 0;
        sim.absorbed = 0;
        sim.enabled = false;
        assert_eq!(sim.push((0x5000_0000, 0x5000_1000), (0x6000_0000, 0x6000_1000), 4, false), Step::First);
        assert_eq!(sim.push((0x5000_2000, 0x5000_3000), (0x6000_1000, 0x6000_2000), 4, false), Step::FlushCap);
        assert_eq!(sim.absorbed, 0);
        assert_eq!(sim.flushes, 1);
    }
}
