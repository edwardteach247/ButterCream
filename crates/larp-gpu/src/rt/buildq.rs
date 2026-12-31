//! `LARP_RT_BUILD_QUEUE` (default ON / `compute` when late submissions are active;
//! set `0`/`off` to force inline): runs movable bottom-level
//! ray-tracing acceleration structure builds/refits/rehydrates on a dedicated
//! `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue so they overlap with graphics work
//! between the build call and the first trace/TLAS/copy reader.
//!
//! When unset/0, every hook is a single cached check with zero overhead.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::host::HostList;

pub(crate) const OFF: u8 = 0;
pub(crate) const COMPUTE: u8 = 1;

/// `LARP_RT_BUILD_QUEUE`: runs movable bottom-level ray-tracing acceleration
/// structure builds/refits/rehydrates on a dedicated `D3D12_COMMAND_LIST_TYPE_COMPUTE`
/// queue so they overlap with graphics work between the build call and the first
/// trace/TLAS/copy reader. Default ON (`compute`) when late submissions are active;
/// set `0`/`off` to force inline on the title queue.
static MODE_CACHE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(u8::MAX);
/// True when the active host adapter is native Windows AMD RDNA 2 (never Wine).
static NATIVE_RDNA2: AtomicBool = AtomicBool::new(false);

/// Pure policy helper for `LARP_RT_BUILD_QUEUE`: explicit env overrides always
/// win; default ON (`COMPUTE`) when late submissions are active, except default
/// `OFF` (inline on `DIRECT`) on native Windows AMD RDNA 2 where `buildq` hits
/// cross-queue `id=1047` write-write races on structure memory (`op 31`
/// `DEVICE_HUNG`) and ran slower / higher p99 than inline submission.
fn buildq_mode_for(raw: &str, late: bool, native_rdna2: bool) -> (u8, bool) {
    let trimmed = raw.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "0" | "off" | "false" => (OFF, false),
        "compute" | "1" | "on" if late => (COMPUTE, false),
        "compute" | "1" | "on" => (OFF, true),
        "" if late && !native_rdna2 => (COMPUTE, false),
        "" => (OFF, false),
        _ => (OFF, false),
    }
}

#[cold]
#[inline(never)]
fn mode_init() -> u8 {
    let text = std::env::var("LARP_RT_BUILD_QUEUE").unwrap_or_default();
    let trimmed = text.trim();
    let late = crate::host::late();
    let explicit = !trimmed.is_empty();
    let detected_rdna2 = match crate::host::host_if_initialized() {
        Some(host) => {
            let is_rdna2 = host.is_amd_rdna2() && !crate::host::on_wine();
            NATIVE_RDNA2.store(is_rdna2, Ordering::Release);
            is_rdna2
        }
        None if !explicit => {
            // Defer caching until the host device exists so RDNA 2 detection is exact.
            return OFF;
        }
        None => false,
    };
    let native_rdna2 = if explicit { false } else { detected_rdna2 };
    let (m, need_late_warn) = buildq_mode_for(trimmed, late, native_rdna2);
    if need_late_warn {
        tracing::warn!("LARP_RT_BUILD_QUEUE=compute requires late submissions (LARP_GPU_TIMING unset); disabled");
    } else if explicit
        && !matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "compute" | "1" | "on"
        )
    {
        tracing::warn!(value = trimmed, "LARP_RT_BUILD_QUEUE: off or compute; anything else is off");
    }
    if m == COMPUTE {
        tracing::info!("LARP_RT_BUILD_QUEUE=compute: movable BLAS builds routed to a dedicated compute queue (default ON; 0/off disables)");
    } else if native_rdna2 && late {
        tracing::info!("LARP_RT_BUILD_QUEUE: default OFF on native Windows AMD RDNA 2 (LARP_RT_BUILD_QUEUE=compute overrides)");
    }
    MODE_CACHE.store(m, Ordering::Release);
    m
}

#[inline(always)]
pub(crate) fn mode() -> u8 {
    let m = MODE_CACHE.load(Ordering::Relaxed);
    if m != u8::MAX { m } else { mode_init() }
}

/// Must-be-zero safety guard indices.
pub(crate) const TRACE_EARLY: usize = 0;
pub(crate) const TRACE_UNCUT: usize = 1;
pub(crate) const WRONG_QUEUE: usize = 2;
static MBZ: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn guard(at: usize) {
    let n = MBZ[at].fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        let label = match at {
            TRACE_EARLY => "trace waited before its own builds launched",
            TRACE_UNCUT => "trace could not be cut cleanly",
            WRONG_QUEUE => "moved build not on compute list/queue",
            _ => "unknown guard",
        };
        tracing::error!("LARP_RT_BUILD_QUEUE=compute: must-be-zero violated: {label}");
    }
}

/// `LARP_RT_BUILD_TLAS_COMPUTE` (default ON, `=0` disables): also routes
/// in-place TLAS rebuilds (already registered in view-heap slots, with no
/// post-build compacted-size query) onto the dedicated `COMPUTE` RT build
/// queue so BLAS + TLAS builds execute back-to-back asynchronously without
/// stalling the graphics queue between them.
#[inline]
fn tlas_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_BUILD_TLAS_COMPUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("LARP_RT_BUILD_TLAS_COMPUTE=0: keeping TLAS builds inline on graphics queue");
        }
        on
    })
}

/// `LARP_RT_BUILD_POSTBUILD_COMPUTE` (default ON, `=0` disables): routes
/// compacted-size BLAS builds (`!j.posts.is_empty()` whose destinations are
/// GPU-owned staging slots) onto the dedicated `COMPUTE` RT build queue.
#[inline]
fn postbuild_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_BUILD_POSTBUILD_COMPUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("LARP_RT_BUILD_POSTBUILD_COMPUTE=0: keeping postbuild BLAS builds inline on graphics queue");
        }
        on
    })
}

/// `LARP_RT_COPY_COMPUTE` (default ON, `=0` disables): routes bottom-level
/// compaction/clone copies (`CopyRaytracingAccelerationStructure`) onto the
/// dedicated `COMPUTE` RT build queue instead of stalling graphics.
#[inline]
pub(super) fn copy_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_RT_COPY_COMPUTE")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
        if !on {
            tracing::info!("LARP_RT_COPY_COMPUTE=0: keeping RT compaction copies inline on graphics queue");
        }
        on
    })
}

/// Parses `LARP_RT_TARGETED_FENCES` (default ON; `0`/`off`/`false`/`no` disables).
#[inline]
fn parse_targeted_fences(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// `LARP_RT_TARGETED_FENCES` (default ON, `=0` falls back to conservative waits):
/// enables targeted `rt::buildq` launch source waits (launching queue's `mark` +
/// opposite queue's `other_rt_touch` + sparse `rt_tiles_fence`) and per-AS
/// `ready_fence` wait resolution when a boundary specifies exact `known_tlas`.
#[inline]
pub(crate) fn targeted_fences_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_RT_TARGETED_FENCES").ok();
        let on = parse_targeted_fences(raw.as_deref());
        if !on {
            tracing::info!("LARP_RT_TARGETED_FENCES=0: using conservative rt::buildq fence waits");
        }
        on
    })
}

/// Stage 0 per-wait-source attribution counters (always active), logged every 30 s.
static WAIT_FROM_GFX_STEP: AtomicU64 = AtomicU64::new(0);
static WAIT_FROM_RT_READ: AtomicU64 = AtomicU64::new(0);
static WAIT_FROM_RT_WRITE: AtomicU64 = AtomicU64::new(0);
static WAIT_FROM_COPIES_UPLOAD: AtomicU64 = AtomicU64::new(0);
static WAITS_ELIDED: AtomicU64 = AtomicU64::new(0);
static WAITS_DOWNGRADED_TO_WRITE: AtomicU64 = AtomicU64::new(0);
static WAITS_KEPT_CONSERVATIVE: AtomicU64 = AtomicU64::new(0);
static POOL_VERTEX_SNAPSHOTS: AtomicU64 = AtomicU64::new(0);
static POOL_VERTEX_SNAPSHOT_BYTES: AtomicU64 = AtomicU64::new(0);
static POOL_VERTEX_SNAPSHOT_DEDUPED: AtomicU64 = AtomicU64::new(0);
static WAIT_LOG_LAST_MS: AtomicU64 = AtomicU64::new(0);
static WAIT_LOG_START: OnceLock<std::time::Instant> = OnceLock::new();

fn maybe_log_wait_stats() {
    let now_ms = WAIT_LOG_START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let last = WAIT_LOG_LAST_MS.load(Ordering::Relaxed);
    if now_ms.saturating_sub(last) < 30_000 {
        return;
    }
    if WAIT_LOG_LAST_MS
        .compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    tracing::info!(
        wait_from_gfx_step = WAIT_FROM_GFX_STEP.load(Ordering::Relaxed),
        wait_from_rt_read = WAIT_FROM_RT_READ.load(Ordering::Relaxed),
        wait_from_rt_write = WAIT_FROM_RT_WRITE.load(Ordering::Relaxed),
        wait_from_copies_upload = WAIT_FROM_COPIES_UPLOAD.load(Ordering::Relaxed),
        waits_elided = WAITS_ELIDED.load(Ordering::Relaxed),
        waits_downgraded_to_write = WAITS_DOWNGRADED_TO_WRITE.load(Ordering::Relaxed),
        waits_kept_conservative = WAITS_KEPT_CONSERVATIVE.load(Ordering::Relaxed),
        rt_buildq_pool_vertices = POOL_VERTEX_SNAPSHOTS.load(Ordering::Relaxed),
        rt_buildq_pool_vertex_bytes = POOL_VERTEX_SNAPSHOT_BYTES.load(Ordering::Relaxed),
        rt_buildq_pool_vertex_deduped = POOL_VERTEX_SNAPSHOT_DEDUPED.load(Ordering::Relaxed),
        "rt::buildq wait-source attribution (Stage 0)"
    );
}

/// Source metadata passed from `Host::send_groups_rt` into `rt::buildq::boundary`
/// and `launch_ready` for Stage 0 wait-source attribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaunchWaitMeta {
    pub(crate) launch_queue: usize,
    pub(crate) sparse_bumped: bool,
    pub(crate) other_non_targeted: bool,
    pub(crate) other_rt_read: u64,
    pub(crate) other_rt_write: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitSource {
    GfxStep,
    RtRead,
    RtWrite,
    CopiesUpload,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResolvedSrcWait {
    target: u64,
    source: WaitSource,
    downgraded_to_write: bool,
    kept_conservative: bool,
}

/// Monotonic counter bumped whenever `rt.rs` records a non-movable `GRAPHICS`
/// write to `'host ray tracing: structure memory'` (`BNT-072`), so `launch_ready`
/// attributes the `GRAPHICS -> COMPUTE` wait to `WaitSource::RtWrite` and raises
/// stale or missing `fences[GRAPHICS]` wait targets to cover the submitted fence.
static GFX_RT_WRITE_GEN: AtomicU64 = AtomicU64::new(0);
/// Highest `GRAPHICS` fence signalled after an RT write was recorded (`BNT-072`).
static GFX_RT_WRITE_SUBMITTED_FENCE: AtomicU64 = AtomicU64::new(0);
/// Highest `GFX_RT_WRITE_GEN` observed when `note_gfx_rt_write_fence` recorded
/// `GFX_RT_WRITE_SUBMITTED_FENCE` (`BNT-072`).
static GFX_RT_WRITE_SUBMITTED_GEN: AtomicU64 = AtomicU64::new(0);

/// Returns `true` when a non-movable RT write recorded on `list` executes on
/// `GRAPHICS` while `buildq` is active on `COMPUTE` and must bump `GFX_RT_WRITE_GEN`.
#[inline]
pub(super) const fn should_note_gfx_rt_write(
    is_compute_pass: bool,
    is_compute_list: bool,
    buildq_is_compute: bool,
) -> bool {
    !is_compute_pass && !is_compute_list && buildq_is_compute
}

/// Records that `rt.rs` emitted a non-movable `GRAPHICS` write targeting RT
/// structure memory while `buildq` is active (`COMPUTE`).
#[inline]
pub(super) fn note_gfx_rt_write() {
    GFX_RT_WRITE_GEN.fetch_add(1, Ordering::Release);
}

/// Calls [`note_gfx_rt_write`] only when `should_note_gfx_rt_write` holds.
#[inline]
pub(super) fn note_gfx_rt_write_if(is_compute_pass: bool, is_compute_list: bool) {
    if should_note_gfx_rt_write(is_compute_pass, is_compute_list, mode() == COMPUTE) {
        note_gfx_rt_write();
    }
}

/// Tags `fence` as the submitted `GRAPHICS` fence covering the latest recorded
/// `GFX_RT_WRITE_GEN` (`BNT-072`). Call right alongside
/// `last_rt_write_fence[GRAPHICS].fetch_max(fence, Ordering::Release)`.
#[inline]
pub(crate) fn note_gfx_rt_write_fence(fence: u64) {
    if fence == 0 {
        return;
    }
    let rec_gen = GFX_RT_WRITE_GEN.load(Ordering::Acquire);
    if rec_gen == 0 {
        return;
    }
    // Store fence before gen with Release so `launch_ready`'s reverse-order
    // Acquire loads always see a fence at least as new as `submitted_gen`.
    GFX_RT_WRITE_SUBMITTED_FENCE.fetch_max(fence, Ordering::Release);
    GFX_RT_WRITE_SUBMITTED_GEN.fetch_max(rec_gen, Ordering::Release);
}

/// Resolves the wait target and Stage 0 attribution for one source queue (`src`)
/// inside `launch_ready`, accounting for any pending `GRAPHICS` RT-structure write
/// (`gfx_rt_pending`) or unwaited submitted RT-write fence (`gfx_rt_submitted_fence`).
/// Raises `GRAPHICS` waits to `raw_target.max(gfx_rt_submitted_fence)` so stale or
/// missing `wait_vals[GRAPHICS]` never clear a newer RT write (`BNT-072`).
#[inline]
fn resolve_src_wait_with_gfx_rt(
    src: usize,
    raw_target: u64,
    meta: LaunchWaitMeta,
    gfx_rt_pending: bool,
    gfx_rt_submitted_fence: u64,
) -> ResolvedSrcWait {
    if src == crate::queues::GRAPHICS
        && (gfx_rt_pending || gfx_rt_submitted_fence > raw_target)
    {
        let target = raw_target.max(gfx_rt_submitted_fence);
        return ResolvedSrcWait {
            target,
            source: WaitSource::RtWrite,
            downgraded_to_write: false,
            kept_conservative: target > raw_target,
        };
    }
    let launch_slot = meta.launch_queue.min(1);
    if src == launch_slot {
        let source = if meta.sparse_bumped {
            WaitSource::CopiesUpload
        } else {
            WaitSource::GfxStep
        };
        return ResolvedSrcWait {
            target: raw_target,
            source,
            downgraded_to_write: false,
            kept_conservative: false,
        };
    }
    if meta.other_non_targeted {
        return ResolvedSrcWait {
            target: raw_target,
            source: WaitSource::RtWrite,
            downgraded_to_write: false,
            kept_conservative: false,
        };
    }
    let read_dominates = meta.other_rt_read > meta.other_rt_write && raw_target <= meta.other_rt_read;
    let source = if read_dominates { WaitSource::RtRead } else { WaitSource::RtWrite };
    ResolvedSrcWait {
        target: raw_target,
        source,
        downgraded_to_write: false,
        kept_conservative: false,
    }
}

/// Fails closed when a `GRAPHICS` RT-structure write was noted unless the
/// submitted generation matches `recorded_gen` and `launch_ready` actually
/// covered `submitted_fence` with a non-zero `fences[GRAPHICS]` wait edge.
#[inline]
const fn should_advance_gfx_rt_write_gen(
    gfx_rt_pending: bool,
    gfx_wait_target: u64,
    recorded_gen: u64,
    submitted_gen: u64,
    submitted_fence: u64,
) -> bool {
    gfx_rt_pending
        && gfx_wait_target > 0
        && submitted_fence > 0
        && recorded_gen == submitted_gen
        && gfx_wait_target >= submitted_fence
}

#[cfg(test)]
#[inline]
fn resolve_src_wait(
    src: usize,
    raw_target: u64,
    meta: LaunchWaitMeta,
) -> ResolvedSrcWait {
    resolve_src_wait_with_gfx_rt(src, raw_target, meta, false, 0)
}

/// Classifies a host submission's RT work into `(has_rt_write, has_rt_read)`.
/// `orphan_boundary` (`has_rt_boundary` set on a list while `rt_at` is empty)
/// fails closed as `has_rt_write = true`.
#[inline]
pub(crate) fn classify_rt_work(
    any_rt_write_flag: bool,
    any_rt_read_flag: bool,
    any_rt_boundary_flag: bool,
    rt_at: &[(usize, Boundary)],
) -> (bool, bool) {
    let any_boundary_launch = rt_at.iter().any(|(_, b)| !b.launches.is_empty());
    let any_boundary_wait = rt_at.iter().any(|(_, b)| b.wait);
    let orphan_boundary = any_rt_boundary_flag && rt_at.is_empty();
    let has_rt_write = any_rt_write_flag || any_boundary_launch || orphan_boundary;
    let has_rt_read = any_rt_read_flag || any_boundary_wait;
    (has_rt_write, has_rt_read)
}

/// Sentinel stored in a `Structure`'s per-AS `ready_fence` when an async
/// `rt::buildq` build/copy was recorded for it but has not yet launched on
/// the compute queue. Any wait encountering `READY_PENDING` falls back to a
/// conservative full wait (`*q.value`).
pub(super) const READY_PENDING: u64 = u64::MAX;

/// Maximum consecutive BLAS builds accumulated in one cross-call super-batch wave
/// before emitting a trailing UAV flush barrier (`PEG-9`).
pub(super) const SUPER_BATCH_MAX_BUILDS: usize = 64;

/// Parses `LARP_RT_SUPER_BATCH` (default ON; `0`/`off`/`false`/`no` disables).
#[inline]
fn parse_super_batch(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether cross-call RT BLAS super-batching over `LARP_RT_TRANSIENT_POOL`
/// scratch slices is active (default ON whenever `LARP_RT_PARALLEL_BUILDS` and
/// `LARP_RT_TRANSIENT_POOL` are enabled and `LARP_RT_BUILD_BARRIERS!=1`).
#[inline]
pub(super) fn super_batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_RT_SUPER_BATCH").ok();
        let env_on = parse_super_batch(raw.as_deref());
        let force_all = std::env::var_os("LARP_RT_BUILD_BARRIERS").is_some_and(|v| v == "1");
        let on = env_on && crate::barriers::rt_parallel() && super::transient_pool_enabled() && !force_all;
        if !env_on {
            tracing::info!("LARP_RT_SUPER_BATCH=0: cross-call BLAS super-batching disabled");
        }
        on
    })
}

/// Outcome of admitting a BLAS build batch into a [`SuperBatchAccumulator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BatchStep {
    /// First build in an empty wave.
    First,
    /// Proven-disjoint destination BLAS and transient scratch slice: intermediate
    /// UAV barrier absorbed into the current wave.
    Absorb,
    /// Destination BLAS overlaps an earlier build in the wave: split barrier required.
    FlushDestAlias,
    /// Transient scratch wrapped, overflowed, changed epoch, or overlapped: flush barrier required.
    FlushScratchOverflow,
    /// Wave reached [`SUPER_BATCH_MAX_BUILDS`]: flush barrier required.
    FlushBatchCap,
}

struct ActiveSlab {
    resource: ID3D12Resource,
    recycle: Arc<super::RecycledUav>,
    cursor: super::scratch::DisjointScratchCursor,
}

// SAFETY: `ID3D12Resource` is free-threaded; `RecycledUav` is `Send + Sync`.
unsafe impl Send for ActiveSlab {}

/// Cross-call RT BLAS super-batch accumulator (`PEG-9`) tracking both
/// destination BLAS ranges and transient-pool scratch slices on a `Pending`
/// compute list so independent BLAS builds share one slab and fire in one
/// parallel GPU wave followed by a single trailing UAV barrier.
pub(super) struct SuperBatchAccumulator {
    active: Option<ActiveSlab>,
    next_epoch: u64,
    max_builds: usize,
    default_slab_bytes: u64,
    builds: usize,
    active_epoch: Option<u64>,
    dest_ranges: Vec<(u64, u64)>,
    scratch_ranges: Vec<(u64, u64)>,
}

impl Default for SuperBatchAccumulator {
    fn default() -> Self {
        Self::new(SUPER_BATCH_MAX_BUILDS, super::scratch::DEFAULT_SUPER_BATCH_SLAB_BYTES)
    }
}

#[inline]
fn sb_overlaps_sorted(sorted: &[(u64, u64)], start: u64, end: u64) -> bool {
    if sorted.is_empty() || end <= start {
        return false;
    }
    let idx = sorted.partition_point(|&(s, _)| s < end);
    idx > 0 && sorted[idx - 1].1 > start
}

fn sb_insert_sorted(dst: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let pos = dst.partition_point(|&(s, _)| s < start);
    let mut lo = pos;
    let mut ms = start;
    let mut me = end;
    if lo > 0 && dst[lo - 1].1 >= ms {
        lo -= 1;
        ms = dst[lo].0;
        me = me.max(dst[lo].1);
    }
    let mut hi = pos;
    while hi < dst.len() && dst[hi].0 <= me {
        me = me.max(dst[hi].1);
        hi += 1;
    }
    if lo == hi {
        dst.insert(lo, (ms, me));
    } else {
        dst[lo] = (ms, me);
        if hi > lo + 1 {
            dst.drain((lo + 1)..hi);
        }
    }
}

impl SuperBatchAccumulator {
    pub(super) fn new(max_builds: usize, default_slab_bytes: u64) -> Self {
        Self {
            active: None,
            next_epoch: 1,
            max_builds: max_builds.max(1),
            default_slab_bytes: default_slab_bytes.max(super::scratch::SCRATCH_ALIGN),
            builds: 0,
            active_epoch: None,
            dest_ranges: Vec::new(),
            scratch_ranges: Vec::new(),
        }
    }

    /// Resets wave tracking to contain only `(dest, scratch)` at `epoch`.
    fn reset_wave(&mut self, dest: (u64, u64), scratch: (u64, u64), epoch: u64) {
        self.dest_ranges.clear();
        self.scratch_ranges.clear();
        if dest.1 > dest.0 {
            self.dest_ranges.push(dest);
        }
        if scratch.1 > scratch.0 {
            self.scratch_ranges.push(scratch);
        }
        self.active_epoch = Some(epoch);
        self.builds = 1;
    }

    /// Verifies destination-BLAS and scratch-slice disjointness (fail closed on
    /// empty/overflowing ranges, scratch wrap, epoch mismatch, dest alias, or wave cap).
    pub(super) fn record_build(
        &mut self,
        dest_range: (u64, u64),
        scratch_range: (u64, u64),
        scratch_epoch: u64,
        scratch_wrapped: bool,
    ) -> BatchStep {
        if dest_range.1 <= dest_range.0 || scratch_range.1 <= scratch_range.0 {
            self.reset_wave(dest_range, scratch_range, scratch_epoch);
            return BatchStep::FlushScratchOverflow;
        }
        if self.builds == 0 {
            self.reset_wave(dest_range, scratch_range, scratch_epoch);
            return BatchStep::First;
        }
        if scratch_wrapped
            || self.active_epoch != Some(scratch_epoch)
            || sb_overlaps_sorted(&self.scratch_ranges, scratch_range.0, scratch_range.1)
        {
            self.reset_wave(dest_range, scratch_range, scratch_epoch);
            return BatchStep::FlushScratchOverflow;
        }
        if sb_overlaps_sorted(&self.dest_ranges, dest_range.0, dest_range.1) {
            self.reset_wave(dest_range, scratch_range, scratch_epoch);
            return BatchStep::FlushDestAlias;
        }
        if self.builds >= self.max_builds {
            self.reset_wave(dest_range, scratch_range, scratch_epoch);
            return BatchStep::FlushBatchCap;
        }
        sb_insert_sorted(&mut self.dest_ranges, dest_range.0, dest_range.1);
        sb_insert_sorted(&mut self.scratch_ranges, scratch_range.0, scratch_range.1);
        self.builds += 1;
        BatchStep::Absorb
    }

    /// Allocates a disjoint 256-byte-aligned slice from the active transient-pool
    /// slab, or provisions a new slab via `take_slab` when none exists or `need`
    /// exceeds the current slab's usable capacity.
    pub(super) fn alloc_scratch(
        &mut self,
        need: u64,
        take_slab: impl FnOnce(u64) -> Option<(ID3D12Resource, super::RecycledUav)>,
    ) -> Option<(ID3D12Resource, Arc<super::RecycledUav>, super::scratch::ScratchSlice)> {
        let aligned = need.max(1).checked_next_multiple_of(super::scratch::SCRATCH_ALIGN)?;
        if let Some(active) = self.active.as_mut()
            && let Some(slice) = active.cursor.alloc(aligned)
        {
            if slice.epoch > self.next_epoch {
                self.next_epoch = slice.epoch;
            }
            return Some((active.resource.clone(), Arc::clone(&active.recycle), slice));
        }
        let had_active = self.active.is_some();
        let req_bytes = aligned.max(self.default_slab_bytes);
        let (resource, recycle) = take_slab(req_bytes)?;
        let cap = recycle.cap;
        // SAFETY: live default-heap UAV buffer returned by `take_slab`.
        let base_gpu = unsafe { resource.GetGPUVirtualAddress() };
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        let mut cursor = super::scratch::DisjointScratchCursor::new(base_gpu, cap, self.next_epoch);
        let mut slice = cursor.alloc(aligned)?;
        if had_active {
            slice.wrapped = true;
        }
        let recycle = Arc::new(recycle);
        let ret = (resource.clone(), Arc::clone(&recycle), slice);
        self.active = Some(ActiveSlab { resource, recycle, cursor });
        Some(ret)
    }

    /// Detaches and returns the active transient-pool slab once the owning `Pending`
    /// compute list is closed/submitted so `Pending` never keeps `Arc<RecycledUav>` pinned
    /// alive past GPU retirement (preventing `CardTransient` heap leaks when `Arc<Pending>`
    /// outlives submission in `PostBuild`/`Boundary`/compaction handles).
    fn release_slab(&mut self) -> Option<ActiveSlab> {
        self.builds = 0;
        self.active_epoch = None;
        self.dest_ranges.clear();
        self.scratch_ranges.clear();
        self.active.take()
    }

    #[cfg(test)]
    pub(super) fn clear_after_flush(&mut self) -> usize {
        let flushed = self.builds;
        self.builds = 0;
        self.active_epoch = None;
        self.dest_ranges.clear();
        self.scratch_ranges.clear();
        flushed
    }
}

/// Movable builds: BLAS builds (with no post-build asks, or with GPU-owned
/// staging post-build asks when `LARP_RT_BUILD_POSTBUILD_COMPUTE=1`), plus
/// in-place TLAS rebuilds (`LARP_RT_BUILD_TLAS_COMPUTE=1`, default ON).
pub(super) fn movable(jobs: &[super::Job]) -> bool {
    let allow_top = tlas_compute_enabled();
    let allow_posts = postbuild_compute_enabled();
    jobs.iter().all(|j| {
        let posts_ok = j.posts.is_empty()
            || (allow_posts
                && j.posts.iter().all(|&dest| {
                    crate::regions::owned(dest as usize, 8) || crate::pieces::holds(dest, 8)
                }));
        posts_ok && (!j.top || (allow_top && super::is_top_shown_built(j.dest)))
    })
}

/// Number of created `Pending` BLAS compute lists that have not yet launched or dropped.
static PENDING_UNLAUNCHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(crate) fn has_any_work() -> bool {
    if PENDING_UNLAUNCHED.load(Ordering::Acquire) > 0 {
        return true;
    }
    QUEUE.get().and_then(|q| q.as_ref()).is_some_and(|q| {
        let sig = q.signaled.load(Ordering::Acquire);
        sig > 0
            && (sig > q.waited[0].load(Ordering::Acquire)
                || (crate::queues::compute_queue() && sig > q.waited[1].load(Ordering::Acquire)))
    })
}

/// True when the RT build compute queue has deferred (not-yet-launched) work or
/// signaled work that `queue_idx` has not yet issued a GPU `Wait` on.
#[inline]
pub(crate) fn has_unwaited_on(queue_idx: usize) -> bool {
    // Load `DEFERRED.count` (Acquire) BEFORE `q.signaled` (Acquire) to pair with
    // `launch_ready`'s `q.signaled.store(Release)` -> `DEFERRED.finish_one(Release)`.
    if !DEFERRED.is_empty() {
        return true;
    }
    QUEUE.get().and_then(|q| q.as_ref()).is_some_and(|q| {
        let sig = q.signaled.load(Ordering::Acquire);
        sig > 0 && sig > q.waited[queue_idx.min(1)].load(Ordering::Acquire)
    })
}

/// A title-queue reader of host acceleration structures (TLAS build, compacted-size build,
/// or AS copy): cut the list before it with a wait on the RT build compute queue if work
/// is already in flight, or mark the list to wait at submission time if another parallel
/// recording thread later records an RT build ahead of this list.
pub(super) fn reader(list: usize) {
    if mode() != COMPUTE {
        return;
    }
    let Some(host) = crate::list::host_list(list as crate::object::This) else { return };
    if host.rt_waits_before() {
        return;
    }
    if has_any_work() {
        if !crate::list::rt_trace_cut(list as crate::object::This) {
            guard(TRACE_UNCUT);
        }
    } else {
        host.rt_wait_before(Vec::new());
    }
}

/// Ensures `queue` waits on all signaled work on the RT build compute queue
/// before executing commands (e.g. `UpdateTileMappings` on sparse RT resources).
pub(crate) fn wait_queue(queue_idx: usize, queue: &ID3D12CommandQueue) {
    if mode() != COMPUTE {
        return;
    }
    let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) else {
        return;
    };
    ensure_deferred_visible(q);
    let value = q.signaled.load(Ordering::Acquire);
    let slot = queue_idx.min(1);
    if value == 0 || value <= q.waited[slot].load(Ordering::Acquire) {
        return;
    }
    // Same D3D12 command queue: FIFO execution order already guarantees completion.
    if q.shared_host_compute && slot == crate::queues::COMPUTE {
        q.waited[slot].fetch_max(value, Ordering::AcqRel);
        return;
    }
    // SAFETY: our queue and compute build queue's fence at an already-signalled value.
    // Wave B.3 (Wall V2-11): in Release (`!d3d12_debug()`), elide redundant WDDM
    // `queue.Wait` packets when the GPU has already retired `value`; keep explicit
    // Wait under D3D12 debug layer so its cross-queue tracker observes every edge.
    if !crate::host::d3d12_debug() && q.is_completed(value) {
        q.waited[slot].fetch_max(value, Ordering::AcqRel);
        return;
    }
    if let Err(e) = unsafe { crate::host::queue_wait(queue, &q.fence, value) } {
        guard(TRACE_EARLY);
        tracing::warn!(error = %e, "LARP_RT_BUILD_QUEUE=compute: wait failed");
    } else {
        q.waited[slot].fetch_max(value, Ordering::AcqRel);
        crate::cardzones::behind(slot, crate::cardzones::WAIT_OTHER);
    }
}

/// Returns `(&fence, val)` for the async-compute RT build queue whenever it has
/// signaled work (`val > 0`), so `CopyJob::RtTiles` on the copy queue can issue
/// an explicit `Wait` once per new `val` before `UpdateTileMappings` on sparse RT
/// resources (`Extra-5A-15` `id=1047` Invariant #1).
pub(crate) fn current_fence_for_wait() -> Option<(&'static ID3D12Fence, u64)> {
    let q = QUEUE.get().and_then(|q| q.as_ref())?;
    ensure_deferred_visible(q);
    let val = q.signaled.load(Ordering::Acquire);
    if val == 0 {
        return None;
    }
    Some((&q.fence, val))
}

struct Queue {
    queue: ID3D12CommandQueue,
    /// True when `queue` shares `Host.queues[COMPUTE]` (Wave D.1 3-queue consolidation):
    /// eliminates a 2nd `COMPUTE` WDDM hardware queue & redundant same-queue `Wait` packets.
    shared_host_compute: bool,
    fence: ID3D12Fence,
    /// Monotonic cached `GetCompletedValue()` watermark for `fence`, avoiding
    /// repeated virtual COM calls on already-retired async-compute RT fences.
    completed: AtomicU64,
    value: Mutex<u64>,
    signaled: AtomicU64,
    /// Highest RT-compute fence value that built/updated/copied any per-frame dynamic
    /// BLAS (`writes_frame_blas == true`, including in-place rehydrates overwriting an
    /// existing GPU VA). Updated under `value` lock BEFORE `signaled`; every targeted
    /// TLAS trace wait covers at least `frame_blas_fence` so in-place BLAS updates
    /// referenced by a TLAS's instance descriptors are always ready (`id=1047`
    /// BLAS-under-TLAS immunity).
    frame_blas_fence: AtomicU64,
    /// Highest RT-compute fence value that built a fresh background streaming rehydrate
    /// BLAS or compaction copy (`writes_stream_blas == true`). New streaming BLASes
    /// occupy fresh GPU VAs that earlier TLASes cannot reference, so targeted per-frame
    /// TLAS waits do NOT stall behind `stream_blas_fence` (`V3-6.2` dual-lane BLAS fences);
    /// any TLAS built after them transitively covers them via `tlas.ready_fence`, and
    /// conservative `wait_all` waits cover `full_value` (`>= max(frame, stream)`).
    stream_blas_fence: AtomicU64,
    /// Highest RT-compute fence value that wrote to the positions pool.
    #[allow(dead_code)]
    last_positions_fence: AtomicU64,
    /// Highest RT-compute fence value each host title queue (`GRAPHICS`, `COMPUTE`)
    /// has already executed a `Wait` on, avoiding redundant GPU pipeline flushes.
    waited: [AtomicU64; 2],
    /// Highest host queue (`GRAPHICS`, `COMPUTE`) fence value the RT build compute
    /// queue has already executed a `Wait` on.
    waited_src: [AtomicU64; 2],
    /// Highest `GFX_RT_WRITE_GEN` observed across a non-zero `fences[GRAPHICS]`
    /// wait inside `launch_ready` (`BNT-072`).
    waited_gfx_rt_write_gen: AtomicU64,
    /// Highest `rt_tiles_fence` value (`CopyJob::RtTiles`) the RT build compute
    /// queue has already executed a `Wait` on (`Extra-5A-15` `id=1047` Invariant #1/#2).
    waited_rt_tiles: AtomicU64,
}

// SAFETY: D3D12 command queues and fences are free-threaded.
unsafe impl Send for Queue {}
unsafe impl Sync for Queue {}

impl Queue {
    #[inline]
    fn poll_completed(&self) -> u64 {
        let done = crate::host::fence_completed_value(&self.fence);
        let prev = self.completed.load(Ordering::Relaxed);
        if done > prev {
            self.completed.fetch_max(done, Ordering::Release);
            done
        } else {
            prev
        }
    }

    #[inline]
    fn is_completed(&self, value: u64) -> bool {
        self.completed.load(Ordering::Acquire) >= value || self.poll_completed() >= value
    }
}

static QUEUE: OnceLock<Option<Queue>> = OnceLock::new();

fn queue() -> Option<&'static Queue> {
    QUEUE
        .get_or_init(|| {
            let host = crate::host::host()?;
            let shared_host_compute = crate::queues::compute_queue();
            // SAFETY: plain D3D12 compute queue (or cloned host compute queue) and fence creation.
            let made = unsafe {
                let q_res = if shared_host_compute {
                    Ok(host.compute_queue_clone())
                } else {
                    host.device
                        .CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                            ..Default::default()
                        })
                };
                q_res.and_then(|q| host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).map(|f| (q, f)))
            };
            match made {
                Ok((queue, fence)) => {
                    if shared_host_compute {
                        tracing::info!(
                            "LARP_RT_BUILD_QUEUE=compute: unified onto Host.queues[COMPUTE] (3-queue topology)"
                        );
                    } else {
                        crate::host::name(&queue, || "host ray tracing: structure builds (compute)".into());
                        tracing::info!("LARP_RT_BUILD_QUEUE=compute: dedicated compute queue created");
                    }
                    Some(Queue {
                        queue,
                        shared_host_compute,
                        fence,
                        completed: AtomicU64::new(0),
                        value: Mutex::new(0),
                        signaled: AtomicU64::new(0),
                        frame_blas_fence: AtomicU64::new(0),
                        stream_blas_fence: AtomicU64::new(0),
                        last_positions_fence: AtomicU64::new(0),
                        waited: [AtomicU64::new(0), AtomicU64::new(0)],
                        waited_src: [AtomicU64::new(0), AtomicU64::new(0)],
                        waited_gfx_rt_write_gen: AtomicU64::new(0),
                        waited_rt_tiles: AtomicU64::new(0),
                    })
                }
                Err(e) => {
                    tracing::warn!(error = %e, "LARP_RT_BUILD_QUEUE=compute: compute queue creation failed; staying inline");
                    None
                }
            }
        })
        .as_ref()
}

/// Pending compute command list recorded for moved RT builds/copies at a title-list boundary.
pub(crate) struct Pending {
    list: Mutex<Option<Box<HostList>>>,
    /// Set `true` (`AcqRel`) once claimed for immediate or deferred launch, so a `Pending`
    /// is never submitted twice or appended to after being deferred.
    claimed: AtomicBool,
    /// Set `true` (`Release`) only once `queue_execute` + `queue_signal` + `q.signaled` have
    /// actually published (strictly after any deferred launch finishes).
    launched: AtomicBool,
    /// Highest `larp-rt-record` sequence number enqueued onto this `Pending` (`0` = none).
    /// `launch()` waits until `RT_RECORD_DONE >= record_seq` before closing & submitting `list`.
    record_seq: AtomicU64,
    /// Shared post-launch completion flag (e.g. `rt::cache` `sent = true` publication,
    /// `shown_built` `Remake` `LaunchGate` arming), set `true` (`Release`) inside `launch()`
    /// ONLY AFTER `queue_execute`, dual-lane BLAS fences, `p.fence`, and `q.signaled` have all
    /// published so any cache hit or `Remake` is strictly GPU-ordered behind `p`.
    post_launched: Arc<AtomicBool>,
    /// Compute-queue fence value signaled when this list launched (`0` = not yet launched,
    /// `u64::MAX` = dropped without launch). Shared via `Arc` so deferred compactions held
    /// by the compute `HostList` can inspect completion without creating a reference cycle.
    fence: Arc<AtomicU64>,
    /// Shared per-batch destination `Structure::ready_fence` (`READY_PENDING` until `launch()`
    /// stamps `sig` once for every build/copy recorded onto this `Pending`).
    ready_fence: Arc<AtomicU64>,
    /// Shared per-batch abandonment flag marked `true` only if this `Pending` drops without
    /// ever launching on the compute queue.
    abandoned: Arc<AtomicBool>,
    writes_positions: AtomicBool,
    writes_frame_blas: AtomicBool,
    writes_stream_blas: AtomicBool,
    /// Cross-call RT BLAS super-batch slab & disjointness tracker (`PEG-9`).
    super_batch: Mutex<SuperBatchAccumulator>,
    /// Dedicated transient pool-vertex snapshot ring (`NS3-4.2` `B-13`).
    /// Strictly separate from `super_batch` so pre-cut `GRAPHICS`
    /// `CopyBufferRegion` snapshots never wrap over or alias live `COMPUTE`
    /// BLAS build scratch slices.
    snapshot_ring: Mutex<SnapshotRing>,
}

/// Pure gate helper for `B-13` transient pool-vertex snapshots: enabled only
/// when `buildq` runs on `COMPUTE` on non-RDNA2 GPUs (keeping native Windows
/// AMD RDNA 2 safe alongside [`buildq_mode_for`]).
#[inline]
pub(crate) const fn pool_vertex_snapshot_enabled_for(mode: u8, native_rdna2: bool) -> bool {
    mode == COMPUTE && !native_rdna2
}

/// Returns `true` when `rt::buildq` may snapshot transient alias-pool vertex
/// buffers into the scratch ring via `CopyBufferRegion` on the pre-cut
/// `GRAPHICS` list.
#[inline]
pub(crate) fn pool_vertex_snapshot_enabled() -> bool {
    pool_vertex_snapshot_enabled_for(mode(), NATIVE_RDNA2.load(Ordering::Acquire))
}

/// Pure predicate checking whether a geometry input buffer needs a `B-13`
/// transient pool-vertex snapshot before moving its BLAS build onto `COMPUTE`.
#[inline]
pub(crate) const fn needs_pool_vertex_snapshot_for(
    in_pool: bool,
    len: u64,
    mode: u8,
    native_rdna2: bool,
) -> bool {
    pool_vertex_snapshot_enabled_for(mode, native_rdna2) && in_pool && len > 0
}

/// Returns `true` when `[guest_va, guest_va + len)` lies inside the title's
/// transient alias pool (`regions::pool_range_of`) and `B-13` snapshotting is
/// active on this GPU.
#[inline]
pub(crate) fn needs_pool_vertex_snapshot(guest_va: u64, len: u64) -> bool {
    if !pool_vertex_snapshot_enabled() || len == 0 || guest_va == 0 {
        return false;
    }
    let in_pool = crate::regions::pool_range_of(guest_va as usize).is_some();
    needs_pool_vertex_snapshot_for(in_pool, len, mode(), NATIVE_RDNA2.load(Ordering::Acquire))
}

/// Outcome of planning or recording a `B-13` transient pool-vertex snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolVertexSnapshot {
    pub(crate) src_guest_va: u64,
    pub(crate) src_offset: u64,
    pub(crate) dst_offset: u64,
    pub(crate) dst_gpu_va: u64,
    pub(crate) len: u64,
    /// True when an earlier geometry in the same `Pending` already snapshotted
    /// the exact `(src_guest_va, src_offset, len)` span.
    pub(crate) reused: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SnapshotKey {
    guest_va: u64,
    offset: u64,
    len: u64,
}

struct SnapshotSlab {
    resource: ID3D12Resource,
    recycle: Arc<super::RecycledUav>,
}

// SAFETY: `ID3D12Resource` is free-threaded; `RecycledUav` is `Send + Sync`.
unsafe impl Send for SnapshotSlab {}

enum SnapshotPlan {
    Reused(PoolVertexSnapshot),
    Fresh {
        snap: PoolVertexSnapshot,
        new_slab: bool,
    },
}

/// Pure, non-wrapping scratch ledger for `B-13` transient pool-vertex snapshots.
///
/// Exhausted slabs are retired permanently (never wrapped in place) so earlier
/// queued `GRAPHICS` `CopyBufferRegion` commands in the same list can never be
/// overwritten.
struct SnapshotLedger {
    active: Option<super::scratch::DisjointScratchCursor>,
    next_epoch: u64,
    default_slab_bytes: u64,
    seen: Vec<(SnapshotKey, u64, u64)>,
}

impl SnapshotLedger {
    fn new(default_slab_bytes: u64) -> Self {
        Self {
            active: None,
            next_epoch: 1,
            default_slab_bytes: default_slab_bytes.max(super::scratch::SCRATCH_ALIGN),
            seen: Vec::new(),
        }
    }

    fn plan_or_reuse(
        &mut self,
        src_guest_va: u64,
        src_offset: u64,
        len: u64,
        mut on_retire: impl FnMut(),
        alloc_slab: impl FnOnce(u64) -> Option<(u64, u64)>,
    ) -> Option<SnapshotPlan> {
        if src_guest_va == 0 || len == 0 || src_offset.checked_add(len).is_none() {
            return None;
        }
        let aligned = len.checked_next_multiple_of(super::scratch::SCRATCH_ALIGN)?;
        let key = SnapshotKey {
            guest_va: src_guest_va,
            offset: src_offset,
            len,
        };
        if let Some(&(_, dst_offset, dst_gpu_va)) = self.seen.iter().find(|(k, _, _)| *k == key) {
            return Some(SnapshotPlan::Reused(PoolVertexSnapshot {
                src_guest_va,
                src_offset,
                dst_offset,
                dst_gpu_va,
                len,
                reused: true,
            }));
        }
        if let Some(mut cursor) = self.active.take() {
            if let Some(slice) = cursor.alloc(aligned)
                && !slice.wrapped
            {
                let dst_offset = slice.offset;
                let dst_gpu_va = slice.gpu_va();
                self.active = Some(cursor);
                self.seen.push((key, dst_offset, dst_gpu_va));
                return Some(SnapshotPlan::Fresh {
                    snap: PoolVertexSnapshot {
                        src_guest_va,
                        src_offset,
                        dst_offset,
                        dst_gpu_va,
                        len,
                        reused: false,
                    },
                    new_slab: false,
                });
            }
            // Exhausted (or would wrap): retire permanently before allocating a
            // fresh slab so a failed allocation can never hand out offset 0.
            on_retire();
        }
        let req_bytes = aligned.max(self.default_slab_bytes);
        let (base_gpu, cap) = alloc_slab(req_bytes)?;
        self.next_epoch = self.next_epoch.wrapping_add(1).max(1);
        let mut cursor = super::scratch::DisjointScratchCursor::new(base_gpu, cap, self.next_epoch);
        let slice = cursor.alloc(aligned)?;
        if slice.wrapped {
            return None;
        }
        let dst_offset = slice.offset;
        let dst_gpu_va = slice.gpu_va();
        self.active = Some(cursor);
        self.seen.push((key, dst_offset, dst_gpu_va));
        Some(SnapshotPlan::Fresh {
            snap: PoolVertexSnapshot {
                src_guest_va,
                src_offset,
                dst_offset,
                dst_gpu_va,
                len,
                reused: false,
            },
            new_slab: true,
        })
    }

    fn clear(&mut self) {
        self.active = None;
        self.seen.clear();
    }
}

struct SnapshotRing {
    ledger: SnapshotLedger,
    active_slab: Option<SnapshotSlab>,
    retired_slabs: Vec<SnapshotSlab>,
}

impl Default for SnapshotRing {
    fn default() -> Self {
        Self {
            ledger: SnapshotLedger::new(super::scratch::DEFAULT_SUPER_BATCH_SLAB_BYTES),
            active_slab: None,
            retired_slabs: Vec::new(),
        }
    }
}

impl SnapshotRing {
    fn alloc_or_reuse(
        &mut self,
        src_guest_va: u64,
        src_offset: u64,
        len: u64,
        take_slab: impl FnOnce(u64) -> Option<(ID3D12Resource, super::RecycledUav)>,
    ) -> Option<(PoolVertexSnapshot, Option<(ID3D12Resource, Option<Arc<super::RecycledUav>>)>)> {
        let mut created: Option<SnapshotSlab> = None;
        let active_slot = &mut self.active_slab;
        let retired = &mut self.retired_slabs;
        let plan = self.ledger.plan_or_reuse(
            src_guest_va,
            src_offset,
            len,
            || {
                if let Some(slab) = active_slot.take() {
                    retired.push(slab);
                }
            },
            |req_bytes| {
                let (resource, recycle) = take_slab(req_bytes)?;
                let cap = recycle.cap;
                // SAFETY: live default-heap buffer returned by `take_slab`.
                let base_gpu = unsafe { resource.GetGPUVirtualAddress() };
                let recycle = Arc::new(recycle);
                created = Some(SnapshotSlab { resource, recycle });
                Some((base_gpu, cap))
            },
        )?;
        match plan {
            SnapshotPlan::Reused(snap) => {
                POOL_VERTEX_SNAPSHOT_DEDUPED.fetch_add(1, Ordering::Relaxed);
                Some((snap, None))
            }
            SnapshotPlan::Fresh { snap, new_slab } => {
                if new_slab {
                    let slab = created.take()?;
                    let res = slab.resource.clone();
                    let hold_on_src = Arc::clone(&slab.recycle);
                    self.active_slab = Some(slab);
                    POOL_VERTEX_SNAPSHOTS.fetch_add(1, Ordering::Relaxed);
                    POOL_VERTEX_SNAPSHOT_BYTES.fetch_add(len, Ordering::Relaxed);
                    Some((snap, Some((res, Some(hold_on_src)))))
                } else {
                    let res = self.active_slab.as_ref()?.resource.clone();
                    POOL_VERTEX_SNAPSHOTS.fetch_add(1, Ordering::Relaxed);
                    POOL_VERTEX_SNAPSHOT_BYTES.fetch_add(len, Ordering::Relaxed);
                    Some((snap, Some((res, None))))
                }
            }
        }
    }

    fn release(&mut self) -> Vec<Arc<super::RecycledUav>> {
        let mut out = Vec::with_capacity(
            self.retired_slabs.len() + usize::from(self.active_slab.is_some()),
        );
        for slab in self.retired_slabs.drain(..) {
            out.push(slab.recycle);
        }
        if let Some(slab) = self.active_slab.take() {
            out.push(slab.recycle);
        }
        self.ledger.clear();
        out
    }
}

/// Snapshots a transient alias-pool vertex buffer (`regions::pool_range_of`)
/// from `src_res` into `p`'s dedicated scratch snapshot ring via
/// `CopyBufferRegion` on the pre-cut `GRAPHICS` list (`src_list`), returning the
/// replacement GPU VA (`dst_gpu_va`) for the async `buildq` `COMPUTE` BLAS build.
///
/// Lock order: locks only `p.snapshot_ring` (never `p.list`), so it is safe
/// regardless of whether a caller holds `p.list`. New slabs are retained on
/// `src_list` immediately via `hold()` and transferred from `p.snapshot_ring`
/// onto `p`'s compute `HostList` inside [`launch_ready`].
///
/// Caller precondition: `src_res` stays alive for `src_list`'s submission and
/// is in a state valid for `COPY_SOURCE` (or `COMMON` implicit promotion).
pub(crate) fn record_pool_vertex_snapshot(
    p: &Pending,
    src_list: &HostList,
    src_res: &ID3D12Resource,
    src_guest_va: u64,
    src_offset: u64,
    len: u64,
    take_slab: impl FnOnce(u64) -> Option<(ID3D12Resource, super::RecycledUav)>,
) -> Option<PoolVertexSnapshot> {
    if !needs_pool_vertex_snapshot(src_guest_va, len) {
        return None;
    }
    let (snap, copy_args) = {
        let mut ring = p.snapshot_ring.lock().unwrap_or_else(|e| e.into_inner());
        ring.alloc_or_reuse(src_guest_va, src_offset, len, take_slab)?
    };
    if let Some((slab_res, hold_on_src)) = copy_args {
        if let Some(recycle) = hold_on_src {
            src_list.hold(Box::new(recycle));
        }
        // SAFETY: `src_list` is the open pre-cut GRAPHICS command list; `slab_res`
        // is retained on both `src_list` (above) and `p.snapshot_ring` (until
        // `launch_ready` moves it onto the COMPUTE `HostList`); `src_res` is kept
        // alive by the caller; `dst_offset + len <= slab.cap` is guaranteed by
        // `DisjointScratchCursor`. Running the copy on GRAPHICS before
        // `buildq::launch` waits on `fences[GRAPHICS]` avoids alias-pool WAR
        // hazards without stalling GRAPHICS.
        unsafe {
            src_list.list.CopyBufferRegion(
                &slab_res,
                snap.dst_offset,
                src_res,
                src_offset,
                len,
            );
        }
    }
    Some(snap)
}

/// Returns `(resource, base_gpu_va, cap)` for every active/retired `B-13`
/// pool-vertex snapshot slab attached to `p` so `resolve_rt_buffer` can bind
/// bindless SRVs over snapshotted vertex ranges. Returns an empty `Vec` (zero
/// allocation) when no snapshots were recorded on `p`.
pub(super) fn snapshot_slabs(p: &Pending) -> Vec<(ID3D12Resource, u64, u64)> {
    let ring = p.snapshot_ring.lock().unwrap_or_else(|e| e.into_inner());
    let n = ring.retired_slabs.len() + usize::from(ring.active_slab.is_some());
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n);
    for slab in &ring.retired_slabs {
        // SAFETY: live default-heap buffer retained in `p.snapshot_ring`.
        let base = unsafe { slab.resource.GetGPUVirtualAddress() };
        out.push((slab.resource.clone(), base, slab.recycle.cap));
    }
    if let Some(slab) = &ring.active_slab {
        // SAFETY: live default-heap buffer retained in `p.snapshot_ring`.
        let base = unsafe { slab.resource.GetGPUVirtualAddress() };
        out.push((slab.resource.clone(), base, slab.recycle.cap));
    }
    out
}

/// Allocates a disjoint 256-byte-aligned transient-pool scratch slice on `p`
/// for cross-call RT BLAS super-batching (`PEG-9`).
pub(super) fn alloc_super_batch_scratch(
    p: &Pending,
    need: u64,
    take_slab: impl FnOnce(u64) -> Option<(ID3D12Resource, super::RecycledUav)>,
) -> Option<(ID3D12Resource, Arc<super::RecycledUav>, super::scratch::ScratchSlice)> {
    let mut sb = p.super_batch.lock().unwrap_or_else(|e| e.into_inner());
    sb.alloc_scratch(need, take_slab)
}

/// Validates a `(dest_range, scratch_range)` pair against `p`'s active BLAS
/// super-batch wave, returning whether the caller may absorb the intermediate
/// UAV barrier or must flush via `rt_settle` first.
pub(super) fn note_super_batch_build(
    p: &Pending,
    dest_range: (u64, u64),
    scratch_range: (u64, u64),
    scratch_epoch: u64,
    scratch_wrapped: bool,
) -> BatchStep {
    let mut sb = p.super_batch.lock().unwrap_or_else(|e| e.into_inner());
    sb.record_build(dest_range, scratch_range, scratch_epoch, scratch_wrapped)
}

impl Pending {
    #[inline]
    pub(super) fn note_async_record(&self, seq: u64) {
        self.record_seq.fetch_max(seq, Ordering::AcqRel);
    }

    #[inline]
    pub(super) fn post_launched_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.post_launched)
    }

    #[cfg(test)]
    pub(super) fn test_pending() -> Arc<Self> {
        Arc::new(Self {
            list: Mutex::new(None),
            claimed: AtomicBool::new(false),
            launched: AtomicBool::new(true),
            record_seq: AtomicU64::new(0),
            post_launched: Arc::new(AtomicBool::new(false)),
            fence: Arc::new(AtomicU64::new(0)),
            ready_fence: Arc::new(AtomicU64::new(0)),
            abandoned: Arc::new(AtomicBool::new(false)),
            writes_positions: AtomicBool::new(false),
            writes_frame_blas: AtomicBool::new(false),
            writes_stream_blas: AtomicBool::new(false),
            super_batch: Mutex::new(SuperBatchAccumulator::default()),
            snapshot_ring: Mutex::new(SnapshotRing::default()),
        })
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if !*self.launched.get_mut() {
            self.fence.store(u64::MAX, Ordering::Release);
            self.abandoned.store(true, Ordering::Release);
            PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// Shared `(ready_fence, abandoned)` handles for every RT structure recorded onto `p`
/// (zero per-job heap allocations or lock acquisitions).
#[inline]
pub(super) fn handles(p: &Pending) -> (Arc<AtomicU64>, Arc<AtomicBool>) {
    (Arc::clone(&p.ready_fence), Arc::clone(&p.abandoned))
}

/// Records batch-level dual-lane BLAS (`frame` vs `stream`) and positions write flags on `p`
/// (lock-free; safe while `with_list` holds `p.list`).
#[inline]
pub(super) fn note_writes(p: &Pending, is_frame_blas: bool, is_stream_blas: bool, writes_positions: bool) {
    if is_frame_blas && !p.writes_frame_blas.load(Ordering::Relaxed) {
        p.writes_frame_blas.store(true, Ordering::Release);
    }
    if is_stream_blas && !p.writes_stream_blas.load(Ordering::Relaxed) {
        p.writes_stream_blas.store(true, Ordering::Release);
    }
    if writes_positions && !p.writes_positions.load(Ordering::Relaxed) {
        p.writes_positions.store(true, Ordering::Release);
    }
}

/// Returns `(frame_blas_fence, stream_blas_fence)` for diagnostics/telemetry.
#[allow(dead_code)]
#[inline]
pub(crate) fn blas_fences() -> (u64, u64) {
    QUEUE.get().and_then(|q| q.as_ref()).map_or((0, 0), |q| {
        (q.frame_blas_fence.load(Ordering::Acquire), q.stream_blas_fence.load(Ordering::Acquire))
    })
}

/// Shared fence handle for a pending async-compute RT list (no ownership cycle with `Pending`).
pub(super) fn fence_handle(p: &Pending) -> Arc<AtomicU64> {
    Arc::clone(&p.fence)
}

/// Polls the RT build compute queue fence once and returns the highest completed
/// value (cached monotonically on `Queue::completed`). Returns `0` when uninitialized.
#[inline]
pub(super) fn completed_value() -> u64 {
    QUEUE.get().and_then(|q| q.as_ref()).map_or(0, Queue::poll_completed)
}

/// Non-blocking check against a pre-polled `done` watermark (from [`completed_value`]).
#[inline]
pub(super) fn is_pending_done_at(p: &Pending, done: u64) -> bool {
    let v = p.fence.load(Ordering::Acquire);
    v != 0 && v != u64::MAX && v <= done
}

/// Non-blocking check: true iff the compute-queue work for `fence` was launched and has
/// completed on the GPU. Never blocks or waits (safe under `rt::MAP` read locks).
pub(super) fn is_fence_done(fence: &AtomicU64) -> bool {
    let v = fence.load(Ordering::Acquire);
    if v == 0 || v == u64::MAX {
        return false;
    }
    let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) else {
        return false;
    };
    q.is_completed(v)
}

/// Non-blocking check: true iff `p`'s async-compute list was launched and has completed on the GPU.
pub(super) fn is_pending_done(p: &Pending) -> bool {
    is_fence_done(&p.fence)
}

struct ThreadEvent(HANDLE);

impl Drop for ThreadEvent {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            // SAFETY: owned Win32 event handle created by this thread.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

thread_local! {
    static WAIT_EVENT: Option<ThreadEvent> = unsafe { CreateEventW(None, false, false, None) }.ok().map(ThreadEvent);
}

/// Ensures the compute-queue work for `p` has completed on the GPU so CPU-mapped
/// post-build readback slots written by `p` are visible.
pub(crate) fn wait_pending(p: &Pending) {
    let mut v = p.fence.load(Ordering::Acquire);
    if v == 0 && !DEFERRED.is_empty() && !super::on_async_record_thread() {
        if let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) {
            flush_deferred_blocking(q);
            v = p.fence.load(Ordering::Acquire);
        }
    }
    if v == 0 || v == u64::MAX {
        return;
    }
    let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) else {
        return;
    };
    if q.is_completed(v) {
        return;
    }
    WAIT_EVENT.with(|ev| {
        if let Some(ev) = ev {
            // SAFETY: live fence and valid auto-reset event handle; bounded 5s timeout.
            if unsafe { q.fence.SetEventOnCompletion(v, ev.0) }.is_ok() {
                unsafe { WaitForSingleObject(ev.0, 5_000) };
            }
        } else {
            let start = std::time::Instant::now();
            while crate::host::fence_completed_value(&q.fence) < v && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
        }
    });
}

// SAFETY: `HostList` is accessed exclusively under `list` mutex; D3D12 objects are free-threaded.
unsafe impl Send for Pending {}
unsafe impl Sync for Pending {}

/// Launches and/or wait attached immediately before a title `HostList`.
#[derive(Default, Clone)]
pub(crate) struct Boundary {
    pub(crate) launches: Vec<Arc<Pending>>,
    pub(crate) wait: bool,
    pub(crate) own: Vec<Arc<Pending>>,
    /// Known bound TLAS title addresses recorded for the list behind this
    /// boundary. When empty (or when `wait_all` is true), `boundary()` issues a
    /// conservative full wait on `*q.value`.
    pub(crate) known_tlas: Vec<u64>,
    /// Forces a conservative full wait (`*q.value`) regardless of `known_tlas`.
    /// Must remain `true` for `buildq::reader()`, heap-picked RTAS,
    /// `is_positions_slot`, `SLOT_RT_COUNTS`, and parallel-recording unknown TLAS.
    pub(crate) wait_all: bool,
}

impl Boundary {
    pub(crate) fn is_empty(&self) -> bool {
        self.launches.is_empty() && !self.wait
    }

    pub(crate) fn clear(&mut self) {
        self.launches.clear();
        self.wait = false;
        self.own.clear();
        self.known_tlas.clear();
        self.wait_all = false;
    }

    #[allow(dead_code)]
    pub(crate) fn note_known_tlas(&mut self, title: u64) {
        if !self.wait_all && !self.known_tlas.contains(&title) {
            self.known_tlas.push(title);
        }
    }

    #[allow(dead_code)]
    pub(crate) fn note_wait_all(&mut self) {
        self.wait_all = true;
        self.known_tlas.clear();
    }
}

struct IdleList(Box<HostList>);
// SAFETY: idle list is unshared until checked out.
unsafe impl Send for IdleList {}

static IDLE: Mutex<Vec<IdleList>> = Mutex::new(Vec::new());
const IDLE_MOST: usize = 32;
static RUNNING: Mutex<VecDeque<(u64, crate::cardzones::Sending, IdleList)>> = Mutex::new(VecDeque::new());
/// Fence value of `RUNNING.front()` (`0` when `RUNNING` is empty). Updated strictly under
/// `RUNNING`'s lock so `retire()` skips locking whenever `RUNNING` is empty or `done < front`.
static RUNNING_FRONT: AtomicU64 = AtomicU64::new(0);

fn take_list() -> Option<Box<HostList>> {
    let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner()).pop();
    let list = match idle {
        Some(IdleList(list)) => {
            // Recycled lists were already verified `D3D12_COMMAND_LIST_TYPE_COMPUTE` at creation.
            list.open();
            Some(list)
        }
        None => {
            let list = Box::new(crate::host::host()?.new_list_of(crate::allocators::COMPUTE).ok()?);
            // SAFETY: plain query on our newly created list.
            if unsafe { list.list.GetType() } != D3D12_COMMAND_LIST_TYPE_COMPUTE {
                guard(WRONG_QUEUE);
                return None;
            }
            Some(list)
        }
    }?;
    crate::cardzones::own(&list, "layer: ray tracing BLAS build (async compute)");
    Some(list)
}

pub(super) fn pending_at(after: &HostList) -> Option<Arc<Pending>> {
    let _q = queue()?;
    if let Some(p) = after.rt_last_launch().filter(|p| !p.claimed.load(Ordering::Acquire)) {
        return Some(p);
    }
    let list = take_list()?;
    PENDING_UNLAUNCHED.fetch_add(1, Ordering::AcqRel);
    let p = Arc::new(Pending {
        list: Mutex::new(Some(list)),
        claimed: AtomicBool::new(false),
        launched: AtomicBool::new(false),
        record_seq: AtomicU64::new(0),
        post_launched: Arc::new(AtomicBool::new(false)),
        fence: Arc::new(AtomicU64::new(0)),
        ready_fence: Arc::new(AtomicU64::new(READY_PENDING)),
        abandoned: Arc::new(AtomicBool::new(false)),
        writes_positions: AtomicBool::new(false),
        writes_frame_blas: AtomicBool::new(false),
        writes_stream_blas: AtomicBool::new(false),
        super_batch: Mutex::new(SuperBatchAccumulator::default()),
        snapshot_ring: Mutex::new(SnapshotRing::default()),
    });
    after.rt_launch_before(p.clone());
    Some(p)
}

pub(super) fn with_list<R>(p: &Pending, f: impl FnOnce(&HostList) -> R) -> Option<R> {
    let list = p.list.lock().unwrap_or_else(|e| e.into_inner());
    list.as_deref().map(f)
}

/// Computes targeted `[GRAPHICS, COMPUTE]` source fence wait values for
/// `rt::buildq::launch`:
/// - Launching queue (`queue_idx`): `mark.unwrap_or(0)` (transitively covers
///   prior commands, `behind_copies`, and `WHY_TITLE`/`WHY_SHARED` waits on it).
/// - Opposite queue (`other(queue_idx)`): `other_rt_touch` (only flights on the
///   opposite queue that touched RT, preventing stalls behind unrelated non-RT passes).
#[inline]
fn compute_launch_wait_vals(queue_idx: usize, mark: Option<u64>, other_rt_touch: u64) -> [u64; 2] {
    let slot = queue_idx.min(1);
    let mut wait_vals = [0u64; 2];
    wait_vals[slot] = mark.unwrap_or(0);
    wait_vals[crate::queues::other(slot)] = other_rt_touch;
    wait_vals
}

/// Returns `Some(tv)` when `rt_tiles` has an unwaited `rt_tiles_fence` value
/// (`tv > 0 && tv > waited_rt_tiles`).
#[inline]
fn rt_tiles_wait_target(rt_tiles_val: Option<u64>, waited_rt_tiles: u64) -> Option<u64> {
    let tv = rt_tiles_val?;
    (tv > 0 && tv > waited_rt_tiles).then_some(tv)
}

/// Computes the `rt::buildq` fence value a title queue must wait on before
/// executing a tracing/reading list:
/// - Returns `0` when nothing has been signaled on `buildq` (`full_value == 0`).
/// - Returns conservative `full_value` whenever `!targeted` (`LARP_RT_TARGETED_FENCES=0`),
///   `wait_all` is set (`buildq::reader()`, heap-picked RTAS, `is_positions_slot`,
///   `SLOT_RT_COUNTS`, or any unlaunched `b.own`), `known_tlas` is empty (e.g.
///   parallel recording unknown TLAS), or any TLAS in `known_tlas` is absent from
///   `TOP_CACHE` or still `READY_PENDING`.
/// - Otherwise returns `max(frame_blas_fence, max(tlas.ready_fence for tlas in known_tlas))`.
///   Including `frame_blas_fence` guarantees every per-frame dynamic BLAS or in-place
///   rehydrate referenced by a TLAS's instance descriptors is complete (100% immune to
///   `id=1047` BLAS-under-TLAS races), while fresh background streaming rehydrates &
///   compactions on `stream_blas_fence` never stall earlier per-frame TLAS traces (`V3-6.2`).
fn compute_wait_target(
    targeted: bool,
    full_value: u64,
    frame_blas_fence: u64,
    wait_all: bool,
    known_tlas: &[u64],
    mut lookup_tlas_fence: impl FnMut(u64) -> Option<u64>,
) -> u64 {
    if full_value == 0 {
        return 0;
    }
    if !targeted || wait_all || known_tlas.is_empty() {
        return full_value;
    }
    let mut target = frame_blas_fence;
    for &tlas in known_tlas {
        match lookup_tlas_fence(tlas) {
            None | Some(READY_PENDING) => return full_value,
            Some(rf) => {
                target = target.max(rf);
            }
        }
    }
    target
}

/// Returns `true` when an unready `Pending` at a `boundary()` may be deferred to
/// `larp-rt-record` (or a later flush) instead of stalling `larp-submit` in
/// `wait_async_record`:
/// - `wait` must be `false` (the following title list does not wait on `buildq`);
/// - must not share `Host.queues[COMPUTE]` (`larp-rt-record` draining concurrently
///   would submit directly onto `Host.queues[COMPUTE]` outside `Host::submit` / `QUEUE_ORDER`);
/// - must not use sparse RT reserved buffers (`record_jobs` can allocate new sparse tiles
///   and `larp-rt-record` cannot invoke `sparse::send` without holding the submission lock);
/// - disabled under `d3d12_debug()` so cross-queue validation stays lockstep.
#[inline]
fn can_defer_launch(wait: bool, shared_host_compute: bool, rt_uses_sparse: bool, d3d12_debug: bool) -> bool {
    !wait && !shared_host_compute && !rt_uses_sparse && !d3d12_debug
}

struct DeferredLaunch {
    pending: Arc<Pending>,
    rec_seq: u64,
    fences: [ID3D12Fence; 2],
    wait_vals: [u64; 2],
    wait_meta: LaunchWaitMeta,
    rt_tiles: Option<(ID3D12Fence, u64)>,
}

/// FIFO queue of deferred launches serialized by `launch_lock` (which is NEVER held across
/// `wait_async_record`, so `larp-rt-record` can drain ready items without deadlocking).
/// `count` stays elevated until the caller invokes `finish_one()` AFTER publishing the
/// launched item's completion (`q.signaled`, `p.launched`, `p.post_launched`), preserving
/// strict FIFO ordering against inline launches and `has_unwaited_on()`.
struct DeferredQueue<T> {
    queue: Mutex<VecDeque<T>>,
    count: std::sync::atomic::AtomicUsize,
    launch_lock: Mutex<()>,
}

impl<T> DeferredQueue<T> {
    const fn new() -> Self {
        Self {
            queue: Mutex::new(VecDeque::new()),
            count: std::sync::atomic::AtomicUsize::new(0),
            launch_lock: Mutex::new(()),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }

    #[inline]
    fn is_empty_seqcst(&self) -> bool {
        self.count.load(Ordering::SeqCst) == 0
    }

    #[inline]
    fn push_and_peek_front_seq(&self, item: T, rec_seq: impl Fn(&T) -> u64) -> u64 {
        let mut dq = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        dq.push_back(item);
        // `SeqCst` pairs with `RT_RECORD_DONE.store(seq, SeqCst)` + `is_empty_seqcst()`
        // (Dekker barrier: at least one side observes the other's update).
        self.count.fetch_add(1, Ordering::SeqCst);
        dq.front().map_or(u64::MAX, rec_seq)
    }

    #[inline]
    fn finish_one(&self) {
        self.count.fetch_sub(1, Ordering::Release);
    }

    fn drain_ready(&self, rec_seq: impl Fn(&T) -> u64, is_done_seqcst: impl Fn(u64) -> bool, mut run: impl FnMut(T)) {
        loop {
            if self.count.load(Ordering::Acquire) == 0 {
                return;
            }
            let _serial = self.launch_lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                let item = {
                    let mut dq = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                    match dq.front() {
                        Some(front) if is_done_seqcst(rec_seq(front)) => dq.pop_front(),
                        _ => None,
                    }
                };
                let Some(item) = item else { break };
                run(item);
            }
            drop(_serial);
            if self.count.load(Ordering::Acquire) == 0 {
                return;
            }
            let ready = {
                let dq = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                dq.front().is_some_and(|f| is_done_seqcst(rec_seq(f)))
            };
            if !ready {
                return;
            }
        }
    }

    fn flush_blocking(
        &self,
        rec_seq: impl Fn(&T) -> u64,
        is_done_seqcst: impl Fn(u64) -> bool,
        mut wait_seq: impl FnMut(u64),
        mut run: impl FnMut(T),
    ) {
        loop {
            if self.count.load(Ordering::Acquire) == 0 {
                return;
            }
            self.drain_ready(&rec_seq, &is_done_seqcst, &mut run);
            let next = {
                let dq = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                dq.front().map(&rec_seq)
            };
            let Some(seq) = next else {
                // Another thread popped the last item and is finishing `run` under `launch_lock`.
                let _serial = self.launch_lock.lock().unwrap_or_else(|e| e.into_inner());
                if self.count.load(Ordering::Acquire) == 0 {
                    return;
                }
                continue;
            };
            wait_seq(seq);
        }
    }
}

static DEFERRED: DeferredQueue<DeferredLaunch> = DeferredQueue::new();

#[inline]
fn run_deferred_item(q: &Queue, item: DeferredLaunch) {
    let rt_tiles = item.rt_tiles.as_ref().map(|(f, v)| (f, *v));
    launch_ready(
        q,
        &item.pending,
        &item.fences,
        item.wait_vals,
        item.wait_meta,
        rt_tiles,
        true,
    );
}

#[cold]
#[inline(never)]
fn drain_deferred_ready_inner(q: &Queue) {
    DEFERRED.drain_ready(
        |item| item.rec_seq,
        super::is_async_record_done_seqcst,
        |item| run_deferred_item(q, item),
    );
}

#[cold]
#[inline(never)]
fn flush_deferred_blocking(q: &Queue) {
    debug_assert!(!super::on_async_record_thread());
    DEFERRED.flush_blocking(
        |item| item.rec_seq,
        super::is_async_record_done_seqcst,
        super::wait_async_record,
        |item| run_deferred_item(q, item),
    );
}

#[inline]
fn ensure_deferred_visible(q: &Queue) {
    if !DEFERRED.is_empty() {
        if super::on_async_record_thread() {
            drain_deferred_ready_inner(q);
        } else {
            flush_deferred_blocking(q);
        }
    }
}

/// Called by `larp-rt-record` right after advancing `RT_RECORD_DONE` (`SeqCst`) and
/// unlocking `AsyncRecordWorker::state`, draining any deferred launches whose
/// `rec_seq <= RT_RECORD_DONE` without ever waiting on unfinished sequences.
#[inline]
pub(super) fn drain_deferred_ready() {
    if DEFERRED.is_empty_seqcst() {
        return;
    }
    if let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) {
        drain_deferred_ready_inner(q);
    }
}

/// Executes launches and/or places the wait at a submission boundary on `queue`.
///
/// Launch waits cover:
/// 1. `(queue_idx, mark)` on the launching host queue;
/// 2. `(other(queue_idx), other_rt_touch)` on the opposite host queue (only RT-touching
///    flights, or conservative `signalled[other]` when `LARP_RT_TARGETED_FENCES=0`);
/// 3. `rt_tiles` (`CopyJob::RtTiles` `rt_tiles_fence`) before `UpdateTileMappings`
///    targets are written on `buildq` (`Extra-5A-15` `id=1047` Invariant #1/#2).
/// Waits for `larp-rt-record` to finish recording every unclaimed `Pending` in
/// `boundaries` (restricted to `pos == at` when `at` is `Some`). Zero-lock fast
/// path via `RT_RECORD_DONE` when recording has already completed.
#[inline]
pub(crate) fn wait_boundary_records(boundaries: &[(usize, Boundary)], at: Option<usize>) {
    for (pos, b) in boundaries {
        if let Some(target) = at
            && *pos != target
        {
            break;
        }
        for p in &b.launches {
            if p.claimed.load(Ordering::Acquire) {
                continue;
            }
            let rec_seq = p.record_seq.load(Ordering::Acquire);
            if rec_seq > 0 {
                super::wait_async_record(rec_seq);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn boundary(
    queue_idx: usize,
    queue: &ID3D12CommandQueue,
    fences: &[ID3D12Fence; 2],
    mark: Option<u64>,
    other_rt_touch: u64,
    wait_meta: LaunchWaitMeta,
    rt_tiles: Option<(&ID3D12Fence, u64)>,
    b: &Boundary,
) {
    let Some(q) = self::queue() else {
        if !b.launches.is_empty() {
            guard(WRONG_QUEUE);
        }
        return;
    };
    let slot = queue_idx.min(1);
    let can_defer = can_defer_launch(
        b.wait,
        q.shared_host_compute,
        crate::sparse::rt_enabled(),
        crate::host::d3d12_debug(),
    );
    if !can_defer {
        ensure_deferred_visible(q);
    }
    let wait_vals = compute_launch_wait_vals(slot, mark, other_rt_touch);
    for p in &b.launches {
        if can_defer {
            launch_or_defer(q, p, fences, wait_vals, wait_meta, rt_tiles);
        } else {
            launch(q, p, fences, wait_vals, wait_meta, rt_tiles);
        }
    }
    if b.wait {
        let own_unlaunched = b.own.iter().any(|p| !p.launched.load(Ordering::Acquire));
        if own_unlaunched {
            guard(TRACE_EARLY);
        }
        let (full_value, frame_blas) = {
            let val = *q.value.lock().unwrap_or_else(|e| e.into_inner());
            (val, q.frame_blas_fence.load(Ordering::Acquire))
        };
        let target = compute_wait_target(
            targeted_fences_enabled(),
            full_value,
            frame_blas,
            b.wait_all || own_unlaunched,
            &b.known_tlas,
            super::tlas_ready_fence,
        );
        if target > 0 && target > q.waited[slot].load(Ordering::Acquire) {
            if (q.shared_host_compute && slot == crate::queues::COMPUTE)
                || (!crate::host::d3d12_debug() && q.is_completed(target))
            {
                q.waited[slot].fetch_max(target, Ordering::AcqRel);
            } else {
                // SAFETY: our queue and compute build queue's fence at an already-signalled value.
                if let Err(e) = unsafe { crate::host::queue_wait(queue, &q.fence, target) } {
                    guard(TRACE_EARLY);
                    tracing::warn!(error = %e, "LARP_RT_BUILD_QUEUE=compute: wait failed");
                } else {
                    q.waited[slot].fetch_max(target, Ordering::AcqRel);
                    crate::cardzones::behind(slot, crate::cardzones::WAIT_OTHER);
                }
            }
        }
    }
    retire(q);
}

fn launch_or_defer(
    q: &Queue,
    p: &Arc<Pending>,
    fences: &[ID3D12Fence; 2],
    wait_vals: [u64; 2],
    wait_meta: LaunchWaitMeta,
    rt_tiles: Option<(&ID3D12Fence, u64)>,
) {
    if p.claimed.swap(true, Ordering::AcqRel) {
        return;
    }
    let rec_seq = p.record_seq.load(Ordering::Acquire);
    if DEFERRED.is_empty() && super::is_async_record_done(rec_seq) {
        if rec_seq > 0 {
            super::note_wait_rec_fast();
        }
        launch_ready(q, p, fences, wait_vals, wait_meta, rt_tiles, false);
        return;
    }
    let item = DeferredLaunch {
        pending: Arc::clone(p),
        rec_seq,
        fences: fences.clone(),
        wait_vals,
        wait_meta,
        rt_tiles: rt_tiles.map(|(f, v)| (f.clone(), v)),
    };
    let front_seq = DEFERRED.push_and_peek_front_seq(item, |i| i.rec_seq);
    if super::is_async_record_done_seqcst(front_seq) {
        drain_deferred_ready_inner(q);
    }
}

fn launch(
    q: &Queue,
    p: &Pending,
    fences: &[ID3D12Fence; 2],
    wait_vals: [u64; 2],
    wait_meta: LaunchWaitMeta,
    rt_tiles: Option<(&ID3D12Fence, u64)>,
) {
    if p.claimed.swap(true, Ordering::AcqRel) {
        return;
    }
    let rec_seq = p.record_seq.load(Ordering::Acquire);
    if rec_seq > 0 {
        super::wait_async_record(rec_seq);
    }
    launch_ready(q, p, fences, wait_vals, wait_meta, rt_tiles, false);
}

/// Pure policy for `BNT-063`: decides whether a `GRAPHICS` RT tile map/unmap
/// (`rt_unmaps` or non-async `rt_tiles_send_ops`) must flush `sends_signal` onto
/// `fences[GRAPHICS]` before launching `rt::buildq`, even when
/// `sparse::has_pending()` is already `false`.
#[inline]
pub(crate) const fn should_flush_rt_graphics_tiles(
    launches: bool,
    rt_graphics_tiles_made: bool,
    _sparse_has_pending: bool,
) -> bool {
    launches && rt_graphics_tiles_made
}

/// Pure policy for `BNT-063`: whether `sparse::send` RT unmaps must bump
/// cross-queue `tiles_fence` on `GRAPHICS` whenever `buildq` is active, even if
/// async `rt_tiles_copy_queue` is disabled.
#[inline]
pub(crate) const fn should_signal_tiles_fence_for_rt_unmap(
    rt_unmaps: bool,
    buildq_mode: u8,
) -> bool {
    rt_unmaps && buildq_mode != OFF
}

/// Pure policy for `BNT-063`: ensures `buildq::launch_ready` always receives a
/// `fences[GRAPHICS]` wait target at least as new as `gfx_signalled` when a
/// `GRAPHICS` RT tile map/unmap flushed before launch (even if `prior_mark` was
/// `None` or `0`).
#[inline]
pub(crate) const fn resolve_rt_graphics_tiles_wait(
    launch_queue: usize,
    prior_mark: Option<u64>,
    other_rt_fence: u64,
    rt_graphics_tiles_bumped: bool,
    gfx_signalled: u64,
) -> (Option<u64>, u64) {
    if !rt_graphics_tiles_bumped || gfx_signalled == 0 {
        return (prior_mark, other_rt_fence);
    }
    if launch_queue == crate::queues::GRAPHICS {
        let m = match prior_mark {
            Some(prev) if prev > gfx_signalled => prev,
            _ => gfx_signalled,
        };
        (Some(m), other_rt_fence)
    } else {
        let o = if other_rt_fence > gfx_signalled {
            other_rt_fence
        } else {
            gfx_signalled
        };
        (prior_mark, o)
    }
}

#[cfg(test)]
mod rt_gfx_tiles_tests {
    use super::{
        COMPUTE, OFF, compute_launch_wait_vals, resolve_rt_graphics_tiles_wait,
        should_flush_rt_graphics_tiles, should_signal_tiles_fence_for_rt_unmap,
    };

    #[test]
    fn graphics_rt_tiles_flush_and_buildq_wait_even_when_sparse_not_pending() {
        let g = crate::queues::GRAPHICS;
        let c = crate::queues::COMPUTE;

        assert!(!should_flush_rt_graphics_tiles(false, true, false));
        assert!(!should_flush_rt_graphics_tiles(true, false, false));
        assert!(!should_flush_rt_graphics_tiles(true, false, true));
        // Non-async `tiles_send` / `rt_unmaps` with `sparse::has_pending() == false`
        // MUST still flush `fences[GRAPHICS]` and produce a mandatory `buildq` wait.
        assert!(should_flush_rt_graphics_tiles(true, true, false));
        assert!(should_flush_rt_graphics_tiles(true, true, true));

        assert!(!should_signal_tiles_fence_for_rt_unmap(false, COMPUTE));
        assert!(!should_signal_tiles_fence_for_rt_unmap(true, OFF));
        assert!(should_signal_tiles_fence_for_rt_unmap(true, COMPUTE));

        let (m_none, o_none) = resolve_rt_graphics_tiles_wait(g, None, 7, true, 42);
        assert_eq!((m_none, o_none), (Some(42), 7));
        assert_eq!(compute_launch_wait_vals(g, m_none, o_none), [42, 7]);

        assert_eq!(resolve_rt_graphics_tiles_wait(g, Some(40), 7, true, 42), (Some(42), 7));
        assert_eq!(resolve_rt_graphics_tiles_wait(g, Some(50), 7, true, 42), (Some(50), 7));
        assert_eq!(resolve_rt_graphics_tiles_wait(g, Some(40), 7, false, 42), (Some(40), 7));

        let (m_cmp, o_cmp) = resolve_rt_graphics_tiles_wait(c, Some(9), 40, true, 42);
        assert_eq!((m_cmp, o_cmp), (Some(9), 42));
        assert_eq!(compute_launch_wait_vals(c, m_cmp, o_cmp), [42, 9]);
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_ready(
    q: &Queue,
    p: &Pending,
    fences: &[ID3D12Fence; 2],
    wait_vals: [u64; 2],
    wait_meta: LaunchWaitMeta,
    rt_tiles: Option<(&ID3D12Fence, u64)>,
    was_deferred: bool,
) {
    let list_opt = p.list.lock().unwrap_or_else(|e| e.into_inner()).take();
    // Always detach `Pending`'s super-batch slab reference once `p.list` is taken:
    // the command list already holds its own `Arc<RecycledUav>` until GPU retirement,
    // so keeping a second `Arc` inside `Pending` would pin `CardTransient` VRAM for
    // the entire lifetime of any `PostBuild`/`Boundary` holding `Arc<Pending>`.
    let dropped_slab = p.super_batch.lock().unwrap_or_else(|e| e.into_inner()).release_slab();
    drop(dropped_slab);
    let snap_slabs = p.snapshot_ring.lock().unwrap_or_else(|e| e.into_inner()).release();
    let Some(list) = list_opt else {
        drop(snap_slabs);
        p.launched.store(true, Ordering::Release);
        if was_deferred {
            DEFERRED.finish_one();
        }
        PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
        return;
    };
    if !snap_slabs.is_empty() {
        list.hold(Box::new(snap_slabs));
    }
    list.close();
    let mut value = q.value.lock().unwrap_or_else(|e| e.into_inner());
    // Reverse order of `note_gfx_rt_write_fence` so observing `submitted_gen`
    // guarantees observing its matching `submitted_fence`.
    let gfx_rt_submitted_gen = GFX_RT_WRITE_SUBMITTED_GEN.load(Ordering::Acquire);
    let gfx_rt_submitted_fence = GFX_RT_WRITE_SUBMITTED_FENCE.load(Ordering::Acquire);
    let gfx_rt_gen = GFX_RT_WRITE_GEN.load(Ordering::Acquire);
    let gfx_rt_pending = gfx_rt_gen > q.waited_gfx_rt_write_gen.load(Ordering::Acquire);
    let gfx_rt_wait_needed = gfx_rt_submitted_fence > 0
        && (gfx_rt_pending
            || gfx_rt_submitted_fence > q.waited_src[crate::queues::GRAPHICS].load(Ordering::Acquire));
    let mut gfx_wait_target = 0u64;
    // SAFETY: closed compute list; `wait_vals` and `rt_tiles` were signalled ahead of this call.
    let mut sending = crate::cardzones::Sending::default();
    let sent = (|| -> windows::core::Result<()> {
        unsafe {
            for src in 0..2 {
                let raw_target = wait_vals[src];
                if raw_target == 0 && !(src == crate::queues::GRAPHICS && gfx_rt_wait_needed) {
                    continue;
                }
                if q.shared_host_compute && src == crate::queues::COMPUTE {
                    WAITS_ELIDED.fetch_add(1, Ordering::Relaxed);
                    q.waited_src[src].fetch_max(raw_target, Ordering::AcqRel);
                    continue;
                }
                let resolved = resolve_src_wait_with_gfx_rt(
                    src,
                    raw_target,
                    wait_meta,
                    gfx_rt_pending,
                    gfx_rt_submitted_fence,
                );
                if resolved.downgraded_to_write {
                    WAITS_DOWNGRADED_TO_WRITE.fetch_add(1, Ordering::Relaxed);
                }
                if resolved.kept_conservative {
                    WAITS_KEPT_CONSERVATIVE.fetch_add(1, Ordering::Relaxed);
                }
                let target = resolved.target;
                if src == crate::queues::GRAPHICS {
                    gfx_wait_target = target;
                }
                if target > 0 && target > q.waited_src[src].load(Ordering::Acquire) {
                    crate::host::queue_wait(&q.queue, &fences[src], target)?;
                    q.waited_src[src].fetch_max(target, Ordering::AcqRel);
                    match resolved.source {
                        WaitSource::GfxStep => WAIT_FROM_GFX_STEP.fetch_add(1, Ordering::Relaxed),
                        WaitSource::RtRead => WAIT_FROM_RT_READ.fetch_add(1, Ordering::Relaxed),
                        WaitSource::RtWrite => WAIT_FROM_RT_WRITE.fetch_add(1, Ordering::Relaxed),
                        WaitSource::CopiesUpload => WAIT_FROM_COPIES_UPLOAD.fetch_add(1, Ordering::Relaxed),
                    };
                    crate::cardzones::behind(crate::queues::COMPUTE, crate::cardzones::WAIT_OTHER);
                } else {
                    WAITS_ELIDED.fetch_add(1, Ordering::Relaxed);
                }
            }
            if should_advance_gfx_rt_write_gen(
                gfx_rt_pending,
                gfx_wait_target,
                gfx_rt_gen,
                gfx_rt_submitted_gen,
                gfx_rt_submitted_fence,
            ) {
                q.waited_gfx_rt_write_gen.fetch_max(gfx_rt_gen, Ordering::AcqRel);
            } else if gfx_rt_pending {
                static WARNED: AtomicU64 = AtomicU64::new(0);
                if WARNED.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::warn!(
                        gfx_rt_gen,
                        gfx_rt_submitted_gen,
                        gfx_rt_submitted_fence,
                        gfx_wait_target,
                        launch_queue = wait_meta.launch_queue,
                        "LARP_RT_BUILD_QUEUE=compute: pending GRAPHICS RT structure write not yet covered by submitted fences[GRAPHICS] wait target (BNT-072, first 8)"
                    );
                }
            }
            if let Some((tf, tv)) = rt_tiles {
                if let Some(target) = rt_tiles_wait_target(Some(tv), q.waited_rt_tiles.load(Ordering::Acquire)) {
                    crate::host::queue_wait(&q.queue, tf, target)?;
                    q.waited_rt_tiles.fetch_max(target, Ordering::AcqRel);
                    WAIT_FROM_COPIES_UPLOAD.fetch_add(1, Ordering::Relaxed);
                    crate::cardzones::behind(crate::queues::COMPUTE, crate::cardzones::WAIT_COPY);
                } else if tv > 0 {
                    WAITS_ELIDED.fetch_add(1, Ordering::Relaxed);
                }
            }
            sending = crate::cardzones::sending_now(crate::queues::COMPUTE);
            crate::host::queue_execute(&q.queue, &[Some(list.list.clone().into())]);
            crate::host::queue_signal(&q.queue, &q.fence, *value + 1)
        }
    })();
    if let Err(e) = sent {
        drop(value);
        crate::host::fail(format_args!("LARP_RT_BUILD_QUEUE=compute: launch failed ({e})"));
    }
    *value += 1;
    let sig = *value;
    // Stamp shared batch `ready_fence` and dual-lane BLAS/positions watermarks BEFORE
    // publishing `q.signaled` so readers observe a consistent snapshot.
    p.ready_fence.store(sig, Ordering::Release);
    if p.writes_frame_blas.load(Ordering::Acquire) {
        q.frame_blas_fence.fetch_max(sig, Ordering::AcqRel);
    }
    if p.writes_stream_blas.load(Ordering::Acquire) {
        q.stream_blas_fence.fetch_max(sig, Ordering::AcqRel);
    }
    if p.writes_positions.load(Ordering::Acquire) {
        q.last_positions_fence.fetch_max(sig, Ordering::AcqRel);
    }
    // Publish fence value BEFORE `signaled` and before decrementing `PENDING_UNLAUNCHED`.
    p.fence.store(sig, Ordering::Release);
    q.signaled.store(sig, Ordering::Release);
    drop(value);
    p.launched.store(true, Ordering::Release);
    p.post_launched.store(true, Ordering::Release);
    if was_deferred {
        DEFERRED.finish_one();
    }
    PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
    {
        let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = running.is_empty();
        running.push_back((sig, sending, IdleList(list)));
        if was_empty {
            RUNNING_FRONT.store(sig, Ordering::Release);
        }
    }
    maybe_log_wait_stats();
}

/// Retires any completed async-compute RT lists (running their deferred post-build
/// CPU writes and recycling their command lists). Safe to call from `larp-land`.
pub(crate) fn retire_completed() {
    if RUNNING_FRONT.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(q) = QUEUE.get().and_then(|q| q.as_ref()) {
        retire(q);
    }
}

fn retire(q: &Queue) {
    let front = RUNNING_FRONT.load(Ordering::Acquire);
    if front == 0 {
        return;
    }
    let done = q.poll_completed();
    if done < front {
        return;
    }
    let ran: Vec<(u64, crate::cardzones::Sending, IdleList)> = {
        let mut running = RUNNING.lock().unwrap_or_else(|e| e.into_inner());
        let n = running.iter().take_while(|r| r.0 <= done).count();
        if n > 0 {
            let next_front = running.get(n).map_or(0, |r| r.0);
            RUNNING_FRONT.store(next_front, Ordering::Release);
        }
        running.drain(..n).collect()
    };
    if ran.is_empty() {
        return;
    }
    let mut reap = crate::host::DeferredReap::default();
    let mut recycled = Vec::with_capacity(ran.len());
    for (_, sending, IdleList(mut list)) in ran {
        crate::cardzones::landed(crate::queues::COMPUTE, &list, sending);
        list.run_writes();
        list.release_owned(&mut reap);
        recycled.push(IdleList(list));
    }
    {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        for item in recycled {
            if idle.len() < IDLE_MOST {
                idle.push(item);
            }
        }
    }
    reap.flush();
}

/// Fallback if a synchronous submission ever carries RT build boundaries.
pub(crate) fn sync_sent(
    fence: &ID3D12Fence,
    value: u64,
    boundaries: &[(usize, Boundary)],
    rt_tiles: Option<(&ID3D12Fence, u64)>,
) {
    let Some(q) = queue() else { return };
    ensure_deferred_visible(q);
    let fences = [fence.clone(), fence.clone()];
    let sync_meta = LaunchWaitMeta {
        launch_queue: crate::queues::GRAPHICS,
        ..Default::default()
    };
    for (_, b) in boundaries {
        for p in &b.launches {
            launch(q, p, &fences, [value, 0], sync_meta, rt_tiles);
        }
        if b.wait {
            guard(TRACE_EARLY);
        }
    }
    retire(q);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targeted_fences_env_parsing() {
        assert!(parse_targeted_fences(None));
        assert!(parse_targeted_fences(Some("")));
        assert!(parse_targeted_fences(Some("1")));
        assert!(parse_targeted_fences(Some("on")));
        assert!(parse_targeted_fences(Some("true")));
        assert!(!parse_targeted_fences(Some("0")));
        assert!(!parse_targeted_fences(Some("off")));
        assert!(!parse_targeted_fences(Some("FALSE")));
        assert!(!parse_targeted_fences(Some(" no ")));
    }

    #[test]
    fn launch_wait_vals_target_launching_queue_and_other_rt_touch_only() {
        // Launching on GRAPHICS with mark=42 and opposite queue other_rt_touch=0
        // must NOT wait on unrelated COMPUTE work.
        assert_eq!(
            compute_launch_wait_vals(crate::queues::GRAPHICS, Some(42), 0),
            [42, 0]
        );
        // Launching on GRAPHICS with opposite queue RT touch at 17 waits on [42, 17].
        assert_eq!(
            compute_launch_wait_vals(crate::queues::GRAPHICS, Some(42), 17),
            [42, 17]
        );
        // Launching on COMPUTE with mark=9 and opposite GRAPHICS RT touch=105.
        assert_eq!(
            compute_launch_wait_vals(crate::queues::COMPUTE, Some(9), 105),
            [105, 9]
        );
        // No mark on launching queue still honors opposite RT touch.
        assert_eq!(
            compute_launch_wait_vals(crate::queues::COMPUTE, None, 33),
            [33, 0]
        );
    }

    #[test]
    fn rt_tiles_wait_watermark_gating() {
        assert_eq!(rt_tiles_wait_target(None, 0), None);
        assert_eq!(rt_tiles_wait_target(Some(0), 0), None);
        assert_eq!(rt_tiles_wait_target(Some(5), 5), None);
        assert_eq!(rt_tiles_wait_target(Some(4), 5), None);
        assert_eq!(rt_tiles_wait_target(Some(6), 5), Some(6));
    }

    #[test]
    fn wait_target_preserves_invariants_and_narrows_per_as() {
        let lookup = |addr: u64| match addr {
            0x1000 => Some(10),
            0x2000 => Some(14),
            0x3000 => Some(0), // built inline
            0x4000 => Some(READY_PENDING),
            _ => None,
        };

        // Nothing signaled yet -> 0.
        assert_eq!(compute_wait_target(true, 0, 0, false, &[0x1000], lookup), 0);

        // LARP_RT_TARGETED_FENCES=0 -> always conservative full_value.
        assert_eq!(compute_wait_target(false, 20, 8, false, &[0x1000], lookup), 20);

        // Invariant #4: wait_all (reader, heap RTAS, positions, counts) -> full_value.
        assert_eq!(compute_wait_target(true, 20, 8, true, &[0x1000], lookup), 20);

        // Invariant #3: empty known_tlas (parallel recording unknown TLAS) -> full_value.
        assert_eq!(compute_wait_target(true, 20, 8, false, &[], lookup), 20);

        // Unknown TLAS or unlaunched READY_PENDING -> conservative full_value.
        assert_eq!(compute_wait_target(true, 20, 8, false, &[0x9999], lookup), 20);
        assert_eq!(compute_wait_target(true, 20, 8, false, &[0x1000, 0x4000], lookup), 20);

        // Known TLAS at ready_fence=10 with last_blas_fence=8 and unrelated TLAS at 20 -> 10.
        assert_eq!(compute_wait_target(true, 20, 8, false, &[0x1000], lookup), 10);

        // BLAS-under-TLAS immunity: last_blas_fence=12 > tlas.ready_fence=10 -> 12!
        assert_eq!(compute_wait_target(true, 20, 12, false, &[0x1000], lookup), 12);

        // Multiple known TLASes take max across all + last_blas_fence.
        assert_eq!(compute_wait_target(true, 20, 12, false, &[0x1000, 0x2000], lookup), 14);

        // Inline TLAS (ready_fence=0): skips wait when last_blas_fence=0, waits on BLAS when >0.
        assert_eq!(compute_wait_target(true, 20, 0, false, &[0x3000], lookup), 0);
        assert_eq!(compute_wait_target(true, 20, 7, false, &[0x3000], lookup), 7);
    }

    #[test]
    fn boundary_note_known_tlas_and_wait_all_transitions() {
        let mut b = Boundary::default();
        b.wait = true;
        b.note_known_tlas(0x1000);
        b.note_known_tlas(0x1000);
        b.note_known_tlas(0x2000);
        assert_eq!(b.known_tlas, vec![0x1000, 0x2000]);
        assert!(!b.wait_all);

        // Once wait_all is set, known_tlas is cleared and further notes are ignored.
        b.note_wait_all();
        assert!(b.wait_all);
        assert!(b.known_tlas.is_empty());
        b.note_known_tlas(0x3000);
        assert!(b.known_tlas.is_empty());

        b.clear();
        assert!(b.is_empty());
        assert!(!b.wait_all);
        assert!(b.known_tlas.is_empty());
    }

    #[test]
    fn dual_lane_blas_fences_keep_stream_rehydrates_off_frame_tlas_wait() {
        // Timeline:
        //   sig 10: dynamic per-frame BLASes (`frame_blas_fence = 10`)
        //   sig 11: Frame N TLAS (`tlas_n.ready_fence = 11`)
        //   sig 18: fresh background streaming world BLAS rehydrates/compactions
        //           (`stream_blas_fence = 18`, `full_value = 18`, `frame_blas_fence` stays 10!)
        //   sig 20: Frame N+1 TLAS (`tlas_next.ready_fence = 20`)
        let lookup = |addr: u64| match addr {
            0x1000 => Some(11),
            0x2000 => Some(20),
            _ => None,
        };
        let full_value = 20;
        let frame_blas_fence = 10;

        // Targeted Frame N trace does NOT stall on sig 18 streaming BLASes or sig 20 next TLAS!
        assert_eq!(compute_wait_target(true, full_value, frame_blas_fence, false, &[0x1000], lookup), 11);

        // Targeted Frame N+1 trace waits on 20 (transitively covering streaming BLASes at sig 18).
        assert_eq!(compute_wait_target(true, full_value, frame_blas_fence, false, &[0x2000], lookup), 20);

        // Conservative `wait_all` (e.g. `reader()` / heap RTAS / positions) covers full_value (both lanes).
        assert_eq!(compute_wait_target(true, full_value, frame_blas_fence, true, &[0x1000], lookup), 20);

        // If a dynamic per-frame BLAS updates in-place at sig 19 (`frame_blas_fence = 19`),
        // even Frame N's TLAS trace waits for 19 (preserving `id=1047` BLAS-under-TLAS immunity).
        assert_eq!(compute_wait_target(true, full_value, 19, false, &[0x1000], lookup), 19);
    }

    #[test]
    fn can_defer_launch_respects_wait_shared_compute_and_debug() {
        assert!(can_defer_launch(false, false, false, false));
        assert!(!can_defer_launch(true, false, false, false));
        assert!(!can_defer_launch(false, true, false, false));
        assert!(!can_defer_launch(false, false, true, false));
        assert!(!can_defer_launch(false, false, false, true));
    }

    #[test]
    fn deferred_queue_preserves_fifo_and_dekker_handoff_under_concurrency() {
        use std::sync::Condvar;

        // 1. Sequential FIFO: ready item (seq 0) pushed behind unready item (seq 2) stays behind it.
        let dq: DeferredQueue<(u64, u32)> = DeferredQueue::new();
        let done = AtomicU64::new(1);
        let launched = Mutex::new(Vec::new());
        let is_done = |s: u64| s == 0 || done.load(Ordering::SeqCst) >= s;
        let run = |item: (u64, u32)| {
            launched.lock().unwrap().push(item.1);
            dq.finish_one();
        };
        assert_eq!(dq.push_and_peek_front_seq((2, 10), |i| i.0), 2);
        assert_eq!(dq.push_and_peek_front_seq((0, 20), |i| i.0), 2);
        dq.drain_ready(|i| i.0, is_done, run);
        assert!(launched.lock().unwrap().is_empty());
        assert!(!dq.is_empty());
        done.store(2, Ordering::SeqCst);
        dq.drain_ready(|i| i.0, is_done, run);
        assert_eq!(*launched.lock().unwrap(), vec![10, 20]);
        assert!(dq.is_empty());

        // 2. Concurrent Dekker handoff + periodic flush_blocking across producer and worker threads.
        let dq = Arc::new(DeferredQueue::<(u64, u64)>::new());
        let done = Arc::new((AtomicU64::new(0), Mutex::new(()), Condvar::new()));
        let launched = Arc::new(Mutex::new(Vec::new()));
        const N: u64 = 2000;

        let dq_w = Arc::clone(&dq);
        let done_w = Arc::clone(&done);
        let launched_w = Arc::clone(&launched);
        let worker = std::thread::spawn(move || {
            for seq in 1..=N {
                if seq % 37 == 0 {
                    std::thread::yield_now();
                }
                {
                    let _g = done_w.1.lock().unwrap();
                    done_w.0.store(seq, Ordering::SeqCst);
                    done_w.2.notify_all();
                }
                if !dq_w.is_empty_seqcst() {
                    dq_w.drain_ready(
                        |i| i.0,
                        |s| s == 0 || done_w.0.load(Ordering::SeqCst) >= s,
                        |item| {
                            launched_w.lock().unwrap().push(item.1);
                            dq_w.finish_one();
                        },
                    );
                }
            }
        });

        for seq in 1..=N {
            if seq % 29 == 0 {
                std::thread::yield_now();
            }
            let front = dq.push_and_peek_front_seq((seq, seq), |i| i.0);
            if front == 0 || done.0.load(Ordering::SeqCst) >= front {
                dq.drain_ready(
                    |i| i.0,
                    |s| s == 0 || done.0.load(Ordering::SeqCst) >= s,
                    |item| {
                        launched.lock().unwrap().push(item.1);
                        dq.finish_one();
                    },
                );
            }
            if seq % 113 == 0 {
                dq.flush_blocking(
                    |i| i.0,
                    |s| s == 0 || done.0.load(Ordering::SeqCst) >= s,
                    |target| {
                        let mut g = done.1.lock().unwrap();
                        while done.0.load(Ordering::Acquire) < target {
                            g = done.2.wait(g).unwrap();
                        }
                    },
                    |item| {
                        launched.lock().unwrap().push(item.1);
                        dq.finish_one();
                    },
                );
            }
        }
        worker.join().unwrap();
        assert!(dq.is_empty(), "Dekker handoff must never strand a deferred launch");
        let got = launched.lock().unwrap();
        assert_eq!(got.len(), N as usize);
        assert!(got.iter().copied().eq(1..=N), "FIFO order must be preserved");
    }

    #[test]
    fn super_batch_env_parsing_defaults_on_with_kill_switch() {
        assert!(parse_super_batch(None));
        assert!(parse_super_batch(Some("")));
        assert!(parse_super_batch(Some("1")));
        assert!(parse_super_batch(Some("on")));
        assert!(!parse_super_batch(Some("0")));
        assert!(!parse_super_batch(Some("off")));
        assert!(!parse_super_batch(Some("FALSE")));
        assert!(!parse_super_batch(Some(" no ")));
    }

    #[test]
    fn super_batch_absorbs_disjoint_blas_and_flushes_on_dest_alias_or_scratch_wrap() {
        let mut cursor = super::super::scratch::DisjointScratchCursor::new(0x1000_0000, 20 * 4096, 1);
        let mut acc = SuperBatchAccumulator::new(64, 20 * 4096);
        let mut trailing_barriers = 0usize;

        // (a) 20 consecutive independent BLAS builds with disjoint dest + disjoint scratch:
        // zero intermediate barriers, ONE trailing barrier after the whole wave!
        for i in 0..20u64 {
            let s = cursor.alloc(4096).expect("fits");
            let dest = (0x2000_0000 + i * 0x1_0000, 0x2000_0000 + i * 0x1_0000 + 0x8000);
            let step = acc.record_build(dest, s.range(), s.epoch, s.wrapped);
            if i == 0 {
                assert_eq!(step, BatchStep::First);
            } else {
                assert_eq!(step, BatchStep::Absorb, "build {i} must absorb intermediate barrier");
            }
        }
        assert_eq!(acc.clear_after_flush(), 20);
        trailing_barriers += 1;
        assert_eq!(trailing_barriers, 1);

        // (b) Overlapping destination BLAS forces a split barrier even with disjoint scratch.
        let mut cursor_b = super::super::scratch::DisjointScratchCursor::new(0x3000_0000, 16 * 4096, 2);
        let s0 = cursor_b.alloc(4096).unwrap();
        let s1 = cursor_b.alloc(4096).unwrap();
        assert_eq!(
            acc.record_build((0x4000_0000, 0x4000_2000), s0.range(), s0.epoch, s0.wrapped),
            BatchStep::First
        );
        assert_eq!(
            acc.record_build((0x4000_1000, 0x4000_3000), s1.range(), s1.epoch, s1.wrapped),
            BatchStep::FlushDestAlias
        );

        // (c) Scratch pool wrap/overflow forces a flush barrier before reusing offset 0.
        let mut cursor_c = super::super::scratch::DisjointScratchCursor::new(0x5000_0000, 2 * 4096, 3);
        let w0 = cursor_c.alloc(4096).unwrap();
        let w1 = cursor_c.alloc(4096).unwrap();
        let w2 = cursor_c.alloc(4096).unwrap(); // wraps to offset 0, epoch 4, wrapped=true
        assert!(w2.wrapped);
        let mut acc_c = SuperBatchAccumulator::new(64, 2 * 4096);
        assert_eq!(
            acc_c.record_build((0x6000_0000, 0x6000_1000), w0.range(), w0.epoch, w0.wrapped),
            BatchStep::First
        );
        assert_eq!(
            acc_c.record_build((0x6000_2000, 0x6000_3000), w1.range(), w1.epoch, w1.wrapped),
            BatchStep::Absorb
        );
        assert_eq!(
            acc_c.record_build((0x6000_4000, 0x6000_5000), w2.range(), w2.epoch, w2.wrapped),
            BatchStep::FlushScratchOverflow
        );

        // Batch cap forces bounded wave flush.
        let mut acc_cap = SuperBatchAccumulator::new(2, 16 * 4096);
        let mut cur_cap = super::super::scratch::DisjointScratchCursor::new(0x7000_0000, 16 * 4096, 5);
        let c0 = cur_cap.alloc(4096).unwrap();
        let c1 = cur_cap.alloc(4096).unwrap();
        let c2 = cur_cap.alloc(4096).unwrap();
        assert_eq!(acc_cap.record_build((0x8000_0000, 0x8000_1000), c0.range(), c0.epoch, false), BatchStep::First);
        assert_eq!(acc_cap.record_build((0x8000_2000, 0x8000_3000), c1.range(), c1.epoch, false), BatchStep::Absorb);
        assert_eq!(acc_cap.record_build((0x8000_4000, 0x8000_5000), c2.range(), c2.epoch, false), BatchStep::FlushBatchCap);

        // Degenerate/zero-length range fails closed with FlushScratchOverflow.
        assert_eq!(
            acc_cap.record_build((0x8000_6000, 0x8000_6000), (0x7000_3000, 0x7000_4000), 5, false),
            BatchStep::FlushScratchOverflow
        );

        // `release_slab()` detaches slab + resets wave state cleanly on launch.
        assert!(acc_cap.release_slab().is_none());
        assert_eq!(acc_cap.builds, 0);
        assert!(acc_cap.dest_ranges.is_empty());
        assert!(acc_cap.scratch_ranges.is_empty());
        assert_eq!(super::super::scratch::DEFAULT_SUPER_BATCH_SLAB_BYTES, 1 << 20);
    }

    #[test]
    fn resolve_src_wait_attributes_wait_sources_conservatively() {
        let g = crate::queues::GRAPHICS;
        let c = crate::queues::COMPUTE;
        let base_meta = LaunchWaitMeta {
            launch_queue: g,
            sparse_bumped: false,
            other_non_targeted: false,
            other_rt_read: 50,
            other_rt_write: 30,
        };
        assert_eq!(
            resolve_src_wait(g, 99, base_meta),
            ResolvedSrcWait {
                target: 99,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
            }
        );
        // `sparse::send` bump attributes CopiesUpload and keeps raw_target.
        let sparse_meta = LaunchWaitMeta { sparse_bumped: true, ..base_meta };
        assert_eq!(
            resolve_src_wait(g, 100, sparse_meta),
            ResolvedSrcWait {
                target: 100,
                source: WaitSource::CopiesUpload,
                downgraded_to_write: false,
                kept_conservative: false,
            }
        );
        // Opposite-queue waits stay conservative with RtRead/RtWrite attribution.
        let cmp_meta = LaunchWaitMeta {
            launch_queue: c,
            sparse_bumped: false,
            other_non_targeted: false,
            other_rt_read: 50,
            other_rt_write: 30,
        };
        assert_eq!(
            resolve_src_wait(g, 50, cmp_meta),
            ResolvedSrcWait {
                target: 50,
                source: WaitSource::RtRead,
                downgraded_to_write: false,
                kept_conservative: false,
            }
        );
        let write_dom = LaunchWaitMeta { other_rt_read: 40, other_rt_write: 50, ..cmp_meta };
        assert_eq!(
            resolve_src_wait(g, 50, write_dom),
            ResolvedSrcWait {
                target: 50,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: false,
            }
        );
        let non_targeted = LaunchWaitMeta { other_non_targeted: true, ..cmp_meta };
        assert_eq!(
            resolve_src_wait(g, 77, non_targeted),
            ResolvedSrcWait {
                target: 77,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: false,
            }
        );
    }

    #[test]
    fn classify_rt_work_splits_read_only_vs_write_and_fails_closed_on_orphan_boundary() {
        assert_eq!(classify_rt_work(false, false, false, &[]), (false, false));
        assert_eq!(classify_rt_work(false, true, false, &[]), (false, true));
        assert_eq!(classify_rt_work(true, false, false, &[]), (true, false));
        // Orphan `has_rt_boundary` with empty `rt_at` fails closed as write.
        assert_eq!(classify_rt_work(false, false, true, &[]), (true, false));

        // Pure wait boundary -> read-only.
        let wait_b = Boundary { wait: true, ..Boundary::default() };
        assert_eq!(classify_rt_work(false, false, true, &[(0, wait_b)]), (false, true));

        // Boundary carrying a launch -> write (even if `rt_write` flag wasn't set).
        let launch_b = Boundary {
            launches: vec![Pending::test_pending()],
            wait: false,
            ..Boundary::default()
        };
        assert_eq!(classify_rt_work(false, true, true, &[(0, launch_b)]), (true, true));
    }

    #[test]
    fn buildq_mode_policy_matrix() {
        assert_eq!(buildq_mode_for("", true, false), (COMPUTE, false));
        assert_eq!(buildq_mode_for("", true, true), (OFF, false));
        assert_eq!(buildq_mode_for("", false, false), (OFF, false));
        assert_eq!(buildq_mode_for("compute", true, true), (COMPUTE, false));
        assert_eq!(buildq_mode_for("1", true, true), (COMPUTE, false));
        assert_eq!(buildq_mode_for("0", true, false), (OFF, false));
        assert_eq!(buildq_mode_for("compute", false, false), (OFF, true));
        assert_eq!(buildq_mode_for("bogus", true, false), (OFF, false));
    }

    #[test]
    fn gfx_rt_write_tracking_attributes_wait_and_guards_zero_target() {
        let g = crate::queues::GRAPHICS;
        let c = crate::queues::COMPUTE;
        let gfx_meta = LaunchWaitMeta {
            launch_queue: g,
            sparse_bumped: false,
            other_non_targeted: false,
            other_rt_read: 0,
            other_rt_write: 0,
        };
        // Without a pending GRAPHICS RT write or newer submitted RT-write fence,
        // `GRAPHICS` launch attributes `GfxStep`.
        assert_eq!(
            resolve_src_wait_with_gfx_rt(g, 12, gfx_meta, false, 0).source,
            WaitSource::GfxStep
        );
        // With a pending GRAPHICS RT write matching `raw_target`, attributes `RtWrite`.
        assert_eq!(
            resolve_src_wait_with_gfx_rt(g, 12, gfx_meta, true, 12),
            ResolvedSrcWait {
                target: 12,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: false,
            }
        );
        // Stale or missing `raw_target < submitted_fence` raises `target` to cover `submitted_fence`.
        assert_eq!(
            resolve_src_wait_with_gfx_rt(g, 10, gfx_meta, true, 15),
            ResolvedSrcWait {
                target: 15,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: true,
            }
        );
        assert_eq!(
            resolve_src_wait_with_gfx_rt(g, 0, gfx_meta, true, 15),
            ResolvedSrcWait {
                target: 15,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: true,
            }
        );
        assert_eq!(
            resolve_src_wait_with_gfx_rt(g, 10, gfx_meta, false, 15),
            ResolvedSrcWait {
                target: 15,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: true,
            }
        );
        // `COMPUTE` source wait is never misattributed or raised by a `GRAPHICS` RT write.
        assert_eq!(
            resolve_src_wait_with_gfx_rt(c, 5, LaunchWaitMeta { launch_queue: c, ..gfx_meta }, true, 15),
            ResolvedSrcWait {
                target: 5,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
            }
        );
        // Fail closed when pending sees zero target, zero submitted fence, stale target,
        // or `recorded_gen > submitted_gen`.
        assert!(!should_advance_gfx_rt_write_gen(false, 12, 2, 2, 12));
        assert!(!should_advance_gfx_rt_write_gen(true, 0, 2, 2, 12));
        assert!(!should_advance_gfx_rt_write_gen(true, 12, 2, 2, 0));
        assert!(!should_advance_gfx_rt_write_gen(true, 11, 2, 2, 12));
        assert!(!should_advance_gfx_rt_write_gen(true, 12, 3, 2, 12));
        // Advance only when `recorded_gen == submitted_gen` and `gfx_wait_target >= submitted_fence`.
        assert!(should_advance_gfx_rt_write_gen(true, 12, 2, 2, 12));
        assert!(should_advance_gfx_rt_write_gen(true, 20, 2, 2, 12));

        let before = GFX_RT_WRITE_GEN.load(Ordering::Acquire);
        note_gfx_rt_write();
        let after = GFX_RT_WRITE_GEN.load(Ordering::Acquire);
        assert!(after > before);
        note_gfx_rt_write_fence(42);
        assert!(GFX_RT_WRITE_SUBMITTED_FENCE.load(Ordering::Acquire) >= 42);
        assert!(GFX_RT_WRITE_SUBMITTED_GEN.load(Ordering::Acquire) >= after);

        assert!(should_note_gfx_rt_write(false, false, true));
        assert!(!should_note_gfx_rt_write(true, false, true));
        assert!(!should_note_gfx_rt_write(false, true, true));
        assert!(!should_note_gfx_rt_write(false, false, false));
    }

    #[test]
    fn b13_pool_vertex_snapshot_gates_disable_native_rdna2_and_non_pool() {
        assert!(pool_vertex_snapshot_enabled_for(COMPUTE, false));
        assert!(!pool_vertex_snapshot_enabled_for(COMPUTE, true));
        assert!(!pool_vertex_snapshot_enabled_for(OFF, false));
        assert!(!pool_vertex_snapshot_enabled_for(OFF, true));

        assert!(needs_pool_vertex_snapshot_for(true, 1024, COMPUTE, false));
        assert!(!needs_pool_vertex_snapshot_for(true, 0, COMPUTE, false));
        assert!(!needs_pool_vertex_snapshot_for(false, 1024, COMPUTE, false));
        assert!(!needs_pool_vertex_snapshot_for(true, 1024, COMPUTE, true));
        assert!(!needs_pool_vertex_snapshot_for(true, 1024, OFF, false));
    }

    #[test]
    fn b13_snapshot_ledger_aligns_dedups_and_retires_without_wrapping() {
        let mut ledger = SnapshotLedger::new(1024);
        let mut retired = 0usize;
        let mut next_base = 0x1000_0000u64;
        let mut alloc = |req: u64| {
            let base = next_base;
            next_base += 0x0010_0000;
            Some((base, req))
        };

        // Fail closed on empty / zero VA / overflowing offset+len.
        assert!(ledger.plan_or_reuse(0, 0, 256, || retired += 1, &mut alloc).is_none());
        assert!(ledger.plan_or_reuse(0x2000, 0, 0, || retired += 1, &mut alloc).is_none());
        assert!(ledger.plan_or_reuse(0x2000, u64::MAX - 8, 16, || retired += 1, &mut alloc).is_none());
        assert_eq!(retired, 0);

        // First slice allocates slab 1 at offset 0 and rounds cursor up to 256 B.
        let s0 = match ledger.plan_or_reuse(0x2000, 16, 300, || retired += 1, &mut alloc).unwrap() {
            SnapshotPlan::Fresh { snap, new_slab } => {
                assert!(new_slab);
                snap
            }
            SnapshotPlan::Reused(_) => panic!("expected fresh snapshot"),
        };
        assert_eq!(s0.dst_offset, 0);
        assert_eq!(s0.dst_gpu_va, 0x1000_0000);
        assert_eq!(s0.len, 300);
        assert!(!s0.reused);

        // Exact (guest_va, offset, len) dedups cleanly without consuming extra scratch.
        let s0_dup = match ledger.plan_or_reuse(0x2000, 16, 300, || retired += 1, &mut alloc).unwrap() {
            SnapshotPlan::Reused(snap) => snap,
            SnapshotPlan::Fresh { .. } => panic!("expected reused snapshot"),
        };
        assert!(s0_dup.reused);
        assert_eq!(s0_dup.dst_offset, s0.dst_offset);
        assert_eq!(s0_dup.dst_gpu_va, s0.dst_gpu_va);

        // Different offset on same guest VA allocates a disjoint 256 B-aligned slice.
        let s1 = match ledger.plan_or_reuse(0x2000, 512, 400, || retired += 1, &mut alloc).unwrap() {
            SnapshotPlan::Fresh { snap, new_slab } => {
                assert!(!new_slab);
                snap
            }
            SnapshotPlan::Reused(_) => panic!("expected fresh snapshot"),
        };
        assert_eq!(s1.dst_offset, 512);
        assert_eq!(s1.dst_gpu_va, 0x1000_0200);
        assert_eq!(retired, 0);

        // Remaining space is 0 (slab 1 holds 1024 B: 0..512 + 512..1024). Next request
        // MUST retire slab 1 permanently and allocate slab 2 (never wrap to offset 0).
        let s2 = match ledger.plan_or_reuse(0x4000, 0, 256, || retired += 1, &mut alloc).unwrap() {
            SnapshotPlan::Fresh { snap, new_slab } => {
                assert!(new_slab);
                snap
            }
            SnapshotPlan::Reused(_) => panic!("expected fresh snapshot"),
        };
        assert_eq!(retired, 1);
        assert_eq!(s2.dst_offset, 0);
        assert_eq!(s2.dst_gpu_va, 0x1010_0000);

        // Oversized request retires slab 2; if slab allocation fails, it returns None
        // and leaves `active == None` so a later small request cannot reuse slab 2 offset 0.
        assert!(
            ledger
                .plan_or_reuse(0x5000, 0, 2048, || retired += 1, |_| None)
                .is_none()
        );
        assert_eq!(retired, 2);
        assert!(ledger.active.is_none());

        let s3 = match ledger.plan_or_reuse(0x6000, 0, 128, || retired += 1, &mut alloc).unwrap() {
            SnapshotPlan::Fresh { snap, new_slab } => {
                assert!(new_slab);
                snap
            }
            SnapshotPlan::Reused(_) => panic!("expected fresh snapshot"),
        };
        assert_eq!(retired, 2);
        assert_eq!(s3.dst_gpu_va, 0x1020_0000);

        // `clear()` drops active slab and dedup state for the next batch.
        ledger.clear();
        assert!(ledger.active.is_none());
        assert!(ledger.seen.is_empty());
    }
}
