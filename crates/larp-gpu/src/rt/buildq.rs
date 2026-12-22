//! `LARP_RT_BUILD_QUEUE` (default ON / `compute` when late submissions are active;
//! set `0`/`off` to force inline): runs movable bottom-level
//! ray-tracing acceleration structure builds/refits/rehydrates on a dedicated
//! `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue so they overlap with graphics work
//! between the build call and the first trace/TLAS/copy reader.
//!
//! When unset/0, every hook is a single cached check with zero overhead.

use std::cell::Cell;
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

#[cold]
#[inline(never)]
fn mode_init() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    let m = *MODE.get_or_init(|| {
        let text = std::env::var("LARP_RT_BUILD_QUEUE").unwrap_or_default();
        let trimmed = text.trim();
        let m = match trimmed.to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => OFF,
            "" | "compute" | "1" | "on" if crate::host::late() => COMPUTE,
            "" | "compute" | "1" | "on" => {
                if !trimmed.is_empty() {
                    tracing::warn!("LARP_RT_BUILD_QUEUE=compute requires late submissions (LARP_GPU_TIMING unset); disabled");
                }
                OFF
            }
            other => {
                tracing::warn!(value = other, "LARP_RT_BUILD_QUEUE: off or compute; anything else is off");
                OFF
            }
        };
        if m == COMPUTE {
            tracing::info!("LARP_RT_BUILD_QUEUE=compute: movable BLAS builds routed to a dedicated compute queue (default ON; 0/off disables)");
        }
        m
    });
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

/// Parses `LARP_RT_DECOUPLE_GFX_STEP` (default OFF; `1`/`on`/`true`/`yes` enables).
#[inline]
fn parse_decouple_gfx_step(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

/// `LARP_RT_DECOUPLE_GFX_STEP` (default OFF `=0`; opt-in `=1`): decouples
/// compute-queue RT builds launched from `Host::send_groups_rt` on `GRAPHICS`
/// from preceding `&lists[start..at]` (and clean prior `GRAPHICS` slices) when
/// those lists carry no RT write, buffer/UAV/copy/upload write, sparse bump, or
/// un-signalled pre-list wait (and no RT read for non-pure-stream builds).
#[inline]
pub(crate) fn decouple_gfx_step_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let raw = std::env::var("LARP_RT_DECOUPLE_GFX_STEP").ok();
        let on = parse_decouple_gfx_step(raw.as_deref());
        tracing::info!(
            enabled = on,
            "LARP_RT_DECOUPLE_GFX_STEP={} (decouple compute buildq waits from clean GRAPHICS slices)",
            if on { "1" } else { "0" }
        );
        on
    })
}

/// Stage 0 per-wait-source attribution and `LARP_RT_DECOUPLE_GFX_STEP` counters
/// (always active), logged every 30 s.
static WAIT_FROM_GFX_STEP: AtomicU64 = AtomicU64::new(0);
static WAIT_FROM_RT_READ: AtomicU64 = AtomicU64::new(0);
static WAIT_FROM_RT_WRITE: AtomicU64 = AtomicU64::new(0);
static WAIT_FROM_COPIES_UPLOAD: AtomicU64 = AtomicU64::new(0);
static WAITS_ELIDED: AtomicU64 = AtomicU64::new(0);
static WAITS_DOWNGRADED_TO_WRITE: AtomicU64 = AtomicU64::new(0);
static WAITS_KEPT_CONSERVATIVE: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_DECOUPLED: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_KEPT_CONSERVATIVE: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_REASON_SPARSE: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_REASON_RT_WRITE: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_REASON_BUF_WRITE: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_REASON_NON_STREAM: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_VA_DECOUPLED: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_VA_OVERLAP: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_VA_UNKNOWN: AtomicU64 = AtomicU64::new(0);
static GFX_STEP_VA_EXCLUDED_PREBATCH: AtomicU64 = AtomicU64::new(0);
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
        decouple_gfx_step = decouple_gfx_step_enabled(),
        wait_from_gfx_step = WAIT_FROM_GFX_STEP.load(Ordering::Relaxed),
        wait_from_rt_read = WAIT_FROM_RT_READ.load(Ordering::Relaxed),
        wait_from_rt_write = WAIT_FROM_RT_WRITE.load(Ordering::Relaxed),
        wait_from_copies_upload = WAIT_FROM_COPIES_UPLOAD.load(Ordering::Relaxed),
        waits_elided = WAITS_ELIDED.load(Ordering::Relaxed),
        waits_downgraded_to_write = WAITS_DOWNGRADED_TO_WRITE.load(Ordering::Relaxed),
        waits_kept_conservative = WAITS_KEPT_CONSERVATIVE.load(Ordering::Relaxed),
        gfx_step_decoupled = GFX_STEP_DECOUPLED.load(Ordering::Relaxed),
        gfx_step_kept_conservative = GFX_STEP_KEPT_CONSERVATIVE.load(Ordering::Relaxed),
        gfx_step_reason_sparse = GFX_STEP_REASON_SPARSE.load(Ordering::Relaxed),
        gfx_step_reason_rt_write = GFX_STEP_REASON_RT_WRITE.load(Ordering::Relaxed),
        gfx_step_reason_buf_write = GFX_STEP_REASON_BUF_WRITE.load(Ordering::Relaxed),
        gfx_step_reason_non_stream = GFX_STEP_REASON_NON_STREAM.load(Ordering::Relaxed),
        va_decoupled = GFX_STEP_VA_DECOUPLED.load(Ordering::Relaxed),
        va_overlap = GFX_STEP_VA_OVERLAP.load(Ordering::Relaxed),
        va_unknown = GFX_STEP_VA_UNKNOWN.load(Ordering::Relaxed),
        va_excluded_prebatch = GFX_STEP_VA_EXCLUDED_PREBATCH.load(Ordering::Relaxed),
        "rt::buildq wait-source attribution (Stage 0)"
    );
}

/// Sorted, coalesced half-open `[va_start, va_end)` GPU VA ranges written by a
/// `GRAPHICS` command-list slice (excluding disjoint `PreBatch` descriptor/texture
/// uploads), intersected against `Pending` BLAS input/scratch/dest VA ranges when
/// `LARP_RT_DECOUPLE_GFX_STEP=1`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SliceWriteRanges {
    ranges: Vec<(u64, u64)>,
    unknown: bool,
    excluded_prebatch: u64,
}

/// Outcome of intersecting a `GRAPHICS` slice's [`SliceWriteRanges`] against a
/// `Pending` compute build's input/scratch/dest VA ranges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VaOverlapResult {
    /// Proven disjoint: safe to decouple `GRAPHICS` wait back to `base_safe`.
    Disjoint,
    /// At least one written byte overlaps `Pending`'s input/scratch/dest VAs.
    Overlapping,
    /// Fail-closed: slice write VA unknown, `Pending` VA unknown, or `Pending` unpopulated.
    Conservative,
}

#[inline]
fn ranges_intersect_sorted(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (as_, ae) = a[i];
        let (bs, be) = b[j];
        if ae <= bs {
            i += 1;
        } else if be <= as_ {
            j += 1;
        } else {
            return true;
        }
    }
    false
}

impl SliceWriteRanges {
    #[inline]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[allow(dead_code)] // Consumed by coordinator `host.rs` `SliceWriteRanges` hook.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.ranges.clear();
        self.unknown = false;
        self.excluded_prebatch = 0;
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty() && !self.unknown
    }

    #[inline]
    pub(crate) fn is_unknown(&self) -> bool {
        self.unknown
    }

    #[inline]
    pub(crate) fn mark_unknown(&mut self) {
        self.unknown = true;
    }

    /// Adds a half-open `[va_start, va_end)` buffer/UAV/copy write range.
    /// Zero or inverted ranges fail closed via [`Self::mark_unknown`].
    #[inline]
    pub(crate) fn add_write(&mut self, va_start: u64, va_end: u64) {
        if va_start == 0 || va_end <= va_start {
            self.unknown = true;
            return;
        }
        sb_insert_sorted(&mut self.ranges, va_start, va_end);
    }

    /// Adds `[va_start, va_start + len)` failing closed on zero VA, zero len, or overflow.
    #[inline]
    pub(crate) fn add_write_len(&mut self, va_start: u64, len: u64) {
        if va_start == 0 || len == 0 {
            self.unknown = true;
            return;
        }
        match va_start.checked_add(len) {
            Some(end) => sb_insert_sorted(&mut self.ranges, va_start, end),
            None => self.unknown = true,
        }
    }

    /// Notes a disjoint `PreBatch` descriptor/texture upload explicitly excluded
    /// from buffer/UAV overlap checks.
    #[inline]
    pub(crate) fn note_excluded_prebatch(&mut self) {
        self.excluded_prebatch = self.excluded_prebatch.saturating_add(1);
    }

    #[inline]
    pub(crate) fn excluded_prebatch(&self) -> u64 {
        self.excluded_prebatch
    }

    #[allow(dead_code)] // Consumed by coordinator `host.rs` `SliceWriteRanges` hook.
    pub(crate) fn merge_from(&mut self, other: &Self) {
        if other.unknown {
            self.unknown = true;
        }
        self.excluded_prebatch = self.excluded_prebatch.saturating_add(other.excluded_prebatch);
        for &(s, e) in &other.ranges {
            sb_insert_sorted(&mut self.ranges, s, e);
        }
    }

    #[allow(dead_code)] // Consumed by coordinator `host.rs` `SliceWriteRanges` hook.
    #[inline]
    pub(crate) fn ranges(&self) -> &[(u64, u64)] {
        &self.ranges
    }

    /// Intersects this slice's sorted write ranges against `pending`'s sorted
    /// BLAS input/scratch/dest VA ranges, failing closed whenever either side is
    /// unknown or `pending` has no recorded ranges.
    #[inline]
    pub(crate) fn intersect_pending(&self, pending: &SliceWriteRanges) -> VaOverlapResult {
        if self.unknown || pending.unknown || pending.ranges.is_empty() {
            return VaOverlapResult::Conservative;
        }
        if self.ranges.is_empty() {
            return VaOverlapResult::Disjoint;
        }
        if ranges_intersect_sorted(&self.ranges, &pending.ranges) {
            VaOverlapResult::Overlapping
        } else {
            VaOverlapResult::Disjoint
        }
    }
}

/// Bitflags describing the writes/reads performed by a host command list slice
/// executed on `GRAPHICS` inside `Host::send_groups_rt`.
pub(crate) const GFX_STEP_CLEAN: u8 = 0;
pub(crate) const GFX_STEP_RT_READ: u8 = 1 << 0;
pub(crate) const GFX_STEP_RT_WRITE: u8 = 1 << 1;
pub(crate) const GFX_STEP_BUF_WRITE: u8 = 1 << 2;
pub(crate) const GFX_STEP_UNKNOWN: u8 = 1 << 3;

/// Classification for decoupling a `GRAPHICS`-launched `rt::buildq` wait from
/// `&lists[start..at]` (`LARP_RT_DECOUPLE_GFX_STEP`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GfxStepReason {
    /// Decoupling disabled, non-`GRAPHICS` launch queue, or `!targeted`.
    #[default]
    Conservative,
    /// Eligible to pull `GRAPHICS` wait back to `gfx_step_decoupled_target` for any build.
    Decoupled,
    /// Eligible to use `gfx_step_decoupled_stream_target` if `p.is_pure_stream_only()`,
    /// otherwise falls back to `gfx_step_decoupled_target` (or `raw_mark` with `NonStream`).
    DecoupledIfPureStream,
    /// `sparse::send` bumped `GRAPHICS` or a pre-list `copy`/`upload`/`ahead`/`order` wait
    /// had not yet been signalled.
    Sparse,
    /// Slice wrote acceleration structures / positions (or orphan `has_rt_boundary`).
    RtWrite,
    /// Slice may have written buffer/UAV/copy/upload memory (or list classification unknown).
    BufWrite,
    /// Slice (or prior watermark) read RT and build is not proven pure-stream-only.
    NonStream,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GfxStepOutcome {
    Decoupled,
    Kept(GfxStepReason),
}

/// Classifies a `GRAPHICS` slice executed right before an `rt::buildq` launch boundary.
///
/// Safety invariants:
/// - Never skips `sparse_bumped` or an unsignalled pre-list `behind_copies`/`behind_upload`/
///   `ahead`/`order`/`deferred_sends` wait (`had_pre_wait`).
/// - Never skips `GFX_STEP_RT_WRITE`, `GFX_STEP_BUF_WRITE`, or `GFX_STEP_UNKNOWN`.
/// - Never lowers the wait below `max(last_rt_write_fence, last_buf_write_fence, last_copy_upload_fence)`.
/// - Never skips `GFX_STEP_RT_READ` (slice or prior `last_rt_read_fence`) unless
///   `launch_ready` confirms `p.is_pure_stream_only()` after `wait_async_record`.
#[inline]
pub(crate) fn classify_gfx_step_slice(
    decouple_enabled: bool,
    queue: usize,
    targeted: bool,
    sparse_bumped: bool,
    had_pre_wait: bool,
    slice_flags: u8,
    last_rt_write_fence: u64,
    last_rt_read_fence: u64,
    last_buf_write_fence: u64,
    last_copy_upload_fence: u64,
    raw_mark: u64,
) -> (u64, u64, GfxStepReason) {
    if !decouple_enabled || queue != crate::queues::GRAPHICS {
        return (0, 0, GfxStepReason::Conservative);
    }
    if sparse_bumped || had_pre_wait {
        return (raw_mark, raw_mark, GfxStepReason::Sparse);
    }
    if !targeted {
        return (raw_mark, raw_mark, GfxStepReason::Conservative);
    }
    if (slice_flags & GFX_STEP_RT_WRITE) != 0 {
        return (raw_mark, raw_mark, GfxStepReason::RtWrite);
    }
    if (slice_flags & (GFX_STEP_BUF_WRITE | GFX_STEP_UNKNOWN)) != 0 {
        return (raw_mark, raw_mark, GfxStepReason::BufWrite);
    }
    let base_safe = last_rt_write_fence
        .max(last_buf_write_fence)
        .max(last_copy_upload_fence)
        .min(raw_mark);
    let non_stream_safe = base_safe.max(last_rt_read_fence).min(raw_mark);
    if (slice_flags & GFX_STEP_RT_READ) != 0 {
        return (raw_mark, base_safe, GfxStepReason::DecoupledIfPureStream);
    }
    if non_stream_safe > base_safe {
        return (non_stream_safe, base_safe, GfxStepReason::DecoupledIfPureStream);
    }
    (base_safe, base_safe, GfxStepReason::Decoupled)
}

/// Classifies a `GRAPHICS` slice executed right before an `rt::buildq` launch boundary,
/// allowing `GFX_STEP_BUF_WRITE` slices with known non-unknown [`SliceWriteRanges`] to
/// proceed to per-VA intersection inside `launch_ready` once `Pending`'s VA set is finalized.
#[inline]
pub(crate) fn classify_gfx_step_slice_with_ranges(
    decouple_enabled: bool,
    queue: usize,
    targeted: bool,
    sparse_bumped: bool,
    had_pre_wait: bool,
    slice_flags: u8,
    slice_writes: Option<&SliceWriteRanges>,
    last_rt_write_fence: u64,
    last_rt_read_fence: u64,
    last_buf_write_fence: u64,
    last_copy_upload_fence: u64,
    raw_mark: u64,
) -> (u64, u64, GfxStepReason) {
    let base = classify_gfx_step_slice(
        decouple_enabled,
        queue,
        targeted,
        sparse_bumped,
        had_pre_wait,
        slice_flags,
        last_rt_write_fence,
        last_rt_read_fence,
        last_buf_write_fence,
        last_copy_upload_fence,
        raw_mark,
    );
    if base.2 != GfxStepReason::BufWrite {
        return base;
    }
    if (slice_flags & GFX_STEP_UNKNOWN) != 0 {
        return base;
    }
    let Some(sw) = slice_writes else {
        return base;
    };
    if sw.is_unknown() {
        return base;
    }
    let base_safe = last_rt_write_fence
        .max(last_copy_upload_fence)
        .min(raw_mark);
    if sw.is_empty() && (slice_flags & GFX_STEP_RT_READ) == 0 {
        return (base_safe, base_safe, GfxStepReason::Decoupled);
    }
    // Defer exact `(slice_writes ∩ pending.va_ranges)` check to `launch_ready`,
    // keeping `raw_mark` as fallback whenever `Pending` overlaps or is unknown.
    let _ = last_buf_write_fence;
    (raw_mark, base_safe, GfxStepReason::BufWrite)
}

/// Source metadata passed from `Host::send_groups_rt` into `rt::buildq::boundary`
/// and `launch_ready` for Stage 0 attribution and optional `LARP_RT_DECOUPLE_GFX_STEP`
/// decoupling of `GRAPHICS` slices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaunchWaitMeta {
    pub(crate) launch_queue: usize,
    pub(crate) sparse_bumped: bool,
    pub(crate) other_non_targeted: bool,
    pub(crate) other_rt_read: u64,
    pub(crate) other_rt_write: u64,
    pub(crate) gfx_step_decoupled_target: u64,
    pub(crate) gfx_step_decoupled_stream_target: u64,
    pub(crate) gfx_step_reason: GfxStepReason,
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
    gfx_step_outcome: Option<GfxStepOutcome>,
}

/// Resolves the wait target and Stage 0 attribution for one source queue (`src`)
/// inside `launch_ready`, AFTER `wait_async_record` has finalized `p`'s write flags.
///
/// Invariants:
/// - Never narrows when `sparse_bumped` or `!targeted` (`other_non_targeted`).
/// - Only decouples the launching `GRAPHICS` queue's `mark` when
///   `decouple_enabled` and `meta.gfx_step_reason` is `Decoupled` or
///   `DecoupledIfPureStream` (using `gfx_step_decoupled_stream_target` only when
///   `pure_stream_only` is proven true after `wait_async_record`).
/// - Keeps opposite-queue waits conservative (`raw_target`) while attributing
///   `RtRead` vs `RtWrite`.
#[inline]
fn resolve_src_wait(
    src: usize,
    raw_target: u64,
    meta: LaunchWaitMeta,
    decouple_enabled: bool,
    pure_stream_only: bool,
) -> ResolvedSrcWait {
    let launch_slot = meta.launch_queue.min(1);
    if src == launch_slot {
        if meta.sparse_bumped {
            let outcome = (decouple_enabled && launch_slot == crate::queues::GRAPHICS)
                .then_some(GfxStepOutcome::Kept(GfxStepReason::Sparse));
            return ResolvedSrcWait {
                target: raw_target,
                source: WaitSource::CopiesUpload,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: outcome,
            };
        }
        if decouple_enabled && launch_slot == crate::queues::GRAPHICS {
            let (target, outcome) = match meta.gfx_step_reason {
                GfxStepReason::Decoupled => {
                    let t = raw_target.min(meta.gfx_step_decoupled_target);
                    let o = if t < raw_target {
                        GfxStepOutcome::Decoupled
                    } else {
                        GfxStepOutcome::Kept(GfxStepReason::Conservative)
                    };
                    (t, o)
                }
                GfxStepReason::DecoupledIfPureStream => {
                    if pure_stream_only {
                        let t = raw_target.min(meta.gfx_step_decoupled_stream_target);
                        let o = if t < raw_target {
                            GfxStepOutcome::Decoupled
                        } else {
                            GfxStepOutcome::Kept(GfxStepReason::Conservative)
                        };
                        (t, o)
                    } else {
                        let t = raw_target.min(meta.gfx_step_decoupled_target);
                        let o = if t < raw_target {
                            GfxStepOutcome::Decoupled
                        } else {
                            GfxStepOutcome::Kept(GfxStepReason::NonStream)
                        };
                        (t, o)
                    }
                }
                other => (raw_target, GfxStepOutcome::Kept(other)),
            };
            return ResolvedSrcWait {
                target,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(outcome),
            };
        }
        return ResolvedSrcWait {
            target: raw_target,
            source: WaitSource::GfxStep,
            downgraded_to_write: false,
            kept_conservative: false,
            gfx_step_outcome: None,
        };
    }
    if meta.other_non_targeted {
        return ResolvedSrcWait {
            target: raw_target,
            source: WaitSource::RtWrite,
            downgraded_to_write: false,
            kept_conservative: false,
            gfx_step_outcome: None,
        };
    }
    let read_dominates = meta.other_rt_read > meta.other_rt_write && raw_target <= meta.other_rt_read;
    let source = if read_dominates { WaitSource::RtRead } else { WaitSource::RtWrite };
    ResolvedSrcWait {
        target: raw_target,
        source,
        downgraded_to_write: false,
        kept_conservative: false,
        gfx_step_outcome: None,
    }
}

#[inline]
fn record_gfx_step_outcome(outcome: GfxStepOutcome) {
    match outcome {
        GfxStepOutcome::Decoupled => {
            GFX_STEP_DECOUPLED.fetch_add(1, Ordering::Relaxed);
        }
        GfxStepOutcome::Kept(reason) => {
            GFX_STEP_KEPT_CONSERVATIVE.fetch_add(1, Ordering::Relaxed);
            match reason {
                GfxStepReason::Sparse => {
                    GFX_STEP_REASON_SPARSE.fetch_add(1, Ordering::Relaxed);
                }
                GfxStepReason::RtWrite => {
                    GFX_STEP_REASON_RT_WRITE.fetch_add(1, Ordering::Relaxed);
                }
                GfxStepReason::BufWrite => {
                    GFX_STEP_REASON_BUF_WRITE.fetch_add(1, Ordering::Relaxed);
                }
                GfxStepReason::NonStream => {
                    GFX_STEP_REASON_NON_STREAM.fetch_add(1, Ordering::Relaxed);
                }
                GfxStepReason::Conservative
                | GfxStepReason::Decoupled
                | GfxStepReason::DecoupledIfPureStream => {}
            }
        }
    }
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

thread_local! {
    /// Set by `movable()` immediately before `rt_boundary -> pending_at()` on the
    /// same title thread so `Pending` records whether any `job.top` (TLAS) build may
    /// have been enqueued onto it (TLAS builds with `instances.is_none()` do not set
    /// `writes_frame_blas` or `writes_positions` in `rt.rs`).
    static LAST_MOVABLE_HAS_TOP: Cell<bool> = const { Cell::new(false) };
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
    let has_top = jobs.iter().any(|j| j.top);
    let ok = jobs.iter().all(|j| {
        let posts_ok = j.posts.is_empty()
            || (allow_posts
                && j.posts.iter().all(|&dest| {
                    crate::regions::owned(dest as usize, 8) || crate::pieces::holds(dest, 8)
                }));
        posts_ok && (!j.top || (allow_top && super::is_top_shown_built(j.dest)))
    });
    if ok {
        LAST_MOVABLE_HAS_TOP.with(|c| c.set(has_top));
    }
    ok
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
    /// Conservative sticky flag set when a `movable()` batch containing any `job.top`
    /// (TLAS) build may have been appended to this `Pending`.
    may_write_tlas: AtomicBool,
    /// Sorted coalesced BLAS/TLAS input, scratch, and destination GPU VA ranges
    /// recorded on this `Pending` for per-VA `LARP_RT_DECOUPLE_GFX_STEP` checks.
    va_ranges: Mutex<SliceWriteRanges>,
    /// Cross-call RT BLAS super-batch slab & disjointness tracker (`PEG-9`).
    super_batch: Mutex<SuperBatchAccumulator>,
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

    /// Returns `true` iff every write recorded onto this finalized `Pending` is
    /// proven to target a fresh streaming BLAS/compaction lease (never overwriting
    /// a live AS or positions buffer read by `GRAPHICS`).
    #[inline]
    fn is_pure_stream_only(&self) -> bool {
        self.writes_stream_blas.load(Ordering::Acquire)
            && !self.writes_frame_blas.load(Ordering::Acquire)
            && !self.writes_positions.load(Ordering::Acquire)
            && !self.may_write_tlas.load(Ordering::Acquire)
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
            may_write_tlas: AtomicBool::new(false),
            va_ranges: Mutex::new(SliceWriteRanges::default()),
            super_batch: Mutex::new(SuperBatchAccumulator::default()),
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

/// Records BLAS/TLAS input, scratch, and destination GPU VA ranges onto `p`
/// (fail-closed: `unknown=true` forces conservative waits in `launch_ready`).
pub(super) fn note_va_ranges(p: &Pending, ranges: &[(u64, u64)], unknown: bool) {
    let mut vr = p.va_ranges.lock().unwrap_or_else(|e| e.into_inner());
    if unknown {
        vr.mark_unknown();
    }
    for &(s, e) in ranges {
        vr.add_write(s, e);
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
    let may_top = LAST_MOVABLE_HAS_TOP.with(|c| c.replace(false));
    if let Some(p) = after.rt_last_launch().filter(|p| !p.claimed.load(Ordering::Acquire)) {
        if may_top {
            p.may_write_tlas.store(true, Ordering::Release);
        }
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
        may_write_tlas: AtomicBool::new(may_top),
        va_ranges: Mutex::new(SliceWriteRanges::default()),
        super_batch: Mutex::new(SuperBatchAccumulator::default()),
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
    slice_writes: Option<Arc<SliceWriteRanges>>,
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
        item.slice_writes.as_deref(),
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
    boundary_with_writes(
        queue_idx,
        queue,
        fences,
        mark,
        other_rt_touch,
        wait_meta,
        None,
        rt_tiles,
        b,
    );
}

/// Variant of [`boundary`] accepting per-slice [`SliceWriteRanges`] for per-VA
/// `LARP_RT_DECOUPLE_GFX_STEP` overlap checking against `Pending` BLAS VAs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn boundary_with_writes(
    queue_idx: usize,
    queue: &ID3D12CommandQueue,
    fences: &[ID3D12Fence; 2],
    mark: Option<u64>,
    other_rt_touch: u64,
    wait_meta: LaunchWaitMeta,
    slice_writes: Option<&Arc<SliceWriteRanges>>,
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
            launch_or_defer(q, p, fences, wait_vals, wait_meta, slice_writes, rt_tiles);
        } else {
            launch(q, p, fences, wait_vals, wait_meta, slice_writes, rt_tiles);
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
    slice_writes: Option<&Arc<SliceWriteRanges>>,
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
        launch_ready(
            q,
            p,
            fences,
            wait_vals,
            wait_meta,
            slice_writes.map(Arc::as_ref),
            rt_tiles,
            false,
        );
        return;
    }
    let item = DeferredLaunch {
        pending: Arc::clone(p),
        rec_seq,
        fences: fences.clone(),
        wait_vals,
        wait_meta,
        slice_writes: slice_writes.map(Arc::clone),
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
    slice_writes: Option<&Arc<SliceWriteRanges>>,
    rt_tiles: Option<(&ID3D12Fence, u64)>,
) {
    if p.claimed.swap(true, Ordering::AcqRel) {
        return;
    }
    let rec_seq = p.record_seq.load(Ordering::Acquire);
    if rec_seq > 0 {
        super::wait_async_record(rec_seq);
    }
    launch_ready(
        q,
        p,
        fences,
        wait_vals,
        wait_meta,
        slice_writes.map(Arc::as_ref),
        rt_tiles,
        false,
    );
}

#[inline]
fn resolve_src_wait_with_va(
    src: usize,
    raw_target: u64,
    meta: LaunchWaitMeta,
    decouple_enabled: bool,
    pure_stream_only: bool,
    slice_writes: Option<&SliceWriteRanges>,
    pending_vas: &SliceWriteRanges,
) -> ResolvedSrcWait {
    let launch_slot = meta.launch_queue.min(1);
    if decouple_enabled
        && src == launch_slot
        && launch_slot == crate::queues::GRAPHICS
        && !meta.sparse_bumped
        && meta.gfx_step_reason == GfxStepReason::BufWrite
    {
        if let Some(sw) = slice_writes {
            let excl = sw.excluded_prebatch();
            if excl != 0 {
                GFX_STEP_VA_EXCLUDED_PREBATCH.fetch_add(excl, Ordering::Relaxed);
            }
            match sw.intersect_pending(pending_vas) {
                VaOverlapResult::Disjoint => {
                    let t = raw_target.min(meta.gfx_step_decoupled_stream_target);
                    if t < raw_target {
                        GFX_STEP_VA_DECOUPLED.fetch_add(1, Ordering::Relaxed);
                        return ResolvedSrcWait {
                            target: t,
                            source: WaitSource::GfxStep,
                            downgraded_to_write: false,
                            kept_conservative: false,
                            gfx_step_outcome: Some(GfxStepOutcome::Decoupled),
                        };
                    }
                    return ResolvedSrcWait {
                        target: raw_target,
                        source: WaitSource::GfxStep,
                        downgraded_to_write: false,
                        kept_conservative: false,
                        gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::Conservative)),
                    };
                }
                VaOverlapResult::Overlapping => {
                    GFX_STEP_VA_OVERLAP.fetch_add(1, Ordering::Relaxed);
                    return ResolvedSrcWait {
                        target: raw_target,
                        source: WaitSource::GfxStep,
                        downgraded_to_write: false,
                        kept_conservative: false,
                        gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::BufWrite)),
                    };
                }
                VaOverlapResult::Conservative => {
                    GFX_STEP_VA_UNKNOWN.fetch_add(1, Ordering::Relaxed);
                    return ResolvedSrcWait {
                        target: raw_target,
                        source: WaitSource::GfxStep,
                        downgraded_to_write: false,
                        kept_conservative: false,
                        gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::BufWrite)),
                    };
                }
            }
        }
    }
    resolve_src_wait(src, raw_target, meta, decouple_enabled, pure_stream_only)
}

#[allow(clippy::too_many_arguments)]
fn launch_ready(
    q: &Queue,
    p: &Pending,
    fences: &[ID3D12Fence; 2],
    wait_vals: [u64; 2],
    wait_meta: LaunchWaitMeta,
    slice_writes: Option<&SliceWriteRanges>,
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
    let Some(list) = list_opt else {
        p.launched.store(true, Ordering::Release);
        if was_deferred {
            DEFERRED.finish_one();
        }
        PENDING_UNLAUNCHED.fetch_sub(1, Ordering::AcqRel);
        return;
    };
    list.close();
    let decouple_on = decouple_gfx_step_enabled();
    let pure_stream_only = p.is_pure_stream_only();
    let pending_vas_guard = if decouple_on && slice_writes.is_some() {
        Some(p.va_ranges.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        None
    };
    let empty_vas = SliceWriteRanges::default();
    let pending_vas = pending_vas_guard.as_deref().unwrap_or(&empty_vas);
    let mut value = q.value.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: closed compute list; `wait_vals` and `rt_tiles` were signalled ahead of this call.
    let mut sending = crate::cardzones::Sending::default();
    let sent = (|| -> windows::core::Result<()> {
        unsafe {
            for src in 0..2 {
                let raw_target = wait_vals[src];
                if raw_target == 0 {
                    continue;
                }
                if q.shared_host_compute && src == crate::queues::COMPUTE {
                    WAITS_ELIDED.fetch_add(1, Ordering::Relaxed);
                    q.waited_src[src].fetch_max(raw_target, Ordering::AcqRel);
                    continue;
                }
                let resolved = resolve_src_wait_with_va(
                    src,
                    raw_target,
                    wait_meta,
                    decouple_on,
                    pure_stream_only,
                    slice_writes,
                    pending_vas,
                );
                if let Some(outcome) = resolved.gfx_step_outcome {
                    record_gfx_step_outcome(outcome);
                }
                if resolved.downgraded_to_write {
                    WAITS_DOWNGRADED_TO_WRITE.fetch_add(1, Ordering::Relaxed);
                }
                if resolved.kept_conservative {
                    WAITS_KEPT_CONSERVATIVE.fetch_add(1, Ordering::Relaxed);
                }
                let target = resolved.target;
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
            launch(q, p, &fences, [value, 0], sync_meta, None, rt_tiles);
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
    fn b2_e4_slice_write_ranges_decouple_disjoint_and_keep_overlap_conservative() {
        let mut pending = SliceWriteRanges::new();
        pending.add_write_len(0x10_0000, 0x2000);
        pending.add_write_len(0x30_0000, 0x1000);

        // Disjoint slice with excluded PreBatch descriptor/texture upload decouples.
        let mut disjoint = SliceWriteRanges::new();
        disjoint.add_write_len(0x20_0000, 0x1000);
        disjoint.note_excluded_prebatch();
        assert_eq!(disjoint.intersect_pending(&pending), VaOverlapResult::Disjoint);
        assert_eq!(disjoint.excluded_prebatch(), 1);

        let (t, ts, reason) = classify_gfx_step_slice_with_ranges(
            true,
            crate::queues::GRAPHICS,
            true,
            false,
            false,
            GFX_STEP_BUF_WRITE,
            Some(&disjoint),
            10,
            12,
            15,
            8,
            20,
        );
        assert_eq!(reason, GfxStepReason::BufWrite);
        assert_eq!(t, 20);
        assert_eq!(ts, 10);

        let meta = LaunchWaitMeta {
            launch_queue: crate::queues::GRAPHICS,
            gfx_step_decoupled_target: t,
            gfx_step_decoupled_stream_target: ts,
            gfx_step_reason: reason,
            ..Default::default()
        };
        let r_disjoint = resolve_src_wait_with_va(
            crate::queues::GRAPHICS,
            20,
            meta,
            true,
            false,
            Some(&disjoint),
            &pending,
        );
        assert_eq!(r_disjoint.target, 10);
        assert_eq!(r_disjoint.gfx_step_outcome, Some(GfxStepOutcome::Decoupled));

        // Overlapping slice stays conservatively ordered at raw_mark=20.
        let mut overlap = SliceWriteRanges::new();
        overlap.add_write_len(0x10_1F00, 0x400);
        assert_eq!(overlap.intersect_pending(&pending), VaOverlapResult::Overlapping);
        let r_overlap = resolve_src_wait_with_va(
            crate::queues::GRAPHICS,
            20,
            meta,
            true,
            false,
            Some(&overlap),
            &pending,
        );
        assert_eq!(r_overlap.target, 20);
        assert_eq!(
            r_overlap.gfx_step_outcome,
            Some(GfxStepOutcome::Kept(GfxStepReason::BufWrite))
        );

        // sparse_bumped and unknown/empty pending always fail closed.
        let meta_sparse = LaunchWaitMeta { sparse_bumped: true, ..meta };
        let r_sparse = resolve_src_wait_with_va(
            crate::queues::GRAPHICS,
            20,
            meta_sparse,
            true,
            false,
            Some(&disjoint),
            &pending,
        );
        assert_eq!(r_sparse.target, 20);
        assert_eq!(
            r_sparse.gfx_step_outcome,
            Some(GfxStepOutcome::Kept(GfxStepReason::Sparse))
        );

        let empty_pending = SliceWriteRanges::new();
        assert_eq!(disjoint.intersect_pending(&empty_pending), VaOverlapResult::Conservative);
        let mut unknown_slice = disjoint.clone();
        unknown_slice.mark_unknown();
        assert_eq!(unknown_slice.intersect_pending(&pending), VaOverlapResult::Conservative);
        let (_, _, unk_reason) = classify_gfx_step_slice_with_ranges(
            true,
            crate::queues::GRAPHICS,
            true,
            false,
            true, // had_pre_wait
            GFX_STEP_BUF_WRITE,
            Some(&disjoint),
            10,
            12,
            15,
            8,
            20,
        );
        assert_eq!(unk_reason, GfxStepReason::Sparse);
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
    fn decouple_gfx_step_env_parsing_defaults_off_and_opts_in() {
        assert!(!parse_decouple_gfx_step(None));
        assert!(!parse_decouple_gfx_step(Some("")));
        assert!(!parse_decouple_gfx_step(Some("0")));
        assert!(!parse_decouple_gfx_step(Some("off")));
        assert!(!parse_decouple_gfx_step(Some("false")));
        assert!(!parse_decouple_gfx_step(Some("no")));
        assert!(parse_decouple_gfx_step(Some("1")));
        assert!(parse_decouple_gfx_step(Some("on")));
        assert!(parse_decouple_gfx_step(Some("true")));
        assert!(parse_decouple_gfx_step(Some(" yes ")));
        assert!(parse_decouple_gfx_step(Some("TRUE")));
    }

    #[test]
    fn classify_gfx_step_slice_enforces_all_safety_invariants() {
        let g = crate::queues::GRAPHICS;
        let c = crate::queues::COMPUTE;
        // Disabled -> (0, 0, Conservative)
        assert_eq!(
            classify_gfx_step_slice(false, g, true, false, false, GFX_STEP_CLEAN, 10, 20, 30, 40, 100),
            (0, 0, GfxStepReason::Conservative)
        );
        // Non-GRAPHICS queue -> Conservative
        assert_eq!(
            classify_gfx_step_slice(true, c, true, false, false, GFX_STEP_CLEAN, 10, 20, 30, 40, 100),
            (0, 0, GfxStepReason::Conservative)
        );
        // Sparse bump or unsignalled pre-wait -> raw_mark, Sparse
        assert_eq!(
            classify_gfx_step_slice(true, g, true, true, false, GFX_STEP_CLEAN, 10, 20, 30, 40, 100),
            (100, 100, GfxStepReason::Sparse)
        );
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, true, GFX_STEP_CLEAN, 10, 20, 30, 40, 100),
            (100, 100, GfxStepReason::Sparse)
        );
        // Non-targeted -> raw_mark, Conservative
        assert_eq!(
            classify_gfx_step_slice(true, g, false, false, false, GFX_STEP_CLEAN, 10, 20, 30, 40, 100),
            (100, 100, GfxStepReason::Conservative)
        );
        // RT write -> raw_mark, RtWrite (takes precedence over BufWrite)
        assert_eq!(
            classify_gfx_step_slice(
                true,
                g,
                true,
                false,
                false,
                GFX_STEP_RT_WRITE | GFX_STEP_BUF_WRITE,
                10,
                20,
                30,
                40,
                100
            ),
            (100, 100, GfxStepReason::RtWrite)
        );
        // Buf write or unknown -> raw_mark, BufWrite
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, false, GFX_STEP_BUF_WRITE, 10, 20, 30, 40, 100),
            (100, 100, GfxStepReason::BufWrite)
        );
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, false, GFX_STEP_UNKNOWN, 10, 20, 30, 40, 100),
            (100, 100, GfxStepReason::BufWrite)
        );
        // Clean slice, write/buf/copy dominate read -> Decoupled to max(10, 30, 40) = 40
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, false, GFX_STEP_CLEAN, 10, 20, 30, 40, 100),
            (40, 40, GfxStepReason::Decoupled)
        );
        // Clean slice, prior RT read (60) dominates base (40) -> DecoupledIfPureStream (60 vs 40)
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, false, GFX_STEP_CLEAN, 10, 60, 30, 40, 100),
            (60, 40, GfxStepReason::DecoupledIfPureStream)
        );
        // Slice itself read RT -> non-stream keeps raw_mark (100), pure-stream drops to base (40)
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, false, GFX_STEP_RT_READ, 10, 60, 30, 40, 100),
            (100, 40, GfxStepReason::DecoupledIfPureStream)
        );
        // Clamps watermarks to raw_mark
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, false, GFX_STEP_CLEAN, 120, 130, 10, 20, 100),
            (100, 100, GfxStepReason::Decoupled)
        );
        // Zero prior watermarks on clean slice -> decouples all the way to 0
        assert_eq!(
            classify_gfx_step_slice(true, g, true, false, false, GFX_STEP_CLEAN, 0, 0, 0, 0, 100),
            (0, 0, GfxStepReason::Decoupled)
        );
    }

    #[test]
    fn resolve_src_wait_decouples_safe_gfx_step_and_keeps_conservative_guards() {
        let g = crate::queues::GRAPHICS;
        let c = crate::queues::COMPUTE;
        // Decouple OFF -> keeps raw_target (99), no gfx_step outcome.
        let base_meta = LaunchWaitMeta {
            launch_queue: g,
            sparse_bumped: false,
            other_non_targeted: false,
            other_rt_read: 50,
            other_rt_write: 30,
            gfx_step_decoupled_target: 40,
            gfx_step_decoupled_stream_target: 40,
            gfx_step_reason: GfxStepReason::Decoupled,
        };
        assert_eq!(
            resolve_src_wait(g, 99, base_meta, false, true),
            ResolvedSrcWait {
                target: 99,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: None,
            }
        );
        // Decouple ON + Decoupled -> lowers 99 to 40.
        assert_eq!(
            resolve_src_wait(g, 99, base_meta, true, false),
            ResolvedSrcWait {
                target: 40,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Decoupled),
            }
        );
        // Decouple ON + Decoupled targeting 0 -> elides wait cleanly.
        let zero_meta = LaunchWaitMeta {
            gfx_step_decoupled_target: 0,
            gfx_step_decoupled_stream_target: 0,
            ..base_meta
        };
        assert_eq!(
            resolve_src_wait(g, 99, zero_meta, true, false),
            ResolvedSrcWait {
                target: 0,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Decoupled),
            }
        );
        // DecoupledIfPureStream: pure stream uses 40, non-stream keeps raw_target (99) with NonStream.
        let stream_meta = LaunchWaitMeta {
            gfx_step_decoupled_target: 99,
            gfx_step_decoupled_stream_target: 40,
            gfx_step_reason: GfxStepReason::DecoupledIfPureStream,
            ..base_meta
        };
        assert_eq!(
            resolve_src_wait(g, 99, stream_meta, true, true),
            ResolvedSrcWait {
                target: 40,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Decoupled),
            }
        );
        assert_eq!(
            resolve_src_wait(g, 99, stream_meta, true, false),
            ResolvedSrcWait {
                target: 99,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::NonStream)),
            }
        );
        // DecoupledIfPureStream where non-stream watermark (60) is still < raw_target (99).
        let partial_stream_meta = LaunchWaitMeta {
            gfx_step_decoupled_target: 60,
            gfx_step_decoupled_stream_target: 40,
            gfx_step_reason: GfxStepReason::DecoupledIfPureStream,
            ..base_meta
        };
        assert_eq!(
            resolve_src_wait(g, 99, partial_stream_meta, true, false),
            ResolvedSrcWait {
                target: 60,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Decoupled),
            }
        );
        // Decoupled target == raw_target does NOT fake-count as decoupled.
        let same_target = LaunchWaitMeta {
            gfx_step_decoupled_target: 99,
            gfx_step_decoupled_stream_target: 99,
            ..base_meta
        };
        assert_eq!(
            resolve_src_wait(g, 99, same_target, true, true),
            ResolvedSrcWait {
                target: 99,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::Conservative)),
            }
        );
        // `sparse::send` bump attributes CopiesUpload, keeps raw_target, records Sparse reason.
        let sparse_meta = LaunchWaitMeta { sparse_bumped: true, ..base_meta };
        assert_eq!(
            resolve_src_wait(g, 100, sparse_meta, true, true),
            ResolvedSrcWait {
                target: 100,
                source: WaitSource::CopiesUpload,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::Sparse)),
            }
        );
        // RtWrite / BufWrite keep raw_target and record exact reason.
        let rt_write_meta = LaunchWaitMeta { gfx_step_reason: GfxStepReason::RtWrite, ..base_meta };
        assert_eq!(
            resolve_src_wait(g, 100, rt_write_meta, true, true),
            ResolvedSrcWait {
                target: 100,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::RtWrite)),
            }
        );
        let buf_write_meta = LaunchWaitMeta { gfx_step_reason: GfxStepReason::BufWrite, ..base_meta };
        assert_eq!(
            resolve_src_wait(g, 100, buf_write_meta, true, true),
            ResolvedSrcWait {
                target: 100,
                source: WaitSource::GfxStep,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: Some(GfxStepOutcome::Kept(GfxStepReason::BufWrite)),
            }
        );
        // Opposite-queue waits stay conservative (split_touch_fence removed) with RtRead/RtWrite attribution.
        let cmp_meta = LaunchWaitMeta {
            launch_queue: c,
            sparse_bumped: false,
            other_non_targeted: false,
            other_rt_read: 50,
            other_rt_write: 30,
            gfx_step_decoupled_target: 0,
            gfx_step_decoupled_stream_target: 0,
            gfx_step_reason: GfxStepReason::Conservative,
        };
        assert_eq!(
            resolve_src_wait(g, 50, cmp_meta, true, true),
            ResolvedSrcWait {
                target: 50,
                source: WaitSource::RtRead,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: None,
            }
        );
        let write_dom = LaunchWaitMeta { other_rt_read: 40, other_rt_write: 50, ..cmp_meta };
        assert_eq!(
            resolve_src_wait(g, 50, write_dom, true, true),
            ResolvedSrcWait {
                target: 50,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: None,
            }
        );
        let non_targeted = LaunchWaitMeta { other_non_targeted: true, ..cmp_meta };
        assert_eq!(
            resolve_src_wait(g, 77, non_targeted, true, true),
            ResolvedSrcWait {
                target: 77,
                source: WaitSource::RtWrite,
                downgraded_to_write: false,
                kept_conservative: false,
                gfx_step_outcome: None,
            }
        );
    }

    #[test]
    fn pure_stream_only_rejects_frame_positions_tlas_and_empty_pending() {
        let p = Pending::test_pending();
        assert!(!p.is_pure_stream_only(), "empty pending is not proven pure stream");

        note_writes(&p, false, true, false);
        assert!(p.is_pure_stream_only(), "stream-only BLAS/compaction is pure stream");

        let p_frame = Pending::test_pending();
        note_writes(&p_frame, true, true, false);
        assert!(!p_frame.is_pure_stream_only(), "frame BLAS / in-place rehydrate blocks downgrade");

        let p_pos = Pending::test_pending();
        note_writes(&p_pos, false, true, true);
        assert!(!p_pos.is_pure_stream_only(), "positions write blocks downgrade");

        let p_tlas = Pending::test_pending();
        note_writes(&p_tlas, false, true, false);
        p_tlas.may_write_tlas.store(true, Ordering::Release);
        assert!(!p_tlas.is_pure_stream_only(), "possible TLAS build blocks downgrade");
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
}
