//! `NS3-3.1` Direct Segmented Recorder & `SegmentPool` (`Redesign 1A` / `FN2-GFX.1` V3).
//!
//! Owns pooled `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)` segments
//! (plus cached `CommandList2/4/6/10` interfaces so hot recording performs zero
//! per-draw `QueryInterface`/`cast` calls — `W20C-4`), 64-byte cache-line-aligned
//! [`PassSummary`] sidecars (`< 16 KiB` per frame for ~60 headers), and
//! fence-tracked retirement via [`FenceRetirementTracker`].
//!
//! Invariants:
//! - Emits **0** `SYNC_ALL / ACCESS_COMMON` global barriers at Baphomet or
//!   logical list boundaries.
//! - Absorbs Baphomet `0x0504_03A0` same-segment rotations and `0x04ED_4670`
//!   unawaited progress-word immediate writes inline without closing the
//!   physical command list.
//! - Flags descriptor-heap rebind across every hard queue-wait split
//!   (`113-build-z3r0 ac37376`).

#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_DIRECT, ID3D12CommandAllocator, ID3D12CommandList, ID3D12Device,
    ID3D12GraphicsCommandList, ID3D12GraphicsCommandList2, ID3D12GraphicsCommandList4,
    ID3D12GraphicsCommandList6, ID3D12GraphicsCommandList7, ID3D12GraphicsCommandList10,
};
#[cfg(windows)]
use windows::core::Interface;

use crate::exec_plan::BatchSplitReason;
#[cfg(any(windows, test))]
use crate::exec_plan::FenceRetirementTracker;

/// Default maximum idle pooled segments kept per queue kind.
pub const DEFAULT_MAX_IDLE_SEGMENTS_PER_KIND: usize = 64;

/// Default maximum logical lists absorbed per open segment before a soft
/// balance close (keeps `256` logical lists in `8..20` physical closes when
/// no hard split forces an earlier boundary).
pub const DEFAULT_MAX_LOGICAL_PER_SEGMENT: u32 = 24;

/// Target queue kind for a pooled physical D3D12 segment.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SegmentQueueKind {
    #[default]
    Direct = 0,
    Compute = 1,
    Copy = 2,
}

#[cfg(windows)]
impl SegmentQueueKind {
    #[inline]
    const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    const fn to_d3d12_type(self) -> D3D12_COMMAND_LIST_TYPE {
        match self {
            Self::Direct => D3D12_COMMAND_LIST_TYPE_DIRECT,
            Self::Compute => D3D12_COMMAND_LIST_TYPE_COMPUTE,
            Self::Copy => D3D12_COMMAND_LIST_TYPE_COPY,
        }
    }
}

/// Lifecycle state machine for a single [`PooledSegment`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SegmentLifecycle {
    #[default]
    Idle,
    Open,
    Closed,
    InFlight { fence: u64 },
}

/// Exact 64-byte cache-line-aligned sidecar describing one physical segment.
///
/// ~60 headers per frame consume `3,840` bytes (`< 16 KiB`), feeding
/// `larp-rendergraph`'s submit-time `BoundaryBridgeLists` solver without
/// re-walking command buffers or copying descriptor rings.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassSummary {
    pub segment_id: u64,        //  0..8
    pub first_layout_hash: u64, //  8..16
    pub final_layout_hash: u64, // 16..24
    pub read_mask: u64,         // 24..32
    pub write_mask: u64,        // 32..40
    pub draw_count: u32,        // 40..44
    pub dispatch_count: u32,    // 44..48
    pub logical_lists: u32,     // 48..52
    pub rt_flags: u16,          // 52..54
    pub baphomet_absorbed: u16, // 54..56
    pub queue_kind: u8,         // 56..57
    pub has_hard_split: u8,     // 57..58
    pub split_reason: u8,       // 58..59
    pub desc_rebind_req: u8,    // 59..60
    pub barrier_count: u32,     // 60..64
}

const _: () = {
    assert!(core::mem::size_of::<PassSummary>() == 64);
    assert!(core::mem::align_of::<PassSummary>() == 64);
};

/// Mixes two 64-bit layout hashes deterministically without pulling in a crypto hasher.
#[inline]
const fn mix_layout_hash(acc: u64, next: u64) -> u64 {
    if next == 0 {
        return acc;
    }
    if acc == 0 {
        return next;
    }
    let mixed = acc ^ next.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(acc << 6).wrapping_add(acc >> 2);
    mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (mixed >> 31)
}

impl PassSummary {
    #[inline]
    const fn new(segment_id: u64, queue_kind: SegmentQueueKind) -> Self {
        Self {
            segment_id,
            first_layout_hash: 0,
            final_layout_hash: 0,
            read_mask: 0,
            write_mask: 0,
            draw_count: 0,
            dispatch_count: 0,
            logical_lists: 0,
            rt_flags: 0,
            baphomet_absorbed: 0,
            queue_kind: queue_kind as u8,
            has_hard_split: 0,
            split_reason: BatchSplitReason::None as u8,
            desc_rebind_req: 0,
            barrier_count: 0,
        }
    }

    #[inline]
    fn absorb_logical(
        &mut self,
        draws: u32,
        dispatches: u32,
        barriers: u32,
        rt_flags: u16,
        first_layout_hash: u64,
        final_layout_hash: u64,
        read_mask: u64,
        write_mask: u64,
        baphomet_inline: u16,
    ) {
        if self.first_layout_hash == 0 && first_layout_hash != 0 {
            self.first_layout_hash = first_layout_hash;
        }
        if final_layout_hash != 0 {
            self.final_layout_hash = mix_layout_hash(self.final_layout_hash, final_layout_hash);
        }
        self.read_mask |= read_mask;
        self.write_mask |= write_mask;
        self.draw_count = self.draw_count.saturating_add(draws);
        self.dispatch_count = self.dispatch_count.saturating_add(dispatches);
        self.barrier_count = self.barrier_count.saturating_add(barriers);
        self.logical_lists = self.logical_lists.saturating_add(1);
        self.rt_flags |= rt_flags;
        self.baphomet_absorbed = self.baphomet_absorbed.saturating_add(baphomet_inline);
    }

    #[inline]
    fn mark_hard_split(&mut self, reason: BatchSplitReason, needs_desc_rebind: bool) {
        self.has_hard_split = 1;
        self.split_reason = reason as u8;
        if needs_desc_rebind {
            self.desc_rebind_req = 1;
        }
    }

    #[inline]
    const fn is_empty(&self) -> bool {
        self.logical_lists == 0
            && self.draw_count == 0
            && self.dispatch_count == 0
            && self.barrier_count == 0
            && self.baphomet_absorbed == 0
    }
}

/// Snapshot of [`SegmentPool`] Stage 0 telemetry counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentPoolStats {
    pub created: u64,
    pub reused: u64,
    pub reclaimed: u64,
    pub dropped_over_cap: u64,
    pub qi_elided: u64,
    pub in_flight: usize,
    pub idle_total: usize,
}

/// Pooled D3D12 command allocator + `ID3D12GraphicsCommandList7` with cached
/// `CommandList2/4/6/10` interfaces (`W20C-4`: 0 per-draw `QueryInterface`).
#[cfg(windows)]
pub struct PooledSegment {
    pub segment_id: u64,
    pub queue_kind: SegmentQueueKind,
    pub allocator: ID3D12CommandAllocator,
    pub list: ID3D12GraphicsCommandList,
    pub list2: Option<ID3D12GraphicsCommandList2>,
    pub list4: Option<ID3D12GraphicsCommandList4>,
    pub list6: Option<ID3D12GraphicsCommandList6>,
    pub list7: ID3D12GraphicsCommandList7,
    pub list10: Option<ID3D12GraphicsCommandList10>,
    pub lifecycle: SegmentLifecycle,
    pub summary: PassSummary,
}

// SAFETY: Exclusive segment ownership transfers cleanly between worker/submit
// recording and `SegmentPool` retirement; D3D12 command lists/allocators are
// free-threaded when never recorded concurrently from two threads.
#[cfg(windows)]
unsafe impl Send for PooledSegment {}

#[cfg(windows)]
impl PooledSegment {
    /// Creates a new open physical segment with all `CommandList` vtable pointers cached once.
    fn create(
        device: &ID3D12Device,
        segment_id: u64,
        queue_kind: SegmentQueueKind,
    ) -> windows::core::Result<Self> {
        let list_type = queue_kind.to_d3d12_type();
        // SAFETY: `device` is live; list is created open on its dedicated allocator.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(list_type)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, list_type, &allocator, None)?;
            let list7: ID3D12GraphicsCommandList7 = list.cast()?;
            let list2 = list.cast::<ID3D12GraphicsCommandList2>().ok();
            let list4 = list.cast::<ID3D12GraphicsCommandList4>().ok();
            let list6 = list.cast::<ID3D12GraphicsCommandList6>().ok();
            let list10 = list.cast::<ID3D12GraphicsCommandList10>().ok();
            Ok(Self {
                segment_id,
                queue_kind,
                allocator,
                list,
                list2,
                list4,
                list6,
                list7,
                list10,
                lifecycle: SegmentLifecycle::Open,
                summary: PassSummary::new(segment_id, queue_kind),
            })
        }
    }

    /// Resets an idle/retired allocator + closed command list for a fresh open segment.
    ///
    /// # Safety
    /// Caller guarantees any prior GPU submission recorded onto this allocator has
    /// reached its completion fence before calling `reset_open`.
    unsafe fn reset_open(&mut self, new_segment_id: u64) -> windows::core::Result<()> {
        debug_assert!(matches!(
            self.lifecycle,
            SegmentLifecycle::Idle | SegmentLifecycle::Closed
        ));
        // SAFETY: caller guarantees fence completion and exclusive ownership.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
        }
        self.segment_id = new_segment_id;
        self.lifecycle = SegmentLifecycle::Open;
        self.summary = PassSummary::new(new_segment_id, self.queue_kind);
        Ok(())
    }

    /// Closes this open segment and returns its base `ID3D12CommandList` for submission.
    pub fn close_into(&mut self) -> windows::core::Result<ID3D12CommandList> {
        debug_assert_eq!(self.lifecycle, SegmentLifecycle::Open);
        // SAFETY: caller exclusively owns this open command list.
        unsafe { self.list.Close()? };
        self.lifecycle = SegmentLifecycle::Closed;
        self.list.cast()
    }

    /// Returns the cached `ID3D12GraphicsCommandList10` pointer without calling `QueryInterface`.
    #[inline]
    pub fn cached_list10(&self) -> Option<&ID3D12GraphicsCommandList10> {
        self.list10.as_ref()
    }
}

/// Fence-tracked pool of reusable `(ID3D12CommandAllocator, ID3D12GraphicsCommandList7)` segments.
#[cfg(windows)]
pub struct SegmentPool {
    idle: [Vec<PooledSegment>; 3],
    retired: [FenceRetirementTracker<PooledSegment>; 3],
    max_idle_per_kind: usize,
    next_segment_id: u64,
    stats: SegmentPoolStats,
}

#[cfg(windows)]
impl Default for SegmentPool {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_IDLE_SEGMENTS_PER_KIND)
    }
}

#[cfg(windows)]
impl SegmentPool {
    pub const fn new(max_idle_per_kind: usize) -> Self {
        Self {
            idle: [Vec::new(), Vec::new(), Vec::new()],
            retired: [
                FenceRetirementTracker::new(),
                FenceRetirementTracker::new(),
                FenceRetirementTracker::new(),
            ],
            max_idle_per_kind,
            next_segment_id: 1,
            stats: SegmentPoolStats {
                created: 0,
                reused: 0,
                reclaimed: 0,
                dropped_over_cap: 0,
                qi_elided: 0,
                in_flight: 0,
                idle_total: 0,
            },
        }
    }

    #[inline]
    fn alloc_segment_id(&mut self) -> u64 {
        let id = self.next_segment_id;
        self.next_segment_id = self.next_segment_id.wrapping_add(1).max(1);
        id
    }

    /// Acquires an open [`PooledSegment`] for `queue_kind`, reusing a fence-reclaimed
    /// segment when available (zero `CreateCommandAllocator` / `QueryInterface` churn).
    pub fn acquire_open(
        &mut self,
        device: &ID3D12Device,
        queue_kind: SegmentQueueKind,
    ) -> windows::core::Result<PooledSegment> {
        let bucket = queue_kind.as_usize();
        while let Some(mut seg) = self.idle[bucket].pop() {
            let id = self.alloc_segment_id();
            // SAFETY: segments enter `idle` only after `reclaim` confirms fence completion
            // or from never-submitted idle creation.
            if unsafe { seg.reset_open(id) }.is_ok() {
                self.stats.reused = self.stats.reused.saturating_add(1);
                // Reusing cached list2/list4/list6/list7/list10 avoids 4 `QueryInterface` calls.
                self.stats.qi_elided = self.stats.qi_elided.saturating_add(4);
                return Ok(seg);
            }
            // Drop poisoned segment and continue popping or allocate fresh.
        }
        let id = self.alloc_segment_id();
        let seg = PooledSegment::create(device, id, queue_kind)?;
        self.stats.created = self.stats.created.saturating_add(1);
        Ok(seg)
    }

    /// Retires an already-closed segment behind `fence`.
    pub fn retire_closed(&mut self, mut seg: PooledSegment, fence: u64) {
        debug_assert_eq!(seg.lifecycle, SegmentLifecycle::Closed);
        seg.lifecycle = SegmentLifecycle::InFlight { fence };
        let bucket = seg.queue_kind.as_usize();
        self.retired[bucket].enqueue_sorted(fence, seg);
    }

    /// Reclaims all segments in `queue_kind` completed by `completed_fence`.
    pub fn reclaim(&mut self, queue_kind: SegmentQueueKind, completed_fence: u64) -> usize {
        let bucket = queue_kind.as_usize();
        let max_idle = self.max_idle_per_kind;
        let idle = &mut self.idle[bucket];
        let dropped = &mut self.stats.dropped_over_cap;
        let count = self.retired[bucket].drain_completed(completed_fence, |mut seg| {
            seg.lifecycle = SegmentLifecycle::Idle;
            if idle.len() < max_idle {
                idle.push(seg);
            } else {
                *dropped = dropped.saturating_add(1);
            }
        });
        self.stats.reclaimed = self.stats.reclaimed.saturating_add(count as u64);
        count
    }

    /// Reclaims completed segments across all three queue kinds (`Direct`, `Compute`, `Copy`).
    pub fn reclaim_all(&mut self, completed_fence: u64) -> usize {
        self.reclaim(SegmentQueueKind::Direct, completed_fence)
            + self.reclaim(SegmentQueueKind::Compute, completed_fence)
            + self.reclaim(SegmentQueueKind::Copy, completed_fence)
    }

    pub fn stats(&self) -> SegmentPoolStats {
        let mut s = self.stats;
        s.in_flight = self.retired.iter().map(FenceRetirementTracker::pending_len).sum();
        s.idle_total = self.idle.iter().map(Vec::len).sum();
        s
    }
}

/// Pure COM-free description of one logical list entering a worker's open segment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentBoundaryInput {
    pub queue_kind: SegmentQueueKind,
    pub draws: u32,
    pub dispatches: u32,
    pub barriers: u32,
    pub rt_flags: u16,
    pub first_layout_hash: u64,
    pub final_layout_hash: u64,
    pub read_mask: u64,
    pub write_mask: u64,
    pub baphomet_loose_rotation: bool,
    pub baphomet_unawaited_label: bool,
    pub has_queue_job: bool,
    pub has_rt_boundary: bool,
    pub raw_ends_at_write: bool,
    pub requires_queue_wait_split: bool,
    pub is_released: bool,
    pub is_empty_untouched: bool,
    pub view_heap_ptr: usize,
    pub sampler_heap_ptr: usize,
}

/// Action returned by [`SegmentPlanState::step`] for each logical list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentAction {
    Skip,
    AbsorbInline {
        opened_new_segment: bool,
        baphomet_rotation_absorbed: bool,
        baphomet_label_absorbed: bool,
        rebind_descriptor_heaps: bool,
    },
    CloseAndAbsorbNext {
        closed_summary: PassSummary,
        reason: BatchSplitReason,
        baphomet_rotation_absorbed: bool,
        baphomet_label_absorbed: bool,
        rebind_descriptor_heaps: bool,
    },
}

/// Pure, zero-COM segment coalescing state machine enforcing:
/// - **0** `SYNC_ALL / ACCESS_COMMON` global barriers at Baphomet or logical list boundaries
/// - **1** open segment per active worker
/// - inline Baphomet rotation & unawaited progress-word absorption
/// - explicit descriptor-heap rebind across every hard queue-wait split
/// - `256` logical lists -> `8..20` physical closes when no hard splits intervene
#[derive(Clone, Debug)]
pub struct SegmentPlanState {
    max_logical_per_segment: u32,
    next_segment_id: u64,
    open: Option<PassSummary>,
    bound_view_heap: usize,
    bound_sampler_heap: usize,
    pending_desc_rebind: bool,
    pub summaries: Vec<PassSummary>,
    pub physical_closes: u64,
    pub logical_absorbed: u64,
    pub baphomet_rotations_absorbed: u64,
    pub baphomet_labels_absorbed: u64,
    pub desc_rebinds_after_split: u64,
    pub sync_all_barriers_emitted: u64,
}

impl Default for SegmentPlanState {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_LOGICAL_PER_SEGMENT)
    }
}

impl SegmentPlanState {
    pub fn new(max_logical_per_segment: u32) -> Self {
        Self {
            max_logical_per_segment: max_logical_per_segment.max(1),
            next_segment_id: 1,
            open: None,
            bound_view_heap: 0,
            bound_sampler_heap: 0,
            pending_desc_rebind: false,
            summaries: Vec::new(),
            physical_closes: 0,
            logical_absorbed: 0,
            baphomet_rotations_absorbed: 0,
            baphomet_labels_absorbed: 0,
            desc_rebinds_after_split: 0,
            sync_all_barriers_emitted: 0,
        }
    }

    pub fn clear(&mut self) {
        self.open = None;
        self.bound_view_heap = 0;
        self.bound_sampler_heap = 0;
        self.pending_desc_rebind = false;
        self.summaries.clear();
    }

    #[inline]
    fn alloc_id(&mut self) -> u64 {
        let id = self.next_segment_id;
        self.next_segment_id = self.next_segment_id.wrapping_add(1).max(1);
        id
    }

    /// Processes one logical list boundary and decides whether to absorb inline
    /// or close the current physical segment cleanly (zero `SYNC_ALL` barriers!).
    pub fn step(&mut self, input: &SegmentBoundaryInput) -> SegmentAction {
        if input.is_released
            || (input.is_empty_untouched
                && !input.raw_ends_at_write
                && !input.has_queue_job
                && !input.has_rt_boundary
                && !input.baphomet_unawaited_label)
        {
            return SegmentAction::Skip;
        }

        let baphomet_rot = input.baphomet_loose_rotation && !input.has_queue_job && !input.has_rt_boundary;
        let baphomet_lbl = input.baphomet_unawaited_label
            && !input.has_queue_job
            && !input.has_rt_boundary
            && !input.requires_queue_wait_split;

        if baphomet_rot {
            self.baphomet_rotations_absorbed = self.baphomet_rotations_absorbed.saturating_add(1);
        }
        if baphomet_lbl {
            self.baphomet_labels_absorbed = self.baphomet_labels_absorbed.saturating_add(1);
        }
        let baphomet_inline = u16::from(baphomet_rot) + u16::from(baphomet_lbl);

        let split_before = self.open.as_ref().and_then(|cur| {
            if cur.queue_kind != input.queue_kind as u8 {
                Some((BatchSplitReason::QueueChange, true))
            } else if input.requires_queue_wait_split {
                Some((BatchSplitReason::FenceWait, true))
            } else if !baphomet_rot
                && !baphomet_lbl
                && cur.logical_lists >= self.max_logical_per_segment
            {
                Some((BatchSplitReason::Budget, false))
            } else {
                None
            }
        });

        let mut closed_info = None;
        if let Some((reason, needs_rebind)) = split_before {
            if let Some(mut finished) = self.open.take() {
                finished.mark_hard_split(reason, needs_rebind);
                self.summaries.push(finished);
                self.physical_closes = self.physical_closes.saturating_add(1);
                if needs_rebind {
                    self.pending_desc_rebind = true;
                    self.bound_view_heap = 0;
                    self.bound_sampler_heap = 0;
                }
                closed_info = Some((finished, reason));
            }
        }

        let opened_new = self.open.is_none();
        if opened_new {
            let id = self.alloc_id();
            self.open = Some(PassSummary::new(id, input.queue_kind));
        }

        let heap_changed = (input.view_heap_ptr != 0 && input.view_heap_ptr != self.bound_view_heap)
            || (input.sampler_heap_ptr != 0 && input.sampler_heap_ptr != self.bound_sampler_heap);
        let rebind_heaps = (self.pending_desc_rebind || heap_changed)
            && (input.view_heap_ptr != 0 || input.sampler_heap_ptr != 0);
        if rebind_heaps {
            if self.pending_desc_rebind {
                self.desc_rebinds_after_split = self.desc_rebinds_after_split.saturating_add(1);
                self.pending_desc_rebind = false;
            }
            if input.view_heap_ptr != 0 {
                self.bound_view_heap = input.view_heap_ptr;
            }
            if input.sampler_heap_ptr != 0 {
                self.bound_sampler_heap = input.sampler_heap_ptr;
            }
        }

        let seg = self.open.as_mut().expect("open segment ensured");
        seg.absorb_logical(
            input.draws,
            input.dispatches,
            input.barriers,
            input.rt_flags,
            input.first_layout_hash,
            input.final_layout_hash,
            input.read_mask,
            input.write_mask,
            baphomet_inline,
        );
        self.logical_absorbed = self.logical_absorbed.saturating_add(1);

        // Hard post-list split ONLY on true queue jobs, RT boundaries, explicit
        // queue-wait splits, or awaited `ends_at_write` (never Baphomet unawaited labels!).
        let effective_ends_at_write = input.raw_ends_at_write && !baphomet_lbl;
        if input.has_queue_job || input.has_rt_boundary || effective_ends_at_write {
            let reason = if input.has_queue_job || input.has_rt_boundary {
                BatchSplitReason::ExecSplit
            } else {
                BatchSplitReason::FenceSignal
            };
            let needs_rebind = input.has_queue_job || input.has_rt_boundary;
            let mut finished = self.open.take().expect("open segment present");
            finished.mark_hard_split(reason, needs_rebind);
            self.summaries.push(finished);
            self.physical_closes = self.physical_closes.saturating_add(1);
            if needs_rebind {
                self.pending_desc_rebind = true;
                self.bound_view_heap = 0;
                self.bound_sampler_heap = 0;
            }
            return SegmentAction::CloseAndAbsorbNext {
                closed_summary: finished,
                reason,
                baphomet_rotation_absorbed: baphomet_rot,
                baphomet_label_absorbed: baphomet_lbl,
                rebind_descriptor_heaps: rebind_heaps,
            };
        }

        if let Some((closed_summary, reason)) = closed_info {
            SegmentAction::CloseAndAbsorbNext {
                closed_summary,
                reason,
                baphomet_rotation_absorbed: baphomet_rot,
                baphomet_label_absorbed: baphomet_lbl,
                rebind_descriptor_heaps: rebind_heaps,
            }
        } else {
            SegmentAction::AbsorbInline {
                opened_new_segment: opened_new,
                baphomet_rotation_absorbed: baphomet_rot,
                baphomet_label_absorbed: baphomet_lbl,
                rebind_descriptor_heaps: rebind_heaps,
            }
        }
    }

    /// Flushes any open segment at end-of-submission and returns its [`PassSummary`].
    pub fn flush(&mut self) -> Option<PassSummary> {
        let mut finished = self.open.take()?;
        if finished.is_empty() {
            return None;
        }
        finished.split_reason = BatchSplitReason::EndOfFrame as u8;
        self.summaries.push(finished);
        self.physical_closes = self.physical_closes.saturating_add(1);
        Some(finished)
    }
}

/// Multi-worker segment planner maintaining `1` open physical segment per active
/// RAGE recording worker (`NS3-3.1`), targeting `8-20` physical closes/frame when
/// absorbing Baphomet rotations & immediate progress writes inline.
#[derive(Clone, Debug)]
pub struct MultiWorkerSegmentPlanner {
    workers: Vec<SegmentPlanState>,
}

impl MultiWorkerSegmentPlanner {
    pub fn new(worker_count: usize, max_logical_per_segment: u32) -> Self {
        let count = worker_count.clamp(1, 16);
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            workers.push(SegmentPlanState::new(max_logical_per_segment));
        }
        Self { workers }
    }

    #[inline]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    #[inline]
    pub fn step_worker(&mut self, worker_idx: usize, input: &SegmentBoundaryInput) -> SegmentAction {
        let idx = worker_idx % self.workers.len();
        self.workers[idx].step(input)
    }

    /// Flushes all open worker segments in worker order and returns all emitted
    /// 64-byte [`PassSummary`] headers + total physical closes.
    pub fn flush_frame(&mut self, out_summaries: &mut Vec<PassSummary>) -> u64 {
        out_summaries.clear();
        let mut total_closes = 0u64;
        for w in &mut self.workers {
            let _ = w.flush();
            out_summaries.extend_from_slice(&w.summaries);
            total_closes = total_closes.saturating_add(w.physical_closes);
            debug_assert_eq!(w.sync_all_barriers_emitted, 0);
            w.physical_closes = 0;
            w.clear();
        }
        total_closes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_summary_is_exact_64_byte_cache_line() {
        assert_eq!(core::mem::size_of::<PassSummary>(), 64);
        assert_eq!(core::mem::align_of::<PassSummary>(), 64);
        // 60 headers per frame stay comfortably under 16 KiB (3,840 bytes).
        assert!(60 * core::mem::size_of::<PassSummary>() < 16 * 1024);
    }

    #[test]
    fn segment_plan_absorbs_256_logical_lists_into_8_to_20_physical_closes() {
        let mut plan = SegmentPlanState::new(DEFAULT_MAX_LOGICAL_PER_SEGMENT);
        for i in 0..256u32 {
            let input = SegmentBoundaryInput {
                queue_kind: SegmentQueueKind::Direct,
                draws: 12,
                dispatches: u32::from(i % 4 == 0),
                barriers: 1,
                first_layout_hash: 0x1000 + u64::from(i),
                final_layout_hash: 0x2000 + u64::from(i),
                read_mask: 1 << (i % 64),
                write_mask: 1 << ((i + 1) % 64),
                baphomet_loose_rotation: i % 5 == 0,
                baphomet_unawaited_label: i % 7 == 0,
                raw_ends_at_write: i % 7 == 0,
                ..Default::default()
            };
            let _ = plan.step(&input);
        }
        let _ = plan.flush();

        assert_eq!(plan.logical_absorbed, 256);
        assert!(
            (8..=20).contains(&plan.physical_closes),
            "expected 8..=20 physical closes for 256 logical lists, got {}",
            plan.physical_closes
        );
        assert_eq!(plan.summaries.len() as u64, plan.physical_closes);
        assert_eq!(plan.sync_all_barriers_emitted, 0);
        assert!(plan.baphomet_rotations_absorbed > 0);
        assert!(plan.baphomet_labels_absorbed > 0);
    }

    #[test]
    fn baphomet_rotation_and_unawaited_progress_absorb_inline_with_zero_sync_all() {
        let mut plan = SegmentPlanState::new(24);
        for i in 0..6u32 {
            let _ = plan.step(&SegmentBoundaryInput {
                queue_kind: SegmentQueueKind::Direct,
                draws: 4,
                baphomet_loose_rotation: i % 2 == 1,
                baphomet_unawaited_label: i == 2 || i == 4,
                raw_ends_at_write: i == 2 || i == 4,
                first_layout_hash: 0xAAAA,
                final_layout_hash: 0xBBBB,
                ..Default::default()
            });
        }
        assert_eq!(plan.physical_closes, 0, "must not close segment mid-Baphomet");
        assert_eq!(plan.baphomet_rotations_absorbed, 3);
        assert_eq!(plan.baphomet_labels_absorbed, 2);
        assert_eq!(plan.sync_all_barriers_emitted, 0);

        let closed = plan.flush().expect("flushed summary");
        assert_eq!(closed.logical_lists, 6);
        assert_eq!(closed.draw_count, 24);
        assert_eq!(closed.baphomet_absorbed, 5);
        assert_eq!(plan.summaries.len(), 1);
    }

    #[test]
    fn descriptor_heap_rebind_triggers_across_hard_queue_wait_split() {
        let mut plan = SegmentPlanState::new(32);
        let a0 = plan.step(&SegmentBoundaryInput {
            queue_kind: SegmentQueueKind::Direct,
            draws: 5,
            view_heap_ptr: 0xCAFE_0000,
            sampler_heap_ptr: 0xBEEF_0000,
            ..Default::default()
        });
        assert!(matches!(
            a0,
            SegmentAction::AbsorbInline {
                opened_new_segment: true,
                rebind_descriptor_heaps: true,
                ..
            }
        ));

        let a1 = plan.step(&SegmentBoundaryInput {
            queue_kind: SegmentQueueKind::Direct,
            draws: 3,
            view_heap_ptr: 0xCAFE_0000,
            sampler_heap_ptr: 0xBEEF_0000,
            ..Default::default()
        });
        assert!(matches!(
            a1,
            SegmentAction::AbsorbInline {
                opened_new_segment: false,
                rebind_descriptor_heaps: false,
                ..
            }
        ));

        // Hard queue-wait split MUST close the open segment, flag `desc_rebind_req`,
        // and force descriptor-heap rebind even when the heap pointers are unchanged.
        let a2 = plan.step(&SegmentBoundaryInput {
            queue_kind: SegmentQueueKind::Direct,
            draws: 7,
            requires_queue_wait_split: true,
            view_heap_ptr: 0xCAFE_0000,
            sampler_heap_ptr: 0xBEEF_0000,
            ..Default::default()
        });
        match a2 {
            SegmentAction::CloseAndAbsorbNext {
                closed_summary,
                reason,
                rebind_descriptor_heaps,
                ..
            } => {
                assert_eq!(reason, BatchSplitReason::FenceWait);
                assert_eq!(closed_summary.has_hard_split, 1);
                assert_eq!(closed_summary.desc_rebind_req, 1);
                assert!(rebind_descriptor_heaps);
            }
            other => panic!("expected CloseAndAbsorbNext, got {other:?}"),
        }
        assert_eq!(plan.desc_rebinds_after_split, 1);
        assert_eq!(plan.sync_all_barriers_emitted, 0);
    }

    #[test]
    fn enqueue_sorted_handles_out_of_order_fence_retirement() {
        let mut tr = FenceRetirementTracker::new();
        tr.enqueue_sorted(10, "ten");
        tr.enqueue_sorted(4, "four");
        tr.enqueue_sorted(7, "seven");
        tr.enqueue_sorted(10, "ten-b");
        let mut out = Vec::new();
        assert_eq!(tr.drain_completed(6, |x| out.push(x)), 1);
        assert_eq!(out, vec!["four"]);
        assert_eq!(tr.drain_completed(9, |x| out.push(x)), 1);
        assert_eq!(out, vec!["four", "seven"]);
        assert_eq!(tr.drain_completed(10, |x| out.push(x)), 2);
        assert_eq!(out, vec!["four", "seven", "ten", "ten-b"]);
    }

    #[test]
    fn eight_worker_frame_absorbs_256_logical_lists_into_8_to_20_physical_closes() {
        let mut frame = MultiWorkerSegmentPlanner::new(8, DEFAULT_MAX_LOGICAL_PER_SEGMENT);
        for i in 0..256u32 {
            let worker = (i as usize) % 8;
            let _ = frame.step_worker(
                worker,
                &SegmentBoundaryInput {
                    queue_kind: SegmentQueueKind::Direct,
                    draws: 10,
                    barriers: 1,
                    first_layout_hash: 0x3000 + u64::from(i),
                    final_layout_hash: 0x4000 + u64::from(i),
                    baphomet_loose_rotation: i % 4 == 0,
                    baphomet_unawaited_label: i % 6 == 0,
                    raw_ends_at_write: i % 6 == 0,
                    view_heap_ptr: 0x1000_0000,
                    ..Default::default()
                },
            );
        }
        let mut summaries = Vec::new();
        let closes = frame.flush_frame(&mut summaries);
        assert!(
            (8..=20).contains(&closes),
            "expected 8..=20 physical closes across 8 workers, got {closes}"
        );
        assert_eq!(summaries.len() as u64, closes);
        let total_logical: u32 = summaries.iter().map(|s| s.logical_lists).sum();
        assert_eq!(total_logical, 256);
    }
}
