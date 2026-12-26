//! Pure, zero-global-lock `PodExecPlan` / `ListBatchPlan` batch coalescer and
//! FIFO fence-retirement planner (`FN2-ARC.2`).

use std::collections::VecDeque;

use larp_rendergraph::trace::{BcpodError, IrCmd, IrStream, SyncKind};

/// Tuning knobs for coalescing logical streams into `8-16` physical batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameBatchConfig {
    pub target_min_batches: usize,
    pub target_max_batches: usize,
    pub min_ops_for_split: u32,
    pub min_weight_for_split: u64,
    /// `0` means auto-derive budget from total frame weight / target batches.
    pub max_weight_per_batch: u64,
}

impl Default for FrameBatchConfig {
    fn default() -> Self {
        Self {
            target_min_batches: 8,
            target_max_batches: 16,
            min_ops_for_split: 16,
            min_weight_for_split: 32,
            max_weight_per_batch: 0,
        }
    }
}

/// Reason a [`CompiledBatch`] was closed.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchSplitReason {
    None = 0,
    QueueChange = 1,
    FenceWait = 2,
    FenceSignal = 3,
    Present = 4,
    UavFlush = 5,
    Budget = 6,
    EndOfFrame = 7,
    ExecSplit = 8,
}

/// Contiguous byte range of opcodes inside one stream chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchSpan {
    pub stream_idx: u32,
    pub chunk_idx: u32,
    pub byte_start: u32,
    pub byte_end: u32,
    pub op_start: u32,
    pub op_count: u32,
}

/// One physical D3D12 command-list batch produced by [`ListBatchPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompiledBatch {
    pub batch_index: u32,
    pub queue_id: u32,
    pub span_start: u32,
    pub span_len: u32,
    pub op_count: u32,
    pub draw_count: u32,
    pub dispatch_count: u32,
    pub copy_count: u32,
    pub barrier_count: u32,
    pub rt_build_count: u32,
    pub weight: u64,
    pub wait_fence: Option<u64>,
    pub signal_fence: Option<u64>,
    pub ends_with_present: bool,
    pub split_reason: BatchSplitReason,
}

/// Summary telemetry for one batch-planning pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CompileStats {
    pub input_streams: usize,
    pub input_ops: u64,
    pub output_batches: usize,
    pub coalesced_stream_joins: u64,
    pub sync_splits: u64,
    pub budget_splits: u64,
    pub total_weight: u64,
}

/// Pure op class tracked in [`CompiledBatch`] counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecOpClass {
    Draw,
    Dispatch,
    Copy,
    Barrier,
    RtBuild,
    StateOrMeta,
}

/// Pure COM-free descriptor of one recorded op fed into [`compile_list_batches`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecOpDesc {
    pub stream_idx: u32,
    pub queue_id: u32,
    pub chunk_idx: u32,
    pub byte_start: u32,
    pub byte_end: u32,
    pub op_index: u32,
    pub class: ExecOpClass,
    pub weight: u64,
    pub pre_wait_fence: Option<u64>,
    pub pre_sync_flag: bool,
    pub post_split: BatchSplitReason,
    pub signal_fence: Option<u64>,
    pub ends_with_present: bool,
}

/// Reusable compiled batch plan with flat span storage (zero per-batch `Vec`).
#[derive(Debug, Clone, Default)]
pub struct ListBatchPlan {
    pub batches: Vec<CompiledBatch>,
    pub spans: Vec<BatchSpan>,
    pub stats: CompileStats,
}

impl ListBatchPlan {
    pub fn clear(&mut self) {
        self.batches.clear();
        self.spans.clear();
        self.stats = CompileStats::default();
    }

    #[inline(always)]
    pub fn batches(&self) -> &[CompiledBatch] {
        &self.batches
    }

    #[inline(always)]
    pub fn batch_spans(&self, batch: &CompiledBatch) -> &[BatchSpan] {
        let start = batch.span_start as usize;
        let end = start + batch.span_len as usize;
        &self.spans[start..end]
    }

    #[inline(always)]
    pub fn stats(&self) -> CompileStats {
        self.stats
    }
}

/// Convenience alias for `larp-d3d12-exec`'s compiled POD execution plan.
pub type PodExecPlan = ListBatchPlan;

/// Coalesces `ops` (in exact submit order) into minimal physical batches inside `out`,
/// preserving queue transitions, fence waits/signals, presents, UAV flushes, and
/// `ExecSplit` boundaries.
pub fn compile_list_batches(
    config: FrameBatchConfig,
    input_streams: usize,
    total_ops: u64,
    total_weight: u64,
    ops: impl IntoIterator<Item = ExecOpDesc>,
    out: &mut ListBatchPlan,
) {
    out.clear();
    out.stats.input_streams = input_streams;
    out.stats.input_ops = total_ops;
    out.stats.total_weight = total_weight;
    if input_streams == 0 || total_ops == 0 {
        return;
    }

    let min_b = config.target_min_batches.max(1);
    let max_b = config.target_max_batches.max(min_b);
    let target_b = ((min_b + max_b) / 2).clamp(1, total_ops as usize);
    let explicit_budget = config.max_weight_per_batch > 0;
    let batch_budget = if explicit_budget {
        config.max_weight_per_batch
    } else if total_ops < u64::from(config.min_ops_for_split)
        || total_weight < config.min_weight_for_split
    {
        u64::MAX
    } else {
        total_weight.div_ceil(target_b as u64).max(1)
    };

    let mut cur: Option<CompiledBatch> = None;
    let mut open_span: Option<BatchSpan> = None;
    let mut last_stream_in_batch: Option<u32> = None;
    let mut last_stream_seen: Option<u32> = None;
    let mut soft_splits_used = 0usize;

    let flush_span =
        |cur: &mut CompiledBatch, open_span: &mut Option<BatchSpan>, spans: &mut Vec<BatchSpan>| {
            if let Some(span) = open_span.take() {
                spans.push(span);
                cur.span_len += 1;
            }
        };

    let flush_batch = |cur: &mut Option<CompiledBatch>,
                       open_span: &mut Option<BatchSpan>,
                       last_stream: &mut Option<u32>,
                       out: &mut ListBatchPlan,
                       reason: BatchSplitReason| {
        if let Some(mut batch) = cur.take() {
            flush_span(&mut batch, open_span, &mut out.spans);
            if batch.op_count > 0
                || batch.wait_fence.is_some()
                || batch.signal_fence.is_some()
                || batch.ends_with_present
            {
                batch.batch_index = out.batches.len() as u32;
                batch.split_reason = reason;
                match reason {
                    BatchSplitReason::QueueChange
                    | BatchSplitReason::FenceWait
                    | BatchSplitReason::FenceSignal
                    | BatchSplitReason::Present
                    | BatchSplitReason::UavFlush
                    | BatchSplitReason::ExecSplit => out.stats.sync_splits += 1,
                    BatchSplitReason::Budget => out.stats.budget_splits += 1,
                    BatchSplitReason::None | BatchSplitReason::EndOfFrame => {}
                }
                out.batches.push(batch);
            }
        }
        *last_stream = None;
    };

    fn ensure_batch(
        cur: &mut Option<CompiledBatch>,
        spans_len: usize,
        queue_id: u32,
    ) -> &mut CompiledBatch {
        cur.get_or_insert(CompiledBatch {
            batch_index: 0,
            queue_id,
            span_start: spans_len as u32,
            span_len: 0,
            op_count: 0,
            draw_count: 0,
            dispatch_count: 0,
            copy_count: 0,
            barrier_count: 0,
            rt_build_count: 0,
            weight: 0,
            wait_fence: None,
            signal_fence: None,
            ends_with_present: false,
            split_reason: BatchSplitReason::None,
        })
    }

    for op in ops {
        if last_stream_seen != Some(op.stream_idx) {
            if let Some(batch) = cur.as_ref()
                && batch.queue_id != op.queue_id
            {
                flush_batch(
                    &mut cur,
                    &mut open_span,
                    &mut last_stream_in_batch,
                    out,
                    BatchSplitReason::QueueChange,
                );
            }
            last_stream_seen = Some(op.stream_idx);
        }

        if let Some(wait_val) = op.pre_wait_fence {
            if cur
                .as_ref()
                .is_some_and(|b| b.op_count > 0 || b.wait_fence.is_some())
            {
                flush_batch(
                    &mut cur,
                    &mut open_span,
                    &mut last_stream_in_batch,
                    out,
                    BatchSplitReason::FenceWait,
                );
            }
            let batch = ensure_batch(&mut cur, out.spans.len(), op.queue_id);
            batch.wait_fence = Some(wait_val);
        } else if op.pre_sync_flag && cur.as_ref().is_some_and(|b| b.op_count > 0) {
            flush_batch(
                &mut cur,
                &mut open_span,
                &mut last_stream_in_batch,
                out,
                BatchSplitReason::FenceWait,
            );
        } else if cur.as_ref().is_some_and(|batch| {
            batch.op_count > 0
                && batch.weight >= batch_budget
                && (explicit_budget || soft_splits_used + 1 < max_b)
                && op.weight > 0
        }) {
            flush_batch(
                &mut cur,
                &mut open_span,
                &mut last_stream_in_batch,
                out,
                BatchSplitReason::Budget,
            );
            soft_splits_used += 1;
        }

        let batch = ensure_batch(&mut cur, out.spans.len(), op.queue_id);
        if let Some(prev_s) = last_stream_in_batch
            && prev_s != op.stream_idx
        {
            out.stats.coalesced_stream_joins += 1;
        }
        last_stream_in_batch = Some(op.stream_idx);

        let extended = match open_span.as_mut() {
            Some(span)
                if span.stream_idx == op.stream_idx
                    && span.chunk_idx == op.chunk_idx
                    && span.byte_end == op.byte_start =>
            {
                span.byte_end = op.byte_end;
                span.op_count += 1;
                true
            }
            _ => false,
        };
        if !extended {
            flush_span(batch, &mut open_span, &mut out.spans);
            open_span = Some(BatchSpan {
                stream_idx: op.stream_idx,
                chunk_idx: op.chunk_idx,
                byte_start: op.byte_start,
                byte_end: op.byte_end,
                op_start: op.op_index,
                op_count: 1,
            });
        }

        batch.op_count += 1;
        batch.weight += op.weight;
        match op.class {
            ExecOpClass::Draw => batch.draw_count += 1,
            ExecOpClass::Dispatch => batch.dispatch_count += 1,
            ExecOpClass::Copy => batch.copy_count += 1,
            ExecOpClass::Barrier => batch.barrier_count += 1,
            ExecOpClass::RtBuild => batch.rt_build_count += 1,
            ExecOpClass::StateOrMeta => {}
        }

        if let Some(sig) = op.signal_fence {
            batch.signal_fence = Some(sig);
        }
        if op.ends_with_present {
            batch.ends_with_present = true;
        }
        if op.post_split != BatchSplitReason::None {
            flush_batch(
                &mut cur,
                &mut open_span,
                &mut last_stream_in_batch,
                out,
                op.post_split,
            );
        }
    }

    if cur.is_some() {
        flush_batch(
            &mut cur,
            &mut open_span,
            &mut last_stream_in_batch,
            out,
            BatchSplitReason::EndOfFrame,
        );
    }
    out.stats.output_batches = out.batches.len();
}

/// Plans physical command-list batches directly from canonical `larp_rendergraph::trace::IrStream`s.
pub fn plan_ir_streams(
    config: FrameBatchConfig,
    streams: &[IrStream],
) -> Result<PodExecPlan, BcpodError> {
    let mut ops = Vec::new();
    let mut total_weight = 0u64;
    for (s_idx, stream) in streams.iter().enumerate() {
        let cmds = stream.decode_all()?;
        for (op_idx, cmd) in cmds.iter().enumerate() {
            let (class, weight) = match cmd {
                IrCmd::DrawInstanced(_)
                | IrCmd::DrawIndexedInstanced(_)
                | IrCmd::DispatchMesh(_)
                | IrCmd::ExecuteIndirect(_) => (ExecOpClass::Draw, 1),
                IrCmd::Dispatch(_) => (ExecOpClass::Dispatch, 2),
                IrCmd::CopyBufferRegion { .. }
                | IrCmd::CopyTextureRegion(_)
                | IrCmd::CopyResource { .. }
                | IrCmd::DiscardResource { .. }
                | IrCmd::Resolve(_) => (ExecOpClass::Copy, 1),
                IrCmd::EnhancedGlobalBarrier(_)
                | IrCmd::EnhancedBufferBarrier(_)
                | IrCmd::EnhancedTextureBarrier(_) => (ExecOpClass::Barrier, 1),
                IrCmd::RtBuild(_) => (ExecOpClass::RtBuild, 16),
                IrCmd::BindRootTable { .. }
                | IrCmd::BindRootCbv { .. }
                | IrCmd::BindRootSrv { .. }
                | IrCmd::BindRootUav { .. }
                | IrCmd::SetRootConstants { .. } => (ExecOpClass::StateOrMeta, 1),
                _ => (ExecOpClass::StateOrMeta, 0),
            };
            let (pre_wait_fence, post_split, signal_fence, ends_with_present) = match cmd {
                IrCmd::SyncBoundary { fence_value, kind: SyncKind::FenceWait, .. } => {
                    (Some(*fence_value), BatchSplitReason::None, None, false)
                }
                IrCmd::SyncBoundary { fence_value, kind: SyncKind::FenceSignal, .. } => {
                    (None, BatchSplitReason::FenceSignal, Some(*fence_value), false)
                }
                IrCmd::SyncBoundary { kind: SyncKind::Present, .. } => {
                    (None, BatchSplitReason::Present, None, true)
                }
                IrCmd::SyncBoundary { kind: SyncKind::UavFlush, .. } => {
                    (None, BatchSplitReason::UavFlush, None, false)
                }
                IrCmd::SyncBoundary { kind: SyncKind::ExecSplit, .. } => {
                    (None, BatchSplitReason::ExecSplit, None, false)
                }
                _ => (None, BatchSplitReason::None, None, false),
            };
            total_weight += weight;
            ops.push(ExecOpDesc {
                stream_idx: s_idx as u32,
                queue_id: stream.queue_id,
                chunk_idx: 0,
                byte_start: op_idx as u32,
                byte_end: op_idx as u32 + 1,
                op_index: op_idx as u32,
                class,
                weight,
                pre_wait_fence,
                pre_sync_flag: false,
                post_split,
                signal_fence,
                ends_with_present,
            });
        }
    }
    let mut plan = PodExecPlan::default();
    let total_ops = ops.len() as u64;
    compile_list_batches(config, streams.len(), total_ops, total_weight, ops, &mut plan);
    Ok(plan)
}

/// Pure, lock-free FIFO fence-retirement tracker for submitted command lists and resources.
#[derive(Debug, Default)]
pub struct FenceRetirementTracker<T> {
    pending: VecDeque<(u64, T)>,
    retired_count: u64,
}

impl<T> FenceRetirementTracker<T> {
    pub const fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            retired_count: 0,
        }
    }

    pub fn enqueue(&mut self, fence: u64, item: T) {
        self.pending.push_back((fence, item));
    }

    /// Inserts `(fence, item)` keeping `pending` sorted in ascending fence order
    /// (`O(1)` fast path when submissions arrive in order; binary-search insert on
    /// rare out-of-order enqueue so retirement never stalls behind a higher fence).
    pub fn enqueue_sorted(&mut self, fence: u64, item: T) {
        if self.pending.back().is_none_or(|&(last, _)| last <= fence) {
            self.pending.push_back((fence, item));
            return;
        }
        let idx = self.pending.partition_point(|&(f, _)| f <= fence);
        self.pending.insert(idx, (fence, item));
    }

    pub fn drain_completed(&mut self, completed_fence: u64, mut on_retire: impl FnMut(T)) -> usize {
        let mut count = 0usize;
        while let Some(&(fence, _)) = self.pending.front() {
            if fence > completed_fence {
                break;
            }
            if let Some((_, item)) = self.pending.pop_front() {
                on_retire(item);
                count += 1;
                self.retired_count += 1;
            }
        }
        count
    }

    #[inline]
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    #[inline]
    pub fn retired_total(&self) -> u64 {
        self.retired_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use larp_rendergraph::trace::{DispatchArgsIr, DrawArgsIr};

    #[test]
    fn ir_streams_coalesce_across_same_queue_and_split_on_sync_boundaries() {
        let mut s0 = IrStream::new(0, 0, 1);
        s0.push(&IrCmd::DrawInstanced(DrawArgsIr { count: 3, instance_count: 1, ..Default::default() }));
        let mut s1 = IrStream::new(1, 0, 1);
        s1.push(&IrCmd::DrawInstanced(DrawArgsIr { count: 6, instance_count: 1, ..Default::default() }));
        s1.push(&IrCmd::SyncBoundary { fence_value: 7, queue_id: 0, kind: SyncKind::FenceSignal });
        let mut s2 = IrStream::new(2, 1, 1);
        s2.push(&IrCmd::Dispatch(DispatchArgsIr { groups_x: 4, groups_y: 1, groups_z: 1, ..Default::default() }));
        let mut s3 = IrStream::new(3, 0, 1);
        s3.push(&IrCmd::SyncBoundary { fence_value: 7, queue_id: 0, kind: SyncKind::FenceWait });
        s3.push(&IrCmd::SyncBoundary { fence_value: 8, queue_id: 0, kind: SyncKind::Present });

        let plan = plan_ir_streams(FrameBatchConfig::default(), &[s0, s1, s2, s3]).unwrap();
        assert_eq!(plan.batches().len(), 3);
        assert_eq!(plan.stats().coalesced_stream_joins, 1);
        assert_eq!(plan.batches()[0].signal_fence, Some(7));
        assert_eq!(plan.batches()[0].split_reason, BatchSplitReason::FenceSignal);
        assert_eq!(plan.batches()[1].queue_id, 1);
        assert_eq!(plan.batches()[2].wait_fence, Some(7));
        assert!(plan.batches()[2].ends_with_present);
    }

    #[test]
    fn fence_retirement_tracker_drains_in_fifo_order() {
        let mut tr = FenceRetirementTracker::new();
        tr.enqueue(5, "list-a");
        tr.enqueue(8, "list-b");
        tr.enqueue(12, "list-c");
        let mut out = Vec::new();
        assert_eq!(tr.drain_completed(4, |x| out.push(x)), 0);
        assert_eq!(tr.drain_completed(8, |x| out.push(x)), 2);
        assert_eq!(out, vec!["list-a", "list-b"]);
        assert_eq!(tr.pending_len(), 1);
        assert_eq!(tr.retired_total(), 2);
    }
}
