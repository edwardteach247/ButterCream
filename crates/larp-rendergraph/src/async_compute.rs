//! Async `COMPUTE` window planner with fence-overhead cost-model gate.
//!
//! Identifies contiguous compute subgraphs that have zero RAW/WAR/WAW or layout
//! conflicts against concurrent graphics work, emits explicit `SignalFence` /
//! `WaitFence` edges for `D3D12_COMMAND_LIST_TYPE_COMPUTE`, and leaves tiny
//! `<min_dispatches` or fence-dominated windows on `DIRECT` to avoid `ngfx` bubbles.

use crate::cluster::passes_have_dependency;
use crate::types::{AsyncComputeWindow, FenceOp, PassKind, PassNode, ScheduledPass};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsyncCostModel {
    /// Minimum total compute dispatches in a window before offloading off `DIRECT`.
    pub min_dispatches: u32,
    /// Minimum estimated GPU duration (microseconds) to amortize fork/join fence cost.
    pub min_window_gpu_us: u32,
    /// Estimated round-trip cross-queue fork+join fence overhead (microseconds).
    pub fence_overhead_us: u32,
    /// When `true`, allows pure-`COMPUTE` micro-submissions (e.g. `subrender_beside`
    /// `0x5C43` compute lists, `CS_UpdateParticles`, RT BLAS builds, `gpu_decomp`)
    /// that overlap concurrent in-flight `GRAPHICS` submissions across queue submits
    /// to form verified [`AsyncComputeWindow`]s even when zero `Graphics` passes
    /// sit inside the same micro-submit (`NS3-3.2`).
    pub allow_cross_submit_overlap: bool,
}

impl Default for AsyncCostModel {
    fn default() -> Self {
        Self {
            min_dispatches: 3,
            min_window_gpu_us: 120,
            fence_overhead_us: 45,
            allow_cross_submit_overlap: false,
        }
    }
}

/// True for proven disjoint heavy compute passes (`CS_UpdateParticles`, RT BLAS
/// builds, `gpu_decomp`, and `subrender_beside` `0x5C43` non-lighting compute work)
/// eligible for `D3D12_COMMAND_LIST_TYPE_COMPUTE` async windows (`NS3-3.2`).
#[inline]
fn is_proven_heavy_async_pass(name: &str) -> bool {
    name.contains("UpdateParticles")
        || name.contains("BLAS")
        || name.contains("RtBuild")
        || name.contains("GpuDecomp")
        || name.contains("gpu_decomp")
        || name.contains("BesideAsync")
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AsyncPlanStats {
    pub windows: Vec<AsyncComputeWindow>,
    pub async_compute_passes: usize,
    pub blocked_cost_model: usize,
    pub blocked_dependency: usize,
}

/// Identifies legal async-compute windows in `scheduled`, updates queue/fence edges
/// in place, and returns all planned windows and cost-model / dependency rejections.
pub(crate) fn plan_async_compute_windows(
    passes: &[PassNode],
    order: &[usize],
    scheduled: &mut [ScheduledPass],
    cost: AsyncCostModel,
) -> AsyncPlanStats {
    let n = scheduled.len();
    let mut stats = AsyncPlanStats::default();
    if n == 0 || (n < 2 && !cost.allow_cross_submit_overlap) {
        return stats;
    }

    let has_any_graphics = order
        .iter()
        .any(|&idx| passes[idx].kind == PassKind::Graphics);
    let mut next_fence_id = 1u32;
    let mut i = 0usize;
    while i < n {
        let p_i = &passes[order[i]];
        if p_i.kind != PassKind::Compute || !p_i.allow_async || p_i.has_global_barrier {
            i += 1;
            continue;
        }
        // Gather maximal contiguous run of async-eligible compute passes.
        let start = i;
        while i < n {
            let p = &passes[order[i]];
            if p.kind == PassKind::Compute && p.allow_async && !p.has_global_barrier {
                i += 1;
            } else {
                break;
            }
        }
        let end = i - 1;

        // Check for an adjacent independent graphics region after (or before) this
        // compute run to overlap against. When `allow_cross_submit_overlap` is set
        // and the micro-submission contains zero `Graphics` passes (pure `COMPUTE`
        // queue work overlapping concurrent in-flight `GRAPHICS` submissions),
        // treat `[start..=end]` as a verified cross-submit async compute window.
        let (ov_start, ov_end, cross_submit) =
            match find_independent_graphics_overlap(passes, order, start, end) {
                Some((s, e)) => (s, e, false),
                None if cost.allow_cross_submit_overlap && !has_any_graphics => {
                    (start, end, true)
                }
                None => {
                    stats.blocked_dependency += end - start + 1;
                    continue;
                }
            };

        let dispatch_count: u32 = (start..=end)
            .map(|s| passes[order[s]].dispatch_count)
            .sum();
        let estimated_gpu_us: u32 = (start..=end)
            .map(|s| passes[order[s]].estimated_gpu_us)
            .sum();
        let has_proven_heavy = (start..=end)
            .any(|s| is_proven_heavy_async_pass(&passes[order[s]].name));
        let gfx_overlap_us: u32 = if cross_submit {
            estimated_gpu_us
        } else {
            (ov_start..=ov_end)
                .map(|s| passes[order[s]].estimated_gpu_us)
                .sum()
        };
        let expected_overlap_us = estimated_gpu_us.min(gfx_overlap_us);
        let eff_min_dispatches = if has_proven_heavy {
            1
        } else {
            cost.min_dispatches
        };

        // Cost-model gate: keep tiny or fence-dominated compute windows on `DIRECT`.
        if dispatch_count < eff_min_dispatches
            || estimated_gpu_us < cost.min_window_gpu_us
            || (!cross_submit && expected_overlap_us <= cost.fence_overhead_us)
        {
            stats.blocked_cost_model += end - start + 1;
            continue;
        }

        let window_id = stats.windows.len() as u32;
        let fork_fence_id = next_fence_id;
        let join_fence_id = next_fence_id + 1;
        next_fence_id += 2;
        let is_backward = !cross_submit && ov_end < start;

        // Fork edge (only emitted for intra-submit graphics<->compute windows;
        // cross-submit windows synchronize via Host::order queue fences).
        if !cross_submit {
            let fork_signal_slot = if is_backward {
                ov_start.checked_sub(1)
            } else {
                start.checked_sub(1)
            };
            if let Some(sig_slot) = fork_signal_slot {
                scheduled[sig_slot].post_fences.push(FenceOp {
                    fence_id: fork_fence_id,
                    signal_queue: scheduled[sig_slot].queue,
                    wait_queue: PassKind::Compute,
                    is_signal: true,
                });
                scheduled[start].pre_fences.push(FenceOp {
                    fence_id: fork_fence_id,
                    signal_queue: scheduled[sig_slot].queue,
                    wait_queue: PassKind::Compute,
                    is_signal: false,
                });
            }
        }

        for slot in &mut scheduled[start..=end] {
            slot.queue = PassKind::Compute;
            slot.async_window = Some(window_id);
        }

        // Join edge for intra-submit windows: last compute pass signals; first pass
        // AFTER the overlapped region waits so compute genuinely overlaps graphics!
        if !cross_submit {
            let join_wait_slot = if is_backward {
                end + 1
            } else {
                (ov_end + 1).min(n - 1)
            };
            if join_wait_slot < n && join_wait_slot > end {
                scheduled[end].post_fences.push(FenceOp {
                    fence_id: join_fence_id,
                    signal_queue: PassKind::Compute,
                    wait_queue: PassKind::Graphics,
                    is_signal: true,
                });
                scheduled[join_wait_slot].pre_fences.push(FenceOp {
                    fence_id: join_fence_id,
                    signal_queue: PassKind::Compute,
                    wait_queue: PassKind::Graphics,
                    is_signal: false,
                });
            }
        }

        stats.async_compute_passes += end - start + 1;
        stats.windows.push(AsyncComputeWindow {
            window_id,
            fork_fence_id,
            join_fence_id,
            first_slot: start,
            last_slot: end,
            overlap_start: ov_start,
            overlap_end: ov_end,
            dispatch_count,
            estimated_gpu_us,
        });
    }

    stats
}

fn find_independent_graphics_overlap(
    passes: &[PassNode],
    order: &[usize],
    start: usize,
    end: usize,
) -> Option<(usize, usize)> {
    const MAX_BACKWARD_OVERLAP_PASSES: usize = 4;
    let n = order.len();
    let compute_gpu_us: u32 = (start..=end)
        .map(|s| passes[order[s]].estimated_gpu_us)
        .sum();
    // Prefer overlapping forward with subsequent independent Graphics passes.
    let mut ov_end = None;
    let mut fwd_us = 0u32;
    for g in (end + 1)..n {
        let gp = &passes[order[g]];
        if gp.kind != PassKind::Graphics || gp.has_global_barrier {
            break;
        }
        let conflicts = (start..=end).any(|c| passes_have_dependency(&passes[order[c]], gp));
        if conflicts {
            break;
        }
        ov_end = Some(g);
        fwd_us = fwd_us.saturating_add(gp.estimated_gpu_us);
        if compute_gpu_us > 0 && fwd_us >= compute_gpu_us {
            break;
        }
    }
    if let Some(last) = ov_end {
        return Some((end + 1, last));
    }
    // Otherwise check immediately preceding independent Graphics passes when a
    // trailing join waiter slot exists (`end + 1 < n`), enabling overlap even after
    // `cluster_passes` places Graphics first. Cap the backward span so a small
    // compute window never widens unrelated transient RT alias lifetimes frame-wide.
    if end + 1 < n && start > 0 {
        let mut ov_start = None;
        let mut back_us = 0u32;
        let mut back_count = 0usize;
        for g in (0..start).rev() {
            let gp = &passes[order[g]];
            if gp.kind != PassKind::Graphics || gp.has_global_barrier {
                break;
            }
            let conflicts = (start..=end).any(|c| passes_have_dependency(&passes[order[c]], gp));
            if conflicts {
                break;
            }
            ov_start = Some(g);
            back_count += 1;
            back_us = back_us.saturating_add(gp.estimated_gpu_us);
            if back_count >= MAX_BACKWARD_OVERLAP_PASSES
                || (compute_gpu_us > 0 && back_us >= compute_gpu_us)
            {
                break;
            }
        }
        if let Some(first) = ov_start {
            return Some((first, start - 1));
        }
    }
    None
}
