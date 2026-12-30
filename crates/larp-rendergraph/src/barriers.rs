//! Global Enhanced Barrier & `SYNC_SPLIT` solver with strict RAR elision
//! backed by flat `Vec` + [`FlatIdMap`] arenas (`0` `BTreeMap` allocations).
//!
//! Guarantees:
//! - Preserves ALL RAW, WAR, and WAW hazards.
//! - NEVER rewrites WAR `access_before` to `ACCESS_NO_ACCESS` (avoiding NVIDIA
//!   auto-exposure blowout).
//! - Eliminates redundant same-layout pure read-to-read transitions.
//! - Hoists valid `SYNC_SPLIT` Begin/End pairs across independent intermediate
//!   passes whenever zero intervening passes touch an overlapping resource range.

use crate::arena::{FlatIdMap, ResourceArena};
use crate::types::{
    BarrierOp, BufferBarrierOp, ByteRange, PassNode, ResourceId, ResourceKind, ResourceLayout,
    ResourceRange, ScheduledPass, SubresourceRange, TextureBarrierOp, access, sync,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResourceState {
    initialized: bool,
    layout: ResourceLayout,
    last_write_sync: u32,
    last_write_access: u32,
    last_write_range: Option<ResourceRange>,
    last_read_sync: u32,
    last_read_access: u32,
    last_touch_slot: Option<usize>,
    last_write_slot: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct SplitCandidate {
    producer_slot: usize,
    consumer_slot: usize,
    barrier_idx: usize,
    resource: ResourceId,
    range: SubresourceRange,
    begin: TextureBarrierOp,
    end: TextureBarrierOp,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BarrierSolveStats {
    pub raw_barriers: usize,
    pub emitted_barriers: usize,
    pub rar_elided: usize,
    pub wfi_disjoint_elided: usize,
    pub sync_splits_hoisted: usize,
}

/// Reusable scratch allocations for [`solve_barriers_with_scratch`].
#[derive(Default)]
pub(crate) struct BarrierScratch {
    pass_by_id: FlatIdMap<usize>,
    state: FlatIdMap<ResourceState>,
    split_candidates: Vec<SplitCandidate>,
    active_splits: Vec<(usize, usize, ResourceId, SubresourceRange)>,
}

impl BarrierScratch {
    fn reset(&mut self) {
        self.pass_by_id.clear();
        self.state.clear();
        self.split_candidates.clear();
        self.active_splits.clear();
    }

    fn trim_oversized(&mut self) {
        self.pass_by_id.clear();
        self.pass_by_id.trim_if_oversized(1024, 64);
        self.state.clear();
        self.state.trim_if_oversized(1024, 64);
        self.split_candidates.clear();
        if self.split_candidates.capacity() > 512 {
            self.split_candidates.shrink_to(128);
        }
        self.active_splits.clear();
        if self.active_splits.capacity() > 256 {
            self.active_splits.shrink_to(64);
        }
    }
}

/// Solves minimal Enhanced Barriers across `scheduled` (in final execution order)
/// and hoists eligible `SYNC_SPLIT` pairs across non-conflicting intermediate passes.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn solve_barriers(
    resources: &ResourceArena,
    passes: &[PassNode],
    scheduled: &mut [ScheduledPass],
    enable_sync_split: bool,
) -> BarrierSolveStats {
    let mut scratch = BarrierScratch::default();
    solve_barriers_with_scratch(resources, passes, scheduled, enable_sync_split, &mut scratch)
}

pub(crate) fn solve_barriers_with_scratch(
    resources: &ResourceArena,
    passes: &[PassNode],
    scheduled: &mut [ScheduledPass],
    enable_sync_split: bool,
    scratch: &mut BarrierScratch,
) -> BarrierSolveStats {
    scratch.reset();
    let pass_by_id = &mut scratch.pass_by_id;
    for (idx, p) in passes.iter().enumerate() {
        pass_by_id.insert(p.id.0, idx);
    }
    let state = &mut scratch.state;
    for (id, desc) in resources.iter() {
        state.insert(
            id.0,
            ResourceState {
                initialized: desc.initially_initialized,
                layout: desc.initial_layout,
                last_write_sync: sync::NONE,
                last_write_access: access::COMMON,
                last_write_range: None,
                last_read_sync: sync::NONE,
                last_read_access: access::COMMON,
                last_touch_slot: None,
                last_write_slot: None,
            },
        );
    }

    let mut stats = BarrierSolveStats::default();
    let split_candidates = &mut scratch.split_candidates;

    for slot in 0..scheduled.len() {
        let pass_id = scheduled[slot].pass_id;
        let Some(&pass_idx) = pass_by_id.get(pass_id.0) else {
            continue;
        };
        let pass = &passes[pass_idx];

        // Process reads first, then writes (if a pass both reads and writes the same
        // resource, write barrier semantics must dominate the resulting state).
        for usage in &pass.reads {
            let Some(st) = state.get_mut(usage.resource.0) else {
                continue;
            };
            let Some(desc) = resources.get(&usage.resource) else {
                continue;
            };
            stats.raw_barriers += 1;
            let same_layout = desc.kind == ResourceKind::Buffer || st.layout == usage.layout;
            // W22A-12(b) (02-larpcity #1411): preserve explicit `SYNC_NONE` waits on
            // pooled-alias textures/buffers (`alias_space != 0`); never elide them away.
            let is_pooled_alias = usage.alias_space != 0;
            let write_overlaps = st
                .last_write_range
                .is_none_or(|prev| prev.overlaps(usage.range));
            let has_pending_write = st.last_write_sync != sync::NONE && (is_pooled_alias || write_overlaps);
            let disjoint_write_elided = st.last_write_sync != sync::NONE && !is_pooled_alias && !write_overlaps && same_layout;
            let read_already_safe = !has_pending_write && same_layout && !is_pooled_alias;
            if read_already_safe {
                if disjoint_write_elided {
                    stats.wfi_disjoint_elided += 1;
                } else {
                    // Pure RAR with matching layout: elide redundant barrier cleanly.
                    stats.rar_elided += 1;
                }
                st.last_read_sync |= sync::normalize_all(usage.sync);
                st.last_read_access |= usage.access;
                st.last_touch_slot = Some(slot);
                continue;
            }

            let sync_before = if is_pooled_alias && st.last_write_sync == sync::NONE && st.last_read_sync == sync::NONE {
                sync::NONE
            } else if has_pending_write {
                sync::normalize_all(st.last_write_sync)
            } else {
                sync::normalize_all(st.last_read_sync)
            };
            let access_before = if has_pending_write {
                st.last_write_access
            } else if st.last_read_access != access::COMMON {
                st.last_read_access
            } else {
                access::NO_ACCESS
            };
            let sync_after = sync::normalize_all(usage.sync);
            let access_after = usage.access;

            match desc.kind {
                ResourceKind::Buffer => {
                    let range = match usage.range {
                        ResourceRange::Buffer(b) => b,
                        ResourceRange::Texture(_) => ByteRange::ALL,
                    };
                    scheduled[slot].pre_barriers.push(BarrierOp::Buffer(BufferBarrierOp {
                        resource: usage.resource,
                        range,
                        sync_before,
                        sync_after,
                        access_before,
                        access_after,
                    }));
                    stats.emitted_barriers += 1;
                }
                ResourceKind::TextureRtDs | ResourceKind::TextureNonRtDs => {
                    let range = match usage.range {
                        ResourceRange::Texture(t) => t,
                        ResourceRange::Buffer(_) => SubresourceRange::ALL,
                    };
                    let tex_op = TextureBarrierOp {
                        resource: usage.resource,
                        range,
                        sync_before,
                        sync_after,
                        access_before,
                        access_after,
                        layout_before: st.layout,
                        layout_after: usage.layout,
                        discard: false,
                        is_split_begin: false,
                        is_split_end: false,
                    };
                    let barrier_idx = scheduled[slot].pre_barriers.len();
                    scheduled[slot].pre_barriers.push(BarrierOp::Texture(tex_op));
                    stats.emitted_barriers += 1;
                    if enable_sync_split
                        && has_pending_write
                        && !pass.has_global_barrier
                        && let Some(prod_slot) = st.last_write_slot
                        && slot > prod_slot + 1
                        && is_split_eligible(tex_op)
                    {
                        split_candidates.push(SplitCandidate {
                            producer_slot: prod_slot,
                            consumer_slot: slot,
                            barrier_idx,
                            resource: usage.resource,
                            range,
                            begin: TextureBarrierOp {
                                sync_after: sync::NONE,
                                access_after: access::NO_ACCESS,
                                is_split_begin: true,
                                is_split_end: false,
                                ..tex_op
                            },
                            end: TextureBarrierOp {
                                sync_before: sync::SPLIT,
                                access_before: access::NO_ACCESS,
                                is_split_begin: false,
                                is_split_end: true,
                                ..tex_op
                            },
                        });
                    }
                }
            }

            st.layout = usage.layout;
            if !disjoint_write_elided {
                st.last_write_sync = sync::NONE;
                st.last_write_access = access::COMMON;
                st.last_write_range = None;
            }
            st.last_read_sync |= sync_after;
            st.last_read_access |= access_after;
            st.last_touch_slot = Some(slot);
        }

        for usage in &pass.writes {
            let Some(st) = state.get_mut(usage.resource.0) else {
                continue;
            };
            let Some(desc) = resources.get(&usage.resource) else {
                continue;
            };
            stats.raw_barriers += 1;

            let is_pooled_alias = usage.alias_space != 0;
            let write_overlaps = st
                .last_write_range
                .is_none_or(|prev| prev.overlaps(usage.range));
            let has_prior_write = st.last_write_sync != sync::NONE && (is_pooled_alias || write_overlaps);
            let disjoint_waw_elided = st.last_write_sync != sync::NONE && !is_pooled_alias && !write_overlaps;
            let has_prior_read = st.last_read_sync != sync::NONE;
            let layout_before = if usage.discard {
                ResourceLayout::Undefined
            } else {
                st.layout
            };
            let need_barrier = usage.discard
                || is_pooled_alias
                || has_prior_write
                || has_prior_read
                || (desc.kind != ResourceKind::Buffer && layout_before != usage.layout);
            if !need_barrier && disjoint_waw_elided {
                stats.wfi_disjoint_elided += 1;
            }

            if need_barrier {
                let (sync_before, access_before) = if has_prior_write && has_prior_read {
                    (
                        sync::normalize_all(st.last_write_sync | st.last_read_sync),
                        st.last_write_access | st.last_read_access,
                    )
                } else if has_prior_write {
                    (sync::normalize_all(st.last_write_sync), st.last_write_access)
                } else if has_prior_read {
                    // STRICT WAR SAFETY: NEVER rewrite `access_before` to `NO_ACCESS`!
                    debug_assert_ne!(st.last_read_access, access::NO_ACCESS);
                    (sync::normalize_all(st.last_read_sync), st.last_read_access)
                } else {
                    (sync::NONE, access::NO_ACCESS)
                };
                let sync_after = sync::normalize_all(usage.sync);
                let access_after = usage.access;
                match desc.kind {
                    ResourceKind::Buffer => {
                        let range = match usage.range {
                            ResourceRange::Buffer(b) => b,
                            ResourceRange::Texture(_) => ByteRange::ALL,
                        };
                        scheduled[slot].pre_barriers.push(BarrierOp::Buffer(BufferBarrierOp {
                            resource: usage.resource,
                            range,
                            sync_before,
                            sync_after,
                            access_before,
                            access_after,
                        }));
                    }
                    ResourceKind::TextureRtDs | ResourceKind::TextureNonRtDs => {
                        let range = match usage.range {
                            ResourceRange::Texture(t) => t,
                            ResourceRange::Buffer(_) => SubresourceRange::ALL,
                        };
                        let tex_op = TextureBarrierOp {
                            resource: usage.resource,
                            range,
                            sync_before,
                            sync_after,
                            access_before,
                            access_after,
                            layout_before,
                            layout_after: usage.layout,
                            discard: usage.discard,
                            is_split_begin: false,
                            is_split_end: false,
                        };
                        let barrier_idx = scheduled[slot].pre_barriers.len();
                        scheduled[slot].pre_barriers.push(BarrierOp::Texture(tex_op));
                        if enable_sync_split
                            && !usage.discard
                            && has_prior_write
                            && !has_prior_read
                            && !pass.has_global_barrier
                            && let Some(prod_slot) = st.last_write_slot
                            && slot > prod_slot + 1
                            && is_split_eligible(tex_op)
                        {
                            split_candidates.push(SplitCandidate {
                                producer_slot: prod_slot,
                                consumer_slot: slot,
                                barrier_idx,
                                resource: usage.resource,
                                range,
                                begin: TextureBarrierOp {
                                    sync_after: sync::NONE,
                                    access_after: access::NO_ACCESS,
                                    is_split_begin: true,
                                    is_split_end: false,
                                    ..tex_op
                                },
                                end: TextureBarrierOp {
                                    sync_before: sync::SPLIT,
                                    access_before: access::NO_ACCESS,
                                    is_split_begin: false,
                                    is_split_end: true,
                                    ..tex_op
                                },
                            });
                        }
                    }
                }
                stats.emitted_barriers += 1;
            }

            st.initialized = true;
            st.layout = usage.layout;
            st.last_write_sync = sync::normalize_all(usage.sync);
            st.last_write_access = usage.access;
            st.last_write_range = if disjoint_waw_elided {
                None
            } else {
                Some(usage.range)
            };
            st.last_read_sync = sync::NONE;
            st.last_read_access = access::COMMON;
            st.last_touch_slot = Some(slot);
            st.last_write_slot = Some(slot);
        }
    }

    // Hoist valid `SYNC_SPLIT` pairs only when no intervening pass touches the resource
    // or carries a global barrier, and no active split already spans the same resource.
    let active_splits = &mut scratch.active_splits;
    for cand in split_candidates.drain(..) {
        if !split_pair_legal(cand.begin, cand.end) {
            continue;
        }
        // Keep split pairs strictly within the same execution queue so cross-queue
        // handoffs remain synchronized by explicit `SignalFence` / `WaitFence` edges.
        if scheduled[cand.producer_slot].queue != scheduled[cand.consumer_slot].queue {
            continue;
        }
        let overlaps_active = active_splits.iter().any(|&(p0, c0, r0, rng0)| {
            r0 == cand.resource
                && rng0.overlaps(cand.range)
                && cand.producer_slot <= c0
                && p0 <= cand.consumer_slot
        });
        if overlaps_active {
            continue;
        }
        let intervening_conflict = (cand.producer_slot + 1..cand.consumer_slot).any(|mid| {
            let Some(&p_idx) = pass_by_id.get(scheduled[mid].pass_id.0) else {
                return true;
            };
            let p = &passes[p_idx];
            p.has_global_barrier || p.touches_resource(cand.resource)
        });
        if intervening_conflict {
            continue;
        }
        if let Some(BarrierOp::Texture(slot_op)) =
            scheduled[cand.consumer_slot].pre_barriers.get_mut(cand.barrier_idx)
        {
            *slot_op = cand.end;
            scheduled[cand.producer_slot].post_barriers.push(BarrierOp::Texture(cand.begin));
            active_splits.push((
                cand.producer_slot,
                cand.consumer_slot,
                cand.resource,
                cand.range,
            ));
            stats.sync_splits_hoisted += 1;
        }
    }

    scratch.trim_oversized();
    stats
}

#[inline]
fn is_split_eligible(op: TextureBarrierOp) -> bool {
    !op.discard
        && op.sync_before != sync::NONE
        && op.sync_after != sync::NONE
        && !sync::is_split(op.sync_before)
        && !sync::is_split(op.sync_after)
        && op.access_before != access::NO_ACCESS
        && op.access_after != access::NO_ACCESS
        && op.layout_before != ResourceLayout::Undefined
        && op.layout_after != ResourceLayout::Undefined
        && op.layout_before != op.layout_after
}

/// Validates bidirectional `SYNC_SPLIT` Begin/End symmetry.
#[inline]
pub fn split_pair_legal(begin: TextureBarrierOp, end: TextureBarrierOp) -> bool {
    begin.is_split_begin
        && !begin.is_split_end
        && end.is_split_end
        && !end.is_split_begin
        && begin.resource == end.resource
        && begin.range == end.range
        && begin.sync_after == sync::NONE
        && begin.access_after == access::NO_ACCESS
        && end.sync_before == sync::SPLIT
        && end.access_before == access::NO_ACCESS
        && begin.layout_before == end.layout_before
        && begin.layout_after == end.layout_after
        && begin.layout_before != begin.layout_after
        && begin.sync_before != sync::NONE
        && end.sync_after != sync::NONE
}

#[cfg(test)]
mod alias_and_wfi_tests {
    use super::*;
    use crate::types::{PassId, PassKind, ResourceDesc, ResourceUsage};

    #[test]
    fn preserves_sync_none_for_pooled_alias_and_elides_disjoint_uav_wfi() {
        let mut resources = ResourceArena::default();
        let buf = ResourceId(0);
        let tex = ResourceId(1);
        resources.insert(buf, ResourceDesc::transient(buf, "uav_buf", ResourceKind::Buffer, 0, 4096, 65536));
        resources.insert(tex, ResourceDesc::transient(tex, "alias_tex", ResourceKind::TextureNonRtDs, 28, 4096, 65536));

        // Disjoint byte-range UAV writes on the same buffer elide redundant WFI barrier.
        let mut p0 = PassNode::new(PassId(0), "write_lo", PassKind::Compute);
        p0.writes.push(ResourceUsage::buffer(buf, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS).with_byte_range(0, 256));
        let mut p1 = PassNode::new(PassId(1), "write_hi", PassKind::Compute);
        p1.writes.push(ResourceUsage::buffer(buf, sync::COMPUTE_SHADING, access::UNORDERED_ACCESS).with_byte_range(512, 256));
        // Pooled-alias read (`alias_space != 0`) keeps explicit SYNC_NONE wait emitted.
        let mut p2 = PassNode::new(PassId(2), "alias_read", PassKind::Compute);
        let mut u = ResourceUsage::texture(tex, sync::COMPUTE_SHADING, access::SHADER_RESOURCE, ResourceLayout::Undefined);
        u.alias_space = 7;
        p2.reads.push(u);

        let passes = vec![p0, p1, p2];
        let mut sched: Vec<ScheduledPass> = passes
            .iter()
            .enumerate()
            .map(|(slot, p)| ScheduledPass {
                slot,
                pass_id: p.id,
                name: p.name.clone(),
                kind: p.kind,
                queue: PassKind::Graphics,
                async_window: None,
                pre_barriers: Vec::new(),
                post_barriers: Vec::new(),
                pre_fences: Vec::new(),
                post_fences: Vec::new(),
                clears_required: Vec::new(),
                clears_elided: Vec::new(),
            })
            .collect();

        let stats = solve_barriers(&resources, &passes, &mut sched, false);
        assert_eq!(stats.wfi_disjoint_elided, 1);
        assert!(sched[1].pre_barriers.is_empty());
        assert_eq!(sched[2].pre_barriers.len(), 1);
        match sched[2].pre_barriers[0] {
            BarrierOp::Texture(t) => assert_eq!(t.sync_before, sync::NONE),
            _ => panic!("expected texture barrier preserving SYNC_NONE"),
        }
    }
}
