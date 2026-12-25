//! Pure-Rust `NullGpuBackend` schedule verifier & offline CI metric reporter.
//!
//! Simulates pass-by-pass execution of any [`CompiledSchedule`] with zero GPU or
//! COM dependencies, failing immediately on:
//! - uninitialized resource reads,
//! - overlapping live transient alias intervals on any heap,
//! - missing RAW / WAR / WAW Enhanced Barriers,
//! - texture layout mismatches,
//! - illegal WAR `ACCESS_NO_ACCESS`,
//! - unbalanced / mismatched `SYNC_SPLIT` Begin/End halves,
//! - missing `SignalFence` / `WaitFence` edges on async-compute windows.

use std::collections::{BTreeMap, BTreeSet};

use crate::CompiledSchedule;
use crate::types::{
    BarrierOp, ResourceDesc, ResourceId, ResourceKind, ResourceLayout, ResourceRange,
    SubresourceRange, access, sync,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HazardError {
    UninitializedRead { slot: usize, resource: ResourceId },
    OverlappingAlias { slot: usize, heap: u32, a: ResourceId, b: ResourceId },
    MissingBarrier { slot: usize, resource: ResourceId, reason: &'static str },
    LayoutMismatch { slot: usize, resource: ResourceId, expected: ResourceLayout, got: ResourceLayout },
    IllegalWarNoAccess { slot: usize, resource: ResourceId },
    UnbalancedSplit { resource: ResourceId, reason: &'static str },
    UnresolvedFence { fence_id: u32 },
    MissingAliasBarrier { slot: usize, resource: ResourceId, evicted: ResourceId },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScheduleMetrics {
    pub passes: usize,
    pub graphics_passes: usize,
    pub compute_passes: usize,
    pub copy_passes: usize,
    pub raw_barriers: usize,
    pub optimized_barriers: usize,
    pub rar_elided: usize,
    pub sync_splits_hoisted: usize,
    pub subchsw_before: usize,
    pub subchsw_after: usize,
    pub subchsw_saved: usize,
    pub go_idle_before: usize,
    pub go_idle_after: usize,
    pub async_windows: usize,
    pub async_compute_passes: usize,
    pub async_blocked_cost_model: usize,
    pub async_blocked_dependency: usize,
    pub alias_unaliased_bytes: u64,
    pub alias_packed_bytes: u64,
    pub alias_vram_saved_bytes: u64,
    pub alias_barriers_emitted: usize,
    pub clears_total: usize,
    pub clears_elided: usize,
}

#[derive(Clone, Copy, Debug)]
struct SimResourceState {
    initialized: bool,
    layout: ResourceLayout,
    dirty_write_sync: u32,
    pending_read_sync: u32,
    pending_read_access: u32,
}

#[derive(Clone, Copy, Debug)]
struct LiveInterval {
    resource: ResourceId,
    heap: u32,
    offset: u64,
    size: u64,
    last_slot: usize,
}

/// Pure-Rust simulated GPU backend executing and checking every barrier, fence,
/// layout, initialization, and aliasing invariant of a [`CompiledSchedule`].
pub struct NullGpuBackend;

impl NullGpuBackend {
    pub fn verify(schedule: &CompiledSchedule) -> Result<ScheduleMetrics, Vec<HazardError>> {
        let mut errors = Vec::new();
        let mut res_state: BTreeMap<ResourceId, SimResourceState> = BTreeMap::new();
        for (&id, desc) in &schedule.resources {
            res_state.insert(
                id,
                SimResourceState {
                    initialized: desc.initially_initialized,
                    layout: desc.initial_layout,
                    dirty_write_sync: sync::NONE,
                    pending_read_sync: sync::NONE,
                    pending_read_access: access::COMMON,
                },
            );
        }

        let placement_map: BTreeMap<ResourceId, (u32, u64, u64, usize, usize)> = schedule
            .alias_placements
            .iter()
            .map(|p| {
                (
                    p.resource,
                    (
                        p.heap_index,
                        p.offset,
                        p.size,
                        p.effective_first_slot,
                        p.effective_last_slot,
                    ),
                )
            })
            .collect();

        let mut open_splits: BTreeMap<(u32, SubresourceRange), ResourceLayout> = BTreeMap::new();
        let mut signaled_fences: BTreeSet<u32> = BTreeSet::new();
        let mut waited_fences: BTreeSet<u32> = BTreeSet::new();
        let mut live_aliases: Vec<LiveInterval> = Vec::new();
        let mut heap_last_owner: BTreeMap<(u32, u64, u64), ResourceId> = BTreeMap::new();
        let mut alias_cleared_or_init: BTreeSet<ResourceId> = BTreeSet::new();

        for sp in &schedule.passes {
            let pass = &schedule.source_passes[&sp.pass_id];

            // Pre-fences: every waited fence must have been signaled earlier.
            for f in &sp.pre_fences {
                if !f.is_signal {
                    if !signaled_fences.contains(&f.fence_id) {
                        errors.push(HazardError::UnresolvedFence { fence_id: f.fence_id });
                    }
                    waited_fences.insert(f.fence_id);
                }
            }

            // Retire alias intervals whose widened lifetime has ended.
            live_aliases.retain(|iv| iv.last_slot >= sp.slot);

            // Activate transient alias intervals starting at this slot.
            for (&res_id, &(heap, offset, size, eff_first, eff_last)) in &placement_map {
                if eff_first == sp.slot {
                    for iv in &live_aliases {
                        if iv.heap == heap && iv.offset < offset + size && offset < iv.offset + iv.size
                        {
                            errors.push(HazardError::OverlappingAlias {
                                slot: sp.slot,
                                heap,
                                a: iv.resource,
                                b: res_id,
                            });
                        }
                    }
                    live_aliases.push(LiveInterval {
                        resource: res_id,
                        heap,
                        offset,
                        size,
                        last_slot: eff_last,
                    });
                }
            }

            // Process pre-barriers.
            for op in &sp.pre_barriers {
                apply_barrier(
                    sp.slot,
                    *op,
                    &schedule.resources,
                    &mut res_state,
                    &mut open_splits,
                    &mut heap_last_owner,
                    &mut alias_cleared_or_init,
                    &mut errors,
                );
            }

            // Explicit discard clears initialize the resource cleanly.
            for &cleared in &sp.clears_required {
                if let Some(st) = res_state.get_mut(&cleared) {
                    st.initialized = true;
                }
                alias_cleared_or_init.insert(cleared);
            }
            for &elided in &sp.clears_elided {
                alias_cleared_or_init.insert(elided);
            }

            // Verify aliasing barrier was emitted if this resource overwrote a prior occupant.
            for (&res_id, &(heap, offset, size, _, _)) in &placement_map {
                if pass.touches_resource(res_id) {
                    let conflict_prev = heap_last_owner.iter().find_map(|(&(h, o, s), &prev)| {
                        (h == heap && prev != res_id && o < offset + size && offset < o + s)
                            .then_some(prev)
                    });
                    if let Some(prev) = conflict_prev
                        && !alias_cleared_or_init.contains(&res_id)
                    {
                        errors.push(HazardError::MissingAliasBarrier {
                            slot: sp.slot,
                            resource: res_id,
                            evicted: prev,
                        });
                    }
                }
            }

            // Verify reads: must be initialized, correct layout, and no stale dirty write.
            for r in &pass.reads {
                let Some(desc) = schedule.resources.get(&r.resource) else {
                    continue;
                };
                let Some(st) = res_state.get_mut(&r.resource) else {
                    continue;
                };
                if !st.initialized {
                    errors.push(HazardError::UninitializedRead {
                        slot: sp.slot,
                        resource: r.resource,
                    });
                }
                if desc.kind != ResourceKind::Buffer && st.layout != r.layout {
                    errors.push(HazardError::LayoutMismatch {
                        slot: sp.slot,
                        resource: r.resource,
                        expected: r.layout,
                        got: st.layout,
                    });
                }
                if st.dirty_write_sync != sync::NONE {
                    errors.push(HazardError::MissingBarrier {
                        slot: sp.slot,
                        resource: r.resource,
                        reason: "RAW: dirty write not flushed before read",
                    });
                }
                st.pending_read_sync |= sync::normalize_all(r.sync);
                st.pending_read_access |= r.access;
                if let Some(&(heap, offset, size, _, _)) = placement_map.get(&r.resource) {
                    heap_last_owner.insert((heap, offset, size), r.resource);
                }
            }

            // Verify writes: must have transitioned layout and flushed prior reads/writes.
            for w in &pass.writes {
                let Some(desc) = schedule.resources.get(&w.resource) else {
                    continue;
                };
                let Some(st) = res_state.get_mut(&w.resource) else {
                    continue;
                };
                if desc.kind != ResourceKind::Buffer && st.layout != w.layout {
                    errors.push(HazardError::LayoutMismatch {
                        slot: sp.slot,
                        resource: w.resource,
                        expected: w.layout,
                        got: st.layout,
                    });
                }
                if st.dirty_write_sync != sync::NONE {
                    errors.push(HazardError::MissingBarrier {
                        slot: sp.slot,
                        resource: w.resource,
                        reason: "WAW: prior write not synchronized before write",
                    });
                }
                if st.pending_read_sync != sync::NONE {
                    errors.push(HazardError::MissingBarrier {
                        slot: sp.slot,
                        resource: w.resource,
                        reason: "WAR: prior read not synchronized before write",
                    });
                }
                st.initialized = true;
                st.dirty_write_sync = sync::normalize_all(w.sync);
                st.pending_read_sync = sync::NONE;
                st.pending_read_access = access::COMMON;
                if let Some(&(heap, offset, size, _, _)) = placement_map.get(&w.resource) {
                    heap_last_owner.insert((heap, offset, size), w.resource);
                }
            }

            // Process post-barriers (split Begin halves).
            for op in &sp.post_barriers {
                apply_barrier(
                    sp.slot,
                    *op,
                    &schedule.resources,
                    &mut res_state,
                    &mut open_splits,
                    &mut heap_last_owner,
                    &mut alias_cleared_or_init,
                    &mut errors,
                );
            }

            // Post-fences.
            for f in &sp.post_fences {
                if f.is_signal {
                    signaled_fences.insert(f.fence_id);
                }
            }
        }

        for ((res_raw, _), _) in open_splits {
            errors.push(HazardError::UnbalancedSplit {
                resource: ResourceId(res_raw),
                reason: "split Begin left unclosed at end of schedule",
            });
        }
        for fid in signaled_fences {
            if !waited_fences.contains(&fid) {
                errors.push(HazardError::UnresolvedFence { fence_id: fid });
            }
        }

        if errors.is_empty() {
            Ok(schedule.metrics.clone())
        } else {
            Err(errors)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_barrier(
    slot: usize,
    op: BarrierOp,
    resources: &BTreeMap<ResourceId, ResourceDesc>,
    res_state: &mut BTreeMap<ResourceId, SimResourceState>,
    open_splits: &mut BTreeMap<(u32, SubresourceRange), ResourceLayout>,
    heap_last_owner: &mut BTreeMap<(u32, u64, u64), ResourceId>,
    alias_cleared_or_init: &mut BTreeSet<ResourceId>,
    errors: &mut Vec<HazardError>,
) {
    match op {
        BarrierOp::Buffer(b) => {
            if let Some(st) = res_state.get_mut(&b.resource) {
                if st.pending_read_sync != sync::NONE
                    && access::is_write(b.access_after)
                    && b.access_before == access::NO_ACCESS
                {
                    errors.push(HazardError::IllegalWarNoAccess {
                        slot,
                        resource: b.resource,
                    });
                }
                if sync::covers(b.sync_before, st.dirty_write_sync) {
                    st.dirty_write_sync = sync::NONE;
                }
                if sync::covers(b.sync_before, st.pending_read_sync)
                    && access::covers(b.access_before, st.pending_read_access)
                {
                    st.pending_read_sync = sync::NONE;
                    st.pending_read_access = access::COMMON;
                }
            }
        }
        BarrierOp::Texture(t) => {
            let key = (t.resource.0, t.range);
            if t.is_split_begin {
                if open_splits.insert(key, t.layout_after).is_some() {
                    errors.push(HazardError::UnbalancedSplit {
                        resource: t.resource,
                        reason: "overlapping split Begin on same resource",
                    });
                }
                if let Some(st) = res_state.get_mut(&t.resource) {
                    if st.pending_read_sync != sync::NONE && t.access_before == access::NO_ACCESS {
                        errors.push(HazardError::IllegalWarNoAccess {
                            slot,
                            resource: t.resource,
                        });
                    }
                    if sync::covers(t.sync_before, st.dirty_write_sync) {
                        st.dirty_write_sync = sync::NONE;
                    }
                    if sync::covers(t.sync_before, st.pending_read_sync) {
                        st.pending_read_sync = sync::NONE;
                        st.pending_read_access = access::COMMON;
                    }
                }
                return;
            }
            if t.is_split_end {
                match open_splits.remove(&key) {
                    Some(expected_after) if expected_after == t.layout_after => {
                        if let Some(st) = res_state.get_mut(&t.resource) {
                            st.layout = t.layout_after;
                        }
                    }
                    _ => errors.push(HazardError::UnbalancedSplit {
                        resource: t.resource,
                        reason: "split End without matching Begin",
                    }),
                }
                return;
            }
            if let Some(st) = res_state.get_mut(&t.resource) {
                if st.pending_read_sync != sync::NONE
                    && access::is_write(t.access_after)
                    && t.access_before == access::NO_ACCESS
                {
                    errors.push(HazardError::IllegalWarNoAccess {
                        slot,
                        resource: t.resource,
                    });
                }
                if sync::covers(t.sync_before, st.dirty_write_sync) {
                    st.dirty_write_sync = sync::NONE;
                }
                if sync::covers(t.sync_before, st.pending_read_sync)
                    && access::covers(t.access_before, st.pending_read_access)
                {
                    st.pending_read_sync = sync::NONE;
                    st.pending_read_access = access::COMMON;
                }
                if resources.contains_key(&t.resource) {
                    st.layout = t.layout_after;
                }
            }
        }
        BarrierOp::Aliasing(a) => {
            heap_last_owner.retain(|&(h, o, s), _| {
                !(h == a.heap_index && o < a.offset + a.size && a.offset < o + s)
            });
            heap_last_owner.insert((a.heap_index, a.offset, a.size), a.acquired_resource);
            alias_cleared_or_init.insert(a.acquired_resource);
            if let Some(st) = res_state.get_mut(&a.acquired_resource) {
                st.initialized = false;
                st.layout = ResourceLayout::Undefined;
                st.dirty_write_sync = sync::NONE;
                st.pending_read_sync = sync::NONE;
                st.pending_read_access = access::COMMON;
            }
            if let Some(st) = res_state.get_mut(&a.evicted_resource) {
                st.initialized = false;
                st.layout = ResourceLayout::Undefined;
            }
        }
    }
}

/// Checks if a resource usage range overlaps (helper exposed for callers/tests).
#[inline]
pub fn ranges_overlap(a: ResourceRange, b: ResourceRange) -> bool {
    a.overlaps(b)
}
