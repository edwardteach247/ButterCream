//! Flat-arena cross-segment `BoundaryBridgePlan` solver (`NS3-3.2`).
//!
//! Tracks authoritative `(ResourceId, SubresourceRange) -> LiveSubresourceState`
//! across recorded worker segments using flat `Vec` + [`FlatIdMap`] storage
//! (`0` `BTreeMap`/`BTreeSet` allocations per frame) and emits tiny 1..4 barrier
//! [`BoundaryBridgePlan`] descriptors ONLY where:
//! - `Seg_K.FinalLayout != Seg_{K+1}.FirstLayout`,
//! - a pending RAW / WAW / WAR hazard crosses a segment boundary (NEVER rewriting
//!   WAR `access_before` to `ACCESS_NO_ACCESS`),
//! - a `SYNC_SPLIT` begin half closes into its matching end-half, or
//! - a clean-room null-resource UAV / Enhanced `GLOBAL` barrier or aliasing
//!   invalidation crosses the boundary.
//!
//! Ordinary layout mismatches NEVER emit `sync::ALL / access::COMMON` drains.

use crate::arena::{FlatIdMap, ResourceArena};
use crate::types::{
    BarrierOp, BoundaryBridgePlan, BufferBarrierOp, ByteRange, GlobalBarrierOp, ResourceId,
    ResourceKind, ResourceLayout, ScheduledPass, SegmentBoundary, SegmentResourceTouch,
    SubresourceRange, TextureBarrierOp, access, sync,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LiveSubresourceState {
    resource: ResourceId,
    range: SubresourceRange,
    kind: ResourceKind,
    initialized: bool,
    layout: ResourceLayout,
    last_write_sync: u32,
    last_write_access: u32,
    last_read_sync: u32,
    last_read_access: u32,
}

/// Reusable flat-arena scratch state for `< 80 µs` 60-segment bridge solves.
#[derive(Clone, Debug, Default)]
pub struct BridgeSolver {
    states: Vec<LiveSubresourceState>,
    head_by_res: FlatIdMap<usize>,
    next_link: Vec<usize>,
}

const NO_LINK: usize = usize::MAX;

impl BridgeSolver {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn reset(&mut self) {
        self.states.clear();
        self.head_by_res.clear();
        self.next_link.clear();
    }

    /// Seeds initial resource states before Segment 0.
    pub fn seed(
        &mut self,
        resources: &[(ResourceId, ResourceKind, ResourceLayout)],
    ) {
        self.reset();
        self.states.reserve(resources.len());
        self.next_link.reserve(resources.len());
        for &(res, kind, layout) in resources {
            self.insert_state(LiveSubresourceState {
                resource: res,
                range: SubresourceRange::ALL,
                kind,
                initialized: layout != ResourceLayout::Undefined,
                layout,
                last_write_sync: sync::NONE,
                last_write_access: access::COMMON,
                last_read_sync: sync::NONE,
                last_read_access: access::COMMON,
            });
        }
    }

    #[inline]
    fn insert_state(&mut self, st: LiveSubresourceState) -> usize {
        let idx = self.states.len();
        self.states.push(st);
        let prev = self.head_by_res.get(st.resource.0).copied().unwrap_or(NO_LINK);
        self.next_link.push(prev);
        self.head_by_res.insert(st.resource.0, idx);
        idx
    }

    fn find_or_insert(
        &mut self,
        res: ResourceId,
        kind: ResourceKind,
        range: SubresourceRange,
    ) -> usize {
        let mut cur = self.head_by_res.get(res.0).copied().unwrap_or(NO_LINK);
        let mut fallback_all = None;
        let mut fallback_overlap = None;
        while cur != NO_LINK {
            let st = self.states[cur];
            if st.range == range {
                return cur;
            }
            if st.range == SubresourceRange::ALL {
                fallback_all = Some(cur);
            } else if st.range.overlaps(range) && fallback_overlap.is_none() {
                fallback_overlap = Some(cur);
            }
            cur = self.next_link[cur];
        }
        let inherited = fallback_all.or(fallback_overlap);
        let base_layout = inherited
            .map(|i| self.states[i].layout)
            .unwrap_or(ResourceLayout::Undefined);
        let init = inherited.is_some_and(|i| self.states[i].initialized);
        let (lw_sync, lw_acc, lr_sync, lr_acc) = inherited.map_or(
            (sync::NONE, access::COMMON, sync::NONE, access::COMMON),
            |i| {
                let s = self.states[i];
                (
                    s.last_write_sync,
                    s.last_write_access,
                    s.last_read_sync,
                    s.last_read_access,
                )
            },
        );
        self.insert_state(LiveSubresourceState {
            resource: res,
            range,
            kind,
            initialized: init,
            layout: base_layout,
            last_write_sync: lw_sync,
            last_write_access: lw_acc,
            last_read_sync: lr_sync,
            last_read_access: lr_acc,
        })
    }

    /// Propagates a whole-resource transition (`SubresourceRange::ALL`) across any
    /// narrower per-subresource entries tracked for `res` so subsequent subresource
    /// touches never observe a stale pre-transition layout (`id=1334` prevention).
    fn sync_overlapping_subresources(
        &mut self,
        res: ResourceId,
        updated_idx: usize,
    ) {
        let updated = self.states[updated_idx];
        let mut cur = self.head_by_res.get(res.0).copied().unwrap_or(NO_LINK);
        while cur != NO_LINK {
            if cur != updated_idx && updated.range.covers(self.states[cur].range) {
                let st = &mut self.states[cur];
                st.layout = updated.layout;
                st.initialized = updated.initialized;
                st.last_write_sync = updated.last_write_sync;
                st.last_write_access = updated.last_write_access;
                st.last_read_sync = updated.last_read_sync;
                st.last_read_access = updated.last_read_access;
            }
            cur = self.next_link[cur];
        }
    }

    /// Clean-room D3D12 aliasing barrier rule: evicting/reacquiring memory resets
    /// prior occupant layouts to `ResourceLayout::Undefined` and drops stale hazards.
    fn invalidate_all_for_aliasing(&mut self) {
        for st in &mut self.states {
            if st.kind != ResourceKind::Buffer {
                st.layout = ResourceLayout::Undefined;
            }
            st.initialized = false;
            st.last_write_sync = sync::NONE;
            st.last_write_access = access::COMMON;
            st.last_read_sync = sync::NONE;
            st.last_read_access = access::COMMON;
        }
    }

    /// Clean-room D3D12 global barrier rule: flush pending states covered by
    /// `g.access_before` (preserving `SYNC_COPY` + `ACCESS_COMMON` isolation).
    fn apply_global(&mut self, g: GlobalBarrierOp) {
        let copy_common_guard =
            (g.sync_after & sync::COPY) != 0 && g.access_before == access::COMMON;
        if copy_common_guard {
            return;
        }
        for st in &mut self.states {
            if st.last_write_sync != sync::NONE
                && sync::covers(g.sync_before, st.last_write_sync)
                && access::covers(g.access_before, st.last_write_access)
            {
                st.last_write_sync = sync::NONE;
                st.last_write_access = access::COMMON;
            }
            if st.last_read_sync != sync::NONE
                && sync::covers(g.sync_before, st.last_read_sync)
                && access::covers(g.access_before, st.last_read_access)
            {
                st.last_read_sync = sync::NONE;
                st.last_read_access = access::COMMON;
            }
        }
    }

    /// Solves minimal cross-segment [`BoundaryBridgePlan`]s across `segments`.
    pub fn solve_segments(
        &mut self,
        initial_resources: &[(ResourceId, ResourceKind, ResourceLayout)],
        segments: &[SegmentBoundary],
    ) -> Vec<BoundaryBridgePlan> {
        let mut bridges = Vec::with_capacity(segments.len().min(64));
        self.solve_segments_into(initial_resources, segments, &mut bridges);
        bridges
    }

    /// Zero-allocation steady-state solver populating caller-owned `out` with
    /// minimal 1..4 barrier [`BoundaryBridgePlan`]s only where cross-segment
    /// `(ResourceId, SubresourceRange)` layouts or hazards diverge (`0` `sync::ALL`).
    pub fn solve_segments_into(
        &mut self,
        initial_resources: &[(ResourceId, ResourceKind, ResourceLayout)],
        segments: &[SegmentBoundary],
        out: &mut Vec<BoundaryBridgePlan>,
    ) {
        out.clear();
        self.seed(initial_resources);
        if segments.len() < 2 {
            return;
        }

        // Seed state from Segment 0's final touches.
        self.apply_segment_finals(&segments[0]);

        for seg_idx in 1..segments.len() {
            let prev = &segments[seg_idx - 1];
            let seg = &segments[seg_idx];
            let mut bridge = BoundaryBridgePlan {
                after_segment: seg_idx - 1,
                before_segment: seg_idx,
                ..Default::default()
            };

            if prev.has_global_barrier {
                let g = prev.global_barrier.unwrap_or(GlobalBarrierOp {
                    sync_before: sync::COMPUTE_SHADING,
                    sync_after: sync::ALL_SHADING,
                    access_before: access::UNORDERED_ACCESS,
                    access_after: access::SHADER_RESOURCE | access::UNORDERED_ACCESS,
                });
                self.apply_global(g);
                bridge.globals.push(g);
            }
            if seg.has_aliasing_barrier {
                self.invalidate_all_for_aliasing();
            }

            for touch in &seg.first_touches {
                let idx = self.find_or_insert(touch.resource, touch.kind, touch.range);
                let st = self.states[idx];
                let layout_before = if touch.discard {
                    ResourceLayout::Undefined
                } else {
                    st.layout
                };
                let layout_mismatch =
                    touch.kind != ResourceKind::Buffer && layout_before != touch.layout;
                let has_write = st.last_write_sync != sync::NONE;
                let has_read = st.last_read_sync != sync::NONE;

                let need_parent_barrier = if touch.is_write || touch.discard {
                    touch.discard || has_write || has_read || layout_mismatch
                } else {
                    has_write || layout_mismatch
                };

                if !need_parent_barrier {
                    if !touch.is_write {
                        // Pure matching-layout RAR on parent range: update cumulative reader bits.
                        let st_mut = &mut self.states[idx];
                        st_mut.last_read_sync |= sync::normalize_all(touch.sync);
                        st_mut.last_read_access |= touch.access;
                    }
                    // Even when the parent range (`ALL`) already matches `touch.layout`,
                    // narrower tracked subresources (e.g. `single(0,0)` written as RT) may
                    // still diverge and MUST be reconciled to prevent D3D12 Debug id=1334.
                    let mut cur = self.head_by_res.get(touch.resource.0).copied().unwrap_or(NO_LINK);
                    while cur != NO_LINK {
                        let next = self.next_link[cur];
                        if cur != idx && touch.range.covers(self.states[cur].range) {
                            let sub_range = self.states[cur].range;
                            self.emit_touch_against_state(cur, touch, sub_range, &mut bridge);
                        }
                        cur = next;
                    }
                } else {
                    // Reconcile any narrower covered subresources whose live layout or hazard
                    // diverges from `layout_before` before emitting the whole-range barrier.
                    let mut cur = self.head_by_res.get(touch.resource.0).copied().unwrap_or(NO_LINK);
                    while cur != NO_LINK {
                        let next = self.next_link[cur];
                        if cur != idx && touch.range.covers(self.states[cur].range) {
                            let sub = self.states[cur];
                            if !touch.discard
                                && touch.kind != ResourceKind::Buffer
                                && layout_before != ResourceLayout::Undefined
                                && sub.layout != layout_before
                            {
                                let (sub_sb, sub_ab) = Self::hazard_before(&sub, true, true);
                                let clean_sub_sb =
                                    Self::scoped_sync_for_access_layout(sub_sb, sub_ab, sub.layout);
                                bridge.textures.push(TextureBarrierOp {
                                    resource: touch.resource,
                                    range: sub.range,
                                    sync_before: clean_sub_sb,
                                    // `ACCESS_NO_ACCESS` on a non-`Undefined` layout MUST pair
                                    // with `sync::NONE` under D3D12 Enhanced Barriers (id=1331).
                                    sync_after: sync::NONE,
                                    access_before: sub_ab,
                                    access_after: access::NO_ACCESS,
                                    layout_before: sub.layout,
                                    layout_after: layout_before,
                                    discard: false,
                                    is_split_begin: false,
                                    is_split_end: false,
                                });
                            } else {
                                // Fold narrower pending hazards into parent before whole-range barrier.
                                let parent = &mut self.states[idx];
                                if sub.last_write_sync != sync::NONE {
                                    parent.last_write_sync |= sub.last_write_sync;
                                    parent.last_write_access |= sub.last_write_access;
                                }
                                if sub.last_read_sync != sync::NONE {
                                    parent.last_read_sync |= sub.last_read_sync;
                                    parent.last_read_access |= sub.last_read_access;
                                }
                            }
                        }
                        cur = next;
                    }
                    self.emit_touch_against_state(idx, touch, touch.range, &mut bridge);
                    self.sync_overlapping_subresources(touch.resource, idx);
                }
            }

            if !bridge.is_empty() {
                out.push(bridge);
            }
            self.apply_segment_finals(seg);
        }
    }

    #[inline]
    fn hazard_before(
        st: &LiveSubresourceState,
        is_write_or_discard: bool,
        layout_mismatch: bool,
    ) -> (u32, u32) {
        let has_write = st.last_write_sync != sync::NONE;
        let has_read = st.last_read_sync != sync::NONE;
        if has_write && has_read {
            (
                sync::normalize_all(st.last_write_sync | st.last_read_sync),
                st.last_write_access | st.last_read_access,
            )
        } else if has_write {
            (sync::normalize_all(st.last_write_sync), st.last_write_access)
        } else if has_read && is_write_or_discard {
            // STRICT WAR SAFETY: never rewrite `access_before` to `NO_ACCESS`.
            debug_assert_ne!(st.last_read_access, access::NO_ACCESS);
            (sync::normalize_all(st.last_read_sync), st.last_read_access)
        } else if layout_mismatch {
            let sb = if st.last_read_sync != sync::NONE {
                sync::normalize_all(st.last_read_sync)
            } else {
                sync::NONE
            };
            let ab = if st.last_read_access != access::COMMON {
                st.last_read_access
            } else {
                access::NO_ACCESS
            };
            (sb, ab)
        } else {
            (sync::NONE, access::NO_ACCESS)
        }
    }

    /// Derives a D3D12-legal narrow synchronization scope without ever emitting
    /// `sync::ALL` or pairing `access::NO_ACCESS` on a non-`Undefined` layout with
    /// non-`NONE` sync (`id=1331` / `NS3-3.2`).
    #[inline]
    fn scoped_sync_for_access_layout(raw_sync: u32, acc: u32, layout: ResourceLayout) -> u32 {
        if acc == access::NO_ACCESS && layout != ResourceLayout::Undefined {
            return sync::NONE;
        }
        let norm = sync::normalize_all(raw_sync);
        if norm != sync::ALL {
            return norm;
        }
        if acc == access::COMMON {
            return match layout {
                ResourceLayout::RenderTarget => sync::RENDER_TARGET,
                ResourceLayout::DepthStencilWrite | ResourceLayout::DepthStencilRead => {
                    sync::DEPTH_STENCIL
                }
                ResourceLayout::CopySource | ResourceLayout::CopyDest => sync::COPY,
                ResourceLayout::ResolveSource | ResourceLayout::ResolveDest => sync::RESOLVE,
                _ => sync::ALL_SHADING,
            };
        }
        let mut out = 0u32;
        if (acc & access::RENDER_TARGET) != 0 {
            out |= sync::RENDER_TARGET;
        }
        if (acc & (access::DEPTH_STENCIL_WRITE | access::DEPTH_STENCIL_READ)) != 0 {
            out |= sync::DEPTH_STENCIL;
        }
        if (acc & (access::COPY_DEST | access::COPY_SOURCE)) != 0 {
            out |= sync::COPY;
        }
        if (acc & (access::RESOLVE_DEST | access::RESOLVE_SOURCE)) != 0 {
            out |= sync::RESOLVE;
        }
        if (acc & access::VERTEX_BUFFER) != 0 {
            out |= sync::VERTEX_SHADING;
        }
        if (acc & access::INDEX_BUFFER) != 0 {
            out |= sync::INDEX_INPUT;
        }
        if (acc & access::INDIRECT_ARGUMENT) != 0 {
            out |= sync::EXECUTE_INDIRECT;
        }
        if (acc & access::SHADING_RATE_SOURCE) != 0 {
            out |= sync::PIXEL_SHADING;
        }
        if (acc & (access::UNORDERED_ACCESS | access::SHADER_RESOURCE | access::CONSTANT_BUFFER))
            != 0
        {
            out |= sync::ALL_SHADING;
        }
        if (acc & access::RTAS_WRITE) != 0 {
            out |= sync::BUILD_RTAS | sync::COPY_RTAS;
        }
        if (acc & access::RTAS_READ) != 0 {
            out |= sync::ALL_SHADING | sync::BUILD_RTAS | sync::COPY_RTAS;
        }
        if out == 0 {
            sync::ALL_SHADING
        } else {
            out
        }
    }

    fn emit_touch_against_state(
        &mut self,
        idx: usize,
        touch: &SegmentResourceTouch,
        range_override: SubresourceRange,
        bridge: &mut BoundaryBridgePlan,
    ) {
        let st = self.states[idx];
        let layout_before = if touch.discard {
            ResourceLayout::Undefined
        } else {
            st.layout
        };
        let layout_mismatch = touch.kind != ResourceKind::Buffer && layout_before != touch.layout;
        let has_write = st.last_write_sync != sync::NONE;
        let has_read = st.last_read_sync != sync::NONE;

        let need_barrier = if touch.is_write || touch.discard {
            touch.discard || has_write || has_read || layout_mismatch
        } else {
            has_write || layout_mismatch
        };

        if need_barrier {
            let (sync_before, access_before) =
                Self::hazard_before(&st, touch.is_write || touch.discard, layout_mismatch);
            // Never escalate a local cross-segment transition into a `sync::ALL` drain,
            // and match non-shading accesses (`RENDER_TARGET`/`DEPTH_STENCIL`/`COPY`/
            // `RESOLVE`) to their exact D3D12 sync scopes instead of `sync::ALL_SHADING`.
            let clean_sync_before =
                Self::scoped_sync_for_access_layout(sync_before, access_before, layout_before);
            let clean_sync_after =
                Self::scoped_sync_for_access_layout(touch.sync, touch.access, touch.layout);

            if touch.kind == ResourceKind::Buffer {
                bridge.buffers.push(BufferBarrierOp {
                    resource: touch.resource,
                    range: touch.byte_range,
                    sync_before: clean_sync_before,
                    sync_after: clean_sync_after,
                    access_before,
                    access_after: touch.access,
                });
            } else {
                bridge.textures.push(TextureBarrierOp {
                    resource: touch.resource,
                    range: range_override,
                    sync_before: clean_sync_before,
                    sync_after: clean_sync_after,
                    access_before,
                    access_after: touch.access,
                    layout_before,
                    layout_after: touch.layout,
                    discard: touch.discard,
                    is_split_begin: false,
                    is_split_end: false,
                });
            }
            // Advance authoritative live state past emitted bridge op.
            let st_mut = &mut self.states[idx];
            st_mut.layout = touch.layout;
            st_mut.initialized = true;
            if touch.is_write || touch.discard {
                st_mut.last_write_sync = clean_sync_after;
                st_mut.last_write_access = touch.access;
                st_mut.last_read_sync = sync::NONE;
                st_mut.last_read_access = access::COMMON;
            } else {
                st_mut.last_write_sync = sync::NONE;
                st_mut.last_write_access = access::COMMON;
                st_mut.last_read_sync |= clean_sync_after;
                st_mut.last_read_access |= touch.access;
            }
        } else if !touch.is_write {
            // Pure matching-layout RAR: update cumulative reader bits with 0 barriers.
            let st_mut = &mut self.states[idx];
            st_mut.last_read_sync |= sync::normalize_all(touch.sync);
            st_mut.last_read_access |= touch.access;
        }
    }

    fn apply_segment_finals(&mut self, seg: &SegmentBoundary) {
        if seg.has_aliasing_barrier {
            self.invalidate_all_for_aliasing();
        }
        for touch in &seg.final_touches {
            let idx = self.find_or_insert(touch.resource, touch.kind, touch.range);
            let st = &mut self.states[idx];
            st.initialized = true;
            if touch.kind != ResourceKind::Buffer {
                st.layout = touch.layout;
            }
            let s = sync::normalize_all(touch.sync);
            if touch.is_write || touch.discard {
                st.last_write_sync = s;
                st.last_write_access = touch.access;
                st.last_read_sync = sync::NONE;
                st.last_read_access = access::COMMON;
            } else {
                st.last_write_sync = sync::NONE;
                st.last_write_access = access::COMMON;
                st.last_read_sync |= s;
                st.last_read_access |= touch.access;
            }
            self.sync_overlapping_subresources(touch.resource, idx);
        }
        if let Some(g) = seg.global_barrier {
            self.apply_global(g);
        }
    }
}

/// Convenience one-shot wrapper around [`BridgeSolver::solve_segments`].
pub fn solve_segment_bridges(
    initial_resources: &[(ResourceId, ResourceKind, ResourceLayout)],
    segments: &[SegmentBoundary],
) -> Vec<BoundaryBridgePlan> {
    let mut solver = BridgeSolver::new();
    solver.solve_segments(initial_resources, segments)
}

/// Extracts executable [`BoundaryBridgePlan`] descriptors directly from a
/// compiled [`ScheduledPass`] slice, grouping every cross-pass transition,
/// aliasing activation, global barrier, and `SYNC_SPLIT` end-half into minimal
/// bridge plans inserted between `[Seg_K, Bridge_K, Seg_{K+1}]`.
pub(crate) fn build_boundary_bridges_from_schedule(
    resources: &ResourceArena,
    scheduled: &[ScheduledPass],
) -> Vec<BoundaryBridgePlan> {
    let _ = resources;
    let mut bridges = Vec::new();
    for sp in scheduled {
        if sp.slot == 0 || sp.pre_barriers.is_empty() {
            continue;
        }
        let mut bridge = BoundaryBridgePlan {
            after_segment: sp.slot - 1,
            before_segment: sp.slot,
            ..Default::default()
        };
        for op in &sp.pre_barriers {
            match *op {
                BarrierOp::Global(g) => bridge.globals.push(g),
                BarrierOp::Aliasing(a) => bridge.aliasing.push(a),
                BarrierOp::Buffer(b) => bridge.buffers.push(b),
                BarrierOp::Texture(t) => {
                    if t.is_split_end {
                        bridge.split_end_count += 1;
                    }
                    bridge.textures.push(t);
                }
            }
        }
        if !bridge.is_empty() {
            bridges.push(bridge);
        }
    }
    bridges
}

/// Clean-room D3D12 helper: true iff a null-resource barrier must be lowered as
/// an Enhanced `GLOBAL` barrier group without violating the NVIDIA `SYNC_COPY` +
/// `ACCESS_COMMON` quirk.
#[inline]
pub const fn global_barrier_copy_common_safe(op: GlobalBarrierOp) -> bool {
    !((op.sync_after & sync::COPY) != 0 && op.access_before == access::COMMON)
}

/// Clean-room D3D12 helper: converts a legacy null-resource UAV barrier into a
/// scoped Enhanced `GlobalBarrierOp` (zero `sync::ALL` drain).
#[inline]
pub const fn null_uav_to_global_barrier(compute_only: bool) -> GlobalBarrierOp {
    let scope = if compute_only {
        sync::COMPUTE_SHADING
    } else {
        sync::ALL_SHADING
    };
    GlobalBarrierOp {
        sync_before: scope,
        sync_after: scope,
        access_before: access::UNORDERED_ACCESS,
        access_after: access::UNORDERED_ACCESS,
    }
}

/// Dummy helper referencing `ByteRange` cleanly so docs/callers share exact range types.
#[inline]
pub const fn whole_buffer_range() -> ByteRange {
    ByteRange::ALL
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use crate::types::PassKind;

    #[test]
    fn flat_arena_solves_60_segments_under_budget_with_zero_btreemap() {
        let mut initial = Vec::with_capacity(16);
        for i in 0..16u32 {
            initial.push((
                ResourceId(i),
                ResourceKind::TextureRtDs,
                ResourceLayout::RenderTarget,
            ));
        }
        let mut segments = Vec::with_capacity(60);
        for s in 0..60u32 {
            let r = ResourceId(s % 16);
            let layout = if (s / 16) % 2 == 0 {
                ResourceLayout::RenderTarget
            } else {
                ResourceLayout::ShaderResource
            };
            let is_write = layout == ResourceLayout::RenderTarget;
            let touch = SegmentResourceTouch {
                resource: r,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::single(0, 0),
                byte_range: ByteRange::ALL,
                sync: if is_write {
                    sync::RENDER_TARGET
                } else {
                    sync::PIXEL_SHADING
                },
                access: if is_write {
                    access::RENDER_TARGET
                } else {
                    access::SHADER_RESOURCE
                },
                layout,
                is_write,
                discard: false,
            };
            segments.push(SegmentBoundary {
                segment_id: s,
                kind: PassKind::Graphics,
                first_touches: vec![touch],
                final_touches: vec![touch],
                ..Default::default()
            });
        }

        let mut solver = BridgeSolver::new();
        // Warm backing Vecs once to mirror steady-state per-frame reuse.
        let _ = solver.solve_segments(&initial, &segments);

        let t0 = Instant::now();
        let bridges = solver.solve_segments(&initial, &segments);
        let elapsed = t0.elapsed();

        #[cfg(not(debug_assertions))]
        assert!(
            elapsed.as_micros() < 80,
            "expected < 80 µs over 60 segments, got {elapsed:?}"
        );
        #[cfg(debug_assertions)]
        assert!(
            elapsed.as_micros() < 2_000,
            "debug 60-segment solve unexpectedly slow: {elapsed:?}"
        );
        assert!(!bridges.is_empty());
        assert!(
            bridges.iter().all(|b| !b.has_sync_all_drain()),
            "BoundaryBridgePlan must never emit sync::ALL drains"
        );
    }

    #[test]
    fn bridge_emitted_only_on_layout_mismatch_or_hazard_and_zero_on_matching_rar() {
        let rt = ResourceId(0);
        let initial = [(rt, ResourceKind::TextureRtDs, ResourceLayout::ShaderResource)];
        let read_touch = SegmentResourceTouch {
            resource: rt,
            kind: ResourceKind::TextureRtDs,
            range: SubresourceRange::ALL,
            byte_range: ByteRange::ALL,
            sync: sync::PIXEL_SHADING,
            access: access::SHADER_RESOURCE,
            layout: ResourceLayout::ShaderResource,
            is_write: false,
            discard: false,
        };
        let write_touch = SegmentResourceTouch {
            sync: sync::RENDER_TARGET,
            access: access::RENDER_TARGET,
            layout: ResourceLayout::RenderTarget,
            is_write: true,
            ..read_touch
        };

        // Two matching ShaderResource read segments -> 0 bridges!
        let rar_segs = [
            SegmentBoundary {
                segment_id: 0,
                kind: PassKind::Graphics,
                first_touches: vec![read_touch],
                final_touches: vec![read_touch],
                ..Default::default()
            },
            SegmentBoundary {
                segment_id: 1,
                kind: PassKind::Graphics,
                first_touches: vec![read_touch],
                final_touches: vec![read_touch],
                ..Default::default()
            },
        ];
        assert!(solve_segment_bridges(&initial, &rar_segs).is_empty());

        // ShaderResource read -> RenderTarget write -> 1 exact bridge, zero WAR NO_ACCESS, zero SYNC_ALL.
        let rw_segs = [
            rar_segs[0].clone(),
            SegmentBoundary {
                segment_id: 1,
                kind: PassKind::Graphics,
                first_touches: vec![write_touch],
                final_touches: vec![write_touch],
                ..Default::default()
            },
        ];
        let bridges = solve_segment_bridges(&initial, &rw_segs);
        assert_eq!(bridges.len(), 1);
        assert!(!bridges[0].has_sync_all_drain());
        assert_eq!(bridges[0].textures.len(), 1);
        let t = bridges[0].textures[0];
        assert_eq!(t.layout_before, ResourceLayout::ShaderResource);
        assert_eq!(t.layout_after, ResourceLayout::RenderTarget);
        assert_ne!(t.access_before, access::NO_ACCESS);
    }

    #[test]
    fn clean_room_global_and_aliasing_rules_hold() {
        let g = null_uav_to_global_barrier(true);
        assert_eq!(g.sync_before, sync::COMPUTE_SHADING);
        assert!(global_barrier_copy_common_safe(g));
        assert!(!global_barrier_copy_common_safe(GlobalBarrierOp {
            sync_before: sync::ALL_SHADING,
            sync_after: sync::COPY,
            access_before: access::COMMON,
            access_after: access::COPY_SOURCE,
        }));

        let tex = ResourceId(1);
        let initial = [(tex, ResourceKind::TextureRtDs, ResourceLayout::ShaderResource)];
        let sr_read = SegmentResourceTouch {
            resource: tex,
            kind: ResourceKind::TextureRtDs,
            range: SubresourceRange::ALL,
            byte_range: ByteRange::ALL,
            sync: sync::PIXEL_SHADING,
            access: access::SHADER_RESOURCE,
            layout: ResourceLayout::ShaderResource,
            is_write: false,
            discard: false,
        };
        let segs = [
            SegmentBoundary {
                segment_id: 0,
                kind: PassKind::Graphics,
                final_touches: vec![sr_read],
                has_global_barrier: true,
                global_barrier: Some(g),
                ..Default::default()
            },
            SegmentBoundary {
                segment_id: 1,
                kind: PassKind::Graphics,
                has_aliasing_barrier: true,
                first_touches: vec![sr_read],
                ..Default::default()
            },
        ];
        let bridges = solve_segment_bridges(&initial, &segs);
        assert_eq!(bridges.len(), 1);
        assert_eq!(bridges[0].globals.len(), 1);
        assert_eq!(bridges[0].textures.len(), 1);
        assert_eq!(bridges[0].textures[0].layout_before, ResourceLayout::Undefined);
    }

    #[test]
    fn bridge_reconciles_common_vs_render_target_id1334_across_subresources_with_zero_sync_all() {
        let rt = ResourceId(5);
        let initial = [(rt, ResourceKind::TextureRtDs, ResourceLayout::Common)];
        // Segment 0 writes subresource (0, 0) in RenderTarget layout.
        let seg0 = SegmentBoundary {
            segment_id: 0,
            kind: PassKind::Graphics,
            final_touches: vec![SegmentResourceTouch {
                resource: rt,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::single(0, 0),
                byte_range: ByteRange::ALL,
                sync: sync::RENDER_TARGET,
                access: access::RENDER_TARGET,
                layout: ResourceLayout::RenderTarget,
                is_write: true,
                discard: false,
            }],
            ..Default::default()
        };
        // Segment 1 assumes `Common` on whole resource -> bridge MUST transition
        // `RenderTarget -> Common` with zero `sync::ALL`, curing D3D12 Debug id=1334.
        let seg1 = SegmentBoundary {
            segment_id: 1,
            kind: PassKind::Graphics,
            first_touches: vec![SegmentResourceTouch {
                resource: rt,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::ALL,
                byte_range: ByteRange::ALL,
                sync: sync::PIXEL_SHADING,
                access: access::SHADER_RESOURCE,
                layout: ResourceLayout::Common,
                is_write: false,
                discard: false,
            }],
            ..Default::default()
        };
        let mut solver = BridgeSolver::new();
        let mut out = Vec::new();
        solver.solve_segments_into(&initial, &[seg0, seg1], &mut out);
        assert_eq!(out.len(), 1);
        assert!(!out[0].has_sync_all_drain());
        assert_eq!(out[0].textures.len(), 1);
        assert_eq!(out[0].textures[0].layout_before, ResourceLayout::RenderTarget);
        assert_eq!(out[0].textures[0].layout_after, ResourceLayout::Common);
    }

    #[test]
    fn bridge_reconciles_non_common_stale_layouts_and_narrows_sync_all_legally() {
        let tex = ResourceId(7);
        let initial = [(tex, ResourceKind::TextureRtDs, ResourceLayout::ShaderResource)];
        // Seg 0 writes subresource (0, 0) as RenderTarget with broad `sync::ALL`,
        // leaving the rest of the texture in ShaderResource.
        let seg0 = SegmentBoundary {
            segment_id: 0,
            kind: PassKind::Graphics,
            final_touches: vec![SegmentResourceTouch {
                resource: tex,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::single(0, 0),
                byte_range: ByteRange::ALL,
                sync: sync::ALL,
                access: access::RENDER_TARGET,
                layout: ResourceLayout::RenderTarget,
                is_write: true,
                discard: false,
            }],
            ..Default::default()
        };
        // Seg 1 expects whole texture in non-Common `UnorderedAccess` with `sync::ALL`.
        let seg1 = SegmentBoundary {
            segment_id: 1,
            kind: PassKind::Compute,
            first_touches: vec![SegmentResourceTouch {
                resource: tex,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::ALL,
                byte_range: ByteRange::ALL,
                sync: sync::ALL,
                access: access::UNORDERED_ACCESS,
                layout: ResourceLayout::UnorderedAccess,
                is_write: true,
                discard: false,
            }],
            final_touches: vec![SegmentResourceTouch {
                resource: tex,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::ALL,
                byte_range: ByteRange::ALL,
                sync: sync::COMPUTE_SHADING,
                access: access::UNORDERED_ACCESS,
                layout: ResourceLayout::UnorderedAccess,
                is_write: true,
                discard: false,
            }],
            ..Default::default()
        };
        // Seg 2 assumes stale non-Common `RenderTarget` before transitioning.
        let seg2 = SegmentBoundary {
            segment_id: 2,
            kind: PassKind::Graphics,
            first_touches: vec![SegmentResourceTouch {
                resource: tex,
                kind: ResourceKind::TextureRtDs,
                range: SubresourceRange::ALL,
                byte_range: ByteRange::ALL,
                sync: sync::ALL,
                access: access::COPY_DEST,
                layout: ResourceLayout::CopyDest,
                is_write: true,
                discard: false,
            }],
            ..Default::default()
        };

        let mut solver = BridgeSolver::new();
        let mut out = Vec::new();
        solver.solve_segments_into(&initial, &[seg0, seg1, seg2], &mut out);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|b| !b.has_sync_all_drain()));

        // Bridge 0->1: subresource (0,0) reconciles RenderTarget -> ShaderResource with
        // legal `sync::RENDER_TARGET` before (NOT `ALL_SHADING`) and `sync::NONE/NO_ACCESS`
        // after (curing D3D12 id=1331), followed by whole-range ShaderResource -> UnorderedAccess.
        assert_eq!(out[0].textures.len(), 2);
        let sub_op = out[0].textures[0];
        assert_eq!(sub_op.range, SubresourceRange::single(0, 0));
        assert_eq!(sub_op.layout_before, ResourceLayout::RenderTarget);
        assert_eq!(sub_op.layout_after, ResourceLayout::ShaderResource);
        assert_eq!(sub_op.sync_before, sync::RENDER_TARGET);
        assert_eq!(sub_op.sync_after, sync::NONE);
        assert_eq!(sub_op.access_after, access::NO_ACCESS);

        let whole_op = out[0].textures[1];
        assert_eq!(whole_op.range, SubresourceRange::ALL);
        assert_eq!(whole_op.layout_before, ResourceLayout::ShaderResource);
        assert_eq!(whole_op.layout_after, ResourceLayout::UnorderedAccess);
        assert_eq!(whole_op.sync_after, sync::ALL_SHADING);

        // Bridge 1->2: UnorderedAccess -> CopyDest narrows `sync::ALL` on `COPY_DEST` to `sync::COPY`.
        assert_eq!(out[1].textures.len(), 1);
        let copy_op = out[1].textures[0];
        assert_eq!(copy_op.layout_before, ResourceLayout::UnorderedAccess);
        assert_eq!(copy_op.layout_after, ResourceLayout::CopyDest);
        assert_eq!(copy_op.sync_before, sync::COMPUTE_SHADING);
        assert_eq!(copy_op.sync_after, sync::COPY);
    }
}
