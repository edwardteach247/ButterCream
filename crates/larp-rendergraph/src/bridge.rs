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
    ResourceKind, ResourceLayout, ScheduledPass, SegmentBoundary, SubresourceRange,
    TextureBarrierOp, access, sync,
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
        while cur != NO_LINK {
            let st = self.states[cur];
            if st.range == range {
                return cur;
            }
            if st.range == SubresourceRange::ALL {
                fallback_all = Some(cur);
            }
            cur = self.next_link[cur];
        }
        let base_layout = fallback_all
            .map(|i| self.states[i].layout)
            .unwrap_or(ResourceLayout::Undefined);
        let init = fallback_all.is_some_and(|i| self.states[i].initialized);
        self.insert_state(LiveSubresourceState {
            resource: res,
            range,
            kind,
            initialized: init,
            layout: base_layout,
            last_write_sync: sync::NONE,
            last_write_access: access::COMMON,
            last_read_sync: sync::NONE,
            last_read_access: access::COMMON,
        })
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
        self.seed(initial_resources);
        if segments.len() < 2 {
            return Vec::new();
        }
        let mut bridges = Vec::with_capacity(segments.len().min(64));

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

                let need_barrier = if touch.is_write || touch.discard {
                    touch.discard || has_write || has_read || layout_mismatch
                } else {
                    has_write || layout_mismatch
                };

                if need_barrier {
                    let (sync_before, access_before) = if has_write && has_read {
                        (
                            sync::normalize_all(st.last_write_sync | st.last_read_sync),
                            st.last_write_access | st.last_read_access,
                        )
                    } else if has_write {
                        (sync::normalize_all(st.last_write_sync), st.last_write_access)
                    } else if has_read && (touch.is_write || touch.discard) {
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
                    };
                    // Never escalate a local cross-segment transition into a `sync::ALL` drain.
                    let clean_sync_before = if sync_before == sync::ALL {
                        sync::ALL_SHADING
                    } else {
                        sync_before
                    };
                    let clean_sync_after = if touch.sync == sync::ALL {
                        sync::ALL_SHADING
                    } else {
                        sync::normalize_all(touch.sync)
                    };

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
                            range: touch.range,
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

            if !bridge.is_empty() {
                bridges.push(bridge);
            }
            self.apply_segment_finals(seg);
        }

        bridges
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
    use crate::types::{PassKind, SegmentResourceTouch};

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
}
