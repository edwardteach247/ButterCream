//! Pure CPU logical draw state mirrored on the title thread during parallel
//! command-list encoding (`LARP_PARALLEL_ENCODE=1`, Phase 19B).

use super::*;

/// Phase 19B: lightweight snapshot of a title root argument for parallel chunk encoding.
#[derive(Clone, Default)]
pub(super) enum LogicalRoot {
    #[default]
    None,
    Table(u64),
    Constants(RootConstants),
    View(u64, u64),
}

/// Phase 19B: pure CPU logical draw state mirrored on the title thread while
/// `LARP_PARALLEL_ENCODE=1` dispatches chunks of commands to `larp-encode-*` workers.
#[derive(Clone, Default)]
pub(crate) struct LogicalState {
    pub(super) hud_radar_group: u8,
    pub(super) ui_halved: bool,
    pub(super) cull_chain_dispatched: bool,
    pub(super) pipeline: usize,
    pub(super) heaps: [usize; 2],
    pub(super) roots: [Vec<LogicalRoot>; 2],
    pub(super) table_slots: [Vec<(u64, Described)>; 2],
    pub(super) vertex: [VertexView; 32],
    pub(super) vertex_mask: u32,
    pub(super) index: IndexView,
    pub(super) targets_set: bool,
    pub(super) target_handles: Vec<u64>,
    pub(super) depth_handle: u64,
    pub(super) target_views: Vec<crate::descriptor::RtvRecord>,
    pub(super) depth_view: Option<crate::descriptor::RtvRecord>,
    pub(super) topology: u32,
    pub(super) topology_set: bool,
    pub(super) viewports: Vec<D3D12_VIEWPORT>,
    pub(super) scissors: Vec<RECT>,
    pub(super) blend: Option<[f32; 4]>,
    pub(super) stencil: Option<u32>,
    pub(super) depth_bounds: Option<[f32; 2]>,
    pub(super) shading_rate: Option<(u32, Option<[u32; 2]>)>,
    pub(super) shading_rate_image: usize,
    pub(super) quad_mask: Option<u64>,
}

impl LogicalState {
    #[cfg(test)]
    pub(crate) fn capture_from(s: &State) -> Self {
        let mut out = Self::default();
        out.capture_from_in_place(s);
        out
    }

    pub(crate) fn capture_from_in_place(&mut self, s: &State) {
        self.hud_radar_group = s.hud_radar_group;
        self.ui_halved = s.ui_halved;
        self.cull_chain_dispatched = s.cull_chain_dispatched;
        self.pipeline = s.pipeline;
        self.heaps = s.heaps.0;
        for c in 0..2 {
            let src_roots = if c == 1 { &s.compute } else { &s.graphics };
            let dst_roots = &mut self.roots[c];
            dst_roots.clear();
            dst_roots.reserve(src_roots.len());
            for (slot, r) in src_roots.iter().enumerate() {
                dst_roots.push(match *r {
                    Root::None => LogicalRoot::None,
                    Root::Table(h) => LogicalRoot::Table(h),
                    Root::Constants => LogicalRoot::Constants(
                        s.root_constants[c].get(slot).cloned().unwrap_or_default(),
                    ),
                    Root::View(a, sz) => LogicalRoot::View(a, sz),
                });
            }
            let src_ts = &s.table_slots[c];
            let dst_ts = &mut self.table_slots[c];
            dst_ts.clear();
            dst_ts.reserve(src_ts.len());
            for st in src_ts {
                if st.state_gen == s.slot_table_gen {
                    dst_ts.push((st.table, st.described));
                } else {
                    dst_ts.push((0, Described::None));
                }
            }
        }
        self.vertex = s.vertex;
        self.vertex_mask = s.vertex_mask;
        self.index = s.index;
        self.targets_set = s.targets_set;
        self.target_handles.clear();
        self.target_handles.extend_from_slice(&s.target_handles);
        self.depth_handle = s.depth_handle;
        self.target_views.clear();
        self.target_views.extend_from_slice(&s.target_views);
        self.depth_view = s.depth_view;
        self.topology = s.topology;
        self.topology_set = s.topology_set;
        self.viewports.clear();
        self.viewports.extend_from_slice(&s.viewports);
        self.scissors.clear();
        self.scissors.extend_from_slice(&s.scissors);
        self.blend = s.blend;
        self.stencil = s.stencil;
        self.depth_bounds = s.depth_bounds;
        self.shading_rate = s.shading_rate;
        self.shading_rate_image = s.shading_rate_image;
        self.quad_mask = s.quad_mask;
    }

    /// Copies `self` into `dst`, reusing `dst`'s existing `Vec` capacities.
    pub(crate) fn clone_into(&self, dst: &mut Self) {
        dst.hud_radar_group = self.hud_radar_group;
        dst.ui_halved = self.ui_halved;
        dst.cull_chain_dispatched = self.cull_chain_dispatched;
        dst.pipeline = self.pipeline;
        dst.heaps = self.heaps;
        for c in 0..2 {
            dst.roots[c].clone_from(&self.roots[c]);
            dst.table_slots[c].clear();
            dst.table_slots[c].extend_from_slice(&self.table_slots[c]);
        }
        dst.vertex = self.vertex;
        dst.vertex_mask = self.vertex_mask;
        dst.index = self.index;
        dst.targets_set = self.targets_set;
        dst.target_handles.clear();
        dst.target_handles.extend_from_slice(&self.target_handles);
        dst.depth_handle = self.depth_handle;
        dst.target_views.clear();
        dst.target_views.extend_from_slice(&self.target_views);
        dst.depth_view = self.depth_view;
        dst.topology = self.topology;
        dst.topology_set = self.topology_set;
        dst.viewports.clear();
        dst.viewports.extend_from_slice(&self.viewports);
        dst.scissors.clear();
        dst.scissors.extend_from_slice(&self.scissors);
        dst.blend = self.blend;
        dst.stencil = self.stencil;
        dst.depth_bounds = self.depth_bounds;
        dst.shading_rate = self.shading_rate;
        dst.shading_rate_image = self.shading_rate_image;
        dst.quad_mask = self.quad_mask;
    }

    pub(crate) fn clear(&mut self) {
        self.hud_radar_group = 0;
        self.ui_halved = false;
        self.cull_chain_dispatched = false;
        self.pipeline = 0;
        self.heaps = [0; 2];
        self.roots[0].clear();
        self.roots[1].clear();
        self.table_slots[0].clear();
        self.table_slots[1].clear();
        let mut m = self.vertex_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            self.vertex[i] = VertexView::default();
            m &= m - 1;
        }
        self.vertex_mask = 0;
        self.index = IndexView::default();
        self.targets_set = false;
        self.target_handles.clear();
        self.depth_handle = 0;
        self.target_views.clear();
        self.depth_view = None;
        self.topology = 0;
        self.topology_set = false;
        self.viewports.clear();
        self.scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.shading_rate = None;
        self.shading_rate_image = 0;
        self.quad_mask = None;
    }

    /// Installs this logical snapshot onto `s`, leaving host-side caches dirty
    /// so the next draw/dispatch binds everything cleanly on a fresh `HostList`.
    pub(crate) fn apply_to(&self, s: &mut State) {
        s.hud_radar_group = self.hud_radar_group;
        s.ui_halved = self.ui_halved;
        s.cull_chain_dispatched = self.cull_chain_dispatched;
        let _ = s.set_pipeline(self.pipeline as This);
        // Restore quad mask AFTER `set_pipeline` (which clears `quad_mask`).
        s.quad_mask = self.quad_mask;
        s.quad_classed = None;
        s.heaps = HeapPair(self.heaps);
        s.heap_tables = Default::default();
        for c in 0..2 {
            let dst_roots = if c == 1 { &mut s.compute } else { &mut s.graphics };
            dst_roots.clear();
            dst_roots.reserve(self.roots[c].len());
            let dst_consts = &mut s.root_constants[c];
            if dst_consts.len() < self.roots[c].len() {
                dst_consts.resize_with(self.roots[c].len(), RootConstants::default);
            }
            for (slot, r) in self.roots[c].iter().enumerate() {
                match r {
                    LogicalRoot::None => dst_roots.push(Root::None),
                    LogicalRoot::Table(h) => dst_roots.push(Root::Table(*h)),
                    LogicalRoot::Constants(rc) => {
                        dst_consts[slot].clone_from(rc);
                        dst_roots.push(Root::Constants);
                    }
                    LogicalRoot::View(a, sz) => dst_roots.push(Root::View(*a, *sz)),
                }
            }
            let dst_ts = &mut s.table_slots[c];
            if dst_ts.len() < self.table_slots[c].len() {
                dst_ts.resize_with(self.table_slots[c].len(), SlotTable::default);
            }
            for (slot, &(table, described)) in self.table_slots[c].iter().enumerate() {
                let at = &mut dst_ts[slot];
                at.sync_gen(s.slot_table_gen);
                at.table = table;
                at.described = described;
                at.built.made = false;
                at.dirty = true;
                at.cached_bytes = usize::MAX;
                if slot < 64 {
                    s.table_slots_dirty[c] |= 1u64 << slot;
                } else {
                    s.table_slots_dirty_hi = true;
                }
            }
            for at in &mut dst_ts[self.table_slots[c].len()..] {
                at.forget();
                at.state_gen = s.slot_table_gen;
            }
            s.table_gen[c] = s.table_gen[c].wrapping_add(1);
            s.constants_gen[c] = s.constants_gen[c].wrapping_add(1);
        }
        s.vertex = self.vertex;
        s.vertex_mask = self.vertex_mask;
        s.index = self.index;
        s.input_vertex = None;
        s.input_index = None;
        if let Some(m) = s.ia_mirror.as_deref_mut() {
            m.forget();
        }
        if self.targets_set {
            s.set_targets_resolved(
                &self.target_handles,
                self.depth_handle,
                &self.target_views,
                self.depth_view,
            );
        } else {
            s.targets_set = false;
            s.target_handles.clear();
            s.depth_handle = 0;
            s.target_views.clear();
            s.depth_view = None;
            s.targets.clear();
            s.depth = 0;
            s.targets_key = 0;
            s.targets_noted = None;
        }
        s.discard_tainted_list = 0;
        s.discard_tainted_epoch = 0;
        s.topology = self.topology;
        s.topology_set = self.topology_set;
        s.viewports.clear();
        s.viewports.extend_from_slice(&self.viewports);
        s.scissors.clear();
        s.scissors.extend_from_slice(&self.scissors);
        s.blend = self.blend;
        s.stencil = self.stencil;
        s.depth_bounds = self.depth_bounds;
        s.shading_rate = self.shading_rate;
        s.shading_rate_image = self.shading_rate_image;
        s.vrs_bound = None;
        s.dirty = true;
        s.set_again_pending();
    }

    #[inline]
    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
        self.quad_mask = None;
    }

    #[inline]
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
    }

    #[inline]
    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let mut next = [0usize; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                next[usize::from(samplers)] = h as usize;
            }
        }
        self.heaps = next;
    }

    #[inline]
    pub(crate) fn set_table_with_layout(&mut self, compute: bool, slot: u32, handle: u64, layout: Option<u64>) {
        let c = usize::from(compute);
        let s = slot as usize;
        let ts = &mut self.table_slots[c];
        if ts.len() <= s {
            ts.resize(s + 1, (0, Described::None));
        }
        if let Some(layout) = layout {
            ts[s] = (handle, Described::Transient(layout));
        } else if ts[s].0 != handle || ts[s].1 == Described::None {
            ts[s] = (handle, crate::tablefill::unfilled(handle));
        }
        let roots = &mut self.roots[c];
        if roots.len() <= s {
            roots.resize(s + 1, LogicalRoot::None);
        }
        roots[s] = LogicalRoot::Table(handle);
    }

    #[inline]
    pub(crate) fn set_tables_batch(&mut self, compute: bool, entries: &[crate::list::DirectTableEntry]) {
        for e in entries {
            let layout = (e.layout != 0).then_some(e.layout);
            self.set_table_with_layout(compute, e.slot, e.handle, layout);
        }
    }

    #[inline]
    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        let c = usize::from(compute);
        let s = slot as usize;
        let roots = &mut self.roots[c];
        if roots.len() <= s {
            roots.resize(s + 1, LogicalRoot::None);
        }
        roots[s] = LogicalRoot::View(address, size);
    }

    #[inline]
    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let c = usize::from(compute);
        let s = slot as usize;
        let roots = &mut self.roots[c];
        if roots.len() <= s {
            roots.resize(s + 1, LogicalRoot::None);
        }
        match &mut roots[s] {
            LogicalRoot::Constants(rc) => {
                let _ = rc.write(offset as usize, values, false);
            }
            slot_root => {
                let mut rc = RootConstants::default();
                let _ = rc.write(offset as usize, values, true);
                *slot_root = LogicalRoot::Constants(rc);
            }
        }
    }

    #[inline]
    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, &v) in views.iter().enumerate() {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx) {
                *slot = v;
                self.vertex_mask |= 1u32 << idx;
            }
        }
    }

    #[inline]
    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for i in 0..count as usize {
            let idx = start as usize + i;
            if let Some(slot) = self.vertex.get_mut(idx) {
                *slot = VertexView::default();
                self.vertex_mask &= !(1u32 << idx);
            } else {
                break;
            }
        }
    }

    #[inline]
    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    #[inline]
    pub(crate) fn set_targets_resolved(
        &mut self,
        handles: &[u64],
        depth: u64,
        views: &[crate::descriptor::RtvRecord],
        depth_view: Option<crate::descriptor::RtvRecord>,
    ) {
        self.targets_set = true;
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.target_views.clear();
        self.target_views.extend_from_slice(views);
        self.depth_view = depth_view;
    }

    #[inline]
    pub(crate) fn set_topology(&mut self, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
    }

    #[inline]
    pub(crate) fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
    }

    #[inline]
    pub(crate) fn set_scissors(&mut self, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
    }

    #[inline]
    pub(crate) fn set_blend_factor(&mut self, factor: Option<[f32; 4]>) {
        self.blend = factor;
    }

    #[inline]
    pub(crate) fn set_stencil_ref(&mut self, reference: u32) {
        self.stencil = Some(reference);
    }

    #[inline]
    pub(crate) fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
    }

    #[inline]
    pub(crate) fn set_shading_rate(&mut self, base: u32, combiners: Option<[u32; 2]>) {
        self.shading_rate = Some((base, combiners));
    }

    #[inline]
    pub(crate) fn set_shading_rate_image(&mut self, image: This) {
        self.shading_rate_image = image as usize;
    }
}
