//! Multi-Draw ExecuteIndirect (`MdeiRun`) batching, window-visibility latching,
//! MDEI emission/flushing, and prepass pass-hoist batching.

use super::*;

/// Maximum draws buffered into a single MDEI `ExecuteIndirect(N)` batch.
pub(super) const MDEI_MAX_BATCH: usize = 512;

/// One root-constant parameter snapshot captured during MDEI batching.
#[derive(Clone, Copy)]
pub(super) struct MdeiConstSnap {
    pub(super) param: u8,
    pub(super) len: u8,
    pub(super) diff_start: u8,
    pub(super) diff_end: u8,
    pub(super) words: [u32; SENT_WORDS_INLINE],
}

impl Default for MdeiConstSnap {
    fn default() -> Self {
        Self {
            param: u8::MAX,
            len: 0,
            diff_start: 0,
            diff_end: 0,
            words: [0; SENT_WORDS_INLINE],
        }
    }
}

/// Captures root argument changes (`SRV`, `CBV`, `UAV`, `CONSTANT`) for Draws #1..#(N-1)
/// inside `Sent` without mutating `Sent` or emitting D3D12 `Set*Root*` calls onto `list.list`.
#[derive(Default)]
pub(super) struct MdeiRootCapture {
    /// `(param, desc_kind /* MDEI_DESC_SRV|CBV|UAV */, gpu_va)`.
    pub(super) descs: [(u8, u8, u64); crate::indirect::MDEI_MAX_DESCS],
    pub(super) desc_len: u8,
    pub(super) desc_mask: u64,
    pub(super) consts: [MdeiConstSnap; crate::indirect::MDEI_MAX_CONSTS],
    pub(super) const_len: u8,
    pub(super) const_mask: u64,
    pub(super) table_changed: bool,
    pub(super) incompatible: bool,
}

/// Captures VBV / IBV input-assembler changes for Draws #1..#(N-1) (`V3-4.2`,
/// graphics `DRAW` / `DRAW_INDEXED` only).
#[derive(Clone, Copy)]
pub(super) struct MdeiInputCapture {
    pub(super) ibv: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub(super) vbvs: [(u8, D3D12_VERTEX_BUFFER_VIEW); crate::indirect::MDEI_MAX_VBVS],
    pub(super) vbv_len: u8,
    pub(super) vbv_mask: u32,
}

impl Default for MdeiInputCapture {
    fn default() -> Self {
        Self {
            ibv: None,
            vbvs: [(0, D3D12_VERTEX_BUFFER_VIEW::default()); crate::indirect::MDEI_MAX_VBVS],
            vbv_len: 0,
            vbv_mask: 0,
        }
    }
}

/// Extracts up to `N` root parameter indices in strictly ascending order from a
/// 64-bit parameter bitmask (`SENT_INLINE == 64`).
#[inline(always)]
pub(super) fn unpack_mdei_mask<const N: usize>(mut mask: u64) -> ([u8; N], u8) {
    let mut out = [0u8; N];
    let mut n = 0u8;
    while mask != 0 && usize::from(n) < N {
        out[n as usize] = mask.trailing_zeros() as u8;
        n += 1;
        mask &= mask - 1;
    }
    (out, n)
}

#[inline(always)]
pub(super) fn unpack_mdei_vbv_mask(mut mask: u32) -> ([u8; crate::indirect::MDEI_MAX_VBVS], u8) {
    let mut out = [0u8; crate::indirect::MDEI_MAX_VBVS];
    let mut n = 0u8;
    while mask != 0 && usize::from(n) < crate::indirect::MDEI_MAX_VBVS {
        out[n as usize] = mask.trailing_zeros() as u8;
        n += 1;
        mask &= mask - 1;
    }
    (out, n)
}

#[inline(always)]
pub(super) fn vbv_eq(a: D3D12_VERTEX_BUFFER_VIEW, b: D3D12_VERTEX_BUFFER_VIEW) -> bool {
    a.BufferLocation == b.BufferLocation
        && a.SizeInBytes == b.SizeInBytes
        && a.StrideInBytes == b.StrideInBytes
}

#[inline(always)]
pub(super) fn ibv_eq(a: D3D12_INDEX_BUFFER_VIEW, b: D3D12_INDEX_BUFFER_VIEW) -> bool {
    a.BufferLocation == b.BufferLocation && a.SizeInBytes == b.SizeInBytes && a.Format == b.Format
}

/// Compact reference to a captured root-constant snapshot stored inside
/// `MdeiRun::const_words` (8 bytes instead of 100 bytes per entry).
#[derive(Clone, Copy, Default)]
pub(super) struct MdeiConstRef {
    pub(super) param: u8,
    pub(super) len: u8,
    pub(super) diff_start: u8,
    pub(super) diff_end: u8,
    pub(super) words_off: u32,
}

/// Max VBV slot index tracked inline inside `MdeiRun` (`0..8`, 128 B instead of 512 B).
pub(super) const MDEI_VBV_SLOTS_TRACKED: usize = 8;
pub(super) const MDEI_VBV_TRACKED_MASK: u32 = (1u32 << MDEI_VBV_SLOTS_TRACKED) - 1;

/// One draw entry stored inside `MdeiRun` (`draws[0]` has empty deltas because
/// `Sent` and `MdeiRun::base_vbvs`/`base_ibv` hold Draw #0's exact baseline until flush!).
pub(super) struct MdeiDrawEntry {
    pub(super) src_at: u64,
    pub(super) desc_addrs: [u64; crate::indirect::MDEI_MAX_DESCS],
    pub(super) consts: [MdeiConstRef; crate::indirect::MDEI_MAX_CONSTS],
    /// Inline draw arguments for Direct MDEI (`DrawInstanced`: 4 dwords,
    /// `DrawIndexedInstanced`: 5 dwords); unused when `MdeiRun::direct == false`.
    pub(super) direct_args: [u32; 5],
    /// Index into `MdeiRun::vbv_entries` for this draw's VBV deltas (`V3-4.2`).
    pub(super) vbv_off: u32,
    pub(super) src_buf_idx: u16,
    /// Index into `MdeiRun::ibv_entries` (`u16::MAX` = no IBV delta).
    pub(super) ibv_idx: u16,
    pub(super) desc_params: [u8; crate::indirect::MDEI_MAX_DESCS],
    pub(super) desc_len: u8,
    pub(super) const_len: u8,
    pub(super) vbv_len: u8,
}

pub(super) const WINDOW_VIS_MAX_BUFS: usize = 8;

/// Deferred `Wait::WindowVisibility` latch for consecutive
/// `CS_DistanceWindowEmissivesCulling` (`a1f6cdf8874960a9`) dispatches (`#3622`, `V5-A2`):
/// coalesces the post-dispatch barrier across consecutive direct, indirect, and
/// MDEI-batched `a1f6cdf8` dispatches, tracking exact written UAV output buffers
/// (stored at the cold tail of `MdeiRun`) with fail-closed fallback to global
/// `Wait::WindowVisibility`, and flushing strictly before any non-matching
/// dispatch, draw, mesh dispatch, barrier, copy, clear, resolve, cut, or close.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WindowVisibilityLatch {
    pub(super) pending: bool,
    pub(super) fallback_global: bool,
    pub(super) buf_len: u8,
    pub(super) list_id: u64,
}

const _: () = assert!(size_of::<WindowVisibilityLatch>() == 16);

#[derive(Debug, PartialEq, Eq)]
pub(super) enum WindowVisFlush {
    None,
    Global,
    Scoped([*mut std::ffi::c_void; WINDOW_VIS_MAX_BUFS], usize),
}

impl WindowVisibilityLatch {
    #[inline(always)]
    pub(super) fn is_pending(&self) -> bool {
        self.pending
    }

    #[cfg(test)]
    #[inline(always)]
    pub(super) fn arm(&mut self, list_id: u64) {
        self.pending = true;
        self.fallback_global = true;
        self.buf_len = 0;
        self.list_id = list_id;
    }

    #[inline(always)]
    pub(super) fn clear(&mut self) {
        self.pending = false;
        self.fallback_global = false;
        self.buf_len = 0;
        self.list_id = 0;
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn take_for_list(&mut self, list_id: u64) -> bool {
        if !self.pending {
            return false;
        }
        let matches = self.list_id == list_id;
        self.clear();
        matches
    }

    #[inline]
    pub(super) fn should_flush_before(&self, mdei_active_window_vis: bool, is_window_vis: bool) -> bool {
        !is_window_vis && (self.pending || mdei_active_window_vis)
    }
}

pub(super) struct MdeiRun {
    pub(super) active: bool,
    /// True while `State::prepass_queue` holds deferred pre-pass indirect draws
    /// awaiting a single coalesced `hoist_pass_gathers` strictly before Draw #0.
    pub(super) prepass_pending: bool,
    /// True while `State::expanded_batch` holds direct Tier-B `ExpandedCs` draws
    /// whose CS expansion already ran and await one shared `cs_to_vs_global_barrier()`
    /// followed by their pull-VS `DrawInstanced` calls.
    pub(super) expanded_pending: bool,
    /// Deferred `Wait::WindowVisibility` latch co-located with `active` on CL0 so
    /// `has_pending_mdei()` / `flush_mdei()` stay a single cache-line check.
    pub(super) window_vis_latch: WindowVisibilityLatch,
    /// True when the active compute MDEI run dispatches `a1f6cdf8874960a9`
    /// (`p.window_visibility_barrier`), arming `window_vis_latch` on flush.
    pub(super) window_visibility_barrier: bool,
    /// True when compacting direct `DrawInstanced`/`DrawIndexedInstanced` calls
    /// straight into the persistently-mapped upload ring (ZERO prelude compute
    /// gather, ZERO UAV->INDIRECT barrier, ZERO `has_prior_indirect_hazard` gate!).
    pub(super) direct: bool,
    /// `V3-4.2`: True when an earlier producer on THIS `HostList` could have written
    /// a source indirect buffer in this run — emits an in-line mid-list `gather_cs`
    /// + barriers + pipeline restoration right before `ExecuteIndirect(N)` instead
    /// of prelude hoisting (unlocking `skip_prior_write` draws!).
    pub(super) inline_gather: bool,
    /// `V5-D3`: True when a prior-written indirect run starts strictly at a graphics
    /// render-pass boundary (`!pass_has_drawn` + `LARP_MDEI_PASS_HOIST`) and hoists
    /// its `gather_cs` batch right before the render pass's first draw via
    /// [`crate::indirect::hoist_pass_gathers`] without any mid-pass Gfx<->Compute switch.
    pub(super) pass_hoist: bool,
    pub(super) list_id: u64,
    pub(super) part: u64,
    pub(super) indirect_epoch: u64,
    pub(super) pso_raw: usize,
    pub(super) root_raw: usize,
    pub(super) kind: u32,
    pub(super) stride: u32,
    pub(super) compute: bool,
    pub(super) writes_uav: bool,
    pub(super) plain_sig_raw: usize,
    /// Non-zero when batching Tier-A `CornerVs` indirect draws via `CORNER_MDEI_GATHER_SOURCE`.
    pub(super) corner_verts_per_group: u32,
    /// Draw #0's source stride for solo (`n == 1`) `corner_indirect_cache` lookup/expand.
    pub(super) corner_d0_stride: u32,
    /// Draw #0's title `arguments` address for solo (`n == 1`) `corner_indirect_cache` lookup/expand.
    pub(super) corner_d0_arguments: u64,
    /// Snapshot of `State::table_gen` / `constants_gen` / `view_gen` at Draw #0
    /// so table changes flush BEFORE calling `bind_inner` (killing 2x `bind_inner`),
    /// and pure root-constant/root-SRV appends skip `bind_inner` completely!
    pub(super) table_gen: u64,
    pub(super) constants_gen: u64,
    pub(super) view_gen: u64,
    /// Bitmask of root table slots actually read by `p.stages` (tables + `RootType::Table` user_data).
    pub(super) used_table_mask: u64,
    pub(super) fast_append_ok: bool,
    pub(super) all_srvs_cached: bool,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) live_serial: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) moved_domains: [u64; 3],
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) seq: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) opened: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) refresh_epoch: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) tex_writes: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) frame: u64,
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) persistent_ids: [u32; 4],
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) persistent_writes: [u64; 4],
    #[cfg_attr(feature = "diagnostics", allow(dead_code))]
    pub(super) persistent_len: u8,
    /// Running 64-bit bitmask of varying root descriptor (`SRV`/`CBV`/`UAV`) params.
    pub(super) union_desc_mask: u64,
    /// Running 64-bit bitmask of varying root-constant parameter indices.
    pub(super) union_const_mask: u64,
    /// Running 32-bit bitmask of varying VBV slots (`popcnt <= MDEI_MAX_VBVS`).
    pub(super) union_vbv_mask: u32,
    /// True if any draw in this run changed the bound index buffer.
    pub(super) union_has_ibv: bool,
    /// Last VBVs (slots 0..8) / IBV bound via `IASetVertexBuffers` / `IASetIndexBuffer`.
    pub(super) last_bound_vbvs: [D3D12_VERTEX_BUFFER_VIEW; MDEI_VBV_SLOTS_TRACKED],
    pub(super) last_bound_ibv: D3D12_INDEX_BUFFER_VIEW,
    /// Draw #0's baseline VBVs (slots 0..8) / IBV snapshotted at run start.
    pub(super) base_vbvs: [D3D12_VERTEX_BUFFER_VIEW; MDEI_VBV_SLOTS_TRACKED],
    pub(super) base_ibv: D3D12_INDEX_BUFFER_VIEW,
    /// Draw #0's fixed-function graphics state captured at `start_indirect_mdei_run`
    /// so later `with_state_only` mutations (e.g. Draw #(K+1)'s `set_scissors` /
    /// `set_stencil_ref`) cannot leak into Draw #0..#K's `PrepassDrawEntry`.
    pub(super) ff_snap: Option<Box<PrepassFfSnapshot>>,
    /// Raw `ID3D12Resource` pointers for indirect argument buffers (kept alive by
    /// `list.hold_copy` / `rect_indirect_cache` until flush; avoids per-run COM AddRef/Release).
    pub(super) buf_raws: Vec<usize>,
    pub(super) draws: Vec<MdeiDrawEntry>,
    /// Flat packed captured root-constant words referenced by `MdeiConstRef`.
    pub(super) const_words: Vec<u32>,
    /// Flat packed captured VBV deltas `(slot, view)` referenced by `MdeiDrawEntry::vbv_off`.
    pub(super) vbv_entries: Vec<(u8, D3D12_VERTEX_BUFFER_VIEW)>,
    /// Flat packed captured IBV deltas referenced by `MdeiDrawEntry::ibv_idx`.
    pub(super) ibv_entries: Vec<D3D12_INDEX_BUFFER_VIEW>,
    /// Reusable scratch buffer for packing prefix/direct command dwords at flush time.
    pub(super) prefix_scratch: Vec<u32>,
    /// Reusable scratch buffer for `(src_buf_idx, src_at)` pairs at flush time.
    pub(super) entry_scratch: Vec<(u16, u64)>,
    /// Reusable scratch buffers for in-line mid-list `gather_cs` upload & per-source job spans.
    pub(super) inline_words: Vec<u32>,
    pub(super) inline_src_groups: Vec<(usize, u32, u32)>,
    /// Reusable scratch buffer of per-draw source offsets for `PassGatherBatch::push_run` (`V5-D3`).
    pub(super) pass_hoist_offsets: Vec<u64>,
    /// Captured host `ID3D12Resource` pointers for scoped `WindowVisibility` buffer barriers
    /// (`V5-A2`, cold tail of `MdeiRun` — untouched unless `a1f6cdf8874960a9` runs).
    pub(super) window_vis_bufs: [usize; WINDOW_VIS_MAX_BUFS],
    /// Accumulated output buffers for an active MDEI `a1f6cdf8874960a9` batch.
    pub(super) mdei_window_vis_bufs: [usize; WINDOW_VIS_MAX_BUFS],
    pub(super) mdei_window_vis_len: u8,
    pub(super) mdei_window_vis_fallback: bool,
}

impl Default for MdeiRun {
    fn default() -> Self {
        Self {
            active: false,
            prepass_pending: false,
            expanded_pending: false,
            window_vis_latch: WindowVisibilityLatch::default(),
            window_visibility_barrier: false,
            direct: false,
            inline_gather: false,
            pass_hoist: false,
            list_id: 0,
            part: 0,
            indirect_epoch: 0,
            pso_raw: 0,
            root_raw: 0,
            kind: 0,
            stride: 0,
            compute: false,
            writes_uav: false,
            plain_sig_raw: 0,
            corner_verts_per_group: 0,
            corner_d0_stride: 0,
            corner_d0_arguments: 0,
            table_gen: 0,
            constants_gen: 0,
            view_gen: 0,
            used_table_mask: 0,
            fast_append_ok: false,
            all_srvs_cached: false,
            live_serial: 0,
            moved_domains: [0; 3],
            seq: 0,
            opened: 0,
            refresh_epoch: 0,
            tex_writes: 0,
            frame: 0,
            persistent_ids: [0; 4],
            persistent_writes: [0; 4],
            persistent_len: 0,
            union_desc_mask: 0,
            union_const_mask: 0,
            union_vbv_mask: 0,
            union_has_ibv: false,
            last_bound_vbvs: [D3D12_VERTEX_BUFFER_VIEW::default(); MDEI_VBV_SLOTS_TRACKED],
            last_bound_ibv: D3D12_INDEX_BUFFER_VIEW::default(),
            base_vbvs: [D3D12_VERTEX_BUFFER_VIEW::default(); MDEI_VBV_SLOTS_TRACKED],
            base_ibv: D3D12_INDEX_BUFFER_VIEW::default(),
            ff_snap: None,
            buf_raws: Vec::new(),
            draws: Vec::new(),
            const_words: Vec::new(),
            vbv_entries: Vec::new(),
            ibv_entries: Vec::new(),
            prefix_scratch: Vec::new(),
            entry_scratch: Vec::new(),
            inline_words: Vec::new(),
            inline_src_groups: Vec::new(),
            pass_hoist_offsets: Vec::new(),
            window_vis_bufs: [0; WINDOW_VIS_MAX_BUFS],
            mdei_window_vis_bufs: [0; WINDOW_VIS_MAX_BUFS],
            mdei_window_vis_len: 0,
            mdei_window_vis_fallback: false,
        }
    }
}

impl MdeiRun {
    #[inline]
    pub(super) fn clear_for_reuse(&mut self) {
        self.active = false;
        self.window_visibility_barrier = false;
        self.mdei_window_vis_len = 0;
        self.mdei_window_vis_fallback = false;
        self.direct = false;
        self.inline_gather = false;
        self.pass_hoist = false;
        self.corner_verts_per_group = 0;
        self.corner_d0_stride = 0;
        self.corner_d0_arguments = 0;
        self.fast_append_ok = false;
        self.all_srvs_cached = false;
        self.persistent_len = 0;
        self.union_desc_mask = 0;
        self.union_const_mask = 0;
        self.union_vbv_mask = 0;
        self.union_has_ibv = false;
        self.buf_raws.clear();
        self.draws.clear();
        self.const_words.clear();
        self.vbv_entries.clear();
        self.ibv_entries.clear();
        if let Some(snap) = self.ff_snap.as_deref_mut() {
            snap.valid = false;
            snap.vrs_bound = None;
        }
    }

    pub(super) fn arm_window_visibility(&mut self, list_id: u64, bufs: Option<&[usize]>) {
        if !self.window_vis_latch.pending || self.window_vis_latch.list_id != list_id {
            self.window_vis_latch.pending = true;
            self.window_vis_latch.list_id = list_id;
            self.window_vis_latch.buf_len = 0;
            self.window_vis_latch.fallback_global = false;
        }
        let Some(bufs) = bufs.filter(|b| !b.is_empty()) else {
            self.window_vis_latch.fallback_global = true;
            return;
        };
        if self.window_vis_latch.fallback_global {
            return;
        }
        let mut len = self.window_vis_latch.buf_len as usize;
        for &raw in bufs {
            if raw == 0 {
                self.window_vis_latch.fallback_global = true;
                return;
            }
            if self.window_vis_bufs[..len].contains(&raw) {
                continue;
            }
            if len >= WINDOW_VIS_MAX_BUFS {
                self.window_vis_latch.fallback_global = true;
                return;
            }
            self.window_vis_bufs[len] = raw;
            len += 1;
        }
        self.window_vis_latch.buf_len = len as u8;
    }

    pub(super) fn record_mdei_window_visibility(&mut self, bufs: Option<&[usize]>) {
        let Some(bufs) = bufs.filter(|b| !b.is_empty()) else {
            self.mdei_window_vis_fallback = true;
            return;
        };
        if self.mdei_window_vis_fallback {
            return;
        }
        let mut len = self.mdei_window_vis_len as usize;
        for &raw in bufs {
            if raw == 0 {
                self.mdei_window_vis_fallback = true;
                return;
            }
            if self.mdei_window_vis_bufs[..len].contains(&raw) {
                continue;
            }
            if len >= WINDOW_VIS_MAX_BUFS {
                self.mdei_window_vis_fallback = true;
                return;
            }
            self.mdei_window_vis_bufs[len] = raw;
            len += 1;
        }
        self.mdei_window_vis_len = len as u8;
    }

    pub(super) fn take_mdei_window_vis_bufs(&self) -> Option<([usize; WINDOW_VIS_MAX_BUFS], usize)> {
        let len = self.mdei_window_vis_len as usize;
        if self.mdei_window_vis_fallback || len == 0 || len > WINDOW_VIS_MAX_BUFS {
            None
        } else {
            Some((self.mdei_window_vis_bufs, len))
        }
    }

    pub(super) fn take_window_visibility_for_list(&mut self, list_id: u64) -> WindowVisFlush {
        if !self.window_vis_latch.pending {
            return WindowVisFlush::None;
        }
        let matches = self.window_vis_latch.list_id == list_id;
        let fallback = self.window_vis_latch.fallback_global;
        let len = self.window_vis_latch.buf_len as usize;
        self.window_vis_latch.clear();
        if !matches {
            return WindowVisFlush::None;
        }
        if fallback || len == 0 || len > WINDOW_VIS_MAX_BUFS {
            return WindowVisFlush::Global;
        }
        let mut out = [std::ptr::null_mut(); WINDOW_VIS_MAX_BUFS];
        for (dst, &raw) in out.iter_mut().zip(&self.window_vis_bufs[..len]) {
            *dst = raw as *mut std::ffi::c_void;
        }
        WindowVisFlush::Scoped(out, len)
    }

    /// Returns true if adding `cap`'s varying root descriptor and constant parameter
    /// indices (and `in_cap`'s VBV slots) stays within `MdeiSigKey` limits.
    #[inline(always)]
    pub(super) fn can_accept_capture(&self, cap: &MdeiRootCapture, in_cap: &MdeiInputCapture) -> bool {
        (self.union_desc_mask | cap.desc_mask).count_ones() <= crate::indirect::MDEI_MAX_DESCS as u32
            && (self.union_const_mask | cap.const_mask).count_ones() <= crate::indirect::MDEI_MAX_CONSTS as u32
            && (self.union_vbv_mask | in_cap.vbv_mask).count_ones() <= crate::indirect::MDEI_MAX_VBVS as u32
    }

    #[inline(always)]
    pub(super) fn record_capture_union(&mut self, cap: &MdeiRootCapture, in_cap: &MdeiInputCapture) {
        self.union_desc_mask |= cap.desc_mask;
        self.union_const_mask |= cap.const_mask;
        self.union_vbv_mask |= in_cap.vbv_mask;
        self.union_has_ibv |= in_cap.ibv.is_some();
    }

    #[inline]
    pub(super) fn push_captured_draw(
        &mut self,
        src_buf_idx: u16,
        src_at: u64,
        direct_args: [u32; 5],
        cap: &MdeiRootCapture,
        in_cap: &MdeiInputCapture,
    ) {
        self.record_capture_union(cap, in_cap);
        let mut consts = [MdeiConstRef::default(); crate::indirect::MDEI_MAX_CONSTS];
        for i in 0..usize::from(cap.const_len) {
            let cs = &cap.consts[i];
            let off = self.const_words.len() as u32;
            crate::tablefill::extend_u32_fast(&mut self.const_words, &cs.words[..usize::from(cs.len)]);
            consts[i] = MdeiConstRef {
                param: cs.param,
                len: cs.len,
                diff_start: cs.diff_start,
                diff_end: cs.diff_end,
                words_off: off,
            };
        }
        let vbv_off = self.vbv_entries.len() as u32;
        for i in 0..usize::from(in_cap.vbv_len) {
            self.vbv_entries.push(in_cap.vbvs[i]);
        }
        let ibv_idx = if let Some(ibv) = in_cap.ibv {
            let idx = self.ibv_entries.len() as u16;
            self.ibv_entries.push(ibv);
            idx
        } else {
            u16::MAX
        };
        let mut desc_addrs = [0u64; crate::indirect::MDEI_MAX_DESCS];
        let mut desc_params = [0u8; crate::indirect::MDEI_MAX_DESCS];
        for i in 0..usize::from(cap.desc_len) {
            desc_params[i] = cap.descs[i].0;
            desc_addrs[i] = cap.descs[i].2;
        }
        self.draws.push(MdeiDrawEntry {
            src_at,
            desc_addrs,
            consts,
            direct_args,
            vbv_off,
            src_buf_idx,
            ibv_idx,
            desc_params,
            desc_len: cap.desc_len,
            const_len: cap.const_len,
            vbv_len: in_cap.vbv_len,
        });
    }

    #[inline]
    pub(super) fn intern_buf_raw(&mut self, raw: usize) -> Option<u16> {
        if raw == 0 {
            return None;
        }
        if let Some(idx) = self.buf_raws.iter().position(|&b| b == raw) {
            return Some(idx as u16);
        }
        if self.buf_raws.len() >= usize::from(u16::MAX) {
            return None;
        }
        let idx = self.buf_raws.len() as u16;
        self.buf_raws.push(raw);
        Some(idx)
    }
}

impl State {
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start_indirect_mdei_run(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        bounded_addr: usize,
        plain_sig_raw: usize,
        at: u64,
        exec_kind: u32,
        exec_stride: u32,
        cur_list_id: u64,
        pso_raw_cur: usize,
        root_raw_cur: usize,
        is_compute: bool,
        allow_inline: bool,
        allow_pass_hoist: bool,
        corner_meta: (u32, u32, u64),
    ) -> bool {
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        let (corner_vpg, corner_src_stride, corner_arguments) = corner_meta;
        let hazard_after_prep = list.has_indirect_hazard_for(bounded_addr, at, u64::from(exec_stride));
        if hazard_after_prep && !allow_inline && !allow_pass_hoist {
            return false;
        }
        if self.mdei_run.prepass_pending
            && (!allow_pass_hoist
                || !matches!(exec_kind, DRAW | INDEXED)
                || is_compute
                || p.any_uav_writes
                || p.any_stores
                || p.window_visibility_barrier
                || !self.can_defer_prepass_state(cur_list_id, pso_raw_cur, root_raw_cur))
        {
            if corner_vpg != 0 && allow_pass_hoist {
                let reason = self
                    .prepass_defer_reject_reason(cur_list_id, pso_raw_cur, root_raw_cur)
                    .unwrap_or(crate::indirect::CornerPrepassReject::KillOrUav);
                crate::indirect::note_corner_prepass_reject(reason);
            }
            return false;
        }
        self.mdei_run.clear_for_reuse();
        let Some(src_buf_idx) = self.mdei_run.intern_buf_raw(bounded_addr) else {
            return false;
        };
        let bind_idx = usize::from(is_compute);
        self.mdei_run.active = true;
        self.mdei_run.window_visibility_barrier = is_compute && p.window_visibility_barrier;
        if self.mdei_run.window_visibility_barrier {
            self.record_mdei_window_visibility_cold(list, p);
        }
        self.mdei_run.direct = false;
        if corner_vpg != 0 {
            let (use_pass_hoist, use_inline) = select_mdei_gather_mode(
                corner_vpg,
                hazard_after_prep,
                allow_pass_hoist,
                allow_inline,
                p.any_uav_writes || p.any_stores,
                p.window_visibility_barrier,
            );
            self.mdei_run.pass_hoist = use_pass_hoist;
            self.mdei_run.inline_gather = use_inline;
            if use_pass_hoist && self.pass_boundary_epoch == u64::MAX {
                self.pass_boundary_epoch = list.indirect_epoch();
            }
        } else if hazard_after_prep {
            let (use_pass_hoist, use_inline) = select_mdei_gather_mode(
                0,
                true,
                allow_pass_hoist,
                allow_inline,
                p.any_uav_writes || p.any_stores,
                p.window_visibility_barrier,
            );
            self.mdei_run.pass_hoist = use_pass_hoist;
            self.mdei_run.inline_gather = use_inline;
            if use_pass_hoist && self.pass_boundary_epoch == u64::MAX {
                self.pass_boundary_epoch = list.indirect_epoch();
            }
        } else {
            self.mdei_run.inline_gather = false;
            self.mdei_run.pass_hoist = false;
        }
        self.mdei_run.list_id = cur_list_id;
        self.mdei_run.part = self.part;
        self.mdei_run.indirect_epoch = list.indirect_epoch();
        self.mdei_run.pso_raw = pso_raw_cur;
        self.mdei_run.root_raw = root_raw_cur;
        self.mdei_run.kind = exec_kind;
        self.mdei_run.stride = exec_stride;
        self.mdei_run.compute = is_compute;
        self.mdei_run.writes_uav = p.any_uav_writes || p.any_stores;
        self.mdei_run.plain_sig_raw = plain_sig_raw;
        self.mdei_run.corner_verts_per_group = corner_vpg;
        self.mdei_run.corner_d0_stride = corner_src_stride;
        self.mdei_run.corner_d0_arguments = corner_arguments;
        self.mdei_run.table_gen = self.table_gen[bind_idx];
        self.mdei_run.constants_gen = self.constants_gen[bind_idx];
        self.mdei_run.view_gen = self.view_gen[bind_idx];
        if !is_compute && matches!(exec_kind, DRAW | INDEXED) {
            if p.slots != 0 && (p.slots & !MDEI_VBV_TRACKED_MASK) == 0 {
                let cnt = (32 - p.slots.leading_zeros()) as usize;
                copy_vbvs_inline(&mut self.mdei_run.base_vbvs, &self.mdei_run.last_bound_vbvs, cnt);
            }
            if exec_kind == INDEXED {
                self.mdei_run.base_ibv = self.mdei_run.last_bound_ibv;
            }
            if self.mdei_run.pass_hoist {
                self.capture_mdei_ff_snap();
            }
        }
        self.snapshot_mdei_fast_append(list, p, is_compute);
        self.mdei_run.draws.push(MdeiDrawEntry {
            src_at: at,
            desc_addrs: [0; crate::indirect::MDEI_MAX_DESCS],
            consts: [MdeiConstRef::default(); crate::indirect::MDEI_MAX_CONSTS],
            direct_args: [0; 5],
            vbv_off: 0,
            src_buf_idx,
            ibv_idx: u16::MAX,
            desc_params: [0; crate::indirect::MDEI_MAX_DESCS],
            desc_len: 0,
            const_len: 0,
            vbv_len: 0,
        });
        if is_compute {
            self.note_dispatched();
        } else {
            self.note_drawn();
        }
        true
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_indirect_slow_cold(
        &mut self,
        list: &HostList,
        kind: u32,
        max: u32,
        bounded_raw: *mut std::ffi::c_void,
        at: u64,
        signature_raw: *mut std::ffi::c_void,
        counter_raw: Option<(*mut std::ffi::c_void, u64)>,
        parts: Option<((u32, u32), *mut std::ffi::c_void, u32)>,
    ) -> bool {
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let mut exec = || -> bool {
            if kind != DISPATCH {
                crate::query::before_draw(list);
            }
            if infinite_gpu_sim() == InfiniteGpuSim::Tiny {
                if kind == DISPATCH {
                    unsafe { list.list.Dispatch(1, 1, 1) };
                    return true;
                }
                if matches!(kind, MESH | MESH_X) {
                    unsafe { list.list7.DispatchMesh(1, 1, 1) };
                    return true;
                }
            }
            self.sent.sync_cbvs(list, kind == DISPATCH);
            unsafe {
                let Some(bounded) = ID3D12Resource::from_raw_borrowed(&bounded_raw) else {
                    return false;
                };
                if let Some(((param, dword), part_sig_raw, n_parts)) = parts {
                    let Some(part_sig) = ID3D12CommandSignature::from_raw_borrowed(&part_sig_raw) else {
                        return false;
                    };
                    for part in 0..n_parts {
                        let base = part * crate::indirect::PART;
                        let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        list.list.ExecuteIndirect(part_sig, 1, bounded, at, None, 0);
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                    self.sent.forget(true, param);
                } else {
                    let Some(signature) = ID3D12CommandSignature::from_raw_borrowed(&signature_raw) else {
                        return false;
                    };
                    let counter_res = counter_raw
                        .as_ref()
                        .and_then(|(raw, _)| ID3D12Resource::from_raw_borrowed(raw));
                    let cnt_off = counter_raw.map_or(0, |(_, off)| off);
                    list.list.ExecuteIndirect(
                        signature,
                        max,
                        bounded,
                        at,
                        counter_res,
                        cnt_off,
                    );
                }
                true
            }
        };
        exec()
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_mdei_append_indirect(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        mdei_eligible: bool,
        allow_inline: bool,
        allow_pass_hoist: bool,
        is_compute: bool,
        bind_idx: usize,
        cur_list_id: u64,
        cur_ind_epoch: u64,
        exec_kind: u32,
        exec_stride: u32,
        pso_raw_cur: usize,
        root_raw_cur: usize,
        bounded_raw: *mut std::ffi::c_void,
        at: u64,
        corner_vpg: u32,
    ) -> Option<IndirectOutcome> {
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        let src_already_interned =
            corner_vpg == 0 || self.mdei_run.buf_raws.contains(&(bounded_raw as usize));
        let base_ok = mdei_eligible
            && !self.mdei_run.direct
            && self.mdei_run.draws.len() < MDEI_MAX_BATCH
            && corner_mdei_can_append_state(
                self.mdei_run.list_id,
                cur_list_id,
                self.mdei_run.part,
                self.part,
                self.mdei_run.indirect_epoch,
                cur_ind_epoch,
                self.mdei_run.kind,
                exec_kind,
                self.mdei_run.stride,
                exec_stride,
                self.mdei_run.pso_raw,
                pso_raw_cur,
                self.mdei_run.root_raw,
                root_raw_cur,
                self.mdei_run.corner_verts_per_group,
                corner_vpg,
                self.mdei_run.buf_raws.len(),
                src_already_interned,
            )
            && self.host_heaps == self.heaps
            && self.host_pipeline == pso_raw_cur
            && self.host_roots[bind_idx] == root_raw_cur
            && list.peek_pass_state() == crate::host::PASS_STATE_NONE
            && (is_compute || (self.ff_dirty & !self.mdei_ff_deferred) == 0);
        if base_ok {
            let inputs_standing = is_compute || self.inputs_still_standing(list, p.slots, exec_kind == INDEXED);
            // Bucket 1 fix: when VBV/IBV changed (`!inputs_standing`), NEVER run speculative
            // `capture_mdei_inputs` + `bind_inner` if any read descriptor table was dirtied
            // (95% of VBV changes also change materials; bail in 2 ns to avoid double work!).
            let vbv_capture_ok = inputs_standing
                || (matches!(exec_kind, DRAW | INDEXED)
                    && (p.slots & !MDEI_VBV_TRACKED_MASK) == 0
                    && (self.mdei_table_dirty_mask[bind_idx] & self.mdei_run.used_table_mask) == 0);
            if vbv_capture_ok {
                let used_fast = self.try_mdei_fast_capture(list, p, is_compute);
                if !used_fast {
                    self.sent.begin_mdei_capture();
                    let bind_ok = self.bind_inner(list, p, is_compute, false);
                    self.sent.end_mdei_capture();
                    if !bind_ok {
                        return Some(IndirectOutcome::Dropped);
                    }
                }
                let root_ok = {
                    let cap = self.sent.mdei_capture();
                    let hazard_now =
                        list.has_indirect_hazard_for(bounded_raw as usize, at, u64::from(exec_stride));
                    (!cap.incompatible
                        && !cap.table_changed
                        && list.peek_pass_state() == crate::host::PASS_STATE_NONE
                        && (!hazard_now || allow_inline || allow_pass_hoist))
                        .then_some(hazard_now)
                };
                if let Some(hazard_now) = root_ok {
                    let in_cap_opt = if inputs_standing {
                        Some(MdeiInputCapture::default())
                    } else {
                        self.capture_mdei_inputs(list, p.slots, exec_kind == INDEXED)
                    };
                    if let Some(in_cap) = in_cap_opt {
                        let cap = self.sent.mdei_capture();
                        if self.mdei_run.can_accept_capture(cap, &in_cap)
                            && let Some(src_buf_idx) = self.mdei_run.intern_buf_raw(bounded_raw as usize)
                        {
                            if hazard_now && !self.mdei_run.inline_gather {
                                let (use_pass_hoist, use_inline) = select_mdei_gather_mode(
                                    corner_vpg,
                                    true,
                                    allow_pass_hoist,
                                    allow_inline,
                                    p.any_uav_writes || p.any_stores,
                                    p.window_visibility_barrier,
                                );
                                if use_pass_hoist {
                                    self.mdei_run.pass_hoist = true;
                                    if self.pass_boundary_epoch == u64::MAX {
                                        self.pass_boundary_epoch = list.indirect_epoch();
                                    }
                                } else if use_inline {
                                    self.mdei_run.inline_gather = true;
                                    self.mdei_run.pass_hoist = false;
                                }
                            }
                            self.mdei_run.push_captured_draw(src_buf_idx, at, [0; 5], cap, &in_cap);
                            if is_compute && self.mdei_run.window_visibility_barrier {
                                self.record_mdei_window_visibility_cold(list, p);
                            }
                            if !used_fast {
                                self.mdei_table_dirty_mask[bind_idx] = 0;
                            }
                            if !is_compute {
                                if inputs_standing {
                                    self.mdei_note_standing_inputs(list, p.slots, exec_kind == INDEXED);
                                    if crate::rt::omm::is_capture_active() && (p.mesh || p.slots == 0) {
                                        self.capture_omm_source_cold(p);
                                    }
                                } else if crate::rt::omm::is_capture_active() {
                                    self.capture_omm_source_cold(p);
                                }
                                self.targets_used(list);
                            }
                            if is_compute
                                && let Some(trace) = crate::rrspec::trace_of(p)
                            {
                                self.rrspec_traced_cold(trace, p);
                            }
                            if is_compute {
                                self.note_dispatched();
                            } else {
                                self.note_drawn();
                            }
                            return Some(IndirectOutcome::Ran);
                        }
                    }
                }
                #[cfg(feature = "diagnostics")]
                if self.sent.mdei_capture().table_changed {
                    mdei_stats::add(mdei_stats::FALLBACK_TABLE, 1);
                }
            }
        }
        match classify_append_fallback_flush_with_midpass(
            is_compute,
            p.window_visibility_barrier,
            mdei_pass_hoist_mode(),
            mdei_eligible,
            allow_pass_hoist,
            self.pass_has_drawn,
            p.any_uav_writes || p.any_stores,
            self.mdei_run.pass_hoist,
            self.mdei_run.writes_uav,
            crate::indirect::corner_midpass_enabled(),
            self.mdei_run.corner_verts_per_group,
            corner_vpg,
        ) {
            PreMdeiFlush::OnlyRun => self.flush_mdei_only(list),
            PreMdeiFlush::RunAndPrepass => {
                self.flush_mdei_only(list);
                if self.mdei_run.prepass_pending {
                    self.flush_prepass_queue_cold(list);
                }
            }
            PreMdeiFlush::All => self.flush_mdei(list),
        }
        None
    }

    #[cfg(not(feature = "diagnostics"))]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_indirect_draw(
        &mut self,
        list: &HostList,
        list_id: u64,
        p: &HostPipeline,
        indexed: bool,
        plain_record: bool,
        indirect_missed: bool,
        seq: u64,
        opened: u64,
    ) -> bool {
        let pso_raw = p.pso.as_raw() as usize;
        let eligible = draw_dirty_skip_enabled()
            && p.simple_draw_eligible
            && plain_record
            && self.quad_mask.is_none()
            && self.upload_blocks.is_empty()
            && !crate::cardzones::active()
            && !crate::hudless::wanted()
            && !crate::postfx::on();
        if !eligible {
            self.last_draw.valid = false;
            return self.prepare_with_pipeline(list, p, indexed);
        }
        let (seq_now, opened_now) = if indirect_missed {
            (crate::descriptor::stage::buffer_seq(), crate::bufobj::opened())
        } else {
            (seq, opened)
        };
        let mut skipped = false;
        if self.last_draw.valid
            && self.last_draw.list_id == list_id
            && u64::from(self.last_draw.part) == self.part
            && self.last_draw.draw_state_gen == self.draw_state_gen
            && self.last_draw.pso_raw == pso_raw
            && self.host_pipeline == pso_raw
            && self.ff_dirty == 0
            && (!indexed || self.last_draw.indexed)
        {
            let epoch_sum = draw_epoch_sum(list, seq_now, opened_now);
            if epoch_sum == self.last_draw.epoch_sum {
                let mut p_sum = 0u64;
                let p_len = usize::from(self.last_draw.persistent_len);
                for &pi in &self.last_draw.persistent_ids[..p_len] {
                    p_sum = p_sum.wrapping_add(crate::tablefill::writes(pi));
                }
                if p_sum == self.last_draw.persistent_writes_sum {
                    match list.take_pass_state() {
                        crate::host::PASS_STATE_NONE => {
                            skipped = true;
                        }
                        crate::host::PASS_STATE_FULL => {
                            self.set_again(list);
                        }
                        crate::host::PASS_STATE_KEEP_HEAPS => {
                            self.set_again_after_plane_pass();
                        }
                        _ => {}
                    }
                }
            }
        }
        if skipped {
            return true;
        }
        let cur_key = (list_id, self.part, pso_raw, self.draw_state_gen);
        let streak_ready = self.last_draw_prev == cur_key;
        if streak_ready {
            let moved_before = crate::descriptor::stage::moved_domains();
            let refresh_before = list.refresh_epoch();
            let tex_before = list.texture_writes();
            let frame_before = crate::frame::current();
            let ok = self.prepare_with_pipeline(list, p, indexed);
            if ok {
                self.try_record_last_draw_clean(
                    list,
                    list_id,
                    p,
                    pso_raw,
                    indexed,
                    moved_before,
                    seq_now,
                    refresh_before,
                    tex_before,
                    opened_now,
                    frame_before,
                );
            } else {
                self.last_draw.valid = false;
            }
            ok
        } else {
            self.last_draw.valid = false;
            let ok = self.prepare_with_pipeline(list, p, indexed);
            self.last_draw_prev = if ok { cur_key } else { (0, 0, 0, 0) };
            ok
        }
    }

    #[inline(always)]
    pub(crate) fn has_pending_mdei(&self) -> bool {
        self.mdei_run.active
            || self.mdei_run.prepass_pending
            || self.mdei_run.expanded_pending
            || self.mdei_run.window_vis_latch.is_pending()
    }

    /// True if vertex & index buffers currently bound on `list` still match
    /// `slots` and `indexed` with no refreshes or `set_vertex_buffers`/`set_index_buffer`
    /// invalidations since Draw #0.
    #[inline]
    pub(super) fn inputs_still_standing(&self, list: &HostList, slots: u32, indexed: bool) -> bool {
        if slots == 0 && !indexed {
            return true;
        }
        let at = (list.refresh_key(), crate::descriptor::stage::buffer_seq(), crate::frame::current());
        let vertex_stands = slots == 0 || self.input_vertex == Some((at.0, at.1, at.2, slots));
        let index_stands = !indexed || self.input_index == Some((at.0, at.1, at.2, 0));
        vertex_stands && index_stands
    }

    #[inline]
    pub(super) fn mdei_note_standing_inputs(&self, list: &HostList, slots: u32, indexed: bool) {
        if (slots == 0 && !indexed) || self.input_copies.is_empty() {
            return;
        }
        for (index, shadow, address, len) in &self.input_copies {
            let (stands, who) = if *index { (indexed, Who::Index) } else { (slots != 0, Who::Vertex) };
            if stands && (cfg!(feature = "diagnostics") || shadow.has_uploaded()) {
                shadow.used_by(list, *address, *len, Ask::sized(who, *len));
            }
        }
    }

    /// `V3-4.2`: Resolves changed VBV/IBV views for Draws #1..#(N-1) without issuing
    /// `IASetVertexBuffers`/`IASetIndexBuffer` onto `list.list`, diffing against
    /// `self.mdei_run.base_vbvs` / `self.mdei_run.base_ibv`. Returns `None` if a
    /// required shadow is missing or more than `MDEI_MAX_VBVS` slots differ.
    #[inline]
    pub(super) fn capture_mdei_inputs(
        &mut self,
        list: &HostList,
        slots: u32,
        indexed: bool,
    ) -> Option<MdeiInputCapture> {
        let mut cap = MdeiInputCapture::default();
        if slots != 0 {
            let mut rem = slots;
            while rem != 0 {
                let slot = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let v = self.vertex[slot];
                let view = if v.address == 0 || v.size == 0 {
                    D3D12_VERTEX_BUFFER_VIEW::default()
                } else {
                    let shadow = self.memo.find_ref(v.address, u64::from(v.size), Asker::Vertex)?;
                    let size = backed_view_size(v.size, shadow.left(v.address));
                    if size == 0 {
                        return None;
                    }
                    shadow.refresh(list, v.address, u64::from(size), Ask::sized(Who::Vertex, u64::from(size)));
                    D3D12_VERTEX_BUFFER_VIEW {
                        BufferLocation: shadow.gpu(v.address),
                        SizeInBytes: size,
                        StrideInBytes: v.stride,
                    }
                };
                if !vbv_eq(view, self.mdei_run.base_vbvs[slot]) {
                    let len = usize::from(cap.vbv_len);
                    if len >= crate::indirect::MDEI_MAX_VBVS {
                        return None;
                    }
                    cap.vbvs[len] = (slot as u8, view);
                    cap.vbv_len += 1;
                    cap.vbv_mask |= 1u32 << slot;
                }
            }
        }
        if indexed {
            let v = self.index;
            let shadow = self.memo.find_ref(v.address, u64::from(v.size), Asker::Index)?;
            let size = index_view_size(v.size, shadow.left(v.address))?;
            shadow.refresh(list, v.address, u64::from(size), Ask::sized(Who::Index, u64::from(size)));
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            if !ibv_eq(view, self.mdei_run.base_ibv) {
                cap.ibv = Some(view);
            }
        }
        Some(cap)
    }

    #[inline]
    pub(super) fn snapshot_mdei_fast_append(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        self.mdei_run.fast_append_ok = false;
        self.mdei_run.all_srvs_cached = false;
        self.mdei_run.persistent_len = 0;
        self.mdei_run.used_table_mask = 0;
        self.mdei_table_dirty_mask[usize::from(compute)] = 0;
        #[cfg(feature = "diagnostics")]
        {
            let _ = (list, p, compute);
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            if crate::cardzones::active() {
                return;
            }
            let bind_idx = usize::from(compute);
            let list_id = list.id();
            let live_serial = self.live.serial();
            let view_heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
            let roots_ref = if compute { &self.compute } else { &self.graphics };
            let mut p_ids = [0u32; 4];
            let mut p_writes = [0u64; 4];
            let mut p_len = 0usize;
            let mut all_srvs_cached = true;
            let mut used_table_mask = 0u64;
            for stage in &p.stages {
                let t = stage.translated();
                let plan = &stage.plan;
                if stage.walks_listed
                    || stage.heap_structures
                    || plan.memory
                    || !stage.root_uavs.is_empty()
                    || !stage
                        .root_cbvs
                        .iter()
                        .all(|&(s, _)| larp_shader::emit::is_direct_constant_slot(s))
                    || (!plan.lists && (!plan.table_used.is_empty() || !plan.direct.is_empty()))
                {
                    return;
                }
                if !plan.direct.is_empty() {
                    let Some(heap) = view_heap else {
                        return;
                    };
                    let refresh_key = list.refresh_key();
                    for d in &plan.direct {
                        if d.table_param >= 64 || !plan.tables.iter().any(|tp| tp.slot == d.table_param) {
                            return;
                        }
                        used_table_mask |= 1u64 << d.table_param;
                        let Some(&Root::Table(table)) = roots_ref.get(usize::from(d.table_param)) else {
                            return;
                        };
                        if heap.index(table).is_none() || d.entry >= entries_in(heap, table) {
                            return;
                        }
                        let Some(View::Constant(address, size)) =
                            crate::descriptor::view(table + u64::from(d.entry) * 32)
                        else {
                            return;
                        };
                        let cbv = stage.root_cbvs.iter().any(|&(s, _)| s == d.root_slot);
                        let key = (address, size, direct_memo_end_key(true, cbv, size, d.end));
                        if !matches!(self.direct.get(refresh_key, key), Some(Some(_))) {
                            return;
                        }
                    }
                }
                if let Some((_, dwords)) = stage.user_data {
                    if (dwords as usize) > SENT_WORDS_INLINE {
                        return;
                    }
                    for u in &t.host.user_data {
                        match u.root {
                            RootType::Table => {
                                used_table_mask |= if u.slot < 64 { 1u64 << u.slot } else { u64::MAX };
                            }
                            RootType::Constants
                            | RootType::Other(
                                larp_shader::emit::USER_VIEW_BIAS
                                | larp_shader::emit::USER_ZERO
                                | larp_shader::emit::USER_GROUP_BASE
                                | larp_shader::emit::USER_QUAD_MASK,
                            ) => {}
                            _ => return,
                        }
                    }
                }
                for &(slot, _) in &stage.root_srvs {
                    if larp_shader::emit::is_direct_constant_slot(slot) {
                        continue;
                    }
                    if slot >= larp_shader::emit::SLOT_DIRECT_BASE {
                        return;
                    }
                    let s_idx = usize::from(slot);
                    if s_idx >= ROOT_SRV_CACHE_SLOTS
                        || (self.root_srv_cache_mask[bind_idx] & (1u8 << s_idx)) == 0
                    {
                        all_srvs_cached = false;
                    }
                }
                if plan.lists {
                    let Some(heap) = view_heap else {
                        return;
                    };
                    for tp in &plan.tables {
                        used_table_mask |= if tp.slot < 64 { 1u64 << tp.slot } else { u64::MAX };
                        if !tp.half_dwords.is_empty() || !tp.indexed.is_empty() {
                            return;
                        }
                        let Some(&Root::Table(table)) = roots_ref.get(usize::from(tp.slot)) else {
                            continue;
                        };
                        if heap.index(table).is_none() {
                            return;
                        }
                        let Some(s) = self.table_slots[bind_idx]
                            .get(usize::from(tp.slot))
                            .filter(|s| s.state_gen == self.slot_table_gen && s.table == table)
                        else {
                            return;
                        };
                        let (built, persistent_id) = match s.described {
                            Described::Transient(_) => (&*s.built, None),
                            Described::Persistent(pi) => {
                                let Some(b) = self.persistent.get(pi) else {
                                    return;
                                };
                                (b, Some(pi))
                            }
                            Described::None => return,
                        };
                        if !built.made
                            || built.list != list_id
                            || built.part != self.part
                            || built.live != live_serial
                        {
                            return;
                        }
                        if built.owed != 0
                            && (!tp.halves.is_empty()
                                || built_owes_reads(built, Reads { bits: &tp.named_bits, picks: &[] }))
                        {
                            return;
                        }
                        if let Some(pi) = persistent_id
                            && !p_ids[..p_len].contains(&pi)
                        {
                            if p_len >= p_ids.len() {
                                return;
                            }
                            p_ids[p_len] = pi;
                            p_writes[p_len] = built.writes;
                            p_len += 1;
                        }
                    }
                }
            }
            self.mdei_run.used_table_mask = used_table_mask;
            self.mdei_run.live_serial = live_serial;
            self.mdei_run.moved_domains = crate::descriptor::stage::moved_domains();
            self.mdei_run.seq = crate::descriptor::stage::buffer_seq();
            self.mdei_run.opened = crate::bufobj::opened();
            self.mdei_run.refresh_epoch = list.refresh_epoch();
            self.mdei_run.tex_writes = list.texture_writes();
            self.mdei_run.frame = crate::frame::current();
            self.mdei_run.persistent_ids = p_ids;
            self.mdei_run.persistent_writes = p_writes;
            self.mdei_run.persistent_len = p_len as u8;
            self.mdei_run.all_srvs_cached = all_srvs_cached;
            self.mdei_run.fast_append_ok = true;
        }
    }

    /// Stage 3.2 Zero-`bind_inner` MDEI fast capture:
    /// When `fast_append_ok` holds, NONE of this shader's read table slots were
    /// dirtied (`mdei_table_dirty_mask & used_table_mask == 0`), and epochs match,
    /// captures ONLY mutated root constants (`b*`) and root SRVs (`t*`) in ~25 ns
    /// without touching `bind_inner`, `stage_lists`, `tablefill`, or `descriptor::stage`!
    /// Returns `true` if fast capture succeeded into `self.sent.mdei_capture`, or `false`
    /// to fall back cleanly to capture `bind_inner` (preserving `from_before` carry-hits!).
    #[inline]
    pub(super) fn try_mdei_fast_capture(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        if !self.mdei_run.fast_append_ok {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            let _ = (list, p, compute);
            return false;
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            let bind_idx = usize::from(compute);
            if (self.mdei_table_dirty_mask[bind_idx] & self.mdei_run.used_table_mask) != 0 {
                return false;
            }
            if self.live.serial() != self.mdei_run.live_serial
                || crate::descriptor::stage::moved_domains() != self.mdei_run.moved_domains
                || crate::descriptor::stage::buffer_seq() != self.mdei_run.seq
                || crate::bufobj::opened() != self.mdei_run.opened
                || list.refresh_epoch() != self.mdei_run.refresh_epoch
                || list.texture_writes() != self.mdei_run.tex_writes
                || crate::frame::current() != self.mdei_run.frame
            {
                return false;
            }
            let p_len = usize::from(self.mdei_run.persistent_len);
            for i in 0..p_len {
                if crate::tablefill::writes(self.mdei_run.persistent_ids[i]) != self.mdei_run.persistent_writes[i] {
                    return false;
                }
            }
            let consts_changed = self.constants_gen[bind_idx] != self.mdei_run.constants_gen;
            let views_changed = self.view_gen[bind_idx] != self.mdei_run.view_gen;
            let quad_active = self.quad_mask.is_some();
            self.sent.begin_mdei_capture();
            if !consts_changed && !views_changed && !quad_active && self.mdei_run.all_srvs_cached {
                self.sent.end_mdei_capture();
                return true;
            }
            let list_id = list.id();
            let mut srv_epochs = Some((self.mdei_run.seq, self.mdei_run.opened));
            let mut dir_pin: Option<crate::shadow::DirPin> = None;
            for stage in &p.stages {
                if (consts_changed || views_changed || quad_active)
                    && let Some((param, dwords)) = stage.user_data
                {
                    let dwords_usize = dwords as usize;
                    let Some(base) = self.sent.baseline_const_words(compute, param as u8) else {
                        self.sent.end_mdei_capture();
                        return false;
                    };
                    if base.len() != dwords_usize || dwords_usize > SENT_WORDS_INLINE {
                        self.sent.end_mdei_capture();
                        return false;
                    }
                    let mut stack_buf = [0u32; SENT_WORDS_INLINE];
                    // SAFETY: `dwords_usize <= SENT_WORDS_INLINE`; `base` and `stack_buf` do not overlap.
                    unsafe { copy_u32_inline(base.as_ptr(), stack_buf.as_mut_ptr(), dwords_usize) };
                    let t = stage.translated();
                    let roots = if compute { &self.compute } else { &self.graphics };
                    let rc = &self.root_constants[bind_idx];
                    let mut dirty_ud = consts_changed || views_changed;
                    for u in &t.host.user_data {
                        match u.root {
                            RootType::Constants if consts_changed => {
                                let val = match roots.get(usize::from(u.slot)) {
                                    Some(Root::Constants) => rc
                                        .get(usize::from(u.slot))
                                        .and_then(|c| c.get(u.dword as usize))
                                        .unwrap_or(0),
                                    _ => 0,
                                };
                                stack_buf[u.index as usize] = val;
                            }
                            RootType::Other(larp_shader::emit::USER_VIEW_BIAS) if views_changed => {
                                stack_buf[u.index as usize] =
                                    view_bias(roots, &self.upload_blocks, u.slot, &mut self.memo);
                            }
                            RootType::Other(larp_shader::emit::USER_QUAD_MASK) if quad_active => {
                                stack_buf[u.index as usize] = self.quad_bits;
                                dirty_ud = true;
                            }
                            _ => {}
                        }
                    }
                    // Capture mode is active: diff directly into `mdei_capture` without
                    // bouncing through `Sent::constants` -> `Sent::constants_slow`.
                    if dirty_ud {
                        self.sent.capture_constants(compute, param, &stack_buf[..dwords_usize]);
                    }
                }
                if (views_changed || !self.mdei_run.all_srvs_cached) && !stage.root_srvs.is_empty() {
                    let plan = &stage.plan;
                    for &(slot, param) in &stage.root_srvs {
                        if larp_shader::emit::is_direct_constant_slot(slot) {
                            continue;
                        }
                        let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
                            self.sent.end_mdei_capture();
                            return false;
                        };
                        let gpu = self.root_srv_cached(
                            list,
                            list_id,
                            bind_idx,
                            slot,
                            address,
                            size,
                            plan.biased(slot),
                            &mut srv_epochs,
                            &mut dir_pin,
                        );
                        let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
                            self.sent.end_mdei_capture();
                            return false;
                        };
                        self.sent.capture_srv(compute, param, gpu);
                    }
                }
            }
            self.sent.end_mdei_capture();
            true
        }
    }

    /// Stage 3.2 / V3-4.2 Direct MDEI (`DrawInstanced` / `DrawIndexedInstanced`):
    /// Packs consecutive same-PSO direct draws that vary in draw arguments,
    /// VBVs/IBV, root constants (`b*`), and/or root descriptors (`SRV`/`CBV`/`UAV`)
    /// directly into the fence-guarded 32 MiB persistently-mapped upload ring and
    /// emits ONE `ExecuteIndirect(N)` on flush — ZERO GPU prelude compute dispatch,
    /// ZERO barriers, and NEVER gated by `has_prior_indirect_hazard`!
    pub(super) fn try_direct_mdei(
        &mut self,
        list: &HostList,
        p: &'static HostPipeline,
        exec_kind: u32,
        indexed: bool,
        direct_args: [u32; 5],
    ) -> bool {
        let pso_raw_cur = p.pso.as_raw() as usize;
        let root_raw_cur = p.root.as_raw() as usize;
        let cur_list_id = list.id();
        let need_ibv = indexed && exec_kind == 1;
        if self.mdei_run.window_vis_latch.is_pending() {
            self.flush_mdei(list);
        }
        if self.mdei_run.active {
            let base_ok = self.mdei_run.direct
                && self.mdei_run.draws.len() < MDEI_MAX_BATCH
                && self.mdei_run.list_id == cur_list_id
                && self.mdei_run.part == self.part
                && self.mdei_run.kind == exec_kind
                && self.mdei_run.pso_raw == pso_raw_cur
                && self.mdei_run.root_raw == root_raw_cur
                && self.host_heaps == self.heaps
                && self.host_pipeline == pso_raw_cur
                && self.host_roots[0] == root_raw_cur
                && list.peek_pass_state() == crate::host::PASS_STATE_NONE
                && (self.ff_dirty & !self.mdei_ff_deferred) == 0;
            if base_ok {
                let inputs_standing = self.inputs_still_standing(list, p.slots, need_ibv);
                // Bucket 1 fix: never speculatively resolve changed VBV/IBVs when a
                // read descriptor table was dirtied (avoids double input_buffers + bind_inner!).
                let vbv_capture_ok = inputs_standing
                    || ((p.slots & !MDEI_VBV_TRACKED_MASK) == 0
                        && (self.mdei_table_dirty_mask[0] & self.mdei_run.used_table_mask) == 0);
                if vbv_capture_ok {
                    let used_fast = self.try_mdei_fast_capture(list, p, false);
                    if !used_fast {
                        self.sent.begin_mdei_capture();
                        let bind_ok = self.bind_inner(list, p, false, false);
                        self.sent.end_mdei_capture();
                        if !bind_ok {
                            return false;
                        }
                    }
                    let root_ok = {
                        let cap = self.sent.mdei_capture();
                        !cap.incompatible
                            && !cap.table_changed
                            && list.peek_pass_state() == crate::host::PASS_STATE_NONE
                    };
                    if root_ok {
                        let in_cap_opt = if inputs_standing {
                            Some(MdeiInputCapture::default())
                        } else {
                            self.capture_mdei_inputs(list, p.slots, need_ibv)
                        };
                        if let Some(in_cap) = in_cap_opt {
                            let cap = self.sent.mdei_capture();
                            if self.mdei_run.can_accept_capture(cap, &in_cap) {
                                self.mdei_run.push_captured_draw(0, 0, direct_args, cap, &in_cap);
                                if !used_fast {
                                    self.mdei_table_dirty_mask[0] = 0;
                                }
                                if inputs_standing {
                                    self.mdei_note_standing_inputs(list, p.slots, need_ibv);
                                    if crate::rt::omm::is_capture_active() && (p.mesh || p.slots == 0) {
                                        self.capture_omm_source_cold(p);
                                    }
                                } else if crate::rt::omm::is_capture_active() {
                                    self.capture_omm_source_cold(p);
                                }
                                self.targets_used(list);
                                self.note_drawn();
                                return true;
                            }
                        }
                    }
                }
            }
            self.flush_mdei(list);
        }

        // Start a new Direct MDEI run at Draw #0.
        self.invalidate_last_draw();
        if !self.prepare_with_pipeline(list, p, indexed) {
            note_dropped();
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
            return true;
        }
        if self.host_pipeline != pso_raw_cur || self.host_roots[0] != root_raw_cur {
            // Rare: pipeline/root mismatch (e.g. replacement/override), emit direct draw immediately.
            crate::barriers::loom_work(list);
            self.sent.sync_cbvs(list, false);
            let writes_uav = !precise_gfx_uav_stage() || p.any_uav_writes;
            if p.any_stores {
                list.bump_indirect_epoch();
                list.note_prior_gpu_write();
                self.clear_all_indirect_caches();
            }
            if crate::barriers::discard_zero::dag_overwrite_elide_enabled()
                && self.targets_need_discard_taint(list)
            {
                self.taint_bound_targets_for_discard(list, false);
            }
            list.note_draw_work(writes_uav);
            crate::query::before_draw(list);
            // SAFETY: open list with draw state bound by `prepare_with_pipeline`.
            unsafe {
                if exec_kind == 1 {
                    list.list.DrawIndexedInstanced(
                        direct_args[0],
                        direct_args[1],
                        direct_args[2],
                        direct_args[3] as i32,
                        direct_args[4],
                    );
                } else {
                    list.list.DrawInstanced(
                        direct_args[0],
                        direct_args[1],
                        direct_args[2],
                        direct_args[3],
                    );
                }
            }
            self.note_drawn();
            return true;
        }
        self.mdei_run.clear_for_reuse();
        self.mdei_run.active = true;
        self.mdei_run.window_visibility_barrier = false;
        self.mdei_run.direct = true;
        self.mdei_run.inline_gather = false;
        self.mdei_run.list_id = cur_list_id;
        self.mdei_run.part = self.part;
        self.mdei_run.indirect_epoch = list.indirect_epoch();
        self.mdei_run.pso_raw = pso_raw_cur;
        self.mdei_run.root_raw = root_raw_cur;
        self.mdei_run.kind = exec_kind;
        self.mdei_run.stride = if exec_kind == 1 { 20 } else { 16 };
        self.mdei_run.compute = false;
        self.mdei_run.writes_uav = p.any_uav_writes || p.any_stores;
        self.mdei_run.plain_sig_raw = 0;
        self.mdei_run.table_gen = self.table_gen[0];
        self.mdei_run.constants_gen = self.constants_gen[0];
        self.mdei_run.view_gen = self.view_gen[0];
        if p.slots != 0 && (p.slots & !MDEI_VBV_TRACKED_MASK) == 0 {
            let cnt = (32 - p.slots.leading_zeros()) as usize;
            copy_vbvs_inline(&mut self.mdei_run.base_vbvs, &self.mdei_run.last_bound_vbvs, cnt);
        }
        if need_ibv {
            self.mdei_run.base_ibv = self.mdei_run.last_bound_ibv;
        }
        self.snapshot_mdei_fast_append(list, p, false);
        self.mdei_run.draws.push(MdeiDrawEntry {
            src_at: 0,
            desc_addrs: [0; crate::indirect::MDEI_MAX_DESCS],
            consts: [MdeiConstRef::default(); crate::indirect::MDEI_MAX_CONSTS],
            direct_args,
            vbv_off: 0,
            src_buf_idx: 0,
            ibv_idx: u16::MAX,
            desc_params: [0; crate::indirect::MDEI_MAX_DESCS],
            desc_len: 0,
            const_len: 0,
            vbv_len: 0,
        });
        self.note_drawn();
        true
    }

    #[inline(always)]
    pub(crate) fn flush_mdei(&mut self, list: &HostList) {
        if !self.mdei_run.active
            && !self.mdei_run.prepass_pending
            && !self.mdei_run.expanded_pending
            && !self.mdei_run.window_vis_latch.is_pending()
        {
            return;
        }
        self.flush_mdei_cold(list);
    }

    #[inline(always)]
    pub(super) fn flush_mdei_only(&mut self, list: &HostList) {
        if !self.mdei_run.active {
            return;
        }
        self.flush_mdei_only_cold(list);
    }

    #[inline(always)]
    pub(super) fn flush_pending_window_visibility(&mut self, list: &HostList) {
        if !self.mdei_run.window_vis_latch.is_pending() {
            return;
        }
        self.flush_pending_window_visibility_cold(list);
    }

    /// Captures the exact host `ID3D12Resource` buffers written via UAV bindings by
    /// `CS_DistanceWindowEmissivesCulling` (`a1f6cdf8874960a9`, `V5-A2`), holding every
    /// captured `Shadow` alive on `list` until reset. Fails closed (`None` -> global
    /// `Wait::WindowVisibility`) on any unresolved, strided, heap-indexed, image-writing,
    /// address-storing, or >8-buffer binding.
    #[cold]
    #[inline(never)]
    pub(super) fn capture_window_visibility_uavs_cold(
        &self,
        list: &HostList,
        p: &HostPipeline,
    ) -> Option<([usize; WINDOW_VIS_MAX_BUFS], usize)> {
        if !crate::barriers::scoped_copy_barriers() || p.stages.is_empty() {
            return None;
        }
        let roots = self.roots_ref(true);
        let mut bufs = [0usize; WINDOW_VIS_MAX_BUFS];
        let mut len = 0usize;
        let mut found_any = false;

        struct ClearCapGuard<'a, T> {
            vec: &'a mut Vec<T>,
            max_cap: usize,
            shrink_to: usize,
        }
        impl<T> Drop for ClearCapGuard<'_, T> {
            fn drop(&mut self) {
                self.vec.clear();
                if self.vec.capacity() > self.max_cap {
                    self.vec.shrink_to(self.shrink_to);
                }
            }
        }
        thread_local! {
            static WV_SHADOW_SCRATCH: std::cell::RefCell<Vec<std::sync::Arc<crate::shadow::Shadow>>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        WV_SHADOW_SCRATCH.with(|cell| {
            let mut borrowed = cell.try_borrow_mut().ok();
            let mut fallback = Vec::new();
            let scratch_ref: &mut Vec<std::sync::Arc<crate::shadow::Shadow>> =
                match borrowed.as_mut() {
                    Some(b) => &mut **b,
                    None => &mut fallback,
                };
            scratch_ref.clear();
            let mut guard = ClearCapGuard { vec: scratch_ref, max_cap: 128, shrink_to: 64 };
            let scratch = &mut *guard.vec;

        let push_shadow = |s: &std::sync::Arc<crate::shadow::Shadow>,
                           bufs: &mut [usize; WINDOW_VIS_MAX_BUFS],
                           len: &mut usize|
         -> bool {
            list.hold_copy(s);
            let raw = windows::core::Interface::as_raw(&s.buffer) as usize;
            if raw == 0 {
                return false;
            }
            if bufs[..*len].contains(&raw) {
                return true;
            }
            if *len >= WINDOW_VIS_MAX_BUFS {
                return false;
            }
            bufs[*len] = raw;
            *len += 1;
            true
        };

        let resolve_range = |addr: u64,
                             size: u64,
                             scratch: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
                             bufs: &mut [usize; WINDOW_VIS_MAX_BUFS],
                             len: &mut usize|
         -> bool {
            if addr == 0 || size == 0 {
                return false;
            }
            let mut ok = true;
            let mut any = false;
            let copies = crate::shadow::existing_copies_with(addr, size, scratch, |s| {
                any = true;
                if !push_shadow(s, bufs, len) {
                    ok = false;
                }
            });
            matches!(copies, crate::shadow::ExistingCopies::Scoped(_)) && ok && any
        };

        let resolve_uav_view = |view: &View,
                                scratch: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
                                bufs: &mut [usize; WINDOW_VIS_MAX_BUFS],
                                len: &mut usize|
         -> bool {
            match view {
                View::Unordered(r, counter, desc) => {
                    let (at, size) = if let Some((a, l)) = crate::descriptor::host::buffer_range(view) {
                        (a, l)
                    } else if desc.is_none()
                        && let Some((base, sz)) = crate::resource::buffer_bytes(*r as This)
                    {
                        (base as u64, sz)
                    } else {
                        return false;
                    };
                    if !resolve_range(at, size, scratch, bufs, len) {
                        return false;
                    }
                    if *counter != 0 {
                        let Some((cbase, csz)) = crate::resource::buffer_bytes(*counter as This) else {
                            return false;
                        };
                        if !resolve_range(cbase as u64, csz, scratch, bufs, len) {
                            return false;
                        }
                    }
                    true
                }
                View::Placed(true, resource, _) if resource[0] == 1 => {
                    let Some((at, size)) = crate::descriptor::host::buffer_range(view) else {
                        return false;
                    };
                    resolve_range(at, size, scratch, bufs, len)
                }
                _ => false,
            }
        };

        for stage in &p.stages {
            let t = stage.translated();
            if t.replaced || t.stores_by_address || t.stores_images {
                return None;
            }
            if stage.plan.tables.iter().any(|tp| tp.every_slot) {
                return None;
            }
            for &(slot, _) in &stage.root_uavs {
                if slot >= larp_shader::emit::SLOT_DIRECT_BASE
                    || crate::rt::is_positions_slot(slot)
                    || slot == larp_shader::emit::sites::SLOT_RT_COUNTS
                    || slot == larp_shader::emit::SLOT_FAULTS
                {
                    return None;
                }
                let Some(&Root::View(addr, _)) = roots.get(usize::from(slot)) else {
                    return None;
                };
                let Some(s) = crate::shadow::find(addr, 1) else {
                    return None;
                };
                if !push_shadow(&s, &mut bufs, &mut len) {
                    return None;
                }
                found_any = true;
            }
            for u in &t.used {
                match u.kind {
                    ResourceType::Other(_) => return None,
                    ResourceType::Uav => match u.root {
                        RootType::Descriptor => {
                            if !stage.root_uavs.iter().any(|&(s, _)| s == u.slot) {
                                return None;
                            }
                        }
                        RootType::Table => {
                            if u.stride != 0 {
                                return None;
                            }
                            let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                                return None;
                            };
                            let Some(view) =
                                crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                            else {
                                return None;
                            };
                            if !resolve_uav_view(&view, scratch, &mut bufs, &mut len) {
                                return None;
                            }
                            found_any = true;
                        }
                        _ => return None,
                    },
                    _ => {}
                }
            }
            for table_plan in &stage.plan.tables {
                if table_plan.indexed.is_empty() {
                    continue;
                }
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    return None;
                };
                for index in &table_plan.indexed {
                    let constant =
                        self.user_value(true, index.constant_slot, RootType::Constants, index.constant_dword);
                    let k = index.byte_offset.wrapping_add(constant << index.shift) / 32;
                    if k >= LIST_MOST {
                        return None;
                    }
                    let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) else {
                        return None;
                    };
                    if matches!(view, View::Unordered(..) | View::Placed(true, ..)) {
                        if !resolve_uav_view(&view, scratch, &mut bufs, &mut len) {
                            return None;
                        }
                        found_any = true;
                    }
                }
            }
        }
        (found_any && len > 0).then_some((bufs, len))
        })
    }

    #[cold]
    #[inline(never)]
    pub(super) fn arm_window_visibility_cold(&mut self, list: &HostList, p: &HostPipeline) {
        let captured = self.capture_window_visibility_uavs_cold(list, p);
        self.mdei_run
            .arm_window_visibility(list.id(), captured.as_ref().map(|(bufs, len)| &bufs[..*len]));
    }

    #[cold]
    #[inline(never)]
    pub(super) fn record_mdei_window_visibility_cold(&mut self, list: &HostList, p: &HostPipeline) {
        let captured = self.capture_window_visibility_uavs_cold(list, p);
        self.mdei_run
            .record_mdei_window_visibility(captured.as_ref().map(|(bufs, len)| &bufs[..*len]));
    }

    #[cold]
    #[inline(never)]
    pub(super) fn flush_pending_window_visibility_cold(&mut self, list: &HostList) {
        match self.mdei_run.take_window_visibility_for_list(list.id()) {
            WindowVisFlush::None => {}
            WindowVisFlush::Global => order_window_visibility_cold(list, &[]),
            WindowVisFlush::Scoped(bufs, len) => order_window_visibility_cold(list, &bufs[..len]),
        }
    }

    #[inline(never)]
    pub(super) fn flush_mdei_cold(&mut self, list: &HostList) {
        if self.mdei_run.active {
            self.flush_mdei_only_cold(list);
        }
        if self.mdei_run.prepass_pending {
            self.flush_prepass_queue_cold(list);
        }
        if self.mdei_run.expanded_pending {
            self.flush_expanded_direct_cold(list);
        }
        if self.mdei_run.window_vis_latch.is_pending() {
            self.flush_pending_window_visibility_cold(list);
        }
    }

    /// Returns whether finishing an MDEI flush must bump `list.indirect_epoch()`
    /// and invalidate cached indirect-argument expansions. Non-UAV graphics
    /// corner-mesh draws write only to a freshly allocated expansion buffer and
    /// preserve `corner_indirect_cache` across consecutive draws.
    #[inline]
    pub(super) const fn mdei_flush_bumps_indirect_epoch(
        kind: u32,
        compute: bool,
        corner_vpg: u32,
        writes_uav: bool,
    ) -> bool {
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        compute || kind == DISPATCH || (kind == MESH && corner_vpg == 0) || writes_uav
    }

    #[inline]
    pub(super) fn finish_mdei_flush(
        &mut self,
        list: &HostList,
        kind: u32,
        compute: bool,
        writes_uav: bool,
        window_visibility_barrier: bool,
    ) {
        let mdei_wv = window_visibility_barrier.then(|| self.mdei_run.take_mdei_window_vis_bufs());
        if compute {
            list.note_prior_indirect_hazard();
        } else {
            if pass_hoist_should_latch_drawn(mdei_pass_hoist_mode(), writes_uav) {
                self.pass_has_drawn = true;
            }
            if writes_uav {
                list.note_prior_gpu_write();
            }
        }
        let corner_vpg = self.mdei_run.corner_verts_per_group;
        if Self::mdei_flush_bumps_indirect_epoch(kind, compute, corner_vpg, writes_uav) {
            list.bump_indirect_epoch();
            if self.has_any_indirect_cache() {
                self.clear_all_indirect_caches();
            }
        }
        self.mdei_run.clear_for_reuse();
        self.flush_deferred_ff(list);
        if let Some(captured) = mdei_wv {
            self.mdei_run
                .arm_window_visibility(list.id(), captured.as_ref().map(|(bufs, len)| &bufs[..*len]));
        }
    }

    #[inline(never)]
    pub(super) fn flush_mdei_only_cold(&mut self, list: &HostList) {
        self.mdei_run.active = false;
        let window_visibility_barrier = self.mdei_run.window_visibility_barrier;
        let n = self.mdei_run.draws.len();
        if n == 0 {
            self.mdei_run.clear_for_reuse();
            self.clear_mdei_ff_deferred();
            return;
        }
        if list.id() != self.mdei_run.list_id {
            once!("mdei: flush called on mismatched HostList; dropping stale run");
            self.mdei_run.clear_for_reuse();
            self.clear_mdei_ff_deferred();
            return;
        }
        let direct = self.mdei_run.direct;
        let inline_gather = self.mdei_run.inline_gather;
        let pass_hoist = !direct && !inline_gather && self.mdei_run.pass_hoist;
        let compute = self.mdei_run.compute;
        let kind = self.mdei_run.kind;
        let writes_uav = self.mdei_run.writes_uav;
        let corner_vpg = self.mdei_run.corner_verts_per_group;
        let plain_sig_raw = self.mdei_run.plain_sig_raw as *mut std::ffi::c_void;

        let mode = mdei_pass_hoist_mode();
        let corner_prepass_on = corner_vpg != 0 && crate::indirect::corner_prepass_enabled();
        let min_run = if corner_vpg != 0 {
            if pass_hoist && mode == PassHoistMode::PrePass && corner_prepass_on {
                1
            } else {
                2
            }
        } else if direct {
            crate::indirect::mdei_direct_min_run()
        } else {
            crate::indirect::mdei_min_run()
        };
        let gather_ready = if corner_vpg != 0 {
            crate::indirect::corner_mdei_gather_ready()
        } else {
            crate::indirect::mdei_gather_ready()
        };
        let defer_prepass = mdei_defer_prepass_ok_with_midpass(
            corner_vpg,
            corner_prepass_on,
            crate::indirect::corner_midpass_enabled(),
            pass_hoist,
            mode,
            compute,
            kind,
            writes_uav,
            self.pass_has_drawn,
            self.mdei_run.window_visibility_barrier,
            n,
            min_run,
            gather_ready,
            self.can_defer_prepass_entry(list),
        );

        if defer_prepass {
            if corner_vpg != 0 && n == 1 {
                if self.try_stage_corner_solo_prepass(list, corner_vpg, plain_sig_raw as usize) {
                    self.mdei_run.clear_for_reuse();
                    self.clear_mdei_ff_deferred();
                    return;
                }
                crate::indirect::note_corner_prepass_reject(
                    crate::indirect::CornerPrepassReject::Stage,
                );
            } else {
                match self.try_emit_mdei_batch(list, kind, compute, direct, true) {
                    MdeiEmitOutcome::StagedPrepass => {
                        self.mdei_run.clear_for_reuse();
                        self.clear_mdei_ff_deferred();
                        return;
                    }
                    MdeiEmitOutcome::Emitted => {
                        self.finish_mdei_flush(list, kind, compute, writes_uav, window_visibility_barrier);
                        return;
                    }
                    MdeiEmitOutcome::Failed => {
                        if corner_vpg != 0 {
                            crate::indirect::note_corner_prepass_reject(
                                crate::indirect::CornerPrepassReject::Stage,
                            );
                        }
                    }
                }
            }
        } else if corner_vpg != 0 && pass_hoist && mode == PassHoistMode::PrePass && corner_prepass_on {
            let reason = if let Some(r) = self.prepass_defer_reject_reason(
                list.id(),
                self.mdei_run.pso_raw,
                self.mdei_run.root_raw,
            ) {
                r
            } else if self.pass_has_drawn {
                crate::indirect::CornerPrepassReject::Drawn
            } else if !gather_ready {
                crate::indirect::CornerPrepassReject::Stage
            } else {
                crate::indirect::CornerPrepassReject::KillOrUav
            };
            crate::indirect::note_corner_prepass_reject(reason);
        }
        // If `CornerVs` `PrePass` deferral was unavailable or rejected, fall back cleanly
        // to existing `inline_gather` (`n >= 2`) or `expand_corner_mesh_draw` (`n == 1`)
        // without ever emitting a mid-pass `hoist_pass_gathers` switch.
        if corner_vpg != 0 && self.mdei_run.pass_hoist {
            self.mdei_run.pass_hoist = false;
            self.mdei_run.inline_gather = true;
        }

        // Before emitting Draw #0 (or any non-prepass run/fallback), flush all
        // staged pre-pass indirect runs under ONE single coalesced `gather_cs`
        // strictly BEFORE Draw #0 and latch `self.pass_has_drawn = true`.
        if self.mdei_run.prepass_pending {
            let baseline = self.snapshot_prepass_entry(0, 0, 0, 0, kind, false, false, corner_vpg);
            debug_assert!(
                baseline.is_some(),
                "active MDEI run while prepass_pending must be snapshottable"
            );
            let _ = self.flush_prepass_queue_inner(list, baseline.is_some());
            if let Some(ref b) = baseline {
                // SAFETY: open list; `baseline` captures this run's live Draw #0 state.
                unsafe { self.rebind_prepass_baseline(list, b) };
                self.host_pipeline = b.pso_raw;
                self.host_roots[0] = b.root_raw;
                if matches!(b.kind, 0 | 1) {
                    self.v2_bind.set_topology(b.host_topology as i32);
                }
            }
        }

        if compute {
            crate::barriers::loom_dispatch(list);
            list.note_compute_work();
        } else {
            crate::barriers::loom_work(list);
            if crate::barriers::discard_zero::dag_overwrite_elide_enabled()
                && self.targets_need_discard_taint(list)
            {
                self.taint_bound_targets_for_discard(list, false);
            }
            list.note_draw_work(if precise_gfx_uav_stage() { writes_uav } else { true });
        }

        // Fast path: solo draw (Draw #0 is already bound verbatim on `list.list` and `self.sent`).
        if n == 1 {
            #[cfg(feature = "diagnostics")]
            {
                mdei_stats::add(mdei_stats::SOLO_RUNS, 1);
                mdei_stats::maybe_report();
            }
            if !compute {
                crate::query::before_draw(list);
            }
            let d0 = &self.mdei_run.draws[0];
            if direct {
                let a = d0.direct_args;
                // SAFETY: open list with Draw #0 bound verbatim.
                unsafe {
                    if kind == 1 {
                        list.list.DrawIndexedInstanced(a[0], a[1], a[2], a[3] as i32, a[4]);
                    } else {
                        list.list.DrawInstanced(a[0], a[1], a[2], a[3]);
                    }
                }
            } else {
                let d0_src_at = d0.src_at;
                let src_raw = self.mdei_run.buf_raws[usize::from(d0.src_buf_idx)] as *mut std::ffi::c_void;
                // SAFETY: open list, immortal plain signature, live source buffer held by `list.hold_copy` / `rect_indirect_cache`.
                unsafe {
                    if corner_vpg != 0 {
                        let d0_stride = self.mdei_run.corner_d0_stride;
                        let d0_args = self.mdei_run.corner_d0_arguments;
                        let opt_on = crate::indirect::corner_indirect_opt_enabled();
                        let key = CornerIndirectKey {
                            list_id: list.id(),
                            epoch: list.indirect_epoch(),
                            stride: d0_stride,
                            records: 1,
                            arguments: d0_args,
                            count: None,
                            vertices_per_group: corner_vpg,
                        };
                        let cached = opt_on
                            .then(|| self.corner_indirect_cache_lookup(key))
                            .flatten();
                        let expanded = if let Some((dst, dst_raw, dst_at)) = cached {
                            Some((dst, dst_raw, dst_at, false))
                        } else if let Some(src_buf) = ID3D12Resource::from_raw_borrowed(&src_raw) {
                            crate::indirect::expand_corner_mesh_draw(
                                list,
                                (src_buf, d0_src_at),
                                None,
                                d0_stride,
                                1,
                                corner_vpg,
                            )
                            .map(|(dst, dst_at)| {
                                let dst_raw = dst.as_raw();
                                if opt_on {
                                    let post_key = CornerIndirectKey {
                                        epoch: list.indirect_epoch(),
                                        ..key
                                    };
                                    self.corner_indirect_cache_insert(post_key, dst.clone(), dst_at);
                                }
                                (dst, dst_raw, dst_at, true)
                            })
                        } else {
                            None
                        };
                        if let Some((_dst, dst_raw, dst_at, did_compute)) = expanded {
                            if did_compute {
                                let pso_ptr = self.mdei_run.pso_raw as *mut std::ffi::c_void;
                                if let Some(pso) = ID3D12PipelineState::from_raw_borrowed(&pso_ptr) {
                                    crate::pipeline::host::bind_pso_raw(pso.as_raw() as usize, || {
                                        list.list.SetPipelineState(pso);
                                    });
                                    self.host_pipeline = self.mdei_run.pso_raw;
                                } else {
                                    self.host_pipeline = 0;
                                }
                                self.host_roots[1] = 0;
                                self.sent.begin(true);
                            }
                            if let (Some(sig), Some(dst_buf)) = (
                                ID3D12CommandSignature::from_raw_borrowed(&plain_sig_raw),
                                ID3D12Resource::from_raw_borrowed(&dst_raw),
                            ) {
                                #[cfg(not(feature = "diagnostics"))]
                                list.note_program(|| {
                                    format!("{} corner_vpg={corner_vpg} n=1", self.program_text("mdei_solo"))
                                });
                                self.sent.sync_cbvs(list, compute);
                                list.list.ExecuteIndirect(sig, 1, dst_buf, dst_at, None, 0);
                            }
                        }
                    } else if infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 2 {
                        list.list.Dispatch(1, 1, 1);
                    } else if infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 10 {
                        list.list7.DispatchMesh(1, 1, 1);
                    } else if let (Some(sig), Some(src_buf)) = (
                        ID3D12CommandSignature::from_raw_borrowed(&plain_sig_raw),
                        ID3D12Resource::from_raw_borrowed(&src_raw),
                    ) {
                        #[cfg(not(feature = "diagnostics"))]
                        list.note_program(|| format!("{} kind={kind} n=1", self.program_text("mdei_solo")));
                        self.sent.sync_cbvs(list, compute);
                        list.list.ExecuteIndirect(sig, 1, src_buf, d0_src_at, None, 0);
                    }
                }
            }
            self.finish_mdei_flush(list, kind, compute, writes_uav, window_visibility_barrier);
            return;
        }

        if n >= min_run && self.try_emit_mdei_batch(list, kind, compute, direct, false) == MdeiEmitOutcome::Emitted {
            self.finish_mdei_flush(list, kind, compute, writes_uav, window_visibility_barrier);
            return;
        }

        // Fallback solo replay (`n < min_run` or rare CommandSignature / ring failure).
        // `list.list` and `self.sent` currently hold Draw #0's exact baseline.
        #[cfg(feature = "diagnostics")]
        if n >= min_run {
            mdei_stats::add(mdei_stats::FALLBACK_SIG, 1);
        }
        let (union_desc_params, union_desc_len) =
            unpack_mdei_mask::<{ crate::indirect::MDEI_MAX_DESCS }>(self.mdei_run.union_desc_mask);
        let (union_const_params, union_const_len) =
            unpack_mdei_mask::<{ crate::indirect::MDEI_MAX_CONSTS }>(self.mdei_run.union_const_mask);
        let (union_vbv_slots, union_vbv_len) = unpack_mdei_vbv_mask(self.mdei_run.union_vbv_mask);
        let union_has_ibv = self.mdei_run.union_has_ibv;
        let mut touched_descs: [(u8, Arg, u64); crate::indirect::MDEI_MAX_DESCS] =
            [(0, Arg::Srv, 0); crate::indirect::MDEI_MAX_DESCS];
        let mut touched_desc_n = 0usize;
        for &param in &union_desc_params[..usize::from(union_desc_len)] {
            if let Some((dk, base)) = self.sent.baseline_desc(compute, param) {
                let arg_kind = match dk {
                    crate::indirect::MDEI_DESC_CBV => Arg::Cbv,
                    crate::indirect::MDEI_DESC_UAV => Arg::Uav,
                    _ => Arg::Srv,
                };
                touched_descs[touched_desc_n] = (param, arg_kind, base);
                touched_desc_n += 1;
            }
        }
        let mut touched_consts: [(u8, usize, [u32; SENT_WORDS_INLINE]); crate::indirect::MDEI_MAX_CONSTS] =
            [(0, 0, [0; SENT_WORDS_INLINE]); crate::indirect::MDEI_MAX_CONSTS];
        let mut touched_const_n = 0usize;
        for &param in &union_const_params[..usize::from(union_const_len)] {
            if let Some(base) = self.sent.baseline_const_words(compute, param) {
                let mut arr = [0u32; SENT_WORDS_INLINE];
                // SAFETY: `base.len() <= SENT_WORDS_INLINE`; `arr` is freshly stack-allocated.
                unsafe { copy_u32_inline(base.as_ptr(), arr.as_mut_ptr(), base.len()) };
                touched_consts[touched_const_n] = (param, base.len(), arr);
                touched_const_n += 1;
            }
        }

        if !compute {
            crate::query::before_draw(list);
        }
        // SAFETY: open list, immortal plain signature or direct draw, live source buffers.
        unsafe {
            if direct {
                let a0 = self.mdei_run.draws[0].direct_args;
                if kind == 1 {
                    list.list.DrawIndexedInstanced(a0[0], a0[1], a0[2], a0[3] as i32, a0[4]);
                } else {
                    list.list.DrawInstanced(a0[0], a0[1], a0[2], a0[3]);
                }
                for idx in 1..n {
                    let d = &self.mdei_run.draws[idx];
                    for &(param, arg_kind, base_val) in &touched_descs[..touched_desc_n] {
                        let val = (0..usize::from(d.desc_len))
                            .find(|&i| d.desc_params[i] == param)
                            .map_or(base_val, |i| d.desc_addrs[i]);
                        self.sent.set(list, false, u32::from(param), arg_kind, val);
                    }
                    for &(param, base_len, ref base_words) in &touched_consts[..touched_const_n] {
                        let slice = d.consts[..usize::from(d.const_len)]
                            .iter()
                            .find(|c| c.param == param)
                            .map_or(&base_words[..base_len], |c| {
                                let woff = c.words_off as usize;
                                &self.mdei_run.const_words[woff..woff + usize::from(c.len)]
                            });
                        self.sent.constants(list, false, u32::from(param), slice);
                    }
                    let vbv_slice = &self.mdei_run.vbv_entries
                        [d.vbv_off as usize..d.vbv_off as usize + usize::from(d.vbv_len)];
                    for &slot in &union_vbv_slots[..usize::from(union_vbv_len)] {
                        let view = vbv_slice
                            .iter()
                            .find(|&&(s, _)| s == slot)
                            .map_or(self.mdei_run.base_vbvs[usize::from(slot)], |&(_, v)| v);
                        list.list.IASetVertexBuffers(u32::from(slot), Some(&[view]));
                    }
                    if union_has_ibv {
                        let view = if d.ibv_idx != u16::MAX {
                            self.mdei_run.ibv_entries[usize::from(d.ibv_idx)]
                        } else {
                            self.mdei_run.base_ibv
                        };
                        list.list.IASetIndexBuffer(Some(&view));
                    }
                    let a = d.direct_args;
                    if kind == 1 {
                        list.list.DrawIndexedInstanced(a[0], a[1], a[2], a[3] as i32, a[4]);
                    } else {
                        list.list.DrawInstanced(a[0], a[1], a[2], a[3]);
                    }
                }
            } else if corner_vpg != 0
                && let Some(sig) = ID3D12CommandSignature::from_raw_borrowed(&plain_sig_raw)
            {
                let pso_ptr = self.mdei_run.pso_raw as *mut std::ffi::c_void;
                let orig_pso = ID3D12PipelineState::from_raw_borrowed(&pso_ptr);
                let mut did_compute = false;
                for idx in 0..n {
                    let d = &self.mdei_run.draws[idx];
                    if idx >= 1 {
                        for &(param, arg_kind, base_val) in &touched_descs[..touched_desc_n] {
                            let val = (0..usize::from(d.desc_len))
                                .find(|&i| d.desc_params[i] == param)
                                .map_or(base_val, |i| d.desc_addrs[i]);
                            self.sent.set(list, false, u32::from(param), arg_kind, val);
                        }
                        for &(param, base_len, ref base_words) in &touched_consts[..touched_const_n] {
                            let slice = d.consts[..usize::from(d.const_len)]
                                .iter()
                                .find(|c| c.param == param)
                                .map_or(&base_words[..base_len], |c| {
                                    let woff = c.words_off as usize;
                                    &self.mdei_run.const_words[woff..woff + usize::from(c.len)]
                                });
                            self.sent.constants(list, false, u32::from(param), slice);
                        }
                        let vbv_slice = &self.mdei_run.vbv_entries
                            [d.vbv_off as usize..d.vbv_off as usize + usize::from(d.vbv_len)];
                        for &slot in &union_vbv_slots[..usize::from(union_vbv_len)] {
                            let view = vbv_slice
                                .iter()
                                .find(|&&(s, _)| s == slot)
                                .map_or(self.mdei_run.base_vbvs[usize::from(slot)], |&(_, v)| v);
                            list.list.IASetVertexBuffers(u32::from(slot), Some(&[view]));
                        }
                        if union_has_ibv {
                            let view = if d.ibv_idx != u16::MAX {
                                self.mdei_run.ibv_entries[usize::from(d.ibv_idx)]
                            } else {
                                self.mdei_run.base_ibv
                            };
                            list.list.IASetIndexBuffer(Some(&view));
                        }
                    }
                    let src_raw = self.mdei_run.buf_raws[usize::from(d.src_buf_idx)] as *mut std::ffi::c_void;
                    if let Some(src_buf) = ID3D12Resource::from_raw_borrowed(&src_raw)
                        && let Some((dst_buf, dst_at)) = crate::indirect::expand_corner_mesh_draw(
                            list,
                            (src_buf, d.src_at),
                            None,
                            12,
                            1,
                            corner_vpg,
                        )
                    {
                        did_compute = true;
                        if let Some(pso) = orig_pso {
                            crate::pipeline::host::bind_pso_raw(pso.as_raw() as usize, || {
                                list.list.SetPipelineState(pso);
                            });
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        list.note_program(|| {
                            format!("{} corner_vpg={corner_vpg} idx={idx}/{n}", self.program_text("mdei_solo"))
                        });
                        self.sent.sync_cbvs(list, compute);
                        list.list.ExecuteIndirect(sig, 1, &dst_buf, dst_at, None, 0);
                    }
                }
                if did_compute {
                    self.host_pipeline = if orig_pso.is_some() {
                        self.mdei_run.pso_raw
                    } else {
                        0
                    };
                    self.host_roots[1] = 0;
                    self.sent.begin(true);
                }
            } else if let Some(sig) = ID3D12CommandSignature::from_raw_borrowed(&plain_sig_raw) {
                let tiny_dispatch = infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 2;
                let tiny_mesh = infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 10;
                let d0 = &self.mdei_run.draws[0];
                if tiny_dispatch {
                    list.list.Dispatch(1, 1, 1);
                } else if tiny_mesh {
                    list.list7.DispatchMesh(1, 1, 1);
                } else {
                    let src_raw = self.mdei_run.buf_raws[usize::from(d0.src_buf_idx)] as *mut std::ffi::c_void;
                    if let Some(src_buf) = ID3D12Resource::from_raw_borrowed(&src_raw) {
                        #[cfg(not(feature = "diagnostics"))]
                        list.note_program(|| {
                            format!("{} kind={kind} idx=0/{n}", self.program_text("mdei_solo"))
                        });
                        self.sent.sync_cbvs(list, compute);
                        list.list.ExecuteIndirect(sig, 1, src_buf, d0.src_at, None, 0);
                    }
                }
                for idx in 1..n {
                    let d = &self.mdei_run.draws[idx];
                    for &(param, arg_kind, base_val) in &touched_descs[..touched_desc_n] {
                        let val = (0..usize::from(d.desc_len))
                            .find(|&i| d.desc_params[i] == param)
                            .map_or(base_val, |i| d.desc_addrs[i]);
                        self.sent.set(list, compute, u32::from(param), arg_kind, val);
                    }
                    for &(param, base_len, ref base_words) in &touched_consts[..touched_const_n] {
                        let slice = d.consts[..usize::from(d.const_len)]
                            .iter()
                            .find(|c| c.param == param)
                            .map_or(&base_words[..base_len], |c| {
                                let woff = c.words_off as usize;
                                &self.mdei_run.const_words[woff..woff + usize::from(c.len)]
                            });
                        self.sent.constants(list, compute, u32::from(param), slice);
                    }
                    let vbv_slice = &self.mdei_run.vbv_entries
                        [d.vbv_off as usize..d.vbv_off as usize + usize::from(d.vbv_len)];
                    for &slot in &union_vbv_slots[..usize::from(union_vbv_len)] {
                        let view = vbv_slice
                            .iter()
                            .find(|&&(s, _)| s == slot)
                            .map_or(self.mdei_run.base_vbvs[usize::from(slot)], |&(_, v)| v);
                        list.list.IASetVertexBuffers(u32::from(slot), Some(&[view]));
                    }
                    if union_has_ibv {
                        let view = if d.ibv_idx != u16::MAX {
                            self.mdei_run.ibv_entries[usize::from(d.ibv_idx)]
                        } else {
                            self.mdei_run.base_ibv
                        };
                        list.list.IASetIndexBuffer(Some(&view));
                    }
                    if tiny_dispatch {
                        list.list.Dispatch(1, 1, 1);
                    } else if tiny_mesh {
                        list.list7.DispatchMesh(1, 1, 1);
                    } else {
                        let src_raw = self.mdei_run.buf_raws[usize::from(d.src_buf_idx)] as *mut std::ffi::c_void;
                        if let Some(src_buf) = ID3D12Resource::from_raw_borrowed(&src_raw) {
                            #[cfg(not(feature = "diagnostics"))]
                            list.note_program(|| {
                                format!("{} kind={kind} idx={idx}/{n}", self.program_text("mdei_solo"))
                            });
                            self.sent.sync_cbvs(list, compute);
                            list.list.ExecuteIndirect(sig, 1, src_buf, d.src_at, None, 0);
                        }
                    }
                }
            }
        }
        if union_vbv_len > 0 {
            self.input_vertex = None;
            if let Some(m) = self.ia_mirror.as_deref_mut() {
                m.forget_vb();
            }
        }
        if union_has_ibv {
            self.input_index = None;
            if let Some(m) = self.ia_mirror.as_deref_mut() {
                m.forget_ib();
            }
        }
        self.invalidate_last_draw();
        self.finish_mdei_flush(list, kind, compute, writes_uav, window_visibility_barrier);
    }

    /// Attempts to compact `self.mdei_run.draws` (`n >= min_run`) into ONE
    /// root+input-argument `ExecuteIndirect(N)`:
    /// - Direct draws (`direct == true`): packs `[prefix, inline_draw_args, pad]`
    ///   straight into the fence-guarded 32 MiB persistently-mapped upload ring
    ///   (ZERO GPU compute gather, ZERO UAV->INDIRECT barrier!).
    /// - Clean indirect draws (`!direct && !inline_gather`): stages CPU prefixes +
    ///   gather jobs into `HostList`'s coalesced submit prelude.
    /// - Hazardous indirect draws (`!direct && inline_gather`, `V3-4.2`): emits an
    ///   in-line mid-list `gather_cs` + scoped barriers + pipeline restoration right
    ///   before `ExecuteIndirect(N)`, eliminating `skip_prior_write` breaks!
    pub(super) fn try_emit_mdei_batch(
        &mut self,
        list: &HostList,
        kind: u32,
        compute: bool,
        direct: bool,
        allow_defer_prepass: bool,
    ) -> MdeiEmitOutcome {
        let n = self.mdei_run.draws.len();
        let corner_vpg = self.mdei_run.corner_verts_per_group;
        let inline_gather = !direct && self.mdei_run.inline_gather;
        let pass_hoist = !direct && !inline_gather && self.mdei_run.pass_hoist;
        debug_assert!(corner_vpg == 0 || (!direct && (inline_gather || pass_hoist)));
        let root_raw_ptr = self.mdei_run.root_raw as *mut std::ffi::c_void;
        // SAFETY: `p.root` stays alive for all in-flight lists via `host::retire`.
        let Some(root_sig) = (unsafe { ID3D12RootSignature::from_raw_borrowed(&root_raw_ptr) }) else {
            return MdeiEmitOutcome::Failed;
        };
        let pso_raw_ptr = self.mdei_run.pso_raw as *mut std::ffi::c_void;
        // Resolve `orig_pso` up front for `inline_gather` / `pass_hoist` so failure never leaves half-recorded state.
        let orig_pso = if inline_gather || pass_hoist {
            let Some(p) = (unsafe { ID3D12PipelineState::from_raw_borrowed(&pso_raw_ptr) }) else {
                return MdeiEmitOutcome::Failed;
            };
            Some(p)
        } else {
            None
        };

        // 1. Validate masks & unpack VBV / IBV / Descriptor (`SRV`/`CBV`/`UAV`) / Constant parameters.
        if self.mdei_run.union_desc_mask.count_ones() > crate::indirect::MDEI_MAX_DESCS as u32
            || self.mdei_run.union_const_mask.count_ones() > crate::indirect::MDEI_MAX_CONSTS as u32
            || self.mdei_run.union_vbv_mask.count_ones() > crate::indirect::MDEI_MAX_VBVS as u32
        {
            return MdeiEmitOutcome::Failed;
        }
        let has_ibv = self.mdei_run.union_has_ibv;
        let (vbv_slots, vbv_count) = unpack_mdei_vbv_mask(self.mdei_run.union_vbv_mask);
        if (has_ibv || vbv_count > 0) && !matches!(kind, 0 | 1) {
            return MdeiEmitOutcome::Failed;
        }
        let (desc_params, desc_count) =
            unpack_mdei_mask::<{ crate::indirect::MDEI_MAX_DESCS }>(self.mdei_run.union_desc_mask);
        let mut desc_kinds = [crate::indirect::MDEI_DESC_SRV; crate::indirect::MDEI_MAX_DESCS];
        let mut base_descs = [0u64; crate::indirect::MDEI_MAX_DESCS];
        for di in 0..usize::from(desc_count) {
            let Some((dk, v)) = self.sent.baseline_desc(compute, desc_params[di]) else {
                return MdeiEmitOutcome::Failed;
            };
            desc_kinds[di] = dk;
            base_descs[di] = v;
        }

        // 2. Canonical sorted root-constant parameters & minimal bounding diff spans.
        let (const_params, const_count) =
            unpack_mdei_mask::<{ crate::indirect::MDEI_MAX_CONSTS }>(self.mdei_run.union_const_mask);
        let mut const_min_s = [u8::MAX; crate::indirect::MDEI_MAX_CONSTS];
        let mut const_max_e = [0u8; crate::indirect::MDEI_MAX_CONSTS];
        for d in &self.mdei_run.draws[1..n] {
            for cs in &d.consts[..usize::from(d.const_len)] {
                if let Some(ci) = (0..usize::from(const_count)).find(|&i| const_params[i] == cs.param) {
                    const_min_s[ci] = const_min_s[ci].min(cs.diff_start);
                    const_max_e[ci] = const_max_e[ci].max(cs.diff_end);
                }
            }
        }
        let mut const_offsets = [0u8; crate::indirect::MDEI_MAX_CONSTS];
        let mut const_lens = [0u8; crate::indirect::MDEI_MAX_CONSTS];
        let mut const_base_lens = [0u8; crate::indirect::MDEI_MAX_CONSTS];
        let mut base_consts = [[0u32; SENT_WORDS_INLINE]; crate::indirect::MDEI_MAX_CONSTS];
        for ci in 0..usize::from(const_count) {
            if const_min_s[ci] >= const_max_e[ci] {
                return MdeiEmitOutcome::Failed;
            }
            let Some(base) = self.sent.baseline_const_words(compute, const_params[ci]) else {
                return MdeiEmitOutcome::Failed;
            };
            if usize::from(const_max_e[ci]) > base.len() {
                return MdeiEmitOutcome::Failed;
            }
            // SAFETY: `base.len() <= SENT_WORDS_INLINE`; `base_consts` is local.
            unsafe { copy_u32_inline(base.as_ptr(), base_consts[ci].as_mut_ptr(), base.len()) };
            const_base_lens[ci] = base.len() as u8;
            const_offsets[ci] = const_min_s[ci];
            const_lens[ci] = const_max_e[ci] - const_min_s[ci];
        }

        // Keep every 64-bit root descriptor (`SRV`/`CBV`/`UAV`) 8-byte aligned when a
        // preceding `CONSTANT` root param has an odd dword count (widen by 1 adjacent
        // unchanged baseline dword if available; bail out cleanly if unwidenable!).
        if desc_count > 0 && const_count > 0 {
            let mut di = 0usize;
            let mut ci = 0usize;
            let mut dw = if has_ibv { 4u32 } else { 0u32 } + u32::from(vbv_count) * 4;
            let mut last_ci: Option<usize> = None;
            while di < usize::from(desc_count) || ci < usize::from(const_count) {
                let take_desc = match (di < usize::from(desc_count), ci < usize::from(const_count)) {
                    (true, true) => desc_params[di] < const_params[ci],
                    (true, false) => true,
                    (false, true) => false,
                    (false, false) => unreachable!(),
                };
                if take_desc {
                    if (dw & 1) != 0
                        && let Some(pci) = last_ci
                    {
                        if const_offsets[pci] + const_lens[pci] < const_base_lens[pci] {
                            const_lens[pci] += 1;
                            dw += 1;
                        } else if const_offsets[pci] > 0 {
                            const_offsets[pci] -= 1;
                            const_lens[pci] += 1;
                            dw += 1;
                        }
                    }
                    if (dw & 1) != 0 {
                        return MdeiEmitOutcome::Failed;
                    }
                    dw += 2;
                    di += 1;
                } else {
                    dw += u32::from(const_lens[ci]);
                    last_ci = Some(ci);
                    ci += 1;
                }
            }
        }

        let key = crate::indirect::MdeiSigKey {
            root_raw: self.mdei_run.root_raw,
            kind,
            has_ibv,
            vbv_count,
            vbv_slots,
            desc_count,
            desc_params,
            desc_kinds,
            const_count,
            const_params,
            const_offsets,
            const_lens,
        };
        let Some(mdei_sig_raw) = crate::indirect::mdei_command_signature_raw(key, root_sig) else {
            return MdeiEmitOutcome::Failed;
        };
        // SAFETY: immortal TLS/global cached command signature.
        let Some(mdei_sig) = (unsafe { ID3D12CommandSignature::from_raw_borrowed(&mdei_sig_raw) }) else {
            return MdeiEmitOutcome::Failed;
        };

        let stride_dw = key.stride_dwords();
        let prefix_dw = key.prefix_dwords();
        let args_dw = key.args_dwords();
        let Some(total_bytes) = u64::from(key.byte_stride()).checked_mul(n as u64) else {
            return MdeiEmitOutcome::Failed;
        };
        let align = if key.has_64bit() { 8 } else { 4 };

        // 3. Pack CPU prefixes (plus inline draw args when `direct == true`) in exact
        //    canonical order: [IBV] -> [VBVs] -> [merged Descs & Consts] -> [direct args + pad].
        let (merged, merged_n) = key.merged_args();
        let pad_dw = stride_dw.saturating_sub(prefix_dw + args_dw);
        self.mdei_run.prefix_scratch.clear();
        let per_draw_dw = if direct { stride_dw as usize } else { prefix_dw as usize };
        let total_dw = n * per_draw_dw;
        self.mdei_run.prefix_scratch.reserve(total_dw);
        if !direct {
            self.mdei_run.entry_scratch.clear();
            self.mdei_run.entry_scratch.reserve(n);
        }
        // SAFETY: `prefix_scratch` has capacity >= `total_dw`, and each draw writes
        // exactly `per_draw_dw` dwords (`prefix_dw`, plus `args_dw + pad_dw` when `direct`).
        let start_dst = self.mdei_run.prefix_scratch.as_mut_ptr();
        let mut dst = start_dst;
        let adw = args_dw as usize;
        for d in &self.mdei_run.draws {
            if !direct {
                self.mdei_run.entry_scratch.push((d.src_buf_idx, d.src_at));
            }
            if has_ibv {
                let ibv = if d.ibv_idx != u16::MAX {
                    self.mdei_run.ibv_entries[usize::from(d.ibv_idx)]
                } else {
                    self.mdei_run.base_ibv
                };
                unsafe {
                    dst.write(ibv.BufferLocation as u32);
                    dst.add(1).write((ibv.BufferLocation >> 32) as u32);
                    dst.add(2).write(ibv.SizeInBytes);
                    dst.add(3).write(ibv.Format.0 as u32);
                    dst = dst.add(4);
                }
            }
            if vbv_count > 0 {
                let vbv_slice = &self.mdei_run.vbv_entries
                    [d.vbv_off as usize..d.vbv_off as usize + usize::from(d.vbv_len)];
                for &slot in &vbv_slots[..usize::from(vbv_count)] {
                    let vbv = vbv_slice
                        .iter()
                        .find(|&&(s, _)| s == slot)
                        .map_or(self.mdei_run.base_vbvs[usize::from(slot)], |&(_, v)| v);
                    unsafe {
                        dst.write(vbv.BufferLocation as u32);
                        dst.add(1).write((vbv.BufferLocation >> 32) as u32);
                        dst.add(2).write(vbv.SizeInBytes);
                        dst.add(3).write(vbv.StrideInBytes);
                        dst = dst.add(4);
                    }
                }
            }
            for &arg in &merged[..merged_n] {
                match arg {
                    crate::indirect::MdeiMergedArg::Desc(di) => {
                        let param = desc_params[di];
                        let val = (0..usize::from(d.desc_len))
                            .find(|&i| d.desc_params[i] == param)
                            .map_or(base_descs[di], |i| d.desc_addrs[i]);
                        unsafe {
                            dst.write(val as u32);
                            dst.add(1).write((val >> 32) as u32);
                            dst = dst.add(2);
                        }
                    }
                    crate::indirect::MdeiMergedArg::Const(ci) => {
                        let param = const_params[ci];
                        let off = usize::from(const_offsets[ci]);
                        let len = usize::from(const_lens[ci]);
                        let src = d.consts[..usize::from(d.const_len)]
                            .iter()
                            .find(|c| c.param == param)
                            .map_or(&base_consts[ci][off..off + len], |c| {
                                let woff = c.words_off as usize + off;
                                &self.mdei_run.const_words[woff..woff + len]
                            });
                        unsafe {
                            copy_u32_inline(src.as_ptr(), dst, len);
                            dst = dst.add(len);
                        }
                    }
                }
            }
            if direct {
                unsafe {
                    copy_u32_inline(d.direct_args.as_ptr(), dst, adw);
                    dst = dst.add(adw);
                    if pad_dw != 0 {
                        dst.write(0);
                        dst = dst.add(1);
                    }
                }
            }
        }
        // SAFETY: `written == total_dw <= capacity`, all `written` dwords initialized above.
        let written = unsafe { dst.offset_from(start_dst) as usize };
        debug_assert_eq!(written, total_dw);
        unsafe { self.mdei_run.prefix_scratch.set_len(written) };

        let (exec_buf, exec_off) = if direct {
            let Some((upload_buf, upload_off)) =
                crate::indirect::mdei_alloc_upload_offset(&self.mdei_run.prefix_scratch, align)
            else {
                return MdeiEmitOutcome::Failed;
            };
            (upload_buf, upload_off)
        } else if inline_gather {
            let Some((dst_buf, dst_off)) = crate::indirect::mdei_alloc_dst(total_bytes, align) else {
                return MdeiEmitOutcome::Failed;
            };
            if !dst_off.is_multiple_of(4) || dst_off.saturating_add(total_bytes) > u64::from(u32::MAX) {
                return MdeiEmitOutcome::Failed;
            }
            // Build contiguous `[prefixes..., grouped 5-dword job headers...]` in `inline_words`.
            self.mdei_run.inline_words.clear();
            self.mdei_run.inline_words.reserve(written + n * 5);
            self.mdei_run.inline_words.extend_from_slice(&self.mdei_run.prefix_scratch);
            self.mdei_run.inline_src_groups.clear();
            let dst_base_dw = (dst_off / 4) as u32;
            let num_srcs = self.mdei_run.buf_raws.len();
            for src_idx in 0..num_srcs {
                let jobs_off_dw = self.mdei_run.inline_words.len() as u32;
                let mut job_count = 0u32;
                for (draw_i, &(bi, src_at)) in self.mdei_run.entry_scratch.iter().enumerate() {
                    if usize::from(bi) == src_idx {
                        let dst_dw = dst_base_dw + (draw_i as u32) * stride_dw;
                        let src_dw = (src_at / 4) as u32;
                        let pre_dw = (draw_i as u32) * prefix_dw;
                        self.mdei_run
                            .inline_words
                            .extend_from_slice(&[dst_dw, src_dw, pre_dw, prefix_dw, args_dw]);
                        job_count += 1;
                    }
                }
                if job_count > 0 {
                    self.mdei_run.inline_src_groups.push((src_idx, jobs_off_dw, job_count));
                }
            }
            let Some((_upload_buf, upload_gpu)) =
                crate::indirect::mdei_alloc_upload(&self.mdei_run.inline_words)
            else {
                return MdeiEmitOutcome::Failed;
            };
            let is_compute_queue = list.alloc_kind() == crate::allocators::COMPUTE;
            if corner_vpg != 0 {
                if !crate::indirect::record_corner_mdei_gather_inline(
                    &list.list,
                    &list.list7,
                    is_compute_queue,
                    &self.mdei_run.buf_raws,
                    dst_buf,
                    upload_gpu,
                    &self.mdei_run.inline_src_groups,
                    corner_vpg,
                    Some(list),
                ) {
                    return MdeiEmitOutcome::Failed;
                }
                crate::indirect::note_corner_mdei_batch(n as u64);
            } else if !crate::indirect::record_mdei_gather_inline(
                &list.list,
                &list.list7,
                is_compute_queue,
                &self.mdei_run.buf_raws,
                dst_buf,
                upload_gpu,
                &self.mdei_run.inline_src_groups,
                Some(list),
            ) {
                return MdeiEmitOutcome::Failed;
            }
            // Restore title PSO (and Compute Root Signature + args on compute batches) right before ExecuteIndirect.
            let pso = orig_pso.expect("resolved orig_pso for inline_gather");
            // SAFETY: open list; `root_sig`/`pso` are immortal; `self.sent` holds Draw #0's exact baseline.
            unsafe {
                if compute {
                    list.list.SetComputeRootSignature(root_sig);
                    crate::pipeline::host::bind_pso_raw(pso.as_raw() as usize, || {
                        list.list.SetPipelineState(pso);
                    });
                    self.sent.rebind_all_compute(list);
                    self.host_roots[1] = self.mdei_run.root_raw;
                    self.host_pipeline = self.mdei_run.pso_raw;
                } else {
                    crate::pipeline::host::bind_pso_raw(pso.as_raw() as usize, || {
                        list.list.SetPipelineState(pso);
                    });
                    self.host_pipeline = self.mdei_run.pso_raw;
                    self.host_roots[1] = 0;
                    self.sent.begin(true);
                }
            }
            list.note_compute_stage();
            list.mark_gpu_clamp_work();
            (dst_buf, dst_off)
        } else if pass_hoist {
            let mode = mdei_pass_hoist_mode();
            let corner_midpass = corner_vpg != 0 && crate::indirect::corner_midpass_enabled();
            // `V6-E2` Bucket 1 guardrail: in `PrePass` mode, once Draw #0 has executed
            // (`pass_has_drawn == true`), NEVER emit a mid-pass `gather_cs` WFI switch
            // for non-CornerVs runs (CornerVs batches consecutive runs into chunked flushes).
            if mode == PassHoistMode::PrePass && self.pass_has_drawn && !corner_midpass {
                return MdeiEmitOutcome::Failed;
            }
            // Cycle 6C: `CornerVs` `pass_hoist` is strictly `PrePass`-deferred (never unbatched mid-pass).
            if corner_vpg != 0
                && (mode != PassHoistMode::PrePass
                    || !allow_defer_prepass
                    || !crate::indirect::corner_prepass_enabled())
            {
                return MdeiEmitOutcome::Failed;
            }
            let reset_per_run = mode == PassHoistMode::Legacy;
            let boundary_epoch = if self.pass_boundary_epoch == u64::MAX {
                list.indirect_epoch()
            } else {
                self.pass_boundary_epoch
            };
            let has_staged_prepass = self
                .prepass_queue
                .as_deref()
                .is_some_and(|q| !q.entries.is_empty());
            let will_defer_prepass = allow_defer_prepass
                && mode == PassHoistMode::PrePass
                && (!self.pass_has_drawn || corner_midpass)
                && matches!(kind, 0 | 1)
                && (corner_vpg == 0 || crate::indirect::corner_prepass_enabled());
            let batch_non_empty = self.pass_gather_batch.as_deref().is_some_and(|b| !b.is_empty());
            let batch_epoch = self
                .pass_gather_batch
                .as_deref()
                .map_or(boundary_epoch, |b| b.pass_boundary_epoch());
            // Never wipe, overwrite, or bypass already-staged pre-pass entries without executing them.
            if !prepass_guard_allows_immediate_stage(
                has_staged_prepass,
                will_defer_prepass,
                reset_per_run,
                batch_non_empty,
                batch_epoch,
                boundary_epoch,
            ) {
                return MdeiEmitOutcome::Failed;
            }
            let Some((dst_buf, dst_off)) = crate::indirect::mdei_alloc_dst(total_bytes, align) else {
                return MdeiEmitOutcome::Failed;
            };
            if !dst_off.is_multiple_of(4) || dst_off.saturating_add(total_bytes) > u64::from(u32::MAX) {
                return MdeiEmitOutcome::Failed;
            }
            let prepass_entry = if will_defer_prepass {
                let Some(mut entry) = self.snapshot_prepass_entry_inner(
                    mdei_sig_raw as usize,
                    dst_buf.as_raw() as usize,
                    dst_off,
                    n as u32,
                    kind,
                    vbv_count > 0,
                    has_ibv,
                    corner_vpg,
                    true,
                ) else {
                    return MdeiEmitOutcome::Failed;
                };
                entry.modifies_root_mask =
                    self.mdei_run.union_desc_mask | self.mdei_run.union_const_mask;
                Some(entry)
            } else {
                None
            };
            let mut staged_ok = {
                let batch = self
                    .pass_gather_batch
                    .get_or_insert_with(|| Box::new(crate::indirect::PassGatherBatch::new()));
                stage_mdei_run_into_pass_batch_with_corner(
                    batch,
                    boundary_epoch,
                    boundary_epoch,
                    dst_buf.as_raw() as usize,
                    dst_off,
                    stride_dw,
                    prefix_dw,
                    args_dw,
                    &self.mdei_run.buf_raws,
                    &self.mdei_run.entry_scratch,
                    &self.mdei_run.prefix_scratch,
                    &mut self.mdei_run.pass_hoist_offsets,
                    reset_per_run,
                    corner_vpg,
                )
            };
            if !staged_ok && corner_midpass && has_staged_prepass && will_defer_prepass {
                // `PassGatherBatch` hit capacity mid-chunk: drain staged runs `0..K` in exact
                // order (preserving `self.sent` for the already-snapshotted `prepass_entry`)
                // and retry staging run `K+1` into the freshly cleared batch.
                let _ = self.flush_prepass_queue_inner(list, true);
                crate::indirect::note_corner_midpass_overflow();
                let fresh_epoch = list.indirect_epoch();
                self.pass_boundary_epoch = fresh_epoch;
                let batch = self
                    .pass_gather_batch
                    .get_or_insert_with(|| Box::new(crate::indirect::PassGatherBatch::new()));
                staged_ok = stage_mdei_run_into_pass_batch_with_corner(
                    batch,
                    fresh_epoch,
                    fresh_epoch,
                    dst_buf.as_raw() as usize,
                    dst_off,
                    stride_dw,
                    prefix_dw,
                    args_dw,
                    &self.mdei_run.buf_raws,
                    &self.mdei_run.entry_scratch,
                    &self.mdei_run.prefix_scratch,
                    &mut self.mdei_run.pass_hoist_offsets,
                    false,
                    corner_vpg,
                );
                if staged_ok {
                    // `flush_prepass_queue_inner(..., true)` preserved `self.sent` solely for
                    // the `!staged_ok` fallback below. `prepass_entry` is already snapshotted,
                    // while the live GPU now holds Run `K`'s state (`last_pso`/`last_root`),
                    // so invalidate graphics root tracking before the next draw (`Run K+2`).
                    self.host_roots[0] = 0;
                    self.sent.begin(false);
                } else if let Some(ref entry) = prepass_entry {
                    // Restore live GPU baseline to match preserved `self.sent` before fallback.
                    // SAFETY: open list; `entry` captures this run's live Draw #0 state.
                    unsafe { self.rebind_prepass_baseline(list, entry) };
                    self.host_pipeline = entry.pso_raw;
                    self.host_roots[0] = entry.root_raw;
                    if matches!(entry.kind, 0 | 1) {
                        self.v2_bind.set_topology(entry.host_topology as i32);
                    }
                    return MdeiEmitOutcome::Failed;
                }
            }
            if !staged_ok {
                if !has_staged_prepass
                    && let Some(batch) = self.pass_gather_batch.as_deref_mut()
                    && (reset_per_run || batch.pass_boundary_epoch() != boundary_epoch)
                {
                    batch.clear();
                }
                return MdeiEmitOutcome::Failed;
            }
            if let Some(entry) = prepass_entry {
                let queue = self
                    .prepass_queue
                    .get_or_insert_with(|| Box::new(PrepassMdeiQueue::default()));
                if queue.entries.is_empty() {
                    queue.list_id = list.id();
                    queue.heaps = self.host_heaps;
                }
                queue.entries.push(entry);
                self.mdei_run.prepass_pending = true;
                return MdeiEmitOutcome::StagedPrepass;
            }
            let batch = self
                .pass_gather_batch
                .get_or_insert_with(|| Box::new(crate::indirect::PassGatherBatch::new()));
            if !crate::indirect::hoist_pass_gathers(&list.list, &list.list7, false, batch, Some(list)) {
                return MdeiEmitOutcome::Failed;
            }
            if let Some(queue) = self.prepass_queue.as_deref_mut() {
                debug_assert!(queue.entries.is_empty());
                queue.clear();
            }
            self.mdei_run.prepass_pending = false;
            // Restore title graphics PSO after the pass-boundary compute gather; invalidate
            // compute root signature/args so any later compute work rebinds cleanly.
            let pso = orig_pso.expect("resolved orig_pso for pass_hoist");
            // SAFETY: open list; `pso` is immortal; graphics root signature & args remain bound.
            unsafe {
                crate::pipeline::host::bind_pso_raw(pso.as_raw() as usize, || {
                    list.list.SetPipelineState(pso);
                });
                self.host_pipeline = self.mdei_run.pso_raw;
                self.host_roots[1] = 0;
                self.sent.begin(true);
            }
            list.note_compute_stage();
            list.mark_gpu_clamp_work();
            (dst_buf, dst_off)
        } else {
            let Some((dst_buf, dst_off)) = crate::indirect::mdei_alloc_dst(total_bytes, align) else {
                return MdeiEmitOutcome::Failed;
            };
            if dst_off.saturating_add(total_bytes) > u64::from(u32::MAX) {
                return MdeiEmitOutcome::Failed;
            }
            if !list.push_mdei_run(
                dst_buf,
                dst_off,
                stride_dw,
                prefix_dw,
                args_dw,
                &self.mdei_run.buf_raws,
                &self.mdei_run.entry_scratch,
                &self.mdei_run.prefix_scratch,
            ) {
                return MdeiEmitOutcome::Failed;
            }
            (dst_buf, dst_off)
        };

        // 4. Emit ONE batched `ExecuteIndirect(N)` on `list.list`.
        self.sent.sync_cbvs(list, compute);
        if !compute {
            crate::query::before_draw(list);
        }
        // SAFETY: open list, immortal MDEI signature, `exec_buf` is immortal shared
        // fence-guarded 32 MiB ring (upload GENERIC_READ for direct, prelude- or
        // inline-barriered UAV->INDIRECT_ARGUMENT for indirect).
        unsafe {
            if !direct && infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 2 {
                list.list.Dispatch(1, 1, 1);
            } else if !direct && infinite_gpu_sim() == InfiniteGpuSim::Tiny && kind == 10 {
                list.list7.DispatchMesh(1, 1, 1);
            } else {
                #[cfg(not(feature = "diagnostics"))]
                list.note_program(|| {
                    let mode = if direct {
                        "direct"
                    } else if inline_gather {
                        "inline"
                    } else if pass_hoist {
                        "pass_hoist"
                    } else {
                        "prelude"
                    };
                    format!(
                        "{} mode={mode} kind={kind} n={n} off={exec_off:#x}",
                        self.program_text("mdei")
                    )
                });
                list.list
                    .ExecuteIndirect(mdei_sig, n as u32, exec_buf, exec_off, None, 0);
            }
        }

        // 5. D3D12 spec: root arguments and IA buffers modified by `ExecuteIndirect` are
        //    UNDEFINED afterwards — invalidate every modified root param & VBV/IBV cache!
        //    Keep `draws[n - 1]`'s live GPU VA in `Sent::values` (with `kinds == 0`) so
        //    `rebind_cbvs_cold` still rebinds any un-overwritten slot after a writable barrier.
        let last_draw = &self.mdei_run.draws[n - 1];
        for di in 0..usize::from(desc_count) {
            let param = desc_params[di];
            let last_va = (0..usize::from(last_draw.desc_len))
                .find(|&i| last_draw.desc_params[i] == param)
                .map_or(base_descs[di], |i| last_draw.desc_addrs[i]);
            self.sent
                .forget_mdei_desc(compute, u32::from(param), desc_kinds[di], last_va);
        }
        for ci in 0..usize::from(const_count) {
            self.sent.forget(compute, u32::from(const_params[ci]));
        }
        if vbv_count > 0 {
            self.input_vertex = None;
            if let Some(m) = self.ia_mirror.as_deref_mut() {
                m.forget_vb();
            }
        }
        if has_ibv {
            self.input_index = None;
            if let Some(m) = self.ia_mirror.as_deref_mut() {
                m.forget_ib();
            }
        }
        self.invalidate_last_draw();

        #[cfg(feature = "diagnostics")]
        {
            mdei_stats::add(mdei_stats::BATCHES, 1);
            mdei_stats::add(mdei_stats::DRAWS_BATCHED, n as u64);
            mdei_stats::add(mdei_stats::CALLS_SAVED, (n - 1) as u64);
            if inline_gather {
                mdei_stats::add(mdei_stats::INLINE_BATCHES, 1);
                mdei_stats::add(mdei_stats::INLINE_DRAWS, n as u64);
            }
            if vbv_count > 0 || has_ibv {
                mdei_stats::add(mdei_stats::VBV_IBV_BATCHES, 1);
            }
            mdei_stats::maybe_report();
        }
        MdeiEmitOutcome::Emitted
    }

    pub(super) fn prepass_snapshot_reject_reason(&self) -> Option<crate::indirect::CornerPrepassReject> {
        use crate::indirect::CornerPrepassReject;
        // `Sent::begin(false)` zeroes `e.0` without shrinking `extra[0]`, and does not clear
        // `words[0]`; only inspect actively bound slots so prior root sigs cannot latch PrePass off.
        if self.sent.extra[0].iter().any(|e| e.0 != 0) {
            return Some(CornerPrepassReject::StateExtra);
        }
        if (self.ff_dirty & FF_SHADING_RATE_IMG) != 0 {
            return Some(CornerPrepassReject::StateVrsDirty);
        }
        if self.viewports.len() > PREPASS_MAX_VIEWPORTS
            || self.scissors.len() > PREPASS_MAX_SCISSORS
        {
            return Some(CornerPrepassReject::StateVpSc);
        }
        for p in 0..SENT_INLINE {
            if self.sent.kinds[0][p] == Arg::Constants as u8 {
                let s = self.sent.const_slot[0][p];
                if s != u8::MAX {
                    let Some(ic) = self.sent.inline_consts[0].get(s as usize) else {
                        return Some(CornerPrepassReject::StateWords);
                    };
                    if usize::from(ic.len) > SENT_WORDS_INLINE {
                        return Some(CornerPrepassReject::StateWords);
                    }
                } else if !self.sent.words[0].get(p).is_some_and(|w| !w.is_empty()) {
                    return Some(CornerPrepassReject::StateWords);
                }
            }
        }
        None
    }

    pub(super) fn prepass_snapshot_state_ok(&self) -> bool {
        self.prepass_snapshot_reject_reason().is_none()
    }

    pub(super) fn prepass_queue_reject_reason(
        &self,
        list_id: u64,
    ) -> Option<crate::indirect::CornerPrepassReject> {
        if let Some(reason) = self.prepass_snapshot_reject_reason() {
            return Some(reason);
        }
        if let Some(q) = self.prepass_queue.as_deref()
            && !q.entries.is_empty()
            && (q.entries.len() >= PREPASS_MAX_RUNS
                || q.list_id != list_id
                || q.heaps != self.host_heaps
                || q.heaps != self.heaps)
        {
            return Some(crate::indirect::CornerPrepassReject::StateQueue);
        }
        None
    }

    pub(super) fn can_queue_prepass_with_current_state(&self, list_id: u64) -> bool {
        self.prepass_queue_reject_reason(list_id).is_none()
    }

    pub(super) fn prepass_defer_reject_reason(
        &self,
        list_id: u64,
        pso_raw: usize,
        root_raw: usize,
    ) -> Option<crate::indirect::CornerPrepassReject> {
        if pso_raw == 0 || root_raw == 0 {
            return Some(crate::indirect::CornerPrepassReject::StateOther);
        }
        self.prepass_queue_reject_reason(list_id)
    }

    pub(super) fn can_defer_prepass_state(&self, list_id: u64, pso_raw: usize, root_raw: usize) -> bool {
        self.prepass_defer_reject_reason(list_id, pso_raw, root_raw).is_none()
    }

    pub(super) fn can_defer_prepass_entry(&self, list: &HostList) -> bool {
        let list_id = list.id();
        self.mdei_run.list_id == list_id
            && self.can_defer_prepass_state(list_id, self.mdei_run.pso_raw, self.mdei_run.root_raw)
    }

    /// Stages one solo (`n == 1`) Tier-A `CornerVs` indirect draw into `prepass_queue`
    /// and `PassGatherBatch` (`prefix_dw = 0`, `args_dw = 4`, `stride_dw = 4`, 16 B slice
    /// in `mdei_alloc_dst`, executed with `corner_mesh_draw_signature()`).
    #[inline(never)]
    pub(super) fn try_stage_corner_solo_prepass(
        &mut self,
        list: &HostList,
        corner_vpg: u32,
        plain_sig_raw: usize,
    ) -> bool {
        let corner_midpass = corner_vpg != 0 && crate::indirect::corner_midpass_enabled();
        if corner_vpg == 0
            || plain_sig_raw == 0
            || self.mdei_run.draws.len() != 1
            || mdei_pass_hoist_mode() != PassHoistMode::PrePass
            || (self.pass_has_drawn && !corner_midpass)
            || self.mdei_run.writes_uav
            || self.mdei_run.window_visibility_barrier
            || !crate::indirect::corner_prepass_enabled()
        {
            return false;
        }
        let d0 = &self.mdei_run.draws[0];
        let d0_src_buf_idx = d0.src_buf_idx;
        let d0_src_at = d0.src_at;
        if self.mdei_run.buf_raws.get(usize::from(d0_src_buf_idx)).is_none()
            || !d0_src_at.is_multiple_of(4)
            || d0_src_at.saturating_add(12) > u64::from(u32::MAX)
        {
            return false;
        }
        let boundary_epoch = if self.pass_boundary_epoch == u64::MAX {
            list.indirect_epoch()
        } else {
            self.pass_boundary_epoch
        };
        let has_staged_prepass = self
            .prepass_queue
            .as_deref()
            .is_some_and(|q| !q.entries.is_empty());
        let batch_non_empty = self.pass_gather_batch.as_deref().is_some_and(|b| !b.is_empty());
        let batch_epoch = self
            .pass_gather_batch
            .as_deref()
            .map_or(boundary_epoch, |b| b.pass_boundary_epoch());
        if !prepass_guard_allows_immediate_stage(
            has_staged_prepass,
            true,
            false,
            batch_non_empty,
            batch_epoch,
            boundary_epoch,
        ) {
            return false;
        }
        let Some((dst_buf, dst_off)) = crate::indirect::mdei_alloc_dst(16, 4) else {
            return false;
        };
        if !dst_off.is_multiple_of(4) || dst_off.saturating_add(16) > u64::from(u32::MAX) {
            return false;
        }
        let Some(entry) = self.snapshot_prepass_entry_inner(
            plain_sig_raw,
            dst_buf.as_raw() as usize,
            dst_off,
            1,
            0, // DRAW
            false,
            false,
            corner_vpg,
            true,
        ) else {
            return false;
        };
        let mut staged_ok = {
            let batch = self
                .pass_gather_batch
                .get_or_insert_with(|| Box::new(crate::indirect::PassGatherBatch::new()));
            let solo_entry = [(d0_src_buf_idx, d0_src_at)];
            stage_mdei_run_into_pass_batch_with_corner(
                batch,
                boundary_epoch,
                boundary_epoch,
                dst_buf.as_raw() as usize,
                dst_off,
                4, // stride_dw
                0, // prefix_dw
                4, // args_dw
                &self.mdei_run.buf_raws,
                &solo_entry,
                &[],
                &mut self.mdei_run.pass_hoist_offsets,
                false,
                corner_vpg,
            )
        };
        if !staged_ok && corner_midpass && has_staged_prepass {
            let _ = self.flush_prepass_queue_inner(list, true);
            crate::indirect::note_corner_midpass_overflow();
            let fresh_epoch = list.indirect_epoch();
            self.pass_boundary_epoch = fresh_epoch;
            let solo_entry = [(d0_src_buf_idx, d0_src_at)];
            let batch = self
                .pass_gather_batch
                .get_or_insert_with(|| Box::new(crate::indirect::PassGatherBatch::new()));
            staged_ok = stage_mdei_run_into_pass_batch_with_corner(
                batch,
                fresh_epoch,
                fresh_epoch,
                dst_buf.as_raw() as usize,
                dst_off,
                4,
                0,
                4,
                &self.mdei_run.buf_raws,
                &solo_entry,
                &[],
                &mut self.mdei_run.pass_hoist_offsets,
                false,
                corner_vpg,
            );
            if staged_ok {
                // `entry` is already snapshotted; invalidate graphics root tracking because
                // the live GPU now holds Run `K`'s state after draining `prepass_queue`.
                self.host_roots[0] = 0;
                self.sent.begin(false);
            } else {
                // SAFETY: open list; `entry` captures this solo draw's live GPU state.
                unsafe { self.rebind_prepass_baseline(list, &entry) };
                self.host_pipeline = entry.pso_raw;
                self.host_roots[0] = entry.root_raw;
                if matches!(entry.kind, 0 | 1) {
                    self.v2_bind.set_topology(entry.host_topology as i32);
                }
                return false;
            }
        }
        if !staged_ok {
            if !has_staged_prepass
                && let Some(batch) = self.pass_gather_batch.as_deref_mut()
                && batch.pass_boundary_epoch() != boundary_epoch
            {
                batch.clear();
            }
            return false;
        }
        let queue = self
            .prepass_queue
            .get_or_insert_with(|| Box::new(PrepassMdeiQueue::default()));
        if queue.entries.is_empty() {
            queue.list_id = list.id();
            queue.heaps = self.host_heaps;
        }
        queue.entries.push(entry);
        self.mdei_run.prepass_pending = true;
        true
    }

    pub(super) fn capture_mdei_ff_snap(&mut self) {
        if self.viewports.len() > PREPASS_MAX_VIEWPORTS
            || self.scissors.len() > PREPASS_MAX_SCISSORS
        {
            if let Some(snap) = self.mdei_run.ff_snap.as_deref_mut() {
                snap.valid = false;
                snap.vrs_bound = None;
            }
            return;
        }
        let snap = self
            .mdei_run
            .ff_snap
            .get_or_insert_with(|| Box::new(PrepassFfSnapshot::default()));
        let (vp_len, sc_len) = copy_host_viewports_scissors(
            self.ui_halved,
            &self.viewports,
            &self.scissors,
            &mut snap.viewports,
            &mut snap.scissors,
        );
        snap.viewport_len = vp_len;
        snap.scissor_len = sc_len;
        snap.blend = self.blend;
        snap.stencil = self.stencil;
        snap.depth_bounds = self.depth_bounds;
        snap.shading_rate = self.shading_rate;
        snap.vrs_bound = self.vrs_bound.clone();
        snap.host_topology = self.host_topology;
        snap.valid = true;
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn snapshot_prepass_entry(
        &self,
        mdei_sig_raw: usize,
        dst_buf_raw: usize,
        dst_off: u64,
        n: u32,
        kind: u32,
        modifies_vb: bool,
        modifies_ib: bool,
        corner_vpg: u32,
    ) -> Option<PrepassDrawEntry> {
        self.snapshot_prepass_entry_inner(
            mdei_sig_raw,
            dst_buf_raw,
            dst_off,
            n,
            kind,
            modifies_vb,
            modifies_ib,
            corner_vpg,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn snapshot_prepass_entry_inner(
        &self,
        mdei_sig_raw: usize,
        dst_buf_raw: usize,
        dst_off: u64,
        n: u32,
        kind: u32,
        modifies_vb: bool,
        modifies_ib: bool,
        corner_vpg: u32,
        use_mdei_ff_snap: bool,
    ) -> Option<PrepassDrawEntry> {
        if self.mdei_run.pso_raw == 0
            || self.mdei_run.root_raw == 0
            || !self.prepass_snapshot_state_ok()
        {
            return None;
        }
        let ff_snap = if use_mdei_ff_snap {
            let s = self.mdei_run.ff_snap.as_deref()?;
            if !s.valid {
                return None;
            }
            Some(s)
        } else {
            None
        };
        let root_args = self.snapshot_sent_root_args(false, 0)?;
        let (
            viewports,
            viewport_len,
            scissors,
            scissor_len,
            blend,
            stencil,
            depth_bounds,
            shading_rate,
            vrs_bound,
            raw_topology,
        ) = if let Some(s) = ff_snap {
            (
                s.viewports,
                s.viewport_len,
                s.scissors,
                s.scissor_len,
                s.blend,
                s.stencil,
                s.depth_bounds,
                s.shading_rate,
                s.vrs_bound.clone(),
                s.host_topology,
            )
        } else {
            let mut viewports = [D3D12_VIEWPORT::default(); PREPASS_MAX_VIEWPORTS];
            let mut scissors = [RECT::default(); PREPASS_MAX_SCISSORS];
            let (viewport_len, scissor_len) = copy_host_viewports_scissors(
                self.ui_halved,
                &self.viewports,
                &self.scissors,
                &mut viewports,
                &mut scissors,
            );
            (
                viewports,
                viewport_len,
                scissors,
                scissor_len,
                self.blend,
                self.stencil,
                self.depth_bounds,
                self.shading_rate,
                self.vrs_bound.clone(),
                self.host_topology,
            )
        };
        let uses_ia = matches!(kind, 0 | 1);
        let vbv_mask = if uses_ia { MDEI_VBV_TRACKED_MASK } else { 0 };
        let vbvs = self.mdei_run.last_bound_vbvs;
        let ibv = (kind == 1).then_some(self.mdei_run.last_bound_ibv);
        let host_topology = if corner_vpg != 0 {
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0 as u32
        } else {
            raw_topology
        };
        Some(PrepassDrawEntry {
            pso_raw: self.mdei_run.pso_raw,
            root_raw: self.mdei_run.root_raw,
            mdei_sig_raw,
            dst_buf_raw,
            dst_off,
            n,
            kind,
            corner_vpg,
            host_topology,
            blend,
            stencil,
            depth_bounds,
            shading_rate,
            vrs_bound,
            viewports,
            viewport_len,
            scissors,
            scissor_len,
            vbvs,
            vbv_mask,
            ibv,
            root_args,
            modifies_vb,
            modifies_ib,
            modifies_root_mask: 0,
        })
    }

    pub(super) unsafe fn rebind_prepass_baseline(&self, list: &HostList, entry: &PrepassDrawEntry) {
        let plan = plan_prepass_rebind(&mut PrepassAppliedState::default(), entry);
        unsafe { self.rebind_prepass_baseline_with_plan(list, entry, &plan) };
    }

    pub(super) unsafe fn rebind_prepass_baseline_with_plan(
        &self,
        list: &HostList,
        entry: &PrepassDrawEntry,
        plan: &PrepassRebindPlan,
    ) {
        let root_ptr = entry.root_raw as *mut std::ffi::c_void;
        let pso_ptr = entry.pso_raw as *mut std::ffi::c_void;
        unsafe {
            if plan.bind_root
                && let Some(root_sig) = ID3D12RootSignature::from_raw_borrowed(&root_ptr)
            {
                list.list.SetGraphicsRootSignature(root_sig);
            }
            if plan.bind_pso
                && let Some(pso) = ID3D12PipelineState::from_raw_borrowed(&pso_ptr)
            {
                crate::pipeline::host::bind_pso_raw(pso.as_raw() as usize, || {
                    list.list.SetPipelineState(pso);
                });
            }
            if plan.bind_topology && matches!(entry.kind, 0 | 1) {
                list.list
                    .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(entry.host_topology as i32));
            }
            if plan.bind_viewports {
                viewports(list, &entry.viewports[..usize::from(entry.viewport_len)]);
            }
            if plan.bind_scissors {
                scissors(list, &entry.scissors[..usize::from(entry.scissor_len)]);
            }
            if plan.bind_blend
                && let Some(blend) = entry.blend
            {
                list.list.OMSetBlendFactor(Some(&blend));
            }
            if plan.bind_stencil
                && let Some(stencil) = entry.stencil
            {
                list.list.OMSetStencilRef(stencil);
            }
            if plan.bind_depth_bounds
                && let Some([min, max]) = entry.depth_bounds
                && crate::host::host().is_some_and(|h| h.depth_bounds())
            {
                list.list7.OMSetDepthBounds(min, max);
            }
            if plan.bind_shading_rate
                && let Some((base, combiners)) = entry.shading_rate
            {
                shading_rate(list, base, combiners);
            }
            if plan.bind_vrs_image
                && let Some(ref vrs_res) = entry.vrs_bound
            {
                crate::vrs::rebind_shading_rate_image(list, vrs_res);
            }
            for arg in &entry.root_args {
                let p = usize::from(arg.param);
                if p < SENT_INLINE && (plan.root_arg_mask & (1u64 << p)) == 0 {
                    continue;
                }
                let param = u32::from(arg.param);
                if arg.kind == Arg::Srv as u8 {
                    list.list.SetGraphicsRootShaderResourceView(param, arg.val);
                } else if arg.kind == Arg::Cbv as u8 {
                    list.list.SetGraphicsRootConstantBufferView(param, arg.val);
                } else if arg.kind == Arg::Uav as u8 {
                    list.list.SetGraphicsRootUnorderedAccessView(param, arg.val);
                } else if arg.kind == Arg::Table as u8 {
                    list.list
                        .SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: arg.val });
                } else if arg.kind == Arg::Constants as u8 {
                    if let Some(ref spill) = arg.spill_words {
                        if !spill.is_empty() {
                            list.list.SetGraphicsRoot32BitConstants(
                                param,
                                spill.len() as u32,
                                spill.as_ptr().cast(),
                                0,
                            );
                        }
                    } else if arg.const_len > 0 {
                        list.list.SetGraphicsRoot32BitConstants(
                            param,
                            u32::from(arg.const_len),
                            arg.const_words.as_ptr().cast(),
                            0,
                        );
                    }
                }
            }
            if matches!(entry.kind, 0 | 1) {
                let mut mask = plan.vbv_bind_mask;
                while mask != 0 {
                    let slot = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let view = entry.vbvs[slot];
                    list.list.IASetVertexBuffers(slot as u32, Some(&[view]));
                }
            }
            if plan.bind_ibv
                && entry.kind == 1
                && let Some(ibv) = entry.ibv
                && ibv.BufferLocation != 0
            {
                list.list.IASetIndexBuffer(Some(&ibv));
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn flush_prepass_queue_cold(&mut self, list: &HostList) {
        let _ = self.flush_prepass_queue_inner(list, false);
    }

    #[cold]
    #[inline(never)]
    pub(super) fn flush_prepass_queue_inner(&mut self, list: &HostList, restore_gfx_sent: bool) -> bool {
        let was_midpass = self.pass_has_drawn;
        self.mdei_run.prepass_pending = false;
        let Some(mut queue) = self.prepass_queue.take() else {
            if let Some(batch) = self.pass_gather_batch.as_deref_mut() {
                batch.clear();
            }
            return false;
        };
        if queue.entries.is_empty() || queue.list_id != list.id() {
            queue.clear();
            self.prepass_queue = Some(queue);
            if let Some(batch) = self.pass_gather_batch.as_deref_mut() {
                batch.clear();
            }
            return false;
        }
        // Always emit pending barriers before the single coalesced pre-pass gather.
        crate::barriers::loom_work(list);
        list.note_draw_work(false);
        let gathered = match self.pass_gather_batch.as_deref_mut() {
            Some(batch) if !batch.is_empty() => {
                crate::indirect::hoist_pass_gathers(&list.list, &list.list7, false, batch, Some(list))
            }
            _ => false,
        };
        if !gathered {
            once!("mdei prepass: hoist_pass_gathers failed; dropping ungathered prepass batch safely");
            if queue.entries.iter().any(|e| e.corner_vpg != 0) {
                crate::indirect::note_corner_prepass_reject(
                    crate::indirect::CornerPrepassReject::Stage,
                );
            }
            if let Some(batch) = self.pass_gather_batch.as_deref_mut() {
                batch.clear();
            }
            queue.clear();
            self.prepass_queue = Some(queue);
            self.pass_has_drawn = true;
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.sent.begin(true);
            if !restore_gfx_sent {
                self.host_roots[0] = 0;
                self.sent.begin(false);
            }
            return false;
        }
        list.note_compute_stage();
        list.mark_gpu_clamp_work();
        let diff_rebind = crate::indirect::prepass_diff_rebind_enabled();
        let mut applied = PrepassAppliedState::default();
        let mut last_pso = 0usize;
        let mut last_root = 0usize;
        let mut last_depth_bounds_set = false;
        let mut last_shading_rate_set = false;
        let mut last_vrs_raw = 0usize;
        let mut corner_solo_draws = 0u64;
        let mut corner_mdei_draws = 0u64;
        let mut total_state_skips = 0u64;
        let mut total_root_arg_skips = 0u64;
        for entry in &queue.entries {
            let sig_ptr = entry.mdei_sig_raw as *mut std::ffi::c_void;
            let dst_ptr = entry.dst_buf_raw as *mut std::ffi::c_void;
            let cur_vrs_raw = entry.vrs_bound.as_ref().map_or(0, |r| r.as_raw() as usize);
            let plan = if diff_rebind {
                plan_prepass_rebind_with_vrs(&mut applied, entry, cur_vrs_raw)
            } else {
                let mut p =
                    plan_prepass_rebind_with_vrs(&mut PrepassAppliedState::default(), entry, cur_vrs_raw);
                p.reset_depth_bounds = last_depth_bounds_set && entry.depth_bounds.is_none();
                p.reset_shading_rate = last_shading_rate_set && entry.shading_rate.is_none();
                p.reset_vrs_image = last_vrs_raw != 0 && cur_vrs_raw == 0;
                p
            };
            total_state_skips += plan.state_skips;
            total_root_arg_skips += plan.root_arg_skips;
            // SAFETY: `list` is open; `root`/`pso`/`mdei_sig` are immortal; `dst_buf` is
            // the fence-guarded MDEI ring slice populated by `hoist_pass_gathers` above.
            unsafe {
                if plan.reset_depth_bounds
                    && crate::host::host().is_some_and(|h| h.depth_bounds())
                {
                    depth_bounds(list, 0.0, 1.0);
                }
                if plan.reset_shading_rate {
                    shading_rate(list, 0, None);
                }
                if plan.reset_vrs_image && crate::vrs::image_active() {
                    list.list7.RSSetShadingRateImage(None);
                }
                self.rebind_prepass_baseline_with_plan(list, entry, &plan);
                // NOTE: Do NOT call `self.sent.sync_cbvs(list, false)` here!
                // `rebind_prepass_baseline_with_plan` binds `entry.root_raw` directly without
                // updating `self.sent`, so `sync_cbvs` would replay stale `self.sent` slots
                // from a prior graphics root signature onto `entry.root_raw` (crashing Pascal
                // `nvwgf2umx.dll+0x68a505` with `0xC0000005` read `0xffffffffffffffff`).
                // Entry #0 already binds 100% of `entry.root_args` fresh after `hoist_pass_gathers`,
                // and no barriers occur between entries in `queue.entries` (`id=1003` safe).
                crate::query::before_draw(list);
                if let (Some(sig), Some(dst_buf)) = (
                    ID3D12CommandSignature::from_raw_borrowed(&sig_ptr),
                    ID3D12Resource::from_raw_borrowed(&dst_ptr),
                ) {
                    list.list
                        .ExecuteIndirect(sig, entry.n, dst_buf, entry.dst_off, None, 0);
                }
            }
            if diff_rebind {
                applied.invalidate_after_execute_indirect(entry);
            }
            last_depth_bounds_set = entry.depth_bounds.is_some();
            last_shading_rate_set = entry.shading_rate.is_some();
            last_vrs_raw = cur_vrs_raw;
            if entry.corner_vpg != 0 {
                if entry.n == 1 {
                    corner_solo_draws += 1;
                } else {
                    corner_mdei_draws += u64::from(entry.n);
                }
            }
            last_pso = entry.pso_raw;
            last_root = entry.root_raw;
            #[cfg(feature = "diagnostics")]
            {
                if entry.n == 1 {
                    mdei_stats::add(mdei_stats::SOLO_RUNS, 1);
                } else {
                    mdei_stats::add(mdei_stats::BATCHES, 1);
                    mdei_stats::add(mdei_stats::DRAWS_BATCHED, u64::from(entry.n));
                    mdei_stats::add(mdei_stats::CALLS_SAVED, u64::from(entry.n.saturating_sub(1)));
                }
                mdei_stats::maybe_report();
            }
        }
        if last_depth_bounds_set
            && self.depth_bounds.is_none()
            && crate::host::host().is_some_and(|h| h.depth_bounds())
        {
            depth_bounds(list, 0.0, 1.0);
        }
        if last_shading_rate_set && self.shading_rate.is_none() {
            shading_rate(list, 0, None);
        }
        if last_vrs_raw != 0 && self.vrs_bound.is_none() && crate::vrs::image_active() {
            // SAFETY: open list with Tier 2 VRS image support active.
            unsafe { list.list7.RSSetShadingRateImage(None) };
        }
        if total_state_skips > 0 || total_root_arg_skips > 0 {
            crate::indirect::note_corner_prepass_rebind_skips(
                total_state_skips,
                total_root_arg_skips,
            );
        }
        if corner_solo_draws > 0 || corner_mdei_draws > 0 {
            crate::indirect::note_corner_prepass_batch(corner_solo_draws, corner_mdei_draws);
            if was_midpass {
                crate::indirect::note_corner_midpass_chunk(corner_solo_draws + corner_mdei_draws);
            }
        }
        // Unconditionally close the pre-pass boundary after Draw #0..#K so ZERO
        // mid-pass `Gfx -> Compute -> Gfx` switches can ever occur in this render pass.
        self.pass_has_drawn = true;
        self.host_pipeline = last_pso;
        self.host_roots[0] = last_root;
        self.host_roots[1] = 0;
        if !restore_gfx_sent {
            self.sent.begin(false);
        }
        self.sent.begin(true);
        self.ff_host_set &= !(FF_TOPOLOGY
            | FF_VIEWPORTS
            | FF_SCISSORS
            | FF_BLEND
            | FF_STENCIL
            | FF_DEPTH_BOUNDS
            | FF_SHADING_RATE
            | FF_SHADING_RATE_IMG);
        self.ff_dirty |= FF_TOPOLOGY | FF_VIEWPORTS | FF_SCISSORS;
        if self.blend.is_some() {
            self.ff_dirty |= FF_BLEND;
        }
        if self.stencil.is_some() {
            self.ff_dirty |= FF_STENCIL;
        }
        if self.depth_bounds.is_some() {
            self.ff_dirty |= FF_DEPTH_BOUNDS;
        }
        if self.shading_rate.is_some() {
            self.ff_dirty |= FF_SHADING_RATE;
        }
        if self.vrs_bound.is_some() {
            self.ff_dirty |= FF_SHADING_RATE_IMG;
        }
        // `rebind_prepass_baseline` always calls `IASetVertexBuffers`/`IASetIndexBuffer`
        // directly on `list.list`, so unconditionally invalidate IA caches whenever entries ran.
        self.input_vertex = None;
        self.input_index = None;
        self.v2_bind.invalidate_topology();
        if let Some(m) = self.ia_mirror.as_deref_mut() {
            m.forget_vb();
            m.forget_ib();
        }
        self.invalidate_last_draw();
        self.bump_draw_state();
        queue.clear();
        self.prepass_queue = Some(queue);
        true
    }
}

/// Outcome of [`State::try_emit_mdei_batch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MdeiEmitOutcome {
    Failed,
    Emitted,
    StagedPrepass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreMdeiFlush {
    OnlyRun,
    RunAndPrepass,
    All,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) const fn classify_append_fallback_flush(
    is_compute: bool,
    window_visibility_barrier: bool,
    mode: PassHoistMode,
    mdei_eligible: bool,
    allow_pass_hoist: bool,
    pass_has_drawn: bool,
    next_writes_uav: bool,
    run_pass_hoist: bool,
    run_writes_uav: bool,
) -> PreMdeiFlush {
    if is_compute && window_visibility_barrier {
        PreMdeiFlush::RunAndPrepass
    } else if matches!(mode, PassHoistMode::PrePass)
        && !is_compute
        && mdei_eligible
        && allow_pass_hoist
        && !pass_has_drawn
        && !next_writes_uav
        && run_pass_hoist
        && !run_writes_uav
    {
        PreMdeiFlush::OnlyRun
    } else {
        PreMdeiFlush::All
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) const fn classify_append_fallback_flush_with_midpass(
    is_compute: bool,
    window_visibility_barrier: bool,
    mode: PassHoistMode,
    mdei_eligible: bool,
    allow_pass_hoist: bool,
    pass_has_drawn: bool,
    next_writes_uav: bool,
    run_pass_hoist: bool,
    run_writes_uav: bool,
    corner_midpass_on: bool,
    run_corner_vpg: u32,
    next_corner_vpg: u32,
) -> PreMdeiFlush {
    let relax_drawn = corner_midpass_on && run_corner_vpg != 0 && next_corner_vpg != 0;
    classify_append_fallback_flush(
        is_compute,
        window_visibility_barrier,
        mode,
        mdei_eligible,
        allow_pass_hoist,
        pass_has_drawn && !relax_drawn,
        next_writes_uav,
        run_pass_hoist,
        run_writes_uav,
    )
}

pub(super) const PREPASS_MAX_RUNS: usize = 64;
pub(super) const PREPASS_MAX_VIEWPORTS: usize = 16;
pub(super) const PREPASS_MAX_SCISSORS: usize = 16;

/// Draw #0's fixed-function graphics state snapshotted when a `PassHoist` `MdeiRun` opens.
#[derive(Clone)]
pub(super) struct PrepassFfSnapshot {
    pub(super) valid: bool,
    pub(super) viewports: [D3D12_VIEWPORT; PREPASS_MAX_VIEWPORTS],
    pub(super) viewport_len: u8,
    pub(super) scissors: [RECT; PREPASS_MAX_SCISSORS],
    pub(super) scissor_len: u8,
    pub(super) blend: Option<[f32; 4]>,
    pub(super) stencil: Option<u32>,
    pub(super) depth_bounds: Option<[f32; 2]>,
    pub(super) shading_rate: Option<(u32, Option<[u32; 2]>)>,
    pub(super) vrs_bound: Option<ID3D12Resource>,
    pub(super) host_topology: u32,
}

impl Default for PrepassFfSnapshot {
    fn default() -> Self {
        Self {
            valid: false,
            viewports: [D3D12_VIEWPORT::default(); PREPASS_MAX_VIEWPORTS],
            viewport_len: 0,
            scissors: [RECT::default(); PREPASS_MAX_SCISSORS],
            scissor_len: 0,
            blend: None,
            stencil: None,
            depth_bounds: None,
            shading_rate: None,
            vrs_bound: None,
            host_topology: 0,
        }
    }
}

#[inline]
pub(super) fn copy_host_viewports_scissors(
    ui_halved: bool,
    src_vps: &[D3D12_VIEWPORT],
    src_scs: &[RECT],
    dst_vps: &mut [D3D12_VIEWPORT; PREPASS_MAX_VIEWPORTS],
    dst_scs: &mut [RECT; PREPASS_MAX_SCISSORS],
) -> (u8, u8) {
    let vp_len = src_vps.len().min(PREPASS_MAX_VIEWPORTS);
    for (dst, src) in dst_vps[..vp_len].iter_mut().zip(&src_vps[..vp_len]) {
        *dst = if ui_halved {
            crate::ui_half::viewport(src)
        } else {
            *src
        };
    }
    let sc_len = src_scs.len().min(PREPASS_MAX_SCISSORS);
    for (dst, src) in dst_scs[..sc_len].iter_mut().zip(&src_scs[..sc_len]) {
        *dst = if ui_halved {
            crate::ui_half::scissor(src)
        } else {
            *src
        };
    }
    (vp_len as u8, sc_len as u8)
}

pub(super) struct PrepassGfxRootArg {
    pub(super) param: u8,
    pub(super) kind: u8,
    pub(super) val: u64,
    pub(super) const_words: [u32; SENT_WORDS_INLINE],
    pub(super) const_len: u8,
    pub(super) spill_words: Option<Box<[u32]>>,
}

pub(super) struct ExpandedDirectDraw {
    pub(super) entry: PrepassDrawEntry,
    pub(super) vs_srv_param: u32,
    pub(super) records_va: u64,
    pub(super) verts: u32,
    pub(super) groups_x: u32,
}

pub(super) struct ExpandedIndirectDraw {
    pub(super) gfx_entry: PrepassDrawEntry,
    pub(super) vs_srv_param: u32,
    pub(super) cs_pso: ID3D12PipelineState,
    pub(super) cs_root: ID3D12RootSignature,
    pub(super) gfx_root: ID3D12RootSignature,
    pub(super) cs_records_param: u32,
    pub(super) cs_meta_param: u32,
    pub(super) cs_root_args: Vec<PrepassGfxRootArg>,
    pub(super) src_buf: ID3D12Resource,
    pub(super) src_off: u64,
    pub(super) count_buf: Option<ID3D12Resource>,
    pub(super) count_off: u64,
    pub(super) stride: u32,
    pub(super) verts: u32,
    pub(super) blocks_per_group: u32,
}

#[derive(Default)]
pub(super) struct ExpandedDirectBatch {
    pub(super) list_id: u64,
    pub(super) ind_heaps: [usize; 2],
    pub(super) items: Vec<ExpandedDirectDraw>,
    pub(super) indirect_items: Vec<ExpandedIndirectDraw>,
}

impl ExpandedDirectBatch {
    pub(super) fn clear(&mut self) {
        self.list_id = 0;
        self.ind_heaps = [0, 0];
        for mut item in self.items.drain(..) {
            recycle_root_args_vec(std::mem::take(&mut item.entry.root_args));
        }
        for mut item in self.indirect_items.drain(..) {
            recycle_root_args_vec(std::mem::take(&mut item.gfx_entry.root_args));
            recycle_root_args_vec(std::mem::take(&mut item.cs_root_args));
        }
    }
}

const ROOT_ARGS_POOL_MAX_VECS: usize = 64;
const ROOT_ARGS_POOL_MAX_CAP: usize = 64;

thread_local! {
    static ROOT_ARGS_POOL: std::cell::RefCell<Vec<Vec<PrepassGfxRootArg>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
pub(super) fn take_root_args_vec(min_cap: usize) -> Vec<PrepassGfxRootArg> {
    let mut v = ROOT_ARGS_POOL
        .with(|cell| cell.try_borrow_mut().ok().and_then(|mut pool| pool.pop()))
        .unwrap_or_default();
    v.clear();
    if v.capacity() < min_cap {
        v.reserve(min_cap - v.capacity());
    }
    v
}

#[inline]
pub(super) fn recycle_root_args_vec(mut v: Vec<PrepassGfxRootArg>) {
    if v.capacity() == 0 || v.capacity() > ROOT_ARGS_POOL_MAX_CAP {
        return;
    }
    v.clear();
    ROOT_ARGS_POOL.with(|cell| {
        if let Ok(mut pool) = cell.try_borrow_mut()
            && pool.len() < ROOT_ARGS_POOL_MAX_VECS
        {
            pool.push(v);
        }
    });
}

pub(super) const MAX_EXPANDED_BATCH_DRAWS: usize = 128;
pub(super) const MAX_EXPANDED_INDIRECT_BATCH_DRAWS: usize = 64;
/// Sentinel `ExpandedDirectDraw::vs_srv_param` for a pure read-only Tier-A `CornerVs`
/// draw co-queued inside `ExpandedDirectBatch::items` to preserve exact draw order
/// without flushing pending `ExpandedCs` CS->VS barriers (`Cache: NONE`, `0` flags).
pub(super) const CORNER_VS_NO_SRV_PARAM: u32 = u32::MAX;
/// Minimum run length for atomic-cursor indirect `ExpandedCs` batching (`K <= 2` uses
/// the zero-`dst_pre` / zero-`cursor_bar` single-draw path so solo draws and pairs never
/// pay extra barriers).
pub(super) const MIN_EXPANDED_INDIRECT_BATCH_DRAWS: usize = 3;

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn can_coqueue_corner_direct(
    expanded_pending: bool,
    has_indirect_items: bool,
    batch_list_id: u64,
    list_id: u64,
    batch_heaps: [usize; 2],
    heaps_now: [usize; 2],
    heaps_match_host: bool,
    item_count: usize,
    snapshot_ok: bool,
) -> bool {
    expanded_pending
        && !has_indirect_items
        && batch_list_id == list_id
        && batch_heaps == heaps_now
        && heaps_match_host
        && item_count < MAX_EXPANDED_BATCH_DRAWS
        && snapshot_ok
}

#[inline]
pub(super) fn count_expanded_direct_draws(items: &[ExpandedDirectDraw]) -> u64 {
    items
        .iter()
        .filter(|it| it.vs_srv_param != CORNER_VS_NO_SRV_PARAM)
        .count() as u64
}

#[inline]
unsafe fn apply_cs_root_args(list: &HostList, args: &[PrepassGfxRootArg]) {
    for arg in args {
        let param = u32::from(arg.param);
        // SAFETY: caller holds open command list with matching compute root signature bound.
        unsafe {
            if arg.kind == Arg::Srv as u8 {
                list.list.SetComputeRootShaderResourceView(param, arg.val);
            } else if arg.kind == Arg::Cbv as u8 {
                list.list.SetComputeRootConstantBufferView(param, arg.val);
            } else if arg.kind == Arg::Uav as u8 {
                list.list.SetComputeRootUnorderedAccessView(param, arg.val);
            } else if arg.kind == Arg::Table as u8 {
                list.list.SetComputeRootDescriptorTable(
                    param,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr: arg.val },
                );
            } else if arg.kind == Arg::Constants as u8 {
                if let Some(ref spill) = arg.spill_words {
                    if !spill.is_empty() {
                        list.list.SetComputeRoot32BitConstants(
                            param,
                            spill.len() as u32,
                            spill.as_ptr().cast(),
                            0,
                        );
                    }
                } else if arg.const_len > 0 {
                    list.list.SetComputeRoot32BitConstants(
                        param,
                        u32::from(arg.const_len),
                        arg.const_words.as_ptr().cast(),
                        0,
                    );
                }
            }
        }
    }
}

impl State {
    pub(super) fn snapshot_sent_root_args(
        &self,
        compute: bool,
        skip_mask: u64,
    ) -> Option<Vec<PrepassGfxRootArg>> {
        let side = usize::from(compute);
        let mut active_count = 0usize;
        for idx in 0..SENT_INLINE {
            if idx < 64 && (skip_mask & (1u64 << idx)) != 0 {
                continue;
            }
            if self.sent.kinds[side][idx] != 0 {
                active_count += 1;
            }
        }
        let mut root_args = take_root_args_vec(active_count);
        for idx in 0..SENT_INLINE {
            if idx < 64 && (skip_mask & (1u64 << idx)) != 0 {
                continue;
            }
            let k = self.sent.kinds[side][idx];
            if k == 0 {
                continue;
            }
            let mut arg = PrepassGfxRootArg {
                param: idx as u8,
                kind: k,
                val: self.sent.values[side][idx],
                const_words: [0; SENT_WORDS_INLINE],
                const_len: 0,
                spill_words: None,
            };
            if k == Arg::Constants as u8 {
                let s = self.sent.const_slot[side][idx];
                if s != u8::MAX {
                    let Some(ic) = self.sent.inline_consts[side].get(s as usize) else {
                        recycle_root_args_vec(root_args);
                        return None;
                    };
                    let len = usize::from(ic.len);
                    if len > SENT_WORDS_INLINE {
                        recycle_root_args_vec(root_args);
                        return None;
                    }
                    arg.const_len = ic.len;
                    arg.const_words[..len].copy_from_slice(&ic.words[..len]);
                } else {
                    let Some(w) = self.sent.words[side].get(idx) else {
                        recycle_root_args_vec(root_args);
                        return None;
                    };
                    if w.is_empty() {
                        recycle_root_args_vec(root_args);
                        return None;
                    }
                    arg.spill_words = Some(w.clone().into_boxed_slice());
                }
            }
            root_args.push(arg);
        }
        Some(root_args)
    }

    pub(super) fn snapshot_expanded_gfx_entry(
        &self,
        p: &HostPipeline,
        vs_srv_param: u32,
        groups_x: u32,
    ) -> Option<ExpandedDirectDraw> {
        if !self.prepass_snapshot_state_ok() {
            return None;
        }
        let skip = if vs_srv_param < 64 {
            1u64 << vs_srv_param
        } else {
            0
        };
        let root_args = self.snapshot_sent_root_args(false, skip)?;
        let mut viewports = [D3D12_VIEWPORT::default(); PREPASS_MAX_VIEWPORTS];
        let mut scissors = [RECT::default(); PREPASS_MAX_SCISSORS];
        let (viewport_len, scissor_len) = copy_host_viewports_scissors(
            self.ui_halved,
            &self.viewports,
            &self.scissors,
            &mut viewports,
            &mut scissors,
        );
        let entry = PrepassDrawEntry {
            pso_raw: p.pso.as_raw() as usize,
            root_raw: p.root.as_raw() as usize,
            mdei_sig_raw: 0,
            dst_buf_raw: 0,
            dst_off: 0,
            n: 1,
            kind: 0,
            corner_vpg: 1,
            host_topology: windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST.0
                as u32,
            blend: self.blend,
            stencil: self.stencil,
            depth_bounds: self.depth_bounds,
            shading_rate: self.shading_rate,
            vrs_bound: self.vrs_bound.clone(),
            viewports,
            viewport_len,
            scissors,
            scissor_len,
            vbvs: [D3D12_VERTEX_BUFFER_VIEW::default(); MDEI_VBV_SLOTS_TRACKED],
            vbv_mask: 0,
            ibv: None,
            root_args,
            modifies_vb: false,
            modifies_ib: false,
            modifies_root_mask: 0,
        };
        Some(ExpandedDirectDraw {
            entry,
            vs_srv_param,
            records_va: 0,
            verts: 0,
            groups_x,
        })
    }

    /// Emits ONE shared `cs_to_vs_global_barrier()` followed by all queued pull-VS
    /// `DrawInstanced` calls in `self.expanded_batch`.
    #[cold]
    #[inline(never)]
    pub(super) fn flush_expanded_direct_cold(&mut self, list: &HostList) {
        self.mdei_run.expanded_pending = false;
        let Some(mut batch) = self.expanded_batch.take() else {
            return;
        };
        if !batch.indirect_items.is_empty() {
            if batch.list_id == list.id() {
                self.flush_expanded_indirect_items(list, &batch.indirect_items);
            }
            batch.clear();
            self.expanded_batch = Some(batch);
            return;
        }
        if batch.items.is_empty() || batch.list_id != list.id() {
            batch.clear();
            self.expanded_batch = Some(batch);
            return;
        }
        let exp_k = count_expanded_direct_draws(&batch.items);
        if exp_k > 0 {
            crate::legacy::mesh_expand::emit_cs_to_vs_barrier(&list.list7);
            crate::legacy::mesh_expand::note_tier_b_direct_batch(exp_k, exp_k.saturating_sub(1));
        }
        let mut applied = PrepassAppliedState::default();
        let mut last_pso = 0usize;
        let mut last_root = 0usize;
        let mut last_depth_bounds_set = false;
        let mut last_shading_rate_set = false;
        let mut last_vrs_raw = 0usize;
        for item in &batch.items {
            let entry = &item.entry;
            let cur_vrs_raw = entry.vrs_bound.as_ref().map_or(0, |r| r.as_raw() as usize);
            let plan = plan_prepass_rebind_with_vrs(&mut applied, entry, cur_vrs_raw);
            // SAFETY: open command list; `pso`/`root` are immortal; `records_va` is in the
            // active ring half guarded by `cs_to_vs_global_barrier()` emitted above.
            unsafe {
                if plan.reset_depth_bounds
                    && crate::host::host().is_some_and(|h| h.depth_bounds())
                {
                    depth_bounds(list, 0.0, 1.0);
                }
                if plan.reset_shading_rate {
                    shading_rate(list, 0, None);
                }
                if plan.reset_vrs_image && crate::vrs::image_active() {
                    list.list7.RSSetShadingRateImage(None);
                }
                self.rebind_prepass_baseline_with_plan(list, entry, &plan);
                if item.vs_srv_param != CORNER_VS_NO_SRV_PARAM {
                    list.list
                        .SetGraphicsRootShaderResourceView(item.vs_srv_param, item.records_va);
                }
                crate::query::before_draw(list);
                list.list.DrawInstanced(item.verts, item.groups_x, 0, 0);
            }
            // Note: `DrawInstanced` never clobbers root args, so `applied` remains exact
            // across consecutive draws in the batch (including `root_args` dedup!).
            last_depth_bounds_set = entry.depth_bounds.is_some();
            last_shading_rate_set = entry.shading_rate.is_some();
            last_vrs_raw = cur_vrs_raw;
            last_pso = entry.pso_raw;
            last_root = entry.root_raw;
        }
        if last_depth_bounds_set
            && self.depth_bounds.is_none()
            && crate::host::host().is_some_and(|h| h.depth_bounds())
        {
            depth_bounds(list, 0.0, 1.0);
        }
        if last_shading_rate_set && self.shading_rate.is_none() {
            shading_rate(list, 0, None);
        }
        if last_vrs_raw != 0 && self.vrs_bound.is_none() && crate::vrs::image_active() {
            // SAFETY: open list with Tier 2 VRS image support active.
            unsafe { list.list7.RSSetShadingRateImage(None) };
        }
        self.pass_has_drawn = true;
        self.host_pipeline = last_pso;
        self.host_roots[0] = last_root;
        self.host_roots[1] = 0;
        self.sent.begin(false);
        self.sent.begin(true);
        self.ff_host_set &= !(FF_TOPOLOGY
            | FF_VIEWPORTS
            | FF_SCISSORS
            | FF_BLEND
            | FF_STENCIL
            | FF_DEPTH_BOUNDS
            | FF_SHADING_RATE
            | FF_SHADING_RATE_IMG);
        self.ff_dirty |= FF_TOPOLOGY | FF_VIEWPORTS | FF_SCISSORS;
        if self.blend.is_some() {
            self.ff_dirty |= FF_BLEND;
        }
        if self.stencil.is_some() {
            self.ff_dirty |= FF_STENCIL;
        }
        if self.depth_bounds.is_some() {
            self.ff_dirty |= FF_DEPTH_BOUNDS;
        }
        if self.shading_rate.is_some() {
            self.ff_dirty |= FF_SHADING_RATE;
        }
        if self.vrs_bound.is_some() {
            self.ff_dirty |= FF_SHADING_RATE_IMG;
        }
        self.v2_bind.invalidate_topology();
        self.invalidate_last_draw();
        self.bump_draw_state();
        batch.clear();
        self.expanded_batch = Some(batch);
    }

    #[cold]
    #[inline(never)]
    fn flush_expanded_indirect_items(
        &mut self,
        list: &HostList,
        items: &[ExpandedIndirectDraw],
    ) {
        let Some(ring) = crate::legacy::mesh_expand::ring() else {
            return;
        };
        let cap_blocks = (ring.half_bytes >> 8) as u32;
        if cap_blocks == 0 {
            return;
        }
        let half = list.with_mesh_epoch(ring.half_bytes, |epoch| {
            let h = epoch.active_half();
            let _ = epoch.reset_for_full_half_indirect(256);
            h
        });
        let records_base_va = ring.records_gpu[half];
        let meta_va = ring.meta_gpu[half];
        let k = items.len();
        if k < MIN_EXPANDED_INDIRECT_BATCH_DRAWS {
            // Fast path for solo/pair runs (`K <= 2`): avoids `dst_pre`, `cursor_bar`,
            // and `InterlockedCompareExchange` overhead completely (matches pre-c45 barrier
            // count on all `20k+` solo indirect draws!).
            let (Some(disp_sig), Some(draw_sig)) = (
                crate::indirect::expanded_mesh_dispatch_signature(),
                crate::indirect::corner_mesh_draw_signature(),
            ) else {
                return;
            };
            let mut applied = PrepassAppliedState::default();
            let mut last_pso = 0usize;
            let mut last_root = 0usize;
            let mut last_depth_bounds_set = false;
            let mut last_shading_rate_set = false;
            let mut last_vrs_raw = 0usize;
            for item in items {
                let max_groups = (u64::from(cap_blocks) / u64::from(item.blocks_per_group.max(1)))
                    .min(u64::from(u32::MAX)) as u32;
                if max_groups == 0 {
                    continue;
                }
                let Some((dst, dst_at)) = crate::indirect::expand_tier_b_mesh_args_with_barrier(
                    list,
                    (&item.src_buf, item.src_off),
                    item.count_buf.as_ref().map(|r| (r, item.count_off)),
                    item.stride,
                    item.verts,
                    max_groups,
                    crate::legacy::mesh_expand::vs_to_cs_reuse_barrier(),
                ) else {
                    continue;
                };
                // SAFETY: open list; `dst` ordered by fused buffer+global barrier above.
                unsafe {
                    list.list.SetComputeRootSignature(&item.cs_root);
                    list.list.SetPipelineState(&item.cs_pso);
                    list.list
                        .SetComputeRootUnorderedAccessView(item.cs_records_param, records_base_va);
                    list.list
                        .SetComputeRootUnorderedAccessView(item.cs_meta_param, meta_va);
                    apply_cs_root_args(list, &item.cs_root_args);
                    list.list.ExecuteIndirect(disp_sig, 1, &dst, dst_at, None, 0);
                }
                crate::legacy::mesh_expand::emit_cs_to_vs_barrier(&list.list7);
                let entry = &item.gfx_entry;
                let cur_vrs_raw = entry.vrs_bound.as_ref().map_or(0, |r| r.as_raw() as usize);
                let plan = plan_prepass_rebind_with_vrs(&mut applied, entry, cur_vrs_raw);
                // SAFETY: open list; `records_base_va` ordered by `cs_to_vs_global_barrier()`.
                unsafe {
                    if plan.reset_depth_bounds
                        && crate::host::host().is_some_and(|h| h.depth_bounds())
                    {
                        depth_bounds(list, 0.0, 1.0);
                    }
                    if plan.reset_shading_rate {
                        shading_rate(list, 0, None);
                    }
                    if plan.reset_vrs_image && crate::vrs::image_active() {
                        list.list7.RSSetShadingRateImage(None);
                    }
                    self.rebind_prepass_baseline_with_plan(list, entry, &plan);
                    list.list
                        .SetGraphicsRootShaderResourceView(item.vs_srv_param, records_base_va);
                    crate::query::before_draw(list);
                    list.list
                        .ExecuteIndirect(draw_sig, 1, &dst, dst_at + 16, None, 0);
                }
                last_depth_bounds_set = entry.depth_bounds.is_some();
                last_shading_rate_set = entry.shading_rate.is_some();
                last_vrs_raw = cur_vrs_raw;
                last_pso = entry.pso_raw;
                last_root = entry.root_raw;
                crate::legacy::mesh_expand::note_tier_b_draw(true, false, false);
                crate::legacy::mesh_expand::note_tier_b_indirect_solo();
            }
            if last_depth_bounds_set
                && self.depth_bounds.is_none()
                && crate::host::host().is_some_and(|h| h.depth_bounds())
            {
                depth_bounds(list, 0.0, 1.0);
            }
            if last_shading_rate_set && self.shading_rate.is_none() {
                shading_rate(list, 0, None);
            }
            if last_vrs_raw != 0 && self.vrs_bound.is_none() && crate::vrs::image_active() {
                // SAFETY: open list with Tier 2 VRS image support active.
                unsafe { list.list7.RSSetShadingRateImage(None) };
            }
            self.pass_has_drawn = true;
            self.host_pipeline = last_pso;
            self.host_roots[0] = last_root;
            self.host_roots[1] = 0;
            self.sent.begin(false);
            self.sent.begin(true);
            self.ff_host_set &= !(FF_TOPOLOGY
                | FF_VIEWPORTS
                | FF_SCISSORS
                | FF_BLEND
                | FF_STENCIL
                | FF_DEPTH_BOUNDS
                | FF_SHADING_RATE
                | FF_SHADING_RATE_IMG);
            self.ff_dirty |= FF_TOPOLOGY | FF_VIEWPORTS | FF_SCISSORS;
            if self.blend.is_some() {
                self.ff_dirty |= FF_BLEND;
            }
            if self.stencil.is_some() {
                self.ff_dirty |= FF_STENCIL;
            }
            if self.depth_bounds.is_some() {
                self.ff_dirty |= FF_DEPTH_BOUNDS;
            }
            if self.shading_rate.is_some() {
                self.ff_dirty |= FF_SHADING_RATE;
            }
            if self.vrs_bound.is_some() {
                self.ff_dirty |= FF_SHADING_RATE_IMG;
            }
            self.v2_bind.invalidate_topology();
            self.invalidate_last_draw();
            self.bump_draw_state();
            return;
        }
        let clamp_items: Vec<crate::indirect::ExpandedIndirectClampItem<'_>> = items
            .iter()
            .map(|it| crate::indirect::ExpandedIndirectClampItem {
                src: (&it.src_buf, it.src_off),
                count: it.count_buf.as_ref().map(|r| (r, it.count_off)),
                stride: it.stride,
                verts_per_group: it.verts,
                blocks_per_group: it.blocks_per_group,
            })
            .collect();
        let Some((dst, dst_at)) = crate::indirect::expand_tier_b_mesh_batch_args(
            list,
            &clamp_items,
            records_base_va,
            cap_blocks,
            crate::legacy::mesh_expand::vs_to_cs_reuse_barrier(),
        ) else {
            return;
        };
        // Phase 1: back-to-back compute expansion `ExecuteIndirect([ROOT_UAV, DISPATCH])`.
        let mut last_cs_root = 0usize;
        let mut last_cs_pso = 0usize;
        let mut last_meta_param = u32::MAX;
        for (idx, item) in items.iter().enumerate() {
            let Some(disp_sig_raw) = crate::indirect::expanded_mesh_batch_signature_raw(
                &item.cs_root,
                item.cs_records_param,
                true,
            ) else {
                continue;
            };
            // SAFETY: open list; `item.cs_root`/`item.cs_pso`/`dst` live; `disp_sig_raw` immortal.
            unsafe {
                let cs_root_raw = item.cs_root.as_raw() as usize;
                if cs_root_raw != last_cs_root {
                    list.list.SetComputeRootSignature(&item.cs_root);
                    last_cs_root = cs_root_raw;
                    last_meta_param = u32::MAX;
                }
                let cs_pso_raw = item.cs_pso.as_raw() as usize;
                if cs_pso_raw != last_cs_pso {
                    list.list.SetPipelineState(&item.cs_pso);
                    last_cs_pso = cs_pso_raw;
                }
                if item.cs_meta_param != last_meta_param {
                    list.list
                        .SetComputeRootUnorderedAccessView(item.cs_meta_param, meta_va);
                    last_meta_param = item.cs_meta_param;
                }
                apply_cs_root_args(list, &item.cs_root_args);
                if let Some(sig) = ID3D12CommandSignature::from_raw_borrowed(&disp_sig_raw) {
                    list.list
                        .ExecuteIndirect(sig, 1, &dst, dst_at + (idx as u64) * 64, None, 0);
                }
            }
            crate::legacy::mesh_expand::note_tier_b_draw(true, idx > 0, false);
        }

        // Single shared CS->VS barrier for the entire batch of `K` indirect draws!
        crate::legacy::mesh_expand::emit_cs_to_vs_barrier(&list.list7);
        crate::legacy::mesh_expand::note_tier_b_indirect_batch(
            k as u64,
            (k as u64).saturating_sub(1),
        );

        // Phase 2: back-to-back pull-VS `ExecuteIndirect([ROOT_SRV, DRAW])`.
        let mut applied = PrepassAppliedState::default();
        let mut last_pso = 0usize;
        let mut last_root = 0usize;
        let mut last_depth_bounds_set = false;
        let mut last_shading_rate_set = false;
        let mut last_vrs_raw = 0usize;
        for (idx, item) in items.iter().enumerate() {
            let Some(draw_sig_raw) = crate::indirect::expanded_mesh_batch_signature_raw(
                &item.gfx_root,
                item.vs_srv_param,
                false,
            ) else {
                continue;
            };
            let entry = &item.gfx_entry;
            let cur_vrs_raw = entry.vrs_bound.as_ref().map_or(0, |r| r.as_raw() as usize);
            let plan = plan_prepass_rebind_with_vrs(&mut applied, entry, cur_vrs_raw);
            // SAFETY: open list; `dst` ordered by `cs_to_vs_global_barrier()`; `draw_sig_raw` immortal.
            unsafe {
                if plan.reset_depth_bounds
                    && crate::host::host().is_some_and(|h| h.depth_bounds())
                {
                    depth_bounds(list, 0.0, 1.0);
                }
                if plan.reset_shading_rate {
                    shading_rate(list, 0, None);
                }
                if plan.reset_vrs_image && crate::vrs::image_active() {
                    list.list7.RSSetShadingRateImage(None);
                }
                self.rebind_prepass_baseline_with_plan(list, entry, &plan);
                crate::query::before_draw(list);
                if let Some(sig) = ID3D12CommandSignature::from_raw_borrowed(&draw_sig_raw) {
                    list.list
                        .ExecuteIndirect(sig, 1, &dst, dst_at + (idx as u64) * 64 + 32, None, 0);
                }
            }
            last_depth_bounds_set = entry.depth_bounds.is_some();
            last_shading_rate_set = entry.shading_rate.is_some();
            last_vrs_raw = cur_vrs_raw;
            last_pso = entry.pso_raw;
            last_root = entry.root_raw;
        }
        if last_depth_bounds_set
            && self.depth_bounds.is_none()
            && crate::host::host().is_some_and(|h| h.depth_bounds())
        {
            depth_bounds(list, 0.0, 1.0);
        }
        if last_shading_rate_set && self.shading_rate.is_none() {
            shading_rate(list, 0, None);
        }
        if last_vrs_raw != 0 && self.vrs_bound.is_none() && crate::vrs::image_active() {
            // SAFETY: open list with Tier 2 VRS image support active.
            unsafe { list.list7.RSSetShadingRateImage(None) };
        }
        self.pass_has_drawn = true;
        self.host_pipeline = last_pso;
        self.host_roots[0] = last_root;
        self.host_roots[1] = 0;
        self.sent.begin(false);
        self.sent.begin(true);
        self.ff_host_set &= !(FF_TOPOLOGY
            | FF_VIEWPORTS
            | FF_SCISSORS
            | FF_BLEND
            | FF_STENCIL
            | FF_DEPTH_BOUNDS
            | FF_SHADING_RATE
            | FF_SHADING_RATE_IMG);
        self.ff_dirty |= FF_TOPOLOGY | FF_VIEWPORTS | FF_SCISSORS;
        if self.blend.is_some() {
            self.ff_dirty |= FF_BLEND;
        }
        if self.stencil.is_some() {
            self.ff_dirty |= FF_STENCIL;
        }
        if self.depth_bounds.is_some() {
            self.ff_dirty |= FF_DEPTH_BOUNDS;
        }
        if self.shading_rate.is_some() {
            self.ff_dirty |= FF_SHADING_RATE;
        }
        if self.vrs_bound.is_some() {
            self.ff_dirty |= FF_SHADING_RATE_IMG;
        }
        self.v2_bind.invalidate_topology();
        self.invalidate_last_draw();
        self.bump_draw_state();
    }
}

pub(super) struct PrepassDrawEntry {
    pub(super) pso_raw: usize,
    pub(super) root_raw: usize,
    pub(super) mdei_sig_raw: usize,
    pub(super) dst_buf_raw: usize,
    pub(super) dst_off: u64,
    pub(super) n: u32,
    #[allow(dead_code)]
    pub(super) kind: u32,
    pub(super) corner_vpg: u32,
    pub(super) host_topology: u32,
    pub(super) blend: Option<[f32; 4]>,
    pub(super) stencil: Option<u32>,
    pub(super) depth_bounds: Option<[f32; 2]>,
    pub(super) shading_rate: Option<(u32, Option<[u32; 2]>)>,
    pub(super) vrs_bound: Option<ID3D12Resource>,
    pub(super) viewports: [D3D12_VIEWPORT; PREPASS_MAX_VIEWPORTS],
    pub(super) viewport_len: u8,
    pub(super) scissors: [RECT; PREPASS_MAX_SCISSORS],
    pub(super) scissor_len: u8,
    pub(super) vbvs: [D3D12_VERTEX_BUFFER_VIEW; MDEI_VBV_SLOTS_TRACKED],
    pub(super) vbv_mask: u32,
    pub(super) ibv: Option<D3D12_INDEX_BUFFER_VIEW>,
    pub(super) root_args: Vec<PrepassGfxRootArg>,
    pub(super) modifies_vb: bool,
    pub(super) modifies_ib: bool,
    pub(super) modifies_root_mask: u64,
}

#[derive(Clone, Copy)]
pub(super) struct PrepassAppliedState<'a> {
    pub(super) initialized: bool,
    pub(super) root_raw: usize,
    pub(super) pso_raw: usize,
    pub(super) host_topology: u32,
    pub(super) viewports: Option<&'a [D3D12_VIEWPORT]>,
    pub(super) scissors: Option<&'a [RECT]>,
    pub(super) blend_bits: Option<[u32; 4]>,
    pub(super) stencil: Option<u32>,
    pub(super) depth_bounds_bits: Option<[u32; 2]>,
    pub(super) shading_rate: Option<(u32, Option<[u32; 2]>)>,
    pub(super) vrs_raw: usize,
    pub(super) vbvs: [Option<(u64, u32, u32)>; MDEI_VBV_SLOTS_TRACKED],
    pub(super) ibv: Option<(u64, u32, u32)>,
    pub(super) root_args: [Option<&'a PrepassGfxRootArg>; SENT_INLINE],
}

impl Default for PrepassAppliedState<'_> {
    fn default() -> Self {
        Self {
            initialized: false,
            root_raw: 0,
            pso_raw: 0,
            host_topology: 0,
            viewports: None,
            scissors: None,
            blend_bits: None,
            stencil: None,
            depth_bounds_bits: None,
            shading_rate: None,
            vrs_raw: 0,
            vbvs: [None; MDEI_VBV_SLOTS_TRACKED],
            ibv: None,
            root_args: [None; SENT_INLINE],
        }
    }
}

impl PrepassAppliedState<'_> {
    /// Invalidates any IA or graphics root slots that `ExecuteIndirect` can overwrite.
    #[inline]
    pub(super) fn invalidate_after_execute_indirect(&mut self, entry: &PrepassDrawEntry) {
        if entry.modifies_vb {
            self.vbvs = [None; MDEI_VBV_SLOTS_TRACKED];
        }
        if entry.modifies_ib {
            self.ibv = None;
        }
        let mut mask = entry.modifies_root_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if slot < SENT_INLINE {
                self.root_args[slot] = None;
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct PrepassRebindPlan {
    pub(super) bind_root: bool,
    pub(super) bind_pso: bool,
    pub(super) bind_topology: bool,
    pub(super) bind_viewports: bool,
    pub(super) bind_scissors: bool,
    pub(super) bind_blend: bool,
    pub(super) bind_stencil: bool,
    pub(super) reset_depth_bounds: bool,
    pub(super) bind_depth_bounds: bool,
    pub(super) reset_shading_rate: bool,
    pub(super) bind_shading_rate: bool,
    pub(super) reset_vrs_image: bool,
    pub(super) bind_vrs_image: bool,
    pub(super) root_arg_mask: u64,
    pub(super) vbv_bind_mask: u32,
    pub(super) bind_ibv: bool,
    pub(super) state_skips: u64,
    pub(super) root_arg_skips: u64,
}

#[inline]
pub(super) fn prepass_viewport_bits(vp: &D3D12_VIEWPORT) -> [u32; 6] {
    [
        vp.TopLeftX.to_bits(),
        vp.TopLeftY.to_bits(),
        vp.Width.to_bits(),
        vp.Height.to_bits(),
        vp.MinDepth.to_bits(),
        vp.MaxDepth.to_bits(),
    ]
}

#[inline]
pub(super) fn prepass_viewports_eq_bits(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| prepass_viewport_bits(x) == prepass_viewport_bits(y))
}

#[inline]
pub(super) fn prepass_scissors_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

#[inline]
pub(super) fn prepass_blend_bits(b: [f32; 4]) -> [u32; 4] {
    [b[0].to_bits(), b[1].to_bits(), b[2].to_bits(), b[3].to_bits()]
}

#[inline]
pub(super) fn prepass_depth_bounds_bits(db: [f32; 2]) -> [u32; 2] {
    [db[0].to_bits(), db[1].to_bits()]
}

#[inline]
pub(super) fn prepass_root_arg_has_payload(arg: &PrepassGfxRootArg) -> bool {
    if arg.kind == Arg::Constants as u8 {
        match &arg.spill_words {
            Some(s) => !s.is_empty(),
            None => arg.const_len > 0,
        }
    } else {
        true
    }
}

#[inline]
pub(super) fn prepass_root_arg_eq(a: &PrepassGfxRootArg, b: &PrepassGfxRootArg) -> bool {
    if a.param != b.param || a.kind != b.kind {
        return false;
    }
    if a.kind == Arg::Constants as u8 {
        match (&a.spill_words, &b.spill_words) {
            (Some(sa), Some(sb)) => sa.as_ref() == sb.as_ref(),
            (None, None) => {
                a.const_len == b.const_len
                    && a.const_words[..usize::from(a.const_len)]
                        == b.const_words[..usize::from(b.const_len)]
            }
            _ => false,
        }
    } else {
        a.val == b.val
    }
}

#[inline]
pub(super) fn plan_prepass_rebind<'a>(
    applied: &mut PrepassAppliedState<'a>,
    entry: &'a PrepassDrawEntry,
) -> PrepassRebindPlan {
    let cur_vrs_raw = entry.vrs_bound.as_ref().map_or(0, |r| r.as_raw() as usize);
    plan_prepass_rebind_with_vrs(applied, entry, cur_vrs_raw)
}

pub(super) fn plan_prepass_rebind_with_vrs<'a>(
    applied: &mut PrepassAppliedState<'a>,
    entry: &'a PrepassDrawEntry,
    cur_vrs_raw: usize,
) -> PrepassRebindPlan {
    let first = !applied.initialized;
    let mut state_skips = 0u64;
    let mut root_arg_skips = 0u64;

    let root_changed = first || entry.root_raw != applied.root_raw;
    let bind_root = if root_changed {
        applied.root_raw = entry.root_raw;
        // D3D12 invariant: `SetGraphicsRootSignature` invalidates every graphics root slot.
        applied.root_args = [None; SENT_INLINE];
        true
    } else {
        state_skips += 1;
        false
    };

    let bind_pso = if first || entry.pso_raw != applied.pso_raw {
        applied.pso_raw = entry.pso_raw;
        true
    } else {
        state_skips += 1;
        false
    };

    let uses_ia = matches!(entry.kind, 0 | 1);
    let bind_topology = if !uses_ia {
        false
    } else if first || entry.host_topology != applied.host_topology {
        applied.host_topology = entry.host_topology;
        true
    } else {
        state_skips += 1;
        false
    };

    let bind_viewports = if entry.viewport_len > 0 {
        let vp = &entry.viewports[..usize::from(entry.viewport_len)];
        if !first && applied.viewports.is_some_and(|prev| prepass_viewports_eq_bits(prev, vp)) {
            state_skips += 1;
            false
        } else {
            applied.viewports = Some(vp);
            true
        }
    } else {
        false
    };

    let bind_scissors = if entry.scissor_len > 0 {
        let sc = &entry.scissors[..usize::from(entry.scissor_len)];
        if !first && applied.scissors.is_some_and(|prev| prepass_scissors_eq(prev, sc)) {
            state_skips += 1;
            false
        } else {
            applied.scissors = Some(sc);
            true
        }
    } else {
        false
    };

    let bind_blend = if let Some(b) = entry.blend {
        let bits = prepass_blend_bits(b);
        if !first && applied.blend_bits == Some(bits) {
            state_skips += 1;
            false
        } else {
            applied.blend_bits = Some(bits);
            true
        }
    } else {
        false
    };

    let bind_stencil = if let Some(s) = entry.stencil {
        if !first && applied.stencil == Some(s) {
            state_skips += 1;
            false
        } else {
            applied.stencil = Some(s);
            true
        }
    } else {
        false
    };

    let (reset_depth_bounds, bind_depth_bounds) = match entry.depth_bounds {
        Some(db) => {
            let bits = prepass_depth_bounds_bits(db);
            if !first && applied.depth_bounds_bits == Some(bits) {
                state_skips += 1;
                (false, false)
            } else {
                applied.depth_bounds_bits = Some(bits);
                (false, true)
            }
        }
        None => {
            let reset = !first && applied.depth_bounds_bits.is_some();
            applied.depth_bounds_bits = None;
            (reset, false)
        }
    };

    let (reset_shading_rate, bind_shading_rate) = match entry.shading_rate {
        Some(sr) => {
            if !first && applied.shading_rate == Some(sr) {
                state_skips += 1;
                (false, false)
            } else {
                applied.shading_rate = Some(sr);
                (false, true)
            }
        }
        None => {
            let reset = !first && applied.shading_rate.is_some();
            applied.shading_rate = None;
            (reset, false)
        }
    };

    let (reset_vrs_image, bind_vrs_image) = if cur_vrs_raw != 0 {
        if !first && applied.vrs_raw == cur_vrs_raw {
            state_skips += 1;
            (false, false)
        } else {
            applied.vrs_raw = cur_vrs_raw;
            (false, true)
        }
    } else {
        let reset = !first && applied.vrs_raw != 0;
        applied.vrs_raw = 0;
        (reset, false)
    };

    let mut root_arg_mask = 0u64;
    for arg in &entry.root_args {
        if !prepass_root_arg_has_payload(arg) {
            continue;
        }
        let p = usize::from(arg.param);
        if p >= SENT_INLINE {
            continue;
        }
        if !root_changed && applied.root_args[p].is_some_and(|prev| prepass_root_arg_eq(prev, arg))
        {
            root_arg_skips += 1;
        } else {
            root_arg_mask |= 1u64 << p;
            applied.root_args[p] = Some(arg);
        }
    }

    let mut vbv_bind_mask = 0u32;
    if uses_ia {
        let mut mask = entry.vbv_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if slot < MDEI_VBV_SLOTS_TRACKED && entry.vbvs[slot].BufferLocation != 0 {
                let v = entry.vbvs[slot];
                let key = (v.BufferLocation, v.SizeInBytes, v.StrideInBytes);
                if !first && applied.vbvs[slot] == Some(key) {
                    state_skips += 1;
                } else {
                    vbv_bind_mask |= 1u32 << slot;
                    applied.vbvs[slot] = Some(key);
                }
            }
        }
    }

    let bind_ibv = if entry.kind == 1
        && let Some(ibv) = entry.ibv
        && ibv.BufferLocation != 0
    {
        let key = (ibv.BufferLocation, ibv.SizeInBytes, ibv.Format.0 as u32);
        if !first && applied.ibv == Some(key) {
            state_skips += 1;
            false
        } else {
            applied.ibv = Some(key);
            true
        }
    } else {
        false
    };

    applied.initialized = true;
    PrepassRebindPlan {
        bind_root,
        bind_pso,
        bind_topology,
        bind_viewports,
        bind_scissors,
        bind_blend,
        bind_stencil,
        reset_depth_bounds,
        bind_depth_bounds,
        reset_shading_rate,
        bind_shading_rate,
        reset_vrs_image,
        bind_vrs_image,
        root_arg_mask,
        vbv_bind_mask,
        bind_ibv,
        state_skips,
        root_arg_skips,
    }
}

#[inline]
pub(super) fn prepass_guard_allows_immediate_stage(
    has_staged_prepass: bool,
    will_defer_prepass: bool,
    reset_per_run: bool,
    batch_non_empty: bool,
    batch_epoch: u64,
    boundary_epoch: u64,
) -> bool {
    if !has_staged_prepass {
        return true;
    }
    will_defer_prepass && !reset_per_run && (!batch_non_empty || batch_epoch == boundary_epoch)
}

#[derive(Default)]
pub(super) struct PrepassMdeiQueue {
    pub(super) list_id: u64,
    pub(super) heaps: HeapPair,
    pub(super) entries: Vec<PrepassDrawEntry>,
}

impl PrepassMdeiQueue {
    pub(super) fn clear(&mut self) {
        self.list_id = 0;
        self.heaps = HeapPair([0; 2]);
        for mut entry in self.entries.drain(..) {
            recycle_root_args_vec(std::mem::take(&mut entry.root_args));
        }
    }
}

/// A/B mode for `LARP_MDEI_PASS_HOIST` (`V6-E2`).
///
/// - `Off` (`0`/`off`/`false`/`no` or `!LARP_MDEI`): disabled.
/// - `Legacy` (`legacy`): latches `pass_has_drawn = true` on Draw #0 and emits
///   at most one single-run gather before Draw #0.
/// - `MultiRun` (`multirun`/`multi`): deprecated A/B bisection mode (keeps
///   `pass_has_drawn = false` across non-UAV draws; causes mid-pass WFI switches).
/// - `PrePass` (`prepass`/`pre`/`1`/default): coalesces multiple PSOs' indirect
///   gather runs into ONE single `gather_cs` batch emitted strictly BEFORE Draw #0,
///   then unconditionally latches `pass_has_drawn = true` so ZERO mid-pass
///   `Gfx -> Compute -> Gfx` switches are ever emitted after Draw #0.
///   Verified default winner on `Tour-Explosion` (`1440p`: `+2.4 1% Low`,
///   `+5.1 0.1% Low`, `-2.8 ms p99`, `-111` hitches, `-52% >=50ms`; `infgpu`:
///   `61.4 FPS`, `13` hitches) with `visual-guard` `0 FAIL` / `0` dropped draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PassHoistMode {
    Off = 1,
    Legacy = 2,
    MultiRun = 3,
    PrePass = 4,
}

#[inline]
pub(super) fn parse_pass_hoist_mode(indirect_enabled: bool, raw: Option<&str>) -> PassHoistMode {
    if !indirect_enabled {
        return PassHoistMode::Off;
    }
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no") => PassHoistMode::Off,
        Some("legacy") => PassHoistMode::Legacy,
        Some("multirun" | "multi") => PassHoistMode::MultiRun,
        _ => PassHoistMode::PrePass,
    }
}

#[inline(always)]
pub(super) fn mdei_pass_hoist_mode() -> PassHoistMode {
    use std::sync::atomic::AtomicU8;
    if !crate::indirect::mdei_pass_hoist_enabled() {
        return PassHoistMode::Off;
    }
    static MODE: AtomicU8 = AtomicU8::new(0);
    let m = MODE.load(Ordering::Relaxed);
    if m != 0 {
        return match m {
            2 => PassHoistMode::Legacy,
            3 => PassHoistMode::MultiRun,
            4 => PassHoistMode::PrePass,
            _ => PassHoistMode::Off,
        };
    }
    #[cold]
    #[inline(never)]
    fn init() -> PassHoistMode {
        let raw = std::env::var("LARP_MDEI_PASS_HOIST").ok();
        let mode = parse_pass_hoist_mode(true, raw.as_deref());
        MODE.store(mode as u8, Ordering::Relaxed);
        tracing::info!(?mode, "draw: MDEI pass hoist mode (LARP_MDEI_PASS_HOIST, NS3-3.2)");
        mode
    }
    init()
}

/// Selects `(use_pass_hoist, use_inline_gather)` for an MDEI run so whole-pass
/// `LARP_MDEI_PASS_HOIST=prepass` hoisting cleanly takes priority for non-UAV
/// draws before Draw #0, while `6b8a69e6` `LARP_CORNER_MDEI_UAV_INLINE` keeps
/// UAV/store `CornerVs` draws strictly on non-reordered `inline_gather` (`NS3-3.2`).
#[inline(always)]
pub(super) const fn select_mdei_gather_mode(
    corner_vpg: u32,
    hazard_after_prep: bool,
    allow_pass_hoist: bool,
    allow_inline: bool,
    writes_uav: bool,
    window_visibility_barrier: bool,
) -> (bool, bool) {
    if corner_vpg != 0 {
        if allow_pass_hoist && !writes_uav && !window_visibility_barrier {
            (true, false)
        } else {
            (false, true)
        }
    } else if hazard_after_prep {
        if allow_pass_hoist && !writes_uav && !window_visibility_barrier {
            (true, false)
        } else if allow_inline {
            (false, true)
        } else {
            (false, true)
        }
    } else {
        (false, false)
    }
}

#[inline(always)]
pub(super) const fn pass_hoist_should_latch_drawn(mode: PassHoistMode, writes_uav_or_stores: bool) -> bool {
    match mode {
        PassHoistMode::Off => true,
        PassHoistMode::Legacy => true,
        PassHoistMode::PrePass => true,
        PassHoistMode::MultiRun => writes_uav_or_stores,
    }
}

#[inline(always)]
pub(super) const fn pass_hoist_epoch_allows(
    pass_boundary_epoch: u64,
    cur_indirect_epoch: u64,
    pass_has_drawn: bool,
) -> bool {
    !pass_has_drawn && (pass_boundary_epoch == u64::MAX || cur_indirect_epoch == pass_boundary_epoch)
}

#[inline(always)]
pub(super) const fn corner_prepass_allowed(
    corner_prepass_on: bool,
    pass_hoist_mode: PassHoistMode,
    pass_boundary_epoch: u64,
    cur_ind_epoch: u64,
    pass_has_drawn: bool,
    writes_uav: bool,
    window_visibility_barrier: bool,
) -> bool {
    corner_prepass_on
        && matches!(pass_hoist_mode, PassHoistMode::PrePass)
        && pass_hoist_epoch_allows(pass_boundary_epoch, cur_ind_epoch, pass_has_drawn)
        && !writes_uav
        && !window_visibility_barrier
}

#[inline(always)]
pub(super) const fn corner_prepass_allowed_with_midpass(
    corner_prepass_on: bool,
    corner_midpass_on: bool,
    pass_hoist_mode: PassHoistMode,
    pass_boundary_epoch: u64,
    cur_ind_epoch: u64,
    pass_has_drawn: bool,
    writes_uav: bool,
    window_visibility_barrier: bool,
) -> bool {
    corner_prepass_allowed(
        corner_prepass_on,
        pass_hoist_mode,
        pass_boundary_epoch,
        cur_ind_epoch,
        pass_has_drawn && !corner_midpass_on,
        writes_uav,
        window_visibility_barrier,
    )
}

#[inline(always)]
pub(super) const fn mdei_fsr_and_mesh_allowed(
    is_compute: bool,
    corner_mdei: bool,
    is_native_mesh: bool,
    fsr_reactive: bool,
    is_amd: bool,
    amd_mesh_mdei: bool,
) -> bool {
    if is_compute || corner_mdei {
        return true;
    }
    if is_native_mesh {
        return !is_amd || amd_mesh_mdei;
    }
    !fsr_reactive
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) const fn mdei_defer_prepass_ok(
    corner_vpg: u32,
    corner_prepass_on: bool,
    pass_hoist: bool,
    mode: PassHoistMode,
    compute: bool,
    kind: u32,
    writes_uav: bool,
    pass_has_drawn: bool,
    window_visibility_barrier: bool,
    n: usize,
    min_run: usize,
    gather_ready: bool,
    can_defer_entry: bool,
) -> bool {
    pass_hoist
        && matches!(mode, PassHoistMode::PrePass)
        && !compute
        && matches!(kind, 0 | 1)
        && !writes_uav
        && !pass_has_drawn
        && !window_visibility_barrier
        && (corner_vpg == 0 || corner_prepass_on)
        && n >= min_run
        && gather_ready
        && can_defer_entry
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) const fn mdei_defer_prepass_ok_with_midpass(
    corner_vpg: u32,
    corner_prepass_on: bool,
    corner_midpass_on: bool,
    pass_hoist: bool,
    mode: PassHoistMode,
    compute: bool,
    kind: u32,
    writes_uav: bool,
    pass_has_drawn: bool,
    window_visibility_barrier: bool,
    n: usize,
    min_run: usize,
    gather_ready: bool,
    can_defer_entry: bool,
) -> bool {
    let relax_drawn = corner_vpg != 0 && corner_midpass_on;
    mdei_defer_prepass_ok(
        corner_vpg,
        corner_prepass_on,
        pass_hoist,
        mode,
        compute,
        kind,
        writes_uav,
        pass_has_drawn && !relax_drawn,
        window_visibility_barrier,
        n,
        min_run,
        gather_ready,
        can_defer_entry,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) const fn corner_mdei_eligible_with_uav_inline(
    corner_mdei_on: bool,
    corner_opt_on: bool,
    mdei_on: bool,
    max: u32,
    has_count: bool,
    stride: u32,
    offset: u64,
    args_left_bytes: u64,
    vertices_per_group: u32,
    any_uav_writes: bool,
    any_stores: bool,
    has_quad_mask: bool,
    has_upload_blocks: bool,
    diag_capture: bool,
    fsr_reactive: bool,
    allow_uav_inline: bool,
) -> bool {
    corner_mdei_on
        && corner_opt_on
        && mdei_on
        && max == 1
        && !has_count
        && stride >= 12
        && stride.is_multiple_of(4)
        && offset.is_multiple_of(4)
        && args_left_bytes >= 12
        && offset.saturating_add(stride as u64) <= u32::MAX as u64
        && vertices_per_group != 0
        && (allow_uav_inline || (!any_uav_writes && !any_stores))
        && !has_quad_mask
        && !has_upload_blocks
        && !diag_capture
        && !fsr_reactive
}

/// Eligibility predicate for batched `CornerVs` arg-expand MDEI (`LARP_CORNER_MDEI`),
/// matching all existing MDEI safety guards plus `stride >= 12` (4B-aligned),
/// `verts_per_group != 0`, and `!any_uav_writes && !any_stores`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) const fn corner_mdei_eligible(
    corner_mdei_on: bool,
    corner_opt_on: bool,
    mdei_on: bool,
    max: u32,
    has_count: bool,
    stride: u32,
    offset: u64,
    args_left_bytes: u64,
    vertices_per_group: u32,
    any_uav_writes: bool,
    any_stores: bool,
    has_quad_mask: bool,
    has_upload_blocks: bool,
    diag_capture: bool,
    fsr_reactive: bool,
) -> bool {
    corner_mdei_eligible_with_uav_inline(
        corner_mdei_on,
        corner_opt_on,
        mdei_on,
        max,
        has_count,
        stride,
        offset,
        args_left_bytes,
        vertices_per_group,
        any_uav_writes,
        any_stores,
        has_quad_mask,
        has_upload_blocks,
        diag_capture,
        fsr_reactive,
        false,
    )
}

/// State compatibility predicate for appending an indirect draw onto the active MDEI run.
/// Separates `CornerVs` runs from non-corner `DRAW` runs, breaks on `vertices_per_group`,
/// `indirect_epoch`, PSO/root/list/part/kind/stride changes, and bounds distinct `CornerVs`
/// source buffers to `MDEI_MAX_INLINE_SRCS`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) const fn corner_mdei_can_append_state(
    run_list_id: u64,
    cur_list_id: u64,
    run_part: u64,
    cur_part: u64,
    run_indirect_epoch: u64,
    cur_indirect_epoch: u64,
    run_kind: u32,
    cur_kind: u32,
    run_stride: u32,
    cur_stride: u32,
    run_pso_raw: usize,
    cur_pso_raw: usize,
    run_root_raw: usize,
    cur_root_raw: usize,
    run_corner_vpg: u32,
    cur_corner_vpg: u32,
    distinct_srcs: usize,
    src_already_interned: bool,
) -> bool {
    run_list_id == cur_list_id
        && run_part == cur_part
        && run_indirect_epoch == cur_indirect_epoch
        && run_kind == cur_kind
        && run_stride == cur_stride
        && run_pso_raw == cur_pso_raw
        && run_root_raw == cur_root_raw
        && run_corner_vpg == cur_corner_vpg
        && (cur_corner_vpg == 0
            || distinct_srcs < crate::indirect::MDEI_MAX_INLINE_SRCS
            || src_already_interned)
}

/// Stages an indirect MDEI run's contiguous per-source slices into a render-pass
/// [`crate::indirect::PassGatherBatch`] for `V5-D3` / `V6-E2` hoisted execution.
/// Accumulates into `batch` whenever `batch` already holds runs for
/// `pass_boundary_epoch` (never wiping earlier runs unless `reset_per_run` or the
/// epoch changed).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_mdei_run_into_pass_batch(
    batch: &mut crate::indirect::PassGatherBatch,
    pass_boundary_epoch: u64,
    dst_buf_raw: usize,
    dst_off: u64,
    stride_dw: u32,
    prefix_dw: u32,
    args_dw: u32,
    buf_raws: &[usize],
    entries: &[(u16, u64)],
    prefix_words: &[u32],
    offsets_scratch: &mut Vec<u64>,
) -> bool {
    stage_mdei_run_into_pass_batch_with_epoch(
        batch,
        pass_boundary_epoch,
        pass_boundary_epoch,
        dst_buf_raw,
        dst_off,
        stride_dw,
        prefix_dw,
        args_dw,
        buf_raws,
        entries,
        prefix_words,
        offsets_scratch,
        false,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn stage_mdei_run_into_pass_batch_with_epoch(
    batch: &mut crate::indirect::PassGatherBatch,
    pass_boundary_epoch: u64,
    src_write_epoch: u64,
    dst_buf_raw: usize,
    dst_off: u64,
    stride_dw: u32,
    prefix_dw: u32,
    args_dw: u32,
    buf_raws: &[usize],
    entries: &[(u16, u64)],
    prefix_words: &[u32],
    offsets_scratch: &mut Vec<u64>,
    reset_per_run: bool,
) -> bool {
    stage_mdei_run_into_pass_batch_with_corner(
        batch,
        pass_boundary_epoch,
        src_write_epoch,
        dst_buf_raw,
        dst_off,
        stride_dw,
        prefix_dw,
        args_dw,
        buf_raws,
        entries,
        prefix_words,
        offsets_scratch,
        reset_per_run,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_mdei_run_into_pass_batch_with_corner(
    batch: &mut crate::indirect::PassGatherBatch,
    pass_boundary_epoch: u64,
    src_write_epoch: u64,
    dst_buf_raw: usize,
    dst_off: u64,
    stride_dw: u32,
    prefix_dw: u32,
    args_dw: u32,
    buf_raws: &[usize],
    entries: &[(u16, u64)],
    prefix_words: &[u32],
    offsets_scratch: &mut Vec<u64>,
    reset_per_run: bool,
    corner_vpg: u32,
) -> bool {
    if entries.is_empty() {
        return false;
    }
    let prefix_stride = prefix_dw as usize;
    if prefix_words.len() != entries.len().saturating_mul(prefix_stride) {
        return false;
    }
    if src_write_epoch > pass_boundary_epoch {
        return false;
    }
    let stride_bytes = u64::from(stride_dw).saturating_mul(4);
    if reset_per_run || batch.is_empty() || batch.pass_boundary_epoch() != pass_boundary_epoch {
        batch.begin_pass(pass_boundary_epoch);
    }
    let cp = batch.checkpoint();
    let mut run_start = 0usize;
    while run_start < entries.len() {
        let src_idx = entries[run_start].0;
        let mut run_end = run_start + 1;
        while run_end < entries.len() && entries[run_end].0 == src_idx {
            run_end += 1;
        }
        let Some(&src_buf_raw) = buf_raws.get(usize::from(src_idx)) else {
            batch.rollback(cp);
            return false;
        };
        let Some(sub_dst_off) = dst_off.checked_add((run_start as u64).saturating_mul(stride_bytes)) else {
            batch.rollback(cp);
            return false;
        };
        offsets_scratch.clear();
        offsets_scratch.extend(entries[run_start..run_end].iter().map(|&(_, at)| at));
        let sub_prefixes = &prefix_words[run_start * prefix_stride..run_end * prefix_stride];
        let desc = crate::indirect::PassGatherRunDesc {
            src_buf_raw,
            dst_buf_raw,
            dst_off: sub_dst_off,
            stride_dw,
            prefix_dw,
            args_len: args_dw,
            src_write_epoch,
            src_offsets: offsets_scratch,
            prefix_words: sub_prefixes,
            corner_vpg,
        };
        if batch.push_run(desc).is_err() {
            batch.rollback(cp);
            return false;
        }
        run_start = run_end;
    }
    !batch.is_empty()
}

#[cfg(test)]
mod corner_midpass_tests {
    use super::*;

    #[test]
    fn corner_prepass_allowed_relaxes_drawn_only_when_midpass_on() {
        assert!(!corner_prepass_allowed_with_midpass(
            true, false, PassHoistMode::PrePass, 10, 10, true, false, false
        ));
        assert!(corner_prepass_allowed_with_midpass(
            true, true, PassHoistMode::PrePass, 10, 10, true, false, false
        ));
        // Epoch mismatch, UAV write, visibility barrier, kill-switch, and non-PrePass stay blocked.
        assert!(!corner_prepass_allowed_with_midpass(
            true, true, PassHoistMode::PrePass, 10, 11, true, false, false
        ));
        assert!(!corner_prepass_allowed_with_midpass(
            true, true, PassHoistMode::PrePass, 10, 10, true, true, false
        ));
        assert!(!corner_prepass_allowed_with_midpass(
            true, true, PassHoistMode::PrePass, 10, 10, true, false, true
        ));
        assert!(!corner_prepass_allowed_with_midpass(
            false, true, PassHoistMode::PrePass, 10, 10, true, false, false
        ));
        assert!(!corner_prepass_allowed_with_midpass(
            true, true, PassHoistMode::Legacy, 10, 10, true, false, false
        ));
    }

    #[test]
    fn mdei_defer_prepass_ok_never_relaxes_non_corner_midpass() {
        assert!(mdei_defer_prepass_ok_with_midpass(
            384, true, true, true, PassHoistMode::PrePass, false, 0, false, true, false, 1, 1, true, true
        ));
        assert!(!mdei_defer_prepass_ok_with_midpass(
            384, true, false, true, PassHoistMode::PrePass, false, 0, false, true, false, 1, 1, true, true
        ));
        assert!(!mdei_defer_prepass_ok_with_midpass(
            0, true, true, true, PassHoistMode::PrePass, false, 0, false, true, false, 4, 2, true, true
        ));
        assert!(!mdei_defer_prepass_ok_with_midpass(
            384, true, true, true, PassHoistMode::PrePass, false, 0, true, true, false, 1, 1, true, true
        ));
    }

    #[test]
    fn classify_append_fallback_keeps_only_run_strictly_between_corner_runs() {
        assert_eq!(
            classify_append_fallback_flush_with_midpass(
                false, false, PassHoistMode::PrePass, true, true, true, false, true, false, true, 384, 256
            ),
            PreMdeiFlush::OnlyRun
        );
        // Non-CornerVs next draw MUST flush chunk first to preserve exact draw order.
        assert_eq!(
            classify_append_fallback_flush_with_midpass(
                false, false, PassHoistMode::PrePass, true, true, true, false, true, false, true, 384, 0
            ),
            PreMdeiFlush::All
        );
        // Active non-CornerVs run MUST flush when followed by CornerVs mid-pass.
        assert_eq!(
            classify_append_fallback_flush_with_midpass(
                false, false, PassHoistMode::PrePass, true, true, true, false, true, false, true, 0, 384
            ),
            PreMdeiFlush::All
        );
        // Kill-switch restores PreMdeiFlush::All mid-pass.
        assert_eq!(
            classify_append_fallback_flush_with_midpass(
                false, false, PassHoistMode::PrePass, true, true, true, false, true, false, false, 384, 256
            ),
            PreMdeiFlush::All
        );
    }

    #[test]
    fn pass_gather_batch_rolls_back_atomically_on_overflow() {
        let mut batch = crate::indirect::PassGatherBatch::new();
        batch.begin_pass(5);
        let ok = stage_mdei_run_into_pass_batch_with_corner(
            &mut batch, 5, 5, 0x2000, 0, 4, 0, 4,
            &[0x1000], &[(0, 0)], &[], &mut Vec::new(), false, 384,
        );
        assert!(ok);
        assert_eq!(batch.job_count(), 1);
        assert_eq!(batch.run_count(), 1);
        // Second entry uses an out-of-bounds src_idx so push fails after first succeeds.
        let bad = stage_mdei_run_into_pass_batch_with_corner(
            &mut batch, 5, 5, 0x2000, 64, 4, 0, 4,
            &[0x1000], &[(0, 16), (99, 32)], &[], &mut Vec::new(), false, 384,
        );
        assert!(!bad);
        assert_eq!(batch.job_count(), 1);
        assert_eq!(batch.run_count(), 1);
    }

    #[test]
    fn corner_mdei_quad_whole_gate_respects_kill_switch() {
        assert!(corner_mdei_eligible(
            true, true, true, 1, false, 12, 0, 12, 384, false, false, false, false, false, false
        ));
        // When `LARP_MDEI_QUAD_WHOLE=0` or `Quad::Pixels(..)` passes `quad_blocks_mdei=true`, rejected.
        assert!(!corner_mdei_eligible(
            true, true, true, 1, false, 12, 0, 12, 384, false, false, true, false, false, false
        ));
        // `upload_blocks` remains strictly rejected.
        assert!(!corner_mdei_eligible(
            true, true, true, 1, false, 12, 0, 12, 384, false, false, false, true, false, false
        ));
    }

    #[test]
    fn corner_mdei_uav_inline_gate_keeps_prepass_blocked() {
        // Legacy helper rejects UAV/store CornerVs draws.
        assert!(!corner_mdei_eligible(
            true, true, true, 1, false, 12, 0, 12, 384, true, false, false, false, false, false
        ));
        assert!(!corner_mdei_eligible(
            true, true, true, 1, false, 12, 0, 12, 384, false, true, false, false, false, false
        ));
        // `allow_uav_inline=true` admits UAV/store CornerVs draws into inline_gather...
        assert!(corner_mdei_eligible_with_uav_inline(
            true, true, true, 1, false, 12, 0, 12, 384, true, false, false, false, false, false, true
        ));
        assert!(corner_mdei_eligible_with_uav_inline(
            true, true, true, 1, false, 12, 0, 12, 384, false, true, false, false, false, false, true
        ));
        // ...kill-switch false still rejects them...
        assert!(!corner_mdei_eligible_with_uav_inline(
            true, true, true, 1, false, 12, 0, 12, 384, true, false, false, false, false, false, false
        ));
        // ...and `PrePass` reordering remains strictly blocked for UAV/store draws.
        assert!(!corner_prepass_allowed_with_midpass(
            true, true, PassHoistMode::PrePass, 1, 1, false, true, false
        ));
        // Other safety guards remain enforced even when `allow_uav_inline=true`.
        assert!(!corner_mdei_eligible_with_uav_inline(
            true, true, true, 1, false, 12, 0, 12, 384, true, false, true, false, false, false, true
        ));
        assert!(!corner_mdei_eligible_with_uav_inline(
            true, true, true, 1, false, 12, 0, 12, 384, true, false, false, true, false, false, true
        ));
    }

    #[test]
    fn mdei_pass_hoist_prepass_pairs_cleanly_with_corner_uav_inline() {
        assert_eq!(parse_pass_hoist_mode(true, None), PassHoistMode::PrePass);
        assert_eq!(parse_pass_hoist_mode(true, Some("prepass")), PassHoistMode::PrePass);
        assert_eq!(parse_pass_hoist_mode(true, Some("legacy")), PassHoistMode::Legacy);
        assert_eq!(parse_pass_hoist_mode(true, Some("multirun")), PassHoistMode::MultiRun);
        assert_eq!(parse_pass_hoist_mode(true, Some("0")), PassHoistMode::Off);
        assert_eq!(parse_pass_hoist_mode(false, Some("prepass")), PassHoistMode::Off);

        // Non-UAV draw before Draw #0 prefers whole-pass PrePass hoist over inline gather.
        assert_eq!(select_mdei_gather_mode(0, true, true, true, false, false), (true, false));
        assert_eq!(select_mdei_gather_mode(384, true, true, true, false, false), (true, false));
        // UAV/store CornerVs draw (`6b8a69e6` `LARP_CORNER_MDEI_UAV_INLINE`) stays strictly on inline_gather.
        assert_eq!(select_mdei_gather_mode(384, true, false, true, true, false), (false, true));
        assert_eq!(select_mdei_gather_mode(384, true, true, true, true, false), (false, true));
    }

    #[test]
    fn expanded_direct_corner_coqueue_guards_and_honest_counts() {
        let h = [0x11usize, 0x22usize];
        assert!(can_coqueue_corner_direct(true, false, 7, 7, h, h, true, 0, true));
        assert!(can_coqueue_corner_direct(
            true,
            false,
            7,
            7,
            h,
            h,
            true,
            MAX_EXPANDED_BATCH_DRAWS - 1,
            true,
        ));
        assert!(!can_coqueue_corner_direct(false, false, 7, 7, h, h, true, 1, true));
        assert!(!can_coqueue_corner_direct(true, true, 7, 7, h, h, true, 1, true));
        assert!(!can_coqueue_corner_direct(true, false, 7, 8, h, h, true, 1, true));
        assert!(!can_coqueue_corner_direct(true, false, 7, 7, h, [0x33, 0x22], true, 1, true));
        assert!(!can_coqueue_corner_direct(true, false, 7, 7, h, h, false, 1, true));
        assert!(!can_coqueue_corner_direct(
            true,
            false,
            7,
            7,
            h,
            h,
            true,
            MAX_EXPANDED_BATCH_DRAWS,
            true,
        ));
        assert!(!can_coqueue_corner_direct(true, false, 7, 7, h, h, true, 1, false));

        let mk = |vs_srv_param: u32, verts: u32| ExpandedDirectDraw {
            entry: PrepassDrawEntry {
                pso_raw: 0,
                root_raw: 0,
                mdei_sig_raw: 0,
                dst_buf_raw: 0,
                dst_off: 0,
                n: 1,
                kind: 0,
                corner_vpg: 1,
                host_topology: 0,
                blend: None,
                stencil: None,
                depth_bounds: None,
                shading_rate: None,
                vrs_bound: None,
                viewports: [D3D12_VIEWPORT::default(); PREPASS_MAX_VIEWPORTS],
                viewport_len: 0,
                scissors: [RECT::default(); PREPASS_MAX_SCISSORS],
                scissor_len: 0,
                vbvs: [D3D12_VERTEX_BUFFER_VIEW::default(); MDEI_VBV_SLOTS_TRACKED],
                vbv_mask: 0,
                ibv: None,
                root_args: Vec::new(),
                modifies_vb: false,
                modifies_ib: false,
                modifies_root_mask: 0,
            },
            vs_srv_param,
            records_va: 0,
            verts,
            groups_x: 1,
        };
        let mut batch = ExpandedDirectBatch {
            list_id: 7,
            ind_heaps: h,
            items: vec![
                mk(3, 384),
                mk(CORNER_VS_NO_SRV_PARAM, 192),
                mk(3, 384),
            ],
            indirect_items: Vec::new(),
        };
        // Only real ExpandedCs draws are counted; interleaved CornerVs preserves order.
        assert_eq!(count_expanded_direct_draws(&batch.items), 2);
        assert_eq!(batch.items[1].vs_srv_param, CORNER_VS_NO_SRV_PARAM);
        batch.clear();
        assert_eq!(batch.list_id, 0);
        assert_eq!(batch.ind_heaps, [0, 0]);
        assert!(batch.items.is_empty());
        assert!(batch.indirect_items.is_empty());
    }

    #[test]
    fn root_args_pool_clears_spills_caps_capacity_and_matches_snapshot() {
        let mut s = State::default();
        s.sent.kinds[0][0] = Arg::Srv as u8;
        s.sent.values[0][0] = 0x1234_5678;
        s.sent.kinds[0][2] = Arg::Constants as u8;
        s.sent.const_slot[0][2] = u8::MAX;
        s.sent.words[0].resize_with(3, Vec::new);
        s.sent.words[0][2] = vec![7, 8, 9];

        let args = s.snapshot_sent_root_args(false, 0).expect("snapshot");
        assert_eq!(args.len(), 2);
        assert_eq!(args[0].param, 0);
        assert_eq!(args[0].val, 0x1234_5678);
        assert_eq!(args[1].param, 2);
        assert_eq!(args[1].spill_words.as_deref(), Some(&[7, 8, 9][..]));

        let saved_cap = args.capacity();
        recycle_root_args_vec(args);
        let reused = take_root_args_vec(1);
        assert!(reused.is_empty());
        assert!(reused.capacity() >= saved_cap);
        recycle_root_args_vec(reused);

        let skipped = s.snapshot_sent_root_args(false, 1u64 << 0).expect("skipped");
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].param, 2);
        recycle_root_args_vec(skipped);

        // Oversized vectors are dropped instead of pinning TLS pool memory.
        let huge: Vec<PrepassGfxRootArg> = Vec::with_capacity(ROOT_ARGS_POOL_MAX_CAP + 1);
        let pool_before = ROOT_ARGS_POOL.with(|c| c.borrow().len());
        recycle_root_args_vec(huge);
        assert_eq!(ROOT_ARGS_POOL.with(|c| c.borrow().len()), pool_before);
    }
}
