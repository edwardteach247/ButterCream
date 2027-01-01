//! Indirect draw/dispatch execution (`State::execute_indirect`), rect/corner
//! indirect expansion, `LARP_INDIRECT_GUARD` (`W18C-4`) batch-cull count clamping,
//! command signatures, `HostIaMirror`, and `rrspec` lookup.

use super::*;

/// Maximum safe command count for batch-cull indirect executions (`W18C-4`).
const MAX_BATCH_CULL_INDIRECT_COUNT: u32 = 65_535;
/// Hard safety ceiling preventing uninitialized/corrupted `u32::MAX` indirect counts.
const MAX_GENERAL_INDIRECT_COUNT: u32 = 262_144;

#[cfg(feature = "diagnostics")]
static INDIRECT_GUARD_CHECKED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_GUARD_CLAMPED: AtomicU64 = AtomicU64::new(0);
static INDIRECT_GUARD_DROPPED: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn parse_indirect_guard_env(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    })
}

const IND_FLAG_GUARD: u16 = 1 << 0;
const IND_FLAG_MDEI: u16 = 1 << 1;
const IND_FLAG_MDEI_COMPUTE: u16 = 1 << 2;
const IND_FLAG_MDEI_QUAD_WHOLE: u16 = 1 << 3;
const IND_FLAG_MDEI_QUAD_PIXELS: u16 = 1 << 4;
const IND_FLAG_MDEI_SCOPED_HAZARD: u16 = 1 << 5;
const IND_FLAG_AMD_MESH_MDEI: u16 = 1 << 6;
const IND_FLAG_EXPOSURE_WAIT: u16 = 1 << 7;
const IND_FLAG_PRECISE_GFX_UAV: u16 = 1 << 8;
const IND_FLAG_CULL_WAIT_CHAIN: u16 = 1 << 9;
const IND_FLAG_DAG_ELIDE: u16 = 1 << 10;
const IND_FLAG_INFINITE_GPU_TINY: u16 = 1 << 11;
const IND_FLAG_PASS_HOIST_SHIFT: u16 = 12;
const IND_FLAG_PASS_HOIST_MASK: u16 = 0b11 << IND_FLAG_PASS_HOIST_SHIFT;
const IND_FLAG_INIT: u16 = 1 << 15;

#[allow(clippy::too_many_arguments)]
#[inline]
const fn pack_indirect_flags(
    guard: bool,
    mdei: bool,
    mdei_compute: bool,
    mdei_quad_whole: bool,
    mdei_quad_pixels: bool,
    mdei_scoped_hazard: bool,
    amd_mesh_mdei: bool,
    exposure_wait: bool,
    precise_gfx_uav: bool,
    cull_wait_chain: bool,
    dag_elide: bool,
    infinite_gpu_tiny: bool,
    pass_hoist: PassHoistMode,
) -> u16 {
    let hoist_bits: u16 = if !mdei {
        0
    } else {
        match pass_hoist {
            PassHoistMode::Off => 0,
            PassHoistMode::Legacy => 1,
            PassHoistMode::MultiRun => 2,
            PassHoistMode::PrePass => 3,
        }
    };
    let mut f = IND_FLAG_INIT | (hoist_bits << IND_FLAG_PASS_HOIST_SHIFT);
    if guard {
        f |= IND_FLAG_GUARD;
    }
    if mdei {
        f |= IND_FLAG_MDEI;
    }
    if mdei_compute {
        f |= IND_FLAG_MDEI_COMPUTE;
    }
    if mdei_quad_whole {
        f |= IND_FLAG_MDEI_QUAD_WHOLE;
    }
    if mdei_quad_pixels {
        f |= IND_FLAG_MDEI_QUAD_PIXELS;
    }
    if mdei_scoped_hazard {
        f |= IND_FLAG_MDEI_SCOPED_HAZARD;
    }
    if amd_mesh_mdei {
        f |= IND_FLAG_AMD_MESH_MDEI;
    }
    if exposure_wait {
        f |= IND_FLAG_EXPOSURE_WAIT;
    }
    if precise_gfx_uav {
        f |= IND_FLAG_PRECISE_GFX_UAV;
    }
    if cull_wait_chain {
        f |= IND_FLAG_CULL_WAIT_CHAIN;
    }
    if dag_elide {
        f |= IND_FLAG_DAG_ELIDE;
    }
    if infinite_gpu_tiny {
        f |= IND_FLAG_INFINITE_GPU_TINY;
    }
    f
}

#[inline(always)]
const fn unpack_pass_hoist_mode(flags: u16) -> PassHoistMode {
    match (flags & IND_FLAG_PASS_HOIST_MASK) >> IND_FLAG_PASS_HOIST_SHIFT {
        1 => PassHoistMode::Legacy,
        2 => PassHoistMode::MultiRun,
        3 => PassHoistMode::PrePass,
        _ => PassHoistMode::Off,
    }
}

/// Chooses which pipeline/pipe pair an indirect Tier-B `ExpandedCs` draw binds and
/// snapshots when `quad_mask` is set: `UseVariant` when the quad variant carries
/// `ExpandedCs`, `KeepBase` when a variant lacks `ExpandedCs`, or `Drop` when compiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpandedQuadChoice {
    UseVariant,
    KeepBase,
    Drop,
}

#[inline]
const fn choose_expanded_indirect_quad(
    variant_returned: bool,
    variant_is_expanded: bool,
) -> ExpandedQuadChoice {
    if !variant_returned {
        ExpandedQuadChoice::Drop
    } else if variant_is_expanded {
        ExpandedQuadChoice::UseVariant
    } else {
        ExpandedQuadChoice::KeepBase
    }
}

/// Single-load coalesced bitfield of immutable process-lifetime indirect execution
/// flags, replacing ~12 separate `AtomicU8`/`OnceLock` loads across
/// `State::execute_indirect` and `State::execute_indirect_submit`.
#[inline(always)]
fn indirect_flags() -> u16 {
    use std::sync::atomic::AtomicU16;
    static FLAGS: AtomicU16 = AtomicU16::new(0);
    let f = FLAGS.load(Ordering::Relaxed);
    if f != 0 {
        return f;
    }
    #[cold]
    #[inline(never)]
    fn init() -> u16 {
        let guard = parse_indirect_guard_env(std::env::var("LARP_INDIRECT_GUARD").ok().as_deref());
        tracing::info!(
            on = guard,
            "draw: batch-cull & OOB indirect count guard (LARP_INDIRECT_GUARD, W18C-4)"
        );
        let mdei = crate::indirect::mdei_enabled();
        let pass_hoist = if mdei {
            mdei_pass_hoist_mode()
        } else {
            PassHoistMode::Off
        };
        let f = pack_indirect_flags(
            guard,
            mdei,
            crate::indirect::mdei_compute_enabled(),
            crate::indirect::mdei_quad_whole_enabled(),
            crate::indirect::mdei_quad_pixels_enabled(),
            true, // settled default-ON (retired LARP_MDEI_SCOPED_HAZARD)
            crate::indirect::amd_mesh_mdei_enabled(),
            crate::barriers::exposure_wait_active(),
            precise_gfx_uav_stage(),
            cull_wait_chain_fast(),
            crate::barriers::discard_zero::dag_overwrite_elide_enabled(),
            infinite_gpu_sim() == InfiniteGpuSim::Tiny,
            pass_hoist,
        );
        FLAGS.store(f, Ordering::Relaxed);
        f
    }
    init()
}

/// Exact ASCII case-insensitive match for the 16-byte exposure histogram sum
/// shader hash (`"214cae4f6e1ef745"`), replacing `str::eq_ignore_ascii_case`'s
/// byte-by-byte branchy ASCII lowering loop with two unaligned `u64` masked
/// comparisons (zero branches after length check, zero false positives for any
/// byte value `0x00..=0xFF`).
#[inline(always)]
pub(super) fn is_exposure_sums_hash(hash: &str) -> bool {
    const LOWER_LO: u64 = u64::from_ne_bytes(*b"214cae4f");
    const LOWER_HI: u64 = u64::from_ne_bytes(*b"6e1ef745");
    // Only letter positions ('a'-'f') accept bit 5 (0x20) case toggling;
    // digit positions ('0'-'9') require exact byte equality (mask 0x00).
    const ALPHA_LO: u64 = u64::from_ne_bytes([0x00, 0x00, 0x00, 0x20, 0x20, 0x20, 0x00, 0x20]);
    const ALPHA_HI: u64 = u64::from_ne_bytes([0x00, 0x20, 0x00, 0x20, 0x20, 0x00, 0x00, 0x00]);
    let b = hash.as_bytes();
    if b.len() != 16 {
        return false;
    }
    let lo = u64::from_ne_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let hi = u64::from_ne_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    (((lo ^ LOWER_LO) & !ALPHA_LO) | ((hi ^ LOWER_HI) & !ALPHA_HI)) == 0
}

#[inline]
fn pipeline_has_exposure_sums(p: &HostPipeline) -> bool {
    p.stages.iter().any(|s| is_exposure_sums_hash(&s.shader.hash))
}

#[cold]
#[inline(never)]
fn on_indirect_guard_clamped(
    p: &HostPipeline,
    cull_chain_dispatched: bool,
    kind: u32,
    stride: u32,
    clamped_max: u32,
    args_left_bytes: u64,
) -> bool {
    let n = INDIRECT_GUARD_CLAMPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 8 || n.is_power_of_two() {
        let is_cull_guard = cull_chain_dispatched || is_cull_chain_pipeline(p);
        tracing::warn!(
            kind,
            stride,
            clamped_max,
            args_left_bytes,
            is_cull_guard,
            clamped_total = n,
            "indirect_guard: clamped impossible/OOB indirect count (LARP_INDIRECT_GUARD)"
        );
    }
    if clamped_max == 0 {
        INDIRECT_GUARD_DROPPED.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    false
}

#[cold]
#[inline(never)]
fn warn_expanded_mesh_multi_record(max: u32) {
    static WARNED: AtomicU64 = AtomicU64::new(0);
    let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        tracing::warn!(
            max,
            dropped_total = n,
            "legacy Tier-B ExpandedCs multi-record indirect mesh draw skipped (max > 1)"
        );
    }
}

#[cold]
#[inline(never)]
fn note_corner_prepass_reject_cold(pass_epoch_mismatch: bool, pass_has_drawn: bool) {
    let reason = if pass_epoch_mismatch {
        crate::indirect::CornerPrepassReject::Epoch
    } else if pass_has_drawn {
        crate::indirect::CornerPrepassReject::Drawn
    } else {
        crate::indirect::CornerPrepassReject::KillOrUav
    };
    crate::indirect::note_corner_prepass_reject(reason);
}

/// Default-ON burn-in kill-switch (`LARP_INDIRECT_GUARD=0|1`, default `1`; `W18C-4`).
#[inline(always)]
pub(super) fn indirect_guard_enabled() -> bool {
    (indirect_flags() & IND_FLAG_GUARD) != 0
}

/// Stage-0 snapshot of `LARP_INDIRECT_GUARD` counters (`checked, clamped, dropped`).
#[inline]
#[allow(dead_code)]
pub(crate) fn indirect_guard_stats() -> (u64, u64, u64) {
    #[cfg(feature = "diagnostics")]
    let checked = INDIRECT_GUARD_CHECKED.load(Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let checked = 0;
    (
        checked,
        INDIRECT_GUARD_CLAMPED.load(Ordering::Relaxed),
        INDIRECT_GUARD_DROPPED.load(Ordering::Relaxed),
    )
}

/// Minimum payload bytes read for the last record of one indirect signature kind.
#[inline]
const fn min_indirect_arg_bytes(kind: u32) -> u64 {
    match kind {
        0 => 16, // DrawInstanced
        1 => 20, // DrawIndexedInstanced
        _ => 12, // Dispatch / DispatchMesh / DispatchMeshX
    }
}

/// Pure `W18C-4` (`LARP_INDIRECT_GUARD`) indirect count clamp:
/// - Bounds `max` to records physically fitting inside `args_left_bytes` (honoring
///   padded trailing strides on `max == 1` via `min_indirect_arg_bytes(kind)`).
/// - Clamps impossible batch-cull counts to `65_535` (and general counts to `262_144`).
/// Returns `(clamped_max, was_clamped)`.
#[inline]
pub(super) const fn clamp_indirect_max_count(
    enabled: bool,
    kind: u32,
    max: u32,
    stride: u32,
    args_left_bytes: u64,
    is_cull_chain: bool,
) -> (u32, bool) {
    if !enabled || max == 0 {
        return (max, false);
    }
    if stride == 0 {
        return (0, true);
    }
    let stride_u64 = stride as u64;
    let tail_bytes = min_indirect_arg_bytes(kind);
    let min_first = if tail_bytes < stride_u64 { tail_bytes } else { stride_u64 };
    let fit_records = if args_left_bytes < min_first {
        0u32
    } else {
        let extra = (args_left_bytes - min_first) / stride_u64;
        let total = 1u64.saturating_add(extra);
        if total > u32::MAX as u64 {
            u32::MAX
        } else {
            total as u32
        }
    };
    let hard_cap = if is_cull_chain {
        MAX_BATCH_CULL_INDIRECT_COUNT
    } else {
        MAX_GENERAL_INDIRECT_COUNT
    };
    let limit = if fit_records < hard_cap { fit_records } else { hard_cap };
    if max > limit {
        (limit, true)
    } else {
        (max, false)
    }
}

/// Outcome of [`State::execute_indirect`]: distinguishes transient async-PSO
/// skips (`PipelinePending`) from genuine unsupported/dropped indirect calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IndirectOutcome {
    Ran,
    MaskedOut,
    PipelinePending,
    Dropped,
}

impl State {
    #[cfg(not(feature = "diagnostics"))]
    #[cold]
    #[inline(never)]
    pub(super) fn resolve_indirect_buf_miss(
        &mut self,
        list: &HostList,
        is_count: bool,
        req: &(u64, u64, u64, u64, u64),
    ) -> Option<(*mut std::ffi::c_void, u64, bool, u64)> {
        let &(list_id, seq, opened, addr, len) = req;
        let s = self.memo.find_ref(addr, len, Asker::Indirect)?;
        let gpu_owned = s.only_held() && !s.uploaded();
        let left_bytes = s.left(addr);
        let cacheable = s.only_held() && s.uploaded_object().is_none_or(|o| !o.lock_open());
        s.refresh(list, addr, len, Ask::sized(Who::Indirect, len));
        let raw = s.buffer.as_raw();
        let off = s.offset(addr);
        if cacheable
            && crate::descriptor::stage::buffer_seq() == seq
            && crate::bufobj::opened() == opened
        {
            let (start, span_len) = s.span();
            let entry = IndirectBufCache {
                list_id,
                seq,
                opened,
                start,
                end: start.saturating_add(span_len),
                base: s.offset(start),
                buf_raw: raw as usize,
                gpu_owned,
            };
            if is_count {
                self.indirect_count_cache = entry;
            } else {
                self.indirect_args_cache = entry;
            }
        }
        Some((raw, off, gpu_owned, left_bytes))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn expand_indirect_rects(
        &mut self,
        list: &HostList,
        req: &(u32, u32, u32, u64, Option<u64>, *mut std::ffi::c_void, u64, bool, u64, Option<(*mut std::ffi::c_void, u64)>),
    ) -> Option<(*mut std::ffi::c_void, u64, u32, bool)> {
        let &(kind, stride, max, arguments, count, args_buf_raw, offset, args_gpu_owned, args_left_bytes, counter_raw) = req;
        let list_id = list.id();
        let epoch = list.indirect_epoch();
        let hit_idx = self.rect_indirect_cache.iter().position(|slot| {
            slot.as_ref().is_some_and(|c| {
                if c.list_id != list_id || c.epoch != epoch || c.kind != kind || c.stride != stride {
                    return false;
                }
                if count.is_none() {
                    c.count.is_none()
                        && stride > 0
                        && arguments >= c.base_arguments
                        && {
                            let delta = arguments - c.base_arguments;
                            let s = u64::from(stride);
                            delta % s == 0
                                && (delta / s).saturating_add(u64::from(max)) <= u64::from(c.records)
                        }
                } else {
                    arguments == c.base_arguments && max == c.records && count == c.count
                }
            })
        });
        if let Some(idx) = hit_idx {
            if idx > 0 {
                self.rect_indirect_cache.swap(0, idx);
            }
            let c = self.rect_indirect_cache[0].as_ref().unwrap();
            let raw = c.buffer.as_raw();
            let rec_idx = if count.is_none() {
                (arguments - c.base_arguments) / u64::from(stride)
            } else {
                0
            };
            let hit_off = c.offset + rec_idx * u64::from(c.dst_stride);
            return Some((raw, hit_off, c.dst_stride, false));
        }
        self.flush_mdei(list);
        // SAFETY: `args_buf_raw` and `counter_raw` stay alive via `list.hold_copy`.
        let args_buf = unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) }?;
        let count_arg = counter_raw.as_ref().and_then(|(raw, off)| {
            unsafe { ID3D12Resource::from_raw_borrowed(raw) }.map(|b| (b, *off))
        });
        let expand_records = if batch_rect_expand_enabled() {
            batch_rect_expand_records(kind, stride, max, count.is_some(), args_gpu_owned, args_left_bytes)
        } else {
            max
        };
        let (buf, off, dst_stride) = crate::indirect::expand_rect_draw(
            list,
            (args_buf, offset),
            count_arg,
            kind,
            stride,
            expand_records,
        )?;
        let ran_compute = expand_records > 0;
        let post_epoch = list.indirect_epoch();
        let raw = buf.as_raw();
        for i in (1..RECT_INDIRECT_CACHE_SLOTS).rev() {
            self.rect_indirect_cache[i] = self.rect_indirect_cache[i - 1].take();
        }
        self.rect_indirect_cache[0] = Some(RectIndirectCache {
            list_id,
            epoch: post_epoch,
            kind,
            stride,
            base_arguments: arguments,
            records: expand_records,
            count,
            buffer: buf,
            offset: off,
            dst_stride,
        });
        self.has_rect_indirect_cache = true;
        Some((raw, off, dst_stride, ran_compute))
    }

    #[inline]
    pub(super) fn corner_indirect_cache_lookup(
        &mut self,
        key: CornerIndirectKey,
    ) -> Option<(ID3D12Resource, *mut std::ffi::c_void, u64)> {
        if !self.has_corner_indirect_cache {
            return None;
        }
        let cache = self.corner_indirect_cache.as_deref_mut()?;
        let idx = cache
            .iter()
            .position(|slot| slot.as_ref().is_some_and(|c| c.key == key))?;
        if idx > 0 {
            cache.swap(0, idx);
        }
        let c = cache[0].as_ref().unwrap();
        let dst = c.buffer.clone();
        let dst_raw = dst.as_raw();
        let dst_at = c.offset;
        crate::indirect::note_corner_indirect_cache_hit();
        Some((dst, dst_raw, dst_at))
    }

    #[inline]
    pub(super) fn corner_indirect_cache_insert(
        &mut self,
        key: CornerIndirectKey,
        buffer: ID3D12Resource,
        offset: u64,
    ) {
        let cache = self
            .corner_indirect_cache
            .get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
        for i in (1..CORNER_INDIRECT_CACHE_SLOTS).rev() {
            cache[i] = cache[i - 1].take();
        }
        cache[0] = Some(CornerIndirectCache {
            key,
            buffer,
            offset,
        });
        self.has_corner_indirect_cache = true;
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn expand_indirect_corner_mesh(
        &mut self,
        list: &HostList,
        stride: u32,
        max: u32,
        arguments: u64,
        count: Option<u64>,
        args_buf_raw: *mut std::ffi::c_void,
        offset: u64,
        counter_raw: Option<(*mut std::ffi::c_void, u64)>,
        vertices_per_group: u32,
    ) -> Option<(Option<ID3D12Resource>, *mut std::ffi::c_void, u64, bool)> {
        let opt_on = crate::indirect::corner_indirect_opt_enabled();
        let key = CornerIndirectKey {
            list_id: list.id(),
            epoch: list.indirect_epoch(),
            stride,
            records: max,
            arguments,
            count,
            vertices_per_group,
        };
        if opt_on
            && let Some((dst, dst_raw, dst_at)) = self.corner_indirect_cache_lookup(key)
        {
            return Some((Some(dst), dst_raw, dst_at, false));
        }
        self.flush_mdei(list);
        // SAFETY: `args_buf_raw` and `counter_raw` remain alive via `list.hold_copy`.
        let args_res = unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) }?;
        let cnt_res = counter_raw
            .as_ref()
            .and_then(|(raw, _)| unsafe { ID3D12Resource::from_raw_borrowed(raw) });
        let cnt_arg = cnt_res
            .as_ref()
            .zip(counter_raw)
            .map(|(r, (_, off))| (*r, off));
        let (dst, dst_at) = crate::indirect::expand_corner_mesh_draw(
            list,
            (args_res, offset),
            cnt_arg,
            stride,
            max,
            vertices_per_group,
        )?;
        let dst_raw = dst.as_raw();
        if opt_on {
            let post_key = CornerIndirectKey {
                epoch: list.indirect_epoch(),
                ..key
            };
            self.corner_indirect_cache_insert(post_key, dst.clone(), dst_at);
        }
        Some((Some(dst), dst_raw, dst_at, true))
    }

    #[cold]
    #[inline(never)]
    pub(super) fn split_indirect_dispatch(
        &mut self,
        list: &HostList,
        args_buf_raw: *mut std::ffi::c_void,
        offset: u64,
    ) -> Option<(ID3D12Resource, *mut std::ffi::c_void, u64)> {
        self.flush_mdei(list);
        // SAFETY: `args_buf_raw` is alive via `list.hold_copy(args)` above.
        let args_buf = unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) }?;
        let (buf, at) = crate::indirect::bound_split(list, (args_buf, offset))?;
        let raw = buf.as_raw();
        Some((buf, raw, at))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them.
    #[cfg(not(feature = "diagnostics"))]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_record_last_draw_clean(
        &mut self,
        list: &HostList,
        list_id: u64,
        p: &HostPipeline,
        pso_raw: usize,
        indexed: bool,
        moved_before: [u64; 3],
        seq_before: u64,
        refresh_before: u64,
        tex_before: u64,
        opened_before: u64,
        frame_before: u64,
    ) {
        self.last_draw.valid = false;
        if self.host_pipeline != pso_raw
            || self.ff_dirty != 0
            || self.quad_mask.is_some()
            || !self.upload_blocks.is_empty()
            || !self.input_copies.is_empty()
            || self.part > u64::from(u32::MAX)
            || (p.slots != 0 && self.input_vertex.is_none())
            || (indexed && self.input_index.is_none())
        {
            return;
        }
        let moved_after = crate::descriptor::stage::moved_domains();
        let seq_after = crate::descriptor::stage::buffer_seq();
        let refresh_after = list.refresh_epoch();
        let tex_after = list.texture_writes();
        let opened_after = crate::bufobj::opened();
        let frame_after = crate::frame::current();
        if moved_after != moved_before
            || seq_after != seq_before
            || refresh_after != refresh_before
            || tex_after != tex_before
            || opened_after != opened_before
            || frame_after != frame_before
        {
            return;
        }
        let live_serial = self.live.serial();
        let view_heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let mut p_ids = [0u32; 4];
        let mut p_len = 0usize;
        let mut p_writes_sum = 0u64;
        for stage in &p.stages {
            let plan = &stage.plan;
            if !plan.lists && !plan.table_used.is_empty() {
                return;
            }
            for &(slot, _) in &stage.root_srvs {
                if slot >= larp_shader::emit::sites::SLOT_RTAS {
                    return;
                }
                if let Some(&Root::View(addr, _)) = self.graphics.get(usize::from(slot))
                    && !crate::shadow::in_null_page(addr)
                {
                    let s_idx = usize::from(slot);
                    if s_idx >= ROOT_SRV_CACHE_SLOTS
                        || (self.root_srv_cache_mask[0] & (1u8 << s_idx)) == 0
                    {
                        return;
                    }
                    let c = self.root_srv_cache[0][s_idx];
                    if c.list_id != list_id || c.seq != seq_after || c.opened != opened_after {
                        return;
                    }
                }
            }
            if plan.lists {
                let Some(heap) = view_heap else {
                    return;
                };
                for tp in &plan.tables {
                    if !tp.half_dwords.is_empty() {
                        return;
                    }
                    let Some(&Root::Table(table)) = self.graphics.get(usize::from(tp.slot)) else {
                        continue;
                    };
                    if heap.index(table).is_none() {
                        return;
                    }
                    let Some(s) = self.table_slots[0]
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
                        || built.moved_stale(moved_after)
                    {
                        return;
                    }
                    if built.owed != 0
                        && (!tp.indexed.is_empty()
                            || !tp.halves.is_empty()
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
                        p_len += 1;
                        p_writes_sum = p_writes_sum.wrapping_add(built.writes);
                    }
                }
            }
        }
        let uses_changed = list.uses_key().1;
        let moved_sum = moved_after[0].wrapping_add(moved_after[1]).wrapping_add(moved_after[2]);
        let epoch_sum = moved_sum
            .wrapping_add(seq_after)
            .wrapping_add(refresh_after)
            .wrapping_add(tex_after)
            .wrapping_add(uses_changed)
            .wrapping_add(opened_after)
            .wrapping_add(frame_after);
        self.last_draw = LastDrawClean {
            list_id,
            draw_state_gen: self.draw_state_gen,
            pso_raw,
            epoch_sum,
            persistent_writes_sum: p_writes_sum,
            persistent_ids: p_ids,
            part: self.part as u32,
            valid: true,
            indexed,
            persistent_len: p_len as u8,
        };
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn expand_corner_mesh_rejected_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        stride: u32,
        max: u32,
        arguments: u64,
        count: Option<u64>,
        args_buf_raw: *mut std::ffi::c_void,
        offset: u64,
        args_left_bytes: u64,
        counter_raw: Option<(*mut std::ffi::c_void, u64)>,
        active_vpg: u32,
        quad_blocks_mdei: bool,
        quad_class: Quad,
        diag_capture: bool,
        corner_gather_ready: Option<bool>,
    ) -> Option<(Option<ID3D12Resource>, *mut std::ffi::c_void, u64, bool)> {
        let _ = diag_capture;
        let reason = if max != 1 {
            crate::indirect::CornerMdeiReject::MaxGt1
        } else if count.is_some() {
            crate::indirect::CornerMdeiReject::HasCount
        } else if p.any_uav_writes || p.any_stores {
            crate::indirect::CornerMdeiReject::UavOrStores
        } else if !p.mesh && fsr_reactive_active() {
            crate::indirect::CornerMdeiReject::FsrReactive
        } else if stride < 12
            || !stride.is_multiple_of(4)
            || !offset.is_multiple_of(4)
            || args_left_bytes < 12
            || offset.saturating_add(u64::from(stride)) > u64::from(u32::MAX)
        {
            crate::indirect::CornerMdeiReject::Layout
        } else if !self.upload_blocks.is_empty() {
            crate::indirect::CornerMdeiReject::UploadBlocks
        } else if quad_blocks_mdei {
            if let Quad::Pixels(pixels, partial) = quad_class {
                crate::indirect::note_corner_quad_pixels(pixels, partial);
            }
            crate::indirect::CornerMdeiReject::QuadMask
        } else if !corner_gather_ready.unwrap_or_else(crate::indirect::corner_mdei_gather_ready) {
            crate::indirect::CornerMdeiReject::GatherNotReady
        } else {
            crate::indirect::CornerMdeiReject::Other
        };
        crate::indirect::note_corner_mdei_reject(reason);
        let (dst, dst_raw, dst_at, did_compute) = self.expand_indirect_corner_mesh(
            list,
            stride,
            max,
            arguments,
            count,
            args_buf_raw,
            offset,
            counter_raw,
            active_vpg,
        )?;
        if did_compute {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.bump_draw_state();
        }
        Some((dst, dst_raw, dst_at, did_compute))
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn execute_indirect_corner_fallback_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        stride: u32,
        max: u32,
        arguments: u64,
        count: Option<u64>,
        args_buf_raw: *mut std::ffi::c_void,
        offset: u64,
        counter_raw: Option<(*mut std::ffi::c_void, u64)>,
        corner_vpg: u32,
        quad_resolved: bool,
    ) -> Result<(Option<ID3D12Resource>, *mut std::ffi::c_void, u64), &'static str> {
        crate::indirect::note_corner_mdei_reject(
            crate::indirect::CornerMdeiReject::Line1127Fallback,
        );
        let Some((dst, dst_raw, dst_at, did_compute)) = self.expand_indirect_corner_mesh(
            list,
            stride,
            max,
            arguments,
            count,
            args_buf_raw,
            offset,
            counter_raw,
            corner_vpg,
        ) else {
            return Err("legacy corner mesh indirect: expand_corner_mesh_draw failed");
        };
        if did_compute {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.bump_draw_state();
            if !self.prepare_with_pipeline_inner(list, p, false, !quad_resolved) {
                return Err("prepare failed");
            }
        }
        Ok((dst, dst_raw, dst_at))
    }

    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        records: crate::indirect::Records,
        count: Option<u64>,
    ) -> IndirectOutcome {
        if max == 0 {
            return IndirectOutcome::Ran;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let mut rr_guard = if kind == DISPATCH {
            self.arm_rr_resolve_guard()
        } else {
            RrResolveGuard(None)
        };
        // Single-dereference check for null / builder / skipped / pending pipeline.
        let Some(p) = self.resolve_pipeline() else {
            return IndirectOutcome::PipelinePending;
        };
        // (done: nothing of it exists)
        if kind != DISPATCH && self.is_masked_out(p) {
            return IndirectOutcome::MaskedOut;
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        // Indirect rectangles are completed either by a zero-GS vertex
        // replacement (`RectMode::ExpandTriangles`, where
        // `indirect::expand_rect_draw` scales `3 -> 6` vertices per rect) or
        // by the pipeline's geometry stage (`RectMode::GeometryShader`).
        let (expand_rects, made_rects) = if self.topology == RECTANGLES {
            classify_indirect_rects_cold(p, kind)
        } else {
            (false, false)
        };
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES
                    || made_rects
                    || p.rects != crate::pipeline::host::RectMode::None)
                    && !p.compute
                    && !p.mesh
            }
            MESH | MESH_X => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            #[cfg(feature = "diagnostics")]
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            note_indirect_kind_mismatch_cold(
                kind,
                stride,
                max,
                count.is_some(),
                self.topology,
                p,
                made_rects || p.rects != crate::pipeline::host::RectMode::None,
            );
            return IndirectOutcome::Dropped;
        }
        let is_window_vis = kind == DISPATCH && p.window_visibility_barrier;
        if self
            .mdei_run
            .window_vis_latch
            .should_flush_before(self.mdei_run.active && self.mdei_run.window_visibility_barrier, is_window_vis)
        {
            self.flush_mdei(list);
        }
        let ind_flags = indirect_flags();
        let rt_active = if kind == DISPATCH {
            crate::rt::active()
        } else {
            false
        };
        if kind == DISPATCH && !rt_active && self.maybe_skip_sky_miss_cold(list, p) {
            return IndirectOutcome::Dropped;
        }
        if kind == DISPATCH && !rt_active && self.rt_off_fog_skip(p) {
            return IndirectOutcome::Dropped;
        }
        if kind == DISPATCH {
            self.note_hair_tables_if_resolve(p);
        }
        // Full-res stochastic reflection spatial filters (`+64`) & water temporal
        // resolve (`-64`) indirect dispatch record alignment (`GimzzyLarp` Nerr 5.1/5.2),
        // validated against the argument resource bounds (`W9C-6` / `50-larp-nerr 32382ef`).
        let (forward, back) = if kind == DISPATCH
            && max == 1
            && count.is_none()
            && p.sr_shift != crate::pipeline::host::SrShift::None
        {
            self.resolve_sr_shift_cold(p)
        } else {
            (0, 0)
        };
        let Some(arguments) = records.address(forward, back) else {
            why("corrected dispatch outside argument resource");
            return IndirectOutcome::Dropped;
        };
        let len = records.bytes;
        // Lookup + refresh arguments & optional count via 1-entry inline span cache
        // (release builds, `only_held` shadows) or `find_ref` (zero cross-core `Arc`
        // refcount bouncing); `hold_copy` guarantees both host buffers stay alive for
        // the entire command list past `ExecuteIndirect`.
        #[cfg(not(feature = "diagnostics"))]
        let (list_id, seq, opened, indirect_missed, args_buf_raw, offset, args_gpu_owned, args_left_bytes, counter_raw) = {
            let list_id = list.id();
            let seq = crate::descriptor::stage::buffer_seq();
            let opened = crate::bufobj::opened();
            let mut indirect_missed = false;
            let (args_buf_raw, offset, args_gpu_owned, args_left_bytes) =
                if let Some(hit) = self.indirect_args_cache.hit(list_id, seq, opened, arguments, len) {
                    hit
                } else {
                    indirect_missed = true;
                    let req = (list_id, seq, opened, arguments, len);
                    let Some(res) = self.resolve_indirect_buf_miss(list, false, &req) else {
                        why("arguments outside title buffers");
                        return IndirectOutcome::Dropped;
                    };
                    res
                };
            let counter_raw = match count {
                Some(at) => {
                    if let Some((raw, off, _, _)) = self.indirect_count_cache.hit(list_id, seq, opened, at, 4) {
                        Some((raw, off))
                    } else {
                        indirect_missed = true;
                        let req = (list_id, seq, opened, at, 4);
                        let Some((raw, off, _, _)) = self.resolve_indirect_buf_miss(list, true, &req) else {
                            why("count outside title buffers");
                            return IndirectOutcome::Dropped;
                        };
                        Some((raw, off))
                    }
                }
                None => None,
            };
            (
                list_id,
                seq,
                opened,
                indirect_missed,
                args_buf_raw,
                offset,
                args_gpu_owned,
                args_left_bytes,
                counter_raw,
            )
        };
        #[cfg(feature = "diagnostics")]
        let (args_buf_raw, offset, _args_diag, args_gpu_owned, args_left_bytes, counter_raw) = {
            let (args_buf_raw, offset, diag, args_gpu_owned, args_left_bytes) = {
                let Some(args) = self.memo.find_ref(arguments, len, Asker::Indirect) else {
                    why("arguments outside title buffers");
                    return IndirectOutcome::Dropped;
                };
                let gpu_owned = args.only_held() && !args.uploaded();
                let left_bytes = args.left(arguments);
                args.refresh(list, arguments, len, Ask::sized(Who::Indirect, len));
                (
                    args.buffer.as_raw(),
                    args.offset(arguments),
                    (args.id(), args.placement()),
                    gpu_owned,
                    left_bytes,
                )
            };
            let counter_raw = match count {
                Some(at) => match self.memo.find_ref(at, 4, Asker::Indirect) {
                    Some(s) => {
                        s.refresh(list, at, 4, Ask::sized(Who::Indirect, 4));
                        Some((s.buffer.as_raw(), s.offset(at)))
                    }
                    None => {
                        why("count outside title buffers");
                        return IndirectOutcome::Dropped;
                    }
                },
                None => None,
            };
            (args_buf_raw, offset, diag, args_gpu_owned, args_left_bytes, counter_raw)
        };
        if !offset.is_multiple_of(4)
            || counter_raw.as_ref().is_some_and(|&(_, off)| !off.is_multiple_of(4))
        {
            why("misaligned indirect host offset");
            return IndirectOutcome::Dropped;
        }
        // W22A-12(a): force argument clamping for 60 frames after a dropped compute
        // dispatch even if `LARP_INDIRECT_GUARD=0` so stale args cannot cause a 4B-group TDR.
        let guard_on = (ind_flags & IND_FLAG_GUARD) != 0
            || crate::indirect::missing_compute_guard_active();
        // `clamp_indirect_max_count` only differentiates `is_cull_chain` (65,535 vs 262,144)
        // when `max > MAX_BATCH_CULL_INDIRECT_COUNT`, avoiding a `p.stages` scan on normal calls.
        let is_cull_guard = guard_on
            && max > MAX_BATCH_CULL_INDIRECT_COUNT
            && (self.cull_chain_dispatched || is_cull_chain_pipeline(p));
        let (max, guard_clamped) = clamp_indirect_max_count(
            guard_on,
            kind,
            max,
            stride,
            args_left_bytes,
            is_cull_guard,
        );
        if guard_on {
            #[cfg(feature = "diagnostics")]
            INDIRECT_GUARD_CHECKED.fetch_add(1, Ordering::Relaxed);
            if guard_clamped
                && on_indirect_guard_clamped(
                    p,
                    self.cull_chain_dispatched,
                    kind,
                    stride,
                    max,
                    args_left_bytes,
                )
            {
                why("indirect guard clamped impossible count to 0");
                return IndirectOutcome::Dropped;
            }
        }
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no), else as the title made it.
        let (exempt, parts) = if kind == DISPATCH
            && max == 1
            && count.is_none()
            && let Some(b) = group_base(p)
        {
            resolve_indirect_parts_cold(p, b)
        } else {
            (None, None)
        };
        #[cfg(not(feature = "diagnostics"))]
        let _ = exempt;
        // Lazy per-call cache avoids repeated `Acquire` loads of `HOST_PTR` without
        // forcing `host_init()` on early-return or test paths.
        let mut host_cache = None;
        let mut get_host = || *host_cache.get_or_insert_with(crate::host::host);
        // Keep owned scratch resource alive only on the rare clamped/split/expanded path;
        // unclamped calls borrow `args.buffer` (already kept by `list.hold_copy`).
        let ser_indirect_ready = kind == DISPATCH
            && max == 1
            && count.is_none()
            && !expand_rects
            && parts.is_none()
            && stride == 12
            && args_left_bytes >= 12
            && p.ser.is_some()
            && crate::shader_replace::rt_ser_enabled()
            && (crate::rt::indirect_rays::IndirectRaysConverter::is_ready()
                || get_host().is_some_and(|h| {
                    crate::rt::indirect_rays::IndirectRaysConverter::get_or_init(&h.device).is_some()
                }));
        let legacy_mesh_corner = matches!(kind, MESH | MESH_X)
            && matches!(p.mesh_exec, crate::legacy::MeshExec::CornerVs { .. });
        if matches!(kind, MESH | MESH_X)
            && crate::legacy::skip_phase_mesh_active()
            && crate::legacy::should_skip_current_mesh_draw()
        {
            self.queried(list, true);
            return IndirectOutcome::Ran;
        }
        if let crate::legacy::MeshExec::ExpandedCs(ref base_pipe) = p.mesh_exec
            && matches!(kind, MESH | MESH_X)
        {
            if self.skip_far_shadow_mesh() {
                self.queried(list, false);
                return IndirectOutcome::Ran;
            }
            if max == 1 {
                // BNT-080: resolve `quad_mask` once before enqueuing/dispatching so
                // `snapshot_expanded_gfx_entry` snapshots the exact PSO whose
                // `USER_QUAD_MASK` root constants `prepare_with_pipeline_inner` bound.
                let (p_eff, pipe_eff) = if self.quad_mask.is_some() {
                    let v = self.quad_pipeline(p);
                    let v_is_expanded = v.is_some_and(|vp| {
                        matches!(vp.mesh_exec, crate::legacy::MeshExec::ExpandedCs(_))
                    });
                    match choose_expanded_indirect_quad(v.is_some(), v_is_expanded) {
                        ExpandedQuadChoice::UseVariant => {
                            let vp = v.expect("checked is_some");
                            let crate::legacy::MeshExec::ExpandedCs(ref v_pipe) = vp.mesh_exec else {
                                unreachable!("checked v_is_expanded");
                            };
                            (vp, v_pipe)
                        }
                        ExpandedQuadChoice::KeepBase => (p, base_pipe),
                        ExpandedQuadChoice::Drop => {
                            // BNT-217: quad_pipeline() returns None only while a <=1px
                            // quad-mask variant is compiling (W22A-19(c)). Report
                            // PipelinePending so list.rs does not log a false
                            // unsupported-signature "indirect execution: dropped" WARN.
                            note_silent_drop(SilentDropReason::QuadPipeline);
                            self.queried(list, false);
                            return IndirectOutcome::PipelinePending;
                        }
                    }
                } else {
                    (p, base_pipe)
                };
                if self.mdei_run.active {
                    self.flush_mdei_only_cold(list);
                }
                if self.mdei_run.prepass_pending {
                    self.flush_prepass_queue_cold(list);
                }
                if self.mdei_run.window_vis_latch.is_pending() {
                    self.flush_pending_window_visibility_cold(list);
                }
                let Some(args_res) = (unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) }) else {
                    why("legacy Tier-B ExpandedCs indirect: missing args resource");
                    return IndirectOutcome::Dropped;
                };
                let cnt_res = counter_raw
                    .as_ref()
                    .and_then(|(raw, _)| unsafe { ID3D12Resource::from_raw_borrowed(raw) });
                let cnt_arg = cnt_res
                    .as_ref()
                    .zip(counter_raw)
                    .map(|(r, (_, off))| (*r, off));
                let ran = self.enqueue_expanded_mesh_indirect_cold(
                    list,
                    p_eff,
                    pipe_eff,
                    (args_res, offset),
                    cnt_arg,
                    stride,
                );
                self.queried(list, ran);
                if ran {
                    return IndirectOutcome::Ran;
                }
                why("legacy Tier-B ExpandedCs indirect mesh dispatch failed");
                return IndirectOutcome::Dropped;
            }
            warn_expanded_mesh_multi_record(max);
            why("legacy Tier-B ExpandedCs multi-record indirect mesh draw unsupported");
            return IndirectOutcome::Dropped;
        }
        let needs_rewrite = expand_rects
            || parts.is_some()
            || ser_indirect_ready
            || kind == MESH_X;
        #[cfg(feature = "diagnostics")]
        let diag_capture = crate::passrec::on() || crate::capture::bytes_wanted().is_some();
        #[cfg(not(feature = "diagnostics"))]
        let diag_capture = false;
        let mut p = p;
        let mut quad_resolved = false;
        let mut corner_vpg = match p.mesh_exec {
            crate::legacy::MeshExec::CornerVs { vertices_per_group }
                if matches!(kind, MESH | MESH_X) =>
            {
                vertices_per_group
            }
            _ => 0,
        };
        let mut corner_mdei = false;
        let mut cached_quad: Option<Quad> = None;
        let mut corner_gather_ready: Option<bool> = None;
        let (owned_bounded, bounded_raw, at, exec_kind, exec_stride, ran_compute, ser_converted) = if let crate::legacy::MeshExec::CornerVs { vertices_per_group } = p.mesh_exec
            && matches!(kind, MESH | MESH_X)
        {
            if self.skip_far_shadow_mesh() {
                self.queried(list, false);
                return IndirectOutcome::Ran;
            }
            let quad_class = if self.quad_mask.is_some() {
                self.quad_class(p)
            } else {
                Quad::Whole
            };
            let mut quad_was_variant = false;
            let mut active_vpg = vertices_per_group;
            if self.quad_mask.is_some()
                && matches!(quad_class, Quad::Pixels(pixels, _) if pixels != 0)
                && (ind_flags & IND_FLAG_MDEI_QUAD_PIXELS) != 0
            {
                let Some(p_eff) = self.quad_pipeline(p) else {
                    // BNT-217: transient quad-variant compile hide (W22A-19(c)),
                    // not an unsupported indirect signature.
                    note_silent_drop(SilentDropReason::QuadPipeline);
                    return IndirectOutcome::PipelinePending;
                };
                if let crate::legacy::MeshExec::CornerVs { vertices_per_group: vpg_eff } =
                    p_eff.mesh_exec
                {
                    quad_was_variant = !std::ptr::eq(p_eff, p);
                    p = p_eff;
                    corner_vpg = vpg_eff;
                    active_vpg = vpg_eff;
                    quad_resolved = true;
                }
            }
            if self.quad_mask.is_some() && !quad_resolved {
                cached_quad = Some(quad_class);
            }
            let quad_blocks_mdei = self.quad_mask.is_some()
                && !quad_resolved
                && ((ind_flags & IND_FLAG_MDEI_QUAD_WHOLE) == 0
                    || !matches!(quad_class, Quad::Whole));
            corner_mdei = corner_mdei_eligible_with_uav_inline(
                crate::indirect::corner_mdei_enabled(),
                crate::indirect::corner_indirect_opt_enabled(),
                (ind_flags & IND_FLAG_MDEI) != 0,
                max,
                count.is_some(),
                stride,
                offset,
                args_left_bytes,
                active_vpg,
                p.any_uav_writes,
                p.any_stores,
                quad_blocks_mdei,
                !self.upload_blocks.is_empty(),
                diag_capture,
                !p.mesh && fsr_reactive_active(),
                crate::indirect::mdei_corner_uav_inline_enabled(),
            ) && {
                let ready = crate::indirect::corner_mdei_gather_ready();
                corner_gather_ready = Some(ready);
                ready
            };
            if corner_mdei {
                if p.any_uav_writes || p.any_stores {
                    crate::indirect::note_corner_mdei_uav_admitted();
                }
                if self.quad_mask.is_some() {
                    if quad_resolved {
                        crate::indirect::note_corner_quad_pixels_admitted(quad_was_variant);
                    } else {
                        crate::indirect::note_corner_quad_whole();
                    }
                }
                (None, args_buf_raw, offset, DRAW, 16, false, false)
            } else {
                let Some((dst, dst_raw, dst_at, did_compute)) = self.expand_corner_mesh_rejected_cold(
                    list,
                    p,
                    stride,
                    max,
                    arguments,
                    count,
                    args_buf_raw,
                    offset,
                    args_left_bytes,
                    counter_raw,
                    active_vpg,
                    quad_blocks_mdei,
                    quad_class,
                    diag_capture,
                    corner_gather_ready,
                ) else {
                    why("legacy corner mesh indirect: expand_corner_mesh_draw failed");
                    return IndirectOutcome::Dropped;
                };
                (dst, dst_raw, dst_at, DRAW, 16, did_compute, false)
            }
        } else if needs_rewrite {
            let Some(rewritten) = self.execute_indirect_rewrite_cold(
                list,
                p,
                kind,
                stride,
                max,
                arguments,
                count,
                args_buf_raw,
                offset,
                args_gpu_owned,
                args_left_bytes,
                counter_raw,
                expand_rects,
                parts.is_some(),
                ser_indirect_ready,
                exempt,
            ) else {
                why("not bounded (no clamp, or arguments not 4-byte aligned)");
                return IndirectOutcome::Dropped;
            };
            rewritten
        } else {
            #[cfg(feature = "diagnostics")]
            if exempt.is_some() {
                self.flush_mdei(list);
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                let checked = unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) }
                    .is_some_and(|b| crate::indirect::record_check(list, (b, offset), tag.unwrap_or(u32::MAX)));
                if checked {
                    list.note_written_range(args_buf_raw as usize, offset, u64::from(stride));
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                    self.bump_draw_state();
                }
            }
            (None, args_buf_raw, offset, kind, stride, false, false)
        };
        #[cfg(feature = "diagnostics")]
        note_based(exempt, parts.is_some().then_some(p));
        #[cfg(feature = "diagnostics")]
        let _ = ran_compute;
        let _keep_owned = owned_bounded;
        let signature_raw = if legacy_mesh_corner {
            let Some(sig) = crate::indirect::corner_mesh_draw_signature() else {
                why("no legacy corner mesh draw signature");
                return IndirectOutcome::Dropped;
            };
            sig.as_raw()
        } else if ser_converted {
            let Some(conv) = get_host()
                .and_then(|h| crate::rt::indirect_rays::IndirectRaysConverter::get_or_init(&h.device))
            else {
                why("indirect SER converter unavailable");
                return IndirectOutcome::Dropped;
            };
            conv.command_signature().as_raw()
        } else if self.last_indirect_sig.2 != 0
            && self.last_indirect_sig.0 == exec_kind
            && self.last_indirect_sig.1 == exec_stride
        {
            self.last_indirect_sig.2 as *mut std::ffi::c_void
        } else {
            let sig_kind = if exec_kind == MESH_X { MESH } else { exec_kind };
            let Some(raw) = matches!(sig_kind, DRAW | INDEXED | DISPATCH | MESH)
                .then(|| host_signature_raw(sig_kind, exec_stride))
                .flatten()
            else {
                why("no host signature");
                return IndirectOutcome::Dropped;
            };
            self.last_indirect_sig = (exec_kind, exec_stride, raw as usize);
            raw
        };
        let is_compute = exec_kind == DISPATCH;
        let bind_idx = usize::from(is_compute);
        let pso_raw_cur = p.pso.as_raw() as usize;
        let root_raw_cur = p.root.as_raw() as usize;
        #[cfg(not(feature = "diagnostics"))]
        let cur_list_id = list_id;
        #[cfg(feature = "diagnostics")]
        let cur_list_id = list.id();
        let mdei_range_len = if corner_mdei {
            u64::from(stride)
        } else {
            u64::from(exec_stride)
        };
        let mdei_pre_vendor_ok = max == 1
            && (ind_flags & IND_FLAG_MDEI) != 0
            && count.is_none()
            && parts.is_none()
            && !ran_compute
            && (!legacy_mesh_corner || corner_mdei)
            && !ser_converted
            && self.upload_blocks.is_empty()
            && !diag_capture
            && at.is_multiple_of(4)
            && at.saturating_add(mdei_range_len) <= u64::from(u32::MAX)
            && (self.quad_mask.is_none()
                || (corner_mdei && quad_resolved)
                || ((ind_flags & IND_FLAG_MDEI_QUAD_WHOLE) != 0
                    && matches!(cached_quad.unwrap_or_else(|| self.quad_class(p)), Quad::Whole)));
        let is_native_mesh = !is_compute && p.mesh && !corner_mdei;
        let is_amd = mdei_pre_vendor_ok
            && is_native_mesh
            && get_host().is_some_and(|h| h.is_amd());
        let amd_mesh_mdei = is_amd && (ind_flags & IND_FLAG_AMD_MESH_MDEI) != 0;
        let fsr_mesh_ok = mdei_fsr_and_mesh_allowed(
            is_compute,
            corner_mdei,
            is_native_mesh,
            mdei_pre_vendor_ok && !is_compute && !corner_mdei && !is_native_mesh && fsr_reactive_active(),
            is_amd,
            amd_mesh_mdei,
        );
        if mdei_pre_vendor_ok && is_native_mesh && is_amd && !amd_mesh_mdei {
            crate::indirect::note_amd_mesh_mdei_gated();
        }
        // `0` = unchecked, `1` = known no match, `2` = known match.
        let mut exposure_sums_state: u8 = 0;
        let mdei_base_eligible = mdei_pre_vendor_ok
            && fsr_mesh_ok
            && (!is_compute
                || ((ind_flags & IND_FLAG_MDEI_COMPUTE) != 0
                    && !p.post_temporal_barrier
                    && !p.rt_gather_primary_far
                    && !p.rt_gather_irradiance_far
                    && !(!rt_active && p.rt_off_post_dispatch)
                    && rr_guard.0.is_none()
                    && !((ind_flags & IND_FLAG_EXPOSURE_WAIT) != 0 && {
                        let matched = pipeline_has_exposure_sums(p);
                        exposure_sums_state = if matched { 2 } else { 1 };
                        matched
                    })));
        let allow_inline = corner_mdei;
        let pass_hoist_mode = unpack_pass_hoist_mode(ind_flags);
        let pass_hoist_on = pass_hoist_mode != PassHoistMode::Off;
        let cur_ind_epoch = if !is_compute || self.mdei_run.active {
            list.indirect_epoch()
        } else {
            0
        };
        let pass_epoch_mismatch = !is_compute
            && matches!(pass_hoist_mode, PassHoistMode::MultiRun | PassHoistMode::PrePass)
            && self.pass_boundary_epoch != u64::MAX
            && cur_ind_epoch != self.pass_boundary_epoch;
        if pass_epoch_mismatch {
            // Mid-pass indirect epoch bump (copy/compute/clear/store): flush any active
            // MDEI run and staged pre-pass draws in exact order before starting a new
            // boundary epoch (keeping `pass_has_drawn = true` so non-CornerVs runs stay gated).
            if self.mdei_run.active || self.mdei_run.prepass_pending {
                self.flush_mdei(list);
            }
            self.pass_has_drawn = true;
            self.pass_boundary_epoch = cur_ind_epoch;
            if let Some(batch) = self.pass_gather_batch.as_deref_mut() {
                batch.clear();
            }
        }
        let allow_corner_prepass = corner_mdei
            && mdei_base_eligible
            && !is_compute
            && corner_prepass_allowed_with_midpass(
                pass_hoist_on,
                pass_hoist_on,
                pass_hoist_mode,
                self.pass_boundary_epoch,
                cur_ind_epoch,
                self.pass_has_drawn,
                p.any_uav_writes || p.any_stores,
                p.window_visibility_barrier,
            );
        if corner_mdei && !is_compute && !allow_corner_prepass {
            note_corner_prepass_reject_cold(pass_epoch_mismatch, self.pass_has_drawn);
        }
        let allow_pass_hoist = mdei_base_eligible
            && !is_compute
            && if corner_mdei {
                allow_corner_prepass
            } else {
                crate::indirect::pass_gather_prepass_hoist_allowed(
                    pass_hoist_on,
                    (ind_flags & IND_FLAG_MDEI_SCOPED_HAZARD) != 0,
                    self.pass_boundary_epoch,
                    cur_ind_epoch,
                    self.pass_has_drawn,
                    self.mdei_run.prepass_pending,
                )
            };
        let prior_indirect_hazard =
            if mdei_base_eligible && (!(allow_inline || allow_pass_hoist) || cfg!(feature = "diagnostics")) {
                list.has_indirect_hazard_for(bounded_raw as usize, at, u64::from(exec_stride))
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    max == 1
                        && count.is_none()
                        && (ind_flags & IND_FLAG_MDEI) != 0
                        && list.has_indirect_hazard_for(bounded_raw as usize, at, u64::from(exec_stride))
                }
                #[cfg(not(feature = "diagnostics"))]
                {
                    false
                }
            };
        let mdei_eligible = mdei_base_eligible && (!prior_indirect_hazard || allow_inline || allow_pass_hoist);
        #[cfg(feature = "diagnostics")]
        if !mdei_eligible && max == 1 && count.is_none() && (ind_flags & IND_FLAG_MDEI) != 0 {
            if prior_indirect_hazard {
                mdei_stats::add(mdei_stats::SKIP_PRIOR_WRITE, 1);
            } else {
                mdei_stats::add(mdei_stats::SKIP_OTHER, 1);
            }
            mdei_stats::maybe_report();
        }

        if self.mdei_run.active {
            if let Some(outcome) = self.try_mdei_append_indirect(
                list,
                p,
                mdei_eligible,
                allow_inline,
                allow_pass_hoist,
                is_compute,
                bind_idx,
                cur_list_id,
                cur_ind_epoch,
                exec_kind,
                exec_stride,
                pso_raw_cur,
                root_raw_cur,
                bounded_raw,
                at,
                if corner_mdei { corner_vpg } else { 0 },
            ) {
                if matches!(outcome, IndirectOutcome::Dropped) {
                    why("prepare failed");
                }
                return outcome;
            }
        }

        if self.mdei_run.prepass_pending {
            let can_stay_prepass = mdei_eligible
                && allow_pass_hoist
                && !is_compute
                && !(p.any_uav_writes || p.any_stores)
                && !p.window_visibility_barrier
                && matches!(exec_kind, DRAW | INDEXED)
                && if corner_mdei {
                    corner_gather_ready.unwrap_or_else(crate::indirect::corner_mdei_gather_ready)
                } else {
                    crate::indirect::mdei_gather_ready()
                }
                && self.can_queue_prepass_with_current_state(cur_list_id);
            if !can_stay_prepass {
                self.flush_prepass_queue_cold(list);
            }
        }

        let ran = match exec_kind {
            #[cfg(feature = "diagnostics")]
            DRAW | INDEXED => {
                self.prepare_with_pipeline_inner(list, p, exec_kind == INDEXED, !quad_resolved)
            }
            #[cfg(not(feature = "diagnostics"))]
            DRAW | INDEXED if quad_resolved => {
                self.prepare_with_pipeline_inner(list, p, exec_kind == INDEXED, false)
            }
            #[cfg(not(feature = "diagnostics"))]
            DRAW | INDEXED => self.prepare_indirect_draw(
                list,
                list_id,
                p,
                exec_kind == INDEXED,
                !expand_rects && parts.is_none() && !ran_compute && !corner_mdei,
                indirect_missed,
                seq,
                opened,
            ),
            MESH => {
                self.invalidate_last_draw();
                self.prepare_with_pipeline(list, p, false)
            }
            DISPATCH => {
                self.invalidate_last_draw();
                self.bind(list, p, true)
            }
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return IndirectOutcome::Dropped;
        }
        if corner_mdei {
            self.ensure_corner_triangle_topology(list);
        }
        if kind == DISPATCH {
            self.observe_rr_dispatch(p);
            if crate::rt::omm::is_capture_active() {
                self.capture_hit_record_table_if_present(p);
            }
            if rr_guard.0.is_some() {
                self.snapshot_rr_resolve(list, &mut rr_guard);
            }
            if let Some(trace) = crate::rrspec::trace_of(p) {
                self.rrspec_traced_cold(trace, p);
            }
        }
        drop(rr_guard);

        // Phase 18B / Stage 3.2 / V3-4.2: start a new indirect MDEI run at Draw #0
        // (re-check scoped hazard after `prepare`/`bind`; hazardous buffers use in-line gather).
        if mdei_eligible
            && self.host_pipeline == pso_raw_cur
            && self.host_roots[bind_idx] == root_raw_cur
            && !bounded_raw.is_null()
            && self.start_indirect_mdei_run(
                list,
                p,
                bounded_raw as usize,
                signature_raw as usize,
                at,
                exec_kind,
                exec_stride,
                cur_list_id,
                pso_raw_cur,
                root_raw_cur,
                is_compute,
                allow_inline,
                allow_pass_hoist,
                if corner_mdei {
                    (corner_vpg, stride, arguments)
                } else {
                    (0, 0, 0)
                },
            )
        {
            return IndirectOutcome::Ran;
        }

        if self.mdei_run.prepass_pending {
            self.flush_prepass_queue_cold(list);
            let re_ran = match exec_kind {
                DRAW | INDEXED => {
                    self.prepare_with_pipeline_inner(list, p, exec_kind == INDEXED, !quad_resolved)
                }
                MESH => self.prepare_with_pipeline(list, p, false),
                DISPATCH => self.bind(list, p, true),
                _ => false,
            };
            if !re_ran {
                why("prepare failed");
                return IndirectOutcome::Dropped;
            }
            if corner_mdei {
                self.ensure_corner_triangle_topology(list);
            }
        }
        let (_keep_corner_dst, submit_raw, submit_at) = if corner_mdei {
            match self.execute_indirect_corner_fallback_cold(
                list,
                p,
                stride,
                max,
                arguments,
                count,
                args_buf_raw,
                offset,
                counter_raw,
                corner_vpg,
                quad_resolved,
            ) {
                Ok(res) => res,
                Err(msg) => {
                    why(msg);
                    return IndirectOutcome::Dropped;
                }
            }
        } else {
            (None, bounded_raw, at)
        };
        self.execute_indirect_submit(
            list,
            p,
            ind_flags,
            exposure_sums_state,
            kind,
            stride,
            max,
            arguments,
            len,
            count.is_some(),
            expand_rects,
            submit_raw,
            submit_at,
            signature_raw,
            counter_raw,
            parts,
            ser_converted,
            #[cfg(feature = "diagnostics")]
            _args_diag,
        )
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_indirect_rewrite_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        kind: u32,
        stride: u32,
        max: u32,
        arguments: u64,
        count: Option<u64>,
        args_buf_raw: *mut std::ffi::c_void,
        offset: u64,
        args_gpu_owned: bool,
        args_left_bytes: u64,
        counter_raw: Option<(*mut std::ffi::c_void, u64)>,
        expand_rects: bool,
        has_parts: bool,
        ser_indirect_ready: bool,
        exempt: Option<crate::indirect::Bound>,
    ) -> Option<(Option<ID3D12Resource>, *mut std::ffi::c_void, u64, u32, u32, bool, bool)> {
        const DRAW: u32 = 0;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let mut ran_compute = false;
        let mut ser_converted = false;
        let (owned_bounded, bounded_raw, at, exec_kind, exec_stride) = if expand_rects {
            let req = (kind, stride, max, arguments, count, args_buf_raw, offset, args_gpu_owned, args_left_bytes, counter_raw);
            let (raw, off, dst_stride, did_compute) = self.expand_indirect_rects(list, &req)?;
            ran_compute = did_compute;
            (None, raw, off, DRAW, dst_stride)
        } else if has_parts {
            ran_compute = true;
            let (buf, raw, at) = self.split_indirect_dispatch(list, args_buf_raw, offset)?;
            (Some(buf), raw, at, kind, stride)
        } else if kind == MESH_X
            && let Some(src) = (unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) })
            && let Some((buf, at)) = crate::indirect::bound_mesh_x(list, (src, offset))
        {
            // Console DispatchMeshX (W14A-15, 67-moist-larp 8f421d76): GPU-convert to (x, 1, 1).
            ran_compute = true;
            let raw = buf.as_raw();
            (Some(buf), raw, at, MESH, crate::indirect::MESH_RECORD_BYTES)
        } else if ser_indirect_ready
            && kind == DISPATCH
            && max == 1
            && count.is_none()
            && stride == 12
            && args_left_bytes >= 12
            && let Some(ser) = p.ser.as_ref()
            && {
                let ok = list.list4.is_some();
                if ok {
                    crate::host::direct_recorder::record_qi_elided(1);
                }
                ok
            }
            && let Some(conv) = crate::host::host()
                .and_then(|h| crate::rt::indirect_rays::IndirectRaysConverter::get_or_init(&h.device))
            && let Some(src) = (unsafe { ID3D12Resource::from_raw_borrowed(&args_buf_raw) })
            && let Some(src_gpu) = (unsafe { src.GetGPUVirtualAddress() }).checked_add(offset)
            && src_gpu.is_multiple_of(4)
            && let Some((dst, dst_at)) = list.indirect_slot_aligned(
                crate::rt::indirect_rays::DISPATCH_RAYS_DESC_BYTES as u64,
                8,
            )
            && let Some(dst_gpu) = (unsafe { dst.GetGPUVirtualAddress() }).checked_add(dst_at)
        {
            let tmpl = crate::rt::indirect_rays::IndirectDispatchRaysTemplate::raygen_only(
                ser.sbt_gpu_va(),
                crate::rt::indirect_rays::SBT_TABLE_ALIGNMENT,
                ser.threads_per_group(),
            );
            // CRITICAL ORDERING (`V6-B3`): run `IndirectRaysConverter` *before* binding
            // the title RayGen compute root signature & root arguments; `ran_compute = true`
            // below invalidates `host_pipeline` / `host_roots[1]` so `self.bind` rebinds cleanly.
            self.flush_mdei(list);
            crate::barriers::clamp_before(list, src, None);
            // SAFETY: open list; `src_gpu`/`dst_gpu` are live and validated by `record_convert_checked`.
            match unsafe { conv.record_convert_checked(&list.list, &tmpl, src_gpu, 0, dst_gpu, 0) } {
                Ok(_) => {
                    list.note_compute_stage();
                    crate::barriers::clamp_after(list, &dst);
                    ran_compute = true;
                    ser_converted = true;
                    let dst_raw = dst.as_raw();
                    (
                        Some(dst),
                        dst_raw,
                        dst_at,
                        kind,
                        crate::rt::indirect_rays::DISPATCH_RAYS_DESC_BYTES as u32,
                    )
                }
                Err(err) => {
                    once!(
                        p.name_id,
                        err,
                        "DXR 1.2 indirect DispatchRays converter validation failed; falling back to compute Dispatch"
                    );
                    (None, args_buf_raw, offset, kind, stride)
                }
            }
        } else {
            (None, args_buf_raw, offset, kind, stride)
        };
        #[cfg(feature = "diagnostics")]
        let checked = exempt.is_some() && {
            self.flush_mdei(list);
            let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
            unsafe { ID3D12Resource::from_raw_borrowed(&bounded_raw) }
                .is_some_and(|b| crate::indirect::record_check(list, (b, at), tag.unwrap_or(u32::MAX)))
        };
        #[cfg(not(feature = "diagnostics"))]
        let checked = {
            let _ = (p, exempt);
            false
        };
        // (A clamp, rect expansion, or check bound its own compute pipeline and root
        // and wrote ONLY its own scratch `bounded_raw` buffer — never poison other buffers!)
        if ran_compute || checked {
            list.note_written_range(bounded_raw as usize, at, u64::from(exec_stride));
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            self.bump_draw_state();
        }
        Some((owned_bounded, bounded_raw, at, exec_kind, exec_stride, ran_compute, ser_converted))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_indirect_submit(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        ind_flags: u16,
        exposure_sums_state: u8,
        kind: u32,
        stride: u32,
        max: u32,
        arguments: u64,
        len: u64,
        has_count: bool,
        expand_rects: bool,
        bounded_raw: *mut std::ffi::c_void,
        at: u64,
        signature_raw: *mut std::ffi::c_void,
        counter_raw: Option<(*mut std::ffi::c_void, u64)>,
        parts: Option<((u32, u32), *mut std::ffi::c_void, u32)>,
        ser_converted: bool,
        #[cfg(feature = "diagnostics")] _args_diag: (u64, &'static str),
    ) -> IndirectOutcome {
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(not(feature = "diagnostics"))]
        let _ = (stride, arguments, len, expand_rects);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(not(feature = "diagnostics"))]
        list.note_program(|| self.program_text("indirect"));
        #[cfg(feature = "diagnostics")]
        self.draw_bytes(
            list,
            Some(crate::capture::ByteView {
                label: "indirect arguments".to_owned(),
                address: arguments,
                len,
                note: format!("kind {kind}, {max} record(s) of {stride} bytes, as the execution reads them"),
                host: if parts.is_some() || expand_rects {
                    Err("rewritten into the scratch buffer: not read".to_owned())
                } else {
                    let buf = unsafe { ID3D12Resource::from_raw_borrowed(&bounded_raw) }
                        .expect("held indirect buffer");
                    Ok((buf.clone(), at, format!("copy {} {}", _args_diag.0, _args_diag.1), len))
                },
            }),
        );
        #[cfg(feature = "diagnostics")]
        let cells = if kind == DISPATCH { None } else { self.cells_before(list) };
        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, kind == DISPATCH, || {
            format!("indirect kind {kind} max {max} stride {stride} at {arguments:#x}{}", if parts.is_some() { " in parts" } else { "" })
        });
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by `_keep_owned` / `rect_indirect_cache` / `list.hold_copy`,
        // and the signature stays alive in thread-local `MINE`.
        let cull_chain = kind == DISPATCH
            && (ind_flags & IND_FLAG_CULL_WAIT_CHAIN) != 0
            && is_cull_chain_pipeline(p);
        if kind == DISPATCH {
            crate::barriers::loom_dispatch(list);
            self.sent.sync_cbvs(list, true);
            if (ind_flags & IND_FLAG_EXPOSURE_WAIT) != 0 && exposure_sums_state != 1 {
                for stage in &p.stages {
                    if is_exposure_sums_hash(&stage.shader.hash) {
                        crate::barriers::exposure_wait(list, &stage.shader.hash);
                    }
                }
            }
            list.note_compute_work();
            list.note_prior_indirect_hazard();
            if cull_chain {
                self.cull_chain_dispatched = true;
                crate::barriers::cull_chain_wait(list, false);
            }
        } else {
            crate::barriers::loom_work(list);
            if p.window_visibility_barrier {
                crate::barriers::wait(list, crate::barriers::Wait::WindowMask);
            }
            self.before_fsr_reactive_target(list, p);
            self.sent.sync_cbvs(list, kind == DISPATCH);
            if (ind_flags & IND_FLAG_DAG_ELIDE) != 0 && self.targets_need_discard_taint(list) {
                self.taint_bound_targets_for_discard(list, false);
            }
            list.note_draw_work(if (ind_flags & IND_FLAG_PRECISE_GFX_UAV) != 0 {
                p.any_uav_writes
            } else {
                true
            });
            if pass_hoist_should_latch_drawn(
                unpack_pass_hoist_mode(ind_flags),
                p.any_stores || p.any_uav_writes,
            ) {
                self.pass_has_drawn = true;
            }
            if p.any_stores || p.any_uav_writes {
                list.note_prior_gpu_write();
            }
        }
        let rt_order = if kind == DISPATCH {
            crate::rtgather::around_flags(p.rt_gather_primary_far, p.rt_gather_irradiance_far)
        } else {
            crate::rtgather::Around::default()
        };
        if rt_order.before {
            crate::barriers::full(list);
        }
        if kind == DISPATCH && p.ser.is_some() && !ser_converted {
            note_indirect_ser_fallback_cold(p, max, has_count, parts.is_some(), false);
        }
        if parts.is_none() && (ind_flags & IND_FLAG_INFINITE_GPU_TINY) == 0 {
            if kind != DISPATCH {
                crate::query::before_draw(list);
            }
            if ser_converted {
                let Some(ser) = p.ser.as_ref() else {
                    return IndirectOutcome::Dropped;
                };
                let Some(list4) = list.list4.as_ref() else {
                    return IndirectOutcome::Dropped;
                };
                crate::host::direct_recorder::record_qi_elided(1);
                crate::barriers::raytracing_uav_sync(list);
                // Rebind active `DATA_STATIC_WHILE_SET_AT_EXECUTE` root descriptors after
                // `rt_order.before` / `raytracing_uav_sync` barriers before `ExecuteIndirect`
                // (`D3D12_DEBUG id=1003`).
                self.sent.sync_cbvs(list, true);
                list.keep(ser.sbt_resource());
                // SAFETY: open list; title RayGen compute root signature and root args were
                // rebound by `self.bind(list, p, true)` after `IndirectRaysConverter` ran;
                // `bounded_raw` holds the barriered 104-byte `D3D12_DISPATCH_RAYS_DESC`.
                let ok = unsafe {
                    match (
                        ID3D12Resource::from_raw_borrowed(&bounded_raw),
                        ID3D12CommandSignature::from_raw_borrowed(&signature_raw),
                    ) {
                        (Some(bounded), Some(signature)) => {
                            list4.SetPipelineState1(ser.state_object());
                            list.list.ExecuteIndirect(signature, 1, bounded, at, None, 0);
                            true
                        }
                        _ => false,
                    }
                };
                if !ok {
                    return IndirectOutcome::Dropped;
                }
                crate::barriers::note_raytracing_work(list);
                // `SetPipelineState1` replaces the active graphics/compute PSO on `list`.
                self.host_pipeline = 0;
                self.bump_draw_state();
            } else {
                if kind != DISPATCH && matches!(p.mesh_exec, crate::legacy::MeshExec::CornerVs { .. }) {
                    self.ensure_corner_triangle_topology(list);
                }
                // Optional raw-reflections indirect count gate (`crate::rrraw::indirect::gate`).
                // Drops borrowed resource refs before rebinding when `gate` ran its own compute PSO.
                let raw_gate = if kind == DISPATCH
                    && (crate::rrraw::armed() || crate::rrraw::state::watching())
                    && let Some(program) = p.raw_program()
                {
                    // SAFETY: `bounded_raw` and `counter_raw` remain alive through this call.
                    unsafe {
                        ID3D12Resource::from_raw_borrowed(&bounded_raw).and_then(|bounded| {
                            let counter_res = counter_raw
                                .as_ref()
                                .and_then(|(raw, _)| ID3D12Resource::from_raw_borrowed(raw));
                            crate::rrraw::indirect::gate(
                                list,
                                program,
                                &crate::rrraw::indirect::Asked {
                                    args: (bounded, at),
                                    stride,
                                    records: max,
                                    count: counter_res
                                        .map(|b| (b, counter_raw.map_or(0, |(_, off)| off))),
                                },
                            )
                        })
                    }
                } else {
                    None
                };
                if matches!(raw_gate, Some(Ok(_))) {
                    self.host_pipeline = 0;
                    self.host_roots[1] = 0;
                    if !self.bind(list, p, true) {
                        return IndirectOutcome::Dropped;
                    }
                }
                // Re-sync CBV/root-buffer views after any late `rt_order.before`,
                // `raw_gate`, or `raytracing_uav_sync` barriers so ExecuteIndirect never
                // reads an unbarriered writable CBV (`D3D12_DEBUG id=1003`).
                self.sent.sync_cbvs(list, kind == DISPATCH);
                // SAFETY: open list with held/immortal `bounded_raw`, `signature_raw`, `counter_raw`.
                let ok = unsafe {
                    match (
                        ID3D12Resource::from_raw_borrowed(&bounded_raw),
                        ID3D12CommandSignature::from_raw_borrowed(&signature_raw),
                    ) {
                        (Some(bounded), Some(signature)) => {
                            let counter_res = counter_raw
                                .as_ref()
                                .and_then(|(raw, _)| ID3D12Resource::from_raw_borrowed(raw));
                            let (exec_cnt, exec_cnt_off) = match &raw_gate {
                                Some(Ok(gate)) => {
                                    let (buf, off) = gate.count();
                                    (Some(buf), off)
                                }
                                _ => (counter_res, counter_raw.map_or(0, |(_, off)| off)),
                            };
                            list.list.ExecuteIndirect(
                                signature,
                                max,
                                bounded,
                                at,
                                exec_cnt,
                                exec_cnt_off,
                            );
                            true
                        }
                        _ => false,
                    }
                };
                if ok && kind == DISPATCH {
                    if crate::rrraw::armed() {
                        match raw_gate {
                            Some(Ok(gate)) => gate.run(list, || self.raw_dispatched(list, p)),
                            Some(Err(why)) => {
                                if let Some((_, Some(frame))) = self.raw_binding.take().map(|b| *b) {
                                    crate::rrraw::state::boot_refused(list, frame, why);
                                }
                            }
                            None => self.raw_binding = None,
                        }
                    } else if crate::rrraw::state::watching()
                        && let Some(Ok(gate)) = raw_gate
                    {
                        gate.run(list, || Self::raw_watched(list, p));
                    }
                }
                if !ok {
                    return IndirectOutcome::Dropped;
                }
            }
        } else if !self.execute_indirect_slow_cold(
            list,
            kind,
            max,
            bounded_raw,
            at,
            signature_raw,
            counter_raw,
            parts,
        ) {
            return IndirectOutcome::Dropped;
        }
        if rt_order.after {
            crate::barriers::full(list);
        }
        if kind == DISPATCH && p.window_visibility_barrier {
            self.arm_window_visibility_cold(list, p);
        }
        if kind == DISPATCH && p.post_temporal_barrier {
            post_temporal_sync_cold(list, false);
        }
        if cull_chain {
            crate::barriers::cull_chain_wait(list, true);
        }
        if matches!(kind, MESH | MESH_X) {
            self.cull_chain_dispatched = false;
        }
        if let Some(m) = self.ia_mirror.as_deref_mut() {
            m.after_simple_indirect(kind);
        }
        if kind == DISPATCH
            || (kind == MESH && !matches!(p.mesh_exec, crate::legacy::MeshExec::CornerVs { .. }))
            || p.any_stores
        {
            list.bump_indirect_epoch();
            if self.has_any_indirect_cache() {
                self.clear_all_indirect_caches();
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.cells_after(list, cells);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if kind == DISPATCH {
            self.note_dispatched();
            self.keep_rr_water(list, p);
            if !crate::rt::active() && p.rt_off_post_dispatch {
                self.maybe_run_ambient_cold(list, p);
            }
        } else {
            self.note_drawn();
        }
        IndirectOutcome::Ran
    }

    #[cold]
    #[inline(never)]
    pub(super) fn rrspec_traced_cold(&self, trace: usize, p: &HostPipeline) {
        // Zero-alloc hit-distance triplet lookup (`67-moist-larp f87001a`, `W12C-2`,
        // GPL-3.0-or-later): inspect `named_bits` + `indexed` directly and read only
        // entries `17..=19` into a stack array, deferring `table_views()` solely to
        // the one-shot missing-guide diagnostic warning.
        let roots = self.roots_ref(true);
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let indexed = table_plan.indexed.iter().map(|index| self.indexed_entry(true, index));
                if let Some(triplet) = rrspec_find_triplet(
                    stage.shader.stage,
                    table_plan.slot,
                    &table_plan.named_bits,
                    indexed,
                    |k| crate::descriptor::view(table + u64::from(k) * 32),
                    |v| matches!(crate::descriptor::texture_of(v), Some((_, true))),
                ) {
                    crate::rrspec::traced(trace, &triplet);
                    return;
                }
            }
        }
        static MISSING_WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !MISSING_WARNED.swap(true, Ordering::Relaxed) {
            crate::rrspec::traced(trace, &self.table_views(p, true));
        }
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_ser_cold(
        &mut self,
        list: &HostList,
        p: &HostPipeline,
        ser: &crate::shader_replace::SerStateObject,
        dx: u32,
        dy: u32,
        dz: u32,
        rt_synced_before: bool,
    ) -> bool {
        // D3D12_RAYTRACING_MAX_DISPATCH_RAYS_THREADS = 2^30; fall back to compute if exceeded.
        const MAX_DISPATCH_RAYS_THREADS: u64 = 1u64 << 30;
        let tpg = ser.threads_per_group();
        let w = u64::from(dx).saturating_mul(u64::from(tpg[0]));
        let h = u64::from(dy).saturating_mul(u64::from(tpg[1]));
        let d = u64::from(dz).saturating_mul(u64::from(tpg[2]));
        if w > u64::from(u32::MAX)
            || h > u64::from(u32::MAX)
            || d > u64::from(u32::MAX)
            || w.saturating_mul(h).saturating_mul(d) > MAX_DISPATCH_RAYS_THREADS
        {
            return false;
        }
        if !rt_synced_before {
            crate::barriers::raytracing_uav_sync(list);
            self.sent.sync_cbvs(list, true);
            // GH #10F: `in_flight()` stops scanning backward at `BARRIER`, so re-emit
            // the DRED program marker after `raytracing_uav_sync` before `DispatchRays`
            // (zero cost when `!dred_on()`).
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("dispatch_rays"));
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("dispatch_rays {dx}x{dy}x{dz}"), true));
        }
        list.keep(ser.sbt_resource());
        match ser.dispatch_rays(&list.list, dx, dy, dz) {
            Ok(()) => {
                crate::barriers::note_raytracing_work(list);
                // `SetPipelineState1` replaces the active graphics/compute PSO on `list`.
                self.host_pipeline = 0;
                self.bump_draw_state();
                true
            }
            Err(e) => {
                once!(
                    p.name_id,
                    error = %e,
                    "DXR 1.2 SER DispatchRays failed; falling back to compute Dispatch"
                );
                false
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn should_exit_hud_radar_group_cold(&self) -> bool {
        (|| {
            let Root::Table(table) = self.roots_ref(false).first()? else { return None };
            let View::Constant(address, 768) = crate::descriptor::view(*table)? else { return None };
            let mut head = [0u8; 32];
            if !crate::host::read_into(address as *const u8, &mut head) {
                return None;
            }
            Some(should_exit_hud_radar_group(2, &head))
        })()
        .unwrap_or(false)
    }

    #[cold]
    #[inline(never)]
    pub(super) fn maybe_skip_sky_miss_cold(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        if !self.sky_miss_left_out(p) {
            return false;
        }
        once!("reflections' miss program left out for opaque and transparent surfaces");
        self.clear_miss_image(list, p);
        true
    }

    #[cold]
    #[inline(never)]
    pub(super) fn resolve_sr_shift_cold(&self, p: &HostPipeline) -> (u64, u64) {
        match p.sr_shift {
            crate::pipeline::host::SrShift::Filter => (self.sr_filter_shift(p), 0),
            crate::pipeline::host::SrShift::WaterResolve => (0, self.sr_water_resolve_back(p)),
            crate::pipeline::host::SrShift::None => (0, 0),
        }
    }

    #[cold]
    #[inline(never)]
    pub(super) fn maybe_run_ambient_cold(&mut self, list: &HostList, p: &HostPipeline) {
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient) {
            if role == crate::ambient::Role::LightRecords {
                if crate::ambient::light_records_on() && self.after_light_records(list, p) {
                    self.host_compute_lost();
                }
            } else if ambient_indirect_eligible(true, role, crate::ambient::on(), crate::ambient::alpha_on())
                && self.ambient(list, p, role)
            {
                self.host_compute_lost();
            }
        }
        if self.sky_gather_zero(list, p) || self.gloss(list, p).is_some() {
            self.host_compute_lost();
        }
    }

}

/// Zero-alloc lookup for `crate::rrspec`'s reflections hit-distance UAV triplet
/// (`entries 17..=19`, ported from `67-moist-larp f87001a`, `W12C-2`, GPL-3.0-or-later).
///
/// Inspects `named_bits[0]` and any dynamic `indexed_entries` for all three bits `17..=19`
/// before calling `view_at`, then resolves only those three entries onto the stack and
/// verifies every one is a UAV texture view (`crate::descriptor::texture_of == Some((_, true))`).
pub(super) fn rrspec_find_triplet<F, P, I>(
    stage: &'static str,
    slot: u8,
    named_bits: &[u64],
    indexed_entries: I,
    mut view_at: F,
    mut is_uav_texture: P,
) -> Option<[crate::descriptor::TableView; 3]>
where
    I: IntoIterator<Item = u32>,
    F: FnMut(u32) -> Option<View>,
    P: FnMut(&View) -> bool,
{
    const HIT_ENTRY: u32 = 18;
    const PREV_ENTRY: u32 = HIT_ENTRY - 1;
    const NEXT_ENTRY: u32 = HIT_ENTRY + 1;
    const TRIPLET_MASK: u64 = (1u64 << PREV_ENTRY) | (1u64 << HIT_ENTRY) | (1u64 << NEXT_ENTRY);

    let mut mask = named_bits.first().copied().unwrap_or(0) & TRIPLET_MASK;
    if mask != TRIPLET_MASK {
        for k in indexed_entries {
            if (PREV_ENTRY..=NEXT_ENTRY).contains(&k) {
                mask |= 1u64 << k;
                if mask == TRIPLET_MASK {
                    break;
                }
            }
        }
    }
    if mask != TRIPLET_MASK {
        return None;
    }
    let v17 = view_at(PREV_ENTRY)?;
    if !is_uav_texture(&v17) {
        return None;
    }
    let v18 = view_at(HIT_ENTRY)?;
    if !is_uav_texture(&v18) {
        return None;
    }
    let v19 = view_at(NEXT_ENTRY)?;
    if !is_uav_texture(&v19) {
        return None;
    }
    Some([
        crate::descriptor::TableView { stage, slot, entry: PREV_ENTRY, view: v17 },
        crate::descriptor::TableView { stage, slot, entry: HIT_ENTRY, view: v18 },
        crate::descriptor::TableView { stage, slot, entry: NEXT_ENTRY, view: v19 },
    ])
}

/// Clamps direct compute dispatch group counts to D3D12 limits (`65535` per axis, or
/// `max_1d_x` from `D3D12_OPTIONS22.Max1DDispatchSize` for 1D `y == 1 && z == 1` dispatches)
/// while keeping `x` unsplit when the shader accepts `USER_GROUP_BASE` (`split_x == true`).
/// Ported from `63-sixseven fb10fca` / `LarpCity 441178b1` (`W11A++-3`, GPL-3.0-or-later).
pub(super) fn direct_groups(mut groups: [u32; 3], split_x: bool, max_1d_x: u32) -> [u32; 3] {
    groups[1] = groups[1].min(crate::indirect::PART);
    groups[2] = groups[2].min(crate::indirect::PART);
    if !split_x {
        let max_x = if groups[1] == 1 && groups[2] == 1 {
            max_1d_x.max(crate::indirect::PART)
        } else {
            crate::indirect::PART
        };
        groups[0] = groups[0].min(max_x);
    }
    groups
}

/// Splits `groups` into overflow-safe slices of at most `crate::indirect::PART` (65,535),
/// yielding `(first_group, count)` covering `0..groups` (`V6-A7`, ref `11-larp-rtx fc6d006a`).
pub(super) fn parts(groups: u32) -> impl Iterator<Item = (u32, u32)> {
    let mut first = 0u32;
    std::iter::from_fn(move || {
        if first >= groups {
            return None;
        }
        let start = first;
        let count = (groups - first).min(crate::indirect::PART);
        first += count;
        Some((start, count))
    })
}

/// Iterates overflow-safe `(base, count)` X-split slices of at most `crate::indirect::PART`
/// covering `0..dx` (`W11A++-3`: advancing by `count` avoids `u32` wrap near `u32::MAX`).
#[cfg(test)]
#[inline]
pub(super) fn for_each_dispatch_x_part(dx: u32, mut emit: impl FnMut(u32, u32)) {
    for (base, count) in parts(dx) {
        emit(base, count);
    }
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
pub(super) fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        once!(
            pipeline = %p.name,
            "dispatch: counted in threads, of a program without a thread-group size; the counts are dispatched as \
             groups"
        );
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}

/// Diagnostics: indirect dispatches of programs with a group base executed
/// as made, by [`crate::indirect::Bound`], and those split, by program.
#[cfg(feature = "diagnostics")]
pub(super) static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
pub(super) static SPLIT_BY: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
pub(super) fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
    if let Some(b) = exempt {
        BASED[b as usize].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(p) = split {
        let hash = p.stages.first().map_or("?", |s| s.shader.hash.as_str());
        let mut by = SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(Default::default);
        match by.get_mut(hash) {
            Some(n) => *n += 1,
            None => {
                by.insert(hash.to_owned(), 1);
            }
        }
    }
}

/// The split lines (diagnostics): indirect dispatches of programs with a
/// group base, executed as made or in parts, and the check of those
/// executed as made, per frame.
#[cfg(feature = "diagnostics")]
pub(super) fn split_report(frames: f64) {
    let [cpu, writer, screen, unread] = [0, 1, 2, 3].map(|i| BASED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by: Vec<(String, u64)> =
        SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = by.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames;
    let most: Vec<String> = by.iter().take(16).map(|(h, n)| format!("{h} {:.1}", *n as f64 / frames)).collect();
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {:.1} executed as the \
         title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, {screen:.1} by \
         the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); {split:.1} \
         executed in two parts through our clamp pass ({} programs), by program, most first: {}",
        cpu + writer + screen + unread,
        by.len(),
        most.join(", "),
    );
    let asked = &crate::indirect::EXEMPT_ASKED;
    let [over, largest, tag] = [0, 1, 2].map(|i| asked[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a \
         program that does belongs in indirect.rs OVER): {:.1} per frame; the most groups in x one asked: \
         {largest}; a program one of them was of: {}",
        over as f64 / frames,
        if over == 0 { "none".to_owned() } else { format!("{tag:08x}") },
    );
}

/// Where a compute pipeline's program takes the number of its first thread
/// group (`larp_shader::emit::USER_GROUP_BASE`): the root parameter of
/// its user data and the dword in it.
#[inline]
pub(super) fn group_base(p: &crate::pipeline::host::HostPipeline) -> Option<(u32, u32)> {
    p.group_base
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
/// Returns the raw COM pointer of the cached `ID3D12CommandSignature` for
/// `(kind, stride)` owned by this thread's TLS cache (never removed while the
/// thread lives), avoiding cross-core COM `AddRef`/`Release` atomic traffic on
/// every `ExecuteIndirect`.
pub(super) fn host_signature_raw(kind: u32, stride: u32) -> Option<*mut std::ffi::c_void> {
    type Made = Vec<((u32, u32), ID3D12CommandSignature)>;
    // Each thread keeps the ones it asked for: the lock is taken at a
    // thread's first ask of a kind only.
    thread_local! {
        static MINE: std::cell::RefCell<Made> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let mine = MINE.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|(_, s)| s.as_raw()));
    if mine.is_some() {
        return mine;
    }
    let signature = host_signature_made(kind, stride)?;
    let raw = signature.as_raw();
    MINE.with_borrow_mut(|m| m.push(((kind, stride), signature)));
    Some(raw)
}

/// [`host_signature`], from the signatures every thread shares.
pub(crate) fn host_signature_made(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature: refused");
        return None;
    }
    let signature = signature?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&signature, kind);
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is counted by its format (`crate::halves::looked`).
///
/// Whether a 1-argument `ExecuteIndirect` of command-signature `kind`
/// invalidates cached vertex/index bindings (ref `L3-vibox 3d3c53aa`).
#[inline]
pub(super) fn simple_indirect_invalidates_ia_cache(kind: u32) -> bool {
    let _ = kind;
    false
}

#[derive(Clone, Copy, Default)]
pub(super) struct HostIaMirror {
    pub(super) host_list: u64,
    pub(super) known_vb: u32,
    pub(super) vb: [D3D12_VERTEX_BUFFER_VIEW; 32],
    pub(super) ib: Option<(u64, u32, i32)>,
}

impl HostIaMirror {
    #[cold]
    #[inline(never)]
    pub(super) fn new_boxed() -> Box<Self> {
        Box::default()
    }
    #[inline]
    pub(super) fn forget(&mut self) {
        self.known_vb = 0;
        self.ib = None;
    }

    /// Updates the IA cache after a 1-argument `ExecuteIndirect` of command-signature
    /// `kind`. None of the simple host signatures (draw 0, indexed 1, dispatch 2,
    /// mesh 10) takes a vertex/index buffer view argument, so recorded IA bindings
    /// stay bound and the cache survives (ref `L3-vibox f2b639ac`/`3d3c53aa`).
    #[inline]
    pub(super) fn after_simple_indirect(&mut self, kind: u32) {
        if simple_indirect_invalidates_ia_cache(kind) {
            self.forget();
        }
    }

    #[inline]
    pub(super) fn forget_vb(&mut self) {
        self.known_vb = 0;
    }

    #[inline]
    pub(super) fn forget_ib(&mut self) {
        self.ib = None;
    }

    #[inline]
    pub(super) fn on_list(&mut self, list_id: u64) {
        if self.host_list != list_id {
            self.host_list = list_id;
            self.known_vb = 0;
            self.ib = None;
        }
    }

    #[inline]
    pub(super) fn need_vb(&mut self, list_id: u64, slice: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
        self.on_list(list_id);
        let n = slice.len().min(32);
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        let same = (self.known_vb & mask) == mask
            && (0..n).all(|i| {
                self.vb[i].BufferLocation == slice[i].BufferLocation
                    && self.vb[i].SizeInBytes == slice[i].SizeInBytes
                    && self.vb[i].StrideInBytes == slice[i].StrideInBytes
            });
        if same {
            return false;
        }
        self.vb[..n].copy_from_slice(&slice[..n]);
        self.known_vb |= mask;
        true
    }

    #[inline]
    pub(super) fn need_ib(&mut self, list_id: u64, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
        self.on_list(list_id);
        let key = (view.BufferLocation, view.SizeInBytes, view.Format.0);
        if self.ib == Some(key) {
            return false;
        }
        self.ib = Some(key);
        true
    }
}

/// Classifies why `execute_indirect` rejected a live pipeline (`!matches_kind`, `BNT-057`).
#[inline]
fn indirect_mismatch_reason(
    kind: u32,
    compute: bool,
    mesh: bool,
    topology: u32,
    rects_supported: bool,
) -> &'static str {
    match kind {
        0 | 1 => {
            if compute {
                "draw_with_compute_pipe"
            } else if mesh {
                "draw_with_mesh_pipe"
            } else if topology == RECTANGLES && !rects_supported {
                "rect_without_rect_mode"
            } else {
                "draw_mismatch"
            }
        }
        10 | MESH_X => {
            if compute {
                "mesh_with_compute_pipe"
            } else {
                "mesh_with_non_mesh_pipe"
            }
        }
        2 => "dispatch_with_non_compute_pipe",
        _ => "unknown_indirect_kind",
    }
}

#[cold]
#[inline(never)]
fn note_indirect_kind_mismatch_cold(
    kind: u32,
    stride: u32,
    max: u32,
    has_count: bool,
    topology: u32,
    p: &HostPipeline,
    rects_supported: bool,
) {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let n = SEEN.fetch_add(1, Ordering::Relaxed) + 1;
    if n > 8 && !n.is_power_of_two() {
        return;
    }
    let reason = indirect_mismatch_reason(kind, p.compute, p.mesh, topology, rects_supported);
    let hashes: String = p
        .stages
        .iter()
        .map(|s| s.shader.hash.as_str())
        .collect::<Vec<_>>()
        .join(",");
    tracing::warn!(
        seen = n,
        reason,
        kind,
        stride,
        max,
        has_count,
        topology,
        compute = p.compute,
        mesh = p.mesh,
        pipeline = %p.name,
        hashes = %hashes,
        "indirect: dropped on pipeline/kind mismatch (BNT-057)"
    );
}

#[cfg(test)]
mod indirect_guard_tests {
    use super::*;

    #[test]
    fn indirect_guard_clamps_impossible_batch_cull_and_oob_counts_preserving_valid_records() {
        assert!(parse_indirect_guard_env(None));
        assert!(parse_indirect_guard_env(Some("1")));
        assert!(!parse_indirect_guard_env(Some("0")));
        assert!(!parse_indirect_guard_env(Some("off")));

        // Valid single record with padded stride (12B Dispatch record in 12B tail, stride 32).
        assert_eq!(clamp_indirect_max_count(true, 2, 1, 32, 12, false), (1, false));
        // Valid 64-record draw batch fitting in 64 * 16 = 1024 bytes.
        assert_eq!(clamp_indirect_max_count(true, 0, 64, 16, 1024, false), (64, false));
        // OOB count (100 records asked, only 4 fit in 64 bytes of stride 16) -> clamped to 4!
        assert_eq!(clamp_indirect_max_count(true, 0, 100, 16, 64, false), (4, true));
        // Impossible batch-cull count (u32::MAX with huge buffer) -> clamped to 65,535!
        assert_eq!(
            clamp_indirect_max_count(true, 10, u32::MAX, 12, 1 << 30, true),
            (MAX_BATCH_CULL_INDIRECT_COUNT, true)
        );
        // Zero stride or sub-record buffer drops cleanly to 0.
        assert_eq!(clamp_indirect_max_count(true, 0, 4, 0, 1024, false), (0, true));
        assert_eq!(clamp_indirect_max_count(true, 1, 1, 20, 8, false), (0, true));
        // Kill-switch (`LARP_INDIRECT_GUARD=0`) passes through untouched.
        assert_eq!(clamp_indirect_max_count(false, 10, u32::MAX, 12, 16, true), (u32::MAX, false));
    }

    #[test]
    fn packed_indirect_flags_roundtrip_all_bits_and_pass_hoist_modes() {
        for mode in [
            PassHoistMode::Off,
            PassHoistMode::Legacy,
            PassHoistMode::MultiRun,
            PassHoistMode::PrePass,
        ] {
            for bit in 0u32..12 {
                let b = |i: u32| i == bit;
                let flags = pack_indirect_flags(
                    b(0), b(1), b(2), b(3), b(4), b(5),
                    b(6), b(7), b(8), b(9), b(10), b(11),
                    mode,
                );
                assert_ne!(flags & IND_FLAG_INIT, 0);
                assert_eq!((flags & IND_FLAG_GUARD) != 0, b(0));
                assert_eq!((flags & IND_FLAG_MDEI) != 0, b(1));
                assert_eq!((flags & IND_FLAG_MDEI_COMPUTE) != 0, b(2));
                assert_eq!((flags & IND_FLAG_MDEI_QUAD_WHOLE) != 0, b(3));
                assert_eq!((flags & IND_FLAG_MDEI_QUAD_PIXELS) != 0, b(4));
                assert_eq!((flags & IND_FLAG_MDEI_SCOPED_HAZARD) != 0, b(5));
                assert_eq!((flags & IND_FLAG_AMD_MESH_MDEI) != 0, b(6));
                assert_eq!((flags & IND_FLAG_EXPOSURE_WAIT) != 0, b(7));
                assert_eq!((flags & IND_FLAG_PRECISE_GFX_UAV) != 0, b(8));
                assert_eq!((flags & IND_FLAG_CULL_WAIT_CHAIN) != 0, b(9));
                assert_eq!((flags & IND_FLAG_DAG_ELIDE) != 0, b(10));
                assert_eq!((flags & IND_FLAG_INFINITE_GPU_TINY) != 0, b(11));
                let expected_mode = if b(1) { mode } else { PassHoistMode::Off };
                assert_eq!(unpack_pass_hoist_mode(flags), expected_mode);
            }
        }
        let all_on = pack_indirect_flags(
            true, true, true, true, true, true,
            true, true, true, true, true, true,
            PassHoistMode::PrePass,
        );
        assert_eq!(unpack_pass_hoist_mode(all_on), PassHoistMode::PrePass);
        assert_ne!(all_on & IND_FLAG_INIT, 0);
        let all_off = pack_indirect_flags(
            false, false, false, false, false, false,
            false, false, false, false, false, false,
            PassHoistMode::PrePass,
        );
        assert_eq!(all_off, IND_FLAG_INIT);
        assert_eq!(unpack_pass_hoist_mode(all_off), PassHoistMode::Off);
    }

    #[test]
    fn exposure_sums_swar_matches_eq_ignore_ascii_case_exhaustively() {
        const TARGET: &str = "214cae4f6e1ef745";
        for s in [
            "214cae4f6e1ef745",
            "214CAE4F6E1EF745",
            "214CaE4f6E1eF745",
            "214cAe4F6e1Ef745",
            "214cae4f6e1ef74",
            "214cae4f6e1ef7450",
            "",
            "0000000000000000",
            "314cae4f6e1ef745",
            "214cae4f6e1ef744",
            "214dae4f6e1ef745",
            "214cae4f6e1ef746",
        ] {
            assert_eq!(
                is_exposure_sums_hash(s),
                s.eq_ignore_ascii_case(TARGET),
                "mismatch for {s:?}"
            );
        }
        // Check single-byte mutations across all 16 positions and full ASCII range
        // (including control chars `byte ^ 0x20` that naive `| 0x20` would mis-accept).
        let base = TARGET.as_bytes();
        for pos in 0..16 {
            for b in 0u8..=127u8 {
                let mut buf = [0u8; 16];
                buf.copy_from_slice(base);
                buf[pos] = b;
                let s = std::str::from_utf8(&buf).unwrap();
                assert_eq!(
                    is_exposure_sums_hash(s),
                    s.eq_ignore_ascii_case(TARGET),
                    "mismatch at pos={pos} byte={b:#04x} ({s:?})"
                );
            }
        }
    }

    #[test]
    fn indirect_mismatch_reason_classifies_all_kinds() {
        assert_eq!(indirect_mismatch_reason(0, true, false, 4, false), "draw_with_compute_pipe");
        assert_eq!(indirect_mismatch_reason(1, false, true, 4, false), "draw_with_mesh_pipe");
        assert_eq!(indirect_mismatch_reason(0, false, false, RECTANGLES, false), "rect_without_rect_mode");
        assert_eq!(indirect_mismatch_reason(10, true, false, 4, false), "mesh_with_compute_pipe");
        assert_eq!(indirect_mismatch_reason(10, false, false, 4, false), "mesh_with_non_mesh_pipe");
        assert_eq!(indirect_mismatch_reason(MESH_X, false, false, 4, false), "mesh_with_non_mesh_pipe");
        assert_eq!(indirect_mismatch_reason(2, false, true, 4, false), "dispatch_with_non_compute_pipe");
        assert_eq!(indirect_mismatch_reason(99, false, false, 4, false), "unknown_indirect_kind");
    }

    #[test]
    fn cull_guard_skip_when_max_within_batch_cull_limit_is_exact() {
        for max in [0u32, 1, 64, 65_534, 65_535, 65_536, 262_144, 262_145, u32::MAX] {
            for args_left in [0u64, 12, 16, 12 * 100, 12 * 65_535, 12 * 262_144, 1 << 30] {
                for is_cull in [false, true] {
                    let exact = clamp_indirect_max_count(true, 2, max, 12, args_left, is_cull);
                    let fast_cull = max > MAX_BATCH_CULL_INDIRECT_COUNT && is_cull;
                    let fast = clamp_indirect_max_count(true, 2, max, 12, args_left, fast_cull);
                    assert_eq!(fast, exact, "max={max} args_left={args_left} is_cull={is_cull}");
                }
            }
        }
    }

    #[test]
    fn bnt080_expanded_indirect_quad_choice_never_mismatches() {
        assert_eq!(
            choose_expanded_indirect_quad(true, true),
            ExpandedQuadChoice::UseVariant
        );
        assert_eq!(
            choose_expanded_indirect_quad(true, false),
            ExpandedQuadChoice::KeepBase
        );
        assert_eq!(
            choose_expanded_indirect_quad(false, false),
            ExpandedQuadChoice::Drop
        );
        assert_eq!(
            choose_expanded_indirect_quad(false, true),
            ExpandedQuadChoice::Drop
        );
    }
}
