//! Submission-wide and intra-list Enhanced Barrier / RenderGraph synthesis pass
//! (`LARP_BARRIER_GRAPH=1|0`, default ON; `V4-E4`).
//!
//! GNU GPL v3 §7(b) attribution notices (GPL-3.0-or-later):
//! - Built on top of ButterCream's `barriers.rs` (`ListBarrierTracker`, `W10A-1`/`W10A-2`
//!   `ElideRar` + `merge_access`, `C8-1` `372fa7e` alias-clear batching) and Atlas Loom
//!   (`barriers/loom.rs`, GPL-3.0-or-later).
//!
//! # Live `ngfx` motivation (Wave D `9e58ef7`, RTX 3080 Ti GA102, `21.90 ms`)
//! - `fe__cycles_stalled_cmd_wfi_queue_sync = 38.16%` (`8.36 ms`), `SM = 16.96%`,
//!   `go_idle = 514`, `PSbar = 82`, `subchsw = 301`, `async = 6.38%`.
//! - `1,348` zero-draw/zero-dispatch regimes hold `3.56 ms` of WFI; `draws: vertex`
//!   (`2.63 ms`, `93.3%` WFI), `compute` (`2.53 ms`, `20.3%` WFI), `draws: mesh`
//!   (`2.48 ms`, `70.8%` WFI), `list_start` (`0.31 ms`, `76.6%` WFI, `93.0%` SM idle),
//!   and `layer:*` (`0.64 ms`, `42 go_idle`, led by RT structure builds `0.24 ms` /
//!   `22 go_idle`, position copies `0.12 ms` / `5 go_idle`, and RT copies `0.11 ms` /
//!   `3 go_idle`).
//!
//! # What this pass does (zero heap allocation per frame on steady-state reuse)
//! 1. **In-place batch optimization ([`optimize_batch`]):**
//!    - Replaces allocating `deep::subsume` with in-place global barrier subsumption and
//!      zero-false-dependency merging (identical syncs, shared `(sync[0], access[0])`,
//!      or shared `(sync[1], access[1])` when [`Global::global_takes`] holds).
//!    - Guards against the NVIDIA `SYNC_COPY` + `ACCESS_COMMON` no-access driver quirk
//!      (`barriers::COPY_SOURCE_WAIT`): never lets a non-`FULL` global carrying
//!      `ACCESS_COMMON` subsume or absorb a barrier naming `SYNC_COPY` after.
//!    - Elides pure read-after-read (RAR) buffer and same-layout non-discard texture
//!      barriers while preserving all RAW, WAW, and WAR barriers (NEVER rewriting WAR
//!      accesses to `ACCESS_NO_ACCESS`; `LARP_WAR_NO_ACCESS` stays strictly default OFF).
//!    - Drops scoped buffer barriers strictly dominated by a concurrent global barrier in
//!      the same batch, and merges same-resource buffer barriers with zero false
//!      dependencies.
//!    - Tightens strictly wider `SYNC_ALL` / umbrella sync masks on concrete,
//!      single-purpose texture layouts only (never `LAYOUT_UNDEFINED`, `LAYOUT_COMMON`,
//!      `LAYOUT_GENERIC_READ`, `DIRECT_*_COMMON/GENERIC_READ`, `COMPUTE_*_COMMON/GENERIC_READ`,
//!      `SYNC_SPLIT`, `SYNC_NONE`, or `ACCESS_NO_ACCESS`).
//! 2. **Cross-call / cross-batch coalescing ([`try_merge_slices`], [`coalesce_arena`],
//!    [`record_batches`]):**
//!    - Allows `loom::Pending` to absorb consecutive zero-work barrier calls on disjoint
//!      subresources of the same texture, on mergeable same-subresource texture chains
//!      (`L->L->L`, `L->L->M`, `A->B->B`, and single-access `A->B->C`), and on same-resource
//!      non-split buffers instead of flushing into separate `ID3D12GraphicsCommandList7::Barrier`
//!      calls.
//!    - Coalesces consecutive batches inside `BarrierArena::to_batches` and across folded
//!      barrier-only title lists via [`record_batches`] using TLS scratch buffers.
//! 3. **Alias-safe `SYNC_SPLIT` hoisting helpers ([`can_split_across`], [`hoist_split_pair`]):**
//!    - Uses `discard_zero::{Span, meet}` (respecting `committed_span` and `pooled_span`
//!      without re-introducing slab-wide `apply_side_effects_after` splits from pre-`372fa7e`).
//! 4. **RTAS / `SYNC_RAYTRACING` narrowing & `BeginRenderPass` scaffolding:**
//!    - [`narrow_rtas_sync`] is wired directly into `rtpar::post_global` and `rtpar::settled_global`,
//!      replacing unnecessary `SYNC_ALL` RTAS handoff drains with exact `SYNC_BUILD_RTAS` /
//!      `SYNC_COPY_RTAS` / `SYNC_RAYTRACING` scopes while preserving Wave B (`4dae749`)
//!      compute-list `SYNC_RAYTRACING` invariants.
//!    - [`begin_render_pass_if_supported`] / [`end_render_pass_if_active`] are strictly gated
//!      on `render_passes_tier >= 1` (guaranteed no-op on RTX 3080 Ti `render_passes_tier == 0`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicI8, AtomicU8, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_SYNC_RESOLVE, D3D12_RENDER_PASS_DEPTH_STENCIL_DESC, D3D12_RENDER_PASS_FLAGS,
    D3D12_RENDER_PASS_RENDER_TARGET_DESC, ID3D12GraphicsCommandList4, ID3D12GraphicsCommandList7,
};
use windows::core::Interface;
use larp_rendergraph as rg;

pub(crate) use super::discard_zero::Span;
use super::discard_zero::meet;
use super::{
    ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE,
    ACCESS_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_INDEX_BUFFER,
    ACCESS_INDIRECT_ARGUMENT, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, ACCESS_RESOLVE_DEST,
    ACCESS_RESOLVE_SOURCE, ACCESS_RTAS_READ, ACCESS_RTAS_WRITE, ACCESS_SHADER_RESOURCE,
    ACCESS_SHADING_RATE_SOURCE, ACCESS_UNORDERED_ACCESS, ACCESS_VERTEX_BUFFER, Batch, Buffer, FULL,
    Global, LAYOUT_COMMON, LAYOUT_COMPUTE_COMMON, LAYOUT_COMPUTE_COPY_DEST,
    LAYOUT_COMPUTE_COPY_SOURCE, LAYOUT_COMPUTE_GENERIC_READ, LAYOUT_COMPUTE_SHADER_RESOURCE,
    LAYOUT_COMPUTE_UNORDERED_ACCESS, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE,
    LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_COMMON,
    LAYOUT_DIRECT_COPY_DEST, LAYOUT_DIRECT_COPY_SOURCE, LAYOUT_DIRECT_GENERIC_READ,
    LAYOUT_DIRECT_SHADER_RESOURCE, LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ,
    LAYOUT_RENDER_TARGET, LAYOUT_RESOLVE_DEST, LAYOUT_RESOLVE_SOURCE, LAYOUT_SHADER_RESOURCE,
    LAYOUT_SHADING_RATE_SOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, SYNC_ALL,
    SYNC_ALL_SHADING, SYNC_BUILD_RTAS, SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING, SYNC_COPY,
    SYNC_COPY_RTAS, SYNC_DEPTH_STENCIL, SYNC_DRAW, SYNC_EXECUTE_INDIRECT, SYNC_INDEX_INPUT,
    SYNC_NONE, SYNC_NON_PIXEL_SHADING, SYNC_PIXEL_SHADING, SYNC_RAYTRACING, SYNC_RENDER_TARGET,
    SYNC_SPLIT, SYNC_VERTEX_SHADING, TEX_READ_ONLY_ACCESS, Texture, WHOLE, access_covers,
    buffer_subsumed_by, expand_sync, global_subsumed_by, is_buffer_readonly_access, merge_access,
    range_covers, sub_ranges_overlap, sync_covers,
};

const SYNC_RESOLVE: u32 = 0x400;
const _: () = assert!(SYNC_RESOLVE == D3D12_BARRIER_SYNC_RESOLVE.0 as u32);

/// Pure graphics-only consumer stages eligible for `SYNC_SPLIT` across compute dispatches.
pub(super) const SPLIT_GFX_ONLY_AFTER: u32 = SYNC_DRAW
    | SYNC_INDEX_INPUT
    | SYNC_VERTEX_SHADING
    | SYNC_PIXEL_SHADING
    | SYNC_DEPTH_STENCIL
    | SYNC_RENDER_TARGET;

/// True when a texture barrier's `sync[1]` is eligible for `SYNC_SPLIT`.
///
/// Always accepts pure graphics-only consumer stages (`SPLIT_GFX_ONLY_AFTER`).
/// When `allow_rt_dsv_all_shading` is `true` (provably non-texture-reading work such as
/// zero-draw `record_batches` preludes, buffer-only `clamp_before` indirect-clamp
/// dispatches, or non-reading barrier merge flushes whose compute-visible End halves
/// always close before the next real compute `Dispatch`), also accepts concrete
/// `RENDER_TARGET` / `DEPTH_STENCIL_WRITE` -> SRV/read-only transitions with
/// `SYNC_ALL_SHADING` / `SYNC_NON_PIXEL_SHADING` (never `SYNC_ALL`, `SYNC_SPLIT`,
/// `SYNC_COPY`, `SYNC_RAYTRACING`, or `SYNC_EXECUTE_INDIRECT`).
#[inline(always)]
pub(super) const fn split_after_allowed(t: &Texture, allow_rt_dsv_all_shading: bool) -> bool {
    let s1 = t.sync[1];
    if s1 == SYNC_NONE || s1 == SYNC_SPLIT || (s1 & SYNC_ALL) != 0 {
        return false;
    }
    if (s1 & !SPLIT_GFX_ONLY_AFTER) == 0 {
        return true;
    }
    if !allow_rt_dsv_all_shading {
        return false;
    }
    const SPLIT_SHADING_AFTER: u32 =
        SPLIT_GFX_ONLY_AFTER | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
    let rt_dsv_producer = (t.layout[0] == LAYOUT_RENDER_TARGET
        && t.sync[0] == SYNC_RENDER_TARGET
        && t.access[0] == ACCESS_RENDER_TARGET)
        || (t.layout[0] == LAYOUT_DEPTH_STENCIL_WRITE
            && t.sync[0] == SYNC_DEPTH_STENCIL
            && t.access[0] != ACCESS_COMMON
            && t.access[0] != ACCESS_NO_ACCESS
            && (t.access[0] & !(ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ)) == 0);
    let is_gen_read = matches!(t.layout[1], LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ);
    let srv_layout = is_gen_read
        || matches!(t.layout[1], LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE);
    let allowed_srv_access = ACCESS_SHADER_RESOURCE
        | ACCESS_DEPTH_STENCIL_READ
        | if is_gen_read { ACCESS_COPY_SOURCE } else { 0 };
    let srv_consumer = srv_layout
        && t.access[1] != ACCESS_COMMON
        && t.access[1] != ACCESS_NO_ACCESS
        && (t.access[1] & !allowed_srv_access) == 0;
    let allowed_after_sync = SPLIT_SHADING_AFTER
        | if is_gen_read && (t.access[1] & ACCESS_COPY_SOURCE) != 0 {
            SYNC_COPY
        } else {
            0
        };
    let copy_consumer = (matches!(t.layout[1], LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE)
        && t.access[1] == ACCESS_COPY_SOURCE
        && s1 == SYNC_COPY)
        || (matches!(t.layout[1], LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST)
            && t.access[1] == ACCESS_COPY_DEST
            && s1 == SYNC_COPY);
    rt_dsv_producer && ((srv_consumer && (s1 & !allowed_after_sync) == 0) || copy_consumer)
}

/// Stage-complete writer sync scope persisted across list boundaries for exclusive-write
/// layouts (`RENDER_TARGET`, `DEPTH_STENCIL_WRITE`, `COPY_DEST`, `RESOLVE_DEST`, and
/// `UNORDERED_ACCESS`). Single-stage layouts keep their exact stage; `UNORDERED_ACCESS`
/// retains all UAV-capable writer stages so an intervening list's PS/CS/RT/ClearUAV write
/// can never be under-synced while still narrowing away blanket `SYNC_ALL`.
#[inline(always)]
const fn cross_list_safe_write_sync(
    layout: u32,
    sync_after: u32,
    is_compute: bool,
    rt_active: bool,
) -> u32 {
    let rt = if rt_active { SYNC_RAYTRACING } else { 0 };
    match layout {
        LAYOUT_RENDER_TARGET => SYNC_RENDER_TARGET,
        LAYOUT_DEPTH_STENCIL_WRITE => SYNC_DEPTH_STENCIL,
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => SYNC_COPY,
        LAYOUT_RESOLVE_DEST => SYNC_RESOLVE,
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS => {
            if is_compute {
                SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV | rt
            } else {
                // `SYNC_ALL_SHADING` already expands to include `SYNC_RAYTRACING`.
                SYNC_ALL_SHADING | SYNC_CLEAR_UAV
            }
        }
        LAYOUT_COMPUTE_UNORDERED_ACCESS => SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV | rt,
        _ => sync_after,
    }
}

/// Concrete exclusive-write access bitmask for `observe_inline_textures`, resolving
/// `ACCESS_COMMON` on single-purpose write layouts while rejecting non-write layouts.
#[inline(always)]
const fn cross_list_concrete_write_access(layout: u32, access_after: u32) -> Option<u32> {
    match layout {
        LAYOUT_RENDER_TARGET => Some(ACCESS_RENDER_TARGET),
        LAYOUT_DEPTH_STENCIL_WRITE => {
            if access_after == ACCESS_COMMON || access_after == ACCESS_NO_ACCESS {
                Some(ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ)
            } else if (access_after & ACCESS_DEPTH_STENCIL_WRITE) != 0
                && (access_after & !(ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ)) == 0
            {
                Some(access_after)
            } else {
                None
            }
        }
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => {
            Some(ACCESS_COPY_DEST)
        }
        LAYOUT_RESOLVE_DEST => Some(ACCESS_RESOLVE_DEST),
        LAYOUT_UNORDERED_ACCESS
        | LAYOUT_DIRECT_UNORDERED_ACCESS
        | LAYOUT_COMPUTE_UNORDERED_ACCESS => {
            if access_after == ACCESS_COMMON || access_after == ACCESS_UNORDERED_ACCESS {
                Some(ACCESS_UNORDERED_ACCESS)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_env_default_on(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether `LARP_BARRIER_GRAPH` is enabled (default ON; `0`/`off`/`false`/`no` disables).
/// Cached in an `AtomicU8` (`0` = uninit, `1` = off, `2` = on) for a single relaxed load.
#[inline(always)]
pub(crate) fn on() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = parse_env_default_on(std::env::var("LARP_BARRIER_GRAPH").ok().as_deref());
            tracing::info!(
                on,
                "barriers: RenderGraph coalescing & narrowing pass (LARP_BARRIER_GRAPH)"
            );
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Pure hardware-capability gate for RenderGraph `SYNC_SPLIT` hoisting (`NS3-3.2`;
/// `LARP_RENDER_GRAPH_SPLIT` retired baked-ON in `NS3-4.4`).
///
/// Enabled ONLY on multi-queue modern GPUs (`!one_queue && !legacy_no_mesh &&
/// !pre_turing_nv`) — automatically disabled on Maxwell (`970M`), Pascal
/// (`GTX 1080`), Polaris, RDNA1, and `LARP_ONE_QUEUE=1` where legacy-emulated
/// `SYNC_SPLIT` stalls (`+7.9 ms/f`) or hangs (`0x887A0006`).
#[inline]
pub(super) const fn render_graph_split_allowed_for_hw(
    one_queue: bool,
    legacy_no_mesh: bool,
    pre_turing_nv: bool,
) -> bool {
    !one_queue && !legacy_no_mesh && !pre_turing_nv
}

/// Whether RenderGraph alias-aware `SYNC_SPLIT` hoisting is enabled (baked ON on
/// modern multi-queue GPUs; auto-OFF on single-queue / pre-Turing / `!mesh`
/// `LegacyCompat` GPUs; `LARP_RENDER_GRAPH_SPLIT` retired in `NS3-4.4`).
/// Gates [`can_split_across`] and [`hoist_split_pair`] in `loom.rs` / `barriers.rs`
/// (`V5-D3` / `NS3-3.2`).
#[inline(always)]
pub(super) fn render_graph_split_on() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> (bool, bool) {
        let Some(host) = crate::host::host_if_initialized() else {
            // Unit tests / pre-device probe: default ON without freezing before GPU detection.
            return (true, false);
        };
        let one_queue = crate::queues::for_kind(2) == crate::queues::GRAPHICS;
        let legacy_no_mesh = !crate::hostcaps::of(&host.device).mesh;
        let pre_turing_nv =
            host.is_nvidia() && host.device_id().is_some_and(|id| !crate::vendor::rtx(id));
        let on = render_graph_split_allowed_for_hw(one_queue, legacy_no_mesh, pre_turing_nv);
        tracing::info!(
            on,
            one_queue,
            legacy_no_mesh,
            pre_turing_nv,
            "barriers: RenderGraph alias-safe SYNC_SPLIT hoisting"
        );
        (on, true)
    }
    let (on, cache) = init();
    if cache {
        STATE.store(if on { 2 } else { 1 }, Relaxed);
    }
    on
}

/// Whether RenderGraph async-compute overlap classification is enabled (baked ON;
/// honors `LARP_ASYNC_COMPUTE=0` as the global parent kill-switch;
/// `LARP_RG_ASYNC_OVERLAP` retired in `NS3-4.4`).
/// Enables dependency-driven async-compute overlap window classification & pass
/// clustering in `RenderGraphDag`, solving legacy per-dispatch fence ping-pong with
/// single-fence contiguous windows.
#[inline(always)]
pub(crate) fn rg_async_overlap_on() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    #[inline(never)]
    fn init() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let ac_on = parse_env_default_on(std::env::var("LARP_ASYNC_COMPUTE").ok().as_deref());
            tracing::info!(
                on = ac_on,
                "barriers: RenderGraph async-compute overlap classifier (LARP_ASYNC_COMPUTE, FN2-GFX.2)"
            );
            ac_on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

// ---- Telemetry (flushed every 30 s by `loom::second`) -----------------------

pub(super) const C_GLOBALS_MERGED: usize = 0;
pub(super) const C_BUFFERS_MERGED: usize = 1;
pub(super) const C_BUFFERS_RAR: usize = 2;
pub(super) const C_BUFFERS_DOMINATED: usize = 3;
pub(super) const C_TEXTURES_MERGED: usize = 4;
pub(super) const C_TEXTURES_RAR: usize = 5;
pub(super) const C_TEXTURES_NARROWED: usize = 6;
pub(super) const C_PENDING_MERGES: usize = 7;
pub(super) const C_SPLITS_KEPT: usize = 8;
pub(super) const C_SPLITS_MERGED_FLUSH: usize = 9;
pub(super) const C_BATCHES_SAVED: usize = 10;
pub(super) const C_RG_SPLITS_HOISTED: usize = 11;
pub(super) const C_RG_SPLITS_BLOCKED: usize = 12;
pub(super) const C_RG_OVERWRITE_PROVEN: usize = 13;
pub(super) const C_RG_CROSS_LIST_NARROWED: usize = 14;
pub(super) const C_RG_ASYNC_WINDOWS: usize = 15;
pub(super) const C_RG_ASYNC_PASSES: usize = 16;
pub(super) const C_RG_SUBCHSW_SAVED: usize = 17;
pub(super) const C_RG_ASYNC_PLANNED_WINDOWS: usize = 18;
pub(super) const C_RG_ASYNC_ROUTED: usize = 19;
pub(super) const C_RG_ASYNC_SAVED_WAITS: usize = 20;
pub(super) const C_RG_ASYNC_FB_DIRECT_LIST: usize = 21;
pub(super) const C_RG_ASYNC_FB_ONE_QUEUE: usize = 22;
pub(super) const C_RG_ASYNC_FB_NO_COMPUTE_Q: usize = 23;
pub(super) const C_RG_ASYNC_FB_OWN_OR_SYNC: usize = 24;
pub(super) const C_RG_ASYNC_FB_CONFLICT: usize = 25;
pub(super) const C_RG_ASYNC_FB_FENCE_AMORT: usize = 26;
pub(super) const C_RG_ASYNC_FB_RT_OR_JOB: usize = 27;
pub(super) const C_RG_ASYNC_FB_EMPTY_DAG: usize = 28;
pub(super) const C_RG_ASYNC_FB_NO_COMPUTE_PASSES: usize = 29;
pub(super) const C_RG_OVERWRITE_DRAWS: usize = 30;
pub(super) const C_RG_PASS_GRAPH_PASSES: usize = 31;
pub(super) const C_RG_OVERWRITE_CANDIDATES: usize = 32;
pub(super) const C_RG_OVERWRITE_HITS: usize = 33;
pub(super) const C_RG_ALIAS_CLEARS_ELIDED: usize = 34;
pub(super) const C_RG_ASYNC_PARTIAL_WINDOWS: usize = 35;
pub(super) const C_RG_RG_VERIFIED_WINDOWS: usize = 36;
pub(super) const C_RG_ALIAS_VRAM_SAVED_BYTES: usize = 37;
pub(super) const C_RG_DISCARD_ACQS: usize = 38;
pub(super) const C_RG_DISCARD_SKIP_TAINTED: usize = 39;
pub(super) const C_RG_DISCARD_TAINT_ACQ: usize = 40;
pub(super) const C_RG_DISCARD_TAINT_BAR: usize = 41;
pub(super) const C_RG_DISCARD_TAINT_ALL: usize = 42;
pub(super) const C_RG_DISCARD_TAINT_RES: usize = 43;
pub(super) const C_RG_DAG_CLEARS_SKIPPED: usize = 44;
pub(super) const C_RG_SCHEDULES_EXECUTED: usize = 45;
pub(super) const C_RG_BRIDGE_LISTS_EMITTED: usize = 46;
pub(super) const C_RG_SYNC_SPLITS_EMITTED: usize = 47;
pub(super) const C_RG_ASYNC_WINDOWS_EXECUTED: usize = 48;
pub(super) const C_RG_DIRECT_SUMMARIES_FED: usize = 49;
pub(super) const C_RG_BRIDGE_LAYOUT_RECONCILED: usize = 50;
pub(super) const C_RG_ASYNC_CFB_DISCARD: usize = 51;
pub(super) const C_RG_ASYNC_CFB_EMPTY: usize = 52;
pub(super) const C_RG_ASYNC_CFB_UNKNOWN_SPAN: usize = 53;
pub(super) const C_RG_ASYNC_CFB_HAZ_TITLE_VA: usize = 54;
pub(super) const C_RG_ASYNC_CFB_HAZ_UNSPANNED: usize = 55;
pub(super) const C_RG_ASYNC_CFB_HAZ_REAL: usize = 56;
pub(super) const C_RG_ASYNC_CFB_RG_ZERO: usize = 57;
pub(super) const C_RG_ASYNC_CFB_TRIM: usize = 58;
const COUNTERS: usize = 59;

/// Stage-0 telemetry proving `larp_rendergraph::CompiledSchedule` is executed
/// live rather than discarded (`NS3-3.2`).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScheduleStage0Counters {
    pub rg_schedules_executed: u64,
    pub rg_bridge_lists_emitted: u64,
    pub rg_sync_splits_emitted: u64,
    pub rg_async_windows_executed: u64,
}

/// Reads cumulative RenderGraph schedule-execution Stage-0 counters.
#[cfg(test)]
#[inline]
pub fn schedule_stage0_counters() -> ScheduleStage0Counters {
    ScheduleStage0Counters {
        rg_schedules_executed: C[C_RG_SCHEDULES_EXECUTED].load(Relaxed),
        rg_bridge_lists_emitted: C[C_RG_BRIDGE_LISTS_EMITTED].load(Relaxed),
        rg_sync_splits_emitted: C[C_RG_SYNC_SPLITS_EMITTED].load(Relaxed),
        rg_async_windows_executed: C[C_RG_ASYNC_WINDOWS_EXECUTED].load(Relaxed),
    }
}

/// Consumes emitted 64-byte [`larp_d3d12_exec::PassSummary`] headers from
/// `DirectSegmentedRecorder` (`NS3-3.1`/`NS3-3.2`), tracking cross-segment
/// summary flow with zero locks or allocations.
///
/// NOTE: Does NOT increment `C_RG_ASYNC_WINDOWS_EXECUTED` — verified async compute
/// execution is counted exclusively in [`plan_submission_async_overlap`] so compute
/// submissions are never double-counted (nor falsely counted on `one_queue`).
#[inline]
pub(crate) fn note_direct_recorder_summaries(summaries: &[larp_d3d12_exec::PassSummary]) {
    if summaries.is_empty() || !on() {
        return;
    }
    count(C_RG_DIRECT_SUMMARIES_FED, summaries.len() as u64);
}

#[inline(always)]
pub(super) fn note_dag_clear_skipped() {
    count(C_RG_DAG_CLEARS_SKIPPED, 1);
}

/// Snapshot of RenderGraph async-compute & barrier Stage-0 counters (`FN2-GFX.2`).
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AsyncStage0Counters {
    pub rg_async_windows_found: u64,
    pub rg_async_passes_routed: u64,
    pub rg_sync_splits: u64,
    pub rg_subchsw_saved: u64,
}

/// Reads current cumulative Stage-0 counters without clearing them.
#[cfg(test)]
#[inline]
pub fn async_stage0_counters() -> AsyncStage0Counters {
    AsyncStage0Counters {
        rg_async_windows_found: C[C_RG_ASYNC_WINDOWS].load(Relaxed),
        rg_async_passes_routed: C[C_RG_ASYNC_ROUTED].load(Relaxed),
        rg_sync_splits: C[C_RG_SPLITS_HOISTED].load(Relaxed),
        rg_subchsw_saved: C[C_RG_SUBCHSW_SAVED].load(Relaxed),
    }
}

static C: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

#[inline(always)]
pub(super) fn count(idx: usize, n: u64) {
    if n != 0 {
        C[idx].fetch_add(n, Relaxed);
    }
}

/// Per-call optimization deltas returned by [`optimize_batch`].
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(super) struct OptStats {
    pub(super) globals_reduced: u32,
    pub(super) buffers_reduced: u32,
    pub(super) buffers_rar: u32,
    pub(super) buffers_dominated: u32,
    pub(super) textures_reduced: u32,
    pub(super) textures_rar: u32,
    pub(super) textures_narrowed: u32,
}

impl OptStats {
    #[inline]
    fn record(self) {
        count(C_GLOBALS_MERGED, u64::from(self.globals_reduced));
        count(C_BUFFERS_MERGED, u64::from(self.buffers_reduced));
        count(C_BUFFERS_RAR, u64::from(self.buffers_rar));
        count(C_BUFFERS_DOMINATED, u64::from(self.buffers_dominated));
        count(C_TEXTURES_MERGED, u64::from(self.textures_reduced));
        count(C_TEXTURES_RAR, u64::from(self.textures_rar));
        count(C_TEXTURES_NARROWED, u64::from(self.textures_narrowed));
    }
}

/// Periodic 30 s summary invoked from `loom::second`.
pub(super) fn report(frames: f64) {
    let f = frames.max(1.0);
    let async_on = rg_async_overlap_on();
    if !on() {
        if async_on {
            let mut avals = [0.0f64; 12];
            let mut asum = 0.0f64;
            for (dst, idx) in avals.iter_mut().zip(C_RG_ASYNC_PLANNED_WINDOWS..=C_RG_ASYNC_FB_NO_COMPUTE_PASSES) {
                let v = C[idx].swap(0, Relaxed) as f64 / f;
                *dst = v;
                asum += v;
            }
            if asum > 0.0 {
                tracing::info!(
                    planned_windows = format_args!("{:.1}", avals[0]),
                    routed_async = format_args!("{:.1}", avals[1]),
                    saved_waits = format_args!("{:.1}", avals[2]),
                    fallback_reasons = format_args!(
                        "direct_list_type={:.1},one_queue={:.1},no_compute_q={:.1},own_or_sync={:.1},conflict={:.1},fence_amort={:.1},rt_or_job={:.1},empty_dag={:.1},no_compute_passes={:.1}",
                        avals[3], avals[4], avals[5], avals[6], avals[7], avals[8], avals[9], avals[10], avals[11]
                    ),
                    "barriers: async-compute overlap per frame over the last 30 s"
                );
            }
        }
        return;
    }
    let mut vals = [0.0f64; COUNTERS];
    let mut total = 0.0f64;
    for i in 0..COUNTERS {
        let v = C[i].swap(0, Relaxed) as f64 / f;
        vals[i] = v;
        total += v;
    }
    if total == 0.0 {
        return;
    }
    if async_on || vals[C_RG_ASYNC_PLANNED_WINDOWS..=C_RG_ASYNC_FB_NO_COMPUTE_PASSES].iter().any(|&v| v > 0.0) {
        tracing::info!(
            planned_windows = format_args!("{:.1}", vals[C_RG_ASYNC_PLANNED_WINDOWS]),
            routed_async = format_args!("{:.1}", vals[C_RG_ASYNC_ROUTED]),
            saved_waits = format_args!("{:.1}", vals[C_RG_ASYNC_SAVED_WAITS]),
            fallback_reasons = format_args!(
                "direct_list_type={:.1},one_queue={:.1},no_compute_q={:.1},own_or_sync={:.1},conflict={:.1},fence_amort={:.1},rt_or_job={:.1},empty_dag={:.1},no_compute_passes={:.1}",
                vals[C_RG_ASYNC_FB_DIRECT_LIST],
                vals[C_RG_ASYNC_FB_ONE_QUEUE],
                vals[C_RG_ASYNC_FB_NO_COMPUTE_Q],
                vals[C_RG_ASYNC_FB_OWN_OR_SYNC],
                vals[C_RG_ASYNC_FB_CONFLICT],
                vals[C_RG_ASYNC_FB_FENCE_AMORT],
                vals[C_RG_ASYNC_FB_RT_OR_JOB],
                vals[C_RG_ASYNC_FB_EMPTY_DAG],
                vals[C_RG_ASYNC_FB_NO_COMPUTE_PASSES]
            ),
            conflict_breakdown = format_args!(
                "discard={:.1},empty={:.1},unk_span={:.1},title_va={:.1},haz_unsp={:.1},haz_real={:.1},rg_zero={:.1},trim={:.1}",
                vals[C_RG_ASYNC_CFB_DISCARD],
                vals[C_RG_ASYNC_CFB_EMPTY],
                vals[C_RG_ASYNC_CFB_UNKNOWN_SPAN],
                vals[C_RG_ASYNC_CFB_HAZ_TITLE_VA],
                vals[C_RG_ASYNC_CFB_HAZ_UNSPANNED],
                vals[C_RG_ASYNC_CFB_HAZ_REAL],
                vals[C_RG_ASYNC_CFB_RG_ZERO],
                vals[C_RG_ASYNC_CFB_TRIM]
            ),
            "barriers: async-compute overlap per frame over the last 30 s"
        );
    }
    tracing::info!(
        passes = format_args!("{:.1}", vals[C_RG_PASS_GRAPH_PASSES]),
        sync_splits = format_args!("{:.1}", vals[C_RG_SPLITS_HOISTED]),
        subchsw_saved = format_args!("{:.1}", vals[C_RG_SUBCHSW_SAVED]),
        async_windows = format_args!("{:.1}", vals[C_RG_ASYNC_WINDOWS]),
        partial_windows = format_args!("{:.1}", vals[C_RG_ASYNC_PARTIAL_WINDOWS]),
        rg_verified_windows = format_args!("{:.1}", vals[C_RG_RG_VERIFIED_WINDOWS]),
        async_routed = format_args!("{:.1}", vals[C_RG_ASYNC_ROUTED]),
        rg_async_windows_found = format_args!("{:.1}", vals[C_RG_ASYNC_WINDOWS]),
        rg_async_passes_routed = format_args!("{:.1}", vals[C_RG_ASYNC_ROUTED]),
        rg_sync_splits = format_args!("{:.1}", vals[C_RG_SPLITS_HOISTED]),
        rg_subchsw_saved = format_args!("{:.1}", vals[C_RG_SUBCHSW_SAVED]),
        rg_alias_vram_saved_kb = format_args!("{:.1}", vals[C_RG_ALIAS_VRAM_SAVED_BYTES] / 1024.0),
        overwrite_elided = format_args!("{:.1}", vals[C_RG_ALIAS_CLEARS_ELIDED]),
        overwrite_draws = format_args!("{:.1}", vals[C_RG_OVERWRITE_DRAWS]),
        overwrite_hits = format_args!("{:.1}", vals[C_RG_OVERWRITE_HITS]),
        overwrite_candidates = format_args!("{:.1}", vals[C_RG_OVERWRITE_CANDIDATES]),
        discard_acqs = format_args!("{:.1}", vals[C_RG_DISCARD_ACQS]),
        discard_skip_tainted = format_args!("{:.1}", vals[C_RG_DISCARD_SKIP_TAINTED]),
        discard_taint_acq = format_args!("{:.1}", vals[C_RG_DISCARD_TAINT_ACQ]),
        discard_taint_bar = format_args!("{:.1}", vals[C_RG_DISCARD_TAINT_BAR]),
        discard_taint_all = format_args!("{:.1}", vals[C_RG_DISCARD_TAINT_ALL]),
        discard_taint_res = format_args!("{:.1}", vals[C_RG_DISCARD_TAINT_RES]),
        dag_clears_skipped = format_args!("{:.1}", vals[C_RG_DAG_CLEARS_SKIPPED]),
        rg_schedules_executed = format_args!("{:.1}", vals[C_RG_SCHEDULES_EXECUTED]),
        rg_bridge_lists_emitted = format_args!("{:.1}", vals[C_RG_BRIDGE_LISTS_EMITTED]),
        rg_sync_splits_emitted = format_args!("{:.1}", vals[C_RG_SYNC_SPLITS_EMITTED]),
        rg_async_windows_executed = format_args!("{:.1}", vals[C_RG_ASYNC_WINDOWS_EXECUTED]),
        rg_direct_summaries_fed = format_args!("{:.1}", vals[C_RG_DIRECT_SUMMARIES_FED]),
        rg_bridge_layout_reconciled = format_args!("{:.1}", vals[C_RG_BRIDGE_LAYOUT_RECONCILED]),
        "rendergraph: passes={:.1} sync_splits={:.1} subchsw_saved={:.1} async_windows={:.1} partial_windows={:.1} async_routed={:.1} rg_verified={:.1} overwrite_elided={:.1} dag_clears_skipped={:.1} rg_async_windows_found={:.1} rg_async_passes_routed={:.1} rg_sync_splits={:.1} rg_subchsw_saved={:.1} rg_schedules_executed={:.1} rg_bridge_lists_emitted={:.1} rg_sync_splits_emitted={:.1} rg_async_windows_executed={:.1} rg_direct_summaries_fed={:.1} rg_bridge_layout_reconciled={:.1}",
        vals[C_RG_PASS_GRAPH_PASSES],
        vals[C_RG_SPLITS_HOISTED],
        vals[C_RG_SUBCHSW_SAVED],
        vals[C_RG_ASYNC_WINDOWS],
        vals[C_RG_ASYNC_PARTIAL_WINDOWS],
        vals[C_RG_ASYNC_ROUTED],
        vals[C_RG_RG_VERIFIED_WINDOWS],
        vals[C_RG_ALIAS_CLEARS_ELIDED],
        vals[C_RG_DAG_CLEARS_SKIPPED],
        vals[C_RG_ASYNC_WINDOWS],
        vals[C_RG_ASYNC_ROUTED],
        vals[C_RG_SPLITS_HOISTED],
        vals[C_RG_SUBCHSW_SAVED],
        vals[C_RG_SCHEDULES_EXECUTED],
        vals[C_RG_BRIDGE_LISTS_EMITTED],
        vals[C_RG_SYNC_SPLITS_EMITTED],
        vals[C_RG_ASYNC_WINDOWS_EXECUTED],
        vals[C_RG_DIRECT_SUMMARIES_FED],
        vals[C_RG_BRIDGE_LAYOUT_RECONCILED],
    );
    tracing::info!(
        globals_merged = format_args!("{:.1}", vals[C_GLOBALS_MERGED]),
        buffers_merged = format_args!("{:.1}", vals[C_BUFFERS_MERGED]),
        buffers_rar = format_args!("{:.1}", vals[C_BUFFERS_RAR]),
        buffers_global_dom = format_args!("{:.1}", vals[C_BUFFERS_DOMINATED]),
        textures_merged = format_args!("{:.1}", vals[C_TEXTURES_MERGED]),
        textures_rar = format_args!("{:.1}", vals[C_TEXTURES_RAR]),
        textures_narrowed = format_args!("{:.1}", vals[C_TEXTURES_NARROWED]),
        pending_merges = format_args!("{:.1}", vals[C_PENDING_MERGES]),
        splits_kept = format_args!("{:.1}", vals[C_SPLITS_KEPT]),
        splits_merged_flush = format_args!("{:.1}", vals[C_SPLITS_MERGED_FLUSH]),
        rg_splits_hoisted = format_args!("{:.1}", vals[C_RG_SPLITS_HOISTED]),
        rg_splits_blocked = format_args!("{:.1}", vals[C_RG_SPLITS_BLOCKED]),
        rg_overwrite_proven = format_args!("{:.1}", vals[C_RG_OVERWRITE_PROVEN]),
        rg_overwrite_draws = format_args!("{:.1}", vals[C_RG_OVERWRITE_DRAWS]),
        rg_cross_list_narrowed = format_args!("{:.1}", vals[C_RG_CROSS_LIST_NARROWED]),
        rg_async_windows = format_args!("{:.1}", vals[C_RG_ASYNC_WINDOWS]),
        rg_async_passes = format_args!("{:.1}", vals[C_RG_ASYNC_PASSES]),
        rg_subchsw_saved = format_args!("{:.1}", vals[C_RG_SUBCHSW_SAVED]),
        batches_saved = format_args!("{:.1}", vals[C_BATCHES_SAVED]),
        "barriers: LARP_BARRIER_GRAPH per frame over the last 30 s"
    );
}

// ---- Reusable scratch storage (zero per-frame heap allocation) --------------

/// Reusable merge-plan scratch attached to `loom::Pending` or TLS batch coalescers.
#[derive(Default)]
pub(super) struct MergePlan {
    /// Per incoming texture: `-1` to append, or `>= 0` index in `dst_textures` to replace.
    targets: Vec<i32>,
    /// Merged replacement texture when `targets[i] >= 0`.
    merged: Vec<Texture>,
}

/// Reusable barrier accumulator for submission-wide batch coalescing.
#[derive(Default)]
pub(super) struct BatchScratch {
    pub(super) globals: Vec<Global>,
    pub(super) buffers: Vec<Buffer>,
    pub(super) textures: Vec<Texture>,
    pub(super) plan: MergePlan,
}

impl BatchScratch {
    #[inline]
    pub(super) fn clear(&mut self) {
        self.globals.clear();
        self.buffers.clear();
        self.textures.clear();
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.globals.is_empty() && self.buffers.is_empty() && self.textures.is_empty()
    }
}

/// Reusable split-barrier flush buffers attached to `loom::Pending`.
#[derive(Default)]
pub(super) struct SplitScratch {
    pub(super) bufs: Vec<Buffer>,
    pub(super) texs: Vec<Texture>,
}

// SAFETY: `Buffer.resource` and `Texture.resource` are free-threaded D3D12 resource
// pointers held alive by `HostList` until reset; scratch vectors are cleared before reuse.
unsafe impl Send for MergePlan {}
unsafe impl Send for BatchScratch {}
unsafe impl Send for SplitScratch {}

// ---- Sync / access / layout predicates --------------------------------------

/// Combines two non-`SYNC_SPLIT` `D3D12_BARRIER_SYNC` masks without ever OR-ing
/// `SYNC_ALL` with another bit (D3D12 Enhanced Barriers spec).
#[inline(always)]
pub(super) fn merge_sync(a: u32, b: u32) -> u32 {
    debug_assert!(((a | b) & SYNC_SPLIT) == 0);
    if (a | b) & SYNC_ALL != 0 {
        SYNC_ALL
    } else {
        a | b
    }
}

#[inline(always)]
pub(crate) fn has_split(sync: [u32; 2]) -> bool {
    ((sync[0] | sync[1]) & SYNC_SPLIT) != 0
}

const MULTI_ACCESS_LAYOUT_MASK: u32 = (1 << LAYOUT_COMMON)
    | (1 << LAYOUT_GENERIC_READ)
    | (1 << LAYOUT_DIRECT_COMMON)
    | (1 << LAYOUT_DIRECT_GENERIC_READ)
    | (1 << LAYOUT_COMPUTE_COMMON)
    | (1 << LAYOUT_COMPUTE_GENERIC_READ);

const COMMON_LAYOUT_MASK: u32 = (1 << LAYOUT_COMMON)
    | (1 << LAYOUT_DIRECT_COMMON)
    | (1 << LAYOUT_COMPUTE_COMMON);

#[inline(always)]
fn is_common_layout(layout: u32) -> bool {
    (layout == LAYOUT_UNDEFINED) | ((layout < 32) && ((COMMON_LAYOUT_MASK >> layout) & 1) != 0)
}

#[inline(always)]
fn is_multi_access_layout(layout: u32) -> bool {
    (layout == LAYOUT_UNDEFINED) | ((layout < 32) && ((MULTI_ACCESS_LAYOUT_MASK >> layout) & 1) != 0)
}

#[inline(always)]
fn is_tex_readonly_access(a: u32) -> bool {
    a != ACCESS_COMMON && a != ACCESS_NO_ACCESS && (a & !TEX_READ_ONLY_ACCESS) == 0
}

/// Identifies same-layout, non-discard, pure read-to-read texture barriers so
/// narrowing passes leave their `SyncBefore`/`SyncAfter` transitive chain intact
/// (`S-01`, `117-sacirema 7cdee1717`). These barriers are never elided.
#[inline(always)]
fn is_tex_readonly_noop(t: &Texture) -> bool {
    t.layout[0] == t.layout[1]
        && t.layout[0] != LAYOUT_UNDEFINED
        && t.flags == 0
        && !has_split(t.sync)
        && is_tex_readonly_access(t.access[0])
        && is_tex_readonly_access(t.access[1])
}

/// Guards against the NVIDIA driver quirk documented on `barriers::COPY_SOURCE_WAIT`:
/// `ACCESS_COMMON` paired with `SYNC_COPY` in `SyncAfter` can be treated as no-access.
/// Never allow a non-`FULL` global holding `ACCESS_COMMON` to subsume a barrier naming
/// `SYNC_COPY` after.
#[inline(always)]
fn sync_copy_common_safe_for_global(big: Global, small_sync_after: u32) -> bool {
    !((small_sync_after & SYNC_COPY) != 0
        && (big.access[0] == ACCESS_COMMON || big.access[1] == ACCESS_COMMON)
        && big != FULL)
}

#[inline(always)]
fn merge_introduces_unsafe_copy_common(
    merged_sync: [u32; 2],
    merged_access: [u32; 2],
    a_access: [u32; 2],
    b_access: [u32; 2],
) -> bool {
    if merged_sync == [SYNC_ALL, SYNC_ALL] {
        return false;
    }
    if (merged_sync[1] & SYNC_COPY) != 0 {
        let became_common_1 = merged_access[1] == ACCESS_COMMON
            && (a_access[1] != ACCESS_COMMON || b_access[1] != ACCESS_COMMON);
        let became_common_0 = merged_access[0] == ACCESS_COMMON
            && (a_access[0] != ACCESS_COMMON || b_access[0] != ACCESS_COMMON);
        return became_common_0 || became_common_1;
    }
    false
}

/// True when global barrier `big` strictly dominates `small` on both sync and access
/// sides, honoring `SYNC_SPLIT`, `ACCESS_NO_ACCESS`, and the NVIDIA `SYNC_COPY` quirk.
#[inline]
pub(super) fn global_dominates(big: Global, small: Global) -> bool {
    global_subsumed_by(small, big) && sync_copy_common_safe_for_global(big, small.sync[1])
}

/// True when concurrent global barrier `g` strictly dominates buffer barrier `b`
/// inside the same `Barrier` call (buffers have no layout).
#[inline]
pub(super) fn buffer_dominated_by_global(b: Buffer, g: Global) -> bool {
    if has_split(b.sync)
        || has_split(g.sync)
        || b.access[0] == ACCESS_NO_ACCESS
        || b.access[1] == ACCESS_NO_ACCESS
        || g.access[0] == ACCESS_NO_ACCESS
        || g.access[1] == ACCESS_NO_ACCESS
    {
        return false;
    }
    sync_covers(g.sync[0], b.sync[0])
        && sync_covers(g.sync[1], b.sync[1])
        && access_covers(g.access[0], b.access[0])
        && access_covers(g.access[1], b.access[1])
        && sync_copy_common_safe_for_global(g, b.sync[1])
}

/// True when two non-`SYNC_SPLIT` sync masks denote the same concrete stage set.
#[inline(always)]
fn sync_equiv(a: u32, b: u32) -> bool {
    if a == b {
        return true;
    }
    let a_all = (a & SYNC_ALL) != 0;
    if a_all || (b & SYNC_ALL) != 0 {
        return a_all && (b & SYNC_ALL) != 0;
    }
    (expand_sync(a) & !SYNC_UMBRELLAS) == (expand_sync(b) & !SYNC_UMBRELLAS)
}

#[inline(always)]
fn pick_sync(a: u32, b: u32) -> u32 {
    if ((a | b) & SYNC_ALL) != 0 {
        SYNC_ALL
    } else if (a & SYNC_UMBRELLAS) != 0 {
        a
    } else {
        b
    }
}

/// Attempts to combine two global barriers in the same zero-work batch with zero
/// false execution dependencies (subsumption, equivalent syncs, shared producer, or
/// shared consumer) whenever D3D12 accepts the combined access pair.
#[inline]
pub(super) fn try_merge_global_pair(a: Global, b: Global) -> Option<Global> {
    if global_dominates(a, b) {
        return Some(a);
    }
    if global_dominates(b, a) {
        return Some(b);
    }
    if has_split(a.sync)
        || has_split(b.sync)
        || a.access[0] == ACCESS_NO_ACCESS
        || a.access[1] == ACCESS_NO_ACCESS
        || b.access[0] == ACCESS_NO_ACCESS
        || b.access[1] == ACCESS_NO_ACCESS
    {
        return None;
    }
    let eq0 = sync_equiv(a.sync[0], b.sync[0]);
    let eq1 = sync_equiv(a.sync[1], b.sync[1]);
    let cand = if eq0 && eq1 {
        Global {
            sync: [pick_sync(a.sync[0], b.sync[0]), pick_sync(a.sync[1], b.sync[1])],
            access: [merge_access(a.access[0], b.access[0]), merge_access(a.access[1], b.access[1])],
        }
    } else if eq0 && (access_covers(a.access[0], b.access[0]) || access_covers(b.access[0], a.access[0])) {
        let a0 = if access_covers(a.access[0], b.access[0]) { a.access[0] } else { b.access[0] };
        Global {
            sync: [pick_sync(a.sync[0], b.sync[0]), merge_sync(a.sync[1], b.sync[1])],
            access: [a0, merge_access(a.access[1], b.access[1])],
        }
    } else if eq1 && (access_covers(a.access[1], b.access[1]) || access_covers(b.access[1], a.access[1])) {
        let a1 = if access_covers(a.access[1], b.access[1]) { a.access[1] } else { b.access[1] };
        Global {
            sync: [merge_sync(a.sync[0], b.sync[0]), pick_sync(a.sync[1], b.sync[1])],
            access: [merge_access(a.access[0], b.access[0]), a1],
        }
    } else {
        return None;
    };
    if !cand.global_takes()
        || merge_introduces_unsafe_copy_common(cand.sync, cand.access, a.access, b.access)
    {
        return None;
    }
    Some(cand)
}

/// Attempts to combine two same-resource buffer barriers in the same zero-work batch
/// with zero false execution dependencies (never introducing `ACCESS_NO_ACCESS`).
#[inline]
fn try_merge_buffer_pair(a: Buffer, b: Buffer) -> Option<Buffer> {
    if a.resource != b.resource || a.offset != b.offset || a.size != b.size {
        return None;
    }
    if has_split(a.sync) || has_split(b.sync) {
        return None;
    }
    if a.access[1] == ACCESS_NO_ACCESS || b.access[1] == ACCESS_NO_ACCESS {
        return (a == b).then_some(a);
    }
    if buffer_subsumed_by(b, a)
        && !merge_introduces_unsafe_copy_common(a.sync, a.access, a.access, b.access)
    {
        return Some(a);
    }
    if buffer_subsumed_by(a, b)
        && !merge_introduces_unsafe_copy_common(b.sync, b.access, a.access, b.access)
    {
        return Some(b);
    }
    if a.sync[0] == SYNC_NONE
        || a.sync[1] == SYNC_NONE
        || b.sync[0] == SYNC_NONE
        || b.sync[1] == SYNC_NONE
    {
        return None;
    }
    let eq0 = sync_equiv(a.sync[0], b.sync[0]);
    let eq1 = sync_equiv(a.sync[1], b.sync[1]);
    let (sync, access) = if eq0 && eq1 {
        (
            [pick_sync(a.sync[0], b.sync[0]), pick_sync(a.sync[1], b.sync[1])],
            [merge_access(a.access[0], b.access[0]), merge_access(a.access[1], b.access[1])],
        )
    } else if eq0 && (access_covers(a.access[0], b.access[0]) || access_covers(b.access[0], a.access[0])) {
        let a0 = if access_covers(a.access[0], b.access[0]) { a.access[0] } else { b.access[0] };
        (
            [pick_sync(a.sync[0], b.sync[0]), merge_sync(a.sync[1], b.sync[1])],
            [a0, merge_access(a.access[1], b.access[1])],
        )
    } else if eq1 && (access_covers(a.access[1], b.access[1]) || access_covers(b.access[1], a.access[1])) {
        let a1 = if access_covers(a.access[1], b.access[1]) { a.access[1] } else { b.access[1] };
        (
            [merge_sync(a.sync[0], b.sync[0]), pick_sync(a.sync[1], b.sync[1])],
            [merge_access(a.access[0], b.access[0]), a1],
        )
    } else {
        return None;
    };
    if merge_introduces_unsafe_copy_common(sync, access, a.access, b.access) {
        return None;
    }
    Some(Buffer { sync, access, ..a })
}

/// Fuses a pending non-split buffer barrier `dst` on the exact same `(resource, offset, size)`
/// with an immediately following `clamp_before` buffer barrier `clamp` (zero intervening GPU
/// work), eliminating back-to-back `Barrier()` calls on indirect-argument buffers when the
/// title's `EXECUTE_INDIRECT` barrier and `clamp_before`'s `COMPUTE_SHADING` barrier differ
/// on both sync sides.
#[inline]
pub(super) fn try_fuse_buffer_with_clamp(dst: Buffer, clamp: Buffer) -> Option<Buffer> {
    if dst.resource != clamp.resource
        || dst.offset != clamp.offset
        || dst.size != clamp.size
        || has_split(dst.sync)
        || has_split(clamp.sync)
        || dst.sync[0] == SYNC_NONE
        || dst.sync[1] == SYNC_NONE
        || clamp.sync[0] == SYNC_NONE
        || clamp.sync[1] == SYNC_NONE
        || dst.access[0] == ACCESS_NO_ACCESS
        || dst.access[1] == ACCESS_NO_ACCESS
        || clamp.access[0] == ACCESS_NO_ACCESS
        || clamp.access[1] == ACCESS_NO_ACCESS
    {
        return None;
    }
    if let Some(m) = try_merge_buffer_pair(dst, clamp) {
        return Some(m);
    }
    let sync = [merge_sync(dst.sync[0], clamp.sync[0]), merge_sync(dst.sync[1], clamp.sync[1])];
    let access = [
        merge_access(dst.access[0], clamp.access[0]),
        merge_access(dst.access[1], clamp.access[1]),
    ];
    if merge_introduces_unsafe_copy_common(sync, access, dst.access, clamp.access) {
        return None;
    }
    // Also decline if merging introduces `ACCESS_COMMON` alongside `SYNC_COPY` on `SyncBefore`.
    if sync != [SYNC_ALL, SYNC_ALL]
        && (sync[0] & SYNC_COPY) != 0
        && access[0] == ACCESS_COMMON
        && (dst.access[0] != ACCESS_COMMON || clamp.access[0] != ACCESS_COMMON)
    {
        return None;
    }
    Some(Buffer { sync, access, ..dst })
}

#[inline]
fn tex_subsumes(big: Texture, small: Texture) -> bool {
    big.resource == small.resource
        && big.layout == small.layout
        && big.flags == small.flags
        && ResourceRange::TextureSub(big.sub).covers(ResourceRange::TextureSub(small.sub))
        && sync_covers(big.sync[0], small.sync[0])
        && sync_covers(big.sync[1], small.sync[1])
        && access_covers(big.access[0], small.access[0])
        && access_covers(big.access[1], small.access[1])
}

/// Attempts to fuse two consecutive texture barriers (`prev` immediately followed by
/// `next` with zero intervening GPU work) on the same texture into one valid D3D12
/// `D3D12_TEXTURE_BARRIER`.
///
/// Preserves every write-visibility transition, layout transition, discard flag,
/// `LAYOUT_UNDEFINED`, `SYNC_SPLIT`, and `ACCESS_NO_ACCESS` boundary.
#[inline]
pub(super) fn try_merge_texture_pair(prev: Texture, next: Texture) -> Option<Texture> {
    if prev.resource != next.resource
        || prev.flags != 0
        || next.flags != 0
        || prev.discards_contents()
        || next.discards_contents()
        || has_split(prev.sync)
        || has_split(next.sync)
        || prev.sync[0] == SYNC_NONE
        || prev.sync[1] == SYNC_NONE
        || next.sync[0] == SYNC_NONE
        || next.sync[1] == SYNC_NONE
        || prev.access[0] == ACCESS_NO_ACCESS
        || prev.access[1] == ACCESS_NO_ACCESS
        || next.access[0] == ACCESS_NO_ACCESS
        || next.access[1] == ACCESS_NO_ACCESS
        || prev.layout[1] != next.layout[0]
    {
        return None;
    }
    let a = prev.layout[0];
    let b = prev.layout[1];
    let c = next.layout[1];

    // Different subresource ranges: only drop when same-layout and one strictly covers the other.
    if prev.sub != next.sub {
        if a == b && b == c {
            if tex_subsumes(prev, next) {
                return Some(prev);
            }
            if tex_subsumes(next, prev) {
                return Some(next);
            }
        }
        return None;
    }

    // Case 1: `L -> L` followed by `L -> L` (e.g. back-to-back UAV or RT barriers).
    if a == b && b == c {
        if tex_subsumes(prev, next) {
            return Some(prev);
        }
        if tex_subsumes(next, prev) {
            return Some(next);
        }
        // Only merge when at least one sync side overlaps hierarchically, avoiding
        // false cross-engine stalls between unrelated stages (e.g. COPY->PS vs CS->CS).
        let shares_side = sync_covers(prev.sync[0], next.sync[0])
            || sync_covers(next.sync[0], prev.sync[0])
            || sync_covers(prev.sync[1], next.sync[1])
            || sync_covers(next.sync[1], prev.sync[1]);
        if !shares_side {
            return None;
        }
        let sync = [merge_sync(prev.sync[0], next.sync[0]), merge_sync(prev.sync[1], next.sync[1])];
        let access = [
            merge_access(prev.access[0], next.access[0]),
            merge_access(prev.access[1], next.access[1]),
        ];
        if merge_introduces_unsafe_copy_common(sync, access, prev.access, next.access) {
            return None;
        }
        return Some(Texture { sync, access, ..prev });
    }

    // Case 2: `L -> L` followed by `L -> M` (`L != M`).
    if a == b && b != c {
        let after_safe = !is_multi_access_layout(c)
            || (sync_covers(next.sync[1], prev.sync[1]) && access_covers(next.access[1], prev.access[1]));
        if !after_safe {
            return None;
        }
        let sync = [merge_sync(prev.sync[0], next.sync[0]), next.sync[1]];
        let access = [merge_access(prev.access[0], next.access[0]), next.access[1]];
        if merge_introduces_unsafe_copy_common(sync, access, prev.access, next.access) {
            return None;
        }
        return Some(Texture { sync, access, layout: [a, c], ..prev });
    }

    // Case 3: `A -> B` followed by `B -> B` (`A != B`).
    if a != b && b == c {
        let before_safe = !is_multi_access_layout(a)
            || (sync_covers(prev.sync[0], next.sync[0]) && access_covers(prev.access[0], next.access[0]));
        if !before_safe {
            return None;
        }
        let sync = [prev.sync[0], merge_sync(prev.sync[1], next.sync[1])];
        let access = [prev.access[0], merge_access(prev.access[1], next.access[1])];
        if merge_introduces_unsafe_copy_common(sync, access, prev.access, next.access) {
            return None;
        }
        return Some(Texture { sync, access, layout: [a, b], ..prev });
    }

    // Case 4: `A -> B` followed by `B -> C` across concrete intermediate layout `B`
    // (never crosses `COMMON`, `GENERIC_READ` intermediate bridge, or `UNDEFINED`).
    if !is_multi_access_layout(b) {
        let sync = [prev.sync[0], next.sync[1]];
        let access = [prev.access[0], next.access[1]];
        if !is_multi_access_layout(a) && !is_multi_access_layout(c) {
            if merge_introduces_unsafe_copy_common(sync, access, prev.access, next.access) {
                return None;
            }
            return Some(Texture { sync, access, layout: [a, c], ..prev });
        }
        // Extend Case 4 for explicit-access `*_GENERIC_READ` endpoints (e.g.
        // `GENERIC_READ -> RT -> COPY_DEST`, `COPY_DEST -> RT -> GENERIC_READ`,
        // or `GENERIC_READ -> RT -> GENERIC_READ`) while refusing `COMMON`,
        // `UNDEFINED`, `ACCESS_COMMON`, and wider intermediate `next.sync[0]`.
        if !is_common_layout(a)
            && !is_common_layout(c)
            && prev.access[0] != ACCESS_COMMON
            && next.access[1] != ACCESS_COMMON
            && sync_covers(prev.sync[1], next.sync[0])
            && access_covers(prev.access[1], next.access[0])
            && !merge_introduces_unsafe_copy_common(sync, access, prev.access, next.access)
            && super::pair_legal(sync[0], access[0], a)
            && super::pair_legal(sync[1], access[1], c)
        {
            return Some(Texture { sync, access, layout: [a, c], ..prev });
        }
    }
    None
}

// ---- Concrete single-purpose layout sync narrowing --------------------------

const SYNC_UMBRELLAS: u32 = SYNC_DRAW | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING;
const SYNC_ALL_SHADING_BITS: u32 = expand_sync(SYNC_ALL_SHADING) & !SYNC_UMBRELLAS;
const SYNC_NON_PIXEL_BITS: u32 = expand_sync(SYNC_NON_PIXEL_SHADING) & !SYNC_UMBRELLAS;
const SYNC_DRAW_BITS: u32 = expand_sync(SYNC_DRAW) & !SYNC_UMBRELLAS;

/// Intersects a non-`SYNC_NONE`, non-`SYNC_SPLIT` `sync` mask with `exact_sync` without
/// ever widening, OR-ing `SYNC_ALL` with other bits, or returning `SYNC_NONE` (falls back
/// to `sync` unchanged when the expanded stage sets are disjoint).
#[inline]
fn intersect_sync(sync: u32, exact_sync: u32) -> u32 {
    if sync == exact_sync {
        return sync;
    }
    if (sync & SYNC_ALL) != 0 {
        return exact_sync;
    }
    if (exact_sync & SYNC_ALL) != 0 {
        return sync;
    }
    let exp_s = expand_sync(sync);
    let exp_e = expand_sync(exact_sync);
    if (exp_s & !exp_e) == 0 {
        return sync;
    }
    if (exp_e & !exp_s) == 0 {
        return exact_sync;
    }
    let common = (exp_s & exp_e) & !SYNC_UMBRELLAS;
    if common == 0 {
        return sync;
    }
    let mut out = common;
    if (out & SYNC_ALL_SHADING_BITS) == SYNC_ALL_SHADING_BITS {
        out = (out & !SYNC_ALL_SHADING_BITS) | SYNC_ALL_SHADING;
    } else if (out & SYNC_NON_PIXEL_BITS) == SYNC_NON_PIXEL_BITS {
        out = (out & !SYNC_NON_PIXEL_BITS) | SYNC_NON_PIXEL_SHADING;
    }
    if (out & SYNC_DRAW_BITS) == SYNC_DRAW_BITS {
        out = (out & !SYNC_DRAW_BITS) | SYNC_DRAW;
    }
    out
}

/// Branchless constant-time check for Direct-list concrete texture sides that are already
/// minimal under stateless layout-only narrowing (covering ~96% of the v1.0.2.1 game's enhanced `BarrierX`
/// entries, where the title already supplies exact `SYNC_RENDER_TARGET` / `SYNC_DEPTH_STENCIL`
/// / `SYNC_COPY` and `SYNC_ALL_SHADING` is already minimal without stage tracking).
#[inline(always)]
fn texture_side_already_minimal_direct(layout: u32, sync: u32, access: u32) -> bool {
    const SHADING_SUBSET: u32 = SYNC_ALL_SHADING
        | SYNC_NON_PIXEL_SHADING
        | SYNC_VERTEX_SHADING
        | SYNC_PIXEL_SHADING
        | SYNC_COMPUTE_SHADING
        | SYNC_RAYTRACING;
    const _: () = assert!((expand_sync(SHADING_SUBSET) & !expand_sync(SYNC_ALL_SHADING)) == 0);
    const MINIMAL_SYNC_DIRECT: [u32; 32] = {
        let mut t = [0u32; 32];
        t[LAYOUT_RENDER_TARGET as usize] = SYNC_RENDER_TARGET;
        t[LAYOUT_UNORDERED_ACCESS as usize] = SHADING_SUBSET | SYNC_CLEAR_UAV;
        t[LAYOUT_DEPTH_STENCIL_WRITE as usize] = SYNC_DEPTH_STENCIL;
        t[LAYOUT_DEPTH_STENCIL_READ as usize] = SYNC_DEPTH_STENCIL;
        t[LAYOUT_SHADER_RESOURCE as usize] = SHADING_SUBSET;
        t[LAYOUT_COPY_SOURCE as usize] = SYNC_COPY;
        t[LAYOUT_COPY_DEST as usize] = SYNC_COPY;
        t[LAYOUT_DIRECT_UNORDERED_ACCESS as usize] = SHADING_SUBSET | SYNC_CLEAR_UAV;
        t[LAYOUT_DIRECT_SHADER_RESOURCE as usize] = SHADING_SUBSET;
        t[LAYOUT_DIRECT_COPY_SOURCE as usize] = SYNC_COPY;
        t[LAYOUT_DIRECT_COPY_DEST as usize] = SYNC_COPY;
        t[LAYOUT_COMPUTE_COPY_SOURCE as usize] = SYNC_COPY;
        t[LAYOUT_COMPUTE_COPY_DEST as usize] = SYNC_COPY;
        t
    };
    // Because single-bit entries (`RENDER_TARGET`, `DEPTH_STENCIL`, `COPY`) and `0` entries
    // require `sync != SYNC_NONE`, `(sync & !allowed) == 0` is bit-for-bit identical to the
    // multi-arm `match layout` without any layout-dependent branches.
    let allowed = if layout < 32 { MINIMAL_SYNC_DIRECT[layout as usize] } else { 0 };
    (sync != SYNC_NONE) & (access != ACCESS_COMMON) & ((sync & !allowed) == 0)
}

#[inline(always)]
fn narrow_texture_side(
    layout: u32,
    sync: u32,
    access: u32,
    allow_common: bool,
    is_compute: bool,
) -> (u32, u32, bool) {
    if sync == SYNC_NONE || sync == SYNC_SPLIT || access == ACCESS_NO_ACCESS {
        return (sync, access, false);
    }
    if !is_compute && texture_side_already_minimal_direct(layout, sync, access) {
        return (sync, access, false);
    }
    narrow_texture_side_slow(layout, sync, access, allow_common, is_compute)
}

#[cold]
#[inline(never)]
fn narrow_texture_side_slow(
    layout: u32,
    sync: u32,
    access: u32,
    allow_common: bool,
    is_compute: bool,
) -> (u32, u32, bool) {
    let rt_keep = if (sync & SYNC_ALL) == 0 { sync & SYNC_RAYTRACING } else { 0 };
    if is_multi_access_layout(layout) {
        // Never speculate on `LAYOUT_UNDEFINED`, `*COMMON`, or `ACCESS_COMMON`.
        // For `*GENERIC_READ` with an explicit access mask, tighten only to the union
        // of compatible read stages while preserving `SYNC_COPY` coherency and
        // `SYNC_RAYTRACING` (for inline `RayQuery`).
        if access != ACCESS_COMMON
            && matches!(
                layout,
                LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ | LAYOUT_COMPUTE_GENERIC_READ
            )
        {
            const GEN_READ_ALLOWED: u32 = ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE;
            const DIRECT_GEN_READ_ALLOWED: u32 = GEN_READ_ALLOWED | ACCESS_DEPTH_STENCIL_READ;
            let allowed = if layout == LAYOUT_DIRECT_GENERIC_READ && !is_compute {
                DIRECT_GEN_READ_ALLOWED
            } else {
                GEN_READ_ALLOWED
            };
            if (access & !allowed) != 0 {
                return (sync, access, false);
            }
            let mut exact_sync = 0u32;
            if (access & ACCESS_SHADER_RESOURCE) != 0 {
                exact_sync |= if is_compute || layout == LAYOUT_COMPUTE_GENERIC_READ {
                    SYNC_COMPUTE_SHADING | rt_keep
                } else {
                    SYNC_ALL_SHADING
                };
            }
            if (access & ACCESS_COPY_SOURCE) != 0 {
                exact_sync |= SYNC_COPY;
            }
            if (access & ACCESS_DEPTH_STENCIL_READ) != 0 {
                exact_sync |= SYNC_DEPTH_STENCIL;
            }
            let new_sync = intersect_sync(sync, exact_sync);
            if !sync_equiv(new_sync, sync) {
                return (new_sync, access, true);
            }
        }
        return (sync, access, false);
    }
    let (exact_sync, exact_access, common_ok) = match layout {
        LAYOUT_RENDER_TARGET if !is_compute => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET, true),
        LAYOUT_DEPTH_STENCIL_WRITE if !is_compute => (
            SYNC_DEPTH_STENCIL,
            ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ,
            true,
        ),
        LAYOUT_DEPTH_STENCIL_READ if !is_compute => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ, true),
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE | LAYOUT_COMPUTE_COPY_SOURCE => {
            (SYNC_COPY, ACCESS_COPY_SOURCE, true)
        }
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => {
            (SYNC_COPY, ACCESS_COPY_DEST, true)
        }
        LAYOUT_RESOLVE_SOURCE if !is_compute => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE, true),
        LAYOUT_RESOLVE_DEST if !is_compute => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST, true),
        LAYOUT_SHADING_RATE_SOURCE if !is_compute => (SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE, true),
        LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE => (
            if is_compute { SYNC_COMPUTE_SHADING | rt_keep } else { SYNC_ALL_SHADING },
            ACCESS_SHADER_RESOURCE,
            true,
        ),
        LAYOUT_COMPUTE_SHADER_RESOURCE => (SYNC_COMPUTE_SHADING | rt_keep, ACCESS_SHADER_RESOURCE, true),
        // Only narrow UAV layouts when `ACCESS_UNORDERED_ACCESS` is explicit (leave
        // `ACCESS_COMMON` conservative so legacy upscaler/interop transitions stay exact).
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS => (
            if is_compute {
                SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV | rt_keep
            } else {
                SYNC_ALL_SHADING | SYNC_CLEAR_UAV
            },
            ACCESS_UNORDERED_ACCESS,
            false,
        ),
        LAYOUT_COMPUTE_UNORDERED_ACCESS => {
            (SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV | rt_keep, ACCESS_UNORDERED_ACCESS, false)
        }
        _ => return (sync, access, false),
    };
    let new_access = if access == ACCESS_COMMON {
        if !(allow_common && common_ok) {
            return (sync, access, false);
        }
        exact_access
    } else if (access & !exact_access) != 0 {
        return (sync, access, false);
    } else {
        access
    };
    // Strictly tighten via stage-set intersection (e.g. `PIXEL_SHADING | COPY` -> `PIXEL_SHADING`,
    // `DRAW` -> `VERTEX_SHADING | PIXEL_SHADING`, `ALL_SHADING | COPY` -> `ALL_SHADING`).
    // Ignore umbrella re-encodings that denote the exact same expanded stage set.
    let new_sync = intersect_sync(sync, exact_sync);
    let sync_changed = !sync_equiv(new_sync, sync);
    let final_sync = if sync_changed { new_sync } else { sync };
    let changed = sync_changed | (new_access != access);
    (final_sync, new_access, changed)
}

/// Matches `deep::refine_textures` `SyncBefore` narrowing on transitions leaving
/// `RENDER_TARGET` or `DEPTH_STENCIL_WRITE` (including `SYNC_ALL_SHADING` / `SYNC_DRAW`,
/// whose intersection with `SYNC_RENDER_TARGET`/`SYNC_DEPTH_STENCIL` would otherwise be empty
/// or skipped on protected/discard transitions).
#[inline(always)]
fn narrow_before_rt_dsv(t: &mut Texture) -> bool {
    let l0 = t.layout[0];
    if (l0 != LAYOUT_RENDER_TARGET) & (l0 != LAYOUT_DEPTH_STENCIL_WRITE) {
        return false;
    }
    let s0 = t.sync[0];
    if (s0 == SYNC_NONE) | (s0 == SYNC_SPLIT) {
        return false;
    }
    let wide = |own: u32| s0 != own && (s0 & (SYNC_ALL | SYNC_DRAW | SYNC_ALL_SHADING | own)) != 0;
    const DSV_RW: u32 = ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ;
    if l0 == LAYOUT_RENDER_TARGET
        && t.access[0] == ACCESS_RENDER_TARGET
        && wide(SYNC_RENDER_TARGET)
    {
        t.sync[0] = SYNC_RENDER_TARGET;
        true
    } else if l0 == LAYOUT_DEPTH_STENCIL_WRITE
        && t.access[0] != ACCESS_COMMON
        && (t.access[0] & !DSV_RW) == 0
        && wide(SYNC_DEPTH_STENCIL)
    {
        t.sync[0] = SYNC_DEPTH_STENCIL;
        true
    } else {
        false
    }
}

#[inline]
fn narrow_texture_in_place(t: &mut Texture, allow_common: bool, is_compute: bool) -> bool {
    if t.discards_contents() || t.flags != 0 || has_split(t.sync) {
        return false;
    }
    let (s0, a0, c0) = narrow_texture_side(t.layout[0], t.sync[0], t.access[0], allow_common, is_compute);
    let (s1, a1, c1) = narrow_texture_side(t.layout[1], t.sync[1], t.access[1], allow_common, is_compute);
    if c0 {
        t.sync[0] = s0;
        t.access[0] = a0;
    }
    if c1 {
        t.sync[1] = s1;
        t.access[1] = a1;
    }
    c0 | c1
}

/// Narrows `SYNC_ALL` / umbrella / partially-overlapping masks on concrete (and explicit-access
/// `*GENERIC_READ`) texture barriers in place before `tracker.process_textures` and
/// `deep::refine_textures` while `no_elide` indices align.
///
/// Uses per-texture bitmasks (`discard_blocked_mask` / `rt_dsv_blocked_mask` for indices
/// `0..64`, with conservative `*_hi` fallbacks for `i >= 64`) so a single depth-twin or
/// aliased-zero texture in a batch does not suppress narrowing on unrelated textures.
///
/// Note on telemetry (`textures_narrowed=0.0/f` in live v1.0.2.1 game runs): ~96% of title
/// enhanced `BarrierX` entries already arrive with exact `SYNC_RENDER_TARGET`,
/// `SYNC_DEPTH_STENCIL`, `SYNC_COPY`, or `SYNC_ALL_SHADING` (which is already minimal on
/// Direct lists without stage tracking; `ListBarrierTracker` and `loom::title` perform the
/// stage-tracked narrowing downstream).
#[allow(clippy::too_many_arguments)]
pub(super) fn narrow_textures_masked(
    textures: &mut [Texture],
    no_elide: &[bool],
    allow_common: bool,
    discard_blocked_mask: u64,
    discard_blocked_hi: bool,
    rt_dsv_blocked_mask: u64,
    rt_dsv_blocked_hi: bool,
    is_compute: bool,
) -> u32 {
    let mut narrowed = 0u32;
    for (i, t) in textures.iter_mut().enumerate() {
        if has_split(t.sync) || (t.flags & !1) != 0 {
            continue;
        }
        let protected = no_elide.get(i).copied().unwrap_or(false);
        if !protected && is_tex_readonly_noop(t) {
            continue;
        }
        let allow_discard_after = if i < 64 {
            (discard_blocked_mask & (1u64 << i)) == 0
        } else {
            !discard_blocked_hi
        };
        let allow_before_rt_dsv = if i < 64 {
            (rt_dsv_blocked_mask & (1u64 << i)) == 0
        } else {
            !rt_dsv_blocked_hi
        };
        let discards = t.discards_contents() || t.flags != 0;
        let mut changed = false;
        if !discards && !protected {
            let (s0, a0, c0) = narrow_texture_side(t.layout[0], t.sync[0], t.access[0], allow_common, is_compute);
            let (s1, a1, c1) = narrow_texture_side(t.layout[1], t.sync[1], t.access[1], allow_common, is_compute);
            if c0 {
                t.sync[0] = s0;
                t.access[0] = a0;
            }
            if c1 {
                t.sync[1] = s1;
                t.access[1] = a1;
            }
            changed = c0 | c1;
            if allow_before_rt_dsv && !is_compute {
                changed |= narrow_before_rt_dsv(t);
            }
        } else {
            if allow_before_rt_dsv && !is_compute {
                changed |= narrow_before_rt_dsv(t);
            }
            if discards && allow_discard_after && t.layout[1] != LAYOUT_UNDEFINED {
                let (s1, a1, c1) = narrow_texture_side(t.layout[1], t.sync[1], t.access[1], allow_common, is_compute);
                if c1 {
                    t.sync[1] = s1;
                    t.access[1] = a1;
                    changed = true;
                }
            }
        }
        if changed {
            narrowed += 1;
        }
    }
    if narrowed != 0 {
        count(C_TEXTURES_NARROWED, u64::from(narrowed));
    }
    narrowed
}

/// Batch-wide wrapper over [`narrow_textures_masked`] when callers only know batch-level
/// twin/aliased-zero booleans.
#[cfg(test)]
pub(super) fn narrow_textures_with(
    textures: &mut [Texture],
    no_elide: &[bool],
    allow_common: bool,
    allow_discard_after: bool,
    allow_before_rt_dsv: bool,
    is_compute: bool,
) -> u32 {
    let discard_blocked = if allow_discard_after { 0 } else { u64::MAX };
    let rt_dsv_blocked = if allow_before_rt_dsv { 0 } else { u64::MAX };
    narrow_textures_masked(
        textures,
        no_elide,
        allow_common,
        discard_blocked,
        !allow_discard_after,
        rt_dsv_blocked,
        !allow_before_rt_dsv,
        is_compute,
    )
}

/// Conservative wrapper leaving discard/`no_elide` transitions untouched (used by callers/tests
/// without batch-level twin/aliased-zero metadata).
#[cfg(test)]
pub(super) fn narrow_textures(
    textures: &mut [Texture],
    no_elide: &[bool],
    allow_common: bool,
    is_compute: bool,
) -> u32 {
    narrow_textures_with(textures, no_elide, allow_common, false, false, is_compute)
}

// ---- In-place zero-allocation batch optimizer -------------------------------

fn optimize_globals_inner(globals: &mut Vec<Global>) -> u32 {
    let g_before = globals.len();
    if g_before == 0 {
        return 0;
    }
    if g_before == 1 {
        let g = globals[0];
        if g.sync[0] == SYNC_NONE || g.sync[1] == SYNC_NONE {
            globals.clear();
            return 1;
        }
        return 0;
    }
    if globals.contains(&FULL) {
        // Preserve unpaired `SYNC_SPLIT` half-barriers alongside `FULL` (`60-vodka-rdna 0bedec2`, `BNT-004`).
        globals.retain(|g| has_split(g.sync));
        globals.insert(0, FULL);
    } else {
        let mut out = 0usize;
        for i in 0..g_before {
            let g = globals[i];
            if g.sync[0] == SYNC_NONE || g.sync[1] == SYNC_NONE {
                continue;
            }
            let mut merged = false;
            for dst in &mut globals[..out] {
                if let Some(m) = try_merge_global_pair(*dst, g) {
                    *dst = m;
                    merged = true;
                    break;
                }
            }
            if !merged {
                globals[out] = g;
                out += 1;
            }
        }
        globals.truncate(out);
        // Bounded fixed-point sweep when merging widened a pair to cover an earlier entry.
        if globals.len() > 1 && globals.len() < g_before && globals.len() <= 16 {
            let mut changed = true;
            while changed && globals.len() > 1 {
                changed = false;
                let mut i = 0usize;
                while i < globals.len() {
                    let mut j = i + 1;
                    while j < globals.len() {
                        if let Some(m) = try_merge_global_pair(globals[i], globals[j]) {
                            globals[i] = m;
                            globals.remove(j);
                            changed = true;
                        } else {
                            j += 1;
                        }
                    }
                    i += 1;
                }
            }
        }
    }
    (g_before - globals.len()) as u32
}

/// Folds chained same-resource/subresource non-`no_elide` texture transitions in place
/// via [`try_merge_texture_pair`] when `title_groups` runs on a batch whose `has_side_effects`
/// flag skips full [`optimize_batch_for_opts`] (leaving all `no_elide` twin/discard/aliased-zero
/// entries completely untouched and keeping `no_elide` aligned 1:1 with `textures`).
pub(super) fn fold_chained_textures_masked(
    textures: &mut Vec<Texture>,
    no_elide: &mut Vec<bool>,
) -> u32 {
    let t_before = textures.len();
    if t_before <= 1 {
        return 0;
    }
    let mut out = 0usize;
    let mut reduced = 0u32;
    for i in 0..t_before {
        let t = textures[i];
        let protected = no_elide.get(i).copied().unwrap_or(false);
        let mut merged = false;
        if !protected {
            let mut overlaps = 0usize;
            let mut hit_idx = 0usize;
            for (j, dst) in textures[..out].iter().enumerate() {
                if dst.resource == t.resource && sub_ranges_overlap(dst.sub, t.sub) {
                    overlaps += 1;
                    hit_idx = j;
                    if overlaps > 1 {
                        break;
                    }
                }
            }
            if overlaps == 1
                && !no_elide.get(hit_idx).copied().unwrap_or(false)
                && let Some(m) = try_merge_texture_pair(textures[hit_idx], t)
            {
                textures[hit_idx] = m;
                merged = true;
                reduced += 1;
            }
        }
        if !merged {
            if out != i {
                textures[out] = t;
                if out < no_elide.len() {
                    no_elide[out] = protected;
                }
            }
            out += 1;
        }
    }
    if reduced != 0 {
        textures.truncate(out);
        if no_elide.len() > out {
            no_elide.truncate(out);
        }
        count(C_TEXTURES_MERGED, u64::from(reduced));
    }
    reduced
}

/// Drops no-ops, collapses on `FULL`, and subsumes/merges zero-false-dep global barriers
/// in place (honoring the NVIDIA `SYNC_COPY + ACCESS_COMMON` guard) and records `C_GLOBALS_MERGED`.
///
/// Note on telemetry (`globals_merged=0.0/f` in live v1.0.2.1 game runs): scoped buffer, multi,
/// depth-twin, and copy lowering keep ~100% of title barriers off the global path, while
/// `loom::Pending::owed` merges internally via `Owed::join`, leaving only isolated
/// `Wait::ClampAfter` and `rtpar` post-build globals where `>= 2` globals virtually never
/// coexist in a single zero-work batch.
pub(super) fn optimize_globals(globals: &mut Vec<Global>) -> u32 {
    let reduced = optimize_globals_inner(globals);
    if reduced != 0 {
        count(C_GLOBALS_MERGED, u64::from(reduced));
    }
    reduced
}

/// Optimizes a single zero-work `(globals, buffers, textures)` barrier batch completely
/// in place (zero heap allocations), assuming a Direct command list.
#[cfg(test)]
pub(super) fn optimize_batch(
    globals: &mut Vec<Global>,
    buffers: &mut Vec<Buffer>,
    textures: &mut Vec<Texture>,
    allow_common_layout_narrow: bool,
) -> OptStats {
    optimize_batch_for(globals, buffers, textures, allow_common_layout_narrow, false)
}

/// Optimizes a single zero-work `(globals, buffers, textures)` barrier batch completely
/// in place (zero heap allocations), keeping narrowed texture syncs valid on compute lists.
#[inline]
pub(super) fn optimize_batch_for(
    globals: &mut Vec<Global>,
    buffers: &mut Vec<Buffer>,
    textures: &mut Vec<Texture>,
    allow_common_layout_narrow: bool,
    is_compute: bool,
) -> OptStats {
    optimize_batch_for_opts(globals, buffers, textures, allow_common_layout_narrow, true, is_compute)
}

/// Variant of [`optimize_batch_for`] allowing callers whose textures were already narrowed
/// in `barriers::title_groups` (without subsequent cross-call merging) to skip redundant
/// `narrow_texture_side` scans.
pub(super) fn optimize_batch_for_opts(
    globals: &mut Vec<Global>,
    buffers: &mut Vec<Buffer>,
    textures: &mut Vec<Texture>,
    allow_common_layout_narrow: bool,
    narrow_tex: bool,
    is_compute: bool,
) -> OptStats {
    let _zone = larp_tracy::zone_fine!("barrier_graph: optimize_batch");
    let mut stats = OptStats::default();

    // 1. Globals: drop no-ops, collapse on `FULL`, subsume + zero-false-dep merge in place.
    stats.globals_reduced = optimize_globals_inner(globals);

    // 2. Buffers: elide pure RAR, drop global-dominated buffers, merge same-resource pairs.
    let b_before = buffers.len();
    if b_before > 0 {
        if b_before > 16 {
            buffers.sort_unstable_by_key(|b| b.resource as usize);
        }
        let mut out = 0usize;
        let mut run_start = 0usize;
        for i in 0..b_before {
            let b = buffers[i];
            // Note: `barriers::read_into` already elides pure RAR `GROUP_BUFFER` entries upstream
            // via `classify_buffer_barrier` (tracked in `stats::BUFFER_RAR_ELIDED`), so title calls
            // report `buffers_rar=0` here without double-counting; keep this check active for
            // non-`read_into` callers (e.g. merged copy-bracket/arena batches).
            if !has_split(b.sync)
                && is_buffer_readonly_access(b.access[0])
                && is_buffer_readonly_access(b.access[1])
            {
                stats.buffers_rar += 1;
                continue;
            }
            if !globals.is_empty() && globals.iter().any(|&g| buffer_dominated_by_global(b, g)) {
                stats.buffers_dominated += 1;
                continue;
            }
            if b_before > 16 && out > run_start && buffers[run_start].resource != b.resource {
                run_start = out;
            }
            let search_from = if b_before > 16 { run_start } else { 0 };
            let mut merged = false;
            for dst in &mut buffers[search_from..out] {
                if let Some(m) = try_merge_buffer_pair(*dst, b) {
                    *dst = m;
                    merged = true;
                    break;
                }
            }
            if !merged {
                buffers[out] = b;
                out += 1;
            } else {
                stats.buffers_reduced += 1;
            }
        }
        buffers.truncate(out);
    }

    // 3. Textures: narrow single-purpose `SYNC_ALL` (leaving same-layout read-to-read
    //    barriers intact per S-01 / 117-sacirema 7cdee1717) and dedup same-sub pairs.
    let t_before = textures.len();
    if t_before > 0 {
        let mut out = 0usize;
        for i in 0..t_before {
            let mut t = textures[i];
            if narrow_tex
                && !is_tex_readonly_noop(&t)
                && narrow_texture_in_place(&mut t, allow_common_layout_narrow, is_compute)
            {
                stats.textures_narrowed += 1;
            }
            let mut merged = false;
            let mut overlaps = 0usize;
            let mut hit_idx = 0usize;
            for (j, dst) in textures[..out].iter().enumerate() {
                if dst.resource == t.resource && sub_ranges_overlap(dst.sub, t.sub) {
                    overlaps += 1;
                    hit_idx = j;
                    if overlaps > 1 {
                        break;
                    }
                }
            }
            if overlaps == 1
                && let Some(m) = try_merge_texture_pair(textures[hit_idx], t)
            {
                textures[hit_idx] = m;
                merged = true;
            }
            if !merged {
                textures[out] = t;
                out += 1;
            } else {
                stats.textures_reduced += 1;
            }
        }
        textures.truncate(out);
    }

    stats.record();
    stats
}

// ---- Cross-call / cross-batch zero-work merging -----------------------------

#[inline]
fn buffer_can_coexist(a: Buffer, b: Buffer) -> bool {
    a.resource != b.resource || try_merge_buffer_pair(a, b).is_some()
}

/// Attempts to append/fuse an incoming zero-work barrier slice `(inc_g, inc_b, inc_t)`
/// into `(dst_g, dst_b, dst_t)` so both execute in a single `Barrier()` call.
///
/// Returns `true` if merged cleanly (reusing `plan` with zero steady-state allocations),
/// or `false` if any entry conflicts and `dst` must be recorded first (leaving `dst`
/// completely unmodified on `false`).
#[allow(clippy::too_many_arguments)]
pub(super) fn try_merge_slices(
    dst_g: &mut Vec<Global>,
    dst_b: &mut Vec<Buffer>,
    dst_t: &mut Vec<Texture>,
    plan: &mut MergePlan,
    inc_g: &[Global],
    inc_b: &[Buffer],
    inc_t: &[Texture],
) -> bool {
    // 1. Validate buffer compatibility: never place two unmergeable barriers on the same
    //    buffer from consecutive calls into one concurrent `Barrier()` call (preserves ordering).
    if !dst_b.is_empty() && !inc_b.is_empty() {
        for b in inc_b {
            let mut same_res = 0usize;
            for existing in dst_b.iter() {
                if existing.resource == b.resource {
                    same_res += 1;
                    if same_res > 1 || !buffer_can_coexist(*existing, *b) {
                        return false;
                    }
                }
            }
        }
    }

    // 2. Validate texture compatibility atomically before mutating `dst_t`.
    plan.targets.clear();
    plan.merged.clear();
    if !dst_t.is_empty() && !inc_t.is_empty() {
        let dummy = Texture {
            sync: [0; 2],
            access: [0; 2],
            layout: [0; 2],
            resource: core::ptr::null_mut(),
            sub: [0; 6],
            flags: 0,
        };
        // Any discard / `LAYOUT_UNDEFINED` acquisition may alias a pooled texture in `dst_t`.
        if inc_t.iter().any(|t| t.discards_contents() || t.flags != 0)
            && dst_t.iter().any(|t| t.discards_contents() || t.flags != 0 || has_split(t.sync))
        {
            return false;
        }
        for t in inc_t {
            let mut hit: Option<usize> = None;
            for (idx, existing) in dst_t.iter().enumerate() {
                if existing.resource == t.resource && sub_ranges_overlap(existing.sub, t.sub) {
                    if hit.is_some() {
                        // Multiple overlapping entries in `dst_t`: flush conservatively.
                        return false;
                    }
                    hit = Some(idx);
                }
            }
            if let Some(idx) = hit {
                // Conservatively flush if two incoming entries in one call hit the same `dst_t` slot.
                let idx_i32 = idx as i32;
                if plan.targets.contains(&idx_i32) {
                    return false;
                }
                let Some(fused) = try_merge_texture_pair(dst_t[idx], *t) else {
                    return false;
                };
                plan.targets.push(idx_i32);
                plan.merged.push(fused);
            } else {
                plan.targets.push(-1);
                plan.merged.push(dummy);
            }
        }
        // Apply texture merge plan.
        let mut tex_merged = 0u64;
        for (i, t) in inc_t.iter().enumerate() {
            let target = plan.targets[i];
            if target >= 0 {
                dst_t[target as usize] = plan.merged[i];
                tex_merged += 1;
            } else {
                dst_t.push(*t);
            }
        }
        count(C_TEXTURES_MERGED, tex_merged);
    } else if !inc_t.is_empty() {
        dst_t.extend_from_slice(inc_t);
    }

    // 3. Merge incoming globals (subsuming/fusing inline against `dst_g`).
    let mut g_merged = 0u64;
    for &g in inc_g {
        if g.sync[0] == SYNC_NONE || g.sync[1] == SYNC_NONE {
            g_merged += 1;
            continue;
        }
        let mut done = false;
        for dst in dst_g.iter_mut() {
            if let Some(m) = try_merge_global_pair(*dst, g) {
                *dst = m;
                g_merged += 1;
                done = true;
                break;
            }
        }
        if !done {
            dst_g.push(g);
        }
    }
    count(C_GLOBALS_MERGED, g_merged);

    // 4. Append/merge incoming buffers. Always merge same-resource pairs regardless of
    //    `dst_b.len()` so consecutive barriers on one buffer never remain separate in one call.
    let mut b_merged = 0u64;
    for &b in inc_b {
        let mut done = false;
        for dst in dst_b.iter_mut() {
            if let Some(m) = try_merge_buffer_pair(*dst, b) {
                *dst = m;
                b_merged += 1;
                done = true;
                break;
            }
        }
        if !done {
            dst_b.push(b);
        }
    }
    count(C_BUFFERS_MERGED, b_merged);
    true
}

/// Coalesces consecutive barrier batches stored in a flat `BarrierArena` (used by
/// `BarrierArena::to_batches` on barrier-only foldable title lists).
pub(super) fn coalesce_arena(
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
    counts: &[(u32, u32, u32)],
) -> Vec<Batch> {
    if counts.is_empty() {
        return Vec::new();
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<BatchScratch> = Default::default();
    }
    SCRATCH.with_borrow_mut(|s| {
        s.clear();
        let mut out: Vec<Batch> = Vec::with_capacity(counts.len());
        let (mut gi, mut bi, mut ti) = (0usize, 0usize, 0usize);
        for &(gn, bn, tn) in counts {
            let (gn, bn, tn) = (gn as usize, bn as usize, tn as usize);
            let gs = &globals[gi..gi + gn];
            let bs = &buffers[bi..bi + bn];
            let ts = &textures[ti..ti + tn];
            gi += gn;
            bi += bn;
            ti += tn;
            if gs.is_empty() && bs.is_empty() && ts.is_empty() {
                continue;
            }
            if s.is_empty() {
                s.globals.extend_from_slice(gs);
                s.buffers.extend_from_slice(bs);
                s.textures.extend_from_slice(ts);
                continue;
            }
            if !try_merge_slices(
                &mut s.globals,
                &mut s.buffers,
                &mut s.textures,
                &mut s.plan,
                gs,
                bs,
                ts,
            ) {
                optimize_batch_for(&mut s.globals, &mut s.buffers, &mut s.textures, false, false);
                if !s.is_empty() {
                    out.push(Batch::new(&s.globals, &s.buffers, &s.textures));
                }
                s.clear();
                s.globals.extend_from_slice(gs);
                s.buffers.extend_from_slice(bs);
                s.textures.extend_from_slice(ts);
            }
        }
        if !s.is_empty() {
            optimize_batch_for(&mut s.globals, &mut s.buffers, &mut s.textures, false, false);
            if !s.is_empty() {
                out.push(Batch::new(&s.globals, &s.buffers, &s.textures));
            }
            s.clear();
        }
        count(C_BATCHES_SAVED, counts.len().saturating_sub(out.len()) as u64);
        out
    })
}

/// Reusable owned barrier batch for zero-allocation coalescing and split hoisting
/// inside [`record_batches`].
#[derive(Clone, Default)]
struct OwnedBatch {
    globals: Vec<Global>,
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
}

impl OwnedBatch {
    #[inline]
    fn clear(&mut self) {
        self.globals.clear();
        self.buffers.clear();
        self.textures.clear();
    }
}

/// Reusable scratch storage for [`record_batches`] (zero per-frame heap allocs on
/// steady-state frames).
/// Live resource metadata parallel to `rg::ResourceId` inside a lowered `FrameGraph`
/// so [`execute_compiled_schedule_bridges`] resolves raw pointers in O(1) without a map.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RgResourceMeta {
    raw: usize,
    sub: [u32; 6],
    is_buf: bool,
}

#[derive(Default)]
struct RecordBatchesScratch {
    pending: BatchScratch,
    merged: Vec<OwnedBatch>,
    merged_len: usize,
    dag: RenderGraphDag,
    accs: Vec<PassAccess>,
    has_global: Vec<bool>,
    /// Parallel to `dag.barriers`: `(begin_batch_idx, consumer_batch_idx, tex_slot)`.
    targets: Vec<(usize, usize, usize)>,
    /// Already-applied hoisted split intervals `(begin_batch, end_batch, dep)`.
    active: Vec<(usize, usize, ResourceDep)>,
    /// Retained live `CompiledSchedule` executed during `record_batches` (`NS3-3.2`).
    last_schedule: Option<rg::CompiledSchedule>,
    /// Reusable `FrameGraph` + spare `PassNode`s + `CompileScratch` for `record_batches`.
    rg_fg: rg::FrameGraph,
    rg_spare_passes: Vec<rg::PassNode>,
    rg_res_ids: crate::host::FastMap<(usize, [u32; 6], bool), rg::ResourceId>,
    rg_compile_scratch: rg::CompileScratch,
    /// Reusable scratch buffers for `RenderGraphDag::plan_split_hoists_into`.
    hoist_placements: Vec<SplitHoistPlacement>,
    hoist_intervening_spans: Vec<Span>,
    /// Reusable flat-arena cross-segment [`rg::BridgeSolver`] (`< 80 µs`, `0` `BTreeMap`).
    bridge_solver: rg::BridgeSolver,
    seg_initial: Vec<(rg::ResourceId, rg::ResourceKind, rg::ResourceLayout)>,
    seg_boundaries: Vec<rg::SegmentBoundary>,
    solved_bridges: Vec<rg::BoundaryBridgePlan>,
    seg_res_ids: crate::host::FastMap<(usize, [u32; 6], bool), rg::ResourceId>,
    /// Parallel metadata table for `solved_bridges` (kept separate from `rg_meta` so
    /// `lower_merged_batches_to_frame_graph` never clobbers `BridgeSolver` `ResourceId`s).
    bridge_meta: Vec<RgResourceMeta>,
    /// Parallel metadata table mapping `rg::ResourceId(i)` -> `(raw_ptr, sub, is_buf)`
    /// for `last_schedule` (`CompiledSchedule`).
    rg_meta: Vec<RgResourceMeta>,
    bridge_globals: Vec<Global>,
    bridge_buffers: Vec<Buffer>,
    bridge_textures: Vec<Texture>,
}

impl RecordBatchesScratch {
    fn clear_merged(&mut self) {
        self.pending.clear();
        self.merged_len = 0;
        if self.merged.len() > 64 {
            self.merged.truncate(64);
        }
    }

    fn flush_pending(&mut self) {
        let s = &mut self.pending;
        optimize_batch_for(&mut s.globals, &mut s.buffers, &mut s.textures, false, false);
        if !s.is_empty() {
            let slot = if self.merged_len < self.merged.len() {
                let b = &mut self.merged[self.merged_len];
                b.clear();
                b
            } else {
                self.merged.push(OwnedBatch::default());
                self.merged.last_mut().unwrap()
            };
            slot.globals.extend_from_slice(&s.globals);
            slot.buffers.extend_from_slice(&s.buffers);
            slot.textures.extend_from_slice(&s.textures);
            self.merged_len += 1;
        }
        s.clear();
    }
}

fn tex_conflicts_with_batch(
    dep: ResourceDep,
    tex_res: *mut core::ffi::c_void,
    tex_span: Span,
    batch: &OwnedBatch,
    skip_tex_slot: Option<usize>,
    span_of: &impl Fn(*mut core::ffi::c_void) -> Span,
) -> bool {
    if !batch.globals.is_empty() {
        return true;
    }
    for b in &batch.buffers {
        if let Some(b_span) = span_of(b.resource) {
            let b_dep = ResourceDep::buffer(b.resource as usize, b.offset, b.size, Some(b_span));
            if dep.conflicts_with(b_dep) {
                return true;
            }
        }
    }
    for (slot, other) in batch.textures.iter().enumerate() {
        if skip_tex_slot == Some(slot) {
            continue;
        }
        let other_span = span_of(other.resource);
        let other_is_discard = other.discards_contents() || other.flags != 0;
        if other_is_discard
            && (other.resource.is_null()
                || other.resource == tex_res
                || other_span.is_none()
                || meet(tex_span, other_span))
        {
            return true;
        }
        let other_dep = ResourceDep::texture(other.resource as usize, other.sub, other_span);
        if dep.conflicts_with(other_dep) {
            return true;
        }
    }
    false
}

/// Validates that both sides of a `SYNC_SPLIT` Begin/End half satisfy D3D12's
/// bidirectional [`super::pair_legal`] invariant (never weakening `pair_legal`).
#[inline(always)]
pub(crate) fn split_pair_legal(begin: Texture, end: Texture) -> bool {
    begin.sync[1] == SYNC_SPLIT
        && end.sync[0] == SYNC_SPLIT
        && begin.layout[0] != LAYOUT_UNDEFINED
        && begin.layout[1] != LAYOUT_UNDEFINED
        && begin.layout[0] != begin.layout[1]
        && begin.layout == end.layout
        && begin.access == end.access
        && super::pair_legal(begin.sync[0], begin.access[0], begin.layout[0])
        && super::pair_legal(begin.sync[1], begin.access[1], begin.layout[1])
        && super::pair_legal(end.sync[0], end.access[0], end.layout[0])
        && super::pair_legal(end.sync[1], end.access[1], end.layout[1])
}

/// Last known cross-list texture state carried across consecutive lists/batches (`V7-E2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CrossListEntry {
    pub(crate) layout: u32,
    pub(crate) sync_after: u32,
    pub(crate) access_after: u32,
    pub(crate) is_compute: bool,
    pub(crate) span: Span,
    pub(crate) frame: u64,
    pub(crate) generation: u64,
}

const MAX_CROSS_LIST_ENTRIES: usize = 4096;

/// Lock-free invalidation epoch bumped on external global transitions (`full()`,
/// global aliasing/wait barriers, present/swapchain boundaries) so
/// [`CrossListResourceState`] drops stale producer state on the next `record_batches`
/// without locking on hot paths.
static CROSS_LIST_EPOCH: AtomicU64 = AtomicU64::new(0);

/// Fast lock-free mirror of whether [`CROSS_LIST_STATE`] currently holds any tracked
/// per-resource entries so per-resource invalidations skip mutex acquisition when empty.
static CROSS_LIST_NONEMPTY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Signals an external or global barrier that invalidates persisted cross-list state.
#[inline(always)]
pub(crate) fn bump_cross_list_epoch() {
    CROSS_LIST_EPOCH.fetch_add(1, Release);
}

/// Invalidates persisted cross-list state for a destroyed or recreated resource.
#[allow(dead_code)]
pub(crate) fn invalidate_cross_list_resource(resource: usize) {
    if resource == 0 {
        return;
    }
    let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(xstate) = guard.as_mut() {
        xstate.invalidate_resource(resource);
        CROSS_LIST_NONEMPTY.store(!xstate.entries.is_empty(), Release);
    }
}

/// Invalidates ONLY persisted cross-list transition entries for `resource` (preserving
/// its cached committed backing span), replacing blanket `bump_cross_list_epoch()` on
/// per-resource copy/interop brackets (`barriers.rs` `bracket` / `bracket_copy_with`).
#[inline]
pub(crate) fn invalidate_cross_list_resource_entries(resource: usize) {
    if resource == 0 || !CROSS_LIST_NONEMPTY.load(Acquire) {
        return;
    }
    let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(xstate) = guard.as_mut() {
        xstate.invalidate_resource_entries(resource);
        CROSS_LIST_NONEMPTY.store(!xstate.entries.is_empty(), Release);
    }
}

/// Batched per-resource entry invalidation for `record_legacy_transitions` (acquires
/// `CROSS_LIST_STATE` at most once for the whole slice).
pub(crate) fn invalidate_cross_list_resources_entries(resources: &[usize]) {
    if resources.is_empty() || !CROSS_LIST_NONEMPTY.load(Acquire) {
        return;
    }
    let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(xstate) = guard.as_mut() {
        for &res in resources {
            if res != 0 {
                xstate.invalidate_resource_entries(res);
            }
        }
        CROSS_LIST_NONEMPTY.store(!xstate.entries.is_empty(), Release);
    }
}

/// Invalidates only persisted cross-list entries whose `access_after` overlaps `access`
/// (used by non-`FULL`, non-deferred scoped `sync_wait_barrier`s instead of bumping
/// [`CROSS_LIST_EPOCH`] globally).
pub(crate) fn invalidate_cross_list_access(access: u32) {
    if access == ACCESS_COMMON || access == ACCESS_NO_ACCESS {
        bump_cross_list_epoch();
        return;
    }
    if !CROSS_LIST_NONEMPTY.load(Acquire) {
        return;
    }
    let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(xstate) = guard.as_mut() {
        let before = xstate.entries.len();
        xstate.entries.retain(|_, v| (v.access_after & access) == 0);
        if xstate.entries.len() != before {
            xstate.generation = xstate.generation.wrapping_add(1).max(1);
        }
        CROSS_LIST_NONEMPTY.store(!xstate.entries.is_empty(), Release);
    }
}

/// Narrows and observes inline `loom` texture batches through [`CROSS_LIST_STATE`]
/// strictly before `record_in_place` with zero worker-thread lock contention
/// (`try_lock()`, fail-closed on contention) and zero `id=1334`/`id=1331` risk:
/// - NEVER rewrites `layout[0]`/`layout[1]`, and never narrows `ACCESS_NO_ACCESS`,
///   `SYNC_NONE`, `SYNC_SPLIT`, discards, or compute-queue layouts.
/// - Narrows only exclusive-write producers whose stage-complete sync scope is
///   strictly narrower than `t.sync[0]`, queue-legal, and passes [`super::pair_legal`].
/// - Non-write / `UNDEFINED` / `SYNC_SPLIT` / discard transitions evict any prior
///   tracked entry for `(res, sub)` so stale entries never linger.
pub(super) fn handoff_inline_textures(
    is_compute: bool,
    globals: &[Global],
    textures: &mut [Texture],
) {
    const TEX_GLOBAL_ACCESS: u32 = ACCESS_RENDER_TARGET
        | ACCESS_DEPTH_STENCIL_WRITE
        | ACCESS_DEPTH_STENCIL_READ
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_COPY_DEST
        | ACCESS_RESOLVE_DEST;

    if !on() || (globals.is_empty() && textures.is_empty()) {
        return;
    }
    if textures.is_empty() {
        if !CROSS_LIST_NONEMPTY.load(Acquire) {
            return;
        }
        let touches_tex = globals.iter().any(|g| {
            g.access[0] == ACCESS_COMMON
                || g.access[1] == ACCESS_COMMON
                || ((g.access[0] | g.access[1]) & TEX_GLOBAL_ACCESS) != 0
        });
        if !touches_tex {
            return;
        }
    }
    let Ok(mut guard) = CROSS_LIST_STATE.try_lock() else {
        return;
    };
    let frame = crate::frame::current();
    let epoch = CROSS_LIST_EPOCH.load(Acquire);
    let rt_active = crate::rt::active();
    let xstate = guard.get_or_insert_with(CrossListResourceState::default);
    xstate.sync_epoch(epoch);
    let narrowed = xstate.handoff_inline_batch(frame, is_compute, rt_active, globals, textures);
    CROSS_LIST_NONEMPTY.store(!xstate.entries.is_empty(), Release);
    if narrowed > 0 {
        count(C_RG_CROSS_LIST_NARROWED, narrowed);
    }
}

/// Immediately clears all persisted cross-list state (e.g. swapchain/present/DLSS boundary).
#[allow(dead_code)] // Coordinator hook for present/DLSS/swapchain boundaries (`host.rs`).
pub(crate) fn reset_cross_list_state() {
    bump_cross_list_epoch();
    flush_frame_pending_discards();
    let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(xstate) = guard.as_mut() {
        xstate.invalidate_external();
    }
}

/// Tracks exact `(frame, queue, layout, sync_after, access_after, span, generation)` state
/// across consecutive barrier batches and `record_batches()` calls (`V7-E2`).
///
/// Two concrete jobs:
/// 1. Supplies exact zero-COM same-frame `fast_resource_backing_span` entries (including
///    dedicated `COMMITTED_SPACE_BIT` textures) to [`apply_split_hoists_with`] so
///    non-pooled committed textures are no longer falsely blocked as `None`-aliased.
///    Live `discard_zero::pooled_span_from_raw` is always consulted first so pooled
///    address reuse can never suffer ABA.
/// 2. Persists exact prior `(frame, queue, layout, sync_after, access_after, generation)`
///    across `record_batches()` calls within the same frame and queue, narrowing cold
///    `SYNC_ALL` `sync[0]` ONLY when bidirectional `pair_legal()` holds and invalidating
///    cleanly on frame advance, queue switch, resource destruction/recreation, explicit
///    `SYNC_ALL` global barriers, or external epoch bumps (`bump_cross_list_epoch`).
#[derive(Default)]
pub(crate) struct CrossListResourceState {
    entries: crate::host::FastMap<(usize, [u32; 6]), CrossListEntry>,
    spans: crate::host::FastMap<usize, (u64, Span)>,
    last_frame: u64,
    last_queue_is_compute: Option<bool>,
    epoch: u64,
    generation: u64,
}

impl CrossListResourceState {
    fn maybe_rotate_frame(&mut self, frame: u64) {
        if frame != 0 && self.last_frame != frame {
            let cutoff = frame.saturating_sub(1);
            self.spans.retain(|_, (f, _)| *f >= cutoff);
            // Cross-frame producer state is never persisted across frame advance.
            self.entries.clear();
            self.generation = self.generation.wrapping_add(1).max(1);
            self.last_frame = frame;
        }
        if self.spans.len() > MAX_CROSS_LIST_ENTRIES {
            self.spans.clear();
        }
        if self.entries.len() > MAX_CROSS_LIST_ENTRIES {
            self.entries.clear();
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// Synchronizes with [`CROSS_LIST_EPOCH`], invalidating stale entries on external transitions.
    pub(crate) fn sync_epoch(&mut self, epoch: u64) {
        if self.epoch != epoch {
            self.entries.clear();
            self.epoch = epoch;
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// Drops all tracked entries and cached span for a destroyed/recreated resource.
    #[allow(dead_code)]
    pub(crate) fn invalidate_resource(&mut self, resource: usize) {
        self.entries.retain(|&(res, _), _| res != resource);
        self.spans.remove(&resource);
        self.generation = self.generation.wrapping_add(1).max(1);
    }

    /// Drops tracked transition entries for `resource` while preserving its cached span
    /// (used for per-resource copy/interop brackets where the resource stays alive).
    pub(crate) fn invalidate_resource_entries(&mut self, resource: usize) {
        let before = self.entries.len();
        self.entries.retain(|&(res, _), _| res != resource);
        if self.entries.len() != before {
            self.generation = self.generation.wrapping_add(1).max(1);
        }
    }

    /// Applies global barrier invalidations without wiping unrelated texture entries
    /// on explicit-access buffer/RTAS/UAV global barriers (even when sync carries `SYNC_ALL`).
    /// Returns `true` when an opaque `ACCESS_COMMON` global forces a full clear.
    fn apply_global_invalidations(&mut self, globals: &[Global]) -> bool {
        if globals.is_empty() {
            return false;
        }
        // Full wipe ONLY for opaque `ACCESS_COMMON` producers, `SYNC_ALL` flushes with
        // `ACCESS_COMMON` after, or `ACCESS_NO_ACCESS -> ACCESS_COMMON`. Scoped
        // `sync_wait_flags` globals (`[CS, ALL], [UAV, COMMON]`, `[RT, ALL], [RT, COMMON]`,
        // `[DS, ALL], [DSW, COMMON]`) only evict entries overlapping `g.access[0]`.
        let full_global = globals.iter().any(|g| {
            g.access[0] == ACCESS_COMMON
                || (g.access[1] == ACCESS_COMMON
                    && ((g.sync[0] & SYNC_ALL) != 0 || g.access[0] == ACCESS_NO_ACCESS))
        });
        if full_global {
            // Opaque ACCESS_COMMON global resets per-resource producer knowledge.
            self.entries.clear();
            self.generation = self.generation.wrapping_add(1).max(1);
            return true;
        }
        // Scoped global barriers (e.g. buffer-only, RTAS-only, or compute UAV-only)
        // only invalidate tracked texture producers overlapping the barrier's access mask.
        let mut global_access = 0u32;
        for g in globals {
            if g.access[0] != ACCESS_NO_ACCESS {
                global_access |= g.access[0];
            }
            if g.access[1] != ACCESS_NO_ACCESS {
                global_access |= g.access[1];
            }
        }
        if global_access != 0 {
            let before = self.entries.len();
            self.entries.retain(|_, v| (v.access_after & global_access) == 0);
            if self.entries.len() != before {
                self.generation = self.generation.wrapping_add(1).max(1);
            }
        }
        false
    }

    #[inline]
    fn is_compute_only_illegal_layout(layout: u32) -> bool {
        matches!(
            layout,
            LAYOUT_RENDER_TARGET | LAYOUT_DEPTH_STENCIL_WRITE | LAYOUT_RESOLVE_DEST
        )
    }

    #[inline]
    fn is_uav_layout(layout: u32) -> bool {
        matches!(
            layout,
            LAYOUT_UNORDERED_ACCESS
                | LAYOUT_DIRECT_UNORDERED_ACCESS
                | LAYOUT_COMPUTE_UNORDERED_ACCESS
        )
    }

    fn narrow_tex_from_prev(
        t: &mut Texture,
        prev: CrossListEntry,
        live_span: Span,
        frame: u64,
        is_compute: bool,
        rt_active: bool,
        no_intervening_work: bool,
    ) -> bool {
        const EXCLUSIVE_WRITE_ACCESS: u32 = ACCESS_RENDER_TARGET
            | ACCESS_DEPTH_STENCIL_WRITE
            | ACCESS_UNORDERED_ACCESS
            | ACCESS_COPY_DEST
            | ACCESS_RESOLVE_DEST;
        const COMPUTE_LEGAL_SYNC: u32 = SYNC_COMPUTE_SHADING
            | SYNC_RAYTRACING
            | SYNC_COPY
            | SYNC_EXECUTE_INDIRECT
            | SYNC_CLEAR_UAV
            | SYNC_BUILD_RTAS
            | SYNC_COPY_RTAS;

        if !no_intervening_work
            || prev.span != live_span
            || prev.generation == 0
            || prev.frame != frame
            || prev.is_compute != is_compute
            || has_split(t.sync)
            || t.flags != 0
            || t.discards_contents()
            || t.sync[0] == SYNC_NONE
            || t.layout[0] == LAYOUT_UNDEFINED
            || t.access[0] == ACCESS_NO_ACCESS
            || is_compute_queue_layout(t.layout[0])
            || (is_compute && Self::is_compute_only_illegal_layout(t.layout[0]))
            || prev.layout != t.layout[0]
            || (prev.access_after & EXCLUSIVE_WRITE_ACCESS) == 0
            || (prev.access_after & !(EXCLUSIVE_WRITE_ACCESS | ACCESS_DEPTH_STENCIL_READ)) != 0
            || prev.sync_after == SYNC_NONE
            || prev.sync_after == SYNC_SPLIT
            || prev.sync_after == SYNC_ALL
        {
            return false;
        }
        if is_compute
            && ((prev.sync_after & !COMPUTE_LEGAL_SYNC) != 0
                || (rt_active
                    && Self::is_uav_layout(t.layout[0])
                    && (prev.sync_after & SYNC_RAYTRACING) == 0))
        {
            return false;
        }
        let strictly_narrower = t.sync[0] == SYNC_ALL
            || ((t.sync[0] & SYNC_ALL) == 0
                && t.sync[0] != prev.sync_after
                && (expand_sync(prev.sync_after) & !expand_sync(t.sync[0])) == 0);
        if !strictly_narrower {
            return false;
        }
        let concrete_common =
            t.access[0] == ACCESS_COMMON && !is_multi_access_layout(t.layout[0]);
        let access_match = prev.access_after == t.access[0]
            || concrete_common
            || ((t.access[0] & !prev.access_after) == 0
                && (t.access[0] & EXCLUSIVE_WRITE_ACCESS) != 0);
        if !access_match {
            return false;
        }
        let target_access = if concrete_common { prev.access_after } else { t.access[0] };
        if !super::pair_legal(prev.sync_after, target_access, t.layout[0]) {
            return false;
        }
        t.sync[0] = prev.sync_after;
        if concrete_common {
            t.access[0] = prev.access_after;
        }
        true
    }

    fn record_inline_entry(
        &mut self,
        frame: u64,
        generation: u64,
        is_compute: bool,
        rt_active: bool,
        t: &Texture,
        live_span: Span,
    ) {
        let res = t.resource as usize;
        if res == 0 {
            return;
        }
        let key = (res, t.sub);
        // Once a discard/UNDEFINED acquisition (`layout[0] == UNDEFINED` or `flags == 1`)
        // finishes, the resource IS in concrete `layout[1]`, so seed outgoing exclusive-write
        // state while still evicting `layout[1] == UNDEFINED`, `SYNC_SPLIT`, `SYNC_NONE`,
        // unknown flags (`flags & !1 != 0`), and compute-queue layouts.
        if t.sync[1] == SYNC_SPLIT
            || t.sync[1] == SYNC_NONE
            || t.layout[1] == LAYOUT_UNDEFINED
            || (t.flags & !1) != 0
            || is_compute_queue_layout(t.layout[1])
            || (is_compute && Self::is_compute_only_illegal_layout(t.layout[1]))
        {
            self.entries.remove(&key);
            return;
        }
        let Some(concrete_access) = cross_list_concrete_write_access(t.layout[1], t.access[1])
        else {
            self.entries.remove(&key);
            return;
        };
        let safe_sync =
            cross_list_safe_write_sync(t.layout[1], t.sync[1], is_compute, rt_active);
        if safe_sync == SYNC_NONE
            || safe_sync == SYNC_SPLIT
            || safe_sync == SYNC_ALL
            || !super::pair_legal(safe_sync, concrete_access, t.layout[1])
        {
            self.entries.remove(&key);
            return;
        }
        if live_span.is_some() {
            self.spans.entry(res).or_insert((frame, live_span));
        }
        self.entries.insert(
            key,
            CrossListEntry {
                layout: t.layout[1],
                sync_after: safe_sync,
                access_after: concrete_access,
                is_compute,
                span: live_span,
                frame,
                generation,
            },
        );
    }

    /// Narrows and records final texture states from an inline `loom` barrier flush using
    /// order-independent stage-complete write sync scopes (never weakens `id=1334`
    /// layout matching, `id=1331` access legality, or UAV stage coverage).
    pub(crate) fn handoff_inline_batch(
        &mut self,
        frame: u64,
        is_compute: bool,
        rt_active: bool,
        globals: &[Global],
        textures: &mut [Texture],
    ) -> u64 {
        self.maybe_rotate_frame(frame);
        if self.last_queue_is_compute.is_some_and(|prev_q| prev_q != is_compute) {
            self.entries.clear();
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        self.last_queue_is_compute = Some(is_compute);
        if self.apply_global_invalidations(globals) {
            return 0;
        }
        let generation = self.generation.max(1);
        let mut narrowed = 0u64;
        for t in textures.iter_mut() {
            let res = t.resource as usize;
            if res == 0 {
                continue;
            }
            let key = (res, t.sub);
            let live_span = Self::span_of_parts(&self.spans, frame, t.resource);
            if let Some(prev) = self.entries.get(&key).copied()
                && Self::narrow_tex_from_prev(
                    t,
                    prev,
                    live_span,
                    frame,
                    is_compute,
                    rt_active,
                    true,
                )
            {
                narrowed += 1;
            }
            self.record_inline_entry(frame, generation, is_compute, rt_active, t, live_span);
        }
        narrowed
    }

    /// Records final texture states from an inline `loom` barrier flush using
    /// order-independent stage-complete write sync scopes (never weakens `id=1334`
    /// layout matching or UAV stage coverage).
    #[cfg(test)]
    pub(crate) fn observe_inline_batch(
        &mut self,
        frame: u64,
        is_compute: bool,
        rt_active: bool,
        globals: &[Global],
        textures: &[Texture],
    ) {
        self.maybe_rotate_frame(frame);
        if self.last_queue_is_compute.is_some_and(|prev_q| prev_q != is_compute) {
            self.entries.clear();
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        self.last_queue_is_compute = Some(is_compute);
        if self.apply_global_invalidations(globals) {
            return;
        }
        let generation = self.generation.max(1);
        for t in textures {
            let live_span = Self::span_of_parts(&self.spans, frame, t.resource);
            self.record_inline_entry(frame, generation, is_compute, rt_active, t, live_span);
        }
    }

    /// Clears persisted entries after an external/present/DLSS/swapchain transition.
    pub(crate) fn invalidate_external(&mut self) {
        self.entries.clear();
        self.generation = self.generation.wrapping_add(1).max(1);
    }

    /// Records zero-COM backing spans already computed in `barriers.rs` for this frame.
    pub(crate) fn note_spans(&mut self, frame: u64, res_spans: &[(usize, Span)]) {
        if res_spans.is_empty() {
            return;
        }
        self.maybe_rotate_frame(frame);
        for &(res, span) in res_spans {
            if res != 0 && span.is_some() {
                if let Some(&(_, old_span)) = self.spans.get(&res)
                    && old_span != span
                {
                    // Pooled/recreated resource at the same address: invalidate entries cleanly.
                    self.entries.retain(|&(r, _), _| r != res);
                }
                self.spans.insert(res, (frame, span));
            }
        }
    }

    #[inline]
    fn span_of_parts(spans: &crate::host::FastMap<usize, (u64, Span)>, frame: u64, res_raw: *mut core::ffi::c_void) -> Span {
        if let Some(live) = super::discard_zero::pooled_span_from_raw(res_raw) {
            return Some(live);
        }
        let key = res_raw as usize;
        let &(rec_frame, span) = spans.get(&key)?;
        if frame == 0 || rec_frame + 1 >= frame {
            span
        } else {
            None
        }
    }

    /// Looks up the backing span for `res_raw`, preferring live `poolheap` lookup first
    /// (preventing ABA for pooled textures) and accepting cached committed spans only from
    /// the current/previous frame (immune to fenced retirement reuse).
    #[inline]
    pub(crate) fn span_of(&self, frame: u64, res_raw: *mut core::ffi::c_void) -> Span {
        Self::span_of_parts(&self.spans, frame, res_raw)
    }

    /// Pure lookup helper used in tests without touching live `poolheap` globals.
    #[cfg(test)]
    pub(crate) fn cached_span_of(&self, frame: u64, res_raw: usize) -> Span {
        let &(rec_frame, span) = self.spans.get(&res_raw)?;
        (frame == 0 || rec_frame + 1 >= frame).then_some(span).flatten()
    }

    /// Narrows cold `SYNC_ALL` `sync[0]` on textures inside the same frame/queue when
    /// prior state matches exact `(layout, access)` (or concrete single-purpose write
    /// layout with `ACCESS_COMMON`), `prev.access_after` is an exclusive single-producer
    /// write access (never a shared read-only state or mixed SRV+UAV access), span matches
    /// (ABA-safe), and bidirectional [`super::pair_legal`] accepts, then updates state.
    pub(crate) fn handoff_batch(
        &mut self,
        frame: u64,
        is_compute: bool,
        no_intervening_work: bool,
        globals: &[Global],
        textures: &mut [Texture],
    ) -> u64 {
        self.maybe_rotate_frame(frame);
        if self.last_queue_is_compute.is_some_and(|prev_q| prev_q != is_compute) {
            self.entries.clear();
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        self.last_queue_is_compute = Some(is_compute);
        if self.apply_global_invalidations(globals) {
            return 0;
        }
        let rt_active = crate::rt::active();
        let generation = self.generation.max(1);
        let mut narrowed = 0u64;
        for t in textures.iter_mut() {
            let res = t.resource as usize;
            if res == 0 {
                continue;
            }
            let key = (res, t.sub);
            let live_span = Self::span_of_parts(&self.spans, frame, t.resource);
            if let Some(prev) = self.entries.get(&key).copied()
                && Self::narrow_tex_from_prev(
                    t,
                    prev,
                    live_span,
                    frame,
                    is_compute,
                    rt_active,
                    no_intervening_work,
                )
            {
                narrowed += 1;
            }
            if t.sync[1] == SYNC_SPLIT
                || t.layout[1] == LAYOUT_UNDEFINED
                || (t.flags & !1) != 0
            {
                self.entries.remove(&key);
            } else {
                if live_span.is_some() {
                    self.spans.entry(res).or_insert((frame, live_span));
                }
                let persisted_sync = cross_list_safe_write_sync(
                    t.layout[1],
                    t.sync[1],
                    is_compute,
                    rt_active,
                );
                let persisted_access = if t.discards_contents() {
                    cross_list_concrete_write_access(t.layout[1], t.access[1]).unwrap_or(t.access[1])
                } else {
                    t.access[1]
                };
                self.entries.insert(
                    key,
                    CrossListEntry {
                        layout: t.layout[1],
                        sync_after: persisted_sync,
                        access_after: persisted_access,
                        is_compute,
                        span: live_span,
                        frame,
                        generation,
                    },
                );
            }
        }
        narrowed
    }
}

static CROSS_LIST_STATE: std::sync::Mutex<Option<CrossListResourceState>> =
    std::sync::Mutex::new(None);

/// Records same-frame zero-COM backing spans computed in `barriers.rs` so
/// [`record_batches`] can split-hoist dedicated committed textures accurately
/// without falsely treating them as `None`-aliased.
pub(super) fn note_resource_spans(res_spans: &[(usize, Span)]) {
    if res_spans.is_empty() {
        return;
    }
    let frame = crate::frame::current();
    let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get_or_insert_with(CrossListResourceState::default)
        .note_spans(frame, res_spans);
}

/// Plans AND applies alias-safe `SYNC_SPLIT` Begin/End placements directly into
/// coalesced `batches` (fixing the V6-E2 phantom DAG bug where `plan_split_hoists`
/// results were discarded while incrementing `C_RG_SPLITS_HOISTED`). Every emitted
/// Begin and End half is validated through bidirectional [`super::pair_legal`].
/// Returns `(applied_hoists, blocked)` for accurate telemetry matching emitted batches.
fn apply_split_hoists_with(
    scratch: &mut RecordBatchesScratch,
    span_of: impl Fn(*mut core::ffi::c_void) -> Span,
) -> (u64, u64) {
    let _zone = larp_tracy::zone_fine!("barrier_graph: apply_split_hoists");
    let n = scratch.merged_len;
    if n < 2 {
        return (0, 0);
    }
    let batches = &mut scratch.merged[..n];
    let dag = &mut scratch.dag;
    let accs = &mut scratch.accs;
    let has_global = &mut scratch.has_global;
    let targets = &mut scratch.targets;
    let active = &mut scratch.active;
    dag.clear();
    has_global.clear();
    targets.clear();
    active.clear();

    for batch in batches.iter() {
        accs.clear();
        has_global.push(!batch.globals.is_empty());
        for b in &batch.buffers {
            let span = span_of(b.resource);
            accs.push(PassAccess {
                dep: ResourceDep::buffer(b.resource as usize, b.offset, b.size, span),
                kind: if is_buffer_readonly_access(b.access[1]) {
                    PassAccessKind::Read
                } else {
                    PassAccessKind::Write
                },
            });
        }
        for t in &batch.textures {
            let span = span_of(t.resource);
            let kind = if t.discards_contents() || t.flags != 0 {
                PassAccessKind::DiscardWrite
            } else if is_tex_readonly_access(t.access[1]) {
                PassAccessKind::Read
            } else {
                PassAccessKind::Write
            };
            accs.push(PassAccess {
                dep: ResourceDep::texture(t.resource as usize, t.sub, span),
                kind,
            });
        }
        dag.add_pass(
            infer_pass_kind_from_slices(&batch.globals, &batch.buffers, &batch.textures),
            accs,
        );
    }

    let mut blocked = 0u64;
    for c in 1..n {
        if has_global[c] {
            continue;
        }
        for (slot, t) in batches[c].textures.iter().enumerate() {
            if has_split(t.sync)
                || t.sync[0] == SYNC_NONE
                || t.sync[1] == SYNC_NONE
                || !split_after_allowed(t, true)
                || t.flags != 0
                || t.discards_contents()
                || t.access[0] == ACCESS_NO_ACCESS
                || t.access[1] == ACCESS_NO_ACCESS
                || t.layout[0] == LAYOUT_UNDEFINED
                || t.layout[1] == LAYOUT_UNDEFINED
                || t.layout[0] == t.layout[1]
                || is_compute_queue_layout(t.layout[0])
                || is_compute_queue_layout(t.layout[1])
                || t.resource.is_null()
            {
                continue;
            }
            let span = span_of(t.resource);
            let dep = ResourceDep::texture(t.resource as usize, t.sub, span);
            if tex_conflicts_with_batch(dep, t.resource, span, &batches[c], Some(slot), &span_of) {
                blocked += 1;
                continue;
            }
            let last_conflict = (0..c).rev().find(|&j| {
                tex_conflicts_with_batch(dep, t.resource, span, &batches[j], None, &span_of)
            });
            let begin_batch = last_conflict.map_or(0, |p| p + 1);
            // V7-E2: hoist valid Begin/End pairs across >= 2 merged batches (`begin_batch < c`).
            if begin_batch >= c {
                blocked += 1;
                continue;
            }
            targets.push((begin_batch, c, slot));
            dag.add_barrier(begin_batch, c, *t, span);
        }
    }

    if targets.is_empty() {
        return (0, blocked);
    }

    // `rs.merged[0..n]` are back-to-back zero-draw barrier batches inside `record_batches`,
    // so `block_intervening_gfx = false` avoids falsely blocking `rt_to_ps` hoists across
    // sibling `RenderPass`-tagged barrier batches while `tex_conflicts_with_batch` still
    // enforces every resource/alias/discard hazard. `rs.dag.passes` retains real inferred
    // `PassKind`s for `evaluate_async_compute_window`.
    dag.plan_split_hoists_into(
        1,
        false,
        &mut scratch.hoist_placements,
        &mut scratch.hoist_intervening_spans,
    );
    let mut hoisted = 0u64;
    for p in scratch.hoist_placements.iter().copied() {
        let Some(end) = p.end else {
            blocked += 1;
            continue;
        };
        if !(p.hoisted
            && p.barrier_idx < targets.len()
            && split_pair_legal(p.begin, end))
        {
            blocked += 1;
            continue;
        }
        let (begin_batch, consumer_batch, tex_slot) = targets[p.barrier_idx];
        if begin_batch != p.begin_after_pass
            || consumer_batch != p.end_before_pass
            || begin_batch >= consumer_batch
            || consumer_batch >= n
            || tex_slot >= batches[consumer_batch].textures.len()
            || has_global[begin_batch..=consumer_batch].iter().any(|&g| g)
        {
            blocked += 1;
            continue;
        }
        let pb = dag.barriers[p.barrier_idx];
        let dep = ResourceDep::texture(pb.tex.resource as usize, pb.tex.sub, pb.span);
        if active
            .iter()
            .any(|&(b0, e0, d0)| begin_batch <= e0 && b0 <= consumer_batch && dep.conflicts_with(d0))
        {
            blocked += 1;
            continue;
        }
        if (begin_batch..consumer_batch).any(|idx| {
            tex_conflicts_with_batch(dep, pb.tex.resource, pb.span, &batches[idx], None, &span_of)
        }) || tex_conflicts_with_batch(
            dep,
            pb.tex.resource,
            pb.span,
            &batches[consumer_batch],
            Some(tex_slot),
            &span_of,
        ) {
            blocked += 1;
            continue;
        }
        batches[begin_batch].textures.push(p.begin);
        batches[consumer_batch].textures[tex_slot] = end;
        active.push((begin_batch, consumer_batch, dep));
        hoisted += 1;
    }
    (hoisted, blocked)
}

/// Conservative check returning `false` only when `batch` is guaranteed to emit
/// zero D3D12 `Barrier()` calls (empty, or with `graph_on`, only `SYNC_NONE`
/// globals that [`optimize_globals_inner`] drops and pure non-split RAR buffer
/// entries; texture barriers are always preserved per S-01).
#[inline]
fn batch_has_effective_barriers(batch: &Batch, graph_on: bool) -> bool {
    if !graph_on {
        return !batch.globals.is_empty()
            || !batch.buffers.is_empty()
            || !batch.textures.is_empty();
    }
    if batch
        .globals
        .iter()
        .any(|g| g.sync[0] != SYNC_NONE && g.sync[1] != SYNC_NONE)
    {
        return true;
    }
    if batch.buffers.iter().any(|b| {
        has_split(b.sync)
            || !is_buffer_readonly_access(b.access[0])
            || !is_buffer_readonly_access(b.access[1])
    }) {
        return true;
    }
    !batch.textures.is_empty()
}

/// Conservative check returning `false` only when [`record_batches`] is guaranteed
/// to emit zero D3D12 `Barrier()` calls across all `batches`.
#[inline]
pub(crate) fn batches_have_effective_barriers(batches: &[Batch]) -> bool {
    let graph_on = on();
    batches.iter().any(|b| batch_has_effective_barriers(b, graph_on))
}

/// Coalesces and records a slice of consecutive folded `Batch`es (e.g. `host.rs`
/// `PreludeWork::TitleBarriers`) with zero per-frame heap allocations via TLS scratch.
pub(super) fn record_batches(list7: &ID3D12GraphicsCommandList7, batches: &[Batch]) {
    if batches.is_empty() {
        return;
    }
    if !on() {
        for batch in batches {
            batch.record(list7);
        }
        return;
    }
    let _zone = larp_tracy::zone_fine!("barrier_graph: record_batches");
    thread_local! {
        static SCRATCH: std::cell::RefCell<RecordBatchesScratch> = Default::default();
    }
    SCRATCH.with_borrow_mut(|rs| {
        rs.clear_merged();
        for batch in batches {
            if !batch_has_effective_barriers(batch, true) {
                if !batch.globals.is_empty() {
                    count(C_GLOBALS_MERGED, batch.globals.len() as u64);
                }
                if !batch.buffers.is_empty() {
                    count(C_BUFFERS_RAR, batch.buffers.len() as u64);
                }
                if !batch.textures.is_empty() {
                    count(C_TEXTURES_RAR, batch.textures.len() as u64);
                }
                continue;
            }
            if rs.pending.is_empty() {
                rs.pending.globals.extend_from_slice(&batch.globals);
                rs.pending.buffers.extend_from_slice(&batch.buffers);
                rs.pending.textures.extend_from_slice(&batch.textures);
                continue;
            }
            if !try_merge_slices(
                &mut rs.pending.globals,
                &mut rs.pending.buffers,
                &mut rs.pending.textures,
                &mut rs.pending.plan,
                &batch.globals,
                &batch.buffers,
                &batch.textures,
            ) {
                rs.flush_pending();
                rs.pending.globals.extend_from_slice(&batch.globals);
                rs.pending.buffers.extend_from_slice(&batch.buffers);
                rs.pending.textures.extend_from_slice(&batch.textures);
            }
        }
        if !rs.pending.is_empty() {
            rs.flush_pending();
        }
        let is_compute = crate::queues::compute_queue()
            && unsafe { list7.GetType() }
                == windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;
        let frame = crate::frame::current();
        let (hoisted, blocked, cross_narrowed, planned_passes) = {
            let epoch = CROSS_LIST_EPOCH.load(Acquire);
            let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
            let xstate = guard.get_or_insert_with(CrossListResourceState::default);
            // V7-E2: persist exact per-resource state across `record_batches()` calls
            // within the same frame/queue (settled default-ON; retired `LARP_RG_CROSS_LIST`),
            // invalidating cleanly on frame advance, queue switch, epoch bump, resource
            // destroy/recreate, or explicit global `SYNC_ALL`.
            xstate.sync_epoch(epoch);
            let mut narrow_sum = 0u64;
            for m in &mut rs.merged[..rs.merged_len] {
                // `BNT-196`: pass `no_intervening_work = false` because `record_batches()`
                // runs across separate folded command lists (and parallel prelude threads)
                // without bumping `CROSS_LIST_EPOCH` on intervening draw/dispatch/copy lists;
                // narrowing `SYNC_ALL / ACCESS_COMMON` down to `prev.sync_after` dropped waits
                // on intervening GPU writes (`nvlddmkm 153` / `0x887A0005` on Maxwell/Turing).
                narrow_sum += xstate.handoff_batch(
                    frame,
                    is_compute,
                    false,
                    &m.globals,
                    &mut m.textures,
                );
            }
            CROSS_LIST_NONEMPTY.store(!xstate.entries.is_empty(), Release);
            let (h, b) = if render_graph_split_on() && rs.merged_len >= 2 && !is_compute {
                apply_split_hoists_with(rs, |raw| xstate.span_of(frame, raw))
            } else {
                rs.dag.clear();
                (0, 0)
            };
            // NS3-3.2: zero-alloc O(N) pre-check before touching `BridgeSolver` or
            // `FrameGraph::compile`. Early-out completely when batches touch disjoint
            // resources AND no async compute planning can act (e.g. `LARP_ONE_QUEUE=1`,
            // `is_compute`, or Graphics-only batches), avoiding `+0.45..+0.70 ms/f` CPU Prep!
            rs.last_schedule = None;
            rs.bridge_meta.clear();
            rs.rg_meta.clear();
            rs.solved_bridges.clear();
            let mut pp = 0u64;
            if rs.merged_len >= 2 {
                let one_queue = crate::queues::for_kind(2) == crate::queues::GRAPHICS;
                let (has_cross_batch_overlap, can_plan_async) = merged_batches_need_rg(
                    &rs.merged[..rs.merged_len],
                    is_compute,
                    one_queue,
                    rg_async_overlap_on(),
                );
                if has_cross_batch_overlap {
                    solve_merged_batches_with_bridge_solver(
                        &mut rs.merged[..rs.merged_len],
                        is_compute,
                        &mut rs.bridge_solver,
                        &mut rs.seg_initial,
                        &mut rs.seg_boundaries,
                        &mut rs.solved_bridges,
                        &mut rs.seg_res_ids,
                        &mut rs.bridge_meta,
                    );
                }
                if can_plan_async {
                    lower_merged_batches_to_frame_graph_into(
                        &rs.merged[..rs.merged_len],
                        is_compute,
                        &mut rs.rg_meta,
                        &mut rs.rg_fg,
                        &mut rs.rg_spare_passes,
                        &mut rs.rg_res_ids,
                    );
                    let cfg = rg::ScheduleConfig {
                        enable_sync_split: false,
                        enable_clustering: false,
                        enable_async_compute: true,
                        enable_aliasing: false,
                        dlss_rr_active: false,
                        unified_tier2_heap: true,
                        async_cost_model: rg::AsyncCostModel {
                            min_dispatches: 2,
                            min_window_gpu_us: 0,
                            fence_overhead_us: 0,
                            allow_cross_submit_overlap: false,
                        },
                    };
                    if let Ok(sched) = rs
                        .rg_fg
                        .compile_with_scratch(&cfg, &mut rs.rg_compile_scratch)
                    {
                        pp = sched.passes.len() as u64;
                        count(C_RG_SCHEDULES_EXECUTED, 1);
                        if sched.metrics.async_windows > 0 {
                            count(C_RG_ASYNC_PLANNED_WINDOWS, sched.metrics.async_windows as u64);
                        }
                        rs.last_schedule = Some(sched);
                    }
                    rs.rg_fg.reset_for_reuse(&mut rs.rg_spare_passes);
                }
            }
            (h, b, narrow_sum, pp)
        };
        let mut bridge_lists_recorded = 0u64;
        let mut bridge_layout_reconciled = 0u64;
        for k in 0..rs.merged_len {
            let m = &rs.merged[k];
            super::record(list7, &m.globals, &m.buffers, &m.textures);
            if k + 1 < rs.merged_len {
                let mut emitted = false;
                if let Some(bridge) = rs
                    .solved_bridges
                    .iter()
                    .find(|b| b.after_segment == k && b.before_segment == k + 1)
                {
                    emitted |= splice_bridge_plan_ops(
                        list7,
                        is_compute,
                        &rs.merged[..=k],
                        &rs.merged[k + 1],
                        bridge,
                        &rs.bridge_meta,
                        &mut rs.bridge_globals,
                        &mut rs.bridge_buffers,
                        &mut rs.bridge_textures,
                    );
                }
                if !emitted
                    && let Some(sched) = rs.last_schedule.as_ref()
                {
                    emitted = splice_uncovered_bridge_ops(
                        list7,
                        is_compute,
                        &rs.merged[..=k],
                        k,
                        &rs.merged[k + 1],
                        sched,
                        &rs.rg_meta,
                        &mut rs.bridge_globals,
                        &mut rs.bridge_buffers,
                        &mut rs.bridge_textures,
                    );
                }
                if emitted {
                    bridge_lists_recorded += 1;
                    bridge_layout_reconciled += rs
                        .bridge_textures
                        .iter()
                        .filter(|t| t.layout[0] != t.layout[1])
                        .count() as u64;
                }
            }
        }
        count(C_RG_PASS_GRAPH_PASSES, planned_passes);
        count(C_RG_SPLITS_HOISTED, hoisted);
        count(C_RG_SYNC_SPLITS_EMITTED, hoisted);
        count(C_SPLITS_KEPT, hoisted);
        count(C_RG_SPLITS_BLOCKED, blocked);
        count(C_RG_CROSS_LIST_NARROWED, cross_narrowed);
        count(C_RG_BRIDGE_LISTS_EMITTED, bridge_lists_recorded);
        count(C_RG_BRIDGE_LAYOUT_RECONCILED, bridge_layout_reconciled);
        count(C_BATCHES_SAVED, batches.len().saturating_sub(rs.merged_len) as u64);
    });
}

// ---- Alias-safe SYNC_SPLIT hoisting & RenderGraph pass-level DAG ------------

/// Normalizes a non-`SYNC_SPLIT` D3D12 sync mask so `SYNC_ALL` is never combined
/// with narrower sync bits (D3D12 Enhanced Barriers spec invariant).
#[inline(always)]
pub(super) const fn normalize_sync_all(sync: u32) -> u32 {
    if (sync & SYNC_ALL) != 0 {
        SYNC_ALL
    } else {
        sync
    }
}

/// True for `D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_*` layouts that must stay unsplit
/// on Direct lists so `host::sanitize_direct_bracket_pair` (`GH #14`) can remap
/// async-compute -> direct transitions cleanly without violating D3D12 split matching.
#[inline(always)]
pub(super) const fn is_compute_queue_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMPUTE_COMMON
            | LAYOUT_COMPUTE_GENERIC_READ
            | LAYOUT_COMPUTE_UNORDERED_ACCESS
            | LAYOUT_COMPUTE_SHADER_RESOURCE
            | LAYOUT_COMPUTE_COPY_SOURCE
            | LAYOUT_COMPUTE_COPY_DEST
    )
}

/// Exact subresource or byte-interval range for a RenderGraph dependency edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResourceRange {
    TextureSub([u32; 6]),
    BufferBytes { offset: u64, size: u64 },
}

impl ResourceRange {
    /// True iff two ranges on the SAME resource overlap.
    #[inline]
    pub(crate) fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::TextureSub(a), Self::TextureSub(b)) => sub_ranges_overlap(a, b),
            (
                Self::BufferBytes { offset: a_off, size: a_sz },
                Self::BufferBytes { offset: b_off, size: b_sz },
            ) => {
                if a_sz == 0 || b_sz == 0 {
                    return false;
                }
                if a_sz == u64::MAX || b_sz == u64::MAX {
                    return true;
                }
                let a_end = a_off.saturating_add(a_sz);
                let b_end = b_off.saturating_add(b_sz);
                a_off < b_end && b_off < a_end
            }
            // Mismatched kinds on the same resource pointer fail closed.
            _ => true,
        }
    }

    /// True iff `self` completely covers `other` on the same resource.
    #[inline]
    pub(crate) fn covers(self, other: Self) -> bool {
        match (self, other) {
            (Self::TextureSub(a), Self::TextureSub(b)) => range_covers(a, b),
            (
                Self::BufferBytes { offset: a_off, size: a_sz },
                Self::BufferBytes { offset: b_off, size: b_sz },
            ) => {
                if a_sz == u64::MAX {
                    return true;
                }
                if b_sz == u64::MAX {
                    return false;
                }
                let a_end = a_off.saturating_add(a_sz);
                let b_end = b_off.saturating_add(b_sz);
                a_off <= b_off && b_end <= a_end
            }
            _ => false,
        }
    }
}

/// Exact `(resource, subresource/byte_range, poolheap_span)` dependency descriptor
/// used by RenderGraph split hoisting and pass-liveness analysis (`V5-D3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResourceDep {
    pub(crate) resource: usize,
    pub(crate) range: ResourceRange,
    pub(crate) span: Span,
}

impl ResourceDep {
    #[inline]
    pub(crate) const fn texture(resource: usize, sub: [u32; 6], span: Span) -> Self {
        Self { resource, range: ResourceRange::TextureSub(sub), span }
    }

    #[inline]
    pub(crate) const fn buffer(resource: usize, offset: u64, size: u64, span: Span) -> Self {
        Self { resource, range: ResourceRange::BufferBytes { offset, size }, span }
    }

    /// True iff `self` and `other` may alias the same GPU memory:
    /// - Same non-null `resource`: exact subresource / byte-range overlap check
    ///   (disjoint mips/slices or disjoint buffer byte slices do NOT conflict!).
    /// - Distinct resources (or null): exact backing `poolheap_span` / `committed_span`
    ///   overlap via `discard_zero::meet` (`None` fails closed).
    #[inline]
    pub(crate) fn conflicts_with(self, other: Self) -> bool {
        if self.resource != 0 && self.resource == other.resource {
            return self.range.overlaps(other.range);
        }
        meet(self.span, other.span)
    }
}

/// Returns `true` iff `tex` may be split into a `SYNC_SPLIT` Begin/End pair across
/// intervening non-graphics dispatches/barriers whose backing alias spans are listed
/// in `intervening_spans`.
///
/// Respects `discard_zero::meet` so textures sharing an overlapping `poolheap` byte
/// span (or conservative slab-wide `pooled_span` / unknown `None` span) are never
/// hoisted across each other, while disjoint `committed_span`s or distinct heap spans
/// may be hoisted safely. Also rejects `COMPUTE_QUEUE_*` layouts (`GH #14` direct-bracket
/// invariant) and `DISCARD` / `LAYOUT_UNDEFINED` / `ACCESS_NO_ACCESS` transitions.
#[cfg(test)]
pub(super) fn can_split_across(
    tex: &Texture,
    tex_span: Span,
    intervening_spans: &[Span],
    intervening_has_discard: bool,
    intervening_has_gfx: bool,
) -> bool {
    can_split_across_with(
        tex,
        tex_span,
        intervening_spans,
        intervening_has_discard,
        intervening_has_gfx,
        false,
    )
}

/// Variant of [`can_split_across`] parameterized by `allow_rt_dsv_all_shading`
/// (`true` ONLY across provably non-texture-reading work such as zero-draw
/// `record_batches` preludes, buffer-only `clamp_before` dispatches, and non-reading
/// barrier merge flushes).
pub(super) fn can_split_across_with(
    tex: &Texture,
    tex_span: Span,
    intervening_spans: &[Span],
    intervening_has_discard: bool,
    intervening_has_gfx: bool,
    allow_rt_dsv_all_shading: bool,
) -> bool {
    if intervening_has_gfx
        || intervening_has_discard
        || tex.flags != 0
        || tex.discards_contents()
        || has_split(tex.sync)
        || tex.sync[0] == SYNC_NONE
        || tex.sync[1] == SYNC_NONE
        || tex.access[0] == ACCESS_NO_ACCESS
        || tex.access[1] == ACCESS_NO_ACCESS
        || tex.layout[0] == LAYOUT_UNDEFINED
        || tex.layout[1] == LAYOUT_UNDEFINED
        || tex.layout[0] == tex.layout[1]
        || !split_after_allowed(tex, allow_rt_dsv_all_shading)
        || is_compute_queue_layout(tex.layout[0])
        || is_compute_queue_layout(tex.layout[1])
    {
        return false;
    }
    !intervening_spans.iter().any(|&other| meet(tex_span, other))
}

/// Splits a validated texture barrier into matching D3D12 Enhanced Barriers `SYNC_SPLIT`
/// `(begin, end)` halves sharing identical `access`, `layout`, `resource`, and `sub`,
/// normalizing `SYNC_ALL` on `begin.sync[0]` so `SYNC_ALL` is never combined with other bits.
#[inline]
pub(crate) fn hoist_split_pair(tex: Texture) -> (Texture, Texture) {
    let s0 = normalize_sync_all(tex.sync[0]);
    let s1 = normalize_sync_all(tex.sync[1]);
    let begin = Texture { sync: [s0, SYNC_SPLIT], flags: 0, ..tex };
    let end = Texture { sync: [SYNC_SPLIT, s1], flags: 0, ..tex };
    (begin, end)
}

/// Looks up the backing [`Span`] for `res_raw` inside `res_spans`, falling back to
/// `discard_zero::pooled_span_from_raw` (`None` fail-closed if unknown).
#[inline]
pub(super) fn lookup_tex_span(res_raw: *mut core::ffi::c_void, res_spans: &[(usize, Span)]) -> Span {
    let key = res_raw as usize;
    if key == 0 {
        return None;
    }
    if let Some(&(_, span)) = res_spans.iter().find(|&&(k, _)| k == key) {
        return span;
    }
    super::discard_zero::pooled_span_from_raw(res_raw)
}

/// Live RenderGraph `SYNC_SPLIT` hoisting pass for `loom::Pending` right before a
/// compute dispatch or non-discard non-graphics barrier flush (`V5-D3`).
///
/// Validates each candidate graphics-only-consumer texture barrier through
/// [`can_split_across`] against exact `(resource, subresource/byte_range, poolheap_span)`
/// dependencies of all sibling pending texture & buffer barriers, any extra
/// `intervening_buffers` / `intervening_textures`, and all already-open `split_texs`,
/// then splits validated barriers via [`hoist_split_pair`]. Zero heap allocation on
/// steady-state batches (`<= 32` peers).
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn hoist_split_textures_for_dispatch(
    buffers: &[Buffer],
    textures: &mut [Texture],
    res_spans: &[(usize, Span)],
    intervening_buffers: &[Buffer],
    intervening_textures: &[Texture],
    intervening_res_spans: &[(usize, Span)],
    intervening_has_discard: bool,
    split_texs: &mut Vec<Texture>,
    split_tex_spans: &mut Vec<Span>,
    split_tex_bloom: &mut u64,
    ptr_bloom: impl Fn(*mut core::ffi::c_void) -> u64,
) -> u32 {
    hoist_split_textures_for_dispatch_with(
        buffers,
        textures,
        res_spans,
        intervening_buffers,
        intervening_textures,
        intervening_res_spans,
        intervening_has_discard,
        false,
        split_texs,
        split_tex_spans,
        split_tex_bloom,
        ptr_bloom,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hoist_split_textures_for_dispatch_with(
    buffers: &[Buffer],
    textures: &mut [Texture],
    res_spans: &[(usize, Span)],
    intervening_buffers: &[Buffer],
    intervening_textures: &[Texture],
    intervening_res_spans: &[(usize, Span)],
    intervening_has_discard: bool,
    allow_rt_dsv_all_shading: bool,
    split_texs: &mut Vec<Texture>,
    split_tex_spans: &mut Vec<Span>,
    split_tex_bloom: &mut u64,
    ptr_bloom: impl Fn(*mut core::ffi::c_void) -> u64,
) -> u32 {
    const STACK_CAP: usize = 32;
    let len = textures.len();
    if len == 0 {
        return 0;
    }
    let mut hoisted = 0u32;
    let mut blocked = 0u32;
    for i in 0..len {
        let t = textures[i];
        // Quick skip for non-eligible or already-split barriers before gathering peer spans.
        if has_split(t.sync)
            || t.sync[0] == SYNC_NONE
            || t.sync[1] == SYNC_NONE
            || !split_after_allowed(&t, allow_rt_dsv_all_shading)
        {
            continue;
        }
        let span_i = lookup_tex_span(t.resource, res_spans);
        let dep_i = ResourceDep::texture(t.resource as usize, t.sub, span_i);
        let mut stack = [None; STACK_CAP];
        let mut stack_n = 0usize;
        let mut overflow: Option<Vec<Span>> = None;
        let mut direct_conflict = false;
        let mut push_span = |other_span: Span| {
            if let Some(ref mut v) = overflow {
                v.push(other_span);
            } else if stack_n < STACK_CAP {
                stack[stack_n] = other_span;
                stack_n += 1;
            } else {
                let mut v = Vec::with_capacity(STACK_CAP * 2);
                v.extend_from_slice(&stack);
                v.push(other_span);
                overflow = Some(v);
            }
        };
        // Check pooled buffers in the same batch or intervening batch: only pooled buffers
        // (tracked in `poolheap::span_of`) can alias a pooled texture's backing heap!
        for b in buffers.iter().chain(intervening_buffers.iter()) {
            if let Some(b_span) = super::discard_zero::pooled_span_from_raw(b.resource) {
                let b_dep = ResourceDep::buffer(b.resource as usize, b.offset, b.size, Some(b_span));
                if dep_i.conflicts_with(b_dep) {
                    direct_conflict = true;
                    break;
                }
                push_span(Some(b_span));
            }
        }
        let mut push_peer = |other_res: *mut core::ffi::c_void,
                             other_sub: [u32; 6],
                             other_span: Span,
                             other_is_discard: bool|
         -> bool {
            // A discard or flagged texture barrier blocks candidate `i` only when it is
            // null, targets the same resource (even a disjoint subresource), has an
            // unknown span, or overlaps `span_i` — never unrelated non-aliasing siblings.
            if other_is_discard
                && (other_res.is_null()
                    || other_res == t.resource
                    || other_span.is_none()
                    || meet(span_i, other_span))
            {
                return true;
            }
            let other_dep = ResourceDep::texture(other_res as usize, other_sub, other_span);
            if other_dep.resource != 0 && other_dep.resource == dep_i.resource {
                // Same resource: overlapping subresources conflict immediately; disjoint
                // subresources on the same texture do NOT block split hoisting.
                return other_dep.range.overlaps(dep_i.range);
            }
            push_span(other_span);
            false
        };
        if !direct_conflict {
            for (j, other) in textures.iter().enumerate() {
                if j == i {
                    continue;
                }
                let span_j = lookup_tex_span(other.resource, res_spans);
                let is_discard = other.discards_contents() || other.flags != 0;
                if push_peer(other.resource, other.sub, span_j, is_discard) {
                    direct_conflict = true;
                    break;
                }
            }
        }
        if !direct_conflict {
            for other in intervening_textures {
                let span_o = lookup_tex_span(other.resource, intervening_res_spans);
                let is_discard = other.discards_contents() || other.flags != 0;
                if push_peer(other.resource, other.sub, span_o, is_discard) {
                    direct_conflict = true;
                    break;
                }
            }
        }
        if !direct_conflict {
            for (k, st) in split_texs.iter().enumerate() {
                let st_span = split_tex_spans.get(k).copied().unwrap_or(None);
                let is_discard = st.discards_contents() || st.flags != 0;
                if push_peer(st.resource, st.sub, st_span, is_discard) {
                    direct_conflict = true;
                    break;
                }
            }
        }
        if direct_conflict {
            blocked += 1;
            continue;
        }
        let peers: &[Span] = match overflow.as_deref() {
            Some(v) => v,
            None => &stack[..stack_n],
        };
        if !can_split_across_with(
            &t,
            span_i,
            peers,
            intervening_has_discard,
            false,
            allow_rt_dsv_all_shading,
        ) {
            blocked += 1;
            continue;
        }
        let (begin, end) = hoist_split_pair(t);
        if !split_pair_legal(begin, end) {
            blocked += 1;
            continue;
        }
        textures[i] = begin;
        *split_tex_bloom |= ptr_bloom(t.resource);
        split_texs.push(end);
        split_tex_spans.push(span_i);
        hoisted += 1;
    }
    count(C_RG_SPLITS_HOISTED, u64::from(hoisted));
    count(C_RG_SYNC_SPLITS_EMITTED, u64::from(hoisted));
    count(C_RG_SPLITS_BLOCKED, u64::from(blocked));
    hoisted
}

/// Kind of pass node inside [`RenderGraphDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassKind {
    #[allow(dead_code)]
    RenderPass,
    #[allow(dead_code)]
    ComputePass,
    #[allow(dead_code)]
    CopyPass,
    #[allow(dead_code)]
    RtBuildPass,
    #[allow(dead_code)]
    RayTracePass,
    BarrierPass,
}

/// Read/write access classification for a RenderGraph pass edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassAccessKind {
    Read,
    Write,
    DiscardWrite,
}

/// One resource access edge attached to a [`PassNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassAccess {
    pub(crate) dep: ResourceDep,
    pub(crate) kind: PassAccessKind,
}

/// Pass-level texture transition registered between producer `producer_pass` and
/// consumer `consumer_pass` for `SYNC_SPLIT` hoisting analysis.
#[derive(Clone, Copy)]
pub(crate) struct PassBarrier {
    pub(crate) producer_pass: usize,
    pub(crate) consumer_pass: usize,
    pub(crate) tex: Texture,
    pub(crate) span: Span,
}

/// Result of [`RenderGraphDag::plan_split_hoists`] for one transition.
#[derive(Clone, Copy)]
pub(crate) struct SplitHoistPlacement {
    pub(crate) barrier_idx: usize,
    pub(crate) begin_after_pass: usize,
    pub(crate) end_before_pass: usize,
    pub(crate) hoisted: bool,
    pub(crate) begin: Texture,
    pub(crate) end: Option<Texture>,
}

/// Lightweight pass node stored in [`RenderGraphDag`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PassNode {
    pub(crate) kind: PassKind,
    pub(crate) accesses_start: u32,
    pub(crate) accesses_len: u32,
    pub(crate) has_discard: bool,
    /// Optional owning submission `run_idx` (`u32::MAX` when untagged).
    pub(crate) run_idx: u32,
    /// Optional owning list type (`0` = unknown, `1` = direct, `2` = compute).
    pub(crate) list_kind: u8,
}

/// Formal per-pass proof that a render-target or texture subresource range is
/// completely overwritten without observing prior texels (`V5-D3`).
///
/// Every guard must hold (fail-closed) before a discard-clear can be elided
/// under opt-in `LARP_DAG_OVERWRITE_ELIDE=1`:
/// - `full_viewport_scissor`: viewport and scissor cover `[0..extent.0, 0..extent.1]`
/// - `opaque_all_channels`: blending disabled and color write mask is full `0xF`
///   (or full depth+stencil write for depth targets)
/// - `no_depth_stencil_reject`: depth/stencil test cannot reject pixels
/// - `no_shader_discard`: pixel shader contains no `discard`/clip/early-out kill
/// - `fullscreen_or_title_clear`: fullscreen opaque draw or explicit title clear
/// - `single_sample`: MSAA sample count is `1` (Ampere DCC/MSAA safety)
/// - `full_plane_coverage`: covers all planes of dual-plane depth+stencil formats
/// - `no_partial_load`: does not observe/load prior texels (no RMW/partial load)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FullOverwriteProof {
    pub(crate) resource: usize,
    pub(crate) sub: [u32; 6],
    pub(crate) extent: (u32, u32),
    pub(crate) full_viewport_scissor: bool,
    pub(crate) opaque_all_channels: bool,
    pub(crate) no_depth_stencil_reject: bool,
    pub(crate) no_shader_discard: bool,
    pub(crate) fullscreen_or_title_clear: bool,
    pub(crate) single_sample: bool,
    pub(crate) full_plane_coverage: bool,
    pub(crate) no_partial_load: bool,
}

impl FullOverwriteProof {
    /// Constructs a verified full-overwrite proof for an explicit title
    /// `ClearRenderTargetView` / `ClearDepthStencilView` covering `sub`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn title_clear(resource: usize, sub: [u32; 6], extent: (u32, u32)) -> Self {
        Self {
            resource,
            sub,
            extent,
            full_viewport_scissor: true,
            opaque_all_channels: true,
            no_depth_stencil_reject: true,
            no_shader_discard: true,
            fullscreen_or_title_clear: true,
            single_sample: true,
            full_plane_coverage: true,
            no_partial_load: true,
        }
    }

    /// Constructs a verified full-overwrite proof for a fullscreen opaque draw
    /// with full viewport/scissor, full channel mask, no depth/stencil rejection,
    /// no shader discard, single-sample, full plane coverage, and no partial load.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn fullscreen_opaque(resource: usize, sub: [u32; 6], extent: (u32, u32)) -> Self {
        Self {
            resource,
            sub,
            extent,
            full_viewport_scissor: true,
            opaque_all_channels: true,
            no_depth_stencil_reject: true,
            no_shader_discard: true,
            fullscreen_or_title_clear: true,
            single_sample: true,
            full_plane_coverage: true,
            no_partial_load: true,
        }
    }

    /// Fail-closed constructor for a `ClearRenderTargetView` / `ClearDepthStencilView`
    /// call (`list.rs:5668`, `list.rs:5772`): rejects null resources, zero extents,
    /// partial clear rectangles, partial channel/plane clears, MSAA, dual-plane
    /// depth+stencil partial-plane selectors, and partial loads.
    #[allow(dead_code)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn from_clear_rects_checked(
        resource: usize,
        dxgi_fmt: u32,
        sub: [u32; 6],
        extent: (u32, u32),
        samples: u32,
        num_rects: usize,
        rects_cover_full: bool,
        full_channels_or_planes: bool,
        no_partial_load: bool,
    ) -> Option<Self> {
        let full_plane_coverage = super::discard_zero::sub_covers_all_planes(dxgi_fmt, sub);
        if resource == 0
            || extent.0 == 0
            || extent.1 == 0
            || samples != 1
            || !full_channels_or_planes
            || !full_plane_coverage
            || !no_partial_load
            || (num_rects > 0 && !rects_cover_full)
        {
            return None;
        }
        Some(Self::title_clear(resource, sub, extent))
    }

    /// Fail-closed constructor for a `ClearRenderTargetView` / `ClearDepthStencilView`
    /// call when sample count is already verified single-sample and format is color.
    #[allow(dead_code)]
    #[inline]
    pub(crate) const fn from_clear_rects(
        resource: usize,
        sub: [u32; 6],
        extent: (u32, u32),
        num_rects: usize,
        rects_cover_full: bool,
        full_channels_or_planes: bool,
    ) -> Option<Self> {
        Self::from_clear_rects_checked(
            resource,
            0,
            sub,
            extent,
            1,
            num_rects,
            rects_cover_full,
            full_channels_or_planes,
            true,
        )
    }

    /// Full Ampere DCC/HiZ fail-closed constructor for a draw pass (`draw.rs`):
    /// rejects partial viewport/scissor, blending, masked `color_write_mask != 0xF`,
    /// depth/stencil rejection, pixel-shader discard, non-fullscreen draws, MSAA
    /// (`samples != 1`), dual-plane depth+stencil partial-plane coverage, partial
    /// loads, zero extents, or null resources.
    #[allow(dead_code)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn from_rt_overwrite_candidate(
        resource: usize,
        dxgi_fmt: u32,
        sub: [u32; 6],
        extent: (u32, u32),
        samples: u32,
        full_viewport_scissor: bool,
        blend_enabled: bool,
        color_write_mask: u8,
        no_depth_stencil_reject: bool,
        no_shader_discard: bool,
        is_fullscreen: bool,
        no_partial_load: bool,
    ) -> Option<Self> {
        let full_plane_coverage = super::discard_zero::sub_covers_all_planes(dxgi_fmt, sub);
        if resource == 0
            || extent.0 == 0
            || extent.1 == 0
            || samples != 1
            || !full_viewport_scissor
            || blend_enabled
            || color_write_mask != 0xF
            || !no_depth_stencil_reject
            || !no_shader_discard
            || !is_fullscreen
            || !full_plane_coverage
            || !no_partial_load
        {
            return None;
        }
        Some(Self::fullscreen_opaque(resource, sub, extent))
    }

    /// Fail-closed constructor for a draw pass (`draw.rs`): rejects partial
    /// viewport/scissor, blending, masked `color_write_mask != 0xF`, depth/stencil
    /// rejection, pixel-shader discard, non-fullscreen draws, zero extents, or null
    /// resources.
    #[allow(dead_code)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn from_draw_state(
        resource: usize,
        sub: [u32; 6],
        extent: (u32, u32),
        full_viewport_scissor: bool,
        blend_enabled: bool,
        color_write_mask: u8,
        no_depth_stencil_reject: bool,
        no_shader_discard: bool,
        is_fullscreen: bool,
    ) -> Option<Self> {
        Self::from_rt_overwrite_candidate(
            resource,
            0,
            sub,
            extent,
            1,
            full_viewport_scissor,
            blend_enabled,
            color_write_mask,
            no_depth_stencil_reject,
            no_shader_discard,
            is_fullscreen,
            true,
        )
    }

    /// True iff every conservative full-coverage overwrite guard holds.
    #[inline]
    pub(crate) const fn proves_full_overwrite(&self) -> bool {
        self.resource != 0
            && self.extent.0 > 0
            && self.extent.1 > 0
            && self.full_viewport_scissor
            && self.opaque_all_channels
            && self.no_depth_stencil_reject
            && self.no_shader_discard
            && self.fullscreen_or_title_clear
            && self.single_sample
            && self.full_plane_coverage
            && self.no_partial_load
    }
}

/// Associates a [`FullOverwriteProof`] with the owning pass index in [`RenderGraphDag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PassOverwriteRecord {
    pub(crate) pass_idx: usize,
    pub(crate) proof: FullOverwriteProof,
}

/// One aliased/discarded RT acquisition inside [`RenderGraphDag`] whose liveness
/// can be verified by [`RenderGraphDag::evaluate_discard_elisions`] for opt-in
/// `LARP_DAG_OVERWRITE_ELIDE=1` (`V5-D3`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DiscardAcquisition {
    pub(crate) acq_pass: usize,
    pub(crate) dep: ResourceDep,
    pub(crate) class: super::discard_zero::Class,
    pub(crate) samples: u32,
    pub(crate) clear_color_is_zero: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingDiscard {
    dep: ResourceDep,
    pub(crate) class: super::discard_zero::Class,
    samples: u32,
    clear_color_is_zero: bool,
    full_plane_coverage: bool,
    layout_after: u32,
}

impl PendingDiscard {
    /// True when the discarded acquisition entered `RENDER_TARGET` or
    /// `DEPTH_STENCIL_WRITE` layout (unreachable by compute/copy/RT commands
    /// without an explicit texture barrier, which `BarrierTex` intercepts).
    #[inline(always)]
    fn is_rt_or_dsw(&self) -> bool {
        self.layout_after == super::LAYOUT_RENDER_TARGET
            || self.layout_after == super::LAYOUT_DEPTH_STENCIL_WRITE
    }
}

/// Per-list recorded discard-tracking event replayed in exact GPU execution
/// order on `Host::submit` (enabling cross-list barrier->clear/draw proofs for
/// `FN2-MEM.5` with zero locks on worker threads and zero overhead when OFF).
#[derive(Clone, Copy, Debug)]
pub(crate) enum DiscardEvent {
    Acquire(PendingDiscard),
    BarrierTex {
        resource: usize,
        sub: [u32; 6],
        span: Span,
    },
    FullOverwriteClear {
        proof: FullOverwriteProof,
        clear_span: Span,
    },
    FullOverwriteDraw {
        args: FullOverwriteDrawArgs,
        clear_span: Span,
    },
    TaintResource {
        resource: usize,
        res_span: Span,
    },
    TaintNonRt,
    TaintAll,
}

const MAX_PENDING_DISCARDS: usize = 256;

fn note_acquisition_in(pending: &mut Vec<PendingDiscard>, item: PendingDiscard) {
    if super::discard_zero::is_dag_tainted(&item.class) {
        return;
    }
    if pending.len() >= MAX_PENDING_DISCARDS {
        // Overflow: flush oldest fail-closed (escaping acquisition taints class).
        let evicted = pending.remove(0);
        count(C_RG_DISCARD_TAINT_ACQ, 1);
        super::discard_zero::note_dag_rt_overwrite(evicted.class, false);
    }
    // Replacing an unresolved discard on the same overlapping dep taints the prior one.
    let mut i = 0;
    while i < pending.len() {
        if pending[i].dep.conflicts_with(item.dep) {
            let old = pending.swap_remove(i);
            count(C_RG_DISCARD_TAINT_ACQ, 1);
            super::discard_zero::note_dag_rt_overwrite(old.class, false);
        } else {
            i += 1;
        }
    }
    pending.push(item);
}

fn apply_proof_in(
    pending: &mut Vec<PendingDiscard>,
    proof: FullOverwriteProof,
    clear_span: Span,
) -> usize {
    let mut proven_n = 0usize;
    let mut i = 0;
    while i < pending.len() {
        let p = pending[i];
        if p.dep.resource == proof.resource
            && ResourceRange::TextureSub(proof.sub).overlaps(p.dep.range)
        {
            let item = pending.swap_remove(i);
            let mut dag = RenderGraphDag::default();
            let a = dag.add_pass(
                PassKind::BarrierPass,
                &[PassAccess { dep: item.dep, kind: PassAccessKind::DiscardWrite }],
            );
            let w = dag.add_pass(
                PassKind::RenderPass,
                &[PassAccess { dep: item.dep, kind: PassAccessKind::Write }],
            );
            if item.full_plane_coverage {
                dag.add_full_overwrite(w, proof);
            }
            let acq = DiscardAcquisition {
                acq_pass: a,
                dep: item.dep,
                class: item.class,
                samples: item.samples,
                clear_color_is_zero: item.clear_color_is_zero,
            };
            proven_n += dag.evaluate_discard_elisions(&[acq]);
        } else if p.dep.resource != proof.resource
            && clear_span.is_some()
            && super::discard_zero::meet(p.dep.span, clear_span)
        {
            // Clearing an aliased sibling sharing backing bytes invalidates `p` fail-closed.
            let old = pending.swap_remove(i);
            super::discard_zero::note_dag_rt_overwrite(old.class, false);
        } else {
            i += 1;
        }
    }
    proven_n
}

#[cfg(test)]
fn observe_barriers_in(
    pending: &mut Vec<PendingDiscard>,
    textures: &[Texture],
    res_spans: &[(usize, Span)],
) {
    if pending.is_empty() {
        return;
    }
    let mut i = 0;
    while i < pending.len() {
        let item = pending[i];
        // `note_discard_acquisitions_on` runs strictly AFTER `observe_discard_barriers_on`,
        // so any subsequent barrier touching an overlapping dep (even a fresh discard)
        // means the prior acquisition escaped without an immediate clear -> taint fail-closed.
        let invalidated = textures.iter().any(|t| {
            if t.resource.is_null() {
                return false;
            }
            let t_span = lookup_tex_span(t.resource, res_spans);
            let t_dep = ResourceDep::texture(t.resource as usize, t.sub, t_span);
            item.dep.conflicts_with(t_dep)
        });
        if invalidated {
            let old = pending.swap_remove(i);
            count(C_RG_DISCARD_TAINT_BAR, 1);
            let mut dag = RenderGraphDag::default();
            let a = dag.add_pass(
                PassKind::BarrierPass,
                &[PassAccess { dep: old.dep, kind: PassAccessKind::DiscardWrite }],
            );
            let acq = DiscardAcquisition {
                acq_pass: a,
                dep: old.dep,
                class: old.class,
                samples: old.samples,
                clear_color_is_zero: old.clear_color_is_zero,
            };
            // Escaping/intervening barrier before proof returns 0 and taints `old.class`.
            dag.evaluate_discard_elisions(&[acq]);
        } else {
            i += 1;
        }
    }
}

fn taint_all_in(pending: &mut Vec<PendingDiscard>) {
    let n = pending.len() as u64;
    if n > 0 {
        count(C_RG_DISCARD_TAINT_ALL, n);
    }
    for item in pending.drain(..) {
        super::discard_zero::note_dag_rt_overwrite(item.class, false);
    }
}

fn taint_non_rt_in(pending: &mut Vec<PendingDiscard>) {
    let mut i = 0;
    while i < pending.len() {
        if !pending[i].is_rt_or_dsw() {
            let old = pending.swap_remove(i);
            count(C_RG_DISCARD_TAINT_ALL, 1);
            super::discard_zero::note_dag_rt_overwrite(old.class, false);
        } else {
            i += 1;
        }
    }
}

fn observe_single_barrier_tex_in(
    pending: &mut Vec<PendingDiscard>,
    resource: usize,
    sub: [u32; 6],
    span: Span,
) {
    if pending.is_empty() || resource == 0 {
        return;
    }
    let t_dep = ResourceDep::texture(resource, sub, span);
    let mut i = 0;
    while i < pending.len() {
        if pending[i].dep.conflicts_with(t_dep) {
            let old = pending.swap_remove(i);
            count(C_RG_DISCARD_TAINT_BAR, 1);
            let mut dag = RenderGraphDag::default();
            let a = dag.add_pass(
                PassKind::BarrierPass,
                &[PassAccess { dep: old.dep, kind: PassAccessKind::DiscardWrite }],
            );
            let acq = DiscardAcquisition {
                acq_pass: a,
                dep: old.dep,
                class: old.class,
                samples: old.samples,
                clear_color_is_zero: old.clear_color_is_zero,
            };
            dag.evaluate_discard_elisions(&[acq]);
        } else {
            i += 1;
        }
    }
}

/// Applies one recorded [`DiscardEvent`] to `pending` in exact GPU submission order.
pub(crate) fn apply_discard_event_in(pending: &mut Vec<PendingDiscard>, ev: DiscardEvent) {
    match ev {
        DiscardEvent::Acquire(acq) => note_acquisition_in(pending, acq),
        DiscardEvent::BarrierTex { resource, sub, span } => {
            observe_single_barrier_tex_in(pending, resource, sub, span);
        }
        DiscardEvent::FullOverwriteClear { proof, clear_span } => {
            let applied = apply_proof_in(pending, proof, clear_span);
            if applied > 0 {
                count(C_RG_OVERWRITE_HITS, applied as u64);
                count(C_RG_ALIAS_CLEARS_ELIDED, applied as u64);
            }
        }
        DiscardEvent::FullOverwriteDraw { args, clear_span } => {
            let _ = apply_full_overwrite_draw_in(pending, args, clear_span);
        }
        DiscardEvent::TaintResource { resource, res_span } => {
            taint_resource_in(pending, resource, res_span);
        }
        DiscardEvent::TaintNonRt => taint_non_rt_in(pending),
        DiscardEvent::TaintAll => taint_all_in(pending),
    }
}

/// Submit-thread persistent pending-discard queue surviving across command list
/// boundaries within a single frame (`Host::submit` replays lists in execution order;
/// `Host::present` -> `reset_cross_list_state` taints any frame-escaping discards).
static SUBMIT_PENDING_DISCARDS: std::sync::Mutex<Vec<PendingDiscard>> =
    std::sync::Mutex::new(Vec::new());

/// Replays recorded per-list and virtualized-barrier [`DiscardEvent`] streams in exact
/// submission order on `Host::submit` (strictly serialized under `self.submitted`; zero
/// worker-thread locks).
pub(crate) fn replay_submit_discard_events_interleaved(
    runs: &[&crate::host::HostList],
    vb_meta: &[(usize, &super::ResolvedPendingBarriers)],
) {
    if !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    let any_list = runs.iter().any(|l| l.has_pending_discards());
    let any_vb = vb_meta.iter().any(|(_, r)| !r.discard_events.is_empty());
    if !any_list && !any_vb {
        return;
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<DiscardEvent>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let mut pending = SUBMIT_PENDING_DISCARDS.lock().unwrap_or_else(|e| e.into_inner());
        let mut next_vb = 0usize;
        for (i, &list) in runs.iter().enumerate() {
            while next_vb < vb_meta.len() && vb_meta[next_vb].0 == i {
                for &ev in &vb_meta[next_vb].1.discard_events {
                    apply_discard_event_in(&mut pending, ev);
                }
                next_vb += 1;
            }
            if !list.has_pending_discards() {
                continue;
            }
            scratch.clear();
            list.take_discard_events(&mut scratch);
            for &ev in scratch.iter() {
                apply_discard_event_in(&mut pending, ev);
            }
        }
        while next_vb < vb_meta.len() {
            for &ev in &vb_meta[next_vb].1.discard_events {
                apply_discard_event_in(&mut pending, ev);
            }
            next_vb += 1;
        }
    });
}

pub(super) fn append_barrier_tex_discard_events(
    out: &mut Vec<DiscardEvent>,
    textures: &[Texture],
    res_spans: &[(usize, Span)],
) {
    if textures.is_empty() || !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    for t in textures {
        if t.resource.is_null() {
            continue;
        }
        let span = lookup_tex_span(t.resource, res_spans);
        out.push(DiscardEvent::BarrierTex {
            resource: t.resource as usize,
            sub: t.sub,
            span,
        });
    }
}

pub(super) fn append_acquire_discard_events(
    out: &mut Vec<DiscardEvent>,
    acqs: &[PendingDiscard],
) {
    if acqs.is_empty() || !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    count(C_RG_DISCARD_ACQS, acqs.len() as u64);
    out.extend(acqs.iter().copied().map(DiscardEvent::Acquire));
}

/// Fail-closed end-of-frame flush: any discard that survived the entire frame without
/// a verified full-RT overwrite is permanently tainted so it stays cleared.
pub(crate) fn flush_frame_pending_discards() {
    if !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    let mut pending = SUBMIT_PENDING_DISCARDS.lock().unwrap_or_else(|e| e.into_inner());
    if !pending.is_empty() {
        taint_all_in(&mut pending);
    }
}

fn taint_resource_in(pending: &mut Vec<PendingDiscard>, resource: usize, res_span: Span) {
    let mut i = 0;
    while i < pending.len() {
        let p = pending[i];
        let matches = p.dep.resource == resource
            || (res_span.is_some() && super::discard_zero::meet(p.dep.span, res_span));
        if matches {
            let old = pending.swap_remove(i);
            count(C_RG_DISCARD_TAINT_RES, 1);
            super::discard_zero::note_dag_rt_overwrite(old.class, false);
        } else {
            i += 1;
        }
    }
}

/// Strictly intra-list fail-closed tracker connecting `barriers.rs::texture_aliased`
/// discard acquisitions with verified [`FullOverwriteProof`]s via
/// [`RenderGraphDag::evaluate_discard_elisions`] (`V6-E2`, gated strictly on
/// `LARP_DAG_OVERWRITE_ELIDE=1`).
#[cfg(test)]
#[derive(Default)]
pub(crate) struct DiscardOverwriteTracker {
    pending: Vec<PendingDiscard>,
}

#[cfg(test)]
impl DiscardOverwriteTracker {
    pub(crate) fn note_acquisition(
        &mut self,
        dep: ResourceDep,
        class: super::discard_zero::Class,
        samples: u32,
        clear_color_is_zero: bool,
        full_plane_coverage: bool,
    ) {
        note_acquisition_in(
            &mut self.pending,
            PendingDiscard {
                dep,
                class,
                samples,
                clear_color_is_zero,
                full_plane_coverage,
                layout_after: super::LAYOUT_RENDER_TARGET,
            },
        );
    }

    pub(crate) fn apply_proof(&mut self, proof: FullOverwriteProof) -> usize {
        apply_proof_in(&mut self.pending, proof, None)
    }

    pub(crate) fn apply_proof_with_span(
        &mut self,
        proof: FullOverwriteProof,
        clear_span: Span,
    ) -> usize {
        apply_proof_in(&mut self.pending, proof, clear_span)
    }

    pub(crate) fn observe_barriers(
        &mut self,
        textures: &[Texture],
        res_spans: &[(usize, Span)],
    ) {
        observe_barriers_in(&mut self.pending, textures, res_spans);
    }

    pub(crate) fn taint_all(&mut self) {
        taint_all_in(&mut self.pending);
    }

    pub(crate) fn taint_resource(&mut self, resource: usize, res_span: Span) {
        taint_resource_in(&mut self.pending, resource, res_span);
    }
}

/// Builds a [`PendingDiscard`] from `barriers.rs::texture_aliased` when opt-in
/// `LARP_DAG_OVERWRITE_ELIDE=1` is enabled and `class` is not already permanently
/// tainted (lock-free TLS snapshot check; zero global mutexes).
#[inline]
pub(super) fn make_pending_discard(
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    layout_after: u32,
    non_zero_clear: bool,
) -> Option<PendingDiscard> {
    if !super::discard_zero::dag_overwrite_elide_enabled()
        || host_tex.aliased()
        || host_tex.in_alias_pool()
    {
        return None;
    }
    let class = super::discard_zero::class_of(host_tex, layout_after);
    if super::discard_zero::is_dag_tainted(&class) {
        count(C_RG_DISCARD_SKIP_TAINTED, 1);
        return None;
    }
    let (_, format, _, samples, _, _) = host_tex.desc_meta();
    let res = host_tex.texture.as_raw() as usize;
    let span = super::discard_zero::resource_span(host_tex, sub);
    let dep = ResourceDep::texture(res, sub, span);
    let full_plane_coverage = super::discard_zero::sub_covers_all_planes(format as u32, sub);
    Some(PendingDiscard {
        dep,
        class,
        samples: samples.max(1),
        clear_color_is_zero: !non_zero_clear,
        full_plane_coverage,
        layout_after,
    })
}

/// Records newly acquired discarded RT entries strictly on `list` (zero global mutex).
#[inline]
pub(super) fn note_discard_acquisitions_on(
    list: &crate::host::HostList,
    acqs: &[PendingDiscard],
) {
    if acqs.is_empty() || !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    count(C_RG_DISCARD_ACQS, acqs.len() as u64);
    list.bump_discard_acq_epoch();
    list.push_discard_events_batch(acqs.iter().copied().map(DiscardEvent::Acquire));
}

/// Records incoming texture barriers onto `list` for exact cross-list submission replay.
/// Fast-exits in 1 relaxed load when `LARP_DAG_OVERWRITE_ELIDE` is off.
#[inline]
pub(super) fn observe_discard_barriers_on(
    list: &crate::host::HostList,
    textures: &[Texture],
    res_spans: &[(usize, Span)],
) {
    if textures.is_empty() || !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    list.push_discard_events_batch(textures.iter().filter_map(|t| {
        if t.resource.is_null() {
            return None;
        }
        let span = lookup_tex_span(t.resource, res_spans);
        Some(DiscardEvent::BarrierTex {
            resource: t.resource as usize,
            sub: t.sub,
            span,
        })
    }));
}

/// Records a fail-closed taint for all unproven pending discards on `list`.
#[inline]
pub(crate) fn taint_pending_discards_on(list: &crate::host::HostList) {
    if !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    list.push_discard_event(DiscardEvent::TaintAll);
}

/// Records a layout-aware taint for non-RT/non-DSW pending discards (e.g. UAV/COMMON)
/// when compute/RT/draw work runs; pure `RENDER_TARGET`/`DEPTH_STENCIL_WRITE` discards
/// remain intact because D3D12 forbids non-OM access without a texture barrier.
#[inline]
pub(crate) fn taint_non_rt_pending_discards_on(list: &crate::host::HostList) {
    if !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    list.push_discard_event(DiscardEvent::TaintNonRt);
}

/// Records resource-targeted taints for multiple bound RT/DSV resources under one `HostList` lock.
pub(crate) fn taint_pending_discards_for_resources_on(
    list: &crate::host::HostList,
    resources: &[usize],
) {
    if resources.is_empty() || !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    list.push_discard_events_batch(resources.iter().copied().filter(|&r| r != 0).map(|resource| {
        let res_span = super::discard_zero::pooled_span_from_raw(resource as *mut core::ffi::c_void);
        DiscardEvent::TaintResource { resource, res_span }
    }));
}

/// Records a resource-targeted taint matching `resource` or overlapping its exact
/// `poolheap` backing span (leaves disjoint pending RTs intact).
#[inline]
pub(crate) fn taint_pending_discards_for_resource_on(
    list: &crate::host::HostList,
    resource: usize,
) {
    if resource == 0 || !super::discard_zero::dag_overwrite_elide_enabled() {
        return;
    }
    let res_span = super::discard_zero::pooled_span_from_raw(resource as *mut core::ffi::c_void);
    list.push_discard_event(DiscardEvent::TaintResource { resource, res_span });
}

/// Feeds a verified title clear [`FullOverwriteProof`] into `list`'s cross-list
/// discard event stream (`list.rs::clear_rtv_on` / `clear_dsv_on`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_full_overwrite_clear_on(
    list: &crate::host::HostList,
    resource: usize,
    dxgi_fmt: u32,
    sub: [u32; 6],
    extent: (u32, u32),
    samples: u32,
    num_rects: usize,
    rects_cover_full: bool,
    full_channels_or_planes: bool,
    no_partial_load: bool,
) -> usize {
    if !super::discard_zero::dag_overwrite_elide_enabled() {
        return 0;
    }
    count(C_RG_OVERWRITE_CANDIDATES, 1);
    let Some(proof) = FullOverwriteProof::from_clear_rects_checked(
        resource,
        dxgi_fmt,
        sub,
        extent,
        samples,
        num_rects,
        rects_cover_full,
        full_channels_or_planes,
        no_partial_load,
    ) else {
        return 0;
    };
    let clear_span = super::discard_zero::pooled_span_from_raw(resource as *mut core::ffi::c_void);
    list.push_discard_event(DiscardEvent::FullOverwriteClear { proof, clear_span });
    1
}

/// Parameters describing a fullscreen opaque draw candidate for
/// [`apply_full_overwrite_draw_in`] / [`record_full_overwrite_draw_on`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct FullOverwriteDrawArgs {
    pub(crate) resource: usize,
    pub(crate) dxgi_fmt: u32,
    pub(crate) sub: [u32; 6],
    pub(crate) extent: (u32, u32),
    pub(crate) samples: u32,
    pub(crate) full_viewport_scissor: bool,
    pub(crate) blend_enabled: bool,
    pub(crate) color_write_mask: u8,
    pub(crate) no_depth_stencil_reject: bool,
    pub(crate) no_shader_discard: bool,
    pub(crate) is_fullscreen: bool,
    pub(crate) no_partial_load: bool,
}

/// Pure testable helper that validates a fullscreen/G-buffer opaque draw
/// [`FullOverwriteDrawArgs`], applies it to `pending`, and increments
/// `rg_overwrite_draws` (`C_RG_OVERWRITE_DRAWS`) when one or more pending
/// discards are proven overwritten.
#[inline]
pub(crate) fn apply_full_overwrite_draw_in(
    pending: &mut Vec<PendingDiscard>,
    args: FullOverwriteDrawArgs,
    clear_span: Span,
) -> usize {
    let Some(proof) = FullOverwriteProof::from_rt_overwrite_candidate(
        args.resource,
        args.dxgi_fmt,
        args.sub,
        args.extent,
        args.samples,
        args.full_viewport_scissor,
        args.blend_enabled,
        args.color_write_mask,
        args.no_depth_stencil_reject,
        args.no_shader_discard,
        args.is_fullscreen,
        args.no_partial_load,
    ) else {
        return 0;
    };
    let applied = apply_proof_in(pending, proof, clear_span);
    if applied > 0 {
        count(C_RG_OVERWRITE_DRAWS, applied as u64);
        count(C_RG_OVERWRITE_HITS, applied as u64);
        count(C_RG_ALIAS_CLEARS_ELIDED, applied as u64);
    }
    applied
}

/// Feeds a verified fullscreen opaque draw [`FullOverwriteProof`] into `list`'s
/// intra-list discard tracker (for `pipeline.rs`/`draw.rs` fullscreen/G-buffer passes).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_full_overwrite_draw_on(
    list: &crate::host::HostList,
    resource: usize,
    dxgi_fmt: u32,
    sub: [u32; 6],
    extent: (u32, u32),
    samples: u32,
    full_viewport_scissor: bool,
    blend_enabled: bool,
    color_write_mask: u8,
    no_depth_stencil_reject: bool,
    no_shader_discard: bool,
    is_fullscreen: bool,
    no_partial_load: bool,
) -> usize {
    if !super::discard_zero::dag_overwrite_elide_enabled() {
        return 0;
    }
    count(C_RG_OVERWRITE_CANDIDATES, 1);
    if FullOverwriteProof::from_rt_overwrite_candidate(
        resource,
        dxgi_fmt,
        sub,
        extent,
        samples,
        full_viewport_scissor,
        blend_enabled,
        color_write_mask,
        no_depth_stencil_reject,
        no_shader_discard,
        is_fullscreen,
        no_partial_load,
    )
    .is_none()
    {
        return 0;
    }
    let args = FullOverwriteDrawArgs {
        resource,
        dxgi_fmt,
        sub,
        extent,
        samples,
        full_viewport_scissor,
        blend_enabled,
        color_write_mask,
        no_depth_stencil_reject,
        no_shader_discard,
        is_fullscreen,
        no_partial_load,
    };
    let clear_span = super::discard_zero::pooled_span_from_raw(resource as *mut core::ffi::c_void);
    list.push_discard_event(DiscardEvent::FullOverwriteDraw { args, clear_span });
    1
}

/// Reusable pass-level RenderGraph DAG (`V5-D3`) tracking exact
/// `(resource, subresource/byte_range, poolheap_span)` dependencies across passes
/// to hoist `SYNC_SPLIT` Begin/End pairs across non-conflicting intermediate work
/// and prove full-RT overwrite liveness for opt-in `LARP_DAG_OVERWRITE_ELIDE=1`.
#[derive(Default)]
pub(crate) struct RenderGraphDag {
    pub(crate) passes: Vec<PassNode>,
    pub(crate) accesses: Vec<PassAccess>,
    pub(crate) barriers: Vec<PassBarrier>,
    pub(crate) overwrites: Vec<PassOverwriteRecord>,
}

// SAFETY: `Texture.resource` pointers inside `barriers` reference free-threaded
// D3D12 resources held alive by the owning `HostList` until reset.
unsafe impl Send for RenderGraphDag {}

impl RenderGraphDag {
    pub(crate) fn clear(&mut self) {
        self.passes.clear();
        self.accesses.clear();
        self.barriers.clear();
        self.overwrites.clear();
    }

    /// Registers a full-RT overwrite proof produced during `pass_idx` (`V5-D3`).
    #[allow(dead_code)]
    pub(crate) fn add_full_overwrite(&mut self, pass_idx: usize, proof: FullOverwriteProof) {
        self.overwrites.push(PassOverwriteRecord { pass_idx, proof });
    }

    /// Proves whether an aliased/discarded RT acquisition at `acq_pass` covering `dep`
    /// is completely overwritten before any read, partial write, alias hazard, or
    /// list escape (`V5-D3`). Strictly fail-closed:
    /// - Rejects MSAA (`samples != 1`), non-zero clear colors, null resources, and
    ///   unknown backing spans (`dep.span.is_none()`).
    /// - Walks every subsequent pass `k in (acq_pass + 1)..passes.len()`:
    ///   - Any read on an overlapping subresource of `dep.resource` -> `false`.
    ///   - Any overlapping `poolheap_span` alias access on a different resource -> `false`.
    ///   - First write to `dep.resource` overlapping `dep.range`: returns `true` ONLY
    ///     when pass `k` carries a verified [`FullOverwriteProof`] whose subresource
    ///     range completely covers `dep.range` (and pass `k` does not read `dep`);
    ///     otherwise returns `false`.
    /// - Reaching the end of the DAG without a verified full overwrite -> `false`
    ///   (escaping acquisitions always stay cleared).
    #[allow(dead_code)]
    pub(crate) fn is_discard_elidable(
        &self,
        acq_pass: usize,
        dep: ResourceDep,
        samples: u32,
        clear_color_is_zero: bool,
    ) -> bool {
        if samples != 1
            || !clear_color_is_zero
            || dep.resource == 0
            || dep.span.is_none()
            || acq_pass >= self.passes.len()
        {
            return false;
        }
        for k in (acq_pass + 1)..self.passes.len() {
            let mut pass_reads_dep = false;
            let mut pass_writes_same = false;
            let mut pass_alias_conflict = false;
            for acc in self.pass_accesses(k) {
                if acc.dep.resource != 0 && acc.dep.resource == dep.resource {
                    if acc.dep.range.overlaps(dep.range) {
                        match acc.kind {
                            PassAccessKind::Read => pass_reads_dep = true,
                            PassAccessKind::Write | PassAccessKind::DiscardWrite => {
                                pass_writes_same = true;
                            }
                        }
                    }
                } else if dep.conflicts_with(acc.dep) {
                    pass_alias_conflict = true;
                }
            }
            if pass_reads_dep || pass_alias_conflict {
                return false;
            }
            if pass_writes_same {
                let proven = self.overwrites.iter().any(|rec| {
                    rec.pass_idx == k
                        && rec.proof.resource == dep.resource
                        && rec.proof.proves_full_overwrite()
                        && ResourceRange::TextureSub(rec.proof.sub).covers(dep.range)
                });
                return proven;
            }
        }
        false
    }

    /// Evaluates every [`DiscardAcquisition`] in `acquisitions`, feeding both
    /// positive proofs and negative fail-closed taint verdicts into
    /// `discard_zero::note_dag_rt_overwrite` (ready for opt-in `LARP_DAG_OVERWRITE_ELIDE=1`).
    /// Returns the number of acquisitions proven full-overwrite in this DAG.
    #[allow(dead_code)]
    pub(crate) fn evaluate_discard_elisions(&self, acquisitions: &[DiscardAcquisition]) -> usize {
        let mut proven_n = 0usize;
        for acq in acquisitions {
            let proven = self.is_discard_elidable(
                acq.acq_pass,
                acq.dep,
                acq.samples,
                acq.clear_color_is_zero,
            );
            super::discard_zero::note_dag_rt_overwrite(acq.class, proven);
            if proven {
                proven_n += 1;
            }
        }
        if proven_n > 0 {
            count(C_RG_OVERWRITE_PROVEN, proven_n as u64);
        }
        proven_n
    }

    /// Default-ON entry point gated on `LARP_DAG_OVERWRITE_ELIDE` (`=0` burn-in kill-switch
    /// restores conservative discard handling; returns `0` in one relaxed load when disabled).
    /// When enabled, evaluates `acquisitions` via [`Self::evaluate_discard_elisions`] and
    /// updates `C_RG_OVERWRITE_PROVEN` plus the monotonic fail-closed `discard_zero` ledger.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn try_evaluate_discard_elisions(&self, acquisitions: &[DiscardAcquisition]) -> usize {
        if !super::discard_zero::dag_overwrite_elide_enabled() || acquisitions.is_empty() {
            return 0;
        }
        self.evaluate_discard_elisions(acquisitions)
    }

    /// Appends a pass node with its read/write `ResourceDep` edges and returns its index.
    pub(crate) fn add_pass(&mut self, kind: PassKind, accesses: &[PassAccess]) -> usize {
        self.add_pass_with_run(kind, accesses, None, None)
    }

    /// Appends a pass node tagged with optional owning submission `run_idx` and
    /// `is_compute_list` metadata so virtual-barrier DAGs preserve list-type safety.
    pub(crate) fn add_pass_with_run(
        &mut self,
        kind: PassKind,
        accesses: &[PassAccess],
        run_idx: Option<usize>,
        is_compute_list: Option<bool>,
    ) -> usize {
        let start = self.accesses.len() as u32;
        let has_discard = accesses.iter().any(|a| a.kind == PassAccessKind::DiscardWrite);
        self.accesses.extend_from_slice(accesses);
        let idx = self.passes.len();
        self.passes.push(PassNode {
            kind,
            accesses_start: start,
            accesses_len: accesses.len() as u32,
            has_discard,
            run_idx: run_idx.and_then(|r| u32::try_from(r).ok()).unwrap_or(u32::MAX),
            list_kind: match is_compute_list {
                Some(false) => 1,
                Some(true) => 2,
                None => 0,
            },
        });
        idx
    }

    /// Registers a producer -> consumer texture barrier edge for split hoisting analysis.
    pub(crate) fn add_barrier(
        &mut self,
        producer_pass: usize,
        consumer_pass: usize,
        tex: Texture,
        span: Span,
    ) -> usize {
        let idx = self.barriers.len();
        self.barriers.push(PassBarrier { producer_pass, consumer_pass, tex, span });
        idx
    }

    #[inline]
    pub(crate) fn pass_accesses(&self, pass_idx: usize) -> &[PassAccess] {
        let Some(p) = self.passes.get(pass_idx) else {
            return &[];
        };
        let start = p.accesses_start as usize;
        let end = start + p.accesses_len as usize;
        &self.accesses[start..end]
    }

    /// Evaluates every registered [`PassBarrier`] in the DAG: whenever at least
    /// one non-conflicting intermediate pass sits between `producer_pass` and
    /// `consumer_pass` and [`can_split_across`] + exact `ResourceDep` conflict checks
    /// pass, emits a hoisted `(Begin, End)` pair via [`hoist_split_pair`]; otherwise
    /// retains the normalized atomic barrier right before `consumer_pass`.
    #[cfg(test)]
    pub(crate) fn plan_split_hoists(&self) -> Vec<SplitHoistPlacement> {
        self.plan_split_hoists_min_gap(2)
    }

    /// Variant of [`Self::plan_split_hoists`] parameterized by minimum pass delta
    /// (`2` = at least one intermediate pass; `1` = adjacent merged barrier batches).
    #[cfg(test)]
    pub(crate) fn plan_split_hoists_min_gap(&self, min_gap: usize) -> Vec<SplitHoistPlacement> {
        self.plan_split_hoists_with_opts(min_gap, true)
    }

    /// Variant of [`Self::plan_split_hoists_min_gap`] allowing zero-draw barrier-batch
    /// coalescers (`apply_split_hoists_with`) to pass `block_intervening_gfx = false`
    /// while pass-level DAGs keep strict intervening-draw blocking (`true`).
    #[cfg(test)]
    fn plan_split_hoists_with_opts(
        &self,
        min_gap: usize,
        block_intervening_gfx: bool,
    ) -> Vec<SplitHoistPlacement> {
        let mut out = Vec::new();
        let mut intervening_spans = Vec::new();
        self.plan_split_hoists_into(min_gap, block_intervening_gfx, &mut out, &mut intervening_spans);
        out
    }

    fn plan_split_hoists_into(
        &self,
        min_gap: usize,
        block_intervening_gfx: bool,
        out: &mut Vec<SplitHoistPlacement>,
        intervening_spans: &mut Vec<Span>,
    ) {
        let gap = min_gap.max(1);
        out.clear();
        if out.capacity() > 1024 {
            out.shrink_to(256);
        }
        if out.capacity() < self.barriers.len() {
            out.reserve(self.barriers.len() - out.capacity());
        }
        intervening_spans.clear();
        for (idx, pb) in self.barriers.iter().enumerate() {
            let mut atomic = pb.tex;
            if !has_split(atomic.sync) {
                atomic.sync[0] = normalize_sync_all(atomic.sync[0]);
                atomic.sync[1] = normalize_sync_all(atomic.sync[1]);
            }
            let has_gap = pb.consumer_pass >= pb.producer_pass.saturating_add(gap)
                && pb.consumer_pass < self.passes.len();
            if !has_gap {
                out.push(SplitHoistPlacement {
                    barrier_idx: idx,
                    begin_after_pass: pb.consumer_pass,
                    end_before_pass: pb.consumer_pass,
                    hoisted: false,
                    begin: atomic,
                    end: None,
                });
                continue;
            }
            let dep = ResourceDep::texture(pb.tex.resource as usize, pb.tex.sub, pb.span);
            intervening_spans.clear();
            let mut has_discard = false;
            let mut has_gfx = false;
            let mut dep_conflict = false;
            for mid in (pb.producer_pass + 1)..pb.consumer_pass {
                let node = self.passes[mid];
                has_discard |= node.has_discard;
                if block_intervening_gfx
                    && matches!(node.kind, PassKind::RenderPass | PassKind::RayTracePass)
                {
                    has_gfx = true;
                }
                for acc in self.pass_accesses(mid) {
                    if dep.conflicts_with(acc.dep) {
                        dep_conflict = true;
                        break;
                    }
                    if acc.dep.resource != dep.resource {
                        intervening_spans.push(acc.dep.span);
                    }
                }
                if dep_conflict {
                    break;
                }
            }
            if !dep_conflict
                && can_split_across_with(
                    &pb.tex,
                    pb.span,
                    &intervening_spans,
                    has_discard,
                    has_gfx,
                    !block_intervening_gfx,
                )
            {
                let (begin, end) = hoist_split_pair(pb.tex);
                out.push(SplitHoistPlacement {
                    barrier_idx: idx,
                    begin_after_pass: pb.producer_pass,
                    end_before_pass: pb.consumer_pass,
                    hoisted: true,
                    begin,
                    end: Some(end),
                });
            } else {
                out.push(SplitHoistPlacement {
                    barrier_idx: idx,
                    begin_after_pass: pb.consumer_pass,
                    end_before_pass: pb.consumer_pass,
                    hoisted: false,
                    begin: atomic,
                    end: None,
                });
            }
        }
        intervening_spans.clear();
        if intervening_spans.capacity() > 1024 {
            intervening_spans.shrink_to(256);
        }
    }
}

// ---- Dependency-Driven Async Compute Overlap & Pass Clustering (V7-E2) -----

/// Infers a conservative [`PassKind`] from consumer sync bits (`sync_after`).
#[inline]
pub(crate) fn infer_pass_kind_from_sync(sync_after: u32) -> PassKind {
    if (sync_after & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS)) != 0
        && (sync_after & SPLIT_GFX_ONLY_AFTER) == 0
    {
        PassKind::RtBuildPass
    } else if (sync_after & (SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV)) != 0
        && (sync_after & (SPLIT_GFX_ONLY_AFTER | SYNC_RAYTRACING)) == 0
    {
        PassKind::ComputePass
    } else if (sync_after & SYNC_RAYTRACING) != 0 {
        PassKind::RayTracePass
    } else if (sync_after & SPLIT_GFX_ONLY_AFTER) != 0 {
        PassKind::RenderPass
    } else if (sync_after & SYNC_COPY) != 0 {
        PassKind::CopyPass
    } else {
        PassKind::BarrierPass
    }
}

/// Conservative read-only layout predicate used when hoisting `HostList::entries`
/// into a pre-submit [`RenderGraphDag`]. Any ambiguous/write/common/undefined layout
/// returns `false` (treated as `Write`).
#[inline]
pub(crate) const fn is_readonly_texture_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_SHADER_RESOURCE
            | LAYOUT_DIRECT_SHADER_RESOURCE
            | LAYOUT_COMPUTE_SHADER_RESOURCE
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_COPY_SOURCE
            | LAYOUT_DIRECT_COPY_SOURCE
            | LAYOUT_COMPUTE_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
            | LAYOUT_GENERIC_READ
            | LAYOUT_DIRECT_GENERIC_READ
            | LAYOUT_COMPUTE_GENERIC_READ
    )
}

/// Infers a conservative [`PassKind`] from raw barrier slices' consumer sync bits.
fn infer_pass_kind_from_slices(globals: &[Global], buffers: &[Buffer], textures: &[Texture]) -> PassKind {
    let mut sync_after = 0u32;
    for g in globals {
        sync_after |= g.sync[1];
    }
    for b in buffers {
        sync_after |= b.sync[1];
    }
    for t in textures {
        sync_after |= t.sync[1];
    }
    infer_pass_kind_from_sync(sync_after)
}

/// Infers a conservative [`PassKind`] from a barrier batch's consumer sync bits.
fn infer_batch_pass_kind(batch: &Batch) -> PassKind {
    infer_pass_kind_from_slices(&batch.globals, &batch.buffers, &batch.textures)
}

/// Runs `f` with a read-only backing-span lookup closure backed by
/// [`CROSS_LIST_STATE`] (preferring live `discard_zero::pooled_span_from_raw`).
/// Callers must NOT acquire `HostList::entries` or `HostList::named` inside `f`.
pub(crate) fn with_cross_list_span_lookup<R>(
    frame: u64,
    f: impl FnOnce(&dyn Fn(*mut core::ffi::c_void) -> Span) -> R,
) -> R {
    let mut guard = CROSS_LIST_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let xstate = guard.get_or_insert_with(CrossListResourceState::default);
    let lookup = |raw: *mut core::ffi::c_void| xstate.span_of(frame, raw);
    f(&lookup)
}

/// Per-buffer access snapshot fed into [`build_dag_from_run_snapshots`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct RunBufferAccessSnap {
    pub(crate) raw: *mut core::ffi::c_void,
    pub(crate) offset: u64,
    pub(crate) size: u64,
    pub(crate) readonly: bool,
}

/// Lock-free per-`HostList` snapshot fed into [`build_dag_from_run_snapshots`],
/// capturing texture accesses, buffer read/write spans, and compute-list metadata
/// (`V7-E2`, ready for `host.rs:43848`).
#[derive(Clone, Debug, Default)]
pub(crate) struct RunSnapshot {
    pub(crate) sync_after: u32,
    pub(crate) has_discard: bool,
    pub(crate) is_compute_list: bool,
    /// True when a `HostList` recorded compute dispatches and zero non-compute ops
    /// (independent of `is_compute_list` / command-list queue type).
    pub(crate) is_pure_compute: bool,
    pub(crate) has_gpu_work: bool,
    pub(crate) textures: Vec<(*mut core::ffi::c_void, [u32; 6], bool, bool)>,
    pub(crate) buffers: Vec<RunBufferAccessSnap>,
}

/// Per-texture access snapshot extracted from a POD stream for
/// [`build_dag_from_pod_streams`] (`V7-E2`).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PodStreamTextureAccess {
    pub(crate) raw: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    pub(crate) readonly: bool,
    pub(crate) discard: bool,
}

/// Per-stream POD metadata fed into [`build_dag_from_pod_streams`] so conflict-free
/// compute `Dispatch` segments inside POD streams can be split onto a `COMPUTE`-typed
/// physical command-list batch (`LARP_RG_ASYNC_OVERLAP`, default ON; `=0` disables).
#[cfg(test)]
#[derive(Clone, Debug, Default)]
pub(crate) struct PodStreamPassSpec {
    pub(crate) has_draw: bool,
    pub(crate) has_dispatch: bool,
    pub(crate) dispatch_count: u32,
    pub(crate) has_copy: bool,
    pub(crate) has_discard: bool,
    pub(crate) has_global_barrier: bool,
    pub(crate) is_compute_only: bool,
    pub(crate) textures: Vec<PodStreamTextureAccess>,
    pub(crate) buffers: Vec<RunBufferAccessSnap>,
}

/// Total compute dispatches contained within `w` across `specs`.
#[cfg(test)]
#[inline]
pub(crate) fn pod_async_window_dispatches(specs: &[PodStreamPassSpec], w: AsyncWindow) -> u32 {
    specs
        .get(w.first_pass..=w.last_pass)
        .map_or(0, |slice| slice.iter().map(|s| s.dispatch_count).sum())
}

/// Builds a [`RenderGraphDag`] directly over captured POD stream segments (`V7-E2`),
/// marking conflict-free compute-only dispatch segments as [`PassKind::ComputePass`]
/// while conservatively treating global-barrier, discard, or mixed draw/copy segments
/// as non-async (`RenderPass` / `CopyPass` / `BarrierPass`).
#[cfg(test)]
pub(crate) fn build_dag_from_pod_streams(
    specs: &[PodStreamPassSpec],
    span_of: &dyn Fn(*mut core::ffi::c_void) -> Span,
) -> RenderGraphDag {
    let mut dag = RenderGraphDag::default();
    let mut accs = Vec::new();
    for (idx, spec) in specs.iter().enumerate() {
        accs.clear();
        for t in &spec.textures {
            let span = span_of(t.raw);
            let kind = if t.discard {
                PassAccessKind::DiscardWrite
            } else if t.readonly {
                PassAccessKind::Read
            } else {
                PassAccessKind::Write
            };
            accs.push(PassAccess {
                dep: ResourceDep::texture(t.raw as usize, t.sub, span),
                kind,
            });
        }
        for b in &spec.buffers {
            let span = span_of(b.raw);
            let kind = if b.readonly { PassAccessKind::Read } else { PassAccessKind::Write };
            accs.push(PassAccess {
                dep: ResourceDep::buffer(b.raw as usize, b.offset, b.size, span),
                kind,
            });
        }
        let kind = if spec.has_discard || spec.has_global_barrier || spec.has_draw {
            PassKind::RenderPass
        } else if spec.has_copy {
            PassKind::CopyPass
        } else if spec.has_dispatch && spec.is_compute_only {
            PassKind::ComputePass
        } else {
            PassKind::BarrierPass
        };
        dag.add_pass_with_run(kind, &accs, Some(idx), Some(spec.is_compute_only && !spec.has_draw));
    }
    dag
}

/// Combined RenderGraph pass-level schedule returned by [`plan_pass_graph`] (`FN2-GFX.2` / `NS3-3.2`).
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct PassGraphPlan {
    pub(crate) pass_count: usize,
    pub(crate) async_plan: AsyncOverlapPlan,
    pub(crate) cluster_plan: PassClusterPlan,
    pub(crate) sync_splits_hoisted: usize,
    pub(crate) async_windows: usize,
    pub(crate) async_routed: usize,
    pub(crate) subchsw_saved: usize,
    pub(crate) overwrite_elided: usize,
    pub(crate) rg_verified_windows: usize,
    pub(crate) rg_alias_vram_saved_bytes: u64,
    pub(crate) compiled_schedule: Option<rg::CompiledSchedule>,
    pub(crate) boundary_bridges: Vec<rg::BoundaryBridgePlan>,
}

/// Evaluates a full-frame POD pass list (`PodStreamPassSpec` slice) through
/// `RenderGraphDag` AND `larp_rendergraph::FrameGraph::compile`, computing async
/// `COMPUTE` windows, dependency-safe pass clustering (`subchsw_saved`), alias
/// interval VRAM savings, cross-segment `BoundaryBridgePlan`s, and eligible
/// `SYNC_SPLIT` hoists while retaining `CompiledSchedule` and updating Stage 0
/// `rendergraph:` telemetry (`NS3-3.2`).
///
/// Honors `LARP_BARRIER_GRAPH=0`, `LARP_RG_ASYNC_OVERLAP=0`, and `LARP_ASYNC_COMPUTE=0`.
#[cfg(test)]
pub(crate) fn plan_pass_graph(
    specs: &[PodStreamPassSpec],
    span_of: &dyn Fn(*mut core::ffi::c_void) -> Span,
    min_independent_passes: usize,
) -> PassGraphPlan {
    let empty_async = AsyncOverlapPlan {
        verdicts: Vec::new(),
        windows: Vec::new(),
        async_pass_count: 0,
        subchsw_saved: 0,
    };
    let empty_cluster = PassClusterPlan {
        clusters: Vec::new(),
        subchsw_before: 0,
        subchsw_after: 0,
        subchsw_saved: 0,
    };
    if !on() || specs.is_empty() {
        return PassGraphPlan {
            pass_count: specs.len(),
            async_plan: empty_async,
            cluster_plan: empty_cluster,
            sync_splits_hoisted: 0,
            async_windows: 0,
            async_routed: 0,
            subchsw_saved: 0,
            overwrite_elided: 0,
            rg_verified_windows: 0,
            rg_alias_vram_saved_bytes: 0,
            compiled_schedule: None,
            boundary_bridges: Vec::new(),
        };
    }
    let dag = build_dag_from_pod_streams(specs, span_of);
    let sync_splits_hoisted = if render_graph_split_on() {
        dag.plan_split_hoists_min_gap(2).iter().filter(|p| p.hoisted).count()
    } else {
        0
    };
    // Single unified pass through `cluster_passes`, `classify_async_compute_batches`,
    // and `larp_rendergraph::FrameGraph::compile` — retains `CompiledSchedule` and
    // `BoundaryBridgePlan`s instead of discarding planner output (`NS3-3.2`).
    let (async_plan, cluster_plan, rg_verified_windows, rg_alias_vram_saved_bytes, compiled_schedule) =
        evaluate_async_compute_window_with_specs(&dag, Some(specs), min_independent_passes)
            .unwrap_or_else(|| (empty_async, empty_cluster, 0, 0, None));
    let boundary_bridges = compiled_schedule
        .as_ref()
        .map(|s| s.boundary_bridges.clone())
        .unwrap_or_default();
    let async_windows = async_plan.windows.len();
    let async_routed = async_plan.async_pass_count;
    let subchsw_saved = cluster_plan.subchsw_saved;
    let overwrite_elided = dag.overwrites.len();
    count(C_RG_PASS_GRAPH_PASSES, dag.passes.len() as u64);
    if async_windows > 0 {
        count(C_RG_ASYNC_PLANNED_WINDOWS, async_windows as u64);
    }
    if sync_splits_hoisted > 0 {
        count(C_RG_SPLITS_HOISTED, sync_splits_hoisted as u64);
    }
    if compiled_schedule.is_some() {
        // Pure planner: record schedule compilation only; do NOT increment
        // `C_RG_BRIDGE_LISTS_EMITTED`, `C_RG_SYNC_SPLITS_EMITTED`, or
        // `C_RG_ASYNC_WINDOWS_EXECUTED` until commands actually execute (`NS3-3.2`).
        count(C_RG_SCHEDULES_EXECUTED, 1);
    }
    PassGraphPlan {
        pass_count: dag.passes.len(),
        async_plan,
        cluster_plan,
        sync_splits_hoisted,
        async_windows,
        async_routed,
        subchsw_saved,
        overwrite_elided,
        rg_verified_windows,
        rg_alias_vram_saved_bytes,
        compiled_schedule,
        boundary_bridges,
    }
}

/// Evaluates POD stream segments for legal async-compute window extraction (`V7-E2`).
#[cfg(test)]
pub(crate) fn plan_pod_async_compute_split(
    specs: &[PodStreamPassSpec],
    span_of: &dyn Fn(*mut core::ffi::c_void) -> Span,
    min_independent_passes: usize,
) -> AsyncOverlapPlan {
    plan_pass_graph(specs, span_of, min_independent_passes).async_plan
}

/// Builds a submission-level [`RenderGraphDag`] from lock-free per-run snapshots
/// containing texture accesses, buffer read/write spans, and `is_compute_list`
/// metadata (assigning [`PassKind::ComputePass`] when `is_compute_list && has_gpu_work`
/// and no discard write is present).
pub(crate) fn build_dag_from_run_snapshots(
    snaps: &[RunSnapshot],
    span_of: &dyn Fn(*mut core::ffi::c_void) -> Span,
) -> RenderGraphDag {
    let mut dag = RenderGraphDag::default();
    let mut accs = Vec::new();
    for (run_idx, snap) in snaps.iter().enumerate() {
        accs.clear();
        for &(raw, sub, readonly, discard) in &snap.textures {
            let span = span_of(raw);
            let kind = if discard {
                PassAccessKind::DiscardWrite
            } else if readonly {
                PassAccessKind::Read
            } else {
                PassAccessKind::Write
            };
            accs.push(PassAccess {
                dep: ResourceDep::texture(raw as usize, sub, span),
                kind,
            });
        }
        for b in &snap.buffers {
            let span = span_of(b.raw);
            let kind = if b.readonly { PassAccessKind::Read } else { PassAccessKind::Write };
            accs.push(PassAccess {
                dep: ResourceDep::buffer(b.raw as usize, b.offset, b.size, span),
                kind,
            });
        }
        let kind = if (snap.is_compute_list || snap.is_pure_compute)
            && snap.has_gpu_work
            && !snap.has_discard
            && (snap.sync_after & (SPLIT_GFX_ONLY_AFTER | SYNC_RAYTRACING)) == 0
        {
            PassKind::ComputePass
        } else if snap.has_discard && snap.sync_after == 0 {
            PassKind::BarrierPass
        } else {
            infer_pass_kind_from_sync(snap.sync_after)
        };
        dag.add_pass_with_run(kind, &accs, Some(run_idx), Some(snap.is_compute_list));
    }
    dag
}

/// Builds a submission-level [`RenderGraphDag`] from pre-resolved virtual barrier
/// batches (hoisted out of `record_batches` so planning runs before queue selection),
/// tagging each pass with its owning `run_idx` and `is_compute_list` flag so
/// virtual-barrier compute lists are not falsely rejected as `DirectListType`.
pub(crate) fn build_dag_from_batches_with_runs(
    batch_groups: &[Vec<Batch>],
    run_is_compute: &[bool],
    span_of: &dyn Fn(*mut core::ffi::c_void) -> Span,
) -> RenderGraphDag {
    let mut dag = RenderGraphDag::default();
    let mut accs = Vec::new();
    for (run_idx, group) in batch_groups.iter().enumerate() {
        let is_cmp = run_is_compute.get(run_idx).copied();
        let tag_run = (!run_is_compute.is_empty()).then_some(run_idx);
        for batch in group {
            accs.clear();
            for b in &batch.buffers {
                if let Some(span) = span_of(b.resource) {
                    accs.push(PassAccess {
                        dep: ResourceDep::buffer(b.resource as usize, b.offset, b.size, Some(span)),
                        kind: if is_buffer_readonly_access(b.access[1]) {
                            PassAccessKind::Read
                        } else {
                            PassAccessKind::Write
                        },
                    });
                }
            }
            for t in &batch.textures {
                let span = span_of(t.resource);
                let kind = if t.discards_contents() || t.flags != 0 {
                    PassAccessKind::DiscardWrite
                } else if is_tex_readonly_access(t.access[1]) {
                    PassAccessKind::Read
                } else {
                    PassAccessKind::Write
                };
                accs.push(PassAccess {
                    dep: ResourceDep::texture(t.resource as usize, t.sub, span),
                    kind,
                });
            }
            let kind = if is_cmp == Some(true)
                && !accs.is_empty()
                && matches!(infer_batch_pass_kind(batch), PassKind::BarrierPass)
            {
                PassKind::ComputePass
            } else {
                infer_batch_pass_kind(batch)
            };
            dag.add_pass_with_run(kind, &accs, tag_run, is_cmp);
        }
    }
    dag
}

/// Reason a candidate async-compute window fell back conservatively to its original queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AsyncFallbackReason {
    /// Command list is recorded as `D3D12_COMMAND_LIST_TYPE_DIRECT` (cannot legally
    /// execute on `D3D12_COMMAND_LIST_TYPE_COMPUTE` without recording-time splitting).
    DirectListType,
    /// `LARP_ONE_QUEUE=1` explicitly disables the second host queue.
    OneQueue,
    /// Hardware `COMPUTE` queue is disabled (`LARP_COMPUTE_QUEUE=direct` / fallback).
    NoComputeQueue,
    /// Synchronous submission or `present_copy` (`own`).
    OwnOrSync,
    /// RAW/WAW/WAR, alias, discard, or unknown-span conflict blocked async eligibility.
    Conflict,
    /// Independent compute run was shorter than `min_independent_passes`.
    FenceAmortization,
    /// Window contains RT boundary, queue job, or readback/copyback work.
    RtOrJob,
    /// Submission exposed no barrier/pass DAG entries to classify.
    EmptyDag,
    /// Submission DAG was non-empty (e.g. graphics/copy-only) with zero compute passes.
    NoComputePasses,
}

impl AsyncFallbackReason {
    #[inline]
    const fn counter_idx(self) -> usize {
        match self {
            Self::DirectListType => C_RG_ASYNC_FB_DIRECT_LIST,
            Self::OneQueue => C_RG_ASYNC_FB_ONE_QUEUE,
            Self::NoComputeQueue => C_RG_ASYNC_FB_NO_COMPUTE_Q,
            Self::OwnOrSync => C_RG_ASYNC_FB_OWN_OR_SYNC,
            Self::Conflict => C_RG_ASYNC_FB_CONFLICT,
            Self::FenceAmortization => C_RG_ASYNC_FB_FENCE_AMORT,
            Self::RtOrJob => C_RG_ASYNC_FB_RT_OR_JOB,
            Self::EmptyDag => C_RG_ASYNC_FB_EMPTY_DAG,
            Self::NoComputePasses => C_RG_ASYNC_FB_NO_COMPUTE_PASSES,
        }
    }
}

/// Pre-queue-selection submission context passed into [`plan_submission_async_overlap`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AsyncSubmitContext {
    pub(crate) late: bool,
    pub(crate) own: bool,
    pub(crate) is_graphics: bool,
    pub(crate) one_queue: bool,
    pub(crate) compute_queue_enabled: bool,
    pub(crate) has_virtual_barriers: bool,
}

/// Per-`HostList` safety metadata inspected before routing a submission onto `COMPUTE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AsyncSubmitRunMeta {
    pub(crate) is_compute_list: bool,
    pub(crate) has_rt_boundary: bool,
    pub(crate) has_queue_job: bool,
    pub(crate) has_backs: bool,
    pub(crate) has_discard: bool,
    pub(crate) has_gpu_commands: bool,
    pub(crate) is_barrier_only: bool,
}

/// Hoisted pre-queue-selection async-compute overlap decision
/// (`LARP_RG_ASYNC_OVERLAP`, default ON; `=0` or `LARP_ASYNC_COMPUTE=0` disables).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AsyncSubmitDecision {
    pub(crate) plan: Option<AsyncOverlapPlan>,
    pub(crate) planned_windows: usize,
    /// Proven-disjoint compute-only sub-windows inside a mixed `GRAPHICS` submission
    /// (kept off `route_submission_to_compute` until per-window list splitting lands
    /// in `host.rs`, so no `DIRECT` command list ever executes on a `COMPUTE` queue).
    pub(crate) partial_windows: Vec<AsyncWindow>,
    pub(crate) routed_async: usize,
    pub(crate) saved_waits: usize,
    pub(crate) route_submission_to_compute: bool,
    pub(crate) fallback_reasons: Vec<AsyncFallbackReason>,
}

/// Records one cross-queue wait genuinely avoided by a `LARP_RG_ASYNC_OVERLAP` route.
#[inline]
pub(crate) fn record_async_saved_wait() {
    count(C_RG_ASYNC_SAVED_WAITS, 1);
}

/// Records one pre-snapshot fallback reason when `Host::plan_async_overlap_for_submit`
/// short-circuits on a `GRAPHICS` submission without locking `HostList` or `CROSS_LIST_STATE`.
#[inline]
pub(crate) fn record_async_fallback(reason: AsyncFallbackReason) {
    count(reason.counter_idx(), 1);
}

/// Classifies the zero-alloc early-out fallback reason for a `GRAPHICS` submission
/// in `Host::plan_async_overlap_for_submit`.
///
/// Returns `None` whenever at least one real `TYPE_COMPUTE` command list exists
/// (`has_compute_list == true`) unless every run is a `TYPE_COMPUTE` list tainted by
/// RT/job/readback (`RtOrJob`), so mixed `GRAPHICS` submissions with real compute
/// sub-windows proceed to DAG planning and split-submit execution (`NS3-3.2`).
#[inline]
pub(crate) const fn classify_graphics_early_fallback(
    run_count: usize,
    has_compute_list: bool,
    has_direct_compute_only: bool,
    has_direct: bool,
    has_rt_job_back: bool,
) -> Option<AsyncFallbackReason> {
    if run_count == 0 {
        return Some(AsyncFallbackReason::EmptyDag);
    }
    if has_compute_list {
        if !has_direct && has_rt_job_back {
            return Some(AsyncFallbackReason::RtOrJob);
        }
        return None;
    }
    if has_direct_compute_only {
        Some(AsyncFallbackReason::DirectListType)
    } else {
        Some(AsyncFallbackReason::NoComputePasses)
    }
}

/// Records compute-typed physical command lists genuinely dispatched onto
/// `queues::COMPUTE` by async-compute split-submit (`NS3-3.2`).
#[inline]
pub(crate) fn record_async_routed_split(lists: u64) {
    if lists > 0 {
        count(C_RG_ASYNC_ROUTED, lists);
    }
}

/// Records async-compute windows genuinely executed on `queues::COMPUTE` by
/// mixed-submission split-submit (`NS3-3.2`).
#[inline]
pub(crate) fn record_async_windows_executed(windows: u64) {
    if windows > 0 {
        count(C_RG_ASYNC_WINDOWS_EXECUTED, windows);
    }
}

/// Validates and extracts sorted, disjoint, non-empty run-index ranges `(start, end)`
/// (inclusive) from `partial_windows` for safe mixed-`GRAPHICS` split-submit.
#[inline]
pub(crate) fn sanitize_partial_window_ranges(
    run_count: usize,
    windows: &[AsyncWindow],
    mut run_eligible: impl FnMut(usize) -> bool,
) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(windows.len());
    let mut prev_end: Option<usize> = None;
    for w in windows {
        let a = w.first_pass;
        let b = w.last_pass;
        if a > b || b >= run_count {
            continue;
        }
        if prev_end.is_some_and(|pe| a <= pe) {
            continue;
        }
        if (a..=b).all(&mut run_eligible) {
            out.push((a, b));
            prev_end = Some(b);
        }
    }
    out
}

/// Records compute-typed physical command lists genuinely dispatched onto
/// `queues::COMPUTE` by async-compute splitting (`FN2-GFX.2`).
#[cfg(test)]
#[inline]
pub(crate) fn record_async_routed(lists: u64) {
    count(C_RG_ASYNC_ROUTED, lists);
}

#[cold]
#[inline(never)]
fn log_async_first_decision(ctx: AsyncSubmitContext, decision: &AsyncSubmitDecision) {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, Relaxed) {
        tracing::info!(
            late = ctx.late,
            own = ctx.own,
            is_graphics = ctx.is_graphics,
            one_queue = ctx.one_queue,
            compute_queue_enabled = ctx.compute_queue_enabled,
            has_virtual_barriers = ctx.has_virtual_barriers,
            planned_windows = decision.planned_windows,
            routed_async = decision.routed_async,
            route_submission_to_compute = decision.route_submission_to_compute,
            fallback_reasons = ?decision.fallback_reasons,
            "barriers: RenderGraph hoisted pre-submit async-overlap planner active"
        );
    }
}

/// Core pure planner invoked by [`plan_submission_async_overlap`] unit tests,
/// enforcing D3D12 command-list type safety and strict RAW/WAW/WAR fallbacks.
#[cfg(test)]
pub(crate) fn plan_submission_async_overlap_with(
    ctx: AsyncSubmitContext,
    dag: &RenderGraphDag,
    run_meta: &[AsyncSubmitRunMeta],
    min_independent_passes: usize,
    record_counters: bool,
) -> AsyncSubmitDecision {
    plan_submission_async_overlap_inner(
        ctx,
        dag,
        run_meta,
        min_independent_passes,
        record_counters,
        |d, min_run| {
            let mut p = classify_async_compute_batches(d, min_run);
            p.subchsw_saved = cluster_passes(d).subchsw_saved;
            Some(p)
        },
    )
}

fn plan_submission_async_overlap_inner(
    ctx: AsyncSubmitContext,
    dag: &RenderGraphDag,
    run_meta: &[AsyncSubmitRunMeta],
    min_independent_passes: usize,
    record_counters: bool,
    eval: impl FnOnce(&RenderGraphDag, usize) -> Option<AsyncOverlapPlan>,
) -> AsyncSubmitDecision {
    let mut decision = AsyncSubmitDecision::default();
    let push_fb = |d: &mut AsyncSubmitDecision, reason: AsyncFallbackReason| {
        d.fallback_reasons.push(reason);
        if record_counters {
            count(reason.counter_idx(), 1);
        }
    };

    if !ctx.late || ctx.own {
        push_fb(&mut decision, AsyncFallbackReason::OwnOrSync);
        return decision;
    }
    if ctx.one_queue {
        push_fb(&mut decision, AsyncFallbackReason::OneQueue);
        return decision;
    }
    if !ctx.compute_queue_enabled {
        push_fb(&mut decision, AsyncFallbackReason::NoComputeQueue);
        return decision;
    }
    if dag.passes.is_empty() {
        push_fb(&mut decision, AsyncFallbackReason::EmptyDag);
        return decision;
    }

    let Some(plan) = eval(dag, min_independent_passes) else {
        push_fb(&mut decision, AsyncFallbackReason::EmptyDag);
        return decision;
    };

    if plan.windows.is_empty() {
        let has_conflict = plan.verdicts.iter().any(|&v| v == AsyncPassVerdict::BlockedConflict);
        let has_amort = plan
            .verdicts
            .iter()
            .any(|&v| v == AsyncPassVerdict::BlockedFenceAmortization);
        if has_conflict {
            push_fb(&mut decision, AsyncFallbackReason::Conflict);
        } else if has_amort {
            push_fb(&mut decision, AsyncFallbackReason::FenceAmortization);
        } else {
            push_fb(&mut decision, AsyncFallbackReason::NoComputePasses);
        }
        decision.plan = Some(plan);
        return decision;
    }

    decision.planned_windows = plan.windows.len();
    if record_counters {
        count(C_RG_ASYNC_PLANNED_WINDOWS, decision.planned_windows as u64);
    }

    let one_to_one = !ctx.has_virtual_barriers && dag.passes.len() == run_meta.len();
    let all_tagged = !run_meta.is_empty()
        && dag
            .passes
            .iter()
            .all(|p| p.run_idx != u32::MAX && (p.run_idx as usize) < run_meta.len());
    if !one_to_one && !all_tagged {
        for _ in &plan.windows {
            push_fb(&mut decision, AsyncFallbackReason::DirectListType);
        }
        decision.plan = Some(plan);
        return decision;
    }

    let mut any_window_rejected = false;
    let mut routed_any = false;
    let mut covered_runs = vec![false; run_meta.len()];
    for w in &plan.windows {
        let mut has_direct = false;
        let mut has_rt_or_job = false;
        let mut window_first_run = usize::MAX;
        let mut window_last_run = 0usize;
        let mut window_interleaved_direct = false;
        if one_to_one {
            for r in w.first_pass..=w.last_pass {
                let m = run_meta[r];
                has_direct |= !m.is_compute_list;
                has_rt_or_job |= m.has_rt_boundary || m.has_queue_job || m.has_backs || m.has_discard;
                covered_runs[r] = true;
            }
            window_first_run = w.first_pass;
            window_last_run = w.last_pass;
        } else {
            for node in &dag.passes[w.first_pass..=w.last_pass] {
                let r = node.run_idx as usize;
                let m = run_meta[r];
                has_direct |= !m.is_compute_list || node.list_kind == 1;
                has_rt_or_job |= m.has_rt_boundary || m.has_queue_job || m.has_backs || m.has_discard;
                covered_runs[r] = true;
                window_first_run = window_first_run.min(r);
                window_last_run = window_last_run.max(r);
            }
            // In virtual-barrier mode, a window spanning runs `[window_first_run..=window_last_run]`
            // is only contiguous-splittable when every run inside the range is clean compute and
            // no pass outside `w` maps into that run range.
            if !has_direct && !has_rt_or_job && window_first_run <= window_last_run {
                for (r, m) in run_meta[window_first_run..=window_last_run].iter().enumerate() {
                    let _ = r;
                    if !m.is_compute_list
                        || m.has_rt_boundary
                        || m.has_queue_job
                        || m.has_backs
                        || m.has_discard
                    {
                        window_interleaved_direct = true;
                        break;
                    }
                }
                if !window_interleaved_direct {
                    for (pi, node) in dag.passes.iter().enumerate() {
                        if pi >= w.first_pass && pi <= w.last_pass {
                            continue;
                        }
                        let r = node.run_idx as usize;
                        if r >= window_first_run && r <= window_last_run {
                            window_interleaved_direct = true;
                            break;
                        }
                    }
                }
            }
        }
        if has_direct || window_interleaved_direct {
            any_window_rejected = true;
            push_fb(&mut decision, AsyncFallbackReason::DirectListType);
            continue;
        }
        if has_rt_or_job {
            any_window_rejected = true;
            push_fb(&mut decision, AsyncFallbackReason::RtOrJob);
            continue;
        }
        if !ctx.is_graphics {
            // Already routed to `COMPUTE` by `queues::for_kind`; do not double-count `routed_async`.
            continue;
        }
        routed_any = true;
        let window_covers_all = if one_to_one {
            window_first_run == 0 && window_last_run + 1 == run_meta.len()
        } else {
            covered_runs.iter().all(|&c| c)
        };
        if !window_covers_all {
            // Proven-disjoint partial compute sub-window inside a mixed `GRAPHICS`
            // submission, normalized to contiguous run indices `[window_first_run..=window_last_run]`
            // for `Host::submit` split-submit onto `queues::COMPUTE` (`NS3-3.2`).
            // Do NOT increment `C_RG_ASYNC_ROUTED` here — `Host::submit` increments it
            // strictly after `TYPE_COMPUTE` command lists execute on `queues::COMPUTE`.
            decision.partial_windows.push(AsyncWindow {
                first_pass: window_first_run,
                last_pass: window_last_run,
                pass_count: window_last_run - window_first_run + 1,
                ..*w
            });
        }
    }
    if decision.partial_windows.len() > 1 {
        let mut raw = std::mem::take(&mut decision.partial_windows);
        raw.sort_by_key(|w| (w.first_pass, w.last_pass));
        let mut deduped: Vec<AsyncWindow> = Vec::with_capacity(raw.len());
        for w in raw {
            if deduped.last().is_some_and(|prev| w.first_pass <= prev.last_pass) {
                any_window_rejected = true;
                push_fb(&mut decision, AsyncFallbackReason::DirectListType);
            } else {
                deduped.push(w);
            }
        }
        decision.partial_windows = deduped;
    }
    let covers_whole_submit =
        !any_window_rejected && !covered_runs.is_empty() && covered_runs.iter().all(|&c| c);
    if covers_whole_submit && routed_any {
        decision.partial_windows.clear();
        decision.route_submission_to_compute = true;
        decision.routed_async = 1;
        if record_counters {
            count(C_RG_ASYNC_ROUTED, 1);
        }
    } else if !decision.partial_windows.is_empty() && record_counters {
        count(C_RG_ASYNC_PARTIAL_WINDOWS, decision.partial_windows.len() as u64);
    }
    decision.plan = Some(plan);
    decision
}

/// Live entry point hoisted into `Host::submit` (strictly before queue ordering
/// and `send_groups`, gated behind `LARP_BARRIER_GRAPH` & `LARP_RG_ASYNC_OVERLAP` &
/// `LARP_ASYNC_COMPUTE`, all default ON with `=0` kill-switches).
///
/// Compiles the submission's `larp_rendergraph::FrameGraph` so `CompiledSchedule`
/// independently verifies async-compute windows for BOTH:
/// 1. Pure-`COMPUTE` submissions arriving on `GRAPHICS` (breaking the V2 Catch-22
///    by enabling `allow_cross_submit_overlap` so `route_submission_to_compute = true`
///    executes them on `D3D12_COMMAND_LIST_TYPE_COMPUTE` with minimal fences!), and
/// 2. Already-`COMPUTE` submissions (e.g. `subrender_beside` `0x5C43` compute lists,
///    `CS_UpdateParticles`, RT BLAS builds, `gpu_decomp`) executing concurrently with
///    `GRAPHICS` on `queues::COMPUTE`.
///
/// Increments `rg_async_windows_executed` strictly when an async window actually
/// executes on `D3D12_COMMAND_LIST_TYPE_COMPUTE` (zero rubberstamping!).
/// Zero-alloc pre-snapshot early-out matching [`plan_submission_async_overlap`].
///
/// Returns `Some(decision)` (recording the exact same fallback counter and first-decision
/// log) whenever `ctx` or an empty submission guarantees immediate rejection without
/// inspecting `runs`, `HostList` locks, `CROSS_LIST_STATE`, or `RenderGraphDag` (`NS3-3.2`).
/// Preserves `!ctx.is_graphics` (`already_on_compute_q`) so already-`COMPUTE` submissions
/// (`subrender_beside`, `rt::buildq`, `gpu_decomp`) still verify via `FrameGraph::compile`.
#[inline]
pub(crate) fn try_early_out_async_overlap(
    ctx: AsyncSubmitContext,
    has_work: bool,
) -> Option<AsyncSubmitDecision> {
    if !on() || !rg_async_overlap_on() {
        return Some(AsyncSubmitDecision::default());
    }
    let reason = if !ctx.late || ctx.own {
        AsyncFallbackReason::OwnOrSync
    } else if ctx.one_queue {
        AsyncFallbackReason::OneQueue
    } else if !ctx.compute_queue_enabled {
        AsyncFallbackReason::NoComputeQueue
    } else if !has_work {
        AsyncFallbackReason::EmptyDag
    } else {
        return None;
    };
    count(reason.counter_idx(), 1);
    let mut d = AsyncSubmitDecision::default();
    d.fallback_reasons.push(reason);
    log_async_first_decision(ctx, &d);
    Some(d)
}

/// True iff `accs` references at least two distinct backing resources (avoiding
/// double-counting `HostList::entries` + `HostList::named` duplicates for the same
/// texture while still recognizing disjoint `TITLE_VA_NS` guest buffer intervals).
#[inline]
fn has_at_least_two_distinct_resources(accs: &[PassAccess]) -> bool {
    let Some(first) = accs.first() else {
        return false;
    };
    let first_is_buf = matches!(first.dep.range, ResourceRange::BufferBytes { .. });
    accs[1..].iter().any(|a| {
        let is_buf = matches!(a.dep.range, ResourceRange::BufferBytes { .. });
        a.dep.resource != first.dep.resource
            || is_buf != first_is_buf
            || (a.dep.resource == TITLE_VA_NS && !a.dep.range.overlaps(first.dep.range))
    })
}

/// True iff a single isolated `pass_idx` in a 1:1 `HostList` submission is heavy
/// enough to amortize a single fork+join fence pair on mixed `GRAPHICS` submits:
/// - must be a clean `TYPE_COMPUTE` command list (`list_kind == 2`, `has_gpu_commands`,
///   `!is_barrier_only`, no RT boundary / queue job / readback / discard), AND
/// - must be an `RtBuildPass` (BLAS/TLAS build) OR touch >= 2 distinct resources.
/// Single-resource `ComputePass` stubs and virtual-barrier micro-batches stay gated
/// by `min_independent_passes` (`NS3-3.2`).
#[inline]
fn is_single_heavy_compute_pass(
    dag: &RenderGraphDag,
    pass_idx: usize,
    run_meta: &[AsyncSubmitRunMeta],
    one_to_one: bool,
) -> bool {
    if !one_to_one {
        return false;
    }
    let Some(node) = dag.passes.get(pass_idx) else {
        return false;
    };
    if !matches!(node.kind, PassKind::ComputePass | PassKind::RtBuildPass)
        || node.has_discard
        || node.list_kind != 2
    {
        return false;
    }
    let Some(m) = run_meta.get(pass_idx) else {
        return false;
    };
    if !m.is_compute_list
        || !m.has_gpu_commands
        || m.is_barrier_only
        || m.has_rt_boundary
        || m.has_queue_job
        || m.has_backs
        || m.has_discard
    {
        return false;
    }
    let accs = dag.pass_accesses(pass_idx);
    !accs.is_empty()
        && (node.kind == PassKind::RtBuildPass || has_at_least_two_distinct_resources(accs))
}

/// Fixed-point cross-window hazard filter and trimmer for mixed `GRAPHICS` submits.
///
/// Drops conflicting compute passes out of `windows` instead of discarding clean
/// sibling sub-runs when a `BarrierPass` split window mixes hazardous and disjoint
/// compute lists (`NS3-3.2`), and re-checks every surviving `COMPUTE` pass against
/// ALL passes outside `in_kept` (including demoted compute passes that fall back to
/// `GRAPHICS`). Non-1:1 virtual-barrier windows fail closed at whole-window scope.
/// Returns `(kept_windows, dropped_any_conflict)`.
fn trim_partial_windows_cross_hazards(
    dag: &RenderGraphDag,
    windows: &[AsyncWindow],
    one_to_one: bool,
    min_independent_passes: usize,
    single_heavy_ok: impl Fn(usize) -> bool,
) -> (Vec<AsyncWindow>, bool) {
    let n = dag.passes.len();
    if n == 0 || windows.is_empty() {
        return (Vec::new(), false);
    }
    let mut in_kept = vec![false; n];
    for &w in windows {
        for (pi, flag) in in_kept.iter_mut().enumerate() {
            let r = if one_to_one { pi } else { dag.passes[pi].run_idx as usize };
            if r >= w.first_pass && r <= w.last_pass {
                *flag = true;
            }
        }
    }
    let min_run = min_independent_passes.max(1);
    let mut dropped_conflict = false;
    let mut any_demoted = false;
    let mut demoted_idx = ConflictIndex::default();
    loop {
        let mut changed = false;
        demoted_idx.clear();
        for (di, &kept) in in_kept.iter().enumerate() {
            if !kept {
                demoted_idx.insert_accesses(dag.pass_accesses(di));
            }
        }
        demoted_idx.finalize();
        if one_to_one {
            for pi in 0..n {
                if !in_kept[pi] {
                    continue;
                }
                let node = dag.passes[pi];
                let accs = dag.pass_accesses(pi);
                let bad = !matches!(node.kind, PassKind::ComputePass | PassKind::RtBuildPass)
                    || node.has_discard
                    || accs.is_empty()
                    || demoted_idx.conflicts_with_accesses(accs);
                if bad {
                    in_kept[pi] = false;
                    dropped_conflict = true;
                    any_demoted = true;
                    changed = true;
                }
            }
            for &w in windows {
                let end = w.last_pass.min(n - 1);
                let mut p = w.first_pass;
                while p <= end {
                    if !in_kept[p] {
                        p += 1;
                        continue;
                    }
                    let s = p;
                    while p <= end && in_kept[p] {
                        p += 1;
                    }
                    let len = p - s;
                    if len < min_run && !(len == 1 && single_heavy_ok(s)) {
                        for flag in &mut in_kept[s..p] {
                            *flag = false;
                        }
                        any_demoted = true;
                        changed = true;
                    }
                }
            }
        } else {
            for &w in windows {
                let mut win_active = false;
                let mut win_bad = false;
                for pi in 0..n {
                    let r = dag.passes[pi].run_idx as usize;
                    if r < w.first_pass || r > w.last_pass || !in_kept[pi] {
                        continue;
                    }
                    win_active = true;
                    let node = dag.passes[pi];
                    let accs = dag.pass_accesses(pi);
                    if !matches!(node.kind, PassKind::ComputePass | PassKind::RtBuildPass)
                        || node.has_discard
                        || accs.is_empty()
                        || demoted_idx.conflicts_with_accesses(accs)
                    {
                        win_bad = true;
                        break;
                    }
                }
                if win_active && win_bad {
                    for (pi, flag) in in_kept.iter_mut().enumerate() {
                        let r = dag.passes[pi].run_idx as usize;
                        if r >= w.first_pass && r <= w.last_pass {
                            *flag = false;
                        }
                    }
                    dropped_conflict = true;
                    any_demoted = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    if !any_demoted {
        return (windows.to_vec(), false);
    }
    let mut kept = Vec::new();
    if one_to_one {
        for &w in windows {
            let end = w.last_pass.min(n - 1);
            let mut p = w.first_pass;
            while p <= end {
                if !in_kept[p] {
                    p += 1;
                    continue;
                }
                let s = p;
                while p <= end && in_kept[p] {
                    p += 1;
                }
                kept.push(AsyncWindow {
                    first_pass: s,
                    last_pass: p - 1,
                    pass_count: p - s,
                    ..w
                });
            }
        }
    } else {
        for &w in windows {
            let still_in = (0..n).any(|pi| {
                let r = dag.passes[pi].run_idx as usize;
                r >= w.first_pass && r <= w.last_pass && in_kept[pi]
            });
            if still_in {
                kept.push(w);
            }
        }
    }
    (kept, dropped_conflict)
}

pub(crate) fn plan_submission_async_overlap(
    ctx: AsyncSubmitContext,
    dag: &RenderGraphDag,
    run_meta: &[AsyncSubmitRunMeta],
    min_independent_passes: usize,
) -> AsyncSubmitDecision {
    if let Some(early) = try_early_out_async_overlap(ctx, !dag.passes.is_empty()) {
        return early;
    }
    let fast_reject = |reason: AsyncFallbackReason| {
        count(reason.counter_idx(), 1);
        let mut d = AsyncSubmitDecision::default();
        d.fallback_reasons.push(reason);
        log_async_first_decision(ctx, &d);
        d
    };
    let has_compute_pass = dag
        .passes
        .iter()
        .any(|p| matches!(p.kind, PassKind::ComputePass | PassKind::RtBuildPass));
    if !has_compute_pass {
        return fast_reject(AsyncFallbackReason::NoComputePasses);
    }

    let all_clean_compute_runs = !run_meta.is_empty()
        && run_meta.iter().all(|m| {
            m.is_compute_list
                && !m.has_rt_boundary
                && !m.has_queue_job
                && !m.has_backs
                && !m.has_discard
        });
    let already_on_compute_q = !ctx.is_graphics && ctx.compute_queue_enabled && !ctx.one_queue;
    let pure_compute_submit = all_clean_compute_runs
        && dag.passes.iter().all(|p| {
            matches!(p.kind, PassKind::ComputePass | PassKind::RtBuildPass) && !p.has_discard
        });
    // Pure-compute submissions (`all_clean_compute_runs` + compute-only DAG, whether
    // originally `COMPUTE` or promoted guest `DIRECT` -> `TYPE_COMPUTE` via `NS3-3.2`)
    // route as a whole with zero intra-submission fork/join split fences, so even a
    // single-list pure-compute batch qualifies (`eff_min_run = 1`). Mixed `GRAPHICS`
    // submissions keep `min_independent_passes` to amortize split-submit fences.
    let eff_min_run = if pure_compute_submit {
        1
    } else {
        min_independent_passes.max(1)
    };
    let allow_cross_submit_overlap = pure_compute_submit && ctx.compute_queue_enabled && !ctx.one_queue;
    let one_to_one = !ctx.has_virtual_barriers && dag.passes.len() == run_meta.len();
    let single_heavy = |pi: usize| is_single_heavy_compute_pass(dag, pi, run_meta, one_to_one);
    let single_heavy_dyn: &dyn Fn(usize) -> bool = &single_heavy;
    let single_heavy_opt = (!pure_compute_submit && one_to_one).then_some(single_heavy_dyn);

    let mut rg_verified_windows = 0usize;
    let mut decision = plan_submission_async_overlap_inner(
        ctx,
        dag,
        run_meta,
        eff_min_run,
        true,
        |d, min_run| {
            let (plan, _clustered, rg_ver, _alias_saved, _sched, rg_ok) =
                evaluate_async_compute_window_with_opts(
                    d,
                    #[cfg(test)]
                    None,
                    min_run,
                    allow_cross_submit_overlap,
                    pure_compute_submit,
                    single_heavy_opt,
                    false,
                )?;
            if rg_ok {
                count(C_RG_PASS_GRAPH_PASSES, d.passes.len() as u64);
                count(C_RG_SCHEDULES_EXECUTED, 1);
                // NOTE: Do NOT increment `C_RG_BRIDGE_LISTS_EMITTED` or
                // `C_RG_SYNC_SPLITS_EMITTED` here — `plan_submission_async_overlap`
                // only routes queues and does NOT record bridge/split barriers!
                rg_verified_windows = rg_ver;
            }
            Some(plan)
        },
    );
    if decision.route_submission_to_compute && rg_verified_windows == 0 {
        // Fail closed if `FrameGraph::compile` did not independently verify an async window.
        decision.route_submission_to_compute = false;
        decision.routed_async = 0;
        decision.fallback_reasons.push(AsyncFallbackReason::Conflict);
        count(C_RG_ASYNC_CFB_RG_ZERO, 1);
    }
    if ctx.is_graphics && !pure_compute_submit && !decision.partial_windows.is_empty() {
        let (kept, dropped_conflict) = trim_partial_windows_cross_hazards(
            dag,
            &decision.partial_windows,
            one_to_one,
            eff_min_run,
            &single_heavy,
        );
        if dropped_conflict {
            decision.fallback_reasons.push(AsyncFallbackReason::Conflict);
            count(AsyncFallbackReason::Conflict.counter_idx(), 1);
            count(C_RG_ASYNC_CFB_TRIM, 1);
        }
        if kept != decision.partial_windows {
            decision.partial_windows = kept;
            decision.planned_windows = decision.partial_windows.len();
        }
    }
    let executed_on_compute = if decision.route_submission_to_compute {
        rg_verified_windows.max(decision.planned_windows)
    } else if already_on_compute_q
        && decision.fallback_reasons.is_empty()
        && rg_verified_windows > 0
    {
        rg_verified_windows
    } else {
        0
    };
    if executed_on_compute > 0 {
        count(C_RG_ASYNC_WINDOWS_EXECUTED, executed_on_compute as u64);
    }
    log_async_first_decision(ctx, &decision);
    decision
}

/// Per-pass eligibility classification produced by [`classify_async_compute_batches`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AsyncPassVerdict {
    /// Non-compute pass (graphics/copy/raytrace/barrier) — stays on Direct queue.
    Direct,
    /// Compute or RT-build pass that conflicts with graphics work (RAW/WAW/WAR,
    /// overlapping poolheap alias, unknown backing span, or discard write).
    BlockedConflict,
    /// Compute or RT-build pass independent of graphics work, but isolated below
    /// `min_independent_passes` so fork/join fence cost would outweigh overlap.
    BlockedFenceAmortization,
    /// Genuinely graphics-independent compute/RT-build pass grouped into a maximal
    /// single-fence [`AsyncWindow`].
    AsyncEligible { window_idx: usize },
}

/// One maximal contiguous window of graphics-independent compute/RT-build passes
/// batched under a **single** fork fence + **single** join fence (eliminating the
/// per-dispatch fence ping-pong behind legacy `LARP_ASYNC_COMPUTE=1`'s `-0.8 FPS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AsyncWindow {
    pub(crate) first_pass: usize,
    pub(crate) last_pass: usize,
    pub(crate) pass_count: usize,
    /// Single Direct -> Async fork fence placed immediately before `first_pass`.
    pub(crate) wait_before_fence: bool,
    /// Single Async -> Direct join fence placed immediately after `last_pass`.
    pub(crate) signal_after_fence: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct AsyncOverlapPlan {
    pub(crate) verdicts: Vec<AsyncPassVerdict>,
    pub(crate) windows: Vec<AsyncWindow>,
    pub(crate) async_pass_count: usize,
    pub(crate) subchsw_saved: usize,
}

/// Engine group used by [`cluster_passes`] to cut GPU subchannel switches (`subchsw`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClusterEngine {
    Graphics,
    Compute,
    Copy,
    Barrier,
}

#[inline]
fn pass_engine(kind: PassKind) -> ClusterEngine {
    match kind {
        PassKind::RenderPass | PassKind::RayTracePass => ClusterEngine::Graphics,
        PassKind::ComputePass | PassKind::RtBuildPass => ClusterEngine::Compute,
        PassKind::CopyPass => ClusterEngine::Copy,
        PassKind::BarrierPass => ClusterEngine::Barrier,
    }
}

/// One reordered execution cluster of same-engine passes (`V7-E2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PassCluster {
    pub(crate) engine: ClusterEngine,
    pub(crate) pass_indices: Vec<usize>,
}

/// Result of [`cluster_passes`] reporting original vs clustered engine switches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PassClusterPlan {
    pub(crate) clusters: Vec<PassCluster>,
    pub(crate) subchsw_before: usize,
    pub(crate) subchsw_after: usize,
    pub(crate) subchsw_saved: usize,
}

#[cfg(test)]
fn passes_conflict(dag: &RenderGraphDag, a: usize, b: usize) -> bool {
    let na = dag.passes[a];
    let nb = dag.passes[b];
    if na.has_discard || nb.has_discard {
        return true;
    }
    let aa = dag.pass_accesses(a);
    let ab = dag.pass_accesses(b);
    if aa.is_empty() || ab.is_empty() {
        return true;
    }
    for &xa in aa {
        for &xb in ab {
            if async_access_conflicts(xa, xb) {
                return true;
            }
        }
    }
    false
}

/// Sentinel resource pointer representing guest/title virtual addresses (`host.rs`).
pub(crate) const TITLE_VA_NS: usize = 1;

/// True iff `dep` is a bounded non-zero guest VA range in `TITLE_VA_NS`.
#[inline]
fn is_bounded_title_va_dep(dep: ResourceDep) -> bool {
    matches!(
        dep,
        ResourceDep {
            resource: TITLE_VA_NS,
            range: ResourceRange::BufferBytes { offset, size },
            ..
        } if offset != 0 && size > 0 && size != u64::MAX && offset.checked_add(size).is_some()
    )
}

/// Translates real D3D12 `D3D12_BARRIER_SYNC` bits (`barriers.rs`) into
/// `larp_rendergraph::types::sync` bit constants (whose upper bits differ from D3D12).
#[inline]
const fn d3d12_sync_to_rg_sync(s: u32) -> u32 {
    let mut out = 0u32;
    if (s & SYNC_ALL) != 0 {
        out |= rg::sync::ALL;
    }
    if (s & SYNC_SPLIT) != 0 {
        out |= rg::sync::SPLIT;
    }
    if (s & SYNC_DRAW) != 0 {
        out |= rg::sync::DRAW;
    }
    if (s & SYNC_INDEX_INPUT) != 0 {
        out |= rg::sync::INDEX_INPUT;
    }
    if (s & SYNC_VERTEX_SHADING) != 0 {
        out |= rg::sync::VERTEX_SHADING;
    }
    if (s & SYNC_PIXEL_SHADING) != 0 {
        out |= rg::sync::PIXEL_SHADING;
    }
    if (s & SYNC_DEPTH_STENCIL) != 0 {
        out |= rg::sync::DEPTH_STENCIL;
    }
    if (s & SYNC_RENDER_TARGET) != 0 {
        out |= rg::sync::RENDER_TARGET;
    }
    if (s & SYNC_COMPUTE_SHADING) != 0 {
        out |= rg::sync::COMPUTE_SHADING;
    }
    if (s & SYNC_RAYTRACING) != 0 {
        out |= rg::sync::RAYTRACING;
    }
    if (s & SYNC_COPY) != 0 {
        out |= rg::sync::COPY;
    }
    if (s & SYNC_RESOLVE) != 0 {
        out |= rg::sync::RESOLVE;
    }
    if (s & super::SYNC_EXECUTE_INDIRECT) != 0 {
        out |= rg::sync::EXECUTE_INDIRECT;
    }
    if (s & SYNC_ALL_SHADING) != 0 {
        out |= rg::sync::ALL_SHADING;
    }
    if (s & SYNC_NON_PIXEL_SHADING) != 0 {
        out |= rg::sync::NON_PIXEL_SHADING;
    }
    if (s & SYNC_CLEAR_UAV) != 0 {
        out |= rg::sync::CLEAR_UAV;
    }
    if (s & SYNC_BUILD_RTAS) != 0 {
        out |= rg::sync::BUILD_RTAS;
    }
    if (s & SYNC_COPY_RTAS) != 0 {
        out |= rg::sync::COPY_RTAS;
    }
    out
}

#[inline]
const fn rg_sync_to_d3d12_sync(s: u32) -> u32 {
    if (s & rg::sync::SPLIT) != 0 {
        return SYNC_SPLIT;
    }
    if (s & rg::sync::ALL) != 0 {
        return SYNC_ALL;
    }
    let mut out = 0u32;
    if (s & rg::sync::DRAW) != 0 {
        out |= SYNC_DRAW;
    }
    if (s & rg::sync::INDEX_INPUT) != 0 {
        out |= SYNC_INDEX_INPUT;
    }
    if (s & rg::sync::VERTEX_SHADING) != 0 {
        out |= SYNC_VERTEX_SHADING;
    }
    if (s & rg::sync::PIXEL_SHADING) != 0 {
        out |= SYNC_PIXEL_SHADING;
    }
    if (s & rg::sync::DEPTH_STENCIL) != 0 {
        out |= SYNC_DEPTH_STENCIL;
    }
    if (s & rg::sync::RENDER_TARGET) != 0 {
        out |= SYNC_RENDER_TARGET;
    }
    if (s & rg::sync::COMPUTE_SHADING) != 0 {
        out |= SYNC_COMPUTE_SHADING;
    }
    if (s & rg::sync::RAYTRACING) != 0 {
        out |= SYNC_RAYTRACING;
    }
    if (s & rg::sync::COPY) != 0 {
        out |= SYNC_COPY;
    }
    if (s & rg::sync::RESOLVE) != 0 {
        out |= SYNC_RESOLVE;
    }
    if (s & rg::sync::EXECUTE_INDIRECT) != 0 {
        out |= SYNC_EXECUTE_INDIRECT;
    }
    if (s & rg::sync::ALL_SHADING) != 0 {
        out |= SYNC_ALL_SHADING;
    }
    if (s & rg::sync::NON_PIXEL_SHADING) != 0 {
        out |= SYNC_NON_PIXEL_SHADING;
    }
    if (s & rg::sync::CLEAR_UAV) != 0 {
        out |= SYNC_CLEAR_UAV;
    }
    if (s & rg::sync::BUILD_RTAS) != 0 {
        out |= SYNC_BUILD_RTAS;
    }
    if (s & rg::sync::COPY_RTAS) != 0 {
        out |= SYNC_COPY_RTAS;
    }
    out
}

#[inline]
const fn d3d12_access_to_rg_access(a: u32) -> u32 {
    if a == ACCESS_NO_ACCESS {
        return rg::access::NO_ACCESS;
    }
    if a == ACCESS_COMMON {
        return rg::access::COMMON;
    }
    let mut out = 0u32;
    if (a & ACCESS_VERTEX_BUFFER) != 0 {
        out |= rg::access::VERTEX_BUFFER;
    }
    if (a & ACCESS_CONSTANT_BUFFER) != 0 {
        out |= rg::access::CONSTANT_BUFFER;
    }
    if (a & ACCESS_INDEX_BUFFER) != 0 {
        out |= rg::access::INDEX_BUFFER;
    }
    if (a & ACCESS_RENDER_TARGET) != 0 {
        out |= rg::access::RENDER_TARGET;
    }
    if (a & ACCESS_UNORDERED_ACCESS) != 0 {
        out |= rg::access::UNORDERED_ACCESS;
    }
    if (a & ACCESS_DEPTH_STENCIL_WRITE) != 0 {
        out |= rg::access::DEPTH_STENCIL_WRITE;
    }
    if (a & ACCESS_DEPTH_STENCIL_READ) != 0 {
        out |= rg::access::DEPTH_STENCIL_READ;
    }
    if (a & ACCESS_SHADER_RESOURCE) != 0 {
        out |= rg::access::SHADER_RESOURCE;
    }
    if (a & ACCESS_INDIRECT_ARGUMENT) != 0 {
        out |= rg::access::INDIRECT_ARGUMENT;
    }
    if (a & ACCESS_COPY_DEST) != 0 {
        out |= rg::access::COPY_DEST;
    }
    if (a & ACCESS_COPY_SOURCE) != 0 {
        out |= rg::access::COPY_SOURCE;
    }
    if (a & ACCESS_RESOLVE_DEST) != 0 {
        out |= rg::access::RESOLVE_DEST;
    }
    if (a & ACCESS_RESOLVE_SOURCE) != 0 {
        out |= rg::access::RESOLVE_SOURCE;
    }
    if (a & ACCESS_RTAS_READ) != 0 {
        out |= rg::access::RTAS_READ;
    }
    if (a & ACCESS_RTAS_WRITE) != 0 {
        out |= rg::access::RTAS_WRITE;
    }
    if (a & ACCESS_SHADING_RATE_SOURCE) != 0 {
        out |= rg::access::SHADING_RATE_SOURCE;
    }
    out
}

#[inline]
const fn rg_access_to_d3d12_access(a: u32) -> u32 {
    if a == rg::access::NO_ACCESS {
        return ACCESS_NO_ACCESS;
    }
    if a == rg::access::COMMON {
        return ACCESS_COMMON;
    }
    let mut out = 0u32;
    if (a & rg::access::VERTEX_BUFFER) != 0 {
        out |= ACCESS_VERTEX_BUFFER;
    }
    if (a & rg::access::CONSTANT_BUFFER) != 0 {
        out |= ACCESS_CONSTANT_BUFFER;
    }
    if (a & rg::access::INDEX_BUFFER) != 0 {
        out |= ACCESS_INDEX_BUFFER;
    }
    if (a & rg::access::RENDER_TARGET) != 0 {
        out |= ACCESS_RENDER_TARGET;
    }
    if (a & rg::access::UNORDERED_ACCESS) != 0 {
        out |= ACCESS_UNORDERED_ACCESS;
    }
    if (a & rg::access::DEPTH_STENCIL_WRITE) != 0 {
        out |= ACCESS_DEPTH_STENCIL_WRITE;
    }
    if (a & rg::access::DEPTH_STENCIL_READ) != 0 {
        out |= ACCESS_DEPTH_STENCIL_READ;
    }
    if (a & rg::access::SHADER_RESOURCE) != 0 {
        out |= ACCESS_SHADER_RESOURCE;
    }
    if (a & rg::access::INDIRECT_ARGUMENT) != 0 {
        out |= ACCESS_INDIRECT_ARGUMENT;
    }
    if (a & rg::access::COPY_DEST) != 0 {
        out |= ACCESS_COPY_DEST;
    }
    if (a & rg::access::COPY_SOURCE) != 0 {
        out |= ACCESS_COPY_SOURCE;
    }
    if (a & rg::access::RESOLVE_DEST) != 0 {
        out |= ACCESS_RESOLVE_DEST;
    }
    if (a & rg::access::RESOLVE_SOURCE) != 0 {
        out |= ACCESS_RESOLVE_SOURCE;
    }
    if (a & rg::access::RTAS_READ) != 0 {
        out |= ACCESS_RTAS_READ;
    }
    if (a & rg::access::RTAS_WRITE) != 0 {
        out |= ACCESS_RTAS_WRITE;
    }
    if (a & rg::access::SHADING_RATE_SOURCE) != 0 {
        out |= ACCESS_SHADING_RATE_SOURCE;
    }
    out
}

#[inline]
const fn d3d12_layout_to_rg_layout(l: u32) -> rg::ResourceLayout {
    match l {
        LAYOUT_UNDEFINED => rg::ResourceLayout::Undefined,
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON | LAYOUT_COMPUTE_COMMON => rg::ResourceLayout::Common,
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ | LAYOUT_COMPUTE_GENERIC_READ => {
            rg::ResourceLayout::GenericRead
        }
        LAYOUT_RENDER_TARGET => rg::ResourceLayout::RenderTarget,
        LAYOUT_UNORDERED_ACCESS
        | LAYOUT_DIRECT_UNORDERED_ACCESS
        | LAYOUT_COMPUTE_UNORDERED_ACCESS => rg::ResourceLayout::UnorderedAccess,
        LAYOUT_DEPTH_STENCIL_WRITE => rg::ResourceLayout::DepthStencilWrite,
        LAYOUT_DEPTH_STENCIL_READ => rg::ResourceLayout::DepthStencilRead,
        LAYOUT_SHADER_RESOURCE
        | LAYOUT_DIRECT_SHADER_RESOURCE
        | LAYOUT_COMPUTE_SHADER_RESOURCE => rg::ResourceLayout::ShaderResource,
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE | LAYOUT_COMPUTE_COPY_SOURCE => {
            rg::ResourceLayout::CopySource
        }
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => {
            rg::ResourceLayout::CopyDest
        }
        LAYOUT_RESOLVE_SOURCE => rg::ResourceLayout::ResolveSource,
        LAYOUT_RESOLVE_DEST => rg::ResourceLayout::ResolveDest,
        _ => rg::ResourceLayout::Common,
    }
}

#[inline]
const fn rg_layout_to_d3d12_layout(l: rg::ResourceLayout) -> u32 {
    match l {
        rg::ResourceLayout::Undefined => LAYOUT_UNDEFINED,
        rg::ResourceLayout::Common | rg::ResourceLayout::Present => LAYOUT_COMMON,
        rg::ResourceLayout::GenericRead => LAYOUT_GENERIC_READ,
        rg::ResourceLayout::RenderTarget => LAYOUT_RENDER_TARGET,
        rg::ResourceLayout::UnorderedAccess => LAYOUT_UNORDERED_ACCESS,
        rg::ResourceLayout::DepthStencilWrite => LAYOUT_DEPTH_STENCIL_WRITE,
        rg::ResourceLayout::DepthStencilRead => LAYOUT_DEPTH_STENCIL_READ,
        rg::ResourceLayout::ShaderResource => LAYOUT_SHADER_RESOURCE,
        rg::ResourceLayout::CopySource => LAYOUT_COPY_SOURCE,
        rg::ResourceLayout::CopyDest => LAYOUT_COPY_DEST,
        rg::ResourceLayout::ResolveSource => LAYOUT_RESOLVE_SOURCE,
        rg::ResourceLayout::ResolveDest => LAYOUT_RESOLVE_DEST,
    }
}

/// Lowers live merged [`OwnedBatch`]es into a reusable `larp_rendergraph::FrameGraph`
/// using actual D3D12 `layout[0]`/`layout[1]`, `access`, and `sync` states so synthesized
/// [`rg::BoundaryBridgePlan`]s never fabricate `COMMON` vs `RENDER_TARGET` mismatches.
fn lower_merged_batches_to_frame_graph_into(
    batches: &[OwnedBatch],
    is_compute: bool,
    meta_out: &mut Vec<RgResourceMeta>,
    fg: &mut rg::FrameGraph,
    spare_passes: &mut Vec<rg::PassNode>,
    res_ids: &mut crate::host::FastMap<(usize, [u32; 6], bool), rg::ResourceId>,
) {
    fg.reset_for_reuse(spare_passes);
    meta_out.clear();
    if meta_out.capacity() > 2048 {
        meta_out.shrink_to(512);
    }
    res_ids.clear();
    if res_ids.capacity() > 2048 {
        *res_ids = crate::host::FastMap::default();
    }
    for (idx, b) in batches.iter().enumerate() {
        let kind = if is_compute {
            rg::PassKind::Compute
        } else {
            match infer_pass_kind_from_slices(&b.globals, &b.buffers, &b.textures) {
                PassKind::ComputePass | PassKind::RtBuildPass => rg::PassKind::Compute,
                PassKind::CopyPass => rg::PassKind::Copy,
                PassKind::RenderPass | PassKind::RayTracePass | PassKind::BarrierPass => {
                    rg::PassKind::Graphics
                }
            }
        };
        let mut p = if let Some(mut recycled) = spare_passes.pop() {
            recycled.reinit_for_reuse("", kind);
            recycled
        } else {
            rg::PassNode::new(rg::PassId(idx as u32), "", kind)
        };
        p.has_global_barrier = !b.globals.is_empty();
        p.allow_async = kind == rg::PassKind::Compute && !p.has_global_barrier;
        for buf in &b.buffers {
            if buf.resource.is_null() {
                continue;
            }
            let key = (buf.resource as usize, WHOLE, true);
            let res_id = if let Some(&id) = res_ids.get(&key) {
                id
            } else {
                let id = fg.add_persistent_resource(
                    "",
                    rg::ResourceKind::Buffer,
                    0,
                    buf.size.max(64 << 10),
                    rg::ResourceLayout::Common,
                );
                res_ids.insert(key, id);
                meta_out.push(RgResourceMeta {
                    raw: buf.resource as usize,
                    sub: WHOLE,
                    is_buf: true,
                });
                id
            };
            let usage = rg::ResourceUsage::buffer(
                res_id,
                d3d12_sync_to_rg_sync(buf.sync[1]),
                d3d12_access_to_rg_access(buf.access[1]),
            )
            .with_byte_range(buf.offset, buf.size);
            if is_buffer_readonly_access(buf.access[1]) {
                p.reads.push(usage);
            } else {
                p.writes.push(usage);
            }
        }
        for t in &b.textures {
            if t.resource.is_null()
                || has_split(t.sync)
                || is_compute_queue_layout(t.layout[0])
                || is_compute_queue_layout(t.layout[1])
            {
                continue;
            }
            let key = (t.resource as usize, t.sub, false);
            let res_id = if let Some(&id) = res_ids.get(&key) {
                id
            } else {
                let init = d3d12_layout_to_rg_layout(t.layout[0]);
                let id = fg.add_persistent_resource(
                    "",
                    rg::ResourceKind::TextureRtDs,
                    28,
                    64 << 10,
                    init,
                );
                res_ids.insert(key, id);
                meta_out.push(RgResourceMeta {
                    raw: t.resource as usize,
                    sub: t.sub,
                    is_buf: false,
                });
                id
            };
            let sub = if t.sub[0] != u32::MAX && t.sub[1] > 0 {
                rg::SubresourceRange {
                    first_mip: t.sub[0].min(u16::MAX as u32) as u16,
                    mip_count: t.sub[1].min(u16::MAX as u32) as u16,
                    first_slice: t.sub[2].min(u16::MAX as u32) as u16,
                    slice_count: t.sub[3].min(u16::MAX as u32) as u16,
                }
            } else {
                rg::SubresourceRange::ALL
            };
            let mut usage = rg::ResourceUsage::texture(
                res_id,
                d3d12_sync_to_rg_sync(t.sync[1]),
                d3d12_access_to_rg_access(t.access[1]),
                d3d12_layout_to_rg_layout(t.layout[1]),
            )
            .with_subresources(sub);
            if t.discards_contents() || t.flags != 0 {
                usage = usage.with_discard();
            }
            if is_tex_readonly_access(t.access[1]) && !usage.discard {
                p.reads.push(usage);
            } else {
                p.writes.push(usage);
            }
        }
        fg.add_pass(p);
    }
}

/// Fast zero-alloc check whether `dag` contains at least 2 distinct pooled
/// transient resources eligible for interval aliasing (`NS3-3.2`).
#[inline]
#[cfg(test)]
fn dag_has_aliasable_pooled_pair(dag: &RenderGraphDag) -> bool {
    let mut first_res: usize = 0;
    for acc in &dag.accesses {
        if let Some((space, start, end)) = acc.dep.span
            && (space & super::discard_zero::COMMITTED_SPACE_BIT) == 0
            && start < end
            && end != u64::MAX
            && acc.dep.resource != 0
        {
            if first_res == 0 {
                first_res = acc.dep.resource;
            } else if acc.dep.resource != first_res {
                return true;
            }
        }
    }
    false
}

/// Zero-allocation pre-check deciding whether `record_batches` actually needs
/// cross-segment [`rg::BridgeSolver`] reconciliation or `FrameGraph::compile`
/// async planning (`NS3-3.2` CPU-Prep guard).
///
/// Returns `(has_cross_batch_overlap, can_plan_async)`:
/// - `has_cross_batch_overlap`: `true` iff any non-null texture or buffer resource
///   appears in `>= 2` merged batches (where a cross-segment layout mismatch such
///   as `COMMON` vs `RENDER_TARGET` `id=1334` can occur).
/// - `can_plan_async`: `true` iff multi-queue async compute is enabled (`!one_queue`,
///   `!is_compute`, `async_on`) AND `batches` contains BOTH a compute batch and a
///   graphics batch (otherwise `FrameGraph::compile` cannot form an async window).
fn merged_batches_need_rg(
    batches: &[OwnedBatch],
    is_compute: bool,
    one_queue: bool,
    async_on: bool,
) -> (bool, bool) {
    if batches.len() < 2 {
        return (false, false);
    }
    let mut has_cross_batch_overlap = false;
    'outer: for i in 0..batches.len() {
        let bi = &batches[i];
        for ti in &bi.textures {
            if ti.resource.is_null() {
                continue;
            }
            let ptr = ti.resource as usize;
            for bj in &batches[i + 1..] {
                if bj.textures.iter().any(|tj| tj.resource as usize == ptr) {
                    has_cross_batch_overlap = true;
                    break 'outer;
                }
            }
        }
        for bufi in &bi.buffers {
            if bufi.resource.is_null() {
                continue;
            }
            let ptr = bufi.resource as usize;
            for bj in &batches[i + 1..] {
                if bj.buffers.iter().any(|bufj| bufj.resource as usize == ptr) {
                    has_cross_batch_overlap = true;
                    break 'outer;
                }
            }
        }
    }
    let can_plan_async = if !one_queue && !is_compute && async_on {
        let mut has_cmp = false;
        let mut has_gfx = false;
        for b in batches {
            match infer_pass_kind_from_slices(&b.globals, &b.buffers, &b.textures) {
                PassKind::ComputePass | PassKind::RtBuildPass => has_cmp = true,
                PassKind::RenderPass | PassKind::RayTracePass => has_gfx = true,
                PassKind::CopyPass | PassKind::BarrierPass => {}
            }
            if has_cmp && has_gfx {
                break;
            }
        }
        has_cmp && has_gfx
    } else {
        false
    };
    (has_cross_batch_overlap, can_plan_async)
}

/// Strict D3D12 Enhanced Barriers `(access, layout)` compatibility check (`id=1332`)
/// used by cross-segment `BridgeSolver` reconciliation and `BridgeCmdList` lowering.
#[inline]
const fn tex_access_layout_compatible(access: u32, layout: u32) -> bool {
    if access == ACCESS_NO_ACCESS {
        return true;
    }
    if layout == LAYOUT_UNDEFINED {
        return false;
    }
    if access == ACCESS_COMMON {
        return true;
    }
    let allowed = match layout {
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON | LAYOUT_COMPUTE_COMMON => {
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST
        }
        LAYOUT_GENERIC_READ | LAYOUT_COMPUTE_GENERIC_READ => {
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE
        }
        LAYOUT_DIRECT_GENERIC_READ => {
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_DEPTH_STENCIL_READ
        }
        LAYOUT_RENDER_TARGET => ACCESS_RENDER_TARGET,
        LAYOUT_UNORDERED_ACCESS
        | LAYOUT_DIRECT_UNORDERED_ACCESS
        | LAYOUT_COMPUTE_UNORDERED_ACCESS => ACCESS_UNORDERED_ACCESS,
        LAYOUT_DEPTH_STENCIL_WRITE => ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ,
        LAYOUT_DEPTH_STENCIL_READ => ACCESS_DEPTH_STENCIL_READ,
        LAYOUT_SHADER_RESOURCE
        | LAYOUT_DIRECT_SHADER_RESOURCE
        | LAYOUT_COMPUTE_SHADER_RESOURCE => ACCESS_SHADER_RESOURCE,
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE | LAYOUT_COMPUTE_COPY_SOURCE => {
            ACCESS_COPY_SOURCE
        }
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => ACCESS_COPY_DEST,
        LAYOUT_RESOLVE_SOURCE => ACCESS_RESOLVE_SOURCE,
        LAYOUT_RESOLVE_DEST => ACCESS_RESOLVE_DEST,
        LAYOUT_SHADING_RATE_SOURCE => ACCESS_SHADING_RATE_SOURCE,
        _ => return false,
    };
    (access & !allowed) == 0
}

/// Validates or derives a D3D12-legal, compute-queue-safe, non-`SYNC_ALL` `(sync, access)`
/// pair compatible with `layout` for `BridgeCmdList` texture barriers (`NS3-3.2`).
#[inline]
fn sanitize_bridge_side(
    is_compute: bool,
    sync: u32,
    access: u32,
    layout: u32,
) -> Option<(u32, u32)> {
    const COMPUTE_LEGAL_SYNC: u32 = SYNC_COMPUTE_SHADING
        | SYNC_COPY
        | SYNC_EXECUTE_INDIRECT
        | SYNC_CLEAR_UAV
        | SYNC_BUILD_RTAS
        | SYNC_COPY_RTAS
        | SYNC_RAYTRACING;
    if layout == LAYOUT_UNDEFINED {
        return Some((SYNC_NONE, ACCESS_NO_ACCESS));
    }
    let queue_sync_ok = !is_compute || (sync & !COMPUTE_LEGAL_SYNC) == 0;
    let copy_common_hazard = (sync & SYNC_COPY) != 0 && access == ACCESS_COMMON;
    if queue_sync_ok
        && !copy_common_hazard
        && (sync & (SYNC_ALL | SYNC_SPLIT)) == 0
        && super::pair_legal(sync, access, layout)
        && tex_access_layout_compatible(access, layout)
    {
        return Some((sync, access));
    }
    match layout {
        LAYOUT_RENDER_TARGET if !is_compute => Some((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET)),
        LAYOUT_UNORDERED_ACCESS
        | LAYOUT_DIRECT_UNORDERED_ACCESS
        | LAYOUT_COMPUTE_UNORDERED_ACCESS => Some((
            if is_compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING },
            ACCESS_UNORDERED_ACCESS,
        )),
        LAYOUT_SHADER_RESOURCE
        | LAYOUT_DIRECT_SHADER_RESOURCE
        | LAYOUT_COMPUTE_SHADER_RESOURCE => Some((
            if is_compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING },
            ACCESS_SHADER_RESOURCE,
        )),
        LAYOUT_DEPTH_STENCIL_WRITE if !is_compute => {
            Some((SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE))
        }
        LAYOUT_DEPTH_STENCIL_READ if !is_compute => {
            Some((SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ))
        }
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE | LAYOUT_COMPUTE_COPY_SOURCE => {
            Some((SYNC_COPY, ACCESS_COPY_SOURCE))
        }
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => {
            Some((SYNC_COPY, ACCESS_COPY_DEST))
        }
        LAYOUT_RESOLVE_SOURCE if !is_compute => Some((SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE)),
        LAYOUT_RESOLVE_DEST if !is_compute => Some((SYNC_RESOLVE, ACCESS_RESOLVE_DEST)),
        LAYOUT_SHADING_RATE_SOURCE if !is_compute => {
            Some((SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE))
        }
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ | LAYOUT_COMPUTE_GENERIC_READ => Some((
            if is_compute {
                SYNC_COMPUTE_SHADING | SYNC_COPY
            } else {
                SYNC_ALL_SHADING | SYNC_COPY
            },
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
        )),
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON | LAYOUT_COMPUTE_COMMON => Some((
            if is_compute { SYNC_COMPUTE_SHADING } else { SYNC_ALL_SHADING },
            ACCESS_COMMON,
        )),
        _ => None,
    }
}

/// Resolves the exact live D3D12 layout of `(raw, sub)` left by `prev_batches`
/// (preserving queue-specific `LAYOUT_DIRECT_*` encodings when present), falling
/// back to `rg_layout_to_d3d12_layout(rg_before)`.
#[inline]
fn resolve_live_d3d12_layout(
    prev_batches: &[OwnedBatch],
    raw: usize,
    sub: [u32; 6],
    rg_before: rg::ResourceLayout,
) -> u32 {
    for b in prev_batches.iter().rev() {
        for t in b.textures.iter().rev() {
            if t.resource as usize == raw
                && t.sub == sub
                && !has_split(t.sync)
                && d3d12_layout_to_rg_layout(t.layout[1]) == rg_before
            {
                return t.layout[1];
            }
        }
    }
    rg_layout_to_d3d12_layout(rg_before)
}

/// Solves cross-segment `(ResourceId, Subresource) -> LiveLayout` transitions
/// over `batches` using `larp_rendergraph::BridgeSolver` (`< 80 µs`, zero `BTreeMap`)
/// and reconciles BOTH `LAYOUT_COMMON` AND non-`COMMON` concrete stale layouts
/// (`RENDER_TARGET` / `UNORDERED_ACCESS` / `SHADER_RESOURCE` / `COPY_*`, `id=1334`)
/// across consecutive segments with **0** `SYNC_ALL` drains (`NS3-3.2`).
#[allow(clippy::too_many_arguments)]
fn solve_merged_batches_with_bridge_solver(
    batches: &mut [OwnedBatch],
    is_compute: bool,
    solver: &mut rg::BridgeSolver,
    seg_initial: &mut Vec<(rg::ResourceId, rg::ResourceKind, rg::ResourceLayout)>,
    seg_boundaries: &mut Vec<rg::SegmentBoundary>,
    solved_bridges: &mut Vec<rg::BoundaryBridgePlan>,
    res_ids: &mut crate::host::FastMap<(usize, [u32; 6], bool), rg::ResourceId>,
    meta_out: &mut Vec<RgResourceMeta>,
) {
    seg_initial.clear();
    if seg_initial.capacity() > 2048 {
        seg_initial.shrink_to(512);
    }
    solved_bridges.clear();
    res_ids.clear();
    if res_ids.capacity() > 2048 {
        *res_ids = crate::host::FastMap::default();
    }
    meta_out.clear();
    if meta_out.capacity() > 2048 {
        meta_out.shrink_to(512);
    }
    if batches.len() < 2 {
        if seg_boundaries.len() > 64 {
            seg_boundaries.truncate(64);
        }
        return;
    }
    let seg_len = batches.len();
    if seg_boundaries.len() < seg_len {
        seg_boundaries.resize_with(seg_len, Default::default);
    }

    let mut next_id = 0u32;
    let mut intern = |raw: usize,
                      sub: [u32; 6],
                      is_buf: bool,
                      init_layout: rg::ResourceLayout|
     -> rg::ResourceId {
        let key = (raw, sub, is_buf);
        if let Some(&id) = res_ids.get(&key) {
            return id;
        }
        let id = rg::ResourceId(next_id);
        next_id += 1;
        res_ids.insert(key, id);
        let kind = if is_buf {
            rg::ResourceKind::Buffer
        } else {
            rg::ResourceKind::TextureRtDs
        };
        seg_initial.push((id, kind, init_layout));
        meta_out.push(RgResourceMeta { raw, sub, is_buf });
        id
    };

    for (idx, b) in batches.iter().enumerate() {
        let kind = if is_compute {
            rg::PassKind::Compute
        } else {
            match infer_pass_kind_from_slices(&b.globals, &b.buffers, &b.textures) {
                PassKind::ComputePass | PassKind::RtBuildPass => rg::PassKind::Compute,
                PassKind::CopyPass => rg::PassKind::Copy,
                PassKind::RenderPass | PassKind::RayTracePass | PassKind::BarrierPass => {
                    rg::PassKind::Graphics
                }
            }
        };
        let seg = &mut seg_boundaries[idx];
        seg.clear_for_reuse();
        seg.segment_id = idx as u32;
        seg.kind = kind;
        let touch_need = b.buffers.len() + b.textures.len();
        if seg.first_touches.capacity() < touch_need {
            seg.first_touches.reserve(touch_need - seg.first_touches.capacity());
        }
        if seg.final_touches.capacity() < touch_need {
            seg.final_touches.reserve(touch_need - seg.final_touches.capacity());
        }
        let first_touches = &mut seg.first_touches;
        let final_touches = &mut seg.final_touches;
        for buf in &b.buffers {
            if buf.resource.is_null() {
                continue;
            }
            let id = intern(buf.resource as usize, WHOLE, true, rg::ResourceLayout::Common);
            let br = rg::ByteRange { offset: buf.offset, size: buf.size };
            first_touches.push(rg::SegmentResourceTouch {
                resource: id,
                kind: rg::ResourceKind::Buffer,
                range: rg::SubresourceRange::ALL,
                byte_range: br,
                sync: d3d12_sync_to_rg_sync(buf.sync[0]),
                access: d3d12_access_to_rg_access(buf.access[0]),
                layout: rg::ResourceLayout::Common,
                is_write: !is_buffer_readonly_access(buf.access[0]),
                discard: false,
            });
            final_touches.push(rg::SegmentResourceTouch {
                resource: id,
                kind: rg::ResourceKind::Buffer,
                range: rg::SubresourceRange::ALL,
                byte_range: br,
                sync: d3d12_sync_to_rg_sync(buf.sync[1]),
                access: d3d12_access_to_rg_access(buf.access[1]),
                layout: rg::ResourceLayout::Common,
                is_write: !is_buffer_readonly_access(buf.access[1]),
                discard: false,
            });
        }
        for t in &b.textures {
            if t.resource.is_null()
                || has_split(t.sync)
                || is_compute_queue_layout(t.layout[0])
                || is_compute_queue_layout(t.layout[1])
            {
                continue;
            }
            let l0 = d3d12_layout_to_rg_layout(t.layout[0]);
            let l1 = d3d12_layout_to_rg_layout(t.layout[1]);
            let id = intern(t.resource as usize, t.sub, false, l0);
            let sub = if t.sub[0] != u32::MAX && t.sub[1] > 0 {
                rg::SubresourceRange {
                    first_mip: t.sub[0].min(u16::MAX as u32) as u16,
                    mip_count: t.sub[1].min(u16::MAX as u32) as u16,
                    first_slice: t.sub[2].min(u16::MAX as u32) as u16,
                    slice_count: t.sub[3].min(u16::MAX as u32) as u16,
                }
            } else {
                rg::SubresourceRange::ALL
            };
            let discard = t.discards_contents() || t.flags != 0;
            first_touches.push(rg::SegmentResourceTouch {
                resource: id,
                kind: rg::ResourceKind::TextureRtDs,
                range: sub,
                byte_range: rg::ByteRange::ALL,
                sync: d3d12_sync_to_rg_sync(t.sync[0]),
                access: d3d12_access_to_rg_access(t.access[0]),
                layout: l0,
                is_write: !is_tex_readonly_access(t.access[0]) && t.access[0] != ACCESS_NO_ACCESS,
                discard,
            });
            final_touches.push(rg::SegmentResourceTouch {
                resource: id,
                kind: rg::ResourceKind::TextureRtDs,
                range: sub,
                byte_range: rg::ByteRange::ALL,
                sync: d3d12_sync_to_rg_sync(t.sync[1]),
                access: d3d12_access_to_rg_access(t.access[1]),
                layout: l1,
                is_write: !is_tex_readonly_access(t.access[1]) || discard,
                discard,
            });
        }
    }

    solver.solve_segments_into(seg_initial, &seg_boundaries[..seg_len], solved_bridges);
    if seg_boundaries.len() > 64 {
        seg_boundaries.truncate(64);
        if seg_boundaries.capacity() > 128 {
            seg_boundaries.shrink_to(64);
        }
    }

    // Reconcile cross-segment stale layouts (BOTH `LAYOUT_COMMON` AND non-`COMMON`
    // concrete layouts like `RENDER_TARGET` / `UNORDERED_ACCESS` / `SHADER_RESOURCE`)
    // directly on `batches[before_segment]` whenever `nt` can legally start from the
    // live layout without losing producer hazard coverage (`0` `SYNC_ALL`, `0` extra
    // barriers). When `nt.access[0]` is tied to the stale layout (e.g. `UNORDERED_ACCESS`
    // while live layout is `RENDER_TARGET`), leave `nt` intact so `collect_bridge_plan_ops`
    // emits a minimal 1-barrier `BridgeCmdList` transition curing D3D12 Debug `id=1334`.
    let mut reconciled = 0u64;
    for bridge in solved_bridges.iter() {
        debug_assert!(!bridge.has_sync_all_drain());
        let before_idx = bridge.before_segment;
        if before_idx == 0 || before_idx >= batches.len() {
            continue;
        }
        let (prev_slice, rest) = batches.split_at_mut(before_idx);
        let next_b = &mut rest[0];
        for tb in &bridge.textures {
            if tb.discard
                || tb.layout_before == rg::ResourceLayout::Undefined
                || tb.layout_after == rg::ResourceLayout::Undefined
                || tb.layout_before == tb.layout_after
            {
                continue;
            }
            let Some(meta) = meta_out.get(tb.resource.0 as usize) else {
                continue;
            };
            if meta.is_buf || meta.raw == 0 {
                continue;
            }
            let live_before =
                resolve_live_d3d12_layout(prev_slice, meta.raw, meta.sub, tb.layout_before);
            let s0 = rg_sync_to_d3d12_sync(tb.sync_before);
            let a0 = rg_access_to_d3d12_access(tb.access_before);
            for nt in &mut next_b.textures {
                if nt.resource as usize != meta.raw
                    || nt.sub != meta.sub
                    || has_split(nt.sync)
                    || nt.flags != 0
                    || nt.discards_contents()
                    || nt.layout[0] == live_before
                    || d3d12_layout_to_rg_layout(nt.layout[0]) != tb.layout_after
                {
                    continue;
                }
                let hazard_covered = s0 == SYNC_NONE
                    || (super::sync_covers(nt.sync[0], s0) && super::access_covers(nt.access[0], a0));
                if hazard_covered
                    && super::pair_legal(nt.sync[0], nt.access[0], live_before)
                    && tex_access_layout_compatible(nt.access[0], live_before)
                {
                    nt.layout[0] = live_before;
                    reconciled += 1;
                } else if nt.sync[0] == SYNC_NONE && nt.access[0] == ACCESS_NO_ACCESS {
                    if let Some((clean_s0, clean_a0)) =
                        sanitize_bridge_side(is_compute, s0, a0, live_before)
                    {
                        nt.sync[0] = clean_s0;
                        nt.access[0] = clean_a0;
                        nt.layout[0] = live_before;
                        reconciled += 1;
                    }
                }
            }
        }
    }
    if reconciled > 0 {
        count(C_RG_BRIDGE_LAYOUT_RECONCILED, reconciled);
    }
}

/// Pure, unit-testable lowering of uncovered [`rg::BoundaryBridgePlan`] ops between
/// `prev_batches` and `next_batch` into D3D12 Enhanced Barriers (`BridgeCmdList`).
/// Guarantees zero duplicate transitions, zero unpaired `SYNC_SPLIT` halves, zero
/// `SYNC_ALL` drains, and strict `pair_legal` + `(access, layout)` legality (`NS3-3.2`).
#[allow(clippy::too_many_arguments)]
fn collect_bridge_plan_ops(
    is_compute: bool,
    prev_batches: &[OwnedBatch],
    next_batch: &OwnedBatch,
    bridge: &rg::BoundaryBridgePlan,
    rg_meta: &[RgResourceMeta],
    out_globals: &mut Vec<Global>,
    out_buffers: &mut Vec<Buffer>,
    out_textures: &mut Vec<Texture>,
) -> bool {
    out_globals.clear();
    out_buffers.clear();
    out_textures.clear();
    if next_batch.globals.is_empty() {
        for g in &bridge.globals {
            if rg::global_barrier_copy_common_safe(*g)
                && (g.sync_before & rg::sync::ALL) == 0
                && (g.sync_after & rg::sync::ALL) == 0
            {
                out_globals.push(Global {
                    sync: [
                        rg_sync_to_d3d12_sync(g.sync_before),
                        rg_sync_to_d3d12_sync(g.sync_after),
                    ],
                    access: [
                        rg_access_to_d3d12_access(g.access_before),
                        rg_access_to_d3d12_access(g.access_after),
                    ],
                });
            }
        }
    }
    for b in &bridge.buffers {
        let Some(meta) = rg_meta.get(b.resource.0 as usize) else {
            continue;
        };
        if !meta.is_buf
            || meta.raw == 0
            || next_batch
                .buffers
                .iter()
                .any(|nb| nb.resource as usize == meta.raw)
        {
            continue;
        }
        out_buffers.push(Buffer {
            sync: [
                rg_sync_to_d3d12_sync(b.sync_before),
                rg_sync_to_d3d12_sync(b.sync_after),
            ],
            access: [
                rg_access_to_d3d12_access(b.access_before),
                rg_access_to_d3d12_access(b.access_after),
            ],
            resource: meta.raw as *mut core::ffi::c_void,
            offset: b.range.offset,
            size: b.range.size,
        });
    }
    for t in &bridge.textures {
        // Never emit unpaired `SYNC_SPLIT` halves or illegal transitions into `UNDEFINED`.
        if t.is_split_begin || t.is_split_end || t.layout_after == rg::ResourceLayout::Undefined {
            continue;
        }
        let Some(meta) = rg_meta.get(t.resource.0 as usize) else {
            continue;
        };
        if meta.is_buf || meta.raw == 0 {
            continue;
        }
        let l0 = resolve_live_d3d12_layout(prev_batches, meta.raw, meta.sub, t.layout_before);
        let matching_next = next_batch.textures.iter().find(|nt| {
            nt.resource as usize == meta.raw && nt.sub == meta.sub
        });
        let l1 = matching_next
            .filter(|nt| d3d12_layout_to_rg_layout(nt.layout[0]) == t.layout_after)
            .map_or_else(|| rg_layout_to_d3d12_layout(t.layout_after), |nt| nt.layout[0]);
        // Skip transitions already covered by `next_batch` (discard, already reconciled
        // in place to `l0`, same layout, or unrelated `layout[0]`), while emitting minimal
        // 1-barrier `BridgeCmdList` transitions whenever `next_batch` still expects stale
        // `l1` (`COMMON` OR non-`COMMON`) while live post-prev-segment layout is `l0 != l1`.
        let covered_by_next = next_batch.textures.iter().any(|nt| {
            nt.resource as usize == meta.raw
                && nt.sub == meta.sub
                && (nt.discards_contents()
                    || nt.flags != 0
                    || l0 == l1
                    || nt.layout[0] == l0
                    || d3d12_layout_to_rg_layout(nt.layout[0]) != t.layout_after)
        });
        if covered_by_next {
            continue;
        }
        let raw_s0 = rg_sync_to_d3d12_sync(t.sync_before);
        let raw_s1 = rg_sync_to_d3d12_sync(t.sync_after);
        let raw_a0 = rg_access_to_d3d12_access(t.access_before);
        let raw_a1 = rg_access_to_d3d12_access(t.access_after);
        let (Some((s0, a0)), Some((s1, a1))) = (
            sanitize_bridge_side(is_compute, raw_s0, raw_a0, l0),
            sanitize_bridge_side(is_compute, raw_s1, raw_a1, l1),
        ) else {
            continue;
        };
        out_textures.push(Texture {
            sync: [s0, s1],
            access: [a0, a1],
            layout: [l0, l1],
            resource: meta.raw as *mut core::ffi::c_void,
            sub: meta.sub,
            flags: u32::from(t.discard),
        });
    }
    !(out_globals.is_empty() && out_buffers.is_empty() && out_textures.is_empty())
}

/// Lowers any uncovered [`rg::BoundaryBridgePlan`] ops between `prev_batches`
/// and `next_batch` into D3D12 Enhanced Barriers and records them on `list7`.
#[allow(clippy::too_many_arguments)]
fn splice_bridge_plan_ops(
    list7: &ID3D12GraphicsCommandList7,
    is_compute: bool,
    prev_batches: &[OwnedBatch],
    next_batch: &OwnedBatch,
    bridge: &rg::BoundaryBridgePlan,
    rg_meta: &[RgResourceMeta],
    out_globals: &mut Vec<Global>,
    out_buffers: &mut Vec<Buffer>,
    out_textures: &mut Vec<Texture>,
) -> bool {
    if !collect_bridge_plan_ops(
        is_compute,
        prev_batches,
        next_batch,
        bridge,
        rg_meta,
        out_globals,
        out_buffers,
        out_textures,
    ) {
        return false;
    }
    super::record(list7, out_globals, out_buffers, out_textures);
    true
}

/// Lowers any uncovered [`rg::BoundaryBridgePlan`] ops between segment `after_seg`
/// and `next_batch` from `sched.boundary_bridges` into D3D12 Enhanced Barriers.
#[allow(clippy::too_many_arguments)]
fn splice_uncovered_bridge_ops(
    list7: &ID3D12GraphicsCommandList7,
    is_compute: bool,
    prev_batches: &[OwnedBatch],
    after_seg: usize,
    next_batch: &OwnedBatch,
    sched: &rg::CompiledSchedule,
    rg_meta: &[RgResourceMeta],
    out_globals: &mut Vec<Global>,
    out_buffers: &mut Vec<Buffer>,
    out_textures: &mut Vec<Texture>,
) -> bool {
    let Some(bridge) = sched
        .boundary_bridges
        .iter()
        .find(|b| b.after_segment == after_seg && b.before_segment == after_seg + 1)
    else {
        return false;
    };
    splice_bridge_plan_ops(
        list7,
        is_compute,
        prev_batches,
        next_batch,
        bridge,
        rg_meta,
        out_globals,
        out_buffers,
        out_textures,
    )
}

/// Converts a single [`rg::AliasingBarrierOp`] into a D3D12 Enhanced texture barrier
/// resetting the acquired target from `LAYOUT_UNDEFINED` with `DISCARD` (`[CLEAN-ROOM]`
/// D3D12 Enhanced Barriers aliasing rule).
#[cfg(test)]
fn lower_aliasing_op_to_d3d12(
    op: rg::AliasingBarrierOp,
    acquired_ptr: *mut core::ffi::c_void,
) -> Texture {
    let _ = op;
    Texture {
        sync: [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
        access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
        layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
        resource: acquired_ptr,
        sub: WHOLE,
        flags: 1,
    }
}

/// Lowers a live [`RenderGraphDag`] into a pure-Rust `larp_rendergraph::FrameGraph`
/// so `cluster::cluster_passes`, `async_compute::plan_async_compute_windows`,
/// `alias::pack_transient_aliases`, and `NullGpuBackend::verify` execute against real
/// production pass graphs (`FN2-GFX.2`), preserving `PodStreamPassSpec.dispatch_count`
/// and `has_global_barrier` when `pod_specs` is supplied.
#[derive(Default)]
struct AliasGroupScratch {
    parent: Vec<usize>,
    rank: Vec<u8>,
    size: Vec<u32>,
    min_id: Vec<u32>,
    /// `(space, start, end, ptr, idx)` for non-degenerate `Some((space, start, end))` entries.
    known: Vec<(u64, u64, u64, usize, usize)>,
    /// `(end, idx)` intervals sharing `best1.ptr` not yet united with an opposing `ptr`.
    pending: Vec<(u64, usize)>,
    none_writes: Vec<usize>,
    none_reads: Vec<usize>,
    some_writes: Vec<usize>,
    degenerate: Vec<usize>,
}

impl AliasGroupScratch {
    fn clear(&mut self) {
        self.parent.clear();
        self.rank.clear();
        self.size.clear();
        self.min_id.clear();
        self.known.clear();
        self.pending.clear();
        self.none_writes.clear();
        self.none_reads.clear();
        self.some_writes.clear();
        self.degenerate.clear();
    }

    fn trim_oversized(&mut self) {
        if self.parent.capacity() > 2048 {
            self.parent.shrink_to(512);
        }
        if self.rank.capacity() > 2048 {
            self.rank.shrink_to(512);
        }
        if self.size.capacity() > 2048 {
            self.size.shrink_to(512);
        }
        if self.min_id.capacity() > 2048 {
            self.min_id.shrink_to(512);
        }
        if self.known.capacity() > 2048 {
            self.known.shrink_to(512);
        }
        if self.pending.capacity() > 512 {
            self.pending.shrink_to(128);
        }
        if self.none_writes.capacity() > 512 {
            self.none_writes.shrink_to(128);
        }
        if self.none_reads.capacity() > 512 {
            self.none_reads.shrink_to(128);
        }
        if self.some_writes.capacity() > 2048 {
            self.some_writes.shrink_to(512);
        }
        if self.degenerate.capacity() > 128 {
            self.degenerate.shrink_to(32);
        }
    }
}

#[inline]
fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

#[inline]
fn dsu_union(parent: &mut [usize], rank: &mut [u8], a: usize, b: usize) {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra == rb {
        return;
    }
    if rank[ra] < rank[rb] {
        parent[ra] = rb;
    } else if rank[ra] > rank[rb] {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra] = rank[ra].saturating_add(1);
    }
}

/// Propagates overlapping `poolheap` spans into shared non-zero `alias_space` IDs
/// via a per-heap sorted interval sweep + union-find (`O(R log R)`), failing closed
/// on `None` write spans and never merging two `TITLE_VA_NS` entries.
fn compute_alias_groups_into(
    res_spans: &[(rg::ResourceId, usize, Span, bool)],
    alias_group: &mut crate::host::FastMap<rg::ResourceId, u64>,
    sc: &mut AliasGroupScratch,
) {
    let m = res_spans.len();
    if m < 2 {
        return;
    }
    sc.clear();
    sc.parent.extend(0..m);
    sc.rank.resize(m, 0);

    for (idx, &(_, ptr, span, is_write)) in res_spans.iter().enumerate() {
        match span {
            Some((space, start, end)) => {
                if is_write {
                    sc.some_writes.push(idx);
                }
                if start < end {
                    sc.known.push((space, start, end, ptr, idx));
                } else {
                    sc.degenerate.push(idx);
                }
            }
            None => {
                if is_write {
                    sc.none_writes.push(idx);
                } else {
                    sc.none_reads.push(idx);
                }
            }
        }
    }

    // 1. Per-space sorted interval sweep (`O(R log R)` amortized).
    if sc.known.len() >= 2 {
        sc.known.sort_unstable_by_key(|&(space, start, end, _, _)| (space, start, end));
        let mut gs = 0usize;
        while gs < sc.known.len() {
            let space = sc.known[gs].0;
            let mut ge = gs + 1;
            while ge < sc.known.len() && sc.known[ge].0 == space {
                ge += 1;
            }
            if ge - gs >= 2 {
                let mut best1: Option<(u64, usize, usize)> = None; // (end, ptr, idx)
                let mut best2: Option<(u64, usize, usize)> = None; // (end, ptr, idx), ptr != best1.ptr
                sc.pending.clear();
                for &(_, start, end, ptr, idx) in &sc.known[gs..ge] {
                    if let Some((e1, p1, i1)) = best1
                        && e1 > start
                    {
                        if p1 != ptr {
                            dsu_union(&mut sc.parent, &mut sc.rank, idx, i1);
                            for &(ep, ip) in &sc.pending {
                                if ep > start {
                                    dsu_union(&mut sc.parent, &mut sc.rank, idx, ip);
                                }
                            }
                            sc.pending.clear();
                            if end > e1 {
                                best2 = best1;
                                best1 = Some((end, ptr, idx));
                            } else if best2.is_none_or(|(e2, _, _)| end > e2) {
                                best2 = Some((end, ptr, idx));
                            }
                        } else if let Some((e2, _p2, i2)) = best2
                            && e2 > start
                        {
                            dsu_union(&mut sc.parent, &mut sc.rank, idx, i2);
                            if end > e1 {
                                best1 = Some((end, ptr, idx));
                            }
                        } else {
                            sc.pending.push((end, idx));
                            if end > e1 {
                                sc.pending.push((e1, i1));
                                best1 = Some((end, ptr, idx));
                            }
                        }
                    } else {
                        sc.pending.clear();
                        best1 = Some((end, ptr, idx));
                        best2 = None;
                    }
                }
            }
            gs = ge;
        }
    }

    // 2. Degenerate `Some((space, start, end))` with `start >= end` (never occurs in real data).
    for &di in &sc.degenerate {
        let (_, ptr_a, span_a, _) = res_spans[di];
        for (j, &(_, ptr_b, span_b, _)) in res_spans.iter().enumerate() {
            if j == di || ptr_a == ptr_b || (ptr_a == TITLE_VA_NS && ptr_b == TITLE_VA_NS) {
                continue;
            }
            if span_b.is_some() && meet(span_a, span_b) {
                dsu_union(&mut sc.parent, &mut sc.rank, di, j);
            }
        }
    }

    // 3. `None` write spans fail closed against every other distinct pointer (`O(R)`).
    if !sc.none_writes.is_empty() {
        let mut nw_a: Option<(usize, usize)> = None;
        let mut nw_b: Option<(usize, usize)> = None;
        let mut nw_va: Option<usize> = None;
        for &wi in &sc.none_writes {
            let ptr = res_spans[wi].1;
            if ptr == TITLE_VA_NS {
                nw_va.get_or_insert(wi);
            } else if let Some((ia, pa)) = nw_a {
                if ptr != pa && nw_b.is_none() {
                    nw_b = Some((wi, ptr));
                    dsu_union(&mut sc.parent, &mut sc.rank, ia, wi);
                }
            } else {
                nw_a = Some((wi, ptr));
            }
        }
        if let Some((ia, _)) = nw_a
            && nw_b.is_some()
        {
            for j in 0..m {
                dsu_union(&mut sc.parent, &mut sc.rank, ia, j);
            }
        } else {
            if let Some((ia, pa)) = nw_a {
                let mut any_other = false;
                for (j, &(_, pj, _, _)) in res_spans.iter().enumerate() {
                    if pj != pa {
                        dsu_union(&mut sc.parent, &mut sc.rank, ia, j);
                        any_other = true;
                    }
                }
                if any_other {
                    for &wi in &sc.none_writes {
                        if res_spans[wi].1 == pa {
                            dsu_union(&mut sc.parent, &mut sc.rank, ia, wi);
                        }
                    }
                }
            }
            if let Some(iv) = nw_va {
                let mut any_non_va = false;
                for (j, &(_, pj, _, _)) in res_spans.iter().enumerate() {
                    if pj != TITLE_VA_NS {
                        dsu_union(&mut sc.parent, &mut sc.rank, iv, j);
                        any_non_va = true;
                    }
                }
                if any_non_va {
                    for &wi in &sc.none_writes {
                        if res_spans[wi].1 == TITLE_VA_NS {
                            dsu_union(&mut sc.parent, &mut sc.rank, iv, wi);
                        }
                    }
                }
            }
        }
    }

    // 4. `None` read spans conflict with `Some` write spans of distinct pointers (`O(R)`).
    if !sc.none_reads.is_empty() && !sc.some_writes.is_empty() {
        let mut nr_a: Option<(usize, usize)> = None;
        let mut nr_b: Option<(usize, usize)> = None;
        let mut nr_va: Option<usize> = None;
        for &ri in &sc.none_reads {
            let ptr = res_spans[ri].1;
            if ptr == TITLE_VA_NS {
                nr_va.get_or_insert(ri);
            } else if let Some((_, pa)) = nr_a {
                if ptr != pa {
                    nr_b.get_or_insert((ri, ptr));
                }
            } else {
                nr_a = Some((ri, ptr));
            }
        }
        let mut sw_a: Option<(usize, usize)> = None;
        let mut sw_b: Option<(usize, usize)> = None;
        let mut sw_va: Option<usize> = None;
        for &wi in &sc.some_writes {
            let ptr = res_spans[wi].1;
            if ptr == TITLE_VA_NS {
                sw_va.get_or_insert(wi);
            } else if let Some((_, pa)) = sw_a {
                if ptr != pa {
                    sw_b.get_or_insert((wi, ptr));
                }
            } else {
                sw_a = Some((wi, ptr));
            }
        }
        for &ri in &sc.none_reads {
            let pr = res_spans[ri].1;
            if let Some((ia, pa)) = sw_a
                && pa != pr
            {
                dsu_union(&mut sc.parent, &mut sc.rank, ri, ia);
            }
            if let Some((ib, pb)) = sw_b
                && pb != pr
            {
                dsu_union(&mut sc.parent, &mut sc.rank, ri, ib);
            }
            if pr != TITLE_VA_NS
                && let Some(iv) = sw_va
            {
                dsu_union(&mut sc.parent, &mut sc.rank, ri, iv);
            }
        }
        for &wi in &sc.some_writes {
            let pw = res_spans[wi].1;
            if let Some((ia, pa)) = nr_a
                && pa != pw
            {
                dsu_union(&mut sc.parent, &mut sc.rank, wi, ia);
            }
            if let Some((ib, pb)) = nr_b
                && pb != pw
            {
                dsu_union(&mut sc.parent, &mut sc.rank, wi, ib);
            }
            if pw != TITLE_VA_NS
                && let Some(iv) = nr_va
            {
                dsu_union(&mut sc.parent, &mut sc.rank, wi, iv);
            }
        }
    }

    // 5. Emit shared `alias_space` IDs only for components of size >= 2.
    sc.size.resize(m, 0);
    sc.min_id.resize(m, u32::MAX);
    for i in 0..m {
        let r = dsu_find(&mut sc.parent, i);
        sc.size[r] = sc.size[r].saturating_add(1);
        let id_u = res_spans[i].0.0;
        if id_u < sc.min_id[r] {
            sc.min_id[r] = id_u;
        }
    }
    for (i, &(id, _, _, _)) in res_spans.iter().enumerate() {
        let r = dsu_find(&mut sc.parent, i);
        if sc.size[r] >= 2 {
            alias_group.insert(id, u64::from(sc.min_id[r]) + 1);
        }
    }
}

#[derive(Default)]
struct IntervalList {
    /// `(start, end, res, prefix_max_end)`.
    items: Vec<(u64, u64, usize, u64)>,
    dirty: bool,
}

impl IntervalList {
    #[inline]
    fn clear(&mut self) {
        self.items.clear();
        self.dirty = false;
    }

    #[inline]
    fn push(&mut self, start: u64, end: u64, res: usize) {
        self.items.push((start, end, res, end));
        self.dirty = true;
    }

    fn finalize(&mut self) {
        if !self.dirty || self.items.len() <= 8 {
            return;
        }
        self.items.sort_unstable_by_key(|x| x.0);
        let mut max_end = 0u64;
        for it in &mut self.items {
            if it.1 > max_end {
                max_end = it.1;
            }
            it.3 = max_end;
        }
        self.dirty = false;
    }

    #[inline]
    fn overlaps(&self, a0: u64, a1: u64, skip_res: Option<usize>) -> bool {
        if !self.dirty && self.items.len() > 8 {
            let mut k = self.items.partition_point(|x| x.0 < a1);
            while k > 0 && self.items[k - 1].3 > a0 {
                k -= 1;
                let (_, end, er, _) = self.items[k];
                if end > a0 && skip_res.is_none_or(|r| r == 0 || er != r) {
                    return true;
                }
            }
            return false;
        }
        for &(start, end, er, _) in &self.items {
            if start < a1 && end > a0 && skip_res.is_none_or(|r| r == 0 || er != r) {
                return true;
            }
        }
        false
    }
}

#[derive(Default)]
struct ResConflictBucket {
    has_buf_write: bool,
    has_nonzero_buf_write: bool,
    write_all_buf: bool,
    has_buf_read: bool,
    has_nonzero_buf_read: bool,
    read_all_buf: bool,
    write_bufs: IntervalList,
    read_bufs: IntervalList,
    write_texs: Vec<[u32; 6]>,
    read_texs: Vec<[u32; 6]>,
}

impl ResConflictBucket {
    fn insert(&mut self, range: ResourceRange, is_write: bool) {
        match range {
            ResourceRange::BufferBytes { offset, size } => {
                if is_write {
                    self.has_buf_write = true;
                    if size == 0 {
                        return;
                    }
                    self.has_nonzero_buf_write = true;
                    if size == u64::MAX {
                        self.write_all_buf = true;
                    } else {
                        self.write_bufs.push(offset, offset.saturating_add(size), 0);
                    }
                } else {
                    self.has_buf_read = true;
                    if size == 0 {
                        return;
                    }
                    self.has_nonzero_buf_read = true;
                    if size == u64::MAX {
                        self.read_all_buf = true;
                    } else {
                        self.read_bufs.push(offset, offset.saturating_add(size), 0);
                    }
                }
            }
            ResourceRange::TextureSub(sub) => {
                let list = if is_write {
                    &mut self.write_texs
                } else {
                    &mut self.read_texs
                };
                if !list.contains(&sub) {
                    list.push(sub);
                }
            }
        }
    }

    fn finalize(&mut self) {
        self.write_bufs.finalize();
        self.read_bufs.finalize();
    }

    #[inline]
    fn overlaps(&self, range: ResourceRange, check_writes: bool) -> bool {
        let (has_buf, has_nonzero, all_buf, bufs, texs) = if check_writes {
            (
                self.has_buf_write,
                self.has_nonzero_buf_write,
                self.write_all_buf,
                &self.write_bufs,
                &self.write_texs,
            )
        } else {
            (
                self.has_buf_read,
                self.has_nonzero_buf_read,
                self.read_all_buf,
                &self.read_bufs,
                &self.read_texs,
            )
        };
        match range {
            ResourceRange::BufferBytes { offset, size } => {
                if !texs.is_empty() {
                    return true;
                }
                if size == 0 {
                    return false;
                }
                if size == u64::MAX {
                    return has_nonzero;
                }
                if all_buf {
                    return true;
                }
                bufs.overlaps(offset, offset.saturating_add(size), None)
            }
            ResourceRange::TextureSub(sub) => {
                has_buf || texs.iter().any(|&other| sub_ranges_overlap(other, sub))
            }
        }
    }
}

#[derive(Default)]
struct SpaceConflictBucket {
    writes: IntervalList,
    reads: IntervalList,
    single_write_res: usize,
    multi_write_res: bool,
    single_read_res: usize,
    multi_read_res: bool,
}

impl SpaceConflictBucket {
    #[inline]
    fn insert(&mut self, start: u64, end: u64, res: usize, is_write: bool) {
        if is_write {
            self.writes.push(start, end, res);
            if res == 0 {
                self.multi_write_res = true;
            } else if self.single_write_res == 0 {
                self.single_write_res = res;
            } else if self.single_write_res != res {
                self.multi_write_res = true;
            }
        } else {
            self.reads.push(start, end, res);
            if res == 0 {
                self.multi_read_res = true;
            } else if self.single_read_res == 0 {
                self.single_read_res = res;
            } else if self.single_read_res != res {
                self.multi_read_res = true;
            }
        }
    }

    fn finalize(&mut self) {
        self.writes.finalize();
        self.reads.finalize();
    }

    #[inline]
    fn overlaps(&self, start: u64, end: u64, res: usize, check_writes: bool) -> bool {
        if check_writes {
            if !self.multi_write_res && res != 0 && self.single_write_res == res {
                return false;
            }
            self.writes.overlaps(start, end, Some(res))
        } else {
            if !self.multi_read_res && res != 0 && self.single_read_res == res {
                return false;
            }
            self.reads.overlaps(start, end, Some(res))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncConflictKind {
    TitleVa,
    Unspanned,
    Real,
}

/// Resource- and span-indexed equivalent of pairwise `async_access_conflicts` checks
/// replacing `O(P^2 * A^2)` scans in async classification, cross-hazard trimming,
/// and pass clustering.
#[derive(Default)]
struct ConflictIndex {
    has_unconditional_conflict: bool,
    any: bool,
    any_writes: bool,
    non_va_any: bool,
    non_va_writes: bool,
    unspanned_non_va_writes: bool,
    unspanned_non_va_reads: bool,
    va_unspanned_writes: bool,
    va_unspanned_reads: bool,
    va_unbounded_writes: bool,
    va_unbounded_reads: bool,
    va_bounded_writes: IntervalList,
    va_bounded_reads: IntervalList,
    by_res: crate::host::FastMap<usize, ResConflictBucket>,
    by_space: crate::host::FastMap<u64, SpaceConflictBucket>,
    dirty: bool,
}

impl ConflictIndex {
    fn clear(&mut self) {
        self.has_unconditional_conflict = false;
        self.any = false;
        self.any_writes = false;
        self.non_va_any = false;
        self.non_va_writes = false;
        self.unspanned_non_va_writes = false;
        self.unspanned_non_va_reads = false;
        self.va_unspanned_writes = false;
        self.va_unspanned_reads = false;
        self.va_unbounded_writes = false;
        self.va_unbounded_reads = false;
        self.va_bounded_writes.clear();
        self.va_bounded_reads.clear();
        self.by_res.clear();
        self.by_space.clear();
        self.dirty = false;
    }

    fn insert_access(&mut self, acc: PassAccess) {
        let is_write = acc.kind != PassAccessKind::Read;
        let dep = acc.dep;
        self.any = true;
        if is_write {
            self.any_writes = true;
        }
        if dep.resource == TITLE_VA_NS {
            if dep.span.is_none() {
                if is_write {
                    self.va_unspanned_writes = true;
                } else {
                    self.va_unspanned_reads = true;
                }
            }
            if is_bounded_title_va_dep(dep)
                && let ResourceRange::BufferBytes { offset, size } = dep.range
            {
                if is_write {
                    self.va_bounded_writes.push(offset, offset + size, TITLE_VA_NS);
                } else {
                    self.va_bounded_reads.push(offset, offset + size, TITLE_VA_NS);
                }
            } else if is_write {
                self.va_unbounded_writes = true;
            } else {
                self.va_unbounded_reads = true;
            }
            if let Some((space, s0, s1)) = dep.span {
                self.by_space
                    .entry(space)
                    .or_default()
                    .insert(s0, s1, TITLE_VA_NS, is_write);
            }
            self.dirty = true;
            return;
        }
        self.non_va_any = true;
        if is_write {
            self.non_va_writes = true;
        }
        if let Some((space, s0, s1)) = dep.span {
            if dep.resource != 0 {
                self.by_res.entry(dep.resource).or_default().insert(dep.range, is_write);
            }
            self.by_space
                .entry(space)
                .or_default()
                .insert(s0, s1, dep.resource, is_write);
        } else if is_write {
            self.unspanned_non_va_writes = true;
        } else {
            self.unspanned_non_va_reads = true;
        }
        self.dirty = true;
    }

    fn insert_accesses(&mut self, accs: &[PassAccess]) {
        for &acc in accs {
            self.insert_access(acc);
        }
    }

    fn insert_pass_for_cluster(&mut self, dag: &RenderGraphDag, pass_idx: usize) {
        let node = dag.passes[pass_idx];
        let accs = dag.pass_accesses(pass_idx);
        if node.has_discard || accs.is_empty() {
            self.has_unconditional_conflict = true;
            return;
        }
        self.insert_accesses(accs);
    }

    fn finalize(&mut self) {
        if !self.dirty {
            return;
        }
        self.va_bounded_writes.finalize();
        self.va_bounded_reads.finalize();
        for bucket in self.by_res.values_mut() {
            bucket.finalize();
        }
        for bucket in self.by_space.values_mut() {
            bucket.finalize();
        }
        self.dirty = false;
    }

    fn conflict_kind_for_access(&self, acc: PassAccess) -> Option<AsyncConflictKind> {
        let is_write = acc.kind != PassAccessKind::Read;
        let dep = acc.dep;
        if self.unspanned_non_va_writes || (is_write && self.unspanned_non_va_reads) {
            return Some(AsyncConflictKind::Unspanned);
        }
        if dep.resource == TITLE_VA_NS {
            if dep.span.is_none()
                && if is_write { self.non_va_any } else { self.non_va_writes }
            {
                return Some(AsyncConflictKind::Unspanned);
            }
            if self.va_unbounded_writes || (is_write && self.va_unbounded_reads) {
                return Some(AsyncConflictKind::TitleVa);
            }
            if is_bounded_title_va_dep(dep)
                && let ResourceRange::BufferBytes { offset, size } = dep.range
            {
                let end = offset + size;
                if self.va_bounded_writes.overlaps(offset, end, None)
                    || (is_write && self.va_bounded_reads.overlaps(offset, end, None))
                {
                    return Some(AsyncConflictKind::TitleVa);
                }
            } else if !self.va_bounded_writes.items.is_empty()
                || (is_write && !self.va_bounded_reads.items.is_empty())
            {
                return Some(AsyncConflictKind::TitleVa);
            }
            if let Some((space, s0, s1)) = dep.span
                && let Some(bucket) = self.by_space.get(&space)
                && (bucket.overlaps(s0, s1, TITLE_VA_NS, true)
                    || (is_write && bucket.overlaps(s0, s1, TITLE_VA_NS, false)))
            {
                return Some(AsyncConflictKind::Real);
            }
            return None;
        }
        if dep.span.is_none() {
            return if (is_write && self.any) || (!is_write && self.any_writes) {
                Some(AsyncConflictKind::Unspanned)
            } else {
                None
            };
        }
        if self.va_unspanned_writes || (is_write && self.va_unspanned_reads) {
            return Some(AsyncConflictKind::Unspanned);
        }
        if let Some((space, s0, s1)) = dep.span {
            if dep.resource != 0
                && let Some(bucket) = self.by_res.get(&dep.resource)
                && (bucket.overlaps(dep.range, true)
                    || (is_write && bucket.overlaps(dep.range, false)))
            {
                return Some(AsyncConflictKind::Real);
            }
            if let Some(bucket) = self.by_space.get(&space)
                && (bucket.overlaps(s0, s1, dep.resource, true)
                    || (is_write && bucket.overlaps(s0, s1, dep.resource, false)))
            {
                return Some(AsyncConflictKind::Real);
            }
        }
        None
    }

    fn first_conflict_kind(&mut self, accs: &[PassAccess]) -> Option<AsyncConflictKind> {
        if !self.any {
            return None;
        }
        if self.dirty {
            self.finalize();
        }
        for &acc in accs {
            if let Some(kind) = self.conflict_kind_for_access(acc) {
                return Some(kind);
            }
        }
        None
    }

    #[inline]
    fn conflicts_with_accesses(&mut self, accs: &[PassAccess]) -> bool {
        self.first_conflict_kind(accs).is_some()
    }

    #[inline]
    fn conflicts_with_pass_for_cluster(&mut self, dag: &RenderGraphDag, pass_idx: usize) -> bool {
        if self.has_unconditional_conflict {
            return true;
        }
        let node = dag.passes[pass_idx];
        let accs = dag.pass_accesses(pass_idx);
        if node.has_discard || accs.is_empty() {
            return true;
        }
        self.conflicts_with_accesses(accs)
    }
}

#[derive(Default)]
struct DagLowerScratch {
    fg: rg::FrameGraph,
    spare_passes: Vec<rg::PassNode>,
    res_ids: crate::host::FastMap<(usize, bool), rg::ResourceId>,
    res_spans: Vec<(rg::ResourceId, usize, Span, bool)>,
    first_is_write: crate::host::FastMap<rg::ResourceId, bool>,
    alias_group: crate::host::FastMap<rg::ResourceId, u64>,
    alias_scratch: AliasGroupScratch,
    compile_scratch: rg::CompileScratch,
}

#[cfg(test)]
fn lower_dag_to_frame_graph_with_specs(
    dag: &RenderGraphDag,
    pod_specs: Option<&[PodStreamPassSpec]>,
) -> rg::FrameGraph {
    let mut scratch = DagLowerScratch::default();
    lower_dag_to_frame_graph_into(dag, pod_specs, false, &mut scratch);
    scratch.fg
}

fn lower_dag_to_frame_graph_into(
    dag: &RenderGraphDag,
    #[cfg(test)] pod_specs: Option<&[PodStreamPassSpec]>,
    pure_compute_submit: bool,
    scratch: &mut DagLowerScratch,
) {
    scratch.fg.reset_for_reuse(&mut scratch.spare_passes);
    scratch.res_ids.clear();
    if scratch.res_ids.capacity() > 2048 {
        scratch.res_ids = crate::host::FastMap::default();
    }
    scratch.res_spans.clear();
    if scratch.res_spans.capacity() > 2048 {
        scratch.res_spans.shrink_to(512);
    }
    scratch.first_is_write.clear();
    if scratch.first_is_write.capacity() > 2048 {
        scratch.first_is_write = crate::host::FastMap::default();
    }
    scratch.alias_group.clear();
    if scratch.alias_group.capacity() > 2048 {
        scratch.alias_group = crate::host::FastMap::default();
    }
    scratch.alias_scratch.trim_oversized();
    let fg = &mut scratch.fg;
    let spare_passes = &mut scratch.spare_passes;
    let res_ids = &mut scratch.res_ids;
    let res_spans = &mut scratch.res_spans;
    let first_is_write = &mut scratch.first_is_write;
    let alias_group = &mut scratch.alias_group;
    let alias_scratch = &mut scratch.alias_scratch;

    for (pass_idx, node) in dag.passes.iter().enumerate() {
        let accs = dag.pass_accesses(pass_idx);
        let rg_kind = match node.kind {
            PassKind::ComputePass | PassKind::RtBuildPass => rg::PassKind::Compute,
            PassKind::CopyPass => rg::PassKind::Copy,
            PassKind::RenderPass | PassKind::RayTracePass | PassKind::BarrierPass => {
                rg::PassKind::Graphics
            }
        };
        let has_unknown_span = !pure_compute_submit
            && accs.iter().any(|&a| {
                a.kind != PassAccessKind::Read
                    && a.dep.span.is_none()
                    && !is_bounded_title_va_dep(a.dep)
            });
        #[cfg(test)]
        let spec_opt = pod_specs.and_then(|s| s.get(pass_idx));
        let pass_name = match node.kind {
            PassKind::RtBuildPass => "RT_BLAS_Build",
            PassKind::ComputePass if pure_compute_submit || node.list_kind == 2 => {
                "BesideAsync_Compute"
            }
            _ => "",
        };
        let mut rg_pass = if let Some(mut recycled) = spare_passes.pop() {
            recycled.reinit_for_reuse(pass_name, rg_kind);
            recycled
        } else {
            rg::PassNode::new(rg::PassId(pass_idx as u32), pass_name, rg_kind)
        };
        rg_pass.has_global_barrier =
            node.kind == PassKind::BarrierPass || (!pure_compute_submit && accs.is_empty());
        #[cfg(test)]
        if spec_opt.is_some_and(|sp| sp.has_global_barrier) {
            rg_pass.has_global_barrier = true;
        }
        rg_pass.allow_async = rg_kind == rg::PassKind::Compute
            && !node.has_discard
            && !has_unknown_span
            && !rg_pass.has_global_barrier;
        #[cfg(test)]
        {
            rg_pass.dispatch_count = match spec_opt {
                Some(sp) if rg_kind == rg::PassKind::Compute => sp.dispatch_count.max(1),
                _ => u32::from(rg_kind == rg::PassKind::Compute),
            };
        }
        #[cfg(not(test))]
        {
            rg_pass.dispatch_count = u32::from(rg_kind == rg::PassKind::Compute);
        }
        rg_pass.estimated_gpu_us = match node.kind {
            PassKind::RtBuildPass => 350,
            PassKind::ComputePass if pure_compute_submit || node.list_kind == 2 => 250,
            _ => 100,
        };

        for acc in accs {
            let is_buf = matches!(acc.dep.range, ResourceRange::BufferBytes { .. });
            let key = (acc.dep.resource, is_buf);
            let res_id = if let Some(&id) = res_ids.get(&key) {
                id
            } else {
                let (byte_size, is_pooled_exact) = match acc.dep.span {
                    Some((space, start, end))
                        if (space & super::discard_zero::COMMITTED_SPACE_BIT) == 0
                            && start < end
                            && end != u64::MAX =>
                    {
                        ((end - start).max(64 << 10), true)
                    }
                    _ => match acc.dep.range {
                        ResourceRange::BufferBytes { size, .. } if size > 0 && size != u64::MAX => {
                            (size.max(64 << 10), false)
                        }
                        _ => (64 << 10, false),
                    },
                };
                let rk = if is_buf {
                    rg::ResourceKind::Buffer
                } else if rg_kind == rg::PassKind::Graphics && acc.kind != PassAccessKind::Read {
                    rg::ResourceKind::TextureRtDs
                } else {
                    rg::ResourceKind::TextureNonRtDs
                };
                let id = if is_pooled_exact {
                    fg.add_transient_resource("", rk, 28, byte_size, 64 << 10)
                } else {
                    fg.add_persistent_resource("", rk, 28, byte_size, rg::ResourceLayout::Common)
                };
                res_ids.insert(key, id);
                res_spans.push((id, acc.dep.resource, acc.dep.span, false));
                id
            };

            let is_write = !matches!(acc.kind, PassAccessKind::Read);
            if is_write
                && let Some(slot) = res_spans.get_mut(res_id.0 as usize)
                && slot.0 == res_id
            {
                slot.3 = true;
            }
            first_is_write.entry(res_id).or_insert(is_write);

            let sync_rg = match rg_kind {
                rg::PassKind::Compute => d3d12_sync_to_rg_sync(SYNC_COMPUTE_SHADING),
                rg::PassKind::Copy => d3d12_sync_to_rg_sync(SYNC_COPY),
                rg::PassKind::Graphics => d3d12_sync_to_rg_sync(
                    if is_write { SYNC_RENDER_TARGET } else { SYNC_PIXEL_SHADING },
                ),
            };
            let mut usage = if is_buf {
                let (offset, size) = match acc.dep.range {
                    ResourceRange::BufferBytes { offset, size } => (offset, size),
                    ResourceRange::TextureSub(_) => (0, u64::MAX),
                };
                let access_rg = if is_write {
                    rg::access::UNORDERED_ACCESS
                } else {
                    rg::access::SHADER_RESOURCE
                };
                rg::ResourceUsage::buffer(res_id, sync_rg, access_rg).with_byte_range(offset, size)
            } else {
                let (access_rg, layout_rg) = match (is_write, rg_kind) {
                    (false, _) => (rg::access::SHADER_RESOURCE, rg::ResourceLayout::ShaderResource),
                    (true, rg::PassKind::Copy) => (rg::access::COPY_DEST, rg::ResourceLayout::CopyDest),
                    (true, rg::PassKind::Compute) => {
                        (rg::access::UNORDERED_ACCESS, rg::ResourceLayout::UnorderedAccess)
                    }
                    (true, rg::PassKind::Graphics) => {
                        (rg::access::RENDER_TARGET, rg::ResourceLayout::RenderTarget)
                    }
                };
                let sub = match acc.dep.range {
                    ResourceRange::TextureSub(s) if s[1] > 0 => rg::SubresourceRange {
                        first_mip: s[0].min(u16::MAX as u32) as u16,
                        mip_count: s[1].min(u16::MAX as u32) as u16,
                        first_slice: s[2].min(u16::MAX as u32) as u16,
                        slice_count: s[3].min(u16::MAX as u32) as u16,
                    },
                    _ => rg::SubresourceRange::ALL,
                };
                rg::ResourceUsage::texture(res_id, sync_rg, access_rg, layout_rg)
                    .with_subresources(sub)
            };
            if acc.kind == PassAccessKind::DiscardWrite {
                usage = usage.with_discard();
            }
            if is_write {
                rg_pass.writes.push(usage);
            } else {
                rg_pass.reads.push(usage);
            }
        }
        fg.add_pass(rg_pass);
    }

    // Mid-frame snapshots may read a pooled resource before writing it: keep those
    // persistent so `NullGpuBackend` and `alias::pack_transient_aliases` stay sound.
    for (&res_id, &mut written_first) in first_is_write {
        if !written_first
            && let Some(desc) = fg.resources.get_mut(&res_id)
            && desc.is_transient
        {
            desc.is_transient = false;
            desc.can_alias = false;
            desc.exclusion = rg::ExclusionReason::Persistent;
            desc.initially_initialized = true;
            desc.initial_layout = rg::ResourceLayout::ShaderResource;
        }
    }

    // Propagate overlapping `poolheap` spans into shared non-zero `alias_space` IDs
    // so `larp_rendergraph::cluster` / `async_compute` never miss physical aliasing.
    compute_alias_groups_into(res_spans, alias_group, alias_scratch);
    if !alias_group.is_empty() {
        for p in &mut fg.passes {
            for u in p.reads.iter_mut().chain(p.writes.iter_mut()) {
                if let Some(&g) = alias_group.get(&u.resource) {
                    u.alias_space = g;
                }
            }
        }
    }
}

#[cfg(test)]
#[inline]
fn lower_dag_to_frame_graph(dag: &RenderGraphDag) -> rg::FrameGraph {
    lower_dag_to_frame_graph_with_specs(dag, None)
}

fn count_engine_switches(seq: impl Iterator<Item = ClusterEngine>) -> usize {
    rg::cluster::count_subchsw(seq.filter_map(|eng| match eng {
        ClusterEngine::Graphics => Some(rg::PassKind::Graphics),
        ClusterEngine::Compute => Some(rg::PassKind::Compute),
        ClusterEngine::Copy => Some(rg::PassKind::Copy),
        ClusterEngine::Barrier => None,
    }))
}

/// Clusters compatible graphics and compute passes together whenever reordering does
/// not cross a RAW/WAW/WAR, alias, discard, or unknown-span dependency edge, cutting
/// GPU subchannel switches (`subchsw`) (`V7-E2`).
pub(crate) fn cluster_passes(dag: &RenderGraphDag) -> PassClusterPlan {
    #[inline]
    fn engine_slot(eng: ClusterEngine) -> Option<usize> {
        match eng {
            ClusterEngine::Graphics => Some(0),
            ClusterEngine::Compute => Some(1),
            ClusterEngine::Copy => Some(2),
            ClusterEngine::Barrier => None,
        }
    }
    let n = dag.passes.len();
    let subchsw_before = count_engine_switches(dag.passes.iter().map(|p| pass_engine(p.kind)));
    let mut order: Vec<usize> = (0..n).collect();
    // Bounded local clustering: pull pass `j` forward to join the end of an earlier
    // matching-engine cluster if `j` is strictly dependency-free with every pass it skips.
    // `since_last[slot]` indexes all passes strictly after `last_pos[slot]`, keeping
    // clustering near-linear instead of `O(P^2 * A^2)`.
    let mut since_last: [ConflictIndex; 3] = [
        ConflictIndex::default(),
        ConflictIndex::default(),
        ConflictIndex::default(),
    ];
    let mut last_pos: [Option<usize>; 3] = [None; 3];
    for j in 0..n {
        let cur = order[j];
        let eng_j = pass_engine(dag.passes[cur].kind);
        let Some(slot) = engine_slot(eng_j) else {
            for idx in &mut since_last {
                idx.insert_pass_for_cluster(dag, cur);
            }
            continue;
        };
        if let Some(p) = last_pos[slot]
            && p + 1 < j
            && !since_last[slot].conflicts_with_pass_for_cluster(dag, cur)
        {
            let moved = order.remove(j);
            order.insert(p + 1, moved);
            last_pos[slot] = Some(p + 1);
            for other in 0..3 {
                if other == slot {
                    continue;
                }
                if let Some(lp) = last_pos[other] {
                    if lp > p {
                        last_pos[other] = Some(lp + 1);
                    } else {
                        since_last[other].insert_pass_for_cluster(dag, cur);
                    }
                }
            }
        } else {
            since_last[slot].clear();
            last_pos[slot] = Some(j);
            for other in 0..3 {
                if other != slot && last_pos[other].is_some() {
                    since_last[other].insert_pass_for_cluster(dag, cur);
                }
            }
        }
    }
    let mut clusters: Vec<PassCluster> = Vec::new();
    for idx in order {
        let engine = pass_engine(dag.passes[idx].kind);
        if let Some(last) = clusters.last_mut()
            && last.engine == engine
        {
            last.pass_indices.push(idx);
        } else {
            clusters.push(PassCluster { engine, pass_indices: vec![idx] });
        }
    }
    let subchsw_after = count_engine_switches(clusters.iter().map(|c| c.engine));
    let subchsw_saved = subchsw_before.saturating_sub(subchsw_after);
    if subchsw_saved > 0 {
        count(C_RG_SUBCHSW_SAVED, subchsw_saved as u64);
    }
    PassClusterPlan { clusters, subchsw_before, subchsw_after, subchsw_saved }
}

#[cfg(test)]
fn evaluate_async_compute_window_with_specs(
    dag: &RenderGraphDag,
    pod_specs: Option<&[PodStreamPassSpec]>,
    min_independent_passes: usize,
) -> Option<(
    AsyncOverlapPlan,
    PassClusterPlan,
    usize,
    u64,
    Option<rg::CompiledSchedule>,
)> {
    let (plan, clustered, rg_verified, alias_saved, sched, _rg_ok) =
        evaluate_async_compute_window_with_opts(
            dag,
            pod_specs,
            min_independent_passes,
            false,
            false,
            None,
            true,
        )?;
    Some((plan, clustered, rg_verified, alias_saved, sched))
}

fn evaluate_async_compute_window_with_opts(
    dag: &RenderGraphDag,
    #[cfg(test)] pod_specs: Option<&[PodStreamPassSpec]>,
    min_independent_passes: usize,
    allow_cross_submit_overlap: bool,
    pure_compute_submit: bool,
    single_heavy_ok: Option<&dyn Fn(usize) -> bool>,
    need_full_schedule: bool,
) -> Option<(
    AsyncOverlapPlan,
    PassClusterPlan,
    usize,
    u64,
    Option<rg::CompiledSchedule>,
    bool,
)> {
    if !on() || !rg_async_overlap_on() || dag.passes.is_empty() {
        return None;
    }
    let mut plan = classify_async_compute_batches_with_opts(
        dag,
        min_independent_passes,
        pure_compute_submit,
        single_heavy_ok,
    );
    let clustered = cluster_passes(dag);
    plan.subchsw_saved = clustered.subchsw_saved;
    let mut rg_verified_windows = 0usize;
    let mut rg_alias_vram_saved_bytes = 0u64;
    let mut compiled_schedule: Option<rg::CompiledSchedule> = None;
    let mut rg_verified_ok = false;
    let min_passes = if allow_cross_submit_overlap { 1 } else { 2 };
    let has_compute_pass = dag
        .passes
        .iter()
        .any(|p| matches!(p.kind, PassKind::ComputePass | PassKind::RtBuildPass));
    #[cfg(test)]
    let has_pod_specs = pod_specs.is_some();
    #[cfg(not(test))]
    let has_pod_specs = false;
    if dag.passes.len() >= min_passes
        && (has_pod_specs || has_compute_pass)
        && (need_full_schedule || !plan.windows.is_empty())
    {
        let make_rg_cfg = |enable_clustering: bool| rg::ScheduleConfig {
            enable_sync_split: render_graph_split_on(),
            enable_clustering,
            enable_async_compute: rg_async_overlap_on(),
            enable_aliasing: true,
            dlss_rr_active: false,
            unified_tier2_heap: true,
            async_cost_model: rg::AsyncCostModel {
                min_dispatches: min_independent_passes.max(1) as u32,
                min_window_gpu_us: 0,
                fence_overhead_us: 0,
                allow_cross_submit_overlap,
            },
        };
        let run_compile = |scratch: &mut DagLowerScratch| {
            lower_dag_to_frame_graph_into(
                dag,
                #[cfg(test)]
                pod_specs,
                pure_compute_submit,
                scratch,
            );
            let mut verified = 0usize;
            let mut vram_saved = 0u64;
            let mut sched_out = None;
            let mut verified_ok = false;
            if need_full_schedule {
                if let Ok(sched) = scratch
                    .fg
                    .compile_with_scratch(&make_rg_cfg(true), &mut scratch.compile_scratch)
                {
                    verified = sched.metrics.async_windows;
                    vram_saved = sched.metrics.alias_vram_saved_bytes;
                    sched_out = Some(sched);
                    verified_ok = true;
                }
                if verified == 0
                    && !plan.windows.is_empty()
                    && let Ok(sched) = scratch
                        .fg
                        .compile_with_scratch(&make_rg_cfg(false), &mut scratch.compile_scratch)
                {
                    verified = sched.metrics.async_windows;
                    vram_saved = vram_saved.max(sched.metrics.alias_vram_saved_bytes);
                    sched_out = Some(sched);
                    verified_ok = true;
                }
            } else {
                if let Ok(w) = scratch.fg.verify_async_windows_with_scratch(
                    &make_rg_cfg(true),
                    &mut scratch.compile_scratch,
                ) {
                    verified = w;
                    verified_ok = true;
                }
                if verified == 0
                    && !plan.windows.is_empty()
                    && let Ok(w) = scratch.fg.verify_async_windows_with_scratch(
                        &make_rg_cfg(false),
                        &mut scratch.compile_scratch,
                    )
                {
                    verified = w;
                    verified_ok = true;
                }
            }
            scratch.fg.reset_for_reuse(&mut scratch.spare_passes);
            (verified, vram_saved, sched_out, verified_ok)
        };
        thread_local! {
            static DAG_LOWER_SCRATCH: std::cell::RefCell<DagLowerScratch> = Default::default();
        }
        let (v, s, sched_opt, v_ok) = DAG_LOWER_SCRATCH.with(|cell| {
            if let Ok(mut scratch) = cell.try_borrow_mut() {
                run_compile(&mut scratch)
            } else {
                let mut scratch = DagLowerScratch::default();
                run_compile(&mut scratch)
            }
        });
        rg_verified_windows = v;
        rg_alias_vram_saved_bytes = s;
        compiled_schedule = sched_opt;
        rg_verified_ok = v_ok;
        if rg_verified_windows > 0 {
            count(C_RG_RG_VERIFIED_WINDOWS, rg_verified_windows as u64);
        }
        if rg_alias_vram_saved_bytes > 0 {
            count(C_RG_ALIAS_VRAM_SAVED_BYTES, rg_alias_vram_saved_bytes);
        }
    }
    Some((
        plan,
        clustered,
        rg_verified_windows,
        rg_alias_vram_saved_bytes,
        compiled_schedule,
        rg_verified_ok,
    ))
}

/// True iff compute access `c_acc` can safely run asynchronously alongside `g_acc`:
/// - Pure Read-Read (`RAR`) pairs never produce RAW/WAR/WAW hazards (including
///   `TITLE_VA_NS` guest VA reads or unspanned `heapfeed` read-only buffers paired
///   with real committed/pooled textures or buffers).
/// - Two bounded `TITLE_VA_NS` guest VA buffer accesses conflict iff their byte
///   ranges overlap; unbounded `TITLE_VA_NS` or `TITLE_VA_NS` vs any non-`TITLE_VA_NS`
///   resource where either side writes/discards fails closed (`true`).
/// - Any other unknown backing span (`None`) where either side writes/discards fails closed.
/// - Overlapping `(resource, subresource/byte_range, poolheap_span)` where either
///   side writes or discards (RAW / WAW / WAR) conflicts.
#[cfg(test)]
#[inline]
fn async_access_conflicts(c_acc: PassAccess, g_acc: PassAccess) -> bool {
    if c_acc.kind == PassAccessKind::Read && g_acc.kind == PassAccessKind::Read {
        return false;
    }
    if c_acc.dep.resource == TITLE_VA_NS && g_acc.dep.resource == TITLE_VA_NS {
        if !is_bounded_title_va_dep(c_acc.dep) || !is_bounded_title_va_dep(g_acc.dep) {
            return true;
        }
        return c_acc.dep.range.overlaps(g_acc.dep.range);
    }
    if c_acc.dep.span.is_none() || g_acc.dep.span.is_none() {
        return true;
    }
    c_acc.dep.conflicts_with(g_acc.dep)
}

/// Classifies compute/RT-build passes in `dag` against all graphics/copy/raytrace
/// passes in the frame window (`V7-E2`, gated by `LARP_RG_ASYNC_OVERLAP` and
/// `LARP_ASYNC_COMPUTE`, default ON; `=0` disables).
///
/// Groups contiguous independent compute/RT-build batches into single-fence
/// [`AsyncWindow`]s containing at least `min_independent_passes` passes so fence
/// ping-pong never turns overlap net-negative.
#[cfg(test)]
pub(crate) fn classify_async_compute_batches(
    dag: &RenderGraphDag,
    min_independent_passes: usize,
) -> AsyncOverlapPlan {
    classify_async_compute_batches_with_opts(dag, min_independent_passes, false, None)
}

fn classify_async_compute_batches_with_mode(
    dag: &RenderGraphDag,
    min_independent_passes: usize,
    pure_compute_submit: bool,
) -> AsyncOverlapPlan {
    classify_async_compute_batches_with_opts(
        dag,
        min_independent_passes,
        pure_compute_submit,
        None,
    )
}

fn classify_async_compute_batches_with_opts(
    dag: &RenderGraphDag,
    min_independent_passes: usize,
    pure_compute_submit: bool,
    single_heavy_ok: Option<&dyn Fn(usize) -> bool>,
) -> AsyncOverlapPlan {
    let _zone = larp_tracy::zone_fine!("barrier_graph: classify_async_compute");
    let n = dag.passes.len();
    let min_run = min_independent_passes.max(1);
    let mut verdicts = vec![AsyncPassVerdict::Direct; n];
    let mut raw_eligible = vec![false; n];

    // Partition passes into split/fence windows separated by `PassKind::BarrierPass`
    // so a compute pass is checked against non-compute passes in its own window
    // rather than every Direct pass in the entire submission (`BNT-039`).
    // Same-window RAW/WAR/WAW/alias hazards, unknown spans, `has_discard`, and
    // bindless-only (`accs.is_empty()`) mixed-submit compute passes still fail closed.
    let mut win_has_compute: Vec<bool> = Vec::new();
    let mut pass_window = vec![0usize; n];
    let mut cur_win = 0usize;
    for (i, node) in dag.passes.iter().enumerate() {
        pass_window[i] = cur_win;
        if node.kind == PassKind::BarrierPass {
            cur_win += 1;
            continue;
        }
        if matches!(node.kind, PassKind::ComputePass | PassKind::RtBuildPass) {
            if win_has_compute.len() <= cur_win {
                win_has_compute.resize(cur_win + 1, false);
            }
            win_has_compute[cur_win] = true;
        }
    }
    let mut direct_idx_by_window: Vec<ConflictIndex> =
        (0..win_has_compute.len()).map(|_| ConflictIndex::default()).collect();
    for (i, node) in dag.passes.iter().enumerate() {
        if node.kind == PassKind::BarrierPass
            || matches!(node.kind, PassKind::ComputePass | PassKind::RtBuildPass)
        {
            continue;
        }
        let w = pass_window[i];
        if win_has_compute.get(w).copied().unwrap_or(false) {
            direct_idx_by_window[w].insert_accesses(dag.pass_accesses(i));
        }
    }

    for (i, node) in dag.passes.iter().enumerate() {
        if !matches!(node.kind, PassKind::ComputePass | PassKind::RtBuildPass) {
            continue;
        }
        let accs = dag.pass_accesses(i);
        if node.has_discard {
            count(C_RG_ASYNC_CFB_DISCARD, 1);
            verdicts[i] = AsyncPassVerdict::BlockedConflict;
            continue;
        }
        if !pure_compute_submit && accs.is_empty() {
            count(C_RG_ASYNC_CFB_EMPTY, 1);
            verdicts[i] = AsyncPassVerdict::BlockedConflict;
            continue;
        }
        // For pure-compute submissions with zero sibling Direct passes inside `dag`,
        // cross-queue ordering against `GRAPHICS` is already enforced by `Host::order`.
        // For mixed submissions, fail closed on any unknown backing span, unbounded
        // TITLE_VA_NS range, or conflict with any Direct-queue pass in the same
        // `BarrierPass`-delimited split window.
        let has_unknown_span = !pure_compute_submit
            && accs.iter().any(|&ca| {
                ca.kind != PassAccessKind::Read
                    && ca.dep.span.is_none()
                    && !is_bounded_title_va_dep(ca.dep)
            });
        if has_unknown_span {
            count(C_RG_ASYNC_CFB_UNKNOWN_SPAN, 1);
            verdicts[i] = AsyncPassVerdict::BlockedConflict;
        } else if let Some(kind) = direct_idx_by_window
            .get_mut(pass_window[i])
            .and_then(|idx| idx.first_conflict_kind(accs))
        {
            match kind {
                AsyncConflictKind::TitleVa => count(C_RG_ASYNC_CFB_HAZ_TITLE_VA, 1),
                AsyncConflictKind::Unspanned => count(C_RG_ASYNC_CFB_HAZ_UNSPANNED, 1),
                AsyncConflictKind::Real => count(C_RG_ASYNC_CFB_HAZ_REAL, 1),
            }
            verdicts[i] = AsyncPassVerdict::BlockedConflict;
        } else {
            raw_eligible[i] = true;
        }
    }

    // Batch contiguous `raw_eligible` runs into single-fence windows (ignoring
    // runs shorter than `min_run` to eliminate fence ping-pong!).
    let mut windows = Vec::new();
    let mut async_pass_count = 0usize;
    let mut i = 0usize;
    while i < n {
        if !raw_eligible[i] {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && raw_eligible[i] {
            i += 1;
        }
        let end = i - 1;
        let len = end - start + 1;
        let allow_single = len == 1 && single_heavy_ok.is_some_and(|f| f(start));
        if len < min_run && !allow_single {
            for v in &mut verdicts[start..=end] {
                *v = AsyncPassVerdict::BlockedFenceAmortization;
            }
            continue;
        }
        let window_idx = windows.len();
        windows.push(AsyncWindow {
            first_pass: start,
            last_pass: end,
            pass_count: len,
            wait_before_fence: true,
            signal_after_fence: true,
        });
        for v in &mut verdicts[start..=end] {
            *v = AsyncPassVerdict::AsyncEligible { window_idx };
        }
        async_pass_count += len;
    }

    if !windows.is_empty() {
        count(C_RG_ASYNC_WINDOWS, windows.len() as u64);
        count(C_RG_ASYNC_PASSES, async_pass_count as u64);
    }
    AsyncOverlapPlan { verdicts, windows, async_pass_count, subchsw_saved: 0 }
}

#[cfg(test)]
mod bnt039_window_tests {
    use super::super::discard_zero::committed_span;
    use super::*;

    #[test]
    fn split_window_async_classifier_separates_barrier_windows_and_blocks_real_hazards() {
        let dep_x = ResourceDep::texture(0xB100, WHOLE, committed_span(0xB100, 1, 1, WHOLE));
        let dep_y = ResourceDep::texture(0xB200, WHOLE, committed_span(0xB200, 1, 1, WHOLE));
        let dep_z = ResourceDep::texture(0xB300, WHOLE, committed_span(0xB300, 1, 1, WHOLE));

        // (a) Compute pass reading `dep_x` in a separate `BarrierPass` split window after
        // an earlier Direct pass writing `dep_x` is NOT falsely rejected against window 0.
        let mut split_dag = RenderGraphDag::default();
        split_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess { dep: dep_x, kind: PassAccessKind::Write }],
        );
        split_dag.add_pass(PassKind::BarrierPass, &[]);
        split_dag.add_pass(
            PassKind::ComputePass,
            &[PassAccess { dep: dep_x, kind: PassAccessKind::Read }],
        );
        split_dag.add_pass(
            PassKind::ComputePass,
            &[PassAccess { dep: dep_y, kind: PassAccessKind::Write }],
        );
        split_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess { dep: dep_z, kind: PassAccessKind::Write }],
        );
        let plan = classify_async_compute_batches(&split_dag, 2);
        assert_eq!(plan.windows.len(), 1);
        assert_eq!(
            plan.windows[0],
            AsyncWindow {
                first_pass: 2,
                last_pass: 3,
                pass_count: 2,
                wait_before_fence: true,
                signal_after_fence: true,
            }
        );
        assert_eq!(plan.verdicts[0], AsyncPassVerdict::Direct);
        assert_eq!(plan.verdicts[1], AsyncPassVerdict::Direct);
        assert_eq!(plan.verdicts[2], AsyncPassVerdict::AsyncEligible { window_idx: 0 });
        assert_eq!(plan.verdicts[3], AsyncPassVerdict::AsyncEligible { window_idx: 0 });
        assert_eq!(plan.verdicts[4], AsyncPassVerdict::Direct);

        // Live mixed `GRAPHICS` submit still holds cross-window-hazardous partial windows
        // until `Host::plan_graphics_async_split_ops` emits per-window fork/join fences.
        let cmp = AsyncSubmitRunMeta {
            is_compute_list: true,
            has_rt_boundary: false,
            has_queue_job: false,
            has_backs: false,
            has_discard: false,
            has_gpu_commands: true,
            is_barrier_only: false,
        };
        let gfx = AsyncSubmitRunMeta { is_compute_list: false, ..cmp };
        if on() && rg_async_overlap_on() {
            let dec = plan_submission_async_overlap(
                AsyncSubmitContext {
                    late: true,
                    own: false,
                    is_graphics: true,
                    one_queue: false,
                    compute_queue_enabled: true,
                    has_virtual_barriers: false,
                },
                &split_dag,
                &[gfx, gfx, cmp, cmp, gfx],
                2,
            );
            assert!(!dec.route_submission_to_compute);
            assert!(dec.partial_windows.is_empty());
            assert!(dec.fallback_reasons.contains(&AsyncFallbackReason::Conflict));
        }

        // (b) True same-window RAW / WAW / `has_discard` / mixed bindless-only still fail closed.
        let mut haz_dag = RenderGraphDag::default();
        haz_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess { dep: dep_x, kind: PassAccessKind::Write }],
        );
        haz_dag.add_pass(PassKind::BarrierPass, &[]);
        haz_dag.add_pass(
            PassKind::ComputePass,
            &[PassAccess { dep: dep_z, kind: PassAccessKind::Read }],
        );
        haz_dag.add_pass(
            PassKind::ComputePass,
            &[PassAccess { dep: dep_z, kind: PassAccessKind::Write }],
        );
        let disc = haz_dag.add_pass(
            PassKind::ComputePass,
            &[PassAccess { dep: dep_y, kind: PassAccessKind::DiscardWrite }],
        );
        haz_dag.passes[disc].has_discard = true;
        haz_dag.add_pass(PassKind::ComputePass, &[]);
        haz_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess { dep: dep_z, kind: PassAccessKind::Write }],
        );
        let hp = classify_async_compute_batches(&haz_dag, 1);
        assert!(hp.windows.is_empty());
        assert_eq!(hp.verdicts[2], AsyncPassVerdict::BlockedConflict);
        assert_eq!(hp.verdicts[3], AsyncPassVerdict::BlockedConflict);
        assert_eq!(hp.verdicts[4], AsyncPassVerdict::BlockedConflict);
        assert_eq!(hp.verdicts[5], AsyncPassVerdict::BlockedConflict);

        // Pure-compute bindless-only (`accs.is_empty()`) stays eligible when `!has_discard`.
        let mut pure_dag = RenderGraphDag::default();
        pure_dag.add_pass(PassKind::ComputePass, &[]);
        let pp = classify_async_compute_batches_with_mode(&pure_dag, 1, true);
        assert_eq!(pp.windows.len(), 1);
        assert_eq!(pp.verdicts[0], AsyncPassVerdict::AsyncEligible { window_idx: 0 });
    }

    #[test]
    fn rar_unknown_span_and_title_va_reads_allow_overlap_while_writes_fail_closed() {
        let tex_ro = ResourceDep::texture(0xC100, WHOLE, committed_span(0xC100, 1, 1, WHOLE));
        let tex_w = ResourceDep::texture(0xC200, WHOLE, committed_span(0xC200, 1, 1, WHOLE));
        let va_ro = ResourceDep::buffer(TITLE_VA_NS, 0x2000, 0x100, None);
        let heapfeed_ro = ResourceDep::buffer(0xD300, 0, 0x400, None);

        // Pure Read-Read never conflicts even with `TITLE_VA_NS` or unspanned `heapfeed` reads.
        assert!(!async_access_conflicts(
            PassAccess { dep: va_ro, kind: PassAccessKind::Read },
            PassAccess { dep: tex_ro, kind: PassAccessKind::Read },
        ));
        assert!(!async_access_conflicts(
            PassAccess { dep: heapfeed_ro, kind: PassAccessKind::Read },
            PassAccess { dep: tex_ro, kind: PassAccessKind::Read },
        ));
        assert!(!async_access_conflicts(
            PassAccess { dep: tex_ro, kind: PassAccessKind::Read },
            PassAccess { dep: va_ro, kind: PassAccessKind::Read },
        ));

        // Any Write/DiscardWrite paired with `TITLE_VA_NS` or unspanned backing MUST fail closed.
        assert!(async_access_conflicts(
            PassAccess { dep: va_ro, kind: PassAccessKind::Write },
            PassAccess { dep: tex_ro, kind: PassAccessKind::Read },
        ));
        assert!(async_access_conflicts(
            PassAccess { dep: va_ro, kind: PassAccessKind::Read },
            PassAccess { dep: tex_w, kind: PassAccessKind::Write },
        ));
        assert!(async_access_conflicts(
            PassAccess { dep: heapfeed_ro, kind: PassAccessKind::Read },
            PassAccess { dep: tex_w, kind: PassAccessKind::Write },
        ));
        assert!(async_access_conflicts(
            PassAccess { dep: heapfeed_ro, kind: PassAccessKind::Write },
            PassAccess { dep: tex_ro, kind: PassAccessKind::Read },
        ));

        // Read-only mixed window with unspanned `heapfeed` / `TITLE_VA_NS` reads succeeds
        // and does not poison `FrameGraph` with a bogus `alias_space`.
        let mut ro_dag = RenderGraphDag::default();
        ro_dag.add_pass_with_run(
            PassKind::RenderPass,
            &[PassAccess { dep: tex_ro, kind: PassAccessKind::Read }],
            Some(0),
            Some(false),
        );
        ro_dag.add_pass_with_run(
            PassKind::ComputePass,
            &[
                PassAccess { dep: heapfeed_ro, kind: PassAccessKind::Read },
                PassAccess { dep: va_ro, kind: PassAccessKind::Read },
            ],
            Some(1),
            Some(true),
        );
        ro_dag.add_pass_with_run(
            PassKind::ComputePass,
            &[PassAccess { dep: tex_ro, kind: PassAccessKind::Read }],
            Some(2),
            Some(true),
        );
        let ro_plan = classify_async_compute_batches(&ro_dag, 2);
        assert_eq!(ro_plan.windows.len(), 1);
        assert_eq!((ro_plan.windows[0].first_pass, ro_plan.windows[0].last_pass), (1, 2));
        let fg = lower_dag_to_frame_graph(&ro_dag);
        assert!(
            fg.passes
                .iter()
                .all(|p| p.reads.iter().all(|u| u.alias_space == 0)),
            "read-only unspanned resources must not create bogus alias_space edges"
        );

        // Unspanned write MUST still fail closed in `classify_async_compute_batches`.
        let mut wr_dag = ro_dag;
        wr_dag.add_pass_with_run(
            PassKind::ComputePass,
            &[PassAccess { dep: heapfeed_ro, kind: PassAccessKind::Write }],
            Some(3),
            Some(true),
        );
        let wr_plan = classify_async_compute_batches(&wr_dag, 1);
        assert_eq!(wr_plan.verdicts[3], AsyncPassVerdict::BlockedConflict);
    }

    #[test]
    fn single_heavy_compute_list_passes_fence_amort_and_stubs_stay_blocked() {
        let dep_g = ResourceDep::texture(0xE100, WHOLE, committed_span(0xE100, 1, 1, WHOLE));
        let dep_a = ResourceDep::texture(0xE200, WHOLE, committed_span(0xE200, 1, 1, WHOLE));
        let dep_b = ResourceDep::buffer(0xE300, 0, 256, Some((7, 0, 4096)));
        let va_1 = ResourceDep::buffer(TITLE_VA_NS, 0x1000, 0x100, None);
        let va_2 = ResourceDep::buffer(TITLE_VA_NS, 0x4000, 0x100, None);

        assert!(!has_at_least_two_distinct_resources(&[
            PassAccess { dep: dep_a, kind: PassAccessKind::Read },
            PassAccess { dep: dep_a, kind: PassAccessKind::Write },
        ]));
        assert!(has_at_least_two_distinct_resources(&[
            PassAccess { dep: dep_a, kind: PassAccessKind::Read },
            PassAccess { dep: dep_b, kind: PassAccessKind::Write },
        ]));
        assert!(has_at_least_two_distinct_resources(&[
            PassAccess { dep: va_1, kind: PassAccessKind::Read },
            PassAccess { dep: va_2, kind: PassAccessKind::Write },
        ]));

        let cmp = AsyncSubmitRunMeta {
            is_compute_list: true,
            has_rt_boundary: false,
            has_queue_job: false,
            has_backs: false,
            has_discard: false,
            has_gpu_commands: true,
            is_barrier_only: false,
        };
        let gfx = AsyncSubmitRunMeta { is_compute_list: false, ..cmp };

        // 1. Multi-resource whole `TYPE_COMPUTE` list qualifies as a single-list window.
        let mut heavy_dag = RenderGraphDag::default();
        heavy_dag.add_pass_with_run(
            PassKind::RenderPass,
            &[PassAccess { dep: dep_g, kind: PassAccessKind::Write }],
            Some(0),
            Some(false),
        );
        heavy_dag.add_pass_with_run(
            PassKind::ComputePass,
            &[
                PassAccess { dep: dep_a, kind: PassAccessKind::Read },
                PassAccess { dep: dep_b, kind: PassAccessKind::Write },
            ],
            Some(1),
            Some(true),
        );
        heavy_dag.add_pass_with_run(
            PassKind::RenderPass,
            &[PassAccess { dep: dep_g, kind: PassAccessKind::Read }],
            Some(2),
            Some(false),
        );
        let heavy_meta = [gfx, cmp, gfx];
        assert!(is_single_heavy_compute_pass(&heavy_dag, 1, &heavy_meta, true));
        assert!(!is_single_heavy_compute_pass(&heavy_dag, 1, &heavy_meta, false));
        assert!(!is_single_heavy_compute_pass(
            &heavy_dag,
            1,
            &[gfx, AsyncSubmitRunMeta { is_barrier_only: true, ..cmp }, gfx],
            true,
        ));
        assert!(!is_single_heavy_compute_pass(
            &heavy_dag,
            1,
            &[gfx, AsyncSubmitRunMeta { has_gpu_commands: false, ..cmp }, gfx],
            true,
        ));
        if on() && rg_async_overlap_on() {
            let dec = plan_submission_async_overlap(
                AsyncSubmitContext {
                    late: true,
                    own: false,
                    is_graphics: true,
                    one_queue: false,
                    compute_queue_enabled: true,
                    has_virtual_barriers: false,
                },
                &heavy_dag,
                &heavy_meta,
                2,
            );
            assert!(!dec.route_submission_to_compute);
            assert_eq!(dec.partial_windows.len(), 1);
            assert_eq!((dec.partial_windows[0].first_pass, dec.partial_windows[0].last_pass), (1, 1));
        }

        // 2. Single-resource `ComputePass` stub stays blocked by `min_independent_passes = 2`,
        //    whereas a single `RtBuildPass` is eligible.
        let mut stub_dag = RenderGraphDag::default();
        stub_dag.add_pass_with_run(
            PassKind::ComputePass,
            &[
                PassAccess { dep: dep_a, kind: PassAccessKind::Read },
                PassAccess { dep: dep_a, kind: PassAccessKind::Write },
            ],
            Some(0),
            Some(true),
        );
        assert!(!is_single_heavy_compute_pass(&stub_dag, 0, &[cmp], true));

        let mut rt_dag = RenderGraphDag::default();
        rt_dag.add_pass_with_run(
            PassKind::RtBuildPass,
            &[PassAccess { dep: dep_b, kind: PassAccessKind::Write }],
            Some(0),
            Some(true),
        );
        assert!(is_single_heavy_compute_pass(&rt_dag, 0, &[cmp], true));
        assert!(!is_single_heavy_compute_pass(&rt_dag, 0, &[gfx], true));
    }

    #[test]
    fn trim_partial_windows_keeps_disjoint_subruns_and_propagates_demoted_raw_hazards() {
        let dep_x = ResourceDep::texture(0xF100, WHOLE, committed_span(0xF100, 1, 1, WHOLE));
        let dep_y = ResourceDep::texture(0xF200, WHOLE, committed_span(0xF200, 1, 1, WHOLE));
        let dep_z = ResourceDep::texture(0xF300, WHOLE, committed_span(0xF300, 1, 1, WHOLE));
        let dep_q = ResourceDep::texture(0xF400, WHOLE, committed_span(0xF400, 1, 1, WHOLE));
        let dep_w = ResourceDep::texture(0xF500, WHOLE, committed_span(0xF500, 1, 1, WHOLE));
        let dep_a = ResourceDep::texture(0xF600, WHOLE, committed_span(0xF600, 1, 1, WHOLE));

        let win = AsyncWindow {
            first_pass: 2,
            last_pass: 4,
            pass_count: 3,
            wait_before_fence: true,
            signal_after_fence: true,
        };

        // Case 1: `C0` conflicts with `G0`, but `C1..=C2` are completely disjoint -> keep `[3..=4]`.
        let mut dag_keep = RenderGraphDag::default();
        dag_keep.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_x, kind: PassAccessKind::Write }]);
        dag_keep.add_pass(PassKind::BarrierPass, &[]);
        dag_keep.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_x, kind: PassAccessKind::Read }]);
        dag_keep.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_y, kind: PassAccessKind::Write }]);
        dag_keep.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_z, kind: PassAccessKind::Write }]);
        dag_keep.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_w, kind: PassAccessKind::Write }]);
        let (kept, dropped) = trim_partial_windows_cross_hazards(&dag_keep, &[win], true, 2, |_| false);
        assert!(dropped);
        assert_eq!(kept.len(), 1);
        assert_eq!((kept[0].first_pass, kept[0].last_pass, kept[0].pass_count), (3, 4, 2));

        // Case 2: `C0` conflicts with `G0` AND writes `Q`, which `C1` & `C2` read -> fixed-point
        // drops `C1` & `C2` too so no RAW hazard exists against demoted `C0` on `GRAPHICS`!
        let mut dag_prop = RenderGraphDag::default();
        dag_prop.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_x, kind: PassAccessKind::Write }]);
        dag_prop.add_pass(PassKind::BarrierPass, &[]);
        dag_prop.add_pass(
            PassKind::ComputePass,
            &[
                PassAccess { dep: dep_x, kind: PassAccessKind::Read },
                PassAccess { dep: dep_q, kind: PassAccessKind::Write },
            ],
        );
        dag_prop.add_pass(
            PassKind::ComputePass,
            &[
                PassAccess { dep: dep_q, kind: PassAccessKind::Read },
                PassAccess { dep: dep_y, kind: PassAccessKind::Write },
            ],
        );
        dag_prop.add_pass(
            PassKind::ComputePass,
            &[
                PassAccess { dep: dep_q, kind: PassAccessKind::Read },
                PassAccess { dep: dep_z, kind: PassAccessKind::Write },
            ],
        );
        dag_prop.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_w, kind: PassAccessKind::Write }]);
        let (kept_prop, dropped_prop) =
            trim_partial_windows_cross_hazards(&dag_prop, &[win], true, 2, |_| false);
        assert!(dropped_prop);
        assert!(kept_prop.is_empty());

        // Case 3: A `ComputePass` outside `partial_windows` (demoted to `GRAPHICS`) sharing
        // a write on `A` MUST also block `C0..=C1` from running concurrently on `COMPUTE`.
        let mut dag_ext = RenderGraphDag::default();
        dag_ext.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_x, kind: PassAccessKind::Write }]);
        dag_ext.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag_ext.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_y, kind: PassAccessKind::Write }]);
        dag_ext.add_pass(
            PassKind::ComputePass,
            &[
                PassAccess { dep: dep_a, kind: PassAccessKind::Read },
                PassAccess { dep: dep_x, kind: PassAccessKind::Read },
            ],
        );
        let ext_win = AsyncWindow { first_pass: 1, last_pass: 2, pass_count: 2, ..win };
        let (kept_ext, dropped_ext) =
            trim_partial_windows_cross_hazards(&dag_ext, &[ext_win], true, 2, |_| false);
        assert!(dropped_ext);
        assert!(kept_ext.is_empty());
    }
}

// ---- RTAS / SYNC_RAYTRACING evaluation helper -------------------------------

/// Computes the exact post-build `SYNC_BUILD_RTAS` / `SYNC_COPY_RTAS` / `SYNC_RAYTRACING`
/// producer & consumer sync scopes for a ray-tracing acceleration-structure build barrier
/// (wired into `rtpar::post_global` and `rtpar::settled_global`, `V5-D3`).
///
/// - Replaces unnecessary `SYNC_ALL` pipeline drains on explicit-access RTAS handoffs
///   with exact `SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING` (producer) and
///   exact `SYNC_RAYTRACING` / shading / RTAS-build (consumer) scopes while preserving
///   opaque `ACCESS_COMMON` `SYNC_ALL` barriers strictly normalized (never OR-ing bits onto `SYNC_ALL`).
/// - For a BLAS-only batch whose next consumer on the same list is a TLAS build or
///   compaction copy, narrows `SyncAfter` to `SYNC_BUILD_RTAS | SYNC_COPY_RTAS` (stripping
///   `ACCESS_COPY_SOURCE` / `ACCESS_SHADER_RESOURCE` without collapsing to `ACCESS_COMMON`).
/// - On Compute lists (`is_compute_list`), strips `SYNC_ALL_SHADING` and always preserves
///   `SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS` (Wave B `4dae749`).
pub(super) fn narrow_rtas_sync(
    mut g: Global,
    is_blas_only: bool,
    is_compute_list: bool,
    next_is_tlas_build_only: bool,
    has_dispatch_rays: bool,
) -> Global {
    const RTAS_BUILD_STAGE: u32 = SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
    const RTAS_BUILD_ACCESS: u32 =
        ACCESS_RTAS_READ | ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS;
    const COPY_ACCESS: u32 = ACCESS_COPY_SOURCE | ACCESS_COPY_DEST;
    if has_split(g.sync) {
        return g;
    }
    if (g.sync[0] & SYNC_ALL) != 0 {
        if g.access[0] != ACCESS_COMMON
            && g.access[0] != ACCESS_NO_ACCESS
            && (g.access[0] & ACCESS_RTAS_WRITE) != 0
        {
            let mut s0 = RTAS_BUILD_STAGE | SYNC_COMPUTE_SHADING;
            if (g.access[0] & COPY_ACCESS) != 0 {
                s0 |= SYNC_COPY;
            }
            g.sync[0] = s0;
        } else {
            g.sync[0] = SYNC_ALL;
            return g;
        }
    }
    if (g.sync[0] & RTAS_BUILD_STAGE) == 0 {
        return g;
    }
    let sync1_is_all = (g.sync[1] & SYNC_ALL) != 0;
    let explicit_rtas_consumer = g.access[1] != ACCESS_COMMON
        && g.access[1] != ACCESS_NO_ACCESS
        && (g.access[1] & ACCESS_RTAS_READ) != 0;
    if sync1_is_all && !explicit_rtas_consumer {
        // Opaque `ACCESS_COMMON` / non-RTAS `SYNC_ALL`: keep strictly normalized `SYNC_ALL`.
        g.sync[1] = SYNC_ALL;
        return g;
    }
    if is_blas_only && next_is_tlas_build_only {
        g.sync[1] = RTAS_BUILD_STAGE;
        // Strip consumer accesses incompatible with `SYNC_BUILD_RTAS | SYNC_COPY_RTAS`
        // (e.g. `ACCESS_COPY_SOURCE` requires `SYNC_COPY`) and never collapse to `0` (`ACCESS_COMMON`).
        if g.access[1] != ACCESS_COMMON && g.access[1] != ACCESS_NO_ACCESS {
            let mut a = g.access[1] & RTAS_BUILD_ACCESS;
            if (a & ACCESS_RTAS_READ) != 0 {
                a |= ACCESS_RTAS_WRITE;
            }
            if a == 0 {
                a = RTAS_BUILD_ACCESS;
            }
            g.access[1] = a;
        }
        return g;
    }
    if is_compute_list {
        if sync1_is_all {
            let mut after = SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | RTAS_BUILD_STAGE;
            if (g.access[1] & COPY_ACCESS) != 0 {
                after |= SYNC_COPY;
            }
            g.sync[1] = after;
        } else {
            g.sync[1] &= !SYNC_ALL_SHADING;
            g.sync[1] |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | RTAS_BUILD_STAGE;
        }
    } else if sync1_is_all {
        let mut after = SYNC_ALL_SHADING | SYNC_RAYTRACING | RTAS_BUILD_STAGE;
        if (g.access[1] & COPY_ACCESS) != 0 {
            after |= SYNC_COPY;
        }
        g.sync[1] = after;
    } else if has_dispatch_rays {
        g.sync[1] |= SYNC_RAYTRACING | RTAS_BUILD_STAGE;
    } else {
        g.sync[1] |= RTAS_BUILD_STAGE;
        if (g.sync[1] & SYNC_ALL_SHADING) == 0 {
            g.sync[1] |= SYNC_RAYTRACING;
        }
    }
    g
}

// ---- D3D12 BeginRenderPass scaffolding (strictly tier >= 1) -----------------

/// Cached `D3D12_RENDER_PASS_TIER` (`0`, `1`, or `2`) from `crate::hostcaps`.
/// Returns `0` while no host device is initialized (e.g. unit tests) or on GPUs
/// reporting tier 0 (such as RTX 3080 Ti / GA102 on current driver).
#[allow(dead_code)]
pub(super) fn render_passes_tier() -> i32 {
    static TIER: AtomicI8 = AtomicI8::new(-1);
    let cached = TIER.load(Relaxed);
    if cached >= 0 {
        return i32::from(cached);
    }
    let Some(host) = crate::host::host_if_initialized() else {
        return 0;
    };
    let tier = crate::hostcaps::of(&host.device).render_passes_tier.clamp(0, i32::from(i8::MAX));
    TIER.store(tier as i8, Relaxed);
    tier
}

/// Pure gate deciding whether a `BeginRenderPass` scope may be opened.
/// Strictly returns `false` whenever `tier < 1` (RTX 3080 Ti `render_passes_tier == 0`).
#[allow(dead_code)]
#[inline]
pub(super) const fn render_pass_supported_for_tier(
    tier: i32,
    graph_on: bool,
    has_targets: bool,
    is_compute: bool,
    has_mid_pass_barrier: bool,
) -> bool {
    tier >= 1 && graph_on && has_targets && !is_compute && !has_mid_pass_barrier
}

/// Descriptor bundle for [`begin_render_pass_if_supported`].
#[allow(dead_code)]
pub(super) struct RenderPassDesc<'a> {
    pub(super) rtvs: &'a [D3D12_RENDER_PASS_RENDER_TARGET_DESC],
    pub(super) dsv: Option<&'a D3D12_RENDER_PASS_DEPTH_STENCIL_DESC>,
    pub(super) flags: D3D12_RENDER_PASS_FLAGS,
}

/// Begins a D3D12 Render Pass strictly when `tier >= 1` and [`on`] is enabled,
/// using a pre-cached `ID3D12GraphicsCommandList4` pointer (`W20C-4`: zero `QI`).
/// Guaranteed no-op returning `false` when `tier == 0` or `list4.is_none()`.
///
/// # Safety
/// When `tier >= 1`, `list4` must be an open `DIRECT` command list with no active render
/// pass, and all descriptors in `desc` must reference valid, live RTV/DSV handles in
/// matching layouts until [`end_render_pass_if_active`] is called.
#[allow(dead_code)]
pub(super) unsafe fn begin_render_pass_if_supported(
    list4: Option<&ID3D12GraphicsCommandList4>,
    tier: i32,
    desc: &RenderPassDesc<'_>,
) -> bool {
    let has_targets = !desc.rtvs.is_empty() || desc.dsv.is_some();
    if !render_pass_supported_for_tier(tier, on(), has_targets, false, false) {
        return false;
    }
    let Some(list4) = list4 else {
        return false;
    };
    crate::host::direct_recorder::record_qi_elided(1);
    let rtvs = (!desc.rtvs.is_empty()).then_some(desc.rtvs);
    let dsv = desc.dsv.map(|d| d as *const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC);
    // SAFETY: caller guarantees open direct list and valid descriptors; tier >= 1 verified.
    unsafe { list4.BeginRenderPass(rtvs, dsv, desc.flags) };
    true
}

/// Closes a render pass previously opened by [`begin_render_pass_if_supported`],
/// using the cached `ID3D12GraphicsCommandList4` pointer (`W20C-4`: zero `QI`).
/// No-op when `active` is `false`.
///
/// # Safety
/// When `active` is `true`, `list4` must currently be inside a render pass started on it.
#[allow(dead_code)]
pub(super) unsafe fn end_render_pass_if_active(
    list4: Option<&ID3D12GraphicsCommandList4>,
    active: bool,
) {
    if !active {
        return;
    }
    if let Some(list4) = list4 {
        crate::host::direct_recorder::record_qi_elided(1);
        // SAFETY: caller guarantees `list4` has an active render pass.
        unsafe { list4.EndRenderPass() };
    }
}

#[cfg(test)]
mod tests {
    use super::super::discard_zero::{committed_span, pooled_span};
    use super::super::{ACCESS_INDIRECT_ARGUMENT, SYNC_EXECUTE_INDIRECT, WHOLE};
    use super::*;

    fn buf(sync: [u32; 2], access: [u32; 2], res: usize) -> Buffer {
        Buffer { sync, access, resource: res as *mut _, offset: 0, size: u64::MAX }
    }

    fn tex(sync: [u32; 2], access: [u32; 2], layout: [u32; 2], res: usize) -> Texture {
        Texture { sync, access, layout, resource: res as *mut _, sub: WHOLE, flags: 0 }
    }

    fn tex_sub(sync: [u32; 2], access: [u32; 2], layout: [u32; 2], res: usize, sub: [u32; 6]) -> Texture {
        Texture { sync, access, layout, resource: res as *mut _, sub, flags: 0 }
    }

    #[test]
    fn raw_war_waw_preserved_and_war_never_becomes_no_access() {
        let mut g = Vec::new();
        let mut b = vec![
            // RAW: UAV -> SRV (must stay!)
            buf([SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], 0x10),
            // WAR: SRV -> UAV (must stay AND must NOT drop SRV to ACCESS_NO_ACCESS!)
            buf([SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS], 0x20),
            // WAW: UAV -> UAV (must stay!)
            buf([SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS], 0x30),
            // WAW: COPY_DEST -> UAV (must stay!)
            buf([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS], 0x40),
        ];
        let mut t = vec![
            // Texture WAR: SRV -> UAV (must stay with exact SRV access, NOT NO_ACCESS!)
            tex(
                [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
                [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
                0x100,
            ),
            // Texture RAW: RT -> SRV (must stay!)
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x200,
            ),
            // Texture WAW: UAV -> UAV (must stay!)
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                0x300,
            ),
        ];
        let stats = optimize_batch(&mut g, &mut b, &mut t, false);
        assert_eq!(stats.buffers_rar, 0);
        assert_eq!(stats.textures_rar, 0);
        assert_eq!(b.len(), 4);
        assert_eq!(b[1].access, [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]);
        assert_ne!(b[1].access[0], ACCESS_NO_ACCESS);
        assert_eq!(t.len(), 3);
        assert_eq!(t[0].access, [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]);
        assert_ne!(t[0].access[0], ACCESS_NO_ACCESS);
    }

    #[test]
    fn rar_elision_drops_pure_buffer_reads_while_preserving_texture_reads() {
        let mut g = Vec::new();
        let mut b = vec![
            buf([SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE], 0x10),
            buf([SYNC_COMPUTE_SHADING, SYNC_COPY], [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE], 0x20),
        ];
        let mut t = vec![
            tex(
                [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING],
                [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
                0x100,
            ),
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_COPY],
                [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
                [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ],
                0x200,
            ),
            // Cross-layout read-to-read MUST be preserved (layout transition!).
            tex(
                [SYNC_PIXEL_SHADING, SYNC_COPY],
                [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
                0x300,
            ),
        ];
        let stats = optimize_batch(&mut g, &mut b, &mut t, false);
        assert_eq!(stats.buffers_rar, 2);
        assert!(b.is_empty());
        // Same-layout texture read-to-read barriers stay intact (`S-01`).
        assert_eq!(stats.textures_rar, 0);
        assert_eq!(t.len(), 3);
        assert_eq!(t[0].sync, [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING]);
        assert_eq!(t[1].sync, [SYNC_COMPUTE_SHADING, SYNC_COPY]);
        assert_eq!(t[2].layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE]);
    }

    #[test]
    fn coalesces_globals_and_buffers_with_zero_false_deps_and_copy_common_guard() {
        let mut g = vec![
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
            },
            // Dominated by the merged first two!
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
        ];
        let mut b = vec![
            // Dominated by global above -> dropped.
            buf([SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], 0x10),
            // Not dominated (COPY_DEST producer) -> kept & merged with next.
            buf([SYNC_COPY, SYNC_VERTEX_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE], 0x20),
            buf([SYNC_COPY, SYNC_EXECUTE_INDIRECT], [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT], 0x20),
        ];
        let mut t = Vec::new();
        let stats = optimize_batch(&mut g, &mut b, &mut t, false);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].sync, [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING | SYNC_COPY]);
        assert_eq!(g[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE]);
        assert_eq!(stats.buffers_dominated, 1);
        assert_eq!(stats.buffers_reduced, 1);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].sync, [SYNC_COPY, SYNC_VERTEX_SHADING | SYNC_EXECUTE_INDIRECT]);
        assert_eq!(b[0].access, [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE | ACCESS_INDIRECT_ARGUMENT]);

        // NVIDIA SYNC_COPY + ACCESS_COMMON guard: non-FULL COMMON global must NOT subsume SYNC_COPY.
        let mut g2 = vec![Global {
            sync: [SYNC_ALL, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        }];
        let mut b2 = vec![buf(
            [SYNC_COMPUTE_SHADING, SYNC_COPY],
            [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
            0x30,
        )];
        optimize_batch(&mut g2, &mut b2, &mut Vec::new(), false);
        assert_eq!(b2.len(), 1, "non-FULL ACCESS_COMMON global must not subsume SYNC_COPY barrier");
    }

    #[test]
    fn merges_consecutive_layout_chains_and_preserves_undefined_and_common() {
        let mut plan = MergePlan::default();
        let mut dg = Vec::new();
        let mut db = Vec::new();
        // RT -> SRV then SRV -> COPY_SRC collapses to RT -> COPY_SRC.
        let mut dt = vec![tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x100,
        )];
        let inc = [tex(
            [SYNC_PIXEL_SHADING, SYNC_COPY],
            [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
            0x100,
        )];
        assert!(try_merge_slices(&mut dg, &mut db, &mut dt, &mut plan, &[], &[], &inc));
        assert_eq!(dt.len(), 1);
        assert_eq!(dt[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE]);
        assert_eq!(dt[0].sync, [SYNC_RENDER_TARGET, SYNC_COPY]);
        assert_eq!(dt[0].access, [ACCESS_RENDER_TARGET, ACCESS_COPY_SOURCE]);

        // Disjoint subresources on the same texture coalesce side-by-side without flushing.
        let mut dt_sub = vec![tex_sub(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x100,
            [0, 1, 0, 1, 0, 1],
        )];
        let inc_sub = [tex_sub(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x100,
            [1, 1, 0, 1, 0, 1],
        )];
        assert!(try_merge_slices(&mut dg, &mut db, &mut dt_sub, &mut plan, &[], &[], &inc_sub));
        assert_eq!(dt_sub.len(), 2);

        // LAYOUT_UNDEFINED discard must NEVER be merged across a subsequent transition.
        let mut dt_undef = vec![Texture {
            sync: [SYNC_ALL, SYNC_RENDER_TARGET],
            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
            resource: 0x200 as *mut _,
            sub: WHOLE,
            flags: 1,
        }];
        let inc_after = [tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x200,
        )];
        assert!(!try_merge_slices(&mut dg, &mut db, &mut dt_undef, &mut plan, &[], &[], &inc_after));
        assert_eq!(dt_undef.len(), 1);
        assert_eq!(dt_undef[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);

        // LAYOUT_COMMON intermediate bridge must NEVER be collapsed.
        let mut dt_common = vec![tex(
            [SYNC_RENDER_TARGET, SYNC_ALL],
            [ACCESS_RENDER_TARGET, ACCESS_COMMON],
            [LAYOUT_RENDER_TARGET, LAYOUT_COMMON],
            0x300,
        )];
        let inc_from_common = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE],
            0x300,
        )];
        assert!(!try_merge_slices(&mut dg, &mut db, &mut dt_common, &mut plan, &[], &[], &inc_from_common));
    }

    #[test]
    fn sync_all_narrowing_respects_concrete_layouts_and_never_speculates_on_common_or_undefined() {
        let mut t = vec![
            // Explicit COPY_DEST -> SHADER_RESOURCE: both sides tighten.
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE], [LAYOUT_COPY_DEST, LAYOUT_SHADER_RESOURCE], 0x10),
            // Legacy transition with ACCESS_COMMON on single-purpose RT -> SRV (allow_common=true).
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 0x20),
            // LAYOUT_COMMON must stay SYNC_ALL / ACCESS_COMMON.
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], [LAYOUT_COMMON, LAYOUT_GENERIC_READ], 0x30),
            // LAYOUT_UNDEFINED must stay SYNC_ALL / ACCESS_NO_ACCESS.
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET], [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET], 0x40),
            // Already-narrow PIXEL_SHADING must never be widened to ALL_SHADING.
            tex([SYNC_ALL, SYNC_PIXEL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 0x50),
            // Protected `no_elide` entry stays untouched.
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE], 0x60),
        ];
        let no_elide = [false, false, false, false, false, true];
        let n = narrow_textures(&mut t, &no_elide, true, false);
        assert_eq!(n, 3);
        assert_eq!(t[0].sync, [SYNC_COPY, SYNC_ALL_SHADING]);
        assert_eq!(t[1].sync, [SYNC_RENDER_TARGET, SYNC_ALL_SHADING]);
        assert_eq!(t[1].access, [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE]);
        assert_eq!(t[2].sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(t[2].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(t[3].sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(t[4].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);
        assert_eq!(t[5].sync, [SYNC_ALL, SYNC_ALL]);

        // Partial-overlap intersection narrowing (strips extraneous SYNC_COPY / SYNC_DRAW bits)
        // and compute-list capping (never emits SYNC_ALL_SHADING on compute lists).
        let mut p = vec![
            tex(
                [SYNC_PIXEL_SHADING | SYNC_COPY, SYNC_DRAW],
                [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
                0x70,
            ),
            tex(
                [SYNC_ALL_SHADING | SYNC_COPY, SYNC_ALL],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0x80,
            ),
        ];
        assert_eq!(narrow_textures(&mut p, &[false, false], false, false), 2);
        assert_eq!(p[0].sync, [SYNC_PIXEL_SHADING, SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING]);
        assert_eq!(p[1].sync, [SYNC_ALL_SHADING, SYNC_ALL_SHADING]);

        let mut c = vec![tex(
            [SYNC_ALL, SYNC_ALL],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0x90,
        )];
        assert_eq!(narrow_textures(&mut c, &[false], true, true), 1);
        assert_eq!(c[0].sync, [SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING]);
        assert_eq!(c[0].sync[0] & SYNC_ALL_SHADING, 0);
        assert_eq!(c[0].sync[1] & SYNC_ALL_SHADING, 0);

        // Consecutive unmergeable barriers on the same buffer MUST NOT coalesce into one call.
        let mut db = vec![buf(
            [SYNC_COPY, SYNC_ALL_SHADING],
            [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
            0x500,
        )];
        let inc_b = [buf(
            [SYNC_ALL_SHADING, SYNC_COPY],
            [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
            0x500,
        )];
        assert!(!try_merge_slices(
            &mut Vec::new(),
            &mut db,
            &mut Vec::new(),
            &mut MergePlan::default(),
            &[],
            &inc_b,
            &[],
        ));
        assert_eq!(db.len(), 1);
    }

    #[test]
    fn split_hoisting_respects_alias_spans_and_produces_matching_halves() {
        let rt_to_ps = tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x100,
        );
        let heap_a = pooled_span(Some(0xA000));
        let heap_b = pooled_span(Some(0xB000));
        let comm_1 = committed_span(0x100, 1, 1, WHOLE);
        let comm_2 = committed_span(0x200, 1, 1, WHOLE);

        // Disjoint committed or distinct heap spans -> safe to hoist.
        assert!(can_split_across(&rt_to_ps, heap_a, &[heap_b, comm_2], false, false));
        assert!(can_split_across(&rt_to_ps, comm_1, &[comm_2], false, false));
        // Same pooled heap span -> alias hazard, must NOT hoist!
        assert!(!can_split_across(&rt_to_ps, heap_a, &[heap_a], false, false));
        // Unknown span (`None`) -> conservative alias hazard, must NOT hoist!
        assert!(!can_split_across(&rt_to_ps, heap_a, &[None], false, false));
        assert!(!can_split_across(&rt_to_ps, None, &[comm_2], false, false));
        // Intervening discard or graphics work -> must NOT hoist!
        assert!(!can_split_across(&rt_to_ps, comm_1, &[comm_2], true, false));
        assert!(!can_split_across(&rt_to_ps, comm_1, &[comm_2], false, true));

        let (begin, end) = hoist_split_pair(rt_to_ps);
        assert_eq!(begin.sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(end.sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(begin.access, end.access);
        assert_eq!(begin.layout, end.layout);
        assert_eq!(begin.resource, end.resource);
        assert_eq!(begin.sub, end.sub);
    }

    #[test]
    fn coalesce_arena_merges_compatible_batches_and_splits_on_conflict() {
        let g = [
            Global { sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] },
            Global { sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] },
        ];
        let b = [
            buf([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE], 0x10),
        ];
        let t = [
            tex([SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 0x100),
            tex([SYNC_PIXEL_SHADING, SYNC_COPY], [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE], [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE], 0x100),
            // Conflict: LAYOUT_UNDEFINED discard on same texture forces a second batch.
            tex([SYNC_ALL, SYNC_RENDER_TARGET], [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET], [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET], 0x100),
        ];
        let counts = [(1, 1, 1), (1, 0, 1), (0, 0, 1)];
        let out = coalesce_arena(&g, &b, &t, &counts);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].globals.len(), 1);
        assert_eq!(out[0].buffers.len(), 1);
        assert_eq!(out[0].textures.len(), 1);
        assert_eq!(out[0].textures[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COPY_SOURCE]);
        assert_eq!(out[1].textures.len(), 1);
        assert_eq!(out[1].textures[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
    }

    #[test]
    fn roundtrip_srv_copy_srv_keeps_transitive_sync_while_rt_srv_rt_preserves_waw_and_merge_is_atomic() {
        // SRV(PS) -> COPY_SRC -> SRV(CS) folds to SRV(PS) -> SRV(CS) and stays intact (`S-01`)
        // so transitive synchronization behind a prior write synced only to PS is preserved.
        let mut t_rar = vec![
            tex([SYNC_PIXEL_SHADING, SYNC_COPY], [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE], [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE], 0x10),
            tex([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE], [LAYOUT_COPY_SOURCE, LAYOUT_SHADER_RESOURCE], 0x10),
        ];
        let stats = optimize_batch(&mut Vec::new(), &mut Vec::new(), &mut t_rar, false);
        assert_eq!(t_rar.len(), 1);
        assert_eq!(stats.textures_rar, 0);
        assert_eq!(t_rar[0].sync, [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING]);
        assert_eq!(t_rar[0].access, [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE]);
        assert_eq!(t_rar[0].layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE]);

        // RT -> SRV -> RT folds to RT -> RT and MUST remain (WAW write barrier).
        let mut t_waw = vec![
            tex([SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 0x20),
            tex([SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET], [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET], [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET], 0x20),
        ];
        optimize_batch(&mut Vec::new(), &mut Vec::new(), &mut t_waw, false);
        assert_eq!(t_waw.len(), 1);
        assert_eq!(t_waw[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_RENDER_TARGET]);
        assert_eq!(t_waw[0].access, [ACCESS_RENDER_TARGET, ACCESS_RENDER_TARGET]);

        // Atomicity: if 2nd incoming texture conflicts, 1st merge MUST NOT mutate `dst_t`.
        let mut plan = MergePlan::default();
        let mut dt = vec![
            tex([SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING], [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE], [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], 0x100),
            tex([SYNC_RENDER_TARGET, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_COMMON], [LAYOUT_RENDER_TARGET, LAYOUT_COMMON], 0x200),
        ];
        let inc = [
            tex([SYNC_PIXEL_SHADING, SYNC_COPY], [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE], [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE], 0x100),
            tex([SYNC_ALL, SYNC_PIXEL_SHADING], [ACCESS_COMMON, ACCESS_SHADER_RESOURCE], [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE], 0x200),
        ];
        assert!(!try_merge_slices(&mut Vec::new(), &mut Vec::new(), &mut dt, &mut plan, &[], &[], &inc));
        assert_eq!(dt[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(dt[1].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COMMON]);

        // `merge_sync` never ORs `SYNC_ALL` with other bits.
        assert_eq!(merge_sync(SYNC_ALL, SYNC_PIXEL_SHADING), SYNC_ALL);
        assert_eq!(merge_sync(SYNC_COMPUTE_SHADING, SYNC_ALL), SYNC_ALL);
        assert_eq!(merge_sync(SYNC_COMPUTE_SHADING, SYNC_COPY), SYNC_COMPUTE_SHADING | SYNC_COPY);
    }

    #[test]
    fn render_pass_tier_zero_is_strictly_gated_off() {
        // RTX 3080 Ti reports `render_passes_tier = 0`: always disabled!
        assert!(!render_pass_supported_for_tier(0, true, true, false, false));
        assert!(!render_pass_supported_for_tier(-1, true, true, false, false));
        // Tier >= 1 requires graph enabled, targets present, direct list, and no mid-pass barrier.
        assert!(render_pass_supported_for_tier(1, true, true, false, false));
        assert!(render_pass_supported_for_tier(2, true, true, false, false));
        assert!(!render_pass_supported_for_tier(1, false, true, false, false));
        assert!(!render_pass_supported_for_tier(1, true, false, false, false));
        assert!(!render_pass_supported_for_tier(1, true, true, true, false));
        assert!(!render_pass_supported_for_tier(1, true, true, false, true));
    }

    #[test]
    fn rtas_sync_helper_narrows_blas_to_tlas_and_preserves_raytracing() {
        let base = Global {
            sync: [SYNC_BUILD_RTAS, SYNC_ALL_SHADING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY],
            access: [
                ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS,
                ACCESS_RTAS_READ | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE,
            ],
        };
        // BLAS -> TLAS narrows sync to BUILD_RTAS | COPY_RTAS and strips COPY_SOURCE / SRV.
        let blas = narrow_rtas_sync(base, true, false, true, false);
        assert_eq!(blas.sync[1], SYNC_BUILD_RTAS | SYNC_COPY_RTAS);
        assert_eq!(blas.access[1], ACCESS_RTAS_READ | ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS);
        // Never collapses an incompatible explicit access mask (e.g. COPY_SOURCE only) to ACCESS_COMMON (0).
        let copy_only = Global { access: [ACCESS_RTAS_WRITE, ACCESS_COPY_SOURCE], ..base };
        let narrowed_copy = narrow_rtas_sync(copy_only, true, false, true, false);
        assert_ne!(narrowed_copy.access[1], ACCESS_COMMON);
        assert_eq!(narrowed_copy.access[1], ACCESS_RTAS_READ | ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS);
        // TLAS -> anything and BLAS -> non-TLAS MUST retain SYNC_ALL_SHADING for inline RayQuery (VS/PS/CS).
        let tlas = narrow_rtas_sync(base, false, false, true, false);
        assert_ne!(tlas.sync[1] & SYNC_ALL_SHADING, 0);
        let blas_shader = narrow_rtas_sync(base, true, false, false, false);
        assert_ne!(blas_shader.sync[1] & SYNC_ALL_SHADING, 0);
        // Compute list replaces ALL_SHADING with COMPUTE_SHADING | RAYTRACING (Wave B 4dae749),
        // and narrows explicit-RTAS SYNC_ALL drains while keeping opaque ACCESS_COMMON SYNC_ALL intact!
        let compute = narrow_rtas_sync(base, false, true, false, false);
        assert_eq!(compute.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(compute.sync[1] & SYNC_COMPUTE_SHADING, 0);
        assert_ne!(compute.sync[1] & SYNC_RAYTRACING, 0);
        let compute_all_explicit = Global { sync: [SYNC_ALL, SYNC_ALL], ..base };
        let narrowed_cmp = narrow_rtas_sync(compute_all_explicit, false, true, false, false);
        assert_eq!(narrowed_cmp.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
        assert_eq!(
            narrowed_cmp.sync[1],
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY
        );
        assert_eq!(narrowed_cmp.sync[1] & (SYNC_ALL | SYNC_ALL_SHADING), 0);
        let direct_all_explicit = Global { sync: [SYNC_ALL, SYNC_ALL], ..base };
        let narrowed_dir = narrow_rtas_sync(direct_all_explicit, false, false, false, false);
        assert_eq!(narrowed_dir.sync[0], SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COMPUTE_SHADING);
        assert_eq!(
            narrowed_dir.sync[1],
            SYNC_ALL_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY
        );
        assert_eq!(narrowed_dir.sync[1] & SYNC_ALL, 0);
        let blas_all_to_tlas = narrow_rtas_sync(direct_all_explicit, true, false, true, false);
        assert_eq!(blas_all_to_tlas.sync[1], SYNC_BUILD_RTAS | SYNC_COPY_RTAS);
        let opaque_common_all = Global {
            sync: [SYNC_BUILD_RTAS, SYNC_ALL],
            access: [ACCESS_RTAS_WRITE, ACCESS_COMMON],
        };
        assert_eq!(narrow_rtas_sync(opaque_common_all, false, true, false, false).sync[1], SYNC_ALL);
        // Direct list with DispatchRays preserves ALL_SHADING and adds SYNC_RAYTRACING.
        let ser = narrow_rtas_sync(base, false, false, false, true);
        assert_ne!(ser.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(ser.sync[1] & SYNC_RAYTRACING, 0);
    }

    #[test]
    fn parse_env_defaults_on_and_disables_cleanly() {
        assert!(parse_env_default_on(None));
        assert!(parse_env_default_on(Some("")));
        assert!(parse_env_default_on(Some("1")));
        assert!(!parse_env_default_on(Some("0")));
        assert!(!parse_env_default_on(Some("off")));
        assert!(!parse_env_default_on(Some("FALSE")));
    }

    #[test]
    fn narrow_textures_with_handles_discard_after_rt_dsv_and_generic_read() {
        let mut t = vec![
            // UNDEFINED -> RENDER_TARGET: side 0 stays untouched, concrete side 1 narrows.
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_NO_ACCESS, ACCESS_COMMON], [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET], 0x1),
            // DISCARD (flags == 1) -> COPY_DEST: side 1 narrows to SYNC_COPY.
            Texture {
                flags: 1,
                ..tex([SYNC_ALL, SYNC_ALL], [ACCESS_NO_ACCESS, ACCESS_COPY_DEST], [LAYOUT_COMMON, LAYOUT_COPY_DEST], 0x2)
            },
            // Protected twin/depth leaving DSV_WRITE with SYNC_ALL_SHADING: side 0 narrows like deep::refine_textures.
            tex(
                [SYNC_ALL_SHADING, SYNC_ALL],
                [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE],
                0x3,
            ),
            // Explicit-access GENERIC_READ drops non-shader/copy stages while preserving SYNC_COPY & SYNC_RAYTRACING.
            tex(
                [SYNC_ALL, SYNC_ALL],
                [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ],
                [LAYOUT_GENERIC_READ, LAYOUT_DIRECT_GENERIC_READ],
                0x4,
            ),
            // GENERIC_READ with ACCESS_COMMON and LAYOUT_COMMON must stay untouched.
            tex([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], [LAYOUT_GENERIC_READ, LAYOUT_COMMON], 0x5),
            // Umbrella-equivalent mask (`VS|PS|CS|RT`) must NOT count as narrowed.
            tex(
                [SYNC_ALL_SHADING, SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING],
                [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
                0x6,
            ),
        ];
        let no_elide = [true, true, true, false, false, false];
        let n = narrow_textures_with(&mut t, &no_elide, true, true, true, false);
        assert_eq!(n, 4);
        assert_eq!(t[0].sync, [SYNC_ALL, SYNC_RENDER_TARGET]);
        assert_eq!(t[0].access, [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET]);
        assert_eq!(t[1].sync, [SYNC_ALL, SYNC_COPY]);
        assert_eq!(t[2].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(t[3].sync, [SYNC_ALL_SHADING, SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL]);
        assert!(super::super::pair_legal(t[3].sync[0], t[3].access[0], t[3].layout[0]));
        assert!(super::super::pair_legal(t[3].sync[1], t[3].access[1], t[3].layout[1]));
        assert_eq!(t[4].sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(t[5].sync[0], SYNC_ALL_SHADING);
    }

    #[test]
    fn merge_global_and_buffer_pairs_accept_asymmetric_covered_access_and_equiv_sync() {
        let all_stages = SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
        let a = Global {
            sync: [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [all_stages, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        };
        let merged = try_merge_global_pair(a, b).expect("equivalent producer sync + covered access merges");
        assert_eq!(merged.sync, [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING]);
        assert_eq!(merged.access, [ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS]);

        // NVIDIA SYNC_COPY + ACCESS_COMMON guard still rejects mixing COMMON with explicit COPY.
        let c_common = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE] };
        let c_copy = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COPY], access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE] };
        assert!(try_merge_global_pair(c_common, c_copy).is_none());

        // Single-entry `optimize_globals_inner` drops SYNC_NONE and fast-exits valid globals.
        let mut g_none = vec![Global { sync: [SYNC_NONE, SYNC_COPY], access: [ACCESS_NO_ACCESS, ACCESS_COPY_DEST] }];
        assert_eq!(optimize_globals_inner(&mut g_none), 1);
        assert!(g_none.is_empty());
        let mut g_one = vec![a];
        assert_eq!(optimize_globals_inner(&mut g_one), 0);
        assert_eq!(g_one.len(), 1);

        // Equivalent buffer merge with covered consumer access.
        let ba = buf([SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING], [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS], 0x42);
        let bb = buf([SYNC_COPY, all_stages], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE], 0x42);
        let bm = try_merge_buffer_pair(ba, bb).expect("buffer shared equivalent consumer merges");
        assert_eq!(bm.sync, [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_ALL_SHADING]);
        assert_eq!(bm.access, [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS]);
    }

    #[test]
    fn optimize_globals_inner_preserves_unpaired_sync_split_alongside_full() {
        let split_begin = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS],
        };
        let split_end = Global {
            sync: [SYNC_SPLIT, SYNC_PIXEL_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let non_split = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };

        let mut mixed = vec![split_begin, FULL, non_split, FULL, split_end];
        assert_eq!(optimize_globals_inner(&mut mixed), 2);
        assert_eq!(mixed, vec![FULL, split_begin, split_end]);

        let mut full_only = vec![FULL, non_split, FULL];
        assert_eq!(optimize_globals_inner(&mut full_only), 2);
        assert_eq!(full_only, vec![FULL]);
    }

    #[test]
    fn narrow_textures_masked_isolates_special_entries_and_matches_slow_fast_reject() {
        // Index 0 is marked special (twin/aliased-zero); index 1 is an unrelated UNDEFINED->RT
        // discard, index 2 is SYNC_DRAW leaving RT, index 3 is SYNC_ALL_SHADING leaving DSV_WRITE
        // with combined DEPTH_STENCIL_WRITE | DEPTH_STENCIL_READ access.
        let mut t = vec![
            tex(
                [SYNC_ALL, SYNC_ALL],
                [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                0x10,
            ),
            tex(
                [SYNC_ALL, SYNC_ALL],
                [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                0x11,
            ),
            tex(
                [SYNC_DRAW, SYNC_ALL],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x12,
            ),
            tex(
                [SYNC_ALL_SHADING, SYNC_ALL],
                [ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ, ACCESS_SHADER_RESOURCE],
                [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE],
                0x13,
            ),
        ];
        let no_elide = [true, true, true, true];
        let n = narrow_textures_masked(&mut t, &no_elide, true, 1u64 << 0, false, 1u64 << 0, false, false);
        assert_eq!(n, 3);
        assert_eq!(t[0].sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(t[1].sync, [SYNC_ALL, SYNC_RENDER_TARGET]);
        assert_eq!(t[2].sync, [SYNC_RENDER_TARGET, SYNC_ALL]);
        assert_eq!(t[3].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);

        // Verify the Direct-list fast-reject never disagrees with `narrow_texture_side_slow`.
        let layouts = [
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_DIRECT_SHADER_RESOURCE,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_RENDER_TARGET,
            LAYOUT_DEPTH_STENCIL_WRITE,
            LAYOUT_DEPTH_STENCIL_READ,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_COPY_SOURCE,
            LAYOUT_COMPUTE_COPY_SOURCE,
            LAYOUT_COPY_DEST,
            LAYOUT_DIRECT_COPY_DEST,
            LAYOUT_COMPUTE_COPY_DEST,
            LAYOUT_COMPUTE_SHADER_RESOURCE,
            LAYOUT_COMPUTE_UNORDERED_ACCESS,
            LAYOUT_COMMON,
            LAYOUT_GENERIC_READ,
            LAYOUT_UNDEFINED,
        ];
        let syncs = [
            SYNC_NONE,
            SYNC_ALL,
            SYNC_DRAW,
            SYNC_ALL_SHADING,
            SYNC_NON_PIXEL_SHADING,
            SYNC_COMPUTE_SHADING,
            SYNC_PIXEL_SHADING,
            SYNC_RAYTRACING,
            SYNC_ALL_SHADING | SYNC_CLEAR_UAV,
            SYNC_ALL_SHADING | SYNC_COPY,
            SYNC_RENDER_TARGET,
            SYNC_DEPTH_STENCIL,
            SYNC_COPY,
            SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING,
        ];
        let accesses = [
            ACCESS_COMMON,
            ACCESS_NO_ACCESS,
            ACCESS_SHADER_RESOURCE,
            ACCESS_UNORDERED_ACCESS,
            ACCESS_RENDER_TARGET,
            ACCESS_DEPTH_STENCIL_WRITE,
            ACCESS_DEPTH_STENCIL_READ,
            ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ,
            ACCESS_COPY_SOURCE,
            ACCESS_COPY_DEST,
        ];
        for &l in &layouts {
            for &s in &syncs {
                for &a in &accesses {
                    for allow_common in [false, true] {
                        assert_eq!(
                            narrow_texture_side(l, s, a, allow_common, false),
                            if s == SYNC_NONE || s == SYNC_SPLIT || a == ACCESS_NO_ACCESS {
                                (s, a, false)
                            } else {
                                narrow_texture_side_slow(l, s, a, allow_common, false)
                            },
                            "mismatch for layout={l:#x} sync={s:#x} access={a:#x} allow_common={allow_common}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn render_graph_dag_hoists_splits_and_blocks_resource_subresource_byte_and_poolheap_hazards() {
        use super::super::discard_zero::pooled_exact_span;

        let span_a = pooled_exact_span(0xA000, 0, 4096);
        let span_a_overlap = pooled_exact_span(0xA000, 2048, 6144);
        let span_a_disjoint = pooled_exact_span(0xA000, 4096, 8192);
        let span_c1 = committed_span(0x100, 2, 1, WHOLE);

        // Exact ResourceDep conflict rules: same resource compares subresources/byte ranges;
        // distinct resources compare poolheap spans (unknown None fails closed).
        let mip0 = ResourceDep::texture(0x100, [0, 1, 0, 1, 0, 1], span_a);
        let mip1 = ResourceDep::texture(0x100, [1, 1, 0, 1, 0, 1], span_a);
        let whole_100 = ResourceDep::texture(0x100, WHOLE, span_a);
        let alias_overlap = ResourceDep::texture(0x200, WHOLE, span_a_overlap);
        let alias_disjoint = ResourceDep::texture(0x300, WHOLE, span_a_disjoint);
        let unknown_res = ResourceDep::texture(0x400, WHOLE, None);
        assert!(!mip0.conflicts_with(mip1));
        assert!(mip0.conflicts_with(whole_100));
        assert!(whole_100.conflicts_with(alias_overlap));
        assert!(!whole_100.conflicts_with(alias_disjoint));
        assert!(whole_100.conflicts_with(unknown_res));

        let buf_lo = ResourceDep::buffer(0x500, 0, 256, span_c1);
        let buf_hi = ResourceDep::buffer(0x500, 256, 256, span_c1);
        let buf_mid = ResourceDep::buffer(0x500, 128, 256, span_c1);
        let buf_all = ResourceDep::buffer(0x500, 0, u64::MAX, span_c1);
        assert!(!buf_lo.conflicts_with(buf_hi));
        assert!(buf_lo.conflicts_with(buf_mid));
        assert!(buf_lo.conflicts_with(buf_all));
        assert!(buf_all.range.covers(buf_lo.range));
        assert!(!buf_lo.range.covers(buf_all.range));

        // DAG scenario: Pass 0 (RenderPass writes 0x100 on heap A [0..4096)) ->
        // Pass 1 (ComputePass touches disjoint heap A [4096..8192)) ->
        // Pass 2 (RenderPass reads 0x100 as PS SRV). Should hoist Begin after Pass 0, End before Pass 2!
        let mut dag = RenderGraphDag::default();
        let p0 = dag.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Write }]);
        let _p1 = dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: alias_disjoint, kind: PassAccessKind::Write }]);
        let p2 = dag.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Read }]);
        let rt_to_ps = tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x100,
        );
        dag.add_barrier(p0, p2, rt_to_ps, span_a);
        let plan = dag.plan_split_hoists();
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].barrier_idx, 0);
        assert!(plan[0].hoisted);
        assert_eq!(plan[0].begin_after_pass, p0);
        assert_eq!(plan[0].end_before_pass, p2);
        assert_eq!(plan[0].begin.sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        let end = plan[0].end.expect("end split half");
        assert_eq!(end.sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(plan[0].begin.layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(plan[0].begin.layout, end.layout);
        assert_eq!(plan[0].begin.access, end.access);

        // Hazard blocking: overlapping poolheap span in intermediate pass MUST block hoisting!
        let mut dag_alias = RenderGraphDag::default();
        let a0 = dag_alias.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Write }]);
        let _a1 = dag_alias.add_pass(PassKind::ComputePass, &[PassAccess { dep: alias_overlap, kind: PassAccessKind::Write }]);
        let a2 = dag_alias.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Read }]);
        dag_alias.add_barrier(a0, a2, rt_to_ps, span_a);
        let plan_alias = dag_alias.plan_split_hoists();
        assert!(!plan_alias[0].hoisted);
        assert!(plan_alias[0].end.is_none());

        // Hazard blocking: intervening RenderPass (graphics work) or DiscardWrite MUST block hoisting!
        let mut dag_gfx = RenderGraphDag::default();
        let g0 = dag_gfx.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Write }]);
        let _g1 = dag_gfx.add_pass(PassKind::RenderPass, &[PassAccess { dep: alias_disjoint, kind: PassAccessKind::Write }]);
        let g2 = dag_gfx.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Read }]);
        dag_gfx.add_barrier(g0, g2, rt_to_ps, span_a);
        assert!(!dag_gfx.plan_split_hoists()[0].hoisted);

        let mut dag_rt = RenderGraphDag::default();
        let r0 = dag_rt.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Write }]);
        let _r1 = dag_rt.add_pass(PassKind::RayTracePass, &[PassAccess { dep: alias_disjoint, kind: PassAccessKind::Read }]);
        let r2 = dag_rt.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Read }]);
        dag_rt.add_barrier(r0, r2, rt_to_ps, span_a);
        assert!(!dag_rt.plan_split_hoists()[0].hoisted);

        let mut dag_disc = RenderGraphDag::default();
        let d0 = dag_disc.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Write }]);
        let _d1 = dag_disc.add_pass(PassKind::ComputePass, &[PassAccess { dep: alias_disjoint, kind: PassAccessKind::DiscardWrite }]);
        let d2 = dag_disc.add_pass(PassKind::RenderPass, &[PassAccess { dep: whole_100, kind: PassAccessKind::Read }]);
        dag_disc.add_barrier(d0, d2, rt_to_ps, span_a);
        assert!(!dag_disc.plan_split_hoists()[0].hoisted);
    }

    #[test]
    fn split_hoisting_normalizes_sync_all_and_preserves_gh14_direct_brackets() {
        use super::super::discard_zero::pooled_exact_span;

        let span_a = pooled_exact_span(0xA000, 0, 4096);
        let span_b = pooled_exact_span(0xA000, 4096, 8192);

        // SYNC_ALL combined with another bit on SyncBefore normalizes cleanly to pure SYNC_ALL;
        // SYNC_ALL on SyncAfter is rejected (includes compute/copy stages).
        let unnorm_before = tex(
            [SYNC_ALL | SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x100,
        );
        assert!(can_split_across(&unnorm_before, span_a, &[span_b], false, false));
        let (begin, end) = hoist_split_pair(unnorm_before);
        assert_eq!(begin.sync, [SYNC_ALL, SYNC_SPLIT]);
        assert_eq!(end.sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);

        let sync_all_after = tex(
            [SYNC_RENDER_TARGET, SYNC_ALL],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x100,
        );
        assert!(!can_split_across(&sync_all_after, span_a, &[span_b], false, false));

        // GH #14 direct-bracket invariant: async-compute -> direct transitions carrying
        // COMPUTE_QUEUE_* layouts or LAYOUT_UNDEFINED must NEVER be split before
        // `sanitize_direct_bracket_pair` remaps them.
        for compute_layout in [
            LAYOUT_COMPUTE_COMMON,
            LAYOUT_COMPUTE_GENERIC_READ,
            LAYOUT_COMPUTE_UNORDERED_ACCESS,
            LAYOUT_COMPUTE_SHADER_RESOURCE,
            LAYOUT_COMPUTE_COPY_SOURCE,
            LAYOUT_COMPUTE_COPY_DEST,
            LAYOUT_UNDEFINED,
        ] {
            let from_cmp = tex(
                [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [compute_layout, LAYOUT_SHADER_RESOURCE],
                0x100,
            );
            let to_cmp = tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, compute_layout],
                0x100,
            );
            assert!(
                !can_split_across(&from_cmp, span_a, &[span_b], false, false),
                "compute-queue/undef layout {compute_layout:#x} on before must stay unsplit (GH #14)"
            );
            assert!(
                !can_split_across(&to_cmp, span_a, &[span_b], false, false),
                "compute-queue/undef layout {compute_layout:#x} on after must stay unsplit (GH #14)"
            );
        }

        // Live `hoist_split_textures_for_dispatch` respects exact poolheap spans and
        // blocks overlapping aliases while hoisting disjoint siblings in the same slab.
        let mut texs = [
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x100,
            ),
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x200,
            ),
            tex(
                [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0x300,
            ),
        ];
        // 0x100 ([0..4096)) overlaps 0x300 ([2048..6144)) -> 0x100 MUST NOT split!
        // 0x200 ([8192..12288)) is disjoint from both -> 0x200 hoists cleanly!
        let spans = [
            (0x100usize, pooled_exact_span(0xA000, 0, 4096)),
            (0x200usize, pooled_exact_span(0xA000, 8192, 12288)),
            (0x300usize, pooled_exact_span(0xA000, 2048, 6144)),
        ];
        let mut split_texs = Vec::new();
        let mut split_spans = Vec::new();
        let mut bloom = 0u64;
        let hoisted = hoist_split_textures_for_dispatch(
            &[],
            &mut texs,
            &spans,
            &[],
            &[],
            &[],
            false,
            &mut split_texs,
            &mut split_spans,
            &mut bloom,
            |p| 1u64 << ((p as usize >> 8) & 63),
        );
        assert_eq!(hoisted, 1);
        assert_eq!(texs[0].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING], "aliased 0x100 stays atomic");
        assert_eq!(texs[1].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT], "disjoint 0x200 hoisted");
        assert_eq!(split_texs.len(), 1);
        assert_eq!(split_texs[0].resource as usize, 0x200);
        assert_eq!(split_texs[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(split_spans, vec![pooled_exact_span(0xA000, 8192, 12288)]);
    }

    #[test]
    fn hoist_split_discard_blocks_only_aliasing_or_unknown_siblings() {
        use super::super::discard_zero::pooled_exact_span;

        let span_a = pooled_exact_span(0xA000, 0, 4096);
        let span_b_disjoint = pooled_exact_span(0xA000, 8192, 12288);
        let span_c_disjoint = pooled_exact_span(0xA000, 16384, 20480);
        let span_overlap = pooled_exact_span(0xA000, 2048, 6144);
        let bloom_fn = |p: *mut core::ffi::c_void| 1u64 << ((p as usize >> 8) & 63);

        let rt_to_ps = |res: usize| {
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                res,
            )
        };
        let mut discard_disjoint = tex(
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0x300,
        );
        discard_disjoint.flags = 1;

        // 1. Disjoint discard/flag sibling in the same batch AND disjoint LAYOUT_UNDEFINED
        //    in `intervening_textures` do NOT block hoisting of non-aliasing `0x100`.
        let mut batch = [rt_to_ps(0x100), discard_disjoint];
        let batch_spans = [(0x100usize, span_a), (0x300usize, span_b_disjoint)];
        let intervening_undef = [tex(
            [SYNC_NONE, SYNC_COMPUTE_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            0x400,
        )];
        let intervening_spans = [(0x400usize, span_c_disjoint)];
        let mut split_texs = Vec::new();
        let mut split_spans = Vec::new();
        let mut bloom = 0u64;
        let hoisted = hoist_split_textures_for_dispatch(
            &[],
            &mut batch,
            &batch_spans,
            &[],
            &intervening_undef,
            &intervening_spans,
            false,
            &mut split_texs,
            &mut split_spans,
            &mut bloom,
            bloom_fn,
        );
        assert_eq!(hoisted, 1);
        assert_eq!(batch[0].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(batch[1].flags, 1);
        assert_eq!(split_texs.len(), 1);
        assert_eq!(split_texs[0].resource as usize, 0x100);

        // 2. Discard sibling with `None` span fails closed and blocks `0x100`.
        let mut batch_none = [rt_to_ps(0x100), discard_disjoint];
        let spans_none = [(0x100usize, span_a), (0x300usize, None)];
        split_texs.clear();
        split_spans.clear();
        assert_eq!(
            hoist_split_textures_for_dispatch(
                &[],
                &mut batch_none,
                &spans_none,
                &[],
                &[],
                &[],
                false,
                &mut split_texs,
                &mut split_spans,
                &mut bloom,
                bloom_fn,
            ),
            0
        );
        assert_eq!(batch_none[0].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);

        // 3. Discard sibling with overlapping span blocks `0x100`, while disjoint `0x200` hoists.
        let mut batch_ov = [rt_to_ps(0x100), rt_to_ps(0x200), discard_disjoint];
        let spans_ov = [
            (0x100usize, span_a),
            (0x200usize, span_c_disjoint),
            (0x300usize, span_overlap),
        ];
        split_texs.clear();
        split_spans.clear();
        assert_eq!(
            hoist_split_textures_for_dispatch(
                &[],
                &mut batch_ov,
                &spans_ov,
                &[],
                &[],
                &[],
                false,
                &mut split_texs,
                &mut split_spans,
                &mut bloom,
                bloom_fn,
            ),
            1
        );
        assert_eq!(batch_ov[0].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);
        assert_eq!(batch_ov[1].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);

        // 4. Discard on the SAME resource blocks even with disjoint subresources.
        let mut cand_mip0 = rt_to_ps(0x100);
        cand_mip0.sub = [0, 1, 0, 1, 0, 1];
        let mut same_res_discard_mip1 = tex(
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0x100,
        );
        same_res_discard_mip1.sub = [1, 1, 0, 1, 0, 1];
        same_res_discard_mip1.flags = 1;
        let mut batch_same = [cand_mip0, same_res_discard_mip1];
        let spans_same = [(0x100usize, span_a)];
        split_texs.clear();
        split_spans.clear();
        assert_eq!(
            hoist_split_textures_for_dispatch(
                &[],
                &mut batch_same,
                &spans_same,
                &[],
                &[],
                &[],
                false,
                &mut split_texs,
                &mut split_spans,
                &mut bloom,
                bloom_fn,
            ),
            0
        );

        // 5. Caller-supplied `intervening_has_discard = true` still blocks all candidates.
        let mut batch_global_disc = [rt_to_ps(0x100)];
        let spans_global_disc = [(0x100usize, span_a)];
        split_texs.clear();
        split_spans.clear();
        assert_eq!(
            hoist_split_textures_for_dispatch(
                &[],
                &mut batch_global_disc,
                &spans_global_disc,
                &[],
                &[],
                &[],
                true,
                &mut split_texs,
                &mut split_spans,
                &mut bloom,
                bloom_fn,
            ),
            0
        );
    }

    #[test]
    fn dag_full_rt_overwrite_liveness_proof_accepts_and_fails_closed() {
        use super::super::discard_zero::{Class, committed_span, pooled_exact_span};

        let rt_a = 0x1000usize;
        let rt_b = 0x2000usize;
        let span_a = pooled_exact_span(0xA000, 0, 8 * 1024 * 1024);
        let span_b_disjoint = pooled_exact_span(0xA000, 16 * 1024 * 1024, 24 * 1024 * 1024);
        let span_b_overlap = pooled_exact_span(0xA000, 4 * 1024 * 1024, 12 * 1024 * 1024);
        let dep_a = ResourceDep::texture(rt_a, WHOLE, span_a);
        let dep_b_disjoint = ResourceDep::texture(rt_b, WHOLE, span_b_disjoint);
        let dep_b_overlap = ResourceDep::texture(rt_b, WHOLE, span_b_overlap);
        let mip0 = [0, 1, 0, 1, 0, 1];
        let dep_a_mip0 = ResourceDep::texture(rt_a, mip0, span_a);
        let cls_a = Class {
            format: 26,
            extent: (2560, 1440, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };

        // 1. Valid fullscreen opaque overwrite after an unrelated disjoint pass -> ELIDABLE!
        let mut dag = RenderGraphDag::default();
        let p_acq = dag.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::DiscardWrite }]);
        let _p_mid = dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_b_disjoint, kind: PassAccessKind::Write }]);
        let p_ov = dag.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag.add_full_overwrite(p_ov, FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)));
        let _p_read = dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Read }]);
        assert!(dag.is_discard_elidable(p_acq, dep_a, 1, true));
        // MSAA (samples > 1) and non-zero clear colors fail closed even with a valid proof.
        assert!(!dag.is_discard_elidable(p_acq, dep_a, 4, true));
        assert!(!dag.is_discard_elidable(p_acq, dep_a, 1, false));
        // Unknown backing span fails closed.
        let dep_a_unknown = ResourceDep::texture(rt_a, WHOLE, None);
        assert!(!dag.is_discard_elidable(p_acq, dep_a_unknown, 1, true));

        // 2. Explicit title clear covering WHOLE also proves full overwrite (including subrange dep).
        let mut dag_clr = RenderGraphDag::default();
        let p0 = dag_clr.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a_mip0, kind: PassAccessKind::DiscardWrite }]);
        let p1 = dag_clr.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag_clr.add_full_overwrite(p1, FullOverwriteProof::title_clear(rt_a, WHOLE, (2560, 1440)));
        assert!(dag_clr.is_discard_elidable(p0, dep_a_mip0, 1, true));

        // 3. Partial proof flags (scissor, blend/mask, depth-reject, shader discard, non-fullscreen,
        // MSAA, dual-plane partial coverage, partial load) all fail closed!
        let bad_proofs = [
            FullOverwriteProof { full_viewport_scissor: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            FullOverwriteProof { opaque_all_channels: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            FullOverwriteProof { no_depth_stencil_reject: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            FullOverwriteProof { no_shader_discard: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            FullOverwriteProof { fullscreen_or_title_clear: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            FullOverwriteProof { single_sample: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            FullOverwriteProof { full_plane_coverage: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            FullOverwriteProof { no_partial_load: false, ..FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)) },
            // Subresource proof covers only mip0, NOT WHOLE!
            FullOverwriteProof::fullscreen_opaque(rt_a, mip0, (2560, 1440)),
        ];
        for bad in bad_proofs {
            let mut d = RenderGraphDag::default();
            let a = d.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::DiscardWrite }]);
            let w = d.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
            d.add_full_overwrite(w, bad);
            assert!(!d.is_discard_elidable(a, dep_a, 1, true), "bad proof {bad:?} must fail closed");
        }

        // 4. Intervening read on `rt_a` before overwrite -> fails closed!
        let mut dag_read = RenderGraphDag::default();
        let a = dag_read.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::DiscardWrite }]);
        let _r = dag_read.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Read }]);
        let w = dag_read.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag_read.add_full_overwrite(w, FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)));
        assert!(!dag_read.is_discard_elidable(a, dep_a, 1, true));

        // 5. Same pass reads AND writes `rt_a` (e.g. blend/feedback) -> fails closed!
        let mut dag_rw = RenderGraphDag::default();
        let a = dag_rw.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::DiscardWrite }]);
        let rw = dag_rw.add_pass(
            PassKind::RenderPass,
            &[
                PassAccess { dep: dep_a, kind: PassAccessKind::Read },
                PassAccess { dep: dep_a, kind: PassAccessKind::Write },
            ],
        );
        dag_rw.add_full_overwrite(rw, FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)));
        assert!(!dag_rw.is_discard_elidable(a, dep_a, 1, true));

        // 6. Overlapping poolheap alias touched between acquire and overwrite -> fails closed!
        let mut dag_alias = RenderGraphDag::default();
        let a = dag_alias.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::DiscardWrite }]);
        let _al = dag_alias.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_b_overlap, kind: PassAccessKind::Write }]);
        let w = dag_alias.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag_alias.add_full_overwrite(w, FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)));
        assert!(!dag_alias.is_discard_elidable(a, dep_a, 1, true));

        // 7. Partial write pass runs BEFORE full overwrite -> fails closed!
        let mut dag_partial = RenderGraphDag::default();
        let a = dag_partial.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::DiscardWrite }]);
        let _partial = dag_partial.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        let w = dag_partial.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag_partial.add_full_overwrite(w, FullOverwriteProof::fullscreen_opaque(rt_a, WHOLE, (2560, 1440)));
        assert!(!dag_partial.is_discard_elidable(a, dep_a, 1, true));

        // 8. Escaping end of DAG without full overwrite -> fails closed!
        let mut dag_esc = RenderGraphDag::default();
        let a = dag_esc.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_a, kind: PassAccessKind::DiscardWrite }]);
        let _mid = dag_esc.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_b_disjoint, kind: PassAccessKind::Write }]);
        assert!(!dag_esc.is_discard_elidable(a, dep_a, 1, true));

        // 9. `evaluate_discard_elisions` updates the process-wide ledger cleanly (using a unique
        // synthetic test class so it never interferes with other tests).
        let unique_cls = Class {
            format: 0xDEAD_BEEF,
            extent: (1280, 720, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };
        let dep_c = ResourceDep::texture(0x3000, WHOLE, committed_span(0x3000, 1, 1, WHOLE));
        let mut dag_eval = RenderGraphDag::default();
        let p_c0 = dag_eval.add_pass(PassKind::BarrierPass, &[PassAccess { dep: dep_c, kind: PassAccessKind::DiscardWrite }]);
        let p_c1 = dag_eval.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_c, kind: PassAccessKind::Write }]);
        dag_eval.add_full_overwrite(p_c1, FullOverwriteProof::fullscreen_opaque(0x3000, WHOLE, (1280, 720)));
        let acq = DiscardAcquisition {
            acq_pass: p_c0,
            dep: dep_c,
            class: unique_cls,
            samples: 1,
            clear_color_is_zero: true,
        };
        for _ in 0..super::super::discard_zero::DAG_PROOF_CONFIRM_COUNT {
            assert_eq!(dag_eval.evaluate_discard_elisions(&[acq]), 1);
        }
        assert!(super::super::discard_zero::is_dag_proven_overwrite(&unique_cls));
        // One failing evaluation (escaping DAG) permanently taints `unique_cls`!
        let acq_esc = DiscardAcquisition { acq_pass: p_acq, dep: dep_a, class: unique_cls, samples: 1, clear_color_is_zero: true };
        assert_eq!(dag_esc.evaluate_discard_elisions(&[acq_esc]), 0);
        assert!(!super::super::discard_zero::is_dag_proven_overwrite(&unique_cls));
        assert_ne!(cls_a, unique_cls);
    }

    #[test]
    fn record_batches_apply_split_hoists_emits_pairs_and_blocks_hazards() {
        use super::super::discard_zero::pooled_exact_span;

        let span_of = |res: *mut core::ffi::c_void| -> Span {
            match res as usize {
                0x100 => pooled_exact_span(0xB000, 0, 4096),
                0x200 => pooled_exact_span(0xB000, 8192, 12288),
                0x300 => pooled_exact_span(0xB000, 16384, 20480),
                0x400 => pooled_exact_span(0xB000, 18432, 22528), // overlaps 0x300!
                0x500 => pooled_exact_span(0xB000, 32768, 36864),
                _ => None,
            }
        };
        let rt_to_ps = |res: usize| {
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                res,
            )
        };
        let make_scratch = |items: Vec<OwnedBatch>| {
            let len = items.len();
            RecordBatchesScratch { merged: items, merged_len: len, ..Default::default() }
        };

        // 1. Disjoint 3-batch sequence (`>= 2` merged batches, V7-E2): both 0x200 (batch 1)
        //    and 0x300 (batch 2) hoist their Begin into batch 0 while keeping matching Ends.
        let mut s = make_scratch(vec![
            OwnedBatch { textures: vec![rt_to_ps(0x100)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x200)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x300)], ..Default::default() },
        ]);
        let (hoisted, blocked) = apply_split_hoists_with(&mut s, span_of);
        assert_eq!(hoisted, 2);
        assert_eq!(blocked, 0);
        assert_eq!(s.merged[0].textures.len(), 3);
        assert_eq!(s.merged[0].textures[1].resource as usize, 0x200);
        assert_eq!(s.merged[0].textures[1].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(s.merged[0].textures[2].resource as usize, 0x300);
        assert_eq!(s.merged[0].textures[2].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(s.merged[1].textures[0].resource as usize, 0x200);
        assert_eq!(s.merged[1].textures[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(s.merged[2].textures[0].resource as usize, 0x300);
        assert_eq!(s.merged[2].textures[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(s.merged[0].textures[2].layout, s.merged[2].textures[0].layout);
        assert_eq!(s.merged[0].textures[2].access, s.merged[2].textures[0].access);
        assert_eq!(s.merged[0].textures[2].flags, 0);
        assert_eq!(s.merged[2].textures[0].flags, 0);

        // 1b. Dedicated 2-batch hoist: Begin(0x200) moves into batch 0; End(0x200) stays in batch 1.
        let mut s_two = make_scratch(vec![
            OwnedBatch { textures: vec![rt_to_ps(0x100)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x200)], ..Default::default() },
        ]);
        let (h2, b2) = apply_split_hoists_with(&mut s_two, span_of);
        assert_eq!((h2, b2), (1, 0));
        assert_eq!(s_two.merged[0].textures[1].sync, [SYNC_RENDER_TARGET, SYNC_SPLIT]);
        assert_eq!(s_two.merged[1].textures[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert!(split_pair_legal(s_two.merged[0].textures[1], s_two.merged[1].textures[0]));

        // 2. Global barrier in intermediate batch blocks hoisting completely.
        let mut s_global = make_scratch(vec![
            OwnedBatch { textures: vec![rt_to_ps(0x100)], ..Default::default() },
            OwnedBatch { globals: vec![FULL], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x300)], ..Default::default() },
        ]);
        let (h_g, b_g) = apply_split_hoists_with(&mut s_global, span_of);
        assert_eq!(h_g, 0);
        assert!(b_g > 0);
        assert_eq!(s_global.merged[0].textures.len(), 1);
        assert_eq!(s_global.merged[2].textures[0].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);

        // 3. Overlapping alias span (0x400 overlaps 0x300) in middle batch blocks 0x300;
        //    0x400 itself is disjoint from 0x100 so it hoists cleanly across batch 0..1.
        let mut s_alias = make_scratch(vec![
            OwnedBatch { textures: vec![rt_to_ps(0x100)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x400)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x300)], ..Default::default() },
        ]);
        let (h_a, b_a) = apply_split_hoists_with(&mut s_alias, span_of);
        assert_eq!(h_a, 1);
        assert!(b_a > 0);
        assert_eq!(s_alias.merged[0].textures[1].resource as usize, 0x400);
        assert_eq!(s_alias.merged[1].textures[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(s_alias.merged[2].textures[0].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);

        // 4. Duplicate overlapping entry for 0x300 in consumer batch blocks both 0x300
        //    entries while disjoint 0x200 hoists cleanly into batch 0.
        let mut s_dup = make_scratch(vec![
            OwnedBatch { textures: vec![rt_to_ps(0x100)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x200)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x300), rt_to_ps(0x300)], ..Default::default() },
        ]);
        let (h_d, b_d) = apply_split_hoists_with(&mut s_dup, span_of);
        assert_eq!(h_d, 1);
        assert!(b_d >= 2);
        assert_eq!(s_dup.merged[0].textures[1].resource as usize, 0x200);
        assert_eq!(s_dup.merged[2].textures[0].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);
        assert_eq!(s_dup.merged[2].textures[1].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);

        // 5. Four-batch sequence where 0x400 aliases 0x300: 0x200 and 0x300 hoist cleanly
        //    while 0x400 is blocked (zero illegal overlapping split transitions).
        let mut s_four = make_scratch(vec![
            OwnedBatch { textures: vec![rt_to_ps(0x100)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x200)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x300)], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x400)], ..Default::default() },
        ]);
        let (h_f, b_f) = apply_split_hoists_with(&mut s_four, span_of);
        assert_eq!(h_f, 2);
        assert!(b_f >= 1);
        assert_eq!(s_four.merged[0].textures[1].resource as usize, 0x200);
        assert_eq!(s_four.merged[0].textures[2].resource as usize, 0x300);
        assert_eq!(s_four.merged[2].textures[0].sync, [SYNC_SPLIT, SYNC_PIXEL_SHADING]);
        assert_eq!(s_four.merged[3].textures[0].sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);

        // 6. Discard with unknown span in intermediate batch blocks hoisting fail-closed.
        let mut disc = rt_to_ps(0x999);
        disc.flags = 1;
        let mut s_disc = make_scratch(vec![
            OwnedBatch { textures: vec![rt_to_ps(0x100)], ..Default::default() },
            OwnedBatch { textures: vec![disc], ..Default::default() },
            OwnedBatch { textures: vec![rt_to_ps(0x500)], ..Default::default() },
        ]);
        let (h_dc, _) = apply_split_hoists_with(&mut s_disc, span_of);
        assert_eq!(h_dc, 0);
        assert_eq!(s_disc.merged[0].textures.len(), 1);
    }

    #[test]
    fn full_overwrite_proof_validators_reject_partial_masked_and_blended_writes() {
        let rt = 0x4000usize;
        let extent = (1920, 1080);
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, true, false, 0xF, true, true, true).is_some());
        // Partial viewport/scissor, blend enabled, masked write mask, DS reject, discard, non-fullscreen, null, zero extent.
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, false, false, 0xF, true, true, true).is_none());
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, true, true, 0xF, true, true, true).is_none());
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, true, false, 0x7, true, true, true).is_none());
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, true, false, 0x0, true, true, true).is_none());
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, true, false, 0xF, false, true, true).is_none());
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, true, false, 0xF, true, false, true).is_none());
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, extent, true, false, 0xF, true, true, false).is_none());
        assert!(FullOverwriteProof::from_draw_state(0, WHOLE, extent, true, false, 0xF, true, true, true).is_none());
        assert!(FullOverwriteProof::from_draw_state(rt, WHOLE, (0, 1080), true, false, 0xF, true, true, true).is_none());

        assert!(FullOverwriteProof::from_clear_rects(rt, WHOLE, extent, 0, false, true).is_some());
        assert!(FullOverwriteProof::from_clear_rects(rt, WHOLE, extent, 1, true, true).is_some());
        assert!(FullOverwriteProof::from_clear_rects(rt, WHOLE, extent, 1, false, true).is_none());
        assert!(FullOverwriteProof::from_clear_rects(rt, WHOLE, extent, 0, false, false).is_none());
        assert!(FullOverwriteProof::from_clear_rects(0, WHOLE, extent, 0, false, true).is_none());

        // Opt-in gate stays default OFF when `LARP_DAG_OVERWRITE_ELIDE` is unset.
        if std::env::var_os("LARP_DAG_OVERWRITE_ELIDE").is_none() {
            let dag = RenderGraphDag::default();
            assert_eq!(dag.try_evaluate_discard_elisions(&[]), 0);
        }

        // Ampere DCC/HiZ fail-closed checks: MSAA, depth+stencil partial plane, partial load.
        assert!(FullOverwriteProof::from_rt_overwrite_candidate(rt, 28, WHOLE, extent, 1, true, false, 0xF, true, true, true, true).is_some());
        assert!(FullOverwriteProof::from_rt_overwrite_candidate(rt, 28, WHOLE, extent, 4, true, false, 0xF, true, true, true, true).is_none()); // MSAA
        assert!(FullOverwriteProof::from_rt_overwrite_candidate(rt, 45, [0, 1, 0, 1, 0, 1], extent, 1, true, false, 0xF, true, true, true, true).is_none()); // D24S8 depth-only plane
        assert!(FullOverwriteProof::from_rt_overwrite_candidate(rt, 45, [0, 1, 0, 1, 0, 2], extent, 1, true, false, 0xF, true, true, true, true).is_some()); // D24S8 both planes
        assert!(FullOverwriteProof::from_rt_overwrite_candidate(rt, 28, WHOLE, extent, 1, true, false, 0xF, true, true, true, false).is_none()); // partial load
        assert!(FullOverwriteProof::from_clear_rects_checked(rt, 45, [0, 1, 0, 1, 1, 1], extent, 1, 0, false, true, true).is_none()); // stencil-only clear
        assert!(FullOverwriteProof::from_clear_rects_checked(rt, 28, WHOLE, extent, 4, 0, false, true, true).is_none()); // MSAA clear
    }

    #[test]
    fn discard_overwrite_tracker_proves_full_overwrite_and_taints_on_read_or_partial_plane() {
        use super::super::discard_zero::{Class, DAG_PROOF_CONFIRM_COUNT, committed_span, is_dag_proven_overwrite};

        let cls_ok = Class {
            format: 0xCAFE_0001,
            extent: (1920, 1080, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };
        let cls_rd = Class { format: 0xCAFE_0002, ..cls_ok };
        let dep_ok = ResourceDep::texture(0x6100, WHOLE, committed_span(0x6100, 1, 1, WHOLE));
        let dep_rd = ResourceDep::texture(0x6200, WHOLE, committed_span(0x6200, 1, 1, WHOLE));

        let mut tracker = DiscardOverwriteTracker::default();
        let proof = FullOverwriteProof::from_clear_rects_checked(
            0x6100, 28, WHOLE, (1920, 1080), 1, 0, false, true, true,
        )
        .unwrap();
        for _ in 0..DAG_PROOF_CONFIRM_COUNT {
            tracker.note_acquisition(dep_ok, cls_ok, 1, true, true);
            assert_eq!(tracker.apply_proof(proof), 1);
        }
        assert!(is_dag_proven_overwrite(&cls_ok));

        // Partial depth+stencil plane acquisition fails closed even with a proof!
        let cls_ds = Class { format: 0xCAFE_0003, ..cls_ok };
        let dep_ds = ResourceDep::texture(0x6300, [0, 1, 0, 1, 0, 1], committed_span(0x6300, 1, 1, [0, 1, 0, 1, 0, 1]));
        let proof_ds = FullOverwriteProof::title_clear(0x6300, [0, 1, 0, 1, 0, 1], (1920, 1080));
        tracker.note_acquisition(dep_ds, cls_ds, 1, true, false);
        assert_eq!(tracker.apply_proof(proof_ds), 0);
        assert!(!is_dag_proven_overwrite(&cls_ds));

        // Intervening read transition before proof permanently taints `cls_rd`.
        tracker.note_acquisition(dep_rd, cls_rd, 1, true, true);
        let read_tex = tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0x6200,
        );
        tracker.observe_barriers(&[read_tex], &[(0x6200, committed_span(0x6200, 1, 1, WHOLE))]);
        assert!(tracker.pending.is_empty());
        assert!(!is_dag_proven_overwrite(&cls_rd));

        // Intra-list isolation regression (V6-E2): Pass B acquires recycled ptr `0x6400`
        // without clearing and closes its list; Pass A clearing `0x6400` on a separate
        // list MUST NOT prove `cls_iso`!
        let cls_iso = Class { format: 0xCAFE_0004, ..cls_ok };
        let dep_iso = ResourceDep::texture(0x6400, WHOLE, committed_span(0x6400, 1, 1, WHOLE));
        let proof_iso = FullOverwriteProof::from_clear_rects_checked(
            0x6400, 28, WHOLE, (1920, 1080), 1, 0, false, true, true,
        )
        .unwrap();
        let mut list_b = DiscardOverwriteTracker::default();
        let mut list_a = DiscardOverwriteTracker::default();
        list_b.note_acquisition(dep_iso, cls_iso, 1, true, true);
        assert_eq!(list_a.apply_proof(proof_iso), 0, "other list's clear must not prove list_b");
        list_b.taint_all(); // draw / dispatch / close barrier on list_b
        assert!(!is_dag_proven_overwrite(&cls_iso));
        for _ in 0..DAG_PROOF_CONFIRM_COUNT {
            list_a.note_acquisition(dep_iso, cls_iso, 1, true, true);
            assert_eq!(list_a.apply_proof(proof_iso), 0, "tainted class must never prove");
        }
        assert!(!is_dag_proven_overwrite(&cls_iso));

        // Selective per-resource taint leaves disjoint pending RTs provable.
        let cls_r1 = Class { format: 0xCAFE_0005, ..cls_ok };
        let cls_r2 = Class { format: 0xCAFE_0006, ..cls_ok };
        let dep_r1 = ResourceDep::texture(0x6500, WHOLE, committed_span(0x6500, 1, 1, WHOLE));
        let dep_r2 = ResourceDep::texture(0x6600, WHOLE, committed_span(0x6600, 1, 1, WHOLE));
        let proof_r2 = FullOverwriteProof::from_clear_rects_checked(
            0x6600, 28, WHOLE, (1920, 1080), 1, 0, false, true, true,
        )
        .unwrap();
        let mut list_multi = DiscardOverwriteTracker::default();
        for _ in 0..DAG_PROOF_CONFIRM_COUNT {
            list_multi.note_acquisition(dep_r1, cls_r1, 1, true, true);
            list_multi.note_acquisition(dep_r2, cls_r2, 1, true, true);
            list_multi.taint_resource(0x6500, None);
            assert_eq!(list_multi.apply_proof(proof_r2), 1);
        }
        assert!(!is_dag_proven_overwrite(&cls_r1));
        assert!(is_dag_proven_overwrite(&cls_r2));

        // A second discard barrier on the same pending resource taints the first discard.
        let cls_dup = Class { format: 0xCAFE_0007, ..cls_ok };
        let dep_dup = ResourceDep::texture(0x6700, WHOLE, committed_span(0x6700, 1, 1, WHOLE));
        let mut dup_tex = tex(
            [SYNC_NONE, SYNC_RENDER_TARGET],
            [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
            0x6700,
        );
        dup_tex.flags = 1;
        tracker.note_acquisition(dep_dup, cls_dup, 1, true, true);
        tracker.observe_barriers(&[dup_tex], &[(0x6700, committed_span(0x6700, 1, 1, WHOLE))]);
        assert!(tracker.pending.is_empty());
        assert!(!is_dag_proven_overwrite(&cls_dup));

        // Clearing an aliased sibling sharing backing bytes taints the overlapping pending RT.
        let cls_alias = Class { format: 0xCAFE_0008, ..cls_ok };
        let alias_span = super::super::discard_zero::pooled_exact_span(0xA000, 0, 4096);
        let sib_span = super::super::discard_zero::pooled_exact_span(0xA000, 2048, 6144);
        let dep_alias = ResourceDep::texture(0x6800, WHOLE, alias_span);
        let proof_sib = FullOverwriteProof::from_clear_rects_checked(
            0x6900, 28, WHOLE, (1920, 1080), 1, 0, false, true, true,
        )
        .unwrap();
        tracker.note_acquisition(dep_alias, cls_alias, 1, true, true);
        assert_eq!(tracker.apply_proof_with_span(proof_sib, sib_span), 0);
        assert!(tracker.pending.is_empty());
        assert!(!is_dag_proven_overwrite(&cls_alias));
    }

    #[test]
    fn cross_list_state_enables_committed_splits_narrows_sync_all_and_enforces_pair_legal() {
        use super::super::discard_zero::committed_span;

        let mut xstate = CrossListResourceState::default();
        let s_a = committed_span(0xA100, 1, 1, WHOLE);
        let s_b = committed_span(0xB200, 1, 1, WHOLE);
        let s_c = committed_span(0xC300, 1, 1, WHOLE);
        xstate.note_spans(10, &[(0xA100, s_a), (0xB200, s_b), (0xC300, s_c)]);

        // Frame-bounded cached span prevents cross-frame ABA reuse.
        assert_eq!(xstate.cached_span_of(10, 0xA100), s_a);
        assert_eq!(xstate.cached_span_of(11, 0xA100), s_a);
        assert_eq!(xstate.cached_span_of(12, 0xA100), None);

        // Read-only prior state (e.g. `SRV -> SRV` in `PIXEL_SHADING`) must NEVER
        // narrow cold `SYNC_ALL`, because an earlier non-pixel/compute/copy stage may
        // still be unsynchronized.
        let mut ro_prev = [tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xA100,
        )];
        let mut ro_next = [tex(
            [SYNC_ALL, SYNC_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0xA100,
        )];
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut ro_prev), 0);
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut ro_next), 0);
        assert_eq!(ro_next[0].sync[0], SYNC_ALL);

        // Mixed read+write prior state (`SRV | UAV`) also must NOT narrow `SYNC_ALL`.
        let mut mixed_prev = [tex(
            [SYNC_ALL, SYNC_COMPUTE_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS],
            [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS],
            0xD400,
        )];
        let mut mixed_next = [tex(
            [SYNC_ALL, SYNC_COPY],
            [ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_SOURCE],
            0xD400,
        )];
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut mixed_prev), 0);
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut mixed_next), 0);
        assert_eq!(mixed_next[0].sync[0], SYNC_ALL);

        // Exclusive-write prior state (`ACCESS_RENDER_TARGET`) DOES narrow cold
        // `SYNC_ALL` `sync[0]` when `(layout, access)` match and `pair_legal()` accepts.
        let mut t1 = [tex(
            [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0xA100,
        )];
        let mut t2 = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xA100,
        )];
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut t1), 0);
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut t2), 1);
        assert_eq!(t2[0].sync[0], SYNC_RENDER_TARGET);
        assert!(super::super::pair_legal(t2[0].sync[0], t2[0].access[0], t2[0].layout[0]));

        // Writable DSV (`DEPTH_STENCIL_WRITE | DEPTH_STENCIL_READ`) is single-producer
        // and narrows cleanly.
        let mut dsv_prev = [tex(
            [SYNC_ALL, SYNC_DEPTH_STENCIL],
            [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ],
            [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE],
            0xE500,
        )];
        let mut dsv_next = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ, ACCESS_SHADER_RESOURCE],
            [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE],
            0xE500,
        )];
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut dsv_prev), 0);
        assert_eq!(xstate.handoff_batch(10, false, true, &[], &mut dsv_next), 1);
        assert_eq!(dsv_next[0].sync[0], SYNC_DEPTH_STENCIL);
        assert!(super::super::pair_legal(dsv_next[0].sync[0], dsv_next[0].access[0], dsv_next[0].layout[0]));

        // Committed textures now split-hoist cleanly instead of blocking on `None`!
        let rt_to_ps = |res: usize| {
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                res,
            )
        };
        let mut scratch = RecordBatchesScratch {
            merged: vec![
                OwnedBatch { textures: vec![rt_to_ps(0xA100)], ..Default::default() },
                OwnedBatch { textures: vec![rt_to_ps(0xB200)], ..Default::default() },
                OwnedBatch { textures: vec![rt_to_ps(0xC300)], ..Default::default() },
            ],
            merged_len: 3,
            ..Default::default()
        };
        let (hoisted, blocked) = apply_split_hoists_with(&mut scratch, |r| xstate.cached_span_of(10, r as usize));
        assert_eq!(hoisted, 2);
        assert_eq!(blocked, 0);
        let begin = scratch.merged[0].textures[2];
        let end = scratch.merged[2].textures[0];
        assert!(split_pair_legal(begin, end));

        // Cross-batch / cross-list persistence invalidates cleanly on frame advance,
        // queue switch, epoch bump, resource destroy, and explicit SYNC_ALL global!
        let mut persist = CrossListResourceState::default();
        persist.note_spans(20, &[(0xA100, s_a)]);
        let mut p0 = [tex(
            [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0xA100,
        )];
        let mut p1 = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xA100,
        )];
        assert_eq!(persist.handoff_batch(20, false, true, &[], &mut p0), 0);
        // Same frame + queue persists across separate `handoff_batch` calls AND narrows concrete ACCESS_COMMON!
        assert_eq!(persist.handoff_batch(20, false, true, &[], &mut p1), 1);
        assert_eq!(p1[0].sync[0], SYNC_RENDER_TARGET);
        assert_eq!(p1[0].access[0], ACCESS_RENDER_TARGET);

        // Queue switch invalidates persisted state.
        let mut q0 = p0;
        assert_eq!(persist.handoff_batch(20, false, true, &[], &mut q0), 0);
        let mut q1 = [tex(
            [SYNC_ALL, SYNC_COMPUTE_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xA100,
        )];
        assert_eq!(persist.handoff_batch(20, true, true, &[], &mut q1), 0);
        assert_eq!(q1[0].sync[0], SYNC_ALL);

        // Frame advance invalidates persisted state.
        let mut f0 = p0;
        assert_eq!(persist.handoff_batch(20, false, true, &[], &mut f0), 0);
        let mut f1 = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xA100,
        )];
        assert_eq!(persist.handoff_batch(21, false, true, &[], &mut f1), 0);
        assert_eq!(f1[0].sync[0], SYNC_ALL);

        // Epoch bump & resource destruction invalidate cleanly.
        let mut e0 = p0;
        assert_eq!(persist.handoff_batch(21, false, true, &[], &mut e0), 0);
        persist.sync_epoch(persist.epoch.wrapping_add(1));
        let mut e1 = f1;
        assert_eq!(persist.handoff_batch(21, false, true, &[], &mut e1), 0);
        assert_eq!(persist.handoff_batch(21, false, true, &[], &mut e0), 0);
        persist.invalidate_resource(0xA100);
        assert_eq!(persist.handoff_batch(21, false, true, &[], &mut e1), 0);
        // Explicit global SYNC_ALL invalidates persisted state.
        let mut g0 = p0;
        assert_eq!(persist.handoff_batch(21, false, true, &[], &mut g0), 0);
        assert_eq!(persist.handoff_batch(21, false, true, &[FULL], &mut []), 0);
        assert_eq!(persist.handoff_batch(21, false, true, &[], &mut e1), 0);
        // Counter increment sanity check (never zero when narrowed).
        let before_c = C[C_RG_CROSS_LIST_NARROWED].load(Relaxed);
        count(C_RG_CROSS_LIST_NARROWED, 1);
        assert!(C[C_RG_CROSS_LIST_NARROWED].load(Relaxed) > before_c);

        // Illegal `(sync, access, layout)` pair is rejected by `split_pair_legal`.
        let bad = tex(
            [SYNC_COPY, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xC300,
        );
        let (b_bad, e_bad) = hoist_split_pair(bad);
        assert!(!split_pair_legal(b_bad, e_bad));

        // Inline `loom` observation seeds `CROSS_LIST_STATE` cleanly (RT/DSV/UAV),
        // per-resource `invalidate_resource_entries` clears ONLY the bracketed texture
        // (preserving unrelated resources AND committed spans!), and UAV persistence
        // retains stage-complete UAV sync instead of under-syncing to COMPUTE_SHADING.
        let mut inline_state = CrossListResourceState::default();
        inline_state.note_spans(30, &[(0xA100, s_a), (0xB200, s_b)]);
        let inline_texs = [
            tex(
                [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
                [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
                0xA100,
            ),
            tex(
                [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
                0xB200,
            ),
        ];
        inline_state.observe_inline_batch(30, false, false, &[], &inline_texs);
        // Bracket invalidation on 0xA100 drops ONLY 0xA100 entries while keeping 0xB200 + spans!
        inline_state.invalidate_resource_entries(0xA100);
        assert_eq!(inline_state.cached_span_of(30, 0xA100), s_a);
        let mut a_cold = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xA100,
        )];
        assert_eq!(inline_state.handoff_batch(30, false, true, &[], &mut a_cold), 0);
        assert_eq!(a_cold[0].sync[0], SYNC_ALL);
        let mut b_cold = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0xB200,
        )];
        assert_eq!(inline_state.handoff_batch(30, false, true, &[], &mut b_cold), 1);
        assert_eq!(b_cold[0].sync[0], SYNC_ALL_SHADING | SYNC_CLEAR_UAV);
        assert_eq!(b_cold[0].access[0], ACCESS_UNORDERED_ACCESS);

        // `RT/DSV -> SYNC_ALL_SHADING` splits ONLY when `allow_rt_dsv_all_shading = true`
        // (zero-draw `apply_split_hoists_with` / non-reading work), NEVER when `false`.
        let rt_to_all_shading = tex(
            [SYNC_RENDER_TARGET, SYNC_ALL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xB200,
        );
        assert!(!can_split_across(&rt_to_all_shading, s_b, &[s_a], false, false));
        assert!(can_split_across_with(&rt_to_all_shading, s_b, &[s_a], false, false, true));
        let (sb, se) = hoist_split_pair(rt_to_all_shading);
        assert!(split_pair_legal(sb, se));
        let mut scratch_all = RecordBatchesScratch {
            merged: vec![
                OwnedBatch { textures: vec![rt_to_ps(0xA100)], ..Default::default() },
                OwnedBatch { textures: vec![rt_to_all_shading], ..Default::default() },
            ],
            merged_len: 2,
            ..Default::default()
        };
        let (h_all, blk_all) =
            apply_split_hoists_with(&mut scratch_all, |r| xstate.cached_span_of(10, r as usize));
        assert_eq!((h_all, blk_all), (1, 0));
        assert!(split_pair_legal(
            scratch_all.merged[0].textures[1],
            scratch_all.merged[1].textures[0]
        ));

        // Inline `handoff_inline_batch` narrows `SYNC_ALL` / strictly-wider masks
        // without changing layouts, keeps unrelated textures alive across explicit-access
        // `SYNC_ALL` globals (buffer/RTAS/UAV-only), and rejects `ACCESS_NO_ACCESS`,
        // `SYNC_SPLIT`, cross-queue, and `rt_active` compute UAV without `SYNC_RAYTRACING`.
        let mut h_inline = CrossListResourceState::default();
        h_inline.note_spans(40, &[(0xA100, s_a), (0xB200, s_b)]);
        let mut seed_inline = [
            tex(
                [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
                [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
                0xA100,
            ),
            tex(
                [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
                0xB200,
            ),
        ];
        assert_eq!(h_inline.handoff_inline_batch(40, false, false, &[], &mut seed_inline), 0);
        // Explicit-access `SYNC_ALL` global touching only RTAS/UAV evicts 0xB200 while keeping 0xA100!
        let rtas_uav_global = Global {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_RTAS_WRITE | ACCESS_UNORDERED_ACCESS, ACCESS_RTAS_READ],
        };
        assert_eq!(h_inline.handoff_inline_batch(40, false, false, &[rtas_uav_global], &mut []), 0);
        let mut after_scoped = [
            tex(
                [SYNC_ALL, SYNC_PIXEL_SHADING],
                [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0xA100,
            ),
            tex(
                [SYNC_ALL, SYNC_PIXEL_SHADING],
                [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0xB200,
            ),
        ];
        assert_eq!(h_inline.handoff_inline_batch(40, false, false, &[], &mut after_scoped), 1);
        assert_eq!(after_scoped[0].sync[0], SYNC_RENDER_TARGET);
        assert_eq!(after_scoped[0].access[0], ACCESS_RENDER_TARGET);
        assert_eq!(after_scoped[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(after_scoped[1].sync[0], SYNC_ALL);
        // Never widen a narrower mask or touch `ACCESS_NO_ACCESS`.
        let mut c_seed = [tex(
            [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0xA100,
        )];
        assert_eq!(h_inline.handoff_inline_batch(40, false, false, &[], &mut c_seed), 0);
        let mut no_acc = [tex(
            [SYNC_ALL, SYNC_PIXEL_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xA100,
        )];
        assert_eq!(h_inline.handoff_inline_batch(40, false, false, &[], &mut no_acc), 0);
        assert_eq!(no_acc[0].sync[0], SYNC_ALL);
        // Compute UAV seeded with `rt_active = false` MUST NOT narrow when `rt_active = true`.
        let mut c_uav = CrossListResourceState::default();
        let mut cu0 = [tex(
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            0xB200,
        )];
        assert_eq!(c_uav.handoff_inline_batch(41, true, false, &[], &mut cu0), 0);
        let mut cu1 = [tex(
            [SYNC_ALL, SYNC_COMPUTE_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0xB200,
        )];
        assert_eq!(c_uav.handoff_inline_batch(41, true, true, &[], &mut cu1), 0);
        assert_eq!(cu1[0].sync[0], SYNC_ALL);
        // `RT -> GENERIC_READ (SRV | COPY_SOURCE, ALL_SHADING | COPY)` splits ONLY when `allow_rt_dsv_all_shading = true`.
        let rt_gen_copy = tex(
            [SYNC_RENDER_TARGET, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
            0xB200,
        );
        assert!(!split_after_allowed(&rt_gen_copy, false));
        assert!(split_after_allowed(&rt_gen_copy, true));
        let (gb, ge) = hoist_split_pair(rt_gen_copy);
        assert!(split_pair_legal(gb, ge));
        // `SYNC_COPY` on `LAYOUT_SHADER_RESOURCE` or without `ACCESS_COPY_SOURCE` is rejected.
        let rt_srv_copy = tex(
            [SYNC_RENDER_TARGET, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xB200,
        );
        assert!(!split_after_allowed(&rt_srv_copy, true));
        let rt_gen_nocopy = tex(
            [SYNC_RENDER_TARGET, SYNC_ALL_SHADING | SYNC_COPY],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ],
            0xB200,
        );
        assert!(!split_after_allowed(&rt_gen_nocopy, true));

        // Scoped `sync_wait_flags` global (`[CS, ALL], [UAV, COMMON]`) evicts ONLY UAV entries,
        // preserving unrelated RT/DSW/COPY_DEST producers; `LAYOUT_UNDEFINED -> RT/UAV`
        // acquisitions seed outgoing state so subsequent cold `SYNC_ALL` narrows cleanly.
        let mut sw = CrossListResourceState::default();
        let mut acq = [
            tex(
                [SYNC_NONE, SYNC_RENDER_TARGET],
                [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                0xA100,
            ),
            Texture {
                sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
                access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
                resource: 0xB200 as *mut _,
                sub: WHOLE,
                flags: 1,
            },
        ];
        assert_eq!(sw.handoff_inline_batch(50, false, false, &[], &mut acq), 0);
        let cs_partial_flush = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
        };
        assert_eq!(sw.handoff_inline_batch(50, false, false, &[cs_partial_flush], &mut []), 0);
        let mut post_sw = [
            tex(
                [SYNC_ALL, SYNC_PIXEL_SHADING],
                [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0xA100,
            ),
            tex(
                [SYNC_ALL, SYNC_PIXEL_SHADING],
                [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
                [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
                0xB200,
            ),
        ];
        assert_eq!(sw.handoff_inline_batch(50, false, false, &[], &mut post_sw), 1);
        assert_eq!(post_sw[0].sync[0], SYNC_RENDER_TARGET);
        assert_eq!(post_sw[0].access[0], ACCESS_RENDER_TARGET);
        assert_eq!(post_sw[1].sync[0], SYNC_ALL);
        // `RT/DSW -> COPY_SOURCE / COPY_DEST` split allowed ONLY when `allow_rt_dsv_all_shading = true`.
        let rt_copy_dst = tex(
            [SYNC_RENDER_TARGET, SYNC_COPY],
            [ACCESS_RENDER_TARGET, ACCESS_COPY_DEST],
            [LAYOUT_RENDER_TARGET, LAYOUT_COPY_DEST],
            0xA100,
        );
        let dsv_copy_src = tex(
            [SYNC_DEPTH_STENCIL, SYNC_COPY],
            [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COPY_SOURCE],
            [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COPY_SOURCE],
            0xC300,
        );
        assert!(!split_after_allowed(&rt_copy_dst, false));
        assert!(split_after_allowed(&rt_copy_dst, true));
        let (cb, ce) = hoist_split_pair(rt_copy_dst);
        assert!(split_pair_legal(cb, ce));
        assert!(!split_after_allowed(&dsv_copy_src, false));
        assert!(split_after_allowed(&dsv_copy_src, true));
        let (db, de) = hoist_split_pair(dsv_copy_src);
        assert!(split_pair_legal(db, de));
    }

    #[test]
    fn chained_all_shading_rt_copy_dest_folds_and_preserves_pixel_shading() {
        // 1. `ALL_SHADING -> RT` + `RT -> COPY_DEST` (both `LAYOUT_SHADER_RESOURCE` and
        //    `LAYOUT_GENERIC_READ`/`LAYOUT_DIRECT_GENERIC_READ`) collapses to `ALL_SHADING -> COPY_DEST`.
        for srv_layout in [LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ, LAYOUT_DIRECT_GENERIC_READ] {
            let mut batch = vec![
                tex(
                    [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
                    [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
                    [srv_layout, LAYOUT_RENDER_TARGET],
                    0x7520,
                ),
                tex(
                    [SYNC_RENDER_TARGET, SYNC_COPY],
                    [ACCESS_RENDER_TARGET, ACCESS_COPY_DEST],
                    [LAYOUT_RENDER_TARGET, LAYOUT_COPY_DEST],
                    0x7520,
                ),
            ];
            let stats = optimize_batch(&mut Vec::new(), &mut Vec::new(), &mut batch, false);
            assert_eq!(stats.textures_reduced, 1);
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].layout, [srv_layout, LAYOUT_COPY_DEST]);
            assert_eq!(batch[0].sync, [SYNC_ALL_SHADING, SYNC_COPY]);
            assert_eq!(batch[0].access, [ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST]);
            assert!(super::super::pair_legal(batch[0].sync[0], batch[0].access[0], batch[0].layout[0]));
            assert!(super::super::pair_legal(batch[0].sync[1], batch[0].access[1], batch[0].layout[1]));
        }

        // 2. Refuse unsafe `DISCARD`, `LAYOUT_COMMON` endpoint/bridge, `SYNC_SPLIT`,
        //    `ACCESS_NO_ACCESS`, and subresource-mismatch chains.
        let rt_to_copy = tex(
            [SYNC_RENDER_TARGET, SYNC_COPY],
            [ACCESS_RENDER_TARGET, ACCESS_COPY_DEST],
            [LAYOUT_RENDER_TARGET, LAYOUT_COPY_DEST],
            0x7521,
        );
        let discard_prev = Texture {
            sync: [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            resource: 0x7521 as *mut _,
            sub: WHOLE,
            flags: 1,
        };
        let common_prev = tex(
            [SYNC_ALL, SYNC_RENDER_TARGET],
            [ACCESS_COMMON, ACCESS_RENDER_TARGET],
            [LAYOUT_COMMON, LAYOUT_RENDER_TARGET],
            0x7521,
        );
        let sub_prev = tex_sub(
            [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0x7521,
            [0, 1, 0, 1, 0, 1],
        );
        let split_prev = tex(
            [SYNC_ALL_SHADING, SYNC_SPLIT],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0x7521,
        );
        let no_acc_prev = tex(
            [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
            [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            0x7521,
        );
        let wider_mid_next = tex(
            [SYNC_ALL, SYNC_COPY],
            [ACCESS_RENDER_TARGET, ACCESS_COPY_DEST],
            [LAYOUT_RENDER_TARGET, LAYOUT_COPY_DEST],
            0x7521,
        );
        let gr_prev = tex(
            [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET],
            0x7521,
        );
        assert!(try_merge_texture_pair(discard_prev, rt_to_copy).is_none());
        assert!(try_merge_texture_pair(common_prev, rt_to_copy).is_none());
        assert!(try_merge_texture_pair(sub_prev, rt_to_copy).is_none());
        assert!(try_merge_texture_pair(split_prev, rt_to_copy).is_none());
        assert!(try_merge_texture_pair(no_acc_prev, rt_to_copy).is_none());
        assert!(try_merge_texture_pair(gr_prev, wider_mid_next).is_none());

        // 3. `fold_chained_textures_masked` collapses non-`no_elide` chains even on
        //    `has_side_effects` batches while keeping `no_elide` siblings untouched.
        let mut mixed = vec![
            tex(
                [SYNC_ALL_SHADING, SYNC_RENDER_TARGET],
                [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
                0x7522,
            ),
            tex(
                [SYNC_ALL, SYNC_DEPTH_STENCIL],
                [ACCESS_NO_ACCESS, ACCESS_DEPTH_STENCIL_WRITE],
                [LAYOUT_UNDEFINED, LAYOUT_DEPTH_STENCIL_WRITE],
                0x7523,
            ),
            tex(
                [SYNC_RENDER_TARGET, SYNC_COPY],
                [ACCESS_RENDER_TARGET, ACCESS_COPY_DEST],
                [LAYOUT_RENDER_TARGET, LAYOUT_COPY_DEST],
                0x7522,
            ),
        ];
        let mut no_elide = vec![false, true, false];
        assert_eq!(fold_chained_textures_masked(&mut mixed, &mut no_elide), 1);
        assert_eq!(mixed.len(), 2);
        assert_eq!(no_elide, vec![false, true]);
        assert_eq!(mixed[0].layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_DEST]);
        assert_eq!(mixed[1].layout, [LAYOUT_UNDEFINED, LAYOUT_DEPTH_STENCIL_WRITE]);

        // 4. Preserve pure `SYNC_PIXEL_SHADING` (and `SYNC_NON_PIXEL_SHADING`) on SRVs
        //    while keeping `SYNC_ALL` / `GENERIC_READ` without explicit PS at `SYNC_ALL_SHADING`.
        let mut srvs = vec![
            tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x8001,
            ),
            tex(
                [SYNC_PIXEL_SHADING | SYNC_COPY, SYNC_RENDER_TARGET],
                [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
                [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
                0x8002,
            ),
            tex(
                [SYNC_RENDER_TARGET, SYNC_NON_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x8003,
            ),
            tex(
                [SYNC_COPY, SYNC_ALL],
                [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
                [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ],
                0x8004,
            ),
        ];
        assert_eq!(narrow_textures(&mut srvs, &[false; 4], false, false), 2);
        assert_eq!(srvs[0].sync[1], SYNC_PIXEL_SHADING);
        assert_eq!(srvs[1].sync[0], SYNC_PIXEL_SHADING);
        assert_eq!(srvs[2].sync[1], SYNC_NON_PIXEL_SHADING);
        assert_eq!(srvs[3].sync[1], SYNC_ALL_SHADING | SYNC_COPY);
        for t in &srvs {
            assert!(super::super::pair_legal(t.sync[0], t.access[0], t.layout[0]));
            assert!(super::super::pair_legal(t.sync[1], t.access[1], t.layout[1]));
        }
    }

    #[test]
    fn async_overlap_classifier_batches_independent_windows_and_blocks_conflicts() {
        use super::super::discard_zero::{committed_span, pooled_exact_span};

        if std::env::var_os("LARP_ASYNC_COMPUTE").is_none() {
            assert!(rg_async_overlap_on());
        }
        assert!(!parse_env_default_on(Some("0")));
        assert!(parse_env_default_on(None));

        let dep_gfx = ResourceDep::texture(0x100, WHOLE, committed_span(0x100, 1, 1, WHOLE));
        let dep_shared_ro = ResourceDep::texture(0x200, WHOLE, committed_span(0x200, 1, 1, WHOLE));
        let dep_cs_a = ResourceDep::texture(0x300, WHOLE, pooled_exact_span(0xF000, 0, 4096));
        let dep_cs_b = ResourceDep::texture(0x400, WHOLE, pooled_exact_span(0xF000, 8192, 12288));
        let dep_cs_alias = ResourceDep::texture(0x500, WHOLE, pooled_exact_span(0xF000, 2048, 6144));
        let dep_unknown = ResourceDep::texture(0x600, WHOLE, None);

        let mut dag = RenderGraphDag::default();
        // 0: Direct render pass writing gfx and reading shared_ro.
        dag.add_pass(
            PassKind::RenderPass,
            &[
                PassAccess { dep: dep_gfx, kind: PassAccessKind::Write },
                PassAccess { dep: dep_shared_ro, kind: PassAccessKind::Read },
            ],
        );
        // 1 & 2: Two contiguous independent compute passes (one pure read-only sharing dep_shared_ro!)
        //        -> ONE single-fence AsyncWindow covering passes 1..=2!
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_cs_a, kind: PassAccessKind::Write }]);
        dag.add_pass(
            PassKind::RtBuildPass,
            &[
                PassAccess { dep: dep_cs_b, kind: PassAccessKind::Write },
                PassAccess { dep: dep_shared_ro, kind: PassAccessKind::Read },
            ],
        );
        // 3: Compute pass conflicting with pass 0 (RAW on dep_gfx) -> BlockedConflict!
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_gfx, kind: PassAccessKind::Read }]);
        // 4: Isolated single independent compute pass -> BlockedFenceAmortization (min_run = 2)!
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_cs_b, kind: PassAccessKind::Write }]);
        // 5: Unknown-span compute pass -> BlockedConflict!
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_unknown, kind: PassAccessKind::Write }]);
        // 6: Direct render pass aliasing dep_cs_alias? Separate check below.

        let plan = classify_async_compute_batches(&dag, 2);
        assert_eq!(plan.windows.len(), 1);
        assert_eq!(
            plan.windows[0],
            AsyncWindow {
                first_pass: 1,
                last_pass: 2,
                pass_count: 2,
                wait_before_fence: true,
                signal_after_fence: true,
            }
        );
        assert_eq!(plan.async_pass_count, 2);
        assert_eq!(plan.verdicts[0], AsyncPassVerdict::Direct);
        assert_eq!(plan.verdicts[1], AsyncPassVerdict::AsyncEligible { window_idx: 0 });
        assert_eq!(plan.verdicts[2], AsyncPassVerdict::AsyncEligible { window_idx: 0 });
        assert_eq!(plan.verdicts[3], AsyncPassVerdict::BlockedConflict);
        assert_eq!(plan.verdicts[4], AsyncPassVerdict::BlockedFenceAmortization);
        assert_eq!(plan.verdicts[5], AsyncPassVerdict::BlockedConflict);

        // Poolheap alias overlap with a Direct pass also blocks async eligibility fail-closed.
        let mut dag_alias = RenderGraphDag::default();
        dag_alias.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_cs_alias, kind: PassAccessKind::Write }]);
        dag_alias.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_cs_a, kind: PassAccessKind::Write }]);
        let pa = classify_async_compute_batches(&dag_alias, 1);
        assert!(pa.windows.is_empty());
        assert_eq!(pa.verdicts[1], AsyncPassVerdict::BlockedConflict);

        // Pass clustering reorders independent Compute passes together to cut `subchsw`.
        let dep_g1 = ResourceDep::texture(0x710, WHOLE, committed_span(0x710, 1, 1, WHOLE));
        let dep_c1 = ResourceDep::texture(0x720, WHOLE, committed_span(0x720, 1, 1, WHOLE));
        let dep_g2 = ResourceDep::texture(0x730, WHOLE, committed_span(0x730, 1, 1, WHOLE));
        let dep_c2 = ResourceDep::texture(0x740, WHOLE, committed_span(0x740, 1, 1, WHOLE));
        let mut dag_cluster = RenderGraphDag::default();
        dag_cluster.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g1, kind: PassAccessKind::Write }]);
        dag_cluster.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_c1, kind: PassAccessKind::Write }]);
        dag_cluster.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g2, kind: PassAccessKind::Write }]);
        dag_cluster.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_c2, kind: PassAccessKind::Write }]);
        let cp = cluster_passes(&dag_cluster);
        assert_eq!(cp.subchsw_before, 3);
        assert_eq!(cp.subchsw_after, 1);
        assert_eq!(cp.subchsw_saved, 2);
        assert_eq!(cp.clusters.len(), 2);
    }

    #[test]
    fn hoisted_async_submit_planner_enforces_list_type_and_hazard_fallbacks() {
        use super::super::discard_zero::committed_span;

        let dep_a = ResourceDep::texture(0xA100, WHOLE, committed_span(0xA100, 1, 1, WHOLE));
        let dep_b = ResourceDep::texture(0xA200, WHOLE, committed_span(0xA200, 1, 1, WHOLE));
        let dep_g = ResourceDep::texture(0xA300, WHOLE, committed_span(0xA300, 1, 1, WHOLE));

        let mut dag = RenderGraphDag::default();
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_b, kind: PassAccessKind::Write }]);

        let base_ctx = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: true,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: false,
        };
        let compute_meta = AsyncSubmitRunMeta {
            is_compute_list: true,
            has_rt_boundary: false,
            has_queue_job: false,
            has_backs: false,
            has_discard: false,
            has_gpu_commands: true,
            is_barrier_only: false,
        };
        let direct_meta = AsyncSubmitRunMeta { is_compute_list: false, ..compute_meta };

        // 1. All COMPUTE-typed independent window covering the whole submit -> routed safely.
        let ok = plan_submission_async_overlap_with(
            base_ctx,
            &dag,
            &[compute_meta, compute_meta],
            2,
            false,
        );
        assert!(ok.route_submission_to_compute);
        assert_eq!(ok.planned_windows, 1);
        assert_eq!(ok.routed_async, 1);
        assert!(ok.fallback_reasons.is_empty());

        // 2. Any DIRECT-typed command list -> conservative DirectListType fallback (never illegal execute).
        let fb_direct = plan_submission_async_overlap_with(
            base_ctx,
            &dag,
            &[direct_meta, compute_meta],
            2,
            false,
        );
        assert!(!fb_direct.route_submission_to_compute);
        assert_eq!(fb_direct.planned_windows, 1);
        assert_eq!(fb_direct.routed_async, 0);
        assert_eq!(fb_direct.fallback_reasons, vec![AsyncFallbackReason::DirectListType]);

        // 3. Virtual-barrier DAG (no 1:1 list mapping) -> conservative DirectListType fallback.
        let fb_vb = plan_submission_async_overlap_with(
            AsyncSubmitContext { has_virtual_barriers: true, ..base_ctx },
            &dag,
            &[compute_meta, compute_meta],
            2,
            false,
        );
        assert!(!fb_vb.route_submission_to_compute);
        assert_eq!(fb_vb.fallback_reasons, vec![AsyncFallbackReason::DirectListType]);

        // 4. RT boundary / queue job / readback / discard -> conservative RtOrJob fallback.
        let fb_rt = plan_submission_async_overlap_with(
            base_ctx,
            &dag,
            &[AsyncSubmitRunMeta { has_rt_boundary: true, ..compute_meta }, compute_meta],
            2,
            false,
        );
        assert!(!fb_rt.route_submission_to_compute);
        assert_eq!(fb_rt.fallback_reasons, vec![AsyncFallbackReason::RtOrJob]);

        // 5. One-queue, disabled compute queue, and sync/own submits always fall back cleanly.
        assert_eq!(
            plan_submission_async_overlap_with(
                AsyncSubmitContext { one_queue: true, ..base_ctx },
                &dag,
                &[compute_meta, compute_meta],
                2,
                false,
            )
            .fallback_reasons,
            vec![AsyncFallbackReason::OneQueue]
        );
        assert_eq!(
            plan_submission_async_overlap_with(
                AsyncSubmitContext { compute_queue_enabled: false, ..base_ctx },
                &dag,
                &[compute_meta, compute_meta],
                2,
                false,
            )
            .fallback_reasons,
            vec![AsyncFallbackReason::NoComputeQueue]
        );
        assert_eq!(
            plan_submission_async_overlap_with(
                AsyncSubmitContext { late: false, ..base_ctx },
                &dag,
                &[compute_meta, compute_meta],
                2,
                false,
            )
            .fallback_reasons,
            vec![AsyncFallbackReason::OwnOrSync]
        );

        // 6. RAW/WAW/WAR conflict blocks async window with Conflict fallback.
        let mut dag_conflict = RenderGraphDag::default();
        dag_conflict.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g, kind: PassAccessKind::Write }]);
        dag_conflict.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_g, kind: PassAccessKind::Read }]);
        dag_conflict.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        let fb_conflict = plan_submission_async_overlap_with(
            base_ctx,
            &dag_conflict,
            &[direct_meta, compute_meta, compute_meta],
            2,
            false,
        );
        assert!(!fb_conflict.route_submission_to_compute);
        assert_eq!(fb_conflict.planned_windows, 0);
        assert_eq!(fb_conflict.fallback_reasons, vec![AsyncFallbackReason::Conflict]);

        // 7. Single isolated independent compute pass hits FenceAmortization fallback.
        let mut dag_short = RenderGraphDag::default();
        dag_short.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        let fb_short = plan_submission_async_overlap_with(
            base_ctx,
            &dag_short,
            &[compute_meta],
            2,
            false,
        );
        assert!(!fb_short.route_submission_to_compute);
        assert_eq!(fb_short.fallback_reasons, vec![AsyncFallbackReason::FenceAmortization]);

        // 8. Already on COMPUTE queue: does not inflate routed_async or emit spurious fallback.
        let already_cmp = plan_submission_async_overlap_with(
            AsyncSubmitContext { is_graphics: false, ..base_ctx },
            &dag,
            &[compute_meta, compute_meta],
            2,
            false,
        );
        assert!(!already_cmp.route_submission_to_compute);
        assert_eq!(already_cmp.planned_windows, 1);
        assert_eq!(already_cmp.routed_async, 0);
        assert!(already_cmp.fallback_reasons.is_empty());

        // 9. Clean partial window inside a mixed GRAPHICS submission is exposed in
        //    `partial_windows` for `Host::submit` split-submit (`NS3-3.2`). Planner keeps
        //    `routed_async == 0` until `Host::submit` actually executes on `COMPUTE`,
        //    and emits no false `DirectListType` rejection for clean splittable windows.
        let mut dag_partial = RenderGraphDag::default();
        dag_partial.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g, kind: PassAccessKind::Write }]);
        dag_partial.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        dag_partial.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_b, kind: PassAccessKind::Write }]);
        let fb_partial = plan_submission_async_overlap_with(
            base_ctx,
            &dag_partial,
            &[direct_meta, compute_meta, compute_meta],
            2,
            false,
        );
        assert!(!fb_partial.route_submission_to_compute);
        assert_eq!(fb_partial.planned_windows, 1);
        assert_eq!(fb_partial.partial_windows.len(), 1);
        assert_eq!((fb_partial.partial_windows[0].first_pass, fb_partial.partial_windows[0].last_pass), (1, 2));
        assert_eq!(fb_partial.routed_async, 0);
        assert!(fb_partial.fallback_reasons.is_empty());

        // 10. Read-only layout predicate stays strictly conservative on ambiguous/write layouts.
        assert!(is_readonly_texture_layout(LAYOUT_SHADER_RESOURCE));
        assert!(is_readonly_texture_layout(LAYOUT_DEPTH_STENCIL_READ));
        assert!(!is_readonly_texture_layout(LAYOUT_COMMON));
        assert!(!is_readonly_texture_layout(LAYOUT_UNDEFINED));
        assert!(!is_readonly_texture_layout(LAYOUT_UNORDERED_ACCESS));
        assert!(!is_readonly_texture_layout(LAYOUT_RENDER_TARGET));

        // 11. `record_counters = true` increments real Stage 0 counters (checked by delta).
        let before_pw = C[C_RG_ASYNC_PLANNED_WINDOWS].load(Relaxed);
        let before_rt = C[C_RG_ASYNC_ROUTED].load(Relaxed);
        let before_fb = C[C_RG_ASYNC_FB_DIRECT_LIST].load(Relaxed);
        let _ = plan_submission_async_overlap_with(
            base_ctx,
            &dag,
            &[compute_meta, compute_meta],
            2,
            true,
        );
        let _ = plan_submission_async_overlap_with(
            base_ctx,
            &dag,
            &[direct_meta, compute_meta],
            2,
            true,
        );
        assert!(C[C_RG_ASYNC_PLANNED_WINDOWS].load(Relaxed) >= before_pw + 2);
        assert!(C[C_RG_ASYNC_ROUTED].load(Relaxed) >= before_rt + 1);
        assert!(C[C_RG_ASYNC_FB_DIRECT_LIST].load(Relaxed) >= before_fb + 1);
    }

    #[test]
    fn async_overlap_distinguishes_empty_dag_vs_no_compute_and_handles_vb_run_tags() {
        let base_ctx = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: true,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: false,
        };
        let compute_meta = AsyncSubmitRunMeta {
            is_compute_list: true,
            has_rt_boundary: false,
            has_queue_job: false,
            has_backs: false,
            has_discard: false,
            has_gpu_commands: true,
            is_barrier_only: false,
        };
        let direct_meta = AsyncSubmitRunMeta { is_compute_list: false, ..compute_meta };

        // Empty DAG reports EmptyDag.
        let empty = plan_submission_async_overlap_with(base_ctx, &RenderGraphDag::default(), &[], 2, false);
        assert_eq!(empty.fallback_reasons, vec![AsyncFallbackReason::EmptyDag]);

        // Non-empty graphics-only DAG reports NoComputePasses (not EmptyDag).
        let mut gfx_only = RenderGraphDag::default();
        let dep_g = ResourceDep::texture(0x10, WHOLE, Some((1, 0, 1024)));
        gfx_only.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g, kind: PassAccessKind::Write }]);
        let no_cmp = plan_submission_async_overlap_with(base_ctx, &gfx_only, &[direct_meta], 2, false);
        assert_eq!(no_cmp.fallback_reasons, vec![AsyncFallbackReason::NoComputePasses]);

        // Tagged virtual-barrier batches map multiple passes onto compute run_idx cleanly.
        let make_batch = |raw: usize| Batch {
            globals: Vec::new(),
            buffers: vec![Buffer {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                resource: raw as *mut core::ffi::c_void,
                offset: 0,
                size: 256,
            }],
            textures: Vec::new(),
        };
        let groups = vec![vec![make_batch(0x100)], vec![make_batch(0x200)]];
        let span_of = |raw: *mut core::ffi::c_void| Some((2, raw as usize as u64, raw as usize as u64 + 256));
        let vb_dag = build_dag_from_batches_with_runs(&groups, &[true, true], &span_of);
        let vb_ok = plan_submission_async_overlap_with(
            AsyncSubmitContext { has_virtual_barriers: true, ..base_ctx },
            &vb_dag,
            &[compute_meta, compute_meta],
            2,
            false,
        );
        assert!(vb_ok.route_submission_to_compute);
        assert_eq!(vb_ok.routed_async, 1);
        assert!(vb_ok.fallback_reasons.is_empty());

        let vb_direct_dag = build_dag_from_batches_with_runs(&groups, &[false, true], &span_of);
        let vb_direct = plan_submission_async_overlap_with(
            AsyncSubmitContext { has_virtual_barriers: true, ..base_ctx },
            &vb_direct_dag,
            &[direct_meta, compute_meta],
            2,
            false,
        );
        assert!(!vb_direct.route_submission_to_compute);
        assert_eq!(vb_direct.fallback_reasons, vec![AsyncFallbackReason::DirectListType]);

        // `build_dag_from_run_snapshots` tags compute lists with gpu_work as ComputePass and tracks buffers.
        let snaps = [
            RunSnapshot {
                is_compute_list: true,
                has_gpu_work: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x300 as *mut core::ffi::c_void,
                    offset: 0,
                    size: 64,
                    readonly: false,
                }],
                ..Default::default()
            },
            RunSnapshot {
                is_compute_list: true,
                has_gpu_work: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x400 as *mut core::ffi::c_void,
                    offset: 0,
                    size: 64,
                    readonly: true,
                }],
                ..Default::default()
            },
        ];
        let snap_dag = build_dag_from_run_snapshots(&snaps, &span_of);
        assert_eq!(snap_dag.passes[0].kind, PassKind::ComputePass);
        assert_eq!(snap_dag.passes[1].kind, PassKind::ComputePass);
        let snap_ok = plan_submission_async_overlap_with(base_ctx, &snap_dag, &[compute_meta, compute_meta], 2, false);
        assert!(snap_ok.route_submission_to_compute);

        // Buffer RAW conflict between a graphics run and a compute run blocks overlap.
        let snaps_conflict = [
            RunSnapshot {
                is_compute_list: false,
                has_gpu_work: true,
                sync_after: SYNC_RENDER_TARGET,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x300 as *mut core::ffi::c_void,
                    offset: 0,
                    size: 64,
                    readonly: false,
                }],
                ..Default::default()
            },
            RunSnapshot {
                is_compute_list: true,
                has_gpu_work: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x300 as *mut core::ffi::c_void,
                    offset: 0,
                    size: 64,
                    readonly: true,
                }],
                ..Default::default()
            },
        ];
        let conflict_dag = build_dag_from_run_snapshots(&snaps_conflict, &span_of);
        let conflict = plan_submission_async_overlap_with(
            base_ctx,
            &conflict_dag,
            &[direct_meta, compute_meta],
            2,
            false,
        );
        assert!(!conflict.route_submission_to_compute);
        assert_eq!(conflict.fallback_reasons, vec![AsyncFallbackReason::Conflict]);
    }

    #[test]
    fn full_overwrite_draw_helper_proves_fullscreen_and_increments_counter() {
        let span = Some((9, 0x1000, 0x2000));
        let dep = ResourceDep::texture(0x900, WHOLE, span);
        let mut tracker = DiscardOverwriteTracker::default();
        let cls = super::super::discard_zero::Class {
            format: 28,
            extent: (1920, 1080, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };
        tracker.note_acquisition(dep, cls, 1, true, true);
        let bad = FullOverwriteDrawArgs {
            resource: 0x900,
            dxgi_fmt: 28,
            sub: WHOLE,
            extent: (1920, 1080),
            samples: 1,
            full_viewport_scissor: true,
            blend_enabled: true,
            color_write_mask: 0xF,
            no_depth_stencil_reject: true,
            no_shader_discard: true,
            is_fullscreen: true,
            no_partial_load: true,
        };
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, bad, span), 0);
        let before = C[C_RG_OVERWRITE_DRAWS].load(Relaxed);
        let good = FullOverwriteDrawArgs { blend_enabled: false, ..bad };
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, good, span), 1);
        assert!(C[C_RG_OVERWRITE_DRAWS].load(Relaxed) >= before + 1);
    }

    #[test]
    fn pod_async_multi_dispatch_single_stream_and_record_routed() {
        let s_gfx = Some((1, 0x0, 0x1000));
        let s_cmp = Some((2, 0x2000, 0x3000));
        let span_of = |raw: *mut core::ffi::c_void| match raw as usize {
            0x100 => s_gfx,
            0x200 => s_cmp,
            _ => None,
        };
        let specs = [
            PodStreamPassSpec {
                has_draw: true,
                textures: vec![PodStreamTextureAccess {
                    raw: 0x100 as *mut _,
                    sub: WHOLE,
                    readonly: false,
                    discard: false,
                }],
                ..Default::default()
            },
            PodStreamPassSpec {
                has_dispatch: true,
                dispatch_count: 2,
                is_compute_only: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x200 as *mut _,
                    offset: 0,
                    size: 256,
                    readonly: false,
                }],
                ..Default::default()
            },
        ];
        // Isolated single-pass compute stream blocked at min_run=2, allowed at min_run=1
        // when `pod_async_window_dispatches >= 2` (amortizes fork/join fence).
        assert!(plan_pod_async_compute_split(&specs, &span_of, 2).windows.is_empty());
        let plan = plan_pod_async_compute_split(&specs, &span_of, 1);
        assert_eq!(plan.windows.len(), 1);
        assert_eq!(pod_async_window_dispatches(&specs, plan.windows[0]), 2);

        let before = C[C_RG_ASYNC_ROUTED].load(Relaxed);
        record_async_routed(1);
        assert_eq!(C[C_RG_ASYNC_ROUTED].load(Relaxed), before + 1);
    }

    #[test]
    fn build_dag_from_pod_streams_extracts_only_conflict_free_compute_windows() {
        let s_gfx = Some((1, 0x0, 0x1000));
        let s_cmp0 = Some((2, 0x2000, 0x3000));
        let s_cmp1 = Some((3, 0x4000, 0x5000));
        let span_of = |raw: *mut core::ffi::c_void| match raw as usize {
            0x100 => s_gfx,
            0x200 => s_cmp0,
            0x300 => s_cmp1,
            _ => None,
        };
        let specs = [
            PodStreamPassSpec {
                has_draw: true,
                textures: vec![PodStreamTextureAccess {
                    raw: 0x100 as *mut _,
                    sub: WHOLE,
                    readonly: false,
                    discard: false,
                }],
                ..Default::default()
            },
            PodStreamPassSpec {
                has_dispatch: true,
                is_compute_only: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x200 as *mut _,
                    offset: 0,
                    size: 256,
                    readonly: false,
                }],
                ..Default::default()
            },
            PodStreamPassSpec {
                has_dispatch: true,
                is_compute_only: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x300 as *mut _,
                    offset: 0,
                    size: 256,
                    readonly: false,
                }],
                ..Default::default()
            },
        ];
        let plan = plan_pod_async_compute_split(&specs, &span_of, 2);
        assert_eq!(plan.windows.len(), 1);
        assert_eq!((plan.windows[0].first_pass, plan.windows[0].last_pass), (1, 2));

        // Conflict with graphics texture blocks async extraction cleanly.
        let mut conflicting = specs.to_vec();
        conflicting[1].textures.push(PodStreamTextureAccess {
            raw: 0x100 as *mut _,
            sub: WHOLE,
            readonly: true,
            discard: false,
        });
        let blocked = plan_pod_async_compute_split(&conflicting, &span_of, 2);
        assert!(blocked.windows.is_empty());

        // Unknown span or global barrier also blocks async extraction fail-closed.
        let mut unknown = specs.to_vec();
        unknown[2].buffers[0].raw = 0x999 as *mut _;
        assert!(plan_pod_async_compute_split(&unknown, &span_of, 2).windows.is_empty());

        let mut global = specs.to_vec();
        global[1].has_global_barrier = true;
        assert!(plan_pod_async_compute_split(&global, &span_of, 2).windows.is_empty());

        // `plan_pass_graph` returns full PassGraphPlan with pass_count, async_windows,
        // async_routed, cluster_plan, and sync_splits_hoisted populated — WITHOUT
        // double-counting `C_RG_RG_VERIFIED_WINDOWS` or `C_RG_SUBCHSW_SAVED`.
        let before_passes = C[C_RG_PASS_GRAPH_PASSES].load(Relaxed);
        let before_verified = C[C_RG_RG_VERIFIED_WINDOWS].load(Relaxed);
        let before_stage0 = async_stage0_counters();
        let pg = plan_pass_graph(&specs, &span_of, 2);
        let after_stage0 = async_stage0_counters();
        assert_eq!(pg.pass_count, 3);
        assert_eq!(pg.async_windows, 1);
        assert_eq!(pg.async_routed, 2);
        assert!(C[C_RG_PASS_GRAPH_PASSES].load(Relaxed) >= before_passes + 3);
        assert_eq!(
            C[C_RG_RG_VERIFIED_WINDOWS].load(Relaxed) - before_verified,
            pg.rg_verified_windows as u64,
            "plan_pass_graph must not double-count rg_verified_windows"
        );
        assert!(after_stage0.rg_async_windows_found >= before_stage0.rg_async_windows_found + 1);
        // Verify real `dispatch_count` forwarding into `larp_rendergraph`.
        let mut specs_disp = specs.to_vec();
        specs_disp[1].dispatch_count = 5;
        specs_disp[2].dispatch_count = 3;
        let dag_disp = build_dag_from_pod_streams(&specs_disp, &span_of);
        let fg_disp = lower_dag_to_frame_graph_with_specs(&dag_disp, Some(&specs_disp));
        assert_eq!(fg_disp.passes[1].dispatch_count, 5);
        assert_eq!(fg_disp.passes[2].dispatch_count, 3);
        let mut specs_glob = specs.to_vec();
        specs_glob[1].has_global_barrier = true;
        let dag_glob = build_dag_from_pod_streams(&specs_glob, &span_of);
        let fg_glob = lower_dag_to_frame_graph_with_specs(&dag_glob, Some(&specs_glob));
        assert!(fg_glob.passes[1].has_global_barrier);
        assert!(!fg_glob.passes[1].allow_async);
    }

    #[test]
    fn apply_split_hoists_infers_real_pass_kinds_and_classifies_async_windows() {
        use super::super::discard_zero::committed_span;

        let span_of = |res: *mut core::ffi::c_void| -> Span {
            committed_span(res as usize as u64, 1, 1, WHOLE)
        };
        let mut s = RecordBatchesScratch {
            merged: vec![OwnedBatch::default(), OwnedBatch::default(), OwnedBatch::default()],
            merged_len: 3,
            ..Default::default()
        };
        // Batch 0: Graphics render target write.
        s.merged[0].textures.push(Texture {
            sync: [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_RENDER_TARGET],
            resource: 0x1000 as *mut _,
            sub: WHOLE,
            flags: 0,
        });
        // Batch 1 & 2: Two disjoint compute-only batches.
        s.merged[1].buffers.push(Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            resource: 0x2000 as *mut _,
            offset: 0,
            size: 256,
        });
        s.merged[2].buffers.push(Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            resource: 0x3000 as *mut _,
            offset: 0,
            size: 256,
        });
        s.merged_len = 3;

        let _ = apply_split_hoists_with(&mut s, span_of);
        assert_eq!(s.dag.passes.len(), 3);
        assert_eq!(s.dag.passes[0].kind, PassKind::RenderPass);
        assert_eq!(s.dag.passes[1].kind, PassKind::ComputePass);
        assert_eq!(s.dag.passes[2].kind, PassKind::ComputePass);
        let plan = classify_async_compute_batches(&s.dag, 2);
        assert_eq!(plan.windows.len(), 1);
        assert_eq!((plan.windows[0].first_pass, plan.windows[0].last_pass), (1, 2));
        assert_eq!(plan.async_pass_count, 2);
    }

    #[test]
    fn partial_window_async_routing_records_disjoint_windows_without_routing_direct_lists() {
        use super::super::discard_zero::committed_span;

        let dep_g = ResourceDep::texture(0xB100, WHOLE, committed_span(0xB100, 1, 1, WHOLE));
        let dep_a = ResourceDep::texture(0xB200, WHOLE, committed_span(0xB200, 1, 1, WHOLE));
        let dep_b = ResourceDep::texture(0xB300, WHOLE, committed_span(0xB300, 1, 1, WHOLE));
        let dep_c = ResourceDep::texture(0xB400, WHOLE, committed_span(0xB400, 1, 1, WHOLE));
        let dep_d = ResourceDep::texture(0xB500, WHOLE, committed_span(0xB500, 1, 1, WHOLE));
        let ctx = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: true,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: false,
        };
        let cmp = AsyncSubmitRunMeta {
            is_compute_list: true,
            has_rt_boundary: false,
            has_queue_job: false,
            has_backs: false,
            has_discard: false,
            has_gpu_commands: true,
            is_barrier_only: false,
        };
        let gfx = AsyncSubmitRunMeta { is_compute_list: false, ..cmp };

        // Mixed submit: disjoint compute sub-window [1..=2] recorded in `partial_windows`,
        // `route_submission_to_compute` stays false so the `DIRECT` list never runs on `COMPUTE`.
        let mut mixed = RenderGraphDag::default();
        mixed.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g, kind: PassAccessKind::Write }]);
        mixed.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        mixed.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_b, kind: PassAccessKind::Write }]);
        let before_pw = C[C_RG_ASYNC_PARTIAL_WINDOWS].load(Relaxed);
        let d_mixed = plan_submission_async_overlap_with(ctx, &mixed, &[gfx, cmp, cmp], 2, true);
        assert!(!d_mixed.route_submission_to_compute);
        assert_eq!(d_mixed.partial_windows.len(), 1);
        assert_eq!((d_mixed.partial_windows[0].first_pass, d_mixed.partial_windows[0].last_pass), (1, 2));
        assert!(C[C_RG_ASYNC_PARTIAL_WINDOWS].load(Relaxed) >= before_pw + 1);

        // RAW hazard on pass 1 keeps pass 1 synchronous while disjoint pass 2 stays eligible
        // under `min_independent_passes = 1`; with `min_independent_passes = 2`, the whole
        // compute sub-window is blocked and reports `Conflict`.
        let mut hazard = RenderGraphDag::default();
        hazard.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g, kind: PassAccessKind::Write }]);
        hazard.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_g, kind: PassAccessKind::Read }]);
        hazard.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        let d_haz_1 = plan_submission_async_overlap_with(ctx, &hazard, &[gfx, cmp, cmp], 1, false);
        assert!(!d_haz_1.route_submission_to_compute);
        assert_eq!(d_haz_1.partial_windows.len(), 1);
        assert_eq!((d_haz_1.partial_windows[0].first_pass, d_haz_1.partial_windows[0].last_pass), (2, 2));
        let d_haz_2 = plan_submission_async_overlap_with(ctx, &hazard, &[gfx, cmp, cmp], 2, false);
        assert!(d_haz_2.partial_windows.is_empty());
        assert_eq!(d_haz_2.fallback_reasons, vec![AsyncFallbackReason::Conflict]);

        // Multi-window pure-compute submission covering 100% of runs routes cleanly to `COMPUTE`.
        let mut multi_cmp = RenderGraphDag::default();
        multi_cmp.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_a, kind: PassAccessKind::Write }]);
        multi_cmp.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_b, kind: PassAccessKind::Write }]);
        multi_cmp.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_c, kind: PassAccessKind::Write }]);
        multi_cmp.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_d, kind: PassAccessKind::Write }]);
        let d_multi = plan_submission_async_overlap_with(ctx, &multi_cmp, &[cmp, cmp, cmp, cmp], 2, false);
        assert!(d_multi.route_submission_to_compute);
        assert_eq!(d_multi.routed_async, 1);
    }

    #[test]
    fn title_va_ns_disjoint_ranges_do_not_conflict_but_cross_kind_fails_closed() {
        use super::super::discard_zero::committed_span;

        let va_a = ResourceDep::buffer(TITLE_VA_NS, 0x1000, 0x1000, None);
        let va_b = ResourceDep::buffer(TITLE_VA_NS, 0x4000, 0x1000, None);
        let va_overlap = ResourceDep::buffer(TITLE_VA_NS, 0x1800, 0x1000, None);
        let va_unbounded = ResourceDep::buffer(TITLE_VA_NS, 0x4000, u64::MAX, None);
        let real_tex = ResourceDep::texture(0xC100, WHOLE, committed_span(0xC100, 1, 1, WHOLE));

        assert!(!async_access_conflicts(
            PassAccess { dep: va_a, kind: PassAccessKind::Write },
            PassAccess { dep: va_b, kind: PassAccessKind::Write },
        ));
        assert!(async_access_conflicts(
            PassAccess { dep: va_a, kind: PassAccessKind::Write },
            PassAccess { dep: va_overlap, kind: PassAccessKind::Read },
        ));
        assert!(async_access_conflicts(
            PassAccess { dep: va_a, kind: PassAccessKind::Write },
            PassAccess { dep: va_unbounded, kind: PassAccessKind::Write },
        ));
        assert!(async_access_conflicts(
            PassAccess { dep: va_a, kind: PassAccessKind::Write },
            PassAccess { dep: real_tex, kind: PassAccessKind::Write },
        ));

        let mut dag = RenderGraphDag::default();
        dag.add_pass(PassKind::RenderPass, &[PassAccess { dep: va_a, kind: PassAccessKind::Write }]);
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: va_b, kind: PassAccessKind::Write }]);
        let plan = classify_async_compute_batches(&dag, 1);
        assert_eq!(plan.windows.len(), 1);
        assert_eq!(plan.async_pass_count, 1);
    }

    #[test]
    fn larp_rendergraph_bridge_compiles_and_verifies_via_null_gpu() {
        use super::super::discard_zero::pooled_exact_span;

        assert_eq!(d3d12_sync_to_rg_sync(SYNC_COPY), rg::sync::COPY);
        assert_eq!(d3d12_sync_to_rg_sync(SYNC_RAYTRACING), rg::sync::RAYTRACING);
        assert_eq!(d3d12_sync_to_rg_sync(SYNC_BUILD_RTAS), rg::sync::BUILD_RTAS);
        assert_eq!(d3d12_sync_to_rg_sync(SYNC_CLEAR_UAV), rg::sync::CLEAR_UAV);

        let dep_c0 = ResourceDep::texture(0xD100, WHOLE, pooled_exact_span(0xE000, 0x0, 0x4_0000));
        let dep_c1 = ResourceDep::texture(0xD200, WHOLE, pooled_exact_span(0xE000, 0x8_0000, 0xC_0000));
        let dep_g0 = ResourceDep::texture(0xD300, WHOLE, pooled_exact_span(0xE000, 0x10_0000, 0x14_0000));
        let dep_g1 = ResourceDep::texture(0xD400, WHOLE, pooled_exact_span(0xE000, 0x18_0000, 0x1C_0000));

        let mut dag = RenderGraphDag::default();
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_c0, kind: PassAccessKind::Write }]);
        dag.add_pass(PassKind::ComputePass, &[PassAccess { dep: dep_c1, kind: PassAccessKind::Write }]);
        dag.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g0, kind: PassAccessKind::Write }]);
        dag.add_pass(PassKind::RenderPass, &[PassAccess { dep: dep_g1, kind: PassAccessKind::Write }]);

        let fg = lower_dag_to_frame_graph(&dag);
        // `enable_clustering: false` preserves natural compute-before-graphics order so
        // `larp_rendergraph::async_compute`'s forward overlap scan sees window [0..=1].
        let sched = fg
            .compile(&rg::ScheduleConfig {
                enable_sync_split: false,
                enable_clustering: false,
                enable_async_compute: true,
                enable_aliasing: true,
                dlss_rr_active: false,
                unified_tier2_heap: true,
                async_cost_model: rg::AsyncCostModel {
                    min_dispatches: 2,
                    min_window_gpu_us: 0,
                    fence_overhead_us: 0,
                    allow_cross_submit_overlap: false,
                },
            })
            .expect("lowered frame graph must compile cleanly");
        let metrics = rg::NullGpuBackend::verify(&sched)
            .expect("lowered frame graph must pass NullGpuBackend verification");
        assert_eq!(metrics.passes, 4);
        assert_eq!(metrics.async_windows, 1);
        assert!(metrics.alias_unaliased_bytes > 0);
    }

    #[test]
    fn overwrite_elide_draw_proof_with_full_mask_and_fail_closed_guards() {
        use super::super::discard_zero::{Class, committed_span};

        let mut tracker = DiscardOverwriteTracker::default();
        let span = committed_span(0xF100, 1, 1, WHOLE);
        let dep = ResourceDep::texture(0xF100, WHOLE, span);
        let cls = Class {
            format: 28,
            extent: (1920, 1080, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };
        let valid = FullOverwriteDrawArgs {
            resource: 0xF100,
            dxgi_fmt: 28,
            sub: WHOLE,
            extent: (1920, 1080),
            samples: 1,
            full_viewport_scissor: true,
            blend_enabled: false,
            color_write_mask: 0xF,
            no_depth_stencil_reject: true,
            no_shader_discard: true,
            is_fullscreen: true,
            no_partial_load: true,
        };

        tracker.note_acquisition(dep, cls, 1, true, true);
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, FullOverwriteDrawArgs { color_write_mask: 0x7, ..valid }, span), 0);
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, FullOverwriteDrawArgs { no_depth_stencil_reject: false, ..valid }, span), 0);
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, FullOverwriteDrawArgs { no_shader_discard: false, ..valid }, span), 0);
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, FullOverwriteDrawArgs { samples: 2, ..valid }, span), 0);
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, FullOverwriteDrawArgs { full_viewport_scissor: false, ..valid }, span), 0);

        let before_elided = C[C_RG_ALIAS_CLEARS_ELIDED].load(Relaxed);
        let before_draws = C[C_RG_OVERWRITE_DRAWS].load(Relaxed);
        assert_eq!(apply_full_overwrite_draw_in(&mut tracker.pending, valid, span), 1);
        assert!(C[C_RG_ALIAS_CLEARS_ELIDED].load(Relaxed) >= before_elided + 1);
        assert!(C[C_RG_OVERWRITE_DRAWS].load(Relaxed) >= before_draws + 1);
    }

    #[test]
    fn cross_list_discard_events_preserve_rt_across_compute_and_taint_uav_and_escaping() {
        use super::super::discard_zero::{
            Class, DAG_PROOF_CONFIRM_COUNT, committed_span, is_dag_proven_overwrite, is_dag_tainted,
        };

        let cls_a = Class {
            format: 28,
            extent: (1281, 721, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };
        let cls_b = Class {
            format: 10,
            extent: (1283, 723, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };
        let cls_uav = Class {
            format: 28,
            extent: (1285, 725, 1),
            mips: 1,
            layers: 1,
            layout_after: super::super::LAYOUT_UNORDERED_ACCESS,
        };
        let cls_escape = Class {
            format: 28,
            extent: (1287, 727, 1),
            mips: 1,
            layers: 1,
            layout_after: LAYOUT_RENDER_TARGET,
        };

        let span_a = committed_span(0xA001, 1, 1, WHOLE);
        let span_b = committed_span(0xB002, 1, 1, WHOLE);
        let span_u = committed_span(0xC003, 1, 1, WHOLE);
        let span_e = committed_span(0xD004, 1, 1, WHOLE);

        let mut pending = Vec::new();
        for _ in 0..DAG_PROOF_CONFIRM_COUNT {
            // List 1 acquires RT_A, RT_B, and UAV_C; an intervening compute dispatch runs.
            apply_discard_event_in(
                &mut pending,
                DiscardEvent::Acquire(PendingDiscard {
                    dep: ResourceDep::texture(0xA001, WHOLE, span_a),
                    class: cls_a,
                    samples: 1,
                    clear_color_is_zero: true,
                    full_plane_coverage: true,
                    layout_after: LAYOUT_RENDER_TARGET,
                }),
            );
            apply_discard_event_in(
                &mut pending,
                DiscardEvent::Acquire(PendingDiscard {
                    dep: ResourceDep::texture(0xB002, WHOLE, span_b),
                    class: cls_b,
                    samples: 1,
                    clear_color_is_zero: true,
                    full_plane_coverage: true,
                    layout_after: LAYOUT_RENDER_TARGET,
                }),
            );
            apply_discard_event_in(
                &mut pending,
                DiscardEvent::Acquire(PendingDiscard {
                    dep: ResourceDep::texture(0xC003, WHOLE, span_u),
                    class: cls_uav,
                    samples: 1,
                    clear_color_is_zero: true,
                    full_plane_coverage: true,
                    layout_after: super::super::LAYOUT_UNORDERED_ACCESS,
                }),
            );
            // Compute work taints UAV_C fail-closed without tainting RT_A or RT_B.
            apply_discard_event_in(&mut pending, DiscardEvent::TaintNonRt);
            // List 2 clears RT_A, draws into RT_A (taints only RT_A), then clears RT_B.
            let proof_a = FullOverwriteProof::from_clear_rects_checked(
                0xA001, 28, WHOLE, (1281, 721), 1, 0, true, true, true,
            )
            .unwrap();
            apply_discard_event_in(
                &mut pending,
                DiscardEvent::FullOverwriteClear { proof: proof_a, clear_span: span_a },
            );
            apply_discard_event_in(
                &mut pending,
                DiscardEvent::TaintResource { resource: 0xA001, res_span: span_a },
            );
            let proof_b = FullOverwriteProof::from_clear_rects_checked(
                0xB002, 10, WHOLE, (1283, 723), 1, 0, true, true, true,
            )
            .unwrap();
            apply_discard_event_in(
                &mut pending,
                DiscardEvent::FullOverwriteClear { proof: proof_b, clear_span: span_b },
            );
            assert!(pending.is_empty());
        }
        assert!(is_dag_proven_overwrite(&cls_a));
        assert!(is_dag_proven_overwrite(&cls_b));
        assert!(is_dag_tainted(&cls_uav));

        // Escaping RT_E at end of frame is permanently tainted fail-closed.
        apply_discard_event_in(
            &mut pending,
            DiscardEvent::Acquire(PendingDiscard {
                dep: ResourceDep::texture(0xD004, WHOLE, span_e),
                class: cls_escape,
                samples: 1,
                clear_color_is_zero: true,
                full_plane_coverage: true,
                layout_after: LAYOUT_RENDER_TARGET,
            }),
        );
        apply_discard_event_in(&mut pending, DiscardEvent::TaintAll);
        assert!(pending.is_empty());
        assert!(is_dag_tainted(&cls_escape));
        assert!(!is_dag_proven_overwrite(&cls_escape));
    }

    #[test]
    fn compiled_schedule_is_retained_and_moves_stage0_execution_counters() {
        let s_gfx = Some((1, 0x0, 0x1000));
        let s_cmp0 = Some((2, 0x2000, 0x3000));
        let s_cmp1 = Some((3, 0x4000, 0x5000));
        let span_of = |raw: *mut core::ffi::c_void| match raw as usize {
            0x100 => s_gfx,
            0x200 => s_cmp0,
            0x300 => s_cmp1,
            _ => None,
        };
        let specs = [
            PodStreamPassSpec {
                has_draw: true,
                textures: vec![PodStreamTextureAccess {
                    raw: 0x100 as *mut _,
                    sub: WHOLE,
                    readonly: false,
                    discard: false,
                }],
                ..Default::default()
            },
            PodStreamPassSpec {
                has_dispatch: true,
                dispatch_count: 2,
                is_compute_only: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x200 as *mut _,
                    offset: 0,
                    size: 256,
                    readonly: false,
                }],
                ..Default::default()
            },
            PodStreamPassSpec {
                has_dispatch: true,
                dispatch_count: 2,
                is_compute_only: true,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x300 as *mut _,
                    offset: 0,
                    size: 256,
                    readonly: false,
                }],
                ..Default::default()
            },
        ];
        let before = schedule_stage0_counters();
        let pg = plan_pass_graph(&specs, &span_of, 2);
        let after = schedule_stage0_counters();
        assert!(pg.compiled_schedule.is_some(), "CompiledSchedule must not be dropped");
        assert!(
            after.rg_schedules_executed >= before.rg_schedules_executed + 1,
            "rg_schedules_executed must increment on live consumption"
        );
        let sched = pg.compiled_schedule.as_ref().unwrap();
        assert_eq!(pg.boundary_bridges.len(), sched.boundary_bridges.len());
    }

    #[test]
    fn boundary_bridge_d3d12_round_trip_and_aliasing_rules_hold() {
        for s in [
            SYNC_DRAW,
            SYNC_INDEX_INPUT,
            SYNC_VERTEX_SHADING,
            SYNC_PIXEL_SHADING,
            SYNC_DEPTH_STENCIL,
            SYNC_RENDER_TARGET,
            SYNC_COMPUTE_SHADING,
            SYNC_RAYTRACING,
            SYNC_COPY,
            SYNC_RESOLVE,
            SYNC_EXECUTE_INDIRECT,
            SYNC_CLEAR_UAV,
            SYNC_BUILD_RTAS,
            SYNC_COPY_RTAS,
        ] {
            assert_eq!(rg_sync_to_d3d12_sync(d3d12_sync_to_rg_sync(s)), s);
        }
        assert_eq!(
            rg_layout_to_d3d12_layout(d3d12_layout_to_rg_layout(LAYOUT_RENDER_TARGET)),
            LAYOUT_RENDER_TARGET
        );
        assert_eq!(
            rg_layout_to_d3d12_layout(d3d12_layout_to_rg_layout(LAYOUT_SHADER_RESOURCE)),
            LAYOUT_SHADER_RESOURCE
        );
        assert_eq!(
            rg_access_to_d3d12_access(d3d12_access_to_rg_access(ACCESS_RENDER_TARGET)),
            ACCESS_RENDER_TARGET
        );
        assert_eq!(
            rg_access_to_d3d12_access(d3d12_access_to_rg_access(ACCESS_UNORDERED_ACCESS)),
            ACCESS_UNORDERED_ACCESS
        );
        let alias_tex = lower_aliasing_op_to_d3d12(
            rg::AliasingBarrierOp {
                heap_index: 0,
                offset: 0,
                size: 64 << 10,
                evicted_resource: rg::ResourceId(1),
                acquired_resource: rg::ResourceId(2),
            },
            0x1234 as *mut core::ffi::c_void,
        );
        assert_eq!(alias_tex.layout[0], LAYOUT_UNDEFINED);
        assert_eq!(alias_tex.flags, 1);
    }

    #[test]
    fn plan_submission_async_overlap_breaks_catch22_and_activates_rg_async_windows_executed() {
        let span0 = Some((10, 0x0, 0x1000));
        let span1 = Some((11, 0x2000, 0x3000));
        let span_of = |raw: *mut core::ffi::c_void| match raw as usize {
            0x200 => span0,
            0x300 => span1,
            _ => None,
        };
        let snaps = [
            RunSnapshot {
                sync_after: SYNC_COMPUTE_SHADING,
                has_discard: false,
                is_compute_list: true,
                is_pure_compute: true,
                has_gpu_work: true,
                textures: Vec::new(),
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x200 as *mut _,
                    offset: 0,
                    size: 512,
                    readonly: false,
                }],
            },
            RunSnapshot {
                sync_after: SYNC_BUILD_RTAS,
                has_discard: false,
                is_compute_list: true,
                is_pure_compute: true,
                has_gpu_work: true,
                textures: Vec::new(),
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x300 as *mut _,
                    offset: 0,
                    size: 512,
                    readonly: false,
                }],
            },
        ];
        let dag = build_dag_from_run_snapshots(&snaps, &span_of);
        let meta = [
            AsyncSubmitRunMeta {
                is_compute_list: true,
                has_rt_boundary: false,
                has_queue_job: false,
                has_backs: false,
                has_discard: false,
                has_gpu_commands: true,
                is_barrier_only: false,
            },
            AsyncSubmitRunMeta {
                is_compute_list: true,
                has_rt_boundary: false,
                has_queue_job: false,
                has_backs: false,
                has_discard: false,
                has_gpu_commands: true,
                is_barrier_only: false,
            },
        ];

        // Case 1: pure-compute lists submitted on GRAPHICS -> routes to COMPUTE!
        let before = schedule_stage0_counters();
        let ctx_gfx = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: true,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: false,
        };
        let dec = plan_submission_async_overlap(ctx_gfx, &dag, &meta, 2);
        let after = schedule_stage0_counters();
        assert!(dec.route_submission_to_compute, "Catch-22 must be broken: pure compute submits route to COMPUTE");
        assert_eq!(dec.routed_async, 1);
        assert!(
            after.rg_async_windows_executed > before.rg_async_windows_executed,
            "rg_async_windows_executed must increment on real COMPUTE execution"
        );

        // Case 2: single `subrender_beside` 0x5C43 compute list already on COMPUTE queue -> verified & executed!
        let single_dag = build_dag_from_run_snapshots(&snaps[..1], &span_of);
        let before2 = schedule_stage0_counters();
        let ctx_cmp = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: false,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: false,
        };
        let dec2 = plan_submission_async_overlap(ctx_cmp, &single_dag, &meta[..1], 2);
        let after2 = schedule_stage0_counters();
        assert!(!dec2.route_submission_to_compute, "already on COMPUTE queue; no double-route");
        assert!(dec2.fallback_reasons.is_empty());
        assert!(
            after2.rg_async_windows_executed > before2.rg_async_windows_executed,
            "subrender_beside COMPUTE submission must increment rg_async_windows_executed"
        );
    }

    #[test]
    fn bridge_solver_reconciles_common_vs_render_target_id1334_in_merged_batches() {
        let mut b0 = OwnedBatch::default();
        b0.textures.push(Texture {
            sync: [SYNC_NONE, SYNC_RENDER_TARGET],
            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_COMMON, LAYOUT_RENDER_TARGET],
            resource: 0x9000 as *mut _,
            sub: WHOLE,
            flags: 0,
        });
        // Segment 1 mistakenly assumes LAYOUT_COMMON before transitioning to SHADER_RESOURCE (id=1334!).
        let mut b1 = OwnedBatch::default();
        b1.textures.push(Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE],
            resource: 0x9000 as *mut _,
            sub: WHOLE,
            flags: 0,
        });
        let mut batches = [b0, b1];
        let mut solver = rg::BridgeSolver::new();
        let mut seg_init = Vec::new();
        let mut seg_bounds = Vec::new();
        let mut solved = Vec::new();
        let mut res_ids = crate::host::FastMap::default();
        let mut meta = Vec::new();
        solve_merged_batches_with_bridge_solver(
            &mut batches,
            false,
            &mut solver,
            &mut seg_init,
            &mut seg_bounds,
            &mut solved,
            &mut res_ids,
            &mut meta,
        );
        assert_eq!(
            batches[1].textures[0].layout[0], LAYOUT_RENDER_TARGET,
            "BridgeSolver must reconcile stale LAYOUT_COMMON -> LAYOUT_RENDER_TARGET (cures id=1334)"
        );
        assert!(solved.iter().all(|b| !b.has_sync_all_drain()));
    }

    #[test]
    fn sync_split_gates_off_pre_turing_and_one_queue_and_rejects_same_layout() {
        // Auto-OFF on Maxwell/Pascal (`pre_turing_nv` / `legacy_no_mesh`) and `LARP_ONE_QUEUE=1`.
        assert!(!render_graph_split_allowed_for_hw(true, false, false));
        assert!(!render_graph_split_allowed_for_hw(false, true, false));
        assert!(!render_graph_split_allowed_for_hw(false, false, true));
        // Default-ON on modern multi-queue GPUs (Ampere, Ada, Blackwell, RDNA2+).
        assert!(render_graph_split_allowed_for_hw(false, false, false));

        // Same-layout transition (`RENDER_TARGET -> RENDER_TARGET`) MUST NOT emit SYNC_SPLIT!
        let same_layout = tex(
            [SYNC_RENDER_TARGET, SYNC_RENDER_TARGET],
            [ACCESS_RENDER_TARGET, ACCESS_RENDER_TARGET],
            [LAYOUT_RENDER_TARGET, LAYOUT_RENDER_TARGET],
            0x7777,
        );
        assert!(!can_split_across(&same_layout, committed_span(0x7777, 1, 1, WHOLE), &[], false, false));
        let (b_same, e_same) = hoist_split_pair(same_layout);
        assert!(!split_pair_legal(b_same, e_same));
    }

    #[test]
    fn merged_batches_and_graphics_only_submits_early_out_with_zero_fake_bridge_lists() {
        // Disjoint Graphics-only batches on LARP_ONE_QUEUE=1 -> (false, false): zero BridgeSolver, zero fg.compile!
        let b0 = OwnedBatch {
            textures: vec![tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x1111,
            )],
            ..Default::default()
        };
        let b1 = OwnedBatch {
            textures: vec![tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
                0x2222,
            )],
            ..Default::default()
        };
        assert_eq!(merged_batches_need_rg(&[b0.clone(), b1.clone()], false, true, true), (false, false));
        assert_eq!(merged_batches_need_rg(&[b0.clone(), b1.clone()], false, false, true), (false, false));

        // Overlapping resource across batches triggers BridgeSolver only (`(true, false)`).
        let b1_same = OwnedBatch {
            textures: vec![tex(
                [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
                [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
                [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE],
                0x1111,
            )],
            ..Default::default()
        };
        assert_eq!(merged_batches_need_rg(&[b0.clone(), b1_same], false, true, true), (true, false));

        // Graphics-only submission into `plan_submission_async_overlap` MUST NOT run fg.compile
        // or increment `rg_bridge_lists_emitted` / `rg_schedules_executed`!
        let mut gfx_dag = RenderGraphDag::default();
        gfx_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess {
                dep: ResourceDep::texture(0x1111, WHOLE, committed_span(0x1111, 1, 1, WHOLE)),
                kind: PassAccessKind::Write,
            }],
        );
        gfx_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess {
                dep: ResourceDep::texture(0x1111, WHOLE, committed_span(0x1111, 1, 1, WHOLE)),
                kind: PassAccessKind::Read,
            }],
        );
        let before = schedule_stage0_counters();
        let dec = plan_submission_async_overlap(
            AsyncSubmitContext {
                late: true,
                own: false,
                is_graphics: true,
                one_queue: false,
                compute_queue_enabled: true,
                has_virtual_barriers: false,
            },
            &gfx_dag,
            &[],
            2,
        );
        let after = schedule_stage0_counters();
        assert!(!dec.route_submission_to_compute);
        assert_eq!(dec.fallback_reasons, vec![AsyncFallbackReason::NoComputePasses]);
        assert_eq!(after.rg_schedules_executed, before.rg_schedules_executed);
        assert_eq!(after.rg_bridge_lists_emitted, before.rg_bridge_lists_emitted);
        assert_eq!(after.rg_async_windows_executed, before.rg_async_windows_executed);

        // Graphics-only submission WITH >=2 disjoint pooled transient RTs must NOT waste
        // CPU compiling a discarded `FrameGraph` schedule that never aliases real VRAM.
        let mut pooled_gfx_dag = RenderGraphDag::default();
        pooled_gfx_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess {
                dep: ResourceDep::texture(0x3001, WHOLE, Some((1, 0, 16 << 20))),
                kind: PassAccessKind::Write,
            }],
        );
        pooled_gfx_dag.add_pass(
            PassKind::RenderPass,
            &[PassAccess {
                dep: ResourceDep::texture(0x3002, WHOLE, Some((1, 16 << 20, 32 << 20))),
                kind: PassAccessKind::Write,
            }],
        );
        assert!(dag_has_aliasable_pooled_pair(&pooled_gfx_dag));
        let before_p = schedule_stage0_counters();
        let dec_p = plan_submission_async_overlap(
            AsyncSubmitContext {
                late: true,
                own: false,
                is_graphics: true,
                one_queue: false,
                compute_queue_enabled: true,
                has_virtual_barriers: false,
            },
            &pooled_gfx_dag,
            &[],
            2,
        );
        let after_p = schedule_stage0_counters();
        assert!(!dec_p.route_submission_to_compute);
        assert_eq!(dec_p.fallback_reasons, vec![AsyncFallbackReason::NoComputePasses]);
        assert_eq!(after_p.rg_schedules_executed, before_p.rg_schedules_executed);
        assert_eq!(after_p.rg_bridge_lists_emitted, before_p.rg_bridge_lists_emitted);
        assert_eq!(after_p.rg_sync_splits_emitted, before_p.rg_sync_splits_emitted);
    }

    #[test]
    fn ns3_32_early_out_async_overlap_matches_planner_and_no_double_count() {
        let base_ctx = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: true,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: false,
        };
        // Short-circuits immediately before run_meta/dag/locks on one_queue, !compute_q,
        // !late, own, or empty submission with identical fallback reasons.
        let r_one_q = try_early_out_async_overlap(
            AsyncSubmitContext { one_queue: true, ..base_ctx },
            true,
        )
        .expect("one_queue must early-out");
        assert_eq!(r_one_q.fallback_reasons, vec![AsyncFallbackReason::OneQueue]);
        assert!(!r_one_q.route_submission_to_compute);

        let r_no_cq = try_early_out_async_overlap(
            AsyncSubmitContext { compute_queue_enabled: false, ..base_ctx },
            true,
        )
        .expect("!compute_queue_enabled must early-out");
        assert_eq!(r_no_cq.fallback_reasons, vec![AsyncFallbackReason::NoComputeQueue]);

        let r_not_late = try_early_out_async_overlap(
            AsyncSubmitContext { late: false, ..base_ctx },
            true,
        )
        .expect("!late must early-out");
        assert_eq!(r_not_late.fallback_reasons, vec![AsyncFallbackReason::OwnOrSync]);

        let r_own = try_early_out_async_overlap(
            AsyncSubmitContext { own: true, ..base_ctx },
            true,
        )
        .expect("own must early-out");
        assert_eq!(r_own.fallback_reasons, vec![AsyncFallbackReason::OwnOrSync]);

        let r_empty = try_early_out_async_overlap(base_ctx, false).expect("empty must early-out");
        assert_eq!(r_empty.fallback_reasons, vec![AsyncFallbackReason::EmptyDag]);

        // Valid multi-queue late submissions (both GRAPHICS and already-COMPUTE) proceed!
        assert!(try_early_out_async_overlap(base_ctx, true).is_none());
        assert!(
            try_early_out_async_overlap(
                AsyncSubmitContext { is_graphics: false, ..base_ctx },
                true,
            )
            .is_none()
        );

        // `note_direct_recorder_summaries` MUST NOT double-count `rg_async_windows_executed`!
        let before_s0 = schedule_stage0_counters();
        let before_fed = C[C_RG_DIRECT_SUMMARIES_FED].load(Relaxed);
        let summary = larp_d3d12_exec::PassSummary {
            queue_kind: larp_d3d12_exec::SegmentQueueKind::Compute as u8,
            logical_lists: 2,
            dispatch_count: 4,
            ..Default::default()
        };
        note_direct_recorder_summaries(&[summary]);
        let after_s0 = schedule_stage0_counters();
        assert_eq!(
            after_s0.rg_async_windows_executed, before_s0.rg_async_windows_executed,
            "note_direct_recorder_summaries must not double-count rg_async_windows_executed"
        );
        assert!(C[C_RG_DIRECT_SUMMARIES_FED].load(Relaxed) >= before_fed + 1);
    }

    #[test]
    fn ns3_32_bridge_solver_reconciles_non_common_stale_layouts_into_minimal_bridge_ops() {
        let mut solver = rg::BridgeSolver::new();
        let mut seg_init = Vec::new();
        let mut seg_bounds = Vec::new();
        let mut solved = Vec::new();
        let mut res_ids = crate::host::FastMap::default();
        let mut meta = Vec::new();
        let mut out_g = Vec::new();
        let mut out_b = Vec::new();
        let mut out_t = Vec::new();

        // Case 1: Non-COMMON stale layout (`SHADER_RESOURCE`) with compatible access
        // (`ACCESS_RENDER_TARGET`) -> reconciled in-place to `LAYOUT_RENDER_TARGET`, 0 bridge ops.
        let mut b0 = OwnedBatch::default();
        b0.textures.push(tex(
            [SYNC_NONE, SYNC_RENDER_TARGET],
            [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            [LAYOUT_COMMON, LAYOUT_RENDER_TARGET],
            0xA000,
        ));
        let mut b1 = OwnedBatch::default();
        b1.textures.push(tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
            0xA000,
        ));
        let mut batches1 = [b0, b1];
        solve_merged_batches_with_bridge_solver(
            &mut batches1,
            false,
            &mut solver,
            &mut seg_init,
            &mut seg_bounds,
            &mut solved,
            &mut res_ids,
            &mut meta,
        );
        assert_eq!(batches1[1].textures[0].layout[0], LAYOUT_RENDER_TARGET);
        assert!(!collect_bridge_plan_ops(
            false,
            &batches1[..=0],
            &batches1[1],
            &solved[0],
            &meta,
            &mut out_g,
            &mut out_b,
            &mut out_t,
        ));

        // Case 2: Non-COMMON stale layout (`UNORDERED_ACCESS`) with incompatible access
        // (`ACCESS_UNORDERED_ACCESS`) while Seg 0 left texture in `RENDER_TARGET`:
        // MUST NOT corrupt `batches2[1]` (`id=1332`), and MUST emit minimal 1-barrier
        // `BridgeCmdList` transition `RENDER_TARGET -> UNORDERED_ACCESS` with 0 `SYNC_ALL`!
        let mut c0 = OwnedBatch::default();
        c0.textures.push(tex(
            [SYNC_NONE, SYNC_RENDER_TARGET],
            [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            [LAYOUT_COMMON, LAYOUT_RENDER_TARGET],
            0xB000,
        ));
        let mut c1 = OwnedBatch::default();
        c1.textures.push(tex(
            [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            0xB000,
        ));
        let mut batches2 = [c0, c1];
        solve_merged_batches_with_bridge_solver(
            &mut batches2,
            false,
            &mut solver,
            &mut seg_init,
            &mut seg_bounds,
            &mut solved,
            &mut res_ids,
            &mut meta,
        );
        assert_eq!(
            batches2[1].textures[0].layout[0], LAYOUT_UNORDERED_ACCESS,
            "incompatible access must not be rewritten in-place into id=1332"
        );
        assert_eq!(solved.len(), 1);
        assert!(!solved[0].has_sync_all_drain());
        assert!(collect_bridge_plan_ops(
            false,
            &batches2[..=0],
            &batches2[1],
            &solved[0],
            &meta,
            &mut out_g,
            &mut out_b,
            &mut out_t,
        ));
        assert_eq!(out_t.len(), 1);
        let br = out_t[0];
        assert_eq!(br.layout, [LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS]);
        assert_eq!(br.sync, [SYNC_RENDER_TARGET, SYNC_COMPUTE_SHADING]);
        assert_eq!(br.access, [ACCESS_RENDER_TARGET, ACCESS_UNORDERED_ACCESS]);
        assert_eq!(br.sync[0] & SYNC_ALL, 0);
        assert_eq!(br.sync[1] & SYNC_ALL, 0);
        assert!(super::super::pair_legal(br.sync[0], br.access[0], br.layout[0]));
        assert!(super::super::pair_legal(br.sync[1], br.access[1], br.layout[1]));
        assert!(tex_access_layout_compatible(br.access[0], br.layout[0]));
        assert!(tex_access_layout_compatible(br.access[1], br.layout[1]));

        // Case 3: Non-COMMON stale layout with `SYNC_NONE/NO_ACCESS` before -> upgraded in-place
        // preserving producer UAV hazard (`SYNC_COMPUTE_SHADING / ACCESS_UNORDERED_ACCESS`).
        let mut d0 = OwnedBatch::default();
        d0.textures.push(tex(
            [SYNC_NONE, SYNC_COMPUTE_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            [LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS],
            0xC000,
        ));
        let mut d1 = OwnedBatch::default();
        d1.textures.push(tex(
            [SYNC_NONE, SYNC_PIXEL_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xC000,
        ));
        let mut batches3 = [d0, d1];
        solve_merged_batches_with_bridge_solver(
            &mut batches3,
            false,
            &mut solver,
            &mut seg_init,
            &mut seg_bounds,
            &mut solved,
            &mut res_ids,
            &mut meta,
        );
        assert_eq!(batches3[1].textures[0].layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(batches3[1].textures[0].sync[0], SYNC_COMPUTE_SHADING);
        assert_eq!(batches3[1].textures[0].access[0], ACCESS_UNORDERED_ACCESS);

        // Case 4: Queue-specific `LAYOUT_DIRECT_UNORDERED_ACCESS` is preserved bit-for-bit
        // in the emitted `BridgeCmdList` transition (`DIRECT_UAV -> RENDER_TARGET`).
        let mut e0 = OwnedBatch::default();
        e0.textures.push(tex(
            [SYNC_NONE, SYNC_COMPUTE_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            [LAYOUT_COMMON, LAYOUT_DIRECT_UNORDERED_ACCESS],
            0xD000,
        ));
        let mut e1 = OwnedBatch::default();
        e1.textures.push(tex(
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            0xD000,
        ));
        let mut batches4 = [e0, e1];
        solve_merged_batches_with_bridge_solver(
            &mut batches4,
            false,
            &mut solver,
            &mut seg_init,
            &mut seg_bounds,
            &mut solved,
            &mut res_ids,
            &mut meta,
        );
        assert!(collect_bridge_plan_ops(
            false,
            &batches4[..=0],
            &batches4[1],
            &solved[0],
            &meta,
            &mut out_g,
            &mut out_b,
            &mut out_t,
        ));
        assert_eq!(out_t.len(), 1);
        assert_eq!(out_t[0].layout, [LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET]);
        assert_eq!(out_t[0].sync[0] & SYNC_ALL, 0);
        assert_eq!(out_t[0].sync[1] & SYNC_ALL, 0);
    }

    #[test]
    fn batch_has_effective_barriers_filters_empty_and_rar_only_batches() {
        let empty = Batch::new(&[], &[], &[]);
        assert!(!batch_has_effective_barriers(&empty, true));
        assert!(!batch_has_effective_barriers(&empty, false));

        let rar_tex = tex(
            [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
            0x5000,
        );
        let rar_buf = buf(
            [SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            0x6000,
        );
        let buf_rar_only = Batch::new(&[], &[rar_buf], &[]);
        // When `LARP_BARRIER_GRAPH` is enabled, pure buffer RAR-only batches emit zero barriers.
        assert!(!batch_has_effective_barriers(&buf_rar_only, true));
        // When disabled, `record_batches` replays raw `batch.record` verbatim.
        assert!(batch_has_effective_barriers(&buf_rar_only, false));
        // Per S-01, texture read-to-read barriers are always preserved to avoid layout/sync bugs.
        let tex_rar = Batch::new(&[], &[rar_buf], &[rar_tex]);
        assert!(batch_has_effective_barriers(&tex_rar, true));
        assert!(batch_has_effective_barriers(&tex_rar, false));

        // Any global, write buffer, split buffer, layout-changing texture, or discard MUST stay effective.
        assert!(batch_has_effective_barriers(&Batch::new(&[FULL], &[], &[]), true));
        let write_buf = buf(
            [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            0x6001,
        );
        assert!(batch_has_effective_barriers(&Batch::new(&[], &[write_buf], &[]), true));
        let split_buf = buf(
            [SYNC_PIXEL_SHADING, SYNC_SPLIT],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            0x6002,
        );
        assert!(batch_has_effective_barriers(&Batch::new(&[], &[split_buf], &[]), true));
        let layout_tex = tex(
            [SYNC_PIXEL_SHADING, SYNC_COPY],
            [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE],
            0x5001,
        );
        assert!(batch_has_effective_barriers(&Batch::new(&[], &[], &[layout_tex]), true));
        let undef_tex = tex(
            [SYNC_NONE, SYNC_PIXEL_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
            [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
            0x5002,
        );
        assert!(batch_has_effective_barriers(&Batch::new(&[], &[], &[undef_tex]), true));
    }

    #[test]
    fn classify_graphics_early_fallback_reports_exact_reasons() {
        assert_eq!(
            classify_graphics_early_fallback(0, false, false, false, false),
            Some(AsyncFallbackReason::EmptyDag)
        );
        assert_eq!(
            classify_graphics_early_fallback(2, true, false, false, false),
            None
        );
        // Mixed submissions carrying real TYPE_COMPUTE lists must reach DAG planning
        // so `partial_windows` can split-submit onto `queues::COMPUTE` (`NS3-3.2`).
        assert_eq!(
            classify_graphics_early_fallback(3, true, false, true, false),
            None
        );
        assert_eq!(
            classify_graphics_early_fallback(3, true, false, true, true),
            None
        );
        assert_eq!(
            classify_graphics_early_fallback(2, true, false, false, true),
            Some(AsyncFallbackReason::RtOrJob)
        );
        // Pure-compute DIRECT lists with zero TYPE_COMPUTE lists still fail closed cleanly.
        assert_eq!(
            classify_graphics_early_fallback(2, false, true, true, false),
            Some(AsyncFallbackReason::DirectListType)
        );
        assert_eq!(
            classify_graphics_early_fallback(4, false, false, true, false),
            Some(AsyncFallbackReason::NoComputePasses)
        );
        assert_eq!(
            classify_graphics_early_fallback(4, false, false, true, true),
            Some(AsyncFallbackReason::NoComputePasses)
        );
    }

    #[test]
    fn sanitize_partial_window_ranges_rejects_overlap_oob_and_ineligible() {
        let mk = |first_pass, last_pass| AsyncWindow {
            first_pass,
            last_pass,
            pass_count: last_pass.saturating_sub(first_pass) + 1,
            wait_before_fence: true,
            signal_after_fence: true,
        };
        let ws = [
            mk(1, 2),
            mk(2, 3), // overlaps [1, 2]
            mk(4, 5), // ineligible run 5
            mk(6, 7), // clean
            mk(8, 9), // OOB for run_count=9
        ];
        let elig = |r: usize| r != 5;
        let ranges = sanitize_partial_window_ranges(9, &ws, elig);
        assert_eq!(ranges, vec![(1, 2), (6, 7)]);

        // Virtual-barrier mode rejects interleaved non-compute run in span.
        let span_of = |raw: *mut core::ffi::c_void| Some((1, raw as usize as u64, raw as usize as u64 + 64));
        let cmp_meta = AsyncSubmitRunMeta {
            is_compute_list: true,
            has_rt_boundary: false,
            has_queue_job: false,
            has_backs: false,
            has_discard: false,
            has_gpu_commands: true,
            is_barrier_only: false,
        };
        let gfx_meta = AsyncSubmitRunMeta { is_compute_list: false, ..cmp_meta };
        let mut dag = RenderGraphDag::default();
        dag.add_pass_with_run(
            PassKind::ComputePass,
            &[PassAccess { dep: ResourceDep::buffer(0x100, 0, 64, span_of(0x100 as *mut _)), kind: PassAccessKind::Write }],
            Some(0),
            Some(true),
        );
        dag.add_pass_with_run(
            PassKind::ComputePass,
            &[PassAccess { dep: ResourceDep::buffer(0x200, 0, 64, span_of(0x200 as *mut _)), kind: PassAccessKind::Write }],
            Some(2),
            Some(true),
        );
        let ctx = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: true,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: true,
        };
        let dec = plan_submission_async_overlap_with(ctx, &dag, &[cmp_meta, gfx_meta, cmp_meta], 2, false);
        assert!(dec.partial_windows.is_empty());
        assert!(!dec.route_submission_to_compute);
        assert_eq!(dec.fallback_reasons, vec![AsyncFallbackReason::DirectListType]);
    }

    #[test]
    fn batch_has_effective_barriers_filters_sync_none_globals() {
        let none_before = Global { sync: [SYNC_NONE, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };
        let none_after = Global { sync: [SYNC_ALL, SYNC_NONE], access: [ACCESS_COMMON, ACCESS_COMMON] };
        let only_none = Batch::new(&[none_before, none_after], &[], &[]);
        assert!(!batch_has_effective_barriers(&only_none, true));
        assert!(batch_has_effective_barriers(&only_none, false));
        let with_full = Batch::new(&[none_before, FULL], &[], &[]);
        assert!(batch_has_effective_barriers(&with_full, true));
    }

    #[test]
    fn direct_pure_compute_snapshot_classifies_compute_but_fail_closes_direct_list_type() {
        let span_of = |raw: *mut core::ffi::c_void| {
            Some((7, raw as usize as u64, raw as usize as u64 + 256))
        };
        let direct_meta = AsyncSubmitRunMeta {
            is_compute_list: false,
            has_rt_boundary: false,
            has_queue_job: false,
            has_backs: false,
            has_discard: false,
            has_gpu_commands: true,
            is_barrier_only: false,
        };
        let ctx = AsyncSubmitContext {
            late: true,
            own: false,
            is_graphics: true,
            one_queue: false,
            compute_queue_enabled: true,
            has_virtual_barriers: false,
        };
        let snaps = [
            RunSnapshot {
                is_compute_list: false,
                is_pure_compute: true,
                has_gpu_work: true,
                sync_after: SYNC_COMPUTE_SHADING,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x300 as *mut core::ffi::c_void,
                    offset: 0,
                    size: 64,
                    readonly: false,
                }],
                ..Default::default()
            },
            RunSnapshot {
                is_compute_list: false,
                is_pure_compute: true,
                has_gpu_work: true,
                sync_after: 0,
                buffers: vec![RunBufferAccessSnap {
                    raw: 0x500 as *mut core::ffi::c_void,
                    offset: 0,
                    size: 64,
                    readonly: false,
                }],
                ..Default::default()
            },
        ];
        let dag = build_dag_from_run_snapshots(&snaps, &span_of);
        assert_eq!(dag.passes[0].kind, PassKind::ComputePass);
        assert_eq!(dag.passes[1].kind, PassKind::ComputePass);
        assert_eq!(dag.passes[0].list_kind, 1);
        assert_eq!(dag.passes[1].list_kind, 1);
        let dec = plan_submission_async_overlap_with(ctx, &dag, &[direct_meta, direct_meta], 2, false);
        assert!(!dec.route_submission_to_compute);
        assert_eq!(dec.routed_async, 0);
        assert_eq!(dec.fallback_reasons, vec![AsyncFallbackReason::DirectListType]);

        // Graphics/raytracing sync or discard must stay out of ComputePass.
        let non_cmp = [
            RunSnapshot {
                is_compute_list: false,
                is_pure_compute: true,
                has_gpu_work: true,
                sync_after: SYNC_RENDER_TARGET,
                ..Default::default()
            },
            RunSnapshot {
                is_compute_list: false,
                is_pure_compute: true,
                has_gpu_work: true,
                sync_after: SYNC_RAYTRACING,
                ..Default::default()
            },
            RunSnapshot {
                is_compute_list: false,
                is_pure_compute: true,
                has_gpu_work: true,
                has_discard: true,
                ..Default::default()
            },
        ];
        let non_cmp_dag = build_dag_from_run_snapshots(&non_cmp, &span_of);
        assert_ne!(non_cmp_dag.passes[0].kind, PassKind::ComputePass);
        assert_ne!(non_cmp_dag.passes[1].kind, PassKind::ComputePass);
        assert_ne!(non_cmp_dag.passes[2].kind, PassKind::ComputePass);
    }

    #[test]
    fn reused_bridge_and_frame_graph_scratch_matches_fresh_across_shrinking_batches() {
        let mk_tex = |raw: usize, l0: u32, l1: u32, s0: u32, s1: u32, a0: u32, a1: u32| Texture {
            sync: [s0, s1],
            access: [a0, a1],
            layout: [l0, l1],
            resource: raw as *mut _,
            sub: WHOLE,
            flags: 0,
        };
        let mk_3 = || {
            let mut b0 = OwnedBatch::default();
            b0.textures.push(mk_tex(
                0xE100, LAYOUT_COMMON, LAYOUT_RENDER_TARGET,
                SYNC_NONE, SYNC_RENDER_TARGET, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET,
            ));
            let mut b1 = OwnedBatch::default();
            b1.textures.push(mk_tex(
                0xE200, LAYOUT_COMMON, LAYOUT_UNORDERED_ACCESS,
                SYNC_NONE, SYNC_COMPUTE_SHADING, ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS,
            ));
            let mut b2 = OwnedBatch::default();
            b2.textures.push(mk_tex(
                0xE100, LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE,
                SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING, ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE,
            ));
            vec![b0, b1, b2]
        };
        let mk_2 = || {
            let mut b0 = OwnedBatch::default();
            b0.textures.push(mk_tex(
                0xE300, LAYOUT_COMMON, LAYOUT_RENDER_TARGET,
                SYNC_NONE, SYNC_RENDER_TARGET, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET,
            ));
            let mut b1 = OwnedBatch::default();
            b1.textures.push(mk_tex(
                0xE300, LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE,
                SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING, ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE,
            ));
            vec![b0, b1]
        };

        let mut solver = rg::BridgeSolver::new();
        let mut seg_init = Vec::new();
        let mut seg_bounds = Vec::new();
        let mut solved = Vec::new();
        let mut res_ids = crate::host::FastMap::default();
        let mut meta = Vec::new();
        let mut fg = rg::FrameGraph::new();
        let mut spare_passes = Vec::new();
        let mut rg_res_ids = crate::host::FastMap::default();
        let mut rg_meta = Vec::new();
        let mut compile_scratch = rg::CompileScratch::new();
        let cfg = rg::ScheduleConfig {
            enable_sync_split: false,
            enable_clustering: false,
            enable_async_compute: true,
            enable_aliasing: false,
            dlss_rr_active: false,
            unified_tier2_heap: true,
            async_cost_model: rg::AsyncCostModel {
                min_dispatches: 2,
                min_window_gpu_us: 0,
                fence_overhead_us: 0,
                allow_cross_submit_overlap: false,
            },
        };

        // Run 3 -> 2 -> 3 on reused scratch and compare against completely fresh allocations.
        for mut reused_batches in [mk_3(), mk_2(), mk_3()] {
            let mut fresh_batches = reused_batches.clone();
            let mut f_solver = rg::BridgeSolver::new();
            let (mut f_init, mut f_bounds, mut f_solved, mut f_meta) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut f_ids = crate::host::FastMap::default();
            solve_merged_batches_with_bridge_solver(
                &mut reused_batches, false, &mut solver, &mut seg_init,
                &mut seg_bounds, &mut solved, &mut res_ids, &mut meta,
            );
            solve_merged_batches_with_bridge_solver(
                &mut fresh_batches, false, &mut f_solver, &mut f_init,
                &mut f_bounds, &mut f_solved, &mut f_ids, &mut f_meta,
            );
            assert_eq!(reused_batches.len(), fresh_batches.len());
            for (rb, fb) in reused_batches.iter().zip(&fresh_batches) {
                assert_eq!(rb.textures.len(), fb.textures.len());
                for (rt, ft) in rb.textures.iter().zip(&fb.textures) {
                    assert_eq!(rt.sync, ft.sync);
                    assert_eq!(rt.access, ft.access);
                    assert_eq!(rt.layout, ft.layout);
                    assert_eq!(rt.resource, ft.resource);
                    assert_eq!(rt.sub, ft.sub);
                    assert_eq!(rt.flags, ft.flags);
                }
            }
            assert_eq!(solved, f_solved);

            lower_merged_batches_to_frame_graph_into(
                &reused_batches, false, &mut rg_meta, &mut fg, &mut spare_passes, &mut rg_res_ids,
            );
            let mut f_fg = rg::FrameGraph::new();
            let mut f_spare = Vec::new();
            let mut f_rg_ids = crate::host::FastMap::default();
            let mut f_rg_meta = Vec::new();
            lower_merged_batches_to_frame_graph_into(
                &fresh_batches, false, &mut f_rg_meta, &mut f_fg, &mut f_spare, &mut f_rg_ids,
            );
            let rs = fg.compile_with_scratch(&cfg, &mut compile_scratch).expect("reused compile");
            let fs = f_fg.compile(&cfg).expect("fresh compile");
            assert_eq!(rs.passes, fs.passes);
            assert_eq!(rs.boundary_bridges, fs.boundary_bridges);
            assert_eq!(rs.metrics, fs.metrics);
            fg.reset_for_reuse(&mut spare_passes);
        }
    }

    #[test]
    fn alias_sweep_matches_brute_force_oracle() {
        let cases: Vec<Vec<(u32, usize, Span, bool)>> = vec![
            // 1. Overlapping, disjoint, and touching half-open intervals on two heaps.
            vec![
                (0, 0x100, Some((1, 0, 100)), true),
                (1, 0x200, Some((1, 50, 150)), false),
                (2, 0x300, Some((1, 150, 200)), true), // touches 1 at 150 -> NOT overlapping
                (3, 0x400, Some((2, 0, 100)), true),   // different heap
                (4, 0x500, Some((2, 10, 90)), false),
            ],
            // 2. Nested same-ptr intervals shadowed by outer interval before distinct ptr arrives.
            vec![
                (0, 0xAAA, Some((1, 0, 100)), true),
                (1, 0xAAA, Some((1, 10, 90)), false),
                (2, 0xBBB, Some((1, 20, 30)), false),
                (3, 0xCCC, Some((1, 120, 150)), false),
            ],
            // 3. Same-ptr extended end while best2 is expired, then hit by opposing ptr.
            vec![
                (0, 0x10, Some((7, 0, 100)), false),
                (1, 0x20, Some((7, 10, 20)), false),
                (2, 0x10, Some((7, 30, 120)), false),
                (3, 0x10, Some((7, 40, 80)), false),
                (4, 0x30, Some((7, 50, 60)), false),
                (5, 0x40, Some((7, 150, 160)), false),
            ],
            // 4. `None` write span fails closed against all other pointers (incl. TITLE_VA_NS).
            vec![
                (0, 0x100, None, true),
                (1, 0x200, Some((1, 0, 64)), false),
                (2, TITLE_VA_NS, None, false),
                (3, 0x300, Some((2, 0, 64)), false),
            ],
            // 5. `None` read spans vs `Some` write spans (bipartite `{P, Q}` split).
            vec![
                (0, 0x111, None, false),
                (1, 0x222, None, false),
                (2, 0x111, Some((1, 0, 16)), true),
                (3, 0x222, Some((2, 0, 16)), true),
                (4, 0x333, Some((3, 0, 16)), false), // read-only Some span -> stays isolated
            ],
            // 6. TITLE_VA_NS pairs never conflict with each other, even with None write.
            vec![
                (0, TITLE_VA_NS, None, true),
                (1, TITLE_VA_NS, None, false),
                (2, TITLE_VA_NS, Some((9, 0, 64)), true),
            ],
            // 7. TITLE_VA_NS write vs non-VA read (conflicts) + degenerate span.
            vec![
                (0, TITLE_VA_NS, None, true),
                (1, 0x555, Some((5, 0, 64)), false),
                (2, 0x666, Some((5, 32, 32)), false), // degenerate start == end inside [0, 64)
                (3, 0x777, Some((8, 0, 10)), false),
            ],
            // 8. Two distinct non-VA None writes collapse everything into one component.
            vec![
                (0, 0x1, None, true),
                (1, 0x2, None, true),
                (2, 0x3, Some((1, 0, 10)), false),
                (3, TITLE_VA_NS, None, false),
            ],
            // 9. Mixed `None` read + `TITLE_VA_NS` None read + `TITLE_VA_NS` Some write.
            vec![
                (0, 0xA, None, false),
                (1, TITLE_VA_NS, None, false),
                (2, TITLE_VA_NS, Some((1, 0, 16)), true),
                (3, 0xB, Some((2, 0, 16)), false),
            ],
        ];

        let mut scratch = AliasGroupScratch::default();
        for (ci, raw_case) in cases.iter().enumerate() {
            let res_spans: Vec<(rg::ResourceId, usize, Span, bool)> = raw_case
                .iter()
                .map(|&(id, ptr, sp, w)| (rg::ResourceId(id), ptr, sp, w))
                .collect();
            let m = res_spans.len();
            // Brute-force O(R^2) connected-components oracle.
            let mut oracle_p: Vec<usize> = (0..m).collect();
            let mut oracle_r: Vec<u8> = vec![0; m];
            for i in 0..m {
                for j in (i + 1)..m {
                    let (_, ptr_a, span_a, write_a) = res_spans[i];
                    let (_, ptr_b, span_b, write_b) = res_spans[j];
                    if ptr_a == ptr_b {
                        continue;
                    }
                    let conflicts = if ptr_a == TITLE_VA_NS && ptr_b == TITLE_VA_NS {
                        false
                    } else if !write_a && !write_b && (span_a.is_none() || span_b.is_none()) {
                        false
                    } else {
                        meet(span_a, span_b)
                    };
                    if conflicts {
                        dsu_union(&mut oracle_p, &mut oracle_r, i, j);
                    }
                }
            }
            let mut oracle_sz = vec![0u32; m];
            let mut oracle_min = vec![u32::MAX; m];
            for i in 0..m {
                let r = dsu_find(&mut oracle_p, i);
                oracle_sz[r] += 1;
                oracle_min[r] = oracle_min[r].min(res_spans[i].0.0);
            }
            let mut expected = crate::host::FastMap::default();
            for i in 0..m {
                let r = dsu_find(&mut oracle_p, i);
                if oracle_sz[r] >= 2 {
                    expected.insert(res_spans[i].0, u64::from(oracle_min[r]) + 1);
                }
            }
            let mut actual = crate::host::FastMap::default();
            compute_alias_groups_into(&res_spans, &mut actual, &mut scratch);
            assert_eq!(actual, expected, "alias sweep mismatch on case {ci}");
        }
    }

    #[test]
    fn conflict_index_and_cluster_match_brute_force_oracle() {
        let mk_tex = |res: usize, sub: [u32; 6], span: Span, kind: PassAccessKind| PassAccess {
            dep: ResourceDep::texture(res, sub, span),
            kind,
        };
        let mk_buf = |res: usize, off: u64, sz: u64, span: Span, kind: PassAccessKind| PassAccess {
            dep: ResourceDep::buffer(res, off, sz, span),
            kind,
        };
        let corpus: Vec<PassAccess> = vec![
            mk_tex(0x100, [0, 1, 0, 1, 0, 1], Some((1, 0, 64)), PassAccessKind::Read),
            mk_tex(0x100, [0, 1, 0, 1, 0, 1], Some((1, 0, 64)), PassAccessKind::Write),
            mk_tex(0x100, [1, 1, 0, 1, 0, 1], Some((1, 0, 64)), PassAccessKind::Write), // disjoint mip
            mk_tex(0x200, WHOLE, Some((1, 32, 96)), PassAccessKind::Read), // aliases 0x100 on heap 1
            mk_tex(0x200, WHOLE, Some((1, 64, 128)), PassAccessKind::Write), // touches 0x100 at 64
            mk_tex(0x300, WHOLE, None, PassAccessKind::Read), // unspanned non-VA read
            mk_tex(0x300, WHOLE, None, PassAccessKind::Write), // unspanned non-VA write
            mk_buf(0x400, 0, 64, Some((2, 0, 256)), PassAccessKind::Write),
            mk_buf(0x400, 64, 64, Some((2, 0, 256)), PassAccessKind::Read), // disjoint slice
            mk_buf(0x400, 32, 64, Some((2, 0, 256)), PassAccessKind::Read), // overlapping slice
            mk_buf(0x400, 0, 0, Some((2, 0, 256)), PassAccessKind::Write), // zero-size buf
            mk_buf(0x400, 0, u64::MAX, Some((2, 0, 256)), PassAccessKind::Read), // unbounded buf
            mk_tex(0x400, WHOLE, Some((2, 0, 256)), PassAccessKind::Read), // mismatched kind
            mk_buf(0, 0, 32, Some((3, 0, 64)), PassAccessKind::Write), // resource == 0
            mk_buf(0x500, 0, 32, Some((3, 32, 96)), PassAccessKind::Read), // aliases res 0
            mk_buf(TITLE_VA_NS, 0x1000, 0x100, None, PassAccessKind::Read),
            mk_buf(TITLE_VA_NS, 0x1000, 0x100, None, PassAccessKind::Write),
            mk_buf(TITLE_VA_NS, 0x1100, 0x100, None, PassAccessKind::Write), // disjoint VA
            mk_buf(TITLE_VA_NS, 0, u64::MAX, None, PassAccessKind::Read), // unbounded VA read
            mk_buf(TITLE_VA_NS, 0, u64::MAX, None, PassAccessKind::Write), // unbounded VA write
            mk_buf(TITLE_VA_NS, 0x2000, 0x40, Some((4, 0, 64)), PassAccessKind::Read), // spanned VA
            mk_buf(0x600, 0, 64, Some((4, 0, 64)), PassAccessKind::Write),
        ];

        // Check every single corpus item + >8 overlapping intervals for binary search path.
        let mut idx = ConflictIndex::default();
        for (i, &b) in corpus.iter().enumerate() {
            idx.clear();
            idx.insert_access(b);
            idx.finalize();
            for (j, &a) in corpus.iter().enumerate() {
                let want = async_access_conflicts(a, b);
                let got = idx.conflicts_with_accesses(&[a]);
                assert_eq!(got, want, "single conflict mismatch a={j} ({a:?}) vs b={i} ({b:?})");
            }
        }
        // Build a large index (>8 intervals in one space and one resource).
        let big: Vec<PassAccess> = (0..16u64)
            .map(|k| {
                mk_buf(
                    0x700 + k as usize,
                    k * 100,
                    50,
                    Some((42, k * 100, k * 100 + 50)),
                    if k % 2 == 0 {
                        PassAccessKind::Write
                    } else {
                        PassAccessKind::Read
                    },
                )
            })
            .collect();
        idx.clear();
        idx.insert_accesses(&big);
        idx.finalize();
        for q_off in (0..1700u64).step_by(17) {
            let q = mk_buf(0x999, q_off, 25, Some((42, q_off, q_off + 25)), PassAccessKind::Write);
            let want = big.iter().any(|&b| async_access_conflicts(q, b));
            let got = idx.conflicts_with_accesses(&[q]);
            assert_eq!(got, want, "big space mismatch at q_off={q_off}");
        }

        // Verify `cluster_passes` matches brute-force local clustering order.
        let mut dag = RenderGraphDag::default();
        let specs = [
            (PassKind::RenderPass, vec![mk_tex(0x10, WHOLE, Some((1, 0, 64)), PassAccessKind::Write)]),
            (PassKind::ComputePass, vec![mk_buf(0x20, 0, 64, Some((2, 0, 64)), PassAccessKind::Write)]),
            (PassKind::RenderPass, vec![mk_tex(0x30, WHOLE, Some((3, 0, 64)), PassAccessKind::Write)]),
            (PassKind::CopyPass, vec![mk_buf(0x20, 0, 64, Some((2, 0, 64)), PassAccessKind::Read)]),
            (PassKind::ComputePass, vec![mk_buf(0x40, 0, 64, Some((4, 0, 64)), PassAccessKind::Read)]),
            (PassKind::BarrierPass, vec![]),
            (PassKind::RenderPass, vec![mk_tex(0x50, WHOLE, Some((5, 0, 64)), PassAccessKind::Write)]),
            (PassKind::ComputePass, vec![mk_buf(0x40, 0, 64, Some((4, 0, 64)), PassAccessKind::Write)]),
        ];
        for (kind, accs) in specs {
            let start = dag.accesses.len() as u32;
            dag.accesses.extend(accs);
            let len = dag.accesses.len() as u32 - start;
            dag.passes.push(PassNode {
                kind,
                accesses_start: start,
                accesses_len: len,
                has_discard: false,
                run_idx: 0,
                list_kind: 0,
            });
        }
        let n = dag.passes.len();
        let mut brute_order: Vec<usize> = (0..n).collect();
        for j in 1..n {
            let eng_j = pass_engine(dag.passes[brute_order[j]].kind);
            if eng_j == ClusterEngine::Barrier {
                continue;
            }
            let mut insert_at = j;
            for k in (0..j).rev() {
                let eng_k = pass_engine(dag.passes[brute_order[k]].kind);
                if eng_k == eng_j {
                    insert_at = k + 1;
                    break;
                }
                if passes_conflict(&dag, brute_order[k], brute_order[j]) {
                    break;
                }
            }
            if insert_at < j {
                let p = brute_order.remove(j);
                brute_order.insert(insert_at, p);
            }
        }
        let fast = cluster_passes(&dag);
        let fast_order: Vec<usize> = fast
            .clusters
            .iter()
            .flat_map(|c| c.pass_indices.iter().copied())
            .collect();
        assert_eq!(fast_order, brute_order);
    }
}
