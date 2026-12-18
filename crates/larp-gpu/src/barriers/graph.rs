//! Submission-wide and intra-list Enhanced Barrier / RenderGraph synthesis pass
//! (`LARP_BARRIER_GRAPH=1|0`, default ON; `V4-E4`).
//!
//! GNU GPL v3 §7(b) attribution notices (GPL-3.0-or-later):
//! - Built on top of ButterCreme's `barriers.rs` (`ListBarrierTracker`, `W10A-1`/`W10A-2`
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
//! 4. **RTAS / `SYNC_RAYTRACING` evaluation & `BeginRenderPass` scaffolding:**
//!    - [`narrow_rtas_sync`] documents exact `BUILD_RTAS` / `COPY_RTAS` / `RAYTRACING` scoping
//!      for future `rtpar.rs` integration (note: `rtpar::post_global` currently always emits
//!      `SYNC_ALL_SHADING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY` on Direct lists and
//!      settles separately from `loom::Pending`).
//!    - [`begin_render_pass_if_supported`] / [`end_render_pass_if_active`] are strictly gated
//!      on `render_passes_tier >= 1` (guaranteed no-op on RTX 3080 Ti `render_passes_tier == 0`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicI8, AtomicU8, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_SYNC_RESOLVE, D3D12_RENDER_PASS_DEPTH_STENCIL_DESC, D3D12_RENDER_PASS_FLAGS,
    D3D12_RENDER_PASS_RENDER_TARGET_DESC, ID3D12GraphicsCommandList4, ID3D12GraphicsCommandList7,
};
use windows::core::Interface;

use super::discard_zero::{Span, meet};
use super::{
    ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_READ,
    ACCESS_DEPTH_STENCIL_WRITE, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, ACCESS_RESOLVE_DEST,
    ACCESS_RESOLVE_SOURCE, ACCESS_RTAS_READ, ACCESS_RTAS_WRITE, ACCESS_SHADER_RESOURCE,
    ACCESS_SHADING_RATE_SOURCE,
    ACCESS_UNORDERED_ACCESS, Batch, Buffer, FULL, Global, LAYOUT_COMMON, LAYOUT_COMPUTE_COMMON,
    LAYOUT_COMPUTE_COPY_DEST, LAYOUT_COMPUTE_COPY_SOURCE, LAYOUT_COMPUTE_GENERIC_READ,
    LAYOUT_COMPUTE_SHADER_RESOURCE, LAYOUT_COMPUTE_UNORDERED_ACCESS, LAYOUT_COPY_DEST,
    LAYOUT_COPY_SOURCE, LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_WRITE,
    LAYOUT_DIRECT_COMMON, LAYOUT_DIRECT_COPY_DEST, LAYOUT_DIRECT_COPY_SOURCE,
    LAYOUT_DIRECT_GENERIC_READ, LAYOUT_DIRECT_SHADER_RESOURCE, LAYOUT_DIRECT_UNORDERED_ACCESS,
    LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_RESOLVE_DEST, LAYOUT_RESOLVE_SOURCE,
    LAYOUT_SHADER_RESOURCE, LAYOUT_SHADING_RATE_SOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS,
    SYNC_ALL, SYNC_ALL_SHADING, SYNC_BUILD_RTAS, SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING, SYNC_COPY,
    SYNC_COPY_RTAS, SYNC_DEPTH_STENCIL, SYNC_DRAW, SYNC_INDEX_INPUT, SYNC_NONE,
    SYNC_NON_PIXEL_SHADING, SYNC_PIXEL_SHADING, SYNC_RAYTRACING, SYNC_RENDER_TARGET, SYNC_SPLIT,
    SYNC_VERTEX_SHADING, TEX_READ_ONLY_ACCESS, Texture, access_covers, buffer_subsumed_by,
    expand_sync, global_subsumed_by, is_buffer_readonly_access, merge_access, range_covers,
    sub_ranges_overlap, sync_covers,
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

fn parse_env_default_on(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether `LARP_BARRIER_GRAPH` is enabled (default ON; `0`/`off`/`false`/`no` disables).
/// Cached in an `AtomicU8` (`0` = uninit, `1` = off, `2` = on) for a single relaxed load.
#[inline(always)]
pub(super) fn on() -> bool {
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
const COUNTERS: usize = 11;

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
    if !on() {
        return;
    }
    let f = frames.max(1.0);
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
fn has_split(sync: [u32; 2]) -> bool {
    ((sync[0] | sync[1]) & SYNC_SPLIT) != 0
}

const MULTI_ACCESS_LAYOUT_MASK: u32 = (1 << LAYOUT_COMMON)
    | (1 << LAYOUT_GENERIC_READ)
    | (1 << LAYOUT_DIRECT_COMMON)
    | (1 << LAYOUT_DIRECT_GENERIC_READ)
    | (1 << LAYOUT_COMPUTE_COMMON)
    | (1 << LAYOUT_COMPUTE_GENERIC_READ);

#[inline(always)]
fn is_multi_access_layout(layout: u32) -> bool {
    (layout == LAYOUT_UNDEFINED) | ((layout < 32) && ((MULTI_ACCESS_LAYOUT_MASK >> layout) & 1) != 0)
}

#[inline(always)]
fn is_tex_readonly_access(a: u32) -> bool {
    a != ACCESS_COMMON && a != ACCESS_NO_ACCESS && (a & !TEX_READ_ONLY_ACCESS) == 0
}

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
        && range_covers(big.sub, small.sub)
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

    // Case 4: `A -> B` followed by `B -> C` across concrete single-purpose layouts
    // (never crosses `COMMON`, `GENERIC_READ`, or `UNDEFINED`).
    if !is_multi_access_layout(a) && !is_multi_access_layout(b) && !is_multi_access_layout(c) {
        return Some(Texture {
            sync: [prev.sync[0], next.sync[1]],
            access: [prev.access[0], next.access[1]],
            layout: [a, c],
            ..prev
        });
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
            if (sync & (SYNC_COPY | SYNC_ALL)) != 0 {
                exact_sync |= SYNC_COPY;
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
/// Note on telemetry (`textures_narrowed=0.0/f` in live the v1.0.2.1 game runs): ~96% of title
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
        globals.clear();
        globals.push(FULL);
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

/// Drops no-ops, collapses on `FULL`, and subsumes/merges zero-false-dep global barriers
/// in place (honoring the NVIDIA `SYNC_COPY + ACCESS_COMMON` guard) and records `C_GLOBALS_MERGED`.
///
/// Note on telemetry (`globals_merged=0.0/f` in live the v1.0.2.1 game runs): scoped buffer, multi,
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

    // 3. Textures: narrow single-purpose `SYNC_ALL`, elide pure same-layout RAR, dedup same-sub.
    let t_before = textures.len();
    if t_before > 0 {
        let mut out = 0usize;
        for i in 0..t_before {
            let mut t = textures[i];
            if is_tex_readonly_noop(&t) {
                stats.textures_rar += 1;
                continue;
            }
            if narrow_tex && narrow_texture_in_place(&mut t, allow_common_layout_narrow, is_compute) {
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
        // Drop any texture that folded into a pure RAR same-layout no-op (e.g. SRV->COPY_SRC->SRV).
        if stats.textures_reduced > 0 {
            let before_rar = out;
            let mut kept = 0usize;
            for i in 0..out {
                if is_tex_readonly_noop(&textures[i]) {
                    continue;
                }
                if kept != i {
                    textures[kept] = textures[i];
                }
                kept += 1;
            }
            stats.textures_rar += (before_rar - kept) as u32;
            out = kept;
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

/// Coalesces and records a slice of consecutive folded `Batch`es (e.g. `host.rs`
/// `PreludeWork::TitleBarriers`) with zero per-frame heap allocations via TLS scratch.
pub(super) fn record_batches(list7: &ID3D12GraphicsCommandList7, batches: &[Batch]) {
    if batches.is_empty() {
        return;
    }
    if !on() || batches.len() == 1 {
        for batch in batches {
            batch.record(list7);
        }
        return;
    }
    thread_local! {
        static SCRATCH: std::cell::RefCell<BatchScratch> = Default::default();
    }
    SCRATCH.with_borrow_mut(|s| {
        s.clear();
        let mut emitted = 0usize;
        for batch in batches {
            if batch.globals.is_empty() && batch.buffers.is_empty() && batch.textures.is_empty() {
                continue;
            }
            if s.is_empty() {
                s.globals.extend_from_slice(&batch.globals);
                s.buffers.extend_from_slice(&batch.buffers);
                s.textures.extend_from_slice(&batch.textures);
                continue;
            }
            if !try_merge_slices(
                &mut s.globals,
                &mut s.buffers,
                &mut s.textures,
                &mut s.plan,
                &batch.globals,
                &batch.buffers,
                &batch.textures,
            ) {
                optimize_batch_for(&mut s.globals, &mut s.buffers, &mut s.textures, false, false);
                if !s.is_empty() {
                    super::record(list7, &s.globals, &s.buffers, &s.textures);
                    emitted += 1;
                }
                s.clear();
                s.globals.extend_from_slice(&batch.globals);
                s.buffers.extend_from_slice(&batch.buffers);
                s.textures.extend_from_slice(&batch.textures);
            }
        }
        if !s.is_empty() {
            optimize_batch_for(&mut s.globals, &mut s.buffers, &mut s.textures, false, false);
            if !s.is_empty() {
                super::record(list7, &s.globals, &s.buffers, &s.textures);
                emitted += 1;
            }
            s.clear();
        }
        count(C_BATCHES_SAVED, batches.len().saturating_sub(emitted) as u64);
    });
}

// ---- Alias-safe SYNC_SPLIT hoisting helpers ---------------------------------

/// Returns `true` iff `tex` may be split into a `SYNC_SPLIT` Begin/End pair across
/// intervening non-graphics dispatches/barriers whose backing alias spans are listed
/// in `intervening_spans`.
///
/// Respects `discard_zero::meet` so textures sharing a `pooled_span` (same `ID3D12Heap`
/// slab) or unknown `None` span are never hoisted across each other, while disjoint
/// `committed_span`s or distinct heap spans may be hoisted safely.
#[allow(dead_code)]
pub(super) fn can_split_across(
    tex: &Texture,
    tex_span: Span,
    intervening_spans: &[Span],
    intervening_has_discard: bool,
    intervening_has_gfx: bool,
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
        || (tex.sync[1] & !SPLIT_GFX_ONLY_AFTER) != 0
    {
        return false;
    }
    !intervening_spans.iter().any(|&other| meet(tex_span, other))
}

/// Splits a validated texture barrier into matching D3D12 Enhanced Barriers `SYNC_SPLIT`
/// `(begin, end)` halves sharing identical `access`, `layout`, `resource`, and `sub`.
#[allow(dead_code)]
#[inline]
pub(super) fn hoist_split_pair(tex: Texture) -> (Texture, Texture) {
    let begin = Texture { sync: [tex.sync[0], SYNC_SPLIT], flags: 0, ..tex };
    let end = Texture { sync: [SYNC_SPLIT, tex.sync[1]], flags: 0, ..tex };
    (begin, end)
}

// ---- RTAS / SYNC_RAYTRACING evaluation helper -------------------------------

/// Computes the exact post-build `SYNC_BUILD_RTAS` / `SYNC_COPY_RTAS` / `SYNC_RAYTRACING`
/// consumer sync scope for a ray-tracing acceleration-structure build barrier.
///
/// Note (`rtpar.rs` evaluation): in the Wave D `ngfx` trace, `layer: ray-tracing structure
/// builds` is the #1 `layer:*` WFI site (`0.237 ms` WFI, `22 go_idle`, `12 subchsw`),
/// largely because `rtpar::post_global` unconditionally sets
/// `SYNC_ALL_SHADING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS | SYNC_COPY` on Direct lists and
/// settles via `record_plain` ahead of `loom::Pending`. For a BLAS-only batch whose next
/// consumer on the same list is a TLAS build or compaction copy, narrowing `SyncAfter` to
/// `SYNC_BUILD_RTAS | SYNC_COPY_RTAS` (preserving `SYNC_RAYTRACING` / shading once a TLAS
/// or `DispatchRays` / `RayQuery` follows) avoids stalling unrelated graphics shaders.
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
    if has_split(g.sync) || (g.sync[0] & RTAS_BUILD_STAGE) == 0 {
        return g;
    }
    if is_blas_only && next_is_tlas_build_only && (g.sync[1] & SYNC_ALL) == 0 {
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
        if (g.sync[1] & SYNC_ALL) == 0 {
            g.sync[1] &= !SYNC_ALL_SHADING;
            g.sync[1] |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | RTAS_BUILD_STAGE;
        }
    } else if has_dispatch_rays && (g.sync[1] & SYNC_ALL) == 0 {
        g.sync[1] |= SYNC_RAYTRACING | RTAS_BUILD_STAGE;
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

/// Begins a D3D12 Render Pass strictly when `tier >= 1` and [`on`] is enabled.
/// Guaranteed no-op returning `false` when `tier == 0` (no COM cast, no D3D12 call).
///
/// # Safety
/// When `tier >= 1`, `list7` must be an open `DIRECT` command list with no active render
/// pass, and all descriptors in `desc` must reference valid, live RTV/DSV handles in
/// matching layouts until [`end_render_pass_if_active`] is called.
#[allow(dead_code)]
pub(super) unsafe fn begin_render_pass_if_supported(
    list7: &ID3D12GraphicsCommandList7,
    tier: i32,
    desc: &RenderPassDesc<'_>,
) -> bool {
    let has_targets = !desc.rtvs.is_empty() || desc.dsv.is_some();
    if !render_pass_supported_for_tier(tier, on(), has_targets, false, false) {
        return false;
    }
    let Ok(list4) = list7.cast::<ID3D12GraphicsCommandList4>() else {
        return false;
    };
    let rtvs = (!desc.rtvs.is_empty()).then_some(desc.rtvs);
    let dsv = desc.dsv.map(|d| d as *const D3D12_RENDER_PASS_DEPTH_STENCIL_DESC);
    // SAFETY: caller guarantees open direct list and valid descriptors; tier >= 1 verified.
    unsafe { list4.BeginRenderPass(rtvs, dsv, desc.flags) };
    true
}

/// Closes a render pass previously opened by [`begin_render_pass_if_supported`].
/// No-op when `active` is `false`.
///
/// # Safety
/// When `active` is `true`, `list7` must currently be inside a render pass started on it.
#[allow(dead_code)]
pub(super) unsafe fn end_render_pass_if_active(list7: &ID3D12GraphicsCommandList7, active: bool) {
    if !active {
        return;
    }
    if let Ok(list4) = list7.cast::<ID3D12GraphicsCommandList4>() {
        // SAFETY: caller guarantees `list7` has an active render pass.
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
    fn rar_elision_drops_pure_read_to_read_across_stages() {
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
        assert_eq!(stats.textures_rar, 2);
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE]);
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
    fn roundtrip_srv_copy_srv_elides_while_rt_srv_rt_preserves_waw_and_merge_is_atomic() {
        // SRV -> COPY_SRC -> SRV with zero intervening work folds to pure RAR and elides.
        let mut t_rar = vec![
            tex([SYNC_PIXEL_SHADING, SYNC_COPY], [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE], [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE], 0x10),
            tex([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE], [LAYOUT_COPY_SOURCE, LAYOUT_SHADER_RESOURCE], 0x10),
        ];
        let stats = optimize_batch(&mut Vec::new(), &mut Vec::new(), &mut t_rar, false);
        assert!(t_rar.is_empty());
        assert_eq!(stats.textures_rar, 1);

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
        // Compute list replaces ALL_SHADING with COMPUTE_SHADING, never OR-ing onto SYNC_ALL.
        let compute = narrow_rtas_sync(base, false, true, false, false);
        assert_eq!(compute.sync[1] & SYNC_ALL_SHADING, 0);
        assert_ne!(compute.sync[1] & SYNC_COMPUTE_SHADING, 0);
        let compute_all = Global { sync: [SYNC_BUILD_RTAS, SYNC_ALL], ..base };
        assert_eq!(narrow_rtas_sync(compute_all, false, true, false, false).sync[1], SYNC_ALL);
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
        assert_eq!(t[3].sync, [SYNC_ALL_SHADING | SYNC_COPY, SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY]);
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
}
