//! The title's barrier groups and the layer's own waits on host lists.
//!
//! GNU GPL v3 §7(b) attribution notices (GPL-3.0-or-later):
//! - Includes Atlas Package (Atlas, Mid-Layer, Loom) — GPL-3.0-or-later
//! - Contains work from Larp-Lite / L3-vibox (oplite/Larp-Lite),
//!   GPL-3.0-or-later (incl. Enhanced Barrier legality rules from `f1ec81e7`,
//!   `77c68b84`, `5ce74b67`, and compute queue write/discard split `a98daeff`+`2858bbb3`).
//! - Incorporates barrier decoding/narrowing and ordering exclusions adapted from
//!   `VIBox/VIBox` (`c5f0031a`, `8f73d29e`, `bcb2acbd`, `7748fa50`, `b493b51d`, `38e7a8a8`,
//!   GPL-3.0-or-later) and `Delusion Native Trial` (9.6).
//! - Incorporates discard-zero classification (`barriers/discard_zero.rs`,
//!   `barriers/discard_classes.txt`) adapted from `PengVIn`
//!   (`rad:z2K8fticzSEZb5PF9YDFk2GHY3V3b`, GPL-3.0-or-later; outside `Hufflez` carve-out `57ef5d039`).
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::host::HostList;

mod copybatch;
mod deep;
pub(crate) mod discard_zero;
pub(crate) mod graph;
mod loom;
mod rtpar;
#[cfg(test)]
mod s3_fastclear_test;

pub(crate) use loom::ListState as LoomState;
pub(crate) use loom::{
    dispatch as loom_dispatch, dispatch_raytracing as loom_dispatch_raytracing,
    flush_with_textures as loom_flush_with_textures, layer as loom_layer, opened as loom_opened,
    push_textures as loom_push_textures, second as loom_second, work as loom_work,
};
pub(crate) use rtpar::{
    Prep as RtPrep, defer as rt_defer, defer_copy as rt_defer_copy, on as rt_parallel,
    prepare as rt_prepare, prepare_copy as rt_prepare_copy, settle as rt_settle,
};

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = D3D12_BARRIER_SYNC_DRAW.0 as u32;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32;
pub(crate) const SYNC_PIXEL_SHADING: u32 = D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
pub(crate) const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_RESOLVE: u32 = D3D12_BARRIER_SYNC_RESOLVE.0 as u32;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: u32 = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;
pub(crate) const SYNC_CLEAR_UAV: u32 = 0x8000;
const SYNC_BUILD_RTAS: u32 = 0x80_0000;
const SYNC_COPY_RTAS: u32 = 0x100_0000;
pub(crate) const SYNC_SPLIT: u32 = D3D12_BARRIER_SYNC_SPLIT.0 as u32;

/// Expands hierarchical D3D12 `D3D12_BARRIER_SYNC` umbrella bits (`DRAW`,
/// `ALL_SHADING`, `NON_PIXEL_SHADING`) into the concrete stage bits they cover
/// so cross-sync barrier subsumption (`#1485`, OceanDrive `58d4718`) works
/// without false positives or negatives.
const SYNC_DRAW_EXPAND: u32 =
    SYNC_INDEX_INPUT | SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET;
const SYNC_ALL_SHADING_EXPAND: u32 =
    SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_NON_PIXEL_SHADING;
const SYNC_NON_PIXEL_EXPAND: u32 = SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;

#[inline(always)]
pub(super) const fn expand_sync(s: u32) -> u32 {
    let d = 0u32.wrapping_sub(((s & SYNC_DRAW) != 0) as u32);
    let a = 0u32.wrapping_sub(((s & SYNC_ALL_SHADING) != 0) as u32);
    let n = 0u32.wrapping_sub(((s & SYNC_NON_PIXEL_SHADING) != 0) as u32);
    s | (d & SYNC_DRAW_EXPAND) | (a & SYNC_ALL_SHADING_EXPAND) | (n & SYNC_NON_PIXEL_EXPAND)
}

#[inline(always)]
fn sync_covers(have: u32, need: u32) -> bool {
    // `SYNC_SPLIT` is a distinct half-barrier token: never subsume or elide across it.
    if ((have | need) & SYNC_SPLIT) != 0 {
        return have == need;
    }
    let trivial = ((have & SYNC_ALL) != 0) | (need == SYNC_NONE);
    let need_all = (need & SYNC_ALL) != 0;
    trivial | ((!need_all) & ((expand_sync(need) & !expand_sync(have)) == 0))
}

#[inline(always)]
fn access_covers(have: u32, need: u32) -> bool {
    let is_no = need == ACCESS_NO_ACCESS;
    let normal = (have == ACCESS_COMMON) | ((need != ACCESS_COMMON) & ((need & !have) == 0));
    if is_no { have == ACCESS_NO_ACCESS } else { normal }
}

/// Per-list active shader stage bits (`P12A`, ReVIctory `4a2872c`/`2f5a326`).
pub(crate) const STAGE_COMPUTE: u8 = 1 << 0;
pub(crate) const STAGE_GFX_READ: u8 = 1 << 1;
pub(crate) const STAGE_GFX_UAV: u8 = 1 << 2;
pub(crate) const STAGE_CLEAR_UAV: u8 = 1 << 3;
pub(crate) const STAGE_ALL: u8 = STAGE_COMPUTE | STAGE_GFX_READ | STAGE_GFX_UAV | STAGE_CLEAR_UAV;
const DRAINED_GFX_READ_TO_CS: u8 = 1 << 4;
const DRAINED_GFX_UAV_TO_CS: u8 = 1 << 5;
const DRAINED_CLEAR_TO_CS: u8 = 1 << 6;
/// `V4-D4`: set only when DXR 1.2 SER `DispatchRays` executes on a list so
/// `SyncBefore` narrowing/widening retains `SYNC_RAYTRACING` alongside
/// `SYNC_COMPUTE_SHADING` (never set on regular compute lists; reset with `STAGE_ALL`).
const STAGE_RAYTRACING: u8 = 1 << 7;

/// Packed relaxed cache of hot barrier env switches (bit 15 = initialized).
static BARRIER_FLAGS: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);
const BF_DEDUP_GLOBAL: u16 = 1 << 0;
const BF_NARROW: u16 = 1 << 1;
const BF_SCOPED_INDIRECT_WIDEN: u16 = 1 << 2;
const BF_SCOPED_TWIN: u16 = 1 << 3;
const BF_SCOPED_BUFFER: u16 = 1 << 4;
const BF_SCOPED_MULTI: u16 = 1 << 5;
const BF_EXACT_BARRIER_SYNC: u16 = 1 << 6;
const BF_SYNC_DECODE: u16 = 1 << 7;
const BF_WAR_NO_ACCESS: u16 = 1 << 8;
const BF_INIT: u16 = 1 << 15;

#[cold]
#[inline(never)]
fn init_barrier_flags() -> u16 {
    static INIT: std::sync::OnceLock<u16> = std::sync::OnceLock::new();
    *INIT.get_or_init(|| {
        let env_default_on = |name: &str| {
            !std::env::var(name).is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            })
        };
        let dedup = env_default_on("LARP_DEDUP_GLOBAL_BARRIERS");
        tracing::info!(on = dedup, "barriers: consecutive global barrier deduplication (LARP_DEDUP_GLOBAL_BARRIERS)");
        let narrow = env_default_on("LARP_NARROW_BARRIERS");
        tracing::info!(on = narrow, "barriers: per-list stage tracking SyncBefore narrowing (LARP_NARROW_BARRIERS)");
        let scoped_widen = env_default_on("LARP_SCOPED_INDIRECT_WIDEN");
        tracing::info!(on = scoped_widen, "barriers: scoped indirect compute-helper widening (LARP_SCOPED_INDIRECT_WIDEN)");
        let scoped_twin = env_default_on("LARP_SCOPED_TWIN_BARRIER");
        tracing::info!(on = scoped_twin, "barriers: resource-scoped depth-twin UAV barriers (LARP_SCOPED_TWIN_BARRIER)");
        let scoped_buf = env_default_on("LARP_SCOPED_BUFFER_BARRIER");
        if scoped_buf {
            tracing::info!("barriers: LARP_SCOPED_BUFFER_BARRIER=1, using resource-scoped D3D12_BUFFER_BARRIERs");
        }
        let scoped_multi = true;
        tracing::info!(on = scoped_multi, "barriers: multi-copy scoped buffer barriers & non-UAV depth-twin elision (LARP_SCOPED_MULTI_BARRIER)");
        let exact_sync = true;
        tracing::info!(on = exact_sync, "barriers: per-resource exact SyncBefore narrowing & UAV elision (LARP_EXACT_BARRIER_SYNC)");
        let sync_decode = true;
        tracing::info!(on = sync_decode, "barriers: Scarlett D3D12XBOX_SYNC_FLAGS decode, metadata-only & legacy RAR buffer skip (LARP_SYNC_DECODE)");
        // W10A-2 triage (Bucket 4/1 on Windows NVIDIA D3D12): narrowing WAR `SRV -> UAV`
        // buffer barriers to `ACCESS_NO_ACCESS` (`[NO_ACCESS, NO_ACCESS]` global or
        // `[NO_ACCESS, after]` scoped) blows out auto-exposure (solid grey noon `scene-00`,
        // over-exposed night `scene-01`) even with `SCOPED_BUFFER_BARRIER=0`, `EXPOSURE_WAIT=1`,
        // and `NARROW=EXACT=LOOM=DEEP=0`. Pure RAR elision remains ON; keep `LARP_WAR_NO_ACCESS`
        // opt-in (`=1`) until a safe per-driver/per-resource contract is proven.
        let war_no_access = std::env::var("LARP_WAR_NO_ACCESS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        });
        tracing::info!(on = war_no_access, "barriers: enhanced buffer barrier WAR execution-only NO_ACCESS narrowing (LARP_WAR_NO_ACCESS, opt-in)");
        let mut bits = BF_INIT;
        if dedup { bits |= BF_DEDUP_GLOBAL; }
        if narrow { bits |= BF_NARROW; }
        if scoped_widen { bits |= BF_SCOPED_INDIRECT_WIDEN; }
        if scoped_twin { bits |= BF_SCOPED_TWIN; }
        if scoped_buf { bits |= BF_SCOPED_BUFFER; }
        if scoped_multi { bits |= BF_SCOPED_MULTI; }
        if exact_sync { bits |= BF_EXACT_BARRIER_SYNC; }
        if sync_decode { bits |= BF_SYNC_DECODE; }
        if war_no_access { bits |= BF_WAR_NO_ACCESS; }
        BARRIER_FLAGS.store(bits, std::sync::atomic::Ordering::Release);
        bits
    })
}

#[inline(always)]
fn barrier_flags() -> u16 {
    let f = BARRIER_FLAGS.load(std::sync::atomic::Ordering::Relaxed);
    if f != 0 { f } else { init_barrier_flags() }
}

/// W10A-1 (`LARP_SYNC_DECODE`, default ON; `0`/`off`/`false`/`no` disables):
/// decodes Scarlett `D3D12XBOX_SYNC_FLAGS` on pipeline sync 0x420, honors
/// `PREVENT_PIPELINE_FLUSH` on metadata-only legacy transitions, and skips
/// legacy global UAV fallbacks on pure read-to-read buffer transitions.
#[inline(always)]
pub(crate) fn sync_decode_enabled() -> bool {
    (barrier_flags() & BF_SYNC_DECODE) != 0
}

/// True when global barrier `g` adds no new sync/access ordering over an
/// immediately preceding global barrier `prev` with zero intervening GPU work.
#[inline]
pub(crate) fn global_subsumed_by(g: Global, prev: Global) -> bool {
    // `SYNC_SPLIT` marks an unpaired half-barrier token: never subsume across
    // or wipe it, even when paired with `FULL` (`60-vodka-rdna 0bedec2`).
    if ((g.sync[0] | g.sync[1] | prev.sync[0] | prev.sync[1]) & SYNC_SPLIT) != 0 {
        return false;
    }
    if g == prev || prev == FULL {
        return true;
    }
    sync_covers(prev.sync[0], g.sync[0])
        && sync_covers(prev.sync[1], g.sync[1])
        && access_covers(prev.access[0], g.access[0])
        && access_covers(prev.access[1], g.access[1])
}

#[inline]
fn buffer_subsumed_by(b: Buffer, prev: Buffer) -> bool {
    b.resource == prev.resource
        && sync_covers(prev.sync[0], b.sync[0])
        && sync_covers(prev.sync[1], b.sync[1])
        && access_covers(prev.access[0], b.access[0])
        && access_covers(prev.access[1], b.access[1])
}

/// Default ON (`LARP_SCOPED_INDIRECT_WIDEN=0` disables): skip widening all
/// ~130/frame title `EXECUTE_INDIRECT` barriers to `COMPUTE_SHADING |
/// SHADER_RESOURCE`; instead emit a resource-scoped `D3D12_BUFFER_BARRIER`
/// (`clamp_before`) right before the ~10/frame helper compute dispatches
/// (`expand_rect_draw`, `bound_split`, or `diag` `record_check`).
#[inline(always)]
pub(crate) fn scoped_indirect_widen_enabled() -> bool {
    (barrier_flags() & BF_SCOPED_INDIRECT_WIDEN) != 0
}

/// V2 Loop 2A (`LARP_SCOPED_TWIN_BARRIER`, default ON; `0`/`off`/`false` disables):
/// replace global (often `ANY_ACCESS`-widened) barriers on depth-twin UAV transitions
/// with resource-scoped `D3D12_RESOURCE_BARRIER_TYPE_UAV` barriers directly on
/// `twin.colour` and optional `twin.plane` (`kept as global barriers` -> `0.0/f`).
#[inline(always)]
fn scoped_twin_barrier_enabled() -> bool {
    (barrier_flags() & BF_SCOPED_TWIN) != 0
}

#[inline]
pub(crate) fn stage_state_after_compute(mut st: u8) -> u8 {
    // A compute dispatch scheduled after a GFX->CS barrier means a subsequent
    // CS->* barrier transitively orders those previously drained GFX stages too.
    if st & DRAINED_GFX_READ_TO_CS != 0 {
        st &= !(STAGE_GFX_READ | DRAINED_GFX_READ_TO_CS);
    }
    if st & DRAINED_GFX_UAV_TO_CS != 0 {
        st &= !(STAGE_GFX_UAV | DRAINED_GFX_UAV_TO_CS);
    }
    if st & DRAINED_CLEAR_TO_CS != 0 {
        st &= !(STAGE_CLEAR_UAV | DRAINED_CLEAR_TO_CS);
    }
    st | STAGE_COMPUTE
}

/// Stage mask after DXR 1.2 SER `DispatchRays`: sets `STAGE_RAYTRACING` (and
/// `STAGE_COMPUTE`) while clearing unconsumed `DRAINED_*_TO_CS` bits without
/// dropping `STAGE_GFX_*` (since `DispatchRays` executes in `SYNC_RAYTRACING`,
/// not `SYNC_COMPUTE_SHADING`).
#[inline]
pub(crate) fn stage_state_after_raytracing(st: u8) -> u8 {
    (st & !(DRAINED_GFX_READ_TO_CS | DRAINED_GFX_UAV_TO_CS | DRAINED_CLEAR_TO_CS))
        | STAGE_COMPUTE
        | STAGE_RAYTRACING
}

/// Widens a `SyncBefore` mask with `SYNC_RAYTRACING` when `STAGE_RAYTRACING` is
/// active on the list and the barrier names compute-capable shading stages
/// (excluding `SYNC_ALL` and `SYNC_SPLIT`, which must never be OR'd).
#[inline(always)]
fn widen_sync_for_raytracing(sync: u32, st: u8) -> u32 {
    if (st & STAGE_RAYTRACING) != 0
        && (sync & (SYNC_COMPUTE_SHADING | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING)) != 0
        && (sync & (SYNC_ALL | SYNC_SPLIT)) == 0
    {
        sync | SYNC_RAYTRACING
    } else {
        sync
    }
}

#[cold]
#[inline(never)]
fn widen_batch_for_raytracing(
    globals: &mut [Global],
    buffers: &mut [Buffer],
    textures: &mut [Texture],
    st: u8,
) {
    for g in globals.iter_mut() {
        g.sync[0] = widen_sync_for_raytracing(g.sync[0], st);
    }
    for b in buffers.iter_mut() {
        b.sync[0] = widen_sync_for_raytracing(b.sync[0], st);
    }
    for t in textures.iter_mut() {
        t.sync[0] = widen_sync_for_raytracing(t.sync[0], st);
    }
}

/// Whether global barrier `g` drains all prior `DispatchRays` UAV writes to every stage.
#[inline]
pub(super) fn global_drains_raytracing_to_all(g: Global) -> bool {
    let drains_rt = g.sync[0] & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_RAYTRACING) != 0;
    let covers_uav = g.access[0] == ACCESS_COMMON || (g.access[0] & ACCESS_UNORDERED_ACCESS) != 0;
    drains_rt && covers_uav && (g.sync[1] & SYNC_ALL) != 0
}

#[inline]
pub(crate) fn stage_state_after_gfx(mut st: u8, writes_uav: bool) -> u8 {
    st |= STAGE_GFX_READ;
    st &= !DRAINED_GFX_READ_TO_CS;
    if writes_uav {
        st |= STAGE_GFX_UAV;
        st &= !DRAINED_GFX_UAV_TO_CS;
    }
    st
}

const GFX_ONLY_ACCESS: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_RENDER_TARGET
    | ACCESS_DEPTH_STENCIL_WRITE
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ.0 as u32
    | 0x100 // STREAM_OUTPUT
    | 0x1000 // RESOLVE_DEST
    | 0x2000 // RESOLVE_SOURCE
    | 0x1_0000; // SHADING_RATE_SOURCE

/// Narrows `sync_before` on shader barriers when per-list stage tracking proves
/// graphics (or graphics UAV for pure-UAV barriers), compute/RT, or clear-UAV
/// stages are not in flight, preserving non-shader bits such as `SYNC_COPY`
/// while rejecting `SYNC_ALL`, `SYNC_DRAW`, `GFX_ONLY_ACCESS`, and `ACCESS_COMMON`.
#[inline(always)]
fn narrow_sync_before_raw(sync_before: u32, access_before: u32, st: u8) -> (u32, bool) {
    let skip = (sync_before == SYNC_NONE)
        | ((sync_before & (SYNC_ALL | SYNC_DRAW)) != 0)
        | (access_before == ACCESS_COMMON)
        | ((access_before & GFX_ONLY_ACCESS) != 0);
    if skip {
        return (sync_before, false);
    }
    let mut s = sync_before;
    let only_uav = access_before == ACCESS_UNORDERED_ACCESS;
    let gfx_mask = if only_uav { STAGE_GFX_UAV } else { STAGE_GFX_READ | STAGE_GFX_UAV };
    let no_gfx = (st & gfx_mask) == 0;
    let no_cs = (st & (STAGE_COMPUTE | STAGE_RAYTRACING)) == 0;
    let has_broad = (s & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING)) != 0;
    let cs_sync = SYNC_COMPUTE_SHADING
        | if (st & STAGE_RAYTRACING) != 0 { SYNC_RAYTRACING } else { 0 };
    let mut stage_strip = 0u32;
    if no_gfx {
        if has_broad {
            // Preserve non-shader bits (e.g. `SYNC_COPY` added by `side()` on SRV textures).
            s = (s & !(SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING)) | cs_sync;
        }
        stage_strip = SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING;
    } else if no_cs {
        if has_broad {
            let gfx_sync = if (s & SYNC_ALL_SHADING) != 0 {
                SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING
            } else {
                SYNC_VERTEX_SHADING
            };
            s = (s & !(SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING)) | gfx_sync;
        }
        stage_strip = SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    let clear_strip = if ((st & STAGE_CLEAR_UAV) == 0) & ((s & !stage_strip & !SYNC_CLEAR_UAV) != 0) {
        SYNC_CLEAR_UAV
    } else {
        0
    };
    s &= !(stage_strip | clear_strip);
    let keep = (s == SYNC_NONE) | (s == sync_before);
    (if keep { sync_before } else { s }, !keep)
}

#[inline(always)]
fn narrow_sync_before_in_place(g: &mut Global, st: u8) {
    let (s, changed) = narrow_sync_before_raw(g.sync[0], g.access[0], st);
    if changed {
        g.sync[0] = s;
    }
}

#[inline(always)]
fn narrow_buffer_sync_before_in_place(b: &mut Buffer, st: u8) {
    let (s, changed) = narrow_sync_before_raw(b.sync[0], b.access[0], st);
    if changed {
        b.sync[0] = s;
    }
}

#[inline(always)]
fn narrow_texture_sync_before_in_place(t: &mut Texture, st: u8) {
    const COMPUTE_BEFORE_LAYOUT_MASK: u32 = (1 << LAYOUT_UNORDERED_ACCESS)
        | (1 << LAYOUT_SHADER_RESOURCE)
        | (1 << LAYOUT_GENERIC_READ)
        | (1 << LAYOUT_DIRECT_GENERIC_READ);
    let l = t.layout[0];
    let compute_before_layout = (l < 32) & (((COMPUTE_BEFORE_LAYOUT_MASK >> (l & 31)) & 1) != 0);
    let a0 = t.access[0];
    if !(compute_before_layout & (a0 != ACCESS_COMMON)) {
        return;
    }
    let (s, changed) = narrow_sync_before_raw(t.sync[0], a0, st);
    if changed {
        t.sync[0] = s;
    }
}

#[cfg(test)]
fn narrow_sync_before(mut g: Global, st: u8) -> (Global, bool) {
    let (s, changed) = narrow_sync_before_raw(g.sync[0], g.access[0], st);
    if changed {
        g.sync[0] = s;
    }
    (g, changed)
}

/// Safe lock-free texture `SyncBefore` narrowing (Extra-5C-4): narrows shader-only
/// `SyncBefore` on compute-compatible before-layouts when per-list stage tracking
/// proves no graphics shader work is in flight and `access[0]` is explicit (not
/// `ACCESS_COMMON`). Never introduces global barriers or defers barrier emission.
#[cfg(test)]
#[inline(always)]
fn narrow_texture_sync_before(mut t: Texture, st: u8) -> (Texture, bool) {
    const COMPUTE_BEFORE_LAYOUT_MASK: u32 = (1 << LAYOUT_UNORDERED_ACCESS)
        | (1 << LAYOUT_SHADER_RESOURCE)
        | (1 << LAYOUT_GENERIC_READ)
        | (1 << LAYOUT_DIRECT_GENERIC_READ);
    let l = t.layout[0];
    let compute_before_layout = (l < 32) & (((COMPUTE_BEFORE_LAYOUT_MASK >> (l & 31)) & 1) != 0);
    if !(compute_before_layout & (t.access[0] != ACCESS_COMMON)) {
        return (t, false);
    }
    let (s, changed) = narrow_sync_before_raw(t.sync[0], t.access[0], st);
    t.sync[0] = s;
    (t, changed)
}

/// Advances a list's in-flight stage mask after emitting a GLOBAL barrier `g`.
/// Scoped buffer/texture barriers MUST NOT call this (they only drain one resource).
#[inline(always)]
fn advance_stage_state_on_global(st: u8, g: Global) -> u8 {
    let sb = g.sync[0];
    let sa = g.sync[1];
    let ab = g.access[0];
    if (sb == SYNC_NONE) | (sa == SYNC_NONE) {
        return st;
    }
    let drains_gfx = (sb & (SYNC_ALL | SYNC_ALL_SHADING)) != 0
        || (sb & (SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING)) == (SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING);
    let drains_cs = (sb & (SYNC_ALL | SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_COMPUTE_SHADING)) != 0;
    let drains_clear = (sb & (SYNC_ALL | SYNC_CLEAR_UAV)) != 0;
    let covers_uav = (ab == ACCESS_COMMON) | ((ab & ACCESS_UNORDERED_ACCESS) != 0);
    let covers_read = (ab == ACCESS_COMMON)
        | ((ab & (ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER | ACCESS_UNORDERED_ACCESS)) != 0);

    let clear_mask = if drains_gfx & covers_read { STAGE_GFX_READ | DRAINED_GFX_READ_TO_CS } else { 0 }
        | if drains_gfx & covers_uav { STAGE_GFX_UAV | DRAINED_GFX_UAV_TO_CS } else { 0 }
        | if drains_cs & covers_uav { STAGE_COMPUTE } else { 0 }
        | if drains_clear & covers_uav { STAGE_CLEAR_UAV | DRAINED_CLEAR_TO_CS } else { 0 }
        | if global_drains_raytracing_to_all(g) { STAGE_RAYTRACING } else { 0 };
    let set_mask = if drains_gfx & covers_read & ((st & STAGE_GFX_READ) != 0) {
        DRAINED_GFX_READ_TO_CS
    } else {
        0
    } | if drains_gfx & covers_uav & ((st & STAGE_GFX_UAV) != 0) {
        DRAINED_GFX_UAV_TO_CS
    } else {
        0
    } | if drains_clear & covers_uav & ((st & STAGE_CLEAR_UAV) != 0) {
        DRAINED_CLEAR_TO_CS
    } else {
        0
    };
    if (sa & SYNC_ALL) != 0 {
        st & !clear_mask
    } else if (sa & (SYNC_COMPUTE_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_ALL_SHADING)) != 0 {
        st | set_mask
    } else {
        st
    }
}

const FLAG_UAV_CLEAN: u8 = 1 << 0;
const FLAG_SRV_CLEAN: u8 = 1 << 1;

const FLAT_INIT_CAP: usize = 64;
const FLAT_MAX_KEEP_CAP: usize = 512;

#[inline(always)]
fn flat_hash(key: usize, shift: u32, mask: usize) -> usize {
    ((key as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - shift)) as usize & mask
}

#[derive(Clone, Copy, Default)]
struct TrackedEntry {
    stage_gen: u32,
    call_seq: u32,
    sync_before: u32,
    access_before: u32,
    sync_after: u32,
    access_after: u32,
    cs_epoch: u32,
    gfx_read_epoch: u32,
    gfx_uav_epoch: u32,
    flags: u8,
}

impl TrackedEntry {
    #[inline(always)]
    fn uav_clean(self) -> bool {
        (self.flags & FLAG_UAV_CLEAN) != 0
    }

    #[inline(always)]
    fn srv_clean(self) -> bool {
        (self.flags & FLAG_SRV_CLEAN) != 0
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct BufSlot {
    stamp: u32,
    key: usize,
    entry: TrackedEntry,
}

#[repr(C, align(64))]
#[derive(Default)]
struct TexSlot {
    stamp: u32,
    whole_valid: bool,
    tex_raw: usize,
    whole: TrackedEntry,
    subs: Option<Box<Vec<([u32; 6], TrackedEntry)>>>,
}

impl TexSlot {
    #[inline(always)]
    fn subs_is_empty(&self) -> bool {
        self.subs.as_deref().is_none_or(Vec::is_empty)
    }
}

const _: () = assert!(size_of::<BufSlot>() == 64 && size_of::<TexSlot>() == 64);

#[derive(Clone, Copy)]
struct BufPass {
    title_key: usize,
    slot_idx: u32,
    orig_sync0: u32,
    prev_flags: u8,
    elided: bool,
    narrowed: bool,
}

#[derive(Clone, Copy)]
struct TexPass {
    slot_idx: u32,
    orig_sync0: u32,
    prev_flags: u8,
    elided: bool,
    narrowed: bool,
}

/// Per-list resource barrier tracker (`LARP_EXACT_BARRIER_SYNC=1`, Phase 15B/16-IV):
/// tracks title-keyed buffers and host textures across barrier calls within a
/// single `DIRECT` command list using generation-stamped flat open-addressed
/// tables (O(1) `clear()`, zero per-call re-hashing on hits) to narrow
/// `SYNC_ALL_SHADING` to the exact producer stage(s) that ran since the
/// resource's prior barrier and elide redundant same-list `UAV -> UAV` barriers
/// with zero intervening writers.
pub(crate) struct ListBarrierTracker {
    buf_slots: Option<Box<[BufSlot]>>,
    buf_stamp: u32,
    buf_len: usize,
    tex_slots: Option<Box<[TexSlot]>>,
    tex_stamp: u32,
    tex_len: usize,
    sub_dirty_slots: Vec<u16>,
    call_seq: u32,
    buf_pass: Vec<BufPass>,
    tex_pass: Vec<TexPass>,
}

impl Default for ListBarrierTracker {
    fn default() -> Self {
        Self {
            buf_slots: None,
            buf_stamp: 1,
            buf_len: 0,
            tex_slots: None,
            tex_stamp: 1,
            tex_len: 0,
            sub_dirty_slots: Vec::new(),
            call_seq: 0,
            buf_pass: Vec::new(),
            tex_pass: Vec::new(),
        }
    }
}

#[inline]
const fn is_all_subresources(sub: [u32; 6]) -> bool {
    sub[1] == 0 && sub[0] == WHOLE[0]
}

#[inline]
fn sub_ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b || is_all_subresources(a) || is_all_subresources(b) {
        return true;
    }
    if a[1] == 0 && b[1] == 0 {
        return a[0] == b[0];
    }
    if a[1] > 0 && b[1] > 0 {
        let overlap = |s0: u32, c0: u32, s1: u32, c1: u32| {
            s0 < s1.saturating_add(c1) && s1 < s0.saturating_add(c0)
        };
        return overlap(a[0], a[1], b[0], b[1])
            && overlap(a[2], a[3].max(1), b[2], b[3].max(1))
            && overlap(a[4], a[5].max(1), b[4], b[5].max(1));
    }
    // Single subresource index vs ranged box without texture shape: conservative.
    true
}

#[inline]
fn narrow_exact_sync_before(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    entry: TrackedEntry,
    cs_epoch: u32,
    gfx_read_epoch: u32,
    gfx_uav_epoch: u32,
) -> Option<u32> {
    if access_before == ACCESS_COMMON
        || (access_before & GFX_ONLY_ACCESS) != 0
        || (sync_before & (SYNC_ALL | SYNC_DRAW)) != 0
        || (sync_before & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING)) == 0
    {
        return None;
    }
    let uav_need = (access_before & ACCESS_UNORDERED_ACCESS) != 0;
    let srv_need = (access_before & (ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER)) != 0;
    if !(uav_need || srv_need) || (uav_need && !entry.uav_clean()) || (srv_need && !entry.srv_clean()) {
        return None;
    }
    let cs_ran = cs_epoch > entry.cs_epoch;
    let gfx_ran = (uav_need && gfx_uav_epoch > entry.gfx_uav_epoch)
        || (srv_need && gfx_read_epoch > entry.gfx_read_epoch);
    if cs_ran
        && !gfx_ran
        && (sync_covers(entry.sync_after, sync_after)
            || sync_covers(entry.sync_after, SYNC_COMPUTE_SHADING))
    {
        let non_shader = sync_before
            & !(SYNC_ALL_SHADING
                | SYNC_NON_PIXEL_SHADING
                | SYNC_VERTEX_SHADING
                | SYNC_PIXEL_SHADING);
        let narrowed = non_shader | SYNC_COMPUTE_SHADING;
        (narrowed != sync_before).then_some(narrowed)
    } else if !cs_ran
        && gfx_ran
        && (sync_covers(entry.sync_after, sync_after)
            || sync_covers(entry.sync_after, SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING))
    {
        let has_all = (sync_before & SYNC_ALL_SHADING) != 0;
        let non_shader = sync_before
            & !(SYNC_ALL_SHADING
                | SYNC_NON_PIXEL_SHADING
                | SYNC_COMPUTE_SHADING);
        let gfx_bits = if has_all {
            SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING
        } else {
            SYNC_VERTEX_SHADING
        };
        let narrowed = non_shader | gfx_bits;
        (narrowed != sync_before).then_some(narrowed)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn make_buf_entry(
    b: Buffer,
    orig_sync0: u32,
    narrowed: bool,
    prev_flags: u8,
    stage_gen: u32,
    call_seq: u32,
    cs_epoch: u32,
    gfx_read_epoch: u32,
    gfx_uav_epoch: u32,
) -> TrackedEntry {
    let effective_sync0 = if narrowed { orig_sync0 } else { b.sync[0] };
    let prev_uav_clean = (prev_flags & FLAG_UAV_CLEAN) != 0;
    let prev_srv_clean = (prev_flags & FLAG_SRV_CLEAN) != 0;
    let entered_uav = (b.access[1] & ACCESS_UNORDERED_ACCESS) != 0
        && b.access[0] != ACCESS_COMMON
        && (b.access[0] & ACCESS_UNORDERED_ACCESS) == 0;
    let uav_clean = entered_uav
        || (sync_covers(b.sync[0], SYNC_ALL_SHADING)
            && access_covers(b.access[0], ACCESS_UNORDERED_ACCESS))
        || (narrowed && prev_uav_clean && access_covers(b.access[0], ACCESS_UNORDERED_ACCESS));
    let entered_srv = (b.access[1] & (ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER)) != 0
        && b.access[0] != ACCESS_COMMON
        && (b.access[0] & (ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER)) == 0;
    let srv_clean = entered_srv
        || (sync_covers(b.sync[0], SYNC_ALL_SHADING)
            && access_covers(b.access[0], ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER))
        || (narrowed
            && prev_srv_clean
            && (b.access[0] & (ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER)) != 0);
    let mut flags = 0u8;
    if uav_clean {
        flags |= FLAG_UAV_CLEAN;
    }
    if srv_clean {
        flags |= FLAG_SRV_CLEAN;
    }
    TrackedEntry {
        stage_gen,
        call_seq,
        sync_before: effective_sync0,
        access_before: b.access[0],
        sync_after: b.sync[1],
        access_after: b.access[1],
        cs_epoch,
        gfx_read_epoch,
        gfx_uav_epoch,
        flags,
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn make_tex_entry(
    t: Texture,
    orig_sync0: u32,
    narrowed: bool,
    prev_flags: u8,
    stage_gen: u32,
    cs_epoch: u32,
    gfx_read_epoch: u32,
    gfx_uav_epoch: u32,
) -> TrackedEntry {
    let is_srv_layout = |l: u32| {
        matches!(l, LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ)
    };
    let prev_uav_clean = (prev_flags & FLAG_UAV_CLEAN) != 0;
    let prev_srv_clean = (prev_flags & FLAG_SRV_CLEAN) != 0;
    let entered_uav = t.layout[1] == LAYOUT_UNORDERED_ACCESS
        && t.layout[0] != LAYOUT_UNORDERED_ACCESS
        && (!matches!(t.layout[0], LAYOUT_COMMON | LAYOUT_DIRECT_COMMON)
            || (t.access[0] != ACCESS_COMMON && (t.access[0] & ACCESS_UNORDERED_ACCESS) == 0));
    let uav_clean = entered_uav
        || (sync_covers(t.sync[0], SYNC_ALL_SHADING)
            && access_covers(t.access[0], ACCESS_UNORDERED_ACCESS))
        || (narrowed && prev_uav_clean && access_covers(t.access[0], ACCESS_UNORDERED_ACCESS));
    let entered_srv = is_srv_layout(t.layout[1])
        && !is_srv_layout(t.layout[0])
        && (!matches!(t.layout[0], LAYOUT_COMMON | LAYOUT_DIRECT_COMMON)
            || (t.access[0] != ACCESS_COMMON && (t.access[0] & ACCESS_SHADER_RESOURCE) == 0));
    let srv_clean = entered_srv
        || (sync_covers(t.sync[0], SYNC_ALL_SHADING)
            && access_covers(t.access[0], ACCESS_SHADER_RESOURCE))
        || (narrowed && prev_srv_clean && (t.access[0] & ACCESS_SHADER_RESOURCE) != 0);
    let effective_sync0 = if narrowed { orig_sync0 } else { t.sync[0] };
    let mut flags = 0u8;
    if uav_clean {
        flags |= FLAG_UAV_CLEAN;
    }
    if srv_clean {
        flags |= FLAG_SRV_CLEAN;
    }
    TrackedEntry {
        stage_gen,
        call_seq: 0,
        sync_before: effective_sync0,
        access_before: t.access[0],
        sync_after: t.sync[1],
        access_after: t.access[1],
        cs_epoch,
        gfx_read_epoch,
        gfx_uav_epoch,
        flags,
    }
}

#[inline]
fn lookup_tex_prev(slot: &TexSlot, sub: [u32; 6], stage_gen: u32) -> Option<TrackedEntry> {
    let entry = if sub == WHOLE {
        slot.whole_valid.then_some(slot.whole)
    } else {
        slot.subs
            .as_deref()
            .and_then(|subs| subs.iter().find(|&&(s, _)| s == sub).map(|&(_, e)| e))
            .or_else(|| slot.whole_valid.then_some(slot.whole))
    };
    entry.filter(|e| e.stage_gen == stage_gen)
}

#[inline]
fn write_tex_slot(
    slot: &mut TexSlot,
    slot_idx: usize,
    sub: [u32; 6],
    entry: TrackedEntry,
    sub_dirty_slots: &mut Vec<u16>,
) {
    if sub == WHOLE {
        if let Some(subs) = slot.subs.as_deref_mut()
            && !subs.is_empty()
        {
            subs.clear();
        }
        slot.whole = entry;
        slot.whole_valid = true;
    } else {
        slot.whole_valid = false;
        let subs = slot.subs.get_or_insert_with(|| Box::new(Vec::new()));
        let was_empty = subs.is_empty();
        if !was_empty {
            subs.retain(|&(s, _)| s == sub || !sub_ranges_overlap(s, sub));
        }
        if let Some((_, existing)) = subs.iter_mut().find(|(s, _)| *s == sub) {
            *existing = entry;
        } else {
            subs.push((sub, entry));
        }
        if was_empty && slot_idx <= u16::MAX as usize {
            sub_dirty_slots.push(slot_idx as u16);
        }
    }
}

impl ListBarrierTracker {
    pub(crate) fn clear(&mut self) {
        if self.buf_slots.as_ref().is_some_and(|s| s.len() > FLAT_MAX_KEEP_CAP) {
            self.buf_slots = None;
            self.buf_stamp = 1;
        } else if let Some(slots) = self.buf_slots.as_mut() {
            self.buf_stamp = self.buf_stamp.wrapping_add(1);
            if self.buf_stamp == 0 {
                for s in slots.iter_mut() {
                    s.stamp = 0;
                }
                self.buf_stamp = 1;
            }
        }
        self.buf_len = 0;
        if self.tex_slots.as_ref().is_some_and(|s| s.len() > FLAT_MAX_KEEP_CAP) {
            self.tex_slots = None;
            self.tex_stamp = 1;
            self.sub_dirty_slots.clear();
        } else if let Some(slots) = self.tex_slots.as_mut() {
            for idx in self.sub_dirty_slots.drain(..) {
                if let Some(subs) = slots[idx as usize].subs.as_deref_mut() {
                    subs.clear();
                }
            }
            self.tex_stamp = self.tex_stamp.wrapping_add(1);
            if self.tex_stamp == 0 {
                for s in slots.iter_mut() {
                    s.stamp = 0;
                }
                self.tex_stamp = 1;
            }
        } else {
            self.sub_dirty_slots.clear();
        }
        self.tex_len = 0;
        self.call_seq = 0;
    }

    #[cold]
    #[inline(never)]
    fn grow_buf_table(&mut self) {
        let new_cap = self
            .buf_slots
            .as_ref()
            .map_or(FLAT_INIT_CAP, |s| s.len().saturating_mul(2));
        let mut new_slots = vec![BufSlot::default(); new_cap].into_boxed_slice();
        let mask = new_cap - 1;
        let shift = new_cap.trailing_zeros();
        let mut live = 0usize;
        if let Some(old_slots) = self.buf_slots.take() {
            let old_stamp = self.buf_stamp;
            for s in old_slots.iter() {
                if s.stamp != old_stamp {
                    continue;
                }
                let mut idx = flat_hash(s.key, shift, mask);
                while new_slots[idx].stamp == 1 {
                    idx = (idx + 1) & mask;
                }
                new_slots[idx] = BufSlot {
                    stamp: 1,
                    key: s.key,
                    entry: s.entry,
                };
                live += 1;
            }
        }
        self.buf_slots = Some(new_slots);
        self.buf_stamp = 1;
        self.buf_len = live;
    }

    #[inline]
    fn find_buf(&self, key: usize) -> Option<u32> {
        let slots = self.buf_slots.as_deref()?;
        let cap = slots.len();
        let mask = cap - 1;
        let shift = cap.trailing_zeros();
        let cur_stamp = self.buf_stamp;
        let mut idx = flat_hash(key, shift, mask);
        loop {
            let s = &slots[idx];
            if s.stamp != cur_stamp {
                return None;
            }
            if s.key == key {
                return Some(idx as u32);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn find_or_insert_buf(&mut self, key: usize) -> (usize, bool, bool) {
        let mut grew = false;
        if self
            .buf_slots
            .as_deref()
            .is_none_or(|slots| (self.buf_len + 1) * 10 > slots.len() * 7)
        {
            self.grow_buf_table();
            grew = true;
        }
        let slots = self.buf_slots.as_deref_mut().unwrap();
        let cap = slots.len();
        let mask = cap - 1;
        let shift = cap.trailing_zeros();
        let cur_stamp = self.buf_stamp;
        let mut idx = flat_hash(key, shift, mask);
        loop {
            let s = &mut slots[idx];
            if s.stamp != cur_stamp {
                s.stamp = cur_stamp;
                s.key = key;
                self.buf_len += 1;
                return (idx, false, grew);
            }
            if s.key == key {
                return (idx, true, grew);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow_tex_table(&mut self) {
        let new_cap = self
            .tex_slots
            .as_ref()
            .map_or(FLAT_INIT_CAP, |s| s.len().saturating_mul(2));
        let mut new_slots: Box<[TexSlot]> = (0..new_cap)
            .map(|_| TexSlot::default())
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let mask = new_cap - 1;
        let shift = new_cap.trailing_zeros();
        let mut live = 0usize;
        self.sub_dirty_slots.clear();
        if let Some(mut old_slots) = self.tex_slots.take() {
            let old_stamp = self.tex_stamp;
            for s in old_slots.iter_mut() {
                if s.stamp != old_stamp {
                    continue;
                }
                let mut idx = flat_hash(s.tex_raw, shift, mask);
                while new_slots[idx].stamp == 1 {
                    idx = (idx + 1) & mask;
                }
                let subs = s.subs.take();
                if subs.as_deref().is_some_and(|v| !v.is_empty()) && idx <= u16::MAX as usize {
                    self.sub_dirty_slots.push(idx as u16);
                }
                new_slots[idx] = TexSlot {
                    stamp: 1,
                    whole_valid: s.whole_valid,
                    tex_raw: s.tex_raw,
                    whole: s.whole,
                    subs,
                };
                live += 1;
            }
        }
        self.tex_slots = Some(new_slots);
        self.tex_stamp = 1;
        self.tex_len = live;
    }

    #[inline]
    fn find_tex(&self, tex_raw: usize) -> Option<u32> {
        let slots = self.tex_slots.as_deref()?;
        let cap = slots.len();
        let mask = cap - 1;
        let shift = cap.trailing_zeros();
        let cur_stamp = self.tex_stamp;
        let mut idx = flat_hash(tex_raw, shift, mask);
        loop {
            let s = &slots[idx];
            if s.stamp != cur_stamp {
                return None;
            }
            if s.tex_raw == tex_raw {
                return Some(idx as u32);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn find_or_insert_tex(&mut self, tex_raw: usize) -> (usize, bool, bool) {
        let mut grew = false;
        if self
            .tex_slots
            .as_deref()
            .is_none_or(|slots| (self.tex_len + 1) * 10 > slots.len() * 7)
        {
            self.grow_tex_table();
            grew = true;
        }
        let slots = self.tex_slots.as_deref_mut().unwrap();
        let cap = slots.len();
        let mask = cap - 1;
        let shift = cap.trailing_zeros();
        let cur_stamp = self.tex_stamp;
        let mut idx = flat_hash(tex_raw, shift, mask);
        loop {
            let s = &mut slots[idx];
            if s.stamp != cur_stamp {
                s.stamp = cur_stamp;
                s.tex_raw = tex_raw;
                s.whole_valid = false;
                debug_assert!(s.subs_is_empty());
                self.tex_len += 1;
                return (idx, false, grew);
            }
            if s.tex_raw == tex_raw {
                return (idx, true, grew);
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cfg(test)]
    fn has_tex_whole(&self, tex_raw: usize) -> bool {
        let Some(idx) = self.find_tex(tex_raw) else {
            return false;
        };
        self.tex_slots.as_deref().unwrap()[idx as usize].whole_valid
    }

    #[cfg(test)]
    fn has_tex_sub(&self, tex_raw: usize, sub: [u32; 6]) -> bool {
        let Some(idx) = self.find_tex(tex_raw) else {
            return false;
        };
        self.tex_slots.as_deref().unwrap()[idx as usize]
            .subs
            .as_deref()
            .is_some_and(|subs| subs.iter().any(|&(s, _)| s == sub))
    }

    /// Title-keyed buffer barrier narrowing & same-list `UAV -> UAV` elision
    /// (MUST run before `coalesce_buffers` so aliased host resources safely
    /// preserve `ALL_SHADING` when any constituent title buffer was not narrowed).
    #[inline(never)]
    pub(crate) fn process_buffers(
        &mut self,
        buffers: &mut Vec<Buffer>,
        title_keys: &mut Vec<usize>,
        stage_gen: u32,
        cs_epoch: u32,
        gfx_read_epoch: u32,
        gfx_uav_epoch: u32,
    ) {
        debug_assert_eq!(buffers.len(), title_keys.len());
        if buffers.is_empty() {
            return;
        }
        self.call_seq = self.call_seq.wrapping_add(1);
        if self.call_seq == 0 {
            self.call_seq = 1;
        }
        let call_seq = self.call_seq;
        // Single-buffer fast path: 1 flat probe, zero `buf_pass` writes,
        // zero 2nd probe, zero 40B self-copy.
        if buffers.len() == 1 {
            let title_key = title_keys[0];
            let mut b = buffers[0];
            let orig_sync0 = b.sync[0];
            let (slot_idx, existed, _) = self.find_or_insert_buf(title_key);
            let slot = &mut self.buf_slots.as_deref_mut().unwrap()[slot_idx];
            let prev = (existed && slot.entry.stage_gen == stage_gen).then_some(slot.entry);
            let prev_flags = prev.map_or(0, |e| e.flags);
            let mut narrowed = false;
            if let Some(entry) = prev {
                if b.access == [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]
                    && b.sync[0] != SYNC_NONE
                    && b.sync[1] != SYNC_NONE
                    && sync_covers(entry.sync_before, b.sync[0])
                    && access_covers(entry.access_before, ACCESS_UNORDERED_ACCESS)
                    && sync_covers(entry.sync_after, b.sync[1])
                    && access_covers(entry.access_after, ACCESS_UNORDERED_ACCESS)
                    && cs_epoch == entry.cs_epoch
                    && gfx_uav_epoch == entry.gfx_uav_epoch
                {
                    buffers.clear();
                    title_keys.clear();
                    return;
                }
                if let Some(s) = narrow_exact_sync_before(
                    b.sync[0],
                    b.sync[1],
                    b.access[0],
                    entry,
                    cs_epoch,
                    gfx_read_epoch,
                    gfx_uav_epoch,
                ) {
                    b.sync[0] = s;
                    buffers[0].sync[0] = s;
                    narrowed = true;
                }
            }
            slot.entry = make_buf_entry(
                b,
                orig_sync0,
                narrowed,
                prev_flags,
                stage_gen,
                call_seq,
                cs_epoch,
                gfx_read_epoch,
                gfx_uav_epoch,
            );
            return;
        }
        self.buf_pass.clear();
        self.buf_pass.reserve(buffers.len());
        // Pass 1: evaluate elision & narrowing against pre-call tracker state.
        for i in 0..buffers.len() {
            let title_key = title_keys[i];
            let b = &mut buffers[i];
            let orig_sync0 = b.sync[0];
            let slot_idx = self.find_buf(title_key);
            let prev = slot_idx.and_then(|idx| {
                let e = self.buf_slots.as_deref().unwrap()[idx as usize].entry;
                (e.stage_gen == stage_gen).then_some(e)
            });
            let prev_flags = prev.map_or(0, |e| e.flags);
            let mut elided = false;
            let mut narrowed = false;
            if let Some(entry) = prev {
                if b.access == [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]
                    && b.sync[0] != SYNC_NONE
                    && b.sync[1] != SYNC_NONE
                    && sync_covers(entry.sync_before, b.sync[0])
                    && access_covers(entry.access_before, ACCESS_UNORDERED_ACCESS)
                    && sync_covers(entry.sync_after, b.sync[1])
                    && access_covers(entry.access_after, ACCESS_UNORDERED_ACCESS)
                    && cs_epoch == entry.cs_epoch
                    && gfx_uav_epoch == entry.gfx_uav_epoch
                {
                    elided = true;
                } else if let Some(s) = narrow_exact_sync_before(
                    b.sync[0],
                    b.sync[1],
                    b.access[0],
                    entry,
                    cs_epoch,
                    gfx_read_epoch,
                    gfx_uav_epoch,
                ) {
                    b.sync[0] = s;
                    narrowed = true;
                }
            }
            self.buf_pass.push(BufPass {
                title_key,
                slot_idx: slot_idx.unwrap_or(u32::MAX),
                orig_sync0,
                prev_flags,
                elided,
                narrowed,
            });
        }
        // Pass 2: compact non-elided buffers and update tracker entries.
        let mut out = 0usize;
        let mut rehashed = false;
        for i in 0..buffers.len() {
            let p = self.buf_pass[i];
            if p.elided {
                continue;
            }
            let b = buffers[i];
            if out != i {
                buffers[out] = b;
                title_keys[out] = p.title_key;
            }
            out += 1;

            let new_entry = make_buf_entry(
                b,
                p.orig_sync0,
                p.narrowed,
                p.prev_flags,
                stage_gen,
                call_seq,
                cs_epoch,
                gfx_read_epoch,
                gfx_uav_epoch,
            );
            let (slot_idx, existed) = if !rehashed && p.slot_idx != u32::MAX {
                (p.slot_idx as usize, true)
            } else {
                let (idx, existed, grew) = self.find_or_insert_buf(p.title_key);
                if grew {
                    rehashed = true;
                }
                (idx, existed)
            };
            let cur = &mut self.buf_slots.as_deref_mut().unwrap()[slot_idx].entry;
            if existed && cur.stage_gen == stage_gen && cur.call_seq == call_seq {
                // Multi-copy split emits identical `(sync, access)` for the same `title_key`
                // (idempotent); conflicting records in one call conservatively disable elision.
                if cur.sync_before != new_entry.sync_before
                    || cur.access_before != new_entry.access_before
                    || cur.sync_after != new_entry.sync_after
                    || cur.access_after != new_entry.access_after
                {
                    cur.sync_before = SYNC_NONE;
                    cur.sync_after = SYNC_NONE;
                    cur.flags &= new_entry.flags;
                }
            } else {
                *cur = new_entry;
            }
        }
        buffers.truncate(out);
        title_keys.truncate(out);
    }

    /// Seeds `ListBarrierTracker` from dropped title `SyncBefore = SYNC_NONE`
    /// buffer acquisitions (`V5-A2`, ~108/frame) so the very next `ALL_SHADING`
    /// barrier on that buffer narrows to the exact producer stage(s) that ran
    /// after acquisition. Records `sync_before = SYNC_NONE` so acquisitions
    /// never trigger `UAV -> UAV` elision.
    #[inline(never)]
    pub(crate) fn note_buffer_acquires(
        &mut self,
        acquires: &[(usize, u32, u32)],
        stage_gen: u32,
        cs_epoch: u32,
        gfx_read_epoch: u32,
        gfx_uav_epoch: u32,
    ) {
        if acquires.is_empty() {
            return;
        }
        let cur_seq = self.call_seq;
        for &(title_key, sync_after, access_after) in acquires {
            if title_key == 0 || sync_after == SYNC_NONE || sync_after == SYNC_SPLIT {
                continue;
            }
            let uav_clean = access_after != ACCESS_COMMON && (access_after & ACCESS_UNORDERED_ACCESS) != 0;
            let srv_clean = access_after != ACCESS_COMMON
                && (access_after & (ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER)) != 0;
            let mut flags = 0u8;
            if uav_clean {
                flags |= FLAG_UAV_CLEAN;
            }
            if srv_clean {
                flags |= FLAG_SRV_CLEAN;
            }
            if flags == 0 {
                continue;
            }
            let (slot_idx, existed, _) = self.find_or_insert_buf(title_key);
            let cur = &mut self.buf_slots.as_deref_mut().unwrap()[slot_idx].entry;
            if existed && cur.stage_gen == stage_gen && cur.call_seq == cur_seq && cur_seq != 0 {
                // Real barrier on the same key already ran in this call; don't clobber it.
                continue;
            }
            *cur = TrackedEntry {
                stage_gen,
                call_seq: 0,
                sync_before: SYNC_NONE,
                access_before: ACCESS_NO_ACCESS,
                sync_after,
                access_after,
                cs_epoch,
                gfx_read_epoch,
                gfx_uav_epoch,
                flags,
            };
        }
    }

    /// Texture barrier narrowing & same-list `UAV -> UAV` elision enforcing the
    /// `WHOLE` subresource invalidation rule, preserving `SYNC_COPY`, and never
    /// eliding discarding, depth-twin, or aliased-clear barriers.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn process_textures(
        &mut self,
        textures: &mut Vec<Texture>,
        no_elide: &[bool],
        post_clear: &[Texture],
        stage_gen: u32,
        cs_epoch: u32,
        gfx_read_epoch: u32,
        gfx_uav_epoch: u32,
    ) {
        debug_assert!(no_elide.is_empty() || no_elide.len() == textures.len());
        if textures.is_empty() && post_clear.is_empty() {
            return;
        }
        // Single-texture fast path: 1 flat probe, zero `tex_pass`, zero 64B self-copy.
        if textures.len() == 1 && post_clear.is_empty() {
            let mut t = textures[0];
            let orig_sync0 = t.sync[0];
            let tex_raw = t.resource as usize;
            let forbid_elide = no_elide.first().copied().unwrap_or(false) || t.discards_contents();
            let (slot_idx, existed, _) = self.find_or_insert_tex(tex_raw);
            let slot = &mut self.tex_slots.as_deref_mut().unwrap()[slot_idx];
            let prev = if existed {
                lookup_tex_prev(slot, t.sub, stage_gen)
            } else {
                None
            };
            let prev_flags = prev.map_or(0, |e| e.flags);
            let mut narrowed = false;
            if let Some(entry) = prev {
                let is_readonly_noop = t.layout[0] == t.layout[1]
                    && t.layout[0] != LAYOUT_UNDEFINED
                    && t.access[0] != ACCESS_COMMON
                    && t.access[1] != ACCESS_COMMON
                    && (t.access[0] & !TEX_READ_ONLY_ACCESS) == 0
                    && (t.access[1] & !TEX_READ_ONLY_ACCESS) == 0
                    && t.sync[0] != SYNC_NONE
                    && t.sync[1] != SYNC_NONE
                    && t.sync[0] != SYNC_SPLIT
                    && t.sync[1] != SYNC_SPLIT;
                if !forbid_elide
                    && ((t.layout == [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS]
                        && t.access == [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]
                        && t.sync[0] != SYNC_NONE
                        && t.sync[1] != SYNC_NONE
                        && t.sync[0] != SYNC_SPLIT
                        && t.sync[1] != SYNC_SPLIT
                        && sync_covers(entry.sync_before, t.sync[0])
                        && access_covers(entry.access_before, ACCESS_UNORDERED_ACCESS)
                        && sync_covers(entry.sync_after, t.sync[1])
                        && access_covers(entry.access_after, ACCESS_UNORDERED_ACCESS)
                        && cs_epoch == entry.cs_epoch
                        && gfx_uav_epoch == entry.gfx_uav_epoch)
                        || (is_readonly_noop
                            && sync_covers(entry.sync_before, t.sync[0])
                            && sync_covers(entry.sync_after, t.sync[1])
                            && access_covers(entry.access_after, t.access[1])))
                {
                    textures.clear();
                    return;
                }
                if matches!(
                    t.layout[0],
                    LAYOUT_UNORDERED_ACCESS
                        | LAYOUT_SHADER_RESOURCE
                        | LAYOUT_GENERIC_READ
                        | LAYOUT_DIRECT_GENERIC_READ
                ) && let Some(s) = narrow_exact_sync_before(
                    t.sync[0],
                    t.sync[1],
                    t.access[0],
                    entry,
                    cs_epoch,
                    gfx_read_epoch,
                    gfx_uav_epoch,
                ) {
                    t.sync[0] = s;
                    textures[0].sync[0] = s;
                    narrowed = true;
                }
            }
            let entry = make_tex_entry(
                t,
                orig_sync0,
                narrowed,
                prev_flags,
                stage_gen,
                cs_epoch,
                gfx_read_epoch,
                gfx_uav_epoch,
            );
            write_tex_slot(slot, slot_idx, t.sub, entry, &mut self.sub_dirty_slots);
            return;
        }
        self.tex_pass.clear();
        self.tex_pass.reserve(textures.len());
        // Pass 1: evaluate elision & narrowing against pre-call tracker state.
        for i in 0..textures.len() {
            let t = &mut textures[i];
            let orig_sync0 = t.sync[0];
            let tex_raw = t.resource as usize;
            let forbid_elide = no_elide.get(i).copied().unwrap_or(false) || t.discards_contents();
            let slot_idx = self.find_tex(tex_raw);
            let prev = slot_idx.and_then(|idx| {
                let slot = &self.tex_slots.as_deref().unwrap()[idx as usize];
                lookup_tex_prev(slot, t.sub, stage_gen)
            });
            let prev_flags = prev.map_or(0, |e| e.flags);
            let mut elided = false;
            let mut narrowed = false;
            if let Some(entry) = prev {
                let is_readonly_noop = t.layout[0] == t.layout[1]
                    && t.layout[0] != LAYOUT_UNDEFINED
                    && t.access[0] != ACCESS_COMMON
                    && t.access[1] != ACCESS_COMMON
                    && (t.access[0] & !TEX_READ_ONLY_ACCESS) == 0
                    && (t.access[1] & !TEX_READ_ONLY_ACCESS) == 0
                    && t.sync[0] != SYNC_NONE
                    && t.sync[1] != SYNC_NONE
                    && t.sync[0] != SYNC_SPLIT
                    && t.sync[1] != SYNC_SPLIT;
                if !forbid_elide
                    && ((t.layout == [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS]
                        && t.access == [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]
                        && t.sync[0] != SYNC_NONE
                        && t.sync[1] != SYNC_NONE
                        && t.sync[0] != SYNC_SPLIT
                        && t.sync[1] != SYNC_SPLIT
                        && sync_covers(entry.sync_before, t.sync[0])
                        && access_covers(entry.access_before, ACCESS_UNORDERED_ACCESS)
                        && sync_covers(entry.sync_after, t.sync[1])
                        && access_covers(entry.access_after, ACCESS_UNORDERED_ACCESS)
                        && cs_epoch == entry.cs_epoch
                        && gfx_uav_epoch == entry.gfx_uav_epoch)
                        || (is_readonly_noop
                            && sync_covers(entry.sync_before, t.sync[0])
                            && sync_covers(entry.sync_after, t.sync[1])
                            && access_covers(entry.access_after, t.access[1])))
                {
                    elided = true;
                } else if matches!(
                    t.layout[0],
                    LAYOUT_UNORDERED_ACCESS
                        | LAYOUT_SHADER_RESOURCE
                        | LAYOUT_GENERIC_READ
                        | LAYOUT_DIRECT_GENERIC_READ
                ) && let Some(s) = narrow_exact_sync_before(
                    t.sync[0],
                    t.sync[1],
                    t.access[0],
                    entry,
                    cs_epoch,
                    gfx_read_epoch,
                    gfx_uav_epoch,
                ) {
                    t.sync[0] = s;
                    narrowed = true;
                }
            }
            self.tex_pass.push(TexPass {
                slot_idx: slot_idx.unwrap_or(u32::MAX),
                orig_sync0,
                prev_flags,
                elided,
                narrowed,
            });
        }
        // Pass 2: compact non-elided textures and update tracker.
        let mut out = 0usize;
        let mut rehashed = false;
        for i in 0..textures.len() {
            let p = self.tex_pass[i];
            if p.elided {
                continue;
            }
            let t = textures[i];
            if out != i {
                textures[out] = t;
            }
            out += 1;
            let entry = make_tex_entry(
                t,
                p.orig_sync0,
                p.narrowed,
                p.prev_flags,
                stage_gen,
                cs_epoch,
                gfx_read_epoch,
                gfx_uav_epoch,
            );
            if !rehashed && p.slot_idx != u32::MAX {
                let slot_idx = p.slot_idx as usize;
                let slot = &mut self.tex_slots.as_deref_mut().unwrap()[slot_idx];
                write_tex_slot(slot, slot_idx, t.sub, entry, &mut self.sub_dirty_slots);
            } else {
                let (slot_idx, _, grew) = self.find_or_insert_tex(t.resource as usize);
                if grew {
                    rehashed = true;
                }
                let slot = &mut self.tex_slots.as_deref_mut().unwrap()[slot_idx];
                write_tex_slot(slot, slot_idx, t.sub, entry, &mut self.sub_dirty_slots);
            }
        }
        textures.truncate(out);
        for &t in post_clear {
            let entry = make_tex_entry(
                t,
                t.sync[0],
                false,
                0,
                stage_gen,
                cs_epoch,
                gfx_read_epoch,
                gfx_uav_epoch,
            );
            let (slot_idx, _, _) = self.find_or_insert_tex(t.resource as usize);
            let slot = &mut self.tex_slots.as_deref_mut().unwrap()[slot_idx];
            write_tex_slot(slot, slot_idx, t.sub, entry, &mut self.sub_dirty_slots);
        }
    }
}

const TEX_READ_ONLY_ACCESS: u32 = ACCESS_SHADER_RESOURCE | 0x40 /* DEPTH_STENCIL_READ */ | ACCESS_COPY_SOURCE | 0x2000 /* RESOLVE_SOURCE */;

/// True if subresource range `a` completely covers subresource range `b`
/// (`04-jaxe` `range_covers`, conservative when mixing flattened index with explicit ranges).
#[inline]
fn range_covers(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b || a[0] == ALL_SUBRESOURCES {
        return true;
    }
    if b[0] == ALL_SUBRESOURCES {
        return false;
    }
    if a[1] > 0 && b[1] > 0 {
        return a[0] <= b[0]
            && b[0].saturating_add(b[1]) <= a[0].saturating_add(a[1])
            && a[2] <= b[2]
            && b[2].saturating_add(b[3].max(1)) <= a[2].saturating_add(a[3].max(1))
            && a[4] <= b[4]
            && b[4].saturating_add(b[5].max(1)) <= a[4].saturating_add(a[5].max(1));
    }
    false
}

/// Always-on Stage 0 counters for `coalesce_textures_inner` (`20-tequila bf9fce82`).
static TEX_BLOOM_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TEX_RUNS_PACKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn resource_bloom_bit(resource: usize) -> u64 {
    1u64 << ((resource as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58)
}

/// Merges two contiguous explicit `[mip, mc, slice, sc, plane, pc]` subresource
/// boxes along a single axis (mip, slice, or plane) when the other two axes match
/// exactly (`20-tequila bf9fce82`, GPL-3.0-or-later). Returns `None` for flattened
/// indices (`sub[1] == 0`), `ALL_SUBRESOURCES`, overlaps, or axis mismatches.
#[inline]
fn merge_adjacent_subrange(a: [u32; 6], b: [u32; 6]) -> Option<[u32; 6]> {
    if a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES || a[1] == 0 || b[1] == 0 {
        return None;
    }
    let (am, amc, asl, asc, ap, apc) = (a[0], a[1], a[2], a[3].max(1), a[4], a[5].max(1));
    let (bm, bmc, bsl, bsc, bp, bpc) = (b[0], b[1], b[2], b[3].max(1), b[4], b[5].max(1));
    if asl == bsl && asc == bsc && ap == bp && apc == bpc {
        if am.checked_add(amc) == Some(bm) {
            return Some([am, amc.checked_add(bmc)?, asl, asc, ap, apc]);
        }
        if bm.checked_add(bmc) == Some(am) {
            return Some([bm, bmc.checked_add(amc)?, asl, asc, ap, apc]);
        }
    } else if am == bm && amc == bmc && ap == bp && apc == bpc {
        if asl.checked_add(asc) == Some(bsl) {
            return Some([am, amc, asl, asc.checked_add(bsc)?, ap, apc]);
        }
        if bsl.checked_add(bsc) == Some(asl) {
            return Some([am, amc, bsl, bsc.checked_add(asc)?, ap, apc]);
        }
    } else if am == bm && amc == bmc && asl == bsl && asc == bsc {
        if ap.checked_add(apc) == Some(bp) {
            return Some([am, amc, asl, asc, ap, apc.checked_add(bpc)?]);
        }
        if bp.checked_add(bpc) == Some(ap) {
            return Some([am, amc, asl, asc, bp, bpc.checked_add(apc)?]);
        }
    }
    None
}

/// Deduplicates exact and range-covered (`04-jaxe` `range_dedup_textures`,
/// ZERO global fallback!) and packs contiguous explicit subresource boxes
/// (`20-tequila bf9fce82`, GPL-3.0-or-later) for same-resource, same-layout
/// `UAV -> UAV` or pure read-only texture barriers within a single `Barrier`
/// call, skipping discarding, `SYNC_SPLIT`, or `no_elide`-flagged entries.
fn coalesce_textures_inner(textures: &mut Vec<Texture>, mut no_elide: Option<&mut Vec<bool>>) {
    if textures.len() <= 1 {
        return;
    }
    let mut out_len = 0usize;
    let mut seen_eligible: u64 = 0;
    let mut bloom_skips: u64 = 0;
    let mut runs_packed: u64 = 0;
    for i in 0..textures.len() {
        let t_forbid = no_elide.as_deref().and_then(|v| v.get(i).copied()).unwrap_or(false);
        let (t_res, t_sync, t_access, t_layout, t_flags, t_discards) = {
            let t = &textures[i];
            (t.resource, t.sync, t.access, t.layout, t.flags, t.discards_contents())
        };
        let is_uav = t_layout == [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS]
            && t_access == [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS];
        let is_ro = t_layout[0] == t_layout[1]
            && t_layout[0] != LAYOUT_UNDEFINED
            && t_access[0] != ACCESS_COMMON
            && t_access[1] != ACCESS_COMMON
            && ((t_access[0] | t_access[1]) & !TEX_READ_ONLY_ACCESS) == 0;
        let eligible = !t_forbid
            && (is_uav || is_ro)
            && t_sync[0] != SYNC_NONE
            && t_sync[1] != SYNC_NONE
            && t_sync[0] != SYNC_SPLIT
            && t_sync[1] != SYNC_SPLIT
            && !t_discards;
        let res_bit = resource_bloom_bit(t_res as usize);
        let mut merged = false;
        if eligible {
            if (seen_eligible & res_bit) == 0 {
                bloom_skips += 1;
            } else {
                let t_sub = textures[i].sub;
                for j in 0..out_len {
                    let dst_forbid = no_elide.as_deref().and_then(|v| v.get(j).copied()).unwrap_or(false);
                    if dst_forbid {
                        continue;
                    }
                    let (dst_res, dst_sync, dst_access, dst_layout, dst_sub, dst_flags, dst_discards) = {
                        let dst = &textures[j];
                        (dst.resource, dst.sync, dst.access, dst.layout, dst.sub, dst.flags, dst.discards_contents())
                    };
                    if dst_res == t_res
                        && dst_layout == t_layout
                        && dst_flags == t_flags
                        && !dst_discards
                        && dst_sync[0] != SYNC_NONE
                        && dst_sync[1] != SYNC_NONE
                        && dst_sync[0] != SYNC_SPLIT
                        && dst_sync[1] != SYNC_SPLIT
                    {
                        if range_covers(dst_sub, t_sub)
                            && sync_covers(dst_sync[0], t_sync[0])
                            && sync_covers(dst_sync[1], t_sync[1])
                            && access_covers(dst_access[0], t_access[0])
                            && access_covers(dst_access[1], t_access[1])
                        {
                            merged = true;
                            break;
                        }
                        if range_covers(t_sub, dst_sub)
                            && sync_covers(t_sync[0], dst_sync[0])
                            && sync_covers(t_sync[1], dst_sync[1])
                            && access_covers(t_access[0], dst_access[0])
                            && access_covers(t_access[1], dst_access[1])
                        {
                            textures[j] = textures[i];
                            merged = true;
                            break;
                        }
                        if dst_sync == t_sync
                            && dst_access == t_access
                            && let Some(packed) = merge_adjacent_subrange(dst_sub, t_sub)
                        {
                            textures[j].sub = packed;
                            runs_packed += 1;
                            merged = true;
                            break;
                        }
                    }
                }
            }
        }
        if !merged {
            if out_len != i {
                textures[out_len] = textures[i];
                if let Some(flags) = no_elide.as_deref_mut()
                    && out_len < flags.len()
                {
                    flags[out_len] = t_forbid;
                }
            }
            if eligible {
                seen_eligible |= res_bit;
            }
            out_len += 1;
        }
    }
    textures.truncate(out_len);
    if let Some(flags) = no_elide {
        flags.truncate(out_len);
    }
    if bloom_skips != 0 {
        TEX_BLOOM_SKIPS.fetch_add(bloom_skips, std::sync::atomic::Ordering::Relaxed);
    }
    if runs_packed != 0 {
        let total = TEX_RUNS_PACKED.fetch_add(runs_packed, std::sync::atomic::Ordering::Relaxed) + runs_packed;
        if total == runs_packed {
            tracing::info!(
                packed = runs_packed,
                bloom_skips = TEX_BLOOM_SKIPS.load(std::sync::atomic::Ordering::Relaxed),
                "barriers: coalesce_textures packed adjacent subresource runs (first emit)"
            );
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn coalesce_textures(textures: &mut Vec<Texture>) {
    coalesce_textures_inner(textures, None);
}
// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
const ACCESS_STREAM_OUTPUT: u32 = 0x100;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
const ACCESS_RTAS_READ: u32 = 0x4000;
const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x10000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
pub(crate) const LAYOUT_GENERIC_READ: u32 = 1;
pub(crate) const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
pub(crate) const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
pub(crate) const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_COMMON: u32 = 18;
pub(crate) const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
pub(crate) const LAYOUT_DIRECT_SHADER_RESOURCE: u32 = 21;
const LAYOUT_DIRECT_COPY_SOURCE: u32 = 22;
const LAYOUT_DIRECT_COPY_DEST: u32 = 23;
const LAYOUT_COMPUTE_COMMON: u32 = 24;
const LAYOUT_COMPUTE_GENERIC_READ: u32 = 25;
const LAYOUT_COMPUTE_UNORDERED_ACCESS: u32 = 26;
const LAYOUT_COMPUTE_SHADER_RESOURCE: u32 = 27;
const LAYOUT_COMPUTE_COPY_SOURCE: u32 = 28;
const LAYOUT_COMPUTE_COPY_DEST: u32 = 29;
const LAYOUT_DISPLAYED: u32 = 31;

const _: () = {
    assert!(LAYOUT_DIRECT_UNORDERED_ACCESS == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32);
    assert!(LAYOUT_DIRECT_COPY_DEST == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST.0 as u32);
    assert!(LAYOUT_COMPUTE_UNORDERED_ACCESS == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32);
    assert!(LAYOUT_COMPUTE_COPY_DEST == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST.0 as u32);
};

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// RVA 0x04E3_A780 / `rvadb::gpu::GCTX_STATE_CODE_TO_BARRIER_SYNC_RVA`; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// RVA 0x04E3_A820 / `rvadb::gpu::GCTX_STATE_CODE_TO_BARRIER_ACCESS_RVA`); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];
const ALL_TEXTURE_ACCESS: u32 = LAYOUTS[0] | LAYOUTS[1] | LAYOUTS[2] | LAYOUTS[3] | LAYOUTS[4];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A buffer barrier on a host buffer (`D3D12_BUFFER_BARRIER`'s layout):
/// sync and access before and after, the buffer (borrowed: whoever records
/// the barrier holds it), offset `0`, and size `u64::MAX` (whole resource, as
/// D3D12 Enhanced Barriers requires for buffer barriers).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Buffer {
    sync: [u32; 2],
    access: [u32; 2],
    resource: *mut core::ffi::c_void,
    offset: u64,
    size: u64,
}

impl Buffer {
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn pod_fields(&self) -> ([u32; 2], [u32; 2], *mut core::ffi::c_void, u64, u64) {
        (self.sync, self.access, self.resource, self.offset, self.size)
    }
}

/// Access bits legal on a `D3D12_BUFFER_BARRIER` (excludes texture-only access
/// bits like `RENDER_TARGET`, `DEPTH_STENCIL_*`, `RESOLVE_*`, `SHADING_RATE_SOURCE`,
/// and `ACCESS_NO_ACCESS`, plus RTAS accesses which live on separate host RTAS buffers).
const BUFFER_ACCESS_MASK: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_SHADER_RESOURCE
    | 0x100 // STREAM_OUTPUT
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_DEST
    | ACCESS_COPY_SOURCE;

const RTAS_SYNC_MASK: u32 = SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;

/// Default ON (`LARP_SCOPED_BUFFER_BARRIER=0` disables): lowers resolvable
/// title `GROUP_BUFFER` barriers to resource-scoped `D3D12_BUFFER_BARRIER`s
/// targeting their backing host `ID3D12Resource` instead of `D3D12_GLOBAL_BARRIER`s.
#[inline(always)]
pub(crate) fn scoped_buffer_barriers() -> bool {
    (barrier_flags() & BF_SCOPED_BUFFER) != 0
}

/// Phase 13A (`LARP_SCOPED_MULTI_BARRIER`, default ON; `0`/`off`/`false` disables):
/// resolves multi-sub-buffer ranges (`shadow::existing_copies`, up to 8 backing copies),
/// elides global barriers on unbacked registered buffers, and skips spurious global
/// barriers on non-UAV depth-twin texture transitions.
#[inline(always)]
pub(crate) fn scoped_multi_barriers() -> bool {
    (barrier_flags() & BF_SCOPED_MULTI) != 0
}

/// Combines two `D3D12_BARRIER_ACCESS` masks sharing identical sync scopes.
/// `ACCESS_COMMON` (0) absorbs any mask; `ACCESS_NO_ACCESS` (`0x8000_0000`) is
/// exclusive and must never be OR'd with other access bits (D3D12 Debug Layer id=1332).
#[inline]
fn merge_access(a: u32, b: u32) -> u32 {
    if a == ACCESS_COMMON || b == ACCESS_COMMON {
        ACCESS_COMMON
    } else if a == ACCESS_NO_ACCESS {
        b
    } else if b == ACCESS_NO_ACCESS {
        a
    } else {
        a | b
    }
}

/// Write access bits on a `D3D12_BUFFER_BARRIER`.
const BUFFER_WRITE_ACCESS: u32 = ACCESS_RENDER_TARGET
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_DEPTH_STENCIL_WRITE
    | ACCESS_STREAM_OUTPUT
    | ACCESS_COPY_DEST
    | ACCESS_RESOLVE_DEST
    | ACCESS_RTAS_WRITE;

/// Pure buffer-read accesses in the title mapping: vertex, constant, index,
/// shader, indirect, copy and resolve source. Texture-only read bits
/// (`DEPTH_STENCIL_READ`, `SHADING_RATE_SOURCE`) and `RTAS_READ` are excluded,
/// and `ACCESS_COMMON` (0) / `ACCESS_NO_ACCESS` are excluded on each side.
/// Adapted from `02-larpcity` `8b7cb1b5c` (`#211`, `ExzoTikStyle`),
/// `niansi12580/kestrel-next` `54d611be`, and `Blackwall-xs/blackwall-core`
/// `16834aa6`, `55359f32` (`GPL-3.0-or-later`, `W12C-10b`).
const PURE_READ_ACCESSES: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_SOURCE
    | ACCESS_RESOLVE_SOURCE;

const _: () = assert!((BUFFER_WRITE_ACCESS & PURE_READ_ACCESSES) == 0);

#[inline(always)]
fn is_buffer_readonly_access(a: u32) -> bool {
    (a != ACCESS_COMMON) & ((a & !PURE_READ_ACCESSES) == 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BufferBarrierKind {
    /// Pure Read->Read buffer barrier (buffers have no layout): safe to elide.
    ElideRar,
    /// Pure Read->Write (WAR, non-indirect): narrow `D3D12_GLOBAL_BARRIER` to
    /// `[ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]`, and narrow scoped
    /// `D3D12_BUFFER_BARRIER` to `[ACCESS_NO_ACCESS, after]` (preserving `after`
    /// because `AccessAfter = NO_ACCESS` on a `D3D12_BUFFER_BARRIER` deactivates
    /// the resource in `d3d12SDKLayers` and triggers error id=1332 on the next write).
    NarrowWar,
    /// Keep original access pair unchanged.
    Keep,
}

/// Classifies an enhanced `GROUP_BUFFER` entry for RAR elision and WAR
/// `ACCESS_NO_ACCESS` narrowing (W10A-2, adapted from `VIBox/VIBox` `b493b51d`,
/// GPL-3.0-or-later, hardened with `W12C-10b` exact `PURE_READ_ACCESSES` and
/// `!g.orders_indirect()` so indirect-argument reads are never wrongly dropped).
#[inline(always)]
fn classify_buffer_barrier(g: Global, war_no_access: bool) -> BufferBarrierKind {
    let invalid = (!g.known())
        | (g.sync[0] == SYNC_NONE)
        | (g.sync[1] == SYNC_NONE)
        | (g.sync[0] == SYNC_SPLIT)
        | (g.sync[1] == SYNC_SPLIT);
    if invalid {
        return BufferBarrierKind::Keep;
    }
    let [before, after] = g.access;
    let before_ro = is_buffer_readonly_access(before);
    let after_ro = is_buffer_readonly_access(after);
    if (before_ro & after_ro) && !g.orders_indirect() {
        return BufferBarrierKind::ElideRar;
    }
    if war_no_access
        && (before_ro & (after != ACCESS_COMMON) & (after != ACCESS_NO_ACCESS) & (!g.orders_indirect()))
    {
        return BufferBarrierKind::NarrowWar;
    }
    BufferBarrierKind::Keep
}

/// Whether a raw title `(sync, access)` can be emitted safely as a `D3D12_BUFFER_BARRIER`.
/// Raw `ACCESS_NO_ACCESS` entries stay on the global path (in particular, `AccessAfter =
/// ACCESS_NO_ACCESS` on a `D3D12_BUFFER_BARRIER` deactivates the host buffer and causes
/// D3D12 Debug Layer error id=1332 on subsequent writes); WAR-narrowed scoped buffers
/// explicitly substitute `[ACCESS_NO_ACCESS, after]` only after this check succeeds.
#[inline(always)]
fn buffer_barrier_eligible(sync: [u32; 2], access: [u32; 2]) -> bool {
    const _: () = assert!(
        ACCESS_COMMON == 0 && ACCESS_NO_ACCESS != 0 && (ACCESS_NO_ACCESS & BUFFER_ACCESS_MASK) == 0
    );
    // `BUFFER_ACCESS_MASK` is a subset of `ACCESS_IMAGE` and excludes `ACCESS_NO_ACCESS`,
    // so `0` (`ACCESS_COMMON`) and valid buffer accesses are both accepted in one mask check.
    (((sync[0] | sync[1]) & (!SYNC_IMAGE | RTAS_SYNC_MASK)) == 0)
        & (((access[0] | access[1]) & !BUFFER_ACCESS_MASK) == 0)
}

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

const BARRIER_FLAG_DISCARD: u32 = 1;

impl Texture {
    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn pod_fields(&self) -> ([u32; 2], [u32; 2], [u32; 2], *mut core::ffi::c_void, [u32; 6], u32) {
        (self.sync, self.access, self.layout, self.resource, self.sub, self.flags)
    }

    #[cfg(test)]
    pub(crate) fn for_layout_test(from: u32, to: u32) -> Self {
        Self {
            sync: [0, 0],
            access: [0, 0],
            layout: [from, to],
            resource: core::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        }
    }

    #[inline(always)]
    fn discards_contents(&self) -> bool {
        ((self.flags & BARRIER_FLAG_DISCARD) != 0)
            | (self.layout[0] == LAYOUT_UNDEFINED)
            | (self.layout[1] == LAYOUT_UNDEFINED)
    }
}

/// One title barrier call, in its original order and group boundaries.
#[derive(Clone)]
pub(crate) struct Batch {
    globals: Vec<Global>,
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
}

// SAFETY: buffer and texture pointers reference free-threaded D3D12 resources.
// The originating host list's `copies_held` and layout entries hold them until the batch runs.
unsafe impl Send for Batch {}

impl Batch {
    pub(crate) fn new(globals: &[Global], buffers: &[Buffer], textures: &[Texture]) -> Self {
        Self {
            globals: globals.to_vec(),
            buffers: buffers.to_vec(),
            textures: textures.to_vec(),
        }
    }

    pub(crate) fn full(&self) -> bool {
        self.textures.is_empty() && self.buffers.is_empty() && self.globals == [FULL]
    }

    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList7) {
        record(list, &self.globals, &self.buffers, &self.textures);
    }
}

/// Flat reusable arena backing `HostList::barrier_batches`: appends barrier slices
/// in place with zero per-call heap allocations (eliminating ~1.56M `Batch::new`
/// `Vec` alloc/drop triplets) and only materializes `Vec<Batch>` on the rare
/// `fold_barriers` path when a list contains nothing else.
#[derive(Default)]
pub(crate) struct BarrierArena {
    globals: Vec<Global>,
    buffers: Vec<Buffer>,
    textures: Vec<Texture>,
    counts: Vec<(u32, u32, u32)>,
}

// SAFETY: same invariant as `Batch` — buffer and texture pointers reference
// free-threaded D3D12 resources held alive by `HostList` until reset.
unsafe impl Send for BarrierArena {}

impl BarrierArena {
    pub(crate) fn push(&mut self, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
        self.globals.extend_from_slice(globals);
        self.buffers.extend_from_slice(buffers);
        self.textures.extend_from_slice(textures);
        self.counts.push((globals.len() as u32, buffers.len() as u32, textures.len() as u32));
    }

    pub(crate) fn clear(&mut self) {
        self.globals.clear();
        self.buffers.clear();
        self.textures.clear();
        self.counts.clear();
    }

    pub(crate) fn to_batches(&mut self, take: bool) -> Vec<Batch> {
        let out = if graph::on()
            && !self.counts.is_empty()
            && (self.counts.len() > 1
                || self.globals.len() > 1
                || self.buffers.len() > 1
                || self.textures.len() > 1)
        {
            graph::coalesce_arena(&self.globals, &self.buffers, &self.textures, &self.counts)
        } else {
            let mut out = Vec::with_capacity(self.counts.len());
            let (mut gi, mut bi, mut ti) = (0usize, 0usize, 0usize);
            for &(gn, bn, tn) in &self.counts {
                let (gn, bn, tn) = (gn as usize, bn as usize, tn as usize);
                out.push(Batch::new(
                    &self.globals[gi..gi + gn],
                    &self.buffers[bi..bi + bn],
                    &self.textures[ti..ti + tn],
                ));
                gi += gn;
                bi += bn;
                ti += tn;
            }
            out
        };
        if take {
            self.clear();
        }
        out
    }
}

/// Coalesces and records consecutive folded barrier [`Batch`]es (e.g. `host.rs`
/// `PreludeWork::TitleBarriers`) via TLS scratch with zero per-frame allocations
/// when `LARP_BARRIER_GRAPH` is enabled (`V4-E4`).
pub(crate) fn record_batches(list7: &ID3D12GraphicsCommandList7, batches: &[Batch]) {
    graph::record_batches(list7, batches);
}

/// Conservative check returning `false` only when [`record_batches`] is guaranteed
/// to emit zero D3D12 `Barrier()` calls (all batches empty, or under
/// `LARP_BARRIER_GRAPH=1` zero globals and only pure non-split RAR entries).
#[inline]
pub(crate) fn batches_have_effective_barriers(batches: &[Batch]) -> bool {
    graph::batches_have_effective_barriers(batches)
}

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these, and the compute queue's unordered access 26 and copy
/// destination 29): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`). Kept distinct from
/// [`discard_written_layout`] (`W14A-1`, `L3-vibox` `a98daeff`+`2858bbb3`,
/// GPL-3.0-or-later).
#[inline(always)]
fn written_layout(layout: u32) -> bool {
    const WRITTEN_LAYOUT_MASK: u32 =
        (1 << 2) | (1 << 3) | (1 << 4) | (1 << 8) | (1 << 10) | (1 << 20) | (1 << 23) | (1 << 26) | (1 << 29);
    (layout < 32) & (((WRITTEN_LAYOUT_MASK >> (layout & 31)) & 1) != 0)
}

/// The layouts a pooled texture's discard-initialization ([`taken`]) counts
/// as written into by what follows. Excludes compute layouts 26 and 29 so a
/// partial compute UAV first use still receives zeros (`L3-vibox` `a98daeff`).
#[inline(always)]
fn discard_written_layout(layout: u32) -> bool {
    const DISCARD_WRITTEN_LAYOUT_MASK: u32 =
        (1 << 2) | (1 << 3) | (1 << 4) | (1 << 8) | (1 << 10) | (1 << 20) | (1 << 23);
    (layout < 32) & (((DISCARD_WRITTEN_LAYOUT_MASK >> (layout & 31)) & 1) != 0)
}

/// Whether a texture entry names its texture as written for queue ordering.
#[inline(always)]
fn says_written(zeros: bool, layout_after: u32) -> bool {
    zeros || written_layout(layout_after)
}

/// Read-only texture layouts that cannot mutate contents (`W14A-18`, `81-bandaid` `c42c70b`).
#[inline(always)]
fn pure_read_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_GENERIC_READ
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_SHADER_RESOURCE
            | LAYOUT_COPY_SOURCE
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_SHADING_RATE_SOURCE
            | LAYOUT_DIRECT_GENERIC_READ
            | LAYOUT_DIRECT_SHADER_RESOURCE
            | LAYOUT_DIRECT_COPY_SOURCE
            | LAYOUT_COMPUTE_GENERIC_READ
            | LAYOUT_COMPUTE_SHADER_RESOURCE
            | LAYOUT_COMPUTE_COPY_SOURCE
    )
}

/// `LARP_DISCARD_READ_KEEP`: default ON (`0|off|false|no` disables).
/// Skips discard-zeroing a shader-written UAV-only texture when transitioned
/// from `LAYOUT_UNDEFINED` into a pure-read layout (`81-bandaid` `c42c70b`).
#[cfg(test)]
fn parse_discard_read_keep(raw: Option<&str>) -> bool {
    !raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether a true title render target placed in the shared alias pool should be
/// zero-cleared when transitioning from `layout_before` to `layout_after`
/// (resolved to `after_layout`).
///
/// Clearing on write/UAV destinations protects partial-write RT pixels from stale
/// `#8080FF` sibling VRAM. Skipping `UNDEFINED`/`DISCARD` -> pure-read layouts
/// (`SHADER_RESOURCE`, `GENERIC_READ`, `COPY_SOURCE`, ...) prevents wiping live
/// aliased sibling buffers/textures (e.g. DLAA 1.0 `2560x1440` `0x3008f0000`
/// clearing over `0x2e1e00000`, which zeroed diffuse indirect GI).
#[inline]
fn should_clear_aliased_rt(
    layout_before: u32,
    layout_after: u32,
    after_layout: u32,
    flags: u32,
    keep_read: bool,
) -> bool {
    (layout_before == LAYOUT_UNDEFINED || (flags & 1) != 0)
        && after_layout != LAYOUT_UNDEFINED
        && !(keep_read && pure_read_layout(layout_after) && pure_read_layout(after_layout))
}

#[inline(always)]
const fn discard_read_keep() -> bool {
    true
}

/// Lock-free `HostTexture::shader_written` tracker (replaces the 64-mutex
/// `ShaderWrittenTracker` shard map).
#[inline(always)]
fn note_shader_written(host_tex: &std::sync::Arc<crate::resource::HostTexture>) {
    host_tex.note_shader_written();
}

#[inline(always)]
fn is_shader_written(host_tex: &std::sync::Arc<crate::resource::HostTexture>) -> bool {
    host_tex.is_shader_written()
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
/// W8A-11 (`37-legend d2a1e78`): `LAYOUT_UNDEFINED` uses `SYNC_ALL` + `ACCESS_NO_ACCESS`
/// so discard + reactivation in another list of the same `ExecuteCommandLists` batch stays
/// synchronized across lists.
const UNDEFINED_SYNC: u32 = SYNC_ALL;

/// `V3-4.4` (`LARP_EXACT_SRV_LAYOUT`, default ON; `=0` reverts to legacy
/// `LAYOUT_GENERIC_READ | ACCESS_COPY_SOURCE | SYNC_COPY` widening): keeps SRV
/// textures in exact `LAYOUT_SHADER_RESOURCE` (re-enabling NVIDIA/AMD lossless
/// DCC compression and killing copy-engine sync bubbles; all live copy paths
/// explicitly bracket via `bracket_title_copy` / `read_first`).
#[inline(always)]
fn exact_srv_layout() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Relaxed);
    if s != 0 {
        return s == 2;
    }
    #[cold]
    fn init() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let on = !std::env::var("LARP_EXACT_SRV_LAYOUT").is_ok_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
            });
            tracing::info!(
                on,
                "barriers: exact LAYOUT_SHADER_RESOURCE without forced GENERIC_READ/SYNC_COPY (LARP_EXACT_SRV_LAYOUT)"
            );
            on
        })
    }
    let on = init();
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    on
}

/// Bitmask of concrete + umbrella `D3D12_BARRIER_SYNC` bits compatible with at
/// least one concrete bit set in `access` (Microsoft DirectX Enhanced Barriers
/// spec "Access Bits Barrier Sync Compatibility", reverse direction required by
/// D3D12 debug layer `id=1331`). Callers only invoke this for concrete `access`
/// (neither `ACCESS_COMMON` nor `ACCESS_NO_ACCESS`).
#[inline]
const fn compatible_sync_for_access(access: u32) -> u32 {
    const VS_ACC: u32 = ACCESS_VERTEX_BUFFER
        | ACCESS_CONSTANT_BUFFER
        | ACCESS_SHADER_RESOURCE
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_STREAM_OUTPUT
        | ACCESS_RTAS_READ;
    const PS_ACC: u32 = ACCESS_CONSTANT_BUFFER
        | ACCESS_SHADER_RESOURCE
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_SHADING_RATE_SOURCE
        | ACCESS_RTAS_READ;
    const CS_RT_ACC: u32 =
        ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_RTAS_READ;
    const DS_ACC: u32 = ACCESS_DEPTH_STENCIL_READ | ACCESS_DEPTH_STENCIL_WRITE;
    const COPY_ACC: u32 = ACCESS_COPY_SOURCE | ACCESS_COPY_DEST;
    const RESOLVE_ACC: u32 = ACCESS_RESOLVE_SOURCE | ACCESS_RESOLVE_DEST;
    const BUILD_RTAS_ACC: u32 = ACCESS_RTAS_READ
        | ACCESS_RTAS_WRITE
        | ACCESS_SHADER_RESOURCE
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_CONSTANT_BUFFER;
    const COPY_RTAS_ACC: u32 = ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
    const DRAW_ACC: u32 = ACCESS_INDEX_BUFFER | VS_ACC | PS_ACC | DS_ACC | ACCESS_RENDER_TARGET;
    const ALL_SHADING_ACC: u32 = VS_ACC | PS_ACC | CS_RT_ACC;
    const NON_PIXEL_ACC: u32 = VS_ACC | CS_RT_ACC;

    let mut mask = 0u32;
    if access & ACCESS_INDEX_BUFFER != 0 {
        mask |= SYNC_INDEX_INPUT;
    }
    if access & VS_ACC != 0 {
        mask |= SYNC_VERTEX_SHADING;
    }
    if access & PS_ACC != 0 {
        mask |= SYNC_PIXEL_SHADING;
    }
    if access & DS_ACC != 0 {
        mask |= SYNC_DEPTH_STENCIL;
    }
    if access & ACCESS_RENDER_TARGET != 0 {
        mask |= SYNC_RENDER_TARGET;
    }
    if access & CS_RT_ACC != 0 {
        mask |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    if access & COPY_ACC != 0 {
        mask |= SYNC_COPY;
    }
    if access & RESOLVE_ACC != 0 {
        mask |= SYNC_RESOLVE;
    }
    if access & ACCESS_INDIRECT_ARGUMENT != 0 {
        mask |= SYNC_EXECUTE_INDIRECT;
    }
    if access & ACCESS_UNORDERED_ACCESS != 0 {
        mask |= SYNC_CLEAR_UAV;
    }
    if access & BUILD_RTAS_ACC != 0 {
        mask |= SYNC_BUILD_RTAS;
    }
    if access & COPY_RTAS_ACC != 0 {
        mask |= SYNC_COPY_RTAS;
    }
    if access & DRAW_ACC != 0 {
        mask |= SYNC_DRAW;
    }
    if access & ALL_SHADING_ACC != 0 {
        mask |= SYNC_ALL_SHADING;
    }
    if access & NON_PIXEL_ACC != 0 {
        mask |= SYNC_NON_PIXEL_SHADING;
    }
    mask
}

/// Whether D3D12 accepts a texture entry's `(sync, access)` pair on one side
/// in layout `layout_side`. `SYNC_NONE` requires `ACCESS_NO_ACCESS` (`id=1417`);
/// `SYNC_ALL` and `SYNC_SPLIT` must stand alone; `ACCESS_NO_ACCESS` on a
/// waiting side requires `LAYOUT_UNDEFINED` (`id=1331`); `LAYOUT_UNDEFINED`
/// rejects non-`NO_ACCESS` waiting sides; and compatibility is enforced
/// **bidirectionally** (every concrete access bit requires a matching sync scope
/// AND every concrete sync bit must be compatible with at least one access bit —
/// Microsoft's "Access Bits Barrier Sync Compatibility", `id=1331`).
/// Adapted from `Larp-Lite` / `L3-vibox` `f1ec81e7` (GPL-3.0-or-later).
#[inline(always)]
fn pair_legal(sync: u32, access: u32, layout_side: u32) -> bool {
    if sync == SYNC_NONE {
        return access == ACCESS_NO_ACCESS;
    }
    if sync & SYNC_SPLIT != 0 {
        return sync == SYNC_SPLIT && access != ACCESS_NO_ACCESS && layout_side != LAYOUT_UNDEFINED;
    }
    if sync & SYNC_ALL != 0 {
        return sync == SYNC_ALL
            && if access == ACCESS_NO_ACCESS {
                layout_side == LAYOUT_UNDEFINED
            } else {
                layout_side != LAYOUT_UNDEFINED
            };
    }
    if access == ACCESS_NO_ACCESS {
        return layout_side == LAYOUT_UNDEFINED;
    }
    if layout_side == LAYOUT_UNDEFINED {
        return false;
    }
    if access == ACCESS_COMMON {
        return true;
    }
    // Reverse check (D3D12 id=1331): every sync bit must match at least one
    // access bit (e.g. SYNC_COPY is illegal when AccessAfter is only
    // DEPTH_STENCIL_READ | SHADER_RESOURCE).
    if sync & !compatible_sync_for_access(access) != 0 {
        return false;
    }
    const SHADER_SYNC: u32 =
        SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    let exp = expand_sync(sync);
    let unscoped = (access & ACCESS_VERTEX_BUFFER != 0 && exp & SYNC_VERTEX_SHADING == 0)
        || (access & ACCESS_INDEX_BUFFER != 0 && exp & SYNC_INDEX_INPUT == 0)
        || (access & ACCESS_CONSTANT_BUFFER != 0 && exp & SHADER_SYNC == 0)
        || (access & ACCESS_RENDER_TARGET != 0 && exp & SYNC_RENDER_TARGET == 0)
        || (access & ACCESS_UNORDERED_ACCESS != 0 && exp & (SHADER_SYNC | SYNC_CLEAR_UAV) == 0)
        || (access & (ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ) != 0
            && exp & SYNC_DEPTH_STENCIL == 0)
        || (access & ACCESS_SHADER_RESOURCE != 0 && exp & SHADER_SYNC == 0)
        || (access & ACCESS_STREAM_OUTPUT != 0 && exp & SYNC_VERTEX_SHADING == 0)
        || (access & ACCESS_INDIRECT_ARGUMENT != 0 && exp & SYNC_EXECUTE_INDIRECT == 0)
        || (access & (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE) != 0 && exp & SYNC_COPY == 0)
        || (access & (ACCESS_RESOLVE_DEST | ACCESS_RESOLVE_SOURCE) != 0 && exp & SYNC_RESOLVE == 0)
        || (access & ACCESS_RTAS_READ != 0
            && exp & (SHADER_SYNC | SYNC_BUILD_RTAS | SYNC_COPY_RTAS) == 0)
        || (access & ACCESS_RTAS_WRITE != 0 && exp & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS) == 0)
        || (access & ACCESS_SHADING_RATE_SOURCE != 0 && exp & SYNC_PIXEL_SHADING == 0);
    !unscoped
}

/// Normalizes a non-`LAYOUT_UNDEFINED` side's sync scope so `(sync, access, layout)`
/// satisfies [`pair_legal`]: `ACCESS_NO_ACCESS` pairs with `SYNC_NONE`, and any
/// `SYNC_NONE` (with access) or incompatible `(sync, access)` pair widens to `SYNC_ALL`.
#[inline(always)]
fn normalize_side_sync(layout: u32, access: u32, sync: u32) -> u32 {
    if access == ACCESS_NO_ACCESS {
        if layout == LAYOUT_UNDEFINED && sync != SYNC_NONE {
            UNDEFINED_SYNC
        } else {
            SYNC_NONE
        }
    } else if sync == SYNC_NONE || !pair_legal(sync, access, layout) {
        SYNC_ALL
    } else {
        sync
    }
}

/// Widens the sides of `textures` whose `(sync, access, layout)` pair D3D12
/// refuses ([`pair_legal`]) so no illegal enhanced barrier reaches `Barrier()`
/// (safety net from `Larp-Lite` / `L3-vibox` `f1ec81e7`, GPL-3.0-or-later).
/// Returns how many sides changed.
fn repair_pairs(textures: &mut [Texture]) -> u32 {
    let mut repaired = 0;
    for t in textures.iter_mut() {
        for i in 0..2 {
            if pair_legal(t.sync[i], t.access[i], t.layout[i]) {
                continue;
            }
            if t.layout[i] == LAYOUT_UNDEFINED {
                t.access[i] = ACCESS_NO_ACCESS;
                t.sync[i] = UNDEFINED_SYNC;
            } else {
                t.sync[i] = normalize_side_sync(t.layout[i], t.access[i], t.sync[i]);
            }
            repaired += 1;
        }
    }
    repaired
}

/// Whether the host GPU adapter is physically AMD (`VendorId == 0x1002`),
/// matching `Host::is_amd()` so proxy `dxgi.dll` spoofing never hides AMD DCC/HTILE behavior.
#[inline]
pub(crate) fn host_amd() -> bool {
    crate::vendor::vendor() == crate::vendor::AMD
}

/// Cross-boundary handoff class requiring shared `LAYOUT_COMMON`
/// (`D3D12_BARRIER_LAYOUT_COMMON == D3D12_BARRIER_LAYOUT_PRESENT == 0`)
/// instead of queue-local `LAYOUT_DIRECT_COMMON` (`WL-S05`, ref `09-darner` `e2862ff6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RestHandoff {
    /// Stays on the `DIRECT` queue across submissions (preserves AMD DCC/HTILE).
    DirectOnly,
    /// Crosses to an async `COMPUTE` queue.
    ComputeQueue,
    /// Crosses to a hardware `COPY` queue.
    CopyQueue,
    /// Handed to upscaler, Ray Reconstruction, Frame Generation, or capture/copyback.
    UpscalerOrFg,
    /// Handed to swapchain `Present` (`D3D12_BARRIER_LAYOUT_PRESENT == COMMON`).
    Present,
}

/// True when a resource created with `D3D12_RESOURCE_FLAGS` (`flags`) is a
/// graphics-only render target or depth-stencil buffer eligible to rest in
/// `LAYOUT_DIRECT_COMMON` on AMD (never `ALLOW_SIMULTANEOUS_ACCESS`).
#[inline]
pub(crate) fn is_graphics_target_flags(flags: u32) -> bool {
    const RT: u32 = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;
    const DS: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32;
    const SIMUL: u32 = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0 as u32;
    (flags & (RT | DS)) != 0 && (flags & SIMUL) == 0
}

/// Resting common layout for a resource across `DIRECT` submissions (`WL-S05`).
/// On AMD hosts, graphics-only render targets and depth buffers rest in
/// `LAYOUT_DIRECT_COMMON` (`D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON`) to preserve
/// DCC/HTILE (`46-49 us -> 1-4 us`/RT); non-AMD hosts, non-RT/DSV resources,
/// `SIMULTANEOUS_ACCESS` resources, and any cross-queue, upscaler/RR/FG, or
/// `Present` handoff use shared `LAYOUT_COMMON`.
#[inline]
pub(crate) fn resting_common_layout(
    is_amd: bool,
    is_graphics_target: bool,
    handoff: RestHandoff,
) -> u32 {
    if is_amd && is_graphics_target && handoff == RestHandoff::DirectOnly {
        LAYOUT_DIRECT_COMMON
    } else {
        LAYOUT_COMMON
    }
}

/// Resting common layout for a general graphics-only RT/DSV (`WL-S05`):
/// `LAYOUT_DIRECT_COMMON` on AMD when async compute is disabled and the host
/// resource is not a promoted UAV (`!promoted_rt`) nor `ALLOW_SIMULTANEOUS_ACCESS`;
/// `LAYOUT_COMMON` otherwise.
#[inline]
fn graphics_target_rest(
    is_amd: bool,
    async_compute: bool,
    made_flags: u32,
    promoted_rt: bool,
) -> u32 {
    let is_gfx_target = is_graphics_target_flags(made_flags) && !promoted_rt;
    let handoff = if async_compute {
        RestHandoff::ComputeQueue
    } else {
        RestHandoff::DirectOnly
    };
    resting_common_layout(is_amd, is_gfx_target, handoff)
}

/// Resting layout for `depth_unordered` depth buffers: `LAYOUT_DIRECT_COMMON`
/// on AMD when async compute is off, `LAYOUT_COMMON` otherwise so cross-queue
/// `DIRECT <-> COMPUTE` transitions never mismatch queue-exclusive layouts.
#[inline]
fn depth_unordered_rest(is_amd: bool, async_compute: bool) -> u32 {
    let handoff = if async_compute {
        RestHandoff::ComputeQueue
    } else {
        RestHandoff::DirectOnly
    };
    resting_common_layout(is_amd, true, handoff)
}

/// Emits a `LAYOUT_DIRECT_COMMON -> LAYOUT_COMMON` handoff barrier only when
/// `current_layout == LAYOUT_DIRECT_COMMON` and `handoff != RestHandoff::DirectOnly`
/// (cross-queue `COMPUTE`/`COPY`, upscaler/RR/FG/capture/copyback, or `Present`).
/// Increments `graph::C_AMD_DIRECT_COMMON_HANDOFFS` on every emitted handoff.
#[inline]
pub(crate) fn handoff_from_direct_common(
    resource: *mut core::ffi::c_void,
    sub: [u32; 6],
    current_layout: u32,
    handoff: RestHandoff,
) -> Option<Texture> {
    if current_layout != LAYOUT_DIRECT_COMMON || handoff == RestHandoff::DirectOnly {
        return None;
    }
    graph::count(graph::C_AMD_DIRECT_COMMON_HANDOFFS, 1);
    Some(Texture {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [LAYOUT_DIRECT_COMMON, LAYOUT_COMMON],
        resource,
        sub,
        flags: 0,
    })
}

/// Promotes intra-call `L_prev -> LAYOUT_COMMON -> ... -> L_next` resting runs on
/// eligible general graphics-only RTs/DSVs to `LAYOUT_DIRECT_COMMON` on AMD
/// (`!async_compute && direct`), keeping entry (`L_prev`) and exit (`L_next`)
/// layouts untouched so concurrent command-list recording can never observe a
/// `COMMON` vs `DIRECT_QUEUE_COMMON` mismatch (`id=1334`). Open-ended runs
/// (ending in `LAYOUT_COMMON` / `Present`) remain in `LAYOUT_COMMON`.
fn promote_direct_common_bridges(
    textures: &mut [Texture],
    no_elide: &[bool],
    is_amd: bool,
    async_compute: bool,
    direct: bool,
    mut is_eligible: impl FnMut(usize) -> bool,
) -> u64 {
    if !is_amd || async_compute || !direct || textures.len() < 2 {
        return 0;
    }
    let mut promoted = 0u64;
    let len = textures.len();
    for i in 0..len {
        if textures[i].layout[1] != LAYOUT_COMMON
            || textures[i].layout[0] == LAYOUT_COMMON
            || textures[i].layout[0] == LAYOUT_DIRECT_COMMON
            || textures[i].layout[0] == LAYOUT_DISPLAYED
            || textures[i].flags != 0
            || graph::has_split(textures[i].sync)
            || no_elide.get(i).copied().unwrap_or(false)
            || !is_eligible(i)
            || !pair_legal(textures[i].sync[1], textures[i].access[1], LAYOUT_DIRECT_COMMON)
        {
            continue;
        }
        let res = textures[i].resource;
        let sub = textures[i].sub;
        if res.is_null() {
            continue;
        }
        let mut chain_end = None;
        let mut ok = true;
        for j in (i + 1)..len {
            if textures[j].resource != res || !sub_ranges_overlap(textures[j].sub, sub) {
                continue;
            }
            if textures[j].sub != sub
                || textures[j].layout[0] != LAYOUT_COMMON
                || textures[j].flags != 0
                || graph::has_split(textures[j].sync)
                || no_elide.get(j).copied().unwrap_or(false)
                || !pair_legal(textures[j].sync[0], textures[j].access[0], LAYOUT_DIRECT_COMMON)
            {
                ok = false;
                break;
            }
            if textures[j].layout[1] == LAYOUT_COMMON {
                if !pair_legal(textures[j].sync[1], textures[j].access[1], LAYOUT_DIRECT_COMMON) {
                    ok = false;
                    break;
                }
                continue;
            }
            if textures[j].layout[1] == LAYOUT_DISPLAYED {
                ok = false;
                break;
            }
            chain_end = Some(j);
            break;
        }
        if !ok {
            continue;
        }
        let Some(end) = chain_end else {
            continue;
        };
        textures[i].layout[1] = LAYOUT_DIRECT_COMMON;
        for k in (i + 1)..=end {
            if textures[k].resource == res && textures[k].sub == sub {
                textures[k].layout[0] = LAYOUT_DIRECT_COMMON;
                if k < end {
                    textures[k].layout[1] = LAYOUT_DIRECT_COMMON;
                }
            }
        }
        promoted += 1;
    }
    promoted
}

#[cold]
#[inline(never)]
fn side_special_for(
    layout: u32,
    access: u32,
    sync: u32,
    depth_unordered: bool,
    exact_srv: bool,
    depth_rest_layout: u32,
) -> (u32, u32, u32) {
    if layout == LAYOUT_UNDEFINED {
        return (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, UNDEFINED_SYNC);
    }
    // D3D12 Enhanced Barriers spec: SYNC_ALL cannot be combined with other bits,
    // and SYNC_NONE is only valid with ACCESS_NO_ACCESS (fixes D3D12 error 1417).
    let force_all = ((sync & SYNC_ALL) != 0) | ((sync == SYNC_NONE) & (access != ACCESS_NO_ACCESS));
    let sync = if force_all { SYNC_ALL } else { sync };
    let no_copy = ((sync & SYNC_ALL) != 0) | (sync == SYNC_NONE);
    let sync_with_copy = if no_copy { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (
            resting_common_layout(host_amd(), false, RestHandoff::Present),
            ACCESS_COMMON,
            SYNC_ALL,
        ),
        LAYOUT_UNORDERED_ACCESS if depth_unordered => {
            let no_acc = access == ACCESS_NO_ACCESS;
            (
                depth_rest_layout,
                if no_acc { access } else { ACCESS_COMMON },
                if no_acc { sync } else { sync_with_copy },
            )
        }
        LAYOUT_COMMON if depth_unordered && depth_rest_layout == LAYOUT_DIRECT_COMMON => {
            let cleaned = if (access & ACCESS_UNORDERED_ACCESS) != 0 {
                access & !ACCESS_UNORDERED_ACCESS
            } else {
                access
            };
            (LAYOUT_DIRECT_COMMON, cleaned, sync)
        }
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON | LAYOUT_COMPUTE_COMMON
            if depth_unordered && (access & ACCESS_UNORDERED_ACCESS) != 0 =>
        {
            // D3D12 Enhanced Barriers layout compatibility: depth textures have no UAV,
            // and COMMON layouts reject ACCESS_UNORDERED_ACCESS on non-simultaneous textures.
            (layout, access & !ACCESS_UNORDERED_ACCESS, sync)
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ if !exact_srv => {
            let out_layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            let add_copy = (access != ACCESS_NO_ACCESS) & ((access & ACCESS_SHADER_RESOURCE) != 0);
            (
                out_layout,
                if add_copy { access | ACCESS_COPY_SOURCE } else { access },
                if add_copy { sync_with_copy } else { sync },
            )
        }
        _ => (layout, access, sync),
    };
    let out_sync = normalize_side_sync(layout, access, sync);
    (layout, access, out_sync)
}

#[inline(always)]
fn side_with_for(
    layout: u32,
    access: u32,
    sync: u32,
    depth_unordered: bool,
    exact_srv: bool,
    depth_rest_layout: u32,
) -> (u32, u32, u32) {
    let is_undef = layout == LAYOUT_UNDEFINED;
    let is_common =
        (layout == LAYOUT_COMMON) | (layout == LAYOUT_DIRECT_COMMON) | (layout == LAYOUT_COMPUTE_COMMON);
    let special = (!exact_srv & !is_undef)
        | (layout == LAYOUT_DISPLAYED)
        | (depth_unordered
            & ((layout == LAYOUT_UNORDERED_ACCESS)
                | ((layout == LAYOUT_COMMON) & (depth_rest_layout == LAYOUT_DIRECT_COMMON))
                | (is_common & ((access & ACCESS_UNORDERED_ACCESS) != 0))));
    if special {
        return side_special_for(layout, access, sync, depth_unordered, exact_srv, depth_rest_layout);
    }
    if is_undef {
        return (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, UNDEFINED_SYNC);
    }
    let out_sync = normalize_side_sync(layout, access, sync);
    (layout, access, out_sync)
}

#[cfg(test)]
#[inline(always)]
fn side_with(layout: u32, access: u32, sync: u32, depth_unordered: bool, exact_srv: bool) -> (u32, u32, u32) {
    side_with_for(layout, access, sync, depth_unordered, exact_srv, LAYOUT_COMMON)
}

#[inline(always)]
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    let depth_rest = if depth_unordered {
        depth_unordered_rest(host_amd(), crate::queues::compute_queue())
    } else {
        LAYOUT_COMMON
    };
    side_with_for(layout, access, sync, depth_unordered, exact_srv_layout(), depth_rest)
}

/// True when a title texture barrier is a pure read-only deactivation
/// (`concrete read-only layout -> LAYOUT_UNDEFINED` with `SyncAfter = SYNC_NONE,
/// AccessAfter = ACCESS_NO_ACCESS` and no depth twin). Preserving `SyncAfter = SYNC_NONE`
/// eliminates ~355/frame `SYNC_ALL` WFI stalls while keeping `layout[0] == LAYOUT_UNDEFINED`
/// acquisitions and all write-layout releases at `UNDEFINED_SYNC = SYNC_ALL` (`V5-A2`).
#[inline(always)]
fn readonly_undef_release(
    layout: [u32; 2],
    sync: [u32; 2],
    access: [u32; 2],
    has_twin: bool,
) -> bool {
    const READONLY_LAYOUT_MASK: u32 = (1 << LAYOUT_GENERIC_READ)
        | (1 << LAYOUT_DEPTH_STENCIL_READ)
        | (1 << LAYOUT_SHADER_RESOURCE)
        | (1 << LAYOUT_COPY_SOURCE)
        | (1 << LAYOUT_RESOLVE_SOURCE)
        | (1 << LAYOUT_SHADING_RATE_SOURCE)
        | (1 << LAYOUT_DIRECT_GENERIC_READ)
        | (1 << LAYOUT_DIRECT_SHADER_RESOURCE)
        | (1 << LAYOUT_DIRECT_COPY_SOURCE)
        | (1 << LAYOUT_COMPUTE_GENERIC_READ)
        | (1 << LAYOUT_COMPUTE_SHADER_RESOURCE)
        | (1 << LAYOUT_COMPUTE_COPY_SOURCE);
    let l0 = layout[0];
    (!has_twin)
        & (layout[1] == LAYOUT_UNDEFINED)
        & (sync[1] == SYNC_NONE)
        & (access[1] == ACCESS_NO_ACCESS)
        & (l0 < 32)
        & (((READONLY_LAYOUT_MASK >> (l0 & 31)) & 1) != 0)
        & (access[0] != ACCESS_COMMON)
        & (access[0] != ACCESS_NO_ACCESS)
        & ((access[0] & !TEX_READ_ONLY_ACCESS) == 0)
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
fn made_in_for(layout: u32, depth_unordered: bool, is_amd: bool, async_compute: bool) -> u32 {
    let depth_rest = if depth_unordered {
        depth_unordered_rest(is_amd, async_compute)
    } else {
        LAYOUT_COMMON
    };
    match side_with_for(layout, ACCESS_COMMON, SYNC_ALL, depth_unordered, exact_srv_layout(), depth_rest).0 {
        LAYOUT_UNDEFINED => depth_rest,
        layout => layout,
    }
}

pub(crate) fn made_in(layout: u32, depth_unordered: bool) -> u32 {
    made_in_for(layout, depth_unordered, host_amd(), crate::queues::compute_queue())
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (COPY_SOURCE, COPY_DEST, SHADER_RESOURCE, UNORDERED_ACCESS) with no change
/// of layout, by the D3D12 Enhanced Barriers specification table.
pub(crate) fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21 | 24 | 25 | 27),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22 | 24 | 25 | 28),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23 | 24 | 29),
        ACCESS_UNORDERED_ACCESS => matches!(layout, LAYOUT_UNORDERED_ACCESS | 18 | 20 | 24 | 26),
        _ => false,
    }
}

/// Both layouts allow shader reads, but only the direct one allows depth reads.
/// They are distinct even when the title mentions only the shared access
/// (`W14A-4`, `02-larpcity #526` `ffce03454`, GPL-3.0-or-later).
#[allow(dead_code)] // Cross-file hook awaiting unowned `host.rs` submission reconciliation (`W14A-4`).
pub(crate) fn generic_read(layout: u32) -> bool {
    matches!(layout, LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ)
}

/// Move one plane/mip/slice to the incoming layout named by a title barrier.
/// `(sync, access)` is the consumer barrier's before-side so sequential
/// barriers stay compatible (`SYNC_NONE` is widened to `SYNC_ALL`/`ACCESS_COMMON`).
#[allow(dead_code)] // Cross-file hook awaiting unowned `host.rs` submission reconciliation (`W14A-4`).
pub(crate) fn read_bridge(
    texture: &ID3D12Resource,
    index: u32,
    actual: u32,
    expected: u32,
    before: (u32, u32),
) -> Option<Texture> {
    use windows::core::Interface;
    read_bridge_raw(texture.as_raw(), index, actual, expected, before)
}

/// Exact spec-complete read-only sync scope for `LAYOUT_GENERIC_READ` (`ALL_SHADING | COPY`)
/// and `LAYOUT_DIRECT_GENERIC_READ` (`ALL_SHADING | DEPTH_STENCIL | COPY`), adding
/// `SYNC_RAYTRACING` when RT is active so `read_bridge_raw` never emits blanket `SYNC_ALL`.
#[inline(always)]
const fn generic_read_layout_sync(layout: u32, rt: bool) -> u32 {
    let rt_bit = if rt { SYNC_RAYTRACING } else { 0 };
    if layout == LAYOUT_DIRECT_GENERIC_READ {
        SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | rt_bit
    } else {
        SYNC_ALL_SHADING | SYNC_COPY | rt_bit
    }
}

fn read_bridge_raw(
    resource: *mut core::ffi::c_void,
    index: u32,
    actual: u32,
    expected: u32,
    before: (u32, u32),
) -> Option<Texture> {
    read_bridge_raw_with_rt(resource, index, actual, expected, before, crate::rt::active())
}

fn read_bridge_raw_with_rt(
    resource: *mut core::ffi::c_void,
    index: u32,
    actual: u32,
    expected: u32,
    (sync, access): (u32, u32),
    rt: bool,
) -> Option<Texture> {
    if actual == expected || !generic_read(actual) || !generic_read(expected) {
        return None;
    }
    let before_sync = generic_read_layout_sync(actual, rt);
    let (after_sync, after_access) = if sync == SYNC_NONE {
        (generic_read_layout_sync(expected, rt), ACCESS_COMMON)
    } else {
        (sync, access)
    };
    Some(Texture {
        sync: [before_sync, after_sync],
        access: [ACCESS_COMMON, after_access],
        layout: [actual, expected],
        resource,
        sub: [index, 0, 0, 0, 0, 0],
        flags: 0,
    })
}

/// Widens a narrow `SyncBefore` when upgrading a pre-use depth-read barrier
/// (`W14A-4`, `02-larpcity #526` `ffce03454`).
#[allow(dead_code)] // Cross-file hook awaiting unowned `host.rs` submission reconciliation (`W14A-4`).
#[inline]
pub(crate) fn widen_depth_read_sync_before(barrier: &mut Texture) {
    if barrier.sync[0] == SYNC_NONE {
        barrier.sync[0] = SYNC_ALL;
        barrier.access[0] = ACCESS_COMMON;
    } else if matches!(barrier.layout[0], LAYOUT_DIRECT_GENERIC_READ | LAYOUT_DEPTH_STENCIL_READ)
        && (barrier.access[0] & ACCESS_DEPTH_STENCIL_READ) != 0
        && (barrier.sync[0] & (SYNC_ALL | SYNC_DEPTH_STENCIL)) == 0
    {
        barrier.sync[0] |= SYNC_DEPTH_STENCIL;
    }
}

/// Visits flattened subresource indices covered by `sub` in plane-major order
/// (`W14A-4`, `02-larpcity #526` `ffce03454`).
#[allow(dead_code)] // Cross-file hook awaiting unowned `host.rs` submission reconciliation (`W14A-4`).
pub(crate) fn for_subresources(shape: [u32; 3], sub: [u32; 6], mut visit: impl FnMut(u32)) {
    let [mips, slices, planes] = shape;
    let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
        return;
    };
    if sub[1] == 0 {
        if sub[0] == u32::MAX {
            (0..total).for_each(visit);
        } else if sub[0] < total {
            visit(sub[0]);
        }
        return;
    }
    let range = |at: usize, limit: u32| sub[at]..sub[at].saturating_add(sub[at + 1]).min(limit);
    for plane in range(4, planes) {
        for slice in range(2, slices) {
            for mip in range(0, mips) {
                visit((plane * slices + slice) * mips + mip);
            }
        }
    }
}

/// Inserts cross-list depth-read reconciliation bridges in reverse index order
/// while shifting parallel index lists (`zeroed`, `copied`, etc.) to stay aligned
/// (`W14A-4`, `02-larpcity #526` `ffce03454`).
#[allow(dead_code)] // Cross-file hook awaiting unowned `host.rs` submission reconciliation (`W14A-4`).
pub(crate) fn insert_depth_read_repairs(
    textures: &mut Vec<Texture>,
    repairs: &mut Vec<(usize, Texture)>,
    shift_indices: &mut [&mut Vec<usize>],
) {
    repairs.sort_by_key(|&(at, _)| at);
    for (at, bridge) in repairs.drain(..).rev() {
        textures.insert(at, bridge);
        for list in shift_indices.iter_mut() {
            for index in list.iter_mut() {
                if *index >= at {
                    *index += 1;
                }
            }
        }
    }
}

/// Whether barrier range `sub` covers subresource `subresource` (by its
/// index) of a texture of `shape` (`[mips, slices, planes]`).
pub(crate) fn subresource_in_range(shape: [u32; 3], sub: [u32; 6], subresource: u32) -> bool {
    let [mips, slices, planes] = shape;
    if mips == 0
        || slices == 0
        || planes == 0
        || mips
            .checked_mul(slices)
            .and_then(|n| n.checked_mul(planes))
            .is_none_or(|total| subresource >= total)
    {
        return false;
    }
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == subresource;
    }
    let (mip, slice, plane) = (subresource % mips, (subresource / mips) % slices, subresource / (mips * slices));
    let within = |at: u32, first: u32, count: u32| at >= first && at < first.saturating_add(count);
    within(mip, sub[0], sub[1]) && within(slice, sub[2], sub[3]) && within(plane, sub[4], sub[5])
}

/// Resolves the host layout of flattened `subresource` from `initial` (the
/// submitted layout) plus `entries` recorded in the current command list in
/// order, returning `Some((layout, from_in_list))` or `None` if `subresource`
/// is out of range for `shape` (`17-revive` `e1e6790` / `#145`).
pub(crate) fn resolve_subresource_layout_sourced(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<(u32, bool)> {
    let [mips, slices, planes] = shape;
    if subresource >= mips.checked_mul(slices)?.checked_mul(planes)? {
        return None;
    }
    let mut layout = initial;
    let mut from_in_list = false;
    for (sub, stated) in entries {
        if subresource_in_range(shape, sub, subresource) {
            layout = stated;
            from_in_list = true;
        }
    }
    Some((layout, from_in_list))
}

/// The layout of subresource `subresource` of a texture of `shape`, from
/// `initial` with the barrier entries `(sub, layout)` applied in order;
/// `None` past its last subresource.
#[cfg(test)]
pub(crate) fn resolve_subresource_layout(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    resolve_subresource_layout_sourced(shape, initial, entries, subresource).map(|(layout, _)| layout)
}

/// Whether a title-issued GPU copy (`CopyResource` / `CopyTextureRegion` /
/// `read_back`) reading a title-managed texture in `layout` needs a temporary
/// `layout -> LAYOUT_COPY_SOURCE -> layout` bracket (`17-revive` `e1e6790` / `#145`).
/// Requires `from_in_list`: when a copy runs on a parallel-encoded or
/// unsubmitted follow-up list (`from_in_list == false`), the texture's
/// submitted `initial` layout may be stale (an earlier unsubmitted list already
/// transitioned it from `LAYOUT_SHADER_RESOURCE` to `LAYOUT_COPY_SOURCE`).
pub(crate) fn needs_title_copy_bracket(layout: u32, from_in_list: bool) -> bool {
    from_in_list && layout != LAYOUT_UNDEFINED && !holds(layout, ACCESS_COPY_SOURCE)
}

/// Whether a host-layer copy (`dlssfg` upscaler input copy, `texture::alias`
/// cast-view copy) reading a title texture that the title left in a shader-read
/// layout needs a temporary `layout -> LAYOUT_COPY_SOURCE -> layout` bracket.
pub(crate) fn needs_layer_copy_bracket(layout: u32, from_in_list: bool) -> bool {
    layout != LAYOUT_UNDEFINED
        && !holds(layout, ACCESS_COPY_SOURCE)
        && (layout == LAYOUT_SHADER_RESOURCE
            || layout == LAYOUT_DIRECT_SHADER_RESOURCE
            || layout == LAYOUT_COMPUTE_SHADER_RESOURCE
            || from_in_list)
}

/// Brackets a title-issued GPU copy reading `texture` (`subresource = Some(i)`
/// for `CopyTextureRegion` / `read_back`, `None` for whole-texture
/// `CopyResource`) to `LAYOUT_COPY_SOURCE` and back whenever this command list
/// explicitly placed the source in a layout that does not hold
/// `ACCESS_COPY_SOURCE`.
pub(crate) fn bracket_title_copy(
    list: &HostList,
    texture: &crate::resource::HostTexture,
    subresource: Option<u32>,
) -> (Vec<Texture>, Vec<Texture>) {
    bracket_copy_with(list, texture, subresource, needs_title_copy_bracket)
}

/// Brackets a host-layer GPU copy (`dlssfg`, `texture::alias`) reading a title
/// texture whose layout may have been set to `LAYOUT_SHADER_RESOURCE` in an
/// earlier list (`LARP_EXACT_SRV_LAYOUT=1`).
pub(crate) fn bracket_layer_copy(
    list: &HostList,
    texture: &crate::resource::HostTexture,
    subresource: Option<u32>,
) -> (Vec<Texture>, Vec<Texture>) {
    bracket_copy_with(list, texture, subresource, needs_layer_copy_bracket)
}

/// Coalesces single-subresource texture barriers in `barriers[start..]` for the
/// same resource/state into `WHOLE` or minimal 3D `[mip, slice, plane]` boxes
/// (`W9C-4` / Moonshot v6 `54-opex 2a2b7c6f`).
fn coalesce_texture_barriers_tail(shape: [u32; 3], barriers: &mut Vec<Texture>, start: usize) {
    if barriers.len().saturating_sub(start) <= 1 {
        return;
    }
    let mips = shape[0].max(1);
    let slices = shape[1].max(1);
    let planes = shape[2].max(1);
    let total = (mips as u64)
        .saturating_mul(slices as u64)
        .saturating_mul(planes as u64);
    let tail = barriers.split_off(start);
    let mut out: Vec<Texture> = Vec::with_capacity(tail.len());
    let mut visited = vec![false; tail.len()];
    for i in 0..tail.len() {
        if visited[i] {
            continue;
        }
        let base = tail[i];
        if base.sub[1] != 0 || base.sub[0] == ALL_SUBRESOURCES {
            visited[i] = true;
            out.push(base);
            continue;
        }
        let mut coords: Vec<(u32, u32, u32)> = Vec::new();
        for j in i..tail.len() {
            if visited[j] {
                continue;
            }
            let cand = tail[j];
            if cand.sub[1] == 0
                && cand.sub[0] != ALL_SUBRESOURCES
                && cand.resource == base.resource
                && cand.sync == base.sync
                && cand.access == base.access
                && cand.layout == base.layout
                && cand.flags == base.flags
            {
                visited[j] = true;
                let idx = cand.sub[0];
                let mip = idx % mips;
                let slice = (idx / mips) % slices;
                let plane = idx / (mips * slices);
                coords.push((plane, slice, mip));
            }
        }
        if coords.len() <= 1 {
            out.push(base);
            continue;
        }
        coords.sort_unstable();
        coords.dedup();
        if (coords.len() as u64) == total && total > 0 {
            let mut whole = base;
            whole.sub = WHOLE;
            out.push(whole);
            continue;
        }
        // Pass 1: merge contiguous mips per (plane, slice).
        let mut mip_runs: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(coords.len());
        for (plane, slice, mip) in coords {
            if let Some(last) = mip_runs.last_mut()
                && last.0 == plane
                && last.1 == slice
                && last.2 + last.3 == mip
            {
                last.3 += 1;
            } else {
                mip_runs.push((plane, slice, mip, 1));
            }
        }
        // Pass 2: merge consecutive slices with identical (plane, mip_first, mip_cnt).
        mip_runs.sort_unstable_by_key(|&(p, s, mf, mc)| (p, mf, mc, s));
        let mut slice_runs: Vec<(u32, u32, u32, u32, u32)> = Vec::with_capacity(mip_runs.len());
        for (plane, slice, mf, mc) in mip_runs {
            if let Some(last) = slice_runs.last_mut()
                && last.0 == plane
                && last.3 == mf
                && last.4 == mc
                && last.1 + last.2 == slice
            {
                last.2 += 1;
            } else {
                slice_runs.push((plane, slice, 1, mf, mc));
            }
        }
        // Pass 3: merge consecutive planes with identical (slice_first, slice_cnt, mip_first, mip_cnt).
        slice_runs.sort_unstable_by_key(|&(p, sf, sc, mf, mc)| (sf, sc, mf, mc, p));
        let mut boxes: Vec<(u32, u32, u32, u32, u32, u32)> = Vec::with_capacity(slice_runs.len());
        for (plane, sf, sc, mf, mc) in slice_runs {
            if let Some(last) = boxes.last_mut()
                && last.2 == sf
                && last.3 == sc
                && last.4 == mf
                && last.5 == mc
                && last.0 + last.1 == plane
            {
                last.1 += 1;
            } else {
                boxes.push((plane, 1, sf, sc, mf, mc));
            }
        }
        for (pf, pc, sf, sc, mf, mc) in boxes {
            let mut b = base;
            b.sub = if pc == 1 && sc == 1 && mc == 1 {
                [mf + mips * sf + mips * slices * pf, 0, 0, 0, 0, 0]
            } else {
                [mf, mc, sf, sc, pf, pc]
            };
            out.push(b);
        }
    }
    barriers.extend(out);
}

/// Coalesces per-subresource texture barriers for a texture of `shape = [mips, slices, planes]`
/// into `WHOLE` or minimal 3D subresource boxes.
pub(crate) fn coalesce_texture_barriers(shape: [u32; 3], barriers: &mut Vec<Texture>) {
    coalesce_texture_barriers_tail(shape, barriers, 0);
}

#[cfg(test)]
pub(crate) fn texture_for_test(
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
) -> Texture {
    Texture { sync, access, layout, resource: resource as *mut core::ffi::c_void, sub, flags: 0 }
}

fn bracket_copy_with(
    list: &HostList,
    texture: &crate::resource::HostTexture,
    subresource: Option<u32>,
    needs: fn(u32, bool) -> bool,
) -> (Vec<Texture>, Vec<Texture>) {
    if texture.rest().is_some() {
        return (Vec::new(), Vec::new());
    }
    let mut there = Vec::new();
    let mut back = Vec::new();
    match subresource {
        Some(sub) => {
            if let Some((layout, from_in_list)) = list.layout_of_now_sourced(texture, sub)
                && needs(layout, from_in_list)
            {
                let [to, from] = around(&texture.texture, [sub, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE);
                there.push(to);
                back.push(from);
            }
        }
        None => {
            for (sub, layout, from_in_list) in list.layouts_now_sourced(texture) {
                if needs(layout, from_in_list) {
                    let [to, from] = around(&texture.texture, sub, layout, ACCESS_COPY_SOURCE);
                    there.push(to);
                    back.push(from);
                }
            }
            if there.len() > 1 {
                let shape = texture.shape();
                coalesce_texture_barriers_tail(shape, &mut there, 0);
                coalesce_texture_barriers_tail(shape, &mut back, 0);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    if !there.is_empty() {
        use windows::core::Interface;
        graph::invalidate_cross_list_resource_entries(texture.texture.as_raw() as usize);
    }
    (there, back)
}

/// Default layout-compatible `(access, sync)` pair for enhanced layout `layout`
/// (never sets `ACCESS_DEPTH_STENCIL_READ` on color-capable generic layouts;
/// `37-legend` `4b58fe3`).
pub(crate) fn layout_default_access_sync(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON | LAYOUT_COMPUTE_COMMON => (ACCESS_COMMON, SYNC_ALL),
        LAYOUT_GENERIC_READ | LAYOUT_COMPUTE_GENERIC_READ => {
            (ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, SYNC_ALL_SHADING | SYNC_COPY)
        }
        LAYOUT_DIRECT_GENERIC_READ => (ACCESS_COMMON, SYNC_ALL),
        LAYOUT_RENDER_TARGET => (ACCESS_RENDER_TARGET, SYNC_RENDER_TARGET),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS => {
            (ACCESS_UNORDERED_ACCESS, SYNC_ALL_SHADING | SYNC_CLEAR_UAV)
        }
        LAYOUT_COMPUTE_UNORDERED_ACCESS => {
            (ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV)
        }
        LAYOUT_DEPTH_STENCIL_WRITE => (ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ, SYNC_DEPTH_STENCIL),
        LAYOUT_DEPTH_STENCIL_READ => (ACCESS_DEPTH_STENCIL_READ, SYNC_DEPTH_STENCIL),
        LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE => (ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING),
        LAYOUT_COMPUTE_SHADER_RESOURCE => (ACCESS_SHADER_RESOURCE, SYNC_COMPUTE_SHADING | SYNC_RAYTRACING),
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE | LAYOUT_COMPUTE_COPY_SOURCE => (ACCESS_COPY_SOURCE, SYNC_COPY),
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST | LAYOUT_COMPUTE_COPY_DEST => (ACCESS_COPY_DEST, SYNC_COPY),
        LAYOUT_RESOLVE_SOURCE => (ACCESS_RESOLVE_SOURCE, SYNC_RESOLVE),
        LAYOUT_RESOLVE_DEST => (ACCESS_RESOLVE_DEST, SYNC_RESOLVE),
        LAYOUT_SHADING_RATE_SOURCE => (ACCESS_SHADING_RATE_SOURCE, SYNC_PIXEL_SHADING),
        _ => (ACCESS_COMMON, SYNC_ALL),
    }
}

/// Pair of enhanced texture barriers bridging subresource range `sub` of `texture`
/// from `layout` into `LAYOUT_COMMON` (for legacy `ResourceBarrier` interop such as
/// AMD FidelityFX) and back to `layout` afterward (`37-legend` `4b58fe3`).
pub(crate) fn common_bridge(texture: &ID3D12Resource, sub: [u32; 6], layout: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    if let Some(to_common) = handoff_from_direct_common(resource, sub, layout, RestHandoff::UpscalerOrFg) {
        return [
            to_common,
            Texture {
                sync: [SYNC_ALL, SYNC_ALL],
                access: [ACCESS_COMMON, ACCESS_COMMON],
                layout: [LAYOUT_COMMON, LAYOUT_DIRECT_COMMON],
                resource,
                sub,
                flags: 0,
            },
        ];
    }
    let (access, sync) = layout_default_access_sync(layout);
    [
        Texture {
            sync: [sync, SYNC_ALL],
            access: [access, ACCESS_COMMON],
            layout: [layout, LAYOUT_COMMON],
            resource,
            sub,
            flags: 0,
        },
        Texture {
            sync: [SYNC_ALL, sync],
            access: [ACCESS_COMMON, access],
            layout: [LAYOUT_COMMON, layout],
            resource,
            sub,
            flags: 0,
        },
    ]
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    use windows::core::Interface;
    let mut there = Vec::new();
    let mut back = Vec::new();
    for (sub, layout) in texture.layouts() {
        if layout == LAYOUT_DIRECT_COMMON && access != ACCESS_COPY_DEST {
            let resource = texture.texture.as_raw();
            if let Some(to_common) =
                handoff_from_direct_common(resource, sub, layout, RestHandoff::UpscalerOrFg)
            {
                there.push(to_common);
                back.push(Texture {
                    sync: [SYNC_ALL, SYNC_ALL],
                    access: [ACCESS_COMMON, ACCESS_COMMON],
                    layout: [LAYOUT_COMMON, LAYOUT_DIRECT_COMMON],
                    resource,
                    sub,
                    flags: 0,
                });
                continue;
            }
        }
        if holds(layout, access) {
            continue;
        }
        let [to, from] = around(&texture.texture, sub, layout, access);
        there.push(to);
        back.push(from);
    }
    if there.len() > 1 {
        let shape = texture.shape();
        coalesce_texture_barriers_tail(shape, &mut there, 0);
        coalesce_texture_barriers_tail(shape, &mut back, 0);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    if !there.is_empty() {
        use windows::core::Interface;
        graph::invalidate_cross_list_resource_entries(texture.texture.as_raw() as usize);
    }
    (there, back)
}

/// Returns `(sync, access)` for transitioning out of and back into `layout` inside [`around`].
/// Concrete single-purpose layouts (including `*UNORDERED_ACCESS`, which only permits
/// `ACCESS_UNORDERED_ACCESS` on shading + clear-UAV stages) use [`layout_default_access_sync`]
/// to avoid unnecessary `SYNC_ALL` / `go_idle` stalls; `UNDEFINED`, `*COMMON`, and
/// `*GENERIC_READ` stay conservative.
#[inline]
fn around_layout_sync_access(layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (UNDEFINED_SYNC, ACCESS_NO_ACCESS),
        LAYOUT_RENDER_TARGET
        | LAYOUT_UNORDERED_ACCESS
        | LAYOUT_DIRECT_UNORDERED_ACCESS
        | LAYOUT_COMPUTE_UNORDERED_ACCESS
        | LAYOUT_DEPTH_STENCIL_WRITE
        | LAYOUT_DEPTH_STENCIL_READ
        | LAYOUT_SHADER_RESOURCE
        | LAYOUT_DIRECT_SHADER_RESOURCE
        | LAYOUT_COMPUTE_SHADER_RESOURCE
        | LAYOUT_COPY_SOURCE
        | LAYOUT_DIRECT_COPY_SOURCE
        | LAYOUT_COMPUTE_COPY_SOURCE
        | LAYOUT_COPY_DEST
        | LAYOUT_DIRECT_COPY_DEST
        | LAYOUT_COMPUTE_COPY_DEST
        | LAYOUT_RESOLVE_SOURCE
        | LAYOUT_RESOLVE_DEST
        | LAYOUT_SHADING_RATE_SOURCE => {
            let (access, sync) = layout_default_access_sync(layout);
            (sync, access)
        }
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (LAYOUT_SHADER_RESOURCE, SYNC_ALL_SHADING),
        ACCESS_UNORDERED_ACCESS => (LAYOUT_UNORDERED_ACCESS, SYNC_ALL_SHADING),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    let (sync, held) = around_layout_sync_access(layout);
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

fn texture_copy_same_layout_raw(
    resource: *mut core::ffi::c_void,
    sub: [u32; 6],
    layout: u32,
    raytracing: bool,
) -> Option<[Texture; 2]> {
    let rt = if raytracing { SYNC_RAYTRACING } else { 0 };
    let direct_sync = SYNC_ALL_SHADING
        | SYNC_RENDER_TARGET
        | SYNC_DEPTH_STENCIL
        | SYNC_COPY
        | SYNC_RESOLVE
        | SYNC_CLEAR_UAV
        | rt;
    let compute_sync = SYNC_COMPUTE_SHADING | SYNC_COPY | SYNC_CLEAR_UAV | rt;
    let (sync, before_access, after_access) = match layout {
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON => (
            direct_sync,
            ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
            ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
        ),
        LAYOUT_COMPUTE_COMMON => (
            compute_sync,
            ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
            ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
        ),
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => (
            direct_sync,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
        ),
        LAYOUT_COMPUTE_GENERIC_READ => (
            SYNC_COMPUTE_SHADING | SYNC_COPY | rt,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
        ),
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE => {
            (direct_sync, ACCESS_COPY_SOURCE, ACCESS_COPY_SOURCE)
        }
        LAYOUT_COMPUTE_COPY_SOURCE => {
            (SYNC_COMPUTE_SHADING | SYNC_COPY | rt, ACCESS_COPY_SOURCE, ACCESS_COPY_SOURCE)
        }
        _ => return None,
    };
    Some([
        Texture {
            sync: [sync, SYNC_COPY],
            access: [before_access, ACCESS_COPY_SOURCE],
            layout: [layout, layout],
            resource,
            sub,
            flags: 0,
        },
        Texture {
            sync: [SYNC_COPY, sync],
            access: [ACCESS_COPY_SOURCE, after_access],
            layout: [layout, layout],
            resource,
            sub,
            flags: 0,
        },
    ])
}

/// Resource-scoped same-layout texture barrier pair for a copy reading
/// subresources `sub` of `texture` when the list's tracked host `layout`
/// already holds `ACCESS_COPY_SOURCE` (`V5-A2`): avoids emitting global
/// `Wait::TextureCopyBefore` / `Wait::TextureCopyAfter` barriers.
pub(crate) fn texture_copy_same_layout(
    texture: &ID3D12Resource,
    sub: [u32; 6],
    layout: u32,
    raytracing: bool,
) -> Option<[Texture; 2]> {
    use windows::core::Interface;
    texture_copy_same_layout_raw(texture.as_raw(), sub, layout, raytracing)
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x40 | 0x80 | 0xc0 if exact_srv_layout() => LAYOUT_SHADER_RESOURCE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// Barriers around an internal compute write into a texture resting in SRV layout.
#[allow(dead_code)]
pub(crate) fn srv_to_uav_around(texture: &ID3D12Resource) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    let sub = [u32::MAX, 0, 0, 0, 0, 0];
    [
        Texture {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
            resource,
            sub,
            flags: 0,
        },
        Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            resource,
            sub,
            flags: 0,
        },
    ]
}

/// One `Barrier` call of the texture barriers `barriers` directly into an
/// `ID3D12GraphicsCommandList7` (zero COM cast overhead; nothing for none).
pub(crate) fn record_textures7(list7: &ID3D12GraphicsCommandList7, barriers: &[Texture]) {
    if !barriers.is_empty() {
        record(list7, &[], &[], barriers);
    }
}

/// Transitions layer-owned committed textures with legacy `ResourceBarrier`
/// (`ALL_SHADER_RESOURCE` <-> `UNORDERED_ACCESS`). Intentionally kept legacy for
/// private textures handed to legacy-barrier runtimes (FidelityFX Denoiser /
/// Upscaler in unowned `rr/fsr_rr.rs` & `rr/convert.rs`, `27-cnf-kittygasm` `ac71639`)
/// so enhanced `Barrier()` and legacy `ResourceBarrier()` are never mixed there.
pub(crate) fn record_legacy_transitions(
    list: &ID3D12GraphicsCommandList,
    textures: &[&ID3D12Resource],
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    use std::mem::ManuallyDrop;
    if textures.is_empty() || before == after {
        return;
    }
    let barriers: Vec<D3D12_RESOURCE_BARRIER> = textures
        .iter()
        .map(|&tex| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: borrowed pointer; `ManuallyDrop` ensures no release on drop.
                    pResource: unsafe { std::mem::transmute_copy(tex) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        })
        .collect();
    // SAFETY: valid open command list and borrowed live textures currently in `before` state.
    unsafe { list.ResourceBarrier(&barriers) };
    {
        use windows::core::Interface;
        let mut stack = [0usize; 16];
        if textures.len() <= stack.len() {
            for (slot, &tex) in stack.iter_mut().zip(textures.iter()) {
                *slot = tex.as_raw() as usize;
            }
            graph::invalidate_cross_list_resources_entries(&stack[..textures.len()]);
        } else {
            let raws: Vec<usize> = textures.iter().map(|&tex| tex.as_raw() as usize).collect();
            graph::invalidate_cross_list_resources_entries(&raws);
        }
    }
}

/// Maps a legacy `D3D12_RESOURCE_STATES` mask to an Enhanced Barrier
/// `(sync, access, layout)` tuple suitable for non-`rest` resources on `list7`.
#[inline]
pub(crate) fn state_to_barrier_sync_access_layout(state: D3D12_RESOURCE_STATES) -> (u32, u32, u32) {
    let raw = state.0 as u32;
    if raw == 0 {
        return (SYNC_ALL, ACCESS_COMMON, LAYOUT_COMMON);
    }
    if raw == D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32 {
        return (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET);
    }
    if raw == D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32 {
        return (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS);
    }
    if raw == D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32 {
        return (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE);
    }
    if raw == D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32 {
        return (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_READ);
    }
    if raw == D3D12_RESOURCE_STATE_COPY_DEST.0 as u32 {
        return (SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_COPY_DEST);
    }
    if raw == D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32 {
        return (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE);
    }
    if raw == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32 {
        return (SYNC_NON_PIXEL_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE);
    }
    if raw == D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32 {
        return (SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE);
    }
    if raw == D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32 {
        return (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE);
    }
    let mut sync = 0u32;
    let mut access = 0u32;
    if raw & D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 as u32 != 0 {
        sync |= SYNC_VERTEX_SHADING | SYNC_ALL_SHADING;
        access |= ACCESS_VERTEX_BUFFER | ACCESS_CONSTANT_BUFFER;
    }
    if raw & D3D12_RESOURCE_STATE_INDEX_BUFFER.0 as u32 != 0 {
        sync |= SYNC_INDEX_INPUT;
        access |= ACCESS_INDEX_BUFFER;
    }
    if raw & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32 != 0 {
        sync |= SYNC_NON_PIXEL_SHADING;
        access |= ACCESS_SHADER_RESOURCE;
    }
    if raw & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32 != 0 {
        sync |= SYNC_PIXEL_SHADING;
        access |= ACCESS_SHADER_RESOURCE;
    }
    if raw & D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0 as u32 != 0 {
        sync |= SYNC_EXECUTE_INDIRECT;
        access |= ACCESS_INDIRECT_ARGUMENT;
    }
    if raw & D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32 != 0 {
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_SOURCE;
    }
    if raw & D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32 != 0 {
        sync |= SYNC_DEPTH_STENCIL;
        access |= ACCESS_DEPTH_STENCIL_READ;
    }
    if raw & D3D12_RESOURCE_STATE_COPY_DEST.0 as u32 != 0 {
        sync |= SYNC_COPY;
        access |= ACCESS_COPY_DEST;
    }
    if raw & D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32 != 0 {
        sync |= SYNC_ALL_SHADING | SYNC_CLEAR_UAV;
        access |= ACCESS_UNORDERED_ACCESS;
    }
    if raw & D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32 != 0 {
        sync |= SYNC_RENDER_TARGET;
        access |= ACCESS_RENDER_TARGET;
    }
    if sync == 0 {
        sync = SYNC_ALL;
        access = ACCESS_COMMON;
    }
    (sync, access, state_layout(raw))
}

#[inline]
fn enhanced_access_to_legacy_state(access: u32, layout: u32) -> D3D12_RESOURCE_STATES {
    if access == ACCESS_COMMON && layout == LAYOUT_COMMON {
        return D3D12_RESOURCE_STATE_COMMON;
    }
    let mut s = 0i32;
    if access & ACCESS_COPY_DEST != 0 {
        s |= D3D12_RESOURCE_STATE_COPY_DEST.0;
    }
    if access & ACCESS_COPY_SOURCE != 0 {
        s |= D3D12_RESOURCE_STATE_COPY_SOURCE.0;
    }
    if access & ACCESS_UNORDERED_ACCESS != 0 {
        s |= D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0;
    }
    if access & ACCESS_RENDER_TARGET != 0 {
        s |= D3D12_RESOURCE_STATE_RENDER_TARGET.0;
    }
    if access & ACCESS_DEPTH_STENCIL_WRITE != 0 {
        s |= D3D12_RESOURCE_STATE_DEPTH_WRITE.0;
    }
    if access & ACCESS_DEPTH_STENCIL_READ != 0 {
        s |= D3D12_RESOURCE_STATE_DEPTH_READ.0;
    }
    if access & ACCESS_SHADER_RESOURCE != 0 {
        s |= D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0;
    }
    if access & ACCESS_INDIRECT_ARGUMENT != 0 {
        s |= D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0;
    }
    D3D12_RESOURCE_STATES(s)
}

/// Emits texture Enhanced Barriers onto `list` and mirrors into its POD stream.
#[inline]
pub(crate) fn record_textures7_for_list(list: &HostList, barriers: &[Texture]) {
    if !barriers.is_empty() {
        record_for_list(list, &[], &[], barriers);
    }
}

/// Emits a whole-buffer Enhanced Barrier onto `list` and mirrors into its POD stream.
#[inline]
pub(crate) fn transition_buffer_enhanced7_for_list(
    list: &HostList,
    res: &ID3D12Resource,
    before_sync: u32,
    after_sync: u32,
    before_access: u32,
    after_access: u32,
) {
    let barrier = [Buffer {
        sync: [before_sync, after_sync],
        access: [before_access, after_access],
        resource: res.as_raw(),
        offset: 0,
        size: u64::MAX,
    }];
    record_for_list(list, &[], &barrier, &[]);
}

/// Emits a whole-buffer Enhanced Barrier directly onto `list7` (`offset = 0`, `size = u64::MAX`,
/// as required by Windows D3D12 Enhanced Barriers). Buffers have no layout and interop freely
/// with legacy barriers (`V7-E2`).
#[inline]
pub(crate) fn transition_buffer_enhanced7(
    list7: &ID3D12GraphicsCommandList7,
    res: &ID3D12Resource,
    before_sync: u32,
    after_sync: u32,
    before_access: u32,
    after_access: u32,
) {
    let barrier = [Buffer {
        sync: [before_sync, after_sync],
        access: [before_access, after_access],
        resource: res.as_raw(),
        offset: 0,
        size: u64::MAX,
    }];
    record(list7, &[], &barrier, &[]);
}

/// Emits global and whole-buffer Enhanced Barriers directly onto `list7`.
#[inline]
pub(crate) fn record_globals_and_buffers7(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    buffers: &[Buffer],
) {
    if !globals.is_empty() || !buffers.is_empty() {
        record(list7, globals, buffers, &[]);
    }
}

/// Builds a whole-buffer Enhanced UAV barrier for a raw live buffer pointer.
#[inline]
pub(crate) fn buffer_uav_raw(resource: *mut core::ffi::c_void, sync: u32) -> Buffer {
    Buffer {
        sync: [sync, sync],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        resource,
        offset: 0,
        size: u64::MAX,
    }
}

/// Emits a whole-buffer Enhanced Barrier on `list`, falling back to legacy `ResourceBarrier`
/// ONLY if `list` does not implement `ID3D12GraphicsCommandList7` (non-Agility OS).
pub(crate) fn transition_buffer_enhanced(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    before_sync: u32,
    after_sync: u32,
    before_access: u32,
    after_access: u32,
) {
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        transition_buffer_enhanced7(&list7, res, before_sync, after_sync, before_access, after_access);
    } else {
        let before = enhanced_access_to_legacy_state(before_access, LAYOUT_COMMON);
        let after = enhanced_access_to_legacy_state(after_access, LAYOUT_COMMON);
        if before != after {
            // SAFETY: legacy non-Agility fallback on an open list with a live buffer.
            unsafe { list.ResourceBarrier(&[crate::host::transition(res, before, after)]) };
        }
    }
}

/// Narrows an Enhanced Barrier sync mask so it never contains bits illegal for
/// `list_type` (`COMPUTE` rejects graphics-only & umbrella `ALL_SHADING`/`NON_PIXEL_SHADING`;
/// `COPY` accepts only `SYNC_COPY`/`SYNC_COPY_RTAS`, `SYNC_ALL`, `SYNC_NONE`, or `SYNC_SPLIT`).
#[inline]
pub(crate) fn queue_safe_sync(sync: u32, list_type: D3D12_COMMAND_LIST_TYPE) -> u32 {
    if sync == SYNC_NONE || sync == SYNC_ALL || sync == SYNC_SPLIT {
        return sync;
    }
    if list_type == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        const BROAD_SHADING: u32 =
            SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_PIXEL_SHADING | SYNC_VERTEX_SHADING;
        const GFX_ONLY: u32 =
            SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL | SYNC_INDEX_INPUT | SYNC_RESOLVE | SYNC_DRAW;
        let mut s = sync & !GFX_ONLY;
        if (s & BROAD_SHADING) != 0 {
            s = (s & !BROAD_SHADING) | SYNC_COMPUTE_SHADING;
        }
        if s == 0 { SYNC_ALL } else { s }
    } else if list_type == D3D12_COMMAND_LIST_TYPE_COPY {
        let s = sync & (SYNC_COPY | SYNC_COPY_RTAS);
        if s == 0 { SYNC_ALL } else { s }
    } else {
        sync
    }
}

/// Builds a whole-texture Enhanced [`Texture`] barrier (`WHOLE`, `flags = 0`)
/// from legacy `D3D12_RESOURCE_STATES`, narrowing sync bits for `list_type`.
/// Note `D3D12_BARRIER_LAYOUT_PRESENT == D3D12_BARRIER_LAYOUT_COMMON == 0`.
#[inline]
pub(crate) fn state_transition_texture(
    res: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
    list_type: D3D12_COMMAND_LIST_TYPE,
) -> Texture {
    let (bs, ba, bl) = state_to_barrier_sync_access_layout(before);
    let (as_, aa, al) = state_to_barrier_sync_access_layout(after);
    Texture {
        sync: [queue_safe_sync(bs, list_type), queue_safe_sync(as_, list_type)],
        access: [ba, aa],
        layout: [bl, al],
        resource: res.as_raw(),
        sub: WHOLE,
        flags: 0,
    }
}

/// Emits a batch of whole-texture Enhanced Barriers from legacy states directly onto
/// `list7` (zero COM cast overhead; skips `before == after` no-ops; stack-buffered up to 16).
pub(crate) fn record_state_transitions7(
    list7: &ID3D12GraphicsCommandList7,
    transitions: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    if transitions.is_empty() {
        return;
    }
    // SAFETY: valid open command list.
    let list_type = unsafe { list7.GetType() };
    let mut stack = [Texture {
        sync: [0, 0],
        access: [0, 0],
        layout: [0, 0],
        resource: std::ptr::null_mut(),
        sub: WHOLE,
        flags: 0,
    }; 16];
    let mut count = 0usize;
    let mut heap: Option<Vec<Texture>> = None;
    for &(res, before, after) in transitions {
        if before == after {
            continue;
        }
        let t = state_transition_texture(res, before, after, list_type);
        if let Some(v) = &mut heap {
            v.push(t);
        } else if count < stack.len() {
            stack[count] = t;
            count += 1;
        } else {
            let mut v = Vec::with_capacity(transitions.len());
            v.extend_from_slice(&stack[..count]);
            v.push(t);
            heap = Some(v);
        }
    }
    if let Some(v) = heap {
        record(list7, &[], &[], &v);
    } else if count > 0 {
        record(list7, &[], &[], &stack[..count]);
    }
}

/// Emits a batch of whole-texture Enhanced Barriers from legacy states on `list`,
/// falling back to legacy `ResourceBarrier` ONLY inside `transition_enhanced` if
/// `list` lacks `ID3D12GraphicsCommandList7` (non-Agility OS).
pub(crate) fn record_state_transitions(
    list: &ID3D12GraphicsCommandList,
    transitions: &[(&ID3D12Resource, D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)],
) {
    if transitions.is_empty() {
        return;
    }
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        record_state_transitions7(&list7, transitions);
    } else {
        for &(res, before, after) in transitions {
            if before == after {
                continue;
            }
            let (bs, ba, bl) = state_to_barrier_sync_access_layout(before);
            let (as_, aa, al) = state_to_barrier_sync_access_layout(after);
            transition_enhanced(list, res, bs, as_, ba, aa, bl, al);
        }
    }
}

/// Emits one fused `ID3D12GraphicsCommandList7::Barrier` call combining a whole-buffer
/// transition with a whole-texture legacy-state transition (falling back cleanly to
/// centralized pre-`list7` helpers on non-Agility hosts).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_buffer_and_state_transition(
    list: &ID3D12GraphicsCommandList,
    buf_res: &ID3D12Resource,
    before_sync: u32,
    after_sync: u32,
    before_access: u32,
    after_access: u32,
    tex_res: &ID3D12Resource,
    before_state: D3D12_RESOURCE_STATES,
    after_state: D3D12_RESOURCE_STATES,
) {
    if before_state == after_state {
        transition_buffer_enhanced(list, buf_res, before_sync, after_sync, before_access, after_access);
        return;
    }
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        // SAFETY: valid open command list.
        let list_type = unsafe { list7.GetType() };
        let b = [Buffer {
            sync: [queue_safe_sync(before_sync, list_type), queue_safe_sync(after_sync, list_type)],
            access: [before_access, after_access],
            resource: buf_res.as_raw(),
            offset: 0,
            size: u64::MAX,
        }];
        let t = [state_transition_texture(tex_res, before_state, after_state, list_type)];
        record(&list7, &[], &b, &t);
    } else {
        transition_buffer_enhanced(list, buf_res, before_sync, after_sync, before_access, after_access);
        let (bs, ba, bl) = state_to_barrier_sync_access_layout(before_state);
        let (as_, aa, al) = state_to_barrier_sync_access_layout(after_state);
        transition_enhanced(list, tex_res, bs, as_, ba, aa, bl, al);
    }
}

/// Emits a whole-texture Enhanced Barrier (`WHOLE`) on `list`, falling back to legacy
/// `ResourceBarrier` ONLY if `list` does not implement `ID3D12GraphicsCommandList7`.
/// Callers must only invoke this on resources compatible with Enhanced Barriers (created in
/// `COMMON` or managed solely by Enhanced Barriers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn transition_enhanced(
    list: &ID3D12GraphicsCommandList,
    res: &ID3D12Resource,
    before_sync: u32,
    after_sync: u32,
    before_access: u32,
    after_access: u32,
    before_layout: u32,
    after_layout: u32,
) {
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        // SAFETY: valid open command list.
        let list_type = unsafe { list7.GetType() };
        let barrier = [Texture {
            sync: [queue_safe_sync(before_sync, list_type), queue_safe_sync(after_sync, list_type)],
            access: [before_access, after_access],
            layout: [before_layout, after_layout],
            resource: res.as_raw(),
            sub: WHOLE,
            flags: 0,
        }];
        record(&list7, &[], &[], &barrier);
    } else {
        let before = enhanced_access_to_legacy_state(before_access, before_layout);
        let after = enhanced_access_to_legacy_state(after_access, after_layout);
        if before != after {
            // SAFETY: legacy non-Agility fallback on an open list with a live texture.
            unsafe { list.ResourceBarrier(&[crate::host::transition(res, before, after)]) };
        }
    }
}

/// Emits an Enhanced UAV barrier directly onto `list7` (global when `res` is `None`,
/// whole-buffer when `res` is `Some(buf)`).
#[inline]
pub(crate) fn uav_enhanced7(
    list7: &ID3D12GraphicsCommandList7,
    res: Option<&ID3D12Resource>,
    sync: u32,
) {
    // SAFETY: valid open command list.
    let safe = queue_safe_sync(sync, unsafe { list7.GetType() });
    if let Some(buf) = res {
        transition_buffer_enhanced7(
            list7,
            buf,
            safe,
            safe,
            ACCESS_UNORDERED_ACCESS,
            ACCESS_UNORDERED_ACCESS,
        );
    } else {
        let g = [Global {
            sync: [safe, safe],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        }];
        record(list7, &g, &[], &[]);
    }
}

/// Emits an Enhanced UAV barrier on `list` (global when `res` is `None`, whole-buffer when
/// `res` is `Some(buf)`), falling back to legacy `D3D12_RESOURCE_BARRIER_TYPE_UAV` ONLY if
/// `list` does not implement `ID3D12GraphicsCommandList7`.
pub(crate) fn uav_enhanced(
    list: &ID3D12GraphicsCommandList,
    res: Option<&ID3D12Resource>,
    sync: u32,
) {
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        uav_enhanced7(&list7, res, sync);
    } else {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    // SAFETY: borrowed pointer; `ManuallyDrop` ensures no release on drop.
                    pResource: unsafe {
                        match res {
                            Some(r) => std::mem::transmute_copy(r),
                            None => std::mem::ManuallyDrop::new(None),
                        }
                    },
                }),
            },
        };
        // SAFETY: legacy non-Agility fallback on an open list.
        unsafe { list.ResourceBarrier(&[barrier]) };
    }
}

/// Emits a queue-type-safe Enhanced global aliasing barrier on `list`, falling back to
/// legacy `D3D12_RESOURCE_BARRIER_TYPE_ALIASING` ONLY if `list` lacks `list7`.
pub(crate) fn aliasing_enhanced(list: &ID3D12GraphicsCommandList) {
    if let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() {
        let g = if unsafe { list7.GetType() } == D3D12_COMMAND_LIST_TYPE_COPY {
            Global {
                sync: [SYNC_COPY, SYNC_COPY],
                access: [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE],
            }
        } else {
            FULL
        };
        graph::bump_cross_list_epoch();
        record(&list7, &[g], &[], &[]);
    } else {
        let barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            ..Default::default()
        };
        // SAFETY: legacy non-Agility fallback on an open list.
        unsafe { list.ResourceBarrier(&[barrier]) };
    }
}

/// Whether honoring guest `BEGIN_ONLY` / `END_ONLY` split barriers via Enhanced
/// `SYNC_SPLIT` is active (gated by `LARP_RENDER_GRAPH_SPLIT`, default ON).
#[inline(always)]
pub(crate) fn guest_split_enabled() -> bool {
    graph::on() && graph::render_graph_split_on()
}

/// Computes a `pair_legal`-verified Enhanced `(sync, access)` pair for one side of a
/// legacy guest split barrier transition, rejecting `UNDEFINED` and `COMPUTE_QUEUE_*`.
fn guest_split_side(state: u32, layout: u32) -> Option<(u32, u32)> {
    if layout == LAYOUT_UNDEFINED || graph::is_compute_queue_layout(layout) {
        return None;
    }
    let (sync, access, _) = state_to_barrier_sync_access_layout(D3D12_RESOURCE_STATES(state as i32));
    if sync == SYNC_NONE || sync == SYNC_ALL || (sync & SYNC_SPLIT) != 0 || access == ACCESS_NO_ACCESS {
        return None;
    }
    pair_legal(sync, access, layout).then_some((sync, access))
}

#[derive(Clone, Copy)]
struct GuestSplitEntry {
    title_resource: usize,
    sub: u32,
    before_layout: u32,
    after_layout: u32,
    after_sync: u32,
    before_access: u32,
    after_access: u32,
    host_raw: *mut core::ffi::c_void,
    span: discard_zero::Span,
}

// SAFETY: `host_raw` references a D3D12 resource pinned alive on the owning `HostList`
// until list reset; `GuestSplitEntry` is only ever read to emit the matching End on that list.
unsafe impl Send for GuestSplitEntry {}

const GUEST_SPLIT_SHARDS: usize = 16;

struct GuestSplitShard {
    open: std::sync::atomic::AtomicUsize,
    map: std::sync::Mutex<Option<crate::host::FastMap<usize, Vec<GuestSplitEntry>>>>,
}

impl GuestSplitShard {
    const fn new() -> Self {
        Self {
            open: std::sync::atomic::AtomicUsize::new(0),
            map: std::sync::Mutex::new(None),
        }
    }
}

static GUEST_SPLITS: [GuestSplitShard; GUEST_SPLIT_SHARDS] =
    [const { GuestSplitShard::new() }; GUEST_SPLIT_SHARDS];

#[inline(always)]
fn guest_split_shard(list_key: usize) -> &'static GuestSplitShard {
    &GUEST_SPLITS[((list_key >> 4) ^ (list_key >> 12)) & (GUEST_SPLIT_SHARDS - 1)]
}

#[inline]
fn guest_split_push_entry_in(shard: &GuestSplitShard, list_key: usize, entry: GuestSplitEntry) -> bool {
    let mut guard = shard.map.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(crate::host::FastMap::default);
    let vec = map.entry(list_key).or_default();
    // Reject duplicate/overlapping open split on the same resource/subresource or alias span.
    if vec.iter().any(|e| {
        (e.title_resource == entry.title_resource
            && (e.sub == entry.sub || e.sub == u32::MAX || entry.sub == u32::MAX))
            || (entry.span.is_some() && e.span.is_some() && discard_zero::meet(e.span, entry.span))
    }) {
        return false;
    }
    vec.push(entry);
    // Update counter strictly under the shard lock so concurrent Begin/End can never underflow.
    shard.open.fetch_add(1, std::sync::atomic::Ordering::Release);
    true
}

#[inline]
fn guest_split_pop_entry_in(
    shard: &GuestSplitShard,
    list_key: usize,
    resource: usize,
    sub: u32,
    before_layout: u32,
    after_layout: u32,
) -> Option<GuestSplitEntry> {
    if shard.open.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut guard = shard.map.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.as_mut()?;
    let vec = map.get_mut(&list_key)?;
    let pos = vec.iter().position(|e| {
        e.title_resource == resource
            && e.sub == sub
            && e.before_layout == before_layout
            && e.after_layout == after_layout
    })?;
    let entry = vec.swap_remove(pos);
    if vec.is_empty() {
        map.remove(&list_key);
        if map.is_empty() && map.capacity() > 64 {
            *guard = None;
        }
    }
    shard.open.fetch_sub(1, std::sync::atomic::Ordering::Release);
    Some(entry)
}

#[inline]
fn guest_split_take_all_in(shard: &GuestSplitShard, list_key: usize) -> Option<Vec<GuestSplitEntry>> {
    if shard.open.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return None;
    }
    let mut guard = shard.map.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.as_mut()?;
    let entries = map.remove(&list_key)?;
    if map.is_empty() && map.capacity() > 64 {
        *guard = None;
    }
    if !entries.is_empty() {
        shard
            .open
            .fetch_sub(entries.len(), std::sync::atomic::Ordering::Release);
    }
    Some(entries)
}

/// Honors a guest legacy `BEGIN_ONLY` (`flags & 1`) / `END_ONLY` (`flags & 2`) transition
/// as an Enhanced Barriers `SYNC_SPLIT` pair on `list` (`V7-E2`).
///
/// Returns `true` when consumed as a split Begin/End; returns `false` when the caller
/// must fall back cleanly to an atomic barrier (or ignore an ineligible `BEGIN_ONLY`).
pub(crate) fn guest_split_barrier_on(
    list: &HostList,
    resource: usize,
    sub: u32,
    before: u32,
    after: u32,
    flags: u32,
) -> bool {
    const BEGIN_ONLY: u32 = 1;
    const END_ONLY: u32 = 2;
    let is_begin = (flags & BEGIN_ONLY) != 0;
    let is_end = (flags & END_ONLY) != 0;
    if is_begin == is_end || !guest_split_enabled() || list.alloc_kind() == crate::allocators::COMPUTE {
        return false;
    }
    let list_key = list.list7.as_raw() as usize;
    let shard = guest_split_shard(list_key);
    if is_end {
        let Some(e) = guest_split_pop_entry_in(
            shard,
            list_key,
            resource,
            sub,
            state_layout(before),
            state_layout(after),
        ) else {
            return false;
        };
        let end = Texture {
            sync: [SYNC_SPLIT, e.after_sync],
            access: [e.before_access, e.after_access],
            layout: [e.before_layout, e.after_layout],
            resource: e.host_raw,
            sub: [e.sub, 0, 0, 0, 0, 0],
            flags: 0,
        };
        loom::work(list);
        record_for_list(list, &[], &[], &[end]);
        return true;
    }

    // BEGIN_ONLY path: require a valid non-legacy-`rest`, non-compute-queue layout transition.
    let before_layout = state_layout(before);
    let after_layout = state_layout(after);
    if before_layout == after_layout {
        return false;
    }
    let (Some((b_sync, b_access)), Some((a_sync, a_access))) = (
        guest_split_side(before, before_layout),
        guest_split_side(after, after_layout),
    ) else {
        return false;
    };
    let Some((host_tex, _)) = crate::resource::host_side(resource as _) else {
        return false;
    };
    if host_tex.rest().is_some() {
        return false;
    }
    let span = discard_zero::fast_resource_backing_span(&host_tex);
    if host_tex.aliased() && span.is_none() {
        return false;
    }
    let host_raw = host_tex.texture.as_raw();
    if !guest_split_push_entry_in(
        shard,
        list_key,
        GuestSplitEntry {
            title_resource: resource,
            sub,
            before_layout,
            after_layout,
            after_sync: a_sync,
            before_access: b_access,
            after_access: a_access,
            host_raw,
            span,
        },
    ) {
        return false;
    }
    list.keep(&host_tex.texture);
    let begin = Texture {
        sync: [b_sync, SYNC_SPLIT],
        access: [b_access, a_access],
        layout: [before_layout, after_layout],
        resource: host_raw,
        sub: [sub, 0, 0, 0, 0, 0],
        flags: 0,
    };
    loom::work(list);
    record_for_list(list, &[], &[], &[begin]);
    graph::count(graph::C_RG_SPLITS_HOISTED, 1);
    graph::count(graph::C_RG_SYNC_SPLITS_EMITTED, 1);
    graph::count(graph::C_SPLITS_KEPT, 1);
    true
}

/// Drops any unmatched guest `SYNC_SPLIT` entries for a list being discarded/reset
/// without closing (no GPU commands are emitted onto the closed/recycled list).
#[inline]
pub(crate) fn discard_open_guest_splits(list: &HostList) {
    let list_key = list.list7.as_raw() as usize;
    let _ = guest_split_take_all_in(guest_split_shard(list_key), list_key);
}

/// Auto-closes any unmatched guest `SYNC_SPLIT` Begin entries on `list` before
/// `Close()`/`Reset()` so D3D12 never sees an orphaned split Begin across list end.
#[inline]
pub(crate) fn flush_open_guest_splits(list: &HostList) {
    let list_key = list.list7.as_raw() as usize;
    let Some(entries) = guest_split_take_all_in(guest_split_shard(list_key), list_key) else {
        return;
    };
    if entries.is_empty() {
        return;
    }
    let to_tex = |e: GuestSplitEntry| Texture {
        sync: [SYNC_SPLIT, e.after_sync],
        access: [e.before_access, e.after_access],
        layout: [e.before_layout, e.after_layout],
        resource: e.host_raw,
        sub: [e.sub, 0, 0, 0, 0, 0],
        flags: 0,
    };
    loom::work(list);
    if entries.len() <= 4 {
        let mut stack = [Texture {
            sync: [0, 0],
            access: [0, 0],
            layout: [0, 0],
            resource: core::ptr::null_mut(),
            sub: [0; 6],
            flags: 0,
        }; 4];
        let n = entries.len();
        for (slot, e) in stack[..n].iter_mut().zip(entries) {
            *slot = to_tex(e);
        }
        record_for_list(list, &[], &[], &stack[..n]);
    } else {
        let ends: Vec<Texture> = entries.into_iter().map(to_tex).collect();
        record_for_list(list, &[], &[], &ends);
    }
}

#[cfg(test)]
mod guest_split_shard_tests {
    use super::*;

    fn mk_entry(res: usize, sub: u32) -> GuestSplitEntry {
        GuestSplitEntry {
            title_resource: res,
            sub,
            before_layout: LAYOUT_RENDER_TARGET,
            after_layout: LAYOUT_SHADER_RESOURCE,
            after_sync: SYNC_PIXEL_SHADING,
            before_access: ACCESS_RENDER_TARGET,
            after_access: ACCESS_SHADER_RESOURCE,
            host_raw: core::ptr::null_mut(),
            span: None,
        }
    }

    #[test]
    fn guest_split_shard_atomic_counter_stays_balanced_and_isolated() {
        let shard = GuestSplitShard::new();
        assert_eq!(shard.open.load(std::sync::atomic::Ordering::Acquire), 0);
        assert!(guest_split_pop_entry_in(&shard, 1, 0x100, 0, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE).is_none());
        assert!(guest_split_take_all_in(&shard, 1).is_none());

        assert!(guest_split_push_entry_in(&shard, 1, mk_entry(0x100, 0)));
        assert_eq!(shard.open.load(std::sync::atomic::Ordering::Acquire), 1);
        // Duplicate open split on same resource/subresource is rejected without bumping counter.
        assert!(!guest_split_push_entry_in(&shard, 1, mk_entry(0x100, 0)));
        assert_eq!(shard.open.load(std::sync::atomic::Ordering::Acquire), 1);
        assert!(guest_split_push_entry_in(&shard, 1, mk_entry(0x200, 0)));
        assert!(guest_split_push_entry_in(&shard, 2, mk_entry(0x100, 0)));
        assert_eq!(shard.open.load(std::sync::atomic::Ordering::Acquire), 3);

        // Pop removes exactly one entry from list 1.
        assert!(guest_split_pop_entry_in(&shard, 1, 0x100, 0, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE).is_some());
        assert_eq!(shard.open.load(std::sync::atomic::Ordering::Acquire), 2);
        // Drain list 1 leaves list 2 untouched.
        let taken = guest_split_take_all_in(&shard, 1).expect("remaining list 1 entry");
        assert_eq!(taken.len(), 1);
        assert_eq!(shard.open.load(std::sync::atomic::Ordering::Acquire), 1);
        let taken2 = guest_split_take_all_in(&shard, 2).expect("list 2 entry");
        assert_eq!(taken2.len(), 1);
        assert_eq!(shard.open.load(std::sync::atomic::Ordering::Acquire), 0);
    }
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[], &[], barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// Records a compute-to-compute UAV execution+memory barrier (`SYNC_COMPUTE_SHADING` ->
/// `SYNC_COMPUTE_SHADING`, `ACCESS_UNORDERED_ACCESS` -> `ACCESS_UNORDERED_ACCESS`) into `list`.
pub(crate) fn compute_uav_sync(list: &crate::host::HostList) {
    // Also invoked right after `ClearUnorderedAccessViewFloat` (`ambient.rs`), so mark
    // non-compute RT producer scopes dirty (fail-closed for GH #10D).
    list.loom.mark_rt_producers_dirty();
    record_for_list(
        list,
        &[Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        }],
        &[],
        &[],
    );
}

/// `V4-D4` / GH `#10D`: Global barrier for the DXR 1.2 SER `DispatchRays` path
/// (used on the cold `!rt_synced_before` entry when `loom_dispatch_raytracing`
/// did not already flush a subsuming global barrier, and post-temporal SER sync).
///
/// `SYNC_BEFORE` covers compute, raytracing, RTAS build/copy, copy, and clear-UAV
/// producers (all valid on both Direct and Compute queues) paired with their
/// matching write accesses; `SYNC_AFTER` covers compute and raytracing reads/writes
/// including constant buffers and acceleration structures. `ACCESS_COMMON` (`0`) is
/// intentionally omitted: it is a bitwise-OR no-op, and bare `ACCESS_COMMON` before
/// cannot pair with explicit `AccessAfter` under D3D12 debug-layer validation (id=1331).
#[inline]
pub(crate) const fn raytracing_uav_barrier() -> Global {
    const SYNC_BEFORE: u32 = SYNC_COMPUTE_SHADING
        | SYNC_RAYTRACING
        | SYNC_BUILD_RTAS
        | SYNC_COPY_RTAS
        | SYNC_COPY
        | SYNC_CLEAR_UAV;
    const SYNC_AFTER: u32 = SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    const ACCESS_BEFORE: u32 = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST | ACCESS_RTAS_WRITE;
    const ACCESS_AFTER: u32 = ACCESS_UNORDERED_ACCESS
        | ACCESS_SHADER_RESOURCE
        | ACCESS_CONSTANT_BUFFER
        | ACCESS_RTAS_READ;
    Global {
        sync: [SYNC_BEFORE, SYNC_AFTER],
        access: [ACCESS_BEFORE, ACCESS_AFTER],
    }
}

/// Narrowed DXR 1.2 SER `DispatchRays` global barrier used ONLY when
/// `loom::ListState::rt_producers_clean` proves a full [`raytracing_uav_barrier`]
/// already drained all `COPY` / `BUILD_RTAS` / `COPY_RTAS` / `CLEAR_UAV` producers
/// on this list with zero intervening copies, RTAS builds/copies, clears, draws, or
/// foreign work (e.g. `post_temporal_sync_cold` immediately after `DispatchRays`, or
/// consecutive compute/RT dispatches).
#[inline]
pub(super) const fn raytracing_compute_uav_barrier() -> Global {
    const CS_RT: u32 = SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    Global {
        sync: [CS_RT, CS_RT],
        access: [
            ACCESS_UNORDERED_ACCESS,
            ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER,
        ],
    }
}

/// Selects [`raytracing_compute_uav_barrier`] when `producers_clean` is proven,
/// otherwise fails closed to the full GH `#10D` [`raytracing_uav_barrier`].
#[inline]
pub(super) const fn raytracing_barrier_for(producers_clean: bool) -> Global {
    if producers_clean {
        raytracing_compute_uav_barrier()
    } else {
        raytracing_uav_barrier()
    }
}

/// `V4-D4`: Records [`raytracing_uav_barrier`] (or [`raytracing_compute_uav_barrier`]
/// when `loom::ListState::rt_producers_clean` proves non-compute RT producers are already
/// drained) into `list`. Used strictly on the DXR 1.2 SER `DispatchRays` path so regular
/// compute dispatches remain on narrow [`compute_uav_sync`].
#[cold]
#[inline(never)]
pub(crate) fn raytracing_uav_sync(list: &crate::host::HostList) {
    // Ensure any open `SYNC_SPLIT` Begin halves or deferred-gfx/pending Loom barriers
    // are retired before `DispatchRays` (including indirect SER `ExecuteIndirect` paths
    // that enter `raytracing_uav_sync` directly without `loom_dispatch_raytracing`).
    if list.loom.has_pending_or_owed_or_rt() && loom_dispatch_raytracing(list) {
        return;
    }
    let producers_clean = list.loom.rt_producers_clean();
    let g = raytracing_barrier_for(producers_clean);
    if (barrier_flags() & BF_DEDUP_GLOBAL) != 0
        && !list.loom.has_pending_or_owed_or_rt()
        && list.last_global_barrier().is_some_and(|prev| graph::global_dominates(prev, g))
    {
        return;
    }
    list.set_stage_state(advance_stage_state_on_global(list.stage_state(), g));
    record_for_list(list, &[g], &[], &[]);
    list.set_last_global_barrier(g);
    if !producers_clean {
        list.loom.mark_rt_producers_clean();
    }
}

/// `V4-D4`: Records that DXR 1.2 SER `DispatchRays` ran on `list`, bumping
/// `all_stages_gen` (via `note_all_stages`) so per-resource exact tracking does
/// not elide or drop `SYNC_RAYTRACING`, setting `STAGE_RAYTRACING` in
/// `stage_state`, and clearing active Loom compute chains.
#[cold]
#[inline(never)]
pub(crate) fn note_raytracing_work(list: &HostList) {
    let prev = list.stage_state();
    list.note_all_stages();
    list.set_stage_state(stage_state_after_raytracing(prev));
    loom::note_raytracing(list);
}

/// The depth-plane subresource range `HostList::twin_out` writes for a
/// title texture barrier on `sub`: whole stays whole, a flat subresource index
/// stays itself (the plane pass only runs for the depth plane), and a ranged
/// barrier is scoped to plane 0 (`FirstPlane = 0, NumPlanes = 1`), matching
/// `host::depth_plane_sub`.
fn twin_depth_sub(sub: [u32; 6]) -> [u32; 6] {
    if sub == WHOLE || sub[1] == 0 {
        sub
    } else {
        [sub[0], sub[1], sub[2], sub[3], 0, 1]
    }
}

/// Whether `HostList::twin_out`'s depth-plane blit pass may omit its trailing
/// `DEPTH_STENCIL_WRITE -> COMMON` barrier on `textures[tex_idx]` and fold
/// that transition directly into the title's subsequent texture barrier. The
/// title barrier must enter from `COMMON` on exactly the depth-plane
/// subresource range the pass wrote, and be its only entry for the resource.
fn can_fuse_plane_pass(textures: &[Texture], tex_idx: usize, depth_sub: [u32; 6]) -> bool {
    let Some(target) = textures.get(tex_idx) else {
        return false;
    };
    if !matches!(target.layout[0], LAYOUT_COMMON | LAYOUT_DIRECT_COMMON) || target.sub != depth_sub {
        return false;
    }
    !textures
        .iter()
        .enumerate()
        .any(|(i, t)| i != tex_idx && t.resource == target.resource)
}

/// Whether entering the depth-write layout for subresource range `sub` of a
/// depth texture with `planes` planes may discard previous contents (the
/// fullscreen depth-write pass overwrites every depth texel): only a
/// single-plane depth texture, or a range strictly on plane 0 (depth, never
/// stencil). Never discard `WHOLE` of a depth+stencil texture.
#[allow(dead_code)]
pub(crate) fn depth_written_discard_enter(planes: u32, sub: [u32; 6]) -> bool {
    planes == 1 || (sub[5] == 1 && sub[4] == 0)
}

fn depth_written_textures_for(
    resource: *mut core::ffi::c_void,
    sub: [u32; 6],
    discard_enter: bool,
    rest_layout: u32,
) -> [Texture; 2] {
    let write = LAYOUT_DEPTH_STENCIL_WRITE;
    // D3D12 Enhanced Barriers layout & sync/access compatibility: COMMON /
    // DIRECT_QUEUE_COMMON on a depth texture permits SRV/copy accesses (not UAV
    // or depth-stencil), so its concrete sync mask must be `SYNC_ALL_SHADING | SYNC_COPY`
    // (never `SYNC_DEPTH_STENCIL`, which fails `id=1331` without `DEPTH_STENCIL_*`
    // access). On `LAYOUT_UNDEFINED` discard entry (`ACCESS_NO_ACCESS`), all
    // prior depth/shading/copy work may be awaited legally.
    let common_sync = SYNC_ALL_SHADING | SYNC_COPY;
    let discard_sync = SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY;
    let before_access = ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST;
    let enter = if discard_enter {
        Texture {
            sync: [discard_sync, SYNC_DEPTH_STENCIL],
            access: [ACCESS_NO_ACCESS, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [LAYOUT_UNDEFINED, write],
            resource,
            sub,
            flags: 0,
        }
    } else {
        Texture {
            sync: [common_sync, SYNC_DEPTH_STENCIL],
            access: [before_access, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [rest_layout, write],
            resource,
            sub,
            flags: 0,
        }
    };
    let back = Texture {
        sync: [SYNC_DEPTH_STENCIL, common_sync],
        access: [ACCESS_DEPTH_STENCIL_WRITE, before_access],
        layout: [write, rest_layout],
        resource,
        sub,
        flags: 0,
    };
    [enter, back]
}

#[cfg(test)]
fn depth_written_textures(
    resource: *mut core::ffi::c_void,
    sub: [u32; 6],
    discard_enter: bool,
) -> [Texture; 2] {
    depth_written_textures_for(resource, sub, discard_enter, LAYOUT_COMMON)
}

/// The barriers that take subresources `sub` of a depth texture from its
/// resting common layout (`LAYOUT_DIRECT_COMMON` on AMD without async compute,
/// else `LAYOUT_COMMON`) to `DEPTH_STENCIL_WRITE` and back: around the pass
/// that draws a depth plane's twin into the plane
/// (`crate::host::HostList::twin_out`), where an entry takes those subresources
/// out of `UNORDERED_ACCESS`.
#[allow(dead_code)]
pub(crate) fn depth_written_sub(
    texture: &crate::resource::HostTexture,
    sub: [u32; 6],
    discard_enter: bool,
) -> [Texture; 2] {
    use windows::core::Interface;
    let rest_layout = depth_unordered_rest(host_amd(), crate::queues::compute_queue());
    depth_written_textures_for(texture.texture.as_raw(), sub, discard_enter, rest_layout)
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// DirectX-Specs, Enhanced Barriers, "Single-Queue Simultaneous Access":
    /// buffers have no layout and concurrent reads need no ordering. But
    /// "Access Transitions" and "Sequential Barriers" permit a read pair
    /// to extend a previous write's visibility or execution dependency.
    /// An adjacent `FULL` (`ALL/COMMON -> ALL/COMMON`) already covers both
    /// (`W12C-10b`, `02-larpcity 8b7cb1b5c` `#211`, GPL-3.0-or-later).
    #[inline(always)]
    fn buffer_reads(self) -> bool {
        self.known()
            && !self.sync.contains(&SYNC_NONE)
            && !self.orders_indirect()
            && self.access.iter().all(|&a| is_buffer_readonly_access(a))
    }

    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    #[inline(always)]
    pub(crate) fn orders_indirect(&self) -> bool {
        ((self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT)) != 0)
            & ((self.access[1] == ACCESS_COMMON) | ((self.access[1] & ACCESS_INDIRECT_ARGUMENT) != 0))
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone; execution-only `[NO_ACCESS, NO_ACCESS]` is accepted when both sync
    /// scopes are non-`NONE` (verified clean against `d3d12SDKLayers.dll` without
    /// deactivating individual resources), while one-sided or mixed `NO_ACCESS` is
    /// rejected.
    #[inline]
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS && after == ACCESS_NO_ACCESS {
            return self.sync[0] != SYNC_NONE
                && self.sync[1] != SYNC_NONE
                && self.sync[0] != SYNC_SPLIT
                && self.sync[1] != SYNC_SPLIT;
        }
        if (before & ACCESS_NO_ACCESS) != 0 || (after & ACCESS_NO_ACCESS) != 0 {
            return false;
        }
        // W8A-11 (`27-cnf-kittygasm f365336`, D3D12 Debug Layer id=1331):
        // Reject non-common texture before-access paired with `ACCESS_COMMON` after-access
        // so `Read::host_access()` rewrites them to `[ACCESS_COMMON, ACCESS_COMMON]`.
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        if after == ACCESS_COMMON {
            return (before & ALL_TEXTURE_ACCESS) & !LAYOUTS[0] == 0;
        }
        // W15A-7 (`46-ravana 6b505a4c`): D3D12 rejects a global barrier whose
        // `AccessBefore` includes `DEPTH_STENCIL_WRITE` when paired with any
        // access outside `DEPTH_STENCIL_WRITE | DEPTH_STENCIL_READ`.
        if (before & ACCESS_DEPTH_STENCIL_WRITE) != 0
            && ((before | after) & !(ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ)) != 0
        {
            return false;
        }
        let textures = (before | after) & ALL_TEXTURE_ACCESS;
        if textures == 0 {
            return true;
        }
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    #[inline(always)]
    fn known(&self) -> bool {
        let a0 = self.access[0];
        let a1 = self.access[1];
        let ok_sync = ((self.sync[0] | self.sync[1]) & !SYNC_IMAGE) == 0;
        let ok0 = (a0 == ACCESS_NO_ACCESS) | ((a0 & !ACCESS_IMAGE) == 0);
        let ok1 = (a1 == ACCESS_NO_ACCESS) | ((a1 & !ACCESS_IMAGE) == 0);
        ok_sync & ok0 & ok1
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// Direct-mapped 64-slot `(arc_ptr, gen, copy_idx)` cache packed to 16 B/entry (1,024 B total).
struct CopyLut([(usize, u32, u16); 64]);

impl Default for CopyLut {
    fn default() -> Self {
        Self([(0, 0, 0); 64])
    }
}

impl CopyLut {
    #[inline(always)]
    fn slot(key: usize) -> usize {
        ((key >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15usize)) >> 58
    }

    #[cold]
    #[inline(never)]
    fn seed_keys(&mut self, copy_gen: &mut u32, keys: impl Iterator<Item = usize>) {
        *copy_gen = copy_gen.wrapping_add(1);
        if *copy_gen == 0 {
            self.0.fill((0, 0, 0));
            *copy_gen = 1;
        }
        let epoch = *copy_gen;
        for (idx, k) in keys.enumerate() {
            self.0[Self::slot(k)] = (k, epoch, idx as u16);
        }
    }

    /// Looks up `copy_key` in the direct-mapped LUT, falling back to a linear scan on
    /// epoch-matching hash collisions. Returns `Some(at)` if already present, else
    /// records `len` in the LUT (when `len <= u16::MAX`) and returns `None`.
    #[inline]
    fn intern_key(
        &mut self,
        copy_gen: u32,
        copy_key: usize,
        len: usize,
        keys: impl Iterator<Item = usize>,
    ) -> Option<usize> {
        let lut_slot = Self::slot(copy_key);
        let entry = self.0[lut_slot];
        if entry.1 == copy_gen && entry.0 == copy_key {
            return Some(entry.2 as usize);
        }
        if entry.1 == copy_gen
            && let Some(at) = keys.enumerate().find_map(|(i, k)| (k == copy_key).then_some(i))
        {
            if at <= u16::MAX as usize {
                self.0[lut_slot] = (copy_key, copy_gen, at as u16);
            }
            return Some(at);
        }
        if len <= u16::MAX as usize {
            self.0[lut_slot] = (copy_key, copy_gen, len as u16);
        }
        None
    }
}

/// Register-resident 1-entry cache for consecutive multi-subresource barriers on the
/// same title texture inside a single `read_into` call (borrows `Twin` directly from
/// `resource::host_side_ref` with zero `Arc::clone` / `Drop` overhead).
#[derive(Clone, Copy)]
struct LastTex<'a> {
    resource: usize,
    at: usize,
    tex_raw: *mut core::ffi::c_void,
    depth_unordered: bool,
    birth_cleared: bool,
    twin: Option<&'a std::sync::Arc<crate::resource::Twin>>,
}

impl Default for LastTex<'_> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            resource: 0,
            at: 0,
            tex_raw: std::ptr::null_mut(),
            depth_unordered: false,
            birth_cleared: false,
            twin: None,
        }
    }
}

/// What a title call states, read. Laid out hot-to-cold (`#[repr(C)]`) so `read_into`
/// entry/exit and pure-global/single-texture calls stay in the first few cache lines
/// instead of straddling the 1 KiB `copy_lut` or cold twin/aliased-zero vectors.
#[repr(C)]
#[derive(Default)]
pub(crate) struct Read {
    // ---- Hot scalars (cache line 0) ----
    /// Generation counter for `copy_lut` (O(1) reset per `read_into`).
    copy_gen: u32,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Buffer read pairs elided because an adjacent `FULL` global barrier already
    /// ordered every producer and made writes visible to every buffer read (`W12C-10b`).
    covered_reads: u32,
    #[cfg(feature = "diagnostics")]
    split_begins: u32,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// Texture entries whose texture has no host texture (the host refused it): not passed.
    refused: u32,
    /// Whether a kept entry orders execute-indirect after it ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Folded during [`Read::keep`]: whether `self.kept` contains [`FULL`].
    has_full: bool,
    /// Folded during [`Read::texture`]: whether any emitted texture barrier
    /// discards contents (`DISCARD` flag or `LAYOUT_UNDEFINED`).
    invalidates_twin: bool,
    /// Folded during [`Read::texture_with`]: whether any texture barrier at index `>= 64`
    /// belongs to a depth-twin texture or triggers aliased-discard zeroing.
    tex_twin_hi: bool,
    tex_aliased_zero_hi: bool,
    /// True iff any cold side-effect vector (`buffer_copies`, `twins`, `forget`,
    /// `aliased_*`, `twin_*`) was pushed during this call (collapses 7 empty checks into 1).
    has_cold: bool,
    /// Folded during [`Read::texture_with`]: whether any non-protected texture barrier is a
    /// same-layout, non-discard pure read-to-read no-op candidate for `deep::drop_readonly_noops`.
    has_tex_ro_noop: bool,
    /// Per-texture bitmasks (indices `0..64`) folded during [`Read::texture_with`] so a
    /// single depth-twin or aliased-zero texture does not suppress narrowing on unrelated
    /// textures in the same batch.
    tex_twin_mask: u64,
    tex_aliased_zero_mask: u64,
    // ---- Hot scratch vectors ----
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Resolvable buffer entries lowered to resource-scoped `D3D12_BUFFER_BARRIER`s and
    /// their parallel title buffer resource pointers (for Phase 15B pre-coalesce exact tracking).
    buffers: Vec<Buffer>,
    buf_title_keys: Vec<usize>,
    /// Dropped `SyncBefore = SYNC_NONE, AccessBefore = NO_ACCESS` buffer acquisitions
    /// `(title_resource, sync_after, access_after)` used to seed `ListBarrierTracker` (`V5-A2`).
    buf_acquires: Vec<(usize, u32, u32)>,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), parallel `no_elide` flags (depth-twin,
    /// aliased-clear, or discarding entries), resource-level backing spans for
    /// RenderGraph alias-safe `SYNC_SPLIT` hoisting (`V5-D3`), and the host textures they borrow.
    textures: Vec<Texture>,
    tex_no_elide: Vec<bool>,
    tex_res_spans: Vec<(usize, discard_zero::Span)>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    says: Vec<(usize, bool)>,
    /// Reusable scratch buffer for `shadow::existing_copies` (0 allocs per barrier call).
    copy_scratch: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    // ---- Cold side-effect & diagnostics storage ----
    /// Host `Shadow`s keeping scoped buffer `ID3D12Resource`s alive when `list` is `None`.
    buffer_copies: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Depth texture indices in `copies` whose kept twin state must be dropped
    /// (`LAYOUT_UNDEFINED` or `DISCARD` on a depth-twin barrier, `LARP_TWIN_KEEP`).
    forget: Vec<usize>,
    /// Aliased alias-pool render targets acquired from `LAYOUT_UNDEFINED` or
    /// with `DISCARD`: `(tex_barrier_idx, copy_idx, subresource_range)`.
    /// Hardware-cleared to `[0, 0, 0, 0]` right after the barrier so unwritten
    /// pixels never inherit stale `#8080FF` bytes from aliased siblings.
    aliased_clears: Vec<(usize, usize, [u32; 6])>,
    /// Parallel poison flags for `aliased_clears` (`LARP_DISCARD_POISON`, W10B-3).
    aliased_clear_poison: Vec<bool>,
    /// Per-call pending RT discard acquisitions deferred until `title_groups`
    /// runs `observe_discard_barriers_on` and `apply_side_effects_after` (`V6-E2`).
    aliased_discard_acqs: Vec<graph::PendingDiscard>,
    /// Aliased alias-pool non-RT UAV textures discarded out of `LAYOUT_UNDEFINED`
    /// for shaders to read or read/write (`Taken::Copied`, `02-larpcity #6271`):
    /// `(tex_barrier_idx, copy_idx)` zeroed by `CopyTextureRegion` from a cached
    /// zero buffer behind the batch (fixes white 8x8 car-glass blocks and colored
    /// water fringes).
    aliased_copies: Vec<(usize, usize)>,
    /// Parallel poison flags for `aliased_copies` (`LARP_DISCARD_POISON`, W10B-3).
    aliased_copy_poison: Vec<bool>,
    /// Depth twins placed in `crate::poolheap`'s sibling twin alias heap that
    /// are entering `UNORDERED_ACCESS` in this barrier call: emit a D3D12
    /// `ALIASING` barrier before `twin_in` / subsequent compute shaders.
    twin_aliases: Vec<std::sync::Arc<crate::resource::Twin>>,
    /// V2 Loop 2A: depth twins touching `UNORDERED_ACCESS` in this barrier call
    /// that receive resource-scoped `UAV` barriers instead of a global barrier.
    twin_uavs: Vec<std::sync::Arc<crate::resource::Twin>>,
    /// Scratch texture barriers emitted after aliased RT clears, reused across
    /// `title_groups` calls on this thread (avoids a heap allocation per call).
    post_clear_barriers: Vec<Texture>,
    /// Reusable scratch spans/runs for exact-overlap `aliased_clears` / `copy_zero_there`
    /// batching (`GH #7`, powered by `poolheap::span_of`).
    clear_spans: Vec<ClearSpan>,
    clear_runs: Vec<std::ops::Range<usize>>,
    /// Reusable scratch batches for aliased copy-zero pre/post barriers (`copied_batch_into`).
    copy_zero_there: Vec<Texture>,
    copy_zero_back: Vec<Texture>,
    /// Index into `copies` matching each entry in `copy_zero_there`.
    copy_zero_copies: Vec<usize>,
    /// Original index into `aliased_copies` matching each entry in `copy_zero_there`.
    copy_zero_picked: Vec<usize>,
    /// Per-entry in-place UAV zero-clear classification (`WL-S09`); `None` falls back to `CopyZero`.
    copy_zero_uav: Vec<Option<UavZeroClearKind>>,
    /// Reusable per-resource multiplicity table for O(N) `copied_batch_into` (`res -> (last_idx, state)`).
    copy_zero_seen: crate::host::FastMap<usize, (usize, u8)>,
    /// `(copy_idx, sub)` entries into `Read::copies` for placed `CREATE_NOT_ZEROED`
    /// RT/DS textures receiving a one-time birth `DiscardResource` after the barrier (`id=1422`).
    birth_discards: Vec<(usize, [u32; 6])>,
    /// Prior in-list tracked layouts for `aliased_clears` (`W9A+-2` S3 Blackwell L2 flush).
    prior_in_list: Vec<(usize, PriorInList)>,
    /// `(tex_idx, widened_sync_after)` entries whose tail `SyncAfter` was widened by `post_zero_after`.
    widened_sync: Vec<(usize, u32)>,
    /// Indices into `HostList::entries` pushed by `stated_batch` for the current call when `do_zeros`.
    stated_entry_indices: Vec<u32>,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
    /// Direct-mapped 64-slot `(arc_ptr, gen, copy_idx)` cache eliminating O(N^2)
    /// linear scans over `self.copies` inside `Read::texture` (1 KiB, kept at tail).
    copy_lut: CopyLut,
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
#[allow(dead_code)]
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read_into_with_full(None, count, groups, read, barrier_flags(), false);
}

#[cold]
#[inline(never)]
fn read_buffer_single_copy(
    list: Option<&HostList>,
    read: &mut Read,
    r: &BufferRecord,
    g: Global,
    buf_access: [u32; 2],
    ptr: u64,
    len: u64,
) -> bool {
    let Some(shadow) = crate::shadow::existing_single_copy(ptr, len) else {
        return false;
    };
    let raw = shadow.buffer.as_raw();
    if let Some(list) = list {
        list.hold_copy(&shadow);
    } else if !read
        .buffer_copies
        .iter()
        .any(|s| std::sync::Arc::ptr_eq(s, &shadow))
    {
        read.buffer_copies.push(shadow);
        read.has_cold = true;
    }
    read.orders_indirect |= g.orders_indirect();
    read.buffers.push(Buffer {
        sync: r.sync,
        access: buf_access,
        resource: raw,
        offset: 0,
        size: u64::MAX,
    });
    read.buf_title_keys.push(r.resource);
    true
}

/// Prefetches the cache lines of `crate::resource::Resource` read by buffer/texture
/// barrier lookups (`desc` in CL 0/1, `backing` in CL 1, `host: Hosted` in CL 2).
#[inline(always)]
fn prefetch_resource_t0(addr: usize, with_host: bool) {
    #[cfg(target_arch = "x86_64")]
    if addr >= 0x10000 {
        // SAFETY: x86 `prefetcht0` is a non-faulting hint even on unmapped addresses.
        unsafe {
            let p = addr as *const i8;
            core::arch::x86_64::_mm_prefetch(p, core::arch::x86_64::_MM_HINT_T0);
            core::arch::x86_64::_mm_prefetch(p.add(64), core::arch::x86_64::_MM_HINT_T0);
            if with_host {
                core::arch::x86_64::_mm_prefetch(p.add(128), core::arch::x86_64::_MM_HINT_T0);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (addr, with_host);
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn read_buffer_multi_nolist(
    read: &mut Read,
    r: &BufferRecord,
    g: Global,
    buf_access: [u32; 2],
    ptr: u64,
    len: u64,
    last_held_raw: &mut usize,
) -> bool {
    match crate::shadow::existing_copies_with(ptr, len, &mut read.copy_scratch, |shadow| {
        let raw = shadow.buffer.as_raw();
        let raw_addr = raw as usize;
        if raw_addr != *last_held_raw
            && !read.buffer_copies.iter().any(|s| std::sync::Arc::ptr_eq(s, shadow))
        {
            read.buffer_copies.push(std::sync::Arc::clone(shadow));
            read.has_cold = true;
            *last_held_raw = raw_addr;
        }
        read.buffers.push(Buffer {
            sync: r.sync,
            access: buf_access,
            resource: raw,
            offset: 0,
            size: u64::MAX,
        });
        read.buf_title_keys.push(r.resource);
    }) {
        crate::shadow::ExistingCopies::Scoped(_) => {
            read.orders_indirect |= g.orders_indirect();
            true
        }
        crate::shadow::ExistingCopies::NoneBacked => true,
        crate::shadow::ExistingCopies::Fallback => false,
    }
}

static BUF_FAST_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BUF_FAST_SAME_RES_SKIPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BUF_FAST_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cold]
#[inline(never)]
fn flush_buf_fast(calls: u64, same_res_skips: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let total_c = BUF_FAST_CALLS.fetch_add(calls, Relaxed) + calls;
    let total_s = BUF_FAST_SAME_RES_SKIPS.fetch_add(same_res_skips, Relaxed) + same_res_skips;
    if total_s != 0 && !BUF_FAST_LOGGED.load(Relaxed) && !BUF_FAST_LOGGED.swap(true, Relaxed) {
        tracing::info!(
            calls = total_c,
            same_res_skips = total_s,
            "barriers: read_buffer_group_fast / same_res_skip active"
        );
    }
}

/// TLS-batched Stage 0 counter confirming `read_buffer_group_fast` and its
/// dedup / single-copy same-resource skip paths fire in production without
/// per-call atomic RMW traffic or inline `tracing` formatting bloat.
#[inline(always)]
fn note_buf_fast(same_res_skips: u32) {
    use std::cell::Cell;
    thread_local! {
        static TLS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }
    TLS.with(|cell| {
        let (c, s) = cell.get();
        let c = c + 1;
        let s = s + u64::from(same_res_skips);
        if (c & 1023) == 0 {
            cell.set((0, 0));
            flush_buf_fast(c, s);
        } else {
            cell.set((c, s));
        }
    });
}

trait BufferCopyResolver {
    fn buffer_bytes(&mut self, res: usize) -> Option<(*mut u8, u64)>;
    fn existing_copies(
        &mut self,
        ptr: u64,
        len: u64,
        scratch: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
        on_raw: impl FnMut(usize),
    ) -> crate::shadow::ExistingCopies;
}

struct LiveBufferCopyResolver<'a> {
    list: &'a HostList,
    last_held_raw: [usize; 2],
}

impl BufferCopyResolver for LiveBufferCopyResolver<'_> {
    #[inline(always)]
    fn buffer_bytes(&mut self, res: usize) -> Option<(*mut u8, u64)> {
        crate::resource::buffer_bytes(res as crate::object::This)
    }

    #[inline(always)]
    fn existing_copies(
        &mut self,
        ptr: u64,
        len: u64,
        scratch: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
        mut on_raw: impl FnMut(usize),
    ) -> crate::shadow::ExistingCopies {
        let list = self.list;
        let last_held_raw = &mut self.last_held_raw;
        crate::shadow::existing_copies_with(ptr, len, scratch, |shadow| {
            let raw_addr = shadow.buffer.as_raw() as usize;
            if (raw_addr != last_held_raw[0]) & (raw_addr != last_held_raw[1]) {
                list.hold_copy(shadow);
                last_held_raw[1] = last_held_raw[0];
                last_held_raw[0] = raw_addr;
            }
            on_raw(raw_addr);
        })
    }
}

#[inline(always)]
const fn should_use_fast_buf_path(
    fast_buf_group: bool,
    has_list: bool,
    has_virtual_held: bool,
) -> bool {
    fast_buf_group & (has_list | has_virtual_held)
}

#[inline]
fn dedup_ptr_push<T>(
    items: &mut Vec<T>,
    set: &mut crate::host::FastSet<usize>,
    ptr: usize,
    ptr_of: impl Fn(&T) -> usize,
    make: impl FnOnce() -> T,
) -> bool {
    if items.len() <= 8 {
        if items.iter().any(|x| ptr_of(x) == ptr) {
            return false;
        }
        if items.len() == 8 {
            set.reserve(16);
            for existing in items.iter() {
                set.insert(ptr_of(existing));
            }
            set.insert(ptr);
        }
        items.push(make());
        true
    } else if set.insert(ptr) {
        items.push(make());
        true
    } else {
        false
    }
}

struct VirtualHeldCopies {
    copies: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    set: crate::host::FastSet<usize>,
    last_held_ptr: [usize; 2],
}

impl VirtualHeldCopies {
    #[inline]
    fn new() -> Self {
        Self {
            copies: Vec::new(),
            set: crate::host::FastSet::default(),
            last_held_ptr: [0; 2],
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.copies.clear();
        if !self.set.is_empty() {
            self.set.clear();
            if self.set.capacity() > 1024 {
                self.set.shrink_to(256);
            }
        }
        self.last_held_ptr = [0; 2];
    }

    #[inline]
    fn push(&mut self, shadow: std::sync::Arc<crate::shadow::Shadow>) {
        let ptr = std::sync::Arc::as_ptr(&shadow) as usize;
        dedup_ptr_push(
            &mut self.copies,
            &mut self.set,
            ptr,
            |s| std::sync::Arc::as_ptr(s) as usize,
            move || shadow,
        );
    }

    #[inline]
    fn push_ref(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        dedup_ptr_push(
            &mut self.copies,
            &mut self.set,
            ptr,
            |s| std::sync::Arc::as_ptr(s) as usize,
            || std::sync::Arc::clone(shadow),
        );
    }
}

struct VirtualBufferCopyResolver<'a> {
    held: &'a mut VirtualHeldCopies,
}

impl BufferCopyResolver for VirtualBufferCopyResolver<'_> {
    #[inline(always)]
    fn buffer_bytes(&mut self, res: usize) -> Option<(*mut u8, u64)> {
        crate::resource::buffer_bytes(res as crate::object::This)
    }

    #[inline(always)]
    fn existing_copies(
        &mut self,
        ptr: u64,
        len: u64,
        scratch: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
        mut on_raw: impl FnMut(usize),
    ) -> crate::shadow::ExistingCopies {
        let held = &mut *self.held;
        crate::shadow::existing_copies_with(ptr, len, scratch, |shadow| {
            let shadow_ptr = std::sync::Arc::as_ptr(shadow) as usize;
            if (shadow_ptr != held.last_held_ptr[0]) & (shadow_ptr != held.last_held_ptr[1]) {
                held.push_ref(shadow);
                held.last_held_ptr[1] = held.last_held_ptr[0];
                held.last_held_ptr[0] = shadow_ptr;
            }
            on_raw(shadow.buffer.as_raw() as usize);
        })
    }
}

/// Ordered GPU recording operations emitted by virtualizing a barrier-only
/// `DIRECT` list that includes aliased RT clears, birth discards, or UAV zero
/// copies (`PreludeWork::VirtSideEffects`). Runs directly on a pooled `SmallCmd`
/// inside `Host::record_prelude`, avoiding standalone `fresh_list()` + `Close()`.
pub(crate) enum PreludeCmd {
    Barriers(Vec<Batch>),
    ClearRt {
        tex: std::sync::Arc<crate::resource::HostTexture>,
        sub: [u32; 6],
        poison: bool,
    },
    DiscardRes {
        tex: std::sync::Arc<crate::resource::HostTexture>,
        sub: [u32; 6],
    },
    CopyZero {
        tex: std::sync::Arc<crate::resource::HostTexture>,
        sub: [u32; 6],
        poison: bool,
    },
    TwinUavs(Vec<std::sync::Arc<crate::resource::Twin>>),
    TwinAliases(Vec<std::sync::Arc<crate::resource::Twin>>),
    TwinCopy {
        depth: std::sync::Arc<crate::resource::HostTexture>,
        twin: std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
    },
}

/// Emits Enhanced `NO_ACCESS/UNDEFINED -> UAV/UAV` barriers flushing prior
/// aliased sibling writes in `poolheap`'s twin heap (caller keeps `twins` live
/// until the GPU fence completes).
pub(crate) fn record_twin_aliases(
    list7: &ID3D12GraphicsCommandList7,
    twins: &[std::sync::Arc<crate::resource::Twin>],
) {
    if twins.is_empty() {
        return;
    }
    // SAFETY: valid open command list.
    let list_type = unsafe { list7.GetType() };
    let rt_bit = if crate::rt::active() { SYNC_RAYTRACING } else { 0 };
    // Depth twins in `poolheap`'s `twin_heap` are strictly `ALLOW_UNORDERED_ACCESS`
    // colour UAV textures (never RT/DSV). D3D12 Enhanced Barriers (`id=1331`)
    // require `SyncBefore = SYNC_ALL` (or `NONE`/`SPLIT`) whenever
    // `AccessBefore == ACCESS_NO_ACCESS`, while `SyncAfter` narrows safely
    // to `ALL_SHADING | CLEAR_UAV [| RT]` paired with `ACCESS_UNORDERED_ACCESS`.
    let sync_after_u32 = queue_safe_sync(SYNC_ALL_SHADING | SYNC_CLEAR_UAV | rt_bit, list_type);
    let sync_after = D3D12_BARRIER_SYNC(sync_after_u32 as i32);
    let mut barriers = Vec::with_capacity(twins.len());
    for twin in twins {
        barriers.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_ALL,
            SyncAfter: sync_after,
            AccessBefore: D3D12_BARRIER_ACCESS_NO_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            LayoutBefore: D3D12_BARRIER_LAYOUT_UNDEFINED,
            LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            // SAFETY: borrowed pointer; caller keeps `Arc<Twin>` live until fence retirement.
            pResource: unsafe { std::mem::transmute_copy(&twin.colour.texture) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                NumMipLevels: 0,
                FirstArraySlice: 0,
                NumArraySlices: 0,
                FirstPlane: 0,
                NumPlanes: 0,
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barriers.as_ptr() },
    };
    note_cbv_write_barrier();
    // SAFETY: open command list and live placed resources kept by caller.
    unsafe { list7.Barrier(&[group]) };
}

/// Emits resource-scoped Enhanced `UAV -> UAV` barriers on depth twins' `colour`
/// (and optional `plane`) textures (caller keeps `twins` live until fence retirement).
pub(crate) fn record_twin_uavs(
    list7: &ID3D12GraphicsCommandList7,
    twins: &[std::sync::Arc<crate::resource::Twin>],
) {
    if twins.is_empty() {
        return;
    }
    // SAFETY: valid open command list.
    let list_type = unsafe { list7.GetType() };
    let sync_u32 = queue_safe_sync(SYNC_ALL_SHADING | SYNC_CLEAR_UAV, list_type);
    let sync = D3D12_BARRIER_SYNC(sync_u32 as i32);
    let mut barriers = Vec::with_capacity(twins.len() * 2);
    let push_tex = |out: &mut Vec<D3D12_TEXTURE_BARRIER>, res: &ID3D12Resource| {
        out.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: sync,
            SyncAfter: sync,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            LayoutBefore: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            LayoutAfter: D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
            // SAFETY: borrowed pointer; caller keeps `Arc<Twin>` live until fence retirement.
            pResource: unsafe { std::mem::transmute_copy(res) },
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                NumMipLevels: 0,
                FirstArraySlice: 0,
                NumArraySlices: 0,
                FirstPlane: 0,
                NumPlanes: 0,
            },
            Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
        });
    };
    for twin in twins {
        push_tex(&mut barriers, &twin.colour.texture);
        if let Some(plane) = twin.plane() {
            push_tex(&mut barriers, &plane.texture);
        }
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barriers.as_ptr() },
    };
    note_cbv_write_barrier();
    // SAFETY: open command list and live resources in `UNORDERED_ACCESS` kept by caller.
    unsafe { list7.Barrier(&[group]) };
}

/// Replays virtualized barrier-list side effects onto an already-open `DIRECT`
/// `SmallCmd` command list (100% thread-safe: only touches pre-baked RTV CPU
/// handles, `copy_zero_info`, permanent zero/poison resources, and live `Arc<Twin>`
/// handles retained on `ResolvedPendingBarriers::held_twins`).
pub(crate) fn record_prelude_cmds(
    list: &ID3D12GraphicsCommandList,
    list7: &ID3D12GraphicsCommandList7,
    cmds: &[PreludeCmd],
) {
    let mut uav_heap_bound = false;
    for cmd in cmds {
        match cmd {
            PreludeCmd::Barriers(batches) => graph::record_batches(list7, batches),
            PreludeCmd::ClearRt { tex, sub, poison } => {
                let _ = clear_aliased_rt_prebaked(list, tex, *sub, *poison);
            }
            PreludeCmd::DiscardRes { tex, sub } => {
                discard_resource_sub(list, tex, *sub);
            }
            PreludeCmd::CopyZero { tex, sub, poison } => {
                // `WL-S09`: eligible UAV alias-pool entries were bracketed in UAV layout
                // by `copied_batch_with_uav_into`; ineligible entries keep `COPY_DEST` + `CopyZero`.
                // Reuse `PreludeCmd::CopyZero` so `host.rs` `PreludeCmd` matches remain intact.
                if let Some(kind) = uav_zero_clear_kind_for(tex, *sub, *poison)
                    && clear_uav_zero_on(list, tex, *sub, kind, !uav_heap_bound)
                {
                    uav_heap_bound = true;
                } else if let Some(zeros) = zero_texels() {
                    let src = if *poison { poison_texels().unwrap_or(zeros) } else { zeros };
                    copy_zeros_on(list7, tex, *sub, src);
                }
            }
            PreludeCmd::TwinUavs(twins) => record_twin_uavs(list7, twins),
            PreludeCmd::TwinAliases(twins) => record_twin_aliases(list7, twins),
            PreludeCmd::TwinCopy { depth, twin, sub, colour } => {
                uav_heap_bound = false;
                use windows::Win32::Graphics::Direct3D12::{
                    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATES,
                };
                let colour = *colour;
                if let Some(rest) = twin.colour.rest() {
                    let wanted = crate::host::legal_for(
                        twin.colour.flags(),
                        if colour {
                            D3D12_RESOURCE_STATE_COPY_DEST.0 as u32
                        } else {
                            D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32
                        },
                    );
                    let copy_state = if wanted & !rest == 0 { rest } else { wanted };
                    if copy_state != rest {
                        record_state_transitions7(
                            list7,
                            &[(
                                &twin.colour.texture,
                                D3D12_RESOURCE_STATES(rest as i32),
                                D3D12_RESOURCE_STATES(copy_state as i32),
                            )],
                        );
                    }
                    crate::host::record_twin_copy_on(list, list7, depth, twin, *sub, colour);
                    if copy_state != rest {
                        record_state_transitions7(
                            list7,
                            &[(
                                &twin.colour.texture,
                                D3D12_RESOURCE_STATES(copy_state as i32),
                                D3D12_RESOURCE_STATES(rest as i32),
                            )],
                        );
                    }
                } else {
                    crate::host::record_twin_copy_on(list, list7, depth, twin, *sub, colour);
                }
            }
        }
    }
}

static VIRT_BARRIER_STATS: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];
/// Nanosecond breakdown of `try_ok` virtual-resolution time when `LARP_HITCH_MS > 0`:
/// `[0]=rbuf, [1]=rtex, [2]=glob, [3]=rec, [4]=trk, [5]=bat, [6]=ops, [7]=read_other`.
static VIRT_SUB_NS: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];
/// Breakdown of remaining `try_fail` and direct `materialize_barriers` causes:
/// `[0]=twins, [1]=twin_aliases, [2]=twin_uavs, [3]=forget,
///  [4]=clear_non_prebaked, [5]=mat_non_gfx, [6]=mat_readback_hold, [7]=mat_dup_or_sync`.
static VIRT_FAIL_REASONS: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

#[inline(always)]
pub(crate) fn note_mat_reason(idx: usize) {
    if crate::hitch::enabled() && idx < 8 {
        VIRT_FAIL_REASONS[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cold]
#[inline(never)]
fn maybe_flush_virt_barrier_stats() {
    use std::sync::atomic::Ordering::Relaxed;
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64);
    let prev_ms = VIRT_BARRIER_STATS[9].load(Relaxed);
    if now_ms.saturating_sub(prev_ms) < 5_000
        || VIRT_BARRIER_STATS[9]
            .compare_exchange(prev_ms, now_ms, Relaxed, Relaxed)
            .is_err()
    {
        return;
    }
    let try_ok = VIRT_BARRIER_STATS[0].swap(0, Relaxed);
    let try_ok_us = VIRT_BARRIER_STATS[1].swap(0, Relaxed);
    let try_fail = VIRT_BARRIER_STATS[2].swap(0, Relaxed);
    let try_fail_us = VIRT_BARRIER_STATS[3].swap(0, Relaxed);
    let mat_calls = VIRT_BARRIER_STATS[4].swap(0, Relaxed);
    let mat_us = VIRT_BARRIER_STATS[5].swap(0, Relaxed);
    let buf_fast = VIRT_BARRIER_STATS[6].swap(0, Relaxed);
    let buf_slow = VIRT_BARRIER_STATS[7].swap(0, Relaxed);
    let buf_skips = VIRT_BARRIER_STATS[8].swap(0, Relaxed);
    let r_twins = VIRT_FAIL_REASONS[0].swap(0, Relaxed);
    let r_twin_al = VIRT_FAIL_REASONS[1].swap(0, Relaxed);
    let r_twin_uav = VIRT_FAIL_REASONS[2].swap(0, Relaxed);
    let r_forget = VIRT_FAIL_REASONS[3].swap(0, Relaxed);
    let r_clr_np = VIRT_FAIL_REASONS[4].swap(0, Relaxed);
    let r_non_gfx = VIRT_FAIL_REASONS[5].swap(0, Relaxed);
    let r_rb_hold = VIRT_FAIL_REASONS[6].swap(0, Relaxed);
    let r_dup = VIRT_FAIL_REASONS[7].swap(0, Relaxed);
    let v_rbuf_ns = VIRT_SUB_NS[0].swap(0, Relaxed);
    let v_rtex_ns = VIRT_SUB_NS[1].swap(0, Relaxed);
    let v_glob_ns = VIRT_SUB_NS[2].swap(0, Relaxed);
    let v_rec_ns = VIRT_SUB_NS[3].swap(0, Relaxed);
    let v_trk_ns = VIRT_SUB_NS[4].swap(0, Relaxed);
    let v_bat_ns = VIRT_SUB_NS[5].swap(0, Relaxed);
    let v_ops = VIRT_SUB_NS[6].swap(0, Relaxed);
    let v_ro_ns = VIRT_SUB_NS[7].swap(0, Relaxed);
    if (try_ok | try_fail | mat_calls | buf_fast | buf_slow) == 0 {
        return;
    }
    tracing::info!(
        target: "larp_gpu::hitch",
        try_ok,
        try_ok_ms = format_args!("{:.1}", try_ok_us as f64 / 1000.0),
        v_ops,
        v_rbuf_ms = format_args!("{:.1}", v_rbuf_ns as f64 / 1_000_000.0),
        v_rtex_ms = format_args!("{:.1}", v_rtex_ns as f64 / 1_000_000.0),
        v_ro_ms = format_args!("{:.1}", v_ro_ns as f64 / 1_000_000.0),
        v_glob_ms = format_args!("{:.1}", v_glob_ns as f64 / 1_000_000.0),
        v_rec_ms = format_args!("{:.1}", v_rec_ns as f64 / 1_000_000.0),
        v_trk_ms = format_args!("{:.1}", v_trk_ns as f64 / 1_000_000.0),
        v_bat_ms = format_args!("{:.1}", v_bat_ns as f64 / 1_000_000.0),
        try_fail,
        try_fail_ms = format_args!("{:.1}", try_fail_us as f64 / 1000.0),
        mat_calls,
        mat_ms = format_args!("{:.1}", mat_us as f64 / 1000.0),
        virt_buf_fast = buf_fast,
        virt_buf_slow = buf_slow,
        virt_buf_skips = buf_skips,
        r_twins,
        r_twin_al,
        r_twin_uav,
        r_forget,
        r_clr_np,
        r_non_gfx,
        r_rb_hold,
        r_dup,
        "virt_barrier_stats"
    );
}

#[inline(always)]
pub(crate) fn note_virt_try_ok(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    VIRT_BARRIER_STATS[0].fetch_add(1, Relaxed);
    VIRT_BARRIER_STATS[1].fetch_add(us, Relaxed);
    if (VIRT_BARRIER_STATS[0].load(Relaxed) & 63) == 0 {
        maybe_flush_virt_barrier_stats();
    }
}

#[inline(always)]
pub(crate) fn note_virt_try_fail(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    VIRT_BARRIER_STATS[2].fetch_add(1, Relaxed);
    VIRT_BARRIER_STATS[3].fetch_add(us, Relaxed);
    maybe_flush_virt_barrier_stats();
}

#[inline(always)]
pub(crate) fn note_materialize(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    VIRT_BARRIER_STATS[4].fetch_add(1, Relaxed);
    VIRT_BARRIER_STATS[5].fetch_add(us, Relaxed);
    maybe_flush_virt_barrier_stats();
}

#[inline(always)]
fn read_single_buffer_fast(list: &HostList, record: &BufferRecord, read: &mut Read, covered: bool) {
    let mut resolver = LiveBufferCopyResolver {
        list,
        last_held_raw: [0; 2],
    };
    read_single_buffer_fast_with(record, read, covered, &mut resolver);
    note_buf_fast(0);
}

/// Fast path for a single `BufferRecord` skipping `Vec::reserve`, loop setup,
/// prefetch bounds checks, and the 1-entry dedup/scoped cache while preserving
/// exact `SYNC_NONE`, `RAR`, `res == 0`, indirect, and sentinel semantics.
#[inline]
fn read_single_buffer_fast_with<R: BufferCopyResolver>(
    r: &BufferRecord,
    read: &mut Read,
    covered: bool,
    resolver: &mut R,
) {
    let res = r.resource;
    let sync0 = r.sync[0];
    let sync1 = r.sync[1];
    let acc0 = r.access[0];
    let acc1 = r.access[1];
    let g = Global { sync: [sync0, sync1], access: [acc0, acc1] };
    let known = g.known();
    if (sync0 == SYNC_NONE) | (sync1 == SYNC_NONE) {
        #[cfg(feature = "diagnostics")]
        if sync1 == SYNC_SPLIT {
            read.split_begins += 1;
        }
        if known {
            if (res != 0) & (sync0 == SYNC_NONE) & (sync1 != SYNC_NONE) & (acc0 == ACCESS_NO_ACCESS) {
                read.buf_acquires.push((res, sync1, acc1));
            }
            read.dropped[usize::from(sync0 != SYNC_NONE)] += 1;
        } else {
            read.record_unknown_value();
        }
        return;
    }
    if is_buffer_readonly_access(acc0)
        & is_buffer_readonly_access(acc1)
        & known
        & !g.orders_indirect()
    {
        read.covered_reads += u32::from(covered);
        #[cfg(feature = "diagnostics")]
        if !covered {
            stats::add(stats::BUFFER_RAR_ELIDED, 1);
        }
        return;
    }
    if (res == 0) | !buffer_barrier_eligible([sync0, sync1], [acc0, acc1]) {
        read.take_buffer(g, covered);
        return;
    }
    let Some((ptr, len)) = resolver.buffer_bytes(res) else {
        read.take_buffer(g, covered);
        return;
    };
    let buffers = &mut read.buffers;
    let buf_title_keys = &mut read.buf_title_keys;
    match resolver.existing_copies(ptr as u64, len, &mut read.copy_scratch, |raw_addr| {
        buffers.push(Buffer {
            sync: [sync0, sync1],
            access: [acc0, acc1],
            resource: raw_addr as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        });
        buf_title_keys.push(res);
    }) {
        crate::shadow::ExistingCopies::Scoped(_) => {
            read.orders_indirect |= g.orders_indirect();
        }
        crate::shadow::ExistingCopies::NoneBacked => {}
        crate::shadow::ExistingCopies::Fallback => {
            read.take_buffer(g, covered);
        }
    }
}

#[inline(always)]
fn read_buffer_group_fast(list: &HostList, records: &[BufferRecord], read: &mut Read, covered: bool) {
    let mut resolver = LiveBufferCopyResolver {
        list,
        last_held_raw: [0; 2],
    };
    let same_res_skips = read_buffer_group_fast_with(records, read, covered, &mut resolver);
    note_buf_fast(same_res_skips);
}

#[inline]
fn read_buffer_group_fast_with<R: BufferCopyResolver>(
    records: &[BufferRecord],
    read: &mut Read,
    covered: bool,
    resolver: &mut R,
) -> u32 {
    const _: () = assert!(
        (SYNC_SPLIT & SYNC_IMAGE) == 0
            && (BUFFER_ACCESS_MASK & !ACCESS_IMAGE) == ACCESS_STREAM_OUTPUT
            && (ACCESS_STREAM_OUTPUT & BUFFER_WRITE_ACCESS) != 0
            && (ACCESS_STREAM_OUTPUT & PURE_READ_ACCESSES) == 0
            && (PURE_READ_ACCESSES & !ACCESS_IMAGE) == 0
            && (PURE_READ_ACCESSES & ACCESS_NO_ACCESS) == 0
            && ACCESS_NO_ACCESS != 0
            && (ACCESS_NO_ACCESS & BUFFER_ACCESS_MASK) == 0
    );
    // Sentinel encodings for `last_scoped_raw` (valid COM pointers are non-null, aligned, < MAX).
    const SCOPED_UNCACHED: usize = 0;
    const SCOPED_NO_BYTES: usize = 1;
    const SCOPED_NONE_BACKED: usize = usize::MAX;

    if records.len() == 1 {
        read_single_buffer_fast_with(&records[0], read, covered, resolver);
        return 0;
    }

    read.buffers.reserve(records.len());
    read.buf_title_keys.reserve(records.len());
    let mut last_res_key: usize = 0;
    let mut last_sync_key: u64 = 0;
    let mut last_access_key: u64 = 0;
    let mut last_res: usize = 0;
    let mut last_bytes: (*mut u8, u64) = (std::ptr::null_mut(), 0);
    // 1-entry cache on consecutive records sharing `r.resource` with distinct `(sync, access)`.
    let mut last_scoped_raw: usize = SCOPED_UNCACHED;
    let mut same_res_skips: u32 = 0;
    for (idx, r) in records.iter().enumerate() {
        if let Some(next) = records.get(idx + 2) {
            prefetch_resource_t0(next.resource, false);
        }
        let res = r.resource;
        let sync0 = r.sync[0];
        let sync1 = r.sync[1];
        let acc0 = r.access[0];
        let acc1 = r.access[1];
        let sync_key = u64::from(sync0) | (u64::from(sync1) << 32);
        let access_key = u64::from(acc0) | (u64::from(acc1) << 32);
        let diff = ((res ^ last_res_key) as u64) | (sync_key ^ last_sync_key) | (access_key ^ last_access_key);
        if (res != 0) & (diff == 0) {
            same_res_skips += 1;
            continue;
        }
        last_res_key = res;
        last_sync_key = sync_key;
        last_access_key = access_key;
        let g = Global { sync: [sync0, sync1], access: [acc0, acc1] };
        let known = g.known();
        // Handle acquire/release (`SYNC_NONE`) directly without re-testing `covered` or `known`.
        if (sync0 == SYNC_NONE) | (sync1 == SYNC_NONE) {
            #[cfg(feature = "diagnostics")]
            if sync1 == SYNC_SPLIT {
                read.split_begins += 1;
            }
            if known {
                if (res != 0) & (sync0 == SYNC_NONE) & (sync1 != SYNC_NONE) & (acc0 == ACCESS_NO_ACCESS) {
                    read.buf_acquires.push((res, sync1, acc1));
                }
                read.dropped[usize::from(sync0 != SYNC_NONE)] += 1;
            } else {
                read.record_unknown_value();
            }
            continue;
        }
        // Pure RAR elision: `sync0 != NONE && sync1 != NONE` is guaranteed, and
        // `is_buffer_readonly_access` implies valid non-`NO_ACCESS` `ACCESS_IMAGE` bits.
        let is_rar = is_buffer_readonly_access(acc0)
            & is_buffer_readonly_access(acc1)
            & known
            & !g.orders_indirect();
        if is_rar {
            read.covered_reads += u32::from(covered);
            #[cfg(feature = "diagnostics")]
            if !covered {
                stats::add(stats::BUFFER_RAR_ELIDED, 1);
            }
            continue;
        }
        // Hoist `res == 0` and ineligible `(sync, access)` directly to `take_buffer`.
        if (res == 0) | !buffer_barrier_eligible([sync0, sync1], [acc0, acc1]) {
            read.take_buffer(g, covered);
            continue;
        }
        // Branchless sentinel mask: yields `SCOPED_UNCACHED` (0) whenever `res != last_res`.
        let same_res = res == last_res;
        let cached = last_scoped_raw & 0usize.wrapping_sub(usize::from(same_res));
        if cached.wrapping_sub(2) < usize::MAX - 2 {
            same_res_skips += 1;
            read.orders_indirect |= g.orders_indirect();
            read.buffers.push(Buffer {
                sync: [sync0, sync1],
                access: [acc0, acc1],
                resource: cached as *mut core::ffi::c_void,
                offset: 0,
                size: u64::MAX,
            });
            read.buf_title_keys.push(res);
            continue;
        }
        if cached != SCOPED_UNCACHED {
            same_res_skips += 1;
            if cached == SCOPED_NO_BYTES {
                read.take_buffer(g, covered);
            }
            continue;
        }
        let (ptr, len) = if same_res {
            // `SCOPED_NO_BYTES` exited above, so `last_bytes` is already populated.
            same_res_skips += 1;
            last_bytes
        } else {
            last_res = res;
            let Some(bytes) = resolver.buffer_bytes(res) else {
                last_scoped_raw = SCOPED_NO_BYTES;
                read.take_buffer(g, covered);
                continue;
            };
            last_bytes = bytes;
            bytes
        };
        let mut single_raw = 0usize;
        let mut count_seen = 0u32;
        let buffers = &mut read.buffers;
        let buf_title_keys = &mut read.buf_title_keys;
        let outcome = resolver.existing_copies(ptr as u64, len, &mut read.copy_scratch, |raw_addr| {
            debug_assert!(raw_addr > SCOPED_NO_BYTES && raw_addr != SCOPED_NONE_BACKED);
            single_raw = raw_addr;
            count_seen += 1;
            buffers.push(Buffer {
                sync: [sync0, sync1],
                access: [acc0, acc1],
                resource: raw_addr as *mut core::ffi::c_void,
                offset: 0,
                size: u64::MAX,
            });
            buf_title_keys.push(res);
        });
        match outcome {
            crate::shadow::ExistingCopies::Scoped(_) => {
                // Branchless select: cache `single_raw` only when `count_seen == 1`.
                last_scoped_raw = single_raw & 0usize.wrapping_sub(usize::from(count_seen == 1));
                read.orders_indirect |= g.orders_indirect();
                continue;
            }
            crate::shadow::ExistingCopies::NoneBacked => {
                last_scoped_raw = SCOPED_NONE_BACKED;
                continue;
            }
            crate::shadow::ExistingCopies::Fallback => {
                last_scoped_raw = SCOPED_NO_BYTES;
            }
        }
        // `read.take_buffer` handles `ACCESS_STREAM_OUTPUT` (outside `ACCESS_IMAGE`) identically to `read_buffer_group_slow`.
        read.take_buffer(g, covered);
    }
    same_res_skips
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn read_buffer_group_slow(
    list: Option<&HostList>,
    records: &[BufferRecord],
    read: &mut Read,
    scoped_buf: bool,
    scoped_multi: bool,
    war_no_access: bool,
    covered: bool,
) {
    if scoped_buf {
        read.buffers.reserve(records.len());
        read.buf_title_keys.reserve(records.len());
    }
    let mut last_key: (usize, [u32; 2], [u32; 2]) = (0, [0; 2], [0; 2]);
    let mut last_res: usize = 0;
    let mut last_bytes: Option<(*mut u8, u64)> = None;
    let mut last_held_raw: usize = 0;
    let mut last_scoped_raw: usize = 0;
    for (idx, r) in records.iter().enumerate() {
        if let Some(next) = records.get(idx + 2) {
            prefetch_resource_t0(next.resource, false);
        }
        let g = Global { sync: r.sync, access: r.access };
        if r.resource != 0 && (r.resource, r.sync, r.access) == last_key {
            continue;
        }
        last_key = (r.resource, r.sync, r.access);
        if covered && g.buffer_reads() {
            read.covered_reads += 1;
            continue;
        }
        let (global_g, buf_access) = match classify_buffer_barrier(g, war_no_access) {
            BufferBarrierKind::ElideRar => {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::BUFFER_RAR_ELIDED, 1);
                continue;
            }
            BufferBarrierKind::NarrowWar => {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::BUFFER_WAR_NARROWED, 1);
                (
                    Global { sync: r.sync, access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS] },
                    [ACCESS_NO_ACCESS, r.access[1]],
                )
            }
            BufferBarrierKind::Keep => (g, r.access),
        };
        let bytes = if scoped_buf
            && ((r.resource != 0)
                & (r.sync[0] != SYNC_NONE)
                & (r.sync[1] != SYNC_NONE)
                & buffer_barrier_eligible(r.sync, r.access))
        {
            if r.resource != last_res {
                last_res = r.resource;
                last_scoped_raw = 0;
                last_bytes = crate::resource::buffer_bytes(r.resource as crate::object::This);
            } else if list.is_some() && last_scoped_raw != 0 {
                if last_scoped_raw != usize::MAX {
                    read.orders_indirect |= g.orders_indirect();
                    read.buffers.push(Buffer {
                        sync: r.sync,
                        access: buf_access,
                        resource: last_scoped_raw as *mut core::ffi::c_void,
                        offset: 0,
                        size: u64::MAX,
                    });
                    read.buf_title_keys.push(r.resource);
                }
                continue;
            }
            last_bytes
        } else {
            None
        };
        if let Some((ptr, len)) = bytes {
            if scoped_multi {
                if let Some(list) = list {
                    let mut single_raw = 0usize;
                    let mut count_seen = 0u32;
                    match crate::shadow::existing_copies_with(ptr as u64, len, &mut read.copy_scratch, |shadow| {
                        let raw = shadow.buffer.as_raw();
                        let raw_addr = raw as usize;
                        if raw_addr != last_held_raw {
                            list.hold_copy(shadow);
                            last_held_raw = raw_addr;
                        }
                        single_raw = raw_addr;
                        count_seen += 1;
                        read.buffers.push(Buffer {
                            sync: r.sync,
                            access: buf_access,
                            resource: raw,
                            offset: 0,
                            size: u64::MAX,
                        });
                        read.buf_title_keys.push(r.resource);
                    }) {
                        crate::shadow::ExistingCopies::Scoped(_) => {
                            last_scoped_raw = if count_seen == 1 { single_raw } else { 0 };
                            read.orders_indirect |= g.orders_indirect();
                            continue;
                        }
                        crate::shadow::ExistingCopies::NoneBacked => {
                            last_scoped_raw = usize::MAX;
                            continue;
                        }
                        crate::shadow::ExistingCopies::Fallback => {}
                    }
                } else if read_buffer_multi_nolist(read, r, g, buf_access, ptr as u64, len, &mut last_held_raw) {
                    continue;
                }
            } else if read_buffer_single_copy(list, read, r, g, buf_access, ptr as u64, len) {
                continue;
            }
        }
        if (r.resource != 0)
            & (r.sync[0] == SYNC_NONE)
            & (r.sync[1] != SYNC_NONE)
            & (r.sync[1] != SYNC_SPLIT)
            & (r.access[0] == ACCESS_NO_ACCESS)
            & g.known()
        {
            read.buf_acquires.push((r.resource, r.sync[1], r.access[1]));
        }
        read.take_buffer(global_g, covered);
    }
}

#[cfg(test)]
fn read_into(list: Option<&HostList>, count: u32, groups: *const u8, read: &mut Read, bflags: u16) {
    read_into_with_full(list, count, groups, read, bflags, false);
}

#[inline(never)]
fn read_into_with_full(
    list: Option<&HostList>,
    count: u32,
    groups: *const u8,
    read: &mut Read,
    bflags: u16,
    after_full: bool,
) {
    read_into_with_full_impl(list, None, None, count, groups, read, bflags, after_full);
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn read_into_with_full_impl(
    list: Option<&HostList>,
    mut virtual_held: Option<&mut VirtualHeldCopies>,
    mut sub_ns: Option<&mut [u64; 8]>,
    count: u32,
    groups: *const u8,
    read: &mut Read,
    bflags: u16,
    after_full: bool,
) {
    let t_read_all = sub_ns.as_ref().map(|_| std::time::Instant::now());
    let mut rbuf_acc = 0u64;
    let mut rtex_acc = 0u64;
    if !read.copies.is_empty() {
        read.copies.clear();
    }
    if read.has_cold {
        read.clear_cold();
    }
    // Unconditional `.clear()` on `Copy`-element scratch `Vec`s (1 store each, zero branches).
    read.kept.clear();
    read.buffers.clear();
    read.buf_title_keys.clear();
    read.buf_acquires.clear();
    read.textures.clear();
    read.tex_no_elide.clear();
    read.tex_res_spans.clear();
    read.says.clear();
    // Reset all contiguous `#[repr(C)]` hot scalars in declaration order with zero
    // intervening calls or branches so LLVM coalesces them into 2-3 wide zero stores.
    read.reset_hot_scalars();
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() | (count > MOST_GROUPS) {
        read.record_unknown_group();
    } else if count != 0 {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        // A texture group can insert twin copies (`twin_out`) ahead of this batch,
        // so full-barrier adjacency applies strictly to buffer-only calls (`W12C-10b`).
        // Single-group calls avoid the pre-loop `groups.iter().all(...)` scan entirely.
        let covered = if !after_full {
            false
        } else if count == 1 {
            groups[0].kind == GROUP_BUFFER
        } else {
            groups.iter().all(|group| group.kind == GROUP_BUFFER)
        };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        let fast_buf_group = (bflags & (BF_SCOPED_BUFFER | BF_SCOPED_MULTI | BF_WAR_NO_ACCESS))
            == (BF_SCOPED_BUFFER | BF_SCOPED_MULTI);
        #[cfg(not(feature = "diagnostics"))]
        let single_fast = if count == 1 {
            let g0 = &groups[0];
            (g0.kind == GROUP_BUFFER)
                & (g0.count == 1)
                & !g0.records.is_null()
                & should_use_fast_buf_path(fast_buf_group, list.is_some(), virtual_held.is_some())
        } else {
            false
        };
        #[cfg(not(feature = "diagnostics"))]
        if single_fast {
            let _zb = larp_tracy::zone_fine!("barrier: read_buf");
            let t_g = sub_ns.as_ref().map(|_| std::time::Instant::now());
            // SAFETY: validated single-record buffer group.
            let rec = unsafe { &*groups[0].records.cast::<BufferRecord>() };
            if let Some(list) = list {
                read_single_buffer_fast(list, rec, read, covered);
            } else if let Some(held) = virtual_held.as_deref_mut() {
                let mut resolver = VirtualBufferCopyResolver { held };
                read_single_buffer_fast_with(rec, read, covered, &mut resolver);
                note_buf_fast(0);
                if crate::hitch::enabled() {
                    VIRT_BARRIER_STATS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            if let Some(t) = t_g {
                rbuf_acc += t.elapsed().as_nanos() as u64;
            }
        } else {
            let mut last_tex = LastTex::default();
            for group in groups {
                if group.records.is_null() | (group.count == 0) | (group.count > MOST_RECORDS) {
                    read.record_unknown_group();
                    continue;
                }
                match group.kind {
                    GROUP_BUFFER => {
                        let _zb = larp_tracy::zone_fine!("barrier: read_buf");
                        let t_g = sub_ns.as_ref().map(|_| std::time::Instant::now());
                        // SAFETY: the group holds `count` buffer barriers.
                        let records = unsafe {
                            std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                        };
                        if should_use_fast_buf_path(fast_buf_group, list.is_some(), virtual_held.is_some()) {
                            if let Some(list) = list {
                                read_buffer_group_fast(list, records, read, covered);
                            } else if let Some(held) = virtual_held.as_deref_mut() {
                                let mut resolver = VirtualBufferCopyResolver { held };
                                let skips = read_buffer_group_fast_with(records, read, covered, &mut resolver);
                                note_buf_fast(skips);
                                if crate::hitch::enabled() {
                                    VIRT_BARRIER_STATS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    VIRT_BARRIER_STATS[8].fetch_add(u64::from(skips), std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        } else {
                            if virtual_held.is_some() && crate::hitch::enabled() {
                                VIRT_BARRIER_STATS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            let scoped_buf = (bflags & BF_SCOPED_BUFFER) != 0;
                            let scoped_multi = scoped_buf && (bflags & BF_SCOPED_MULTI) != 0;
                            let war_no_access = (bflags & BF_WAR_NO_ACCESS) != 0;
                            read_buffer_group_slow(
                                list,
                                records,
                                read,
                                scoped_buf,
                                scoped_multi,
                                war_no_access,
                                covered,
                            );
                        }
                        if let Some(t) = t_g {
                            rbuf_acc += t.elapsed().as_nanos() as u64;
                        }
                    }
                    GROUP_TEXTURE => {
                        let _zt = larp_tracy::zone_fine!("barrier: read_tex");
                        let t_g = sub_ns.as_ref().map(|_| std::time::Instant::now());
                        // SAFETY: the group holds `count` texture barriers.
                        let records = unsafe {
                            std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                        };
                        read.textures.reserve(records.len());
                        read.tex_no_elide.reserve(records.len());
                        read.says.reserve(records.len());
                        let exact_srv = exact_srv_layout();
                        let direct = list.is_none_or(|l| l.alloc_kind() != crate::allocators::COMPUTE);
                        let discard_mode = discard_zero_mode();
                        let scoped_multi = scoped_multi_barriers();
                        for (idx, r) in records.iter().enumerate() {
                            if let Some(next) = records.get(idx + 2) {
                                prefetch_resource_t0(next.resource, true);
                            }
                            read.texture_with(r, exact_srv, direct, discard_mode, scoped_multi, &mut last_tex);
                        }
                        if let Some(t) = t_g {
                            rtex_acc += t.elapsed().as_nanos() as u64;
                        }
                    }
                    _ => {
                        read.record_unknown_group();
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            let mut last_tex = LastTex::default();
            for group in groups {
                if group.records.is_null() | (group.count == 0) | (group.count > MOST_RECORDS) {
                    read.record_unknown_group();
                    continue;
                }
                match group.kind {
                    GROUP_BUFFER => {
                        let _zb = larp_tracy::zone_fine!("barrier: read_buf");
                        let t_g = sub_ns.as_ref().map(|_| std::time::Instant::now());
                        // SAFETY: the group holds `count` buffer barriers.
                        let records = unsafe {
                            std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                        };
                        stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                        for r in records {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        if should_use_fast_buf_path(fast_buf_group, list.is_some(), virtual_held.is_some()) {
                            if let Some(list) = list {
                                read_buffer_group_fast(list, records, read, covered);
                            } else if let Some(held) = virtual_held.as_deref_mut() {
                                let mut resolver = VirtualBufferCopyResolver { held };
                                let skips = read_buffer_group_fast_with(records, read, covered, &mut resolver);
                                note_buf_fast(skips);
                                if crate::hitch::enabled() {
                                    VIRT_BARRIER_STATS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    VIRT_BARRIER_STATS[8].fetch_add(u64::from(skips), std::sync::atomic::Ordering::Relaxed);
                                }
                            }
                        } else {
                            if virtual_held.is_some() && crate::hitch::enabled() {
                                VIRT_BARRIER_STATS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            let scoped_buf = (bflags & BF_SCOPED_BUFFER) != 0;
                            let scoped_multi = scoped_buf && (bflags & BF_SCOPED_MULTI) != 0;
                            let war_no_access = (bflags & BF_WAR_NO_ACCESS) != 0;
                            read_buffer_group_slow(
                                list,
                                records,
                                read,
                                scoped_buf,
                                scoped_multi,
                                war_no_access,
                                covered,
                            );
                        }
                        if let Some(t) = t_g {
                            rbuf_acc += t.elapsed().as_nanos() as u64;
                        }
                    }
                    GROUP_TEXTURE => {
                        let _zt = larp_tracy::zone_fine!("barrier: read_tex");
                        let t_g = sub_ns.as_ref().map(|_| std::time::Instant::now());
                        // SAFETY: the group holds `count` texture barriers.
                        let records = unsafe {
                            std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                        };
                        stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                        read.textures.reserve(records.len());
                        read.tex_no_elide.reserve(records.len());
                        read.says.reserve(records.len());
                        let exact_srv = exact_srv_layout();
                        let direct = list.is_none_or(|l| l.alloc_kind() != crate::allocators::COMPUTE);
                        let discard_mode = discard_zero_mode();
                        let scoped_multi = scoped_multi_barriers();
                        for (idx, r) in records.iter().enumerate() {
                            if let Some(next) = records.get(idx + 2) {
                                prefetch_resource_t0(next.resource, true);
                            }
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                            read.texture_with(r, exact_srv, direct, discard_mode, scoped_multi, &mut last_tex);
                        }
                        if let Some(t) = t_g {
                            rtex_acc += t.elapsed().as_nanos() as u64;
                        }
                    }
                    _ => {
                        read.record_unknown_group();
                    }
                }
            }
        }
    }
    if read.textures.len() >= 2 && host_amd() && !crate::queues::compute_queue() {
        let direct = list.is_none_or(|l| l.alloc_kind() != crate::allocators::COMPUTE);
        let promoted = promote_direct_common_bridges(
            &mut read.textures,
            &read.tex_no_elide,
            true,
            false,
            direct,
            |i| {
                read.says
                    .get(i)
                    .and_then(|&(at, _)| read.copies.get(at))
                    .is_some_and(|c| {
                        graphics_target_rest(true, false, c.desc_meta().0, c.promoted_rt())
                            == LAYOUT_DIRECT_COMMON
                    })
            },
        );
        if promoted != 0 {
            graph::count(graph::C_AMD_DIRECT_COMMON_RESTS, promoted);
        }
    }
    if let (Some(acc), Some(t0)) = (sub_ns.as_deref_mut(), t_read_all) {
        let total = t0.elapsed().as_nanos() as u64;
        acc[0] += rbuf_acc;
        acc[1] += rtex_acc;
        acc[7] += total.saturating_sub(rbuf_acc + rtex_acc);
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

/// Widens a barrier's `SyncAfter` mask so `SYNC_EXECUTE_INDIRECT` also orders
/// the indirect-clamp compute shader (`SYNC_COMPUTE_SHADING`), while preserving
/// D3D12 Enhanced Barriers' invariant that `SYNC_ALL` is never combined with
/// narrower sync bits (`W11A++-1`, `63-sixseven 77f384b`, `fabionfsc`, GPL-3.0-or-later).
#[inline]
fn widen_indirect_sync(scope: &mut u32) {
    if *scope & SYNC_ALL != 0 {
        *scope = SYNC_ALL;
    } else if *scope & SYNC_EXECUTE_INDIRECT != 0 {
        *scope |= SYNC_COMPUTE_SHADING;
    }
}

/// Returns whether `sync` and `access` are mutually compatible on one side of a
/// D3D12 Enhanced `Global` barrier (`W22A-16` clean-room full bidirectional
/// D3D12 Enhanced Barriers `id=1331` sanitizer reusing `pair_legal`).
#[inline]
fn sync_fits(sync: u32, access: u32) -> bool {
    if sync == SYNC_NONE
        || sync == SYNC_ALL
        || sync == SYNC_SPLIT
        || access == ACCESS_COMMON
        || access == ACCESS_NO_ACCESS
    {
        return true;
    }
    pair_legal(sync, access, 0)
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// (vkd3d-proton's mapping of the two has both already; D3D12 does not
    /// promise it.)
    fn widen(&mut self) {
        for g in &mut self.kept {
            let before = *g;
            widen_indirect_sync(&mut g.sync[1]);
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*g != before);
        }
        for b in &mut self.buffers {
            let before = *b;
            widen_indirect_sync(&mut b.sync[1]);
            if b.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                b.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            self.widened += u32::from(*b != before);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes()
                || !sync_fits(g.sync[0], g.access[0])
                || !sync_fits(g.sync[1], g.access[1])
            {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Deduplicates identical/subsumed global barriers (including cross-sync
    /// hierarchical subsumption, `#1485` / OceanDrive `58d4718`) and merges
    /// entries sharing the exact same `(SyncBefore, SyncAfter)` pair whenever
    /// D3D12 accepts their combined access masks ([`Global::global_takes`]).
    fn coalesce_globals(&mut self) {
        if self.kept.len() <= 1 {
            return;
        }
        if self.has_full {
            // Preserve unpaired `SYNC_SPLIT` half-barriers alongside `FULL` (`60-vodka-rdna 0bedec2`).
            self.kept.retain(|g| (g.sync[0] | g.sync[1]) & SYNC_SPLIT != 0);
            self.kept.insert(0, FULL);
            return;
        }
        let mut out_len = 0usize;
        for i in 0..self.kept.len() {
            let g = self.kept[i];
            let mut merged = false;
            for dst in &mut self.kept[..out_len] {
                if global_subsumed_by(g, *dst) {
                    merged = true;
                    break;
                }
                if global_subsumed_by(*dst, g) {
                    *dst = g;
                    merged = true;
                    break;
                }
                if ((g.sync[0] | g.sync[1]) & SYNC_SPLIT) == 0 && dst.sync == g.sync {
                    let a0 = merge_access(dst.access[0], g.access[0]);
                    let a1 = merge_access(dst.access[1], g.access[1]);
                    let candidate = Global { sync: dst.sync, access: [a0, a1] };
                    if candidate.global_takes() {
                        *dst = candidate;
                        merged = true;
                        break;
                    }
                }
            }
            if !merged {
                self.kept[out_len] = g;
                out_len += 1;
            }
        }
        self.kept.truncate(out_len);
    }

    /// Deduplicates identical/subsumed buffer barriers (including cross-sync
    /// hierarchical subsumption on the same `resource`) and merges entries on
    /// the exact same `(resource, SyncBefore, SyncAfter)` by unioning their
    /// buffer access masks.
    fn coalesce_buffers(&mut self) {
        if self.buffers.is_empty() {
            return;
        }
        if self.has_full {
            self.buffers.clear();
            self.buf_title_keys.clear();
            self.buffer_copies.clear();
            return;
        }
        if self.buffers.len() <= 1 {
            return;
        }
        // Order of buffer barriers inside a single `Barrier` call is unordered:
        // when many buffer barriers appear together, sort by `resource` so we
        // only compare within each contiguous same-resource run (O(N log N)).
        // Compare scalar fields by reference so 40-byte `Buffer` structs are only
        // copied on actual replacement or compaction (avoids cache-line-split loads).
        if self.buffers.len() > 16 {
            self.buffers.sort_unstable_by_key(|b| b.resource as usize);
            let mut out_len = 0usize;
            let mut run_start = 0usize;
            for i in 0..self.buffers.len() {
                let (b_res, b_sync, b_access) = {
                    let b = &self.buffers[i];
                    (b.resource, b.sync, b.access)
                };
                if out_len > run_start && self.buffers[run_start].resource != b_res {
                    run_start = out_len;
                }
                let mut merged = false;
                for j in run_start..out_len {
                    let dst = &mut self.buffers[j];
                    if sync_covers(dst.sync[0], b_sync[0])
                        && sync_covers(dst.sync[1], b_sync[1])
                        && access_covers(dst.access[0], b_access[0])
                        && access_covers(dst.access[1], b_access[1])
                    {
                        merged = true;
                        break;
                    }
                    if sync_covers(b_sync[0], dst.sync[0])
                        && sync_covers(b_sync[1], dst.sync[1])
                        && access_covers(b_access[0], dst.access[0])
                        && access_covers(b_access[1], dst.access[1])
                    {
                        dst.sync = b_sync;
                        dst.access = b_access;
                        merged = true;
                        break;
                    }
                    if dst.sync == b_sync {
                        dst.access = [
                            merge_access(dst.access[0], b_access[0]),
                            merge_access(dst.access[1], b_access[1]),
                        ];
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    if out_len != i {
                        self.buffers[out_len] = self.buffers[i];
                    }
                    out_len += 1;
                }
            }
            self.buffers.truncate(out_len);
            return;
        }
        let mut out_len = 0usize;
        for i in 0..self.buffers.len() {
            let (b_res, b_sync, b_access) = {
                let b = &self.buffers[i];
                (b.resource, b.sync, b.access)
            };
            let mut merged = false;
            for j in 0..out_len {
                let dst = &mut self.buffers[j];
                if dst.resource != b_res {
                    continue;
                }
                if dst.sync == b_sync && dst.access == b_access {
                    merged = true;
                    break;
                }
                if sync_covers(dst.sync[0], b_sync[0])
                    && sync_covers(dst.sync[1], b_sync[1])
                    && access_covers(dst.access[0], b_access[0])
                    && access_covers(dst.access[1], b_access[1])
                {
                    merged = true;
                    break;
                }
                if sync_covers(b_sync[0], dst.sync[0])
                    && sync_covers(b_sync[1], dst.sync[1])
                    && access_covers(b_access[0], dst.access[0])
                    && access_covers(b_access[1], dst.access[1])
                {
                    dst.sync = b_sync;
                    dst.access = b_access;
                    merged = true;
                    break;
                }
                if dst.sync == b_sync {
                    dst.access = [
                        merge_access(dst.access[0], b_access[0]),
                        merge_access(dst.access[1], b_access[1]),
                    ];
                    merged = true;
                    break;
                }
            }
            if !merged {
                if out_len != i {
                    self.buffers[out_len] = self.buffers[i];
                }
                out_len += 1;
            }
        }
        self.buffers.truncate(out_len);
    }

    /// Resets the contiguous `#[repr(C)]` hot scalar block (`dropped..=tex_aliased_zero_mask`)
    /// without touching `copy_gen`, allowing LLVM to emit wide coalesced zero stores.
    #[inline(always)]
    fn reset_hot_scalars(&mut self) {
        self.dropped = [0; 2];
        self.covered_reads = 0;
        #[cfg(feature = "diagnostics")]
        {
            self.split_begins = 0;
        }
        self.widened = 0;
        self.any_access = 0;
        self.refused = 0;
        self.orders_indirect = false;
        self.has_full = false;
        self.invalidates_twin = false;
        self.tex_twin_hi = false;
        self.tex_aliased_zero_hi = false;
        self.has_cold = false;
        self.has_tex_ro_noop = false;
        self.tex_twin_mask = 0;
        self.tex_aliased_zero_mask = 0;
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    #[cold]
    #[inline(never)]
    fn clear_cold(&mut self) {
        self.buffer_copies.clear();
        self.twins.clear();
        self.aliased_clears.clear();
        if !self.aliased_clear_poison.is_empty() {
            self.aliased_clear_poison.clear();
        }
        if !self.aliased_discard_acqs.is_empty() {
            self.aliased_discard_acqs.clear();
        }
        self.aliased_copies.clear();
        if !self.aliased_copy_poison.is_empty() {
            self.aliased_copy_poison.clear();
        }
        self.twin_aliases.clear();
        self.twin_uavs.clear();
        self.forget.clear();
        self.post_clear_barriers.clear();
        if !self.clear_spans.is_empty() {
            self.clear_spans.clear();
            self.clear_runs.clear();
        }
        if !self.copy_zero_there.is_empty() {
            self.copy_zero_there.clear();
            self.copy_zero_back.clear();
            self.copy_zero_copies.clear();
            self.copy_zero_picked.clear();
            self.copy_zero_uav.clear();
        }
        self.prior_in_list.clear();
        self.birth_discards.clear();
        self.has_cold = false;
    }

    #[cold]
    #[inline(never)]
    fn texture_twin(&mut self, r: &TextureRecord, at: usize, twin: &std::sync::Arc<crate::resource::Twin>) {
        let [from, to] = r.layout;
        // D3D12_TEXTURE_BARRIER_FLAG_DISCARD (bit 0): prior contents are
        // explicitly discarded by the title, so copying them is a no-op and
        // any kept twin state (`LARP_TWIN_KEEP`) must be invalidated.
        let discard = (r.flags & 1) != 0;
        if from == LAYOUT_UNDEFINED || to == LAYOUT_UNDEFINED || discard {
            if !self.forget.contains(&at) {
                self.forget.push(at);
                self.has_cold = true;
            }
        }
        // The shaders' unordered access is the twin's, a texture the
        // entry does not name: emit its sync and access as a global
        // barrier ONLY when either layout touches UNORDERED_ACCESS.
        // Pure depth transitions (e.g. DEPTH_STENCIL_WRITE -> SHADER_RESOURCE)
        // never touch the twin and are fully ordered by the host depth
        // texture barrier below (avoiding spurious ANY_ACCESS global stalls).
        if from == LAYOUT_UNORDERED_ACCESS || to == LAYOUT_UNORDERED_ACCESS || !scoped_multi_barriers() {
            if scoped_twin_barrier_enabled()
                && scoped_multi_barriers()
                && (from == LAYOUT_UNORDERED_ACCESS || to == LAYOUT_UNORDERED_ACCESS)
            {
                if (Global { sync: r.sync, access: r.access }).orders_indirect() {
                    self.orders_indirect = true;
                }
                if !self.twin_uavs.iter().any(|t| std::sync::Arc::ptr_eq(t, twin)) {
                    self.twin_uavs.push(twin.clone());
                    self.has_cold = true;
                }
            } else {
                self.take(Global { sync: r.sync, access: r.access });
            }
        }
        let elide = crate::perf_flags::opt_twin_elide();
        let asked = twin.uav_asked();
        if twin.aliased && to == LAYOUT_UNORDERED_ACCESS && from != LAYOUT_UNORDERED_ACCESS {
            self.twin_aliases.push(twin.clone());
            self.has_cold = true;
        }
        if to == LAYOUT_UNORDERED_ACCESS && !matches!(from, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
            let seen = twin.note_barrier();
            let unused = elide && (discard || (seen >= 2 && !asked.0 && !asked.1));
            if !unused {
                self.twins.push((true, at, twin.clone(), r.sub));
                self.has_cold = true;
            }
        } else if from == LAYOUT_UNORDERED_ACCESS && !matches!(to, LAYOUT_UNORDERED_ACCESS | LAYOUT_UNDEFINED) {
            let unused = elide && (discard || (!asked.0 && !asked.1));
            if !unused {
                self.twins.push((false, at, twin.clone(), r.sub));
                self.has_cold = true;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn texture_aliased(
        &mut self,
        r: &TextureRecord,
        tex_idx: usize,
        at: usize,
        after_layout: u32,
    ) -> (bool, bool) {
        let host_tex = &self.copies[at];
        let mut is_aliased_clear = false;
        let mut is_aliased_copy = false;
        let discard_active = discard_zero::active();
        let aliased_discard_acqs = &mut self.aliased_discard_acqs;
        let has_cold = &mut self.has_cold;
        let mut classify = |host_tex: &crate::resource::HostTexture, sub: [u32; 6], by_copy: bool| {
            if !discard_active {
                return discard_zero::Act::Zero;
            }
            let non_zero_clear = !host_tex.clear_color_is_zero();
            let act = discard_zero::classify_and_record(host_tex, sub, r.layout[1], non_zero_clear, by_copy);
            if !by_copy
                && act != discard_zero::Act::Poison
                && let Some(pd) = graph::make_pending_discard(host_tex, sub, r.layout[1], non_zero_clear)
            {
                aliased_discard_acqs.push(pd);
                *has_cold = true;
            }
            act
        };
        let is_rt_target = (host_tex.desc_meta().0 & 1) != 0 && !host_tex.promoted_rt();
        if host_tex.aliased_rt() && !host_tex.promoted_rt() {
            // True title render target placed in the shared alias pool: keep full
            // `#8080FF` partial-write protection on write/UAV acquisitions while
            // skipping bogus zero-clears into pure-read layouts (e.g. `UNDEFINED -> SRV`),
            // which otherwise wipe live aliased siblings (`0x3008f0000` vs `0x2e1e00000`).
            if should_clear_aliased_rt(r.layout[0], r.layout[1], after_layout, r.flags, discard_read_keep()) {
                let act = classify(host_tex, r.sub, false);
                if act != discard_zero::Act::Skip {
                    is_aliased_clear = true;
                    self.aliased_clears.push((tex_idx, at, r.sub));
                    if discard_active {
                        self.aliased_clear_poison.push(act == discard_zero::Act::Poison);
                    }
                } else if discard_zero::dag_overwrite_elide_enabled() {
                    graph::note_dag_clear_skipped();
                }
            }
        } else if r.layout[0] == LAYOUT_UNDEFINED && r.layout[1] != LAYOUT_UNDEFINED {
            // Non-RT pooled texture (including `#6604` / S3 UAV textures promoted with
            // `ALLOW_RENDER_TARGET`) or committed alias-pool texture selected by
            // `LARP_DISCARD_ZERO`: classify through `taken()` so `Taken::Kept` /
            // `Taken::Written` skip redundant clears while promoted UAVs & RTVs take
            // hardware `ClearRenderTargetView` instead of DMA zero-copies.
            let (made_flags, fmt, _, samples, _, _) = host_tex.desc_meta();
            let flags_d3d = D3D12_RESOURCE_FLAGS(made_flags as i32);
            let is_uav_only = (!flags_d3d.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
                || host_tex.promoted_rt())
                && flags_d3d.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
            if is_uav_only
                && pure_read_layout(r.layout[1])
                && is_shader_written(host_tex)
                && discard_read_keep()
            {
                return (false, false);
            }
            if let Some(t) = taken(
                r.layout,
                r.flags,
                flags_d3d,
                fmt as u32,
                samples,
            ) {
                if matches!(t, Taken::Cleared | Taken::Copied)
                    && s3_fast_clear_enabled()
                    && host_tex.clear_color_is_zero()
                    && host_tex.take_known_zero_at_birth()
                {
                    note_known_zero_elided();
                    return (false, false);
                }
                note_taken(t);
                match t {
                    Taken::Cleared => {
                        let act = classify(host_tex, r.sub, false);
                        if act != discard_zero::Act::Skip {
                            is_aliased_clear = true;
                            self.aliased_clears.push((tex_idx, at, r.sub));
                            if discard_active {
                                self.aliased_clear_poison.push(act == discard_zero::Act::Poison);
                            }
                        }
                    }
                    Taken::Copied => {
                        let act = classify(host_tex, r.sub, true);
                        if act != discard_zero::Act::Skip {
                            is_aliased_copy = true;
                            self.aliased_copies.push((tex_idx, at));
                            if discard_active {
                                self.aliased_copy_poison.push(act == discard_zero::Act::Poison);
                            }
                        }
                    }
                    _ => {}
                }
            }
        } else if is_rt_target
            && (r.flags & 1) != 0
            && after_layout != LAYOUT_UNDEFINED
            && (host_tex.in_alias_pool() && host_tex.clear_color().is_some())
        {
            let act = classify(host_tex, r.sub, false);
            if act != discard_zero::Act::Skip {
                is_aliased_clear = true;
                self.aliased_clears.push((tex_idx, at, r.sub));
                if discard_active {
                    self.aliased_clear_poison.push(act == discard_zero::Act::Poison);
                }
            }
        }
        if is_aliased_clear | is_aliased_copy {
            self.has_cold = true;
        }
        host_tex.clear_known_zero_at_birth();
        (is_aliased_clear, is_aliased_copy)
    }

    #[cold]
    #[inline(never)]
    fn record_unknown_group(&mut self) {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        self.keep(FULL);
    }

    #[cold]
    #[inline(never)]
    fn record_unknown_value(&mut self) {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_VALUES, 1);
        self.keep(FULL);
    }

    #[cold]
    #[inline(never)]
    fn copy_lut_seed(&mut self) {
        self.copy_lut.seed_keys(
            &mut self.copy_gen,
            self.copies.iter().map(|c| std::sync::Arc::as_ptr(c) as usize),
        );
    }

    #[cold]
    #[inline(never)]
    fn copy_lut_intern(
        &mut self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        copy_key: usize,
    ) -> usize {
        let len = self.copies.len();
        if let Some(at) = self.copy_lut.intern_key(
            self.copy_gen,
            copy_key,
            len,
            self.copies.iter().map(|c| std::sync::Arc::as_ptr(c) as usize),
        ) {
            return at;
        }
        self.copies.push(std::sync::Arc::clone(copy));
        len
    }

    #[cold]
    #[inline(never)]
    fn maybe_keep_guide_layout(&self, r: &TextureRecord, at: usize) -> bool {
        let Some(slot) = crate::gbuffer::guide_slot(r.resource)
            .or_else(|| crate::rrraw::guides::surfaces::tracked_surface(r.resource).then_some(3))
        else {
            return false;
        };
        if crate::gbuffer::keeps_guide_layout(
            r.layout,
            r.flags,
            self.copies[at].pooled(),
            crate::resource::alias_of(r.resource as crate::object::This).is_some(),
        ) {
            if slot < 3 {
                crate::gbuffer::guide_layout_kept(slot);
            } else {
                crate::rrraw::guides::surfaces::note_surface_layout_kept();
            }
            return true;
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn texture_discard_zero(
        &mut self,
        r: &TextureRecord,
        tex_idx: usize,
        at: usize,
        after_layout: u32,
        discard_mode: DiscardZeroMode,
        birth_cleared: &mut bool,
    ) -> (bool, bool) {
        let copy_ref = &self.copies[at];
        if should_zero_on_discard(
            discard_mode,
            copy_ref.aliased(),
            copy_ref.in_alias_pool(),
            copy_ref.clear_color().is_some(),
            false,
        ) {
            *birth_cleared = true;
            let _ = copy_ref.take_birth_discard();
            self.texture_aliased(r, tex_idx, at, after_layout)
        } else {
            if !*birth_cleared {
                copy_ref.clear_known_zero_at_birth();
                *birth_cleared = true;
            }
            (false, false)
        }
    }

    #[cold]
    #[inline(never)]
    fn push_birth_discard(&mut self, at: usize, sub: [u32; 6]) -> bool {
        self.birth_discards.push((at, sub));
        self.has_cold = true;
        true
    }

    /// says to the list and to the texture's twin.
    fn texture_with<'a>(
        &mut self,
        r: &TextureRecord,
        exact_srv: bool,
        direct: bool,
        discard_mode: DiscardZeroMode,
        scoped_multi: bool,
        last_tex: &mut LastTex<'a>,
    ) {
        use windows::core::Interface;
        let [from, to] = r.layout;
        let is_uav_layout = |l: u32| {
            matches!(
                l,
                LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS
            )
        };
        let to_uav = is_uav_layout(to);
        let need_twin_layout = is_uav_layout(from) || to_uav || !scoped_multi;
        let (at, tex_raw, depth_unordered, twin_opt) = if (r.resource != 0)
            & (r.resource == last_tex.resource)
            & !(last_tex.depth_unordered & need_twin_layout & last_tex.twin.is_none())
        {
            (last_tex.at, last_tex.tex_raw, last_tex.depth_unordered, last_tex.twin)
        } else {
            let resource = r.resource as crate::object::This;
            let Some((copy, depth_unordered, twin_ref)) =
                crate::resource::texture_barrier_info(resource, need_twin_layout)
            else {
                self.refused += 1;
                return;
            };
            // A texture of the layer's own (an object at a loaded handle,
            // `crate::resource::HostTexture::rest`): its uses move it.
            if copy.rest().is_some() {
                return;
            }
            let tex_raw = copy.texture.as_raw();
            let copy_ptr = std::sync::Arc::as_ptr(copy);
            #[cfg(target_arch = "x86_64")]
            // SAFETY: x86 `prefetcht0` is a non-faulting hint; warms `HostTexture`'s
            // tail cache line (`known_zero_at_birth`) while `copies` dedup + `side_with` run.
            unsafe {
                core::arch::x86_64::_mm_prefetch(
                    copy_ptr.cast::<i8>().wrapping_add(192),
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }
            let copies_len = self.copies.len();
            let at = if copies_len == 0 {
                // 1st texture in this barrier call: skip `copy_gen` / `copy_lut` completely.
                self.copies.push(std::sync::Arc::clone(copy));
                0
            } else if std::sync::Arc::as_ptr(&self.copies[copies_len - 1]) == copy_ptr {
                copies_len - 1
            } else if copies_len <= 8 {
                // Small batches (<= 8 distinct textures = 1 single hot 64 B cache line in `copies`):
                // scan directly without dirtying or missing on the 1 KiB `copy_lut` tail array.
                if let Some(at) = self.copies[..copies_len - 1]
                    .iter()
                    .position(|c| std::sync::Arc::as_ptr(c) == copy_ptr)
                {
                    at
                } else {
                    self.copies.push(std::sync::Arc::clone(copy));
                    // Crossing from 8 -> 9 distinct textures: lazily bump `copy_gen` once and
                    // seed `copy_lut` on the cold path so larger batches stay O(1).
                    if copies_len == 8 {
                        self.copy_lut_seed();
                    }
                    copies_len
                }
            } else {
                self.copy_lut_intern(copy, copy_ptr as usize)
            };
            let twin_opt = twin_ref;
            *last_tex = LastTex {
                resource: r.resource,
                at,
                tex_raw,
                depth_unordered,
                birth_cleared: false,
                twin: twin_opt,
            };
            (at, tex_raw, depth_unordered, twin_opt)
        };
        let depth_rest = if depth_unordered && direct {
            depth_unordered_rest(host_amd(), crate::queues::compute_queue())
        } else {
            LAYOUT_COMMON
        };
        let before = side_with_for(r.layout[0], r.access[0], r.sync[0], depth_unordered, exact_srv, depth_rest);
        let mut after = side_with_for(r.layout[1], r.access[1], r.sync[1], depth_unordered, exact_srv, depth_rest);
        if depth_rest == LAYOUT_DIRECT_COMMON
            && after.0 == LAYOUT_DIRECT_COMMON
            && before.0 != LAYOUT_DIRECT_COMMON
            && r.layout[1] != LAYOUT_DIRECT_COMMON
        {
            graph::count(graph::C_AMD_DIRECT_COMMON_RESTS, 1);
        }
        // `WL-A2` (`26-mandy` `e238ef3a3`, GPL-3.0-or-later): keep non-aliased DLSS-RR
        // G-buffer guide targets in their current layout when the title drops them to
        // `LAYOUT_UNDEFINED` without discard before the upscaler reads them.
        if r.layout[1] == LAYOUT_UNDEFINED
            && r.layout[0] != LAYOUT_UNDEFINED
            && self.maybe_keep_guide_layout(r, at)
        {
            // Keep legal `(sync, access, layout)` instead of `SYNC_NONE` / `NO_ACCESS`,
            // which poisons subsequent accesses in the same ExecuteCommandLists scope (`id=1417`).
            after = before;
        }
        let has_twin = twin_opt.is_some();
        if readonly_undef_release(r.layout, r.sync, r.access, has_twin) {
            // Keep `SyncAfter` non-`NONE` so subsequent accesses in the same
            // `ExecuteCommandLists` scope never trigger `id=1417`, while staying
            // scoped to `before.2` instead of widening to `SYNC_ALL`.
            after.2 = if before.2 != SYNC_NONE && before.2 != SYNC_SPLIT {
                before.2
            } else {
                SYNC_ALL
            };
        }
        if let Some(twin) = twin_opt {
            self.texture_twin(r, at, twin);
        }
        let tex_idx = self.textures.len();
        let is_discard = (r.layout[0] == LAYOUT_UNDEFINED) | ((r.flags & 1) != 0);
        let (is_aliased_clear, is_aliased_copy, need_birth_discard) = if direct && is_discard {
            // Release shared `self.copies[at]` borrow before calling `&mut self`
            // `texture_discard_zero`; re-index only after the cold helper returns.
            {
                let host_tex = &self.copies[at];
                if to_uav {
                    note_shader_written(host_tex);
                }
                #[cfg(feature = "diagnostics")]
                if host_tex.aliased_depth() {
                    crate::poolheap::shared_depth::note_depth_barrier(0);
                }
            }
            let (ac, a_cp) = self.texture_discard_zero(
                r,
                tex_idx,
                at,
                after.0,
                discard_mode,
                &mut last_tex.birth_cleared,
            );
            let bd = !(ac | a_cp)
                && matches!(after.0, LAYOUT_RENDER_TARGET | LAYOUT_DEPTH_STENCIL_WRITE)
                && self.copies[at].take_birth_discard();
            (ac, a_cp, bd)
        } else {
            let host_tex = &self.copies[at];
            if to_uav {
                note_shader_written(host_tex);
            }
            #[cfg(feature = "diagnostics")]
            if host_tex.aliased_depth() {
                if is_discard {
                    crate::poolheap::shared_depth::note_depth_barrier(0);
                } else if r.layout[1] == LAYOUT_DEPTH_STENCIL_WRITE {
                    crate::poolheap::shared_depth::note_depth_barrier(1);
                } else if r.layout[1] == LAYOUT_UNORDERED_ACCESS {
                    crate::poolheap::shared_depth::note_depth_barrier(2);
                }
            }
            if !last_tex.birth_cleared {
                host_tex.clear_known_zero_at_birth();
                last_tex.birth_cleared = true;
            }
            let bd = direct
                && matches!(after.0, LAYOUT_RENDER_TARGET | LAYOUT_DEPTH_STENCIL_WRITE)
                && host_tex.take_birth_discard();
            (false, false, bd)
        };
        let did_birth_discard = if need_birth_discard {
            self.push_birth_discard(at, r.sub)
        } else {
            false
        };
        // Canonicalize single-subresource / `ALL_SUBRESOURCES` (`sub[1] == 0`)
        // so title structs leaving stale `[0,1,0,1]` in `sub[2..6]` never defeat
        // `== WHOLE` or `sub_ranges_overlap` matching (`id=1334`).
        let sub = if r.sub[1] == 0 { [r.sub[0], 0, 0, 0, 0, 0] } else { r.sub };
        let tex = Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: tex_raw,
            sub,
            flags: r.flags,
        };
        let discards = tex.discards_contents();
        let aliased_zero = is_aliased_clear | is_aliased_copy;
        let no_elide = has_twin | aliased_zero | discards | did_birth_discard;
        self.invalidates_twin |= discards;
        self.has_tex_ro_noop |= (!no_elide)
            & (tex.layout[0] == tex.layout[1])
            & (tex.layout[0] != LAYOUT_UNDEFINED)
            & (tex.flags == 0)
            & (tex.access[0] != ACCESS_COMMON)
            & (tex.access[1] != ACCESS_COMMON)
            & (((tex.access[0] | tex.access[1]) & !TEX_READ_ONLY_ACCESS) == 0);
        let special_bit = if tex_idx < 64 { 1u64 << tex_idx } else { 0 };
        let is_hi = tex_idx >= 64;
        self.tex_twin_mask |= special_bit & 0u64.wrapping_sub(u64::from(has_twin));
        self.tex_twin_hi |= is_hi & has_twin;
        self.tex_aliased_zero_mask |= special_bit & 0u64.wrapping_sub(u64::from(aliased_zero));
        self.tex_aliased_zero_hi |= is_hi & aliased_zero;
        self.textures.push(tex);
        self.tex_no_elide.push(no_elide);
        self.says.push((at, says_written(aliased_zero, r.layout[1])));
    }

    #[inline(always)]
    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.has_full |= g == FULL;
        self.kept.push(g);
    }

    /// Enhanced Barriers, "Split Barriers": a begin and its end must match.
    /// At record time we cannot rule out an end in this execution scope, and a
    /// global cannot carry `SYNC_SPLIT`. Both split halves stay outside
    /// `SYNC_IMAGE` and go through [`Self::take`]'s `FULL` fallback even for
    /// read pairs (`W12C-10b`, `02-larpcity 8b7cb1b5c`).
    #[inline]
    fn take_buffer(&mut self, g: Global, covered: bool) {
        if covered && g.buffer_reads() {
            self.covered_reads += 1;
            return;
        }
        #[cfg(feature = "diagnostics")]
        if g.sync[1] == SYNC_SPLIT {
            self.split_begins += 1;
        }
        self.take(g);
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    #[inline]
    fn take(&mut self, g: Global) {
        if !g.known() {
            self.record_unknown_value();
        } else if (g.sync[0] == SYNC_NONE) | (g.sync[1] == SYNC_NONE) {
            let idx = usize::from(g.sync[0] != SYNC_NONE);
            self.dropped[idx] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}, covered reads {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1] + read.covered_reads,
        read.dropped[0],
        read.dropped[1],
        read.covered_reads,
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// Default ON (`LARP_COPY_SOURCE_BARRIER=0` disables): fixes NVIDIA copy-source
/// read hazards (`W9A+-3`, `26-mandy d16e4e2c1`/`d45466954`) where `SYNC_COPY +
/// ACCESS_COMMON` or legacy UAV barriers allow `CopyBufferRegion` to read stale
/// shader/copy writes (`16,384/16,384` early reads on RTX 4070L / `16,375/16,384`
/// on RTX 3090).
pub(crate) fn copy_source_barrier() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_COPY_SOURCE_BARRIER").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        if !on {
            tracing::info!("barriers: LARP_COPY_SOURCE_BARRIER=0, legacy copy-source barriers active");
        }
        on
    })
}

/// Global barrier before a copy on the card with `LARP_COPY_SOURCE_BARRIER`
/// (`26-mandy d16e4e2c1`/`d45466954`): named accesses on both sides (`UNORDERED_ACCESS |
/// COPY_DEST -> COPY_SOURCE | COPY_DEST`) instead of `ACCESS_COMMON -> ACCESS_COMMON`
/// (which NVIDIA's driver treats as no-access when paired with `SYNC_COPY` after).
const COPY_SOURCE_WAIT: Global = Global {
    sync: [SYNC_ALL, SYNC_COPY],
    access: [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
};

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// Before a buffer-only copy on the card (`crate::list` `copy_owned` and
    /// `owned_footprint_source`): may use a scoped barrier when `LARP_SCOPED_COPY_BARRIER=1`.
    BufferCopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a buffer-only copy on the card (`crate::list` `copy_owned` and
    /// `crate::passrec` constant copies).
    BufferCopyAfter,
    /// Before a texture-involved copy on the card (`CopyTextureRegion` / `copy_into_block`):
    /// narrowed to texture-relevant stages & named accesses when `LARP_SCOPED_COPY_BARRIER=1`.
    TextureCopyBefore,
    /// After a texture-involved copy on the card (`CopyTextureRegion` / `copy_into_block`):
    /// narrowed to texture-relevant stages & named accesses when `LARP_SCOPED_COPY_BARRIER=1`.
    TextureCopyAfter,
    /// After `CS_DistanceWindowEmissivesCulling` (`a1f6cdf8874960a9`, `02-larpcity e06dad52`,
    /// W11A-5): orders its window visibility list and draw arguments before later queue work.
    WindowVisibility,
    /// Acquire both indirect draw arguments and shader-visible visibility mask at the
    /// deferred window draw (`W14A-15`, `67-moist-larp` `2e047d0f`).
    WindowMask,
    /// After the DOF temporal resolve compute dispatch (`c89f7bd38af4f529`) on native Windows
    /// NVIDIA Blackwell (`47-clancy-larp dc046a0`, W11A-6), before typed history SRV reads.
    BlackwellDofAfter,
    /// Before the byte dump's copies (`LARP_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    #[inline]
    fn is_dump(self) -> bool {
        #[cfg(feature = "diagnostics")]
        {
            self == Self::Dump
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            false
        }
    }
}

fn parse_scoped_copy_barriers(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Default ON (`LARP_SCOPED_COPY_BARRIER=0` disables): narrows buffer-only copy
/// waits so active `RENDER_TARGET`/`DEPTH_STENCIL` work is not drained.
pub(crate) fn scoped_copy_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_scoped_copy_barriers(std::env::var("LARP_SCOPED_COPY_BARRIER").ok().as_deref());
        if on {
            tracing::info!("barriers: LARP_SCOPED_COPY_BARRIER=1, using scoped buffer copy waits");
        }
        on
    })
}

impl Wait {
    fn global_for_mode(self, scoped: bool, raytracing: bool, copy_source: bool) -> Global {
        let buffer_sync = || {
            let mut sync = SYNC_ALL_SHADING
                | SYNC_COMPUTE_SHADING
                | SYNC_COPY
                | SYNC_INDEX_INPUT
                | SYNC_EXECUTE_INDIRECT
                | SYNC_CLEAR_UAV;
            if raytracing {
                sync |= SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS;
            }
            sync
        };
        let buffer_access = || {
            let mut access = ACCESS_VERTEX_BUFFER
                | ACCESS_CONSTANT_BUFFER
                | ACCESS_INDEX_BUFFER
                | ACCESS_UNORDERED_ACCESS
                | ACCESS_SHADER_RESOURCE
                | ACCESS_INDIRECT_ARGUMENT
                | ACCESS_COPY_DEST
                | ACCESS_COPY_SOURCE;
            if raytracing {
                access |= ACCESS_RTAS_READ | ACCESS_RTAS_WRITE;
            }
            access
        };
        let texture_sync = || {
            let mut sync = SYNC_ALL_SHADING
                | SYNC_RENDER_TARGET
                | SYNC_DEPTH_STENCIL
                | SYNC_COPY
                | SYNC_RESOLVE
                | SYNC_CLEAR_UAV;
            if raytracing {
                sync |= SYNC_RAYTRACING;
            }
            sync
        };
        match self {
            Wait::BufferCopyBefore if scoped => Global {
                sync: [buffer_sync(), SYNC_COPY],
                access: [buffer_access(), ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            },
            Wait::TextureCopyBefore if scoped => Global {
                sync: [texture_sync(), SYNC_COPY],
                access: [
                    ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
                    ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
                ],
            },
            Wait::BufferCopyBefore | Wait::TextureCopyBefore if copy_source => COPY_SOURCE_WAIT,
            Wait::BufferCopyBefore | Wait::TextureCopyBefore => {
                Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] }
            }
            Wait::CopyBetween => Global {
                sync: [SYNC_COPY, SYNC_COPY],
                access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST],
            },
            Wait::BufferCopyAfter if scoped => Global {
                sync: [SYNC_COPY, buffer_sync()],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, buffer_access()],
            },
            Wait::TextureCopyAfter if scoped => Global {
                sync: [SYNC_COPY, texture_sync()],
                access: [
                    ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
                    ACCESS_SHADER_RESOURCE
                        | ACCESS_UNORDERED_ACCESS
                        | ACCESS_COPY_SOURCE
                        | ACCESS_COPY_DEST,
                ],
            },
            Wait::BufferCopyAfter | Wait::TextureCopyAfter => {
                Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            Wait::WindowVisibility if scoped => Global {
                sync: [
                    SYNC_COMPUTE_SHADING,
                    SYNC_ALL_SHADING
                        | SYNC_EXECUTE_INDIRECT
                        | SYNC_INDEX_INPUT
                        | SYNC_COPY
                        | if raytracing { SYNC_RAYTRACING } else { 0 },
                ],
                access: [
                    ACCESS_UNORDERED_ACCESS,
                    ACCESS_SHADER_RESOURCE
                        | ACCESS_UNORDERED_ACCESS
                        | ACCESS_INDIRECT_ARGUMENT
                        | ACCESS_VERTEX_BUFFER
                        | ACCESS_INDEX_BUFFER
                        | ACCESS_CONSTANT_BUFFER
                        | ACCESS_COPY_SOURCE,
                ],
            },
            Wait::WindowVisibility => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
            },
            Wait::WindowMask => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
            },
            Wait::BlackwellDofAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
            #[cfg(feature = "diagnostics")]
            Wait::Dump if copy_source => COPY_SOURCE_WAIT,
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    fn global_for(self, scoped: bool, raytracing: bool) -> Global {
        self.global_for_mode(scoped, raytracing, copy_source_barrier())
    }

    fn global(self) -> Global {
        self.global_for(scoped_copy_barriers(), crate::rt::active())
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::BufferCopyBefore => "before a buffer copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::BufferCopyAfter => "after a buffer copy on the card",
            Wait::TextureCopyBefore => "before a texture copy on the card",
            Wait::TextureCopyAfter => "after a texture copy on the card",
            Wait::WindowVisibility => "after the window visibility dispatch",
            Wait::WindowMask => "before the deferred window mask draw",
            Wait::BlackwellDofAfter => "after Blackwell DOF temporal resolve",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::BufferCopyBefore | Wait::TextureCopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::BufferCopyAfter | Wait::TextureCopyAfter => stats::SITE_COPY_AFTER,
            Wait::WindowVisibility | Wait::WindowMask => stats::SITE_WINDOW_VISIBILITY,
            Wait::BlackwellDofAfter => stats::SITE_BLACKWELL_DOF_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

/// Default ON (`LARP_EXACT_CLAMP_SYNC=0` disables): scope `clamp_before`
/// buffer barriers to the exact producer stages/accesses that write indirect
/// argument buffers (`COMPUTE_SHADING | COPY | CLEAR_UAV`, `UNORDERED_ACCESS |
/// COPY_DEST`) instead of `SYNC_ALL` / `ACCESS_COMMON`.
fn exact_clamp_sync_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("LARP_EXACT_CLAMP_SYNC").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        });
        tracing::info!(on, "barriers: exact clamp_before sync/access scope (LARP_EXACT_CLAMP_SYNC)");
        on
    })
}

/// Records a resource-scoped `D3D12_BUFFER_BARRIER` ordering `src` (and
/// optional distinct `count`) into `COMPUTE_SHADING | SHADER_RESOURCE` right
/// before a compute helper (`expand_rect_draw`, `bound_split`, `record_check`)
/// reads indirect arguments. Replaces unconditional global `Read::widen()`.
pub(crate) fn clamp_before(list: &HostList, src: &ID3D12Resource, count: Option<&ID3D12Resource>) {
    if !scoped_indirect_widen_enabled() {
        loom::dispatch(list);
        return;
    }
    let exact_clamp = exact_clamp_sync_enabled();
    let (mut sync_before, access_before) = if exact_clamp {
        (
            SYNC_COMPUTE_SHADING | SYNC_COPY | SYNC_CLEAR_UAV,
            ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
        )
    } else {
        (SYNC_ALL, ACCESS_COMMON)
    };
    let st = list.stage_state();
    let bflags = barrier_flags();
    if exact_clamp && (bflags & BF_NARROW) != 0 && (st & STAGE_CLEAR_UAV) == 0 {
        sync_before &= !SYNC_CLEAR_UAV;
    }
    if (st & STAGE_RAYTRACING) != 0 && (sync_before & SYNC_ALL) == 0 {
        sync_before |= SYNC_RAYTRACING;
    }
    if (bflags & BF_DEDUP_GLOBAL) != 0
        && let Some(prev) = list.last_global_barrier()
        && global_subsumed_by(
            Global {
                sync: [sync_before, SYNC_COMPUTE_SHADING],
                access: [access_before, ACCESS_SHADER_RESOURCE],
            },
            prev,
        )
    {
        loom::dispatch(list);
        return;
    }
    list.mark_gpu_clamp_work();
    let src_raw = src.as_raw();
    let mut barriers = [
        Buffer {
            sync: [sync_before, SYNC_COMPUTE_SHADING],
            access: [access_before, ACCESS_SHADER_RESOURCE],
            resource: src_raw,
            offset: 0,
            size: u64::MAX,
        },
        Buffer {
            sync: [sync_before, SYNC_COMPUTE_SHADING],
            access: [access_before, ACCESS_SHADER_RESOURCE],
            resource: std::ptr::null_mut(),
            offset: 0,
            size: u64::MAX,
        },
    ];
    let mut n = 1usize;
    if let Some(c) = count {
        let c_raw = c.as_raw();
        if c_raw != src_raw {
            barriers[1].resource = c_raw;
            n = 2;
        }
    }
    if !loom::flush_dispatch_with_buffers(list, &barriers[..n]) {
        loom::dispatch(list);
        record_for_list(list, &[], &barriers[..n], &[]);
    }
}

/// Records the wait after an indirect-argument clamp on `list`'s scratch
/// buffer `dst`, scoped strictly to `dst` instead of a global pipeline barrier
/// so unrelated GPU work is not stalled.
pub(crate) fn clamp_after(list: &HostList, dst: &ID3D12Resource) {
    #[cfg(feature = "diagnostics")]
    {
        let global = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        list.note_op(|| format!("wait (ours, after a clamp): buffer {}", global.text()));
        recorded(list, stats::SITE_CLAMP_AFTER);
        crate::passes::by(stats::SITE_CLAMP_AFTER);
    }
    list.mark_gpu_clamp_work();
    let barrier = Buffer {
        sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        resource: dst.as_raw(),
        offset: 0,
        size: u64::MAX,
    };
    record_plain_pod_or_com(list, &[], &[barrier], &[]);
}

/// Valid `Sync` / `Access` masks for a resource-scoped `D3D12_BUFFER_BARRIER`
/// on a regular (`ALLOW_UNORDERED_ACCESS`, non-RTAS) host shadow buffer.
/// D3D12 Enhanced Barriers forbid `ACCESS_RTAS_READ`/`WRITE` (error ID 1332)
/// and `SYNC_COPY_RTAS` on buffers not created with
/// `D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE`, while permitting
/// `SYNC_RAYTRACING | SYNC_BUILD_RTAS` with `SHADER_RESOURCE`/`UNORDERED_ACCESS`.
#[inline]
fn scoped_buffer_copy_sync_access(raytracing: bool) -> (u32, u32) {
    let g = Wait::BufferCopyBefore.global_for(true, raytracing);
    let sync = g.sync[0] & !SYNC_COPY_RTAS;
    let access = g.access[0] & !(ACCESS_RTAS_READ | ACCESS_RTAS_WRITE);
    (sync, access)
}

fn build_buffer_copy_before(
    src: Option<&ID3D12Resource>,
    dst: Option<&ID3D12Resource>,
    raytracing: bool,
) -> ([Buffer; 2], usize) {
    let (buf_sync, buf_access) = scoped_buffer_copy_sync_access(raytracing);
    let mut barriers = [
        Buffer { sync: [0, 0], access: [0, 0], resource: std::ptr::null_mut(), offset: 0, size: u64::MAX },
        Buffer { sync: [0, 0], access: [0, 0], resource: std::ptr::null_mut(), offset: 0, size: u64::MAX },
    ];
    let mut n = 0usize;
    let src_raw = src.map(|r| r.as_raw());
    let dst_raw = dst.map(|r| r.as_raw());
    match (src_raw, dst_raw) {
        (Some(sr), Some(dr)) if sr == dr => {
            barriers[0] = Buffer {
                sync: [buf_sync, SYNC_COPY],
                access: [buf_access, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
                resource: sr,
                offset: 0,
                size: u64::MAX,
            };
            n = 1;
        }
        _ => {
            if let Some(sr) = src_raw {
                barriers[n] = Buffer {
                    sync: [buf_sync, SYNC_COPY],
                    access: [buf_access, ACCESS_COPY_SOURCE],
                    resource: sr,
                    offset: 0,
                    size: u64::MAX,
                };
                n += 1;
            }
            if let Some(dr) = dst_raw {
                barriers[n] = Buffer {
                    sync: [buf_sync, SYNC_COPY],
                    access: [buf_access, ACCESS_COPY_DEST],
                    resource: dr,
                    offset: 0,
                    size: u64::MAX,
                };
                n += 1;
            }
        }
    }
    (barriers, n)
}

/// Wave D.4: resource-scoped `D3D12_BUFFER_BARRIER` before a pure buffer-to-buffer
/// host card copy (`copy_owned`, `copy_from_shadow` `CopyBufferRegion`),
/// ordering only `src` (to `COPY_SOURCE`) and/or `dst` (to `COPY_DEST`) instead
/// of draining the entire GPU pipeline with `D3D12_GLOBAL_BARRIER`.
/// Callers that subsequently touch a texture (`CopyTextureRegion`) MUST use
/// [`buffer_and_texture_copy_before`] so open `RT/DSV -> COPY` texture splits close.
pub(crate) fn buffer_copy_before(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: Option<&ID3D12Resource>,
) {
    if !scoped_copy_barriers() {
        wait(list, Wait::BufferCopyBefore);
        return;
    }
    list.mark_gpu_barrier_work();
    let (barriers, n) = build_buffer_copy_before(src, dst, crate::rt::active());
    if n > 0 {
        if !loom::flush_with_buffers(list, &barriers[..n]) {
            loom::work(list);
            record_for_list(list, &[], &barriers[..n], &[]);
        }
    } else {
        loom::work(list);
    }
}

/// Fuses a pre-copy scoped buffer barrier with accompanying pre-copy texture
/// bracket barriers and any pending Loom barriers into a single `Barrier()` call
/// (`V5-A2`, e.g. owned-buffer `read_back` / `owned_footprint_source` `CopyTextureRegion`
/// in `crate::list`). Always closes open texture `SYNC_SPLIT`s even when `textures`
/// is empty (unlike [`buffer_copy_before`], which hoists splits across pure buffer copies).
pub(crate) fn buffer_and_texture_copy_before(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: Option<&ID3D12Resource>,
    textures: &[Texture],
) {
    if !scoped_copy_barriers() {
        wait(list, Wait::BufferCopyBefore);
        if !textures.is_empty() {
            record_textures7_for_list(list, textures);
        }
        return;
    }
    list.mark_gpu_barrier_work();
    let (barriers, n) = build_buffer_copy_before(src, dst, crate::rt::active());
    if !loom::flush_with_buffers_and_textures(list, &barriers[..n], textures) {
        loom::work(list);
        if n > 0 || !textures.is_empty() {
            record_for_list(list, &[], &barriers[..n], textures);
        }
    }
}

/// Wave D.4: resource-scoped `D3D12_BUFFER_BARRIER` after a host card copy,
/// publishing `dst` (`COPY_DEST -> buffer_access`) and releasing `src`
/// (`COPY_SOURCE -> buffer_access`) without stalling unrelated GPU passes.
pub(crate) fn buffer_copy_after(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: Option<&ID3D12Resource>,
) {
    if !scoped_copy_barriers() {
        wait(list, Wait::BufferCopyAfter);
        return;
    }
    list.mark_gpu_barrier_work();
    let (buf_sync, buf_access) = scoped_buffer_copy_sync_access(crate::rt::active());
    let mut barriers = [
        Buffer { sync: [0, 0], access: [0, 0], resource: std::ptr::null_mut(), offset: 0, size: u64::MAX },
        Buffer { sync: [0, 0], access: [0, 0], resource: std::ptr::null_mut(), offset: 0, size: u64::MAX },
    ];
    let mut n = 0usize;
    let src_raw = src.map(|r| r.as_raw());
    let dst_raw = dst.map(|r| r.as_raw());
    match (src_raw, dst_raw) {
        (Some(sr), Some(dr)) if sr == dr => {
            barriers[0] = Buffer {
                sync: [SYNC_COPY, buf_sync],
                access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, buf_access],
                resource: sr,
                offset: 0,
                size: u64::MAX,
            };
            n = 1;
        }
        _ => {
            if let Some(sr) = src_raw {
                barriers[n] = Buffer {
                    sync: [SYNC_COPY, buf_sync],
                    access: [ACCESS_COPY_SOURCE, buf_access],
                    resource: sr,
                    offset: 0,
                    size: u64::MAX,
                };
                n += 1;
            }
            if let Some(dr) = dst_raw {
                barriers[n] = Buffer {
                    sync: [SYNC_COPY, buf_sync],
                    access: [ACCESS_COPY_DEST, buf_access],
                    resource: dr,
                    offset: 0,
                    size: u64::MAX,
                };
                n += 1;
            }
        }
    }
    if n > 0 {
        if graph::on() && loom::on() {
            if let Some(r) = src {
                list.keep(r);
            }
            if let Some(r) = dst {
                list.keep(r);
            }
            if loom::push_buffers(list, &barriers[..n]) {
                return;
            }
        }
        loom::work(list);
        record_for_list(list, &[], &barriers[..n], &[]);
    } else {
        loom::work(list);
    }
}

/// Builds per-buffer Enhanced Buffer Barriers for `CS_DistanceWindowEmissivesCulling`
/// (`a1f6cdf8874960a9`, `V5-A2`) using the exact `Wait::WindowVisibility` sync/access pair.
fn build_window_visibility_buffers(
    resources: &[*mut core::ffi::c_void],
    raytracing: bool,
) -> ([Buffer; 8], usize) {
    let g = Wait::WindowVisibility.global_for(true, raytracing);
    let mut barriers = [Buffer {
        sync: [0, 0],
        access: [0, 0],
        resource: std::ptr::null_mut(),
        offset: 0,
        size: u64::MAX,
    }; 8];
    let mut n = 0usize;
    for &res in resources {
        if res.is_null() {
            continue;
        }
        if barriers[..n].iter().any(|b| b.resource == res) {
            continue;
        }
        if n >= barriers.len() {
            return (barriers, 0);
        }
        barriers[n] = Buffer {
            sync: g.sync,
            access: g.access,
            resource: res,
            offset: 0,
            size: u64::MAX,
        };
        n += 1;
    }
    (barriers, n)
}

/// Records resource-scoped `D3D12_BUFFER_BARRIER`s after
/// `CS_DistanceWindowEmissivesCulling` (`a1f6cdf8874960a9`, `V5-A2`) for the exact
/// culling output buffers kept alive on `list`, batching cleanly through Loom.
/// Fails closed to the global [`Wait::WindowVisibility`] barrier whenever
/// `LARP_SCOPED_COPY_BARRIER=0` or `resources` is empty / overflows 8 buffers.
pub(crate) fn window_visibility_buffers(list: &HostList, resources: &[*mut core::ffi::c_void]) {
    if !scoped_copy_barriers() || resources.is_empty() || resources.len() > 8 {
        wait(list, Wait::WindowVisibility);
        return;
    }
    let rt = crate::rt::active();
    let (barriers, n) = build_window_visibility_buffers(resources, rt);
    if n == 0 {
        wait(list, Wait::WindowVisibility);
        return;
    }
    #[cfg(feature = "diagnostics")]
    {
        let g = Wait::WindowVisibility.global_for(true, rt);
        list.note_op(|| format!("wait (ours, after the window visibility dispatch): {n} buffer(s) {}", g.text()));
        recorded(list, stats::SITE_WINDOW_VISIBILITY);
        crate::passes::by(stats::SITE_WINDOW_VISIBILITY);
    }
    list.mark_gpu_barrier_work();
    if loom::push_compute_buffers(list, &barriers[..n]) {
        return;
    }
    loom::work(list);
    record_for_list(list, &[], &barriers[..n], &[]);
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    let batch = copybatch::on();
    if batch
        && matches!(wait, Wait::BufferCopyBefore | Wait::TextureCopyBefore)
        && loom::copy_before(list)
    {
        #[cfg(feature = "diagnostics")]
        {
            list.note_op(|| format!("wait (ours, copy-batch joined): global {}", copybatch::BETWEEN.text()));
            recorded(list, wait.site());
            crate::passes::by(wait.site());
        }
        list.mark_gpu_barrier_work();
        copybatch::joined();
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        if is_compute && crate::queues::compute_queue() {
            let mut g = vec![copybatch::BETWEEN];
            record_in_place(list, true, &mut g, &mut Vec::new(), &mut Vec::new());
        } else {
            record_for_list(list, &[copybatch::BETWEEN], &[], &[]);
        }
        return;
    }
    let is_copy_after = batch && matches!(wait, Wait::BufferCopyAfter | Wait::TextureCopyAfter);
    let g = wait.global();
    if !is_copy_after
        && !wait.is_dump()
        && !matches!(wait, Wait::WindowVisibility | Wait::WindowMask | Wait::BlackwellDofAfter)
        && (barrier_flags() & BF_DEDUP_GLOBAL) != 0
        && !list.loom.has_pending_or_owed_or_rt()
        && list.last_global_barrier().is_some_and(|prev| graph::global_dominates(prev, g))
    {
        return;
    }
    if is_copy_after {
        loom::work(list);
    }
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), wait.global().text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
    }
    #[cfg(feature = "diagnostics")]
    crate::passes::by(wait.site());
    list.mark_gpu_barrier_work();
    list.set_stage_state(advance_stage_state_on_global(list.stage_state(), g));
    if is_copy_after && loom::hold_copy_after(list, g) {
        copybatch::held();
        return;
    }
    // Post-dispatch waits (`WindowVisibility`, `BlackwellDofAfter`) order the
    // preceding compute dispatch against future consumers rather than an
    // immediately following raw host copy: buffer them in Loom so they coalesce
    // with any subsequent title barrier and avoid prematurely draining unrelated
    // deferred `owed` / `SYNC_SPLIT` graphics waits between compute dispatches.
    if matches!(wait, Wait::WindowVisibility | Wait::WindowMask | Wait::BlackwellDofAfter) && loom::push_global(list, g) {
        return;
    }
    if !is_copy_after && loom::flush_with_global(list, g) {
        return;
    }
    if !is_copy_after {
        loom::work(list);
    }
    record_for_list(list, &[g], &[], &[]);
    list.set_last_global_barrier(g);
}

/// W8A-6 (`01-vodka 7e11294`) + W9A+-3 (`26-mandy d16e4e2c1`/`d45466954`):
/// Tightly scoped Enhanced Buffer Barriers around `HostList::card_constants_at` /
/// `card_constants_padded` copies (fixes missing falling rain streaks and NVIDIA
/// copy-source stale reads, including `SYNC_RAYTRACING` when RT is active on direct lists).
fn card_copy_barriers_before_with_rt(
    compute: bool,
    raytracing: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
    dst_was_readable: bool,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute {
        SYNC_COMPUTE_SHADING
    } else if raytracing {
        SYNC_ALL_SHADING | SYNC_RAYTRACING
    } else {
        SYNC_ALL_SHADING
    };
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [0, 0],
        access: [0, 0],
        resource: std::ptr::null_mut(),
        offset: 0,
        size: u64::MAX,
    }; 2];
    let mut count = 0;
    if dst_was_readable {
        barriers[count] = Buffer {
            sync: [dst_read_sync, SYNC_COPY],
            access: [ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE, ACCESS_COPY_DEST],
            resource: dst,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [writer_sync, SYNC_COPY],
            access: [writer_access, ACCESS_COPY_SOURCE],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

fn card_copy_barriers_after_with_rt(
    compute: bool,
    raytracing: bool,
    src: Option<*mut core::ffi::c_void>,
    dst: *mut core::ffi::c_void,
) -> ([Buffer; 2], usize) {
    let shader_sync = if compute {
        SYNC_COMPUTE_SHADING
    } else if raytracing {
        SYNC_ALL_SHADING | SYNC_RAYTRACING
    } else {
        SYNC_ALL_SHADING
    };
    let dst_read_sync = if compute { SYNC_COMPUTE_SHADING } else { SYNC_DRAW | SYNC_ALL_SHADING };
    let writer_sync = shader_sync | SYNC_CLEAR_UAV | SYNC_COPY;
    let writer_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut barriers = [Buffer {
        sync: [0, 0],
        access: [0, 0],
        resource: std::ptr::null_mut(),
        offset: 0,
        size: u64::MAX,
    }; 2];
    barriers[0] = Buffer {
        sync: [SYNC_COPY, dst_read_sync],
        access: [ACCESS_COPY_DEST, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE],
        resource: dst,
        offset: 0,
        size: u64::MAX,
    };
    let mut count = 1;
    if let Some(src) = src {
        barriers[count] = Buffer {
            sync: [SYNC_COPY, writer_sync],
            access: [ACCESS_COPY_SOURCE, writer_access],
            resource: src,
            offset: 0,
            size: u64::MAX,
        };
        count += 1;
    }
    (barriers, count)
}

pub(crate) fn card_copy_before(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
    dst_was_readable: bool,
) {
    use windows::core::Interface;
    list.loom.mark_rt_producers_dirty();
    let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
    let (barriers, count) = card_copy_barriers_before_with_rt(
        is_compute,
        !is_compute && crate::rt::active(),
        src.map(Interface::as_raw),
        dst.as_raw(),
        dst_was_readable,
    );
    if count > 0 {
        list.mark_gpu_barrier_work();
        record_for_list(list, &[], &barriers[..count], &[]);
    }
}

pub(crate) fn card_copy_after(
    list: &HostList,
    src: Option<&ID3D12Resource>,
    dst: &ID3D12Resource,
) {
    use windows::core::Interface;
    list.loom.mark_rt_producers_dirty();
    let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
    let (barriers, count) = card_copy_barriers_after_with_rt(
        is_compute,
        !is_compute && crate::rt::active(),
        src.map(Interface::as_raw),
        dst.as_raw(),
    );
    list.mark_gpu_barrier_work();
    record_for_list(list, &[], &barriers[..count], &[]);
}

/// What fills the slabs of a prelude's fed snapshots (`W17C-2`, `01-vodka #5258`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Capture {
    Copy,
    /// A compute scatter shader reads the sources as SRVs and writes the slabs as UAVs.
    Dispatch,
}

impl Capture {
    fn source(self, compute: bool, raytracing: bool, resource: *mut core::ffi::c_void) -> Buffer {
        let writer_sync = if compute {
            SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV | SYNC_COPY
        } else if raytracing {
            SYNC_ALL_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV | SYNC_COPY
        } else {
            SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY
        };
        let (sync_after, acc_after) = match self {
            Self::Copy => (SYNC_COPY, ACCESS_COPY_SOURCE),
            Self::Dispatch => (SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE),
        };
        Buffer {
            sync: [writer_sync, sync_after],
            access: [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, acc_after],
            resource,
            offset: 0,
            size: u64::MAX,
        }
    }

    fn destination(self, compute: bool, raytracing: bool, resource: *mut core::ffi::c_void) -> Buffer {
        let dst_read_sync = if compute {
            SYNC_COMPUTE_SHADING
        } else if raytracing {
            SYNC_DRAW | SYNC_ALL_SHADING | SYNC_RAYTRACING
        } else {
            SYNC_DRAW | SYNC_ALL_SHADING
        };
        let (sync_before, acc_before) = match self {
            Self::Copy => (SYNC_COPY, ACCESS_COPY_DEST),
            Self::Dispatch => (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS),
        };
        Buffer {
            sync: [sync_before, dst_read_sync],
            access: [acc_before, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE],
            resource,
            offset: 0,
            size: u64::MAX,
        }
    }
}

fn snapshot_barriers(
    by: Capture,
    compute: bool,
    raytracing: bool,
    sources: impl Iterator<Item = *mut core::ffi::c_void>,
    slabs: impl Iterator<Item = *mut core::ffi::c_void>,
) -> (Vec<Buffer>, Vec<Buffer>) {
    let mut before: Vec<Buffer> = Vec::new();
    // Private slabs start unwritten/unreadable in each prelude submission.
    // Distinct snapshot slices can share a source buffer, so deduplicate by raw pointer.
    let mut after: Vec<Buffer> = slabs
        .map(|dst| by.destination(compute, raytracing, dst))
        .collect();
    for src in sources {
        if !before.iter().any(|b| b.resource == src) {
            let barrier = by.source(compute, raytracing, src);
            before.push(barrier);
            after.push(Buffer {
                sync: [barrier.sync[1], barrier.sync[0]],
                access: [barrier.access[1], barrier.access[0]],
                resource: barrier.resource,
                offset: barrier.offset,
                size: barrier.size,
            });
        }
    }
    (before, after)
}

/// Brackets a prelude's disjoint fed-snapshot copies or scatter dispatches with
/// Enhanced Buffer Barriers (`ID3D12GraphicsCommandList7::Barrier` via [`record`]).
/// The read-only zero upload is never written and stays outside the source set.
pub(crate) fn fed_snapshots<'a>(
    list: &ID3D12GraphicsCommandList7,
    by: Capture,
    sources: impl Iterator<Item = &'a ID3D12Resource>,
    slabs: &[ID3D12Resource],
    work: impl FnOnce(),
) {
    use windows::core::Interface;
    // SAFETY: caller supplies an open graphics or compute prelude command list.
    let compute = unsafe { list.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE;
    let raytracing = !compute && crate::rt::active();
    let (before, after) = snapshot_barriers(
        by,
        compute,
        raytracing,
        sources.map(Interface::as_raw),
        slabs.iter().map(Interface::as_raw),
    );
    if !before.is_empty() {
        record(list, &[], &before, &[]);
    }
    work();
    if !after.is_empty() {
        record(list, &[], &after, &[]);
    }
}

/// W9A+-3 (`26-mandy d16e4e2c1`/`d45466954`): Resource-scoped Enhanced Buffer
/// Barriers ordering prior shader/raytracing/clear/copy writes before
/// `CopyBufferRegion` on `PreludeWork::Fills`, `copyback/readbacks`, and
/// `small_and_heap_send`/`small_send` readback/slab uploads. Replaces legacy
/// UAV barriers that left `16,384/16,384` stale reads on NVIDIA.
///
/// # Safety
/// `list7` must be open and every `ID3D12Resource` yielded by `resources` must
/// remain live through barrier recording and command-list execution.
pub(crate) unsafe fn card_copy_buffers_before_on<'a>(
    list7: &ID3D12GraphicsCommandList7,
    resources: impl IntoIterator<Item = &'a ID3D12Resource>,
) {
    let sync_before = if crate::rt::active() {
        SYNC_ALL_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV | SYNC_COPY
    } else {
        SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY
    };
    let mut seen: Vec<usize> = Vec::new();
    let mut barriers: Vec<Buffer> = Vec::new();
    for res in resources {
        let raw = res.as_raw();
        let key = raw as usize;
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        barriers.push(Buffer {
            sync: [sync_before, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST],
            resource: raw,
            offset: 0,
            size: u64::MAX,
        });
    }
    if !barriers.is_empty() {
        record(list7, &[], &barriers, &[]);
    }
}

/// Resource-scoped Enhanced Buffer Barriers ordering prior shader/raytracing,
/// clear-UAV, and copy writes (`ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST`)
/// before a host compute pass reading those buffers as SRV and/or UAV
/// (`03-gimzzy d58db1d` `#130` `WRITES_BEFORE_COMPUTE` semantics).
///
/// # Safety
/// `list7` must be open and every `ID3D12Resource` in `resources` must stay
/// live through barrier recording and command-list execution.
pub(crate) unsafe fn writes_before_compute_buffers(
    list7: &ID3D12GraphicsCommandList7,
    resources: &[&ID3D12Resource],
    is_compute: bool,
) {
    if resources.is_empty() {
        return;
    }
    let sync_before = if is_compute {
        SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV | SYNC_COPY
    } else if crate::rt::active() {
        SYNC_ALL_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV | SYNC_COPY
    } else {
        SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY
    };
    let barriers: Vec<Buffer> = resources
        .iter()
        .map(|&res| Buffer {
            sync: [sync_before, SYNC_COMPUTE_SHADING],
            access: [
                ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
                ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS,
            ],
            resource: res.as_raw(),
            offset: 0,
            size: u64::MAX,
        })
        .collect();
    record(list7, &[], &barriers, &[]);
}

/// [`card_copy_buffers_before_on`] for callers holding an `ID3D12GraphicsCommandList`.
/// Falls back to legacy `scoped_uav_barriers` only if `LARP_COPY_SOURCE_BARRIER=0`
/// or the list lacks `ID3D12GraphicsCommandList7`.
///
/// # Safety
/// Same safety invariants as [`card_copy_buffers_before_on`].
pub(crate) unsafe fn card_copy_buffers_before_on_cmd<'a>(
    list: &ID3D12GraphicsCommandList,
    resources: impl IntoIterator<Item = &'a ID3D12Resource>,
) {
    if !copy_source_barrier() {
        unsafe { crate::host::scoped_uav_barriers(list, resources) };
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => unsafe { card_copy_buffers_before_on(&list7, resources) },
        Err(e) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(%e, "barriers: layer list without ID3D12GraphicsCommandList7; falling back to legacy UAV barrier (said once)");
            });
            unsafe { crate::host::scoped_uav_barriers(list, resources) };
        }
    }
}

/// One `Barrier` call of the global barriers `globals`, buffer barriers
/// `buffers`, and texture barriers `textures` (not all empty), a group of
/// each kind there is.
fn record(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) {
    // SAFETY: plain query on an open command list (only reached by callers without
    // a pre-known `alloc_kind`; hot `title_groups` calls `record_in_place` directly).
    let is_compute = crate::queues::compute_queue()
        && unsafe { list7.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE;
    if is_compute {
        const INLINE: usize = 8;
        if globals.len() <= INLINE && buffers.len() <= INLINE && textures.len() <= INLINE {
            let mut g_buf = [std::mem::MaybeUninit::<Global>::uninit(); INLINE];
            let mut b_buf = [std::mem::MaybeUninit::<Buffer>::uninit(); INLINE];
            let mut t_buf = [std::mem::MaybeUninit::<Texture>::uninit(); INLINE];
            let mut gn = 0usize;
            for g in globals {
                if let Some(ng) = sanitize_compute_global(g) {
                    g_buf[gn].write(ng);
                    gn += 1;
                }
            }
            let mut bn = 0usize;
            for b in buffers {
                let (s0, a0) = compute_global_side(b.sync[0], b.access[0]);
                let (s1, a1) = compute_global_side(b.sync[1], b.access[1]);
                if s0 != SYNC_NONE || s1 != SYNC_NONE {
                    let mut nb = *b;
                    nb.sync = [s0, s1];
                    nb.access = [a0, a1];
                    b_buf[bn].write(nb);
                    bn += 1;
                }
            }
            let mut tn = 0usize;
            for t in textures {
                let (Some((s0, a0, l0)), Some((s1, a1, l1))) = (
                    compute_texture_side_with(t.sync[0], t.access[0], t.layout[0], false),
                    compute_texture_side_with(t.sync[1], t.access[1], t.layout[1], true),
                ) else {
                    crate::queues::guard(crate::queues::ILLEGAL_LAYOUT);
                    continue;
                };
                let mut nt = *t;
                nt.sync = [s0, s1];
                nt.access = [a0, a1];
                nt.layout = [l0, l1];
                t_buf[tn].write(nt);
                tn += 1;
            }
            if gn != 0 || bn != 0 || tn != 0 {
                // SAFETY: `g_buf[..gn]`, `b_buf[..bn]`, `t_buf[..tn]` are fully initialized above.
                let (gs, bs, ts) = unsafe {
                    (
                        std::slice::from_raw_parts(g_buf.as_ptr().cast::<Global>(), gn),
                        std::slice::from_raw_parts(b_buf.as_ptr().cast::<Buffer>(), bn),
                        std::slice::from_raw_parts(t_buf.as_ptr().cast::<Texture>(), tn),
                    )
                };
                record_plain(list7, gs, bs, ts);
            }
            return;
        }
        let mut g = globals.to_vec();
        let mut b = buffers.to_vec();
        let mut t = textures.to_vec();
        sanitize_compute_barriers(&mut g, &mut b, &mut t);
        if !g.is_empty() || !b.is_empty() || !t.is_empty() {
            record_plain(list7, &g, &b, &t);
        }
        return;
    }
    record_plain(list7, globals, buffers, textures);
}

fn sanitize_compute_global(g: &Global) -> Option<Global> {
    let (sb, ab) = compute_global_side(g.sync[0], g.access[0]);
    let (sa, aa) = compute_global_side(g.sync[1], g.access[1]);
    if sb == SYNC_NONE && sa == SYNC_NONE {
        return None;
    }
    // W10A-2: execution-only `[NO_ACCESS, NO_ACCESS]` global barriers remain valid on
    // compute queues when both surviving sync scopes are non-`NONE`.
    if ab == ACCESS_NO_ACCESS && aa == ACCESS_NO_ACCESS && sb != SYNC_NONE && sa != SYNC_NONE {
        return Some(Global { sync: [sb, sa], access: [ACCESS_NO_ACCESS; 2] });
    }
    // W8A-11 (`37-legend 64bbb11`): A global barrier cannot deactivate an individual
    // subresource with `ACCESS_NO_ACCESS`; preserve the surviving compute dependency
    // and conservatively widen only the missing scope with `[ACCESS_COMMON; 2]`.
    if ab == ACCESS_NO_ACCESS || aa == ACCESS_NO_ACCESS {
        let sync = [sb, sa].map(|s| if s == SYNC_NONE { SYNC_ALL } else { s });
        return Some(Global { sync, access: [ACCESS_COMMON; 2] });
    }
    Some(Global { sync: [sb, sa], access: [ab, aa] })
}

/// Sanitizes global/buffer/texture barriers in-place for a `COMPUTE` command list
/// without allocating temporary `Vec`s (`LARP_COMPUTE_QUEUE=compute`).
fn sanitize_compute_barriers(globals: &mut Vec<Global>, buffers: &mut Vec<Buffer>, textures: &mut Vec<Texture>) {
    globals.retain_mut(|g| {
        if let Some(ng) = sanitize_compute_global(g) {
            *g = ng;
            true
        } else {
            false
        }
    });
    buffers.retain_mut(|b| {
        let (s0, a0) = compute_global_side(b.sync[0], b.access[0]);
        let (s1, a1) = compute_global_side(b.sync[1], b.access[1]);
        if s0 == SYNC_NONE && s1 == SYNC_NONE {
            false
        } else {
            b.sync = [s0, s1];
            b.access = [a0, a1];
            true
        }
    });
    textures.retain_mut(|t| {
        let (Some((s0, a0, l0)), Some((s1, a1, l1))) = (
            compute_texture_side_with(t.sync[0], t.access[0], t.layout[0], false),
            compute_texture_side_with(t.sync[1], t.access[1], t.layout[1], true),
        ) else {
            crate::queues::guard(crate::queues::ILLEGAL_LAYOUT);
            return false;
        };
        t.sync = [s0, s1];
        t.access = [a0, a1];
        t.layout = [l0, l1];
        true
    });
}

/// Sanitizes global/buffer/texture barriers in-place (`sanitize_compute_barriers`
/// on compute lists + `repair_pairs` on textures) so both native `record_in_place`
/// and `V7-E1` POD barrier capture record identical D3D12-legal barrier structs.
pub(crate) fn sanitize_for_pod(
    is_compute: bool,
    globals: &mut Vec<Global>,
    buffers: &mut Vec<Buffer>,
    textures: &mut Vec<Texture>,
) {
    if is_compute && crate::queues::compute_queue() {
        sanitize_compute_barriers(globals, buffers, textures);
    }
    if !textures.is_empty() {
        repair_pairs(textures);
    }
}

fn record_plain_pod_or_com(
    list: &HostList,
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) {
    if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
        return;
    }
    record_plain_checked(&list.list7, globals, buffers, textures);
}

/// Emits sanitized Enhanced Barriers onto `list`.
pub(super) fn record_for_list(
    list: &HostList,
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) {
    let is_compute = list.alloc_kind() == crate::allocators::COMPUTE && crate::queues::compute_queue();
    let needs_tex_repair = textures.iter().any(|t| {
        !pair_legal(t.sync[0], t.access[0], t.layout[0])
            || !pair_legal(t.sync[1], t.access[1], t.layout[1])
    });
    if is_compute || needs_tex_repair {
        let mut g = globals.to_vec();
        let mut b = buffers.to_vec();
        let mut t = textures.to_vec();
        record_in_place(list, is_compute, &mut g, &mut b, &mut t);
        return;
    }
    if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
        return;
    }
    record_plain_pod_or_com(list, globals, buffers, textures);
}

/// Hot-path variant of [`record`] for `title_groups` and `loom`: avoids virtual COM
/// `list7.GetType()` (`~667+/f`) via `is_compute` (`list.alloc_kind() == COMPUTE`),
/// sanitizes the caller's reusable TLS scratch `Vec`s in-place with zero heap
/// allocations, and mirrors the exact emitted barriers into `list`'s POD stream.
fn record_in_place(
    list: &HostList,
    is_compute: bool,
    globals: &mut Vec<Global>,
    buffers: &mut Vec<Buffer>,
    textures: &mut Vec<Texture>,
) {
    sanitize_for_pod(is_compute, globals, buffers, textures);
    if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
        return;
    }
    record_plain_pod_or_com(list, globals, buffers, textures);
}

const COMPUTE_VALID_SYNC: u32 = D3D12_BARRIER_SYNC_ALL.0 as u32
    | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32
    | D3D12_BARRIER_SYNC_RAYTRACING.0 as u32
    | D3D12_BARRIER_SYNC_COPY.0 as u32
    | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 as u32
    | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0 as u32
    | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0 as u32
    | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
    | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32
    | D3D12_BARRIER_SYNC_SPLIT.0 as u32;

const COMPUTE_SHADING_SOURCES: u32 = D3D12_BARRIER_SYNC_VERTEX_SHADING.0 as u32
    | D3D12_BARRIER_SYNC_PIXEL_SHADING.0 as u32
    | D3D12_BARRIER_SYNC_ALL_SHADING.0 as u32
    | D3D12_BARRIER_SYNC_NON_PIXEL_SHADING.0 as u32;

const COMPUTE_VALID_ACCESS: u32 = D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0 as u32
    | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32
    | D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32
    | D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32
    | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 as u32
    | D3D12_BARRIER_ACCESS_PREDICATION.0 as u32
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32;

fn compute_sync(sync: u32) -> u32 {
    if sync == SYNC_NONE {
        return SYNC_NONE;
    }
    if sync & D3D12_BARRIER_SYNC_ALL.0 as u32 != 0 {
        // `SYNC_ALL` cannot be OR'd with any other bit.
        return D3D12_BARRIER_SYNC_ALL.0 as u32;
    }
    if sync & !COMPUTE_VALID_SYNC == 0 {
        return sync;
    }
    crate::queues::guard(crate::queues::WIDENED);
    if sync & D3D12_BARRIER_SYNC_DRAW.0 as u32 != 0 {
        return D3D12_BARRIER_SYNC_ALL.0 as u32;
    }
    let kept = sync & COMPUTE_VALID_SYNC;
    if sync & COMPUTE_SHADING_SOURCES != 0 {
        kept | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32
    } else {
        kept
    }
}

/// Paired `(sync, access)` sanitization for compute command lists: guarantees
/// `SYNC_NONE` always pairs with `ACCESS_NO_ACCESS`, and purely graphics-only
/// accesses never degrade to `0 == ACCESS_COMMON`.
fn compute_global_side(sync: u32, access: u32) -> (u32, u32) {
    let no_access = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    let common = D3D12_BARRIER_ACCESS_COMMON.0 as u32;
    let s = compute_sync(sync);
    if s == SYNC_NONE {
        return (SYNC_NONE, no_access);
    }
    if access == no_access || access == common {
        return (s, access);
    }
    let kept = access & COMPUTE_VALID_ACCESS;
    if kept != access {
        crate::queues::guard(crate::queues::WIDENED);
    }
    if kept == 0 {
        (SYNC_NONE, no_access)
    } else {
        (s, kept)
    }
}

fn compute_layout(layout: u32) -> Option<u32> {
    match layout {
        x if x == D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMMON.0 as u32
            || x == D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32
            || x == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32
            || x == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST.0 as u32 =>
        {
            Some(x)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON.0 as u32 => {
            Some(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON.0 as u32)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ.0 as u32 => {
            Some(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ.0 as u32)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32 => {
            Some(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE.0 as u32 => {
            Some(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0 as u32)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_SOURCE.0 as u32 => {
            Some(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE.0 as u32)
        }
        x if x == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COPY_DEST.0 as u32 => {
            Some(D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST.0 as u32)
        }
        _ => None,
    }
}

#[cfg(test)]
fn compute_texture_side(sync: u32, access: u32, layout: u32) -> Option<(u32, u32, u32)> {
    compute_texture_side_with(sync, access, layout, false)
}

fn compute_texture_side_with(
    sync: u32,
    access: u32,
    layout: u32,
    allow_none_undef: bool,
) -> Option<(u32, u32, u32)> {
    let no_access = D3D12_BARRIER_ACCESS_NO_ACCESS.0 as u32;
    let layout = compute_layout(layout)?;
    if layout == D3D12_BARRIER_LAYOUT_UNDEFINED.0 as u32 {
        let s = if allow_none_undef && sync == SYNC_NONE && access == no_access {
            SYNC_NONE
        } else {
            UNDEFINED_SYNC
        };
        return Some((s, no_access, layout));
    }
    let (s, a) = compute_global_side(sync, access);
    // Preserve `(SYNC_SPLIT, a)` split-barrier halves (`V3-4.4`): D3D12 split barriers
    // keep identical `(AccessBefore, AccessAfter, LayoutBefore, LayoutAfter)` on both halves.
    if s == SYNC_SPLIT {
        return Some((SYNC_SPLIT, a, layout));
    }
    if s == SYNC_NONE || a == no_access {
        return Some((SYNC_NONE, no_access, layout));
    }
    // W9A-7 (`20-tequila 28ca2f1`): D3D12 Enhanced Barriers forbid UAV access
    // in shared `LAYOUT_COMMON` on compute lists — UAV is only legal in
    // `LAYOUT_COMPUTE_QUEUE_COMMON`.
    if layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON.0 as u32 {
        return Some((s, a, layout));
    }
    let allowed = match layout {
        x if x == D3D12_BARRIER_LAYOUT_COMMON.0 as u32 => {
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32
                | D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32
                | D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32
        }
        x if x == D3D12_BARRIER_LAYOUT_GENERIC_READ.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_GENERIC_READ.0 as u32 =>
        {
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32 | D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32
        }
        x if x == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS.0 as u32 =>
        {
            D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32
        }
        x if x == D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE.0 as u32 =>
        {
            D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0 as u32
        }
        x if x == D3D12_BARRIER_LAYOUT_COPY_SOURCE.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_SOURCE.0 as u32 =>
        {
            D3D12_BARRIER_ACCESS_COPY_SOURCE.0 as u32
        }
        x if x == D3D12_BARRIER_LAYOUT_COPY_DEST.0 as u32
            || x == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COPY_DEST.0 as u32 =>
        {
            D3D12_BARRIER_ACCESS_COPY_DEST.0 as u32
        }
        _ => COMPUTE_VALID_ACCESS,
    };
    let a = if a == D3D12_BARRIER_ACCESS_COMMON.0 as u32 {
        allowed
    } else {
        a & allowed
    };
    if a == 0 {
        Some((SYNC_NONE, no_access, layout))
    } else {
        Some((s, a, layout))
    }
}

fn record_plain(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) {
    if globals.is_empty() && buffers.is_empty() && textures.is_empty() {
        return;
    }
    if textures.iter().any(|t| {
        !pair_legal(t.sync[0], t.access[0], t.layout[0])
            || !pair_legal(t.sync[1], t.access[1], t.layout[1])
    }) {
        let mut fixed = textures.to_vec();
        repair_pairs(&mut fixed);
        record_plain_checked(list7, globals, buffers, &fixed);
        return;
    }
    record_plain_checked(list7, globals, buffers, textures);
}

thread_local! {
    /// Monotonic counter bumped on this recording thread whenever a `Global` or
    /// `Buffer` Enhanced Barrier transitions a resource into a writable state
    /// (`UNORDERED_ACCESS | COPY_DEST | COMMON`), so `draw::Sent` can rebind active
    /// `DATA_STATIC_WHILE_SET_AT_EXECUTE` root CBVs (`id=1003`) without switching
    /// them to `DATA_VOLATILE` (which triggers NVIDIA `go_idle` WFI storms).
    static CBV_WRITE_BARRIER_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
pub(crate) fn cbv_write_barrier_epoch() -> u64 {
    CBV_WRITE_BARRIER_EPOCH.with(|c| c.get())
}

#[inline(always)]
pub(crate) fn note_cbv_write_barrier() {
    CBV_WRITE_BARRIER_EPOCH.with(|c| c.set(c.get().wrapping_add(1)));
}

#[inline(always)]
pub(crate) fn is_writable_barrier_access(a: u32) -> bool {
    a == ACCESS_COMMON
        || (a
            & (ACCESS_UNORDERED_ACCESS
                | ACCESS_COPY_DEST
                | ACCESS_RTAS_WRITE
                | ACCESS_RENDER_TARGET
                | ACCESS_DEPTH_STENCIL_WRITE
                | ACCESS_RESOLVE_DEST))
            != 0
}

fn record_plain_checked(
    list7: &ID3D12GraphicsCommandList7,
    globals: &[Global],
    buffers: &[Buffer],
    textures: &[Texture],
) {
    if globals
        .iter()
        .any(|g| is_writable_barrier_access(g.access[0]) || is_writable_barrier_access(g.access[1]))
        || buffers
            .iter()
            .any(|b| is_writable_barrier_access(b.access[0]) || is_writable_barrier_access(b.access[1]))
        || textures
            .iter()
            .any(|t| is_writable_barrier_access(t.access[0]) || is_writable_barrier_access(t.access[1]))
    {
        note_cbv_write_barrier();
    }
    let mut groups = [
        D3D12_BARRIER_GROUP::default(),
        D3D12_BARRIER_GROUP::default(),
        D3D12_BARRIER_GROUP::default(),
    ];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !buffers.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    if count == 0 {
        return;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout,
    // `Buffer` `D3D12_BUFFER_BARRIER`'s, and `Texture` `D3D12_TEXTURE_BARRIER`'s;
    // the barriers outlive the call and resources they borrow are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its buffer entries as global barriers (those
/// ordering execute-indirect widened for the clamp's read,
/// Tracked prior state of a texture on the currently open `HostList` before a
/// discard-clear barrier is recorded (`W9A+-2`, `57-larp-more-better`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PriorInList {
    Untouched,
    Uniform(u32, u32),
    Ambiguous,
}

/// Resolves whether prior barrier entries (iterated most-recent-first) on this
/// open `HostList` leave every subresource covered by `target_sub` in a single
/// concrete layout (`!= LAYOUT_UNDEFINED`) and combines their latest `SyncAfter`
/// scopes. Stops at the first `WHOLE` entry for O(1) resolution on the steady path.
pub(crate) fn resolve_in_list_range_state_rev(
    shape: [u32; 3],
    entries_rev: impl Iterator<Item = ([u32; 6], u32, u32)>,
    target_sub: [u32; 6],
) -> Option<Option<(u32, u32)>> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if total == 0 {
        return None;
    }
    let mut tail_rev = Vec::new();
    for (sub, layout, sync_after) in entries_rev {
        if sub[0] == ALL_SUBRESOURCES || total == 1 {
            if tail_rev.is_empty() {
                return Some((layout != LAYOUT_UNDEFINED).then_some((layout, sync_after)));
            }
            tail_rev.push((WHOLE, layout, sync_after));
            break;
        }
        tail_rev.push((sub, layout, sync_after));
    }
    if tail_rev.is_empty() {
        return None;
    }
    let mut uniform = None;
    let mut combined_sync_after = SYNC_NONE;
    for subresource in 0..total {
        if !subresource_in_range(shape, target_sub, subresource) {
            continue;
        }
        let Some(&(_, layout, sync_after)) = tail_rev
            .iter()
            .find(|&&(sub, _, _)| subresource_in_range(shape, sub, subresource))
            .filter(|&&(_, layout, _)| layout != LAYOUT_UNDEFINED)
        else {
            return Some(None);
        };
        match uniform {
            None => uniform = Some(layout),
            Some(prev) if prev == layout => {}
            Some(_) => return Some(None),
        }
        combined_sync_after = if sync_after & (SYNC_ALL | SYNC_SPLIT) != 0 || combined_sync_after == SYNC_ALL {
            SYNC_ALL
        } else {
            combined_sync_after | sync_after
        };
    }
    Some(uniform.map(|layout| (layout, combined_sync_after)))
}

/// Direct-queue-legal `(SyncBefore, AccessBefore)` for an S3 pre-clear barrier
/// transitioning from a tracked layout into `LAYOUT_RENDER_TARGET`. Returns
/// `None` for unsupported layouts (`COMPUTE_QUEUE_*`, `VIDEO_*`, `LAYOUT_UNDEFINED`),
/// forcing the safe `FLUSH_FOR_RT_CLEAR` fallback.
fn s3_prior_layout_sync_access(layout: u32) -> Option<(u32, u32)> {
    match layout {
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON => Some((SYNC_ALL, ACCESS_COMMON)),
        LAYOUT_RENDER_TARGET => Some((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET)),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS => {
            Some((SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS))
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE => Some((SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE)),
        LAYOUT_GENERIC_READ => Some((SYNC_ALL_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE)),
        LAYOUT_DIRECT_GENERIC_READ => Some((
            SYNC_ALL_SHADING | SYNC_COPY | SYNC_RESOLVE,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_RESOLVE_SOURCE,
        )),
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE => Some((SYNC_COPY, ACCESS_COPY_SOURCE)),
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST => Some((SYNC_COPY, ACCESS_COPY_DEST)),
        LAYOUT_RESOLVE_SOURCE => Some((SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE)),
        LAYOUT_RESOLVE_DEST => Some((SYNC_RESOLVE, ACCESS_RESOLVE_DEST)),
        LAYOUT_SHADING_RATE_SOURCE => Some((SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE)),
        _ => None,
    }
}

/// Returns `(SyncAfter, AccessAfter)` for the restore barrier emitted after an
/// injected `ClearRenderTargetView` or `CopyTextureRegion` (`W9A+-2`). When the
/// title's discard barrier had `SyncAfter == SYNC_NONE`, our injected write must
/// still synchronize against subsequent GPU work so shaders never race with
/// in-flight clear/copy writes.
#[inline]
const fn post_zero_after(sync_after: u32, access_after: u32) -> (u32, u32) {
    if sync_after == SYNC_NONE {
        (SYNC_ALL, ACCESS_COMMON)
    } else {
        (sync_after, access_after)
    }
}

/// Companion ROP-scoped global barrier emitted for S3 discard-clear picks that
/// enter from `LAYOUT_UNDEFINED` without a uniform prior in-list layout
/// (Blackwell GB202 / RTX 5090 L2 UAV/RT cache-flush fix, `57-larp-more-better`).
const FLUSH_FOR_RT_CLEAR: Global = Global {
    sync: [SYNC_ALL, SYNC_RENDER_TARGET],
    access: [ACCESS_COMMON, ACCESS_COMMON],
};

static RT_CLEAR_L2_FLUSH_EMITTED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static RT_CLEAR_L2_FLUSH_SUBSUMED: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
static RT_CLEAR_L2_FLUSH_LAST_LOG_MS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[cold]
#[inline(never)]
fn note_rt_clear_l2_flush(emitted: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let (emitted_total, subsumed_total) = if emitted {
        (
            RT_CLEAR_L2_FLUSH_EMITTED.fetch_add(1, Relaxed) + 1,
            RT_CLEAR_L2_FLUSH_SUBSUMED.load(Relaxed),
        )
    } else {
        (
            RT_CLEAR_L2_FLUSH_EMITTED.load(Relaxed),
            RT_CLEAR_L2_FLUSH_SUBSUMED.fetch_add(1, Relaxed) + 1,
        )
    };
    let now_ms = (crate::host::now_us() / 1_000).max(1);
    let prev_ms = RT_CLEAR_L2_FLUSH_LAST_LOG_MS.load(Relaxed);
    if (prev_ms == 0 || now_ms.saturating_sub(prev_ms) >= 30_000)
        && RT_CLEAR_L2_FLUSH_LAST_LOG_MS
            .compare_exchange(prev_ms, now_ms, Relaxed, Relaxed)
            .is_ok()
    {
        tracing::info!(
            emitted = emitted_total,
            subsumed = subsumed_total,
            l2_flush_enabled = s3_l2_flush_enabled(),
            "barriers: s3_rt_clear_l2_flush (FLUSH_FOR_RT_CLEAR)"
        );
    }
}

#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn rt_clear_l2_flush_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        RT_CLEAR_L2_FLUSH_EMITTED.load(Relaxed),
        RT_CLEAR_L2_FLUSH_SUBSUMED.load(Relaxed),
    )
}

fn ensure_rt_clear_flush(kept: &mut Vec<Global>) {
    if !kept.iter().any(|&g| global_subsumed_by(FLUSH_FOR_RT_CLEAR, g)) {
        kept.push(FLUSH_FOR_RT_CLEAR);
        note_rt_clear_l2_flush(true);
    } else {
        note_rt_clear_l2_flush(false);
    }
}

/// Which textures receive zero-initialization on `LAYOUT_UNDEFINED -> SRV/UAV + DISCARD`
/// (`LARP_DISCARD_ZERO`, default `auto`, `W9A+-2` / `57-larp-more-better`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DiscardZeroMode {
    Auto,
    Pooled,
    All,
    Off,
}

fn parse_discard_zero_mode(raw: Option<&str>) -> DiscardZeroMode {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("auto") => DiscardZeroMode::Auto,
        Some("pooled") => DiscardZeroMode::Pooled,
        Some("all") => DiscardZeroMode::All,
        Some("0" | "off" | "false" | "no") => DiscardZeroMode::Off,
        _ => DiscardZeroMode::Auto,
    }
}

pub(crate) fn discard_zero_mode() -> DiscardZeroMode {
    static MODE: std::sync::OnceLock<DiscardZeroMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_discard_zero_mode(std::env::var("LARP_DISCARD_ZERO").ok().as_deref());
        if mode != DiscardZeroMode::Auto {
            tracing::info!(?mode, "barriers: discard zeroing scope overridden (LARP_DISCARD_ZERO)");
        }
        mode
    })
}

fn parse_s3_fast_clear(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

#[inline]
fn is_blackwell_gpu(vendor: u32, device: u32) -> bool {
    vendor == crate::vendor::NVIDIA
        && crate::vendor::classify_nvidia_device(device) == crate::vendor::NvidiaArch::Blackwell
}

/// Decides whether the Blackwell GB202 companion ROP L2 flush (`FLUSH_FOR_RT_CLEAR`)
/// is active (`V4-B4`): default (`None` / `"auto"`) enables it only on NVIDIA
/// Blackwell (`GB20x`), explicit `1`/`on`/`true`/`yes`/`force` forces it on any GPU
/// (e.g. spoofed-vendor Wine), and `0`/`off`/`false`/`no`/`no_l2`/`no_l2_flush`
/// disables it (`no_l2` / `no_l2_flush` keeps S3 ROP fast-clear ON for clean Blackwell A/B).
fn s3_l2_flush_for_arch(raw: Option<&str>, is_blackwell: bool) -> bool {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false" | "no" | "no_l2" | "no_l2_flush") => false,
        Some("1" | "on" | "true" | "yes" | "force") => true,
        _ => is_blackwell,
    }
}

/// Runtime toggle for S3 ROP fast-clear (`ALLOW_RENDER_TARGET` promotion and
/// `KnownZero` birth elision, default ON on all GPUs; `0`/`off`/`false`/`no`
/// disables; `no_l2`/`no_l2_flush` keeps fast-clear ON while disabling only the
/// companion Blackwell GB202 L2 flush). The companion L2 flush (`FLUSH_FOR_RT_CLEAR`)
/// is gated separately by [`s3_l2_flush_enabled`].
pub(crate) fn s3_fast_clear_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let raw = std::env::var("LARP_S3_FAST_CLEAR").ok();
        let enabled = parse_s3_fast_clear(raw.as_deref());
        tracing::info!(
            enabled,
            mode = raw.as_deref().unwrap_or("auto"),
            "barriers: S3 ROP fast-clear + Blackwell L2 flush (LARP_S3_FAST_CLEAR)"
        );
        enabled
    })
}

/// Whether the Blackwell GB202 companion ROP L2 flush (`FLUSH_FOR_RT_CLEAR` and
/// `prior_in_list_states` lookup) runs on `LAYOUT_UNDEFINED` discard clears (`V4-B4`).
/// Defaults to `true` only on NVIDIA Blackwell (`GB20x`); explicit
/// `LARP_S3_FAST_CLEAR=1` overrides on non-Blackwell GPUs, and
/// `LARP_S3_FAST_CLEAR=no_l2` (alias `no_l2_flush`) disables only this flush
/// while keeping S3 fast-clear enabled for Blackwell A/B testing.
#[inline]
fn s3_l2_flush_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    static STATE: AtomicU8 = AtomicU8::new(0); // 0 = uninit, 1 = off, 2 = on
    match STATE.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    #[cold]
    #[inline(never)]
    fn init() -> (bool, bool, bool, bool) {
        let raw = std::env::var("LARP_S3_FAST_CLEAR").ok();
        let vendor = crate::vendor::vendor();
        let blackwell = is_blackwell_gpu(vendor, crate::vendor::device());
        let enabled = s3_l2_flush_for_arch(raw.as_deref(), blackwell);
        let explicit = raw
            .as_deref()
            .is_some_and(|v| !v.trim().is_empty() && !v.trim().eq_ignore_ascii_case("auto"));
        (enabled, blackwell, explicit, vendor != 0 || explicit)
    }
    let (enabled, blackwell, explicit, ready) = init();
    if ready
        && STATE
            .compare_exchange(0, if enabled { 2 } else { 1 }, Relaxed, Relaxed)
            .is_ok()
    {
        tracing::info!(
            enabled,
            blackwell,
            explicit,
            "barriers: S3 Blackwell GB202 L2 flush scope (LARP_S3_FAST_CLEAR)"
        );
    }
    enabled
}

#[cfg(any(test, feature = "diagnostics"))]
static KNOWN_ZERO_ELIDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_known_zero_elided() {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    #[cfg(any(test, feature = "diagnostics"))]
    KNOWN_ZERO_ELIDED.fetch_add(1, Relaxed);
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.load(Relaxed) && !SAID.swap(true, Relaxed) {
        tracing::info!("alias pool: KnownZero elided birth discard-zero on freshly committed texture (said once)");
    }
}

#[cfg(test)]
pub(crate) fn known_zero_elided_count() -> u64 {
    KNOWN_ZERO_ELIDED.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn should_zero_on_discard(
    mode: DiscardZeroMode,
    pooled: bool,
    in_alias_pool: bool,
    has_clear_color: bool,
    is_own: bool,
) -> bool {
    if is_own {
        return false;
    }
    match mode {
        DiscardZeroMode::Auto => pooled || (in_alias_pool && has_clear_color),
        DiscardZeroMode::Pooled => pooled,
        DiscardZeroMode::All => true,
        DiscardZeroMode::Off => false,
    }
}

/// Outlined cold path for aliased render-target clears & copy-zero preparation
/// so `title_groups` keeps its hot barrier loop compact in L1I (`W9A+-2` Blackwell
/// GB202 S3 ROP L2 flush + `post_zero_after` race fix).
#[cold]
#[inline(never)]
fn prepare_aliased_zeros(read: &mut Read, do_clears: bool, do_copies: bool, s3_enabled: bool) {
    const BARRIER_FLAG_DISCARD: u32 = 1;
    read.widened_sync.clear();
    if do_clears {
        let mut needs_rt_flush = false;
        for &(tex_idx, _, _) in &read.aliased_clears {
            let t = &mut read.textures[tex_idx];
            let prior = read
                .prior_in_list
                .iter()
                .find(|&&(ti, _)| ti == tex_idx)
                .map_or(PriorInList::Untouched, |&(_, p)| p);
            let s3_non_split = s3_enabled && t.sync[0] != SYNC_SPLIT && t.sync[1] != SYNC_SPLIT;
            let s3_entry = s3_non_split && t.layout[0] == LAYOUT_UNDEFINED;
            // GH #7: explicit-layout DISCARD transitions (`layout[0] != UNDEFINED`) keep
            // their prior `AccessBefore` when it is explicit, so `wait_for_the_memory`
            // suffices. If `AccessBefore` is `NO_ACCESS` (e.g. widened from `SYNC_NONE`),
            // `wait_for_the_memory` leaves it execution-only; still emit `FLUSH_FOR_RT_CLEAR`
            // on Blackwell before the injected `ClearRenderTargetView`.
            let s3_explicit_no_access =
                s3_non_split && t.layout[0] != LAYOUT_UNDEFINED && t.access[0] == ACCESS_NO_ACCESS;
            if t.layout[1] == LAYOUT_RENDER_TARGET {
                if s3_entry
                    && let PriorInList::Uniform(prior_layout, prior_sync_after) = prior
                    && let Some((layout_sync, access)) = s3_prior_layout_sync_access(prior_layout)
                {
                    let sync = if (t.sync[0] | prior_sync_after | layout_sync) & SYNC_ALL != 0
                        || prior_sync_after & SYNC_SPLIT != 0
                    {
                        SYNC_ALL
                    } else {
                        let mut scope = layout_sync | prior_sync_after | t.sync[0];
                        if scope & SYNC_ALL_SHADING != 0 {
                            scope &= !(SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING);
                        }
                        scope
                    };
                    t.sync[0] = sync;
                    t.access[0] = access;
                    t.layout[0] = prior_layout;
                    t.flags &= !BARRIER_FLAG_DISCARD;
                } else if s3_entry {
                    t.sync[0] = SYNC_ALL;
                    t.access[0] = ACCESS_NO_ACCESS;
                    needs_rt_flush = true;
                } else {
                    wait_for_the_memory(t);
                    if s3_explicit_no_access {
                        needs_rt_flush = true;
                    }
                }
                if t.sync[1] == SYNC_NONE {
                    t.sync[1] = SYNC_RENDER_TARGET;
                    t.access[1] = ACCESS_RENDER_TARGET;
                    read.widened_sync.push((tex_idx, SYNC_RENDER_TARGET));
                } else if t.access[1] == ACCESS_NO_ACCESS {
                    t.access[1] = ACCESS_RENDER_TARGET;
                }
            } else {
                let (after_sync, after_access) = post_zero_after(t.sync[1], t.access[1]);
                if after_sync != t.sync[1] {
                    read.widened_sync.push((tex_idx, after_sync));
                }
                read.post_clear_barriers.push(Texture {
                    sync: [SYNC_RENDER_TARGET, after_sync],
                    access: [ACCESS_RENDER_TARGET, after_access],
                    layout: [LAYOUT_RENDER_TARGET, t.layout[1]],
                    resource: t.resource,
                    sub: t.sub,
                    flags: 0,
                });
                if s3_entry
                    && let PriorInList::Uniform(prior_layout, prior_sync_after) = prior
                    && let Some((layout_sync, access)) = s3_prior_layout_sync_access(prior_layout)
                {
                    let sync = if (t.sync[0] | prior_sync_after | layout_sync) & SYNC_ALL != 0
                        || prior_sync_after & SYNC_SPLIT != 0
                    {
                        SYNC_ALL
                    } else {
                        let mut scope = layout_sync | prior_sync_after | t.sync[0];
                        if scope & SYNC_ALL_SHADING != 0 {
                            scope &= !(SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING);
                        }
                        scope
                    };
                    t.sync = [sync, SYNC_RENDER_TARGET];
                    t.access = [access, ACCESS_RENDER_TARGET];
                    t.layout = [prior_layout, LAYOUT_RENDER_TARGET];
                    t.flags &= !BARRIER_FLAG_DISCARD;
                } else {
                    if s3_entry {
                        t.sync[0] = SYNC_ALL;
                        t.access[0] = ACCESS_NO_ACCESS;
                        needs_rt_flush = true;
                    } else {
                        wait_for_the_memory(t);
                        if s3_explicit_no_access {
                            needs_rt_flush = true;
                        }
                    }
                    t.sync[1] = SYNC_RENDER_TARGET;
                    t.access[1] = ACCESS_RENDER_TARGET;
                    t.layout[1] = LAYOUT_RENDER_TARGET;
                }
            }
        }
        if needs_rt_flush {
            ensure_rt_clear_flush(&mut read.kept);
        }
    }
    if do_copies {
        let uav_clear_ok = uav_clearer().is_some();
        copied_batch_with_uav_into(
            &mut read.textures,
            &read.aliased_copies,
            &read.copies,
            &read.aliased_copy_poison,
            uav_clear_ok,
            &mut read.copy_zero_there,
            &mut read.copy_zero_back,
            &mut read.copy_zero_copies,
            &mut read.copy_zero_picked,
            &mut read.copy_zero_uav,
            &mut read.copy_zero_seen,
            &mut read.widened_sync,
        );
    }
}

/// Outlined cold pre-barrier side effects (`loom::work`, depth `twin_out` fusion, `twin_uavs`).
#[cold]
#[inline(never)]
fn apply_side_effects_before(list: &HostList, read: &mut Read, is_compute: bool) {
    loom::work(list);
    for (_, at, twin, sub) in read.twins.iter().filter(|t| !t.0) {
        use windows::core::Interface;
        let depth = &read.copies[*at];
        let depth_raw = depth.texture.as_raw();
        // Fuse `twin_out`'s trailing `DEPTH_STENCIL_WRITE -> COMMON` barrier directly into
        // the matching `COMMON -> target` barrier in `read.textures` when safe, avoiding a
        // double depth-pipeline flush (`V6-A6` rem: supports ranged `twin_depth_sub(*sub)`).
        let depth_sub = twin_depth_sub(*sub);
        let fuse_idx = (!read.textures.is_empty() && !is_compute).then(|| {
            let first = read.textures.iter().position(|t| t.resource == depth_raw)?;
            can_fuse_plane_pass(&read.textures, first, depth_sub).then_some(first)
        }).flatten();
        if list.twin_out(depth, twin, *sub, fuse_idx.is_some())
            && let Some(idx) = fuse_idx
        {
            let t = &mut read.textures[idx];
            t.sync[0] = SYNC_DEPTH_STENCIL;
            t.access[0] = ACCESS_DEPTH_STENCIL_WRITE;
            t.layout[0] = LAYOUT_DEPTH_STENCIL_WRITE;
        }
    }
    if !read.twin_uavs.is_empty() {
        list.twin_uavs(&read.twin_uavs);
    }
}

/// Exact backing + subresource identity for a discard clear/copy entry (`GH #7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClearSpan {
    /// Raw `ID3D12Resource` pointer (`0` = unknown).
    res_raw: u64,
    /// Subresource range inside `res_raw` (`discard_zero::committed_span`), so
    /// disjoint mips/slices of the same pooled texture still clear in parallel.
    sub_span: discard_zero::Span,
    /// Exact `(heap_raw, start, end)` byte range from `poolheap::span_of` for
    /// aliased textures (or `committed_span` for dedicated textures; `None` fails closed).
    backing_span: discard_zero::Span,
}

/// Namespace mask matching `discard_zero::pooled_span` (clears bit 63 reserved
/// for `COMMITTED_SPACE_BIT` so pooled heap addresses never collide with committed
/// resource pointers).
#[cfg(test)]
const POOLED_SPACE_MASK: u64 = !(1u64 << 63);

/// Scoped inter-run barrier separating physically overlapping aliased RT clears.
const BETWEEN_CLEARS: Global = Global {
    sync: [SYNC_RENDER_TARGET, SYNC_RENDER_TARGET],
    access: [ACCESS_RENDER_TARGET, ACCESS_RENDER_TARGET],
};

/// Scoped inter-run barrier separating physically overlapping aliased copy-zeroes
/// (valid on both direct and compute queues).
const BETWEEN_COPIES: Global = Global {
    sync: [SYNC_COPY, SYNC_COPY],
    access: [ACCESS_COPY_DEST, ACCESS_COPY_DEST],
};

/// Scoped inter-run barrier separating physically overlapping in-place UAV zero clears (`WL-S09`).
const BETWEEN_UAV_CLEARS: Global = Global {
    sync: [SYNC_CLEAR_UAV, SYNC_CLEAR_UAV],
    access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
};

/// Scoped inter-run barrier separating mixed `CopyZero` + in-place UAV zero clears (`WL-S09`).
const BETWEEN_COPIES_OR_UAV_CLEARS: Global = Global {
    sync: [SYNC_COPY | SYNC_CLEAR_UAV, SYNC_COPY | SYNC_CLEAR_UAV],
    access: [
        ACCESS_COPY_DEST | ACCESS_UNORDERED_ACCESS,
        ACCESS_COPY_DEST | ACCESS_UNORDERED_ACCESS,
    ],
};

#[inline]
const fn between_zero_clears(has_copy: bool, has_uav: bool) -> Global {
    match (has_copy, has_uav) {
        (true, true) => BETWEEN_COPIES_OR_UAV_CLEARS,
        (false, true) => BETWEEN_UAV_CLEARS,
        _ => BETWEEN_COPIES,
    }
}

/// Whether two discard clears/copies may touch overlapping backing bytes:
/// - Same host `ID3D12Resource`: compare subresource ranges (disjoint mips/slices run in parallel).
/// - Distinct resources (or unknown): compare exact backing heap spans (unknown `None` fails closed).
#[inline]
fn clears_overlap(a: ClearSpan, b: ClearSpan) -> bool {
    if a.res_raw != 0 && a.res_raw == b.res_raw {
        return discard_zero::meet(a.sub_span, b.sub_span);
    }
    discard_zero::meet(a.backing_span, b.backing_span)
}

fn exact_clear_span(host_tex: &crate::resource::HostTexture, sub: [u32; 6]) -> ClearSpan {
    use windows::core::Interface;
    let res_raw = host_tex.texture.as_raw() as u64;
    let (_, _, _, _, mips, slices) = host_tex.desc_meta();
    let sub_span = discard_zero::committed_span(res_raw, mips, slices, sub);
    let backing_span = discard_zero::resource_span(host_tex, sub);
    ClearSpan { res_raw, sub_span, backing_span }
}

/// Outlined cold post-barrier side effects (aliased RT clears, zero copies, twin aliases/in).
#[cold]
#[inline(never)]
fn apply_side_effects_after(
    list: &HostList,
    read: &mut Read,
    is_compute: bool,
    do_clears: bool,
    invalidates_twin: bool,
) {
    if invalidates_twin && !read.twins.is_empty() {
        list.invalidate_twin_contents();
    }
    if do_clears {
        // GH #7: partition multi-clear batches by exact `poolheap::span_of`
        // `(heap, start, end)` placement ranges (0 COM calls). Disjoint textures
        // sharing a 128 MiB alias-pool slab stay in one parallel run (0 barriers),
        // while physically overlapping aliases serialize behind a scoped
        // `SYNC_RENDER_TARGET -> SYNC_RENDER_TARGET` barrier.
        let has_poison = !read.aliased_clear_poison.is_empty();
        let n = read.aliased_clears.len();
        if n <= 1 {
            for (idx, &(_, at, sub)) in read.aliased_clears.iter().enumerate() {
                let poison = has_poison && read.aliased_clear_poison.get(idx).copied().unwrap_or(false);
                clear_aliased_rt(list, &read.copies[at], sub, poison);
            }
            if n == 1 {
                discard_zero::note_batch(1, 1);
            }
        } else {
            read.clear_spans.clear();
            read.clear_spans.extend(
                read.aliased_clears
                    .iter()
                    .map(|&(_, at, sub)| exact_clear_span(&read.copies[at], sub)),
            );
            let spans = &read.clear_spans;
            discard_zero::runs_apart_into(n, |j, k| clears_overlap(spans[j], spans[k]), &mut read.clear_runs);
            discard_zero::note_batch(n, read.clear_runs.len());
            for (run_idx, run) in read.clear_runs.iter().enumerate() {
                if run_idx > 0 {
                    record_for_list(list, &[BETWEEN_CLEARS], &[], &[]);
                }
                for idx in run.clone() {
                    let (_, at, sub) = read.aliased_clears[idx];
                    let poison = has_poison && read.aliased_clear_poison.get(idx).copied().unwrap_or(false);
                    clear_aliased_rt(list, &read.copies[at], sub, poison);
                }
            }
        }
        if !read.post_clear_barriers.is_empty() {
            record_in_place(list, is_compute, &mut Vec::new(), &mut Vec::new(), &mut read.post_clear_barriers);
        }
    }
    if !read.birth_discards.is_empty() {
        for &(at, sub) in &read.birth_discards {
            let host_tex = &read.copies[at];
            let tex_raw = host_tex.texture.as_raw();
            if !birth_discard_still_legal(tex_raw, sub, &read.textures, &read.post_clear_barriers) {
                continue;
            }
            let (_, _, raw_dim, _, total_mips, total_slices) = host_tex.desc_meta();
            let _ = (raw_dim, total_mips, total_slices);
            discard_resource_sub(&list.list, host_tex, sub);
        }
    }
    if !read.copy_zero_there.is_empty() {
        let has_uav = read.copy_zero_uav.iter().any(Option::is_some);
        let has_copy = read.copy_zero_uav.len() < read.copy_zero_there.len()
            || read.copy_zero_uav.iter().any(Option::is_none);
        let zeros = if has_copy { zero_texels() } else { None };
        if has_uav || zeros.is_some() {
            let has_poison = !read.aliased_copy_poison.is_empty();
            record_in_place(list, is_compute, &mut Vec::new(), &mut Vec::new(), &mut read.copy_zero_there);
            let n = read.copy_zero_there.len();
            let mut uav_heap_bound = false;
            let mut any_uav_cleared = false;
            if n == 1 {
                let at = read.copy_zero_copies[0];
                if let Some(kind) = read.copy_zero_uav.first().copied().flatten() {
                    if clear_uav_zero_on(
                        &list.list,
                        &read.copies[at],
                        read.copy_zero_there[0].sub,
                        kind,
                        true,
                    ) {
                        any_uav_cleared = true;
                    }
                } else if let Some(zeros) = zeros {
                    let poison = has_poison
                        && read
                            .copy_zero_picked
                            .first()
                            .and_then(|&p| read.aliased_copy_poison.get(p).copied())
                            .unwrap_or(false);
                    let src = if poison { poison_texels().unwrap_or(zeros) } else { zeros };
                    copy_zeros(list, &read.copies[at], read.copy_zero_there[0].sub, src);
                }
                discard_zero::note_batch(1, 1);
            } else {
                read.clear_spans.clear();
                read.clear_spans.extend(
                    read.copy_zero_there
                        .iter()
                        .zip(&read.copy_zero_copies)
                        .map(|(t, &at)| exact_clear_span(&read.copies[at], t.sub)),
                );
                let spans = &read.clear_spans;
                discard_zero::runs_apart_into(n, |j, k| clears_overlap(spans[j], spans[k]), &mut read.clear_runs);
                discard_zero::note_batch(n, read.clear_runs.len());
                let between = between_zero_clears(has_copy, has_uav);
                for (run_idx, run) in read.clear_runs.iter().enumerate() {
                    if run_idx > 0 {
                        record_for_list(list, &[between], &[], &[]);
                    }
                    for idx in run.clone() {
                        let at = read.copy_zero_copies[idx];
                        if let Some(kind) = read.copy_zero_uav.get(idx).copied().flatten() {
                            if clear_uav_zero_on(
                                &list.list,
                                &read.copies[at],
                                read.copy_zero_there[idx].sub,
                                kind,
                                !uav_heap_bound,
                            ) {
                                uav_heap_bound = true;
                                any_uav_cleared = true;
                            }
                        } else if let Some(zeros) = zeros {
                            let poison = has_poison
                                && read
                                    .copy_zero_picked
                                    .get(idx)
                                    .and_then(|&p| read.aliased_copy_poison.get(p).copied())
                                    .unwrap_or(false);
                            let src = if poison { poison_texels().unwrap_or(zeros) } else { zeros };
                            copy_zeros(list, &read.copies[at], read.copy_zero_there[idx].sub, src);
                        }
                    }
                }
            }
            if any_uav_cleared {
                // `SetDescriptorHeaps` clobbered the title's bound heap; force full rebind
                // (preserving `heaps_only_lost()` semantics) before the next draw/dispatch.
                list.mark_heaps_and_compute_lost();
            }
            record_in_place(list, is_compute, &mut Vec::new(), &mut Vec::new(), &mut read.copy_zero_back);
        }
    }
    if !read.twin_aliases.is_empty() {
        list.twin_aliases(&read.twin_aliases);
    }
    for (_, at, twin, sub) in read.twins.iter().filter(|t| t.0) {
        list.twin_in(&read.copies[*at], twin, *sub);
    }
    if !read.post_clear_barriers.is_empty() {
        read.post_clear_barriers.clear();
    }
    if !read.clear_spans.is_empty() {
        read.clear_spans.clear();
        read.clear_runs.clear();
    }
    if !read.copy_zero_there.is_empty() {
        read.copy_zero_there.clear();
        read.copy_zero_back.clear();
        read.copy_zero_copies.clear();
        read.copy_zero_picked.clear();
        read.copy_zero_uav.clear();
    }
}

/// Promotes `globals` to [`FULL`] when a single `Barrier` call contains any
/// entry with no access named (`weak`) alongside any global or buffer entry
/// targeting `SYNC_ALL | SYNC_COPY | SYNC_EXECUTE_INDIRECT` (`late`)
/// (`02-larpcity fe1e73a58`, `#1501`, GPL-3.0-or-later).
///
/// On NVIDIA drivers, neither a copy nor an indirect fetch waits behind a
/// barrier that names `[ACCESS_COMMON, ACCESS_COMMON]` (or `ACCESS_COMMON`
/// after alone ahead of `SYNC_COPY` without `SYNC_ALL`), and a weak entry in
/// the same call can strip a copy's wait from its siblings. Texture-only
/// entries targeting `SYNC_COPY` do not set `late` (only globals and buffers
/// do). Unpaired `SYNC_SPLIT` half-barriers in `globals` are preserved
/// alongside `FULL`, matching [`Read::coalesce_globals`] (`60-vodka-rdna 0bedec2`).
fn full_ahead_of_copies(globals: &mut Vec<Global>, buffers: &[Buffer], textures: &[Texture]) {
    const LATE: u32 = SYNC_ALL | SYNC_COPY | SYNC_EXECUTE_INDIRECT;
    if globals.first() == Some(&FULL)
        && globals[1..]
            .iter()
            .all(|g| (g.sync[0] | g.sync[1]) & SYNC_SPLIT != 0)
    {
        return;
    }
    let mut weak = textures.iter().any(|t| t.access == FULL.access);
    let mut late = false;
    for (sync, access) in globals
        .iter()
        .map(|g| (g.sync, g.access))
        .chain(buffers.iter().map(|b| (b.sync, b.access)))
    {
        let to_a_copy = sync[1] & (SYNC_ALL | SYNC_COPY) == SYNC_COPY;
        weak |= access == FULL.access || (access[1] == ACCESS_COMMON && to_a_copy);
        late |= sync[1] & LATE != 0;
        if weak && late {
            break;
        }
    }
    if weak && late {
        globals.retain(|g| (g.sync[0] | g.sync[1]) & SYNC_SPLIT != 0);
        globals.insert(0, FULL);
    }
}

/// Whether the host command list ends [`title_groups`] immediately after a
/// full global barrier (`W12C-10b`, `02-larpcity 8b7cb1b5c` `#211`, GPL-3.0-or-later).
///
/// Only a truly command-empty batch (no barriers, no post-barrier zeros, no
/// `twin_out` before, and no `twin_in` after) preserves a prior `after_full`.
/// A non-empty batch leaves the list after a full barrier only when it records
/// solely `[FULL]` with no buffer/texture barriers, no trailing aliased zeros,
/// and no trailing `twin_in` pass (a preceding `twin_out` runs before the
/// barrier and is covered by it).
fn after_full_state(
    after_full: bool,
    kept: &[Global],
    has_buffers_or_textures: bool,
    has_post_zeros: bool,
    twins: impl IntoIterator<Item = bool>,
) -> bool {
    let (mut has_twin_out, mut has_twin_in) = (false, false);
    for is_in in twins {
        if is_in {
            has_twin_in = true;
        } else {
            has_twin_out = true;
        }
    }
    if kept.is_empty() && !has_buffers_or_textures && !has_post_zeros {
        after_full && !has_twin_out && !has_twin_in
    } else {
        !has_buffers_or_textures && !has_post_zeros && kept == [FULL] && !has_twin_in
    }
}

static TITLE_GROUPS_FAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TITLE_GROUPS_COLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TITLE_GROUPS_LOG_BUCKET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cold]
#[inline(never)]
fn flush_title_groups_stats(fast: u64, cold: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let total_fast = TITLE_GROUPS_FAST.fetch_add(fast, Relaxed) + fast;
    let total_cold = TITLE_GROUPS_COLD.fetch_add(cold, Relaxed) + cold;
    let total = total_fast + total_cold;
    if total == 0 {
        return;
    }
    let bucket = u64::BITS - total.leading_zeros();
    if bucket > TITLE_GROUPS_LOG_BUCKET.fetch_max(bucket, Relaxed)
        || (cold != 0 && total_cold == cold)
    {
        tracing::info!(
            fast = total_fast,
            cold = total_cold,
            "barriers: title_groups outlined split active"
        );
    }
}

/// TLS-batched Stage 0 power-of-two counter tracking straight-line hot vs
/// outlined-cold `title_groups` calls (zero atomics per call; flushes every 1024).
#[inline(always)]
fn note_title_groups(hit_cold: bool) {
    use std::cell::Cell;
    thread_local! {
        static TLS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    }
    TLS.with(|cell| {
        let (f, c) = cell.get();
        let f = f + u64::from(!hit_cold);
        let c = c + u64::from(hit_cold);
        if ((f + c) & 1023) == 0 {
            cell.set((0, 0));
            flush_title_groups_stats(f, c);
        } else {
            cell.set((f, c));
        }
    });
}

#[cold]
#[inline(never)]
fn note_pure_global_acquires_cold(list: &HostList, acquires: &[(usize, u32, u32)]) {
    let (stage_gen, cs_ep, gfx_r_ep, gfx_u_ep) = list.barrier_epochs();
    list.with_barrier_tracker(|tracker| {
        tracker.note_buffer_acquires(acquires, stage_gen, cs_ep, gfx_r_ep, gfx_u_ep);
    });
}

#[cold]
#[inline(never)]
fn title_groups_rt_drain_global_cold(list: &HostList, read: &mut Read) {
    let prev_st = list.stage_state();
    if (prev_st & STAGE_RAYTRACING) != 0 {
        widen_batch_for_raytracing(&mut read.kept, &mut [], &mut [], prev_st);
        if read.kept.iter().any(|g| global_drains_raytracing_to_all(*g)) {
            list.set_stage_state(prev_st & !STAGE_RAYTRACING);
        }
    }
}

#[cold]
#[inline(never)]
fn title_groups_rt_drain_cold(list: &HostList, read: &mut Read) {
    let prev_st = list.stage_state();
    if (prev_st & STAGE_RAYTRACING) != 0 {
        widen_batch_for_raytracing(&mut read.kept, &mut read.buffers, &mut read.textures, prev_st);
        if read.kept.iter().any(|g| global_drains_raytracing_to_all(*g)) {
            list.set_stage_state(prev_st & !STAGE_RAYTRACING);
        }
    }
}

/// `HostList::twin_out`/`twin_in`, `twin_aliases`, and `twin_uavs` handle POD
/// capture (or internal prefix materialization on rare native-only sub-cases)
/// inside `host.rs`, so `barriers.rs` no longer pre-emptively poisons lists with
/// `PodFallbackReason::TexBarrier`.
#[inline]
const fn side_effect_pod_fallback_mask(
    _has_twins: bool,
    _has_twin_aliases: bool,
    _has_twin_uavs: bool,
) -> u8 {
    0
}

#[cold]
#[inline(never)]
fn mark_side_effect_pod_cold(list: &HostList, unrecorded_mask: u8) {
    let _ = unrecorded_mask;
    list.mark_gpu_barrier_work();
}

#[cold]
#[inline(never)]
fn title_groups_pre_state_cold(
    list: &HostList,
    read: &mut Read,
    is_compute: bool,
) -> (bool, bool, bool) {
    let (do_clears, do_copies) = if !is_compute {
        (!read.aliased_clears.is_empty(), !read.aliased_copies.is_empty())
    } else {
        (false, false)
    };
    let s3_l2_flush = do_clears & s3_l2_flush_enabled();
    if s3_l2_flush {
        list.prior_in_list_states(
            &read.copies,
            &read.textures,
            &read.aliased_clears,
            &mut read.prior_in_list,
        );
    } else if !read.prior_in_list.is_empty() {
        read.prior_in_list.clear();
    }
    (do_clears, do_copies, s3_l2_flush)
}

#[cold]
#[inline(never)]
fn title_groups_collect_spans_cold(read: &mut Read, need_split_spans: bool) {
    use windows::core::Interface;
    read.tex_res_spans.reserve(read.copies.len());
    for c in &read.copies {
        read.tex_res_spans.push((
            c.texture.as_raw() as usize,
            discard_zero::fast_resource_backing_span(c),
        ));
    }
    if need_split_spans {
        graph::note_resource_spans(&read.tex_res_spans);
    }
}

#[cold]
#[inline(never)]
fn title_groups_post_state_cold(
    list: &HostList,
    read: &mut Read,
    do_clears: bool,
    do_copies: bool,
    s3_l2_flush: bool,
) {
    read.post_clear_barriers.clear();
    if !read.copy_zero_there.is_empty() {
        read.copy_zero_there.clear();
        read.copy_zero_back.clear();
        read.copy_zero_copies.clear();
        read.copy_zero_picked.clear();
        read.copy_zero_uav.clear();
    }
    if do_clears | do_copies {
        prepare_aliased_zeros(read, do_clears, do_copies, s3_l2_flush);
        if !read.widened_sync.is_empty() {
            list.widen_stated_entry_sync(&read.stated_entry_indices, &read.widened_sync);
        }
    }
}

#[cold]
#[inline(never)]
fn title_groups_cold_holds_cold(list: &HostList, read: &Read) {
    if !read.buffer_copies.is_empty() {
        list.hold_copies(&read.buffer_copies);
    }
}

#[cold]
#[inline(never)]
fn title_groups_cold_forget_cold(list: &HostList, read: &Read) {
    if !read.forget.is_empty() {
        for &at in &read.forget {
            list.twin_forget(Some(&read.copies[at]));
        }
    }
}

#[cold]
#[inline(never)]
fn observe_pending_discards_cold(list: &HostList, read: &Read) {
    graph::observe_discard_barriers_on(list, &read.textures, &read.tex_res_spans);
}

#[cold]
#[inline(never)]
fn note_discard_acqs_cold(list: &HostList, acqs: &[graph::PendingDiscard]) {
    if !acqs.is_empty() {
        graph::note_discard_acquisitions_on(list, acqs);
    }
}

/// [`Read::widen`]) and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    list.leave_mesh_pipeline();
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        let bflags = barrier_flags();
        let after_full = loom::is_after_full_barrier(list);
        read_into_with_full(Some(list), count, groups, read, bflags, after_full);
        let mut hit_cold = false;
        // Fast path for pure-global barrier calls: collapses hot + cold empty checks
        // into one bitwise-OR using `read.has_cold` (keeps all 7 cold `Vec`s untouched).
        let non_global_len = read.buffers.len()
            | read.textures.len()
            | read.copies.len()
            | usize::from(read.has_cold | read.invalidates_twin);
        if non_global_len == 0 {
            if !read.buf_acquires.is_empty()
                && (bflags & BF_EXACT_BARRIER_SYNC) != 0
                && list.alloc_kind() != crate::allocators::COMPUTE
            {
                hit_cold = true;
                note_pure_global_acquires_cold(list, &read.buf_acquires);
            }
            if !read.kept.is_empty() {
                if (bflags & BF_SCOPED_INDIRECT_WIDEN) == 0 {
                    read.widen();
                }
                read.host_access();
                if read.kept.len() > 1 {
                    if graph::on() {
                        graph::optimize_globals(&mut read.kept);
                    } else {
                        read.coalesce_globals();
                    }
                }
                full_ahead_of_copies(&mut read.kept, &read.buffers, &read.textures);
                if (bflags & BF_NARROW) != 0 {
                    let prev_st = list.stage_state();
                    let mut st = prev_st;
                    if (st & STAGE_ALL) != STAGE_ALL {
                        for g in &mut read.kept {
                            narrow_sync_before_in_place(g, st);
                        }
                    }
                    if (st & STAGE_RAYTRACING) != 0 {
                        hit_cold = true;
                        widen_batch_for_raytracing(&mut read.kept, &mut [], &mut [], st);
                    }
                    for g in &read.kept {
                        st = advance_stage_state_on_global(st, *g);
                    }
                    if st != prev_st {
                        list.set_stage_state(st);
                    }
                } else {
                    hit_cold = true;
                    title_groups_rt_drain_global_cold(list, read);
                }
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                let recorded = if read.kept.is_empty() {
                    "nothing recorded".to_owned()
                } else {
                    format!(
                        "one Barrier call of {} global, 0 buffer and 0 texture barriers (0 twins given their depth textures, 0 depth textures their twins)",
                        read.kept.len(),
                    )
                };
                describe(count, groups, read, &recorded)
            });
            #[cfg(feature = "diagnostics")]
            stated(list, read);
            if (bflags & BF_DEDUP_GLOBAL) != 0 && !read.kept.is_empty() {
                if let Some(prev) = list.last_global_barrier() {
                    read.kept.retain(|&g| !global_subsumed_by(g, prev));
                }
            }
            #[cfg(feature = "diagnostics")]
            stats::elisions(read.covered_reads, read.split_begins, read.kept.is_empty());
            if !read.kept.is_empty() {
                #[cfg(feature = "diagnostics")]
                crate::passes::by(stats::SITE_TITLE);
                list.note_barriers(&read.kept, &read.buffers, &read.textures);
                let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
                if !loom::title(list, &mut read.kept, &mut read.buffers, &mut read.textures, false) {
                    if graph::on() && read.kept.len() > 1 {
                        graph::optimize_batch_for(
                            &mut read.kept,
                            &mut read.buffers,
                            &mut read.textures,
                            false,
                            is_compute,
                        );
                    }
                    if !read.kept.is_empty() {
                        {
                            let _zr = larp_tracy::zone_fine!("barrier: d3d12_record");
                            record_in_place(list, is_compute, &mut read.kept, &mut read.buffers, &mut read.textures);
                        }
                        if read.kept.len() == 1 {
                            list.set_last_global_barrier(read.kept[0]);
                        }
                    }
                }
                #[cfg(feature = "diagnostics")]
                recorded(list, stats::SITE_TITLE);
            }
            let full_after = after_full_state(after_full, &read.kept, false, false, []);
            if full_after {
                list.set_last_global_barrier(FULL);
                list.loom.set_after_full(true);
            } else {
                list.loom.set_after_full(false);
            }
            note_title_groups(hit_cold);
            return read.orders_indirect;
        }
        if (bflags & BF_SCOPED_INDIRECT_WIDEN) == 0 && (!read.kept.is_empty() || !read.buffers.is_empty()) {
            read.widen();
        }
        if !read.kept.is_empty() {
            read.host_access();
            if read.kept.len() > 1 {
                if graph::on() {
                    graph::optimize_globals(&mut read.kept);
                } else {
                    read.coalesce_globals();
                }
            }
        }
        let is_compute = list.alloc_kind() == crate::allocators::COMPUTE;
        let (do_clears, do_copies, s3_l2_flush) = if read.has_cold {
            hit_cold = true;
            title_groups_pre_state_cold(list, read, is_compute)
        } else {
            (false, false, false)
        };
        let do_zeros = do_clears | do_copies;
        let graph_on = graph::on();
        let need_split_spans = graph_on && graph::render_graph_split_on();
        if !read.textures.is_empty() && (need_split_spans || list.has_pending_discards()) {
            title_groups_collect_spans_cold(read, need_split_spans);
        }
        if !read.textures.is_empty() {
            let _zst = larp_tracy::zone_fine!("barrier: stated_batch");
            if ((!read.has_cold)
                || (read.twins.len() | read.forget.len() | read.birth_discards.len()) == 0)
                & (!do_zeros)
                & (read.textures.len() == read.copies.len())
            {
                list.stated_batch_owned(&mut read.copies, &read.textures, &read.says);
            } else {
                list.stated_batch(
                    &read.copies,
                    &read.textures,
                    &read.says,
                    do_zeros.then_some(&mut read.stated_entry_indices),
                );
            }
        }
        let invalidates_twin = read.invalidates_twin;
        if invalidates_twin {
            list.invalidate_twin_contents();
        }
        if read.has_cold {
            title_groups_post_state_cold(list, read, do_clears, do_copies, s3_l2_flush);
        }
        // Narrow concrete single-purpose (and explicit-access `*GENERIC_READ`) texture barriers
        // BEFORE `tracker.process_textures` and `deep::refine_textures` while `read.tex_no_elide`
        // indices strictly match `read.textures`.
        if !read.textures.is_empty() && graph_on {
            let has_twins = read.has_cold && !read.twins.is_empty();
            let discard_blocked = read.tex_twin_mask | read.tex_aliased_zero_mask;
            let discard_blocked_hi = read.tex_twin_hi | read.tex_aliased_zero_hi;
            let rt_dsv_blocked = if has_twins { discard_blocked } else { read.tex_aliased_zero_mask };
            let rt_dsv_blocked_hi = if has_twins { discard_blocked_hi } else { read.tex_aliased_zero_hi };
            graph::narrow_textures_masked(
                &mut read.textures,
                &read.tex_no_elide,
                true,
                discard_blocked,
                discard_blocked_hi,
                rt_dsv_blocked,
                rt_dsv_blocked_hi,
                is_compute,
            );
        }
        if !is_compute
            && (bflags & BF_EXACT_BARRIER_SYNC) != 0
            && ((!read.buffers.is_empty() && !read.has_full)
                || !read.buf_acquires.is_empty()
                || !read.textures.is_empty()
                || !read.post_clear_barriers.is_empty())
        {
            if !read.textures.is_empty() && !do_zeros {
                coalesce_textures_inner(&mut read.textures, Some(&mut read.tex_no_elide));
            }
            let (stage_gen, cs_ep, gfx_r_ep, gfx_u_ep) = list.barrier_epochs();
            list.with_barrier_tracker(|tracker| {
                if !read.buffers.is_empty() && !read.has_full {
                    tracker.process_buffers(
                        &mut read.buffers,
                        &mut read.buf_title_keys,
                        stage_gen,
                        cs_ep,
                        gfx_r_ep,
                        gfx_u_ep,
                    );
                }
                if !read.buf_acquires.is_empty() {
                    tracker.note_buffer_acquires(&read.buf_acquires, stage_gen, cs_ep, gfx_r_ep, gfx_u_ep);
                }
                if !read.textures.is_empty() || !read.post_clear_barriers.is_empty() {
                    tracker.process_textures(
                        &mut read.textures,
                        &read.tex_no_elide,
                        &read.post_clear_barriers,
                        stage_gen,
                        cs_ep,
                        gfx_r_ep,
                        gfx_u_ep,
                    );
                }
            });
        }
        if !read.buffers.is_empty() && (read.has_full || read.buffers.len() > 1) {
            read.coalesce_buffers();
        }
        if (!is_compute) & (!do_zeros) & ((!read.has_cold) || read.twins.is_empty()) & (!read.textures.is_empty()) {
            if graph_on {
                // `graph::narrow_textures_masked` already ran `narrow_before_rt_dsv` on every
                // texture (with `rt_dsv_blocked == 0`); only scan to drop read-only no-ops when
                // `read.has_tex_ro_noop` flagged a candidate during `read_into`.
                if read.has_tex_ro_noop && deep::on() {
                    deep::drop_readonly_noops(&mut read.textures, &read.tex_no_elide);
                }
            } else if deep::on() {
                deep::refine_textures(&mut read.textures, &read.tex_no_elide);
            }
        }
        full_ahead_of_copies(&mut read.kept, &read.buffers, &read.textures);
        let any_entries = (read.kept.len() | read.buffers.len() | read.textures.len()) != 0;
        if ((bflags & BF_NARROW) != 0) & any_entries {
            let prev_st = list.stage_state();
            let mut st = prev_st;
            // `narrow_sync_before_raw` can narrow whenever any stage bit in `STAGE_ALL` is inactive.
            if (st & STAGE_ALL) != STAGE_ALL {
                for g in &mut read.kept {
                    narrow_sync_before_in_place(g, st);
                }
                for b in &mut read.buffers {
                    narrow_buffer_sync_before_in_place(b, st);
                }
                for t in &mut read.textures {
                    narrow_texture_sync_before_in_place(t, st);
                }
            }
            if (st & STAGE_RAYTRACING) != 0 {
                hit_cold = true;
                widen_batch_for_raytracing(&mut read.kept, &mut read.buffers, &mut read.textures, st);
            }
            for g in &read.kept {
                st = advance_stage_state_on_global(st, *g);
            }
            if st != prev_st {
                list.set_stage_state(st);
            }
        } else if any_entries {
            hit_cold = true;
            title_groups_rt_drain_cold(list, read);
        }
        if read.has_cold {
            title_groups_cold_holds_cold(list, read);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global, {} buffer and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.buffers.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        if read.has_cold {
            title_groups_cold_forget_cold(list, read);
        }
        let has_twins = read.has_cold && !read.twins.is_empty();
        let has_twin_aliases = read.has_cold && !read.twin_aliases.is_empty();
        let has_twin_uavs = read.has_cold && !read.twin_uavs.is_empty();
        let side_effect_fb_mask =
            side_effect_pod_fallback_mask(has_twins, has_twin_aliases, has_twin_uavs);
        let has_side_effects = read.has_cold
            && (do_zeros
                | !read.birth_discards.is_empty()
                | has_twins
                | has_twin_aliases
                | has_twin_uavs);
        let pure_global = ((read.buffers.len() | read.textures.len()) == 0) & (!has_side_effects);
        if has_side_effects {
            hit_cold = true;
            if side_effect_fb_mask != 0 {
                mark_side_effect_pod_cold(list, side_effect_fb_mask);
            }
            apply_side_effects_before(list, read, is_compute);
        }
        if pure_global && (bflags & BF_DEDUP_GLOBAL) != 0 && !read.kept.is_empty() {
            if let Some(prev) = list.last_global_barrier() {
                read.kept.retain(|&g| !global_subsumed_by(g, prev));
            }
        }
        let empty = (read.kept.len() | read.buffers.len() | read.textures.len()) == 0;
        #[cfg(feature = "diagnostics")]
        stats::elisions(read.covered_reads, read.split_begins, empty);
        if !read.textures.is_empty()
            && (list.has_pending_discards() || discard_zero::dag_overwrite_elide_enabled())
        {
            observe_pending_discards_cold(list, read);
        }
        if !empty {
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            if !has_side_effects {
                list.note_barriers(&read.kept, &read.buffers, &read.textures);
            } else if side_effect_fb_mask == 0 {
                mark_side_effect_pod_cold(list, 0);
            }
            if !loom::title_with_spans(
                list,
                &mut read.kept,
                &mut read.buffers,
                &mut read.textures,
                &read.tex_res_spans,
                has_side_effects,
            ) {
                if graph_on {
                    if !has_side_effects {
                        graph::optimize_batch_for_opts(
                            &mut read.kept,
                            &mut read.buffers,
                            &mut read.textures,
                            false,
                            false,
                            is_compute,
                        );
                    } else if read.textures.len() > 1 {
                        graph::fold_chained_textures_masked(
                            &mut read.textures,
                            &mut read.tex_no_elide,
                        );
                    }
                }
                if (read.kept.len() | read.buffers.len() | read.textures.len()) != 0 {
                    {
                        let _zr = larp_tracy::zone_fine!("barrier: d3d12_record");
                        record_in_place(list, is_compute, &mut read.kept, &mut read.buffers, &mut read.textures);
                    }
                    if pure_global && read.kept.len() == 1 {
                        list.set_last_global_barrier(read.kept[0]);
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        if has_side_effects {
            apply_side_effects_after(list, read, is_compute, do_clears, invalidates_twin);
        }
        if read.has_cold {
            note_discard_acqs_cold(list, &read.aliased_discard_acqs);
        }
        let full_after = after_full_state(
            after_full,
            &read.kept,
            !(read.buffers.is_empty() && read.textures.is_empty()),
            do_zeros,
            read.twins.iter().map(|t| t.0),
        );
        if full_after {
            list.set_last_global_barrier(FULL);
            list.loom.set_after_full(true);
        } else {
            list.loom.set_after_full(false);
            if has_side_effects {
                list.clear_last_global_barrier();
            }
        }
        // Release `Arc`-owning scratch vectors so TLS does not keep host COM
        // resources alive between calls (`Copy`-only vectors are cleared at
        // the start of the next `read_into`). Skip writes when already empty
        // to avoid dirtying cold L1D cache lines on pure-global barriers.
        if !read.copies.is_empty() {
            read.copies.clear();
        }
        if read.has_cold {
            read.clear_cold();
        }
        note_title_groups(hit_cold);
        read.orders_indirect
    })
}

/// Phase 19B: snapshots a title `BarrierX(count, groups)` call by value into flat
/// 8-byte-aligned arenas (`out_groups`: `(kind, count, word_offset)`, `out_words`:
/// packed `BufferRecord`/`TextureRecord` words) so an async encode worker can call
/// [`title_groups_from_snapshot`] after the title overwrites its stack/scratch buffer.
/// Returns `(start_group_idx, group_len)`.
pub(crate) fn snapshot_groups_into(
    count: u32,
    groups: *const u8,
    out_groups: &mut Vec<(u32, u32, u32)>,
    out_words: &mut Vec<u64>,
) -> (u32, u32) {
    const _: () = assert!(size_of::<BufferRecord>().is_multiple_of(8));
    const _: () = assert!(size_of::<TextureRecord>().is_multiple_of(8));
    let start = out_groups.len() as u32;
    if count == 0 {
        return (start, 0);
    }
    if groups.is_null() || count > MOST_GROUPS {
        // Sentinel telling `title_groups_from_snapshot` to emit the exact same `FULL` fallback.
        out_groups.push((u32::MAX, count, u32::MAX));
        return (start, 1);
    }
    // SAFETY: the title passes `count` `D3D12_BARRIER_GROUP` structs.
    let slice = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for group in slice {
        if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
            out_groups.push((group.kind, 0, u32::MAX));
            continue;
        }
        let words_per = match group.kind {
            GROUP_BUFFER => size_of::<BufferRecord>() / 8,
            GROUP_TEXTURE => size_of::<TextureRecord>() / 8,
            _ => {
                out_groups.push((group.kind, group.count, u32::MAX));
                continue;
            }
        };
        let total_words = (group.count as usize) * words_per;
        let word_off = out_words.len() as u32;
        out_words.reserve(total_words);
        // SAFETY: `group.records` holds `group.count` records of size `words_per * 8` bytes;
        // copying as bytes into `out_words`'s spare capacity handles arbitrary source alignment
        // while guaranteeing 8-byte alignment in `out_words`.
        unsafe {
            let dst = out_words.as_mut_ptr().add(out_words.len()).cast::<u8>();
            std::ptr::copy_nonoverlapping(group.records, dst, total_words * 8);
            out_words.set_len(out_words.len() + total_words);
        }
        out_groups.push((group.kind, group.count, word_off));
    }
    (start, (out_groups.len() as u32) - start)
}

/// Phase 19B: reconstructs `D3D12_BARRIER_GROUP` headers pointing into `words`
/// on stack (<= 16 groups) or heap and invokes `f(count, groups_ptr)`.
fn with_snapshot_groups<R>(
    groups: &[(u32, u32, u32)],
    words: &[u64],
    f: impl FnOnce(u32, *const u8) -> R,
) -> R {
    if groups.len() == 1 && groups[0].0 == u32::MAX {
        return f(groups[0].1.max(1), std::ptr::null());
    }
    let build_group = |&(kind, count, word_off): &(u32, u32, u32)| -> Group {
        let records = if word_off == u32::MAX {
            std::ptr::null()
        } else {
            // SAFETY: `word_off` was produced by `snapshot_groups_into` within `words`.
            unsafe { words.as_ptr().add(word_off as usize).cast::<u8>() }
        };
        Group { kind, count, records }
    };
    if groups.len() <= 16 {
        let mut stack = [Group { kind: 0, count: 0, records: std::ptr::null() }; 16];
        for (i, g) in groups.iter().enumerate() {
            stack[i] = build_group(g);
        }
        f(groups.len() as u32, stack.as_ptr().cast::<u8>())
    } else {
        let heap: Vec<Group> = groups.iter().map(build_group).collect();
        f(heap.len() as u32, heap.as_ptr().cast::<u8>())
    }
}

/// Phase 19B: reconstructs `D3D12_BARRIER_GROUP` headers pointing into `words`
/// and runs [`title_groups`] on `list`.
pub(crate) fn title_groups_from_snapshot(
    list: &HostList,
    groups: &[(u32, u32, u32)],
    words: &[u64],
) -> bool {
    if groups.is_empty() {
        return false;
    }
    with_snapshot_groups(groups, words, |count, ptr| title_groups(list, count, ptr))
}

/// One recorded barrier call inside a deferred barrier-only `DIRECT` list.
#[derive(Clone, Copy)]
enum PendingOp {
    Groups { start: u32, len: u32 },
    Transitions { start: u32, len: u32 },
}

/// Reusable snapshot arena backing barrier-only title `DIRECT` command lists
/// (`list.rs` `pending_barriers`), preserving exact FIFO order across interleaved
/// `barrier_groups` and transition-only `barrier` calls without opening or closing
/// a native D3D12 command list.
#[derive(Default)]
pub(crate) struct PendingBarriers {
    ops: Vec<PendingOp>,
    groups: Vec<(u32, u32, u32)>,
    words: Vec<u64>,
    transitions: Vec<Transition>,
}

impl PendingBarriers {
    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    pub(crate) fn clear(&mut self) {
        self.ops.clear();
        self.groups.clear();
        self.words.clear();
        self.transitions.clear();
    }

    pub(crate) fn push_groups(&mut self, count: u32, groups: *const u8) {
        let (start, len) = snapshot_groups_into(count, groups, &mut self.groups, &mut self.words);
        if len > 0 {
            self.ops.push(PendingOp::Groups { start, len });
        }
    }

    #[inline(always)]
    pub(crate) fn transitions_len(&self) -> u32 {
        self.transitions.len() as u32
    }

    #[inline(always)]
    pub(crate) fn push_transition(&mut self, item: Transition) {
        self.transitions.push(item);
    }

    #[inline(always)]
    pub(crate) fn finish_transitions(&mut self, start: u32) {
        let len = (self.transitions.len() as u32).saturating_sub(start);
        if len > 0 {
            self.ops.push(PendingOp::Transitions { start, len });
        }
    }

    #[cfg(test)]
    pub(crate) fn push_transitions(&mut self, items: &[Transition]) {
        let start = self.transitions_len();
        self.transitions.extend_from_slice(items);
        self.finish_transitions(start);
    }

    /// Replays every snapshotted call onto a materialized `HostList` in exact FIFO order.
    pub(crate) fn replay_onto(&self, list: &HostList) {
        for &op in &self.ops {
            list.note_barrier_after_write();
            match op {
                PendingOp::Groups { start, len } => {
                    let s = start as usize;
                    let e = s + len as usize;
                    let _ = title_groups_from_snapshot(list, &self.groups[s..e], &self.words);
                }
                PendingOp::Transitions { start, len } => {
                    let s = start as usize;
                    let e = s + len as usize;
                    title_transitions(list, &self.transitions[s..e]);
                }
            }
        }
    }
}

/// Metadata of a virtualized barrier-only `DIRECT` list retained on `Flight::lists`
/// until the GPU fence completes (`batches` are handed straight to `Host::submit`).
/// All fields are auto-`Send + Sync`.
#[derive(Default)]
pub(crate) struct ResolvedPendingBarriers {
    /// `(named_idx, sub, layout_after, sync_after)` referencing `self.named`
    /// without duplicating `Arc<HostTexture>` refcounts per barrier entry.
    pub(crate) entries: Vec<(u32, [u32; 6], u32, u32)>,
    pub(crate) named: Vec<(std::sync::Arc<crate::resource::HostTexture>, bool)>,
    pub(crate) held_copies: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    pub(crate) held_twins: Vec<std::sync::Arc<crate::resource::Twin>>,
    pub(crate) discard_events: Vec<graph::DiscardEvent>,
    pub(crate) readback_hold: Option<(std::sync::Arc<crate::copyback::buffers::Held>, bool)>,
    /// Exact fence-group watermark (`ends.len() + 1`) assigned during `Host::submit`.
    pub(crate) group_slot: std::sync::atomic::AtomicU64,
}

impl ResolvedPendingBarriers {
    #[inline]
    pub(crate) fn clear(&mut self) {
        const SHRINK_AT: usize = 4096;
        const KEEP_CAP: usize = 256;
        self.entries.clear();
        if self.entries.capacity() > SHRINK_AT {
            self.entries.shrink_to(KEEP_CAP);
        }
        self.named.clear();
        if self.named.capacity() > SHRINK_AT {
            self.named.shrink_to(KEEP_CAP);
        }
        self.held_copies.clear();
        if self.held_copies.capacity() > SHRINK_AT {
            self.held_copies.shrink_to(KEEP_CAP);
        }
        self.held_twins.clear();
        if self.held_twins.capacity() > SHRINK_AT {
            self.held_twins.shrink_to(KEEP_CAP);
        }
        self.discard_events.clear();
        if self.discard_events.capacity() > SHRINK_AT {
            self.discard_events.shrink_to(KEEP_CAP);
        }
        self.readback_hold = None;
        self.group_slot.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

struct VirtualBarrierState {
    stage_state: u8,
    last_global: Option<Global>,
    after_full: bool,
    tracker: Option<ListBarrierTracker>,
    arena: BarrierArena,
    entries: Vec<(u32, [u32; 6], u32, u32)>,
    named: Vec<(std::sync::Arc<crate::resource::HostTexture>, bool)>,
    named_idx: crate::host::FastMap<usize, usize>,
    held_copies: VirtualHeldCopies,
    held_twins: Vec<std::sync::Arc<crate::resource::Twin>>,
    twin_kept: Vec<(usize, [u32; 6])>,
    discard_events: Vec<graph::DiscardEvent>,
    side_effects: Vec<PreludeCmd>,
    sub_ns: [u64; 8],
}

impl VirtualBarrierState {
    fn new() -> Self {
        Self {
            stage_state: STAGE_ALL,
            last_global: None,
            after_full: false,
            tracker: None,
            arena: BarrierArena::default(),
            entries: Vec::new(),
            named: Vec::new(),
            named_idx: crate::host::FastMap::default(),
            held_copies: VirtualHeldCopies::new(),
            held_twins: Vec::new(),
            twin_kept: Vec::new(),
            discard_events: Vec::new(),
            side_effects: Vec::new(),
            sub_ns: [0; 8],
        }
    }

    #[inline]
    fn begin_with(&mut self, out: &mut ResolvedPendingBarriers) {
        self.stage_state = STAGE_ALL;
        self.last_global = None;
        self.after_full = false;
        if let Some(t) = self.tracker.as_mut() {
            t.clear();
        }
        self.arena.clear();
        self.named_idx.clear();
        self.side_effects.clear();
        self.held_copies.clear();
        self.twin_kept.clear();
        self.sub_ns = [0; 8];
        debug_assert!(
            out.entries.is_empty()
                && out.named.is_empty()
                && out.held_copies.is_empty()
                && out.held_twins.is_empty()
                && out.discard_events.is_empty()
        );
        std::mem::swap(&mut self.entries, &mut out.entries);
        std::mem::swap(&mut self.named, &mut out.named);
        std::mem::swap(&mut self.held_copies.copies, &mut out.held_copies);
        std::mem::swap(&mut self.held_twins, &mut out.held_twins);
        std::mem::swap(&mut self.discard_events, &mut out.discard_events);
    }

    #[inline]
    fn finish_into(&mut self, out: &mut ResolvedPendingBarriers) {
        std::mem::swap(&mut self.entries, &mut out.entries);
        std::mem::swap(&mut self.named, &mut out.named);
        std::mem::swap(&mut self.held_copies.copies, &mut out.held_copies);
        std::mem::swap(&mut self.held_twins, &mut out.held_twins);
        std::mem::swap(&mut self.discard_events, &mut out.discard_events);
        self.entries.clear();
        self.named.clear();
        self.held_copies.clear();
        self.held_twins.clear();
        self.twin_kept.clear();
        self.discard_events.clear();
        self.named_idx.clear();
        self.arena.clear();
        self.side_effects.clear();
    }

    fn mark_named_written(&mut self, copy: &std::sync::Arc<crate::resource::HostTexture>) {
        let ptr = std::sync::Arc::as_ptr(copy) as usize;
        if self.named.len() <= 8 {
            if let Some((_, existing_written)) = self
                .named
                .iter_mut()
                .find(|(c, _)| std::sync::Arc::as_ptr(c) as usize == ptr)
            {
                *existing_written = true;
            } else {
                let idx = self.named.len();
                self.named.push((std::sync::Arc::clone(copy), true));
                if idx == 8 {
                    self.named_idx.reserve(16);
                    for (i, (c, _)) in self.named.iter().enumerate() {
                        self.named_idx.insert(std::sync::Arc::as_ptr(c) as usize, i);
                    }
                }
            }
        } else if let Some(&idx) = self.named_idx.get(&ptr) {
            self.named[idx].1 = true;
        } else {
            let idx = self.named.len();
            self.named.push((std::sync::Arc::clone(copy), true));
            self.named_idx.insert(ptr, idx);
        }
    }

    fn flush_arena_to_side_effects(&mut self) {
        if !self.arena.counts.is_empty() {
            let batches = self.arena.to_batches(true);
            if !batches.is_empty() {
                self.side_effects.push(PreludeCmd::Barriers(batches));
            }
        }
    }

    #[inline]
    fn intern_named_owned(
        &mut self,
        copy: std::sync::Arc<crate::resource::HostTexture>,
        ptr: usize,
        written: bool,
    ) -> u32 {
        let len = self.named.len();
        if len <= 8 {
            if let Some((pos, (_, existing_written))) = self
                .named
                .iter_mut()
                .enumerate()
                .find(|(_, (c, _))| std::sync::Arc::as_ptr(c) as usize == ptr)
            {
                *existing_written |= written;
                return pos as u32;
            }
            self.named.push((copy, written));
            if len == 8 {
                self.named_idx.reserve(16);
                for (i, (c, _)) in self.named.iter().enumerate() {
                    self.named_idx.insert(std::sync::Arc::as_ptr(c) as usize, i);
                }
            }
            len as u32
        } else if let Some(&idx) = self.named_idx.get(&ptr) {
            self.named[idx].1 |= written;
            idx as u32
        } else {
            self.named.push((copy, written));
            self.named_idx.insert(ptr, len);
            len as u32
        }
    }

    #[inline]
    fn intern_named_ref(
        &mut self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        ptr: usize,
        written: bool,
    ) -> u32 {
        let len = self.named.len();
        if len <= 8 {
            if let Some((pos, (_, existing_written))) = self
                .named
                .iter_mut()
                .enumerate()
                .find(|(_, (c, _))| std::sync::Arc::as_ptr(c) as usize == ptr)
            {
                *existing_written |= written;
                return pos as u32;
            }
            self.named.push((std::sync::Arc::clone(copy), written));
            if len == 8 {
                self.named_idx.reserve(16);
                for (i, (c, _)) in self.named.iter().enumerate() {
                    self.named_idx.insert(std::sync::Arc::as_ptr(c) as usize, i);
                }
            }
            len as u32
        } else if let Some(&idx) = self.named_idx.get(&ptr) {
            self.named[idx].1 |= written;
            idx as u32
        } else {
            self.named.push((std::sync::Arc::clone(copy), written));
            self.named_idx.insert(ptr, len);
            len as u32
        }
    }

    fn record_named_and_entries(
        &mut self,
        copies: &mut Vec<std::sync::Arc<crate::resource::HostTexture>>,
        textures: &[Texture],
        says: &[(usize, bool)],
        own_copies: bool,
        mut out_entry_indices: Option<&mut Vec<u32>>,
    ) {
        if textures.is_empty() {
            if let Some(indices) = out_entry_indices.as_deref_mut() {
                indices.clear();
            }
            return;
        }
        if let Some(indices) = out_entry_indices.as_deref_mut() {
            indices.clear();
            indices.reserve(textures.len());
        }
        if own_copies && textures.len() == copies.len() {
            for (copy, (texture, &(at, written))) in
                copies.drain(..).zip(textures.iter().zip(says.iter()))
            {
                debug_assert!(at < textures.len());
                let ptr = std::sync::Arc::as_ptr(&copy) as usize;
                let nidx = self.intern_named_owned(copy, ptr, written);
                if texture.layout[0] == texture.layout[1]
                    && !matches!(texture.layout[0], LAYOUT_COMMON | LAYOUT_DIRECT_COMMON)
                    && texture.layout[0] != LAYOUT_UNDEFINED
                {
                    if let Some(indices) = out_entry_indices.as_deref_mut() {
                        indices.push(u32::MAX);
                    }
                    continue;
                }
                if let Some(indices) = out_entry_indices.as_deref_mut() {
                    indices.push(self.entries.len() as u32);
                }
                self.entries.push((nidx, texture.sub, texture.layout[1], texture.sync[1]));
            }
        } else {
            for (texture, &(at, written)) in textures.iter().zip(says.iter()) {
                let copy = &copies[at];
                let ptr = std::sync::Arc::as_ptr(copy) as usize;
                let nidx = self.intern_named_ref(copy, ptr, written);
                if texture.layout[0] == texture.layout[1]
                    && !matches!(texture.layout[0], LAYOUT_COMMON | LAYOUT_DIRECT_COMMON)
                    && texture.layout[0] != LAYOUT_UNDEFINED
                {
                    if let Some(indices) = out_entry_indices.as_deref_mut() {
                        indices.push(u32::MAX);
                    }
                    continue;
                }
                if let Some(indices) = out_entry_indices.as_deref_mut() {
                    indices.push(self.entries.len() as u32);
                }
                self.entries.push((nidx, texture.sub, texture.layout[1], texture.sync[1]));
            }
        }
    }
}

fn prior_in_list_states_from_entries(
    named: &[(std::sync::Arc<crate::resource::HostTexture>, bool)],
    entries: &[(u32, [u32; 6], u32, u32)],
    copies: &[std::sync::Arc<crate::resource::HostTexture>],
    textures: &[Texture],
    aliased_clears: &[(usize, usize, [u32; 6])],
    out: &mut Vec<(usize, PriorInList)>,
) {
    out.clear();
    if aliased_clears.is_empty() {
        return;
    }
    if entries.is_empty() {
        for &(tex_idx, at, _) in aliased_clears {
            let prior = if copies[at].pooled() {
                PriorInList::Ambiguous
            } else {
                PriorInList::Untouched
            };
            out.push((tex_idx, prior));
        }
        return;
    }
    for &(tex_idx, at, _) in aliased_clears {
        let copy = &copies[at];
        if copy.pooled() {
            out.push((tex_idx, PriorInList::Ambiguous));
            continue;
        }
        let t = &textures[tex_idx];
        let relevant_rev = entries.iter().rev().filter_map(|(nidx, sub, layout, sync_after)| {
            named
                .get(*nidx as usize)
                .is_some_and(|(held, _)| std::sync::Arc::ptr_eq(held, copy))
                .then_some((*sub, *layout, *sync_after))
        });
        let prior = match resolve_in_list_range_state_rev(copy.shape(), relevant_rev, t.sub) {
            Some(Some((layout, sync_after))) => PriorInList::Uniform(layout, sync_after),
            Some(None) => PriorInList::Ambiguous,
            None => PriorInList::Untouched,
        };
        out.push((tex_idx, prior));
    }
}

fn virtual_clears_all_prebaked(
    copies: &[std::sync::Arc<crate::resource::HostTexture>],
    aliased_clears: &[(usize, usize, [u32; 6])],
) -> bool {
    if aliased_clears.is_empty() {
        return true;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    for &(_, at, sub) in aliased_clears {
        let host_tex = &copies[at];
        let (_, raw_fmt, _, _, total_mips, total_slices) = host_tex.desc_meta();
        if clear_rt_format(raw_fmt).is_none() {
            continue;
        }
        let (_, first_slice, slice_count) = clear_subresource_bounds(sub, total_mips, total_slices);
        if first_slice != 0 || slice_count != total_slices {
            return false;
        }
        if host_tex.aliased_rtvs().get_or_init(|| bake_aliased_rtvs(host, host_tex)).is_none() {
            return false;
        }
    }
    true
}

fn discard_resource_sub(
    list: &ID3D12GraphicsCommandList,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
) {
    let (_, _, raw_dim, _, total_mips, total_slices) = host_tex.desc_meta();
    match birth_discard_target(sub, raw_dim, total_mips, total_slices) {
        BirthDiscardTarget::Whole => {
            // SAFETY: open direct list; all subresources remain in `RT|DSW` (`id=1334`/`id=1422`).
            unsafe { list.DiscardResource(&host_tex.texture, None) };
        }
        BirthDiscardTarget::SingleRange { first_sub, num_subs } => {
            let region = windows::Win32::Graphics::Direct3D12::D3D12_DISCARD_REGION {
                NumRects: 0,
                pRects: core::ptr::null(),
                FirstSubresource: first_sub,
                NumSubresources: num_subs,
            };
            // SAFETY: open direct list; exact subresource range remains in `RT|DSW` (`id=1334`/`id=1422`).
            unsafe { list.DiscardResource(&host_tex.texture, Some(&region)) };
        }
        BirthDiscardTarget::PerSlice {
            first_mip,
            num_mips,
            first_slice,
            num_slices,
            first_plane,
            num_planes,
            mips,
            array_size,
        } => {
            for plane in first_plane..first_plane + num_planes {
                let plane_base = plane * mips * array_size;
                for slice in first_slice..first_slice + num_slices {
                    let region = windows::Win32::Graphics::Direct3D12::D3D12_DISCARD_REGION {
                        NumRects: 0,
                        pRects: core::ptr::null(),
                        FirstSubresource: plane_base + slice * mips + first_mip,
                        NumSubresources: num_mips,
                    };
                    // SAFETY: open direct list; exact subresource slice remains in `RT|DSW` (`id=1334`/`id=1422`).
                    unsafe { list.DiscardResource(&host_tex.texture, Some(&region)) };
                }
            }
        }
    }
}

fn push_virt_side_effects(state: &mut VirtualBarrierState, read: &mut Read, do_clears: bool) {
    if do_clears {
        let has_poison = !read.aliased_clear_poison.is_empty();
        let n = read.aliased_clears.len();
        if n <= 1 {
            for (idx, &(_, at, sub)) in read.aliased_clears.iter().enumerate() {
                let poison = has_poison && read.aliased_clear_poison.get(idx).copied().unwrap_or(false);
                state.side_effects.push(PreludeCmd::ClearRt {
                    tex: std::sync::Arc::clone(&read.copies[at]),
                    sub,
                    poison,
                });
            }
            if n == 1 {
                discard_zero::note_batch(1, 1);
            }
        } else {
            read.clear_spans.clear();
            read.clear_spans.extend(
                read.aliased_clears
                    .iter()
                    .map(|&(_, at, sub)| exact_clear_span(&read.copies[at], sub)),
            );
            let spans = &read.clear_spans;
            discard_zero::runs_apart_into(n, |j, k| clears_overlap(spans[j], spans[k]), &mut read.clear_runs);
            discard_zero::note_batch(n, read.clear_runs.len());
            for (run_idx, run) in read.clear_runs.iter().enumerate() {
                if run_idx > 0 {
                    state.side_effects.push(PreludeCmd::Barriers(vec![Batch::new(
                        &[BETWEEN_CLEARS],
                        &[],
                        &[],
                    )]));
                }
                for idx in run.clone() {
                    let (_, at, sub) = read.aliased_clears[idx];
                    let poison = has_poison && read.aliased_clear_poison.get(idx).copied().unwrap_or(false);
                    state.side_effects.push(PreludeCmd::ClearRt {
                        tex: std::sync::Arc::clone(&read.copies[at]),
                        sub,
                        poison,
                    });
                }
            }
        }
        if !read.post_clear_barriers.is_empty() {
            state.side_effects.push(PreludeCmd::Barriers(vec![Batch::new(
                &[],
                &[],
                &read.post_clear_barriers,
            )]));
        }
    }
    if !read.birth_discards.is_empty() {
        for &(at, sub) in &read.birth_discards {
            let host_tex = &read.copies[at];
            let tex_raw = host_tex.texture.as_raw();
            if !birth_discard_still_legal(tex_raw, sub, &read.textures, &read.post_clear_barriers) {
                continue;
            }
            state.side_effects.push(PreludeCmd::DiscardRes {
                tex: std::sync::Arc::clone(host_tex),
                sub,
            });
        }
    }
    if !read.copy_zero_there.is_empty() {
        let has_uav = read.copy_zero_uav.iter().any(Option::is_some);
        let has_copy = read.copy_zero_uav.len() < read.copy_zero_there.len()
            || read.copy_zero_uav.iter().any(Option::is_none);
        if has_uav || zero_texels().is_some() {
            let has_poison = !read.aliased_copy_poison.is_empty();
            state.side_effects.push(PreludeCmd::Barriers(vec![Batch::new(
                &[],
                &[],
                &read.copy_zero_there,
            )]));
            let n = read.copy_zero_there.len();
            if n == 1 {
                let at = read.copy_zero_copies[0];
                let poison = has_poison
                    && read
                        .copy_zero_picked
                        .first()
                        .and_then(|&p| read.aliased_copy_poison.get(p).copied())
                        .unwrap_or(false);
                state.side_effects.push(PreludeCmd::CopyZero {
                    tex: std::sync::Arc::clone(&read.copies[at]),
                    sub: read.copy_zero_there[0].sub,
                    poison,
                });
                discard_zero::note_batch(1, 1);
            } else {
                read.clear_spans.clear();
                read.clear_spans.extend(
                    read.copy_zero_there
                        .iter()
                        .zip(&read.copy_zero_copies)
                        .map(|(t, &at)| exact_clear_span(&read.copies[at], t.sub)),
                );
                let spans = &read.clear_spans;
                discard_zero::runs_apart_into(n, |j, k| clears_overlap(spans[j], spans[k]), &mut read.clear_runs);
                discard_zero::note_batch(n, read.clear_runs.len());
                let between = between_zero_clears(has_copy, has_uav);
                for (run_idx, run) in read.clear_runs.iter().enumerate() {
                    if run_idx > 0 {
                        state.side_effects.push(PreludeCmd::Barriers(vec![Batch::new(
                            &[between],
                            &[],
                            &[],
                        )]));
                    }
                    for idx in run.clone() {
                        let at = read.copy_zero_copies[idx];
                        let poison = has_poison
                            && read
                                .copy_zero_picked
                                .get(idx)
                                .and_then(|&p| read.aliased_copy_poison.get(p).copied())
                                .unwrap_or(false);
                        state.side_effects.push(PreludeCmd::CopyZero {
                            tex: std::sync::Arc::clone(&read.copies[at]),
                            sub: read.copy_zero_there[idx].sub,
                            poison,
                        });
                    }
                }
            }
            state.side_effects.push(PreludeCmd::Barriers(vec![Batch::new(
                &[],
                &[],
                &read.copy_zero_back,
            )]));
        }
    }
    if !read.post_clear_barriers.is_empty() {
        read.post_clear_barriers.clear();
    }
    if !read.clear_spans.is_empty() {
        read.clear_spans.clear();
    }
    if !read.copy_zero_there.is_empty() {
        read.copy_zero_there.clear();
        read.copy_zero_back.clear();
        read.copy_zero_copies.clear();
        read.copy_zero_picked.clear();
        read.copy_zero_uav.clear();
    }
}

/// Mirrors [`title_groups`] on a fresh empty `DIRECT` list without any native
/// `ID3D12GraphicsCommandList`. Returns `false` (leaving callers to materialize a
/// real `HostList` and call [`PendingBarriers::replay_onto`]) whenever the call
/// needs side effects (aliased clears/copies, depth twins, twin aliases/UAVs, or
/// twin forgets).
fn resolve_title_groups_virtual(
    state: &mut VirtualBarrierState,
    count: u32,
    groups: *const u8,
) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        let prof = crate::hitch::enabled();
        if prof {
            state.sub_ns[6] += 1;
        }
        let bflags = barrier_flags();
        let after_full = state.after_full;
        read_into_with_full_impl(
            None,
            Some(&mut state.held_copies),
            prof.then_some(&mut state.sub_ns),
            count,
            groups,
            read,
            bflags,
            after_full,
        );
        let non_global_len = read.buffers.len()
            | read.textures.len()
            | read.copies.len()
            | usize::from(read.has_cold | read.invalidates_twin);
        if non_global_len == 0 {
            let t_glob = prof.then(std::time::Instant::now);
            if !read.buf_acquires.is_empty() && (bflags & BF_EXACT_BARRIER_SYNC) != 0 {
                let tracker = state.tracker.get_or_insert_with(ListBarrierTracker::default);
                tracker.note_buffer_acquires(&read.buf_acquires, 1, 0, 0, 0);
            }
            if !read.kept.is_empty() {
                if (bflags & BF_SCOPED_INDIRECT_WIDEN) == 0 {
                    read.widen();
                }
                read.host_access();
                if read.kept.len() > 1 {
                    if graph::on() {
                        graph::optimize_globals(&mut read.kept);
                    } else {
                        read.coalesce_globals();
                    }
                }
                full_ahead_of_copies(&mut read.kept, &read.buffers, &read.textures);
                if (bflags & BF_NARROW) != 0 {
                    let prev_st = state.stage_state;
                    let mut st = prev_st;
                    if (st & STAGE_ALL) != STAGE_ALL {
                        for g in &mut read.kept {
                            narrow_sync_before_in_place(g, st);
                        }
                    }
                    if (st & STAGE_RAYTRACING) != 0 {
                        widen_batch_for_raytracing(&mut read.kept, &mut [], &mut [], st);
                    }
                    for g in &read.kept {
                        st = advance_stage_state_on_global(st, *g);
                    }
                    if st != prev_st {
                        state.stage_state = st;
                    }
                } else {
                    let prev_st = state.stage_state;
                    if (prev_st & STAGE_RAYTRACING) != 0 {
                        widen_batch_for_raytracing(&mut read.kept, &mut [], &mut [], prev_st);
                        if read.kept.iter().any(|g| global_drains_raytracing_to_all(*g)) {
                            state.stage_state = prev_st & !STAGE_RAYTRACING;
                        }
                    }
                }
            }
            if (bflags & BF_DEDUP_GLOBAL) != 0 && !read.kept.is_empty() {
                if let Some(prev) = state.last_global {
                    read.kept.retain(|&g| !global_subsumed_by(g, prev));
                }
            }
            if !read.kept.is_empty() {
                state.arena.push(&read.kept, &read.buffers, &read.textures);
                if read.kept.len() == 1 {
                    state.last_global = Some(read.kept[0]);
                }
            }
            let full_after = after_full_state(after_full, &read.kept, false, false, []);
            state.after_full = full_after;
            if full_after {
                state.last_global = Some(FULL);
            }
            if let Some(t) = t_glob {
                state.sub_ns[2] += t.elapsed().as_nanos() as u64;
            }
            return true;
        }
        // Virtualize `twin_in` / non-plane-pass `twin_out` via `PreludeCmd::TwinCopy`;
        // fall back to a native `HostList` only when `twin_out` needs `record_plane_pass`
        // (allocated `twin.plane()` + asked + non-stencil-only subresource), ranged
        // stencil copy (`twin.through.is_some() && !is_all_subresources(sub)`), or a
        // non-prebaked partial-slice aliased RT clear.
        let elide_twins = crate::perf_flags::opt_twin_elide();
        let needs_twins = read.has_cold
            && !read.twins.is_empty()
            && read.twins.iter().any(|&(colour, _, ref twin, sub)| {
                let (asked_colour, asked_plane) = twin.uav_asked();
                let need_colour = !elide_twins || asked_colour || !twin.has_stencil();
                let ranged_stencil = need_colour && twin.through.is_some() && !is_all_subresources(sub);
                let needs_plane_pass = !colour
                    && twin.plane().is_some()
                    && (!elide_twins || asked_plane)
                    && !(sub[1] != 0 && sub[5] > 0 && sub[4] > 0);
                ranged_stencil || needs_plane_pass
            });
        let non_prebaked_clear =
            read.has_cold && !virtual_clears_all_prebaked(&read.copies, &read.aliased_clears);
        if needs_twins || non_prebaked_clear {
            if crate::hitch::enabled() {
                use std::sync::atomic::Ordering::Relaxed;
                if !read.twins.is_empty() { VIRT_FAIL_REASONS[0].fetch_add(1, Relaxed); }
                if !read.twin_aliases.is_empty() { VIRT_FAIL_REASONS[1].fetch_add(1, Relaxed); }
                if !read.twin_uavs.is_empty() { VIRT_FAIL_REASONS[2].fetch_add(1, Relaxed); }
                if !read.forget.is_empty() { VIRT_FAIL_REASONS[3].fetch_add(1, Relaxed); }
                if non_prebaked_clear { VIRT_FAIL_REASONS[4].fetch_add(1, Relaxed); }
            }
            if !read.copies.is_empty() {
                read.copies.clear();
            }
            read.clear_cold();
            return false;
        }
        if (bflags & BF_SCOPED_INDIRECT_WIDEN) == 0 && (!read.kept.is_empty() || !read.buffers.is_empty()) {
            read.widen();
        }
        if !read.kept.is_empty() {
            read.host_access();
            if read.kept.len() > 1 {
                if graph::on() {
                    graph::optimize_globals(&mut read.kept);
                } else {
                    read.coalesce_globals();
                }
            }
        }
        let (do_clears, do_copies, do_twin_uavs, do_twin_aliases, do_twins) = if read.has_cold {
            (
                !read.aliased_clears.is_empty(),
                !read.aliased_copies.is_empty(),
                !read.twin_uavs.is_empty(),
                !read.twin_aliases.is_empty(),
                !read.twins.is_empty(),
            )
        } else {
            (false, false, false, false, false)
        };
        let do_zeros = do_clears | do_copies;
        let has_birth_discards = read.has_cold && !read.birth_discards.is_empty();
        let has_side_effects = do_zeros | has_birth_discards;
        let has_any_side_effects = has_side_effects | do_twin_uavs | do_twin_aliases | do_twins;
        let s3_l2_flush = do_clears & s3_l2_flush_enabled();
        if s3_l2_flush {
            prior_in_list_states_from_entries(
                &state.named,
                &state.entries,
                &read.copies,
                &read.textures,
                &read.aliased_clears,
                &mut read.prior_in_list,
            );
        } else if !read.prior_in_list.is_empty() {
            read.prior_in_list.clear();
        }
        let graph_on = graph::on();
        let dag_elide_on = discard_zero::dag_overwrite_elide_enabled();
        if !read.textures.is_empty() && dag_elide_on {
            title_groups_collect_spans_cold(read, false);
        }
        let t_rec = prof.then(std::time::Instant::now);
        if !read.textures.is_empty() {
            let has_forget = read.has_cold && !read.forget.is_empty();
            let own_copies = (!do_zeros) & (!has_birth_discards) & (!do_twins) & (!has_forget);
            let idx_out = do_zeros.then_some(&mut read.stated_entry_indices);
            state.record_named_and_entries(&mut read.copies, &read.textures, &read.says, own_copies, idx_out);
        }
        if read.has_cold {
            read.post_clear_barriers.clear();
            if !read.copy_zero_there.is_empty() {
                read.copy_zero_there.clear();
                read.copy_zero_back.clear();
                read.copy_zero_copies.clear();
                read.copy_zero_picked.clear();
                read.copy_zero_uav.clear();
            }
            if do_zeros {
                prepare_aliased_zeros(read, do_clears, do_copies, s3_l2_flush);
                if !read.widened_sync.is_empty() {
                    for &(tex_idx, sync_after) in &read.widened_sync {
                        if let Some(&eidx) = read.stated_entry_indices.get(tex_idx)
                            && eidx != u32::MAX
                            && let Some(entry) = state.entries.get_mut(eidx as usize)
                        {
                            entry.3 = sync_after;
                        }
                    }
                }
            }
        }
        if !read.textures.is_empty() && graph_on {
            let discard_blocked = read.tex_aliased_zero_mask;
            let discard_blocked_hi = read.tex_aliased_zero_hi;
            graph::narrow_textures_masked(
                &mut read.textures,
                &read.tex_no_elide,
                true,
                discard_blocked,
                discard_blocked_hi,
                discard_blocked,
                discard_blocked_hi,
                false,
            );
        }
        if let Some(t) = t_rec {
            state.sub_ns[3] += t.elapsed().as_nanos() as u64;
        }
        let t_trk = prof.then(std::time::Instant::now);
        if (bflags & BF_EXACT_BARRIER_SYNC) != 0
            && ((!read.buffers.is_empty() && !read.has_full)
                || !read.buf_acquires.is_empty()
                || !read.textures.is_empty()
                || !read.post_clear_barriers.is_empty())
        {
            if !read.textures.is_empty() && !do_zeros {
                coalesce_textures_inner(&mut read.textures, Some(&mut read.tex_no_elide));
            }
            let tracker = state.tracker.get_or_insert_with(ListBarrierTracker::default);
            if !read.buffers.is_empty() && !read.has_full {
                tracker.process_buffers(&mut read.buffers, &mut read.buf_title_keys, 1, 0, 0, 0);
            }
            if !read.buf_acquires.is_empty() {
                tracker.note_buffer_acquires(&read.buf_acquires, 1, 0, 0, 0);
            }
            if !read.textures.is_empty() || !read.post_clear_barriers.is_empty() {
                tracker.process_textures(
                    &mut read.textures,
                    &read.tex_no_elide,
                    &read.post_clear_barriers,
                    1,
                    0,
                    0,
                    0,
                );
            }
        }
        if !read.buffers.is_empty() && (read.has_full || read.buffers.len() > 1) {
            read.coalesce_buffers();
        }
        if !do_zeros && !read.textures.is_empty() {
            if graph_on {
                if read.has_tex_ro_noop && deep::on() {
                    deep::drop_readonly_noops(&mut read.textures, &read.tex_no_elide);
                }
            } else if deep::on() {
                deep::refine_textures(&mut read.textures, &read.tex_no_elide);
            }
        }
        if let Some(t) = t_trk {
            state.sub_ns[4] += t.elapsed().as_nanos() as u64;
        }
        full_ahead_of_copies(&mut read.kept, &read.buffers, &read.textures);
        let any_entries = (read.kept.len() | read.buffers.len() | read.textures.len()) != 0;
        if ((bflags & BF_NARROW) != 0) & any_entries {
            let prev_st = state.stage_state;
            let mut st = prev_st;
            if (st & STAGE_ALL) != STAGE_ALL {
                for g in &mut read.kept {
                    narrow_sync_before_in_place(g, st);
                }
                for b in &mut read.buffers {
                    narrow_buffer_sync_before_in_place(b, st);
                }
                for t in &mut read.textures {
                    narrow_texture_sync_before_in_place(t, st);
                }
            }
            if (st & STAGE_RAYTRACING) != 0 {
                widen_batch_for_raytracing(&mut read.kept, &mut read.buffers, &mut read.textures, st);
            }
            for g in &read.kept {
                st = advance_stage_state_on_global(st, *g);
            }
            if st != prev_st {
                state.stage_state = st;
            }
        } else if any_entries {
            let prev_st = state.stage_state;
            if (prev_st & STAGE_RAYTRACING) != 0 {
                widen_batch_for_raytracing(&mut read.kept, &mut read.buffers, &mut read.textures, prev_st);
                if read.kept.iter().any(|g| global_drains_raytracing_to_all(*g)) {
                    state.stage_state = prev_st & !STAGE_RAYTRACING;
                }
            }
        }
        if read.has_cold && !read.buffer_copies.is_empty() {
            for shadow in read.buffer_copies.drain(..) {
                state.held_copies.push(shadow);
            }
        }
        let pure_global = ((read.buffers.len() | read.textures.len()) == 0) & (!has_any_side_effects);
        if pure_global && (bflags & BF_DEDUP_GLOBAL) != 0 && !read.kept.is_empty() {
            if let Some(prev) = state.last_global {
                read.kept.retain(|&g| !global_subsumed_by(g, prev));
            }
        }
        if dag_elide_on && !read.textures.is_empty() {
            graph::append_barrier_tex_discard_events(
                &mut state.discard_events,
                &read.textures,
                &read.tex_res_spans,
            );
        }
        let keep_twins = do_twins && crate::resource::twin_keep();
        let mut emitted_twin_out = false;
        if do_twins {
            for &(colour, at, ref twin, sub) in read.twins.iter().filter(|t| !t.0) {
                let _ = colour;
                let (asked_colour, _) = twin.uav_asked();
                let depth = &read.copies[at];
                let key = std::sync::Arc::as_ptr(depth) as usize;
                let colour_kept_clean = if keep_twins && !state.twin_kept.is_empty() {
                    if let Some(pos) = state.twin_kept.iter().position(|&(k, _)| k == key) {
                        if state.twin_kept[pos].1 == sub {
                            true
                        } else {
                            state.twin_kept.swap_remove(pos);
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                };
                let need_colour = !elide_twins || asked_colour || !twin.has_stencil();
                if need_colour && !colour_kept_clean {
                    state.flush_arena_to_side_effects();
                    state.held_twins.push(std::sync::Arc::clone(twin));
                    state.mark_named_written(depth);
                    state.side_effects.push(PreludeCmd::TwinCopy {
                        depth: std::sync::Arc::clone(depth),
                        twin: std::sync::Arc::clone(twin),
                        sub,
                        colour: false,
                    });
                    state.last_global = None;
                    emitted_twin_out = true;
                }
            }
        }
        if do_twin_uavs {
            // Matches `apply_side_effects_before`: twin UAV barriers precede this batch's barriers.
            state.flush_arena_to_side_effects();
            let twins = std::mem::take(&mut read.twin_uavs);
            for t in &twins {
                state.held_twins.push(std::sync::Arc::clone(t));
            }
            state.side_effects.push(PreludeCmd::TwinUavs(twins));
        }
        let empty = (read.kept.len() | read.buffers.len() | read.textures.len()) == 0;
        if !empty {
            if graph_on && has_side_effects && read.textures.len() > 1 {
                graph::fold_chained_textures_masked(&mut read.textures, &mut read.tex_no_elide);
            }
            state.arena.push(&read.kept, &read.buffers, &read.textures);
            if pure_global && read.kept.len() == 1 {
                state.last_global = Some(read.kept[0]);
            }
        }
        if do_twins && read.invalidates_twin && !state.twin_kept.is_empty() {
            state.twin_kept.clear();
        }
        let mut emitted_twin_in = false;
        if has_side_effects || do_twin_aliases || do_twins {
            if has_side_effects || do_twin_aliases {
                state.flush_arena_to_side_effects();
            }
            if has_side_effects {
                push_virt_side_effects(state, read, do_clears);
            }
            if do_twin_aliases {
                // Matches post-barrier order right after aliased clears/discards/zero copies.
                let twins = std::mem::take(&mut read.twin_aliases);
                for t in &twins {
                    state.held_twins.push(std::sync::Arc::clone(t));
                }
                state.side_effects.push(PreludeCmd::TwinAliases(twins));
            }
            if do_twins {
                for &(_, at, ref twin, sub) in read.twins.iter().filter(|t| t.0) {
                    let (asked_colour, _) = twin.uav_asked();
                    if elide_twins && !asked_colour && twin.has_stencil() {
                        continue;
                    }
                    let depth = &read.copies[at];
                    let key = std::sync::Arc::as_ptr(depth) as usize;
                    if keep_twins && state.twin_kept.iter().any(|&(k, s)| k == key && s == sub) {
                        continue;
                    }
                    state.flush_arena_to_side_effects();
                    state.held_twins.push(std::sync::Arc::clone(twin));
                    state.side_effects.push(PreludeCmd::TwinCopy {
                        depth: std::sync::Arc::clone(depth),
                        twin: std::sync::Arc::clone(twin),
                        sub,
                        colour: true,
                    });
                    if keep_twins {
                        state.twin_kept.retain(|&(k, _)| k != key);
                        state.twin_kept.push((key, sub));
                    }
                    emitted_twin_in = true;
                }
            }
        }
        if read.has_cold && !read.forget.is_empty() && !state.twin_kept.is_empty() {
            for &at in &read.forget {
                let key = std::sync::Arc::as_ptr(&read.copies[at]) as usize;
                state.twin_kept.retain(|&(k, _)| k != key);
            }
        }
        if dag_elide_on && read.has_cold && !read.aliased_discard_acqs.is_empty() {
            graph::append_acquire_discard_events(
                &mut state.discard_events,
                &read.aliased_discard_acqs,
            );
        }
        let full_after = after_full_state(
            after_full && !emitted_twin_out,
            &read.kept,
            !(read.buffers.is_empty() && read.textures.is_empty()),
            do_zeros | emitted_twin_in,
            [],
        );
        state.after_full = full_after;
        if full_after {
            state.last_global = Some(FULL);
        }
        if !read.copies.is_empty() {
            read.copies.clear();
        }
        if read.has_cold {
            read.clear_cold();
        }
        true
    })
}

/// Resolves a closed [`PendingBarriers`] snapshot on a `DIRECT` submission path
/// directly into caller-owned recycled `out` without allocating, resetting, or
/// closing a native D3D12 command list. Reuses a TLS `VirtualBarrierState`
/// (O(1) generation-stamped `tracker`, warm `arena`, and `named_idx`).
pub(crate) fn resolve_pending_barriers_into(
    pending: &PendingBarriers,
    out: &mut ResolvedPendingBarriers,
) -> Option<(Vec<Batch>, Vec<PreludeCmd>)> {
    thread_local! {
        static VIRT_STATE: std::cell::RefCell<VirtualBarrierState> =
            std::cell::RefCell::new(VirtualBarrierState::new());
    }
    VIRT_STATE.with_borrow_mut(|state| {
        state.begin_with(out);
        for &op in &pending.ops {
            let ok = match op {
                PendingOp::Groups { start, len } => {
                    let s = start as usize;
                    let e = s + len as usize;
                    let slice = &pending.groups[s..e];
                    slice.is_empty()
                        || with_snapshot_groups(slice, &pending.words, |count, ptr| {
                            resolve_title_groups_virtual(state, count, ptr)
                        })
                }
                PendingOp::Transitions { start, len } => {
                    let s = start as usize;
                    let e = s + len as usize;
                    let mut all_ok = true;
                    with_transition_group(&pending.transitions[s..e], |count, ptr| {
                        if all_ok {
                            all_ok = resolve_title_groups_virtual(state, count, ptr);
                        }
                    });
                    all_ok
                }
            };
            if !ok {
                state.finish_into(out);
                out.clear();
                return None;
            }
        }
        let prof = crate::hitch::enabled();
        let t_bat = prof.then(std::time::Instant::now);
        let (batches, side_effects) = if state.side_effects.is_empty() {
            (state.arena.to_batches(true), Vec::new())
        } else {
            state.flush_arena_to_side_effects();
            (Vec::new(), std::mem::take(&mut state.side_effects))
        };
        if let Some(t) = t_bat {
            state.sub_ns[5] += t.elapsed().as_nanos() as u64;
        }
        if prof {
            use std::sync::atomic::Ordering::Relaxed;
            for (slot, &val) in VIRT_SUB_NS.iter().zip(state.sub_ns.iter()) {
                if val != 0 {
                    slot.fetch_add(val, Relaxed);
                }
            }
        }
        state.finish_into(out);
        Some((batches, side_effects))
    })
}

#[cfg(test)]
pub(crate) fn resolve_pending_barriers(
    pending: &PendingBarriers,
) -> Option<(ResolvedPendingBarriers, Vec<Batch>, Vec<PreludeCmd>)> {
    let mut out = ResolvedPendingBarriers::default();
    let (batches, side_effects) = resolve_pending_barriers_into(pending, &mut out)?;
    Some((out, batches, side_effects))
}

/// What becomes of a texture in the alias pool's heap when taken out of
/// `LAYOUT_UNDEFINED` (`02-larpcity #6271`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Taken {
    Cleared,
    Copied,
    Written,
    Kept,
    Samples,
    Other,
}

pub(crate) fn typeless_format(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97)
}

/// Resolves `format` to a concrete render-target DXGI format for `#6604` /
/// `V3-4.3` alias-pool UAV promotion by delegating directly to
/// [`clear_rt_format`] (single source of truth for RTV-renderable formats,
/// `BNT-002`).
fn clearable_rt_format(format: u32) -> Option<u32> {
    clear_rt_format(format as i32).map(|f| f.0 as u32)
}

/// Whether a pooled texture of host resource `flags` (`0x1` render target,
/// `0x2` depth, `0x4` unordered access), host `format` and `samples` is given
/// `ALLOW_RENDER_TARGET` when placed in the alias pool (`02-larpcity #6604` +
/// `V3-4.3` typeless renderable promotion) so `taken()` zeroes it with a
/// hardware `ClearRenderTargetView` instead of DMA `copy_zeros`.
fn clearable_with(flags: u32, format: u32, samples: u32, renders: impl Fn(u32) -> bool) -> bool {
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if flags & UNORDERED == 0 || flags & (TARGET | DEPTH) != 0 || samples != 1 {
        return false;
    }
    clearable_rt_format(format).is_some_and(renders)
}

/// [`clearable_with`] for the active host GPU (false while no host exists or
/// `LARP_S3_FAST_CLEAR=0`).
pub(crate) fn clearable(flags: u32, format: u32, samples: u32) -> bool {
    s3_fast_clear_enabled() && clearable_with(flags, format, samples, renders_to)
}

/// Cached per-DXGI-format `D3D12_FORMAT_SUPPORT1_RENDER_TARGET` query.
fn renders_to(format: u32) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    static ANSWERS: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
    let Some(slot) = ANSWERS.get(format as usize) else {
        return false;
    };
    let seen = slot.load(Relaxed);
    if seen != 0 {
        return seen == 2;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: plain CheckFeatureSupport query on a live device.
    let ok = unsafe {
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::from_mut(&mut support).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
            )
            .is_ok()
    };
    let yes = ok && (support.Support1.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0) != 0;
    slot.store(if yes { 2 } else { 1 }, Relaxed);
    yes
}

/// An entry from `LAYOUT_UNDEFINED` with the discard flag straight into
/// unordered access (`W23A-14`, ported from `48-amer dd1af49`, `GPL-3.0-or-later`).
/// Copyright (C) 2026 Moriz Brasco (AMER) — GPL-3.0 §7(b) notice preserved.
/// Compute passes that only overwrite hit pixels expect discarded texels to
/// read as zero rather than stale alias-pool memory.
#[inline]
fn discarded_into_uav(layout: [u32; 2], flags: u32) -> bool {
    layout[0] == LAYOUT_UNDEFINED
        && flags & 1 != 0
        && matches!(
            layout[1],
            LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS
        )
}

fn taken(
    layout: [u32; 2],
    flags: u32,
    made: D3D12_RESOURCE_FLAGS,
    format: u32,
    samples: u32,
) -> Option<Taken> {
    if layout[0] != LAYOUT_UNDEFINED || layout[1] == LAYOUT_UNDEFINED {
        return None;
    }
    let unordered = matches!(
        layout[1],
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS | LAYOUT_COMPUTE_UNORDERED_ACCESS
    );
    let target = made.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    Some(if flags & 1 == 0 {
        Taken::Kept
    } else if discard_written_layout(layout[1]) && !unordered {
        Taken::Written
    } else if samples > 1 {
        Taken::Samples
    } else if target && clearable_rt_format(format).is_some() {
        Taken::Cleared
    } else if (!target || discarded_into_uav(layout, flags))
        && made.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
    {
        Taken::Copied
    } else {
        Taken::Other
    })
}

fn note_taken(taken: Taken) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    const SAID_AT: u64 = 1 << 17;
    static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static ALL: AtomicU64 = AtomicU64::new(0);
    if ALL.load(Relaxed) >= SAID_AT {
        return;
    }
    SEEN[taken as usize].fetch_add(1, Relaxed);
    if ALL.fetch_add(1, Relaxed) + 1 == SAID_AT {
        let n = |t: Taken| SEEN[t as usize].load(Relaxed);
        tracing::info!(
            "alias pool: of the first {SAID_AT} non-RT pooled discards, {} cleared, {} zero-copied, {} written, {} kept, {} multisampled, {} other; {} skipped as unorderable (said once)",
            n(Taken::Cleared),
            n(Taken::Copied),
            n(Taken::Written),
            n(Taken::Kept),
            n(Taken::Samples),
            n(Taken::Other),
            unorderable_skipped(),
        );
    }
}

fn wait_for_the_memory(entry: &mut Texture) {
    if entry.sync[0] == SYNC_NONE {
        entry.sync[0] = SYNC_ALL;
    }
}

fn ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b || a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES {
        return true;
    }
    let a_single = a[1] == 0;
    let b_single = b[1] == 0;
    if a_single && b_single {
        return a[0] == b[0];
    }
    if a_single || b_single {
        return true;
    }
    a[0] < b[0].saturating_add(b[1])
        && b[0] < a[0].saturating_add(a[1])
        && a[2] < b[2].saturating_add(b[3].max(1))
        && b[2] < a[2].saturating_add(a[3].max(1))
}

fn chain_end(textures: &[Texture], i: usize) -> Option<usize> {
    let t = textures[i];
    if textures.len() == 1 {
        return (t.layout[1] != LAYOUT_UNDEFINED).then_some(i);
    }
    let of = |e: &Texture| e.resource == t.resource;
    if textures.iter().any(|e| of(e) && e.sub != t.sub && ranges_overlap(t.sub, e.sub)) {
        return None;
    }
    let last = textures.iter().rposition(|e| of(e) && e.sub == t.sub)?;
    (textures[last].layout[1] != LAYOUT_UNDEFINED).then_some(last)
}

/// Whether the zeros given to a picked entry (`first`) whose chain ends in
/// `fin` can be ordered ahead of what uses the texture next (W10A-3, adapted
/// from `VIBox/VIBox` `38e7a8a8`, GPL-3.0-or-later, matching `Delusion Native
/// Trial` 9.6). The restore barrier carries the sync the title's last entry
/// names after: with `SYNC_NONE` nothing the title records later waits for the
/// zeros, and an entry that is one half of a `SYNC_SPLIT` barrier cannot be
/// rewritten without its matching half. Those stand untouched and are counted
/// by [`unorderable_skipped`].
#[inline]
fn orderable(first: &Texture, fin: &Texture) -> bool {
    fin.sync[1] != SYNC_NONE
        && ![first.sync[0], first.sync[1], fin.sync[0], fin.sync[1]].contains(&SYNC_SPLIT)
}

static UNORDERABLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Picked copy-zero entries left as the title states them because the zeros
/// could not be ordered ([`orderable`]), since start-up.
#[allow(dead_code)]
pub(crate) fn unorderable_skipped() -> u64 {
    UNORDERABLE.load(std::sync::atomic::Ordering::Relaxed)
}

fn note_unorderable() {
    if UNORDERABLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        tracing::info!(
            "alias pool: a texture the title discards into use is left holding what shares its memory, its entry has no \
             sync after or is one half of a split barrier (said once, counted)"
        );
    }
}

/// Clean-room in-place UAV zero-clear classification for alias-pool resources (`WL-S09`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UavZeroClearKind {
    Uint(u32),
    Float(u32),
}

const UAV_CLEAR_SLOTS: u32 = 1024;
const UAV_CLEAR_MAX_MIPS_PER_CALL: u32 = 16;

/// Exact `R32_UINT` element count for clearing a buffer UAV in place with `0` `VIEW_SLACK`
/// (never adds `TYPED_SRV_VIEW_SLACK_BYTES`, preventing out-of-bounds zero writes).
#[inline]
fn uav_buffer_clear_elements(byte_len: u64) -> Option<u32> {
    if byte_len == 0 || byte_len % 4 != 0 {
        return None;
    }
    u32::try_from(byte_len / 4).ok()
}

/// Cached per-DXGI-format `D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE` query.
fn uav_typed_store_supported(format: u32) -> bool {
    use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    static ANSWERS: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
    let Some(slot) = ANSWERS.get(format as usize) else {
        return false;
    };
    let seen = slot.load(Relaxed);
    if seen != 0 {
        return seen == 2;
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    // SAFETY: plain CheckFeatureSupport query on a live device.
    let ok = unsafe {
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::from_mut(&mut support).cast(),
                std::mem::size_of::<D3D12_FEATURE_DATA_FORMAT_SUPPORT>() as u32,
            )
            .is_ok()
    };
    let yes = ok && (support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0) != 0;
    slot.store(if yes { 2 } else { 1 }, Relaxed);
    yes
}

/// Pure eligibility classifier deciding whether a resource can be zeroed in place
/// via `ClearUnorderedAccessViewUint`/`Float` or must fall back to `CopyZero` (`WL-S09`).
fn uav_zero_clear_kind_with(
    made_flags: u32,
    raw_fmt: i32,
    raw_dim: i32,
    samples: u32,
    total_mips: u32,
    sub: [u32; 6],
    poison: bool,
    buf_byte_len: Option<u64>,
    typed_store_ok: impl Fn(u32) -> bool,
) -> Option<UavZeroClearKind> {
    const ALLOW_UAV: u32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
    const ALLOW_DS: u32 = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32;
    if poison {
        return None;
    }
    if (made_flags & ALLOW_UAV) == 0 || (made_flags & ALLOW_DS) != 0 || samples > 1 {
        return None;
    }
    let dim = D3D12_RESOURCE_DIMENSION(raw_dim);
    if dim == D3D12_RESOURCE_DIMENSION_BUFFER {
        if raw_fmt != 0 || buf_byte_len.and_then(uav_buffer_clear_elements).is_none() {
            return None;
        }
        return Some(UavZeroClearKind::Uint(42));
    }
    if !matches!(
        dim,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D
            | D3D12_RESOURCE_DIMENSION_TEXTURE2D
            | D3D12_RESOURCE_DIMENSION_TEXTURE3D
    ) {
        return None;
    }
    let mips = total_mips.max(1);
    let num_mips = if sub[0] == ALL_SUBRESOURCES {
        mips
    } else if sub[1] == 0 {
        1
    } else {
        sub[1].min(mips)
    };
    if num_mips == 0 || num_mips > UAV_CLEAR_MAX_MIPS_PER_CALL {
        return None;
    }
    let kind = match raw_fmt {
        // Typeless bit-exact same-width aliases -> UINT view for zero clear.
        1 => UavZeroClearKind::Uint(3),   // R32G32B32A32
        9 => UavZeroClearKind::Uint(12),  // R16G16B16A16
        15 => UavZeroClearKind::Uint(17), // R32G32
        23 => UavZeroClearKind::Uint(25), // R10G10B10A2
        27 => UavZeroClearKind::Uint(30), // R8G8B8A8
        33 => UavZeroClearKind::Uint(36), // R16G16
        39 => UavZeroClearKind::Uint(42), // R32
        48 => UavZeroClearKind::Uint(50), // R8G8
        53 => UavZeroClearKind::Uint(57), // R16
        60 => UavZeroClearKind::Uint(62), // R8
        // Concrete UINT formats -> ClearUnorderedAccessViewUint.
        3 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => UavZeroClearKind::Uint(raw_fmt as u32),
        // Concrete FLOAT / UNORM / SNORM formats -> ClearUnorderedAccessViewFloat.
        2 | 10 | 11 | 13 | 16 | 24 | 26 | 28 | 31 | 34 | 35 | 37 | 41 | 49 | 51 | 54 | 56
        | 58 | 61 | 63 => UavZeroClearKind::Float(raw_fmt as u32),
        _ => return None,
    };
    let fmt = match kind {
        UavZeroClearKind::Uint(f) | UavZeroClearKind::Float(f) => f,
    };
    typed_store_ok(fmt).then_some(kind)
}

fn uav_zero_clear_kind_for(
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    poison: bool,
) -> Option<UavZeroClearKind> {
    let (made_flags, raw_fmt, raw_dim, samples, total_mips, _) = host_tex.desc_meta();
    let buf_byte_len = (D3D12_RESOURCE_DIMENSION(raw_dim) == D3D12_RESOURCE_DIMENSION_BUFFER)
        // SAFETY: plain query on a live buffer resource.
        .then(|| unsafe { host_tex.texture.GetDesc() }.Width);
    uav_zero_clear_kind_with(
        made_flags,
        raw_fmt,
        raw_dim,
        samples,
        total_mips,
        sub,
        poison,
        buf_byte_len,
        uav_typed_store_supported,
    )
}

/// Builds the `(there, back)` barrier pair bracketing either an in-place UAV
/// zero clear (`LAYOUT_UNORDERED_ACCESS` / `SYNC_CLEAR_UAV`) or a `CopyZero`
/// staging copy (`LAYOUT_COPY_DEST` / `SYNC_COPY`).
fn zero_clear_pair(
    t: Texture,
    after_sync: u32,
    after_access: u32,
    uav_clear: bool,
) -> (Texture, Texture) {
    if uav_clear {
        let uav_layout = if matches!(
            t.layout[1],
            LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS
        ) {
            t.layout[1]
        } else {
            LAYOUT_UNORDERED_ACCESS
        };
        let there = Texture {
            sync: [SYNC_ALL, SYNC_CLEAR_UAV],
            access: [after_access, ACCESS_UNORDERED_ACCESS],
            layout: [t.layout[1], uav_layout],
            flags: 0,
            ..t
        };
        let back = Texture {
            sync: [SYNC_CLEAR_UAV, after_sync],
            access: [ACCESS_UNORDERED_ACCESS, after_access],
            layout: [uav_layout, t.layout[1]],
            flags: 0,
            ..t
        };
        (there, back)
    } else {
        let there = Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [after_access, ACCESS_COPY_DEST],
            layout: [t.layout[1], LAYOUT_COPY_DEST],
            flags: 0,
            ..t
        };
        let back = Texture {
            sync: [SYNC_COPY, after_sync],
            access: [ACCESS_COPY_DEST, after_access],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        };
        (there, back)
    }
}

struct UavZeroClearer {
    visible: ID3D12DescriptorHeap,
    hidden: ID3D12DescriptorHeap,
    step: usize,
    next: std::sync::atomic::AtomicU64,
}

fn uav_clearer() -> Option<&'static UavZeroClearer> {
    static CLEARER: std::sync::OnceLock<Option<UavZeroClearer>> = std::sync::OnceLock::new();
    CLEARER
        .get_or_init(|| {
            let host = crate::host::host()?;
            let make = |flags| {
                let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: UAV_CLEAR_SLOTS,
                    Flags: flags,
                    NodeMask: 0,
                };
                // SAFETY: plain descriptor heap creation on live device.
                unsafe { host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&desc) }
            };
            let made = || -> windows::core::Result<UavZeroClearer> {
                Ok(UavZeroClearer {
                    visible: make(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)?,
                    hidden: make(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)?,
                    // SAFETY: plain descriptor increment query on live device.
                    step: unsafe {
                        host.device
                            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                    } as usize,
                    next: std::sync::atomic::AtomicU64::new(0),
                })
            };
            made()
                .inspect_err(|error| {
                    tracing::warn!(%error, "alias pool: UAV zero-clear heap unavailable, falling back to CopyZero")
                })
                .ok()
        })
        .as_ref()
}

/// Clears an eligible UAV-capable alias-pool texture or buffer in place via
/// `ClearUnorderedAccessViewUint`/`Float` with `0` `VIEW_SLACK` (`WL-S09`).
/// Callers on a `HostList` must mark heaps lost (`mark_heaps_and_compute_lost`)
/// whenever this returns `true`.
fn clear_uav_zero_on(
    list: &ID3D12GraphicsCommandList,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    kind: UavZeroClearKind,
    bind_heap: bool,
) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let Some(clearer) = uav_clearer() else {
        return false;
    };
    let Some(host) = crate::host::host() else {
        return false;
    };
    let (_, _, raw_dim, _, total_mips, total_slices) = host_tex.desc_meta();
    let dim = D3D12_RESOURCE_DIMENSION(raw_dim);
    let format = DXGI_FORMAT(match kind {
        UavZeroClearKind::Uint(f) | UavZeroClearKind::Float(f) => f as i32,
    });
    let image = &host_tex.texture;
    let mut need_bind = bind_heap;
    let mut recorded = false;
    let emit_view = |view: &D3D12_UNORDERED_ACCESS_VIEW_DESC, need_bind: &mut bool| {
        let slot = clearer.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            % u64::from(UAV_CLEAR_SLOTS);
        let off = (slot as usize) * clearer.step;
        // SAFETY: plain handle queries on live process-lifetime heaps.
        let (visible, hidden, gpu) = unsafe {
            (
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: clearer.visible.GetCPUDescriptorHandleForHeapStart().ptr + off,
                },
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: clearer.hidden.GetCPUDescriptorHandleForHeapStart().ptr + off,
                },
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: clearer.visible.GetGPUDescriptorHandleForHeapStart().ptr + off as u64,
                },
            )
        };
        // SAFETY: open direct list, live UAV-capable resource held by caller, process-lived heaps.
        unsafe {
            host.device
                .CreateUnorderedAccessView(image, None::<&ID3D12Resource>, Some(view), visible);
            host.device
                .CreateUnorderedAccessView(image, None::<&ID3D12Resource>, Some(view), hidden);
            if *need_bind {
                list.SetDescriptorHeaps(&[Some(clearer.visible.clone())]);
                *need_bind = false;
            }
            match kind {
                UavZeroClearKind::Uint(_) => {
                    list.ClearUnorderedAccessViewUint(gpu, hidden, image, &[0u32; 4], &[]);
                }
                UavZeroClearKind::Float(_) => {
                    list.ClearUnorderedAccessViewFloat(gpu, hidden, image, &[0.0f32; 4], &[]);
                }
            }
        }
    };
    if dim == D3D12_RESOURCE_DIMENSION_BUFFER {
        // SAFETY: plain query on a live buffer resource.
        let byte_len = unsafe { image.GetDesc() }.Width;
        let Some(num_elements) = uav_buffer_clear_elements(byte_len) else {
            return false;
        };
        let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: num_elements,
                    StructureByteStride: 0,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            },
        };
        emit_view(&view, &mut need_bind);
        return true;
    }
    let (mip_range, slice_range) = clear_ranges(total_mips, total_slices, sub);
    let first_slice = slice_range.start;
    let slice_count = slice_range.end.saturating_sub(slice_range.start);
    if slice_count == 0 {
        return false;
    }
    let depth0 = u32::from(host_tex.desc_extent().2);
    for mip in mip_range {
        let view = match dim {
            D3D12_RESOURCE_DIMENSION_TEXTURE1D if total_slices > 1 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1DARRAY,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_UAV {
                        MipSlice: mip,
                        FirstArraySlice: first_slice,
                        ArraySize: slice_count,
                    },
                },
            },
            D3D12_RESOURCE_DIMENSION_TEXTURE1D => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE1D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_UAV { MipSlice: mip },
                },
            },
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if total_slices > 1 => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                        MipSlice: mip,
                        FirstArraySlice: first_slice,
                        ArraySize: slice_count,
                        PlaneSlice: 0,
                    },
                },
            },
            D3D12_RESOURCE_DIMENSION_TEXTURE2D => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV { MipSlice: mip, PlaneSlice: 0 },
                },
            },
            D3D12_RESOURCE_DIMENSION_TEXTURE3D => D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE3D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture3D: D3D12_TEX3D_UAV {
                        MipSlice: mip,
                        FirstWSlice: 0,
                        WSize: depth0.checked_shr(mip).unwrap_or(1).max(1),
                    },
                },
            },
            _ => return false,
        };
        emit_view(&view, &mut need_bind);
        recorded = true;
    }
    recorded
}

#[allow(clippy::too_many_arguments)]
fn copied_batch_with_uav_into(
    textures: &mut [Texture],
    copied: &[(usize, usize)],
    copies: &[std::sync::Arc<crate::resource::HostTexture>],
    copy_poison: &[bool],
    uav_clear_ok: bool,
    there: &mut Vec<Texture>,
    back: &mut Vec<Texture>,
    copy_indices: &mut Vec<usize>,
    picked: &mut Vec<usize>,
    uav_kinds: &mut Vec<Option<UavZeroClearKind>>,
    seen: &mut crate::host::FastMap<usize, (usize, u8)>,
    widened_sync: &mut Vec<(usize, u32)>,
) {
    there.clear();
    back.clear();
    copy_indices.clear();
    picked.clear();
    uav_kinds.clear();
    if copied.is_empty() {
        return;
    }
    // O(N) fast path when a barrier batch has > 4 texture transitions: most
    // resources appear once in `textures`, avoiding O(N * M) `chain_end` +
    // `there.iter().any(...)` scans (`~145M` PGO blocks in large discard batches).
    let use_index = textures.len() > 4;
    if use_index {
        seen.clear();
        for (idx, tex) in textures.iter().enumerate() {
            let res = tex.resource as usize;
            seen.entry(res).and_modify(|e| e.1 = 2).or_insert((idx, 0));
        }
    }
    for (pos, &(i, copy_idx)) in copied.iter().enumerate() {
        let last = if use_index {
            let res = textures[i].resource as usize;
            match seen.get_mut(&res) {
                Some(&mut (idx, ref mut state @ 0)) => {
                    *state = 1;
                    if textures[idx].layout[1] == LAYOUT_UNDEFINED {
                        continue;
                    }
                    idx
                }
                Some(&mut (_, 1)) => continue,
                _ => {
                    let Some(last) = chain_end(textures, i) else { continue };
                    let t = textures[last];
                    if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
                        continue;
                    }
                    last
                }
            }
        } else {
            let Some(last) = chain_end(textures, i) else { continue };
            let t = textures[last];
            if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
                continue;
            }
            last
        };
        let t = textures[last];
        if !orderable(&textures[i], &t) {
            note_unorderable();
            continue;
        }
        wait_for_the_memory(&mut textures[i]);
        let (after_sync, after_access) = post_zero_after(t.sync[1], t.access[1]);
        if after_sync != t.sync[1] {
            textures[last].sync[1] = after_sync;
            textures[last].access[1] = after_access;
            widened_sync.push((last, after_sync));
        }
        let poison = copy_poison.get(pos).copied().unwrap_or(false);
        let uav_kind = if uav_clear_ok {
            copies
                .get(copy_idx)
                .and_then(|tex| uav_zero_clear_kind_for(tex, t.sub, poison))
        } else {
            None
        };
        let (there_b, back_b) = zero_clear_pair(t, after_sync, after_access, uav_kind.is_some());
        there.push(there_b);
        back.push(back_b);
        copy_indices.push(copy_idx);
        picked.push(pos);
        uav_kinds.push(uav_kind);
    }
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn copied_batch_into(
    textures: &mut [Texture],
    copied: &[(usize, usize)],
    there: &mut Vec<Texture>,
    back: &mut Vec<Texture>,
    copy_indices: &mut Vec<usize>,
    picked: &mut Vec<usize>,
    seen: &mut crate::host::FastMap<usize, (usize, u8)>,
    widened_sync: &mut Vec<(usize, u32)>,
) {
    let mut uav_kinds = Vec::new();
    copied_batch_with_uav_into(
        textures,
        copied,
        &[],
        &[],
        false,
        there,
        back,
        copy_indices,
        picked,
        &mut uav_kinds,
        seen,
        widened_sync,
    );
}

#[cfg(test)]
fn copied_batch(textures: &[Texture], copied: &[usize]) -> (Vec<Texture>, Vec<Texture>) {
    let mut textures_mut = textures.to_vec();
    let pairs: Vec<(usize, usize)> = copied.iter().copied().enumerate().map(|(c, i)| (i, c)).collect();
    let (mut there, mut back, mut idxs, mut picked, mut widened) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut seen = crate::host::FastMap::default();
    copied_batch_into(&mut textures_mut, &pairs, &mut there, &mut back, &mut idxs, &mut picked, &mut seen, &mut widened);
    (there, back)
}

const ZERO_TEXELS: u64 = 8 << 20;

fn zero_texels() -> Option<&'static ID3D12Resource> {
    static ZEROS: std::sync::OnceLock<ID3D12Resource> = std::sync::OnceLock::new();
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    crate::shadow::kept_once(&ZEROS, &FAILED, crate::frame::current(), || {
        let zeros = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
        crate::host::name(&zeros, || "zeros for the alias pool's textures".to_owned());
        Some(zeros)
    })
}

/// Lazily allocated upload buffer filled with `discard_zero::POISON` bit pattern
/// for empirical `LARP_DISCARD_POISON` verification on `Taken::Copied` textures.
fn poison_texels() -> Option<&'static ID3D12Resource> {
    static POISON_BUF: std::sync::OnceLock<ID3D12Resource> = std::sync::OnceLock::new();
    static FAILED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    crate::shadow::kept_once(&POISON_BUF, &FAILED, crate::frame::current(), || {
        let (buf, mapped) = crate::host::host()?.upload_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
        let word = discard_zero::POISON.to_bits();
        let count = (ZERO_TEXELS / 4) as usize;
        // SAFETY: `upload_buffer` returns a mapped writable buffer of `ZERO_TEXELS` bytes (multiple of 4, 64 KiB aligned).
        unsafe {
            debug_assert!(mapped.cast::<u32>().is_aligned());
            std::slice::from_raw_parts_mut(mapped.cast::<u32>(), count).fill(word);
        }
        crate::host::name(&buf, || "poison pattern for alias pool discard verification".to_owned());
        Some(buf)
    })
}

fn zero_boxes(height: u32, depth: u32, pitch: u32) -> impl Iterator<Item = [u32; 4]> {
    let slice = u64::from(height) * u64::from(pitch);
    let (rows, slices) = if slice <= ZERO_TEXELS {
        (height, ZERO_TEXELS / slice.max(1))
    } else {
        (((ZERO_TEXELS / u64::from(pitch).max(1)) as u32).max(1), 1)
    };
    (0..depth).step_by(slices as usize).flat_map(move |z| {
        (0..height)
            .step_by(rows as usize)
            .map(move |y| [y, z, rows.min(height - y), depth.min(z + slices as u32) - z])
    })
}

fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        let (mip, slice) = (sub[0] % mips, (sub[0] / mips) % slices);
        (mip..mip + 1, slice..slice + 1)
    } else {
        (
            sub[0]..sub[0].saturating_add(sub[1]).min(mips),
            sub[2]..sub[2].saturating_add(sub[3].max(1)).min(slices),
        )
    }
}

fn copy_zeros(
    list: &HostList,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    zeros: &ID3D12Resource,
) {
    copy_zeros_on(&list.list7, host_tex, sub, zeros);
}

fn copy_zeros_on(
    list7: &ID3D12GraphicsCommandList7,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    zeros: &ID3D12Resource,
) {
    let Some(host) = crate::host::host() else { return };
    let info = host_tex.copy_zero_info(&host.device);
    let texture = &host_tex.texture;
    let (mip_range, slice_range) = clear_ranges(info.mips, info.slices, sub);
    for slice in slice_range {
        let slice_base = slice * info.mips;
        for mip in mip_range.clone() {
            let index = mip + slice_base;
            let Some(&footprint) = info.footprints.get(index as usize) else {
                continue;
            };
            if footprint.RowPitch == 0 || footprint.Height == 0 || footprint.Depth == 0 {
                continue;
            }
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: borrowed pointer never released by the location struct.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
            };
            for [y, z, height, depth] in zero_boxes(footprint.Height, footprint.Depth, footprint.RowPitch) {
                let placed = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..footprint },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    // SAFETY: as above.
                    pResource: unsafe { std::mem::transmute_copy(zeros) },
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: placed },
                };
                // SAFETY: open direct list, live texture held by list, permanent zero buffer.
                unsafe { list7.CopyTextureRegion(&to, 0, y, z, &from, None) };
            }
        }
    }
}

/// Persistent pre-baked non-shader-visible CPU RTV handle block owned by one
/// [`crate::resource::HostTexture`] (`V3-4.3`), eliminating per-discard
/// `CreateRenderTargetView` COM calls on aliased RT / promoted-UAV zero-clears.
pub(crate) struct PrebakedRtvs {
    slab: u16,
    base: u16,
    count: u16,
    start_ptr: usize,
    step: usize,
    multisampled: bool,
}

impl PrebakedRtvs {
    #[inline(always)]
    fn handle(&self, mip: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
        let idx = if self.multisampled { 0 } else { mip as usize };
        (idx < self.count as usize).then_some(D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start_ptr + idx * self.step,
        })
    }
}

impl Drop for PrebakedRtvs {
    fn drop(&mut self) {
        if self.count > 0 {
            if let Some(pool) = PERSISTENT_RTV_POOL.get() {
                pool.lock().unwrap_or_else(|e| e.into_inner()).free(self.slab, self.base, self.count);
            }
        }
    }
}

struct RtvSlab {
    _heap: ID3D12DescriptorHeap,
    start_ptr: usize,
    next: u16,
}

// SAFETY: D3D12 non-shader-visible CPU descriptor heaps are free-threaded to
// query start pointers and drop from any thread.
unsafe impl Send for RtvSlab {}

struct PersistentRtvPoolState {
    slabs: Vec<RtvSlab>,
    /// Recycled contiguous descriptor ranges `(slab, base, count)`.
    free_ranges: Vec<(u16, u16, u16)>,
    step: usize,
}

impl PersistentRtvPoolState {
    const SLAB_CAP: u16 = 4096;

    fn alloc_range(&mut self, device: &ID3D12Device, count: u16) -> Option<(u16, u16, usize, usize)> {
        if count == 0 || count > Self::SLAB_CAP {
            return None;
        }
        if self.step == 0 {
            // SAFETY: plain device query.
            self.step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize };
            if self.step == 0 {
                return None;
            }
        }
        // Best-fit reuse from freed ranges so steady-state churn never grows slabs.
        let mut best_i: Option<usize> = None;
        let mut best_len = u16::MAX;
        for (i, &(_, _, len)) in self.free_ranges.iter().enumerate() {
            if len >= count && len < best_len {
                best_len = len;
                best_i = Some(i);
                if len == count {
                    break;
                }
            }
        }
        if let Some(i) = best_i {
            let (slab, base, len) = self.free_ranges.swap_remove(i);
            if len > count {
                self.free_ranges.push((slab, base + count, len - count));
            }
            let start_ptr = self.slabs[slab as usize].start_ptr + (base as usize) * self.step;
            return Some((slab, base, start_ptr, self.step));
        }
        if let Some((idx, slab)) = self.slabs.iter_mut().enumerate().rev().find(|(_, s)| Self::SLAB_CAP - s.next >= count) {
            let base = slab.next;
            slab.next += count;
            let start_ptr = slab.start_ptr + (base as usize) * self.step;
            return Some((idx as u16, base, start_ptr, self.step));
        }
        if self.slabs.len() >= u16::MAX as usize {
            return None;
        }
        // SAFETY: plain CPU-only RTV descriptor heap creation on live device.
        let heap = unsafe {
            device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: u32::from(Self::SLAB_CAP),
                ..Default::default()
            })
        }
        .ok()?;
        // SAFETY: plain query on freshly created heap.
        let heap_start = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let slab_idx = self.slabs.len() as u16;
        self.slabs.push(RtvSlab { _heap: heap, start_ptr: heap_start, next: count });
        Some((slab_idx, 0, heap_start, self.step))
    }

    fn free(&mut self, slab: u16, base: u16, count: u16) {
        // Coalesce with an adjacent freed range on the same slab when possible.
        for &mut (s, ref mut b, ref mut l) in &mut self.free_ranges {
            if s != slab {
                continue;
            }
            if *b + *l == base {
                *l += count;
                return;
            }
            if base + count == *b {
                *b = base;
                *l += count;
                return;
            }
        }
        self.free_ranges.push((slab, base, count));
    }
}

static PERSISTENT_RTV_POOL: std::sync::OnceLock<std::sync::Mutex<PersistentRtvPoolState>> =
    std::sync::OnceLock::new();

fn alloc_persistent_rtvs(device: &ID3D12Device, count: u16) -> Option<(u16, u16, usize, usize)> {
    let pool = PERSISTENT_RTV_POOL.get_or_init(|| {
        std::sync::Mutex::new(PersistentRtvPoolState {
            slabs: Vec::new(),
            free_ranges: Vec::new(),
            step: 0,
        })
    });
    pool.lock().unwrap_or_else(|e| e.into_inner()).alloc_range(device, count)
}

fn aliased_rtv_desc(
    dim: D3D12_RESOURCE_DIMENSION,
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
    samples: u32,
    mip: u32,
    first_slice: u32,
    slice_count: u32,
    total_slices: u32,
) -> Option<D3D12_RENDER_TARGET_VIEW_DESC> {
    match dim {
        D3D12_RESOURCE_DIMENSION_TEXTURE2D if samples > 1 => Some(if total_slices > 1 {
            D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2DMSArray: D3D12_TEX2DMS_ARRAY_RTV {
                        FirstArraySlice: first_slice,
                        ArraySize: slice_count,
                    },
                },
            }
        } else {
            D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DMS,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2DMS: D3D12_TEX2DMS_RTV::default(),
                },
            }
        }),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some(if total_slices > 1 {
            D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_RTV {
                        MipSlice: mip,
                        FirstArraySlice: first_slice,
                        ArraySize: slice_count,
                        PlaneSlice: 0,
                    },
                },
            }
        } else {
            D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 },
                },
            }
        }),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Some(D3D12_RENDER_TARGET_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_RTV_DIMENSION_TEXTURE3D,
            Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                Texture3D: D3D12_TEX3D_RTV {
                    MipSlice: mip,
                    FirstWSlice: 0,
                    WSize: u32::MAX,
                },
            },
        }),
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => Some(if total_slices > 1 {
            D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE1DARRAY,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture1DArray: D3D12_TEX1D_ARRAY_RTV {
                        MipSlice: mip,
                        FirstArraySlice: first_slice,
                        ArraySize: slice_count,
                    },
                },
            }
        } else {
            D3D12_RENDER_TARGET_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_RTV_DIMENSION_TEXTURE1D,
                Anonymous: D3D12_RENDER_TARGET_VIEW_DESC_0 {
                    Texture1D: D3D12_TEX1D_RTV { MipSlice: mip },
                },
            }
        }),
        _ => None,
    }
}

fn bake_aliased_rtvs(host: &crate::host::Host, host_tex: &crate::resource::HostTexture) -> Option<PrebakedRtvs> {
    let (_, raw_fmt, raw_dim, samples, total_mips, total_slices) = host_tex.desc_meta();
    let format = clear_rt_format(raw_fmt)?;
    let dim = D3D12_RESOURCE_DIMENSION(raw_dim);
    let multisampled = dim == D3D12_RESOURCE_DIMENSION_TEXTURE2D && samples > 1;
    let count = if multisampled { 1 } else { total_mips.max(1) };
    let count_u16 = u16::try_from(count).ok()?;
    let (slab, base, start_ptr, step) = alloc_persistent_rtvs(&host.device, count_u16)?;
    let prebaked = PrebakedRtvs {
        slab,
        base,
        count: count_u16,
        start_ptr,
        step,
        multisampled,
    };
    let texture = &host_tex.texture;
    for mip in 0..count {
        let rtv_desc = aliased_rtv_desc(dim, format, samples, mip, 0, total_slices, total_slices)?;
        // SAFETY: dedicated persistent slot on live device & texture.
        unsafe { host.device.CreateRenderTargetView(texture, Some(&rtv_desc), prebaked.handle(mip)?) };
    }
    Some(prebaked)
}

thread_local! {
    /// Per-thread RTV heap fallback for rare partial-slice aliased RT clears.
    static ALIASED_RTV_VIEWS: std::cell::RefCell<Option<(ID3D12DescriptorHeap, u32, usize, usize)>> =
        const { std::cell::RefCell::new(None) };
}

fn aliased_rtv_handle(host: &crate::host::Host, capacity: u32, slot: u32) -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    ALIASED_RTV_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, held, _, _)| *held < capacity) {
            let want = capacity.max(16);
            // SAFETY: plain heap creation on live device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: want,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return None };
            // SAFETY: plain queries on freshly created heap and live device.
            let (start, step) = unsafe {
                (
                    made.GetCPUDescriptorHandleForHeapStart().ptr,
                    host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize,
                )
            };
            *views = Some((made, want, start, step));
        }
        let &(_, _, start, step) = views.as_ref()?;
        Some(D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + (slot as usize) * step })
    })
}

/// Maps a typeless DXGI format to a concrete render-target format of the same
/// bit width so `ClearRenderTargetView([0, 0, 0, 0])` zeroes all bits via
/// hardware fast-clear. Returns `None` for non-RTV-renderable formats
/// (unknown, 96-bit RGB, depth/stencil, R1, R9G9B9E5, YUV/planar, block-compressed,
/// XR-bias, sampler-feedback, and undefined/negative values).
fn clear_rt_format(dxgi: i32) -> Option<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    let resolved = match dxgi {
        1 => 2,   // R32G32B32A32_TYPELESS -> R32G32B32A32_FLOAT
        9 => 10,  // R16G16B16A16_TYPELESS -> R16G16B16A16_FLOAT
        15 => 16, // R32G32_TYPELESS -> R32G32_FLOAT
        23 => 24, // R10G10B10A2_TYPELESS -> R10G10B10A2_UNORM
        27 => 28, // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
        33 => 34, // R16G16_TYPELESS -> R16G16_FLOAT
        39 => 41, // R32_TYPELESS -> R32_FLOAT
        48 => 49, // R8G8_TYPELESS -> R8G8_UNORM
        53 => 54, // R16_TYPELESS -> R16_FLOAT
        60 => 61, // R8_TYPELESS -> R8_UNORM
        90 => 87, // B8G8R8A8_TYPELESS -> B8G8R8A8_UNORM
        92 => 88, // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM
        // Concrete RTV-renderable formats only (single source of truth shared
        // with `clearable_rt_format` / `taken`, `BNT-002`).
        concrete @ (2..=4
        | 10..=14
        | 16..=18
        | 24..=26
        | 28..=32
        | 34..=38
        | 41..=43
        | 49..=52
        | 54
        | 56..=59
        | 61..=65
        | 85..=88
        | 91
        | 93
        | 115) => concrete,
        _ => return None,
    };
    Some(DXGI_FORMAT(resolved))
}

/// Resolves an enhanced-barrier subresource range (`[index_or_first_mip, num_mips,
/// first_slice, num_slices, first_plane, num_planes]`) into `(mip_range, first_slice,
/// slice_count)` clamped to `(total_mips, total_slices)`.
/// Verifies that `(tex_raw, sub)` still ends in a `DiscardResource`-legal layout
/// (`LAYOUT_RENDER_TARGET | LAYOUT_DEPTH_STENCIL_WRITE`) after all entries in
/// `textures` and `post_clear_barriers` execute (skipping if a later or coalesced
/// entry transitioned any overlapping subresource to `SHADER_RESOURCE`,
/// `DIRECT_QUEUE_GENERIC_READ`, etc., eliminating D3D12 Debug `id=1334`).
#[inline]
fn birth_discard_still_legal(
    tex_raw: *mut core::ffi::c_void,
    sub: [u32; 6],
    textures: &[Texture],
    post_clear_barriers: &[Texture],
) -> bool {
    let is_discard_layout = |l: u32| matches!(l, LAYOUT_RENDER_TARGET | LAYOUT_DEPTH_STENCIL_WRITE);
    let mut saw_covering_rt_dsw = false;
    let mut any_overlap_left_rt_dsw = false;
    for t in textures.iter().chain(post_clear_barriers.iter()) {
        if t.resource != tex_raw || !sub_ranges_overlap(t.sub, sub) {
            continue;
        }
        if is_discard_layout(t.layout[1]) {
            if range_covers(t.sub, sub) {
                saw_covering_rt_dsw = true;
                any_overlap_left_rt_dsw = false;
            }
        } else {
            any_overlap_left_rt_dsw = true;
        }
    }
    saw_covering_rt_dsw && !any_overlap_left_rt_dsw
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BirthDiscardTarget {
    Whole,
    SingleRange {
        first_sub: u32,
        num_subs: u32,
    },
    PerSlice {
        first_mip: u32,
        num_mips: u32,
        first_slice: u32,
        num_slices: u32,
        first_plane: u32,
        num_planes: u32,
        mips: u32,
        array_size: u32,
    },
}

/// Maps a D3D12 Enhanced Barrier subresource spec `sub` onto exact
/// `ID3D12GraphicsCommandList::DiscardResource` subresource region(s) so partial
/// mip/slice/plane transitions never discard un-transitioned sibling subresources (`id=1334`).
#[inline]
fn birth_discard_target(
    sub: [u32; 6],
    raw_dim: i32,
    total_mips: u32,
    total_slices: u32,
) -> BirthDiscardTarget {
    let mips = total_mips.max(1);
    let array_size = if D3D12_RESOURCE_DIMENSION(raw_dim) == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        total_slices.max(1)
    };
    if sub[1] == 0 {
        if sub[0] == ALL_SUBRESOURCES {
            return BirthDiscardTarget::Whole;
        }
        return BirthDiscardTarget::SingleRange { first_sub: sub[0], num_subs: 1 };
    }
    let first_mip = sub[0].min(mips - 1);
    let num_mips = sub[1].min(mips - first_mip).max(1);
    let first_slice = sub[2].min(array_size - 1);
    let num_slices = sub[3].min(array_size - first_slice).max(1);
    let first_plane = sub[4];
    let num_planes = sub[5].max(1);
    if num_planes == 1 && num_slices == 1 {
        BirthDiscardTarget::SingleRange {
            first_sub: first_plane * mips * array_size + first_slice * mips + first_mip,
            num_subs: num_mips,
        }
    } else if num_planes == 1 && first_mip == 0 && num_mips == mips {
        BirthDiscardTarget::SingleRange {
            first_sub: first_plane * mips * array_size + first_slice * mips,
            num_subs: num_slices * mips,
        }
    } else if first_mip == 0 && num_mips == mips && first_slice == 0 && num_slices == array_size {
        BirthDiscardTarget::SingleRange {
            first_sub: first_plane * mips * array_size,
            num_subs: num_planes * mips * array_size,
        }
    } else {
        BirthDiscardTarget::PerSlice {
            first_mip,
            num_mips,
            first_slice,
            num_slices,
            first_plane,
            num_planes,
            mips,
            array_size,
        }
    }
}

fn clear_subresource_bounds(sub: [u32; 6], total_mips: u32, total_slices: u32) -> (std::ops::Range<u32>, u32, u32) {
    let total_mips = total_mips.max(1);
    let total_slices = total_slices.max(1);
    if sub[1] == 0 {
        if sub[0] == ALL_SUBRESOURCES {
            (0..total_mips, 0, total_slices)
        } else {
            let mip = (sub[0] % total_mips).min(total_mips - 1);
            let slice = (sub[0] / total_mips).min(total_slices - 1);
            (mip..mip + 1, slice, 1)
        }
    } else {
        let first_mip = sub[0].min(total_mips - 1);
        let num_mips = sub[1].min(total_mips - first_mip).max(1);
        let first_slice = sub[2].min(total_slices - 1);
        let num_slices = sub[3].min(total_slices - first_slice).max(1);
        (first_mip..first_mip + num_mips, first_slice, num_slices)
    }
}

/// Issues a hardware zero-clear on an aliased `poolheap` render target acquired
/// from `LAYOUT_UNDEFINED` / `DISCARD` so unwritten pixels match freshly zeroed
/// committed resources instead of inheriting stale sibling VRAM (`#8080FF`).
fn clear_aliased_rt_prebaked(
    list: &ID3D12GraphicsCommandList,
    host_tex: &crate::resource::HostTexture,
    sub: [u32; 6],
    poison: bool,
) -> bool {
    let Some(host) = crate::host::host() else { return true };
    let (_, raw_fmt, _, _, total_mips, total_slices) = host_tex.desc_meta();
    if clear_rt_format(raw_fmt).is_none() {
        return true;
    }
    let (mips, first_slice, slice_count) = clear_subresource_bounds(sub, total_mips, total_slices);
    if first_slice != 0 || slice_count != total_slices {
        return false;
    }
    let zero = if poison {
        [discard_zero::POISON; 4]
    } else {
        host_tex.clear_color().unwrap_or([0.0f32; 4])
    };
    let Some(prebaked) = host_tex.aliased_rtvs().get_or_init(|| bake_aliased_rtvs(host, host_tex)).as_ref() else {
        return false;
    };
    if prebaked.multisampled {
        if let Some(handle) = prebaked.handle(0) {
            // SAFETY: texture is in LAYOUT_RENDER_TARGET on a direct list; handle is pre-baked.
            unsafe { list.ClearRenderTargetView(handle, &zero, None) };
        }
    } else {
        for mip in mips {
            if let Some(handle) = prebaked.handle(mip) {
                // SAFETY: texture is in LAYOUT_RENDER_TARGET on a direct list; handle is pre-baked.
                unsafe { list.ClearRenderTargetView(handle, &zero, None) };
            }
        }
    }
    true
}

fn clear_aliased_rt(list: &HostList, host_tex: &crate::resource::HostTexture, sub: [u32; 6], poison: bool) {
    if clear_aliased_rt_prebaked(&list.list, host_tex, sub, poison) {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    let (_, raw_fmt, raw_dim, samples, total_mips, total_slices) = host_tex.desc_meta();
    let Some(format) = clear_rt_format(raw_fmt) else { return };
    let dim = D3D12_RESOURCE_DIMENSION(raw_dim);
    let (mips, first_slice, slice_count) = clear_subresource_bounds(sub, total_mips, total_slices);
    let zero = if poison {
        [discard_zero::POISON; 4]
    } else {
        host_tex.clear_color().unwrap_or([0.0f32; 4])
    };
    let texture = &host_tex.texture;
    if dim == D3D12_RESOURCE_DIMENSION_TEXTURE2D && samples > 1 {
        let Some(rtv_desc) =
            aliased_rtv_desc(dim, format, samples, 0, first_slice, slice_count, total_slices)
        else {
            return;
        };
        let handle = host.rtv(0, Some(texture), Some(&rtv_desc));
        // SAFETY: texture is in LAYOUT_RENDER_TARGET on a direct list.
        unsafe { list.list.ClearRenderTargetView(handle, &zero, None) };
    } else {
        let cap = (mips.end - mips.start).max(1);
        for (slot, mip) in mips.enumerate() {
            let Some(rtv_desc) =
                aliased_rtv_desc(dim, format, samples, mip, first_slice, slice_count, total_slices)
            else {
                return;
            };
            if let Some(handle) = aliased_rtv_handle(host, cap, slot as u32) {
                // SAFETY: dedicated slot in thread-local RTV heap; texture in LAYOUT_RENDER_TARGET.
                unsafe {
                    host.device.CreateRenderTargetView(texture, Some(&rtv_desc), handle);
                    list.list.ClearRenderTargetView(handle, &zero, None);
                }
            }
        }
    }
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
/// A queued legacy texture transition for batching (`#2112` / `P12B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Transition {
    pub(crate) resource: usize,
    pub(crate) sub: u32,
    pub(crate) before: u32,
    pub(crate) after: u32,
}

fn batch_transitions_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_BATCH_TRANSITIONS").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
        })
    })
}

/// Splits legacy texture transitions into minimal runs where no resource repeats
/// within a single run (preserving sequential ordering on the same texture) and
/// each run stays within [`MOST_RECORDS`].
fn transition_runs(items: &[Transition]) -> Vec<std::ops::Range<usize>> {
    let mut runs = Vec::new();
    let mut start = 0usize;
    while start < items.len() {
        let mut end = start + 1;
        while end < items.len() && end - start < MOST_RECORDS as usize {
            let r = items[end].resource;
            if items[start..end].iter().any(|t| t.resource == r) {
                break;
            }
            end += 1;
        }
        runs.push(start..end);
        start = end;
    }
    runs
}

/// Maps one legacy Xbox/D3D12 `D3D12_RESOURCE_STATES` value to an exact
/// `(sync, access, layout)` triple for [`with_transition_group`] / [`title_transition`].
/// Strips only Xbox compression hint bits (`pc_state`), never buffer-only bits, so
/// combined states like `PIXEL_SHADER_RESOURCE | VERTEX_AND_CONSTANT_BUFFER` or
/// `GENERIC_READ` fall back conservatively to `(SYNC_ALL, ACCESS_COMMON, layout)`.
#[inline]
fn transition_record_side(raw_state: u32) -> (u32, u32, u32) {
    let pc = crate::host::pc_state(raw_state);
    match pc {
        0x4 => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET),
        0x8 => (
            SYNC_ALL_SHADING | SYNC_CLEAR_UAV,
            ACCESS_UNORDERED_ACCESS,
            LAYOUT_UNORDERED_ACCESS,
        ),
        0x10 => (
            SYNC_DEPTH_STENCIL,
            ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ,
            LAYOUT_DEPTH_STENCIL_WRITE,
        ),
        0x20 => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_READ),
        0x40 => (SYNC_NON_PIXEL_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE),
        0x80 => (SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE),
        0xc0 => (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE),
        0x400 => (SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_COPY_DEST),
        0x800 => (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE),
        0x1000 => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST, LAYOUT_RESOLVE_DEST),
        0x2000 => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE, LAYOUT_RESOLVE_SOURCE),
        0x100_0000 => (
            SYNC_PIXEL_SHADING,
            ACCESS_SHADING_RATE_SOURCE,
            LAYOUT_SHADING_RATE_SOURCE,
        ),
        _ => (SYNC_ALL, ACCESS_COMMON, state_layout(raw_state)),
    }
}

#[inline]
fn transition_texture_record(resource: usize, sub: u32, before: u32, after: u32) -> TextureRecord {
    let (s0, a0, l0) = transition_record_side(before);
    let (s1, a1, l1) = transition_record_side(after);
    TextureRecord {
        sync: [s0, s1],
        access: [a0, a1],
        layout: [l0, l1],
        resource,
        sub: [sub, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    }
}

/// Emits legacy texture transitions as `D3D12_BARRIER_GROUP` calls matching
/// [`title_transitions`] ordering and batching rules.
fn with_transition_group(items: &[Transition], mut emit: impl FnMut(u32, *const u8)) {
    if items.is_empty() {
        return;
    }
    if items.len() == 1 || !batch_transitions_enabled() {
        for t in items {
            let record = transition_texture_record(t.resource, t.sub, t.before, t.after);
            let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
            emit(1, std::ptr::from_ref(&group).cast());
        }
        return;
    }
    thread_local! {
        static RECORDS: std::cell::RefCell<Vec<TextureRecord>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    for run in transition_runs(items) {
        RECORDS.with_borrow_mut(|recs| {
            recs.clear();
            recs.reserve(run.len());
            for t in &items[run] {
                recs.push(transition_texture_record(t.resource, t.sub, t.before, t.after));
            }
            let group = Group {
                kind: GROUP_TEXTURE,
                count: recs.len() as u32,
                records: recs.as_ptr().cast(),
            };
            emit(1, std::ptr::from_ref(&group).cast());
        });
    }
}

/// Batched legacy texture transitions (`ResourceBarrier` -> one enhanced
/// `GROUP_TEXTURE` call per non-overlapping run via [`title_groups`]).
pub(crate) fn title_transitions(list: &HostList, items: &[Transition]) {
    with_transition_group(items, |count, ptr| {
        title_groups(list, count, ptr);
    });
}

pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    let record = transition_texture_record(resource, subresource, before, after);
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// Compute shader summing the exposure histograms (`12-funk-larp deb3486` / `#1156`,
/// `20-tequila f8be5fa3` `W22A-10`: `COMPUTE/UAV -> COMPUTE/(UAV|READ)` default-ON
/// across NVIDIA/AMD/Intel; `LARP_EXPOSURE_WAIT=0` kill-switch).
const EXPOSURE_SUMS: &str = "214cae4f6e1ef745";

const EXPOSURE_WAIT: Global = Global {
    sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
    access: [
        ACCESS_UNORDERED_ACCESS,
        ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE,
    ],
};

fn exposure_wait_asked() -> Option<bool> {
    static ASKED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        std::env::var("LARP_EXPOSURE_WAIT").ok().and_then(|v| {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "on" | "true" | "yes" => Some(true),
                "0" | "off" | "false" | "no" => Some(false),
                _ => None,
            }
        })
    })
}

fn exposure_waits(asked: Option<bool>, _intel: bool, hash: &str) -> bool {
    asked.unwrap_or(true) && hash.eq_ignore_ascii_case(EXPOSURE_SUMS)
}

/// Fast-path gate: default-ON across NVIDIA/AMD/Intel (`LARP_EXPOSURE_WAIT=0` disables).
#[inline]
pub(crate) fn exposure_wait_active() -> bool {
    exposure_wait_asked().unwrap_or(true)
}

/// Returns true iff `hash` is the exposure histogram sum compute shader (`214cae4f6e1ef745`)
/// guarded by [`exposure_wait`].
#[inline]
pub(crate) fn is_exposure_sums(hash: &str) -> bool {
    hash.eq_ignore_ascii_case(EXPOSURE_SUMS)
}

/// Inserts a scoped `COMPUTE/UAV -> COMPUTE/(UAV|READ)` global barrier ahead of
/// `214cae4f6e1ef745` (`W22A-10`, `20-tequila f8be5fa3`) to prevent runaway white
/// exposure after scene cuts on NVIDIA/AMD/Intel (`LARP_EXPOSURE_WAIT=0` disables).
pub(crate) fn exposure_wait(list: &HostList, hash: &str) {
    if !exposure_waits(exposure_wait_asked(), crate::host::is_intel_vendor(), hash) {
        return;
    }
    loom::dispatch(list);
    list.note_barriers(&[EXPOSURE_WAIT], &[], &[]);
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| format!("wait (ours, before exposure histogram sums): global {}", EXPOSURE_WAIT.text()));
        crate::passes::by(stats::SITE_SYNC);
    }
    record_for_list(list, &[EXPOSURE_WAIT], &[], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// Records a full global barrier (`SYNC_ALL` / `ACCESS_COMMON`, [`FULL`]) on
/// `list`, flushing any buffered loom barriers cleanly: orders the
/// far-structure ray-tracing gathers on AMD RDNA 2/3/4 and Intel Arc
/// (`crate::rtgather`, `45-larp-frontier 44bb4db`, W11A-11).
#[cold]
#[inline(never)]
pub(crate) fn full(list: &HostList) {
    if (barrier_flags() & BF_DEDUP_GLOBAL) != 0
        && !list.loom.has_pending_or_owed_or_rt()
        && list.last_global_barrier().is_some_and(|prev| global_subsumed_by(FULL, prev))
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| format!("wait (ours, around RT gather): global {}", FULL.text()));
        recorded(list, stats::SITE_SYNC);
        crate::passes::by(stats::SITE_SYNC);
    }
    list.mark_gpu_barrier_work();
    list.note_barriers(&[FULL], &[], &[]);
    list.set_stage_state(advance_stage_state_on_global(list.stage_state(), FULL));
    graph::bump_cross_list_epoch();
    if loom::flush_with_global(list, FULL) {
        list.set_last_global_barrier(FULL);
        list.loom.set_after_full(true);
        return;
    }
    loom::work(list);
    record_for_list(list, &[FULL], &[], &[]);
    list.set_last_global_barrier(FULL);
    list.loom.set_after_full(true);
}

/// W4A (`crate::cullfirst::cull_wait_chain`): inserts a full global barrier
/// before/after culling compute shaders when `LARP_CULL_WAIT_CHAIN=1` (diagnostic
/// mode verifying whether a culling chain races with downstream mesh/draw work).
pub(crate) fn cull_chain_wait(list: &HostList, after: bool) {
    if !crate::cullfirst::cull_wait_chain() {
        return;
    }
    loom::dispatch(list);
    list.note_barriers(&[FULL], &[], &[]);
    list.set_stage_state(advance_stage_state_on_global(list.stage_state(), FULL));
    #[cfg(feature = "diagnostics")]
    {
        let when = if after { "after" } else { "before" };
        list.note_op(|| format!("wait (ours, {when} cull-chain dispatch): global {}", FULL.text()));
        crate::passes::by(stats::SITE_SYNC);
    }
    let _ = after;
    record_for_list(list, &[FULL], &[], &[]);
    list.set_last_global_barrier(FULL);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// Decodes Scarlett `D3D12XBOX_SYNC_FLAGS` (`flags`) and
/// `D3D12XBOX_SYNC_CONTROL_FLAGS` (`control`) into `None` (pure read-only
/// I$/K$ invalidate requiring no host barrier) or `Some(Global)` (scoped stage
/// flush when safe, `FULL` for `IDLE`, `PFP_SYNC_ME`, `SYNC_CPDMA`, PFP engine
/// selection, pure GL cache coherency without an explicit stage flush, or
/// unknown bits).
///
/// Adapted from `VIBox/VIBox` (`c5f0031a`, `8f73d29e`, `bcb2acbd`, `7748fa50`,
/// GPL-3.0-or-later); includes `SYNC_RAYTRACING` with `CS_PARTIAL_FLUSH`
/// (`7748fa50`).
fn decode_sync_wait_flags(flags: u32, control: u32) -> Option<Global> {
    // D3D12XBOX_SYNC_FLAGS (Scarlett d3d12_xs.h):
    const ICACHE_BITS: u32 = 0x0000_0003; // ICACHE_INVALIDATE | ICACHE_RANGE | ICACHE_MARGIN
    const KCACHE_INVALIDATE: u32 = 0x0000_0080;
    const RO_CACHE_ONLY: u32 = ICACHE_BITS | KCACHE_INVALIDATE;
    const PFP_SYNC_ME: u32 = 0x0000_0040;
    const SYNC_CPDMA: u32 = 0x0002_0000;
    const IDLE: u32 = 0x8000_0000;
    const FULL_FORCE_MASK: u32 = PFP_SYNC_ME | SYNC_CPDMA | IDLE;

    const COLOR_DATA_FLUSH: u32 = 0x0004_0000;
    const DEPTH_DATA_FLUSH: u32 = 0x0008_0000;
    const CS_PARTIAL_FLUSH: u32 = 0x0010_0000;
    const VS_PARTIAL_FLUSH: u32 = 0x0020_0000;
    const PS_PARTIAL_FLUSH: u32 = 0x0040_0000;
    const STREAMOUT_FLUSH: u32 = 0x0080_0000;
    const COLOR_INVALIDATE: u32 = 0x0200_0000;
    const DEPTH_INVALIDATE: u32 = 0x0400_0000;
    const COLOR_META_FLUSH: u32 = 0x0800_0000;
    const DEPTH_META_FLUSH: u32 = 0x1000_0000;
    const DEPTH_COHERENCY: u32 = 0x2000_0000;
    const COLOR_COHERENCY: u32 = 0x4000_0000;
    const GL_CACHE_BITS: u32 = 0x0100_DF3C; // GL0/GL1/GL2/MCACHE/BASE_COHERENCY

    const COLOR_MASK: u32 = COLOR_DATA_FLUSH | COLOR_META_FLUSH | COLOR_COHERENCY | COLOR_INVALIDATE;
    const DEPTH_MASK: u32 = DEPTH_DATA_FLUSH | DEPTH_META_FLUSH | DEPTH_COHERENCY | DEPTH_INVALIDATE;
    const KNOWN_SCOPED_MASK: u32 = RO_CACHE_ONLY
        | GL_CACHE_BITS
        | CS_PARTIAL_FLUSH
        | VS_PARTIAL_FLUSH
        | PS_PARTIAL_FLUSH
        | STREAMOUT_FLUSH
        | COLOR_MASK
        | DEPTH_MASK;

    const TOP_SELECT_ENGINE_PFP: u32 = 0x8000_0000;

    let pfp = (control & TOP_SELECT_ENGINE_PFP) != 0;
    // Pure read-only I$/K$ invalidates without any pipeline flush or PFP sync
    // need no host barrier (host barriers already manage cache coherency).
    if flags != 0 && (flags & !RO_CACHE_ONLY) == 0 && !pfp {
        return None;
    }

    if pfp || flags == 0 || (flags & FULL_FORCE_MASK) != 0 || (flags & !KNOWN_SCOPED_MASK) != 0 {
        return Some(FULL);
    }

    let mut before_sync = 0u32;
    let mut before_access = 0u32;
    if (flags & CS_PARTIAL_FLUSH) != 0 {
        before_sync |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
        before_access |= ACCESS_UNORDERED_ACCESS;
    }
    if (flags & VS_PARTIAL_FLUSH) != 0 {
        before_sync |= SYNC_VERTEX_SHADING;
        before_access |= ACCESS_UNORDERED_ACCESS;
    }
    if (flags & PS_PARTIAL_FLUSH) != 0 {
        before_sync |= SYNC_PIXEL_SHADING | SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL;
        before_access |= ACCESS_RENDER_TARGET | ACCESS_DEPTH_STENCIL_WRITE | ACCESS_UNORDERED_ACCESS;
    }
    if (flags & COLOR_MASK) != 0 {
        before_sync |= SYNC_RENDER_TARGET;
        before_access |= ACCESS_RENDER_TARGET;
    }
    if (flags & DEPTH_MASK) != 0 {
        before_sync |= SYNC_DEPTH_STENCIL;
        before_access |= ACCESS_DEPTH_STENCIL_WRITE;
    }
    if (flags & STREAMOUT_FLUSH) != 0 {
        before_sync |= SYNC_VERTEX_SHADING;
        before_access |= ACCESS_STREAM_OUTPUT;
    }
    if before_sync == 0 {
        // Pure GL0/GL1/GL2/MCACHE coherency without an explicit stage flush:
        // keep FULL so any prior writer is safely flushed.
        return Some(FULL);
    }

    let mut g = Global {
        sync: [before_sync, SYNC_ALL],
        access: [before_access, ACCESS_COMMON],
    };
    if !g.global_takes() {
        g.access = [ACCESS_COMMON, ACCESS_COMMON];
    }
    Some(g)
}

fn sync_wait_barrier(list: &HostList, barrier: Global, defer: bool) {
    list.leave_mesh_pipeline();
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    list.note_barriers(&[barrier], &[], &[]);
    list.set_stage_state(advance_stage_state_on_global(list.stage_state(), barrier));
    if barrier == FULL || (!defer && barrier.access[0] == ACCESS_COMMON) {
        graph::bump_cross_list_epoch();
    } else if !defer {
        graph::invalidate_cross_list_access(barrier.access[0]);
    }
    let handled = if defer {
        loom::push_global(list, barrier)
    } else {
        loom::flush_with_global(list, barrier)
    };
    if !handled {
        loom::work(list);
        record_for_list(list, &[barrier], &[], &[]);
        if barrier == FULL {
            list.set_last_global_barrier(FULL);
            list.loom.set_after_full(true);
        } else {
            list.loom.set_after_full(false);
        }
    } else if barrier == FULL {
        list.set_last_global_barrier(FULL);
        if !defer {
            list.loom.set_after_full(true);
        }
    } else {
        list.loom.set_after_full(false);
    }
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: an
/// unconditional global barrier ALL / COMMON to ALL / COMMON.
/// Flushes immediately because `texture.rs` invokes raw `Copy*` directly afterward.
pub(crate) fn sync_wait(list: &HostList) {
    sync_wait_barrier(list, FULL, false);
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`, decoded
/// from Scarlett `D3D12XBOX_SYNC_FLAGS` (`flags`) and
/// `D3D12XBOX_SYNC_CONTROL_FLAGS` (`control`) unless `LARP_SYNC_DECODE=0`.
/// Returns the global barrier recorded, or `None` when skipped as pure
/// `RO_CACHE_ONLY`.
pub(crate) fn sync_wait_flags(list: &HostList, flags: u32, control: u32) -> Option<Global> {
    let barrier = if sync_decode_enabled() {
        let Some(mut g) = decode_sync_wait_flags(flags, control) else {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::SYNC_DECODED_SKIPPED, 1);
            return None;
        };
        if !crate::rt::active() && (g.sync[0] & !SYNC_RAYTRACING) != 0 {
            g.sync[0] &= !SYNC_RAYTRACING;
        }
        #[cfg(feature = "diagnostics")]
        if g != FULL {
            stats::add(stats::SYNC_DECODED_NARROWED, 1);
        }
        g
    } else {
        FULL
    };
    sync_wait_barrier(list, barrier, true);
    Some(barrier)
}

/// The title's wait for earlier work as [`sync_wait`] records it.
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList7) {
    record(list, &[FULL], &[], &[]);
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    pub(crate) const SYNC_DECODED_SKIPPED: usize = 34;
    pub(crate) const SYNC_DECODED_NARROWED: usize = 35;
    pub(crate) const BUFFER_RAR_ELIDED: usize = 36;
    pub(crate) const BUFFER_WAR_NARROWED: usize = 37;
    pub(crate) const SITE_WINDOW_VISIBILITY: usize = 38;
    pub(crate) const SITE_BLACKWELL_DOF_AFTER: usize = 39;
    pub(crate) const READS_ELIDED: usize = 40;
    pub(crate) const SPLIT_BEGINS_KEPT: usize = 41;
    const COUNTERS: usize = 42;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// `W12C-10b` (`02-larpcity 8b7cb1b5c` `#211`, GPL-3.0-or-later): per-thread
    /// 64-call batched elision counters so hot `title_groups` paths avoid atomic
    /// RMW traffic on every barrier call.
    #[derive(Default)]
    struct ElisionBatch {
        reads: u64,
        split_kept: u64,
        empty: u64,
        calls: u8,
    }

    impl ElisionBatch {
        fn flush(&mut self) {
            if self.reads != 0 {
                add(READS_ELIDED, self.reads);
                self.reads = 0;
            }
            if self.split_kept != 0 {
                add(SPLIT_BEGINS_KEPT, self.split_kept);
                self.split_kept = 0;
            }
            if self.empty != 0 {
                add(EMPTY_CALLS, self.empty);
                self.empty = 0;
            }
            self.calls = 0;
        }
    }

    impl Drop for ElisionBatch {
        fn drop(&mut self) {
            self.flush();
        }
    }

    thread_local! {
        static ELISION_BATCH: std::cell::RefCell<ElisionBatch> = Default::default();
    }

    pub(crate) fn elisions(reads: u32, split_kept: u32, empty: bool) {
        ELISION_BATCH.with_borrow_mut(|b| {
            b.reads += u64::from(reads);
            b.split_kept += u64::from(split_kept);
            b.empty += u64::from(empty);
            b.calls = b.calls.wrapping_add(1);
            if b.calls >= 64 {
                b.flush();
            }
        });
    }

    pub(crate) fn flush_elisions() {
        ELISION_BATCH.with_borrow_mut(ElisionBatch::flush);
    }

    #[cfg(test)]
    pub(crate) fn load_counter(c: usize) -> u64 {
        COUNT[c].load(Relaxed)
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        flush_elisions();
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0); sync_wait 0x420 decoded: {:.1} skipped (RO_CACHE_ONLY), {:.1} narrowed; \
             buffer barriers: {:.1} RAR elided, {:.1} covered reads elided (post-FULL), {:.1} split begins kept, {:.1} WAR narrowed; \
             fast buf groups (total): {} calls, {} same_res/dedup skips; \
             copy-zero unorderable skipped (total): {}; \
             s3 rt_clear L2 flush (total): {} emitted, {} subsumed",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
            c[SYNC_DECODED_SKIPPED],
            c[SYNC_DECODED_NARROWED],
            c[BUFFER_RAR_ELIDED],
            c[READS_ELIDED],
            c[SPLIT_BEGINS_KEPT],
            c[BUFFER_WAR_NARROWED],
            super::BUF_FAST_CALLS.load(Relaxed),
            super::BUF_FAST_SAME_RES_SKIPS.load(Relaxed),
            super::unorderable_skipped(),
            super::rt_clear_l2_flush_counts().0,
            super::rt_clear_l2_flush_counts().1,
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before the dump's copies, {:.1} for pipeline syncs, {:.1} after a \
             clamp, {:.1} after window visibility, {:.1} after Blackwell DOF; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[SITE_WINDOW_VISIBILITY],
            c[SITE_BLACKWELL_DOF_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod scoped_copy_tests {
    use super::*;

    #[test]
    fn window_visibility_and_blackwell_dof_wait_barriers() {
        let win_full = Wait::WindowVisibility.global_for_mode(false, false, false);
        assert_eq!(win_full.sync, [SYNC_COMPUTE_SHADING, SYNC_ALL]);
        assert_eq!(win_full.access, [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]);
        assert!(win_full.global_takes() && win_full.orders_indirect());

        for rt in [false, true] {
            let win_scoped = Wait::WindowVisibility.global_for_mode(true, rt, false);
            assert_eq!(win_scoped.sync[0], SYNC_COMPUTE_SHADING);
            assert_eq!(win_scoped.access[0], ACCESS_UNORDERED_ACCESS);
            assert_eq!(
                win_scoped.sync[1] & (SYNC_ALL | SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL),
                0
            );
            assert_ne!(win_scoped.sync[1] & SYNC_ALL_SHADING, 0);
            assert_ne!(win_scoped.sync[1] & SYNC_EXECUTE_INDIRECT, 0);
            assert_ne!(win_scoped.sync[1] & SYNC_INDEX_INPUT, 0);
            assert_ne!(win_scoped.sync[1] & SYNC_COPY, 0);
            assert_eq!((win_scoped.sync[1] & SYNC_RAYTRACING) != 0, rt);
            assert!(win_scoped.global_takes(), "scoped WindowVisibility must pass global_takes");
            assert!(win_scoped.orders_indirect(), "scoped WindowVisibility must order ExecuteIndirect");
            let compute = sanitize_compute_global(&win_scoped)
                .expect("scoped WindowVisibility must survive compute queue sanitization");
            assert_eq!(compute.sync[0], SYNC_COMPUTE_SHADING);
            assert_eq!(compute.access[0], ACCESS_UNORDERED_ACCESS);
            assert_ne!(compute.sync[1] & SYNC_COMPUTE_SHADING, 0);
            assert_ne!(compute.sync[1] & SYNC_EXECUTE_INDIRECT, 0);
            assert_eq!(compute.sync[1] & SYNC_INDEX_INPUT, 0);
            assert!(compute.global_takes() && compute.orders_indirect());
        }

        let dof = Wait::BlackwellDofAfter.global_for_mode(false, false, false);
        assert_eq!(dof.sync, [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING]);
        assert_eq!(dof.access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
        assert_eq!(Wait::BlackwellDofAfter.global_for_mode(true, true, true), dof);
        assert!(dof.global_takes());

        // Scoped `WindowVisibility` buffer barriers carry buffer-legal accesses, deduplicate
        // resources, preserve `SYNC_RAYTRACING` when RT is active, and fail closed (> 8).
        let r1 = 0x1100 as *mut core::ffi::c_void;
        let r2 = 0x2200 as *mut core::ffi::c_void;
        for rt in [false, true] {
            let (bufs, n) = build_window_visibility_buffers(&[r1, r2, r1, std::ptr::null_mut()], rt);
            assert_eq!(n, 2);
            assert_eq!(bufs[0].resource, r1);
            assert_eq!(bufs[1].resource, r2);
            let g = Wait::WindowVisibility.global_for(true, rt);
            assert_eq!(bufs[0].sync, g.sync);
            assert_eq!(bufs[0].access, g.access);
            assert_eq!((bufs[0].access[0] | bufs[0].access[1]) & !BUFFER_ACCESS_MASK, 0);
            assert_eq!((bufs[0].sync[1] & SYNC_RAYTRACING) != 0, rt);
            assert!(buffer_barrier_eligible(
                [bufs[0].sync[0], bufs[0].sync[1] & !SYNC_RAYTRACING],
                bufs[0].access
            ));
            let (cs0, ca0) = compute_global_side(bufs[0].sync[0], bufs[0].access[0]);
            let (cs1, ca1) = compute_global_side(bufs[0].sync[1], bufs[0].access[1]);
            assert_eq!(cs0, SYNC_COMPUTE_SHADING);
            assert_eq!(ca0, ACCESS_UNORDERED_ACCESS);
            assert_eq!((cs1 & SYNC_RAYTRACING) != 0, rt);
            assert_ne!(cs1 & SYNC_EXECUTE_INDIRECT, 0);
            assert_eq!(cs1 & SYNC_INDEX_INPUT, 0);
            assert_ne!(ca1 & ACCESS_INDIRECT_ARGUMENT, 0);
        }
        let nine = [
            0x1000 as *mut core::ffi::c_void,
            0x2000 as *mut core::ffi::c_void,
            0x3000 as *mut core::ffi::c_void,
            0x4000 as *mut core::ffi::c_void,
            0x5000 as *mut core::ffi::c_void,
            0x6000 as *mut core::ffi::c_void,
            0x7000 as *mut core::ffi::c_void,
            0x8000 as *mut core::ffi::c_void,
            0x9000 as *mut core::ffi::c_void,
        ];
        assert_eq!(build_window_visibility_buffers(&nine, false).1, 0);
    }

    #[test]
    fn scoped_buffer_copy_wait_omits_rt_ds_and_narrows_texture_off_sync_all() {
        assert!(parse_scoped_copy_barriers(None));
        assert!(!parse_scoped_copy_barriers(Some("0")));
        assert!(parse_scoped_copy_barriers(Some("1")));
        let non_tex_stages = SYNC_ALL
            | SYNC_INDEX_INPUT
            | SYNC_EXECUTE_INDIRECT
            | SYNC_BUILD_RTAS
            | SYNC_COPY_RTAS;
        for rt in [false, true] {
            let before = Wait::BufferCopyBefore.global_for(true, rt);
            let after = Wait::BufferCopyAfter.global_for(true, rt);
            assert_eq!(before.sync[0] & (SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL), 0);
            assert_eq!(after.sync[1] & (SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL), 0);
            assert_eq!(before.sync[1], SYNC_COPY);
            assert_eq!(after.sync[0], SYNC_COPY);
            assert_eq!(Wait::BufferCopyBefore.global_for(false, rt).sync[0], SYNC_ALL);
            assert_eq!(Wait::BufferCopyAfter.global_for(false, rt).sync[1], SYNC_ALL);

            let tex_before = Wait::TextureCopyBefore.global_for(true, rt);
            let tex_after = Wait::TextureCopyAfter.global_for(true, rt);
            assert_eq!(tex_before.sync[0] & non_tex_stages, 0);
            assert_eq!(tex_after.sync[1] & non_tex_stages, 0);
            assert_eq!(tex_before.sync[1], SYNC_COPY);
            assert_eq!(tex_after.sync[0], SYNC_COPY);
            assert_eq!((tex_before.sync[0] & SYNC_RAYTRACING) != 0, rt);
            assert_eq!((tex_after.sync[1] & SYNC_RAYTRACING) != 0, rt);
            // Named accesses preserved (never ACCESS_COMMON -> ACCESS_COMMON with SYNC_COPY).
            assert_ne!(tex_before.access[0], ACCESS_COMMON);
            assert_ne!(tex_before.access[1], ACCESS_COMMON);
            assert_ne!(tex_after.access[1], ACCESS_COMMON);
            assert!(tex_before.global_takes());
            assert!(tex_after.global_takes());
            // Compute queue sanitization stays scoped and legal.
            let cmp_before = sanitize_compute_global(&tex_before).expect("compute tex before");
            let cmp_after = sanitize_compute_global(&tex_after).expect("compute tex after");
            assert_eq!(cmp_before.sync[0] & SYNC_ALL, 0);
            assert_eq!(cmp_after.sync[1] & SYNC_ALL, 0);
            assert!(cmp_before.global_takes());
            assert!(cmp_after.global_takes());
            // Unscoped fallback (`LARP_SCOPED_COPY_BARRIER=0`) keeps full `SYNC_ALL`.
            assert_eq!(Wait::TextureCopyBefore.global_for(false, rt).sync[0], SYNC_ALL);
            assert_eq!(Wait::TextureCopyAfter.global_for(false, rt).sync[1], SYNC_ALL);
        }
    }

    #[test]
    fn texture_copy_same_layout_scopes_copy_source_layouts() {
        let res = 0x3000 as *mut core::ffi::c_void;
        let sub = [2, 0, 0, 0, 0, 0];
        for layout in [
            LAYOUT_COMMON,
            LAYOUT_DIRECT_COMMON,
            LAYOUT_COMPUTE_COMMON,
            LAYOUT_GENERIC_READ,
            LAYOUT_DIRECT_GENERIC_READ,
            LAYOUT_COMPUTE_GENERIC_READ,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_COPY_SOURCE,
            LAYOUT_COMPUTE_COPY_SOURCE,
        ] {
            for rt in [false, true] {
                let [before, after] =
                    texture_copy_same_layout_raw(res, sub, layout, rt).expect("copy-source layout");
                assert_eq!(before.layout, [layout, layout]);
                assert_eq!(after.layout, [layout, layout]);
                assert_eq!(before.sync[1], SYNC_COPY);
                assert_eq!(after.sync[0], SYNC_COPY);
                assert_eq!(before.access[1], ACCESS_COPY_SOURCE);
                assert_eq!(after.access[0], ACCESS_COPY_SOURCE);
                assert_eq!(before.sync[0] & SYNC_ALL, 0);
                assert_eq!(after.sync[1] & SYNC_ALL, 0);
                assert_eq!((before.sync[0] & SYNC_RAYTRACING) != 0, rt);
                assert_eq!((after.sync[1] & SYNC_RAYTRACING) != 0, rt);
                assert_ne!(before.access[0], ACCESS_COMMON);
                assert_ne!(after.access[1], ACCESS_COMMON);
            }
        }
        // Layouts that do not hold COPY_SOURCE return None so caller brackets via `around`.
        for non_copy in [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE] {
            assert!(texture_copy_same_layout_raw(res, sub, non_copy, false).is_none());
        }
    }

    #[test]
    fn readonly_undef_release_narrows_only_readonly_deactivations() {
        // Pure read-only -> UNDEFINED with SyncAfter=NONE, AccessAfter=NO_ACCESS preserves SYNC_NONE.
        for ro_layout in [
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_DIRECT_SHADER_RESOURCE,
            LAYOUT_GENERIC_READ,
            LAYOUT_DIRECT_GENERIC_READ,
            LAYOUT_DEPTH_STENCIL_READ,
            LAYOUT_COPY_SOURCE,
        ] {
            assert!(readonly_undef_release(
                [ro_layout, LAYOUT_UNDEFINED],
                [SYNC_ALL_SHADING, SYNC_NONE],
                [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS],
                false,
            ));
        }
        // Depth twins, acquisitions (UNDEFINED -> X), write layouts, COMMON, or non-NONE SyncAfter MUST keep UNDEFINED_SYNC.
        assert!(!readonly_undef_release(
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            [SYNC_ALL_SHADING, SYNC_NONE],
            [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS],
            true,
        ));
        assert!(!readonly_undef_release(
            [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
            [SYNC_NONE, SYNC_ALL_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
            false,
        ));
        for write_or_common in [
            LAYOUT_COMMON,
            LAYOUT_DIRECT_COMMON,
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DEPTH_STENCIL_WRITE,
            LAYOUT_COPY_DEST,
            LAYOUT_RESOLVE_DEST,
        ] {
            assert!(!readonly_undef_release(
                [write_or_common, LAYOUT_UNDEFINED],
                [SYNC_ALL_SHADING, SYNC_NONE],
                [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS],
                false,
            ));
        }
        assert!(!readonly_undef_release(
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            [SYNC_ALL_SHADING, SYNC_NONE],
            [ACCESS_COMMON, ACCESS_NO_ACCESS],
            false,
        ));
        assert!(!readonly_undef_release(
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS],
            false,
        ));
        // Compute queue sanitization preserves SYNC_NONE only on after-side UNDEFINED.
        assert_eq!(
            compute_texture_side_with(SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED, true),
            Some((SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED))
        );
        assert_eq!(
            compute_texture_side_with(SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED, false),
            Some((UNDEFINED_SYNC, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED))
        );
    }

    #[test]
    fn tracker_buffer_acquire_seeds_exact_narrowing_without_eliding_uav() {
        let mut tracker = ListBarrierTracker::default();
        let key = 0xDEAD_BEEFusize;
        let raw = 0x1000 as *mut core::ffi::c_void;
        // Dropped `SYNC_NONE -> ALL_SHADING / UAV` acquisition at epochs (cs=1, gfx_r=1, gfx_u=1).
        tracker.note_buffer_acquires(&[(key, SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS)], 1, 1, 1, 1);

        // 1. Even with zero intervening draws/dispatches, `UAV -> UAV` MUST NOT elide after an acquire.
        let mut bufs = vec![Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            resource: raw,
            offset: 0,
            size: u64::MAX,
        }];
        let mut keys = vec![key];
        tracker.process_buffers(&mut bufs, &mut keys, 1, 1, 1, 1);
        assert_eq!(bufs.len(), 1);

        // 2. After a compute-only dispatch (`cs=2`, `gfx_u=1`), fresh acquire narrows `ALL_SHADING -> CS`.
        let key2 = 0xCAFE_0001usize;
        tracker.note_buffer_acquires(&[(key2, SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS)], 1, 1, 1, 1);
        let mut bufs2 = vec![Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            resource: raw,
            offset: 0,
            size: u64::MAX,
        }];
        let mut keys2 = vec![key2];
        tracker.process_buffers(&mut bufs2, &mut keys2, 1, 2, 1, 1);
        assert_eq!(bufs2.len(), 1);
        assert_eq!(bufs2[0].sync[0], SYNC_COMPUTE_SHADING);

        // 3. After a graphics UAV draw only (`cs=1`, `gfx_u=2`), fresh acquire narrows `ALL_SHADING -> VS|PS`.
        let key3 = 0xCAFE_0002usize;
        tracker.note_buffer_acquires(&[(key3, SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS)], 1, 1, 1, 1);
        let mut bufs3 = vec![Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            resource: raw,
            offset: 0,
            size: u64::MAX,
        }];
        let mut keys3 = vec![key3];
        tracker.process_buffers(&mut bufs3, &mut keys3, 1, 1, 2, 2);
        assert_eq!(bufs3.len(), 1);
        assert_eq!(bufs3[0].sync[0], SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING);
    }

    #[test]
    fn narrow_sync_before_distinguishes_gfx_read_from_uav_and_strips_inactive_compute() {
        // Graphics read-only draw + compute dispatch (`STAGE_GFX_READ | STAGE_COMPUTE`, NO `STAGE_GFX_UAV`):
        // pure-UAV barrier narrows to `SYNC_COMPUTE_SHADING`, while SRV barrier keeps `SYNC_ALL_SHADING`.
        let st_gfx_ro_cs = STAGE_GFX_READ | STAGE_COMPUTE;
        let g_uav = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let (ng_uav, ch_uav) = narrow_sync_before(g_uav, st_gfx_ro_cs);
        assert!(ch_uav);
        assert_eq!(ng_uav.sync[0], SYNC_COMPUTE_SHADING);
        let g_srv = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        };
        let (ng_srv, ch_srv) = narrow_sync_before(g_srv, st_gfx_ro_cs);
        assert!(!ch_srv);
        assert_eq!(ng_srv.sync[0], SYNC_ALL_SHADING);

        // Pure graphics stretch (`STAGE_GFX_READ | STAGE_GFX_UAV`, NO `STAGE_COMPUTE`/`STAGE_RAYTRACING`):
        // `SYNC_ALL_SHADING -> VS|PS` and `SYNC_NON_PIXEL_SHADING -> VS`.
        let st_gfx_only = STAGE_GFX_READ | STAGE_GFX_UAV;
        let (ng_gfx, ch_gfx) = narrow_sync_before(g_uav, st_gfx_only);
        assert!(ch_gfx);
        assert_eq!(ng_gfx.sync[0], SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING);
        let g_non_ps = Global {
            sync: [SYNC_NON_PIXEL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let (ng_vs, ch_vs) = narrow_sync_before(g_non_ps, st_gfx_only);
        assert!(ch_vs);
        assert_eq!(ng_vs.sync[0], SYNC_VERTEX_SHADING);

        // Narrowed `VS|PS -> SYNC_ALL` still clears `STAGE_GFX_READ | STAGE_GFX_UAV` in `advance_stage_state_on_global`.
        let drained = advance_stage_state_on_global(
            st_gfx_only,
            Global {
                sync: [SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING, SYNC_ALL],
                access: [ACCESS_COMMON, ACCESS_COMMON],
            },
        );
        assert_eq!(drained & (STAGE_GFX_READ | STAGE_GFX_UAV), 0);
    }

    #[test]
    fn aliased_rt_clear_format_and_subresource_bounds() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        assert_eq!(clear_rt_format(27), Some(DXGI_FORMAT(28))); // R8G8B8A8_TYPELESS -> UNORM
        assert_eq!(clear_rt_format(9), Some(DXGI_FORMAT(10)));  // R16G16B16A16_TYPELESS -> FLOAT
        assert_eq!(clear_rt_format(39), Some(DXGI_FORMAT(41))); // R32_TYPELESS -> FLOAT
        assert_eq!(clear_rt_format(26), Some(DXGI_FORMAT(26))); // R11G11B10_FLOAT concrete
        assert_eq!(clear_rt_format(71), None);                  // BC1_UNORM not clearable as RTV
        assert_eq!(clear_rt_format(45), None);                  // D24_UNORM_S8_UINT not RTV
        for bad in [-1, 0, 5, 6, 7, 8, 19, 20, 40, 44, 45, 55, 66, 67, 68, 69, 70, 71, 89, 94, 98, 100, 103, 113, 114, 130, 131, 132, 189, 190] {
            assert_eq!(clear_rt_format(bad), None, "expected None for DXGI_FORMAT({bad})");
            if bad >= 0 {
                assert_eq!(clearable_rt_format(bad as u32), None);
            }
        }
        assert_eq!(clearable_rt_format(u32::MAX), None);
        for ok in [2, 10, 16, 24, 26, 28, 29, 34, 41, 49, 54, 56, 61, 65, 85, 86, 87, 88, 91, 93, 115] {
            assert_eq!(clear_rt_format(ok), Some(DXGI_FORMAT(ok)));
            assert_eq!(clearable_rt_format(ok as u32), Some(ok as u32));
        }
        for fmt in 0u32..=195 {
            assert_eq!(clearable_rt_format(fmt), clear_rt_format(fmt as i32).map(|f| f.0 as u32));
        }

        assert_eq!(clear_subresource_bounds([ALL_SUBRESOURCES, 0, 0, 0, 0, 0], 4, 6), (0..4, 0, 6));
        assert_eq!(clear_subresource_bounds([5, 0, 0, 0, 0, 0], 4, 6), (1..2, 1, 1));
        assert_eq!(clear_subresource_bounds([1, 2, 2, 3, 0, 0], 4, 6), (1..3, 2, 3));
    }

    #[test]
    fn scoped_buffer_barrier_eligibility_and_coalescing() {
        // Legal buffer transitions (including UAV -> INDIRECT_ARGUMENT & UAV -> VERTEX_BUFFER).
        assert!(buffer_barrier_eligible(
            [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        ));
        assert!(buffer_barrier_eligible(
            [SYNC_ALL_SHADING, SYNC_EXECUTE_INDIRECT],
            [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        ));
        assert!(buffer_barrier_eligible(
            [SYNC_COPY, SYNC_ALL_SHADING],
            [ACCESS_COPY_DEST, ACCESS_VERTEX_BUFFER | ACCESS_INDEX_BUFFER],
        ));
        // Texture-only or RTAS or NO_ACCESS must stay on the global fallback.
        assert!(!buffer_barrier_eligible(
            [SYNC_RENDER_TARGET, SYNC_ALL_SHADING],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
        ));
        assert!(!buffer_barrier_eligible(
            [SYNC_BUILD_RTAS, SYNC_RAYTRACING],
            [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ],
        ));
        assert!(!buffer_barrier_eligible(
            [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
        ));

        // Coalescing merges access masks on the same (resource, sync) pair while keeping distinct resources separate.
        let mut r = Read::default();
        let res_a = 0x1000usize as *mut core::ffi::c_void;
        let res_b = 0x2000usize as *mut core::ffi::c_void;
        r.buffers.push(Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            resource: res_a,
            offset: 0,
            size: u64::MAX,
        });
        r.buffers.push(Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER],
            resource: res_a,
            offset: 0,
            size: u64::MAX,
        });
        r.buffers.push(Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            resource: res_b,
            offset: 0,
            size: u64::MAX,
        });
        r.coalesce_buffers();
        assert_eq!(r.buffers.len(), 2);
        assert_eq!(r.buffers[0].resource, res_a);
        assert_eq!(r.buffers[0].access[1], ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER);
        assert_eq!(r.buffers[1].resource, res_b);
    }

    #[test]
    fn narrow_sync_before_narrows_all_shading_only_when_no_gfx_in_flight() {
        let g = Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        // With STAGE_ALL (new list), must NOT narrow.
        let (ng, changed) = narrow_sync_before(g, STAGE_ALL);
        assert!(!changed);
        assert_eq!(ng.sync[0], SYNC_ALL_SHADING);

        // Compute-only in flight: narrows ALL_SHADING -> COMPUTE_SHADING.
        let (ng, changed) = narrow_sync_before(g, STAGE_COMPUTE);
        assert!(changed);
        assert_eq!(ng.sync[0], SYNC_COMPUTE_SHADING);

        // SYNC_ALL and vertex-buffer accesses are never narrowed.
        let g_all = Global { sync: [SYNC_ALL, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
        assert!(!narrow_sync_before(g_all, STAGE_COMPUTE).1);
        let g_vb = Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_VERTEX_BUFFER, ACCESS_UNORDERED_ACCESS],
        };
        assert!(!narrow_sync_before(g_vb, STAGE_COMPUTE).1);
    }

    #[test]
    fn advance_stage_state_handles_transitive_gfx_to_cs_to_all() {
        let mut st = STAGE_ALL;
        // Barrier 1: ALL_SHADING -> COMPUTE_SHADING marks GFX as drained-to-CS.
        let b1 = Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        st = advance_stage_state_on_global(st, b1);
        assert_ne!(st & STAGE_GFX_READ, 0);
        // Compute dispatch runs after Barrier 1: GFX is now transitively ordered behind CS.
        st = stage_state_after_compute(st);
        assert_eq!(st & (STAGE_GFX_READ | STAGE_GFX_UAV), 0);
        assert_ne!(st & STAGE_COMPUTE, 0);
        // Next ALL_SHADING barrier narrows cleanly to COMPUTE_SHADING!
        let b2 = Global {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let (nb2, changed) = narrow_sync_before(b2, st);
        assert!(changed);
        assert_eq!(nb2.sync[0], SYNC_COMPUTE_SHADING);
    }

    #[test]
    fn raytracing_uav_barrier_and_stage_tracking_preserve_sync_raytracing() {
        const CS_RT: u32 = SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
        let expected_sync_before = (D3D12_BARRIER_SYNC_COMPUTE_SHADING
            | D3D12_BARRIER_SYNC_RAYTRACING
            | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
            | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE
            | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW)
            .0 as u32;
        let expected_access_before = (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            | D3D12_BARRIER_ACCESS_COPY_DEST
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE)
            .0 as u32;
        let expected_access_after = (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE
            | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER
            | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ)
            .0 as u32;
        let rt_uav = raytracing_uav_barrier();
        assert_eq!(rt_uav.sync, [expected_sync_before, CS_RT]);
        assert_eq!(rt_uav.access, [expected_access_before, expected_access_after]);
        assert_ne!(rt_uav.sync[1] & SYNC_RAYTRACING, 0);
        assert_ne!(rt_uav.access[1] & ACCESS_CONSTANT_BUFFER, 0);
        assert_ne!(rt_uav.access[1] & ACCESS_RTAS_READ, 0);
        // Valid D3D12 Enhanced Barrier global/compute sync & access pairing (no NONE/ALL/SPLIT/COMMON/NO_ACCESS mismatch).
        for side in 0..2 {
            assert_ne!(rt_uav.sync[side], SYNC_NONE);
            assert_eq!(rt_uav.sync[side] & (SYNC_ALL | SYNC_SPLIT), 0);
            assert_ne!(rt_uav.access[side], ACCESS_COMMON);
            assert_eq!(rt_uav.access[side] & ACCESS_NO_ACCESS, 0);
            assert_eq!(rt_uav.sync[side] & !COMPUTE_VALID_SYNC, 0);
            assert_eq!(rt_uav.access[side] & !COMPUTE_VALID_ACCESS, 0);
        }
        assert!(rt_uav.global_takes());
        assert_eq!(sanitize_compute_global(&rt_uav), Some(rt_uav));
        assert!(!global_subsumed_by(
            rt_uav,
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            }
        ));
        // Previous narrow CS|RT UAV->UAV|SRV barrier must not subsume the widened GH #10D barrier.
        assert!(!global_subsumed_by(
            rt_uav,
            Global {
                sync: [CS_RT, CS_RT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE],
            }
        ));
        assert!(global_subsumed_by(rt_uav, FULL));

        // `STAGE_RAYTRACING` is clear in `STAGE_ALL` (zero impact on regular compute lists).
        assert_eq!(STAGE_ALL & STAGE_RAYTRACING, 0);

        // `stage_state_after_raytracing` does NOT clear un-transitively-drained `STAGE_GFX_*`.
        let st_drained = advance_stage_state_on_global(
            STAGE_ALL,
            Global { sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] },
        );
        let st_rt_gfx = stage_state_after_raytracing(st_drained);
        assert_ne!(st_rt_gfx & STAGE_RAYTRACING, 0);
        assert_ne!(st_rt_gfx & STAGE_GFX_READ, 0);
        assert_eq!(st_rt_gfx & DRAINED_GFX_READ_TO_CS, 0);

        // Once GFX is inactive, `narrow_sync_before` narrows to `CS | RT` (not bare `CS`).
        let st_rt_only = stage_state_after_raytracing(STAGE_COMPUTE);
        let g = Global {
            sync: [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let (ng, changed) = narrow_sync_before(g, st_rt_only);
        assert!(changed);
        assert_eq!(ng.sync[0], CS_RT);

        // `widen_sync_for_raytracing` widens bare `CS` and never ORs into `SYNC_ALL` or `SYNC_SPLIT`.
        assert_eq!(widen_sync_for_raytracing(SYNC_COMPUTE_SHADING, STAGE_COMPUTE), SYNC_COMPUTE_SHADING);
        assert_eq!(widen_sync_for_raytracing(SYNC_COMPUTE_SHADING, st_rt_only), CS_RT);
        assert_eq!(widen_sync_for_raytracing(SYNC_ALL, st_rt_only), SYNC_ALL);
        assert_eq!(widen_sync_for_raytracing(SYNC_SPLIT, st_rt_only), SYNC_SPLIT);
        assert_eq!(widen_sync_for_raytracing(SYNC_COPY, st_rt_only), SYNC_COPY);

        // A global barrier draining `RAYTRACING` UAVs to `SYNC_ALL` clears `STAGE_RAYTRACING`.
        let st_after_cs_rt = advance_stage_state_on_global(st_rt_only, rt_uav);
        assert_ne!(st_after_cs_rt & STAGE_RAYTRACING, 0, "CS|RT barrier must not clear before ALL");
        let st_after_all = advance_stage_state_on_global(st_after_cs_rt, FULL);
        assert_eq!(st_after_all & STAGE_RAYTRACING, 0);

        // `raytracing_barrier_for` fails closed to full GH #10D when producers are dirty,
        // and narrows to valid compute+RT barrier only when `producers_clean == true`.
        assert_eq!(raytracing_barrier_for(false), rt_uav);
        let rt_clean = raytracing_barrier_for(true);
        assert_eq!(rt_clean.sync, [CS_RT, CS_RT]);
        assert_eq!(
            rt_clean.access,
            [
                ACCESS_UNORDERED_ACCESS,
                ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER
            ]
        );
        assert!(rt_clean.global_takes());
        assert_eq!(sanitize_compute_global(&rt_clean), Some(rt_clean));
        assert!(!global_subsumed_by(rt_uav, rt_clean));
        assert!(global_subsumed_by(rt_clean, rt_uav));
        assert!(global_subsumed_by(rt_clean, FULL));
    }

    #[test]
    fn transition_runs_splits_only_on_duplicate_resource() {
        let t = |r| Transition { resource: r, sub: u32::MAX, before: 0, after: 1 };
        assert_eq!(transition_runs(&[t(1), t(2), t(3)]), vec![0..3]);
        assert_eq!(transition_runs(&[t(1), t(2), t(1), t(3)]), vec![0..2, 2..4]);
        assert_eq!(transition_runs(&[t(5), t(5)]), vec![0..1, 1..2]);
    }

    #[test]
    fn global_subsumed_by_handles_exact_and_stronger_barriers() {
        let cs_uav = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
        };
        let all_uav = Global {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        let cs_srv = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        assert!(global_subsumed_by(cs_uav, cs_uav));
        assert!(global_subsumed_by(cs_uav, all_uav));
        assert!(global_subsumed_by(cs_uav, FULL));
        assert!(!global_subsumed_by(all_uav, cs_uav));
        assert!(!global_subsumed_by(cs_srv, cs_uav));

        // `SYNC_SPLIT` is never subsumed by `FULL` nor deduplicated against itself.
        let split_begin = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let split_end = Global {
            sync: [SYNC_SPLIT, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        assert!(!global_subsumed_by(split_begin, FULL));
        assert!(!global_subsumed_by(split_end, FULL));
        assert!(!global_subsumed_by(FULL, split_begin));
        assert!(!global_subsumed_by(split_begin, split_begin));

        // `coalesce_globals` with `has_full` keeps `SYNC_SPLIT` half-barriers.
        let mut r = Read::default();
        r.kept.push(split_begin);
        r.kept.push(cs_uav);
        r.kept.push(FULL);
        r.kept.push(split_end);
        r.has_full = true;
        r.coalesce_globals();
        assert_eq!(r.kept, vec![FULL, split_begin, split_end]);
    }

    #[test]
    fn full_ahead_of_copies_promotes_weak_plus_copy_and_preserves_split() {
        const WRITE_TO_COPY: Global = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        const DEPTH_TO_SHADERS: Global = Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_UNORDERED_ACCESS],
        };
        const ANY: [u32; 2] = [ACCESS_COMMON; 2];

        let run = |entries: &[Global], buffers: &[Global], textures: &[[u32; 2]]| -> Vec<Global> {
            let mut r = Read::default();
            r.kept.extend_from_slice(entries);
            r.host_access();
            r.coalesce_globals();
            let buffers: Vec<Buffer> = buffers
                .iter()
                .map(|g| Buffer {
                    sync: g.sync,
                    access: g.access,
                    resource: std::ptr::null_mut(),
                    offset: 0,
                    size: u64::MAX,
                })
                .collect();
            let textures: Vec<Texture> = textures
                .iter()
                .map(|&access| Texture {
                    sync: [SYNC_COMPUTE_SHADING | SYNC_COPY; 2],
                    access,
                    layout: [LAYOUT_COMMON; 2],
                    resource: std::ptr::null_mut(),
                    sub: WHOLE,
                    flags: 0,
                })
                .collect();
            full_ahead_of_copies(&mut r.kept, &buffers, &textures);
            r.kept
        };

        // Weak global targeting copy, indirect, or all promotes to FULL.
        for (sync, access) in [
            ([SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, ACCESS_COPY_SOURCE]),
            ([SYNC_ALL, SYNC_EXECUTE_INDIRECT], [ACCESS_COMMON, ACCESS_INDIRECT_ARGUMENT]),
            ([SYNC_DEPTH_STENCIL, SYNC_ALL], [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]),
            ([SYNC_COMPUTE_SHADING, SYNC_COPY], [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]),
            ([SYNC_COMPUTE_SHADING, SYNC_COPY], ANY),
        ] {
            assert_eq!(run(&[Global { sync, access }], &[], &[]), vec![FULL]);
        }

        // Named accesses (and named-before + ACCESS_COMMON-after targeting SYNC_ALL) stay as-is.
        let named_to_all = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
        };
        assert_eq!(run(&[WRITE_TO_COPY], &[], &[]), vec![WRITE_TO_COPY]);
        assert_eq!(run(&[named_to_all], &[], &[]), vec![named_to_all]);

        // Weak global targeting shaders/draws only (no copy/indirect/all) stays as-is.
        for after in [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING, SYNC_DEPTH_STENCIL, SYNC_INDEX_INPUT] {
            let g = Global { sync: [SYNC_ALL, after], access: ANY };
            assert_eq!(run(&[g], &[], &[]), vec![g]);
        }

        // Weak + late across globals, buffers, and weak textures promote to FULL.
        let given = Global { access: ANY, ..DEPTH_TO_SHADERS };
        let to_shaders = Global {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        };
        assert_eq!(run(&[DEPTH_TO_SHADERS, WRITE_TO_COPY], &[], &[]), vec![FULL]);
        assert_eq!(run(&[WRITE_TO_COPY, DEPTH_TO_SHADERS], &[], &[]), vec![FULL]);
        assert_eq!(run(&[DEPTH_TO_SHADERS], &[WRITE_TO_COPY], &[]), vec![FULL]);
        assert_eq!(run(&[WRITE_TO_COPY], &[given], &[]), vec![FULL]);
        assert_eq!(run(&[WRITE_TO_COPY], &[], &[ANY]), vec![FULL]);
        assert_eq!(run(&[], &[WRITE_TO_COPY], &[ANY]), vec![FULL]);
        assert_eq!(run(&[], &[Global { access: ANY, ..WRITE_TO_COPY }], &[]), vec![FULL]);

        // Texture-only entries targeting SYNC_COPY do NOT set `late`.
        let copied_over = [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST];
        assert_eq!(run(&[DEPTH_TO_SHADERS], &[], &[copied_over]), vec![given]);
        assert_eq!(run(&[], &[], &[ANY]), Vec::<Global>::new());
        assert_eq!(run(&[DEPTH_TO_SHADERS], &[to_shaders], &[ANY]), vec![given]);
        assert_eq!(run(&[DEPTH_TO_SHADERS, WRITE_TO_COPY], &[], &[copied_over]), vec![FULL]);
        assert_eq!(run(&[DEPTH_TO_SHADERS], &[WRITE_TO_COPY], &[copied_over]), vec![FULL]);

        // Strong named accesses across globals/buffers/textures do NOT promote.
        let copied = Global { sync: [SYNC_COPY, SYNC_ALL], access: [ACCESS_COPY_DEST, ACCESS_COMMON] };
        let from_any = Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COPY_SOURCE] };
        let half = [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON];
        assert_eq!(run(&[copied, WRITE_TO_COPY], &[from_any], &[half]), vec![copied, WRITE_TO_COPY]);

        // Unpaired SYNC_SPLIT half-barriers in globals are preserved alongside FULL.
        let split_begin = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT],
            access: ANY,
        };
        assert_eq!(run(&[split_begin], &[], &[]), vec![split_begin]);
        assert_eq!(run(&[split_begin], &[WRITE_TO_COPY], &[]), vec![FULL, split_begin]);
        assert_eq!(run(&[DEPTH_TO_SHADERS, split_begin], &[WRITE_TO_COPY], &[]), vec![FULL, split_begin]);
        assert_eq!(run(&[FULL], &[WRITE_TO_COPY], &[]), vec![FULL]);
        assert_eq!(run(&[FULL, split_begin], &[WRITE_TO_COPY], &[]), vec![FULL, split_begin]);
    }

    #[test]
    fn host_access_widens_incompatible_depth_stencil_sync_pairs() {
        assert!(sync_fits(SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE));
        assert!(sync_fits(
            SYNC_DEPTH_STENCIL | SYNC_PIXEL_SHADING,
            ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE
        ));
        assert!(sync_fits(SYNC_DRAW, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_RENDER_TARGET));
        assert!(sync_fits(SYNC_ALL, ACCESS_UNORDERED_ACCESS));
        assert!(sync_fits(SYNC_SPLIT, ACCESS_UNORDERED_ACCESS));
        assert!(sync_fits(SYNC_DEPTH_STENCIL, ACCESS_COMMON));

        // Twin-masked / incompatible accesses paired with `SYNC_DEPTH_STENCIL`.
        assert!(!sync_fits(SYNC_DEPTH_STENCIL, ACCESS_UNORDERED_ACCESS));
        assert!(!sync_fits(SYNC_DEPTH_STENCIL, ACCESS_RENDER_TARGET));
        assert!(!sync_fits(SYNC_DEPTH_STENCIL | SYNC_PIXEL_SHADING, ACCESS_UNORDERED_ACCESS));
        assert!(!sync_fits(
            SYNC_DEPTH_STENCIL | SYNC_COPY,
            ACCESS_DEPTH_STENCIL_WRITE | ACCESS_SHADER_RESOURCE
        ));
        assert!(!sync_fits(SYNC_PIXEL_SHADING, ACCESS_DEPTH_STENCIL_READ));
        // W22A-16: bidirectional non-DS Enhanced Global Barrier checks (`id=1331`).
        assert!(sync_fits(SYNC_COPY, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST));
        assert!(sync_fits(
            SYNC_COMPUTE_SHADING,
            ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE
        ));
        assert!(!sync_fits(SYNC_COPY, ACCESS_SHADER_RESOURCE));
        assert!(!sync_fits(SYNC_COMPUTE_SHADING, ACCESS_COPY_DEST));
        assert!(!sync_fits(SYNC_RENDER_TARGET, ACCESS_UNORDERED_ACCESS));
        assert!(exposure_waits(None, false, EXPOSURE_SUMS));
        assert!(exposure_waits(None, true, EXPOSURE_SUMS));
        assert!(!exposure_waits(Some(false), false, EXPOSURE_SUMS));
        assert_eq!(
            EXPOSURE_WAIT.access,
            [
                ACCESS_UNORDERED_ACCESS,
                ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE,
            ]
        );

        let mut r = Read::default();
        let bad = Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let good = Global {
            sync: [SYNC_DEPTH_STENCIL | SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            access: [
                ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE,
                ACCESS_SHADER_RESOURCE,
            ],
        };
        r.kept.push(bad);
        r.kept.push(good);
        r.host_access();
        assert_eq!(r.any_access, 1);
        assert_eq!(r.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.kept[1].access, good.access);
    }

    #[test]
    fn narrow_texture_preserves_sync_copy_on_srv_to_uav() {
        let tex = Texture {
            sync: [SYNC_ALL_SHADING | SYNC_COPY, SYNC_ALL_SHADING],
            access: [ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_GENERIC_READ, LAYOUT_UNORDERED_ACCESS],
            resource: 0x3000usize as *mut core::ffi::c_void,
            sub: WHOLE,
            flags: 0,
        };
        let (nt, changed) = narrow_texture_sync_before(tex, STAGE_COMPUTE);
        assert!(changed);
        assert_eq!(nt.sync[0], SYNC_COMPUTE_SHADING | SYNC_COPY);

        // `SYNC_DRAW` and `ACCESS_COMMON` must never narrow.
        let mut draw_tex = tex;
        draw_tex.sync[0] = SYNC_DRAW | SYNC_COPY;
        assert!(!narrow_texture_sync_before(draw_tex, STAGE_COMPUTE).1);
        let mut common_tex = tex;
        common_tex.access[0] = ACCESS_COMMON;
        assert!(!narrow_texture_sync_before(common_tex, STAGE_COMPUTE).1);
    }

    #[test]
    fn exact_tracker_narrows_cs_only_and_preserves_sync_copy() {
        let mut tracker = ListBarrierTracker::default();
        let res = 0x4000usize as *mut core::ffi::c_void;
        // B1: UAV -> GENERIC_READ (`entered_srv` => `srv_clean = true`, `sync_after = ALL_SHADING | COPY`).
        let mut t1 = vec![Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
            resource: res,
            sub: WHOLE,
            flags: 0,
        }];
        tracker.process_textures(&mut t1, &[false], &[], 1, 0, 0, 0);
        assert_eq!(t1[0].sync[0], SYNC_ALL_SHADING);

        // Only CS ran (`cs_epoch` 0 -> 1); B2: GENERIC_READ -> UAV narrows `ALL_SHADING | COPY` -> `COMPUTE_SHADING | COPY`.
        let mut t2 = vec![Texture {
            sync: [SYNC_ALL_SHADING | SYNC_COPY, SYNC_ALL_SHADING],
            access: [ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_GENERIC_READ, LAYOUT_UNORDERED_ACCESS],
            resource: res,
            sub: WHOLE,
            flags: 0,
        }];
        tracker.process_textures(&mut t2, &[false], &[], 1, 1, 0, 0);
        assert_eq!(t2[0].sync[0], SYNC_COMPUTE_SHADING | SYNC_COPY);

        // Only CS ran (`cs_epoch` 1 -> 2); B3: UAV -> SRV narrows `ALL_SHADING` -> `COMPUTE_SHADING`.
        let mut t3 = vec![Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING | SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ],
            resource: res,
            sub: WHOLE,
            flags: 0,
        }];
        tracker.process_textures(&mut t3, &[false], &[], 1, 2, 0, 0);
        assert_eq!(t3[0].sync[0], SYNC_COMPUTE_SHADING);
    }

    #[test]
    fn exact_tracker_transitivity_guard_prevents_unsafe_narrowing() {
        let mut tracker = ListBarrierTracker::default();
        let host = 0x5000usize as *mut core::ffi::c_void;
        let title_key = 0x9000usize;
        // B1 drains ALL_SHADING UAV -> PIXEL_SHADING UAV only (does NOT cover COMPUTE_SHADING or COPY).
        let mut b1 = vec![Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            resource: host,
            offset: 0,
            size: u64::MAX,
        }];
        let mut k1 = vec![title_key];
        tracker.process_buffers(&mut b1, &mut k1, 1, 0, 0, 0);

        // Case A: zero work ran (`cs_epoch == 0`, `gfx_uav_epoch == 0`) and B2 targets COPY (not covered by PIXEL_SHADING).
        // Must NOT elide and must NOT narrow.
        let mut b2 = vec![Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
            resource: host,
            offset: 0,
            size: u64::MAX,
        }];
        let mut k2 = vec![title_key];
        tracker.process_buffers(&mut b2, &mut k2, 1, 0, 0, 0);
        assert_eq!(b2.len(), 1);
        assert_eq!(b2[0].sync[0], SYNC_ALL_SHADING);

        // Case B: reset to B1 (`sync_after = PIXEL_SHADING`), then CS runs (`cs_epoch = 1`) and B2 targets COPY:
        // `sync_after` covers neither `COPY` nor `COMPUTE_SHADING`, so transitivity guard rejects narrowing!
        tracker.clear();
        let mut b1b = vec![Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            resource: host,
            offset: 0,
            size: u64::MAX,
        }];
        let mut k1b = vec![title_key];
        tracker.process_buffers(&mut b1b, &mut k1b, 1, 0, 0, 0);
        let mut b2b = vec![Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
            resource: host,
            offset: 0,
            size: u64::MAX,
        }];
        let mut k2b = vec![title_key];
        tracker.process_buffers(&mut b2b, &mut k2b, 1, 1, 0, 0);
        assert_eq!(b2b[0].sync[0], SYNC_ALL_SHADING);
    }

    #[test]
    fn exact_tracker_whole_subresource_invalidation() {
        let mut tracker = ListBarrierTracker::default();
        let res = 0x6000usize as *mut core::ffi::c_void;
        let mip0 = [0, 1, 0, 1, 0, 1];
        // Per-subresource barrier on mip0 enters UAV (`tex_sub` populated, `tex_whole` absent).
        let mut t1 = vec![Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_ALL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS],
            resource: res,
            sub: mip0,
            flags: 0,
        }];
        tracker.process_textures(&mut t1, &[false], &[], 1, 0, 0, 0);

        // CS runs; WHOLE barrier must NOT narrow from mip0-only entry, and MUST clear per-sub entries.
        let mut t_whole = vec![Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            resource: res,
            sub: WHOLE,
            flags: 0,
        }];
        tracker.process_textures(&mut t_whole, &[false], &[], 1, 1, 0, 0);
        assert_eq!(t_whole[0].sync[0], SYNC_ALL_SHADING);
        assert!(!tracker.has_tex_sub(res as usize, mip0));
        assert!(tracker.has_tex_whole(res as usize));

        // CS runs again (`cs_epoch` 1 -> 2); mip0 falls back to fresh WHOLE entry, narrows, and removes `tex_whole`.
        let mut t_mip0 = vec![Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            resource: res,
            sub: mip0,
            flags: 0,
        }];
        tracker.process_textures(&mut t_mip0, &[false], &[], 1, 2, 0, 0);
        assert_eq!(t_mip0[0].sync[0], SYNC_COMPUTE_SHADING);
        assert!(!tracker.has_tex_whole(res as usize));
        assert!(tracker.has_tex_sub(res as usize, mip0));

        // Subsequent WHOLE barrier must see no `tex_whole` entry and stay `SYNC_ALL_SHADING`.
        let mut t_whole2 = vec![Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            resource: res,
            sub: WHOLE,
            flags: 0,
        }];
        tracker.process_textures(&mut t_whole2, &[false], &[], 1, 3, 0, 0);
        assert_eq!(t_whole2[0].sync[0], SYNC_ALL_SHADING);
    }

    #[test]
    fn intra_call_coalesce_textures_dedups_uav_and_preserves_discards() {
        let res = 0x7000usize as *mut core::ffi::c_void;
        let uav = Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            resource: res,
            sub: WHOLE,
            flags: 0,
        };
        let uav_wider = Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            ..uav
        };
        let discard_uav = Texture {
            flags: BARRIER_FLAG_DISCARD,
            ..uav
        };
        let mut list = vec![uav, uav, uav_wider, discard_uav];
        coalesce_textures(&mut list);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].sync, [SYNC_ALL_SHADING, SYNC_ALL_SHADING]);
        assert_eq!(list[1].flags, BARRIER_FLAG_DISCARD);
    }

    #[test]
    fn exact_tracker_elides_same_list_uav_only_and_never_cross_list_first() {
        let mut tracker = ListBarrierTracker::default();
        let host = 0x8000usize as *mut core::ffi::c_void;
        let title_key = 0xa000usize;
        let uav_buf = Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            resource: host,
            offset: 0,
            size: u64::MAX,
        };
        // First barrier on a fresh list is NEVER elided.
        let mut b1 = vec![uav_buf];
        let mut k1 = vec![title_key];
        tracker.process_buffers(&mut b1, &mut k1, 1, 0, 0, 0);
        assert_eq!(b1.len(), 1);

        // Immediate repeat on the SAME list with zero intervening CS/GFX-UAV work IS elided.
        let mut b2 = vec![uav_buf];
        let mut k2 = vec![title_key];
        tracker.process_buffers(&mut b2, &mut k2, 1, 0, 0, 0);
        assert!(b2.is_empty());

        // Across list reset (`clear()`), the first barrier on the new list is NEVER elided.
        tracker.clear();
        let mut b3 = vec![uav_buf];
        let mut k3 = vec![title_key];
        tracker.process_buffers(&mut b3, &mut k3, 1, 0, 0, 0);
        assert_eq!(b3.len(), 1);
    }

    #[test]
    fn flat_tracker_clear_single_fast_path_and_growth() {
        let mut tracker = ListBarrierTracker::default();
        let host = 0x1_0000usize as *mut core::ffi::c_void;
        let uav_buf = Buffer {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            resource: host,
            offset: 0,
            size: u64::MAX,
        };
        let make_tex = |raw: usize, sub: [u32; 6]| Texture {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            resource: raw as *mut core::ffi::c_void,
            sub,
            flags: 0,
        };
        let mip0 = [0, 1, 0, 1, 0, 1];
        let mip1 = [1, 1, 0, 1, 0, 1];

        // 1. Single-buffer & single-texture fast paths: miss -> elide -> narrow.
        let mut b = vec![uav_buf];
        let mut k = vec![0x2000usize];
        tracker.process_buffers(&mut b, &mut k, 1, 0, 0, 0);
        assert_eq!(b.len(), 1);
        assert_eq!(tracker.buf_slots.as_deref().unwrap().len(), FLAT_INIT_CAP);

        let mut b_elide = vec![uav_buf];
        let mut k_elide = vec![0x2000usize];
        tracker.process_buffers(&mut b_elide, &mut k_elide, 1, 0, 0, 0);
        assert!(b_elide.is_empty());
        assert!(k_elide.is_empty());

        let mut b_narrow = vec![uav_buf];
        let mut k_narrow = vec![0x2000usize];
        tracker.process_buffers(&mut b_narrow, &mut k_narrow, 1, 1, 0, 0);
        assert_eq!(b_narrow.len(), 1);
        assert_eq!(b_narrow[0].sync[0], SYNC_COMPUTE_SHADING);

        let tex0_raw = 0x3_0000usize;
        let mut t = vec![make_tex(tex0_raw, mip0)];
        tracker.process_textures(&mut t, &[false], &[], 1, 0, 0, 0);
        assert_eq!(t.len(), 1);
        assert!(tracker.has_tex_sub(tex0_raw, mip0));
        assert!(!tracker.has_tex_whole(tex0_raw));
        assert_eq!(tracker.tex_slots.as_deref().unwrap().len(), FLAT_INIT_CAP);

        let mut t_elide = vec![make_tex(tex0_raw, mip0)];
        tracker.process_textures(&mut t_elide, &[false], &[], 1, 0, 0, 0);
        assert!(t_elide.is_empty());

        let mut t_narrow = vec![make_tex(tex0_raw, mip0)];
        tracker.process_textures(&mut t_narrow, &[false], &[], 1, 1, 0, 0);
        assert_eq!(t_narrow.len(), 1);
        assert_eq!(t_narrow[0].sync[0], SYNC_COMPUTE_SHADING);

        // 2. O(1) generation-stamp `clear()` keeps <=512 tables, clears dirty subs, bumps stamps.
        let prev_buf_stamp = tracker.buf_stamp;
        let prev_tex_stamp = tracker.tex_stamp;
        tracker.clear();
        assert_eq!(tracker.buf_stamp, prev_buf_stamp + 1);
        assert_eq!(tracker.tex_stamp, prev_tex_stamp + 1);
        assert_eq!(tracker.buf_len, 0);
        assert_eq!(tracker.tex_len, 0);
        assert!(tracker.sub_dirty_slots.is_empty());
        assert!(tracker.buf_slots.is_some());
        assert!(tracker.tex_slots.is_some());
        assert!(!tracker.has_tex_sub(tex0_raw, mip0));
        assert!(tracker.tex_slots.as_deref().unwrap().iter().all(TexSlot::subs_is_empty));

        // Re-inserting after `clear()` must NOT elide.
        let mut b_fresh = vec![uav_buf];
        let mut k_fresh = vec![0x2000usize];
        tracker.process_buffers(&mut b_fresh, &mut k_fresh, 1, 0, 0, 0);
        assert_eq!(b_fresh.len(), 1);

        // 3. Table growth beyond 64 entries, including mid-Pass-2 rehash with trailing Pass-1 hits.
        tracker.clear();
        let prefill = 42usize;
        let mut pre_bufs = vec![uav_buf; prefill];
        let mut pre_keys: Vec<usize> = (0..prefill).map(|i| 0x10_0000 + i * 0x100).collect();
        tracker.process_buffers(&mut pre_bufs, &mut pre_keys, 1, 0, 0, 0);
        assert_eq!(tracker.buf_slots.as_deref().unwrap().len(), FLAT_INIT_CAP);

        // Mix an existing hit (idx 0), 5 new misses forcing 64 -> 128 rehash mid-Pass-2, and a trailing hit (idx 1).
        let mut mixed_bufs = vec![uav_buf; 7];
        let mut mixed_keys = vec![
            0x10_0000,
            0x11_0000,
            0x11_0100,
            0x11_0200,
            0x11_0300,
            0x11_0400,
            0x10_0100,
        ];
        tracker.process_buffers(&mut mixed_bufs, &mut mixed_keys, 1, 1, 0, 0);
        assert_eq!(mixed_bufs.len(), 7);
        assert_eq!(mixed_bufs[0].sync[0], SYNC_COMPUTE_SHADING);
        assert_eq!(mixed_bufs[6].sync[0], SYNC_COMPUTE_SHADING);
        assert_eq!(tracker.buf_slots.as_deref().unwrap().len(), 128);
        // Repeating both hits at cs_epoch=1 must elide both, proving trailing hit updated its rehashed slot.
        let mut verify_hits = vec![uav_buf; 2];
        let mut verify_keys = vec![0x10_0000, 0x10_0100];
        tracker.process_buffers(&mut verify_hits, &mut verify_keys, 1, 1, 0, 0);
        assert!(verify_hits.is_empty());

        tracker.clear();
        let count = 100usize;
        let mut bufs = vec![uav_buf; count];
        let mut keys: Vec<usize> = (0..count).map(|i| 0x10_0000 + i * 0x100).collect();
        tracker.process_buffers(&mut bufs, &mut keys, 1, 0, 0, 0);
        assert_eq!(bufs.len(), count);
        assert_eq!(tracker.buf_len, count);
        assert!(tracker.buf_slots.as_deref().unwrap().len() >= 128);

        // Immediate repeat elides every single entry across the grown table.
        let mut bufs2 = vec![uav_buf; count];
        let mut keys2: Vec<usize> = (0..count).map(|i| 0x10_0000 + i * 0x100).collect();
        tracker.process_buffers(&mut bufs2, &mut keys2, 1, 0, 0, 0);
        assert!(bufs2.is_empty());

        // Textures: 100 distinct textures mixing WHOLE and subresource entries.
        let mut texs: Vec<Texture> = (0..count)
            .map(|i| make_tex(0x20_0000 + i * 0x100, if (i & 1) == 0 { WHOLE } else { mip0 }))
            .collect();
        let no_elide = vec![false; count];
        tracker.process_textures(&mut texs, &no_elide, &[], 1, 0, 0, 0);
        assert_eq!(texs.len(), count);
        assert_eq!(tracker.tex_len, count);
        assert!(tracker.tex_slots.as_deref().unwrap().len() >= 128);
        for i in 0..count {
            let raw = 0x20_0000 + i * 0x100;
            if (i & 1) == 0 {
                assert!(tracker.has_tex_whole(raw));
            } else {
                assert!(tracker.has_tex_sub(raw, mip0));
            }
        }
        // After CS runs, all 100 textures narrow (and odd ones can also track mip1 alongside mip0).
        let mut texs_cs: Vec<Texture> = (0..count)
            .map(|i| make_tex(0x20_0000 + i * 0x100, if (i & 1) == 0 { WHOLE } else { mip0 }))
            .collect();
        tracker.process_textures(&mut texs_cs, &no_elide, &[], 1, 1, 0, 0);
        assert!(texs_cs.iter().all(|t| t.sync[0] == SYNC_COMPUTE_SHADING));
        let mut t_mip1 = vec![make_tex(0x20_0100, mip1)];
        tracker.process_textures(&mut t_mip1, &[false], &[], 1, 1, 0, 0);
        assert!(tracker.has_tex_sub(0x20_0100, mip0));
        assert!(tracker.has_tex_sub(0x20_0100, mip1));

        // 4. Growth past 512 slots drops back to `None` on `clear()`.
        tracker.clear();
        let big = 400usize;
        let mut big_bufs = vec![uav_buf; big];
        let mut big_keys: Vec<usize> = (0..big).map(|i| 0x40_0000 + i * 0x40).collect();
        tracker.process_buffers(&mut big_bufs, &mut big_keys, 1, 0, 0, 0);
        assert!(tracker.buf_slots.as_deref().unwrap().len() > FLAT_MAX_KEEP_CAP);

        let mut big_texs: Vec<Texture> = (0..big)
            .map(|i| make_tex(0x50_0000 + i * 0x40, if (i & 3) == 0 { mip0 } else { WHOLE }))
            .collect();
        let big_no_elide = vec![false; big];
        tracker.process_textures(&mut big_texs, &big_no_elide, &[], 1, 0, 0, 0);
        assert!(tracker.tex_slots.as_deref().unwrap().len() > FLAT_MAX_KEEP_CAP);

        tracker.clear();
        assert!(tracker.buf_slots.is_none());
        assert!(tracker.tex_slots.is_none());
        assert_eq!(tracker.buf_len, 0);
        assert_eq!(tracker.tex_len, 0);
        assert!(tracker.sub_dirty_slots.is_empty());

        // 5. `u32::MAX` stamp wrap zeros slot stamps and resets stamp to 1.
        let mut b_wrap = vec![uav_buf];
        let mut k_wrap = vec![0x7770usize];
        tracker.process_buffers(&mut b_wrap, &mut k_wrap, 1, 0, 0, 0);
        let mut t_wrap = vec![make_tex(0x8880, WHOLE)];
        tracker.process_textures(&mut t_wrap, &[false], &[], 1, 0, 0, 0);
        tracker.buf_stamp = u32::MAX;
        tracker.tex_stamp = u32::MAX;
        tracker.clear();
        assert_eq!(tracker.buf_stamp, 1);
        assert_eq!(tracker.tex_stamp, 1);
        assert!(!tracker.has_tex_whole(0x8880));
        let mut b_after_wrap = vec![uav_buf];
        let mut k_after_wrap = vec![0x7770usize];
        tracker.process_buffers(&mut b_after_wrap, &mut k_after_wrap, 1, 0, 0, 0);
        assert_eq!(b_after_wrap.len(), 1);
    }

    #[test]
    fn barrier_group_snapshot_roundtrip() {
        let buf_recs = [
            BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
            BufferRecord {
                sync: [SYNC_COPY, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT],
                resource: 0,
                offset: 64,
                size: 256,
            },
        ];
        let tex_recs = [TextureRecord {
            sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            resource: 0,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        }];
        let src_groups = [
            Group { kind: GROUP_BUFFER, count: 2, records: buf_recs.as_ptr().cast() },
            Group { kind: GROUP_TEXTURE, count: 1, records: tex_recs.as_ptr().cast() },
            Group { kind: 99, count: 1, records: buf_recs.as_ptr().cast() },
        ];
        let mut out_groups = Vec::new();
        let mut out_words = Vec::new();
        let (start, len) = snapshot_groups_into(
            src_groups.len() as u32,
            src_groups.as_ptr().cast(),
            &mut out_groups,
            &mut out_words,
        );
        assert_eq!((start, len), (0, 3));
        assert_eq!(out_groups[0].0, GROUP_BUFFER);
        assert_eq!(out_groups[0].1, 2);
        assert_eq!(out_groups[1].0, GROUP_TEXTURE);
        assert_eq!(out_groups[1].1, 1);
        assert_eq!(out_groups[2], (99, 1, u32::MAX));
        assert_eq!(out_words.len(), 2 * (size_of::<BufferRecord>() / 8) + (size_of::<TextureRecord>() / 8));

        // Verify reconstructed records match byte-for-byte via `read()` and raw pointer copy.
        let rebuilt: Vec<Group> = out_groups
            .iter()
            .map(|&(kind, count, word_off)| Group {
                kind,
                count,
                records: if word_off == u32::MAX {
                    std::ptr::null()
                } else {
                    unsafe { out_words.as_ptr().add(word_off as usize).cast::<u8>() }
                },
            })
            .collect();
        // Verify exact record contents for buffer & texture groups.
        let got_bufs = unsafe { std::slice::from_raw_parts(rebuilt[0].records.cast::<BufferRecord>(), 2) };
        assert_eq!(got_bufs[0].sync, buf_recs[0].sync);
        assert_eq!(got_bufs[1].offset, 64);
        assert_eq!(got_bufs[1].size, 256);
        let got_tex = unsafe { &*rebuilt[1].records.cast::<TextureRecord>() };
        assert_eq!(got_tex.layout, tex_recs[0].layout);
        assert_eq!(got_tex.sub, WHOLE);

        let mut orig = Read::default();
        let mut snap = Read::default();
        read(src_groups.len() as u32, src_groups.as_ptr().cast(), &mut orig);
        read(rebuilt.len() as u32, rebuilt.as_ptr().cast(), &mut snap);
        assert_eq!(orig.kept, snap.kept);
        assert_eq!(orig.orders_indirect, snap.orders_indirect);
        assert_eq!(orig.dropped, snap.dropped);
    }

    #[test]
    fn pending_barriers_roundtrip_order_capacity_and_virtual_resolve() {
        let mut pending = PendingBarriers::default();
        assert!(pending.is_empty());

        // Empty group call records nothing.
        pending.push_groups(0, std::ptr::null());
        assert!(pending.is_empty());

        // Interleaved global buffer barrier (null resource -> FULL/global fallback)
        // followed by a transition slice, then another null-group sentinel.
        let buf_rec = [BufferRecord {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            resource: 0,
            offset: 0,
            size: u64::MAX,
        }];
        let grp = [Group { kind: GROUP_BUFFER, count: 1, records: buf_rec.as_ptr().cast() }];
        pending.push_groups(1, grp.as_ptr().cast());
        let tr = [Transition { resource: 0, sub: ALL_SUBRESOURCES, before: 0x8, after: 0x80 }];
        pending.push_transitions(&tr);
        pending.push_groups(1, std::ptr::null());
        assert!(!pending.is_empty());
        assert_eq!(pending.ops.len(), 3);
        assert!(matches!(pending.ops[0], PendingOp::Groups { start: 0, len: 1 }));
        assert!(matches!(pending.ops[1], PendingOp::Transitions { start: 0, len: 1 }));
        assert!(matches!(pending.ops[2], PendingOp::Groups { start: 1, len: 1 }));

        // Verify `resolve_pending_barriers` resolves pure-global + unbacked-transition
        // snapshots with no D3D12 device and preserves the global barrier batch.
        let (resolved, batches, side_effects) =
            resolve_pending_barriers(&pending).expect("pure-global resolves virtually");
        assert!(!batches.is_empty());
        assert!(side_effects.is_empty());
        assert!(resolved.entries.is_empty());
        assert!(resolved.named.is_empty());
        assert!(resolved.held_copies.is_empty());
        assert!(resolved.discard_events.is_empty());
        assert!(batches.iter().any(Batch::full));

        // Verify `clear()` resets logical state while retaining allocation capacity across Reset().
        let ops_cap = pending.ops.capacity();
        let grp_cap = pending.groups.capacity();
        let word_cap = pending.words.capacity();
        let tr_cap = pending.transitions.capacity();
        pending.clear();
        assert!(pending.is_empty());
        assert_eq!(pending.ops.capacity(), ops_cap);
        assert_eq!(pending.groups.capacity(), grp_cap);
        assert_eq!(pending.words.capacity(), word_cap);
        assert_eq!(pending.transitions.capacity(), tr_cap);
    }

    #[test]
    fn pending_barriers_virtual_resolve_dedups_redundant_full_global() {
        let mut pending = PendingBarriers::default();
        pending.push_groups(1, std::ptr::null());
        pending.push_groups(1, std::ptr::null());
        let (_resolved, batches, side_effects) =
            resolve_pending_barriers(&pending).expect("double FULL resolves virtually");
        assert!(side_effects.is_empty());
        if (barrier_flags() & BF_DEDUP_GLOBAL) != 0 {
            assert_eq!(batches.len(), 1);
            assert!(batches[0].full());
        } else {
            assert_eq!(batches.len(), 2);
        }
    }

    #[test]
    fn pooled_non_rt_uav_discard_is_copied_and_boxes_cover_once() {
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        for to in [
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_GENERIC_READ,
        ] {
            assert_eq!(
                taken([LAYOUT_UNDEFINED, to], 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, R11G11B10, 1),
                Some(Taken::Copied)
            );
            assert_eq!(
                taken([LAYOUT_UNDEFINED, to], 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, RGBA8_TYPELESS, 1),
                Some(Taken::Copied)
            );
            assert_eq!(
                taken([LAYOUT_UNDEFINED, to], 0, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, R11G11B10, 1),
                Some(Taken::Kept)
            );
        }
        for (height, depth, pitch) in [(2160, 1, 30720), (90, 128, 1280), (1025, 1, 8192), (1, 1, 256)] {
            let mut seen = vec![0u8; (height * depth) as usize];
            for [y, z, rows, slices] in zero_boxes(height, depth, pitch) {
                assert!(u64::from(rows) * u64::from(slices) * u64::from(pitch) <= ZERO_TEXELS);
                for zz in z..z + slices {
                    for yy in y..y + rows {
                        seen[(zz * height + yy) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1));
        }
    }

    #[test]
    fn copied_batch_uses_chain_end_and_skips_overlapping_ranges() {
        let mk = |res: usize, sub: [u32; 6], from: u32, to: u32, flags: u32| Texture {
            sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [from, to],
            resource: res as *mut core::ffi::c_void,
            sub,
            flags,
        };
        let textures = [
            mk(0x1000, [0, 0, 0, 0, 0, 0], LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            mk(0x1000, [0, 0, 0, 0, 0, 0], LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            mk(0x2000, [0, 0, 0, 0, 0, 0], LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            mk(0x2000, WHOLE, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
        ];
        let (there, back) = copied_batch(&textures, &[0, 2]);
        assert_eq!((there.len(), back.len()), (1, 1));
        assert_eq!(there[0].resource as usize, 0x1000);
        assert_eq!(there[0].layout, [LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST]);
        assert_eq!(back[0].layout, [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ]);
    }

    #[test]
    fn copied_batch_large_unique_and_multi_resources_match_exact_chain() {
        let mk = |res: usize, sub: [u32; 6], from: u32, to: u32, flags: u32| Texture {
            sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [from, to],
            resource: res as *mut core::ffi::c_void,
            sub,
            flags,
        };
        let textures = [
            mk(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            mk(0x2000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ, 1),
            mk(0x3000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_UNDEFINED, 1), // ends undefined -> skip
            mk(0x4000, [0, 0, 0, 0, 0, 0], LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            mk(0x4000, [0, 0, 0, 0, 0, 0], LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            mk(0x5000, [0, 0, 0, 0, 0, 0], LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            mk(0x5000, WHOLE, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0), // overlapping -> skip
        ];
        let (there, back) = copied_batch(&textures, &[0, 0, 1, 2, 3, 5]);
        assert_eq!((there.len(), back.len()), (3, 3));
        assert_eq!(there[0].resource as usize, 0x1000);
        assert_eq!(there[1].resource as usize, 0x2000);
        assert_eq!(there[2].resource as usize, 0x4000);
        assert_eq!(there[2].layout, [LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST]);
        assert_eq!(back[2].layout, [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ]);
    }

    #[test]
    fn scoped_buffer_copy_never_emits_rtas_bits() {
        for rt in [false, true] {
            let (sync, access) = scoped_buffer_copy_sync_access(rt);
            assert_eq!(sync & SYNC_COPY_RTAS, 0, "SYNC_COPY_RTAS invalid on non-RTAS buffer");
            assert_eq!(
                access & (ACCESS_RTAS_READ | ACCESS_RTAS_WRITE),
                0,
                "RTAS access bits invalid on non-RTAS D3D12_BUFFER_BARRIER (D3D12 error 1332)"
            );
            assert_ne!(access & ACCESS_SHADER_RESOURCE, 0);
            assert_ne!(access & ACCESS_UNORDERED_ACCESS, 0);
            if rt {
                assert_ne!(sync & SYNC_RAYTRACING, 0);
                assert_ne!(sync & SYNC_BUILD_RTAS, 0);
            }
        }
    }

    #[test]
    fn title_copy_brackets_shader_resource_and_in_list_write_layouts_only() {
        for layout in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_COPY_SOURCE, LAYOUT_DIRECT_GENERIC_READ] {
            assert!(!needs_title_copy_bracket(layout, false));
            assert!(!needs_title_copy_bracket(layout, true));
            assert!(!needs_layer_copy_bracket(layout, false));
            assert!(!needs_layer_copy_bracket(layout, true));
        }
        for layout in [LAYOUT_SHADER_RESOURCE, LAYOUT_DIRECT_SHADER_RESOURCE, LAYOUT_COMPUTE_SHADER_RESOURCE] {
            // Title copies only bracket when the layout is proven in this list (avoid stale cross-list SRV).
            assert!(!needs_title_copy_bracket(layout, false));
            assert!(needs_title_copy_bracket(layout, true));
            // Host-layer copies (dlssfg, alias) also bracket resting SRV textures from earlier lists.
            assert!(needs_layer_copy_bracket(layout, false));
            assert!(needs_layer_copy_bracket(layout, true));
        }
        for layout in [LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS, LAYOUT_COPY_DEST] {
            assert!(!needs_title_copy_bracket(layout, false));
            assert!(needs_title_copy_bracket(layout, true));
            assert!(!needs_layer_copy_bracket(layout, false));
            assert!(needs_layer_copy_bracket(layout, true));
        }
        assert!(!needs_title_copy_bracket(LAYOUT_UNDEFINED, false));
        assert!(!needs_title_copy_bracket(LAYOUT_UNDEFINED, true));
        assert!(!needs_layer_copy_bracket(LAYOUT_UNDEFINED, false));
        assert!(!needs_layer_copy_bracket(LAYOUT_UNDEFINED, true));
    }

    #[test]
    fn resolve_subresource_layout_sourced_tracks_in_list_provenance() {
        let shape = [3, 2, 1];
        let entries = [
            ([2, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            ([0, 3, 1, 1, 0, 1], LAYOUT_SHADER_RESOURCE),
            ([1, 1, 1, 1, 0, 1], LAYOUT_UNORDERED_ACCESS),
        ];
        assert_eq!(resolve_subresource_layout_sourced(shape, LAYOUT_COMMON, entries, 0), Some((LAYOUT_COMMON, false)));
        assert_eq!(resolve_subresource_layout_sourced(shape, LAYOUT_COMMON, entries, 2), Some((LAYOUT_RENDER_TARGET, true)));
        assert_eq!(resolve_subresource_layout_sourced(shape, LAYOUT_COMMON, entries, 3), Some((LAYOUT_SHADER_RESOURCE, true)));
        assert_eq!(resolve_subresource_layout_sourced(shape, LAYOUT_COMMON, entries, 4), Some((LAYOUT_UNORDERED_ACCESS, true)));
        assert_eq!(resolve_subresource_layout_sourced(shape, LAYOUT_COMMON, entries, 5), Some((LAYOUT_SHADER_RESOURCE, true)));
        assert_eq!(resolve_subresource_layout_sourced(shape, LAYOUT_COMMON, entries, 6), None);
    }

    #[test]
    fn clearable_promotes_only_single_sample_renderable_uav_textures() {
        const TARGET: u32 = 1;
        const DEPTH: u32 = 2;
        const UNORDERED: u32 = 4;
        // Single-sample concrete renderable UAV -> promoted.
        assert!(clearable_with(UNORDERED, 28, 1, |f| f == 28));
        // Single-sample renderable typeless UAV (`R8G8B8A8_TYPELESS = 27 -> R8G8B8A8_UNORM = 28`) -> promoted.
        assert!(clearable_with(UNORDERED, 27, 1, |f| f == 28));
        // Non-renderable formats (e.g. R9G9B9E5, D32_FLOAT, D16_UNORM, R32G32B32_FLOAT,
        // NV12, P208) -> never promoted even if the callback returns true (`BNT-002`).
        assert!(!clearable_with(UNORDERED, 67, 1, |_| false));
        for non_rt in [6, 40, 55, 67, 103, 130] {
            assert!(!clearable_with(UNORDERED, non_rt, 1, |_| true));
        }
        // Block-compressed typeless (`BC1_TYPELESS = 70`) -> never renderable.
        assert!(!clearable_with(UNORDERED, 70, 1, |_| true));
        // Already RT, or depth, or no UAV, or MSAA -> not promoted.
        assert!(!clearable_with(UNORDERED | TARGET, 28, 1, |_| true));
        assert!(!clearable_with(UNORDERED | DEPTH, 28, 1, |_| true));
        assert!(!clearable_with(0, 28, 1, |_| true));
        assert!(!clearable_with(UNORDERED, 28, 4, |_| true));
        // `taken()` classifies promoted concrete & typeless UAV discards as `Cleared`,
        // while keeping `Kept` / `Written` skipped!
        let rt_uav = D3D12_RESOURCE_FLAGS(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0);
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 1, rt_uav, 28, 1), Some(Taken::Cleared));
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 1, rt_uav, 27, 1), Some(Taken::Cleared));
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 0, rt_uav, 28, 1), Some(Taken::Kept));
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_COPY_DEST], 1, rt_uav, 28, 1), Some(Taken::Written));
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 1, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, 67, 1),
            Some(Taken::Copied)
        );
        // `48-amer dd1af49` (`W23A-14`): pooled RT+UAV with non-RT-clearable format entering UAV
        // with discard still zeroes via `Taken::Copied`.
        assert!(discarded_into_uav([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 1));
        assert!(discarded_into_uav([LAYOUT_UNDEFINED, LAYOUT_DIRECT_UNORDERED_ACCESS], 1));
        assert!(discarded_into_uav([LAYOUT_UNDEFINED, LAYOUT_COMPUTE_UNORDERED_ACCESS], 1));
        assert!(!discarded_into_uav([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 0));
        assert!(!discarded_into_uav([LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET], 1));
        assert!(!discarded_into_uav([LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS], 1));
        assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], 1, rt_uav, 67, 1), Some(Taken::Copied));
    }

    #[test]
    fn clear_subresource_bounds_covers_3d_and_single_mip_ranges() {
        assert_eq!(clear_subresource_bounds([ALL_SUBRESOURCES, 0, 0, 0, 0, 0], 4, 1), (0..4, 0, 1));
        assert_eq!(clear_subresource_bounds([2, 0, 0, 0, 0, 0], 4, 1), (2..3, 0, 1));
        assert_eq!(clear_subresource_bounds([1, 2, 0, 1, 0, 1], 4, 1), (1..3, 0, 1));
    }

    #[test]
    fn sync_split_preserved_by_compute_texture_side_and_sync_covers() {
        assert!(!sync_covers(SYNC_ALL, SYNC_SPLIT));
        assert!(!sync_covers(SYNC_SPLIT, SYNC_COMPUTE_SHADING));
        assert!(sync_covers(SYNC_SPLIT, SYNC_SPLIT));
        assert_eq!(
            compute_texture_side(SYNC_SPLIT, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE),
            Some((SYNC_SPLIT, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE))
        );
    }

    #[test]
    fn range_covers_and_coalesce_textures_dedup_subranges_without_global_fallback() {
        assert!(range_covers(WHOLE, [0, 1, 0, 1, 0, 1]));
        assert!(range_covers([0, 4, 0, 2, 0, 1], [1, 2, 0, 1, 0, 1]));
        assert!(!range_covers([1, 2, 0, 1, 0, 1], [0, 4, 0, 2, 0, 1]));
        let mut tex = vec![
            Texture {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                resource: 0x1000 as *mut std::ffi::c_void,
                sub: [0, 4, 0, 1, 0, 1],
                flags: 0,
            },
            Texture {
                sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                resource: 0x1000 as *mut std::ffi::c_void,
                sub: [1, 2, 0, 1, 0, 1],
                flags: 0,
            },
        ];
        coalesce_textures(&mut tex);
        assert_eq!(tex.len(), 1);
        assert_eq!(tex[0].sub, [0, 4, 0, 1, 0, 1]);
    }

    #[test]
    fn coalesce_textures_packs_contiguous_subranges_and_preserves_split_and_no_elide() {
        assert_eq!(
            merge_adjacent_subrange([0, 2, 0, 1, 0, 1], [2, 2, 0, 1, 0, 1]),
            Some([0, 4, 0, 1, 0, 1])
        );
        assert_eq!(
            merge_adjacent_subrange([0, 2, 1, 1, 0, 1], [0, 2, 0, 1, 0, 1]),
            Some([0, 2, 0, 2, 0, 1])
        );
        assert_eq!(
            merge_adjacent_subrange([0, 2, 0, 2, 0, 1], [0, 2, 0, 2, 1, 1]),
            Some([0, 2, 0, 2, 0, 2])
        );
        // Non-contiguous, mismatched extents, flattened indices, or ALL_SUBRESOURCES never merge.
        assert_eq!(merge_adjacent_subrange([0, 1, 0, 1, 0, 1], [2, 1, 0, 1, 0, 1]), None);
        assert_eq!(merge_adjacent_subrange([0, 2, 0, 2, 0, 1], [2, 1, 0, 1, 0, 1]), None);
        assert_eq!(merge_adjacent_subrange([0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]), None);
        assert_eq!(merge_adjacent_subrange(WHOLE, [0, 1, 0, 1, 0, 1]), None);

        let res_a = 0x2000 as *mut std::ffi::c_void;
        let res_b = 0x3000 as *mut std::ffi::c_void;
        let base_uav = |resource, sub, sync| Texture {
            sync,
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            resource,
            sub,
            flags: 0,
        };
        let bloom_before = TEX_BLOOM_SKIPS.load(std::sync::atomic::Ordering::Relaxed);
        let packed_before = TEX_RUNS_PACKED.load(std::sync::atomic::Ordering::Relaxed);
        let mut tex = vec![
            base_uav(res_a, [0, 2, 0, 1, 0, 1], [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]),
            base_uav(res_a, [2, 2, 0, 1, 0, 1], [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]),
            base_uav(res_a, [0, 4, 1, 1, 0, 1], [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]),
            // Distinct resource misses the bloom filter on first sight.
            base_uav(res_b, [0, 1, 0, 1, 0, 1], [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]),
            // SYNC_SPLIT half-barrier and no_elide-flagged entry must never be absorbed.
            base_uav(res_a, [0, 4, 0, 2, 0, 1], [SYNC_SPLIT, SYNC_COMPUTE_SHADING]),
            base_uav(res_a, [0, 4, 2, 1, 0, 1], [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING]),
        ];
        let mut no_elide = vec![false, false, false, false, false, true];
        coalesce_textures_inner(&mut tex, Some(&mut no_elide));
        assert_eq!(tex.len(), 4);
        assert_eq!(no_elide.len(), 4);
        assert_eq!(tex[0].resource, res_a);
        assert_eq!(tex[0].sub, [0, 4, 0, 2, 0, 1]);
        assert_eq!(tex[1].resource, res_b);
        assert_eq!(tex[2].sync[0], SYNC_SPLIT);
        assert_eq!(tex[3].sub, [0, 4, 2, 1, 0, 1]);
        assert!(no_elide[3]);
        assert!(TEX_BLOOM_SKIPS.load(std::sync::atomic::Ordering::Relaxed) >= bloom_before + 2);
        assert!(TEX_RUNS_PACKED.load(std::sync::atomic::Ordering::Relaxed) >= packed_before + 2);
    }

    #[test]
    fn compute_texture_side_forbids_uav_in_shared_common_only() {
        // W9A-7 (`20-tequila 28ca2f1`): UAV access is stripped on shared LAYOUT_COMMON,
        // permitted on LAYOUT_COMPUTE_QUEUE_COMMON (which DIRECT_QUEUE_COMMON maps to).
        let (s, a, l) = compute_texture_side(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, LAYOUT_COMMON).unwrap();
        assert_eq!(l, LAYOUT_COMMON);
        assert_eq!(s, SYNC_NONE);
        assert_eq!(a & ACCESS_UNORDERED_ACCESS, 0);

        let (s2, a2, l2) = compute_texture_side(
            SYNC_COMPUTE_SHADING,
            ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON.0 as u32,
        )
        .unwrap();
        assert_eq!(l2, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON.0 as u32);
        assert_eq!(s2, SYNC_COMPUTE_SHADING);
        assert_eq!(a2, ACCESS_UNORDERED_ACCESS);

        let (_, a3, _) = compute_texture_side(
            SYNC_COMPUTE_SHADING,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
            LAYOUT_COMMON,
        )
        .unwrap();
        assert_eq!(a3, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST);
    }

    #[test]
    fn s3_blackwell_fast_clear_flush_and_post_zero_after() {
        assert_eq!(post_zero_after(SYNC_NONE, ACCESS_NO_ACCESS), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(
            post_zero_after(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS),
            (SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS)
        );
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, true, true, false, false));
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, false, true, true, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, true, false, false));
        assert!(should_zero_on_discard(DiscardZeroMode::All, false, false, false, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Off, true, true, true, false));

        // Path A: PriorInList::Uniform(LAYOUT_UNORDERED_ACCESS) rewrites pre-clear from UAV -> RT (no DISCARD).
        let mut read = Read::default();
        read.textures.push(Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_NONE],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS],
            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            resource: 0x2000 as *mut std::ffi::c_void,
            sub: WHOLE,
            flags: 1,
        });
        read.aliased_clears.push((0, 0, WHOLE));
        read.prior_in_list
            .push((0, PriorInList::Uniform(LAYOUT_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING)));
        prepare_aliased_zeros(&mut read, true, false, true);
        assert_eq!(read.textures[0].layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET]);
        assert_eq!(read.textures[0].flags, 0);
        assert!(read.kept.is_empty(), "tracked Uniform prior needs no global FLUSH_FOR_RT_CLEAR");
        assert_eq!(read.post_clear_barriers.len(), 1);
        assert_eq!(read.post_clear_barriers[0].sync, [SYNC_RENDER_TARGET, SYNC_ALL]);
        assert_eq!(read.post_clear_barriers[0].access, [ACCESS_RENDER_TARGET, ACCESS_COMMON]);
        assert_eq!(read.widened_sync, vec![(0, SYNC_ALL)]);

        // Path B: PriorInList::Ambiguous emits companion FLUSH_FOR_RT_CLEAR global barrier.
        let mut read2 = Read::default();
        read2.textures.push(Texture {
            sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            resource: 0x3000 as *mut std::ffi::c_void,
            sub: WHOLE,
            flags: 1,
        });
        read2.aliased_clears.push((0, 0, WHOLE));
        read2.prior_in_list.push((0, PriorInList::Ambiguous));
        prepare_aliased_zeros(&mut read2, true, false, true);
        assert_eq!(read2.textures[0].sync, [SYNC_ALL, SYNC_RENDER_TARGET]);
        assert_eq!(read2.textures[0].access, [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET]);
        assert_eq!(read2.kept, vec![FLUSH_FOR_RT_CLEAR]);

        // V4-B4: `s3_l2_flush_for_arch` defaults on only for Blackwell; explicit 1/0 override.
        assert!(!s3_l2_flush_for_arch(None, false));
        assert!(s3_l2_flush_for_arch(None, true));
        assert!(!s3_l2_flush_for_arch(Some("auto"), false));
        assert!(s3_l2_flush_for_arch(Some("auto"), true));
        assert!(s3_l2_flush_for_arch(Some("1"), false));
        assert!(s3_l2_flush_for_arch(Some("force"), false));
        assert!(!s3_l2_flush_for_arch(Some("0"), true));
        assert!(!s3_l2_flush_for_arch(Some("off"), true));
        assert!(!s3_l2_flush_for_arch(Some("no_l2"), true));
        assert!(!s3_l2_flush_for_arch(Some("no_l2_flush"), true));
        assert!(parse_s3_fast_clear(Some("no_l2")));
        assert!(parse_s3_fast_clear(Some("no_l2_flush")));
        assert!(is_blackwell_gpu(crate::vendor::NVIDIA, 0x2B85));
        assert!(!is_blackwell_gpu(crate::vendor::NVIDIA, 0x2208)); // RTX 3080 Ti (Ampere)
        assert!(!is_blackwell_gpu(crate::vendor::NVIDIA, 0x2684)); // RTX 4090 (Ada)
        assert!(!is_blackwell_gpu(crate::vendor::AMD, 0x2B85));

        // Non-Blackwell (`s3_l2_flush = false`): no global `FLUSH_FOR_RT_CLEAR`, keeps
        // scoped `SyncBefore`, and only widens `SYNC_NONE` on the texture barrier itself.
        let mut read3 = Read::default();
        read3.textures.push(Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            resource: 0x4000 as *mut std::ffi::c_void,
            sub: WHOLE,
            flags: 1,
        });
        read3.textures.push(Texture {
            sync: [SYNC_NONE, SYNC_RENDER_TARGET],
            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
            resource: 0x5000 as *mut std::ffi::c_void,
            sub: WHOLE,
            flags: 1,
        });
        read3.aliased_clears.push((0, 0, WHOLE));
        read3.aliased_clears.push((1, 1, WHOLE));
        prepare_aliased_zeros(&mut read3, true, false, false);
        assert!(read3.kept.is_empty());
        assert_eq!(read3.textures[0].sync[0], SYNC_COMPUTE_SHADING);
        assert_eq!(read3.textures[1].sync[0], SYNC_ALL);

        // Even with `s3_l2_flush = true`, an explicit non-`UNDEFINED` DISCARD layout does
        // not emit a blanket `FLUSH_FOR_RT_CLEAR` or drop its prior `AccessBefore`.
        let mut read4 = Read::default();
        read4.textures.push(Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_RENDER_TARGET],
            access: [ACCESS_RENDER_TARGET, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_RENDER_TARGET],
            resource: 0x6000 as *mut std::ffi::c_void,
            sub: WHOLE,
            flags: 1,
        });
        read4.aliased_clears.push((0, 0, WHOLE));
        prepare_aliased_zeros(&mut read4, true, false, true);
        assert!(read4.kept.is_empty());
        assert_eq!(read4.textures[0].access[0], ACCESS_RENDER_TARGET);

        // GH #7: with `s3_l2_flush = true`, an explicit non-`UNDEFINED` DISCARD whose
        // `AccessBefore` is `NO_ACCESS` (e.g. from `SYNC_NONE`) stays execution-only under
        // `wait_for_the_memory`, so it still emits `FLUSH_FOR_RT_CLEAR` on Blackwell.
        let mut read5 = Read::default();
        read5.textures.push(Texture {
            sync: [SYNC_NONE, SYNC_RENDER_TARGET],
            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_RENDER_TARGET],
            resource: 0x7000 as *mut std::ffi::c_void,
            sub: WHOLE,
            flags: 1,
        });
        read5.aliased_clears.push((0, 0, WHOLE));
        prepare_aliased_zeros(&mut read5, true, false, true);
        assert_eq!(read5.textures[0].sync[0], SYNC_ALL);
        assert_eq!(read5.textures[0].access[0], ACCESS_NO_ACCESS);
        assert_eq!(read5.kept, vec![FLUSH_FOR_RT_CLEAR]);

        // `ensure_rt_clear_flush` skips pushing when a subsuming barrier (`SYNC_DRAW`) exists
        // and updates the Stage 0 emitted/subsumed counters.
        let (emitted_before, subsumed_before) = rt_clear_l2_flush_counts();
        let mut kept = vec![Global {
            sync: [SYNC_ALL, SYNC_DRAW],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        }];
        ensure_rt_clear_flush(&mut kept);
        assert_eq!(kept.len(), 1);
        let mut empty = Vec::new();
        ensure_rt_clear_flush(&mut empty);
        assert_eq!(empty, vec![FLUSH_FOR_RT_CLEAR]);
        assert_eq!(
            rt_clear_l2_flush_counts(),
            (emitted_before + 1, subsumed_before + 1)
        );
    }

    #[test]
    fn copy_source_waits_and_raytracing_sync() {
        for rt in [false, true] {
            let un_scoped = Wait::BufferCopyBefore.global_for_mode(false, rt, true);
            assert_eq!(un_scoped, COPY_SOURCE_WAIT);
            assert!(un_scoped.global_takes());
            let tex_before_unscoped = Wait::TextureCopyBefore.global_for_mode(false, rt, true);
            assert_eq!(tex_before_unscoped, COPY_SOURCE_WAIT);
            assert!(tex_before_unscoped.global_takes());
            let tex_before_scoped = Wait::TextureCopyBefore.global_for_mode(true, rt, true);
            assert_eq!(tex_before_scoped.sync[0] & SYNC_ALL, 0);
            assert_eq!(
                tex_before_scoped.access[1],
                ACCESS_COPY_SOURCE | ACCESS_COPY_DEST,
                "NVIDIA COPY_SOURCE_BARRIER named access preserved",
            );
            assert_ne!(tex_before_scoped.access[0], ACCESS_COMMON);
            assert!(tex_before_scoped.global_takes());
            let old = Wait::BufferCopyBefore.global_for_mode(false, rt, false);
            assert_ne!(old, COPY_SOURCE_WAIT);
            assert!(old.global_takes());
        }
        let (b_rt, n_rt) = card_copy_barriers_before_with_rt(
            false,
            true,
            Some(0x1000 as *mut core::ffi::c_void),
            0x2000 as *mut core::ffi::c_void,
            false,
        );
        assert_eq!(n_rt, 1);
        assert_ne!(b_rt[0].sync[0] & SYNC_RAYTRACING, 0);
        let (b_cmp, n_cmp) = card_copy_barriers_before_with_rt(
            true,
            true,
            Some(0x1000 as *mut core::ffi::c_void),
            0x2000 as *mut core::ffi::c_void,
            false,
        );
        assert_eq!(n_cmp, 1);
        assert_eq!(b_cmp[0].sync[0] & SYNC_RAYTRACING, 0);
    }

    #[test]
    fn decode_sync_wait_flags_scopes_known_flushes_and_keeps_pfp_full() {
        // Pure I$/K$ invalidates are no-ops without PFP.
        for ro in [0x1, 0x2, 0x3, 0x80, 0x83] {
            assert!(decode_sync_wait_flags(ro, 0).is_none(), "ro={ro:#x}");
            // With TOP_SELECT_ENGINE_PFP set, even RO_CACHE_ONLY must stay FULL.
            assert_eq!(decode_sync_wait_flags(ro, 0x8000_0000), Some(FULL));
        }
        // CS partial flush + GL2 cache bit narrows to (COMPUTE | RAYTRACING) UAV -> ALL (7748fa50).
        let cs = decode_sync_wait_flags(0x0010_0000 | 0x0000_4000, 0).expect("cs barrier");
        assert_eq!(cs.sync, [SYNC_COMPUTE_SHADING | SYNC_RAYTRACING, SYNC_ALL]);
        assert_eq!(cs.access, [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]);
        assert!(cs.global_takes());
        // VS partial flush narrows to VERTEX_SHADING UAV -> ALL.
        let vs = decode_sync_wait_flags(0x0020_0000, 0).expect("vs barrier");
        assert_eq!(vs.sync, [SYNC_VERTEX_SHADING, SYNC_ALL]);
        assert_eq!(vs.access, [ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]);
        assert!(vs.global_takes());
        // STREAMOUT flush narrows to VERTEX_SHADING STREAM_OUTPUT -> ALL.
        let so = decode_sync_wait_flags(0x0080_0000, 0).expect("so barrier");
        assert_eq!(so.sync, [SYNC_VERTEX_SHADING, SYNC_ALL]);
        assert_eq!(so.access, [ACCESS_STREAM_OUTPUT, ACCESS_COMMON]);
        assert!(so.global_takes());
        // PS partial flush narrows sync to PS|RT|DS and keeps global_takes()-valid access.
        let ps = decode_sync_wait_flags(0x0040_0000, 0).expect("ps barrier");
        assert_eq!(ps.sync, [SYNC_PIXEL_SHADING | SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(ps.access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert!(ps.global_takes());
        // Color + depth flush narrows sync to RT|DS without draining compute.
        let cbdb = decode_sync_wait_flags(0x0004_0000 | 0x0008_0000, 0).expect("cbdb barrier");
        assert_eq!(cbdb.sync, [SYNC_RENDER_TARGET | SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(cbdb.access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert!(cbdb.global_takes());
        // Metadata/coherency/invalidate color & depth bits also map cleanly.
        let meta = decode_sync_wait_flags(0x4A00_0000, 0).expect("color meta");
        assert_eq!(meta.sync, [SYNC_RENDER_TARGET, SYNC_ALL]);
        let dmeta = decode_sync_wait_flags(0x3400_0000, 0).expect("depth meta");
        assert_eq!(dmeta.sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        // Zero flags, pure GL cache bits without a stage flush, PFP_SYNC_ME, SYNC_CPDMA, IDLE,
        // TOP_SELECT_ENGINE_PFP, and unknown bits must all remain FULL.
        for (flags, control) in [
            (0, 0),
            (0x0100_DF3C, 0),
            (0x0010_0000 | 0x0000_0040, 0), // PFP_SYNC_ME
            (0x0010_0000 | 0x0002_0000, 0), // SYNC_CPDMA
            (0x8000_0000, 0),               // IDLE
            (0x0010_0000, 0x8000_0000),     // TOP_SELECT_ENGINE_PFP
            (0x0010_0000 | 0x0001_0000, 0), // unknown bit 16
            (0x0010_0000 | 0x0000_2000, 0), // unknown bit 13
        ] {
            assert_eq!(decode_sync_wait_flags(flags, control), Some(FULL), "flags={flags:#x} control={control:#x}");
        }
    }

    #[test]
    fn buffer_barrier_rar_elision_and_war_no_access_narrowing() {
        let mk = |sync, access| Global { sync, access };
        let sh = [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING];
        // Pure RAR buffer barriers are elided regardless of `war_no_access`.
        for war in [false, true] {
            for access in [
                [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
                [ACCESS_VERTEX_BUFFER | ACCESS_INDEX_BUFFER, ACCESS_COPY_SOURCE],
                [ACCESS_SHADER_RESOURCE, ACCESS_INDIRECT_ARGUMENT],
            ] {
                assert_eq!(classify_buffer_barrier(mk(sh, access), war), BufferBarrierKind::ElideRar);
            }
        }
        // Pure WAR (non-indirect) narrows only when `war_no_access` is enabled.
        for (sync, access) in [
            (sh, [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]),
            ([SYNC_COPY, SYNC_COPY], [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST]),
            ([SYNC_EXECUTE_INDIRECT, SYNC_COMPUTE_SHADING], [ACCESS_INDIRECT_ARGUMENT, ACCESS_UNORDERED_ACCESS]),
            (sh, [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE]),
        ] {
            assert_eq!(classify_buffer_barrier(mk(sync, access), true), BufferBarrierKind::NarrowWar);
            assert_eq!(classify_buffer_barrier(mk(sync, access), false), BufferBarrierKind::Keep);
        }
        // Indirect-ordering WAR, COMMON, NO_ACCESS, RAW, WAW, SYNC_NONE, SYNC_SPLIT, unknown stay Keep.
        for (sync, access) in [
            ([SYNC_ALL_SHADING, SYNC_ALL], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS | ACCESS_INDIRECT_ARGUMENT]),
            ([SYNC_ALL_SHADING, SYNC_EXECUTE_INDIRECT], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS | ACCESS_INDIRECT_ARGUMENT]),
            (sh, [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS]),
            (sh, [ACCESS_SHADER_RESOURCE, ACCESS_COMMON]),
            (sh, [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS]),
            (sh, [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS]),
            (sh, [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]),
            (sh, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]),
            (sh, [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS]),
            ([SYNC_NONE, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]),
            ([SYNC_ALL_SHADING, SYNC_SPLIT], [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]),
            (sh, [ACCESS_SHADER_RESOURCE, 0x0040_0000]), // outside ACCESS_IMAGE
        ] {
            assert_eq!(classify_buffer_barrier(mk(sync, access), true), BufferBarrierKind::Keep);
        }

        // `global_takes` accepts execution-only `[NO_ACCESS, NO_ACCESS]` with non-NONE syncs only.
        assert!(mk(sh, [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]).global_takes());
        assert!(!mk([SYNC_NONE, SYNC_COMPUTE_SHADING], [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]).global_takes());
        assert!(!mk([SYNC_SPLIT, SYNC_COMPUTE_SHADING], [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]).global_takes());
        assert!(!mk([SYNC_COMPUTE_SHADING, SYNC_SPLIT], [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]).global_takes());
        assert!(!mk(sh, [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS]).global_takes());
        assert!(!mk(sh, [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS]).global_takes());
        assert!(!mk(sh, [ACCESS_NO_ACCESS | ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS]).global_takes());

        // W15A-7 (`46-ravana 6b505a4c`): `DEPTH_STENCIL_WRITE` before-access in a
        // global barrier is accepted only alongside `DEPTH_STENCIL_WRITE|READ`.
        assert!(mk(sh, [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_READ]).global_takes());
        assert!(mk(sh, [ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE]).global_takes());
        assert!(!mk(sh, [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_CONSTANT_BUFFER]).global_takes());
        assert!(!mk(sh, [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE]).global_takes());
        assert!(!mk(sh, [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]).global_takes());

        // `merge_access` never ORs `ACCESS_NO_ACCESS` with other bits (D3D12 id=1332).
        assert_eq!(merge_access(ACCESS_NO_ACCESS, ACCESS_NO_ACCESS), ACCESS_NO_ACCESS);
        assert_eq!(merge_access(ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS), ACCESS_UNORDERED_ACCESS);
        assert_eq!(merge_access(ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS), ACCESS_UNORDERED_ACCESS);
        assert_eq!(merge_access(ACCESS_NO_ACCESS, ACCESS_COMMON), ACCESS_COMMON);
        assert_eq!(merge_access(ACCESS_COMMON, ACCESS_NO_ACCESS), ACCESS_COMMON);

        // End-to-end `read_into` + `host_access` + `coalesce_globals` with unresolved buffer (`resource = 0`).
        let recs = [
            BufferRecord { sync: sh, access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER], resource: 0, offset: 0, size: u64::MAX },
            BufferRecord { sync: sh, access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS], resource: 0, offset: 0, size: u64::MAX },
        ];
        let grp = Group { kind: GROUP_BUFFER, count: recs.len() as u32, records: recs.as_ptr().cast() };
        let mut r = Read::default();
        read_into(None, 1, std::ptr::from_ref(&grp).cast(), &mut r, BF_INIT | BF_WAR_NO_ACCESS);
        assert_eq!(r.dropped, [0, 0]);
        assert_eq!(r.kept, vec![mk(sh, [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS])]);
        r.host_access();
        assert_eq!(r.kept, vec![mk(sh, [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS])]);

        // Coalescing a WAR `[NO_ACCESS, UAV]` scoped buffer barrier with `[UAV, SRV]` yields `[UAV, UAV|SRV]`.
        let res = 0x4000usize as *mut core::ffi::c_void;
        r.buffers.push(Buffer { sync: sh, access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS], resource: res, offset: 0, size: u64::MAX });
        r.buffers.push(Buffer { sync: sh, access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE], resource: res, offset: 0, size: u64::MAX });
        r.coalesce_buffers();
        assert_eq!(r.buffers.len(), 1);
        assert_eq!(r.buffers[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE]);

        // Compute-queue sanitization preserves `[NO_ACCESS, NO_ACCESS]` when both syncs survive.
        let cmp_ok = sanitize_compute_global(&mk([SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_NO_ACCESS; 2]));
        assert_eq!(cmp_ok, Some(mk([SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_NO_ACCESS; 2])));
        let cmp_drop = sanitize_compute_global(&mk([SYNC_INDEX_INPUT, SYNC_COMPUTE_SHADING], [ACCESS_NO_ACCESS; 2]));
        assert_eq!(cmp_drop, Some(mk([SYNC_ALL, SYNC_COMPUTE_SHADING], [ACCESS_COMMON; 2])));
    }

    #[test]
    fn copied_batch_skips_unorderable_none_after_and_split_entries() {
        let ok = Texture {
            sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
            layout: [LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS],
            resource: 0x1000 as *mut core::ffi::c_void,
            sub: WHOLE,
            flags: 1,
        };
        let none_after = Texture { sync: [SYNC_NONE, SYNC_NONE], ..ok };
        let split_begin = Texture { sync: [SYNC_NONE, SYNC_SPLIT], ..ok };
        let split_end = Texture { sync: [SYNC_SPLIT, SYNC_COMPUTE_SHADING], ..ok };
        assert!(orderable(&ok, &ok));
        assert!(!orderable(&none_after, &none_after));
        assert!(!orderable(&split_begin, &split_begin));
        assert!(!orderable(&split_end, &split_end));

        let before = unorderable_skipped();
        let (there, back) = copied_batch(&[ok], &[0]);
        assert_eq!((there.len(), back.len()), (1, 1));
        assert_eq!(unorderable_skipped(), before);

        // Skipped entries stay untouched (even `sync[0] == SYNC_NONE` is not widened to `SYNC_ALL`).
        for other in [none_after, split_begin, split_end] {
            let mut tex = [other];
            let (mut th, mut bk, mut idxs, mut picked, mut widened) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut seen = crate::host::FastMap::default();
            copied_batch_into(&mut tex, &[(0, 0)], &mut th, &mut bk, &mut idxs, &mut picked, &mut seen, &mut widened);
            assert!(th.is_empty() && bk.is_empty() && idxs.is_empty() && picked.is_empty() && widened.is_empty());
            assert_eq!(tex[0].sync, other.sync);
        }

        // Chain tail decides: a later waiting entry makes it orderable; a trailing SYNC_NONE skips.
        let waits = Texture {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
            flags: 0,
            ..ok
        };
        assert_eq!(copied_batch(&[none_after, waits], &[0]).0.len(), 1);
        assert!(copied_batch(&[ok, Texture { sync: [SYNC_COMPUTE_SHADING, SYNC_NONE], ..waits }], &[0]).0.is_empty());
        assert!(copied_batch(&[ok, Texture { sync: [SYNC_SPLIT, SYNC_COMPUTE_SHADING], ..waits }], &[0]).0.is_empty());

        // Large-batch (`use_index`, `len > 4`) path matches the exact exclusion.
        let large = [
            Texture { resource: 0x1000 as *mut core::ffi::c_void, ..ok },
            Texture { resource: 0x2000 as *mut core::ffi::c_void, ..none_after },
            Texture { resource: 0x3000 as *mut core::ffi::c_void, ..split_begin },
            Texture { resource: 0x4000 as *mut core::ffi::c_void, ..split_end },
            Texture { resource: 0x5000 as *mut core::ffi::c_void, ..ok },
        ];
        let (th, bk) = copied_batch(&large, &[0, 1, 2, 3, 4]);
        assert_eq!((th.len(), bk.len()), (2, 2));
        assert_eq!(th[0].resource as usize, 0x1000);
        assert_eq!(th[1].resource as usize, 0x5000);
        assert!(unorderable_skipped() >= before + 8);
    }
}

/// W9A+-3 (`26-mandy d16e4e2c1`/`d45466954`): Hardware verification that
/// `COPY_SOURCE_WAIT` and `card_copy_buffers_before_on` close the NVIDIA
/// dispatch/raster -> `CopyBufferRegion` stale-read race.
#[cfg(test)]
mod device_copy_source_tests {
    use super::{
        ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_UNORDERED_ACCESS, COPY_SOURCE_WAIT, FULL, Global,
        SYNC_ALL, SYNC_COMPUTE_SHADING, SYNC_COPY, Wait,
    };
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::Graphics::Dxgi::*;
    use windows::core::Interface;

    const GROUPS: u32 = 64;
    const EXPECTED: u32 = 64 * GROUPS;
    const PAIRS: u32 = 1024;
    const LISTS: u32 = 16;

    const COMPUTE_WRITER: &str = "RWByteAddressBuffer counters : register(u0);\n\
        cbuffer Pair : register(b0) { uint slot; };\n\
        [numthreads(64, 1, 1)] void main() { uint before; counters.InterlockedAdd(slot * 4, 1, before); }\n";

    #[test]
    fn the_waits_around_a_copy_are_global_barriers_d3d12_takes() {
        for on in [true, false] {
            for wait in [Wait::BufferCopyBefore, Wait::TextureCopyBefore, Wait::BufferCopyAfter, Wait::TextureCopyAfter] {
                assert!(wait.global_for_mode(false, false, on).global_takes(), "{on}");
            }
        }
        assert_ne!(
            Wait::TextureCopyBefore.global_for_mode(false, false, true),
            Wait::TextureCopyBefore.global_for_mode(false, false, false),
        );
        assert_eq!(
            COPY_SOURCE_WAIT.access,
            [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST]
        );
    }

    #[test]
    #[ignore = "requires D3D12 (device test)"]
    fn a_copy_behind_copy_source_wait_reads_what_shaders_wrote() {
        let code = crate::host::compile(COMPUTE_WRITER, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .expect("compute writer compiles");
        unsafe {
            let dxgi: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("DXGI");
            let adapter = dxgi.EnumAdapters(0).expect("adapter 0");
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).expect("device");
            let device = device.unwrap();
            let root = crate::host::root_signature_from_params(
                &device,
                &[
                    crate::host::root_param_constants(0, 1),
                    crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                ],
            )
            .expect("root sig");
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .expect("pso");
            let n = u64::from(PAIRS * LISTS);
            let make_buf = |ty, st| {
                let mut out: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: n * 4,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            Flags: if ty == D3D12_HEAP_TYPE_DEFAULT {
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                            } else {
                                D3D12_RESOURCE_FLAG_NONE
                            },
                            ..Default::default()
                        },
                        st,
                        None,
                        &mut out,
                    )
                    .expect("buffer");
                out.unwrap()
            };
            let counters = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let copies = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = make_buf(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .expect("queue");
            let mut kept = Vec::new();
            for l in 0..=LISTS {
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("alloc");
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .expect("list");
                let list7: ID3D12GraphicsCommandList7 = list.cast().expect("list7");
                if l == LISTS {
                    super::record(&list7, &[FULL], &[], &[]);
                    list.CopyBufferRegion(&back, 0, &copies, 0, n * 4);
                } else {
                    list.SetComputeRootSignature(&root);
                    list.SetPipelineState(&pso);
                    list.SetComputeRootUnorderedAccessView(1, counters.GetGPUVirtualAddress());
                    for p in 0..PAIRS {
                        let slot = l * PAIRS + p;
                        list.SetComputeRoot32BitConstant(0, slot, 0);
                        list.Dispatch(GROUPS, 1, 1);
                        super::card_copy_buffers_before_on(&list7, std::iter::once(&counters));
                        let at = u64::from(slot) * 4;
                        list.CopyBufferRegion(&copies, at, &counters, at, 4);
                    }
                }
                list.Close().expect("close");
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                kept.push((alloc, list));
            }
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            queue.Signal(&fence, 1).expect("signal");
            let start = std::time::Instant::now();
            while fence.GetCompletedValue() < 1 && start.elapsed().as_secs() < 60 {
                std::thread::yield_now();
            }
            assert!(fence.GetCompletedValue() >= 1 && device.GetDeviceRemovedReason().is_ok());
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).expect("map");
            let read = std::slice::from_raw_parts(data.cast::<u32>(), n as usize);
            let wrong = read.iter().filter(|&&v| v != EXPECTED).count();
            back.Unmap(0, None);
            assert_eq!(wrong, 0, "card_copy_buffers_before_on left {wrong} stale reads");
            let _ = (SYNC_ALL, SYNC_COMPUTE_SHADING, SYNC_COPY, Global { sync: [0, 0], access: [0, 0] });
        }
    }

    #[test]
    fn coalesce_texture_barriers_tail_collapses_full_and_3d_boxes() {
        use super::{
            ACCESS_COMMON, ACCESS_COPY_DEST, LAYOUT_COMMON, LAYOUT_COPY_DEST, SYNC_ALL, SYNC_COPY, Texture, WHOLE,
            coalesce_texture_barriers_tail,
        };
        let make = |sub: u32, layout: [u32; 2]| Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [ACCESS_COMMON, ACCESS_COPY_DEST],
            layout,
            resource: 0x1000 as *mut core::ffi::c_void,
            sub: [sub, 0, 0, 0, 0, 0],
            flags: 0,
        };
        // Full 2 mips x 3 slices x 1 plane => WHOLE
        let mut full: Vec<Texture> = (0..6).map(|s| make(s, [LAYOUT_COMMON, LAYOUT_COPY_DEST])).collect();
        coalesce_texture_barriers_tail([2, 3, 1], &mut full, 0);
        assert_eq!(full.len(), 1);
        assert_eq!(full[0].sub, WHOLE);

        // Partial 2 mips x 2 slices (slices 0..2 of 3) => 1 box [0, 2, 0, 2, 0, 1]
        let mut partial: Vec<Texture> = [0, 1, 2, 3]
            .into_iter()
            .map(|s| make(s, [LAYOUT_COMMON, LAYOUT_COPY_DEST]))
            .collect();
        coalesce_texture_barriers_tail([2, 3, 1], &mut partial, 0);
        assert_eq!(partial.len(), 1);
        assert_eq!(partial[0].sub, [0, 2, 0, 2, 0, 1]);
    }

    #[test]
    fn branchless_helpers_match_semantics_and_war_stays_opt_in() {
        use super::{
            ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE,
            ACCESS_UNORDERED_ACCESS, BufferBarrierKind, Global, LAYOUT_COMMON,
            LAYOUT_COPY_DEST, LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_WRITE,
            LAYOUT_DIRECT_COPY_DEST, LAYOUT_DIRECT_GENERIC_READ, LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_DISPLAYED, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_RESOLVE_DEST,
            LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, SYNC_ALL,
            SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DRAW, SYNC_NONE,
            SYNC_NON_PIXEL_SHADING, SYNC_PIXEL_SHADING, SYNC_RAYTRACING, SYNC_RENDER_TARGET,
            SYNC_SPLIT, SYNC_VERTEX_SHADING, access_covers, buffer_barrier_eligible,
            classify_buffer_barrier, expand_sync, side_with, sync_covers, written_layout,
        };
        assert_eq!(expand_sync(SYNC_ALL_SHADING) & SYNC_RAYTRACING, SYNC_RAYTRACING);
        assert_eq!(expand_sync(SYNC_DRAW) & SYNC_RENDER_TARGET, SYNC_RENDER_TARGET);
        assert_eq!(expand_sync(SYNC_NON_PIXEL_SHADING) & SYNC_PIXEL_SHADING, 0);
        assert!(sync_covers(SYNC_ALL, SYNC_COPY));
        assert!(!sync_covers(SYNC_ALL_SHADING, SYNC_ALL));
        assert!(sync_covers(SYNC_ALL_SHADING, SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING));
        assert!(!sync_covers(SYNC_SPLIT, SYNC_COPY));
        assert!(sync_covers(SYNC_SPLIT, SYNC_SPLIT));
        assert!(access_covers(ACCESS_COMMON, ACCESS_SHADER_RESOURCE));
        assert!(!access_covers(ACCESS_COMMON, ACCESS_NO_ACCESS));
        assert!(access_covers(ACCESS_NO_ACCESS, ACCESS_NO_ACCESS));
        assert!(buffer_barrier_eligible([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE]));
        assert!(buffer_barrier_eligible([SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON]));
        assert!(!buffer_barrier_eligible([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE]));
        assert!(!buffer_barrier_eligible([SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS]));
        let war = Global {
            sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        };
        assert_eq!(classify_buffer_barrier(war, false), BufferBarrierKind::Keep);
        assert_eq!(classify_buffer_barrier(war, true), BufferBarrierKind::NarrowWar);
        for l in [
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DEPTH_STENCIL_WRITE,
            LAYOUT_COPY_DEST,
            LAYOUT_RESOLVE_DEST,
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_COPY_DEST,
        ] {
            assert!(written_layout(l));
        }
        for l in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_DEPTH_STENCIL_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED] {
            assert!(!written_layout(l));
        }
        assert_eq!(
            side_with(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false, true),
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING)
        );
        assert_eq!(
            side_with(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_PIXEL_SHADING, false, false),
            (LAYOUT_GENERIC_READ, ACCESS_SHADER_RESOURCE | super::ACCESS_COPY_SOURCE, SYNC_PIXEL_SHADING | SYNC_COPY)
        );
        assert_eq!(
            side_with(LAYOUT_UNDEFINED, ACCESS_COMMON, SYNC_COPY, false, true),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_ALL)
        );
        assert_eq!(
            side_with(LAYOUT_UNDEFINED, ACCESS_SHADER_RESOURCE, SYNC_NONE, true, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_ALL)
        );
        assert_eq!(
            side_with(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true),
            (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COMPUTE_SHADING | SYNC_COPY)
        );
        assert_eq!(
            side_with(LAYOUT_DISPLAYED, ACCESS_COMMON, SYNC_COPY, false, true),
            (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL)
        );
        assert_eq!(
            side_with(LAYOUT_DIRECT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_NONE, false, true),
            (LAYOUT_DIRECT_GENERIC_READ, ACCESS_SHADER_RESOURCE, SYNC_ALL)
        );
        // Branchless `Texture::discards_contents` parity.
        let mk_tex = |l0, l1, flags| super::Texture {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
            layout: [l0, l1],
            resource: std::ptr::null_mut(),
            sub: super::WHOLE,
            flags,
        };
        assert!(!mk_tex(LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE, 0).discards_contents());
        assert!(mk_tex(LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE, super::BARRIER_FLAG_DISCARD).discards_contents());
        assert!(mk_tex(LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET, 0).discards_contents());
        assert!(mk_tex(LAYOUT_RENDER_TARGET, LAYOUT_UNDEFINED, 0).discards_contents());
        // `read_into` buffer record handling: SYNC_NONE drop counts, RAR elision, and unknown-bit FULL fallback.
        let records = [
            super::BufferRecord {
                sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
                access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
            super::BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, SYNC_NONE],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
            super::BufferRecord {
                sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
            super::BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, 0x0800_0000],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
        ];
        let group = super::Group {
            kind: super::GROUP_BUFFER,
            count: records.len() as u32,
            records: records.as_ptr().cast::<u8>(),
        };
        let mut r = super::Read::default();
        super::read_into(
            None,
            1,
            (&group as *const super::Group).cast::<u8>(),
            &mut r,
            super::BF_SCOPED_BUFFER | super::BF_SCOPED_MULTI,
        );
        assert_eq!(r.dropped, [1, 1]);
        assert_eq!(r.kept, vec![super::FULL]);
        // Packed `CopyLut` stays at 1 KiB (16 B/entry * 64).
        assert_eq!(std::mem::size_of::<super::CopyLut>(), 1024);
        // `around_layout_sync_access` narrows concrete single-purpose layouts (including
        // `*UNORDERED_ACCESS`) while keeping UNDEFINED, *COMMON, and *GENERIC_READ conservative.
        assert_eq!(super::around_layout_sync_access(LAYOUT_UNDEFINED), (super::UNDEFINED_SYNC, ACCESS_NO_ACCESS));
        assert_eq!(super::around_layout_sync_access(LAYOUT_RENDER_TARGET), (super::SYNC_RENDER_TARGET, super::ACCESS_RENDER_TARGET));
        assert_eq!(super::around_layout_sync_access(LAYOUT_SHADER_RESOURCE), (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE));
        assert_eq!(
            super::around_layout_sync_access(super::LAYOUT_COMPUTE_SHADER_RESOURCE),
            (SYNC_COMPUTE_SHADING | super::SYNC_RAYTRACING, ACCESS_SHADER_RESOURCE)
        );
        assert_eq!(super::around_layout_sync_access(super::LAYOUT_COPY_SOURCE), (SYNC_COPY, super::ACCESS_COPY_SOURCE));
        assert_eq!(super::around_layout_sync_access(LAYOUT_COMMON), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(super::around_layout_sync_access(LAYOUT_GENERIC_READ), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(super::around_layout_sync_access(LAYOUT_DIRECT_GENERIC_READ), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(
            super::around_layout_sync_access(LAYOUT_UNORDERED_ACCESS),
            (SYNC_ALL_SHADING | super::SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS)
        );
        assert_eq!(
            super::around_layout_sync_access(LAYOUT_DIRECT_UNORDERED_ACCESS),
            (SYNC_ALL_SHADING | super::SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS)
        );
        assert_eq!(
            super::around_layout_sync_access(super::LAYOUT_COMPUTE_UNORDERED_ACCESS),
            (SYNC_COMPUTE_SHADING | super::SYNC_RAYTRACING | super::SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS)
        );
        // `Global::known` bitwise fast path accepts valid masks and `ACCESS_NO_ACCESS`, rejects unknown bits.
        assert!(Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE] }.known());
        assert!(!Global { sync: [SYNC_ALL, 0x0800_0000], access: [ACCESS_COMMON, ACCESS_COMMON] }.known());
        assert!(!Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COMMON, 0x0800_0000] }.known());
    }

    #[test]
    fn exact_overlap_aliased_clear_batching_splits_only_true_overlaps() {
        use super::{BETWEEN_CLEARS, BETWEEN_COPIES, ClearSpan, POOLED_SPACE_MASK, WHOLE, clears_overlap, discard_zero};
        const HEAP_A: u64 = 0x10_0000 & POOLED_SPACE_MASK;
        const HEAP_B: u64 = 0x20_0000 & POOLED_SPACE_MASK;
        const MIB: u64 = 1 << 20;

        let pooled = |res: u64, heap: u64, start: u64, end: u64, sub: [u32; 6]| ClearSpan {
            res_raw: res,
            sub_span: discard_zero::committed_span(res, 4, 2, sub),
            backing_span: Some((heap, start, end)),
        };
        let committed = |res: u64, sub: [u32; 6]| {
            let s = discard_zero::committed_span(res, 4, 2, sub);
            ClearSpan { res_raw: res, sub_span: s, backing_span: s }
        };
        let mip0 = [0, 1, 0, 1, 0, 1];
        let mip1 = [1, 1, 0, 1, 0, 1];

        // 1. Disjoint textures in the SAME 128 MiB poolheap slab -> 1 single parallel run (0 barriers).
        let disjoint_same_slab = [
            pooled(0x1000, HEAP_A, 0, 16 * MIB, WHOLE),
            pooled(0x2000, HEAP_A, 16 * MIB, 32 * MIB, WHOLE),
            pooled(0x3000, HEAP_A, 32 * MIB, 40 * MIB, WHOLE),
        ];
        assert_eq!(
            discard_zero::runs_apart(disjoint_same_slab.len(), |j, k| clears_overlap(
                disjoint_same_slab[j],
                disjoint_same_slab[k]
            )),
            vec![0..3]
        );

        // 2. Physically overlapping textures in the same slab -> split into separate runs (1 barrier).
        let overlapping_same_slab = [
            pooled(0x1000, HEAP_A, 0, 16 * MIB, WHOLE),
            pooled(0x2000, HEAP_A, 16 * MIB, 32 * MIB, WHOLE),
            pooled(0x3000, HEAP_A, 8 * MIB, 20 * MIB, WHOLE), // overlaps both 0 and 1
            pooled(0x4000, HEAP_A, 32 * MIB, 48 * MIB, WHOLE), // disjoint from 2 -> shares run 1
        ];
        assert_eq!(
            discard_zero::runs_apart(overlapping_same_slab.len(), |j, k| clears_overlap(
                overlapping_same_slab[j],
                overlapping_same_slab[k]
            )),
            vec![0..2, 2..4]
        );

        // 3. Same offset on DIFFERENT slabs -> disjoint (1 run, 0 barriers).
        let diff_slabs = [
            pooled(0x1000, HEAP_A, 0, 16 * MIB, WHOLE),
            pooled(0x2000, HEAP_B, 0, 16 * MIB, WHOLE),
        ];
        assert_eq!(
            discard_zero::runs_apart(diff_slabs.len(), |j, k| clears_overlap(diff_slabs[j], diff_slabs[k])),
            vec![0..2]
        );

        // 4. Same pooled resource on disjoint mips -> 1 run; overlapping mips -> 2 runs.
        let same_res_disjoint = [
            pooled(0x1000, HEAP_A, 0, 16 * MIB, mip0),
            pooled(0x1000, HEAP_A, 0, 16 * MIB, mip1),
        ];
        assert_eq!(
            discard_zero::runs_apart(2, |j, k| clears_overlap(same_res_disjoint[j], same_res_disjoint[k])),
            vec![0..2]
        );
        let same_res_overlap = [
            pooled(0x1000, HEAP_A, 0, 16 * MIB, mip0),
            pooled(0x1000, HEAP_A, 0, 16 * MIB, WHOLE),
        ];
        assert_eq!(
            discard_zero::runs_apart(2, |j, k| clears_overlap(same_res_overlap[j], same_res_overlap[k])),
            vec![0..1, 1..2]
        );

        // 5. Committed resource vs pooled resource with identical raw address bits -> never collide (bit 63 namespace).
        let mixed = [
            pooled(0x1000, HEAP_A, 0, 16 * MIB, WHOLE),
            committed(HEAP_A, WHOLE),
        ];
        assert_eq!(discard_zero::runs_apart(2, |j, k| clears_overlap(mixed[j], mixed[k])), vec![0..2]);

        // 6. Unknown backing span (`None`) fails closed and forces serialization.
        let unknown = [
            pooled(0x1000, HEAP_A, 0, 16 * MIB, WHOLE),
            ClearSpan { res_raw: 0x2000, sub_span: None, backing_span: None },
        ];
        assert_eq!(
            discard_zero::runs_apart(2, |j, k| clears_overlap(unknown[j], unknown[k])),
            vec![0..1, 1..2]
        );

        // 7. Inter-run barriers stay scoped (RT-to-RT for clears; COPY-to-COPY for copy zeroes, compute-safe).
        assert_eq!(BETWEEN_CLEARS.sync, [super::SYNC_RENDER_TARGET, super::SYNC_RENDER_TARGET]);
        assert_eq!(BETWEEN_CLEARS.access, [super::ACCESS_RENDER_TARGET, super::ACCESS_RENDER_TARGET]);
        assert_eq!(BETWEEN_COPIES.sync, [SYNC_COPY, SYNC_COPY]);
        assert_eq!(BETWEEN_COPIES.access, [super::ACCESS_COPY_DEST, super::ACCESS_COPY_DEST]);
    }

    #[test]
    fn read_widen_normalizes_sync_all_without_combining_narrower_bits() {
        use super::{
            ACCESS_INDIRECT_ARGUMENT, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Buffer, Global, Read,
            SYNC_ALL, SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT,
        };

        let mut read = Read::default();
        read.kept.push(Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        });
        read.kept.push(Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        });
        read.kept.push(Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        });
        read.buffers.push(Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            resource: 0x1000usize as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        });
        read.buffers.push(Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            resource: 0x2000usize as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        });

        read.widen();

        // `SYNC_ALL` MUST normalize to pure `SYNC_ALL` (never OR'd with `SYNC_COMPUTE_SHADING`).
        assert_eq!(read.kept[0].sync[1], SYNC_ALL);
        assert_eq!(read.kept[0].access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
        assert_eq!(read.kept[1].sync[1], SYNC_ALL);
        assert_eq!(read.kept[1].access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
        // Non-`SYNC_ALL` `SYNC_EXECUTE_INDIRECT` still gains `SYNC_COMPUTE_SHADING`.
        assert_eq!(read.kept[2].sync[1], SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING);
        assert_eq!(read.kept[2].access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
        // Same invariants for resource-scoped buffer barriers.
        assert_eq!(read.buffers[0].sync[1], SYNC_ALL);
        assert_eq!(read.buffers[0].access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
        assert_eq!(read.buffers[1].sync[1], SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING);
        assert_eq!(read.buffers[1].access[1], ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE);
    }

    #[test]
    fn w12c10b_pure_read_accesses_and_global_buffer_reads_strictness() {
        use super::{
            ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE,
            ACCESS_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_INDEX_BUFFER,
            ACCESS_INDIRECT_ARGUMENT, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, ACCESS_RESOLVE_SOURCE,
            ACCESS_RTAS_READ, ACCESS_RTAS_WRITE, ACCESS_SHADER_RESOURCE, ACCESS_SHADING_RATE_SOURCE,
            ACCESS_STREAM_OUTPUT, ACCESS_UNORDERED_ACCESS, ACCESS_VERTEX_BUFFER, BUFFER_WRITE_ACCESS,
            BufferBarrierKind, Global, PURE_READ_ACCESSES, SYNC_ALL, SYNC_ALL_SHADING,
            SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_EXECUTE_INDIRECT, SYNC_NONE, SYNC_SPLIT,
            classify_buffer_barrier, is_buffer_readonly_access,
        };

        assert_eq!(PURE_READ_ACCESSES & BUFFER_WRITE_ACCESS, 0);
        assert!(!is_buffer_readonly_access(ACCESS_COMMON));
        assert!(!is_buffer_readonly_access(ACCESS_NO_ACCESS));
        assert!(!is_buffer_readonly_access(ACCESS_DEPTH_STENCIL_READ));
        assert!(!is_buffer_readonly_access(ACCESS_SHADING_RATE_SOURCE));
        assert!(!is_buffer_readonly_access(ACCESS_RTAS_READ));
        assert!(!is_buffer_readonly_access(ACCESS_UNORDERED_ACCESS));
        assert!(!is_buffer_readonly_access(ACCESS_STREAM_OUTPUT));
        assert!(is_buffer_readonly_access(PURE_READ_ACCESSES));
        assert!(is_buffer_readonly_access(ACCESS_VERTEX_BUFFER | ACCESS_INDEX_BUFFER));

        // Valid pure buffer-read pairs without indirect ordering.
        let ok = [
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
            },
            Global {
                sync: [SYNC_COPY, SYNC_ALL_SHADING],
                access: [ACCESS_COPY_SOURCE, ACCESS_VERTEX_BUFFER | ACCESS_INDEX_BUFFER],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_COPY],
                access: [ACCESS_RESOLVE_SOURCE, ACCESS_COPY_SOURCE],
            },
        ];
        for g in ok {
            assert!(g.buffer_reads(), "expected buffer_reads for {g:?}");
            assert_eq!(classify_buffer_barrier(g, false), BufferBarrierKind::ElideRar);
        }

        // Rejected cases: indirect ordering, writes, texture/RTAS read bits, COMMON, NO_ACCESS,
        // SYNC_NONE, SYNC_SPLIT (begin & end), and unknown bits.
        let reject = [
            // Indirect argument read ordered by SYNC_EXECUTE_INDIRECT or SYNC_ALL must NOT elide!
            Global {
                sync: [SYNC_COPY, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT],
            },
            Global {
                sync: [SYNC_ALL, SYNC_ALL],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_INDIRECT_ARGUMENT],
            },
            // Writes on either side.
            Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_COPY, SYNC_ALL_SHADING],
                access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_RTAS_WRITE, ACCESS_SHADER_RESOURCE],
            },
            // Texture-only & RTAS read bits.
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_DEPTH_STENCIL_READ, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_SHADING_RATE_SOURCE, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_RTAS_READ, ACCESS_SHADER_RESOURCE],
            },
            // COMMON / NO_ACCESS.
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS],
            },
            // SYNC_NONE and SYNC_SPLIT halves.
            Global {
                sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
            },
            Global {
                sync: [SYNC_ALL_SHADING, SYNC_SPLIT],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
            },
            Global {
                sync: [SYNC_SPLIT, SYNC_ALL_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
            },
            // Unknown sync bit.
            Global {
                sync: [1u32 << 29, SYNC_ALL_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
            },
        ];
        for g in reject {
            assert!(!g.buffer_reads(), "expected !buffer_reads for {g:?}");
            assert_ne!(classify_buffer_barrier(g, false), BufferBarrierKind::ElideRar);
        }
    }

    #[test]
    fn w12c10b_take_buffer_covered_and_read_into_with_full() {
        use super::{
            ACCESS_CONSTANT_BUFFER, ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT,
            ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, BufferRecord, FULL, GROUP_BUFFER,
            GROUP_TEXTURE, Global, Group, Read, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY,
            SYNC_EXECUTE_INDIRECT, SYNC_SPLIT, TextureRecord, WHOLE, read_into_with_full,
        };

        let mut r = Read::default();
        let pure_read = Global {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
        };
        let indirect_read = Global {
            sync: [SYNC_COPY, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT],
        };
        let write_read = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let split_begin = Global {
            sync: [SYNC_ALL_SHADING, SYNC_SPLIT],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
        };
        let split_end = Global {
            sync: [SYNC_SPLIT, SYNC_ALL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
        };

        // Uncovered: pure_read goes through `take` -> kept.
        r.take_buffer(pure_read, false);
        assert_eq!(r.kept, vec![pure_read]);
        assert_eq!(r.covered_reads, 0);

        // Covered: pure_read elided; indirect, write, split begin & end all kept (splits -> FULL).
        r.kept.clear();
        r.take_buffer(pure_read, true);
        assert!(r.kept.is_empty());
        assert_eq!(r.covered_reads, 1);

        r.take_buffer(indirect_read, true);
        r.take_buffer(write_read, true);
        r.take_buffer(split_begin, true);
        r.take_buffer(split_end, true);
        assert_eq!(r.kept, vec![indirect_read, write_read, FULL, FULL]);
        assert!(r.orders_indirect);
        #[cfg(feature = "diagnostics")]
        assert_eq!(r.split_begins, 1);

        // Buffer-only `read_into_with_full(..., after_full = true)` elides pure reads via
        // `covered_reads` while preserving indirect-ordering reads.
        let recs = [
            BufferRecord {
                sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
            BufferRecord {
                sync: [SYNC_COPY, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_COPY_SOURCE, ACCESS_INDIRECT_ARGUMENT],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
        ];
        let buf_only_groups = [Group {
            kind: GROUP_BUFFER,
            count: recs.len() as u32,
            records: recs.as_ptr().cast(),
        }];
        read_into_with_full(None, 1, buf_only_groups.as_ptr().cast(), &mut r, 0, true);
        assert_eq!(r.covered_reads, 1);
        assert_eq!(r.kept, vec![indirect_read]);
        assert!(r.orders_indirect);

        // Mixed `GROUP_BUFFER + GROUP_TEXTURE` disables full-barrier adjacency (`covered == false`)
        // because texture groups can inject `twin_out` ahead of the barrier.
        let tex_recs = [TextureRecord {
            sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            layout: [0, 0],
            resource: 0,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        }];
        let mixed_groups = [
            Group {
                kind: GROUP_BUFFER,
                count: recs.len() as u32,
                records: recs.as_ptr().cast(),
            },
            Group {
                kind: GROUP_TEXTURE,
                count: tex_recs.len() as u32,
                records: tex_recs.as_ptr().cast(),
            },
        ];
        read_into_with_full(None, 2, mixed_groups.as_ptr().cast(), &mut r, 0, true);
        assert_eq!(r.covered_reads, 0, "mixed texture+buffer call must disable post-FULL covered elision");
        assert_eq!(r.kept, vec![indirect_read]);
    }

    #[test]
    fn cpu144_single_buffer_fast_path_matches_legacy_group_path() {
        use super::{
            ACCESS_CONSTANT_BUFFER, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE,
            ACCESS_UNORDERED_ACCESS, BF_SCOPED_BUFFER, BF_SCOPED_MULTI, BufferCopyResolver,
            BufferRecord, GROUP_BUFFER, Global, Group, Read, SYNC_ALL_SHADING,
            SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT, SYNC_NONE, SYNC_SPLIT,
            read_buffer_group_fast_with, read_into_with_full, read_single_buffer_fast_with,
        };
        use crate::shadow::ExistingCopies;

        struct MockResolver {
            bytes: Option<(*mut u8, u64)>,
            mode: u8, // 0=Scoped, 1=NoneBacked, 2=Fallback
            raws: &'static [usize],
        }
        impl BufferCopyResolver for MockResolver {
            fn buffer_bytes(&mut self, _res: usize) -> Option<(*mut u8, u64)> {
                self.bytes
            }
            fn existing_copies(
                &mut self,
                _ptr: u64,
                _len: u64,
                _scratch: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
                mut on_raw: impl FnMut(usize),
            ) -> ExistingCopies {
                for &raw in self.raws {
                    on_raw(raw);
                }
                match self.mode {
                    0 => ExistingCopies::Scoped(self.raws.len()),
                    1 => ExistingCopies::NoneBacked,
                    _ => ExistingCopies::Fallback,
                }
            }
        }

        let cases = [
            // SYNC_NONE acquire with NO_ACCESS -> dropped[0] + buf_acquires
            BufferRecord {
                sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
                access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS],
                resource: 0x1000,
                offset: 0,
                size: u64::MAX,
            },
            // SYNC_NONE release -> dropped[1]
            BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, SYNC_NONE],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS],
                resource: 0x1000,
                offset: 0,
                size: u64::MAX,
            },
            // SYNC_SPLIT begin -> dropped[0] + split_begins (diag)
            BufferRecord {
                sync: [SYNC_NONE, SYNC_SPLIT],
                access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
                resource: 0x1000,
                offset: 0,
                size: u64::MAX,
            },
            // Pure RAR -> elided (covered_reads == 1 when covered)
            BufferRecord {
                sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
                access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
                resource: 0x2000,
                offset: 0,
                size: u64::MAX,
            },
            // Scoped UAV -> SRV buffer barrier
            BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                resource: 0x3000,
                offset: 0,
                size: u64::MAX,
            },
            // Indirect-ordering read -> orders_indirect + scoped push
            BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                resource: 0x4000,
                offset: 0,
                size: u64::MAX,
            },
            // res == 0 write -> kept global
            BufferRecord {
                sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
                resource: 0,
                offset: 0,
                size: u64::MAX,
            },
        ];

        for covered in [false, true] {
            for mode in 0..3u8 {
                for rec in &cases {
                    let mut fast_r = Read::default();
                    let mut grp_r = Read::default();
                    let bytes = (mode != 2).then_some((0x8000usize as *mut u8, 64));
                    let raws: &'static [usize] = if mode == 0 { &[0x9000usize] } else { &[] };
                    let mut m1 = MockResolver { bytes, mode, raws };
                    let mut m2 = MockResolver { bytes, mode, raws };
                    read_single_buffer_fast_with(rec, &mut fast_r, covered, &mut m1);
                    let skips =
                        read_buffer_group_fast_with(std::slice::from_ref(rec), &mut grp_r, covered, &mut m2);
                    assert_eq!(skips, 0);
                    assert_eq!(fast_r.dropped, grp_r.dropped);
                    assert_eq!(fast_r.covered_reads, grp_r.covered_reads);
                    assert_eq!(fast_r.orders_indirect, grp_r.orders_indirect);
                    assert_eq!(fast_r.kept, grp_r.kept);
                    assert_eq!(fast_r.buf_acquires, grp_r.buf_acquires);
                    assert_eq!(fast_r.buf_title_keys, grp_r.buf_title_keys);
                    assert_eq!(fast_r.buffers.len(), grp_r.buffers.len());
                    for (a, b) in fast_r.buffers.iter().zip(&grp_r.buffers) {
                        assert_eq!(a.sync, b.sync);
                        assert_eq!(a.access, b.access);
                        assert_eq!(a.resource, b.resource);
                        assert_eq!(a.offset, b.offset);
                        assert_eq!(a.size, b.size);
                    }
                    #[cfg(feature = "diagnostics")]
                    assert_eq!(fast_r.split_begins, grp_r.split_begins);
                }
            }
        }

        // `read_into_with_full` count == 0 and single-group buffer covered == true.
        let mut r = Read::default();
        read_into_with_full(
            None,
            0,
            std::ptr::null::<Group>().cast(),
            &mut r,
            BF_SCOPED_BUFFER | BF_SCOPED_MULTI,
            true,
        );
        // Null pointer still records unknown group (preserves existing contract).
        assert_eq!(r.kept, vec![super::FULL]);

        let mut empty_non_null = [Group {
            kind: GROUP_BUFFER,
            count: 0,
            records: std::ptr::null(),
        }];
        read_into_with_full(
            None,
            0,
            empty_non_null.as_ptr().cast(),
            &mut r,
            BF_SCOPED_BUFFER | BF_SCOPED_MULTI,
            true,
        );
        assert!(r.kept.is_empty());
        assert_eq!(r.covered_reads, 0);

        let single_rar = [BufferRecord {
            sync: [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER],
            resource: 0,
            offset: 0,
            size: u64::MAX,
        }];
        empty_non_null[0] = Group {
            kind: GROUP_BUFFER,
            count: 1,
            records: single_rar.as_ptr().cast(),
        };
        read_into_with_full(None, 1, empty_non_null.as_ptr().cast(), &mut r, 0, true);
        assert_eq!(r.covered_reads, 1);
        assert!(r.kept.is_empty());
        let _ = Global {
            sync: single_rar[0].sync,
            access: single_rar[0].access,
        };
    }

    #[test]
    fn w12c10b_after_full_state_invariants_and_twin_invalidation() {
        use super::{
            ACCESS_COMMON, BF_WAR_NO_ACCESS, FULL, Global, SYNC_ALL, SYNC_COMPUTE_SHADING,
            after_full_state, barrier_flags,
        };

        // Safety invariant: `LARP_WAR_NO_ACCESS` remains default OFF unless explicitly enabled.
        if std::env::var_os("LARP_WAR_NO_ACCESS").is_none() {
            assert_eq!(barrier_flags() & BF_WAR_NO_ACCESS, 0);
        }

        // Empty batch preserves prior `after_full` ONLY with no twin copies or post zeros.
        assert!(after_full_state(true, &[], false, false, []));
        assert!(!after_full_state(false, &[], false, false, []));
        assert!(!after_full_state(true, &[], false, true, []));
        assert!(!after_full_state(true, &[], false, false, [false])); // twin_out ran
        assert!(!after_full_state(true, &[], false, false, [true]));  // twin_in ran

        // Non-empty `[FULL]` sets `true` iff no buffers/textures, no post zeros, no trailing twin_in.
        assert!(after_full_state(false, &[FULL], false, false, []));
        // Preceding `twin_out` (`false`) executes before `[FULL]`, so list still ends after FULL.
        assert!(after_full_state(false, &[FULL], false, false, [false]));
        // Trailing `twin_in` (`true`) or aliased zeros invalidate `after_full`!
        assert!(!after_full_state(true, &[FULL], false, false, [true]));
        assert!(!after_full_state(true, &[FULL], false, false, [false, true]));
        assert!(!after_full_state(true, &[FULL], false, true, []));
        assert!(!after_full_state(true, &[FULL], true, false, []));

        // Non-FULL global (e.g. narrowed by Loom compute chain) clears `after_full`.
        let narrowed = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        assert!(!after_full_state(true, &[narrowed], false, false, []));
        assert!(!after_full_state(true, &[FULL, narrowed], false, false, []));
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn w12c10b_stats_elisions_batches_64_calls() {
        use super::stats;

        stats::flush_elisions();
        let r0 = stats::load_counter(stats::READS_ELIDED);
        let s0 = stats::load_counter(stats::SPLIT_BEGINS_KEPT);
        let e0 = stats::load_counter(stats::EMPTY_CALLS);

        for _ in 0..63 {
            stats::elisions(2, 1, true);
        }
        // Still buffered in thread-local batch before the 64th call.
        assert_eq!(stats::load_counter(stats::READS_ELIDED), r0);
        assert_eq!(stats::load_counter(stats::SPLIT_BEGINS_KEPT), s0);
        assert_eq!(stats::load_counter(stats::EMPTY_CALLS), e0);

        // 64th call flushes the full batch to atomic counters.
        stats::elisions(2, 1, true);
        assert_eq!(stats::load_counter(stats::READS_ELIDED), r0 + 128);
        assert_eq!(stats::load_counter(stats::SPLIT_BEGINS_KEPT), s0 + 64);
        assert_eq!(stats::load_counter(stats::EMPTY_CALLS), e0 + 64);
    }

    #[test]
    fn v6_a6_pair_legal_validates_sync_access_and_layout_and_side_with_fixes_illegal_pairs() {
        use super::{
            ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE,
            ACCESS_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_WRITE, ACCESS_INDEX_BUFFER,
            ACCESS_INDIRECT_ARGUMENT, ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET, ACCESS_RESOLVE_DEST,
            ACCESS_RESOLVE_SOURCE, ACCESS_RTAS_READ, ACCESS_RTAS_WRITE, ACCESS_SHADER_RESOURCE,
            ACCESS_SHADING_RATE_SOURCE, ACCESS_STREAM_OUTPUT, ACCESS_UNORDERED_ACCESS,
            ACCESS_VERTEX_BUFFER, LAYOUT_COMMON, LAYOUT_COMPUTE_COMMON, LAYOUT_COPY_DEST,
            LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_COMMON, LAYOUT_DIRECT_GENERIC_READ,
            LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET, LAYOUT_RESOLVE_DEST, LAYOUT_SHADER_RESOURCE,
            LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_ALL_SHADING, SYNC_BUILD_RTAS,
            SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_DRAW,
            SYNC_EXECUTE_INDIRECT, SYNC_INDEX_INPUT, SYNC_NONE, SYNC_PIXEL_SHADING,
            SYNC_RENDER_TARGET, SYNC_RESOLVE, SYNC_SPLIT, SYNC_VERTEX_SHADING, Texture, WHOLE,
            pair_legal, repair_pairs, side_with,
        };

        // NO_ACCESS requires LAYOUT_UNDEFINED when waiting, or SYNC_NONE.
        assert!(pair_legal(SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_COMMON));
        assert!(pair_legal(SYNC_NONE, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED));
        assert!(pair_legal(SYNC_ALL, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED));
        assert!(!pair_legal(SYNC_ALL | SYNC_COPY, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED));
        assert!(!pair_legal(SYNC_SPLIT | SYNC_COPY, ACCESS_NO_ACCESS, LAYOUT_UNDEFINED));
        assert!(!pair_legal(SYNC_PIXEL_SHADING, ACCESS_NO_ACCESS, LAYOUT_COMMON));
        // SYNC_NONE rejects every access other than ACCESS_NO_ACCESS (D3D12 id=1417).
        assert!(!pair_legal(SYNC_NONE, ACCESS_COMMON, LAYOUT_COMMON));
        assert!(!pair_legal(SYNC_NONE, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE));
        // LAYOUT_UNDEFINED rejects non-NO_ACCESS accesses when sync != SYNC_NONE.
        assert!(!pair_legal(SYNC_ALL, ACCESS_COMMON, LAYOUT_UNDEFINED));
        assert!(!pair_legal(SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_UNDEFINED));
        // SYNC_SPLIT and SYNC_ALL must each stand alone.
        assert!(pair_legal(SYNC_SPLIT, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET));
        assert!(!pair_legal(SYNC_SPLIT | SYNC_COPY, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET));
        assert!(!pair_legal(SYNC_SPLIT, ACCESS_NO_ACCESS, LAYOUT_COMMON));
        assert!(!pair_legal(SYNC_SPLIT, ACCESS_RENDER_TARGET, LAYOUT_UNDEFINED));
        assert!(pair_legal(SYNC_ALL, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET));
        assert!(!pair_legal(SYNC_ALL | SYNC_COPY, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET));
        // Exact D3D12 id=1331 repro: SYNC_COPY + DEPTH_STENCIL_READ | SHADER_RESOURCE.
        assert!(!pair_legal(
            SYNC_COPY,
            ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE,
            LAYOUT_DIRECT_GENERIC_READ
        ));
        assert!(!pair_legal(
            SYNC_COPY,
            ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE,
            LAYOUT_GENERIC_READ
        ));
        assert!(pair_legal(
            SYNC_DEPTH_STENCIL | SYNC_PIXEL_SHADING,
            ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE,
            LAYOUT_DIRECT_GENERIC_READ
        ));
        // Access/sync compatibility checks (full D3D12 table).
        assert!(!pair_legal(SYNC_ALL_SHADING | SYNC_COPY, ACCESS_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE));
        assert!(pair_legal(SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_WRITE));
        assert!(pair_legal(SYNC_DRAW, ACCESS_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_WRITE));
        assert!(!pair_legal(SYNC_PIXEL_SHADING, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET));
        assert!(pair_legal(SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET));
        assert!(pair_legal(SYNC_DRAW, ACCESS_RENDER_TARGET, LAYOUT_RENDER_TARGET));
        assert!(!pair_legal(SYNC_COMPUTE_SHADING, ACCESS_COPY_DEST, LAYOUT_COPY_DEST));
        assert!(pair_legal(SYNC_COPY, ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, LAYOUT_COPY_DEST));
        assert!(!pair_legal(SYNC_RENDER_TARGET, ACCESS_RESOLVE_DEST, LAYOUT_RESOLVE_DEST));
        assert!(pair_legal(SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE | ACCESS_RESOLVE_DEST, LAYOUT_RESOLVE_DEST));
        assert!(!pair_legal(SYNC_COMPUTE_SHADING, ACCESS_INDIRECT_ARGUMENT, LAYOUT_GENERIC_READ));
        assert!(pair_legal(SYNC_EXECUTE_INDIRECT, ACCESS_INDIRECT_ARGUMENT, LAYOUT_GENERIC_READ));
        assert!(!pair_legal(SYNC_COPY, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE));
        assert!(pair_legal(SYNC_DRAW, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE));
        // Reverse sync->access check (D3D12 id=1331): stray SYNC_COPY without COPY_* access is illegal!
        assert!(!pair_legal(SYNC_ALL_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE));
        assert!(!pair_legal(
            SYNC_DEPTH_STENCIL | SYNC_PIXEL_SHADING | SYNC_COPY,
            ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE,
            LAYOUT_DIRECT_GENERIC_READ
        ));
        assert!(pair_legal(
            SYNC_ALL_SHADING | SYNC_COPY,
            ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
            LAYOUT_GENERIC_READ
        ));
        assert!(!pair_legal(SYNC_COPY, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS));
        assert!(pair_legal(SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS));
        assert!(!pair_legal(SYNC_COPY, ACCESS_CONSTANT_BUFFER, LAYOUT_COMMON));
        assert!(pair_legal(SYNC_COMPUTE_SHADING, ACCESS_CONSTANT_BUFFER, LAYOUT_COMMON));
        assert!(!pair_legal(SYNC_PIXEL_SHADING, ACCESS_VERTEX_BUFFER, LAYOUT_COMMON));
        assert!(pair_legal(SYNC_VERTEX_SHADING, ACCESS_VERTEX_BUFFER, LAYOUT_COMMON));
        assert!(!pair_legal(SYNC_VERTEX_SHADING, ACCESS_INDEX_BUFFER, LAYOUT_COMMON));
        assert!(pair_legal(SYNC_INDEX_INPUT, ACCESS_INDEX_BUFFER, LAYOUT_COMMON));
        assert!(!pair_legal(SYNC_PIXEL_SHADING, ACCESS_STREAM_OUTPUT, LAYOUT_COMMON));
        assert!(pair_legal(SYNC_DRAW, ACCESS_STREAM_OUTPUT, LAYOUT_COMMON));
        assert!(!pair_legal(SYNC_COMPUTE_SHADING, ACCESS_SHADING_RATE_SOURCE, LAYOUT_GENERIC_READ));
        assert!(pair_legal(SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE, LAYOUT_GENERIC_READ));
        assert!(!pair_legal(SYNC_COPY, ACCESS_RTAS_READ, LAYOUT_COMMON));
        assert!(pair_legal(SYNC_BUILD_RTAS, ACCESS_RTAS_READ | ACCESS_RTAS_WRITE, LAYOUT_COMMON));
        assert!(!pair_legal(SYNC_COMPUTE_SHADING, ACCESS_RTAS_WRITE, LAYOUT_COMMON));

        // Re-enabled `side_with` normalization assertions (previously disabled by d1f9a6b).
        assert_eq!(
            side_with(LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_PIXEL_SHADING, false, true),
            (LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_NONE)
        );
        assert_eq!(
            side_with(LAYOUT_UNORDERED_ACCESS, ACCESS_NO_ACCESS, SYNC_COMPUTE_SHADING, true, true),
            (LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_NONE)
        );
        assert_eq!(
            side_with(LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_ALL_SHADING | SYNC_COPY, false, true),
            (LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_ALL)
        );
        assert_eq!(
            side_with(LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_ALL | SYNC_COPY, false, true),
            (LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_ALL)
        );
        assert_eq!(
            side_with(LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING, true, true),
            (LAYOUT_COMMON, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING)
        );
        assert_eq!(
            side_with(LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true),
            (LAYOUT_COMMON, ACCESS_COMMON, SYNC_COMPUTE_SHADING)
        );
        assert_eq!(
            side_with(LAYOUT_DIRECT_COMMON, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING, true, true),
            (LAYOUT_DIRECT_COMMON, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING)
        );
        assert_eq!(
            side_with(LAYOUT_COMPUTE_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true),
            (LAYOUT_COMPUTE_COMMON, ACCESS_COMMON, SYNC_COMPUTE_SHADING)
        );
        assert_eq!(
            side_with(LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, false, true),
            (LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING)
        );
        // Exact id=1331 normalization in `side_with` (both exact_srv=true and false).
        assert_eq!(
            side_with(
                LAYOUT_DIRECT_GENERIC_READ,
                ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE,
                SYNC_COPY,
                false,
                true
            ),
            (LAYOUT_DIRECT_GENERIC_READ, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE, SYNC_ALL)
        );
        assert_eq!(
            side_with(
                LAYOUT_DIRECT_GENERIC_READ,
                ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE,
                SYNC_COPY,
                false,
                false
            ),
            (
                LAYOUT_DIRECT_GENERIC_READ,
                ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                SYNC_ALL
            )
        );
        assert_eq!(
            side_with(LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_SPLIT | SYNC_COPY, false, true),
            (LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET, SYNC_ALL)
        );
        assert_eq!(
            side_with(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_NONE, false, true),
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_ALL)
        );

        // `repair_pairs` safety net leaves valid barriers untouched and repairs illegal pairs.
        let mut legal = [Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_DEPTH_STENCIL | SYNC_PIXEL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_DIRECT_GENERIC_READ],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        }];
        assert_eq!(repair_pairs(&mut legal), 0);

        let mut broken = [
            Texture {
                sync: [SYNC_PIXEL_SHADING, SYNC_COPY],
                access: [ACCESS_NO_ACCESS, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_COMMON, LAYOUT_DIRECT_GENERIC_READ],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_COPY, SYNC_NONE],
                access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
                layout: [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
            Texture {
                sync: [SYNC_ALL | SYNC_COPY, SYNC_SPLIT | SYNC_COPY],
                access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
                layout: [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
                resource: std::ptr::null_mut(),
                sub: WHOLE,
                flags: 0,
            },
        ];
        assert_eq!(repair_pairs(&mut broken), 6);
        assert_eq!(broken[0].sync, [SYNC_NONE, SYNC_ALL]);
        assert_eq!(broken[1].sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(broken[1].access[0], ACCESS_NO_ACCESS);
        assert_eq!(broken[2].sync, [SYNC_ALL, SYNC_ALL]);
        for t in &broken {
            for i in 0..2 {
                assert!(
                    pair_legal(t.sync[i], t.access[i], t.layout[i]),
                    "repaired pair still illegal side {i}: sync={:#x} access={:#x} layout={}",
                    t.sync[i],
                    t.access[i],
                    t.layout[i]
                );
            }
        }
    }

    #[test]
    fn v6_a6_twin_depth_sub_scopes_plane_zero_and_can_fuse_checks_exclusivity() {
        use super::{
            LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_READ, LAYOUT_SHADER_RESOURCE,
            LAYOUT_UNORDERED_ACCESS, Texture, WHOLE, can_fuse_plane_pass, twin_depth_sub,
        };

        assert_eq!(twin_depth_sub(WHOLE), WHOLE);
        assert_eq!(twin_depth_sub([3, 0, 0, 0, 0, 0]), [3, 0, 0, 0, 0, 0]);
        assert_eq!(twin_depth_sub([0, 1, 0, 1, 0, 2]), [0, 1, 0, 1, 0, 1]);

        let mk = |res: usize, sub: [u32; 6], layout: [u32; 2]| Texture {
            sync: [0, 0],
            access: [0, 0],
            layout,
            resource: res as *mut core::ffi::c_void,
            sub,
            flags: 0,
        };
        let depth_sub = [2, 1, 0, 1, 0, 1];
        let target = mk(0x1000, depth_sub, [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_READ]);
        assert!(can_fuse_plane_pass(&[target], 0, depth_sub));
        assert!(!can_fuse_plane_pass(&[target], 0, WHOLE));
        assert!(!can_fuse_plane_pass(&[target], 0, [2, 1, 0, 1, 0, 2]));
        let non_common = mk(0x1000, depth_sub, [LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_READ]);
        assert!(!can_fuse_plane_pass(&[non_common], 0, depth_sub));
        let same_res_other = mk(0x1000, [1, 1, 0, 1, 0, 1], [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]);
        assert!(!can_fuse_plane_pass(&[target, same_res_other], 0, depth_sub));
        let unrelated = mk(0x2000, [0, 1, 0, 1, 0, 1], [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]);
        assert!(can_fuse_plane_pass(&[target, unrelated], 0, depth_sub));
    }

    #[test]
    fn v6_a6_depth_written_drops_uav_on_common_and_avoids_whole_ds_discard() {
        use super::{
            ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_WRITE,
            ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, LAYOUT_COMMON,
            LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNDEFINED, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COPY,
            SYNC_DEPTH_STENCIL, WHOLE, depth_written_discard_enter, depth_written_textures,
            pair_legal,
        };

        assert!(!depth_written_discard_enter(2, WHOLE));
        assert!(depth_written_discard_enter(2, [0, 1, 0, 1, 0, 1]));
        assert!(depth_written_discard_enter(1, WHOLE));

        let common_acc = ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST;
        let common_sync = SYNC_ALL_SHADING | SYNC_COPY;
        let discard_sync = SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY;
        let [write, back] = depth_written_textures(std::ptr::null_mut(), WHOLE, false);
        assert_eq!(write.layout, [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE]);
        assert_eq!(back.layout, [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COMMON]);
        assert_eq!(write.sync, [common_sync, SYNC_DEPTH_STENCIL]);
        assert_eq!(back.sync, [SYNC_DEPTH_STENCIL, common_sync]);
        assert_eq!(write.access, [common_acc, ACCESS_DEPTH_STENCIL_WRITE]);
        assert_eq!(back.access, [ACCESS_DEPTH_STENCIL_WRITE, common_acc]);
        for b in [write, back] {
            assert!(!b.sync.contains(&SYNC_ALL));
            assert!(!b.access.contains(&ACCESS_COMMON));
            for i in 0..2 {
                if b.layout[i] == LAYOUT_COMMON {
                    assert_eq!(
                        b.access[i] & ACCESS_UNORDERED_ACCESS,
                        0,
                        "D3D12 forbids ACCESS_UNORDERED_ACCESS on depth LAYOUT_COMMON"
                    );
                }
                assert!(pair_legal(b.sync[i], b.access[i], b.layout[i]));
            }
        }

        let [discard, back_d] = depth_written_textures(std::ptr::null_mut(), [0, 1, 0, 1, 0, 1], true);
        assert_eq!(discard.layout, [LAYOUT_UNDEFINED, LAYOUT_DEPTH_STENCIL_WRITE]);
        assert_eq!(discard.access, [ACCESS_NO_ACCESS, ACCESS_DEPTH_STENCIL_WRITE]);
        assert_eq!(discard.sync, [discard_sync, SYNC_DEPTH_STENCIL]);
        for b in [discard, back_d] {
            for i in 0..2 {
                assert!(pair_legal(b.sync[i], b.access[i], b.layout[i]));
            }
        }
    }

    #[test]
    fn wp005_compute_write_layouts_split_from_discard_zeroing() {
        use super::{
            LAYOUT_COMPUTE_COPY_DEST, LAYOUT_COMPUTE_UNORDERED_ACCESS, LAYOUT_COPY_DEST,
            LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, Taken, discard_written_layout, says_written,
            taken, written_layout,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED,
        };
        assert!(written_layout(LAYOUT_COMPUTE_UNORDERED_ACCESS));
        assert!(written_layout(LAYOUT_COMPUTE_COPY_DEST));
        assert!(!discard_written_layout(LAYOUT_COMPUTE_UNORDERED_ACCESS));
        assert!(!discard_written_layout(LAYOUT_COMPUTE_COPY_DEST));
        assert!(says_written(false, LAYOUT_COMPUTE_UNORDERED_ACCESS));
        assert!(says_written(false, LAYOUT_COMPUTE_COPY_DEST));
        assert!(says_written(true, LAYOUT_SHADER_RESOURCE));
        assert!(!says_written(false, LAYOUT_SHADER_RESOURCE));

        // Partial compute UAV first use still zeroes instead of classifying as Written.
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_COMPUTE_UNORDERED_ACCESS], 1, TARGET | UNORDERED, 26, 1),
            Some(Taken::Cleared)
        );
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_COMPUTE_UNORDERED_ACCESS], 1, UNORDERED, 26, 1),
            Some(Taken::Copied)
        );
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_COMPUTE_COPY_DEST], 1, UNORDERED, 26, 1),
            Some(Taken::Copied)
        );
        assert_eq!(
            taken([LAYOUT_UNDEFINED, LAYOUT_COPY_DEST], 1, TARGET | UNORDERED, 26, 1),
            Some(Taken::Written)
        );
    }

    #[test]
    fn w14a4_depth_ranges_and_read_bridges_and_repairs() {
        use super::{
            ACCESS_COMMON, ACCESS_DEPTH_STENCIL_READ, ACCESS_SHADER_RESOURCE, LAYOUT_COMMON,
            LAYOUT_DIRECT_GENERIC_READ, LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE,
            LAYOUT_UNDEFINED, SYNC_ALL, SYNC_ALL_SHADING, SYNC_DEPTH_STENCIL, SYNC_NONE,
            SYNC_PIXEL_SHADING, Texture, WHOLE, for_subresources, generic_read,
            insert_depth_read_repairs, read_bridge_raw, widen_depth_read_sync_before,
        };
        let mut out = Vec::new();
        for_subresources([3, 2, 2], WHOLE, |i| out.push(i));
        assert_eq!(out, (0..12).collect::<Vec<_>>());
        out.clear();
        for_subresources([3, 2, 2], [1, u32::MAX, 1, 1, 0, 2], |i| out.push(i));
        assert_eq!(out, [4, 5, 10, 11]);
        out.clear();
        for_subresources([3, 2, 2], [0, 1, 0, 2, 1, 1], |i| out.push(i));
        assert_eq!(out, [6, 9]);

        assert!(generic_read(LAYOUT_GENERIC_READ));
        assert!(generic_read(LAYOUT_DIRECT_GENERIC_READ));
        assert!(!generic_read(LAYOUT_SHADER_RESOURCE));
        let bridge = super::read_bridge_raw_with_rt(
            0x300 as *mut core::ffi::c_void,
            1,
            LAYOUT_DIRECT_GENERIC_READ,
            LAYOUT_GENERIC_READ,
            (SYNC_NONE, 0),
            false,
        )
        .expect("distinct generic read layouts bridge");
        assert_eq!(
            bridge.sync,
            [
                SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | super::SYNC_COPY,
                SYNC_ALL_SHADING | super::SYNC_COPY,
            ]
        );
        assert_eq!(bridge.access, [ACCESS_COMMON; 2]);
        assert_eq!(bridge.sync[0] & SYNC_ALL, 0);
        assert_eq!(bridge.sync[1] & SYNC_ALL, 0);
        assert!(super::pair_legal(bridge.sync[0], bridge.access[0], bridge.layout[0]));
        assert!(super::pair_legal(bridge.sync[1], bridge.access[1], bridge.layout[1]));
        let bridge_rt = super::read_bridge_raw_with_rt(
            0x300 as *mut core::ffi::c_void,
            1,
            LAYOUT_GENERIC_READ,
            LAYOUT_DIRECT_GENERIC_READ,
            (SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE),
            true,
        )
        .expect("generic -> direct generic read bridge with RT");
        assert_eq!(
            bridge_rt.sync,
            [
                SYNC_ALL_SHADING | super::SYNC_COPY | super::SYNC_RAYTRACING,
                SYNC_PIXEL_SHADING,
            ]
        );
        assert!(super::pair_legal(bridge_rt.sync[0], bridge_rt.access[0], bridge_rt.layout[0]));
        assert!(super::pair_legal(bridge_rt.sync[1], bridge_rt.access[1], bridge_rt.layout[1]));
        assert_eq!(bridge.sub, [1, 0, 0, 0, 0, 0]);
        assert!(
            read_bridge_raw(
                std::ptr::null_mut(),
                0,
                LAYOUT_UNDEFINED,
                LAYOUT_GENERIC_READ,
                (SYNC_NONE, 0)
            )
            .is_none()
        );

        let mut b = Texture {
            sync: [SYNC_PIXEL_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_DEPTH_STENCIL_READ, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_DIRECT_GENERIC_READ, LAYOUT_SHADER_RESOURCE],
            resource: std::ptr::null_mut(),
            sub: WHOLE,
            flags: 0,
        };
        widen_depth_read_sync_before(&mut b);
        assert_ne!(b.sync[0] & SYNC_DEPTH_STENCIL, 0);
        b.sync[0] = SYNC_NONE;
        widen_depth_read_sync_before(&mut b);
        assert_eq!((b.sync[0], b.access[0]), (SYNC_ALL, ACCESS_COMMON));

        let base = Texture {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
            layout: [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE],
            resource: 0x100 as *mut core::ffi::c_void,
            sub: WHOLE,
            flags: 0,
        };
        let mut textures = vec![base, base];
        let mut repairs = vec![(1, Texture { resource: 0x200 as *mut core::ffi::c_void, ..base })];
        let mut idx = vec![0usize, 1usize];
        insert_depth_read_repairs(&mut textures, &mut repairs, &mut [&mut idx]);
        assert_eq!(textures.len(), 3);
        assert_eq!(textures[1].resource as usize, 0x200);
        assert_eq!(idx, vec![0, 2]);
    }

    #[test]
    fn window_mask_orders_indirect_and_shader_reads() {
        use super::{ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, Wait};
        let barrier = Wait::WindowMask.global();
        assert!(barrier.orders_indirect() && barrier.global_takes());
        assert_ne!(barrier.access[1] & ACCESS_SHADER_RESOURCE, 0);
        assert_eq!(barrier.access[0], ACCESS_UNORDERED_ACCESS);
    }

    #[test]
    fn discard_read_keep_tracks_uav_textures_and_pure_reads() {
        use super::{
            LAYOUT_COMMON, LAYOUT_COMPUTE_SHADER_RESOURCE, LAYOUT_DIRECT_GENERIC_READ,
            LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED,
            LAYOUT_UNORDERED_ACCESS, parse_discard_read_keep, pure_read_layout,
        };
        assert!(pure_read_layout(LAYOUT_SHADER_RESOURCE));
        assert!(pure_read_layout(LAYOUT_GENERIC_READ));
        assert!(pure_read_layout(LAYOUT_DIRECT_GENERIC_READ));
        assert!(pure_read_layout(LAYOUT_COMPUTE_SHADER_RESOURCE));
        assert!(!pure_read_layout(LAYOUT_UNORDERED_ACCESS));
        assert!(!pure_read_layout(LAYOUT_COMMON));
        // Aliased RT discard-clear skips pure-read acquisitions (keeps write/UAV protection).
        assert!(!super::should_clear_aliased_rt(LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE, 1, true));
        assert!(!super::should_clear_aliased_rt(LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ, LAYOUT_DIRECT_GENERIC_READ, 0, true));
        assert!(super::should_clear_aliased_rt(LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE, 1, false));
        assert!(super::should_clear_aliased_rt(LAYOUT_UNDEFINED, super::LAYOUT_RENDER_TARGET, super::LAYOUT_RENDER_TARGET, 0, true));
        assert!(super::should_clear_aliased_rt(LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, 1, true));
        assert!(!super::should_clear_aliased_rt(LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, 1, true));
        assert!(!pure_read_layout(LAYOUT_UNDEFINED));
        assert!(parse_discard_read_keep(None));
        assert!(parse_discard_read_keep(Some("1")));
        assert!(!parse_discard_read_keep(Some("0")));
        assert!(!parse_discard_read_keep(Some("off")));
    }

    #[test]
    fn enhanced_barrier_state_mapping_and_guest_split_side_are_pair_legal() {
        use super::{
            ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE,
            LAYOUT_COMMON, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE, LAYOUT_DEPTH_STENCIL_READ,
            LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE,
            LAYOUT_UNORDERED_ACCESS, SYNC_ALL, SYNC_COPY, guest_split_side, pair_legal,
            state_to_barrier_sync_access_layout,
        };
        use windows::Win32::Graphics::Direct3D12::*;

        for st in [
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_READ,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        ] {
            let (sync, access, layout) = state_to_barrier_sync_access_layout(st);
            assert!(pair_legal(sync, access, layout), "state {st:?} -> ({sync:#x}, {access:#x}, {layout}) illegal");
        }
        assert_eq!(
            state_to_barrier_sync_access_layout(D3D12_RESOURCE_STATE_COMMON),
            (SYNC_ALL, ACCESS_COMMON, LAYOUT_COMMON)
        );
        assert_eq!(
            state_to_barrier_sync_access_layout(D3D12_RESOURCE_STATE_COPY_DEST),
            (SYNC_COPY, ACCESS_COPY_DEST, LAYOUT_COPY_DEST)
        );
        assert_eq!(
            state_to_barrier_sync_access_layout(D3D12_RESOURCE_STATE_COPY_SOURCE),
            (SYNC_COPY, ACCESS_COPY_SOURCE, LAYOUT_COPY_SOURCE)
        );
        assert_eq!(
            state_to_barrier_sync_access_layout(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE).1,
            ACCESS_SHADER_RESOURCE
        );
        // Guest split sides reject COMMON (SYNC_ALL), UNDEFINED, and compute-queue layouts.
        assert!(guest_split_side(D3D12_RESOURCE_STATE_COMMON.0 as u32, LAYOUT_COMMON).is_none());
        assert!(guest_split_side(D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32, super::LAYOUT_UNDEFINED).is_none());
        assert!(guest_split_side(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, 26).is_none());
        assert!(guest_split_side(D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32, LAYOUT_RENDER_TARGET).is_some());
        assert!(guest_split_side(D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32, LAYOUT_UNORDERED_ACCESS).is_some());
        assert!(guest_split_side(D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32, LAYOUT_DEPTH_STENCIL_WRITE).is_some());
        assert!(guest_split_side(D3D12_RESOURCE_STATE_DEPTH_READ.0 as u32, LAYOUT_DEPTH_STENCIL_READ).is_some());
        assert!(guest_split_side(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32, LAYOUT_SHADER_RESOURCE).is_some());

        // Legacy `title_transition` / `with_transition_group` preserve pure
        // `SYNC_PIXEL_SHADING` (even with Xbox compression hint bits >= bit 25)
        // and `SYNC_NON_PIXEL_SHADING`, while keeping `GENERIC_READ` / combined
        // states / `COMMON` conservative (`SYNC_ALL` / `ACCESS_COMMON`).
        use super::{
            ACCESS_RENDER_TARGET, SYNC_ALL_SHADING, SYNC_NON_PIXEL_SHADING,
            SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET,
        };
        let ps_rec = super::transition_texture_record(0x100, 0, 0x4, 0x80 | 0x0200_0000);
        assert_eq!(ps_rec.sync, [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING]);
        assert_eq!(ps_rec.access, [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE]);
        assert_eq!(ps_rec.layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
        assert!(pair_legal(ps_rec.sync[0], ps_rec.access[0], ps_rec.layout[0]));
        assert!(pair_legal(ps_rec.sync[1], ps_rec.access[1], ps_rec.layout[1]));

        let nps_rec = super::transition_texture_record(0x100, 0, 0x80, 0x40);
        assert_eq!(nps_rec.sync, [SYNC_PIXEL_SHADING, SYNC_NON_PIXEL_SHADING]);
        let all_srv_rec = super::transition_texture_record(0x100, 0, 0x4, 0xc0);
        assert_eq!(all_srv_rec.sync, [SYNC_RENDER_TARGET, SYNC_ALL_SHADING]);
        let gen_rec = super::transition_texture_record(
            0x100,
            0,
            0x0,
            D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32,
        );
        assert_eq!(gen_rec.sync, [SYNC_ALL, SYNC_ALL]);
        assert_eq!(gen_rec.access, [ACCESS_COMMON, ACCESS_COMMON]);
        let mixed_ps_vb = super::transition_texture_record(0x100, 0, 0x81, 0x4);
        assert_eq!(mixed_ps_vb.sync, [SYNC_ALL, SYNC_RENDER_TARGET]);
        assert_eq!(mixed_ps_vb.access, [ACCESS_COMMON, ACCESS_RENDER_TARGET]);
    }

    #[test]
    fn writes_before_copy_and_compute_global_barriers_are_legal() {
        use super::{
            ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE,
            ACCESS_UNORDERED_ACCESS, Global, SYNC_ALL_SHADING, SYNC_CLEAR_UAV,
            SYNC_COMPUTE_SHADING, SYNC_COPY,
        };
        let writes_before_copy = Global {
            sync: [SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE],
        };
        let writes_before_compute = Global {
            sync: [SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [
                ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST,
                ACCESS_SHADER_RESOURCE | ACCESS_UNORDERED_ACCESS,
            ],
        };
        for (wait, reads) in [
            (writes_before_copy, (SYNC_COPY, ACCESS_COPY_SOURCE)),
            (writes_before_compute, (SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE)),
        ] {
            assert!(wait.global_takes(), "barrier {wait:?} failed global_takes");
            assert!(wait.sync[0] & SYNC_ALL_SHADING != 0);
            assert!(wait.access[0] & ACCESS_UNORDERED_ACCESS != 0);
            assert!(wait.access[0] & ACCESS_COPY_DEST != 0);
            assert!(wait.sync[1] & reads.0 != 0 && wait.access[1] & reads.1 != 0);
        }
    }

    #[test]
    fn state_to_enhanced_and_queue_safe_sync_are_legal() {
        use super::{
            D3D12_BARRIER_LAYOUT_PRESENT, D3D12_COMMAND_LIST_TYPE_COMPUTE,
            D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            LAYOUT_COMMON, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY,
            SYNC_NON_PIXEL_SHADING, SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET, pair_legal,
            queue_safe_sync, state_to_barrier_sync_access_layout,
        };
        assert_eq!(D3D12_BARRIER_LAYOUT_PRESENT.0 as u32, LAYOUT_COMMON);
        for state in [
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_PRESENT,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_READ,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        ] {
            let (sync, access, layout) = state_to_barrier_sync_access_layout(state);
            assert!(pair_legal(sync, access, layout), "illegal direct tuple for {state:?}: ({sync:#x},{access:#x},{layout})");
        }
        // Compute queue narrows umbrella shading masks and drops graphics-only bits.
        for state in [
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        ] {
            let (sync, access, layout) = state_to_barrier_sync_access_layout(state);
            let safe = queue_safe_sync(sync, D3D12_COMMAND_LIST_TYPE_COMPUTE);
            assert_eq!(safe & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING | SYNC_PIXEL_SHADING | SYNC_RENDER_TARGET), 0);
            assert!(pair_legal(safe, access, layout), "illegal compute tuple for {state:?}: ({safe:#x},{access:#x},{layout})");
        }
        assert_eq!(queue_safe_sync(SYNC_ALL_SHADING, D3D12_COMMAND_LIST_TYPE_COMPUTE), SYNC_COMPUTE_SHADING);
        assert_eq!(queue_safe_sync(SYNC_ALL_SHADING, D3D12_COMMAND_LIST_TYPE_DIRECT), SYNC_ALL_SHADING);
        assert_eq!(queue_safe_sync(SYNC_COPY | SYNC_ALL_SHADING, D3D12_COMMAND_LIST_TYPE_COPY), SYNC_COPY);
        assert_eq!(queue_safe_sync(SYNC_RENDER_TARGET, D3D12_COMMAND_LIST_TYPE_COPY), SYNC_ALL);
    }

    #[test]
    fn fed_snapshots_capture_copy_and_dispatch_enhanced_barriers() {
        use crate::barriers::{
            ACCESS_CONSTANT_BUFFER, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE,
            ACCESS_UNORDERED_ACCESS, Capture, SYNC_ALL_SHADING, SYNC_CLEAR_UAV,
            SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DRAW, SYNC_RAYTRACING, snapshot_barriers,
        };
        let src_a = 0x1000usize as *mut core::ffi::c_void;
        let src_b = 0x2000usize as *mut core::ffi::c_void;
        let slab_0 = 0x3000usize as *mut core::ffi::c_void;
        let slab_1 = 0x4000usize as *mut core::ffi::c_void;

        // Dispatch on graphics queue with RT active: deduplicates `src_a` and widens writer sync.
        let (before, after) = snapshot_barriers(
            Capture::Dispatch,
            false,
            true,
            [src_a, src_b, src_a].into_iter(),
            [slab_0, slab_1].into_iter(),
        );
        assert_eq!(before.len(), 2);
        assert_eq!(after.len(), 4);
        assert_eq!(before[0].resource, src_a);
        assert_eq!(before[0].sync[0], SYNC_ALL_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV | SYNC_COPY);
        assert_eq!(before[0].sync[1], SYNC_COMPUTE_SHADING);
        assert_eq!(before[0].access, [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE]);
        assert_eq!(after[0].resource, slab_0);
        assert_eq!(after[0].sync, [SYNC_COMPUTE_SHADING, SYNC_DRAW | SYNC_ALL_SHADING | SYNC_RAYTRACING]);
        assert_eq!(after[0].access, [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE]);
        assert_eq!(after[2].resource, src_a);
        assert_eq!(after[2].sync, [before[0].sync[1], before[0].sync[0]]);
        assert_eq!(after[2].access, [before[0].access[1], before[0].access[0]]);

        // Copy on compute queue: never emits `SYNC_RAYTRACING`.
        let (cb, ca) = snapshot_barriers(
            Capture::Copy,
            true,
            true,
            [src_a].into_iter(),
            [slab_0].into_iter(),
        );
        assert_eq!(cb.len(), 1);
        assert_eq!(ca.len(), 2);
        assert_eq!(cb[0].sync, [SYNC_COMPUTE_SHADING | SYNC_CLEAR_UAV | SYNC_COPY, SYNC_COPY]);
        assert_eq!(cb[0].access, [ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST, ACCESS_COPY_SOURCE]);
        assert_eq!(ca[0].sync, [SYNC_COPY, SYNC_COMPUTE_SHADING]);
        assert_eq!(ca[0].access, [ACCESS_COPY_DEST, ACCESS_CONSTANT_BUFFER | ACCESS_SHADER_RESOURCE]);
        assert_eq!(ca[1].sync, [SYNC_COPY, cb[0].sync[0]]);
        assert_eq!(ca[1].access, [ACCESS_COPY_SOURCE, cb[0].access[0]]);
    }

    #[test]
    fn c8_barriers_read_buffer_group_fast_matches_reference_all_cases() {
        use std::collections::HashMap;
        use super::{
            ACCESS_COMMON, ACCESS_CONSTANT_BUFFER, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE,
            ACCESS_INDIRECT_ARGUMENT, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE,
            ACCESS_STREAM_OUTPUT, ACCESS_UNORDERED_ACCESS, Buffer, BufferCopyResolver,
            BufferRecord, Global, Read, SYNC_ALL, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING,
            SYNC_COPY, SYNC_EXECUTE_INDIRECT, SYNC_NONE, SYNC_SPLIT, buffer_barrier_eligible,
            is_buffer_readonly_access, read_buffer_group_fast_with,
        };
        use crate::shadow::ExistingCopies;

        #[derive(Clone)]
        enum MockCopies {
            Scoped(Vec<usize>),
            NoneBacked,
            Fallback,
        }

        struct MockResolver {
            bytes: HashMap<usize, (*mut u8, u64)>,
            copies: HashMap<u64, MockCopies>,
            bytes_calls: HashMap<usize, u32>,
            copies_calls: HashMap<u64, u32>,
        }

        impl BufferCopyResolver for MockResolver {
            fn buffer_bytes(&mut self, res: usize) -> Option<(*mut u8, u64)> {
                *self.bytes_calls.entry(res).or_insert(0) += 1;
                self.bytes.get(&res).copied()
            }

            fn existing_copies(
                &mut self,
                ptr: u64,
                _len: u64,
                _scratch: &mut Vec<std::sync::Arc<crate::shadow::Shadow>>,
                mut on_raw: impl FnMut(usize),
            ) -> ExistingCopies {
                *self.copies_calls.entry(ptr).or_insert(0) += 1;
                match self.copies.get(&ptr) {
                    Some(MockCopies::Scoped(ptrs)) => {
                        for &raw in ptrs {
                            on_raw(raw);
                        }
                        ExistingCopies::Scoped(ptrs.len())
                    }
                    Some(MockCopies::NoneBacked) => ExistingCopies::NoneBacked,
                    Some(MockCopies::Fallback) | None => ExistingCopies::Fallback,
                }
            }
        }

        // Exact unoptimized model of the pre-edit `read_buffer_group_fast`.
        fn read_buffer_group_ref(
            records: &[BufferRecord],
            read: &mut Read,
            covered: bool,
            resolver: &mut MockResolver,
        ) {
            let mut last_res_key: usize = 0;
            let mut last_sync_key: u64 = 0;
            let mut last_access_key: u64 = 0;
            let mut last_res: usize = 0;
            let mut last_bytes: Option<(*mut u8, u64)> = None;
            let mut last_scoped_raw: usize = 0;
            for r in records {
                let sync_key = u64::from(r.sync[0]) | (u64::from(r.sync[1]) << 32);
                let access_key = u64::from(r.access[0]) | (u64::from(r.access[1]) << 32);
                let diff = ((r.resource ^ last_res_key) as u64)
                    | (sync_key ^ last_sync_key)
                    | (access_key ^ last_access_key);
                if (r.resource != 0) & (diff == 0) {
                    continue;
                }
                last_res_key = r.resource;
                last_sync_key = sync_key;
                last_access_key = access_key;
                let g = Global { sync: r.sync, access: r.access };
                if (r.sync[0] == SYNC_NONE) | (r.sync[1] == SYNC_NONE) {
                    if (r.resource != 0)
                        & (r.sync[0] == SYNC_NONE)
                        & (r.sync[1] != SYNC_NONE)
                        & (r.sync[1] != SYNC_SPLIT)
                        & (r.access[0] == ACCESS_NO_ACCESS)
                        & g.known()
                    {
                        read.buf_acquires.push((r.resource, r.sync[1], r.access[1]));
                    }
                    read.take_buffer(g, false);
                    continue;
                }
                if is_buffer_readonly_access(r.access[0]) & is_buffer_readonly_access(r.access[1]) {
                    if g.buffer_reads() {
                        if covered {
                            read.covered_reads += 1;
                        }
                        continue;
                    }
                }
                if (r.resource != 0) & buffer_barrier_eligible(r.sync, r.access) {
                    if r.resource == last_res {
                        if last_scoped_raw != 0 {
                            if last_scoped_raw != usize::MAX {
                                read.orders_indirect |= g.orders_indirect();
                                read.buffers.push(Buffer {
                                    sync: r.sync,
                                    access: r.access,
                                    resource: last_scoped_raw as *mut core::ffi::c_void,
                                    offset: 0,
                                    size: u64::MAX,
                                });
                                read.buf_title_keys.push(r.resource);
                            }
                            continue;
                        }
                    } else {
                        last_res = r.resource;
                        last_scoped_raw = 0;
                        last_bytes = resolver.buffer_bytes(r.resource);
                    }
                    if let Some((ptr, len)) = last_bytes {
                        let mut single_raw = 0usize;
                        let mut count_seen = 0u32;
                        match resolver.existing_copies(
                            ptr as u64,
                            len,
                            &mut read.copy_scratch,
                            |raw_addr| {
                                single_raw = raw_addr;
                                count_seen += 1;
                                read.buffers.push(Buffer {
                                    sync: r.sync,
                                    access: r.access,
                                    resource: raw_addr as *mut core::ffi::c_void,
                                    offset: 0,
                                    size: u64::MAX,
                                });
                                read.buf_title_keys.push(r.resource);
                            },
                        ) {
                            ExistingCopies::Scoped(_) => {
                                last_scoped_raw = if count_seen == 1 { single_raw } else { 0 };
                                read.orders_indirect |= g.orders_indirect();
                                continue;
                            }
                            ExistingCopies::NoneBacked => {
                                last_scoped_raw = usize::MAX;
                                continue;
                            }
                            ExistingCopies::Fallback => {}
                        }
                    }
                }
                read.take_buffer(g, covered);
            }
        }

        let mk_resolver = || {
            let mut bytes = HashMap::new();
            let mut copies = HashMap::new();
            bytes.insert(0x1010, (0xA000usize as *mut u8, 256)); // Scoped(1)
            copies.insert(0xA000, MockCopies::Scoped(vec![0x5001_0000]));
            bytes.insert(0x1020, (0xB000usize as *mut u8, 512)); // Scoped(2)
            copies.insert(0xB000, MockCopies::Scoped(vec![0x5002_0000, 0x5003_0000]));
            bytes.insert(0x1030, (0xC000usize as *mut u8, 128)); // NoneBacked
            copies.insert(0xC000, MockCopies::NoneBacked);
            bytes.insert(0x1040, (0xD000usize as *mut u8, 128)); // Fallback
            copies.insert(0xD000, MockCopies::Fallback);
            // 0x1050 intentionally absent from `bytes` => buffer_bytes() == None.
            MockResolver {
                bytes,
                copies,
                bytes_calls: HashMap::new(),
                copies_calls: HashMap::new(),
            }
        };

        let rec = |res: usize, sync: [u32; 2], access: [u32; 2]| BufferRecord {
            sync,
            access,
            resource: res,
            offset: 0,
            size: u64::MAX,
        };

        let records = vec![
            // Res 0 records are never deduplicated.
            rec(0, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            rec(0, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            // Scoped(1): first lookup, exact dedup, SYNC_NONE acquire (cache kept), RO elision (cache kept),
            // same-res cache hit with indirect ordering, and res=0 in between (cache kept).
            rec(0x1010, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            rec(0x1010, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            rec(0x1010, [SYNC_NONE, SYNC_COPY], [ACCESS_NO_ACCESS, ACCESS_COPY_SOURCE]),
            rec(0x1010, [SYNC_COPY, SYNC_NONE], [ACCESS_COPY_SOURCE, ACCESS_NO_ACCESS]),
            rec(0x1010, [SYNC_NONE, SYNC_NONE], [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]),
            rec(0x1010, [SYNC_NONE, SYNC_SPLIT], [ACCESS_NO_ACCESS, ACCESS_COPY_SOURCE]),
            rec(0x1010, [SYNC_SPLIT, SYNC_COPY], [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST]),
            rec(0x1010, [SYNC_COPY, SYNC_SPLIT], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE]),
            rec(0x1010, [SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING], [ACCESS_SHADER_RESOURCE, ACCESS_CONSTANT_BUFFER]),
            rec(0, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE]),
            rec(0x1010, [SYNC_COPY, SYNC_EXECUTE_INDIRECT], [ACCESS_COPY_DEST, ACCESS_INDIRECT_ARGUMENT]),
            // ACCESS_COMMON and ACCESS_NO_ACCESS are not RO-elided.
            rec(0x1010, [SYNC_ALL, SYNC_COPY], [ACCESS_COMMON, ACCESS_COPY_SOURCE]),
            rec(0x1010, [SYNC_COPY, SYNC_COPY], [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS]),
            // Switch to NoneBacked (cache masked to 0 -> must not reuse 0x1010's pointer!).
            rec(0x1030, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            rec(0x1030, [SYNC_COMPUTE_SHADING, SYNC_COPY], [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE]),
            // Back to 0x1010 (fresh lookup, emits 0x5001_0000).
            rec(0x1010, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE]),
            // Multi-copy Scoped(2) consecutive records (bytes cached, copies re-queried).
            rec(0x1020, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            rec(0x1020, [SYNC_COMPUTE_SHADING, SYNC_COPY], [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST]),
            // Fallback consecutive records (bytes & copies queried once in optimized path).
            rec(0x1040, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            rec(0x1040, [SYNC_COMPUTE_SHADING, SYNC_COPY], [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST]),
            // Missing buffer_bytes() == None consecutive records (bytes queried once).
            rec(0x1050, [SYNC_COPY, SYNC_COMPUTE_SHADING], [ACCESS_COPY_DEST, ACCESS_UNORDERED_ACCESS]),
            rec(0x1050, [SYNC_COMPUTE_SHADING, SYNC_COPY], [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_DEST]),
            // ACCESS_STREAM_OUTPUT (outside ACCESS_IMAGE, eligible for buffer barrier; falls back to FULL on 0x1050).
            rec(0x1010, [SYNC_COPY, SYNC_ALL_SHADING], [ACCESS_COPY_DEST, ACCESS_STREAM_OUTPUT]),
            rec(0x1050, [SYNC_COPY, SYNC_ALL_SHADING], [ACCESS_COPY_DEST, ACCESS_STREAM_OUTPUT]),
            // res=0 acquire must not push to buf_acquires.
            rec(0, [SYNC_NONE, SYNC_COPY], [ACCESS_NO_ACCESS, ACCESS_COPY_SOURCE]),
            // Non-NO_ACCESS acquire must not push to buf_acquires.
            rec(0x1010, [SYNC_NONE, SYNC_COPY], [ACCESS_COMMON, ACCESS_COPY_SOURCE]),
        ];

        for covered in [false, true] {
            let mut fast_read = Read::default();
            let mut ref_read = Read::default();
            let mut fast_res = mk_resolver();
            let mut ref_res = mk_resolver();

            let skips = read_buffer_group_fast_with(&records, &mut fast_read, covered, &mut fast_res);
            read_buffer_group_ref(&records, &mut ref_read, covered, &mut ref_res);

            assert!(skips > 0, "expected dedup/same_res skips");
            let fast_bufs: Vec<_> = fast_read.buffers.iter().map(Buffer::pod_fields).collect();
            let ref_bufs: Vec<_> = ref_read.buffers.iter().map(Buffer::pod_fields).collect();
            assert_eq!(fast_bufs, ref_bufs, "buffers mismatch (covered={covered})");
            assert_eq!(fast_read.buf_title_keys, ref_read.buf_title_keys);
            assert_eq!(fast_read.buf_acquires, ref_read.buf_acquires);
            assert_eq!(fast_read.kept, ref_read.kept);
            assert_eq!(fast_read.dropped, ref_read.dropped);
            assert_eq!(fast_read.covered_reads, ref_read.covered_reads);
            assert_eq!(fast_read.orders_indirect, ref_read.orders_indirect);
            assert_eq!(fast_read.has_full, ref_read.has_full);
            #[cfg(feature = "diagnostics")]
            assert_eq!(fast_read.split_begins, ref_read.split_begins);

            // Optimized path skips redundant `buffer_bytes` and `Fallback` lookups.
            assert_eq!(fast_res.bytes_calls.get(&0x1020), Some(&1));
            assert_eq!(fast_res.bytes_calls.get(&0x1030), Some(&1));
            assert_eq!(fast_res.bytes_calls.get(&0x1040), Some(&1));
            assert_eq!(fast_res.bytes_calls.get(&0x1050), Some(&2)); // 2 separate runs (0x1050x2, then 0x1010, then 0x1050)
            assert_eq!(fast_res.copies_calls.get(&0xB000), Some(&2)); // multi-copy re-queries
            assert_eq!(fast_res.copies_calls.get(&0xC000), Some(&1)); // NoneBacked cached
            assert_eq!(fast_res.copies_calls.get(&0xD000), Some(&1)); // Fallback cached
        }
    }

    #[test]
    fn c8_barriers_copy_lut_seed_intern_collision_and_wraparound() {
        use super::CopyLut;

        let mut lut = CopyLut::default();
        let mut copy_gen: u32 = 0;
        let mut keys: Vec<usize> = (0..9).map(|i| 0x10000usize + i * 0x100).collect();

        // Find a distinct key `collide` that hashes to the same LUT slot as `keys[0]`.
        let target_slot = CopyLut::slot(keys[0]);
        let collide = (100usize..10_000)
            .map(|i| 0x10000usize + i * 0x100)
            .find(|&k| CopyLut::slot(k) == target_slot && !keys.contains(&k))
            .expect("must find hash collision in 64-slot LUT");

        // 8 -> 9 transition seeds LUT and bumps `copy_gen` from 0 to 1.
        lut.seed_keys(&mut copy_gen, keys.iter().copied());
        assert_eq!(copy_gen, 1);

        // Existing entry hits LUT directly.
        assert_eq!(lut.intern_key(copy_gen, keys[0], keys.len(), keys.iter().copied()), Some(0));

        // New colliding key misses, records `len` (9) into `target_slot`, and evicts `keys[0]`.
        assert_eq!(lut.intern_key(copy_gen, collide, keys.len(), keys.iter().copied()), None);
        keys.push(collide);
        assert_eq!(lut.intern_key(copy_gen, collide, keys.len(), keys.iter().copied()), Some(9));

        // Evicted `keys[0]` still resolves to index 0 via epoch-matching collision linear scan.
        assert_eq!(lut.intern_key(copy_gen, keys[0], keys.len(), keys.iter().copied()), Some(0));

        // `copy_gen == u32::MAX` wraparound clears stale entries and resets epoch to 1.
        copy_gen = u32::MAX;
        let stale_key = 0xDEAD_0000usize;
        lut.0[CopyLut::slot(stale_key)] = (stale_key, 1, 7);
        lut.seed_keys(&mut copy_gen, keys[..9].iter().copied());
        assert_eq!(copy_gen, 1);
        assert_ne!(lut.0[CopyLut::slot(stale_key)].0, stale_key);
    }

    #[test]
    fn c8_barriers_should_zero_on_discard_matrix() {
        use super::{DiscardZeroMode, should_zero_on_discard};

        for mode in [
            DiscardZeroMode::Auto,
            DiscardZeroMode::Pooled,
            DiscardZeroMode::All,
            DiscardZeroMode::Off,
        ] {
            assert!(!should_zero_on_discard(mode, true, true, true, true), "own texture never zeroes");
        }
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, true, false, false, false));
        assert!(should_zero_on_discard(DiscardZeroMode::Auto, false, true, true, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Auto, false, true, false, false));
        assert!(should_zero_on_discard(DiscardZeroMode::Pooled, true, false, false, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Pooled, false, true, true, false));
        assert!(should_zero_on_discard(DiscardZeroMode::All, false, false, false, false));
        assert!(!should_zero_on_discard(DiscardZeroMode::Off, true, true, true, false));
    }

    #[test]
    fn c8_barriers_note_buf_fast_batches_and_flushes_at_1024() {
        use std::sync::atomic::Ordering::Relaxed;
        use super::{BUF_FAST_CALLS, BUF_FAST_SAME_RES_SKIPS, note_buf_fast};

        let c0 = BUF_FAST_CALLS.load(Relaxed);
        let s0 = BUF_FAST_SAME_RES_SKIPS.load(Relaxed);
        for _ in 0..1023 {
            note_buf_fast(3);
        }
        assert_eq!(BUF_FAST_CALLS.load(Relaxed), c0);
        assert_eq!(BUF_FAST_SAME_RES_SKIPS.load(Relaxed), s0);
        note_buf_fast(3);
        assert_eq!(BUF_FAST_CALLS.load(Relaxed), c0 + 1024);
        assert_eq!(BUF_FAST_SAME_RES_SKIPS.load(Relaxed), s0 + 3072);
    }

    #[test]
    fn c9_barriers_reset_hot_scalars_preserves_copy_gen() {
        use super::Read;

        let mut r = Read::default();
        r.copy_gen = 77;
        r.dropped = [3, 9];
        r.covered_reads = 11;
        #[cfg(feature = "diagnostics")]
        {
            r.split_begins = 5;
        }
        r.widened = 13;
        r.any_access = 17;
        r.refused = 19;
        r.orders_indirect = true;
        r.has_full = true;
        r.invalidates_twin = true;
        r.tex_twin_hi = true;
        r.tex_aliased_zero_hi = true;
        r.has_cold = true;
        r.has_tex_ro_noop = true;
        r.tex_twin_mask = 0xdead_beef;
        r.tex_aliased_zero_mask = 0xcafe_babe;

        r.reset_hot_scalars();
        assert_eq!(r.copy_gen, 77);
        assert_eq!(r.dropped, [0, 0]);
        assert_eq!(r.covered_reads, 0);
        #[cfg(feature = "diagnostics")]
        assert_eq!(r.split_begins, 0);
        assert_eq!(r.widened, 0);
        assert_eq!(r.any_access, 0);
        assert_eq!(r.refused, 0);
        assert!(!r.orders_indirect);
        assert!(!r.has_full);
        assert!(!r.invalidates_twin);
        assert!(!r.tex_twin_hi);
        assert!(!r.tex_aliased_zero_hi);
        assert!(!r.has_cold);
        assert!(!r.has_tex_ro_noop);
        assert_eq!(r.tex_twin_mask, 0);
        assert_eq!(r.tex_aliased_zero_mask, 0);
    }

    #[test]
    fn c9_barriers_note_title_groups_batches_and_flushes_at_1024() {
        use std::sync::atomic::Ordering::Relaxed;
        use super::{TITLE_GROUPS_COLD, TITLE_GROUPS_FAST, note_title_groups};

        let f0 = TITLE_GROUPS_FAST.load(Relaxed);
        let c0 = TITLE_GROUPS_COLD.load(Relaxed);
        for i in 0..1023 {
            note_title_groups(i % 4 == 0);
        }
        assert_eq!(TITLE_GROUPS_FAST.load(Relaxed), f0);
        assert_eq!(TITLE_GROUPS_COLD.load(Relaxed), c0);
        note_title_groups(false);
        // 0, 4, ..., 1020 => 256 cold, 768 fast.
        assert_eq!(TITLE_GROUPS_FAST.load(Relaxed), f0 + 768);
        assert_eq!(TITLE_GROUPS_COLD.load(Relaxed), c0 + 256);
    }

    #[test]
    fn side_effect_pod_fallback_mask_zero_now_that_twins_are_pod_native() {
        use super::side_effect_pod_fallback_mask;

        // `host.rs` handles twin_out/twin_in/twin_aliases/twin_uavs directly in POD
        // (or materializes on rare sub-cases), so `barriers.rs` never pre-emptively
        // poisons the owning list with `PodFallbackReason::TexBarrier`.
        assert_eq!(side_effect_pod_fallback_mask(false, false, false), 0);
        assert_eq!(side_effect_pod_fallback_mask(true, false, false), 0);
        assert_eq!(side_effect_pod_fallback_mask(false, true, false), 0);
        assert_eq!(side_effect_pod_fallback_mask(false, false, true), 0);
        assert_eq!(side_effect_pod_fallback_mask(true, true, true), 0);
    }

    #[test]
    fn aliased_rtv_desc_covers_all_dimensions_consistently() {
        use super::aliased_rtv_desc;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;

        let d2 = aliased_rtv_desc(
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            2,
            0,
            1,
            1,
        )
        .unwrap();
        assert_eq!(d2.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2D);
        assert_eq!(unsafe { d2.Anonymous.Texture2D.MipSlice }, 2);

        let d2ms = aliased_rtv_desc(
            D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            4,
            0,
            0,
            2,
            2,
        )
        .unwrap();
        assert_eq!(d2ms.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY);
        assert_eq!(unsafe { d2ms.Anonymous.Texture2DMSArray.ArraySize }, 2);

        let d3 = aliased_rtv_desc(
            D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            1,
            0,
            1,
            1,
        )
        .unwrap();
        assert_eq!(d3.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE3D);
        assert_eq!(unsafe { d3.Anonymous.Texture3D.MipSlice }, 1);

        let d1a = aliased_rtv_desc(
            D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            0,
            1,
            3,
            4,
        )
        .unwrap();
        assert_eq!(d1a.ViewDimension, D3D12_RTV_DIMENSION_TEXTURE1DARRAY);
        assert_eq!(unsafe { d1a.Anonymous.Texture1DArray.FirstArraySlice }, 1);
        assert_eq!(unsafe { d1a.Anonymous.Texture1DArray.ArraySize }, 3);

        assert!(aliased_rtv_desc(
            D3D12_RESOURCE_DIMENSION_BUFFER,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            1,
            0,
            0,
            1,
            1,
        )
        .is_none());
    }

    #[test]
    fn birth_discard_guards_later_layout_leave_and_partial_subresource_regions() {
        use super::*;
        let res = 0x7777 as *mut core::ffi::c_void;
        let to_rt = Texture {
            sync: [SYNC_NONE, SYNC_RENDER_TARGET],
            access: [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET],
            layout: [LAYOUT_COMMON, LAYOUT_RENDER_TARGET],
            resource: res,
            sub: WHOLE,
            flags: 0,
        };
        let to_srv = Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            resource: res,
            sub: WHOLE,
            flags: 0,
        };
        let partial_to_gen_read = Texture {
            sync: [SYNC_RENDER_TARGET, SYNC_ALL_SHADING],
            access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_RENDER_TARGET, LAYOUT_DIRECT_GENERIC_READ],
            resource: res,
            sub: [0, 1, 0, 1, 0, 1],
            flags: 0,
        };
        // Whole RT transition alone -> legal to discard.
        assert!(birth_discard_still_legal(res, WHOLE, &[to_rt], &[]));
        // Later entry in same batch leaves RT -> SRV -> MUST skip (prevents id=1334!).
        assert!(!birth_discard_still_legal(res, WHOLE, &[to_rt, to_srv], &[]));
        // Later partial entry moves mip 0 out to DIRECT_QUEUE_GENERIC_READ -> MUST skip!
        assert!(!birth_discard_still_legal(res, WHOLE, &[to_rt, partial_to_gen_read], &[]));
        // Coalesced batch ending directly in SRV -> MUST skip!
        assert!(!birth_discard_still_legal(res, WHOLE, &[to_srv], &[]));
        // Partial DSW transition stays legal for that exact partial subresource.
        let partial_dsw = Texture {
            layout: [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE],
            sub: [0, 1, 0, 1, 0, 1],
            ..to_rt
        };
        assert!(birth_discard_still_legal(res, [0, 1, 0, 1, 0, 1], &[partial_dsw], &[]));
        assert!(!birth_discard_still_legal(res, WHOLE, &[partial_dsw], &[]));

        // Region mapping: WHOLE -> Whole; flat index -> 1 sub; partial mip/slice/plane -> exact range!
        let dim2d = D3D12_RESOURCE_DIMENSION_TEXTURE2D.0;
        let dim3d = D3D12_RESOURCE_DIMENSION_TEXTURE3D.0;
        assert_eq!(birth_discard_target(WHOLE, dim2d, 4, 6), BirthDiscardTarget::Whole);
        assert_eq!(
            birth_discard_target([5, 0, 0, 0, 0, 0], dim2d, 4, 6),
            BirthDiscardTarget::SingleRange { first_sub: 5, num_subs: 1 }
        );
        // Depth plane 0 of a 2-plane D24S8 texture (1 mip, 1 slice) -> subresource 0 only (not Whole!).
        assert_eq!(
            birth_discard_target([0, 1, 0, 1, 0, 1], dim2d, 1, 1),
            BirthDiscardTarget::SingleRange { first_sub: 0, num_subs: 1 }
        );
        // Single cubemap face (slice 2, all 4 mips) -> contiguous [8..12).
        assert_eq!(
            birth_discard_target([0, 4, 2, 1, 0, 1], dim2d, 4, 6),
            BirthDiscardTarget::SingleRange { first_sub: 8, num_subs: 4 }
        );
        // Partial mip 1 across 2 slices of a 4-mip array -> PerSlice (non-contiguous indices 1 and 5).
        assert_eq!(
            birth_discard_target([1, 1, 0, 2, 0, 1], dim2d, 4, 6),
            BirthDiscardTarget::PerSlice {
                first_mip: 1,
                num_mips: 1,
                first_slice: 0,
                num_slices: 2,
                first_plane: 0,
                num_planes: 1,
                mips: 4,
                array_size: 6,
            }
        );
        // 3D texture uses array_size = 1 (depth slices are not separate subresources).
        assert_eq!(
            birth_discard_target([1, 2, 0, 8, 0, 1], dim3d, 4, 16),
            BirthDiscardTarget::SingleRange { first_sub: 1, num_subs: 2 }
        );
    }

    #[test]
    fn sub_ranges_overlap_handles_non_canonical_all_subresources_and_zero_counts() {
        use super::sub_ranges_overlap;
        let non_canonical_all = [u32::MAX, 0, 0, 1, 0, 1];
        assert!(sub_ranges_overlap([0, 0, 0, 0, 0, 0], non_canonical_all));
        assert!(sub_ranges_overlap(non_canonical_all, [0, 0, 0, 0, 0, 0]));
        assert!(sub_ranges_overlap([0, 1, 0, 1, 0, 1], non_canonical_all));
        assert!(sub_ranges_overlap([0, 1, 0, 0, 0, 0], [0, 1, 0, 1, 0, 1]));
        assert!(!sub_ranges_overlap([0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]));
    }

    #[test]
    fn virtual_fast_buf_path_gate_and_dedup_transition_at_eight() {
        use super::{dedup_ptr_push, should_use_fast_buf_path};

        assert!(should_use_fast_buf_path(true, true, false));
        assert!(should_use_fast_buf_path(true, false, true));
        assert!(!should_use_fast_buf_path(true, false, false));
        assert!(!should_use_fast_buf_path(false, false, true));
        assert!(!should_use_fast_buf_path(false, true, false));

        let mut items = Vec::new();
        let mut set = crate::host::FastSet::default();
        for p in 1..=8 {
            assert!(dedup_ptr_push(&mut items, &mut set, p, |&x| x, || p));
            assert!(!dedup_ptr_push(&mut items, &mut set, p, |&x| x, || p));
        }
        assert!(set.is_empty(), "set stays unallocated at <= 8 items");
        // 9th unique item triggers seeding of items 1..=8 plus 9.
        assert!(dedup_ptr_push(&mut items, &mut set, 9, |&x| x, || 9));
        assert_eq!(set.len(), 9);
        assert!(!dedup_ptr_push(&mut items, &mut set, 1, |&x| x, || 1));
        assert!(!dedup_ptr_push(&mut items, &mut set, 8, |&x| x, || 8));
        assert!(!dedup_ptr_push(&mut items, &mut set, 9, |&x| x, || 9));
        for p in 10..=20 {
            assert!(dedup_ptr_push(&mut items, &mut set, p, |&x| x, || p));
            assert!(!dedup_ptr_push(&mut items, &mut set, p, |&x| x, || p));
        }
        assert_eq!(items.len(), 20);
        assert_eq!(set.len(), 20);

        // Regression test: `VirtualHeldCopies::clear()` must clear `set` and `last_held_ptr`
        // so pooled reuse never silently skips pointers inserted on an earlier call.
        let mut items2 = vec![1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let mut set2 = crate::host::FastSet::default();
        for p in 1..=10 {
            set2.insert(p);
        }
        let mut held = super::VirtualHeldCopies::new();
        held.set = set2;
        held.last_held_ptr = [1, 2];
        held.clear();
        assert!(held.copies.is_empty());
        assert!(held.set.is_empty());
        assert_eq!(held.last_held_ptr, [0, 0]);
        items2.clear();
        for p in 1..=12 {
            assert!(dedup_ptr_push(&mut items2, &mut held.set, p, |&x| x, || p));
        }
        assert_eq!(items2.len(), 12);
    }

    #[test]
    fn wl_s05_amd_direct_queue_common_resting_layout_and_handoffs() {
        use super::{
            ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_WRITE,
            ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS,
            LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_COMMON, LAYOUT_DISPLAYED,
            LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED,
            LAYOUT_UNORDERED_ACCESS, RestHandoff, SYNC_ALL, SYNC_ALL_SHADING,
            SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_PIXEL_SHADING,
            SYNC_RENDER_TARGET, WHOLE, can_fuse_plane_pass, depth_unordered_rest,
            depth_written_textures_for, graphics_target_rest, handoff_from_direct_common,
            is_graphics_target_flags, made_in_for, pair_legal, promote_direct_common_bridges,
            resting_common_layout, side_with_for, Texture,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };

        let rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32;
        let ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32;
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
        let simul = D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS.0 as u32;
        assert!(is_graphics_target_flags(rt));
        assert!(is_graphics_target_flags(ds));
        assert!(is_graphics_target_flags(rt | uav));
        assert!(!is_graphics_target_flags(uav));
        assert!(!is_graphics_target_flags(rt | simul));

        // General graphics RT/DSV resting layout matrix (AMD vs NVIDIA/Intel, async compute, promoted UAV).
        assert_eq!(graphics_target_rest(true, false, rt, false), LAYOUT_DIRECT_COMMON);
        assert_eq!(graphics_target_rest(true, false, ds, false), LAYOUT_DIRECT_COMMON);
        assert_eq!(graphics_target_rest(true, false, rt | uav, false), LAYOUT_DIRECT_COMMON);
        assert_eq!(graphics_target_rest(true, false, rt, true), LAYOUT_COMMON);
        assert_eq!(graphics_target_rest(true, false, uav, false), LAYOUT_COMMON);
        assert_eq!(graphics_target_rest(true, false, rt | simul, false), LAYOUT_COMMON);
        assert_eq!(graphics_target_rest(true, true, rt, false), LAYOUT_COMMON);
        assert_eq!(graphics_target_rest(false, false, rt, false), LAYOUT_COMMON);
        assert_eq!(graphics_target_rest(false, false, ds, false), LAYOUT_COMMON);

        // AMD rests graphics-only RT/DSV in DIRECT_QUEUE_COMMON across DIRECT submissions only.
        assert_eq!(resting_common_layout(true, true, RestHandoff::DirectOnly), LAYOUT_DIRECT_COMMON);
        assert_eq!(resting_common_layout(false, true, RestHandoff::DirectOnly), LAYOUT_COMMON);
        assert_eq!(resting_common_layout(true, false, RestHandoff::DirectOnly), LAYOUT_COMMON);
        let (_, handoffs_before) = super::graph::amd_direct_common_stage0_counters();
        for handoff in [
            RestHandoff::ComputeQueue,
            RestHandoff::CopyQueue,
            RestHandoff::UpscalerOrFg,
            RestHandoff::Present,
        ] {
            assert_eq!(resting_common_layout(true, true, handoff), LAYOUT_COMMON);
            let b = handoff_from_direct_common(
                0x4000 as *mut core::ffi::c_void,
                WHOLE,
                LAYOUT_DIRECT_COMMON,
                handoff,
            )
            .expect("handoff from DIRECT_QUEUE_COMMON must transition to COMMON");
            assert_eq!(b.layout, [LAYOUT_DIRECT_COMMON, LAYOUT_COMMON]);
            assert_eq!(b.sync, [SYNC_ALL, SYNC_ALL]);
            assert_eq!(b.access, [ACCESS_COMMON, ACCESS_COMMON]);
            assert!(pair_legal(b.sync[0], b.access[0], b.layout[0]));
            assert!(pair_legal(b.sync[1], b.access[1], b.layout[1]));
            assert!(handoff_from_direct_common(
                0x4000 as *mut core::ffi::c_void,
                WHOLE,
                LAYOUT_COMMON,
                handoff,
            )
            .is_none());
        }
        assert!(handoff_from_direct_common(
            0x4000 as *mut core::ffi::c_void,
            WHOLE,
            LAYOUT_DIRECT_COMMON,
            RestHandoff::DirectOnly,
        )
        .is_none());
        let (_, handoffs_after) = super::graph::amd_direct_common_stage0_counters();
        assert!(handoffs_after >= handoffs_before + 4);

        // `depth_unordered` uses DIRECT_QUEUE_COMMON consistently across UAV, COMMON, and UNDEFINED.
        let amd_direct = depth_unordered_rest(true, false);
        assert_eq!(amd_direct, LAYOUT_DIRECT_COMMON);
        assert_eq!(depth_unordered_rest(true, true), LAYOUT_COMMON);
        assert_eq!(depth_unordered_rest(false, false), LAYOUT_COMMON);
        assert_eq!(made_in_for(LAYOUT_UNORDERED_ACCESS, true, true, false), LAYOUT_DIRECT_COMMON);
        assert_eq!(made_in_for(LAYOUT_COMMON, true, true, false), LAYOUT_DIRECT_COMMON);
        assert_eq!(made_in_for(LAYOUT_UNDEFINED, true, true, false), LAYOUT_DIRECT_COMMON);
        assert_eq!(made_in_for(LAYOUT_UNORDERED_ACCESS, true, true, true), LAYOUT_COMMON);
        assert_eq!(made_in_for(LAYOUT_COMMON, true, true, true), LAYOUT_COMMON);
        assert_eq!(made_in_for(LAYOUT_UNORDERED_ACCESS, true, false, false), LAYOUT_COMMON);
        assert_eq!(made_in_for(LAYOUT_COMMON, true, false, false), LAYOUT_COMMON);
        assert_eq!(made_in_for(LAYOUT_DISPLAYED, false, true, false), LAYOUT_COMMON);

        let (dl, da, ds_sync) =
            side_with_for(LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true, true, amd_direct);
        assert_eq!(
            (dl, da, ds_sync),
            (LAYOUT_DIRECT_COMMON, ACCESS_COMMON, SYNC_COMPUTE_SHADING | SYNC_COPY)
        );
        let (cl, ca, cs) =
            side_with_for(LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING, true, true, amd_direct);
        assert_eq!((cl, ca, cs), (LAYOUT_DIRECT_COMMON, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING));
        let (pl, pa, ps) =
            side_with_for(LAYOUT_DISPLAYED, ACCESS_COMMON, SYNC_COPY, false, true, amd_direct);
        assert_eq!((pl, pa, ps), (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL));

        // Intra-call general graphics RT/DSV bridge promotion stays in DIRECT_QUEUE_COMMON on AMD only.
        let mk_tex = |res: usize, sub: [u32; 6], sync: [u32; 2], access: [u32; 2], layout: [u32; 2]| Texture {
            sync,
            access,
            layout,
            resource: res as *mut core::ffi::c_void,
            sub,
            flags: 0,
        };
        let mut amd_run = [
            mk_tex(0x6000, WHOLE, [SYNC_RENDER_TARGET, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_COMMON], [LAYOUT_RENDER_TARGET, LAYOUT_COMMON]),
            mk_tex(0x6000, WHOLE, [SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], [LAYOUT_COMMON, LAYOUT_COMMON]),
            mk_tex(0x6000, WHOLE, [SYNC_ALL, SYNC_PIXEL_SHADING], [ACCESS_COMMON, ACCESS_SHADER_RESOURCE], [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]),
        ];
        assert_eq!(promote_direct_common_bridges(&mut amd_run, &[false; 3], true, false, true, |_| true), 1);
        assert_eq!(amd_run[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_DIRECT_COMMON]);
        assert_eq!(amd_run[1].layout, [LAYOUT_DIRECT_COMMON, LAYOUT_DIRECT_COMMON]);
        assert_eq!(amd_run[2].layout, [LAYOUT_DIRECT_COMMON, LAYOUT_SHADER_RESOURCE]);
        for b in amd_run {
            assert!(pair_legal(b.sync[0], b.access[0], b.layout[0]));
            assert!(pair_legal(b.sync[1], b.access[1], b.layout[1]));
        }

        // Non-AMD, async compute, non-direct, ineligible, no_elide, overlapping sub, and open-ended runs stay COMMON.
        for (is_amd, async_c, direct, eligible, no_elide) in [
            (false, false, true, true, false),
            (true, true, true, true, false),
            (true, false, false, true, false),
            (true, false, true, false, false),
            (true, false, true, true, true),
        ] {
            let mut unchanged = [
                mk_tex(0x6100, WHOLE, [SYNC_RENDER_TARGET, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_COMMON], [LAYOUT_RENDER_TARGET, LAYOUT_COMMON]),
                mk_tex(0x6100, WHOLE, [SYNC_ALL, SYNC_PIXEL_SHADING], [ACCESS_COMMON, ACCESS_SHADER_RESOURCE], [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]),
            ];
            assert_eq!(
                promote_direct_common_bridges(&mut unchanged, &[no_elide, false], is_amd, async_c, direct, |_| eligible),
                0
            );
            assert_eq!(unchanged[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_COMMON]);
            assert_eq!(unchanged[1].layout, [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]);
        }
        let mut open_ended = [
            mk_tex(0x6200, WHOLE, [SYNC_RENDER_TARGET, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_COMMON], [LAYOUT_RENDER_TARGET, LAYOUT_COMMON]),
            mk_tex(0x6200, WHOLE, [SYNC_ALL, SYNC_ALL], [ACCESS_COMMON, ACCESS_COMMON], [LAYOUT_COMMON, LAYOUT_COMMON]),
        ];
        assert_eq!(promote_direct_common_bridges(&mut open_ended, &[false; 2], true, false, true, |_| true), 0);
        assert_eq!(open_ended[0].layout[1], LAYOUT_COMMON);

        let mut partial_overlap = [
            mk_tex(0x6300, [0, 1, 0, 1, 0, 1], [SYNC_RENDER_TARGET, SYNC_ALL], [ACCESS_RENDER_TARGET, ACCESS_COMMON], [LAYOUT_RENDER_TARGET, LAYOUT_COMMON]),
            mk_tex(0x6300, WHOLE, [SYNC_ALL, SYNC_PIXEL_SHADING], [ACCESS_COMMON, ACCESS_SHADER_RESOURCE], [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]),
        ];
        assert_eq!(promote_direct_common_bridges(&mut partial_overlap, &[false; 2], true, false, true, |_| true), 0);
        assert_eq!(partial_overlap[0].layout[1], LAYOUT_COMMON);

        let [enter, back] = depth_written_textures_for(std::ptr::null_mut(), WHOLE, false, amd_direct);
        assert_eq!(enter.layout, [LAYOUT_DIRECT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE]);
        assert_eq!(back.layout, [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DIRECT_COMMON]);
        assert_eq!(enter.sync, [SYNC_ALL_SHADING | SYNC_COPY, SYNC_DEPTH_STENCIL]);
        assert_eq!(
            enter.access,
            [ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_DEPTH_STENCIL_WRITE]
        );
        for b in [enter, back] {
            assert!(pair_legal(b.sync[0], b.access[0], b.layout[0]));
            assert!(pair_legal(b.sync[1], b.access[1], b.layout[1]));
        }

        let fuse_target = [Texture {
            sync: [SYNC_ALL_SHADING | SYNC_COPY, SYNC_ALL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_DIRECT_COMMON, super::LAYOUT_SHADER_RESOURCE],
            resource: 0x5000 as *mut core::ffi::c_void,
            sub: WHOLE,
            flags: 0,
        }];
        assert!(can_fuse_plane_pass(&fuse_target, 0, WHOLE));
    }

    #[test]
    fn wl_s09_uav_zero_clear_eligibility_slack_and_barriers() {
        use super::{
            ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, ALL_SUBRESOURCES,
            BETWEEN_COPIES, BETWEEN_COPIES_OR_UAV_CLEARS, BETWEEN_UAV_CLEARS, LAYOUT_COPY_DEST,
            LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS,
            SYNC_ALL, SYNC_CLEAR_UAV, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_PIXEL_SHADING,
            Texture, UAV_CLEAR_MAX_MIPS_PER_CALL, UavZeroClearKind, WHOLE, between_zero_clears,
            pair_legal, uav_buffer_clear_elements, uav_zero_clear_kind_with, zero_clear_pair,
        };
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_DIMENSION_TEXTURE1D,
            D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };

        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32;
        let ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32;
        let t1d = D3D12_RESOURCE_DIMENSION_TEXTURE1D.0;
        let t2d = D3D12_RESOURCE_DIMENSION_TEXTURE2D.0;
        let t3d = D3D12_RESOURCE_DIMENSION_TEXTURE3D.0;
        let buf = D3D12_RESOURCE_DIMENSION_BUFFER.0;

        // Exact 0 VIEW_SLACK buffer elements (never +4096 bytes).
        assert_eq!(uav_buffer_clear_elements(0), None);
        assert_eq!(uav_buffer_clear_elements(6), None);
        assert_eq!(uav_buffer_clear_elements(256), Some(64));
        assert_eq!(
            uav_zero_clear_kind_with(uav, 0, buf, 1, 1, WHOLE, false, Some(256), |_| false),
            Some(UavZeroClearKind::Uint(42))
        );
        assert_eq!(
            uav_zero_clear_kind_with(uav, 0, buf, 1, 1, WHOLE, false, Some(258), |_| true),
            None
        );

        // Eligible Uint / typeless-to-Uint / Float / UNORM / 1D / 3D textures.
        assert_eq!(
            uav_zero_clear_kind_with(uav, 27, t2d, 1, 4, WHOLE, false, None, |_| true),
            Some(UavZeroClearKind::Uint(30)) // R8G8B8A8_TYPELESS -> R8G8B8A8_UINT
        );
        assert_eq!(
            uav_zero_clear_kind_with(uav, 41, t2d, 1, 1, WHOLE, false, None, |_| true),
            Some(UavZeroClearKind::Float(41)) // R32_FLOAT
        );
        assert_eq!(
            uav_zero_clear_kind_with(uav, 28, t1d, 1, 1, WHOLE, false, None, |_| true),
            Some(UavZeroClearKind::Float(28)) // R8G8B8A8_UNORM
        );
        assert_eq!(
            uav_zero_clear_kind_with(uav, 10, t3d, 1, 1, WHOLE, false, None, |_| true),
            Some(UavZeroClearKind::Float(10)) // R16G16B16A16_FLOAT
        );

        // Ineligible cases must fall back cleanly to CopyZero (`None`).
        assert_eq!(uav_zero_clear_kind_with(0, 41, t2d, 1, 1, WHOLE, false, None, |_| true), None);
        assert_eq!(uav_zero_clear_kind_with(uav | ds, 41, t2d, 1, 1, WHOLE, false, None, |_| true), None);
        assert_eq!(uav_zero_clear_kind_with(uav, 41, t2d, 4, 1, WHOLE, false, None, |_| true), None);
        assert_eq!(uav_zero_clear_kind_with(uav, 41, t2d, 1, 1, WHOLE, true, None, |_| true), None);
        assert_eq!(uav_zero_clear_kind_with(uav, 29, t2d, 1, 1, WHOLE, false, None, |_| true), None); // SRGB
        assert_eq!(uav_zero_clear_kind_with(uav, 87, t2d, 1, 1, WHOLE, false, None, |_| true), None); // BGRA
        assert_eq!(uav_zero_clear_kind_with(uav, 71, t2d, 1, 1, WHOLE, false, None, |_| true), None); // BC1
        assert_eq!(uav_zero_clear_kind_with(uav, 41, t2d, 1, 1, WHOLE, false, None, |_| false), None); // no typed store
        assert_eq!(
            uav_zero_clear_kind_with(
                uav,
                41,
                t2d,
                1,
                UAV_CLEAR_MAX_MIPS_PER_CALL + 1,
                [ALL_SUBRESOURCES, 0, 0, 0, 0, 0],
                false,
                None,
                |_| true
            ),
            None
        );

        // Barriers stay in UAV layout (no COPY_DEST transition) for eligible resources.
        let base_srv = Texture {
            sync: [SYNC_ALL, SYNC_PIXEL_SHADING],
            access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
            resource: 0x6000 as *mut core::ffi::c_void,
            sub: WHOLE,
            flags: 0,
        };
        let (ut, ub) = zero_clear_pair(base_srv, SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE, true);
        assert_eq!(ut.layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS]);
        assert_eq!(ub.layout, [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(ut.sync, [SYNC_ALL, SYNC_CLEAR_UAV]);
        assert_eq!(ub.sync, [SYNC_CLEAR_UAV, SYNC_PIXEL_SHADING]);
        assert_eq!(ut.access, [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS]);
        assert_eq!(ub.access, [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE]);
        assert!(pair_legal(ut.sync[0], ut.access[0], ut.layout[0]));
        assert!(pair_legal(ut.sync[1], ut.access[1], ut.layout[1]));
        assert!(pair_legal(ub.sync[0], ub.access[0], ub.layout[0]));
        assert!(pair_legal(ub.sync[1], ub.access[1], ub.layout[1]));

        let base_direct_uav = Texture {
            layout: [LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_DIRECT_UNORDERED_ACCESS],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            sync: [SYNC_ALL, SYNC_COMPUTE_SHADING],
            ..base_srv
        };
        let (dt, db) =
            zero_clear_pair(base_direct_uav, SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS, true);
        assert_eq!(dt.layout, [LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_DIRECT_UNORDERED_ACCESS]);
        assert_eq!(db.layout, [LAYOUT_DIRECT_UNORDERED_ACCESS, LAYOUT_DIRECT_UNORDERED_ACCESS]);

        let (ct, cb) = zero_clear_pair(base_srv, SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE, false);
        assert_eq!(ct.layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_DEST]);
        assert_eq!(cb.layout, [LAYOUT_COPY_DEST, LAYOUT_SHADER_RESOURCE]);
        assert_eq!(ct.sync[1], SYNC_COPY);
        assert_eq!(ct.access[1], ACCESS_COPY_DEST);

        assert_eq!(between_zero_clears(true, false), BETWEEN_COPIES);
        assert_eq!(between_zero_clears(false, true), BETWEEN_UAV_CLEARS);
        assert_eq!(between_zero_clears(true, true), BETWEEN_COPIES_OR_UAV_CLEARS);
    }
}
